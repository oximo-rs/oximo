use oximo_core::ModelCore;
use oximo_solver::SolutionValues;
use oximo_solver::prepare::LoweringContext;
use oximo_solver::reconstruct::{ObjectiveTransform, finalize_result};
use std::time::{Duration, Instant};

use highs::{
    HessianFormat, HighsModelStatus, HighsSolutionStatus, Model as HighsModel, RowProblem,
    Sense as HighsSense,
};
use oximo_core::{ConstraintId, Domain, ObjectiveSense, ResolvedVariable, VarId};
use oximo_expr::{ExprId, QuadraticTerms};
use oximo_solver::ExprClass;
use oximo_solver::{
    DualStatus, PrimalStatus, SolutionPoint, SolverError, SolverResult, TerminationStatus,
};
use rustc_hash::FxHashMap;

use crate::HighsOptions;
use crate::options::apply as apply_options;

/// Translate `model` into a HiGHS [`RowProblem`], solve, and return the
/// generic [`SolverResult`].
///
/// Supports LP, MILP, and (convex, continuous) QP. The quadratic objective
/// Hessian is passed via `Highs_passHessian`. Nonlinear constraints or
/// objectives, quadratic constraints (HiGHS has no quadratic constraints), and
/// integer + quadratic (MIQP) models produce [`SolverError::Nonlinear`] or
/// [`SolverError::IncompatibleModel`].
///
/// HiGHS supports only convex QPs.
/// For minimization, `Q` must be positive semidefinite (PSD),
/// and for maximization, `Q` must be negative semidefinite (NSD).
/// HiGHS does not check this condition, so supplying an indefinite
/// or incorrectly signed Hessian may lead to incorrect or non-optimal solutions.
///
/// # Errors
///
/// Returns a [`SolverError`] if the model is unsupported or if HiGHS fails.
///
/// # Panics
///
/// Panics if model variable IDs overflow `u32`.
pub fn solve(model: &ModelCore, opts: &HighsOptions) -> Result<SolverResult, SolverError> {
    let (prob, meta) = check_and_build(model, opts)?;
    let live = make_live(prob, opts)?;
    let started = Instant::now();
    let solved =
        live.try_solve().map_err(|e| SolverError::Backend(format!("HiGHS solve failed: {e:?}")))?;
    let elapsed = started.elapsed();
    Ok(extract_result(&solved, &meta, model, elapsed))
}

/// Check solver compatibility and translate `model` into a HiGHS problem.
fn check_and_build(model: &ModelCore, opts: &HighsOptions) -> Result<(Prob, Meta), SolverError> {
    let profile = oximo_solver::Solver::profile(&crate::Highs, opts);
    let prepared = profile.prepare_checked(model)?;
    build_problem_prepared(model, &prepared)
}

/// The HiGHS [`RowProblem`] plus the inputs needed to build and configure a live
/// model: the QP Hessian, warm-start values, and objective sense. Consumed by
/// [`make_live`].
pub(crate) struct Prob {
    pb: RowProblem,
    sense: HighsSense,
    hessian_cols: HessianCols,
    has_hessian: bool,
    has_initial: bool,
    init_vals: Vec<f64>,
}

/// Per-solve metadata that outlives [`Prob`]: the column handles (in model column
/// order, used by the persistent fast path to push deltas), the objective constant
/// added back onto HiGHS' objective value, and the constraint count for reading
/// duals. The incremental fast path's snapshot/fingerprint lives in
/// [`oximo_solver::snapshot`], shared across backends.
pub(crate) struct Meta {
    pub parameters: oximo_solver::ParameterSnapshot,
    pub cols: Vec<highs::Col>,
    pub obj_constant: f64,
    pub num_constraints: usize,
    pub mixed_integer: bool,
}

/// Translate `model` into a HiGHS [`RowProblem`] and the [`Meta`] needed to read the
/// result and to drive incremental re-solves.
///
/// Supports LP, MILP, and (convex, continuous) QP.
///
/// # Errors
///
/// Returns a [`SolverError`] if the model structure is unsupported, a domain cannot be
/// represented, or an expression is not linear/quadratic as required.
#[cfg(test)]
pub(crate) fn build_problem(model: &ModelCore) -> Result<(Prob, Meta), SolverError> {
    let prepared = LoweringContext::new(model)?;
    build_problem_prepared(model, &prepared)
}

/// The model should already pass the profile check (`prepare_checked`);
/// structure the translation would drop is still rejected.
pub(crate) fn build_problem_prepared(
    _model: &ModelCore,
    prepared: &LoweringContext<'_>,
) -> Result<(Prob, Meta), SolverError> {
    prepared.ensure_lowers(oximo_solver::prepare::Lowers {
        sos: false,
        indicators: false,
        explicit_soc: false,
        psd: false,
        ..oximo_solver::prepare::Lowers::ALL
    })?;
    let signature = prepared.signature();

    let vars = prepared.variables();
    let model_constraints = prepared.constraints();
    let constraints = model_constraints.algebraic();

    let objective = prepared.objective();
    let obj = objective.as_ref();
    let sense = obj.map_or(HighsSense::Minimise, |o| sense_of(o.sense));
    let (obj_by_id, obj_constant, hessian_cols) = match obj {
        Some(o) => objective_terms(signature.objective_class(), prepared, o.expr, vars)?,
        None => (vec![0.0; vars.len()], 0.0, Vec::new()),
    };
    let has_hessian = hessian_cols.iter().any(|col| !col.is_empty());

    // Build the HiGHS row problem from the variables and constraints.
    let mut pb = RowProblem::new();
    let mut cols: Vec<highs::Col> = Vec::with_capacity(vars.len());
    let mixed_integer = vars.iter().any(|v| v.domain.requires_discrete_choice());
    let mut has_initial = false;
    let mut init_vals: Vec<f64> = vec![0.0; vars.len()];
    for (i, v) in vars.iter().enumerate() {
        let coef = obj_by_id[v.id.index()];
        let col = match v.domain {
            Domain::SemiContinuous { threshold } => {
                pb.add_semi_continuous_column(coef, threshold..=v.ub)
            }
            Domain::SemiInteger { threshold } => pb.add_semi_integer_column(coef, threshold..=v.ub),
            _ if v.domain.is_integer() => pb.add_integer_column(coef, v.lb..=v.ub),
            _ => pb.add_column(coef, v.lb..=v.ub),
        };
        cols.push(col);
        if let Some(val) = v.initial {
            init_vals[i] = val;
            has_initial = true;
        }
    }

    // RowProblem receives rows sequentially, so lower and upload each row in
    // one pass.
    for c in constraints {
        let t = prepared.require_linear_once(c.lhs, || format!("constraint {:?}", c.name))?;
        let (lower, upper) = oximo_solver::prepare::shifted_bounds(c, t.constant);
        let factors = t.coeffs.iter().map(|(v, co)| (cols[v.index()], *co));
        pb.add_row(lower..=upper, factors);
    }
    let num_constraints = constraints.len();

    Ok((
        Prob { pb, sense, hessian_cols, has_hessian, has_initial, init_vals },
        Meta {
            parameters: prepared.arena().parameter_snapshot(),
            cols,
            obj_constant,
            num_constraints,
            mixed_integer,
        },
    ))
}

/// Turn a [`Prob`] into a live, configured-but-unsolved HiGHS model: upload the
/// Hessian (QP), apply the warm-start values, and set the options.
///
/// # Errors
///
/// Returns a [`SolverError::Backend`] if HiGHS rejects the problem, Hessian,
/// warm-start, or an option.
pub(crate) fn make_live(prob: Prob, opts: &HighsOptions) -> Result<HighsModel, SolverError> {
    let mut hmodel = prob
        .pb
        .try_optimise(prob.sense)
        .map_err(|e| SolverError::Backend(format!("HiGHS model setup failed: {e:?}")))?;
    if prob.has_hessian {
        // QP: pass Q for the `c'x + 0.5 x'Q x` objective. Lower triangle only.
        hmodel
            .try_pass_hessian(
                HessianFormat::Triangular,
                prob.hessian_cols.iter().map(|col| col.iter().copied()),
            )
            .map_err(|e| SolverError::Backend(format!("HiGHS Hessian upload failed: {e}")))?;
    }
    if prob.has_initial {
        hmodel
            .try_set_solution(Some(&prob.init_vals), None, None, None)
            .map_err(|e| SolverError::Backend(format!("HiGHS initial solution failed: {e:?}")))?;
    }
    apply_options(&mut hmodel, opts)?;
    Ok(hmodel)
}

/// Map a solved HiGHS model into the generic [`SolverResult`], adding `obj_constant`
/// back onto HiGHS' objective value.
pub(crate) fn extract_result(
    solved: &highs::SolvedModel,
    meta: &Meta,
    model: &ModelCore,
    elapsed: Duration,
) -> SolverResult {
    let mixed_integer = meta.mixed_integer;
    let obj_constant = meta.obj_constant;
    let num_constraints = meta.num_constraints;
    let parameters = meta.parameters.clone();
    let model_id = model.id();
    let native_status = solved.status();
    let termination = map_status(native_status);
    let has_point = solved.primal_solution_status() == HighsSolutionStatus::Feasible;
    let solution = solved.get_solution();
    let (primal, reduced_costs, dual) = collect_solution(
        has_point,
        solution.columns(),
        solution.dual_columns(),
        solution.dual_rows(),
        num_constraints,
    );

    let objective_value = if has_point {
        ObjectiveTransform { sign: 1.0, offset: obj_constant }.restore(solved.objective_value())
    } else {
        None
    };

    let solutions = if has_point {
        vec![SolutionPoint {
            model_id,
            primal,
            objective: objective_value,
            parameters: parameters.clone(),
        }]
    } else {
        Vec::new()
    };
    let best_bound = mixed_integer
        .then(|| solved.double_info_value(c"mip_dual_bound").ok())
        .flatten()
        .filter(|value| value.is_finite())
        .and_then(|value| ObjectiveTransform { sign: 1.0, offset: obj_constant }.restore(value))
        .filter(|value| value.is_finite());
    let dual_status = match solved.int_info_value(c"dual_solution_status") {
        Ok(status) if status == HighsSolutionStatus::Feasible as i64 => DualStatus::FeasiblePoint,
        Ok(_) => DualStatus::NoSolution,
        Err(_) => DualStatus::Unknown,
    };
    let node_count = mixed_integer
        .then(|| solved.int_info_value(c"mip_node_count").ok())
        .flatten()
        .and_then(|count| u64::try_from(count).ok());
    finalize_result(
        SolverResult {
            semantic_dual: FxHashMap::default(),
            model_id,
            termination,
            primal_status: PrimalStatus::NoSolution,
            dual_status,
            solutions,
            dual,
            soc_dual: oximo_solver::SocDuals::new(),
            psd_dual: FxHashMap::default(),
            reduced_costs,
            best_bound,
            gap: mixed_integer.then(|| solved.double_info_value(c"mip_gap").ok()).flatten(),
            solve_time: elapsed,
            iterations: total_iterations(solved),
            node_count,
            raw_status: Some(format!("{native_status:?}").into()),
            raw_log: None,
            solver_name: Some(crate::Highs::NAME.into()),
            solver_version: None,
            parameters,
        },
        model,
        meta.cols.len(),
    )
}

fn sense_of(sense: ObjectiveSense) -> HighsSense {
    match sense {
        ObjectiveSense::Minimize => HighsSense::Minimise,
        ObjectiveSense::Maximize => HighsSense::Maximise,
    }
}

/// HiGHS Hessian in compressed-sparse-column form: one `(row, value)` list per
/// model column.
type HessianCols = Vec<Vec<(usize, f64)>>;

/// Objective decomposition: per-variable linear coefficients, the constant, and
/// the Hessian columns (empty for non-QP models).
type ObjectiveTerms = (Vec<f64>, f64, HessianCols);

/// Extract the objective into per-variable linear coefficients, a constant, and
/// (for a quadratic objective) the Hessian columns. Only quadratic objectives pay
/// for quadratic extraction; affine objectives keep the linear fast path, and
/// their returned column vector is empty.
pub(crate) fn objective_terms(
    objective_class: ExprClass,
    prepared: &LoweringContext<'_>,
    obj_expr: ExprId,
    vars: &[ResolvedVariable],
) -> Result<ObjectiveTerms, SolverError> {
    let num_vars = vars.len();
    let mut coeffs = vec![0.0; num_vars];
    if objective_class == ExprClass::Quadratic {
        let quad = prepared.require_quadratic(obj_expr, || "the objective".into())?;
        for (v, c) in quad.linear() {
            coeffs[v.index()] = *c;
        }
        let cols = hessian_columns(&quad, num_vars)?;
        Ok((coeffs, quad.constant(), cols))
    } else {
        let lin = prepared.require_linear(obj_expr, || "the objective".into())?;
        for &(v, c) in lin.coeffs.iter() {
            coeffs[v.index()] = c;
        }
        Ok((coeffs, lin.constant, Vec::new()))
    }
}

/// Construct the lower-triangle Hessian entries by column for HiGHS'
/// compressed-sparse-column upload. Each variable yields one (possibly empty)
/// column, so the Hessian dimension always matches the model's column count.
/// Row indices within each column are sorted ascending.
fn hessian_columns(quad: &QuadraticTerms, num_vars: usize) -> Result<HessianCols, SolverError> {
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_vars];
    for entry in quad.checked_hessian_entries() {
        let (row, col, h) = entry?;
        cols[col.index()].push((row.index(), h));
    }
    // QuadraticTerms already orders pairs by column then row.
    Ok(cols)
}

fn collect_solution(
    has_point: bool,
    cols: &[f64],
    dcols: &[f64],
    drows_full: &[f64],
    num_constraints: usize,
) -> (SolutionValues<VarId>, SolutionValues<VarId>, SolutionValues<ConstraintId>) {
    if !has_point {
        return (SolutionValues::default(), SolutionValues::default(), SolutionValues::default());
    }
    let drows = &drows_full[..num_constraints.min(drows_full.len())];
    (
        SolutionValues::from_dense(cols.to_vec()),
        SolutionValues::from_dense(dcols.to_vec()),
        SolutionValues::from_dense(drows.to_vec()),
    )
}

/// Total solver iterations, summed across HiGHS' per-algorithm counters.
///
/// HiGHS populates only the counter for the method it actually ran (simplex,
/// QP, IPM, PDLP, crossover) and leaves the others at `0`, so the sum collapses
/// to whichever applies.
fn total_iterations(solved: &highs::SolvedModel) -> u64 {
    [
        solved.simplex_iteration_count(),
        solved.qp_iteration_count(),
        solved.ipm_iteration_count(),
        solved.pdlp_iteration_count(),
        solved.crossover_iteration_count(),
    ]
    .into_iter()
    .map(|c| u64::try_from(c.max(0)).unwrap_or(0))
    .sum()
}

fn map_status(s: HighsModelStatus) -> TerminationStatus {
    match s {
        HighsModelStatus::Optimal => TerminationStatus::Optimal,
        HighsModelStatus::Infeasible => TerminationStatus::Infeasible,
        HighsModelStatus::UnboundedOrInfeasible => TerminationStatus::InfeasibleOrUnbounded,
        HighsModelStatus::Unbounded => TerminationStatus::Unbounded,
        HighsModelStatus::ReachedTimeLimit => TerminationStatus::TimeLimit,
        HighsModelStatus::ReachedIterationLimit => TerminationStatus::IterationLimit,
        HighsModelStatus::ObjectiveBound | HighsModelStatus::ObjectiveTarget => {
            TerminationStatus::ObjectiveLimit
        }
        HighsModelStatus::ReachedSolutionLimit => TerminationStatus::SolutionLimit,
        HighsModelStatus::ReachedInterrupt => TerminationStatus::Interrupted,
        HighsModelStatus::ReachedMemoryLimit => TerminationStatus::MemoryLimit,
        HighsModelStatus::ModelEmpty => TerminationStatus::Other("model_empty".into()),
        HighsModelStatus::NotSet | HighsModelStatus::Unknown => TerminationStatus::NotSolved,
        HighsModelStatus::LoadError
        | HighsModelStatus::ModelError
        | HighsModelStatus::PresolveError
        | HighsModelStatus::SolveError
        | HighsModelStatus::PostsolveError => TerminationStatus::NumericError,
        _ => TerminationStatus::Other("unknown_highs_status".into()),
    }
}

#[cfg(test)]
mod status_tests {
    use super::*;

    #[test]
    fn native_limits_keep_distinct_termination_reasons() {
        assert_eq!(
            map_status(HighsModelStatus::ObjectiveTarget),
            TerminationStatus::ObjectiveLimit
        );
        assert_eq!(
            map_status(HighsModelStatus::ReachedSolutionLimit),
            TerminationStatus::SolutionLimit
        );
        assert_eq!(
            map_status(HighsModelStatus::ReachedMemoryLimit),
            TerminationStatus::MemoryLimit
        );
        assert_eq!(map_status(HighsModelStatus::ReachedInterrupt), TerminationStatus::Interrupted);
    }
}

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
#[expect(clippy::cast_precision_loss)]
#[allow(clippy::wildcard_imports)]
pub mod benchmark_support {
    use oximo_core::Model;
    use oximo_core::constraint::Relate;
    use rayon::prelude::*;

    use super::*;

    /// Crossover candidate used only to size the preprocessing benchmark cases.
    pub const ROW_THRESHOLD: usize = 1_024;

    pub fn row_model(rows: usize) -> Model {
        let model = Model::untyped("highs_row_bench");
        let x = model.__var("x").lb(-5.0).ub(5.0).build();
        let y = model.__var("y").lb(-5.0).ub(5.0).build();
        for i in 0..rows {
            model.__add_constraint_auto((x + (i as f64 + 1.0) * y).le(i as f64 + 10.0));
        }
        model.__minimize(x + y);
        model
    }

    /// Check `model` against the HiGHS profile, then translate it into a
    /// fresh row problem without solving it.
    ///
    /// # Errors
    /// Returns the compatibility report of an unsupported model, or a
    /// translation error.
    pub fn translate(model: &Model) -> Result<usize, SolverError> {
        let prepared = crate::Highs::static_profile().prepare_checked(model)?;
        let (prob, meta) = build_problem_prepared(model, &prepared)?;
        Ok(meta.cols.len() + meta.num_constraints + prob.hessian_cols.len())
    }

    pub fn solution_maps(values: &[f64], parallel: bool) -> usize {
        let make = |i: usize, value: f64| (VarId(u32::try_from(i).unwrap()), value);
        let primal: FxHashMap<VarId, f64> = if parallel {
            values.par_iter().copied().enumerate().map(|(i, value)| make(i, value)).collect()
        } else {
            values.iter().copied().enumerate().map(|(i, value)| make(i, value)).collect()
        };
        let reduced_costs = primal.clone();
        let dual: FxHashMap<ConstraintId, f64> = if parallel {
            values
                .par_iter()
                .copied()
                .enumerate()
                .map(|(i, value)| (ConstraintId(u32::try_from(i).unwrap()), value))
                .collect()
        } else {
            values
                .iter()
                .copied()
                .enumerate()
                .map(|(i, value)| (ConstraintId(u32::try_from(i).unwrap()), value))
                .collect()
        };
        primal.len() + reduced_costs.len() + dual.len()
    }
}

#[cfg(test)]
mod tests {

    use oximo_core::prelude::*;

    use super::*;
    use crate::HighsOptions;

    #[test]
    fn hessian_columns_preserve_cross_terms_and_reject_overflowing_diagonals() {
        let terms = QuadraticTerms::from_coefficients(
            vec![(VarId(0), VarId(0), 3.0), (VarId(1), VarId(0), 5.0)],
            Vec::new(),
            0.0,
        )
        .unwrap();
        assert_eq!(hessian_columns(&terms, 2).unwrap(), [vec![(0, 6.0), (1, 5.0)], vec![]]);

        let terms =
            QuadraticTerms::from_coefficients(vec![(VarId(0), VarId(0), 1e308)], Vec::new(), 0.0)
                .unwrap();
        assert!(matches!(
            hessian_columns(&terms, 1).unwrap_err(),
            SolverError::Hessian(error)
                if error.kind == oximo_expr::HessianConversionErrorKind::DiagonalOverflow
        ));
    }

    #[test]
    fn qp_min_sum_of_squares() {
        // min x^2 + y^2  s.t.  x + y = 1  ->  (0.5, 0.5), objective 0.5.
        let m = Model::untyped("sq");
        variable!(m, -10.0 <= x <= 10.0);
        variable!(m, -10.0 <= y <= 10.0);
        constraint!(m, c, x + y == 1.0);
        objective!(m, Min, x.powi(2) + y.powi(2));
        assert!(m.signature().is_quadratic_objective_only());
        assert!(!m.signature().has_discrete_variables());

        let res = solve(&m, &HighsOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!((res.value_of(x).unwrap().unwrap() - 0.5).abs() < 1e-6);
        assert!((res.value_of(y).unwrap().unwrap() - 0.5).abs() < 1e-6);
        assert!((res.objective().unwrap() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn qp_cvxopt_quickstart() {
        // min 2 x0^2 + x0 x1 + x1^2 + x0 + x1  s.t.  x0 + x1 = 1,  x >= 0.
        // cvxopt reference solution: x = [0.25, 0.75], objective = 1.875.
        let m = Model::untyped("cvxopt");
        variable!(m, x0 >= 0.0);
        variable!(m, x1 >= 0.0);
        constraint!(m, eq, x0 + x1 == 1.0);
        objective!(m, Min, 2.0 * x0.powi(2) + x0 * x1 + x1.powi(2) + x0 + x1);

        let res = solve(&m, &HighsOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!((res.value_of(x0).unwrap().unwrap() - 0.25).abs() < 1e-6);
        assert!((res.value_of(x1).unwrap().unwrap() - 0.75).abs() < 1e-6);
        assert!((res.objective().unwrap() - 1.875).abs() < 1e-6);
    }

    #[test]
    fn qp_objective_constant_is_added_back() {
        // min (x - 1)^2 = x^2 - 2x + 1  ->  x = 1, objective 0 (constant 1).
        let m = Model::untyped("shift");
        variable!(m, -5.0 <= x <= 5.0);
        objective!(m, Min, (x - 1.0).powi(2));
        assert!(m.signature().is_quadratic_objective_only());
        assert!(!m.signature().has_discrete_variables());

        let res = solve(&m, &HighsOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!((res.value_of(x).unwrap().unwrap() - 1.0).abs() < 1e-6);
        assert!(res.objective().unwrap().abs() < 1e-6);
    }

    #[test]
    fn milp_objective_constant_is_added_to_bound() {
        // min x + 5, x integer in [0, 1] -> objective and bound 5.
        let m = Model::untyped("milp_constant");
        variable!(m, 0.0 <= x <= 1.0, Int);
        objective!(m, Min, x + 5.0);
        assert!(m.signature().is_linear());
        assert!(m.signature().has_discrete_variables());

        let res = solve(&m, &HighsOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!((res.objective().unwrap() - 5.0).abs() < 1e-6);
        assert!((res.best_bound.unwrap() - 5.0).abs() < 1e-6);
    }

    #[test]
    fn milp_native_gap_is_preserved_when_restoring_objective_offset() {
        let model = Model::untyped("native_gap");
        let items: Vec<_> =
            (0..100).map(|i| model.__var(format!("x{i}")).binary().build()).collect();
        let weight = items
            .iter()
            .enumerate()
            .map(|(i, x)| f64::from(u32::try_from((i * 7) % 17 + 3).unwrap()) * x)
            .sum::<oximo_core::Expr<'_, oximo_core::Affine>>();
        let value = items
            .iter()
            .enumerate()
            .map(|(i, x)| f64::from(u32::try_from((i * 11) % 23 + 5).unwrap()) * x)
            .sum::<oximo_core::Expr<'_, oximo_core::Affine>>();
        let volume = items
            .iter()
            .enumerate()
            .map(|(i, x)| f64::from(u32::try_from((i * 13) % 31 + 2).unwrap()) * x)
            .sum::<oximo_core::Expr<'_, oximo_core::Affine>>();
        constraint!(model, capacity, weight <= 350.0);
        constraint!(model, volume_capacity, volume <= 550.0);
        objective!(model, Max, value + 100.0);
        let (prob, meta) = build_problem(&model).unwrap();
        let opts = HighsOptions::default().presolve(crate::HighsPresolve::Off).mip_gap(0.5);
        let solved = make_live(prob, &opts).unwrap().try_solve().unwrap();
        let native_gap = solved.double_info_value(c"mip_gap").unwrap();
        assert!(native_gap.is_finite() && native_gap > 0.0, "native gap: {native_gap}");
        let result = extract_result(&solved, &meta, &model, Duration::ZERO);
        assert_eq!(result.gap, Some(native_gap));
        assert_eq!(result.objective(), Some(solved.objective_value() + 100.0));
        let native_bound = solved.double_info_value(c"mip_dual_bound").unwrap();
        assert_eq!(result.best_bound, Some(native_bound + 100.0));
        let shifted_gap = (result.objective().unwrap() - result.best_bound.unwrap()).abs()
            / result.objective().unwrap().abs();
        assert!((native_gap - shifted_gap).abs() > 1e-6);
    }

    #[test]
    fn miqp_is_unsupported() {
        // Integer variable + quadratic objective = MIQP, which HiGHS cannot solve.
        let m = Model::untyped("miqp");
        variable!(m, 0.0 <= x <= 5.0, Int);
        objective!(m, Min, x.powi(2));
        assert!(m.signature().is_quadratic_objective_only());
        assert!(m.signature().has_discrete_variables());

        let err = solve(&m, &HighsOptions::default()).unwrap_err();
        assert!(
            matches!(err, SolverError::IncompatibleModel(report) if report.errors.iter().any(|d| matches!(d.requirement, oximo_solver::Requirement::Combination(f) if f.signature.is_quadratic_objective_only() && f.signature.has_discrete_variables())))
        );
    }

    #[test]
    fn qcp_is_unsupported() {
        let m = Model::untyped("qcp");
        variable!(m, x >= 0.0);
        constraint!(m, c, x.powi(2) <= 4.0);
        objective!(m, Min, x);
        assert!(m.signature().has_quadratic_rows());
        assert!(!m.signature().has_nonlinear());
        assert!(!m.signature().has_discrete_variables());

        let err = solve(&m, &HighsOptions::default()).unwrap_err();
        assert!(
            matches!(err, SolverError::IncompatibleModel(report) if report.errors.iter().any(|d| d.alternatives.iter().any(|a| matches!(a.requirement, oximo_solver::Requirement::Pair(s) if s.function.is::<oximo_core::ScalarFunctionData<oximo_core::Quadratic>>()))))
        );
    }

    #[test]
    fn semi_continuous_forced_on() {
        // min x  s.t.  x >= 3,  x in {0} U [5, 10]  ->  x = 5.
        let m = Model::untyped("sc_on");
        variable!(m, x <= 10.0, SemiCont(5.0));
        constraint!(m, c, x >= 3.0);
        objective!(m, Min, x);
        assert!(m.signature().is_linear());
        assert!(m.signature().has_discrete_variables());

        let res = solve(&m, &HighsOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(
            (res.value_of(x).unwrap().unwrap() - 5.0).abs() < 1e-6,
            "x = {:?}",
            res.value_of(x)
        );
        assert_eq!(res.best_bound, Some(5.0));
        assert_eq!(res.gap, Some(0.0));
        assert_eq!(res.node_count, None);
    }

    #[test]
    fn semi_continuous_off() {
        // min x, x in {0} U [5, 10], nothing forces it on  ->  x = 0.
        let m = Model::untyped("sc_off");
        variable!(m, x <= 10.0, SemiCont(5.0));
        objective!(m, Min, x);

        let res = solve(&m, &HighsOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(res.value_of(x).unwrap().unwrap().abs() < 1e-9, "x = {:?}", res.value_of(x));
        assert_eq!(res.best_bound, Some(0.0));
        assert_eq!(res.gap, Some(0.0));
        assert_eq!(res.node_count, None);
    }

    #[test]
    fn semi_integer() {
        // max x  s.t.  x <= 7.5,  x in {0} U {5, 6, ..., 10}  ->  x = 7.
        let m = Model::untyped("si");
        variable!(m, x <= 10.0, SemiInt(5.0));
        constraint!(m, c, x <= 7.5);
        objective!(m, Max, x);
        assert!(m.signature().is_linear());
        assert!(m.signature().has_discrete_variables());

        let res = solve(&m, &HighsOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(
            (res.value_of(x).unwrap().unwrap() - 7.0).abs() < 1e-6,
            "x = {:?}",
            res.value_of(x)
        );
    }

    #[test]
    fn socp_is_unsupported() {
        let m = Model::untyped("socp");
        variable!(m, x);
        variable!(m, t >= 0.0);
        m.add_soc_constraint("cone", [x], t);
        objective!(m, Min, t);
        assert!(m.signature().is_second_order_conic());
        assert!(!m.signature().has_discrete_variables());

        let err = solve(&m, &HighsOptions::default()).unwrap_err();
        assert!(
            matches!(err, SolverError::IncompatibleModel(report) if report.errors.iter().any(|d| d.requirement == oximo_solver::Requirement::pair::<oximo_core::VectorAffineData, oximo_core::SecondOrderCone>()))
        );
    }
}
