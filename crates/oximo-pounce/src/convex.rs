//! Structural extraction and the specialized POUNCE convex routes.

use oximo_core::ModelCore;
use std::fmt::Write as _;
use std::time::Instant;

use oximo_core::{ObjectiveSense, Sense, SocForm};

use crate::options::Structure;
use oximo_expr::LinearTerms;
use oximo_solver::prepare::LoweringContext;
use oximo_solver::{DualStatus, SolverError, SolverResult, TerminationStatus};
use pounce_rs::IpoptApplication;
use pounce_rs::convex::pounce_convex::KktColElim;
use pounce_rs::convex::pounce_convex::pipeline::{feasibility_options, solve_presolved};
use pounce_rs::convex::pounce_convex::presolve::{
    PresolveOutcome, confirm_unbounded, presolve_conic, solve_with_presolve,
};
use pounce_rs::convex::{
    ActiveSetOverrides, ConeSpec, ConvexPresolveSession, QpOptions, QpProblem, QpSolution,
    QpStatus, QpWarmStart, Triplet, solve_qp_active_set, solve_qp_ipm, solve_qp_ipm_warm,
    solve_socp_ipm, solve_socp_ipm_warm,
};
use pounce_rs::linsol::backend;

use crate::options::{PounceAlgorithm, PounceOptionValue, PounceOptions, PounceSolverSelection};
use crate::translate::{
    Outcome, apply_options, assemble, selected_algorithm, selected_solver, solve_nlp_since_prepared,
};

const PSD_TOL: f64 = 1e-9;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Route {
    Nlp,
    QpIpm,
    QpActiveSet,
    Socp,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Class {
    Lp,
    ConvexQp,
    Socp,
    General,
}

/// Choose the solve route, checking convexity when it affects that choice.
pub(crate) fn route(
    model: &LoweringContext<'_>,
    opts: &PounceOptions,
) -> Result<Route, SolverError> {
    let selection = selected_solver(opts)?;
    let algorithm = selected_algorithm(opts)?;
    let has_explicit_soc = model.constraints().second_order_cones().iter().any(|c| c.active);

    if opts.minima.is_some() {
        // The multiple-minima search runs local NLP solves.
        crate::minima::validate_route(opts)?;
        return if has_explicit_soc {
            Err(incompatible("multiple-minima search", "explicit SOC constraints"))
        } else {
            Ok(Route::Nlp)
        };
    }

    select_route(Structure::of(model.signature()), selection, algorithm, has_explicit_soc, || {
        Ok(classify(model))
    })
}

/// Check route compatibility without classifying models that have an NLP fallback.
pub(crate) fn validate_route(
    model: &ModelCore,
    opts: &PounceOptions,
    requirements: &oximo_solver::ModelRequirements,
) -> Result<(), SolverError> {
    let signature = requirements
        .entries
        .iter()
        .flat_map(|entry| &entry.alternatives)
        .find_map(|requirement| {
            if let oximo_solver::Requirement::Combination(features) = requirement {
                Some(features.signature)
            } else {
                None
            }
        })
        .unwrap_or_else(|| model.signature());
    let structure = Structure::of(signature);
    let algorithm = crate::translate::validate_algorithm(signature, opts)?;
    model.ensure_gdp_reformulated()?;
    model.ensure_objective_declared()?;

    let selection = selected_solver(opts)?;
    let has_explicit_soc = model.has_active_soc_constraints();

    if opts.minima.is_some() {
        crate::minima::validate_route(opts)?;

        return if has_explicit_soc {
            Err(incompatible("multiple-minima search", "explicit SOC constraints"))
        } else {
            Ok(())
        };
    }

    if selection == PounceSolverSelection::Auto && !has_explicit_soc {
        return Ok(());
    }

    select_route(structure, selection, algorithm, has_explicit_soc, || match structure {
        Some(Structure::Lp) => Ok(Class::Lp),
        Some(Structure::Qp | Structure::Socp) => {
            let prepared = LoweringContext::new(model)?;
            Ok(classify(&prepared))
        }
        _ => Ok(Class::General),
    })
    .map(|_| ())
}

/// Apply shared route restrictions and request numerical classification only as needed.
fn select_route(
    structure: Option<Structure>,
    selection: PounceSolverSelection,
    algorithm: PounceAlgorithm,
    has_explicit_soc: bool,
    classify: impl FnOnce() -> Result<Class, SolverError>,
) -> Result<Route, SolverError> {
    if selection == PounceSolverSelection::Auto && algorithm == PounceAlgorithm::ActiveSetSqp {
        return if has_explicit_soc {
            Err(incompatible("active-set-sqp", "a model with explicit SOC constraints"))
        } else {
            Ok(Route::Nlp)
        };
    }

    match selection {
        PounceSolverSelection::Auto => match classify()? {
            Class::Lp | Class::ConvexQp => Ok(Route::QpIpm),
            Class::Socp => Ok(Route::Socp),
            Class::General => {
                if has_explicit_soc {
                    Err(incompatible(
                        "auto",
                        "explicit SOC constraints in a model outside the convex SOCP family",
                    ))
                } else {
                    Ok(Route::Nlp)
                }
            }
        },
        PounceSolverSelection::Nlp => {
            if has_explicit_soc {
                Err(incompatible("nlp", "explicit SOC constraints"))
            } else {
                Ok(Route::Nlp)
            }
        }
        PounceSolverSelection::LpIpm => {
            if structure == Some(Structure::Lp) {
                Ok(Route::QpIpm)
            } else {
                Err(incompatible("lp-ipm", "anything other than an LP"))
            }
        }
        PounceSolverSelection::QpIpm => {
            if matches!(classify()?, Class::Lp | Class::ConvexQp) {
                Ok(Route::QpIpm)
            } else {
                Err(incompatible("qp-ipm", "a model that is not an LP or proven-convex QP"))
            }
        }
        PounceSolverSelection::QpActiveSet => {
            if matches!(classify()?, Class::Lp | Class::ConvexQp) {
                Ok(Route::QpActiveSet)
            } else {
                Err(incompatible("qp-active-set", "a model that is not an LP or proven-convex QP"))
            }
        }
        PounceSolverSelection::Socp => {
            if matches!(classify()?, Class::Lp | Class::ConvexQp | Class::Socp) {
                Ok(Route::Socp)
            } else {
                Err(incompatible("socp", "a model outside the convex LP/QP/SOCP family"))
            }
        }
    }
}

fn incompatible(selection: &str, detail: &str) -> SolverError {
    SolverError::Backend(format!(
        "pounce solver_selection `{selection}` is incompatible with {detail}"
    ))
}

fn classify(model: &LoweringContext<'_>) -> Class {
    match Structure::of(model.signature()) {
        Some(Structure::Lp) => Class::Lp,
        Some(Structure::Qp) => {
            let sign = objective_sign(model);
            let psd = model
                .objective()
                .as_ref()
                .and_then(|obj| model.quadratic(obj.expr))
                .is_some_and(|q| hessian_is_psd(&q, sign));
            if psd { Class::ConvexQp } else { Class::General }
        }
        Some(Structure::Socp) => {
            let sign = objective_sign(model);
            let convex = model.objective().as_ref().is_none_or(|obj| {
                model.quadratic(obj.expr).is_some_and(|q| hessian_is_psd(&q, sign))
            });
            if convex { Class::Socp } else { Class::General }
        }
        _ => Class::General,
    }
}

fn objective_sign(model: &LoweringContext<'_>) -> f64 {
    if model.objective().as_ref().is_some_and(|o| o.sense == ObjectiveSense::Maximize) {
        -1.0
    } else {
        1.0
    }
}

/// Convert polynomial coefficients to the finite Hessian required by the QP solver.
fn append_hessian(
    terms: &oximo_expr::QuadraticTerms,
    sign: f64,
    output: &mut Vec<Triplet>,
) -> Result<(), SolverError> {
    output.reserve(terms.quadratic().len());
    for entry in terms.checked_hessian_entries() {
        let (row, col, h) = entry?;
        output.push(Triplet::new(row.index(), col.index(), sign * h));
    }

    Ok(())
}

/// POUNCE's safe classifier using the reusable PSD certificate.
fn hessian_is_psd(terms: &oximo_expr::QuadraticTerms, sign: f64) -> bool {
    let n = terms
        .quadratic()
        .iter()
        .flat_map(|(row, col, _)| [row.index(), col.index()])
        .max()
        .map_or(0, |index| index + 1);

    let mut triplets = Vec::with_capacity(terms.quadratic().len());
    for entry in terms.checked_hessian_entries() {
        let Ok((row, column, value)) = entry else { return false };
        triplets.push(Triplet::new(row.index(), column.index(), sign * value));
    }
    pounce_rs::convex::certify_psd_lower_triangle(n, &triplets, PSD_TOL, backend).unwrap_or(false)
}

#[derive(Clone, Debug)]
enum ConstraintMap {
    None,
    Eq(usize),
    Ineq { upper: Option<usize>, lower: Option<usize> },
}

/// One explicit cone's standard-form block in `G`/`h`.
#[derive(Clone, Copy, Debug)]
struct ExplicitSocBlock {
    start: usize,
    size: usize,
    kind: oximo_core::SocKind,
}

#[derive(Clone, Debug)]
pub(crate) struct Problem {
    pub qp: QpProblem,
    pub cones: Vec<ConeSpec>,
    maps: Vec<ConstraintMap>,
    explicit_socs: Vec<Option<ExplicitSocBlock>>,
    sign: f64,
    objective_constant: f64,
}

impl Problem {
    pub(crate) fn refresh(
        &self,
        prepared: &LoweringContext<'_>,
        opts: &PounceOptions,
        change: &oximo_solver::resident::PreparationChange,
    ) -> Result<Option<std::borrow::Cow<'_, Self>>, SolverError> {
        use oximo_core::ParameterTarget;
        use oximo_solver::resident::PreparationChange;
        if matches!(change, PreparationChange::Full) {
            return Ok(None);
        }
        if matches!(change, PreparationChange::Unchanged)
            || matches!(change, PreparationChange::Selected(targets) if targets.is_empty())
        {
            return Ok(Some(std::borrow::Cow::Borrowed(self)));
        }
        if matches!(change,PreparationChange::Selected(targets) if targets.len() > prepared.constraints().algebraic().len().div_ceil(8).max(16))
        {
            // Reassemble dense changes in one streaming pass
            return Ok(None);
        }
        let mut fresh = self.clone();
        if let PreparationChange::Selected(targets) = change {
            for target in targets {
                match target {
                    ParameterTarget::Objective => {
                        fresh.qp.c.fill(0.0);
                        fresh.qp.p_lower.clear();
                        fresh.objective_constant = 0.0;
                        if let Some(o) = prepared.objective() {
                            let q =
                                prepared.require_quadratic(o.expr, || "the objective".into())?;
                            for &(id, c) in q.linear() {
                                fresh.qp.c[id.index()] = fresh.sign * c;
                            }
                            append_hessian(&q, fresh.sign, &mut fresh.qp.p_lower)?;
                            fresh.objective_constant = fresh.sign * q.constant();
                        }
                    }
                    ParameterTarget::VariableBound(id) => {
                        // Detected cones can depend on bound signs.
                        if self.maps.iter().any(|m| matches!(m, ConstraintMap::None)) {
                            return Ok(None);
                        }
                        let v = &prepared.variables()[id.index()];
                        fresh.qp.lb[id.index()] = relaxed_lower(v.lb, opts);
                        fresh.qp.ub[id.index()] = relaxed_upper(v.ub, opts);
                    }
                    ParameterTarget::Algebraic(id) => {
                        let source = &prepared.constraints().algebraic()[id.index()];
                        let Some(terms) = prepared.linear(source.lhs) else {
                            return Ok(None);
                        };
                        match &self.maps[id.index()] {
                            ConstraintMap::Eq(row) => {
                                if !replace_triplet_row(&mut fresh.qp.a, *row, &terms, 1.0) {
                                    return Ok(None);
                                }
                                fresh.qp.b[*row] = source.upper - terms.constant;
                            }
                            ConstraintMap::Ineq { upper, lower } => {
                                if let Some(row) = upper {
                                    if !replace_triplet_row(&mut fresh.qp.g, *row, &terms, 1.0) {
                                        return Ok(None);
                                    }
                                    fresh.qp.h[*row] =
                                        relaxed_row_upper(source.upper, opts) - terms.constant;
                                }
                                if let Some(row) = lower {
                                    if !replace_triplet_row(&mut fresh.qp.g, *row, &terms, -1.0) {
                                        return Ok(None);
                                    }
                                    fresh.qp.h[*row] =
                                        -relaxed_row_lower(source.lower, opts) + terms.constant;
                                }
                            }
                            ConstraintMap::None => return Ok(None),
                        }
                    }
                    ParameterTarget::SecondOrderCone(id) => {
                        if !fresh.refresh_soc(prepared, *id)? {
                            return Ok(None);
                        }
                    }
                    _ => return Ok(None),
                }
            }
        }
        Ok(Some(std::borrow::Cow::Owned(fresh)))
    }

    fn refresh_soc(
        &mut self,
        prepared: &LoweringContext<'_>,
        id: oximo_core::SocConstraintId,
    ) -> Result<bool, SolverError> {
        let source = &prepared.constraints().second_order_cones()[id.index()];
        if !source.active {
            return Ok(true);
        }
        let Some(ExplicitSocBlock { start, size, .. }) =
            self.explicit_socs.get(id.index()).copied().flatten()
        else {
            return Ok(false);
        };
        let form = prepared.explicit_soc(source)?.into_standard();
        if size != form.dimension() {
            return Ok(false);
        }
        for (i, terms) in form.components().enumerate() {
            if !replace_triplet_row(&mut self.qp.g, start + i, terms, -1.0) {
                return Ok(false);
            }
            self.qp.h[start + i] = terms.constant;
        }
        Ok(true)
    }

    pub(crate) fn same_structure(&self, other: &Self) -> bool {
        fn triplets_same(left: &[Triplet], right: &[Triplet]) -> bool {
            left.len() == right.len()
                && left.iter().zip(right).all(|(a, b)| a.row == b.row && a.col == b.col)
        }
        self.qp.n == other.qp.n
            && self.qp.b.len() == other.qp.b.len()
            && self.qp.h.len() == other.qp.h.len()
            && self.cones == other.cones
            && triplets_same(&self.qp.p_lower, &other.qp.p_lower)
            && triplets_same(&self.qp.a, &other.qp.a)
            && triplets_same(&self.qp.g, &other.qp.g)
            && self.qp.lb.iter().zip(&other.qp.lb).all(|(a, b)| a.is_finite() == b.is_finite())
            && self.qp.ub.iter().zip(&other.qp.ub).all(|(a, b)| a.is_finite() == b.is_finite())
    }

    pub(crate) const fn sign(&self) -> f64 {
        self.sign
    }
}

fn replace_triplet_row(
    matrix: &mut [Triplet],
    row: usize,
    terms: &LinearTerms<'_>,
    scale: f64,
) -> bool {
    // `build_problem` and `append_soc` emit triplets in increasing row order.
    let start = matrix.partition_point(|v| v.row < row);
    let end = start + matrix[start..].partition_point(|v| v.row == row);
    let slots = &mut matrix[start..end];
    if slots.len() != terms.coeffs.len()
        || slots.iter().zip(terms.coeffs.iter()).any(|(slot, (id, _))| slot.col != id.index())
    {
        return false;
    }
    for (slot, (_, value)) in slots.iter_mut().zip(terms.coeffs.iter()) {
        slot.val = scale * value;
    }
    true
}

fn push_row(out: &mut Vec<Triplet>, row: usize, terms: &LinearTerms<'_>, scale: f64) {
    out.extend(
        terms.coeffs.iter().map(|&(var, value)| Triplet::new(row, var.index(), scale * value)),
    );
}

/// Extract a proven-convex model into POUNCE's standard form.
#[expect(
    clippy::many_single_char_names,
    reason = "A, b, G, h, c, and n are the conventional standard-form QP symbols"
)]
pub(crate) fn build_problem(
    prepared: &LoweringContext<'_>,
    opts: &PounceOptions,
) -> Result<Problem, SolverError> {
    prepared.ensure_lowers(oximo_solver::prepare::Lowers {
        sos: false,
        ..oximo_solver::prepare::Lowers::ALL
    })?;
    let vars = prepared.variables();
    let n = vars.len();
    let sign = objective_sign(prepared);
    let mut p_lower = Vec::new();
    let mut c = vec![0.0; n];
    let mut objective_constant = 0.0;
    if let Some(obj) = prepared.objective() {
        let q = prepared.quadratic(obj.expr).ok_or_else(|| {
            SolverError::Backend("pounce convex route requires a quadratic objective".into())
        })?;
        append_hessian(&q, sign, &mut p_lower)?;
        for &(var, value) in q.linear() {
            c[var.index()] += sign * value;
        }
        objective_constant = sign * q.constant();
    }

    let model_constraints = prepared.constraints();
    let algebraic = model_constraints.algebraic();
    let mut maps = vec![ConstraintMap::None; algebraic.len()];
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut g = Vec::new();
    let mut h = Vec::new();
    let mut detected: Vec<(usize, SocForm)> = Vec::new();

    for (index, constraint) in algebraic.iter().enumerate() {
        if let Some(terms) = prepared.linear(constraint.lhs) {
            if let Some((Sense::Eq, rhs)) = constraint.as_single() {
                let row = b.len();
                push_row(&mut a, row, &terms, 1.0);
                b.push(rhs - terms.constant);
                maps[index] = ConstraintMap::Eq(row);
                continue;
            }
            let mut upper = None;
            let mut lower = None;
            if constraint.upper.is_finite() {
                let row = h.len();
                push_row(&mut g, row, &terms, 1.0);
                h.push(relaxed_row_upper(constraint.upper, opts) - terms.constant);
                upper = Some(row);
            }
            if constraint.lower.is_finite() {
                let row = h.len();
                push_row(&mut g, row, &terms, -1.0);
                h.push(-(relaxed_row_lower(constraint.lower, opts) - terms.constant));
                lower = Some(row);
            }
            maps[index] = ConstraintMap::Ineq { upper, lower };
        } else if let Some(form) = prepared.detected_soc(constraint) {
            detected.push((index, form.into_standard()));
        } else {
            return Err(SolverError::Backend(format!(
                "constraint {:?} cannot be represented by the selected convex route",
                constraint.name
            )));
        }
    }

    let linear_ineq = h.len();
    let mut cones = Vec::new();
    if linear_ineq > 0 {
        cones.push(ConeSpec::Nonneg(linear_ineq));
    }
    let explicit_socs = append_explicit_socs(prepared, &mut g, &mut h, &mut cones)?;
    for (index, form) in detected {
        maps[index] = ConstraintMap::None;
        append_soc(&mut g, &mut h, &form);
        cones.push(ConeSpec::SecondOrder(form.dimension()));
    }

    Ok(Problem {
        qp: QpProblem {
            n,
            p_lower,
            c,
            a,
            b,
            g,
            h,
            lb: vars.iter().map(|v| relaxed_lower(v.lb, opts)).collect(),
            ub: vars.iter().map(|v| relaxed_upper(v.ub, opts)).collect(),
        },
        cones,
        maps,
        explicit_socs,
        sign,
        objective_constant,
    })
}

fn variable_relaxation_delta(bound: f64, opts: &PounceOptions) -> f64 {
    let Some(factor) = num_value(opts, "bound_relax_factor") else {
        return 0.0;
    };
    if !factor.is_finite() || factor <= 0.0 || !bound.is_finite() {
        return 0.0;
    }
    let cap = num_value(opts, "constr_viol_tol").unwrap_or(1e-4).max(0.0);
    (factor * bound.abs().max(1.0)).min(cap)
}

fn relaxed_lower(bound: f64, opts: &PounceOptions) -> f64 {
    if bound.is_finite() { bound - variable_relaxation_delta(bound, opts) } else { bound }
}

fn relaxed_upper(bound: f64, opts: &PounceOptions) -> f64 {
    if bound.is_finite() { bound + variable_relaxation_delta(bound, opts) } else { bound }
}

fn row_relaxation_delta(bound: f64, opts: &PounceOptions) -> f64 {
    let Some(factor) = num_value(opts, "bound_relax_factor") else {
        return 0.0;
    };
    if !factor.is_finite() || factor <= 0.0 || !bound.is_finite() {
        return 0.0;
    }
    let cap = num_value(opts, "constr_viol_tol").unwrap_or(1e-4).max(0.0);
    let scale = match bound {
        0.0 => 1.0,
        _ => bound.abs(),
    };
    (factor * scale).min(cap)
}

fn relaxed_row_lower(bound: f64, opts: &PounceOptions) -> f64 {
    if bound.is_finite() { bound - row_relaxation_delta(bound, opts) } else { bound }
}

fn relaxed_row_upper(bound: f64, opts: &PounceOptions) -> f64 {
    if bound.is_finite() { bound + row_relaxation_delta(bound, opts) } else { bound }
}

fn append_explicit_socs(
    prepared: &LoweringContext<'_>,
    g: &mut Vec<Triplet>,
    h: &mut Vec<f64>,
    cones: &mut Vec<ConeSpec>,
) -> Result<Vec<Option<ExplicitSocBlock>>, SolverError> {
    let socs = prepared.constraints().second_order_cones();
    let mut blocks = Vec::with_capacity(socs.len());
    for soc in socs {
        if !soc.active {
            blocks.push(None);
            continue;
        }
        // Rotated cones are rewritten as standard cones (`SocForm::into_standard`).
        let form = prepared.explicit_soc(soc)?.into_standard();
        blocks.push(Some(ExplicitSocBlock {
            start: h.len(),
            size: form.dimension(),
            kind: soc.kind(),
        }));
        append_soc(g, h, &form);
        cones.push(ConeSpec::SecondOrder(form.dimension()));
    }
    Ok(blocks)
}

fn append_soc(g: &mut Vec<Triplet>, h: &mut Vec<f64>, form: &SocForm) {
    for term in form.components() {
        let row = h.len();
        push_row(g, row, term, -1.0);
        h.push(term.constant);
    }
}

pub(crate) fn solve(
    model: &ModelCore,
    prepared: &LoweringContext<'_>,
    opts: &PounceOptions,
    route: Route,
) -> Result<SolverResult, SolverError> {
    validate_options(opts)?;
    let problem = build_problem(prepared, opts)?;
    let started = Instant::now();
    let sol = run(&problem, opts, route, None);
    if should_fallback_to_nlp(model, opts, &sol)? {
        return solve_nlp_since_prepared(model, prepared, opts, started);
    }
    let outcome = outcome(&problem, opts, route, &sol);
    Ok(assemble(
        problem.sign,
        outcome,
        started.elapsed(),
        model,
        prepared.arena().parameter_snapshot(),
    ))
}

/// Match POUNCE's automatic fallback policy.
/// An iteration limit is an authoritative convex result. Only a numerical
/// failure gets a second opinion, and only for representations the NLP route
/// can express.
pub(crate) fn should_fallback_to_nlp(
    model: &ModelCore,
    opts: &PounceOptions,
    sol: &QpSolution,
) -> Result<bool, SolverError> {
    Ok(selected_solver(opts)? == PounceSolverSelection::Auto
        && sol.status == QpStatus::NumericalFailure
        && match Structure::of(model.signature()) {
            Some(Structure::Lp) => true,
            Some(Structure::Socp) => !model.has_active_soc_constraints(),
            _ => false,
        })
}

pub(crate) fn validate_options(opts: &PounceOptions) -> Result<(), SolverError> {
    let mut validator = IpoptApplication::new();
    validator.initialize().map_err(|error| {
        SolverError::Backend(format!("pounce option validator initialization failed: {error:?}"))
    })?;
    apply_options(validator.options_mut(), opts, false)?;
    validate_convex_options(opts)
}

pub(crate) fn run(
    problem: &Problem,
    opts: &PounceOptions,
    route: Route,
    warm: Option<&QpWarmStart>,
) -> QpSolution {
    let qp_opts = qp_options(opts);
    let presolve = presolve_enabled(opts);
    match route {
        Route::QpIpm => {
            let qp = &problem.qp;
            match warm {
                Some(w) if same_warm_shape(qp, w) => solve_qp_ipm_warm(qp, &qp_opts, w, backend),
                None if presolve => {
                    solve_presolved(qp, &qp_opts, |qp, opts| solve_qp_ipm(qp, opts, backend)).0
                }
                _ => solve_qp_ipm(qp, &qp_opts, backend),
            }
        }
        Route::QpActiveSet => {
            let engine = active_set_options(opts);
            let mut factory = backend;
            let mut solve =
                |qp: &QpProblem| solve_qp_active_set(qp, &qp_opts, &engine, &mut factory);
            if presolve {
                solve_with_presolve(&problem.qp, solve)
            } else {
                solve(&problem.qp)
            }
        }
        Route::Socp => run_socp(problem, &qp_opts, presolve, warm),
        Route::Nlp => unreachable!("NLP route passed to convex runner"),
    }
}

fn run_socp(
    problem: &Problem,
    opts: &QpOptions,
    presolve: bool,
    warm: Option<&QpWarmStart>,
) -> QpSolution {
    let (expanded, cones) = expand_bounds_for_conic_warm(&problem.qp, &problem.cones);
    if let Some(warm) = warm.filter(|w| same_warm_shape(&expanded, w)) {
        let mut solution = solve_socp_ipm_warm(&expanded, &cones, warm, opts, backend);
        restore_conic_bound_multipliers(&problem.qp, &mut solution);
        return solution;
    }
    if !presolve {
        return solve_socp_ipm(&problem.qp, &problem.cones, opts, backend);
    }
    match presolve_conic(&problem.qp, &problem.cones) {
        PresolveOutcome::Reduced(ps) => {
            let reduced_cones = ps.reduced_cones(&problem.cones);
            let reduced = solve_socp_ipm(&ps.reduced, &reduced_cones, opts, backend);
            ps.postsolve(&reduced)
        }
        PresolveOutcome::Infeasible(_) => empty_solution(&problem.qp, QpStatus::PrimalInfeasible),
        PresolveOutcome::Unbounded => {
            confirm_unbounded(
                &problem.qp,
                |twin| presolve_conic(twin, &problem.cones),
                |qp, reduction| {
                    let opts = feasibility_options(opts, opts.time_limit);
                    match reduction {
                        Some(ps) => {
                            solve_socp_ipm(qp, &ps.reduced_cones(&problem.cones), &opts, backend)
                        }
                        None => solve_socp_ipm(qp, &problem.cones, &opts, backend),
                    }
                },
            )
            .sol
        }
    }
}

fn restore_conic_bound_multipliers(qp: &QpProblem, solution: &mut QpSolution) {
    let mut row = qp.h.len();
    solution.z_lb = vec![0.0; qp.n];
    solution.z_ub = vec![0.0; qp.n];
    for i in 0..qp.n {
        if qp.ub[i].is_finite() {
            solution.z_ub[i] = solution.z.get(row).copied().unwrap_or(0.0);
            row += 1;
        }
        if qp.lb[i].is_finite() {
            solution.z_lb[i] = solution.z.get(row).copied().unwrap_or(0.0);
            row += 1;
        }
    }
}

fn empty_solution(qp: &QpProblem, status: QpStatus) -> QpSolution {
    QpSolution {
        status,
        x: vec![0.0; qp.n],
        y: vec![0.0; qp.b.len()],
        z: vec![0.0; qp.h.len()],
        z_lb: vec![0.0; qp.n],
        z_ub: vec![0.0; qp.n],
        obj: 0.0,
        iters: 0,
        iterates: Vec::new(),
    }
}

fn same_warm_shape(qp: &QpProblem, warm: &QpWarmStart) -> bool {
    warm.x.len() == qp.n && warm.y.len() == qp.b.len() && warm.z.len() == qp.h.len()
}

/// Warm conic solves require bounds to be explicit orthant rows.
pub(crate) fn expand_bounds_for_conic_warm(
    qp: &QpProblem,
    cones: &[ConeSpec],
) -> (QpProblem, Vec<ConeSpec>) {
    let mut out = qp.clone();
    let mut added = 0;
    for i in 0..qp.n {
        if qp.ub[i].is_finite() {
            let row = out.h.len();
            out.g.push(Triplet::new(row, i, 1.0));
            out.h.push(qp.ub[i]);
            added += 1;
        }
        if qp.lb[i].is_finite() {
            let row = out.h.len();
            out.g.push(Triplet::new(row, i, -1.0));
            out.h.push(-qp.lb[i]);
            added += 1;
        }
    }
    out.lb.clear();
    out.ub.clear();
    let mut out_cones = cones.to_vec();
    if added > 0 {
        out_cones.push(ConeSpec::Nonneg(added));
    }
    (out, out_cones)
}

pub(crate) fn outcome(
    problem: &Problem,
    opts: &PounceOptions,
    route: Route,
    sol: &QpSolution,
) -> Outcome {
    let termination = match sol.status {
        QpStatus::Optimal => TerminationStatus::Optimal,
        QpStatus::OptimalInaccurate => TerminationStatus::Feasible,
        QpStatus::PrimalInfeasible => TerminationStatus::Infeasible,
        QpStatus::DualInfeasible => TerminationStatus::Unbounded,
        QpStatus::IterationLimit => TerminationStatus::IterationLimit,
        QpStatus::TimeLimit => TerminationStatus::TimeLimit,
        QpStatus::NumericalFailure => TerminationStatus::NumericError,
    };
    let mut lambda = vec![0.0; problem.maps.len()];
    for (value, map) in lambda.iter_mut().zip(&problem.maps) {
        *value = match map {
            ConstraintMap::None => f64::NAN,
            ConstraintMap::Eq(row) => sol.y.get(*row).copied().unwrap_or(f64::NAN),
            ConstraintMap::Ineq { upper, lower } => {
                upper.map_or(0.0, |r| sol.z.get(r).copied().unwrap_or(f64::NAN))
                    - lower.map_or(0.0, |r| sol.z.get(r).copied().unwrap_or(f64::NAN))
            }
        };
    }
    let mut soc_dual = oximo_solver::SocDuals::new();
    for (index, block) in problem.explicit_socs.iter().enumerate() {
        let Some(block) = block else { continue };
        let Some(z) = sol.z.get(block.start..block.start + block.size) else { continue };
        let id = oximo_core::SocConstraintId(u32::try_from(index).expect("SOC count"));
        soc_dual.insert_from_standard(id, block.kind, z);
    }
    let reduced = Some(sol.z_lb.iter().zip(&sol.z_ub).map(|(l, u)| l - u).collect());
    Outcome {
        has_point: matches!(sol.status, QpStatus::Optimal | QpStatus::OptimalInaccurate),
        termination,
        dual_status: if matches!(sol.status, QpStatus::Optimal) {
            DualStatus::FeasiblePoint
        } else {
            DualStatus::Unknown
        },
        raw_status: format!("{:?}", sol.status),
        x: sol.x.clone(),
        lambda,
        soc_dual,
        reduced,
        objective: Some(sol.obj + problem.objective_constant),
        iterations: u64::try_from(sol.iters).unwrap_or(u64::MAX),
        warm: None,
        raw_log: (opts.universal.verbose == Some(true)).then(|| convex_log(route, sol)),
    }
}

fn convex_log(route: Route, sol: &QpSolution) -> String {
    let mut log = format!(
        "POUNCE convex route: {route:?}\nstatus: {:?}\nNumber of Iterations....: {}\nobjective: {:.16e}\n0 objective function evaluations (specialized convex engine)\n",
        sol.status, sol.iters, sol.obj
    );
    for it in &sol.iterates {
        let _ = writeln!(
            log,
            "iter={} obj={:.9e} inf_pr={:.3e} inf_du={:.3e} mu={:.3e} alpha_pr={:.3e} alpha_du={:.3e}",
            it.iter,
            it.objective,
            it.primal_infeasibility,
            it.dual_infeasibility,
            it.mu,
            it.alpha_primal,
            it.alpha_dual
        );
    }
    let _ = writeln!(log, "EXIT: {:?}", sol.status);
    log
}

pub(crate) fn qp_options(opts: &PounceOptions) -> QpOptions {
    let mut out = QpOptions::default();
    if let Some(value) = opts.tol {
        out.tol = value;
    }
    if let Some(value) = opts.max_iter {
        out.max_iter = value as usize;
    }
    if let Some(value) = num_value(opts, "qp_tau") {
        out.tau = value;
    }
    if let Some(value) = num_value(opts, "qp_tau_max") {
        out.tau_max = value;
    }
    if let Some(value) = num_value(opts, "qp_reg") {
        out.reg = value;
    }
    if let Some(value) = num_value(opts, "qp_infeas_tol") {
        out.infeas_tol = value;
    }
    if let Some(value) = bool_value(opts, "qp_hsde") {
        out.use_hsde = value;
    }
    if let Some(value) = bool_value(opts, "qp_equilibrate") {
        out.equilibrate = value;
    }
    if let Some(value) = bool_value(opts, "qp_crossover") {
        out.crossover = value;
    }
    if let Some(value) = int_value(opts, "qp_gondzio_corr") {
        out.gondzio_max_corr = usize::try_from(value).unwrap_or(0);
    }
    if let Some(value) = str_value(opts, "qp_kkt_col_elim") {
        out.kkt_col_elim = match value.to_ascii_lowercase().as_str() {
            "yes" => KktColElim::Yes,
            "no" => KktColElim::No,
            _ => KktColElim::Auto,
        };
    }
    out.time_limit = opts.universal.time_limit;
    out.collect_iterates = opts.universal.verbose == Some(true);
    out
}

fn active_set_options(opts: &PounceOptions) -> ActiveSetOverrides {
    use pounce_rs::qp::AntiCyclingChoice;
    ActiveSetOverrides {
        max_iter: int_value(opts, "sqp_qp_max_iter").and_then(|v| u32::try_from(v).ok()),
        anti_cycling: str_value(opts, "sqp_qp_anti_cycling").and_then(|v| match v.as_str() {
            "expand" => Some(AntiCyclingChoice::Expand),
            "bland" => Some(AntiCyclingChoice::Bland),
            "none" => Some(AntiCyclingChoice::None),
            _ => None,
        }),
        feas_tol: num_value(opts, "sqp_qp_feas_tol"),
        opt_tol: num_value(opts, "sqp_qp_opt_tol"),
        elastic_gamma: num_value(opts, "sqp_qp_elastic_gamma"),
        use_schur_updates: bool_value(opts, "sqp_qp_use_schur_updates"),
        use_homotopy: bool_value(opts, "sqp_qp_use_homotopy"),
        max_schur_updates_before_refactor: int_value(
            opts,
            "sqp_qp_max_schur_updates_before_refactor",
        )
        .and_then(|v| u32::try_from(v).ok()),
        certify_second_order: bool_value(opts, "sqp_qp_certify_second_order"),
        schur_stable_indefinite: bool_value(opts, "sqp_qp_schur_stable_indefinite"),
    }
}

pub(crate) fn presolve_enabled(opts: &PounceOptions) -> bool {
    bool_value(opts, "qp_presolve").or_else(|| bool_value(opts, "presolve")).unwrap_or(true)
}

fn num_value(opts: &PounceOptions, sought: &str) -> Option<f64> {
    opts.effective_num(sought)
}

fn int_value(opts: &PounceOptions, sought: &str) -> Option<i32> {
    opts.effective_int(sought)
}

fn bool_value(opts: &PounceOptions, sought: &str) -> Option<bool> {
    opts.effective_bool(sought)
}

fn str_value(opts: &PounceOptions, sought: &str) -> Option<String> {
    opts.effective_string(sought)
}

fn validate_convex_options(opts: &PounceOptions) -> Result<(), SolverError> {
    for (name, value) in &opts.extra {
        let normalized = name.to_ascii_lowercase();
        let expected = if matches!(
            normalized.as_str(),
            "qp_tau" | "qp_tau_max" | "qp_reg" | "qp_infeas_tol"
        ) {
            Some("number")
        } else if normalized == "qp_gondzio_corr" {
            Some("integer")
        } else if matches!(
            normalized.as_str(),
            "qp_hsde" | "qp_equilibrate" | "qp_crossover" | "qp_presolve"
        ) {
            Some("boolean")
        } else {
            None
        };
        let valid = match expected {
            Some("number") => matches!(value, PounceOptionValue::Num(_)),
            Some("integer") => matches!(value, PounceOptionValue::Int(_)),
            Some("boolean") => {
                matches!(value, PounceOptionValue::Bool(_))
                    || matches!(value, PounceOptionValue::Str(v) if ["yes", "no", "true", "false", "on", "off"].iter().any(|text| v.eq_ignore_ascii_case(text)))
            }
            _ => true,
        };
        if !valid {
            return Err(SolverError::Backend(format!(
                "pounce option `{name}` must be a {}",
                expected.expect("expected kind exists when invalid")
            )));
        }
    }
    let numeric = [
        ("qp_tau", 0.0, 1.0, true),
        ("qp_tau_max", 0.0, 1.0, true),
        ("qp_reg", 0.0, f64::INFINITY, false),
        ("qp_infeas_tol", 0.0, f64::INFINITY, true),
        ("sqp_qp_feas_tol", 0.0, f64::INFINITY, true),
        ("sqp_qp_opt_tol", 0.0, f64::INFINITY, true),
        ("sqp_qp_elastic_gamma", 0.0, f64::INFINITY, true),
    ];
    for (name, lower, upper, strict) in numeric {
        if let Some(value) = num_value(opts, name) {
            let lower_ok = if strict { value > lower } else { value >= lower };
            if !value.is_finite() || !lower_ok || value >= upper {
                return Err(SolverError::Backend(format!(
                    "pounce rejected option `{name}`: value {value} is outside its valid range"
                )));
            }
        }
    }
    if let Some(value) = int_value(opts, "qp_gondzio_corr")
        && !(0..=10).contains(&value)
    {
        return Err(SolverError::Backend(
            "pounce rejected option `qp_gondzio_corr`: value must be between 0 and 10".into(),
        ));
    }
    if let (Some(tau), Some(tau_max)) = (num_value(opts, "qp_tau"), num_value(opts, "qp_tau_max"))
        && tau_max < tau
    {
        return Err(SolverError::Backend(
            "pounce rejected option `qp_tau_max`: it must be at least qp_tau".into(),
        ));
    }
    if let Some(value) = str_value(opts, "sqp_qp_anti_cycling")
        && !matches!(value.as_str(), "expand" | "bland" | "none")
    {
        return Err(SolverError::Backend(format!(
            "pounce rejected option `sqp_qp_anti_cycling`: `{value}` is invalid"
        )));
    }
    Ok(())
}

pub(crate) fn warm_from_solution(route: Route, problem: &Problem, sol: &QpSolution) -> QpWarmStart {
    if route == Route::Socp {
        let (expanded, _) = expand_bounds_for_conic_warm(&problem.qp, &problem.cones);
        let mut z = sol.z.clone();
        if z.len() == problem.qp.h.len() {
            for i in 0..problem.qp.n {
                if problem.qp.ub[i].is_finite() {
                    z.push(sol.z_ub.get(i).copied().unwrap_or(0.0));
                }
                if problem.qp.lb[i].is_finite() {
                    z.push(sol.z_lb.get(i).copied().unwrap_or(0.0));
                }
            }
        }
        debug_assert_eq!(z.len(), expanded.h.len());
        QpWarmStart { x: sol.x.clone(), y: sol.y.clone(), z, z_lb: Vec::new(), z_ub: Vec::new() }
    } else {
        QpWarmStart::from_solution(sol)
    }
}

/// Resident active-set session.
pub(crate) struct ActivePersistent {
    session: pounce_rs::convex::ActiveSetSession,
    engine: ActiveSetOverrides,
    presolve: bool,
}

/// Resident convex-IPM session. POUNCE owns the retained presolve transform
/// and projects each original-space warm point through it.
pub(crate) struct IpmPersistent {
    session: ConvexPresolveSession,
}

impl IpmPersistent {
    pub(crate) fn new() -> Self {
        Self { session: ConvexPresolveSession::new() }
    }

    pub(crate) fn solve(
        &mut self,
        problem: &Problem,
        opts: &PounceOptions,
        warm: Option<&QpWarmStart>,
    ) -> QpSolution {
        self.session.set_presolve(presolve_enabled(opts));
        self.session.solve(&problem.qp, warm, &qp_options(opts), backend)
    }

    #[cfg(test)]
    pub(crate) fn last_reused_transform(&self) -> bool {
        self.session.last_reused_transform()
    }
}

impl ActivePersistent {
    pub(crate) fn new() -> Self {
        let engine = ActiveSetOverrides::default();
        let presolve = true;
        let session = pounce_rs::convex::ActiveSetSession::new(backend)
            .with_engine_overrides(engine)
            .with_presolve(presolve);
        Self { session, engine, presolve }
    }

    pub(crate) fn solve(&mut self, problem: &Problem, opts: &PounceOptions) -> QpSolution {
        let engine = active_set_options(opts);
        let presolve = presolve_enabled(opts);
        if engine != self.engine || presolve != self.presolve {
            self.session = pounce_rs::convex::ActiveSetSession::new(backend)
                .with_engine_overrides(engine)
                .with_presolve(presolve);
            self.engine = engine;
            self.presolve = presolve;
        }
        self.session.set_options(qp_options(opts));
        self.session.solve(&problem.qp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oximo_core::{Model, constraint, objective, variable};

    #[test]
    fn objective_hessian_checks_conversion_before_using_a_solver_matrix() {
        use oximo_expr::{QuadraticTerms, VarId};
        let terms = QuadraticTerms::from_coefficients(
            vec![(VarId(0), VarId(0), 3.0), (VarId(1), VarId(0), 5.0)],
            Vec::new(),
            0.0,
        )
        .unwrap();
        let mut matrix = Vec::new();
        append_hessian(&terms, -1.0, &mut matrix).unwrap();
        assert_eq!(
            matrix.iter().map(|entry| (entry.row, entry.col, entry.val)).collect::<Vec<_>>(),
            [(0, 0, -6.0), (1, 0, -5.0)]
        );

        let terms =
            QuadraticTerms::from_coefficients(vec![(VarId(0), VarId(0), 1e308)], Vec::new(), 0.0)
                .unwrap();
        assert!(!hessian_is_psd(&terms, 1.0));
        assert!(matches!(
            append_hessian(&terms, 1.0, &mut Vec::new()).unwrap_err(),
            SolverError::Hessian(error)
                if error.kind == oximo_expr::HessianConversionErrorKind::DiagonalOverflow
        ));
    }

    #[test]
    fn row_replacement_updates_only_the_requested_row() {
        use oximo_expr::VarId;

        let terms = LinearTerms::owned(vec![(VarId(0), 3.0), (VarId(2), 5.0)], 0.0);
        for row in [0, 2, 4] {
            let mut matrix = Vec::new();
            for index in [0, 2, 4] {
                matrix.extend([Triplet::new(index, 0, 1.0), Triplet::new(index, 2, 2.0)]);
            }

            assert!(replace_triplet_row(&mut matrix, row, &terms, -2.0));
            let actual: Vec<_> = matrix.iter().map(|v| (v.row, v.col, v.val)).collect();
            let expected: Vec<_> = [0, 2, 4]
                .into_iter()
                .flat_map(|index| {
                    let values = if index == row { [-6.0, -10.0] } else { [1.0, 2.0] };
                    [(index, 0, values[0]), (index, 2, values[1])]
                })
                .collect();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn row_replacement_rejects_structure_changes_without_mutation() {
        use oximo_expr::VarId;

        for coeffs in [
            vec![],
            vec![(VarId(0), 3.0)],
            vec![(VarId(0), 3.0), (VarId(1), 5.0)],
            vec![(VarId(0), 3.0), (VarId(2), 5.0), (VarId(3), 7.0)],
        ] {
            let mut matrix = [Triplet::new(2, 0, 1.0), Triplet::new(2, 2, 2.0)];
            let terms = LinearTerms::owned(coeffs, 0.0);
            assert!(!replace_triplet_row(&mut matrix, 2, &terms, -1.0));
            assert_eq!(matrix.map(|v| (v.row, v.col, v.val)), [(2, 0, 1.0), (2, 2, 2.0)]);
        }
    }

    #[test]
    fn row_replacement_accepts_missing_rows_only_for_empty_coefficients() {
        use oximo_expr::VarId;

        let empty = LinearTerms::default();
        let nonempty = LinearTerms::owned(vec![(VarId(0), 3.0)], 0.0);
        for row in [0, 2, 4, usize::MAX] {
            let mut matrix = [Triplet::new(1, 0, 1.0), Triplet::new(3, 0, 2.0)];
            assert!(replace_triplet_row(&mut matrix, row, &empty, 1.0));
            assert!(!replace_triplet_row(&mut matrix, row, &nonempty, 1.0));
            assert_eq!(matrix.map(|v| (v.row, v.col, v.val)), [(1, 0, 1.0), (3, 0, 2.0)]);
        }
        assert!(replace_triplet_row(&mut [], 0, &empty, 1.0));
        assert!(!replace_triplet_row(&mut [], 0, &nonempty, 1.0));
    }

    #[test]
    fn structural_routes_do_not_request_convexity_classification() {
        use PounceAlgorithm::{ActiveSetSqp, InteriorPoint};
        use PounceSolverSelection::{Auto, LpIpm, Nlp};

        for (structure, selection, algorithm, has_soc, expected) in [
            (Some(Structure::Qp), Nlp, InteriorPoint, false, Some(Route::Nlp)),
            (Some(Structure::Socp), Nlp, InteriorPoint, true, None),
            (Some(Structure::Qp), Auto, ActiveSetSqp, false, Some(Route::Nlp)),
            (Some(Structure::Socp), Auto, ActiveSetSqp, true, None),
            (Some(Structure::Lp), LpIpm, InteriorPoint, false, Some(Route::QpIpm)),
            (Some(Structure::Qp), LpIpm, InteriorPoint, false, None),
        ] {
            let result = select_route(structure, selection, algorithm, has_soc, || {
                panic!("structural route should not classify the Hessian")
            });
            assert_eq!(result.ok(), expected);
        }
    }

    #[test]
    fn relaxation_uses_distinct_variable_and_scale_relative_row_formulas() {
        let opts = PounceOptions::default().bound_relax_factor(1e-8).constr_viol_tol(1e-4);

        for (actual, expected) in [
            (variable_relaxation_delta(2e-12, &opts), 1e-8),
            (row_relaxation_delta(2e-12, &opts), 2e-20),
            (row_relaxation_delta(20_000.0, &opts), 1e-4),
            (row_relaxation_delta(0.0, &opts), 1e-8),
        ] {
            assert!((actual - expected).abs() <= expected * f64::EPSILON);
        }

        for invalid in [
            PounceOptions::default(),
            PounceOptions::default().bound_relax_factor(0.0),
            PounceOptions::default().bound_relax_factor(-1.0),
            PounceOptions::default().bound_relax_factor(f64::NAN),
        ] {
            assert!(variable_relaxation_delta(1.0, &invalid).abs() <= f64::EPSILON);
            assert!(row_relaxation_delta(1.0, &invalid).abs() <= f64::EPSILON);
        }
        assert!(variable_relaxation_delta(f64::INFINITY, &opts).abs() <= f64::EPSILON);
        assert!(row_relaxation_delta(f64::NEG_INFINITY, &opts).abs() <= f64::EPSILON);
    }

    #[test]
    fn build_problem_applies_relaxations_to_variables_and_rows() {
        let model = Model::untyped("relaxed_problem");
        variable!(model, -2.0 <= x <= 3.0);
        constraint!(model, band, -4.0 <= x <= 5.0);
        objective!(model, Min, x.powi(2));

        let opts = PounceOptions::default().bound_relax_factor(0.1).constr_viol_tol(0.2);
        let problem = build_problem(&LoweringContext::new(&model).unwrap(), &opts).unwrap();

        assert_eq!(problem.qp.lb, [-2.2]);
        assert_eq!(problem.qp.ub, [3.2]);
        assert_eq!(problem.qp.h, [5.2, 4.2]);
    }

    #[test]
    fn convex_options_translate_and_validate_new_controls() {
        let opts = PounceOptions::default()
            .tol(1e-7)
            .max_iter(17)
            .qp_tau(0.2)
            .qp_tau_max(0.8)
            .qp_reg(1e-9)
            .qp_infeas_tol(1e-6)
            .qp_hsde(true)
            .qp_equilibrate(false)
            .qp_crossover(false)
            .qp_gondzio_corr(3)
            .sqp_qp_certify_second_order(true);
        let qp = qp_options(&opts);
        assert!((qp.tol - 1e-7).abs() <= f64::EPSILON);
        assert_eq!(qp.max_iter, 17);
        assert_eq!(qp.gondzio_max_corr, 3);
        assert!(qp.use_hsde);
        assert!(!qp.equilibrate);
        assert!(!qp.crossover);

        let active = active_set_options(&opts);
        assert_eq!(active.certify_second_order, Some(true));

        assert!(
            validate_convex_options(&PounceOptions::default().set("qp_gondzio_corr", "3")).is_err()
        );
        assert!(
            validate_convex_options(&PounceOptions::default().set("qp_gondzio_corr", -1)).is_err()
        );
        validate_convex_options(&opts).unwrap();
    }

    #[test]
    fn kkt_column_elimination_reaches_the_solver_options() {
        assert_eq!(qp_options(&PounceOptions::default()).kkt_col_elim, KktColElim::Auto);
        for (value, expected) in [
            ("auto", KktColElim::Auto),
            ("yes", KktColElim::Yes),
            ("YES", KktColElim::Yes),
            ("no", KktColElim::No),
        ] {
            let opts = PounceOptions::default().qp_kkt_col_elim(value);
            validate_options(&opts).unwrap();
            assert_eq!(qp_options(&opts).kkt_col_elim, expected, "{value}");
        }
        assert!(validate_options(&PounceOptions::default().qp_kkt_col_elim("always")).is_err());
    }

    #[test]
    fn convex_option_names_ignore_case_when_validating_value_types() {
        for (name, valid, invalid) in [
            ("qp_tau", PounceOptionValue::Num(0.2), PounceOptionValue::Bool(true)),
            ("qp_tau_max", PounceOptionValue::Num(0.8), PounceOptionValue::Int(1)),
            ("qp_reg", PounceOptionValue::Num(1e-9), PounceOptionValue::from("1e-9")),
            ("qp_infeas_tol", PounceOptionValue::Num(1e-6), PounceOptionValue::Bool(false)),
            ("qp_gondzio_corr", PounceOptionValue::Int(3), PounceOptionValue::Num(3.0)),
            ("qp_hsde", PounceOptionValue::Bool(true), PounceOptionValue::Int(1)),
            ("qp_equilibrate", PounceOptionValue::Bool(false), PounceOptionValue::Num(0.0)),
            ("qp_crossover", PounceOptionValue::Bool(true), PounceOptionValue::from("invalid")),
            ("qp_presolve", PounceOptionValue::Bool(false), PounceOptionValue::Int(0)),
        ] {
            for name in [name.to_owned(), name.to_ascii_uppercase(), name.replacen("qp", "Qp", 1)] {
                validate_convex_options(&PounceOptions::default().set(&name, valid.clone()))
                    .unwrap();
                assert!(
                    validate_convex_options(&PounceOptions::default().set(&name, invalid.clone()))
                        .is_err(),
                    "{name} accepted {invalid:?}"
                );
            }
        }
    }

    #[test]
    fn convex_boolean_strings_ignore_case() {
        for name in ["qp_hsde", "qp_equilibrate", "qp_crossover", "qp_presolve"] {
            for (value, expected) in [
                ("yes", true),
                ("true", true),
                ("on", true),
                ("no", false),
                ("false", false),
                ("off", false),
            ] {
                for value in [
                    value.to_owned(),
                    value.to_ascii_uppercase(),
                    format!("{}{}", value[..1].to_ascii_uppercase(), &value[1..]),
                ] {
                    let opts = PounceOptions::default().set(name, value.as_str());
                    validate_convex_options(&opts).unwrap();
                    assert_eq!(bool_value(&opts, name), Some(expected));
                }
            }
        }
    }

    #[test]
    fn outcome_maps_qp_time_limit() {
        let model = Model::untyped("time_limit_outcome");
        variable!(model, x >= 0.0);
        objective!(model, Min, x);
        let problem =
            build_problem(&LoweringContext::new(&model).unwrap(), &PounceOptions::default())
                .unwrap();
        let solution = QpSolution {
            status: QpStatus::TimeLimit,
            x: vec![1.0],
            y: Vec::new(),
            z: Vec::new(),
            z_lb: vec![0.0],
            z_ub: vec![0.0],
            obj: 1.0,
            iters: 2,
            iterates: Vec::new(),
        };

        let result = outcome(&problem, &PounceOptions::default(), Route::QpIpm, &solution);
        assert_eq!(result.termination, TerminationStatus::TimeLimit);
        assert_eq!(result.iterations, 2);
    }
    #[test]
    fn refresh_rebuilds_for_a_missing_active_soc_mapping() {
        use oximo_core::prelude::*;
        use oximo_solver::resident::PreparationChange;
        let m = Model::untyped("missing active SOC mapping");

        param!(m, p = 1.0);
        variable!(m, -2.0 <= x <= 2.0);
        param!(m, radius = 3.0);
        soc_constraint!(m, cone, [p * x] <= radius);
        objective!(m, Max, x);

        let prepared = LoweringContext::new(&m).unwrap();
        let change = PreparationChange::Selected(
            vec![oximo_core::ParameterTarget::SecondOrderCone(oximo_core::SocConstraintId(0))]
                .into(),
        );
        let opts = PounceOptions::default();
        let mut problem = build_problem(&prepared, &opts).unwrap();
        assert!(matches!(
            problem.refresh(&prepared, &opts, &PreparationChange::Unchanged).unwrap(),
            Some(std::borrow::Cow::Borrowed(_))
        ));

        let block = problem.explicit_socs[0].take();
        assert!(problem.refresh(&prepared, &opts, &change).unwrap().is_none());

        problem.explicit_socs[0] = block.map(|block| ExplicitSocBlock { size: 3, ..block });
        assert!(problem.refresh(&prepared, &opts, &change).unwrap().is_none());
    }
}
