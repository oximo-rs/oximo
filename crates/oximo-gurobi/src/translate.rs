use oximo_solver::SolutionValues;
use oximo_solver::prepare::{AffineTerms, LoweringContext, PreparedExpressions};
use oximo_solver::reconstruct::{ObjectiveTransform, finalize_result};
use std::ffi::CString;
use std::time::Instant;

use gurobi_rs::expr::LinExpr;
use gurobi_rs::prelude::*;
use oximo_core::{
    AlgebraicConstraint, ConstraintId, Domain, IndicatorConstraint, IndicatorConstraintId, Model,
    ModelId, ModelKind, ObjectiveSense, ResolvedVariable, Sense, SocConstraint, SocConstraintId,
    SocForm, SosConstraint, SosConstraintId, SosType, VarId, var_name,
};
use oximo_expr::{ExprId, LinearTerms, QuadraticTerms, describe_nonlinear_term};
use oximo_solver::{
    DualStatus, Iis, PrimalStatus, SolutionPoint, SolverError, SolverResult, TerminationStatus,
    VarBoundKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::GurobiOptions;
use crate::nonlinear::{
    Col, Flushed, GeneratedConstraint, Lowered, LoweredExpr, LoweringCtx, RowSpec,
    first_native_index, flush, lower_root, merged_linear, merged_quadratic, validate_supported,
};
use crate::options::apply as apply_options;
use crate::upload::{
    Batch, LinearRows, QuadRows, RangeRows, Split, Weight, add_columns, build_batch, chunked,
    cname, concat, model_column, name_refs, native_sense,
};

pub(crate) fn map_gurobi_err(e: gurobi_rs::Error) -> SolverError {
    SolverError::Backend(format!("Gurobi: {e}"))
}

/// Translate `model` into a Gurobi model, solve, and return the generic
/// [`SolverResult`].
///
/// # Errors
///
/// Returns a [`SolverError`] if the model is unsupported, contains nonlinear
/// expressions Gurobi cannot represent, or if Gurobi reports an error during
/// setup or optimization.
///
/// # Panics
///
/// Panics if model variable or constraint indices overflow `u32`.
pub fn solve(model: &Model, opts: &GurobiOptions) -> Result<SolverResult, SolverError> {
    let prepared = prepare_model(model)?;
    let validated = validate_prepared(model, &prepared)?;
    let kind = prepared.kind();
    let env = default_env()?;
    let mut built = build_validated(model, opts, &env, validated, false)?;
    drop(prepared);
    run_and_collect(&mut built, kind, model)
}

/// Create the default Gurobi [`Env`].
pub(crate) fn default_env() -> Result<Env, SolverError> {
    Env::new("").map_err(|e| SolverError::Backend(format!("Gurobi env: {e}")))
}

/// A built Gurobi model plus the handles needed to read its solution and to drive
/// incremental re-solves.
pub(crate) struct Built {
    pub model_id: ModelId,
    pub parameters: oximo_solver::ParameterSnapshot,
    pub model: gurobi_rs::Model,
    pub vars: Vec<gurobi_rs::Var>,
    pub constrs: Vec<ConstraintHandle>,
    pub objective_generated: Vec<GeneratedConstraint>,
    pub objective_variables: Vec<gurobi_rs::Var>,
    aux_counter: u32,
    pub soc_rows: Vec<SocHandle>,
    soc_direct_heads: FxHashSet<VarId>,
    pub sos: Vec<(SosConstraintId, gurobi_rs::SOS)>,
    pub indicators: Vec<(IndicatorConstraintId, Vec<gurobi_rs::GenConstr>)>,
    pub obj_constant: f64,
    pub has_semi: bool,
}

impl Built {
    /// Refresh a polynomial objective without rebuilding generated entities.
    fn refresh_polynomial_objective(
        &mut self,
        prepared: &LoweringContext<'_>,
    ) -> Result<bool, SolverError> {
        if !self.objective_generated.is_empty() || !self.objective_variables.is_empty() {
            return Ok(false);
        }

        let Some(objective) = prepared.objective() else { return Ok(false) };
        let affine = prepared.linear(objective.expr);
        let quadratic =
            if affine.is_none() { prepared.quadratic_once(objective.expr) } else { None };
        let (linear, constant) = if let Some(terms) = &affine {
            (terms.coeffs.as_ref(), terms.constant)
        } else if let Some(terms) = &quadratic {
            (terms.linear(), terms.constant())
        } else {
            return Ok(false);
        };

        let mut costs = vec![0.0; self.vars.len()];
        for &(variable, coefficient) in linear {
            costs[variable.index()] += coefficient;
        }

        self.model.del_qpterms().map_err(map_gurobi_err)?;
        if let Some(terms) = &quadratic
            && !terms.quadratic().is_empty()
        {
            self.model
                .add_qpterms(sparse_quadratic_terms(terms, &self.vars))
                .map_err(map_gurobi_err)?;
        }

        self.model
            .set_obj_attr_batch(attr::Obj, self.vars.iter().copied().zip(costs))
            .map_err(map_gurobi_err)?;
        self.model.set_attr(attr::ObjCon, constant).map_err(map_gurobi_err)?;
        let sense = match objective.sense {
            ObjectiveSense::Minimize => ModelSense::Minimize,
            ObjectiveSense::Maximize => ModelSense::Maximize,
        };
        self.model.set_attr(attr::ModelSense, sense).map_err(map_gurobi_err)?;
        self.obj_constant = 0.0;

        Ok(true)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one update or replacement case per native source kind"
    )]
    pub(crate) fn refresh(
        &mut self,
        prepared: &LoweringContext<'_>,
        change: &oximo_solver::resident::PreparationChange,
    ) -> Result<bool, SolverError> {
        use oximo_core::ParameterTarget;
        use oximo_solver::resident::PreparationChange;
        if matches!(change, PreparationChange::Full) || self.has_semi {
            return Ok(false);
        }
        if let PreparationChange::Selected(targets) = change {
            let replacements = targets
                .iter()
                .filter(|target| match target {
                    ParameterTarget::Algebraic(id) => {
                        let row = &prepared.constraints().algebraic()[id.index()];
                        let group = &self.constrs[id.index()];
                        row.active
                            && (group.coefficients.is_none()
                                || !group.variables.is_empty()
                                || !group.generated.is_empty()
                                || row.as_single().is_none()
                                || oximo_expr::classify(prepared.arena(), row.lhs)
                                    != oximo_expr::ExprClass::Linear)
                    }
                    ParameterTarget::SecondOrderCone(id) => {
                        prepared.constraints().second_order_cones()[id.index()].active
                    }
                    ParameterTarget::Indicator(id) => {
                        prepared.constraints().indicators()[id.index()].active
                    }
                    _ => false,
                })
                .count();
            if replacements > 16 {
                let groups = self
                    .constrs
                    .iter()
                    .filter(|g| !g.rows.is_empty() || !g.generated.is_empty())
                    .count()
                    + self.soc_rows.len()
                    + self.indicators.len();
                if replacements > groups.div_ceil(8).max(16) {
                    // Repeated compaction per group scales poorly for dense
                    // replacements. Rebuild large batches with the retained env.
                    // TODO: batch deletion/recreation before relaxing this policy.
                    return Ok(false);
                }
            }
            let mut coefficients = Vec::new();
            let mut right_hand_sides = Vec::new();
            let mut lower_bounds = Vec::new();
            let mut upper_bounds = Vec::new();
            for target in targets {
                match target {
                    ParameterTarget::Objective => {
                        if self.refresh_polynomial_objective(prepared)? {
                            continue;
                        }
                        self.model
                            .set_objective(LinExpr::new(), ModelSense::Minimize)
                            .map_err(map_gurobi_err)?;
                        remove_generated(
                            &mut self.model,
                            std::mem::take(&mut self.objective_generated),
                        )?;
                        for variable in self.objective_variables.drain(..) {
                            self.model.remove(variable).map_err(map_gurobi_err)?;
                        }
                        self.model.update().map_err(map_gurobi_err)?;
                        if let Some(o) = prepared.objective() {
                            let (constant, generated, variables) = set_objective(
                                prepared,
                                o.expr,
                                o.sense,
                                &mut self.model,
                                &self.vars,
                                &mut self.aux_counter,
                            )?;
                            self.obj_constant = constant;
                            self.objective_generated = generated;
                            self.objective_variables = variables;
                        }
                    }
                    ParameterTarget::VariableBound(id) => {
                        let v = &prepared.variables()[id.index()];
                        if v.lb < 0.0 && self.soc_direct_heads.contains(id) {
                            return Ok(false);
                        }
                        lower_bounds.push((self.vars[id.index()], v.lb));
                        upper_bounds.push((self.vars[id.index()], v.ub));
                    }
                    ParameterTarget::Algebraic(id) => {
                        let source = &prepared.constraints().algebraic()[id.index()];
                        if !source.active {
                            continue;
                        }
                        let handle = &mut self.constrs[id.index()];
                        if let (Some(terms), Some(previous), Some((_, rhs)), [GurobiRow::Lin(row)]) = (
                            prepared.linear(source.lhs),
                            &handle.coefficients,
                            source.as_single(),
                            handle.rows.as_slice(),
                        ) && handle.variables.is_empty()
                            && handle.generated.is_empty()
                        {
                            let mut values = FxHashMap::default();
                            for &(id, _) in previous {
                                values.insert(id, 0.0);
                            }
                            for &(id, c) in terms.coeffs.iter() {
                                *values.entry(id).or_insert(0.0) += c;
                            }
                            coefficients.extend(
                                values.into_iter().map(|(id, c)| (self.vars[id.index()], *row, c)),
                            );
                            right_hand_sides.push((*row, rhs - terms.constant));
                            handle.coefficients = Some(terms.coeffs.to_vec());
                        } else {
                            let old = std::mem::replace(
                                handle,
                                ConstraintHandle {
                                    rows: vec![],
                                    generated: vec![],
                                    variables: vec![],
                                    coefficients: None,
                                },
                            );
                            for row in old.rows {
                                match row {
                                    GurobiRow::Lin(row) => self.model.remove(row),
                                    GurobiRow::Quad(row) => self.model.remove(row),
                                }
                                .map_err(map_gurobi_err)?;
                            }
                            remove_generated(&mut self.model, old.generated)?;
                            for v in old.variables {
                                self.model.remove(v).map_err(map_gurobi_err)?;
                            }
                            self.model.update().map_err(map_gurobi_err)?;
                            let mut replacement = add_constraints(
                                prepared,
                                std::slice::from_ref(source),
                                &mut self.model,
                                &self.vars,
                                &mut self.aux_counter,
                                true,
                                Some(false),
                            )?;
                            self.constrs[id.index()] = replacement.pop().expect("one source group");
                        }
                    }
                    ParameterTarget::SecondOrderCone(id) => {
                        let source = &prepared.constraints().second_order_cones()[id.index()];
                        if !source.active {
                            continue;
                        }
                        let Some(position) = self.soc_rows.iter().position(|h| h.id == *id) else {
                            return Ok(false);
                        };
                        {
                            let old = self.soc_rows.remove(position);
                            self.model.remove(old.quadratic).map_err(map_gurobi_err)?;
                            for (aux, link) in old.links {
                                self.model.remove(link).map_err(map_gurobi_err)?;
                                self.model.remove(aux).map_err(map_gurobi_err)?;
                            }
                            self.model.update().map_err(map_gurobi_err)?;
                            let source = &prepared.constraints().second_order_cones()[id.index()];
                            let mut handles = add_soc_rows(
                                prepared,
                                prepared.variables(),
                                std::slice::from_ref(source),
                                &mut self.model,
                                &self.vars,
                                Some(false),
                            )?;
                            let Some(mut handle) = handles.pop() else {
                                return Ok(false);
                            };
                            handle.id = *id;
                            self.soc_rows.insert(position, handle);
                            self.soc_direct_heads = direct_soc_heads(&self.soc_rows);
                        }
                    }
                    ParameterTarget::Indicator(id) => {
                        let source = &prepared.constraints().indicators()[id.index()];
                        if !source.active {
                            continue;
                        }
                        let Some(position) =
                            self.indicators.iter().position(|(source, _)| source == id)
                        else {
                            return Ok(false);
                        };
                        {
                            let (_, old) = self.indicators.remove(position);
                            for row in old {
                                self.model.remove(row).map_err(map_gurobi_err)?;
                            }
                            self.model.update().map_err(map_gurobi_err)?;
                            let source = &prepared.constraints().indicators()[id.index()];
                            let mut handles = add_indicator_constraints(
                                prepared,
                                std::slice::from_ref(source),
                                &mut self.model,
                                &self.vars,
                            )?;
                            let Some((_, handles)) = handles.pop() else {
                                return Ok(false);
                            };
                            self.indicators.insert(position, (*id, handles));
                        }
                    }
                    _ => return Ok(false),
                }
            }
            self.model.set_coeffs(coefficients).map_err(map_gurobi_err)?;
            self.model.set_obj_attr_batch(attr::RHS, right_hand_sides).map_err(map_gurobi_err)?;
            self.model.set_obj_attr_batch(attr::LB, lower_bounds).map_err(map_gurobi_err)?;
            self.model.set_obj_attr_batch(attr::UB, upper_bounds).map_err(map_gurobi_err)?;
        }
        self.model.update().map_err(map_gurobi_err)?;
        self.parameters = prepared.arena().parameter_snapshot();
        Ok(true)
    }
}

fn remove_generated(
    model: &mut gurobi_rs::Model,
    rows: Vec<GeneratedConstraint>,
) -> Result<(), SolverError> {
    for row in rows {
        match row {
            GeneratedConstraint::Linear(row) => model.remove(row),
            GeneratedConstraint::Quadratic(row) => model.remove(row),
            GeneratedConstraint::General(row) => model.remove(row),
        }
        .map_err(map_gurobi_err)?;
    }
    Ok(())
}

/// Translate `model` into a configured-but-unsolved Gurobi model.
///
/// # Errors
///
/// Returns a [`SolverError`] if the model contains nonlinear expressions Gurobi
/// cannot represent or Gurobi reports an error during setup.
#[cfg(any(test, feature = "benchmark-support"))]
pub(crate) fn build(model: &Model, opts: &GurobiOptions, env: &Env) -> Result<Built, SolverError> {
    let prepared = prepare_model(model)?;
    let validated = validate_prepared(model, &prepared)?;
    build_validated(model, opts, env, validated, false)
}

#[cfg(test)]
pub(crate) fn build_prepared(
    model: &Model,
    opts: &GurobiOptions,
    env: &Env,
    prepared: &LoweringContext<'_>,
) -> Result<Built, SolverError> {
    let validated = validate_prepared(model, prepared)?;
    build_validated(model, opts, env, validated, true)
}

/// Proof that capability and operator checks completed before native mutation.
#[derive(Debug)]
pub(crate) struct ValidatedPreparation<'p, 'm>(&'p LoweringContext<'m>);

pub(crate) fn validate_declarations(model: &Model) -> Result<(), SolverError> {
    // Keep complete compatibility diagnostics when no context can be captured.
    if model.ensure_objective_declared().is_err() || model.has_unreformulated_gdp() {
        crate::PROFILE.check_model(model).into_result()?;
    }

    Ok(())
}

fn prepare_model(model: &Model) -> Result<LoweringContext<'_>, SolverError> {
    validate_declarations(model)?;
    LoweringContext::new(model)
}

impl<'m> std::ops::Deref for ValidatedPreparation<'_, 'm> {
    type Target = LoweringContext<'m>;
    fn deref(&self) -> &Self::Target {
        self.0
    }
}

pub(crate) fn validate_prepared<'p, 'm>(
    model: &Model,
    prepared: &'p LoweringContext<'m>,
) -> Result<ValidatedPreparation<'p, 'm>, SolverError> {
    crate::PROFILE.check_prepared(model, prepared)?.into_result()?;
    validate_model_operators(prepared)?;
    if model.has_active_psd_constraints() {
        return Err(SolverError::UnsupportedConstraint("PSD"));
    }

    Ok(ValidatedPreparation(prepared))
}

pub(crate) fn build_validated(
    model: &Model,
    opts: &GurobiOptions,
    env: &Env,
    validated: ValidatedPreparation<'_, '_>,
    retain_coefficients: bool,
) -> Result<Built, SolverError> {
    let prepared = validated.0;
    let parallel = opts.parallel_build;
    let kind = prepared.kind();
    let nonlinear_kind = matches!(
        kind,
        ModelKind::QP
            | ModelKind::MIQP
            | ModelKind::QCP
            | ModelKind::MIQCP
            | ModelKind::NLP
            | ModelKind::MINLP
    );

    let vars = prepared.variables();
    let model_constraints = prepared.constraints();
    let constraints = model_constraints.algebraic();
    let socs = prepared.constraints().second_order_cones();
    let sos = prepared.constraints().special_ordered_sets();
    let indicators = prepared.constraints().indicators();
    let objective = prepared.objective();
    let has_semi = vars.iter().any(|v| v.domain.semi_threshold().is_some());

    let mut gurobi_model = gurobi_rs::Model::with_env("oximo", env).map_err(map_gurobi_err)?;

    let gurobi_vars = add_variables(&mut gurobi_model, vars)?;

    // Aux-variable counter shared by the constraint and objective lowering so the
    // synthetic variable names stay unique across both.
    let mut aux_counter = 0_u32;
    let gurobi_constrs = add_constraints(
        prepared,
        constraints,
        &mut gurobi_model,
        &gurobi_vars,
        &mut aux_counter,
        retain_coefficients,
        parallel,
    )?;
    let soc_rows = add_soc_rows(prepared, vars, socs, &mut gurobi_model, &gurobi_vars, parallel)?;
    let special_ordered_sets = add_sos_constraints(sos, &mut gurobi_model, &gurobi_vars)?;
    let indicator_handles =
        add_indicator_constraints(prepared, indicators, &mut gurobi_model, &gurobi_vars)?;

    let (obj_constant, objective_generated, objective_variables) = match objective.as_ref() {
        Some(o) => set_objective(
            prepared,
            o.expr,
            o.sense,
            &mut gurobi_model,
            &gurobi_vars,
            &mut aux_counter,
        )?,
        None => (0.0, Vec::new(), Vec::new()),
    };

    // Warm starts are assigned only after the full structural model has been
    // built. This keeps the batch variable construction and the start vector
    // compatible with Gurobi's pending-update rules.
    apply_initial_values(&gurobi_model, vars, &gurobi_vars)?;

    apply_options(&mut gurobi_model, opts).map_err(map_gurobi_err)?;
    if nonlinear_kind && !opts.has_non_convex() {
        // Gurobi requires NonConvex=2 for general nonlinear constraints and
        // bilinear non-convex objectives. Preserve an explicit user setting.
        gurobi_model.set_param(gurobi_rs::param::NonConvex, 2).map_err(map_gurobi_err)?;
    }

    Ok(Built {
        model_id: model.id(),
        parameters: prepared.arena().parameter_snapshot(),
        model: gurobi_model,
        vars: gurobi_vars,
        constrs: gurobi_constrs,
        objective_generated,
        objective_variables,
        aux_counter,
        soc_direct_heads: direct_soc_heads(&soc_rows),
        soc_rows,
        sos: special_ordered_sets,
        indicators: indicator_handles,
        obj_constant,
        has_semi,
    })
}

fn validate_model_operators(prepared: &LoweringContext<'_>) -> Result<(), SolverError> {
    // Vocabulary was already checked by compatibility when available.
    // Division needs the native validator's value-dependent zero-denominator check.
    let mut roots = Vec::new();
    if let Some(objective) = prepared.objective()
        && !prepared.has_only_polynomial_operators(objective.expr)
    {
        roots.push(objective.expr);
    }
    roots.extend(
        prepared
            .constraints()
            .algebraic()
            .iter()
            .filter(|constraint| constraint.active)
            .map(|constraint| constraint.lhs)
            .chain(
                prepared
                    .constraints()
                    .indicators()
                    .iter()
                    .filter(|constraint| constraint.active)
                    .map(|constraint| constraint.lhs),
            )
            .filter(|&root| !prepared.has_only_polynomial_operators(root)),
    );
    if roots.is_empty() { Ok(()) } else { validate_supported(prepared.arena(), roots) }
}

/// Optimize a built model and assemble the generic [`SolverResult`]. Shared by the
/// one-shot [`solve`] and the persistent handle's re-solve.
///
/// # Errors
///
/// Returns a [`SolverError`] if Gurobi reports an error during optimization.
pub(crate) fn run_and_collect(
    built: &mut Built,
    kind: ModelKind,
    model: &Model,
) -> Result<SolverResult, SolverError> {
    let started = Instant::now();
    built.model.optimize().map_err(map_gurobi_err)?;
    collect_after_optimize(built, kind, model, started.elapsed())
}

/// Optimize with a user callback and collect results through the same path as
/// an ordinary solve. Callback failures are surfaced as [`SolverError`].
pub(crate) fn run_and_collect_with_callback<F>(
    built: &mut Built,
    kind: ModelKind,
    model: &Model,
    callback: &mut F,
    mask: Option<gurobi_rs::callback::CallbackMask>,
) -> Result<SolverResult, SolverError>
where
    F: gurobi_rs::callback::Callback,
{
    let started = Instant::now();
    match mask {
        Some(mask) => built.model.optimize_with_callback_filtered(callback, mask),
        None => built.model.optimize_with_callback(callback),
    }
    .map_err(map_gurobi_err)?;
    collect_after_optimize(built, kind, model, started.elapsed())
}

fn collect_after_optimize(
    built: &mut Built,
    kind: ModelKind,
    model: &Model,
    elapsed: std::time::Duration,
) -> Result<SolverResult, SolverError> {
    let native_status = built.model.get_attr(attr::Status).map_err(map_gurobi_err)?;
    let termination = map_status(native_status);
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let iterations = built.model.get_attr(attr::IterCount).unwrap_or(0.0) as u64;
    let (solutions, reduced_costs, dual, soc_dual, dual_available) = collect_solution(
        kind,
        &mut built.model,
        &built.vars,
        &built.constrs,
        &built.soc_rows,
        built.obj_constant,
        &built.parameters,
    );

    // Inactive trailing SOCs may leave a shorter multiplier buffer.
    debug_assert!(dual.slot_count() <= model.constraints().algebraic().len());
    debug_assert!(soc_dual.slot_count() <= model.num_soc_constraints());
    debug_assert!(reduced_costs.slot_count() <= built.vars.len());

    let best_bound = built.model.get_attr(attr::ObjBound).ok().filter(|b| b.is_finite());
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let node_count = matches!(
        kind,
        ModelKind::MILP | ModelKind::MIQP | ModelKind::MIQCP | ModelKind::MISOCP | ModelKind::MINLP
    )
    .then(|| built.model.get_attr(attr::NodeCount).ok())
    .flatten()
    .filter(|count| count.is_finite() && *count >= 0.0)
    .map(|count| count as u64);
    let (major, minor, technical) = gurobi_rs::version();

    Ok(finalize_result(
        SolverResult {
            semantic_dual: FxHashMap::default(),
            model_id: built.model_id,
            termination,
            primal_status: PrimalStatus::NoSolution,
            dual_status: collected_dual_status(kind, dual_available, !solutions.is_empty()),
            solutions,
            dual,
            soc_dual,
            psd_dual: FxHashMap::default(),
            reduced_costs,
            best_bound,
            gap: built.model.get_attr(attr::MIPGap).ok(),
            solve_time: elapsed,
            iterations,
            node_count,
            raw_status: Some(format!("{native_status:?}").into()),
            raw_log: None,
            solver_name: Some(crate::NAME.into()),
            solver_version: Some(format!("{major}.{minor}.{technical}").into()),
            parameters: built.parameters.clone(),
        },
        model,
        built.vars.len(),
    ))
}

/// Build, optimize with a callback, and collect the ordinary solver result.
pub fn solve_with_callback<F>(
    model: &Model,
    opts: &GurobiOptions,
    callback: &mut F,
    mask: Option<gurobi_rs::callback::CallbackMask>,
) -> Result<SolverResult, SolverError>
where
    F: gurobi_rs::callback::Callback,
{
    let prepared = prepare_model(model)?;
    let validated = validate_prepared(model, &prepared)?;
    let kind = prepared.kind();
    let env = default_env()?;
    let mut built = build_validated(model, opts, &env, validated, false)?;
    drop(prepared);
    run_and_collect_with_callback(&mut built, kind, model, callback, mask)
}

/// Build `model`, solve it, and when Gurobi finds it infeasible compute an
/// irreducible infeasible subsystem via Gurobi's `computeIIS`.
///
/// `DualReductions` is turned off so an ambiguous "infeasible or unbounded" presolve
/// outcome is resolved to a definite status before the IIS is requested.
///
/// # Errors
///
/// Returns a [`SolverError`] if the model is unsupported, Gurobi errors during setup
/// or optimization, or the model is not infeasible.
///
/// # Panics
///
/// Panics if a constraint, SOC, or variable index overflows `u32`.
pub fn compute_iis(model: &Model, opts: &GurobiOptions) -> Result<Iis, SolverError> {
    let prepared = prepare_model(model)?;
    let validated = validate_prepared(model, &prepared)?;
    let env = default_env()?;
    let mut built = build_validated(model, opts, &env, validated, false)?;
    drop(prepared);
    // Force a definite Infeasible/Unbounded verdict so we don't ask for an IIS on an
    // unbounded model.
    built.model.set_param(gurobi_rs::param::DualReductions, 0).map_err(map_gurobi_err)?;
    built.model.optimize().map_err(map_gurobi_err)?;
    compute_iis_resident(&mut built)
}

/// Run Gurobi's `computeIIS` on an already-optimized [`Built`] and read the IIS
/// membership back. Shared by the one-shot [`compute_iis`] and the persistent handle.
///
/// If the last optimize left the ambiguous `INF_OR_UNBD` status (the standalone path
/// forces `DualReductions` off up front, but a persistent handle's prior `solve` may
/// not have), this turns `DualReductions` off and re-optimizes to get a definite
/// verdict first, since Gurobi's `computeIIS` requires a proven-infeasible model.
///
/// # Errors
///
/// Returns a [`SolverError`] if the model is not infeasible or Gurobi errors
/// during IIS computation.
///
/// # Panics
///
/// Panics if a constraint, SOC, or variable index overflows `u32`.
pub(crate) fn compute_iis_resident(built: &mut Built) -> Result<Iis, SolverError> {
    let mut termination = map_status(built.model.get_attr(attr::Status).map_err(map_gurobi_err)?);
    if matches!(termination, TerminationStatus::InfeasibleOrUnbounded) {
        // Dual reductions can leave "infeasible or unbounded". Turn them off just
        // for a disambiguating re-optimize, then restore the saved value so the
        // resident model's parameter state is unchanged for later solves.
        let saved =
            built.model.get_param(gurobi_rs::param::DualReductions).map_err(map_gurobi_err)?;
        built.model.set_param(gurobi_rs::param::DualReductions, 0).map_err(map_gurobi_err)?;
        let outcome = (|| {
            built.model.optimize().map_err(map_gurobi_err)?;
            built.model.get_attr(attr::Status).map(map_status).map_err(map_gurobi_err)
        })();
        built.model.set_param(gurobi_rs::param::DualReductions, saved).map_err(map_gurobi_err)?;
        termination = outcome?;
    }
    if !termination.is_infeasible() {
        return Err(SolverError::Backend(format!(
            "cannot compute an IIS: model is not infeasible ({termination:?})"
        )));
    }

    built.model.compute_iis().map_err(map_gurobi_err)?;
    let minimal = built.model.get_attr(attr::IISMinimal).map_err(map_gurobi_err)?;
    if minimal != 1 {
        return Err(SolverError::Backend(
            "Gurobi IIS computation was interrupted or did not produce a minimal subsystem".into(),
        ));
    }
    read_iis(built)
}

/// Read the IIS membership attributes off a model on which `computeIIS` has already
/// run, mapping Gurobi's per-row and per-column flags back to oximo ids through the
/// 1:1 handle vectors on [`Built`].
fn read_iis(built: &Built) -> Result<Iis, SolverError> {
    let model = &built.model;
    let mut iis = Iis::default();

    for (i, handle) in built.constrs.iter().enumerate() {
        let mut in_iis = false;
        for row in &handle.rows {
            let selected = match row {
                GurobiRow::Lin(c) => model.get_obj_attr(attr::IISConstr, c),
                GurobiRow::Quad(q) => model.get_obj_attr(attr::IISQConstr, q),
            }
            .map_err(map_gurobi_err)?;
            in_iis |= selected != 0;
        }
        for generated in &handle.generated {
            in_iis |= generated_selected(model, generated)?;
        }
        if in_iis {
            iis.constraints
                .push(ConstraintId(u32::try_from(i).expect("constraint index fits u32")));
        }
    }

    for generated in &built.objective_generated {
        if generated_selected(model, generated)? {
            return Err(SolverError::Backend(
                "Gurobi IIS includes an objective-generated definition that cannot be mapped to an original model member"
                    .into(),
            ));
        }
    }

    for handle in &built.soc_rows {
        let quadratic =
            model.get_obj_attr(attr::IISQConstr, &handle.quadratic).map_err(map_gurobi_err)?;
        let mut generated = 0;
        for (aux, link) in &handle.links {
            generated |= model.get_obj_attr(attr::IISConstr, link).map_err(map_gurobi_err)?;
            generated |= model.get_obj_attr(attr::IISLB, aux).map_err(map_gurobi_err)?;
        }
        if quadratic != 0 || generated != 0 {
            iis.soc_constraints.push(handle.id);
        }
    }

    for (id, sos) in &built.sos {
        if model.get_obj_attr(attr::IISSOS, sos).map_err(map_gurobi_err)? != 0 {
            iis.sos_constraints.push(*id);
        }
    }

    for (id, handles) in &built.indicators {
        let mut selected = false;
        for handle in handles {
            selected |=
                model.get_obj_attr(attr::IISGenConstr, handle).map_err(map_gurobi_err)? != 0;
        }
        if selected {
            iis.indicator_constraints.push(*id);
        }
    }

    // Only model variables are scanned.
    for (i, v) in built.vars.iter().enumerate() {
        let id = VarId(u32::try_from(i).expect("var index fits u32"));
        if model.get_obj_attr(attr::IISLB, v).map_err(map_gurobi_err)? != 0 {
            iis.var_bounds.push((id, VarBoundKind::Lower));
        }
        if model.get_obj_attr(attr::IISUB, v).map_err(map_gurobi_err)? != 0 {
            iis.var_bounds.push((id, VarBoundKind::Upper));
        }
    }

    Ok(iis)
}

fn generated_selected(
    model: &gurobi_rs::Model,
    generated: &GeneratedConstraint,
) -> Result<bool, SolverError> {
    let selected = match generated {
        GeneratedConstraint::Linear(c) => model.get_obj_attr(attr::IISConstr, c),
        GeneratedConstraint::Quadratic(q) => model.get_obj_attr(attr::IISQConstr, q),
        GeneratedConstraint::General(g) => model.get_obj_attr(attr::IISGenConstr, g),
    }
    .map_err(map_gurobi_err)?;
    Ok(selected != 0)
}

/// Add one Gurobi variable per model variable, in `VarId` order, applying its
/// domain, bounds, and any warm-start value.
fn add_variables(
    gurobi_model: &mut gurobi_rs::Model,
    vars: &[ResolvedVariable],
) -> Result<Vec<gurobi_rs::Var>, SolverError> {
    let n = vars.len();
    let (mut lb, mut ub, mut vtype) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    let mut names = Vec::with_capacity(n);
    for v in vars {
        vtype.push(match v.domain {
            Domain::Real => VarType::Continuous,
            Domain::Integer => VarType::Integer,
            Domain::Binary => VarType::Binary,
            Domain::SemiContinuous { .. } => VarType::SemiCont,
            Domain::SemiInteger { .. } => VarType::SemiInt,
        });
        // For a semi-continuous/semi-integer variable the gap floor (`threshold`)
        // is Gurobi's lower bound: the value is 0 or in `[lb, ub]`.
        lb.push(v.domain.semi_threshold().unwrap_or(v.lb));
        ub.push(v.ub);
        names.push(cname(v.name.as_str())?);
    }
    let added = gurobi_model
        .add_vars_raw(&[], &lb, &ub, &vtype, &name_refs(&names))
        .map_err(map_gurobi_err)?;

    // Row uploads address columns by native index, which a lazy-update
    // environment (`UpdateMode=0`) assigns only on update.
    if let Some(first) = added.first()
        && gurobi_model.var_index(first) == Err(gurobi_rs::Error::ModelObjectPending)
    {
        gurobi_model.update().map_err(map_gurobi_err)?;
    }
    Ok(added)
}

fn add_sos_constraints(
    constraints: &[SosConstraint],
    gurobi_model: &mut gurobi_rs::Model,
    gurobi_vars: &[gurobi_rs::Var],
) -> Result<Vec<(SosConstraintId, gurobi_rs::SOS)>, SolverError> {
    active_sos_constraints(constraints)
        .map(|(id, s)| {
            let members = s.members.iter().map(|m| (gurobi_vars[m.variable.index()], m.weight));
            let ty = match s.sos_type {
                SosType::Sos1 => SOSType::Ty1,
                SosType::Sos2 => SOSType::Ty2,
            };
            gurobi_model.add_sos(members, ty).map(|handle| (id, handle)).map_err(map_gurobi_err)
        })
        .collect()
}

fn add_indicator_constraints(
    prepared: &LoweringContext<'_>,
    constraints: &[IndicatorConstraint],
    gurobi_model: &mut gurobi_rs::Model,
    gurobi_vars: &[gurobi_rs::Var],
) -> Result<Vec<(IndicatorConstraintId, Vec<gurobi_rs::GenConstr>)>, SolverError> {
    let mut result = Vec::new();
    for (index, constraint) in constraints.iter().enumerate() {
        if !constraint.active {
            continue;
        }
        let terms = prepared.require_linear(constraint.lhs, || {
            format!("indicator constraint {:?}", constraint.name)
        })?;
        let make_expr = || {
            let mut expr = LinExpr::new();
            for &(variable, coefficient) in terms.coeffs.iter() {
                expr.add_term(coefficient, gurobi_vars[variable.index()]);
            }
            expr
        };
        let trigger = gurobi_vars[constraint.trigger.index()];
        let mut handles = Vec::new();
        if let Some((sense, rhs)) = constraint.as_single() {
            let rhs = rhs - terms.constant;
            let relation = match sense {
                Sense::Le => c!(make_expr() <= rhs),
                Sense::Ge => c!(make_expr() >= rhs),
                Sense::Eq => c!(make_expr() == rhs),
            };
            handles.push(
                gurobi_model
                    .add_genconstr_indicator(
                        &constraint.name,
                        trigger,
                        constraint.active_value,
                        relation,
                    )
                    .map_err(map_gurobi_err)?,
            );
        } else if constraint.is_range() {
            handles.push(
                gurobi_model
                    .add_genconstr_indicator(
                        &format!("{}_lo", constraint.name),
                        trigger,
                        constraint.active_value,
                        c!(make_expr() >= constraint.lower - terms.constant),
                    )
                    .map_err(map_gurobi_err)?,
            );
            handles.push(
                gurobi_model
                    .add_genconstr_indicator(
                        &format!("{}_hi", constraint.name),
                        trigger,
                        constraint.active_value,
                        c!(make_expr() <= constraint.upper - terms.constant),
                    )
                    .map_err(map_gurobi_err)?,
            );
        }
        result.push((
            IndicatorConstraintId(u32::try_from(index).expect("indicator index fits u32")),
            handles,
        ));
    }
    Ok(result)
}

fn active_sos_constraints(
    constraints: &[SosConstraint],
) -> impl Iterator<Item = (SosConstraintId, &SosConstraint)> {
    constraints.iter().enumerate().filter(|(_, constraint)| constraint.active).map(
        |(index, constraint)| {
            (SosConstraintId(u32::try_from(index).expect("sos index fits u32")), constraint)
        },
    )
}

fn apply_initial_values(
    gurobi_model: &gurobi_rs::Model,
    vars: &[ResolvedVariable],
    gurobi_vars: &[gurobi_rs::Var],
) -> Result<(), SolverError> {
    let starts = vars
        .iter()
        .zip(gurobi_vars.iter().copied())
        .filter_map(|(v, var)| v.initial.map(|value| (var, value)));
    gurobi_model.set_obj_attr_batch(attr::Start, starts).map_err(map_gurobi_err)
}

/// Gurobi's handle for an added constraint, kept so its dual can be queried
/// after the solve (`Pi` for linear rows, `QCPi` for quadratic rows).
pub(crate) enum GurobiRow {
    Lin(gurobi_rs::Constr),
    Quad(gurobi_rs::QConstr),
}

/// All native rows and generated definitions associated with one original
/// algebraic constraint. A nonlinear range may have two comparison rows.
pub(crate) struct ConstraintHandle {
    pub rows: Vec<GurobiRow>,
    pub generated: Vec<GeneratedConstraint>,
    pub variables: Vec<gurobi_rs::Var>,
    pub coefficients: Option<Vec<(VarId, f64)>>,
}

/// The native rows associated with one explicit second-order cone.
///
/// The quadratic row and every generated `aux = member` link belong
/// to the original cone for IIS reporting.
pub(crate) struct SocHandle {
    pub id: SocConstraintId,
    pub quadratic: gurobi_rs::QConstr,
    /// Generated auxiliary variables and their `aux = member` rows.
    pub links: Vec<(gurobi_rs::Var, gurobi_rs::Constr)>,
    /// Model variables used directly as cone heads.
    pub direct_heads: Vec<VarId>,
    /// Per head, the auxiliary `aux >= 0` variable, or `None` for a
    /// direct head or one that is constant.
    pub head_aux: Vec<Option<gurobi_rs::Var>>,
    /// The cone's affine members, used to rescale the squared-row multiplier.
    pub form: SocForm,
}

/// Every variable that some cone uses directly as a head.
fn direct_soc_heads(rows: &[SocHandle]) -> FxHashSet<VarId> {
    rows.iter().flat_map(|handle| handle.direct_heads.iter().copied()).collect()
}

/// Add every model constraint, returning the per-constraint row handle.
///
/// Each row family is built into plain native buffers, in parallel chunks for
/// large families, and uploaded with a few serial calls.
#[expect(clippy::too_many_lines)]
fn add_constraints(
    prepared: &PreparedExpressions,
    constraints: &[AlgebraicConstraint],
    gurobi_model: &mut gurobi_rs::Model,
    gurobi_vars: &[gurobi_rs::Var],
    aux_counter: &mut u32,
    retain_coefficients: bool,
    parallel: Option<bool>,
) -> Result<Vec<ConstraintHandle>, SolverError> {
    struct PendingSingle<'a> {
        index: usize,
        name: &'a str,
        terms: AffineTerms<'a>,
        sense: Sense,
        rhs: f64,
    }
    struct PendingRange<'a> {
        index: usize,
        name: &'a str,
        terms: AffineTerms<'a>,
        lower: f64,
        upper: f64,
    }

    /// Off-thread results for a run of consecutive non-affine rows.
    #[derive(Default)]
    struct NonlinearChunk<'a> {
        quadratic: QuadRows,
        quadratic_rows: Vec<(usize, usize)>,
        general: Vec<(usize, Lowered, RowSpec<'a>)>,
    }
    impl Batch for NonlinearChunk<'_> {
        fn append(&mut self, other: Self) -> Result<(), SolverError> {
            self.quadratic.append(other.quadratic)?;
            self.quadratic_rows.extend(other.quadratic_rows);
            self.general.extend(other.general);
            Ok(())
        }
    }

    let arena = prepared.arena();
    let empty = || ConstraintHandle {
        rows: Vec::new(),
        generated: Vec::new(),
        variables: Vec::new(),
        coefficients: None,
    };
    let mut slots: Vec<Option<ConstraintHandle>> = (0..constraints.len()).map(|_| None).collect();
    let mut singles = Vec::new();
    let mut ranges = Vec::new();
    let mut nonlinear = Vec::new();
    let mut coefficients =
        if retain_coefficients { vec![None; constraints.len()] } else { Vec::new() };

    for (index, c) in constraints.iter().enumerate() {
        if !c.active {
            slots[index] = Some(empty());
            continue;
        }
        if let Some((sense, rhs)) = c.as_single() {
            if let Some(t) = prepared.linear(c.lhs) {
                if retain_coefficients {
                    coefficients[index] = Some(t.coeffs.to_vec());
                }
                singles.push(PendingSingle { index, name: c.name.as_str(), terms: t, sense, rhs });
            } else {
                nonlinear.push(index);
            }
        } else if c.is_range() {
            if let Some(t) = prepared.linear(c.lhs) {
                if retain_coefficients {
                    coefficients[index] = Some(t.coeffs.to_vec());
                }
                ranges.push(PendingRange {
                    index,
                    name: c.name.as_str(),
                    terms: t,
                    lower: c.lower,
                    upper: c.upper,
                });
            } else {
                nonlinear.push(index);
            }
        } else if c.lower.is_infinite() && c.upper.is_infinite() {
            slots[index] = Some(empty());
        } else {
            nonlinear.push(index);
        }
    }

    model_column(gurobi_vars.len())?;
    fn columns<'t>(terms: &'t AffineTerms<'_>) -> impl Iterator<Item = (i32, f64)> + 't {
        let terms = terms.coeffs.iter();
        terms.map(|&(v, c)| (i32::try_from(v.index()).expect("checked column range"), c))
    }

    let split = Split::new(Weight::Light, singles.len(), parallel);
    let single_rows = build_batch(&singles, split, |rows: &mut LinearRows, _, p| {
        rows.push(
            cname(p.name)?,
            columns(&p.terms),
            native_sense(p.sense),
            p.rhs - p.terms.constant,
        )
    })?;
    let single_handles = single_rows.upload(gurobi_model)?;
    drop(single_rows);
    for (pending, handle) in singles.iter().zip(single_handles) {
        slots[pending.index] =
            Some(ConstraintHandle { rows: vec![GurobiRow::Lin(handle)], ..empty() });
    }

    let split = Split::new(Weight::Light, ranges.len(), parallel);
    let range_rows = build_batch(&ranges, split, |rows: &mut RangeRows, _, p| {
        let (lower, upper) = (p.lower - p.terms.constant, p.upper - p.terms.constant);
        rows.push(cname(p.name)?, columns(&p.terms), lower, upper)
    })?;
    let (range_variables, range_handles) = range_rows.upload(gurobi_model)?;
    drop(range_rows);
    if !range_handles.is_empty() {
        // Gurobi creates range slacks during update. Materialize them before
        // adding auxiliaries whose native indices appear in nonlinear trees.
        gurobi_model.update().map_err(map_gurobi_err)?;
    }
    for ((pending, handle), variable) in ranges.iter().zip(range_handles).zip(range_variables) {
        slots[pending.index] = Some(ConstraintHandle {
            rows: vec![GurobiRow::Lin(handle)],
            variables: vec![variable],
            ..empty()
        });
    }

    let n_vars = gurobi_vars.len();
    let split = Split::new(Weight::Heavy, nonlinear.len(), parallel);
    let chunks = chunked(&nonlinear, split, |_, chunk| {
        let mut out = NonlinearChunk::default();
        let mut ctx = LoweringCtx::new(n_vars);
        for &index in chunk {
            let c = &constraints[index];
            let spec = RowSpec {
                name: c.name.as_str(),
                single: c.as_single(),
                lower: c.lower,
                upper: c.upper,
            };
            if let Some(terms) = prepared.quadratic_once(c.lhs) {
                let before = out.quadratic.len();
                push_quadratic_rows(&mut out.quadratic, &terms, spec)?;
                out.quadratic_rows.push((index, out.quadratic.len() - before));
            } else {
                out.general.push((index, ctx.lower_root(arena, c.lhs)?, spec));
            }
        }
        Ok(out)
    })?;

    let NonlinearChunk { quadratic, quadratic_rows, general } = concat(chunks)?;
    let (general_indices, mut general): (Vec<_>, Vec<_>) =
        general.into_iter().map(|(index, lowered, spec)| (index, (lowered, Some(spec)))).unzip();
    let mut handles = quadratic.upload(gurobi_model)?.into_iter();
    drop(quadratic);
    for (index, count) in quadratic_rows {
        let rows = handles.by_ref().take(count).map(GurobiRow::Quad).collect();
        slots[index] = Some(ConstraintHandle { rows, ..empty() });
    }
    let split = Split::new(Weight::Heavy, general.len(), parallel);
    let flushed = flush(gurobi_model, &mut general, aux_counter, split)?;
    for (index, Flushed { rows, generated, variables }) in general_indices.into_iter().zip(flushed)
    {
        slots[index] = Some(ConstraintHandle { rows, generated, variables, coefficients: None });
    }

    for (slot, coefficients) in slots.iter_mut().zip(coefficients) {
        if let Some(handle) = slot {
            handle.coefficients = coefficients;
        }
    }

    slots
        .into_iter()
        .map(|slot| {
            slot.ok_or_else(|| SolverError::Backend("internal constraint batching error".into()))
        })
        .collect()
}

/// Lower each explicit SOC constraint to one quadratic row in Gurobi's
/// recognized cone shape, plus linking rows for generated components.
///
/// Standard `||w||_2 <= t` becomes `sum(c_i^2 w_i^2) - c_t^2 t^2 <= 0` and
/// rotated `||w||_2^2 <= 2 u v` becomes `sum(c_i^2 w_i^2) - 2 c_u c_v u v <= 0`,
/// where every member is a single variable. A term that is not `c x`, or a
/// head that is not `c x` with `c > 0` and `lb(x) >= 0`, is replaced by an
/// auxiliary variable `h = affine` (`h >= 0` for heads).
///
/// Returns each cone's native handles plus its affine members, in
/// `SocConstraintId` order, so `collect_solution` can rescale the squared-form
/// `QCPi` multiplier back to the cone form.
fn add_soc_rows(
    prepared: &PreparedExpressions,
    vars: &[ResolvedVariable],
    socs: &[SocConstraint],
    gurobi_model: &mut gurobi_rs::Model,
    gurobi_vars: &[gurobi_rs::Var],
    parallel: Option<bool>,
) -> Result<Vec<SocHandle>, SolverError> {
    // Checked once so per-member column mapping cannot fail.
    model_column(gurobi_vars.len())?;
    let active: Vec<usize> = (0..socs.len()).filter(|&i| socs[i].active).collect();
    if active.is_empty() {
        return Ok(Vec::new());
    }
    let split = Split::new(Weight::Heavy, active.len(), parallel);
    let plans: Vec<SocPlan<'_>> = build_batch(&active, split, |plans: &mut Vec<_>, _, &i| {
        plans.push(plan_soc(prepared, vars, i, &socs[i])?);
        Ok(())
    })?;

    // Auxiliary cols.
    let mut offsets = Vec::with_capacity(plans.len());
    let mut aux_total = 0_usize;
    for plan in &plans {
        offsets.push(aux_total);
        aux_total += plan.aux_lb.len();
    }
    let names: Vec<CString> = build_batch(&plans, split, |names: &mut Vec<_>, _, plan| {
        for k in 0..plan.aux_lb.len() {
            names.push(cname(&format!("{}_aux{k}", plan.name))?);
        }
        Ok(())
    })?;
    let lb: Vec<f64> = plans.iter().flat_map(|plan| plan.aux_lb.iter().copied()).collect();
    let aux = add_columns(gurobi_model, &lb, &vec![INFINITY; aux_total], &names)?;
    let first_aux = first_native_index(gurobi_model, &aux)?;

    let (links, cones): (LinearRows, QuadRows) =
        build_batch(&plans, split, |(links, cones), i, plan| {
            let aux_base = first_aux + i32::try_from(offsets[i]).expect("checked column range");
            push_soc_rows(links, cones, plan, aux_base)
        })?;
    let mut links = links.upload(gurobi_model)?.into_iter();
    let cones = cones.upload(gurobi_model)?;

    Ok(plans
        .into_iter()
        .zip(cones)
        .zip(offsets)
        .map(|((plan, quadratic), offset)| {
            let aux = &aux[offset..offset + plan.aux_lb.len()];
            let heads = plan.form.head.kind().head_len();
            let head_aux = plan.members[..heads]
                .iter()
                .map(|&(column, _)| match column {
                    Col::Aux(k) => Some(aux[k as usize]),
                    Col::Model(_) => None,
                })
                .collect();
            SocHandle {
                id: SocConstraintId(u32::try_from(plan.index).expect("SOC count overflow")),
                quadratic,
                links: aux.iter().copied().zip(links.by_ref()).collect(),
                direct_heads: plan.direct_heads,
                head_aux,
                form: plan.form,
            }
        })
        .collect())
}

/// One cone with every member mapped to `coefficient * column`, before upload.
struct SocPlan<'a> {
    /// Position in the model's cone list.
    index: usize,
    name: &'a str,
    form: SocForm,
    /// Column and coefficient per member, heads first, as [`soc_members`] lists them.
    members: Vec<(Col, f64)>,
    /// Lower bound of each auxiliary column, numbered by [`Col::Aux`].
    aux_lb: Vec<f64>,
    /// Model variables used directly as heads.
    direct_heads: Vec<VarId>,
}

/// The role of a cone member being mapped to a single variable.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Member {
    Head,
    Term,
}

/// A cone's affine members: its head(s), then its terms.
fn soc_members(form: &SocForm) -> impl Iterator<Item = (Member, &LinearTerms<'static>)> {
    let (first, second) = match &form.head {
        oximo_core::SocHead::Standard(t) => (t, None),
        oximo_core::SocHead::Rotated(u, v) => (u, Some(v)),
    };
    std::iter::once(first)
        .chain(second)
        .map(|head| (Member::Head, head))
        .chain(form.terms.iter().map(|term| (Member::Term, term)))
}

/// Map cone `index`'s members to single columns.
fn plan_soc<'a>(
    prepared: &PreparedExpressions,
    vars: &[ResolvedVariable],
    index: usize,
    s: &'a SocConstraint,
) -> Result<SocPlan<'a>, SolverError> {
    let arena = prepared.arena();
    let affine = |root: ExprId, what: &str| {
        prepared.linear(root).map(AffineTerms::into_owned).ok_or_else(|| SolverError::Nonlinear {
            location: format!("second-order cone {:?} {what}", s.name),
            term: describe_nonlinear_term(arena, root, &|v| var_name(vars, v))
                .unwrap_or_else(|| "<nonlinear>".into()),
        })
    };
    let terms =
        s.terms().iter().map(|&term| affine(term, "term")).collect::<Result<Vec<_>, _>>()?;
    let form = SocForm { terms, head: s.head().try_map(|root| affine(root, "head"))? };

    let mut members = Vec::new();
    let mut aux_lb = Vec::new();
    let mut direct_heads = Vec::new();
    for (role, member) in soc_members(&form) {
        if member.constant == 0.0
            && let [(var, c)] = *member.coeffs
            && c != 0.0
            && match role {
                Member::Head => c > 0.0 && vars[var.index()].lb >= 0.0,
                Member::Term => !direct_heads.contains(&var),
            }
        {
            if role == Member::Head {
                direct_heads.push(var);
            }
            let column = u32::try_from(var.index()).expect("checked column range");
            members.push((Col::Model(column), c));
        } else {
            let k = u32::try_from(aux_lb.len()).expect("SOC member count overflow");
            aux_lb.push(if role == Member::Head { 0.0 } else { f64::NEG_INFINITY });
            members.push((Col::Aux(k), 1.0));
        }
    }
    Ok(SocPlan { index, name: s.name.as_str(), form, members, aux_lb, direct_heads })
}

/// Append a cone's `aux = member` link rows and its quadratic row.
fn push_soc_rows(
    links: &mut LinearRows,
    cones: &mut QuadRows,
    plan: &SocPlan<'_>,
    aux_base: i32,
) -> Result<(), SolverError> {
    // Model columns were range-checked and auxiliaries fit after `first_aux`.
    let model = |v: VarId| i32::try_from(v.index()).expect("checked column range");
    let column = |col: Col| match col {
        Col::Model(v) => i32::try_from(v).expect("checked column range"),
        Col::Aux(k) => aux_base + i32::try_from(k).expect("checked column range"),
    };
    for (&(col, _), (_, member)) in plan.members.iter().zip(soc_members(&plan.form)) {
        if let Col::Aux(k) = col {
            // Model columns precede auxiliaries, so the row stays ordered.
            let terms = member.coeffs.iter().map(|&(v, c)| (model(v), -c));
            links.push(
                cname(&format!("{}_link{k}", plan.name))?,
                terms.chain(std::iter::once((column(col), 1.0))),
                ConstrSense::Equal,
                member.constant,
            )?;
        }
    }

    let heads = plan.form.head.kind().head_len();
    let head = match plan.members[..heads] {
        [(t, c)] => (column(t), column(t), -c * c),
        [(u, cu), (v, cv)] => (column(u), column(v), -2.0 * cu * cv),
        _ => unreachable!("a cone has one or two heads"),
    };
    let terms = plan.members[heads..].iter().map(|&(w, c)| (column(w), column(w), c * c));
    cones.push(
        cname(plan.name)?,
        std::iter::empty(),
        std::iter::once(head).chain(terms),
        ConstrSense::Less,
        0.0,
    );
    Ok(())
}

/// Convert canonical polynomial coefficients to a native quadratic expression.
#[cfg(test)]
fn quadratic_expression(
    terms: &QuadraticTerms,
    variables: &[gurobi_rs::Var],
) -> gurobi_rs::expr::QuadExpr {
    let mut expression = gurobi_rs::expr::QuadExpr::new();
    expression.add_constant(terms.constant());
    for &(variable, coefficient) in terms.linear() {
        if coefficient != 0.0 {
            expression.add_term(coefficient, variables[variable.index()]);
        }
    }
    for &(row, column, coefficient) in terms.quadratic() {
        if coefficient != 0.0 {
            expression.add_qterm(coefficient, variables[row.index()], variables[column.index()]);
        }
    }
    expression
}

fn sparse_linear_terms<'a>(
    terms: &'a QuadraticTerms,
    variables: &'a [gurobi_rs::Var],
) -> impl ExactSizeIterator<Item = (gurobi_rs::Var, f64)> + 'a {
    terms.linear().iter().map(|&(v, c)| (variables[v.index()], c))
}

fn sparse_quadratic_terms<'a>(
    terms: &'a QuadraticTerms,
    variables: &'a [gurobi_rs::Var],
) -> impl ExactSizeIterator<Item = (gurobi_rs::Var, gurobi_rs::Var, f64)> + 'a {
    terms.quadratic().iter().map(|&(r, c, h)| (variables[r.index()], variables[c.index()], h))
}

/// Append native rows for a canonical polynomial constraint body, one per
/// finite side. Model columns were range-checked by the caller.
fn push_quadratic_rows(
    rows: &mut QuadRows,
    terms: &QuadraticTerms,
    spec: RowSpec<'_>,
) -> Result<(), SolverError> {
    let column = |v: VarId| i32::try_from(v.index()).expect("checked column range");
    spec.each_row(|name, sense, rhs| {
        rows.push(
            name,
            terms.linear().iter().map(|&(v, c)| (column(v), c)),
            terms.quadratic().iter().map(|&(r, c, h)| (column(r), column(c), h)),
            native_sense(sense),
            rhs - terms.constant(),
        );
        Ok::<(), SolverError>(())
    })
}

#[cfg(test)]
#[path = "../tests/unit/quadratic.rs"]
mod quadratic;

fn set_objective(
    prepared: &PreparedExpressions,
    obj_expr: ExprId,
    sense: ObjectiveSense,
    gurobi_model: &mut gurobi_rs::Model,
    gurobi_vars: &[gurobi_rs::Var],
    aux_counter: &mut u32,
) -> Result<(f64, Vec<GeneratedConstraint>, Vec<gurobi_rs::Var>), SolverError> {
    let arena = prepared.arena();
    let gurobi_sense = match sense {
        ObjectiveSense::Minimize => ModelSense::Minimize,
        ObjectiveSense::Maximize => ModelSense::Maximize,
    };
    if let Some(t) = prepared.linear(obj_expr) {
        gurobi_model
            .set_objective_sparse(
                t.coeffs.iter().map(|&(v, c)| (gurobi_vars[v.index()], c)),
                std::iter::empty(),
                t.constant,
                gurobi_sense,
            )
            .map_err(map_gurobi_err)?;
        return Ok((0.0, Vec::new(), Vec::new()));
    }
    if let Some(terms) = prepared.quadratic_once(obj_expr) {
        gurobi_model
            .set_objective_sparse(
                sparse_linear_terms(&terms, gurobi_vars),
                sparse_quadratic_terms(&terms, gurobi_vars),
                terms.constant(),
                gurobi_sense,
            )
            .map_err(map_gurobi_err)?;

        // The sparse objective API absorbs the expression offset into ObjCon.
        return Ok((0.0, Vec::new(), Vec::new()));
    }
    let mut items = [(lower_root(arena, obj_expr, gurobi_vars.len())?, None)];
    let Flushed { generated, variables, .. } =
        flush(gurobi_model, &mut items, aux_counter, Split::SERIAL)?
            .pop()
            .expect("one lowered objective");
    let value = &items[0].0.value;
    let var = |col: Col| match col {
        Col::Model(v) => gurobi_vars[v as usize],
        Col::Aux(k) => variables[k as usize],
    };
    let (linear, quadratic, constant) = match value {
        LoweredExpr::Linear(e) => (merged_linear(e), Vec::new(), e.constant),
        LoweredExpr::Quadratic(q) => (merged_linear(&q.lin), merged_quadratic(q), q.lin.constant),
        LoweredExpr::Var(v) => (vec![(*v, 1.0)], Vec::new(), 0.0),
    };
    gurobi_model
        .set_objective_sparse(
            linear.into_iter().map(|(col, c)| (var(col), c)),
            quadratic.into_iter().map(|(a, b, c)| (var(a), var(b), c)),
            constant,
            gurobi_sense,
        )
        .map_err(map_gurobi_err)?;
    Ok((0.0, generated, variables))
}

/// Build `(solutions, reduced_costs, dual, soc_dual)` from a solved Gurobi
/// model.
///
/// `solutions` holds every point in Gurobi's solution pool, best first (index 0
/// is the incumbent). The pool is populated automatically during a MIP solve,
/// set `PoolSearchMode`/`PoolSolutions` (via [`crate::GurobiOptions`]) to force
/// Gurobi to enumerate alternative optima. Duals and reduced costs are returned
/// for continuous models (`LP` and `QP`). For quadratically constrained models
/// (`QCP`/`SOCP`, including the lowered SOC rows) Gurobi computes duals only
/// with `QCPDual=1`.
/// `(solutions, reduced_costs, dual, soc_dual)` bundle read from a solved model.
type Collected = (
    Vec<SolutionPoint>,
    SolutionValues<VarId>,
    SolutionValues<ConstraintId>,
    oximo_solver::SocDuals,
    bool,
);

fn supports_dual_attributes(kind: ModelKind) -> bool {
    matches!(kind, ModelKind::LP | ModelKind::QP | ModelKind::QCP | ModelKind::SOCP)
}

fn collected_dual_status(kind: ModelKind, dual_available: bool, has_solution: bool) -> DualStatus {
    if dual_available {
        DualStatus::FeasiblePoint
    } else if !has_solution || !supports_dual_attributes(kind) {
        DualStatus::NoSolution
    } else {
        DualStatus::Unknown
    }
}

fn collect_solution(
    kind: ModelKind,
    model: &mut gurobi_rs::Model,
    vars: &[gurobi_rs::Var],
    constrs: &[ConstraintHandle],
    soc_rows: &[SocHandle],
    obj_constant: f64,
    parameters: &oximo_solver::ParameterSnapshot,
) -> Collected {
    // A primal point exists only when Gurobi actually stored one. `SolCount` is
    // the number of available solutions and it stays `> 0` for an incumbent
    // kept at a time/iteration/node limit.
    let sol_count = model.get_attr(attr::SolCount).unwrap_or(0);
    if sol_count <= 0 {
        return (
            Vec::new(),
            SolutionValues::default(),
            SolutionValues::default(),
            oximo_solver::SocDuals::new(),
            false,
        );
    }

    let solutions = collect_pool(model, vars, obj_constant, sol_count, parameters);

    // Skip retrieval of duals and reduced costs for integer model classes,
    // where Gurobi refuses the attributes.
    // LP/QP always have duals, QCP/SOCP rows only when the user opted into
    // `QCPDual=1`.
    if !supports_dual_attributes(kind) {
        return (
            solutions,
            SolutionValues::default(),
            SolutionValues::default(),
            oximo_solver::SocDuals::new(),
            false,
        );
    }

    let reduced_cost_values = model.get_obj_attr_batch(attr::RC, vars.iter().copied());
    let mut dual_available = reduced_cost_values.is_ok();
    let reduced_costs = reduced_cost_values.map(index_values).unwrap_or_default();

    let mut dual = SolutionValues::missing(constrs.len());
    for (i, handle) in constrs.iter().enumerate() {
        let mut value = 0.0;
        let mut available = false;
        for row in &handle.rows {
            let pi = match row {
                GurobiRow::Lin(c) => model.get_obj_attr(attr::Pi, c),
                GurobiRow::Quad(q) => model.get_obj_attr(attr::QCPi, q),
            };
            if let Ok(pi) = pi {
                value += pi;
                available = true;
                dual_available = true;
            }
        }
        if available {
            dual.set(ConstraintId(u32::try_from(i).unwrap()), Some(value));
        }
    }

    // Convert the squared-form multiplier `lambda = |QCPi|` back to the cone
    // form. Available only under `QCPDual=1`.
    let soc_dual = solutions.first().map_or_else(oximo_solver::SocDuals::new, |first| {
        let multipliers: FxHashMap<SocConstraintId, f64> = soc_rows
            .iter()
            .filter_map(|handle| {
                model.get_obj_attr(attr::QCPi, &handle.quadratic).ok().map(|pi| (handle.id, pi))
            })
            .collect();

        let sign_multipliers: FxHashMap<(SocConstraintId, usize), f64> = soc_rows
            .iter()
            .flat_map(|handle| {
                handle.head_aux.iter().enumerate().map(move |(k, aux)| (handle, k, aux))
            })
            .filter_map(|(handle, k, aux)| {
                let value = match aux {
                    Some(aux) => model.get_obj_attr(attr::RC, aux).ok()?,
                    None => 0.0,
                };
                Some(((handle.id, k), value))
            })
            .collect();
        oximo_solver::SocDuals::from_squared_rows_with_signs(
            soc_rows.iter().map(|handle| (handle.id, &handle.form)),
            |id| multipliers.get(&id).copied(),
            |id, head| sign_multipliers.get(&(id, head)).copied(),
            |v| first.primal.get(v),
        )
    });

    (solutions, reduced_costs, dual, soc_dual, dual_available)
}

/// Collect the `n` pooled primal points, best first.
fn collect_pool(
    model: &mut gurobi_rs::Model,
    vars: &[gurobi_rs::Var],
    obj_constant: f64,
    n: i32,
    parameters: &oximo_solver::ParameterSnapshot,
) -> Vec<SolutionPoint> {
    // Single point (and the only path for LP/continuous models):
    // read the incumbent directly via `X` / `ObjVal`.
    if n <= 1 {
        return vec![collect_incumbent(model, vars, obj_constant, parameters)];
    }

    // A MIP solution pool. Gurobi sorts it best-first.
    // `SolutionNumber` selects which one `Xn` / `PoolObjVal` report.
    let mut out = Vec::with_capacity(usize::try_from(n).unwrap_or(0));
    for k in 0..n {
        if model.set_param(gurobi_rs::param::SolutionNumber, k).is_err() {
            break;
        }
        let Ok(vals) = model.get_obj_attr_batch(attr::Xn, vars.iter().copied()) else {
            break;
        };
        let objective = model
            .get_attr(attr::PoolObjVal)
            .ok()
            .and_then(|v| ObjectiveTransform { sign: 1.0, offset: obj_constant }.restore(v));
        out.push(SolutionPoint {
            model_id: ModelId::UNASSIGNED,
            primal: index_values(vals),
            objective,
            parameters: parameters.clone(),
        });
    }
    if out.is_empty() {
        out.push(collect_incumbent(model, vars, obj_constant, parameters));
    }
    out
}

fn collect_incumbent(
    model: &mut gurobi_rs::Model,
    vars: &[gurobi_rs::Var],
    obj_constant: f64,
    parameters: &oximo_solver::ParameterSnapshot,
) -> SolutionPoint {
    let primal = model
        .get_obj_attr_batch(attr::X, vars.iter().copied())
        .map(index_values)
        .unwrap_or_default();
    let objective = model
        .get_attr(attr::ObjVal)
        .ok()
        .and_then(|v| ObjectiveTransform { sign: 1.0, offset: obj_constant }.restore(v));
    SolutionPoint {
        model_id: ModelId::UNASSIGNED,
        primal,
        objective,
        parameters: parameters.clone(),
    }
}

/// Adopt a native per-variable array in `VarId` order.
fn index_values(values: Vec<f64>) -> SolutionValues<VarId> {
    let count = values.len();
    oximo_solver::reconstruct::project_owned_primal(values, count).unwrap_or_default()
}

fn map_status(status: Status) -> TerminationStatus {
    match status {
        Status::Optimal => TerminationStatus::Optimal,
        Status::Infeasible => TerminationStatus::Infeasible,
        Status::Unbounded => TerminationStatus::Unbounded,
        Status::InfOrUnbd => TerminationStatus::InfeasibleOrUnbounded,
        Status::Numeric => TerminationStatus::NumericError,
        Status::TimeLimit => TerminationStatus::TimeLimit,
        Status::IterationLimit => TerminationStatus::IterationLimit,
        Status::NodeLimit => TerminationStatus::NodeLimit,
        Status::Interrupted => TerminationStatus::Interrupted,
        Status::CutOff | Status::UserObjLimit => TerminationStatus::ObjectiveLimit,
        Status::SolutionLimit => TerminationStatus::SolutionLimit,
        Status::WorkLimit => TerminationStatus::WorkLimit,
        Status::MemLimit => TerminationStatus::MemoryLimit,
        Status::LocallyOptimal => TerminationStatus::LocallyOptimal,
        Status::LocallyInfeasible => TerminationStatus::LocallyInfeasible,
        // Gurobi could not meet optimality tolerances but holds a feasible point.
        Status::SubOptimal => TerminationStatus::Feasible,
        Status::Loaded => TerminationStatus::NotSolved,
        Status::InProgress => TerminationStatus::Other("Status: InProgress".into()),
    }
}

#[cfg(test)]
mod status_tests {
    use oximo_core::{SosConstraint, SosMember, VarId};

    use super::*;

    #[test]
    fn pooled_points_share_translation_parameters_before_normalization() {
        use oximo_core::prelude::*;
        let model = Model::new("pooled parameter snapshots");
        param!(model, p = 2.0);
        variable!(model, x, Binary);
        variable!(model, y, Binary);
        constraint!(model, limit, x + y <= 1.0);
        objective!(model, Max, p * x + y);
        let opts = GurobiOptions::default().pool_search_mode(2).pool_solutions(3);
        let env = default_env().unwrap();
        let mut built = build(&model, &opts, &env).unwrap();
        model.set_param(p, 4.0).unwrap();
        built.model.optimize().unwrap();
        assert_eq!(built.model.get_attr(attr::SolCount).unwrap(), 3);
        let points =
            collect_pool(&mut built.model, &built.vars, built.obj_constant, 3, &built.parameters);
        assert_eq!(points.len(), 3);
        for mut point in points {
            assert_eq!(point.parameters.values().as_ptr(), built.parameters.values().as_ptr());
            // Readback establishes provenance later in common normalization.
            point.model_id = model.id();
            assert_eq!(point.value_of(p), Ok(Some(2.0)));
            assert_eq!(point.value_of(p * x + y).unwrap(), point.objective);
        }
    }

    #[test]
    fn integer_incumbents_do_not_report_dual_status() {
        assert_eq!(collected_dual_status(ModelKind::MILP, false, true), DualStatus::NoSolution);
        assert_eq!(collected_dual_status(ModelKind::MINLP, false, true), DualStatus::NoSolution);
        assert_eq!(collected_dual_status(ModelKind::QP, false, true), DualStatus::Unknown);
        assert_eq!(collected_dual_status(ModelKind::QP, false, false), DualStatus::NoSolution);
        assert_eq!(collected_dual_status(ModelKind::MILP, true, true), DualStatus::FeasiblePoint);
    }

    #[test]
    fn native_limits_keep_distinct_termination_reasons() {
        assert_eq!(map_status(Status::UserObjLimit), TerminationStatus::ObjectiveLimit);
        assert_eq!(map_status(Status::SolutionLimit), TerminationStatus::SolutionLimit);
        assert_eq!(map_status(Status::WorkLimit), TerminationStatus::WorkLimit);
        assert_eq!(map_status(Status::MemLimit), TerminationStatus::MemoryLimit);
        assert_eq!(map_status(Status::LocallyInfeasible), TerminationStatus::LocallyInfeasible);
        assert_eq!(map_status(Status::Interrupted), TerminationStatus::Interrupted);
    }

    #[test]
    fn inactive_sos_constraints_are_skipped_without_compacting_ids() {
        let constraints = vec![
            SosConstraint {
                name: "inactive".into(),
                sos_type: SosType::Sos1,
                members: vec![SosMember { variable: VarId(0), weight: 1.0 }],
                active: false,
            },
            SosConstraint {
                name: "first".into(),
                sos_type: SosType::Sos1,
                members: vec![SosMember { variable: VarId(1), weight: 1.0 }],
                active: true,
            },
            SosConstraint {
                name: "second".into(),
                sos_type: SosType::Sos2,
                members: vec![SosMember { variable: VarId(2), weight: 1.0 }],
                active: true,
            },
        ];
        let ids: Vec<_> = active_sos_constraints(&constraints).map(|(id, _)| id).collect();
        assert_eq!(ids, [SosConstraintId(1), SosConstraintId(2)]);
    }
}

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
#[expect(clippy::cast_precision_loss)]
#[allow(clippy::wildcard_imports)]
pub mod benchmark_support {
    use oximo_core::constraint::Relate;

    use super::*;

    /// Crossover candidate used only to size the preprocessing benchmark cases.
    pub const THRESHOLD: usize = 1_024;

    pub fn model(rows: usize, degree: usize) -> Model {
        let model = Model::new("gurobi_extract_bench");
        let x = model.__var("x").lb(-5.0).ub(5.0).build();
        let y = model.__var("y").lb(-5.0).ub(5.0).build();
        let z = model.__var("z").lb(-5.0).ub(5.0).build();
        for i in 0..rows {
            let lhs = match degree {
                1 => (x + 2.0 * y - z).into_dynamic(),
                2 => x.powi(2) + y,
                _ => (x * y * z).into_dynamic(),
            };
            model.__add_constraint_auto(lhs.le(i as f64 + 10.0));
        }
        model.__minimize(x + y + z);
        model
    }

    /// Number of columns in the structured benchmark models.
    const COLUMNS: usize = 1_000;

    fn columns(model: &Model) -> Vec<oximo_expr::VariableHandle<'_>> {
        (0..COLUMNS).map(|j| model.__var(format!("x{j}")).lb(-5.0).ub(5.0).build()).collect()
    }

    /// Affine body over `width` pseudo-randomly spread columns of row `i`.
    fn affine<'a>(
        xs: &[oximo_expr::VariableHandle<'a>],
        i: usize,
        width: usize,
    ) -> oximo_expr::Expr<'a> {
        (0..width)
            .map(|k| {
                let j = (i * 7_919 + k * 104_729) % xs.len();
                ((k % 5) as f64 + 1.0) * xs[j]
            })
            .sum::<oximo_expr::Expr<'a, oximo_expr::Affine>>()
            .into_dynamic()
    }

    /// LP with about 20 nonzeros per row: half `<=` rows and half ranges.
    pub fn lp_dense(rows: usize) -> Model {
        let model = Model::new("gurobi_lp_dense_bench");
        let xs = columns(&model);
        for i in 0..rows {
            let body = affine(&xs, i, 20);
            if i % 2 == 0 {
                model.__add_constraint_auto(body.le(i as f64 + 10.0));
            } else {
                model.__add_constraint_interval(
                    format!("r{i}"),
                    body,
                    -1.0 - i as f64,
                    1.0 + i as f64,
                );
            }
        }
        model.__minimize(xs[0] + xs[1]);
        model
    }

    /// QCP whose rows carry eight squares plus a cross term over spread columns.
    pub fn qcp(rows: usize) -> Model {
        let model = Model::new("gurobi_qcp_bench");
        let xs = columns(&model);
        for i in 0..rows {
            let a = xs[i % COLUMNS];
            let b = xs[(i * 31 + 7) % COLUMNS];
            let squares: oximo_expr::Expr<'_> =
                (0..8).map(|k| xs[(i * 13 + k * 101) % COLUMNS].powi(2)).sum();
            let lhs = squares + a * b + affine(&xs, i, 8);
            model.__add_constraint_auto(lhs.le(i as f64 + 50.0));
        }
        model.__minimize(xs[0] + xs[1]);
        model
    }

    /// NLP rows mixing products, exp/log trees and abs/min auxiliaries.
    pub fn nlp(rows: usize) -> Model {
        let model = Model::new("gurobi_nlp_bench");
        let xs = columns(&model);
        for i in 0..rows {
            let x = xs[i % COLUMNS];
            let y = xs[(i * 31 + 7) % COLUMNS];
            let z = xs[(i * 17 + 3) % COLUMNS];
            let lhs = match i % 3 {
                0 => (x * y * z).into_dynamic() + affine(&xs, i, 4),
                1 => x.exp().into_dynamic() + (y + 6.0).log().into_dynamic() + affine(&xs, i, 4),
                _ => x.abs().into_dynamic() + y.min(z).into_dynamic() + affine(&xs, i, 4),
            };
            model.__add_constraint_auto(lhs.le(i as f64 + 100.0));
        }
        model.__minimize(xs[0] + xs[1]);
        model
    }

    /// Explicit cones with affine heads and a mix of single-variable and affine
    /// terms.
    pub fn soc(rows: usize) -> Model {
        let model = Model::new("gurobi_soc_bench");
        let xs = columns(&model);
        let spread = |i: usize, width: usize| -> oximo_expr::Expr<'_, oximo_expr::Affine> {
            (0..width)
                .map(|k| ((k % 5) as f64 + 1.0) * xs[(i * 7_919 + k * 104_729) % COLUMNS])
                .sum()
        };
        for i in 0..rows {
            let terms = [
                xs[i % COLUMNS] + 0.0,
                xs[(i * 31 + 7) % COLUMNS] + 0.0,
                spread(i, 3),
                spread(i + 1, 4) + 1.0,
            ];
            let head = spread(i + 2, 3) + 50.0;
            if i % 3 == 2 {
                model.add_rotated_soc_constraint(
                    format!("r{i}"),
                    terms,
                    head,
                    spread(i + 3, 2) + 50.0,
                );
            } else {
                model.add_soc_constraint(format!("c{i}"), terms, head);
            }
        }
        model.__minimize(xs[0] + xs[1]);
        model
    }

    /// Create a Gurobi environment once for repeated translation benchmarks.
    pub fn environment() -> Result<Env, SolverError> {
        default_env()
    }

    /// Translate with an explicit parallelism override (`None` = automatic).
    pub fn translate_with(
        model: &Model,
        env: &Env,
        parallel: Option<bool>,
    ) -> Result<usize, SolverError> {
        let mut options = GurobiOptions::default();
        options.parallel_build = parallel;
        let built = build(model, &options, env)?;
        Ok(built.vars.len() + built.constrs.len() + built.soc_rows.len())
    }
}

#[cfg(test)]
mod refresh_tests {
    use super::*;
    use oximo_core::prelude::*;
    use oximo_solver::resident::PreparationChange;

    #[test]
    fn linear_row_refresh_sums_repeated_variables_and_clears_removed_coefficients() {
        let m = Model::new("repeated row coefficients");
        variable!(m, 0.0 <= x <= 3.0);
        variable!(m, 0.0 <= y <= 3.0);
        let row = constraint!(m, row, x + y <= 6.0);
        objective!(m, Max, x);
        let mut built = build_prepared(
            &m,
            &GurobiOptions::default(),
            &default_env().unwrap(),
            &LoweringContext::new(&m).unwrap(),
        )
        .unwrap();

        let arena = m.__sum_context();
        let x_id = x.var_id().unwrap();
        let root = arena.borrow_mut().linear(vec![(x_id, 1.0), (x_id, 2.0)], 0.0);
        let expression = oximo_expr::Expr::new(root, arena).as_affine().unwrap();
        m.set_constraint_function(row, expression.into_function()).unwrap();
        let prepared = LoweringContext::new(&m).unwrap();
        let change = PreparationChange::Selected(
            vec![oximo_core::ParameterTarget::Algebraic(row.row_id())].into(),
        );
        assert!(built.refresh(&prepared, &change).unwrap());

        let [GurobiRow::Lin(native_row)] = built.constrs[row.row_id().index()].rows.as_slice()
        else {
            panic!("expected a linear row");
        };
        let x_coefficient = built.model.get_coeff(&built.vars[x_id.index()], native_row).unwrap();
        let y_coefficient =
            built.model.get_coeff(&built.vars[y.var_id().unwrap().index()], native_row).unwrap();
        assert!((x_coefficient - 3.0).abs() <= f64::EPSILON);
        assert!(y_coefficient.abs() <= f64::EPSILON);
    }

    #[test]
    fn refresh_rebuilds_for_missing_active_mappings() {
        let m = Model::new("missing active mappings");

        param!(m, p = 1.0);
        variable!(m, -2.0 <= x <= 2.0);
        variable!(m, b, Binary);
        param!(m, radius = 3.0);
        soc_constraint!(m, cone, [p * x] <= radius);
        indicator_constraint!(m, row, b == 1 => p * x <= 1.0);
        objective!(m, Max, x);

        let prepared = LoweringContext::new(&m).unwrap();
        let mut built =
            build_prepared(&m, &GurobiOptions::default(), &default_env().unwrap(), &prepared)
                .unwrap();
        built.soc_rows.clear();
        let change = PreparationChange::Selected(
            vec![oximo_core::ParameterTarget::SecondOrderCone(SocConstraintId(0))].into(),
        );
        assert!(!built.refresh(&prepared, &change).unwrap());

        built.indicators.clear();
        let change = PreparationChange::Selected(
            vec![oximo_core::ParameterTarget::Indicator(IndicatorConstraintId(0))].into(),
        );
        assert!(!built.refresh(&prepared, &change).unwrap());
    }
}

#[cfg(test)]
mod parallel_tests {
    use super::*;
    use oximo_core::constraint::Relate;

    fn mixed_model(rows: usize) -> Model {
        let model = Model::new("parallel_equivalence");
        let xs: Vec<_> =
            (0..64).map(|j| model.__var(format!("x{j}")).lb(-2.0).ub(2.0).build()).collect();
        for i in 0..rows {
            let x = xs[i % 64];
            let y = xs[(i * 7 + 3) % 64];
            let z = xs[(i * 13 + 5) % 64];
            let affine = (x + 2.0 * y - z + 0.5 * x).into_dynamic();
            let bound = 10.0 + f64::from(u8::try_from(i % 17).unwrap());
            match i % 7 {
                0 => {
                    model.__add_constraint_auto(affine.le(bound));
                }
                1 => {
                    model.__add_constraint_interval(format!("range{i}"), affine, -bound, bound);
                }
                2 => {
                    model.__add_constraint_auto((x.powi(2) + x * y + affine).le(bound));
                }
                3 => {
                    let product = (x * y * z).into_dynamic();
                    model.__add_constraint_auto((product.clone() + product + affine).ge(-bound));
                }
                4 => {
                    let lhs = x.exp().into_dynamic() + (y + 3.0).log().into_dynamic() + affine;
                    model.__add_constraint_auto(lhs.le(bound + 20.0));
                }
                5 => {
                    let lhs = x.abs().into_dynamic() + y.min(z).into_dynamic() + affine;
                    model.__add_constraint_auto(lhs.eq(0.25));
                }
                _ => {
                    // Two-sided nonlinear row: both sides become native rows.
                    let lhs = x.sin().into_dynamic() + affine;
                    model.__add_constraint_interval(format!("nlrange{i}"), lhs, -bound, bound);
                }
            }
        }
        // Cones mixing direct and auxiliary heads and terms, including a term
        // that reuses a direct head and a repeated term.
        let heads: Vec<_> =
            (0..8).map(|j| model.__var(format!("t{j}")).lb(0.0).ub(10.0).build()).collect();
        for i in 0..rows / 4 {
            let (x, y) = (xs[i % 64], xs[(i * 7 + 3) % 64]);
            let (t, u) = (heads[i % 8], heads[(i + 3) % 8]);
            let terms = [x + 0.0, 2.0 * y + x - 1.0, 3.0 * x, t + 0.0];
            match i % 3 {
                0 => drop(model.add_soc_constraint(format!("cone{i}"), terms, t)),
                1 => drop(model.add_soc_constraint(format!("cone{i}"), terms, x + y + 5.0)),
                _ => drop(model.add_rotated_soc_constraint(
                    format!("cone{i}"),
                    terms,
                    2.0 * t,
                    u + 1.0,
                )),
            }
        }
        model.__minimize(
            xs.iter().map(|&x| 1.0 * x).sum::<oximo_expr::Expr<'_, oximo_expr::Affine>>(),
        );
        model
    }

    fn build_with(model: &Model, env: &Env, parallel: bool) -> Built {
        let prepared = prepare_model(model).unwrap();
        let validated = validate_prepared(model, &prepared).unwrap();
        let options = GurobiOptions::default().parallel_build(parallel);
        build_validated(model, &options, env, validated, true).unwrap()
    }

    #[test]
    fn parallel_lowering_writes_the_same_native_model() {
        let env = default_env().unwrap();
        let model = mixed_model(3 * Weight::Light.threshold());
        let dir = std::env::temp_dir().join(format!("oximo-gurobi-par-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut files = Vec::new();
        for parallel in [false, true] {
            let mut built = build_with(&model, &env, parallel);
            built.model.update().unwrap();
            let path = dir.join(format!("model-{parallel}.lp"));
            built.model.write(&path).unwrap();
            files.push(std::fs::read_to_string(&path).unwrap());
            for handle in &built.constrs {
                assert!(handle.rows.len() <= 2);
            }
        }
        std::fs::remove_dir_all(&dir).ok();
        assert!(files[0].contains("aux_nl_"), "nonlinear rows must be present");
        assert!(files[0].contains("cone1_link"), "cone link rows must be present");
        assert!(files[0] == files[1], "serial and parallel builds wrote different models");
    }
}
