//! Model to POUNCE adapter.
//! Shared setup, status/result mapping, and the option helpers used by
//! both the exact-derivative path ([`crate::exact`], enzyme) and the
//! stable hybrid path ([`crate::stable`]).

use oximo_core::ModelCore;
use oximo_solver::SolutionValues;
use oximo_solver::prepare::LoweringContext;
use oximo_solver::reconstruct::{ObjectiveTransform, finalize_result};

use std::time::{Duration, Instant};

use oximo_core::{ModelSignature, ObjectiveSense};
use oximo_solver::{
    DualStatus, PrimalStatus, SolutionPoint, SolverError, SolverResult, TerminationStatus,
};
use pounce_rs::ApplicationReturnStatus;
use pounce_rs::pounce_common::options_list::OptionsList;
use rustc_hash::FxHashMap;

use crate::options::{PounceAlgorithm, PounceOptionValue, PounceOptions, PounceSolverSelection};

#[cfg(feature = "enzyme")]
use crate::exact as backend;
#[cfg(not(feature = "enzyme"))]
use crate::stable as backend;

/// POUNCE treats bounds at or beyond +-2e19 as infinite.
pub(crate) const POUNCE_INFINITY: f64 = 2.0e19;

/// Bounds and objective sense snapshotted from the model, shared by both
/// derivative paths.
pub(crate) struct Prepared {
    pub sign: f64,
    pub x_l: Vec<f64>,
    pub x_u: Vec<f64>,
    pub g_l: Vec<f64>,
    pub g_u: Vec<f64>,
    pub x0: Vec<f64>,
}

/// A full primal-dual point, kept by a persistent handle to warm-start the
/// next solve. Both derivative paths reuse the whole point.
#[derive(Clone, Debug)]
pub(crate) struct WarmStart {
    pub x: Vec<f64>,
    pub z_l: Vec<f64>,
    pub z_u: Vec<f64>,
    pub lambda: Vec<f64>,
    pub mu: Option<f64>,
    pub sqp_working: Option<pounce_rs::sqp::WorkingSet>,
}

/// Backend-agnostic solve outcome, mapped into a [`SolverResult`] by
/// [`assemble`].
///
/// Objective and multipliers are in POUNCE's minimization sense
/// (a `Maximize` model is posed as `min -f`) and [`assemble`] undoes the sign.
pub(crate) struct Outcome {
    pub has_point: bool,
    pub termination: TerminationStatus,
    pub dual_status: DualStatus,
    /// Native POUNCE/convex-route status label.
    pub raw_status: String,
    pub x: Vec<f64>,
    pub lambda: Vec<f64>,
    /// Explicit second-order-cone dual vectors, in declared component order.
    pub soc_dual: oximo_solver::SocDuals,
    pub reduced: Option<Vec<f64>>,
    pub objective: Option<f64>,
    pub iterations: u64,
    pub warm: Option<WarmStart>,
    /// Reconstructed solver log (minimization sense), captured when `verbose`.
    pub raw_log: Option<String>,
}

/// Translate `model`, solve with POUNCE (cold), and map the outcome.
///
/// # Errors
///
/// [`SolverError::IncompatibleModel`] for discrete or semi-continuous variables, SOS,
/// indicators, PSD cones or a route the model does not fit, and
/// [`SolverError::Core`] for a model with neither an objective nor a declared
/// feasibility problem.
pub fn solve(model: &ModelCore, opts: &PounceOptions) -> Result<SolverResult, SolverError> {
    let profile = oximo_solver::Solver::profile(&crate::Pounce, opts);
    let prepared = profile.prepare_checked(model)?;
    drop(profile);
    let route = checked_route(&prepared, opts)?;
    solve_routed(model, &prepared, route, opts)
}

/// The route for a model that passed the profile check with `prepared`
/// captured.
pub(crate) fn checked_route(
    prepared: &LoweringContext<'_>,
    opts: &PounceOptions,
) -> Result<crate::convex::Route, SolverError> {
    validate_algorithm(prepared.signature(), opts)
        .and_then(|_| crate::convex::route(prepared, opts))
        .map_err(|error| {
            let profile = oximo_solver::Solver::profile(&crate::Pounce, opts);
            SolverError::IncompatibleModel(Box::new(oximo_solver::CompatibilityReport {
                solver: profile.name.to_string(),
                errors: vec![oximo_solver::RequirementDiagnostic::adapter(
                    "POUNCE route",
                    error.to_string(),
                )],
                conditions: Vec::new(),
            }))
        })
}

/// [`solve`] for a model that passed the profile check with `prepared`
/// captured and the route checks with `route`.
pub(crate) fn solve_routed(
    model: &ModelCore,
    prepared: &LoweringContext<'_>,
    route: crate::convex::Route,
    opts: &PounceOptions,
) -> Result<SolverResult, SolverError> {
    if let Some(search) = &opts.minima {
        return crate::minima::solve(model, prepared, opts, search);
    }
    if route != crate::convex::Route::Nlp {
        return crate::convex::solve(model, prepared, opts, route);
    }
    solve_nlp_prepared(model, prepared, opts)
}

fn solve_nlp_prepared(
    model: &ModelCore,
    prepared: &LoweringContext<'_>,
    opts: &PounceOptions,
) -> Result<SolverResult, SolverError> {
    solve_nlp_since_prepared(model, prepared, opts, Instant::now())
}

/// Solve through the NLP route while charging time already spent by an
/// automatic convex attempt to the reported solve duration.
pub(crate) fn solve_nlp_since_prepared(
    model: &ModelCore,
    prepared: &LoweringContext<'_>,
    opts: &PounceOptions,
    started: Instant,
) -> Result<SolverResult, SolverError> {
    let prep = setup_prepared(prepared, opts)?;
    let oracle = backend::build(model)?;
    let outcome = backend::run(model, &oracle, &prep, opts, None)?;
    Ok(assemble(
        prep.sign,
        outcome,
        started.elapsed(),
        model,
        prepared.arena().parameter_snapshot(),
    ))
}

/// Apply local-infeasibility second opinions after a resident TNLP session.
/// POUNCE's session API does not expose the application needed by its ladder.
pub(crate) fn run_nlp_retries_after(
    model: &ModelCore,
    oracle: &backend::Oracle,
    prep: &Prepared,
    opts: &PounceOptions,
    started: Instant,
    mut original: Outcome,
) -> Result<Outcome, SolverError> {
    if original.termination != TerminationStatus::LocallyInfeasible {
        return Ok(original);
    }

    // These retries change interior-point controls and cannot provide a
    // meaningful second opinion for the active-set SQP algorithm.
    if selected_algorithm(opts)? != PounceAlgorithm::InteriorPoint {
        return Ok(original);
    }

    let scaling = effective_string(opts, "feral_scaling");
    if retry_enabled(opts, "feral_infeasibility_scaling_retry")
        && scaling.as_deref() != Some("mc64")
    {
        if let Some(retry_opts) = retry_options(opts, started, "feral_scaling", "mc64") {
            match backend::run(model, oracle, prep, &retry_opts, None) {
                Ok(mut retry) if retry.termination == TerminationStatus::LocallyOptimal => {
                    merge_retry_log(&original, &mut retry, "MC64 scaling", true);
                    return Ok(retry);
                }
                Ok(retry) => merge_retry_log(&retry, &mut original, "MC64 scaling", false),
                Err(error) => record_retry_error(&mut original, "MC64 scaling", &error),
            }
        } else {
            record_retry_skip(&mut original, "MC64 scaling");
        }
    }

    let adaptive = effective_mu_is_adaptive(opts);
    if retry_enabled(opts, "infeasibility_mu_strategy_retry") && !adaptive {
        if let Some(retry_opts) = retry_options(opts, started, "mu_strategy", "adaptive") {
            match backend::run(model, oracle, prep, &retry_opts, None) {
                Ok(mut retry) if retry.termination == TerminationStatus::LocallyOptimal => {
                    merge_retry_log(&original, &mut retry, "adaptive mu", true);
                    return Ok(retry);
                }
                Ok(retry) => merge_retry_log(&retry, &mut original, "adaptive mu", false),
                Err(error) => record_retry_error(&mut original, "adaptive mu", &error),
            }
        } else {
            record_retry_skip(&mut original, "adaptive mu");
        }
    }
    Ok(original)
}

/// Whether a second-opinion retry runs, mirroring POUNCE's ladder.
fn retry_enabled(opts: &PounceOptions, retry: &str) -> bool {
    effective_bool(opts, retry).unwrap_or_else(|| {
        !effective_string(opts, "second_opinion")
            .is_some_and(|value| value.eq_ignore_ascii_case("off"))
    })
}

fn effective_mu_is_adaptive(opts: &PounceOptions) -> bool {
    let mut adaptive = opts.mu_strategy == Some(crate::options::MuStrategy::Adaptive);
    for (name, value) in &opts.extra {
        if name.eq_ignore_ascii_case("mu_strategy")
            && let PounceOptionValue::Str(value) = value
        {
            adaptive = value.eq_ignore_ascii_case("adaptive");
        }
    }
    adaptive
}

fn retry_options(
    opts: &PounceOptions,
    started: Instant,
    name: &str,
    value: &str,
) -> Option<PounceOptions> {
    let mut retry = opts.clone().set(name, value);
    if let Some(limit) = opts.universal.time_limit {
        let remaining = limit.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            return None;
        }
        retry.universal.time_limit = Some(remaining);
    }
    Some(retry)
}

fn merge_retry_log(source: &Outcome, target: &mut Outcome, label: &str, promoted: bool) {
    let Some(target_log) = &mut target.raw_log else {
        return;
    };
    let disposition = if promoted { "promoted" } else { "did not converge, original retained" };
    let mut merged = if promoted {
        source.raw_log.clone().unwrap_or_default()
    } else {
        std::mem::take(target_log)
    };
    use std::fmt::Write as _;
    let _ = writeln!(merged, "POUNCE local-infeasibility second opinion ({label}): {disposition}");
    if promoted {
        merged.push_str(target_log);
    } else if let Some(source_log) = &source.raw_log {
        merged.push_str(source_log);
    }
    *target_log = merged;
}

fn record_retry_error(original: &mut Outcome, label: &str, error: &SolverError) {
    let Some(log) = &mut original.raw_log else {
        return;
    };
    use std::fmt::Write as _;
    let _ = writeln!(
        log,
        "POUNCE local-infeasibility second opinion ({label}) failed: {error}, original retained"
    );
}

fn record_retry_skip(original: &mut Outcome, label: &str) {
    let Some(log) = &mut original.raw_log else {
        return;
    };
    use std::fmt::Write as _;
    let _ = writeln!(
        log,
        "POUNCE local-infeasibility second opinion ({label}) skipped: time budget exhausted"
    );
}

fn effective_bool(opts: &PounceOptions, name: &str) -> Option<bool> {
    opts.effective_bool(name)
}

fn effective_string(opts: &PounceOptions, name: &str) -> Option<String> {
    opts.effective_string(name)
}

/// Algorithm check, sign, and bound snapshot for a model that passed the
/// profile and route checks, which reject PSD cones and explicit cones outside
/// the convex SOCP route.
pub(crate) fn setup_prepared(
    prepared: &LoweringContext<'_>,
    opts: &PounceOptions,
) -> Result<Prepared, SolverError> {
    validate_algorithm(prepared.signature(), opts)?;
    let sign = match prepared.objective().map(|o| o.sense) {
        Some(ObjectiveSense::Maximize) => -1.0,
        _ => 1.0,
    };

    let vars = prepared.variables();
    let mut x_l = Vec::with_capacity(vars.len());
    let mut x_u = Vec::with_capacity(vars.len());
    let mut x0 = Vec::with_capacity(vars.len());
    for v in vars {
        x_l.push(v.lb.max(-POUNCE_INFINITY));
        x_u.push(v.ub.min(POUNCE_INFINITY));
        x0.push(v.initial.unwrap_or_else(|| initial_guess(v.lb, v.ub)));
    }

    let model_constraints = prepared.constraints();
    let constraints = model_constraints.algebraic();
    let mut g_l = Vec::with_capacity(constraints.len());
    let mut g_u = Vec::with_capacity(constraints.len());
    for c in constraints {
        g_l.push(c.lower.max(-POUNCE_INFINITY));
        g_u.push(c.upper.min(POUNCE_INFINITY));
    }

    Ok(Prepared { sign, x_l, x_u, g_l, g_u, x0 })
}

/// Resolve the NLP algorithm after raw options (which apply last).
pub(crate) fn selected_algorithm(opts: &PounceOptions) -> Result<PounceAlgorithm, SolverError> {
    let mut algorithm = opts.algorithm.unwrap_or_default();

    for (name, value) in &opts.extra {
        if name.eq_ignore_ascii_case("algorithm") {
            let PounceOptionValue::Str(value) = value else {
                return Err(SolverError::Backend(
                    "pounce option `algorithm` must be a string".into(),
                ));
            };

            algorithm = match value.to_ascii_lowercase().as_str() {
                "interior-point" => PounceAlgorithm::InteriorPoint,
                "active-set-sqp" => PounceAlgorithm::ActiveSetSqp,
                _ => {
                    return Err(SolverError::Backend(format!(
                        "pounce algorithm `{value}` is unsupported; use `interior-point` or `active-set-sqp`"
                    )));
                }
            };
        }
    }

    Ok(algorithm)
}

/// Resolve structural routing after raw options (which apply last).
pub(crate) fn selected_solver(opts: &PounceOptions) -> Result<PounceSolverSelection, SolverError> {
    let mut selection = opts.solver_selection.unwrap_or_default();
    for (name, value) in &opts.extra {
        if name.eq_ignore_ascii_case("solver_selection") {
            let PounceOptionValue::Str(value) = value else {
                return Err(SolverError::Backend(
                    "pounce option `solver_selection` must be a string".into(),
                ));
            };
            selection = PounceSolverSelection::parse(value).ok_or_else(|| {
                SolverError::Backend(format!(
                    "pounce solver_selection `{value}` is unsupported. Use auto, nlp, lp-ipm, qp-ipm, qp-active-set, or socp"
                ))
            })?;
        }
    }
    Ok(selection)
}

pub(crate) fn validate_algorithm(
    signature: ModelSignature,
    opts: &PounceOptions,
) -> Result<PounceAlgorithm, SolverError> {
    let algorithm = selected_algorithm(opts)?;
    // Both algorithms solve every continuous structure POUNCE distinguishes.
    if crate::options::Structure::of(signature).is_some() {
        Ok(algorithm)
    } else {
        Err(SolverError::Backend(format!(
            "pounce {} cannot solve this structure: {signature}",
            algorithm.as_str()
        )))
    }
}

/// Midpoint of finite bounds, otherwise zero clipped into the bounds.
fn initial_guess(lb: f64, ub: f64) -> f64 {
    if lb.is_finite() && ub.is_finite() { f64::midpoint(lb, ub) } else { 0.0_f64.clamp(lb, ub) }
}

/// Map a POUNCE application status onto oximo's termination taxonomy.
/// Native NLP feasibility evidence, including an unscaled residual check for
/// interrupted/limited solves. Missing statistics never establish feasibility.
pub(crate) fn nlp_has_point(
    status: ApplicationReturnStatus,
    stats: &pounce_rs::pounce_nlp::solve_statistics::SolveStatistics,
    opts: &PounceOptions,
) -> bool {
    use ApplicationReturnStatus as A;
    if matches!(status, A::SolveSucceeded | A::SolvedToAcceptableLevel | A::FeasiblePointFound) {
        return true;
    }
    let tol = opts.effective_num("constr_viol_tol").unwrap_or(1e-4);
    matches!(
        status,
        A::MaximumIterationsExceeded
            | A::MaximumCpuTimeExceeded
            | A::MaximumWallTimeExceeded
            | A::UserRequestedStop
    ) && [stats.final_unscaled_constr_viol, stats.final_declared_box_viol]
        .iter()
        .all(|v| v.is_finite() && *v <= tol)
}

pub(crate) fn map_status(s: ApplicationReturnStatus) -> TerminationStatus {
    use ApplicationReturnStatus as A;
    match s {
        A::SolveSucceeded | A::SolvedToAcceptableLevel => TerminationStatus::LocallyOptimal,
        A::FeasiblePointFound => TerminationStatus::Feasible,
        A::InfeasibleProblemDetected => TerminationStatus::LocallyInfeasible,
        A::MaximumIterationsExceeded => TerminationStatus::IterationLimit,
        A::MaximumCpuTimeExceeded | A::MaximumWallTimeExceeded => TerminationStatus::TimeLimit,
        A::UserRequestedStop => TerminationStatus::Interrupted,
        A::SearchDirectionBecomesTooSmall
        | A::RestorationFailed
        | A::ErrorInStepComputation
        | A::InvalidNumberDetected => TerminationStatus::NumericError,
        other => TerminationStatus::Other(format!("{other:?}")),
    }
}

/// Assemble a [`SolverResult`], undoing the maximize sign flip: the reported
/// objective is `sign * pounce_obj`, the LP-convention dual is `−sign * lambda`,
/// and the reduced cost is `sign * (z_l − z_u)`.
pub(crate) fn assemble(
    sign: f64,
    mut o: Outcome,
    elapsed: Duration,
    model: &ModelCore,
    parameters: oximo_solver::ParameterSnapshot,
) -> SolverResult {
    let model_id = model.id();
    let num_variables = model.num_variables();
    let has_point = o.has_point;

    let mut solutions = Vec::new();
    let mut dual = SolutionValues::default();
    let mut reduced_costs = SolutionValues::default();
    let mut soc_dual = oximo_solver::SocDuals::new();

    if has_point {
        let primal =
            oximo_solver::reconstruct::project_owned_primal(o.x, num_variables).unwrap_or_default();
        for value in &mut o.lambda {
            *value *= -sign;
        }
        dual = SolutionValues::from_dense(o.lambda);
        if let Some(mut red) = o.reduced {
            for value in &mut red {
                *value *= sign;
            }
            reduced_costs = SolutionValues::from_dense(red);
        }
        soc_dual = o.soc_dual;
        solutions.push(SolutionPoint {
            model_id,
            primal,
            objective: o
                .objective
                .and_then(|f| ObjectiveTransform { sign, offset: 0.0 }.restore(f)),
            parameters: parameters.clone(),
        });
    }

    let primal_status = PrimalStatus::infer(&o.termination, has_point);
    finalize_result(
        SolverResult {
            semantic_dual: FxHashMap::default(),
            model_id,
            termination: o.termination,
            primal_status,
            dual_status: o.dual_status,
            solutions,
            dual,
            soc_dual,
            psd_dual: FxHashMap::default(),
            reduced_costs,
            best_bound: None,
            gap: None,
            solve_time: elapsed,
            iterations: o.iterations,
            node_count: None,
            raw_status: Some(o.raw_status.into()),
            raw_log: o.raw_log,
            solver_name: Some(crate::Pounce::NAME.into()),
            solver_version: None,
            parameters,
        },
        model,
        num_variables,
    )
}

/// The effective `print_level`:
/// Explicit `print_level`, else 5 when `verbose`, else 0 (quiet).
pub(crate) fn print_level(opts: &PounceOptions) -> i32 {
    opts.print_level.map_or(if opts.universal.verbose == Some(true) { 5 } else { 0 }, |v| {
        i32::try_from(v).unwrap_or(i32::MAX)
    })
}

pub(crate) fn mu_strategy_str(s: crate::options::MuStrategy) -> &'static str {
    match s {
        crate::options::MuStrategy::Monotone => "monotone",
        crate::options::MuStrategy::Adaptive => "adaptive",
    }
}

/// An option POUNCE rejected (unknown name or out-of-range value) as a
/// [`SolverError`].
fn opt_error(name: &str, e: &impl std::fmt::Display) -> SolverError {
    SolverError::Backend(format!("pounce rejected option `{name}`: {e}"))
}

fn set_num(list: &mut OptionsList, name: &str, v: f64) -> Result<(), SolverError> {
    list.set_numeric_value(name, v, true, true).map(|_| ()).map_err(|e| opt_error(name, &e))
}

fn set_int(list: &mut OptionsList, name: &str, v: i32) -> Result<(), SolverError> {
    list.set_integer_value(name, v, true, true).map(|_| ()).map_err(|e| opt_error(name, &e))
}

pub(crate) fn set_str(list: &mut OptionsList, name: &str, v: &str) -> Result<(), SolverError> {
    list.set_string_value(name, v, true, true).map(|_| ()).map_err(|e| opt_error(name, &e))
}

fn set_bool(list: &mut OptionsList, name: &str, v: bool) -> Result<(), SolverError> {
    list.set_bool_value(name, v, true, true).map(|_| ()).map_err(|e| opt_error(name, &e))
}

pub(crate) fn convex_only_option(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "qp_presolve"
            | "qp_tau"
            | "qp_tau_max"
            | "qp_reg"
            | "qp_infeas_tol"
            | "qp_hsde"
            | "qp_equilibrate"
            | "qp_crossover"
            | "qp_gondzio_corr"
    )
}

/// Apply [`PounceOptions`] onto POUNCE's option list (from `IpoptApplication::options_mut()`),
/// surfacing an invalid name or out-of-range value as a [`SolverError::Backend`].
/// Both derivative paths apply onto the live application via [`crate::tnlp::run`].
pub(crate) fn apply_options(
    list: &mut OptionsList,
    opts: &PounceOptions,
    warm: bool,
) -> Result<(), SolverError> {
    set_int(list, "print_level", print_level(opts))?;
    if warm {
        set_str(list, "warm_start_init_point", "yes")?;
    }
    if let Some(tol) = opts.tol {
        set_num(list, "tol", tol)?;
    }
    if let Some(n) = opts.max_iter {
        set_int(list, "max_iter", i32::try_from(n).unwrap_or(i32::MAX))?;
    }
    if let Some(limit) = opts.universal.time_limit {
        set_num(list, "max_wall_time", limit.as_secs_f64())?;
    }
    if let Some(s) = opts.mu_strategy {
        set_str(list, "mu_strategy", mu_strategy_str(s))?;
    }
    if let Some(algorithm) = opts.algorithm {
        set_str(list, "algorithm", algorithm.as_str())?;
    }
    if let Some(selection) = opts.solver_selection {
        set_str(list, "solver_selection", selection.as_str())?;
    }
    for &(name, v) in opts.num_opts() {
        if !convex_only_option(name) {
            set_num(list, name, v)?;
        }
    }
    for &(name, v) in opts.int_opts() {
        if !convex_only_option(name) {
            set_int(list, name, v)?;
        }
    }
    for (name, v) in opts.str_opts() {
        set_str(list, name, v)?;
    }
    for &(name, v) in opts.bool_opts() {
        if !convex_only_option(name) {
            set_bool(list, name, v)?;
        }
    }
    for (name, value) in &opts.extra {
        if convex_only_option(name) {
            continue;
        }
        match value {
            PounceOptionValue::Num(v) => set_num(list, name, *v)?,
            PounceOptionValue::Int(v) => set_int(list, name, *v)?,
            PounceOptionValue::Str(v) => set_str(list, name, v)?,
            PounceOptionValue::Bool(v) => set_bool(list, name, *v)?,
        }
    }
    Ok(())
}

#[cfg(test)]
mod retry_tests {
    use super::*;
    use crate::options::MuStrategy;
    use oximo_core::Model;

    #[test]
    fn second_opinion_off_disables_only_unset_retries() {
        let rung = "infeasibility_mu_strategy_retry";
        assert!(retry_enabled(&PounceOptions::default(), rung));
        assert!(retry_enabled(&PounceOptions::default().second_opinion("auto"), rung));
        assert!(!retry_enabled(&PounceOptions::default().second_opinion("off"), rung));
        assert!(!retry_enabled(&PounceOptions::default().set("second_opinion", "OFF"), rung));
        assert!(retry_enabled(
            &PounceOptions::default().second_opinion("off").infeasibility_mu_strategy_retry(true),
            rung
        ));
        assert!(!retry_enabled(
            &PounceOptions::default().infeasibility_mu_strategy_retry(false),
            rung
        ));
    }

    #[test]
    fn local_infeasibility_and_missing_limit_statistics_remain_uncertified() {
        use pounce_rs::pounce_nlp::solve_statistics::SolveStatistics;
        assert_eq!(
            map_status(ApplicationReturnStatus::InfeasibleProblemDetected),
            TerminationStatus::LocallyInfeasible
        );
        let mut stats = SolveStatistics::default();
        let status = ApplicationReturnStatus::MaximumIterationsExceeded;
        let opts = PounceOptions::default().constr_viol_tol(1e-6);
        assert!(!nlp_has_point(status, &stats, &opts));
        stats.final_unscaled_constr_viol = 1e-7;
        assert!(!nlp_has_point(status, &stats, &opts));
        stats.final_declared_box_viol = 1e-5;
        assert!(!nlp_has_point(status, &stats, &opts));
        stats.final_declared_box_viol = 1e-7;
        assert!(nlp_has_point(status, &stats, &opts));
    }

    #[test]
    fn raw_mu_strategy_has_final_precedence() {
        let monotone = PounceOptions::default()
            .mu_strategy(MuStrategy::Adaptive)
            .set("mu_strategy", "monotone");
        assert!(!effective_mu_is_adaptive(&monotone));

        let adaptive = PounceOptions::default()
            .mu_strategy(MuStrategy::Monotone)
            .set("mu_strategy", "adaptive");
        assert!(effective_mu_is_adaptive(&adaptive));
    }

    #[test]
    fn raw_mu_strategy_ignores_case_and_keeps_last_override() {
        let adaptive = PounceOptions::default()
            .mu_strategy(MuStrategy::Monotone)
            .set("MU_STRATEGY", "AdApTiVe");
        assert!(effective_mu_is_adaptive(&adaptive));

        let monotone = adaptive.set("Mu_Strategy", "MONOTONE");
        assert!(!effective_mu_is_adaptive(&monotone));
        assert!(effective_mu_is_adaptive(&monotone.set("mu_strategy", "ADAPTIVE")));
    }

    #[test]
    fn retries_do_not_start_after_the_shared_budget_expires() {
        let mut opts = PounceOptions::default();
        opts.universal.time_limit = Some(Duration::ZERO);
        assert!(retry_options(&opts, Instant::now(), "mu_strategy", "adaptive").is_none());
    }

    #[test]
    fn failed_retry_log_retains_both_attempts_in_order() {
        let mut original = logged_outcome("original\n");
        let retry = logged_outcome("retry\n");
        merge_retry_log(&retry, &mut original, "MC64 scaling", false);
        assert_eq!(
            original.raw_log.as_deref(),
            Some(
                "original\nPOUNCE local-infeasibility second opinion (MC64 scaling): did not converge, original retained\nretry\n"
            )
        );
    }

    #[test]
    fn promoted_retry_log_retains_both_attempts_in_order() {
        let original = logged_outcome("original\n");
        let mut retry = logged_outcome("retry\n");
        merge_retry_log(&original, &mut retry, "adaptive mu", true);
        assert_eq!(
            retry.raw_log.as_deref(),
            Some(
                "original\nPOUNCE local-infeasibility second opinion (adaptive mu): promoted\nretry\n"
            )
        );
    }

    #[test]
    fn retry_diagnostics_explain_errors_and_exhausted_budgets() {
        let mut error = logged_outcome("original\n");
        record_retry_error(&mut error, "MC64 scaling", &SolverError::Backend("failed".into()));
        assert!(error.raw_log.as_deref().is_some_and(|log| {
            log.contains("(MC64 scaling) failed: backend error: failed, original retained")
        }));

        let mut skipped = logged_outcome("original\n");
        record_retry_skip(&mut skipped, "adaptive mu");
        assert!(
            skipped
                .raw_log
                .as_deref()
                .is_some_and(|log| log.contains("(adaptive mu) skipped: time budget exhausted"))
        );
    }

    #[test]
    fn raw_route_and_algorithm_options_take_precedence_and_validate_types() {
        let options = PounceOptions::default()
            .algorithm(PounceAlgorithm::ActiveSetSqp)
            .solver_selection(PounceSolverSelection::Nlp)
            .set("algorithm", "interior-point")
            .set("solver_selection", "qp-active-set");
        assert_eq!(selected_algorithm(&options).unwrap(), PounceAlgorithm::InteriorPoint);
        assert_eq!(selected_solver(&options).unwrap(), PounceSolverSelection::QpActiveSet);

        let mixed_case = PounceOptions::default()
            .algorithm(PounceAlgorithm::ActiveSetSqp)
            .solver_selection(PounceSolverSelection::QpIpm)
            .set("ALGORITHM", "ACTIVE-SET-SQP")
            .set("SOLVER_SELECTION", "QP-ACTIVE-SET")
            .set("AlGoRiThM", "InTeRiOr-PoInT")
            .set("SoLvEr_SeLeCtIoN", "nLp");
        assert_eq!(selected_algorithm(&mixed_case).unwrap(), PounceAlgorithm::InteriorPoint);
        assert_eq!(selected_solver(&mixed_case).unwrap(), PounceSolverSelection::Nlp);

        for options in [
            PounceOptions::default().set("algorithm", "invalid"),
            PounceOptions::default().set("algorithm", true),
            PounceOptions::default().set("solver_selection", "invalid"),
            PounceOptions::default().set("solver_selection", true),
            PounceOptions::default().set("ALGORITHM", "INVALID"),
            PounceOptions::default().set("AlGoRiThM", true),
            PounceOptions::default().set("SOLVER_SELECTION", "INVALID"),
            PounceOptions::default().set("SoLvEr_SeLeCtIoN", true),
        ] {
            assert!(matches!(
                selected_algorithm(&options).and_then(|_| selected_solver(&options)),
                Err(SolverError::Backend(_))
            ));
        }
    }

    #[test]
    fn retry_controls_use_the_last_well_typed_value() {
        let options = PounceOptions::default()
            .feral_infeasibility_scaling_retry(false)
            .set("feral_infeasibility_scaling_retry", "wrong-type")
            .set("feral_infeasibility_scaling_retry", true)
            .feral_scaling("none")
            .feral_scaling("matching")
            .set("feral_scaling", false)
            .set("feral_scaling", "mc64");
        assert_eq!(effective_bool(&options, "feral_infeasibility_scaling_retry"), Some(true));
        assert_eq!(effective_string(&options, "feral_scaling").as_deref(), Some("mc64"));
        assert_eq!(effective_bool(&options, "missing"), None);
        assert_eq!(effective_string(&options, "missing"), None);
    }

    #[test]
    fn initial_guesses_respect_finite_and_one_sided_bounds() {
        for (actual, expected) in [
            (initial_guess(-2.0, 4.0), 1.0),
            (initial_guess(3.0, f64::INFINITY), 3.0),
            (initial_guess(f64::NEG_INFINITY, -3.0), -3.0),
            (initial_guess(f64::NEG_INFINITY, f64::INFINITY), 0.0),
        ] {
            assert!((actual - expected).abs() <= f64::EPSILON);
        }
    }

    #[test]
    fn only_standalone_convex_options_bypass_the_pounce_registry() {
        for name in [
            "qp_presolve",
            "qp_tau",
            "qp_tau_max",
            "qp_reg",
            "qp_infeas_tol",
            "qp_hsde",
            "qp_equilibrate",
            "qp_crossover",
            "qp_gondzio_corr",
        ] {
            assert!(convex_only_option(name), "{name}");
            assert!(convex_only_option(&name.to_ascii_uppercase()), "{name}");
            assert!(convex_only_option(&name.replacen("qp", "Qp", 1)), "{name}");
        }
        for name in ["solver_selection", "feral_infeasibility_scaling_retry", "sqp_qp_max_iter"] {
            assert!(!convex_only_option(name), "{name}");
            assert!(!convex_only_option(&name.to_ascii_uppercase()), "{name}");
        }
    }

    #[test]
    fn apply_options_skips_convex_only_integer_options_on_the_nlp_path() {
        let mut app = pounce_rs::IpoptApplication::new();
        app.initialize().unwrap();
        let opts = PounceOptions::default().qp_gondzio_corr(3).sqp_qp_max_iter(12);
        apply_options(app.options_mut(), &opts, false).unwrap();
    }

    #[test]
    fn controls_reach_the_registry_and_raw_overrides_win() {
        let mut app = pounce_rs::IpoptApplication::new();
        app.initialize().unwrap();
        let opts = PounceOptions::default()
            .ipm_sqp_handover(true)
            .ipm_sqp_handover_tol(1e-3)
            .ipm_sqp_handover_stall_iter(5)
            .ipm_sqp_handover_max_attempts(2)
            .sqp_dense_hessian_max_n(500)
            .infeasibility_saddle_escape_retry(false);
        apply_options(app.options_mut(), &opts, false).unwrap();

        let registry = app.options();
        assert!(registry.get_bool_value("ipm_sqp_handover", "").unwrap().0);
        assert!(!registry.get_bool_value("infeasibility_saddle_escape_retry", "").unwrap().0);
        assert_eq!(
            registry.get_numeric_value("ipm_sqp_handover_tol", "").unwrap().0.to_bits(),
            1e-3_f64.to_bits(),
        );
        for (name, expected) in [
            ("ipm_sqp_handover_stall_iter", 5),
            ("ipm_sqp_handover_max_attempts", 2),
            ("sqp_dense_hessian_max_n", 500),
        ] {
            assert_eq!(registry.get_integer_value(name, "").unwrap().0, expected);
        }

        let opts = opts
            .set("ipm_sqp_handover", false)
            .set("ipm_sqp_handover_tol", 1e-2)
            .set("ipm_sqp_handover_stall_iter", 0)
            .set("ipm_sqp_handover_max_attempts", 1)
            .set("sqp_dense_hessian_max_n", 0)
            .set("infeasibility_saddle_escape_retry", true);
        apply_options(app.options_mut(), &opts, false).unwrap();

        let registry = app.options();
        assert!(!registry.get_bool_value("ipm_sqp_handover", "").unwrap().0);
        assert!(registry.get_bool_value("infeasibility_saddle_escape_retry", "").unwrap().0);
        assert_eq!(
            registry.get_numeric_value("ipm_sqp_handover_tol", "").unwrap().0.to_bits(),
            1e-2_f64.to_bits(),
        );
        for (name, expected) in [
            ("ipm_sqp_handover_stall_iter", 0),
            ("ipm_sqp_handover_max_attempts", 1),
            ("sqp_dense_hessian_max_n", 0),
        ] {
            assert_eq!(registry.get_integer_value(name, "").unwrap().0, expected);
        }
    }

    #[test]
    fn controls_reject_invalid_values() {
        for (name, opts) in [
            ("ipm_sqp_handover", PounceOptions::default().set("ipm_sqp_handover", "invalid")),
            ("ipm_sqp_handover_tol", PounceOptions::default().ipm_sqp_handover_tol(-1.0)),
            (
                "ipm_sqp_handover_stall_iter",
                PounceOptions::default().ipm_sqp_handover_stall_iter(-1),
            ),
            (
                "ipm_sqp_handover_max_attempts",
                PounceOptions::default().ipm_sqp_handover_max_attempts(-1),
            ),
            ("sqp_dense_hessian_max_n", PounceOptions::default().sqp_dense_hessian_max_n(-1)),
            (
                "infeasibility_saddle_escape_retry",
                PounceOptions::default().set("infeasibility_saddle_escape_retry", "invalid"),
            ),
        ] {
            let error = crate::convex::validate_options(&opts).unwrap_err().to_string();
            assert!(error.contains(name), "{error}");
        }
    }

    #[test]
    fn assemble_preserves_explicit_dual_status_for_partial_and_limit_points() {
        let model = Model::untyped("result assembly");
        model.__var("value").build();
        for (termination, raw_status) in [
            (TerminationStatus::Feasible, "OptimalInaccurate"),
            (TerminationStatus::IterationLimit, "MaximumIterationsExceeded"),
            (TerminationStatus::TimeLimit, "MaximumWallTimeExceeded"),
        ] {
            let result = assemble(
                1.0,
                Outcome {
                    has_point: true,
                    termination,
                    dual_status: DualStatus::Unknown,
                    raw_status: raw_status.into(),
                    x: vec![1.0],
                    lambda: vec![2.0],
                    soc_dual: oximo_solver::SocDuals::new(),
                    reduced: None,
                    objective: Some(1.0),
                    iterations: 1,
                    warm: None,
                    raw_log: None,
                },
                Duration::ZERO,
                &model,
                oximo_solver::ParameterSnapshot::default(),
            );
            assert_eq!(result.dual_status, DualStatus::Unknown, "{raw_status}");
        }

        let result = assemble(
            1.0,
            Outcome {
                has_point: true,
                termination: TerminationStatus::LocallyOptimal,
                dual_status: DualStatus::FeasiblePoint,
                raw_status: "SolveSucceeded".into(),
                x: vec![1.0],
                lambda: vec![2.0],
                soc_dual: oximo_solver::SocDuals::new(),
                reduced: None,
                objective: Some(1.0),
                iterations: 1,
                warm: None,
                raw_log: None,
            },
            Duration::ZERO,
            &model,
            oximo_solver::ParameterSnapshot::default(),
        );
        assert_eq!(result.dual_status, DualStatus::FeasiblePoint);
    }

    fn logged_outcome(log: &str) -> Outcome {
        Outcome {
            has_point: false,
            termination: TerminationStatus::Infeasible,
            dual_status: DualStatus::Unknown,
            raw_status: "InfeasibleProblemDetected".into(),
            x: Vec::new(),
            lambda: Vec::new(),
            soc_dual: oximo_solver::SocDuals::new(),
            reduced: None,
            objective: None,
            iterations: 0,
            warm: None,
            raw_log: Some(log.to_owned()),
        }
    }
}
