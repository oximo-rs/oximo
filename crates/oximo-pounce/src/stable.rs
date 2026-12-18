//! Stable-Rust path
//!
//! One resident [`HybridOracle`], two solve surfaces.
//! A model whose objective and constraints are all linear/quadratic solves on
//! POUNCE's low-level `TNLP` surface with exact derivatives.
//! A model with a nonlinear function solves through POUNCE's `builder`
//! surface instead, where POUNCE's finite differences cover what the oracle
//! cannot fill exactly, and the Hessian is limited-memory L-BFGS.

use oximo_core::ModelCore;
use std::cell::RefCell;
use std::rc::Rc;

use oximo_solver::{DualStatus, SolverError};
use pounce_rs::IpoptApplication;
use pounce_rs::builder::{Nlp, NlpError, Problem};

use crate::hybrid::HybridOracle;
use crate::options::{PounceOptionValue, PounceOptions};
use crate::tnlp::{self, DerivativeOracle};
use crate::translate::{
    Outcome, Prepared, WarmStart, apply_options, map_status, mu_strategy_str, print_level,
};

/// The resident derivative oracle, shared between the handle and the solve.
pub(crate) type Oracle = Rc<RefCell<HybridOracle>>;
pub(crate) type Resident = tnlp::Resident<HybridOracle>;

/// Options already accepted by the validator used for the builder surface.
#[derive(Debug)]
pub(crate) struct BuilderOptions(PounceOptions);

impl BuilderOptions {
    pub(crate) fn new(opts: &PounceOptions) -> Result<Self, SolverError> {
        let mut validator = IpoptApplication::new();
        validator.initialize().map_err(|e| SolverError::Backend(format!("pounce init: {e:?}")))?;
        apply_options(validator.options_mut(), opts, false)?;
        Ok(Self(opts.clone()))
    }

    pub(crate) fn matches(&self, opts: &PounceOptions) -> bool {
        self.0 == *opts
    }

    #[cfg(test)]
    pub(crate) fn options_storage(&self) -> *const (String, PounceOptionValue) {
        self.0.extra.as_ptr()
    }

    pub(crate) fn run(
        &self,
        model: &ModelCore,
        oracle: &Oracle,
        prep: &Prepared,
        warm: Option<&WarmStart>,
    ) -> Result<Outcome, SolverError> {
        run_builder(model, oracle, prep, &self.0, warm)
    }
}

const GENERATED_FBBT_TAPE_REJECTED: &str = "oximo-pounce: generated FBBT tape rejected";

// `Result` for signature parity with the exact path, which can fail to build.
#[expect(clippy::unnecessary_wraps)]
pub(crate) fn build(model: &ModelCore) -> Result<Oracle, SolverError> {
    Ok(Rc::new(RefCell::new(HybridOracle::new(model))))
}

pub(crate) fn build_prepared(
    model: &ModelCore,
    prepared: &oximo_solver::prepare::LoweringContext<'_>,
) -> Oracle {
    Rc::new(RefCell::new(HybridOracle::new_prepared(model, prepared)))
}

/// Reuse the resident oracle when the model's expression graph is unchanged,
/// re-extracting the slots at the current parameter values.
pub(crate) fn try_reuse(
    oracle: &Oracle,
    arena: &oximo_expr::ExprArena,
    change: &oximo_solver::resident::PreparationChange,
) -> bool {
    let mut o = oracle.borrow_mut();
    match change {
        oximo_solver::resident::PreparationChange::Full => return false,
        oximo_solver::resident::PreparationChange::Selected(targets) => {
            return o.refresh_selected(arena, targets);
        }
        oximo_solver::resident::PreparationChange::Unchanged => o.refresh_snapshot(arena),
    }
    true
}

pub(crate) fn supports_resident(oracle: &Oracle) -> bool {
    oracle.borrow().all_closed_form()
}

/// Solve on the exact `TNLP` path when the whole model is closed-form,
/// otherwise through POUNCE's builder.
pub(crate) fn run(
    model: &ModelCore,
    oracle: &Oracle,
    prep: &Prepared,
    opts: &PounceOptions,
    warm: Option<&WarmStart>,
) -> Result<Outcome, SolverError> {
    if oracle.borrow().all_closed_form() {
        tnlp::run(model, oracle, prep, opts, warm)
    } else {
        BuilderOptions::new(opts)?.run(model, oracle, prep, warm)
    }
}

/// The oracle behind POUNCE's builder [`Problem`]: values from the slots, and
/// exact derivatives for whatever is closed-form (`false` hands the rest to
/// POUNCE's finite differences).
struct OximoProblem {
    oracle: Oracle,
    sign: f64,
    m: usize,
    fbbt_constraints: Vec<Option<pounce_rs::FbbtTape>>,
}

impl Problem for OximoProblem {
    fn objective(&self, x: &[f64]) -> f64 {
        self.sign * self.oracle.borrow_mut().eval_objective(x)
    }

    fn n_constraints(&self) -> usize {
        self.m
    }

    fn constraints(&self, x: &[f64], out: &mut [f64]) {
        self.oracle.borrow_mut().eval_constraints(x, out);
    }

    fn gradient(&self, x: &[f64], grad: &mut [f64]) -> bool {
        let filled = self.oracle.borrow().try_exact_objective_gradient(x, grad);
        if filled {
            for g in grad.iter_mut() {
                *g *= self.sign;
            }
        }
        filled
    }

    fn jacobian(&self, x: &[f64], jac: &mut [f64]) -> bool {
        self.oracle.borrow().try_exact_dense_jacobian(x, jac)
    }

    fn constraint_expression(&self, index: usize) -> Option<pounce_rs::FbbtTape> {
        self.fbbt_constraints.get(index).and_then(Clone::clone)
    }
}

fn run_builder(
    model: &ModelCore,
    oracle: &Oracle,
    prep: &Prepared,
    opts: &PounceOptions,
    warm: Option<&WarmStart>,
) -> Result<Outcome, SolverError> {
    let m = oracle.borrow().num_constraints();
    let fbbt_constraints = if opts.effective_bool("presolve").unwrap_or(false)
        && opts.effective_bool("presolve_fbbt").unwrap_or(false)
    {
        crate::fbbt::constraint_tapes(model)
    } else {
        Vec::new()
    };
    let problem = OximoProblem { oracle: Rc::clone(oracle), sign: prep.sign, m, fbbt_constraints };

    // The builder path can only warm-start the primal point.
    let x0 = warm.map_or_else(|| prep.x0.clone(), |w| w.x.clone());
    let mut nlp = Nlp::new(problem)
        .var_bounds(&prep.x_l, &prep.x_u)
        .constraint_bounds(&prep.g_l, &prep.g_u)
        .x0(&x0)
        .option_int("print_level", print_level(opts));

    if opts.universal.verbose == Some(true) {
        nlp = nlp.capture_iterations();
    }

    if let Some(tol) = opts.tol {
        nlp = nlp.option_num("tol", tol);
    }
    if let Some(n) = opts.max_iter {
        nlp = nlp.option_int("max_iter", i32::try_from(n).unwrap_or(i32::MAX));
    }
    if let Some(limit) = opts.universal.time_limit {
        nlp = nlp.option_num("max_wall_time", limit.as_secs_f64());
    }
    if let Some(s) = opts.mu_strategy {
        nlp = nlp.option_str("mu_strategy", mu_strategy_str(s));
    }
    if let Some(algorithm) = opts.algorithm {
        nlp = nlp.option_str("algorithm", algorithm.as_str());
    }
    for &(name, v) in opts.num_opts() {
        if !crate::translate::convex_only_option(name) {
            nlp = nlp.option_num(name, v);
        }
    }
    for &(name, v) in opts.int_opts() {
        if !crate::translate::convex_only_option(name) {
            nlp = nlp.option_int(name, v);
        }
    }
    for (name, v) in opts.str_opts() {
        nlp = nlp.option_str(name, v);
    }
    for &(name, v) in opts.bool_opts() {
        if !crate::translate::convex_only_option(name) {
            nlp = nlp.option_str(name, if v { "yes" } else { "no" });
        }
    }
    for (name, value) in &opts.extra {
        if crate::translate::convex_only_option(name) {
            continue;
        }
        nlp = match value {
            PounceOptionValue::Num(v) => nlp.option_num(name, *v),
            PounceOptionValue::Int(v) => nlp.option_int(name, *v),
            PounceOptionValue::Str(v) => nlp.option_str(name, v),
            PounceOptionValue::Bool(v) => nlp.option_str(name, if *v { "yes" } else { "no" }),
        };
    }

    let sol = nlp.try_solve().map_err(map_builder_error)?;

    let termination = map_status(sol.status);
    let raw_log = (opts.universal.verbose == Some(true))
        .then(|| crate::tnlp::format_raw_log(&sol.stats, sol.status));
    let iterations = u64::try_from(sol.stats.iteration_count.max(0)).unwrap_or(0);
    let reduced = sol.z_l.iter().zip(&sol.z_u).map(|(&zl, &zu)| zl - zu).collect();
    let warm = sol.success.then(|| WarmStart {
        x: sol.x.clone(),
        z_l: sol.z_l.clone(),
        z_u: sol.z_u.clone(),
        lambda: sol.multipliers.clone(),
        mu: Some(sol.stats.final_mu),
        sqp_working: None,
    });
    Ok(Outcome {
        has_point: crate::translate::nlp_has_point(sol.status, &sol.stats, opts),
        termination,
        dual_status: if matches!(sol.status, pounce_rs::ApplicationReturnStatus::SolveSucceeded) {
            DualStatus::FeasiblePoint
        } else {
            DualStatus::Unknown
        },
        raw_status: format!("{:?}", sol.status),
        x: sol.x,
        lambda: sol.multipliers,
        soc_dual: oximo_solver::SocDuals::new(),
        reduced: Some(reduced),
        objective: Some(sol.objective),
        iterations,
        warm,
        raw_log,
    })
}

fn map_builder_error(error: NlpError) -> SolverError {
    let message = match error {
        invalid @ NlpError::InvalidFbbtTape { .. } => {
            format!("{GENERATED_FBBT_TAPE_REJECTED}: {invalid}")
        }
        other => format!("pounce builder: {other}"),
    };
    SolverError::Backend(message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_errors_distinguish_invalid_fbbt_from_other_setup_errors() {
        let invalid = map_builder_error(NlpError::InvalidFbbtTape {
            constraint: 2,
            reason: "last slot is not reachable".into(),
        });
        assert!(matches!(
            invalid,
            SolverError::Backend(message)
                if message.contains("oximo-pounce: generated FBBT tape rejected")
                    && message.contains("constraint 2")
        ));

        let other = map_builder_error(NlpError::UnknownVariableCount);
        assert!(matches!(
            other,
            SolverError::Backend(message) if message.starts_with("pounce builder:")
        ));
    }
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;
    use oximo_core::prelude::*;
    use oximo_solver::resident::PreparationChange;

    #[test]
    fn unchanged_reuse_refreshes_shared_oracle_parameters_without_reclassification() {
        let m = Model::untyped("oracle snapshot");

        param!(m, unused = 1.0);
        variable!(m, x);
        objective!(m, Min, x * x);

        let oracle = build(&m).unwrap();
        let before = oracle.borrow().parameter_snapshot().clone();
        unused.set_param_value(2.0).unwrap();
        param!(m, added = 3.0);
        let arena = m.arena();
        assert!(try_reuse(&oracle, &arena, &PreparationChange::Unchanged));

        let current = arena.parameter_snapshot();
        assert_eq!(oracle.borrow().parameter_snapshot(), &current);
        assert_eq!(
            oracle.borrow().parameter_snapshot().values().as_ptr(),
            current.values().as_ptr()
        );
        assert_eq!(before.value(unused.param_id().unwrap()), Some(1.0));
        assert_eq!(before.value(added.param_id().unwrap()), None);
    }
}
