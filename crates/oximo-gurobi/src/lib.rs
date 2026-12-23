#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod nonlinear;
mod options;
mod persistent;
mod translate;
mod upload;

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
pub use translate::benchmark_support;

pub use gurobi_rs::callback::{Callback, CallbackLocation, CallbackMask, CbResult, Where};
pub use gurobi_rs::{Opcode, Status};
pub use options::{GurobiMethod, GurobiOptimalityTarget, GurobiOptions, GurobiPresolve};
pub use persistent::GurobiPersistent;
pub use translate::solve;

use oximo_core::ModelCore;
use oximo_solver::{
    Iis, InfeasibilityDiagnosis, PersistentSolver, Solver, SolverError, SolverProfile, SolverResult,
};
use std::borrow::Cow;

oximo_solver::profile! {
    /// Gurobi solver handle.
    ///
    /// [`Solver::solve`] builds a fresh Gurobi model for each call. For repeated solves
    /// of one model (parameter sweeps, sensitivity studies, rolling horizons), build a
    /// resident handle with [`Gurobi::persistent`](PersistentSolver::persistent).
    #[derive(Debug, Default, Clone, Copy)]
    pub struct Gurobi;

    name = "Gurobi";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarNonlinear in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    SingleVariable in [Integer, Binary, SemiContinuous, SemiInteger] => native;
    Indicator in [IndicatorSet] => native;
    VariableVector in [Sos1, Sos2] => native;
    operators = all except [
        Unary(Cbrt), Unary(Expm1), Unary(Log1p), Unary(Asin), Unary(Acos), Unary(Atan),
        Unary(Sinh), Unary(Cosh), Unary(Asinh), Unary(Acosh), Unary(Atanh), Unary(Floor),
        Unary(Ceil), Unary(Trunc), Unary(Round), Unary(Fract), Unary(Entropy), Unary(NormCdf),
        Atan2, Binary(Rem), Binary(CEntropy),
    ];
}

impl Solver for Gurobi {
    type Options = GurobiOptions;

    fn profile(&self, _opts: &Self::Options) -> Cow<'_, SolverProfile> {
        Cow::Borrowed(Self::static_profile())
    }

    fn name(&self) -> &str {
        Self::NAME
    }

    fn solve_core(
        &mut self,
        model: &ModelCore,
        opts: &GurobiOptions,
    ) -> Result<SolverResult, SolverError> {
        translate::solve(model, opts)
    }
}

impl Gurobi {
    /// Solve while receiving events from Gurobi's callback API.
    ///
    /// # Errors
    /// Returns a [`SolverError`] for model construction, callback, or Gurobi
    /// optimization failures.
    pub fn solve_with_callback<F>(
        &mut self,
        model: &ModelCore,
        opts: &GurobiOptions,
        callback: &mut F,
    ) -> Result<SolverResult, SolverError>
    where
        F: Callback,
    {
        translate::solve_with_callback(model, opts, callback, None)
    }

    /// Solve while receiving only the selected Gurobi callback locations.
    ///
    /// # Errors
    /// Returns a [`SolverError`] for model construction, callback, or Gurobi
    /// optimization failures.
    pub fn solve_with_callback_filtered<F>(
        &mut self,
        model: &ModelCore,
        opts: &GurobiOptions,
        callback: &mut F,
        locations: impl Into<CallbackMask>,
    ) -> Result<SolverResult, SolverError>
    where
        F: Callback,
    {
        translate::solve_with_callback(model, opts, callback, Some(locations.into()))
    }
}

/// A model typed for [`Gurobi`] may be solved by its persistent handle.
impl oximo_core::target::SolverHandle for GurobiPersistent {
    type Base = Gurobi;
}

impl PersistentSolver for Gurobi {
    type Handle = GurobiPersistent;

    fn persistent(&self) -> GurobiPersistent {
        GurobiPersistent::new()
    }
}

impl InfeasibilityDiagnosis for Gurobi {
    fn compute_iis(&mut self, model: &ModelCore, opts: &GurobiOptions) -> Result<Iis, SolverError> {
        translate::compute_iis(model, opts)
    }
}

/// Translation and preflight share the profile's operator declaration.
pub(crate) fn supports_operator(operator: oximo_solver::ExpressionOperator) -> bool {
    Gurobi::static_profile().supports_operator(operator)
}
