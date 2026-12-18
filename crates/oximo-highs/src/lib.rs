#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod options;
mod persistent;
mod translate;

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
pub use translate::benchmark_support;

pub use options::{HighsMethod, HighsOptions, HighsPresolve};
pub use persistent::HighsPersistent;
pub use translate::solve;

use oximo_core::ModelCore;
use oximo_solver::{PersistentSolver, Solver, SolverError, SolverProfile, SolverResult};
use std::borrow::Cow;

oximo_solver::profile! {
    /// HiGHS solver handle.
    ///
    /// [`Solver::solve`] builds a fresh HiGHS instance for each call, so models can be
    /// re-used or shared freely. For repeated solves of one model (parameter sweeps,
    /// sensitivity studies, rolling horizons), build a resident handle with
    /// [`Highs::persistent`](PersistentSolver::persistent).
    #[derive(Debug, Default, Clone, Copy)]
    pub struct Highs;

    name = "HiGHS";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [ObjectiveSet] => native;
    SingleVariable in [Integer, Binary, SemiContinuous, SemiInteger] => native;
    Indicator in [IndicatorSet] => after(IndicatorBigM);
    VariableVector in [Sos1, Sos2] => after(SosBinary);
    operators = all;
    reject(
        |f| f.signature.objective_class() == oximo_solver::ExprClass::Quadratic
            && f.signature.has_discrete_variables(),
        "HiGHS does not solve quadratic objectives with discrete variables"
    );
}

impl Solver for Highs {
    type Options = HighsOptions;

    fn profile(&self, _opts: &Self::Options) -> Cow<'_, SolverProfile> {
        Cow::Borrowed(Self::static_profile())
    }

    fn name(&self) -> &str {
        Self::NAME
    }

    fn solve_core(
        &mut self,
        model: &ModelCore,
        opts: &HighsOptions,
    ) -> Result<SolverResult, SolverError> {
        translate::solve(model, opts)
    }
}

/// A model typed for [`Highs`] may be solved by its persistent handle.
impl oximo_core::target::SolverHandle for HighsPersistent {
    type Base = Highs;
}

impl PersistentSolver for Highs {
    type Handle = HighsPersistent;

    fn persistent(&self) -> HighsPersistent {
        HighsPersistent::new()
    }
}

impl<S: oximo_solver::translation::ScalarBoundSet>
    oximo_solver::TypedConstraintTranslator<oximo_core::ScalarFunctionData<oximo_core::Affine>, S>
    for Highs
where
    oximo_core::ScalarFunctionData<oximo_core::Affine>: oximo_core::FunctionInSet<S>,
{
    type Output = oximo_solver::translation::AffineRow;

    fn translate(
        &self,
        constraint: oximo_solver::PreparedConstraint<
            '_,
            oximo_core::ScalarFunctionData<oximo_core::Affine>,
            S,
        >,
    ) -> Result<Self::Output, oximo_solver::SolverError> {
        oximo_solver::TypedConstraintTranslator::translate(
            &oximo_solver::AffineRowTranslator,
            constraint,
        )
    }
}
