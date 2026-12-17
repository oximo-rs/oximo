#![doc = include_str!("../README.md")]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod options;
mod persistent;
mod translate;

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
pub use translate::benchmark_support;

#[cfg(feature = "sdp")]
#[cfg_attr(docsrs, doc(cfg(feature = "sdp")))]
pub use options::ClarabelChordalMerge;
pub use options::{ClarabelDirectSolve, ClarabelOptions};
pub use persistent::ClarabelPersistent;
pub use translate::solve;

use oximo_core::ModelCore;
use oximo_solver::{PersistentSolver, Solver, SolverError, SolverProfile, SolverResult};
use std::borrow::Cow;

oximo_solver::profile! {
    /// Clarabel solver handle.
    ///
    /// Clarabel is a pure-Rust interior-point solver for convex conic programs:
    /// linear programs, convex quadratic objectives, and second-order cone
    /// constraints. PSD constraints require the optional SDP feature and BLAS/LAPACK.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct Clarabel;

    name = "Clarabel";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [ObjectiveSet] => native;
    ScalarQuadratic in [LessThan, GreaterThan] => native_if(ConeRepresentable);
    VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    #[cfg(feature = "sdp")]
    SymmetricAffine in [PositiveSemidefiniteCone] => native;
    operators = all;
}

impl Solver for Clarabel {
    type Options = ClarabelOptions;

    fn profile(&self, _opts: &Self::Options) -> Cow<'_, SolverProfile> {
        Cow::Borrowed(Self::static_profile())
    }

    fn name(&self) -> &str {
        Self::NAME
    }

    fn solve_core(
        &mut self,
        model: &ModelCore,
        opts: &ClarabelOptions,
    ) -> Result<SolverResult, SolverError> {
        translate::solve(model, opts)
    }
}

/// A model typed for [`Clarabel`] may be solved by its persistent handle.
impl oximo_core::target::SolverHandle for ClarabelPersistent {
    type Base = Clarabel;
}

impl PersistentSolver for Clarabel {
    type Handle = ClarabelPersistent;

    fn persistent(&self) -> ClarabelPersistent {
        ClarabelPersistent::new()
    }
}

impl<S: oximo_solver::translation::ScalarBoundSet>
    oximo_solver::TypedConstraintTranslator<oximo_core::ScalarFunctionData<oximo_core::Affine>, S>
    for Clarabel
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
