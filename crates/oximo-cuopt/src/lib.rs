#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod options;

pub use options::CuoptOptions;

use oximo_core::ModelCore;
use oximo_solver::{Solver, SolverError, SolverProfile, SolverResult};
use std::borrow::Cow;

oximo_solver::profile! {
    /// NVIDIA cuOpt solver backend.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct Cuopt;

    name = "cuOpt";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    SingleVariable in [Integer, Binary] => native;
    operators = all;
}

impl Solver for Cuopt {
    type Options = CuoptOptions;

    fn profile(&self, _opts: &Self::Options) -> Cow<'_, SolverProfile> {
        Cow::Borrowed(Self::static_profile())
    }

    fn name(&self) -> &str {
        Self::NAME
    }

    fn solve_core(
        &mut self,
        model: &ModelCore,
        opts: &CuoptOptions,
    ) -> Result<SolverResult, SolverError> {
        self.validate_model(model, opts).into_result()?;
        // TODO: translate the model to a `cuopt_rs::ProblemData`, then solve it.
        Err(SolverError::Backend("the cuOpt backend cannot solve a model yet".into()))
    }
}
