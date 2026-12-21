#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

//! Reference: [N. Sahinidis, *BARON User Manual and Installation Guide*, version
//! 2026.12.9, The Optimization Firm, LLC, December 9, 2026][baron-manual].
//!
//! [baron-manual]: https://minlp.com/baron-user-manual

mod options;
mod translate;

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
pub use translate::benchmark_support;

pub use options::BaronOptions;
pub use translate::solve;

use oximo_core::ModelCore;
use oximo_solver::{Iis, InfeasibilityDiagnosis, Solver, SolverError, SolverProfile, SolverResult};
use std::borrow::Cow;

oximo_solver::profile! {
    /// BARON backend. Writes an oximo [`Model`] to a temporary `.bar` file, invokes
    /// the `baron` executable, and parses the result.
    #[derive(Debug, Default, Clone)]
    pub struct Baron {
        /// Optional override for the BARON executable path. When `None`, `"baron"`
        /// is looked up from `PATH`. Overridden per-call by
        /// [`BaronOptions::baron_path`].
        pub exec: Option<String>,
    }

    name = "BARON";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarNonlinear in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    SingleVariable in [Integer, Binary] => native;
    Indicator in [IndicatorSet] => after(IndicatorBigM);
    VariableVector in [Sos1, Sos2] => after(SosBinary);
    operators = all except [
        Unary(Cbrt), Unary(Expm1), Unary(Log2), Unary(Log1p), Unary(Tan), Unary(Asin),
        Unary(Acos), Unary(Sinh), Unary(Cosh), Unary(Asinh), Unary(Acosh), Unary(Atanh), Atan2,
    ];
}

impl Baron {
    /// Create a backend that uses `baron` from `PATH`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a backend pointing at an explicit BARON executable path.
    #[must_use]
    pub fn with_exec(path: impl Into<String>) -> Self {
        Self { exec: Some(path.into()) }
    }
}

impl Solver for Baron {
    type Options = BaronOptions;

    fn profile(&self, _opts: &Self::Options) -> Cow<'_, SolverProfile> {
        Cow::Borrowed(Self::static_profile())
    }

    fn name(&self) -> &str {
        Self::NAME
    }

    /// Renders the `.bar` input, whose translation is the local check.
    fn validate_requirements(
        &self,
        model: &ModelCore,
        opts: &Self::Options,
        _requirements: &oximo_solver::ModelRequirements,
    ) -> Vec<oximo_solver::RequirementDiagnostic> {
        translate::validate_model(model, opts)
            .err()
            .map(|error| {
                oximo_solver::RequirementDiagnostic::adapter("BARON translation", error.to_string())
            })
            .into_iter()
            .collect()
    }

    fn solve_core(
        &mut self,
        model: &ModelCore,
        opts: &BaronOptions,
    ) -> Result<SolverResult, SolverError> {
        translate::solve(model, opts, self.exec.as_deref())
    }
}

impl InfeasibilityDiagnosis for Baron {
    fn compute_iis(&mut self, model: &ModelCore, opts: &BaronOptions) -> Result<Iis, SolverError> {
        translate::compute_iis(model, opts, self.exec.as_deref())
    }
}
