#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

//! Reference: [N. Sahinidis, *BARON User Manual and Installation Guide*, version
//! 2026.9.10, The Optimization Firm, LLC, September 10, 2026][baron-manual].
//!
//! [baron-manual]: https://minlp-downloads.nyc3.cdn.digitaloceanspaces.com/docs/baron%20manual.pdf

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
        Unary(Cbrt), Unary(Expm1), Unary(Log2), Unary(Log1p), Unary(Sin), Unary(Cos),
        Unary(Tan), Unary(Asin), Unary(Acos), Unary(Atan), Unary(Sinh), Unary(Cosh),
        Unary(Tanh), Unary(Asinh), Unary(Acosh), Unary(Atanh), Unary(Floor), Unary(Ceil),
        Unary(Trunc), Unary(Round), Unary(Fract), Unary(Entropy), Unary(NormCdf), Atan2, Min,
        Max, Binary(Rem), Binary(SignPow), Binary(CEntropy),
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
