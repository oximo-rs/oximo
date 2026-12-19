#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod options;
mod solver_options;
mod translate;

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
pub use translate::benchmark_support;

pub use options::{GamsOptions, GamsSolver};

// The per-solver `Gams<Name>Options` structs and `GamsSolverConfig` are generated
// from `option-snapshots/` (see `build.rs`).
pub use solver_options::*;
pub use translate::solve;

use oximo_core::ModelCore;
use oximo_solver::{RouteKind, Solver, SolverError, SolverProfile, SolverResult};
use std::borrow::Cow;

use crate::translate::GamsModelType;

oximo_solver::profile! {
    /// GAMS solver backend.
    ///
    /// Writes the model to a temporary `.gms` file, invokes the GAMS executable,
    /// and returns the parsed [`SolverResult`].
    ///
    /// The table lists what the translation can emit. Quadratic rows and
    /// objectives route through the `QCP`/`MIQCP` solve types, and explicit
    /// second-order cones are written as quadratic `sqr(..)` rows. The selected
    /// sub-solver narrows support at solve time: [`Solver::profile`] rejects
    /// GAMS model types (`LP`, `MIP`, `QCP`, `MIQCP`, `NLP`, `DNLP`, `MINLP`) that
    /// the sub-solver does not accept, and native indicators need a selected
    /// COPT, CPLEX, Gurobi, SCIP or Xpress sub-solver.
    #[derive(Debug, Default, Clone)]
    pub struct Gams {
        /// Optional override for the GAMS executable path. When `None`, `"gams"` is
        /// looked up from the system `PATH`. Overridden per-call by
        /// [`GamsOptions::gams_path`].
        pub exec: Option<String>,
    }

    name = "GAMS";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarNonlinear in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    SingleVariable in [Integer, Binary, SemiContinuous, SemiInteger] => native;
    Indicator in [IndicatorSet] => native_if_else(SelectedConfiguration, IndicatorBigM);
    VariableVector in [Sos1, Sos2] => native;
    operators = all except [
        Unary(Cbrt), Unary(Expm1), Unary(Log1p), Unary(Asinh), Unary(Acosh), Unary(Atanh),
        Unary(Floor), Unary(Ceil), Unary(Trunc), Unary(Round), Unary(Fract), Unary(Entropy),
        Unary(NormCdf), Binary(Rem), Binary(SignPow), Binary(CEntropy),
    ];
}

impl Gams {
    /// Create a backend that uses `gams` from `PATH`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a backend pointing at an explicit GAMS executable path.
    pub fn with_exec(path: impl Into<String>) -> Self {
        Self { exec: Some(path.into()) }
    }
}

impl Solver for Gams {
    type Options = GamsOptions;

    /// The static profile narrowed by the selected sub-solver: native or
    /// Big-M indicators, the accepted GAMS model types, and external
    /// uncertainty for sub-solvers without a local capability table. Built once
    /// per sub-solver with a capability table, and per call for other names.
    fn profile(&self, opts: &Self::Options) -> Cow<'_, SolverProfile> {
        // Keyed by the sub-solver name, `""` when none is selected, one cache
        // per indicator route.
        static CACHE: [oximo_solver::ProfileCache<String>; 2] =
            [oximo_solver::ProfileCache::new(), oximo_solver::ProfileCache::new()];
        let indicators = translate::indicator_supported(opts);
        let build = || {
            use oximo_core::target::{Reformulation, reformulations::IndicatorBigM};
            let indicator_route =
                if indicators { RouteKind::Native } else { RouteKind::After(IndicatorBigM::INFO) };
            let mut profile = Self::static_profile()
                .clone()
                .with_pair::<oximo_core::IndicatorFunctionData, oximo_core::IndicatorSet>(
                    indicator_route,
                );
            if let Some(config) = &opts.solver {
                // Explicit cones are written as quadratic rows, which need a
                // QCP or MIQCP solve type.
                if !config.supports_model_type(GamsModelType::Qcp)
                    && !config.supports_model_type(GamsModelType::Miqcp)
                {
                    use oximo_core::{RotatedSecondOrderCone, SecondOrderCone, VectorAffineData};
                    profile = profile
                        .without_pair::<VectorAffineData, SecondOrderCone>()
                        .without_pair::<VectorAffineData, RotatedSecondOrderCone>();
                }
                for model_type in GamsModelType::ALL {
                    if !config.supports_model_type(model_type) {
                        let rule = model_type.rule();
                        profile = profile.reject_combination(rule.rejects, rule.reason);
                    }
                }
                profile = profile.named(format!("GAMS ({})", config.gams_name()));
            }
            if opts.solver.as_ref().is_none_or(|config| {
                crate::solver_options::supported_solve_types(config.gams_name()).is_none()
            }) {
                profile = profile.with_external_uncertainty(
                    "the externally selected GAMS solver has no locally confirmed capability table",
                );
            }
            profile
        };
        // Cache only solvers with a local capability table, a finite set; a
        // free-form custom name, `""` included, builds its profile per call.
        let name = opts.solver.as_ref().map(GamsSolverConfig::gams_name);
        if name.is_some_and(|name| crate::solver_options::supported_solve_types(name).is_none()) {
            return Cow::Owned(build());
        }
        Cow::Borrowed(CACHE[usize::from(indicators)].get(name.unwrap_or(""), build))
    }

    fn name(&self) -> &str {
        Self::NAME
    }

    fn solve_core(
        &mut self,
        model: &ModelCore,
        opts: &GamsOptions,
    ) -> Result<SolverResult, SolverError> {
        translate::solve(model, opts, self.exec.as_deref())
    }
}
