#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod convex;
mod fbbt;
mod minima;
mod options;
mod persistent;
mod tnlp;
mod translate;

#[cfg(feature = "enzyme")]
mod exact;
#[cfg(not(feature = "enzyme"))]
mod hybrid;
#[cfg(not(feature = "enzyme"))]
mod stable;

#[cfg(all(feature = "benchmark-support", not(feature = "enzyme")))]
#[doc(hidden)]
pub use hybrid::benchmark_support;

pub use minima::{PounceMinimaMethod, PounceMinimaOptions};
pub use options::{
    MuStrategy, PounceAlgorithm, PounceOptionValue, PounceOptions, PounceSolverSelection,
};
pub use persistent::PouncePersistent;

oximo_solver::profile! {
    /// The POUNCE backend:
    /// specialized convex LP/QP/SOCP engines with a general IPOPT-lineage
    /// QCP/NLP fallback.
    ///
    /// On stable Rust an all-linear/quadratic model gets exact analytic
    /// derivatives (including the Hessian).
    /// A model with nonlinear functions is handed to POUNCE's builder, which
    /// finite-differences them with an L-BFGS Hessian. With the `enzyme`
    /// feature everything is exact via `oximo-autodiff`.
    ///
    /// The route narrows support at solve time.
    /// `lp-ipm` accepts only affine models, `qp-ipm` and `qp-active-set`
    /// affine rows with a convex quadratic objective, `socp` adds
    /// second-order cones, and the `nlp` route, the multiple-minima search,
    /// and `active-set-sqp` under `auto` reject explicit second-order cones.
    ///
    /// The gradient-based engines reject the step functions.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Pounce;

    name = "pounce";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarNonlinear in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native_if(SelectedConfiguration);
    operators = all except [
        Unary(Floor), Unary(Ceil), Unary(Trunc), Unary(Round), Unary(Fract), Binary(Rem),
    ];
}

impl oximo_solver::Solver for Pounce {
    type Options = PounceOptions;

    /// The static profile narrowed by the selected route.
    ///
    /// Explicit cones are removed for routes that reject them, so profile
    /// queries such as `declares` answer for the configured route. An
    /// invalid `solver_selection` or `algorithm` option rejects every model.
    fn profile(&self, opts: &Self::Options) -> std::borrow::Cow<'_, oximo_solver::SolverProfile> {
        static CACHE: oximo_solver::ProfileCache<(PounceSolverSelection, PounceAlgorithm, bool)> =
            oximo_solver::ProfileCache::new();
        let selection = crate::translate::selected_solver(opts).map_err(|e| e.to_string());
        let algorithm = crate::translate::selected_algorithm(opts).map_err(|e| e.to_string());
        let minima = opts.minima.is_some();
        match (selection, algorithm) {
            (Ok(selection), Ok(algorithm)) => {
                std::borrow::Cow::Borrowed(CACHE.get(&(selection, algorithm, minima), || {
                    route_profile(Ok(selection), Ok(algorithm), minima)
                }))
            }
            (selection, algorithm) => {
                std::borrow::Cow::Owned(route_profile(selection, algorithm, minima))
            }
        }
    }

    fn name(&self) -> &str {
        Self::NAME
    }

    fn validate_requirements(
        &self,
        model: &oximo_core::ModelCore,
        opts: &Self::Options,
        requirements: &oximo_solver::ModelRequirements,
    ) -> Vec<oximo_solver::RequirementDiagnostic> {
        convex::validate_route(model, opts, requirements)
            .err()
            .map(|error| {
                oximo_solver::RequirementDiagnostic::adapter("POUNCE route", error.to_string())
            })
            .into_iter()
            .collect()
    }

    fn solve_core(
        &mut self,
        model: &oximo_core::ModelCore,
        opts: &Self::Options,
    ) -> Result<oximo_solver::SolverResult, oximo_solver::SolverError> {
        translate::solve(model, opts)
    }
}

/// The profile of one route configuration.
fn route_profile(
    selection: Result<PounceSolverSelection, String>,
    algorithm: Result<PounceAlgorithm, String>,
    minima: bool,
) -> oximo_solver::SolverProfile {
    use crate::options::Structure;
    use oximo_core::{RotatedSecondOrderCone, SecondOrderCone, VectorAffineData};
    use oximo_solver::RouteKind;

    let (selection, algorithm) = match (selection, algorithm) {
        (Ok(selection), Ok(algorithm)) => (selection, algorithm),
        (selection, algorithm) => {
            let reason: Vec<String> =
                [algorithm.err(), selection.err()].into_iter().flatten().collect();
            let reason = reason.join("; ");
            return Pounce::static_profile()
                .clone()
                .named("pounce (invalid route)")
                .reject_combination(|_| true, reason);
        }
    };
    let mut profile =
        Pounce::static_profile().clone().named(format!("pounce ({})", selection.as_str()));
    let cones = match selection {
        PounceSolverSelection::LpIpm => {
            profile = profile.reject_combination(
                |f| Structure::of(f.signature) != Some(Structure::Lp),
                "the lp-ipm route accepts only affine models",
            );
            false
        }
        PounceSolverSelection::QpIpm | PounceSolverSelection::QpActiveSet => {
            profile = profile.reject_combination(
                |f| !matches!(Structure::of(f.signature), Some(Structure::Lp | Structure::Qp)),
                "the qp-ipm and qp-active-set routes accept only affine rows with an affine or quadratic objective",
            );
            false
        }
        PounceSolverSelection::Socp => {
            profile = profile.reject_combination(
                |f| {
                    !matches!(
                        Structure::of(f.signature),
                        Some(Structure::Lp | Structure::Qp | Structure::Socp)
                    )
                },
                "the socp route accepts only affine rows, second-order cones, and an affine or quadratic objective",
            );
            true
        }
        PounceSolverSelection::Nlp => false,
        PounceSolverSelection::Auto => algorithm != PounceAlgorithm::ActiveSetSqp,
    };
    if cones && !minima {
        profile
            .with_pair::<VectorAffineData, SecondOrderCone>(RouteKind::Native)
            .with_pair::<VectorAffineData, RotatedSecondOrderCone>(RouteKind::Native)
    } else {
        profile
            .without_pair::<VectorAffineData, SecondOrderCone>()
            .without_pair::<VectorAffineData, RotatedSecondOrderCone>()
    }
}

/// A model typed for [`Pounce`] may be solved by its persistent handle.
impl oximo_core::target::SolverHandle for PouncePersistent {
    type Base = Pounce;
}

impl oximo_solver::PersistentSolver for Pounce {
    type Handle = PouncePersistent;

    fn persistent(&self) -> Self::Handle {
        PouncePersistent::new()
    }
}
