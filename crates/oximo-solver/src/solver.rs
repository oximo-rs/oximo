use oximo_core::target::Covers;
use oximo_core::{Model, ModelCore, Target};

use crate::result::SolverResult;
use crate::status::SolverError;

/// Concrete solver backend.
///
/// Backends live in their own crates and the umbrella `oximo` crate
/// gates them behind cargo features. Implementors translate the
/// `Model` into their internal representation, solve, and return
/// a populated [`SolverResult`].
///
/// Each backend defines its own [`Options`](Solver::Options) type so users get
/// LSP autocomplete and compile-time validation on the options that actually
/// apply. The `oximo_solver` crate ships shared building blocks
/// ([`UniversalOptions`](crate::UniversalOptions),
/// [`UniversalOptionsExt`](crate::UniversalOptionsExt))
/// for backends to compose into their own structs.
pub trait Solver {
    /// Backend-specific options struct. Use `()` for solvers without any
    /// tunables.
    type Options;

    fn name(&self) -> &str;

    /// Declare the interfaces supported by this backend and option configuration.
    fn profile(&self, opts: &Self::Options) -> std::borrow::Cow<'_, crate::SolverProfile>;

    /// Match current requirements and perform local, side-effect-free data checks.
    fn validate_model(
        &self,
        model: &ModelCore,
        opts: &Self::Options,
    ) -> crate::CompatibilityReport {
        let requirements = crate::requirements::for_matching(model);
        let mut report = self.profile(opts).check_with_origins(model, &requirements);
        if report.is_supported() {
            report.errors.extend(self.validate_requirements(model, opts, &requirements));
        }
        report
    }

    /// Resolve local numeric, representation, or route restrictions without native setup.
    /// The supplied summary may omit origins. Inspect `model` or explicitly call
    /// `ModelRequirements::infer` when a local diagnostic needs source locations.
    fn validate_requirements(
        &self,
        _model: &ModelCore,
        _opts: &Self::Options,
        _requirements: &crate::ModelRequirements,
    ) -> Vec<crate::RequirementDiagnostic> {
        Vec::new()
    }

    /// Solve `model` with this backend.
    ///
    /// The model's target must cover this backend. `Model<Untyped>` is accepted
    /// by every backend and checked at solve time. `Model<Highs>` is accepted
    /// only by HiGHS and its handles. Typed or not, every model is checked
    /// against the backend profile before translation, including solve-time
    /// conditions, operators, and combination rules. For example, an
    /// unreformulated indicator constraint on `Model<Highs>` returns an error
    /// naming the required reformulation.
    ///
    /// [`Solver::solve_core`] checks the model against the backend profile and
    /// produces the analysis reused during translation.
    ///
    /// # Errors
    ///
    /// Returns a [`SolverError`] if the model is unsupported or if the backend fails.
    fn solve<T, I>(
        &mut self,
        model: &Model<T>,
        opts: &Self::Options,
    ) -> Result<SolverResult, SolverError>
    where
        Self: Sized,
        T: Target + Covers<Self, I>,
    {
        self.solve_core(model.core(), opts)
    }

    /// Backend entry point behind [`solve`](Solver::solve), on the untyped model.
    ///
    /// Results and solution points must retain the model identity and parameter
    /// snapshot used for translation or native updates. Use
    /// [`crate::reconstruct::finalize_result`] to normalize results and suppress
    /// semantic dual fallback for alternative lowerings without mappings.
    ///
    /// [`solve`](Solver::solve) does not check the model. Implementors must check it
    /// against `self.profile(opts)` before native setup, external execution,
    /// callbacks, or resident-state changes. Use
    /// `self.validate_model(model, opts).into_result()?` to check both the profile
    /// and [`validate_requirements`](Solver::validate_requirements).
    ///
    /// Generic code holding a [`ModelCore`] may call this method directly. It
    /// performs the same solve-time checks as solving an untyped model.
    ///
    /// # Errors
    ///
    /// Returns a [`SolverError`] if the model is unsupported or if the backend fails.
    fn solve_core(
        &mut self,
        model: &ModelCore,
        opts: &Self::Options,
    ) -> Result<SolverResult, SolverError>;
}
