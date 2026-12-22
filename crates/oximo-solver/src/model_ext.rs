//! Solving a typed model with the backend its target names.

use oximo_core::target::index;
use oximo_core::{Model, Target};

use crate::result::SolverResult;
use crate::solver::Solver;
use crate::status::SolverError;

/// A backend constructible from its type, allowing a `Model<B>` to solve
/// itself with it.
///
/// Implemented for every backend that is [`Default`].
/// `Untyped` and tuple targets do not identify a single backend.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a single backend that can be built from its type alone",
    label = "not one `Default` solver",
    note = "pass the model to a solver instead: `solver.solve(&model, &options)`"
)]
pub trait DefaultBackend: Solver + Target + Default {}

impl<S: Solver + Target + Default> DefaultBackend for S {}

/// Solve a model typed for one backend without naming the backend again.
///
/// ```
/// use std::borrow::Cow;
///
/// use oximo_core::prelude::*;
/// use oximo_solver::{
///     ModelSolveExt, Solver, SolverError, SolverProfile, SolverResult, TerminationStatus,
///     profile,
/// };
///
/// profile! {
///     /// A backend that accepts linear programs and never runs.
///     #[derive(Default)]
///     pub struct LpOnly;
///     name = "LP only";
///     ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
///     operators = all;
/// }
///
/// impl Solver for LpOnly {
///     type Options = ();
///     // ...
/// #   fn name(&self) -> &str {
/// #       "LP only"
/// #   }
/// #   fn profile(&self, (): &()) -> Cow<'_, SolverProfile> {
/// #       Cow::Borrowed(Self::static_profile())
/// #   }
/// #   fn solve_core(&mut self, model: &ModelCore, opts: &()) -> Result<SolverResult, SolverError> {
/// #       self.validate_model(model, opts).into_result()?;
/// #       Ok(SolverResult::default())
/// #   }
/// }
///
/// let model = Model::<LpOnly>::new("production");
/// variable!(model, x >= 0.0);
/// objective!(model, Min, x);
///
/// // Same as `LpOnly.solve(&model, &())`.
/// let result = model.solve(&())?;
/// assert_eq!(result.termination, TerminationStatus::NotSolved);
/// # Ok::<(), SolverError>(())
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` does not name a single solver to solve with",
    note = "pass the model to a solver instead: `solver.solve(&model, &options)`"
)]
pub trait ModelSolveExt {
    /// The options of the backend this model targets.
    type Options;

    /// Solve this model with a default instance of its target backend.
    ///
    /// For `Model<B>`, equivalent to `B::default().solve(&model, opts)`, with the
    /// same solve-time checks. Reformulate pending disjunctions and pairs
    /// requiring explicit reformulation first.
    ///
    /// Each call uses a new backend instance. Call [`Solver::solve`] instead:
    /// - solve repeatedly with a [persistent handle](crate::PersistentSolver),
    /// - use a configured solver, such as one with an executable path or plugins,
    /// - solve an untyped model or a model with a tuple target.
    ///
    /// # Errors
    ///
    /// Returns a [`SolverError`] if the model is unsupported or if the backend fails.
    fn solve(&self, opts: &Self::Options) -> Result<SolverResult, SolverError>;
}

impl<B: DefaultBackend> ModelSolveExt for Model<B> {
    type Options = B::Options;

    fn solve(&self, opts: &Self::Options) -> Result<SolverResult, SolverError> {
        // Through `Solver::solve`, which backends may override.
        B::default().solve::<B, index::Itself>(self, opts)
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use oximo_core::ModelCore;
    use oximo_core::target::Covers;

    use super::*;
    use crate::{SolverProfile, TerminationStatus};

    crate::profile! {
        /// A backend that overrides the provided `Solver::solve`.
        #[derive(Default)]
        struct Overriding;
        name = "overriding";
        ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
        operators = all;
    }

    impl Solver for Overriding {
        type Options = u64;

        fn name(&self) -> &'static str {
            "overriding"
        }

        fn profile(&self, _: &u64) -> Cow<'_, SolverProfile> {
            Cow::Borrowed(Self::static_profile())
        }

        fn solve<T, I>(&mut self, model: &Model<T>, opts: &u64) -> Result<SolverResult, SolverError>
        where
            T: Target + Covers<Self, I>,
        {
            let mut result = self.solve_core(model.core(), opts)?;
            result.iterations = *opts;
            Ok(result)
        }

        fn solve_core(&mut self, _: &ModelCore, _: &u64) -> Result<SolverResult, SolverError> {
            Ok(SolverResult::default())
        }
    }

    fn solve_generic<M: ModelSolveExt>(model: &M, opts: &M::Options) -> SolverResult {
        model.solve(opts).unwrap()
    }

    #[test]
    fn model_solve_uses_an_overridden_solve() {
        let model = Model::<Overriding>::new("override");
        let through_solver = Overriding.solve(&model, &7).unwrap();
        for result in [through_solver, model.solve(&7).unwrap(), solve_generic(&model, &7)] {
            assert_eq!(result.termination, TerminationStatus::NotSolved);
            assert_eq!(result.iterations, 7);
        }
    }
}
