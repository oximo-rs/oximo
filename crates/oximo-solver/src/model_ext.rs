//! Solving a typed model with the backend its target names.

use oximo_core::target::index;
use oximo_core::{Model, Target};

use crate::persistent::PersistentSolver;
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
    /// Each call uses a new backend instance. To solve repeatedly, use
    /// [`persistent`](ModelPersistentExt::persistent). Call [`Solver::solve`] instead to:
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

/// A model bound to a persistent handle for its target backend.
///
/// Create one with [`ModelPersistentExt::persistent`] or bind an existing
/// handle with [`PersistentModel::new`].
#[derive(Debug)]
pub struct PersistentModel<'a, B: PersistentSolver> {
    model: &'a Model<B>,
    solver: B::Handle,
}

impl<'a, B: PersistentSolver> PersistentModel<'a, B> {
    /// Bind `model` to an existing handle for its target backend.
    ///
    /// Use this with a handle created by a configured solver or to rebind one
    /// returned by [`into_solver`](Self::into_solver).
    #[must_use]
    pub fn new(model: &'a Model<B>, solver: B::Handle) -> Self {
        Self { model, solver }
    }

    /// Solve the model in its current state, reusing the resident backend model
    /// when possible.
    ///
    /// # Errors
    ///
    /// Returns a [`SolverError`] if the model is unsupported or the backend fails.
    pub fn solve(&mut self, opts: &B::Options) -> Result<SolverResult, SolverError> {
        self.solver.solve::<B, index::Handle>(self.model, opts)
    }

    /// The backend handle.
    pub fn solver(&self) -> &B::Handle {
        &self.solver
    }

    /// The backend handle, for operations specific to the backend such as
    /// discarding the resident model.
    pub fn solver_mut(&mut self) -> &mut B::Handle {
        &mut self.solver
    }

    /// Release the model and keep the backend handle with its resident state.
    #[must_use]
    pub fn into_solver(self) -> B::Handle {
        self.solver
    }

    /// The model and the backend handle.
    #[must_use]
    pub fn into_parts(self) -> (&'a Model<B>, B::Handle) {
        (self.model, self.solver)
    }
}

/// Repeatedly solve a model typed for one backend, keeping its native model
/// resident between solves.
///
/// ```
/// use oximo_core::prelude::*;
/// use oximo_solver::{DefaultBackend, ModelPersistentExt, PersistentSolver, SolverError};
///
/// fn sweep<B: DefaultBackend + PersistentSolver>(opts: &B::Options) -> Result<(), SolverError>
/// where
///     B: Supports<ScalarFunctionData<Affine>, ObjectiveSet>,
/// {
///     let model = Model::<B>::new("sweep");
///     param!(model, price = 1.0);
///     variable!(model, 0.0 <= x <= 1.0);
///     objective!(model, Max, price * x);
///
///     let mut solver = model.persistent();
///     for value in [1.0, 2.0, 3.0] {
///         price.set_param_value(value).unwrap();
///         println!("{:?}", solver.solve(opts)?.objective());
///     }
///     Ok(())
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` does not name a single solver with a persistent handle",
    note = "only a model typed for one `Default` backend that implements `PersistentSolver` can create its handle"
)]
pub trait ModelPersistentExt {
    /// The backend this model targets.
    type Backend: PersistentSolver;

    /// Bind this model to a new resident handle for its target backend.
    /// The first solve builds the backend model.
    ///
    /// The model stays borrowed, but can still be edited through its shared
    /// methods. Each backend documents which edits update the resident model and
    /// which rebuild it.
    ///
    /// The handle comes from a default instance of the backend. For a configured
    /// solver, use [`PersistentModel::new`] with its handle.
    fn persistent(&self) -> PersistentModel<'_, Self::Backend>;
}

impl<B: DefaultBackend + PersistentSolver> ModelPersistentExt for Model<B> {
    type Backend = B;

    fn persistent(&self) -> PersistentModel<'_, B> {
        PersistentModel::new(self, B::default().persistent())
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
