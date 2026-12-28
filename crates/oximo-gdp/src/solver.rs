//! Apply GDP reformulation at solve time without modifying backend options.

use oximo_core::ModelCore;
use std::marker::PhantomData;
use std::ops::Range;

use oximo_core::target::{Covers, index};
use oximo_core::{ConstraintId, Model, ModelId, SocConstraintId, Target, VarId};
use oximo_solver::reconstruct::{
    ProjectionError, SourceCoordinates, SourceProjection, SourceProjectionPlan,
};
use oximo_solver::{
    DefaultBackend, PairSignature, PersistentModel, PersistentSolver, Solver, SolverError,
    SolverProfile, SolverResult,
};
use thiserror::Error;

use crate::reformulate::{RowForms, plan_with_forms, reformulate_in_place};
use crate::{GdpError, GdpPlanningSummary, GdpReformulationOptions, GdpTarget};

/// Whether the backend takes explicit cones of kind `S` as they are, so the
/// reformulation may keep them.
///
/// A route under a condition the profile or a requirement alternative must
/// resolve, or behind a reformulation, may still reject explicit cones, so
/// those get the algebraic form. External uncertainty about the sub-solver
/// does not change the declared route and keeps the cones, as before.
fn routes_natively<S: 'static>(profile: &SolverProfile) -> bool {
    use oximo_core::target::{ConditionInfo, ConditionResolution, RouteKind};
    matches!(
        profile.route(PairSignature::of::<oximo_core::VectorAffineData, S>()),
        Some(
            RouteKind::Native
                | RouteKind::NativeIf(ConditionInfo {
                    resolution: ConditionResolution::ByBackend,
                    ..
                })
        )
    )
}

/// The forms the backend takes with its current options.
fn solver_forms(profile: &SolverProfile) -> RowForms {
    RowForms::query(
        |function, set| oximo_solver::retarget::supports_directly(profile, function, set),
        routes_natively::<oximo_core::SecondOrderCone>(profile),
        routes_natively::<oximo_core::RotatedSecondOrderCone>(profile),
    )
}

/// A reformulation or backend failure from [`GdpSolver::solve`].
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GdpSolveError {
    #[error(transparent)]
    Reformulation(#[from] GdpError),
    #[error(transparent)]
    Projection(#[from] ProjectionError),
    #[error(transparent)]
    Solver(#[from] SolverError),
}

/// A solver configured to reformulate pending GDP components before each solve.
/// Construct it through [`GdpSolverExt::with_gdp`].
#[derive(Debug)]
pub struct GdpSolver<S> {
    solver: S,
    options: GdpReformulationOptions,
    /// Reusable membership and activation sets for the last transformed state.
    source: Option<(SourceKey, SourceProjectionPlan)>,
}

/// Solve-time GDP configuration for any [`Solver`].
pub trait GdpSolverExt: Solver + Sized {
    /// Select a GDP method, or pass options for per-disjunction overrides.
    ///
    /// Reformulation occurs in place when [`GdpSolver::solve`] is called.
    /// Original model handles remain valid.
    #[must_use]
    fn with_gdp(self, options: impl Into<GdpReformulationOptions>) -> GdpSolver<Self> {
        GdpSolver { solver: self, options: options.into(), source: None }
    }
}

impl<S: Solver> GdpSolverExt for S {}

impl<S: Solver> GdpSolver<S> {
    /// Reformulate pending GDP in place, solve, and project the result back to
    /// source coordinates.
    ///
    /// Generated rows and cones use forms that both the model's target and the
    /// backend's profile for `opts` support. Generated cones keep the requested
    /// [`GdpConeOutput`](crate::GdpConeOutput) when it is one of them. Otherwise
    /// rotated cones become equivalent standard cones when only standard cones
    /// are supported, standard cones become rotated cones in the reverse case,
    /// and without cones they become quadratic rows, including conic Big-M cones.
    /// Quadratic Hull sides whose set (`<=`, `>=`, or `=`) has no nonlinear rows use
    /// cones or keep degree two (see [`HullQuadratic`](crate::HullQuadratic)). A disjunct row or cone with no
    /// form that both support keeps one the target supports.
    ///
    /// The returned result carries only source variables plus the generated
    /// Hull activation variables that [`crate::GdpResultExt`] queries while
    /// other generated variables, rows, and multipliers from GDP, SOS, and indicator
    /// reformulations are dropped. Later user declarations remain source coordinates. The
    /// transformation report remains available through
    /// `model.gdp_reformulations()`, so activation handles stay valid.
    ///
    /// # Errors
    /// Returns [`GdpSolveError::Reformulation`] before calling the backend if GDP
    /// validation fails, leaving the model unchanged. Returns
    /// [`GdpSolveError::Solver`] for backend errors; a successful reformulation
    /// remains applied in that case. Returns [`GdpSolveError::Projection`] if the
    /// backend result does not belong to this model or the captured coordinates
    /// no longer exist.
    ///
    /// As in [`Solver::solve`], the model's target must cover this backend. It
    /// must also support the pairs every reformulation emits ([`GdpTarget`]).
    pub fn solve<T, I>(
        &mut self,
        model: &Model<T>,
        opts: &S::Options,
    ) -> Result<SolverResult, GdpSolveError>
    where
        T: GdpTarget + Covers<S, I>,
    {
        reformulate_in_place(model, &self.options, self.forms::<T>(opts))?;

        // Without any in-place reformulation there are no generated
        // coordinates to remove, so the backend result is already in source
        // coordinates.
        if model.gdp_reformulations().is_empty()
            && model.sos_reformulations().is_empty()
            && model.indicator_reformulations().is_empty()
        {
            return Ok(self.solver.solve(model, opts)?);
        }

        // Capture after reformulation so the first repeated solve hits the
        // cache, but capture before the backend so callback additions belong
        // to the next solve's source coordinates.
        let key = SourceKey::capture(model);
        if self.source.as_ref().is_some_and(|(cached, _)| *cached != key) {
            self.source = None;
        }
        let (_, plan) = self.source.get_or_insert_with(|| (key, source_plan(model)));
        let result = self.solver.solve(model, opts)?;

        Ok(SourceProjection::with_plan(model, plan).project(result)?)
    }

    /// Fully plan and validate pending GDP components with the forms.
    /// [`Self::solve`] would choose for `opts`
    ///
    /// # Errors
    /// Returns the reformulation errors of [`Self::solve`].
    pub fn plan<T, I>(
        &self,
        model: &Model<T>,
        opts: &S::Options,
    ) -> Result<GdpPlanningSummary, GdpError>
    where
        T: GdpTarget + Covers<S, I>,
    {
        plan_with_forms(model, &self.options, self.forms::<T>(opts))
    }

    /// The forms that both the target and the backend support.
    fn forms<T: GdpTarget>(&self, opts: &S::Options) -> RowForms {
        RowForms::of::<T>().narrowed(solver_forms(&self.solver.profile(opts)))
    }

    /// The underlying solver.
    pub fn inner(&self) -> &S {
        &self.solver
    }

    /// The underlying solver, for operations specific to the backend such as
    /// resetting a persistent handle.
    pub fn inner_mut(&mut self) -> &mut S {
        &mut self.solver
    }

    /// Recover the underlying solver, retaining its backend state.
    #[must_use]
    pub fn into_inner(self) -> S {
        self.solver
    }
}

/// A typed model bound to the backend that solves it, reformulating pending GDP
/// components before each solve.
/// Construct it through [`GdpModelSolveExt::with_gdp`].
///
/// `S` is the target backend `B` or its persistent handle.
#[derive(Debug)]
pub struct GdpModelSolver<'a, B: Target, S, I> {
    model: &'a Model<B>,
    solver: GdpSolver<S>,
    index: PhantomData<fn() -> I>,
}

impl<B: GdpTarget + Covers<S, I>, S: Solver, I> GdpModelSolver<'_, B, S, I> {
    /// Reformulate pending GDP in place, solve, and project the result back to
    /// source coordinates, as [`GdpSolver::solve`] does.
    ///
    /// # Errors
    /// Returns the same errors as [`GdpSolver::solve`].
    pub fn solve(&mut self, opts: &S::Options) -> Result<SolverResult, GdpSolveError> {
        self.solver.solve(self.model, opts)
    }

    /// Fully plan and validate pending GDP components without modifying the
    /// model or solving, as [`GdpSolver::plan`] does.
    ///
    /// # Errors
    /// Returns the same errors as [`GdpSolver::plan`].
    pub fn plan(&self, opts: &S::Options) -> Result<GdpPlanningSummary, GdpError> {
        self.solver.plan(self.model, opts)
    }

    /// The GDP solver. Its [`inner`](GdpSolver::inner) is the backend or its
    /// persistent handle.
    pub fn solver(&self) -> &GdpSolver<S> {
        &self.solver
    }

    /// The GDP solver.
    pub fn solver_mut(&mut self) -> &mut GdpSolver<S> {
        &mut self.solver
    }

    /// Recover the GDP solver, retaining its backend state.
    #[must_use]
    pub fn into_solver(self) -> GdpSolver<S> {
        self.solver
    }
}

/// Solve-time GDP configuration for a model typed for one backend.
///
/// ```no_run
/// # use oximo_core::prelude::*;
/// # use oximo_gdp::{BigM, GdpModelSolveExt, GdpSolveError, GdpTarget};
/// # use oximo_solver::{DefaultBackend, SolverResult};
/// fn solve_gdp<B: DefaultBackend + GdpTarget>(
///     model: &Model<B>,
///     opts: &B::Options,
/// ) -> Result<SolverResult, GdpSolveError> {
///     model.with_gdp(BigM::default()).solve(opts)
/// }
/// ```
///
/// Also available on [`PersistentModel`].
/// For untyped models and tuple targets, use [`GdpSolverExt::with_gdp`] on a solver.
pub trait GdpModelSolveExt {
    /// The model bound to its backend and the GDP options.
    type Bound;

    /// Select a GDP method, or pass options for per-disjunction overrides.
    ///
    /// Reformulation occurs in place when [`GdpModelSolver::solve`] is called.
    /// Original model handles remain valid.
    #[must_use]
    fn with_gdp(self, options: impl Into<GdpReformulationOptions>) -> Self::Bound;
}

impl<'a, B: DefaultBackend + GdpTarget> GdpModelSolveExt for &'a Model<B> {
    type Bound = GdpModelSolver<'a, B, B, index::Itself>;

    fn with_gdp(self, options: impl Into<GdpReformulationOptions>) -> Self::Bound {
        let solver = GdpSolverExt::with_gdp(B::default(), options);
        GdpModelSolver { model: self, solver, index: PhantomData }
    }
}

impl<'a, B: PersistentSolver + GdpTarget> GdpModelSolveExt for PersistentModel<'a, B> {
    type Bound = GdpModelSolver<'a, B, B::Handle, index::Handle>;

    fn with_gdp(self, options: impl Into<GdpReformulationOptions>) -> Self::Bound {
        let (model, handle) = self.into_parts();
        let solver = GdpSolverExt::with_gdp(handle, options);
        GdpModelSolver { model, solver, index: PhantomData }
    }
}

/// Identity and sizes of a model's source-plus-generated state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SourceKey {
    model: ModelId,
    reports: usize,
    sos_reports: usize,
    indicator_reports: usize,
    variables: usize,
    algebraic_constraints: usize,
    soc_constraints: usize,
    psd_constraints: usize,
    parameters: usize,
}

impl SourceKey {
    fn capture(model: &ModelCore) -> Self {
        Self {
            model: model.id(),
            reports: model.gdp_reformulations().len(),
            sos_reports: model.sos_reformulations().len(),
            indicator_reports: model.indicator_reformulations().len(),
            variables: model.num_variables(),
            algebraic_constraints: model.constraints().algebraic().len(),
            soc_constraints: model.num_soc_constraints(),
            psd_constraints: model.num_psd_constraints(),
            parameters: model.parameters().len(),
        }
    }
}

/// Derive original declaration membership from every registered reformulation.
fn source_plan(model: &ModelCore) -> SourceProjectionPlan {
    let reports = model.gdp_reformulations();
    let total_variables = model.num_variables();
    let total_rows = model.constraints().algebraic().len();
    let total_socs = model.num_soc_constraints();
    let provenance = oximo_core::ReformulationProvenance::capture(model);
    let variable_ranges = || provenance.variable_ranges().iter().cloned();
    let row_ranges = || provenance.row_ranges().iter().cloned();
    let soc_ranges = || provenance.soc_ranges().iter().cloned();
    let variables = total_variables - variable_ranges().map(|range| range.len()).sum::<usize>();
    let rows = total_rows - row_ranges().map(|range| range.len()).sum::<usize>();
    let socs = total_socs - soc_ranges().map(|range| range.len()).sum::<usize>();
    let mut plan = SourceProjectionPlan::with_coordinates(
        model,
        SourceCoordinates {
            variables,
            algebraic_constraints: rows,
            soc_constraints: socs,
            psd_constraints: model.num_psd_constraints(),
        },
    );
    if !source_is_prefix(variables, variable_ranges()) {
        plan = plan.with_source_variables(
            source_indices(total_variables, variable_ranges())
                .map(|index| VarId(u32::try_from(index).expect("variable index"))),
        );
    }
    if !source_is_prefix(rows, row_ranges()) {
        plan = plan.with_source_rows(
            source_indices(total_rows, row_ranges())
                .map(|index| ConstraintId(u32::try_from(index).expect("constraint index"))),
        );
    }
    if !source_is_prefix(socs, soc_ranges()) {
        plan = plan.with_source_soc_constraints(
            source_indices(total_socs, soc_ranges())
                .map(|index| SocConstraintId(u32::try_from(index).expect("SOC index"))),
        );
    }
    plan.retain_variables(reports.iter().flat_map(|report| {
        report
            .hull_variables
            .iter()
            .filter_map(|copy| copy.activation_kind.variable().generated())
            .chain(report.hull_patterns.iter().map(|pattern| pattern.weight))
            .chain(report.hull_branch_sums.iter().map(|sum| sum.weight))
    }))
}

fn source_is_prefix(count: usize, mut generated: impl Iterator<Item = Range<usize>>) -> bool {
    generated.find(|range| !range.is_empty()).is_none_or(|first| first.start == count)
}

/// Gaps between chronologically ordered, non-overlapping generated ranges.
fn source_indices(
    total: usize,
    generated: impl Iterator<Item = Range<usize>>,
) -> impl Iterator<Item = usize> {
    let mut next = 0;
    generated.chain(std::iter::once(total..total)).flat_map(move |range| {
        let source = next..range.start;
        next = range.end;
        source
    })
}
