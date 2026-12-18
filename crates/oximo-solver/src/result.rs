use oximo_core::ModelCore;
use oximo_core::{PsdConstraintHandle, PsdConstraintId, SymmetricMatrix};
use std::borrow::Cow;
use std::time::Duration;

use crate::SolutionValues;
use oximo_core::{
    ConstraintHandle, ConstraintId, IndexKeyRef, IndexedVar, LookupKey, ModelId,
    ModelMismatchError, SocConstraintId, VarId,
};

use crate::SocDualRef;
use oximo_expr::{ExprArena, ExprId, ExprInput, ExprNode, WithParameters, evaluate};
use rustc_hash::FxHashMap;

pub use oximo_expr::ParameterSnapshot;

use crate::status::{PrimalStatus, TerminationStatus};

/// A typed handle to an explicit standard or rotated cone.
type SocHandleOf<S> = ConstraintHandle<oximo_core::VectorAffineData, S>;

/// A single primal point returned by a solver.
///
/// Most solves yield one point, but a global solver asked to enumerate solutions
/// may returns several. In a [`SolverResult`] the points live in [`SolverResult::solutions`].
/// Index `0` is always the best/incumbent.
#[derive(Clone, Debug)]
pub struct SolutionPoint {
    pub model_id: ModelId,
    pub primal: SolutionValues<VarId>,
    pub objective: Option<f64>,
    /// Parameters used by the solve that produced this point.
    pub parameters: ParameterSnapshot,
}

impl Default for SolutionPoint {
    fn default() -> Self {
        Self {
            model_id: ModelId::UNASSIGNED,
            primal: SolutionValues::default(),
            objective: None,
            parameters: ParameterSnapshot::default(),
        }
    }
}

impl SolutionPoint {
    /// Capture model identity and parameters for a supplied primal point.
    pub fn new(model: &ModelCore, primal: SolutionValues<VarId>, objective: Option<f64>) -> Self {
        Self {
            model_id: model.id(),
            primal,
            objective,
            parameters: model.arena().parameter_snapshot(),
        }
    }

    /// Model that produced this point.
    #[must_use]
    pub const fn model_id(&self) -> ModelId {
        self.model_id
    }

    /// Evaluate a captured graph with this point's solve-time parameters.
    /// Returns `Ok(None)` for missing variables or parameters.
    ///
    /// # Errors
    /// Returns an ownership error for a graph captured from another model.
    pub fn value_of_captured(
        &self,
        expression: &oximo_expr::CapturedExpr,
    ) -> Result<Option<f64>, ModelMismatchError> {
        ensure_model_id(self.model_id, expression.model_id())?;
        Ok(expression.evaluate(&self.primal, &self.parameters).ok())
    }

    /// Evaluate ordinary entries of a symmetric matrix at this point.
    /// Uses solve-time parameters. Returns `Ok(None)` if any entry needs a
    /// missing primal variable or a parameter absent from the snapshot.
    ///
    /// # Errors
    /// Returns a model ownership error for any foreign expression.
    pub fn value_of_matrix<'a, E: ExprInput<'a>>(
        &self,
        matrix: &SymmetricMatrix<E>,
    ) -> Result<Option<SymmetricMatrix<f64>>, ModelMismatchError> {
        self.value_of_matrix_using_parameters(matrix, false)
    }

    /// Evaluate this point's matrix using current model parameters.
    /// This scenario evaluation does not update the stored solver certificate.
    ///
    /// # Errors
    /// Returns a model ownership error for any foreign expression.
    pub fn value_of_matrix_with_current_parameters<'a, E: ExprInput<'a>>(
        &self,
        matrix: &SymmetricMatrix<E>,
    ) -> Result<Option<SymmetricMatrix<f64>>, ModelMismatchError> {
        self.value_of_matrix_using_parameters(matrix, true)
    }

    fn value_of_matrix_using_parameters<'a, E: ExprInput<'a>>(
        &self,
        matrix: &SymmetricMatrix<E>,
        current_parameters: bool,
    ) -> Result<Option<SymmetricMatrix<f64>>, ModelMismatchError> {
        // We validate every owner even if a previous entry has no primal value.
        for entry in matrix.upper_triangle() {
            let entry = entry.as_expression();
            ensure_model_id(self.model_id, entry.model_id())?;
        }
        let arena = matrix[(0, 0)].as_expression().arena().borrow();
        let entries = matrix
            .upper_triangle()
            .iter()
            .map(|entry| evaluate_at(&arena, entry.as_expression().id(), self, current_parameters))
            .collect::<Option<Vec<_>>>();
        Ok(entries
            .map(|entries| SymmetricMatrix::from_upper_triangle(matrix.side_dimension(), entries)))
    }

    /// Look up a primal value by raw `VarId`. Raw IDs carry no model provenance;
    /// prefer [`Self::value_of`] when an expression handle is available.
    pub fn value(&self, id: VarId) -> Option<f64> {
        self.primal.get(id)
    }

    /// Evaluate an expression at this primal point.
    ///
    /// Returns `Ok(None)` when any variable or solve-time parameter is absent
    /// and [`ModelMismatchError`] when the expression belongs to another model.
    /// Parameter values come exclusively from the solve-time snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `expr` belongs to another model.
    #[inline]
    pub fn value_of<'a, E: ExprInput<'a>>(
        &self,
        expr: E,
    ) -> Result<Option<f64>, ModelMismatchError> {
        self.value_of_using_parameters(expr, false)
    }

    /// Evaluate the saved primal point using current model parameters.
    /// The stored objective and solver certificate are unchanged.
    ///
    /// # Errors
    /// Returns [`ModelMismatchError`] if `expr` belongs to another model.
    #[inline]
    pub fn value_of_with_current_parameters<'a, E: ExprInput<'a>>(
        &self,
        expr: E,
    ) -> Result<Option<f64>, ModelMismatchError> {
        self.value_of_using_parameters(expr, true)
    }

    #[inline]
    fn value_of_using_parameters<'a, E: ExprInput<'a>>(
        &self,
        expr: E,
        current_parameters: bool,
    ) -> Result<Option<f64>, ModelMismatchError> {
        let expr = expr.as_expression();
        ensure_model_id(self.model_id, expr.model_id())?;
        let arena = expr.arena().borrow();
        if let ExprNode::Var(id) = arena.get(expr.id()) {
            return Ok(self.value(*id));
        }
        Ok(evaluate_at(&arena, expr.id(), self, current_parameters))
    }

    /// Look up the primal value for a specific index of an [`IndexedVar`].
    ///
    /// Returns `Ok(None)` if `key` is not in the variable's set or the solver did
    /// not return a primal value for that scalar. Returns [`ModelMismatchError`]
    /// when the indexed variable belongs to another model.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `var` belongs to another model.
    pub fn value_of_idx<V>(
        &self,
        var: &IndexedVar<'_, V>,
        key: impl LookupKey,
    ) -> Result<Option<f64>, ModelMismatchError> {
        ensure_model_id(self.model_id, var.model_id())?;
        var.get(key).map_or(Ok(None), |e| self.value_of(e))
    }

    /// Iterate over primal values for all entries of an [`IndexedVar`].
    ///
    /// Yields `(IndexKeyRef, f64)` in domain order for every index whose primal
    /// value is present in the solution.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `var` belongs to another model.
    pub fn values_of<'iv, 'a, V>(
        &'iv self,
        var: &'iv IndexedVar<'a, V>,
    ) -> Result<impl Iterator<Item = (IndexKeyRef<'iv>, f64)> + 'iv, ModelMismatchError> {
        ensure_model_id(self.model_id, var.model_id())?;
        Ok(var.iter().filter_map(|(k, e)| e.var_id().and_then(|id| self.value(id)).map(|v| (k, v))))
    }
}

#[inline]
fn ensure_model_id(expected: ModelId, actual: ModelId) -> Result<(), ModelMismatchError> {
    if actual == expected { Ok(()) } else { model_mismatch(expected, actual) }
}

#[cold]
#[inline(never)]
fn model_mismatch(expected: ModelId, actual: ModelId) -> Result<(), ModelMismatchError> {
    Err(ModelMismatchError::new(expected, actual))
}

/// Availability and quality of the dual solution returned by a solver.
#[non_exhaustive]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum DualStatus {
    /// The backend reports that no dual solution is available.
    #[default]
    NoSolution,
    /// A usable dual point is available.
    FeasiblePoint,
    /// The backend cannot distinguish unavailable from unreported duals.
    Unknown,
}

/// Activity and feasibility information for an algebraic constraint.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ConstraintEvaluation {
    pub activity: f64,
    pub lower_slack: Option<f64>,
    pub upper_slack: Option<f64>,
    pub violation: f64,
}

/// Activity and feasibility information for an explicit second-order cone.
///
/// `head` holds the evaluated head, `t` or `(u, v)`, and `norm` is `||w||_2`
/// over the cone's terms for both kinds.
///
/// `slack` is the signed distance-like margin of the standard form: `t - ||w||`
/// for a standard cone and, for a rotated cone, the margin of its exact rewrite
/// `(u+v)/sqrt2 - ||((u-v)/sqrt2, w)||`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SocEvaluation {
    pub head: oximo_core::SocHead<f64>,
    pub norm: f64,
    pub slack: f64,
    pub violation: f64,
}

/// Overflow-safe running Euclidean norm (`scale * sqrt(sum_squares)`).
#[derive(Default)]
struct NormAccumulator {
    scale: f64,
    sum_squares: f64,
    has_nan: bool,
    has_infinite: bool,
}

impl NormAccumulator {
    fn push(&mut self, value: f64) {
        let magnitude = value.abs();
        if magnitude.is_nan() {
            self.has_nan = true;
        } else if magnitude.is_infinite() {
            self.has_infinite = true;
        } else if magnitude > 0.0 {
            if magnitude > self.scale {
                let ratio = self.scale / magnitude;
                self.sum_squares = 1.0 + self.sum_squares * ratio * ratio;
                self.scale = magnitude;
            } else {
                let ratio = magnitude / self.scale;
                self.sum_squares += ratio * ratio;
            }
        }
    }

    fn norm(&self) -> f64 {
        if self.has_nan {
            f64::NAN
        } else if self.has_infinite {
            f64::INFINITY
        } else {
            self.scale * self.sum_squares.sqrt()
        }
    }
}

fn evaluate_at(
    arena: &ExprArena,
    id: ExprId,
    point: &SolutionPoint,
    current_parameters: bool,
) -> Option<f64> {
    let context = &point.primal;
    if current_parameters {
        evaluate(arena, id, context).ok()
    } else {
        evaluate(arena, id, &WithParameters::new(context, &point.parameters)).ok()
    }
}

fn evaluate_constraint_at(
    point: &SolutionPoint,
    model: &ModelCore,
    handle: ConstraintHandle,
    current_parameters: bool,
) -> Option<ConstraintEvaluation> {
    let arena = model.arena();
    let view = model.scalar_constraint_view(handle).ok()??;
    let oximo_core::ScalarConstraintView { lhs, lower, upper } = view;
    let activity = evaluate_at(&arena, lhs, point, current_parameters)?;
    let lower_slack = lower.is_finite().then_some(activity - lower);
    let upper_slack = upper.is_finite().then_some(upper - activity);
    let violation = lower_slack
        .into_iter()
        .chain(upper_slack)
        .map(|slack| (-slack).max(0.0))
        .fold(0.0, f64::max);
    Some(ConstraintEvaluation { activity, lower_slack, upper_slack, violation })
}

fn evaluate_soc_at(
    point: &SolutionPoint,
    model: &ModelCore,
    id: SocConstraintId,
    current_parameters: bool,
) -> Option<SocEvaluation> {
    let arena = model.arena();
    let socs = model.soc_constraints();
    let constraint = socs.get(id.index())?;
    let head = constraint
        .head()
        .try_map(|root| evaluate_at(&arena, root, point, current_parameters).ok_or(()))
        .ok()?;
    let mut accumulator = NormAccumulator::default();
    for &term in constraint.terms() {
        accumulator.push(evaluate_at(&arena, term, point, current_parameters)?);
    }
    let norm = accumulator.norm();
    let slack = match head {
        oximo_core::SocHead::Standard(t) => t - norm,
        oximo_core::SocHead::Rotated(u, v) => {
            let r = std::f64::consts::FRAC_1_SQRT_2;
            let (u, v) = (u * r, v * r);
            (u + v) - (u - v).hypot(norm)
        }
    };
    Some(SocEvaluation { head, norm, slack, violation: (-slack).max(0.0) })
}

/// A solver's final result on a model.
///
/// `termination` expresses why the solver stopped and `primal_status` says
/// whether the point in `solutions` is usable. Primal points are held in
/// `solutions` (index `0` is the best/incumbent, empty when no solution was
/// found). `dual` and `reduced_costs` apply to the best continuous point and are
/// dense values with explicit missing slots. A solver that does not return duals
/// (e.g. MILP) can leave them empty. `best_bound` is populated when a global bound is available.
/// `gap` is the solver-reported gap, whose convention is backend-specific.
#[derive(Clone, Debug)]
pub struct SolverResult {
    pub model_id: ModelId,
    pub termination: TerminationStatus,
    pub primal_status: PrimalStatus,
    pub dual_status: DualStatus,
    pub solutions: Vec<SolutionPoint>,
    /// Multipliers in semantic coordinates.
    /// An explicit `None` prevents falling back to a stored row multiplier
    /// when its coordinate mapping is unknown.
    pub semantic_dual: FxHashMap<oximo_core::SemanticConstraintId, Option<f64>>,
    /// Multipliers of stored algebraic rows, in those rows' coordinates.
    /// Prefer [`Self::dual_of`] for semantic constraint handles.
    pub dual: SolutionValues<ConstraintId>,
    /// Full dual vector of each explicit cone, in declared component order:
    /// `[t, w...]` for a standard cone and `[u, v, w...]` for a rotated one.
    /// Backends that cannot recover it leave the entry absent.
    /// Prefer [`Self::soc_dual_of`] for typed handles.
    pub soc_dual: crate::SocDuals,
    pub psd_dual: FxHashMap<PsdConstraintId, SymmetricMatrix<f64>>,
    pub reduced_costs: SolutionValues<VarId>,
    /// The best objective bound reported by the backend.
    pub best_bound: Option<f64>,
    /// The backend's relative optimality gap.
    pub gap: Option<f64>,
    pub solve_time: Duration,
    /// A backend-defined aggregate iteration count.
    pub iterations: u64,
    pub node_count: Option<u64>,
    /// A compact native status label or code, distinct from [`Self::raw_log`].
    pub raw_status: Option<Cow<'static, str>>,
    pub raw_log: Option<String>,
    pub solver_name: Option<Cow<'static, str>>,
    pub solver_version: Option<Cow<'static, str>>,
    /// Parameters used by this solve.
    pub parameters: ParameterSnapshot,
}

impl Default for SolverResult {
    fn default() -> Self {
        Self::empty(ModelId::UNASSIGNED, ParameterSnapshot::default())
    }
}

impl SolverResult {
    fn empty(model_id: ModelId, parameters: ParameterSnapshot) -> Self {
        Self {
            model_id,
            termination: TerminationStatus::NotSolved,
            primal_status: PrimalStatus::NoSolution,
            dual_status: DualStatus::NoSolution,
            solutions: Vec::new(),
            semantic_dual: FxHashMap::default(),
            dual: SolutionValues::default(),
            soc_dual: crate::SocDuals::new(),
            psd_dual: FxHashMap::default(),
            reduced_costs: SolutionValues::default(),
            best_bound: None,
            gap: None,
            solve_time: Duration::ZERO,
            iterations: 0,
            node_count: None,
            raw_status: None,
            raw_log: None,
            solver_name: None,
            solver_version: None,
            parameters,
        }
    }
}

impl SolverResult {
    /// Create an empty result bound to the model's current identity and parameters.
    /// Capture this before solving or use the same arena snapshot as translation.
    /// Use `result.dual.insert(id, value)` or `extend` for growing result assembly.
    #[inline]
    pub fn for_model(model: &ModelCore) -> Self {
        Self::empty(model.id(), model.arena().parameter_snapshot())
            .with_semantic_dual_defaults(model)
    }

    /// Capture unavailable semantic multipliers for alternative scalar lowerings.
    /// Preserves explicit mappings already supplied in [`Self::semantic_dual`].
    ///
    /// # Panics
    /// Panics if `model` does not own this result.
    #[inline]
    pub fn with_semantic_dual_defaults(self, model: &ModelCore) -> Self {
        self.with_semantic_dual_defaults_filtered(model, |_| true)
    }

    pub(crate) fn with_semantic_dual_defaults_filtered(
        mut self,
        model: &ModelCore,
        mut include: impl FnMut(oximo_core::SemanticConstraintId) -> bool,
    ) -> Self {
        assert_eq!(self.model_id, model.id(), "dual provenance belongs to a different model");

        model.visit_alternative_lowerings(|id| {
            if include(id) {
                self.semantic_dual.entry(id).or_insert(None);
            }
        });

        self
    }

    /// Append a point using this result's model identity and captured parameters.
    /// Later parameter changes in the model do not affect the point.
    /// Points must be added in best/incumbent-first order.
    /// This does not update statuses or validate the primal point.
    /// Adapters need to normalize afterward.
    pub fn add_solution(&mut self, primal: SolutionValues<VarId>, objective: Option<f64>) {
        self.solutions.push(SolutionPoint {
            model_id: self.model_id,
            parameters: self.parameters.clone(),
            primal,
            objective,
        });
    }

    /// Model that produced this result.
    #[must_use]
    pub const fn model_id(&self) -> ModelId {
        self.model_id
    }

    /// The number of primal points the solver returned (`0` when infeasible or
    /// unsolved).
    pub fn result_count(&self) -> usize {
        self.solutions.len()
    }

    /// The `i`-th primal point, where index `0` is the best/incumbent.
    pub fn solution(&self, i: usize) -> Option<&SolutionPoint> {
        self.solutions.get(i)
    }

    /// The best primal point, or `None` when no solution was found.
    pub fn best(&self) -> Option<&SolutionPoint> {
        self.solutions.first()
    }

    /// Whether a usable primal point is available, regardless of why the solver
    /// stopped. Driven by [`PrimalStatus`], so an incumbent returned at a time
    /// or iteration limit still counts.
    pub fn has_solution(&self) -> bool {
        self.primal_status.has_solution()
    }

    /// The objective value of the best solution, or `None` when none was found.
    pub fn objective(&self) -> Option<f64> {
        self.solutions.first().and_then(|s| s.objective)
    }

    /// The best solution's primal values, or `None` when no solution was found.
    pub fn primal(&self) -> Option<&SolutionValues<VarId>> {
        self.solutions.first().map(|s| &s.primal)
    }

    /// Look up a primal value by raw `VarId` in the best solution. Raw IDs carry
    /// no model provenance; prefer [`Self::value_of`] when possible.
    pub fn value(&self, id: VarId) -> Option<f64> {
        self.solutions.first().and_then(|s| s.value(id))
    }

    /// Evaluate an expression at the best solution using solve-time parameters.
    /// Rejects expressions from another model with [`ModelMismatchError`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `expr` belongs to another model.
    #[inline]
    pub fn value_of<'a, E: ExprInput<'a>>(
        &self,
        expr: E,
    ) -> Result<Option<f64>, ModelMismatchError> {
        let expr = expr.as_expression();
        ensure_model_id(self.model_id, expr.model_id())?;
        self.solutions.first().map_or(Ok(None), |s| s.value_of(expr))
    }

    /// Evaluate a captured graph at the best solution using solve-time parameters.
    /// Returns `Ok(None)` if no solution, variable, or parameter is available.
    ///
    /// # Errors
    /// Returns [`ModelMismatchError`] for a foreign graph or point.
    pub fn value_of_captured(
        &self,
        expression: &oximo_expr::CapturedExpr,
    ) -> Result<Option<f64>, ModelMismatchError> {
        ensure_model_id(self.model_id, expression.model_id())?;
        self.best().map_or(Ok(None), |point| point.value_of_captured(expression))
    }

    /// Evaluate the best primal point using current model parameters.
    /// Stored objective values and solver certificates are unchanged.
    ///
    /// # Errors
    /// Returns [`ModelMismatchError`] for a foreign expression or point.
    #[inline]
    pub fn value_of_with_current_parameters<'a, E: ExprInput<'a>>(
        &self,
        expr: E,
    ) -> Result<Option<f64>, ModelMismatchError> {
        let expr = expr.as_expression();
        ensure_model_id(self.model_id, expr.model_id())?;
        self.best().map_or(Ok(None), |point| point.value_of_with_current_parameters(expr))
    }

    /// Evaluate a semantic scalar constraint at the best solution.
    ///
    /// Parameters use their solve-time values.
    /// Constraint definitions and bounds come from `model`.
    /// Returns `None` if the semantic expression or scalar bounds are unavailable.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `model` or the selected solution point
    /// does not belong to this result's model.
    pub fn constraint_evaluation<F, S>(
        &self,
        model: &ModelCore,
        constraint: ConstraintHandle<F, S>,
    ) -> Result<Option<ConstraintEvaluation>, ModelMismatchError> {
        self.constraint_evaluation_at(model, constraint, 0)
    }

    /// Evaluate an algebraic constraint at solution `solution_index`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `model` or the selected solution point
    /// does not belong to this result's model.
    pub fn constraint_evaluation_at<F, S>(
        &self,
        model: &ModelCore,
        constraint: ConstraintHandle<F, S>,
        solution_index: usize,
    ) -> Result<Option<ConstraintEvaluation>, ModelMismatchError> {
        self.constraint_evaluation_using_parameters(model, constraint, solution_index, false)
    }

    /// Evaluate the best point's constraint using current model parameters.
    ///
    /// # Errors
    /// Returns [`ModelMismatchError`] for a foreign model, constraint, or point.
    pub fn constraint_evaluation_with_current_parameters<F, S>(
        &self,
        model: &ModelCore,
        constraint: ConstraintHandle<F, S>,
    ) -> Result<Option<ConstraintEvaluation>, ModelMismatchError> {
        self.constraint_evaluation_at_with_current_parameters(model, constraint, 0)
    }

    /// Evaluate a selected point's constraint using current model parameters.
    ///
    /// # Errors
    /// Returns [`ModelMismatchError`] for a foreign model, constraint, or point.
    pub fn constraint_evaluation_at_with_current_parameters<F, S>(
        &self,
        model: &ModelCore,
        constraint: ConstraintHandle<F, S>,
        solution_index: usize,
    ) -> Result<Option<ConstraintEvaluation>, ModelMismatchError> {
        self.constraint_evaluation_using_parameters(model, constraint, solution_index, true)
    }

    fn constraint_evaluation_using_parameters<F, S>(
        &self,
        model: &ModelCore,
        constraint: ConstraintHandle<F, S>,
        solution_index: usize,
        current_parameters: bool,
    ) -> Result<Option<ConstraintEvaluation>, ModelMismatchError> {
        ensure_model_id(self.model_id, model.id())?;
        ensure_model_id(self.model_id, constraint.model_id())?;
        let Some(point) = self.solution(solution_index) else { return Ok(None) };
        ensure_model_id(self.model_id, point.model_id)?;
        Ok(match constraint.id() {
            oximo_core::SemanticConstraintId::Algebraic(_) => {
                evaluate_constraint_at(point, model, constraint.erase(), current_parameters)
            }
            _ => None,
        })
    }

    /// Evaluate an explicit second-order-cone constraint at the best solution.
    /// Parameters use their solve-time values; definitions come from `model`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `model` or the best solution point
    /// does not belong to this result's model.
    pub fn soc_evaluation<S: oximo_core::SocSet>(
        &self,
        model: &ModelCore,
        constraint: SocHandleOf<S>,
    ) -> Result<Option<SocEvaluation>, ModelMismatchError> {
        self.soc_evaluation_at(model, constraint, 0)
    }

    /// Evaluate an explicit second-order-cone constraint at solution
    /// `solution_index`.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `model` or the selected solution point
    /// does not belong to this result's model.
    pub fn soc_evaluation_at<S: oximo_core::SocSet>(
        &self,
        model: &ModelCore,
        constraint: SocHandleOf<S>,
        solution_index: usize,
    ) -> Result<Option<SocEvaluation>, ModelMismatchError> {
        self.soc_evaluation_using_parameters(model, constraint, solution_index, false)
    }

    /// Evaluate the best point's SOC using current model parameters.
    ///
    /// # Errors
    /// Returns [`ModelMismatchError`] for a foreign model, constraint, or point.
    pub fn soc_evaluation_with_current_parameters<S: oximo_core::SocSet>(
        &self,
        model: &ModelCore,
        constraint: SocHandleOf<S>,
    ) -> Result<Option<SocEvaluation>, ModelMismatchError> {
        self.soc_evaluation_at_with_current_parameters(model, constraint, 0)
    }

    /// Evaluate a selected point's SOC using current model parameters.
    ///
    /// # Errors
    /// Returns [`ModelMismatchError`] for a foreign model, constraint, or point.
    pub fn soc_evaluation_at_with_current_parameters<S: oximo_core::SocSet>(
        &self,
        model: &ModelCore,
        constraint: SocHandleOf<S>,
        solution_index: usize,
    ) -> Result<Option<SocEvaluation>, ModelMismatchError> {
        self.soc_evaluation_using_parameters(model, constraint, solution_index, true)
    }

    fn soc_evaluation_using_parameters<S: oximo_core::SocSet>(
        &self,
        model: &ModelCore,
        constraint: SocHandleOf<S>,
        solution_index: usize,
        current_parameters: bool,
    ) -> Result<Option<SocEvaluation>, ModelMismatchError> {
        ensure_model_id(self.model_id, model.id())?;
        ensure_model_id(self.model_id, constraint.model_id())?;
        let Some(point) = self.solution(solution_index) else { return Ok(None) };
        ensure_model_id(self.model_id, point.model_id)?;
        Ok(evaluate_soc_at(point, model, constraint.soc_id(), current_parameters))
    }

    /// Evaluate a symmetric expression matrix at the best solution.
    /// Uses solve-time parameters. Returns `Ok(None)` when there is no solution
    /// or an entry needs a missing primal variable or uncaptured parameter.
    ///
    /// # Errors
    /// Returns a model ownership error for a foreign matrix.
    pub fn value_of_matrix<'a, E: ExprInput<'a>>(
        &self,
        matrix: &SymmetricMatrix<E>,
    ) -> Result<Option<SymmetricMatrix<f64>>, ModelMismatchError> {
        for entry in matrix.upper_triangle() {
            let entry = entry.as_expression();
            ensure_model_id(self.model_id, entry.model_id())?;
        }
        self.best().map_or(Ok(None), |point| point.value_of_matrix(matrix))
    }

    /// Evaluate the best point's matrix using current model parameters.
    ///
    /// # Errors
    /// Returns a model ownership error for any foreign expression or point.
    pub fn value_of_matrix_with_current_parameters<'a, E: ExprInput<'a>>(
        &self,
        matrix: &SymmetricMatrix<E>,
    ) -> Result<Option<SymmetricMatrix<f64>>, ModelMismatchError> {
        for entry in matrix.upper_triangle() {
            let entry = entry.as_expression();
            ensure_model_id(self.model_id, entry.model_id())?;
        }
        self.best().map_or(Ok(None), |point| point.value_of_matrix_with_current_parameters(matrix))
    }

    /// Ordinary PSD multiplier matrix, or `None` when unavailable.
    /// Both objective senses return a cone multiplier Y.
    /// Stationarity uses `sigma*f(x) - <Y,F(x)>`, sigma=1 for
    /// minimization and -1 for maximization.
    ///
    /// # Errors
    /// Returns a model ownership error for a foreign constraint.
    pub fn psd_dual_of(
        &self,
        constraint: PsdConstraintHandle,
    ) -> Result<Option<&SymmetricMatrix<f64>>, ModelMismatchError> {
        ensure_model_id(self.model_id, constraint.model_id())?;
        Ok(self.psd_dual.get(&constraint.psd_id()))
    }

    /// Look up a multiplier in the semantic constraint's coordinates, rejecting
    /// a handle from a different model.
    /// Returns `None` for an alternative lowering without an explicit dual mapping.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `constraint` belongs to another model.
    #[inline]
    pub fn dual_of(
        &self,
        constraint: impl oximo_core::ScalarDualQuery,
    ) -> Result<Option<f64>, ModelMismatchError> {
        let constraint = constraint.scalar_handle();
        ensure_model_id(self.model_id, constraint.model_id())?;
        Ok(self.semantic_multiplier(constraint.id()))
    }

    #[inline]
    pub(crate) fn semantic_multiplier(&self, id: oximo_core::SemanticConstraintId) -> Option<f64> {
        if self.semantic_dual.is_empty() {
            return self.row_multiplier(id);
        }
        self.mapped_semantic_multiplier(id)
    }

    #[cold]
    fn mapped_semantic_multiplier(&self, id: oximo_core::SemanticConstraintId) -> Option<f64> {
        if let Some(value) = self.semantic_dual.get(&id) {
            return *value;
        }
        self.row_multiplier(id)
    }

    #[inline]
    fn row_multiplier(&self, id: oximo_core::SemanticConstraintId) -> Option<f64> {
        match id {
            oximo_core::SemanticConstraintId::Algebraic(id) => self.dual.get(id),
            _ => None,
        }
    }

    /// The dual vector of an explicit standard or rotated cone, or `None`
    /// when the backend did not compute it.
    /// Its components are in declared order. For a standard cone
    /// [`SocDualRef::standard_bound`] is the norm-form bound multiplier.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `constraint` belongs to another model.
    pub fn soc_dual_of<S: oximo_core::SocSet>(
        &self,
        constraint: SocHandleOf<S>,
    ) -> Result<Option<SocDualRef<'_>>, ModelMismatchError> {
        ensure_model_id(self.model_id, constraint.model_id())?;
        Ok(self.soc_dual.get(constraint.soc_id()).and_then(|z| SocDualRef::new(S::KIND, z)))
    }

    /// Look up the best solution's primal value for a specific index of an
    /// [`IndexedVar`].
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `var` belongs to another model.
    pub fn value_of_idx<V>(
        &self,
        var: &IndexedVar<'_, V>,
        key: impl LookupKey,
    ) -> Result<Option<f64>, ModelMismatchError> {
        ensure_model_id(self.model_id, var.model_id())?;
        var.get(key).map_or(Ok(None), |e| self.value_of(e))
    }

    /// Iterate over the best solution's primal values for all entries of an
    /// [`IndexedVar`]. Yields nothing when no solution was found.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `var` or the best solution point does
    /// not belong to this result's model.
    pub fn values_of<'iv, 'a, V>(
        &'iv self,
        var: &'iv IndexedVar<'a, V>,
    ) -> Result<impl Iterator<Item = (IndexKeyRef<'iv>, f64)> + 'iv, ModelMismatchError> {
        ensure_model_id(self.model_id, var.model_id())?;
        if let Some(point) = self.best() {
            ensure_model_id(self.model_id, point.model_id)?;
        }
        let point = self.best();
        Ok(var.iter().filter_map(move |(k, e)| {
            e.var_id().and_then(|id| point.and_then(|solution| solution.value(id))).map(|v| (k, v))
        }))
    }

    /// A human-readable, model-aware summary of this result.
    ///
    /// It lists the solver, model kind and sense, status,
    /// objective and work counters, then every variable's value
    /// (with its reduced cost when the solver returned duals) and every
    /// constraint's dual.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `model` or the best solution point
    /// does not belong to this result's model.
    pub fn report<'a>(
        &'a self,
        model: &'a ModelCore,
    ) -> Result<ModelReport<'a>, ModelMismatchError> {
        ensure_model_id(self.model_id, model.id())?;
        if let Some(point) = self.best() {
            ensure_model_id(self.model_id, point.model_id)?;
        }
        Ok(ModelReport { result: self, model })
    }
}

/// A printable, model-aware summary of a [`SolverResult`]. Created by
/// [`SolverResult::report`].
#[derive(Debug)]
pub struct ModelReport<'a> {
    result: &'a SolverResult,
    model: &'a ModelCore,
}

/// Format a value with up to six decimals, trimming trailing zeros so whole
/// numbers render as `5` rather than `5.000000`.
fn num(x: f64) -> String {
    let s = format!("{x:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "-0" { "0".to_owned() } else { trimmed.to_owned() }
}

impl std::fmt::Display for ModelReport<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let r = self.result;
        let m = self.model;

        writeln!(f, "solution summary")?;
        let solver = match (r.solver_name.as_deref(), r.solver_version.as_deref()) {
            (Some(name), Some(version)) => format!("{name} {version}"),
            (Some(name), None) => name.to_owned(),
            (None, _) => "(unknown)".to_owned(),
        };
        writeln!(f, "  solver     : {solver}")?;
        let objective = m.semantic_objective();

        if let Some(objective) = objective.as_ref() {
            writeln!(f, "  model      : {}  ({})", m.name, objective.sense)?;
        } else {
            writeln!(f, "  model      : {}  (no objective)", m.name)?;
        }
        writeln!(f, "  structure  : {}", m.signature())?;
        writeln!(f, "  termination: {:?}", r.termination)?;
        writeln!(f, "  primal     : {:?}", r.primal_status)?;
        writeln!(f, "  dual       : {:?}", r.dual_status)?;
        if let Some(raw) = r.raw_status.as_deref() {
            writeln!(f, "  raw status : {raw}")?;
        }
        writeln!(f, "  solutions  : {}", r.result_count())?;
        match r.objective() {
            Some(v) => writeln!(f, "  objective  : {}", num(v))?,
            None => writeln!(f, "  objective  : (none)")?,
        }
        if let Some(b) = r.best_bound {
            writeln!(f, "  best bound : {}", num(b))?;
        }
        if let Some(g) = r.gap {
            writeln!(f, "  gap        : {}", num(g))?;
        }
        writeln!(f, "  solve time : {:?}", r.solve_time)?;
        writeln!(f, "  iterations : {}", r.iterations)?;
        if let Some(nodes) = r.node_count {
            writeln!(f, "  nodes      : {nodes}")?;
        }

        // Variables
        let vars = m.resolved_variables();
        writeln!(f, "\nvariables ({})", vars.len())?;
        if let Some(best) = r.best() {
            let width = vars.iter().map(|v| v.name.len()).max().unwrap_or(0);
            let show_rc = !r.reduced_costs.is_empty();
            for v in &vars {
                let val = best.value(v.id).map_or_else(|| "n/a".to_owned(), num);
                match (show_rc, r.reduced_costs.get(v.id)) {
                    (true, Some(rc)) => {
                        writeln!(f, "  {:<width$} = {val}   (reduced cost {})", v.name, num(rc))?;
                    }
                    _ => writeln!(f, "  {:<width$} = {val}", v.name)?,
                }
            }
        } else {
            writeln!(f, "  (no primal solution)")?;
        }

        write_constraint_duals(f, m, r)?;

        if !m.psd_constraints().is_empty() {
            writeln!(f, "\npsd constraints ({})", m.num_psd_constraints())?;
            for (index, constraint) in m.psd_constraints().iter().enumerate() {
                let id = PsdConstraintId(u32::try_from(index).expect("PSD index fits u32"));
                if let Some(matrix) = r.psd_dual.get(&id) {
                    writeln!(
                        f,
                        "  {}  dual (upper triangle) = {:?}",
                        constraint.name,
                        matrix.upper_triangle()
                    )?;
                } else {
                    writeln!(f, "  {}  dual = n/a", constraint.name)?;
                }
            }
        }

        // SOC bound multipliers, only when the solver returned any
        if !r.soc_dual.is_empty() {
            let socs = m.soc_constraints();
            writeln!(f, "\nsoc constraints ({})", socs.len())?;
            let width = socs.iter().map(|s| s.name.len()).max().unwrap_or(0);
            for (i, s) in socs.iter().enumerate() {
                let id = SocConstraintId(u32::try_from(i).expect("soc index fits u32"));
                let dual = r.soc_dual.get(id).and_then(|dual| SocDualRef::new(s.kind(), dual));
                let d = dual.map_or_else(
                    || "n/a".to_owned(),
                    |dual| match dual.head() {
                        oximo_core::SocHead::Standard(bound) => num(bound),
                        oximo_core::SocHead::Rotated(first, second) => {
                            format!("({}, {})", num(first), num(second))
                        }
                    },
                );
                writeln!(f, "  {:<width$}  dual = {d}", s.name)?;
            }
        }

        Ok(())
    }
}

fn write_constraint_duals(
    f: &mut std::fmt::Formatter<'_>,
    m: &ModelCore,
    r: &SolverResult,
) -> std::fmt::Result {
    if !r.dual.is_empty() || !r.semantic_dual.is_empty() {
        let semantic = m.semantic_constraints_ref();
        let cons: Vec<_> = semantic
            .iter()
            .filter(|c| {
                matches!(c.id, oximo_core::SemanticConstraintId::Algebraic(_))
                    || r.semantic_dual.contains_key(&c.id)
            })
            .collect();
        writeln!(f, "\nconstraints ({})", cons.len())?;
        let width = cons.iter().map(|c| c.name.len()).max().unwrap_or(0);

        for c in cons {
            let value = r.semantic_multiplier(c.id);
            let d = value.map_or_else(|| "n/a".to_owned(), num);
            writeln!(f, "  {:<width$}  dual = {d}", c.name)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oximo_core::Model;

    #[test]
    fn empty_result_has_no_solution() {
        let r = SolverResult::default();
        assert_eq!(r.result_count(), 0);
        assert!(r.best().is_none());
        assert!(r.objective().is_none());
        assert!(r.primal().is_none());
        assert!(r.value(VarId(0)).is_none());
        assert!(r.solution(0).is_none());
        assert_eq!(r.dual_status, DualStatus::NoSolution);
        assert!(r.raw_status.is_none());
        assert!(r.solver_version.is_none());
        assert!(r.node_count.is_none());
    }

    #[test]
    fn value_of_evaluates_linear_quadratic_nonlinear_and_parameterized_expressions() {
        use oximo_core::{param, variable};

        let m = Model::untyped("expressions");
        param!(m, p = 2.0);
        variable!(m, x);
        variable!(m, y);
        let primal = [(x.var_id().unwrap(), 3.0), (y.var_id().unwrap(), 4.0)].into_iter().collect();
        let point = SolutionPoint {
            model_id: m.id(),
            primal,
            objective: None,
            parameters: m.arena().parameter_snapshot(),
        };

        assert_eq!(point.value_of(x), Ok(Some(3.0)));
        assert_eq!(point.value_of(2.0 * x + y - 1.0), Ok(Some(9.0)));
        assert_eq!(point.value_of(x.powi(2) + x * y), Ok(Some(21.0)));
        assert_eq!(point.value_of(x.sin()), Ok(Some(3.0_f64.sin())));
        assert_eq!(point.value_of(p * x + y), Ok(Some(10.0)));

        let incomplete = SolutionPoint { model_id: m.id(), ..Default::default() };
        assert!(incomplete.value_of(x + y).unwrap().is_none());
    }

    #[test]
    fn indexed_queries_accept_owned_and_borrowed_keys() {
        use oximo_core::{IndexKey, Set, variable};

        let m = Model::untyped("indexed");
        let cities = Set::strings(["nyc", "a_city_name_longer_than_twenty_three"]);
        variable!(m, flow[c in cities]);

        let primal =
            flow.iter().zip([1.5, 2.5]).map(|((_, e), v)| (e.var_id().unwrap(), v)).collect();
        let point = SolutionPoint {
            model_id: m.id(),
            primal,
            objective: None,
            parameters: m.arena().parameter_snapshot(),
        };
        let result = SolverResult {
            model_id: m.id(),
            primal_status: PrimalStatus::FeasiblePoint,
            solutions: vec![point.clone()],
            ..Default::default()
        };

        let long = String::from("a_city_name_longer_than_twenty_three");
        assert_eq!(point.value_of_idx(&flow, "nyc"), Ok(Some(1.5)));
        assert_eq!(result.value_of_idx(&flow, &long), Ok(Some(2.5)));
        assert_eq!(result.value_of_idx(&flow, IndexKey::from(long.as_str())), Ok(Some(2.5)));
        assert_eq!(result.value_of_idx(&flow, "lax"), Ok(None));

        let collected: Vec<(IndexKey, f64)> =
            result.values_of(&flow).unwrap().map(|(k, v)| (k.into_owned(), v)).collect();
        assert_eq!(collected, [(IndexKey::from("nyc"), 1.5), (IndexKey::from(long.as_str()), 2.5)]);
    }

    #[test]
    fn expression_queries_reject_foreign_models_with_colliding_variable_ids() {
        use oximo_core::variable;

        let source = Model::untyped("source");
        variable!(source, x);
        let foreign = Model::untyped("foreign");
        variable!(foreign, y);
        assert_eq!(x.var_id(), y.var_id());

        let point = SolutionPoint {
            model_id: source.id(),
            primal: [(x.var_id().unwrap(), 4.0)].into_iter().collect(),
            objective: None,
            parameters: source.arena().parameter_snapshot(),
        };
        let result = SolverResult {
            model_id: source.id(),
            primal_status: PrimalStatus::FeasiblePoint,
            solutions: vec![point.clone()],
            ..Default::default()
        };
        let mismatch = ModelMismatchError::new(source.id(), foreign.id());

        assert_eq!(point.value_of(y), Err(mismatch));
        assert_eq!(result.value_of(y), Err(mismatch));
        assert!(matches!(result.report(&foreign), Err(error) if error == mismatch));
        assert_eq!(point.value_of(x), Ok(Some(4.0)));
    }

    #[test]
    fn constraint_queries_reject_foreign_handles_with_colliding_ids() {
        use oximo_core::{constraint, soc_constraint, variable};

        let source = Model::untyped("source");
        variable!(source, x);
        variable!(source, t);
        let source_row = constraint!(source, row, x <= 1.0);
        let source_cone = soc_constraint!(source, cone, [x] <= t);

        let foreign = Model::untyped("foreign");
        variable!(foreign, y);
        variable!(foreign, u);
        let foreign_row = constraint!(foreign, row, y <= 2.0);
        let foreign_cone = soc_constraint!(foreign, cone, [y] <= u);
        assert_eq!(source_row.row_id(), foreign_row.row_id());
        assert_eq!(source_cone.soc_id(), foreign_cone.soc_id());

        let result = SolverResult {
            model_id: source.id(),
            dual: [(source_row.row_id(), 3.0)].into_iter().collect(),
            soc_dual: [(source_cone.soc_id(), [4.0, 0.0])].into_iter().collect(),
            ..Default::default()
        };

        let mismatch = ModelMismatchError::new(source.id(), foreign.id());

        assert_eq!(result.dual_of(foreign_row), Err(mismatch));
        assert_eq!(result.soc_dual_of(foreign_cone), Err(mismatch));
        assert_eq!(result.constraint_evaluation(&source, foreign_row), Err(mismatch));
        assert_eq!(result.soc_evaluation(&source, foreign_cone), Err(mismatch));
        assert_eq!(result.dual_of(source_row), Ok(Some(3.0)));
        let dual = result.soc_dual_of(source_cone).unwrap().expect("SOC dual");
        assert_eq!(dual.as_slice(), [4.0, 0.0].as_slice());
        assert_eq!(dual.standard_bound(), Some(4.0));
    }

    #[test]
    fn algebraic_constraint_evaluations_cover_all_bound_shapes_and_solution_indices() {
        use oximo_core::{constraint, variable};

        let m = Model::untyped("constraint evaluation");
        variable!(m, x);
        let equality = constraint!(m, equality, x == 2.0);
        let lower = constraint!(m, lower, x >= 1.0);
        let upper = constraint!(m, upper, x <= 3.0);
        constraint!(m, ranged, 1.5 <= x <= 2.5);
        let ranged = m.constraint_handle("ranged").unwrap();

        let point = |value| {
            let primal = [(x.var_id().unwrap(), value)].into_iter().collect();
            SolutionPoint {
                model_id: m.id(),
                primal,
                objective: None,
                parameters: m.arena().parameter_snapshot(),
            }
        };
        let result = SolverResult {
            model_id: m.id(),
            primal_status: PrimalStatus::FeasiblePoint,
            solutions: vec![point(2.0), point(4.0)],
            ..Default::default()
        };

        assert_eq!(
            result.constraint_evaluation(&m, equality),
            Ok(Some(ConstraintEvaluation {
                activity: 2.0,
                lower_slack: Some(0.0),
                upper_slack: Some(0.0),
                violation: 0.0,
            }))
        );
        assert_eq!(
            result.constraint_evaluation(&m, lower).unwrap().unwrap().lower_slack,
            Some(1.0)
        );
        assert_eq!(result.constraint_evaluation(&m, lower).unwrap().unwrap().upper_slack, None);
        assert_eq!(result.constraint_evaluation(&m, upper).unwrap().unwrap().lower_slack, None);
        assert_eq!(
            result.constraint_evaluation(&m, upper).unwrap().unwrap().upper_slack,
            Some(1.0)
        );
        assert!(
            result.constraint_evaluation(&m, ranged).unwrap().unwrap().violation.abs()
                < f64::EPSILON
        );
        assert!(
            (result.constraint_evaluation_at(&m, ranged, 1).unwrap().unwrap().violation - 1.5)
                .abs()
                < f64::EPSILON
        );
        assert!(result.constraint_evaluation_at(&m, ranged, 2).unwrap().is_none());
        assert!(m.constraint_handle_from_id(ConstraintId(u32::MAX)).is_none());
    }

    #[test]
    fn soc_evaluation_reports_norm_slack_and_violation() {
        use oximo_core::{soc_constraint, variable};

        let m = Model::untyped("soc evaluation");
        variable!(m, x);
        variable!(m, y);
        variable!(m, t);
        let cone = soc_constraint!(m, cone, [x, y] <= t);
        let point = |x_value, y_value, t_value| {
            let primal = [
                (x.var_id().unwrap(), x_value),
                (y.var_id().unwrap(), y_value),
                (t.var_id().unwrap(), t_value),
            ]
            .into_iter()
            .collect();
            SolutionPoint {
                model_id: m.id(),
                primal,
                objective: None,
                parameters: m.arena().parameter_snapshot(),
            }
        };
        let result = SolverResult {
            model_id: m.id(),
            primal_status: PrimalStatus::FeasiblePoint,
            solutions: vec![point(3.0, 4.0, 6.0), point(3.0, 4.0, 4.0)],
            ..Default::default()
        };

        assert_eq!(
            result.soc_evaluation(&m, cone),
            Ok(Some(SocEvaluation {
                head: oximo_core::SocHead::Standard(6.0),
                norm: 5.0,
                slack: 1.0,
                violation: 0.0
            }))
        );
        assert!(
            (result.soc_evaluation_at(&m, cone, 1).unwrap().unwrap().violation - 1.0).abs()
                < f64::EPSILON
        );
        assert!(result.soc_evaluation_at(&m, cone, 2).unwrap().is_none());
    }

    #[test]
    fn soc_evaluation_avoids_avoidable_overflow_and_underflow() {
        use oximo_core::{soc_constraint, variable};

        let m = Model::untyped("soc scaling");
        variable!(m, x);
        variable!(m, y);
        variable!(m, t);
        let cone = soc_constraint!(m, cone, [x, y] <= t);
        let point = |x_value, y_value, t_value| {
            let primal = [
                (x.var_id().unwrap(), x_value),
                (y.var_id().unwrap(), y_value),
                (t.var_id().unwrap(), t_value),
            ]
            .into_iter()
            .collect();
            SolutionPoint {
                model_id: m.id(),
                primal,
                objective: None,
                parameters: m.arena().parameter_snapshot(),
            }
        };
        let result = SolverResult {
            model_id: m.id(),
            primal_status: PrimalStatus::FeasiblePoint,
            solutions: vec![
                point(1e200, 0.0, 2e200),
                point(1e-200, 0.0, 5e-201),
                point(1e-200, 1e200, 5e199),
                point(0.0, 0.0, 0.0),
            ],
            ..Default::default()
        };
        let evaluation = |index| result.soc_evaluation_at(&m, cone, index).unwrap().unwrap();

        let large = evaluation(0);
        assert_eq!(
            (large.head, large.norm, large.slack, large.violation),
            (oximo_core::SocHead::Standard(2e200), 1e200, 1e200, 0.0)
        );

        let tiny = evaluation(1);
        assert_eq!(
            (tiny.head, tiny.norm, tiny.slack, tiny.violation),
            (oximo_core::SocHead::Standard(5e-201), 1e-200, -5e-201, 5e-201)
        );

        let mixed = evaluation(2);
        assert_eq!(
            (mixed.head, mixed.norm, mixed.slack, mixed.violation),
            (oximo_core::SocHead::Standard(5e199), 1e200, -5e199, 5e199)
        );

        assert_eq!(
            evaluation(3),
            SocEvaluation {
                head: oximo_core::SocHead::Standard(0.0),
                norm: 0.0,
                slack: 0.0,
                violation: 0.0
            }
        );
    }

    #[test]
    fn rotated_soc_evaluation_reports_head_and_standard_rewrite() {
        use oximo_core::{soc_constraint, variable};

        let m = Model::untyped("rotated soc evaluation");
        variable!(m, x);
        variable!(m, u);
        variable!(m, v);
        let cone = soc_constraint!(m, cone, [x] in rotated(u, v));
        assert_eq!(m.rotated_soc_constraint_handle("cone"), Some(cone));
        assert_eq!(m.soc_constraint_handle("cone"), None);

        let point = |x_value: f64, u_value: f64, v_value: f64| SolutionPoint {
            model_id: m.id(),
            primal: [
                (x.var_id().unwrap(), x_value),
                (u.var_id().unwrap(), u_value),
                (v.var_id().unwrap(), v_value),
            ]
            .into_iter()
            .collect(),
            objective: None,
            parameters: m.arena().parameter_snapshot(),
        };

        let result = SolverResult {
            model_id: m.id(),
            primal_status: PrimalStatus::FeasiblePoint,
            // Inside (2 >= 1), on the boundary (2 = 2), and with negative heads.
            solutions: vec![point(1.0, 1.0, 1.0), point(2.0, 1.0, 2.0), point(0.0, -1.0, -1.0)],
            ..Default::default()
        };

        let inside = result.soc_evaluation(&m, cone).unwrap().unwrap();
        assert_eq!(inside.head, oximo_core::SocHead::Rotated(1.0, 1.0));
        assert!(inside.slack > 0.0 && inside.violation == 0.0);

        let boundary = result.soc_evaluation_at(&m, cone, 1).unwrap().unwrap();
        assert!(boundary.slack.abs() < 1e-12, "{boundary:?}");
        assert!((boundary.norm - 2.0).abs() < f64::EPSILON, "{boundary:?}");

        let negative = result.soc_evaluation_at(&m, cone, 2).unwrap().unwrap();
        assert!(negative.violation > 0.0, "{negative:?}");
    }

    #[test]
    fn rotated_soc_slack_stays_finite_for_large_heads() {
        use oximo_core::{soc_constraint, variable};

        let m = Model::untyped("rotated soc scaling");
        variable!(m, x);
        variable!(m, u);
        variable!(m, v);
        let cone = soc_constraint!(m, cone, [x] in rotated(u, v));
        let result = SolverResult {
            model_id: m.id(),
            primal_status: PrimalStatus::FeasiblePoint,
            solutions: vec![SolutionPoint {
                model_id: m.id(),
                primal: [
                    (x.var_id().unwrap(), 0.0),
                    (u.var_id().unwrap(), 1e308),
                    (v.var_id().unwrap(), 1e308),
                ]
                .into_iter()
                .collect(),
                objective: None,
                parameters: m.arena().parameter_snapshot(),
            }],
            ..Default::default()
        };

        let evaluation = result.soc_evaluation(&m, cone).unwrap().unwrap();
        assert!(evaluation.slack.is_finite(), "{evaluation:?}");

        let expected = 2.0 * (1e308 * std::f64::consts::FRAC_1_SQRT_2);
        assert!((evaluation.slack - expected).abs() < 1e295, "{evaluation:?}");
        assert_eq!(evaluation.violation, 0.0);
    }

    #[test]
    fn soc_norm_propagates_nan_components() {
        use oximo_core::{soc_constraint, variable};

        let m = Model::untyped("soc undefined component");
        variable!(m, x);
        variable!(m, t);
        let cone = soc_constraint!(m, cone, [x] <= t);
        let point = SolutionPoint {
            model_id: m.id(),
            primal: [(x.var_id().unwrap(), f64::NAN), (t.var_id().unwrap(), 1.0)]
                .into_iter()
                .collect(),
            objective: None,
            parameters: m.arena().parameter_snapshot(),
        };
        let result = SolverResult {
            model_id: m.id(),
            primal_status: PrimalStatus::FeasiblePoint,
            solutions: vec![point],
            ..Default::default()
        };

        let evaluation = result.soc_evaluation(&m, cone).unwrap().unwrap();
        assert!(evaluation.norm.is_nan());
        assert!(evaluation.slack.is_nan());
    }

    #[test]
    fn soc_norm_preserves_infinities_without_hiding_nan() {
        use oximo_core::{soc_constraint, variable};

        let m = Model::untyped("soc undefined components");
        variable!(m, x);
        variable!(m, y);
        variable!(m, t);
        let cone = soc_constraint!(m, cone, [x, y] <= t);
        let point = |x_value, y_value, t_value| {
            let primal = [
                (x.var_id().unwrap(), x_value),
                (y.var_id().unwrap(), y_value),
                (t.var_id().unwrap(), t_value),
            ]
            .into_iter()
            .collect();
            SolutionPoint {
                model_id: m.id(),
                primal,
                objective: None,
                parameters: m.arena().parameter_snapshot(),
            }
        };
        let result = SolverResult {
            model_id: m.id(),
            primal_status: PrimalStatus::FeasiblePoint,
            solutions: vec![
                point(f64::INFINITY, 1.0, f64::INFINITY),
                point(f64::NAN, f64::INFINITY, 1.0),
            ],
            ..Default::default()
        };

        let infinite = result.soc_evaluation_at(&m, cone, 0).unwrap().unwrap();
        assert_eq!(infinite.norm, f64::INFINITY);

        let undefined = result.soc_evaluation_at(&m, cone, 1).unwrap().unwrap();
        assert!(undefined.norm.is_nan());
    }

    #[test]
    fn best_is_solution_zero() {
        let p0 = [(VarId(0), 1.5)].into_iter().collect();
        let p1 = [(VarId(0), 2.5)].into_iter().collect();
        let r = SolverResult {
            termination: TerminationStatus::Optimal,
            primal_status: PrimalStatus::OptimalPoint,
            solutions: vec![
                SolutionPoint { primal: p0, objective: Some(10.0), ..Default::default() },
                SolutionPoint { primal: p1, objective: Some(9.0), ..Default::default() },
            ],
            ..Default::default()
        };
        assert_eq!(r.result_count(), 2);
        assert_eq!(r.objective(), Some(10.0));
        assert_eq!(r.value(VarId(0)), Some(1.5));
        assert_eq!(r.solution(1).unwrap().value(VarId(0)), Some(2.5));
    }

    #[test]
    fn report_renders_sections() {
        use oximo_core::{constraint, objective, variable};

        let m = Model::untyped("toy");
        variable!(m, x >= 0.0);
        let c = constraint!(m, c, x <= 5.0);
        objective!(m, Max, x);

        let primal = [(x.var_id().unwrap(), 5.0)].into_iter().collect();
        let dual = [(c.row_id(), 1.0)].into_iter().collect();

        let r = SolverResult {
            model_id: m.id(),
            termination: TerminationStatus::Optimal,
            primal_status: PrimalStatus::OptimalPoint,
            solutions: vec![SolutionPoint {
                model_id: m.id(),
                primal,
                objective: Some(5.0),
                parameters: m.arena().parameter_snapshot(),
            }],
            dual,
            solver_name: Some("TestSolver".into()),
            solver_version: Some("1.2.3".into()),
            raw_status: Some("native optimal".into()),
            dual_status: DualStatus::FeasiblePoint,
            node_count: Some(7),
            ..Default::default()
        };

        let out = r.report(&m).unwrap().to_string();
        assert!(out.contains("solver     : TestSolver 1.2.3"), "{out}");
        assert!(out.contains("termination: Optimal"), "{out}");
        assert!(out.contains("primal     : OptimalPoint"), "{out}");
        assert!(out.contains("dual       : FeasiblePoint"), "{out}");
        assert!(out.contains("raw status : native optimal"), "{out}");
        assert!(out.contains("nodes      : 7"), "{out}");
        assert!(out.contains("objective  : 5"), "{out}");
        assert!(out.contains("model      : toy  (maximize)"), "{out}");
        assert!(out.contains("structure  : affine objective"), "{out}");
        assert!(out.contains("x = 5"), "{out}");
        assert!(out.contains("dual = 1"), "{out}");
    }

    #[test]
    fn report_keeps_algebraic_duals_paired_when_skipping_soc_rows() {
        use oximo_core::{constraint, objective, variable};

        let m = Model::untyped("mixed");
        variable!(m, x >= 0.0);
        variable!(m, t >= 0.0);
        let first = constraint!(m, first, x <= 1.0);
        let second = constraint!(m, second, x >= 0.5);
        m.add_soc_constraint("cone", [x], t);
        objective!(m, Min, x);

        let dual = [(first.row_id(), 1.0), (second.row_id(), 2.0)].into_iter().collect();
        let r = SolverResult { model_id: m.id(), dual, ..Default::default() };

        let out = r.report(&m).unwrap().to_string();
        assert!(out.contains("first   dual = 1"), "{out}");
        assert!(out.contains("second  dual = 2"), "{out}");
    }
}
