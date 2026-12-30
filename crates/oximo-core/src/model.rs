mod constraints;
mod dependencies;
mod family_names;
mod indexed;
mod lineage;
mod semantic;
mod signature;
mod typed;
mod variables;

#[cfg(feature = "gdp")]
pub(crate) use constraints::PendingSoc;
pub use constraints::{ConstraintRef, ModelConstraints};
pub use dependencies::{ModelParameterSnapshot, ParameterDependencies, ParameterTarget};
pub use indexed::{IndexedVarBuilder, display_index_key};
pub use lineage::ModelPrefix;
pub use semantic::SemanticConstraints;
pub use signature::ModelSignature;
pub use typed::{Model, RetargetError};

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
#[expect(clippy::cast_precision_loss)]
pub mod benchmark_support;

#[cfg(test)]
#[expect(clippy::cast_precision_loss)]
mod tests;

use crate::constraint::{AlgebraicConstraint, ConstraintId};
use crate::error::{Error, Result};
use crate::indicator::{IndicatorConstraint, IndicatorConstraintId};
use crate::objective::{Objective, ObjectiveSense};
use crate::param::Parameter;
use crate::reformulation::{IndicatorReformulationArtifacts, SosReformulationArtifacts};
use crate::shared::{LazySharedCell, SharedCell};
use crate::soc::{SocConstraint, SocConstraintId};
use crate::sos::{SosConstraint, SosConstraintId};
use crate::var::Variable;
use crate::{PsdConstraint, PsdConstraintId};
use oximo_expr::{
    Constant, Degree, EvalError, Expr, ExprArena, ExprArenaCell, ExprArenaSnapshot, ModelId,
    ModelMismatchError,
};
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use smol_str::SmolStr;
#[cfg(feature = "gdp")]
use std::cell::RefCell;
use std::cell::{Cell, Ref};

/// Opaque identity of the registered model data, excluding parameter values.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelUpdateKey {
    model: ModelId,
    name: SmolStr,
    variables: u64,
    var_names: u64,
    semantics: u64,
    alternative_scalar_views: u64,
    inactive_scalar_views: u64,
    constraints: u64,
    semantic_names: u64,
    soc_constraints: u64,
    psd_constraints: u64,
    sos_constraints: u64,
    indicator_constraints: u64,
    sos_reformulations: u64,
    indicator_reformulations: u64,
    semantic_objective: u64,
    objective: u64,
    objective_declared: bool,
}

#[cold]
#[inline(never)]
fn model_mismatch(
    expected: ModelId,
    actual: ModelId,
) -> std::result::Result<(), ModelMismatchError> {
    Err(ModelMismatchError::new(expected, actual))
}

pub(crate) fn arena_key(arena: &ExprArenaCell) -> usize {
    std::ptr::from_ref(arena) as usize
}

fn assert_expr_arena<D: Degree>(expr: &Expr<'_, D>, expected: usize) {
    assert_eq!(arena_key(expr.arena()), expected, "expression belongs to a different model");
}

fn validate_batch_names<'a>(
    existing: impl Fn(&SmolStr) -> bool,
    names: impl IntoIterator<Item = &'a SmolStr>,
    kind: &str,
    count: usize,
) {
    let mut batch = FxHashSet::with_capacity_and_hasher(count, FxBuildHasher);

    for name in names {
        assert!(!existing(name), "{kind} name {name:?} already registered");
        assert!(batch.insert(name), "{kind} name {name:?} occurs more than once");
    }
}

/// The untyped contents of a [`Model`]: the expression arena, variable and
/// parameter registries, constraints, and optional objective.
///
/// Exists only inside `Model<T>`, which dereferences to it. Provides read,
/// query, parameter-setting, and activity methods. Methods that add or rewrite
/// function-in-set pairs, including modeling macros, require `Model<T>` to
/// prevent adding pairs unsupported by its target through `Deref`.
/// Backends operate on `&ModelCore`.
///
/// Uses interior mutability to support builder methods taking `&self`.
/// Registries use `RefCell`, while the expression arena supports synchronized
/// access and isolated worker forks for parallel preparation of large indexed
/// families.
pub struct ModelCore {
    #[cfg(feature = "gdp")]
    pub(crate) gdp: RefCell<crate::gdp::GdpData>,
    pub name: SmolStr,
    pub(crate) arena: ExprArenaCell,
    pub(crate) variables: SharedCell<Vec<Variable>>,
    pub(crate) var_names: SharedCell<family_names::NameIndex>,
    pub(crate) parameters: SharedCell<Vec<Parameter>>,
    lineage: lineage::ModelLineage,
    pub(crate) param_names: SharedCell<family_names::NameIndex>,
    pub(crate) semantics: LazySharedCell<semantic::SemanticRegistry>,
    implicit_scalars: Cell<bool>,
    scalar_declarations: Cell<usize>,
    pub(crate) alternative_scalar_views: LazySharedCell<
        FxHashMap<crate::SemanticConstraintId, crate::semantic::ScalarConstraintView>,
    >,
    pub(crate) inactive_scalar_views:
        LazySharedCell<FxHashMap<ConstraintId, crate::semantic::ScalarConstraintView>>,
    pub(crate) constraints: SharedCell<Vec<AlgebraicConstraint>>,
    pub(crate) semantic_names: SharedCell<semantic::ConstraintNames>,
    pub(crate) soc_constraints: SharedCell<Vec<SocConstraint>>,
    pub(crate) psd_constraints: SharedCell<Vec<PsdConstraint>>,
    pub(crate) sos_constraints: SharedCell<Vec<SosConstraint>>,
    pub(crate) indicator_constraints: SharedCell<Vec<IndicatorConstraint>>,
    pub(crate) sos_reformulations: LazySharedCell<Vec<SosReformulationArtifacts>>,
    pub(crate) indicator_reformulations: LazySharedCell<Vec<IndicatorReformulationArtifacts>>,
    pub(crate) reformulated_sources: LazySharedCell<FxHashSet<crate::SemanticConstraintId>>,
    pub(crate) semantic_objective: LazySharedCell<Option<crate::objective::SemanticObjective>>,
    pub(crate) objective: SharedCell<Option<Objective>>,
    objective_declared: Cell<bool>,
    objective_signature: Cell<Option<semantic::storage::ScalarKind>>,
    cached_signature: Cell<Option<ModelSignature>>,
    cached_signature_parameter_revision: Cell<u64>,
    /// Monotonic counter for auto-naming anonymous constraints registered via
    /// the `constraint!` macro.
    auto_seq: Cell<u32>,
}

impl std::fmt::Debug for ModelCore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("Model");
        debug
            .field("name", &self.name)
            .field("vars", &self.variables.borrow().len())
            .field("params", &self.parameters.borrow().len())
            .field("constraints", &self.constraints.borrow().len())
            .field("soc_constraints", &self.soc_constraints.borrow().len())
            .field("psd_constraints", &self.psd_constraints.borrow().len())
            .field("sos_constraints", &self.sos_constraints.borrow().len())
            .field("indicator_constraints", &self.indicator_constraints.borrow().len())
            .field("has_objective", &self.objective.borrow().is_some())
            .field("feasibility", &self.is_feasibility());

        #[cfg(feature = "gdp")]
        {
            let data = self.gdp.borrow();

            debug
                .field("gdp_booleans", &data.booleans.len())
                .field("gdp_rows", &data.rows.len())
                .field("gdp_disjunctions", &data.disjunctions.len())
                .field("gdp_logical_constraints", &data.logical_constraints.len())
                .field("gdp_pending", &data.has_pending());
        }

        debug.finish()
    }
}

impl ModelCore {
    /// Capture mutations relevant to persistent solver preparation.
    #[doc(hidden)]
    pub fn __update_key(&self) -> ModelUpdateKey {
        ModelUpdateKey {
            model: self.id(),
            name: self.name.clone(),
            variables: self.variables.revision(),
            var_names: self.var_names.revision(),
            semantics: self.semantics.revision(),
            alternative_scalar_views: self.alternative_scalar_views.revision(),
            inactive_scalar_views: self.inactive_scalar_views.revision(),
            constraints: self.constraints.revision(),
            semantic_names: self.semantic_names.revision(),
            soc_constraints: self.soc_constraints.revision(),
            psd_constraints: self.psd_constraints.revision(),
            sos_constraints: self.sos_constraints.revision(),
            indicator_constraints: self.indicator_constraints.revision(),
            sos_reformulations: self.sos_reformulations.revision(),
            indicator_reformulations: self.indicator_reformulations.revision(),
            semantic_objective: self.semantic_objective.revision(),
            objective: self.objective.revision(),
            objective_declared: self.objective_declared.get(),
        }
    }

    /// Whether GDP components still need explicit reformulation.
    #[inline]
    pub fn has_unreformulated_gdp(&self) -> bool {
        #[cfg(feature = "gdp")]
        {
            self.gdp.borrow().has_pending()
        }
        #[cfg(not(feature = "gdp"))]
        {
            false
        }
    }

    /// Reject unresolved conditional modeling components before lowering.
    ///
    /// # Errors
    #[cfg_attr(
        feature = "gdp",
        doc = "Returns [`Error::UnreformulatedGdp`] when a GDP component is pending."
    )]
    #[cfg_attr(not(feature = "gdp"), doc = "Always succeeds when GDP support is disabled.")]
    pub fn ensure_gdp_reformulated(&self) -> Result<()> {
        #[cfg(feature = "gdp")]
        if self.has_unreformulated_gdp() {
            return Err(Error::UnreformulatedGdp);
        }
        Ok(())
    }

    fn assert_expr_belongs<'a, D: Degree>(&self, expr: &Expr<'a, D>) {
        assert_expr_arena(expr, arena_key(&self.arena));
    }

    #[inline]
    pub(crate) fn ensure_model_id(
        &self,
        actual: ModelId,
    ) -> std::result::Result<(), ModelMismatchError> {
        let expected = self.id();

        if actual == expected { Ok(()) } else { model_mismatch(expected, actual) }
    }

    #[inline]
    fn ensure_expr_model<'a, D: Degree>(
        &self,
        expr: &Expr<'a, D>,
    ) -> std::result::Result<(), ModelMismatchError> {
        self.ensure_model_id(expr.model_id())
    }

    /// Share registries until mutation while preserving stable IDs and independent ownership.
    /// All structural-copy paths must use this helper so forks and reformulations
    /// record ancestry for `Model::inherits_from` and result projection.
    pub(crate) fn clone_preserving_ids_with_capacity(
        &self,
        additional_variables: usize,
        additional_constraints: usize,
        additional_expr_nodes: usize,
    ) -> Self {
        let cloned = Self {
            name: self.name.clone(),
            #[cfg(feature = "gdp")]
            gdp: RefCell::new(self.gdp.borrow().clone()),
            arena: ExprArenaCell::new(if additional_expr_nodes == 0 {
                (*self.arena.borrow()).clone()
            } else {
                self.arena.borrow().__clone_with_additional_capacity(additional_expr_nodes)
            }),
            variables: self.variables.clone(),
            var_names: self.var_names.clone(),
            parameters: self.parameters.clone(),
            lineage: self.lineage.forked(self.id(), self.lineage_prefix()),
            param_names: self.param_names.clone(),
            semantics: self.semantics.clone(),
            implicit_scalars: Cell::new(self.implicit_scalars.get()),
            scalar_declarations: Cell::new(self.scalar_declarations.get()),
            alternative_scalar_views: self.alternative_scalar_views.clone(),
            inactive_scalar_views: self.inactive_scalar_views.clone(),
            constraints: self.constraints.clone(),
            semantic_names: self.semantic_names.clone(),
            soc_constraints: self.soc_constraints.clone(),
            psd_constraints: self.psd_constraints.clone(),
            sos_constraints: self.sos_constraints.clone(),
            indicator_constraints: self.indicator_constraints.clone(),
            sos_reformulations: self.sos_reformulations.clone(),
            indicator_reformulations: self.indicator_reformulations.clone(),
            reformulated_sources: self.reformulated_sources.clone(),
            semantic_objective: LazySharedCell::default(),
            objective: SharedCell::new(self.objective.borrow().clone()),
            objective_declared: Cell::new(self.objective_declared.get()),
            objective_signature: Cell::new(self.objective_signature.get()),
            cached_signature: Cell::new(self.cached_signature.get()),
            cached_signature_parameter_revision: Cell::new(
                self.cached_signature_parameter_revision.get(),
            ),
            auto_seq: Cell::new(self.auto_seq.get()),
        };

        if self.objective_signature.get().is_none()
            && let Some(source) =
                self.semantic_objective.borrow().as_deref().and_then(Option::as_ref)
        {
            let mut objective = source.clone();
            objective.function.rebind_model(cloned.id());
            *cloned.semantic_objective.borrow_mut() = Some(objective);
        }

        if cloned.semantics.borrow().as_deref().is_some_and(|s| !s.extensions.is_empty()) {
            cloned.semantics.borrow_mut().rebind_extensions(cloned.id());
        }

        if additional_variables != 0 {
            drop(cloned.variables.borrow_mut_with_capacity(additional_variables));
            cloned.var_names.borrow_mut().reserve(additional_variables);
        }

        if additional_constraints != 0 {
            drop(cloned.constraints.borrow_mut_with_capacity(additional_constraints));
            cloned.semantic_names.borrow_mut().reserve(additional_constraints);
        }

        #[cfg(feature = "gdp")]
        cloned.rebind_gdp_logic_identity();
        cloned
    }

    pub(crate) fn new(name: impl Into<SmolStr>) -> Self {
        Self {
            name: name.into(),
            #[cfg(feature = "gdp")]
            gdp: RefCell::new(crate::gdp::GdpData::default()),
            arena: ExprArenaCell::new(ExprArena::new()),
            variables: SharedCell::new(Vec::new()),
            var_names: SharedCell::new(family_names::NameIndex::default()),
            parameters: SharedCell::new(Vec::new()),
            lineage: lineage::ModelLineage::default(),
            param_names: SharedCell::new(family_names::NameIndex::default()),
            semantics: LazySharedCell::default(),
            implicit_scalars: Cell::new(true),
            scalar_declarations: Cell::new(0),
            alternative_scalar_views: LazySharedCell::default(),
            inactive_scalar_views: LazySharedCell::default(),
            constraints: SharedCell::new(Vec::new()),
            semantic_names: SharedCell::new(semantic::ConstraintNames::default()),
            soc_constraints: SharedCell::new(Vec::new()),
            psd_constraints: SharedCell::new(Vec::new()),
            sos_constraints: SharedCell::new(Vec::new()),
            indicator_constraints: SharedCell::new(Vec::new()),
            sos_reformulations: LazySharedCell::default(),
            indicator_reformulations: LazySharedCell::default(),
            reformulated_sources: LazySharedCell::default(),
            semantic_objective: LazySharedCell::default(),
            objective: SharedCell::new(None),
            objective_declared: Cell::new(false),
            objective_signature: Cell::new(None),
            cached_signature: Cell::new(None),
            cached_signature_parameter_revision: Cell::new(0),
            auto_seq: Cell::new(0),
        }
    }

    /// Stable identity carried by this model's expression handles and results.
    #[inline]
    #[must_use]
    pub const fn id(&self) -> ModelId {
        self.arena.model_id()
    }

    /// Accumulate validated numeric quadratic coefficients and affine products.
    /// Call `build()` to emit an expression and reset the reusable builder.
    pub fn quadratic_builder(&self) -> oximo_expr::QuadraticBuilder<'_> {
        oximo_expr::QuadraticBuilder::new(&self.arena)
    }

    /// Accumulate affine terms incrementally without copying every prefix.
    /// Call `build()` to emit an expression and reset the reusable builder.
    pub fn affine_builder(&self) -> oximo_expr::AffineBuilder<'_> {
        oximo_expr::AffineBuilder::new(&self.arena)
    }

    /// The affine expression `0`, a starting point for `+=`, `-=` or
    /// [`add_term`](oximo_expr::Expr::add_term).
    pub fn affine_zero(&self) -> Expr<'_, oximo_expr::Affine> {
        self.affine_builder().build()
    }

    /// Accumulate original numeric affine terms with compensated summation.
    /// This reduces cancellation error, but cannot prevent rounding already
    /// present in a supplied expression or an overflowed partial sum.
    pub fn compensated_affine_builder(&self) -> oximo_expr::AffineBuilder<'_> {
        oximo_expr::AffineBuilder::new_compensated(&self.arena)
    }

    /// Construct a constant expression for format readers and other adapters.
    #[doc(hidden)]
    pub fn __constant(&self, value: f64) -> Expr<'_, Constant> {
        Expr::constant(&self.arena, value)
    }

    /// Expression-only context captured by modeling macros before entering
    /// indexed callbacks.
    #[doc(hidden)]
    pub fn __sum_context(&self) -> &ExprArenaCell {
        &self.arena
    }

    /// Return an immutable copy-on-write snapshot of the expression arena.
    ///
    /// The snapshot is cheap to create, but it is not live.
    /// Subsequent model mutations (including parameter rebinding) are
    /// not visible through a snapshot that is already held.
    pub fn arena(&self) -> ExprArenaSnapshot<'_> {
        self.arena.borrow()
    }

    /// Render an [`EvalError`] using this model's registered variable/parameter
    /// name instead of the bare numeric id it carries.
    /// Use it when surfacing an evaluation failure to a user.
    #[must_use]
    pub fn describe_eval_error(&self, err: &EvalError) -> String {
        match err {
            EvalError::UnboundVar(v) => {
                let name = crate::var::var_name(&self.variables.borrow(), *v);
                format!("variable {name} has no value bound in the evaluation context")
            }
            EvalError::UnboundParam(p) => {
                let name = self.parameters.borrow().iter().find(|par| par.id == *p).map_or_else(
                    || format!("parameter #{}", p.index()),
                    |par| par.name.to_string(),
                );
                format!("parameter {name} has no value bound in the evaluation context")
            }
        }
    }

    // Objective

    /// Macro-facing entry point backing `objective!(m, Min, ..)`. Not part of the
    /// stable public API.
    #[doc(hidden)]
    pub(crate) fn __core_minimize<'a>(
        &'a self,
        expr: impl crate::objective::IntoObjectiveExpression<'a>,
    ) {
        self.set_objective(expr, ObjectiveSense::Minimize);
    }

    /// Macro-facing entry point backing `objective!(m, Max, ..)`. Not part of the
    /// stable public API.
    #[doc(hidden)]
    pub(crate) fn __core_maximize<'a>(
        &'a self,
        expr: impl crate::objective::IntoObjectiveExpression<'a>,
    ) {
        self.set_objective(expr, ObjectiveSense::Maximize);
    }

    /// Declare the model a feasibility problem (no objective to optimize),
    /// clearing any previously set objective. Backs `Model::__feasibility`.
    pub(crate) fn __core_feasibility(&self) {
        self.objective.assert_mutable();
        self.semantic_objective.clear();
        self.objective_signature.set(None);
        *self.objective.borrow_mut() = None;
        self.objective_declared.set(true);
        self.invalidate_signature();
    }

    fn set_objective<'a, E: crate::objective::IntoObjectiveExpression<'a>>(
        &'a self,
        expr: E,
        sense: ObjectiveSense,
    ) {
        let expr = expr.into_objective_expression(&self.arena);
        self.assert_expr_belongs(&expr);
        let expr_id = expr.publish_id();
        let semantic_function =
            <E::Degree as crate::function_set::FunctionDegree>::relation_function(expr);
        let function =
            crate::FunctionValue::new(crate::Function::semantic_data(&semantic_function));
        self.objective.assert_mutable();
        self.semantic_objective.clear();
        self.objective_signature.set(semantic::storage::ScalarKind::of(&function));
        *self.objective.borrow_mut() = Some(Objective { expr: expr_id, sense });
        self.objective_declared.set(true);
        self.invalidate_signature();
    }

    /// Whether feasibility was declared explicitly via `objective!(m, Feasibility)`,
    /// as opposed to a model that simply has no objective set.
    pub fn is_feasibility(&self) -> bool {
        self.objective_declared.get() && self.objective.borrow().is_none()
    }

    /// Ensure the model has a solve direction declared: either an objective
    /// (`Min`/`Max`) or an explicit feasibility problem.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoObjective`] if neither an objective nor
    /// `objective!(m, Feasibility)` was declared.
    pub fn ensure_objective_declared(&self) -> Result<()> {
        if self.objective_declared.get() { Ok(()) } else { Err(Error::NoObjective) }
    }

    pub fn objective(&self) -> Ref<'_, Option<Objective>> {
        self.objective.borrow()
    }

    /// Try to get a cloned copy of the objective.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoObjective`] if no objective is set on this model.
    pub fn try_objective(&self) -> Result<Objective> {
        self.objective.borrow().clone().ok_or(Error::NoObjective)
    }
}

impl ModelCore {
    /// Inspect the original objective function and direction.
    pub fn semantic_objective(&self) -> Ref<'_, Option<crate::objective::SemanticObjective>> {
        self.semantic_objective.borrow_or_init(|| {
            let kind = self.objective_signature.get()?;
            self.objective.borrow().as_ref().map(|objective| crate::objective::SemanticObjective {
                function: kind.function(self.id(), objective.expr),
                sense: objective.sense,
            })
        })
    }

    #[doc(hidden)]
    pub(crate) fn __untyped_minimize<F: crate::objective::ObjectiveFunction>(&self, function: F) {
        self.set_semantic_objective(function, ObjectiveSense::Minimize);
    }

    #[doc(hidden)]
    pub(crate) fn __untyped_maximize<F: crate::objective::ObjectiveFunction>(&self, function: F) {
        self.set_semantic_objective(function, ObjectiveSense::Maximize);
    }

    fn set_semantic_objective<F: crate::objective::ObjectiveFunction>(
        &self,
        function: F,
        sense: ObjectiveSense,
    ) {
        let function = crate::FunctionValue::new(function.semantic_data());
        assert_eq!(function.model_id(), self.id(), "objective belongs to a different model");
        function.visit_expressions(&mut |root| {
            assert!(
                root.index() < self.arena.borrow().len(),
                "objective contains invalid expression IDs"
            );
        });

        let view = match function.representation() {
            crate::FunctionRepresentationRef::Scalar(expr) => Objective { expr, sense },
            _ => panic!(
                "objective requires a scalar expression representation; opaque registration is deferred"
            ),
        };
        self.objective.assert_mutable();
        let kind = semantic::storage::ScalarKind::of(&function);
        if kind.is_some() {
            self.semantic_objective.clear();
        } else {
            *self.semantic_objective.borrow_mut() =
                Some(crate::objective::SemanticObjective { function, sense });
        }
        self.objective_signature.set(kind);
        *self.objective.borrow_mut() = Some(view);
        self.objective_declared.set(true);
        self.invalidate_signature();
    }
}

impl ModelCore {
    pub(crate) fn constraint_names(&self) -> semantic::NamesRef<'_, ConstraintId> {
        semantic::NamesRef::new(self.semantic_names.borrow())
    }

    pub(crate) fn constraint_names_mut(&self) -> semantic::NamesMut<'_, ConstraintId> {
        semantic::NamesMut::new(self.semantic_names.borrow_mut())
    }

    pub(crate) fn soc_names(&self) -> semantic::NamesRef<'_, SocConstraintId> {
        semantic::NamesRef::new(self.semantic_names.borrow())
    }

    pub(crate) fn soc_names_mut(&self) -> semantic::NamesMut<'_, SocConstraintId> {
        semantic::NamesMut::new(self.semantic_names.borrow_mut())
    }

    pub(crate) fn psd_names(&self) -> semantic::NamesRef<'_, PsdConstraintId> {
        semantic::NamesRef::new(self.semantic_names.borrow())
    }

    pub(crate) fn psd_names_mut(&self) -> semantic::NamesMut<'_, PsdConstraintId> {
        semantic::NamesMut::new(self.semantic_names.borrow_mut())
    }

    pub(crate) fn sos_names(&self) -> semantic::NamesRef<'_, SosConstraintId> {
        semantic::NamesRef::new(self.semantic_names.borrow())
    }

    pub(crate) fn sos_names_mut(&self) -> semantic::NamesMut<'_, SosConstraintId> {
        semantic::NamesMut::new(self.semantic_names.borrow_mut())
    }

    pub(crate) fn indicator_names(&self) -> semantic::NamesRef<'_, IndicatorConstraintId> {
        semantic::NamesRef::new(self.semantic_names.borrow())
    }

    pub(crate) fn indicator_names_mut(&self) -> semantic::NamesMut<'_, IndicatorConstraintId> {
        semantic::NamesMut::new(self.semantic_names.borrow_mut())
    }
}
