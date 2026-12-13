//! The compile-time targeted model wrapper.

use std::marker::PhantomData;
use std::ops::Deref;

use oximo_expr::Expr;
use smol_str::SmolStr;

use crate::IntoSymmetricAffineFunction;
use crate::function_set::{
    FunctionDegree, IntoAffineConstraint, IntoAffineFunction, ScalarConstraintInput,
    Set as ConstraintSet, SocHeadInput, SocMember,
};
use crate::target::reformulations::{IndicatorBigM, SosBinary};
use crate::target::{CanApply, CheckedTarget, Supports, Target, Untyped};
use crate::{
    AffineRhs, AnyScalarFunctionData, Constraint, ConstraintHandle, ConstraintId, ExprInput,
    FromIndexKey, IndexedConstraint, IndexedIndicatorConstraint, IndexedRangeConstraint,
    IndexedRangeIndicatorConstraint, IndexedVarBuilder, IndicatorConstraintHandle,
    IndicatorFunctionData, IndicatorSet, Interval, IntoRhs, ModelCore, ObjectiveSet,
    PositiveSemidefiniteCone, PsdConstraintHandle, RangeConstraintHandles,
    RangeIndicatorConstraintHandles, RotatedSecondOrderCone, SecondOrderCone, Set,
    SocConstraintHandle, SosConstraintHandle, SosKind, SymmetricAffineData, VarBuilder,
    VectorAffineData,
};

/// An optimization model whose function-in-set pairs are checked against
/// compile-time [`Target`] `T`.
///
/// [`Model::new`] creates a model for a backend or tuple of backends.
/// Adding an unsupported pair is a compile error.
/// [`Model::untyped`] creates a `Model<Untyped>`, which accepts all 
/// pairs and checks support only when solving.
///
/// ```
/// use oximo_core::prelude::*;
/// use oximo_core::target::Native;
///
/// // A stand-in for a backend declared with `oximo_solver::profile!`.
/// enum AffineOnly {}
/// impl Target for AffineOnly {}
/// impl Supports<ScalarFunctionData<Affine>, LessThan> for AffineOnly {
///     type Route = Native;
/// }
///
/// let model = Model::<AffineOnly>::new("typed");
/// variable!(model, 0.0 <= x <= 1.0);
/// constraint!(model, cap, 2.0 * x <= 1.0);
/// ```
///
/// Adding a pair the target cannot solve is a compile error at the line that
/// adds it:
///
/// ```compile_fail
/// # use oximo_core::prelude::*;
/// # use oximo_core::target::{Native, Target, Supports};
/// # enum AffineOnly {}
/// # impl Target for AffineOnly {}
/// # impl Supports<ScalarFunctionData<Affine>, LessThan> for AffineOnly {
/// #     type Route = Native;
/// # }
/// let model = Model::<AffineOnly>::new("typed");
/// variable!(model, x, Int); // `AffineOnly` cannot solve `SingleVariable`-in-`Integer`
/// ```
///
/// All methods that add or change function-in-set pairs are defined here and
/// require `T: Supports<F, S>`. [`ModelCore`], accessed through [`Deref`],
/// only reads the model, updates parameters and bounds, and activates or
/// deactivates rows. In-place reformulations require support for every pair
/// they emit. [`Model::retarget`] checks existing pairs when changing targets.
pub struct Model<T: Target = Untyped> {
    core: ModelCore,
    target: PhantomData<fn() -> T>,
}

impl Model<Untyped> {
    /// Create an empty model that accepts every pair and defers every support
    /// check to solve time.
    pub fn untyped(name: impl Into<SmolStr>) -> Self {
        Self::from_core(ModelCore::new(name))
    }
}

impl From<ModelCore> for Model<Untyped> {
    fn from(core: ModelCore) -> Self {
        Self::from_core(core)
    }
}

impl<T: Target> Model<T> {
    /// Create an empty model for target `T`, either a backend such as `Highs` or
    /// a tuple of backends that must all support every pair.
    ///
    /// Specify the target when it cannot be inferred, for example
    /// `Model::<Highs>::new("m")`. Use [`Model::untyped`] to defer support
    /// checks until solving.
    pub fn new(name: impl Into<SmolStr>) -> Self {
        Self::from_core(ModelCore::new(name))
    }

    pub(crate) fn from_core(core: ModelCore) -> Self {
        Self { core, target: PhantomData }
    }

    /// Rename the model.
    pub fn rename(&mut self, name: impl Into<SmolStr>) {
        self.core.name = name.into();
    }

    /// The untyped model, for code that accepts any target.
    #[inline]
    pub fn core(&self) -> &ModelCore {
        &self.core
    }

    /// Unwrap the untyped model.
    pub fn into_core(self) -> ModelCore {
        self.core
    }

    /// Forget the target. The result accepts every pair and checks support
    /// when solving.
    pub fn into_untyped(self) -> Model<Untyped> {
        Model::from_core(self.core)
    }

    /// Check the model's pairs against target `U` and return it as `Model<U>`.
    ///
    /// Use this to make an untyped model, such as one read from a file or built
    /// by generic code, compile-time checked for future additions. Pairs supported
    /// through a reformulation route are accepted. Solve-time conditions are
    /// checked when solving.
    ///
    /// Retargeting moves the model. Drop borrowed handles first and look them up
    /// again by name or ID afterwards.
    ///
    /// # Errors
    ///
    /// Returns the unchanged model and a report of unsupported pairs.
    pub fn retarget<U: CheckedTarget>(self) -> Result<Model<U>, RetargetError<T, U::Report>> {
        match U::admission(&self.core) {
            Ok(()) => Ok(Model::from_core(self.core)),
            Err(report) => Err(RetargetError { inner: Box::new((self, report)) }),
        }
    }

    // ---- Variables -------------------------------------------------------

    /// Macro-facing entry point backing `variable!`.
    #[doc(hidden)]
    pub fn __var(&self, name: impl Into<SmolStr>) -> VarBuilder<'_, T> {
        self.core.__untyped_var(name).with_target()
    }

    /// Macro-facing entry point backing indexed `variable!`.
    #[doc(hidden)]
    pub fn __indexed_var<'a, K>(
        &'a self,
        name: impl Into<String>,
        set: &Set<K>,
    ) -> IndexedVarBuilder<'a, K, T> {
        self.core.__untyped_indexed_var(name, set).with_target()
    }

    // ---- Scalar constraints ----------------------------------------------

    /// Register `constraint` under `name`; `T` must support its pair.
    pub fn add_constraint<F, S>(
        &self,
        name: impl Into<SmolStr>,
        constraint: Constraint<F, S>,
    ) -> ConstraintHandle<F::Owned, S>
    where
        S: ConstraintSet,
        F: crate::FunctionInSet<S>,
        T: Supports<F::Owned, S>,
    {
        self.core.__untyped_add_constraint(name, constraint)
    }

    /// Register already lowered constraint IR.
    /// Lowered IR carries no compile-time pair, so only untyped models accept it.
    pub fn add_lowered_constraint<I: crate::function_set::ConstraintIr>(
        &self,
        name: impl Into<SmolStr>,
        ir: I,
    ) -> I::Handle
    where
        T: crate::target::IsUntyped,
    {
        self.core.__untyped_add_lowered_constraint(name, ir)
    }

    #[doc(hidden)]
    pub fn __add_constraint<C: ScalarConstraintInput>(
        &self,
        name: impl Into<SmolStr>,
        c: C,
    ) -> ConstraintHandle<C::Function, C::Set>
    where
        T: Supports<C::Function, C::Set>,
    {
        self.core.__core_add_constraint(name, c)
    }

    #[doc(hidden)]
    pub fn __add_constraint_auto<C: ScalarConstraintInput>(
        &self,
        c: C,
    ) -> ConstraintHandle<C::Function, C::Set>
    where
        T: Supports<C::Function, C::Set>,
    {
        self.core.__untyped_add_constraint_auto(c)
    }

    #[doc(hidden)]
    pub fn __add_constraint_interval<'a>(
        &self,
        name: impl Into<SmolStr>,
        lhs: impl Into<Expr<'a>>,
        lower: f64,
        upper: f64,
    ) -> ConstraintId
    where
        T: Supports<AnyScalarFunctionData, Interval>,
    {
        self.core.__untyped_add_constraint_interval(name, lhs, lower, upper)
    }

    /// Bulk-register constraints; `T` must support their pair.
    pub fn add_constraints<'a, I, C>(&'a self, items: I)
    where
        I: IntoIterator<Item = (SmolStr, C)>,
        C: ScalarConstraintInput,
        T: Supports<C::Function, C::Set>,
    {
        self.core.__untyped_add_constraints(items);
    }

    #[doc(hidden)]
    pub fn __add_range<'a, B1, B2, D: FunctionDegree, E: ExprInput<'a, Degree = D>>(
        &'a self,
        name: &str,
        mid: E,
        lo: B1,
        hi: B2,
    ) -> RangeConstraintHandles
    where
        B1: IntoRhs<'a, D>,
        B2: IntoRhs<'a, D>,
        T: crate::target::SupportsRange<'a, D, B1, B2>,
    {
        self.core.__untyped_add_range(name, mid, lo, hi)
    }

    #[doc(hidden)]
    pub fn __add_range_auto<'a, B1, B2, D: FunctionDegree, E: ExprInput<'a, Degree = D>>(
        &'a self,
        mid: E,
        lo: B1,
        hi: B2,
    ) -> RangeConstraintHandles
    where
        B1: IntoRhs<'a, D>,
        B2: IntoRhs<'a, D>,
        T: crate::target::SupportsRange<'a, D, B1, B2>,
    {
        self.core.__untyped_add_range_auto(mid, lo, hi)
    }

    // ---- Cones -----------------------------------------------------------

    /// Register a `SymmetricAffine`-in-PSD-cone constraint.
    pub fn add_psd_constraint<'a>(
        &'a self,
        name: impl Into<SmolStr>,
        matrix: impl IntoSymmetricAffineFunction<'a>,
    ) -> PsdConstraintHandle
    where
        T: Supports<SymmetricAffineData, PositiveSemidefiniteCone>,
    {
        self.core.__untyped_add_psd_constraint(name, matrix)
    }

    #[doc(hidden)]
    pub fn __add_psd_constraint_auto<'a>(
        &'a self,
        matrix: impl IntoSymmetricAffineFunction<'a>,
    ) -> PsdConstraintHandle
    where
        T: Supports<SymmetricAffineData, PositiveSemidefiniteCone>,
    {
        self.core.__untyped_add_psd_constraint_auto(matrix)
    }

    /// Register `||terms||_2 ≤ bound`, a `VectorAffine`-in-second-order-cone pair.
    pub fn add_soc_constraint<'a, A: IntoAffineFunction<'a>, B: SocMember<'a>>(
        &'a self,
        name: impl Into<SmolStr>,
        terms: impl IntoIterator<Item = A>,
        bound: B,
    ) -> SocConstraintHandle
    where
        T: Supports<VectorAffineData, SecondOrderCone>,
    {
        self.core.__untyped_add_soc_constraint(name, terms, bound)
    }

    /// Register `||terms||_2^2 ≤ 2uv`, a `VectorAffine`-in-rotated-cone pair.
    pub fn add_rotated_soc_constraint<
        'a,
        A: IntoAffineFunction<'a>,
        U: SocMember<'a>,
        V: SocMember<'a>,
    >(
        &'a self,
        name: impl Into<SmolStr>,
        terms: impl IntoIterator<Item = A>,
        u: U,
        v: V,
    ) -> crate::RotatedSocConstraintHandle
    where
        T: Supports<VectorAffineData, RotatedSecondOrderCone>,
    {
        self.core.__untyped_add_rotated_soc_constraint(name, terms, u, v)
    }

    #[doc(hidden)]
    pub fn __add_soc_constraint_head<'a, A: IntoAffineFunction<'a>, B: SocHeadInput<'a>>(
        &'a self,
        name: impl Into<SmolStr>,
        terms: impl IntoIterator<Item = A>,
        head: B,
    ) -> B::Handle
    where
        T: Supports<VectorAffineData, B::Set>,
    {
        self.core.__untyped_add_soc_constraint_head(name, terms, head)
    }

    #[doc(hidden)]
    pub fn __add_soc_constraint_auto<'a, A: IntoAffineFunction<'a>, B: SocHeadInput<'a>>(
        &'a self,
        terms: impl IntoIterator<Item = A>,
        bound: B,
    ) -> B::Handle
    where
        T: Supports<VectorAffineData, B::Set>,
    {
        self.core.__untyped_add_soc_constraint_auto(terms, bound)
    }

    // ---- SOS and indicators ----------------------------------------------

    /// Register an SOS constraint.
    /// Typed [`Sos1`](crate::Sos1) and [`Sos2`](crate::Sos2) require support for
    /// their respective kinds. Runtime [`SosType`](crate::SosType) requires support
    /// for both kinds through `VariableVector`-in-`SpecialOrderedSet`.
    pub fn add_sos_constraint<'a, V: ExprInput<'a>, S: SosKind>(
        &'a self,
        name: impl Into<SmolStr>,
        kind: S,
        members: impl IntoIterator<Item = (V, f64)>,
    ) -> SosConstraintHandle
    where
        T: Supports<crate::VariableVectorData, S::Set>,
    {
        self.core.__untyped_add_sos_constraint(name, kind.sos_type(), members)
    }

    /// Register an SOS constraint with weights `1, 2, ...`; see
    /// [`Self::add_sos_constraint`].
    pub fn add_sos_constraint_auto_weights<'a, V: ExprInput<'a>, S: SosKind>(
        &'a self,
        name: impl Into<SmolStr>,
        kind: S,
        variables: impl IntoIterator<Item = V>,
    ) -> SosConstraintHandle
    where
        T: Supports<crate::VariableVectorData, S::Set>,
    {
        self.core.__untyped_add_sos_constraint_auto_weights(name, kind.sos_type(), variables)
    }

    #[doc(hidden)]
    pub fn __add_sos_constraint_auto<'a, V: ExprInput<'a>, S: SosKind>(
        &'a self,
        kind: S,
        members: impl IntoIterator<Item = (V, f64)>,
    ) -> SosConstraintHandle
    where
        T: Supports<crate::VariableVectorData, S::Set>,
    {
        self.core.__untyped_add_sos_constraint_auto(kind.sos_type(), members)
    }

    #[doc(hidden)]
    pub fn __add_sos_constraint_auto_weights<'a, V: ExprInput<'a>, S: SosKind>(
        &'a self,
        kind: S,
        variables: impl IntoIterator<Item = V>,
    ) -> SosConstraintHandle
    where
        T: Supports<crate::VariableVectorData, S::Set>,
    {
        self.core.__core_add_sos_constraint_auto_weights(kind.sos_type(), variables)
    }

    /// Register `trigger == active_value => consequent`, an
    /// `Indicator`-in-`IndicatorSet` pair.
    pub fn add_indicator_constraint<'a>(
        &'a self,
        name: impl Into<SmolStr>,
        trigger: impl Into<Expr<'a>>,
        active_value: bool,
        consequent: impl IntoAffineConstraint<'a>,
    ) -> IndicatorConstraintHandle
    where
        T: Supports<IndicatorFunctionData, IndicatorSet>,
    {
        self.core.__untyped_add_indicator_constraint(name, trigger, active_value, consequent)
    }

    #[doc(hidden)]
    pub fn __add_indicator_constraint<'a>(
        &'a self,
        name: impl Into<SmolStr>,
        trigger: impl Into<Expr<'a>>,
        active_value: bool,
        consequent: impl IntoAffineConstraint<'a>,
    ) -> IndicatorConstraintHandle
    where
        T: Supports<IndicatorFunctionData, IndicatorSet>,
    {
        self.core.__untyped_add_indicator_constraint(name, trigger, active_value, consequent)
    }

    #[doc(hidden)]
    pub fn __add_indicator_constraint_auto<'a>(
        &'a self,
        trigger: impl Into<Expr<'a>>,
        active_value: bool,
        consequent: impl IntoAffineConstraint<'a>,
    ) -> IndicatorConstraintHandle
    where
        T: Supports<IndicatorFunctionData, IndicatorSet>,
    {
        self.core.__untyped_add_indicator_constraint_auto(trigger, active_value, consequent)
    }

    #[doc(hidden)]
    pub fn __add_indicator_interval<'a>(
        &'a self,
        name: impl Into<SmolStr>,
        trigger: impl Into<Expr<'a>>,
        active_value: bool,
        lhs: impl IntoAffineFunction<'a>,
        lower: f64,
        upper: f64,
    ) -> IndicatorConstraintHandle
    where
        T: Supports<IndicatorFunctionData, IndicatorSet>,
    {
        let lhs = lhs.into_affine_function().expression();
        self.core.__untyped_add_indicator_interval(name, trigger, active_value, lhs, lower, upper)
    }

    #[doc(hidden)]
    pub fn __add_indicator_range<'a, B1: AffineRhs<'a>, B2: AffineRhs<'a>>(
        &'a self,
        name: &str,
        trigger: impl Into<Expr<'a>>,
        active_value: bool,
        mid: impl IntoAffineFunction<'a>,
        lo: B1,
        hi: B2,
    ) -> RangeIndicatorConstraintHandles
    where
        T: Supports<IndicatorFunctionData, IndicatorSet>,
    {
        self.core.__untyped_add_indicator_range(name, trigger, active_value, mid, lo, hi)
    }

    #[doc(hidden)]
    pub fn __add_indicator_range_auto<'a, B1: AffineRhs<'a>, B2: AffineRhs<'a>>(
        &'a self,
        trigger: impl Into<Expr<'a>>,
        active_value: bool,
        mid: impl IntoAffineFunction<'a>,
        lo: B1,
        hi: B2,
    ) -> RangeIndicatorConstraintHandles
    where
        T: Supports<IndicatorFunctionData, IndicatorSet>,
    {
        self.core.__untyped_add_indicator_range_auto(trigger, active_value, mid, lo, hi)
    }

    // ---- Indexed families -------------------------------------------------

    #[doc(hidden)]
    pub fn __add_constraints_over<'a, K, F, C>(
        &'a self,
        name_prefix: &str,
        set: &Set<K>,
        rule: F,
    ) -> IndexedConstraint<K, C::Function, C::Set>
    where
        K: FromIndexKey,
        F: Fn(K) -> C + Send + Sync,
        C: ScalarConstraintInput,
        T: Supports<C::Function, C::Set>,
    {
        self.core.__untyped_add_constraints_over(name_prefix, set, rule)
    }

    #[doc(hidden)]
    pub fn __add_range_constraints_over<
        'a,
        K,
        B1,
        B2,
        F,
        D: FunctionDegree,
        E: ExprInput<'a, Degree = D>,
    >(
        &'a self,
        name: &str,
        set: &Set<K>,
        rule: F,
    ) -> IndexedRangeConstraint<K>
    where
        K: FromIndexKey,
        B1: IntoRhs<'a, D>,
        B2: IntoRhs<'a, D>,
        F: Fn(K) -> (E, B1, B2) + Send + Sync,
        T: crate::target::SupportsRange<'a, D, B1, B2>,
    {
        self.core.__untyped_add_range_constraints_over(name, set, rule)
    }

    #[doc(hidden)]
    pub fn __add_psd_constraints_over<'a, K, M, F>(&'a self, prefix: &str, set: &Set<K>, rule: F)
    where
        K: FromIndexKey,
        M: IntoSymmetricAffineFunction<'a>,
        F: Fn(K) -> M + Send + Sync,
        T: Supports<SymmetricAffineData, PositiveSemidefiniteCone>,
    {
        self.core.__untyped_add_psd_constraints_over(prefix, set, rule);
    }

    #[doc(hidden)]
    pub fn __add_soc_constraints_over<'a, K, I, F, A, B>(
        &'a self,
        name_prefix: &str,
        set: &Set<K>,
        rule: F,
    ) where
        K: FromIndexKey,
        A: IntoAffineFunction<'a>,
        B: SocHeadInput<'a>,
        I: IntoIterator<Item = A>,
        F: Fn(K) -> (I, B) + Send + Sync,
        T: Supports<VectorAffineData, B::Set>,
    {
        self.core.__untyped_add_soc_constraints_over(name_prefix, set, rule);
    }

    #[doc(hidden)]
    pub fn __add_sos_constraints_over<'a, K, I, F, E: ExprInput<'a>, S: SosKind>(
        &'a self,
        name_prefix: &str,
        set: &Set<K>,
        kind: S,
        rule: F,
    ) where
        K: FromIndexKey,
        I: IntoIterator<Item = (E, f64)>,
        F: Fn(K) -> I + Send + Sync,
        T: Supports<crate::VariableVectorData, S::Set>,
    {
        self.core.__untyped_add_sos_constraints_over(name_prefix, set, kind.sos_type(), rule);
    }

    #[doc(hidden)]
    pub fn __add_sos_constraints_over_auto_weights<'a, K, I, F, E: ExprInput<'a>, S: SosKind>(
        &'a self,
        name_prefix: &str,
        set: &Set<K>,
        kind: S,
        rule: F,
    ) where
        K: FromIndexKey,
        I: IntoIterator<Item = E>,
        F: Fn(K) -> I + Send + Sync,
        T: Supports<crate::VariableVectorData, S::Set>,
    {
        self.core.__untyped_add_sos_constraints_over_auto_weights(
            name_prefix,
            set,
            kind.sos_type(),
            rule,
        );
    }

    #[doc(hidden)]
    pub fn __add_indicator_constraints_over<'a, K, F, C, E: ExprInput<'a>>(
        &'a self,
        prefix: &str,
        set: &Set<K>,
        rule: F,
    ) -> IndexedIndicatorConstraint<K>
    where
        K: FromIndexKey,
        F: Fn(K) -> (E, bool, C),
        C: IntoAffineConstraint<'a>,
        T: Supports<IndicatorFunctionData, IndicatorSet>,
    {
        self.core.__untyped_add_indicator_constraints_over(prefix, set, rule)
    }

    #[doc(hidden)]
    pub fn __add_indicator_ranges_over<
        'a,
        K,
        B1,
        B2,
        F,
        G: ExprInput<'a>,
        E: IntoAffineFunction<'a>,
    >(
        &'a self,
        prefix: &str,
        set: &Set<K>,
        rule: F,
    ) -> IndexedRangeIndicatorConstraint<K>
    where
        K: FromIndexKey,
        B1: AffineRhs<'a>,
        B2: AffineRhs<'a>,
        F: Fn(K) -> (G, bool, E, B1, B2),
        T: Supports<IndicatorFunctionData, IndicatorSet>,
    {
        self.core.__untyped_add_indicator_ranges_over(prefix, set, rule)
    }

    // ---- Objective --------------------------------------------------------

    /// Internal entry point for `objective!(m, Feasibility)`.
    /// Marks the model as a feasibility problem and clears any existing objective.
    #[doc(hidden)]
    pub fn __feasibility(&self) {
        self.core.__core_feasibility();
    }

    #[doc(hidden)]
    pub fn __minimize<'a, E>(&'a self, expr: E)
    where
        E: crate::objective::IntoObjectiveExpression<'a>,
        T: Supports<<E::Degree as FunctionDegree>::OwnedRelation, ObjectiveSet>,
    {
        self.core.__core_minimize(expr);
    }

    #[doc(hidden)]
    pub fn __maximize<'a, E>(&'a self, expr: E)
    where
        E: crate::objective::IntoObjectiveExpression<'a>,
        T: Supports<<E::Degree as FunctionDegree>::OwnedRelation, ObjectiveSet>,
    {
        self.core.__core_maximize(expr);
    }

    /// Minimize `function`; `T` must support it as an objective.
    pub fn minimize<F: crate::objective::ObjectiveFunction>(&self, function: F)
    where
        T: Supports<F::Owned, ObjectiveSet>,
    {
        self.core.__untyped_minimize(function);
    }

    /// Maximize `function`; `T` must support it as an objective.
    pub fn maximize<F: crate::objective::ObjectiveFunction>(&self, function: F)
    where
        T: Supports<F::Owned, ObjectiveSet>,
    {
        self.core.__untyped_maximize(function);
    }

    // ---- Updates of registered pairs --------------------------------------

    /// Replace a constraint's function value, keeping its function-in-set pair.
    ///
    /// # Errors
    /// See [`ConstraintUpdateError`](crate::ConstraintUpdateError).
    ///
    /// # Panics
    /// Panics for an unknown handle or an incompatible representation.
    pub fn set_constraint_function<F, S>(
        &self,
        handle: ConstraintHandle<F, S>,
        function: impl crate::Function<Owned = F>,
    ) -> Result<(), crate::ConstraintUpdateError>
    where
        F: crate::SemanticFunction,
        S: ConstraintSet,
        T: Supports<F, S>,
    {
        self.core.untyped_set_constraint_function(handle, function)
    }

    /// Replace a constraint's set value, keeping its function-in-set pair.
    ///
    /// # Errors
    /// See [`ConstraintUpdateError`](crate::ConstraintUpdateError).
    ///
    /// # Panics
    /// Panics for an unknown handle or an incompatible representation.
    pub fn set_constraint_set<F, S>(
        &self,
        handle: ConstraintHandle<F, S>,
        set: S,
    ) -> Result<(), crate::ConstraintUpdateError>
    where
        F: crate::SemanticFunction,
        S: ConstraintSet,
        T: Supports<F, S>,
    {
        self.core.untyped_set_constraint_set(handle, set)
    }

    /// Register a type-erased pair. It carries no compile-time pair, so only
    /// untyped models accept it. Benchmark support only.
    #[cfg(feature = "benchmark-support")]
    #[doc(hidden)]
    pub fn __register_semantic_pair(
        &self,
        name: impl Into<SmolStr>,
        pair: crate::SemanticPair,
    ) -> ConstraintHandle
    where
        T: crate::target::IsUntyped,
    {
        self.core.untyped_register_semantic_pair(name, pair)
    }

    // ---- In-place reformulations -------------------------------------------

    /// Replace every active indicator with Big-M rows after validating the
    /// complete plan. `T` must support the emitted affine rows.
    ///
    /// # Errors
    /// Returns an error without mutating the model if any indicator is invalid.
    pub fn reformulate_indicators(
        &self,
        options: crate::IndicatorReformulationOptions,
    ) -> Result<Vec<crate::IndicatorReformulationArtifacts>, crate::ReformulationError>
    where
        T: CanApply<IndicatorBigM>,
    {
        self.core.untyped_reformulate_indicators(options)
    }

    /// Replace one indicator in place. Returns `None` when it is inactive.
    ///
    /// # Errors
    /// Returns an error before mutation if the selected indicator is invalid.
    pub fn reformulate_indicator_constraint(
        &self,
        id: crate::IndicatorConstraintId,
        options: crate::IndicatorReformulationOptions,
    ) -> Result<Option<crate::IndicatorReformulationArtifacts>, crate::ReformulationError>
    where
        T: CanApply<IndicatorBigM>,
    {
        self.core.untyped_reformulate_indicator_constraint(id, options)
    }

    /// Replace every active SOS constraint with binaries and Big-M rows,
    /// without cloning. `T` must support the emitted pairs.
    ///
    /// # Errors
    /// Returns an error before modifying the model when the fallback Big-M or
    /// a required member bound is invalid.
    pub fn reformulate_sos(
        &self,
        options: crate::SosReformulationOptions,
    ) -> Result<Vec<crate::SosReformulationArtifacts>, crate::ReformulationError>
    where
        T: CanApply<SosBinary>,
    {
        self.core.untyped_reformulate_sos(options)
    }

    /// Replace one SOS constraint in place. Returns `None` when it is inactive.
    ///
    /// # Errors
    /// Returns an error before modifying the model when the ID, fallback
    /// Big-M or a required member bound is invalid.
    pub fn reformulate_sos_constraint(
        &self,
        id: crate::SosConstraintId,
        options: crate::SosReformulationOptions,
    ) -> Result<Option<crate::SosReformulationArtifacts>, crate::ReformulationError>
    where
        T: CanApply<SosBinary>,
    {
        self.core.untyped_reformulate_sos_constraint(id, options)
    }

    /// Independent structural copy that keeps the target, preserving source
    /// identities and symbolic parameter references.
    #[must_use]
    pub fn fork(&self) -> Self {
        Self::from_core(self.core.fork())
    }

    /// Reformulate one indicator constraint into a copy that keeps the target.
    ///
    /// # Errors
    ///
    /// See [`ModelCore::to_reformulated_indicator_constraint_model`].
    pub fn to_reformulated_indicator_constraint_model(
        &self,
        id: crate::IndicatorConstraintId,
        options: crate::IndicatorReformulationOptions,
    ) -> Result<crate::ReformulatedModel<T>, crate::ReformulationError>
    where
        T: CanApply<IndicatorBigM>,
    {
        self.core
            .to_reformulated_indicator_constraint_model(id, options)
            .map(crate::ReformulatedModel::with_target)
    }

    /// Reformulate every active indicator constraint into a copy that keeps
    /// the target.
    ///
    /// # Errors
    ///
    /// See [`ModelCore::to_reformulated_indicator_model`].
    pub fn to_reformulated_indicator_model(
        &self,
        options: crate::IndicatorReformulationOptions,
    ) -> Result<crate::ReformulatedModel<T>, crate::ReformulationError>
    where
        T: CanApply<IndicatorBigM>,
    {
        self.core
            .to_reformulated_indicator_model(options)
            .map(crate::ReformulatedModel::with_target)
    }

    /// Reformulate one SOS constraint into a copy that keeps the target.
    ///
    /// # Errors
    ///
    /// See [`ModelCore::to_reformulated_sos_constraint_model`].
    pub fn to_reformulated_sos_constraint_model(
        &self,
        id: crate::SosConstraintId,
        options: crate::SosReformulationOptions,
    ) -> Result<crate::ReformulatedModel<T>, crate::ReformulationError>
    where
        T: CanApply<SosBinary>,
    {
        self.core
            .to_reformulated_sos_constraint_model(id, options)
            .map(crate::ReformulatedModel::with_target)
    }

    /// Reformulate every active SOS constraint into a copy that keeps the
    /// target.
    ///
    /// # Errors
    ///
    /// See [`ModelCore::to_reformulated_sos_model`].
    pub fn to_reformulated_sos_model(
        &self,
        options: crate::SosReformulationOptions,
    ) -> Result<crate::ReformulatedModel<T>, crate::ReformulationError>
    where
        T: CanApply<SosBinary>,
    {
        self.core.to_reformulated_sos_model(options).map(crate::ReformulatedModel::with_target)
    }
}

/// Generalized disjunctive programming entry points.
///
/// Every GDP reformulation turns Boolean decisions into binary variables, so a
/// typed model needs `SingleVariable`-in-`Binary`. Boolean handles carry the
/// target, so rows and cones added inside a disjunct need the same support as
/// rows added to the model.
#[cfg(feature = "gdp")]
impl<T: Target> Model<T> {
    /// Register a logical decision and its algebraic binary counterpart.
    ///
    /// # Panics
    /// Panics for duplicate GDP names or numeric ID exhaustion.
    pub fn add_boolean(&self, name: impl Into<SmolStr>) -> crate::gdp::BooleanHandle<'_, T>
    where
        T: Supports<crate::SingleVariable, crate::Binary>,
    {
        self.core.__untyped_add_boolean(name).with_target()
    }

    /// Rebind a numeric Boolean ID to this model, keeping the target.
    ///
    /// # Panics
    /// Panics if the ID is not registered on this model.
    pub fn boolean_handle(&self, id: crate::gdp::BooleanId) -> crate::gdp::BooleanHandle<'_, T> {
        self.core.boolean_handle(id).with_target()
    }

    /// Look up a Boolean decision by name, keeping the target.
    pub fn boolean_handle_by_name(&self, name: &str) -> Option<crate::gdp::BooleanHandle<'_, T>> {
        self.core.boolean_handle_by_name(name).map(crate::gdp::BooleanHandle::with_target)
    }

    /// Bind a model-local numeric ID without panicking, keeping the target.
    pub fn boolean_handle_from_id(
        &self,
        id: crate::gdp::BooleanId,
    ) -> Option<crate::gdp::BooleanHandle<'_, T>> {
        self.core.boolean_handle_from_id(id).map(crate::gdp::BooleanHandle::with_target)
    }

    #[doc(hidden)]
    pub fn __gdp_disjunct<'a>(
        &'a self,
        name: impl Into<SmolStr>,
        rule: impl FnOnce(crate::gdp::DisjunctContext<'a, T>),
    ) -> crate::gdp::BooleanHandle<'a, T>
    where
        T: Supports<crate::SingleVariable, crate::Binary>,
    {
        let indicator = self.add_boolean(name);
        rule(indicator.context());
        indicator
    }

    #[doc(hidden)]
    pub fn __gdp_logic(
        &self,
        name: impl Into<SmolStr>,
        expression: impl Into<crate::gdp::LogicalExpr>,
    ) -> crate::gdp::LogicalConstraintHandle
    where
        T: Supports<crate::SingleVariable, crate::Binary>,
    {
        self.core.__untyped_gdp_logic(name, expression)
    }

    #[doc(hidden)]
    pub fn __gdp_disjunction<'a>(
        &'a self,
        name: impl Into<SmolStr>,
        branches: impl IntoIterator<Item = crate::gdp::BooleanHandle<'a, T>>,
        kind: crate::gdp::DisjunctionKind,
    ) -> crate::gdp::DisjunctionHandle
    where
        T: Supports<crate::SingleVariable, crate::Binary>,
    {
        let branches = branches.into_iter().map(crate::gdp::BooleanHandle::untyped);
        self.core.__untyped_gdp_disjunction(name, branches, kind)
    }
}

impl<T: Target> Deref for Model<T> {
    type Target = ModelCore;

    #[inline]
    fn deref(&self) -> &ModelCore {
        &self.core
    }
}

impl<T: Target> AsRef<ModelCore> for Model<T> {
    #[inline]
    fn as_ref(&self) -> &ModelCore {
        &self.core
    }
}

impl<T: Target> std::fmt::Debug for Model<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.core, f)
    }
}

impl<T: Target> std::fmt::Display for Model<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.core, f)
    }
}

/// A model whose pairs its new target does not admit, from [`Model::retarget`].
/// The model is returned unchanged.
pub struct RetargetError<T: Target, R> {
    inner: Box<(Model<T>, R)>,
}

impl<T: Target, R> RetargetError<T, R> {
    /// The pairs the target does not admit.
    #[must_use]
    pub fn report(&self) -> &R {
        &self.inner.1
    }

    /// Recover the model with its original target.
    #[must_use]
    pub fn into_model(self) -> Model<T> {
        self.inner.0
    }
}

impl<T: Target, R: std::fmt::Debug> std::fmt::Debug for RetargetError<T, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RetargetError")
            .field("model", &self.inner.0.name)
            .field("report", &self.inner.1)
            .finish()
    }
}

impl<T: Target, R: std::fmt::Display> std::fmt::Display for RetargetError<T, R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (model, report) = &*self.inner;
        write!(f, "model `{}` cannot be retargeted: {report}", model.name)
    }
}

impl<T: Target, R: std::fmt::Debug + std::fmt::Display> std::error::Error for RetargetError<T, R> {}
