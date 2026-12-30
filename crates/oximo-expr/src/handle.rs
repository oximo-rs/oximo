use crate::arena::{Children, ExprArenaCell, ExprId, ExprNode, ModelId, ParamId, UnaryOp, VarId};
use crate::classify::{ExprClass, classify_access_mut};
use crate::degree::PublicationState;
use crate::degree::{
    Affine, Constant, Degree, Dynamic, MulDegree, Nonlinear, ParameterDegree, Quadratic,
    VariableDegree,
};
use crate::degree::{BinaryDegree, PowDegree, UnaryDegree};

/// An arena expression.
pub struct Expr<'a, D: Degree = Dynamic> {
    pub(crate) id: ExprId,
    pub(crate) arena: &'a ExprArenaCell,
    variable_id: VarId,
    has_variable_id: bool,
    pub(crate) owned: bool,
    publication: D::Publication,
    degree: std::marker::PhantomData<D>,
}

/// Reusable identity of one decision variable.
pub type VariableHandle<'a> = Expr<'a, VariableDegree>;
/// Reusable identity of one parameter, retaining its live parameter binding.
pub type ParameterHandle<'a> = Expr<'a, ParameterDegree>;

// Only immutable leaf identities can be implicitly copied. Computed expressions
// retain consuming ownership, including affine and constant expressions.
impl<D: crate::degree::LeafDegree> Copy for Expr<'_, D> {}

#[expect(
    clippy::expl_impl_clone_on_copy,
    reason = "the shared Clone implementation also seals non-Copy computed expressions"
)]
impl<D: Degree> Clone for Expr<'_, D> {
    fn clone(&self) -> Self {
        self.seal();
        Self {
            id: self.id,
            arena: self.arena,
            variable_id: self.variable_id,
            has_variable_id: self.has_variable_id,
            owned: false,
            publication: D::Publication::new(true),
            degree: std::marker::PhantomData,
        }
    }
}
impl<D: Degree> std::fmt::Debug for Expr<'_, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Expr").field("id", &self.id).field("model_id", &self.model_id()).finish()
    }
}

/// An expression classified once into a checked static handle.
#[derive(Clone, Debug)]
pub enum ClassifiedExpr<'a> {
    Affine(Expr<'a, Affine>),
    Quadratic(Expr<'a, Quadratic>),
    Nonlinear(Expr<'a, Nonlinear>),
}
impl<'a> Expr<'a> {
    /// Construct a dynamic handle from a raw arena ID.
    ///
    /// # Panics
    /// Panics if `id` is not a node of `arena`.
    #[track_caller]
    pub fn new(id: ExprId, arena: &'a ExprArenaCell) -> Self {
        arena.seal_checked(id);
        Self::from_id(id, arena)
    }

    #[inline]
    pub fn constant(arena: &'a ExprArenaCell, value: f64) -> Expr<'a, Constant> {
        Expr::from_id(arena.with_mut(|a| a.constant(value)), arena)
    }

    #[inline]
    pub fn from_var(arena: &'a ExprArenaCell, var: VarId) -> VariableHandle<'a> {
        Expr::from_variable_node(arena.with_mut(|a| a.var(var)), var, arena)
    }

    /// Make a symbolic, variable-independent parameter handle.
    #[inline]
    pub fn from_param(arena: &'a ExprArenaCell, param: ParamId) -> ParameterHandle<'a> {
        Expr::from_id(arena.with_mut(|a| a.push(ExprNode::Param(param))), arena)
    }
}
impl<'a> Expr<'a, Affine> {
    /// Construct a handle of a `Linear`, `Const`, or `Var` node without
    /// classifying it. Not part of the stable public API.
    ///
    /// # Panics
    /// Panics if `id` is not a node of `arena`.
    #[doc(hidden)]
    #[track_caller]
    pub fn __from_affine_node(id: ExprId, arena: &'a ExprArenaCell) -> Self {
        arena.seal_checked(id);
        debug_assert!(
            matches!(
                arena.borrow().get(id),
                ExprNode::Linear { .. } | ExprNode::Const(_) | ExprNode::Var(_)
            ),
            "the node is not affine by construction"
        );

        Self::from_id(id, arena)
    }
}
impl<'a> Expr<'a, VariableDegree> {
    /// Construct a leaf while its node and variable identity are already known.
    pub(crate) fn from_variable_node(
        id: ExprId,
        variable: VarId,
        arena: &'a ExprArenaCell,
    ) -> Self {
        let mut result = Self::from_id(id, arena);
        result.variable_id = variable;
        result.has_variable_id = true;
        result
    }

    #[inline]
    pub(crate) fn known_var_id(&self) -> VarId {
        debug_assert!(self.has_variable_id, "variable handles must cache their identity");
        self.variable_id
    }
}
impl<'a, D: Degree> Expr<'a, D> {
    /// Capture an immutable, owned copy of this expression's reachable graph.
    /// Parameter values are supplied separately when evaluating the capture.
    #[must_use]
    pub fn capture(&self) -> crate::CapturedExpr {
        let root = self.publish_id();
        crate::CapturedExpr::new(self.model_id(), &self.arena().borrow(), root)
    }

    #[inline]
    pub(crate) fn from_id(id: ExprId, arena: &'a ExprArenaCell) -> Self {
        Self {
            id,
            arena,
            variable_id: VarId(0),
            has_variable_id: false,
            owned: false,
            publication: D::Publication::new(true),
            degree: std::marker::PhantomData,
        }
    }

    /// Record ownership while the construction guard is already held.
    /// Immutable node kinds never need a later arena access when shared.
    pub(crate) fn build(
        arena: &'a ExprArenaCell,
        construct: impl FnOnce(&mut dyn crate::arena::ArenaAccess) -> ExprId,
    ) -> Self {
        let construction = arena.build_expr(construct);
        Self::from_construction(construction, arena)
    }

    pub(crate) fn from_construction(
        construction: crate::arena::ConstructionResult,
        arena: &'a ExprArenaCell,
    ) -> Self {
        let mut result = Self::from_id(construction.id, arena);
        result.owned = construction.reusable;
        result.publication = D::Publication::new(!construction.reusable);
        result
    }

    pub(crate) fn into_degree<E: Degree>(self) -> Expr<'a, E> {
        Expr {
            id: self.id,
            arena: self.arena,
            variable_id: self.variable_id,
            has_variable_id: self.has_variable_id,
            owned: self.owned,
            publication: E::Publication::new(self.publication.is_published()),
            degree: std::marker::PhantomData,
        }
    }

    /// Consume the handle without publishing an alias or losing unique ownership.
    pub fn into_dynamic(self) -> Expr<'a> {
        self.into_degree()
    }

    /// Consume the handle while widening its static degree.
    pub fn into_nonlinear(self) -> Expr<'a, Nonlinear> {
        self.into_degree()
    }

    /// Check the runtime degree and consume the handle, retaining ownership.
    ///
    /// # Errors
    /// Returns the original expression, including its static degree and ownership,
    /// if it is not affine.
    pub fn into_affine(self) -> Result<Expr<'a, Affine>, Self> {
        let class = self.__class();
        if class == ExprClass::Linear { Ok(self.into_degree()) } else { Err(self) }
    }

    /// Check the runtime degree and consume the handle, retaining ownership.
    ///
    /// # Errors
    /// Returns the original expression, including its static degree and ownership,
    /// if its degree exceeds two.
    pub fn into_quadratic(self) -> Result<Expr<'a, Quadratic>, Self> {
        let class = self.__class();
        if class <= ExprClass::Quadratic { Ok(self.into_degree()) } else { Err(self) }
    }

    /// Classify and consume the handle, retaining unique ownership.
    pub fn into_classified(self) -> ClassifiedExpr<'a> {
        match self.__class() {
            ExprClass::Linear => ClassifiedExpr::Affine(self.into_degree()),
            ExprClass::Quadratic => ClassifiedExpr::Quadratic(self.into_degree()),
            ExprClass::Nonlinear => ClassifiedExpr::Nonlinear(self.into_degree()),
        }
    }

    #[inline]
    pub(crate) fn seal(&self) {
        if self.needs_sealing() {
            self.arena.seal(self.id);
            if let Some(flag) = self.publication.flag() {
                flag.store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// Copy the handle, ownership included, without publishing the node.
    /// Only one of the two may be used afterwards.
    #[inline]
    pub(crate) fn duplicate(&self) -> Self {
        Self {
            id: self.id,
            arena: self.arena,
            variable_id: self.variable_id,
            has_variable_id: self.has_variable_id,
            owned: self.owned,
            publication: D::Publication::new(self.publication.is_published()),
            degree: std::marker::PhantomData,
        }
    }

    pub(crate) fn needs_sealing(&self) -> bool {
        self.owned && !self.publication.is_published()
    }

    pub(crate) fn publication_flag(&self) -> Option<&std::sync::atomic::AtomicBool> {
        self.publication.flag()
    }

    pub(crate) fn seal_in(&self, arena: &mut dyn crate::arena::ArenaAccess) {
        if self.needs_sealing() {
            arena.seal_mut(self.id);
            if let Some(flag) = self.publication.flag() {
                flag.store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// Borrow a classified view without copying nodes or extracting coefficients.
    /// Sharing permanently seals an owned affine or quadratic root. Use
    /// [`Self::into_classified`] when consuming a handle.
    pub fn as_classified(&self) -> ClassifiedExpr<'a> {
        match self.__class() {
            ExprClass::Linear => ClassifiedExpr::Affine(self.clone().into_degree()),
            ExprClass::Quadratic => ClassifiedExpr::Quadratic(self.clone().into_degree()),
            ExprClass::Nonlinear => ClassifiedExpr::Nonlinear(self.clone().into_degree()),
        }
    }

    #[inline]
    /// Borrowed dynamic view that seals unique roots.
    /// Use [`Self::into_dynamic`] when consuming a handle.
    pub fn as_dynamic(&self) -> Expr<'a> {
        self.clone().into_degree()
    }

    /// Borrowed nonlinear view. Use [`Self::into_nonlinear`] to consume a handle.
    pub fn as_nonlinear(&self) -> Expr<'a, Nonlinear> {
        self.clone().into_degree()
    }

    /// Return a stable node identity, publishing the root before returning it.
    /// Publication permanently disables in-place reuse of this root.
    #[inline]
    pub fn id(&self) -> ExprId {
        self.publish_id()
    }

    /// Read the current transient node identity without publishing it.
    /// The ID may stop naming this expression after consuming arithmetic.
    #[cfg(test)]
    #[inline]
    pub(crate) fn transient_id(&self) -> ExprId {
        self.id
    }

    /// Publish a stable node identity, permanently disabling in-place reuse.
    ///
    /// Concurrent calls are safe; publication is idempotent.
    #[inline]
    pub fn publish_id(&self) -> ExprId {
        self.seal();
        self.id
    }

    /// Consume this handle and publish its stable node identity.
    #[inline]
    pub fn into_id(self) -> ExprId {
        if self.needs_sealing() {
            self.arena.seal(self.id);
        }
        self.id
    }

    pub fn arena(&self) -> &'a ExprArenaCell {
        self.arena
    }

    /// Compact affine arithmetic once before repeated evaluation or extraction.
    /// Numeric input becomes a `Linear` node or a constant, while parameter-dependent
    /// terms remain symbolic and observe later rebinding.
    ///
    /// Like [`crate::AffineBuilder`], compaction can regroup floating-point
    /// coefficients. Call this after construction.
    pub fn compact(&self) -> Expr<'a, Affine>
    where
        D: crate::degree::AddDegree<Affine, Output = Affine>,
    {
        if self.has_variable_id {
            return self.clone().into_degree();
        }
        self.seal();
        if self.arena.with_ref(|arena| {
            matches!(
                arena.get(self.id),
                ExprNode::Const(_) | ExprNode::Var(_) | ExprNode::Linear { .. }
            )
        }) {
            return self.clone().into_degree();
        }
        let mut builder = crate::AffineBuilder::with_capacities(self.arena, 1, 0);
        builder.add_term(1.0, self);
        builder.finish()
    }

    /// Square with a statically determined degree.
    /// Compound affine factors stay factored to preserve nonlinear domains and
    /// evaluation order. Use [`crate::QuadraticBuilder`] for explicit expansion.
    pub fn square(&self) -> Expr<'a, <D as MulDegree<D>>::Output>
    where
        D: MulDegree<D>,
    {
        self * self
    }

    /// Preserve the multiplication for evaluation instead of eagerly expanding
    /// numeric affine factors.
    /// Compound affine squares already retain their factors automatically.
    /// Use this to retain factors for other products as well.
    pub fn mul_factored<E: ExprInput<'a>>(
        &self,
        rhs: E,
    ) -> Expr<'a, <D as MulDegree<E::Degree>>::Output>
    where
        D: MulDegree<E::Degree>,
    {
        let rhs = rhs.as_expression();
        self.assert_same_arena(rhs);
        let id = self.arena.with_mut(|arena| {
            self.seal_in(arena);
            rhs.seal_in(arena);
            arena.push(ExprNode::Mul([self.id, rhs.id].into_iter().collect()))
        });
        Expr::from_id(id, self.arena)
    }

    /// Square without expanding the factors, preserving their evaluation order.
    pub fn square_factored(&self) -> Expr<'a, <D as MulDegree<D>>::Output>
    where
        D: MulDegree<D>,
    {
        self.mul_factored(self)
    }

    /// Borrow a checked affine view, sealing unique roots when successful.
    /// Use [`Self::into_affine`] when consuming a handle.
    ///
    /// # Errors
    /// Returns the actual expression class if it is not affine.
    pub fn as_affine(&self) -> Result<Expr<'a, Affine>, ExprClass> {
        let class = self.__class();
        if class == ExprClass::Linear { Ok(self.clone().into_degree()) } else { Err(class) }
    }

    /// Borrow a checked view of polynomial degree at most two, sealing unique
    /// roots when successful. Use [`Self::into_quadratic`] when consuming a handle.
    ///
    /// # Errors
    /// Returns the actual expression class for a nonlinear expression.
    pub fn as_quadratic(&self) -> Result<Expr<'a, Quadratic>, ExprClass> {
        let class = self.__class();
        if class <= ExprClass::Quadratic { Ok(self.clone().into_degree()) } else { Err(class) }
    }

    /// Identity of the model/expression arena that created this handle.
    #[inline]
    #[must_use]
    pub fn model_id(&self) -> ModelId {
        self.arena.model_id()
    }

    #[inline]
    pub(crate) fn assert_same_arena<E: Degree>(&self, other: &Expr<'a, E>) {
        assert!(std::ptr::eq(self.arena, other.arena), "expressions belong to different arenas");
    }

    /// If this handle is a bare variable, return its [`VarId`].
    /// `None` for compound expressions (sums, products, constants, ...).
    pub fn var_id(&self) -> Option<VarId> {
        if let Some(variable) = self.cached_var_id() {
            return Some(variable);
        }
        self.arena.with_ref(|arena| match arena.get(self.id) {
            ExprNode::Var(id) => Some(*id),
            _ => None,
        })
    }

    #[inline]
    pub(crate) fn cached_var_id(&self) -> Option<VarId> {
        self.has_variable_id.then_some(self.variable_id)
    }

    /// If this handle is a bare parameter, return its [`ParamId`].
    /// `None` for compound expressions.
    pub fn param_id(&self) -> Option<ParamId> {
        self.arena.with_ref(|arena| match arena.get(self.id) {
            ExprNode::Param(id) => Some(*id),
            _ => None,
        })
    }

    /// Re-bind the parameter this handle references to `value`. Takes effect on
    /// the next extraction/evaluation, which read the value straight from the
    /// arena.
    ///
    /// # Errors
    /// Rejects composed handles, non-finite values, unknown or locked parameters,
    /// and assignments that invert a dependent variable's bounds.
    pub fn set_param_value(&self, value: f64) -> Result<(), crate::ModelError> {
        let id = self.param_id().ok_or(crate::ModelError::InvalidHandle("parameter"))?;
        self.arena.borrow_mut().set_param_value(id, value)
    }

    pub fn pow<E: ExprInput<'a>>(&self, exponent: E) -> Expr<'a> {
        let exponent = exponent.as_expression();
        self.assert_same_arena(exponent);
        self.seal();
        exponent.seal();
        Expr::build(self.arena, |arena| crate::linear::pow_into(arena, self.id, exponent.id))
    }

    pub fn powi(&self, n: i32) -> Expr<'a, PowDegree<D>> {
        self.powf(f64::from(n)).into_degree()
    }

    #[expect(
        clippy::float_cmp,
        reason = "quadratic specialization requires an exact exponent of two"
    )]
    pub fn powf(&self, n: f64) -> Expr<'a> {
        self.seal();
        Expr::build(self.arena, |arena| {
            if n == 2.0
                && let Some(id) = crate::quadratic_builder::product_small(arena, self.id, self.id)
            {
                return id;
            }
            let exponent = arena.constant(n);
            crate::linear::pow_into(arena, self.id, exponent)
        })
    }

    fn unary(&self, op: UnaryOp) -> Expr<'a, UnaryDegree<D>> {
        let id = self.arena.with_mut(|arena| {
            self.seal_in(arena);
            arena.push_immutable(ExprNode::Unary(op, self.id))
        });
        Expr::from_id(id, self.arena)
    }

    /// Unary negation as an explicit expression node.
    /// The `-expr` operator keeps its affine fast path.
    /// Use this method when the public [`UnaryOp`] node is required.
    pub fn neg(&self) -> Expr<'a, D::Computed> {
        let id = self.arena.with_mut(|arena| {
            self.seal_in(arena);
            arena.push(ExprNode::Unary(UnaryOp::Neg, self.id))
        });
        Expr::from_id(id, self.arena)
    }

    pub fn abs(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Abs)
    }

    pub fn sqrt(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Sqrt)
    }

    pub fn cbrt(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Cbrt)
    }

    pub fn exp(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Exp)
    }

    pub fn exp2(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Exp2)
    }

    pub fn expm1(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Expm1)
    }

    /// Alias for [`Expr::expm1`], matching Rust's `f64::exp_m1` spelling.
    pub fn exp_m1(&self) -> Expr<'a, UnaryDegree<D>> {
        self.expm1()
    }

    pub fn log(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Log)
    }

    /// Alias for [`Expr::log`], matching Rust's `f64::ln` spelling.
    pub fn ln(&self) -> Expr<'a, UnaryDegree<D>> {
        self.log()
    }

    pub fn log2(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Log2)
    }

    pub fn log10(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Log10)
    }

    pub fn log1p(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Log1p)
    }

    /// Alias for [`Expr::log1p`], matching Rust's `f64::ln_1p` spelling.
    pub fn ln_1p(&self) -> Expr<'a, UnaryDegree<D>> {
        self.log1p()
    }

    pub fn sin(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Sin)
    }

    pub fn cos(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Cos)
    }

    pub fn tan(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Tan)
    }

    pub fn asin(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Asin)
    }

    pub fn acos(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Acos)
    }

    pub fn atan(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Atan)
    }

    pub fn sinh(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Sinh)
    }

    pub fn cosh(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Cosh)
    }

    pub fn tanh(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Tanh)
    }

    pub fn asinh(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Asinh)
    }

    pub fn acosh(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Acosh)
    }

    pub fn atanh(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Atanh)
    }

    /// Largest integer not greater than the expression.
    pub fn floor(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Floor)
    }

    /// Smallest integer not less than the expression.
    pub fn ceil(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Ceil)
    }

    /// Integer part, rounding toward zero.
    pub fn trunc(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Trunc)
    }

    /// Nearest integer, rounding halves away from zero (Rust's `f64::round`).
    pub fn round(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Round)
    }

    /// Fractional part `x - trunc(x)`, which has the sign of `x`
    /// (Rust's `f64::fract`).
    pub fn fract(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Fract)
    }

    /// Entropy `-x ln(x)` for `x >= 0`, with `entropy(0) = 0`.
    pub fn entropy(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::Entropy)
    }

    /// Standard normal cumulative distribution function `phi(x)`.
    pub fn norm_cdf(&self) -> Expr<'a, UnaryDegree<D>> {
        self.unary(UnaryOp::NormCdf)
    }

    /// Signed power `sign(x) |x|^p`.
    ///
    /// # Panics
    /// Panics unless `p` is finite and positive.
    pub fn signpow(&self, p: f64) -> Expr<'a, UnaryDegree<D>> {
        assert!(p.is_finite() && p > 0.0, "signpow exponent must be finite and positive, got {p}");
        let id = self.arena.with_mut(|arena| {
            self.seal_in(arena);
            let exponent = arena.constant(p);
            arena.push_immutable(ExprNode::Binary(crate::BinaryOp::SignPow, self.id, exponent))
        });
        Expr::from_id(id, self.arena)
    }

    /// Cross-entropy `x ln((x + Z) / (y + Z))` with `Z =` [`crate::CENTROPY_Z`],
    /// which is `0` at `x = 0`.
    pub fn centropy<E: ExprInput<'a>>(&self, y: E) -> Expr<'a, BinaryDegree<D, E::Degree>> {
        self.binary(crate::BinaryOp::CEntropy, y.as_expression())
    }

    /// Truncated remainder `x - c trunc(x / c)`, the same as the `%` operator.
    pub fn modulo<E: ExprInput<'a>>(&self, divisor: E) -> Expr<'a, BinaryDegree<D, E::Degree>> {
        self.binary(crate::BinaryOp::Rem, divisor.as_expression())
    }

    fn binary<E: Degree>(
        &self,
        op: crate::BinaryOp,
        other: &Expr<'a, E>,
    ) -> Expr<'a, BinaryDegree<D, E>> {
        self.assert_same_arena(other);
        let id = self.arena.with_mut(|arena| {
            self.seal_in(arena);
            other.seal_in(arena);
            arena.push_immutable(ExprNode::Binary(op, self.id, other.id))
        });

        Expr::from_id(id, self.arena)
    }

    pub(crate) fn binary_scalar(
        &self,
        op: crate::BinaryOp,
        value: f64,
    ) -> Expr<'a, UnaryDegree<D>> {
        let id = self.arena.with_mut(|arena| {
            self.seal_in(arena);
            let constant = arena.constant(value);
            arena.push_immutable(ExprNode::Binary(op, self.id, constant))
        });

        Expr::from_id(id, self.arena)
    }

    /// Two-argument arctangent in Rust's `y.atan2(x)` argument order.
    pub fn atan2<E: ExprInput<'a>>(&self, x: E) -> Expr<'a, BinaryDegree<D, E::Degree>> {
        let x = x.as_expression();
        self.assert_same_arena(x);
        let id = self.arena.with_mut(|arena| arena.push(ExprNode::Atan2(self.id, x.id)));
        Expr::from_id(id, self.arena)
    }

    fn extrema<E: ExprInput<'a>>(
        &self,
        other: E,
        kind: crate::ops::Extremum,
    ) -> Expr<'a, BinaryDegree<D, E::Degree>> {
        use crate::ops::matching_children;

        let other = other.as_expression();
        self.assert_same_arena(other);
        let id = self.arena.with_mut(|arena| {
            let mut children = Children::new();
            if let Some(existing) = matching_children(arena.get(self.id), kind) {
                children.extend_from_slice(existing);
            } else {
                children.push(self.id);
            }
            if let Some(existing) = matching_children(arena.get(other.id), kind) {
                children.extend_from_slice(existing);
            } else {
                children.push(other.id);
            }
            arena.push(kind.node(children))
        });
        Expr::from_id(id, self.arena)
    }

    /// Pairwise minimum, flattening nested minima into deterministic n-ary nodes.
    ///
    /// # Panics
    ///
    /// Panics if the operands belong to different expression arenas.
    pub fn min<E: ExprInput<'a>>(&self, other: E) -> Expr<'a, BinaryDegree<D, E::Degree>> {
        self.extrema(other, crate::ops::Extremum::Min)
    }

    /// Pairwise maximum, flattening nested maxima into deterministic n-ary nodes.
    ///
    /// # Panics
    ///
    /// Panics if the operands belong to different expression arenas.
    pub fn max<E: ExprInput<'a>>(&self, other: E) -> Expr<'a, BinaryDegree<D, E::Degree>> {
        self.extrema(other, crate::ops::Extremum::Max)
    }

    #[doc(hidden)]
    pub fn __class(&self) -> ExprClass {
        if self.has_variable_id {
            return ExprClass::Linear;
        }
        self.arena.with_mut(|arena| classify_access_mut(arena, self.id))
    }
}

impl<'a> From<Expr<'a, Constant>> for Expr<'a> {
    fn from(e: Expr<'a, Constant>) -> Self {
        e.into_dynamic()
    }
}

impl<'a> From<Expr<'a, Affine>> for Expr<'a> {
    fn from(e: Expr<'a, Affine>) -> Self {
        e.into_dynamic()
    }
}

impl<'a> From<Expr<'a, Quadratic>> for Expr<'a> {
    fn from(e: Expr<'a, Quadratic>) -> Self {
        e.into_dynamic()
    }
}

impl<'a> From<Expr<'a, Nonlinear>> for Expr<'a> {
    fn from(e: Expr<'a, Nonlinear>) -> Self {
        e.into_dynamic()
    }
}

impl<'a> From<Expr<'a, Constant>> for Expr<'a, Affine> {
    fn from(e: Expr<'a, Constant>) -> Self {
        e.into_degree()
    }
}

impl<'a> From<Expr<'a, Affine>> for Expr<'a, Quadratic> {
    fn from(e: Expr<'a, Affine>) -> Self {
        e.into_degree()
    }
}
impl<'a> From<Expr<'a, Constant>> for Expr<'a, Quadratic> {
    fn from(e: Expr<'a, Constant>) -> Self {
        e.into_degree()
    }
}
#[cfg(test)]
mod tests {
    use super::{ClassifiedExpr, Expr};
    use crate::arena::{ExprArena, ExprArenaCell, VarId};
    use crate::{Dynamic, ExprClass, Nonlinear, Quadratic, evaluate};

    #[test]
    fn transient_identity_is_unpublished_and_public_identity_is_stable() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let expression = x * x;
        let root = expression.transient_id();
        arena.reset_access_count();
        for _ in 0..100 {
            assert_eq!(expression.transient_id(), root);
        }
        assert_eq!(arena.access_count(), 0);

        assert_eq!(expression.id(), root);
        assert_eq!(arena.access_count(), 1);
        arena.reset_access_count();
        assert_eq!(expression.id(), root);
        assert_eq!(arena.access_count(), 0);

        arena.with_ref(|arena| {
            let _ = arena.get(root);
        });
        let result = expression + x;
        assert_ne!(result.id(), root);
        assert_eq!(evaluate(&arena.borrow(), root, &&[3.0][..]).unwrap(), 9.0);
    }

    #[test]
    fn owned_coefficient_copies_do_not_publish_the_source() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let expression = x * x;
        let root = expression.transient_id();
        let terms = {
            let guard = arena.borrow_mut();
            crate::extract_quadratic(&guard, root).unwrap()
        };
        let result = expression + x;
        assert_eq!(result.id(), root);
        assert_eq!(terms.linear(), []);
        assert_eq!(terms.quadratic(), [(VarId(0), VarId(0), 1.0)]);
        assert_eq!(evaluate(&arena.borrow(), root, &&[3.0][..]).unwrap(), 12.0);
    }

    #[test]
    fn publication_is_cached_across_queries_clones_and_degree_conversions() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let expression = x * x;
        arena.reset_access_count();
        let published = expression.publish_id();
        assert_eq!(arena.access_count(), 1);

        for _ in 0..100 {
            assert_eq!(expression.publish_id(), published);
            let _ = expression.clone();
        }
        let expression = expression.into_dynamic().into_nonlinear();
        assert_eq!(expression.publish_id(), published);
        assert_eq!(arena.access_count(), 1);

        let result = expression + x;
        assert_ne!(result.id(), published);
        assert_eq!(evaluate(&arena.borrow(), published, &&[3.0][..]).unwrap(), 9.0);

        let stable = result.into_id();
        assert_eq!(evaluate(&arena.borrow(), stable, &&[3.0][..]).unwrap(), 12.0);
    }

    #[test]
    fn borrowed_arithmetic_caches_publication_under_the_construction_lock() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let expression = x * x;
        let _ = &expression + x;
        arena.reset_access_count();
        let root = expression.publish_id();
        let _ = expression.clone();
        assert_eq!(arena.access_count(), 0);

        let result = expression + x;
        assert_ne!(result.id(), root);
    }

    #[test]
    fn borrowed_node_constructors_cache_publication() {
        for constructor in 0..3 {
            let arena = ExprArenaCell::new(ExprArena::new());
            let x = Expr::from_var(&arena, VarId(0));
            let expression = x * x;
            match constructor {
                0 => {
                    let _ = expression.mul_factored(x);
                }
                1 => {
                    let _ = expression.neg();
                }
                _ => {
                    let _ = expression.sin();
                }
            }
            arena.reset_access_count();
            expression.publish_id();
            assert_eq!(arena.access_count(), 0);
        }
    }

    #[test]
    fn publication_cache_keeps_handle_sizes_and_thread_traits() {
        type PreviousFields<'a> = (&'a ExprArenaCell, crate::ExprId, crate::ModelId, bool);
        assert_eq!(std::mem::size_of::<Expr<'_>>(), std::mem::size_of::<PreviousFields<'_>>());
        assert_eq!(
            std::mem::size_of::<crate::VariableHandle<'_>>(),
            std::mem::size_of::<PreviousFields<'_>>()
        );

        fn thread_safe<T: Send + Sync>() {}
        thread_safe::<Expr<'_, Dynamic>>();
        thread_safe::<crate::VariableHandle<'_>>();
    }

    #[test]
    fn publication_can_be_shared_across_threads_without_changing_the_expression() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let expression = x * x;
        let root = expression.transient_id();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..128 {
                        assert_eq!(expression.publish_id(), root);
                    }
                });
            }
        });
        arena.reset_access_count();
        expression.publish_id();
        assert_eq!(arena.access_count(), 0);

        let result = expression + x;
        assert_ne!(result.id(), root);
        assert_eq!(evaluate(&arena.borrow(), root, &&[3.0][..]).unwrap(), 9.0);
    }

    #[test]
    fn variable_identity_survives_cloning_and_degree_conversions_without_arena_reads() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let _ = Expr::constant(&arena, 2.0);
        let variable = Expr::from_var(&arena, VarId(42));
        assert_ne!(variable.id.0, 42, "expression and variable IDs must be distinguished");

        arena.reset_access_count();
        let dynamic = variable.into_dynamic();
        let views = [
            dynamic.clone(),
            variable.compact().into_dynamic(),
            dynamic.as_affine().unwrap().compact().into_dynamic(),
            variable.as_dynamic(),
            variable.as_nonlinear().into_dynamic(),
            variable.into_nonlinear().into_dynamic(),
            variable.as_affine().unwrap().into_dynamic(),
            variable.as_quadratic().unwrap().into_dynamic(),
            variable.into_affine().unwrap().into_dynamic(),
            variable.into_quadratic().unwrap().into_dynamic(),
            dynamic.clone().into_affine().unwrap().into_dynamic(),
            dynamic.clone().into_quadratic().unwrap().into_dynamic(),
        ];

        let ClassifiedExpr::Affine(classified) = variable.as_classified() else {
            panic!("variable must be affine");
        };

        let ClassifiedExpr::Affine(consumed) = dynamic.clone().into_classified() else {
            panic!("variable must be affine");
        };

        for view in
            views.iter().chain([&dynamic, &classified.into_dynamic(), &consumed.into_dynamic()])
        {
            assert_eq!(view.__class(), ExprClass::Linear);
            assert_eq!(view.var_id(), Some(VarId(42)));
            assert_eq!(view.model_id(), arena.model_id());
        }
        assert_eq!(arena.access_count(), 0);
    }

    #[test]
    fn scalar_and_bulk_guard_constructors_cache_the_actual_variable_ids() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let (scalar, family) = {
            let mut guard = arena.borrow_mut();
            guard.constant(1.0);
            let scalar = guard.var_expr(VarId(9));
            let family: Vec<_> = guard.__extend_vars(20..23).collect();
            (scalar, family)
        };
        arena.reset_access_count();
        assert_eq!(scalar.var_id(), Some(VarId(9)));

        for (offset, variable) in family.iter().enumerate() {
            assert_eq!(variable.var_id(), Some(VarId(u32::try_from(20 + offset).unwrap())));
        }
        assert_eq!(arena.access_count(), 0);
    }

    #[test]
    fn computed_handles_do_not_inherit_a_variables_cached_identity() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variable = Expr::from_var(&arena, VarId(42));
        assert_eq!((variable + 1.0).var_id(), None);
        assert_eq!(variable.square().var_id(), None);

        let raw = Expr::new(variable.id(), &arena);
        assert_eq!(raw.cached_var_id(), None);
        assert_eq!(raw.var_id(), Some(VarId(42)));
    }

    #[test]
    fn failed_consuming_affine_conversion_returns_the_owned_original() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let expression = (x.square() + 2.0 * x + 3.0).into_dynamic();
        let root = expression.id;
        let model = expression.model_id();

        let original: Expr<'_, Dynamic> = expression.into_affine().unwrap_err();
        assert_eq!(original.id, root);
        assert_eq!(original.model_id(), model);
        assert!(std::ptr::eq(original.arena(), std::ptr::from_ref(&arena)));
        assert!(original.owned);

        let ClassifiedExpr::Quadratic(recovered) = original.into_classified() else {
            panic!("expected a quadratic expression");
        };
        let result = recovered + x;
        assert_eq!(result.id, root, "recovery must preserve in-place accumulation");
        assert_eq!(
            evaluate(&arena.borrow(), result.id, &&[2.0][..]).unwrap().to_bits(),
            13.0_f64.to_bits()
        );
    }

    #[test]
    fn failed_narrowing_retains_the_static_degree_and_nonlinear_graph() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let expression = x.sin();
        let root = expression.id;

        let original: Expr<'_, Nonlinear> = expression.into_quadratic().unwrap_err();
        let original: Expr<'_, Nonlinear> = original.into_affine().unwrap_err();
        assert_eq!(original.id, root);
        assert_eq!(original.model_id(), arena.model_id());
        assert!(std::ptr::eq(original.arena(), std::ptr::from_ref(&arena)));
        assert_eq!(
            evaluate(&arena.borrow(), original.id, &&[0.5][..]).unwrap().to_bits(),
            0.5_f64.sin().to_bits()
        );
    }

    #[test]
    fn consuming_conversions_retain_unique_ownership() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let expression = x.square() - x.square() + x;
        let root = expression.id;
        let expression = expression.into_dynamic().into_affine().unwrap();
        let expression = expression.into_nonlinear().into_quadratic().unwrap();
        let expression = expression + x.square();
        assert_eq!(expression.id, root);
        assert!(expression.owned);
    }

    #[test]
    fn borrowed_conversions_seal_the_shared_root() {
        for conversion in 0..5 {
            let arena = ExprArenaCell::new(ExprArena::new());
            let x = Expr::from_var(&arena, VarId(0));
            let expression = x.square() - x.square() + x;
            let root = expression.id;
            let alias = match conversion {
                0 => expression.as_dynamic(),
                1 => expression.as_nonlinear().into_dynamic(),
                2 => expression.as_affine().unwrap().into_dynamic(),
                3 => expression.as_quadratic().unwrap().into_dynamic(),
                _ => {
                    let ClassifiedExpr::Affine(alias) = expression.as_classified() else {
                        panic!("expected an affine expression");
                    };
                    alias.into_dynamic()
                }
            };

            let result = expression + x;
            assert_ne!(result.id, root, "conversion {conversion} must seal its shared root");
            assert_eq!(alias.id, root);
            assert_eq!(
                evaluate(&arena.borrow(), alias.id, &&[2.0][..]).unwrap().to_bits(),
                2.0_f64.to_bits()
            );
        }
    }

    #[test]
    fn failed_borrowed_narrowing_keeps_unique_ownership() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let expression = x.square();
        let root = expression.id;
        assert_eq!(expression.as_affine().unwrap_err(), ExprClass::Quadratic);

        let recovered: Expr<'_, Quadratic> = expression.into_affine().unwrap_err();
        let result = recovered + x;
        assert_eq!(result.id, root);
        assert_eq!(x.sin().as_quadratic().unwrap_err(), ExprClass::Nonlinear);
    }

    #[test]
    fn set_param_value_rebinds_through_handle() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let pid = arena.borrow_mut().new_param(0.05);
        let node = arena.borrow_mut().param(pid);
        let p = Expr::new(node, &arena);

        p.set_param_value(0.2).unwrap();
        assert!((arena.borrow().param_value(pid) - 0.2).abs() < f64::EPSILON);
    }

    #[test]
    fn set_param_value_panics_on_non_param() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let c = Expr::constant(&arena, 1.0);
        assert!(c.set_param_value(3.0).is_err());
    }

    #[test]
    #[should_panic(expected = "different arenas")]
    fn combining_different_arenas_is_rejected() {
        let left_arena = ExprArenaCell::new(ExprArena::new());
        let right_arena = ExprArenaCell::new(ExprArena::new());
        let left = Expr::constant(&left_arena, 1.0);
        let right = Expr::constant(&right_arena, 2.0);
        let _ = left + right;
    }
}

// Reusable borrowed variable/parameter handles cross dynamic APIs.
impl<'a, D: Degree> From<&Expr<'a, D>> for Expr<'a> {
    fn from(value: &Expr<'a, D>) -> Self {
        value.as_dynamic()
    }
}

/// Borrow an expression without copying its arena handle.
/// Implement this trait to pass custom expression wrappers to builders and sums.
pub trait ExprInput<'a> {
    type Degree: Degree;
    fn as_expression(&self) -> &Expr<'a, Self::Degree>;
    /// Consume an owned handle, or publish an alias for a borrowed input.
    fn into_expression(self) -> Expr<'a, Self::Degree>
    where
        Self: Sized,
    {
        self.as_expression().clone()
    }
}

impl<'a, D: Degree> ExprInput<'a> for Expr<'a, D> {
    type Degree = D;
    fn into_expression(self) -> Expr<'a, D> {
        self
    }
    fn as_expression(&self) -> &Expr<'a, D> {
        self
    }
}
impl<'a, T: ExprInput<'a> + ?Sized> ExprInput<'a> for &T {
    type Degree = T::Degree;
    fn as_expression(&self) -> &Expr<'a, Self::Degree> {
        (*self).as_expression()
    }
}
macro_rules! borrowed_static_conversion {
    ($($d:ty),*) => { $(impl<'a> From<&Expr<'a,$d>> for Expr<'a,$d> { fn from(e:&Expr<'a,$d>)->Self { e.clone() } })* };
}
borrowed_static_conversion!(Constant, Affine, Quadratic, Nonlinear);

macro_rules! leaf_conversion {
    ($leaf:ty => $($degree:ty),+ $(,)?) => { $(
        impl<'a> From<Expr<'a, $leaf>> for Expr<'a, $degree> {
            fn from(value: Expr<'a, $leaf>) -> Self { value.into_degree() }
        }
    )+ };
}
leaf_conversion!(VariableDegree => Affine, Quadratic, Nonlinear, Dynamic);
leaf_conversion!(ParameterDegree => Constant, Affine, Quadratic, Nonlinear, Dynamic);
