use crate::degree::{AddDegree, Degree, DivDegree, ExpressionDegree, MulDegree};
use crate::degree::{BinaryDegree, UnaryDegree};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, Sub, SubAssign};

use crate::arena::{Children, ExprArenaCell, ExprId, ExprNode};
use crate::handle::{Expr, ExprInput};
use crate::linear::{
    add_into, add_n, add_scalar_leaf_into, add_scaled_leaves, add_with_ownership, div_into,
    mul_affine_into, mul_into, neg_into, scale_leaf_into, sub_into,
};

/// Construction-local ownership view.
struct Operand<'a, 'handle> {
    id: ExprId,
    arena: &'a ExprArenaCell,
    owned: bool,
    publication: Option<&'handle std::sync::atomic::AtomicBool>,
}

impl<'a, 'handle> Operand<'a, 'handle> {
    #[inline]
    fn owned<D: Degree>(expression: Expr<'a, D>) -> Self {
        Self {
            id: expression.id,
            arena: expression.arena,
            owned: expression.owned,
            publication: None,
        }
    }

    #[inline]
    fn borrowed<D: Degree>(expression: &'handle Expr<'a, D>) -> Self {
        Self {
            id: expression.id,
            arena: expression.arena,
            owned: false,
            publication: if expression.needs_sealing() {
                expression.publication_flag()
            } else {
                None
            },
        }
    }

    fn assert_same_arena(&self, other: &Self) {
        assert!(std::ptr::eq(self.arena, other.arena), "expressions belong to different arenas");
    }

    fn seal_in(&self, arena: &mut dyn crate::arena::ArenaAccess) {
        if let Some(flag) = self.publication
            && !flag.load(std::sync::atomic::Ordering::Acquire)
        {
            arena.seal_mut(self.id);
            flag.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

#[inline]
fn build_binary<'a, D: Degree>(
    lhs: Operand<'a, '_>,
    rhs: Operand<'a, '_>,
    construct: impl FnOnce(
        &mut dyn crate::arena::ArenaAccess,
        &Operand<'a, '_>,
        &Operand<'a, '_>,
    ) -> ExprId,
) -> Expr<'a, D> {
    lhs.assert_same_arena(&rhs);
    Expr::build(lhs.arena, |arena| {
        lhs.seal_in(arena);
        rhs.seal_in(arena);
        let id = construct(arena, &lhs, &rhs);
        finish_binary(arena, id, &lhs, &rhs)
    })
}

#[inline]
fn build_unary<'a, D: Degree>(
    input: Operand<'a, '_>,
    construct: impl FnOnce(&mut dyn crate::arena::ArenaAccess, &Operand<'a, '_>) -> ExprId,
) -> Expr<'a, D> {
    Expr::build(input.arena, |arena| {
        input.seal_in(arena);
        let id = construct(arena, &input);
        finish_unary(arena, id, &input)
    })
}

#[inline]
fn finish_unary(
    arena: &mut dyn crate::arena::ArenaAccess,
    result: ExprId,
    input: &Operand<'_, '_>,
) -> ExprId {
    if input.owned && input.id != result {
        arena.retire_owned_root(input.id);
    }
    result
}

#[inline]
fn finish_binary(
    arena: &mut dyn crate::arena::ArenaAccess,
    result: ExprId,
    lhs: &Operand<'_, '_>,
    rhs: &Operand<'_, '_>,
) -> ExprId {
    finish_unary(arena, result, lhs);
    finish_unary(arena, result, rhs)
}

/// Whether `operand` is a consumed oversized sum that can take more children in place.
fn owned_sum(arena: &mut dyn crate::arena::ArenaAccess, operand: &Operand<'_, '_>) -> bool {
    operand.owned
        && matches!(arena.get(operand.id), ExprNode::Add(_))
        && arena.reusable_root(operand.id)
}

/// Scale a consumed small affine or quadratic root in place.
#[inline]
fn scale_owned(
    arena: &mut dyn crate::arena::ArenaAccess,
    input: &Operand<'_, '_>,
    scale: f64,
) -> Option<ExprId> {
    if input.owned { scale_root(arena, input.id, scale) } else { None }
}

// Kept out of line because most scaled operands are variables, which are never owned.
#[inline(never)]
fn scale_root(arena: &mut dyn crate::arena::ArenaAccess, id: ExprId, scale: f64) -> Option<ExprId> {
    arena.scale_linear(id, scale).or_else(|| arena.scale_quadratic(id, scale))
}

/// Append `value` to a consumed oversized sum, as if adding a constant node.
fn append_constant(
    arena: &mut dyn crate::arena::ArenaAccess,
    input: &Operand<'_, '_>,
    value: f64,
) -> Option<ExprId> {
    if !owned_sum(arena, input) {
        return None;
    }
    let term = arena.constant(value);
    arena.append_sum(input.id, term)
}

#[inline]
fn prefer_right_destination(
    arena: &dyn crate::arena::ArenaAccess,
    lhs: &Operand<'_, '_>,
    rhs: &Operand<'_, '_>,
) -> bool {
    rhs.owned
        && (!lhs.owned
            || matches!((arena.get(lhs.id), arena.get(rhs.id)),
                (ExprNode::Quadratic(left), ExprNode::Quadratic(right))
                    if right.linear.len().saturating_add(right.quadratic.len())
                        > left.linear.len().saturating_add(left.quadratic.len())))
}

#[inline]
fn add_expr<'a, D: Degree>(lhs: Operand<'a, '_>, rhs: Operand<'a, '_>) -> Expr<'a, D> {
    lhs.assert_same_arena(&rhs);
    let may_be_affine = crate::degree::may_be_affine::<D>();

    // Preserve ownership across consuming additions and checked degree changes.
    Expr::build(lhs.arena, |arena| {
        lhs.seal_in(arena);
        rhs.seal_in(arena);
        add_operands(arena, &lhs, &rhs, may_be_affine)
    })
}

/// Add two sealed operands, in place if one of them is owned.
#[inline]
fn add_operands(
    arena: &mut dyn crate::arena::ArenaAccess,
    lhs: &Operand<'_, '_>,
    rhs: &Operand<'_, '_>,
    may_be_affine: bool,
) -> ExprId {
    // `accumulate_linear` only succeeds for an owned linear root.
    if may_be_affine && (lhs.owned || rhs.owned) {
        if lhs.owned
            && let Some(id) = arena.accumulate_linear(lhs.id, rhs.id, lhs.id)
        {
            return finish_binary(arena, id, lhs, rhs);
        }
        if rhs.owned
            && let Some(id) = arena.accumulate_linear(lhs.id, rhs.id, rhs.id)
        {
            return finish_binary(arena, id, lhs, rhs);
        }
    }

    // An owned oversized sum takes the new term as one more child.
    // We run this before quadratic accumulation on purpose.
    if lhs.owned
        && let Some(id) = arena.append_sum(lhs.id, rhs.id)
    {
        return finish_binary(arena, id, lhs, rhs);
    }

    let prefer_right = prefer_right_destination(arena, lhs, rhs);
    if prefer_right && let Some(id) = arena.accumulate_quadratic(rhs.id, lhs.id, 1.0) {
        return finish_binary(arena, id, lhs, rhs);
    }
    if lhs.owned
        && let Some(id) = arena.accumulate_quadratic(lhs.id, rhs.id, 1.0)
    {
        return finish_binary(arena, id, lhs, rhs);
    }
    if rhs.owned
        && !prefer_right
        && let Some(id) = arena.accumulate_quadratic(rhs.id, lhs.id, 1.0)
    {
        return finish_binary(arena, id, lhs, rhs);
    }

    let id = add_with_ownership(arena, lhs.id, rhs.id, !lhs.owned && !rhs.owned).id;
    finish_binary(arena, id, lhs, rhs)
}

#[inline]
fn sub_expr<'a, D: Degree>(lhs: Operand<'a, '_>, rhs: Operand<'a, '_>) -> Expr<'a, D> {
    lhs.assert_same_arena(&rhs);
    Expr::build(lhs.arena, |arena| {
        lhs.seal_in(arena);
        rhs.seal_in(arena);

        if lhs.owned
            && let Some(id) = arena.accumulate_scaled_linear(lhs.id, rhs.id, -1.0)
        {
            return finish_binary(arena, id, &lhs, &rhs);
        }

        // An owned oversized sum takes `-rhs` as one more child.
        if owned_sum(arena, &lhs) {
            let negated = neg_into(arena, rhs.id);
            let id = arena
                .append_sum(lhs.id, negated)
                .unwrap_or_else(|| add_into(arena, lhs.id, negated));
            return finish_binary(arena, id, &lhs, &rhs);
        }
        let prefer_right = prefer_right_destination(arena, &lhs, &rhs);
        if prefer_right && let Some(id) = subtract_into_right(arena, lhs.id, rhs.id) {
            return finish_binary(arena, id, &lhs, &rhs);
        }
        if lhs.owned
            && let Some(id) = arena.accumulate_quadratic(lhs.id, rhs.id, -1.0)
        {
            return finish_binary(arena, id, &lhs, &rhs);
        }
        if rhs.owned
            && !prefer_right
            && let Some(id) = subtract_into_right(arena, lhs.id, rhs.id)
        {
            return finish_binary(arena, id, &lhs, &rhs);
        }
        let id = sub_into(arena, lhs.id, rhs.id);
        finish_binary(arena, id, &lhs, &rhs)
    })
}

/// Store `lhs - rhs` in the uniquely owned right operand.
fn subtract_into_right(
    arena: &mut dyn crate::arena::ArenaAccess,
    lhs: ExprId,
    rhs: ExprId,
) -> Option<ExprId> {
    arena.scale_quadratic(rhs, -1.0)?;
    if let Some(id) = arena.accumulate_quadratic(rhs, lhs, 1.0) {
        return Some(id);
    }

    arena.scale_quadratic(rhs, -1.0).expect("failed accumulation preserves the unique quadratic");
    None
}

#[inline]
fn mul_expr<'a, D: Degree>(lhs: Operand<'a, '_>, rhs: Operand<'a, '_>) -> Expr<'a, D> {
    build_binary(lhs, rhs, |arena, lhs, rhs| {
        if lhs.owned
            && let ExprNode::Const(c) = *arena.get(rhs.id)
            && let Some(id) = scale_owned(arena, lhs, c)
        {
            return id;
        }
        if rhs.owned
            && let ExprNode::Const(c) = *arena.get(lhs.id)
            && let Some(id) = scale_owned(arena, rhs, c)
        {
            return id;
        }
        if crate::degree::may_be_quadratic::<D>() {
            mul_into(arena, lhs.id, rhs.id)
        } else {
            mul_affine_into(arena, lhs.id, rhs.id)
        }
    })
}

#[inline]
fn div_expr<'a, D: Degree>(lhs: Operand<'a, '_>, rhs: Operand<'a, '_>) -> Expr<'a, D> {
    build_binary(lhs, rhs, |arena, lhs, rhs| {
        if lhs.owned
            && let ExprNode::Const(c) = *arena.get(rhs.id)
            && c != 0.0
            && let Some(id) = scale_owned(arena, lhs, 1.0 / c)
        {
            return id;
        }
        div_into(arena, lhs.id, rhs.id)
    })
}

#[inline]
fn neg_expr<'a, D: Degree>(input: Operand<'a, '_>) -> Expr<'a, D> {
    build_unary(input, |arena, input| {
        scale_owned(arena, input, -1.0).unwrap_or_else(|| neg_into(arena, input.id))
    })
}

// All ownership combinations use the same construction logic.
// Only consumed operands remain eligible for in-place accumulation.
macro_rules! binary_ops {
    ($trait:ident, $method:ident, $bound:ident, $construct:ident) => {
        impl<'a, L: Degree + $bound<R>, R: Degree> $trait<Expr<'a, R>> for Expr<'a, L> {
            type Output = Expr<'a, <L as $bound<R>>::Output>;
            fn $method(self, rhs: Expr<'a, R>) -> Self::Output {
                $construct(Operand::owned(self), Operand::owned(rhs))
            }
        }
        impl<'a, L: Degree + $bound<R>, R: Degree> $trait<&Expr<'a, R>> for Expr<'a, L> {
            type Output = Expr<'a, <L as $bound<R>>::Output>;
            fn $method(self, rhs: &Expr<'a, R>) -> Self::Output {
                $construct(Operand::owned(self), Operand::borrowed(rhs))
            }
        }
        impl<'a, L: Degree + $bound<R>, R: Degree> $trait<Expr<'a, R>> for &Expr<'a, L> {
            type Output = Expr<'a, <L as $bound<R>>::Output>;
            fn $method(self, rhs: Expr<'a, R>) -> Self::Output {
                $construct(Operand::borrowed(self), Operand::owned(rhs))
            }
        }
        impl<'a, L: Degree + $bound<R>, R: Degree> $trait<&Expr<'a, R>> for &Expr<'a, L> {
            type Output = Expr<'a, <L as $bound<R>>::Output>;
            fn $method(self, rhs: &Expr<'a, R>) -> Self::Output {
                $construct(Operand::borrowed(self), Operand::borrowed(rhs))
            }
        }
    };
}
binary_ops!(Add, add, AddDegree, add_expr);
binary_ops!(Sub, sub, AddDegree, sub_expr);
binary_ops!(Mul, mul, MulDegree, mul_expr);
binary_ops!(Div, div, DivDegree, div_expr);

impl<'a, D: Degree> Expr<'a, D> {
    /// Move the expression out for an operation that assigns its result back.
    #[inline]
    fn take_operand(&mut self) -> Self {
        let placeholder = self.duplicate();
        std::mem::replace(self, placeholder)
    }
}

impl<'a, D: Degree> Expr<'a, D> {
    /// Add `coefficient * expression`, which cannot raise the static degree of `self`.
    ///
    /// Numeric terms are added in place while `self` is a uniquely owned numeric
    /// quadratic, or a uniquely owned numeric sum of at most 32 distinct variables.
    /// Other calls create nodes, so prefer [`AffineBuilder`](crate::AffineBuilder)
    /// for long affine expressions.
    ///
    /// # Panics
    /// Panics, leaving `self` unchanged, if `expression` belongs to another arena.
    pub fn add_term<E>(&mut self, coefficient: f64, expression: E) -> &mut Self
    where
        E: ExprInput<'a>,
        D: AddDegree<E::Degree, Output = D>,
    {
        let expression = expression.as_expression();
        *self = build_binary(
            Operand::owned(self.take_operand()),
            Operand::borrowed(expression),
            |arena, sum, term| {
                let long = matches!(arena.get(sum.id), ExprNode::Add(_));
                if !long {
                    if sum.owned
                        && let Some(id) = arena
                            .accumulate_scaled_linear(sum.id, term.id, coefficient)
                            .or_else(|| arena.accumulate_quadratic(sum.id, term.id, coefficient))
                    {
                        return id;
                    }
                    if let Some(id) = add_scaled_leaves(arena, sum.id, term.id, coefficient) {
                        return id;
                    }
                }

                let id = scale_leaf_into(arena, term.id, coefficient).unwrap_or_else(|| {
                    let coefficient = arena.constant(coefficient);
                    if crate::degree::may_be_quadratic::<E::Degree>() {
                        mul_into(arena, term.id, coefficient)
                    } else {
                        mul_affine_into(arena, term.id, coefficient)
                    }
                });
                if long
                    && sum.owned
                    && let Some(sum) = arena.append_sum(sum.id, id)
                {
                    return sum;
                }

                let owned = arena.reusable_root(id);
                let scaled = Operand { id, arena: term.arena, owned, publication: None };
                add_operands(arena, sum, &scaled, crate::degree::may_be_affine::<D>())
            },
        );

        self
    }
}

// Forward to the consuming operators, which update an owned left operand in place.
// The result must keep the static degree of the left operand.
macro_rules! assign_ops {
    ($trait:ident, $method:ident, $bound:ident, $op:tt) => {
        impl<'a, L: $bound<R, Output = L>, R: Degree> $trait<Expr<'a, R>> for Expr<'a, L> {
            fn $method(&mut self, rhs: Expr<'a, R>) {
                *self = self.take_operand() $op rhs;
            }
        }
        impl<'a, L: $bound<R, Output = L>, R: Degree> $trait<&Expr<'a, R>> for Expr<'a, L> {
            fn $method(&mut self, rhs: &Expr<'a, R>) {
                *self = self.take_operand() $op rhs;
            }
        }
    };
}
macro_rules! assign_scalar_ops {
    ($trait:ident, $method:ident, $op:tt, $($scalar:ty),+) => {$(
        impl<'a, D: Degree<Computed = D>> $trait<$scalar> for Expr<'a, D> {
            fn $method(&mut self, rhs: $scalar) {
                *self = self.take_operand() $op rhs;
            }
        }
    )+};
}
assign_ops!(AddAssign, add_assign, AddDegree, +);
assign_ops!(SubAssign, sub_assign, AddDegree, -);
assign_ops!(MulAssign, mul_assign, MulDegree, *);
assign_ops!(DivAssign, div_assign, DivDegree, /);
assign_scalar_ops!(AddAssign, add_assign, +, f64, i32);
assign_scalar_ops!(SubAssign, sub_assign, -, f64, i32);
assign_scalar_ops!(MulAssign, mul_assign, *, f64, i32);
assign_scalar_ops!(DivAssign, div_assign, /, f64, i32);

impl<'a, D: Degree> Neg for Expr<'a, D> {
    type Output = Expr<'a, D::Computed>;
    fn neg(self) -> Self::Output {
        neg_expr(Operand::owned(self))
    }
}
impl<'a, D: Degree> Neg for &Expr<'a, D> {
    type Output = Expr<'a, D::Computed>;
    fn neg(self) -> Self::Output {
        neg_expr(Operand::borrowed(self))
    }
}

// -----------------------------------------------------------------------------
// Expr <op> f64 / f64 <op> Expr, and the same for i32 because `2 * x`
// without type annotation is the most common ergonomic case.
// -----------------------------------------------------------------------------

macro_rules! impl_scalar_ops {
    ($scalar:ty, $to_f64:expr) => {
        impl<'a, D: Degree> Add<$scalar> for Expr<'a, D> {
            type Output = Expr<'a, D::Computed>;
            fn add(self, rhs: $scalar) -> Self::Output {
                let may_be_affine = crate::degree::may_be_affine::<D>();
                build_unary(Operand::owned(self), |arena, input| {
                    let value = $to_f64(rhs);
                    if may_be_affine
                        && input.owned
                        && let Some(id) = arena.accumulate_linear_constant(input.id, value)
                    {
                        return id;
                    }
                    if let Some(id) = add_scalar_leaf_into(arena, input.id, value) {
                        return id;
                    }
                    if let Some(id) = append_constant(arena, input, value) {
                        return id;
                    }
                    let rhs_id = arena.constant(value);
                    if input.owned
                        && let Some(id) = arena.accumulate_quadratic(input.id, rhs_id, 1.0)
                    {
                        return id;
                    }
                    add_into(arena, input.id, rhs_id)
                })
            }
        }

        impl<'a, D: Degree> Add<Expr<'a, D>> for $scalar {
            type Output = Expr<'a, D::Computed>;
            fn add(self, rhs: Expr<'a, D>) -> Expr<'a, D::Computed> {
                rhs + self
            }
        }

        impl<'a, D: Degree> Sub<$scalar> for Expr<'a, D> {
            type Output = Expr<'a, D::Computed>;
            fn sub(self, rhs: $scalar) -> Self::Output {
                let may_be_affine = crate::degree::may_be_affine::<D>();
                build_unary(Operand::owned(self), |arena, input| {
                    let value = $to_f64(rhs);
                    if may_be_affine
                        && input.owned
                        && let Some(id) = arena.accumulate_linear_constant(input.id, -value)
                    {
                        return id;
                    }
                    if let Some(id) = add_scalar_leaf_into(arena, input.id, -value) {
                        return id;
                    }
                    if let Some(id) = append_constant(arena, input, -value) {
                        return id;
                    }
                    let rhs_id = arena.constant(value);
                    if input.owned
                        && let Some(id) = arena.accumulate_quadratic(input.id, rhs_id, -1.0)
                    {
                        return id;
                    }
                    sub_into(arena, input.id, rhs_id)
                })
            }
        }

        impl<'a, D: Degree> Sub<Expr<'a, D>> for $scalar {
            type Output = Expr<'a, D::Computed>;
            fn sub(self, rhs: Expr<'a, D>) -> Expr<'a, D::Computed> {
                build_unary(Operand::owned(rhs), |arena, input| {
                    let lhs_id = arena.constant($to_f64(self));
                    if input.owned
                        && let Some(id) = subtract_into_right(arena, lhs_id, input.id)
                    {
                        return id;
                    }
                    sub_into(arena, lhs_id, input.id)
                })
            }
        }

        impl<'a, D: Degree> Mul<$scalar> for Expr<'a, D> {
            type Output = Expr<'a, D::Computed>;
            fn mul(self, rhs: $scalar) -> Self::Output {
                build_unary(Operand::owned(self), |arena, input| {
                    if let Some(id) = scale_owned(arena, input, $to_f64(rhs)) {
                        return id;
                    }
                    if let Some(id) = scale_leaf_into(arena, input.id, $to_f64(rhs)) {
                        return id;
                    }
                    let rhs_id = arena.constant($to_f64(rhs));
                    if crate::degree::may_be_quadratic::<D>() {
                        mul_into(arena, input.id, rhs_id)
                    } else {
                        mul_affine_into(arena, input.id, rhs_id)
                    }
                })
            }
        }

        impl<'a, D: Degree> Mul<Expr<'a, D>> for $scalar {
            type Output = Expr<'a, D::Computed>;
            fn mul(self, rhs: Expr<'a, D>) -> Expr<'a, D::Computed> {
                rhs * self
            }
        }

        impl<'a, D: Degree> Div<$scalar> for Expr<'a, D> {
            type Output = Expr<'a, D::Computed>;
            fn div(self, rhs: $scalar) -> Self::Output {
                assert!($to_f64(rhs) != 0.0, "expression division by zero");
                build_unary(Operand::owned(self), |arena, input| {
                    if let Some(id) = scale_owned(arena, input, 1.0 / $to_f64(rhs)) {
                        return id;
                    }
                    if let Some(id) = scale_leaf_into(arena, input.id, 1.0 / $to_f64(rhs)) {
                        return id;
                    }
                    let rhs_id = arena.constant($to_f64(rhs));
                    div_into(arena, input.id, rhs_id)
                })
            }
        }

        impl<'a, D: Degree> Div<Expr<'a, D>> for $scalar {
            type Output = Expr<'a, UnaryDegree<D>>;
            fn div(self, rhs: Expr<'a, D>) -> Self::Output {
                build_unary(Operand::owned(rhs), |arena, input| {
                    let lhs_id = arena.constant($to_f64(self));
                    div_into(arena, lhs_id, input.id)
                })
            }
        }
    };
}

macro_rules! borrowed_scalar {
    ($scalar:ty) => {
        impl<'a, D: Degree> Add<$scalar> for &Expr<'a, D> {
            type Output = Expr<'a, D::Computed>;
            fn add(self, c: $scalar) -> Self::Output {
                build_unary(Operand::borrowed(self), |arena, input| {
                    if let Some(id) = add_scalar_leaf_into(arena, input.id, c.into()) {
                        return id;
                    }
                    let constant = arena.constant(c.into());
                    add_into(arena, input.id, constant)
                })
            }
        }
        impl<'a, D: Degree> Sub<$scalar> for &Expr<'a, D> {
            type Output = Expr<'a, D::Computed>;
            fn sub(self, c: $scalar) -> Self::Output {
                build_unary(Operand::borrowed(self), |arena, input| {
                    let value: f64 = c.into();
                    if let Some(id) = add_scalar_leaf_into(arena, input.id, -value) {
                        return id;
                    }
                    let constant = arena.constant(c.into());
                    sub_into(arena, input.id, constant)
                })
            }
        }
        impl<'a, D: Degree> Mul<$scalar> for &Expr<'a, D> {
            type Output = Expr<'a, D::Computed>;
            fn mul(self, c: $scalar) -> Self::Output {
                build_unary(Operand::borrowed(self), |arena, input| {
                    if let Some(id) = scale_leaf_into(arena, input.id, c.into()) {
                        return id;
                    }
                    let constant = arena.constant(c.into());
                    if crate::degree::may_be_quadratic::<D>() {
                        mul_into(arena, input.id, constant)
                    } else {
                        mul_affine_into(arena, input.id, constant)
                    }
                })
            }
        }
        impl<'a, D: Degree> Div<$scalar> for &Expr<'a, D> {
            type Output = Expr<'a, D::Computed>;
            fn div(self, c: $scalar) -> Self::Output {
                assert!(f64::from(c) != 0.0, "expression division by zero");
                build_unary(Operand::borrowed(self), |arena, input| {
                    if let Some(id) = scale_leaf_into(arena, input.id, 1.0 / f64::from(c)) {
                        return id;
                    }
                    let constant = arena.constant(c.into());
                    div_into(arena, input.id, constant)
                })
            }
        }
        impl<'a, D: Degree> Add<&Expr<'a, D>> for $scalar {
            type Output = Expr<'a, D::Computed>;
            fn add(self, x: &Expr<'a, D>) -> Self::Output {
                x + self
            }
        }
        impl<'a, D: Degree> Sub<&Expr<'a, D>> for $scalar {
            type Output = Expr<'a, D::Computed>;
            fn sub(self, x: &Expr<'a, D>) -> Self::Output {
                build_unary(Operand::borrowed(x), |arena, input| {
                    let constant = arena.constant(self.into());
                    sub_into(arena, constant, input.id)
                })
            }
        }
        impl<'a, D: Degree> Mul<&Expr<'a, D>> for $scalar {
            type Output = Expr<'a, D::Computed>;
            fn mul(self, x: &Expr<'a, D>) -> Self::Output {
                x * self
            }
        }
        impl<'a, D: Degree> Div<&Expr<'a, D>> for $scalar {
            type Output = Expr<'a, UnaryDegree<D>>;
            fn div(self, x: &Expr<'a, D>) -> Self::Output {
                build_unary(Operand::borrowed(x), |arena, input| {
                    let constant = arena.constant(self.into());
                    div_into(arena, constant, input.id)
                })
            }
        }
    };
}
borrowed_scalar!(f64);
borrowed_scalar!(i32);

impl_scalar_ops!(f64, core::convert::identity);
impl_scalar_ops!(i32, f64::from);

// -----------------------------------------------------------------------------
// std::iter::Sum: the first element of the iterator carries the arena handle,
// so no external zero is required. Collected into a single flat n-ary `Add`.
// -----------------------------------------------------------------------------

fn sum_children(first: ExprId, rest: impl Iterator<Item = ExprId>) -> Children {
    let capacity = rest.size_hint().0.saturating_add(1);
    let mut children = Children::new();
    if capacity > children.inline_size() {
        // We use Vec's extend loop to avoid checking SmallVec's storage mode per term.
        let mut ids = Vec::with_capacity(capacity);
        ids.push(first);
        ids.extend(rest);
        Children::from_vec(ids)
    } else {
        children.push(first);
        children.extend(rest);
        children
    }
}

impl<'a, D: ExpressionDegree> std::iter::Sum for Expr<'a, D> {
    fn sum<I: Iterator<Item = Self>>(mut iter: I) -> Self {
        let first = iter.next().expect("Expr::sum on empty iterator");
        let ids = sum_children(
            first.id,
            iter.map(|expr| {
                first.assert_same_arena(&expr);
                expr.id
            }),
        );
        if ids.len() == 1 {
            return first;
        }
        Expr::build(first.arena, |arena| add_n(arena, ids, true).id)
    }
}

impl<'a, D: Degree> Expr<'a, D> {
    /// Macro-helper summation that evaluates every term before checking arena
    /// ownership, matching the former collect-then-sum behavior. Returns `None`
    /// for an empty domain so the caller can preserve its own diagnostic.
    #[doc(hidden)]
    pub fn __sum_terms<E: crate::ExprInput<'a, Degree = D>>(
        iter: impl Iterator<Item = E>,
    ) -> Option<Expr<'a, D::Computed>> {
        let mut iter = iter.map(crate::ExprInput::into_expression);
        let first = iter.next()?;
        let mut same_arena = true;
        let ids = sum_children(
            first.id,
            iter.map(|expr| {
                same_arena &= std::ptr::eq(first.arena, expr.arena);
                expr.id
            }),
        );
        assert!(same_arena, "expressions belong to different arenas");
        if ids.len() == 1 {
            return Some(first.into_degree());
        }
        Some(Expr::build(first.arena, |arena| add_n(arena, ids, true).id))
    }

    /// Model-anchored summation. Validate all term owners before emitting the
    /// sum, and construct zero in the supplied arena when there are no terms.
    #[doc(hidden)]
    pub fn __sum_terms_in<E: crate::ExprInput<'a, Degree = D>>(
        arena: &'a crate::ExprArenaCell,
        iter: impl Iterator<Item = E>,
    ) -> Expr<'a, D::Computed> {
        let mut iter = iter.map(crate::ExprInput::into_expression);
        let Some(first) = iter.next() else {
            return Expr::from_id(arena.with_mut(|a| a.constant(0.0)), arena);
        };
        let mut same_arena = std::ptr::eq(arena, first.arena);
        let ids = sum_children(
            first.id,
            iter.map(|expr| {
                same_arena &= std::ptr::eq(arena, expr.arena);
                expr.id
            }),
        );
        assert!(same_arena, "sum! terms belong to a different model");
        if ids.len() == 1 {
            return first.into_degree();
        }
        Expr::build(arena, |arena| add_n(arena, ids, true).id)
    }
}

/// Which flat extrema node an [`ExtremaBuilder`] constructs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Extremum {
    Min,
    Max,
}

impl Extremum {
    pub(crate) fn node(self, children: Children) -> ExprNode {
        match self {
            Self::Min => ExprNode::Min(children),
            Self::Max => ExprNode::Max(children),
        }
    }
}

/// Return the children of a node when it is the requested extrema kind.
pub(crate) fn matching_children(node: &ExprNode, kind: Extremum) -> Option<&[ExprId]> {
    match (kind, node) {
        (Extremum::Min, ExprNode::Min(children)) | (Extremum::Max, ExprNode::Max(children)) => {
            Some(children.as_slice())
        }
        _ => None,
    }
}

/// Streaming builder for flat n-ary minima and maxima.
#[derive(Debug)]
#[doc(hidden)]
pub struct ExtremaBuilder<'a, E: Degree> {
    arena: Option<&'a ExprArenaCell>,
    same_arena: bool,
    kind: Extremum,
    ids: Children,
    _degree: std::marker::PhantomData<fn() -> E>,
}

impl<'a, E: Degree> ExtremaBuilder<'a, E> {
    fn new(kind: Extremum) -> Self {
        Self {
            arena: None,
            same_arena: true,
            kind,
            ids: Children::new(),
            _degree: std::marker::PhantomData,
        }
    }

    /// Start building a flat n-ary minimum.
    #[doc(hidden)]
    pub fn min() -> Self {
        Self::new(Extremum::Min)
    }

    /// Start building a flat n-ary maximum.
    #[doc(hidden)]
    pub fn max() -> Self {
        Self::new(Extremum::Max)
    }

    /// Add one term, flattening matching extrema nodes in place.
    /// Arena ownership is checked by [`Self::finish`] after all terms are pushed.
    #[doc(hidden)]
    pub fn push<I: crate::ExprInput<'a, Degree = E>>(&mut self, expr: I) {
        let expr = expr.as_expression();
        expr.seal();
        match self.arena {
            Some(arena) => self.same_arena &= std::ptr::eq(arena, expr.arena),
            None => self.arena = Some(expr.arena),
        }
        expr.arena.with_ref(|arena| match matching_children(arena.get(expr.id), self.kind) {
            Some(children) => self.ids.extend_from_slice(children),
            None => self.ids.push(expr.id),
        });
    }

    /// Finish the extrema node, returning `None` when no terms were pushed.
    ///
    /// # Panics
    ///
    /// Panics if pushed terms belong to different expression arenas.
    #[doc(hidden)]
    pub fn finish(self) -> Option<Expr<'a, UnaryDegree<E>>> {
        let arena = self.arena?;
        assert!(self.same_arena, "expressions belong to different arenas");
        if self.ids.len() == 1 {
            return Some(Expr::from_id(self.ids[0], arena));
        }
        let id = arena.with_mut(|arena| arena.push(self.kind.node(self.ids)));
        Some(Expr::from_id(id, arena))
    }
}

impl<'a, 'b, D: ExpressionDegree> std::iter::Sum<&'b Expr<'a, D>> for Expr<'a, D> {
    fn sum<I: Iterator<Item = &'b Expr<'a, D>>>(iter: I) -> Self {
        iter.cloned().sum()
    }
}

/// Dot product of expressions with scalar coefficients: `sum_{i} c_i * e_i`.
///
/// Both arguments are slices. Pass owned containers by reference:
/// `&vec`, `vec.as_slice()`, or `&array`.
///
/// # Panics
/// Panics if `exprs` and `coeffs` have different lengths, or if `exprs`
/// is empty (the result needs an arena handle).
pub fn dot<'a, D: Degree>(exprs: &[Expr<'a, D>], coeffs: &[f64]) -> Expr<'a, D::Computed> {
    assert_eq!(
        exprs.len(),
        coeffs.len(),
        "dot: length mismatch (exprs.len() = {}, coeffs.len() = {})",
        exprs.len(),
        coeffs.len(),
    );
    exprs.iter().zip(coeffs).map(|(e, c)| *c * e).sum()
}

macro_rules! sum_leaves {
    ($leaf:ty => $degree:ty) => {
        impl<'a> std::iter::Sum<Expr<'a, $leaf>> for Expr<'a, $degree> {
            fn sum<I: Iterator<Item = Expr<'a, $leaf>>>(iter: I) -> Self {
                iter.map(Expr::into_degree::<$degree>).sum()
            }
        }
        impl<'a, 'b> std::iter::Sum<&'b Expr<'a, $leaf>> for Expr<'a, $degree> {
            fn sum<I: Iterator<Item = &'b Expr<'a, $leaf>>>(iter: I) -> Self {
                iter.copied().sum()
            }
        }
    };
}
sum_leaves!(crate::VariableDegree => crate::Affine);
sum_leaves!(crate::ParameterDegree => crate::Constant);

// Truncated remainder (`%`).
macro_rules! rem_ops {
    ($lhs:ty, $rhs:ty) => {
        impl<'a, L: Degree, R: Degree> Rem<$rhs> for $lhs {
            type Output = Expr<'a, BinaryDegree<L, R>>;
            fn rem(self, rhs: $rhs) -> Self::Output {
                self.modulo(&rhs)
            }
        }
    };
}
rem_ops!(Expr<'a, L>, Expr<'a, R>);
rem_ops!(Expr<'a, L>, &Expr<'a, R>);
rem_ops!(&Expr<'a, L>, Expr<'a, R>);
rem_ops!(&Expr<'a, L>, &Expr<'a, R>);

macro_rules! rem_scalar {
    ($scalar:ty) => {
        impl<'a, D: Degree> Rem<$scalar> for Expr<'a, D> {
            type Output = Expr<'a, UnaryDegree<D>>;
            fn rem(self, rhs: $scalar) -> Self::Output {
                self.binary_scalar(crate::BinaryOp::Rem, f64::from(rhs))
            }
        }
        impl<'a, D: Degree> Rem<$scalar> for &Expr<'a, D> {
            type Output = Expr<'a, UnaryDegree<D>>;
            fn rem(self, rhs: $scalar) -> Self::Output {
                self.binary_scalar(crate::BinaryOp::Rem, f64::from(rhs))
            }
        }
        impl<'a, D: Degree> Rem<Expr<'a, D>> for $scalar {
            type Output = Expr<'a, UnaryDegree<D>>;
            fn rem(self, rhs: Expr<'a, D>) -> Self::Output {
                Expr::constant(rhs.arena(), f64::from(self)).modulo(&rhs)
            }
        }
        impl<'a, D: Degree> Rem<&Expr<'a, D>> for $scalar {
            type Output = Expr<'a, UnaryDegree<D>>;
            fn rem(self, rhs: &Expr<'a, D>) -> Self::Output {
                Expr::constant(rhs.arena(), f64::from(self)).modulo(rhs)
            }
        }
    };
}
rem_scalar!(f64);
rem_scalar!(i32);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExprArena, VarId, VariableHandle, evaluate};

    #[test]
    fn subtraction_reuses_the_larger_consumed_quadratic_with_one_guard() {
        for larger_right in [false, true] {
            let arena = ExprArenaCell::new(ExprArena::new());
            let x = Expr::from_var(&arena, VarId(0));
            let y = Expr::from_var(&arena, VarId(1));
            let small = x.square();
            let large = x.square() + y.square() + 2.0 * x + 3.0;
            let root = large.id;
            arena.reset_access_count();
            let difference = if larger_right { small - large } else { large - small };
            assert_eq!(arena.access_count(), 1);
            assert_eq!(difference.id, root);
            assert!(difference.owned);

            let expected: f64 = if larger_right { -16.0 } else { 16.0 };
            assert_eq!(
                evaluate(&arena.borrow(), root, &&[2.0, 3.0][..]).unwrap().to_bits(),
                expected.to_bits()
            );
        }
    }

    #[test]
    fn mixed_subtraction_reuses_only_the_consumed_operand() {
        for borrow_right in [false, true] {
            let arena = ExprArenaCell::new(ExprArena::new());
            let x = Expr::from_var(&arena, VarId(0));
            let y = Expr::from_var(&arena, VarId(1));
            let left = x.square();
            let right = x.square() + y.square() + 2.0 * x + 3.0;

            let (root, borrowed) =
                if borrow_right { (left.id, right.id) } else { (right.id, left.id) };
            arena.reset_access_count();
            let difference = if borrow_right { left - &right } else { &left - right };
            assert_eq!(arena.access_count(), 1);
            assert_eq!(difference.id, root);
            assert!(difference.owned);

            let snapshot = arena.borrow();
            assert_eq!(
                evaluate(&snapshot, root, &&[2.0, 3.0][..]).unwrap().to_bits(),
                (-16.0_f64).to_bits()
            );

            let expected: f64 = if borrow_right { 20.0 } else { 4.0 };
            assert_eq!(
                evaluate(&snapshot, borrowed, &&[2.0, 3.0][..]).unwrap().to_bits(),
                expected.to_bits()
            );
        }
    }

    #[test]
    fn right_subtraction_respects_permanent_sealing_after_a_clone() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let y = Expr::from_var(&arena, VarId(1));
        let right = x.square() + y.square();
        let alias = right.clone();
        let difference = x - right;
        assert_ne!(difference.id, alias.id);

        let snapshot = arena.borrow();
        assert_eq!(
            evaluate(&snapshot, alias.id, &&[2.0, 3.0][..]).unwrap().to_bits(),
            13.0_f64.to_bits()
        );
        assert_eq!(
            evaluate(&snapshot, difference.id, &&[2.0, 3.0][..]).unwrap().to_bits(),
            (-11.0_f64).to_bits()
        );
    }

    #[test]
    fn failed_right_accumulation_restores_coefficients_and_constant() {
        for failure in 0..3 {
            let arena = ExprArenaCell::new(ExprArena::new());
            let x = Expr::from_var(&arena, VarId(0));
            let mut builder = crate::QuadraticBuilder::new(&arena);
            let coefficient = if failure == 0 { -0.75 * f64::MAX } else { 1.0 };
            let constant = if failure == 1 { -0.75 * f64::MAX } else { 3.0 };
            builder.add_monomial_raw(coefficient, VarId(0), VarId(0)).unwrap();
            builder.add_monomial_raw(1.0, VarId(1), VarId(1)).unwrap();
            builder.add_constant(constant).unwrap();

            let right = builder.build();
            let root = right.id;
            let before = arena.with_ref(|arena| {
                let ExprNode::Quadratic(q) = arena.get(root) else { panic!("quadratic") };
                q.as_ref().clone()
            });
            let left = match failure {
                0 => ((0.75 * f64::MAX) * x * x).into_dynamic(),
                1 => (x.square() + 0.75 * f64::MAX).into_dynamic(),
                _ => x.sin().into_dynamic(),
            };
            let difference = left - right;
            assert_ne!(difference.id, root);

            let snapshot = arena.borrow();
            let ExprNode::Quadratic(after) = snapshot.get(root) else { panic!("quadratic") };
            assert_eq!(after.linear(), before.linear());
            assert_eq!(after.quadratic(), before.quadratic());
            assert_eq!(after.constant().to_bits(), before.constant().to_bits());

            let value = evaluate(&snapshot, difference.id, &&[0.5, 0.25][..]).unwrap();
            match failure {
                0 => assert!((value / (0.375 * f64::MAX) - 1.0).abs() < f64::EPSILON),
                1 => assert_eq!(value.to_bits(), f64::INFINITY.to_bits()),
                _ => assert_eq!(value.to_bits(), (0.5_f64.sin() - 3.3125).to_bits()),
            }
        }
    }

    #[test]
    fn right_subtraction_preserves_narrowed_affine_ownership_and_coefficients() {
        for scalar in [false, true] {
            let arena = ExprArenaCell::new(ExprArena::new());
            let x = Expr::from_var(&arena, VarId(0));
            let right = (x.square() - x.square() + 2.0 * x + 3.0).into_affine().unwrap();
            let root = right.id;
            let difference = if scalar { 5.0 - right } else { Expr::constant(&arena, 5.0) - right };
            assert_eq!(difference.id, root);
            assert!(difference.owned);

            let square = difference.square();
            let snapshot = arena.borrow();
            let linear = crate::extract_linear(&snapshot, root).unwrap();
            assert_eq!(linear.coeffs.as_ref(), [(VarId(0), -2.0)]);
            assert_eq!(linear.constant.to_bits(), 2.0_f64.to_bits());
            assert_eq!(
                evaluate(&snapshot, square.id, &&[2.0][..]).unwrap().to_bits(),
                4.0_f64.to_bits()
            );
        }
    }

    #[test]
    fn right_subtraction_reuses_worker_roots_with_base_arena_inputs() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let y = Expr::from_var(&arena, VarId(1));
        let mut batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let mut forks = vec![arena.__with_fork(snapshot.clone(), || {
            let right = x.square() + y.square() + 2.0 * x + 3.0;
            let root = right.id;
            let difference = x - right;
            assert_eq!(difference.id, root);
            assert!(difference.owned);

            difference.id
        })];

        drop(snapshot);
        let remaps = batch.merge(&mut forks);
        let root = remaps[0].apply(forks[0].value);
        drop(batch);
        assert_eq!(
            evaluate(&arena.borrow(), root, &&[2.0, 3.0][..]).unwrap().to_bits(),
            (-18.0_f64).to_bits()
        );
    }

    #[test]
    fn borrowed_binary_operators_use_one_guard_and_seal_both_roots() {
        macro_rules! check {
            ($op:tt, $expected:expr, $fresh_quadratic:expr) => {{
                let arena = ExprArenaCell::new(ExprArena::new());
                let x = Expr::from_var(&arena, VarId(0));
                let y = Expr::from_var(&arena, VarId(1));
                let left = x.square();
                let right = y.square();
                let (left_id, right_id) = (left.id, right.id);
                assert!(left.owned && right.owned);
                arena.reset_access_count();
                let result = &left $op &right;
                assert_eq!(arena.access_count(), 1);
                assert_eq!(result.owned, $fresh_quadratic);
                let result_id = result.id;
                let result = result + x;
                if $fresh_quadratic { assert_eq!(result.id, result_id); }
                let left = left + x;
                let right = right + y;
                assert_ne!(left.id, left_id, "borrowing permanently seals the input");
                assert_ne!(right.id, right_id);
                let snapshot = arena.borrow();
                assert_eq!(evaluate(&snapshot, left_id, &&[2.0, 3.0][..]).unwrap(), 4.0);
                assert_eq!(evaluate(&snapshot, right_id, &&[2.0, 3.0][..]).unwrap(), 9.0);
                assert_eq!(evaluate(&snapshot, result.id, &&[2.0, 3.0][..]).unwrap(), $expected + 2.0);
            }};
        }

        check!(+, 13.0, true);
        check!(-, -5.0, true);
        check!(*, 36.0, false);
        check!(/, 4.0 / 9.0, false);
    }

    #[test]
    fn mixed_addition_keeps_the_consumed_root_eligible_in_both_orders() {
        for borrow_left in [false, true] {
            let arena = ExprArenaCell::new(ExprArena::new());
            let x = Expr::from_var(&arena, VarId(0));
            let y = Expr::from_var(&arena, VarId(1));
            let left = x.square();
            let right = y.square();
            let expected = if borrow_left { right.id } else { left.id };
            arena.reset_access_count();
            let sum = if borrow_left { &left + right } else { left + &right };
            assert_eq!(arena.access_count(), 1);
            assert_eq!(sum.id, expected);
            assert!(sum.owned);
            assert_eq!(evaluate(&arena.borrow(), sum.id, &&[2.0, 3.0][..]).unwrap(), 13.0);
        }
    }

    #[test]
    fn mixed_multiplication_reuses_the_consumed_quadratic() {
        for borrow_left in [false, true] {
            let arena = ExprArenaCell::new(ExprArena::new());
            let x = Expr::from_var(&arena, VarId(0));
            let q = x.square();
            let original = q.id;
            let scale = Expr::constant(&arena, 2.0);
            arena.reset_access_count();
            let product = if borrow_left { &scale * q } else { q * &scale };
            assert_eq!(arena.access_count(), 1);
            assert_eq!(product.id, original);
            assert!(product.owned);
            assert_eq!(evaluate(&arena.borrow(), product.id, &&[3.0][..]).unwrap(), 18.0);
        }
    }

    #[test]
    fn owned_scalar_fast_paths_do_not_allocate_constant_nodes() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let q = x.square();
        let root = q.id;
        let nodes = arena.__node_count();
        arena.reset_access_count();
        let q = q * 2.0;
        assert_eq!(arena.access_count(), 1);
        assert_eq!(q.id, root);
        assert_eq!(arena.__node_count(), nodes);

        arena.reset_access_count();
        let q = -q;
        assert_eq!(arena.access_count(), 1);
        assert_eq!(q.id, root);
        assert_eq!(arena.__node_count(), nodes);
        assert_eq!(evaluate(&arena.borrow(), root, &&[3.0][..]).unwrap(), -18.0);
    }

    #[test]
    fn addition_preserves_owned_roots_after_affine_narrowing() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let q = x.square() - x.square();
        let q = q.into_affine().unwrap();
        assert!(q.owned);

        let root = q.id;
        arena.reset_access_count();
        let result = q + x;
        assert_eq!(arena.access_count(), 1);
        assert_eq!(result.id, root);
        assert!(result.owned);
        assert_eq!(evaluate(&arena.borrow(), root, &&[3.0][..]).unwrap(), 3.0);
    }

    #[test]
    fn borrowed_unary_and_scalar_operators_use_one_guard() {
        macro_rules! check {
            ($q:ident, $expression:expr, $expected:expr) => {{
                let arena = ExprArenaCell::new(ExprArena::new());
                let x = Expr::from_var(&arena, VarId(0));
                let $q = x.square();
                let original = $q.id;
                arena.reset_access_count();
                let result = $expression;
                assert_eq!(arena.access_count(), 1);
                let after_borrow = $q + x;
                assert_ne!(after_borrow.id, original);
                let snapshot = arena.borrow();
                assert_eq!(evaluate(&snapshot, original, &&[2.0][..]).unwrap(), 4.0);
                assert_eq!(evaluate(&snapshot, result.id, &&[2.0][..]).unwrap(), $expected);
            }};
        }

        check!(q, -&q, -4.0);
        check!(q, &q + 2.0, 6.0);
        check!(q, &q - 2.0, 2.0);
        check!(q, &q * 2.0, 8.0);
        check!(q, &q / 2.0, 2.0);
        check!(q, 2.0 + &q, 6.0);
        check!(q, 2.0 - &q, -2.0);
        check!(q, 2.0 * &q, 8.0);
        check!(q, 2.0 / &q, 0.5);
        check!(q, &q + 2, 6.0);
        check!(q, &q - 2, 2.0);
        check!(q, &q * 2, 8.0);
        check!(q, &q / 2, 2.0);
        check!(q, 2 + &q, 6.0);
        check!(q, 2 - &q, -2.0);
        check!(q, 2 * &q, 8.0);
        check!(q, 2 / &q, 0.5);
    }

    #[test]
    fn borrowed_operations_route_through_worker_forks() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let mut batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let mut forks = vec![arena.__with_fork(snapshot.clone(), || {
            let left = x.square();
            let right = x.square();
            arena.reset_access_count();
            let sum = &left + &right;
            assert_eq!(arena.access_count(), 1);
            let root = sum.id;
            let sum = sum + x;
            assert_eq!(sum.id, root);
            sum.id
        })];

        drop(snapshot);
        let remaps = batch.merge(&mut forks);
        let root = remaps[0].apply(forks[0].value);
        drop(batch);
        assert_eq!(evaluate(&arena.borrow(), root, &&[3.0][..]).unwrap(), 21.0);
    }

    #[test]
    fn scalar_operators_update_owned_roots_in_place() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let y = Expr::from_var(&arena, VarId(1));
        let e = 2.0 * x + y;
        assert!(e.owned);

        let root = e.id;
        let nodes = arena.__node_count();
        arena.reset_access_count();
        let difference = e - 3.0;
        assert_eq!(arena.access_count(), 1);
        assert_eq!(difference.id, root);
        assert!(difference.owned);
        assert_eq!(arena.__node_count(), nodes);

        let sum = difference + x;
        assert_eq!(sum.id, root);
        assert!(sum.owned);
        assert_eq!(arena.__node_count(), nodes);

        let scaled = sum * 3.0;
        assert_eq!(scaled.id, root);
        assert!(scaled.owned);

        let quotient = scaled / 2.0;
        assert_eq!(quotient.id, root);
        assert!(quotient.owned);
        assert_eq!(arena.__node_count(), nodes);

        let value = evaluate(&arena.borrow(), quotient.id, &&[2.0, 5.0][..]).unwrap();
        assert_eq!(value.to_bits(), 12.0_f64.to_bits());
    }

    #[test]
    fn scalar_operators_leave_snapshots_of_owned_roots_unchanged() {
        macro_rules! check {
            ($e:ident, $expression:expr, $expected:expr) => {{
                let arena = ExprArenaCell::new(ExprArena::new());
                let x = Expr::from_var(&arena, VarId(0));
                let y = Expr::from_var(&arena, VarId(1));
                let $e = 2.0 * x + y;
                assert!($e.owned);

                let root = $e.id;
                let snapshot = arena.borrow();
                let result = $expression;
                assert_ne!(result.id, root);

                let point = &&[2.0, 5.0][..];
                let expected: f64 = $expected;
                assert_eq!(evaluate(&snapshot, root, point).unwrap().to_bits(), 9.0_f64.to_bits());
                let current = arena.borrow();
                assert_eq!(evaluate(&current, root, point).unwrap().to_bits(), 9.0_f64.to_bits());
                assert_eq!(
                    evaluate(&current, result.id, point).unwrap().to_bits(),
                    expected.to_bits()
                );
            }};
        }

        check!(e, e + 3.0, 12.0);
        check!(e, e - 3.0, 6.0);
        check!(e, e * 3.0, 27.0);
        check!(e, e / 2.0, 4.5);
    }

    #[test]
    fn scalar_operators_update_owned_roots_inside_worker_forks() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let y = Expr::from_var(&arena, VarId(1));
        let mut batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let mut forks = vec![arena.__with_fork(snapshot.clone(), || {
            let e = 2.0 * x + y;
            assert!(e.owned);

            let root = e.id;
            let e = e + 1.0;
            assert_eq!(e.id, root);

            let e = e - 2.0;
            assert_eq!(e.id, root);
            assert!(e.owned);

            let e = (e * 3.0) / 2.0;
            assert_eq!(e.id, root);

            e.id
        })];

        drop(snapshot);
        let remaps = batch.merge(&mut forks);
        let root = remaps[0].apply(forks[0].value);
        drop(batch);
        let value = evaluate(&arena.borrow(), root, &&[3.0, 1.0][..]).unwrap();
        assert_eq!(value.to_bits(), 9.0_f64.to_bits());
    }

    #[test]
    fn scalar_operators_keep_ieee_signed_zero_and_nan_bits() {
        use std::hint::black_box;

        // Coefficient and constant bits of a numeric affine node. Reading through
        // `with_ref` avoids a snapshot, which would seal the root.
        fn bits(arena: &ExprArenaCell, id: ExprId) -> (Vec<u64>, u64) {
            arena.with_ref(|arena| match arena.get(id) {
                ExprNode::Linear { coeffs, constant } => {
                    (coeffs.iter().map(|(_, c)| c.to_bits()).collect(), constant.to_bits())
                }
                ExprNode::Const(constant) => (Vec::new(), constant.to_bits()),
                node => panic!("expected a numeric affine node, found {node:?}"),
            })
        }

        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let y = Expr::from_var(&arena, VarId(1));
        let (zero, nan) = (black_box(0.0_f64), black_box(f64::NAN));

        let minus = (-2.0 * x) - 0.0;
        assert_eq!(bits(&arena, minus.id), (vec![(-2.0_f64).to_bits()], (-0.0_f64).to_bits()));

        let plus = (-2.0 * x) - -0.0;
        assert_eq!(bits(&arena, plus.id), (vec![(-2.0_f64).to_bits()], 0.0_f64.to_bits()));

        let owned = (-2.0 * x) + (-1.0 * y);
        assert!(owned.owned);

        let root = owned.id;
        assert_eq!(
            bits(&arena, root),
            (vec![(-2.0_f64).to_bits(), (-1.0_f64).to_bits()], (-0.0_f64).to_bits())
        );

        let owned = owned - 0.0;
        assert_eq!(owned.id, root);
        assert_eq!(bits(&arena, root).1, (-0.0_f64).to_bits());

        let owned = owned - -0.0;
        assert_eq!(owned.id, root);
        assert_eq!(bits(&arena, root).1, 0.0_f64.to_bits());

        let zeroed = x * -0.0;
        assert_eq!(bits(&arena, zeroed.id), (Vec::new(), (zero * -0.0).to_bits()));
        assert_eq!(bits(&arena, zeroed.id).1, (-0.0_f64).to_bits());

        let leaf = x * nan;
        assert_eq!(bits(&arena, leaf.id), (vec![(1.0 * nan).to_bits()], (zero * nan).to_bits()));

        let owned = 2.0 * x + y;
        assert!(owned.owned);

        let scaled = owned * nan;
        assert_eq!(
            bits(&arena, scaled.id),
            (vec![(2.0 * nan).to_bits(), (1.0 * nan).to_bits()], (zero * nan).to_bits())
        );

        let inverse = 1.0 / nan;
        let quotient = x / nan;
        assert_eq!(
            bits(&arena, quotient.id),
            (vec![(1.0 * inverse).to_bits()], (zero * inverse).to_bits())
        );

        let reference = (-2.0 * x) - Expr::constant(&arena, nan);
        let leaf = (-2.0 * x) - nan;
        assert_eq!(bits(&arena, leaf.id), bits(&arena, reference.id));

        let reference = (2.0 * x + y) - Expr::constant(&arena, nan);
        let owned = 2.0 * x + y;
        assert!(owned.owned);

        let root = owned.id;
        let owned = owned - nan;
        assert_eq!(owned.id, root);
        assert_eq!(bits(&arena, root), bits(&arena, reference.id));

        // A constant operand takes the same shortcut and folds to one constant.
        for (value, scalar) in [(-0.0, 0.0), (-0.0, -0.0), (0.0, -0.0), (1.0, nan)] {
            let nodes = arena.__node_count();
            let sum = Expr::constant(&arena, value) + scalar;
            let difference = Expr::constant(&arena, value) - scalar;
            assert_eq!(arena.__node_count(), nodes + 4);

            let sum_reference = Expr::constant(&arena, value) + Expr::constant(&arena, scalar);
            let difference_reference =
                Expr::constant(&arena, value) - Expr::constant(&arena, scalar);
            assert_eq!(bits(&arena, sum.id), (Vec::new(), (value + scalar).to_bits()));
            assert_eq!(bits(&arena, sum.id), bits(&arena, sum_reference.id));
            assert_eq!(bits(&arena, difference.id), bits(&arena, difference_reference.id));
        }
    }

    /// A term whose variable repeats every 40 terms, with an inexact coefficient.
    fn chain_term<'a>(variables: &[VariableHandle<'a>], j: usize) -> Expr<'a, crate::Affine> {
        let index = f64::from(u32::try_from(j).unwrap());
        let coefficient = 0.1 * (index + 1.0) + 1e-3 / (index + 3.0);
        coefficient * variables[j % variables.len()]
    }

    /// Add or subtract term `j` on alternating steps.
    /// Every seventh step adds a constant, and every eleventh step subtracts one.
    fn chain_step<'a>(
        sum: Expr<'a, crate::Affine>,
        variables: &[VariableHandle<'a>],
        j: usize,
    ) -> Expr<'a, crate::Affine> {
        let sum = if j.is_multiple_of(3) {
            sum - chain_term(variables, j)
        } else {
            sum + chain_term(variables, j)
        };

        if j.is_multiple_of(7) {
            sum + 0.37
        } else if j.is_multiple_of(11) {
            sum - 1.0e-3
        } else {
            sum
        }
    }

    /// Bits of the extracted coefficients and constant, and of the value at `point`.
    fn affine_bits(
        arena: &ExprArenaCell,
        id: ExprId,
        point: &[f64],
    ) -> (Vec<(VarId, u64)>, u64, u64) {
        let snapshot = arena.borrow();
        let terms = crate::extract_linear(&snapshot, id).unwrap();
        let coefficients = terms.coeffs.iter().map(|&(var, c)| (var, c.to_bits())).collect();
        let value = evaluate(&snapshot, id, &point).unwrap();
        (coefficients, terms.constant.to_bits(), value.to_bits())
    }

    fn chain_point() -> Vec<f64> {
        (0..40).map(|i| 0.7 + f64::from(i) * 0.013).collect()
    }

    #[test]
    fn long_sums_append_in_place_and_match_nested_sums_bit_for_bit() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();

        let mut flat = chain_term(&variables, 0);
        let mut root = None;
        for j in 1..100 {
            flat = chain_step(flat, &variables, j);
            if j == 32 {
                assert!(arena.with_ref(|a| matches!(a.get(flat.id), ExprNode::Add(_))));
                root = Some(flat.id);
            }
            if let Some(root) = root {
                assert_eq!(flat.id, root, "term {j} must extend the sum in place");
                assert!(flat.owned);
            }
        }
        let flat_nodes = arena.__node_count();

        let mut nested = chain_term(&variables, 0);
        for j in 1..100 {
            nested = chain_step(nested.clone(), &variables, j);
        }
        assert!(arena.__node_count() - flat_nodes > flat_nodes - 40);

        let point = chain_point();
        assert_eq!(affine_bits(&arena, flat.id, &point), affine_bits(&arena, nested.id, &point));
    }

    #[test]
    fn appending_higher_degree_terms_reclassifies_the_sum() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let mut sum = chain_term(&variables, 0);
        for j in 1..40 {
            sum = chain_step(sum, &variables, j);
        }
        let root = sum.id;
        assert_eq!(sum.__class(), crate::ExprClass::Linear);

        let quadratic = sum + variables[1].square();
        assert_eq!(quadratic.id, root);
        assert_eq!(quadratic.__class(), crate::ExprClass::Quadratic);

        let nonlinear = quadratic + variables[2].sin();
        assert_eq!(nonlinear.id, root);
        assert_eq!(nonlinear.__class(), crate::ExprClass::Nonlinear);
    }

    /// Add term `j` on the right (`t + sum`) every fifth step, else as `chain_step`.
    fn mixed_step<'a>(
        sum: Expr<'a, crate::Affine>,
        variables: &[VariableHandle<'a>],
        j: usize,
    ) -> Expr<'a, crate::Affine> {
        if j.is_multiple_of(5) {
            chain_term(variables, j) + sum
        } else {
            chain_step(sum, variables, j)
        }
    }

    #[test]
    fn right_grown_long_sums_wrap_once_then_append_and_match_nested_sums() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();

        let mut flat = chain_term(&variables, 0);
        for j in 1..100 {
            let previous = flat.id;
            flat = mixed_step(flat, &variables, j);
            if j >= 40 {
                assert_eq!(flat.id == previous, !j.is_multiple_of(5), "term {j}");
            }
        }

        let mut nested = chain_term(&variables, 0);
        for j in 1..100 {
            nested = mixed_step(nested.clone(), &variables, j);
        }
        let point = chain_point();
        assert_eq!(affine_bits(&arena, flat.id, &point), affine_bits(&arena, nested.id, &point));
    }

    #[test]
    fn borrowed_operands_build_an_owned_long_sum() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let half = |range: std::ops::Range<usize>| {
            range.map(|j| chain_term(&variables, j)).reduce(|sum, term| sum + term).unwrap()
        };
        let (left, right) = (half(0..20), half(20..40));
        let point = chain_point();
        let left_before = affine_bits(&arena, left.id, &point);
        let right_before = affine_bits(&arena, right.id, &point);

        let sum = &left + &right;
        assert!(arena.with_ref(|a| matches!(a.get(sum.id), ExprNode::Add(_))));
        assert!(sum.owned);

        let root = sum.id;
        let sum = sum + chain_term(&variables, 40) - 0.25;
        assert_eq!(sum.id, root);
        assert_eq!(affine_bits(&arena, left.id, &point), left_before);
        assert_eq!(affine_bits(&arena, right.id, &point), right_before);

        let nested = (left.clone() + right.clone()).clone() + chain_term(&variables, 40);
        let nested = nested.clone() - 0.25;
        assert_ne!(nested.id, root);
        assert_eq!(affine_bits(&arena, sum.id, &point), affine_bits(&arena, nested.id, &point));
    }

    #[test]
    fn sealed_long_sums_take_scalars_through_a_new_parent() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let build = || {
            let mut sum = chain_term(&variables, 0);
            for j in 1..60 {
                sum = chain_step(sum, &variables, j);
            }
            sum
        };

        let sealed = build();
        let root = sealed.id;
        drop(arena.borrow());
        let sealed = sealed + 0.37;
        assert_ne!(sealed.id, root);

        let sealed = sealed - 1.0e-3;
        let flat = build() + 0.37 - 1.0e-3;
        let point = chain_point();
        assert_eq!(affine_bits(&arena, sealed.id, &point), affine_bits(&arena, flat.id, &point));
    }

    #[test]
    fn long_sums_with_quadratic_terms_keep_the_nested_node_kind() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let build = || {
            let mut sum = chain_term(&variables, 0);
            for j in 1..60 {
                sum = chain_step(sum, &variables, j);
            }
            sum
        };

        let flat = build();
        let root = flat.id;
        let flat = flat + 2.5 * variables[3] * variables[4];
        assert_eq!(flat.id, root);

        let nested = build().clone() + 2.5 * variables[3] * variables[4];
        assert_ne!(nested.id, root);

        let snapshot = arena.borrow();
        for id in [flat.id, nested.id] {
            let ExprNode::Add(children) = snapshot.get(id) else { panic!("expected an Add root") };
            assert!(matches!(snapshot.get(*children.last().unwrap()), ExprNode::Quadratic(_)));
        }

        let quadratic = |id| {
            let terms = crate::extract_quadratic(&snapshot, id).unwrap();
            let bits = |c: f64| c.to_bits();
            let linear: Vec<_> = terms.linear().iter().map(|&(v, c)| (v, bits(c))).collect();
            let quadratic: Vec<_> =
                terms.quadratic().iter().map(|&(a, b, c)| (a, b, bits(c))).collect();
            (linear, quadratic, bits(terms.constant()))
        };
        assert_eq!(quadratic(flat.id), quadratic(nested.id));
    }

    #[test]
    fn parameter_terms_extend_long_sums_inside_worker_forks() {
        let mut base = ExprArena::new();
        let ids: Vec<_> = (0..40).map(|i| base.new_param(1.5 + f64::from(i) * 0.1)).collect();
        let arena = ExprArenaCell::new(base);
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let parameters: Vec<_> = ids.into_iter().map(|id| Expr::from_param(&arena, id)).collect();
        let term = |j: usize| {
            if j < 40 {
                chain_term(&variables, j)
            } else {
                parameters[j % 40] * variables[(j * 7) % 40]
            }
        };

        let mut batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let mut forks = vec![arena.__with_fork(snapshot.clone(), || {
            let mut sum = term(0);
            let mut root = None;
            for j in 1..100_usize {
                sum = if j.is_multiple_of(3) { sum - term(j) } else { sum + term(j) };
                if j == 40 {
                    root = Some(sum.id);
                }
                if let Some(root) = root {
                    assert_eq!(sum.id, root, "term {j} must extend the sum in place");
                }
            }
            sum.id
        })];
        drop(snapshot);
        let remaps = batch.merge(&mut forks);
        let flat = remaps[0].apply(forks[0].value);
        drop(batch);

        let mut nested = term(0);
        for j in 1..100_usize {
            nested = if j.is_multiple_of(3) {
                nested.clone() - term(j)
            } else {
                nested.clone() + term(j)
            };
        }
        let point = chain_point();
        assert_eq!(affine_bits(&arena, flat, &point), affine_bits(&arena, nested.id, &point));
    }

    #[test]
    fn consumed_long_iterator_sums_append_in_place() {
        let mut base = ExprArena::new();
        let ids: Vec<_> = (0..40).map(|i| base.new_param(1.5 + f64::from(i) * 0.1)).collect();
        let arena = ExprArenaCell::new(base);
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let parameters: Vec<_> = ids.into_iter().map(|id| Expr::from_param(&arena, id)).collect();
        let parameter_term = |j: usize| parameters[j % 40] * variables[(j * 7) % 40];
        let point = chain_point();

        for parameterized in [false, true] {
            let term = |j: usize| {
                if parameterized { parameter_term(j) } else { chain_term(&variables, j) }
            };
            let sum: Expr<crate::Affine> = (0..60).map(term).sum();
            assert!(sum.owned, "a sum that cannot become a small affine root is owned");

            let root = sum.id;
            let mut flat = sum;
            let mut nested: Expr<crate::Affine> = (0..60).map(term).sum();
            for j in 60..100 {
                flat = if j % 3 == 0 { flat - term(j) } else { flat + term(j) } + 0.37;
                assert_eq!(flat.id, root, "term {j} must extend the sum in place");
                nested =
                    if j % 3 == 0 { nested.clone() - term(j) } else { nested.clone() + term(j) };
                nested = nested.clone() + 0.37;
            }
            assert_eq!(
                affine_bits(&arena, flat.id, &point),
                affine_bits(&arena, nested.id, &point)
            );
        }

        let small: Expr<crate::Affine> = (0..10).map(|j| chain_term(&variables, j)).sum();
        assert!(!small.owned);

        let small = small + chain_term(&variables, 10);
        assert!(arena.with_ref(|a| matches!(a.get(small.id), ExprNode::Linear { .. })));
    }

    #[test]
    fn shared_long_sums_are_not_extended_in_place() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let point = chain_point();
        let build = |terms: usize| {
            let mut sum = chain_term(&variables, 0);
            for j in 1..terms {
                sum = chain_step(sum, &variables, j);
            }
            sum
        };

        let sum = build(60);
        let cloned_root = sum.id;
        let copy = sum.clone();
        let extended = chain_step(sum, &variables, 60);
        assert_ne!(extended.id, cloned_root);

        let borrowed = build(60);
        let borrowed_extension = &borrowed + chain_term(&variables, 60);
        assert_ne!(borrowed_extension.id, borrowed.id);

        let sum = build(60);
        let snapshot_root = sum.id;
        let snapshot = arena.borrow();
        let snapshot_extension = sum - chain_term(&variables, 60);
        assert_ne!(snapshot_extension.id, snapshot_root);
        let from_snapshot = evaluate(&snapshot, snapshot_root, &&point[..]).unwrap().to_bits();
        drop(snapshot);

        let (short, long) = (build(60), build(61));
        let snapshot = arena.borrow();
        let value = |id| evaluate(&snapshot, id, &&point[..]).unwrap().to_bits();
        let expected = value(short.id);
        assert_eq!(value(cloned_root), expected);
        assert_eq!(value(copy.id), expected);
        assert_eq!(value(borrowed.id), expected);
        assert_eq!(value(snapshot_root), expected);
        assert_eq!(from_snapshot, expected);
        assert_eq!(value(extended.id), value(long.id));
    }

    #[test]
    fn long_sums_append_in_place_inside_worker_forks() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let mut batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let mut forks = vec![arena.__with_fork(snapshot.clone(), || {
            let mut sum = chain_term(&variables, 0);
            let mut root = None;
            for j in 1..100 {
                sum = chain_step(sum, &variables, j);
                if j == 32 {
                    root = Some(sum.id);
                }
                if let Some(root) = root {
                    assert_eq!(sum.id, root);
                }
            }
            sum.id
        })];

        drop(snapshot);
        let remaps = batch.merge(&mut forks);
        let flat = remaps[0].apply(forks[0].value);
        drop(batch);

        let mut nested = chain_term(&variables, 0);
        for j in 1..100 {
            nested = chain_step(nested.clone(), &variables, j);
        }
        let point = chain_point();
        assert_eq!(affine_bits(&arena, flat, &point), affine_bits(&arena, nested.id, &point));
    }

    #[test]
    fn compound_assignment_matches_the_consuming_operators_bit_for_bit() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let point = chain_point();
        let mut assigned = 0.5 * variables[0] + variables[1];
        let mut expected = 0.5 * variables[0] + variables[1];
        let mut rebuilt = 0.5 * variables[0] + variables[1];
        for j in 1..100_usize {
            let previous = assigned.id;
            if j.is_multiple_of(3) {
                assigned -= chain_term(&variables, j);
                assigned -= 1.0e-3;
                assigned -= 2;
                expected = expected - chain_term(&variables, j) - 1.0e-3 - 2;
                rebuilt = &(&(&rebuilt + &-&chain_term(&variables, j)) + -1.0e-3) + -2.0;
            } else {
                assigned += &chain_term(&variables, j);
                assigned += 0.37;
                assigned += 1;
                expected = expected + &chain_term(&variables, j) + 0.37 + 1;
                rebuilt = &(&(&rebuilt + &chain_term(&variables, j)) + 0.37) + 1.0;
            }
            assert!(assigned.owned);
            assert_eq!(assigned.id == previous, j != 32, "term {j}");
            assert_eq!(
                affine_bits_unsealed(&arena, assigned.id),
                affine_bits_unsealed(&arena, expected.id),
                "term {j}"
            );
            assert_eq!(
                affine_bits_unsealed(&arena, assigned.id),
                affine_bits_unsealed(&arena, rebuilt.id),
                "term {j}"
            );
        }

        assert_eq!(
            affine_bits(&arena, assigned.id, &point),
            affine_bits(&arena, expected.id, &point)
        );
    }

    /// Extracted bits, read under a guard so that no root is sealed.
    fn affine_bits_unsealed(arena: &ExprArenaCell, id: ExprId) -> (Vec<(VarId, u64)>, u64) {
        let guard = arena.borrow_mut();
        let terms = crate::extract_linear(&guard, id).unwrap();
        (terms.coeffs.iter().map(|&(v, c)| (v, c.to_bits())).collect(), terms.constant.to_bits())
    }

    #[test]
    fn compound_assignment_accepts_each_contained_degree() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let p = arena.borrow_mut().new_param(2.0);
        let p = Expr::from_param(&arena, p);

        let mut constant = Expr::constant(&arena, 1.0);
        constant += p;
        let mut quadratic = x.square();
        let root = quadratic.id;
        quadratic += x;
        quadratic -= x * x * 3.0;
        assert_eq!(quadratic.id, root);
        quadratic += &constant;
        let mut dynamic = x.into_dynamic();
        dynamic += x.sin();
        dynamic -= &quadratic;
        dynamic += 1;

        let value = |id| evaluate(&arena.borrow(), id, &&[3.0][..]).unwrap();
        assert_eq!(value(constant.id).to_bits(), 3.0_f64.to_bits());
        assert_eq!(value(quadratic.id).to_bits(), (-12.0_f64).to_bits());
        assert!((value(dynamic.id) - (3.0 + 3.0_f64.sin() + 12.0 + 1.0)).abs() < 1e-12);
    }

    #[test]
    fn compound_assignment_leaves_clones_borrows_and_snapshots_unchanged() {
        for terms in [5_usize, 60] {
            for share in 0..3 {
                let arena = ExprArenaCell::new(ExprArena::new());
                let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
                let point = chain_point();
                let mut sum = chain_term(&variables, 0);
                for j in 1..terms {
                    sum += chain_term(&variables, j);
                }

                let root = sum.id;
                let before = {
                    let guard = arena.borrow_mut();
                    evaluate(&guard, root, &&point[..]).unwrap().to_bits()
                };

                let (mut alias, mut parent, mut snapshot) = (None, None, None);
                match share {
                    0 => alias = Some(sum.clone()),
                    1 => parent = Some(&sum + 1.0),
                    _ => snapshot = Some(arena.borrow()),
                }

                sum += variables[3];
                sum -= variables[4];
                assert_ne!(sum.id, root);

                if let Some(snapshot) = &snapshot {
                    assert_eq!(evaluate(snapshot, root, &&point[..]).unwrap().to_bits(), before);
                }

                drop(snapshot);
                let current = arena.borrow();
                assert_eq!(evaluate(&current, root, &&point[..]).unwrap().to_bits(), before);
                assert!(alias.is_none_or(|alias| alias.id == root));

                if let Some(parent) = parent {
                    let value = evaluate(&current, parent.id, &&point[..]).unwrap();
                    assert!((value - f64::from_bits(before) - 1.0).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn many_interleaved_sums_keep_growing_in_place() {
        fn grow<'a>(variables: &[VariableHandle<'a>]) -> Vec<Expr<'a, crate::Affine>> {
            let mut sums: Vec<_> = (0..1000).map(|_| chain_term(variables, 0)).collect();
            let mut roots = Vec::new();
            for j in 1..40 {
                for sum in &mut sums {
                    *sum += chain_term(variables, j);
                }
                if j == 32 {
                    roots = sums.iter().map(|sum| sum.id).collect();
                }
            }

            assert!(sums.iter().zip(&roots).all(|(sum, &root)| sum.owned && sum.id == root));
            sums
        }

        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let mut batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let mut forks = vec![arena.__with_fork(snapshot.clone(), || {
            grow(&variables).into_iter().map(|sum| sum.id).collect::<Vec<_>>()
        })];
        drop(snapshot);

        let remaps = batch.merge(&mut forks);
        let forked: Vec<_> = forks[0].value.iter().map(|&id| remaps[0].apply(id)).collect();
        drop(batch);

        let sums = grow(&variables);
        let point = chain_point();
        let expected = affine_bits(&arena, sums[0].id, &point);
        for id in [sums[999].id, forked[0], forked[999]] {
            assert_eq!(affine_bits(&arena, id, &point), expected);
        }
    }

    #[test]
    fn small_subtraction_updates_the_owned_affine_root_in_place() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let y = Expr::from_var(&arena, VarId(1));
        let z = Expr::from_var(&arena, VarId(2));

        let mut e = 2.0 * x + y;
        let root = e.id;
        e -= z;
        e -= 3.0 * x + 0.5 * z;
        e -= Expr::constant(&arena, 4.0);
        assert_eq!(e.id, root);
        assert!(e.owned);

        let one = 1.0_f64.to_bits();
        assert_eq!(
            affine_bits_unsealed(&arena, root),
            (
                vec![
                    (VarId(0), (-1.0_f64).to_bits()),
                    (VarId(1), one),
                    (VarId(2), (-1.5_f64).to_bits())
                ],
                (-4.0_f64).to_bits()
            )
        );

        let mut e = x + y;
        e -= x;
        e -= y;
        assert!(!e.owned);
        assert_eq!(affine_bits_unsealed(&arena, e.id), (Vec::new(), 0.0_f64.to_bits()));

        e += x;
        assert_eq!(affine_bits_unsealed(&arena, e.id).0, [(VarId(0), one)]);

        for constant in [0.0, -0.0] {
            let in_place = ((-2.0 * x) + (-1.0 * y)) - Expr::constant(&arena, constant);
            let copied = &((-2.0 * x) + (-1.0 * y)) + -Expr::constant(&arena, constant);
            assert_eq!(
                affine_bits_unsealed(&arena, in_place.id),
                affine_bits_unsealed(&arena, copied.id)
            );
        }
    }

    #[test]
    fn small_subtraction_and_add_term_create_no_nodes() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let pair = 2.0 * variables[1] + 3.0 * variables[2] - 1.5;
        let wide = variables[..20].iter().fold(1.0 * variables[0], |sum, x| sum + x);
        let cancelled = 0.0 * variables[3];
        for scale in [-1.0, 1.0, 2.5, -0.0, f64::INFINITY] {
            let mut sum = variables[1] + 0.25;
            let mut expected = variables[1] + 0.25;
            let root = sum.id;
            let nodes = arena.with_ref(|a| a.len());
            sum.add_term(scale, variables[0])
                .add_term(scale, &pair)
                .add_term(scale, &wide)
                .add_term(scale, &cancelled);
            sum -= variables[4];
            sum -= &pair;
            sum -= &wide;
            assert_eq!(sum.id, root);
            assert_eq!(arena.with_ref(|a| a.len()), nodes);

            expected += scale * variables[0];
            for term in [&pair, &wide, &cancelled] {
                expected += scale * term;
            }
            for term in [&(1.0 * variables[4]), &pair, &wide] {
                expected += &-term;
            }

            let (actual, expected) =
                (affine_bits_unsealed(&arena, sum.id), affine_bits_unsealed(&arena, expected.id));
            let bits = |bits: u64| if f64::from_bits(bits).is_nan() { u64::MAX } else { bits };
            assert_eq!(bits(actual.1), bits(expected.1), "scale {scale}");
            assert!(
                actual
                    .0
                    .iter()
                    .map(|t| (t.0, bits(t.1)))
                    .eq(expected.0.iter().map(|t| (t.0, bits(t.1)))),
                "scale {scale}"
            );
        }
    }

    #[test]
    fn full_small_sum_merges_existing_variables_and_rejects_new_ones() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let full = || variables[1..32].iter().fold(1.0 * variables[0], |sum, x| sum + x);
        let wide = variables[..10].iter().fold(2.0 * variables[0], |sum, x| sum + x);

        let mut sum = full();
        let root = sum.id;
        sum -= &wide;
        sum -= variables[31];
        assert_eq!(sum.id, root);
        assert_eq!(
            affine_bits_unsealed(&arena, root),
            affine_bits_unsealed(&arena, (&full() + &-&wide + &-variables[31]).id)
        );

        let mut sum = full();
        let root = sum.id;
        let before = affine_bits_unsealed(&arena, root);
        sum -= variables[0] + variables[32] + variables[33];
        assert_ne!(sum.id, root);
        assert_eq!(affine_bits_unsealed(&arena, root), before);
        assert_eq!(sum.owned, arena.with_ref(|a| matches!(a.get(sum.id), ExprNode::Add(_))));

        let terms = affine_bits_unsealed(&arena, sum.id).0;
        assert_eq!(terms.iter().filter(|t| t.1 == (-1.0_f64).to_bits()).count(), 2);
    }

    #[test]
    fn large_sources_merge_in_place_when_the_result_fits() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let large = |variable: fn(u32) -> u32| {
            let coeffs = (0..40).map(|i| (VarId(variable(i)), 0.1 + f64::from(i))).collect();
            let node = ExprNode::Linear { coeffs, constant: 2.5 };
            Expr::<crate::Affine>::from_id(arena.with_mut(|a| a.push_immutable(node)), &arena)
        };
        let (repeated, distinct) = (large(|i| i % 4), large(|i| i));

        let mut sum = variables[1] + variables[7];
        let root = sum.id;
        let nodes = arena.with_ref(|a| a.len());
        sum -= &repeated;
        sum.add_term(0.5, &repeated).add_term(0.0, &distinct);
        assert_eq!(sum.id, root);
        assert_eq!(arena.with_ref(|a| a.len()), nodes);

        let mut expected = variables[1] + variables[7];
        expected += &-&repeated;
        expected += &(0.5 * &repeated);
        assert_eq!(affine_bits_unsealed(&arena, root), affine_bits_unsealed(&arena, expected.id));

        let mut sum = variables[1] + variables[7];
        let root = sum.id;
        let before = affine_bits_unsealed(&arena, root);
        sum -= &distinct;
        assert_ne!(sum.id, root);
        assert_eq!(affine_bits_unsealed(&arena, root), before);
        assert_eq!(affine_bits_unsealed(&arena, sum.id).0.len(), 40);
    }

    #[test]
    fn add_term_shares_its_expression_and_counts_merged_variables() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let over = |range: std::ops::Range<usize>| {
            let first = 1.0 * variables[range.start];
            variables[range.start + 1..range.end].iter().fold(first, |sum, x| sum + x)
        };

        let mut term = over(0..30);
        let shared = term.id;
        let mut overlapping = over(0..5);
        let root = overlapping.id;
        overlapping.add_term(2.0, &term);
        assert_eq!(overlapping.id, root);

        let mut disjoint = over(35..40);
        let root = disjoint.id;
        disjoint.add_term(2.0, &term);
        assert_ne!(disjoint.id, root);

        let before = affine_bits_unsealed(&arena, shared);
        term += variables[0];
        assert_ne!(term.id, shared);
        assert_eq!(affine_bits_unsealed(&arena, shared), before);
    }

    #[test]
    fn scaling_an_owned_root_creates_no_node() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..3).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let (x, y) = (variables[0], variables[1]);
        let constant = Expr::constant(&arena, 3.0);
        let pair = x + 2.0 * y;

        let mut e = 2.0 * x + y + 1.0;
        let mut q = x.square() + x * y + 4.0;
        let (root, quadratic_root) = (e.id, q.id);
        let nodes = arena.with_ref(|a| a.len());
        for _ in 0..3 {
            e *= 1.5;
            e.add_term(1.0, variables[2]);
            e /= 3;
            e *= &constant;
            e /= 2.0;
            e = -e;
            q *= 2.0;
            q.add_term(0.5, y).add_term(-1.0, &pair);
            q /= 4.0;
            q = -q;
        }
        assert_eq!((e.id, q.id), (root, quadratic_root));
        assert_eq!(arena.with_ref(|a| a.len()), nodes);

        let (mut e2, mut q2) = (2.0 * x + y + 1.0, x.square() + x * y + 4.0);
        for _ in 0..3 {
            e2 = &(&e2 * 1.5) + variables[2];
            e2 = &(&(&e2 / 3) * &constant) / 2.0;
            e2 = -&e2;
            q2 = &(&(&q2 * 2.0) + 0.5 * y) - &pair;
            q2 = -&(&q2 / 4.0);
        }
        assert_eq!(affine_bits_unsealed(&arena, root), affine_bits_unsealed(&arena, e2.id));

        let point = &&[2.0, -3.0, 5.0][..];
        let snapshot = arena.borrow();
        assert_eq!(
            evaluate(&snapshot, q.id, point).unwrap(),
            evaluate(&snapshot, q2.id, point).unwrap()
        );
        drop(snapshot);

        let copy = e.clone();
        e *= 2.0;
        assert_ne!(e.id, copy.id);

        let mut zero = x + y + 1.0;
        zero *= 0.0;
        assert!(!zero.owned);
        assert!(arena.with_ref(|a| matches!(a.get(zero.id), ExprNode::Const(0.0))));
    }

    #[test]
    fn the_first_added_term_creates_one_node() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let pair = 3.0 * variables[1] + variables[2] - 1.5;
        let shared = variables[1] + 0.5;
        for left in 0..3 {
            let make = || match left {
                0 => Expr::constant(&arena, 0.25).into_dynamic(),
                1 => variables[1].into_dynamic(),
                _ => shared.clone().into_dynamic(),
            };
            for scale in [2.0, -0.1, 0.0] {
                let mut sum = make();
                let nodes = arena.with_ref(|a| a.len());
                sum.add_term(scale, &pair);
                assert_eq!(arena.with_ref(|a| a.len()), nodes + 1);
                let root = sum.id;
                sum.add_term(scale, variables[3]);
                assert_eq!(sum.id == root, sum.owned);
                let mut expected = make();
                expected += scale * &pair;
                expected += scale * variables[3];
                let point = chain_point();
                assert_eq!(
                    affine_bits(&arena, sum.id, &point),
                    affine_bits(&arena, expected.id, &point)
                );
            }
        }

        assert_eq!(affine_bits_unsealed(&arena, shared.id).0.len(), 1);
    }

    #[test]
    fn add_term_matches_the_operators_for_quadratic_and_dynamic_sums() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let p = arena.borrow_mut().new_param(2.0);
        let p = Expr::from_param(&arena, p);
        let (x, y) = (variables[0], variables[1]);
        let long = variables.iter().fold(1.0 * x, |sum, x| sum + x);
        let terms = [
            x.into_dynamic(),
            (2.0 * x - y + 3.0).into_dynamic(),
            (x * y + x).into_dynamic(),
            long.into_dynamic(),
            (p * y).into_dynamic(),
            x.sin().into_dynamic(),
            Expr::constant(&arena, 4.0).into_dynamic(),
        ];
        let point: Vec<_> = (0..40).map(|i| 0.5 + f64::from(i)).collect();
        let value = |e: &Expr<'_>| evaluate(&arena.borrow(), e.id, &&point[..]).unwrap();
        for start in &terms {
            for left in &terms {
                for right in &terms {
                    let mut sum = start.clone();
                    let mut expected = start.clone();
                    for term in [left, right, left] {
                        sum.add_term(-0.5, term);
                        expected += -0.5 * term;
                    }
                    assert_eq!(value(&sum), value(&expected));
                    assert_eq!(sum.__class(), expected.__class());
                }
            }
        }

        let mut cost = x * y;
        let root = cost.id;
        let square = y.square();
        let nodes = arena.with_ref(|a| a.len());
        for &variable in &variables {
            cost.add_term(2.0, variable).add_term(-1.0, &square);
        }

        assert_eq!(cost.id, root);
        assert_eq!(arena.with_ref(|a| a.len()), nodes);

        let mut total = p + 1.0;
        total.add_term(2.0, p);
        assert_eq!(evaluate(&arena.borrow(), total.id, &&point[..]).unwrap(), 7.0);
    }

    #[test]
    fn a_rejected_operation_keeps_the_cached_variable() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let other = ExprArenaCell::new(ExprArena::new());
        let foreign = Expr::from_var(&other, VarId(0));
        let mut e = Expr::from_var(&arena, VarId(3)).into_dynamic();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| e += foreign));
        assert!(result.is_err());
        assert_eq!(e.cached_var_id(), Some(VarId(3)));
    }

    #[test]
    fn add_term_matches_the_scaled_sum_for_long_symbolic_and_cancelled_operands() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let p = arena.borrow_mut().new_param(2.0);
        let p = Expr::from_param(&arena, p);
        let point = chain_point();
        let long = variables.iter().fold(1.0 * variables[0], |sum, x| sum + x);

        let mut sum = Expr::constant(&arena, 0.0) + 0.0 * variables[0];
        let mut expected = Expr::constant(&arena, 0.0) + 0.0 * variables[0];
        for j in 0..100 {
            let term = chain_term(&variables, j);
            sum.add_term(-0.75, &term);
            expected += -0.75 * term;
        }
        let root = sum.id;
        sum.add_term(3.0, &long).add_term(0.5, p).add_term(-1.0, p * variables[2]);
        assert_eq!(sum.id, root);
        assert!(sum.owned);

        expected += 3.0 * &long;
        expected += 0.5 * p;
        expected += -1.0 * (p * variables[2]);
        assert_eq!(affine_bits(&arena, sum.id, &point), affine_bits(&arena, expected.id, &point));

        let mut sum = variables[0] + variables[1];
        let copy = sum.clone();
        sum.add_term(-1.0, variables[0]).add_term(-1.0, variables[1]);
        assert_eq!(affine_bits(&arena, copy.id, &point).0.len(), 2);
        assert_eq!(affine_bits(&arena, sum.id, &point).0, []);
        assert!(!sum.owned);
    }

    #[test]
    fn subtraction_and_add_term_update_roots_inside_a_worker_fork() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..4).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let shared = 3.0 * variables[2] + 1.0;
        let batch = arena.__begin_batch();
        let fork = arena.__with_fork(batch.snapshot(), || {
            let local = 5.0 * variables[3] + 2.0;
            let mut sum = variables[0] + variables[1];
            let root = sum.id;
            let nodes = arena.with_mut(|a| a.len());
            sum -= &shared;
            sum -= &local;
            sum.add_term(2.0, &shared).add_term(2.0, &local);
            assert_eq!(sum.id, root);
            assert_eq!(arena.with_mut(|a| a.len()), nodes);

            arena.with_mut(|a| match a.get(root) {
                ExprNode::Linear { coeffs, constant } => (coeffs.clone(), *constant),
                _ => panic!("the root must stay affine"),
            })
        });

        let expected = vec![(VarId(0), 1.0), (VarId(1), 1.0), (VarId(2), 3.0), (VarId(3), 5.0)];
        assert_eq!(fork.value, (expected, 3.0));
    }

    #[test]
    fn a_long_sum_minus_its_clone_cancels() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        for terms in [5, 40] {
            let mut sum = variables[1..terms].iter().fold(1.0 * variables[0], |sum, x| sum + x);
            sum -= sum.clone();
            let bits = affine_bits(&arena, sum.id, &chain_point());
            assert!(bits.0.iter().all(|term| term.1 == 0.0_f64.to_bits()));
            assert_eq!(f64::from_bits(bits.2), 0.0);
        }
    }

    #[test]
    fn scalar_assignment_matches_the_operators_for_each_degree() {
        fn check<'a, D: Degree<Computed = D>>(make: impl Fn() -> Expr<'a, D>, expected: f64) {
            let mut e = make();
            e *= 2.0;
            e /= 4;
            e += 1.0;
            e -= 3;
            e *= -1;
            e /= 0.5;
            let actual = evaluate(&e.arena.borrow(), e.id, &&[3.0][..]).unwrap();
            let expected = -(expected * 2.0 / 4.0 + 1.0 - 3.0) / 0.5;
            assert!((actual - expected).abs() < 1e-12);
        }

        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        check(|| Expr::constant(&arena, 3.0), 3.0);
        check(|| 2.0 * x + 1.0, 7.0);
        check(|| x.square() + x, 12.0);
        check(|| x.sin(), 3.0_f64.sin());
        check(|| x.square().into_dynamic(), 9.0);

        let mut e = 2.0 * x + 1.0;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| e /= 0.0));
        assert!(result.is_err());
        assert_eq!(evaluate(&arena.borrow(), e.id, &&[3.0][..]).unwrap(), 7.0);
    }

    #[test]
    fn rejected_compound_assignment_keeps_the_left_operand_and_its_ownership() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let other = ExprArenaCell::new(ExprArena::new());
        let variables: Vec<_> = (0..40).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let foreign = Expr::from_var(&other, VarId(0));
        for terms in [2, 40] {
            let mut e = variables[1..terms].iter().fold(1.0 * variables[0], |sum, x| sum + x);
            let root = e.id;
            let before = affine_bits_unsealed(&arena, root);
            for operation in 0..3 {
                let result =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match operation {
                        0 => e += foreign,
                        1 => e -= foreign,
                        _ => drop(e.add_term(2.0, foreign)),
                    }));
                assert!(result.is_err());
                assert_eq!(affine_bits_unsealed(&arena, e.id), before);
            }

            e += variables[0];
            e -= variables[0];
            assert_eq!(e.id, root);
            assert_eq!(affine_bits_unsealed(&arena, root).0, before.0);
        }
    }

    #[test]
    fn a_panic_during_construction_releases_the_left_operand() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let mut e = 2.0 * x + 1.0;
        let root = e.id;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let lhs = e.take_operand();
            e = build_unary(Operand::owned(lhs), |_, _| panic!("construction failed"));
        }));
        assert!(result.is_err());

        e += x;
        assert_ne!(e.id, root);
        assert_eq!(evaluate(&arena.borrow(), root, &&[3.0][..]).unwrap(), 7.0);
        assert_eq!(evaluate(&arena.borrow(), e.id, &&[3.0][..]).unwrap(), 10.0);
    }
}
