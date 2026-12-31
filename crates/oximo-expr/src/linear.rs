use std::borrow::Cow;

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::{SmallVec, smallvec};

use crate::arena::{
    ArenaAccess, Children, ConstructionResult, ExprArena, ExprId, ExprNode, UnaryOp, VarId,
};
use crate::coeff_accum::CoeffAccum;
use crate::constant::ConstantValues;

const MAX_EAGER_COEFFICIENTS: usize = 32;
const MAX_EAGER_NODES: usize = 64;
const MAX_DIRECT_AFFINE_CONTRIBUTIONS: usize = 2;

/// Stack-backed merging avoids a hash table and per-variable vectors for the
/// small numeric expressions that dominate scalar model construction.
pub(crate) struct SmallLinear {
    coeffs: SmallVec<[(VarId, f64); MAX_EAGER_COEFFICIENTS]>,
    constant: f64,
}

impl SmallLinear {
    fn new() -> Self {
        Self { coeffs: SmallVec::new(), constant: 0.0 }
    }

    fn add(&mut self, var: VarId, coefficient: f64) -> bool {
        if let Some((_, value)) = self.coeffs.iter_mut().find(|(v, _)| *v == var) {
            *value += coefficient;
        } else {
            if self.coeffs.len() == MAX_EAGER_COEFFICIENTS {
                return false;
            }
            self.coeffs.push((var, coefficient));
        }
        true
    }

    fn terminal(&mut self, node: &ExprNode) -> bool {
        match node {
            ExprNode::Const(c) => self.constant += c,
            ExprNode::Var(v) => {
                if !self.add(*v, 1.0) {
                    return false;
                }
                self.constant += 0.0;
            }
            ExprNode::Linear { coeffs, constant } => {
                for &(var, coefficient) in coeffs {
                    if !self.add(var, coefficient) {
                        return false;
                    }
                }
                self.constant += constant;
            }
            _ => return false,
        }
        true
    }

    fn operand(&mut self, arena: &(impl ArenaAccess + ?Sized), node: &ExprNode) -> bool {
        if let ExprNode::Add(children) = node {
            // We use wide flat numeric prefix because it is cheap if its
            // merged support is small.
            let mut segment = Self::new();
            for &child in children {
                if !segment.terminal(arena.get(child)) {
                    return false;
                }
            }
            self.constant += segment.constant;
            for (var, coefficient) in segment.coeffs {
                if !self.add(var, coefficient) {
                    return false;
                }
            }
            true
        } else {
            let ok = self.terminal(node);
            // Direct leaves have not gone through a sum's initial +0.
            self.constant = match node {
                ExprNode::Const(c) | ExprNode::Linear { constant: c, .. } => *c,
                _ => self.constant,
            };
            ok
        }
    }

    fn push(self, arena: &mut (impl ArenaAccess + ?Sized)) -> ConstructionResult {
        let mut coeffs = self.coeffs.into_vec();
        coeffs.retain(|(_, coefficient)| *coefficient != 0.0);
        if coeffs.is_empty() {
            let id = arena.constant(self.constant);
            return ConstructionResult::from_arena(arena, id);
        }
        let id = arena.push_owned(ExprNode::Linear { coeffs, constant: self.constant });
        ConstructionResult::from_arena(arena, id)
    }

    fn write_into(self, destination: NormalizedLinearMut<'_>) {
        let ExprNode::Linear { coeffs, constant } = destination.node else { unreachable!() };
        coeffs.clear();
        coeffs.extend(self.coeffs.into_iter().filter(|(_, value)| *value != 0.0));
        *constant = self.constant;
        if coeffs.is_empty() {
            *destination.node = ExprNode::Const(self.constant);
        }
    }
}

/// Mutable view of a bounded affine root with unique coefficient variables.
/// Its private fields keep raw, potentially duplicate-bearing `Linear` nodes
/// out of the specialized merge methods.
pub(crate) struct NormalizedLinearMut<'a> {
    node: &'a mut ExprNode,
}

impl<'a> NormalizedLinearMut<'a> {
    /// The arena must establish root ownership before creating this view.
    pub(crate) fn from_owned_root(node: &'a mut ExprNode) -> Option<Self> {
        let ExprNode::Linear { coeffs, .. } = node else { return None };
        if coeffs.len() > MAX_EAGER_COEFFICIENTS {
            return None;
        }
        debug_assert!(
            coeffs
                .iter()
                .enumerate()
                .all(|(i, (var, _))| { coeffs[..i].iter().all(|(previous, _)| previous != var) }),
            "owned affine roots must have unique variables"
        );
        Some(Self { node })
    }

    /// Directly update small sources, while stage larger merges on the stack.
    pub(crate) fn accumulate(self, source: &ExprNode, destination_is_left: bool) -> Option<()> {
        let destination = self.node;
        let variable;
        let (source_coeffs, source_constant) = match source {
            ExprNode::Const(value) => (&[][..], *value),
            ExprNode::Var(var) => {
                variable = [(*var, 1.0)];
                (&variable[..], 0.0)
            }
            ExprNode::Linear { coeffs, constant } => (&coeffs[..], *constant),
            _ => return None,
        };
        let ExprNode::Linear { coeffs, constant } = destination else { return None };
        if source_coeffs.len() > MAX_DIRECT_AFFINE_CONTRIBUTIONS {
            let staged = stage_linear_merge(coeffs, *constant, source, destination_is_left)?;
            staged.write_into(Self { node: destination });
            return Some(());
        }

        if destination_is_left {
            if coeffs.len() + source_coeffs.len() <= MAX_EAGER_COEFFICIENTS {
                for &(var, coefficient) in source_coeffs {
                    if let Some((_, value)) =
                        coeffs.iter_mut().find(|(existing, _)| *existing == var)
                    {
                        *value += coefficient;
                    } else {
                        coeffs.push((var, coefficient));
                    }
                }
            } else {
                // Retain destination slots from preflight.
                let original_len = coeffs.len();
                let mut slots = [0; MAX_DIRECT_AFFINE_CONTRIBUTIONS];
                let mut added = SmallVec::<[VarId; MAX_DIRECT_AFFINE_CONTRIBUTIONS]>::new();
                for (index, &(var, _)) in source_coeffs.iter().enumerate() {
                    slots[index] = if let Some(slot) =
                        coeffs.iter().position(|(existing, _)| *existing == var)
                    {
                        slot
                    } else if let Some(slot) = added.iter().position(|existing| *existing == var) {
                        original_len + slot
                    } else {
                        if original_len + added.len() == MAX_EAGER_COEFFICIENTS {
                            return None;
                        }
                        added.push(var);
                        original_len + added.len() - 1
                    };
                }

                coeffs.reserve(added.len());
                for (index, &(var, coefficient)) in source_coeffs.iter().enumerate() {
                    if slots[index] < coeffs.len() {
                        coeffs[slots[index]].1 += coefficient;
                    } else {
                        coeffs.push((var, coefficient));
                    }
                }
            }
            *constant += source_constant;
        } else {
            accumulate_small_right(coeffs, constant, source_coeffs, source_constant)?;
        }
        finish_linear_accumulation(destination);

        Some(())
    }

    /// Add `scale * source` on the right.
    ///  Returns `None` without changing the root if they cannot be merged.
    pub(crate) fn accumulate_scaled(self, source: &ExprNode, scale: f64) -> Option<()> {
        // `e - nan` gives a NaN of the same sign for a scalar and an expression.
        #[expect(clippy::float_cmp, reason = "only the exact subtraction scale negates")]
        let negate = scale == -1.0;
        let scaled = |value: f64| if negate { -value } else { value * scale };
        let single;
        let (source_coeffs, source_constant) = match source {
            ExprNode::Var(var) => {
                single = [(*var, 1.0)];
                (&single[..], 0.0)
            }
            _ => leaf_terms(source)?,
        };
        let terms = source_coeffs
            .iter()
            .map(|&(var, coefficient)| (var, scaled(coefficient)))
            .filter(|&(_, coefficient)| coefficient != 0.0);

        let destination = self.node;
        let ExprNode::Linear { coeffs, constant } = destination else { return None };
        if coeffs.len() + source_coeffs.len() > MAX_EAGER_COEFFICIENTS {
            let mut staged = SmallLinear::new();
            staged.coeffs.extend_from_slice(coeffs);
            for (var, coefficient) in terms {
                if !staged.add(var, coefficient) {
                    return None;
                }
            }
            staged.constant = *constant + scaled(source_constant);
            staged.write_into(Self { node: destination });
            return Some(());
        }

        for (var, coefficient) in terms {
            if let Some((_, value)) = coeffs.iter_mut().find(|(existing, _)| *existing == var) {
                *value += coefficient;
            } else {
                coeffs.push((var, coefficient));
            }
        }

        *constant += scaled(source_constant);
        finish_linear_accumulation(destination);

        Some(())
    }

    /// The arena handles this case separately so all other merges use disjoint borrows.
    pub(crate) fn double(self) -> Option<()> {
        let destination = self.node;
        let ExprNode::Linear { coeffs, constant } = destination else { return None };
        for (_, value) in coeffs {
            *value += *value;
        }

        *constant += *constant;
        finish_linear_accumulation(destination);

        Some(())
    }
}

/// Accumulate `value` into an owned affine root, returning whether it remains
/// `Linear`.
pub(crate) fn accumulate_constant_in_place(node: &mut ExprNode, value: f64) -> Option<bool> {
    NormalizedLinearMut::from_owned_root(&mut *node)?.accumulate(&ExprNode::Const(value), true)?;
    Some(matches!(node, ExprNode::Linear { .. }))
}

/// Scale an owned affine root, returning whether it remains `Linear`.
pub(crate) fn scale_in_place(node: &mut ExprNode, scale: f64) -> Option<bool> {
    let NormalizedLinearMut { node } = NormalizedLinearMut::from_owned_root(node)?;
    let ExprNode::Linear { coeffs, constant } = &mut *node else { return None };
    for (_, coefficient) in coeffs {
        *coefficient *= scale;
    }
    *constant *= scale;
    finish_linear_accumulation(node);

    Some(matches!(node, ExprNode::Linear { .. }))
}

/// Coefficients and constant of a constant or `Linear` node.
fn leaf_terms(node: &ExprNode) -> Option<(&[(VarId, f64)], f64)> {
    match node {
        ExprNode::Const(value) => Some((&[], *value)),
        ExprNode::Linear { coeffs, constant } => Some((coeffs, *constant)),
        _ => None,
    }
}

/// Build `lhs + scale * rhs` as one owned root.
/// Returns `None` if an operand is not a numeric leaf
/// or the result has too many variables.
pub(crate) fn add_scaled_leaves(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: ExprId,
    rhs: ExprId,
    scale: f64,
) -> Option<ExprId> {
    let left = arena.get(lhs);
    if !numeric_leaf(left) {
        return None;
    }

    let single;
    let (coeffs, constant) = match arena.get(rhs) {
        ExprNode::Var(var) => {
            single = [(*var, 1.0)];
            (&single[..], 0.0)
        }
        right => leaf_terms(right)?,
    };

    let mut sum = SmallLinear::new();
    if !sum.operand(arena, left) {
        return None;
    }

    for &(var, coefficient) in coeffs {
        let coefficient = coefficient * scale;
        if coefficient != 0.0 && !sum.add(var, coefficient) {
            return None;
        }
    }
    sum.constant += constant * scale;

    Some(sum.push(arena).id)
}

/// Merge a small left operand while preserving the right buffer's allocation.
#[inline]
fn accumulate_small_right(
    coeffs: &mut Vec<(VarId, f64)>,
    constant: &mut f64,
    source_coeffs: &[(VarId, f64)],
    source_constant: f64,
) -> Option<()> {
    // Record source and destination slots and update these slots as entries move.
    let mut prefix = SmallVec::<[(usize, Option<usize>); MAX_DIRECT_AFFINE_CONTRIBUTIONS]>::new();
    let mut added = 0;
    for (index, &(var, _)) in source_coeffs.iter().enumerate() {
        if prefix.iter().any(|&(previous, _)| source_coeffs[previous].0 == var) {
            continue;
        }

        let slot = coeffs.iter().position(|(existing, _)| *existing == var);
        if slot.is_none() {
            added += 1;
        }
        if coeffs.len() + added > MAX_EAGER_COEFFICIENTS {
            return None;
        }
        prefix.push((index, slot));
    }

    coeffs.reserve(added);
    for output in 0..prefix.len() {
        let (first, slot) = prefix[output];
        let (var, value) = source_coeffs[first];
        let original_right = if let Some(original) = slot {
            let original_value = coeffs[original].1;
            coeffs[output..=original].rotate_right(1);
            coeffs[output].1 = value;
            for (_, remaining) in &mut prefix[output + 1..] {
                if let Some(index) = remaining
                    && *index < original
                {
                    *index += 1;
                }
            }

            Some(original_value)
        } else {
            coeffs.insert(output, (var, value));
            for (_, remaining) in &mut prefix[output + 1..] {
                if let Some(index) = remaining {
                    *index += 1;
                }
            }

            None
        };

        // Normalize the left operand before adding the original right
        // coefficient.
        for &(duplicate, coefficient) in &source_coeffs[first + 1..] {
            if duplicate == var {
                coeffs[output].1 += coefficient;
            }
        }
        if let Some(value) = original_right {
            coeffs[output].1 += value;
        }
    }

    let original_constant = *constant;
    *constant = source_constant;
    *constant += original_constant;

    // LLVM may commute the scalar addition when both operands are NaNs.
    if source_constant.is_nan() && original_constant.is_nan() {
        *constant = original_constant + 0.0;
    }

    Some(())
}

/// The original bounded staging path preserves normalization order.
fn stage_linear_merge(
    destination: &[(VarId, f64)],
    constant: f64,
    source: &ExprNode,
    destination_is_left: bool,
) -> Option<SmallLinear> {
    let mut result = SmallLinear::new();
    if destination_is_left {
        result.coeffs.extend_from_slice(destination);
        result.constant = constant;
        return result.terminal(source).then_some(result);
    }
    if !result.terminal(source) {
        return None;
    }

    result.constant = match source {
        ExprNode::Const(value) | ExprNode::Linear { constant: value, .. } => *value,
        _ => result.constant,
    };
    let prefix = result.coeffs.len();
    for &(var, coefficient) in destination {
        if let Some((_, value)) =
            result.coeffs[..prefix].iter_mut().find(|(existing, _)| *existing == var)
        {
            *value += coefficient;
        } else {
            if result.coeffs.len() == MAX_EAGER_COEFFICIENTS {
                return None;
            }
            result.coeffs.push((var, coefficient));
        }
    }
    result.constant += constant;

    Some(result)
}

fn finish_linear_accumulation(destination: &mut ExprNode) {
    let ExprNode::Linear { coeffs, constant } = destination else { unreachable!() };
    coeffs.retain(|(_, coefficient)| *coefficient != 0.0);
    if coeffs.is_empty() {
        *destination = ExprNode::Const(*constant);
    }
}

/// Coefficients of a linear expression: `sum(coeff * var) + constant`.
///
/// The coefficient storage borrows directly from an [`ExprNode::Linear`] when
/// possible and owns coefficients that must be synthesized while walking an
/// expression tree. Call [`LinearTerms::into_owned`] before storing extracted
/// terms beyond the lifetime of their [`ExprArena`].
#[derive(Clone, Debug, Default)]
pub struct LinearTerms<'a> {
    pub coeffs: Cow<'a, [(VarId, f64)]>,
    pub constant: f64,
}

impl<'a> LinearTerms<'a> {
    /// Construct linear terms with owned coefficient storage.
    pub fn owned(coeffs: Vec<(VarId, f64)>, constant: f64) -> Self {
        Self { coeffs: Cow::Owned(coeffs), constant }
    }

    /// Construct linear terms borrowing coefficient storage.
    pub fn borrowed(coeffs: &'a [(VarId, f64)], constant: f64) -> Self {
        Self { coeffs: Cow::Borrowed(coeffs), constant }
    }

    /// Detach these terms from their borrowed source.
    ///
    /// This does not allocate when the coefficient storage is already owned.
    pub fn into_owned(self) -> LinearTerms<'static> {
        LinearTerms { coeffs: Cow::Owned(self.coeffs.into_owned()), constant: self.constant }
    }
}

/// Try to interpret `id` as a linear expression. Returns `None` for any
/// nonlinear node (Mul of two non-constants, Pow, transcendentals, ...).
///
/// When `resolve_params` is set, an [`ExprNode::Param`] folds to its current
/// arena value and counts as a constant.
#[cfg(test)]
fn recursive_linear<'a, A: ArenaAccess + ?Sized>(
    arena: &'a A,
    id: ExprId,
    resolve_params: bool,
) -> Option<LinearTerms<'a>> {
    let constant = || {
        crate::constant::constant_value_access(arena, id, resolve_params)
            .filter(|value| value.is_finite())
            .map(|value| LinearTerms::borrowed(&[], value))
    };
    match arena.get(id) {
        ExprNode::Const(c) => Some(LinearTerms::borrowed(&[], *c)),
        ExprNode::Param(p) if resolve_params => {
            Some(LinearTerms::borrowed(&[], arena.param_value(*p)))
        }
        ExprNode::Var(v) => {
            Some(LinearTerms { coeffs: Cow::Owned(vec![(*v, 1.0)]), constant: 0.0 })
        }
        ExprNode::Linear { coeffs, constant } => Some(LinearTerms::borrowed(coeffs, *constant)),
        ExprNode::Quadratic(q) if q.quadratic.is_empty() => {
            Some(LinearTerms::borrowed(q.linear(), q.constant()))
        }
        ExprNode::Unary(UnaryOp::Neg, inner) => {
            let inner = *inner;
            recursive_linear(arena, inner, resolve_params).map(|t| {
                let mut coeffs = t.coeffs.into_owned();
                for (_, c) in &mut coeffs {
                    *c = -*c;
                }
                LinearTerms { coeffs: Cow::Owned(coeffs), constant: -t.constant }
            })
        }
        ExprNode::Add(children) => {
            let mut acc = CoeffAccum::with_capacity(children.len() * 4);
            let mut constant = 0.0;
            for &child in children {
                let t = recursive_linear(arena, child, resolve_params)?;
                acc.extend_from_slice(&t.coeffs);
                constant += t.constant;
            }
            Some(LinearTerms::owned(acc.into_coeffs(), constant))
        }
        ExprNode::Mul(children) => {
            let mut product = LinearTerms::borrowed(&[], 1.0);
            for &child in children {
                let factor = recursive_linear(arena, child, resolve_params)?;
                let (terms, scalar) = split_scalar(product, factor)?;
                product = scale_extracted(terms, scalar, resolve_params, |value| value * scalar)?;
            }
            Some(product)
        }
        ExprNode::Pow(base, exp) => {
            let ExprNode::Const(exponent) = *arena.get(*exp) else { return constant() };
            if !exponent.is_finite()
                || (exponent - exponent.round()).abs() >= f64::EPSILON
                || exponent < 0.0
            {
                return constant();
            }
            if exponent.round() == 0.0 {
                return Some(LinearTerms::borrowed(&[], 1.0));
            }
            let terms = recursive_linear(arena, *base, resolve_params)?;
            affine_power(terms, exponent.round(), resolve_params)
        }
        ExprNode::Div(numerator, denominator) => {
            let divisor =
                crate::constant::constant_value_access(arena, *denominator, resolve_params)
                    .filter(|divisor| divisor.is_finite() && *divisor != 0.0)?;
            let terms = recursive_linear(arena, *numerator, resolve_params)?;
            scale_extracted(terms, divisor, resolve_params, |value| value / divisor)
        }
        _ => constant(),
    }
}

struct LinearFolder<'a, 'b, A: ?Sized> {
    arena: &'a A,
    resolve_params: bool,
    root: ExprId,
    // Decide lazily so flat sums keep their allocation-free traversal setup.
    flatten_sums: &'b std::cell::Cell<Option<bool>>,
    sum_magnitude: &'b std::cell::Cell<f64>,
    constants: &'b ConstantValues,
    part: bool,
}

// Keep the wide-sum loop independent of the larger deferred fold state.
fn flat_scaled_var<A: ArenaAccess + ?Sized>(
    arena: &A,
    children: &[ExprId],
    resolve_params: bool,
) -> Option<(VarId, f64)> {
    let [left, right] = children else { return None };
    let scalar = |id| match arena.get(id) {
        ExprNode::Const(value) => Some(*value),
        ExprNode::Param(param) if resolve_params => Some(arena.param_value(*param)),
        _ => None,
    };
    match (arena.get(*left), arena.get(*right)) {
        (_, ExprNode::Var(var)) => Some((*var, 1.0 * scalar(*left)?)),
        (ExprNode::Var(var), _) => Some((*var, 1.0 * scalar(*right)?)),
        _ => None,
    }
}

#[inline(never)]
fn flat_linear<'a, A: ArenaAccess + ?Sized>(
    arena: &'a A,
    children: &[ExprId],
    resolve_params: bool,
) -> Option<LinearTerms<'a>> {
    let terminal = |id| match arena.get(id) {
        ExprNode::Const(_) | ExprNode::Var(_) | ExprNode::Linear { .. } => true,
        ExprNode::Param(_) => resolve_params,
        ExprNode::Mul(children) => flat_scaled_var(arena, children, resolve_params).is_some(),
        _ => false,
    };
    if children.first().is_some_and(|&id| !terminal(id))
        || children.last().is_some_and(|&id| !terminal(id))
    {
        return None;
    }
    let mut acc = CoeffAccum::with_capacity(children.len());
    let mut constant = 0.0;
    for &child in children {
        match arena.get(child) {
            ExprNode::Var(var) => {
                acc.add(*var, 1.0);
                constant += 0.0;
            }
            ExprNode::Const(value) => constant += value,
            ExprNode::Param(param) if resolve_params => constant += arena.param_value(*param),
            ExprNode::Linear { coeffs, constant: value } => {
                if let [(var, coefficient)] = coeffs.as_slice() {
                    acc.add(*var, *coefficient);
                } else {
                    acc.extend_from_slice(coeffs);
                }
                constant += value;
            }
            ExprNode::Mul(children) => {
                let (var, scalar) = flat_scaled_var(arena, children, resolve_params)?;
                acc.add(var, 1.0 * scalar);
                constant += 0.0 * scalar;
            }
            _ => return None,
        }
    }
    Some(LinearTerms::owned(acc.into_coeffs(), constant))
}

/// Fast path for [`flat_linear`] on large sums containing unshared nested
/// sums. Inlines them using the same accumulation order as
/// [`LinearFolder::inline`], preserving bit-identical results.
///
/// Falls back to the general fold for other cases or non-finite results.
#[inline(never)]
fn nested_flat_linear<'a, A: ArenaAccess + ?Sized>(
    arena: &'a A,
    root: ExprId,
    children: &'a [ExprId],
    resolve_params: bool,
) -> Option<LinearTerms<'a>> {
    let supported = |id| match arena.get(id) {
        ExprNode::Const(_) | ExprNode::Var(_) | ExprNode::Linear { .. } | ExprNode::Add(_) => true,
        ExprNode::Param(_) => resolve_params,
        ExprNode::Mul(children) => flat_scaled_var(arena, children, resolve_params).is_some(),
        _ => false,
    };

    if !children.first().is_some_and(|&id| supported(id))
        || !children.last().is_some_and(|&id| supported(id))
    {
        return None;
    }

    // Size for the direct nested sums too. The hint is capped at the arena size.
    let capacity = children
        .iter()
        .fold(children.len(), |n, &id| match arena.get(id) {
            ExprNode::Add(inner) => n.saturating_add(inner.len()),
            _ => n,
        })
        .min(arena.len());
    let mut acc = CoeffAccum::<f64>::with_capacity(capacity);
    let mut constant = 0.0;

    // The fold's magnitude bound.
    let mut magnitude = 0.0_f64;
    let mut frames = Vec::new();
    let mut inlined = FxHashSet::default();
    let mut flatten = None;
    let mut rest = children;

    loop {
        let Some((&child, tail)) = rest.split_first() else {
            let Some((next, previous)) = frames.pop() else { break };
            constant += previous;
            rest = next;
            continue;
        };
        rest = tail;
        match arena.get(child) {
            ExprNode::Var(var) => {
                acc.add(*var, 1.0);
                constant += 0.0;
                magnitude += 1.0;
            }
            ExprNode::Const(value) => {
                constant += value;
                magnitude += value.abs();
            }
            ExprNode::Param(param) if resolve_params => {
                let value = arena.param_value(*param);
                constant += value;
                magnitude += value.abs();
            }
            ExprNode::Linear { coeffs, constant: value } => {
                if let [(var, coefficient)] = coeffs.as_slice() {
                    acc.add(*var, *coefficient);
                } else {
                    acc.extend_from_slice(coeffs);
                }
                constant += value;
                magnitude += value.abs() + coeffs.iter().map(|(_, c)| c.abs()).sum::<f64>();
            }
            ExprNode::Mul(factors) => {
                // The fold scales the variable's terms, then accepts them.
                let (var, scalar) = flat_scaled_var(arena, factors, resolve_params)?;
                let coefficient = 1.0 * scalar;
                let value = 0.0 * scalar;
                acc.add(var, coefficient);
                constant += value;
                magnitude += value.abs() + coefficient.abs();
            }
            ExprNode::Add(inner) => {
                // The fold computes a shared or small sum on its own instead.
                let flatten =
                    *flatten.get_or_insert_with(|| !bounded_affine(arena, &[root], resolve_params));
                if !flatten || !inlined.insert(child) {
                    return None;
                }
                frames.push((rest, constant));
                constant = 0.0;
                rest = inner;
                if frames.len() > 1 {
                    acc.reserve(inner.len());
                }
            }
            _ => return None,
        }
    }

    let coeffs = acc.into_coeffs();
    if !magnitude.is_finite() || !constant.is_finite() || coeffs.iter().any(|(_, c)| !c.is_finite())
    {
        return None;
    }

    Some(LinearTerms::owned(coeffs, constant))
}

enum LinearState<'a> {
    Sum { rest: &'a [ExprId], pending: crate::fold::SumFrames<'a>, acc: CoeffAccum, constant: f64 },
    Scale { child: Option<ExprId>, value: Option<LinearTerms<'a>>, scalar: f64, negate: bool },
    Product { rest: &'a [ExprId], value: Option<LinearTerms<'a>> },
    Power { child: Option<ExprId>, value: Option<LinearTerms<'a>>, exponent: f64 },
    Quotient { child: Option<ExprId>, value: Option<LinearTerms<'a>>, divisor: f64 },
}

#[expect(clippy::float_cmp, reason = "the exponent has been validated and rounded to an integer")]
fn affine_power(
    terms: LinearTerms<'_>,
    exponent: f64,
    resolve_params: bool,
) -> Option<LinearTerms<'_>> {
    if exponent == 1.0 {
        return Some(terms);
    }
    if !terms.coeffs.is_empty() {
        return None;
    }

    // While parameters are resolved, a finite base must have a finite power.
    let power = terms.constant.powf(exponent);
    (!resolve_params || power.is_finite() || !terms.constant.is_finite())
        .then(|| LinearTerms::borrowed(&[], power))
}

/// Multiply affine terms only when one side has no decision variables.
/// Parameter-dependent constants are resolved by the caller at extraction time.
fn multiply_linear<'a>(left: LinearTerms<'a>, right: LinearTerms<'a>) -> Option<LinearTerms<'a>> {
    let (terms, scalar) = split_scalar(left, right)?;
    Some(scale_linear_terms(terms, scalar))
}

/// The affine factor of a product and the value of the constant one.
fn split_scalar<'a>(
    left: LinearTerms<'a>,
    right: LinearTerms<'a>,
) -> Option<(LinearTerms<'a>, f64)> {
    if left.coeffs.is_empty() {
        Some((right, left.constant))
    } else if right.coeffs.is_empty() {
        Some((left, right.constant))
    } else {
        None
    }
}

/// Multiply or divide `terms` by `scalar` with `apply`.
/// While parameters are resolved, the result is `None` if finite values overflow.
fn scale_extracted(
    terms: LinearTerms<'_>,
    scalar: f64,
    resolve_params: bool,
    apply: impl Fn(f64) -> f64,
) -> Option<LinearTerms<'static>> {
    let check = resolve_params && scalar.is_finite();
    let apply = |value: f64| {
        let scaled = apply(value);
        (!check || scaled.is_finite() || !value.is_finite()).then_some(scaled)
    };

    let constant = apply(terms.constant)?;
    let mut coeffs = terms.coeffs.into_owned();
    for (_, c) in &mut coeffs {
        *c = apply(*c)?;
    }

    Some(LinearTerms::owned(coeffs, constant))
}

/// Whether `node` is a leaf with decision variables.
fn has_variables(node: &ExprNode) -> bool {
    match node {
        ExprNode::Var(_) => true,
        ExprNode::Linear { coeffs, .. } => !coeffs.is_empty(),
        _ => false,
    }
}

/// The rounded value of a constant, nonnegative integer exponent.
pub(crate) fn whole_exponent(arena: &(impl ArenaAccess + ?Sized), id: ExprId) -> Option<f64> {
    let ExprNode::Const(exponent) = *arena.get(id) else { return None };
    let rounded = exponent.round();
    (exponent >= 0.0 && (exponent - rounded).abs() < f64::EPSILON).then_some(rounded)
}

impl<A: ArenaAccess + ?Sized> LinearFolder<'_, '_, A> {
    /// The finite value of an operator node without variables.
    fn constant<'v>(&self, id: ExprId) -> Option<LinearTerms<'v>> {
        self.constants
            .get(self.arena, id, self.resolve_params)
            .filter(|value| value.is_finite())
            .map(|value| LinearTerms::borrowed(&[], value))
    }

    /// [`scale_extracted`], recording an overflow in the magnitude bound since
    /// another grouping of a nested sum may avoid it.
    fn scale(
        &self,
        terms: LinearTerms<'_>,
        scalar: f64,
        apply: impl Fn(f64) -> f64,
    ) -> Option<LinearTerms<'static>> {
        let scaled = scale_extracted(terms, scalar, self.resolve_params, apply);
        if scaled.is_none() {
            self.sum_magnitude.set(f64::INFINITY);
        }

        scaled
    }
}

impl<'a, A: ArenaAccess + ?Sized> crate::fold::Folder for LinearFolder<'a, '_, A> {
    type Value = LinearTerms<'a>;
    type State = LinearState<'a>;

    fn start(&self, id: ExprId) -> std::ops::ControlFlow<Option<Self::Value>, Self::State> {
        use std::ops::ControlFlow::{Break, Continue};
        Break(match self.arena.get(id) {
            ExprNode::Const(c) => Some(LinearTerms::borrowed(&[], *c)),
            ExprNode::Param(p) if self.resolve_params => {
                Some(LinearTerms::borrowed(&[], self.arena.param_value(*p)))
            }
            ExprNode::Var(v) => Some(LinearTerms::owned(vec![(*v, 1.0)], 0.0)),
            ExprNode::Linear { coeffs, constant } => Some(LinearTerms::borrowed(coeffs, *constant)),
            ExprNode::Quadratic(q) if q.quadratic.is_empty() => {
                Some(LinearTerms::borrowed(q.linear(), q.constant()))
            }
            ExprNode::Add(children) => {
                return Continue(LinearState::Sum {
                    rest: children,
                    pending: None,
                    acc: CoeffAccum::with_capacity(children.len()),
                    constant: 0.0,
                });
            }
            ExprNode::Unary(UnaryOp::Neg, child) => {
                return Continue(LinearState::Scale {
                    child: Some(*child),
                    value: None,
                    scalar: 1.0,
                    negate: true,
                });
            }
            ExprNode::Mul(children) => {
                let mut scalar = 1.0;
                let mut finite_factors = true;
                let mut linear = None;
                for &child in children {
                    let factor = match self.arena.get(child) {
                        ExprNode::Const(c) => *c,
                        ExprNode::Param(p) if self.resolve_params => self.arena.param_value(*p),
                        _ if linear.is_none() => {
                            linear = Some(child);
                            continue;
                        }
                        node => {
                            if has_variables(node)
                                && has_variables(self.arena.get(linear.expect("first factor")))
                            {
                                return Break(None);
                            }
                            return Continue(LinearState::Product {
                                rest: children,
                                value: Some(LinearTerms::borrowed(&[], 1.0)),
                            });
                        }
                    };
                    scalar *= factor;
                    finite_factors &= factor.is_finite();
                }

                if linear.is_some() {
                    // An overflowed scalar would pass for a nonfinite input in `scale_extracted`.
                    if self.resolve_params && finite_factors && !scalar.is_finite() {
                        return Break(None);
                    }
                    return Continue(LinearState::Scale {
                        child: linear,
                        value: None,
                        scalar,
                        negate: false,
                    });
                }
                Some(LinearTerms::owned(Vec::new(), scalar))
            }
            ExprNode::Pow(base, exp) => match whole_exponent(self.arena, *exp) {
                None => self.constant(id),
                Some(0.0) => Some(LinearTerms::borrowed(&[], 1.0)),
                Some(exponent) => {
                    return Continue(LinearState::Power {
                        child: Some(*base),
                        value: None,
                        exponent,
                    });
                }
            },
            ExprNode::Div(numerator, denominator) => {
                let divisor = self.constant(*denominator).map(|terms| terms.constant);
                let Some(divisor) = divisor.filter(|&divisor| divisor != 0.0) else {
                    return Break(None);
                };
                return Continue(LinearState::Quotient {
                    child: Some(*numerator),
                    value: None,
                    divisor,
                });
            }
            ExprNode::Param(_) | ExprNode::Quadratic(_) => None,
            ExprNode::Unary(..)
            | ExprNode::Atan2(..)
            | ExprNode::Binary(..)
            | ExprNode::Min(_)
            | ExprNode::Max(_) => self.constant(id),
        })
    }

    fn next(&self, state: &mut Self::State) -> std::ops::ControlFlow<Option<Self::Value>, ExprId> {
        use std::ops::ControlFlow::{Break, Continue};
        match state {
            LinearState::Power { child, value, exponent } => {
                if let Some(child) = child.take() {
                    return Continue(child);
                }
                Break(
                    value
                        .take()
                        .and_then(|terms| affine_power(terms, *exponent, self.resolve_params)),
                )
            }
            LinearState::Sum { rest, pending, acc, constant } => {
                loop {
                    let Some((&child, tail)) = rest.split_first() else {
                        if let Some((next, previous_constant)) =
                            pending.as_mut().and_then(|frames| frames.pop())
                        {
                            *constant += previous_constant;
                            *rest = next;
                            continue;
                        }
                        break;
                    };
                    *rest = tail;
                    #[cfg(test)]
                    crate::fold::count_operand();
                    // Accumulate terminals directly: a wide sum needs no per-variable vectors.
                    match self.arena.get(child) {
                        ExprNode::Var(v) => {
                            acc.add(*v, 1.0);
                            *constant += 0.0;
                            crate::fold::record_sum_magnitude(self.sum_magnitude, 1.0);
                        }
                        ExprNode::Const(c) => {
                            *constant += c;
                            crate::fold::record_sum_magnitude(self.sum_magnitude, *c);
                        }
                        ExprNode::Param(p) if self.resolve_params => {
                            let value = self.arena.param_value(*p);
                            *constant += value;
                            crate::fold::record_sum_magnitude(self.sum_magnitude, value);
                        }
                        ExprNode::Linear { coeffs, constant: c } => {
                            acc.extend_from_slice(coeffs);
                            *constant += c;
                            crate::fold::record_sum_magnitude(
                                self.sum_magnitude,
                                c.abs() + coeffs.iter().map(|(_, c)| c.abs()).sum::<f64>(),
                            );
                        }
                        _ => return Continue(child),
                    }
                }
                Break(Some(LinearTerms::owned(acc.take_coeffs(), *constant)))
            }
            LinearState::Scale { child, value, scalar, negate } => {
                if let Some(child) = child.take() {
                    return Continue(child);
                }
                Break(value.take().and_then(|t| {
                    if !*negate {
                        let scalar = *scalar;
                        return self.scale(t, scalar, |c| c * scalar);
                    }
                    let mut coeffs = t.coeffs.into_owned();
                    for (_, c) in &mut coeffs {
                        *c = -*c;
                    }
                    Some(LinearTerms::owned(coeffs, -t.constant))
                }))
            }
            LinearState::Quotient { child, value, divisor } => {
                if let Some(child) = child.take() {
                    return Continue(child);
                }
                let divisor = *divisor;
                Break(value.take().and_then(|terms| self.scale(terms, divisor, |c| c / divisor)))
            }
            LinearState::Product { rest, value } => {
                if value.is_some()
                    && let Some((&child, tail)) = rest.split_first()
                {
                    *rest = tail;
                    return Continue(child);
                }
                Break(value.take())
            }
        }
    }

    fn accept(&self, state: &mut Self::State, value: Self::Value) {
        match state {
            LinearState::Sum { acc, constant, .. } => {
                acc.extend_from_slice(&value.coeffs);
                *constant += value.constant;
                crate::fold::record_sum_magnitude(
                    self.sum_magnitude,
                    value.constant.abs() + value.coeffs.iter().map(|(_, c)| c.abs()).sum::<f64>(),
                );
            }
            LinearState::Scale { value: slot, .. }
            | LinearState::Power { value: slot, .. }
            | LinearState::Quotient { value: slot, .. } => {
                *slot = Some(value);
            }
            LinearState::Product { value: slot, .. } => {
                *slot = slot.take().and_then(|left| {
                    let (terms, scalar) = split_scalar(left, value)?;
                    self.scale(terms, scalar, |c| c * scalar)
                });
            }
        }
    }

    fn inline(&self, state: &mut Self::State, child: ExprId) -> bool {
        if let LinearState::Sum { rest, pending, constant, .. } = state
            && let ExprNode::Add(children) = self.arena.get(child)
        {
            let flatten = self.flatten_sums.get().unwrap_or_else(|| {
                let flatten = !bounded_affine(self.arena, &[self.root], self.resolve_params);
                self.flatten_sums.set(Some(flatten));
                flatten
            });
            if !flatten {
                return false;
            }
            pending.get_or_insert_with(Box::default).push((*rest, *constant));
            *constant = 0.0;
            *rest = children;
            return true;
        }
        false
    }

    fn known(&self, id: ExprId) -> Option<Self::Value> {
        self.part
            .then(|| self.constants.extracted(self.arena, id, self.resolve_params))
            .flatten()
            .map(|value| LinearTerms::borrowed(&[], value))
    }
}

/// Keep operator construction bounded even when an operand is a large sum.
#[inline]
fn small_affine(arena: &(impl ArenaAccess + ?Sized), ids: &[ExprId]) -> bool {
    // Most eager operands are already terminals, we avoid traversal scratch and
    // the full node match for these common scalar modeling operations.
    let mut coefficients = 0;
    for &id in ids {
        coefficients += match arena.get(id) {
            ExprNode::Const(_) => 0,
            ExprNode::Var(_) => 1,
            ExprNode::Linear { coeffs, .. } => coeffs.len(),
            _ => return bounded_affine(arena, ids, false),
        };
        if coefficients > MAX_EAGER_COEFFICIENTS {
            return false;
        }
    }
    true
}

pub(crate) fn bounded_affine(
    arena: &(impl ArenaAccess + ?Sized),
    ids: &[ExprId],
    resolve_params: bool,
) -> bool {
    let mut stack = SmallVec::<[ExprId; MAX_EAGER_NODES]>::from_slice(ids);
    let mut nodes = 0;
    let mut coefficients = 0;
    while let Some(id) = stack.pop() {
        nodes += 1;
        if nodes > MAX_EAGER_NODES {
            return false;
        }
        match arena.get(id) {
            ExprNode::Const(_) => {}
            ExprNode::Param(_) if resolve_params => {}
            ExprNode::Var(_) => coefficients += 1,
            ExprNode::Linear { coeffs, .. } => coefficients += coeffs.len(),
            ExprNode::Add(children) | ExprNode::Mul(children) => {
                if children.len() > MAX_EAGER_NODES - nodes
                    || stack.len() + children.len() > MAX_EAGER_NODES
                {
                    return false;
                }
                stack.extend_from_slice(children);
            }
            ExprNode::Unary(UnaryOp::Neg, child) => stack.push(*child),
            ExprNode::Pow(base, exp) => stack.extend_from_slice(&[*base, *exp]),
            _ => return false,
        }
        if coefficients > MAX_EAGER_COEFFICIENTS {
            return false;
        }
    }
    true
}

pub(crate) fn as_linear<'a, A: ArenaAccess + ?Sized>(
    arena: &'a A,
    id: ExprId,
    resolve_params: bool,
) -> Option<LinearTerms<'a>> {
    linear_terms(arena, id, resolve_params, &ConstantValues::default(), false)
}

/// [`as_linear`] for several parts of one expression, which share `constants`.
pub(crate) fn as_linear_with<'a, A: ArenaAccess + ?Sized>(
    arena: &'a A,
    id: ExprId,
    resolve_params: bool,
    constants: &ConstantValues,
) -> Option<LinearTerms<'a>> {
    linear_terms(arena, id, resolve_params, constants, true)
}

fn linear_terms<'a, A: ArenaAccess + ?Sized>(
    arena: &'a A,
    mut id: ExprId,
    resolve_params: bool,
    constants: &ConstantValues,
    part: bool,
) -> Option<LinearTerms<'a>> {
    let mut negations = 0;
    while let ExprNode::Unary(UnaryOp::Neg, child) = arena.get(id) {
        id = *child;
        negations += 1;
    }
    if negations == 0
        && let ExprNode::Add(children) = arena.get(id)
        && let Some(terms) = flat_linear(arena, children, resolve_params)
            .or_else(|| nested_flat_linear(arena, id, children, resolve_params))
    {
        return Some(terms);
    }
    let mut value = folded_linear(arena, id, resolve_params, constants, part)?;
    if negations != 0 {
        let coeffs = value.coeffs.to_mut();
        for (_, c) in coeffs.iter_mut() {
            for _ in 0..negations {
                *c = -*c;
            }
        }
        for _ in 0..negations {
            value.constant = -value.constant;
        }
    }
    Some(value)
}

/// Extract `id` using the general fold, retrying if overflow requires regrouping.
fn folded_linear<'a, A: ArenaAccess + ?Sized>(
    arena: &'a A,
    id: ExprId,
    resolve_params: bool,
    constants: &ConstantValues,
    part: bool,
) -> Option<LinearTerms<'a>> {
    let flatten_sums = std::cell::Cell::new(None);
    let sum_magnitude = std::cell::Cell::new(0.0);
    let mut value = crate::fold::fold(
        arena,
        id,
        LinearFolder {
            arena,
            resolve_params,
            root: id,
            flatten_sums: &flatten_sums,
            sum_magnitude: &sum_magnitude,
            constants,
            part,
        },
    );
    if flatten_sums.get() == Some(true)
        && (!sum_magnitude.get().is_finite()
            || value.as_ref().is_some_and(|terms| {
                !terms.constant.is_finite() || terms.coeffs.iter().any(|(_, c)| !c.is_finite())
            }))
        && crate::fold::finite_inputs(arena, id, resolve_params)
    {
        // Preserve original grouping on either side of an overflow.
        value = crate::fold::fold(
            arena,
            id,
            LinearFolder {
                arena,
                resolve_params,
                root: id,
                flatten_sums: &std::cell::Cell::new(Some(false)),
                sum_magnitude: &std::cell::Cell::new(f64::INFINITY),
                constants,
                part,
            },
        );
    }

    value
}

/// Materialize linear terms into a fresh `Linear` node in the arena.
pub(crate) fn push_linear(arena: &mut (impl ArenaAccess + ?Sized), t: LinearTerms<'_>) -> ExprId {
    let mut coeffs = t.coeffs.into_owned();
    coeffs.retain(|(_, c)| *c != 0.0);
    if coeffs.is_empty() {
        return arena.constant(t.constant);
    }
    arena.push_immutable(ExprNode::Linear { coeffs, constant: t.constant })
}

/// Compute `lhs + value` for a variable or small `Linear` leaf without
/// creating a constant node. Returns `None` for unsupported operands.
pub(crate) fn add_scalar_leaf_into(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: ExprId,
    value: f64,
) -> Option<ExprId> {
    let node = arena.get(lhs);
    let small = match node {
        ExprNode::Const(_) | ExprNode::Var(_) => true,
        ExprNode::Linear { coeffs, .. } => coeffs.len() <= MAX_EAGER_COEFFICIENTS,
        _ => false,
    };

    let mut left = SmallLinear::new();
    if !small || !left.operand(arena, node) {
        return None;
    }

    left.constant += value;
    Some(left.push(arena).id)
}

/// Scale affine terms by `scale` using `value * scale` consistently across
/// all operations.
fn scale_linear_terms(t: LinearTerms<'_>, scale: f64) -> LinearTerms<'static> {
    let constant = t.constant * scale;
    let mut coeffs = t.coeffs.into_owned();
    for (_, co) in &mut coeffs {
        *co *= scale;
    }

    LinearTerms::owned(coeffs, constant)
}

/// Build `lhs * scale` for a variable or small `Linear` leaf without
/// creating a constant node. Returns `None` for unsupported operands.
pub(crate) fn scale_leaf_into(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: ExprId,
    scale: f64,
) -> Option<ExprId> {
    let terms = match arena.get(lhs) {
        ExprNode::Var(var) => LinearTerms::owned(vec![(*var, 1.0)], 0.0),
        ExprNode::Linear { coeffs, constant } if coeffs.len() <= MAX_EAGER_COEFFICIENTS => {
            LinearTerms::borrowed(coeffs, *constant)
        }
        _ => return None,
    };

    let terms = scale_linear_terms(terms, scale);
    Some(push_linear(arena, terms))
}

/// Build `lhs + rhs`, eagerly merging small numeric affine operands.
/// Large or symbolic operands retain an immutable binary `Add` node.
pub(crate) fn add_into(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: ExprId,
    rhs: ExprId,
) -> ExprId {
    add_with_ownership(arena, lhs, rhs, false).id
}

fn oversized_distinct_linear_prefix(node: &ExprNode) -> bool {
    let ExprNode::Linear { coeffs, .. } = node else { return false };
    let Some(prefix) = coeffs.get(..=MAX_EAGER_COEFFICIENTS) else { return false };

    // Raw length alone is insufficient since direct merges normalize duplicates.
    // We inspect max. 33 entries.
    prefix
        .iter()
        .enumerate()
        .all(|(i, (var, _))| prefix[..i].iter().all(|(previous, _)| previous != var))
}

/// Cheap check for the common case where two direct affine leaves already
/// exceed the eager coefficient limit.
fn affine_add_exceeds_limit(left: &ExprNode, right: &ExprNode) -> bool {
    let entries = |node: &ExprNode| match node {
        ExprNode::Linear { coeffs, .. } => Some(coeffs.len()),
        ExprNode::Var(_) => Some(1),
        ExprNode::Const(_) => Some(0),
        _ => None,
    };

    match (entries(left), entries(right)) {
        (Some(left), Some(right)) => left.saturating_add(right) > MAX_EAGER_COEFFICIENTS,
        _ => false,
    }
}

/// Propagate mutable-quadratic eligibility directly for common immutable results.
pub(crate) fn add_with_ownership(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: ExprId,
    rhs: ExprId,
    children_shared: bool,
) -> ConstructionResult {
    let left_node = arena.get(lhs);
    let right_node = arena.get(rhs);
    if let (
        ExprNode::Linear { coeffs: left_coeffs, .. },
        ExprNode::Linear { coeffs: right_coeffs, .. },
    ) = (left_node, right_node)
        && left_coeffs.len().saturating_add(right_coeffs.len()) <= MAX_EAGER_COEFFICIENTS
    {
        let mut left = SmallLinear::new();
        if left.operand(arena, left_node) && left.terminal(right_node) {
            return left.push(arena);
        }
    }

    let rejects_eager_affine = |node: &ExprNode| match node {
        ExprNode::Unary(op, _) => *op != UnaryOp::Neg,
        ExprNode::Div(..)
        | ExprNode::Atan2(..)
        | ExprNode::Binary(..)
        | ExprNode::Min(_)
        | ExprNode::Max(_) => true,
        _ => false,
    };

    if rejects_eager_affine(left_node) || rejects_eager_affine(right_node) {
        let id = push_sum(arena, lhs, rhs, children_shared);
        return ConstructionResult::from_arena(arena, id);
    }
    if matches!(left_node, ExprNode::Quadratic(_)) || matches!(right_node, ExprNode::Quadratic(_)) {
        return if let Some(id) = crate::quadratic_builder::add_small(arena, lhs, rhs, 1.0) {
            ConstructionResult::from_arena(arena, id)
        } else {
            let id = push_sum(arena, lhs, rhs, children_shared);
            ConstructionResult::from_arena(arena, id)
        };
    }

    if oversized_distinct_linear_prefix(left_node) || oversized_distinct_linear_prefix(right_node) {
        // Neither eager path can succeed.
        let id = push_oversized_sum(arena, lhs, rhs);
        return ConstructionResult::from_arena(arena, id);
    }

    // A previously rejected Add root is immutable and can never become a small
    // affine root.
    // We skip the bounded walk for chains that already exceeded the eager limit.
    let left_add = matches!(left_node, ExprNode::Add(_));
    let right_add = matches!(right_node, ExprNode::Add(_));
    if (left_add && arena.oversized_affine(lhs)) || (right_add && arena.oversized_affine(rhs)) {
        let id = push_oversized_sum(arena, lhs, rhs);
        return ConstructionResult::from_arena(arena, id);
    }
    // Borrow the nodes again since the lookup above needs exclusive access.
    let (left_node, right_node) = (arena.get(lhs), arena.get(rhs));
    let mark_oversized = !left_add && !right_add && affine_add_exceeds_limit(left_node, right_node);

    let mut left = SmallLinear::new();
    if left.operand(arena, left_node) {
        let merged = if matches!(right_node, ExprNode::Add(_)) {
            let mut right = SmallLinear::new();
            if right.operand(arena, right_node) {
                left.constant += right.constant;
                right.coeffs.into_iter().all(|(var, coefficient)| left.add(var, coefficient))
            } else {
                false
            }
        } else {
            left.terminal(right_node)
        };
        if merged {
            return left.push(arena);
        }
    }
    if small_affine(arena, &[lhs, rhs])
        && let (Some(lt), Some(rt)) = (as_linear(arena, lhs, false), as_linear(arena, rhs, false))
    {
        let constant = lt.constant + rt.constant;
        let mut acc = CoeffAccum::with_capacity(lt.coeffs.len() + rt.coeffs.len());
        acc.extend_from_slice(&lt.coeffs);
        acc.extend_from_slice(&rt.coeffs);
        let coeffs = acc.into_coeffs();
        drop(lt);
        drop(rt);
        let mut coeffs = coeffs;
        coeffs.retain(|(_, coefficient)| *coefficient != 0.0);
        if coeffs.is_empty() {
            let id = arena.constant(constant);
            return ConstructionResult::from_arena(arena, id);
        }
        let id = arena.push_owned(ExprNode::Linear { coeffs, constant });
        return ConstructionResult::from_arena(arena, id);
    }
    let id = if mark_oversized {
        push_oversized_sum(arena, lhs, rhs)
    } else {
        push_sum(arena, lhs, rhs, children_shared)
    };
    ConstructionResult::from_arena(arena, id)
}

/// Push `lhs + rhs` as a new owned root once it exceeds the small affine
/// limit. Subsequent consuming `+` and `-` operations append to this root
/// in place via [`ArenaAccess::append_sum`].
fn push_oversized_sum(arena: &mut (impl ArenaAccess + ?Sized), lhs: ExprId, rhs: ExprId) -> ExprId {
    let id = arena.push_owned(ExprNode::Add(smallvec![lhs, rhs]));
    arena.mark_oversized_affine(id);
    id
}

fn push_sum(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: ExprId,
    rhs: ExprId,
    children_shared: bool,
) -> ExprId {
    let node = ExprNode::Add(smallvec![lhs, rhs]);
    if children_shared { arena.push_immutable(node) } else { arena.push(node) }
}

/// Build a flat n-ary sum of `ids` as a single `Add` node.
/// `as_linear`/`split_linear` collapse the resulting `Add`
/// in one pass at extraction, so the linear fast-path is preserved.
///
/// # Panics
/// Panics if `ids` is empty (callers supply at least one term).
/// When `consuming_inputs` is true, copied affine roots are retired after a
/// numeric fold succeeds; otherwise the IDs remain owned by their callers.
pub(crate) fn add_n(
    arena: &mut (impl ArenaAccess + ?Sized),
    ids: Children,
    consuming_inputs: bool,
) -> ConstructionResult {
    match ids.as_slice() {
        [] => panic!("add_n on an empty term list"),
        [one] => return ConstructionResult::from_arena(arena, *one),
        _ => {}
    }
    if let Some(id) = crate::quadratic_builder::sum_numeric(arena, &ids) {
        if consuming_inputs {
            for &input in ids.iter().filter(|&&input| input != id) {
                arena.retire_owned_root(input);
            }
        }
        return ConstructionResult::from_arena(arena, id);
    }
    let node = ExprNode::Add(ids);

    let id = if consuming_inputs && !SmallLinear::new().operand(arena, &node) {
        let id = arena.push_owned(node);
        arena.mark_oversized_affine(id);
        id
    } else {
        arena.push(node)
    };

    ConstructionResult::from_arena(arena, id)
}

/// Build `lhs - rhs`. Same linear fast-path as `add_into`.
pub(crate) fn sub_into(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: ExprId,
    rhs: ExprId,
) -> ExprId {
    let neg = neg_into(arena, rhs);
    add_into(arena, lhs, neg)
}

/// Build `lhs * rhs`. A constant times a small numeric affine operand uses
/// the eager fast path. Large or symbolic operands retain a binary `Mul`.
pub(crate) fn mul_into(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: ExprId,
    rhs: ExprId,
) -> ExprId {
    multiply_into(arena, lhs, rhs, true)
}

/// Multiply without attempting numeric quadratic expansion.
pub(crate) fn mul_affine_into(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: ExprId,
    rhs: ExprId,
) -> ExprId {
    multiply_into(arena, lhs, rhs, false)
}

#[inline]
fn multiply_into(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: ExprId,
    rhs: ExprId,
    expand_quadratic: bool,
) -> ExprId {
    let left = arena.get(lhs);
    let right = arena.get(rhs);
    if let (ExprNode::Var(var), ExprNode::Const(scalar))
    | (ExprNode::Const(scalar), ExprNode::Var(var)) = (left, right)
    {
        // A variable already has the affine coefficients [(var, 1)] and a zero
        // constant.
        let terms = scale_linear_terms(LinearTerms::owned(vec![(*var, 1.0)], 0.0), *scalar);
        return push_linear(arena, terms);
    }
    let quadratic_candidate = expand_quadratic
        && matches!(
            (left, right),
            (ExprNode::Const(_), ExprNode::Quadratic(_))
                | (ExprNode::Quadratic(_), ExprNode::Const(_))
                | (
                    ExprNode::Var(_) | ExprNode::Linear { .. },
                    ExprNode::Var(_) | ExprNode::Linear { .. }
                )
        );
    let constant = |node: &ExprNode| match node {
        ExprNode::Const(c) => Some(*c),
        _ => None,
    };
    let (left_constant, right_constant) = (constant(left), constant(right));
    let (left_scalar, right_scalar) = (scalar_leaf(left), scalar_leaf(right));
    if quadratic_candidate
        && let Some(id) = crate::quadratic_builder::product_small(arena, lhs, rhs)
    {
        return id;
    }

    if let Some(c) = left_constant
        && small_affine(arena, &[rhs])
        && let Some(t) = as_linear(arena, rhs, false)
    {
        let terms = scale_linear_terms(t, c);
        return push_linear(arena, terms);
    }

    if let Some(c) = right_constant
        && small_affine(arena, &[lhs])
        && let Some(t) = as_linear(arena, lhs, false)
    {
        let terms = scale_linear_terms(t, c);
        return push_linear(arena, terms);
    }
    // Normalize at the boundary from affine arithmetic to a product of
    // expressions.
    if !left_scalar && !right_scalar && !small_scalar(arena, lhs) && !small_scalar(arena, rhs) {
        let left = compact_numeric_into(arena, lhs);
        let right = if lhs == rhs { left } else { compact_numeric_into(arena, rhs) };
        if left != lhs || right != rhs {
            if let (Some(lt), Some(rt)) =
                (as_linear(arena, left, false), as_linear(arena, right, false))
                && let Some(terms) = multiply_linear(lt, rt)
            {
                let terms = terms.into_owned();
                return push_linear(arena, terms);
            }
            return mul_into(arena, left, right);
        }
    }
    arena.push(ExprNode::Mul(smallvec![lhs, rhs]))
}

fn small_scalar(arena: &(impl ArenaAccess + ?Sized), id: ExprId) -> bool {
    match arena.get(id) {
        ExprNode::Const(_) | ExprNode::Param(_) => true,
        ExprNode::Var(_) => false,
        ExprNode::Linear { coeffs, .. } => coeffs.is_empty(),
        ExprNode::Add(children)
            if children.iter().take(2).any(|child| match arena.get(*child) {
                ExprNode::Var(_) => true,
                ExprNode::Linear { coeffs, .. } => !coeffs.is_empty(),
                _ => false,
            }) =>
        {
            false
        }
        _ => crate::classify::is_constant_access(arena, id),
    }
}

fn scalar_leaf(node: &ExprNode) -> bool {
    matches!(node, ExprNode::Const(_) | ExprNode::Param(_))
}

/// Compact only numeric affine operands, keeping parameters symbolic.
pub(crate) fn compact_numeric_into(arena: &mut (impl ArenaAccess + ?Sized), id: ExprId) -> ExprId {
    let compacted = match arena.get(id) {
        ExprNode::Const(_) | ExprNode::Param(_) | ExprNode::Var(_) | ExprNode::Linear { .. } => {
            return id;
        }
        ExprNode::Add(_) => {
            if let Some(compacted) = arena.compacted(id) {
                return compacted;
            }
            compact_leaf_sum(arena, id)
        }
        _ => None,
    };
    let compacted = if let Some(compacted) = compacted {
        compacted
    } else {
        if crate::classify::classify_access(arena, id) != crate::ExprClass::Linear {
            return id;
        }
        if let Some(compacted) = arena.compacted(id) {
            return compacted;
        }
        compact_affine_into(arena, id)
    };

    if !arena.reusable_root(id) {
        arena.remember_compacted(id, compacted);
    }

    compacted
}

/// Classification of a sum of leaves with variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LeafSum {
    /// No parameter.
    Numeric,
    /// Has a parameter, and some variable remains.
    Symbolic,
    /// Has a parameter, and all variables may cancel.
    MayCancel,
}

/// Classify a sum of leaves.
/// Returns `None` if it has another child or no variable.
pub(crate) fn leaf_sum(arena: &(impl ArenaAccess + ?Sized), sum: ExprId) -> Option<LeafSum> {
    let ExprNode::Add(children) = arena.get(sum) else { return None };
    let mut parameter = false;
    let mut support = SupportBound::default();
    for &child in children {
        match arena.get(child) {
            ExprNode::Const(_) => {}
            ExprNode::Param(_) => parameter = true,
            ExprNode::Var(_) => support.add(1),
            ExprNode::Linear { coeffs, .. } => support.add(coeffs.len()),
            _ => return None,
        }
    }

    if support.entries == 0 {
        return None;
    }

    if !parameter {
        return Some(LeafSum::Numeric);
    }

    if !support.may_cancel() {
        return Some(LeafSum::Symbolic);
    }

    let mut probe = SignProbe::default();
    let opposed = children.iter().any(|&child| probe.add_leaf(arena.get(child), false));

    Some(if opposed || probe.undecided() { LeafSum::MayCancel } else { LeafSum::Symbolic })
}

/// Compact a sum of leaves in one pass.
fn compact_leaf_sum(arena: &mut (impl ArenaAccess + ?Sized), id: ExprId) -> Option<ExprId> {
    let sum = arena.leaf_sum(id)?;
    arena.cache_degree(id, crate::classify::Degree::One);
    Some(match sum {
        LeafSum::Numeric => {
            let terms = as_linear(arena, id, false)?.into_owned();
            push_linear(arena, terms)
        }
        LeafSum::Symbolic => id,
        LeafSum::MayCancel => collapse_sum(arena, id, id).unwrap_or(id),
    })
}

fn compact_affine_into(arena: &mut (impl ArenaAccess + ?Sized), id: ExprId) -> ExprId {
    let parameter_child = match arena.get(id) {
        ExprNode::Add(children) | ExprNode::Mul(children) => {
            children.iter().any(|child| matches!(arena.get(*child), ExprNode::Param(_)))
        }
        ExprNode::Unary(UnaryOp::Neg, child) => matches!(arena.get(*child), ExprNode::Param(_)),
        _ => false,
    };
    // A direct parameter makes numeric extraction certain to fail.
    if !parameter_child && let Some(terms) = as_linear(arena, id, false) {
        let terms = terms.into_owned();
        return push_linear(arena, terms);
    }
    if let Some(constant) = collapse_cancelled(arena, id) {
        return constant;
    }
    if parameter_child && let Some(replacement) = compact_parameter_parent(arena, id) {
        return replacement;
    }
    compact_symbolic_numeric_children(arena, id)
}

/// Whether a node's coefficients can be read without a traversal.
fn numeric_leaf(node: &ExprNode) -> bool {
    matches!(node, ExprNode::Const(_) | ExprNode::Var(_) | ExprNode::Linear { .. })
}

/// The operand and factor of a negation or of a product with one number, which
/// must not be zero or NaN.
fn scaled_operand(arena: &(impl ArenaAccess + ?Sized), node: &ExprNode) -> Option<(ExprId, f64)> {
    let factors = match node {
        ExprNode::Unary(UnaryOp::Neg, child) => return Some((*child, -1.0)),
        ExprNode::Mul(factors) => factors,
        _ => return None,
    };
    let &[left, right] = factors.as_slice() else { return None };
    let factor = |id| match arena.get(id) {
        ExprNode::Const(value) if *value != 0.0 && !value.is_nan() => Some(*value),
        _ => None,
    };

    factor(right).map(|value| (left, value)).or_else(|| factor(left).map(|value| (right, value)))
}

/// Skip the numeric factors above a node, returning whether they negate it.
fn strip_factors(arena: &(impl ArenaAccess + ?Sized), mut id: ExprId) -> (ExprId, bool) {
    let mut negated = false;
    while let Some((operand, factor)) = scaled_operand(arena, arena.get(id)) {
        id = operand;
        negated ^= factor < 0.0;
    }

    (id, negated)
}

/// Rebuild a sum without its variables if all their coefficients cancel, looking
/// through nested, negated and scaled sums.
/// Returns `None` if a variable remains.
fn collapse_cancelled(arena: &mut (impl ArenaAccess + ?Sized), root: ExprId) -> Option<ExprId> {
    let (sum, _) = strip_factors(arena, root);
    if may_cancel(arena, sum) { collapse_sum(arena, root, sum) } else { None }
}

/// [`collapse_cancelled`] for the `sum` under the numeric factors of `root`.
fn collapse_sum(
    arena: &mut (impl ArenaAccess + ?Sized),
    root: ExprId,
    sum: ExprId,
) -> Option<ExprId> {
    if folded_linear(arena, sum, true, &ConstantValues::default(), false)?
        .coeffs
        .iter()
        .any(|&(_, c)| c != 0.0)
    {
        return None;
    }

    Some(constant_part(arena, root))
}

/// Counts the coefficients in the terms of a sum.
#[derive(Default)]
struct SupportBound {
    entries: usize,
    widest: usize,
}

impl SupportBound {
    #[inline]
    fn add(&mut self, entries: usize) {
        self.entries += entries;
        self.widest = self.widest.max(entries);
    }

    /// Each variable of the widest term must appear in another one to cancel.
    fn may_cancel(&self) -> bool {
        self.entries != 0 && self.widest <= self.entries - self.widest
    }
}

/// Signs of the coefficients of one variable, which cannot cancel if all agree.
#[derive(Default)]
struct SignProbe {
    variable: Option<VarId>,
    positive: bool,
    negative: bool,
}

impl SignProbe {
    /// Add the terms of a leaf, returning whether both signs have appeared.
    #[inline]
    fn add_leaf(&mut self, node: &ExprNode, negated: bool) -> bool {
        match node {
            ExprNode::Var(var) => self.add(&[(*var, 1.0)], negated),
            ExprNode::Linear { coeffs, .. } => self.add(coeffs, negated),
            _ => false,
        }
    }

    #[inline]
    fn add(&mut self, coeffs: &[(VarId, f64)], negated: bool) -> bool {
        let Some(&(first, _)) = coeffs.first() else { return false };
        let variable = *self.variable.get_or_insert(first);
        #[expect(
            clippy::needless_bitwise_bool,
            reason = "most terms lack the variable, and a branchless scan is faster on wide ones"
        )]
        let found = coeffs.iter().fold(false, |found, &(var, _)| found | (var == variable));
        if found {
            for &(_, coefficient) in coeffs.iter().filter(|(var, _)| *var == variable) {
                self.positive |= if negated { coefficient < 0.0 } else { coefficient > 0.0 };
                self.negative |= if negated { coefficient > 0.0 } else { coefficient < 0.0 };
            }
        }

        self.positive && self.negative
    }

    /// Whether the variable may still cancel.
    fn undecided(&self) -> bool {
        self.positive == self.negative
    }
}

/// Cheaply check whether all variables of a sum may cancel.
fn may_cancel(arena: &(impl ArenaAccess + ?Sized), sum: ExprId) -> bool {
    let ExprNode::Add(children) = arena.get(sum) else { return false };
    let mut support = SupportBound::default();
    let mut extracted = Vec::new();
    let mut visited = FxHashSet::default();
    let mut sums = SmallVec::<[(&[ExprId], bool); 4]>::new();
    sums.push((children, false));

    let mut next = 0;
    while let Some(&(children, sum_negated)) = sums.get(next) {
        next += 1;
        for &child in children {
            let (id, negated) = strip_factors(arena, child);
            let negated = negated != sum_negated;
            match arena.get(id) {
                ExprNode::Const(_) | ExprNode::Param(_) => {}
                ExprNode::Var(_) => support.add(1),
                ExprNode::Linear { coeffs, .. } => support.add(coeffs.len()),
                ExprNode::Add(children) => {
                    if visited.insert((id, negated)) {
                        sums.push((children, negated));
                    }
                }
                node => {
                    if crate::classify::is_constant_access(arena, id) {
                        continue;
                    }
                    if let ExprNode::Mul(factors) = node
                        && factors.iter().any(|f| matches!(arena.get(*f), ExprNode::Param(_)))
                    {
                        return false;
                    }
                    let Some(terms) = as_linear(arena, id, false) else { return false };
                    support.add(terms.coeffs.len());
                    extracted.push((terms, negated));
                }
            }
        }
    }

    if !support.may_cancel() {
        return false;
    }

    let mut probe = SignProbe::default();
    for (children, sum_negated) in sums {
        for &child in children {
            let (id, negated) = strip_factors(arena, child);
            if probe.add_leaf(arena.get(id), negated != sum_negated) {
                return true;
            }
        }
    }

    extracted.iter().any(|(terms, negated)| probe.add(&terms.coeffs, *negated)) || probe.undecided()
}

/// What remains of an affine sum without its variables.
#[derive(Clone, Copy)]
enum ConstantPart {
    Number(f64),
    Symbolic(ExprId),
}

/// Copy the sum at `root` without its variables, keeping the order and grouping
/// of the other terms so that it rounds the same.
fn constant_part(arena: &mut (impl ArenaAccess + ?Sized), root: ExprId) -> ExprId {
    let mut parts = FxHashMap::<ExprId, ConstantPart>::default();
    let mut pending = vec![(root, false)];
    while let Some((id, finish)) = pending.pop() {
        if parts.contains_key(&id) {
            continue;
        }

        let node = arena.get(id);
        let scaled = scaled_operand(arena, node);
        let children = match (node, &scaled) {
            (ExprNode::Add(children), _) => children.as_slice(),
            (_, Some((operand, _))) => std::slice::from_ref(operand),
            _ => unreachable!("only sums and scaled operands are pending"),
        };
        if !finish {
            pending.push((id, true));
            for &child in children {
                let node = arena.get(child);
                if matches!(node, ExprNode::Add(_)) || scaled_operand(arena, node).is_some() {
                    pending.push((child, false));
                }
            }

            continue;
        }

        let part = if let Some((operand, factor)) = scaled {
            match part_of(arena, &parts, operand) {
                ConstantPart::Number(value) => ConstantPart::Number(value * factor),
                ConstantPart::Symbolic(part) if part == operand => ConstantPart::Symbolic(id),
                ConstantPart::Symbolic(part) => {
                    let mut node = node.clone();
                    match &mut node {
                        ExprNode::Unary(_, child) => *child = part,
                        ExprNode::Mul(factors) => {
                            let position = factors.iter().position(|&child| child == operand);
                            factors[position.expect("the operand is a factor")] = part;
                        }
                        _ => unreachable!("only negations and products scale an operand"),
                    }
                    ConstantPart::Symbolic(arena.push(node))
                }
            }
        } else {
            let children = Children::from_slice(children);
            add_constant_parts(arena, id, &children, &parts)
        };

        parts.insert(id, part);
    }

    match parts[&root] {
        ConstantPart::Number(value) => arena.constant(value),
        ConstantPart::Symbolic(id) => id,
    }
}

/// The constant part of a leaf or of an already visited term.
fn part_of(
    arena: &(impl ArenaAccess + ?Sized),
    parts: &FxHashMap<ExprId, ConstantPart>,
    id: ExprId,
) -> ConstantPart {
    match arena.get(id) {
        ExprNode::Const(value) | ExprNode::Linear { constant: value, .. } => {
            return ConstantPart::Number(*value);
        }
        ExprNode::Var(_) => return ConstantPart::Number(0.0),
        ExprNode::Param(_) => return ConstantPart::Symbolic(id),
        _ => {}
    }
    if let Some(part) = parts.get(&id) {
        return *part;
    }

    if crate::classify::is_constant_access(arena, id) {
        return ConstantPart::Symbolic(id);
    }

    let terms = as_linear(arena, id, false).expect("the sum was extracted before");

    ConstantPart::Number(terms.constant)
}

fn add_constant_parts(
    arena: &mut (impl ArenaAccess + ?Sized),
    sum: ExprId,
    terms: &[ExprId],
    parts: &FxHashMap<ExprId, ConstantPart>,
) -> ConstantPart {
    let mut prefix = 0.0;
    let mut children = Children::new();
    for &term in terms {
        match part_of(arena, parts, term) {
            ConstantPart::Number(value) if children.is_empty() => prefix += value,
            ConstantPart::Number(0.0) => {}
            ConstantPart::Number(value) => children.push(arena.constant(value)),
            ConstantPart::Symbolic(id) => {
                if children.is_empty() {
                    children.push(arena.constant(prefix));
                }
                children.push(id);
            }
        }
    }

    match children.as_slice() {
        [] => ConstantPart::Number(prefix),
        [_, symbolic @ ..] if symbolic == terms => ConstantPart::Symbolic(sum),
        _ => ConstantPart::Symbolic(arena.push(ExprNode::Add(children))),
    }
}

/// When parameters and numeric children under one parent, extract each numeric
/// child once, without scanning its descendants to build parameter metadata first.
fn compact_parameter_parent(arena: &mut (impl ArenaAccess + ?Sized), id: ExprId) -> Option<ExprId> {
    let mut node = arena.get(id).clone();
    let mut children = FxHashMap::default();
    let mut extract = |child: ExprId| -> Option<()> {
        if matches!(
            arena.get(child),
            ExprNode::Const(_) | ExprNode::Param(_) | ExprNode::Var(_) | ExprNode::Linear { .. }
        ) {
            return Some(());
        }
        if let std::collections::hash_map::Entry::Vacant(entry) = children.entry(child) {
            entry.insert(as_linear(arena, child, false)?.into_owned());
        }
        Some(())
    };
    match &node {
        ExprNode::Add(ids) | ExprNode::Mul(ids) => {
            for &child in ids {
                extract(child)?;
            }
        }
        ExprNode::Unary(UnaryOp::Neg, child) => extract(*child)?,
        _ => return None,
    }
    if children.is_empty() {
        return Some(id);
    }
    let replacements: FxHashMap<_, _> =
        children.into_iter().map(|(child, terms)| (child, push_linear(arena, terms))).collect();
    let rewrite = |child: &mut ExprId| {
        if let Some(&replacement) = replacements.get(child) {
            *child = replacement;
        }
    };
    match &mut node {
        ExprNode::Add(ids) | ExprNode::Mul(ids) => ids.iter_mut().for_each(rewrite),
        ExprNode::Unary(UnaryOp::Neg, child) => rewrite(child),
        _ => unreachable!("only affine arithmetic reaches this point"),
    }
    Some(arena.push(node))
}

/// Replace the factors whose variables cancel, caching results in `collapsed`.
/// Returns whether any factor changed.
fn collapse_factors(
    arena: &mut (impl ArenaAccess + ?Sized),
    factors: &mut Children,
    collapsed: &mut FxHashMap<ExprId, Option<ExprId>>,
) -> bool {
    let mut changed = false;
    for factor in factors {
        let constant =
            *collapsed.entry(*factor).or_insert_with(|| collapse_cancelled(arena, *factor));
        if let Some(constant) = constant {
            *factor = constant;
            changed = true;
        }
    }

    changed
}

/// Rewrite maximal numeric regions under a symbolic affine root. Parameters
/// are never evaluated, and shared regions are compacted at most once. Numeric
/// prefixes stay deferred until a symbolic parent needs their normalized form.
fn compact_symbolic_numeric_children(
    arena: &mut (impl ArenaAccess + ?Sized),
    root: ExprId,
) -> ExprId {
    let mut numeric = FxHashMap::<ExprId, bool>::default();
    let mut pending = vec![(root, false)];
    while let Some((id, finish)) = pending.pop() {
        if numeric.contains_key(&id) {
            continue;
        }
        if !finish {
            pending.push((id, true));
            match arena.get(id) {
                ExprNode::Add(children) | ExprNode::Mul(children) => {
                    pending.extend(children.iter().rev().map(|&child| (child, false)));
                }
                ExprNode::Unary(UnaryOp::Neg, child) => pending.push((*child, false)),
                ExprNode::Pow(base, exponent) => {
                    pending.extend([(*exponent, false), (*base, false)]);
                }
                _ => {}
            }
            continue;
        }
        let value = match arena.get(id) {
            ExprNode::Add(children) | ExprNode::Mul(children) => {
                children.iter().all(|child| numeric[child])
            }
            ExprNode::Unary(UnaryOp::Neg, child) => numeric[child],
            ExprNode::Pow(base, exponent) => numeric[base] && numeric[exponent],
            ExprNode::Param(_) => false,
            _ => true,
        };
        numeric.insert(id, value);
    }

    // Only rewrite the symbolic spine.
    // Maximal numeric regions are extracted directly.
    let mut rewritten = FxHashMap::<ExprId, ExprId>::default();
    let mut collapsed = FxHashMap::<ExprId, Option<ExprId>>::default();
    pending.push((root, false));
    while let Some((id, finish)) = pending.pop() {
        if rewritten.contains_key(&id) {
            continue;
        }
        if matches!(
            arena.get(id),
            ExprNode::Const(_) | ExprNode::Param(_) | ExprNode::Var(_) | ExprNode::Linear { .. }
        ) {
            rewritten.insert(id, id);
            continue;
        }
        if numeric[&id] {
            let terms = as_linear(arena, id, false).map(LinearTerms::into_owned);
            let replacement = terms.map_or(id, |terms| push_linear(arena, terms));
            rewritten.insert(id, replacement);
            continue;
        }
        if !finish {
            pending.push((id, true));
            match arena.get(id) {
                ExprNode::Add(children) | ExprNode::Mul(children) => {
                    pending.extend(children.iter().rev().map(|&child| (child, false)));
                }
                ExprNode::Unary(UnaryOp::Neg, child) => pending.push((*child, false)),
                ExprNode::Pow(base, exponent) => {
                    pending.extend([(*exponent, false), (*base, false)]);
                }
                _ => unreachable!("only affine arithmetic reaches this point"),
            }
            continue;
        }
        let mut node = arena.get(id).clone();
        let scales = scaled_operand(arena, &node).is_some();
        let mut changed = false;
        let mut rewrite_child = |child: &mut ExprId| {
            let replacement = rewritten[child];
            changed |= replacement != *child;
            *child = replacement;
        };
        match &mut node {
            ExprNode::Add(children) => children.iter_mut().for_each(rewrite_child),
            ExprNode::Mul(children) => {
                children.iter_mut().for_each(&mut rewrite_child);
                if !scales {
                    changed |= collapse_factors(arena, children, &mut collapsed);
                }
            }
            ExprNode::Unary(UnaryOp::Neg, child) => rewrite_child(child),
            ExprNode::Pow(base, exponent) => {
                rewrite_child(base);
                rewrite_child(exponent);
            }
            _ => unreachable!("only affine arithmetic reaches this point"),
        }
        let replacement = if changed { arena.push(node) } else { id };
        rewritten.insert(id, replacement);
    }
    let root = rewritten[&root];
    if collapsed.values().any(Option::is_some) {
        return collapse_cancelled(arena, root).unwrap_or(root);
    }

    root
}

pub(crate) fn pow_into(
    arena: &mut (impl ArenaAccess + ?Sized),
    base: ExprId,
    exponent: ExprId,
) -> ExprId {
    if matches!(arena.get(exponent), ExprNode::Const(2.0))
        && let Some(id) = crate::quadratic_builder::product_small(arena, base, base)
    {
        return id;
    }
    let base = if matches!(arena.get(exponent), ExprNode::Const(e) if e.is_finite() && *e >= 2.0 && (*e - e.round()).abs() < f64::EPSILON)
    {
        compact_numeric_into(arena, base)
    } else {
        base
    };
    arena.push(ExprNode::Pow(base, exponent))
}

/// Build `num / den`. If `den` is a nonzero constant `c`, fold to `num * (1/c)`
/// so a constant-denominator division stays on the linear fast-path. Otherwise
/// produce a `Div` node, which keeps the degree of `num` if `den` has no variables.
pub(crate) fn div_into(
    arena: &mut (impl ArenaAccess + ?Sized),
    num: ExprId,
    den: ExprId,
) -> ExprId {
    if let ExprNode::Const(c) = *arena.get(den)
        && c != 0.0
    {
        if small_affine(arena, &[num])
            && let Some(t) = as_linear(arena, num, false)
        {
            let terms = scale_linear_terms(t, 1.0 / c);
            return push_linear(arena, terms);
        }
        let inv = arena.push(ExprNode::Const(1.0 / c));
        return mul_into(arena, num, inv);
    }
    arena.push(ExprNode::Div(num, den))
}

/// Build `-rhs`, eagerly merging small numeric affine operands.
pub(crate) fn neg_into(arena: &mut (impl ArenaAccess + ?Sized), rhs: ExprId) -> ExprId {
    if matches!(arena.get(rhs), ExprNode::Quadratic(_)) {
        let minus = arena.constant(-1.0);
        if let Some(id) = crate::quadratic_builder::product_small(arena, rhs, minus) {
            return id;
        }
    }
    if small_affine(arena, &[rhs])
        && let Some(t) = as_linear(arena, rhs, false)
    {
        let constant = -t.constant;
        let mut coeffs = t.coeffs.into_owned();
        for (_, c) in &mut coeffs {
            *c = -*c;
        }
        return push_linear(arena, LinearTerms { coeffs: Cow::Owned(coeffs), constant });
    }
    arena.push(ExprNode::Unary(UnaryOp::Neg, rhs))
}

/// Extract the linear terms of `id`, if any. Used by solver backends to extract
/// LP coefficients without walking the tree themselves.
///
/// The result borrows coefficients for a direct [`ExprNode::Linear`] and owns
/// coefficients synthesized from a larger expression tree. Its lifetime is
/// tied to `arena` in either case; call [`LinearTerms::into_owned`] to retain a
/// snapshot independently of the arena.
///
/// Parameters are folded to their current arena values, so the returned terms
/// reflect the latest [`ExprArena::set_param_value`] binding. Functions of
/// parameters count as constants, so `x / p` and `exp(p) * x` are linear. While
/// such a constant is not finite, a divisor is zero, or a product, quotient or
/// power of finite values overflows, the result is `None`.
///
/// [`ExprArena::set_param_value`]: crate::ExprArena::set_param_value
pub fn extract_linear<'a>(arena: &'a ExprArena, id: ExprId) -> Option<LinearTerms<'a>> {
    as_linear(arena, id, true)
}

/// A nonlinear residual summand: the existing arena node `id`, taken with a
/// leading negation when `neg` is set. Carrying the sign as a flag lets
/// [`split_linear`] run without a mutable arena.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SignedExpr {
    pub id: ExprId,
    pub neg: bool,
}

// Classify additive regions once, rather than retrying extraction at every
// prefix of a mixed sum.
fn additive_affinity(
    arena: &ExprArena,
    root: ExprId,
    constants: &ConstantValues,
) -> FxHashMap<ExprId, bool> {
    let mut affine = FxHashMap::default();
    let mut pending = vec![(root, false)];
    while let Some((id, finish)) = pending.pop() {
        if affine.contains_key(&id) {
            continue;
        }
        let value = match arena.get(id) {
            ExprNode::Add(children) if finish => children.iter().all(|child| affine[child]),
            ExprNode::Unary(UnaryOp::Neg, child) if finish => affine[child],
            ExprNode::Add(children) => {
                pending.push((id, true));
                pending.extend(children.iter().rev().map(|&child| (child, false)));
                continue;
            }
            ExprNode::Unary(UnaryOp::Neg, child) => {
                pending.push((id, true));
                pending.push((*child, false));
                continue;
            }
            ExprNode::Const(_)
            | ExprNode::Var(_)
            | ExprNode::Param(_)
            | ExprNode::Linear { .. } => true,
            _ => as_linear_with(arena, id, true, constants).is_some(),
        };
        affine.insert(id, value);
    }
    affine
}

/// Split an expression into its linear part and a nonlinear residual. The
/// returned `(LinearTerms, Vec<SignedExpr>)` satisfies
///
/// ```text
/// value(id) == sum_i coef_i * var_i + constant + sum_j (-1)^neg_j value(id_j)
/// ```
///
/// The residual is empty when the whole expression is linear and otherwise
/// lists the remaining nonlinear summands (each a pre-existing arena node,
/// optionally negated). `LinearTerms` may have empty `coeffs` and
/// `constant == 0.0` when the whole expression is purely nonlinear.
///
/// As with [`extract_linear`], call [`LinearTerms::into_owned`] before retaining
/// the linear terms independently of `arena`.
/// Residual IDs are published so later consuming arithmetic cannot change
/// eligible roots in place.
///
/// # Panics
/// Panics if `id` or a reachable child is not a valid ID in `arena`.
pub fn split_linear<'a>(arena: &'a ExprArena, id: ExprId) -> (LinearTerms<'a>, Vec<SignedExpr>) {
    let constants = ConstantValues::default();
    if let Some(lt) = linear_terms(arena, id, true, &constants, false) {
        return (lt, Vec::new());
    }
    // Non-additive nonlinear roots are already a single residual.
    if !matches!(arena.get(id), ExprNode::Add(_) | ExprNode::Unary(UnaryOp::Neg, _)) {
        arena.seal(id);
        return (LinearTerms::borrowed(&[], 0.0), vec![SignedExpr { id, neg: false }]);
    }
    let mut lin = CoeffAccum::with_capacity(0);
    let mut constant = 0.0;
    let mut residual: Vec<SignedExpr> = Vec::new();
    let affine = additive_affinity(arena, id, &constants);
    let mut extracted = FxHashMap::default();
    let mut sign_stack: smallvec::SmallVec<[(ExprId, f64); 8]> = smallvec![(id, 1.0)];
    while let Some((cur, sign)) = sign_stack.pop() {
        if affine[&cur] {
            // Consume a maximal affine subtree as one term.
            // Extraction's fold memoizes its shared descendants.
            let terms = extracted
                .entry(cur)
                .or_insert_with(|| as_linear_with(arena, cur, true, &constants));
            if let Some(t) = terms {
                for &(v, c) in t.coeffs.iter() {
                    lin.add(v, c * sign);
                }
                constant += t.constant * sign;
                continue;
            }
        }
        match arena.get(cur) {
            ExprNode::Add(children) => {
                for c in children.iter().copied() {
                    sign_stack.push((c, sign));
                }
            }
            ExprNode::Unary(UnaryOp::Neg, inner) => sign_stack.push((*inner, -sign)),
            _ => {
                arena.seal(cur);
                residual.push(SignedExpr { id: cur, neg: sign < 0.0 });
            }
        }
    }
    let mut coeffs = lin.into_coeffs();
    coeffs.retain(|(_, c)| *c != 0.0);
    (LinearTerms { coeffs: Cow::Owned(coeffs), constant }, residual)
}

/// Render the first nonlinear summand of `id` as a short infix string, resolving
/// each [`VarId`] to a display name via `resolve`. Returns `None` when `id` is
/// fully affine (no nonlinear residual).
/// Like [`split_linear`], rendering may publish residual roots, preventing
/// later consuming arithmetic from changing eligible roots in place.
pub fn describe_nonlinear_term(
    arena: &ExprArena,
    id: ExprId,
    resolve: &impl Fn(VarId) -> String,
) -> Option<String> {
    use crate::render::{PREC_ADD, PREC_UNARY, render_node};
    let (_, residual) = split_linear(arena, id);
    residual.first().map(|s| {
        if s.neg {
            format!("-{}", render_node(arena, s.id, resolve, PREC_UNARY))
        } else {
            render_node(arena, s.id, resolve, PREC_ADD)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::arena::ParamId;

    fn terms_bits(terms: &LinearTerms<'_>) -> (Vec<(VarId, u64)>, u64) {
        let coeffs = terms.coeffs.iter().map(|&(var, c)| (var, c.to_bits())).collect();
        (coeffs, terms.constant.to_bits())
    }

    /// A long sum containing mixed child types, repeated variables, inexact
    /// coefficients, and constants.
    fn mixed_children(arena: &mut ExprArena, offset: u32, len: u32) -> Vec<ExprId> {
        let parameter = arena.new_param(0.3);
        (offset..offset + len)
            .map(|i| {
                let var = VarId(i % 17);
                let x = f64::from(i);
                match i % 6 {
                    0 => arena.var(var),
                    1 => arena.constant(0.1 * x + 1.0 / 3.0),
                    2 => arena.linear(vec![(var, 0.7 + 1e-3 / (x + 1.0))], 1e-2 * x),
                    3 => {
                        let coefficient = arena.constant(1.0 / (x + 7.0));
                        let var = arena.var(var);
                        arena.push(ExprNode::Mul(smallvec![coefficient, var]))
                    }
                    4 => {
                        let param = arena.param(parameter);
                        let var = arena.var(var);
                        arena.push(ExprNode::Mul(smallvec![var, param]))
                    }
                    _ => arena.linear(vec![(var, 0.2), (VarId(i % 5), -1.0 / 7.0)], -0.05 * x),
                }
            })
            .collect()
    }

    fn sum_of(arena: &mut ExprArena, children: Vec<ExprId>) -> ExprId {
        arena.push(ExprNode::Add(children.into_iter().collect()))
    }

    #[test]
    fn nested_sums_extract_like_the_fold_bit_for_bit() {
        let mut arena = ExprArena::new();
        let shapes: Vec<ExprId> = vec![
            {
                let a = mixed_children(&mut arena, 0, 90);
                let b = mixed_children(&mut arena, 90, 90);
                let mut children = a;
                children.push(sum_of(&mut arena, b));
                sum_of(&mut arena, children)
            },
            {
                let inner = mixed_children(&mut arena, 0, 120);
                let inner = sum_of(&mut arena, inner);
                let mut children = vec![inner];
                children.extend(mixed_children(&mut arena, 200, 30));
                sum_of(&mut arena, children)
            },
            {
                let deepest = mixed_children(&mut arena, 5, 40);
                let mut middle = mixed_children(&mut arena, 50, 40);
                middle.insert(20, sum_of(&mut arena, deepest));
                let mut root = mixed_children(&mut arena, 100, 40);
                root.insert(10, sum_of(&mut arena, middle));
                let tail = mixed_children(&mut arena, 300, 3);
                root.push(sum_of(&mut arena, tail));
                sum_of(&mut arena, root)
            },
        ];
        for root in shapes {
            let ExprNode::Add(children) = arena.get(root) else { unreachable!() };
            let nested = nested_flat_linear(&arena, root, children, true).expect("nested walk");
            let folded =
                folded_linear(&arena, root, true, &ConstantValues::default(), false).unwrap();
            assert_eq!(terms_bits(&nested), terms_bits(&folded));
            assert_eq!(terms_bits(&as_linear(&arena, root, true).unwrap()), terms_bits(&folded));
            assert!(nested_flat_linear(&arena, root, children, false).is_none());
        }
    }

    #[test]
    fn nested_sum_walk_leaves_shared_small_and_overflowing_sums_to_the_fold() {
        let mut arena = ExprArena::new();
        let check = |arena: &ExprArena, root: ExprId| {
            let ExprNode::Add(children) = arena.get(root) else { unreachable!() };
            assert!(nested_flat_linear(arena, root, children, true).is_none());
            let folded = folded_linear(arena, root, true, &ConstantValues::default(), false)
                .map(|t| terms_bits(&t));
            assert_eq!(as_linear(arena, root, true).map(|t| terms_bits(&t)), folded);
        };

        let x = arena.var(VarId(0));
        let wide = sum_of(&mut arena, vec![x; 100_000]);
        let root = sum_of(&mut arena, vec![wide; 100_000]);
        check(&arena, root);

        let shared = mixed_children(&mut arena, 0, 80);
        let shared = sum_of(&mut arena, shared);
        let mut children = mixed_children(&mut arena, 80, 80);
        children.extend([shared, shared]);
        let root = sum_of(&mut arena, children);
        check(&arena, root);

        let (x, y, z) = (arena.var(VarId(0)), arena.var(VarId(1)), arena.var(VarId(2)));
        let inner = sum_of(&mut arena, vec![y, z]);
        let root = sum_of(&mut arena, vec![x, inner]);
        check(&arena, root);

        let mut children = mixed_children(&mut arena, 0, 80);
        let (big, small) = (arena.constant(f64::MAX), arena.constant(-f64::MAX));
        let inner = sum_of(&mut arena, vec![big, big, small, small]);
        children.push(inner);
        let root = sum_of(&mut arena, children);
        check(&arena, root);

        let mut children = mixed_children(&mut arena, 0, 80);
        let inner = mixed_children(&mut arena, 80, 80);
        children.push(sum_of(&mut arena, inner));
        let var = arena.var(VarId(3));
        children.push(arena.push(ExprNode::Unary(UnaryOp::Neg, var)));
        let root = sum_of(&mut arena, children);
        check(&arena, root);
    }

    fn merge_for_test(destination: &mut ExprNode, source: &ExprNode, left: bool) -> Option<()> {
        NormalizedLinearMut::from_owned_root(destination)?.accumulate(source, left)
    }

    // Frozen staged algorithm.
    fn staged_accumulation(
        destination: &ExprNode,
        source: &ExprNode,
        destination_is_left: bool,
    ) -> Option<ExprNode> {
        let ExprNode::Linear { coeffs, constant } = destination else { return None };
        let mut result = SmallLinear::new();
        if destination_is_left {
            if coeffs.len() > MAX_EAGER_COEFFICIENTS {
                return None;
            }
            result.coeffs.extend_from_slice(coeffs);
            result.constant = *constant;
            if !result.terminal(source) {
                return None;
            }
        } else {
            if !result.terminal(source) {
                return None;
            }

            result.constant = match source {
                ExprNode::Const(value) | ExprNode::Linear { constant: value, .. } => *value,
                _ => result.constant,
            };
            let prefix = result.coeffs.len();
            for &(var, coefficient) in coeffs {
                if let Some((_, value)) =
                    result.coeffs[..prefix].iter_mut().find(|(existing, _)| *existing == var)
                {
                    *value += coefficient;
                } else {
                    if result.coeffs.len() == MAX_EAGER_COEFFICIENTS {
                        return None;
                    }
                    result.coeffs.push((var, coefficient));
                }
            }
            result.constant += constant;
        }

        let mut coeffs = result.coeffs.into_vec();
        coeffs.retain(|(_, coefficient)| *coefficient != 0.0);

        Some(if coeffs.is_empty() {
            ExprNode::Const(result.constant)
        } else {
            ExprNode::Linear { coeffs, constant: result.constant }
        })
    }

    fn node_bits(node: &ExprNode) -> (Vec<(VarId, u64)>, u64) {
        match node {
            ExprNode::Const(value) => (Vec::new(), value.to_bits()),
            ExprNode::Linear { coeffs, constant } => (
                coeffs.iter().map(|&(var, value)| (var, value.to_bits())).collect(),
                constant.to_bits(),
            ),
            _ => panic!("expected numeric affine node"),
        }
    }

    #[test]
    fn direct_affine_merges_match_staged_bits_and_rejections() {
        let values = [1.0, -1.0, 1e16, -1e16, f64::from_bits(1), f64::MAX, -f64::MAX];
        let mut state = 3_u64;
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            usize::try_from(state >> 32).unwrap()
        };
        for case in 0..512 {
            let destination = ExprNode::Linear {
                coeffs: (0..case % 33)
                    .map(|i| (VarId(u32::try_from(i).unwrap()), values[next() % values.len()]))
                    .collect(),
                constant: values[next() % values.len()],
            };

            let source = match case % 8 {
                0 => ExprNode::Const(-0.0),
                1 => ExprNode::Var(VarId(u32::try_from(next() % 34).unwrap())),
                _ => ExprNode::Linear {
                    coeffs: (0..next() % 80)
                        .map(|_| {
                            (
                                VarId(u32::try_from(next() % 34).unwrap()),
                                values[next() % values.len()],
                            )
                        })
                        .collect(),
                    constant: -0.0,
                },
            };

            for destination_is_left in [true, false] {
                let mut actual = destination.clone();
                let expected = staged_accumulation(&destination, &source, destination_is_left);
                let accepted = merge_for_test(&mut actual, &source, destination_is_left).is_some();
                assert_eq!(accepted, expected.is_some(), "case={case}, left={destination_is_left}");
                assert_eq!(
                    node_bits(&actual),
                    node_bits(expected.as_ref().unwrap_or(&destination)),
                    "case={case}, left={destination_is_left}, source={source:?}",
                );
            }
        }
    }

    #[test]
    fn direct_affine_merges_reuse_reserved_storage_in_both_directions() {
        for destination_is_left in [true, false] {
            let mut coeffs = Vec::with_capacity(32);
            coeffs.extend([(VarId(0), 2.0), (VarId(1), 3.0), (VarId(2), 4.0)]);
            let pointer = coeffs.as_ptr();
            let capacity = coeffs.capacity();
            let mut destination = ExprNode::Linear { coeffs, constant: -0.0 };
            let source = ExprNode::Linear {
                coeffs: vec![(VarId(2), 1e16), (VarId(3), 5.0), (VarId(2), -1e16)],
                constant: 2.0,
            };

            let expected = staged_accumulation(&destination, &source, destination_is_left).unwrap();
            assert_eq!(merge_for_test(&mut destination, &source, destination_is_left), Some(()));
            assert_eq!(node_bits(&destination), node_bits(&expected));

            let ExprNode::Linear { coeffs, .. } = &destination else { panic!("linear result") };
            assert_eq!(coeffs.as_ptr(), pointer);
            assert_eq!(coeffs.capacity(), capacity);
        }
    }

    #[test]
    fn hybrid_affine_merges_preserve_dense_and_duplicate_source_semantics_and_storage() {
        for (variables, contributions) in
            [(2_u32, 2_u32), (3, 3), (16, 16), (32, 2), (32, 32), (16, 1024)]
        {
            for reverse in [false, true] {
                for destination_is_left in [true, false] {
                    let mut coeffs = Vec::with_capacity(MAX_EAGER_COEFFICIENTS);
                    coeffs.extend((0..variables).map(|i| (VarId(i), 1.0)));
                    let pointer = coeffs.as_ptr();
                    let mut destination = ExprNode::Linear { coeffs, constant: -0.0 };
                    let source = ExprNode::Linear {
                        coeffs: (0..contributions)
                            .map(|i| {
                                let var = i % variables;
                                let coefficient = match i % 3 {
                                    0 => 1e16,
                                    1 => 1.0,
                                    _ => -1e16,
                                };
                                (
                                    VarId(if reverse { variables - 1 - var } else { var }),
                                    coefficient,
                                )
                            })
                            .collect(),
                        constant: 0.0,
                    };

                    let source_bits = node_bits(&source);
                    let expected =
                        staged_accumulation(&destination, &source, destination_is_left).unwrap();
                    assert_eq!(
                        merge_for_test(&mut destination, &source, destination_is_left),
                        Some(())
                    );
                    assert_eq!(node_bits(&destination), node_bits(&expected));
                    assert_eq!(node_bits(&source), source_bits);

                    let ExprNode::Linear { coeffs, .. } = &destination else {
                        panic!("nonzero affine result");
                    };
                    assert_eq!(coeffs.as_ptr(), pointer);
                    assert_eq!(coeffs.capacity(), MAX_EAGER_COEFFICIENTS);
                }
            }
        }
    }

    #[test]
    fn direct_affine_merges_preserve_nonfinite_and_signed_zero_bits() {
        let values = [
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(0x7ff8_0000_0000_1234),
            f64::from_bits(0xfff8_0000_0000_5678),
        ];
        for left in values {
            for right in values {
                let destination = ExprNode::Linear {
                    coeffs: vec![(VarId(0), left), (VarId(1), right), (VarId(2), left)],
                    constant: right,
                };
                let source = ExprNode::Linear {
                    coeffs: vec![(VarId(2), left), (VarId(0), right), (VarId(2), right)],
                    constant: left,
                };
                for destination_is_left in [true, false] {
                    let expected =
                        staged_accumulation(&destination, &source, destination_is_left).unwrap();
                    let mut actual = destination.clone();
                    assert_eq!(merge_for_test(&mut actual, &source, destination_is_left), Some(()),);
                    assert_eq!(
                        node_bits(&actual),
                        node_bits(&expected),
                        "left={left:?}, right={right:?}, destination_is_left={destination_is_left}",
                    );
                }
            }
        }
    }

    struct CountedArena {
        arena: ExprArena,
        reads: std::cell::Cell<usize>,
    }
    impl ArenaAccess for CountedArena {
        fn quadratic_root(&mut self, id: ExprId) -> bool {
            ArenaAccess::quadratic_root(&mut self.arena, id)
        }

        fn seal(&self, id: ExprId) {
            ArenaAccess::seal(&self.arena, id);
        }

        fn accumulate_quadratic(&mut self, lhs: ExprId, rhs: ExprId, scale: f64) -> Option<ExprId> {
            ArenaAccess::accumulate_quadratic(&mut self.arena, lhs, rhs, scale)
        }

        fn scale_quadratic(&mut self, id: ExprId, scale: f64) -> Option<ExprId> {
            ArenaAccess::scale_quadratic(&mut self.arena, id, scale)
        }

        fn linear_root(&mut self, id: ExprId) -> bool {
            ArenaAccess::linear_root(&mut self.arena, id)
        }

        fn accumulate_linear(
            &mut self,
            lhs: ExprId,
            rhs: ExprId,
            destination: ExprId,
        ) -> Option<ExprId> {
            ArenaAccess::accumulate_linear(&mut self.arena, lhs, rhs, destination)
        }

        fn accumulate_linear_constant(
            &mut self,
            destination: ExprId,
            value: f64,
        ) -> Option<ExprId> {
            ArenaAccess::accumulate_linear_constant(&mut self.arena, destination, value)
        }

        fn append_sum(&mut self, sum: ExprId, term: ExprId) -> Option<ExprId> {
            ArenaAccess::append_sum(&mut self.arena, sum, term)
        }

        fn push_owned(&mut self, node: ExprNode) -> ExprId {
            ArenaAccess::push_owned(&mut self.arena, node)
        }

        fn oversized_affine(&mut self, id: ExprId) -> bool {
            ArenaAccess::oversized_affine(&mut self.arena, id)
        }

        fn mark_oversized_affine(&mut self, id: ExprId) {
            ArenaAccess::mark_oversized_affine(&mut self.arena, id);
        }

        fn len(&self) -> usize {
            self.arena.len()
        }

        fn get(&self, id: ExprId) -> &ExprNode {
            self.reads.set(self.reads.get() + 1);
            self.arena.get(id)
        }

        fn param_value(&self, id: ParamId) -> f64 {
            self.arena.param_value(id)
        }

        fn push(&mut self, node: ExprNode) -> ExprId {
            self.arena.push(node)
        }

        fn cached_degree(&self, id: ExprId) -> Option<crate::classify::Degree> {
            self.arena.cached_degree(id)
        }

        fn cache_degree(&self, id: ExprId, degree: crate::classify::Degree) {
            self.arena.cache_degree(id, degree);
        }
    }

    #[test]
    fn large_additions_reject_distinct_terminal_prefixes_with_bounded_reads() {
        for nested in [false, true] {
            for wide_on_left in [false, true] {
                for children_shared in [false, true] {
                    let mut arena =
                        CountedArena { arena: ExprArena::new(), reads: std::cell::Cell::new(0) };
                    let wide = arena.arena.linear(
                        (0..=MAX_EAGER_COEFFICIENTS)
                            .map(|v| (VarId(u32::try_from(v).expect("bounded test variable")), 1.0))
                            .collect(),
                        -0.0,
                    );
                    let x = arena.var(VarId(100));
                    let mut root = arena.push(ExprNode::Add(smallvec![x, x]));
                    if !nested {
                        root = arena.push(ExprNode::Add(smallvec![x; MAX_EAGER_COEFFICIENTS + 1]));
                    }

                    arena.reads.set(0);
                    for _ in 0..128 {
                        let (lhs, rhs) = if wide_on_left { (wide, root) } else { (root, wide) };
                        let result = add_with_ownership(&mut arena, lhs, rhs, children_shared);
                        let id = result.id;
                        assert!(!result.reusable);
                        let ExprNode::Add(children) = arena.arena.get(id) else {
                            panic!("large addition must retain its binary Add");
                        };
                        assert_eq!(children.as_slice(), &[lhs, rhs]);

                        if nested {
                            root = id;
                        }
                    }

                    let reads = arena.reads.get();
                    let expected = 256;
                    assert_eq!(reads, expected);
                    eprintln!(
                        "large additions: nested={nested}, wide_on_left={wide_on_left}, shared={children_shared}: {reads} reads"
                    );
                }
            }
        }
    }

    #[test]
    fn oversized_terminal_proof_is_bounded_and_conservative() {
        let distinct = || {
            (0..=MAX_EAGER_COEFFICIENTS)
                .map(|v| (VarId(u32::try_from(v).expect("bounded test variable")), 0.0))
                .collect::<Vec<_>>()
        };
        let node = |coeffs| ExprNode::Linear { coeffs, constant: -0.0 };
        let mut coeffs = distinct();

        // Zero coefficients still occupy SmallLinear slots.
        coeffs.extend(distinct().into_iter().map(|(v, _)| (v, -0.0)));
        assert!(oversized_distinct_linear_prefix(&node(coeffs)));

        let mut coeffs = distinct();
        coeffs.insert(0, coeffs[0]);
        assert!(!oversized_distinct_linear_prefix(&node(coeffs)));
        assert!(!oversized_distinct_linear_prefix(&node(
            distinct().into_iter().take(MAX_EAGER_COEFFICIENTS).collect()
        )));
        assert!(!oversized_distinct_linear_prefix(&ExprNode::Const(0.0)));
    }

    #[test]
    fn oversized_affine_roots_are_marked_and_skip_later_bounded_walks() {
        let mut arena = CountedArena { arena: ExprArena::new(), reads: std::cell::Cell::new(0) };
        let wide = arena.arena.linear(
            (0..=MAX_EAGER_COEFFICIENTS).map(|v| (VarId(u32::try_from(v).unwrap()), 1.0)).collect(),
            -0.0,
        );
        let x = arena.var(VarId(100));
        assert!(!arena.oversized_affine(wide));

        let result = add_with_ownership(&mut arena, wide, x, false);
        let root = result.id;
        assert!(!result.reusable);
        assert!(matches!(arena.arena.get(root), ExprNode::Add(_)));
        assert!(arena.oversized_affine(root));
        assert!(!arena.oversized_affine(wide));

        arena.reads.set(0);
        let result = add_with_ownership(&mut arena, root, x, false);
        let next = result.id;
        assert!(!result.reusable);
        assert!(matches!(arena.arena.get(next), ExprNode::Add(_)));
        assert_eq!(arena.reads.get(), 2, "cached oversized roots must not be walked again");
        assert!(arena.oversized_affine(next));
    }

    #[test]
    fn linear_root_uses_ownership_membership_without_node_reads() {
        let mut arena = CountedArena { arena: ExprArena::new(), reads: std::cell::Cell::new(0) };
        let owned =
            arena.push_owned(ExprNode::Linear { coeffs: vec![(VarId(0), 1.0)], constant: 0.0 });
        let raw = arena.push(ExprNode::Linear { coeffs: vec![(VarId(1), 1.0)], constant: 0.0 });
        arena.reads.set(0);
        assert!(arena.linear_root(owned));
        assert!(!arena.linear_root(raw));
        assert_eq!(arena.reads.get(), 0, "ownership membership must not inspect the node");
    }

    #[test]
    fn nested_small_sums_use_the_owned_affine_fallback() {
        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let y = arena.var(VarId(1));
        let z = arena.var(VarId(2));
        let xy = arena.push(ExprNode::Add(smallvec![x, y]));
        let nested = arena.push(ExprNode::Add(smallvec![xy, z]));

        let result = add_with_ownership(&mut arena, nested, z, false);
        let id = result.id;
        assert!(result.reusable);
        assert!(arena.linear_root(id));

        let ExprNode::Linear { coeffs, .. } = arena.get(id) else {
            panic!("small affine fallback must publish a Linear node");
        };
        assert_eq!(coeffs.as_slice(), &[(VarId(0), 1.0), (VarId(1), 1.0), (VarId(2), 2.0)]);
    }

    #[test]
    fn growing_large_additions_without_a_terminal_proof_keep_bounded_reads() {
        let mut arena = CountedArena { arena: ExprArena::new(), reads: std::cell::Cell::new(0) };
        let mut root = arena.arena.linear(
            (0..=MAX_EAGER_COEFFICIENTS)
                .map(|v| (VarId(u32::try_from(v).expect("bounded test variable")), 1.0))
                .collect(),
            0.0,
        );

        let x = arena.var(VarId(100));
        arena.reads.set(0);
        for _ in 0..128 {
            let previous = root;
            root = add_into(&mut arena, previous, x);
            let ExprNode::Add(children) = arena.arena.get(root) else {
                panic!("large addition must retain its binary Add");
            };
            assert_eq!(children.as_slice(), &[previous, x]);
        }
        let expected = 256;
        assert_eq!(arena.reads.get(), expected);
        eprintln!("growing scalar additions without a terminal proof: {} reads", arena.reads.get());
    }

    #[test]
    fn oversized_duplicate_terminals_still_merge_and_preserve_ieee_grouping() {
        let bits = |terms: LinearTerms<'_>| {
            (
                terms.coeffs.iter().map(|&(v, c)| (v, c.to_bits())).collect::<Vec<_>>(),
                terms.constant.to_bits(),
            )
        };
        for value in [-0.0, 1.0, 1e16, f64::INFINITY, f64::NAN] {
            for wide_on_left in [false, true] {
                let mut arena = ExprArena::new();
                let v = VarId(0);
                let mut coeffs = vec![(v, value); MAX_EAGER_COEFFICIENTS + 1];
                coeffs.extend([(v, 1e16), (v, -1e16), (v, 1.0)]);

                let wide = arena.linear(coeffs, -0.0);
                let x = arena.var(v);
                let flat = arena.push(ExprNode::Add(smallvec![x, x]));
                let (lhs, rhs) = if wide_on_left { (wide, flat) } else { (flat, wide) };
                let expected = {
                    let lt = recursive_linear(&arena, lhs, false).unwrap();
                    let rt = recursive_linear(&arena, rhs, false).unwrap();
                    let mut acc = CoeffAccum::with_capacity(lt.coeffs.len() + rt.coeffs.len());
                    acc.extend_from_slice(&lt.coeffs);
                    acc.extend_from_slice(&rt.coeffs);
                    let mut coeffs = acc.into_coeffs();
                    coeffs.retain(|(_, c)| *c != 0.0);
                    bits(LinearTerms::owned(coeffs, lt.constant + rt.constant))
                };

                let result = add_into(&mut arena, lhs, rhs);
                assert!(matches!(arena.get(result), ExprNode::Linear { .. } | ExprNode::Const(_)));
                assert_eq!(bits(as_linear(&arena, result, false).unwrap()), expected);
            }
        }
    }

    #[test]
    fn growing_nonlinear_products_and_powers_use_bounded_work_per_step() {
        for powers in [false, true] {
            let mut arena =
                CountedArena { arena: ExprArena::new(), reads: std::cell::Cell::new(0) };
            let x = arena.var(VarId(0));
            let exponent = arena.constant(2.0);
            let mut root = x;
            for _ in 0..4_000 {
                root = if powers {
                    pow_into(&mut arena, root, exponent)
                } else {
                    mul_into(&mut arena, root, x)
                };
            }
            assert!(
                arena.reads.get() < 400_000,
                "quadratic traversal: {} reads, powers={powers}",
                arena.reads.get()
            );
            assert_eq!(crate::classify::classify_access(&arena, root), crate::ExprClass::Nonlinear);
        }
    }

    #[test]
    fn small_eager_merges_preserve_ieee_grouping_with_raw_duplicate_coefficients() {
        let mut arena = ExprArena::new();
        let v = VarId(0);
        let mut ids = vec![arena.var(v)];
        for value in [-0.0, 0.0, 1.0, 1e16, -1e16, f64::INFINITY, f64::NAN] {
            ids.push(arena.constant(value));
            ids.push(arena.linear(vec![(v, value)], value));
        }
        ids.push(arena.linear(vec![(v, 1.0), (v, 1e16), (v, -1e16)], -0.0));
        ids.push(arena.push(ExprNode::Add(ids[..4].iter().copied().collect())));
        let bits = |terms: LinearTerms<'_>| {
            (
                terms.coeffs.iter().map(|&(v, c)| (v, c.to_bits())).collect::<Vec<_>>(),
                terms.constant.to_bits(),
            )
        };
        for &lhs in &ids {
            for &rhs in &ids {
                let expected = {
                    let lt = recursive_linear(&arena, lhs, false).unwrap();
                    let rt = recursive_linear(&arena, rhs, false).unwrap();
                    let mut acc = CoeffAccum::with_capacity(lt.coeffs.len() + rt.coeffs.len());
                    acc.extend_from_slice(&lt.coeffs);
                    acc.extend_from_slice(&rt.coeffs);
                    let mut coeffs = acc.into_coeffs();
                    coeffs.retain(|(_, c)| *c != 0.0);
                    bits(LinearTerms::owned(coeffs, lt.constant + rt.constant))
                };
                let result = add_into(&mut arena, lhs, rhs);
                assert_eq!(
                    bits(as_linear(&arena, result, false).unwrap()),
                    expected,
                    "{lhs:?} + {rhs:?}"
                );
            }
        }
    }

    fn grouped_overflow(arena: &mut ExprArena, nested: bool, zeros: usize) -> ExprId {
        let mut term =
            |c| arena.push(ExprNode::Linear { coeffs: vec![(VarId(0), c)], constant: 0.0 });
        let (small, large, negative) = (term(2.0), term(1e200), term(-1e200));
        let (first, inner) =
            if nested { (small, [large, negative]) } else { (large, [negative, small]) };

        let mut children = vec![arena.constant(0.0); zeros];
        children.push(first);
        children.push(arena.push(ExprNode::Add(inner.into_iter().collect())));
        let sum = sum_of(arena, children);
        let scale = arena.constant(1e308);
        arena.push(ExprNode::Mul(smallvec![scale, sum]))
    }

    #[test]
    fn overflow_in_a_flattened_sum_retries_the_original_grouping() {
        let mut arena = ExprArena::new();
        let term = grouped_overflow(&mut arena, false, 0);
        let mut children: Vec<_> = (1..70).map(|i| arena.var(VarId(i))).collect();
        children.push(term);
        let root = sum_of(&mut arena, children);

        let terms = extract_linear(&arena, root).unwrap();
        let mut expected: Vec<_> = (1..70).map(|i| (VarId(i), 1.0)).collect();
        expected.push((VarId(0), 0.0));
        assert_eq!(terms.coeffs, expected);

        let (split, residual) = split_linear(&arena, root);
        assert_eq!(terms_bits(&split), terms_bits(&terms));
        assert_eq!(residual, Vec::<SignedExpr>::new());
    }

    #[test]
    fn split_linear_accepts_parts_that_need_different_groupings() {
        let mut arena = ExprArena::new();
        let grouped = grouped_overflow(&mut arena, false, 0);
        let flat = grouped_overflow(&mut arena, true, 70);
        let y = arena.var(VarId(1));
        let sum = sum_of(&mut arena, vec![grouped, flat, y]);
        let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, sum));

        assert!(extract_linear(&arena, sum).is_none());
        for (root, coefficient) in [(sum, 1.0), (negated, -1.0)] {
            let (terms, residual) = split_linear(&arena, root);
            assert_eq!(terms.coeffs.as_ref(), &[(VarId(1), coefficient)]);
            assert_eq!(residual, Vec::<SignedExpr>::new());
        }
    }

    #[test]
    fn flat_weighted_sum_preserves_ieee_arithmetic_and_parameter_rebinding() {
        let mut arena = ExprArena::new();
        let var = arena.var(VarId(0));
        let param = arena.new_param(0.0);
        let p = arena.param(param);
        for scalar in [-0.0, 0.0, 1.0, 1e308, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            if scalar.is_finite() {
                arena.set_param_value(param, scalar).unwrap();
            } else {
                assert!(arena.set_param_value(param, scalar).is_err());
            }
            let constant = arena.constant(scalar);
            for factor in [Some(constant), scalar.is_finite().then_some(p)].into_iter().flatten() {
                let left = arena.push(ExprNode::Mul(smallvec![factor, var]));
                let right = arena.push(ExprNode::Mul(smallvec![var, factor]));
                let sum = arena.push(ExprNode::Add(smallvec![left, right, var]));
                for resolve in [false, true] {
                    let bits = |t: LinearTerms<'_>| {
                        (
                            t.constant.to_bits(),
                            t.coeffs.iter().map(|(v, c)| (*v, c.to_bits())).collect::<Vec<_>>(),
                        )
                    };
                    assert_eq!(
                        as_linear(&arena, sum, resolve).map(bits),
                        recursive_linear(&arena, sum, resolve).map(bits)
                    );
                }
            }
        }
        let term = arena.push(ExprNode::Mul(smallvec![p, var]));
        let sum = arena.push(ExprNode::Add(smallvec![term, term]));
        for value in [2.0, 3.0] {
            arena.set_param_value(param, value).unwrap();
            assert_eq!(extract_linear(&arena, sum).unwrap().coeffs, vec![(VarId(0), 2.0 * value)]);
        }
    }

    #[test]
    fn iterative_linear_matches_recursive_arithmetic_and_order() {
        let (arena, ids) = crate::fold::test_arena();
        for id in ids {
            for resolve in [false, true] {
                let expected = recursive_linear(&arena, id, resolve);
                let actual = as_linear(&arena, id, resolve);
                let bits = |t: LinearTerms<'_>| {
                    (
                        t.constant.to_bits(),
                        t.coeffs.iter().map(|(v, c)| (*v, c.to_bits())).collect::<Vec<_>>(),
                    )
                };
                assert_eq!(actual.map(bits), expected.map(bits), "node {id:?}");
            }
        }
    }
    use crate::arena::{ExprArena, ExprNode, VarId};

    #[test]
    fn direct_linear_extraction_borrows_arena_coefficients() {
        let mut arena = ExprArena::new();
        let id = arena.push(ExprNode::Linear {
            coeffs: vec![(VarId(0), 2.0), (VarId(1), -3.0)],
            constant: 4.0,
        });
        let expected = match arena.get(id) {
            ExprNode::Linear { coeffs, .. } => coeffs.as_slice(),
            _ => unreachable!(),
        };

        let terms = extract_linear(&arena, id).expect("linear");
        let Cow::Borrowed(actual) = terms.coeffs else {
            panic!("direct Linear extraction allocated coefficient storage");
        };
        assert!(std::ptr::eq(actual, expected));
        assert!((terms.constant - 4.0).abs() < f64::EPSILON);
    }

    #[test]
    fn merged_tree_extraction_owns_coefficients() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let y = arena.push(ExprNode::Var(VarId(1)));
        let sum = arena.push(ExprNode::Add(smallvec::smallvec![x, y, x]));

        let terms = extract_linear(&arena, sum).expect("linear");
        let Cow::Owned(coeffs) = terms.coeffs else {
            panic!("merged expression did not own synthesized coefficients");
        };
        assert_eq!(coeffs, vec![(VarId(0), 2.0), (VarId(1), 1.0)]);
    }

    #[test]
    fn into_owned_detaches_borrowed_terms_from_arena() {
        let mut arena = ExprArena::new();
        let id = arena.push(ExprNode::Linear { coeffs: vec![(VarId(0), 2.0)], constant: 1.0 });

        let terms: LinearTerms<'static> = extract_linear(&arena, id).unwrap().into_owned();
        arena.push(ExprNode::Const(5.0));

        assert!(matches!(terms.coeffs, Cow::Owned(_)));
        assert_eq!(terms.coeffs.as_ref(), &[(VarId(0), 2.0)]);
        assert!((terms.constant - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn split_linear_preserves_borrowing_only_for_direct_linear_nodes() {
        let mut arena = ExprArena::new();
        let linear = arena.push(ExprNode::Linear { coeffs: vec![(VarId(0), 2.0)], constant: 1.0 });
        let (direct, residual) = split_linear(&arena, linear);
        assert!(matches!(direct.coeffs, Cow::Borrowed(_)));
        assert_eq!(residual, Vec::<SignedExpr>::new());

        let y = arena.push(ExprNode::Var(VarId(1)));
        let nonlinear = arena.push(ExprNode::Unary(UnaryOp::Sin, y));
        let mixed = arena.push(ExprNode::Add(smallvec::smallvec![linear, nonlinear]));
        let (split, residual) = split_linear(&arena, mixed);
        assert!(matches!(split.coeffs, Cow::Owned(_)));
        assert_eq!(split.coeffs.as_ref(), &[(VarId(0), 2.0)]);
        assert!((split.constant - 1.0).abs() < f64::EPSILON);
        assert_eq!(residual, vec![SignedExpr { id: nonlinear, neg: false }]);
    }

    #[test]
    fn param_times_var_stays_symbolic_until_extracted() {
        // Build `price * x` through the operator helper. The parameter must NOT
        // be folded into a Linear node at build time (so it stays re-bindable)
        let mut arena = ExprArena::new();
        let pid = arena.new_param(3.0);
        let price = arena.param(pid);
        let xnode = arena.push(ExprNode::Var(VarId(0)));
        let prod = mul_into(&mut arena, price, xnode);
        assert!(matches!(arena.get(prod), ExprNode::Mul(_)));

        let terms = extract_linear(&arena, prod).expect("linear");
        assert_eq!(&*terms.coeffs, &[(VarId(0), 3.0)][..]);
        assert!(terms.constant.abs() < f64::EPSILON);
    }

    #[test]
    fn rebinding_param_updates_extracted_coeff() {
        let mut arena = ExprArena::new();
        let pid = arena.new_param(3.0);
        let price = arena.param(pid);
        let xnode = arena.push(ExprNode::Var(VarId(0)));
        let prod = mul_into(&mut arena, price, xnode);

        arena.set_param_value(pid, 10.0).unwrap();
        let terms = extract_linear(&arena, prod).expect("linear");
        assert_eq!(&*terms.coeffs, &[(VarId(0), 10.0)][..]);
    }

    #[test]
    fn param_plus_var_resolves_constant() {
        let mut arena = ExprArena::new();
        let pid = arena.new_param(5.0);
        let price = arena.param(pid);
        let xnode = arena.push(ExprNode::Var(VarId(0)));
        let sum = add_into(&mut arena, price, xnode);
        let terms = extract_linear(&arena, sum).expect("linear");
        assert_eq!(&*terms.coeffs, &[(VarId(0), 1.0)][..]);
        assert!((terms.constant - 5.0).abs() < f64::EPSILON);
    }

    #[test]
    fn add_extraction_is_first_seen_ordered_and_merges() {
        // `z + x + y + x`: coefficients come out in first-seen order [z, x, y]
        // and the repeated `x` is merged to coeff 2.
        let mut arena = ExprArena::new();
        let z = arena.push(ExprNode::Var(VarId(2)));
        let x = arena.push(ExprNode::Var(VarId(0)));
        let y = arena.push(ExprNode::Var(VarId(1)));
        let sum = arena.push(ExprNode::Add(smallvec::smallvec![z, x, y, x]));

        let terms = extract_linear(&arena, sum).expect("linear");
        assert_eq!(&*terms.coeffs, &[(VarId(2), 1.0), (VarId(0), 2.0), (VarId(1), 1.0)][..]);
        assert!(terms.constant.abs() < f64::EPSILON);
        assert_eq!(&*extract_linear(&arena, sum).unwrap().coeffs, &*terms.coeffs);
    }

    #[test]
    fn wide_sum_merges_repeated_vars_in_order() {
        let mut arena = ExprArena::new();
        let n = 50u32;
        let mut ids = Vec::new();
        for _ in 0..3 {
            for v in 0..n {
                ids.push(arena.push(ExprNode::Var(VarId(v))));
            }
        }
        let sum = arena.push(ExprNode::Add(ids.into_iter().collect()));
        let terms = extract_linear(&arena, sum).expect("linear");
        let expected: Vec<(VarId, f64)> = (0..n).map(|v| (VarId(v), 3.0)).collect();
        assert_eq!(&*terms.coeffs, expected.as_slice());
    }

    fn names(v: VarId) -> String {
        match v.0 {
            0 => "x".to_string(),
            1 => "y".to_string(),
            n => format!("v{n}"),
        }
    }

    #[test]
    fn describe_renders_the_first_nonlinear_summand() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let y = arena.push(ExprNode::Var(VarId(1)));

        let prod = arena.push(ExprNode::Mul(smallvec::smallvec![x, y]));
        assert_eq!(describe_nonlinear_term(&arena, prod, &names).as_deref(), Some("x * y"));

        let two = arena.constant(2.0);
        let pow = arena.push(ExprNode::Pow(x, two));
        assert_eq!(describe_nonlinear_term(&arena, pow, &names).as_deref(), Some("x^2"));

        let s = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        assert_eq!(describe_nonlinear_term(&arena, s, &names).as_deref(), Some("sin(x)"));

        let div = arena.push(ExprNode::Div(x, y));
        assert_eq!(describe_nonlinear_term(&arena, div, &names).as_deref(), Some("x / y"));
    }

    #[test]
    fn describe_isolates_the_nonlinear_part_of_a_mixed_expression() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let y = arena.push(ExprNode::Var(VarId(1)));
        let z = arena.push(ExprNode::Var(VarId(2)));
        let two = arena.constant(2.0);
        let two_z = arena.push(ExprNode::Mul(smallvec::smallvec![two, z]));
        let prod = arena.push(ExprNode::Mul(smallvec::smallvec![x, y]));
        let sum = arena.push(ExprNode::Add(smallvec::smallvec![two_z, prod]));
        assert_eq!(describe_nonlinear_term(&arena, sum, &names).as_deref(), Some("x * y"));
    }

    #[test]
    fn describe_returns_none_for_affine() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let three = arena.constant(3.0);
        let sum = arena.push(ExprNode::Add(smallvec::smallvec![x, three]));
        assert_eq!(describe_nonlinear_term(&arena, sum, &names), None);
    }

    #[test]
    fn describe_falls_back_to_index_for_unknown_var() {
        let mut arena = ExprArena::new();
        let a = arena.push(ExprNode::Var(VarId(7)));
        let b = arena.push(ExprNode::Var(VarId(8)));
        let prod = arena.push(ExprNode::Mul(smallvec::smallvec![a, b]));
        assert_eq!(describe_nonlinear_term(&arena, prod, &names).as_deref(), Some("v7 * v8"));
    }
}
