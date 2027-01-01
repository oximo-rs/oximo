//! Affine extraction from additive polynomial and nonlinear expressions.

use std::cmp::Ordering;

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::smallvec;

use crate::compensated_sum::CompensatedSum;
use crate::constant::ConstantValues;
use crate::fold::finite_inputs;
use crate::linear::as_linear_with;
use crate::{BinaryOp, ExprArena, ExprId, ExprNode, LinearTerms, UnaryOp, VarId, extract_linear};

/// An existing arena node taken `weight` times, where the weight is finite and
/// nonzero.
///
/// Splits use the weight for the signed number of occurrences.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WeightedExpr {
    id: ExprId,
    weight: f64,
}

impl WeightedExpr {
    /// `id` taken `weight` times, or `None` if the weight is zero or not finite.
    pub fn new(id: ExprId, weight: f64) -> Option<Self> {
        (weight.is_finite() && weight != 0.0).then_some(Self { id, weight })
    }

    /// `id` itself, with weight `1`.
    pub fn once(id: ExprId) -> Self {
        Self { id, weight: 1.0 }
    }

    /// Another node with the same weight.
    #[must_use]
    pub fn with_id(self, id: ExprId) -> Self {
        Self { id, ..self }
    }

    pub fn id(self) -> ExprId {
        self.id
    }

    pub fn weight(self) -> f64 {
        self.weight
    }

    /// The absolute value of the weight.
    pub fn magnitude(self) -> f64 {
        self.weight.abs()
    }

    pub fn is_negative(self) -> bool {
        self.weight < 0.0
    }

    /// Whether the weight is exactly `1` or `-1`.
    #[expect(clippy::float_cmp, reason = "only an exact unit weight can be omitted")]
    pub fn is_unit(self) -> bool {
        self.magnitude() == 1.0
    }
}

/// A weighted summand remaining after [`split_affine`] extracts affine terms.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum AffineResidual {
    /// The complete source expression.
    Full(WeightedExpr),
    /// Only the source [`ExprNode::Quadratic`]'s monomials.
    QuadraticPart(WeightedExpr),
}

impl AffineResidual {
    /// The original weighted source node.
    ///
    /// For [`Self::QuadraticPart`], evaluating this node also includes
    /// the affine terms already extracted by the split.
    pub fn source(self) -> WeightedExpr {
        match self {
            Self::Full(source) | Self::QuadraticPart(source) => source,
        }
    }
}

/// Split an expression into affine terms and weighted nonlinear summands.
///
/// Each distinct nonlinear summand is returned once, weighted by its signed
/// number of occurrences, and dropped if they cancel.
///
/// Eligible residual roots are published so later consuming arithmetic cannot
/// change them in place.
/// Constants and repeated coefficients across additive summands use Neumaier
/// compensated summation. Parameters are resolved at their current arena values.
/// Nonfinite inputs use ordinary IEEE arithmetic.
///
/// # Panics
/// Panics if `root` or a reachable child is not a valid ID in `arena`.
pub fn split_affine(arena: &ExprArena, root: ExprId) -> (LinearTerms<'_>, Vec<AffineResidual>) {
    if let ExprNode::Quadratic(terms) = arena.get(root) {
        let residual = if terms.quadratic().is_empty() {
            Vec::new()
        } else {
            arena.seal(root);
            vec![AffineResidual::QuadraticPart(WeightedExpr::once(root))]
        };
        return (LinearTerms::borrowed(terms.linear(), terms.constant()), residual);
    }

    if !matches!(arena.get(root), ExprNode::Add(_) | ExprNode::Unary(UnaryOp::Neg, _)) {
        return extract_linear(arena, root).map_or_else(
            || {
                (
                    LinearTerms::borrowed(&[], 0.0),
                    vec![AffineResidual::Full(WeightedExpr::once(root))],
                )
            },
            |terms| (terms, Vec::new()),
        );
    }

    if let ExprNode::Add(children) = arena.node(root)
        && let Some(linear) = variable_sum(arena, children)
    {
        return (linear, Vec::new());
    }
    if let Some(split) = split_additive(arena, root) {
        return split;
    }

    if let Some(terms) = extract_linear(arena, root).filter(is_finite) {
        return (terms, Vec::new());
    }
    arena.seal(root);
    (LinearTerms::borrowed(&[], 0.0), vec![AffineResidual::Full(WeightedExpr::once(root))])
}

fn is_finite(terms: &LinearTerms<'_>) -> bool {
    terms.constant.is_finite() && terms.coeffs.iter().all(|(_, c)| c.is_finite())
}

/// What a split returns for each nonlinear summand.
pub(crate) trait Summand: Copy {
    /// Whether an [`ExprNode::Quadratic`] leaves only its monomials, with the
    /// affine terms extracted.
    const SPLITS_QUADRATICS: bool;

    /// `monomials` marks a summand reduced by [`Self::SPLITS_QUADRATICS`].
    fn new(term: WeightedExpr, monomials: bool) -> Self;
    fn term(&mut self) -> &mut WeightedExpr;
}

impl Summand for WeightedExpr {
    const SPLITS_QUADRATICS: bool = false;

    fn new(term: WeightedExpr, _monomials: bool) -> Self {
        term
    }

    fn term(&mut self) -> &mut WeightedExpr {
        self
    }
}

impl Summand for AffineResidual {
    const SPLITS_QUADRATICS: bool = true;

    fn new(term: WeightedExpr, monomials: bool) -> Self {
        if monomials { Self::QuadraticPart(term) } else { Self::Full(term) }
    }

    fn term(&mut self) -> &mut WeightedExpr {
        match self {
            Self::Full(term) | Self::QuadraticPart(term) => term,
        }
    }
}

/// Split nested sums and negations below `root`, publishing and returning each
/// distinct nonlinear summand. Returns `None` if a count has no exact `f64`
/// value, if occurrences that can be undefined or infinite cancel, or if finite
/// inputs add up to a nonfinite coefficient or constant, which the original
/// grouping may avoid.
pub(crate) fn split_additive<T: Summand>(
    arena: &ExprArena,
    root: ExprId,
) -> Option<(LinearTerms<'static>, Vec<T>)> {
    let capacity = match arena.get(root) {
        ExprNode::Add(children) => children.len(),
        _ => 0,
    };
    let mut split = Split::new(arena, capacity);
    let cancelled = if stream_additive(&mut split, root) {
        merge_occurrences(&mut split.residual)
    } else {
        let cancelled;
        (split, cancelled) = accumulate_shared(arena, root)?;
        cancelled
    };

    if !always_finite(arena, cancelled, &split.constants) {
        return None;
    }

    let linear = LinearTerms::owned(split.coefficients.finish(), split.constant.value());
    if !is_finite(&linear) && finite_inputs(arena, root, true) {
        return None;
    }

    split.residual.reverse();

    Some((linear, split.residual))
}

fn variable_sum(arena: &ExprArena, children: &[ExprId]) -> Option<LinearTerms<'static>> {
    if !matches!(arena.node(*children.first()?), ExprNode::Var(_)) {
        return None;
    }

    let mut coefficients = Coefficients::with_capacity(children.len());
    for &child in children {
        let ExprNode::Var(variable) = arena.node(child) else { return None };
        coefficients.add(*variable, 1.0);
    }

    Some(LinearTerms::owned(coefficients.finish(), 0.0))
}

/// Whether `pending` and the nodes below have finite values wherever the
/// variables do. Exponentials do not, since moderate arguments overflow, but
/// overflowing products and sums are ignored.
fn always_finite(arena: &ExprArena, mut pending: Vec<ExprId>, constants: &ConstantValues) -> bool {
    let mut seen = FxHashSet::default();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }

        let constant = |id| constants.get(arena, id, true);
        if let Some(value) = constant(id) {
            if value.is_finite() {
                continue;
            }
            return false;
        }

        let finite = match arena.get(id) {
            ExprNode::Const(_) | ExprNode::Param(_) | ExprNode::Var(_) => true,
            ExprNode::Linear { coeffs, constant } => {
                constant.is_finite() && coeffs.iter().all(|(_, c)| c.is_finite())
            }
            ExprNode::Quadratic(q) => {
                q.constant().is_finite()
                    && q.linear().iter().all(|(_, c)| c.is_finite())
                    && q.quadratic().iter().all(|(_, _, c)| c.is_finite())
            }
            ExprNode::Add(children)
            | ExprNode::Mul(children)
            | ExprNode::Min(children)
            | ExprNode::Max(children) => {
                pending.extend_from_slice(children);
                true
            }
            ExprNode::Unary(op, child) => {
                pending.push(*child);
                matches!(
                    op,
                    UnaryOp::Neg
                        | UnaryOp::Abs
                        | UnaryOp::Cbrt
                        | UnaryOp::Sin
                        | UnaryOp::Cos
                        | UnaryOp::Tan
                        | UnaryOp::Atan
                        | UnaryOp::Tanh
                        | UnaryOp::Asinh
                        | UnaryOp::Floor
                        | UnaryOp::Ceil
                        | UnaryOp::Trunc
                        | UnaryOp::Round
                        | UnaryOp::Fract
                        | UnaryOp::NormCdf
                )
            }
            ExprNode::Pow(base, exponent) => {
                pending.push(*base);
                constant(*exponent).is_some_and(|e| e >= 0.0 && e.fract() == 0.0)
            }
            ExprNode::Div(left, right) | ExprNode::Binary(BinaryOp::Rem, left, right) => {
                pending.push(*left);
                constant(*right).is_some_and(|divisor| divisor.is_finite() && divisor != 0.0)
            }
            ExprNode::Atan2(y, x) => {
                pending.extend([*y, *x]);
                true
            }
            ExprNode::Binary(BinaryOp::SignPow, base, exponent) => {
                pending.push(*base);
                constant(*exponent).is_some_and(|e| e.is_finite() && e > 0.0)
            }
            ExprNode::Binary(BinaryOp::CEntropy, ..) => false,
        };
        if !finite {
            return false;
        }
    }

    true
}

/// Add up the weights of repeated nodes, keeping the last position of each, and
/// drop those that cancel. Returns the nodes that occur with both signs.
fn merge_occurrences<T: Summand>(residual: &mut Vec<T>) -> Vec<ExprId> {
    let mut cancelled = Vec::new();
    let mut ids = residual.iter_mut().map(|summand| summand.term().id.index());
    let Some(mut previous) = ids.next() else { return cancelled };
    let (mut rising, mut falling) = (true, true);
    for id in ids {
        rising &= previous < id;
        falling &= previous > id;
        previous = id;
    }

    if rising || falling {
        return cancelled;
    }

    let mut position = FxHashMap::default();
    let mut kept = residual.len();
    for index in (0..residual.len()).rev() {
        let WeightedExpr { id, weight } = *residual[index].term();
        let last = *position.entry(id).or_insert(kept - 1);
        if last == kept - 1 {
            kept -= 1;
            residual[kept] = residual[index];
        } else {
            let total = &mut residual[last].term().weight;
            if *total * weight < 0.0 {
                cancelled.push(id);
            }
            *total += weight;
        }
    }

    residual.drain(..kept);
    residual.retain_mut(|summand| {
        let weight = summand.term().weight;
        weight.is_finite() && weight != 0.0
    });

    cancelled
}

/// Terms collected from the leaves of an additive region.
struct Split<'a, T> {
    arena: &'a ExprArena,
    /// Number of operands of the root.
    width: usize,
    coefficients: Coefficients,
    constant: CompensatedSum,
    residual: Vec<T>,
    /// Extractions of operator nodes, `None` if they are not affine.
    extracted: FxHashMap<ExprId, Option<LinearTerms<'a>>>,
    constants: ConstantValues,
}

impl<'a, T: Summand> Split<'a, T> {
    fn new(arena: &'a ExprArena, capacity: usize) -> Self {
        Self {
            arena,
            width: capacity,
            coefficients: Coefficients::with_capacity(capacity),
            constant: CompensatedSum::default(),
            residual: Vec::new(),
            extracted: FxHashMap::default(),
            constants: ConstantValues::default(),
        }
    }

    /// Add `weight` times `id`, which is neither a sum nor a negation.
    #[inline]
    fn leaf(&mut self, id: ExprId, weight: f64) {
        let (coeffs, constant): (&[(VarId, f64)], f64) = match self.arena.get(id) {
            ExprNode::Var(variable) => return self.coefficients.add(*variable, weight),
            ExprNode::Const(value) => (&[], *value),
            ExprNode::Param(p) => (&[], self.arena.param_value(*p)),
            ExprNode::Linear { coeffs, constant } => (coeffs, *constant),
            ExprNode::Quadratic(terms) => {
                if !terms.quadratic().is_empty() {
                    self.summand(id, weight, T::SPLITS_QUADRATICS);
                    if !T::SPLITS_QUADRATICS {
                        return;
                    }
                }
                (terms.linear(), terms.constant())
            }
            _ => return self.operator(id, weight),
        };
        self.coefficients.extend(coeffs, weight);
        self.constant.add(weight * constant);
    }

    /// Add an operator node, extracting it once.
    fn operator(&mut self, id: ExprId, weight: f64) {
        let arena = self.arena;
        let constants = &self.constants;
        match self.extracted.entry(id).or_insert_with(|| as_linear_with(arena, id, true, constants))
        {
            Some(terms) => {
                self.coefficients.extend(&terms.coeffs, weight);
                self.constant.add(weight * terms.constant);
            }
            None => self.summand(id, weight, false),
        }
    }

    #[inline]
    fn summand(&mut self, id: ExprId, weight: f64, monomials: bool) {
        // Here, the occurrences of a shared summand can cancel.
        if weight != 0.0 {
            if self.residual.is_empty() {
                self.residual.reserve(self.width.min(256));
            }
            self.arena.seal(id);
            self.residual.push(T::new(WeightedExpr { id, weight }, monomials));
        }
    }
}

/// Stream trees directly. Returns `false` if a nested sum is shared, which
/// leaves `split` incomplete.
fn stream_additive<T: Summand>(split: &mut Split<'_, T>, root: ExprId) -> bool {
    let arena = split.arena;
    let mut seen: Option<FxHashSet<ExprId>> = None;
    let roots = [root];
    let mut pending: smallvec::SmallVec<[(&[ExprId], bool); 8]> = smallvec![(&roots[..], false)];
    while let Some((children, neg)) = pending.last_mut() {
        let Some((&id, rest)) = children.split_last() else {
            pending.pop();
            continue;
        };

        let neg = *neg;
        *children = rest;
        if rest.is_empty() {
            pending.pop();
        }

        match arena.get(id) {
            ExprNode::Add(children) => {
                if seen.is_none() {
                    let mut composite = children.iter().copied().filter(|&child| {
                        matches!(
                            arena.node(child),
                            ExprNode::Add(_) | ExprNode::Unary(UnaryOp::Neg, _)
                        )
                    });
                    if let (Some(first), Some(second)) = (composite.next(), composite.next()) {
                        if first == second {
                            return false;
                        }
                        seen = Some(FxHashSet::default());
                    }
                }

                if let Some(seen) = &mut seen
                    && !seen.insert(id)
                {
                    return false;
                }

                pending.push((children, neg));
            }
            ExprNode::Unary(UnaryOp::Neg, child) => {
                if let Some(seen) = &mut seen
                    && !seen.insert(id)
                {
                    return false;
                }
                pending.push((std::slice::from_ref(child), !neg));
            }
            // Since most leaves are variables, skip the general case for them.
            ExprNode::Var(variable) => {
                split.coefficients.add(*variable, if neg { -1.0 } else { 1.0 });
            }
            _ => split.leaf(id, if neg { -1.0 } else { 1.0 }),
        }
    }

    true
}

/// Signed occurrences of a node.
#[derive(Copy, Clone, Default)]
struct Occurrences {
    count: i128,
    cancels: bool,
}

impl Occurrences {
    /// Add the occurrences of a parent, or return `None` if the count overflows.
    fn add(&mut self, count: i128, cancels: bool) -> Option<()> {
        self.cancels |= cancels || self.count.signum() * count.signum() < 0;
        self.count = self.count.checked_add(count)?;

        Some(())
    }
}

/// Propagate occurrences through a region with shared sums. Also returns the
/// leaves that occur with both signs. Returns `None` if a count overflows or
/// that of a leaf has no exact `f64` value.
fn accumulate_shared<T: Summand>(
    arena: &ExprArena,
    root: ExprId,
) -> Option<(Split<'_, T>, Vec<ExprId>)> {
    let mut split = Split::new(arena, 0);
    let mut cancelled = Vec::new();
    let mut occurrences: FxHashMap<ExprId, Occurrences> = FxHashMap::default();
    let order = additive_order(arena, root);
    occurrences.insert(root, Occurrences { count: 1, cancels: false });
    for id in order.into_iter().rev() {
        let Occurrences { count, cancels } = occurrences[&id];
        match arena.get(id) {
            ExprNode::Add(children) => {
                for &child in children {
                    occurrences.entry(child).or_default().add(count, cancels)?;
                }
            }
            ExprNode::Unary(UnaryOp::Neg, child) => {
                occurrences.entry(*child).or_default().add(count.checked_neg()?, cancels)?;
            }
            _ => {
                if cancels {
                    cancelled.push(id);
                }
                split.leaf(id, exact_f64(count)?);
            }
        }
    }

    Some((split, cancelled))
}

/// `count` as an `f64`, or `None` if it would be rounded.
#[expect(clippy::cast_precision_loss, reason = "the significant bits fit the mantissa")]
fn exact_f64(count: i128) -> Option<f64> {
    let magnitude = count.unsigned_abs();
    let insignificant = magnitude.leading_zeros() + magnitude.trailing_zeros();

    (insignificant >= u128::BITS - f64::MANTISSA_DIGITS).then_some(count as f64)
}

/// The nodes of an additive region, children before parents.
fn additive_order(arena: &ExprArena, root: ExprId) -> Vec<ExprId> {
    let mut order = Vec::new();
    let mut seen = FxHashSet::default();
    let mut pending = vec![(root, false)];
    while let Some((id, finish)) = pending.pop() {
        if finish {
            order.push(id);
            continue;
        }
        if !seen.insert(id) {
            continue;
        }
        pending.push((id, true));
        match arena.get(id) {
            ExprNode::Add(children) => {
                pending.extend(children.iter().rev().map(|&child| (child, false)));
            }
            ExprNode::Unary(UnaryOp::Neg, child) => pending.push((*child, false)),
            _ => {}
        }
    }

    order
}

struct Coefficients {
    entries: Vec<(VarId, CompensatedSum)>,
    order: Option<Ordering>,
    slots: FxHashMap<VarId, usize>,
    dense: Option<DenseCoefficients>,
}

struct DenseCoefficients {
    base: usize,
    values: Vec<f64>,
    corrections: Vec<f64>,
    capacity: usize,
}

impl DenseCoefficients {
    #[inline]
    fn add(&mut self, index: usize, value: f64) {
        let sum = &mut self.values[index];
        if *sum == 0.0 {
            *sum = value;
            if index < self.corrections.len() && !value.is_finite() {
                self.corrections[index] = 0.0;
            }
            return;
        }

        let mut correction = 0.0;
        CompensatedSum::add_parts(sum, &mut correction, value);
        if correction != 0.0 {
            self.corrections.resize(self.values.len(), 0.0);
            self.corrections[index] += correction;
        } else if index < self.corrections.len() && !sum.is_finite() {
            self.corrections[index] = 0.0;
        }
    }

    fn into_coefficients(mut self) -> Vec<(VarId, f64)> {
        for (sum, correction) in self.values.iter_mut().zip(self.corrections) {
            *sum += correction;
        }

        let mut coefficients = Vec::with_capacity(self.capacity);
        for (index, coefficient) in self.values.into_iter().enumerate() {
            if coefficient != 0.0 {
                let variable =
                    VarId(u32::try_from(self.base + index).expect("observed variable ID"));
                coefficients.push((variable, coefficient));
            }
        }

        coefficients
    }

    fn into_entries(self) -> Vec<(VarId, CompensatedSum)> {
        let mut entries = Vec::with_capacity(self.capacity);
        for (index, sum) in self.values.into_iter().enumerate() {
            let correction = self.corrections.get(index).copied().unwrap_or(0.0);
            if sum != 0.0 || correction != 0.0 {
                let variable =
                    VarId(u32::try_from(self.base + index).expect("observed variable ID"));
                entries.push((variable, CompensatedSum::from_parts(sum, correction)));
            }
        }

        entries
    }
}

impl Coefficients {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            order: Some(Ordering::Equal),
            slots: FxHashMap::default(),
            dense: None,
        }
    }

    #[inline]
    fn add(&mut self, variable: VarId, value: f64) {
        if let Some(order) = &mut self.order {
            if let Some((last, coefficient)) = self.entries.last_mut() {
                let direction = last.index().cmp(&variable.index());
                if direction == Ordering::Equal {
                    coefficient.add(value);
                    return;
                }
                if *order == Ordering::Equal {
                    *order = direction;
                }
                if *order != direction {
                    self.index(variable);
                    self.order = None;
                }
            }

            if self.order.is_some() {
                self.entries.push((variable, CompensatedSum::new(value)));
                return;
            }
        }

        if let Some(dense) = &mut self.dense
            && let Some(index) =
                variable.index().checked_sub(dense.base).filter(|&i| i < dense.values.len())
        {
            dense.add(index, value);
            return;
        }

        if let Some(dense) = self.dense.take() {
            self.entries = dense.into_entries();
            self.index_sparse();
        }

        match self.slots.entry(variable) {
            std::collections::hash_map::Entry::Occupied(slot) => {
                self.entries[*slot.get()].1.add(value);
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(self.entries.len());
                self.entries.push((variable, CompensatedSum::new(value)));
            }
        }
    }

    fn index(&mut self, variable: VarId) {
        let (minimum, maximum) = self
            .entries
            .iter()
            .fold((variable.index(), variable.index()), |(minimum, maximum), (var, _)| {
                (minimum.min(var.index()), maximum.max(var.index()))
            });

        // Align a bounded dense range around clustered IDs.
        let limit = self.entries.capacity().saturating_mul(4).clamp(128, 131_072);
        let mut size = self.entries.capacity().clamp(16, 131_072).next_power_of_two();
        while size <= limit {
            let base = minimum & !(size - 1);

            if maximum - base < size {
                let mut dense = DenseCoefficients {
                    base,
                    values: vec![0.0; size],
                    corrections: Vec::new(),
                    capacity: self.entries.capacity().min(size),
                };
                for (variable, sum) in std::mem::take(&mut self.entries) {
                    let index = variable.index() - base;
                    let (sum, correction) = sum.parts();
                    dense.values[index] = sum;
                    if correction != 0.0 {
                        dense.corrections.resize(size, 0.0);
                        dense.corrections[index] = correction;
                    }
                }
                self.dense = Some(dense);
                return;
            }

            size *= 2;
        }

        self.index_sparse();
    }

    fn index_sparse(&mut self) {
        self.slots.reserve(self.entries.capacity());
        self.slots.extend(self.entries.iter().enumerate().map(|(i, (var, _))| (*var, i)));
    }

    fn extend(&mut self, terms: &[(VarId, f64)], sign: f64) {
        if self.order == Some(Ordering::Less) {
            for &(variable, coefficient) in terms {
                self.add(variable, sign * coefficient);
            }
        } else {
            for &(variable, coefficient) in terms.iter().rev() {
                self.add(variable, sign * coefficient);
            }
        }
    }

    fn finish(self) -> Vec<(VarId, f64)> {
        if let Some(dense) = self.dense {
            return dense.into_coefficients();
        }
        let mut coefficients: Vec<_> = self
            .entries
            .into_iter()
            .map(|(variable, coefficient)| (variable, coefficient.value()))
            .filter(|&(_, coefficient)| coefficient != 0.0)
            .collect();
        match self.order {
            Some(Ordering::Greater) => coefficients.reverse(),
            None => coefficients.sort_unstable_by_key(|&(variable, _)| variable.index()),
            _ => {}
        }
        coefficients
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::{QuadraticTerms, evaluate};

    use super::*;

    #[test]
    fn dense_and_sparse_coefficients_preserve_corrections_when_partial_sums_cancel() {
        for sparse in [false, true] {
            let mut arena = ExprArena::new();
            let mut terms = vec![(10, 1e16), (8, 1.0), (9, 1.0), (10, 1.0)];
            if sparse {
                terms.push((u32::MAX, 1.0));
            }
            terms.extend([(10, -1e16), (10, 2.0)]);
            let children = terms
                .into_iter()
                .rev()
                .map(|(variable, coefficient)| {
                    arena.linear(vec![(VarId(variable), coefficient)], 0.0)
                })
                .collect();

            let root = arena.push(ExprNode::Add(children));
            let (linear, residual) = split_affine(&arena, root);
            let mut expected = vec![(VarId(8), 1.0), (VarId(9), 1.0), (VarId(10), 3.0)];
            if sparse {
                expected.push((VarId(u32::MAX), 1.0));
            }
            assert_eq!(linear.coeffs.as_ref(), expected);
            assert_eq!(residual, []);
        }
    }

    #[test]
    fn unweighted_variable_sums_merge_duplicates_and_preserve_large_ids() {
        let mut arena = ExprArena::new();
        let variables = [u32::MAX, 3, 1, 3, u32::MAX, 2, 1];
        let children = variables.map(|variable| arena.var(VarId(variable))).into_iter().collect();
        let root = arena.push(ExprNode::Add(children));
        let (linear, residual) = split_affine(&arena, root);
        assert_eq!(
            linear.coeffs.as_ref(),
            [(VarId(1), 2.0), (VarId(2), 1.0), (VarId(3), 2.0), (VarId(u32::MAX), 2.0)]
        );
        assert_eq!(linear.constant, 0.0);
        assert_eq!(residual, []);
    }

    #[test]
    fn shared_affine_leaf_extraction_observes_parameter_rebinding() {
        let mut arena = ExprArena::new();
        let variable = VarId(0);
        let affine = arena.linear(vec![(variable, 2.0)], 1.0);
        let parameter_id = arena.new_param(1.5);
        let parameter = arena.param(parameter_id);
        let scaled = arena.push(ExprNode::Mul([parameter, affine].into_iter().collect()));
        let root = arena.push(ExprNode::Add((0..1024).map(|_| scaled).collect()));
        for value in [1.5, 2.5] {
            arena.set_param_value(parameter_id, value).unwrap();
            let (linear, residual) = split_affine(&arena, root);
            assert_eq!(linear.coeffs.as_ref(), [(variable, value * 2048.0)]);
            assert_eq!(linear.constant, value * 1024.0);
            assert_eq!(residual, []);
        }
    }

    #[test]
    fn clustered_high_ids_and_dense_to_sparse_transitions_keep_sorted_coefficients() {
        for variables in [
            [1_000_010, 1_000_008, 1_000_009, 1_000_031, 1_000_008, 1_000_031],
            [10, 8, 9, u32::MAX, 8, u32::MAX],
        ] {
            let mut arena = ExprArena::new();
            let children = variables
                .iter()
                .rev()
                .map(|&var| arena.linear(vec![(VarId(var), 1.0)], 0.0))
                .collect();
            let root = arena.push(ExprNode::Add(children));
            let (linear, residual) = split_affine(&arena, root);
            let expected = [
                (VarId(variables[1]), 2.0),
                (VarId(variables[2]), 1.0),
                (VarId(variables[0]), 1.0),
                (VarId(variables[3]), 2.0),
            ];
            assert_eq!(linear.coeffs.as_ref(), expected);
            assert_eq!(residual, []);
        }
    }

    #[test]
    fn ordered_and_shuffled_coefficients_keep_compensated_duplicate_sums() {
        let mut arena = ExprArena::new();
        let mut terms: Vec<_> = (0..16)
            .flat_map(|variable| {
                [1e16, 1.0, -1e16].map(|coefficient| (VarId(variable), coefficient))
            })
            .collect();
        for order in 0..3 {
            match order {
                1 => terms.reverse(),
                2 => {
                    let count = terms.len();
                    for index in 0..count {
                        terms.swap(index, (index * 19 + 7) % count);
                    }
                }
                _ => {}
            }
            let children = terms
                .iter()
                .map(|&(variable, coefficient)| arena.linear(vec![(variable, coefficient)], 0.0))
                .collect();
            let root = arena.push(ExprNode::Add(children));
            let (linear, residual) = split_affine(&arena, root);
            let expected: Vec<_> = (0..16).map(|variable| (VarId(variable), 1.0)).collect();
            assert_eq!(linear.coeffs.as_ref(), expected);
            assert_eq!(residual, []);
        }
    }

    #[test]
    fn polynomial_affine_terms_preserve_small_values_through_cancellation() {
        let mut arena = ExprArena::new();
        let variable = VarId(0);
        for values in [[1e16, 1.0, -1e16], [-1e16, 1e16, 1.0], [1.0, -1e16, 1e16]] {
            let children = values
                .into_iter()
                .map(|value| {
                    arena.push(ExprNode::Quadratic(Arc::new(
                        QuadraticTerms::from_coefficients(
                            vec![(variable, variable, 1.0)],
                            vec![(variable, value)],
                            value,
                        )
                        .unwrap(),
                    )))
                })
                .collect();

            let root = arena.push(ExprNode::Add(children));
            let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, root));
            for (root, expected) in [(root, 1.0), (negated, -1.0)] {
                let (linear, residual) = split_affine(&arena, root);
                assert_eq!(linear.constant, expected);
                assert_eq!(linear.coeffs.as_ref(), &[(variable, expected)]);
                assert_eq!(residual.len(), 3);
            }
        }
    }

    #[test]
    fn additive_affine_subregions_are_not_rounded_before_polynomial_splitting() {
        let mut arena = ExprArena::new();
        let variable = VarId(0);
        let constants = [1e16, 1.0, -1e16].map(|value| arena.constant(value));
        let affine = arena.push(ExprNode::Add(constants.into_iter().collect()));
        let (linear, residual) = split_affine(&arena, affine);
        assert_eq!(linear.constant, 1.0);
        assert_eq!(residual, []);

        let quadratic = arena.push(ExprNode::Quadratic(Arc::new(
            QuadraticTerms::from_coefficients(vec![(variable, variable, 1.0)], Vec::new(), 2.0)
                .unwrap(),
        )));
        let root = arena.push(ExprNode::Add([affine, quadratic].into_iter().collect()));
        let (linear, residual) = split_affine(&arena, root);
        assert_eq!(linear.constant, 3.0);
        assert_eq!(residual.len(), 1);
    }

    #[test]
    fn shared_affine_dags_do_not_expand_into_every_additive_path() {
        let mut arena = ExprArena::new();
        let variable = VarId(0);
        let mut root = arena.linear(vec![(variable, 2.0)], 1.0);
        for _ in 0..40 {
            root = arena.push(ExprNode::Add([root, root].into_iter().collect()));
        }
        let (linear, residual) = split_affine(&arena, root);
        assert_eq!(linear.constant, 2.0_f64.powi(40));
        assert_eq!(linear.coeffs.as_ref(), &[(variable, 2.0_f64.powi(41))]);
        assert_eq!(residual, []);
    }

    #[test]
    fn shared_nonlinear_sums_return_each_summand_once_with_its_weight() {
        let mut arena = ExprArena::new();
        let [x, y] = [VarId(0), VarId(1)];
        let affine = arena.linear(vec![(y, 3.0)], 1.0);
        let var = arena.var(x);
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, var));
        let quadratic = arena.push(ExprNode::Quadratic(Arc::new(
            QuadraticTerms::from_coefficients(vec![(x, x, 1.0)], vec![(x, 2.0)], 0.5).unwrap(),
        )));
        let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, quadratic));
        let mut root = arena.push(ExprNode::Add([affine, sine, negated].into_iter().collect()));
        for _ in 0..40 {
            root = arena.push(ExprNode::Add([root, root].into_iter().collect()));
        }
        let count = 2.0_f64.powi(40);
        let (linear, residual) = split_affine(&arena, root);
        assert_eq!(linear.coeffs.as_ref(), &[(x, -2.0 * count), (y, 3.0 * count)]);
        assert_eq!(linear.constant, 0.5 * count);
        assert_eq!(residual.len(), 2);
        assert!(residual.contains(&AffineResidual::Full(WeightedExpr::new(sine, count).unwrap())));
        assert!(residual.contains(&AffineResidual::QuadraticPart(
            WeightedExpr::new(quadratic, -count).unwrap()
        )));

        let opposite = arena.push(ExprNode::Unary(UnaryOp::Neg, root));
        let cancelled = arena.push(ExprNode::Add([root, opposite].into_iter().collect()));
        assert_eq!(split_affine(&arena, cancelled).1, []);
    }

    /// `(t + y) + (t + z)` and `(t + y) - (t + z)`, where the sums themselves
    /// are not shared.
    #[test]
    fn summands_of_several_sums_are_merged_and_can_cancel() {
        let mut arena = ExprArena::new();
        let [x, y, z] = [0, 1, 2].map(|v| arena.var(VarId(v)));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        let quadratic = arena.push(ExprNode::Quadratic(Arc::new(
            QuadraticTerms::from_coefficients(
                vec![(VarId(0), VarId(0), 1.0)],
                vec![(VarId(0), 2.0)],
                0.5,
            )
            .unwrap(),
        )));
        for (term, linear_x) in [(sine, 0.0), (quadratic, 2.0)] {
            let first = arena.push(ExprNode::Add([term, y].into_iter().collect()));
            let second = arena.push(ExprNode::Add([term, z].into_iter().collect()));
            let sum = arena.push(ExprNode::Add([first, second].into_iter().collect()));
            let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, second));
            let difference = arena.push(ExprNode::Add([first, negated].into_iter().collect()));

            let twice = WeightedExpr::new(term, 2.0).unwrap();
            let (linear, residual) = split_affine(&arena, sum);
            assert_eq!(residual.iter().map(|r| r.source()).collect::<Vec<_>>(), [twice]);
            assert_eq!(linear.constant, linear_x / 2.0);
            assert_eq!(crate::split_linear(&arena, sum).1, [twice]);

            let expected = [(VarId(1), 1.0), (VarId(2), -1.0)];
            let (linear, residual) = split_affine(&arena, difference);
            assert_eq!((linear.coeffs.as_ref(), linear.constant), (&expected[..], 0.0));
            assert_eq!(residual, []);

            let (linear, residual) = crate::split_linear(&arena, difference);
            assert_eq!((linear.coeffs.as_ref(), linear.constant), (&expected[..], 0.0));
            assert_eq!(residual, []);
        }
    }

    #[test]
    fn occurrences_merge_at_their_first_position_and_can_cancel() {
        let merge = |terms: &[(u32, f64)]| {
            let reversed = terms.iter().rev();
            let mut summands: Vec<_> =
                reversed.map(|&(id, weight)| WeightedExpr { id: ExprId(id), weight }).collect();
            merge_occurrences(&mut summands);
            summands.reverse();
            summands.into_iter().map(|term| (term.id.0, term.weight)).collect::<Vec<_>>()
        };
        for unique in [&[][..], &[(3, 1.0)], &[(1, 1.0), (4, -1.0)], &[(4, 1.0), (1, 1.0)]] {
            assert_eq!(merge(unique), unique);
        }

        assert_eq!(merge(&[(2, 1.0), (2, 1.0)]), [(2, 2.0)]);
        assert_eq!(
            merge(&[(5, 1.0), (2, 1.0), (7, -1.0), (2, -1.0), (5, 1.0), (1, 1.0)]),
            [(5, 2.0), (7, -1.0), (1, 1.0)]
        );
    }

    #[test]
    fn overflowing_occurrence_counts_keep_the_root_whole() {
        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        let mut root = arena.push(ExprNode::Add([x, sine].into_iter().collect()));
        for _ in 0..1024 {
            root = arena.push(ExprNode::Add([root, root].into_iter().collect()));
        }
        let (linear, residual) = split_affine(&arena, root);
        assert_eq!((linear.coeffs.len(), linear.constant), (0, 0.0));
        assert_eq!(residual, [AffineResidual::Full(WeightedExpr::once(root))]);

        let (linear, residual) = crate::split_linear(&arena, root);
        assert_eq!((linear.coeffs.len(), linear.constant), (0, 0.0));
        assert_eq!(residual, [WeightedExpr::once(root)]);
    }

    #[test]
    fn overflowing_affine_roots_are_kept_whole() {
        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let largest = arena.constant(f64::MAX);
        let mut doubled = x;
        for _ in 0..1023 {
            doubled = arena.push(ExprNode::Add(smallvec![doubled, doubled]));
        }
        let (linear, residual) = split_affine(&arena, doubled);
        assert_eq!(residual, []);
        assert_eq!(linear.coeffs.as_ref(), [(VarId(0), 2.0_f64.powi(1023))]);

        for (term, value) in [(doubled, 0.0), (largest, f64::INFINITY)] {
            let root = arena.push(ExprNode::Add(smallvec![term, term]));
            let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, root));
            for (root, value) in [(root, value), (negated, -value)] {
                assert_eq!(evaluate(&arena, root, &&[0.0][..]).unwrap(), value);
                let (linear, residual) = split_affine(&arena, root);
                assert_eq!((linear.coeffs.len(), linear.constant), (0, 0.0));
                assert_eq!(residual, [AffineResidual::Full(WeightedExpr::once(root))]);
            }
        }
    }

    #[test]
    fn counts_beyond_the_f64_integers_keep_single_occurrences() {
        let mut arena = ExprArena::new();
        let [x, y] = [0, 1].map(|variable| arena.var(VarId(variable)));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        let cosine = arena.push(ExprNode::Unary(UnaryOp::Cos, y));
        let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, sine));
        let mixed = arena.push(ExprNode::Add(smallvec![negated, cosine]));

        let point = [1.0, 2.0];
        for (term, exact) in [(negated, true), (mixed, false)] {
            let [many, opposite] = [term, sine].map(|mut id| {
                for _ in 0..53 {
                    id = arena.push(ExprNode::Add(smallvec![id, id]));
                }
                id
            });
            let cancelled = arena.push(ExprNode::Add(smallvec![many, opposite]));
            let root = arena.push(ExprNode::Add(smallvec![cancelled, term]));

            let expected = if exact {
                WeightedExpr::new(sine, -1.0).unwrap()
            } else {
                WeightedExpr::once(root)
            };
            let (linear, residual) = split_affine(&arena, root);
            assert_eq!((linear.coeffs.len(), linear.constant), (0, 0.0));
            assert_eq!(residual, [AffineResidual::Full(expected)]);

            let (linear, residual) = crate::split_linear(&arena, root);
            assert_eq!((linear.coeffs.len(), linear.constant), (0, 0.0));
            assert_eq!(residual, [expected]);

            let value = |id| evaluate(&arena, id, &&point[..]).unwrap();
            assert_eq!(expected.weight() * value(expected.id()), value(root));
        }
    }

    #[test]
    fn rounded_counts_do_not_cancel_affine_terms() {
        const COUNT: f64 = 9_007_199_254_740_992.0;

        let mut arena = ExprArena::new();
        let [x, y] = [0, 1].map(|variable| arena.var(VarId(variable)));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, y));
        let opposite = arena.linear(vec![(VarId(0), COUNT)], 0.0);
        let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, x));
        let mut many = negated;
        for _ in 0..53 {
            many = arena.push(ExprNode::Add(smallvec![many, many]));
        }

        let cancelled = arena.push(ExprNode::Add(smallvec![many, opposite]));
        let root = arena.push(ExprNode::Add(smallvec![cancelled, negated, sine]));
        assert_eq!(evaluate(&arena, root, &&[1.0, 0.0][..]).unwrap(), -1.0);
        assert_eq!(split_affine(&arena, root).1, [AffineResidual::Full(WeightedExpr::once(root))]);
        assert_eq!(crate::split_linear(&arena, root).1, [WeightedExpr::once(root)]);
    }

    #[test]
    fn only_exact_counts_become_weights() {
        let limit = 1_i128 << f64::MANTISSA_DIGITS;
        for (count, weight) in [
            (0, Some(0.0)),
            (-3, Some(-3.0)),
            (limit - 1, Some(9_007_199_254_740_991.0)),
            (limit, Some(9_007_199_254_740_992.0)),
            (limit + 1, None),
            (-limit - 1, None),
            (limit + 2, Some(9_007_199_254_740_994.0)),
            (i128::MAX, None),
            (i128::MIN, Some(-(2.0_f64.powi(127)))),
        ] {
            assert_eq!(exact_f64(count), weight, "{count}");
        }
    }

    #[test]
    fn overflowing_affine_sums_keep_the_value_of_the_source() {
        const LARGE: f64 = 1e308;

        let mut arena = ExprArena::new();
        let [x, y] = [0, 1].map(|variable| arena.var(VarId(variable)));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, y));
        let [minus, plus] = [-LARGE, LARGE].map(|value| arena.constant(value));
        let [minus_x, plus_x] =
            [minus, plus].map(|factor| arena.push(ExprNode::Mul(smallvec![factor, x])));

        let point = [1e-308, 0.0];
        for (negative, positive, value) in [(minus_x, plus_x, 1.0), (minus, plus, LARGE)] {
            let cancelled = arena.push(ExprNode::Add(smallvec![negative, positive]));
            let affine = arena.push(ExprNode::Add(smallvec![cancelled, positive]));
            let root = arena.push(ExprNode::Add(smallvec![affine, sine]));
            let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, root));
            let opposite = arena.push(ExprNode::Add(smallvec![root, negated]));
            let shared = arena.push(ExprNode::Add(smallvec![opposite, root]));

            for (root, expected) in
                [(affine, value), (root, value), (negated, -value), (shared, value)]
            {
                let source = evaluate(&arena, root, &&point[..]).unwrap();
                assert!((source / expected - 1.0).abs() < 1e-12, "{source} != {expected}");

                let (linear, residual) = split_affine(&arena, root);
                let residual = residual.into_iter().map(AffineResidual::source).collect();
                for (linear, residual) in [(linear, residual), crate::split_linear(&arena, root)] {
                    assert_eq!(residual.is_empty(), root == affine);
                    let split = linear.constant
                        + linear.coeffs.iter().map(|&(v, c)| c * point[v.index()]).sum::<f64>()
                        + residual
                            .iter()
                            .map(|term| {
                                term.weight() * evaluate(&arena, term.id(), &&point[..]).unwrap()
                            })
                            .sum::<f64>();
                    assert!((split / source - 1.0).abs() < 1e-12, "{split} != {source}");
                }
            }
        }
    }

    #[test]
    fn summands_with_nonfinite_inputs_do_not_cancel() {
        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        let infinity = arena.constant(f64::INFINITY);
        let undefined = arena.push(ExprNode::Div(infinity, infinity));
        let maximum = arena.push(ExprNode::Max(smallvec![x, infinity]));
        let product = arena.push(ExprNode::Mul(smallvec![infinity, sine]));

        let mut roots = Vec::new();
        for term in [undefined, maximum, product, infinity] {
            for inner in [term, arena.push(ExprNode::Add(smallvec![term, sine]))] {
                let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, inner));
                for children in [
                    smallvec![inner, negated],
                    smallvec![inner, inner, negated],
                    smallvec![negated, inner, negated],
                ] {
                    let root = arena.push(ExprNode::Add(children));
                    roots.extend([root, arena.push(ExprNode::Unary(UnaryOp::Neg, root))]);
                }
            }
            for root in roots.drain(..) {
                assert!(evaluate(&arena, root, &&[1.0][..]).unwrap().is_nan());
                let (linear, residual) = split_affine(&arena, root);
                let affine = (linear, residual.into_iter().map(AffineResidual::source).collect());
                for (linear, residual) in [affine, crate::split_linear(&arena, root)] {
                    if !linear.constant.is_nan() {
                        assert_eq!((linear.coeffs.len(), linear.constant), (0, 0.0));
                        assert_eq!(residual, [WeightedExpr::once(root)]);
                    }
                }
            }
        }

        for inner in [sine, arena.push(ExprNode::Add(smallvec![sine, x]))] {
            let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, inner));
            let root = arena.push(ExprNode::Add(smallvec![inner, negated, maximum]));
            let expected = WeightedExpr::once(maximum);
            assert_eq!(split_affine(&arena, root).1, [AffineResidual::Full(expected)]);
            assert_eq!(crate::split_linear(&arena, root).1, [expected]);
        }
    }

    #[test]
    fn summands_that_can_be_undefined_do_not_cancel() {
        let mut arena = ExprArena::new();
        let [x, y] = [0, 1].map(|variable| arena.var(VarId(variable)));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        let [zero, half, two, thousand] =
            [0.0, 0.5, 2.0, 1000.0].map(|value| arena.constant(value));
        let negative = arena.linear(vec![(VarId(1), 1.0)], -0.5);
        let large = arena.linear(vec![(VarId(1), -1000.0)], 1000.0);
        let power = arena.push(ExprNode::Pow(x, two));
        let exp = arena.push(ExprNode::Unary(UnaryOp::Exp, thousand));
        let quotient = arena.push(ExprNode::Div(x, y));

        for (node, cancels) in [
            (ExprNode::Div(zero, zero), false),
            (ExprNode::Div(x, y), false),
            (ExprNode::Div(sine, y), false),
            (ExprNode::Unary(UnaryOp::Sin, quotient), false),
            (ExprNode::Unary(UnaryOp::Log, y), false),
            (ExprNode::Unary(UnaryOp::Exp, large), false),
            (ExprNode::Pow(negative, half), false),
            (ExprNode::Mul(smallvec![exp, sine]), false),
            (ExprNode::Binary(BinaryOp::Rem, x, y), false),
            (ExprNode::Div(sine, two), true),
            (ExprNode::Mul(smallvec![sine, power]), true),
            (ExprNode::Atan2(y, x), true),
            (ExprNode::Unary(UnaryOp::Tanh, power), true),
            (ExprNode::Binary(BinaryOp::Rem, x, two), true),
            (ExprNode::Binary(BinaryOp::SignPow, x, half), true),
        ] {
            let term = arena.push(node);
            for inner in [term, arena.push(ExprNode::Add(smallvec![term, sine]))] {
                let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, inner));
                let root = arena.push(ExprNode::Add(smallvec![inner, negated]));
                let expected = if cancels { vec![] } else { vec![WeightedExpr::once(root)] };

                let (linear, residual) = split_affine(&arena, root);
                let affine = (linear, residual.into_iter().map(AffineResidual::source).collect());
                for (linear, residual) in [affine, crate::split_linear(&arena, root)] {
                    assert_eq!((linear.coeffs.len(), linear.constant), (0, 0.0));
                    assert_eq!(residual, expected, "{:?}", arena.node(term));
                }

                let source = evaluate(&arena, root, &&[0.0, 0.0][..]).unwrap();
                assert_eq!(source.is_nan(), !cancels, "{:?}", arena.node(term));
            }
        }
    }

    #[test]
    fn weights_are_finite_and_nonzero() {
        let id = ExprId(3);
        for weight in [0.0, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(WeightedExpr::new(id, weight), None);
        }
        assert_eq!(WeightedExpr::new(id, 1.0), Some(WeightedExpr::once(id)));

        let term = WeightedExpr::new(id, -2.5).unwrap().with_id(ExprId(4));
        assert_eq!((term.id(), term.weight(), term.magnitude()), (ExprId(4), -2.5, 2.5));
        assert!(term.is_negative() && !term.is_unit());
    }

    #[test]
    fn direct_polynomials_borrow_coefficients_and_nonfinite_constants_keep_ieee_values() {
        let mut arena = ExprArena::new();
        let variable = VarId(0);
        let quadratic = arena.push(ExprNode::Quadratic(Arc::new(
            QuadraticTerms::from_coefficients(
                vec![(variable, variable, 1.0)],
                vec![(variable, 2.0)],
                3.0,
            )
            .unwrap(),
        )));
        let (linear, _) = split_affine(&arena, quadratic);
        assert!(matches!(linear.coeffs, std::borrow::Cow::Borrowed(_)));

        let infinity = arena.constant(f64::INFINITY);
        let root = arena.push(ExprNode::Add([infinity, quadratic].into_iter().collect()));
        assert_eq!(split_affine(&arena, root).0.constant, f64::INFINITY);

        let negative = arena.push(ExprNode::Unary(UnaryOp::Neg, infinity));
        let invalid = arena.push(ExprNode::Add([infinity, negative].into_iter().collect()));
        assert!(split_affine(&arena, invalid).0.constant.is_nan());
    }

    #[test]
    fn split_affine_preserves_values_for_direct_nested_and_negated_quadratics() {
        let mut arena = ExprArena::new();
        let [x, y, z] = [VarId(0), VarId(1), VarId(2)];
        let quadratic = arena.push(ExprNode::Quadratic(Arc::new(
            QuadraticTerms::from_coefficients(
                vec![(x, y, 2.0), (y, y, 3.0)],
                vec![(x, 5.0), (z, -4.0)],
                7.0,
            )
            .unwrap(),
        )));
        let affine = arena.linear(vec![(z, 11.0)], -2.0);
        let nested = arena.push(ExprNode::Add([affine, quadratic].into_iter().collect()));
        let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, quadratic));
        let nonlinear = arena.push(ExprNode::Unary(UnaryOp::Sin, quadratic));
        let mixed = arena.push(ExprNode::Add([affine, quadratic, nonlinear, negated].into()));
        let negated_mixed = arena.push(ExprNode::Unary(UnaryOp::Neg, mixed));

        for root in [quadratic, nested, negated, nonlinear, mixed, negated_mixed] {
            let (linear, residual) = split_affine(&arena, root);
            for values in [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-2.0, 3.0, -4.0]] {
                let linear_value = linear.constant
                    + linear
                        .coeffs
                        .iter()
                        .map(|&(variable, coefficient)| coefficient * values[variable.index()])
                        .sum::<f64>();
                let residual_value = residual
                    .iter()
                    .map(|term| {
                        let source = term.source();
                        let value = match term {
                            AffineResidual::Full(_) => {
                                evaluate(&arena, source.id(), &&values[..]).unwrap()
                            }
                            AffineResidual::QuadraticPart(_) => {
                                let ExprNode::Quadratic(terms) = arena.get(source.id()) else {
                                    panic!("quadratic residual")
                                };
                                terms
                                    .quadratic()
                                    .iter()
                                    .map(|&(a, b, coefficient)| {
                                        coefficient * values[a.index()] * values[b.index()]
                                    })
                                    .sum()
                            }
                        };
                        source.weight() * value
                    })
                    .sum::<f64>();
                let expected = evaluate(&arena, root, &&values[..]).unwrap();
                assert!(
                    (linear_value + residual_value - expected).abs() < 1e-10,
                    "root {root:?} at {values:?}: linear {linear_value} + residual {residual_value} != {expected}"
                );
            }
        }
    }
}
