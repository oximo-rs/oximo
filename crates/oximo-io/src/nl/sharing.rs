//! Shared subexpressions, written once as `V` segments (defined variables).
//!
//! A subexpression is shared when the same arena node is used more than once.
//! Nodes are identified by [`ExprId`] alone and never compared by hash or
//! structure, so two different expressions can never be merged.

use oximo_expr::{
    AffineResidual, ExprArena, ExprId, ExprNode, LinearTerms, UnaryOp, VarId, extract_linear,
};
use rustc_hash::FxHashMap;

use super::analyze::Analysis;
use super::permute::Permutation;

/// Variables up to which a shared affine expression stays inline.
const INLINE_TERMS: usize = 4;

/// What the emitter can do with a node.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Class {
    /// Not reachable from a nonlinear body.
    Unseen,
    /// Has no variables.
    Constant,
    /// Extracts to affine terms with variables.
    Affine,
    /// Needs its operator tree.
    Tree,
}

// Layout of the per-node flags.
const CLASS: u8 = 0b0_0111;
const USED: u8 = 0b0_1000;
const SHARED: u8 = 0b1_0000;

/// The bodies that use a node, directly or through other nodes.
type Owner = u32;
const UNUSED: Owner = 0;
const OBJECTIVE: Owner = u32::MAX;
const ROWS: Owner = u32::MAX - 1;
const BOTH: Owner = u32::MAX - 2;

fn join(current: Owner, user: Owner) -> Owner {
    match (current, user) {
        (UNUSED, _) => user,
        _ if current == user => current,
        (BOTH | OBJECTIVE, _) | (_, OBJECTIVE | BOTH) => BOTH,
        _ => ROWS,
    }
}

/// The defined variables of one export.
#[derive(Debug, Default)]
pub(crate) struct Sharing {
    /// Indexed by [`ExprId`]. Empty without nonlinear bodies.
    flags: Vec<u8>,
    /// The value of each [`Class::Constant`] node, and a bound on the
    /// coefficients of each [`Class::Affine`] one.
    numbers: Vec<f64>,
    index: FxHashMap<ExprId, u32>,
    /// Used by a row and the objective.
    both: Vec<ExprId>,
    /// Used by several rows.
    rows: Vec<ExprId>,
    /// Used by one row, as `(NL row, node)` in row order.
    row: Vec<(u32, ExprId)>,
    /// Used by the objective only.
    objective: Vec<ExprId>,
}

impl Sharing {
    /// Classify every nonlinear body and, if `share` is set, define the nodes
    /// that are used more than once.
    pub(crate) fn build(
        arena: &ExprArena,
        analysis: &Analysis,
        perm: &Permutation,
        share: bool,
    ) -> Self {
        let rows = perm.con_order.iter().enumerate().map(|(nl_row, &row)| {
            let owner = u32::try_from(nl_row + 1).expect("constraint count overflow");
            (owner, analysis.cons[row].residual.as_slice())
        });
        let objective = analysis.obj.iter().map(|obj| (OBJECTIVE, obj.residual.as_slice()));

        Self::from_bodies(arena, perm.var_order.len(), rows.chain(objective), share)
    }

    fn from_bodies<'r>(
        arena: &ExprArena,
        n_var: usize,
        bodies: impl Iterator<Item = (Owner, &'r [AffineResidual])>,
        share: bool,
    ) -> Self {
        let roots: Vec<(Owner, ExprId)> = bodies
            .flat_map(|(owner, residual)| residual.iter().map(move |r| (owner, r)))
            .filter_map(|(owner, residual)| match residual {
                AffineResidual::Full(source) => Some((owner, source.id())),
                AffineResidual::QuadraticPart(_) => None,
            })
            .collect();
        let mut sharing = Self::default();
        if roots.is_empty() {
            return sharing;
        }

        sharing.flags = vec![0; arena.len()];
        sharing.numbers = vec![0.0; arena.len()];
        let mut order = Vec::new();
        let mut any_shared = false;
        let mut stack = Vec::new();
        for &(_, root) in &roots {
            stack.push((root, false));
            sharing.classify(arena, &mut stack, &mut order, &mut any_shared);
            any_shared |= sharing.count_use(arena, root, &mut order);
        }

        if !share || !any_shared {
            return sharing;
        }

        let mut owners = vec![UNUSED; arena.len()];
        let mut pending = Vec::new();
        for &(user, root) in &roots {
            pending.push(root);
            while let Some(id) = pending.pop() {
                let owner = join(owners[id.index()], user);
                if owner == owners[id.index()] {
                    continue;
                }

                owners[id.index()] = owner;
                if sharing.class(id) == Class::Tree {
                    for_each_child(arena.get(id), |child| pending.push(child));
                }
            }
        }

        // Children come before parents within each group, and a definition only
        // uses its own group or an earlier one.
        for id in order {
            if sharing.flags[id.index()] & SHARED == 0 {
                continue;
            }

            if sharing.class(id) == Class::Affine && !is_wide(arena, id) {
                sharing.flags[id.index()] &= !SHARED;
                continue;
            }

            match owners[id.index()] {
                BOTH => sharing.both.push(id),
                ROWS => sharing.rows.push(id),
                OBJECTIVE => sharing.objective.push(id),
                UNUSED => unreachable!("a counted node has an owner"),
                row => sharing.row.push((row - 1, id)),
            }
        }

        sharing.row.sort_by_key(|&(row, _)| row);
        let ids = sharing.both.iter().chain(&sharing.rows);
        let ids = ids.chain(sharing.row.iter().map(|(_, id)| id)).chain(&sharing.objective);
        sharing.index = ids
            .enumerate()
            .map(|(i, &id)| (id, u32::try_from(n_var + i).expect("defined variable overflow")))
            .collect();

        sharing
    }

    /// Classify the nodes below those in `pending`, and append the nodes
    /// that could be defined to `order`.
    fn classify(
        &mut self,
        arena: &ExprArena,
        pending: &mut Vec<(ExprId, bool)>,
        order: &mut Vec<ExprId>,
        any_shared: &mut bool,
    ) {
        while let Some((id, finish)) = pending.pop() {
            if self.class(id) != Class::Unseen {
                continue;
            }

            let node = arena.get(id);
            if !finish && !is_zeroth_power(arena, node) {
                pending.push((id, true));
                let start = pending.len();
                for_each_child(node, |child| pending.push((child, false)));
                pending[start..].reverse();
                continue;
            }

            let (class, number) = self.class_of(arena, node);
            self.numbers[id.index()] = number;
            self.flags[id.index()] |= class as u8;
            if class == Class::Tree {
                for_each_child(node, |child| *any_shared |= self.count_use(arena, child, order));
                order.push(id);
            }
        }
    }

    /// Record one written use of `id`, returning whether a node is now shared.
    fn count_use(&mut self, arena: &ExprArena, id: ExprId, order: &mut Vec<ExprId>) -> bool {
        let any_shared = self.expand_overflowing(arena, id, order);

        self.count(arena, id, order) || any_shared
    }

    /// Turn `root` into a tree if it is affine but has no finite terms, and
    /// likewise the nodes that its operators then use.
    /// Returns whether one of these is now shared.
    fn expand_overflowing(
        &mut self,
        arena: &ExprArena,
        root: ExprId,
        order: &mut Vec<ExprId>,
    ) -> bool {
        if !self.overflows(arena, root) {
            return false;
        }

        let mut any_shared = false;
        let mut pending = vec![(root, false)];
        while let Some((id, finish)) = pending.pop() {
            if finish {
                for_each_child(arena.get(id), |child| {
                    any_shared |= self.count(arena, child, order);
                });
                order.push(id);
            } else if self.overflows(arena, id) {
                let flags = &mut self.flags[id.index()];
                *flags = (*flags & !CLASS) | Class::Tree as u8;
                self.numbers[id.index()] = f64::INFINITY;
                pending.push((id, true));
                for_each_child(arena.get(id), |child| pending.push((child, false)));
            }
        }

        any_shared
    }

    /// Whether an affine node is written with its operators, and a child could
    /// be defined.
    fn overflows(&self, arena: &ExprArena, id: ExprId) -> bool {
        // Nodes in use have been checked.
        if self.class(id) != Class::Affine || self.flags[id.index()] & USED != 0 {
            return false;
        }

        let mut definable = false;
        for_each_child(arena.get(id), |child| {
            definable |= self.class(child) != Class::Constant
                && !matches!(arena.get(child), ExprNode::Var(_));
        });

        definable && finite_terms(arena, id).is_none()
    }

    /// Count one use of `id`, returning whether it is now shared.
    fn count(&mut self, arena: &ExprArena, id: ExprId, order: &mut Vec<ExprId>) -> bool {
        let class = self.class(id);
        let countable = match class {
            Class::Tree => !self.is_monomial(arena, arena.get(id)),
            Class::Affine => match arena.get(id) {
                ExprNode::Var(_) => false,
                ExprNode::Linear { coeffs, .. } => coeffs.len() > INLINE_TERMS,
                _ => true,
            },
            _ => false,
        };
        if !countable {
            return false;
        }

        let flags = &mut self.flags[id.index()];
        if *flags & USED != 0 {
            *flags |= SHARED;
            return true;
        }

        *flags |= USED;
        if class == Class::Affine {
            order.push(id);
        }

        false
    }

    /// Whether a tree is one product or power of variables and numbers.
    fn is_monomial(&self, arena: &ExprArena, node: &ExprNode) -> bool {
        let is_leaf =
            |id: ExprId| matches!(arena.get(id), ExprNode::Var(_)) || self.value(id).is_some();
        match node {
            ExprNode::Quadratic(q) => {
                q.quadratic().len() == 1 && q.linear().is_empty() && q.constant() == 0.0
            }
            ExprNode::Mul(factors) => factors.len() <= 2 && factors.iter().all(|&id| is_leaf(id)),
            ExprNode::Pow(base, exponent) => is_leaf(*base) && is_leaf(*exponent),
            _ => false,
        }
    }

    /// Value of a node without variables whose children are classified, or
    /// `None` if it or a child is not finite.
    fn compute(&self, arena: &ExprArena, node: &ExprNode) -> Option<f64> {
        let value = |&id: &ExprId| self.value(id);
        let fold = |children: &[ExprId], start: f64, apply: fn(f64, f64) -> f64| {
            children.iter().try_fold(start, |acc, child| Some(apply(acc, value(child)?)))
        };
        let result = match node {
            ExprNode::Add(children) => fold(children, 0.0, |a, b| a + b)?,
            ExprNode::Mul(children) => fold(children, 1.0, |a, b| a * b)?,
            ExprNode::Min(children) => fold(children, f64::INFINITY, f64::min)?,
            ExprNode::Max(children) => fold(children, f64::NEG_INFINITY, f64::max)?,
            ExprNode::Unary(op, x) => op.apply(value(x)?),
            ExprNode::Binary(op, a, b) => op.apply(value(a)?, value(b)?),
            ExprNode::Pow(..) if is_zeroth_power(arena, node) => 1.0,
            ExprNode::Pow(_, b) if matches!(arena.get(*b), ExprNode::Const(e) if !e.is_finite()) => {
                return None;
            }
            ExprNode::Pow(a, b) => value(a)?.powf(value(b)?),
            ExprNode::Div(a, b) => value(a)? / value(b)?,
            ExprNode::Atan2(a, b) => value(a)?.atan2(value(b)?),
            _ => return None,
        };

        result.is_finite().then_some(result)
    }

    /// The class of a node whose children are classified, and its number.
    fn class_of(&self, arena: &ExprArena, node: &ExprNode) -> (Class, f64) {
        let affine = |coeffs: &[(VarId, f64)], constant: f64| {
            if coeffs.is_empty() {
                return (Class::Constant, constant);
            }

            let unique = coeffs.windows(2).all(|pair| pair[0].0.index() < pair[1].0.index());
            let coefficients = coeffs.iter().map(|&(_, c)| magnitude(c));
            let bound =
                if unique { coefficients.fold(0.0, f64::max) } else { coefficients.sum::<f64>() };
            (Class::Affine, bound.max(magnitude(constant)))
        };
        match node {
            ExprNode::Const(value) => return (Class::Constant, *value),
            ExprNode::Param(p) => return (Class::Constant, arena.param_value(*p)),
            ExprNode::Var(_) => return (Class::Affine, 1.0),
            ExprNode::Linear { coeffs, constant } => return affine(coeffs, *constant),
            ExprNode::Quadratic(q) if q.quadratic().is_empty() => {
                return affine(q.linear(), q.constant());
            }
            _ => {}
        }

        if let Some(value) = self.compute(arena, node) {
            return (Class::Constant, value);
        }

        let class = self.extracted_class(arena, node);
        // Numbers that overflow are written as ops.
        let bound =
            if class == Class::Affine { self.coefficient_bound(node) } else { f64::INFINITY };

        if bound.is_finite() { (Class::Affine, bound) } else { (Class::Tree, bound) }
    }

    /// Bound on every coefficient that extracting an affine operator node
    /// computes, or inf.
    fn coefficient_bound(&self, node: &ExprNode) -> f64 {
        let bound = |id: &ExprId| magnitude(self.numbers[id.index()]);
        match node {
            ExprNode::Unary(_, child) | ExprNode::Pow(child, _) => bound(child),
            ExprNode::Div(numerator, denominator) => {
                bound(numerator) / magnitude(self.numbers[denominator.index()])
            }
            ExprNode::Add(children) => children.iter().map(bound).sum(),
            ExprNode::Mul(children) => {
                // Partial prods can be larger than the result.
                let largest: f64 = children.iter().map(|child| bound(child).max(1.0)).product();
                if largest.is_finite() { children.iter().map(bound).product() } else { largest }
            }
            _ => f64::INFINITY,
        }
    }

    /// Mirrors what `extract_linear` accepts for a node without a finite value,
    /// The result is [`Class::Tree`] for all other nodes.
    fn extracted_class(&self, arena: &ExprArena, node: &ExprNode) -> Class {
        match node {
            ExprNode::Unary(UnaryOp::Neg, child) => self.class(*child),
            ExprNode::Add(children) => {
                children.iter().map(|&c| self.class(c)).max().unwrap_or(Class::Constant)
            }
            ExprNode::Mul(children) => {
                let factors = children.iter().map(|&c| self.class(c));
                match factors.clone().filter(|&c| c != Class::Constant).count() {
                    0 => Class::Constant,
                    1 => factors.max().expect("one nonconstant factor"),
                    _ => Class::Tree,
                }
            }
            ExprNode::Pow(..) if is_zeroth_power(arena, node) => Class::Constant,
            ExprNode::Pow(base, exponent) => {
                match (self.class(*base), integer_exponent(arena, *exponent)) {
                    (class, Some(1.0)) => class,
                    (Class::Constant, Some(_)) => Class::Constant,
                    _ => Class::Tree,
                }
            }
            ExprNode::Div(numerator, denominator) => {
                let class = self.class(*numerator);
                let divisible = matches!(class, Class::Constant | Class::Affine)
                    && self.value(*denominator).is_some_and(|value| value != 0.0);
                if divisible { class } else { Class::Tree }
            }
            _ => Class::Tree,
        }
    }

    pub(crate) fn class(&self, id: ExprId) -> Class {
        match self.flags.get(id.index()).map_or(0, |flags| flags & CLASS) {
            0 => Class::Unseen,
            1 => Class::Constant,
            2 => Class::Affine,
            _ => Class::Tree,
        }
    }

    /// The number to write for `id` if it has no variables and is finite.
    pub(crate) fn value(&self, id: ExprId) -> Option<f64> {
        let constant = self.class(id) == Class::Constant;

        constant.then(|| self.numbers[id.index()]).filter(|value| value.is_finite())
    }

    /// NL index of the variable that defines `id`.
    pub(crate) fn defined_index(&self, id: ExprId) -> Option<u32> {
        if self.flags.get(id.index()).is_none_or(|flags| flags & SHARED == 0) {
            return None;
        }

        self.index.get(&id).copied()
    }

    /// Definitions used by several bodies, in index order.
    pub(crate) fn common(&self) -> impl Iterator<Item = ExprId> {
        self.both.iter().chain(&self.rows).copied()
    }

    /// Definitions used by a single row, as `(NL row, node)` in index order.
    pub(crate) fn row(&self) -> &[(u32, ExprId)] {
        &self.row
    }

    /// Definitions used by the objective only, in index order.
    pub(crate) fn objective(&self) -> &[ExprId] {
        &self.objective
    }

    /// The `b,c,o,c1,o1` counts of the header.
    pub(crate) fn counts(&self) -> [usize; 5] {
        [self.both.len(), self.rows.len(), 0, self.row.len(), self.objective.len()]
    }
}

/// The nonnegative integer that `extract_linear` reads from an exponent.
fn integer_exponent(arena: &ExprArena, exponent: ExprId) -> Option<f64> {
    let ExprNode::Const(value) = *arena.get(exponent) else { return None };
    let integer = value.round();
    (value.is_finite() && value >= 0.0 && (value - integer).abs() < f64::EPSILON).then_some(integer)
}

/// The absolute value of `x`, and infinity for NaN.
fn magnitude(x: f64) -> f64 {
    if x.is_nan() { f64::INFINITY } else { x.abs() }
}

/// The affine terms of `id`, if they can be written as numbers.
pub(super) fn finite_terms(arena: &ExprArena, id: ExprId) -> Option<LinearTerms<'_>> {
    extract_linear(arena, id).filter(|terms| {
        terms.constant.is_finite() && terms.coeffs.iter().all(|(_, c)| c.is_finite())
    })
}

/// Whether the affine expression `id` is worth its own definition.
fn is_wide(arena: &ExprArena, id: ExprId) -> bool {
    finite_terms(arena, id)
        .is_some_and(|terms| terms.coeffs.iter().filter(|(_, c)| *c != 0.0).count() > INLINE_TERMS)
}

fn is_zeroth_power(arena: &ExprArena, node: &ExprNode) -> bool {
    matches!(node, ExprNode::Pow(_, exponent) if integer_exponent(arena, *exponent) == Some(0.0))
}

pub(crate) fn for_each_child(node: &ExprNode, mut visit: impl FnMut(ExprId)) {
    match node {
        ExprNode::Add(children)
        | ExprNode::Mul(children)
        | ExprNode::Min(children)
        | ExprNode::Max(children) => children.iter().copied().for_each(visit),
        ExprNode::Unary(_, child) => visit(*child),
        ExprNode::Pow(a, b)
        | ExprNode::Div(a, b)
        | ExprNode::Atan2(a, b)
        | ExprNode::Binary(_, a, b) => {
            visit(*a);
            visit(*b);
        }
        ExprNode::Const(_)
        | ExprNode::Var(_)
        | ExprNode::Param(_)
        | ExprNode::Linear { .. }
        | ExprNode::Quadratic(_) => {}
    }
}

#[cfg(test)]
impl Sharing {
    /// The sharing of a model whose only body is the objective `root`.
    pub(crate) fn of_objective(arena: &ExprArena, n_var: usize, root: ExprId) -> Self {
        let residual = [AffineResidual::Full(oximo_expr::WeightedExpr::once(root))];

        Self::from_bodies(arena, n_var, std::iter::once((OBJECTIVE, &residual[..])), true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owners_only_widen() {
        for (current, user, expected) in [
            (UNUSED, 3, 3),
            (UNUSED, OBJECTIVE, OBJECTIVE),
            (3, 3, 3),
            (3, 4, ROWS),
            (3, OBJECTIVE, BOTH),
            (OBJECTIVE, OBJECTIVE, OBJECTIVE),
            (OBJECTIVE, 3, BOTH),
            (ROWS, 3, ROWS),
            (ROWS, OBJECTIVE, BOTH),
            (BOTH, 3, BOTH),
            (BOTH, OBJECTIVE, BOTH),
        ] {
            assert_eq!(join(current, user), expected, "{current} + {user}");
        }
    }
}
