//! Subexpressions without decision variables.

use std::cell::RefCell;
use std::ops::ControlFlow::{self, Break, Continue};

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::arena::{ArenaAccess, ExprArena, ExprId, ExprNode, UnaryOp};
use crate::linear::whole_exponent;

#[cfg(test)]
pub(crate) fn constant_value(arena: &ExprArena, id: ExprId) -> Option<f64> {
    constant_value_access(arena, id, true)
}

#[cfg(test)]
pub(crate) fn constant_value_access(
    arena: &(impl ArenaAccess + ?Sized),
    id: ExprId,
    resolve_params: bool,
) -> Option<f64> {
    ConstantValues::default().get(arena, id, resolve_params)
}

/// Values of the constant subexpressions met while reading one expression.
/// Drop it before parameters change, and use it with a single arena.
#[doc(hidden)]
#[derive(Debug, Default)]
pub struct ConstantValues(RefCell<FxHashMap<ExprId, Constant>>);

#[derive(Clone, Copy, Debug)]
struct Constant {
    value: f64,
    /// The value that linear extraction gives, which rounds differently.
    /// NaN if a step is not finite.
    extracted: f64,
}

impl Constant {
    fn new(value: f64, extracted: f64) -> Self {
        Self { value, extracted: if extracted.is_finite() { extracted } else { f64::NAN } }
    }

    fn leaf(value: f64) -> Self {
        Self::new(value, value)
    }
}

impl ConstantValues {
    /// Evaluate `id` at the current parameter values, returning `None` if it
    /// contains a decision variable. `x^0` counts as the constant `1`, while a
    /// power with an infinite or NaN exponent is treated as variable.
    pub fn value(&self, arena: &ExprArena, id: ExprId) -> Option<f64> {
        self.get(arena, id, true)
    }

    /// [`Self::value`], where parameters have no value unless `resolve_params`
    /// is `true`. Always pass the same `resolve_params`.
    pub(crate) fn get(
        &self,
        arena: &(impl ArenaAccess + ?Sized),
        id: ExprId,
        resolve_params: bool,
    ) -> Option<f64> {
        self.find(arena, id, resolve_params).map(|constant| constant.value)
    }

    /// The value that linear extraction gives `id` by folding its operands.
    /// `None` also if a step is not finite, where extraction may still succeed.
    pub(crate) fn extracted(
        &self,
        arena: &(impl ArenaAccess + ?Sized),
        id: ExprId,
        resolve_params: bool,
    ) -> Option<f64> {
        self.find(arena, id, resolve_params)
            .map(|constant| constant.extracted)
            .filter(|value| value.is_finite())
    }

    fn find(
        &self,
        arena: &(impl ArenaAccess + ?Sized),
        id: ExprId,
        resolve_params: bool,
    ) -> Option<Constant> {
        if let Some(&constant) = self.0.borrow().get(&id) {
            return Some(constant);
        }

        is_constant(arena, id).then(|| self.evaluate(&Evaluator { arena, resolve_params }, id))?
    }

    fn evaluate(
        &self,
        evaluator: &Evaluator<'_, impl ArenaAccess + ?Sized>,
        root: ExprId,
    ) -> Option<Constant> {
        /// Reading this many operands again is faster than a lookup.
        const SMALL: usize = 4;

        let mut state = match evaluator.start(root) {
            Break(value) => return value,
            Continue(state) => state,
        };
        if child(state.node, SMALL).is_none()
            && let Break(value) = evaluator.next(&mut state)
        {
            return Some(value);
        }

        let mut known = self.0.borrow_mut();
        if !evaluator.resolve_params {
            return evaluator.finish(root, state, &mut known);
        }

        let mut constant = None;
        evaluator.arena.with_constants(&mut |cache| {
            constant = cache
                .values
                .get(&root)
                .copied()
                .or_else(|| evaluator.finish(root, state, &mut cache.values));
            true
        });
        known.extend(constant.map(|constant| (root, constant)));

        constant
    }
}

/// Whether `id` contains no decision variable.
pub(crate) fn is_constant(arena: &(impl ArenaAccess + ?Sized), id: ExprId) -> bool {
    let node = arena.get(id);
    if let Some(constant) = decided(arena, node) {
        return constant;
    }

    near(arena, node).unwrap_or_else(|| arena.with_constants(&mut |cache| cache.find(arena, id)))
}

/// Look for a variable close to an operator, which spares most of them the
/// cache. `None` means that it takes a search.
fn near(arena: &(impl ArenaAccess + ?Sized), node: &ExprNode) -> Option<bool> {
    const WIDTH: usize = 4;

    let mut constant = true;
    for index in 0..WIDTH {
        let Some(operand) = child(node, index) else { return constant.then_some(true) };
        let operand = arena.get(operand);
        match decided(arena, operand) {
            Some(true) => {}
            Some(false) => return Some(false),
            None => {
                constant = false;
                for index in 0..WIDTH {
                    let Some(inner) = child(operand, index) else { break };
                    if decided(arena, arena.get(inner)) == Some(false) {
                        return Some(false);
                    }
                }
            }
        }
    }

    None
}

/// Whether polynomial extraction rounds the exponent `e` to zero.
fn is_zero_exponent(e: f64) -> bool {
    (0.0..f64::EPSILON).contains(&e)
}

/// Whether a leaf or a special power is constant, and `None` for other operators.
fn decided(arena: &(impl ArenaAccess + ?Sized), node: &ExprNode) -> Option<bool> {
    match node {
        ExprNode::Const(_) | ExprNode::Param(_) => Some(true),
        ExprNode::Var(_) => Some(false),
        ExprNode::Linear { coeffs, .. } => Some(coeffs.is_empty()),
        ExprNode::Quadratic(q) => Some(q.linear().is_empty() && q.quadratic().is_empty()),
        ExprNode::Pow(_, exponent) => match arena.get(*exponent) {
            ExprNode::Const(e) if !e.is_finite() => Some(false),
            ExprNode::Const(e) if is_zero_exponent(*e) => Some(true),
            _ => None,
        },
        _ => None,
    }
}

/// The operand `index` of an operator.
fn child(node: &ExprNode, index: usize) -> Option<ExprId> {
    match node {
        ExprNode::Add(children)
        | ExprNode::Mul(children)
        | ExprNode::Min(children)
        | ExprNode::Max(children) => children.get(index).copied(),
        ExprNode::Unary(_, x) => (index == 0).then_some(*x),
        ExprNode::Pow(a, b)
        | ExprNode::Div(a, b)
        | ExprNode::Atan2(a, b)
        | ExprNode::Binary(_, a, b) => [*a, *b].get(index).copied(),
        ExprNode::Const(_)
        | ExprNode::Var(_)
        | ExprNode::Param(_)
        | ExprNode::Linear { .. }
        | ExprNode::Quadratic(_) => None,
    }
}

/// Which operator nodes contain decision variables, and the values of the
/// others at the current parameter values. Filled on demand.
#[derive(Clone, Debug, Default)]
pub(crate) struct ConstantCache {
    /// Indexed by [`ExprId`].
    known: Vec<Known>,
    values: FxHashMap<ExprId, Constant>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Known {
    #[default]
    Unknown,
    Constant,
    Variable,
}

impl ConstantCache {
    /// Discard the values, since parameters are about to change.
    pub(crate) fn forget_values(&mut self) {
        self.values.clear();
    }

    /// Discard the answers for `id`, whose node is about to change.
    pub(crate) fn forget(&mut self, id: ExprId) {
        self.values.remove(&id);
        if let Some(known) = self.known.get_mut(id.index()) {
            *known = Known::Unknown;
        }
    }

    pub(crate) fn clear(&mut self) {
        self.known.clear();
        self.values.clear();
    }

    fn find(&mut self, arena: &(impl ArenaAccess + ?Sized), root: ExprId) -> bool {
        if self.known.len() < arena.len() {
            self.known.resize(arena.len(), Known::Unknown);
        }

        match self.known[root.index()] {
            Known::Unknown => {}
            known => return known == Known::Constant,
        }

        let mut path = SmallVec::<[(ExprId, usize); 8]>::from_slice(&[(root, 0)]);
        while let Some((id, index)) = path.last_mut() {
            let Some(child) = child(arena.get(*id), *index) else {
                self.known[id.index()] = Known::Constant;
                path.pop();
                continue;
            };
            *index += 1;
            let known = match decided(arena, arena.get(child)) {
                Some(true) => Known::Constant,
                Some(false) => Known::Variable,
                None => self.known[child.index()],
            };
            match known {
                Known::Constant => {}
                Known::Unknown => path.push((child, 0)),
                Known::Variable => {
                    for (id, _) in path {
                        self.known[id.index()] = Known::Variable;
                    }

                    return false;
                }
            }
        }

        true
    }
}

/// Evaluates nodes without variables.
struct Evaluator<'a, A: ?Sized> {
    arena: &'a A,
    resolve_params: bool,
}

#[derive(Clone, Copy)]
struct ValueState<'a> {
    node: &'a ExprNode,
    index: usize,
    value: f64,
    second: f64,
    extracted: f64,
    leaves: f64,
    others: (usize, f64),
}

impl ValueState<'_> {
    /// Combine the next operand with the ones so far.
    fn accept(&mut self, Constant { value, extracted }: Constant) {
        match self.node {
            ExprNode::Add(_) => {
                self.value += value;
                self.extracted += extracted;
            }
            ExprNode::Mul(_) => {
                self.value *= value;
                self.extracted *= extracted;
                self.others = (self.others.0 + 1, extracted);
            }
            ExprNode::Min(_) => self.value = self.value.min(value),
            ExprNode::Max(_) => self.value = self.value.max(value),
            _ if self.index == 0 => (self.value, self.extracted) = (value, extracted),
            _ => self.second = value,
        }

        self.index += 1;
    }

    /// [`Self::accept`] for a number or parameter.
    fn accept_leaf(&mut self, value: f64) {
        if matches!(self.node, ExprNode::Mul(_)) {
            self.value *= value;
            self.extracted *= value;
            self.leaves *= value;
            self.index += 1;
        } else {
            self.accept(Constant::leaf(value));
        }
    }
}

impl<'a, A: ArenaAccess + ?Sized> Evaluator<'a, A> {
    fn start(&self, id: ExprId) -> ControlFlow<Option<Constant>, ValueState<'a>> {
        #[cfg(test)]
        tests::STARTED.set(tests::STARTED.get() + 1);

        let node = self.arena.get(id);
        let value = match node {
            ExprNode::Const(value) => return Break(Some(Constant::leaf(*value))),
            ExprNode::Param(p) => {
                return Break(
                    self.resolve_params.then(|| Constant::leaf(self.arena.param_value(*p))),
                );
            }
            ExprNode::Var(_) => return Break(None),
            ExprNode::Linear { coeffs, constant } => {
                return Break(coeffs.is_empty().then(|| Constant::leaf(*constant)));
            }
            ExprNode::Quadratic(q) => {
                let constant = q.linear().is_empty() && q.quadratic().is_empty();
                return Break(constant.then(|| Constant::leaf(q.constant())));
            }
            ExprNode::Pow(_, exponent) if matches!(self.arena.get(*exponent), ExprNode::Const(e) if is_zero_exponent(*e)) =>
            {
                return Break(Some(Constant::leaf(1.0)));
            }
            ExprNode::Mul(_) => 1.0,
            ExprNode::Min(_) => f64::INFINITY,
            ExprNode::Max(_) => f64::NEG_INFINITY,
            _ => 0.0,
        };

        Continue(ValueState {
            node,
            index: 0,
            value,
            second: 0.0,
            extracted: value,
            leaves: 1.0,
            others: (0, 1.0),
        })
    }

    /// Evaluate the rest of `root`, keeping the values of all operators.
    fn finish(
        &self,
        root: ExprId,
        mut state: ValueState<'a>,
        known: &mut FxHashMap<ExprId, Constant>,
    ) -> Option<Constant> {
        let mut step = self.next(&mut state);
        let mut stack = vec![(root, state)];
        loop {
            let (id, state) = stack.last_mut()?;
            match step {
                Continue(child) => {
                    if let Some(&value) = known.get(&child) {
                        state.accept(value);
                    } else {
                        match self.start(child) {
                            Break(value) => state.accept(value?),
                            Continue(state) => stack.push((child, state)),
                        }
                    }
                }
                Break(value) => {
                    known.insert(*id, value);
                    stack.pop();
                    match stack.last_mut() {
                        Some((_, parent)) => parent.accept(value),
                        None => return Some(value),
                    }
                }
            }

            step = self.next(&mut stack.last_mut()?.1);
        }
    }

    fn next(&self, state: &mut ValueState<'a>) -> ControlFlow<Constant, ExprId> {
        while let Some(child) = child(state.node, state.index) {
            match self.arena.get(child) {
                ExprNode::Const(value) => state.accept_leaf(*value),
                ExprNode::Param(p) if self.resolve_params => {
                    state.accept_leaf(self.arena.param_value(*p));
                }
                _ => {
                    return Continue(child);
                }
            }
        }

        let (a, b) = (state.value, state.second);
        let value = match state.node {
            ExprNode::Unary(op, _) => op.apply(a),
            ExprNode::Pow(..) => a.powf(b),
            ExprNode::Div(..) => a / b,
            ExprNode::Atan2(..) => a.atan2(b),
            ExprNode::Binary(op, ..) => op.apply(a, b),
            _ => a,
        };

        Break(Constant::new(value, self.extracted(state, value)))
    }

    /// The value of a finished node with the steps of the linear fold, whose
    /// other operators use `value`.
    fn extracted(&self, state: &ValueState<'a>, value: f64) -> f64 {
        match state.node {
            ExprNode::Add(_) => state.extracted,
            ExprNode::Mul(_) => match state.others {
                (1, other) => other * state.leaves,
                _ => state.extracted,
            },
            ExprNode::Unary(UnaryOp::Neg, _) => -state.extracted,
            ExprNode::Pow(_, exponent) => whole_exponent(self.arena, *exponent)
                .map_or(value, |exponent| state.extracted.powf(exponent)),
            ExprNode::Div(..) if !state.second.is_finite() => f64::NAN,
            ExprNode::Div(..) => state.extracted / state.second,
            _ => value,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BinaryOp, ExprClass, UnaryOp, VarId, classify, evaluate, extract_linear, extract_quadratic,
        split_affine, split_linear,
    };
    use smallvec::smallvec;

    thread_local! {
        /// Nodes that constant evaluation has started on this thread.
        pub(super) static STARTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[test]
    fn functions_of_parameters_are_constants() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let parameters = [2.0, 3.0].map(|value| arena.new_param(value));
        let [p, q] = parameters.map(|parameter| arena.param(parameter));
        let half = arena.push(ExprNode::Const(0.5));
        let mut push = |node| arena.push(node);
        let sum = push(ExprNode::Add(smallvec![p, q, half]));
        let constants = [
            push(ExprNode::Unary(UnaryOp::Exp, p)),
            push(ExprNode::Pow(p, half)),
            push(ExprNode::Pow(half, q)),
            push(ExprNode::Div(half, sum)),
            push(ExprNode::Atan2(p, q)),
            push(ExprNode::Binary(BinaryOp::Rem, p, q)),
            push(ExprNode::Min(smallvec![p, sum])),
            push(ExprNode::Max(smallvec![q, sum])),
        ];
        let square = push(ExprNode::Mul(smallvec![x, x]));
        let mut roots = Vec::new();
        for constant in constants {
            roots.push((push(ExprNode::Mul(smallvec![constant, x])), ExprClass::Linear));
            roots.push((push(ExprNode::Div(x, constant)), ExprClass::Linear));
            roots.push((push(ExprNode::Div(square, constant)), ExprClass::Quadratic));
            let quotient = push(ExprNode::Div(constant, x));
            roots.push((quotient, ExprClass::Nonlinear));
        }

        for [a, b] in [[2.0, 3.0], [0.7, 5.0]] {
            arena.set_param_values(&[(parameters[0], a), (parameters[1], b)]).unwrap();
            for constant in constants {
                let expected = evaluate(&arena, constant, &&[][..]).unwrap();
                let terms = extract_linear(&arena, constant).unwrap();
                assert!(terms.coeffs.is_empty());
                assert_eq!(terms.constant.to_bits(), expected.to_bits());
            }
            for &(root, class) in &roots {
                assert_eq!(classify(&arena, root), class);
                assert_eq!(extract_linear(&arena, root).is_some(), class == ExprClass::Linear);

                let quadratic = extract_quadratic(&arena, root);
                assert_eq!(quadratic.is_some(), class != ExprClass::Nonlinear);

                let Some(terms) = quadratic else { continue };
                let expected = evaluate(&arena, root, &&[1.7][..]).unwrap();
                let value = terms.linear().iter().map(|t| t.1 * 1.7).sum::<f64>()
                    + terms.quadratic().iter().map(|t| t.2 * 1.7 * 1.7).sum::<f64>();
                assert!((value - expected).abs() < 1e-12 * expected.abs(), "{value} {expected}");
            }
        }
    }

    #[test]
    fn zero_divisors_keep_the_class_but_have_no_coefficients() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let parameter = arena.new_param(4.0);
        let p = arena.param(parameter);
        let quotient = arena.push(ExprNode::Div(x, p));
        let log = arena.push(ExprNode::Unary(UnaryOp::Log, p));
        let scaled = arena.push(ExprNode::Mul(smallvec![log, x]));
        for value in [4.0, 0.0, 2.0] {
            arena.set_param_value(parameter, value).unwrap();
            for root in [quotient, scaled] {
                assert_eq!(classify(&arena, root), ExprClass::Linear);
                assert_eq!(extract_linear(&arena, root).is_some(), value != 0.0);
                assert_eq!(extract_quadratic(&arena, root).is_some(), value != 0.0);

                let (terms, residual) = split_linear(&arena, root);
                assert_eq!(
                    (terms.coeffs.len(), residual.len()),
                    if value == 0.0 { (0, 1) } else { (1, 0) }
                );
            }
        }
    }

    #[test]
    fn large_constants_stay_constant() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let parameters: Vec<_> = (0..5000).map(|i| arena.new_param(1.0 + f64::from(i))).collect();
        let ps: Vec<_> = parameters.iter().map(|&p| arena.param(p)).collect();
        let wide = arena.push(ExprNode::Add(ps.clone().into()));
        let mut deep = ps[0];
        for &p in &ps[1..] {
            deep = arena.push(ExprNode::Add(smallvec![deep, p]));
        }

        let mut doubled = ps[0];
        for _ in 0..60 {
            doubled = arena.push(ExprNode::Unary(UnaryOp::Sin, doubled));
            doubled = arena.push(ExprNode::Add(smallvec![doubled, doubled]));
        }

        let three = arena.push(ExprNode::Const(3.0));
        for constant in [wide, deep, doubled] {
            let cube = arena.push(ExprNode::Pow(constant, three));
            for node in [
                ExprNode::Div(x, constant),
                ExprNode::Mul(smallvec![constant, x]),
                ExprNode::Mul(smallvec![cube, x]),
            ] {
                let root = arena.push(node);
                assert_eq!(classify(&arena, root), ExprClass::Linear);

                let expected = evaluate(&arena, root, &&[1.0][..]).unwrap();
                let close = |value: f64| (value - expected).abs() <= 1e-12 * expected.abs();
                let linear = extract_linear(&arena, root).unwrap();
                assert!(linear.constant == 0.0 && close(linear.coeffs[0].1));

                let quadratic = extract_quadratic(&arena, root).unwrap();
                assert!(quadratic.quadratic().is_empty() && close(quadratic.linear()[0].1));
            }
            assert_eq!(
                constant_value(&arena, constant).unwrap().to_bits(),
                evaluate(&arena, constant, &&[][..]).unwrap().to_bits()
            );
            assert_eq!(constant_value_access(&arena, constant, false), None);

            let shifted = arena.push(ExprNode::Add(smallvec![constant, x]));
            assert_eq!(constant_value(&arena, shifted), None);
        }
    }

    #[test]
    fn cached_answers_follow_changed_nodes() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let parameter = arena.new_param(2.0);
        let p = arena.param(parameter);
        let log = arena.push(ExprNode::Unary(UnaryOp::Log, p));

        let sum = ArenaAccess::push_owned(&mut arena, ExprNode::Add(smallvec![log, p]));
        assert!(is_constant(&arena, sum));
        assert_eq!(ArenaAccess::append_sum(&mut arena, sum, x), Some(sum));
        assert!(!is_constant(&arena, sum));

        let inner = arena.push(ExprNode::Add(smallvec![log, p]));
        let outer = arena.push(ExprNode::Unary(UnaryOp::Exp, inner));
        assert!(is_constant(&arena, outer));

        *arena.get_mut(inner) = ExprNode::Add(smallvec![log, x]);
        assert!(!is_constant(&arena, outer));

        *arena.get_mut(inner) = ExprNode::Add(smallvec![log, p]);
        assert!(is_constant(&arena, outer));
    }

    #[test]
    fn cached_values_follow_changed_nodes() {
        let mut arena = ExprArena::new();
        let parameter = arena.new_param(1.0);
        let p = arena.param(parameter);
        let exp = arena.push(ExprNode::Unary(UnaryOp::Exp, p));
        let check = |arena: &ExprArena, id: ExprId, expected: f64| {
            for _ in 0..2 {
                assert_eq!(constant_value(arena, id).unwrap().to_bits(), expected.to_bits());
            }
        };

        let e = 1.0_f64.exp();
        let sum = ArenaAccess::push_owned(&mut arena, ExprNode::Add(smallvec![exp, p]));
        check(&arena, sum, e + 1.0);
        assert_eq!(ArenaAccess::append_sum(&mut arena, sum, p), Some(sum));
        check(&arena, sum, e + 1.0 + 1.0);

        let outer = arena.push(ExprNode::Unary(UnaryOp::Neg, sum));
        check(&arena, outer, -(e + 1.0 + 1.0));
        *arena.get_mut(sum) = ExprNode::Add(smallvec![exp, exp]);
        check(&arena, outer, -(e + e));

        let snapshot = arena.clone();
        arena.set_param_value(parameter, 0.0).unwrap();
        check(&arena, outer, -2.0);
        check(&snapshot, outer, -(e + e));
    }

    #[test]
    fn extractions_share_constants_until_parameters_change() {
        const N: u32 = 50;

        let mut arena = ExprArena::new();
        let parameters: Vec<_> = (0..N).map(|_| arena.new_param(1.0)).collect();
        let mut total = arena.param(parameters[0]);
        for &parameter in &parameters[1..] {
            let p = arena.param(parameter);
            total = arena.push(ExprNode::Add(smallvec![total, p]));
        }
        let rows: Vec<_> = (0..N)
            .map(|i| {
                let x = arena.var(VarId(i));
                arena.push(ExprNode::Div(x, total))
            })
            .collect();

        for value in [1.0, 2.0] {
            arena.set_param_value(parameters[0], value).unwrap();
            STARTED.set(0);
            let expected = 1.0 / (value + f64::from(N - 1));
            for &row in &rows {
                let linear = extract_linear(&arena, row).unwrap().coeffs[0].1;
                let quadratic = extract_quadratic(&arena, row).unwrap().linear()[0].1;
                assert_eq!([linear, quadratic].map(f64::to_bits), [expected.to_bits(); 2]);
            }
            assert!(STARTED.get() <= 3 * N as usize, "{} nodes", STARTED.get());
        }
    }

    #[test]
    fn every_level_is_searched_once() {
        let mut arena = ExprArena::new();
        let mut nested = arena.push(ExprNode::Var(VarId(0)));
        let mut levels = Vec::new();
        for _ in 0..200_000 {
            nested = arena.push(ExprNode::Unary(UnaryOp::Sin, nested));
            levels.push(nested);
        }

        for &level in levels.iter().rev() {
            assert_eq!(classify(&arena, level), ExprClass::Nonlinear);
        }
    }

    #[test]
    fn values_match_evaluation() {
        let (arena, ids) = crate::fold::test_arena();
        let mut constants = 0;
        for id in ids {
            let context: &[f64] = &[];
            if let Some(value) = constant_value(&arena, id)
                && let Ok(expected) = evaluate(&arena, id, &context)
            {
                constants += 1;
                assert_eq!(value.to_bits(), expected.to_bits());
            }
        }

        assert!(constants > 10, "{constants}");
    }

    #[test]
    fn extraction_evaluates_shared_constants_once() {
        const N: u32 = 50;

        let mut arena = ExprArena::new();
        let parameters: Vec<_> = (0..N).map(|_| arena.new_param(1.0)).collect();
        let ps: Vec<_> = parameters.iter().map(|&p| arena.param(p)).collect();
        let total = arena.push(ExprNode::Add(ps.clone().into()));
        let root = arena.push(ExprNode::Unary(UnaryOp::Sqrt, total));
        let mut nested = total;
        let mut terms = Vec::new();
        for i in 0..N {
            let x = arena.var(VarId(i));
            nested = arena.push(ExprNode::Unary(UnaryOp::Tanh, nested));
            let shifted = arena.push(ExprNode::Add(smallvec![total, ps[i as usize]]));
            for divisor in [total, shifted, nested] {
                terms.push(arena.push(ExprNode::Div(x, divisor)));
            }
            terms.push(arena.push(ExprNode::Mul(smallvec![x, root])));
        }
        let linear = arena.push(ExprNode::Add(terms.clone().into()));
        let x = arena.var(VarId(0));
        terms.push(arena.push(ExprNode::Unary(UnaryOp::Sin, x)));
        let mixed = arena.push(ExprNode::Add(terms.into()));
        let doubled = arena.push(ExprNode::Add(smallvec![mixed, mixed]));

        for value in [1.0, 2.0] {
            arena
                .set_param_values(&parameters.iter().map(|&p| (p, value)).collect::<Vec<_>>())
                .unwrap();
            let total = f64::from(N) * value;
            let mut nested = total;
            let expected: Vec<_> = (0..N)
                .map(|_| {
                    nested = nested.tanh();
                    1.0 / total + 1.0 / (total + value) + 1.0 / nested + total.sqrt()
                })
                .collect();
            let check = |name: &str, scale: f64, extract: &dyn Fn() -> Vec<(VarId, f64)>| {
                STARTED.set(0);
                let mut coefficients = extract();
                let started = STARTED.get();
                let constants = 2 * N as usize + 2;
                assert!(started <= 2 * constants, "{name} evaluated {started} nodes");

                coefficients.sort_unstable_by_key(|(variable, _)| variable.0);
                assert_eq!(coefficients.len(), expected.len(), "{name}");
                for ((_, actual), expected) in coefficients.iter().zip(&expected) {
                    assert!((actual - scale * expected).abs() < 1e-9, "{name}");
                }
            };

            check("linear", 1.0, &|| extract_linear(&arena, linear).unwrap().coeffs.into_owned());
            check("quadratic", 1.0, &|| {
                extract_quadratic(&arena, linear).unwrap().linear().to_vec()
            });
            for (root, scale) in [(mixed, 1.0), (doubled, 2.0)] {
                check("split_linear", scale, &|| split_linear(&arena, root).0.coeffs.into_owned());
                check("split_affine", scale, &|| split_affine(&arena, root).0.coeffs.into_owned());
            }
        }
    }

    #[test]
    fn splits_reject_the_constants_that_extraction_rejects() {
        let mut arena = ExprArena::new();
        let [x, y] = [0, 1].map(|variable| arena.var(VarId(variable)));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, y));
        let parameter = arena.new_param(710.0);
        let p = arena.param(parameter);
        let [two, zero, large] = [2.0, 0.0, 1e200].map(|value| arena.constant(value));

        let mut node = |node| arena.push(node);
        let exp = node(ExprNode::Unary(UnaryOp::Exp, p));
        let square = node(ExprNode::Pow(p, two));
        let factor = node(ExprNode::Pow(large, p));
        let nothing = node(ExprNode::Mul(smallvec![zero, square]));
        let constants = [
            node(ExprNode::Div(two, exp)),
            node(ExprNode::Mul(smallvec![nothing, large, factor])),
            node(ExprNode::Div(nothing, factor)),
        ];
        let reordered = node(ExprNode::Mul(smallvec![nothing, large, large]));

        for (value, finite) in [(710.0, false), (1.0, true), (710.0, false)] {
            arena.set_param_value(parameter, value).unwrap();
            for (constant, finite) in
                constants.into_iter().map(|constant| (constant, finite)).chain([(reordered, false)])
            {
                let term = arena.push(ExprNode::Mul(smallvec![constant, x]));
                assert_eq!(extract_linear(&arena, term).is_some(), finite);

                let sum = arena.push(ExprNode::Add(smallvec![term, sine]));
                let residuals = if finite { 1 } else { 2 };
                assert_eq!(split_linear(&arena, sum).1.len(), residuals);
                assert_eq!(split_affine(&arena, sum).1.len(), residuals);
            }
        }
    }

    #[test]
    fn splits_round_constants_like_extraction() {
        let mut arena = ExprArena::new();
        let [x, y] = [0, 1].map(|variable| arena.var(VarId(variable)));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, y));
        let [base, left, right] = [16.0, 0.1, 0.9].map(|value| {
            let parameter = arena.new_param(value);
            arena.param(parameter)
        });
        let near_one = arena.constant(0.999_999_999_999_999_9);
        let large = arena.constant(1e20);

        let mut node = |node| arena.push(node);
        let power = node(ExprNode::Pow(base, near_one));
        let log = node(ExprNode::Unary(UnaryOp::Log, base));
        let product = node(ExprNode::Mul(smallvec![left, log, right]));
        let reordered = node(ExprNode::Mul(smallvec![left, right, log]));
        let cases = [(power, base), (product, reordered)].map(|(minuend, subtrahend)| {
            let negated = node(ExprNode::Unary(UnaryOp::Neg, subtrahend));
            let difference = node(ExprNode::Add(smallvec![minuend, negated]));
            let term = node(ExprNode::Mul(smallvec![difference, large, x]));
            (difference, term, node(ExprNode::Add(smallvec![term, sine])))
        });

        let coefficient = |terms: &crate::LinearTerms<'_>| {
            terms.coeffs.iter().find(|(variable, _)| *variable == VarId(0)).map_or(0.0, |t| t.1)
        };
        for (difference, term, sum) in cases {
            assert!(constant_value(&arena, difference).unwrap().abs() > 0.0);

            let expected = coefficient(&extract_linear(&arena, term).unwrap()).abs();
            assert_eq!(expected.to_bits(), 0);

            let (terms, residual) = split_linear(&arena, sum);
            assert_eq!((coefficient(&terms).abs().to_bits(), residual.len()), (0, 1));

            let (terms, residual) = split_affine(&arena, sum);
            assert_eq!((coefficient(&terms).abs().to_bits(), residual.len()), (0, 1));
        }
    }

    #[test]
    fn overflowing_products_and_quotients_have_no_coefficients() {
        let mut arena = ExprArena::new();
        let mut node = |node| arena.push(node);
        let x = node(ExprNode::Var(VarId(0)));
        let terms = node(ExprNode::Linear { coeffs: vec![(VarId(0), 10.0)], constant: 1.0 });
        let parameter = arena.new_param(709.0);
        let factor = arena.new_param(1e10);
        let (p, q) = (arena.param(parameter), arena.param(factor));
        let exp = arena.push(ExprNode::Unary(UnaryOp::Exp, p));
        let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, p));
        let tiny = arena.push(ExprNode::Unary(UnaryOp::Exp, negated));
        let scaled = arena.push(ExprNode::Mul(smallvec![q, exp]));
        let roots = [
            ExprNode::Mul(smallvec![exp, terms]),
            ExprNode::Mul(smallvec![terms, exp]),
            ExprNode::Mul(smallvec![scaled, x]),
            ExprNode::Div(terms, tiny),
        ]
        .map(|node| arena.push(node));

        for (value, finite) in [(709.0, false), (2.0, true), (709.0, false)] {
            arena.set_param_value(parameter, value).unwrap();
            for root in roots {
                assert_eq!(classify(&arena, root), ExprClass::Linear);
                assert_eq!(extract_linear(&arena, root).is_some(), finite);
                assert_eq!(extract_quadratic(&arena, root).is_some(), finite);
                assert_eq!(split_linear(&arena, root).1.is_empty(), finite);
            }

            let single = arena.push(ExprNode::Mul(smallvec![exp, x]));
            assert_eq!(extract_linear(&arena, single).unwrap().coeffs[0].1, value.exp());
        }
    }

    #[test]
    fn overflowing_powers_have_no_coefficients() {
        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let parameter = arena.new_param(709.0);
        let p = arena.param(parameter);
        let exp = arena.push(ExprNode::Unary(UnaryOp::Exp, p));
        let [two, large] = [2.0, 200.0].map(|value| arena.constant(value));
        let square = arena.push(ExprNode::Pow(exp, two));
        let roots = [
            square,
            arena.push(ExprNode::Pow(p, large)),
            arena.push(ExprNode::Mul(smallvec![square, x])),
            arena.push(ExprNode::Add(smallvec![x, square])),
        ];

        for (value, finite) in [(709.0, false), (2.0, true), (709.0, false)] {
            arena.set_param_value(parameter, value).unwrap();
            for root in roots {
                assert_eq!(classify(&arena, root), ExprClass::Linear);
                assert_eq!(extract_linear(&arena, root).is_some(), finite);
                assert_eq!(extract_quadratic(&arena, root).is_some(), finite);
                assert_eq!(split_linear(&arena, root).1.is_empty(), finite);
            }
        }

        let infinity = arena.constant(f64::INFINITY);
        let power = arena.push(ExprNode::Pow(infinity, two));
        assert_eq!(extract_linear(&arena, power).unwrap().constant, f64::INFINITY);
    }

    #[test]
    fn overflowing_scalar_factors_have_no_coefficients() {
        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let parameters = [1e200, 1e200, 0.0].map(|value| arena.new_param(value));
        let [p, q, r] = parameters.map(|parameter| arena.param(parameter));
        let exp = arena.push(ExprNode::Unary(UnaryOp::Exp, r));
        let quotient = arena.push(ExprNode::Div(x, exp));
        let roots = [
            smallvec![p, quotient, q],
            smallvec![quotient, p, q],
            smallvec![p, q, quotient],
            smallvec![p, x, q],
        ]
        .map(|factors| arena.push(ExprNode::Mul(factors)));

        for (value, finite) in [(1e200, false), (2.0, true), (1e200, false)] {
            arena.set_param_value(parameters[1], value).unwrap();
            for root in roots {
                assert_eq!(classify(&arena, root), ExprClass::Linear);
                assert_eq!(extract_linear(&arena, root).is_some(), finite);
                assert_eq!(extract_quadratic(&arena, root).is_some(), finite);
                assert_eq!(split_linear(&arena, root).1.is_empty(), finite);
            }
        }

        let infinity = arena.constant(f64::INFINITY);
        for factors in [
            smallvec![infinity, quotient],
            smallvec![p, quotient, infinity],
            smallvec![p, q, infinity, quotient],
        ] {
            let root = arena.push(ExprNode::Mul(factors));
            assert_eq!(extract_linear(&arena, root).unwrap().coeffs[0].1, f64::INFINITY);
        }
    }

    #[test]
    fn only_nonnegative_exponents_round_to_the_zero_power() {
        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let parameter = arena.new_param(0.0);
        let p = arena.param(parameter);

        for exponent in [0.0, -0.0, 1e-17] {
            let exponent = arena.constant(exponent);
            let power = arena.push(ExprNode::Pow(x, exponent));
            assert_eq!(classify(&arena, power), ExprClass::Linear);
            assert_eq!(constant_value(&arena, power), Some(1.0));
            assert_eq!(extract_linear(&arena, power).unwrap().constant, 1.0);
            assert_eq!(extract_quadratic(&arena, power).unwrap().constant(), 1.0);
        }

        let exponent = arena.constant(-1e-17);
        let power = arena.push(ExprNode::Pow(x, exponent));
        assert_eq!(classify(&arena, power), ExprClass::Nonlinear);
        assert_eq!(constant_value(&arena, power), None);
        assert!(extract_linear(&arena, power).is_none());
        assert!(extract_quadratic(&arena, power).is_none());

        let power = arena.push(ExprNode::Pow(p, exponent));
        assert_eq!(classify(&arena, power), ExprClass::Linear);
        assert_eq!(constant_value(&arena, power), Some(f64::INFINITY));
        assert!(extract_linear(&arena, power).is_none());
        assert!(extract_quadratic(&arena, power).is_none());
    }
}
