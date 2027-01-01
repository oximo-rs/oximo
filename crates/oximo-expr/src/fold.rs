//! Streaming, stack-safe folds.
//! Only shared compound nodes retain results.
//! Unshared intermediates are moved into their parent immediately.
use std::ops::ControlFlow;

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::arena::{ArenaAccess, ExprId, ExprNode, UnaryOp};

/// Lazily allocated sum frames.
pub(crate) type SumFrames<'a> = Option<Box<Vec<(&'a [ExprId], f64)>>>;

/// A conservative absolute-sum bound on contributions to additive folds.
/// If this overflows, original grouping may have overflowed even when a
/// regrouped result is finite.
pub(crate) fn record_sum_magnitude(bound: &std::cell::Cell<f64>, contribution: f64) {
    let previous = bound.get();
    if previous.is_finite() {
        bound.set(previous + contribution.abs());
    }
}

/// Rare-path check whether all numbers in `roots` are finite.
pub(crate) fn finite_inputs(
    arena: &(impl ArenaAccess + ?Sized),
    roots: &[ExprId],
    resolve_params: bool,
) -> bool {
    validate_numeric_inputs(arena, roots, resolve_params).is_ok()
}

pub(crate) enum NumericInputError {
    Parameterized,
    NonFinite,
}

pub(crate) fn validate_numeric_inputs(
    arena: &(impl ArenaAccess + ?Sized),
    roots: &[ExprId],
    resolve_params: bool,
) -> Result<(), NumericInputError> {
    let mut seen = FxHashSet::default();
    let mut stack = SmallVec::<[ExprId; 16]>::from_slice(roots);
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        match arena.get(id) {
            ExprNode::Const(c) if !c.is_finite() => return Err(NumericInputError::NonFinite),
            ExprNode::Param(p) => {
                if !resolve_params {
                    return Err(NumericInputError::Parameterized);
                }
                if !arena.param_value(*p).is_finite() {
                    return Err(NumericInputError::NonFinite);
                }
            }
            ExprNode::Linear { coeffs, constant } => {
                if !constant.is_finite() || coeffs.iter().any(|(_, c)| !c.is_finite()) {
                    return Err(NumericInputError::NonFinite);
                }
            }
            ExprNode::Quadratic(q) => {
                if !q.constant.is_finite()
                    || q.linear.iter().any(|(_, c)| !c.is_finite())
                    || q.quadratic.iter().any(|(_, _, c)| !c.is_finite())
                {
                    return Err(NumericInputError::NonFinite);
                }
            }
            ExprNode::Add(c) | ExprNode::Mul(c) | ExprNode::Min(c) | ExprNode::Max(c) => {
                stack.extend_from_slice(c);
            }
            ExprNode::Unary(_, child) => stack.push(*child),
            ExprNode::Pow(a, b)
            | ExprNode::Div(a, b)
            | ExprNode::Atan2(a, b)
            | ExprNode::Binary(_, a, b) => {
                stack.extend_from_slice(&[*a, *b]);
            }
            ExprNode::Const(_) | ExprNode::Var(_) => {}
        }
    }
    Ok(())
}

pub(crate) trait Folder {
    type Value: Clone;
    type State;
    fn start(&self, id: ExprId) -> ControlFlow<Option<Self::Value>, Self::State>;
    fn next(&self, state: &mut Self::State) -> ControlFlow<Option<Self::Value>, ExprId>;
    fn accept(&self, state: &mut Self::State, value: Self::Value);
    /// Inline an unshared child into the current accumulator, when compatible.
    fn inline(&self, _state: &mut Self::State, _child: ExprId) -> bool {
        false
    }
    /// The value of an operand that need not be folded.
    fn known(&self, _id: ExprId) -> Option<Self::Value> {
        None
    }
}

fn is_compound(arena: &(impl ArenaAccess + ?Sized), id: ExprId) -> bool {
    #[cfg(test)]
    count_operand();

    matches!(
        arena.get(id),
        ExprNode::Add(_)
            | ExprNode::Mul(_)
            | ExprNode::Min(_)
            | ExprNode::Max(_)
            | ExprNode::Unary(_, _)
            | ExprNode::Pow(_, _)
            | ExprNode::Div(_, _)
            | ExprNode::Atan2(_, _)
            | ExprNode::Binary(_, _, _)
    )
}

/// Compound nodes that folding `root` meets more than once, and the values of
/// its [`Folder::known`] operands, which are not searched.
fn shared_nodes<F: Folder>(
    arena: &(impl ArenaAccess + ?Sized),
    root: ExprId,
    folder: &F,
) -> (FxHashSet<ExprId>, FxHashMap<ExprId, F::Value>) {
    let mut known = FxHashMap::default();
    let mut seen = FxHashSet::default();
    let mut shared = FxHashSet::default();
    let mut stack = SmallVec::<[ExprId; 16]>::new();
    // Only compound roots can have shared descendants. Leaves need no scan.
    if is_compound(arena, root) {
        seen.insert(root);
        stack.push(root);
    }
    while let Some(id) = stack.pop() {
        if id != root
            && let Some(value) = folder.known(id)
        {
            known.insert(id, value);
            continue;
        }

        match arena.get(id) {
            ExprNode::Add(children) | ExprNode::Mul(children) => {
                for &child in children {
                    if !is_compound(arena, child) {
                        continue;
                    }
                    if seen.insert(child) {
                        stack.push(child);
                    } else {
                        shared.insert(child);
                    }
                }
            }
            ExprNode::Unary(UnaryOp::Neg, inner)
            | ExprNode::Pow(inner, _)
            | ExprNode::Div(inner, _) => {
                if is_compound(arena, *inner) {
                    if seen.insert(*inner) {
                        stack.push(*inner);
                    } else {
                        shared.insert(*inner);
                    }
                }
            }
            ExprNode::Unary(..)
            | ExprNode::Atan2(..)
            | ExprNode::Binary(..)
            | ExprNode::Min(_)
            | ExprNode::Max(_)
            | ExprNode::Const(_)
            | ExprNode::Var(_)
            | ExprNode::Param(_)
            | ExprNode::Linear { .. }
            | ExprNode::Quadratic(_) => {}
        }
    }
    (shared, known)
}

pub(crate) fn fold<F: Folder>(
    arena: &(impl ArenaAccess + ?Sized),
    root: ExprId,
    folder: F,
) -> Option<F::Value> {
    let mut state = match folder.start(root) {
        ControlFlow::Break(value) => return value,
        ControlFlow::Continue(state) => state,
    };
    // Flat sums are completed without a traversal stack or sharing metadata.
    let mut step = folder.next(&mut state);
    if let ControlFlow::Break(value) = step {
        return value;
    }
    let mut shared: Option<FxHashSet<ExprId>> = None;
    let mut cache = FxHashMap::<ExprId, F::Value>::default();
    let mut stack = vec![(root, state)];
    loop {
        let (id, state) = stack.last_mut()?;
        match step {
            ControlFlow::Continue(child) => {
                if shared.is_none() && is_compound(arena, child) {
                    let (nodes, known) = shared_nodes(arena, root, &folder);
                    shared = Some(nodes);
                    cache = known;
                }

                let is_shared = shared.as_ref().is_some_and(|shared| shared.contains(&child));
                if let Some(value) = cache.get(&child) {
                    folder.accept(state, value.clone());
                } else if !is_shared && folder.inline(state, child) {
                } else {
                    match folder.start(child) {
                        ControlFlow::Break(value) => folder.accept(state, value?),
                        ControlFlow::Continue(state) => stack.push((child, state)),
                    }
                }
            }
            ControlFlow::Break(value) => {
                let value = value?;
                if shared.as_ref().is_some_and(|shared| shared.contains(id)) {
                    cache.insert(*id, value.clone());
                }
                stack.pop();
                match stack.last_mut() {
                    Some((_, parent)) => folder.accept(parent, value),
                    None => return Some(value),
                }
            }
        }
        step = folder.next(&mut stack.last_mut()?.1);
    }
}

#[cfg(test)]
pub(crate) fn count_operand() {
    tests::OPERANDS.set(tests::OPERANDS.get() + 1);
}

#[cfg(test)]
pub(crate) fn test_arena() -> (crate::ExprArena, Vec<ExprId>) {
    use crate::{UnaryOp, VarId};
    use smallvec::smallvec;
    let mut arena = crate::ExprArena::new();
    let mut ids = vec![];
    for c in [-0.0, 0.0, 1.0, 2.0, 3.0, -2.0, 1e16, -1e16, 1e-16] {
        ids.push(arena.push(ExprNode::Const(c)));
    }
    for v in 0..5 {
        ids.push(arena.push(ExprNode::Var(VarId(v))));
    }
    ids.push(arena.push(ExprNode::Linear {
        coeffs: vec![(VarId(2), -0.0), (VarId(0), 1e16), (VarId(0), -1e16)],
        constant: -0.0,
    }));
    let parameters = [0.0, 0.5, -3.0].map(|value| {
        let parameter = arena.new_param(value);
        arena.param(parameter)
    });
    ids.extend(parameters);
    let mut seed = 1_234_567_u32;
    let mut previous = 0..ids.len();
    for _ in 0..6 {
        let start = ids.len();
        for i in 0..60 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let a = ids[previous.start + seed as usize % previous.len()];
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let b = ids[previous.start + seed as usize % previous.len()];
            let node = match i % 12 {
                0 | 1 => ExprNode::Add(smallvec![a, b, a]),
                2 => ExprNode::Mul(smallvec![a, b]),
                3 => ExprNode::Unary(UnaryOp::Neg, a),
                4 => ExprNode::Pow(a, ids[(i / 12) % 5]),
                5 => ExprNode::Mul(smallvec![ids[6], a, ids[8]]),
                6 => ExprNode::Unary(UnaryOp::Sin, a),
                7 => ExprNode::Div(a, b),
                8 => ExprNode::Div(a, parameters[i / 12 % 3]),
                9 => ExprNode::Mul(smallvec![a, ids[3], parameters[i / 12 % 3]]),
                10 => ExprNode::Max(smallvec![a, parameters[1]]),
                _ => ExprNode::Add(smallvec![a, ids[6], ids[7], b]),
            };
            ids.push(arena.push(node));
        }
        previous = start..ids.len();
    }
    (arena, ids)
}

#[cfg(test)]
mod tests {
    use crate::{
        ExprArena, ExprClass, ExprNode, UnaryOp, VarId, classify, extract_linear,
        extract_quadratic, split_affine, split_linear,
    };
    use smallvec::smallvec;

    thread_local! {
        /// Operands that folds have read or searched on this thread.
        pub(super) static OPERANDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[test]
    fn splits_do_not_search_shared_constants_for_every_term() {
        const N: u32 = 200;

        let mut arena = ExprArena::new();
        let ps: Vec<_> = (0..N)
            .map(|i| {
                let parameter = arena.new_param(1.0 + f64::from(i));
                arena.param(parameter)
            })
            .collect();
        let total = arena.push(ExprNode::Add(ps.clone().into()));

        let mut shapes = [const { Vec::new() }; 5];
        for (i, &p) in (0..N).zip(&ps) {
            let x = arena.var(VarId(i));
            let mut node = |node| arena.push(node);
            let scaled = node(ExprNode::Mul(smallvec![p, x]));
            let sine = node(ExprNode::Unary(UnaryOp::Sin, x));
            let shifted = node(ExprNode::Add(smallvec![x, total]));
            let terms = [
                ExprNode::Mul(smallvec![x, total]),
                ExprNode::Mul(smallvec![total, x]),
                ExprNode::Div(scaled, total),
                ExprNode::Div(sine, total),
                ExprNode::Mul(smallvec![shifted, p]),
            ];
            for (shape, term) in shapes.iter_mut().zip(terms) {
                shape.push(node(term));
            }
        }

        let x = arena.var(VarId(0));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        for (shape, mut terms) in shapes.into_iter().enumerate() {
            let sum = arena.push(ExprNode::Add(terms.clone().into()));
            terms.push(sine);
            let mixed = arena.push(ExprNode::Add(terms.into()));
            let doubled = arena.push(ExprNode::Add(smallvec![mixed, mixed]));
            let expected =
                extract_linear(&arena, sum).map_or_else(Vec::new, |t| t.coeffs.into_owned());

            for (root, scale) in [(mixed, 1.0), (doubled, 2.0)] {
                let splits: [&dyn Fn() -> _; 2] =
                    [&|| split_linear(&arena, root).0, &|| split_affine(&arena, root).0];
                for split in splits {
                    OPERANDS.set(0);
                    let mut coefficients = split().coeffs.into_owned();
                    let operands = OPERANDS.get();
                    assert!(operands <= 40 * N as usize, "shape {shape}: {operands} operands");

                    coefficients.sort_unstable_by_key(|(variable, _)| variable.0);
                    assert_eq!(coefficients.len(), expected.len(), "shape {shape}");
                    for ((_, actual), (_, expected)) in coefficients.iter().zip(&expected) {
                        let expected = scale * expected;
                        assert!((actual - expected).abs() <= 1e-12 * expected, "shape {shape}");
                    }
                }
            }
        }
    }

    /// Folds take functions, exponents and divisors as they are, so rows that
    /// use one level each of a nested expression don't search the levels below.
    #[test]
    fn folds_do_not_search_below_their_leaves() {
        const LEVELS: usize = 300;

        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let y = arena.var(VarId(1));
        let two = arena.constant(2.0);
        for shape in 0..5 {
            let mut level = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
            let mut rows = vec![];
            for _ in 0..LEVELS {
                level = arena.push(match shape {
                    0 => ExprNode::Unary(UnaryOp::Exp, level),
                    1 => ExprNode::Max(smallvec![level, x]),
                    2 => ExprNode::Atan2(x, level),
                    3 => ExprNode::Pow(two, level),
                    _ => ExprNode::Div(two, level),
                });
                rows.push(arena.push(ExprNode::Mul(smallvec![level, y])));
            }

            OPERANDS.set(0);
            for &row in &rows {
                assert!(extract_linear(&arena, row).is_none());
                assert!(extract_quadratic(&arena, row).is_none());
                assert_eq!(classify(&arena, row), ExprClass::Nonlinear);
            }

            let operands = OPERANDS.get();
            assert!(operands <= 40 * LEVELS, "shape {shape}: {operands} operands");
        }
    }

    #[test]
    fn deep_and_shared_graphs_are_stack_safe() {
        let mut arena = ExprArena::new();
        let mut root = arena.push(ExprNode::Var(VarId(0)));
        for _ in 0..30_000 {
            root = arena.push(ExprNode::Unary(UnaryOp::Neg, root));
        }
        assert_eq!(extract_linear(&arena, root).unwrap().coeffs.as_ref(), &[(VarId(0), 1.0)]);
        assert_eq!(extract_quadratic(&arena, root).unwrap().linear, vec![(VarId(0), 1.0)]);
        assert_eq!(classify(&arena, root), ExprClass::Linear);
        let zero = arena.push(ExprNode::Const(0.0));
        for _ in 0..12_000 {
            root = arena.push(ExprNode::Add(smallvec![zero, root]));
        }
        assert_eq!(extract_linear(&arena, root).unwrap().coeffs.as_ref(), &[(VarId(0), 1.0)]);
        assert_eq!(extract_quadratic(&arena, root).unwrap().linear, vec![(VarId(0), 1.0)]);
        assert_eq!(classify(&arena, root), ExprClass::Linear);
        for _ in 0..30 {
            root = arena.push(ExprNode::Add(smallvec![root, root]));
        }
        let expected = 2f64.powi(30);
        assert_eq!(extract_linear(&arena, root).unwrap().coeffs.as_ref(), &[(VarId(0), expected)]);
        assert_eq!(extract_quadratic(&arena, root).unwrap().linear, vec![(VarId(0), expected)]);
        assert_eq!(classify(&arena, root), ExprClass::Linear);
    }

    #[test]
    fn shared_cache_is_local_to_each_parameter_snapshot() {
        let mut arena = ExprArena::new();
        let parameter = arena.new_param(2.0);
        let p = arena.param(parameter);
        let x = arena.push(ExprNode::Var(VarId(0)));
        let term = arena.push(ExprNode::Mul(smallvec![p, x]));
        let root = arena.push(ExprNode::Add(smallvec![term, term]));
        let snapshot = arena.clone();
        arena.set_param_value(parameter, 3.0).unwrap();
        for (source, expected) in [(&snapshot, 4.0), (&arena, 6.0)] {
            assert_eq!(
                extract_linear(source, root).unwrap().coeffs.as_ref(),
                &[(VarId(0), expected)]
            );
            assert_eq!(extract_quadratic(source, root).unwrap().linear, vec![(VarId(0), expected)]);
        }
    }
}
