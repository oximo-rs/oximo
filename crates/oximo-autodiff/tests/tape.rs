//! Stable tests: tape compilation/evaluation against `oximo_expr::evaluate`,
//! slot classification, and sparsity patterns.
#![expect(clippy::unreadable_literal, clippy::cast_precision_loss)]

use oximo_autodiff::slot::{
    FunctionSlot, SlotKind, linear_gradient_add, linear_value, quadratic_gradient_add,
    quadratic_value,
};

#[test]
fn diagonal_values_agree_across_expression_tape_and_quadratic_slot() {
    use oximo_expr::QuadraticTerms;
    for h in [
        f64::from_bits(1),
        f64::from_bits(3),
        f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1),
        f64::MIN_POSITIVE,
        2.0 * f64::MIN_POSITIVE,
        f64::MAX,
        2.0,
        -2.0,
        -f64::from_bits(1),
    ] {
        let mut arena = ExprArena::new();
        let terms =
            QuadraticTerms::from_coefficients(vec![(VarId(0), VarId(0), h)], Vec::new(), 0.0)
                .unwrap();
        let root = arena.push(ExprNode::Quadratic(std::sync::Arc::new(terms.clone())));
        let tape = Tape::compile(&arena, root);

        for x in [2.0, -2.0, 0.5, 1.0, 1.5, 1e154, -1e154, f64::MAX, 0.25 * f64::MIN_POSITIVE] {
            let expected = quadratic_value(&terms, &[x]);
            let value = evaluate(&arena, root, &&[x][..]).unwrap();
            let mut registers = vec![0.0; tape.n_regs()];
            let taped = tape.value(&[x], &[], &[], &mut registers);
            assert_eq!(value.to_bits(), expected.to_bits());
            assert_eq!(taped.to_bits(), expected.to_bits());

            if x.to_bits() == 2.0_f64.to_bits() {
                assert_eq!(value.to_bits(), ((h * 2.0) * 2.0).to_bits());
            }
        }
    }
}

#[test]
fn large_square_remains_finite_in_expression_tape_and_slot() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let x = Expr::from_var(&arena, VarId(0));
    let square = x.square();
    let snapshot = arena.borrow();
    let value = 1e154_f64;
    let expected = value * value;
    assert!(expected.is_finite());
    assert_eq!(
        evaluate(&snapshot, square.id(), &&[value][..]).unwrap().to_bits(),
        expected.to_bits()
    );

    let tape = Tape::compile(&snapshot, square.id());
    let mut registers = vec![0.0; tape.n_regs()];
    assert_eq!(tape.value(&[value], &[], &[], &mut registers).to_bits(), expected.to_bits());

    let SlotKind::Quadratic(terms) = FunctionSlot::classify(&snapshot, square.id()).kind else {
        panic!("quadratic slot")
    };
    assert_eq!(quadratic_value(&terms, &[value]).to_bits(), expected.to_bits());
}

#[test]
fn ordinary_affine_squares_preserve_nonlinear_values_in_the_tape() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let x = Expr::from_var(&arena, VarId(0));
    let factor = x - 100_000_000.0;
    let squares = [
        factor.square().into_dynamic(),
        factor.powi(2),
        factor.powf(2.0),
        factor.pow(Expr::constant(&arena, 2.0)),
        (&factor * &factor).into_dynamic(),
        (factor.clone() * factor).into_dynamic(),
        ((x - 100_000_000.0) * (x - 100_000_000.0)).into_dynamic(),
    ];

    for square in squares {
        let expression = square.ln();
        let snapshot = arena.borrow();
        let point = [100_000_001.0];
        let direct = evaluate(&snapshot, expression.id(), &&point[..]).unwrap();
        assert_eq!(direct.to_bits(), 0.0_f64.to_bits());

        let tape = Tape::compile(&snapshot, expression.id());
        let mut registers = vec![0.0; tape.n_regs()];
        let taped = tape.value(&point, &[], &[], &mut registers);
        assert_eq!(taped.to_bits(), direct.to_bits());
    }
}

#[test]
fn factored_square_preserves_a_nonlinear_domain_in_expression_and_tape() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let x = Expr::from_var(&arena, VarId(0));
    let shifted = x - 100_000_000.0;
    let square = shifted.square_factored();
    let expression = square.ln();
    let snapshot = arena.borrow();
    assert!(matches!(snapshot.get(square.id()), ExprNode::Mul(_)));

    let lowered = oximo_expr::extract_quadratic(&snapshot, square.id()).unwrap();
    assert_eq!(lowered.hessian_entries().collect::<Vec<_>>(), [(VarId(0), VarId(0), 2.0)]);

    let values = [100_000_001.0];
    assert_eq!(evaluate(&snapshot, expression.id(), &&values[..]).unwrap(), 0.0);

    let tape = Tape::compile(&snapshot, expression.id());
    let mut registers = vec![0.0; tape.n_regs()];
    assert_eq!(tape.value(&values, &[], &[], &mut registers), 0.0);
}
use oximo_autodiff::sparsity::{
    hessian_lagrangian_structure, jacobian_structure, variable_support,
};
use oximo_autodiff::tape::{CompiledBatch, CompiledExpr, Tape, TapeScratch};
use oximo_expr::{Expr, ExprArena, ExprArenaCell, ExprId, ExprNode, UnaryOp, VarId, evaluate};

fn assert_close(got: f64, want: f64, tol: f64, what: &str) {
    let denom = want.abs().max(1.0);
    assert!(((got - want) / denom).abs() < tol, "{what}: got {got}, want {want}");
}

#[test]
fn deferred_and_builder_affine_expressions_compile_and_rebind() {
    let cell = oximo_expr::ExprArenaCell::new(ExprArena::new());
    let variables: Vec<_> = (0..128).map(|i| oximo_expr::Expr::from_var(&cell, VarId(i))).collect();
    let param = cell.borrow_mut().new_param(2.0);
    let parameter = oximo_expr::Expr::from_param(&cell, param);
    let deferred = variables
        .iter()
        .copied()
        .map(oximo_expr::Expr::<oximo_expr::Affine>::from)
        .reduce(|a, b| a + b)
        .unwrap()
        + parameter * (variables[0]);
    let mut builder = oximo_expr::AffineBuilder::new(&cell);
    for variable in &variables {
        builder.add_term(1.0, variable);
    }
    builder.add_term(1.0, parameter * variables[0]);
    let compact = builder.build();
    for expression in [deferred, compact] {
        let snapshot = cell.borrow();
        let tape = Tape::compile(&snapshot, expression.id());
        let mut registers = vec![0.0; tape.n_regs()];
        let values = vec![1.0; 128];
        for value in [2.0, 5.0] {
            parameter.set_param_value(value).unwrap();
            let result = tape.value(&values, &[value], &[], &mut registers);
            assert_close(result, 128.0 + value, 1e-14, "affine parameter rebind");
            let slot = FunctionSlot::classify(&cell.borrow(), expression.id());
            let SlotKind::Linear(terms) = slot.kind else {
                panic!("affine slot");
            };
            let mut gradient = vec![0.0; 128];
            linear_gradient_add(&terms, 1.0, &mut gradient);
            assert_close(gradient[0], 1.0 + value, 1e-14, "affine gradient rebind");
            assert!(gradient[1..].iter().all(|&g| (g - 1.0).abs() < f64::EPSILON));
        }
    }
}

/// Tape and recursive evaluator must agree to within a couple of ULPs (the
/// tape may associate sums differently, e.g. a Linear node's constant is
/// added last instead of first).
fn check_matches_evaluate(arena: &ExprArena, root: ExprId, points: &[Vec<f64>]) {
    let tape = Tape::compile(arena, root);
    let params: Vec<f64> = (0..arena.num_params())
        .map(|i| arena.param_value(oximo_expr::ParamId(u32::try_from(i).unwrap())))
        .collect();
    let mut regs = vec![0.0; tape.n_regs()];
    for x in points {
        let want = evaluate(arena, root, &x.as_slice()).unwrap();
        let got = tape.value(x, &params, &[], &mut regs);
        if got.is_nan() && want.is_nan() {
            continue;
        }
        assert_close(got, want, 1e-14, &format!("tape vs evaluate at {x:?}"));
    }
}

fn points(n_vars: usize, n_points: usize) -> Vec<Vec<f64>> {
    // Small deterministic LCG; values in roughly [-2, 2], kept away from 0.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
        let v = 4.0 * unit - 2.0;
        if v.abs() < 0.1 { v + 0.5 } else { v }
    };
    (0..n_points).map(|_| (0..n_vars).map(|_| next()).collect()).collect()
}

#[test]
fn every_node_kind_matches_evaluate() {
    let mut arena = ExprArena::new();
    let x0 = arena.var(VarId(0));
    let x1 = arena.var(VarId(1));
    let p = arena.new_param(0.7);
    let p0 = arena.param(p);
    let c2 = arena.constant(2.0);
    let c3 = arena.constant(3.0);

    let add = arena.push(ExprNode::Add([x0, x1, c2].into_iter().collect()));
    let mul = arena.push(ExprNode::Mul([x0, x1, p0].into_iter().collect()));
    let neg = arena.push(ExprNode::Unary(UnaryOp::Neg, mul));
    let powc = arena.push(ExprNode::Pow(x0, c3));
    let pow = arena.push(ExprNode::Pow(add, x1)); // expression exponent
    let div = arena.push(ExprNode::Div(powc, x1));
    let sin = arena.push(ExprNode::Unary(UnaryOp::Sin, x0));
    let cos = arena.push(ExprNode::Unary(UnaryOp::Cos, x1));
    let exp = arena.push(ExprNode::Unary(UnaryOp::Exp, sin));
    let log = arena.push(ExprNode::Unary(UnaryOp::Log, exp));
    let abs = arena.push(ExprNode::Unary(UnaryOp::Abs, neg));
    let lin = arena.linear(vec![(VarId(0), 2.0), (VarId(1), -0.5)], 4.0);
    let root =
        arena.push(ExprNode::Add([add, neg, pow, div, cos, log, abs, lin].into_iter().collect()));

    // `pow` with an expression exponent needs a positive base: shift points.
    let pts: Vec<Vec<f64>> = points(2, 20)
        .into_iter()
        .map(|p| p.into_iter().map(f64::abs).map(|v| v + 0.2).collect())
        .collect();
    check_matches_evaluate(&arena, root, &pts);
}

#[test]
fn shared_subexpressions_lower_once() {
    let mut arena = ExprArena::new();
    let x0 = arena.var(VarId(0));
    let sin = arena.push(ExprNode::Unary(UnaryOp::Sin, x0));
    // sin(x0) used three times: as a DAG the tape must reuse the register.
    let mul = arena.push(ExprNode::Mul([sin, sin].into_iter().collect()));
    let root = arena.push(ExprNode::Add([mul, sin].into_iter().collect()));

    let tape = Tape::compile(&arena, root);
    // x0, sin, mul, add, sharing means 4 instructions
    assert_eq!(tape.n_regs(), 4);
    check_matches_evaluate(&arena, root, &points(1, 10));
}

#[test]
fn weighted_tape_matches_manual_sum() {
    let mut arena = ExprArena::new();
    let x0 = arena.var(VarId(0));
    let x1 = arena.var(VarId(1));
    let sin = arena.push(ExprNode::Unary(UnaryOp::Sin, x0));
    let f0 = arena.push(ExprNode::Mul([sin, x1].into_iter().collect()));
    let f1 = arena.push(ExprNode::Unary(UnaryOp::Exp, x1));
    let f2 = arena.push(ExprNode::Mul([sin, sin].into_iter().collect())); // shares sin

    let tape = Tape::compile_weighted(&arena, &[f0, f1, f2]);
    assert_eq!(tape.n_mults(), 3);
    let mut regs = vec![0.0; tape.n_regs()];
    let mults = [1.5, -2.0, 0.25];
    for x in points(2, 10) {
        let want: f64 = [f0, f1, f2]
            .iter()
            .zip(mults)
            .map(|(&f, m)| m * evaluate(&arena, f, &x.as_slice()).unwrap())
            .sum();
        let got = tape.value(&x, &[], &mults, &mut regs);
        assert_close(got, want, 1e-14, "weighted tape");
    }
}

#[test]
fn empty_weighted_tape_is_zero() {
    let arena = ExprArena::new();
    let tape = Tape::compile_weighted(&arena, &[]);
    let mut regs = vec![0.0; tape.n_regs()];
    assert_eq!(tape.value(&[], &[], &[], &mut regs), 0.0);
}

#[test]
fn classification_fast_paths() {
    let mut arena = ExprArena::new();
    let x0 = arena.var(VarId(0));
    let x1 = arena.var(VarId(1));

    let lin = arena.linear(vec![(VarId(0), 2.0), (VarId(1), 3.0)], 1.0);
    let slot = FunctionSlot::classify(&arena, lin);
    assert!(matches!(slot.kind, SlotKind::Linear(_)), "linear slot");
    assert_eq!(slot.support, vec![0, 1]);

    let sq = arena.push(ExprNode::Mul([x0, x0].into_iter().collect()));
    let cross = arena.push(ExprNode::Mul([x0, x1].into_iter().collect()));
    let quad = arena.push(ExprNode::Add([sq, cross, lin].into_iter().collect()));
    let slot = FunctionSlot::classify(&arena, quad);
    assert!(matches!(slot.kind, SlotKind::Quadratic(_)), "quadratic slot");
    assert_eq!(slot.support, vec![0, 1]);

    let sin = arena.push(ExprNode::Unary(UnaryOp::Sin, x0));
    let slot = FunctionSlot::classify(&arena, sin);
    assert!(slot.is_nonlinear(), "nonlinear slot");
    assert_eq!(slot.support, vec![0]);
}

#[test]
fn linear_and_quadratic_closed_forms() {
    let mut arena = ExprArena::new();
    let x0 = arena.var(VarId(0));
    let x1 = arena.var(VarId(1));
    let sq = arena.push(ExprNode::Mul([x0, x0].into_iter().collect()));
    let cross = arena.push(ExprNode::Mul([x0, x1].into_iter().collect()));
    let c3 = arena.constant(3.0);
    let scaled = arena.push(ExprNode::Mul([c3, sq].into_iter().collect()));
    let lin = arena.linear(vec![(VarId(0), 2.0), (VarId(1), -1.0)], 5.0);
    let quad = arena.push(ExprNode::Add([scaled, cross, lin].into_iter().collect()));

    let SlotKind::Quadratic(q) = FunctionSlot::classify(&arena, quad).kind else {
        panic!("expected quadratic");
    };
    let SlotKind::Linear(l) = FunctionSlot::classify(&arena, lin).kind else {
        panic!("expected linear");
    };

    for x in points(2, 10) {
        let want_q = evaluate(&arena, quad, &x.as_slice()).unwrap();
        assert_close(quadratic_value(&q, &x), want_q, 1e-13, "quadratic value");
        let want_l = evaluate(&arena, lin, &x.as_slice()).unwrap();
        assert_close(linear_value(&l, &x), want_l, 1e-13, "linear value");

        // Gradient of 3 x0^2 + x0 x1 + 2 x0 - x1 + 5 is (6 x0 + x1 + 2, x0 - 1).
        let mut g = vec![0.0; 2];
        quadratic_gradient_add(&q, &x, 1.0, &mut g);
        assert_close(g[0], 6.0 * x[0] + x[1] + 2.0, 1e-13, "quad grad x0");
        assert_close(g[1], x[0] - 1.0, 1e-13, "quad grad x1");

        let mut g = vec![0.0; 2];
        linear_gradient_add(&l, 2.0, &mut g);
        assert_close(g[0], 4.0, 1e-15, "lin grad x0 (scaled)");
        assert_close(g[1], -2.0, 1e-15, "lin grad x1 (scaled)");
    }
}

#[test]
fn sparsity_patterns() {
    let mut arena = ExprArena::new();
    let x0 = arena.var(VarId(0));
    let x2 = arena.var(VarId(2));
    let sin = arena.push(ExprNode::Unary(UnaryOp::Sin, x2));
    let mul = arena.push(ExprNode::Mul([x0, sin].into_iter().collect()));
    let lin = arena.linear(vec![(VarId(1), 1.0), (VarId(3), 2.0)], 0.0);
    let root = arena.push(ExprNode::Add([mul, lin].into_iter().collect()));
    assert_eq!(variable_support(&arena, root), vec![0, 1, 2, 3]);

    let sq1 = arena.push(ExprNode::Mul([x2, x2].into_iter().collect()));
    let slots = vec![
        FunctionSlot::classify(&arena, lin), // linear in x1, x3
        FunctionSlot::classify(&arena, sq1), // quadratic in x2
        FunctionSlot::classify(&arena, mul), // nonlinear in x0, x2
    ];

    assert_eq!(jacobian_structure(&slots), vec![(0, 1), (0, 3), (1, 2), (2, 0), (2, 2)]);
    // Hessian: the quadratic contributes (2,2), and the nonlinear x0*sin(x2)
    // has the exact pattern {(2,0), (2,2)} with no (0,0) since d²/dx0² ≡ 0.
    // Linear contributes nothing.
    assert_eq!(hessian_lagrangian_structure(&slots), vec![(2, 0), (2, 2)]);
}

#[test]
fn lagrangian_structure_handles_wide_sparse_variable_ids() {
    let mut arena = ExprArena::new();
    let high = arena.var(VarId(1_024));
    let nonlinear = arena.push(ExprNode::Unary(UnaryOp::Sin, high));
    let slots = [FunctionSlot::classify(&arena, nonlinear)];

    assert_eq!(hessian_lagrangian_structure(&slots), vec![(1_024, 1_024)]);
}

#[test]
fn tape_matches_direct_evaluation_for_full_nonlinear_vocabulary() {
    let cell = oximo_expr::ExprArenaCell::new(ExprArena::new());
    let x = oximo_expr::Expr::from_var(&cell, VarId(0));
    let y = oximo_expr::Expr::from_var(&cell, VarId(1));
    let roots = [
        x.abs(),
        (x + 2.0).sqrt(),
        y.cbrt(),
        x.exp(),
        x.exp2(),
        x.expm1(),
        (x + 2.0).log(),
        (x + 2.0).log2(),
        (x + 2.0).log10(),
        x.log1p(),
        x.sin(),
        x.cos(),
        x.tan(),
        (x / 2.0).asin(),
        (x / 2.0).acos(),
        x.atan(),
        y.sinh(),
        y.cosh(),
        y.tanh(),
        y.asinh(),
        (x + 1.0).acosh(),
        (y / 2.0).atanh(),
        y.atan2(x),
        x.min(y),
        x.max(y),
    ];
    let arena = cell.borrow();
    let points = [vec![0.75, -0.5], vec![1.25, 0.25]];
    for root in roots {
        check_matches_evaluate(&arena, root.id(), &points);
    }
}

#[test]
fn deep_lowering_is_stack_safe_and_matches_evaluate() {
    let mut arena = ExprArena::new();
    let mut root = arena.push(ExprNode::Var(VarId(0)));
    for _ in 0..20_000 {
        root = arena.push(ExprNode::Unary(UnaryOp::Neg, root));
    }
    let tape = Tape::compile(&arena, root);
    let mut regs = vec![0.0; tape.n_regs()];
    let x = vec![0.7];
    assert_eq!(tape.value(&x, &[], &[], &mut regs), evaluate(&arena, root, &x.as_slice()).unwrap());

    let mut compiled = CompiledExpr::compile(&arena, root);
    assert_eq!(compiled.eval(&x, &[]), 0.7);
}

#[test]
fn heavily_shared_dag_lowers_once_per_level() {
    let mut arena = ExprArena::new();
    let mut root = arena.push(ExprNode::Var(VarId(0)));
    for _ in 0..20 {
        root = arena.push(ExprNode::Add([root, root].into_iter().collect()));
    }
    let tape = Tape::compile(&arena, root);
    assert!(tape.n_regs() <= 22, "dedup expected, got {} regs", tape.n_regs());
    let x = vec![0.5];
    let mut regs = vec![0.0; tape.n_regs()];
    assert_eq!(tape.value(&x, &[], &[], &mut regs), 2f64.powi(20) * 0.5);
}

#[test]
fn compiled_expr_matches_evaluation_across_points() {
    let mut arena = ExprArena::new();
    let x0 = arena.var(VarId(0));
    let sin = arena.push(ExprNode::Unary(UnaryOp::Sin, x0));
    let root = arena.push(ExprNode::Mul([sin, x0].into_iter().collect()));
    let mut compiled = CompiledExpr::compile(&arena, root);
    for x in [vec![0.5], vec![1.5], vec![-0.25]] {
        let want = evaluate(&arena, root, &x.as_slice()).unwrap();
        assert!((compiled.eval(&x, &[]) - want).abs() < 1e-14);
    }
}

#[test]
fn tape_scratch_grows_and_reuses() {
    let mut arena = ExprArena::new();
    let x0 = arena.var(VarId(0));
    let small = Tape::compile(&arena, x0);
    let sin = arena.push(ExprNode::Unary(UnaryOp::Sin, x0));
    let big = Tape::compile(&arena, sin);
    assert!(big.n_regs() >= small.n_regs());
    let mut scratch = TapeScratch::new();
    assert!(scratch.is_empty());
    let x = [0.7];
    assert_eq!(small.value_with_scratch(&x, &[], &[], &mut scratch), 0.7);
    let len = scratch.len();
    assert_eq!(big.value_with_scratch(&x, &[], &[], &mut scratch), 0.7f64.sin());
    assert!(scratch.len() >= len);
}

#[test]
fn compiled_batch_shares_subexpressions_in_one_pass() {
    let mut arena = ExprArena::new();
    let x0 = arena.var(VarId(0));
    let sin = arena.push(ExprNode::Unary(UnaryOp::Sin, x0));
    let f0 = arena.push(ExprNode::Mul([sin, x0].into_iter().collect()));
    let f1 = arena.push(ExprNode::Unary(UnaryOp::Exp, sin));
    let f2 = arena.push(ExprNode::Mul([sin, sin].into_iter().collect()));
    let exprs = [f0, f1, f2];

    let mut batch = CompiledBatch::compile(&arena, &exprs);
    assert_eq!(batch.len(), 3);
    assert!(!batch.is_empty());
    let separate: usize = exprs.iter().map(|&e| Tape::compile(&arena, e).n_regs()).sum();
    assert!(batch.n_regs() <= separate, "batch shares subexpressions");

    let x = vec![0.6];
    let mut out = vec![0.0; 3];
    batch.eval(&x, &[], &mut out);
    for (slot, &expr) in out.iter().zip(&exprs) {
        assert!((*slot - evaluate(&arena, expr, &x.as_slice()).unwrap()).abs() < 1e-14);
    }

    let points = vec![vec![0.6], vec![-0.3]];
    let mut flat = Vec::new();
    batch.eval_points(&points, &[], &mut flat);
    assert_eq!(flat.len(), 6);

    let empty = CompiledBatch::compile(&arena, &[]);
    assert!(empty.is_empty());
}

#[test]
fn batch_keeps_aliased_and_repeated_root_registers() {
    let mut arena = ExprArena::new();
    let v = arena.var(VarId(0));
    let sin = arena.push(ExprNode::Unary(UnaryOp::Sin, v));
    let alias = arena.push(ExprNode::Add([sin].into_iter().collect()));
    let other = arena.push(ExprNode::Unary(UnaryOp::Cos, v));
    let roots = [sin, alias, other, sin, v];
    let mut batch = CompiledBatch::compile(&arena, &roots);
    let mut out = [0.0; 5];
    batch.eval(&[0.7], &[], &mut out);
    assert_eq!(out, [0.7_f64.sin(), 0.7_f64.sin(), 0.7_f64.cos(), 0.7_f64.sin(), 0.7]);
}

#[test]
fn baron_function_opcodes_match_expression_evaluation() {
    use oximo_expr::BinaryOp;
    let mut arena = ExprArena::new();
    let x = arena.var(VarId(0));
    let y = arena.var(VarId(1));
    let mut roots = Vec::new();
    for op in [
        UnaryOp::Floor,
        UnaryOp::Ceil,
        UnaryOp::Trunc,
        UnaryOp::Round,
        UnaryOp::Fract,
        UnaryOp::Entropy,
        UnaryOp::NormCdf,
    ] {
        roots.push(arena.push(ExprNode::Unary(op, x)));
    }
    for op in [BinaryOp::Rem, BinaryOp::SignPow, BinaryOp::CEntropy] {
        roots.push(arena.push(ExprNode::Binary(op, x, y)));
    }
    for point in [[2.5, 1.5], [-2.5, 0.75], [0.0, 3.0], [1.3, 0.7]] {
        for &root in &roots {
            let tape = Tape::compile(&arena, root);
            let mut registers = vec![0.0; tape.n_regs()];
            let taped = tape.value(&point, &[], &[], &mut registers);
            let value = evaluate(&arena, root, &&point[..]).unwrap();
            assert!(
                taped.to_bits() == value.to_bits() || (taped.is_nan() && value.is_nan()),
                "{:?} at {point:?}: tape {taped}, eval {value}",
                arena.get(root)
            );
        }
    }
}
