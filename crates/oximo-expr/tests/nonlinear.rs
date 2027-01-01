use oximo_expr::{
    Affine, Children, Constant, Dynamic, Expr, ExprArena, ExprArenaCell, ExprClass, ExprNode,
    Nonlinear, Quadratic, RenderLimit, UnaryOp, VarId, classify, evaluate, render_expr, simplify,
};

fn value<D: oximo_expr::Degree>(expr: Expr<'_, D>) -> f64 {
    let values: &[f64] = &[];
    evaluate(&expr.arena().borrow(), expr.id(), &values).unwrap()
}

#[test]
fn every_unary_method_uses_the_public_operation_enum() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let x = Expr::constant(&arena, 1.25);
    let expressions = [
        (x.neg(), UnaryOp::Neg),
        (x.abs(), UnaryOp::Abs),
        (x.sqrt(), UnaryOp::Sqrt),
        (x.cbrt(), UnaryOp::Cbrt),
        (x.exp(), UnaryOp::Exp),
        (x.exp2(), UnaryOp::Exp2),
        (x.expm1(), UnaryOp::Expm1),
        (x.log(), UnaryOp::Log),
        (x.log2(), UnaryOp::Log2),
        (x.log10(), UnaryOp::Log10),
        (x.log1p(), UnaryOp::Log1p),
        (x.sin(), UnaryOp::Sin),
        (x.cos(), UnaryOp::Cos),
        (x.tan(), UnaryOp::Tan),
        ((x.clone() / 2.0).asin(), UnaryOp::Asin),
        ((x.clone() / 2.0).acos(), UnaryOp::Acos),
        (x.atan(), UnaryOp::Atan),
        (x.sinh(), UnaryOp::Sinh),
        (x.cosh(), UnaryOp::Cosh),
        (x.tanh(), UnaryOp::Tanh),
        (x.asinh(), UnaryOp::Asinh),
        ((x.clone() + 1.0).acosh(), UnaryOp::Acosh),
        ((x / 2.0).atanh(), UnaryOp::Atanh),
    ];
    let snapshot = arena.borrow();
    for (expr, expected) in expressions {
        assert!(matches!(snapshot.get(expr.id()), ExprNode::Unary(op, _) if *op == expected));
        assert_eq!(classify(&snapshot, expr.id()), ExprClass::Linear);
    }
}

#[test]
fn operations_on_constants_keep_the_static_degree() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let x = Expr::from_var(&arena, VarId(0));
    let parameter = arena.borrow_mut().new_param(4.0);
    let p = Expr::from_param(&arena, parameter);

    let constants: [Expr<'_, Constant>; 12] = [
        p / p,
        1.0 / p,
        p.sqrt(),
        p.sqrt().exp(),
        p.signpow(1.5),
        p.powi(2),
        p.powi(-3),
        p.atan2(p + 1.0),
        p.min(p + 1.0).max(2.0 * p),
        p % 3.0,
        3 % p,
        p.modulo(p),
    ];
    for constant in &constants {
        let affine: Expr<'_, Affine> = x / constant;
        let quadratic: Expr<'_, Quadratic> = x * x / constant + affine.clone();
        let nonlinear: Expr<'_, Nonlinear> = x.sin() / constant;
        let mut assigned = x + 1.0;
        assigned /= constant;
        for (expr, class) in [
            (constant.clone().into_dynamic(), ExprClass::Linear),
            (affine.into_dynamic(), ExprClass::Linear),
            (assigned.into_dynamic(), ExprClass::Linear),
            (quadratic.into_dynamic(), ExprClass::Quadratic),
            (nonlinear.into_dynamic(), ExprClass::Nonlinear),
        ] {
            assert_eq!(classify(&arena.borrow(), expr.id()), class);
        }
    }

    let _: [Expr<'_, Nonlinear>; 6] = [p / x, 1.0 / x, x.exp(), p.atan2(x), x.min(p), p % x];
    let _: [Expr<'_, Dynamic>; 4] = [x.powi(2), x.pow(p), p.pow(p), p.powf(0.5)];
}

#[test]
fn rust_spelling_aliases_produce_the_same_operations() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let x = Expr::constant(&arena, 0.25);
    for (modeling, rust, expected) in [
        (x.log(), x.ln(), UnaryOp::Log),
        (x.log1p(), x.ln_1p(), UnaryOp::Log1p),
        (x.expm1(), x.exp_m1(), UnaryOp::Expm1),
    ] {
        let snapshot = arena.borrow();
        assert!(matches!(snapshot.get(modeling.id()), ExprNode::Unary(op, _) if *op == expected));
        assert!(matches!(snapshot.get(rust.id()), ExprNode::Unary(op, _) if *op == expected));
    }
}

#[test]
fn unary_values_and_constant_folding_follow_f64() {
    let mut arena = ExprArena::new();
    for op in [
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Sqrt,
        UnaryOp::Cbrt,
        UnaryOp::Exp,
        UnaryOp::Exp2,
        UnaryOp::Expm1,
        UnaryOp::Log,
        UnaryOp::Log2,
        UnaryOp::Log10,
        UnaryOp::Log1p,
        UnaryOp::Sin,
        UnaryOp::Cos,
        UnaryOp::Tan,
        UnaryOp::Asin,
        UnaryOp::Acos,
        UnaryOp::Atan,
        UnaryOp::Sinh,
        UnaryOp::Cosh,
        UnaryOp::Tanh,
        UnaryOp::Asinh,
        UnaryOp::Acosh,
        UnaryOp::Atanh,
    ] {
        let input = arena.constant(0.5);
        let node = arena.push(ExprNode::Unary(op, input));
        let folded = simplify(&mut arena, node);
        let ExprNode::Const(actual) = arena.get(folded) else { panic!("not folded") };
        assert_eq!(actual.to_bits(), op.apply(0.5).to_bits(), "{op}");
    }
}

#[test]
fn invalid_domains_are_deferred_to_ieee_evaluation() {
    let arena = ExprArenaCell::new(ExprArena::new());
    assert!(value(Expr::constant(&arena, -1.0).sqrt()).is_nan());
    assert!(value(Expr::constant(&arena, -1.0).log()).is_nan());
    assert!(value(Expr::constant(&arena, 0.5).acosh()).is_nan());
    assert!(value(Expr::constant(&arena, 2.0).atanh()).is_nan());
    assert_eq!(value(Expr::constant(&arena, -8.0).cbrt()), -2.0);
}

#[test]
fn atan2_uses_y_then_x_and_preserves_quadrants() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let cases = [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)];
    for (y, x) in cases {
        let expr = Expr::constant(&arena, y).atan2(Expr::constant(&arena, x));
        assert_eq!(value(expr).to_bits(), y.atan2(x).to_bits());
    }
}

#[test]
fn pairwise_min_and_max_flatten_both_sides_in_stable_order() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let a = Expr::from_var(&arena, VarId(0));
    let b = Expr::from_var(&arena, VarId(1));
    let c = Expr::from_var(&arena, VarId(2));
    let d = Expr::from_var(&arena, VarId(3));
    let minimum = a.min(b).min(c.min(d));
    let maximum = a.max(b).max(c.max(d));
    let snapshot = arena.borrow();
    assert!(
        matches!(snapshot.get(minimum.id()), ExprNode::Min(children) if children.as_slice() == [a.id(), b.id(), c.id(), d.id()])
    );
    assert!(
        matches!(snapshot.get(maximum.id()), ExprNode::Max(children) if children.as_slice() == [a.id(), b.id(), c.id(), d.id()])
    );
    assert_eq!(
        render_expr(&snapshot, minimum.id(), &|v| format!("x{}", v.0), RenderLimit::default()),
        "min(x0, x1, x2, x3)"
    );
    assert_eq!(
        render_expr(&snapshot, maximum.id(), &|v| format!("x{}", v.0), RenderLimit::default()),
        "max(x0, x1, x2, x3)"
    );
}

#[test]
fn extrema_builder_streams_in_order_flattens_and_handles_empty() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let a = Expr::from_var(&arena, VarId(0));
    let b = Expr::from_var(&arena, VarId(1));
    let c = Expr::from_var(&arena, VarId(2));
    let (empty_min, empty_max, child) = {
        let mut nodes = arena.borrow_mut();
        (
            nodes.push(ExprNode::Min(Children::new())),
            nodes.push(ExprNode::Max(Children::new())),
            nodes.push(ExprNode::Const(7.0)),
        )
    };
    let empty_min = Expr::new(empty_min, &arena);
    let empty_max = Expr::new(empty_max, &arena);
    let child = Expr::new(child, &arena);

    let mut minimum = oximo_expr::ExtremaBuilder::min();
    minimum.push(a.min(b).as_dynamic());
    minimum.push(c.as_dynamic());
    let minimum = minimum.finish().unwrap();

    let mut maximum = oximo_expr::ExtremaBuilder::max();
    maximum.push(a.max(b).as_dynamic());
    maximum.push(c.as_dynamic());
    let maximum = maximum.finish().unwrap();

    let snapshot = arena.borrow();
    assert!(
        matches!(snapshot.get(minimum.id()), ExprNode::Min(children) if children.as_slice() == [a.id(), b.id(), c.id()])
    );
    assert!(
        matches!(snapshot.get(maximum.id()), ExprNode::Max(children) if children.as_slice() == [a.id(), b.id(), c.id()])
    );
    drop(snapshot);

    let mut minimum = oximo_expr::ExtremaBuilder::min();
    minimum.push(empty_min);
    minimum.push(&child);
    let minimum = minimum.finish().unwrap();
    let mut maximum = oximo_expr::ExtremaBuilder::max();
    maximum.push(empty_max);
    maximum.push(&child);
    let maximum = maximum.finish().unwrap();

    assert_eq!(minimum.id(), child.id());
    assert_eq!(maximum.id(), child.id());
    assert_eq!(value(minimum), 7.0);
    assert_eq!(value(maximum), 7.0);
    assert!(oximo_expr::ExtremaBuilder::<oximo_expr::Affine>::min().finish().is_none());
    assert!(oximo_expr::ExtremaBuilder::<oximo_expr::Affine>::max().finish().is_none());
}

#[test]
fn step_entropy_and_cdf_functions_follow_documented_semantics() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let c = |v: f64| Expr::constant(&arena, v);
    for (expr, op, want) in [
        (c(-2.5).floor(), UnaryOp::Floor, -3.0),
        (c(-2.5).ceil(), UnaryOp::Ceil, -2.0),
        (c(-2.7).trunc(), UnaryOp::Trunc, -2.0),
        (c(-2.5).round(), UnaryOp::Round, -3.0),
        (c(2.5).round(), UnaryOp::Round, 3.0),
        (c(0.0).entropy(), UnaryOp::Entropy, 0.0),
        (c(0.0).norm_cdf(), UnaryOp::NormCdf, 0.5),
    ] {
        assert!(matches!(arena.borrow().get(expr.id()), ExprNode::Unary(o, _) if *o == op));
        assert_eq!(value(expr), want, "{op}");
    }

    assert!((value(c(-2.7).fract()) + 0.7).abs() < 1e-12);
    assert!((value(c(0.5).entropy()) - 0.5 * 2f64.ln()).abs() < 1e-15);
    assert!((value(c(1.0).norm_cdf()) - 0.841_344_746_068_542_9).abs() < 1e-15);
    assert!((value(c(-1.959_963_984_540_054).norm_cdf()) - 0.025).abs() < 1e-15);
}

#[test]
fn binary_functions_follow_documented_semantics() {
    use oximo_expr::{BinaryOp, CENTROPY_Z};
    let arena = ExprArenaCell::new(ExprArena::new());
    let c = |v: f64| Expr::constant(&arena, v);
    let rem = c(-5.0) % 3.0;
    assert!(matches!(arena.borrow().get(rem.id()), ExprNode::Binary(BinaryOp::Rem, _, _)));
    assert_eq!(value(rem), -2.0);
    assert_eq!(value(c(5.0).modulo(c(-3.0))), 2.0);
    assert_eq!(value(-5.0 % c(3.0)), -2.0);
    assert_eq!(value(c(-8.0).signpow(1.0 / 3.0)), -2.0);
    assert_eq!(value(c(0.0).centropy(c(3.0))), 0.0);
    assert_eq!(BinaryOp::CEntropy.apply(0.0, 1e308), 0.0);
    let large = BinaryOp::CEntropy.apply(1e300, 1e-20);
    assert!((large / (1e300 * (1e300_f64.ln() - 2e-20_f64.ln())) - 1.0).abs() < 1e-12);

    let expected = 2.0 * ((2.0 + CENTROPY_Z) / (3.0 + CENTROPY_Z)).ln();
    assert_eq!(value(c(2.0).centropy(c(3.0))), expected);
}

#[test]
#[should_panic(expected = "signpow exponent must be finite and positive")]
fn signpow_rejects_nonpositive_exponents() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let _ = Expr::constant(&arena, 2.0).signpow(0.0);
}

#[test]
fn binary_functions_render_fold_and_classify_as_nonlinear() {
    let mut arena = ExprArena::new();
    let x = arena.var(VarId(0));
    let three = arena.constant(3.0);
    let rem = arena.push(ExprNode::Binary(oximo_expr::BinaryOp::Rem, x, three));
    assert_eq!(classify(&arena, rem), ExprClass::Nonlinear);

    let resolve = |v: VarId| format!("x{}", v.index());
    assert_eq!(render_expr(&arena, rem, &resolve, RenderLimit::default()), "mod(x0, 3)");

    let seven = arena.constant(7.0);
    let folded = arena.push(ExprNode::Binary(oximo_expr::BinaryOp::Rem, seven, three));
    let folded = simplify(&mut arena, folded);
    assert!(matches!(arena.get(folded), ExprNode::Const(v) if v.to_bits() == 1.0f64.to_bits()));
}
