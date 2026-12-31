use std::panic::{AssertUnwindSafe, catch_unwind};

use oximo_expr::{
    Affine, AffineBuilder, Expr, ExprArena, ExprArenaCell, ExprClass, ExprNode, RenderLimit, VarId,
    classify, evaluate, extract_linear, extract_quadratic, render_expr, split_linear,
};

fn variables(arena: &ExprArenaCell, n: u32) -> Vec<Expr<'_, Affine>> {
    (0..n).map(|i| Expr::from_var(arena, VarId(i)).into()).collect()
}

#[test]
fn finish_matches_build_for_empty_constant_and_nonfinite_numeric_inputs() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 2);

    let cases: &[(f64, &[f64])] = &[
        (0.0, &[]),
        (-0.0, &[]),
        (7.0, &[]),
        (f64::INFINITY, &[]),
        (0.0, &[0.0, -0.0, 2.0, -2.0]),
        (3.0, &[1e16, 1.0, -1e16]),
        (0.0, &[f64::MAX, f64::MAX, -f64::MAX]),
        (0.0, &[f64::INFINITY, f64::NEG_INFINITY]),
        (0.0, &[f64::NAN]),
    ];

    for compensated in [false, true] {
        for &(constant, weights) in cases {
            let make = || {
                if compensated {
                    AffineBuilder::with_capacities_compensated(&arena, weights.len(), 2)
                } else {
                    AffineBuilder::with_capacities(&arena, weights.len(), 2)
                }
            };
            let mut reusable = make();
            let mut consuming = make();
            reusable.add_constant(constant);
            consuming.add_constant(constant);
            for (i, &weight) in weights.iter().enumerate() {
                reusable.add_term(weight, &vars[i % 2]);
                consuming.add_term(weight, &vars[i % 2]);
            }

            let built = reusable.build();
            let finished = consuming.finish();
            let snapshot = arena.borrow();
            let before = extract_linear(&snapshot, built.id()).unwrap();
            let after = extract_linear(&snapshot, finished.id()).unwrap();
            assert_eq!(before.constant.to_bits(), after.constant.to_bits());

            let bits = |terms: &oximo_expr::LinearTerms<'_>| {
                terms.coeffs.iter().map(|&(var, value)| (var, value.to_bits())).collect::<Vec<_>>()
            };
            assert_eq!(bits(&before), bits(&after));
            assert_eq!(
                evaluate(&snapshot, built.id(), &&[2.0, -3.0][..]).unwrap().to_bits(),
                evaluate(&snapshot, finished.id(), &&[2.0, -3.0][..]).unwrap().to_bits()
            );
        }
    }
}

#[test]
fn finish_preserves_symbolic_segments_compensation_and_shared_inputs() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 2);
    let parameter = arena.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&arena, parameter);
    let symbolic = p * &vars[0];
    for compensated in [false, true] {
        let make = || {
            if compensated {
                AffineBuilder::new_compensated(&arena)
            } else {
                AffineBuilder::new(&arena)
            }
        };
        let mut reusable = make();
        let mut consuming = make();
        for builder in [&mut reusable, &mut consuming] {
            builder.add_constant(10.0);
            for weight in [1e16, 1.0, -1e16] {
                builder.add_term(weight, &vars[1]);
            }
            builder.add_term(4.0, &symbolic);
            builder.add_term(2.0, &vars[1]);
            builder.add_term(-2.0, p);
            builder.add_term(5.0, &vars[0]);
        }
        let built = reusable.build();
        let finished = consuming.finish();
        for value in [2.0, -3.0, 0.0] {
            p.set_param_value(value).unwrap();
            let snapshot = arena.borrow();
            let before = extract_linear(&snapshot, built.id()).unwrap();
            let after = extract_linear(&snapshot, finished.id()).unwrap();
            assert_eq!(before.coeffs, after.coeffs);
            assert_eq!(before.constant.to_bits(), after.constant.to_bits());
            let expected = if compensated { 29.0 } else { 26.0 } + 6.0 * value;
            for expression in [&built, &finished] {
                assert_eq!(
                    evaluate(&snapshot, expression.id(), &&[2.0, 3.0][..]).unwrap(),
                    expected
                );
            }
            assert_eq!(evaluate(&snapshot, symbolic.id(), &&[2.0, 3.0][..]).unwrap(), 2.0 * value);
        }
    }
}

#[test]
fn builder_merges_numeric_terms_and_reuses_without_mutating_outputs() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 3);
    let before = arena.borrow().len();
    let mut builder = AffineBuilder::with_capacity(&arena, 4);
    builder.add_term(2.0, &vars[2]).add_term(4.0, &vars[0]);
    builder.add_term(-2.0, &vars[2]).add_term(3.0, &vars[1]).add_constant(7.0);
    assert_eq!(arena.borrow().len(), before, "adding terms writes no nodes");
    let first = builder.build();
    let snapshot = arena.borrow();
    assert_eq!(snapshot.len(), before + 1);
    let terms = extract_linear(&snapshot, first.id()).unwrap();
    assert_eq!(terms.coeffs.as_ref(), &[(VarId(0), 4.0), (VarId(1), 3.0)]);
    assert!((terms.constant - 7.0).abs() < f64::EPSILON);
    assert!(matches!(snapshot.get(first.id()), ExprNode::Linear { .. }));
    builder.add_term(6.0, &vars[2]);
    let second = builder.build();
    let latest = arena.borrow();
    assert_eq!(extract_linear(&latest, second.id()).unwrap().coeffs.as_ref(), &[(VarId(2), 6.0)]);
    assert_eq!(extract_linear(&latest, first.id()).unwrap().coeffs, terms.coeffs);
    assert_eq!(snapshot.len(), before + 1, "snapshots stay immutable");
    let zero = builder.build();
    assert!(evaluate(&arena.borrow(), zero.id(), &&[][..]).unwrap().abs() < f64::EPSILON);
    builder.add_term(1.0, &vars[0]).add_constant(9.0);
    builder.clear();
    let zero = builder.build();
    assert!(extract_linear(&arena.borrow(), zero.id()).unwrap().coeffs.is_empty());
}

#[test]
fn builder_keeps_symbolic_coefficients_constants_and_first_seen_order() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 3);
    let param = arena.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&arena, param);
    let px = p * (vars[2]).clone();
    let before = arena.borrow().len();
    let mut builder = AffineBuilder::new(&arena);
    builder.add_term(2.0, &vars[1]).add_term(3.0, px);
    builder.add_term(1.0, &vars[0]).add_term(4.0, p).add_constant(5.0);
    assert_eq!(arena.borrow().len(), before);
    p.set_param_value(7.0).unwrap(); // rebinding before emission also stays symbolic
    let expr = builder.build();
    for value in [7.0, -3.0] {
        p.set_param_value(value).unwrap();
        let snapshot = arena.borrow();
        let terms = extract_linear(&snapshot, expr.id()).unwrap();
        assert_eq!(
            terms.coeffs.as_ref(),
            &[(VarId(1), 2.0), (VarId(2), 3.0 * value), (VarId(0), 1.0)]
        );
        assert!((terms.constant - (5.0 + 4.0 * value)).abs() < f64::EPSILON);
        let quadratic = extract_quadratic(&snapshot, expr.id()).unwrap();
        assert_eq!(quadratic.hessian_entries().collect::<Vec<_>>(), Vec::new());
        assert_eq!(classify(&snapshot, expr.id()), ExprClass::Linear);
        let actual = evaluate(&snapshot, expr.id(), &&[1.0, 2.0, 3.0][..]).unwrap();
        assert!((actual - (10.0 + 13.0 * value)).abs() < f64::EPSILON);
    }
}

#[test]
fn symbolic_probe_does_not_retain_parameters_under_zero_powers() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let x = Expr::from_var(&arena, VarId(0));
    let parameter = arena.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&arena, parameter);
    let root = {
        let mut writer = arena.borrow_mut();
        let zero = writer.constant(0.0);
        let power = writer.push(ExprNode::Pow(p.id(), zero));
        writer.push(ExprNode::Add(vec![power, x.id()].into()))
    };
    let input = Expr::new(root, &arena).into_affine().unwrap();
    for compensated in [false, true] {
        let mut builder = if compensated {
            AffineBuilder::new_compensated(&arena)
        } else {
            AffineBuilder::new(&arena)
        };

        builder.add_term(2.0, &input);
        let result = builder.build();
        assert!(matches!(arena.borrow().get(result.id()), ExprNode::Linear { .. }));

        for value in [2.0, -7.0] {
            p.set_param_value(value).unwrap();
            let snapshot = arena.borrow();
            let terms = extract_linear(&snapshot, result.id()).unwrap();
            assert_eq!(terms.coeffs.as_ref(), [(VarId(0), 2.0)]);
            assert_eq!(terms.constant.to_bits(), 2.0_f64.to_bits());
            assert_eq!(
                evaluate(&snapshot, result.id(), &&[3.0][..]).unwrap().to_bits(),
                8.0_f64.to_bits()
            );
        }
    }
}

#[test]
fn foreign_term_panics_before_changing_builder_or_arenas() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let foreign = ExprArenaCell::new(ExprArena::new());
    let x = (variables(&arena, 1)[0]).clone();
    let y = (variables(&foreign, 1)[0]).clone();
    let mut builder = AffineBuilder::new(&arena);
    builder.add_term(2.0, x);
    let before = arena.borrow().len();
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            builder.add_term(1.0, y);
        }))
        .is_err()
    );
    assert_eq!(arena.borrow().len(), before);
    assert_eq!(foreign.borrow().len(), 1);
    let expr = builder.build();
    assert_eq!(
        extract_linear(&arena.borrow(), expr.id()).unwrap().coeffs.as_ref(),
        &[(VarId(0), 2.0)]
    );
}

#[test]
fn operator_thresholds_and_saved_prefixes() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 65);
    let prefix = vars[..32].iter().cloned().reduce(|a, b| a + b).unwrap();
    assert!(matches!(arena.borrow().get(prefix.id()), ExprNode::Linear { .. }));
    let large = prefix.clone() + (vars[32]).clone();
    assert!(matches!(arena.borrow().get(large.id()), ExprNode::Add(_)));
    for expr in
        [large.clone() * 2.0, -large.clone(), large.clone() / 2.0, large - (vars[0]).clone()]
    {
        assert!(!matches!(arena.borrow().get(expr.id()), ExprNode::Linear { .. }));
        assert!(extract_linear(&arena.borrow(), expr.id()).is_some());
    }
    assert_eq!(extract_linear(&arena.borrow(), prefix.id()).unwrap().coeffs.len(), 32);
    // More than 64 visited nodes, even though there is only one distinct variable.
    let mut id = vars[0].id();
    {
        let mut writer = arena.borrow_mut();
        for _ in 0..65 {
            id = writer.push(ExprNode::Unary(oximo_expr::UnaryOp::Neg, id));
        }
    }
    let deep = Expr::new(id, &arena).as_affine().unwrap() + (vars[1]).clone();
    assert!(matches!(arena.borrow().get(deep.id()), ExprNode::Add(_)));
    assert_eq!(
        extract_linear(&arena.borrow(), deep.id()).unwrap().coeffs.as_ref(),
        &[(VarId(0), -1.0), (VarId(1), 1.0)]
    );
}

#[test]
fn small_nested_sums_preserve_coefficient_rounding() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let x = (variables(&arena, 1)[0]).clone();
    // Flattening this small nested sum would change its coefficient from 0 to 1.
    let inner: Expr<'_, Affine> = [-1e16 * x.clone(), x.clone()].into_iter().sum();
    let nested: Expr<'_, Affine> = [1e16 * x.clone(), inner.clone()].into_iter().sum();
    let snapshot = arena.borrow();
    let terms = extract_linear(&snapshot, nested.id()).unwrap();
    assert_eq!(terms.coeffs[0].1.to_bits(), 0.0_f64.to_bits());
    assert_eq!(extract_quadratic(&snapshot, nested.id()).unwrap().linear(), Vec::new());
    drop(snapshot);
    let eager = 1e16 * x + inner;
    assert!(matches!(arena.borrow().get(eager.id()), ExprNode::Const(_)));
}

#[test]
fn deep_left_and_right_sums_store_linear_space_and_extract_in_order() {
    for right in [false, true] {
        let arena = ExprArenaCell::new(ExprArena::new());
        let vars = variables(&arena, 20_000);
        let expr = if right {
            vars.iter().rev().cloned().reduce(|a, b| b + a).unwrap()
        } else {
            vars.iter().cloned().reduce(|a, b| a + b).unwrap()
        };
        let snapshot = arena.borrow();
        let expected_nodes = if right {
            let reused_nodes = 30;
            vars.len() * 2 - 1 - reused_nodes
        } else {
            vars.len() + 2
        };
        assert_eq!(snapshot.len(), expected_nodes);
        let stored: usize = (0..snapshot.len())
            .map(|i| match snapshot.get(oximo_expr::ExprId(u32::try_from(i).unwrap())) {
                ExprNode::Linear { coeffs, .. } => coeffs.len(),
                _ => 0,
            })
            .sum();
        let expected_storage = 32;
        assert_eq!(stored, expected_storage, "large prefixes are not copied");
        let terms = extract_linear(&snapshot, expr.id()).unwrap();
        let expected: Vec<_> = (0..20_000).map(|i| (VarId(i), 1.0)).collect();
        assert_eq!(terms.coeffs.as_ref(), expected);
        assert_eq!(extract_quadratic(&snapshot, expr.id()).unwrap().linear(), expected);
        assert_eq!(split_linear(&snapshot, expr.id()).1, Vec::new());
        assert!(
            (evaluate(&snapshot, expr.id(), &&vec![1.0; vars.len()][..]).unwrap() - 20_000.0).abs()
                < f64::EPSILON
        );
    }
}

#[test]
fn shared_symbolic_dag_is_memoized_and_rebindable() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let x = (variables(&arena, 1)[0]).clone();
    let param = arena.borrow_mut().new_param(3.0);
    let p = Expr::from_param(&arena, param);
    let mut expr = p * x;
    for _ in 0..40 {
        expr = expr.clone() + expr;
    }
    for value in [3.0, 5.0] {
        p.set_param_value(value).unwrap();
        let snapshot = arena.borrow();
        let expected = value * 2.0_f64.powi(40);
        assert_eq!(
            extract_linear(&snapshot, expr.id()).unwrap().coeffs.as_ref(),
            &[(VarId(0), expected)]
        );
        assert_eq!(
            extract_quadratic(&snapshot, expr.id()).unwrap().linear(),
            vec![(VarId(0), expected)]
        );
    }
}

#[test]
fn builder_and_deferred_sums_handle_cancellation_and_nonfinite_values() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 80);
    let total: Expr<'_, Affine> = vars.iter().cloned().sum();
    let cancelled = total.clone() - total.clone();
    let mut builder = AffineBuilder::new(&arena);
    builder.add_term(1.0, &total).add_term(-1.0, &total);
    let compact = builder.build();
    assert!(matches!(arena.borrow().get(compact.id()), ExprNode::Const(_)));
    assert!(
        extract_linear(&arena.borrow(), cancelled.id())
            .unwrap()
            .coeffs
            .iter()
            .all(|(_, c)| c.abs() < f64::EPSILON)
    );
    let param = arena.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&arena, param);
    builder.add_term(0.0, p);
    let symbolic = builder.build();
    assert!(p.set_param_value(f64::INFINITY).is_err());
    p.set_param_value(2.0).unwrap();
    assert!(evaluate(&arena.borrow(), symbolic.id(), &&[][..]).unwrap().abs() < f64::EPSILON);
    builder.add_constant(f64::INFINITY).add_constant(f64::NEG_INFINITY);
    let nan = builder.build();
    assert!(extract_linear(&arena.borrow(), nan.id()).unwrap().constant.is_nan());
}

#[test]
fn wide_duplicate_prefix_merges_to_small_support_in_first_seen_order() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 16);
    let prefix: Expr<'_, Affine> = (0..4096).map(|i| (vars[i % 16]).clone()).sum();
    let before = arena.borrow();
    let combined = prefix.clone() + (vars[0]).clone();
    let snapshot = arena.borrow();
    assert!(matches!(snapshot.get(combined.id()), ExprNode::Linear { .. }));
    let terms = extract_linear(&snapshot, combined.id()).unwrap();
    assert_eq!(terms.coeffs.len(), 16);
    assert_eq!(terms.coeffs[0], (VarId(0), 257.0));
    assert_eq!(extract_linear(&before, prefix.id()).unwrap().coeffs[0], (VarId(0), 256.0));
    let right = (vars[1]).clone() + prefix;
    assert_eq!(extract_linear(&arena.borrow(), right.id()).unwrap().coeffs[0], (VarId(1), 257.0));
}

#[test]
fn numeric_cancellation_does_not_raise_product_or_power_degree() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 100);
    let left = vars.iter().cloned().reduce(|a, b| a + b).unwrap();
    let right = vars.iter().rev().cloned().reduce(|a, b| a + b).unwrap();
    for cancelled in [left.clone() - left.clone(), left.clone() - right] {
        for expr in [
            (cancelled.clone() * (vars[0]).clone()).as_dynamic(),
            ((vars[0]).clone() * cancelled.clone()).as_dynamic(),
            cancelled.powi(3),
            cancelled.powf(2.0),
            cancelled.square().as_dynamic(),
        ] {
            assert!(expr.as_affine().is_ok());
            let snapshot = arena.borrow();
            let linear = extract_linear(&snapshot, expr.id()).unwrap();
            assert!(linear.coeffs.is_empty());
            assert_eq!(linear.constant, 0.0);
            assert_eq!(evaluate(&snapshot, expr.id(), &&vec![1.0; 100][..]).unwrap(), 0.0);
        }
        let constant = cancelled.clone() + 3.0;
        let affine = constant * (vars[0]).clone();
        assert!(affine.as_affine().is_ok());
        assert_eq!(
            extract_linear(&arena.borrow(), affine.id()).unwrap().coeffs.as_ref(),
            &[(VarId(0), 3.0)]
        );
        let large_product = cancelled * left.clone();
        assert!(large_product.as_affine().is_ok());
        assert!(extract_linear(&arena.borrow(), large_product.id()).unwrap().coeffs.is_empty());
        assert_eq!(evaluate(&arena.borrow(), large_product.id(), &&[][..]).unwrap(), 0.0);
    }
    let parameter = arena.borrow_mut().new_param(0.0);
    let p = Expr::from_param(&arena, parameter);
    let symbolic = p * left.clone();
    let product = symbolic * (vars[0]).clone();
    assert_eq!(product.__class(), ExprClass::Quadratic);
    p.set_param_value(2.0).unwrap();
    assert_eq!(evaluate(&arena.borrow(), product.id(), &&vec![1.0; 100][..]).unwrap(), 200.0);
    let scalar = p + p;
    let before = arena.borrow().len();
    let scaled = left.clone() * scalar;
    assert_eq!(
        arena.borrow().len(),
        before + 1,
        "symbolic scaling does not compact the large prefix"
    );
    assert!(matches!(arena.borrow().get(scaled.id()), ExprNode::Mul(_)));
    // NaN coefficients must survive, rather than simplifying s - s by ID.
    let nan = f64::INFINITY * left;
    let product = (nan.clone() - nan) * (vars[0]).clone();
    assert!(evaluate(&arena.borrow(), product.id(), &&vec![1.0; 100][..]).unwrap().is_nan());
}

#[test]
fn numeric_cancellation_under_symbolic_parents_stays_affine_after_rebinding() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 64);
    let sum = vars.iter().cloned().reduce(|a, b| a + b).unwrap();
    let parameter = arena.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&arena, parameter);
    let cancelled = sum.clone() - sum;
    let symbolic = cancelled.clone() + p;
    let snapshot = arena.borrow();
    let expressions = [
        (((cancelled * p) * (vars[0]).clone()).as_dynamic(), false),
        ((symbolic.clone() * (vars[0]).clone()).as_dynamic(), true),
        ((-symbolic.clone() * (vars[0]).clone()).as_dynamic(), true),
        ((symbolic.powi(3) * (vars[0]).clone()).as_dynamic(), true),
    ];
    // Rewriting never changes the original handles or the saved snapshot.
    assert!(matches!(snapshot.get(symbolic.id()), ExprNode::Add(_)));
    for value in [2.0_f64, -3.0, 0.0] {
        p.set_param_value(value).unwrap();
        let current = arena.borrow();
        for (index, (expression, has_parameter)) in expressions.iter().enumerate() {
            assert!(expression.as_affine().is_ok(), "case {index}");
            let terms = extract_linear(&current, expression.id()).unwrap();
            let coefficient = match index {
                2 => -value,
                3 => value.powi(3),
                _ => value,
            };
            let expected = if *has_parameter { 4.0 * coefficient } else { 0.0 };
            assert_eq!(evaluate(&current, expression.id(), &&vec![4.0; 64][..]).unwrap(), expected);
            assert!(terms.coeffs.iter().all(|&(var, _)| var == VarId(0)));
        }
    }
}

#[test]
fn cancellation_beside_a_parameter_does_not_depend_on_operand_ownership() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 64);
    let sum = || vars.iter().cloned().reduce(|a, b| a + b).unwrap();
    let parameter = arena.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&arena, parameter);
    let x = vars[0].clone();

    let nested = sum() - sum();
    let shift = sum() + p;
    let read = sum() + p;
    let _ = read.id();
    let published = sum() + p;
    drop(arena.borrow());
    let (left, right) = (sum() + p, sum() + p);
    let affine = [
        ((&shift - sum()) * x.clone()).as_dynamic(),
        ((shift.clone() - sum()) * x.clone()).as_dynamic(),
        ((read - sum()) * x.clone()).as_dynamic(),
        ((published - sum()) * x.clone()).as_dynamic(),
        (-(sum() - &shift) * x.clone()).as_dynamic(),
        ((2.0 * p - (sum() + p) + sum()) * x.clone()).as_dynamic(),
        ((&left + &right - &left - sum()) * x.clone()).as_dynamic(),
        ((0.5 * sum() + p - 0.5 * sum()) * x.clone()).as_dynamic(),
        ((vars[1].clone() + p - vars[1].clone()) * x.clone()).as_dynamic(),
        ((sum() + (sum() - sum() + 2.0) * (0.5 * p) - sum()) * x.clone()).as_dynamic(),
        ((sum() - sum() + p) * x.clone()).as_dynamic(),
        ((nested.clone() + p) * x.clone()).as_dynamic(),
        ((sum() + p - sum()) * x.clone()).as_dynamic(),
        (-(sum() - sum() + p) * -x.clone()).as_dynamic(),
        ((sum() - sum() + 0.5 * p + 0.5 * p) * x.clone()).as_dynamic(),
        (((sum() + 3.0) - (sum() + 3.0) + p) * x.clone()).as_dynamic(),
    ];

    for value in [2.0, -3.0, 0.0] {
        p.set_param_value(value).unwrap();
        let snapshot = arena.borrow();
        for (case, expression) in affine.iter().enumerate() {
            assert!(expression.as_affine().is_ok(), "case {case}");
            let terms = extract_linear(&snapshot, expression.id()).unwrap();
            assert_eq!(terms.coeffs.iter().map(|(_, c)| c).sum::<f64>(), value, "case {case}");
            assert_eq!(
                evaluate(&snapshot, expression.id(), &&vec![4.0; 64][..]).unwrap(),
                4.0 * value,
                "case {case}"
            );
        }
    }

    let remaining = (sum() - sum() + vars[1].clone() + p) * x.clone();
    assert_eq!(remaining.__class(), ExprClass::Quadratic);

    let infinite = f64::INFINITY * sum();
    let undefined = (infinite.clone() - infinite + p) * x;
    assert!(evaluate(&arena.borrow(), undefined.id(), &&vec![1.0; 64][..]).unwrap().is_nan());
}

#[test]
fn collapse_beside_a_parameter_keeps_the_order_of_the_constants() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 64);
    let sum = || vars.iter().cloned().reduce(|a, b| a + b).unwrap();
    let parameter = arena.borrow_mut().new_param(1.0);
    let p = Expr::from_param(&arena, parameter);
    let ones = vec![1.0; 64];

    let ordered = sum() + 1e16 + p + 1.0 - sum() - 1e16;
    let product = ordered.clone() * vars[0].clone();
    assert!(product.as_affine().is_ok());

    for expression in [ordered.as_dynamic(), product.as_dynamic()] {
        assert_eq!(evaluate(&arena.borrow(), expression.id(), &&ones[..]).unwrap(), 0.0);
    }

    p.set_param_value(-1e308).unwrap();
    let large = (sum() + 1e308 + p + 1e308 - sum()) * vars[0].clone();
    assert!(large.as_affine().is_ok());
    assert_eq!(evaluate(&arena.borrow(), large.id(), &&ones[..]).unwrap(), 1e308);
}

#[test]
fn collapse_beside_a_parameter_keeps_the_sign_of_zero() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 2);
    let (x, y) = (vars[0].clone(), vars[1].clone());
    let parameter = arena.borrow_mut().new_param(-0.0);
    let p = Expr::from_param(&arena, parameter);

    for (case, sum) in [
        x.clone() + p - x.clone(),
        p + x.clone() - x.clone(),
        x.clone() - x.clone() + p,
        x.clone() + p + p - x.clone(),
        x.clone() + (p + p) - x.clone(),
        -(-x.clone() - p + x.clone()),
    ]
    .into_iter()
    .enumerate()
    {
        let product = sum.clone() * y.clone();
        assert!(product.as_affine().is_ok(), "case {case}");

        let arena = arena.borrow();
        let point = [0.0, -1.0];
        let sum = evaluate(&arena, sum.id(), &&point[..]).unwrap();
        let product = evaluate(&arena, product.id(), &&point[..]).unwrap();
        assert_eq!(product.to_bits(), (-sum).to_bits(), "case {case}");
    }
}

#[test]
fn sharing_parts_of_a_sum_never_changes_the_degree_of_its_products() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 48);
    let parameter = arena.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&arena, parameter);
    let blocks: Vec<_> = (0..4)
        .map(|b| vars[b * 12..(b + 1) * 12].iter().cloned().reduce(|a, b| a + b).unwrap() * 0.1)
        .collect();
    let point: Vec<_> = (0..48_u32).map(|i| f64::from(i % 5) - 1.0).collect();
    let mut state = 7_u32;
    let mut random = |n: u32| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 16) % n
    };
    let mut affine = 0;
    for _ in 0..300 {
        let count = 2 + random(5);
        let added: Vec<_> = (0..count).map(|_| random(8)).collect();
        let mut steps: Vec<_> = added.iter().map(|&term| (term, false)).collect();
        steps.extend(added.iter().filter(|_| random(8) != 0).map(|&term| (term, true)));
        let sharing: Vec<_> = steps.iter().map(|_| random(4)).collect();
        let build = |shared: bool| {
            let mut sum = (1.0 * vars[0].clone() + p).into_dynamic();
            for (&(term, subtract), &share) in steps.iter().zip(&sharing) {
                let all = || blocks.iter().cloned().reduce(|a, b| a + b).unwrap();
                let term = match term {
                    0..4 => blocks[term as usize].clone().into_dynamic(),
                    4 => (0.5 * p + 1.0).into_dynamic(),
                    5 => all().into_dynamic(),
                    6 => (2.0 * (all() + p)).into_dynamic(),
                    _ => (all() * -0.5).into_dynamic(),
                };
                match if shared { share } else { 0 } {
                    1 => drop(sum.clone()),
                    2 => _ = sum.id(),
                    3 => drop(arena.borrow()),
                    _ => {}
                }
                if subtract { sum -= term } else { sum += term }
            }
            sum -= vars[0].clone();
            (sum.clone(), sum * vars[1].clone())
        };
        let (owned, shared) = (build(false), build(true));
        assert_eq!(owned.1.__class(), shared.1.__class(), "{steps:?} {sharing:?}");

        let snapshot = arena.borrow();
        let zero = |sum: &Expr<'_>| {
            extract_linear(&snapshot, sum.id()).unwrap().coeffs.iter().all(|&(_, c)| c == 0.0)
        };
        assert_eq!(owned.1.__class() == ExprClass::Linear, zero(&owned.0), "{steps:?}");

        affine += usize::from(zero(&owned.0));
        for (sum, product) in [&owned, &shared] {
            let sum = evaluate(&snapshot, sum.id(), &&point[..]).unwrap();
            let product = evaluate(&snapshot, product.id(), &&point[..]).unwrap();
            assert!((product - sum * point[1]).abs() < 1e-9, "{steps:?}");
        }
    }
    assert!((30..270).contains(&affine), "both outcomes must be common, got {affine}");
}

#[test]
fn heavily_shared_sums_cancel_without_expanding() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 40);
    let parameter = arena.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&arena, parameter);
    let mut doubled = vars.iter().cloned().reduce(|a, b| a + b).unwrap() + p;
    let plain = doubled.clone();
    for _ in 0..60 {
        doubled = &doubled + &doubled;
    }

    let cancelled = (&doubled - &doubled + p) * vars[0].clone();
    assert!(cancelled.as_affine().is_ok());

    let remaining = (&doubled - &plain) * vars[0].clone();
    assert_eq!(remaining.__class(), ExprClass::Quadratic);
}

#[test]
fn scaled_wide_sums_cancel_beside_a_parameter() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 64);
    let sum = || vars.iter().cloned().reduce(|a, b| a + b).unwrap();
    let parameter = arena.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&arena, parameter);
    for (cancelled, constant) in [
        (2.0 * (sum() + p) - 2.0 * sum(), 2.0),
        (&(2.0 * (sum() + p)) - &(2.0 * sum()), 2.0),
        ((sum() + p) * 2.0 - (sum() + sum()), 2.0),
        ((sum() + p) / 2.0 - 0.5 * sum(), 0.5),
        (2.0 * (sum() + p) + -2.0 * sum(), 2.0),
        (-(4.0 * (0.5 * (sum() + p))) + 2.0 * sum(), -2.0),
        (3.0 * (2.0 * (sum() + p) - 2.0 * sum()), 6.0),
    ] {
        let product = &cancelled * vars[1].clone();
        assert!(product.as_affine().is_ok());
        for value in [2.0, -3.0, 0.0] {
            p.set_param_value(value).unwrap();
            let snapshot = arena.borrow();
            let terms = extract_linear(&snapshot, product.id()).unwrap();
            let coefficient: f64 = terms.coeffs.iter().map(|(_, c)| c).sum();
            assert_eq!(coefficient, constant * value);
        }
    }

    for remaining in [
        2.0 * (sum() + p) - sum(),
        2.0 * (sum() + p) + 2.0 * sum(),
        2.0 * (sum() + p) - 2.0 * (sum() - vars[63].clone()),
    ] {
        assert_eq!((&remaining * vars[1].clone()).__class(), ExprClass::Quadratic);
    }
}

#[test]
fn every_factor_of_a_nested_loop_is_compacted_once() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 64);
    let sum = || vars.iter().cloned().reduce(|a, b| a + b).unwrap();
    let factors: Vec<_> = (0..200).map(|i| sum() + f64::from(i)).collect();
    let multiply = |x: &Expr<'_, _>| {
        let before = arena.borrow().len();
        for factor in &factors {
            std::hint::black_box(factor * x.clone());
        }
        arena.borrow().len() - before
    };

    multiply(&vars[0]);
    for x in &vars[1..4] {
        assert_eq!(multiply(x), factors.len(), "one product each");
    }
}

#[test]
fn a_shared_factor_is_compacted_once() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 64);
    let sum = || vars.iter().cloned().reduce(|a, b| a + b).unwrap();
    let parameter = arena.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&arena, parameter);
    let len = || arena.borrow().len();
    for (factor, degree) in [
        (sum() + 1.0, ExprClass::Quadratic),
        (sum() + p, ExprClass::Quadratic),
        (&(0.5 * sum()) + p, ExprClass::Quadratic),
        (&(sum() + p) - sum(), ExprClass::Linear),
    ] {
        let first = &factor * vars[0].clone();
        let before = len();
        for x in &vars[1..] {
            assert_eq!((&factor * x.clone()).__class(), degree);
        }
        assert_eq!(len() - before, 63, "one product each");
        assert_eq!(first.__class(), degree);

        for value in [3.0, 5.0] {
            p.set_param_value(value).unwrap();
            let snapshot = arena.borrow();
            let at = |id| evaluate(&snapshot, id, &&vec![2.0; 64][..]).unwrap();
            assert_eq!(at(first.id()), 2.0 * at(factor.id()));
        }
    }

    let mut grown = sum() + p;
    for x in &vars {
        let product = &grown * x.clone();
        grown += x.clone();
        let snapshot = arena.borrow();
        let at = |id| evaluate(&snapshot, id, &&vec![1.0; 64][..]).unwrap();
        assert_eq!(at(product.id()) + 1.0, at(grown.id()));
    }
}

#[test]
fn compaction_is_explicit_immutable_and_preserves_parameter_rebinding() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 100);
    let original = vars.iter().cloned().reduce(|a, b| a + b).unwrap();
    let snapshot = arena.borrow();
    let compact = original.compact();
    let latest = arena.borrow();
    assert!(matches!(latest.get(original.id()), ExprNode::Add(_)));
    assert!(matches!(latest.get(compact.id()), ExprNode::Linear { .. }));
    assert_eq!(compact.compact().id(), compact.id());
    assert_eq!(
        extract_linear(&snapshot, original.id()).unwrap().coeffs,
        extract_linear(&latest, compact.id()).unwrap().coeffs
    );
    let parameter = arena.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&arena, parameter);
    let symbolic = (p * original.clone() + original).compact();
    for value in [2.0, 4.0] {
        p.set_param_value(value).unwrap();
        assert_eq!(
            evaluate(&arena.borrow(), symbolic.id(), &&vec![1.0; 100][..]).unwrap(),
            100.0 * (value + 1.0)
        );
    }
}

#[test]
fn compensated_builder_recovers_small_numeric_terms_and_constants() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 2);
    let mut compensated = AffineBuilder::with_capacity_compensated(&arena, 4);
    let mut ordinary = AffineBuilder::new(&arena);
    for weight in [1e16, 1.0, -1e16] {
        compensated.add_term(weight, &vars[1]).add_constant(weight);
        ordinary.add_term(weight, &vars[1]).add_constant(weight);
    }
    compensated.add_term(2.0, &vars[0]);
    let first = compensated.build();
    let plain = ordinary.build();
    let snapshot = arena.borrow();
    let terms = extract_linear(&snapshot, first.id()).unwrap();
    assert_eq!(terms.coeffs.as_ref(), &[(VarId(1), 1.0), (VarId(0), 2.0)]);
    assert_eq!(terms.constant, 1.0);
    assert!(extract_linear(&snapshot, plain.id()).unwrap().coeffs.is_empty());
    assert_eq!(extract_linear(&snapshot, plain.id()).unwrap().constant, 0.0);
    let empty = compensated.build();
    assert!(extract_linear(&arena.borrow(), empty.id()).unwrap().coeffs.is_empty());
    compensated.add_term(4.0, &vars[1]);
    let second = compensated.build();
    assert_eq!(
        extract_linear(&arena.borrow(), second.id()).unwrap().coeffs.as_ref(),
        &[(VarId(1), 4.0)]
    );
    assert_eq!(extract_linear(&snapshot, first.id()).unwrap().coeffs, terms.coeffs);
}

#[test]
fn compensated_builder_keeps_symbolic_segments_live_and_nonfinite_arithmetic_observable() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let x = (variables(&arena, 1)[0]).clone();
    let parameter = arena.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&arena, parameter);
    let mut builder = AffineBuilder::new_compensated(&arena);
    for weight in [1e16, 1.0, -1e16] {
        builder.add_term(weight, &x);
    }
    builder.add_term(1.0, p * &x);
    let expr = builder.build();
    for value in [2.0, 4.0] {
        p.set_param_value(value).unwrap();
        assert_eq!(evaluate(&arena.borrow(), expr.id(), &&[1.0][..]).unwrap(), value + 1.0);
    }
    builder.add_constant(f64::INFINITY);
    let infinity = builder.build();
    assert_eq!(evaluate(&arena.borrow(), infinity.id(), &&[][..]).unwrap(), f64::INFINITY);
    builder.add_constant(f64::INFINITY).add_constant(f64::NEG_INFINITY);
    let nan = builder.build();
    assert!(evaluate(&arena.borrow(), nan.id(), &&[][..]).unwrap().is_nan());
    // Compensation does not recover an overflowed partial sum.
    builder.add_constant(1e308).add_constant(1e308).add_constant(-1e308);
    let overflow = builder.build();
    assert_eq!(evaluate(&arena.borrow(), overflow.id(), &&[][..]).unwrap(), f64::INFINITY);
    builder.add_term(1e16, x).add_constant(3.0);
    builder.clear();
    let cleared = builder.build();
    assert_eq!(evaluate(&arena.borrow(), cleared.id(), &&[][..]).unwrap(), 0.0);
}

#[test]
fn regrouping_overflow_retries_original_grouping_for_finite_inputs() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 64);
    let terms: Vec<_> = [1e308, 1e308, -1e308]
        .into_iter()
        .flat_map(|weight| vars.iter().map(move |var| weight * var))
        .collect();
    let right = terms.iter().rev().cloned().reduce(|a, b| b + a).unwrap();
    let left = terms.iter().cloned().reduce(|a, b| a + b).unwrap();
    let snapshot = arena.borrow();
    let linear = extract_linear(&snapshot, right.id()).unwrap();
    assert!(linear.coeffs.iter().all(|(_, c)| c.to_bits() == 1e308_f64.to_bits()));
    let quadratic = extract_quadratic(&snapshot, right.id()).unwrap();
    assert!(quadratic.linear().iter().all(|(_, c)| c.to_bits() == 1e308_f64.to_bits()));
    // Original left grouping overflows too; this guard does not hide it.
    assert!(
        extract_linear(&snapshot, left.id()).unwrap().coeffs.iter().all(|(_, c)| c.is_infinite())
    );
    let mut values = vec![0.0; 64];
    values[0] = 1.0;
    assert_eq!(evaluate(&snapshot, right.id(), &&values[..]).unwrap(), 1e308);
}

#[test]
fn mixed_shared_affine_region_is_extracted_without_expanding_occurrences() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 64);
    let mut shared = vars.iter().cloned().reduce(|a, b| a + b).unwrap();
    for _ in 0..40 {
        shared = shared.clone() + shared;
    }
    let sine = vars[0].sin();
    let expression = shared.clone() + sine.clone() + shared;
    let snapshot = arena.borrow();
    let (linear, residual) = split_linear(&snapshot, expression.id());
    assert_eq!(linear.coeffs.len(), 64);
    assert!(linear.coeffs.iter().all(|(_, c)| c.to_bits() == 2f64.powi(41).to_bits()));
    assert_eq!(residual, vec![oximo_expr::WeightedExpr::once(sine.id())]);
}

#[test]
fn mixed_deep_additive_chain_and_nested_rendering_are_stack_safe() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 20_000);
    let sum = vars.iter().cloned().reduce(|a, b| a + b).unwrap();
    let nonlinear = sum.sin();
    let rendered = render_expr(
        &arena.borrow(),
        nonlinear.id(),
        &|v| format!("x{}", v.0),
        RenderLimit::Unlimited,
    );
    let names = (0..20_000).map(|i| format!("x{i}")).collect::<Vec<_>>().join(" + ");
    assert_eq!(rendered, format!("sin({names})"));
    let mixed = vars.iter().cloned().fold(vars[0].sin(), |a, b| a + b);
    let snapshot = arena.borrow();
    let (linear, residual) = split_linear(&snapshot, mixed.id());
    assert_eq!(linear.coeffs.len(), 20_000);
    assert!(linear.coeffs.iter().all(|(_, c)| c.to_bits() == 1.0_f64.to_bits()));
    assert_eq!(residual.len(), 1);
}

#[test]
fn regrouping_does_not_hide_original_coefficient_or_constant_overflow() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 64);
    let sum = vars.iter().cloned().reduce(|a, b| a + b).unwrap();
    let coefficient_overflow = -1e308 * sum.clone() + (1e308 * sum.clone() + 1e308 * sum.clone());
    let constant_overflow = (sum.clone() - 1e308) + ((sum.clone() + 1e308) + (sum.clone() + 1e308));
    let q = (vars[0]).clone() * (vars[1]).clone();
    let hessian_overflow = (-1e308 * q.clone() + (1e308 * q.clone() + 1e308 * q)) + sum;
    let snapshot = arena.borrow();
    let linear = extract_linear(&snapshot, coefficient_overflow.id()).unwrap();
    assert!(linear.coeffs.iter().all(|(_, c)| *c == f64::INFINITY));
    assert!(extract_quadratic(&snapshot, coefficient_overflow.id()).is_none());
    assert_eq!(extract_linear(&snapshot, constant_overflow.id()).unwrap().constant, f64::INFINITY);
    assert!(extract_quadratic(&snapshot, constant_overflow.id()).is_none());
    assert!(extract_quadratic(&snapshot, hessian_overflow.id()).is_none());
}

#[test]
fn hidden_overflow_guard_uses_current_parameter_bindings() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 64);
    let sum = vars.iter().cloned().reduce(|a, b| a + b).unwrap();
    let parameter = arena.borrow_mut().new_param(1e308);
    let p = Expr::from_param(&arena, parameter);
    let expression = -p * sum.clone() + (p * sum.clone() + p * sum);
    for value in [1e308, 2.0, 1e308] {
        p.set_param_value(value).unwrap();
        let snapshot = arena.borrow();
        let expected = if value > 1e300 { f64::INFINITY } else { 2.0 };
        assert!(
            extract_linear(&snapshot, expression.id())
                .unwrap()
                .coeffs
                .iter()
                .all(|(_, c)| c.to_bits() == expected.to_bits())
        );
        let quadratic = extract_quadratic(&snapshot, expression.id());
        if expected.is_finite() {
            assert!(
                quadratic.unwrap().linear().iter().all(|&(_, c)| c.to_bits() == expected.to_bits())
            );
        } else {
            assert!(quadratic.is_none());
        }
    }
}

#[test]
fn cancellation_under_a_deep_symbolic_spine_stays_affine_after_rebinding() {
    std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(|| {
            let arena = ExprArenaCell::new(ExprArena::new());
            let vars = variables(&arena, 64);
            let sum = vars.iter().cloned().reduce(|a, b| a + b).unwrap();
            let cancelled = sum.clone() - sum;
            let pid = arena.borrow_mut().new_param(2.0);
            let p = Expr::from_param(&arena, pid);
            let mut root = cancelled.id();
            {
                let mut storage = arena.borrow_mut();
                for _ in 0..20_000 {
                    root = storage.push(ExprNode::Add(vec![root, p.id()].into()));
                }
            }
            let expression = Expr::new(root, &arena) * (vars[0]).clone();
            assert!(expression.as_affine().is_ok());
            for value in [2.0, -1.0, 0.0] {
                p.set_param_value(value).unwrap();
                let snapshot = arena.borrow();
                let terms = extract_linear(&snapshot, expression.id()).unwrap();
                assert!(terms.coeffs.iter().all(|(var, _)| *var == VarId(0)));
                assert_eq!(terms.coeffs.iter().map(|(_, c)| c).sum::<f64>(), 20_000.0 * value);
                assert_eq!(terms.constant, 0.0);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn quotients_and_functions_of_parameters_stay_live() {
    let arena = ExprArenaCell::new(ExprArena::new());
    let vars = variables(&arena, 40);
    let parameter = arena.borrow_mut().new_param(4.0);
    let p = Expr::from_param(&arena, parameter);
    let mut builder = AffineBuilder::new(&arena);
    for x in &vars {
        builder.add_term(1.0, x);
        builder.add_term(2.0, x / p);
    }

    builder.add_term(1.0, p.sqrt());
    let built: Expr<'_, Affine> = builder.finish();
    let mut added = vars[0].clone() / p;
    for x in &vars[1..] {
        added += x / p;
    }

    added = (added * 2.0 + p.sqrt()) / 1.0;
    let summed: Expr<'_, Affine> = vars.iter().map(|x| x / p).sum();
    for value in [4.0, 0.0, 9.0] {
        p.set_param_value(value).unwrap();
        let snapshot = arena.borrow();
        for (expression, coefficient, constant) in [
            (&built, 1.0 + 2.0 / value, value.sqrt()),
            (&added, 2.0 / value, value.sqrt()),
            (&summed, 1.0 / value, 0.0),
        ] {
            assert_eq!(classify(&snapshot, expression.id()), ExprClass::Linear);

            let terms = extract_linear(&snapshot, expression.id());
            assert_eq!(terms.is_some(), value != 0.0);
            assert_eq!(extract_quadratic(&snapshot, expression.id()).is_some(), value != 0.0);

            let Some(terms) = terms else { continue };
            assert_eq!(terms.coeffs.len(), 40);
            assert!(terms.coeffs.iter().all(|(_, c)| (c - coefficient).abs() < 1e-12));
            assert!((terms.constant - constant).abs() < 1e-12);
        }
    }
}
