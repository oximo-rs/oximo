//! Shared subexpressions in NL files: `V` segments, their size and values.

use std::collections::BTreeSet;

use oximo_core::prelude::*;
use oximo_expr::{Expr, ExprId, ExprNode, UnaryOp, VarId, evaluate};
use oximo_io::{
    WriteOptions, read_nl, read_nl_file, to_nl_string, to_nl_string_with, write_nl_files,
    write_nl_with,
};

fn lean(m: &Model) -> String {
    to_nl_string_with(m, &WriteOptions::ascii_lean()).unwrap()
}

fn segments(nl: &str, tag: char) -> Vec<&str> {
    nl.lines().skip(10).filter(|line| line.starts_with(tag)).collect()
}

/// Value of every row and the objective at `point`, by name.
fn values(m: &Model, reference: &Model, point: &[f64]) -> Vec<(String, f64)> {
    let mut x = vec![0.0; m.num_variables()];
    for (variable, value) in reference.resolved_variables().iter().zip(point) {
        x[m.variable_id(&variable.name).unwrap().index()] = *value;
    }

    let arena = m.arena();
    let eval = |id| evaluate(&arena, id, &x.as_slice()).unwrap();
    let mut values: Vec<_> = m
        .constraints()
        .algebraic()
        .iter()
        .map(|c| (c.name.to_string(), eval(c.lhs) - c.upper))
        .collect();
    values.push(("objective".into(), eval(m.try_objective().unwrap().expr)));
    values.sort_by(|a, b| a.0.cmp(&b.0));

    values
}

/// Check that every defined variable is defined before its uses, and that only
/// its owner uses it.
fn assert_definitions(nl: &str) {
    let numbers = |line: &str| -> Vec<usize> {
        line.split_whitespace().map(|field| field.parse().unwrap()).collect()
    };
    let counts = numbers(nl.lines().nth(1).unwrap());
    let (n_var, n_con) = (counts[0], counts[1]);
    let mut owners = Vec::new();
    let mut body = 0;
    let mut defines = false;
    for line in nl.lines().skip(10) {
        let (tag, rest) = line.split_at(1);
        if tag == "v" {
            let index = numbers(rest)[0];
            if let Some(definition) = index.checked_sub(n_var) {
                let usable = owners.len() - usize::from(defines);
                assert!(definition < usable, "{line} is not defined yet: {nl}");

                let owner = owners[definition];
                assert!(owner == 0 || owner == body, "{line} belongs to body {owner}: {nl}");
            }
        } else if matches!(tag, "V" | "C" | "O") {
            let fields = numbers(rest);
            defines = tag == "V";
            body = match tag {
                "V" => fields[2],
                "C" => fields[0] + 1,
                _ => n_con + 1,
            };
            if defines {
                assert_eq!(fields[0], n_var + owners.len(), "{nl}");
                owners.push(body);
            }
        }
    }
}

/// Export in both encodings, read back, and compare values at `points`.
fn assert_roundtrip(m: &Model, points: &[Vec<f64>]) {
    assert_definitions(&lean(m));
    let dir = tempfile::tempdir().unwrap();
    for (name, options) in [("ascii", WriteOptions::ascii()), ("binary", WriteOptions::binary())] {
        let stub = dir.path().join(name);
        write_nl_files(m, &stub, &WriteOptions { aux_files: true, ..options }).unwrap();

        let imported = read_nl_file(stub.with_extension("nl")).unwrap();
        for point in points {
            let expected = values(m, m, point);
            let actual = values(&imported, m, point);
            assert_eq!(expected.len(), actual.len());

            for ((row, a), (other, b)) in expected.iter().zip(&actual) {
                assert_eq!(row, other);
                assert!(
                    (a - b).abs() <= 1e-9 * (1.0 + a.abs()),
                    "{name} {row} at {point:?}: {a} != {b}"
                );
            }
        }
    }
}

#[test]
fn nested_expressions_export_in_linear_size() {
    let m = Model::untyped("nested");
    variable!(m, x);
    let mut e = x.sin();
    for _ in 0..200 {
        e = (e.clone() * e + x).sin();
    }

    objective!(m, Min, e);
    let ascii = to_nl_string(&m).unwrap();
    assert!(ascii.len() < 20_000, "{}", ascii.len());
    assert_eq!(segments(&ascii, 'V').len(), 200);

    let mut binary = Vec::new();
    write_nl_with(&m, &mut binary, &WriteOptions::binary()).unwrap();
    assert!(binary.len() < 20_000, "{}", binary.len());
    assert_roundtrip(&m, &[vec![0.3], vec![-1.7]]);

    let again = to_nl_string(&read_nl(ascii.as_bytes()).unwrap()).unwrap();
    assert!(again.len() < 20_000, "{}", again.len());
}

#[test]
fn doubled_sums_export_each_summand_once() {
    let m = Model::untyped("doubled");
    variable!(m, x);
    variable!(m, y);
    let mut e = x.sin() + y;
    for _ in 0..40 {
        e = e.clone() + e;
    }

    objective!(m, Min, e);
    let nl = lean(&m);
    let count = 1_u64 << 40;
    assert!(nl.contains(&format!("O0 0\no2\nn{count}\no41\nv0\n")), "{nl}");
    assert!(nl.contains(&format!("G0 2\n0 0\n1 {count}\n")), "{nl}");
    assert_roundtrip(&m, &[vec![0.3, 2.0]]);
}

#[test]
fn every_group_is_ordered_and_owned() {
    let m = Model::untyped("groups");
    variable!(m, x);
    variable!(m, y);
    let both = x.sin();
    let rows = both.clone().exp();
    let own = y.cos();
    let objective_only = y.exp();
    constraint!(m, linear, x + y <= 9.0);
    m.add_constraint("a", (rows.clone() * y).le(1.0));
    m.add_constraint("b", (rows * own.clone() * own * x).le(2.0));
    objective!(m, Min, both * objective_only.clone() * objective_only);

    let nl = lean(&m);
    let expected = "\
g3 1 1 0
 2 3 1 0 0
 2 1
 0 0
 2 2 2
 0 0 0 1
 0 0 0 0 0
 6 2
 0 0
 1 1 0 1 1
V2 0 0
o41
v0
V3 0 0
o44
v2
C0
o2
v3
v1
V4 0 2
o46
v1
C1
";
    assert!(nl.starts_with(expected), "{nl}");
    assert!(nl.contains("C2\nn0\nV5 0 4\no44\nv1\nO0 0\n"), "{nl}");
    assert_roundtrip(&m, &[vec![0.4, -0.6], vec![2.0, 1.0]]);
}

#[test]
fn definitions_precede_uses_when_children_have_later_ids() {
    let m = Model::untyped("later child");
    variable!(m, x[i in 0..40]);
    let mut sum = (0..40).map(|i| 1.0 * x[i]).reduce(|a, b| a + b).unwrap().into_dynamic();
    let later = x[0].exp();
    sum += later.clone();
    assert!(sum.id().index() < later.id().index());

    objective!(m, Min, sum.clone() * sum * later);
    let nl = lean(&m);
    assert_eq!(segments(&nl, 'V'), ["V40 0 1", "V41 0 1"]);
    assert!(nl.contains("V40 0 1\no44\nv0\nV41 0 1\no54\n10\n"), "{nl}");
    assert!(nl.contains("v39\nv40\nO0 0\no2\no2\nv41\nv41\nv40\n"), "{nl}");
    assert_roundtrip(&m, &[(0..40).map(|i| f64::from(i) * 0.1 - 1.0).collect()]);
}

#[test]
fn sharing_can_be_turned_off() {
    let m = Model::untyped("inline");
    variable!(m, x);
    let shared = x.sin();
    objective!(m, Min, shared.clone() * shared);

    let options = WriteOptions { share_expressions: false, ..WriteOptions::ascii_lean() };
    let nl = to_nl_string_with(&m, &options).unwrap();
    assert_eq!(nl.lines().nth(9), Some(" 0 0 0 0 0"));
    assert!(nl.contains("O0 0\no2\no41\nv0\no41\nv0\n"), "{nl}");
    assert_eq!(segments(&nl, 'V'), Vec::<&str>::new());
}

/// Push `node` after the nodes of `x`, and return it as an expression.
fn raw<'a>(
    x: &Expr<'a, oximo_expr::Dynamic>,
    build: impl FnOnce(&mut oximo_expr::ExprArenaWriteGuard<'_>, ExprId) -> ExprId,
) -> Expr<'a, oximo_expr::Dynamic> {
    let id = build(&mut x.arena().borrow_mut(), x.id());
    Expr::new(id, x.arena())
}

#[test]
fn nested_quotients_export_in_linear_size() {
    let m = Model::untyped("quotient");
    variable!(m, x);
    let nested = raw(&x.as_dynamic(), |arena, x| {
        let two = arena.constant(2.0);
        let mut quotient = arena.push(ExprNode::Div(x, two));
        for _ in 0..60 {
            let sum = arena.push(ExprNode::Add([quotient, quotient].into_iter().collect()));
            quotient = arena.push(ExprNode::Div(sum, two));
        }
        quotient
    });
    objective!(m, Min, nested.sin());

    let nl = lean(&m);
    assert!(nl.len() < 3_000, "{}", nl.len());
    assert_roundtrip(&m, &[vec![0.7]]);
}

#[test]
fn affine_quotients_do_not_use_definitions() {
    let m = Model::untyped("quotients");
    variable!(m, x[i in 0..6]);
    param!(m, p = 2.0);
    let wide = (0..6).map(|i| 1.0 * x[i]).reduce(|a, b| a + b).unwrap().into_dynamic();
    m.add_constraint("divided", (wide.clone() / p).sin().le(1.0));
    m.add_constraint("wide", (wide.clone().sin() + wide.exp()).le(1.0));
    objective!(m, Min, x[0]);

    let nl = lean(&m);
    assert!(nl.contains("C0\no41\no54\n6\no2\nn0.5\nv0\n"), "{nl}");
    assert_eq!(segments(&nl, 'V'), ["V6 6 2"]);
    assert_roundtrip(&m, &[vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6]]);
}

#[test]
fn single_products_and_powers_stay_inline() {
    let m = Model::untyped("monomials");
    variable!(m, x);
    variable!(m, y);
    param!(m, p = 2.5);
    let terms = [
        x.powi(2).into_dynamic(),
        (3.0 * x * y).into_dynamic(),
        x.powi(3).into_dynamic(),
        x.pow(p).into_dynamic(),
    ];
    for term in &terms {
        m.__add_constraint_auto((term.clone().sin() + term.clone().exp()).le(1.0));
    }
    objective!(m, Min, x);
    assert_eq!(segments(&lean(&m), 'V'), Vec::<&str>::new());

    let larger = (x * y * x.sin()).into_dynamic();
    m.__add_constraint_auto((larger.clone().sin() + larger.exp()).le(1.0));
    assert_eq!(segments(&lean(&m), 'V'), ["V2 0 5"]);
    assert_roundtrip(&m, &[vec![0.4, 0.6]]);
}

#[test]
fn zeroth_powers_hide_their_base() {
    let m = Model::untyped("power");
    variable!(m, x);
    let sine = x.sin().into_dynamic();
    let mut hidden = sine.clone();
    for _ in 0..60 {
        hidden = (hidden.clone() * hidden + x).sin().into_dynamic();
    }
    let one = raw(&hidden, |arena, base| {
        let zero = arena.constant(0.0);
        arena.push(ExprNode::Pow(base, zero))
    });
    m.add_constraint("b", (one.exp() * x).le(1.0));
    m.add_constraint("a", (sine.clone() * sine).le(2.0));
    objective!(m, Min, hidden);
    let nl = lean(&m);
    let e = 1.0_f64.exp();
    assert!(nl.contains("C1\nn0\n") && nl.contains(&format!("J1 1\n0 {e}\n")), "{nl}");
    assert!(nl.len() < 3_000, "{}", nl.len());
    assert_roundtrip(&m, &[vec![0.4]]);
}

#[test]
fn row_definitions_follow_the_row_order() {
    let m = Model::untyped("rows");
    variable!(m, x);
    let bodies: Vec<_> = (0..20).map(|_| x.sin()).collect();
    for (i, body) in bodies.iter().enumerate().rev() {
        m.add_constraint(format!("r{i}"), (body.clone() * body.clone().exp()).le(1.0));
        m.add_constraint(format!("linear{i}"), (1.0 * x).le(1.0));
    }

    objective!(m, Min, x);
    let nl = lean(&m);
    let expected: Vec<_> = (0..20).map(|row| format!("V{} 0 {}", row + 1, row + 1)).collect();
    assert_eq!(segments(&nl, 'V'), expected);
    assert_roundtrip(&m, &[vec![0.4]]);
}

#[test]
fn deep_chains_without_sharing_are_linear() {
    let m = Model::untyped("chain");
    variable!(m, x);
    let e = raw(&x.as_dynamic(), |arena, x| {
        let one = arena.constant(1.0);
        let mut chain = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        for _ in 0..20_000 {
            let product = arena.push(ExprNode::Mul([x, chain].into_iter().collect()));
            chain = arena.push(ExprNode::Add([product, one].into_iter().collect()));
        }

        chain
    });
    objective!(m, Min, e);
    let options = WriteOptions { share_expressions: false, ..WriteOptions::ascii_lean() };
    let start = std::time::Instant::now();
    let nl = to_nl_string_with(&m, &options).unwrap();
    assert!(nl.len() < 1_000_000, "{}", nl.len());
    assert!(start.elapsed().as_secs() < 10, "{:?}", start.elapsed());
}

#[test]
fn cancelled_summands_export_a_linear_model() {
    let m = Model::untyped("cancelled");
    variable!(m, x);
    variable!(m, y);
    variable!(m, z);
    let sine = x.sin();
    m.add_constraint("row", ((sine.clone() + y) - (sine.clone() + z)).le(1.0));
    objective!(m, Min, (sine.clone() + y) + (sine + z));

    let nl = lean(&m);
    assert!(nl.starts_with("g3 1 1 0\n 3 1 1 0 0\n 0 1\n"), "{nl}");
    assert_eq!(segments(&nl, 'V'), Vec::<&str>::new());
    assert!(nl.contains("C0\nn0\n") && nl.contains("O0 0\no2\nn2\no41\nv0\n"), "{nl}");
    assert_roundtrip(&m, &[vec![0.3, 2.0, -1.0]]);
}

#[test]
fn wide_affine_expressions_are_defined_once() {
    let m = Model::untyped("wide");
    variable!(m, x[i in 0..300]);
    let sum = |n: i32| (0..n).map(|i| f64::from(i + 1) * x[i]).reduce(|a, b| a + b).unwrap();
    let wide = sum(300) + 0.5;
    let [five, four] = [sum(5), sum(4)];
    for i in 0..50 {
        m.add_constraint(format!("r{i}"), (wide.clone().exp() * x[i]).le(1.0));
    }

    m.add_constraint("five", (five.clone().sin() * five.exp()).le(1.0));
    m.add_constraint("four", (four.clone().sin() * four.exp()).le(1.0));
    objective!(m, Min, wide.sin());

    let nl = lean(&m);
    assert_eq!(segments(&nl, 'V'), ["V300 300 0", "V301 5 51"]);
    assert!(nl.contains("\n299 300\nn0.5\nC0\n"), "{nl}");
    assert!(nl.contains("V301 5 51\n0 1\n1 2\n2 3\n3 4\n4 5\nn0\n"), "{nl}");

    let options = WriteOptions { share_expressions: false, ..WriteOptions::ascii_lean() };
    let repeated = to_nl_string_with(&m, &options).unwrap();
    assert_eq!(segments(&repeated, 'V'), Vec::<&str>::new());
    assert!(nl.len() * 2 < repeated.len(), "{} {}", nl.len(), repeated.len());
    assert_roundtrip(&m, &[(0..300).map(|i| f64::from(i % 7 - 3) * 1e-5).collect()]);
}

#[test]
fn expressions_without_variables_are_written_as_values() {
    let m = Model::untyped("values");
    variable!(m, x);
    param!(m, p = 4.0);
    let root = p.sqrt();
    let folded = (root.clone() + p).ln() / root;
    objective!(m, Min, folded.clone() * x.sin() + (folded * x).exp());
    for share_expressions in [true, false] {
        let options = WriteOptions { share_expressions, ..WriteOptions::ascii_lean() };
        let nl = to_nl_string_with(&m, &options).unwrap();
        let value = 6.0_f64.ln() / 2.0;
        assert_eq!(nl.matches(&format!("n{value}\n")).count(), 2, "{nl}");
        assert!(!nl.contains("o39") && !nl.contains("o43"), "{nl}");
        assert_eq!(segments(&nl, 'V'), Vec::<&str>::new());
    }

    assert_roundtrip(&m, &[vec![0.3]]);

    m.set_param(p, 9.0).unwrap();
    assert!(lean(&m).contains(&format!("n{}\n", 12.0_f64.ln() / 3.0)));
    assert_roundtrip(&m, &[vec![0.3]]);
}

#[test]
fn undefined_values_keep_their_operators() {
    let m = Model::untyped("undefined");
    variable!(m, x);
    let bad = raw(&x.as_dynamic(), |arena, _| {
        let minus_one = arena.constant(-1.0);
        let mut e = arena.push(ExprNode::Unary(UnaryOp::Log, minus_one));
        for _ in 0..60 {
            let square = arena.push(ExprNode::Mul([e, e].into_iter().collect()));
            e = arena.push(ExprNode::Unary(UnaryOp::Exp, square));
        }
        e
    });
    objective!(m, Min, bad * x);

    let nl = lean(&m);
    assert!(nl.contains("\no43\nn-1\n"), "{nl}");
    assert!(nl.len() < 3_000, "{}", nl.len());
}

#[test]
fn overflowing_sums_stay_linear_in_size() {
    let m = Model::untyped("overflow");
    variable!(m, x);
    let (constant, affine) = {
        let mut arena = x.arena().borrow_mut();
        let huge = arena.constant(1e200);
        let square = arena.push(ExprNode::Mul([huge, huge].into_iter().collect()));
        let scaled = arena.push(ExprNode::Mul([huge, huge, x.id()].into_iter().collect()));
        let large = arena.push(ExprNode::Linear { coeffs: vec![(VarId(0), 1e308)], constant: 0.0 });
        let mut double = |mut id| {
            for _ in 0..60 {
                id = arena.push(ExprNode::Add([id, id].into_iter().collect()));
            }

            id
        };

        (double(square), [double(scaled), double(large)])
    };

    let expr = |id| Expr::<oximo_expr::Dynamic>::new(id, x.arena());
    objective!(m, Min, expr(constant).sin() * x + expr(affine[0]).sin() + expr(affine[1]).cos());

    let nl = lean(&m);
    assert!(nl.len() < 10_000, "{}", nl.len());
}

#[test]
fn definitions_precede_uses_in_overflowing_affine_nodes() {
    for node in ["duplicates", "product", "negated product"] {
        for rows in [true, false] {
            let m = Model::untyped("overflow");
            variable!(m, x);
            variable!(m, y[i in 0..5]);
            let wide = (0..5).map(|i| 1.0 * y[i]).reduce(|a, b| a + b).unwrap().into_dynamic();
            let (variable, sum) = (x.var_id().unwrap(), wide.id());
            let overflowing = raw(&x.as_dynamic(), |arena, _| {
                if node == "duplicates" {
                    let coeffs = vec![(variable, 1e308); 2];
                    let linear = arena.push(ExprNode::Linear { coeffs, constant: 0.0 });
                    return arena.push(ExprNode::Add([linear, sum].into_iter().collect()));
                }

                let [large, exponent] = [1e200, -690.0].map(|value| arena.constant(value));
                let small = arena.push(ExprNode::Unary(UnaryOp::Exp, exponent));
                let factor = arena.push(ExprNode::Mul([large, small, large].into_iter().collect()));
                let product = arena.push(ExprNode::Mul([factor, sum].into_iter().collect()));
                if node == "product" {
                    return product;
                }

                arena.push(ExprNode::Unary(UnaryOp::Neg, product))
            });

            let sine = overflowing.sin();
            let uses = wide.sin() + wide.cos();
            if rows {
                constraint!(m, row, sine <= 1.0);
                objective!(m, Min, uses);
            } else {
                objective!(m, Min, sine.clone() * sine + uses);
            }

            let nl = lean(&m);
            assert_eq!(segments(&nl, 'V').len(), if rows { 1 } else { 2 }, "{nl}");
            assert_definitions(&nl);
            if node != "duplicates" {
                assert_roundtrip(&m, &[vec![0.0, 1e-100, 0.0, 2e-100, 0.0, -1e-100]]);
            }
        }
    }
}

#[test]
fn overflowing_affine_nodes_widen_the_owner_of_their_operands() {
    let m = Model::untyped("owners");
    variable!(m, y[i in 0..5]);
    let wide = (0..5).map(|i| 1.0 * y[i]).reduce(|a, b| a + b).unwrap().into_dynamic();
    let sum = wide.id();
    let mut negated = None;
    let minimum = raw(&y[0].as_dynamic(), |arena, _| {
        let [large, exponent] = [1e200, -690.0].map(|value| arena.constant(value));
        let small = arena.push(ExprNode::Unary(UnaryOp::Exp, exponent));
        let factor = arena.push(ExprNode::Mul([large, small, large].into_iter().collect()));
        let product = arena.push(ExprNode::Mul([factor, sum].into_iter().collect()));
        let opposite = arena.push(ExprNode::Unary(UnaryOp::Neg, product));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, product));
        negated = Some(opposite);
        arena.push(ExprNode::Min([opposite, sine].into_iter().collect()))
    });
    let negated = Expr::<oximo_expr::Dynamic>::new(negated.unwrap(), y[0].arena());
    constraint!(m, row, minimum + wide.sin() + wide.cos() <= 1.0);
    objective!(m, Min, negated.sin());

    assert_roundtrip(&m, &[vec![1e-100, 0.0, 2e-100, 0.0, -1e-100]]);
}

#[test]
fn every_bound_type_is_read_back() {
    let m = Model::untyped("bounds");
    variable!(m, free);
    variable!(m, upper <= 5.0);
    variable!(m, lower >= -2.5);
    variable!(m, -1.0 <= both <= 3.0);
    m.__var("fixed").bounds(4.0, 4.0).build();
    objective!(m, Min, free + upper + lower + both);

    let dir = tempfile::tempdir().unwrap();
    for (name, options) in [("ascii", WriteOptions::ascii()), ("binary", WriteOptions::binary())] {
        let stub = dir.path().join(name);
        write_nl_files(&m, &stub, &WriteOptions { aux_files: true, ..options }).unwrap();
        let imported = read_nl_file(stub.with_extension("nl")).unwrap();
        let bounds = |m: &Model, name: &str| {
            let id = m.variable_id(name).unwrap();
            let variables = m.resolved_variables();
            (variables[id.index()].lb, variables[id.index()].ub)
        };
        for variable in ["free", "upper", "lower", "both", "fixed"] {
            assert_eq!(bounds(&imported, variable), bounds(&m, variable), "{name} {variable}");
        }
    }
}

#[test]
fn equal_expressions_built_separately_are_not_merged() {
    let m = Model::untyped("separate");
    variable!(m, x);
    objective!(m, Min, x.sin() * x.sin());

    let nl = lean(&m);
    assert_eq!(segments(&nl, 'V'), Vec::<&str>::new());
    assert!(nl.contains("O0 0\no2\no41\nv0\no41\nv0\n"), "{nl}");
}

#[test]
fn many_similar_rows_keep_their_own_multipliers() {
    const N: u32 = 25_000;
    let m = Model::untyped("multipliers");
    variable!(m, x);
    let shared = x.sin();
    for i in 1..=N {
        let own = x.sin() * f64::from(i);
        let reused = shared.clone() * f64::from(i);
        m.add_constraint(format!("own{i}"), own.le(0.0));
        m.add_constraint(format!("reused{i}"), reused.le(0.0));
    }

    objective!(m, Min, x);

    let nl = lean(&m);
    assert_eq!(segments(&nl, 'V'), ["V1 0 0"]);

    let imported = read_nl(nl.as_bytes()).unwrap();
    let arena = imported.arena();
    let sine = 0.7_f64.sin();
    let constraints = imported.constraints();
    assert_eq!(constraints.algebraic().len(), 2 * N as usize);

    for (row, i) in constraints.algebraic().chunks(2).zip(1..=N) {
        for c in row {
            let value = evaluate(&arena, c.lhs, &&[0.7][..]).unwrap();
            assert!((value / sine - f64::from(i)).abs() < 1e-7, "row {i}: {value}");
        }
    }
}

#[test]
fn affine_and_row_quadratics_stay_inline() {
    let m = Model::untyped("inline");
    variable!(m, x);
    variable!(m, y);
    let affine = 2.0 * x + y;
    let quadratic = x * y + x;
    m.add_constraint("a", (affine.clone().sin() + affine.exp()).le(1.0));
    m.add_constraint("q1", quadratic.clone().le(1.0));
    m.add_constraint("q2", quadratic.clone().le(2.0));
    objective!(m, Min, quadratic.clone());
    let nl = lean(&m);
    assert_eq!(segments(&nl, 'V'), Vec::<&str>::new(), "{nl}");
    assert!(nl.contains("C1\no2\nv1\nv0\nC2\no2\nv1\nv0\n"), "{nl}");

    m.add_constraint("nested", (quadratic.clone().sin() + quadratic.exp()).le(3.0));
    assert_eq!(segments(&lean(&m), 'V'), ["V2 0 4"]);
    assert_roundtrip(&m, &[vec![0.4, -0.6]]);
}

#[test]
fn random_graphs_roundtrip() {
    struct Random(u64);
    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            usize::try_from(self.0 >> 33).unwrap() % n
        }
    }

    let mut groups = BTreeSet::new();
    for seed in 0..60 {
        let mut random = Random(seed);
        let m = Model::untyped("random");
        variable!(m, x[i in 0..6]);
        param!(m, p = 1.5);
        let mut pool: Vec<Expr<'_, oximo_expr::Dynamic>> =
            (0..6).map(|i| x[i].as_dynamic()).collect();
        let wide = (0..6).map(|i| 0.5 * x[i]).reduce(|a, b| a + b).unwrap().into_dynamic();
        pool.extend([wide.clone(), wide.clone() / p, wide + p]);
        pool.push((x[0] * x[1] - 0.5 * x[2] + 1.0).into_dynamic());
        pool.push((p * x[3]).into_dynamic());
        pool.push(p.sin().as_dynamic());
        for _ in 0..40 {
            let left = pool[random.below(pool.len())].clone();
            let right = pool[random.below(pool.len())].clone();
            pool.push(match random.below(12) {
                0 | 1 => left + right,
                2 => left - right,
                3 => -left,
                4 => left.sin().as_dynamic(),
                5 => (left.tanh() * right.cos()).as_dynamic(),
                6 => left.min(right).as_dynamic(),
                7 => (left.sin().powi(2) + right).as_dynamic(),
                8 => left / (right.sin().powi(2) + 2.0),
                9 => left / p,
                10 => p * left,
                _ => (left.cos() * 3.0 + right.sin().exp()).as_dynamic(),
            });
        }

        for row in 0..3 {
            let e = pool[pool.len() - 1 - random.below(20)].clone();
            m.add_constraint(format!("r{row}"), e.le(1.0));
        }

        let last = pool[pool.len() - 1 - random.below(20)].clone();
        objective!(m, Min, last);

        for value in [1.5, -0.25] {
            m.set_param(p, value).unwrap();
            let points =
                [vec![0.3, -0.7, 1.1, 0.2, 0.5, -0.4], vec![-1.3, 0.9, 0.0, 2.0, 0.1, 1.0]];
            assert_roundtrip(&m, &points);
        }

        let nl = lean(&m);
        let counts = nl.lines().nth(9).unwrap().split_whitespace();
        groups.extend(counts.enumerate().filter(|(_, n)| *n != "0").map(|(group, _)| group));
    }
    assert_eq!(groups, BTreeSet::from([0, 1, 3, 4]), "every group is exercised");
}

#[test]
fn separate_nonlinear_groups_keep_their_domains() {
    let m = Model::untyped("groups");
    variable!(m, 0.0 <= free <= 3.0);
    variable!(m, 0.0 <= shared <= 3.0);
    variable!(m, 0.0 <= row_only <= 3.0);
    variable!(m, 0.0 <= row_int <= 3.0, Int);
    variable!(m, 0.0 <= objective_only <= 3.0);
    variable!(m, 0.0 <= objective_int <= 3.0, Int);
    constraint!(m, row, shared.sin() + row_only.sin() + row_int.sin() <= 1.0);
    objective!(m, Min, shared.cos() + objective_only.cos() + objective_int.cos() + free);

    let nl = lean(&m);
    assert_eq!(nl.lines().nth(4), Some(" 3 5 1"));
    assert_eq!(nl.lines().nth(6), Some(" 0 0 0 1 1"));

    let dir = tempfile::tempdir().unwrap();
    for (name, options) in [("ascii", WriteOptions::ascii()), ("binary", WriteOptions::binary())] {
        let stub = dir.path().join(name);
        write_nl_files(&m, &stub, &WriteOptions { aux_files: true, ..options }).unwrap();
        let imported = read_nl_file(stub.with_extension("nl")).unwrap();
        let expected = m.resolved_variables();
        for variable in &imported.resolved_variables() {
            let id = m.variable_id(&variable.name).unwrap();
            assert_eq!(variable.domain, expected[id.index()].domain, "{name} {}", variable.name);
        }
    }

    let m = Model::untyped("subset");
    variable!(m, x);
    variable!(m, y);
    constraint!(m, row, x.sin() + y.sin() <= 1.0);
    objective!(m, Min, x.cos());
    assert_eq!(lean(&m).lines().nth(4), Some(" 2 1 1"));
}

#[test]
fn binary_files_follow_the_ampl_layout() {
    let m = Model::untyped("layout");
    variable!(m, x <= 5.0);
    constraint!(m, row, x >= 1.0);
    objective!(m, Min, x);
    let mut bytes = Vec::new();
    write_nl_with(&m, &mut bytes, &WriteOptions::binary()).unwrap();
    let start = bytes.iter().enumerate().filter(|(_, b)| **b == b'\n').nth(9).unwrap().0 + 1;
    let header = std::str::from_utf8(&bytes[..start]).unwrap();
    assert!(header.lines().nth(5).unwrap().starts_with(" 0 0 1 1"), "{header}");

    let bounds = [&b"r2"[..], &1.0_f64.to_le_bytes(), b"b1", &5.0_f64.to_le_bytes()].concat();
    assert!(bytes[start..].windows(bounds.len()).any(|window| window == bounds));

    let swapped = header.replacen("\n 0 0 1 1", "\n 0 0 2 1", 1).into_bytes();
    let swapped = [swapped, bytes[start..].to_vec()].concat();
    assert!(matches!(read_nl(&swapped[..]), Err(oximo_io::IoError::UnsupportedNl { .. })));
}

#[test]
fn linear_parts_are_read_into_one_node() {
    let m = Model::untyped("linear");
    variable!(m, x[i in 0..500]);
    let sum = (0..500).map(|i| f64::from(i + 1) * x[i]).reduce(|a, b| a + b).unwrap();
    m.add_constraint("row", (x[0].sin() + sum.clone()).le(1.0));
    objective!(m, Min, x[1].cos() + sum);

    let imported = read_nl(to_nl_string(&m).unwrap().as_bytes()).unwrap();
    assert!(imported.arena().len() < 520, "{}", imported.arena().len());
    assert_roundtrip(&m, &[(0..500).map(|i| f64::from(i % 5)).collect()]);
}
