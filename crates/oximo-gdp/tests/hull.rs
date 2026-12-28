#![allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    reason = "exact integer truth tables and mathematical branch labels"
)]
use oximo_expr::evaluate;
use oximo_gdp::prelude::*;

fn satisfied(model: &Model, values: &[f64]) -> bool {
    let arena = model.arena();
    model
        .resolved_variables()
        .iter()
        .all(|v| values[v.id.index()] >= v.lb - 1e-8 && values[v.id.index()] <= v.ub + 1e-8)
        && model.constraints().algebraic().iter().all(|r| {
            let value = evaluate(&arena, r.lhs, &values).unwrap();
            value.is_finite() && value >= r.lower - 1e-8 && value <= r.upper + 1e-8
        })
        && model.soc_constraints().iter().all(|cone| {
            let value = |&root| evaluate(&arena, root, &values).unwrap();
            let squares: f64 = cone.terms().iter().map(|root| value(root).powi(2)).sum();
            match cone.head() {
                SocHead::Standard(t) => {
                    let t = value(&t);
                    t >= -1e-8 && squares <= t * t + 1e-8
                }
                SocHead::Rotated(u, v) => {
                    let (u, v) = (value(&u), value(&v));
                    u >= -1e-8 && v >= -1e-8 && squares <= 2.0 * u * v + 1e-8
                }
            }
        })
}

/// Construct the exact integer lift, independently of generated row bodies.
fn lift(model: &Model, report: &GdpReformulationReport, source: &[f64]) -> Vec<f64> {
    lift_with(model, report, source, |_, _| 0.0)
}

/// Integer lift including conic epigraphs at their least feasible values
/// `activation * sign * x'Qx`, with `x'Qx` given per source row.
fn lift_with(
    model: &Model,
    report: &GdpReformulationReport,
    source: &[f64],
    quadratic: impl Fn(DisjunctConstraintId, &[f64]) -> f64,
) -> Vec<f64> {
    let mut values = source.to_vec();
    values.resize(model.num_variables(), 0.0);
    for pattern in &report.hull_patterns {
        let d = &model.gdp().disjunctions[pattern.source.index()];
        values[pattern.weight.index()] = f64::from(d.branches.iter().all(|b| {
            let active = source[model.gdp().booleans[b.index()].binary.index()] == 1.0;
            active == pattern.selected.contains(b)
        }));
    }
    for sum in &report.hull_branch_sums {
        values[sum.weight.index()] = 1.0
            - sum
                .excluded
                .iter()
                .map(|b| source[model.gdp().booleans[b.index()].binary.index()])
                .sum::<f64>();
    }
    let arena = model.arena();
    for _ in 0..3 {
        for epigraph in &report.hull_epigraphs {
            let activation = evaluate(&arena, epigraph.activation, &&values[..]).unwrap();
            let sign = if epigraph.side == BoundSide::Upper { 1.0 } else { -1.0 };
            values[epigraph.generated.index()] =
                activation * sign * quadratic(epigraph.source, source);
        }
        for copy in &report.hull_variables {
            let activation = evaluate(&arena, copy.activation, &&values[..]).unwrap();

            assert_eq!(
                copy.activation_kind.value_with(|v| values.get(v.index()).copied()),
                Some(activation)
            );
            values[copy.generated.index()] =
                activation * (values[copy.source.index()] - copy.reference);
        }
        for unshifted in &report.hull_unshifted {
            let copy =
                report.hull_variables.iter().find(|c| c.generated == unshifted.copy).unwrap();
            let activation = evaluate(&arena, copy.activation, &&values[..]).unwrap();
            values[unshifted.generated.index()] = activation * values[copy.source.index()];
        }
    }
    values
}

#[test]
fn flat_hull_is_affine_and_preserves_integer_feasibility() {
    let model = Model::untyped("flat Hull");

    variable!(model, -5.0 <= x <= 10.0);
    let a = disjunct!(model, a, |d| {
        constraint!(d, 1.0 <= x <= 3.0);
    });
    let b = disjunct!(model, b, |d| {
        constraint!(d, x == -2.0);
    });
    disjunction!(model, [a, b]);

    let report = model.reformulate_gdp(Hull::default()).unwrap();

    assert_eq!(report.hull_variables.len(), 2);
    assert_eq!(report.disjunctions[0].method, GdpMethodKind::Hull);
    assert!(report.rows.iter().all(|r| r.lower_m.is_none() && r.upper_m.is_none()));
    assert!(
        model.constraints().algebraic().iter().all(|r| oximo_expr::extract_linear(
            &model.arena(),
            r.lhs
        )
        .is_some())
    );
    for bits in 0..4 {
        for value in [-5.0, -2.0, 0.0, 1.0, 2.0, 3.0, 10.0] {
            let av = f64::from(bits & 1 != 0);
            let bv = f64::from(bits & 2 != 0);
            let expected = av + bv == 1.0
                && (av == 0.0 || (1.0..=3.0).contains(&value))
                && (bv == 0.0 || value == -2.0);
            assert_eq!(satisfied(&model, &lift(&model, &report, &[value, av, bv])), expected);
        }
    }
}

#[test]
fn hull_preserves_the_domain_and_feasibility_of_a_shifted_square_root() {
    let model = Model::untyped("shifted square root Hull");
    variable!(model, 0.0 <= x <= 2.0);
    let inside = disjunct!(model, inside, |d| {
        constraint!(d, (x - 1.0).square().sqrt() <= 0.5);
    });
    let outside = disjunct!(model, outside, |_d| {});
    disjunction!(model, [inside, outside]);

    let report = model.reformulate_gdp(Hull::default()).unwrap();
    for point in [0.0_f64, 0.5, 1.0, 1.5, 2.0] {
        for selected in [false, true] {
            let source = [point, f64::from(selected), f64::from(!selected)];
            assert_eq!(
                satisfied(&model, &lift(&model, &report, &source)),
                !selected || (point - 1.0).abs() <= 0.5,
                "x={point}, inside={selected}"
            );
        }
    }
}

#[test]
fn nested_and_mixed_hull_preserve_integer_feasibility_in_both_orders() {
    for inner_first in [false, true] {
        for parent_hull in [false, true] {
            for child_hull in [false, true] {
                let model = Model::untyped("nested mixed");

                variable!(model, -2.0 <= x <= 10.0);
                boolean_variable!(model, a);
                boolean_variable!(model, b);
                boolean_variable!(model, c);
                boolean_variable!(model, e);
                disjunct_constraint!(model, a, 1.0 <= x <= 6.0);
                disjunct_constraint!(model, b, x >= 8.0);
                disjunct_constraint!(model, c, x <= 3.0);
                disjunct_constraint!(model, e, x >= 5.0);
                let (outer, inner) = if inner_first {
                    let inner = disjunction!(model, [c, e], parent = a);
                    (disjunction!(model, [a, b]), inner)
                } else {
                    let outer = disjunction!(model, [a, b]);
                    (outer, disjunction!(model, [c, e], parent = a))
                };
                let method = |h| {
                    if h {
                        GdpMethod::from(Hull::default())
                    } else {
                        GdpMethod::from(BigM::default())
                    }
                };

                let report = model
                    .reformulate_gdp(
                        GdpReformulationOptions::new(method(parent_hull))
                            .with_method(inner, method(child_hull)),
                    )
                    .unwrap();

                assert_eq!(
                    report.disjunctions.iter().find(|d| d.source == outer.id()).unwrap().method,
                    if parent_hull { GdpMethodKind::Hull } else { GdpMethodKind::BigM }
                );
                for bits in 0..16 {
                    let av = f64::from(bits & 1 != 0);
                    let bv = f64::from(bits & 2 != 0);
                    let cv = f64::from(bits & 4 != 0);
                    let ev = f64::from(bits & 8 != 0);
                    for x in [-2.0, 0.0, 1.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0] {
                        let expected = av + bv == 1.0
                            && cv + ev == av
                            && (av == 0.0 || (1.0..=6.0).contains(&x))
                            && (bv == 0.0 || x >= 8.0)
                            && (cv == 0.0 || x <= 3.0)
                            && (ev == 0.0 || x >= 5.0);
                        assert_eq!(
                            satisfied(&model, &lift(&model, &report, &[x, av, bv, cv, ev])),
                            expected,
                            "inner_first={inner_first}, parent_hull={parent_hull}, child_hull={child_hull}, bits={bits}, x={x}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn paper_nested_links_use_parent_copies() {
    let model = Model::untyped("paper equation 18");

    variable!(model, 1.0 <= x <= 9.0);
    variable!(model, 1.0 <= z <= 6.0);
    let y1 = disjunct!(model, y1, |d| {
        constraint!(d, 1.0 <= x <= 3.0);
        constraint!(d, 4.0 <= z <= 6.0);
    });
    let y2 = disjunct!(model, y2, |d| {
        constraint!(d, 8.0 <= x <= 9.0);
        constraint!(d, 1.0 <= z <= 2.0);
    });
    let w1 = disjunct!(model, w1, |d| {
        constraint!(d, 1.0 <= x <= 2.0);
        constraint!(d, 5.0 <= z <= 6.0);
    });
    let w2 = disjunct!(model, w2, |d| {
        constraint!(d, 2.0 <= x <= 3.0);
        constraint!(d, 4.0 <= z <= 5.0);
    });
    disjunction!(model, [y1, y2]);
    let child = disjunction!(model, [w1, w2], parent = y1);

    let report = model.reformulate_gdp(Hull::default()).unwrap();

    assert_eq!(report.hull_variables.len(), 8);

    let parent = report
        .hull_variables
        .iter()
        .find(|c| c.source.raw_id() == x.var_id().unwrap() && c.indicator == Some(y1.id()))
        .unwrap()
        .generated;
    let child_vars: Vec<_> = report
        .hull_variables
        .iter()
        .filter(|c| c.source.raw_id() == x.var_id().unwrap() && c.disjunction == Some(child.id()))
        .map(|c| c.generated)
        .collect();
    let rows = model.constraints();
    let arena = model.arena();

    assert!(rows.algebraic().iter().any(|r| {
        if r.lower != 0.0 || r.upper != 0.0 {
            return false;
        }
        let Some(terms) = oximo_expr::extract_linear(&arena, r.lhs) else {
            return false;
        };
        terms.coeffs.contains(&(parent.raw_id(), -1.0))
            && child_vars.iter().all(|v| terms.coeffs.contains(&(v.raw_id(), 1.0)))
            && !terms.coeffs.iter().any(|(v, _)| *v == x.var_id().unwrap())
    }));
}

#[test]
fn nonlinear_perspectives_and_explicit_references_are_exact_at_integer_points() {
    for shifted in [false, true] {
        let model = Model::untyped("nonlinear Hull");

        variable!(model, 1.0 <= x <= 4.0);
        boolean_variable!(model, a);
        if shifted {
            disjunct_constraint!(model, a, x.ln() <= 2.0_f64.ln());
        } else {
            disjunct_constraint!(model, a, x.exp() + x * x <= 3.0_f64.exp() + 9.0);
        }
        let mut options = GdpReformulationOptions::new(Hull::default());
        if shifted {
            options = options.with_hull_reference_coordinate(x, 1.0);
        }

        let report = model.reformulate_gdp(options).unwrap();
        for active in [0.0, 1.0] {
            for value in [1.0, 2.0, 3.0, 4.0] {
                assert_eq!(
                    satisfied(&model, &lift(&model, &report, &[value, active])),
                    active == 0.0 || value <= if shifted { 2.0 } else { 3.0 }
                );
            }
        }
        assert!(
            report.hull_variables.iter().all(|c| c.reference == if shifted { 1.0 } else { 0.0 })
        );
    }
}

#[test]
fn inclusive_enumeration_preserves_simultaneous_selection() {
    let model = Model::untyped("inclusive patterns");

    variable!(model, -2.0 <= x <= 10.0);
    let a = disjunct!(model, a, |d| {
        constraint!(d, x >= 1.0);
    });
    let b = disjunct!(model, b, |d| {
        constraint!(d, x <= 3.0);
    });
    let c = disjunct!(model, c, |d| {
        constraint!(d, x == 2.0);
    });
    disjunction!(model, [a, b, c], AtLeastOne);

    let report = model
        .reformulate_gdp(
            Hull::default()
                .with_inclusive_policy(HullInclusivePolicy::Enumerate { max_patterns: 7 }),
        )
        .unwrap();

    assert_eq!(report.hull_patterns.len(), 7);
    for bits in 0..8 {
        let av = f64::from(bits & 1 != 0);
        let bv = f64::from(bits & 2 != 0);
        let cv = f64::from(bits & 4 != 0);
        for value in [-2.0, 0.0, 1.0, 2.0, 3.0, 10.0] {
            let expected = bits != 0
                && (av == 0.0 || value >= 1.0)
                && (bv == 0.0 || value <= 3.0)
                && (cv == 0.0 || value == 2.0);
            assert_eq!(satisfied(&model, &lift(&model, &report, &[value, av, bv, cv])), expected);
        }
    }
}

#[test]
fn hull_validation_is_atomic_in_place_and_on_copy() {
    for case in 0..5 {
        let model = Model::untyped("invalid Hull");

        let x = if case == 0 {
            model.__var("x").build()
        } else {
            model.__var("x").bounds(1.0, 3.0).build()
        };
        boolean_variable!(model, a);
        boolean_variable!(model, b);
        if case == 1 {
            disjunct_constraint!(model, a, x.ln() <= 1.0);
        } else {
            disjunct_constraint!(model, a, x <= 2.0);
        }
        if case >= 3 {
            disjunction!(model, [a, b], AtLeastOne);
        } else {
            disjunction!(model, [a, b]);
        }
        let method = match case {
            2 => Hull::default().with_epsilon(f64::NAN),
            4 => Hull::default()
                .with_inclusive_policy(HullInclusivePolicy::Enumerate { max_patterns: 2 }),
            _ => Hull::default(),
        };

        let before = (
            model.num_variables(),
            model.num_constraints(),
            model.arena().len(),
            model.to_string(),
        );
        assert!(model.reformulate_gdp(method).is_err());
        assert!(model.to_reformulated_gdp_model(method).is_err());
        assert_eq!(
            before,
            (
                model.num_variables(),
                model.num_constraints(),
                model.arena().len(),
                model.to_string()
            )
        );
        assert!(model.gdp_reformulations().is_empty());
    }
}

#[test]
fn inclusive_ancestor_recombines_nested_selectors_and_copies() {
    for nonlinear in [false, true] {
        for outer_hull in [false, true] {
            let model = Model::untyped("nested inclusive");

            variable!(model, 0.0 <= x <= 6.0);
            boolean_variable!(model, a);
            boolean_variable!(model, b);
            boolean_variable!(model, c);
            boolean_variable!(model, d);
            boolean_variable!(model, e);
            boolean_variable!(model, f);
            disjunct_constraint!(model, a, x >= 1.0);
            disjunct_constraint!(model, b, x <= 5.0);
            if nonlinear {
                disjunct_constraint!(model, c, x.exp() <= 3.0_f64.exp());
            } else {
                disjunct_constraint!(model, c, x <= 3.0);
            }
            disjunct_constraint!(model, d, x >= 2.0);
            disjunct_constraint!(model, e, x <= 4.0);
            disjunct_constraint!(model, f, x >= 3.0);
            let outer = disjunction!(model, [a, b], AtLeastOne);
            disjunction!(model, [c, d], parent = a);
            disjunction!(model, [e, f], parent = b, AtLeastOne);
            let hull = Hull::default()
                .with_inclusive_policy(HullInclusivePolicy::Enumerate { max_patterns: 3 });

            let options = GdpReformulationOptions::new(hull).with_method(
                outer,
                if outer_hull { GdpMethod::from(hull) } else { GdpMethod::from(BigM::default()) },
            );

            let report = model.reformulate_gdp(options).unwrap();
            if outer_hull {
                assert!(
                    report
                        .hull_variables
                        .iter()
                        .any(|copy| matches!(copy.source, ReformulationVarId::Generated(_)))
                );
            }
            for bits in 0..64 {
                let flags: Vec<_> = (0..6).map(|i| f64::from(bits & (1 << i) != 0)).collect();
                let (av, bv, cv, dv, ev, fv) =
                    (flags[0], flags[1], flags[2], flags[3], flags[4], flags[5]);
                for x in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0] {
                    let expected = av + bv >= 1.0
                        && cv + dv == av
                        && ev + fv >= bv
                        && ev <= bv
                        && fv <= bv
                        && (av == 0.0 || x >= 1.0)
                        && (bv == 0.0 || x <= 5.0)
                        && (cv == 0.0 || x <= 3.0)
                        && (dv == 0.0 || x >= 2.0)
                        && (ev == 0.0 || x <= 4.0)
                        && (fv == 0.0 || x >= 3.0);
                    let mut source = vec![x];
                    source.extend(&flags);
                    assert_eq!(
                        satisfied(&model, &lift(&model, &report, &source)),
                        expected,
                        "outer_hull={outer_hull}, nonlinear={nonlinear}, bits={bits}, x={x}"
                    );
                }
            }
        }
    }
}

#[test]
fn nonlinear_fractional_perspective_matches_formula_and_ranges() {
    let model = Model::untyped("fractional perspective");

    variable!(model, -2.0 <= x <= 2.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, 0.5 <= x.exp() + 3.0 * x <= 2.0);

    let epsilon = 0.1;

    let report = model.reformulate_gdp(Hull::default().with_epsilon(epsilon)).unwrap();
    let active_copy =
        report.hull_variables.iter().find(|c| c.indicator == Some(a.id())).unwrap().generated;
    let mut values = vec![0.0; model.num_variables()];
    values[a.binary().var_id().unwrap().index()] = 0.4;
    values[active_copy.index()] = 0.2;
    let s = epsilon + (1.0 - epsilon) * 0.4;
    let expected = s * (0.2_f64 / s).exp() - epsilon * 0.6 + 3.0 * 0.2;
    let rows = model.constraints();
    let arena = model.arena();
    for (&id, bound) in report.rows[0].constraints.iter().zip([0.5, 2.0]) {
        let id = id.algebraic().expect("algebraic row");
        let value = evaluate(&arena, rows.algebraic()[id.index()].lhs, &&values[..]).unwrap();

        assert!((value - (expected - 0.4 * bound)).abs() < 1e-10);
    }
}

#[test]
fn copy_lifecycle_and_unconditional_tightening_remain_atomic() {
    let model = Model::untyped("copy and tight bounds");

    variable!(model, x);
    constraint!(model, -2.0 <= x <= 5.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x <= 1.0);

    let before = (model.num_variables(), model.num_constraints(), model.arena().len());
    let copy = model.to_reformulated_gdp_model(Hull::default()).unwrap();

    assert_eq!(before, (model.num_variables(), model.num_constraints(), model.arena().len()));
    assert!(model.has_unreformulated_gdp());
    assert_eq!(copy.gdp_reformulations()[0].hull_variables.len(), 2);

    let report = model.reformulate_gdp(Hull::default()).unwrap();

    assert!(report.hull_variables.iter().all(|v| v.bounds[0] <= -2.0 && v.bounds[1] >= 5.0));

    let after = (model.num_variables(), model.num_constraints(), model.arena().len());
    assert_eq!(
        model.reformulate_gdp(Hull::default()).unwrap().variables,
        [] as [GeneratedVarId; 0]
    );
    assert_eq!(after, (model.num_variables(), model.num_constraints(), model.arena().len()));
    boolean_variable!(model, fresh);
    logical_constraint!(model, fresh);

    model.reformulate_gdp(Hull::default()).unwrap();

    assert_eq!(model.gdp_reformulations().len(), 2);
}

#[test]
fn deep_exclusive_trees_generate_linear_size_on_a_small_stack() {
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            let model = Model::untyped("deep Hull");

            variable!(model, 0.0 <= x <= 10.0);
            let mut parent = None;
            for level in 0..500 {
                let a = model.add_boolean(format!("a{level}"));
                let b = model.add_boolean(format!("b{level}"));
                a.context().add_constraint("limit", x.le(5.0));
                if let Some(p) = parent {
                    disjunction!(model, [a, b], parent = p);
                } else {
                    disjunction!(model, [a, b]);
                }
                parent = Some(a);
            }

            let report = model.reformulate_gdp(Hull::default()).unwrap();

            assert_eq!(report.hull_variables.len(), 1000);
            assert_eq!(model.num_constraints(), 3500);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn numeric_selectors_preserve_own_ancestor_sibling_and_unrelated_values() {
    let model = Model::untyped("numeric selectors");

    let x = model.__var("x").domain(Domain::Integer).bounds(-1.0, 2.0).build();
    boolean_variable!(model, a);
    boolean_variable!(model, b);
    boolean_variable!(model, c);
    boolean_variable!(model, d);
    boolean_variable!(model, unrelated);
    let body = x.exp()
        + 2.0 * c.binary()
        + 3.0 * a.binary()
        + unrelated.binary().exp()
        + d.binary() * d.binary();
    disjunct_constraint!(model, c, body <= 9.0);
    disjunction!(model, [a, b]);
    disjunction!(model, [c, d], parent = a);

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default())
                .with_hull_reference_coordinate(d.binary(), 0.25)
                .with_hull_reference_coordinate(unrelated.binary(), 0.5),
        )
        .unwrap();

    assert_eq!(model.resolved_variables()[0].domain, Domain::Integer);
    assert!(
        report
            .variables
            .iter()
            .all(|v| model.resolved_variables()[v.index()].domain == Domain::Real)
    );

    for bits in 0..32 {
        let a = f64::from(bits & 1 != 0);
        let b = f64::from(bits & 2 != 0);
        let c = f64::from(bits & 4 != 0);
        let d = f64::from(bits & 8 != 0);
        let unrelated = f64::from(bits & 16 != 0);
        for x in [-1.0_f64, 0.0, 1.0, 2.0] {
            let expected = a + b == 1.0
                && c + d == a
                && (c == 0.0 || x.exp() + 2.0 * c + 3.0 * a + unrelated.exp() + d * d <= 9.0);
            assert_eq!(
                satisfied(&model, &lift(&model, &report, &[x, a, b, c, d, unrelated])),
                expected,
                "bits={bits}, x={x}"
            );
        }
    }
}

#[test]
fn shifted_negative_nonlinear_equalities_are_exact_at_integer_points() {
    let model = Model::untyped("negative equality");

    variable!(model, -2.0 <= x <= 4.0);
    boolean_variable!(model, active);
    disjunct_constraint!(model, active, 2.0 * x - x * x == -3.0);

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinate(x, -1.0),
        )
        .unwrap();

    assert_eq!(report.rows[0].constraints.len(), 1);
    for active in [0.0, 1.0] {
        for x in [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0] {
            assert_eq!(
                satisfied(&model, &lift(&model, &report, &[x, active])),
                active == 0.0 || x == -1.0 || x == 3.0
            );
        }
    }
}

#[test]
fn independent_big_m_trees_retain_hierarchical_estimates_beside_hull() {
    let model = Model::untyped("mixed forest");

    variable!(model, 0.0 <= x <= 10.0);
    boolean_variable!(model, parent);
    boolean_variable!(model, other);
    boolean_variable!(model, child);
    boolean_variable!(model, sibling);
    disjunct_constraint!(model, parent, x <= 4.0);
    disjunct_constraint!(model, child, x <= 1.0);
    disjunct_constraint!(model, sibling, x >= 9.0);
    let outer = disjunction!(model, [parent, other]);
    let inner = disjunction!(model, [child, sibling], parent = parent);
    let left = disjunct!(model, left, |d| {
        constraint!(d, x <= 7.0);
    });
    let right = disjunct!(model, right, |d| {
        constraint!(d, x >= 3.0);
    });
    disjunction!(model, [left, right]);

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default())
                .with_method(outer, BigM::default())
                .with_method(inner, BigM::default()),
        )
        .unwrap();
    let terms = &report.rows[1].hierarchical_m;

    assert_eq!(terms.len(), 2);
    assert_eq!(terms[0].indicator, child.id());
    assert_eq!(terms[1].indicator, parent.id());
    assert!((terms[0].upper.unwrap() - 3.0).abs() < 1e-8);
    assert!((terms[1].upper.unwrap() - 6.0).abs() < 1e-8);
    assert_eq!(report.disjunctions.len(), 3);
}

#[test]
fn nonlinear_parameter_snapshots_and_clone_locks_are_isolated() {
    let model = Model::untyped("Hull parameter snapshot");

    variable!(model, -1.0 <= x <= 2.0);
    param!(model, coefficient = 2.0);
    param!(model, unrelated = 1.0);
    boolean_variable!(model, active);
    disjunct_constraint!(model, active, (coefficient * x).exp() <= 1.0);

    let transformed = model.to_reformulated_gdp_model(Hull::default()).unwrap();
    let id = coefficient.param_id().unwrap();
    coefficient.set_param_value(3.0).unwrap();

    assert_eq!(model.param_value(id), 3.0);
    assert_eq!(transformed.param_value(id), 2.0);
    assert!(transformed.set_param_id(id, 4.0).is_err());
    assert!(transformed.fix_var(VarId(0), 0.0).is_err());

    let generated = transformed.gdp_reformulations()[0].hull_variables[0].generated;
    assert!(transformed.fix_var(generated.raw_id(), 0.0).is_err());

    let clone = transformed.to_reformulated_gdp_model(Hull::default()).unwrap();

    assert!(clone.set_param_id(id, 4.0).is_err());

    clone.set_param_id(unrelated.param_id().unwrap(), 5.0).unwrap();
    assert_eq!(transformed.param_value(unrelated.param_id().unwrap()), 1.0);

    let report = &transformed.gdp_reformulations()[0];
    for active in [0.0, 1.0] {
        for x in [-1.0, 0.0, 1.0, 2.0] {
            assert_eq!(
                satisfied(&transformed, &lift(&transformed, report, &[x, active])),
                active == 0.0 || x <= 0.0
            );
        }
    }
}

#[test]
fn invalid_reference_handles_and_coordinates_do_not_mutate_the_model() {
    let model = Model::untyped("invalid references");

    let foreign = Model::untyped("foreign");

    variable!(model, -1.0 <= x <= 2.0);
    variable!(foreign, z);
    boolean_variable!(model, active);
    disjunct_constraint!(model, active, x.exp() <= 1.0);
    let compound = x + 1.0;

    let before = (model.num_variables(), model.num_constraints(), model.arena().len());

    for options in [
        GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinate(z, 0.0),
        GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinate(compound, 0.0),
        GdpReformulationOptions::new(Hull::default())
            .with_hull_reference_coordinate(x, f64::INFINITY),
        GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinate(x, 1e20),
    ] {
        assert!(model.reformulate_gdp(options.clone()).is_err());
        assert!(model.to_reformulated_gdp_model(options).is_err());
        assert_eq!(before, (model.num_variables(), model.num_constraints(), model.arena().len()));
        assert!(model.gdp_reformulations().is_empty());
    }
}

#[test]
fn standalone_parents_leave_physical_variables_free_when_inactive() {
    let model = Model::untyped("standalone nested on/off Hull");

    variable!(model, 1.0 <= x <= 4.0);
    boolean_variable!(model, parent);
    boolean_variable!(model, child);
    boolean_variable!(model, sibling);
    disjunct_constraint!(model, child, x.ln() <= 2.0_f64.ln());
    disjunct_constraint!(model, sibling, x >= 3.0);
    disjunction!(model, [child, sibling], parent = parent);

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinate(x, 1.0),
        )
        .unwrap();
    for bits in 0..8 {
        let parent = f64::from(bits & 1 != 0);
        let child = f64::from(bits & 2 != 0);
        let sibling = f64::from(bits & 4 != 0);
        for x in [1.0, 2.0, 2.5, 3.0, 4.0] {
            let expected = child + sibling == parent
                && (child == 0.0 || x <= 2.0)
                && (sibling == 0.0 || x >= 3.0);
            assert_eq!(
                satisfied(&model, &lift(&model, &report, &[x, parent, child, sibling])),
                expected
            );
        }
    }
}

#[test]
fn enumeration_uses_zero_references_for_local_descendants() {
    let model = Model::untyped("local references in three levels");

    variable!(model, 0.0 <= x <= 8.0);
    boolean_variable!(model, parent);
    boolean_variable!(model, other);
    boolean_variable!(model, child);
    boolean_variable!(model, sibling);
    boolean_variable!(model, grandchild);
    boolean_variable!(model, grand_sibling);
    disjunct_constraint!(model, child, (x + grandchild.binary()).exp() <= 4.0_f64.exp());
    disjunct_constraint!(model, sibling, x <= 2.0);
    disjunct_constraint!(model, grandchild, x >= 3.0);
    disjunction!(model, [parent, other]);
    disjunction!(model, [child, sibling], parent = parent, AtLeastOne);
    disjunction!(model, [grandchild, grand_sibling], parent = child);

    let options = GdpReformulationOptions::new(
        Hull::default().with_inclusive_policy(HullInclusivePolicy::Enumerate { max_patterns: 3 }),
    )
    .with_hull_reference_coordinate(grandchild.binary(), 0.25)
    .with_hull_reference_coordinate(x, 1.0);

    let report = model.reformulate_gdp(options).unwrap();
    let selector = grandchild.binary().var_id().unwrap();

    assert!(report.hull_variables.iter().any(|v| v.source.raw_id() == selector));
    assert!(
        report
            .hull_variables
            .iter()
            .filter(|v| v.source.raw_id() == selector)
            .all(|v| v.reference == 0.0)
    );
    assert!(
        report
            .hull_variables
            .iter()
            .filter(|v| v.source.raw_id() == VarId(0))
            .all(|v| v.reference == 1.0)
    );

    for bits in 0..64 {
        let parent = f64::from(bits & 1 != 0);
        let other = f64::from(bits & 2 != 0);
        let child = f64::from(bits & 4 != 0);
        let sibling = f64::from(bits & 8 != 0);
        let grandchild = f64::from(bits & 16 != 0);
        let grand_sibling = f64::from(bits & 32 != 0);
        for x in [0.0, 1.0, 2.0, 3.0, 4.0, 8.0] {
            let expected = parent + other == 1.0
                && child <= parent
                && sibling <= parent
                && child + sibling >= parent
                && grandchild + grand_sibling == child
                && (child == 0.0 || x + grandchild <= 4.0)
                && (sibling == 0.0 || x <= 2.0)
                && (grandchild == 0.0 || x >= 3.0);
            assert_eq!(
                satisfied(
                    &model,
                    &lift(
                        &model,
                        &report,
                        &[x, parent, other, child, sibling, grandchild, grand_sibling]
                    )
                ),
                expected,
                "bits={bits}, x={x}"
            );
        }
    }
}

#[test]
fn reference_shifts_must_preserve_small_active_row_bounds_atomically() {
    for side in [BoundSide::Lower, BoundSide::Upper] {
        let model = Model::untyped("row reference cancellation");

        variable!(model, -1e16 <= x <= 1e16);
        boolean_variable!(model, active);
        if side == BoundSide::Lower {
            disjunct_constraint!(model, active, x >= 1.0);
        } else {
            disjunct_constraint!(model, active, x <= -1.0);
        }
        let reference = if side == BoundSide::Lower { 1e16 } else { -1e16 };

        let options = GdpReformulationOptions::new(Hull::default())
            .with_hull_reference_coordinate(x, reference);

        let before = (
            model.num_variables(),
            model.num_constraints(),
            model.arena().len(),
            model.to_string(),
        );
        for result in [
            model.reformulate_gdp(options.clone()).map(|_| ()),
            model.to_reformulated_gdp_model(options).map(|_| ()),
        ] {
            assert!(
                matches!(result, Err(GdpError::HullRowPrecisionLoss { side: actual, .. }) if actual == side)
            );
            assert_eq!(
                before,
                (
                    model.num_variables(),
                    model.num_constraints(),
                    model.arena().len(),
                    model.to_string()
                )
            );
            assert!(model.gdp_reformulations().is_empty());
        }
    }
}

#[test]
fn rounded_reference_products_are_rejected_atomically_on_both_sides_and_equalities() {
    for (coefficient, reference) in [
        (1e16, 1.0 + f64::EPSILON),
        (-1e16, 1.0 + f64::EPSILON),
        (1e16, -(1.0 + f64::EPSILON)),
        (-1e16, -(1.0 + f64::EPSILON)),
    ] {
        for scope in 0..3 {
            for kind in 0..3 {
                let model = Model::untyped("rounded reference product");

                variable!(model, -2.0 <= x <= 2.0);
                boolean_variable!(model, active);
                let side = match kind {
                    0 => {
                        disjunct_constraint!(model, active, capacity, coefficient * x <= 2.0);
                        BoundSide::Upper
                    }
                    1 => {
                        disjunct_constraint!(model, active, capacity, coefficient * x >= 2.0);
                        BoundSide::Lower
                    }
                    _ => {
                        disjunct_constraint!(model, active, capacity, coefficient * x == 2.0);
                        BoundSide::Lower
                    }
                };
                match scope {
                    1 => {
                        boolean_variable!(model, other);
                        disjunction!(model, [active, other]);
                    }
                    2 => {
                        boolean_variable!(model, other);
                        disjunction!(model, [active, other], AtLeastOne);
                    }
                    _ => {}
                }
                let hull = Hull::default()
                    .with_inclusive_policy(HullInclusivePolicy::Enumerate { max_patterns: 3 });

                let options =
                    GdpReformulationOptions::new(hull).with_hull_reference_coordinate(x, reference);

                let before = (
                    model.num_variables(),
                    model.num_constraints(),
                    model.arena().len(),
                    model.to_string(),
                );
                for result in [
                    model.plan_gdp(options.clone()).map(|_| ()),
                    model.reformulate_gdp(options.clone()).map(|_| ()),
                    model.to_reformulated_gdp_model(options).map(|_| ()),
                ] {
                    let Err(GdpError::HullRowPrecisionLoss {
                        constraint,
                        side: actual,
                        error,
                        tolerance,
                    }) = result
                    else {
                        panic!(
                            "expected reference product precision loss: {result:?}; coefficient={coefficient}, reference={reference}, scope={scope}, kind={kind}"
                        );
                    };
                    assert!(constraint.contains("capacity"));
                    assert_eq!(actual, side);
                    assert!((error - (1e16 * f64::EPSILON - 2.0)).abs() < 1e-12);
                    assert_eq!(tolerance, 2e-9);
                    assert_eq!(
                        before,
                        (
                            model.num_variables(),
                            model.num_constraints(),
                            model.arena().len(),
                            model.to_string(),
                        )
                    );
                    assert!(model.gdp_reformulations().is_empty());
                    assert!(model.has_unreformulated_gdp());
                }
                // An exactly representable product should still reformulate successfully.
                model
                    .reformulate_gdp(
                        GdpReformulationOptions::new(hull)
                            .with_hull_reference_coordinate(x, reference.signum()),
                    )
                    .unwrap();
            }
        }
    }
}

#[test]
fn row_recovery_checks_equalities_ranges_constants_and_negative_coefficients() {
    for kind in 0..4 {
        let model = Model::untyped("reference recovery variants");

        variable!(model, -1e16 <= x <= 1e16);
        boolean_variable!(model, active);
        let side = match kind {
            0 => {
                disjunct_constraint!(model, active, x == 1.0);
                BoundSide::Lower
            }
            1 => {
                disjunct_constraint!(model, active, 0.5 <= x <= 1.0);
                BoundSide::Lower
            }
            2 => {
                disjunct_constraint!(model, active, -x <= -1.0);
                BoundSide::Upper
            }
            _ => {
                disjunct_constraint!(model, active, x + 0.25 >= 1.25);
                BoundSide::Lower
            }
        };

        let options =
            GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinate(x, 1e16);

        let before = (model.num_variables(), model.num_constraints(), model.arena().len());
        assert!(matches!(model.reformulate_gdp(options),
            Err(GdpError::HullRowPrecisionLoss { side: actual, .. }) if actual == side));
        assert_eq!(before, (model.num_variables(), model.num_constraints(), model.arena().len()));
        assert!(model.gdp_reformulations().is_empty());
    }
}

#[test]
fn row_recovery_rejects_lost_nonlinear_corrections_and_accepts_a_safe_shift() {
    let model = Model::untyped("large nonlinear perspective correction");

    variable!(model, -100.0 <= x <= 0.0);
    boolean_variable!(model, active);
    disjunct_constraint!(model, active, 1e22 * x.exp() >= 1.0);

    let before = (model.num_variables(), model.num_constraints(), model.arena().len());
    assert!(matches!(
        model.reformulate_gdp(Hull::default()),
        Err(GdpError::HullRowPrecisionLoss { side: BoundSide::Lower, .. })
    ));
    assert_eq!(before, (model.num_variables(), model.num_constraints(), model.arena().len()));

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinate(x, -50.0),
        )
        .unwrap();
    for active in [0.0, 1.0] {
        for x in [-100.0_f64, -60.0, -50.0, -40.0, 0.0] {
            assert_eq!(
                satisfied(&model, &lift(&model, &report, &[x, active])),
                active == 0.0 || 1e22 * x.exp() >= 1.0
            );
        }
    }
}

#[test]
fn row_recovery_preserves_representable_and_cancelling_reference_offsets() {
    let model = Model::untyped("representable bound");

    variable!(model, -1e16 <= x <= 1e16);
    boolean_variable!(model, active);
    disjunct_constraint!(model, active, x >= 2.0);

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinate(x, 1e16),
        )
        .unwrap();
    for active in [0.0, 1.0] {
        for x in [-2.0, 0.0, 2.0, 4.0] {
            assert_eq!(
                satisfied(&model, &lift(&model, &report, &[x, active])),
                active == 0.0 || x >= 2.0
            );
        }
    }
    // Large offsets cancel exactly.
    let model = Model::untyped("cancelling offsets");

    variable!(model, -1e16 <= x <= 1e16);
    variable!(model, -2.0 <= z <= 2.0);
    boolean_variable!(model, active);
    disjunct_constraint!(model, active, x + z >= 1.0);
    model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default())
                .with_hull_reference_coordinate(x, 1e16)
                .with_hull_reference_coordinate(z, 1.0),
        )
        .unwrap();

    let model = Model::untyped("fractional offset");

    variable!(model, -1.0 <= x <= 2.0);
    boolean_variable!(model, active);
    disjunct_constraint!(model, active, 0.3 * x == 0.0);

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinate(x, 0.1),
        )
        .unwrap();

    assert!(satisfied(&model, &lift(&model, &report, &[0.0, 1.0])));
    assert!(!satisfied(&model, &lift(&model, &report, &[1.0, 1.0])));
}

#[test]
fn nonlinear_local_rows_survive_exclusive_and_inclusive_ancestors_with_shifted_coordinates() {
    let model = Model::untyped("typed local row scopes");

    variable!(model, -1.0 <= x <= 3.0);
    boolean_variable!(model, grandparent);
    boolean_variable!(model, other);
    boolean_variable!(model, parent);
    boolean_variable!(model, sibling);
    boolean_variable!(model, child);
    boolean_variable!(model, grand_sibling);
    disjunction!(model, [grandparent, other]);
    disjunction!(model, [parent, sibling], parent = grandparent, AtLeastOne);
    disjunction!(model, [child, grand_sibling], parent = parent);
    disjunct_constraint!(model, parent, x >= -0.5);
    disjunct_constraint!(model, child, x * x <= 1.0);
    disjunct_constraint!(model, grand_sibling, x >= 1.0);
    disjunct_constraint!(model, sibling, x >= 2.0);
    let hull = Hull::default()
        .with_epsilon(0.1)
        .with_quadratic(HullQuadratic::Perspective)
        .with_inclusive_policy(HullInclusivePolicy::Enumerate { max_patterns: 3 });

    let report = model
        .reformulate_gdp(GdpReformulationOptions::new(hull).with_hull_reference_coordinate(x, 0.25))
        .unwrap();
    for bits in 0..64 {
        let decisions: Vec<_> = (0..6).map(|i| f64::from(bits & (1 << i) != 0)).collect();
        let [grandparent, other, parent, sibling, child, grand_sibling] = decisions[..] else {
            unreachable!()
        };
        for x_value in [-1.0, 0.0, 0.5, 1.0, 2.0, 3.0] {
            let expected = grandparent + other == 1.0
                && parent <= grandparent
                && sibling <= grandparent
                && parent + sibling >= grandparent
                && child + grand_sibling == parent
                && (parent == 0.0 || x_value >= -0.5)
                && (child == 0.0 || x_value * x_value <= 1.0)
                && (grand_sibling == 0.0 || x_value >= 1.0)
                && (sibling == 0.0 || x_value >= 2.0);
            let source: Vec<_> =
                std::iter::once(x_value).chain(decisions.iter().copied()).collect();
            assert_eq!(
                satisfied(&model, &lift(&model, &report, &source)),
                expected,
                "bits={bits}, x={x_value}"
            );
        }
    }
}

#[test]
fn wide_flat_group_combines_unused_copies_and_has_no_affine_rewrite_nodes() {
    let model = Model::untyped("wide sparse support");

    variable!(model, -2.0 <= x <= 4.0);
    let branches: Vec<_> = (0..1000).map(|i| model.add_boolean(format!("b{i}"))).collect();
    branches[0].context().add_constraint("limit", x.le(2.0));
    disjunction!(model, branches.clone());
    let before_nodes = model.arena().len();

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinate(x, 1.0),
        )
        .unwrap();

    assert_eq!(report.hull_variables.len(), 2);
    assert_eq!(model.num_constraints(), 7);

    // Only the two shared report activation expressions enter the private arena.
    assert_eq!(report.planning.private_expression_nodes, before_nodes + 2);
    assert!(report.hull_patterns.is_empty());
    for selected in [0, 1, 999] {
        for value in [-2.0, 1.0, 2.0, 3.0, 4.0] {
            let mut source = vec![0.0; 1001];
            source[0] = value;
            source[branches[selected].binary().var_id().unwrap().index()] = 1.0;
            assert_eq!(
                satisfied(&model, &lift(&model, &report, &source)),
                selected != 0 || value <= 2.0
            );
        }
    }
}

#[test]
fn unused_activation_weights_are_shared_by_coordinates_with_the_same_support() {
    let model = Model::untyped("shared unused activation");

    variable!(model, -2.0 <= x <= 4.0);
    variable!(model, -3.0 <= y <= 5.0);
    let branches: Vec<_> = (0..5).map(|i| model.add_boolean(format!("b{i}"))).collect();
    branches[0].context().add_constraint("sum", (x + y).le(3.0));
    branches[1].context().add_constraint("difference", (x - y).ge(1.0));
    disjunction!(model, branches.clone());

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default())
                .with_hull_reference_coordinates([(x, 1.0), (y, -0.5)]),
        )
        .unwrap();

    assert_eq!(report.hull_variables.len(), 6);
    assert_eq!(report.hull_branch_sums.len(), 1);
    for copy in &report.hull_variables {
        for other in &report.hull_variables {
            if copy.activation_kind == other.activation_kind {
                assert_eq!(copy.activation, other.activation);
            }
        }
    }
    let sum = &report.hull_branch_sums[0];
    assert_eq!(sum.excluded, [branches[0].id(), branches[1].id()]);
    assert_eq!(
        report
            .hull_variables
            .iter()
            .filter(|c| matches!(c.activation_kind,
            GdpHullActivation::BranchSum { weight, .. } if weight == sum.weight))
            .count(),
        2
    );
    for selected in 0..5 {
        for xv in [-2.0, 0.0, 4.0] {
            for yv in [-3.0, 0.0, 5.0] {
                let mut source = vec![0.0; 7];
                source[0] = xv;
                source[1] = yv;
                source[branches[selected].binary().var_id().unwrap().index()] = 1.0;
                let expected = match selected {
                    0 => xv + yv <= 3.0,
                    1 => xv - yv >= 1.0,
                    _ => true,
                };
                assert_eq!(satisfied(&model, &lift(&model, &report, &source)), expected);
            }
        }
    }
}

#[test]
fn nonlinear_sparse_group_keeps_shifted_perspectives_and_combined_unused_bounds() {
    let model = Model::untyped("sparse log Hull");

    variable!(model, 1.0 <= x <= 4.0);
    let branches: Vec<_> = (0..4).map(|i| model.add_boolean(format!("b{i}"))).collect();
    branches[0].context().add_constraint("log limit", x.ln().le(3.0_f64.ln()));
    disjunction!(model, branches.clone());

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinate(x, 1.0),
        )
        .unwrap();

    assert_eq!(report.hull_variables.len(), 2);
    for selected in 0..4 {
        for value in [1.0, 2.0, 3.0, 4.0] {
            let mut source = vec![0.0; 5];
            source[0] = value;
            source[branches[selected].binary().var_id().unwrap().index()] = 1.0;
            assert_eq!(
                satisfied(&model, &lift(&model, &report, &source)),
                selected != 0 || value <= 3.0
            );
        }
    }
}

#[test]
fn active_selector_substitution_preserves_small_constants_and_ancestor_offsets() {
    for nested in [false, true] {
        for nonlinear in [false, true] {
            for mixed in [false, true] {
                let model = Model::untyped("selector cancellation before Hull");

                variable!(model, -2.0 <= x <= 2.0);
                boolean_variable!(model, active);
                boolean_variable!(model, other);
                boolean_variable!(model, child);
                boolean_variable!(model, sibling);
                let owner = if nested { child } else { active };
                let selector = active.binary();
                if nonlinear {
                    disjunct_constraint!(model, owner, x * x + 1e16 * selector - 1.0 <= 1e16);
                } else {
                    disjunct_constraint!(model, owner, x + 1e16 * selector + 1.0 <= 1e16);
                }
                disjunction!(model, [active, other]);
                let mut options = GdpReformulationOptions::new(
                    Hull::default().with_quadratic(HullQuadratic::Perspective),
                );
                if nested {
                    let inner = disjunction!(model, [child, sibling], parent = active);
                    if mixed {
                        options = options.with_method(inner, BigM::default());
                    }
                    // Own and ancestor selectors cancel each other; the unit
                    // constant must survive regardless of their summation order.
                    disjunct_constraint!(
                        model,
                        child,
                        x + 1e16 * child.binary() - 1e16 * active.binary() + 1.0 <= 0.0
                    );
                }

                let report = model.reformulate_gdp(options).unwrap();
                for selected in 0..3 {
                    if !nested && selected == 2 {
                        continue;
                    }
                    let (av, bv, cv, sv) = match selected {
                        0 => (0.0, 1.0, 0.0, 0.0),
                        1 => (1.0, 0.0, f64::from(nested), 0.0),
                        _ => (1.0, 0.0, 0.0, 1.0),
                    };
                    for value in [-2.0, -1.0, 0.0, 1.0, 2.0] {
                        let enforce = if nested { cv == 1.0 } else { av == 1.0 };
                        let expected = !enforce
                            || (if nonlinear { value * value <= 1.0 } else { value <= -1.0 })
                                && (!nested || value <= -1.0);
                        assert_eq!(
                            satisfied(&model, &lift(&model, &report, &[value, av, bv, cv, sv])),
                            expected,
                            "nested={nested}, nonlinear={nonlinear}, mixed={mixed}, selected={selected}, x={value}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn zero_bound_mass_balances_allow_source_scaled_roundoff() {
    for scale in [1e-12, 1.0, 1e6] {
        for references in [[0.0, 0.0], [0.1, 0.1], [0.1, 0.2], [1.0, 2.0]] {
            for nested in [false, true] {
                let model = Model::untyped("shifted mass balance");

                variable!(model, -1.0 <= x <= 1.0);
                variable!(model, -1.0 <= z <= 1.0);
                boolean_variable!(model, active);
                boolean_variable!(model, other);
                boolean_variable!(model, child);
                boolean_variable!(model, sibling);
                let owner = if nested { child } else { active };
                disjunct_constraint!(model, owner, scale * x + scale * z == 0.0);
                disjunction!(model, [active, other], AtLeastOne);
                if nested {
                    disjunction!(model, [child, sibling], parent = active);
                }

                let report = model
                    .reformulate_gdp(
                        GdpReformulationOptions::new(Hull::default().with_inclusive_policy(
                            HullInclusivePolicy::Enumerate { max_patterns: 3 },
                        ))
                        .with_hull_reference_coordinates([(x, references[0]), (z, references[1])]),
                    )
                    .unwrap();
                for value in [-1.0, -0.25, 0.0, 0.5, 1.0] {
                    assert!(satisfied(
                        &model,
                        &lift(&model, &report, &[value, -value, 1.0, 0.0, f64::from(nested), 0.0])
                    ));
                }
            }
        }
    }
}

#[test]
fn homogeneous_quadratic_rows_reject_lost_precision() {
    for (quadratic, equality) in [
        (HullQuadratic::Homogeneous, true),
        (HullQuadratic::Conic(HullConeForm::Explicit), true),
        (HullQuadratic::Conic(HullConeForm::Explicit), false),
    ] {
        let model = Model::untyped("lost unit in quadratic row");
        variable!(model, -1e16 <= x <= 1e16);
        variable!(model, -2.0 <= z <= 2.0);
        variable!(model, -2.0 <= w <= 2.0);
        boolean_variable!(model, active);
        if equality {
            disjunct_constraint!(model, active, x + z + w * w == 0.0);
        } else {
            disjunct_constraint!(model, active, x + z - w * w <= 0.0);
        }

        let hull = Hull::default().with_quadratic(quadratic);
        let options = GdpReformulationOptions::new(hull)
            .with_hull_reference_coordinates([(x, 1e16), (z, 1.0)]);
        let before = (model.num_variables(), model.num_constraints(), model.arena().len());
        let result = model.reformulate_gdp(options);
        assert!(
            matches!(result, Err(GdpError::HullRowPrecisionLoss { .. })),
            "{quadratic:?} equality={equality}"
        );
        assert_eq!(before, (model.num_variables(), model.num_constraints(), model.arena().len()));
    }
}

#[test]
fn zero_bound_roundoff_allowance_does_not_scale_with_references() {
    let model = Model::untyped("lost unit in zero-bound equation");

    variable!(model, -1e16 <= x <= 1e16);
    variable!(model, -2.0 <= z <= 2.0);
    boolean_variable!(model, active);
    disjunct_constraint!(model, active, x + z == 0.0);

    let options = GdpReformulationOptions::new(Hull::default())
        .with_hull_reference_coordinates([(x, 1e16), (z, 1.0)]);

    let before = (model.num_variables(), model.num_constraints(), model.arena().len());
    assert!(matches!(model.reformulate_gdp(options), Err(GdpError::HullRowPrecisionLoss { .. })));
    assert_eq!(before, (model.num_variables(), model.num_constraints(), model.arena().len()));
}

#[test]
fn distinct_sparse_coordinates_use_two_copies_each_with_bulk_references() {
    let model = Model::untyped("inverted support incidence");

    let coordinates: Vec<_> =
        (0..1000).map(|i| model.__var(format!("x{i}")).bounds(-2.0, 2.0).build()).collect();
    let branches: Vec<_> = (0..1000).map(|i| model.add_boolean(format!("b{i}"))).collect();
    for (x, branch) in coordinates.iter().zip(&branches) {
        branch.context().add_constraint("limit", x.le(1.0));
    }
    disjunction!(model, branches.clone());

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default())
                .with_hull_reference_coordinates(coordinates.iter().map(|x| (x, 0.25))),
        )
        .unwrap();

    assert_eq!(report.hull_variables.len(), 2000);
    assert_eq!(model.num_constraints(), 6001);
    assert!(report.hull_branch_sums.is_empty());

    // Each selected branch constrains only its own coordinate.
    // All others can use their common unused box.
    for selected in [0, 499, 999] {
        for value in [1.0, 2.0] {
            let mut source = vec![2.0; 2000];
            source[1000..].fill(0.0);
            source[selected] = value;
            source[1000 + selected] = 1.0;
            assert_eq!(satisfied(&model, &lift(&model, &report, &source)), value <= 1.0);
        }
    }
}

#[test]
fn nonzero_bound_recovery_keeps_relative_precision_with_large_source_coefficients() {
    let model = Model::untyped("nonzero scaled bound recovery");

    variable!(model, -1e16 <= x <= 1e16);
    boolean_variable!(model, active);
    disjunct_constraint!(model, active, 1e16 * x >= 1.0);

    let options =
        GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinate(x, 1e16);
    assert!(matches!(
        model.reformulate_gdp(options),
        Err(GdpError::HullRowPrecisionLoss { side: BoundSide::Lower, .. })
    ));
}

#[test]
fn shared_nonlinear_source_preparation_keeps_each_bound_and_parameter_snapshot() {
    let model = Model::untyped("cached selector substitution");

    variable!(model, -2.0 <= x <= 2.0);
    param!(model, factor = 1.0);
    boolean_variable!(model, active);
    let body = factor * x * x + 1e16 * active.binary() - 1.0;
    disjunct_constraint!(model, active, first, &body <= 1e16);
    disjunct_constraint!(model, active, second, body <= 1e16 + 2.0);
    let hull = Hull::default().with_quadratic(HullQuadratic::Perspective);
    model.plan_gdp(hull).unwrap();
    factor.set_param_value(2.0).unwrap();

    let report = model.reformulate_gdp(hull).unwrap();

    assert_eq!(report.rows.len(), 2);
    let values = lift(&model, &report, &[1.0, 1.0]);
    let arena = model.arena();
    for (source, expected) in report.rows.iter().zip([false, true]) {
        assert_eq!(
            source.constraints.iter().all(|id| {
                let rows = model.constraints();
                let row = &rows.algebraic()[id.algebraic().expect("algebraic row").index()];
                let value = evaluate(&arena, row.lhs, &&values[..]).unwrap();
                value >= row.lower - 1e-8 && value <= row.upper + 1e-8
            }),
            expected
        );
    }
}

#[test]
fn nonlinear_selector_terms_that_become_constant_share_compensated_substitution() {
    for nested in [false, true] {
        let model = Model::untyped("linearized selector cancellation");

        variable!(model, -2.0 <= x <= 2.0);
        boolean_variable!(model, active);
        boolean_variable!(model, other);
        boolean_variable!(model, child);
        boolean_variable!(model, sibling);
        let owner = if nested { child } else { active };
        disjunct_constraint!(
            model,
            owner,
            x + 1e16 * owner.binary() + 1.0 - 1e16 * active.binary() * active.binary() == 0.0
        );
        disjunction!(model, [active, other]);
        if nested {
            disjunction!(model, [child, sibling], parent = active);
        }

        let report = model
            .reformulate_gdp(
                GdpReformulationOptions::new(Hull::default())
                    .with_hull_reference_coordinate(x, 0.2),
            )
            .unwrap();
        for value in [-2.0, -1.0, 0.0, 1.0, 2.0] {
            assert_eq!(
                satisfied(
                    &model,
                    &lift(&model, &report, &[value, 1.0, 0.0, f64::from(nested), 0.0])
                ),
                value == -1.0
            );
            assert!(satisfied(&model, &lift(&model, &report, &[value, 0.0, 1.0, 0.0, 0.0])));
        }
    }
}

#[test]
fn reused_affine_scratch_preserves_cancellation_and_changing_row_supports() {
    let model = Model::untyped("normalization scratch reuse");

    variable!(model, -2.0 <= x <= 2.0);
    variable!(model, -2.0 <= z <= 2.0);
    variable!(model, -2.0 <= w <= 2.0);
    boolean_variable!(model, active);

    // At these references, the guard coefficient cancels to zero.
    disjunct_constraint!(model, active, x + z == 1.0);
    disjunct_constraint!(model, active, w >= -0.5);
    disjunct_constraint!(model, active, 2.0 * z - x <= 1.0);

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(Hull::default()).with_hull_reference_coordinates([
                (x, 0.25),
                (z, 0.75),
                (w, -0.5),
            ]),
        )
        .unwrap();
    for active in [0.0, 1.0] {
        for x in [-1.0, 0.25, 1.0, 1.5] {
            for z in [-0.5, 0.0, 0.75, 2.0] {
                for w in [-1.0, -0.5, 1.0] {
                    assert_eq!(
                        satisfied(&model, &lift(&model, &report, &[x, z, w, active])),
                        active == 0.0 || (x + z == 1.0 && w >= -0.5 && 2.0 * z - x <= 1.0),
                    );
                }
            }
        }
    }
}

#[test]
fn incremental_hull_distinguishes_historical_copies_from_later_source_variables() {
    let model = Model::untyped("incremental Hull provenance");

    variable!(model, 0.0 <= x <= 4.0);
    boolean_variable!(model, first);
    boolean_variable!(model, second);
    disjunct_constraint!(model, first, x <= 1.0);
    disjunct_constraint!(model, second, x >= 2.0);
    disjunction!(model, [first, second]);
    let initial = model.reformulate_gdp(Hull::default()).unwrap();
    let historical = initial.hull_variables[0].generated;
    let copy = model.variable_handle(historical.raw_id());

    variable!(model, 0.0 <= later <= 3.0);
    boolean_variable!(model, low);
    boolean_variable!(model, high);
    disjunct_constraint!(model, low, copy + later <= 2.0);
    disjunct_constraint!(model, high, copy + later >= 1.0);
    disjunction!(model, [low, high]);
    let next = model.reformulate_gdp(Hull::default()).unwrap();

    assert!(
        next.hull_variables
            .iter()
            .any(|mapping| mapping.source == ReformulationVarId::Generated(historical))
    );
    assert!(
        next.hull_variables
            .iter()
            .any(|mapping| mapping.source == ReformulationVarId::Source(later.var_id().unwrap()))
    );
}

fn quadratic_rows(model: &Model, report: &GdpReformulationReport) -> Vec<oximo_expr::ExprId> {
    let rows = model.constraints();
    report
        .rows
        .iter()
        .flat_map(|r| r.constraints.iter().filter_map(|c| c.algebraic()))
        .map(|id| rows.algebraic()[id.index()].lhs)
        .collect()
}

#[test]
fn homogeneous_quadratic_hull_is_exact_at_integer_points_without_division() {
    for reference in [None, Some(1.5)] {
        let model = Model::untyped("homogeneous quadratic Hull");

        variable!(model, -2.0 <= x <= 3.0);
        variable!(model, -1.0 <= w <= 4.0);
        boolean_variable!(model, a);
        disjunct_constraint!(model, a, -1.0 <= x * x - 2.0 * x * w + 0.5 * w + 1.0 <= 3.0);
        disjunct_constraint!(model, a, x * w == 2.0);

        let mut options = GdpReformulationOptions::new(
            Hull::default().with_quadratic(HullQuadratic::Homogeneous),
        );
        if let Some(r) = reference {
            options = options.with_hull_reference_coordinate(x, r);
        }
        let report = model.reformulate_gdp(options).unwrap();

        let arena = model.arena();
        for root in quadratic_rows(&model, &report) {
            assert!(oximo_expr::extract_quadratic(&arena, root).is_some());
        }
        drop(arena);

        let h = |x: f64, w: f64| x * x - 2.0 * x * w + 0.5 * w + 1.0;
        let grid = [-2.0, -1.0, 0.5, 1.0, 2.0, 3.0]
            .into_iter()
            .flat_map(|x| [-1.0, 0.0, 1.0, 2.0, 4.0].map(|w| (x, w)));

        // Points on `x*w = 2` that violate only the lb or ub.
        let (below, above) = ((0.75, 8.0 / 3.0), (3.0, 2.0 / 3.0));
        assert!(h(below.0, below.1) < -1.0 && h(above.0, above.1) > 3.0);
        for active in [0.0, 1.0] {
            for (x, w) in grid.clone().chain([below, above]) {
                let feasible = (-1.0..=3.0).contains(&h(x, w)) && (x * w - 2.0).abs() <= 1e-12;
                assert_eq!(
                    satisfied(&model, &lift(&model, &report, &[x, w, active])),
                    active == 0.0 || feasible,
                    "x={x} w={w} active={active} reference={reference:?}"
                );
            }
        }
    }
}

#[test]
fn homogeneous_quadratic_hull_expands_shifted_rows_at_the_reference() {
    let a = 12_345_678.9_f64;
    let c = a * a;
    let model = Model::untyped("shifted homogeneous row");

    variable!(model, a - 2.0 <= x <= a + 2.0);
    boolean_variable!(model, active);
    disjunct_constraint!(model, active, x * x - 2.0 * a * x + c <= 1.0);

    let hull = Hull::default().with_quadratic(HullQuadratic::Homogeneous);
    let options = GdpReformulationOptions::new(hull).with_hull_reference_coordinate(x, a);
    let report = model.reformulate_gdp(options).unwrap();
    let [row] = quadratic_rows(&model, &report)[..] else { panic!("one row") };

    let values = lift(&model, &report, &[a, 1.0]);
    let value = evaluate(&model.arena(), row, &&values[..]).unwrap();
    let exact = -a.mul_add(a, -c) - 1.0;
    assert!((value - exact).abs() <= 1e-12, "{value} vs {exact}");
}

#[test]
fn homogeneous_quadratic_hull_accepts_square_coefficients_above_half_the_float_range() {
    let q = 1e308;
    assert!(q > f64::MAX / 2.0);
    let model = Model::untyped("large square coefficient");

    variable!(model, -1.0 <= x <= 1.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, q * x * x <= q);

    let hull = Hull::default().with_quadratic(HullQuadratic::Homogeneous);
    let report = model.reformulate_gdp(GdpReformulationOptions::new(hull)).unwrap();
    for active in [0.0, 1.0] {
        for x in [-1.0, 0.0, 1.0] {
            assert!(satisfied(&model, &lift(&model, &report, &[x, active])), "x={x}");
        }
    }
}

#[test]
fn homogeneous_quadratic_hull_scales_references_whose_square_overflows() {
    let (q, r) = (1e-300, 1e200);
    let model = Model::untyped("large reference");

    variable!(model, 0.0 <= x <= 2.0 * r);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, q * x * x <= 4e100);

    let hull = Hull::default().with_quadratic(HullQuadratic::Homogeneous);
    let options = GdpReformulationOptions::new(hull).with_hull_reference_coordinate(x, r);
    let report = model.reformulate_gdp(options).unwrap();
    for active in [0.0, 1.0] {
        for x in [0.0, r, 2.0 * r] {
            assert!(satisfied(&model, &lift(&model, &report, &[x, active])), "x={x}");
        }
    }
}

#[test]
fn homogeneous_quadratic_hull_matches_the_unregularized_formula_at_fractional_points() {
    let model = Model::untyped("fractional homogeneous quadratic");

    variable!(model, -2.0 <= x <= 2.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x * x + 3.0 * x <= 2.0);

    let reference = 0.5;
    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(
                Hull::default().with_quadratic(HullQuadratic::Homogeneous),
            )
            .with_hull_reference_coordinate(x, reference),
        )
        .unwrap();
    let copy =
        report.hull_variables.iter().find(|c| c.indicator == Some(a.id())).unwrap().generated;

    let (y, z) = (0.4, 0.2);
    let mut values = vec![0.0; model.num_variables()];
    values[a.binary().var_id().unwrap().index()] = y;
    values[copy.index()] = z;

    // y^2 * (h(z / y + r) - 2), h(x) = x^2 + 3x.
    let x = z / y + reference;
    let expected = y * y * (x * x + 3.0 * x - 2.0);
    let rows = model.constraints();
    let arena = model.arena();
    let &[id] = &report.rows[0].constraints[..] else { panic!("one side") };
    let id = id.algebraic().expect("algebraic row");
    let value = evaluate(&arena, rows.algebraic()[id.index()].lhs, &&values[..]).unwrap();
    assert!((value - expected).abs() < 1e-12, "{value} vs {expected}");
}

#[test]
fn homogeneous_quadratic_hull_keeps_perspectives_for_other_nonlinear_rows() {
    let model = Model::untyped("mixed nonlinear Hull");

    variable!(model, 1.0 <= x <= 4.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x.exp() + x * x <= 3.0_f64.exp() + 9.0);

    let report =
        model.reformulate_gdp(Hull::default().with_quadratic(HullQuadratic::Homogeneous)).unwrap();
    let arena = model.arena();
    for root in quadratic_rows(&model, &report) {
        assert!(oximo_expr::extract_quadratic(&arena, root).is_none());
    }
    drop(arena);
    for active in [0.0, 1.0] {
        for value in [1.0, 2.0, 3.0, 4.0] {
            assert_eq!(
                satisfied(&model, &lift(&model, &report, &[value, active])),
                active == 0.0 || value <= 3.0
            );
        }
    }
}

fn conic() -> Hull {
    Hull::default().with_quadratic(HullQuadratic::Conic(HullConeForm::Explicit))
}

#[test]
fn conic_quadratic_hull_is_exact_at_integer_points_on_convex_sides() {
    let cases = [
        (f64::NEG_INFINITY, 4.0, 1.0, vec![BoundSide::Upper]),
        (1.0, 4.0, 1.0, vec![BoundSide::Upper]),
        (-4.0, f64::INFINITY, -1.0, vec![BoundSide::Lower]),
        (2.0, 2.0, 1.0, vec![]),
    ];
    for (lower, upper, scale, expected) in cases {
        for (reference, explicit) in
            [None, Some(0.5)].into_iter().flat_map(|r| [(r, true), (r, false)])
        {
            let model = Model::untyped("conic quadratic Hull");

            variable!(model, -2.0 <= x <= 3.0);
            variable!(model, -1.0 <= w <= 2.0);
            boolean_variable!(model, a);
            let q = move |x: f64, w: f64| scale * (x * x + x * w + w * w);
            disjunct_constraint!(
                model,
                a,
                lower <= scale * (x * x + x * w + w * w) - x + 0.5 * w <= upper
            );

            let form = if explicit { HullConeForm::Explicit } else { HullConeForm::Algebraic };
            let mut options = GdpReformulationOptions::new(
                Hull::default().with_quadratic(HullQuadratic::Conic(form)),
            );
            if let Some(r) = reference {
                options = options
                    .with_hull_reference_coordinate(x, r)
                    .with_hull_reference_coordinate(w, -r);
            }
            let report = model.reformulate_gdp(options).unwrap();

            let sides: Vec<_> = report.hull_epigraphs.iter().map(|e| e.side).collect();
            assert_eq!(sides, expected);
            assert!(report.hull_epigraphs.iter().all(|e| e.source == DisjunctConstraintId(0)));

            let arena = model.arena();
            let binary = a.binary().var_id().unwrap();
            let epigraphs: Vec<_> =
                report.hull_epigraphs.iter().map(|e| e.generated.raw_id()).collect();

            let explicit_cones: Vec<_> = report
                .rows
                .iter()
                .flat_map(|r| r.constraints.iter().filter_map(|c| c.second_order_cone()))
                .collect();
            assert_eq!(explicit_cones.len(), if explicit { expected.len() } else { 0 });
            assert_eq!(report.generated_soc_constraints.len(), explicit_cones.len());
            for (epigraph, id) in report.hull_epigraphs.iter().zip(&explicit_cones) {
                assert_eq!(epigraph.cones, [GdpGeneratedConstraint::from(*id)]);
                let socs = model.soc_constraints();
                let SocHead::Rotated(u, v) = socs[id.index()].head() else { panic!("rotated") };
                let u = oximo_expr::extract_linear(&arena, u).unwrap();
                let v = oximo_expr::extract_linear(&arena, v).unwrap();
                assert_eq!(&u.coeffs[..], [(epigraph.generated.raw_id(), 0.5)]);
                assert_eq!(&v.coeffs[..], [(binary, 1.0)]);
                assert!(socs[id.index()].terms().len() <= 2);
            }
            // Algebraic cones stay linked to their epigraph.
            if !explicit {
                assert!(
                    report
                        .hull_epigraphs
                        .iter()
                        .all(|e| { matches!(e.cones[..], [GdpGeneratedConstraint::Algebraic(_)]) })
                );
            }

            let mut cones = 0;
            for root in quadratic_rows(&model, &report) {
                let q = oximo_expr::extract_quadratic(&arena, root).unwrap();
                if !q.variables().any(|v| epigraphs.contains(&v)) {
                    continue;
                }
                if q.quadratic().is_empty() {
                    continue;
                }

                cones += 1;
                assert!(q.linear().is_empty() && q.constant() == 0.0);
                for &(i, j, _) in q.quadratic() {
                    if i == binary || j == binary {
                        let other = if i == binary { j } else { i };
                        assert!(epigraphs.contains(&other), "activation in the quadratic form");
                    }
                }
            }
            assert_eq!(cones, if explicit { 0 } else { expected.len() });
            drop(arena);

            for active in [0.0, 1.0] {
                for x in [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0] {
                    for w in [-1.0, 0.0, 1.0, 2.0] {
                        let value = q(x, w) - x + 0.5 * w;
                        let values =
                            lift_with(&model, &report, &[x, w, active], |_, s| q(s[0], s[1]));
                        assert_eq!(
                            satisfied(&model, &values),
                            active == 0.0 || (lower..=upper).contains(&value),
                            "x={x} w={w} active={active} case=({lower}, {upper}, {scale})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn conic_quadratic_hull_projects_onto_the_perspective_closure_at_fractional_points() {
    let model = Model::untyped("fractional conic quadratic");

    variable!(model, -2.0 <= x <= 2.0);
    variable!(model, -2.0 <= w <= 2.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x * x + 2.0 * w * w + x - w <= 1.0);

    let reference = 0.5;
    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(conic()).with_hull_reference_coordinate(x, reference),
        )
        .unwrap();
    let copies = |v: VarId| -> Vec<_> {
        report
            .hull_variables
            .iter()
            .filter(|c| c.source.raw_id() == v && c.indicator.is_some())
            .collect()
    };
    let (zx, zw) = (copies(x.var_id().unwrap()), copies(w.var_id().unwrap()));
    assert_eq!((zx.len(), zw.len()), (1, 1));

    let [unshifted] = &report.hull_unshifted[..] else { panic!("one unshifted coordinate") };
    assert_eq!(unshifted.copy, zx[0].generated);

    let [epigraph] = &report.hull_epigraphs[..] else { panic!("one epigraph") };

    let y = 0.5;
    let (mut feasible, mut cone_only) = (0, 0);
    for ux in [-0.8, -0.3, 0.0, 0.2, 0.6] {
        for uw in [-0.9, -0.4, 0.0, 0.3, 0.8] {
            // Unshifted copies `u`.
            let closure = (ux * ux + 2.0 * uw * uw) / y + ux - uw - y;
            let mut values = vec![0.0; model.num_variables()];

            // Complement copies stay zero.
            values[x.var_id().unwrap().index()] = reference + ux - reference * y;
            values[w.var_id().unwrap().index()] = uw;
            values[a.binary().var_id().unwrap().index()] = y;
            for (copies, u) in [(&zx, ux), (&zw, uw)] {
                for copy in copies {
                    values[copy.generated.index()] = u - copy.reference * y;
                }
            }
            values[unshifted.generated.index()] = ux;
            values[epigraph.generated.index()] = (ux * ux + 2.0 * uw * uw) / y;
            assert_eq!(satisfied(&model, &values), closure <= 1e-12, "u=({ux}, {uw})");

            feasible += usize::from(closure <= 1e-12);

            // `t = 0` keeps `t + c'u + d*y <= 0` and `0 <= t <= U*y`.
            if closure > 1e-12 && ux - uw - y <= 0.0 {
                values[epigraph.generated.index()] = 0.0;
                assert!(!satisfied(&model, &values), "cone accepts t = 0 at u=({ux}, {uw})");
                cone_only += 1;
            }
        }
    }
    assert!((1..25).contains(&feasible), "{feasible}");
    assert!(cone_only > 0);
}

#[test]
fn conic_quadratic_hull_uses_the_homogeneous_form_for_nonconvex_sides() {
    let model = Model::untyped("nonconvex conic fallback");

    variable!(model, -2.0 <= x <= 3.0);
    variable!(model, -1.0 <= w <= 4.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x * w <= 2.0);
    disjunct_constraint!(model, a, x * x - w * w <= 1.0);

    let report = model.reformulate_gdp(conic()).unwrap();
    assert!(report.hull_epigraphs.is_empty());
    assert_eq!(report.rows.len(), 2);
    assert!(report.rows.iter().all(|r| r.constraints.len() == 1));

    let arena = model.arena();
    for root in quadratic_rows(&model, &report) {
        assert!(oximo_expr::extract_quadratic(&arena, root).is_some());
    }
    drop(arena);

    for active in [0.0, 1.0] {
        for x in [-2.0, 0.0, 1.0, 3.0] {
            for w in [-1.0, 0.0, 2.0, 4.0] {
                assert_eq!(
                    satisfied(&model, &lift(&model, &report, &[x, w, active])),
                    active == 0.0 || (x * w <= 2.0 && x * x - w * w <= 1.0)
                );
            }
        }
    }
}

#[test]
fn conic_quadratic_hull_is_exact_in_nested_and_enumerated_trees() {
    for enumerate in [false, true] {
        let model = Model::untyped("nested conic");

        variable!(model, -5.0 <= x <= 5.0);
        variable!(model, -5.0 <= w <= 5.0);
        let parent = disjunct!(model, parent, |d| {
            constraint!(d, x * x + w * w <= 9.0);
        });
        let other = disjunct!(model, other, |d| {
            constraint!(d, x <= -4.0);
        });
        let a = disjunct!(model, a, |d| {
            constraint!(d, (x - 1.0) * (x - 1.0) + (w - 1.0) * (w - 1.0) <= 1.0);
        });
        let b = disjunct!(model, b, |d| {
            constraint!(d, (x + 1.0) * (x + 1.0) + w * w <= 0.5);
        });
        if enumerate {
            disjunction!(model, [parent, other], AtLeastOne);
        } else {
            disjunction!(model, [parent, other]);
        }
        disjunction!(model, [a, b], parent = parent);

        let hull =
            conic().with_inclusive_policy(HullInclusivePolicy::Enumerate { max_patterns: 3 });
        let report = model
            .reformulate_gdp(
                GdpReformulationOptions::new(hull)
                    .with_hull_reference_coordinate(x, 0.5)
                    .with_hull_reference_coordinate(w, -1.0),
            )
            .unwrap();
        assert!(report.hull_epigraphs.len() >= 3);
        assert!(
            report.hull_quadratic_fallbacks.is_empty(),
            "{:?}",
            report.hull_quadratic_fallbacks
        );
        assert!(!report.hull_unshifted.is_empty());
        assert!(report.hull_epigraphs.iter().all(|e| !e.cones.is_empty()));
        assert_eq!(
            report.hull_epigraphs.iter().map(|e| e.cones.len()).sum::<usize>(),
            report.generated_soc_constraints.len()
        );
        assert!(model.signature().is_second_order_conic());
        assert!(model.signature().has_discrete_variables());

        // Fallbacks list source rows only.
        let rows = model.constraints();
        let arena = model.arena();
        for i in report.generated_rows.clone() {
            let root = rows.algebraic()[i].lhs;
            assert!(
                oximo_expr::extract_quadratic(&arena, root).is_some(),
                "row {i} is not quadratic"
            );
        }
        drop((arena, rows));

        let mut selections = vec![[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]];
        if enumerate {
            selections.extend([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0]]);
        }
        for [p, o, ia, ib] in selections {
            for x in [-5.0_f64, -4.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0] {
                for w in [-1.0_f64, 0.0, 0.5, 1.0, 2.0] {
                    let feasible = (p == 0.0 || x * x + w * w <= 9.0)
                        && (o == 0.0 || x <= -4.0)
                        && (ia == 0.0 || (x - 1.0).powi(2) + (w - 1.0).powi(2) <= 1.0)
                        && (ib == 0.0 || (x + 1.0).powi(2) + w * w <= 0.5);
                    let values = lift_with(&model, &report, &[x, w, p, o, ia, ib], |_, s| {
                        s[0] * s[0] + s[1] * s[1]
                    });
                    assert_eq!(
                        satisfied(&model, &values),
                        feasible,
                        "enumerate={enumerate} selection={:?} x={x} w={w}",
                        [p, o, ia, ib]
                    );
                }
            }
        }
    }
}

#[test]
fn an_algebraic_hull_ancestor_writes_child_cones_algebraically() {
    for enumerate in [false, true] {
        let model = Model::untyped("algebraic ancestor");

        variable!(model, -5.0 <= x <= 5.0);
        variable!(model, -5.0 <= w <= 5.0);
        let parent = disjunct!(model, parent, |d| {
            constraint!(d, x * x + w * w <= 9.0);
        });
        let other = disjunct!(model, other, |d| {
            constraint!(d, x <= -4.0);
        });
        let a = disjunct!(model, a, |d| {
            constraint!(d, (x - 1.0) * (x - 1.0) + (w - 1.0) * (w - 1.0) <= 1.0);
        });
        let b = disjunct!(model, b, |d| {
            constraint!(d, (x + 1.0) * (x + 1.0) + w * w <= 0.5);
        });
        let top = if enumerate {
            disjunction!(model, [parent, other], AtLeastOne)
        } else {
            disjunction!(model, [parent, other])
        };
        disjunction!(model, [a, b], parent = parent);

        let algebraic = Hull::default()
            .with_quadratic(HullQuadratic::Conic(HullConeForm::Algebraic))
            .with_inclusive_policy(HullInclusivePolicy::Enumerate { max_patterns: 3 });
        let report = model
            .reformulate_gdp(GdpReformulationOptions::new(conic()).with_method(top, algebraic))
            .unwrap();
        assert!(report.hull_epigraphs.len() >= 3);
        assert!(report.generated_soc_constraints.is_empty(), "enumerate={enumerate}: {report}");
        assert_eq!(model.num_soc_constraints(), 0);
        assert!(report.hull_epigraphs.iter().all(|e| {
            !e.cones.is_empty()
                && e.cones.iter().all(|c| matches!(c, GdpGeneratedConstraint::Algebraic(_)))
        }));

        let mut selections = vec![[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]];
        if enumerate {
            selections.extend([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0]]);
        }
        for [p, o, ia, ib] in selections {
            for x in [-5.0_f64, -4.0, -1.0, 0.0, 1.0, 2.0] {
                for w in [-1.0_f64, 0.0, 1.0, 2.0] {
                    let feasible = (p == 0.0 || x * x + w * w <= 9.0)
                        && (o == 0.0 || x <= -4.0)
                        && (ia == 0.0 || (x - 1.0).powi(2) + (w - 1.0).powi(2) <= 1.0)
                        && (ib == 0.0 || (x + 1.0).powi(2) + w * w <= 0.5);
                    let values = lift_with(&model, &report, &[x, w, p, o, ia, ib], |_, s| {
                        s[0] * s[0] + s[1] * s[1]
                    });
                    assert_eq!(
                        satisfied(&model, &values),
                        feasible,
                        "enumerate={enumerate} selection={:?} x={x} w={w}",
                        [p, o, ia, ib]
                    );
                }
            }
        }
    }
}

#[test]
fn explicit_cones_stay_cones_under_a_big_m_parent() {
    let model = Model::untyped("conic child of Big-M");

    variable!(model, -3.0 <= x <= 3.0);
    variable!(model, -3.0 <= w <= 3.0);
    let parent = disjunct!(model, parent, |_d| {});
    let other = disjunct!(model, other, |d| {
        constraint!(d, x >= 2.5);
    });
    let a = disjunct!(model, a, |d| {
        constraint!(d, (x - 1.0) * (x - 1.0) + w * w <= 1.0);
    });
    let b = disjunct!(model, b, |d| {
        constraint!(d, x * x + (w + 1.0) * (w + 1.0) <= 0.5);
    });
    let top = disjunction!(model, [parent, other]);
    disjunction!(model, [a, b], parent = parent);

    let options = GdpReformulationOptions::new(conic()).with_method(top, BigM::default());
    let report = model.reformulate_gdp(options).unwrap();
    assert_eq!(report.hull_epigraphs.len(), 2);
    assert!(report.hull_epigraphs.iter().all(|e| e.cones.len() == 1));
    assert_eq!(report.generated_soc_constraints.len(), 2);

    let squares = |id: DisjunctConstraintId, s: &[f64]| {
        let _ = id;
        s[0] * s[0] + s[1] * s[1]
    };
    for [p, o, ia, ib] in [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]] {
        for x in [-1.0_f64, 0.0, 0.5, 1.0, 2.0, 3.0] {
            for w in [-2.0_f64, -1.0, 0.0, 0.5, 1.0] {
                let feasible = (o == 0.0 || x >= 2.5)
                    && (ia == 0.0 || (x - 1.0).powi(2) + w * w <= 1.0)
                    && (ib == 0.0 || x * x + (w + 1.0).powi(2) <= 0.5);
                let values = lift_with(&model, &report, &[x, w, p, o, ia, ib], squares);
                assert_eq!(
                    satisfied(&model, &values),
                    feasible,
                    "{:?} x={x} w={w}",
                    [p, o, ia, ib]
                );
            }
        }
    }
}

/// Rotated-cone rows `x^2 <= y z` in different spellings, with
/// `-2 <= x <= 2`, `0 <= y <= 4`, `1 <= z <= 4`.
#[test]
fn conic_hull_recognizes_rotated_cones_exactly_at_integer_points() {
    type Rule = fn(f64, f64, f64) -> bool;
    let cases: [(&str, Rule); 7] = [
        ("x^2 <= y z", |x, y, z| x * x <= y * z),
        ("y z >= x^2", |x, y, z| x * x <= y * z),
        ("1 <= y z", |_, y, z| 1.0 <= y * z),
        ("x^2 <= (y + 1)(z - 0.5)", |x, y, z| x * x <= (y + 1.0) * (z - 0.5)),
        ("x^2 <= 4 y^2", |x, y, _| x * x <= 4.0 * y * y),
        // `k = 2`, whose root rounds.
        ("x^2 + 2 <= y z", |x, y, z| x * x + 2.0 <= y * z),
        // Exact only as `y (3 z + 1)`, not as `3 y (z + 1/3)`.
        ("x^2 <= 3 y z + y", |x, y, z| x * x <= y * (3.0 * z + 1.0)),
    ];
    for (index, (name, rule)) in cases.into_iter().enumerate() {
        for (reference, form) in [None, Some(0.5)]
            .into_iter()
            .flat_map(|r| [(r, HullConeForm::Explicit), (r, HullConeForm::Algebraic)])
        {
            let model = Model::untyped("rotated cone Hull");
            variable!(model, -2.0 <= x <= 2.0);
            variable!(model, 0.0 <= y <= 4.0);
            variable!(model, 1.0 <= z <= 4.0);
            boolean_variable!(model, a);
            match index {
                0 => disjunct_constraint!(model, a, x * x <= y * z),
                1 => disjunct_constraint!(model, a, y * z >= x * x),
                2 => disjunct_constraint!(model, a, y * z >= 1.0),
                3 => disjunct_constraint!(model, a, x * x <= y * z - 0.5 * y + z - 0.5),
                4 => disjunct_constraint!(model, a, x * x <= 4.0 * y * y),
                5 => disjunct_constraint!(model, a, x * x + 2.0 <= y * z),
                _ => disjunct_constraint!(model, a, x * x <= 3.0 * y * z + y),
            };

            let mut options = GdpReformulationOptions::new(
                Hull::default().with_quadratic(HullQuadratic::Conic(form)),
            );
            if let Some(r) = reference {
                options = options
                    .with_hull_reference_coordinate(x, r)
                    .with_hull_reference_coordinate(y, r)
                    .with_hull_reference_coordinate(z, 3.0 * r);
            }
            let report = model.reformulate_gdp(options).unwrap();
            assert!(report.hull_quadratic_fallbacks.is_empty(), "{name}");
            assert!(report.hull_epigraphs.is_empty(), "{name}: cones need no epigraph");
            let explicit = usize::from(form == HullConeForm::Explicit);
            assert_eq!(report.generated_soc_constraints.len(), explicit, "{name}");
            if form == HullConeForm::Explicit {
                let cone = &model.soc_constraints()[0];
                assert!(matches!(cone.head(), SocHead::Rotated(..)), "{name}");
            }

            for active in [0.0, 1.0] {
                for x in [-2.0, -1.0, 0.0, 1.0, 2.0] {
                    for y in [0.0, 0.5, 1.0, 2.0, 4.0] {
                        for z in [1.0, 2.0, 4.0] {
                            let values = lift(&model, &report, &[x, y, z, active]);
                            assert_eq!(
                                satisfied(&model, &values),
                                active == 0.0 || rule(x, y, z),
                                "{name} {form:?} reference={reference:?} x={x} y={y} z={z} \
                                 active={active}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn rotated_cone_shapes_outside_the_cone_fall_back() {
    use oximo_gdp::GdpHullQuadraticFallbackReason as Reason;

    let model = Model::untyped("rotated fallbacks");
    variable!(model, -2.0 <= x <= 2.0);
    variable!(model, -1.0 <= y <= 4.0);
    variable!(model, 0.0 <= z <= 4.0);
    variable!(model, 0.0 <= w <= 1.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x * x <= y * z);
    disjunct_constraint!(model, a, x * x + x <= z * z);
    disjunct_constraint!(model, a, x * x <= z * z + 1.0);
    disjunct_constraint!(model, a, x * x <= z * (z - 0.25 * y));
    disjunct_constraint!(model, a, x * x <= 3.0 * y * z + y);
    disjunct_constraint!(model, a, x * x <= z * z + w);
    disjunct_constraint!(model, a, x * x <= 3.0 * y * z + y + z);
    disjunct_constraint!(model, a, x * x == y * z);

    let report = model.reformulate_gdp(conic()).unwrap();
    let fallbacks: Vec<_> =
        report.hull_quadratic_fallbacks.iter().map(|f| (f.source.index(), f.reason)).collect();
    assert_eq!(
        fallbacks,
        [
            (0, Reason::NegativeConeHead),
            (1, Reason::ConeMemberLinearTerm),
            (2, Reason::NegativeConeConstant),
            (3, Reason::Nonconvex),
            // Exact as `y (3z + 1)`, but `y` changes sign.
            (4, Reason::NegativeConeHead),
            (5, Reason::Nonconvex),
            // `(3y + 1)(z + 1/3) - 1/3` has no exact split.
            (6, Reason::InexactConeShape),
            (7, Reason::Equality)
        ]
    );
    let equality = &report.hull_quadratic_fallbacks[7];
    assert_eq!(equality.side, None, "an equality falls back as a whole row");
    assert!(report.generated_soc_constraints.is_empty());
}

/// Shifted heads and a rounded root under references, at fractional activations.
#[test]
fn shifted_rotated_cone_hull_is_the_perspective_closure_under_references() {
    let model = Model::untyped("shifted fractional rotated cone");
    variable!(model, -2.0 <= x <= 2.0);
    variable!(model, 0.0 <= y <= 4.0);
    variable!(model, 1.0 <= z <= 4.0);
    boolean_variable!(model, a);
    // `x^2 + 2 <= (y + 1)(z - 0.5)`, so `k = 2`.
    disjunct_constraint!(model, a, x * x + 2.0 <= y * z - 0.5 * y + z - 0.5);

    let references = [0.5, 0.5, 1.5];
    let mut options = GdpReformulationOptions::new(conic());
    for (v, r) in [x, y, z].into_iter().zip(references) {
        options = options.with_hull_reference_coordinate(v, r);
    }
    let report = model.reformulate_gdp(options).unwrap();
    assert_eq!(report.hull_quadratic_fallbacks, []);
    assert_eq!(report.generated_soc_constraints.len(), 1);
    assert_eq!(report.hull_unshifted.len(), 3);

    // `(source, copy, unshifted coordinate)` for `x`, `y`, `z`.
    let coordinates: Vec<_> = [x, y, z]
        .iter()
        .map(|v| {
            let id = v.var_id().unwrap();
            let [copy] = &report
                .hull_variables
                .iter()
                .filter(|c| c.source.raw_id() == id && c.indicator.is_some())
                .collect::<Vec<_>>()[..]
            else {
                panic!("one copy")
            };
            let unshifted = report
                .hull_unshifted
                .iter()
                .find(|u| u.copy == copy.generated)
                .expect("one unshifted coordinate");
            (id.index(), copy.generated.index(), unshifted.generated.index())
        })
        .collect();

    let activation = 0.5;
    let (mut inside, mut outside) = (0, 0);
    for ux in [-1.0, -0.5, 0.0, 0.5, 1.0] {
        for uy in [0.0, 0.5, 1.0, 2.0] {
            for uz in [0.5, 1.0, 1.5, 2.0] {
                let mut values = vec![0.0; model.num_variables()];
                values[a.binary().var_id().unwrap().index()] = activation;
                for (&(source, copy, unshifted), (u, r)) in
                    coordinates.iter().zip([ux, uy, uz].into_iter().zip(references))
                {
                    // A standalone disjunct links `source = copy + r`.
                    values[source] = u + r * (1.0 - activation);
                    values[copy] = u - r * activation;
                    values[unshifted] = u;
                }

                // `activation * h(u / activation) <= 0`.
                let closure = ux * ux + 2.0 * activation * activation
                    <= (uy + activation) * (uz - 0.5 * activation);
                assert_eq!(satisfied(&model, &values), closure, "u=({ux}, {uy}, {uz})");
                *if closure { &mut inside } else { &mut outside } += 1;
            }
        }
    }
    assert!(inside > 0 && outside > 0);
}

/// Rotated cones with non-positive heads, and a square head with a linear term.
#[test]
fn rotated_cones_accept_negative_heads_and_shifted_squares() {
    type Rule = fn(f64, f64, f64) -> bool;
    type Interval = (f64, f64);
    type Case = (&'static str, Interval, Interval, Rule);
    let cases: [Case; 3] = [
        ("x^2 <= y z, y, z <= -1", (-4.0, -1.0), (-4.0, -1.0), |x, y, z| x * x <= y * z),
        ("x^2 <= 4 y^2, y <= 0", (-4.0, 0.0), (0.0, 1.0), |x, y, _| x * x <= 4.0 * y * y),
        ("x^2 <= (2y + 1)^2, y >= 0", (0.0, 4.0), (0.0, 1.0), |x, y, _| {
            x * x <= (2.0 * y + 1.0).powi(2)
        }),
    ];
    for (index, (name, (y_lower, y_upper), (z_lower, z_upper), rule)) in
        cases.into_iter().enumerate()
    {
        for form in [HullConeForm::Explicit, HullConeForm::Algebraic] {
            let model = Model::untyped("signed rotated cone Hull");
            variable!(model, -3.0 <= x <= 3.0);
            variable!(model, y_lower <= y <= y_upper);
            variable!(model, z_lower <= z <= z_upper);
            boolean_variable!(model, a);
            match index {
                0 => disjunct_constraint!(model, a, x * x <= y * z),
                1 => disjunct_constraint!(model, a, x * x <= 4.0 * y * y),
                _ => disjunct_constraint!(model, a, x * x <= 4.0 * y * y + 4.0 * y + 1.0),
            };

            let hull = Hull::default().with_quadratic(HullQuadratic::Conic(form));
            let report = model.reformulate_gdp(GdpReformulationOptions::new(hull)).unwrap();
            assert_eq!(report.hull_quadratic_fallbacks, [], "{name}");
            let explicit = usize::from(form == HullConeForm::Explicit);
            assert_eq!(report.generated_soc_constraints.len(), explicit, "{name}");

            for active in [0.0, 1.0] {
                for x in [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0] {
                    for y in [y_lower, -2.0, -1.0, 0.0, 1.0, y_upper] {
                        for z in [z_lower, -2.0, 0.0, z_upper] {
                            if !(y_lower..=y_upper).contains(&y)
                                || !(z_lower..=z_upper).contains(&z)
                            {
                                continue;
                            }
                            let values = lift(&model, &report, &[x, y, z, active]);
                            assert_eq!(
                                satisfied(&model, &values),
                                active == 0.0 || rule(x, y, z),
                                "{name} {form:?} x={x} y={y} z={z} active={active}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn rotated_cone_hull_is_the_perspective_closure_at_fractional_points() {
    let model = Model::untyped("fractional rotated cone");
    variable!(model, -2.0 <= x <= 2.0);
    variable!(model, 0.0 <= y <= 4.0);
    variable!(model, 0.0 <= z <= 4.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x * x + 1.0 <= 2.0 * y * z);

    let report = model.reformulate_gdp(conic()).unwrap();
    assert_eq!(report.hull_quadratic_fallbacks, []);
    assert_eq!(report.generated_soc_constraints.len(), 1);
    let copies: Vec<_> = [x, y, z]
        .iter()
        .map(|v| {
            let id = v.var_id().unwrap();
            let [copy] = &report
                .hull_variables
                .iter()
                .filter(|c| c.source.raw_id() == id && c.indicator.is_some())
                .collect::<Vec<_>>()[..]
            else {
                panic!("one copy")
            };
            copy.generated
        })
        .collect();

    let activation = 0.5;
    let (mut inside, mut outside) = (0, 0);
    for ux in [-1.0, -0.5, 0.0, 0.5, 1.0] {
        for uy in [0.0, 0.25, 1.0, 2.0] {
            for uz in [0.0, 0.25, 1.0, 2.0] {
                let mut values = vec![0.0; model.num_variables()];
                values[x.var_id().unwrap().index()] = ux;
                values[y.var_id().unwrap().index()] = uy;
                values[z.var_id().unwrap().index()] = uz;
                values[a.binary().var_id().unwrap().index()] = activation;
                for (copy, u) in copies.iter().zip([ux, uy, uz]) {
                    values[copy.index()] = u;
                }

                // `activation * h(u / activation) <= 0`.
                let closure = ux * ux + activation * activation <= 2.0 * uy * uz;
                assert_eq!(satisfied(&model, &values), closure, "u=({ux}, {uy}, {uz})");
                *if closure { &mut inside } else { &mut outside } += 1;
            }
        }
    }
    assert!(inside > 0 && outside > 0);
}

#[test]
fn rotated_cones_stay_cones_under_a_big_m_parent() {
    let model = Model::untyped("rotated child of Big-M");

    variable!(model, -3.0 <= x <= 3.0);
    variable!(model, 0.0 <= y <= 3.0);
    variable!(model, 0.0 <= z <= 3.0);
    let parent = disjunct!(model, parent, |_d| {});
    let other = disjunct!(model, other, |d| {
        constraint!(d, x >= 2.5);
    });
    let a = disjunct!(model, a, |d| {
        constraint!(d, x * x <= y * z);
    });
    let b = disjunct!(model, b, |d| {
        constraint!(d, y * z >= 2.0);
    });
    let top = disjunction!(model, [parent, other]);
    disjunction!(model, [a, b], parent = parent);

    let options = GdpReformulationOptions::new(conic()).with_method(top, BigM::default());
    let report = model.reformulate_gdp(options).unwrap();
    assert_eq!(report.hull_quadratic_fallbacks, []);
    assert_eq!(report.generated_soc_constraints.len(), 2);

    for [p, o, ia, ib] in [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]] {
        for x in [-3.0_f64, -1.0, 0.0, 1.0, 2.0, 3.0] {
            for y in [0.0_f64, 1.0, 2.0, 3.0] {
                for z in [0.0_f64, 0.5, 1.0, 3.0] {
                    let feasible = (o == 0.0 || x >= 2.5)
                        && (ia == 0.0 || x * x <= y * z)
                        && (ib == 0.0 || y * z >= 2.0);
                    let values = lift(&model, &report, &[x, y, z, p, o, ia, ib]);
                    assert_eq!(
                        satisfied(&model, &values),
                        feasible,
                        "{:?} x={x} y={y} z={z}",
                        [p, o, ia, ib]
                    );
                }
            }
        }
    }
}

#[test]
fn conic_rows_share_one_unshifted_coordinate_per_copy() {
    let model = Model::untyped("shared unshifted coordinate");

    variable!(model, -2.0 <= x <= 3.0);
    variable!(model, -1.0 <= w <= 2.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x * x + w * w <= 4.0);
    disjunct_constraint!(model, a, (x - 1.0) * (x - 1.0) <= 1.0);

    let report = model
        .reformulate_gdp(
            GdpReformulationOptions::new(conic()).with_hull_reference_coordinate(x, 1.0),
        )
        .unwrap();
    assert_eq!(report.hull_epigraphs.len(), 2);

    let [unshifted] = &report.hull_unshifted[..] else { panic!("one coordinate for x") };
    assert_eq!(unshifted.constraints.len(), 1);
    assert!(report.hull_variables.iter().all(|c| c.generated != unshifted.generated));

    let q = |id: DisjunctConstraintId, s: &[f64]| {
        if id.index() == 0 { s[0] * s[0] + s[1] * s[1] } else { s[0] * s[0] }
    };
    for active in [0.0, 1.0] {
        for x in [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0] {
            for w in [-1.0, 0.0, 1.0, 2.0] {
                let feasible = x * x + w * w <= 4.0 && (x - 1.0) * (x - 1.0) <= 1.0;
                assert_eq!(
                    satisfied(&model, &lift_with(&model, &report, &[x, w, active], q)),
                    active == 0.0 || feasible,
                    "x={x} w={w} active={active}"
                );
            }
        }
    }
}

#[test]
fn conic_quadratic_hull_accepts_rank_one_forms_from_rational_coefficients() {
    let model = Model::untyped("rank-one cone");

    variable!(model, -5.0 <= x <= 5.0);
    variable!(model, -5.0 <= w <= 5.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, (0.1 * x + 0.3 * w) * (0.1 * x + 0.3 * w) <= 1.0);

    let report = model.reformulate_gdp(conic()).unwrap();
    assert_eq!(report.hull_epigraphs.len(), 1);
    assert_eq!(report.hull_quadratic_fallbacks, []);
}

#[test]
fn quadratic_hull_fallbacks_report_their_reasons() {
    use oximo_gdp::GdpHullQuadraticFallbackReason as Reason;

    let model = Model::untyped("quadratic Hull fallbacks");

    variable!(model, 0.5 <= x <= 3.0);
    variable!(model, -1.0 <= w <= 4.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x.exp() <= 3.0);
    disjunct_constraint!(model, a, x * x == 1.0);
    disjunct_constraint!(model, a, x * w <= 2.0);
    disjunct_constraint!(model, a, 1.0 <= x * x + w * w <= 4.0);

    let report = model.reformulate_gdp(conic()).unwrap();
    let fallbacks: Vec<_> = report
        .hull_quadratic_fallbacks
        .iter()
        .map(|f| (f.source.index(), f.side, f.reason))
        .collect();
    assert_eq!(
        fallbacks,
        [
            (0, None, Reason::NotQuadratic),
            (1, None, Reason::Equality),
            (2, Some(BoundSide::Upper), Reason::Nonconvex),
            (3, Some(BoundSide::Lower), Reason::Nonconvex),
        ]
    );
    assert_eq!(report.hull_epigraphs.len(), 1);
    assert!(report.to_string().contains("1 conic epigraph, 4 quadratic Hull fallbacks"));

    let model = Model::untyped("homogeneous fallbacks");
    variable!(model, 0.5 <= x <= 3.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x.exp() + x * x <= 3.0);
    disjunct_constraint!(model, a, x * x == 1.0);
    let report =
        model.reformulate_gdp(Hull::default().with_quadratic(HullQuadratic::Homogeneous)).unwrap();
    let reasons: Vec<_> = report.hull_quadratic_fallbacks.iter().map(|f| f.reason).collect();
    assert_eq!(reasons, [Reason::NotQuadratic]);
}

#[test]
fn auto_is_the_default_quadratic_hull() {
    assert_eq!(Hull::default().quadratic(), HullQuadratic::Auto(HullConeForm::Explicit));
    assert_eq!(HullQuadratic::default(), HullQuadratic::Auto(HullConeForm::Explicit));

    for (output, socs) in [(GdpConeOutput::Native, 1), (GdpConeOutput::Algebraic, 0)] {
        let model = Model::untyped("auto convex row");
        variable!(model, -2.0 <= x <= 2.0);
        variable!(model, -2.0 <= w <= 2.0);
        boolean_variable!(model, a);
        disjunct_constraint!(model, a, x * x + w * w <= 4.0);

        let report = model
            .reformulate_gdp(GdpReformulationOptions::new(Hull::default()).with_cone_output(output))
            .unwrap();
        assert_eq!(report.hull_quadratic_fallbacks, [], "{output:?}");
        assert_eq!(report.hull_epigraphs.len(), 1, "{output:?}");
        assert_eq!(report.generated_soc_constraints.len(), socs, "{output:?}");
    }
}

#[test]
fn auto_quadratic_hull_reports_the_form_of_each_fallback() {
    use oximo_gdp::{GdpHullFallbackForm, GdpHullQuadraticFallbackReason as Reason};

    let model = Model::untyped("auto fallbacks");
    variable!(model, 0.5 <= x <= 3.0);
    variable!(model, -1.0 <= w <= 4.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x.exp() <= 3.0);
    disjunct_constraint!(model, a, x * x == 1.0);
    disjunct_constraint!(model, a, x * w <= 2.0);
    disjunct_constraint!(model, a, 1.0 <= x * x + w * w <= 4.0);
    disjunct_constraint!(model, a, x * x <= w * w + 1.0);

    let report = model.reformulate_gdp(Hull::default()).unwrap();
    let fallbacks: Vec<_> = report
        .hull_quadratic_fallbacks
        .iter()
        .map(|f| (f.source.index(), f.side, f.reason, f.used))
        .collect();
    assert_eq!(
        fallbacks,
        [
            (0, None, Reason::NotQuadratic, GdpHullFallbackForm::Perspective),
            (1, None, Reason::Equality, GdpHullFallbackForm::Homogeneous),
            (2, Some(BoundSide::Upper), Reason::Nonconvex, GdpHullFallbackForm::Homogeneous),
            (3, Some(BoundSide::Lower), Reason::Nonconvex, GdpHullFallbackForm::Homogeneous),
            // A failed rotated shape is indefinite.
            (
                4,
                Some(BoundSide::Upper),
                Reason::NegativeConeConstant,
                GdpHullFallbackForm::Homogeneous
            ),
        ]
    );
    assert_eq!(report.hull_epigraphs.len(), 1);
    // All of these are expected choices under Auto.
    assert!(
        report.hull_quadratic_fallbacks.iter().all(|f| !f.is_loss() && f.preserves_convexity())
    );
}

#[test]
fn auto_quadratic_hull_uses_rotated_cones_for_nonconvex_sides() {
    for output in [GdpConeOutput::Native, GdpConeOutput::Algebraic] {
        let model = Model::untyped("auto rotated cones");
        variable!(model, -2.0 <= x <= 2.0);
        variable!(model, 0.0 <= y <= 4.0);
        variable!(model, 0.0 <= z <= 4.0);
        boolean_variable!(model, a);
        disjunct_constraint!(model, a, x * x <= y * z);
        disjunct_constraint!(model, a, y * z >= 2.0);

        let report = model
            .reformulate_gdp(GdpReformulationOptions::new(Hull::default()).with_cone_output(output))
            .unwrap();
        assert_eq!(report.hull_quadratic_fallbacks, [], "{output:?}");
        assert!(report.hull_epigraphs.is_empty(), "{output:?}");
        let native = output == GdpConeOutput::Native;
        assert_eq!(report.generated_soc_constraints.len(), if native { 2 } else { 0 });

        let arena = model.arena();
        let quadratic = quadratic_rows(&model, &report)
            .into_iter()
            .filter_map(|root| oximo_expr::extract_quadratic(&arena, root))
            .filter(|q| !q.quadratic().is_empty())
            .count();
        assert_eq!(quadratic, if native { 0 } else { 2 }, "{output:?}");
        drop(arena);

        for active in [0.0, 1.0] {
            for x in [-2.0, -1.0, 0.0, 2.0] {
                for (y, z) in [(0.0, 4.0), (1.0, 1.0), (1.0, 2.0), (2.0, 2.0), (4.0, 4.0)] {
                    let feasible = x * x <= y * z && y * z >= 2.0;
                    assert_eq!(
                        satisfied(&model, &lift(&model, &report, &[x, y, z, active])),
                        active == 0.0 || feasible,
                        "{output:?} x={x} y={y} z={z} active={active}"
                    );
                }
            }
        }
    }
}

fn quadratic_rows_are_convex(model: &Model) -> bool {
    let arena = model.arena();
    model.constraints().algebraic().iter().all(|row| {
        let Some(q) = oximo_expr::extract_quadratic(&arena, row.lhs) else { return true };
        if q.quadratic().is_empty() {
            return true;
        }
        (row.upper.is_infinite() || q.is_convex().unwrap())
            && (row.lower.is_infinite() || q.is_concave().unwrap())
    })
}

#[test]
fn auto_quadratic_hull_keeps_generated_convex_rows_convex() {
    for quadratic in [HullQuadratic::Auto(HullConeForm::Explicit), conic().quadratic()] {
        let model = Model::untyped("Big-M child under an enumerated Hull parent");
        variable!(model, -5.0 <= x <= 5.0);
        variable!(model, -5.0 <= w <= 5.0);
        let parent = disjunct!(model, parent, |d| {
            constraint!(d, x <= 3.0);
        });
        let other = disjunct!(model, other, |d| {
            constraint!(d, x <= -4.0);
        });
        let a = disjunct!(model, a, |d| {
            constraint!(d, x * x + w * w <= 4.0);
        });
        let b = disjunct!(model, b, |d| {
            constraint!(d, w >= 1.0);
        });
        disjunction!(model, [parent, other], AtLeastOne);
        let inner = disjunction!(model, [a, b], parent = parent);

        let hull = Hull::default()
            .with_quadratic(quadratic)
            .with_inclusive_policy(HullInclusivePolicy::Enumerate { max_patterns: 3 });
        let options = GdpReformulationOptions::new(hull).with_method(inner, BigM::default());
        let report = model.reformulate_gdp(options).unwrap();

        assert_eq!(report.hull_quadratic_fallbacks, [], "{quadratic:?}");
        let auto = matches!(quadratic, HullQuadratic::Auto(_));
        assert_eq!(quadratic_rows_are_convex(&model), auto, "{quadratic:?}");

        let arena = model.arena();
        let rows = model.constraints();
        let forms: Vec<_> = rows
            .algebraic()
            .iter()
            .map(|row| oximo_expr::extract_quadratic(&arena, row.lhs))
            .collect();
        let quadratic_rows = forms.iter().flatten().filter(|q| !q.quadratic().is_empty()).count();
        let perspectives = forms.iter().filter(|q| q.is_none()).count();
        if auto {
            assert_eq!((quadratic_rows, perspectives > 0), (0, true));
        } else {
            assert!(quadratic_rows > 0);
        }
        drop((arena, rows));

        let selections = [
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 1.0],
        ];
        for [p, o, ia, ib] in selections {
            for x in [-5.0_f64, -4.0, -1.0, 0.0, 1.0, 3.0, 4.0] {
                for w in [-2.0_f64, 0.0, 1.0, 2.0] {
                    let feasible = (p == 0.0 || x <= 3.0)
                        && (o == 0.0 || x <= -4.0)
                        && (ia == 0.0 || x * x + w * w <= 4.0)
                        && (ib == 0.0 || w >= 1.0);
                    assert_eq!(
                        satisfied(&model, &lift(&model, &report, &[x, w, p, o, ia, ib])),
                        feasible,
                        "{quadratic:?} selection={:?} x={x} w={w}",
                        [p, o, ia, ib]
                    );
                }
            }
        }
    }
}

#[test]
fn auto_epsilon_affects_only_perspective_rows() {
    for (transcendental, differs) in [(false, false), (true, true)] {
        let formulation = |epsilon: f64| {
            let model = Model::untyped("epsilon");
            variable!(model, 0.5 <= x <= 2.0);
            variable!(model, -2.0 <= w <= 2.0);
            boolean_variable!(model, a);
            disjunct_constraint!(model, a, x * x + w * w <= 4.0);
            disjunct_constraint!(model, a, x * w <= 1.0);
            if transcendental {
                disjunct_constraint!(model, a, x.exp() <= 3.0);
            }
            model.reformulate_gdp(Hull::default().with_epsilon(epsilon)).unwrap();
            model.to_string()
        };
        assert_eq!(formulation(1e-6) != formulation(0.1), differs, "{transcendental}");
    }
}

#[test]
fn auto_quadratic_hull_keeps_uncertified_large_sides_convex() {
    use oximo_gdp::{GdpHullFallbackForm, GdpHullQuadraticFallbackReason as Reason};

    let dimension = oximo_expr::QuadraticTerms::MAX_CURVATURE_DIMENSION + 8;
    for quadratic in [HullQuadratic::default(), conic().quadratic()] {
        let model = Model::untyped("uncertified convex chain");
        let x: Vec<_> = (0..dimension)
            .map(|i| model.__var(format!("x{i}")).bounds(-1.0, 1.0).build())
            .collect();
        let a = model.add_boolean("a");
        let mut body = (x[0] * x[0]).into_dynamic();
        for i in 1..dimension {
            body = (body + x[i] * x[i] + 0.5 * x[i - 1] * x[i]).into_dynamic();
        }
        a.context().add_constraint("chain", body.le(4.0));

        let report = model.reformulate_gdp(Hull::default().with_quadratic(quadratic)).unwrap();
        let [fallback] = report.hull_quadratic_fallbacks[..] else { panic!("one fallback") };
        assert_eq!(
            (fallback.side, fallback.reason),
            (Some(BoundSide::Upper), Reason::CurvatureDimension)
        );
        assert!(fallback.is_loss());

        let auto = matches!(quadratic, HullQuadratic::Auto(_));
        let used =
            if auto { GdpHullFallbackForm::Perspective } else { GdpHullFallbackForm::Homogeneous };
        assert_eq!(fallback.used, used, "{quadratic:?}");
        assert_eq!(fallback.preserves_convexity(), auto, "{quadratic:?}");
        assert_eq!(fallback.exact_at_fractional(), !auto, "{quadratic:?}");

        let arena = model.arena();
        let quadratic_rows = quadratic_rows(&model, &report)
            .into_iter()
            .filter_map(|root| oximo_expr::extract_quadratic(&arena, root))
            .filter(|q| !q.quadratic().is_empty())
            .count();
        assert_eq!(quadratic_rows, usize::from(!auto), "{quadratic:?}");
    }
}

#[test]
fn auto_quadratic_hull_keeps_convex_sides_without_a_cone_convex() {
    use oximo_gdp::{GdpHullFallbackForm, GdpHullQuadraticFallbackReason as Reason};

    let cases = [(f64::NEG_INFINITY, 4.0), (-3.0, 4.0)]
        .into_iter()
        .flat_map(|bounds| [(bounds, HullQuadratic::default()), (bounds, conic().quadratic())]);
    for ((lower, upper), quadratic) in cases {
        let auto = matches!(quadratic, HullQuadratic::Auto(_));
        let name = format!("lower={lower} {quadratic:?}");
        let model = Model::untyped("convex side without an epigraph bound");
        variable!(model, -2.0 <= x <= 2.0);
        variable!(model, -1e308 <= w <= 1e308);
        boolean_variable!(model, a);
        disjunct_constraint!(model, a, lower <= x * x + 2.0 * w <= upper);

        let report = model.reformulate_gdp(Hull::default().with_quadratic(quadratic)).unwrap();
        let used =
            if auto { GdpHullFallbackForm::Perspective } else { GdpHullFallbackForm::Homogeneous };
        let mut expected =
            vec![(Some(BoundSide::Upper), Reason::UnboundedEpigraph, used, Some(true))];
        if lower.is_finite() {
            expected.insert(
                0,
                (
                    Some(BoundSide::Lower),
                    Reason::Nonconvex,
                    GdpHullFallbackForm::Homogeneous,
                    Some(false),
                ),
            );
        }
        let fallbacks: Vec<_> = report
            .hull_quadratic_fallbacks
            .iter()
            .map(|f| (f.side, f.reason, f.used, f.convex))
            .collect();
        assert_eq!(fallbacks, expected, "{name}");
        assert!(report.hull_epigraphs.is_empty());

        // Only the convex upper side is a loss: of exactness under Auto, and
        // of convexity under the conic Hull.
        let flags: Vec<_> = report
            .hull_quadratic_fallbacks
            .iter()
            .map(|f| (f.side, f.is_loss(), f.preserves_convexity()))
            .collect();
        let mut expected_flags = vec![(Some(BoundSide::Upper), true, auto)];
        if lower.is_finite() {
            expected_flags.insert(0, (Some(BoundSide::Lower), false, true));
        }
        assert_eq!(flags, expected_flags, "{name}");

        let arena = model.arena();
        let quadratic = quadratic_rows(&model, &report).into_iter().filter_map(|root| {
            oximo_expr::extract_quadratic(&arena, root).filter(|q| !q.quadratic().is_empty())
        });
        let expected_rows = usize::from(lower.is_finite()) + usize::from(!auto);
        assert_eq!(quadratic.count(), expected_rows, "{name}");
        drop(arena);

        for active in [0.0, 1.0] {
            for x in [-2.0, 0.0, 1.0, 2.0] {
                for w in [-2.0, 0.0, 1.0, 2.0] {
                    let value = x * x + 2.0 * w;
                    assert_eq!(
                        satisfied(&model, &lift(&model, &report, &[x, w, active])),
                        active == 0.0 || (lower..=upper).contains(&value),
                        "{name} x={x} w={w} active={active}"
                    );
                }
            }
        }
    }
}

#[test]
fn cancelled_quadratic_parts_keep_the_affine_hull() {
    for quadratic in [HullQuadratic::Homogeneous, HullQuadratic::Conic(HullConeForm::Explicit)] {
        let model = Model::untyped("cancelled quadratic");

        variable!(model, -2.0 <= x <= 3.0);
        boolean_variable!(model, a);
        disjunct_constraint!(model, a, (x + 1.0) * (x + 1.0) - x * x <= 3.0);

        let report = model.reformulate_gdp(Hull::default().with_quadratic(quadratic)).unwrap();
        assert!(report.hull_epigraphs.is_empty());

        let arena = model.arena();
        for root in quadratic_rows(&model, &report) {
            let q = oximo_expr::extract_quadratic(&arena, root).unwrap();
            assert!(q.quadratic().is_empty(), "bilinear activation product");
        }
        drop(arena);

        for active in [0.0, 1.0] {
            for x in [-2.0, 0.0, 1.0, 2.0, 3.0] {
                assert_eq!(
                    satisfied(&model, &lift(&model, &report, &[x, active])),
                    active == 0.0 || x <= 1.0
                );
            }
        }
    }
}

#[test]
fn conic_epigraph_bound_rounds_outward() {
    let model = Model::untyped("rounded epigraph bound");

    variable!(model, 0.0 <= x <= 1.0);
    variable!(model, 0.0 <= y <= 1.0);
    variable!(model, 0.0 <= z <= 1.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x * x + y * y + z * z - 0.3 * x - 0.3 * y - 0.4 * z <= 2.0);

    let report = model.reformulate_gdp(conic()).unwrap();
    let [epigraph] = &report.hull_epigraphs[..] else { panic!("one epigraph") };
    assert!(epigraph.upper >= 3.0, "{}", epigraph.upper);

    let squares = |_, s: &[f64]| s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
    for active in [1.0, 0.0] {
        let values = lift_with(&model, &report, &[1.0, 1.0, 1.0, active], squares);
        let t = values[epigraph.generated.index()];
        assert_eq!(t, 3.0 * active);
        assert!(t <= epigraph.upper * active, "t = {t} exceeds its bound");
        assert!(satisfied(&model, &values), "active = {active}");
    }
}

#[test]
fn conic_epigraph_bound_uses_merged_affine_coefficients() {
    let model = Model::untyped("merged epigraph bound");

    variable!(model, -3.0 <= x <= 3.0);
    boolean_variable!(model, a);
    // `x^2 + 1 <= 2`, affine terms of the sq cancel against `2x`.
    disjunct_constraint!(model, a, (x - 1.0) * (x - 1.0) + 2.0 * x <= 2.0);

    let report = model.reformulate_gdp(conic()).unwrap();
    let [epigraph] = &report.hull_epigraphs[..] else { panic!("one epigraph") };
    assert!((1.0..1.0 + 1e-12).contains(&epigraph.upper), "{}", epigraph.upper);

    for active in [0.0, 1.0] {
        for x in [-3.0, -1.0, -0.5, 0.0, 1.0, 2.0, 3.0] {
            let values = lift_with(&model, &report, &[x, active], |_, s| s[0] * s[0]);
            assert_eq!(satisfied(&model, &values), active == 0.0 || x * x <= 1.0, "x={x}");
        }
    }
}

#[test]
fn quadratic_hull_fallbacks_display_names_and_losses() {
    let model = Model::untyped("fallback display");
    variable!(model, -2.0 <= x <= 2.0);
    variable!(model, -1e308 <= w <= 1e308);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, -3.0 <= x * x + 2.0 * w <= 4.0);

    let report = model.reformulate_gdp(Hull::default()).unwrap();
    let [lower, upper] = report.hull_quadratic_fallbacks[..] else { panic!("two fallbacks") };
    assert_eq!(report.hull_quadratic_losses().copied().collect::<Vec<_>>(), [upper]);

    assert_eq!(lower.to_string(), "row[0] (lower): nonconvex, used homogenization");
    assert_eq!(upper.to_string(), "row[0] (upper): unbounded epigraph, used perspective [loss]");
    let name = model.gdp_snapshot().rows[0].name.clone();
    assert_eq!(
        upper.display(&model).to_string(),
        format!("{name} (upper): unbounded epigraph, used perspective [loss]")
    );

    let whole = oximo_gdp::GdpHullQuadraticFallback::new(
        upper.source,
        None,
        upper.reason,
        upper.used,
        upper.convex,
    );
    assert_eq!(whole.to_string(), "row[0]: unbounded epigraph, used perspective [loss]");

    assert!(report.to_string().ends_with(", 2 quadratic Hull fallbacks (1 loss)"), "{report}");
    let details = report.display(&model).to_string();
    assert!(
        details.ends_with(&format!(
            "hull fallbacks\n  {name} (lower): nonconvex, used homogenization\n  \
             {name} (upper): unbounded epigraph, used perspective [loss]\n"
        )),
        "{details}"
    );
}

oximo_solver::profile! {
    #[derive(Debug)]
    struct Conic;
    name = "conic";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval] => native;
    VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    SingleVariable in [Integer, Binary] => native;
    operators = all;
}

type FallbackEntry = (
    Option<BoundSide>,
    oximo_gdp::GdpHullQuadraticFallbackReason,
    oximo_gdp::GdpHullFallbackForm,
    Option<bool>,
);

fn reformulate_conic(
    model: Model<Conic>,
    options: impl Into<GdpReformulationOptions>,
) -> (Model, GdpReformulationReport, Vec<FallbackEntry>) {
    let report = model.reformulate_gdp(options).unwrap();
    let support = Conic::static_profile().check_model(&model);
    assert!(support.is_supported(), "{support}");

    let fallbacks = report
        .hull_quadratic_fallbacks
        .iter()
        .map(|f| (f.side, f.reason, f.used, f.convex))
        .collect();

    (model.into_untyped(), report, fallbacks)
}

#[test]
fn quadratic_hull_without_nonlinear_rows_homogenizes_an_unbounded_epigraph() {
    use oximo_gdp::{GdpHullFallbackForm::Homogeneous, GdpHullQuadraticFallbackReason as Reason};

    let model = Model::<Conic>::new("unbounded epigraph");
    variable!(model, -2.0 <= x <= 2.0);
    variable!(model, -1e308 <= w <= 1e308);
    objective!(model, Feasibility);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x * x + 2.0 * w <= 4.0);

    let (model, report, fallbacks) = reformulate_conic(model, Hull::default());
    assert_eq!(
        fallbacks,
        [(Some(BoundSide::Upper), Reason::UnboundedEpigraph, Homogeneous, Some(true))]
    );
    assert!(report.hull_quadratic_fallbacks[0].is_loss());
    assert!(!report.hull_quadratic_fallbacks[0].preserves_convexity());

    for a in [0.0, 1.0] {
        for x in [-2.0, 0.0, 1.0, 2.0] {
            for w in [-3.0, 0.0, 1.5, 2.0, 3.0] {
                let expected = a == 0.0 || x * x + 2.0 * w <= 4.0;
                let values = lift(&model, &report, &[x, w, a]);
                assert_eq!(satisfied(&model, &values), expected, "x={x} w={w} a={a}");
            }
        }
    }
}

#[test]
fn quadratic_hull_without_nonlinear_rows_homogenizes_uncertified_sides() {
    use oximo_gdp::{GdpHullFallbackForm::Homogeneous, GdpHullQuadraticFallbackReason as Reason};

    let dimension = oximo_expr::QuadraticTerms::MAX_CURVATURE_DIMENSION + 8;
    let model = Model::<Conic>::new("uncertified chain");
    let x: Vec<_> =
        (0..dimension).map(|i| model.__var(format!("x{i}")).bounds(-1.0, 1.0).build()).collect();
    objective!(model, Feasibility);
    boolean_variable!(model, a);
    let mut body = x[0] * x[0];
    for i in 1..dimension {
        body = body + x[i] * x[i] + 0.5 * x[i - 1] * x[i];
    }
    a.context().add_constraint("chain", body.le(4.0));

    let (model, report, fallbacks) = reformulate_conic(model, Hull::default());
    assert_eq!(
        fallbacks,
        [(Some(BoundSide::Upper), Reason::CurvatureDimension, Homogeneous, None)]
    );

    for a in [0.0, 1.0] {
        for (ones, value) in [(0, 0.0), (3, 4.0), (4, 5.5)] {
            let mut source = vec![0.0; dimension];
            source[..ones].fill(1.0);
            source.push(a);
            let values = lift(&model, &report, &source);
            assert_eq!(satisfied(&model, &values), a == 0.0 || value <= 4.0, "ones={ones} a={a}");
        }
    }
}

#[test]
fn quadratic_hull_without_nonlinear_rows_homogenizes_uncopied_selectors() {
    use oximo_gdp::{GdpHullFallbackForm, GdpHullQuadraticFallbackReason as Reason};

    let hulls = [
        HullQuadratic::default(),
        HullQuadratic::Conic(HullConeForm::Explicit),
        HullQuadratic::Homogeneous,
        HullQuadratic::Perspective,
    ];

    for quadratic in hulls {
        for reference in [0.0, 0.5] {
            let model = Model::<Conic>::new("uncopied selector");
            variable!(model, -2.0 <= x <= 2.0);
            objective!(model, Feasibility);
            boolean_variable!(model, a);
            boolean_variable!(model, b);
            boolean_variable!(model, c);
            boolean_variable!(model, e);
            disjunction!(model, [a, b]);
            disjunction!(model, [c, e], parent = a);
            disjunct_constraint!(model, a, x * x + 3.0 * x * c.binary() <= 4.0);
            disjunct_constraint!(model, b, x >= 1.0);

            let options = GdpReformulationOptions::new(Hull::default().with_quadratic(quadratic))
                .with_hull_reference_coordinate(x, reference);
            let (model, report, fallbacks) = reformulate_conic(model, options);
            let nonconvex = (
                Some(BoundSide::Upper),
                Reason::Nonconvex,
                GdpHullFallbackForm::Homogeneous,
                Some(false),
            );
            let requested = quadratic == HullQuadratic::Homogeneous;
            assert_eq!(fallbacks, if requested { vec![] } else { vec![nonconvex] });

            for bits in 0..16 {
                let [a, b, c, e] = [1, 2, 4, 8].map(|bit| f64::from(bits & bit != 0));
                for x in [-2.0, -1.0, 0.0, 0.5, 1.0, 1.5, 2.0] {
                    let expected = a + b == 1.0
                        && c + e == a
                        && (a == 0.0 || x * x + 3.0 * x * c <= 4.0)
                        && (b == 0.0 || x >= 1.0);
                    let values = lift(&model, &report, &[x, a, b, c, e]);
                    assert_eq!(
                        satisfied(&model, &values),
                        expected,
                        "{quadratic:?} reference={reference} bits={bits} x={x}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_perspective_request_without_nonlinear_rows_prefers_cones() {
    use oximo_gdp::{GdpHullFallbackForm::Homogeneous, GdpHullQuadraticFallbackReason as Reason};

    let model = Model::<Conic>::new("requested perspective");
    variable!(model, -2.0 <= x <= 2.0);
    objective!(model, Feasibility);
    boolean_variable!(model, a);
    boolean_variable!(model, b);
    disjunction!(model, [a, b]);
    disjunct_constraint!(model, a, 1.0 <= x * x <= 2.25);
    disjunct_constraint!(model, b, x * x + x == 0.0);
    disjunct_constraint!(model, b, x * x - x * x + x <= 0.0);

    let hull = Hull::default().with_quadratic(HullQuadratic::Perspective);
    let (model, report, fallbacks) = reformulate_conic(model, hull);
    assert_eq!(
        fallbacks,
        [
            (Some(BoundSide::Lower), Reason::NegativeConeHead, Homogeneous, Some(false)),
            (None, Reason::Equality, Homogeneous, Some(false)),
        ]
    );
    assert_eq!(report.hull_epigraphs.len(), 1);
    assert_eq!(report.hull_quadratic_losses().count(), 0);

    for (a, b) in [(1.0, 0.0), (0.0, 1.0)] {
        for x in [-2.0, -1.5, -1.0, -0.5, 0.0, 1.0, 1.5, 2.0] {
            let expected = if a == 1.0 {
                (1.0..=2.25).contains(&(x * x))
            } else {
                x * x + x == 0.0 && x <= 0.0
            };

            let values = lift_with(&model, &report, &[x, a, b], |_, s| s[0] * s[0]);
            assert_eq!(satisfied(&model, &values), expected, "x={x} a={a}");
        }
    }
}

#[test]
fn cones_without_nonlinear_rows_cover_uncopied_selectors_and_nested_big_m() {
    for quadratic in [
        HullQuadratic::default(),
        HullQuadratic::Conic(HullConeForm::Explicit),
        HullQuadratic::Auto(HullConeForm::Algebraic),
        HullQuadratic::Perspective,
    ] {
        for reference in [0.0, 0.5] {
            let model = Model::<Conic>::new("nested cones");
            variable!(model, -2.0 <= x <= 2.0);
            objective!(model, Feasibility);
            boolean_variable!(model, a);
            boolean_variable!(model, b);
            boolean_variable!(model, c);
            boolean_variable!(model, e);
            disjunction!(model, [a, b]);
            let nested = disjunction!(model, nested, [c, e], parent = a);
            disjunct_constraint!(model, a, x * x - 2.0 * c.binary() <= 1.0);
            disjunct_constraint!(model, c, x * x - x <= 0.75);
            disjunct_constraint!(model, b, x >= 1.0);

            let options = GdpReformulationOptions::new(Hull::default().with_quadratic(quadratic))
                .with_method(nested, BigM::default())
                .with_hull_reference_coordinate(x, reference);
            let (model, report, fallbacks) = reformulate_conic(model, options);
            assert_eq!(fallbacks, [], "{quadratic:?}");
            assert_eq!(report.hull_epigraphs.len(), 2);
            assert_eq!(report.hull_epigraphs[0].source.index(), 0);
            assert_eq!(report.hull_epigraphs[1].source.index(), 1);

            let algebraic = quadratic == HullQuadratic::Auto(HullConeForm::Algebraic);
            assert_eq!(model.num_soc_constraints(), if algebraic { 0 } else { 2 });

            for bits in 0..16 {
                let [a, b, c, e] = [1, 2, 4, 8].map(|bit| f64::from(bits & bit != 0));
                for x in [-2.0, -1.0, -0.5, 0.0, 1.0, 1.5, 1.75, 2.0] {
                    let expected = a + b == 1.0
                        && c + e == a
                        && (a == 0.0 || x * x - 2.0 * c <= 1.0)
                        && (c == 0.0 || x * x - x <= 0.75)
                        && (b == 0.0 || x >= 1.0);
                    let values = lift_with(&model, &report, &[x, a, b, c, e], |_, s| s[0] * s[0]);
                    assert_eq!(
                        satisfied(&model, &values),
                        expected,
                        "{quadratic:?} reference={reference} bits={bits} x={x}"
                    );
                }
            }
        }
    }
}

#[test]
fn nested_rows_without_a_cone_are_reported_without_nonlinear_rows() {
    use oximo_gdp::{GdpHullFallbackForm::Homogeneous, GdpHullQuadraticFallbackReason as Reason};

    let build = |hull| {
        let model = Model::<Conic>::new("nested loss");
        variable!(model, -2.0 <= x <= 2.0);
        variable!(model, -1e308 <= w <= 1e308);
        objective!(model, Feasibility);
        boolean_variable!(model, a);
        boolean_variable!(model, b);
        boolean_variable!(model, c);
        boolean_variable!(model, e);
        disjunction!(model, [a, b]);
        let nested = disjunction!(model, nested, [c, e], parent = a);
        let row = disjunct_constraint!(model, c, x * x + 2.0 * w <= 4.0);
        let options = GdpReformulationOptions::new(hull)
            .with_method(nested, BigM::default())
            .with_big_m(row, BigMValues::upper(1e3));
        (model, options)
    };

    let (model, options) = build(Hull::default());
    let (_, report, fallbacks) = reformulate_conic(model, options);
    assert_eq!(
        fallbacks,
        [(Some(BoundSide::Upper), Reason::UnboundedEpigraph, Homogeneous, Some(true))]
    );
    assert_eq!(report.hull_quadratic_fallbacks[0].source.index(), 0);
    assert!(report.hull_quadratic_fallbacks[0].is_loss());

    let (model, options) = build(Hull::default());
    let report = model.untyped_to_reformulated_gdp_model(options).unwrap();
    assert_eq!(report.gdp_reformulations()[0].hull_quadratic_fallbacks, []);
}

#[test]
fn quadratic_overflow_without_nonlinear_rows_is_an_error() {
    for quadratic in [
        HullQuadratic::Perspective,
        HullQuadratic::Homogeneous,
        HullQuadratic::Conic(HullConeForm::Explicit),
        HullQuadratic::Conic(HullConeForm::Algebraic),
        HullQuadratic::Auto(HullConeForm::Explicit),
        HullQuadratic::Auto(HullConeForm::Algebraic),
    ] {
        let model = Model::<Conic>::new("overflow");
        variable!(model, -1.0 <= x <= 1.0);
        boolean_variable!(model, a);
        disjunct_constraint!(model, a, 1e308 * (x * x) + 1e308 * (x * x) <= 1.0);
        let source = model.to_string();

        let hull = Hull::default().with_quadratic(quadratic);
        let error = model.reformulate_gdp(hull).unwrap_err();
        assert_eq!(error, GdpError::NumericOverflow, "{quadratic:?}");
        assert!(model.has_unreformulated_gdp());
        assert_eq!(model.to_string(), source);
    }
}

oximo_solver::profile! {
    #[derive(Debug)]
    struct NonlinearUpper;
    name = "nonlinear <= rows";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarNonlinear in [LessThan] => native;
    SingleVariable in [Integer, Binary] => native;
    operators = all;
}

oximo_solver::profile! {
    #[derive(Debug)]
    struct MixedUpper;
    name = "quadratic rows and nonlinear <= rows";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval] => native;
    ScalarNonlinear in [LessThan] => native;
    VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    SingleVariable in [Integer, Binary] => native;
    operators = all;
}

fn perspective_limit(epsilon: f64, y: f64) -> f64 {
    y * (epsilon + (1.0 - epsilon) * y)
}

fn copy_is_feasible(
    model: &Model,
    report: &GdpReformulationReport,
    row: usize,
    (indicator, y): (BooleanId, f64),
    z: f64,
) -> bool {
    let copy = report.hull_variables.iter().find(|c| c.indicator == Some(indicator)).unwrap();
    let binary = model.gdp().booleans[indicator.index()].binary;
    let mut values = vec![0.0; model.num_variables()];
    values[binary.index()] = y;
    values[copy.generated.index()] = z;

    let arena = model.arena();
    let constraints = model.constraints();
    report.rows[row].constraints.iter().all(|id| {
        let id = id.algebraic().expect("algebraic row");
        let row = &constraints.algebraic()[id.index()];
        let value = evaluate(&arena, row.lhs, &&values[..]).unwrap();
        value >= row.lower - 1e-12 && value <= row.upper + 1e-12
    })
}

#[test]
fn a_perspective_needs_nonlinear_rows_only_in_its_own_set() {
    fn check<T: GdpTarget>(model: Model<T>, profile: &oximo_solver::SolverProfile) {
        let epsilon = 0.1;
        let indicator = model.gdp().booleans[0].binary;
        let hull = Hull::default().with_epsilon(epsilon).with_quadratic(HullQuadratic::Perspective);
        let report = model.reformulate_gdp(hull).unwrap();
        let support = profile.check_model(&model);
        assert!(support.is_supported(), "{support}");
        assert!(report.hull_epigraphs.is_empty());
        assert_eq!(report.hull_quadratic_fallbacks, []);
        assert_eq!(model.num_soc_constraints(), 0);

        let model = model.into_untyped();
        let a = model.gdp().booleans.iter().position(|b| b.binary == indicator).unwrap();
        let a = BooleanId(u32::try_from(a).unwrap());
        let limit = perspective_limit(epsilon, 0.5).sqrt();
        assert!(limit > 0.5, "the cone would require `z <= 0.5`");
        assert!(copy_is_feasible(&model, &report, 0, (a, 0.5), limit - 1e-6));
        assert!(!copy_is_feasible(&model, &report, 0, (a, 0.5), limit + 1e-6));
    }

    macro_rules! model {
        ($target:ty) => {{
            let model = Model::<$target>::new("nonlinear upper row");
            {
                variable!(model, -2.0 <= x <= 2.0);
                objective!(model, Feasibility);
                boolean_variable!(model, a);
                a.context().add_constraint("disk", (x * x).into_nonlinear().le(1.0));
            }
            model
        }};
    }
    check(model!(NonlinearUpper), NonlinearUpper::static_profile());
    check(model!(MixedUpper), MixedUpper::static_profile());
}

#[test]
fn each_side_of_a_range_uses_a_form_of_its_own_set() {
    use oximo_gdp::{GdpHullFallbackForm::Homogeneous, GdpHullQuadraticFallbackReason as Reason};

    let model = Model::<MixedUpper>::new("range");
    variable!(model, -2.0 <= x <= 2.0);
    objective!(model, Feasibility);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, 0.25 <= x * x <= 1.0);

    let epsilon = 0.1;
    let hull = Hull::default().with_epsilon(epsilon).with_quadratic(HullQuadratic::Perspective);
    let report = model.reformulate_gdp(hull).unwrap();
    let support = MixedUpper::static_profile().check_model(&model);
    assert!(support.is_supported(), "{support}");
    assert_eq!(report.rows[0].constraints.len(), 2);
    let [fallback] = report.hull_quadratic_fallbacks[..] else { panic!("{report}") };
    assert_eq!(
        (fallback.side, fallback.reason, fallback.used),
        (Some(BoundSide::Lower), Reason::NegativeConeHead, Homogeneous)
    );

    let a = a.id();
    let model = model.into_untyped();
    let upper = perspective_limit(epsilon, 0.5).sqrt();
    let feasible = |z| copy_is_feasible(&model, &report, 0, (a, 0.5), z);
    assert!(!feasible(0.25 - 1e-6) && feasible(0.25 + 1e-6));
    assert!(feasible(upper - 1e-6) && !feasible(upper + 1e-6));
}
