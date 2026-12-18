//! Explicit second-order cones declared inside disjuncts.
#![allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    reason = "exact grid points, integer activations and mathematical labels"
)]

use std::panic::{AssertUnwindSafe, catch_unwind};

use oximo_expr::evaluate;
use oximo_gdp::core::target::{ConditionInfo, ConditionResolution, ReformulationInfo, RouteKind};
use oximo_gdp::prelude::*;
use oximo_solver::{Solver, SolverError, SolverProfile, SolverResult};

const TOLERANCE: f64 = 1e-8;

fn satisfied(model: &Model, values: &[f64]) -> bool {
    let arena = model.arena();
    let value = |root: &ExprId| evaluate(&arena, *root, &values).unwrap();
    model.resolved_variables().iter().all(|v| {
        values[v.id.index()] >= v.lb - TOLERANCE && values[v.id.index()] <= v.ub + TOLERANCE
    }) && model.constraints().algebraic().iter().all(|r| {
        let value = value(&r.lhs);
        value >= r.lower - TOLERANCE && value <= r.upper + TOLERANCE
    }) && model.soc_constraints().iter().all(|cone| {
        let squares: f64 = cone.terms().iter().map(|root| value(root).powi(2)).sum();
        match cone.head() {
            SocHead::Standard(t) => {
                let t = value(&t);
                t >= -TOLERANCE && squares <= t * t + TOLERANCE
            }
            SocHead::Rotated(u, v) => {
                let (u, v) = (value(&u), value(&v));
                u >= -TOLERANCE && v >= -TOLERANCE && squares <= 2.0 * u * v + TOLERANCE
            }
        }
    })
}

fn lift(model: &Model, report: &GdpReformulationReport, source: &[f64]) -> Vec<f64> {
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
        for copy in &report.hull_variables {
            let activation = evaluate(&arena, copy.activation, &&values[..]).unwrap();
            values[copy.generated.index()] =
                activation * (values[copy.source.index()] - copy.reference);
        }
    }

    let constraints = model.constraints();
    let rows = constraints.algebraic();
    for cone in &report.soc_constraints {
        let definitions = cone
            .constraints
            .iter()
            .filter_map(|c| c.algebraic())
            .map(|id| &rows[id.index()])
            .filter(|row| row.lower == 0.0 && row.upper == 0.0);
        for (copy, row) in cone.head_copies.iter().zip(definitions) {
            let saved = values[copy.index()];
            values[copy.index()] = 0.0;
            let at_zero = evaluate(&arena, row.lhs, &&values[..]).unwrap();
            values[copy.index()] = 1.0;
            let slope = evaluate(&arena, row.lhs, &&values[..]).unwrap() - at_zero;
            values[copy.index()] = if slope == 1.0 { -at_zero } else { saved };
        }
    }
    values
}

const GRID: [f64; 9] = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0];

fn in_disk(x: f64, y: f64, (cx, cy): (f64, f64)) -> bool {
    (x - cx).powi(2) + (y - cy).powi(2) <= 0.25 + TOLERANCE
}

/// Two disjoint disks of radius 1/2, one standard and one rotated cone.
fn disks(
    model: &Model,
) -> (VariableHandle<'_>, VariableHandle<'_>, BooleanHandle<'_>, BooleanHandle<'_>) {
    variable!(model, -2.0 <= x <= 2.0);
    variable!(model, -2.0 <= y <= 2.0);
    let a = disjunct!(model, a, |d| {
        soc_constraint!(d, disk, [x - 1.0, y - 1.0] <= 0.5);
    });
    let b = disjunct!(model, b, |d| {
        // `||(x + 1, y + 1)||^2 <= 2 * 0.125 * 1`.
        soc_constraint!(d, disk, [x + 1.0, y + 1.0] in rotated(0.125, 1.0));
    });
    disjunction!(model, [a, b]);
    (x, y, a, b)
}

fn assert_exact_on_grid(model: &Model, report: &GdpReformulationReport, name: &str) {
    for (ia, ib) in [(1.0, 0.0), (0.0, 1.0)] {
        for x in GRID {
            for y in GRID {
                let expected =
                    if ia == 1.0 { in_disk(x, y, (1.0, 1.0)) } else { in_disk(x, y, (-1.0, -1.0)) };
                let values = lift(model, report, &[x, y, ia, ib]);
                assert_eq!(satisfied(model, &values), expected, "{name}: x={x} y={y} a={ia}");
            }
        }
    }
}

#[test]
fn hull_of_disjunct_cones_is_exact_at_integer_points() {
    for reference in [None, Some(0.5)] {
        for form in [None, Some(HullConeForm::Explicit), Some(HullConeForm::Algebraic)] {
            let model = Model::untyped("disks");
            let (x, y, ..) = disks(&model);
            let hull = form.map_or_else(Hull::default, |form| {
                Hull::default().with_quadratic(HullQuadratic::Conic(form))
            });
            let mut options = GdpReformulationOptions::new(hull);
            if let Some(r) = reference {
                options = options
                    .with_hull_reference_coordinate(x, r)
                    .with_hull_reference_coordinate(y, -r);
            }
            let report = model.reformulate_gdp(options).unwrap();
            let name = format!("form={form:?} reference={reference:?}");

            assert_eq!(report.soc_constraints.len(), 2, "{name}");
            if form == Some(HullConeForm::Algebraic) {
                assert_eq!(model.num_soc_constraints(), 0, "{name}");
                let counts: Vec<_> =
                    report.soc_constraints.iter().map(|c| c.constraints.len()).collect();
                assert_eq!(counts, [2, 3], "{name}");
            } else {
                assert_eq!(report.generated_soc_constraints, 0..2, "{name}");
                let socs = model.soc_constraints();
                assert!(matches!(socs[0].head(), SocHead::Standard(_)), "{name}");
                assert!(matches!(socs[1].head(), SocHead::Rotated(..)), "{name}");
                for artifacts in &report.soc_constraints {
                    assert!(
                        matches!(
                            artifacts.constraints[..],
                            [GdpGeneratedConstraint::SecondOrderCone(_)]
                        ),
                        "{name}"
                    );
                    assert_eq!(artifacts.upper_m, None, "{name}");
                }
            }
            assert!(
                model
                    .gdp()
                    .soc_constraints
                    .iter()
                    .all(|c| { c.state() == ReformulationState::Reformulated })
            );
            assert_exact_on_grid(&model, &report, &name);
        }
    }
}

#[test]
fn hull_cone_is_the_perspective_closure_at_fractional_points() {
    let model = Model::untyped("fractional cone");
    variable!(model, -2.0 <= x <= 2.0);
    variable!(model, -2.0 <= t <= 2.0);
    boolean_variable!(model, a);
    a.context().add_soc_constraint("c", [x - 1.0], t + 0.5);

    let report = model.reformulate_gdp(Hull::default()).unwrap();
    let copy = |variable: VariableHandle<'_>| {
        let id = variable.var_id().unwrap();
        report
            .hull_variables
            .iter()
            .find(|c| c.source.raw_id() == id && c.indicator.is_some())
            .unwrap()
            .generated
    };
    let (cx, ct) = (copy(x), copy(t));

    let activation = 0.5;
    let (mut inside, mut outside) = (0, 0);
    for ux in [-1.0_f64, -0.5, 0.0, 0.25, 0.5, 1.0] {
        for ut in [-1.0, -0.5, -0.25, 0.0, 0.5, 1.0] {
            let mut values = vec![0.0; model.num_variables()];
            values[x.var_id().unwrap().index()] = ux;
            values[t.var_id().unwrap().index()] = ut;
            values[a.binary().var_id().unwrap().index()] = activation;
            values[cx.index()] = ux;
            values[ct.index()] = ut;

            let closure = (ux - activation).abs() <= ut + 0.5 * activation + TOLERANCE;
            assert_eq!(satisfied(&model, &values), closure, "u=({ux}, {ut})");
            *if closure { &mut inside } else { &mut outside } += 1;
        }
    }
    assert!(inside > 0 && outside > 0);
}

#[test]
fn algebraic_cones_keep_head_signs() {
    let model = Model::untyped("signed head");
    variable!(model, -3.0 <= x <= 3.0);
    variable!(model, -3.0 <= t <= 3.0);
    boolean_variable!(model, a);
    a.context().add_soc_constraint("c", [x], t);
    let report = model
        .reformulate_gdp(
            Hull::default().with_quadratic(HullQuadratic::Conic(HullConeForm::Algebraic)),
        )
        .unwrap();
    assert_eq!(model.num_soc_constraints(), 0);
    assert!(!satisfied(&model, &lift(&model, &report, &[1.0, -2.0, 1.0])));
    assert!(satisfied(&model, &lift(&model, &report, &[1.0, 2.0, 1.0])));
    assert!(satisfied(&model, &lift(&model, &report, &[1.0, -2.0, 0.0])));
}

#[test]
fn hull_cones_are_exact_in_nested_and_enumerated_trees() {
    for enumerate in [false, true] {
        let model = Model::untyped("nested cones");
        variable!(model, -3.0 <= x <= 3.0);
        variable!(model, -3.0 <= y <= 3.0);
        let inner_a = disjunct!(model, inner_a, |d| {
            soc_constraint!(d, [x - 1.0, y] <= 1.0);
        });
        let inner_b = disjunct!(model, inner_b, |d| {
            soc_constraint!(d, [x - 2.0] in rotated(y, 1.0));
        });
        let outer = disjunct!(model, outer, |d| {
            constraint!(d, x >= 0.0);
        });
        let other = disjunct!(model, other, |d| {
            soc_constraint!(d, [x + 2.0, y + 2.0] <= 1.0);
        });
        disjunction!(model, [outer, other]);
        if enumerate {
            disjunction!(model, [inner_a, inner_b], AtLeastOne, parent = outer);
        } else {
            disjunction!(model, [inner_a, inner_b], parent = outer);
        }

        let hull = Hull::default()
            .with_inclusive_policy(HullInclusivePolicy::Enumerate { max_patterns: 16 });
        let report = model.reformulate_gdp(hull).unwrap();
        assert_eq!(report.soc_constraints.len(), 3);
        assert_eq!(model.num_soc_constraints(), report.generated_soc_constraints.len());

        for [o, other, ia, ib] in
            [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 0.0]]
        {
            if !enumerate && ia + ib > 1.0 {
                continue;
            }
            for x in [-3.0_f64, -2.0, -1.0, 0.0, 1.0, 1.5, 2.0, 3.0] {
                for y in [-3.0_f64, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0] {
                    let feasible = (o == 0.0 || x >= 0.0)
                        && (ia == 0.0 || (x - 1.0).powi(2) + y * y <= 1.0 + TOLERANCE)
                        && (ib == 0.0 || (y >= 0.0 && (x - 2.0).powi(2) <= 2.0 * y))
                        && (other == 0.0
                            || (x + 2.0).powi(2) + (y + 2.0).powi(2) <= 1.0 + TOLERANCE);
                    let values = lift(&model, &report, &[x, y, ia, ib, o, other]);
                    assert_eq!(
                        satisfied(&model, &values),
                        feasible,
                        "enumerate={enumerate} pattern={:?} x={x} y={y}",
                        [o, other, ia, ib]
                    );
                }
            }
        }
    }
}

#[test]
fn big_m_relaxes_cones_conically() {
    let model = Model::untyped("Big-M disks");
    disks(&model);
    let report = model.reformulate_gdp(BigM::default()).unwrap();

    assert_eq!(report.generated_soc_constraints, 0..2);
    assert!(model.soc_constraints().iter().all(|c| matches!(c.head(), SocHead::Standard(_))));
    assert_eq!(model.soc_constraints()[1].terms().len(), 3);

    let m = |i: usize| report.soc_constraints[i].upper_m.unwrap();
    assert_eq!(m(0).origin, BigMOrigin::Estimated);
    assert!(m(0).value >= 18.0_f64.sqrt() - 0.5 && m(0).value <= 18.0_f64.sqrt() - 0.5 + 1e-12);
    let rotated = (36.0 + 36.0 + 1.875_f64.powi(2)).sqrt() - 2.125;
    assert!(m(1).value >= rotated && m(1).value <= rotated + 1e-12);

    assert_exact_on_grid(&model, &report, "Big-M");
}

#[test]
fn big_m_cones_need_a_head_bounded_below() {
    let model = Model::untyped("free cone head");
    variable!(model, -2.0 <= x <= 2.0);
    variable!(model, t);
    let a = disjunct!(model, a, |d| {
        soc_constraint!(d, c, [x] <= t);
    });
    let b = disjunct!(model, b, |d| {
        constraint!(d, x == 0.0);
    });
    disjunction!(model, [a, b]);

    let error = model.plan_gdp(BigM::default()).unwrap_err();
    assert_eq!(error, GdpError::MissingBigM { constraint: "a::c".into(), side: BoundSide::Upper });

    let cone = model.disjunct_soc_constraint_handle("a::c").unwrap();
    let explicit = GdpReformulationOptions::new(BigM::default()).with_soc_big_m(cone, 5.0);
    assert!(model.plan_gdp(explicit).is_ok());
    let fallback = GdpReformulationOptions::new(BigM::default()).with_fallback_big_m(5.0);
    assert!(model.plan_gdp(fallback).is_ok());
}

#[test]
fn big_m_cones_are_exact_with_estimated_and_explicit_m() {
    for explicit in [None, Some(9.0)] {
        let model = Model::untyped("Big-M cone overrides");
        variable!(model, -2.0 <= x <= 2.0);
        variable!(model, -5.0 <= t <= 10.0);
        let mut cone = None;
        let a = disjunct!(model, a, |d| {
            cone = Some(d.add_soc_constraint("c", [x], t));
        });
        let b = disjunct!(model, b, |d| {
            constraint!(d, x == 0.0);
        });
        disjunction!(model, [a, b]);

        let mut options = GdpReformulationOptions::new(BigM::default());
        if let Some(m) = explicit {
            options = options.with_soc_big_m(cone.unwrap(), m);
        }
        let report = model.reformulate_gdp(options).unwrap();
        let m = report.soc_constraints[0].upper_m.unwrap();
        let (value, origin) =
            explicit.map_or((7.0, BigMOrigin::Estimated), |m| (m, BigMOrigin::Explicit));
        assert_eq!(m.origin, origin);
        assert!(m.value >= value && m.value <= value + 1e-12, "{m:?}");

        for ia in [0.0, 1.0] {
            for x in [-2.0_f64, -1.0, 0.0, 1.0, 2.0] {
                for t in [-5.0, -1.0, 0.0, 0.5, 1.0, 2.0, 10.0] {
                    let feasible = if ia == 1.0 { x.abs() <= t } else { x == 0.0 };
                    let values = lift(&model, &report, &[x, t, ia, 1.0 - ia]);
                    assert_eq!(
                        satisfied(&model, &values),
                        feasible,
                        "M={explicit:?} x={x} t={t} a={ia}"
                    );
                }
            }
        }
    }
}

#[test]
fn big_m_overrides_under_hull_parent_cover_the_source_as_written() {
    let model = Model::untyped("selector in overridden sources");
    variable!(model, -1.0 <= x <= 1.0);
    variable!(model, 0.0 <= t <= 3.0);
    boolean_variable!(model, outer);
    boolean_variable!(model, other);
    boolean_variable!(model, a);
    boolean_variable!(model, b);
    let s = a.binary();
    let cone = a.context().add_soc_constraint("c", [x - 2.0 * s], t);
    let row = disjunct_constraint!(model, a, x + 2.0 * s - 2.0 <= t);
    let nonlinear = disjunct_constraint!(model, a, x * x + 2.0 * s - 2.0 <= t);
    disjunct_constraint!(model, b, x <= 1.0);
    disjunct_constraint!(model, other, x <= 1.0);
    disjunction!(model, [outer, other]);
    let inner = disjunction!(model, [a, b], parent = outer);

    let options = GdpReformulationOptions::new(Hull::default())
        .with_method(inner, BigM::default())
        .with_soc_big_m(cone, 1.0)
        .with_big_m(row, BigMValues::upper(0.0))
        .with_big_m(nonlinear, BigMValues::upper(0.0));
    let report = model.reformulate_gdp(options).unwrap();

    for [o, ot, ia, ib] in [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]] {
        for x in [-1.0_f64, -0.5, 0.0, 0.5, 1.0] {
            for t in [0.0, 0.5, 1.0, 2.0, 3.0] {
                let feasible =
                    ia == 0.0 || ((x - 2.0).abs() <= t && x <= t && x * x <= t + TOLERANCE);
                let values = lift(&model, &report, &[x, t, o, ot, ia, ib]);
                assert_eq!(
                    satisfied(&model, &values),
                    feasible,
                    "pattern={:?} x={x} t={t}",
                    [o, ot, ia, ib]
                );
            }
        }
    }
}

#[test]
fn big_m_override_rejects_foreign_and_negative_values() {
    let first = Model::untyped("first");
    variable!(first, x);
    let mut handle = None;
    disjunct!(first, a, |d| {
        handle = Some(d.add_soc_constraint("c", [x], 1.0));
    });
    let handle = handle.unwrap();

    let second = Model::untyped("second");
    let options = GdpReformulationOptions::new(BigM::default()).with_soc_big_m(handle, 1.0);
    assert_eq!(second.plan_gdp(options).unwrap_err(), GdpError::ForeignHandle("conditional cone"));
    let options = GdpReformulationOptions::new(BigM::default()).with_soc_big_m(handle, -1.0);
    assert_eq!(first.plan_gdp(options).unwrap_err(), GdpError::InvalidBigM(-1.0));
}

#[test]
fn hull_cones_stay_cones_under_a_big_m_parent() {
    let model = Model::untyped("cone child of Big-M");
    variable!(model, -3.0 <= x <= 3.0);
    variable!(model, -3.0 <= y <= 3.0);
    let parent = disjunct!(model, parent, |_d| {});
    let other = disjunct!(model, other, |d| {
        constraint!(d, x >= 2.5);
    });
    let a = disjunct!(model, a, |d| {
        soc_constraint!(d, [x, y] <= 1.0);
    });
    let b = disjunct!(model, b, |d| {
        soc_constraint!(d, [y - 2.0] in rotated(x + 3.0, 0.5));
    });
    let top = disjunction!(model, [parent, other]);
    disjunction!(model, [a, b], parent = parent);

    let options = GdpReformulationOptions::new(Hull::default()).with_method(top, BigM::default());
    let report = model.reformulate_gdp(options).unwrap();
    assert_eq!(report.generated_soc_constraints.len(), 2);
    assert_eq!(model.num_soc_constraints(), 2);

    for [p, o, ia, ib] in [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]] {
        for x in [-3.0_f64, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0] {
            for y in [-3.0_f64, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0] {
                let feasible = (o == 0.0 || x >= 2.5)
                    && (ia == 0.0 || x * x + y * y <= 1.0 + TOLERANCE)
                    && (ib == 0.0 || (y - 2.0).powi(2) <= x + 3.0 + TOLERANCE);
                let values = lift(&model, &report, &[x, y, p, o, ia, ib]);
                assert_eq!(
                    satisfied(&model, &values),
                    feasible,
                    "pattern={:?} x={x} y={y}",
                    [p, o, ia, ib]
                );
            }
        }
    }
}

#[test]
fn active_selectors_in_cone_components_become_constants() {
    let model = Model::untyped("selector in a cone");
    variable!(model, -2.0 <= x <= 2.0);
    boolean_variable!(model, a);
    a.context().add_soc_constraint("c", [x], a.binary());
    let b = disjunct!(model, b, |d| {
        constraint!(d, x == 2.0);
    });
    disjunction!(model, [a, b]);

    let report = model.reformulate_gdp(Hull::default()).unwrap();
    for (ia, ib) in [(1.0, 0.0), (0.0, 1.0)] {
        for x in [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0] {
            let expected = if ia == 1.0 { f64::abs(x) <= 1.0 } else { x == 2.0 };
            let values = lift(&model, &report, &[x, ia, ib]);
            assert_eq!(satisfied(&model, &values), expected, "x={x} a={ia}");
        }
    }
}

#[test]
fn sealed_disjuncts_reject_cones_and_pending_cones_are_planned_later() {
    let model = Model::untyped("sealed cones");
    variable!(model, -1.0 <= x <= 1.0);
    variable!(model, -1.0 <= t <= 1.0);
    let a = disjunct!(model, a, |d| {
        soc_constraint!(d, [x] <= t + 1.0);
    });
    let first = model.reformulate_gdp(Hull::default()).unwrap();
    assert_eq!(first.soc_constraints.len(), 1);

    let edit = catch_unwind(AssertUnwindSafe(|| {
        a.context().add_soc_constraint("late", [x], 1.0);
    }));
    assert!(edit.is_err());

    let duplicate = catch_unwind(AssertUnwindSafe(|| {
        disjunct!(model, b, |d| {
            soc_constraint!(d, same, [x] <= 1.0);
            soc_constraint!(d, same, [t] <= 1.0);
        });
    }));
    assert!(duplicate.is_err());

    let model = Model::untyped("incremental cones");
    variable!(model, -1.0 <= x <= 1.0);
    disjunct!(model, a, |d| {
        soc_constraint!(d, [x] <= 1.0);
    });
    model.reformulate_gdp(Hull::default()).unwrap();
    let b = disjunct!(model, b, |d| {
        soc_constraint!(d, [x] <= 0.5);
    });
    let second = model.reformulate_gdp(Hull::default()).unwrap();
    assert_eq!(
        second.soc_constraints.iter().map(|c| c.source).collect::<Vec<_>>(),
        [DisjunctSocConstraintId(1)]
    );
    assert_eq!(model.gdp().soc_constraints[1].indicator, b.id());
    assert_eq!(model.num_soc_constraints(), 2);
}

#[test]
fn disjunct_cones_display_with_their_indicator_and_state() {
    let model = Model::untyped("cone display");
    variable!(model, x);
    variable!(model, t);
    disjunct!(model, a, |d| {
        soc_constraint!(d, c, [x - 1.0, 2.0 * t] <= t + 3.0);
        soc_constraint!(d, r, [x] in rotated(t, 2.0));
    });
    assert_eq!(
        model.display_disjunct_soc_constraint(DisjunctSocConstraintId(0)).to_string(),
        "a::c: a -> ||x - 1, 2 t|| <= t + 3 (pending)"
    );
    assert_eq!(
        model.display_disjunct_soc_constraint(DisjunctSocConstraintId(1)).to_string(),
        "a::r: a -> ||x||^2 <= 2 (t) (2), t >= 0, 2 >= 0 (pending)"
    );
    assert!(model.display_gdp().to_string().contains("  a::c: a -> ||x - 1, 2 t|| <= t + 3"));
}

/// Records the cone kinds a backend with this cone support receives.
#[derive(Debug)]
struct ConeProfile {
    soc: bool,
    rotated: bool,
    route: RouteKind,
    heads: Vec<SocKind>,
}

impl ConeProfile {
    fn native(soc: bool, rotated: bool) -> Self {
        Self { soc, rotated, route: RouteKind::Native, heads: Vec::new() }
    }
}

impl Solver for ConeProfile {
    type Options = ();

    fn name(&self) -> &str {
        "cone profile"
    }

    fn profile(&self, (): &()) -> std::borrow::Cow<'_, SolverProfile> {
        use oximo_gdp::core::{RotatedSecondOrderCone, SecondOrderCone, VectorAffineData};
        let mut profile = SolverProfile::new(self.name());
        if self.soc {
            profile = profile.with_pair::<VectorAffineData, SecondOrderCone>(self.route);
        }
        if self.rotated {
            profile = profile.with_pair::<VectorAffineData, RotatedSecondOrderCone>(self.route);
        }
        std::borrow::Cow::Owned(profile)
    }

    fn solve_core(&mut self, model: &ModelCore, (): &()) -> Result<SolverResult, SolverError> {
        model.ensure_gdp_reformulated()?;
        self.heads.extend(model.soc_constraints().iter().map(oximo_gdp::core::SocConstraint::kind));
        Ok(SolverResult { model_id: model.id(), ..SolverResult::default() })
    }
}

#[test]
fn cones_follow_the_backend_cone_support_exactly() {
    for (soc, rotated) in [(true, true), (true, false), (false, true), (false, false)] {
        for method in ["hull", "big-m", "mixed"] {
            let name = format!("soc={soc} rotated={rotated} {method}");
            let model = Model::untyped("cone support");
            disks(&model);
            variable!(model, -2.0 <= z <= 2.0);
            let c = disjunct!(model, c, |d| {
                constraint!(d, z * z <= 1.0);
            });
            let e = disjunct!(model, e, |d| {
                constraint!(d, z == 2.0);
            });
            let other = disjunction!(model, [c, e]);
            let disks = model.disjunction_handle("_gdp0").unwrap();

            let hull = Hull::default().with_quadratic(HullQuadratic::Perspective);
            let options = match method {
                "hull" => GdpReformulationOptions::new(hull),
                "big-m" => GdpReformulationOptions::new(BigM::default()),
                _ => GdpReformulationOptions::new(BigM::default())
                    .with_method(other, hull)
                    .with_method(disks, BigM::default()),
            };
            let mut solver = ConeProfile::native(soc, rotated).with_gdp(options);
            solver.solve(&model, &()).unwrap();
            let heads = solver.into_inner().heads;
            let report = &model.gdp_reformulations()[0];

            match (soc, rotated) {
                (true, true) => assert_eq!(heads.len(), 2, "{name}"),
                (true, false) => assert_eq!(heads, [SocKind::Standard; 2], "{name}"),
                (false, true) => assert_eq!(heads, [SocKind::Rotated; 2], "{name}"),
                (false, false) => {
                    assert!(heads.is_empty(), "{name}");
                    assert!(
                        report
                            .soc_constraints
                            .iter()
                            .all(|c| c.constraints.iter().all(|g| g.algebraic().is_some()))
                    );
                }
            }

            for (ia, ib) in [(1.0, 0.0), (0.0, 1.0)] {
                for (ic, ie) in [(1.0, 0.0), (0.0, 1.0)] {
                    for x in GRID {
                        for y in GRID {
                            for z in [-2.0, -1.0, 0.0, 1.0, 2.0] {
                                let expected = if ia == 1.0 {
                                    in_disk(x, y, (1.0, 1.0))
                                } else {
                                    in_disk(x, y, (-1.0, -1.0))
                                } && if ic == 1.0 { z * z <= 1.0 } else { z == 2.0 };
                                let values = lift(&model, report, &[x, y, ia, ib, z, ic, ie]);
                                assert_eq!(
                                    satisfied(&model, &values),
                                    expected,
                                    "{name}: x={x} y={y} z={z} a={ia} c={ic}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn cone_output_is_public_and_lowers_big_m_cones() {
    for method in [GdpMethod::from(BigM::default()), Hull::default().into()] {
        for output in [GdpConeOutput::Standard, GdpConeOutput::Rotated, GdpConeOutput::Algebraic] {
            let model = Model::untyped("cone output");
            disks(&model);
            let options = GdpReformulationOptions::new(method).with_cone_output(output);
            assert_eq!(options.cone_output(), output);
            let report = model.reformulate_gdp(options).unwrap();
            let kinds: Vec<_> =
                model.soc_constraints().iter().map(oximo_gdp::core::SocConstraint::kind).collect();
            match output {
                GdpConeOutput::Standard => assert_eq!(kinds, [SocKind::Standard; 2]),
                GdpConeOutput::Rotated => assert_eq!(kinds, [SocKind::Rotated; 2]),
                _ => assert_eq!(kinds, []),
            }
            assert_exact_on_grid(&model, &report, &format!("{method:?} {output:?}"));
        }
    }
}

#[test]
fn gdp_solver_keeps_a_requested_cone_output_the_backend_accepts() {
    let model = Model::untyped("requested output");
    disks(&model);
    let options =
        GdpReformulationOptions::new(Hull::default()).with_cone_output(GdpConeOutput::Standard);
    let mut solver = ConeProfile::native(true, true).with_gdp(options);
    solver.solve(&model, &()).unwrap();
    assert_eq!(solver.into_inner().heads, [SocKind::Standard; 2]);

    let model = Model::untyped("overridden output");
    disks(&model);
    let options =
        GdpReformulationOptions::new(Hull::default()).with_cone_output(GdpConeOutput::Standard);
    let mut solver = ConeProfile::native(false, true).with_gdp(options);
    solver.solve(&model, &()).unwrap();
    assert_eq!(solver.into_inner().heads, [SocKind::Rotated; 2]);
}

#[test]
fn gdp_solver_keeps_cones_only_when_the_backend_confirms_them() {
    let condition = |resolution| ConditionInfo {
        name: "ConeCondition",
        description: "the backend accepts cones only under some options",
        resolution,
    };

    let reformulation = ReformulationInfo {
        name: "ConeReformulation",
        apply: "reformulate the cones first",
        copy: "reformulate a copy of the cones first",
    };

    let unconfirmed = [
        RouteKind::NativeIf(condition(ConditionResolution::ByProfile)),
        RouteKind::NativeIf(condition(ConditionResolution::ByAlternative)),
        RouteKind::After(reformulation),
        RouteKind::NativeIfElse(condition(ConditionResolution::ByProfile), reformulation),
    ];

    for route in unconfirmed {
        let model = Model::untyped("unconfirmed cones");
        disks(&model);
        let backend = ConeProfile { route, ..ConeProfile::native(true, true) };
        let mut solver = backend.with_gdp(GdpReformulationOptions::new(Hull::default()));
        solver.solve(&model, &()).unwrap();
        assert!(solver.into_inner().heads.is_empty(), "{route:?} kept explicit cones");
        let report = &model.gdp_reformulations()[0];
        assert!(
            report
                .soc_constraints
                .iter()
                .all(|c| c.constraints.iter().all(|g| g.algebraic().is_some())),
            "{route:?}"
        );
    }

    let model = Model::untyped("backend-checked cones");
    disks(&model);
    let route = RouteKind::NativeIf(condition(ConditionResolution::ByBackend));
    let backend = ConeProfile { route, ..ConeProfile::native(true, false) };
    let mut solver = backend.with_gdp(GdpReformulationOptions::new(Hull::default()));
    solver.solve(&model, &()).unwrap();
    assert_eq!(solver.into_inner().heads, [SocKind::Standard; 2]);
}

#[test]
fn rotated_big_m_merges_cancelling_head_terms() {
    let model = Model::untyped("cancelling heads");
    variable!(model, 0.0 <= x <= 2.0);
    variable!(model, -1.0 <= w <= 1.0);
    let a = disjunct!(model, a, |d| {
        // `||(2 w, x - 2 x)|| <= x + 2 x`, so the member `-x` has radius 2.
        soc_constraint!(d, [w] in rotated(x, x));
    });
    let b = disjunct!(model, b, |_d| {});
    disjunction!(model, [a, b]);

    let report = model.reformulate_gdp(BigM::default()).unwrap();
    let m = report.soc_constraints[0].upper_m.unwrap().value;
    let expected = 8.0_f64.sqrt();
    assert!(m >= expected && m <= expected + 1e-12, "{m}");
}

#[test]
fn algebraic_big_m_cones_keep_active_cone_with_large_m() {
    for nested in [false, true] {
        let model = Model::untyped("large M algebraic cone");
        variable!(model, -1.0 <= x <= 1.0);
        variable!(model, -1e6 <= t <= 1.0);
        boolean_variable!(model, a);
        boolean_variable!(model, b);
        boolean_variable!(model, outer);
        boolean_variable!(model, other);
        a.context().add_soc_constraint("c", [x], t + 0.3);
        let inner = if nested {
            disjunct_constraint!(model, other, x <= 1.0);
            disjunction!(model, [outer, other]);
            disjunction!(model, [a, b], parent = outer)
        } else {
            disjunction!(model, [a, b])
        };
        let options = GdpReformulationOptions::new(Hull::default())
            .with_method(inner, BigM::default())
            .with_cone_output(GdpConeOutput::Algebraic);
        let report = model.reformulate_gdp(options).unwrap();
        let cone = &report.soc_constraints[0];
        assert!(cone.upper_m.unwrap().value > 1e6, "nested={nested}");
        assert_eq!(cone.head_copies.len(), 1, "nested={nested}");

        for x in [-0.3001_f64, -0.30001, -0.29999, 0.0, 0.29999, 0.30001, 0.3001] {
            let feasible = x.abs() <= 0.3;
            let values = lift(&model, &report, &[x, 0.0, 1.0, 0.0, 1.0, 0.0]);
            assert_eq!(satisfied(&model, &values), feasible, "nested={nested} x={x}");
        }
    }
}

#[test]
fn algebraic_cone_output_does_not_depend_on_call_order() {
    let explicit = Hull::default().with_quadratic(HullQuadratic::Conic(HullConeForm::Explicit));
    for later_method in [false, true] {
        let model = Model::untyped("later method");
        disks(&model);
        let disks = model.disjunction_handle("_gdp0").unwrap();
        let mut options = GdpReformulationOptions::new(Hull::default())
            .with_cone_output(GdpConeOutput::Algebraic);
        if later_method {
            options = options.with_method(disks, explicit);
        }
        let report = model.reformulate_gdp(options).unwrap();
        assert_eq!(model.num_soc_constraints(), 0, "later_method={later_method}");
        assert_exact_on_grid(&model, &report, "algebraic");
    }

    let model = Model::untyped("output changed back");
    disks(&model);
    let options = GdpReformulationOptions::new(explicit)
        .with_cone_output(GdpConeOutput::Algebraic)
        .with_cone_output(GdpConeOutput::Native);
    let report = model.reformulate_gdp(options).unwrap();
    assert_eq!(model.num_soc_constraints(), 2);
    assert_exact_on_grid(&model, &report, "native");
}

#[test]
fn source_cone_selector_terms_cancel_exactly() {
    let model = Model::untyped("cancelling selectors in a cone");
    variable!(model, -2.0 <= x <= 2.0);
    variable!(model, 0.0 <= t <= 2.0);
    boolean_variable!(model, a);
    boolean_variable!(model, other);
    boolean_variable!(model, c);
    boolean_variable!(model, sibling);
    let (sa, sc) = (a.binary(), c.binary());
    c.context().add_soc_constraint("c", [x + 1.0 + 1e16 * sc - 1e16 * sa], t);
    disjunct_constraint!(model, other, x >= 1.5);
    disjunction!(model, [a, other]);
    disjunction!(model, [c, sibling], parent = a);

    let report = model.reformulate_gdp(Hull::default()).unwrap();
    for [ia, io, ic, is] in [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]] {
        for x in [-2.0_f64, -1.0, -0.5, 0.0, 1.0, 1.5, 2.0] {
            for t in [0.0, 0.5, 1.0, 2.0] {
                let feasible = (io == 0.0 || x >= 1.5) && (ic == 0.0 || (x + 1.0).abs() <= t);
                let values = lift(&model, &report, &[x, t, ia, io, ic, is]);
                assert_eq!(
                    satisfied(&model, &values),
                    feasible,
                    "pattern={:?} x={x} t={t}",
                    [ia, io, ic, is]
                );
            }
        }
    }
}

#[test]
fn conic_big_m_covers_extreme_member_radii() {
    for radius in [1e200, 1e-200] {
        let model = Model::untyped("extreme radius");
        variable!(model, -radius <= x <= radius);
        variable!(model, 0.0 <= t <= 1.0);
        let a = disjunct!(model, a, |d| {
            soc_constraint!(d, [x] <= t);
        });
        let b = disjunct!(model, b, |_d| {});
        disjunction!(model, [a, b]);

        let report = model.reformulate_gdp(BigM::default()).unwrap();
        let m = report.soc_constraints[0].upper_m.unwrap();
        assert_eq!(m.origin, BigMOrigin::Estimated, "radius={radius}");
        assert!(m.value >= radius && m.value <= radius * (1.0 + 1e-12), "{m:?}");
    }
}

#[test]
fn head_copies_inside_hull_stages_have_finite_bounds() {
    let model = Model::untyped("head copy under enumeration");
    variable!(model, -1.0 <= x <= 1.0);
    variable!(model, 0.0 <= t <= 1.0);
    boolean_variable!(model, top);
    boolean_variable!(model, alt);
    boolean_variable!(model, mid);
    boolean_variable!(model, other);
    boolean_variable!(model, a);
    boolean_variable!(model, b);
    a.context().add_soc_constraint("c", [x], t);
    disjunct_constraint!(model, b, x >= 0.5);
    disjunct_constraint!(model, other, x <= -0.5);
    disjunct_constraint!(model, alt, t >= 0.5);
    let enumerate = HullInclusivePolicy::Enumerate { max_patterns: 8 };
    let algebraic = Hull::default()
        .with_quadratic(HullQuadratic::Conic(HullConeForm::Algebraic))
        .with_inclusive_policy(enumerate);
    let outer = disjunction!(model, [top, alt], AtLeastOne);
    disjunction!(model, [mid, other], parent = top);
    let inner = disjunction!(model, [a, b], parent = mid);
    let options = GdpReformulationOptions::new(algebraic)
        .with_method(outer, Hull::default().with_inclusive_policy(enumerate))
        .with_method(inner, BigM::default());
    let report = model.reformulate_gdp(options).unwrap();
    let cone = &report.soc_constraints[0];
    assert_eq!(cone.head_copies.len(), 1);

    let s = cone.head_copies[0].index();
    let m = cone.upper_m.unwrap().value;
    let resolved = model.resolved_variables();
    assert_eq!(resolved[s].lb, 0.0);
    assert!(resolved[s].ub >= 1.0 + m && resolved[s].ub.is_finite(), "{:?}", resolved[s]);

    let patterns = [
        [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0, 1.0, 0.0],
    ];
    for [p, q, mid, o, ia, ib] in patterns {
        for x in [-1.0_f64, -0.5, 0.0, 0.5, 1.0] {
            for t in [0.0, 0.5, 1.0] {
                let feasible = (q == 0.0 || t >= 0.5)
                    && (o == 0.0 || x <= -0.5)
                    && (ia == 0.0 || x.abs() <= t)
                    && (ib == 0.0 || x >= 0.5);
                let mut source = vec![0.0; s + 1];
                source[..8].copy_from_slice(&[x, t, p, q, mid, o, ia, ib]);
                source[s] = mid * (t + m * (1.0 - ia));
                let values = lift(&model, &report, &source);
                assert_eq!(
                    satisfied(&model, &values),
                    feasible,
                    "pattern={:?} x={x} t={t}",
                    [p, q, mid, o, ia, ib]
                );
            }
        }
    }
}

#[test]
fn hull_cone_reference_shifts_cancel_exactly() {
    let model = Model::untyped("cone reference shifts");
    variable!(model, 1e16 <= x <= 1e16 + 4.0);
    variable!(model, 1e16 <= y <= 1e16 + 4.0);
    variable!(model, 0.0 <= t <= 1.0);
    let a = disjunct!(model, a, |d| {
        soc_constraint!(d, [x - y + 0.5] <= t);
    });
    let b = disjunct!(model, b, |_d| {});
    disjunction!(model, [a, b]);

    let options = GdpReformulationOptions::new(Hull::default())
        .with_hull_reference_coordinates([(x, 1e16), (y, 1e16)]);
    let report = model.reformulate_gdp(options).unwrap();
    for (dx, dy) in [(0.0, 0.0), (0.0, 2.0), (2.0, 0.0)] {
        for t in [0.0, 0.4, 0.5, 1.0] {
            let (xv, yv) = (1e16 + dx, 1e16 + dy);
            let feasible = (dx - dy + 0.5_f64).abs() <= t;
            let values = lift(&model, &report, &[xv, yv, t, 1.0, 0.0]);
            assert_eq!(satisfied(&model, &values), feasible, "dx={dx} dy={dy} t={t}");
        }
    }
}
