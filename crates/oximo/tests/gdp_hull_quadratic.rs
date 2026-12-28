//! Exact quadratic Hull rows (GEHR and CEHR) using SCIP, Gurobi, BARON and MOSEK.
//!
//! ```text
//! cargo test -p oximo --features gdp,gurobi,baron,scip,mosek --test gdp_hull_quadratic
//! ```

#![cfg(all(
    feature = "gdp",
    any(feature = "gurobi", feature = "baron", feature = "scip", feature = "mosek")
))]

use oximo::prelude::*;

/// GEHR, and CEHR and the automatic choice with explicit and algebraic cones.
fn exact_hulls() -> [Hull; 5] {
    [
        Hull::default().with_quadratic(HullQuadratic::Homogeneous),
        Hull::default().with_quadratic(HullQuadratic::Conic(HullConeForm::Explicit)),
        Hull::default().with_quadratic(HullQuadratic::Conic(HullConeForm::Algebraic)),
        Hull::default(),
        Hull::default().with_quadratic(HullQuadratic::Auto(HullConeForm::Algebraic)),
    ]
}

/// Choose one of two disks and optimize `x + w`.
fn solve_disks(
    hull: Hull,
    reference: Option<f64>,
    solve: impl Fn(&Model, GdpReformulationOptions) -> SolverResult,
) {
    for maximize in [true, false] {
        let model = Model::untyped("two disks");

        variable!(model, -5.0 <= x <= 5.0);
        variable!(model, -5.0 <= w <= 5.0);
        let upper = disjunct!(model, upper, |d| {
            constraint!(d, (x - 1.0) * (x - 1.0) + (w - 1.0) * (w - 1.0) <= 1.0);
        });
        let left = disjunct!(model, left, |d| {
            constraint!(d, (x + 2.0) * (x + 2.0) + w * w <= 0.5);
        });
        disjunction!(model, [upper, left]);
        if maximize {
            objective!(model, Max, x + w);
        } else {
            objective!(model, Min, x + w);
        }

        let mut options = GdpReformulationOptions::new(hull);
        if let Some(r) = reference {
            options = options.with_hull_reference_coordinate(x, r);
        }

        let result = solve(&model, options);
        assert_eq!(result.termination, TerminationStatus::Optimal);
        // Generated cones are not source coordinates.
        assert!(result.soc_dual.is_empty());

        let objective = result.value_of(x).unwrap().unwrap() + result.value_of(w).unwrap().unwrap();
        let (expected, chosen) =
            if maximize { (2.0 + 2.0_f64.sqrt(), upper) } else { (-3.0, left) };
        assert!((objective - expected).abs() < 1e-4, "{hull:?}: {objective} vs {expected}");
        assert_eq!(result.boolean_value_of(chosen).unwrap(), Some(true));
    }
}

/// Choose between the hyperbolic region `y z >= 4` and the rotated cone
/// `x^2 <= y z, x >= 1`, whose Hulls are rotated cones themselves.
fn solve_rotated(
    hull: Hull,
    reference: Option<f64>,
    solve: impl Fn(&Model, GdpReformulationOptions) -> SolverResult,
) {
    for maximize in [true, false] {
        let model = Model::untyped("rotated cones");

        variable!(model, 0.0 <= x <= 4.0);
        variable!(model, 0.0 <= y <= 4.0);
        variable!(model, 0.0 <= z <= 4.0);
        let hyperbola = disjunct!(model, hyperbola, |d| {
            constraint!(d, y * z >= 4.0);
        });
        let cone = disjunct!(model, cone, |d| {
            constraint!(d, x * x <= y * z);
            constraint!(d, x >= 1.0);
        });
        disjunction!(model, [hyperbola, cone]);
        if maximize {
            objective!(model, Max, x - 0.1 * y - 0.1 * z);
        } else {
            objective!(model, Min, y + z);
        }

        let mut options = GdpReformulationOptions::new(hull);
        if let Some(r) = reference {
            options = options.with_hull_reference_coordinate(x, r);
        }

        let result = solve(&model, options);
        assert_eq!(result.termination, TerminationStatus::Optimal);

        let report = &model.gdp_reformulations()[0];
        if hull.quadratic() != HullQuadratic::Homogeneous {
            assert!(report.hull_quadratic_fallbacks.is_empty(), "{hull:?}");
        }

        let value = |v| result.value_of(v).unwrap().unwrap();
        let objective =
            if maximize { value(x) - 0.1 * value(y) - 0.1 * value(z) } else { value(y) + value(z) };
        let (expected, chosen) = if maximize { (3.6, hyperbola) } else { (2.0, cone) };
        assert!((objective - expected).abs() < 1e-4, "{hull:?}: {objective} vs {expected}");
        assert_eq!(result.boolean_value_of(chosen).unwrap(), Some(true));
    }
}

#[cfg(feature = "gurobi")]
mod gurobi {
    use super::*;
    use oximo::GurobiOptions;
    use oximo::solvers::Gurobi;

    #[test]
    fn gurobi_solves_exact_quadratic_hulls() {
        for hull in exact_hulls() {
            solve_disks(hull, None, |model, options| {
                Gurobi.with_gdp(options).solve(model, &GurobiOptions::default()).unwrap()
            });
        }
    }

    #[test]
    fn gurobi_solves_rotated_cone_hulls() {
        for hull in exact_hulls() {
            for reference in [None, Some(0.5)] {
                solve_rotated(hull, reference, |model, options| {
                    Gurobi.with_gdp(options).solve(model, &GurobiOptions::default()).unwrap()
                });
            }
        }
    }

    #[test]
    fn gurobi_solves_shifted_conic_hulls() {
        for hull in &exact_hulls()[1..] {
            for reference in [None, Some(0.5)] {
                solve_disks(*hull, reference, |model, options| {
                    Gurobi.with_gdp(options).solve(model, &GurobiOptions::default()).unwrap()
                });
            }
        }
    }
}

#[cfg(feature = "baron")]
mod baron {
    use super::*;
    use oximo::BaronOptions;
    use oximo::solvers::Baron;
    use std::time::Duration;

    #[test]
    fn baron_solves_rotated_cone_hulls() {
        for hull in exact_hulls() {
            solve_rotated(hull, Some(0.5), |model, options| {
                Baron::new()
                    .with_gdp(options)
                    .solve(model, &BaronOptions::default().time_limit(Duration::from_secs(60)))
                    .unwrap()
            });
        }
    }

    #[test]
    fn baron_solves_exact_quadratic_hulls() {
        for hull in exact_hulls() {
            solve_disks(hull, Some(0.5), |model, options| {
                Baron::new()
                    .with_gdp(options)
                    .solve(model, &BaronOptions::default().time_limit(Duration::from_secs(60)))
                    .unwrap()
            });
        }
    }
}

#[cfg(feature = "scip")]
mod scip {
    use super::*;
    use oximo::ScipOptions;
    use oximo::solvers::Scip;

    #[test]
    fn scip_solves_rotated_cone_hulls() {
        for hull in exact_hulls() {
            for reference in [None, Some(0.5)] {
                solve_rotated(hull, reference, |model, options| {
                    Scip::default().with_gdp(options).solve(model, &ScipOptions::default()).unwrap()
                });
            }
        }
    }

    #[test]
    fn scip_solves_exact_quadratic_hulls() {
        for hull in exact_hulls() {
            for reference in [None, Some(0.5)] {
                solve_disks(hull, reference, |model, options| {
                    Scip::default().with_gdp(options).solve(model, &ScipOptions::default()).unwrap()
                });
            }
        }
    }
}

#[cfg(feature = "mosek")]
mod mosek {
    use super::*;
    use oximo::MosekOptions;
    use oximo::solvers::Mosek;

    #[test]
    fn mosek_solves_rotated_cone_hulls() {
        for hull in &exact_hulls()[1..] {
            for reference in [None, Some(0.5)] {
                solve_rotated(*hull, reference, |model, options| {
                    Mosek.with_gdp(options).solve(model, &MosekOptions::default()).unwrap()
                });
            }
        }
    }

    #[test]
    fn mosek_solves_conic_hulls() {
        for hull in &exact_hulls()[1..] {
            for reference in [None, Some(0.5)] {
                solve_disks(*hull, reference, |model, options| {
                    Mosek.with_gdp(options).solve(model, &MosekOptions::default()).unwrap()
                });
            }
        }
    }

    #[test]
    fn mosek_solves_a_requested_perspective_as_a_cone() {
        let model = Model::<Mosek>::new("centered disks");
        variable!(model, -3.0 <= x <= 3.0);
        variable!(model, -3.0 <= w <= 3.0);
        let small = disjunct!(model, small, |d| {
            constraint!(d, x * x + w * w <= 1.0);
        });
        let large = disjunct!(model, large, |d| {
            constraint!(d, x * x + w * w <= 4.0);
            constraint!(d, x <= 0.0);
        });
        disjunction!(model, [small, large]);
        objective!(model, Max, x + w);

        let hull = Hull::default().with_quadratic(HullQuadratic::Perspective);
        let result = model.with_gdp(hull).solve(&MosekOptions::default()).unwrap();
        assert_eq!(result.termination, TerminationStatus::Optimal);

        let objective = result.value_of(x).unwrap().unwrap() + result.value_of(w).unwrap().unwrap();
        assert!((objective - 2.0).abs() < 1e-4, "{objective}");
        assert_eq!(result.boolean_value_of(large).unwrap(), Some(true));

        let report = &model.gdp_reformulations()[0];
        assert_eq!(report.hull_epigraphs.len(), 2);
        assert!(report.hull_quadratic_fallbacks.is_empty(), "{report}");
    }

    fn automatic_hulls() -> [Hull; 5] {
        [
            Hull::default(),
            Hull::default().with_quadratic(HullQuadratic::Auto(HullConeForm::Algebraic)),
            Hull::default().with_quadratic(HullQuadratic::Conic(HullConeForm::Explicit)),
            Hull::default().with_quadratic(HullQuadratic::Conic(HullConeForm::Algebraic)),
            Hull::default().with_quadratic(HullQuadratic::Perspective),
        ]
    }

    #[test]
    fn mosek_solves_a_disk_with_a_nested_selector() {
        for hull in automatic_hulls() {
            for reference in [0.0, 0.5] {
                let model = Model::<Mosek>::new("nested selector");
                variable!(model, -5.0 <= x <= 5.0);
                variable!(model, -5.0 <= w <= 5.0);
                boolean_variable!(model, a);
                boolean_variable!(model, b);
                boolean_variable!(model, c);
                boolean_variable!(model, e);
                disjunction!(model, [a, b]);
                disjunction!(model, [c, e], parent = a);
                disjunct_constraint!(
                    model,
                    a,
                    (x - 1.0) * (x - 1.0) + (w - 1.0) * (w - 1.0) <= 1.0 + 3.0 * c.binary()
                );
                disjunct_constraint!(model, c, w <= 1.0);
                disjunct_constraint!(model, b, (x + 2.0) * (x + 2.0) + w * w <= 0.5);
                objective!(model, Max, x + w);

                let options =
                    GdpReformulationOptions::new(hull).with_hull_reference_coordinate(x, reference);
                let result = model.with_gdp(options).solve(&MosekOptions::default());
                let result = result.unwrap_or_else(|e| panic!("{hull:?}: {e}"));
                assert_eq!(result.termination, TerminationStatus::Optimal);

                let value = |v| result.value_of(v).unwrap().unwrap();
                assert!((value(x) + value(w) - 4.0).abs() < 1e-4, "{hull:?}");
                assert_eq!(result.boolean_value_of(c).unwrap(), Some(true));

                let report = &model.gdp_reformulations()[0];
                assert!(report.hull_quadratic_fallbacks.is_empty(), "{report}");
            }
        }
    }

    #[test]
    fn mosek_solves_disks_of_a_nested_big_m_disjunction() {
        for hull in automatic_hulls() {
            for reference in [0.0, 0.5] {
                let model = Model::<Mosek>::new("nested Big-M");
                variable!(model, -5.0 <= x <= 5.0);
                variable!(model, -5.0 <= w <= 5.0);
                boolean_variable!(model, a);
                boolean_variable!(model, b);
                boolean_variable!(model, c);
                boolean_variable!(model, e);
                disjunction!(model, [a, b]);
                let nested = disjunction!(model, nested, [c, e], parent = a);
                disjunct_constraint!(
                    model,
                    c,
                    (x - 1.0) * (x - 1.0) + (w - 1.0) * (w - 1.0) <= 1.0
                );
                disjunct_constraint!(
                    model,
                    e,
                    (x - 3.0) * (x - 3.0) + (w - 3.0) * (w - 3.0) <= 0.25
                );
                disjunct_constraint!(model, b, (x + 2.0) * (x + 2.0) + w * w <= 0.5);
                objective!(model, Max, x + w);

                let options = GdpReformulationOptions::new(hull)
                    .with_method(nested, BigM::default())
                    .with_hull_reference_coordinate(x, reference);
                let result = model.with_gdp(options).solve(&MosekOptions::default());
                let result = result.unwrap_or_else(|e| panic!("{hull:?}: {e}"));
                assert_eq!(result.termination, TerminationStatus::Optimal);

                let value = |v| result.value_of(v).unwrap().unwrap();
                let expected = 6.0 + 0.5 * 2.0_f64.sqrt();
                assert!((value(x) + value(w) - expected).abs() < 1e-4, "{hull:?}");
                assert_eq!(result.boolean_value_of(e).unwrap(), Some(true));

                let report = &model.gdp_reformulations()[0];
                assert!(report.hull_quadratic_fallbacks.is_empty(), "{report}");
            }
        }
    }
}
