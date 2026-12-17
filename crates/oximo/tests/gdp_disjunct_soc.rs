//! Explicit cones inside disjuncts, relaxed by Hull and conic Big-M, using
//! SCIP, Gurobi, BARON and MOSEK.
//!
//! ```text
//! cargo test -p oximo --features gdp,gurobi,baron,scip,mosek --test gdp_disjunct_soc
//! ```

#![cfg(all(
    feature = "gdp",
    any(feature = "gurobi", feature = "baron", feature = "scip", feature = "mosek")
))]

use oximo::prelude::*;

/// Hull with explicit and algebraic cones, and conic Big-M.
fn methods() -> [GdpMethod; 3] {
    [
        Hull::default().into(),
        Hull::default().with_quadratic(HullQuadratic::Conic(HullConeForm::Algebraic)).into(),
        BigM::default().into(),
    ]
}

/// Choose one of two disks, written as a standard and a rotated cone, and
/// optimize `x + w`.
fn solve_disks(
    method: GdpMethod,
    reference: Option<f64>,
    solve: impl Fn(&Model, GdpReformulationOptions) -> SolverResult,
) {
    for maximize in [true, false] {
        let model = Model::untyped("two cone disks");

        variable!(model, -5.0 <= x <= 5.0);
        variable!(model, -5.0 <= w <= 5.0);
        let upper = disjunct!(model, upper, |d| {
            soc_constraint!(d, [x - 1.0, w - 1.0] <= 1.0);
        });
        let left = disjunct!(model, left, |d| {
            // `(x + 2)^2 + w^2 <= 2 * 0.25 * 1`.
            soc_constraint!(d, [x + 2.0, w] in rotated(0.25, 1.0));
        });
        disjunction!(model, [upper, left]);
        if maximize {
            objective!(model, Max, x + w);
        } else {
            objective!(model, Min, x + w);
        }

        let mut options = GdpReformulationOptions::new(method);
        if let Some(r) = reference {
            options = options.with_hull_reference_coordinate(x, r);
        }

        let result = solve(&model, options);
        assert_eq!(result.termination, TerminationStatus::Optimal, "{method:?}");
        // Generated cones are not source coordinates.
        assert!(result.soc_dual.is_empty());

        let objective = result.value_of(x).unwrap().unwrap() + result.value_of(w).unwrap().unwrap();
        let (expected, chosen) =
            if maximize { (2.0 + 2.0_f64.sqrt(), upper) } else { (-3.0, left) };
        assert!((objective - expected).abs() < 1e-4, "{method:?}: {objective} vs {expected}");
        assert_eq!(result.boolean_value_of(chosen).unwrap(), Some(true));
    }
}

#[cfg(feature = "gurobi")]
mod gurobi {
    use super::*;
    use oximo::GurobiOptions;
    use oximo::solvers::Gurobi;

    #[test]
    fn gurobi_solves_disjunct_cones() {
        for method in methods() {
            for reference in [None, Some(0.5)] {
                solve_disks(method, reference, |model, options| {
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
    fn baron_solves_disjunct_cones() {
        for method in methods() {
            solve_disks(method, Some(0.5), |model, options| {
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
    fn scip_solves_disjunct_cones() {
        for method in methods() {
            for reference in [None, Some(0.5)] {
                solve_disks(method, reference, |model, options| {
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
    fn mosek_solves_disjunct_cones() {
        for method in methods() {
            for reference in [None, Some(0.5)] {
                solve_disks(method, reference, |model, options| {
                    Mosek.with_gdp(options).solve(model, &MosekOptions::default()).unwrap()
                });
            }
        }
    }
}
