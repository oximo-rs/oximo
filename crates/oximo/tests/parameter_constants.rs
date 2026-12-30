//! Functions of parameters are constants in every solver class.

#![cfg(any(
    feature = "highs",
    feature = "clarabel",
    feature = "gurobi",
    feature = "mosek",
    feature = "pounce",
    feature = "scip",
    feature = "gams",
    feature = "baron",
    feature = "io",
))]
#![allow(dead_code, reason = "each feature uses some of the helpers")]

use oximo_core::prelude::*;
use oximo_solver::Solver;

const KINDS: [&str; 8] = [
    "row",
    "logarithm",
    "objective",
    "quadratic",
    "indicator",
    "cone member",
    "cone head",
    "matrix",
];

/// Use functions of `p` in the place named `kind`, where solvers read linear or
/// quadratic coefficients. Returns the optimum for a given `p`.
fn build(m: &Model, p: Expr<'_, oximo_expr::ParameterDegree>, kind: &str) -> fn(f64) -> f64 {
    match kind {
        "row" => {
            variable!(m, 0.0 <= x <= 100.0);
            constraint!(m, row, x / p >= 1.0);
            objective!(m, Min, p.sqrt() * x);
            |p| p * p.sqrt()
        }
        "logarithm" => {
            variable!(m, 0.0 <= x <= 100.0);
            constraint!(m, row, p.log() * x >= 1.0);
            objective!(m, Min, x);
            |p| 1.0 / p.ln()
        }
        "objective" => {
            variable!(m, 8.0 <= x <= 100.0);
            objective!(m, Min, x / p);
            |p| 8.0 / p
        }
        "quadratic" => {
            variable!(m, 2.0 <= x <= 100.0);
            objective!(m, Min, x * x / p);
            |p| 4.0 / p
        }
        "indicator" => {
            variable!(m, 0.0 <= x <= 100.0);
            variable!(m, b, Bin);
            indicator_constraint!(m, on, b == 1 => x / p >= 1.0);
            constraint!(m, force, b >= 1.0);
            objective!(m, Min, x);
            |p| p
        }
        "cone member" => {
            variable!(m, 8.0 <= x <= 100.0);
            variable!(m, 0.0 <= t <= 100.0);
            soc_constraint!(m, cone, [x / p] <= t);
            objective!(m, Min, t);
            |p| 8.0 / p
        }
        "cone head" => {
            variable!(m, 0.0 <= x <= 100.0);
            variable!(m, 1.0 <= y <= 100.0);
            soc_constraint!(m, cone, [y] <= x / p);
            objective!(m, Min, x);
            |p| p
        }
        "matrix" => {
            variable!(m, 1.0 <= x <= 100.0);
            psd_constraint!(m, SymmetricMatrix::from_upper_triangle(1, [x / p - 1.0]));
            objective!(m, Min, x);
            |p| p
        }
        _ => unreachable!(),
    }
}

/// Solve every supported model, and return how many there are.
fn check<S: Solver>(mut solver: S, options: &S::Options, nonlinear: bool) -> usize {
    let mut supported = 0;
    for kind in KINDS {
        let model = Model::untyped(kind);
        param!(model, p = 4.0);
        let optimum = build(&model, p, kind);
        if !solver.validate_model(&model, options).errors.is_empty() {
            continue;
        }

        supported += 1;
        for value in [4.0, 0.0, 2.0] {
            p.set_param_value(value).unwrap();
            let result = solver.solve(&model, options);
            if value == 0.0 {
                let solved = result.is_ok_and(|result| result.objective().is_some());
                assert!(nonlinear || !solved, "{kind}");
                continue;
            }

            let objective = result.unwrap_or_else(|e| panic!("{kind}: {e}")).objective();
            let expected = optimum(value);
            assert!(
                objective.is_some_and(|objective| (objective - expected).abs() < 1e-3),
                "{kind} at {value}: {objective:?} instead of {expected}"
            );
        }
    }

    supported
}

/// The number of models each backend supports is checked, so that none is
/// skipped by accident.
macro_rules! backend {
    ($feature:literal, $test:ident, $solver:ident, $options:ident, $supported:literal, $nonlinear:literal) => {
        #[cfg(feature = $feature)]
        #[test]
        fn $test() {
            use oximo::{solvers::$solver, $options};
            assert_eq!(check($solver::default(), &$options::default(), $nonlinear), $supported);
        }
    };
    ($feature:literal, $test:ident, $solver:ident, $options:ident, $supported:literal, $nonlinear:literal, persistent) => {
        #[cfg(feature = $feature)]
        #[test]
        fn $test() {
            use oximo::{solvers::$solver, $options};
            use oximo_solver::PersistentSolver as _;
            assert_eq!(check($solver::default(), &$options::default(), $nonlinear), $supported);
            assert_eq!(
                check($solver::default().persistent(), &$options::default(), $nonlinear),
                $supported
            );
        }
    };
}

backend!("highs", highs, Highs, HighsOptions, 4, false, persistent);
backend!("clarabel", clarabel, Clarabel, ClarabelOptions, 6, false, persistent);
backend!("gurobi", gurobi, Gurobi, GurobiOptions, 7, false, persistent);
backend!("mosek", mosek, Mosek, MosekOptions, 8, false, persistent);
backend!("pounce", pounce, Pounce, PounceOptions, 6, true, persistent);
backend!("scip", scip, Scip, ScipOptions, 7, true, persistent);
backend!("gams", gams, Gams, GamsOptions, 6, false);
backend!("baron", baron, Baron, BaronOptions, 6, false);

/// Whether `format` can represent the model named `kind`.
fn exports(format: &str, kind: &str) -> bool {
    match kind {
        "row" | "logarithm" | "objective" | "quadratic" => true,
        "indicator" => format != "nl",
        "cone member" | "cone head" | "matrix" => false,
        _ => unreachable!(),
    }
}

#[cfg(feature = "io")]
#[test]
fn exporters() {
    use oximo_io::{to_lp_string, to_mps_string, to_nl_string};
    for kind in KINDS {
        let model = Model::untyped(kind);
        param!(model, p = 4.0);
        build(&model, p, kind);
        for value in [4.0, 0.0, 2.0] {
            p.set_param_value(value).unwrap();
            for (format, result) in [
                ("lp", to_lp_string(&model)),
                ("mps", to_mps_string(&model)),
                ("nl", to_nl_string(&model)),
            ] {
                if value != 0.0 {
                    let error = result.as_ref().err();
                    assert_eq!(
                        result.is_ok(),
                        exports(format, kind),
                        "{format} {kind} at {value}: {error:?}"
                    );
                } else if format != "nl" {
                    assert!(result.is_err(), "{format} {kind} at {value}");
                }
            }
        }
    }
}

#[cfg(feature = "io")]
#[test]
fn mps_rejects_overflowing_right_hand_sides() {
    use oximo_io::{IoError, to_mps_string};
    for kind in ["upper", "lower", "equality", "range", "indicator"] {
        let model = Model::untyped(kind);
        variable!(model, x);
        variable!(model, b, Bin);
        param!(model, p = 708.0);
        objective!(model, Min, x);
        let offset = p.exp();
        match kind {
            "upper" => {
                constraint!(model, row, x - offset <= 1e308);
            }
            "lower" => {
                constraint!(model, row, x + offset >= -1e308);
            }
            "equality" => {
                constraint!(model, row, x - offset == 1e308);
            }
            "range" => {
                constraint!(model, row, 0.0 <= x - offset <= 1e308);
            }
            _ => {
                indicator_constraint!(model, row, b == 1 => x - offset <= 1e308);
            }
        }

        let bound = (1e308 + 708.0_f64.exp()) * if kind == "lower" { -1.0 } else { 1.0 };
        let output = to_mps_string(&model).unwrap();
        let expected = ["RHS", "row", &bound.to_string()];
        assert!(output.lines().any(|line| line.split_whitespace().eq(expected)), "{output}");

        p.set_param_value(709.0).unwrap();
        let result = to_mps_string(&model);
        assert!(matches!(result, Err(IoError::InvalidNumber { .. })), "{kind}: {result:?}");
    }
}

#[cfg(feature = "io")]
#[test]
fn large_coefficients_are_exported() {
    use oximo_io::{to_lp_string, to_mps_string, to_nl_string};
    let model = Model::untyped("large coefficients");
    variable!(model, 0.0 <= x <= 1.0);
    param!(model, w[_i in 0..1500] = 1.5);
    let flat = sum!(model, w[i] for i in 0..1500);
    let mut looped = w[0] + 0.0;
    for i in 1..1500 {
        looped += w[i];
    }

    constraint!(model, cube, flat.powi(3) * x <= 1.0);
    constraint!(model, quotient, x / looped <= 1.0);
    objective!(model, Max, x);
    let total = 2_250.0_f64;
    for output in [to_lp_string(&model).unwrap(), to_mps_string(&model).unwrap()] {
        for coefficient in [total.powi(3), 1.0 / total] {
            assert!(
                output.split_whitespace().any(|word| word.parse::<f64>().is_ok_and(|value| (value
                    / coefficient
                    - 1.0)
                    .abs()
                    < 1e-9)),
                "{coefficient} in {output}"
            );
        }
    }

    assert!(to_nl_string(&model).unwrap().len() < 1000);
}
