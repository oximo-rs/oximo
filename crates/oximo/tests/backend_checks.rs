//! `Solver::solve` does not check the model itself: every backend's
//! `solve_core` must reject what its profile rejects, before any native setup
//! or external execution, with the diagnostics `validate_model` reports.
#![cfg(any(
    feature = "highs",
    feature = "clarabel",
    feature = "gurobi",
    feature = "mosek",
    feature = "pounce",
    feature = "scip",
    feature = "scip-system",
    feature = "gams",
    feature = "baron",
))]
use oximo::prelude::*;
#[cfg(feature = "clarabel")]
use oximo::solvers::Clarabel;
#[cfg(feature = "highs")]
use oximo::solvers::Highs;

/// `solve_core` and `solve` both fail with the structural errors that
/// `validate_model` reports.
fn rejects<S: Solver>(solver: &mut S, options: &S::Options, model: &Model) {
    let expected = solver.validate_model(model, options);
    assert!(!expected.errors.is_empty(), "{expected}");
    let error = solver.solve_core(model.core(), options).unwrap_err();
    let SolverError::IncompatibleModel(report) = &error else {
        panic!("expected an incompatible-model error, got {error}");
    };
    assert!(!report.errors.is_empty(), "{report}");
    for diagnostic in &report.errors {
        assert!(
            expected.errors.iter().any(|e| e.requirement == diagnostic.requirement
                && e.constraint() == diagnostic.constraint()),
            "{report}\nis not part of\n{expected}"
        );
    }
    let through_solve = solver.solve(model, options).unwrap_err();
    assert_eq!(through_solve.to_string(), error.to_string());
}

#[cfg(any(
    feature = "highs",
    feature = "gurobi",
    feature = "pounce",
    feature = "scip",
    feature = "scip-system",
    feature = "gams",
    feature = "baron",
))]
fn psd_model() -> Model {
    let m = Model::untyped("psd");
    variable!(m, x);
    psd_constraint!(m, SymmetricMatrix::from_upper_triangle(1, [x]));
    objective!(m, Min, x);
    m
}

#[cfg(feature = "highs")]
#[test]
fn highs_checks_in_solve_core() {
    let quadratic_row = Model::untyped("quadratic row");
    variable!(quadratic_row, 0.0 <= x <= 2.0);
    constraint!(quadratic_row, x * x <= 4.0);
    objective!(quadratic_row, Min, x);
    for model in [&quadratic_row, &psd_model()] {
        rejects(&mut Highs, &HighsOptions::default(), model);
        rejects(&mut Highs.persistent(), &HighsOptions::default(), model);
    }
}

/// A typed model admits the indicator through the explicit Big-M route; the
/// unreformulated indicator is caught by the backend's own check.
#[cfg(feature = "highs")]
#[test]
fn highs_rejects_an_unreformulated_indicator_on_a_typed_model() {
    let model = Model::<Highs>::new("indicator");
    variable!(model, 0.0 <= x <= 10.0);
    variable!(model, z, Bin);
    model.add_indicator_constraint("on", z, true, x.le(3.0));
    objective!(model, Max, x);
    for error in [
        Highs.solve(&model, &HighsOptions::default()).unwrap_err(),
        Highs.persistent().solve(&model, &HighsOptions::default()).unwrap_err(),
    ] {
        assert!(error.to_string().contains("reformulate_indicators"), "{error}");
    }
}

#[cfg(feature = "clarabel")]
#[test]
fn clarabel_checks_in_solve_core() {
    let integer = Model::untyped("integer");
    variable!(integer, 0.0 <= x <= 2.0, Int);
    objective!(integer, Min, x);
    rejects(&mut Clarabel, &ClarabelOptions::default(), &integer);
    rejects(&mut Clarabel.persistent(), &ClarabelOptions::default(), &integer);
}

#[cfg(feature = "mosek")]
#[test]
fn mosek_checks_the_psd_conflict_in_solve_core() {
    let m = Model::untyped("psd with integers");
    variable!(m, x);
    variable!(m, 0.0 <= n <= 3.0, Int);
    psd_constraint!(m, SymmetricMatrix::from_upper_triangle(1, [x]));
    objective!(m, Min, x + n);
    rejects(&mut oximo::solvers::Mosek, &MosekOptions::default(), &m);
    rejects(&mut oximo::solvers::Mosek.persistent(), &MosekOptions::default(), &m);
}

#[cfg(feature = "gurobi")]
#[test]
fn gurobi_checks_in_solve_core() {
    rejects(&mut oximo::solvers::Gurobi, &GurobiOptions::default(), &psd_model());
    rejects(&mut oximo::solvers::Gurobi.persistent(), &GurobiOptions::default(), &psd_model());
}

#[cfg(feature = "pounce")]
#[test]
fn pounce_checks_in_solve_core() {
    rejects(&mut oximo::solvers::Pounce, &PounceOptions::default(), &psd_model());
    rejects(&mut oximo::solvers::Pounce.persistent(), &PounceOptions::default(), &psd_model());
}

#[cfg(any(feature = "scip", feature = "scip-system"))]
#[test]
fn scip_checks_in_solve_core() {
    let options = oximo::ScipOptions::default();
    rejects(&mut oximo::solvers::Scip::default(), &options, &psd_model());
    rejects(&mut oximo::solvers::Scip::default().persistent(), &options, &psd_model());
}

/// The selected sub-solver narrows the profile: CPLEX does not take the
/// `DNLP` model type a nonsmooth objective needs. The check runs before GAMS
/// is executed.
#[cfg(feature = "gams")]
#[test]
fn gams_checks_the_sub_solver_in_solve_core() {
    let m = Model::untyped("nonsmooth");
    variable!(m, x);
    objective!(m, Min, x.abs());
    let mut gams = oximo::solvers::Gams::with_exec("missing-gams-executable");
    rejects(&mut gams, &GamsOptions::default().solver(oximo::GamsSolver::Cplex), &m);
    rejects(&mut gams, &GamsOptions::default(), &psd_model());
}

#[cfg(feature = "baron")]
#[test]
fn baron_checks_before_external_execution() {
    let mut baron = oximo::solvers::Baron::with_exec("missing-baron-executable");
    rejects(&mut baron, &BaronOptions::default(), &psd_model());
}
