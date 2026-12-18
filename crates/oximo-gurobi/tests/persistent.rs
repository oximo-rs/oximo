//! Live Gurobi tests for the persistent solver handle.

use oximo_core::prelude::*;
use oximo_gurobi::{Gurobi, GurobiOptions};
use oximo_solver::{PersistentSolver, Solver, TerminationStatus};

#[test]
fn persistent_matches_cold_solve_on_objective_sweep() {
    let m = Model::untyped("pricing");
    param!(m, p1 = 0.0);
    variable!(m, x1 >= 0.0);
    variable!(m, x2 >= 0.0);
    constraint!(m, labor, 2.0 * x1 + x2 <= 100.0);
    constraint!(m, material, x1 + 3.0 * x2 <= 90.0);
    objective!(m, Max, p1 * x1 + 5.0 * x2);

    let mut solver = Gurobi.persistent();
    for price in [1.0, 1.6, 2.0, 5.0, 11.0] {
        p1.set_param_value(price).unwrap();
        let s = solver.solve(&m, &GurobiOptions::default()).expect("persistent solve");
        let c = Gurobi.solve(&m, &GurobiOptions::default()).expect("cold solve");
        assert_eq!(s.termination, TerminationStatus::Optimal, "price {price}");
        assert!((s.objective().unwrap() - c.objective().unwrap()).abs() < 1e-6, "price {price}");
        assert!((s.value_of(x1).unwrap().unwrap() - c.value_of(x1).unwrap().unwrap()).abs() < 1e-6);
        assert!((s.value_of(x2).unwrap().unwrap() - c.value_of(x2).unwrap().unwrap()).abs() < 1e-6);
    }
}

#[test]
fn persistent_rebuilds_on_constraint_rhs_change() {
    let m = Model::untyped("capacity");
    param!(m, cap = 100.0);
    variable!(m, x1 >= 0.0);
    variable!(m, x2 >= 0.0);
    constraint!(m, labor, 2.0 * x1 + x2 <= cap);
    constraint!(m, material, x1 + 3.0 * x2 <= 90.0);
    objective!(m, Max, 3.0 * x1 + 5.0 * x2);

    let mut solver = Gurobi.persistent();
    for c in [100.0, 60.0, 140.0] {
        cap.set_param_value(c).unwrap();
        let s = solver.solve(&m, &GurobiOptions::default()).expect("persistent solve");
        let cold = Gurobi.solve(&m, &GurobiOptions::default()).expect("cold solve");
        assert_eq!(s.termination, TerminationStatus::Optimal, "cap {c}");
        assert!((s.objective().unwrap() - cold.objective().unwrap()).abs() < 1e-6, "cap {c}");
    }
}

#[test]
fn persistent_bound_change_via_fix() {
    let m = Model::untyped("bounds");
    variable!(m, x1 >= 0.0);
    variable!(m, x2 >= 0.0);
    constraint!(m, labor, 2.0 * x1 + x2 <= 100.0);
    objective!(m, Max, 3.0 * x1 + 5.0 * x2);

    let mut solver = Gurobi.persistent();
    solver.solve(&m, &GurobiOptions::default()).expect("first solve");
    m.fix(x1, 10.0).unwrap();
    let s = solver.solve(&m, &GurobiOptions::default()).expect("after fix");
    let cold = Gurobi.solve(&m, &GurobiOptions::default()).expect("cold solve");
    assert_eq!(s.termination, TerminationStatus::Optimal);
    assert!((s.value_of(x1).unwrap().unwrap() - 10.0).abs() < 1e-6);
    assert!((s.objective().unwrap() - cold.objective().unwrap()).abs() < 1e-6);
}

#[test]
fn persistent_feasibility_no_objective() {
    let m = Model::untyped("feas");
    variable!(m, 0.0 <= x <= 10.0);
    variable!(m, 0.0 <= y <= 10.0);
    constraint!(m, c, x + y == 5.0);
    objective!(m, Feasibility);

    let mut solver = Gurobi.persistent();
    let r = solver.solve(&m, &GurobiOptions::default()).expect("feasibility solve");
    assert!(r.has_solution(), "termination = {:?}", r.termination);
    m.fix(x, 2.0).unwrap();
    let r2 = solver.solve(&m, &GurobiOptions::default()).expect("after fix");
    assert!(r2.has_solution());
    assert!((r2.value_of(x).unwrap().unwrap() - 2.0).abs() < 1e-6);
    assert!((r2.value_of(y).unwrap().unwrap() - 3.0).abs() < 1e-6);
}

#[test]
fn persistent_reset_rebuilds_cleanly() {
    let m = Model::untyped("reset");
    variable!(m, x1 >= 0.0);
    variable!(m, x2 >= 0.0);
    constraint!(m, labor, 2.0 * x1 + x2 <= 100.0);
    constraint!(m, material, x1 + 3.0 * x2 <= 90.0);
    objective!(m, Max, 3.0 * x1 + 5.0 * x2);

    let mut solver = Gurobi.persistent();
    solver.solve(&m, &GurobiOptions::default()).expect("first solve");
    solver.reset();
    let s = solver.solve(&m, &GurobiOptions::default()).expect("solve after reset");
    let cold = Gurobi.solve(&m, &GurobiOptions::default()).expect("cold solve");
    assert_eq!(s.termination, TerminationStatus::Optimal);
    assert!((s.objective().unwrap() - cold.objective().unwrap()).abs() < 1e-6);
    assert!((s.value_of(x1).unwrap().unwrap() - cold.value_of(x1).unwrap().unwrap()).abs() < 1e-6);
    assert!((s.value_of(x2).unwrap().unwrap() - cold.value_of(x2).unwrap().unwrap()).abs() < 1e-6);
}

#[test]
fn persistent_rebuilds_on_new_constraint() {
    let m = Model::untyped("grow");
    variable!(m, x1 >= 0.0);
    variable!(m, x2 >= 0.0);
    constraint!(m, labor, 2.0 * x1 + x2 <= 100.0);
    objective!(m, Max, 3.0 * x1 + 5.0 * x2);

    let mut solver = Gurobi.persistent();
    let first = solver.solve(&m, &GurobiOptions::default()).expect("first solve");
    assert_eq!(first.termination, TerminationStatus::Optimal);

    constraint!(m, material, x1 + 3.0 * x2 <= 90.0);
    let s = solver.solve(&m, &GurobiOptions::default()).expect("solve after new row");
    let cold = Gurobi.solve(&m, &GurobiOptions::default()).expect("cold solve");
    assert_eq!(s.termination, TerminationStatus::Optimal);
    assert!((s.objective().unwrap() - cold.objective().unwrap()).abs() < 1e-6);
    assert!((s.value_of(x1).unwrap().unwrap() - cold.value_of(x1).unwrap().unwrap()).abs() < 1e-6);
    assert!((s.value_of(x2).unwrap().unwrap() - cold.value_of(x2).unwrap().unwrap()).abs() < 1e-6);
}

#[test]
fn persistent_milp_objective_sweep() {
    let m = Model::untyped("knap");
    param!(m, v0 = 1.0);
    variable!(m, x0 >= 0.0, Int);
    variable!(m, x1 >= 0.0, Int);
    constraint!(m, cap, 3.0 * x0 + 4.0 * x1 <= 12.0);
    objective!(m, Max, v0 * x0 + 5.0 * x1);

    let mut solver = Gurobi.persistent();
    for v in [1.0, 2.0, 7.0] {
        v0.set_param_value(v).unwrap();
        let s = solver.solve(&m, &GurobiOptions::default()).expect("persistent solve");
        let cold = Gurobi.solve(&m, &GurobiOptions::default()).expect("cold solve");
        assert_eq!(s.termination, TerminationStatus::Optimal, "v {v}");
        assert!((s.objective().unwrap() - cold.objective().unwrap()).abs() < 1e-6, "v {v}");
    }
}

#[test]
fn persistent_nonlinear_refresh_in_lazy_update_mode() {
    let model = Model::untyped("lazy_refresh");
    param!(model, price = 1.0);
    variable!(model, x, lb = 0.0, ub = 2.0);
    variable!(model, y, lb = 0.0, ub = 2.0);
    constraint!(model, budget, x.exp() + (y - price).abs() <= 4.0);
    objective!(model, Min, (x - price).abs() - y + 0.1 * y.exp());

    let options = GurobiOptions::default().update_mode(0);
    let mut solver = Gurobi.persistent();
    for value in [1.0, 0.5, 1.5] {
        price.set_param_value(value).unwrap();
        let s = solver.solve(&model, &options).expect("persistent lazy solve");
        let cold = Gurobi.solve(&model, &options).expect("cold lazy solve");
        assert_eq!(s.termination, TerminationStatus::Optimal, "price {value}");
        assert!((s.objective().unwrap() - cold.objective().unwrap()).abs() < 1e-3, "price {value}");
    }
}
