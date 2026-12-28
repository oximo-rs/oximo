#![expect(clippy::many_single_char_names)]

use oximo_core::prelude::*;
use oximo_mosek::{Mosek, MosekOptions, solve};
use oximo_solver::{
    PersistentSolver, Requirement, RequirementEntity, Solver, SolverError, TerminationStatus,
};

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-6, "actual={actual}, expected={expected}");
}

#[test]
fn lp_range_duals_reduced_costs_and_maximization() {
    let model = Model::untyped("lp");
    variable!(model, x >= 0.0);
    variable!(model, y >= 0.0);
    constraint!(model, band, 1.0 <= x + y <= 3.0);
    objective!(model, Max, 3.0 * x + y + 2.0);

    let result = solve(&model, &MosekOptions::default()).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    close(result.value_of(x).unwrap().unwrap(), 3.0);
    close(result.value_of(y).unwrap().unwrap(), 0.0);
    close(result.objective().unwrap(), 11.0);
    close(
        result
            .dual_of(
                model.require_scalar_dual_handle(model.constraint_handle("band").unwrap()).unwrap(),
            )
            .unwrap()
            .unwrap(),
        3.0,
    );
    close(result.reduced_costs.get(y.var_id().unwrap()).unwrap(), -2.0);
}

#[test]
fn milp_and_quadratic_model_classes() {
    let milp = Model::untyped("milp");
    variable!(milp, x, Bin);
    variable!(milp, y, Bin);
    constraint!(milp, cap, 2.0 * x + 3.0 * y <= 4.0);
    objective!(milp, Max, 3.0 * x + 4.0 * y);
    let result = solve(&milp, &MosekOptions::default()).unwrap();
    close(result.value_of(x).unwrap().unwrap(), 0.0);
    close(result.value_of(y).unwrap().unwrap(), 1.0);

    let qp = Model::untyped("qp");
    variable!(qp, qx >= 0.0);
    variable!(qp, qy >= 0.0);
    constraint!(qp, sum, qx + qy == 1.0);
    objective!(qp, Min, qx.powi(2) + qy.powi(2));
    let result = solve(&qp, &MosekOptions::default()).unwrap();
    close(result.value_of(qx).unwrap().unwrap(), 0.5);
    close(result.value_of(qy).unwrap().unwrap(), 0.5);
    close(result.objective().unwrap(), 0.5);

    let miqp = Model::untyped("miqp");
    variable!(miqp, 0.0 <= z <= 5.0, Int);
    objective!(miqp, Min, (z - 2.2).powi(2));
    let result = solve(&miqp, &MosekOptions::default()).unwrap();
    close(result.value_of(z).unwrap().unwrap(), 2.0);
    close(result.objective().unwrap(), 0.04);
}

#[test]
fn qcp_and_miqcp() {
    let qcp = Model::untyped("qcp");
    variable!(qcp, x >= 0.0);
    constraint!(qcp, ball, (x - 2.0).powi(2) <= 1.0);
    objective!(qcp, Min, x);
    let result = solve(&qcp, &MosekOptions::default()).unwrap();
    close(result.value_of(x).unwrap().unwrap(), 1.0);

    let miqcp = Model::untyped("miqcp");
    variable!(miqcp, 0.0 <= z <= 4.0, Int);
    constraint!(miqcp, ball, (z - 2.0).powi(2) <= 1.0);
    objective!(miqcp, Max, z);
    let result = solve(&miqcp, &MosekOptions::default()).unwrap();
    close(result.value_of(z).unwrap().unwrap(), 3.0);
}

#[test]
fn explicit_detected_and_mixed_integer_socp() {
    let explicit = Model::untyped("explicit");
    variable!(explicit, x);
    variable!(explicit, y);
    variable!(explicit, t >= 0.0);
    constraint!(explicit, fix_x, x == 3.0);
    constraint!(explicit, fix_y, y == 4.0);
    let cone = explicit.add_soc_constraint("cone", [x, y], t);
    objective!(explicit, Min, t);
    let result = solve(&explicit, &MosekOptions::default()).unwrap();
    close(result.value_of(t).unwrap().unwrap(), 5.0);
    close(result.soc_dual_of(cone).unwrap().unwrap().standard_bound().unwrap(), 1.0);

    let detected = Model::untyped("detected");
    variable!(detected, dx);
    variable!(detected, dy);
    variable!(detected, dt >= 0.0);
    constraint!(detected, fix_x, dx == 3.0);
    constraint!(detected, fix_y, dy == 4.0);
    constraint!(detected, cone, dx.powi(2) + dy.powi(2) <= dt.powi(2));
    objective!(detected, Min, dt);
    let result = solve(&detected, &MosekOptions::default()).unwrap();
    close(result.value_of(dt).unwrap().unwrap(), 5.0);

    let mixed = Model::untyped("mixed_socp");
    variable!(mixed, 3.0 <= ix <= 3.0, Int);
    variable!(mixed, iy);
    variable!(mixed, it >= 0.0);
    constraint!(mixed, fix_y, iy == 4.0);
    mixed.add_soc_constraint("cone", [ix, iy], it);
    objective!(mixed, Min, it);
    let result = solve(&mixed, &MosekOptions::default()).unwrap();
    close(result.value_of(it).unwrap().unwrap(), 5.0);
}

#[test]
fn infeasible_unbounded_and_public_solver_trait() {
    let infeasible = Model::untyped("infeasible");
    variable!(infeasible, x);
    constraint!(infeasible, lo, x >= 1.0);
    constraint!(infeasible, hi, x <= 0.0);
    objective!(infeasible, Min, x);
    let result = solve(&infeasible, &MosekOptions::default()).unwrap();
    assert_eq!(result.termination, TerminationStatus::Infeasible);
    assert!(!result.has_solution());

    let unbounded = Model::untyped("unbounded");
    variable!(unbounded, y);
    objective!(unbounded, Min, y);
    let result = solve(&unbounded, &MosekOptions::default()).unwrap();
    assert_eq!(result.termination, TerminationStatus::Unbounded);

    let mut solver = Mosek;
    let result = solver.solve(&infeasible, &MosekOptions::default()).unwrap();
    assert_eq!(solver.name(), "MOSEK");
    assert_eq!(result.solver_name.as_deref(), Some("MOSEK"));
}

#[test]
fn feasibility_model_returns_a_point() {
    let model = Model::untyped("feasibility");
    variable!(model, x);
    constraint!(model, bounds, 2.0 <= x <= 3.0);
    objective!(model, Feasibility);

    let result = solve(&model, &MosekOptions::default()).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((2.0..=3.0).contains(&result.value_of(x).unwrap().unwrap()));
    close(result.objective().unwrap(), 0.0);
}

#[test]
fn unsupported_nonlinear_and_semi_domains() {
    let nonlinear = Model::untyped("nonlinear");
    variable!(nonlinear, x);
    objective!(nonlinear, Min, x.sin());
    assert!(matches!(
        solve(&nonlinear, &MosekOptions::default()),
        Err(SolverError::IncompatibleModel(report)) if report.errors.iter().any(|diagnostic|
            diagnostic.requirement == Requirement::objective::<ScalarFunctionData<Nonlinear>>())
    ));

    let mixed_nonlinear = Model::untyped("mixed_nonlinear");
    variable!(mixed_nonlinear, z, Int);
    objective!(mixed_nonlinear, Min, z.sin());
    assert!(matches!(
        solve(&mixed_nonlinear, &MosekOptions::default()),
        Err(SolverError::IncompatibleModel(report)) if report.errors.iter().any(|diagnostic|
            diagnostic.requirement == Requirement::objective::<ScalarFunctionData<Nonlinear>>())
    ));

    let semi = Model::untyped("semi");
    variable!(semi, s <= 10.0, SemiCont(2.0));
    objective!(semi, Min, s);
    let error = solve(&semi, &MosekOptions::default()).unwrap_err();
    assert!(matches!(error, SolverError::IncompatibleModel(report) if report.errors.iter().any(|d|
            d.requirement == Requirement::pair::<oximo_core::SingleVariable, oximo_core::SemiContinuous>()
                && d.origins.iter().any(|origin|
                    origin.entity == RequirementEntity::Variable(s.var_id().unwrap())))));

    let semi_integer = Model::untyped("semi_integer");
    variable!(semi_integer, si <= 10.0, SemiInt(2.0));
    objective!(semi_integer, Min, si);
    let error = solve(&semi_integer, &MosekOptions::default()).unwrap_err();
    assert!(matches!(error, SolverError::IncompatibleModel(report) if report.errors.iter().any(|d|
            d.requirement == Requirement::pair::<oximo_core::SingleVariable, oximo_core::SemiInteger>()
                && d.origins.iter().any(|origin|
                    origin.entity == RequirementEntity::Variable(si.var_id().unwrap())))));
}

#[test]
fn unsupported_sos_reports_explicit_reformulation_hint() {
    let model = Model::untyped("mosek_sos");
    variable!(model, 0.0 <= x <= 1.0);
    variable!(model, 0.0 <= y <= 1.0);
    objective!(model, Max, x + y);
    let choice = sos_constraint!(model, choice, SOS1, [x, y]);

    let error = solve(&model, &MosekOptions::default()).unwrap_err();
    assert!(
        matches!(&error, SolverError::IncompatibleModel(report)
        if report.errors.len() == 1
            && report.errors[0].requirement == Requirement::sos(SosType::Sos1)
            && report.errors[0].constraint() == Some(choice.id())),
        "{error}"
    );
    assert!(error.to_string().contains("Model::to_reformulated_sos_model"));
}

#[test]
fn native_indicators_cover_active_inactive_equality_and_range() {
    for (fixed, expected) in [(1.0, 3.0), (0.0, 10.0)] {
        let model = Model::untyped("indicator");
        variable!(model, b, Binary);
        variable!(model, 0.0 <= x <= 10.0);
        constraint!(model, fix, b == fixed);
        indicator_constraint!(model, cap, b == 1 => x <= 3.0);
        objective!(model, Max, x);
        let result = solve(&model, &MosekOptions::default()).unwrap();
        close(result.value_of(x).unwrap().unwrap(), expected);
    }

    let model = Model::untyped("indicator_forms");
    variable!(model, b, Binary);
    variable!(model, -10.0 <= x <= 10.0);
    variable!(model, -10.0 <= y <= 10.0);
    constraint!(model, fix, b == 0.0);
    indicator_constraint!(model, equal, b == 0 => x == 2.0);
    indicator_constraint!(model, band, b == 0 => -1.0 <= y <= 4.0);
    objective!(model, Max, x + y);
    let result = solve(&model, &MosekOptions::default()).unwrap();
    close(result.value_of(x).unwrap().unwrap(), 2.0);
    close(result.value_of(y).unwrap().unwrap(), 4.0);
}

#[test]
fn mosek_reports_nonconvex_quadratic_data() {
    let model = Model::untyped("nonconvex");
    variable!(model, -1.0 <= x <= 1.0);
    objective!(model, Min, -x.powi(2));
    let error = solve(&model, &MosekOptions::default()).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("MOSEK:"), "{message}");
    assert!(
        message.to_ascii_lowercase().contains("convex")
            || message.to_ascii_lowercase().contains("semidefinite"),
        "{message}"
    );
}

#[test]
fn branch_limit_keeps_constructed_incumbent() {
    let model = Model::untyped("limited_mip");
    let items = Set::range(0..40);
    variable!(model, x[i in items], Bin);
    for i in 0..40 {
        model.set_initial(x[i], 0.0).unwrap();
    }
    constraint!(
        model,
        capacity,
        sum!(f64::from(u32::try_from(i % 9 + 3).unwrap()) * x[i] for i in 0..40) <= 105.0
    );
    objective!(
        model,
        Max,
        sum!(f64::from(u32::try_from(i * 17 % 31 + 1).unwrap()) * x[i] for i in 0..40)
    );

    let options =
        MosekOptions::default().presolve_use(mosek::Presolvemode::OFF).mio_max_num_branches(0);
    let result = solve(&model, &options).unwrap();
    assert_eq!(result.termination, TerminationStatus::NodeLimit);
    assert!(result.has_solution());
    // With zero allowed branches MOSEK may stop after constructing an incumbent,
    // before a best bound or relative gap has been computed.
}

#[test]
fn persistent_updates_linear_objective_and_bounds() {
    let model = Model::untyped("persistent_lp");
    param!(model, price = 1.0);
    variable!(model, 0.0 <= x <= 10.0);
    objective!(model, Max, price * x);

    let mut solver = Mosek.persistent();
    for (coefficient, upper) in [(1.0, 10.0), (3.0, 4.0), (2.0, 7.0)] {
        price.set_param_value(coefficient).unwrap();
        model.unfix_var(x.var_id().unwrap(), 0.0, upper).unwrap();
        let resident = solver.solve(&model, &MosekOptions::default()).unwrap();
        let cold = Mosek.solve(&model, &MosekOptions::default()).unwrap();
        assert_eq!(resident.termination, TerminationStatus::Optimal);
        close(resident.value_of(x).unwrap().unwrap(), cold.value_of(x).unwrap().unwrap());
        close(resident.objective().unwrap(), cold.objective().unwrap());
    }
}

#[test]
fn persistent_rebuilds_after_linear_row_change() {
    let model = Model::untyped("persistent_rebuild");
    param!(model, capacity = 5.0);
    variable!(model, x >= 0.0);
    constraint!(model, cap, x <= capacity);
    objective!(model, Max, x);

    let mut solver = Mosek.persistent();
    for bound in [5.0, 2.0, 9.0] {
        capacity.set_param_value(bound).unwrap();
        let resident = solver.solve(&model, &MosekOptions::default()).unwrap();
        let cold = Mosek.solve(&model, &MosekOptions::default()).unwrap();
        close(resident.value_of(x).unwrap().unwrap(), cold.value_of(x).unwrap().unwrap());
        close(resident.objective().unwrap(), cold.objective().unwrap());
    }
}

#[test]
fn rotated_soc_explicit_and_detected_with_vector_dual() {
    // min u + v
    // s.t.  x^2 + y^2 <= 2 u v,
    // x = y = 1.
    // Optimum 2 at u = v = 1.
    let build = |explicit: bool| {
        let m = Model::untyped("rsoc");
        variable!(m, x);
        variable!(m, y);
        variable!(m, u >= 0.0);
        variable!(m, v >= 0.0);
        m.fix(x, 1.0).unwrap();
        m.fix(y, 1.0).unwrap();
        let handle = if explicit {
            Some(m.add_rotated_soc_constraint("r", [x, y], u, v))
        } else {
            constraint!(m, r, x * x + y * y <= 2.0 * u * v);
            None
        };
        objective!(m, Min, u + v);
        (m, handle)
    };

    let (explicit, handle) = build(true);
    assert!(explicit.signature().is_second_order_conic());
    assert!(!explicit.signature().has_discrete_variables());

    let result = solve(&explicit, &MosekOptions::default()).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);

    close(result.objective().unwrap(), 2.0);
    let z = result.soc_dual_of(handle.unwrap()).unwrap().expect("vector dual").as_slice().to_vec();
    assert_eq!(z.len(), 4);
    assert!((z[0] - 1.0).abs() < 1e-5 && (z[1] - 1.0).abs() < 1e-5, "{z:?}");
    assert!(2.0 * z[0] * z[1] >= z[2] * z[2] + z[3] * z[3] - 1e-6, "{z:?}");

    let (detected, _) = build(false);
    let result = solve(&detected, &MosekOptions::default()).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    close(result.objective().unwrap(), 2.0);
}

#[test]
fn rotated_soc_persistent_parameter_update() {
    let m = Model::untyped("rsoc param");
    variable!(m, x);
    variable!(m, u >= 0.0);
    variable!(m, v >= 0.0);
    param!(m, p = 1.0);
    m.fix(x, 1.0).unwrap();
    m.add_rotated_soc_constraint("r", [p * x], u, v);
    objective!(m, Min, u + v);

    let mut solver = Mosek.persistent();
    let first = solver.solve(&m, &MosekOptions::default()).unwrap();
    close(first.objective().unwrap(), 2.0 * 0.5f64.sqrt());
    m.set_param(p, 2.0).unwrap();
    let second = solver.solve(&m, &MosekOptions::default()).unwrap();
    close(second.objective().unwrap(), 2.0 * 2.0f64.sqrt());
}

#[test]
fn rotated_soc_with_constant_head() {
    // min t
    // s.t. x^2 <= 2 t * 1, x = 3  =>  t = 4.5.
    let m = Model::untyped("rsoc_constant_head");
    variable!(m, x);
    variable!(m, t);
    m.fix(x, 3.0).unwrap();
    let cone = soc_constraint!(m, r, [x] in rotated(t, 1.0));
    objective!(m, Min, t);
    let result = solve(&m, &MosekOptions::default()).unwrap();
    close(result.objective().unwrap(), 4.5);
    let z = result.soc_dual_of(cone).unwrap().expect("rotated dual");
    let SocHead::Rotated(zu, zv) = z.head() else { panic!("rotated dual") };
    assert!(2.0 * zu * zv >= z.terms()[0].powi(2) - 1e-6, "{z:?}");
}

fn quadratic_conflict(model: &Model) -> String {
    let options = MosekOptions::default();
    let fresh = Mosek.solve(model, &options).unwrap_err();
    let resident = Mosek.persistent().solve(model, &options).unwrap_err();
    assert_eq!(fresh.to_string(), resident.to_string());

    let SolverError::Nonlinear { location, .. } = fresh else { panic!("{fresh}") };

    location
}

#[test]
fn quadratic_terms_next_to_cones_or_indicators_are_reported() {
    let model = Model::untyped("cone and quadratic row");
    variable!(model, 0.0 <= x <= 3.0);
    variable!(model, 0.0 <= t <= 3.0);
    soc_constraint!(model, [x] <= t);
    constraint!(model, disk, x * x + t * t <= 4.0);
    objective!(model, Max, x);
    assert_eq!(quadratic_conflict(&model), "constraint \"disk\"");

    let model = Model::untyped("cone and quadratic objective");
    variable!(model, 0.0 <= x <= 3.0);
    variable!(model, 0.0 <= t <= 3.0);
    soc_constraint!(model, [x] <= t);
    objective!(model, Min, x * x - t);
    assert_eq!(quadratic_conflict(&model), "the objective");

    let model = Model::untyped("recognized cone and quadratic objective");
    variable!(model, 0.0 <= x <= 3.0);
    variable!(model, 0.0 <= t <= 3.0);
    constraint!(model, x * x <= t * t);
    objective!(model, Min, x * x - t);
    assert_eq!(quadratic_conflict(&model), "the objective");

    let model = Model::untyped("indicator and quadratic row");
    variable!(model, 0.0 <= x <= 3.0);
    variable!(model, 0.0 <= t <= 3.0);
    variable!(model, y, Bin);
    model.add_indicator_constraint("choice", y, true, x.le(1.0));
    constraint!(model, disk, x * x + t * t <= 4.0);
    objective!(model, Max, x);
    assert_eq!(quadratic_conflict(&model), "constraint \"disk\"");
}

#[test]
fn vanishing_quadratic_terms_are_accepted_next_to_cones() {
    let model = Model::untyped("vanishing terms");
    variable!(model, 0.0 <= x <= 3.0);
    variable!(model, 0.0 <= t <= 3.0);
    param!(model, p = 0.0);
    soc_constraint!(model, [x] <= t);
    constraint!(model, scaled, p * x * x + t <= 2.0);
    constraint!(model, cancelled, x * x - x * x + t <= 2.5);
    objective!(model, Max, x - p * x * x);

    let options = MosekOptions::default();
    let mut resident = Mosek.persistent();
    for _ in 0..2 {
        close(resident.solve(&model, &options).unwrap().value_of(x).unwrap().unwrap(), 2.0);
        close(Mosek.solve(&model, &options).unwrap().value_of(x).unwrap().unwrap(), 2.0);

        model.set_param(p, 0.25).unwrap();
        let error = resident.solve(&model, &options).unwrap_err();
        assert!(
            matches!(&error, SolverError::Nonlinear { location, .. } if location.contains("scaled")),
            "{error}"
        );
        assert_eq!(quadratic_conflict(&model), "constraint \"scaled\"");

        model.set_param(p, 0.0).unwrap();
    }
}

#[test]
fn inactive_quadratic_rows_do_not_conflict_with_cones() {
    let model = Model::untyped("inactive quadratic row");
    variable!(model, 0.0 <= x <= 3.0);
    variable!(model, 0.0 <= t <= 2.0);
    soc_constraint!(model, [x] <= t);
    let disk = model.add_constraint("disk", (x * x + t * t).le(1.0));
    objective!(model, Max, x);
    model.set_constraint_active(disk, false).unwrap();
    let result = Mosek.solve(&model, &MosekOptions::default()).unwrap();
    close(result.value_of(x).unwrap().unwrap(), 2.0);
}
