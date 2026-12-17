//! Integration test for the BARON backend's multi-solution support.
//!
//! Shells out to a BARON installation, so compiled and run only with
//! `--features baron`:
//! ```
//! cargo test -p oximo --features baron --test solve_baron
//! ```

#![cfg(feature = "baron")]

use std::time::Duration;

use oximo::BaronOptions;
use oximo::prelude::*;
use oximo::solvers::Baron;

#[test]
fn baron_enumerates_multiple_solutions() {
    // A MILP with many feasible solutions. With `NumSol > 1`
    // BARON enumerates distinct solutions, which the backend parses into the
    // result's solution pool (best first).
    let m = Model::<Baron>::new("multi");
    let items = Set::range(0..4usize);
    variable!(m, x[i in items], Bin);
    constraint!(m, cap, sum!(x[i] for i in items) <= 2.0);
    objective!(m, Max, sum!(x[i] for i in items));

    let opts = BaronOptions::default().num_sol(10).time_limit(Duration::from_secs(60));
    let r = Baron::new().solve(&m, &opts).unwrap();
    assert_eq!(r.termination, TerminationStatus::Optimal);
    assert!(r.result_count() > 1, "expected multiple solutions, got {}", r.result_count());
    assert!(r.node_count.is_some());
    assert!(r.raw_status.as_deref().is_some_and(|status| status.contains("completion")));

    assert!((r.objective().unwrap() - 2.0).abs() < 1e-4, "best obj={:?}", r.objective());
    for s in &r.solutions {
        let chosen: f64 = (0..4).filter_map(|i| s.value_of_idx(&x, i).unwrap()).sum();
        assert!(chosen <= 2.0 + 1e-4, "infeasible point: sum={chosen}");
    }
}

#[test]
fn baron_lp_duals_and_reduced_costs() {
    // min x + 2y  s.t.  x + y >= 5,  x, y >= 0
    // Optimal: (x, y) = (5, 0), obj 5, dual of c = 1, rc(x) = 0, rc(y) = 1.
    let m = Model::<Baron>::new("lp_dual");
    variable!(m, x >= 0.0);
    variable!(m, y >= 0.0);
    let cap = constraint!(m, cap, x + y >= 5.0);
    objective!(m, Min, x + 2.0 * y);

    let opts = BaronOptions::default().want_dual(true).time_limit(Duration::from_secs(30));
    let result = Baron::new().solve(&m, &opts).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((result.objective().unwrap() - 5.0).abs() < 1e-6);
    assert!((result.value_of(x).unwrap().unwrap() - 5.0).abs() < 1e-6);

    let dual = result.dual_of(cap).expect("matching model").expect("dual missing for cap");
    assert!((dual - 1.0).abs() < 1e-6, "dual={dual}");

    let rc = |v: VariableHandle<'_>| result.reduced_costs.get(v.var_id().unwrap());
    let rcx = rc(x).expect("reduced cost missing for x");
    let rcy = rc(y).expect("reduced cost missing for y");
    assert!(rcx.abs() < 1e-6, "reduced_cost(x)={rcx}");
    assert!((rcy - 1.0).abs() < 1e-6, "reduced_cost(y)={rcy}");
}

#[test]
fn baron_accepts_per_constraint_convexity_hint() {
    let m = Model::<Baron>::new("convex_hint");
    variable!(m, -1.0 <= x <= 1.0);
    variable!(m, -1.0 <= y <= 1.0);
    let disk = constraint!(m, disk, x.powi(2) + y.powi(2) <= 1.0);
    objective!(m, Min, x + y);

    let options =
        BaronOptions::default().convex_equations([disk]).time_limit(Duration::from_secs(30));
    let result = Baron::new().solve(&m, &options).expect("solve with convex-equation hint");

    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((result.objective().unwrap() + std::f64::consts::SQRT_2).abs() < 1e-4);
}

#[test]
fn baron_milp_duals_at_best_point() {
    // max 2a + 3b  s.t.  a + b <= 1,  a, b binary.
    // Optimal: (0, 1), obj 3.
    let m = Model::<Baron>::new("milp_dual");
    variable!(m, a, Bin);
    variable!(m, b, Bin);
    let cap = constraint!(m, cap, a + b <= 1.0);
    objective!(m, Max, 2.0 * a + 3.0 * b);

    let opts = BaronOptions::default().want_dual(true).time_limit(Duration::from_secs(30));
    let result = Baron::new().solve(&m, &opts).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((result.objective().unwrap() - 3.0).abs() < 1e-6);
    assert!(result.dual_of(cap).unwrap().is_some(), "dual missing for cap");
    assert!(!result.reduced_costs.is_empty(), "reduced costs missing");
}

#[test]
#[expect(clippy::many_single_char_names)]
fn baron_soc_dual_matches_norm_form_multiplier() {
    // min x + y  s.t.  ||(x, y)||_2 <= 1 (explicit SOC, lowered to squared
    // rows). KKT: z0 = ||grad obj|| = sqrt(2), the soc0 row's price is
    // rescaled by 2 * bound_value.
    let m = Model::<Baron>::new("socp_dual");
    variable!(m, -10.0 <= x <= 10.0);
    variable!(m, -10.0 <= y <= 10.0);
    variable!(m, t >= 0.0);
    m.fix(t, 1.0).unwrap();
    let disk = m.add_soc_constraint("disk", [x, y], t);
    objective!(m, Min, x + y);
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());

    let opts = BaronOptions::default().want_dual(true).time_limit(Duration::from_secs(30));
    let r = Baron::new().solve(&m, &opts).unwrap();
    assert!(r.has_solution());
    assert!((r.objective().unwrap() + std::f64::consts::SQRT_2).abs() < 1e-4);
    let z0 = r
        .soc_dual_of(disk)
        .expect("matching model")
        .expect("SOC dual missing")
        .standard_bound()
        .expect("standard cone");
    assert!((z0 - std::f64::consts::SQRT_2).abs() < 1e-3, "z0 = {z0}");
}

#[test]
fn baron_iis_pinpoints_conflicting_constraints() {
    // Infeasible: x >= 2 and x <= 1 cannot both hold. BARON's CompIIS reports the two
    // conflicting rows. The backend maps them back to their ConstraintIds.
    let m = Model::<Baron>::new("iis");
    variable!(m, x >= 0.0);
    let floor = constraint!(m, floor, x >= 2.0);
    let ceil = constraint!(m, ceil, x <= 1.0);
    objective!(m, Min, x);

    let opts = BaronOptions::default().time_limit(Duration::from_secs(30));
    let iis = Baron::new().compute_iis(&m, &opts).expect("compute_iis");
    assert!(!iis.is_empty());
    assert!(iis.constraints.contains(&floor.row_id()), "floor missing from IIS: {iis:?}");
    assert!(iis.constraints.contains(&ceil.row_id()), "ceil missing from IIS: {iis:?}");

    let report = iis.report(&m).to_string();
    assert!(report.contains("floor") && report.contains("ceil"), "{report}");
}

#[test]
fn baron_iis_errors_on_feasible_model() {
    let m = Model::<Baron>::new("feasible");
    variable!(m, 0.0 <= x <= 10.0);
    constraint!(m, c, x <= 5.0);
    objective!(m, Min, x);

    let opts = BaronOptions::default().time_limit(Duration::from_secs(30));
    let err = Baron::new().compute_iis(&m, &opts).unwrap_err();
    match err {
        SolverError::Backend(msg) => assert!(msg.contains("not infeasible"), "{msg}"),
        other => panic!("expected Backend error, got {other:?}"),
    }
}

#[test]
#[expect(clippy::many_single_char_names)]
fn baron_rotated_soc_with_vector_dual() {
    // min u + v  s.t.  x^2 + y^2 <= 2 u v, x = y = 1.
    // Optimum 2 at u = v = 1.
    let m = Model::<Baron>::new("rsocp");
    variable!(m, x);
    variable!(m, y);
    variable!(m, 0.0 <= u <= 10.0);
    variable!(m, 0.0 <= v <= 10.0);
    m.fix(x, 1.0).unwrap();
    m.fix(y, 1.0).unwrap();
    let cone = m.add_rotated_soc_constraint("r", [x, y], u, v);
    objective!(m, Min, u + v);
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());

    let opts = BaronOptions::default().want_dual(true).time_limit(Duration::from_secs(30));
    let r = Baron::new().solve(&m, &opts).unwrap();
    assert!(r.has_solution());
    assert!((r.objective().unwrap() - 2.0).abs() < 1e-4);

    let z = r.soc_dual_of(cone).unwrap().expect("vector dual").as_slice().to_vec();
    assert_eq!(z.len(), 4);
    assert!(
        z.iter().zip([1.0, 1.0, -1.0, -1.0]).all(|(a, b)| (a - b).abs() < 1e-3),
        "expected [1, 1, -1, -1], got {z:?}"
    );
}

#[test]
fn baron_rotated_soc_constant_head_and_dual_cone() {
    // min t  s.t.  x^2 <= 2 t * 1, x = 3  =>  t = 4.5.
    let m = Model::<Baron>::new("rsocp_constant_head");
    variable!(m, -10.0 <= x <= 10.0);
    variable!(m, -10.0 <= t <= 10.0);
    m.fix(x, 3.0).unwrap();
    let cone = soc_constraint!(m, r, [x] in rotated(t, 1.0));
    objective!(m, Min, t);

    let opts = BaronOptions::default().want_dual(true).time_limit(Duration::from_secs(30));
    let r = Baron::new().solve(&m, &opts).unwrap();
    assert!((r.objective().unwrap() - 4.5).abs() < 1e-4, "{:?}", r.objective());

    if let Some(z) = r.soc_dual_of(cone).unwrap() {
        let SocHead::Rotated(zu, zv) = z.head() else { panic!("rotated dual") };
        assert!(zu >= 0.0 && zv >= 0.0);
        assert!(2.0 * zu * zv >= z.terms()[0].powi(2) - 1e-4, "{z:?}");
    }

    let m = Model::<Baron>::new("rsocp_negative_head");
    variable!(m, -10.0 <= x <= 10.0);
    variable!(m, -10.0 <= t <= 10.0);
    soc_constraint!(m, r, [x] in rotated(t, -1.0));
    objective!(m, Min, t);

    let error = Baron::new().solve(&m, &opts).unwrap_err();
    assert!(error.to_string().contains("negative constant head"), "{error}");
}
