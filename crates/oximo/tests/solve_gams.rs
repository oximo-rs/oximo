//! Integration tests for the GAMS backend.
//!
//! These tests shell out to a GAMS installation and are therefore
//! compiled and run only when `--features gams` is passed.  Each test
//! mirrors the corresponding HiGHS test in `solve.rs` so that regressions
//! are caught on both backends.
//!
//! Run with:
//! ```
//! cargo test -p oximo --features gams --test solve_gams
//! ```

#![cfg(feature = "gams")]

use std::time::Duration;

use oximo::gams::{
    GamsConoptOptions, GamsCplexOptions, GamsGurobiOptions, GamsHighsOptions, GamsHighsSolver,
    GamsSolverConfig,
};
use oximo::prelude::*;
use oximo::solvers::Gams;

#[test]
fn gams_lp_canonical() {
    let m = Model::<Gams>::new("lp");
    variable!(m, x >= 0.0);
    variable!(m, 0.0 <= y <= 4.0);
    constraint!(m, c1, x + 2.0 * y <= 14.0);
    constraint!(m, c2, 3.0 * x - y >= 0.0);
    constraint!(m, c3, x - y <= 2.0);
    objective!(m, Max, 3.0 * x + 4.0 * y);

    let opts = GamsOptions::default().time_limit(Duration::from_secs(60));
    let result = Gams::new().solve(&m, &opts).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((result.objective().unwrap() - 34.0).abs() < 1e-4, "obj={:?}", result.objective());
    assert!((result.value_of(x).unwrap().unwrap() - 6.0).abs() < 1e-4);
    assert!((result.value_of(y).unwrap().unwrap() - 4.0).abs() < 1e-4);
    assert_eq!(result.dual_status, DualStatus::FeasiblePoint);
    assert_eq!(result.best_bound, result.objective());
    assert_eq!(result.gap, None);
    assert!(result.raw_status.as_deref().is_some_and(|status| status.contains("modelstat=1")));
    assert!(result.solver_version.as_deref().is_some_and(|version| !version.is_empty()));
}

#[test]
fn gams_lp_duals_and_reduced_costs() {
    // max x  s.t.  x <= 5,  x >= 0
    // Optimal: x = 5, dual of (x <= 5) = +/-1.0, reduced cost of x = 0.
    let m = Model::<Gams>::new("lp_dual");
    variable!(m, x >= 0.0);
    let c = constraint!(m, cap, x <= 5.0);
    objective!(m, Max, x);

    let opts = GamsOptions::default().time_limit(Duration::from_secs(30));
    let result = Gams::new().solve(&m, &opts).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((result.objective().unwrap() - 5.0).abs() < 1e-6);

    let d = result.dual_of(c).expect("matching model").expect("dual missing for cap constraint");
    assert!((d.abs() - 1.0).abs() < 1e-6, "dual={d}");

    // Only one variable in the model -> VarId(0).
    let rc = result.reduced_costs.get(VarId(0)).expect("reduced cost missing for x");
    assert!(rc.abs() < 1e-6, "reduced_cost(x)={rc}");
}

#[test]
fn gams_nlp_duals_at_local_point() {
    // min exp(x)  s.t.  x >= 1
    // Optimum: x = 1, obj e. KKT: exp(x) = lambda => dual of (x >= 1) = +/-e,
    // reduced cost of x = 0.
    let m = Model::<Gams>::new("nlp_dual");
    variable!(m, -10.0 <= x <= 10.0);
    let cap = constraint!(m, cap, x >= 1.0);
    objective!(m, Min, x.exp());

    let opts = GamsOptions::default()
        .solver(GamsSolverConfig::Conopt(GamsConoptOptions::default()))
        .time_limit(Duration::from_secs(30));
    let result = Gams::new().solve(&m, &opts).unwrap();
    assert!(
        result.has_solution(),
        "termination={:?}, primal={:?}",
        result.termination,
        result.primal_status
    );
    assert!((result.objective().unwrap() - std::f64::consts::E).abs() < 1e-5);
    assert!((result.value_of(x).unwrap().unwrap() - 1.0).abs() < 1e-5);

    let dual = result.dual_of(cap).expect("matching model").expect("dual missing for cap");
    assert!((dual.abs() - std::f64::consts::E).abs() < 1e-5, "dual={dual}");
    let rc = result.reduced_costs.get(VarId(0)).expect("reduced cost missing for x");
    assert!(rc.abs() < 1e-5, "reduced_cost(x)={rc}");
}

#[test]
fn gams_continuous_abs_routes_to_dnlp() {
    let m = Model::<Gams>::new("dnlp_abs");
    variable!(m, -10.0 <= x <= 10.0);
    objective!(m, Min, (x - 2.0).abs());

    let result = Gams::new().solve(&m, &GamsOptions::default()).unwrap();
    assert!(result.has_solution(), "termination={:?}", result.termination);
    assert!((result.value_of(x).unwrap().unwrap() - 2.0).abs() < 1e-5);
    assert!(result.objective().unwrap().abs() < 1e-5);
}

#[test]
fn gams_generated_supported_nonlinear_vocabulary_solves() {
    let x_value: f64 = 0.5;
    let y_value: f64 = 1.5;
    let m = Model::<Gams>::new("dnlp_supported_functions");
    variable!(m, 0.1 <= x <= 2.0);
    variable!(m, 0.1 <= y <= 2.0);
    m.fix(x, x_value).unwrap();
    m.fix(y, y_value).unwrap();

    let expression = (x - y).abs()
        + x.sqrt()
        + y.exp2()
        + x.exp()
        + x.log()
        + x.log2()
        + y.log10()
        + x.sin()
        + x.cos()
        + x.tan()
        + (x / 2.0).asin()
        + (x / 2.0).acos()
        + x.atan()
        + x.sinh()
        + y.cosh()
        + x.tanh()
        + x.atan2(y)
        + x.min(y)
        + x.max(y);
    objective!(m, Min, expression);

    let opts = GamsOptions::default()
        .solver(GamsSolverConfig::Conopt(GamsConoptOptions::default()))
        .time_limit(Duration::from_secs(30));
    let result = Gams::new().solve(&m, &opts).expect("solve generated nonlinear vocabulary");
    assert!(result.has_solution(), "termination={:?}", result.termination);

    let expected = (x_value - y_value).abs()
        + x_value.sqrt()
        + y_value.exp2()
        + x_value.exp()
        + x_value.ln()
        + x_value.log2()
        + y_value.log10()
        + x_value.sin()
        + x_value.cos()
        + x_value.tan()
        + (x_value / 2.0).asin()
        + (x_value / 2.0).acos()
        + x_value.atan()
        + x_value.sinh()
        + y_value.cosh()
        + x_value.tanh()
        + x_value.atan2(y_value)
        + x_value.min(y_value)
        + x_value.max(y_value);
    let actual = result.objective().expect("objective");
    assert!((actual - expected).abs() < 1e-5, "objective={actual}, expected={expected}");
}

#[test]
fn gams_mip_duals_at_fixed_point() {
    // max 2a + 3b  s.t.  a + b <= 1,  a, b binary.
    // Ask CPLEX to re-solve with integers fixed, so `.m` carries the duals
    // of the fixed problem at the optimum (0, 1).
    // The exact split between constraint duals and reduced costs is
    // solver-dependent. We assert presence, not values.
    let m = Model::<Gams>::new("mip_dual");
    variable!(m, a, Bin);
    variable!(m, b, Bin);
    let cap = constraint!(m, cap, a + b <= 1.0);
    objective!(m, Max, 2.0 * a + 3.0 * b);

    let opts = GamsOptions::default()
        .solver(GamsSolverConfig::Cplex(GamsCplexOptions::default().solvefinal(true)))
        .time_limit(Duration::from_secs(30));
    let result = Gams::new().solve(&m, &opts).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((result.objective().unwrap() - 3.0).abs() < 1e-6);
    assert!(result.dual_of(cap).unwrap().is_some(), "dual missing for cap");
    assert!(!result.reduced_costs.is_empty(), "reduced costs missing");
}

#[test]
fn gams_knapsack_milp() {
    let weights = [3.0, 4.0, 2.0, 5.0, 1.0, 6.0, 7.0, 2.0];
    let values = [10.0, 12.0, 5.0, 14.0, 3.0, 18.0, 22.0, 6.0];
    let n = weights.len();

    let m = Model::<Gams>::new("knapsack");
    variable!(m, x[i in 0..n], Bin);
    constraint!(m, cap, sum!(weights[i] * x[i] for i in 0..n) <= 15.0);
    objective!(m, Max, sum!(values[i] * x[i] for i in 0..n));

    let opts = GamsOptions::default().time_limit(Duration::from_secs(60));
    let result = Gams::new().solve(&m, &opts).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((result.objective().unwrap() - 47.0).abs() < 1e-4, "obj={:?}", result.objective());
}

#[test]
fn gams_semicontinuous_respects_threshold_gap() {
    // min s + t  s.t.  s >= 3,  t >= 3
    // s is semicontinuous (0 or [5, 10]), t is semi-integer (0 or int in [5, 10]).
    // The >= 3 constraints forbid 0 and the gap forbids (0, 5), so both jump to
    // 5 -> obj 10. A dropped threshold would let the solver settle at 3.
    let m = Model::<Gams>::new("semi");
    variable!(m, s <= 10.0, SemiCont(5.0));
    variable!(m, t <= 10.0, SemiInt(5.0));
    constraint!(m, cs, s >= 3.0);
    constraint!(m, ct, t >= 3.0);
    objective!(m, Min, s + t);

    let opts = GamsOptions::default().time_limit(Duration::from_secs(60));
    let result = Gams::new().solve(&m, &opts).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((result.objective().unwrap() - 10.0).abs() < 1e-4, "obj={:?}", result.objective());
    assert!(
        (result.value_of(s).unwrap().unwrap() - 5.0).abs() < 1e-4,
        "s={:?}",
        result.value_of(s)
    );
    assert!(
        (result.value_of(t).unwrap().unwrap() - 5.0).abs() < 1e-4,
        "t={:?}",
        result.value_of(t)
    );
}

#[test]
fn gams_sos1_allows_at_most_one_signed_nonzero_member() {
    let m = Model::<Gams>::new("sos1_signed");
    variable!(m, -3.0 <= x <= 3.0);
    variable!(m, -4.0 <= y <= 4.0);
    sos_constraint!(m, choice, SOS1, [(x, 1.0), (y, 2.0)]);
    objective!(m, Min, x + y);

    let result = Gams::new().solve(&m, &GamsOptions::default()).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((result.objective().unwrap() + 4.0).abs() < 1e-6);
    let x_value = result.value_of(x).unwrap().unwrap();
    let y_value = result.value_of(y).unwrap().unwrap();
    assert!(
        x_value.abs() <= 1e-6 || y_value.abs() <= 1e-6,
        "both SOS1 members are nonzero: x={x_value}, y={y_value}"
    );
}

#[test]
fn gams_sos2_uses_weight_order_for_adjacency() {
    let m = Model::<Gams>::new("sos2_weight_order");
    variable!(m, 0.0 <= x <= 1.0);
    variable!(m, 0.0 <= y <= 1.0);
    variable!(m, 0.0 <= z <= 1.0);
    objective!(m, Max, x + z);
    sos_constraint!(m, adjacent, SOS2, [(z, 3.0), (x, 1.0), (y, 2.0)]);

    let result = Gams::new().solve(&m, &GamsOptions::default()).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!(result.objective().unwrap() <= 1.0 + 1e-6);
    let x_value = result.value_of(x).unwrap().unwrap();
    let z_value = result.value_of(z).unwrap().unwrap();
    assert!(
        x_value <= 1e-6 || z_value <= 1e-6,
        "nonadjacent SOS2 members selected: x={x_value}, z={z_value}"
    );
}

#[test]
fn gams_infeasible_returns_status() {
    let m = Model::<Gams>::new("infeas");
    variable!(m, 0.0 <= x <= 1.0);
    constraint!(m, c1, x >= 5.0);
    objective!(m, Min, x);

    let opts = GamsOptions::default().time_limit(Duration::from_secs(30));
    let result = Gams::new().solve(&m, &opts).unwrap();
    assert_eq!(result.termination, TerminationStatus::Infeasible);
}

#[test]
fn gams_mip_gap_option() {
    let weights = [3.0, 4.0, 2.0, 5.0, 1.0];
    let values = [10.0, 12.0, 5.0, 14.0, 3.0];
    let n = weights.len();
    let m = Model::<Gams>::new("ks");
    variable!(m, x[i in 0..n], Bin);
    constraint!(m, cap, sum!(weights[i] * x[i] for i in 0..n) <= 8.0);
    objective!(m, Max, sum!(values[i] * x[i] for i in 0..n));

    let result = Gams::new().solve(&m, &GamsOptions::default().mip_gap(0.5)).unwrap();
    assert!(
        result.has_solution(),
        "unexpected status: {:?} / {:?}",
        result.termination,
        result.primal_status
    );
    assert!(result.objective().unwrap() > 0.0);
}

/// Exercises the typed-options path: a `highs.opt` file is written with
/// `solver = simplex` and GAMS picks it up via `model.optfile = 1`.
///
/// Requires GAMS with HiGHS available as a sub-solver.
#[test]
fn gams_highs_opt_file_simplex() {
    let m = Model::<Gams>::new("lp");
    variable!(m, x >= 0.0);
    variable!(m, 0.0 <= y <= 4.0);
    constraint!(m, c1, x + 2.0 * y <= 14.0);
    constraint!(m, c2, 3.0 * x - y >= 0.0);
    constraint!(m, c3, x - y <= 2.0);
    objective!(m, Max, 3.0 * x + 4.0 * y);

    let opts = GamsOptions::default().solver(GamsSolverConfig::Highs(
        GamsHighsOptions::default().solver(GamsHighsSolver::Simplex),
    ));
    let result = Gams::new().solve(&m, &opts).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((result.objective().unwrap() - 34.0).abs() < 1e-4, "obj={:?}", result.objective());
}

#[test]
fn gams_multi_optima_returns_single_best() {
    // A MILP with several optimal solutions. Without a sub-solver pool option the
    // GAMS bridge returns one optimum: exactly one valid point.
    let m = Model::<Gams>::new("multi");
    let items = Set::range(0..4usize);
    variable!(m, x[i in items], Bin);
    constraint!(m, cap, sum!(x[i] for i in items) <= 2.0);
    objective!(m, Max, sum!(x[i] for i in items));

    let opts = GamsOptions::default().time_limit(Duration::from_secs(60));
    let r = Gams::new().solve(&m, &opts).unwrap();
    assert_eq!(r.termination, TerminationStatus::Optimal);
    assert_eq!(r.result_count(), 1);
    assert!((r.objective().unwrap() - 2.0).abs() < 1e-4);
    let chosen: f64 = (0..4).filter_map(|i| r.value_of_idx(&x, i).unwrap()).sum();
    assert!((chosen - 2.0).abs() < 1e-4, "best is not an optimum: sum={chosen}");
}

#[test]
fn gams_reads_cplex_solution_pool() {
    // Same multi-optima MILP. When the user enables CPLEX's `solnpool`, the
    // sub-solver writes a pool of GDX files into the run directory.
    // The GAMS backend reads them back and surfaces every point, best first.
    // Requires a GAMS install with a licensed CPLEX.
    let m = Model::<Gams>::new("multi");
    let items = Set::range(0..4usize);
    variable!(m, x[i in items], Bin);
    constraint!(m, cap, sum!(x[i] for i in items) <= 2.0);
    objective!(m, Max, sum!(x[i] for i in items));

    let cfg = GamsSolverConfig::Cplex(GamsCplexOptions {
        raw: vec![
            "solnpool oximo_pool.gdx".into(),
            "solnpoolpop 2".into(),
            "populatelim 20".into(),
        ],
        ..Default::default()
    });
    let opts = GamsOptions::default().solver(cfg).time_limit(Duration::from_secs(60));
    let r = Gams::new().solve(&m, &opts).unwrap();
    assert_eq!(r.termination, TerminationStatus::Optimal);
    assert!(r.result_count() > 1, "expected a solution pool, got {}", r.result_count());

    assert!((r.objective().unwrap() - 2.0).abs() < 1e-4);
    let mut prev = f64::INFINITY;
    for s in &r.solutions {
        let chosen: f64 = (0..4).filter_map(|i| s.value_of_idx(&x, i).unwrap()).sum();
        assert!(chosen <= 2.0 + 1e-6, "infeasible pool point: sum={chosen}");
        let obj = s.objective.expect("pool point has an objective");
        assert!(obj <= prev + 1e-9, "pool not ordered best-first");
        prev = obj;
    }
}

#[test]
fn gams_ge_detected_cones_solve_as_convex_qcp() {
    let standard = || {
        let m = Model::<Gams>::new("socp_detected_ge");
        variable!(m, -10.0 <= x <= 10.0);
        variable!(m, -10.0 <= y <= 10.0);
        variable!(m, 0.0 <= t <= 10.0);
        constraint!(m, cone, t * t >= x * x + y * y);
        constraint!(m, link, x + y >= 1.0);
        objective!(m, Min, t);
        (m, std::f64::consts::FRAC_1_SQRT_2)
    };
    let rotated = || {
        let m = Model::<Gams>::new("rsocp_detected_ge");
        variable!(m, 2.0 <= x <= 10.0);
        variable!(m, 0.0 <= u <= 10.0);
        variable!(m, 0.0 <= v <= 10.0);
        constraint!(m, cone, 2.0 * u * v >= x * x);
        objective!(m, Min, u + v);
        (m, 2.0 * std::f64::consts::SQRT_2)
    };
    let solvers = [
        ("cplex", GamsSolverConfig::Cplex(GamsCplexOptions::default())),
        ("gurobi", GamsSolverConfig::Gurobi(GamsGurobiOptions::default())),
    ];
    for (name, config) in solvers {
        for build in [standard, rotated] {
            let (m, optimum) = build();
            assert!(m.signature().is_second_order_conic());
            assert!(!m.signature().has_discrete_variables());
            let opts = GamsOptions::default().solver(config.clone());
            let r = Gams::new().solve(&m, &opts).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(r.termination, TerminationStatus::Optimal, "{name} {}", m.name);
            let obj = r.objective().unwrap();
            assert!((obj - optimum).abs() < 1e-4, "{name} {}: {obj}", m.name);
        }
    }
}

#[test]
#[expect(clippy::many_single_char_names)]
fn gams_soc_dual_matches_norm_form_multiplier() {
    // min x + y  s.t.  ||(x, y)||_2 <= 1 (explicit SOC, lowered to sqr rows).
    // KKT: z0 = ||grad obj|| = sqrt(2); the eq_soc0 marginal is rescaled by
    // 2 * bound_value.
    let m = Model::<Gams>::new("socp_dual");
    variable!(m, -10.0 <= x <= 10.0);
    variable!(m, -10.0 <= y <= 10.0);
    variable!(m, t >= 0.0);
    m.fix(t, 1.0).unwrap();
    let disk = m.add_soc_constraint("disk", [x, y], t);
    objective!(m, Min, x + y);
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());

    let opts =
        GamsOptions::default().solver(GamsSolverConfig::Conopt(GamsConoptOptions::default()));
    let r = Gams::new().solve(&m, &opts).unwrap();
    assert!(r.has_solution());
    assert!((r.objective().unwrap() + std::f64::consts::SQRT_2).abs() < 1e-4);
    let z0 = r
        .soc_dual_of(disk)
        .expect("matching model")
        .expect("SOC dual missing")
        .standard_bound()
        .expect("standard cone");
    assert!((z0 - std::f64::consts::SQRT_2).abs() < 1e-4, "z0 = {z0}");
}

#[test]
#[expect(clippy::many_single_char_names)]
fn gams_rotated_soc_with_vector_dual() {
    // min u + v  s.t.  x^2 + y^2 <= 2 u v, x = y = 1.
    // Optimum 2 at u = v = 1.
    let m = Model::<Gams>::new("rsocp");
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

    let opts =
        GamsOptions::default().solver(GamsSolverConfig::Conopt(GamsConoptOptions::default()));
    let r = Gams::new().solve(&m, &opts).unwrap();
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
#[expect(clippy::many_single_char_names)]
fn gams_rotated_soc_constant_head_and_dual_cone() {
    // min t  s.t.  x^2 <= 2 t * 1, x = 3  =>  t = 4.5.
    let m = Model::<Gams>::new("rsocp_constant_head");
    variable!(m, -10.0 <= x <= 10.0);
    variable!(m, -10.0 <= t <= 10.0);
    m.fix(x, 3.0).unwrap();
    let cone = soc_constraint!(m, r, [x] in rotated(t, 1.0));
    objective!(m, Min, t);

    let opts =
        GamsOptions::default().solver(GamsSolverConfig::Conopt(GamsConoptOptions::default()));
    let r = Gams::new().solve(&m, &opts).unwrap();
    assert!((r.objective().unwrap() - 4.5).abs() < 1e-4, "{:?}", r.objective());
    let z = r.soc_dual_of(cone).unwrap().expect("rotated dual");
    let SocHead::Rotated(zu, zv) = z.head() else { panic!("rotated dual") };
    assert!(zu >= 0.0 && zv >= 0.0);
    assert!(2.0 * zu * zv >= z.terms()[0].powi(2) - 1e-4, "{z:?}");

    let m = Model::<Gams>::new("rsocp_negative_head");
    variable!(m, -10.0 <= x <= 10.0);
    variable!(m, -10.0 <= t <= 10.0);
    soc_constraint!(m, r, [x] in rotated(t, -1.0));
    objective!(m, Min, t);
    let error = Gams::new().solve(&m, &opts).unwrap_err();
    assert!(error.to_string().contains("negative constant head"), "{error}");
}

#[test]
fn gams_functions_agree_with_oximo_evaluation() {
    type Build = for<'a> fn(&Expr<'a>, &Expr<'a>) -> Expr<'a>;
    let cases: [(&str, f64, f64, Build); 11] = [
        ("floor", -2.5, 1.0, |x, _| x.floor().into()),
        ("ceil", -2.5, 1.0, |x, _| x.ceil().into()),
        ("trunc", -2.7, 1.0, |x, _| x.trunc().into()),
        ("round", -2.5, 1.0, |x, _| x.round().into()),
        ("frac", -2.7, 1.0, |x, _| x.fract().into()),
        ("entropy", 0.5, 1.0, |x, _| x.entropy().into()),
        ("normcdf", 1.0, 1.0, |x, _| x.norm_cdf().into()),
        ("mod", -5.0, 1.0, |x, _| (x % 3.0).into()),
        ("signpower", -8.0, 1.0, |x, _| x.signpow(1.0 / 3.0).into()),
        ("centropy", 2.0, 3.0, |x, y| x.centropy(y).into()),
        ("centropy_zero", 2.0, 0.0, |x, y| x.centropy(y).into()),
    ];

    let opts = GamsOptions::default()
        .solver(GamsSolverConfig::Conopt(GamsConoptOptions::default()))
        .time_limit(Duration::from_secs(30));
    for (name, xv, yv, build) in cases {
        let m = Model::<Gams>::new(name);
        variable!(m, -10.0 <= x <= 10.0);
        variable!(m, -10.0 <= y <= 10.0);
        m.fix(x, xv).unwrap();
        m.fix(y, yv).unwrap();
        let (xe, ye): (Expr, Expr) = (x.into(), y.into());
        let expression = build(&xe, &ye);
        let values: &[f64] = &[xv, yv];
        let expected = oximo::expr::evaluate(&m.arena(), expression.id(), &values).unwrap();
        objective!(m, Min, expression);

        let r = Gams::new().solve(&m, &opts).unwrap();
        let got = r
            .objective()
            .unwrap_or_else(|| panic!("{name}: {:?} {:?}", r.termination, r.raw_status));
        assert!(
            (got - expected).abs() <= 1e-6 * expected.abs().max(1.0),
            "{name}: GAMS {got}, oximo {expected}"
        );
    }
}
