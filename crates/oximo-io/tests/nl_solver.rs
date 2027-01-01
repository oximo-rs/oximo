//! Complete integration tests: write a model to `.nl`, hand it to a real
//! AMPL-compatible solver via subprocess, parse the resulting `.sol`, and
//! verify the objective value.
//!
//! Gated behind the env var `OXIMO_TEST_NL_SOLVER`.
//!
//! Usage:
//! ```bash
//! OXIMO_TEST_NL_SOLVER=ipopt cargo test -p oximo-io --test nl_solver -- --nocapture
//! ```

#[path = "../src/nl/sol.rs"]
mod sol;

use std::process::Command;

use oximo_core::prelude::*;
use oximo_expr::evaluate;
use oximo_io::{WriteOptions, write_nl_files};
use tempfile::TempDir;

const STUB: &str = "problem";

fn solver_bin() -> Option<String> {
    std::env::var("OXIMO_TEST_NL_SOLVER").ok().filter(|s| !s.is_empty())
}

/// Solve `m` from an ASCII and a binary file.
fn write_and_solve(m: &Model, expected_obj: f64, tol: f64) {
    let Some(bin) = solver_bin() else {
        eprintln!("skipping: OXIMO_TEST_NL_SOLVER not set");
        return;
    };
    for options in [WriteOptions::ascii(), WriteOptions::binary()] {
        solve(m, &bin, options, expected_obj, tol);
    }
}

fn solve(m: &Model, bin: &str, options: WriteOptions, expected_obj: f64, tol: f64) {
    let format = options.format;
    let dir = TempDir::new().expect("tempdir");
    let stub = dir.path().join(STUB);

    let opts = WriteOptions { aux_files: true, ..options };
    write_nl_files(m, &stub, &opts).expect("write nl files");

    let status = Command::new(bin)
        .current_dir(dir.path())
        .arg(STUB)
        .arg("-AMPL")
        .status()
        .unwrap_or_else(|e| panic!("failed to run {bin:?}: {e}"));
    assert!(status.success(), "solver exited non-zero on {format:?}");

    let sol_path = dir.path().join(format!("{STUB}.sol"));
    let bytes = std::fs::read(&sol_path).expect("read .sol");
    let parsed = if bytes.starts_with(&6_u32.to_le_bytes()) {
        sol::parse_binary_sol(&bytes)
    } else {
        sol::parse_sol(std::str::from_utf8(&bytes).expect("text .sol"))
    };
    let parsed = parsed.expect("parse sol");
    eprintln!("solver primals (NL order): {:?}", parsed.primals);

    let col = std::fs::read_to_string(dir.path().join(format!("{STUB}.col"))).expect("read .col");
    let mut primals = vec![0.0; m.num_variables()];
    for (nl_idx, name) in col.lines().enumerate() {
        let vid = m.variable_id(name).unwrap_or_else(|| panic!("unknown var {name:?} in .col"));
        primals[vid.index()] = parsed.primals[nl_idx];
    }

    let arena = m.arena();
    let objective = m.try_objective().expect("objective");
    let obj_val = evaluate(&arena, objective.expr, &primals.as_slice()).expect("evaluate obj");
    let diff = (obj_val - expected_obj).abs();
    assert!(
        diff <= tol,
        "{format:?}: objective {obj_val} differs from expected {expected_obj} by {diff} (tol {tol})"
    );
}

#[test]
fn rosenbrock_via_solver() {
    // min (1-x0)^2 + 100 (x1 - x0^2)^2, minimum 0 at (1, 1).
    let m = Model::untyped("rosenbrock");
    variable!(m, -5.0 <= x0 <= 5.0);
    variable!(m, -5.0 <= x1 <= 5.0);
    m.set_initial(x0, -1.2).unwrap();
    m.set_initial(x1, 1.0).unwrap();
    objective!(m, Min, (1.0 - x0).powi(2) + 100.0 * (x1 - x0.powi(2)).powi(2));
    write_and_solve(&m, 0.0, 1e-4);
}

#[test]
fn small_lp_via_solver() {
    // min  x0 + 2*x1
    // s.t. x0 + x1 >= 3
    //      0 <= x0, x1 <= 10
    // Optimal: x0=3, x1=0, obj=3.
    let m = Model::untyped("smalllp");
    variable!(m, 0.0 <= x0 <= 10.0);
    variable!(m, 0.0 <= x1 <= 10.0);
    objective!(m, Min, x0 + 2.0 * x1);
    constraint!(m, c0, x0 + x1 >= 3.0);
    write_and_solve(&m, 3.0, 1e-4);
}

#[test]
fn separate_nonlinear_variables_via_solver() {
    // The row allows x[1] = x[2] = 0, and the objective is 0 at x[0] = 1,
    // x[3] = 2, x[4] = 3 and x[5] = 0.
    let m = Model::untyped("groups");
    variable!(m, 0.0 <= x[i in 0..6] <= 4.0);
    constraint!(m, row, x[0].powi(2) + x[1].exp() + x[2].exp() <= 5.0);
    let last = ((x[4] - 3.0).powi(2) + 1.0).ln() + x[5];
    objective!(m, Min, (x[0] - 1.0).powi(2) + (x[3] - 2.0).powi(4) + last);
    write_and_solve(&m, 0.0, 1e-3);
}

#[test]
fn shared_subexpressions_via_solver() {
    // `gap = (x - y)^2 + 1` and `size = exp(x + y)`.
    // The obj is `gap^2 + (size - e)^4 + (size - e)^2`,
    // whose minimum 1 needs x = y = 1/2.

    let m = Model::untyped("shared");
    variable!(m, 0.0 <= x <= 2.0);
    variable!(m, 0.0 <= y <= 2.0);
    m.set_initial(x, 0.8).unwrap();
    m.set_initial(y, 0.3).unwrap();
    let gap = ((x - y).powi(2) + 1.0).exp().ln();
    let several_rows = (x * y + 1.0).ln();
    let one_row = (x + 2.0 * y).sin();
    let miss = (x + y).exp() - 1.0_f64.exp();
    m.add_constraint("a", (gap.clone() + several_rows.clone()).le(5.0));
    m.add_constraint("b", (several_rows * y).le(5.0));
    m.add_constraint("c", (one_row.clone() * one_row.clone() + one_row * x).le(5.0));
    objective!(m, Min, gap.clone() * gap + miss.clone().powi(4) + miss.powi(2));

    let nl = oximo_io::to_nl_string(&m).unwrap();
    assert!(nl.contains("\n 1 1 0 1 1\t# common exprs"), "{nl}");
    write_and_solve(&m, 1.0, 1e-4);
}

#[test]
fn nested_shared_subexpressions_via_solver() {
    let m = Model::untyped("nested");
    variable!(m, -2.0 <= x <= 2.0);
    m.set_initial(x, 0.9).unwrap();
    let mut e = ((x - 0.25).powi(2) + 1.0).sqrt();
    for _ in 0..6 {
        e = (e.clone() * e + 1.0) * 0.5;
    }

    constraint!(m, row, x.exp() + x <= 9.0);
    objective!(m, Min, e);
    write_and_solve(&m, 1.0, 1e-4);
}

#[test]
fn shared_parameter_expression_via_solver() {
    let m = Model::untyped("constant");
    variable!(m, -2.0 <= x <= 2.0);
    param!(m, p = 0.0);
    let one = p.exp();
    let miss = x.exp() * one.clone() - one;
    objective!(m, Min, miss.clone().powi(2) + miss.powi(4));

    let nl = oximo_io::to_nl_string(&m).unwrap();
    assert!(nl.contains("\n 0 0 0 0 1\t# common exprs"), "{nl}");

    write_and_solve(&m, 0.0, 1e-4);
}

#[test]
fn shared_linear_expression_via_solver() {
    let m = Model::untyped("affine");
    variable!(m, -1.0 <= x[i in 0..6] <= 1.0);
    for i in 0..6 {
        m.set_initial(x[i], 0.1).unwrap();
    }
    let s = (0..6).map(|i| 1.0 * x[i]).reduce(|a, b| a + b).unwrap() + 1.0;
    m.add_constraint("a", (s.clone().exp() + x[0]).le(9.0));
    m.add_constraint("b", (s.clone().sin() * x[1]).le(5.0));
    let spread = (1..6).map(|i| (x[i] - x[0]).powi(2)).reduce(|a, b| a + b).unwrap();
    objective!(m, Min, (s - 1.0).powi(2).exp() + spread);

    let nl = oximo_io::to_nl_string(&m).unwrap();
    assert!(nl.contains("\nV6 6 0\n"), "{nl}");

    write_and_solve(&m, 1.0, 1e-4);
}

/// Real `.sol` produced by Gurobi on NEOS for the HS71 fixture (2 constraints,
/// 4 variables).
/// Locks the dimension preamble parsing that the older parser skipped.
/// Runs without a solver.
#[test]
fn parse_neos_hs71_sol() {
    let sol = "\
Gurobi 13.0.0: optimal solution; objective 17.0140172898879
126 simplex iterations
23 branching nodes

Options
3
1
1
0
2
0
4
4
1
4.742999636766323
3.821149985043959
1.379408291839082
objno 0 0
";
    let parsed = sol::parse_sol(sol).expect("parse sol");
    assert!(parsed.duals.is_empty(), "MIP solve reports no duals");
    assert_eq!(
        parsed.primals,
        vec![1.0, 4.742_999_636_766_323, 3.821_149_985_043_959, 1.379_408_291_839_082]
    );
    assert_eq!(parsed.status, Some(0));
}

#[test]
fn parse_binary_solution() {
    let mut bytes = Vec::new();
    let mut options = b"Options".to_vec();
    options.extend([3, 1, 1, 0, 1, 1, 2, 2].iter().flat_map(|n: &i32| n.to_le_bytes()));
    let doubles = |x: &[f64]| x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let status = [0, 3].iter().flat_map(|n: &i32| n.to_le_bytes()).collect();
    for record in [
        b"binary".to_vec(),
        b"solver: Optimal".to_vec(),
        Vec::new(),
        options,
        doubles(&[0.5]),
        doubles(&[3.0, -1.25]),
        status,
    ] {
        let length = u32::try_from(record.len()).unwrap().to_le_bytes();
        bytes.extend([&length[..], &record, &length].concat());
    }

    let parsed = sol::parse_binary_sol(&bytes).unwrap();
    assert_eq!(
        (parsed.duals, parsed.primals, parsed.status),
        (vec![0.5], vec![3.0, -1.25], Some(3))
    );
    assert!(sol::parse_binary_sol(&bytes[..80]).is_err());
}

#[test]
fn parameter_functions_via_solver() {
    let m = Model::untyped("parameters");
    param!(m, p = 4.0);
    variable!(m, 0.0 <= x <= 10.0);
    variable!(m, 0.0 <= y <= 10.0);
    // x / 4 + 2 y >= 3
    constraint!(m, row, x / p + p.sqrt() * y >= 3.0);
    objective!(m, Min, x + p.sqrt() * y * 5.0);

    let header = oximo_io::to_nl_string(&m).unwrap();
    assert!(header.lines().nth(2).unwrap().starts_with(" 0 0"), "{header}");

    // x = 10 and y = 0.25
    write_and_solve(&m, 12.5, 1e-4);
}

#[test]
fn complementarity_via_solver() {
    let supported = |bin: &String| {
        ["gurobi", "scip", "copt"].iter().any(|name| bin.to_lowercase().contains(name))
    };
    let Some(bin) = solver_bin().filter(supported) else {
        eprintln!("skipping: the solver does not support complementarity");
        return;
    };
    let free = Interval { lower: f64::NEG_INFINITY, upper: f64::INFINITY };
    let solve_pair = |m: &Model, row: ConstraintId, variable: &str, expected: f64| {
        let complementarity = vec![(row, m.variable_id(variable).unwrap())];
        for options in [WriteOptions::ascii(), WriteOptions::binary()] {
            let options = WriteOptions { complementarity: complementarity.clone(), ..options };
            solve(m, &bin, options, expected, 1e-3);
        }
    };

    // x = 0 or x + y = 3, so x = y = 1.5.
    let m = Model::untyped("lower");
    variable!(m, x >= 0.0);
    variable!(m, 0.0 <= y <= 4.0);
    let row = m.add_constraint("row", (-x - y).ge(-3.0)).row_id();
    objective!(m, Min, (x - 1.0).powi(2) + (y - 1.0).powi(2));
    solve_pair(&m, row, "x", 0.5);

    // z = 1 or exp(z) + y = 9, so z = 1 and y = 1.
    let m = Model::untyped("nonlinear");
    variable!(m, z >= 1.0);
    variable!(m, 0.0 <= y <= 4.0);
    let row = m.add_constraint("row", (-z.exp() - y).ge(-9.0)).row_id();
    objective!(m, Min, (z - 1.5).powi(2) + (y - 1.0).powi(2));
    solve_pair(&m, row, "z", 0.25);

    // The sign of x + y - 5 fixes the bound of x, so x = 2 and y = 1.
    let m = Model::untyped("both");
    variable!(m, 0.0 <= x <= 2.0);
    variable!(m, 0.0 <= y <= 9.0);
    let body = (x + y - 5.0).into_function();
    let row = m.add_constraint("row", Constraint::new(body, free)).row_id();
    objective!(m, Min, (x - 1.0).powi(2) + (y - 1.0).powi(2));
    solve_pair(&m, row, "x", 1.0);
}
