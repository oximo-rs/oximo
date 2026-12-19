//! Enzyme-feature tests: gradients, Jacobians, and Hessians of the Lagrangian
//! against finite differences and exact quadratic extraction.
//!
//! Run with:
//! ```text
//! RUSTFLAGS="-Zautodiff=Enable" cargo +nightly test -p oximo-autodiff --features enzyme,benchmark-support --profile enzyme
//! ```
#![cfg(feature = "enzyme")]
#![expect(clippy::cast_precision_loss)]

use oximo_autodiff::{AutodiffError, NlpEvaluator, gradient_at};
use oximo_core::Model;
use oximo_core::prelude::*;
use oximo_expr::{Expr, UnaryOp};

fn assert_close(got: f64, want: f64, tol: f64, what: &str) {
    let denom = want.abs().max(1.0);
    assert!(((got - want) / denom).abs() < tol, "{what}: got {got}, want {want}");
}

/// Central finite-difference gradient of the evaluator's objective.
fn fd_objective_gradient(ev: &NlpEvaluator, x: &[f64]) -> Vec<f64> {
    let h = 1e-6;
    (0..x.len())
        .map(|i| {
            let mut xp = x.to_vec();
            let mut xm = x.to_vec();
            xp[i] += h;
            xm[i] -= h;
            (ev.eval_objective(&xp) - ev.eval_objective(&xm)) / (2.0 * h)
        })
        .collect()
}

/// Dense gradient of the Lagrangian function via the evaluator's first-derivative callbacks.
fn lagrangian_gradient(ev: &NlpEvaluator, x: &[f64], sigma: f64, lambda: &[f64]) -> Vec<f64> {
    let n = ev.num_variables();
    let mut g = vec![0.0; n];
    ev.eval_objective_gradient(x, &mut g);
    for v in &mut g {
        *v *= sigma;
    }
    let mut jac = vec![0.0; ev.jacobian_structure().len()];
    ev.eval_constraint_jacobian(x, &mut jac);
    for (&(row, col), v) in ev.jacobian_structure().iter().zip(&jac) {
        g[col] += lambda[row] * v;
    }
    g
}

/// Assemble the dense symmetric Hessian from the evaluator's sparse lower
/// triangle.
fn dense_hessian(ev: &NlpEvaluator, x: &[f64], sigma: f64, lambda: &[f64]) -> Vec<Vec<f64>> {
    let n = ev.num_variables();
    let mut vals = vec![0.0; ev.hessian_lagrangian_structure().len()];
    ev.eval_hessian_lagrangian(x, sigma, lambda, &mut vals);
    let mut dense = vec![vec![0.0; n]; n];
    for (&(r, c), &v) in ev.hessian_lagrangian_structure().iter().zip(&vals) {
        dense[r][c] += v;
        if r != c {
            dense[c][r] += v;
        }
    }
    dense
}

#[test]
fn objective_gradient_matches_fd() {
    let m = Model::untyped("grad");
    variable!(m, -5.0 <= x <= 5.0);
    variable!(m, -5.0 <= y <= 5.0);
    objective!(m, Min, x.sin() * y + x.powi(3) / y + 2.0 * x - 0.5 * y);

    let ev = NlpEvaluator::new(&m).unwrap();
    for point in [[0.8, 1.7], [-1.2, 0.4], [2.5, -3.0]] {
        let mut grad = vec![0.0; 2];
        ev.eval_objective_gradient(&point, &mut grad);
        let fd = fd_objective_gradient(&ev, &point);
        for i in 0..2 {
            assert_close(grad[i], fd[i], 1e-6, &format!("grad[{i}] at {point:?}"));
        }
    }
}

#[test]
fn shifted_square_nonlinear_values_and_derivatives_survive_cancellation() {
    let model = Model::untyped("shifted square derivatives");
    let shift = 100_000_000.0;
    variable!(model, shift - 2.0 <= x <= shift + 2.0);
    objective!(model, Min, (x - shift).square().ln());
    constraint!(model, (x - shift).powi(2).sqrt() <= 2.0);

    let evaluator = NlpEvaluator::new(&model).unwrap();
    assert_eq!(evaluator.jacobian_structure(), [(0, 0)]);
    assert_eq!(evaluator.hessian_lagrangian_structure(), [(0, 0)]);

    for offset in [-1.0_f64, 1.0] {
        let point = [shift + offset];
        assert_close(evaluator.eval_objective(&point), 0.0, 1e-12, "log value");

        let mut gradient = [f64::NAN];
        evaluator.eval_objective_gradient(&point, &mut gradient);
        assert_close(gradient[0], 2.0 / offset, 1e-12, "log gradient");

        let mut value = [f64::NAN];
        evaluator.eval_constraint(&point, &mut value);
        assert_close(value[0], 1.0, 1e-12, "square root value");

        let mut jacobian = [f64::NAN];
        evaluator.eval_constraint_jacobian(&point, &mut jacobian);
        assert_close(jacobian[0], offset.signum(), 1e-12, "square root gradient");

        let mut hessian = [f64::NAN];
        evaluator.eval_hessian_lagrangian(&point, 1.0, &[0.0], &mut hessian);
        assert_close(hessian[0], -2.0, 1e-12, "log Hessian");

        evaluator.eval_hessian_lagrangian(&point, 0.0, &[1.0], &mut hessian);
        assert_close(hessian[0], 0.0, 1e-12, "square root Hessian");
    }
}

#[test]
fn constraint_jacobian_matches_fd() {
    let m = Model::untyped("jac");
    variable!(m, -5.0 <= x <= 5.0);
    variable!(m, -5.0 <= y <= 5.0);
    objective!(m, Min, x + y);
    constraint!(m, lin, 2.0 * x + 3.0 * y <= 10.0);
    constraint!(m, quad, x.powi(2) + x * y <= 5.0);
    constraint!(m, nl, x.sin() * y.exp() <= 1.0);

    let ev = NlpEvaluator::new(&m).unwrap();
    let point = [0.7, 1.3];
    let mut jac = vec![0.0; ev.jacobian_structure().len()];
    ev.eval_constraint_jacobian(&point, &mut jac);

    let h = 1e-6;
    let m_con = ev.num_constraints();
    for (&(row, col), &v) in ev.jacobian_structure().iter().zip(&jac) {
        let mut xp = point.to_vec();
        let mut xm = point.to_vec();
        xp[col] += h;
        xm[col] -= h;
        let mut gp = vec![0.0; m_con];
        let mut gm = vec![0.0; m_con];
        ev.eval_constraint(&xp, &mut gp);
        ev.eval_constraint(&xm, &mut gm);
        let fd = (gp[row] - gm[row]) / (2.0 * h);
        assert_close(v, fd, 1e-6, &format!("jac[{row},{col}]"));
    }
}

#[test]
fn zero_powers_drop_inactive_jacobian_entries_without_changing_derivatives() {
    let m = Model::untyped("zero_power_support");
    variable!(m, 0.1 <= x <= 2.0);
    variable!(m, 0.1 <= y <= 2.0);
    objective!(m, Min, x.sin().powi(0) + y.sin());
    constraint!(m, only_y, x.sin().powf(-0.0) + y.sin() <= 3.0);
    constraint!(m, constant_nl, x.sin().powi(0).sin() <= 3.0);
    constraint!(m, only_x, y.sin().powi(0) + x.sin() <= 3.0);

    let ev = NlpEvaluator::new(&m).unwrap();
    assert_eq!(ev.jacobian_structure(), &[(0, 1), (2, 0)]);
    assert_eq!(ev.hessian_lagrangian_structure(), &[(0, 0), (1, 1)]);

    for point in [[0.7_f64, 0.4_f64], [1.1, 0.8]] {
        assert_close(ev.eval_objective(&point), 1.0 + point[1].sin(), 1e-12, "objective");

        let mut gradient = vec![f64::NAN; 2];
        ev.eval_objective_gradient(&point, &mut gradient);
        assert_close(gradient[0], 0.0, 1e-12, "inactive objective derivative");
        assert_close(gradient[1], point[1].cos(), 1e-12, "active objective derivative");

        let mut values = vec![f64::NAN; 3];
        ev.eval_constraint(&point, &mut values);
        assert_close(values[0], 1.0 + point[1].sin(), 1e-12, "only_y constraint");
        assert_close(values[1], 1.0_f64.sin(), 1e-12, "constant nonlinear constraint");
        assert_close(values[2], 1.0 + point[0].sin(), 1e-12, "only_x constraint");

        let mut jacobian = vec![f64::NAN; 2];
        ev.eval_constraint_jacobian(&point, &mut jacobian);
        assert_close(jacobian[0], point[1].cos(), 1e-12, "only_y Jacobian");
        assert_close(jacobian[1], point[0].cos(), 1e-12, "only_x Jacobian");

        let mut hessian = vec![f64::NAN; 2];
        ev.eval_hessian_lagrangian(&point, 0.5, &[2.0, 3.0, 4.0], &mut hessian);
        assert_close(hessian[0], -4.0 * point[0].sin(), 1e-12, "H[x,x]");
        assert_close(hessian[1], -2.5 * point[1].sin(), 1e-12, "H[y,y]");
    }
}

#[test]
fn hessian_exact_on_quadratic() {
    // f = 3x^2 + xy + y^2 + 2x - y, Hessian [[6, 1], [1, 2]].
    let m = Model::untyped("qp");
    variable!(m, -5.0 <= x <= 5.0);
    variable!(m, -5.0 <= y <= 5.0);
    objective!(m, Min, 3.0 * x.powi(2) + x * y + y.powi(2) + 2.0 * x - y);

    let ev = NlpEvaluator::new(&m).unwrap();
    assert_eq!(ev.hessian_lagrangian_structure(), &[(0, 0), (1, 0), (1, 1)]);
    let mut vals = vec![0.0; 3];
    ev.eval_hessian_lagrangian(&[0.3, -0.4], 2.0, &[], &mut vals);
    assert_close(vals[0], 12.0, 1e-14, "H[0,0] * sigma");
    assert_close(vals[1], 2.0, 1e-14, "H[1,0] * sigma");
    assert_close(vals[2], 4.0, 1e-14, "H[1,1] * sigma");
}

#[test]
fn quadratic_hessian_scatter_scales_extreme_diagonals_before_doubling() {
    let m = Model::untyped("extreme quadratic Hessian scatter");
    variable!(m, -1.0 <= x <= 1.0);
    variable!(m, -1.0 <= y <= 1.0);

    let mut builder = m.quadratic_builder();
    builder.add_product(1e308, x, x).unwrap();
    let objective = builder.build();
    objective!(m, Min, objective);
    builder.add_product(1e308, y, y).unwrap();
    let constraint = builder.build();
    constraint!(m, constraint <= 1.0);

    let ev = NlpEvaluator::new(&m).unwrap();
    assert_eq!(ev.hessian_lagrangian_structure(), &[(0, 0), (1, 1)]);
    assert_eq!(ev.num_hessian_seeds(), 0);

    let mut values = [f64::NAN; 2];
    for point in [[0.0, 0.0], [0.25, -0.5]] {
        for (sigma, multiplier, expected) in [
            (1e-308, 0.0, [2.0, 0.0]),
            (0.0, 1e-308, [0.0, 2.0]),
            (-1e-308, 2e-308, [-2.0, 4.0]),
            (0.0, 0.0, [0.0, 0.0]),
        ] {
            ev.eval_hessian_lagrangian(&point, sigma, &[multiplier], &mut values);
            for (i, (&got, &want)) in values.iter().zip(&expected).enumerate() {
                let context =
                    format!("extreme H[{i},{i}] at {point:?}, sigma={sigma}, lambda={multiplier}");
                assert!(got.is_finite(), "{context}: got {got}");
                assert_close(got, want, 1e-14, &context);
            }
        }
    }
}

#[test]
fn quadratic_hessian_scatter_matches_fd_of_lagrangian_gradient() {
    let m = Model::untyped("mixed quadratic Hessian scatter");
    variable!(m, -5.0 <= x <= 5.0);
    variable!(m, -5.0 <= y <= 5.0);
    variable!(m, -5.0 <= z <= 5.0);
    objective!(
        m,
        Min,
        2.0 * x.square() + 13.0 * y.square() - 17.0 * z.square()
            + 3.0 * x * y
            + 2.0 * y * x
            + 7.0 * z * x
            - 11.0 * y * z
            + 0.5 * x
            - y
            + 3.0 * z
    );
    constraint!(
        m,
        first,
        19.0 * x.square() - 23.0 * y.square() + 29.0 * z.square() - 31.0 * y * x
            + 37.0 * x * z
            + 41.0 * z * y
            + x
            - 2.0 * z
            <= 100.0
    );
    constraint!(
        m,
        second,
        59.0 * y.square() + 43.0 * z.square() + 47.0 * z * x - 53.0 * y * z + 2.0 * y >= -50.0
    );

    let ev = NlpEvaluator::new(&m).unwrap();
    assert_eq!(
        ev.hessian_lagrangian_structure(),
        &[(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]
    );
    assert_eq!(ev.num_hessian_seeds(), 0);

    let h = 1e-5;
    for point in [[0.0, 0.0, 0.0], [0.7, -1.1, 1.3], [-2.0, 0.4, -0.8]] {
        for (sigma, lambda) in [
            (1.0, [0.0, 0.0]),
            (0.0, [1.0, 0.0]),
            (0.0, [0.0, 1.0]),
            (0.7, [-1.3, 0.6]),
            (-0.4, [0.9, -1.7]),
            (0.0, [0.0, 0.0]),
        ] {
            let dense = dense_hessian(&ev, &point, sigma, &lambda);
            for j in 0..3 {
                let mut xp = point;
                let mut xm = point;
                xp[j] += h;
                xm[j] -= h;
                let gp = lagrangian_gradient(&ev, &xp, sigma, &lambda);
                let gm = lagrangian_gradient(&ev, &xm, sigma, &lambda);
                for i in 0..3 {
                    let fd = (gp[i] - gm[i]) / (2.0 * h);
                    assert_close(
                        dense[i][j],
                        fd,
                        1e-7,
                        &format!(
                            "quadratic H[{i},{j}] at {point:?}, sigma={sigma}, lambda={lambda:?}"
                        ),
                    );
                }
            }
        }
    }
}

fn lagrangian_test_model() -> Model {
    let m = Model::untyped("lagr");
    variable!(m, -5.0 <= x <= 5.0);
    variable!(m, -5.0 <= y <= 5.0);
    objective!(m, Min, x.sin() * y + x.powi(3));
    constraint!(m, quad, x.powi(2) + y.powi(2) <= 40.0);
    constraint!(m, nl, x * y.exp() >= 1.0);
    constraint!(m, lin, x + y <= 10.0);
    m
}

#[test]
fn hessian_lagrangian_matches_fd_of_gradient() {
    let m = lagrangian_test_model();
    let ev = NlpEvaluator::new(&m).unwrap();
    let x = [0.9, -1.1];
    let sigma = 0.7;
    let lambda = [1.3, -0.6, 2.0];

    let dense = dense_hessian(&ev, &x, sigma, &lambda);
    let h = 1e-5;
    for j in 0..2 {
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[j] += h;
        xm[j] -= h;
        let gp = lagrangian_gradient(&ev, &xp, sigma, &lambda);
        let gm = lagrangian_gradient(&ev, &xm, sigma, &lambda);
        for i in 0..2 {
            let fd = (gp[i] - gm[i]) / (2.0 * h);
            assert_close(dense[i][j], fd, 1e-5, &format!("H[{i},{j}]"));
        }
    }
}

#[test]
fn hessian_is_linear_in_sigma_and_lambda() {
    let m = lagrangian_test_model();
    let ev = NlpEvaluator::new(&m).unwrap();
    let x = [0.9, -1.1];
    let nnz = ev.hessian_lagrangian_structure().len();

    let eval = |sigma: f64, lambda: [f64; 3]| {
        let mut vals = vec![0.0; nnz];
        ev.eval_hessian_lagrangian(&x, sigma, &lambda, &mut vals);
        vals
    };

    let sigma = 0.7;
    let lambda = [1.3, -0.6, 2.0];
    let combined = eval(sigma, lambda);
    let obj = eval(1.0, [0.0; 3]);
    let parts: Vec<Vec<f64>> = (0..3)
        .map(|i| {
            let mut l = [0.0; 3];
            l[i] = 1.0;
            eval(0.0, l)
        })
        .collect();
    for k in 0..nnz {
        let want = sigma * obj[k] + lambda.iter().zip(&parts).map(|(l, p)| l * p[k]).sum::<f64>();
        assert_close(combined[k], want, 1e-10, &format!("linearity at nnz {k}"));
    }
}

#[test]
fn repeated_evaluations_are_deterministic() {
    let m = lagrangian_test_model();
    let ev = NlpEvaluator::new(&m).unwrap();
    let x = [0.9, -1.1];
    let lambda = [1.3, -0.6, 2.0];

    let mut g1 = vec![0.0; 2];
    let mut g2 = vec![0.0; 2];
    ev.eval_objective_gradient(&x, &mut g1);
    ev.eval_objective_gradient(&x, &mut g2);
    assert_eq!(g1, g2, "gradient must not accumulate across calls");

    let nnz = ev.hessian_lagrangian_structure().len();
    let mut h1 = vec![0.0; nnz];
    let mut h2 = vec![0.0; nnz];
    ev.eval_hessian_lagrangian(&x, 0.7, &lambda, &mut h1);
    ev.eval_hessian_lagrangian(&x, 0.7, &lambda, &mut h2);
    assert_eq!(h1, h2, "hessian must not accumulate across calls");
}

#[test]
fn params_refresh_without_retaping() {
    let m = Model::untyped("params");
    variable!(m, -5.0 <= x <= 5.0);
    param!(m, p = 2.0);
    objective!(m, Min, p * x.sin());

    let mut ev = NlpEvaluator::new(&m).unwrap();
    let point = [0.8];
    let mut grad = vec![0.0; 1];
    ev.eval_objective_gradient(&point, &mut grad);
    assert_close(grad[0], 2.0 * point[0].cos(), 1e-12, "grad with p=2");

    m.set_param(p, 3.0).unwrap();
    ev.refresh_params(&m);
    ev.eval_objective_gradient(&point, &mut grad);
    assert_close(grad[0], 3.0 * point[0].cos(), 1e-12, "grad with p=3");
}

#[test]
fn gradient_at_matches_fd() {
    let m = Model::untyped("gat");
    variable!(m, -5.0 <= x <= 5.0);
    variable!(m, -5.0 <= y <= 5.0);
    let g = x.powi(2) * y + y.exp();

    let point = [1.5, 0.5];
    let grad = gradient_at(&m, g, &point).unwrap();
    assert_close(grad[0], 2.0 * point[0] * point[1], 1e-12, "d/dx");
    assert_close(grad[1], point[0].powi(2) + point[1].exp(), 1e-12, "d/dy");
}

#[test]
fn feasibility_model_has_zero_objective() {
    let m = Model::untyped("feas");
    variable!(m, -5.0 <= x <= 5.0);
    variable!(m, -5.0 <= y <= 5.0);
    constraint!(m, c, x.sin() + y.powi(2) <= 4.0);
    objective!(m, Feasibility);

    let ev = NlpEvaluator::new(&m).unwrap();
    let point = [1.0, -2.0];
    assert_close(ev.eval_objective(&point), 0.0, 1e-12, "objective");

    let mut grad = vec![0.0; 2];
    ev.eval_objective_gradient(&point, &mut grad);
    for (i, &g) in grad.iter().enumerate() {
        assert_close(g, 0.0, 1e-12, &format!("objective grad[{i}]"));
    }

    let mut g = vec![0.0; 1];
    ev.eval_constraint(&point, &mut g);
    assert_close(g[0], point[0].sin() + point[1].powi(2), 1e-12, "constraint value");
}

/// Mostly-separable objective.
#[test]
fn separable_hessian_is_sparse_and_compressed() {
    let m = Model::untyped("separable");
    variable!(m, -5.0 <= x0 <= 5.0);
    variable!(m, -5.0 <= x1 <= 5.0);
    variable!(m, -5.0 <= x2 <= 5.0);
    variable!(m, -5.0 <= x3 <= 5.0);
    variable!(m, -5.0 <= x4 <= 5.0);
    variable!(m, -5.0 <= x5 <= 5.0);
    let xs = [x0, x1, x2, x3, x4, x5];
    // sum sin(x_i) + x0*x1, true Hessian is diagonal plus one cross entry.
    let mut obj: Expr<'_> = (xs[0] * xs[1]).into();
    for x in &xs {
        obj = obj + x.sin();
    }
    objective!(m, Min, obj);

    let ev = NlpEvaluator::new(&m).unwrap();
    // 7 entries, not the 21 a support clique would produce.
    assert_eq!(
        ev.hessian_lagrangian_structure(),
        &[(0, 0), (1, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]
    );
    // Columns {0, 2..5} share one seed while column 1 conflicts with 0.
    assert_eq!(ev.num_hessian_seeds(), 2);

    let x = [0.4, -1.3, 2.1, 0.9, -0.2, 1.7];
    let dense = dense_hessian(&ev, &x, 1.0, &[]);
    let h = 1e-5;
    for j in 0..6 {
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[j] += h;
        xm[j] -= h;
        let gp = lagrangian_gradient(&ev, &xp, 1.0, &[]);
        let gm = lagrangian_gradient(&ev, &xm, 1.0, &[]);
        for i in 0..6 {
            let fd = (gp[i] - gm[i]) / (2.0 * h);
            assert_close(dense[i][j], fd, 1e-5, &format!("H[{i},{j}]"));
        }
    }
}

#[test]
fn try_refresh_reuses_tapes_when_structure_preserved() {
    let m = Model::untyped("refresh_ok");
    variable!(m, -5.0 <= x <= 5.0);
    param!(m, p = 2.0);
    objective!(m, Min, p * x.sin());

    let mut ev = NlpEvaluator::new(&m).unwrap();
    let point = [0.8];
    let mut grad = vec![0.0; 1];
    ev.eval_objective_gradient(&point, &mut grad);
    assert_close(grad[0], 2.0 * point[0].cos(), 1e-12, "grad with p=2");

    m.set_param(p, 3.0).unwrap();
    assert!(ev.try_refresh(&m), "structure preserved -> refreshed in place");
    ev.eval_objective_gradient(&point, &mut grad);
    assert_close(grad[0], 3.0 * point[0].cos(), 1e-12, "grad after try_refresh with p=3");
}

#[test]
fn selected_refresh_matches_fresh_derivatives_across_zero_crossings() {
    let m = Model::untyped("selected refresh derivatives");
    param!(m, p = 1.0);
    variable!(m, x);
    variable!(m, y);
    objective!(m, Min, p * x * x + y * y);
    let changed = constraint!(m, changed, p * x * x + x + y <= 4.0);
    constraint!(m, unchanged, x * x + y * y <= 5.0);
    let nonlinear = constraint!(m, nonlinear, p * x.sin() + y.exp() <= 6.0);

    let mut ev = NlpEvaluator::new(&m).unwrap();
    let targets = [
        ParameterTarget::Objective,
        ParameterTarget::Algebraic(changed.row_id()),
        ParameterTarget::Algebraic(nonlinear.row_id()),
    ];
    let point = [0.7, -0.4];
    for value in [2.0, 0.0, -1.0, 3.0] {
        p.set_param_value(value).unwrap();
        assert!(ev.try_refresh_selected(&m, &targets));
        let fresh = NlpEvaluator::new(&m).unwrap();
        assert_eq!(ev.jacobian_structure(), fresh.jacobian_structure());
        assert_eq!(ev.hessian_lagrangian_structure(), fresh.hessian_lagrangian_structure());
        assert_close(ev.eval_objective(&point), fresh.eval_objective(&point), 1e-12, "objective");

        let mut actual = [0.0; 3];
        let mut expected = [0.0; 3];
        ev.eval_constraint(&point, &mut actual);
        fresh.eval_constraint(&point, &mut expected);
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert_close(actual, expected, 1e-12, "constraint");
        }
        for (sigma, lambda) in [(1.0, [0.0; 3]), (-0.5, [0.3, -0.7, 1.2])] {
            for (actual, expected) in lagrangian_gradient(&ev, &point, sigma, &lambda)
                .into_iter()
                .zip(lagrangian_gradient(&fresh, &point, sigma, &lambda))
            {
                assert_close(actual, expected, 1e-12, "Lagrangian gradient");
            }
            for (actual, expected) in dense_hessian(&ev, &point, sigma, &lambda)
                .into_iter()
                .flatten()
                .zip(dense_hessian(&fresh, &point, sigma, &lambda).into_iter().flatten())
            {
                assert_close(actual, expected, 1e-12, "Lagrangian Hessian");
            }
        }
    }
}

#[test]
fn declined_selected_refresh_preserves_values_and_derivatives() {
    let m = Model::untyped("transactional derivative refresh");
    param!(m, p = 1.0);
    variable!(m, x);
    objective!(m, Min, p * x * x);
    let row = constraint!(m, row, p * x <= 3.0);
    let targets = [ParameterTarget::Objective, ParameterTarget::Algebraic(row.row_id())];
    let mut ev = NlpEvaluator::new(&m).unwrap();

    p.set_param_value(0.0).unwrap();
    assert!(!ev.try_refresh_selected(&m, &targets));
    assert_close(ev.eval_objective(&[2.0]), 4.0, 1e-12, "objective after declined refresh");
    assert_eq!(lagrangian_gradient(&ev, &[2.0], 1.0, &[1.0]), [5.0]);
    assert_eq!(dense_hessian(&ev, &[2.0], 1.0, &[1.0]), [vec![2.0]]);
    let mut values = [0.0];
    ev.eval_constraint(&[2.0], &mut values);
    assert_close(values[0], 2.0, 1e-12, "constraint after declined refresh");

    p.set_param_value(2.0).unwrap();
    assert!(ev.try_refresh_selected(&m, &targets));
    assert_close(ev.eval_objective(&[2.0]), 8.0, 1e-12, "objective after successful refresh");
    assert_eq!(lagrangian_gradient(&ev, &[2.0], 1.0, &[1.0]), [10.0]);
    assert_eq!(dense_hessian(&ev, &[2.0], 1.0, &[1.0]), [vec![4.0]]);
}

#[test]
fn selected_refresh_rejects_new_hessian_entries_with_unchanged_jacobian() {
    let m = Model::untyped("changed Hessian support");
    param!(m, p = 0.0);
    variable!(m, x);
    variable!(m, y);
    objective!(m, Min, y * y);
    let row = constraint!(m, row, p * x * x + x + y <= 4.0);
    let mut ev = NlpEvaluator::new(&m).unwrap();

    p.set_param_value(1.0).unwrap();
    let fresh = NlpEvaluator::new(&m).unwrap();
    assert_eq!(ev.jacobian_structure(), fresh.jacobian_structure());
    assert_ne!(ev.hessian_lagrangian_structure(), fresh.hessian_lagrangian_structure());
    assert!(!ev.try_refresh_selected(&m, &[ParameterTarget::Algebraic(row.row_id())]));
    assert_eq!(dense_hessian(&ev, &[1.0, 2.0], 1.0, &[1.0]), [vec![0.0, 0.0], vec![0.0, 2.0]]);
}

#[test]
fn try_refresh_declines_when_model_structure_differs() {
    let base = Model::untyped("base");
    variable!(base, -5.0 <= x <= 5.0);
    variable!(base, -5.0 <= y <= 5.0);
    objective!(base, Min, x.sin() * y);
    constraint!(base, c0, x.powi(2) + y.powi(2) <= 4.0);

    let mut ev = NlpEvaluator::new(&base).unwrap();
    let jac_before = ev.jacobian_structure().to_vec();

    let other = Model::untyped("other");
    variable!(other, -5.0 <= x <= 5.0);
    variable!(other, -5.0 <= y <= 5.0);
    objective!(other, Min, x.sin() * y);
    constraint!(other, c0, x.powi(2) + y.powi(2) <= 4.0);
    constraint!(other, c1, x * y.exp() >= 1.0);

    assert!(!ev.try_refresh(&other), "different constraint set -> caller must rebuild");
    assert_eq!(ev.jacobian_structure(), jac_before.as_slice(), "declined refresh is a no-op");
    assert_eq!(ev.num_constraints(), 1, "evaluator still describes the base model");
}

#[test]
fn gradient_at_rejects_wrong_dimension() {
    let m = Model::untyped("gat_dim");
    variable!(m, -5.0 <= x <= 5.0);
    variable!(m, -5.0 <= y <= 5.0);
    let g = x.powi(2) + y.exp();

    let err = gradient_at(&m, g, &[1.0]).unwrap_err();
    assert!(
        matches!(err, AutodiffError::DimensionMismatch { expected: 2, got: 1 }),
        "unexpected error: {err:?}"
    );
}

/// Check the entire smooth unary vocabulary through Enzyme's gradient and
/// forward-over-reverse Hessian entry points.
#[test]
fn smooth_unary_gradients_and_hessians_match_analytic() {
    let m = Model::untyped("smooth_unary");
    variable!(m, -5.0 <= x <= 5.0);
    let point: f64 = 0.5;

    let cases: [(UnaryOp, Expr<'_>, f64, f64); 22] = [
        (UnaryOp::Neg, (-x.sin()).into(), -point.cos(), point.sin()),
        (UnaryOp::Sqrt, x.into(), 1.0 / (2.0 * point.sqrt()), -1.0 / (4.0 * point.powf(1.5))),
        (
            UnaryOp::Cbrt,
            x.into(),
            1.0 / (3.0 * point.powf(2.0 / 3.0)),
            -2.0 / (9.0 * point.powf(5.0 / 3.0)),
        ),
        (UnaryOp::Exp, x.into(), point.exp(), point.exp()),
        (
            UnaryOp::Exp2,
            x.into(),
            point.exp2() * std::f64::consts::LN_2,
            point.exp2() * std::f64::consts::LN_2.powi(2),
        ),
        (UnaryOp::Expm1, x.into(), point.exp(), point.exp()),
        (UnaryOp::Log, x.into(), 1.0 / point, -1.0 / point.powi(2)),
        (
            UnaryOp::Log2,
            x.into(),
            1.0 / (point * std::f64::consts::LN_2),
            -1.0 / (point.powi(2) * std::f64::consts::LN_2),
        ),
        (
            UnaryOp::Log10,
            x.into(),
            1.0 / (point * std::f64::consts::LN_10),
            -1.0 / (point.powi(2) * std::f64::consts::LN_10),
        ),
        (UnaryOp::Log1p, x.into(), 1.0 / (1.0 + point), -1.0 / (1.0 + point).powi(2)),
        (UnaryOp::Sin, x.into(), point.cos(), -point.sin()),
        (UnaryOp::Cos, x.into(), -point.sin(), -point.cos()),
        (
            UnaryOp::Tan,
            x.into(),
            1.0 / point.cos().powi(2),
            2.0 * point.tan() / point.cos().powi(2),
        ),
        (
            UnaryOp::Asin,
            (x / 2.0).into(),
            0.5 / (1.0 - 0.25 * point.powi(2)).sqrt(),
            0.25 * (0.5 * point) / (1.0 - 0.25 * point.powi(2)).powf(1.5),
        ),
        (
            UnaryOp::Acos,
            (x / 2.0).into(),
            -0.5 / (1.0 - 0.25 * point.powi(2)).sqrt(),
            -0.25 * (0.5 * point) / (1.0 - 0.25 * point.powi(2)).powf(1.5),
        ),
        (
            UnaryOp::Atan,
            x.into(),
            1.0 / (1.0 + point.powi(2)),
            -2.0 * point / (1.0 + point.powi(2)).powi(2),
        ),
        (UnaryOp::Sinh, x.into(), point.cosh(), point.sinh()),
        (UnaryOp::Cosh, x.into(), point.sinh(), point.cosh()),
        (
            UnaryOp::Tanh,
            x.into(),
            1.0 - point.tanh().powi(2),
            -2.0 * point.tanh() * (1.0 - point.tanh().powi(2)),
        ),
        (
            UnaryOp::Asinh,
            x.into(),
            1.0 / (1.0 + point.powi(2)).sqrt(),
            -point / (1.0 + point.powi(2)).powf(1.5),
        ),
        (
            UnaryOp::Acosh,
            (x + 1.0).into(),
            1.0 / ((point + 1.0).powi(2) - 1.0).sqrt(),
            -(point + 1.0) / ((point + 1.0).powi(2) - 1.0).powf(1.5),
        ),
        (
            UnaryOp::Atanh,
            (x / 2.0).into(),
            0.5 / (1.0 - (point / 2.0).powi(2)),
            0.25 * point / (1.0 - (point / 2.0).powi(2)).powi(2),
        ),
    ];

    for (op, expr, expected_grad, expected_hess) in cases {
        let expr = match op {
            UnaryOp::Neg => expr,
            UnaryOp::Sqrt => expr.sqrt().into(),
            UnaryOp::Cbrt => expr.cbrt().into(),
            UnaryOp::Exp => expr.exp().into(),
            UnaryOp::Exp2 => expr.exp2().into(),
            UnaryOp::Expm1 => expr.expm1().into(),
            UnaryOp::Log => expr.log().into(),
            UnaryOp::Log2 => expr.log2().into(),
            UnaryOp::Log10 => expr.log10().into(),
            UnaryOp::Log1p => expr.log1p().into(),
            UnaryOp::Sin => expr.sin().into(),
            UnaryOp::Cos => expr.cos().into(),
            UnaryOp::Tan => expr.tan().into(),
            UnaryOp::Asin => expr.asin().into(),
            UnaryOp::Acos => expr.acos().into(),
            UnaryOp::Atan => expr.atan().into(),
            UnaryOp::Sinh => expr.sinh().into(),
            UnaryOp::Cosh => expr.cosh().into(),
            UnaryOp::Tanh => expr.tanh().into(),
            UnaryOp::Asinh => expr.asinh().into(),
            UnaryOp::Acosh => expr.acosh().into(),
            UnaryOp::Atanh => expr.atanh().into(),
            _ => unreachable!("nonsmooth/binary operation in smooth test"),
        };
        let grad = gradient_at(&m, expr.as_dynamic(), &[point]).unwrap();
        assert_close(grad[0], expected_grad, 1e-10, &format!("{op} gradient"));

        objective!(m, Min, expr);
        let ev = NlpEvaluator::new(&m).unwrap();
        let mut hess = vec![0.0; ev.hessian_lagrangian_structure().len()];
        ev.eval_hessian_lagrangian(&[point], 1.0, &[], &mut hess);
        assert_eq!(hess.len(), 1, "{op} should have one Hessian entry");
        assert_close(hess[0], expected_hess, 1e-9, &format!("{op} Hessian"));
    }
}

#[test]
fn atan2_and_branch_derivatives_match_away_from_kinks() {
    let m = Model::untyped("branches");
    variable!(m, -5.0 <= x <= 5.0);
    variable!(m, -5.0 <= y <= 5.0);

    let (xv, yv) = (2.0, 1.0);
    let r2 = xv * xv + yv * yv;
    let atan2 = y.atan2(x);
    let grad = gradient_at(&m, atan2.as_dynamic(), &[xv, yv]).unwrap();
    assert_close(grad[0], -yv / r2, 1e-10, "atan2 dx");
    assert_close(grad[1], xv / r2, 1e-10, "atan2 dy");
    objective!(m, Min, atan2);
    let ev = NlpEvaluator::new(&m).unwrap();
    let mut hess = vec![0.0; ev.hessian_lagrangian_structure().len()];
    ev.eval_hessian_lagrangian(&[xv, yv], 1.0, &[], &mut hess);
    let r4 = r2 * r2;
    let expected = [2.0 * xv * yv / r4, (yv * yv - xv * xv) / r4, -2.0 * xv * yv / r4];
    for (got, want) in hess.iter().zip(expected) {
        assert_close(*got, want, 1e-9, "atan2 Hessian");
    }

    for (name, expr, point, expected) in [
        ("abs", x.abs(), [1.5, 0.0], [1.0, 0.0]),
        ("min", x.min(y), [1.0, 2.0], [1.0, 0.0]),
        ("max", x.max(y), [2.0, 1.0], [1.0, 0.0]),
    ] {
        let grad = gradient_at(&m, expr.as_dynamic(), &point).unwrap();
        for (got, want) in grad.iter().zip(expected) {
            assert_close(*got, want, 1e-10, &format!("{name} gradient"));
        }
        objective!(m, Min, expr);
        let ev = NlpEvaluator::new(&m).unwrap();
        let mut hess = vec![0.0; ev.hessian_lagrangian_structure().len()];
        ev.eval_hessian_lagrangian(&point, 1.0, &[], &mut hess);
        for value in hess {
            assert_close(value, 0.0, 1e-9, &format!("{name} Hessian"));
        }
    }
}

/// A dense Hessian yields one seed per column, crossing the parallel-HVP
/// threshold, so this tests the rayon Hessian path and checks it
/// against finite differences.
#[test]
fn parallel_hessian_matches_fd() {
    let n = 20usize;
    let m = Model::untyped("par_hess");
    variable!(m, -1.0 <= x[i in 0..n] <= 1.0);
    objective!(m, Min, sum!(x[i] for i in 0..n).sin());

    let ev = NlpEvaluator::new(&m).unwrap();
    assert_eq!(ev.num_hessian_seeds(), n, "dense Hessian -> one seed per column");

    let x: Vec<f64> = (0..n).map(|i| 0.05 + 0.01 * i as f64).collect();
    let dense = dense_hessian(&ev, &x, 1.0, &[]);
    let h = 1e-5;
    for j in 0..n {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[j] += h;
        xm[j] -= h;
        let gp = lagrangian_gradient(&ev, &xp, 1.0, &[]);
        let gm = lagrangian_gradient(&ev, &xm, 1.0, &[]);
        for i in 0..n {
            let fd = (gp[i] - gm[i]) / (2.0 * h);
            assert_close(dense[i][j], fd, 1e-5, &format!("H[{i},{j}]"));
        }
    }
}

/// Expensive rows cross both work thresholds in an explicit multi-thread pool,
/// testing public constraint-value and Jacobian dispatch against the chain rule.
/// WebAssembly exercises the same rows using Rayon's single-thread fallback.
#[test]
fn parallel_constraints_and_jacobian_match_analytic() {
    let run = || {
        let n = 70usize;
        let depth = 128;
        let m = Model::untyped("par_con");
        variable!(m, -2.0 <= x[i in 0..n] <= 2.0);
        for i in 0..n {
            let mut expr = x[i].sin();
            for _ in 1..depth {
                expr = expr.sin();
            }
            m.__add_constraint_auto(expr.le(0.5));
        }
        objective!(m, Min, sum!(x[i] for i in 0..n));

        let ev = NlpEvaluator::new(&m).unwrap();
        assert_eq!(ev.num_constraints(), n);
        #[cfg(feature = "benchmark-support")]
        {
            let (value_workers, jacobian_workers) =
                oximo_autodiff::benchmark_support::constraint_workers(&ev);
            #[cfg(not(target_arch = "wasm32"))]
            {
                assert!(value_workers > 1, "constraint values must use public parallel dispatch");
                assert!(jacobian_workers > 1, "Jacobian must use public parallel dispatch");
            }
            #[cfg(target_arch = "wasm32")]
            assert_eq!((value_workers, jacobian_workers), (1, 1));
        }

        let point: Vec<f64> = (0..n).map(|i| 0.1 + 0.01 * i as f64).collect();
        let expected: Vec<_> = point
            .iter()
            .map(|&xi| {
                let (mut value, mut gradient) = (xi, 1.0);
                for _ in 0..depth {
                    gradient *= value.cos();
                    value = value.sin();
                }
                (value, gradient)
            })
            .collect();
        let mut g = vec![0.0; n];
        ev.eval_constraint(&point, &mut g);
        for (i, (&value, &(expected_value, _))) in g.iter().zip(&expected).enumerate() {
            assert_close(value, expected_value, 1e-12, &format!("constraint[{i}] value"));
        }

        // Each composed sine still depends on exactly its own variable.
        let mut jac = vec![0.0; ev.jacobian_structure().len()];
        ev.eval_constraint_jacobian(&point, &mut jac);
        for (&(row, col), &value) in ev.jacobian_structure().iter().zip(&jac) {
            assert_eq!(row, col, "each constraint touches exactly its own variable");
            assert_close(value, expected[col].1, 1e-9, &format!("jac[{row},{col}]"));
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(run);
    #[cfg(target_arch = "wasm32")]
    run();
}

#[test]
fn hub_objective_star_compresses_seeds() {
    let n = 7usize;
    let m = Model::untyped("hub");
    variable!(m, -1.0 <= x[i in 0..n] <= 1.0);
    objective!(m, Min, x[0] * sum!(x[i].sin() for i in 1..n));

    let ev = NlpEvaluator::new(&m).unwrap();
    // 2 * (n-1) + 0 entries: (i,0) and (i,i) for each spoke, no (0,0).
    assert_eq!(ev.hessian_lagrangian_structure().len(), 2 * (n - 1));
    assert_eq!(ev.num_hessian_seeds(), 2, "arrow Hessian compresses to two seeds");

    let x: Vec<f64> = (0..n).map(|i| 0.2 + 0.1 * i as f64).collect();
    let dense = dense_hessian(&ev, &x, 1.0, &[]);
    let h = 1e-5;
    for j in 0..n {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[j] += h;
        xm[j] -= h;
        let gp = lagrangian_gradient(&ev, &xp, 1.0, &[]);
        let gm = lagrangian_gradient(&ev, &xm, 1.0, &[]);
        for i in 0..n {
            let fd = (gp[i] - gm[i]) / (2.0 * h);
            assert_close(dense[i][j], fd, 1e-5, &format!("H[{i},{j}]"));
        }
    }
}

#[test]
fn baron_function_derivatives_match_closed_forms() {
    use std::f64::consts::PI;
    let m = Model::untyped("baron functions");
    variable!(m, 0.1 <= x <= 5.0);
    variable!(m, 0.1 <= y <= 5.0);
    let (xv, yv) = (1.3, 0.7);
    let z = oximo_expr::CENTROPY_Z;

    let entropy = gradient_at(&m, x.entropy().as_dynamic(), &[xv, yv]).unwrap();
    assert_close(entropy[0], -xv.ln() - 1.0, 1e-10, "entropy dx");

    let cdf = gradient_at(&m, x.norm_cdf().as_dynamic(), &[xv, yv]).unwrap();
    assert_close(cdf[0], (-xv * xv / 2.0).exp() / (2.0 * PI).sqrt(), 1e-10, "normcdf dx");

    let signpow = gradient_at(&m, (x - 2.0).signpow(1.5).as_dynamic(), &[xv, yv]).unwrap();
    assert_close(signpow[0], 1.5 * (xv - 2.0).abs().sqrt(), 1e-10, "signpow dx");

    let centropy = gradient_at(&m, x.centropy(y).as_dynamic(), &[xv, yv]).unwrap();
    assert_close(centropy[0], ((xv + z) / (yv + z)).ln() + xv / (xv + z), 1e-10, "centropy dx");
    assert_close(centropy[1], -xv / (yv + z), 1e-10, "centropy dy");

    // Step functions are flat away from their jumps, and `mod` has slope one.
    let steps = gradient_at(&m, (x.floor() + x.round() + x % 0.5).as_dynamic(), &[xv, yv]).unwrap();
    assert_close(steps[0], 1.0, 1e-10, "step dx");
}
