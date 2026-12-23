//! Which nonlinear bodies reach Gurobi as native trees and which need columns.

use super::*;
use oximo_core::Model;
use oximo_core::prelude::*;
use oximo_solver::{Solver, UniversalOptionsExt};

fn built(model: &Model) -> Built {
    let mut env = default_env().unwrap();
    env.set(gurobi_rs::param::OutputFlag, 0).unwrap();
    let mut built = build(model, &GurobiOptions::default(), &env).unwrap();
    built.model.update().unwrap();
    built
}

/// `(NumVars, NumConstrs, NumGenConstrs, NumNLConstrs)`.
fn counts(built: &Built) -> (i32, i32, i32, i32) {
    let m = &built.model;
    (
        m.get_attr(attr::NumVars).unwrap(),
        m.get_attr(attr::NumConstrs).unwrap(),
        m.get_attr(attr::NumGenConstrs).unwrap(),
        m.get_attr(attr::NumNLConstrs).unwrap(),
    )
}

#[test]
fn one_sided_rows_and_objectives_need_no_auxiliaries() {
    let model = Model::untyped("native roots");
    variable!(model, 0.0 <= x <= 2.0);
    variable!(model, 0.0 <= y <= 2.0);
    let row = constraint!(model, row, x.exp() + y <= 4.0);
    objective!(model, Max, x + y.sin());

    let built = built(&model);
    assert_eq!(counts(&built), (2, 0, 0, 1));
    assert!(built.model.get_nl_objective().unwrap().is_some());
    assert!(built.objective_generated.is_empty() && built.objective_variables.is_empty());
    let [GurobiRow::Nl(native)] = built.constrs[row.index()].rows.as_slice() else {
        panic!("one native nonlinear row")
    };

    assert_eq!(built.model.get_obj_attr(attr::NLCName, native).unwrap(), "row");
    assert_eq!(built.model.get_obj_attr(attr::NLCSense, native).unwrap(), ConstrSense::Less);
    assert_eq!(built.model.get_obj_attr(attr::NLCRHS, native).unwrap(), 4.0);
}

#[test]
fn equality_rows_need_no_auxiliaries() {
    let model = Model::untyped("native equality");
    variable!(model, 0.0 <= x <= 2.0);
    let row = constraint!(model, row, x.exp() + x == 2.0);
    objective!(model, Max, x);

    let built = built(&model);
    assert_eq!(counts(&built), (1, 0, 0, 1));

    let [GurobiRow::Nl(native)] = built.constrs[row.index()].rows.as_slice() else {
        panic!("one native nonlinear row")
    };
    assert_eq!(built.model.get_obj_attr(attr::NLCSense, native).unwrap(), ConstrSense::Equal);
}

#[test]
fn a_shared_subexpression_needs_one_column() {
    let model = Model::untyped("native shared");
    variable!(model, 0.0 <= x <= 2.0);
    variable!(model, 0.0 <= y <= 2.0);
    let shared = x.cos().sin().exp();
    constraint!(model, row, shared.clone() * y + shared.sqrt() <= 3.0);
    objective!(model, Max, x + y);
    assert_eq!(counts(&built(&model)), (3, 0, 0, 2));
}

#[test]
fn iis_feasibility_check_names_the_limit_that_stopped_it() {
    let model = Model::untyped("limited check");
    variable!(model, -2.0 <= x <= -1.0);
    objective!(model, Min, x.log());

    let mut built = built(&model);
    built.model.set_param(gurobi_rs::param::DualReductions, 0).unwrap();
    built.model.optimize().unwrap();
    assert_eq!(built.model.get_attr(attr::Status).unwrap(), gurobi_rs::Status::Infeasible);
    assert!(constraints_are_feasible(&built).unwrap());

    built.model.set_param(gurobi_rs::param::TimeLimit, 0.0).unwrap();
    for error in [
        constraints_are_feasible(&built).unwrap_err(),
        compute_iis_resident(&mut built).unwrap_err(),
    ] {
        assert!(error.to_string().contains("(TimeLimit)"), "error = {error}");
    }
}

#[test]
fn iis_feasibility_check_reports_proven_infeasibility() {
    let model = Model::untyped("infeasible check");
    variable!(model, 1.0 <= x <= 2.0);
    constraint!(model, impossible, x >= 3.0);
    objective!(model, Min, x.log());

    assert!(!constraints_are_feasible(&built(&model)).unwrap());
}

#[test]
fn two_sided_rows_share_one_defined_column() {
    let model = Model::untyped("native range");
    variable!(model, 0.0 <= x <= 2.0);
    model.__add_constraint_interval("row", x.exp(), 2.0, 4.0);
    objective!(model, Max, x);

    let built = built(&model);
    assert_eq!(counts(&built), (2, 2, 0, 1));

    let [handle] = built.constrs.as_slice() else { panic!("one source row") };
    assert_eq!((handle.rows.len(), handle.generated.len(), handle.variables.len()), (2, 1, 1));
}

#[test]
fn absolute_value_roots_stay_columns() {
    let model = Model::untyped("native abs");
    variable!(model, -1.0 <= x <= 2.0);
    objective!(model, Min, x.abs());

    let built = built(&model);
    assert_eq!(counts(&built), (3, 1, 1, 0));
    assert!(built.model.get_nl_objective().unwrap().is_none());
}

#[test]
fn refreshed_objectives_drop_the_previous_nonlinear_part() {
    for update_mode in [0, 1] {
        let model = Model::untyped("objective degree");
        variable!(model, 1.0 <= x <= 2.0);
        param!(model, power = 3.0);
        objective!(model, Max, x.pow(power));

        let options = GurobiOptions::default().verbose(false).update_mode(update_mode);
        let mut solver = crate::GurobiPersistent::new();
        for (value, nonlinear) in [(3.0, true), (2.0, false), (3.0, true), (1.0, false)] {
            model.set_param(power, value).unwrap();
            let warm = solver.solve(&model, &options).unwrap().objective().unwrap();
            let cold = crate::Gurobi.solve(&model, &options).unwrap().objective().unwrap();
            assert!((warm - cold).abs() < 1e-5, "power {value}: {warm} != {cold}");
            assert!((warm - 2.0_f64.powf(value)).abs() < 1e-5, "power {value}: {warm}");
            assert_eq!(solver.has_nonlinear_objective(), nonlinear, "power {value}");
        }
        assert_eq!(solver.updates(), 3, "every change must update in place");
    }
}

#[test]
fn row_updates_keep_the_columns_of_an_unchanged_nonlinear_objective() {
    for update_mode in [0, 1] {
        let model = Model::untyped("objective columns");
        variable!(model, -2.0 <= x <= 2.0);
        variable!(model, -2.0 <= y <= 2.0);
        param!(model, shift = 1.0);
        constraint!(model, moving, (x - shift).abs() + x.exp() <= 3.0);
        constraint!(model, fixed, (y + 0.5).abs() * y.exp() <= 2.0);
        objective!(model, Min, ((x + y).abs() + 1.0).log() + (y - 1.0).abs().exp() - x);

        let options =
            GurobiOptions::default().verbose(false).update_mode(update_mode).mip_gap(1e-7);
        let mut solver = crate::GurobiPersistent::new();
        for value in [1.0, 0.0, -1.0, 2.0] {
            model.set_param(shift, value).unwrap();
            let warm = solver.solve(&model, &options).unwrap().objective().unwrap();
            let cold = crate::Gurobi.solve(&model, &options).unwrap().objective().unwrap();
            assert!((warm - cold).abs() < 1e-5, "shift {value}: {warm} != {cold}");
            assert!(solver.has_nonlinear_objective(), "shift {value}");
        }
        assert_eq!(solver.updates(), 3, "every change must update in place");
    }
}

/// The number of `exp` nodes in the objective tree, if there is one.
fn objective_tree(built: &Built) -> Option<usize> {
    built
        .model
        .get_nl_objective()
        .unwrap()
        .map(|tree| format!("{tree:?}").matches("Op(Exp)").count())
}

#[test]
fn polynomial_objective_terms_stay_out_of_the_tree() {
    let model = Model::untyped("split objective");
    variable!(model, 0.0 <= x <= 2.0);
    variable!(model, 0.0 <= y <= 2.0);
    objective!(model, Min, 3.0 * x + y * y - (2.0 * x - y.exp() + 5.0) + x.exp());

    let mut built = built(&model);
    assert_eq!(counts(&built), (2, 0, 0, 0));
    assert_eq!(objective_tree(&built), Some(2));

    let m = &built.model;
    assert_eq!(m.get_obj_attr(attr::Obj, &built.vars[0]).unwrap(), 1.0);
    assert_eq!(m.get_obj_attr(attr::Obj, &built.vars[1]).unwrap(), 0.0);
    assert_eq!(m.get_attr(attr::ObjCon).unwrap(), -5.0);
    assert_eq!(m.get_attr(attr::NumQNZs).unwrap(), 1);

    // x = y = 0 minimizes `x + y^2 + exp(y) + exp(x) - 5`.
    built.model.optimize().unwrap();
    assert!((built.model.get_attr(attr::ObjVal).unwrap() + 3.0).abs() < 1e-5);
}

#[test]
fn negated_and_shared_objective_sums_keep_their_value() {
    let model = Model::untyped("shared objective sum");
    variable!(model, 0.5 <= x <= 0.5);
    variable!(model, 0.25 <= y <= 0.25);
    let shared = x + y.sin();
    let product = x * y;
    objective!(
        model,
        Min,
        shared.clone().exp() - shared.clone() + (product - x.abs()) - (y.cos() - 2.0)
            + shared.cos()
    );

    let mut built = built(&model);
    built.model.optimize().unwrap();
    let (x, y) = (0.5_f64, 0.25_f64);
    let s = x + y.sin();
    let expected = s.exp() - s + x * y - x.abs() - (y.cos() - 2.0) + s.cos();
    let actual = built.model.get_attr(attr::ObjVal).unwrap();
    assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
}

#[test]
fn absolute_value_terms_join_the_polynomial_part() {
    let model = Model::untyped("abs term");
    variable!(model, -1.0 <= x <= 2.0);
    objective!(model, Min, 2.0 * x - x.abs() + x.exp());

    let built = built(&model);
    assert_eq!(objective_tree(&built), Some(1));

    let costs = built.model.get_obj_attr_batch(attr::Obj, built.objective_variables.clone());
    assert!(costs.unwrap().contains(&-1.0));
}

#[test]
fn one_refresh_replaces_every_kind_of_group() {
    for update_mode in [0, 1] {
        let model = Model::untyped("mixed groups");
        variable!(model, 0.0 <= x <= 2.0);
        variable!(model, 0.0 <= y <= 2.0);
        variable!(model, 0.0 <= z <= 2.0);
        variable!(model, on, Binary);
        param!(model, p = 1.0);
        constraint!(model, tree, p * x.exp() + y <= 4.0);
        constraint!(model, general, p * (y - 1.0).abs() + z.exp() <= 3.0);
        constraint!(model, range, 0.1 <= p * x + z <= 3.0);
        constraint!(model, fixed, x.exp() + z <= 5.0);
        constraint!(model, square, p * x * x + y <= 3.0);
        soc_constraint!(model, cone, [p * x, y + z] <= 2.5);
        soc_constraint!(model, other_cone, [x, y] <= 2.5);
        indicator_constraint!(model, other_cap, on == 1 => y <= 1.5);
        indicator_constraint!(model, cap, on == 1 => p * z <= 0.5);
        constraint!(model, force, on == 1.0);
        objective!(model, Max, x + y + z + p * (0.5 * x).sin());

        let options =
            GurobiOptions::default().verbose(false).update_mode(update_mode).mip_gap(1e-8);
        let mut solver = crate::GurobiPersistent::new();
        for value in [1.0, 1.5, 0.75, 1.25] {
            model.set_param(p, value).unwrap();
            let warm = solver.solve(&model, &options).unwrap().objective().unwrap();
            let cold = crate::Gurobi.solve(&model, &options).unwrap().objective().unwrap();
            assert!((warm - cold).abs() < 1e-4, "p {value}: {warm} != {cold}");
        }
        assert_eq!(solver.updates(), 3, "every change must update in place");
    }
}

#[test]
fn a_cone_head_that_may_turn_negative_rebuilds() {
    let model = Model::untyped("negative head");
    param!(model, low = 0.0);
    let t = model.__var("t").lb(low).ub(3.0).build();
    variable!(model, -5.0 <= x <= 5.0);
    model.add_soc_constraint("cone", [x], t);
    objective!(model, Min, t + 0.5 * x);

    let options = GurobiOptions::default().verbose(false);
    let mut solver = crate::GurobiPersistent::new();
    for value in [0.0, 1.0, -1.0] {
        model.set_param(low, value).unwrap();
        let warm = solver.solve(&model, &options).unwrap().objective().unwrap();
        assert!((warm - 0.5 * value.max(0.0)).abs() < 1e-4, "low {value}: {warm}");
    }
    assert_eq!(solver.updates(), 1, "only the nonnegative bound updates in place");
}
