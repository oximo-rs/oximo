use oximo_gdp::prelude::*;

#[test]
fn generated_names_skip_existing_suffixes_without_colliding_with_other_planned_rows() {
    let model = Model::untyped("name collisions");
    variable!(model, 0.0 <= x <= 10.0);
    for suffix in 0..9 {
        let name = if suffix == 0 {
            "__oximo_gdp_row10".to_owned()
        } else {
            format!("__oximo_gdp_row10_{suffix}")
        };
        model.add_constraint(name, x.ge(0.0));
    }
    model.add_constraint("__oximo_gdp_row11", x.ge(0.0));
    boolean_variable!(model, active);
    disjunct_constraint!(model, active, 1.0 <= x <= 2.0);
    let report = model.reformulate_gdp(BigM::default()).unwrap();
    let constraints = model.constraints();
    assert_eq!(constraints.algebraic().len(), 12);
    assert_eq!(
        constraints.algebraic()
            [report.rows[0].constraints[0].algebraic().expect("algebraic row").index()]
        .name,
        "__oximo_gdp_row10_9"
    );
    assert_eq!(
        constraints.algebraic()
            [report.rows[0].constraints[1].algebraic().expect("algebraic row").index()]
        .name,
        "__oximo_gdp_row11_1"
    );
}

#[test]
fn checked_numeric_rows_remove_only_exactly_cancelled_indicator_coefficients() {
    for nested in [false, true] {
        let model = Model::untyped("cancelled indicator");
        variable!(model, 0.0 <= x <= 10.0);
        boolean_variable!(model, parent);
        boolean_variable!(model, child);
        boolean_variable!(model, other);
        let row = if nested {
            disjunct_constraint!(model, parent, x <= 4.0);
            disjunction!(model, [child, other], parent = parent);
            disjunct_constraint!(model, child, x - 9.0 * parent.binary() <= 1.0)
        } else {
            disjunct_constraint!(model, child, x - 9.0 * child.binary() <= 1.0)
        };
        let report = model
            .reformulate_gdp(
                GdpReformulationOptions::new(BigM::default())
                    .with_big_m(row, BigMValues::upper(9.0)),
            )
            .unwrap();
        let generated =
            report.rows.last().unwrap().constraints[0].algebraic().expect("algebraic row");
        let arena = model.arena();
        let rows = model.constraints();
        let terms =
            oximo_expr::extract_linear(&arena, rows.algebraic()[generated.index()].lhs).unwrap();
        assert_eq!(terms.coeffs[0], (x.var_id().unwrap(), 1.0));
        if nested {
            assert_eq!(terms.coeffs.len(), 2);
            assert_eq!(terms.coeffs[1].0, parent.binary().var_id().unwrap());
            assert!(terms.coeffs[1].1 > 0.0 && terms.coeffs[1].1 < 1e-10);
        } else {
            assert_eq!(terms.coeffs.len(), 1);
        }
        assert!((rows.algebraic()[generated.index()].upper - 10.0).abs() < 1e-8);
    }
}

#[test]
fn report_clones_share_data_and_mutations_preserve_model_and_clone_history() {
    let model = Model::untyped("report sharing");
    variable!(model, 0.0 <= x <= 10.0);
    boolean_variable!(model, active);
    disjunct_constraint!(model, active, x <= 2.0);
    let mut report = model.reformulate_gdp(BigM::default()).unwrap();
    let clone = report.clone();
    let history = model.gdp_reformulations();
    assert_eq!(report.rows.as_ptr(), clone.rows.as_ptr());
    assert_eq!(report.rows.as_ptr(), history[0].rows.as_ptr());
    let generated = history[0].rows[0].constraints[0];
    report.rows[0].constraints.clear();
    report.booleans.clear();
    assert_eq!(clone.rows[0].constraints, vec![generated]);
    assert_eq!(history[0].rows[0].constraints, vec![generated]);
    assert_eq!(clone.booleans.len(), 1);
    assert_eq!(history[0].booleans.len(), 1);
    let mut owned = clone.into_owned();
    owned.rows.clear();
    assert_eq!(history[0].rows.len(), 1);
    drop(history);
    drop(model);
    assert_eq!(report.rows.len(), 1);
}

oximo_solver::profile! {
    #[derive(Debug)]
    struct QuadraticRows;
    name = "quadratic rows and cones";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval] => native;
    VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    SingleVariable in [Integer, Binary] => native;
    operators = all;
}

fn with_node_limit(options: &GdpReformulationOptions, limit: usize) -> GdpReformulationOptions {
    options.clone().with_planning_limits(GdpPlanningLimits {
        expression_nodes: Some(limit),
        ..GdpPlanningLimits::default()
    })
}

/// `required` private nodes are reported, sufficient, and necessary.
fn assert_private_nodes<T: GdpTarget>(
    model: &Model<T>,
    options: &GdpReformulationOptions,
    required: usize,
) {
    let summary = model.plan_gdp(options.clone()).unwrap();
    assert_eq!(summary.planning.private_expression_nodes, required);
    let copy = model.to_reformulated_gdp_model(with_node_limit(options, required)).unwrap();
    assert_eq!(copy.gdp_reformulations()[0].planning, summary.planning);

    if required > 0 {
        let source = model.to_string();
        for limit in [0, required - 1] {
            let error = model.reformulate_gdp(with_node_limit(options, limit)).unwrap_err();
            let resource = "private expression nodes";
            assert_eq!(error, GdpError::PlanningLimit { resource, required, limit });
        }
        assert!(model.has_unreformulated_gdp());
        assert_eq!(model.to_string(), source);
    }
}

#[test]
fn classifying_big_m_rows_counts_private_nodes() {
    let model = Model::<QuadraticRows>::new("quadratic");
    variable!(model, 0.0 <= x <= 2.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, x * x <= 1.0);
    let nodes = model.arena().len();
    assert_private_nodes(&model, &BigM::default().into(), nodes);

    let model = Model::<QuadraticRows>::new("cone");
    variable!(model, 0.0 <= x <= 2.0);
    variable!(model, 0.0 <= t <= 2.0);
    boolean_variable!(model, a);
    a.context().add_soc_constraint("cone", [x], t);
    let options =
        GdpReformulationOptions::new(BigM::default()).with_cone_output(GdpConeOutput::Algebraic);
    let nodes = model.arena().len();
    assert_private_nodes(&model, &options, nodes + 1);
}

#[test]
fn rows_that_need_no_classification_use_no_private_nodes() {
    let affine = Model::<QuadraticRows>::new("affine");
    variable!(affine, 0.0 <= x <= 2.0);
    boolean_variable!(affine, a);
    disjunct_constraint!(affine, a, x <= 1.0);
    assert_private_nodes(&affine, &BigM::default().into(), 0);

    let untyped = Model::untyped("every form");
    variable!(untyped, 0.0 <= x <= 2.0);
    boolean_variable!(untyped, a);
    disjunct_constraint!(untyped, a, x * x <= 1.0);
    assert_private_nodes(&untyped, &BigM::default().into(), 0);
}

#[test]
fn the_largest_private_arena_is_reported() {
    macro_rules! hull_nodes {
        ($model:expr) => {{
            let model = $model;
            variable!(model, 0.0 <= x <= 2.0);
            variable!(model, 0.0 <= w <= 2.0);
            boolean_variable!(model, a);
            disjunct_constraint!(model, a, x * w <= 1.0);
            let hull = Hull::default().with_quadratic(HullQuadratic::Homogeneous);
            let nodes = model.plan_gdp(hull).unwrap().planning.private_expression_nodes;
            assert!(nodes > model.arena().len());
            model.plan_gdp(with_node_limit(&hull.into(), nodes)).unwrap();
            nodes
        }};
    }

    assert_eq!(
        hull_nodes!(Model::<QuadraticRows>::new("typed")),
        hull_nodes!(Model::untyped("untyped"))
    );
}
