use oximo_core::prelude::*;

#[test]
fn bare_parameter_bounds_are_symbolic_and_every_write_path_checks_ordering() {
    let m = Model::untyped("symbolic bounds");

    param!(m, lo = 1.0);
    param!(m, hi = 4.0);
    variable!(m,lo<=x<=hi);
    assert_eq!(m.variables()[0].lb, Bound::Parameter(lo.param_id().unwrap()));
    assert!(m.set_param(lo, 5.0).is_err());
    assert!(lo.set_param_value(5.0).is_err());
    assert_eq!(m.param_value(lo.param_id().unwrap()), 1.0);

    m.set_params(&[(lo, 6.0), (hi, 8.0)]).unwrap();
    assert_eq!(m.variables()[0].resolved_bounds(&m.arena()), (6.0, 8.0));
    assert!(m.set_params(&[(lo, 2.0), (hi, f64::NAN)]).is_err());
    assert_eq!(m.param_value(lo.param_id().unwrap()), 6.0);

    m.fix(x, 7.0).unwrap();
    lo.set_param_value(99.0).unwrap();
    m.unfix_var(x.var_id().unwrap(), 0.0, hi).unwrap();
    assert!(hi.set_param_value(-1.0).is_err());
}

#[test]
fn indexed_and_parallel_bound_inputs_retain_parameters() {
    let m = Model::untyped("indexed bounds");

    param!(m,cap[i in 0..600]=10.0);
    variable!(m,0.0<=x[i in 0..600]<=cap[i]);
    m.set_param_idx(&cap, 399, 20.0).unwrap();

    assert_eq!(m.variables()[399].ub, Bound::Parameter(cap[399].param_id().unwrap()));
    assert_eq!(m.resolved_variables()[399].ub, 20.0);
    assert_eq!(x.len(), 600);
}

#[test]
fn declaration_checks_identity_composition_domains_and_nonfinite_data() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let m = Model::untyped("bounds");
    let other = Model::untyped("foreign");
    param!(m, p = 2.0);
    param!(other, q = 3.0);

    assert!(catch_unwind(AssertUnwindSafe(|| m.__var("foreign").ub(q))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| m.__var("composed").ub(2.0 * p + 1.0))).is_err());
    assert!(
        catch_unwind(AssertUnwindSafe(|| m.__var("binary").ub(p).domain(Domain::Binary).build()))
            .is_err()
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(m.set_param(p, bad).is_err());
    }
    assert!(m.set_param_id(ParamId(99), 1.0).is_err());
    assert!(
        m.set_param_ids(&[(p.param_id().unwrap(), 1.0), (p.param_id().unwrap(), 3.0)]).is_err()
    );
}

#[test]
fn reformulation_locks_bound_parameters_without_locking_the_source_copy() {
    let source = Model::untyped("SOS bound locks");
    param!(source, cap = 5.0);
    variable!(source,0.0<=x<=cap);
    variable!(source,0.0<=y<=cap);
    sos_constraint!(source, choice, SOS1, [x, y]);

    let transformed = source.to_reformulated_sos_model(SosReformulationOptions::default()).unwrap();
    assert!(transformed.set_param_id(cap.param_id().unwrap(), 6.0).is_err());

    source.set_param(cap, 6.0).unwrap();
    source.reformulate_sos(SosReformulationOptions::default()).unwrap();
    assert!(cap.set_param_value(7.0).is_err());
}

#[test]
fn expression_writes_invalidate_parameter_specific_soc_classification() {
    let model = Model::untyped("bound-dependent cone recognition");

    param!(model, floor = 0.0);
    variable!(model, x);
    variable!(model, t >= floor);
    constraint!(model, x.square() - t.square() <= 0.0);
    objective!(model, Min, t);
    assert!(model.signature().is_second_order_conic());
    assert!(!model.signature().has_discrete_variables());

    floor.set_param_value(-1.0).unwrap();
    assert!(model.signature().has_quadratic_rows());
    assert!(!model.signature().has_nonlinear());
    assert!(!model.signature().has_discrete_variables());

    floor.set_param_value(0.0).unwrap();
    assert!(model.signature().is_second_order_conic());
    assert!(!model.signature().has_discrete_variables());
}

#[test]
fn classification_uses_the_supplied_parameter_assignment_and_cache_revision() {
    let model = Model::untyped("saved classification");
    param!(model, floor = 0.0);
    variable!(model, x);
    variable!(model, t >= floor);
    constraint!(model, x.square() <= t.square());
    objective!(model, Min, t);

    let arena = model.arena();
    let variables: Vec<_> = model.variables().iter().map(|v| v.resolved(&arena)).collect();
    floor.set_param_value(-1.0).unwrap();
    assert!(model.signature().has_quadratic_rows());
    assert!(!model.signature().has_nonlinear());
    assert!(!model.signature().has_discrete_variables());
    assert!(model.__signature_at(&arena, &variables).is_second_order_conic());
    assert!(model.signature().has_quadratic_rows());
    assert!(!model.signature().has_nonlinear());
    assert!(!model.signature().has_discrete_variables());
}

#[test]
fn a_snapshot_arena_at_the_model_revision_neither_reads_nor_fills_the_cache() {
    let model = Model::untyped("snapshot isolation");
    param!(model, floor = 0.0);
    variable!(model, x);
    variable!(model, t >= floor);
    constraint!(model, x.square() <= t.square());
    objective!(model, Min, t);
    let floor_id = floor.param_id().unwrap();

    let fork = model.fork();
    model.set_param_id(floor_id, 0.5).unwrap();
    fork.set_param_id(floor_id, -1.0).unwrap();
    assert!(model.signature().is_second_order_conic());

    let arena = fork.arena();
    let variables: Vec<_> = fork.variables().iter().map(|v| v.resolved(&arena)).collect();
    assert!(model.__signature_at(&arena, &variables).has_quadratic_rows());
    assert!(!model.__signature_at(&arena, &variables).has_nonlinear());
    assert!(!model.__signature_at(&arena, &variables).has_discrete_variables());
    assert!(model.signature().is_second_order_conic());
}

#[test]
fn handle_bound_replacement_checks_identity_and_preserves_failed_writes() {
    let model = Model::untyped("replace bounds");
    let foreign = Model::untyped("foreign");
    param!(model, cap = 5.0);
    param!(foreign, other_cap = 9.0);
    variable!(model, 0.0 <= x <= cap);
    variable!(foreign, other_x);

    for result in [
        model.set_bounds(other_x, 0.0, 1.0),
        model.set_bounds(x + x, 0.0, 1.0),
        model.set_bounds(x, 0.0, other_cap),
        model.set_bounds(x, 6.0, cap),
    ] {
        assert!(result.is_err());
    }
    assert_eq!(model.variables()[0].resolved_bounds(&model.arena()), (0.0, 5.0));
    assert!(cap.set_param_value(-1.0).is_err());

    model.fix(x, 2.0).unwrap();
    model.set_bounds(x, 1.0, cap).unwrap();
    assert!(cap.set_param_value(0.5).is_err());
    cap.set_param_value(8.0).unwrap();
    assert_eq!(model.variables()[0].resolved_bounds(&model.arena()), (1.0, 8.0));

    model.set_bounds(x, 0.0, 10.0).unwrap();
    cap.set_param_value(-1.0).unwrap();

    sos_constraint!(model, choice, SOS1, [x]);
    model.reformulate_sos(SosReformulationOptions::default()).unwrap();
    assert!(matches!(model.set_bounds(x, 0.0, 20.0), Err(ModelError::FrozenVariable(_))));
}
