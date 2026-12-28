use super::indexed::{format_index_name, format_index_name_small};
use super::signature::PAR_SIGNATURE_THRESHOLD;
use super::{ConstraintRef, Model};
use crate::constraint::RangeConstraintIds;
use crate::constraint::{ConstraintId, RangeConstraintHandles, Relate};
use crate::set::{IndexKey, Set};
use crate::sos::SosType;
use oximo_expr::{ExprClass, ModelMismatchError, classify, extract_linear};

use std::panic::{AssertUnwindSafe, catch_unwind};

#[test]
fn plain_scalar_families_keep_cold_metadata_absent_through_reads_and_forks() {
    use crate::prelude::*;
    rayon::ThreadPoolBuilder::new().num_threads(6).build().unwrap().install(|| {
        for parallel in [false, true] {
            let model = Model::untyped("lazy scalar metadata");
            variable!(model, x);
            let keys = Set::range(0..2048);
            model.add_constraints_over_with(
                "rows",
                &keys,
                &|i: usize| x.le(i as f64),
                Some(parallel),
            );
            objective!(model, Min, x);
            assert!(model.implicit_scalars.get());
            assert_eq!(model.scalar_declarations.get(), keys.len());
            let key = model.__update_key();
            assert_eq!(model.semantic_constraints_ref().iter().count(), keys.len());
            model.visit_alternative_lowerings(|_| panic!("unexpected lowering"));
            assert!(model.alternative_lowering_view(ConstraintId(0).into()).is_none());
            assert!(model.sos_reformulations().is_empty());
            assert!(model.indicator_reformulations().is_empty());
            let _dependencies = model.parameter_dependencies();
            assert_eq!(model.__update_key(), key);
            assert!(model.semantics.borrow().is_none());
            assert!(model.alternative_scalar_views.borrow().is_none());
            assert!(model.inactive_scalar_views.borrow().is_none());
            assert!(model.sos_reformulations.borrow().is_none());
            assert!(model.indicator_reformulations.borrow().is_none());
            assert!(model.semantic_objective.borrow().is_none());

            let views = model.semantic_constraints_ref();
            let fork = model.fork();
            assert!(fork.semantics.borrow().is_none());
            assert!(fork.semantic_objective.borrow().is_none());
            assert_eq!(views.len(), fork.num_constraints());
            assert!(
                catch_unwind(AssertUnwindSafe(|| {
                    model.set_constraint_origin(
                        ConstraintId(0).into(),
                        crate::ConstraintOrigin::Range("test".into()),
                    );
                }))
                .is_err()
            );
            drop(views);
            assert_eq!(model.__update_key(), key);
        }
    });
}

#[test]
fn objective_cache_reads_preserve_update_keys_and_forks_rebind_lazily() {
    use crate::prelude::*;
    let model = Model::untyped("objective cache");
    variable!(model, x);
    param!(model, p = 2.0);
    objective!(model, Min, p * x);
    let key = model.__update_key();
    let snapshot = model.semantic_objective();
    assert_eq!(snapshot.as_ref().unwrap().function.model_id(), model.id());
    assert_eq!(model.__update_key(), key);
    assert!(catch_unwind(AssertUnwindSafe(|| model.__core_maximize(x))).is_err());
    assert_eq!(model.__update_key(), key);
    let fork = model.fork();
    assert!(fork.semantic_objective.borrow().is_none());
    assert_eq!(fork.semantic_objective().as_ref().unwrap().function.model_id(), fork.id());
    drop(snapshot);

    let native = model.objective();
    assert!(catch_unwind(AssertUnwindSafe(|| model.__feasibility())).is_err());
    assert_eq!(model.__update_key(), key);
    assert!(!model.is_feasibility());
    drop(native);

    objective!(model, Max, x.square());
    assert!(model.semantic_objective.borrow().is_none());
    assert_ne!(model.__update_key(), key);
    let key = model.__update_key();
    assert!(
        model
            .semantic_objective()
            .as_ref()
            .unwrap()
            .function
            .signature()
            .is::<crate::ScalarFunctionData<Quadratic>>()
    );
    p.set_param_value(4.0).unwrap();
    assert_eq!(model.__update_key(), key);
    objective!(model, Feasibility);
    let key = model.__update_key();
    assert!(model.is_feasibility());
    assert!(model.semantic_objective().is_none());
    assert_eq!(model.__update_key(), key);
    assert!(model.fork().semantic_objective.borrow().is_none());
    objective!(model, Min, x);
    assert!(!model.is_feasibility());
    assert!(model.semantic_objective().is_some());
}

#[test]
fn update_key_ignores_parameter_registration_and_names_but_tracks_new_uses() {
    use crate::prelude::*;
    let m = Model::untyped("parameter metadata");

    param!(m, p = 1.0);
    variable!(m, x);
    objective!(m, Min, p * x);
    let key = m.__update_key();
    param!(m, unused = 2.0);
    assert_eq!(key, m.__update_key());

    m.parameters.borrow_mut()[0].name = "renamed".into();
    *m.param_names.borrow_mut() = super::family_names::NameIndex::default();
    m.param_names.borrow_mut().vacant(&"renamed".into()).unwrap().insert(0);
    assert_eq!(key, m.__update_key());

    objective!(m, Min, unused * x);
    assert_ne!(key, m.__update_key());
}

#[test]
fn metadata_batches_preserve_names_ids_and_atomicity_on_fresh_and_populated_forks() {
    use super::variables::{PendingParam, PendingVar};
    use crate::Domain;

    for populated in [false, true] {
        let source = Model::untyped("metadata");
        if populated {
            source.__untyped_var("existing_x").build();
            source.__param("existing_p", 5.0);
        }
        let model = source.fork();
        let first = usize::from(populated);
        let vars = [
            PendingVar { name: "x".into(), lb: (-1.0).into(), ub: 4.0.into() },
            PendingVar { name: "y".into(), lb: 0.0.into(), ub: 8.0.into() },
        ];
        let params = [
            PendingParam { name: "p".into(), value: 11.0 },
            PendingParam { name: "q".into(), value: 13.0 },
        ];
        let handles = model.register_vars_batch(&vars, Domain::Integer, None);
        let parameters = model.register_params_batch(&params, None);
        for (offset, (variable, parameter)) in handles.iter().zip(&parameters).enumerate() {
            assert_eq!(variable.var_id().unwrap().index(), first + offset);
            assert_eq!(parameter.param_id().unwrap().index(), first + offset);
            assert_eq!(model.variable_id(&vars[offset].name), variable.var_id());
            assert_eq!(model.parameter_id(&params[offset].name), parameter.param_id());
            assert_eq!(model.param_value_of(parameter).unwrap(), Some(params[offset].value));
            assert_eq!(model.resolved_variables()[first + offset].domain, Domain::Integer);
        }
        assert_eq!(source.num_variables(), first);
        assert!(source.variable_id("x").is_none());
        assert!(source.parameter_id("p").is_none());

        let before = model.arena().len();
        assert!(
            catch_unwind(AssertUnwindSafe(|| model.register_vars_batch(&vars, Domain::Real, None)))
                .is_err()
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| model.register_params_batch(&params, None))).is_err()
        );
        assert_eq!(model.num_variables(), first + 2);
        assert_eq!(model.arena().len(), before);
    }

    let model = Model::untyped("duplicate_batch");
    let vars = [
        PendingVar { name: "duplicate".into(), lb: 0.0.into(), ub: 1.0.into() },
        PendingVar { name: "duplicate".into(), lb: 0.0.into(), ub: 1.0.into() },
    ];
    let params = [
        PendingParam { name: "duplicate".into(), value: 1.0 },
        PendingParam { name: "duplicate".into(), value: 2.0 },
    ];
    assert!(
        catch_unwind(AssertUnwindSafe(|| model.register_vars_batch(&vars, Domain::Real, None)))
            .is_err()
    );
    assert!(catch_unwind(AssertUnwindSafe(|| model.register_params_batch(&params, None))).is_err());
    assert_eq!(model.num_variables(), 0);
    assert_eq!(model.arena().len(), 0);
    assert!(model.variable_id("duplicate").is_none());
    assert!(model.parameter_id("duplicate").is_none());
}

#[test]
fn inline_indexed_variable_names_match_existing_rendering() {
    let keys = [
        IndexKey::Int(-123),
        IndexKey::Str("áβ🙂".into()),
        IndexKey::Tuple(vec![IndexKey::Int(7), IndexKey::Str("a,b".into())].into()),
    ];
    for base in ["x", "αβ", "very_long_indexed_variable_name_beyond_inline_capacity"] {
        for key in &keys {
            assert_eq!(format_index_name_small(base, key).as_str(), format_index_name(base, key));
        }
    }
}

#[test]
fn param_times_var_keeps_model_linear() {
    let m = Model::untyped("p");
    let param = &m.__param("param", 4.0);
    let x = &m.__untyped_var("x").lb(0.0).build();
    m.__core_minimize(param * x);
    assert!(m.signature().is_linear());
}

#[test]
fn param_coeff_resolves_and_rebinds() {
    let m = Model::untyped("p");
    let param = &m.__param("param", 4.0);
    let x = &m.__untyped_var("x").lb(0.0).build();
    let obj = *param * x;

    let coeff = |m: &Model| {
        let arena = m.arena();
        extract_linear(&arena, obj.id()).expect("linear").coeffs[0].1
    };
    assert!((coeff(&m) - 4.0).abs() < f64::EPSILON);

    m.set_param(param, 9.0).unwrap();
    assert!((coeff(&m) - 9.0).abs() < f64::EPSILON);
    assert_eq!(m.parameter_id("param"), Some(param.param_id().unwrap()));
}

#[test]
fn param_value_reads_live_arena_value() {
    let m = Model::untyped("p");
    let param = &m.__param("param", 4.0);
    let id = param.param_id().unwrap();
    assert!((m.param_value(id) - 4.0).abs() < f64::EPSILON);
    assert!((m.param_value_of(param).unwrap().unwrap() - 4.0).abs() < f64::EPSILON);

    m.set_param(param, 7.5).unwrap();
    assert!((m.param_value(id) - 7.5).abs() < f64::EPSILON);

    let x = &m.__untyped_var("x").build();
    assert!(m.param_value_of(x).unwrap().is_none());
}

#[test]
fn handle_mutations_reject_foreign_models_without_changing_colliding_slots() {
    let source = Model::untyped("source");
    let target = Model::untyped("target");
    let source_x = &source.__untyped_var("x").build();
    let target_x = &target.__untyped_var("x").lb(-1.0).ub(1.0).build();
    let source_p = source.__param("p", 7.0);
    let target_p = target.__param("p", 3.0);

    let expected = ModelMismatchError::new(target.id(), source.id());
    assert_eq!(target.fix(source_x, 0.5), Err(expected.into()));
    assert_eq!(target.set_initial(source_x, 0.5), Err(expected.into()));
    assert_eq!(target.set_param(source_p, 9.0), Err(expected.into()));

    let variable = &target.resolved_variables()[target_x.var_id().unwrap().index()];
    assert_eq!((variable.lb, variable.ub, variable.initial), (-1.0, 1.0, None));
    assert_eq!(target.param_value_of(target_p).unwrap(), Some(3.0));
    assert_ne!(source.id(), target.id());
    assert_eq!(source_x.model_id(), source.id());
}

#[test]
fn arena_snapshot_is_not_live_after_parameter_rebind() {
    let m = Model::untyped("snapshot");
    let param = &m.__param("p", 1.0);
    let id = param.param_id().unwrap();
    let snapshot = m.arena();
    m.set_param(param, 2.0).unwrap();
    assert!((snapshot.param_value(id) - 1.0).abs() < f64::EPSILON);
    assert!((m.param_value(id) - 2.0).abs() < f64::EPSILON);
}

#[test]
#[should_panic(expected = "different model")]
fn indexed_constraints_reject_foreign_expression_arenas() {
    let target = Model::untyped("target");
    let foreign = Model::untyped("foreign");
    let x = &foreign.__untyped_var("x").build();
    let keys = Set::range(0..1024);
    target.add_constraints_over_with("c", &keys, &|_| (*x).le(1.0), Some(true));
}

#[test]
fn set_param_invalidates_signature_cache() {
    let m = Model::untyped("p");
    let p = m.__param("p", 1.0);
    let x = &m.__untyped_var("x").lb(0.0).build();
    m.__core_add_constraint("c", (p * x).le(10.0));
    assert!(m.signature().is_linear());
    m.set_param(p, 2.0).unwrap();
    assert!(m.signature().is_linear());
}

#[test]
fn unified_constraints_include_inactive_entries() {
    let m = Model::untyped("inactive");
    let x = &m.__untyped_var("x").build();
    let t = &m.__untyped_var("t").lb(0.0).build();
    m.__core_add_constraint("row", (*x).le(1.0));
    m.add_soc_constraint("cone", [*x], t);
    m.add_sos_constraint("sos", SosType::Sos1, [(x, 1.0)]);
    m.constraints.borrow_mut()[0].active = false;
    m.soc_constraints.borrow_mut()[0].active = false;
    m.sos_constraints.borrow_mut()[0].active = false;

    let constraints = m.constraints();
    assert_eq!(constraints.len(), 3);
    assert!(constraints.iter().all(|entry| match entry {
        ConstraintRef::PositiveSemidefinite { constraint, .. } => !constraint.active,
        ConstraintRef::Algebraic { constraint, .. } => !constraint.active,
        ConstraintRef::SecondOrderCone { constraint, .. } => !constraint.active,
        ConstraintRef::SpecialOrderedSet { constraint, .. } => !constraint.active,
        ConstraintRef::Indicator { constraint, .. } => !constraint.active,
    }));
}

#[test]
fn uncached_signature_inference_leaves_signature_cache_empty() {
    let m = Model::untyped("uncached_signature");
    let x = &m.__untyped_var("x").build();
    m.__core_minimize(*x);
    for _ in 0..PAR_SIGNATURE_THRESHOLD {
        m.__untyped_add_constraint_auto(x.powi(2).le(1.0));
    }

    assert!(m.infer_signature(false).has_quadratic_rows());
    assert_eq!(m.cached_signature.get(), None);
    assert!(m.infer_signature(true).has_quadratic_rows());
    assert_eq!(m.cached_signature.get(), None);

    let signature = m.signature();
    assert!(signature.has_quadratic_rows());
    assert_eq!(m.cached_signature.get(), Some(signature));
}

#[test]
#[should_panic(expected = "parameter name \"dup\" is already registered")]
fn duplicate_param_name_panics() {
    let m = Model::untyped("p");
    let _a = m.__param("dup", 1.0);
    let _b = m.__param("dup", 2.0);
}

#[test]
fn indexed_param_dense_value_and_per_key_rebind() {
    let m = Model::untyped("ip");
    let items = Set::range(0..3);
    let data = [10.0, 20.0, 30.0];
    let cost = m.__indexed_param("cost", &items, |i: usize| data[i]);

    assert!(cost.is_dense());
    assert_eq!(cost.len(), 3);
    assert_eq!(m.num_parameters(), 3);
    assert!(m.parameter_id("cost[0]").is_some());
    assert!(m.parameter_id("cost[2]").is_some());
    assert!((m.param_value_idx(&cost, 1usize).unwrap().unwrap() - 20.0).abs() < f64::EPSILON);

    let x = &m.__untyped_var("x").lb(0.0).build();
    let obj = cost.at([1]) * x;
    let coeff = |m: &Model| {
        let arena = m.arena();
        extract_linear(&arena, obj.id()).expect("linear").coeffs[0].1
    };
    assert!((coeff(&m) - 20.0).abs() < f64::EPSILON);

    m.set_param_idx(&cost, 1usize, 99.0).unwrap();
    assert!((coeff(&m) - 99.0).abs() < f64::EPSILON);
    assert!((m.param_value_idx(&cost, 1usize).unwrap().unwrap() - 99.0).abs() < f64::EPSILON);
    assert!((m.param_value_idx(&cost, 0usize).unwrap().unwrap() - 10.0).abs() < f64::EPSILON);
}

#[test]
fn set_param_idx_rejects_foreign_family() {
    let a = Model::untyped("a");
    let b = Model::untyped("b");
    let items = Set::range(0..2);
    let pa = a.__indexed_param("p", &items, |_i: usize| 1.0);
    let pb = b.__indexed_param("p", &items, |_i: usize| 2.0);
    assert_eq!(
        b.set_param_idx(&pa, 0usize, 5.0),
        Err(ModelMismatchError::new(b.id(), a.id()).into())
    );
    assert_eq!(b.param_value_idx(&pb, 0usize).unwrap(), Some(2.0));
}

#[test]
fn indexed_param_sparse_string_keyed() {
    let m = Model::untyped("ips");
    let plants = Set::strings(["a", "b"]);
    let price = m.__indexed_param(
        "price",
        &plants,
        |p: smol_str::SmolStr| if p == "a" { 1.5 } else { 2.5 },
    );
    assert!(!price.is_dense());
    assert_eq!(price.len(), 2);
    assert!((m.param_value_idx(&price, "a").unwrap().unwrap() - 1.5).abs() < f64::EPSILON);
    assert!((m.param_value_idx(&price, "b").unwrap().unwrap() - 2.5).abs() < f64::EPSILON);
    assert!(m.param_value_idx(&price, "z").unwrap().is_none());
}

#[test]
fn signature_forced_serial_and_parallel_classification_agree() {
    let qcp = Model::untyped("qcp");
    let x = &qcp.__untyped_var("x").build();
    let y = &qcp.__untyped_var("y").build();
    qcp.__core_minimize(x + y);
    for i in 0..PAR_SIGNATURE_THRESHOLD + 3 {
        qcp.__untyped_add_constraint_auto((x.powi(2) + y).le(i as f64 + 1.0));
    }
    assert!(qcp.infer_signature(false).has_quadratic_rows());
    assert_eq!(qcp.infer_signature(false), qcp.infer_signature(true));
    assert_eq!(qcp.infer_signature(false), qcp.infer_signature_with(None));

    let socp = Model::untyped("socp");
    let x = &socp.__untyped_var("x").build();
    let t = &socp.__untyped_var("t").lb(0.0).build();
    socp.__core_minimize(t);
    for _ in 0..PAR_SIGNATURE_THRESHOLD + 3 {
        socp.__untyped_add_constraint_auto((x.powi(2) - t.powi(2)).le(0.0));
    }
    assert!(socp.infer_signature(false).is_second_order_conic());
    assert_eq!(socp.infer_signature(false), socp.infer_signature(true));
    assert_eq!(socp.infer_signature(false), socp.infer_signature_with(None));

    let nlp = Model::untyped("nlp");
    let x = &nlp.__untyped_var("x").build();
    let y = &nlp.__untyped_var("y").build();
    let z = &nlp.__untyped_var("z").build();
    nlp.__core_minimize(x + y + z);
    for _ in 0..PAR_SIGNATURE_THRESHOLD + 3 {
        nlp.__untyped_add_constraint_auto((x * y * z).le(1.0));
    }
    assert!(nlp.infer_signature(false).has_nonlinear_rows());
    assert_eq!(nlp.infer_signature(false), nlp.infer_signature(true));
}

#[test]
fn arena_snapshot_allows_nested_model_reads() {
    let model = Model::untyped("nested_reads");
    let x = &model.__untyped_var("x").build();
    model.__core_minimize(x);

    let arena = model.arena();
    assert!(model.signature().is_linear());
    assert!(matches!(arena.get(x.id()), oximo_expr::ExprNode::Var(_)));
}

#[test]
fn indexed_constraint_handles_match_in_serial_and_parallel() {
    #[derive(Debug, PartialEq, Eq)]
    struct Handles {
        ordinary: Vec<(usize, ConstraintId)>,
        ranges: Vec<(usize, RangeConstraintIds)>,
    }

    fn build(parallel: bool, keys: &Set<usize>) -> Handles {
        let model = Model::untyped("family_id_parity");
        let x = &model.__untyped_var("x").build();
        model.__core_add_constraint("prior", (*x).ge(0.0));
        let ordinary =
            model.add_constraints_over_with("c", keys, &|_| (*x).le(5.0), Some(parallel));
        let ranges = model.add_range_constraints_over_with(
            "r",
            keys,
            &|i| (if i % 2 == 0 { (*x + 1.0).as_dynamic() } else { x.powi(2) }, 0.0, 10.0),
            Some(parallel),
        );
        for (key, id) in ordinary.iter() {
            assert_eq!(ordinary.get(key), Some(id));
            assert_eq!(model.constraint_handle(&format!("c[{key}]")), Some(id.erase()));
        }
        for (key, ids) in ranges.iter() {
            assert_eq!(ranges.get(key), Some(ids));
            match ids {
                RangeConstraintHandles::Interval(id) => {
                    assert_eq!(model.constraint_handle(&format!("r[{key}]")), Some(id.erase()));
                    let row = &model.constraints.borrow()[id.index()];
                    assert_eq!((row.lower, row.upper), (0.0, 10.0));
                    assert_eq!(classify(&model.arena(), row.lhs), ExprClass::Linear);
                }
                RangeConstraintHandles::Split { lower, upper } => {
                    assert_eq!(
                        model.constraint_handle(&format!("r[{key}]_lo")),
                        Some(lower.erase())
                    );
                    assert_eq!(
                        model.constraint_handle(&format!("r[{key}]_hi")),
                        Some(upper.erase())
                    );
                    let rows = model.constraints.borrow();
                    assert_eq!(rows[lower.index()].lower.to_bits(), 0.0_f64.to_bits());
                    assert_eq!(rows[upper.index()].upper.to_bits(), 10.0_f64.to_bits());
                    assert_eq!(
                        classify(&model.arena(), rows[lower.index()].lhs),
                        ExprClass::Quadratic
                    );
                }
            }
        }
        Handles {
            ordinary: ordinary.iter().map(|(key, handle)| (key, handle.row_id())).collect(),
            ranges: ranges.iter().map(|(key, handles)| (key, handles.ids())).collect(),
        }
    }

    rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| {
        for keys in [Set::range(3..1030), Set::from_ints([8, 1, 6, 3, 4])] {
            assert_eq!(build(false, &keys), build(true, &keys));
        }
    });
}

#[test]
#[expect(clippy::too_many_lines)]
fn indexed_build_forced_parallel_matches_serial_for_every_family() {
    #[derive(Debug, PartialEq)]
    struct Digest {
        variables: Vec<String>,
        parameters: Vec<(String, f64)>,
        rows: Vec<String>,
        typed: Vec<String>,
        arena_len: usize,
    }

    fn digest(parallel: bool) -> Digest {
        let model = Model::untyped("indexed_parity");
        let keys = Set::range(0..128usize);
        let x = model
            .__untyped_indexed_var("x", &keys)
            .lb_by(|i: usize| -(i as f64))
            .ub_by(|i: usize| i as f64 + 10.0)
            .parallel_for_benchmark(parallel)
            .build();
        let y = model.__untyped_indexed_var("y", &keys).parallel_for_benchmark(parallel).build();
        let values = |i: usize| i as f64 + 0.5;
        let p = model.indexed_param_with("p".to_owned(), &keys, &values, Some(parallel));

        let algebraic = |i: usize| (2.0 * x[i] + p[i]).le(i as f64 + 20.0);
        model.add_constraints_over_with("c", &keys, &algebraic, Some(parallel));
        let ranges = |i: usize| (y[i] + 1.0, -(i as f64), i as f64 + 5.0);
        model.add_range_constraints_over_with("r", &keys, &ranges, Some(parallel));
        let symbolic_ranges = |i: usize| (x[i] + 2.0, -p[i], p[i] + 3.0);
        model.add_range_constraints_over_with("sr", &keys, &symbolic_ranges, Some(parallel));
        let t = model.__untyped_var("t").lb(0.0).build();
        let cones = |i: usize| ([x[i] + 1.0, y[i] - 1.0], t + p[i]);
        model.add_soc_constraints_over_with("q", &keys, &cones, Some(parallel));
        let rotated = |i: usize| {
            ([x[i] - 2.0], crate::function_set::RotatedHead(t + p[i], f64::midpoint(i as f64, 1.0)))
        };
        model.add_soc_constraints_over_with("rq", &keys, &rotated, Some(parallel));
        let explicit_sos = |i: usize| [(x[i], 1.0), (y[i], 2.0)];
        model.add_sos_constraints_over_with(
            "s",
            &keys,
            SosType::Sos1,
            &explicit_sos,
            Some(parallel),
        );
        let auto_sos = |i: usize| [x[i], y[i]];
        model.add_sos_constraints_over_auto_weights_with(
            "a",
            &keys,
            SosType::Sos2,
            &auto_sos,
            Some(parallel),
        );

        let variables = model
            .resolved_variables()
            .iter()
            .map(|variable| {
                format!(
                    "{}:{:?}:{}:{}:{}",
                    variable.name, variable.id, variable.lb, variable.ub, variable.domain
                )
            })
            .collect();
        let parameters = model
            .parameters()
            .iter()
            .map(|parameter| (parameter.name.to_string(), model.param_value(parameter.id)))
            .collect();
        let arena = model.arena();
        let constraints = model.constraints();
        let rows = constraints
            .algebraic()
            .iter()
            .map(|constraint| {
                let terms = extract_linear(&arena, constraint.lhs).unwrap();
                format!(
                    "{}:{:?}:{}:{}:{}",
                    constraint.name,
                    terms.coeffs,
                    terms.constant,
                    constraint.lower,
                    constraint.upper
                )
            })
            .collect();
        let mut typed = constraints
            .second_order_cones()
            .iter()
            .map(|constraint| {
                let terms: Vec<_> = constraint
                    .terms()
                    .iter()
                    .map(|&term| extract_linear(&arena, term).unwrap().into_owned())
                    .collect();
                let bound = constraint.head().map(|r| extract_linear(&arena, r).unwrap());
                format!("{}:{terms:?}:{bound:?}", constraint.name)
            })
            .collect::<Vec<_>>();
        typed.extend(
            constraints.special_ordered_sets().iter().map(|constraint| format!("{constraint:?}")),
        );
        let arena_len = arena.len();
        Digest { variables, parameters, rows, typed, arena_len }
    }

    assert_eq!(digest(false), digest(true));
}

#[test]
fn parallel_duplicate_name_failure_does_not_mutate_model_or_arena() {
    let model = Model::untyped("indexed_atomicity");
    let x = &model.__untyped_var("x").build();
    let duplicate_keys = Set::from_ints([0usize, 0]);
    let arena_len = model.arena().len();
    let rule = |i: usize| (x + i as f64).le(1.0);
    let result = catch_unwind(AssertUnwindSafe(|| {
        model.add_constraints_over_with("dup", &duplicate_keys, &rule, Some(true));
    }));
    assert!(result.is_err());
    assert_eq!(model.num_constraints(), 0);
    assert_eq!(model.arena().len(), arena_len);

    model.__core_add_constraint("after", x.le(2.0));
    assert_eq!(model.constraint_id("after"), Some(ConstraintId(0)));
}

#[test]
fn parallel_range_failure_does_not_mutate_model_or_arena() {
    for duplicate_name in [false, true] {
        let model = Model::untyped("range_batch_atomicity");
        let x = &model.__untyped_var("x").build();
        let prior = model.__core_add_constraint("r[17]_hi", x.le(2.0));
        let arena_len = model.arena().len();
        let keys = Set::range(0..128usize);
        let rule = |i: usize| {
            let body = if i.is_multiple_of(2) { (x + 1.0).as_dynamic() } else { x.powi(2) };
            assert!(duplicate_name || i != 17, "deliberate range callback panic");
            (body, 0.0, 10.0)
        };
        let result = catch_unwind(AssertUnwindSafe(|| {
            model.add_range_constraints_over_with("r", &keys, &rule, Some(true));
        }));
        assert!(result.is_err());
        assert_eq!(model.num_constraints(), 1);
        assert_eq!(model.constraint_handle("r[17]_hi"), Some(prior.erase()));
        assert_eq!(model.arena().len(), arena_len);

        // The failed batch must also release the arena for subsequent builds.
        let family =
            model.add_range_constraints_over_with("after", &keys, &|_| (*x, 0.0, 1.0), Some(true));
        assert_eq!(family.get(0).unwrap().ids(), RangeConstraintIds::Interval(ConstraintId(1)));
        assert_eq!(model.num_constraints(), 129);
    }
}

#[test]
fn parallel_callback_panic_does_not_mutate_model_or_arena() {
    let model = Model::untyped("indexed_callback_atomicity");
    let x = &model.__untyped_var("x").build();
    let keys = Set::range(0..128usize);
    let arena_len = model.arena().len();
    let rule = |i: usize| {
        let constraint = (x + i as f64).le(1.0);
        assert_ne!(i, 17, "deliberate callback panic");
        constraint
    };
    let result = catch_unwind(AssertUnwindSafe(|| {
        model.add_constraints_over_with("panic", &keys, &rule, Some(true));
    }));
    assert!(result.is_err());
    assert_eq!(model.num_constraints(), 0);
    assert_eq!(model.arena().len(), arena_len);

    model.__core_add_constraint("after", x.le(2.0));
    assert_eq!(model.constraint_id("after"), Some(ConstraintId(0)));
}

#[test]
fn scalar_dual_recovery_requires_a_semantic_record_even_for_an_existing_row() {
    let model = Model::untyped("raw row without semantics");

    let root = model.__constant(0.0).id();
    model.constraints.borrow_mut().push(crate::AlgebraicConstraint {
        name: "raw".into(),
        lhs: root,
        lower: 0.0,
        upper: 1.0,
        active: true,
        signature: None,
    });

    let handle = model.constraint_handle_from_id(ConstraintId(0)).unwrap();
    assert!(model.scalar_dual_handle(handle).unwrap().is_none());
    assert_eq!(
        model.require_scalar_dual_handle(handle),
        Err(crate::ScalarDualHandleError::MissingScalarView(handle.id()))
    );
}

#[test]
fn repeated_keys_are_rejected_before_any_registration() {
    let model = Model::untyped("repeated_keys");
    let x = &model.__untyped_var("x").build();
    let keys = Set::from_ints([5usize, 6, 5]);
    let arena_len = model.arena().len();
    let attempts: [&dyn Fn(); 4] = [
        &|| drop(model.__untyped_indexed_var("v", &keys).build()),
        &|| drop(model.__indexed_param("p", &keys, |i: usize| i as f64)),
        &|| {
            drop(
                model.__untyped_add_constraints_over("c", &keys, |i: usize| (x + i as f64).le(1.0)),
            );
        },
        &|| drop(model.__untyped_add_range_constraints_over("r", &keys, |_: usize| (*x, 0.0, 1.0))),
    ];
    for attempt in attempts {
        let panic = catch_unwind(AssertUnwindSafe(attempt)).unwrap_err();
        let message = panic.downcast_ref::<&str>().copied().unwrap_or_default();
        assert!(message.contains("must not repeat a key"), "{message}");
    }
    assert_eq!(model.num_variables(), 1);
    assert_eq!(model.num_parameters(), 0);
    assert_eq!(model.num_constraints(), 0);
    assert_eq!(model.arena().len(), arena_len);
}

mod constraint_origins {
    use crate::prelude::*;
    use crate::{AnyScalarFunctionData, ConstraintOrigin, ScalarFunctionData};

    #[test]
    fn fork_first_edits_detach_names_bounds_parameters_and_provenance() {
        let model = Model::untyped("fork lifecycle");
        variable!(model, 0.0 <= x <= 10.0);
        param!(model, p = 2.0);
        let row = constraint!(model, row, x <= p);
        let snapshot = model.semantic_constraint(row).unwrap().unwrap();
        let fork = model.fork();
        let fork_row = fork.semantic_constraint_handle(row.id()).unwrap();
        fork.fix_var(x.var_id().unwrap(), 4.0).unwrap();
        fork.set_param_id(p.param_id().unwrap(), 8.0).unwrap();
        fork.set_constraint_origin(fork_row.id(), ConstraintOrigin::Range("fork range".into()));
        variable!(fork, y >= 0.0);
        constraint!(fork, added, y <= 3.0);

        assert_eq!(model.resolved_variables()[0].ub, 10.0);
        assert_eq!(model.param_value_of(p).unwrap(), Some(2.0));
        assert!(!model.contains_constraint_name("added"));
        assert!(matches!(snapshot.origin, ConstraintOrigin::Declared));
        assert!(matches!(
            model.semantic_constraint(row).unwrap().unwrap().origin,
            ConstraintOrigin::Declared
        ));
        assert!(matches!(
            fork.semantic_constraint(fork_row).unwrap().unwrap().origin,
            ConstraintOrigin::Range(_)
        ));

        let views = model.semantic_constraints_ref();
        let guarded_fork = model.fork();
        assert_eq!(guarded_fork.num_constraints(), views.len());
        assert_eq!(
            guarded_fork.semantic_constraints()[0].pair.function.model_id(),
            guarded_fork.id()
        );
    }
    #[test]
    fn indexed_interval_provenance_survives_mixed_registration_and_fork_edits() {
        rayon::ThreadPoolBuilder::new().num_threads(6).build().unwrap().install(|| {
            for cone_first in [false, true] {
                let model = Model::untyped("indexed interval provenance");
                variable!(model, x);
                if cone_first {
                    model.add_soc_constraint("cone", [x], x + 4.0);
                } else {
                    constraint!(model, prior, x >= 0.0);
                }

                model.__add_range_constraints_over("bands", &Set::range(0..1024), |i: usize| {
                    (x + 1.0, 0.0, f64::from(u32::try_from(i).unwrap()) + 2.0)
                });
                let fork = model.fork();

                for i in [0, 511, 1023] {
                    let name = format!("bands[{i}]");
                    let source = model.constraint_handle(&name).unwrap();
                    let copied = fork.constraint_handle(&name).unwrap();
                    for (owner, handle) in [(&model, source), (&fork, copied)] {
                        let record = owner.semantic_constraint(handle).unwrap().unwrap();
                        assert!(matches!(
                            record.origin,
                            ConstraintOrigin::Range(ref range) if range.as_str() == name
                        ));
                        assert_eq!(record.pair.function.model_id(), owner.id());
                        assert!(
                            record.pair.function.signature().is::<ScalarFunctionData<Affine>>()
                        );
                        assert!(record.pair.set.signature().is::<Interval>());
                    }

                    fork.set_constraint_origin(copied.id(), ConstraintOrigin::Declared);
                    assert!(matches!(
                        model.semantic_constraint(source).unwrap().unwrap().origin,
                        ConstraintOrigin::Range(ref range) if range.as_str() == name
                    ));
                    assert!(matches!(
                        fork.semantic_constraint(copied).unwrap().unwrap().origin,
                        ConstraintOrigin::Declared
                    ));
                }
            }
        });
    }
    #[test]
    fn homogeneous_declarations_keep_identity_when_one_signature_or_origin_changes() {
        let model = Model::untyped("homogeneous declarations");
        variable!(model, x);
        let rows: Vec<_> = (0..64)
            .map(|i| {
                model.add_constraint(
                    format!("row{i}"),
                    Constraint::new(x.as_dynamic().into_function(), LessThan(f64::from(i))),
                )
            })
            .collect();
        let fork = model.fork();

        model.set_constraint_function(rows[31], x.square().as_dynamic().into_function()).unwrap();
        let cone = model.add_soc_constraint("mixed registry", [x], x);
        model.set_constraint_origin(rows[63].id(), ConstraintOrigin::Range("edited origin".into()));
        assert_eq!(model.semantic_constraint(cone).unwrap().unwrap().id, cone.id());

        for (i, row) in rows.iter().copied().enumerate() {
            let source = model.semantic_constraint(row).unwrap().unwrap();
            let previous = fork
                .semantic_constraint(fork.semantic_constraint_handle(row.id()).unwrap())
                .unwrap()
                .unwrap();
            assert_eq!(source.id, previous.id);
            assert_eq!(source.name, previous.name);
            assert_eq!(
                source.pair.set.downcast_ref::<LessThan>().unwrap().0,
                f64::from(u32::try_from(i).unwrap())
            );
            let function = source.pair.function.downcast_ref::<AnyScalarFunctionData>().unwrap();
            assert_eq!(
                function.class,
                if i == 31 {
                    oximo_expr::ExprClass::Quadratic
                } else {
                    oximo_expr::ExprClass::Linear
                }
            );
            assert_eq!(
                previous.pair.function.downcast_ref::<AnyScalarFunctionData>().unwrap().class,
                oximo_expr::ExprClass::Linear
            );
            assert!(matches!(previous.origin, ConstraintOrigin::Declared));
            assert_eq!(matches!(source.origin, ConstraintOrigin::Range(_)), i == 63);
        }

        let declarations = model.semantic_constraints_ref();
        assert_eq!(
            declarations.ids().take(64).collect::<Vec<_>>(),
            rows.iter().map(|h| h.id()).collect::<Vec<_>>()
        );
        assert_eq!(declarations.ids().next_back(), Some(cone.id()));
        assert_eq!(fork.num_constraints(), 64);
    }
}

#[test]
fn non_finite_parameters_are_rejected_before_any_registration() {
    let model = Model::untyped("non_finite_parameters");
    let keys = Set::from_ints([0usize, 1]);
    let value = |i: usize| if i == 1 { f64::NAN } else { 1.0 };
    let attempts: [&dyn Fn(); 3] = [
        &|| {
            let _ = model.__param("p", f64::NAN);
        },
        &|| drop(model.indexed_param_with("q".into(), &keys, &value, Some(false))),
        &|| drop(model.indexed_param_with("q".into(), &keys, &value, Some(true))),
    ];
    for attempt in attempts {
        let panic = catch_unwind(AssertUnwindSafe(attempt)).unwrap_err();
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or_default();
        assert!(message.contains("must be finite"), "{message}");
        assert_eq!(model.num_parameters(), 0);
    }
    let _ = model.__param("p", 1.0);
    drop(model.indexed_param_with("q".into(), &keys, &|_: usize| 1.0, Some(false)));
    assert_eq!(model.num_parameters(), 3);
}

#[test]
fn rejected_indexed_families_register_no_member() {
    for parallel in [false, true] {
        let model = Model::untyped("rejected_indexed_families");
        let keys = Set::from_ints([0usize, 1]);
        let _ = model.__param("p[1]", 1.0);
        let _ = model.__untyped_var("x[1]").build();
        let attempts: [(&str, &dyn Fn()); 3] = [
            ("already registered", &|| {
                drop(model.indexed_param_with("p".into(), &keys, &|_: usize| 1.0, Some(parallel)));
            }),
            ("already registered", &|| {
                drop(
                    model
                        .__untyped_indexed_var("x", &keys)
                        .parallel_for_benchmark(parallel)
                        .build(),
                );
            }),
            ("invalid variable bounds", &|| {
                drop(
                    model
                        .__untyped_indexed_var("y", &keys)
                        .lb_by(|i: usize| i as f64)
                        .ub_by(|_: usize| 0.0)
                        .parallel_for_benchmark(parallel)
                        .build(),
                );
            }),
        ];
        for (expected, attempt) in attempts {
            let panic = catch_unwind(AssertUnwindSafe(attempt)).unwrap_err();
            let message = panic.downcast_ref::<String>().map(String::as_str).unwrap_or_default();
            assert!(message.contains(expected), "{message}");
            assert_eq!((model.num_parameters(), model.num_variables()), (1, 1));
        }
        let _ = model.__param("p[0]", 1.0);
        let _ = model.__untyped_var("x[0]").build();
        let _ = model.__untyped_var("y[0]").build();
    }
}

#[test]
fn rejected_declarations_keep_the_model_and_in_place_reuse() {
    use super::variables::{PendingParam, PendingVar};
    use crate::Domain;
    use oximo_expr::Bound;

    let model = Model::untyped("rejected_declarations");
    let x = model.__untyped_var("x").build();
    let y = model.__untyped_var("y").build();
    let p = model.__param("p", 5.0);
    let p_id = p.param_id().unwrap();
    let var = |name: &str, lb, ub| PendingVar { name: name.into(), lb, ub: Bound::Constant(ub) };
    let param = |name: &str| PendingParam { name: name.into(), value: 1.0 };
    let zero = Bound::Constant(0.0);

    let attempts: [(&str, &dyn Fn()); 9] = [
        ("already registered", &|| {
            let _ = model.__untyped_var("x").build().id();
        }),
        ("invalid variable bounds", &|| {
            let _ = model.__untyped_var("a").lb(2.0).ub(1.0).build().id();
        }),
        ("invalid variable bounds", &|| {
            let _ = model.__untyped_var("a").lb(p).ub(1.0).build().id();
        }),
        ("must be constant", &|| {
            let _ = model.__untyped_var("a").lb(p).domain(Domain::Binary).ub(9.0).build().id();
        }),
        ("already registered", &|| {
            drop(model.register_vars_batch(
                &[var("a", zero, 1.0), var("x", zero, 1.0)],
                Domain::Real,
                None,
            ));
        }),
        ("invalid variable bounds", &|| {
            drop(model.register_vars_batch(
                &[var("a", zero, 1.0), var("b", Bound::Parameter(p_id), 1.0)],
                Domain::Real,
                None,
            ));
        }),
        ("must be constant", &|| {
            drop(model.register_vars_batch(
                &[var("a", zero, 1.0), var("b", Bound::Parameter(p_id), 9.0)],
                Domain::Binary,
                None,
            ));
        }),
        ("already registered", &|| {
            drop(model.register_params_batch(&[param("q"), param("p")], None));
        }),
        ("already registered", &|| {
            let _ = model.__param("p", 1.0).id();
        }),
    ];
    for (index, (expected, attempt)) in attempts.into_iter().enumerate() {
        let owned = 2.0 * x + y;
        let nodes = model.arena.__node_count();
        let panic = catch_unwind(AssertUnwindSafe(attempt)).unwrap_err();
        let message = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or_default();
        assert!(message.contains(expected), "{expected}: {message}");
        let _ = (owned + 3.0).into_id();
        assert_eq!(model.arena.__node_count(), nodes, "{index} ({expected}): lost in-place reuse");
    }
    assert_eq!((model.num_variables(), model.num_parameters()), (2, 1));

    let bounded = model.register_vars_batch(
        &[var("a", zero, 1.0), var("b", Bound::Parameter(p_id), 9.0)],
        Domain::Real,
        None,
    );
    assert_eq!(bounded.len(), 2);
}

#[test]
fn registration_rejected_by_the_arena_lock_leaves_the_model_unchanged() {
    let model = Model::untyped("locked_arena");
    let guard = model.arena.borrow_mut();
    assert!(catch_unwind(AssertUnwindSafe(|| model.__untyped_var("x").build().id())).is_err());
    let family = || model.__untyped_indexed_var("y", &Set::range(0..2usize)).build();
    assert!(catch_unwind(AssertUnwindSafe(|| drop(family()))).is_err());
    drop(guard);
    assert_eq!(model.num_variables(), 0);
    let _ = model.__untyped_var("x").build();
    drop(family());
}
