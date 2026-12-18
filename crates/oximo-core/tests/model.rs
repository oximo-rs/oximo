use oximo_core::prelude::*;

#[test]
fn fork_lineage_freezes_each_structural_prefix_and_refreshes_cached_counts() {
    use oximo_core::ModelPrefix;

    let source = Model::untyped("structural prefixes");
    variable!(source, x);
    variable!(source, t >= 0.0);
    variable!(source, binary, Binary);

    let mut expected = ModelPrefix { variables: 3, ..ModelPrefix::default() };
    let mut forks = vec![(source.fork(), expected)];
    variable!(source, _later);
    expected.variables += 1;
    forks.push((source.fork(), expected));
    constraint!(source, x <= 1.0);
    expected.algebraic_constraints += 1;
    forks.push((source.fork(), expected));

    soc_constraint!(source, [x] <= t);
    expected.soc_constraints += 1;
    forks.push((source.fork(), expected));

    psd_constraint!(source, SymmetricMatrix::from_upper_triangle(1, [x]));
    expected.psd_constraints += 1;
    forks.push((source.fork(), expected));

    source.add_sos_constraint("sos", SosType::Sos1, [(x, 1.0)]);
    expected.sos_constraints += 1;
    forks.push((source.fork(), expected));

    indicator_constraint!(source, binary == 1 => x <= 1.0);
    expected.indicator_constraints += 1;
    forks.push((source.fork(), expected));

    param!(source, _p = 2.0);
    expected.parameters += 1;
    forks.push((source.fork(), expected));
    assert_eq!(source.inherited_prefix(&source), Some(expected));

    for (fork, saved) in forks {
        assert_eq!(fork.inherited_prefix(&source), Some(saved));
        assert_eq!(fork.fork().inherited_prefix(&source), Some(saved));
        assert_eq!(source.inherited_prefix(&fork), None);
        assert_eq!(fork.inherited_prefix(&source.fork()), None);
    }
}

#[test]
fn deep_fork_lineage_is_queried_and_dropped_without_recursion() {
    std::thread::Builder::new()
        .stack_size(128 * 1024)
        .spawn(|| {
            let root = Model::untyped("deep lineage");
            let mut descendant = root.fork();
            for _ in 0..6_000 {
                descendant = descendant.fork();
            }
            assert!(descendant.inherits_from(&root));
            assert_eq!(descendant.shared_parameter_prefix(&root), Some(0));
            drop(descendant);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn ancestry_is_directional_even_without_parameters() {
    let root = Model::untyped("root");

    let child = root.fork();
    let sibling = root.fork();
    let grandchild = child.fork();
    let unrelated = Model::untyped("unrelated");
    assert!(root.inherits_from(&root));
    assert!(child.inherits_from(&root));
    assert!(grandchild.inherits_from(&child));
    assert!(grandchild.inherits_from(&root));
    assert!(!root.inherits_from(&child));
    assert!(!child.inherits_from(&grandchild));
    assert!(!child.inherits_from(&sibling));
    assert!(!sibling.inherits_from(&child));
    assert!(!child.inherits_from(&unrelated));
}

#[test]
fn classifies_lp() {
    let m = Model::untyped("lp");
    variable!(m, x >= 0.0);
    constraint!(m, c, x <= 10.0);
    objective!(m, Min, x);
    assert!(m.signature().is_linear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn classifies_milp() {
    let m = Model::untyped("milp");
    variable!(m, 0.0 <= x <= 1.0, Int);
    constraint!(m, c, x <= 1.0);
    objective!(m, Min, x);
    assert!(m.signature().is_linear());
    assert!(m.signature().has_discrete_variables());
}

#[test]
fn classifies_qp() {
    let m = Model::untyped("qp");
    variable!(m, x >= 0.0);
    objective!(m, Min, x.powi(2));
    assert!(m.signature().is_quadratic_objective_only());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn classifies_miqp() {
    let m = Model::untyped("miqp");
    variable!(m, x >= 0.0);
    variable!(m, 0.0 <= y <= 1.0, Int);
    // Bilinear term keeps it quadratic, the integer var makes QP -> MIQP.
    objective!(m, Min, x * y);
    assert!(m.signature().is_quadratic_objective_only());
    assert!(m.signature().has_discrete_variables());
}

#[test]
fn quadratic_constraint_classifies_qcp() {
    let m = Model::untyped("qcp");
    variable!(m, x >= 0.0);
    // A quadratic constraint (not the objective) makes the model a QCP,
    // not a QP.
    constraint!(m, c, x.powi(2) <= 4.0);
    objective!(m, Min, x);
    assert!(m.signature().has_quadratic_rows());
    assert!(!m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn quadratic_objective_and_constraint_classifies_qcp() {
    let m = Model::untyped("qcp_both");
    variable!(m, x >= 0.0);
    variable!(m, y >= 0.0);
    constraint!(m, c, x * y <= 4.0);
    objective!(m, Min, x.powi(2));
    assert!(m.signature().has_quadratic_rows());
    assert!(!m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn integer_var_promotes_qcp_to_miqcp() {
    let m = Model::untyped("miqcp");
    variable!(m, x >= 0.0);
    variable!(m, 0.0 <= y <= 1.0, Int);
    constraint!(m, c, x.powi(2) + y <= 4.0);
    objective!(m, Min, x);
    assert!(m.signature().has_quadratic_rows());
    assert!(!m.signature().has_nonlinear());
    assert!(m.signature().has_discrete_variables());
}

#[test]
fn soc_shaped_quadratic_constraint_classifies_socp() {
    let m = Model::untyped("socp_detected");
    variable!(m, x);
    variable!(m, y);
    variable!(m, t >= 0.0);
    constraint!(m, c, x.powi(2) + y.powi(2) <= t.powi(2));
    objective!(m, Min, t);
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
#[expect(clippy::many_single_char_names)]
fn ge_soc_shaped_quadratic_constraints_classify_socp() {
    let m = Model::untyped("socp_detected_ge");
    variable!(m, x);
    variable!(m, y);
    variable!(m, t >= 0.0);
    constraint!(m, c, t.powi(2) >= x.powi(2) + y.powi(2));
    objective!(m, Min, t);
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());

    let m = Model::untyped("rsocp_detected_ge");
    variable!(m, x);
    variable!(m, u >= 0.0);
    variable!(m, v >= 0.0);
    constraint!(m, c, 2.0 * u * v >= x.powi(2));
    objective!(m, Min, u + v);
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn soc_detection_requires_nonnegative_bound_var() {
    let m = Model::untyped("qcp_signed");
    variable!(m, x);
    variable!(m, t);
    constraint!(m, c, x.powi(2) <= t.powi(2));
    objective!(m, Min, t);
    assert!(m.signature().has_quadratic_rows());
    assert!(!m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn detected_socp_with_integer_var_is_misocp() {
    let m = Model::untyped("misocp");
    variable!(m, x);
    variable!(m, t >= 0.0);
    variable!(m, 0.0 <= z <= 1.0, Int);
    constraint!(m, c, x.powi(2) <= t.powi(2));
    constraint!(m, link, x + z >= 1.0);
    objective!(m, Min, t);
    assert!(m.signature().is_second_order_conic());
    assert!(m.signature().has_discrete_variables());
}

#[test]
fn explicit_soc_constraint_classifies_socp() {
    let m = Model::untyped("socp_explicit");
    variable!(m, x);
    variable!(m, y);
    variable!(m, t >= 0.0);
    m.add_soc_constraint("cone", [x, y], t);
    objective!(m, Min, t);
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());
    assert!(m.has_cones());
    assert!(m.soc_constraint_id("cone").is_some());
}

#[test]
fn explicit_soc_with_quadratic_objective_stays_socp() {
    let m = Model::untyped("socp_qobj");
    variable!(m, x);
    variable!(m, t >= 0.0);
    m.add_soc_constraint("cone", [x], t);
    objective!(m, Min, x.powi(2));
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn explicit_soc_with_plain_quadratic_constraint_is_qcp() {
    let m = Model::untyped("qcp_over_socp");
    variable!(m, x);
    variable!(m, y);
    variable!(m, t >= 0.0);
    m.add_soc_constraint("cone", [x], t);
    constraint!(m, c, x * y <= 1.0);
    objective!(m, Min, t);
    assert!(m.signature().has_quadratic_rows());
    assert!(!m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn explicit_soc_with_nonlinear_constraint_is_nlp() {
    let m = Model::untyped("nlp_over_socp");
    variable!(m, x >= 0.1);
    variable!(m, t >= 0.0);
    m.add_soc_constraint("cone", [x], t);
    constraint!(m, c, x.sin() <= 0.5);
    objective!(m, Min, t);
    assert!(m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn dynamic_quadratic_soc_term_requires_successful_narrowing() {
    let m = Model::untyped("bad_soc");
    variable!(m, x);
    variable!(m, t >= 0.0);
    assert!((x * x).as_dynamic().as_affine().is_err());
    assert!(t.as_dynamic().as_affine().is_ok());
}

#[test]
fn bound_change_invalidates_kind_cache() {
    // Kind depends on bounds: `x^2 <= t^2` is SOC only while `t >= 0`, so a
    // bound mutation after `kind()` was cached must recompute.
    let m = Model::untyped("soc_bounds");
    variable!(m, x);
    variable!(m, t);
    constraint!(m, c, x.powi(2) <= t.powi(2));
    objective!(m, Min, t);
    // t is free, so the squared form is not a cone.
    assert!(m.signature().has_quadratic_rows());
    assert!(!m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());

    // Fixing t to a nonnegative value makes the row a cone.
    m.fix(t, 1.0).unwrap();
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());

    // Unfixing back to a free variable demotes it again.
    m.unfix_var(t.var_id().unwrap(), f64::NEG_INFINITY, f64::INFINITY).unwrap();
    assert!(m.signature().has_quadratic_rows());
    assert!(!m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());

    // A nonnegative lower bound restores the cone.
    m.unfix_var(t.var_id().unwrap(), 0.0, f64::INFINITY).unwrap();
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn adding_soc_constraint_invalidates_kind_cache() {
    let m = Model::untyped("soc_cache");
    variable!(m, x >= 0.0);
    variable!(m, t >= 0.0);
    objective!(m, Min, t);
    assert!(m.signature().is_linear());
    assert!(!m.signature().has_discrete_variables());
    m.add_soc_constraint("cone", [x], t);
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn classifies_nlp() {
    let m = Model::untyped("nlp");
    variable!(m, x >= 0.0);
    // Degree-3, so it falls through to the nonlinear path.
    objective!(m, Min, x.powi(3));
    assert!(m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn classifies_minlp_with_division() {
    let m = Model::untyped("minlp_div");
    variable!(m, x >= 1.0);
    variable!(m, 0.0 <= y <= 1.0, Int);
    // x / y is nonlinear (non-constant denominator)
    objective!(m, Min, x / y);
    assert!(m.signature().has_nonlinear());
    assert!(m.signature().has_discrete_variables());
}

#[test]
fn variable_count_matches_register() {
    let m = Model::untyped("vars");
    variable!(m, x);
    variable!(m, y);
    variable!(m, z);
    let _ = (x, y, z);
    assert_eq!(m.num_variables(), 3);
}

#[test]
fn indexed_var_creates_named_scalars() {
    let m = Model::untyped("net");
    let nodes = Set::range(0..3);
    variable!(m, flow[i in nodes] >= 0.0);
    assert_eq!(flow.len(), 3);
    assert!(m.variable_id("flow[0]").is_some());
    assert!(m.variable_id("flow[2]").is_some());
}

#[test]
fn kind_caches_and_invalidates() {
    let m = Model::untyped("cache");
    variable!(m, x >= 0.0);
    objective!(m, Min, x);
    // First call computes, second call must return same value without traversal
    assert!(m.signature().is_linear());
    assert!(!m.signature().has_discrete_variables());
    assert!(m.signature().is_linear());
    assert!(!m.signature().has_discrete_variables());
    // Adding an integer variable invalidates the cache
    variable!(m, y >= 0.0, Int);
    let _ = y;
    assert!(m.signature().is_linear());
    assert!(m.signature().has_discrete_variables());
    // Adding a constraint invalidates again
    constraint!(m, c, x <= 10.0);
    assert!(m.signature().is_linear());
    assert!(m.signature().has_discrete_variables());
}

#[test]
fn fix_sets_equal_bounds() {
    let m = Model::untyped("fix_builder");
    variable!(m, 0.0 <= x <= 10.0);
    m.fix(x, 3.5).unwrap();
    let vars = m.resolved_variables();
    assert_eq!(vars[0].lb, 3.5);
    assert_eq!(vars[0].ub, 3.5);
}

#[test]
fn fix_var_mutates_bounds_post_build() {
    let m = Model::untyped("fix_post");
    variable!(m, 0.0 <= x <= 10.0);
    let _ = x;
    let id = m.variable_id("x").unwrap();
    m.fix_var(id, 7.0).unwrap();
    let vars = m.resolved_variables();
    assert_eq!(vars[0].lb, 7.0);
    assert_eq!(vars[0].ub, 7.0);
}

#[test]
fn fix_rejects_a_fractional_value_on_an_integer_variable() {
    let m = Model::untyped("fix_fractional");
    variable!(m, 0.0 <= y <= 1, Int);
    assert!(m.fix(y, 0.3).is_err());
}

#[test]
fn fix_rejects_a_fractional_value_on_a_binary_variable() {
    let m = Model::untyped("fix_fractional_binary");
    variable!(m, z, Bin);
    assert!(m.fix(z, 0.3).is_err());
}

#[test]
fn fix_accepts_an_int_value_on_an_int_variable() {
    let m = Model::untyped("fix_integral");
    variable!(m, 0.0 <= y <= 20.0, Int);
    m.fix(y, 1.0).unwrap();
    let vars = m.resolved_variables();
    assert_eq!(vars[0].lb, 1.0);
    assert_eq!(vars[0].ub, 1.0);
}

#[test]
fn fix_rejects_a_value_outside_the_declared_bounds() {
    let m = Model::untyped("fix_outside_bounds");
    variable!(m, 0.0 <= x <= 5.0);
    assert!(m.fix(x, 7.0).is_err());
}

#[test]
fn fix_rejects_a_non_finite_value() {
    let m = Model::untyped("fix_non_finite");
    variable!(m, x);
    assert!(m.fix(x, f64::NAN).is_err());
}

#[test]
fn fix_accepts_zero_on_a_semicontinuous_variable() {
    let m = Model::untyped("fix_semi_zero");
    variable!(m, 2.0 <= s <= 8.0, SemiCont(2.0));
    m.fix(s, 0.0).unwrap();
    let vars = m.resolved_variables();
    assert_eq!(vars[0].lb, 0.0);
    assert_eq!(vars[0].ub, 0.0);
}

#[test]
fn fix_rejects_a_value_inside_the_semicontinuity_gap() {
    let m = Model::untyped("fix_semi_gap");
    variable!(m, s, SemiCont(2.0));
    assert!(m.fix(s, 1.0).is_err());
}

#[test]
fn fix_rejects_a_value_inside_the_semiinteger_gap() {
    let m = Model::untyped("fix_semi_gap");
    variable!(m, s, SemiInt(2.0));
    assert!(m.fix(s, 1.0).is_err());
}

#[test]
fn fix_pins_var_expr_and_indexed_entry() {
    let m = Model::untyped("fix_expr");
    variable!(m, 0.0 <= x <= 10.0);
    m.fix(x, 3.0).unwrap();
    let xid = m.variable_id("x").unwrap();
    let vars = m.resolved_variables();
    assert_eq!(vars[xid.index()].lb, 3.0);
    assert_eq!(vars[xid.index()].ub, 3.0);
    drop(vars);

    let keys = Set::strings(["a", "b"]);
    variable!(m, w[k in keys], Bin);
    m.fix(w["a"], 1.0).unwrap();
    let aid = m.variable_id("w[a]").unwrap();
    let vars = m.resolved_variables();
    assert_eq!(vars[aid.index()].lb, 1.0);
    assert_eq!(vars[aid.index()].ub, 1.0);
}

#[test]
#[expect(
    clippy::needless_borrows_for_generic_args,
    reason = "this regression explicitly covers borrowed variable-handle inputs"
)]
fn indexed_variable_mutations_accept_borrowed_handles() {
    let m = Model::untyped("borrowed_mutations");
    let keys = Set::strings(["a", "b"]);
    variable!(m, 0.0 <= w[k in keys] <= 10.0);

    m.fix(&w["a"], 1.0).unwrap();
    m.set_bounds(&w["a"], 0.0, 5.0).unwrap();
    m.set_initial(&w["a"], 2.0).unwrap();
    m.fix(&w["a"], 3.0).unwrap();

    let id = w["a"].var_id().unwrap();
    let vars = m.resolved_variables();
    assert_eq!(
        (vars[id.index()].lb, vars[id.index()].ub, vars[id.index()].initial),
        (3.0, 3.0, Some(2.0))
    );
    drop(vars);
    constraint!(m, still_usable, w["a"] + w["b"] <= 10.0);
}

#[test]
fn var_id_is_none_for_compound_expr() {
    let m = Model::untyped("var_id");
    variable!(m, x);
    variable!(m, y);
    assert!(x.var_id().is_some());
    assert!((x + 1.0).var_id().is_none());
    assert!((x + y).var_id().is_none());
    assert!((2.0 * x).var_id().is_none());
}

#[test]
fn unfix_var_restores_bounds() {
    let m = Model::untyped("unfix");
    variable!(m, 0.0 <= x <= 10.0);
    let _ = x;
    let id = m.variable_id("x").unwrap();
    m.fix_var(id, 7.0).unwrap();
    m.unfix_var(id, 0.0, 10.0).unwrap();
    let vars = m.resolved_variables();
    assert_eq!(vars[0].lb, 0.0);
    assert_eq!(vars[0].ub, 10.0);
}

#[test]
fn binary_unfix_rejects_invalid_bounds_before_mutation() {
    let model = Model::untyped("binary unfix");
    variable!(model, selected, Bin);
    let id = selected.var_id().unwrap();
    model.fix(selected, 1.0).unwrap();
    for (lower, upper) in [
        (-1.0, 1.0),
        (0.0, 2.0),
        (1.0, 0.0),
        (0.5, 0.5),
        (0.5, 1.0),
        (0.0, 0.5),
        (f64::NAN, 1.0),
        (0.0, f64::NAN),
        (f64::NEG_INFINITY, 1.0),
        (0.0, f64::INFINITY),
    ] {
        assert!(model.unfix_var(id, lower, upper).is_err());
        let variables = model.resolved_variables();
        assert_eq!(variables[id.index()].lb.to_bits(), 1.0_f64.to_bits());
        assert_eq!(variables[id.index()].ub.to_bits(), 1.0_f64.to_bits());
    }

    for (lower, upper) in [(0.0_f64, 0.0_f64), (1.0, 1.0), (0.0, 1.0)] {
        model.unfix_var(id, lower, upper).unwrap();
        let variables = model.resolved_variables();
        assert_eq!(variables[id.index()].lb.to_bits(), lower.to_bits());
        assert_eq!(variables[id.index()].ub.to_bits(), upper.to_bits());
    }

    model.unfix_var(id, 0.0, 1.0).unwrap();
    model.fix(selected, 0.0).unwrap();
    model.unfix_var(id, 0.0, 1.0).unwrap();
    model.fix(selected, 1.0).unwrap();
}

#[test]
fn initial_value_stored_on_variable() {
    let m = Model::untyped("init");
    variable!(m, x >= 0.0);
    m.set_initial(x, 3.5).unwrap();
    variable!(m, y >= 0.0);
    let _ = y;
    let vars = m.resolved_variables();
    assert_eq!(vars[0].initial, Some(3.5));
    assert_eq!(vars[1].initial, None);
}

#[test]
fn rhs_expr_folded_into_lhs() {
    use oximo_expr::extract_linear;
    let m = Model::untyped("rhs");
    variable!(m, x);
    variable!(m, y);
    // x <= y + 3   ↦  canonical: (x - y - 3) <= 0
    constraint!(m, c, x <= y + 3.0);
    let cs = m.constraints();
    let algebraic = cs.algebraic();
    assert_eq!(algebraic.len(), 1);
    assert_eq!(algebraic[0].as_single(), Some((Sense::Le, 0.0)));

    // Decode the LHS and confirm the original `y + 3` made it into the linear
    // form so `coeff*x - coeff*y - 3 <= 0` is what the solver will see.
    let arena = m.arena();
    let terms = extract_linear(&arena, algebraic[0].lhs).expect("linear");
    assert_eq!(terms.constant, -3.0);
    let mut sorted = terms.coeffs.into_owned();
    sorted.sort_by_key(|(v, _)| v.0);
    assert_eq!(sorted[0].1, 1.0);
    assert_eq!(sorted[1].1, -1.0);
}

#[test]
fn unified_constraints_preserve_typed_views_ids_and_order() {
    let m = Model::untyped("mixed_constraints");
    variable!(m, x);
    variable!(m, t >= 0.0);
    constraint!(m, shared, x <= 1.0);
    let soc_id = m.add_soc_constraint("shared", [x], t);
    let sos_id = m.add_sos_constraint("sos", SosType::Sos1, [(x, 1.0)]).sos_id();

    assert_eq!(m.num_constraints(), 3);
    assert_eq!(m.constraints().algebraic().len(), 1);
    assert_eq!(m.num_soc_constraints(), 1);
    assert_eq!(m.num_sos_constraints(), 1);
    assert_eq!(m.constraint_id("shared"), Some(ConstraintId(0)));
    assert_eq!(m.soc_constraint_handle("shared"), Some(soc_id));
    assert_eq!(m.sos_constraint_id("sos"), Some(sos_id));

    let constraints = m.constraints();
    assert_eq!(constraints.len(), 3);
    assert!(!constraints.is_empty());
    assert_eq!(constraints.algebraic()[0].name, "shared");
    assert_eq!(constraints.second_order_cones()[0].name, "shared");
    assert_eq!(constraints.special_ordered_sets()[0].name, "sos");

    let mut iter = constraints.iter();
    match iter.next().expect("algebraic constraint") {
        ConstraintRef::PositiveSemidefinite { .. } => panic!("unexpected PSD constraint"),
        ConstraintRef::Algebraic { id, constraint } => {
            assert_eq!(id, ConstraintId(0));
            assert_eq!(constraint.name, "shared");
        }
        ConstraintRef::SecondOrderCone { .. } => panic!("algebraic constraints come first"),
        ConstraintRef::SpecialOrderedSet { .. } => panic!("SOS constraints come last"),
        ConstraintRef::Indicator { .. } => panic!("indicator constraints come last"),
    }
    match iter.next().expect("SOC constraint") {
        ConstraintRef::SecondOrderCone { id, constraint } => {
            assert_eq!(id, soc_id.soc_id());
            assert_eq!(constraint.name, "shared");
        }
        ConstraintRef::PositiveSemidefinite { .. } => panic!("unexpected PSD constraint"),
        ConstraintRef::Algebraic { .. } => panic!("explicit cones come second"),
        ConstraintRef::SpecialOrderedSet { .. } | ConstraintRef::Indicator { .. } => {
            panic!("expected SOC constraint")
        }
    }
    match iter.next().expect("SOS constraint") {
        ConstraintRef::SpecialOrderedSet { id, constraint } => {
            assert_eq!(id, sos_id);
            assert_eq!(constraint.name, "sos");
        }
        ConstraintRef::PositiveSemidefinite { .. } => panic!("unexpected PSD constraint"),
        ConstraintRef::Algebraic { .. } => panic!("algebraic constraints come first"),
        ConstraintRef::SecondOrderCone { .. } => panic!("SOS constraints come last"),
        ConstraintRef::Indicator { .. } => panic!("expected SOS constraint"),
    }
    assert!(iter.next().is_none());
}
