//! End-to-end checks that the macros expand to the same model the
//! builder API would produce.

use oximo_core::prelude::*;

#[test]
fn sum_preserves_indexed_mutating_receivers_and_assignment_places() {
    let model = Model::untyped("ordinary Rust inside macros");
    variable!(model, x);
    let mut weights = [vec![1.0, 2.0, 3.0]];
    let expression = sum!(model,weights[0].pop().unwrap()*x for _i in 0..3);
    assert_eq!(weights[0].as_slice(), []);
    assert_eq!(
        oximo_expr::extract_linear(&model.arena(), expression.id()).unwrap().coeffs.as_ref(),
        [(x.var_id().unwrap(), 6.0)]
    );

    let mut cells = vec![vec![0.0; 2]];
    let expression = sum!(model,{
        cells[0][i]=f64::from(u32::try_from(i).unwrap());
        cells[0][i]+=1.0;
        cells[0][i]*x
    } for i in 0..2);
    assert_eq!(cells, [vec![1.0, 2.0]]);
    assert_eq!(
        oximo_expr::extract_linear(&model.arena(), expression.id()).unwrap().coeffs.as_ref(),
        [(x.var_id().unwrap(), 3.0)]
    );

    objective!(model, Min, {
        cells[0][0] = 4.0;
        cells[0][0] * x
    });
    constraint!(model, receiver, f64::from(u32::try_from(weights[0].len()).unwrap()) * x <= 1.0);
    assert_eq!(cells[0][0], 4.0);
}

#[test]
fn chained_indexing_never_clones_an_intermediate_row() {
    #[derive(Debug)]
    struct Row(Vec<f64>);
    impl Clone for Row {
        fn clone(&self) -> Self {
            panic!("row must not be cloned")
        }
    }
    impl std::ops::Index<usize> for Row {
        type Output = f64;
        fn index(&self, i: usize) -> &f64 {
            &self.0[i]
        }
    }

    let model = Model::untyped("nested lookups");
    variable!(model, x);
    let data = [Row(vec![1.0, 2.0]), Row(vec![3.0, 4.0])];
    let expression = sum!(model,data[i][j]*x for i in 0..2,j in 0..2);
    assert_eq!(
        oximo_expr::extract_linear(&model.arena(), expression.id()).unwrap().coeffs.as_ref(),
        [(x.var_id().unwrap(), 10.0)]
    );

    objective!(model, Min, data[0][1] * x);
    constraint!(model, lookups, data[1][0] * x <= 5.0);
}

#[test]
fn copy_coefficients_do_not_invoke_user_defined_clone() {
    #[derive(Copy)]
    struct Coefficient(f64);
    #[expect(
        clippy::expl_impl_clone_on_copy,
        clippy::non_canonical_clone_impl,
        reason = "panicking Clone detects accidental cloning of Copy operands"
    )]
    impl Clone for Coefficient {
        fn clone(&self) -> Self {
            panic!("ordinary Copy operands must not call Clone")
        }
    }
    impl<'a> std::ops::Mul<VariableHandle<'a>> for Coefficient {
        type Output = Expr<'a, Affine>;
        fn mul(self, rhs: VariableHandle<'a>) -> Self::Output {
            self.0 * rhs
        }
    }
    let model = Model::untyped("copy semantics");
    variable!(model, x);
    let weights = [Coefficient(1.0), Coefficient(2.0)];
    let expression = sum!(model,weights[i]*x for i in 0..2);
    assert_eq!(
        oximo_expr::extract_linear(&model.arena(), expression.id()).unwrap().coeffs.as_ref(),
        [(x.var_id().unwrap(), 3.0)]
    );
}

#[test]
fn scalar_variables_bounds_and_objective() {
    let m = Model::untyped("scalar");
    variable!(m, x >= 0.0);
    variable!(m, 0.0 <= y <= 10.0);
    variable!(m, z, Bin);

    constraint!(m, cap, x + y + z <= 10.0);
    objective!(m, Max, x + 2.0 * y);

    assert_eq!(m.num_variables(), 3);
    assert_eq!(m.num_constraints(), 1);
    assert!(m.signature().is_linear());
    assert!(m.signature().has_discrete_variables());
}

#[test]
fn variable_bounds_apply() {
    let m = Model::untyped("bounds");
    variable!(m, 1.5 <= x <= 4.0);
    objective!(m, Min, x);
    let vars = m.resolved_variables();
    let v = &vars[0];
    assert!((v.lb - 1.5).abs() < f64::EPSILON);
    assert!((v.ub - 4.0).abs() < f64::EPSILON);
}

#[test]
fn indexed_variable_sum_and_family() {
    let m = Model::untyped("indexed");
    let assets = Set::range(0..3);
    variable!(m, 0.0 <= w[i in assets] <= 1.0);

    constraint!(m, budget, sum!(w[i] for i in assets) == 1);
    constraint!(m, ub[i in 0..3], w[i] <= 1.0);
    objective!(m, Min, sum!(w[i] for i in assets));

    assert_eq!(m.num_variables(), 3);
    assert_eq!(m.num_constraints(), 1 + 3);
    assert!(m.signature().is_linear());
    assert!(!m.signature().has_discrete_variables());
    assert!(m.constraint_id("budget").is_some());
    assert!(m.constraint_id("ub[0]").is_some());
    assert!(m.constraint_id("ub[2]").is_some());
}

#[test]
fn anonymous_constraints_are_auto_named() {
    let m = Model::untyped("anon");
    variable!(m, x >= 0.0);
    variable!(m, y >= 0.0);
    constraint!(m, x + y >= 1.0);
    constraint!(m, x - y <= 2.0);
    assert_eq!(m.num_constraints(), 2);
    assert!(m.constraint_id("_c0").is_some());
    assert!(m.constraint_id("_c1").is_some());
}

#[test]
fn nested_sum_is_quadratic() {
    let m = Model::untyped("qp");
    let n = Set::range(0..2);
    let sigma = [[1.0, 0.2], [0.2, 1.0]];
    variable!(m, w[i in n] >= 0.0);
    constraint!(m, budget, sum!(w[i] for i in n) == 1);
    objective!(m, Min, sum!(sigma[i][j] * w[i] * w[j] for i in n, j in n));
    assert!(m.signature().is_quadratic_objective_only());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn filtered_sum_skips_nonmatching_keys() {
    let m = Model::untyped("filter");
    let items = Set::range(0..5);
    variable!(m, x[i in items] >= 0.0);
    objective!(m, Max, sum!(x[i] for i in items if i % 2 == 0));
    constraint!(m, evens, sum!(x[i] for i in items if i % 2 == 0) <= 3.0);

    let arena = m.arena();
    let obj = m.try_objective().unwrap();
    let terms = oximo_expr::extract_linear(&arena, obj.expr).expect("linear");
    assert_eq!(terms.coeffs.len(), 3);
}

#[test]
fn anchored_sum_uses_zero_for_empty_domain_and_filter() {
    let m = Model::untyped("empty_sum");
    let items = Set::range(0..0);
    variable!(m, x[i in 0..3] >= 0.0);

    let empty_domain = sum!(m, x[i] for i in items);
    let empty_filter = sum!(m, x[i] for i in 0..3 if i > 10);
    let nonempty = sum!(m, x[i] for i in 0..3);
    let arena = m.arena();

    assert!(
        matches!(arena.get(empty_domain.id()), oximo_core::ExprNode::Const(value) if *value == 0.0)
    );
    assert!(
        matches!(arena.get(empty_filter.id()), oximo_core::ExprNode::Const(value) if *value == 0.0)
    );
    let terms = oximo_expr::extract_linear(&arena, nonempty.id()).expect("linear");
    assert_eq!(terms.coeffs.len(), 3);
}

#[test]
fn anchored_empty_sum_can_be_used_in_constraints_and_objectives() {
    let m = Model::untyped("empty_sum_model");
    let items = Set::range(0..0);
    variable!(m, x >= 0.0);
    constraint!(m, c, sum!(m, x for _i in items) <= 3.0);
    objective!(m, Min, sum!(m, x for _i in items));

    assert_eq!(m.num_constraints(), 1);
    assert!(m.signature().is_linear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn large_sum_builds_correctly() {
    const N: usize = 2000;
    let m = Model::untyped("bigsum");
    let c: Vec<f64> = (0..N).map(|i| [1.0, 2.0, 3.0, 4.0, 5.0][i % 5]).collect();
    variable!(m, x[i in 0..N] >= 0.0);
    objective!(m, Min, sum!(c[i] * x[i] for i in 0..N));

    let arena = m.arena();
    let obj = m.try_objective().unwrap();
    let terms = oximo_expr::extract_linear(&arena, obj.expr).expect("linear");
    assert_eq!(terms.coeffs.len(), N);
    let total: f64 = terms.coeffs.iter().map(|(_, v)| v).sum();
    let expected: f64 = c.iter().sum();
    assert!((total - expected).abs() < 1e-6);
}

#[test]
fn large_filtered_sum_builds_correctly() {
    const N: usize = 1000;
    let m = Model::untyped("bigfilter");
    variable!(m, x[i in 0..N] >= 0.0);
    objective!(m, Max, sum!(x[i] for i in 0..N if i % 2 == 0));

    let arena = m.arena();
    let obj = m.try_objective().unwrap();
    let terms = oximo_expr::extract_linear(&arena, obj.expr).expect("linear");
    assert_eq!(terms.coeffs.len(), N / 2);
}

// --- Two-sided range constraints: `lo <= e <= hi` lowers to `_lo` + `_hi` rows.

#[test]
fn range_constraint_with_const_bounds_collapses_to_one_row() {
    let m = Model::untyped("range");
    variable!(m, x >= 0.0);
    variable!(m, y >= 0.0);
    constraint!(m, band, 1.0 <= x + y <= 3.0);

    assert_eq!(m.num_constraints(), 1);
    let cons = m.constraints();
    let band = &cons.algebraic()[m.constraint_id("band").expect("range row").index()];
    assert!(band.is_range());
    assert!((band.lower - 1.0).abs() < f64::EPSILON);
    assert!((band.upper - 3.0).abs() < f64::EPSILON);
}

#[test]
fn range_constraint_ge_form_is_equivalent() {
    let m = Model::untyped("rangege");
    variable!(m, x >= 0.0);
    constraint!(m, b, 3.0 >= x >= 1.0);

    assert_eq!(m.num_constraints(), 1);
    let cons = m.constraints();
    let b = &cons.algebraic()[m.constraint_id("b").unwrap().index()];
    assert!(b.is_range());
    assert!((b.lower - 1.0).abs() < f64::EPSILON);
    assert!((b.upper - 3.0).abs() < f64::EPSILON);
}

#[test]
fn range_constraint_with_expr_bounds_falls_back_to_two_rows() {
    let m = Model::untyped("rangeexpr");
    variable!(m, x >= 0.0);
    variable!(m, lo >= 0.0);
    variable!(m, hi >= 0.0);
    constraint!(m, band, lo <= x <= hi);

    assert_eq!(m.num_constraints(), 2);
    let cons = m.constraints();
    let lo_row = &cons.algebraic()[m.constraint_id("band_lo").expect("lo row").index()];
    let hi_row = &cons.algebraic()[m.constraint_id("band_hi").expect("hi row").index()];
    assert_eq!(lo_row.as_single().map(|(s, _)| s), Some(Sense::Ge));
    assert_eq!(hi_row.as_single().map(|(s, _)| s), Some(Sense::Le));
}

#[test]
fn anonymous_range_makes_one_auto_row() {
    let m = Model::untyped("anonr");
    variable!(m, x >= 0.0);
    constraint!(m, 0.0 <= x <= 5.0);
    assert_eq!(m.num_constraints(), 1);
    let constraints = m.constraints();
    let c = &constraints.algebraic()[m.constraint_id("_c0").expect("auto row").index()];
    assert!(c.is_range());
}

#[test]
fn family_range_const_bounds_makes_one_row_per_element() {
    let m = Model::untyped("famr");
    let lo = [1.0, 2.0, 3.0];
    let hi = [4.0, 5.0, 6.0];
    variable!(m, x[i in 0..3] >= 0.0);
    constraint!(m, cap[i in 0..3], lo[i] <= x[i] <= hi[i]);

    assert_eq!(m.num_constraints(), 3);
    let cons = m.constraints();
    let c = &cons.algebraic()[m.constraint_id("cap[1]").expect("range row").index()];
    assert!(c.is_range());
    assert!((c.lower - 2.0).abs() < f64::EPSILON);
    assert!((c.upper - 5.0).abs() < f64::EPSILON);
}

#[test]
fn inverted_range_stays_a_range_not_an_equality() {
    let m = Model::untyped("inv");
    variable!(m, x);
    constraint!(m, c, 5.0 <= x <= 1.0);
    assert_eq!(m.num_constraints(), 1);
    let constraints = m.constraints();
    let c = &constraints.algebraic()[m.constraint_id("c").unwrap().index()];
    assert!(c.is_range());
    assert_eq!(c.as_single(), None);
}

#[test]
fn nonlinear_range_falls_back_to_two_rows() {
    let m = Model::untyped("nlr");
    variable!(m, x);
    constraint!(m, c, 1.0 <= x * x <= 4.0);
    assert_eq!(m.num_constraints(), 2);
    let cons = m.constraints();
    let lo = &cons.algebraic()[m.constraint_id("c_lo").expect("lo row").index()];
    let hi = &cons.algebraic()[m.constraint_id("c_hi").expect("hi row").index()];
    assert!(!lo.is_range());
    assert_eq!(lo.as_single().map(|(s, _)| s), Some(Sense::Ge));
    assert_eq!(hi.as_single().map(|(s, _)| s), Some(Sense::Le));
}

#[test]
fn computed_name_range_collapses_to_one_row() {
    let m = Model::untyped("crange");
    variable!(m, x >= 0.0);
    let tag = "band";
    constraint!(m, name = tag.to_string(), 1.0 <= x <= 2.0);
    assert_eq!(m.num_constraints(), 1);
    let constraints = m.constraints();
    let c = &constraints.algebraic()[m.constraint_id("band").expect("range row").index()];
    assert!(c.is_range());
}

#[test]
fn semicontinuous_domain_sets_threshold() {
    let m = Model::untyped("semi");
    variable!(m, x <= 10.0, SemiCont(2.0));
    objective!(m, Min, x);
    let vars = m.resolved_variables();
    assert_eq!(vars[0].domain, Domain::SemiContinuous { threshold: 2.0 });
    assert!((vars[0].ub - 10.0).abs() < f64::EPSILON);
}

#[test]
fn semi_integer_domain_sets_threshold() {
    let m = Model::untyped("semii");
    variable!(m, y <= 5.0, SemiInteger(1.0));
    objective!(m, Min, y);
    let vars = m.resolved_variables();
    assert_eq!(vars[0].domain, Domain::SemiInteger { threshold: 1.0 });
    assert!(vars[0].domain.is_integer());
}

#[test]
fn keyword_bounds_match_relational() {
    let m = Model::untyped("kw_bounds");
    variable!(m, x, lb = 1.5, ub = 4.0);
    objective!(m, Min, x);
    let v = &m.resolved_variables()[0];
    assert!((v.lb - 1.5).abs() < f64::EPSILON);
    assert!((v.ub - 4.0).abs() < f64::EPSILON);
}

#[test]
fn keyword_domain_and_mixing() {
    let m = Model::untyped("kw_domain");
    variable!(m, va, lb = 0.0, domain = Int);
    variable!(m, vb, lb = 0.0, ub = 10.0, Int);
    variable!(m, vc, domain = SemiCont(2.0), ub = 10.0);
    objective!(m, Min, va + vb + vc);
    let vars = m.resolved_variables();
    assert_eq!(vars[0].domain, Domain::Integer);
    assert_eq!(vars[1].domain, Domain::Integer);
    assert!((vars[1].ub - 10.0).abs() < f64::EPSILON);
    assert_eq!(vars[2].domain, Domain::SemiContinuous { threshold: 2.0 });
    assert!((vars[2].ub - 10.0).abs() < f64::EPSILON);
}

#[test]
fn keyword_initial_and_fix() {
    let m = Model::untyped("kw_init_fix");
    variable!(m, p, lb = 0.0, initial = 3.0);
    variable!(m, q, fix = 5.0);
    variable!(m, r, init = 2.0);
    objective!(m, Min, p + q + r);
    let vars = m.resolved_variables();
    assert_eq!(vars[0].initial, Some(3.0));
    assert!((vars[1].lb - 5.0).abs() < f64::EPSILON);
    assert!((vars[1].ub - 5.0).abs() < f64::EPSILON);
    assert_eq!(vars[2].initial, Some(2.0));
}

#[test]
fn keyword_indexed_bound_infers_key() {
    let m = Model::untyped("kw_indexed");
    let items = Set::range(0..3);
    let cap = [2.0, 4.0, 6.0];
    variable!(m, w[i in items], lb = 0.0, ub = cap[i]);
    assert_eq!(w.len(), 3);
    let vars = m.resolved_variables();
    assert!((vars[2].ub - 6.0).abs() < f64::EPSILON);
}

#[test]
fn domain_aliases_map_correctly() {
    let m = Model::untyped("aliases");
    variable!(m, va, Bin);
    variable!(m, vb, Binary);
    variable!(m, vc, Int);
    variable!(m, vd, Integer);
    variable!(m, ve, Real);
    variable!(m, vf, Cont);
    variable!(m, vg, Continuous);
    objective!(m, Min, va + vb + vc + vd + ve + vf + vg);

    let v = m.resolved_variables();
    assert_eq!(v[0].domain, Domain::Binary);
    assert_eq!(v[1].domain, Domain::Binary);
    assert_eq!(v[2].domain, Domain::Integer);
    assert_eq!(v[3].domain, Domain::Integer);
    assert_eq!(v[4].domain, Domain::Real);
    assert_eq!(v[5].domain, Domain::Real);
    assert_eq!(v[6].domain, Domain::Real);
}

#[test]
fn objective_sense_aliases_map_correctly() {
    use ObjectiveSense::{Maximize, Minimize};

    let m = Model::untyped("o_min_long");
    variable!(m, x >= 0.0);
    objective!(m, Minimize, x);
    assert_eq!(m.objective().as_ref().unwrap().sense, Minimize);

    let m = Model::untyped("o_min_lower");
    variable!(m, x >= 0.0);
    objective!(m, min, x);
    assert_eq!(m.objective().as_ref().unwrap().sense, Minimize);

    let m = Model::untyped("o_max_long");
    variable!(m, x >= 0.0);
    objective!(m, Maximize, x);
    assert_eq!(m.objective().as_ref().unwrap().sense, Maximize);

    let m = Model::untyped("o_max_lower");
    variable!(m, x >= 0.0);
    objective!(m, max, x);
    assert_eq!(m.objective().as_ref().unwrap().sense, Maximize);
}

#[test]
fn feasibility_declares_a_problem_without_objective() {
    fn check(m: &Model, spelling: &str) {
        assert!(m.is_feasibility(), "{spelling}: expected feasibility");
        assert!(m.objective().is_none(), "{spelling}: no objective expr");
        assert!(m.ensure_objective_declared().is_ok(), "{spelling}");
        assert!(m.signature().is_linear(), "{spelling}");
        assert!(!m.signature().has_discrete_variables(), "{spelling}");
    }

    // All three spellings lower to `__feasibility()`.
    let m = Model::untyped("feas");
    variable!(m, 0.0 <= x <= 1.0);
    constraint!(m, c, x >= 0.5);
    objective!(m, Feasibility);
    check(&m, "Feasibility");

    let m = Model::untyped("feas");
    variable!(m, 0.0 <= x <= 1.0);
    constraint!(m, c, x >= 0.5);
    objective!(m, feasibility);
    check(&m, "feasibility");

    let m = Model::untyped("feas");
    variable!(m, 0.0 <= x <= 1.0);
    constraint!(m, c, x >= 0.5);
    objective!(m, feas);
    check(&m, "feas");
}

#[test]
fn unset_objective_is_not_declared() {
    let m = Model::untyped("unset");
    variable!(m, x >= 0.0);
    constraint!(m, c, x <= 1.0);
    assert!(!m.is_feasibility());
    assert!(m.ensure_objective_declared().is_err());
}

#[test]
fn optimize_after_feasibility_clears_feasibility() {
    let m = Model::untyped("switch");
    variable!(m, x >= 0.0);
    objective!(m, Feasibility);
    assert!(m.is_feasibility());
    objective!(m, Min, x);
    assert!(!m.is_feasibility());
    assert!(m.objective().is_some());
    assert!(m.ensure_objective_declared().is_ok());
}

#[test]
fn param_handle_keeps_model_linear() {
    let m = Model::untyped("param");
    param!(m, rate = 0.05);
    variable!(m, x >= 0.0);
    constraint!(m, c, rate * x <= 1.0);
    objective!(m, Max, rate * x);
    assert!(m.signature().is_linear());
    assert!(!m.signature().has_discrete_variables());
    assert!((m.param_value_of(rate).unwrap().unwrap() - 0.05).abs() < f64::EPSILON);
}

#[test]
fn infers_string_key_without_annotation() {
    let m = Model::untyped("strkey");
    let plants = Set::strings(["a", "b", "c"]);
    variable!(m, x[p in plants] >= 0.0);
    constraint!(m, total, sum!(x[p] for p in plants) <= 1.0);
    objective!(m, Max, sum!(x[p] for p in plants));
    assert_eq!(m.num_variables(), 3);
    assert!(m.signature().is_linear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn infers_tuple_key_without_annotation() {
    let m = Model::untyped("tuplekey");
    let plants = Set::strings(["p1", "p2"]);
    let times = Set::range(0..3); // Set<usize>
    let pt = &plants * &times; // Set<(SmolStr, usize)>
    variable!(m, b[(p, t) in pt] >= 0.0);
    constraint!(m, lim[(p, t) in pt], b[(p, t)] <= 10.0);
    assert_eq!(m.num_variables(), 6);
    assert_eq!(m.num_constraints(), 6);
}

#[test]
fn range_literal_defaults_usize_for_array_index() {
    let m = Model::untyped("arr");
    let cost = [1.0, 2.0, 3.0];
    variable!(m, x[i in 0..3] >= 0.0);
    // `i` defaults to usize, so it can index `cost` directly.
    objective!(m, Min, sum!(cost[i] * x[i] for i in 0..3));
    assert_eq!(m.num_variables(), 3);
}

#[test]
fn named_integer_set_infers_usize() {
    let m = Model::untyped("intset");
    let days = Set::range(0..4); // Set<usize>
    let demand = [5.0, 3.0, 8.0, 2.0];
    variable!(m, y[d in days] >= 0.0);
    constraint!(m, meet[d in days], y[d] >= demand[d]);
    assert_eq!(m.num_constraints(), 4);
}

#[test]
fn index_dependent_bound_infers_key() {
    let m = Model::untyped("bound");
    let items = Set::range(0..3);
    let cap = [2.0, 4.0, 6.0];
    variable!(m, 0.0 <= w[i in items] <= cap[i]);
    assert_eq!(w.len(), 3);
    let vars = m.resolved_variables();
    assert!((vars[2].ub - 6.0).abs() < f64::EPSILON);
}

// --- Multi-index access sugar: `q[i, j, k]` == `q[(&i, &j, &k)]`.

#[test]
fn multi_index_sugar_builds_the_family() {
    let m = Model::untyped("sugar");
    let hp = Set::strings(["H1", "H2"]);
    let cp = Set::strings(["C1", "C2"]);
    let st = Set::range(0..2);
    let hcs = &(&hp * &cp) * &st;
    variable!(m, q[(i, j, k) in hcs] >= 0.0);
    constraint!(m, lim[(i, j, k) in hcs], q[i, j, k] <= 10.0);
    objective!(m, Max, sum!(q[i, j, k] for (i, j, k) in hcs));
    assert_eq!(m.num_variables(), 8);
    assert_eq!(m.num_constraints(), 8);
    assert!(m.constraint_id("lim[H1,C2,1]").is_some());
}

#[test]
fn multi_index_sugar_allows_key_reuse() {
    let m = Model::untyped("reuse");
    let p = Set::strings(["a", "b"]);
    let n = Set::range(0..2);
    let pn = &p * &n;
    variable!(m, s[(pp, nn) in pn] >= 0.0);
    constraint!(m, c[(pp, nn) in pn], s[pp, nn] + s[pp, nn] <= 5.0);
    assert_eq!(m.num_constraints(), 4);
}

#[test]
fn multi_bind_declaration_not_mangled() {
    let m = Model::untyped("multibind");
    variable!(m, b[i in 0..2, n in 0..3] >= 0.0);
    constraint!(m, lim[i in 0..2, n in 0..3], b[i, n] <= 1.0);
    assert_eq!(m.num_variables(), 6);
    assert_eq!(m.num_constraints(), 6);
}

#[test]
fn computed_constraint_name_in_loop() {
    let m = Model::untyped("named_loop");
    let labels = ["a", "b", "c"];
    variable!(m, x[i in 0..3] >= 0.0);
    for (i, nm) in labels.iter().enumerate() {
        constraint!(m, name = format!("cap_{nm}"), x[i] <= 1.0);
    }
    constraint!(m, name = "fixed", x[0] >= 0.0);

    assert_eq!(m.num_constraints(), 4);
    assert!(m.constraint_id("cap_a").is_some());
    assert!(m.constraint_id("cap_c").is_some());
    assert!(m.constraint_id("fixed").is_some());
    assert!(m.constraint_id("_c0").is_none());
}

// --- Filtered families

#[test]
fn filtered_constraint_family_keeps_matching_keys() {
    let m = Model::untyped("ffam");
    variable!(m, x[i in 0..5] >= 0.0);
    constraint!(m, evens[i in 0..5 if i % 2 == 0], x[i] <= 1.0);
    assert_eq!(m.num_constraints(), 3);
    assert!(m.constraint_id("evens[0]").is_some());
    assert!(m.constraint_id("evens[2]").is_some());
    assert!(m.constraint_id("evens[4]").is_some());
    assert!(m.constraint_id("evens[1]").is_none());
    assert!(m.constraint_id("evens[3]").is_none());
}

#[test]
fn filtered_variable_family_only_builds_matching_keys() {
    let m = Model::untyped("fvar");
    variable!(m, x[i in 0..5 if i % 2 == 0] >= 0.0);
    assert_eq!(m.num_variables(), 3);
    assert_eq!(x.len(), 3);
    objective!(m, Min, x[0] + x[2] + x[4]);
    assert!(m.signature().is_linear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn filtered_tuple_family_uses_cross_index_condition() {
    let m = Model::untyped("ftuple");
    let rows = Set::range(0..3);
    let cols = Set::range(0..3);
    let rc = &rows * &cols;
    variable!(m, y[(i, j) in rc] >= 0.0);
    constraint!(m, diag[(i, j) in rc if i == j], y[i, j] <= 1.0);
    assert_eq!(m.num_constraints(), 3);
    assert!(m.constraint_id("diag[0,0]").is_some());
    assert!(m.constraint_id("diag[1,1]").is_some());
    assert!(m.constraint_id("diag[2,2]").is_some());
    assert!(m.constraint_id("diag[0,1]").is_none());
}

#[test]
fn filtered_family_reads_external_data() {
    let m = Model::untyped("fdata");
    let unit_of = [0_usize, 0, 1, 1, 2];
    variable!(m, w[i in 0..5] >= 0.0);
    constraint!(m, only_unit1[i in 0..5 if unit_of[i] == 1], w[i] <= 1.0);
    assert_eq!(m.num_constraints(), 2);
    assert!(m.constraint_id("only_unit1[2]").is_some());
    assert!(m.constraint_id("only_unit1[3]").is_some());
    assert!(m.constraint_id("only_unit1[0]").is_none());
}

#[test]
fn filtered_string_family_drops_keys() {
    let m = Model::untyped("fstr");
    let plants = Set::strings(["a", "skip", "c"]);
    variable!(m, x[p in plants] >= 0.0);
    constraint!(m, keep[p in plants if p != "skip"], x[p] <= 1.0);
    assert_eq!(m.num_constraints(), 2);
    assert!(m.constraint_id("keep[a]").is_some());
    assert!(m.constraint_id("keep[c]").is_some());
    assert!(m.constraint_id("keep[skip]").is_none());
}

#[test]
fn index_sugar_leaves_arrays_untouched() {
    let m = Model::untyped("arrays");
    let cost = [3.0, 5.0];
    let mat = [[1.0, 0.0], [0.0, 1.0]];
    variable!(m, x[i in 0..2] >= 0.0);
    constraint!(m, c, sum!(cost[i] * x[i] for i in 0..2) <= 100.0);
    objective!(
        m,
        Max,
        sum!(mat[i][j] * x[i] for i in 0..2, j in 0..2) + sum!([3.0, 5.0][i] * x[i] for i in 0..2)
    );
    assert_eq!(m.num_variables(), 2);
    assert_eq!(m.num_constraints(), 1);
}

// --- `set!`: index-set construction as a macro.

#[test]
fn set_macro_plain_range_normalizes() {
    let m = Model::untyped("set_range");
    set!(items = 0..5);
    assert_eq!(items.len(), 5);
    variable!(m, x[i in items] >= 0.0);
    assert_eq!(x.len(), 5);
    assert_eq!(m.num_variables(), 5);
}

#[test]
fn set_macro_plain_product_borrows_operands() {
    let plants = Set::strings(["seattle", "san-diego"]);
    let markets = Set::strings(["nyc", "chi", "topeka"]);
    set!(routes = plants * markets);
    assert_eq!(routes.len(), 6);
    assert_eq!(plants.len(), 2);
    assert_eq!(markets.len(), 3);
}

#[test]
fn set_macro_plain_product_still_accepts_refs() {
    let plants = Set::strings(["a", "b"]);
    set!(routes = &plants * &plants);
    assert_eq!(routes.len(), 4);
}

#[test]
fn set_macro_comprehension_filters_product() {
    let plants = Set::strings(["seattle", "san-diego"]);
    // Single tuple pattern over a `*` product domain, `if` decoded by-value.
    set!(arcs = (p, q) in &plants * &plants if p != q);
    assert_eq!(arcs.len(), 2);

    let m = Model::untyped("set_arcs");
    variable!(m, f[(p, q) in arcs] >= 0.0);
    assert_eq!(f.len(), 2);
    assert_eq!(m.num_variables(), 2);
}

#[test]
fn set_macro_comprehension_multi_bind_builds_product() {
    set!(rc = i in 0..2, j in 0..2);
    assert_eq!(rc.len(), 4);

    set!(diag = i in 0..3, j in 0..3 if i == j);
    assert_eq!(diag.len(), 3);

    let m = Model::untyped("set_diag");
    variable!(m, y[(i, j) in diag] >= 0.0);
    constraint!(m, lim[(i, j) in diag], y[i, j] <= 1.0);
    assert_eq!(m.num_variables(), 3);
    assert_eq!(m.num_constraints(), 3);
}

// - soc_constraint! -----------------------------------------------------------

#[test]
fn soc_named_scalar() {
    let m = Model::untyped("soc_named");
    variable!(m, x);
    variable!(m, y);
    variable!(m, t >= 0.0);
    let id = soc_constraint!(m, cone, [x, y] <= t);
    assert_eq!(m.soc_constraint_handle("cone"), Some(id));
    assert_eq!(m.num_soc_constraints(), 1);
    objective!(m, Min, t);
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn soc_anonymous_auto_names() {
    let m = Model::untyped("soc_anon");
    variable!(m, x);
    variable!(m, t >= 0.0);
    soc_constraint!(m, [x] <= t);
    soc_constraint!(m, [x, t] <= t + 1.0);
    assert!(m.soc_constraint_id("_soc0").is_some());
    assert!(m.soc_constraint_id("_soc1").is_some());
    assert_eq!(m.num_soc_constraints(), 2);
}

#[test]
fn soc_computed_name() {
    let m = Model::untyped("soc_computed");
    variable!(m, x);
    variable!(m, t >= 0.0);
    let k = 7;
    soc_constraint!(m, name = format!("cone_{k}"), [x] <= t);
    assert!(m.soc_constraint_id("cone_7").is_some());
}

#[test]
fn soc_affine_terms_and_bound() {
    let m = Model::untyped("soc_affine");
    variable!(m, x);
    variable!(m, y);
    variable!(m, t >= 0.0);
    soc_constraint!(m, cone, [x - y, 2.0 * y + 1.0] <= t + 2.0);
    let model_constraints = m.constraints();
    let socs = model_constraints.second_order_cones();
    assert_eq!(socs[0].terms().len(), 2);
}

#[test]
fn soc_family_over_range() {
    let m = Model::untyped("soc_family");
    let assets = Set::range(0..3);
    variable!(m, u[i in assets]);
    variable!(m, v[i in assets]);
    variable!(m, cap >= 0.0);
    soc_constraint!(m, risk[i in assets], [u[i], v[i]] <= cap);
    assert_eq!(m.num_soc_constraints(), 3);
    assert!(m.soc_constraint_id("risk[0]").is_some());
    assert!(m.soc_constraint_id("risk[2]").is_some());
    objective!(m, Min, cap);
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn soc_filtered_family() {
    let m = Model::untyped("soc_filtered");
    variable!(m, w[i in 0..4]);
    variable!(m, t >= 0.0);
    soc_constraint!(m, even[i in 0..4 if i % 2 == 0], [w[i]] <= t);
    assert_eq!(m.num_soc_constraints(), 2);
    assert!(m.soc_constraint_id("even[0]").is_some());
    assert!(m.soc_constraint_id("even[2]").is_some());
    assert!(m.soc_constraint_id("even[1]").is_none());
}

#[test]
fn soc_macro_accepts_explicitly_narrowed_dynamic_terms() {
    let m = Model::untyped("soc_bad");
    variable!(m, x);
    variable!(m, t >= 0.0);
    soc_constraint!(m, cone, [x.as_dynamic().as_affine().unwrap()] <= t);
    assert_eq!(m.num_soc_constraints(), 1);
}

#[test]
fn extrema_macros_flatten_indices_filters_and_keep_order() {
    let m = Model::untyped("extrema");
    variable!(m, x[i in 0..6]);

    let lo = min!(x[2 * i + j] for i in 0..2, j in 0..2);
    let hi = max!(x[i] for i in 0..6 if i % 2 == 1);
    let arena = m.arena();
    assert!(matches!(
        arena.get(lo.id()),
        oximo_core::ExprNode::Min(children)
            if children.as_slice() == [x[0].id(), x[1].id(), x[2].id(), x[3].id()]
    ));
    assert!(matches!(
        arena.get(hi.id()),
        oximo_core::ExprNode::Max(children)
            if children.as_slice() == [x[1].id(), x[3].id(), x[5].id()]
    ));
}

#[test]
fn extrema_macros_accept_typed_sets() {
    let m = Model::untyped("typed_extrema");
    let plants = Set::strings(["a", "b", "c"]);
    variable!(m, x[p in plants]);
    let lo = min!(x[&p] for p: SmolStr in plants);
    let hi = max!(x[&p] for p: SmolStr in plants if p != "b");
    let arena = m.arena();
    assert!(
        matches!(arena.get(lo.id()), oximo_core::ExprNode::Min(children) if children.len() == 3)
    );
    assert!(
        matches!(arena.get(hi.id()), oximo_core::ExprNode::Max(children) if children.len() == 2)
    );
}

#[test]
fn extrema_macros_skip_empty_inner_domains() {
    let m = Model::untyped("extrema_empty_inner");
    variable!(m, x[i in 0..2]);

    let before = m.arena().len();
    let mut evaluated = 0;
    let lo = min!({ evaluated += 1; x[i] } for i in 0..2, j in 0..i);
    let hi = max!(x[i] for i in 0..2, j in 0..i);

    assert_eq!(evaluated, 1);
    assert_eq!(lo.id(), x[1].id());
    assert_eq!(hi.id(), x[1].id());
    assert_eq!(m.arena().len(), before);
}

#[test]
fn extrema_macros_skip_multiple_empty_inner_branches_in_order() {
    let m = Model::untyped("extrema_empty_branches");
    variable!(m, x[i in 0..6]);

    let before = m.arena().len();
    let lo = min!(x[i] for i in 0..6, j in 0..(i % 2));
    let hi = max!(x[i] for i in 0..6, j in 0..(i % 2));
    let arena = m.arena();
    assert_eq!(arena.len(), before + 2);
    assert!(matches!(
        arena.get(lo.id()),
        oximo_core::ExprNode::Min(children)
            if children.as_slice() == [x[1].id(), x[3].id(), x[5].id()]
    ));
    assert!(matches!(
        arena.get(hi.id()),
        oximo_core::ExprNode::Max(children)
            if children.as_slice() == [x[1].id(), x[3].id(), x[5].id()]
    ));
}

#[test]
fn filtered_extrema_macros_skip_empty_inner_domains_in_order() {
    let m = Model::untyped("extrema_empty_filtered");
    variable!(m, x[i in 0..12]);

    let lo = min!(x[2 * i + j] for i in 0..4, j in 0..i if j % 2 == 0);
    let hi = max!(x[2 * i + j] for i in 0..4, j in 0..i if j % 2 == 0);
    let arena = m.arena();
    assert!(matches!(
        arena.get(lo.id()),
        oximo_core::ExprNode::Min(children)
            if children.as_slice() == [x[2].id(), x[4].id(), x[6].id(), x[8].id()]
    ));
    assert!(matches!(
        arena.get(hi.id()),
        oximo_core::ExprNode::Max(children)
            if children.as_slice() == [x[2].id(), x[4].id(), x[6].id(), x[8].id()]
    ));
}

#[test]
#[should_panic(expected = "min! produced no terms")]
fn min_macro_all_inner_domains_empty_panics() {
    let m = Model::untyped("all_empty_min");
    variable!(m, x);
    let _ = min!(x for i in 0..4, _j in i..i);
}

#[test]
#[should_panic(expected = "max! produced no terms")]
fn max_macro_all_inner_domains_empty_panics() {
    let m = Model::untyped("all_empty_max");
    variable!(m, x);
    let _ = max!(x for i in 0..4, _j in i..i);
}

#[test]
#[should_panic(expected = "min! produced no terms (empty domain or every key filtered out)")]
fn filtered_min_macro_all_inner_domains_empty_panics() {
    let m = Model::untyped("all_empty_filtered_min");
    variable!(m, x);
    let _ = min!(x for i in 0..4, _j in i..i if i < 10);
}

#[test]
#[should_panic(expected = "max! produced no terms (empty domain or every key filtered out)")]
fn filtered_max_macro_all_inner_domains_empty_panics() {
    let m = Model::untyped("all_empty_filtered_max");
    variable!(m, x);
    let _ = max!(x for i in 0..4, _j in i..i if i < 10);
}

#[test]
#[allow(clippy::needless_return)] // Exercise an explicit return inside each body.
fn extrema_body_return_is_local_and_evaluates_each_surviving_term() {
    let m = Model::untyped("extrema_body_return");
    variable!(m, x[i in 0..3]);
    let mut evaluated = 0;
    let lo = min!({ evaluated += 1; return x[i]; } for i in 0..3);
    let hi = max!({ evaluated += 1; return x[i]; } for i in 0..3 if i != 1);
    assert_eq!(evaluated, 5);
    let arena = m.arena();
    assert!(
        matches!(arena.get(lo.id()), oximo_core::ExprNode::Min(children) if children.len() == 3)
    );
    assert!(
        matches!(arena.get(hi.id()), oximo_core::ExprNode::Max(children) if children.len() == 2)
    );
}

#[test]
fn extrema_domains_and_filters_propagate_errors_without_committing_nodes() {
    fn build(x: Expr<'_, Affine>, is_min: bool, fail_filter: bool) -> Result<(), &'static str> {
        if fail_filter {
            let allowed = |i| if i == 1 { Err("filter") } else { Ok(true) };
            if is_min {
                let _ = min!(&x for i in 0..3 if allowed(i)?);
            } else {
                let _ = max!(&x for i in 0..3 if allowed(i)?);
            }
        } else {
            let domain = Err::<std::ops::Range<usize>, _>("domain");
            if is_min {
                let _ = min!(&x for i in domain?);
            } else {
                let _ = max!(&x for i in domain?);
            }
        }
        Ok(())
    }

    let model = Model::untyped("extrema_propagation");
    variable!(model, x);
    let before = model.arena().len();
    for is_min in [true, false] {
        assert_eq!(build(x.into(), is_min, false), Err("domain"));
        assert_eq!(build(x.into(), is_min, true), Err("filter"));
        assert_eq!(model.arena().len(), before);
    }
}

#[test]
fn extrema_domain_and_filter_returns_target_the_caller() {
    fn domain_return(x: Expr<'_, Affine>, is_min: bool, leave: bool) -> bool {
        let _ = if is_min {
            min!(&x for i: usize in { if leave { return true; } 0..2 })
        } else {
            max!(&x for i: usize in { if leave { return true; } 0..2 })
        };
        false
    }

    fn filter_return(x: Expr<'_, Affine>, is_min: bool) -> bool {
        let _ = if is_min {
            min!(&x for i in 0..2 if { if i == 1 { return true; } true })
        } else {
            max!(&x for i in 0..2 if { if i == 1 { return true; } true })
        };
        false
    }

    let model = Model::untyped("extrema_return");
    variable!(model, x);
    for is_min in [true, false] {
        assert!(domain_return(x.into(), is_min, true));
        assert!(!domain_return(x.into(), is_min, false));
        assert!(filter_return(x.into(), is_min));
    }
}

#[test]
fn extrema_macros_do_not_capture_caller_accumulator_bindings() {
    let m = Model::untyped("extrema_hygiene");
    variable!(m, x);
    let __terms = x;
    let __emit = x;

    let lo = min!(__terms for i in 0..2 if i == 1);
    let hi = max!(__emit for i in 0..1);

    assert_eq!(lo.id(), x.id());
    assert_eq!(hi.id(), x.id());
}

#[test]
#[should_panic(expected = "expressions belong to different arenas")]
fn extrema_macro_rejects_foreign_arenas() {
    let m = Model::untyped("local_extrema");
    let other = Model::untyped("foreign_extrema");
    variable!(m, x);
    variable!(other, y);
    let _ = min!(if i == 0 { x } else { y } for i in 0..2);
}

#[test]
#[should_panic(expected = "min! produced no terms")]
fn min_macro_empty_domain_has_specific_diagnostic() {
    let m = Model::untyped("empty_min");
    variable!(m, x);
    let _ = min!(x for _i in 0..0);
}

#[test]
#[should_panic(expected = "max! produced no terms")]
fn max_macro_empty_filter_has_specific_diagnostic() {
    let m = Model::untyped("empty_max_filter");
    variable!(m, x);
    let _ = max!(x for i in 0..3 if i > 10);
}
#[test]
fn fresh_objective_inputs_need_no_clone() {
    use oximo_core::objective::IntoObjectiveExpression;

    struct MoveOnly<'a>(Expr<'a, Affine>);
    impl<'a> IntoObjectiveExpression<'a> for MoveOnly<'a> {
        type Degree = Affine;
        fn into_objective_expression(self, _: &'a oximo_expr::ExprArenaCell) -> Expr<'a, Affine> {
            self.0
        }
    }

    let model = Model::untyped("move objective input");
    let x = model.__var("x").build();
    let id = x.id();
    objective!(model, Min, MoveOnly(x.into()));
    assert_eq!(model.objective().as_ref().unwrap().expr, id);
}
