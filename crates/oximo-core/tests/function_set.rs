#![expect(clippy::many_single_char_names)]

use oximo_core::function_set::{AlgebraicConstraintIr, IntoAffineFunction};
use oximo_core::prelude::*;
use oximo_expr::{ExprClass, evaluate, extract_linear, extract_quadratic};

#[test]
fn affine_builder_registers_typed_and_parallel_constraints() {
    let m = Model::untyped("builder");
    variable!(m, x[i in 0..128]);
    param!(m, p = 2.0);
    let mut builder: AffineBuilder<'_> = m.affine_builder();
    for i in 0..128 {
        builder.add_term(1.0, x[i]);
    }
    builder.add_term(3.0, p * x[0]).add_constant(5.0);
    let expression: Expr<'_, Affine> = builder.build();
    m.add_constraint("row", expression.clone().le(100.0));
    p.set_param_value(4.0).unwrap();
    let snapshot = m.arena();
    let terms = extract_linear(&snapshot, expression.id()).unwrap();
    assert_eq!(terms.coeffs.len(), 128);
    assert!((terms.coeffs[0].1 - 13.0).abs() < f64::EPSILON);
    assert!(m.signature().is_linear());
    assert!(!m.signature().has_discrete_variables());
    drop(snapshot);

    constraint!(m, rows[i in 0..2048], {
        let mut local = AffineBuilder::new(x[0].arena());
        local.add_term(1.0, x[i % 128]);
        local.build()
    } <= 1.0);
    assert_eq!(m.num_constraints(), 2049);
}

#[test]
fn compensated_builder_keeps_small_coefficient_in_registered_row() {
    let m = Model::untyped("compensated builder");
    variable!(m, x);
    let mut builder = m.compensated_affine_builder();
    for weight in [1e16, 1.0, -1e16] {
        builder.add_term(weight, x);
    }
    let expression = builder.build();
    let row = m.add_constraint("row", expression.le(2.0));
    let rows = m.constraints();
    let registered = rows.algebraic()[row.index()].lhs;
    let arena = m.arena();
    let terms = extract_linear(&arena, registered).unwrap();
    assert_eq!(terms.coeffs, vec![(x.var_id().unwrap(), 1.0)]);
    assert!(m.signature().is_linear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn operators_and_families_carry_static_degree() {
    let m = Model::untyped("degrees");
    variable!(m, x[i in 0..3]);
    param!(m, p[i in 0..3] = 2.0);
    let _: Expr<'_, Affine> = (p[0]) * (x[0]) + (x[1]) + 3.0;
    let _: Expr<'_, Quadratic> = (x[0]) * (x[1]) + (x[2]);
    let _: Expr<'_, Quadratic> = x[0].square();
    let _: Expr<'_, Nonlinear> = (x[0]) * (x[1]) * (x[2]);
    let _: Expr<'_, Nonlinear> = x[0].sin();
    let _: Expr<'_, Dynamic> = x[0].powi(2);
    let _: Expr<'_, Affine> = sum!(m, p[i] * x[i] for i in 0..3);
    let _: Expr<'_, Quadratic> = sum!(m, x[i].square() for i in 0..3);
    let _: Expr<'_, Affine> = dot(&[(x[0]), (x[1])], &[1.0, 2.0]);
    let mixed = [x[0].as_dynamic(), x[1].square().as_dynamic(), x[2].sin().as_dynamic()];
    assert!(matches!((mixed[0]).clone().into_function(), AnyScalarFunction::Affine(_)));
    assert!(matches!((mixed[1]).clone().into_function(), AnyScalarFunction::Quadratic(_)));
    assert!(matches!((mixed[2]).clone().into_function(), AnyScalarFunction::Nonlinear(_)));
    assert_eq!(mixed[1].as_affine().unwrap_err(), ExprClass::Quadratic);
    assert_eq!(mixed[2].as_quadratic().unwrap_err(), ExprClass::Nonlinear);
}

#[test]
fn scalar_function_narrowing_returns_recoverable_expressions() {
    let m = Model::untyped("recoverable conversions");
    variable!(m, x);

    let original = ScalarAffineFunction::try_from(x.square().into_dynamic()).unwrap_err();
    let quadratic = ScalarQuadraticFunction::try_from(original).unwrap();
    let row = m.add_constraint("quadratic", Constraint::new(quadratic, LessThan(4.0)));
    let root = m.constraints().algebraic()[row.index()].lhs;
    assert_eq!(evaluate(&m.arena(), root, &&[2.0][..]).unwrap().to_bits(), 4.0_f64.to_bits());

    let original = ScalarQuadraticFunction::try_from(x.sin().into_dynamic()).unwrap_err();
    let original: Expr<'_, Dynamic> = ScalarAffineFunction::try_from(original).unwrap_err();
    m.add_constraint("nonlinear", original.into_nonlinear().le(1.0));
    assert!(m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn dynamic_relations_retain_expressions_and_checked_classification() {
    let m = Model::untyped("dynamic relations");
    variable!(m, x);
    let expressions = [x.as_dynamic(), x.square().as_dynamic(), x.sin().as_dynamic()];
    let before = m.arena().len();
    for expr in &expressions {
        let le: Constraint<ScalarDynamicFunction<'_>, LessThan> = expr.clone().le(3.0);
        let ge: Constraint<ScalarDynamicFunction<'_>, GreaterThan> = expr.clone().ge(-2.0);
        let eq: Constraint<ScalarDynamicFunction<'_>, EqualTo> = expr.clone().eq(1.0);
        assert_eq!(le.function.clone().expression().id(), expr.id());
        let handles = [
            m.__add_constraint_auto(le).erase(),
            m.__add_constraint_auto(ge).erase(),
            m.__add_constraint_auto(eq).erase(),
        ];
        let rows = m.constraints();
        for (handle, expected) in
            handles.into_iter().zip([(f64::NEG_INFINITY, 3.0), (-2.0, f64::INFINITY), (1.0, 1.0)])
        {
            let row = &rows.algebraic()[handle.index()];
            assert_eq!(row.lhs, expr.id());
            assert_eq!((row.lower, row.upper), expected);
        }
    }
    assert_eq!(m.arena().len(), before);
    assert!(matches!((expressions[0]).clone().into_function(), AnyScalarFunction::Affine(_)));
    assert!(matches!((expressions[1]).clone().into_function(), AnyScalarFunction::Quadratic(_)));
    assert!(matches!((expressions[2]).clone().into_function(), AnyScalarFunction::Nonlinear(_)));
    assert!(m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());
}

#[test]
fn indexed_dynamic_relations_remap_local_roots_and_keep_parameters_live() {
    let m = Model::untyped("dynamic indexed relations");
    variable!(m, x[i in 0..2048]);
    param!(m, p = 2.0);
    let rows = constraint!(
        m, rows[i in 0..2048], (x[i].square() + p * x[i]).as_dynamic() <= 10.0
    );
    assert_eq!(m.num_constraints(), 2048);
    assert!(m.signature().has_quadratic_rows());
    assert!(!m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());
    let point = vec![2.0; 2048];
    for parameter in [2.0, 5.0] {
        m.set_param(p, parameter).unwrap();
        let constraints = m.constraints();
        let arena = m.arena();
        for key in [0_usize, 1024, 2047] {
            let handle = rows.get(key).unwrap();
            let row = &constraints.algebraic()[handle.index()];
            assert_eq!(m.constraint_handle(&format!("rows[{key}]")), Some(handle.erase()));
            assert_eq!(evaluate(&arena, row.lhs, &&point[..]).unwrap(), 4.0 + 2.0 * parameter);
            assert_eq!(row.upper, 10.0);
        }
    }
}

#[test]
fn static_lowering_reuses_nodes_and_matches_macro_rows() {
    let m = Model::untyped("rows");
    variable!(m, x);
    variable!(m, y);
    let affine = x + 2.0 * y + 3.0;
    let quadratic = x.square() + 4.0 * x * y + affine.clone();
    let nonlinear = x.sin() + y;
    let before = m.arena().len();
    let a = m.add_constraint("a", Constraint::new(affine.clone().into_function(), LessThan(10.0)));
    let q =
        m.add_constraint("q", Constraint::new(quadratic.clone().into_function(), EqualTo(11.0)));
    let n =
        m.add_constraint("n", Constraint::new(nonlinear.clone().into_function(), GreaterThan(0.0)));
    assert_eq!(m.arena().len(), before);
    let am = constraint!(m, am, affine <= 10.0);
    let qm = constraint!(m, qm, quadratic == 11.0);
    let nm = constraint!(m, nm, nonlinear >= 0.0);
    let rows = m.constraints();
    for (direct, generated) in
        [(a.erase(), am.erase()), (q.erase(), qm.erase()), (n.erase(), nm.erase())]
    {
        let left = &rows.algebraic()[direct.index()];
        let right = &rows.algebraic()[generated.index()];
        assert_eq!((left.lhs, left.lower, left.upper), (right.lhs, right.lower, right.upper));
    }
    let arena = m.arena();
    let terms = extract_linear(&arena, rows.algebraic()[a.index()].lhs).unwrap();
    assert_eq!(terms.constant, 3.0);
    assert_eq!(&*terms.coeffs, &[(x.var_id().unwrap(), 1.0), (y.var_id().unwrap(), 2.0)]);
    let terms = extract_quadratic(&arena, rows.algebraic()[q.index()].lhs).unwrap();
    assert!(terms.hessian_entries().collect::<Vec<_>>().contains(&(
        x.var_id().unwrap(),
        x.var_id().unwrap(),
        2.0
    )));
    assert_eq!(evaluate(&arena, rows.algebraic()[n.index()].lhs, &&[0.0, 2.0][..]).unwrap(), 2.0);
}

#[test]
fn symbolic_rhs_and_parameter_coefficients_remain_live() {
    let m = Model::untyped("parameters");
    variable!(m, x);
    param!(m, p = 2.0);
    let c = constraint!(m, row, p * x + 3.0 <= p);
    for value in [2.0, 5.0] {
        m.set_param(p, value).unwrap();
        let rows = m.constraints();
        let row = &rows.algebraic()[c.index()];
        let arena = m.arena();
        let terms = extract_linear(&arena, row.lhs).unwrap();
        assert_eq!(&*terms.coeffs, &[(x.var_id().unwrap(), value)]);
        assert_eq!(terms.constant, 3.0 - value);
        assert_eq!(row.upper, 0.0);
    }
}

#[test]
fn constant_arithmetic_agrees_with_checked_degrees_and_extraction() {
    let m = Model::untyped("constant arithmetic");
    variable!(m, x);
    let c = Expr::constant(x.arena(), 2.0);
    for coefficient in
        [-c.clone(), c.clone() + 3.0, c.clone() * c.clone(), c.clone() / 2.0, c.neg()]
    {
        let affine: Expr<'_, Affine> = coefficient * x;
        let quadratic: Expr<'_, Quadratic> = affine.clone() * x;
        assert_eq!(affine.__class(), ExprClass::Linear);
        assert_eq!(quadratic.__class(), ExprClass::Quadratic);
        assert!(affine.as_dynamic().as_affine().is_ok());
        assert!(quadratic.as_dynamic().as_quadratic().is_ok());
        let arena = m.arena();
        assert!(extract_linear(&arena, affine.id()).is_some());
        assert!(extract_quadratic(&arena, quadratic.id()).is_some());
    }
}

#[test]
fn intervals_keep_macro_split_policy_and_direct_ir_bounds() {
    let m = Model::untyped("intervals");
    variable!(m, x);
    assert!(matches!(constraint!(m, 0.0 <= x <= 2.0), RangeConstraintHandles::Interval(_)));
    assert!(matches!(
        constraint!(m, 0.0 <= x.square() <= 2.0),
        RangeConstraintHandles::Split { .. }
    ));
    assert!(matches!(
        constraint!(m, 0.0 <= x.as_dynamic() <= 2.0),
        RangeConstraintHandles::Interval(_)
    ));
    assert!(matches!(
        constraint!(m, 0.0 <= x.square().as_dynamic() <= 2.0),
        RangeConstraintHandles::Split { .. }
    ));
    let c = m.add_constraint(
        "direct",
        Constraint::new(x.square().into_function(), Interval { lower: 3.0, upper: 2.0 }),
    );
    let rows = m.constraints();
    let row = &rows.algebraic()[c.index()];
    assert!(row.is_range());
    assert_eq!((row.lower, row.upper), (3.0, 2.0));
}

#[test]
fn typed_and_macro_soc_share_the_registry() {
    let m = Model::untyped("soc");
    variable!(m, x);
    variable!(m, t);
    let vector = VectorAffineFunction::new([t.into_function(), x.into_function()]);
    let direct =
        m.add_constraint("direct", Constraint::new(vector, SecondOrderCone { dimension: 2 }));
    let generated = soc_constraint!(m, generated, [x] <= t);
    let cones = m.soc_constraints();
    assert_eq!(cones[direct.index()].terms(), cones[generated.index()].terms());
    assert_eq!(cones[direct.index()].head(), cones[generated.index()].head());
    let _ = x.powi(1).as_affine().unwrap().into_affine_function();
}

#[test]
fn custom_sets_require_an_explicit_lowering_to_a_supported_view() {
    struct CustomFunction<'a>(ScalarAffineFunction<'a>);

    #[derive(Clone, Debug)]
    struct CustomSet(f64);

    impl Function for CustomFunction<'_> {
        type Owned = ScalarFunctionData<Affine>;

        fn semantic_data(&self) -> Self::Owned {
            Function::semantic_data(&self.0)
        }
    }

    impl ConstraintSet for CustomSet {}
    impl FunctionInSet<CustomSet> for CustomFunction<'_> {}
    impl<'a> LowerConstraint<CustomSet> for CustomFunction<'a> {
        type Ir = AlgebraicConstraintIr<'a>;
        fn lower(self, set: CustomSet) -> Self::Ir {
            Constraint::new(self.0, EqualTo(set.0)).into_ir()
        }
    }
    let m = Model::untyped("extension");
    variable!(m, x);
    let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        m.add_constraint(
            "custom",
            Constraint::new(CustomFunction(x.into_function()), CustomSet(4.0)),
        );
    }));
    assert!(rejected.is_err());
    assert_eq!(m.num_constraints(), 0);
    assert!(m.constraint_handle("custom").is_none());

    let c = m.add_lowered_constraint(
        "custom",
        Constraint::new(CustomFunction(x.into_function()), CustomSet(4.0)).into_ir(),
    );
    assert_eq!(m.constraints().algebraic().len(), 1);
    assert_eq!(m.constraints().algebraic()[0].lower, 4.0);
    assert_eq!(m.constraints().algebraic()[0].upper, 4.0);
    let semantic = m.semantic_constraint(c).unwrap().unwrap();
    assert_eq!(semantic.pair.set.downcast_ref::<CustomSet>().unwrap().0, 4.0);
}

#[test]
fn invalid_runtime_data_cannot_register_rows() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let m = Model::untyped("local");
    let other = Model::untyped("other");
    variable!(m, x);
    variable!(other, y);
    assert!(
        catch_unwind(AssertUnwindSafe(
            || m.add_constraint("foreign", Constraint::new(y.into_function(), LessThan(1.0)))
        ))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(
            || m.add_constraint("nan", Constraint::new(x.into_function(), LessThan(f64::NAN)))
        ))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(
            || m.add_constraint("foreign dynamic", y.as_dynamic().le(1.0))
        ))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(
            || m.add_constraint("nan dynamic", x.as_dynamic().le(f64::NAN))
        ))
        .is_err()
    );
    assert!(x.square().as_dynamic().as_affine().is_err());
    assert!(
        catch_unwind(AssertUnwindSafe(|| m.add_constraint(
            "dimension",
            Constraint::new(
                VectorAffineFunction::new([x.into_function(), x.into_function()]),
                SecondOrderCone { dimension: 3 }
            )
        )))
        .is_err()
    );
    assert_eq!(m.num_constraints(), 0);
    assert_eq!(m.num_soc_constraints(), 0);
}
