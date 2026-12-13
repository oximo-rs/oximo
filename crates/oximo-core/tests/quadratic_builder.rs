use oximo_core::prelude::*;
use oximo_expr::{ExprClass, ExprNode, QuadraticBuildError, evaluate, extract_quadratic};

#[test]
fn checked_quadratic_ingestion_composes_compact_and_factored_inputs() {
    let model = Model::untyped("checked polynomial composition");
    variable!(model, x);
    variable!(model, y);
    let compact = x * x + 2.0 * x * y + 3.0 * x + 4.0;
    let factored = ((x + 1.0) * (y + 2.0)).into_dynamic();
    let constant = Expr::constant(x.arena(), 2.0);
    let before = model.arena().len();

    let mut builder = model.quadratic_builder();
    builder.add_quadratic(2.0, &compact).unwrap();
    builder.add_quadratic(-3.0, &factored).unwrap();
    builder.add_quadratic(5.0, x).unwrap();
    builder.add_quadratic(3.0, constant).unwrap();
    let terms = builder.build_terms();
    assert_eq!(model.arena().len(), before);

    let (x, y) = (x.var_id().unwrap(), y.var_id().unwrap());
    assert_eq!(terms.quadratic(), [(x, x, 2.0), (y, x, 1.0)]);
    assert_eq!(terms.linear(), [(x, 5.0), (y, -3.0)]);
    assert_eq!(terms.constant(), 8.0);
}

#[test]
fn checked_quadratic_ingestion_rejects_foreign_and_symbolic_inputs_even_at_zero_scale() {
    let model = Model::untyped("checked polynomial provenance");
    let other = Model::untyped("foreign polynomial");
    variable!(model, x);
    variable!(other, foreign);
    param!(model, p = 2.0);
    let foreign = foreign * foreign;
    let symbolic = (p * x * x).into_dynamic();
    let nonlinear = x.sin();
    let mut builder = model.quadratic_builder();
    builder.add_constant(7.0).unwrap();

    for scale in [0.0, 1.0] {
        assert_eq!(
            builder.add_quadratic(scale, &foreign).unwrap_err(),
            QuadraticBuildError::ForeignArena
        );
        assert_eq!(
            builder.add_quadratic(scale, &symbolic).unwrap_err(),
            QuadraticBuildError::ParameterizedInput
        );
        assert_eq!(
            builder.add_quadratic(scale, p).unwrap_err(),
            QuadraticBuildError::ParameterizedInput
        );
        assert_eq!(
            builder.add_quadratic(scale, &nonlinear).unwrap_err(),
            QuadraticBuildError::NotQuadratic
        );
    }

    p.set_param_value(0.0).unwrap();
    assert_eq!(
        builder.add_quadratic(1.0, &symbolic).unwrap_err(),
        QuadraticBuildError::ParameterizedInput
    );

    let terms = builder.build_terms();
    assert_eq!(terms.linear(), []);
    assert_eq!(terms.quadratic(), []);
    assert_eq!(terms.constant(), 7.0);
}

#[test]
fn checked_quadratic_ingestion_rejects_numeric_failures_atomically() {
    let model = Model::untyped("checked polynomial validation");
    variable!(model, x);
    variable!(model, y);
    let huge = f64::MAX * x * x + y + 1.0;
    let overflow = (f64::MAX * x).square();
    let nonfinite = Expr::constant(x.arena(), f64::INFINITY);
    let mut builder = model.quadratic_builder();
    builder.add_constant(7.0).unwrap();
    builder.add_linear(3.0, y).unwrap();
    builder.add_monomial(f64::MAX, x, x).unwrap();

    for scale in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            builder.add_quadratic(scale, x).unwrap_err(),
            QuadraticBuildError::NonFiniteInput
        );
    }
    assert_eq!(
        builder.add_quadratic(2.0, &huge).unwrap_err(),
        QuadraticBuildError::ProductOverflow
    );
    assert_eq!(
        builder.add_quadratic(1.0, &huge).unwrap_err(),
        QuadraticBuildError::AccumulationOverflow
    );

    for scale in [0.0, 1.0] {
        assert_eq!(
            builder.add_quadratic(scale, &nonfinite).unwrap_err(),
            QuadraticBuildError::NonFiniteInput
        );
        assert_eq!(
            builder.add_quadratic(scale, &overflow).unwrap_err(),
            QuadraticBuildError::ExpansionFailed
        );
    }

    let terms = builder.build_terms();
    let (x, y) = (x.var_id().unwrap(), y.var_id().unwrap());
    assert_eq!(terms.linear(), [(y, 3.0)]);
    assert_eq!(terms.quadratic(), [(x, x, f64::MAX)]);
    assert_eq!(terms.constant(), 7.0);
}

#[test]
fn registered_soc_sources_survive_consuming_arithmetic() {
    let model = Model::untyped("SOC publication");
    variable!(model, x);
    let term = 2.0 * x + 1.0;
    let bound = 3.0 * x + 2.0;
    let cone = model.add_soc_constraint("cone", [&term], &bound);
    let registered = &model.soc_constraints()[cone.index()];
    let term_id = registered.terms()[0];
    let bound_id = registered.components()[0];
    assert_eq!(term_id, term.id());
    assert_eq!(bound_id, bound.id());

    let grown_term = term + x;
    let grown_bound = bound + x;
    let arena = model.arena();
    for (id, expected) in
        [(term_id, 7.0_f64), (bound_id, 11.0), (grown_term.id(), 10.0), (grown_bound.id(), 14.0)]
    {
        assert_eq!(evaluate(&arena, id, &&[3.0][..]).unwrap().to_bits(), expected.to_bits());
    }
}

#[test]
fn registered_psd_sources_survive_consuming_the_matrix() {
    let model = Model::untyped("PSD publication");
    variable!(model, x);
    let matrix = SymmetricMatrix::from_upper_triangle(2, [x + 1.0, 2.0 * x, x + 4.0]);
    let cone = model.add_psd_constraint("cone", &matrix);
    let registered = model.psd_constraints()[cone.index()].matrix.clone();
    for (id, source) in registered.upper_triangle().iter().zip(matrix.upper_triangle()) {
        assert_eq!(*id, source.id());
    }

    let grown = matrix.map_owned(|entry| entry + x);
    let arena = model.arena();
    for ((&id, source), expected) in
        registered.upper_triangle().iter().zip(grown.upper_triangle()).zip([4.0_f64, 6.0, 7.0])
    {
        assert_eq!(evaluate(&arena, id, &&[3.0][..]).unwrap().to_bits(), expected.to_bits());
        assert_eq!(
            evaluate(&arena, source.id(), &&[3.0][..]).unwrap().to_bits(),
            (expected + 3.0).to_bits()
        );
    }
}

#[test]
fn registered_indicator_source_survives_consuming_arithmetic() {
    let model = Model::untyped("indicator publication");
    variable!(model, x);
    variable!(model, enabled, Binary);
    let source = 2.0 * x + 1.0;
    let row = model.add_indicator_constraint("row", enabled, true, (&source).le(10.0));
    let registered = model.indicator_constraints()[row.index()].lhs;
    assert_eq!(registered, source.id());

    let grown = source + x;
    let arena = model.arena();
    assert_eq!(
        evaluate(&arena, registered, &&[3.0, 1.0][..]).unwrap().to_bits(),
        7.0_f64.to_bits()
    );
    assert_eq!(
        evaluate(&arena, grown.id(), &&[3.0, 1.0][..]).unwrap().to_bits(),
        10.0_f64.to_bits()
    );
}

#[test]
fn registered_objective_source_cannot_be_reused_in_place() {
    let model = Model::untyped("objective publication");
    variable!(model, x);
    let source = x * x;
    objective!(model, Min, &source);

    let registered = model.objective().as_ref().unwrap().expr;
    assert_eq!(registered, source.id());

    let grown = source + x;
    assert_ne!(grown.id(), registered);

    let arena = model.arena();
    assert_eq!(evaluate(&arena, registered, &&[3.0][..]).unwrap().to_bits(), 9.0_f64.to_bits());
    assert_eq!(evaluate(&arena, grown.id(), &&[3.0][..]).unwrap().to_bits(), 12.0_f64.to_bits());
}

#[test]
fn semantic_publication_protects_ids_before_model_registration() {
    let model = Model::untyped("published function metadata");
    variable!(model, x);
    let function = (x * x).into_function();
    let metadata = function.semantic_data();
    let original = metadata.expression();
    let grown = function.expression() + x;
    assert_ne!(grown.id(), original);
    assert_eq!(evaluate(&model.arena(), original, &&[3.0][..]).unwrap(), 9.0);

    let expression = x * x;
    let metadata = ScalarFunctionData::from_expression(&expression);
    let original = metadata.expression();
    let grown = expression + x;
    assert_ne!(grown.id(), original);
    assert_eq!(evaluate(&model.arena(), original, &&[3.0][..]).unwrap(), 9.0);
}

#[test]
fn variable_coefficients_reject_foreign_id_collisions_without_changing_pending_terms() {
    let model = Model::untyped("checked coefficients");
    variable!(model, x);
    variable!(model, y);
    let other = Model::untyped("foreign coefficients");
    variable!(other, foreign);
    assert_eq!(x.var_id(), foreign.var_id(), "raw variable IDs collide across models");

    let before = model.arena().len();
    let mut builder = model.quadratic_builder();
    builder.add_constant(7.0).unwrap();
    builder.add_linear(3.0, x).unwrap();
    builder.add_monomial(4.0, y, x).unwrap();
    builder.add_monomial(2.0, x, x).unwrap();
    builder.add_linear(0.0, y).unwrap();

    for coefficient in [0.0, 1.0] {
        assert_eq!(
            builder.add_linear(coefficient, foreign).unwrap_err(),
            QuadraticBuildError::ForeignArena
        );
        for (first, second) in [(foreign, x), (x, foreign), (foreign, foreign)] {
            assert_eq!(
                builder.add_monomial(coefficient, first, second).unwrap_err(),
                QuadraticBuildError::ForeignArena
            );
        }
    }
    assert_eq!(model.arena().len(), before, "adding coefficients must allocate no nodes");

    let expression = builder.build();
    let terms = extract_quadratic(&model.arena(), expression.id()).unwrap();
    assert_eq!(
        evaluate(&model.arena(), expression.id(), &&[2.0, 3.0][..]).unwrap().to_bits(),
        45.0_f64.to_bits()
    );

    let x_id = x.var_id().unwrap();
    let y_id = y.var_id().unwrap();
    builder.add_constant(7.0).unwrap();
    builder.add_linear_raw(3.0, x_id).unwrap();
    builder.add_monomial_raw(4.0, x_id, y_id).unwrap();
    builder.add_monomial_raw(2.0, x_id, x_id).unwrap();
    let raw = builder.build_terms();
    assert_eq!(raw.linear(), terms.linear());
    assert_eq!(raw.quadratic(), terms.quadratic());
    assert_eq!(raw.constant().to_bits(), terms.constant().to_bits());
}

#[test]
fn checked_variable_coefficients_reject_nonfinite_input_and_overflow_atomically() {
    let model = Model::untyped("coefficient validation");
    variable!(model, x);
    let mut builder = model.quadratic_builder();
    builder.add_linear(f64::MAX, x).unwrap();
    builder.add_monomial(f64::MAX, x, x).unwrap();

    for coefficient in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            builder.add_linear(coefficient, x).unwrap_err(),
            QuadraticBuildError::NonFiniteInput
        );
        assert_eq!(
            builder.add_monomial(coefficient, x, x).unwrap_err(),
            QuadraticBuildError::NonFiniteInput
        );
    }
    assert_eq!(
        builder.add_linear(f64::MAX, x).unwrap_err(),
        QuadraticBuildError::AccumulationOverflow
    );
    assert_eq!(
        builder.add_monomial(f64::MAX, x, x).unwrap_err(),
        QuadraticBuildError::AccumulationOverflow
    );

    let terms = builder.build_terms();
    let id = x.var_id().unwrap();
    assert_eq!(terms.linear(), [(id, f64::MAX)]);
    assert_eq!(terms.quadratic(), [(id, id, f64::MAX)]);
}

#[test]
fn coefficients_expand_affine_products_and_reuse_builder() {
    let m = Model::untyped("numeric quadratic");
    variable!(m, x);
    variable!(m, y);
    let left = 2.0 * x + 3.0;
    let right = y - 4.0;
    let before = m.arena().len();
    let mut builder = m.quadratic_builder();
    builder.add_product(5.0, &left, &right).unwrap();
    builder.add_product(2.0, y, x).unwrap();
    builder.add_product(3.0, x, x).unwrap();
    builder.add_term(7.0, x).unwrap();
    builder.add_constant(8.0).unwrap();
    assert_eq!(m.arena().len(), before);
    let expression = builder.build();
    let snapshot = m.arena();
    assert_eq!(snapshot.len(), before + 1);
    let q = extract_quadratic(&snapshot, expression.id()).unwrap();
    assert_eq!(
        q.hessian_entries().collect::<Vec<_>>(),
        [
            (x.var_id().unwrap(), x.var_id().unwrap(), 6.0),
            (y.var_id().unwrap(), x.var_id().unwrap(), 12.0)
        ]
    );
    assert_eq!(q.linear(), [(x.var_id().unwrap(), -33.0), (y.var_id().unwrap(), 15.0)]);
    assert_eq!(q.constant(), -52.0);
    assert_eq!(evaluate(&snapshot, expression.id(), &&[2.0, 3.0][..]).unwrap(), 11.0);
    builder.add_product(1.0, x, y).unwrap();
    let second = builder.build();
    assert_eq!(evaluate(&m.arena(), second.id(), &&[2.0, 3.0][..]).unwrap(), 6.0);
    assert_eq!(evaluate(&m.arena(), expression.id(), &&[2.0, 3.0][..]).unwrap(), 11.0);
    assert_eq!(builder.build().__class(), ExprClass::Linear);
}

#[test]
fn validation_is_atomic_and_parameters_are_never_snapshotted() {
    let m = Model::untyped("validation");
    let other = Model::untyped("foreign");
    variable!(m, x);
    variable!(other, y);
    param!(m, p = 2.0);
    let symbolic = p * x;
    let mut builder = m.quadratic_builder();
    builder.add_product(2.0, x, x).unwrap();
    assert_eq!(builder.add_product(1.0, x, y).unwrap_err(), QuadraticBuildError::ForeignArena);
    assert_eq!(
        builder.add_product(1.0, x, &symbolic).unwrap_err(),
        QuadraticBuildError::ParameterizedInput
    );
    assert_eq!(builder.add_term(1.0, p).unwrap_err(), QuadraticBuildError::ParameterizedInput);
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            builder.add_product(value, x, x).unwrap_err(),
            QuadraticBuildError::NonFiniteInput
        );
    }
    assert_eq!(
        builder.add_product(f64::MAX, 2.0 * x, x).unwrap_err(),
        QuadraticBuildError::ProductOverflow
    );
    let expression = builder.build();
    let terms = extract_quadratic(&m.arena(), expression.id()).unwrap();
    assert_eq!(
        terms.hessian_entries().collect::<Vec<_>>(),
        [(x.var_id().unwrap(), x.var_id().unwrap(), 4.0)]
    );
    builder.add_constant(f64::MAX).unwrap();
    assert_eq!(
        builder.add_constant(f64::MAX).unwrap_err(),
        QuadraticBuildError::AccumulationOverflow
    );
    let constant = builder.build();
    assert_eq!(extract_quadratic(&m.arena(), constant.id()).unwrap().constant(), f64::MAX);
}

#[test]
fn macro_arithmetic_reuses_handles_without_caller_clones() {
    let m = Model::untyped("ergonomics");
    variable!(m, x);
    variable!(m, y);
    param!(m, p = 2.0);
    objective!(m, Min, p * x * x + x);
    constraint!(m, first, p * x * x + x <= 4.0);
    constraint!(m, second, x * x + y <= 4.0);
    let reusable = x * x + y;
    objective!(m, Min, &reusable);
    constraint!(m, reused, &reusable + &reusable <= 10.0);
    constraint!(m, again, reusable <= 4.0);
    p.set_param_value(3.0).unwrap();
    let arena = m.arena();
    let terms = extract_quadratic(&arena, m.constraints().algebraic()[0].lhs).unwrap();
    assert_eq!(terms.hessian_entries().collect::<Vec<_>>()[0].2, 6.0);
}

#[test]
fn cancellation_and_large_products_follow_construction_policy() {
    let m = Model::untyped("thresholds");
    variable!(m, x[i in 0..34]);
    let mut builder = m.quadratic_builder();
    builder.add_product(2.0, x[0], x[1]).unwrap();
    builder.add_product(-2.0, x[1], x[0]).unwrap();
    builder.add_term(3.0, x[0]).unwrap();
    let affine = builder.build();
    assert!(matches!(m.arena().get(affine.id()), ExprNode::Linear { .. }));
    for count in [31, 32, 33] {
        let lhs = x.iter().take(count).map(|(_, v)| v).sum::<Expr<'_, Affine>>().compact();
        let product = &lhs * x[33];
        assert_eq!(matches!(m.arena().get(product.id()), ExprNode::Quadratic(_)), count <= 32);
        builder.add_product(1.0, &lhs, x[33]).unwrap();
        let explicit = builder.build();
        assert!(matches!(m.arena().get(explicit.id()), ExprNode::Quadratic(_)));
        assert_eq!(extract_quadratic(&m.arena(), explicit.id()).unwrap().quadratic().len(), count);
    }
}

#[test]
fn macro_sums_keep_fresh_quadratics_unique_and_reused_roots_identical() {
    let m = Model::untyped("sum ownership");
    variable!(m, x);
    for filtered in [false, true] {
        let before = m.arena().len();
        let q = if filtered {
            sum!(m,x.powi(2) for _i in 0..1 if true)
        } else {
            sum!(m,x.powi(2) for _i in 0..1)
        };
        let q = q + x;
        assert_eq!(
            m.arena().len(),
            before + 1,
            "sum! must preserve ownership of its fresh single term"
        );
        assert_eq!(
            extract_quadratic(&m.arena(), q.id()).unwrap().linear(),
            [(x.var_id().unwrap(), 1.0)]
        );
    }
    let q = x.square();
    let root = q.id();
    let summed = sum!(m,&q for _i in 0..1);
    assert_eq!(summed.id(), root);
    let again = sum!(&q for _i in 0..1);
    assert_eq!(again.id(), root);
}

#[test]
fn builders_ingest_hessians_and_check_dynamic_affine_inputs_without_nodes() {
    let m = Model::untyped("coefficient inputs");
    variable!(m, x);
    let tiny = f64::from_bits(1);
    let v = x.var_id().unwrap();
    let seed =
        oximo_expr::QuadraticTerms::from_coefficients(vec![(v, v, tiny)], vec![(v, 2.0)], 3.0)
            .unwrap();
    let dynamic = (2.0 * x + 1.0).as_dynamic();
    let before = m.arena().len();
    let mut builder = m.quadratic_builder();
    builder.add_quadratic_raw(1.0, &seed).unwrap().add_expr(2.0, &dynamic).unwrap();
    let terms = builder.build_terms();
    assert_eq!(m.arena().len(), before);
    assert_eq!(terms.quadratic()[0].2.to_bits(), 1);
    assert_eq!(terms.linear(), [(v, 6.0)]);
    assert_eq!(terms.constant(), 5.0);
    assert_eq!(builder.build_terms().quadratic(), []);
    let compound = x.square().as_dynamic();
    assert_eq!(builder.add_expr(1.0, &compound).unwrap_err(), QuadraticBuildError::NotAffine);
    param!(m, p = 2.0);
    assert_eq!(
        builder.add_expr(0.0, (p * x).as_dynamic()).unwrap_err(),
        QuadraticBuildError::ParameterizedInput
    );
    builder.add_quadratic_raw(1.0, &terms).unwrap();
    let huge =
        oximo_expr::QuadraticTerms::from_hessian(Vec::new(), vec![(v, f64::MAX)], 0.0).unwrap();
    assert_eq!(
        builder.add_quadratic_raw(2.0, &huge).unwrap_err(),
        QuadraticBuildError::ProductOverflow
    );
    let result = builder.build_terms();
    assert_eq!(result.linear(), terms.linear());
    assert_eq!(
        result.hessian_entries().collect::<Vec<_>>(),
        terms.hessian_entries().collect::<Vec<_>>()
    );
    assert_eq!(result.constant(), terms.constant());
}
