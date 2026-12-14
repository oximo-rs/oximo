use oximo_core::prelude::*;
use oximo_core::target::{ConditionInfo, ConditionResolution, RouteKind};
use oximo_core::{RotatedSecondOrderCone, VariableVectorData, VectorAffineData};
use oximo_expr::{ExprClass, UnaryOp};
use oximo_solver::{
    ExpressionOperator, ModelRequirements, Requirement, RequirementEntity, RequirementSupport,
    Solver, SolverError, SolverProfile, SolverResult,
};

oximo_solver::profile! {
    /// Affine rows and objectives with every operator.
    struct LpOnly;
    name = "LP only";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    operators = all;
}

oximo_solver::profile! {
    /// `LpOnly` without `tan` and `sin`.
    struct LpWithoutTrig;
    name = "LP only";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    operators = all except [Unary(Tan), Unary(Sin)];
}

oximo_solver::profile! {
    /// Affine and nonlinear rows, affine objectives and integer variables.
    struct MinlpInterface;
    name = "MINLP interface";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarNonlinear in [LessThan, GreaterThan, EqualTo, Interval] => native;
    SingleVariable in [Integer] => native;
    operators = all;
    reject(|f| !f.signature.has_nonlinear(), "nonlinear models only");
}

fn lp_profile() -> SolverProfile {
    LpOnly::static_profile().clone()
}

fn with_soc(profile: SolverProfile) -> SolverProfile {
    profile
        .with_pair::<VectorAffineData, SecondOrderCone>(RouteKind::Native)
        .with_pair::<VectorAffineData, RotatedSecondOrderCone>(RouteKind::Native)
}

/// Declare or replace the route of one SOS kind.
fn with_sos(profile: SolverProfile, kind: SosType, route: RouteKind) -> SolverProfile {
    match kind {
        SosType::Sos1 => profile.with_pair::<VariableVectorData, Sos1>(route),
        SosType::Sos2 => profile.with_pair::<VariableVectorData, Sos2>(route),
    }
}

#[test]
fn individual_interfaces_and_model_combinations_are_declared_independently() {
    use oximo_core::{ScalarFunctionData, SemanticType, VectorAffineData};
    use oximo_solver::PairSignature;
    let affine = PairSignature::of::<ScalarFunctionData<Affine>, LessThan>();
    let soc = PairSignature::of::<VectorAffineData, SecondOrderCone>();
    let only_kinds = SolverProfile::new("no pairs");
    assert_eq!(only_kinds.constraint_support(affine), RequirementSupport::Unsupported);
    assert_eq!(only_kinds.constraint_support(soc), RequirementSupport::Unsupported);
    assert_eq!(
        only_kinds.objective_support(SemanticType::of::<ScalarFunctionData<Affine>>()),
        RequirementSupport::Unsupported
    );

    let profile = MinlpInterface::static_profile().clone();
    assert_eq!(profile.constraint_support(affine), RequirementSupport::Supported);
    assert_eq!(profile.constraint_support(soc), RequirementSupport::Unsupported);
    assert_eq!(with_soc(profile.clone()).constraint_support(soc), RequirementSupport::Supported);

    let model = Model::untyped("affine interface inside MINLP");

    variable!(model, x, Integer);
    constraint!(model, affine, x <= 2.0);
    let nonlinear = constraint!(model, nonlinear, x.exp() <= 8.0);
    objective!(model, Min, x);
    assert!(profile.check_model(&model).is_confirmed());

    model.set_constraint_active(nonlinear, false).unwrap();
    let report = profile.check_model(&model);
    assert_eq!(report.errors.len(), 1);
    assert!(matches!(report.errors[0].requirement,
        Requirement::Combination(features) if features.signature.is_linear() && features.signature.has_discrete_variables()));
}

#[test]
fn independent_failures_accumulate_with_all_origins_and_stable_order() {
    let model = Model::untyped("requirements");

    variable!(model, x, Integer);
    variable!(model, y, Integer);
    let shared = x.tan();
    let first = constraint!(model, first, &shared + &shared <= 1.0);
    let second = constraint!(model, second, shared <= 2.0);
    objective!(model, Min, x.sin());

    let profile = LpWithoutTrig::static_profile()
        .clone()
        .reject_combination(|f| f.signature.has_nonlinear(), "linear models only");
    let inferred = ModelRequirements::infer(&model);
    let report = profile.check(&inferred);
    assert!(!report.is_supported());

    let integers = report
        .errors
        .iter()
        .find(|d| {
            d.requirement == Requirement::pair::<oximo_core::SingleVariable, oximo_core::Integer>()
        })
        .unwrap();
    assert_eq!(integers.origins.len(), 2);
    assert_eq!(integers.origins[0].entity, RequirementEntity::Variable(x.var_id().unwrap()));
    assert_eq!(integers.origins[1].entity, RequirementEntity::Variable(y.var_id().unwrap()));

    let tangent = report
        .errors
        .iter()
        .find(|d| d.requirement == Requirement::Operator(ExpressionOperator::Unary(UnaryOp::Tan)))
        .unwrap();
    assert_eq!(tangent.origins.len(), 2);
    assert_eq!(tangent.origins[0].entity, RequirementEntity::Constraint(first.id()));
    assert_eq!(tangent.origins[1].entity, RequirementEntity::Constraint(second.id()));
    assert!(report.errors.iter().any(|d| matches!(d.requirement, Requirement::Combination(_))));

    let text = report.to_string();
    assert!(
        text.contains("LP only")
            && text.contains("tan")
            && text.contains("first")
            && text.contains("second")
    );
    assert_eq!(text, profile.check(&ModelRequirements::infer(&model)).to_string());
    assert!(
        matches!(report.into_result(), Err(SolverError::IncompatibleModel(report)) if report.errors.len() >= 5)
    );
}

#[test]
fn missing_objective_does_not_hide_constraint_requirements() {
    let model = Model::untyped("missing objective");

    variable!(model, x);
    constraint!(model, nonlinear, x.exp() <= 1.0);
    let report = lp_profile().check(&ModelRequirements::infer(&model));
    assert!(report.errors.iter().any(|d| d.requirement == Requirement::ObjectiveDeclared));
    assert!(report.errors.iter().any(|d| matches!(d.requirement, Requirement::Pair(_))));

    objective!(model, Feasibility);

    let report = lp_profile().check(&ModelRequirements::infer(&model));
    assert!(!report.errors.iter().any(|d| d.requirement == Requirement::ObjectiveDeclared));
}

#[test]
fn inference_observes_activity_and_ignores_unreachable_nodes() {
    let model = Model::untyped("activity");

    variable!(model, x);
    let _unused = x.atan2(x);
    let row = constraint!(model, nonlinear, x.tan() <= 1.0);
    objective!(model, Min, x);

    model.set_constraint_active(row, false).unwrap();
    let requirements = ModelRequirements::infer(&model);
    assert!(lp_profile().check(&requirements).is_confirmed());
    assert!(!requirements.entries.iter().any(|e| {
        e.alternatives.iter().any(|r| matches!(r, Requirement::Operator(ExpressionOperator::Atan2)))
    }));

    model.set_constraint_active(row, true).unwrap();
    assert!(!lp_profile().check(&ModelRequirements::infer(&model)).is_supported());
    assert!(lp_profile().check(&requirements).is_confirmed());
}

#[test]
fn parameter_changes_produce_fresh_classification() {
    let model = Model::untyped("parameters");

    variable!(model, -1.0 <= x <= 1.0);
    variable!(model, t >= 0.0);
    param!(model, p = 1.0);
    constraint!(model, cone, p * x.square() <= t.square());
    objective!(model, Min, t);

    let profile = with_soc(lp_profile());
    let original = ModelRequirements::infer(&model);
    assert!(profile.check(&original).is_supported());

    model.set_param(p, -1.0).unwrap();
    assert!(!profile.check(&ModelRequirements::infer(&model)).is_supported());
    assert!(profile.check(&original).is_supported());
}

#[test]
fn operators_are_required_before_constant_folding_and_powers_are_distinct() {
    let model = Model::untyped("operators");

    variable!(model, x);
    param!(model, p = 1.0);
    objective!(model, Min, p.tan() * x + x.pow(p) + x.pow(x));

    let requirements = ModelRequirements::infer(&model);
    for operator in [
        ExpressionOperator::Unary(UnaryOp::Tan),
        ExpressionOperator::ConstantPower,
        ExpressionOperator::VariablePower,
    ] {
        assert!(
            requirements
                .entries
                .iter()
                .any(|entry| entry.alternatives.contains(&Requirement::Operator(operator)))
        );
    }
}

#[test]
fn every_expression_operator_requires_an_explicit_declaration() {
    for &operator in ExpressionOperator::ALL {
        let requirement = Requirement::Operator(operator);
        assert_eq!(
            SolverProfile::new("empty").support(&requirement),
            RequirementSupport::Unsupported
        );
        assert_eq!(lp_profile().support(&requirement), RequirementSupport::Supported);
    }
}

#[test]
fn sos_kind_is_resolved_without_treating_partial_support_as_permission() {
    use oximo_core::target::{Reformulation, reformulations::SosBinary};
    let profile = with_sos(lp_profile(), SosType::Sos1, RouteKind::Native)
        .with_pair::<VariableVectorData, Sos2>(RouteKind::After(SosBinary::INFO));
    for (kind, expected) in [(SosType::Sos1, true), (SosType::Sos2, false)] {
        let model = Model::untyped("specific SOS requirement");

        variable!(model, x);
        variable!(model, y);
        model.add_sos_constraint("choice", kind, [(x, 1.0), (y, 2.0)]);
        objective!(model, Feasibility);

        let report = profile.check(&ModelRequirements::infer(&model));
        assert_eq!(report.is_supported(), expected);
        assert!(report.conditions.is_empty());
        if !expected {
            assert!(report.errors.iter().any(|d| d.requirement == Requirement::sos(kind)));
            assert!(report.to_string().contains("Model::reformulate_sos"));
        }
    }
}

#[test]
fn sos_denials_cannot_be_bypassed_by_a_generic_sos_entry() {
    use oximo_core::SpecialOrderedSet;
    use oximo_solver::PairSignature;
    let generic = Requirement::Pair(PairSignature::of::<VariableVectorData, SpecialOrderedSet>());

    for denied in [SosType::Sos1, SosType::Sos2] {
        let allowed = if denied == SosType::Sos1 { SosType::Sos2 } else { SosType::Sos1 };
        let profile = with_sos(lp_profile(), allowed, RouteKind::Native);
        assert_eq!(profile.sos_support(denied), RequirementSupport::Unsupported);
        assert!(!profile.is_sos_confirmed(denied));
        assert_eq!(profile.support(&generic), RequirementSupport::Unsupported);

        let profile = profile.with_pair::<VariableVectorData, SpecialOrderedSet>(RouteKind::Native);
        for kind in [SosType::Sos1, SosType::Sos2] {
            let model = Model::untyped("SOS override");

            variable!(model, x);
            let row = model.add_sos_constraint("choice", kind, [(x, 1.0)]);
            objective!(model, Feasibility);

            for report in
                [profile.check_model(&model), profile.check(&ModelRequirements::infer(&model))]
            {
                assert_eq!(report.is_confirmed(), kind != denied);
                if kind == denied {
                    assert_eq!(report.errors.len(), 1);
                    assert_eq!(report.errors[0].requirement, Requirement::sos(kind));
                    assert_eq!(report.errors[0].constraint(), Some(row.id()));
                }
            }
        }
    }
}

#[test]
fn sos_conditions_survive_a_generic_sos_entry() {
    use oximo_core::SpecialOrderedSet;
    use oximo_solver::PairSignature;
    let signature = PairSignature::of::<VariableVectorData, SpecialOrderedSet>();
    let detail = "SOS data must meet an external restriction";
    let condition = ConditionInfo {
        name: "ExternalSosRestriction",
        description: detail,
        resolution: ConditionResolution::ByProfile,
    };

    for kind in [SosType::Sos1, SosType::Sos2] {
        let support = RequirementSupport::Conditional(detail);
        let profile = [SosType::Sos1, SosType::Sos2].into_iter().fold(lp_profile(), |p, k| {
            with_sos(
                p,
                k,
                if k == kind { RouteKind::NativeIf(condition) } else { RouteKind::Native },
            )
        });
        assert_eq!(profile.sos_support(kind), support);
        assert!(!profile.is_sos_confirmed(kind));
        assert_eq!(profile.constraint_support(signature), support);

        let profile = profile.with_pair::<VariableVectorData, SpecialOrderedSet>(RouteKind::Native);

        let model = Model::untyped("conditional SOS override");
        variable!(model, x);
        model.add_sos_constraint("choice", kind, [(x, 1.0)]);
        objective!(model, Feasibility);

        for report in
            [profile.check_model(&model), profile.check(&ModelRequirements::infer(&model))]
        {
            assert!(report.is_supported());
            assert!(!report.is_confirmed());
            assert_eq!(report.conditions.len(), 1);

            let diagnostic = &report.conditions[0];
            assert_eq!(diagnostic.requirement, Requirement::sos(kind));
            assert_eq!(diagnostic.reason, detail);
            assert_eq!(diagnostic.alternatives.len(), 1);
            assert_eq!(diagnostic.alternatives[0].support, support);
        }
    }
}

#[test]
fn failed_detected_cones_retain_scalar_and_soc_alternatives() {
    use oximo_core::{ScalarFunctionData, VectorAffineData};
    use oximo_solver::PairSignature;

    let model = Model::untyped("unsupported cone representations");

    variable!(model, x);
    variable!(model, t >= 0.0);
    let row = constraint!(model, cone, x.square() <= t.square());
    objective!(model, Min, t);
    let profile = lp_profile();
    let report = profile.check_model(&model);
    assert_eq!(report.errors.len(), 1);

    let diagnostic = &report.errors[0];
    assert_eq!(diagnostic.constraint(), Some(row.id()));
    assert_eq!(
        diagnostic.alternatives.iter().map(|a| a.requirement.clone()).collect::<Vec<_>>(),
        vec![
            Requirement::Pair(PairSignature::of::<ScalarFunctionData<Quadratic>, LessThan>()),
            Requirement::Pair(PairSignature::of::<VectorAffineData, SecondOrderCone>()),
        ]
    );
    assert!(diagnostic.alternatives.iter().all(|a| a.support == RequirementSupport::Unsupported));

    let text = report.to_string();
    assert!(text.contains("SecondOrderCone") && text.contains("ScalarQuadratic"), "{text}");
}

#[test]
fn external_uncertainty_is_visible_and_permits_a_solve_attempt() {
    let model = Model::untyped("conditional");

    variable!(model, x);
    objective!(model, Min, x);

    let requirements = ModelRequirements::infer(&model);
    let profile = lp_profile().with_external_uncertainty("custom external solver");
    let report = profile.check(&requirements);
    assert!(report.is_supported());
    assert!(!report.is_confirmed());
    assert_eq!(report.conditions.len(), 1);
    assert!(report.to_string().contains("custom external solver"));
    assert!(report.into_result().is_ok());
}

#[test]
fn combination_rules_retain_features_hidden_by_the_dominant_kind() {
    let model = Model::untyped("quadratic SDP");

    variable!(model, x);
    psd_constraint!(model, SymmetricMatrix::from_upper_triangle(1, [x]));
    objective!(model, Min, x.square());

    let profile = lp_profile()
        .with_pair::<oximo_core::ScalarFunctionData<Quadratic>, oximo_core::ObjectiveSet>(
            RouteKind::Native,
        )
        .with_pair::<oximo_core::SymmetricAffineData, PositiveSemidefiniteCone>(RouteKind::Native)
        .reject_combination(
            |f| f.signature.has_psd() && f.signature.objective_class() != ExprClass::Linear,
            "affine SDP objectives only",
        );

    let report = profile.check(&ModelRequirements::infer(&model));
    assert!(
        report
            .errors
            .iter()
            .any(|d| matches!(d.requirement, Requirement::Combination(f) if f.signature.has_psd())
                && d.reason.contains("affine"))
    );
}

#[test]
fn deep_expression_walk_is_iterative() {
    let model = Model::untyped("deep");

    variable!(model, x);
    let mut expression = x.as_dynamic();
    for _ in 0..8_000 {
        expression = expression.sin().as_dynamic();
    }
    objective!(model, Min, expression);

    let requirements = ModelRequirements::infer(&model);
    let entry = requirements
        .entries
        .iter()
        .find(|e| {
            e.alternatives.contains(&Requirement::Operator(ExpressionOperator::Unary(UnaryOp::Sin)))
        })
        .unwrap();
    assert_eq!(entry.origins.len(), 1);
}

#[derive(Debug)]
struct LocalRestriction;
impl Solver for LocalRestriction {
    type Options = ();
    fn name(&self) -> &str {
        "local"
    }

    fn profile(&self, (): &()) -> std::borrow::Cow<'_, SolverProfile> {
        std::borrow::Cow::Owned(lp_profile())
    }

    fn validate_requirements(
        &self,
        _: &ModelCore,
        (): &(),
        _: &ModelRequirements,
    ) -> Vec<oximo_solver::RequirementDiagnostic> {
        vec![oximo_solver::RequirementDiagnostic::adapter(
            "local bounds",
            "a local data restriction",
        )]
    }

    fn solve_core(&mut self, model: &ModelCore, opts: &()) -> Result<SolverResult, SolverError> {
        self.validate_model(model, opts).into_result()?;
        unreachable!()
    }
}

#[test]
fn local_validation_runs_only_on_structurally_supported_models() {
    let local = |report: &oximo_solver::CompatibilityReport| {
        report
            .errors
            .iter()
            .any(|d| matches!(d.requirement, Requirement::AdapterRestriction("local bounds")))
    };
    let model = Model::untyped("local and structural");
    variable!(model, x, Integer);
    objective!(model, Min, x);
    let report = LocalRestriction.validate_model(&model, &());
    assert!(report.errors.iter().any(|d| matches!(d.requirement, Requirement::Pair(s) if s.function.is::<oximo_core::SingleVariable>())));
    assert!(!local(&report), "a structural error is not repeated by local checks");

    let model = Model::untyped("local only");
    variable!(model, y);
    objective!(model, Min, y);
    let report = LocalRestriction.validate_model(&model, &());
    assert_eq!(report.errors.len(), 1);
    assert!(local(&report));
}

#[test]
fn cached_structure_still_checks_options_and_local_state_each_time() {
    use std::cell::Cell;
    struct Configurable {
        blocked: Cell<bool>,
        calls: Cell<usize>,
    }
    impl Solver for Configurable {
        type Options = bool;
        fn name(&self) -> &str {
            "configurable"
        }

        fn profile(&self, enabled: &bool) -> std::borrow::Cow<'_, SolverProfile> {
            std::borrow::Cow::Owned({
                if *enabled { lp_profile() } else { SolverProfile::new(self.name()) }
            })
        }

        fn validate_requirements(
            &self,
            _: &ModelCore,
            _: &bool,
            _: &ModelRequirements,
        ) -> Vec<oximo_solver::RequirementDiagnostic> {
            self.calls.set(self.calls.get() + 1);
            if self.blocked.get() {
                vec![oximo_solver::RequirementDiagnostic::adapter("live restriction", "blocked")]
            } else {
                Vec::new()
            }
        }

        fn solve_core(&mut self, _: &ModelCore, _: &bool) -> Result<SolverResult, SolverError> {
            unreachable!()
        }
    }

    let solver = Configurable { blocked: Cell::new(false), calls: Cell::new(0) };
    let model = Model::untyped("live options and state");

    variable!(model, x);
    objective!(model, Min, x);
    assert!(solver.validate_model(&model, &true).is_confirmed());

    solver.blocked.set(true);
    assert!(!solver.validate_model(&model, &true).is_supported());

    solver.blocked.set(false);
    assert!(!solver.validate_model(&model, &false).is_supported());
    assert!(solver.validate_model(&model, &true).is_confirmed());
    assert_eq!(solver.calls.get(), 3);
}

#[test]
fn cold_structural_matching_and_full_validation_return_the_same_named_failures() {
    let model = Model::untyped("lazy diagnostic names");

    variable!(model, x, Integer);
    variable!(model, y, Integer);
    let shared = x.tan();
    constraint!(model, first_named_row, &shared <= 1.0);
    constraint!(model, second_named_row, &shared <= 2.0);
    objective!(model, Min, shared + y);

    let profile = LpWithoutTrig::static_profile();
    let cold = profile.check_model(&model);
    let full = profile.check(&ModelRequirements::infer(&model));
    assert_eq!(cold.to_string(), full.to_string());

    let operator = cold
        .errors
        .iter()
        .find(|diagnostic| {
            diagnostic.requirement == Requirement::Operator(ExpressionOperator::Unary(UnaryOp::Tan))
        })
        .unwrap();
    assert_eq!(operator.origins.len(), 3);

    let text = cold.to_string();
    for name in ["x", "y", "first_named_row", "second_named_row"] {
        assert!(text.contains(name), "missing {name}: {text}");
    }
    assert!(cold.errors.iter().flat_map(|d| &d.origins).all(|o| !o.location.is_empty()));
}
