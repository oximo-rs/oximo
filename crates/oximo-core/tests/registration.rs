use oximo_core::prelude::*;
use oximo_core::{
    FunctionRepresentationRef, FunctionValue, IndicatorFunctionData, IndicatorSet, ModelId,
    ScalarFunctionData, SemanticFunction, SetValue, SymmetricAffineData, VectorAffineData,
};
use oximo_expr::{ExprId, ExprIdRemap, ExprNode, extract_linear};

struct MustNotLower<'a>(Expr<'a, Affine>);

impl Function for MustNotLower<'_> {
    type Owned = ScalarFunctionData<Affine>;
    fn semantic_data(&self) -> Self::Owned {
        ScalarFunctionData::from_expression(&self.0)
    }
}
impl FunctionInSet<LessThan> for MustNotLower<'_> {}
impl<'a> LowerConstraint<LessThan> for MustNotLower<'a> {
    type Ir = oximo_core::function_set::AlgebraicConstraintIr<'a>;
    fn lower(self, _: LessThan) -> Self::Ir {
        panic!("implicit alternative lowering")
    }
}

#[test]
fn direct_macro_bulk_and_indexed_registration_never_invoke_alternative_lowering() {
    for threads in [1, 6] {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
            let m = Model::untyped("one registration contract");
            variable!(m, x);
            let input = || Constraint::new(MustNotLower(x.into()), LessThan(2.0));
            let direct = m.add_constraint("direct", input());
            let scalar = m.__add_constraint("scalar", input());
            m.add_constraints([("bulk".into(), input())]);
            let rows =
                m.__add_constraints_over("indexed", &Set::range(0..1024), |_: usize| input());
            for handle in [
                direct.erase(),
                scalar.erase(),
                m.constraint_handle("bulk").unwrap(),
                rows.get(1023_usize).unwrap().erase(),
            ] {
                let row = m.constraints().algebraic()[handle.index()].clone();
                assert_eq!(row.lhs, x.id());
                assert_eq!(row.upper, 2.0);
                let typed = m
                    .try_typed_handle::<ScalarFunctionData<Affine>, LessThan>(handle)
                    .unwrap()
                    .unwrap();
                m.set_constraint_set(typed, LessThan(3.0)).unwrap();
                assert_eq!(m.constraints().algebraic()[handle.index()].upper, 3.0);
            }
            let mut alternatives = Vec::new();
            m.visit_alternative_lowerings(|id| alternatives.push(id));
            assert_eq!(alternatives, []);
        });
    }
}

#[derive(Clone, Debug)]
struct ScalarView {
    model: ModelId,
    root: ExprId,
}
impl SemanticFunction for ScalarView {
    fn model_id(&self) -> ModelId {
        self.model
    }
    fn rebind_model(&mut self, id: ModelId) {
        self.model = id;
    }
    fn visit_expressions(&self, visitor: &mut dyn FnMut(ExprId)) {
        visitor(self.root);
    }
    fn remap(&mut self, remap: ExprIdRemap) {
        self.root = remap.apply(self.root);
    }
    fn representation(&self) -> FunctionRepresentationRef<'_> {
        FunctionRepresentationRef::Scalar(self.root)
    }
}
impl FunctionInSet<LessThan> for ScalarView {}

#[test]
fn indexed_registration_accepts_owned_functions_without_a_lowering_and_remaps_roots() {
    rayon::ThreadPoolBuilder::new().num_threads(6).build().unwrap().install(|| {
        let m = Model::untyped("owned scalar representations");
        variable!(m, x);
        let rows = m.__add_constraints_over("rows", &Set::range(0..1024), |i: usize| {
            let expression = x + f64::from(u32::try_from(i).unwrap());
            Constraint::new(
                ScalarView { model: x.model_id(), root: expression.id() },
                LessThan(2.0),
            )
        });
        let record = m.semantic_constraint(rows.get(1023_usize).unwrap()).unwrap().unwrap();
        let root = record.pair.function.expressions()[0];
        assert_eq!(root, m.constraints().algebraic()[rows.get(1023_usize).unwrap().index()].lhs);
        assert!(root.index() < m.arena().len());
        m.set_constraint_set(rows.get(1023_usize).unwrap(), LessThan(8.0)).unwrap();
        assert_eq!(m.constraints().algebraic()[rows.get(1023_usize).unwrap().index()].upper, 8.0);
    });
}

#[test]
fn owned_scalar_inputs_reject_foreign_and_missing_roots_before_registration() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let m = Model::untyped("invalid scalar roots");
    variable!(m, x);
    let foreign = Model::untyped("foreign");
    for function in [
        ScalarView { model: foreign.id(), root: x.id() },
        ScalarView { model: m.id(), root: ExprId(u32::MAX) },
    ] {
        assert!(
            catch_unwind(AssertUnwindSafe(
                || m.__add_constraint("invalid", Constraint::new(function.clone(), LessThan(2.0)))
            ))
            .is_err()
        );
        assert!(
            catch_unwind(AssertUnwindSafe(
                || m.add_constraint("invalid", Constraint::new(function, LessThan(2.0)))
            ))
            .is_err()
        );
        assert_eq!(m.num_constraints(), 0);
    }
}

#[cfg(feature = "gdp")]
#[test]
fn conditional_registration_uses_the_declared_representation() {
    let m = Model::untyped("conditional scalar semantics");
    variable!(m, x);
    let branch = m.add_boolean("branch");
    branch.context().add_constraint("row", Constraint::new(MustNotLower(x.into()), LessThan(2.0)));
    let snapshot = m.gdp_snapshot();
    assert_eq!(snapshot.rows.len(), 1);
    assert_eq!(snapshot.rows[0].lhs, x.id());
    assert_eq!(snapshot.rows[0].upper, 2.0);
}

struct ScalarViewFunction<'a> {
    expression: Expr<'a, Affine>,
    owner: ModelId,
}

impl Function for ScalarViewFunction<'_> {
    type Owned = ScalarView;
    fn semantic_data(&self) -> Self::Owned {
        ScalarView { model: self.owner, root: self.expression.id() }
    }
}
impl FunctionInSet<LessThan> for ScalarViewFunction<'_> {}
impl<'a> IntoAffineFunction<'a> for ScalarViewFunction<'a> {
    fn into_affine_function(self) -> ScalarAffineFunction<'a> {
        self.expression.into_affine_function()
    }
}

#[test]
fn indicators_preserve_the_declared_function_and_check_its_ownership() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let m = Model::untyped("indicator semantics");
    variable!(m, x);
    variable!(m, enabled, Binary);
    let foreign = Model::untyped("foreign");
    let input =
        |owner| Constraint::new(ScalarViewFunction { expression: x.into(), owner }, LessThan(2.0));
    assert!(
        catch_unwind(AssertUnwindSafe(|| m.add_indicator_constraint(
            "row",
            enabled,
            true,
            input(foreign.id())
        )))
        .is_err()
    );
    assert_eq!(m.num_indicator_constraints(), 0);
    let row = m.add_indicator_constraint("row", enabled, true, input(m.id()));
    let record = m.semantic_constraint(row).unwrap().unwrap();
    let function =
        record.pair.function.downcast_ref::<oximo_core::IndicatorFunctionData>().unwrap();
    assert!(function.consequent.downcast_ref::<ScalarView>().is_some());
}

/// Model calls made while a sum is still being built.
#[derive(Clone, Copy, Debug)]
enum Beside {
    Algebraic,
    Indicator,
    IndicatorRange,
    ParamValue,
    SocUpdate,
    PsdUpdate,
    SocPair,
    PsdPair,
    IndicatorPair,
}

#[test]
fn sums_grow_in_place_beside_other_model_calls() {
    for beside in [
        Beside::Algebraic,
        Beside::Indicator,
        Beside::IndicatorRange,
        Beside::ParamValue,
        Beside::SocUpdate,
        Beside::PsdUpdate,
        Beside::SocPair,
        Beside::PsdPair,
        Beside::IndicatorPair,
    ] {
        let model = Model::untyped("accumulate");
        variable!(model, x[i in 0..200]);
        variable!(model, on, Binary);
        param!(model, p = 2.0);
        let soc = model.add_soc_constraint("soc", [x[0]], x[1]);
        let psd =
            model.add_psd_constraint("psd", SymmetricMatrix::from_upper_triangle(1, [x[0] + 1.0]));

        let mut sum = 1.0 * x[0];
        for i in 1..200 {
            match beside {
                Beside::Algebraic => {
                    constraint!(model, x[i] <= 4.0);
                }
                Beside::Indicator => {
                    indicator_constraint!(model, on == 1 => x[i] + x[0] <= 4.0);
                }
                Beside::IndicatorRange => {
                    indicator_constraint!(model, on == 1 => 1.0 <= x[i] + x[0] <= 4.0);
                }
                Beside::ParamValue => {
                    assert_eq!(model.param_value(p.param_id().unwrap()), 2.0);
                    assert_eq!(model.param_value_of(p).unwrap(), Some(2.0));
                }
                Beside::SocUpdate => {
                    let components = vec![x[i].id(), (x[i] + 1.0).id()].into();
                    let function = VectorAffineData { model_id: model.id(), components };
                    model.set_constraint_function(soc, function).unwrap();
                }
                Beside::PsdUpdate => {
                    let matrix = SymmetricMatrix::from_upper_triangle(1, [(x[i] + 1.0).id()]);
                    let function = SymmetricAffineData { model_id: model.id(), matrix };
                    model.set_constraint_function(psd, function).unwrap();
                }
                Beside::SocPair => {
                    let components = vec![x[i].id(), (x[i] + 1.0).id()].into();
                    let function = VectorAffineData { model_id: model.id(), components };
                    let set = SecondOrderCone { dimension: 2 };
                    model.add_constraint(format!("soc{i}"), Constraint::new(function, set));
                }
                Beside::PsdPair => {
                    let matrix = SymmetricMatrix::from_upper_triangle(1, [(x[i] + 1.0).id()]);
                    let function = SymmetricAffineData { model_id: model.id(), matrix };
                    let set = PositiveSemidefiniteCone { side_dimension: 1 };
                    model.add_constraint(format!("psd{i}"), Constraint::new(function, set));
                }
                Beside::IndicatorPair => {
                    let function = IndicatorFunctionData {
                        model_id: model.id(),
                        trigger: on.var_id().unwrap(),
                        consequent: FunctionValue::new(ScalarFunctionData::from_expression(x[i])),
                    };
                    let set = IndicatorSet {
                        active_value: true,
                        consequent: SetValue::new(LessThan(4.0)),
                    };
                    model.add_constraint(format!("on{i}"), Constraint::new(function, set));
                }
            }

            sum = sum + 3.0 * x[i];
        }

        objective!(model, Min, sum);
        let arena = model.arena();
        let terms = extract_linear(&arena, model.objective().as_ref().unwrap().expr).unwrap();
        assert_eq!(terms.coeffs.len(), 200);

        let sums = arena.nodes().iter().filter(|node| matches!(node, ExprNode::Add(_))).count();
        assert_eq!(sums, 1, "{beside:?}");
    }
}
