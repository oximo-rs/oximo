//! Runtime admission agrees with the compile-time `Supports` impls of `profile!`.

use oximo_core::prelude::*;
use oximo_solver::profile;

profile! {
    /// Affine rows and objectives only.
    #[derive(Debug)]
    pub struct LpOnly;
    name = "LP only";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    operators = all;
}

profile! {
    /// SOS1 natively, SOS2 through the explicit binary reformulation.
    #[derive(Debug)]
    pub struct SplitSos;
    name = "split SOS";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    SingleVariable in [Binary] => native;
    VariableVector in [Sos1] => native;
    VariableVector in [Sos2] => after(SosBinary);
    operators = all;
}

#[test]
fn inactive_dynamic_rows_retarget_to_a_target_that_admits_them() {
    let typed = Model::<LpOnly>::new("t");
    variable!(typed, 0.0 <= y <= 1.0);
    let e: Expr = (y * 2.0).into();
    let h = constraint!(typed, cap, e <= 0.5);
    typed.set_constraint_active(h, false).unwrap();
    let typed = typed.into_untyped().retarget::<LpOnly>().unwrap();

    let x = typed.variable_handle(typed.variable_id("y").unwrap());
    let quadratic: Expr = (x * x).into();
    constraint!(typed, square, quadratic <= 0.5);
    objective!(typed, Min, x);
    assert!(!LpOnly::static_profile().check_model(&typed).is_supported());
}

#[test]
fn a_runtime_sos_kind_is_admitted_when_both_kinds_have_a_route() {
    let typed = Model::<SplitSos>::new("split");
    variable!(typed, 0.0 <= a <= 1.0);
    variable!(typed, 0.0 <= b <= 1.0);
    let kind = SosType::Sos2;
    let row = typed.add_sos_constraint("either", kind, [(a, 1.0), (b, 2.0)]);
    objective!(typed, Max, a + b);
    typed.set_constraint_active(row, false).unwrap();
    let typed = typed.into_untyped().retarget::<SplitSos>().unwrap();

    typed.set_constraint_active(row, true).unwrap();
    let report = SplitSos::static_profile().check_model(&typed).to_string();
    assert!(report.contains("Model::reformulate_sos"), "{report}");
    typed.reformulate_sos(SosReformulationOptions::default()).unwrap();
    assert!(SplitSos::static_profile().check_model(&typed).is_supported());
}

profile! {
    #[derive(Debug)]
    pub struct NativeSos;
    name = "native SOS";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    VariableVector in [Sos1, Sos2] => native;
    operators = all;
}

profile! {
    #[derive(Debug)]
    pub struct ConditionalSos;
    name = "conditional SOS";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    VariableVector in [Sos1] => native;
    VariableVector in [Sos2] => native_if(SelectedConfiguration);
    operators = all;
}

profile! {
    #[derive(Debug)]
    pub struct OneSos;
    name = "one SOS";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    VariableVector in [Sos1] => native;
    operators = all;
}

#[test]
fn a_runtime_sos_kind_is_direct_when_both_kinds_are() {
    use oximo_core::target::{CheckedTarget, Direct};
    use oximo_core::{SemanticType, SpecialOrderedSet, Supports, VariableVectorData};

    fn direct<T: CheckedTarget>() -> bool {
        T::supports_directly(
            SemanticType::of::<VariableVectorData>(),
            SemanticType::of::<SpecialOrderedSet>(),
        )
    }

    /// [`direct`] for a target that is direct at compile time.
    fn agrees<T>() -> bool
    where
        T: CheckedTarget + Supports<VariableVectorData, SpecialOrderedSet, Route: Direct>,
    {
        direct::<T>()
    }

    assert!(agrees::<NativeSos>());
    assert!(agrees::<ConditionalSos>());
    assert!(agrees::<(NativeSos, ConditionalSos)>());

    assert!(!direct::<SplitSos>());
    assert!(!direct::<(NativeSos, SplitSos)>());
    assert!(!direct::<OneSos>());
}

/// Declared affine; selects a quadratic lowering.
struct AffineLoweredToSquare<'a>(Expr<'a, Affine>);

impl oximo_core::Function for AffineLoweredToSquare<'_> {
    type Owned = oximo_core::ScalarFunctionData<Affine>;

    fn semantic_data(&self) -> Self::Owned {
        oximo_core::ScalarFunctionData::from_expression(&self.0)
    }
}

impl oximo_core::FunctionInSet<LessThan> for AffineLoweredToSquare<'_> {}

impl<'a> oximo_core::LowerConstraint<LessThan> for AffineLoweredToSquare<'a> {
    type Ir = oximo_core::function_set::AlgebraicConstraintIr<'a>;

    fn lower(self, set: LessThan) -> Self::Ir {
        (self.0.clone() * self.0).le(set.0).into_ir()
    }
}

/// Declared quadratic; selects an affine lowering.
struct SquareLoweredToAffine<'a> {
    square: Expr<'a, Quadratic>,
    affine: Expr<'a, Affine>,
}

impl oximo_core::Function for SquareLoweredToAffine<'_> {
    type Owned = oximo_core::ScalarFunctionData<Quadratic>;

    fn semantic_data(&self) -> Self::Owned {
        oximo_core::ScalarFunctionData::from_expression(&self.square)
    }
}

impl oximo_core::FunctionInSet<LessThan> for SquareLoweredToAffine<'_> {}

impl<'a> oximo_core::LowerConstraint<LessThan> for SquareLoweredToAffine<'a> {
    type Ir = oximo_core::function_set::AlgebraicConstraintIr<'a>;

    fn lower(self, set: LessThan) -> Self::Ir {
        self.affine.le(set.0).into_ir()
    }
}

#[test]
fn an_inactive_row_is_checked_as_its_selected_lowering() {
    let model = Model::untyped("affine lowered to square");
    variable!(model, x);
    let row = model.__add_constraint(
        "square",
        Constraint::new(AffineLoweredToSquare(x.into()), LessThan(1.0)).into_ir(),
    );
    objective!(model, Min, x);
    model.set_constraint_active(row, false).unwrap();
    let error = model.retarget::<LpOnly>().unwrap_err();
    assert!(error.to_string().contains("ScalarQuadratic"), "{error}");

    let model = Model::untyped("square lowered to affine");
    variable!(model, x);
    let row = model.__add_constraint(
        "affine",
        Constraint::new(SquareLoweredToAffine { square: x * x, affine: 2.0 * x }, LessThan(1.0))
            .into_ir(),
    );
    objective!(model, Min, x);
    model.set_constraint_active(row, false).unwrap();
    let typed = model.retarget::<LpOnly>().unwrap();
    typed.set_constraint_active(row, true).unwrap();
    assert!(LpOnly::static_profile().check_model(&typed).is_supported());
}
