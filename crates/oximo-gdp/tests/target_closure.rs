//! Reformulating a typed model writes only rows and cones its target supports.

use oximo_core::{Interval, ModelCore, SemanticType};
use oximo_gdp::prelude::*;
use oximo_solver::SolverProfile;

macro_rules! targets {
    ($($name:ident $label:tt { $($pairs:tt)* })+) => {$(
        oximo_solver::profile! {
            #[derive(Debug)]
            pub struct $name;
            name = $label;
            ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
            SingleVariable in [Integer, Binary] => native;
            $($pairs)*
            operators = all;
        }
    )+};
}

targets! {
    Mip "MIP" {}
    QuadraticRows "quadratic rows" {
        ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval] => native;
    }
    UpperQuadratic "quadratic <= rows and cones" {
        ScalarQuadratic in [LessThan] => native;
        VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    }
    UpperOnly "quadratic <= rows" {
        ScalarQuadratic in [LessThan] => native;
    }
    LowerOnly "quadratic >= rows" {
        ScalarQuadratic in [GreaterThan] => native;
    }
    EqualOnly "quadratic equalities" {
        ScalarQuadratic in [EqualTo] => native;
    }
    NonlinearUpper "nonlinear <= rows" {
        ScalarNonlinear in [LessThan] => native;
    }
    NonlinearLower "nonlinear >= rows" {
        ScalarNonlinear in [GreaterThan] => native;
    }
    NonlinearRows "nonlinear rows" {
        ScalarNonlinear in [LessThan, GreaterThan, EqualTo, Interval] => native;
    }
    MixedUpper "quadratic rows and nonlinear <= rows" {
        ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval] => native;
        ScalarNonlinear in [LessThan] => native;
    }
    Conic "quadratic rows and cones" {
        ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval] => native;
        VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    }
    StandardOnly "standard cones" {
        VectorAffine in [SecondOrderCone] => native;
    }
    RotatedOnly "rotated cones" {
        VectorAffine in [RotatedSecondOrderCone] => native;
    }
    ConesOnly "cones" {
        VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    }
    Everything "everything" {
        ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval] => native;
        ScalarNonlinear in [LessThan, GreaterThan, EqualTo, Interval] => native;
        VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    }
}

macro_rules! rows {
    (affine, $model:ident, $branch:ident, [$x:ident, $w:ident, $t:ident], ($p:ident, $shift:literal)) => {
        disjunct_constraint!($model, $branch, 0.5 <= $x + $w <= 3.0);
        disjunct_constraint!($model, $branch, $x - $w == $shift);
    };
    (quadratic, $model:ident, $branch:ident, [$x:ident, $w:ident, $t:ident], ($p:ident, $shift:literal)) => {
        disjunct_constraint!($model, $branch, $x * $x + $w * $w <= 4.0);
        disjunct_constraint!($model, $branch, $x * $x + $w <= 4.0);
        disjunct_constraint!($model, $branch, $x * $x + $w * $w >= 1.0);
        disjunct_constraint!($model, $branch, 0.25 <= $x * $x + $t <= 4.0);
        disjunct_constraint!($model, $branch, $x * $w == 1.0 + $shift);
        disjunct_constraint!($model, $branch, $x * $x <= $w * $t);
        disjunct_constraint!($model, $branch, $p * $x * $x + $w <= 6.0);
    };
    (upper, $model:ident, $branch:ident, [$x:ident, $w:ident, $t:ident], ($p:ident, $shift:literal)) => {
        disjunct_constraint!($model, $branch, $x * $x + $w * $w <= 4.0);
        disjunct_constraint!($model, $branch, $x * $x + $w <= 4.0);
        disjunct_constraint!($model, $branch, $x * $w <= 1.0 + $shift);
        disjunct_constraint!($model, $branch, $x * $x <= $w * $t);
        disjunct_constraint!($model, $branch, $p * $x * $x + $w <= 6.0);
    };
    (lower, $model:ident, $branch:ident, [$x:ident, $w:ident, $t:ident], ($p:ident, $shift:literal)) => {
        disjunct_constraint!($model, $branch, $x * $x + $w * $w >= 1.0);
        disjunct_constraint!($model, $branch, 3.0 - $x * $x - $w * $w >= -1.0);
        disjunct_constraint!($model, $branch, $x * $w >= $shift);
        disjunct_constraint!($model, $branch, $w * $t - $x * $x >= 0.0);
    };
    (nonlinear_upper, $model:ident, $branch:ident, [$x:ident, $w:ident, $t:ident], ($p:ident, $shift:literal)) => {
        disjunct_constraint!($model, $branch, $x.exp() + $w <= 9.0);
        $branch.context().add_constraint("square", ($x * $x).into_nonlinear().le(1.0));
        $branch.context().add_constraint("sum", ($x * $x + $w * $w).into_nonlinear().le(4.0));
        $branch.context().add_constraint("concave", (1.0 - $x * $x).into_nonlinear().le(0.5));
        $branch.context().add_constraint("cone", ($x * $x - $w * $t).into_nonlinear().le(0.0));
    };
    (nonlinear_lower, $model:ident, $branch:ident, [$x:ident, $w:ident, $t:ident], ($p:ident, $shift:literal)) => {
        disjunct_constraint!($model, $branch, $x.exp() + $w >= 1.5);
        $branch.context().add_constraint("square_lower", ($x * $x).into_nonlinear().ge(0.5));
        $branch.context().add_constraint("concave_lower", (1.0 - $x * $x).into_nonlinear().ge(0.0));
        $branch.context().add_constraint("cone_lower", ($w * $t - $x * $x).into_nonlinear().ge(0.0));
    };
    (nonlinear_quadratic, $model:ident, $branch:ident, [$x:ident, $w:ident, $t:ident], ($p:ident, $shift:literal)) => {
        disjunct_constraint!($model, $branch, 0.25 <= ($x * $x + $t).into_nonlinear() <= 4.0);
        $branch.context().add_constraint("equal", ($x * $w).into_nonlinear().eq(1.0 + $shift));
    };
    (nonlinear, $model:ident, $branch:ident, [$x:ident, $w:ident, $t:ident], ($p:ident, $shift:literal)) => {
        disjunct_constraint!($model, $branch, $x.exp() + $w <= 9.0);
        disjunct_constraint!($model, $branch, $x.exp() * $w >= 0.5);
        disjunct_constraint!($model, $branch, $x.exp() == 2.0 + $shift);
    };
    (standard, $model:ident, $branch:ident, [$x:ident, $w:ident, $t:ident], ($p:ident, $shift:literal)) => {
        $branch.context().add_soc_constraint("cone", [$x - 0.5, 2.0 * $w], $t + 1.0);
    };
    (rotated, $model:ident, $branch:ident, [$x:ident, $w:ident, $t:ident], ($p:ident, $shift:literal)) => {
        $branch.context().add_rotated_soc_constraint("rotated", [$x], $t, $w);
    };
}

macro_rules! source {
    ($target:ty, [$($class:ident),*]) => {{
        let model = Model::<$target>::new("closure");
        param!(model, coefficient = 1.5);
        variable!(model, 0.0 <= x <= 2.0);
        variable!(model, 0.0 <= w <= 2.0);
        variable!(model, 0.0 <= t <= 2.0);
        let _ = (coefficient, t);
        objective!(model, Feasibility);
        boolean_variable!(model, a);
        boolean_variable!(model, b);
        boolean_variable!(model, inner);
        boolean_variable!(model, inner_other);
        boolean_variable!(model, any);
        boolean_variable!(model, any_other);
        boolean_variable!(model, alone);
        disjunction!(model, outer, [a, b]);
        let nested = disjunction!(model, nested, [inner, inner_other], parent = a);
        disjunction!(model, inclusive, [any, any_other], AtLeastOne);
        logical_constraint!(model, !alone | any);
        $(
            rows!($class, model, a, [x, w, t], (coefficient, 0.0));
            rows!($class, model, inner, [x, w, t], (coefficient, 0.25));
            rows!($class, model, any, [x, w, t], (coefficient, 0.0));
            rows!($class, model, alone, [x, w, t], (coefficient, 0.0));
        )*
        (model, nested)
    }};
}

fn quadratic_options() -> Vec<HullQuadratic> {
    vec![
        HullQuadratic::Perspective,
        HullQuadratic::Homogeneous,
        HullQuadratic::Conic(HullConeForm::Explicit),
        HullQuadratic::Conic(HullConeForm::Algebraic),
        HullQuadratic::Auto(HullConeForm::Explicit),
        HullQuadratic::Auto(HullConeForm::Algebraic),
    ]
}

const OUTPUTS: [GdpConeOutput; 4] = [
    GdpConeOutput::Native,
    GdpConeOutput::Standard,
    GdpConeOutput::Rotated,
    GdpConeOutput::Algebraic,
];

fn all_options(nested: DisjunctionHandle) -> Vec<(String, GdpReformulationOptions)> {
    let mut options = Vec::new();
    for output in OUTPUTS {
        for quadratic in quadratic_options() {
            let hull = GdpMethod::from(
                Hull::default()
                    .with_quadratic(quadratic)
                    .with_inclusive_policy(HullInclusivePolicy::Enumerate { max_patterns: 3 }),
            );
            let big_m = GdpMethod::from(BigM::default());
            for (outer, inner) in [(hull, hull), (hull, big_m), (big_m, hull), (big_m, big_m)] {
                options.push((
                    format!("{output:?} {outer:?} {inner:?}"),
                    GdpReformulationOptions::new(outer)
                        .with_method(nested, inner)
                        .with_cone_output(output),
                ));
            }
        }
    }

    options
}

fn assert_supported(profile: &SolverProfile, model: &ModelCore, name: &str) {
    let report = profile.check_model(model);
    assert!(report.is_supported(), "{name}: {report}");

    for record in model.semantic_constraints_ref().iter() {
        let set = record.pair.set.signature();
        assert_ne!(set, SemanticType::of::<Interval>(), "{name}: {}", record.name);
    }
}

macro_rules! assert_closed {
    ($target:ty, [$($member:ty),+], $classes:tt) => {{
        let (source, nested) = source!($target, $classes);
        for (name, options) in all_options(nested) {
            let planned = source.plan_gdp(options.clone()).unwrap();
            let copy = source.to_reformulated_gdp_model(options).unwrap();
            $(
                let name = format!("{} {name}", <$member>::NAME);
                assert_supported(<$member>::static_profile(), copy.model(), &name);
            )+
            assert_eq!(planned.total.constraints, copy.num_constraints(), "{name}");
            assert_eq!(planned.total.variables, copy.num_variables(), "{name}");
        }
        assert!(source.has_unreformulated_gdp());

        let copy = source.to_reformulated_gdp_model(BigM::default()).unwrap();
        source.reformulate_gdp(BigM::default()).unwrap();
        assert_eq!(source.to_string(), copy.to_string());
    }};
}

#[test]
fn affine_disjuncts_stay_affine() {
    assert_closed!(Mip, [Mip], [affine]);
}

#[test]
fn quadratic_disjuncts_stay_quadratic_without_cones() {
    assert_closed!(QuadraticRows, [QuadraticRows], [affine, quadratic]);
}

#[test]
fn quadratic_disjuncts_never_become_nonlinear_without_nonlinear_rows() {
    assert_closed!(Conic, [Conic], [affine, quadratic, standard, rotated]);
}

#[test]
fn cones_stay_cones_without_quadratic_rows() {
    assert_closed!(StandardOnly, [StandardOnly], [affine, standard]);
    assert_closed!(RotatedOnly, [RotatedOnly], [affine, rotated]);
    assert_closed!(ConesOnly, [ConesOnly], [affine, standard, rotated]);
}

#[test]
fn every_form_is_closed_for_a_general_target() {
    assert_closed!(Everything, [Everything], [affine, quadratic, nonlinear, standard, rotated]);
}

#[test]
fn tuple_targets_use_forms_every_member_supports() {
    assert_closed!((Everything, QuadraticRows), [Everything, QuadraticRows], [affine, quadratic]);
    assert_closed!((Conic, StandardOnly), [Conic, StandardOnly], [affine, standard]);
}

#[test]
fn a_general_target_keeps_the_requested_forms() {
    let (typed, nested) = source!(Everything, [affine, quadratic, nonlinear, standard, rotated]);
    let (untyped, untyped_nested) =
        source!(oximo_core::Untyped, [affine, quadratic, nonlinear, standard, rotated]);
    for ((name, typed_options), (_, untyped_options)) in
        all_options(nested).into_iter().zip(all_options(untyped_nested))
    {
        assert_eq!(
            typed.to_reformulated_gdp_model(typed_options).unwrap().to_string(),
            untyped.to_reformulated_gdp_model(untyped_options).unwrap().to_string(),
            "{name}"
        );
    }
}

#[test]
fn quadratic_upper_rows_stay_upper_rows() {
    assert_closed!(UpperQuadratic, [UpperQuadratic], [affine, upper, standard, rotated]);
    assert_closed!(UpperOnly, [UpperOnly], [affine, upper]);

    let (source, _) = source!(UpperQuadratic, [standard, rotated]);
    let options =
        GdpReformulationOptions::new(BigM::default()).with_cone_output(GdpConeOutput::Algebraic);
    source.reformulate_gdp(options).unwrap();
    assert_eq!(source.num_soc_constraints(), 0);
}

#[test]
fn rows_stay_in_the_sets_the_target_supports() {
    assert_closed!(LowerOnly, [LowerOnly], [affine, lower]);
    assert_closed!(NonlinearUpper, [NonlinearUpper], [affine, nonlinear_upper]);
    assert_closed!(NonlinearLower, [NonlinearLower], [affine, nonlinear_lower]);
    assert_closed!(MixedUpper, [MixedUpper], [affine, quadratic, nonlinear_upper]);
    assert_closed!(
        NonlinearRows,
        [NonlinearRows],
        [affine, nonlinear, nonlinear_upper, nonlinear_lower, nonlinear_quadratic]
    );
}

#[test]
fn rows_outside_the_target_are_rejected_before_any_change() {
    let model = Model::<EqualOnly>::new("equality");
    variable!(model, -2.0 <= x <= 2.0);
    objective!(model, Feasibility);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, square, x * x == 1.0);
    let source = model.to_string();

    let error = model.reformulate_gdp(BigM::default()).unwrap_err();
    let GdpError::UnsupportedRow { constraint, function, set } = &error else { panic!("{error}") };
    assert_eq!((&**constraint, *function, *set), ("a::square", "quadratic", ">="));
    assert_eq!(model.plan_gdp(BigM::default()).unwrap_err(), error);
    assert_eq!(model.to_reformulated_gdp_model(BigM::default()).unwrap_err(), error);
    assert!(model.has_unreformulated_gdp());
    assert_eq!(model.to_string(), source);

    for quadratic in quadratic_options() {
        let copy =
            model.to_reformulated_gdp_model(Hull::default().with_quadratic(quadratic)).unwrap();
        assert_supported(EqualOnly::static_profile(), copy.model(), "equality Hull");
    }
}

#[test]
fn quadratic_big_m_rows_stay_nonlinear_without_quadratic_rows() {
    use oximo_core::{LessThan, Nonlinear, ScalarFunctionData};

    let model = Model::<NonlinearRows>::new("declared nonlinear");
    variable!(model, 0.0 <= x <= 2.0);
    objective!(model, Feasibility);
    boolean_variable!(model, a);
    let row = a.context().add_constraint("square", (x * x).into_nonlinear().le(1.0));
    let options =
        GdpReformulationOptions::new(BigM::default()).with_big_m(row, BigMValues::upper(3.0));

    let copy = model.to_reformulated_gdp_model(options.clone()).unwrap();
    let report = model.reformulate_gdp(options).unwrap();
    for model in [copy.model(), &*model] {
        assert_supported(NonlinearRows::static_profile(), model, "Big-M");
        let [generated] = report.rows[0].constraints[..] else { panic!("{report}") };
        let id = generated.algebraic().unwrap();
        let rows = model.constraints();
        let row = &rows.algebraic()[id.index()];
        assert_eq!(row.upper, 4.0, "x^2 + 3 a <= 4");

        let class = oximo_expr::classify(&model.arena(), row.lhs);
        assert_eq!(class, oximo_expr::ExprClass::Quadratic);

        let records = model.semantic_constraints_ref();
        let record = records.iter().find(|record| record.name == row.name).unwrap();
        let function = record.pair.function.signature();
        assert_eq!(function, SemanticType::of::<ScalarFunctionData<Nonlinear>>());
        assert_eq!(record.pair.set.signature(), SemanticType::of::<LessThan>());
    }
}

#[test]
fn an_unsupported_range_is_reported_by_side() {
    let model = Model::<EqualOnly>::new("range");
    variable!(model, -2.0 <= x <= 2.0);
    boolean_variable!(model, a);
    boolean_variable!(model, b);
    boolean_variable!(model, inner);
    boolean_variable!(model, other);
    disjunction!(model, [a, b]);
    let nested = disjunction!(model, nested, [inner, other], parent = a);
    disjunct_constraint!(model, inner, square, 0.25 <= (x * x).into_dynamic() <= 1.0);

    for (name, options) in all_options(nested) {
        let error = model.plan_gdp(options).unwrap_err();
        let GdpError::UnsupportedRow { constraint, function, set } = &error else {
            panic!("{name}: {error}")
        };
        assert_eq!((&**constraint, *function), ("inner::square", "quadratic"), "{name}");
        assert!(["<=", ">="].contains(set), "{name}: {error}");
    }
}
