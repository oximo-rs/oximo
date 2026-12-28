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
