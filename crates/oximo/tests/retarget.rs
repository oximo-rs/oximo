#![cfg(feature = "highs")]
use oximo::prelude::*;
use oximo::solvers::Highs;

#[test]
fn an_inactive_constraint_counts_for_admission() {
    let model = Model::untyped("inactive cone");
    {
        variable!(model, x);
        variable!(model, t >= 0.0);
        let cone = model.add_soc_constraint("cone", [x], t);
        model.set_constraint_active(cone, false).unwrap();
        objective!(model, Min, t);
    }
    let error = model.retarget::<Highs>().unwrap_err();
    assert!(error.to_string().contains("inactive constraint \"cone\""), "{error}");
}

#[test]
fn a_reformulated_indicator_model_retargets() {
    let model = Model::untyped("reformulated indicator");
    {
        variable!(model, 0.0 <= x <= 10.0);
        variable!(model, z, Bin);
        model.add_indicator_constraint("on", z, true, x.le(3.0));
        objective!(model, Max, x);
    }
    model.reformulate_indicators(IndicatorReformulationOptions::default()).unwrap();
    let typed = model.retarget::<Highs>().unwrap();
    let result = Highs.solve(&typed, &HighsOptions::default()).unwrap();
    assert!((result.objective().unwrap() - 10.0).abs() < 1e-6);
}

#[cfg(feature = "gdp")]
#[test]
fn pending_gdp_is_not_admitted() {
    let model = Model::untyped("pending GDP");
    {
        variable!(model, x);
        variable!(model, t >= 0.0);
        let a = disjunct!(model, a, |d| {
            soc_constraint!(d, [x] in soc(t));
        });
        let b = disjunct!(model, b, |d| {
            constraint!(d, x >= 1.0);
        });
        disjunction!(model, choose, [a, b]);
        objective!(model, Min, t);
    }
    let error = model.retarget::<Highs>().unwrap_err();
    assert!(error.to_string().contains("reformulate the GDP model"), "{error}");
}
