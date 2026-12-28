use oximo_core::ReformulatedModel;
use oximo_gdp::prelude::*;

oximo_solver::profile! {
    /// Mixed-integer linear programs.
    struct MipOnly;
    name = "MIP only";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    SingleVariable in [Integer, Binary] => native;
    operators = all;
}

fn reformulate<T: GdpTarget>(model: &Model<T>) -> Result<ReformulatedModel<T>, GdpError> {
    model.plan_gdp(Hull::default())?;
    model.to_reformulated_gdp_model(Hull::default())
}

fn main() {
    let model = Model::<MipOnly>::new("typed gdp");
    variable!(model, 0.0 <= x <= 10.0);
    disjunct!(model, a, |d| {
        constraint!(d, cap, x <= 2.0);
    });

    let copy: Model<MipOnly> = reformulate(&model).unwrap().into_model();
    assert!(!copy.has_unreformulated_gdp());
    model.reformulate_gdp(BigM::default()).unwrap();
    model.reformulate_gdp(GdpReformulationOptions::default()).unwrap();

    // The copy keeps checking additions against its target.
    let x = copy.variable_handle(copy.variable_id("x").unwrap());
    constraint!(copy, floor, x >= 1.0);
    reformulate(&Model::untyped("untyped")).unwrap();
    reformulate(&Model::<(MipOnly, MipOnly)>::new("tuple")).unwrap();
}
