use oximo_gdp::prelude::*;
use oximo_core::target::{Native, Supports, Target};
use oximo_core::{Binary, SingleVariable};

enum MilpOnly {}
impl Target for MilpOnly {}
impl Supports<SingleVariable, Binary> for MilpOnly {
    type Route = Native;
}
impl Supports<ScalarFunctionData<Affine>, LessThan> for MilpOnly {
    type Route = Native;
}

fn main() {
    let model = Model::<MilpOnly>::new("typed gdp");
    variable!(model, 0.0 <= x <= 10.0);
    variable!(model, t >= 0.0);
    // Handles looked up later keep the target too.
    disjunct!(model, a, |d| {
        constraint!(d, ok, x <= 2.0);
    });
    let a = model.boolean_handle_by_name("a").unwrap();
    a.context().add_soc_constraint("cone", [x], t);
}
