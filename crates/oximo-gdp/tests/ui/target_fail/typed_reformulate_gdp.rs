use oximo_core::target::{Native, Supports, Target};
use oximo_core::{Binary, SingleVariable};
use oximo_gdp::prelude::*;

enum LpOnly {}
impl Target for LpOnly {}
impl Supports<ScalarFunctionData<Affine>, LessThan> for LpOnly {
    type Route = Native;
}
impl Supports<SingleVariable, Binary> for LpOnly {
    type Route = Native;
}

fn main() {
    let model = Model::<LpOnly>::new("typed gdp");
    model.reformulate_gdp(GdpReformulationOptions::default()).unwrap();
}
