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
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, ok, x <= 2.0);
    disjunct_constraint!(model, a, disk, x * x <= 4.0);
}
