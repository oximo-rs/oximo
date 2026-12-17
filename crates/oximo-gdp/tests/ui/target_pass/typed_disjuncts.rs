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
impl Supports<ScalarFunctionData<Affine>, GreaterThan> for MilpOnly {
    type Route = Native;
}
impl Supports<ScalarFunctionData<Affine>, Interval> for MilpOnly {
    type Route = Native;
}

fn main() {
    let model = Model::<MilpOnly>::new("typed gdp");
    variable!(model, 0.0 <= x <= 10.0);
    boolean_variable!(model, a);
    disjunct_constraint!(model, a, cap, x <= 2.0);
    let b = disjunct!(model, b, |d| {
        constraint!(d, floor, x >= 5.0);
        constraint!(d, band, 5.0 <= x <= 8.0);
    });
    disjunction!(model, choice, [a, b]);
    a.context().add_constraint("again", x.le(3.0));
}
