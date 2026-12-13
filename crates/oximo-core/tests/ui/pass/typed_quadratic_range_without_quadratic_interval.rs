use oximo_core::prelude::*;
use oximo_core::target::Native;

// Quadratic rows only as split inequalities, and affine intervals.
enum SplitQuadratic {}
impl Target for SplitQuadratic {}
impl Supports<ScalarFunctionData<Affine>, Interval> for SplitQuadratic {
    type Route = Native;
}
impl Supports<ScalarFunctionData<Quadratic>, GreaterThan> for SplitQuadratic {
    type Route = Native;
}
impl Supports<ScalarFunctionData<Quadratic>, LessThan> for SplitQuadratic {
    type Route = Native;
}

fn main() {
    let m = Model::<SplitQuadratic>::new("typed");
    variable!(m, x);
    constraint!(m, band, 0.0 <= x * x <= 1.0);
}
