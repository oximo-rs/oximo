use oximo_core::prelude::*;
use oximo_core::target::{Native, Supports, Target};

enum IntervalOnly {}
impl Target for IntervalOnly {}
impl Supports<ScalarFunctionData<Affine>, Interval> for IntervalOnly {
    type Route = Native;
}

fn main() {
    let m = Model::<IntervalOnly>::new("typed");
    variable!(m, x);
    variable!(m, y);
    // Constant bounds on an affine middle register one `Interval` row only.
    constraint!(m, band, 1.0 <= x <= 2.0);
    constraint!(m, 0.0 <= x + 2.0 * y <= 4.0);
    assert_eq!(m.num_constraints(), 2);
}
