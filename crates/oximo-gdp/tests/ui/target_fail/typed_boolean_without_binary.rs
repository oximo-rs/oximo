use oximo_gdp::prelude::*;
use oximo_core::target::{Native, Supports, Target};

enum LpOnly {}
impl Target for LpOnly {}
impl Supports<ScalarFunctionData<Affine>, LessThan> for LpOnly {
    type Route = Native;
}

fn main() {
    let model = Model::<LpOnly>::new("no binaries");
    boolean_variable!(model, a);
}
