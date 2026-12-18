use oximo_core::prelude::*;
use oximo_core::target::{Native, Supports, Target};
use oximo_core::VariableVectorData;

enum Sos1Only {}
impl Target for Sos1Only {}
impl Supports<VariableVectorData, Sos1> for Sos1Only {
    type Route = Native;
}

fn main() {
    let m = Model::<Sos1Only>::new("typed");
    variable!(m, a);
    variable!(m, b);
    sos_constraint!(m, pair, SOS2, [(a, 1.0), (b, 2.0)]);
}
