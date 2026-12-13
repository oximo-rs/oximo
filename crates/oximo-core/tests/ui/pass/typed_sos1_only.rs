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
    // The macro passes the typed kind, so only SOS1 support is needed.
    sos_constraint!(m, pick, SOS1, [(a, 1.0), (b, 2.0)]);
    sos_constraint!(m, SOS1, [a, b]);
    m.add_sos_constraint("direct", Sos1, [(a, 1.0), (b, 2.0)]);
    assert_eq!(m.sos_constraints().len(), 3);
}
