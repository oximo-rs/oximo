use oximo_core::prelude::*;
#[path = "../common/affine_only.rs"]
mod affine_only;
use affine_only::AffineOnly;

fn main() {
    let m = Model::<AffineOnly>::new("typed");
    // SosBinary emits binary variables, which AffineOnly cannot solve.
    m.reformulate_sos(SosReformulationOptions::default()).unwrap();
}
