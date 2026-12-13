use oximo_core::prelude::*;
#[path = "../common/affine_only.rs"]
mod affine_only;
use affine_only::AffineOnly;

fn main() {
    let m = Model::<AffineOnly>::new("typed");
    // The untyped core's in-place reformulation is crate-private: going through
    // `Deref` cannot skip the target's bound.
    let core: &ModelCore = &m;
    core.reformulate_indicators(IndicatorReformulationOptions::default()).unwrap();
}
