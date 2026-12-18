use oximo_core::prelude::*;
#[path = "../common/affine_only.rs"]
mod affine_only;
use affine_only::AffineOnly;

fn main() {
    let m = Model::<AffineOnly>::new("typed");
    variable!(m, x);
    variable!(m, t >= 0.0);
    m.add_soc_constraint("cone", [x], t);
}
