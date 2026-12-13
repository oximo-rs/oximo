use oximo_core::prelude::*;
#[path = "../common/affine_only.rs"]
mod affine_only;
use affine_only::AffineOnly;

fn main() {
    let m = Model::<AffineOnly>::new("typed");
    variable!(m, x, Int);
    constraint!(m, cap, x <= 1.0);
}
