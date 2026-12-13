use oximo_core::prelude::*;
#[path = "../common/affine_only.rs"]
mod affine_only;
use affine_only::AffineOnly;

fn main() {
    let m = Model::<AffineOnly>::new("typed");
    variable!(m, x);
    variable!(m, y);
    // The upper row is `x - y * y <= 0`: quadratic, whatever the middle's degree.
    constraint!(m, band, 0.0 <= x <= y * y);
}
