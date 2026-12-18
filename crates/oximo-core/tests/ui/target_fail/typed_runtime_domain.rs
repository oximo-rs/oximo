use oximo_core::prelude::*;
#[path = "../common/affine_only.rs"]
mod affine_only;
use affine_only::AffineOnly;

fn main() {
    let m = Model::<AffineOnly>::new("typed");
    // A runtime domain has no compile-time pair: only untyped models take it.
    let _ = m.__var("x").domain(Domain::Integer);
}
