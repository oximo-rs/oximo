use oximo_core::prelude::*;

fn main() {
    let m = Model::untyped("compound multiplication degree");
    variable!(m, x);
    let mut affine = 2.0 * x + 1.0;
    affine *= x;
}
