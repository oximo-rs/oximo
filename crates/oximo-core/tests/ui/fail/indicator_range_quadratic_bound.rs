use oximo_core::prelude::*;
fn main() {
    let m = Model::untyped("quadratic indicator range bound");
    variable!(m, b, Binary);
    variable!(m, x);
    variable!(m, y);
    indicator_constraint!(m, bad, b == 1 => 0.0 <= x <= y.square());
}
