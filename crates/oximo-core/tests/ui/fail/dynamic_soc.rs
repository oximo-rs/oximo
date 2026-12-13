use oximo_core::prelude::*;
fn main() {
    let m = Model::untyped("invalid dynamic SOC");
    variable!(m, x);
    let function = x.square().as_dynamic().le(1.0).function;
    let _ = VectorAffineFunction::new([function]);
}
