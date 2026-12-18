#![allow(unused_imports, unused_variables, dead_code)]

use oximo_core::prelude::*;

fn main() {
    let model = Model::untyped("contract");
    variable!(model, x);
    psd_constraint!(model, SymmetricMatrix::from_upper_triangle(1, [x.as_dynamic()]));
}
