#![allow(unused_imports, unused_variables, dead_code)]

use oximo_core::prelude::*;

fn main() {
    let model = Model::untyped("contract");
    variable!(model, x);
    variable!(model, b, Bin);
    indicator_constraint!(model, b == 1 => 0.0 <= x.as_dynamic() <= 1.0);
}
