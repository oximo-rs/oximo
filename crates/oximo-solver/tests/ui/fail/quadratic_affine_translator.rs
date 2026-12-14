use oximo_core::prelude::*;
use oximo_solver::{AffineRowTranslator, TranslationContext};
fn main() {
    let m = Model::untyped("typed translation");
    variable!(m, x);
    let quadratic = Function::semantic_data(&x.square().into_function());
    TranslationContext::new(&m)
        .unwrap()
        .bind(&quadratic, &LessThan(1.0))
        .unwrap()
        .translate(&AffineRowTranslator)
        .unwrap();
}
