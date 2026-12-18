#![allow(unused_imports, unused_variables, dead_code)]

use oximo_core::prelude::*;
use oximo_solver::{
    AffineRowTranslator, PreparedConstraint, SolverResult, TranslationContext,
    TypedConstraintTranslator,
};

fn main() {
    let model = Model::untyped("contract");
    variable!(model, x);
    let result = SolverResult::for_model(&model);
    let row = constraint!(model, x <= 1.0).erase();
    let _ = result.dual_of(row);
}
