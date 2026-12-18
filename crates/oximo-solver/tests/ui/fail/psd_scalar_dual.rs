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
    let cone = psd_constraint!(model, SymmetricMatrix::from_upper_triangle(1, [x]));
    let _ = result.dual_of(cone);
}
