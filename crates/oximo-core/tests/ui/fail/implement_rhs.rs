use oximo_core::prelude::*;
use oximo_core::{ConstantRhs, IntoRhs};
use oximo_expr::{Affine, Expr};

struct Forged;

impl<'a> IntoRhs<'a, Affine> for Forged {
    type Degree = Affine;
    type Kind = ConstantRhs;
    fn fold_rhs(self, lhs: Expr<'a, Affine>) -> (Expr<'a, Affine>, f64) {
        (lhs, 0.0)
    }
}

fn main() {
    let _ = Model::untyped("forged right-hand side");
}
