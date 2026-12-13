use oximo_core::prelude::*;

// `Offset` does not fuse, so the body applies the source operators.
// The borrowed `Offset` temporary must live until its addition.
struct Offset<'a>(Expr<'a, Affine>);

impl<'a> std::ops::Add<Expr<'a, Quadratic>> for &Offset<'a> {
    type Output = Expr<'a, Quadratic>;
    fn add(self, quadratic: Expr<'a, Quadratic>) -> Expr<'a, Quadratic> {
        quadratic + &self.0
    }
}

fn main() {
    let m = Model::untyped("unfused temporaries");
    variable!(m, x);
    let _: Expr<'_, Quadratic> = sum!(m, &Offset(1.0 * x) + x * x for _i in 0..1);
    let _: Expr<'_, Quadratic> = sum!(m, &Offset(1.0 * x) + x * x - x for _i in 0..1);
}
