use oximo::prelude::*;
use oximo::solvers::{Clarabel, Highs};

fn main() {
    let model = Model::<Highs>::new("lp");
    {
        variable!(model, 0.0 <= x <= 1.0);
        objective!(model, Max, x);
    }
    let _ = Clarabel.solve(&model, &ClarabelOptions::default());
}
