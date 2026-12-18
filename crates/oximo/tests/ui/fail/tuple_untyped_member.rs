use oximo::core::Untyped;
use oximo::prelude::*;
use oximo::solvers::{Clarabel, Highs};

fn main() {
    // An `Untyped` member adds no backend: the tuple still only targets HiGHS.
    let model = Model::<(Highs, Untyped)>::new("mixed");
    {
        variable!(model, 0.0 <= x <= 1.0);
        objective!(model, Max, x);
    }
    let _ = Clarabel.solve(&model, &ClarabelOptions::default());
}
