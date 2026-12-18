use oximo::prelude::*;
use oximo::solvers::{Clarabel, Highs};

fn main() {
    let model = Model::<(Highs, Clarabel)>::new("both");
    variable!(model, 0.0 <= x <= 10.0, Int);
}
