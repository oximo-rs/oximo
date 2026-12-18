use oximo::prelude::*;
use oximo::solvers::Highs;

fn main() {
    let model = Model::<Highs>::new("qcp");
    variable!(model, x);
    constraint!(model, disk, x * x <= 4.0);
}
