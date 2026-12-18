use oximo::prelude::*;
use oximo::solvers::Highs;

fn main() {
    let model = Model::<Highs>::new("cone");
    variable!(model, x);
    variable!(model, t >= 0.0);
    model.add_soc_constraint("cone", [x], t);
}
