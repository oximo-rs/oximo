use oximo::prelude::*;
use oximo::solvers::Clarabel;

fn main() {
    // Clarabel has no binaries, so the Big-M route is not available either.
    let model = Model::<Clarabel>::new("indicator");
    variable!(model, 0.0 <= x <= 10.0);
    variable!(model, 0.0 <= z <= 1.0);
    model.add_indicator_constraint("on", z, true, x.le(3.0));
}
