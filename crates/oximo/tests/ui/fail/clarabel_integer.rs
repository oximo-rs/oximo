use oximo::prelude::*;
use oximo::solvers::Clarabel;

fn main() {
    let model = Model::<Clarabel>::new("integer");
    variable!(model, 0.0 <= x <= 10.0, Int);
}
