use oximo::prelude::*;
use oximo::solvers::Highs;

fn main() {
    let model = Model::<Highs>::new("lp");
    let _ = model.solve(&ClarabelOptions::default());
}
