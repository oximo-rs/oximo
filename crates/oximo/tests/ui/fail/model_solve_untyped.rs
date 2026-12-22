use oximo::prelude::*;

fn main() {
    let model = Model::untyped("lp");
    let _ = model.solve(&HighsOptions::default());
}
