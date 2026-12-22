use oximo::prelude::*;
use oximo::solvers::{Clarabel, Highs};

fn main() {
    let model = Model::<(Highs, Clarabel)>::new("both");
    let _ = model.persistent();
}
