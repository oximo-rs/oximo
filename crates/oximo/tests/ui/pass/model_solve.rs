use oximo::prelude::*;
use oximo::solvers::{Clarabel, Highs};

fn main() {
    let highs = Model::<Highs>::new("highs");
    variable!(highs, 0.0 <= x <= 2.0);
    objective!(highs, Max, x);
    let result = highs.solve(&HighsOptions::default()).unwrap();
    assert!((result.objective().unwrap() - 2.0).abs() < 1e-6);

    let clarabel = Model::<Clarabel>::new("clarabel");
    variable!(clarabel, 0.0 <= y <= 2.0);
    objective!(clarabel, Max, y);
    let result = clarabel.solve(&ClarabelOptions::default()).unwrap();
    assert!((result.objective().unwrap() - 2.0).abs() < 1e-6);
}
