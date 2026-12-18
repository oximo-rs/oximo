use oximo::prelude::*;
use oximo::solvers::{Clarabel, Highs};

fn main() {
    let model = Model::<(Highs, Clarabel)>::new("both");
    variable!(model, 0.0 <= x <= 4.0);
    variable!(model, 0.0 <= y <= 4.0);
    constraint!(model, cap, x + 2.0 * y <= 6.0);
    objective!(model, Max, x + y);

    let highs = Highs.solve(&model, &HighsOptions::default()).unwrap();
    let clarabel = Clarabel.solve(&model, &ClarabelOptions::default()).unwrap();
    assert!((highs.objective().unwrap() - clarabel.objective().unwrap()).abs() < 1e-6);

    // Persistent handles accept models typed for their backend.
    let mut resident = Highs.persistent();
    let warm = resident.solve(&model, &HighsOptions::default()).unwrap();
    assert!((warm.objective().unwrap() - highs.objective().unwrap()).abs() < 1e-9);

    // Untyped models are accepted everywhere.
    let untyped = model.into_untyped();
    Clarabel.solve(&untyped, &ClarabelOptions::default()).unwrap();
}
