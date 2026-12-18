use oximo::core::target::bundles::{AffineObjective, AffineRows};
use oximo::core::target::Target;
use oximo::prelude::*;
use oximo::solvers::{Clarabel, Highs};

fn knapsack_relaxation<T: Target + AffineRows + AffineObjective>(model: &Model<T>) {
    variable!(model, 0.0 <= a <= 1.0);
    variable!(model, 0.0 <= b <= 1.0);
    constraint!(model, weight, 3.0 * a + 2.0 * b <= 4.0);
    objective!(model, Max, 5.0 * a + 3.0 * b);
}

fn main() {
    let highs = Model::<Highs>::new("highs");
    knapsack_relaxation(&highs);
    let clarabel = Model::<Clarabel>::new("clarabel");
    knapsack_relaxation(&clarabel);
    let untyped = Model::untyped("untyped");
    knapsack_relaxation(&untyped);

    let x = Highs.solve(&highs, &HighsOptions::default()).unwrap().objective().unwrap();
    let y = Clarabel.solve(&clarabel, &ClarabelOptions::default()).unwrap().objective().unwrap();
    assert!((x - y).abs() < 1e-6);
}
