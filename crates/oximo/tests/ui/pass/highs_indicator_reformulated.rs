use oximo::prelude::*;
use oximo::solvers::Highs;

fn main() {
    let model = Model::<Highs>::new("indicator");
    variable!(model, 0.0 <= x <= 10.0);
    variable!(model, z, Bin);
    // Admitted at compile time through the declared explicit Big-M route.
    model.add_indicator_constraint("on", z, true, x.le(3.0));
    objective!(model, Max, x - z);

    // Still not solvable until the user reformulates explicitly.
    let error = Highs.solve(&model, &HighsOptions::default()).unwrap_err();
    assert!(error.to_string().contains("reformulate"), "{error}");

    // A reformulated copy keeps the target.
    let copy = model.to_reformulated_indicator_model(Default::default()).unwrap();
    let result = Highs.solve(&copy, &HighsOptions::default()).unwrap();
    assert!((result.objective().unwrap() - 10.0).abs() < 1e-6);

    // Or in place.
    model.reformulate_indicators(Default::default()).unwrap();
    let result = Highs.solve(&model, &HighsOptions::default()).unwrap();
    assert!((result.objective().unwrap() - 10.0).abs() < 1e-6);
}
