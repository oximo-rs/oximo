use oximo_core::prelude::*;
use oximo_cuopt::{Cuopt, CuoptOptions};
use oximo_solver::Solver;

fn is_supported(model: &Model) -> bool {
    Cuopt.validate_model(model, &CuoptOptions::default()).is_supported()
}

#[test]
fn accepts_linear_models_with_continuous_integer_and_binary_variables() {
    let model = Model::untyped("milp");
    variable!(model, x >= 0.0);
    variable!(model, 0.0 <= n <= 10.0, Int);
    variable!(model, b, Bin);
    constraint!(model, less, x + n <= 4.0);
    constraint!(model, greater, x - b >= 0.0);
    constraint!(model, equal, x + b == 1.0);
    constraint!(model, interval, 1.0 <= x + n <= 3.0);
    objective!(model, Max, 2.0 * x + n + b + 1.0);
    assert!(is_supported(&model));
}
