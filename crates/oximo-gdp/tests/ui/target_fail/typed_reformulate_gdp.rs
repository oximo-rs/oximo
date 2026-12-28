use oximo_gdp::prelude::*;

oximo_solver::profile! {
    /// Binaries and affine inequalities, without equalities.
    struct NoEqualities;
    name = "no equalities";
    ScalarAffine in [LessThan, GreaterThan, Interval, ObjectiveSet] => native;
    SingleVariable in [Integer, Binary] => native;
    operators = all;
}

fn main() {
    let model = Model::<NoEqualities>::new("typed gdp");
    model.reformulate_gdp(BigM::default()).unwrap();
}
