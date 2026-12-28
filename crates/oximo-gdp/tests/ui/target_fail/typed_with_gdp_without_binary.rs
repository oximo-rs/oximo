use std::borrow::Cow;

use oximo_gdp::prelude::*;
use oximo_solver::{Solver, SolverError, SolverProfile, SolverResult};

oximo_solver::profile! {
    /// Linear programs, without binaries.
    #[derive(Default)]
    struct LpOnly;
    name = "LP only";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    operators = all;
}

impl Solver for LpOnly {
    type Options = ();

    fn name(&self) -> &str {
        "LP only"
    }

    fn profile(&self, (): &()) -> Cow<'_, SolverProfile> {
        Cow::Borrowed(Self::static_profile())
    }

    fn solve_core(&mut self, _: &ModelCore, (): &()) -> Result<SolverResult, SolverError> {
        Ok(SolverResult::default())
    }
}

fn main() {
    let model = Model::<LpOnly>::new("no binaries");
    let _ = LpOnly.with_gdp(BigM::default()).solve(&model, &());
}
