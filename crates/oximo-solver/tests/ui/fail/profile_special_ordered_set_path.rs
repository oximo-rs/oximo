oximo_solver::profile! {
    /// The `SpecialOrderedSet` pair is generated, whatever path spells it.
    #[derive(Debug)]
    pub struct PathSet;
    name = "path set";
    ScalarAffine in [LessThan, ObjectiveSet] => native;
    VariableVector in [oximo_core::SpecialOrderedSet] => native;
    operators = all;
}

fn main() {}
