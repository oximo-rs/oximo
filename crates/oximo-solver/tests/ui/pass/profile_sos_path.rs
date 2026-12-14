use oximo_core::prelude::*;

oximo_solver::profile! {
    /// SOS items spelled as paths are recognized like the bare names.
    #[derive(Debug)]
    pub struct PathSos;
    name = "path SOS";
    ScalarAffine in [LessThan, ObjectiveSet] => native;
    oximo_core::VariableVectorData in [oximo_core::Sos1] => native;
    VariableVector in [oximo_core::target::vocabulary::Sos2] => native;
    operators = all;
}

fn main() {
    // A runtime kind needs the generated `SpecialOrderedSet` pair.
    let m = Model::<PathSos>::new("typed");
    variable!(m, a);
    variable!(m, b);
    m.add_sos_constraint("pair", SosType::Sos2, [(a, 1.0), (b, 2.0)]);
    sos_constraint!(m, first, SOS1, [(a, 1.0), (b, 2.0)]);
}
