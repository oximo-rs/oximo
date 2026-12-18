use oximo::prelude::*;
use oximo::solvers::{Clarabel, Highs};

fn main() {
    // A model built untyped (as a file reader returns it) is checked once
    // against the profile and becomes typed.
    let lp = Model::untyped("lp");
    {
        variable!(lp, 0.0 <= x <= 2.0);
        constraint!(lp, cap, x <= 1.5);
        objective!(lp, Max, x);
    }
    let lp: Model<Highs> = lp.retarget::<Highs>().unwrap();
    let result = Highs.solve(&lp, &HighsOptions::default()).unwrap();
    assert!((result.objective().unwrap() - 1.5).abs() < 1e-6);

    // A failed retarget hands the model back with the report.
    let mip = Model::untyped("mip");
    {
        variable!(mip, 0.0 <= y <= 2.0, Int);
        objective!(mip, Max, y);
    }
    let error = mip.retarget::<Clarabel>().unwrap_err();
    assert!(!error.report().errors.is_empty());
    let mip = error.into_model();

    // Typed SOS: admitted through the explicit SOS-to-binary route.
    let sos = Model::<Highs>::new("sos");
    {
        variable!(sos, 0.0 <= a <= 1.0);
        variable!(sos, 0.0 <= b <= 1.0);
        sos.add_sos_constraint("one", Sos1, [(a, 1.0), (b, 2.0)]);
        objective!(sos, Max, a + b);
    }
    sos.reformulate_sos(Default::default()).unwrap();
    let result = Highs.solve(&sos, &HighsOptions::default()).unwrap();
    assert!((result.objective().unwrap() - 1.0).abs() < 1e-6);
    drop(mip);
}
