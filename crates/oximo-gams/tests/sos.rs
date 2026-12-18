use oximo_core::prelude::*;
use oximo_gams::Gams;
use oximo_solver::{RequirementSupport, Solver};

#[test]
fn gams_advertises_sos1_and_sos2_support() {
    let model = Model::untyped("gams_sos");
    objective!(model, Feasibility);
    variable!(model, x);
    variable!(model, y);
    sos_constraint!(model, choice, SOS1, [(x, 1.0), (y, 2.0)]);
    sos_constraint!(model, adjacent, SOS2, [(x, 1.0), (y, 2.0)]);

    let solver = Gams::new();
    let default = solver.profile(&oximo_gams::GamsOptions::default());
    for kind in [SosType::Sos1, SosType::Sos2] {
        assert!(matches!(default.sos_support(kind), RequirementSupport::Conditional(_)));
        assert!(!default.is_sos_confirmed(kind));
    }
    assert!(solver.validate_model(&model, &oximo_gams::GamsOptions::default()).is_supported());

    // A known SOS-capable sub-solver confirms it.
    let cplex = oximo_gams::GamsOptions::default()
        .solver(oximo_gams::GamsSolverConfig::Cplex(oximo_gams::GamsCplexOptions::default()));
    let selected = solver.profile(&cplex);
    assert!(selected.is_sos_confirmed(SosType::Sos1));
    assert!(selected.is_sos_confirmed(SosType::Sos2));
    assert!(solver.validate_model(&model, &cplex).is_confirmed());
}

#[test]
fn gams_accepts_a_reformulated_model_without_active_sos() {
    let model = Model::untyped("gams_reformulated_sos");
    variable!(model, 0.0 <= x <= 1.0);
    variable!(model, 0.0 <= y <= 1.0);
    objective!(model, Max, x + y);
    let choice = sos_constraint!(model, choice, SOS1, [x, y]);
    let transformed =
        choice.to_reformulated_model(&model, SosReformulationOptions::default()).unwrap();

    let solver = Gams::new();
    assert!(!transformed.has_active_sos_constraints());
    assert!(
        solver.validate_model(&transformed, &oximo_gams::GamsOptions::default()).is_supported()
    );
}
