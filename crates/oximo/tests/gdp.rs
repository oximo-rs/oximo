#![cfg(all(feature = "gdp", any(feature = "io", feature = "highs", feature = "scip")))]
use oximo::prelude::*;

#[cfg(feature = "io")]
#[test]
fn exports_point_to_the_cone_output_only_for_generated_cones() {
    use oximo::gdp::GdpConeOutput;
    use oximo::io::IoError;

    let write_all = |model: &Model| {
        let mut bytes = Vec::new();
        [
            oximo::io::write_nl(model, &mut bytes).err(),
            oximo::io::write_lp(model, &mut bytes).err(),
            oximo::io::write_mps(model, &mut bytes).err(),
        ]
    };

    let model = Model::untyped("source cone");
    variable!(model, flow);
    variable!(model, 0.0 <= bound <= 2.0);
    model.add_soc_constraint("cone", [flow], bound);
    objective!(model, Min, bound);
    for error in write_all(&model) {
        let error = error.expect("cones are rejected");
        assert!(matches!(error, IoError::Conic), "{error:?}");
        assert!(!error.to_string().contains("GdpConeOutput"));
    }

    for output in [GdpConeOutput::Native, GdpConeOutput::Algebraic] {
        let model = Model::untyped("generated cone");
        variable!(model, -2.0 <= flow <= 2.0);
        variable!(model, -2.0 <= height <= 2.0);
        boolean_variable!(model, inside);
        boolean_variable!(model, outside);
        disjunct_constraint!(model, inside, flow * flow + height * height <= 1.0);
        disjunct_constraint!(model, outside, flow >= 1.5);
        disjunction!(model, [inside, outside]);
        objective!(model, Min, flow + height);
        model
            .reformulate_gdp(GdpReformulationOptions::new(Hull::default()).with_cone_output(output))
            .unwrap();

        for error in write_all(&model) {
            if output == GdpConeOutput::Algebraic {
                assert!(error.is_none(), "{error:?}");
                continue;
            }
            let error = error.expect("generated cones are rejected");
            assert!(matches!(error, IoError::GeneratedConic), "{error:?}");
            assert!(error.to_string().contains("GdpConeOutput::Algebraic"));
        }
    }
}

#[test]
fn exports_reject_unresolved_gdp_before_writing() {
    #[cfg(feature = "io")]
    {
        let m = Model::untyped("export GDP");
        boolean_variable!(m, y);
        logical_constraint!(m, y);
        objective!(m, Feasibility);
        let mut bytes = Vec::new();
        assert!(matches!(
            oximo::io::write_lp(&m, &mut bytes),
            Err(oximo::io::IoError::UnreformulatedGdp)
        ));
        assert_eq!(bytes, [] as [u8; 0]);
        assert!(matches!(
            oximo::io::write_mps(&m, &mut bytes),
            Err(oximo::io::IoError::UnreformulatedGdp)
        ));
        assert_eq!(bytes, [] as [u8; 0]);
        assert!(matches!(
            oximo::io::write_nl(&m, &mut bytes),
            Err(oximo::io::IoError::UnreformulatedGdp)
        ));
        assert_eq!(bytes, [] as [u8; 0]);
        m.reformulate_gdp(GdpReformulationOptions::default()).unwrap();
        oximo::io::write_lp(&m, &mut bytes).unwrap();
        assert_ne!(bytes, [] as [u8; 0]);
    }
}

#[cfg(feature = "highs")]
#[test]
fn solve_time_reformulation_preserves_handles_and_applies_overrides() {
    use oximo::{GdpSolveError, HighsOptions, solvers::Highs};

    let model = Model::untyped("solve-time choices");
    variable!(model, x);
    boolean_variable!(model, active[i in 0..3]);
    boolean_variable!(model, spare[i in 0..3]);
    let limits = [3.0, 2.0, 4.0];
    disjunct_constraint!(model, active[i], limit[i in 0..3], x <= limits[i]);
    let choice_a = disjunction!(model, [active[0], spare[0]]);
    let choice_b = disjunction!(model, [active[1], spare[1]]);
    disjunction!(model, [active[2], spare[2]]);
    logical_constraint!(model, logical_and(active.values()));
    objective!(model, Max, x);

    let gdp = GdpReformulationOptions::new(BigM::default().with_fallback_big_m(100.0))
        .with_method(choice_a, BigM::default().with_fallback_big_m(20.0))
        .with_method(choice_b, BigM::default().with_fallback_big_m(30.0));
    let result = Highs.with_gdp(gdp).solve(&model, &HighsOptions::default()).unwrap();

    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((result.value_of(x).unwrap().unwrap() - 2.0).abs() < 1e-7);
    for indicator in active.values() {
        assert_eq!(result.boolean_value_of(indicator).unwrap(), Some(true));
        assert_eq!(result.best().unwrap().boolean_value_of(indicator).unwrap(), Some(true));
    }
    for indicator in spare.values() {
        assert_eq!(result.boolean_value_of(indicator).unwrap(), Some(false));
    }
    assert!(!model.has_unreformulated_gdp());
    let history = model.gdp_reformulations();
    for (row, expected) in history[0].rows.iter().zip([20.0, 30.0, 100.0]) {
        assert_eq!(row.upper_m.unwrap().value, expected);
    }

    let nonlinear = Model::untyped("unsupported backend");
    variable!(nonlinear, 0.0 <= z <= 3.0);
    let branch = disjunct!(nonlinear, |d| {
        constraint!(d, z.exp() <= 4.0);
    });
    disjunction!(nonlinear, [branch]);
    objective!(nonlinear, Max, z);
    assert!(matches!(
        Highs.with_gdp(BigM::default()).solve(&nonlinear, &HighsOptions::default()),
        Err(GdpSolveError::Solver(_))
    ));
    assert!(!nonlinear.has_unreformulated_gdp());
}

#[cfg(feature = "highs")]
#[test]
fn linear_gdp_matches_enumerated_branch_optimum_and_persistent_rejects_new_logic() {
    use oximo::{HighsOptions, solvers::Highs};
    let model = Model::untyped("GDP MILP");
    variable!(model,0.0<=x<=10.0);
    variable!(model,0.0<=z<=10.0);
    let a = disjunct!(model, a, |d| {
        constraint!(d, x <= 2.0);
        constraint!(d, z <= 8.0);
    });
    let b = disjunct!(model, b, |d| {
        constraint!(d, x <= 7.0);
        constraint!(d, z <= 1.0);
    });
    disjunction!(model, [a, b]);
    objective!(model, Max, 3.0 * x + z);

    assert!(!Highs.validate_model(&model, &HighsOptions::default()).is_supported());
    assert!(Highs.solve(&model, &HighsOptions::default()).is_err());
    let mut best = f64::NEG_INFINITY;
    for (x_bound, z_bound) in [(2.0, 8.0), (7.0, 1.0)] {
        let branch = Model::untyped("branch");
        variable!(branch,0.0<=x<=x_bound);
        variable!(branch,0.0<=z<=z_bound);
        objective!(branch, Max, 3.0 * x + z);
        best =
            best.max(Highs.solve(&branch, &HighsOptions::default()).unwrap().objective().unwrap());
    }

    model.reformulate_gdp(GdpReformulationOptions::default()).unwrap();
    let result = Highs.solve(&model, &HighsOptions::default()).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    assert!((result.objective().unwrap() - best).abs() < 1e-7);
    assert_eq!(result.boolean_value_of(a).unwrap(), Some(false));
    assert_eq!(result.boolean_value_of(b).unwrap(), Some(true));
    let mut persistent = Highs.persistent();
    persistent.solve(&model, &HighsOptions::default()).unwrap();
    logical_constraint!(model, !b);
    assert!(persistent.solve(&model, &HighsOptions::default()).is_err());
    model.reformulate_gdp(GdpReformulationOptions::default()).unwrap();
    let result = persistent.solve(&model, &HighsOptions::default()).unwrap();
    assert!((result.objective().unwrap() - 14.0).abs() < 1e-7);
}

#[cfg(feature = "highs")]
#[test]
fn direct_cardinality_with_repeated_terms_solves_correctly() {
    use oximo::{HighsOptions, solvers::Highs};
    for cancel in [false, true] {
        let model = Model::untyped("compact cardinality");
        boolean_variable!(model, a);
        boolean_variable!(model, b);
        if cancel {
            logical_constraint!(model, exactly(1, [LogicalExpr::from(a), !a, b.into()]));
        } else {
            logical_constraint!(model, exactly(1, [a, a, b]));
        }
        objective!(model, Max, 2.0 * a.binary() + b.binary());
        let report = model.reformulate_gdp(GdpReformulationOptions::default()).unwrap();
        assert_eq!(report.variables, []);
        assert_eq!(report.logical_constraints[0].constraints.len(), 1);
        let result = Highs.solve(&model, &HighsOptions::default()).unwrap();
        assert_eq!(result.termination, TerminationStatus::Optimal);
        let expected = if cancel { 2.0 } else { 1.0 };
        assert!((result.objective().unwrap() - expected).abs() < 1e-7);
    }
}

#[cfg(feature = "scip")]
#[test]
fn nonlinear_gdp_matches_enumerated_branch_models() {
    use oximo::{ScipOptions, solvers::Scip};
    let m = Model::untyped("GDP MINLP");
    variable!(m,0.0<=x<=3.0);
    let a = disjunct!(m, a, |d| {
        constraint!(d, x.exp() <= 2.0);
    });
    let b = disjunct!(m, b, |d| {
        constraint!(d, x.exp() <= 4.0);
    });
    disjunction!(m, [a, b]);
    objective!(m, Max, x);
    m.reformulate_gdp(GdpReformulationOptions::default()).unwrap();
    let result = Scip::default().solve(&m, &ScipOptions::default()).unwrap();
    assert_eq!(result.termination, TerminationStatus::Optimal);
    let mut best = f64::NEG_INFINITY;
    for bound in [2.0, 4.0] {
        let branch = Model::untyped("nonlinear branch");
        variable!(branch,0.0<=x<=3.0);
        constraint!(branch, x.exp() <= bound);
        objective!(branch, Max, x);
        best = best.max(
            Scip::default().solve(&branch, &ScipOptions::default()).unwrap().objective().unwrap(),
        );
    }
    assert!((result.objective().unwrap() - best).abs() < 1e-5);
    assert!((best - 4.0_f64.ln()).abs() < 1e-5);
    assert_eq!(result.boolean_value_of(a).unwrap(), Some(false));
    assert_eq!(result.boolean_value_of(b).unwrap(), Some(true));
}

#[cfg(feature = "highs")]
#[test]
fn global_bound_tightening_strengthens_lp_relaxation_without_changing_milp_optimum() {
    use oximo::{HighsOptions, solvers::Highs};
    for tighten in [false, true] {
        let model = Model::untyped("GDP global cap");
        variable!(model, 0.0 <= x <= 1000.0);
        constraint!(model, x <= 10.0);
        boolean_variable!(model, active);
        disjunct_constraint!(model, active, x <= 2.0);
        objective!(model, Max, x + 10.0 * active.binary());
        let report = model
            .reformulate_gdp(GdpReformulationOptions::default().with_bound_tightening(tighten))
            .unwrap();
        let m = report.rows[0].upper_m.unwrap().value;
        let integer = Highs.solve(&model, &HighsOptions::default()).unwrap();
        assert_eq!(integer.termination, TerminationStatus::Optimal);
        assert!((integer.objective().unwrap() - 12.0).abs() < 1e-7);

        let relaxation = Model::untyped("GDP LP relaxation");
        variable!(relaxation, 0.0 <= flow <= 1000.0);
        variable!(relaxation, 0.0 <= selection <= 1.0);
        constraint!(relaxation, flow <= 10.0);
        constraint!(relaxation, flow + m * selection <= 2.0 + m);
        objective!(relaxation, Max, flow + 10.0 * selection);
        let result = Highs.solve(&relaxation, &HighsOptions::default()).unwrap();
        let expected = if tighten { 12.0 } else { 20.0 - 80.0 / 998.0 };
        assert_eq!(result.termination, TerminationStatus::Optimal);
        assert!((result.objective().unwrap() - expected).abs() < 1e-7);
    }
}

#[cfg(feature = "highs")]
#[test]
fn hierarchical_big_m_strengthens_the_lp_and_preserves_the_milp_optimum() {
    use oximo::{HighsOptions, solvers::Highs};
    for enabled in [false, true] {
        let model = Model::untyped("hierarchical Big-M");
        variable!(model, 0.0 <= x <= 10.0);
        boolean_variable!(model, parent);
        boolean_variable!(model, other);
        boolean_variable!(model, child);
        boolean_variable!(model, sibling);
        disjunct_constraint!(model, parent, x <= 4.0);
        disjunct_constraint!(model, child, x <= 1.0);
        disjunct_constraint!(model, sibling, x <= 2.0);
        disjunction!(model, [parent, other]);
        disjunction!(model, [child, sibling], parent = parent);
        // This reward exposes a fractional optimum in the original formulation.
        objective!(model, Max, x + 7.0 * parent.binary());
        model.reformulate_gdp(BigM::default().with_hierarchical_tightening(enabled)).unwrap();
        let integer = Highs.solve(&model, &HighsOptions::default()).unwrap();
        assert_eq!(integer.termination, TerminationStatus::Optimal);
        assert!((integer.objective().unwrap() - 10.0).abs() < 1e-7);

        // Copy the actual generated rows, replacing all variables with continuous
        // ones. This exercises the emitted coefficients rather than rebuilding M rows.
        let relaxation = Model::untyped("hierarchical LP relaxation");
        let variables: Vec<_> = model
            .resolved_variables()
            .iter()
            .map(|v| relaxation.__var(v.name.clone()).bounds(v.lb, v.ub).build())
            .collect();
        let arena = model.arena();
        for row in model.constraints().algebraic() {
            let terms = oximo::expr::extract_linear(&arena, row.lhs).unwrap();
            let body = terms
                .coeffs
                .iter()
                .fold(0.0 * variables[0] + terms.constant, |body, &(variable, coefficient)| {
                    body + coefficient * variables[variable.index()]
                });
            constraint!(relaxation, row.lower <= body <= row.upper);
        }
        objective!(relaxation, Max, variables[0] + 7.0 * variables[1]);
        let relaxed = Highs.solve(&relaxation, &HighsOptions::default()).unwrap();
        assert_eq!(relaxed.termination, TerminationStatus::Optimal);
        let expected = if enabled { 10.0 } else { 11.0 };
        assert!((relaxed.objective().unwrap() - expected).abs() < 1e-7);
    }
}

#[cfg(feature = "highs")]
#[test]
fn ill_scaled_big_m_is_rejected_and_tighter_bounds_preserve_the_active_optimum() {
    use oximo::{HighsOptions, solvers::Highs};
    for upper in [false, true] {
        let model = Model::untyped("small active bound");
        variable!(model, -1e14 <= x <= 1e14);
        boolean_variable!(model, active);
        logical_constraint!(model, active);
        if upper {
            disjunct_constraint!(model, active, x <= 0.001);
            objective!(model, Max, x);
        } else {
            disjunct_constraint!(model, active, x >= -0.001);
            objective!(model, Min, x);
        }
        assert!(matches!(
            model.reformulate_gdp(GdpReformulationOptions::default()),
            Err(GdpError::PrecisionLoss { .. })
        ));
        assert_eq!(model.num_constraints(), 0);
        assert!(model.has_unreformulated_gdp());

        constraint!(model, -1.0 <= x <= 1.0);
        model.reformulate_gdp(GdpReformulationOptions::default()).unwrap();
        let result = Highs.solve(&model, &HighsOptions::default()).unwrap();
        assert_eq!(result.termination, TerminationStatus::Optimal);
        let expected = if upper { 0.001 } else { -0.001 };
        assert!((result.objective().unwrap() - expected).abs() < 1e-9);
    }
}

#[cfg(feature = "highs")]
#[test]
fn sos_then_hull_solve_preserves_original_values_without_leaking_auxiliaries() {
    use oximo::{HighsOptions, solvers::Highs};
    let model = Model::untyped("SOS and Hull source values");

    variable!(model, 0.0 <= x <= 4.0);
    variable!(model, 0.0 <= y <= 4.0);
    model.add_sos_constraint("choice", SosType::Sos1, [(x, 1.0), (y, 2.0)]);
    let sos = model.reformulate_sos(SosReformulationOptions::default()).unwrap();
    variable!(model, later, lb = 1.0, ub = 1.0);
    boolean_variable!(model, left);
    boolean_variable!(model, right);
    disjunct_constraint!(model, left, x + y <= 3.0);
    disjunct_constraint!(model, right, x + y <= 2.0);
    disjunction!(model, [left, right]);
    objective!(model, Max, x + y + later);

    let mut solver = Highs.with_gdp(Hull::default());
    for _ in 0..2 {
        let result = solver.solve(&model, &HighsOptions::default()).unwrap();
        assert_eq!(result.termination, oximo::TerminationStatus::Optimal);
        assert!((result.objective().unwrap() - 4.0).abs() < 1e-6);
        assert!((result.value_of(x + y).unwrap().unwrap() - 3.0).abs() < 1e-6);
        assert_eq!(result.primal().unwrap().len(), 5);

        for id in &sos[0].variables {
            assert!(result.value(id.raw_id()).is_none());
        }
    }
}

#[cfg(feature = "highs")]
macro_rules! unit_selection {
    ($model:ident, $flow:ident, $large:ident, $penalty:ident) => {
        param!($model, $penalty = 2.0);
        variable!($model, 0.0 <= $flow <= 10.0);
        variable!($model, 0.0 <= used <= 1.0);
        let small = disjunct!($model, small, |d| {
            constraint!(d, $flow <= 3.0);
            constraint!(d, used == 0.0);
        });
        let $large = disjunct!($model, large, |d| {
            constraint!(d, 5.0 <= $flow <= 8.0);
            constraint!(d, used == 1.0);
        });
        disjunction!($model, [small, $large]);
        objective!($model, Max, $flow - $penalty * used);
    };
}

#[cfg(feature = "highs")]
#[test]
fn typed_model_with_gdp_matches_the_untyped_solve() {
    use oximo::{GdpMethod, HighsOptions, solvers::Highs};

    let opts = HighsOptions::default();
    for method in [GdpMethod::from(BigM::default()), GdpMethod::from(Hull::default())] {
        let typed = Model::<Highs>::new("typed units");
        unit_selection!(typed, flow, large, penalty);
        let direct = typed.with_gdp(method).solve(&opts).unwrap();
        assert!((direct.objective().unwrap() - 6.0).abs() < 1e-6);
        assert!((direct.value_of(flow).unwrap().unwrap() - 8.0).abs() < 1e-6);
        assert_eq!(direct.boolean_value_of(large).unwrap(), Some(true));

        let typed = Model::<Highs>::new("typed units through the solver");
        unit_selection!(typed, flow, large, penalty);
        let through_solver = Highs.with_gdp(method).solve(&typed, &opts).unwrap();
        assert!((through_solver.value_of(flow).unwrap().unwrap() - 8.0).abs() < 1e-6);
        assert_eq!(through_solver.boolean_value_of(large).unwrap(), Some(true));

        let untyped = Model::untyped("untyped units");
        unit_selection!(untyped, flow, large, penalty);
        let result = Highs.with_gdp(method).solve(&untyped, &opts).unwrap();
        assert!((result.objective().unwrap() - 6.0).abs() < 1e-6);
        assert!((result.value_of(flow).unwrap().unwrap() - 8.0).abs() < 1e-6);
        assert_eq!(result.boolean_value_of(large).unwrap(), Some(true));
        assert_eq!(direct.primal().unwrap().len(), result.primal().unwrap().len());
    }
}

#[cfg(feature = "highs")]
#[test]
fn persistent_model_with_gdp_matches_cold_solves_across_a_parameter_change() {
    use oximo::{HighsOptions, solvers::Highs};

    let opts = HighsOptions::default();
    let model = Model::<Highs>::new("resident units");
    unit_selection!(model, flow, large, penalty);
    let mut resident = model.persistent().with_gdp(BigM::default());

    for (value, objective, selected) in [(2.0, 6.0, true), (7.0, 3.0, false), (1.0, 7.0, true)] {
        penalty.set_param_value(value).unwrap();
        let warm = resident.solve(&opts).unwrap();
        let cold = model.with_gdp(BigM::default()).solve(&opts).unwrap();
        for result in [warm, cold] {
            assert!((result.objective().unwrap() - objective).abs() < 1e-6);
            assert_eq!(result.boolean_value_of(large).unwrap(), Some(selected));
        }
    }
    assert_eq!(model.gdp_reformulations().len(), 1);

    resident.solver_mut().inner_mut().reset();
    assert!(format!("{:?}", resident.solver().inner()).contains("resident: false"));

    let rebuilt = resident.solve(&opts).unwrap();
    assert!((rebuilt.objective().unwrap() - 7.0).abs() < 1e-6);
    assert!(format!("{:?}", resident.solver().inner()).contains("resident: true"));

    let handle = resident.into_solver().into_inner();
    let mut rebound = PersistentModel::new(&model, handle).with_gdp(BigM::default());
    assert!(format!("{:?}", rebound.solver().inner()).contains("resident: true"));
    assert!((rebound.solve(&opts).unwrap().objective().unwrap() - 7.0).abs() < 1e-6);
}
