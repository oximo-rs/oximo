use oximo_core::prelude::*;
use oximo_solver::{DualStatus, Solver, SolverError, SolverResult, snapshot};

oximo_solver::profile! {
    /// Scalar rows and objectives of every degree, with integer and binary variables.
    #[derive(Debug)]
    struct ScalarOnly;
    name = "scalar";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarNonlinear in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    SingleVariable in [Integer, Binary] => native;
    operators = all;
}

impl Solver for ScalarOnly {
    type Options = ();
    fn name(&self) -> &str {
        Self::NAME
    }
    fn profile(&self, _opts: &Self::Options) -> std::borrow::Cow<'_, oximo_solver::SolverProfile> {
        std::borrow::Cow::Borrowed(Self::static_profile())
    }
    fn solve_core(&mut self, _: &ModelCore, (): &()) -> Result<SolverResult, SolverError> {
        unreachable!()
    }
}

#[test]
fn psd_capability_is_independent_of_model_kind() {
    let m = Model::untyped("nonlinear and psd");
    variable!(m, x);
    psd_constraint!(m, SymmetricMatrix::from_upper_triangle(1, [x]));
    objective!(m, Min, x.exp());
    assert!(m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());
    assert!(!ScalarOnly.validate_model(&m, &()).is_supported());
    assert!(matches!(snapshot(&m), Err(SolverError::UnsupportedConstraint("PSD"))));
}

#[test]
fn psd_lowering_uses_live_parameters_and_rejects_nonfinite_entries() {
    let m = Model::untyped("rebind");
    variable!(m, x);
    param!(m, p = 2.0);
    let cone = psd_constraint!(m, positivity, SymmetricMatrix::from_upper_triangle(1, [p * x + p]));
    objective!(m, Min, x);
    for value in [2.0, 5.0] {
        m.set_param(p, value).unwrap();
        let prepared = oximo_solver::prepare::LoweringContext::new(&m).unwrap();
        let matrix = prepared.explicit_psd(&m.psd_constraints()[cone.index()]).unwrap();
        let entry = &matrix.upper_triangle()[0];
        assert_eq!(entry.constant, value);
        assert_eq!(entry.coeffs[0].1, value);
    }
    assert!(m.set_param(p, f64::INFINITY).is_err());
    m.set_param(p, f64::MAX).unwrap();
    let mut invalid = m.psd_constraints()[cone.index()].clone();
    invalid.matrix = SymmetricMatrix::from_upper_triangle(1, [(p * p * x).id()]);
    let prepared = oximo_solver::prepare::LoweringContext::new(&m).unwrap();
    let error = prepared.explicit_psd(&invalid).unwrap_err();
    assert!(error.to_string().contains("positivity"));
}

#[test]
fn matrix_readback_checks_ownership_missing_entries_and_dual_status() {
    let m = Model::untyped("source");
    symmetric_variable!(m, x[2]);
    let handle = psd_constraint!(m, &x);
    let foreign = Model::untyped("foreign");
    symmetric_variable!(foreign, y[2]);
    let foreign_handle = psd_constraint!(foreign, &y);
    let mut result = SolverResult::for_model(&m);
    assert!(result.value_of_matrix(&y).is_err());
    assert!(result.psd_dual_of(foreign_handle).is_err());
    assert!(result.value_of_matrix(&x).unwrap().is_none());
    result.add_solution([(x[(0, 0)].var_id().unwrap(), 1.0)].into_iter().collect(), None);
    assert!(result.value_of_matrix(&x).unwrap().is_none());
    result.solutions[0].primal = x
        .upper_triangle()
        .iter()
        .enumerate()
        .map(|(i, entry)| (entry.var_id().unwrap(), f64::from(u32::try_from(i).unwrap())))
        .collect();
    assert_eq!(result.value_of_matrix(&x).unwrap().unwrap().upper_triangle(), &[0.0, 1.0, 2.0]);
    result
        .psd_dual
        .insert(handle.psd_id(), SymmetricMatrix::from_upper_triangle(2, [1.0, -1.0, 1.0]));
    result.dual_status = DualStatus::FeasiblePoint;
    let result = oximo_solver::reconstruct::finalize_result(result, &m, 3);
    assert_eq!(result.psd_dual_of(handle).unwrap().unwrap()[(0, 1)], -1.0);
    let mut result = result;
    result.dual_status = DualStatus::NoSolution;
    let result = oximo_solver::reconstruct::finalize_result(result, &m, 3);
    assert!(result.psd_dual.is_empty());
}

#[test]
fn matrix_readback_distinguishes_saved_and_current_parameters_and_checks_all_owners() {
    let m = Model::untyped("readback");
    variable!(m, x);
    variable!(m, missing);
    param!(m, p = 2.0);
    let mut result = SolverResult::for_model(&m);
    result.add_solution([(x.var_id().unwrap(), 3.0)].into_iter().collect(), None);
    let point = result.best().unwrap();
    let matrix = SymmetricMatrix::from_upper_triangle(2, [p * x + 1.0, p * x, x.into()]);
    assert_eq!(point.value_of_matrix(&matrix).unwrap().unwrap().upper_triangle(), &[7.0, 6.0, 3.0]);
    m.set_param(p, 4.0).unwrap();
    assert_eq!(point.value_of_matrix(&matrix).unwrap().unwrap().upper_triangle(), &[7.0, 6.0, 3.0]);
    assert_eq!(
        point.value_of_matrix_with_current_parameters(&matrix).unwrap().unwrap().upper_triangle(),
        &[13.0, 12.0, 3.0]
    );
    let other = Model::untyped("other");
    variable!(other, foreign);
    let mixed = SymmetricMatrix::from_upper_triangle(2, [missing, x, foreign]);
    assert!(point.value_of_matrix(&mixed).is_err());
    assert!(point.value_of_matrix_with_current_parameters(&mixed).is_err());
    assert!(result.value_of_matrix(&mixed).is_err());
    assert!(result.value_of_matrix_with_current_parameters(&mixed).is_err());
    assert_eq!(
        result.value_of_matrix(&matrix).unwrap().unwrap().upper_triangle(),
        &[7.0, 6.0, 3.0]
    );
    assert_eq!(
        result.value_of_matrix_with_current_parameters(&matrix).unwrap().unwrap().upper_triangle(),
        &[13.0, 12.0, 3.0]
    );
    assert!(
        result
            .value_of_matrix(&SymmetricMatrix::from_upper_triangle(1, [missing]))
            .unwrap()
            .is_none()
    );
}
