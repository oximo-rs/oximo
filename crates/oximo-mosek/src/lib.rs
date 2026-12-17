#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod options;
mod persistent;
mod translate;

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
pub use translate::benchmark_support;

pub use options::MosekOptions;
pub use persistent::MosekPersistent;
pub use translate::solve;

use oximo_core::ModelCore;
use oximo_core::ModelSignature;
use oximo_solver::{PersistentSolver, Solver, SolverError, SolverProfile, SolverResult};
use std::borrow::Cow;

oximo_solver::profile! {
    /// MOSEK solver backend.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct Mosek;

    name = "MOSEK";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    VectorAffine in [SecondOrderCone, RotatedSecondOrderCone] => native;
    SymmetricAffine in [PositiveSemidefiniteCone] => native;
    SingleVariable in [Integer, Binary] => native;
    Indicator in [IndicatorSet] => native;
    VariableVector in [Sos1, Sos2] => after(SosBinary);
    operators = all;
    reject(
        |f| psd_conflict(f.signature),
        "MOSEK PSD models require continuous variables, an affine objective, affine or conic rows, and no indicators"
    );
}

/// PSD cones only in continuous models with an affine objective, affine or
/// conic rows, and no indicators. MOSEK rejects semidefinite variables next to
/// quadratic terms with error 1501 ("The problem contains both conic and
/// nonlinear constraints"); the translation emits a PSD cone as semidefinite
/// variables and quadratic rows and objectives as quadratic terms.
pub(crate) fn psd_conflict(signature: ModelSignature) -> bool {
    signature.has_psd()
        && (signature.has_discrete_variables()
            || signature.has_quadratic_rows()
            || signature.has_nonlinear()
            || signature.has_indicators()
            || signature.objective_class() != oximo_solver::ExprClass::Linear)
}

impl Solver for Mosek {
    type Options = MosekOptions;

    fn profile(&self, _opts: &Self::Options) -> Cow<'_, SolverProfile> {
        Cow::Borrowed(Self::static_profile())
    }

    fn name(&self) -> &str {
        Self::NAME
    }

    fn solve_core(
        &mut self,
        model: &ModelCore,
        opts: &MosekOptions,
    ) -> Result<SolverResult, SolverError> {
        translate::solve(model, opts)
    }
}

/// A model typed for [`Mosek`] may be solved by its persistent handle.
impl oximo_core::target::SolverHandle for MosekPersistent {
    type Base = Mosek;
}

impl PersistentSolver for Mosek {
    type Handle = MosekPersistent;

    fn persistent(&self) -> MosekPersistent {
        MosekPersistent::new()
    }
}

#[cfg(test)]
mod tests {

    use oximo_core::prelude::*;

    use super::*;

    fn assert_support(model: &Model, expected: bool) {
        assert_eq!(Mosek.validate_model(model, &MosekOptions::default()).is_supported(), expected);
        assert_eq!(
            MosekPersistent::new().validate_model(model, &MosekOptions::default()).is_supported(),
            expected
        );
    }

    #[test]
    fn shared_checks_accept_indicators_and_reject_sos() {
        let model = Model::untyped("shared capabilities");
        variable!(model, x);
        variable!(model, y, Bin);
        objective!(model, Min, x);
        assert_support(&model, true);
        model.add_indicator_constraint("conditional", y, true, x.le(1.0));
        assert_support(&model, true);
        model.add_sos_constraint("choice", SosType::Sos1, [(x, 1.0), (y, 2.0)]);
        assert_support(&model, false);
    }

    #[test]
    #[expect(clippy::many_single_char_names, reason = "algebraic variable names")]
    fn backend_hook_preserves_psd_restrictions() {
        let linear = Model::untyped("linear SDP");
        variable!(linear, x);
        psd_constraint!(linear, SymmetricMatrix::from_upper_triangle(1, [x]));
        objective!(linear, Min, x);
        assert_support(&linear, true);
        variable!(linear, y, Bin);
        linear.add_indicator_constraint("conditional", y, true, x.le(1.0));
        assert_support(&linear, false);

        let quadratic = Model::untyped("quadratic SDP");
        variable!(quadratic, z);
        psd_constraint!(quadratic, SymmetricMatrix::from_upper_triangle(1, [z]));
        objective!(quadratic, Min, z.square());
        assert!(quadratic.signature().has_psd());
        assert!(!quadratic.signature().has_quadratic_rows());
        assert!(!quadratic.signature().has_nonlinear());
        assert!(!quadratic.signature().has_discrete_variables());
        assert_support(&quadratic, false);

        // MOSEK error 1501: semidefinite variables with quadratic rows.
        let rows = Model::untyped("PSD with a quadratic row");
        variable!(rows, u);
        variable!(rows, v);
        psd_constraint!(rows, SymmetricMatrix::from_upper_triangle(1, [u]));
        constraint!(rows, disk, u * u + v * v <= 1.0);
        objective!(rows, Min, u);
        assert_support(&rows, false);
    }
}
