//! Row and cone forms available to a reformulation.

use oximo_core::target::CheckedTarget;
use oximo_core::{
    EqualTo, GreaterThan, LessThan, Nonlinear, Quadratic, RotatedSecondOrderCone,
    ScalarFunctionData, SecondOrderCone, SemanticType, VectorAffineData,
};

use super::GdpConeOutput;

/// The content-dependent forms a target or solver supports.
#[expect(clippy::struct_excessive_bools, reason = "independent capabilities")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowForms {
    /// Quadratic `<=` rows, for cones written algebraically.
    pub(crate) quadratic: bool,
    /// Nonlinear rows, for perspectives of quadratic rows.
    pub(crate) nonlinear: bool,
    /// Standard second-order cones.
    pub(crate) soc: bool,
    /// Rotated second-order cones.
    pub(crate) rotated: bool,
}

impl RowForms {
    /// Every form, for models without a compile-time target.
    pub(crate) const ALL: Self =
        Self { quadratic: true, nonlinear: true, soc: true, rotated: true };

    /// The forms `T` supports directly.
    pub(crate) fn of<T: CheckedTarget>() -> Self {
        Self::query(
            T::supports_directly,
            T::supports_directly(
                SemanticType::of::<VectorAffineData>(),
                SemanticType::of::<SecondOrderCone>(),
            ),
            T::supports_directly(
                SemanticType::of::<VectorAffineData>(),
                SemanticType::of::<RotatedSecondOrderCone>(),
            ),
        )
    }

    /// The forms with these cones and the scalar rows `supports` accepts.
    pub(crate) fn query(
        supports: impl Fn(SemanticType, SemanticType) -> bool,
        soc: bool,
        rotated: bool,
    ) -> Self {
        let nonlinear = SemanticType::of::<ScalarFunctionData<Nonlinear>>();
        Self {
            quadratic: supports(
                SemanticType::of::<ScalarFunctionData<Quadratic>>(),
                SemanticType::of::<LessThan>(),
            ),
            nonlinear: [
                SemanticType::of::<LessThan>(),
                SemanticType::of::<GreaterThan>(),
                SemanticType::of::<EqualTo>(),
            ]
            .into_iter()
            .all(|set| supports(nonlinear, set)),
            soc,
            rotated,
        }
    }

    /// The forms of a model's target that its solver also supports.
    pub(crate) fn narrowed(self, solver: Self) -> Self {
        let common = Self {
            quadratic: self.quadratic && solver.quadratic,
            nonlinear: self.nonlinear && solver.nonlinear,
            soc: self.soc && solver.soc,
            rotated: self.rotated && solver.rotated,
        };

        if common.quadratic || common.soc || common.rotated {
            common
        } else if self.quadratic {
            Self { quadratic: true, ..common }
        } else {
            Self { nonlinear: common.nonlinear, ..self }
        }
    }

    pub(crate) const fn cone_output(self, requested: GdpConeOutput) -> GdpConeOutput {
        let accepted = match requested {
            GdpConeOutput::Native => self.soc && self.rotated,
            GdpConeOutput::Standard => self.soc,
            GdpConeOutput::Rotated => self.rotated,
            GdpConeOutput::Algebraic => self.quadratic,
        };
        if accepted {
            return requested;
        }

        match (self.soc, self.rotated) {
            (true, true) => GdpConeOutput::Native,
            (true, false) => GdpConeOutput::Standard,
            (false, true) => GdpConeOutput::Rotated,
            (false, false) => GdpConeOutput::Algebraic,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn forms(quadratic: bool, soc: bool, rotated: bool) -> RowForms {
        RowForms { quadratic, nonlinear: false, soc, rotated }
    }

    #[test]
    fn cone_output_keeps_supported_requests() {
        use GdpConeOutput::{Algebraic, Native, Rotated, Standard};
        for requested in [Native, Standard, Rotated, Algebraic] {
            assert_eq!(RowForms::ALL.cone_output(requested), requested);
            assert_eq!(forms(true, false, false).cone_output(requested), Algebraic);
            assert_eq!(forms(false, true, false).cone_output(requested), Standard);
            assert_eq!(forms(false, false, true).cone_output(requested), Rotated);
        }
        assert_eq!(forms(true, true, false).cone_output(Native), Standard);
        assert_eq!(forms(true, true, false).cone_output(Algebraic), Algebraic);
        assert_eq!(forms(false, true, true).cone_output(Algebraic), Native);
    }

    #[test]
    fn narrowing_never_leaves_the_target() {
        let none = forms(false, false, false);
        assert_eq!(RowForms::ALL.narrowed(none), forms(true, false, false));
        assert_eq!(forms(false, true, false).narrowed(none), forms(false, true, false));
        assert_eq!(
            forms(false, true, false).narrowed(forms(true, false, true)),
            forms(false, true, false)
        );
        assert_eq!(RowForms::ALL.narrowed(forms(false, false, true)), forms(false, false, true));
        assert_eq!(none.narrowed(RowForms::ALL), none);
    }
}
