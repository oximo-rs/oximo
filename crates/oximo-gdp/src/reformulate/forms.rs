//! Row and cone forms available to a reformulation.

use oximo_core::target::CheckedTarget;
use oximo_core::{
    EqualTo, GreaterThan, LessThan, Nonlinear, Quadratic, RotatedSecondOrderCone,
    ScalarFunctionData, SecondOrderCone, SemanticType, VectorAffineData,
};
use oximo_expr::ExprClass;

use super::GdpConeOutput;

/// The scalar sets one class of rows is supported in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SetSupport {
    pub(crate) le: bool,
    pub(crate) ge: bool,
    pub(crate) eq: bool,
}

impl SetSupport {
    const ALL: Self = Self { le: true, ge: true, eq: true };

    fn query(supports: impl Fn(SemanticType) -> bool) -> Self {
        Self {
            le: supports(SemanticType::of::<LessThan>()),
            ge: supports(SemanticType::of::<GreaterThan>()),
            eq: supports(SemanticType::of::<EqualTo>()),
        }
    }

    const fn and(self, other: Self) -> Self {
        Self { le: self.le && other.le, ge: self.ge && other.ge, eq: self.eq && other.eq }
    }

    /// Whether every side of `lower <= body <= upper` is supported.
    #[expect(clippy::float_cmp, reason = "only exactly equal bounds define an equality")]
    pub(crate) fn covers(self, lower: f64, upper: f64) -> bool {
        if lower == upper {
            self.eq
        } else {
            (self.ge || lower == f64::NEG_INFINITY) && (self.le || upper == f64::INFINITY)
        }
    }
}

/// The set of `lower <= body <= upper` in diagnostics.
#[expect(clippy::float_cmp, reason = "only exactly equal bounds define an equality")]
pub(crate) fn set_label(lower: f64, upper: f64) -> &'static str {
    if lower == upper {
        "="
    } else if lower == f64::NEG_INFINITY {
        "<="
    } else if upper == f64::INFINITY {
        ">="
    } else {
        "range"
    }
}

/// How a generated row with a quadratic or nonlinear body is declared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RowFunction {
    /// By its degree.
    Classified,
    /// As a nonlinear function, for a quadratic body where only nonlinear rows
    /// are supported.
    Nonlinear,
}

/// The sets supported for rows that are not affine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScalarRows {
    pub(crate) quadratic: SetSupport,
    pub(crate) nonlinear: SetSupport,
}

impl ScalarRows {
    const ALL: Self = Self { quadratic: SetSupport::ALL, nonlinear: SetSupport::ALL };

    const fn and(self, other: Self) -> Self {
        Self {
            quadratic: self.quadratic.and(other.quadratic),
            nonlinear: self.nonlinear.and(other.nonlinear),
        }
    }

    /// Whether quadratic `<=` rows can be written, possibly as nonlinear ones.
    const fn quadratic_le(self) -> bool {
        self.quadratic.le || self.nonlinear.le
    }

    fn function(self, class: ExprClass, lower: f64, upper: f64) -> Option<RowFunction> {
        match class {
            ExprClass::Linear => Some(RowFunction::Classified),
            ExprClass::Quadratic if self.quadratic.covers(lower, upper) => {
                Some(RowFunction::Classified)
            }
            ExprClass::Quadratic => {
                self.nonlinear.covers(lower, upper).then_some(RowFunction::Nonlinear)
            }
            ExprClass::Nonlinear => {
                self.nonlinear.covers(lower, upper).then_some(RowFunction::Classified)
            }
        }
    }
}

/// The content-dependent forms a target or solver supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowForms {
    /// The rows to choose from.
    pub(crate) rows: ScalarRows,
    /// The rows the model's target supports, a superset of [`Self::rows`].
    target: ScalarRows,
    /// Standard second-order cones.
    soc: bool,
    /// Rotated second-order cones.
    rotated: bool,
}

impl RowForms {
    /// Every form, for models without a compile-time target.
    pub(crate) const ALL: Self =
        Self { rows: ScalarRows::ALL, target: ScalarRows::ALL, soc: true, rotated: true };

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
        let sets = |function| SetSupport::query(|set| supports(function, set));
        let rows = ScalarRows {
            quadratic: sets(SemanticType::of::<ScalarFunctionData<Quadratic>>()),
            nonlinear: sets(SemanticType::of::<ScalarFunctionData<Nonlinear>>()),
        };

        Self { rows, target: rows, soc, rotated }
    }

    /// The forms of a model's target that its solver also supports.
    pub(crate) fn narrowed(self, solver: Self) -> Self {
        let rows = self.rows.and(solver.rows);
        let (soc, rotated) = (self.soc && solver.soc, self.rotated && solver.rotated);

        // Without a common form, cones keep one the target supports.
        if rows.quadratic_le() || soc || rotated || self.rows.quadratic_le() {
            Self { rows, target: self.target, soc, rotated }
        } else {
            Self { rows, ..self }
        }
    }

    /// How to declare a row `lower <= body <= upper` of this class, or `None` if
    /// the target does not support it.
    pub(crate) fn function(self, class: ExprClass, lower: f64, upper: f64) -> Option<RowFunction> {
        self.rows
            .function(class, lower, upper)
            .or_else(|| self.target.function(class, lower, upper))
    }

    /// Whether [`Self::function`] is [`RowFunction::Classified`] for every class.
    pub(crate) fn takes_every_class(self, lower: f64, upper: f64) -> bool {
        [ExprClass::Quadratic, ExprClass::Nonlinear]
            .into_iter()
            .all(|class| self.function(class, lower, upper) == Some(RowFunction::Classified))
    }

    /// Whether a cone written as `output`, a form chosen by
    /// [`Self::cone_output`], can replace the quadratic side
    /// `lower <= body <= upper`.
    pub(crate) fn writes_cone(self, output: GdpConeOutput, lower: f64, upper: f64) -> bool {
        output != GdpConeOutput::Algebraic
            || self.rows.quadratic_le()
            || (self.rows.function(ExprClass::Quadratic, lower, upper).is_none()
                && self.target.quadratic_le())
    }

    pub(crate) const fn cone_output(self, requested: GdpConeOutput) -> GdpConeOutput {
        let accepted = match requested {
            GdpConeOutput::Native => self.soc && self.rotated,
            GdpConeOutput::Standard => self.soc,
            GdpConeOutput::Rotated => self.rotated,
            GdpConeOutput::Algebraic => self.rows.quadratic.le,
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

    const NONE: SetSupport = SetSupport { le: false, ge: false, eq: false };
    const LE: SetSupport = SetSupport { le: true, ..NONE };

    const fn rows(quadratic: SetSupport, nonlinear: SetSupport) -> RowForms {
        let rows = ScalarRows { quadratic, nonlinear };
        RowForms { rows, target: rows, soc: false, rotated: false }
    }

    const fn forms(quadratic: bool, soc: bool, rotated: bool) -> RowForms {
        let quadratic = if quadratic { SetSupport::ALL } else { NONE };
        RowForms { soc, rotated, ..rows(quadratic, NONE) }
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
        let standard = forms(false, true, false);
        assert_eq!(standard.narrowed(none), standard);
        assert_eq!(standard.narrowed(forms(true, false, true)), standard);
        assert_eq!(none.narrowed(RowForms::ALL), none);

        let all = RowForms::ALL;
        assert_eq!(all.narrowed(none), RowForms { target: all.target, ..none });
        assert_eq!(all.narrowed(none).cone_output(GdpConeOutput::Native), GdpConeOutput::Algebraic);

        let rotated = forms(false, false, true);
        assert_eq!(all.narrowed(rotated), RowForms { target: all.target, ..rotated });
    }

    #[test]
    fn rows_are_supported_per_set() {
        use ExprClass::{Linear, Nonlinear, Quadratic};
        use RowFunction::Classified;
        let (inf, neg) = (f64::INFINITY, f64::NEG_INFINITY);

        let le = rows(LE, LE);
        for class in [Quadratic, Nonlinear] {
            assert_eq!(le.function(class, neg, 1.0), Some(Classified));
            assert_eq!(le.function(class, 1.0, inf), None);
            assert_eq!(le.function(class, 1.0, 1.0), None);
            assert_eq!(le.function(class, 0.0, 1.0), None);
        }
        assert_eq!(le.function(Linear, 1.0, 1.0), Some(Classified));
        assert!(le.takes_every_class(neg, 1.0) && !le.takes_every_class(1.0, inf));

        let nonlinear = rows(NONE, LE);
        assert_eq!(nonlinear.function(Quadratic, neg, 1.0), Some(RowFunction::Nonlinear));
        assert_eq!(nonlinear.function(Nonlinear, neg, 1.0), Some(Classified));

        let narrowed = RowForms::ALL.narrowed(nonlinear);
        assert_eq!(narrowed.function(Quadratic, neg, 1.0), Some(RowFunction::Nonlinear));
        assert_eq!(narrowed.function(Quadratic, 1.0, inf), Some(Classified));
    }

    #[test]
    fn labels_name_the_set_of_the_bounds() {
        assert_eq!(set_label(f64::NEG_INFINITY, 1.0), "<=");
        assert_eq!(set_label(1.0, f64::INFINITY), ">=");
        assert_eq!(set_label(1.0, 1.0), "=");
        assert_eq!(set_label(0.25, 1.0), "range");
    }

    #[test]
    fn algebraic_cones_need_upper_rows() {
        let ge = rows(SetSupport { ge: true, ..NONE }, NONE);
        let output = ge.cone_output(GdpConeOutput::Native);
        assert_eq!(output, GdpConeOutput::Algebraic);

        let inf = f64::INFINITY;
        assert!(!ge.writes_cone(output, 1.0, inf));
        assert!(rows(LE, NONE).writes_cone(output, 1.0, inf));
        assert!(rows(NONE, LE).writes_cone(output, 1.0, inf));
        assert!(forms(false, true, false).writes_cone(GdpConeOutput::Standard, 1.0, inf));

        let narrowed = RowForms::ALL.narrowed(ge);
        assert!(!narrowed.writes_cone(output, 1.0, inf));
        assert!(narrowed.writes_cone(output, -inf, 1.0), "neither form is common");
    }
}
