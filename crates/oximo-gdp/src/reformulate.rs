//! Plan first, then append solver-independent algebraic rows.

use oximo_core::gdp::{
    BooleanId, BoundSide, DisjunctConstraintHandle, DisjunctSocConstraintHandle, DisjunctionHandle,
    DisjunctionId, GdpPlanningStatistics, GdpRangeHandles, GdpReformulationReport,
};
use oximo_core::target::reformulations::GdpReformulation;
use oximo_core::target::{CanApply, CheckedTarget};
use oximo_core::{Expr, Model, ModelCore, ModelId, ReformulatedModel, Target, VarId};
use rustc_hash::FxHashMap;
use smol_str::SmolStr;
use thiserror::Error;

mod big_m;
mod forms;
mod hull;
mod logic;
mod plan;

pub(crate) use forms::{RowForms, RowFunction, set_label};
use plan::PlanBuilder;

/// Asserted relaxation amounts by source ID.
#[derive(Debug, Default)]
struct Overrides {
    rows: FxHashMap<oximo_core::gdp::DisjunctConstraintId, BigMValues>,
    cones: FxHashMap<oximo_core::gdp::DisjunctSocConstraintId, f64>,
}

/// Big-M settings for a disjunction. Automatic estimates take precedence over fallbacks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BigM {
    fallback: Option<f64>,
    hierarchical_tightening: bool,
}

impl Default for BigM {
    fn default() -> Self {
        Self { fallback: None, hierarchical_tightening: true }
    }
}

impl BigM {
    /// Use ancestor constraints to tighten nested rows, retaining relaxation
    /// terms for inactive ancestors. Enabled by default.
    ///
    /// Disabling this keeps the single-indicator formulation for comparisons or
    /// lower preprocessing cost.
    #[must_use]
    pub const fn with_hierarchical_tightening(mut self, enabled: bool) -> Self {
        self.hierarchical_tightening = enabled;
        self
    }

    pub const fn hierarchical_tightening(self) -> bool {
        self.hierarchical_tightening
    }

    #[must_use]
    pub const fn with_fallback_big_m(mut self, value: f64) -> Self {
        self.fallback = Some(value);
        self
    }

    pub const fn fallback_big_m(self) -> Option<f64> {
        self.fallback
    }
}

// TODO: Add more methods (Multiple Big-M, P-split, cover cuts, etc.).

/// Treatment of inclusive disjunctions by Hull.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HullInclusivePolicy {
    /// Require exactly-one selection (the usual Hull formulation).
    #[default]
    Reject,
    /// Expand nonempty activation subsets locally. This has exponential size.
    Enumerate { max_patterns: usize },
}

/// Hierarchical Hull settings. Nonlinear perspectives are exact at binary selectors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hull {
    epsilon: f64,
    inclusive_policy: HullInclusivePolicy,
    quadratic: HullQuadratic,
}

impl Default for Hull {
    fn default() -> Self {
        Self {
            epsilon: 1e-6,
            inclusive_policy: HullInclusivePolicy::Reject,
            quadratic: HullQuadratic::default(),
        }
    }
}

impl Hull {
    /// Set the nonlinear perspective regularization, strictly between zero and one.
    /// Invalid values are rejected during planning, before any model mutation.
    #[must_use]
    pub const fn with_epsilon(mut self, value: f64) -> Self {
        self.epsilon = value;
        self
    }

    pub const fn epsilon(self) -> f64 {
        self.epsilon
    }

    #[must_use]
    pub const fn with_inclusive_policy(mut self, policy: HullInclusivePolicy) -> Self {
        self.inclusive_policy = policy;
        self
    }

    pub const fn inclusive_policy(self) -> HullInclusivePolicy {
        self.inclusive_policy
    }

    /// Choose how rows with quadratic nonlinear parts are transformed.
    #[must_use]
    pub const fn with_quadratic(mut self, quadratic: HullQuadratic) -> Self {
        self.quadratic = quadratic;
        self
    }

    pub const fn quadratic(self) -> HullQuadratic {
        self.quadratic
    }

    /// The form of the conic Hull's cones, if [`HullQuadratic::Conic`] or
    /// [`HullQuadratic::Auto`].
    pub(crate) const fn cone_form(self) -> Option<HullConeForm> {
        match self.quadratic {
            HullQuadratic::Conic(form) | HullQuadratic::Auto(form) => Some(form),
            HullQuadratic::Perspective | HullQuadratic::Homogeneous => None,
        }
    }
}

/// How [`HullQuadratic::Conic`] writes its rotated cones
/// `sign*u'Qu <= t*y`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HullConeForm {
    /// Rotated second-order cone constraints `||L'u||^2 <= 2 (t/2) y` with
    /// `sign*Q = L L'`.
    ///
    /// Rotated cones become equivalent standard cones when the model's target
    /// or the [`GdpSolver`](crate::GdpSolver) backend has only standard cones,
    /// and [`Self::Algebraic`] rows when it has no cones.
    #[default]
    Explicit,
    /// Quadratic rows, for solvers or file writers without cone support.
    /// Solvers usually still recognize them as cones.
    ///
    /// Targets and backends with cones but no quadratic rows get
    /// [`Self::Explicit`] cones.
    Algebraic,
}

/// Hull transformation of disjunct rows whose nonlinear part is quadratic.
///
/// The perspective of a quadratic row is nonlinear. The model's target or the
/// [`GdpSolver`](crate::GdpSolver) backend may take nonlinear rows in only some
/// of the sets `<=`, `>=`, and `=`. A side in any other set never uses the
/// perspective:
///
/// - [`Self::Perspective`] acts as [`Self::Conic`].
/// - [`Self::Conic`] and [`Self::Auto`] also build cones for rows with uncopied
///   coordinates and for rows generated by nested reformulations.
/// - Sides without a cone use [`Self::Homogeneous`] and are listed in
///   [`hull_quadratic_fallbacks`](oximo_core::gdp::GdpReformulationReportData::hull_quadratic_fallbacks).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HullQuadratic {
    /// The regularized perspective `s * h(v/s)` with `s = eps + (1 - eps)*y`,
    /// shared with every other nonlinear row. Exact at binary activations only.
    Perspective,
    /// Exact homogenization `y^2 * h(v/y)`, written without division as
    /// `v'Qv + (c'v)y + d y^2` in shifted coordinates. Degree two is
    /// preserved, so the reformulated row stays quadratic and free of epsilon.
    ///
    /// A convex quadratic row may become nonconvex (indefinite in `(v, y)`).
    /// Rows whose nonlinear part is not quadratic, or that involve
    /// coordinates without Hull copies, keep the regularized perspective and
    /// are listed in
    /// [`hull_quadratic_fallbacks`](oximo_core::gdp::GdpReformulationReportData::hull_quadratic_fallbacks).
    Homogeneous,
    /// Exact cones for each one-sided quadratic side of a source row that has
    /// one, and [`Self::Homogeneous`] for every other quadratic side,
    /// including equalities. Rows that are not quadratic, or that involve
    /// coordinates without Hull copies, keep the regularized perspective.
    ///
    /// A side has a cone when its quadratic part is convex on that side (`Q`
    /// PSD for `<=`, `-Q` PSD for `>=`) and the epigraph below is bounded,
    /// or when it is a rotated cone `||Fx||^2 + k <= 2 u v` with affine heads
    /// `u`, `v` of one sign over the variable box and `k >= 0`.
    ///
    /// A convex side `x'Qx + c'x + d <= 0` becomes the conic exact Hull
    /// (CEHR), with a local epigraph variable `t`,
    ///
    /// ```text
    /// u'Qu <= t*y, t + c'u + d*y <= 0, 0 <= t <= U*y,
    /// ```
    ///
    /// where `u = y*x` are the unshifted copies and `U` bounds `t` over the
    /// effective variable box. The first row is a rotated second-order cone
    /// in `(u, t, y)`, written as selected by [`HullConeForm`]. A shifted
    /// copy `z` gets a local coordinate `u = z + r * y`, listed in
    /// [`hull_unshifted`](oximo_core::gdp::GdpReformulationReportData::hull_unshifted),
    /// so that `y` appears only in the bilinear term, which helps solvers
    /// recognize the algebraic form as a cone.
    Conic(HullConeForm),
    /// Selects the preferred Hull form for each side of a nonlinear row:
    ///
    /// | side                                | form                  |
    /// |-------------------------------------|-----------------------|
    /// | affine after cancellation           | exact affine Hull     |
    /// | nonquadratic or uncopied coordinate | [`Self::Perspective`] |
    /// | convex, with a cone                 | CEHR cone             |
    /// | nonconvex, with a rotated cone      | rotated cone          |
    /// | convex, without a cone              | [`Self::Perspective`] |
    /// | too large to certify                | [`Self::Perspective`] |
    /// | otherwise nonconvex, or an equality | [`Self::Homogeneous`] |
    ///
    /// Perspective preserves convexity when the side is convex, even if it
    /// cannot be certified. [`Self::Conic`] may lose convexity.
    ///
    /// Only source rows use quadratic cones. Conditional cone constraints are
    /// always hulled as cones. For nested reformulations, convex or uncertified
    /// quadratic sides use [`Self::Perspective`], and other sides use
    /// [`Self::Homogeneous`].
    ///
    /// Source-row sides that do not use an exact affine Hull are reported in
    /// [`hull_quadratic_fallbacks`](oximo_core::gdp::GdpReformulationReportData::hull_quadratic_fallbacks).
    /// [`is_loss`](oximo_core::gdp::GdpHullQuadraticFallback::is_loss) identifies
    /// choices that lose exactness.
    Auto(HullConeForm),
}

impl Default for HullQuadratic {
    fn default() -> Self {
        Self::Auto(HullConeForm::Explicit)
    }
}

impl HullQuadratic {
    /// This option with conic cones written in `form`.
    const fn with_cone_form(self, form: HullConeForm) -> Self {
        match self {
            Self::Conic(_) => Self::Conic(form),
            Self::Auto(_) => Self::Auto(form),
            other => other,
        }
    }
}

/// Method selected independently for each disjunction.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GdpMethod {
    BigM(BigM),
    Hull(Hull),
}

impl From<Hull> for GdpMethod {
    fn from(value: Hull) -> Self {
        Self::Hull(value)
    }
}

impl From<BigM> for GdpMethod {
    fn from(value: BigM) -> Self {
        Self::BigM(value)
    }
}

impl Default for GdpMethod {
    fn default() -> Self {
        BigM::default().into()
    }
}

/// Explicit nonnegative relaxation amounts. An absent side is estimated normally.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BigMValues {
    pub lower: Option<f64>,
    pub upper: Option<f64>,
}

impl BigMValues {
    pub const fn lower(value: f64) -> Self {
        Self { lower: Some(value), upper: None }
    }

    pub const fn upper(value: f64) -> Self {
        Self { lower: None, upper: Some(value) }
    }

    pub const fn symmetric(value: f64) -> Self {
        Self { lower: Some(value), upper: Some(value) }
    }
}

/// Counts of model variables, constraints (including native constraints), and arena nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdpModelSize {
    pub variables: usize,
    pub constraints: usize,
    pub expression_nodes: usize,
}

/// Exact sizes of a validated reformulation, without modifying the source model.
/// Counts describe the pending GDP components under the supplied options.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdpPlanningSummary {
    pub planning: GdpPlanningStatistics,
    pub generated: GdpModelSize,
    pub total: GdpModelSize,
    pub hull_copies: usize,
    pub hull_patterns: usize,
}

/// Limits on the final model size, including existing model objects.
///
/// `None` leaves a resource unlimited. Variables and rows are checked during
/// planning.
/// These limits do not bound temporary planning memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdpSizeLimits {
    pub variables: Option<usize>,
    pub constraints: Option<usize>,
    pub expression_nodes: Option<usize>,
}

/// Limits on planning work across all groups, including repeated nested expansions.
/// These supplement [`GdpSizeLimits`], which caps the committed model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdpPlanningLimits {
    /// Row objects built or cloned during planning, including final planned rows.
    pub row_expansions: Option<usize>,
    /// Maximum private arena nodes, including cloned source nodes and temporary
    /// rewrites.
    pub expression_nodes: Option<usize>,
}

/// Scope in which a Hull reference or perspective fails domain validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdpHullScope {
    Disjunction(DisjunctionId),
    Standalone(BooleanId),
}

/// Domain checks distinguish the reference evaluation from the complete
/// independent box of generated variable bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdpHullDomainContext {
    Reference,
    GeneratedBox,
}

impl std::fmt::Display for GdpHullDomainContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Reference => "reference evaluation",
            Self::GeneratedBox => "generated variable box",
        })
    }
}

/// A method for all disjunctions, optional per-disjunction overrides, and per-row M assertions.
#[derive(Clone, Debug)]
pub struct GdpReformulationOptions {
    default_method: GdpMethod,
    methods: FxHashMap<DisjunctionHandle, GdpMethod>,
    big_m: FxHashMap<DisjunctConstraintHandle, BigMValues>,
    soc_big_m: FxHashMap<DisjunctSocConstraintHandle, f64>,
    fallback: Option<f64>,
    bound_tightening: bool,
    reference_points: FxHashMap<(ModelId, Option<VarId>), f64>,
    size_limits: GdpSizeLimits,
    planning_limits: GdpPlanningLimits,
    cone_output: GdpConeOutput,
}

/// How generated cones are written:
/// Hull cones of conditional cones and of quadratic sides, and conic Big-M cones.
///
/// This choice is kept when the model's target supports it, and the backend's
/// profile when solving with [`GdpSolver`](crate::GdpSolver). Otherwise the
/// closest supported form is used.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GdpConeOutput {
    /// Standard and rotated second-order cone constraints.
    ///
    /// The NL, LP, and MPS writers do not support cones. Use [`Self::Algebraic`]
    /// when writing reformulated models containing conditional cone constraints,
    /// conic Big-M constraints, or convex quadratic and certified rotated-cone
    /// disjunct rows under the default [`Hull`].
    #[default]
    Native,
    /// Rotated cones as the equivalent `||(2 w, u - 2 v)|| <= u + 2 v`.
    Standard,
    /// Standard cones as the equivalent `||w||^2 <= 2 (t / 2) t`.
    Rotated,
    /// Quadratic rows plus `head >= 0` rows, for backends and file formats
    /// without cones. Targets and backends with cones but no quadratic rows
    /// get cones.
    Algebraic,
}

impl Default for GdpReformulationOptions {
    fn default() -> Self {
        Self::new(GdpMethod::default())
    }
}

impl From<BigM> for GdpReformulationOptions {
    fn from(method: BigM) -> Self {
        Self::new(method)
    }
}

impl From<Hull> for GdpReformulationOptions {
    fn from(method: Hull) -> Self {
        Self::new(method)
    }
}

impl From<GdpMethod> for GdpReformulationOptions {
    fn from(method: GdpMethod) -> Self {
        Self::new(method)
    }
}

impl GdpReformulationOptions {
    /// Select the method used by disjunctions without a [`Self::with_method`] override.
    /// Standalone conditional rows also use this method's settings.
    #[must_use]
    pub fn new(method: impl Into<GdpMethod>) -> Self {
        Self {
            default_method: method.into(),
            methods: FxHashMap::default(),
            big_m: FxHashMap::default(),
            soc_big_m: FxHashMap::default(),
            fallback: None,
            bound_tightening: true,
            reference_points: FxHashMap::default(),
            size_limits: GdpSizeLimits::default(),
            planning_limits: GdpPlanningLimits::default(),
            cone_output: GdpConeOutput::Native,
        }
    }

    /// Write every generated cone in this form, including conic Big-M cones.
    #[must_use]
    pub const fn with_cone_output(mut self, output: GdpConeOutput) -> Self {
        self.cone_output = output;
        self
    }

    /// The form of generated cones.
    #[must_use]
    pub const fn cone_output(&self) -> GdpConeOutput {
        self.cone_output
    }

    fn planned(&self, forms: RowForms) -> std::borrow::Cow<'_, Self> {
        use std::borrow::Cow;
        let output = forms.cone_output(self.cone_output);

        let form = if output == GdpConeOutput::Algebraic {
            HullConeForm::Algebraic
        } else if !forms.rows.quadratic.le {
            HullConeForm::Explicit
        } else if output == self.cone_output {
            return Cow::Borrowed(self);
        } else {
            return Cow::Owned(self.clone().with_cone_output(output));
        };

        Cow::Owned(self.clone().with_cone_output(output).with_hull_cones(form))
    }

    /// Write every quadratic Hull cone in `form`.
    fn with_hull_cones(mut self, form: HullConeForm) -> Self {
        let lower = |method: &mut GdpMethod| {
            if let GdpMethod::Hull(hull) = method {
                *hull = hull.with_quadratic(hull.quadratic().with_cone_form(form));
            }
        };
        lower(&mut self.default_method);
        self.methods.values_mut().for_each(lower);
        self
    }

    /// Enable bounded affine propagation over unconditional and ancestor constraints.
    /// Enabled by default.
    /// Disable to use only declared variable bounds or to avoid the preprocessing cost
    /// on models whose global rows cannot help.
    #[must_use]
    pub const fn with_bound_tightening(mut self, enabled: bool) -> Self {
        self.bound_tightening = enabled;
        self
    }

    /// Set the reference coordinate `a` shared across affine and nonlinear Hull scopes.
    ///
    /// A generated copy represents `z = activation * (source - a)`, with bounds
    /// `(lower - a) * activation <= z <= (upper - a) * activation`. Affine rows
    /// and aggregation equations use this same shift. Nonlinear perspectives
    /// evaluate the source at `z / (epsilon + (1 - epsilon) * activation) + a`.
    /// Unspecified coordinates are zero. Local selectors and child auxiliaries
    /// copied by inclusive ancestors use zero.
    ///
    /// The reference doesn't need to satisfy branch constraints. Both its evaluation
    /// and the entire independent generated variable box must have safe domains.
    /// A reference inside the source domain can therefore fail: for `ln(x)` with
    /// `x` in `[1, 4]`, reference `1` works while `2` and `4` introduce negative
    /// arguments in the generated box. Failures include argument intervals and scope.
    /// Shifts that lose precision in source bounds or transformed rows are rejected.
    /// Pass a bare variable handle. Compound expressions are rejected at planning time.
    #[must_use]
    pub fn with_hull_reference_coordinate<'a, E: oximo_expr::ExprInput<'a>>(
        mut self,
        variable: E,
        value: f64,
    ) -> Self {
        let variable = variable.as_expression();
        self.reference_points.insert((variable.model_id(), variable.var_id()), value);
        self
    }

    /// Set multiple reference coordinates, including entries of indexed variables.
    /// Later entries replace earlier values for the same variable.
    /// See [`Self::with_hull_reference_coordinate`] for the coordinate convention.
    ///
    /// ```
    /// use oximo_gdp::prelude::*;
    /// let model = Model::untyped("indexed references");
    /// variable!(model, 1.0 <= x[i in 0..3] <= 4.0);
    /// let options = GdpReformulationOptions::new(Hull::default())
    ///     .with_hull_reference_coordinates(x.iter().map(|(_, variable)| (variable, 1.0)));
    /// ```
    #[must_use]
    pub fn with_hull_reference_coordinates<
        'a,
        D: oximo_expr::Degree,
        V: std::borrow::Borrow<Expr<'a, D>>,
    >(
        mut self,
        coordinates: impl IntoIterator<Item = (V, f64)>,
    ) -> Self {
        for (variable, value) in coordinates {
            self = self.with_hull_reference_coordinate(variable.borrow(), value);
        }
        self
    }

    /// Limit total variables, constraints, and expression nodes in the final model.
    /// A limit failure leaves the source model unchanged.
    #[must_use]
    pub const fn with_size_limits(mut self, limits: GdpSizeLimits) -> Self {
        self.size_limits = limits;
        self
    }

    /// Cap total planning work and temporary private nodes across nested groups.
    /// See [`GdpPlanningLimits`] and [`Self::with_size_limits`].
    #[must_use]
    pub const fn with_planning_limits(mut self, limits: GdpPlanningLimits) -> Self {
        self.planning_limits = limits;
        self
    }

    /// Override the method for one disjunction. Other disjunctions keep the
    /// method supplied to [`Self::new`]. Nested disjunctions do not inherit
    /// their parent's override.
    #[must_use]
    pub fn with_method(
        mut self,
        disjunction: DisjunctionHandle,
        method: impl Into<GdpMethod>,
    ) -> Self {
        self.methods.insert(disjunction, method.into());
        self
    }

    #[must_use]
    pub fn with_big_m(mut self, row: DisjunctConstraintHandle, values: BigMValues) -> Self {
        self.big_m.insert(row, values);
        self
    }

    /// Assert the head relaxation `M` of a conditional cone relaxed by Big-M
    /// as `||w|| <= t + M (1 - y)`. Rotated cones use the eq. standard cone
    /// `||(2 w, u - 2 v)|| <= u + 2 v`.
    ///
    /// `M` must satisfy `M >= ||w|| - t` at every point of the feasible
    ///  region where the cone is inactive.
    ///
    /// Cones use a single `M` over the global box.
    #[must_use]
    pub fn with_soc_big_m(mut self, cone: DisjunctSocConstraintHandle, value: f64) -> Self {
        self.soc_big_m.insert(cone, value);
        self
    }

    /// Set overrides on a range, including its separately normalized rows.
    /// Each side is applied only to the corresponding side of a split range.
    #[must_use]
    pub fn with_range_big_m(mut self, range: GdpRangeHandles, values: BigMValues) -> Self {
        match range {
            GdpRangeHandles::Interval(row) => {
                self.big_m.insert(row, values);
            }
            GdpRangeHandles::Split { lower, upper } => {
                self.big_m.insert(lower, BigMValues { lower: values.lower, upper: None });
                self.big_m.insert(upper, BigMValues { lower: None, upper: values.upper });
            }
        }
        self
    }

    #[must_use]
    pub const fn with_fallback_big_m(mut self, value: f64) -> Self {
        self.fallback = Some(value);
        self
    }
}

/// An invalid GDP transformation. Errors are reported before mutation.
#[derive(Clone, Debug, Error, PartialEq)]
#[non_exhaustive]
pub enum GdpError {
    #[error("GDP option refers to an unknown or foreign-model {0}")]
    ForeignHandle(&'static str),
    #[error("Big-M must be finite and nonnegative, got {0}")]
    InvalidBigM(f64),
    #[error("Hull epsilon must be finite and strictly between zero and one, got {0}")]
    InvalidHullEpsilon(f64),
    #[error("Hull reference coordinate must be finite, got {0}")]
    InvalidHullReference(f64),
    #[error(
        "Hull reference coordinate expects a bare variable, got a compound expression or constant"
    )]
    ExpectedHullReferenceVariable,
    #[error(
        "Hull reference {reference} loses precision in the bounds of variable {variable:?}; choose a closer reference"
    )]
    HullReferencePrecisionLoss { variable: SmolStr, reference: f64 },
    #[error(
        "Hull loses precision in the active {side} inequality of row {constraint:?}: recovery error {error} exceeds tolerance {tolerance}; choose a closer reference or rescale the row"
    )]
    HullRowPrecisionLoss {
        constraint: SmolStr,
        side: BoundSide,
        /// Absolute error recovering an active coefficient or effective bound.
        error: f64,
        /// Maximum permitted absolute error for that recovery check.
        tolerance: f64,
    },
    #[error("Hull requires finite bounds for variable {variable:?}")]
    MissingHullBounds { variable: SmolStr },
    #[error(
        "Hull requires exactly-one selection for {0:?}; opt into activation-pattern enumeration to handle AtLeastOne"
    )]
    InclusiveHull(SmolStr),
    #[error("activation-pattern enumeration for {disjunction:?} exceeds limit {limit}")]
    HullPatternLimit { disjunction: SmolStr, limit: usize },
    #[error(
        "Hull row {constraint:?} in scope {scope_name:?} ({scope:?}) has an unsafe {context} domain for {operation} with argument intervals {arguments:?}; choose a safe reference coordinate or use Big-M"
    )]
    UnsafeHullDomain {
        constraint: SmolStr,
        operation: &'static str,
        /// Intervals of the offending operation's arguments, in operand order.
        arguments: Vec<[f64; 2]>,
        scope: GdpHullScope,
        scope_name: SmolStr,
        context: GdpHullDomainContext,
    },
    #[error(
        "cannot derive finite {side} Big-M for {constraint:?}; provide an explicit M or fallback"
    )]
    MissingBigM { constraint: SmolStr, side: BoundSide },
    #[error(
        "conditional row {constraint:?} has an unsafe global domain for {operation}; provide global domain-safe variable bounds"
    )]
    UnsafeDomain { constraint: SmolStr, operation: &'static str },
    /// The target supports no form of a generated row. Another method or
    /// [`HullQuadratic`] option may use forms it supports.
    #[error(
        "reformulating conditional constraint {constraint:?} generates a {function} `{set}` row, which the model's target does not support"
    )]
    UnsupportedRow { constraint: SmolStr, function: &'static str, set: &'static str },
    #[error("conditional row {0:?} contains invalid numeric values or variable bounds")]
    InvalidExpression(SmolStr),
    #[error("GDP reformulation generates non-finite coefficients or bounds")]
    NumericOverflow,
    #[error(
        "Big-M loses precision in the active {side} inequality of conditional row {constraint:?}; tighten global bounds or provide a smaller valid M"
    )]
    PrecisionLoss { constraint: SmolStr, side: BoundSide },
    #[error("GDP reformulation exceeds the model's numeric ID capacity")]
    Capacity,
    #[error("GDP reformulation needs {required} total {resource}, exceeding limit {limit}")]
    SizeLimit { resource: &'static str, required: usize, limit: usize },
    #[error("GDP planning needs {required} {resource}, exceeding work limit {limit}")]
    PlanningLimit { resource: &'static str, required: usize, limit: usize },
    /// An internal consistency check on the generated reformulation failed.
    #[error("internal GDP reformulation error: {0}")]
    Internal(&'static str),
}

/// A target whose models can be reformulated since it supports the pairs every
/// GDP reformulation emits, listed by [`GdpReformulation`].
///
/// Implemented for `Untyped`, every backend with binary variables and affine
/// `<=`, `>=`, and `=` rows, and tuples of such backends. Generic code bounds
/// its target with this trait.
///
/// ```
/// use oximo_gdp::prelude::*;
///
/// fn hull<T: GdpTarget>(model: &Model<T>) -> Result<GdpPlanningSummary, GdpError> {
///     model.reformulate_gdp(Hull::default())?;
///     model.plan_gdp(Hull::default())
/// }
///
/// assert_eq!(hull(&Model::untyped("empty"))?.generated.constraints, 0);
/// # Ok::<(), GdpError>(())
/// ```
#[diagnostic::on_unimplemented(
    message = "GDP reformulation needs pairs that `{Self}` does not support",
    label = "`{Self}` lacks a pair listed below",
    note = "every reformulation emits binary variables and affine `<=`, `>=`, and `=` rows",
    note = "use `Model::into_untyped` to check when solving"
)]
pub trait GdpTarget: CheckedTarget + CanApply<GdpReformulation> {}

impl<T: CheckedTarget + CanApply<GdpReformulation>> GdpTarget for T {}

/// Planning and copying GDP transformations of a [`ModelCore`] with every row and
/// cone form, for a target that is not known. The pairs are checked when solving.
/// For a [`Model`], use [`GdpReformulateExt`], which follows its target.
pub trait GdpModelExt {
    /// Fully plan and validate pending GDP components without modifying the model.
    /// Returns exact committed sizes, including nested copies and pattern weights.
    /// Planning builds temporary artifacts and costs approximately as much as
    /// reformulation.
    /// Subsequent reformulation plans again using the then-current source model.
    ///
    /// # Errors
    /// Returns the same validation and size-limit errors as [`GdpReformulateExt::reformulate_gdp`].
    fn untyped_plan_gdp(
        &self,
        options: impl Into<GdpReformulationOptions>,
    ) -> Result<GdpPlanningSummary, GdpError>;

    /// Transform an independent copy while preserving numeric source IDs.
    ///
    /// # Errors
    /// Returns the same validation errors as [`GdpReformulateExt::reformulate_gdp`].
    fn untyped_to_reformulated_gdp_model(
        &self,
        options: impl Into<GdpReformulationOptions>,
    ) -> Result<ReformulatedModel, GdpError>;
}

/// GDP reformulation of a model for its target.
///
/// The target must support the pairs every reformulation emits
/// ([`GdpTarget`]). The rows generated from a disjunct's own rows and cones use
/// forms the target supports: see [`GdpConeOutput`] and [`HullQuadratic`].
pub trait GdpReformulateExt {
    /// The model's target.
    type Target: Target;

    /// Validate all pending components and reformulate them in place.
    ///
    /// Accepts [`BigM`] or [`Hull`] directly, or [`GdpReformulationOptions`]
    /// for per-disjunction overrides and other configuration.
    ///
    /// # Errors
    /// Returns a diagnostic without changing the model on invalid options,
    /// unsafe nonlinear domains, missing finite bounds or M values, unsupported
    /// inclusive Hull selection, excessive pattern counts, numeric overflow,
    /// significant precision loss in reference shifts or generated rows, or a
    /// generated row that the target does not support in any form.
    fn reformulate_gdp(
        &self,
        options: impl Into<GdpReformulationOptions>,
    ) -> Result<GdpReformulationReport, GdpError>
    where
        Self::Target: GdpTarget;

    /// Transform an independent copy that keeps the target, preserving numeric
    /// source IDs.
    ///
    /// # Errors
    /// Returns the same validation errors as [`Self::reformulate_gdp`].
    fn to_reformulated_gdp_model(
        &self,
        options: impl Into<GdpReformulationOptions>,
    ) -> Result<ReformulatedModel<Self::Target>, GdpError>
    where
        Self::Target: GdpTarget;

    /// Fully plan and validate pending GDP components without modifying the
    /// model, as [`GdpModelExt::untyped_plan_gdp`], with the forms chosen for the
    /// target.
    ///
    /// # Errors
    /// Returns the same validation and size-limit errors as [`Self::reformulate_gdp`].
    fn plan_gdp(
        &self,
        options: impl Into<GdpReformulationOptions>,
    ) -> Result<GdpPlanningSummary, GdpError>
    where
        Self::Target: GdpTarget;
}

impl<T: Target> GdpReformulateExt for Model<T> {
    type Target = T;

    fn reformulate_gdp(
        &self,
        options: impl Into<GdpReformulationOptions>,
    ) -> Result<GdpReformulationReport, GdpError>
    where
        T: GdpTarget,
    {
        reformulate_in_place(self, &options.into(), RowForms::of::<T>())
    }

    fn to_reformulated_gdp_model(
        &self,
        options: impl Into<GdpReformulationOptions>,
    ) -> Result<ReformulatedModel<T>, GdpError>
    where
        T: GdpTarget,
    {
        let plan = PlanBuilder::build(self, &options.into(), RowForms::of::<T>())?;
        let copy = self.fork();
        plan.apply(&copy.__reformulation_writer());

        Ok(ReformulatedModel::__from_model(copy))
    }

    fn plan_gdp(
        &self,
        options: impl Into<GdpReformulationOptions>,
    ) -> Result<GdpPlanningSummary, GdpError>
    where
        T: GdpTarget,
    {
        plan_with_forms(self, &options.into(), RowForms::of::<T>())
    }
}

/// The sizes of a reformulation that writes only rows and cones in `forms`.
pub(crate) fn plan_with_forms(
    model: &ModelCore,
    options: &GdpReformulationOptions,
    forms: RowForms,
) -> Result<GdpPlanningSummary, GdpError> {
    Ok(PlanBuilder::build(model, options, forms)?.summary())
}

/// Reformulate pending GDP in place, writing only rows and cones in `forms`,
/// which must be forms `T` supports.
pub(crate) fn reformulate_in_place<T: GdpTarget>(
    model: &Model<T>,
    options: &GdpReformulationOptions,
    forms: RowForms,
) -> Result<GdpReformulationReport, GdpError> {
    let plan = PlanBuilder::build(model, options, forms)?;

    Ok(plan.apply(&model.__reformulation_writer()))
}

impl GdpModelExt for ModelCore {
    // TODO: We can expose a reusable validated plan to avoid repeating expensive planning
    // for large enumerations. Before applying it, detect changes to parameters,
    // variable bounds, and model structure, and reject or revalidate stale plans.
    fn untyped_plan_gdp(
        &self,
        options: impl Into<GdpReformulationOptions>,
    ) -> Result<GdpPlanningSummary, GdpError> {
        plan_with_forms(self, &options.into(), RowForms::ALL)
    }

    fn untyped_to_reformulated_gdp_model(
        &self,
        options: impl Into<GdpReformulationOptions>,
    ) -> Result<ReformulatedModel, GdpError> {
        let plan = PlanBuilder::build(self, &options.into(), RowForms::ALL)?;
        let clone = Model::from(self.__gdp_clone());
        plan.apply(&clone.__reformulation_writer());

        Ok(ReformulatedModel::__from_model(clone))
    }
}
