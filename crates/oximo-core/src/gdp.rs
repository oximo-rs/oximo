//! GDP modeling records and model-bound logical handles.
//!
//! Reformulation algorithms live in `oximo-gdp`.

use std::cell::Ref;
use std::marker::PhantomData;
use std::ops::{BitAnd, BitOr, BitXor, Index, Not};
use std::sync::Arc;

use oximo_expr::{Expr, ExprArenaCell, ExprId, ModelId, ParamId, VarId};
use rustc_hash::{FxHashMap, FxHashSet};
use smol_str::SmolStr;

use crate::constraint::{ConstraintId, IntoRhs, Relate};
use crate::function_set::{
    FunctionDegree, IntoAffineFunction, IntoFunction, PreparedScalarConstraint, RotatedHead,
    ScalarConstraintInput, SocHeadInput, SocMember,
};
use crate::set::SetData;
use crate::target::{Supports, Target, Untyped};
use crate::{
    Binary, FromIndexKey, LookupKey, ModelCore, ReformulatedModel, RotatedSecondOrderCone,
    SecondOrderCone, Set, SingleVariable, VectorAffineData,
};

macro_rules! gdp_id {
    ($name:ident) => {
        #[doc = concat!("Stable numeric ID for a GDP ", stringify!($name), ".")]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name(pub u32);
        impl $name {
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}

gdp_id!(BooleanId);
gdp_id!(DisjunctionId);
gdp_id!(DisjunctConstraintId);
gdp_id!(DisjunctSocConstraintId);
gdp_id!(LogicalConstraintId);

/// A logical decision with an explicit algebraic binary counterpart.
///
/// The handle carries the model's compile-time target `T`.
/// Rows added through its [`context`](Self::context) are checked against `T`,
/// as rows added to the model are.
pub struct BooleanHandle<'a, T: Target = Untyped> {
    model: &'a ModelCore,
    id: BooleanId,
    target: PhantomData<fn() -> T>,
}

impl<T: Target> Clone for BooleanHandle<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Target> Copy for BooleanHandle<'_, T> {}

impl<T: Target> std::fmt::Debug for BooleanHandle<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BooleanHandle").field("model", &self.model).field("id", &self.id).finish()
    }
}

/// A disjunct is the group of conditional rows attached to a Boolean decision.
pub type DisjunctHandle<'a, T = Untyped> = BooleanHandle<'a, T>;

impl<'a> BooleanHandle<'a> {
    const fn new(model: &'a ModelCore, id: BooleanId) -> Self {
        Self { model, id, target: PhantomData }
    }
}

impl<'a, T: Target> BooleanHandle<'a, T> {
    /// Forget the target, for registration code that is already checked.
    pub(crate) const fn untyped(self) -> BooleanHandle<'a> {
        BooleanHandle::new(self.model, self.id)
    }

    /// Attach the target `U` without checks.
    pub(crate) const fn with_target<U: Target>(self) -> BooleanHandle<'a, U> {
        BooleanHandle { model: self.model, id: self.id, target: PhantomData }
    }

    pub const fn id(self) -> BooleanId {
        self.id
    }

    pub fn model_id(self) -> ModelId {
        self.model.id()
    }

    pub const fn indicator(self) -> Self {
        self
    }

    pub fn binary(self) -> oximo_expr::VariableHandle<'a> {
        self.model.variable_handle(self.model.gdp.borrow().booleans[self.id.index()].binary)
    }

    /// The constraint receiver of this disjunct, checked against the target.
    pub fn context(self) -> DisjunctContext<'a, T> {
        DisjunctContext { model: self.model, indicator: self.id, target: PhantomData }
    }

    pub fn implies(self, other: impl Into<LogicalExpr>) -> LogicalExpr {
        implies(self, other)
    }

    pub fn equivalent_to(self, other: impl Into<LogicalExpr>) -> LogicalExpr {
        iff(self, other)
    }
}

impl<T: Target> From<BooleanHandle<'_, T>> for BooleanId {
    fn from(value: BooleanHandle<'_, T>) -> Self {
        value.id
    }
}

impl<T: Target> std::fmt::Display for BooleanHandle<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.model.gdp.borrow().booleans[self.id.index()].name)
    }
}

/// Owned logical expression. Leaves retain model provenance.
#[derive(Debug)]
pub enum LogicalExpr {
    Literal(bool),
    Boolean { id: BooleanId, model_id: ModelId },
    Not(Box<Self>),
    And(Vec<Self>),
    Or(Vec<Self>),
    Xor(Box<Self>, Box<Self>),
    Implies(Box<Self>, Box<Self>),
    Iff(Box<Self>, Box<Self>),
    Cardinality { kind: Cardinality, count: usize, terms: Vec<Self> },
}

impl Clone for LogicalExpr {
    fn clone(&self) -> Self {
        let mut stack = vec![(self, false)];
        let mut values = Vec::new();

        while let Some((expression, visited)) = stack.pop() {
            if !visited {
                stack.push((expression, true));

                match expression {
                    Self::Not(child) => stack.push((child, false)),
                    Self::And(children)
                    | Self::Or(children)
                    | Self::Cardinality { terms: children, .. } => {
                        stack.extend(children.iter().rev().map(|child| (child, false)));
                    }
                    Self::Xor(a, b) | Self::Implies(a, b) | Self::Iff(a, b) => {
                        stack.push((b, false));
                        stack.push((a, false));
                    }
                    Self::Literal(_) | Self::Boolean { .. } => {}
                }
                continue;
            }

            let clone = match expression {
                Self::Literal(value) => Self::Literal(*value),
                Self::Boolean { id, model_id } => Self::Boolean { id: *id, model_id: *model_id },
                Self::Not(_) => Self::Not(Box::new(values.pop().expect("one child"))),
                Self::And(children) => Self::And(values.split_off(values.len() - children.len())),
                Self::Or(children) => Self::Or(values.split_off(values.len() - children.len())),
                Self::Cardinality { kind, count, terms } => Self::Cardinality {
                    kind: *kind,
                    count: *count,
                    terms: values.split_off(values.len() - terms.len()),
                },
                Self::Xor(_, _) | Self::Implies(_, _) | Self::Iff(_, _) => {
                    let b = Box::new(values.pop().expect("second child"));
                    let a = Box::new(values.pop().expect("first child"));

                    match expression {
                        Self::Xor(_, _) => Self::Xor(a, b),
                        Self::Implies(_, _) => Self::Implies(a, b),
                        Self::Iff(_, _) => Self::Iff(a, b),
                        _ => unreachable!(),
                    }
                }
            };

            values.push(clone);
        }

        values.pop().expect("logical root")
    }
}

impl LogicalExpr {
    fn take_children(&mut self, pending: &mut Vec<Self>) {
        // Leave boxed leaves in place, since their ordinary destruction is shallow.
        let take_box = |child: &mut Box<Self>, pending: &mut Vec<Self>| {
            if !matches!(child.as_ref(), Self::Literal(_) | Self::Boolean { .. }) {
                pending.push(std::mem::replace(child.as_mut(), Self::Literal(false)));
            }
        };

        match self {
            Self::Not(child) => take_box(child, pending),
            Self::And(children)
            | Self::Or(children)
            | Self::Cardinality { terms: children, .. } => pending.append(children),
            Self::Xor(a, b) | Self::Implies(a, b) | Self::Iff(a, b) => {
                take_box(a, pending);
                take_box(b, pending);
            }
            Self::Literal(_) | Self::Boolean { .. } => {}
        }
    }
}

impl Drop for LogicalExpr {
    fn drop(&mut self) {
        let mut pending = Vec::new();
        self.take_children(&mut pending);

        while let Some(mut expression) = pending.pop() {
            expression.take_children(&mut pending);

            // Its compound descendants are now on the worklist.
        }
    }
}

/// Cardinality predicate over logical expressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cardinality {
    Exactly,
    AtMost,
    AtLeast,
}

impl From<bool> for LogicalExpr {
    fn from(value: bool) -> Self {
        Self::Literal(value)
    }
}

impl<T: Target> From<BooleanHandle<'_, T>> for LogicalExpr {
    fn from(value: BooleanHandle<'_, T>) -> Self {
        Self::Boolean { id: value.id, model_id: value.model.id() }
    }
}

impl<T: Target> From<&BooleanHandle<'_, T>> for LogicalExpr {
    fn from(value: &BooleanHandle<'_, T>) -> Self {
        (*value).into()
    }
}

impl LogicalExpr {
    pub fn implies(self, other: impl Into<Self>) -> Self {
        implies(self, other)
    }

    pub fn equivalent_to(self, other: impl Into<Self>) -> Self {
        iff(self, other)
    }
}

macro_rules! logical_ops {
    ([$($g:tt)*] $ty:ty) => {
        impl<$($g)*> Not for $ty {
            type Output = LogicalExpr;

            fn not(self) -> Self::Output {
                LogicalExpr::Not(Box::new(self.into()))
            }
        }

        impl<R: Into<LogicalExpr>, $($g)*> BitAnd<R> for $ty {
            type Output = LogicalExpr;

            fn bitand(self, rhs: R) -> Self::Output {
                LogicalExpr::And(vec![self.into(), rhs.into()])
            }
        }

        impl<R: Into<LogicalExpr>, $($g)*> BitOr<R> for $ty {
            type Output = LogicalExpr;

            fn bitor(self, rhs: R) -> Self::Output {
                LogicalExpr::Or(vec![self.into(), rhs.into()])
            }
        }

        impl<R: Into<LogicalExpr>, $($g)*> BitXor<R> for $ty {
            type Output = LogicalExpr;

            fn bitxor(self, rhs: R) -> Self::Output {
                LogicalExpr::Xor(Box::new(self.into()), Box::new(rhs.into()))
            }
        }
    };
}
logical_ops!([T: Target] BooleanHandle<'_, T>);
logical_ops!([] LogicalExpr);

macro_rules! bool_left_ops {
    ([$($g:tt)*] $ty:ty) => {
        impl<$($g)*> BitAnd<$ty> for bool {
            type Output = LogicalExpr;

            fn bitand(self, rhs: $ty) -> LogicalExpr {
                LogicalExpr::from(self) & rhs
            }
        }

        impl<$($g)*> BitOr<$ty> for bool {
            type Output = LogicalExpr;

            fn bitor(self, rhs: $ty) -> LogicalExpr {
                LogicalExpr::from(self) | rhs
            }
        }

        impl<$($g)*> BitXor<$ty> for bool {
            type Output = LogicalExpr;

            fn bitxor(self, rhs: $ty) -> LogicalExpr {
                LogicalExpr::from(self) ^ rhs
            }
        }
    };
}
bool_left_ops!([T: Target] BooleanHandle<'_, T>);
bool_left_ops!([] LogicalExpr);

pub fn implies(a: impl Into<LogicalExpr>, b: impl Into<LogicalExpr>) -> LogicalExpr {
    LogicalExpr::Implies(Box::new(a.into()), Box::new(b.into()))
}

pub fn iff(a: impl Into<LogicalExpr>, b: impl Into<LogicalExpr>) -> LogicalExpr {
    LogicalExpr::Iff(Box::new(a.into()), Box::new(b.into()))
}

pub fn logical_and<T: Into<LogicalExpr>>(terms: impl IntoIterator<Item = T>) -> LogicalExpr {
    LogicalExpr::And(terms.into_iter().map(Into::into).collect())
}

pub fn logical_or<T: Into<LogicalExpr>>(terms: impl IntoIterator<Item = T>) -> LogicalExpr {
    LogicalExpr::Or(terms.into_iter().map(Into::into).collect())
}

fn cardinality<T: Into<LogicalExpr>>(
    kind: Cardinality,
    count: usize,
    terms: impl IntoIterator<Item = T>,
) -> LogicalExpr {
    LogicalExpr::Cardinality { kind, count, terms: terms.into_iter().map(Into::into).collect() }
}

pub fn exactly<T: Into<LogicalExpr>>(
    count: usize,
    terms: impl IntoIterator<Item = T>,
) -> LogicalExpr {
    cardinality(Cardinality::Exactly, count, terms)
}

pub fn at_most<T: Into<LogicalExpr>>(
    count: usize,
    terms: impl IntoIterator<Item = T>,
) -> LogicalExpr {
    cardinality(Cardinality::AtMost, count, terms)
}

pub fn at_least<T: Into<LogicalExpr>>(
    count: usize,
    terms: impl IntoIterator<Item = T>,
) -> LogicalExpr {
    cardinality(Cardinality::AtLeast, count, terms)
}

/// Disjunction selector. Exactly one branch is selected by default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisjunctionKind {
    #[default]
    ExactlyOne,
    AtLeastOne,
}

macro_rules! gdp_handle {
    ($name:ident, $id:ident) => {
        #[doc = concat!("Model-bound ", stringify!($id), " handle.")]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name {
            id: $id,
            model_id: ModelId,
        }

        impl $name {
            pub const fn id(self) -> $id {
                self.id
            }

            pub const fn model_id(self) -> ModelId {
                self.model_id
            }
        }

        impl From<$name> for $id {
            fn from(value: $name) -> Self {
                value.id
            }
        }
    };
}
gdp_handle!(DisjunctionHandle, DisjunctionId);
gdp_handle!(DisjunctConstraintHandle, DisjunctConstraintId);
gdp_handle!(DisjunctSocConstraintHandle, DisjunctSocConstraintId);
gdp_handle!(LogicalConstraintHandle, LogicalConstraintId);

/// One or two conditional rows returned by a range declaration.
#[derive(Clone, Copy, Debug)]
pub enum GdpRangeHandles {
    Interval(DisjunctConstraintHandle),
    Split { lower: DisjunctConstraintHandle, upper: DisjunctConstraintHandle },
}

/// Ordered indexed GDP family with typed keys.
pub struct GdpFamily<K, T> {
    values: Vec<T>,
    set: Arc<SetData>,
    marker: PhantomData<fn() -> K>,
}

impl<K, T: Clone> Clone for GdpFamily<K, T> {
    fn clone(&self) -> Self {
        Self { values: self.values.clone(), set: Arc::clone(&self.set), marker: PhantomData }
    }
}

impl<K, T: std::fmt::Debug> std::fmt::Debug for GdpFamily<K, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GdpFamily")
            .field("entries", &self.set.key_refs().zip(&self.values).collect::<Vec<_>>())
            .finish()
    }
}

impl<K, T> GdpFamily<K, T> {
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Entry at `key`.
    pub fn get_ref(&self, key: impl LookupKey) -> Option<&T> {
        key.with_key(|key| self.set.position(key)).map(|position| &self.values[position])
    }
}

impl<K: FromIndexKey, T> GdpFamily<K, T> {
    pub fn iter_ref(&self) -> impl Iterator<Item = (K, &T)> {
        self.set.key_refs().map(K::from_key_ref).zip(&self.values)
    }
}

impl<K, T: Copy> GdpFamily<K, T> {
    pub fn get(&self, key: impl LookupKey) -> Option<T> {
        self.get_ref(key).copied()
    }

    pub fn values(&self) -> impl ExactSizeIterator<Item = T> + DoubleEndedIterator + '_ {
        self.values.iter().copied()
    }
}

impl<K: FromIndexKey, T: Copy> GdpFamily<K, T> {
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (K, T)> + DoubleEndedIterator + '_ {
        self.set.key_refs().map(K::from_key_ref).zip(self.values.iter().copied())
    }
}

/// Whether a disjunct can still receive conditional rows or nested declarations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisjunctState {
    /// Declarations may be added before reformulation consumes this disjunct.
    Open,
    /// Reformulation consumed this disjunct. Further declarations are rejected.
    Sealed,
}

/// Lifecycle of a GDP source component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReformulationState {
    /// No solver rows have been generated for this source yet.
    Pending,
    /// The source was consumed by a successful reformulation.
    Reformulated,
}

impl<K, T, Q: LookupKey> Index<Q> for GdpFamily<K, T> {
    type Output = T;

    fn index(&self, index: Q) -> &T {
        self.get_ref(index).expect("GDP family key not found")
    }
}

/// Source logical decision and its algebraic counterpart.
#[derive(Clone, Debug)]
pub struct BooleanRecord {
    pub name: SmolStr,
    pub binary: VarId,
    pub owner: Option<DisjunctionId>,
    pub parent: Option<BooleanId>,
    state: DisjunctState,
}

/// Conditional algebraic row, separate from solver rows.
#[derive(Clone, Debug)]
pub struct DisjunctConstraintRecord {
    pub semantic: crate::SemanticPair,
    pub name: SmolStr,
    pub indicator: BooleanId,
    pub lhs: ExprId,
    pub lower: f64,
    pub upper: f64,
    state: ReformulationState,
}

/// Conditional explicit second-order cone.
/// `||w||_2 <= t` ([`crate::SocKind::Standard`]) or `||w||_2^2 <= 2 u v`,
/// `u, v >= 0` ([`crate::SocKind::Rotated`]), with affine components.
#[derive(Clone, Debug)]
pub struct DisjunctSocConstraintRecord {
    pub name: SmolStr,
    pub indicator: BooleanId,
    pub kind: crate::SocKind,
    components: crate::SharedSlice<ExprId>,
    state: ReformulationState,
}

impl DisjunctSocConstraintRecord {
    /// The head roots.
    ///
    /// # Panics
    /// Never panics since registration checks that the head fits.
    pub fn head(&self) -> crate::SocHead<ExprId> {
        crate::SocHead::from_prefix(self.kind, &self.components).expect("validated SOC dimension")
    }

    /// The norm terms `w`.
    pub fn terms(&self) -> &[ExprId] {
        &self.components[self.kind.head_len()..]
    }

    /// Every affine root in declared order, heads first.
    pub fn components(&self) -> &[ExprId] {
        &self.components
    }
}

/// Disjunction source record.
#[derive(Clone, Debug)]
pub struct DisjunctionRecord {
    pub name: SmolStr,
    pub branches: Vec<BooleanId>,
    pub parent: Option<BooleanId>,
    pub kind: DisjunctionKind,
    state: ReformulationState,
}

/// Logical proposition source record.
#[derive(Clone, Debug)]
pub struct LogicalConstraintRecord {
    pub name: SmolStr,
    pub expression: LogicalExpr,
    pub parent: Option<BooleanId>,
    state: ReformulationState,
}

impl BooleanRecord {
    pub const fn state(&self) -> DisjunctState {
        self.state
    }
}

macro_rules! source_state {
    ($($record:ident),+ $(,)?) => { $(impl $record {
        pub const fn state(&self) -> ReformulationState { self.state }
    })+ };
}
source_state!(
    DisjunctConstraintRecord,
    DisjunctSocConstraintRecord,
    DisjunctionRecord,
    LogicalConstraintRecord
);

/// Side of an interval used by a Big-M diagnostic or override.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoundSide {
    Lower,
    Upper,
}

impl std::fmt::Display for BoundSide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Lower => "lower",
            Self::Upper => "upper",
        })
    }
}

/// Reformulation method identity, independent of its configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GdpMethodKind {
    BigM,
    Hull,
}

/// Semantic activation of a Hull copy.
///
/// Pattern weights describe the joint selection of branches.
/// Branch sums combine unused alternatives. These weights are not
/// any one branch's indicator.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GdpHullActivation {
    Indicator {
        indicator: BooleanId,
        binary: VarId,
    },
    Complement {
        indicator: BooleanId,
        binary: VarId,
    },
    Pattern {
        disjunction: DisjunctionId,
        weight: crate::GeneratedVarId,
    },
    /// Sum of branches that do not use this coordinate in a flat exactly-one group.
    BranchSum {
        disjunction: DisjunctionId,
        weight: crate::GeneratedVarId,
    },
}

impl GdpHullActivation {
    /// The variable whose value carries this activation.
    ///
    /// Indicator and complement activations read the source Boolean's binary
    /// variable; pattern and branch-sum activations read a generated weight.
    #[must_use]
    pub const fn variable(self) -> crate::ReformulationVarId {
        match self {
            Self::Indicator { binary, .. } | Self::Complement { binary, .. } => {
                crate::ReformulationVarId::Source(binary)
            }
            Self::Pattern { weight, .. } | Self::BranchSum { weight, .. } => {
                crate::ReformulationVarId::Generated(weight)
            }
        }
    }

    /// Evaluate this activation using variable values, without an expression arena.
    /// Returns `None` for a missing value and preserves fractional relaxation values.
    pub fn value_with(self, mut value: impl FnMut(VarId) -> Option<f64>) -> Option<f64> {
        match self {
            Self::Indicator { binary, .. } => value(binary),
            Self::Complement { binary, .. } => value(binary).map(|v| 1.0 - v),
            Self::Pattern { weight, .. } | Self::BranchSum { weight, .. } => value(weight.raw_id()),
        }
    }
}

/// A Hull activation bound to the model that owns its reformulation report.
/// Obtain handles through [`GdpReformulationReport::hull_activation`] or
/// [`GdpReformulationReport::hull_activations`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GdpHullActivationHandle {
    model_id: ModelId,
    kind: GdpHullActivation,
}

impl GdpHullActivationHandle {
    pub const fn model_id(self) -> ModelId {
        self.model_id
    }

    pub const fn kind(self) -> GdpHullActivation {
        self.kind
    }
}

/// One continuous copy introduced by Hull.
///
/// Copies of generated child variables also appear here when an
/// inclusive ancestor enumerates activation patterns.
/// The generated coordinate is `activation * (source - reference)`, where
/// the reference is the effective shift in this copy's scope.
#[derive(Clone, Debug)]
pub struct GdpHullVariableMapping {
    /// Source coordinate, which may be another generated child copy or pattern weight.
    pub source: crate::ReformulationVarId,
    pub generated: crate::GeneratedVarId,
    pub disjunction: Option<DisjunctionId>,
    /// Branch owning an indicator activation.
    /// `None` for complements, patterns, and combined unused branches.
    pub indicator: Option<BooleanId>,
    /// Affine activation of the copy, including complementary on/off branches.
    pub activation: ExprId,
    /// Raw structural counterpart of `activation`.
    pub activation_kind: GdpHullActivation,
    /// Effective reference in this scope.
    pub reference: f64,
    /// Effective bounds on the unshifted source variable.
    pub bounds: [f64; 2],
    /// Bound artifacts constraining this copy, including their transformations
    /// by enclosing Hull scopes.
    pub constraints: Vec<crate::GeneratedConstraintId>,
}

/// Epigraph of the convex quadratic part of one source-row side in the conic
/// exact Hull (CEHR).
///
/// With `sign = +1` for an upper side and `sign = -1` for a lower side,
/// the side `sign*(x'Qx + c'x + d) <= 0` with PSD `sign*Q` becomes
///
/// ```text
/// sign*u'Qu <= t*activation, t + sign*(c'u + d*activation) <= 0,
/// 0 <= t <= upper*activation,
/// ```
///
/// where `u = activation*x` holds the unshifted copies.
#[derive(Clone, Debug)]
pub struct GdpHullEpigraphMapping {
    /// Source row that this epigraph reformulates.
    pub source: DisjunctConstraintId,
    pub side: BoundSide,
    /// The epigraph variable `t`.
    pub generated: crate::GeneratedVarId,
    /// Disjunction owning the branch, `None` for a standalone disjunct.
    pub disjunction: Option<DisjunctionId>,
    /// Branch owning an indicator activation.
    pub indicator: Option<BooleanId>,
    /// Affine activation `y` multiplying `t` in the cone.
    pub activation: ExprId,
    /// Raw structural counterpart of `activation`.
    pub activation_kind: GdpHullActivation,
    /// Bound `U` of `t <= U*activation`.
    pub upper: f64,
    /// Entires of the cone `sign*u'Qu <= t*activation`.
    pub cones: Vec<GdpGeneratedConstraint>,
}

/// Unshifted conic coordinate `s = z + reference*activation` of a shifted
/// Hull copy `z`, so `s = activation*source`.
#[derive(Clone, Debug)]
pub struct GdpHullUnshiftedMapping {
    /// The shifted copy in [`GdpReformulationReportData::hull_variables`].
    pub copy: crate::GeneratedVarId,
    pub generated: crate::GeneratedVarId,
    pub constraints: Vec<crate::GeneratedConstraintId>,
}

/// Why a source row or side does not use the requested form: it has no exact
/// cone (conic and Auto Hull) or no exact homogenization (homogeneous Hull). See [`GdpHullQuadraticFallback`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdpHullQuadraticFallbackReason {
    /// The nonlinear part is not a polynomial of degree two.
    NotQuadratic,
    /// The row uses a coordinate without a Hull copy, such as a selector.
    UncopiedCoordinate,
    /// The quadratic part is not convex on this side (conic and Auto only).
    Nonconvex,
    /// Too many quadratic variables to certify convexity (conic and Auto only).
    CurvatureDimension,
    /// No finite epigraph bound over the effective box (conic and Auto only).
    UnboundedEpigraph,
    /// A rotated-cone representation whose head expressions can have
    /// opposite signs over the effective variable bounds (conic and Auto only).
    NegativeConeHead,
    /// A rotated-cone representation whose head shift or constant cannot be
    /// represented exactly in floating-point arithmetic (conic and Auto only).
    InexactConeShape,
    /// A rotated-cone representation with a linear term involving a variable
    /// in the convex part, requiring completion of the square (conic and Auto only).
    ConeMemberLinearTerm,
    /// A rotated-cone representation of the form `||Fx||^2 - 2uv + k <= 0`
    /// with `k < 0`, which violates the convexity requirements (conic and Auto only).
    NegativeConeConstant,
    /// An equality constraint that cannot be represented exactly by the
    /// cone, since the conic inequality would admit additional feasible points
    /// that do not satisfy the equality (conic and Auto only).
    Equality,
    /// The model target or solver supports neither cones nor quadratic `<=`
    /// rows to write them in (conic and Auto only).
    UnsupportedCone,
}

/// The form a [`GdpHullQuadraticFallback`] used.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdpHullFallbackForm {
    /// The regularized perspective `s * h(v/s)`, exact at binary
    /// activations only. Convex when the source side is convex.
    Perspective,
    /// The exact homogenization `y^2 * h(v/y)`.
    /// It is nonconvex in the copies and the activation unless
    /// the source side is homogeneous and convex.
    Homogeneous,
}

/// A nonlinear source row, or side, that does not use its preferred exact
/// quadratic Hull form.
///
/// [`GdpHullFallbackForm::Homogeneous`] is expected for nonconvex sides and
/// equalities, while [`GdpHullFallbackForm::Perspective`] may lose exactness
/// for convex sides. [`Self::is_loss`] distinguishes actual losses from
/// expected choices.
///
/// A quadratic side uses the perspective only when the model target and solver
/// support nonlinear rows in its set (`<=`, `>=`, or `=`). Otherwise, a side without a cone uses the
/// homogeneous form, which may lose convexity. Higher-degree rows have no
/// alternative and retain the perspective.
///
/// Rows generated by nested reformulations are attributed to their source row
/// only when nonlinear rows are unsupported in their set.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdpHullQuadraticFallback {
    pub source: DisjunctConstraintId,
    /// `None` when the whole row fell back.
    pub side: Option<BoundSide>,
    pub reason: GdpHullQuadraticFallbackReason,
    /// The form used instead.
    pub used: GdpHullFallbackForm,
    /// Whether the side's quadratic function is certified convex (`Some(true)`),
    /// nonconvex (`Some(false)`), or cannot be certified (`None`).
    pub convex: Option<bool>,
}

impl GdpHullQuadraticFallback {
    #[must_use]
    pub const fn new(
        source: DisjunctConstraintId,
        side: Option<BoundSide>,
        reason: GdpHullQuadraticFallbackReason,
        used: GdpHullFallbackForm,
        convex: Option<bool>,
    ) -> Self {
        Self { source, side, reason, used, convex }
    }

    /// Whether the form is exact at fractional activations.
    /// True for the exact homogenization.
    #[must_use]
    pub const fn exact_at_fractional(&self) -> bool {
        matches!(self.used, GdpHullFallbackForm::Homogeneous)
    }

    /// Whether a side that may be convex stays convex.
    #[must_use]
    pub const fn preserves_convexity(&self) -> bool {
        matches!(self.used, GdpHullFallbackForm::Perspective) || matches!(self.convex, Some(false))
    }

    /// Whether the entry is a loss rather than an expected choice.
    /// Non-quadratic rows, nonconvex sides, and equalities are expected.
    #[must_use]
    pub const fn is_loss(&self) -> bool {
        use GdpHullQuadraticFallbackReason::{NotQuadratic, UncopiedCoordinate};
        !self.preserves_convexity()
            || (!self.exact_at_fractional()
                && !matches!(self.reason, NotQuadratic | UncopiedCoordinate))
    }

    /// Display the fallback using the source row's name.
    #[must_use]
    pub const fn display<'a>(
        &'a self,
        model: &'a crate::ModelCore,
    ) -> crate::display::GdpHullQuadraticFallbackDisplay<'a> {
        crate::display::GdpHullQuadraticFallbackDisplay::new(model, self)
    }

    pub(crate) fn write_details(self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(side) = self.side {
            write!(f, " ({side})")?;
        }
        write!(f, ": {}, used {}", self.reason, self.used)?;
        if self.is_loss() {
            f.write_str(" [loss]")?;
        }
        Ok(())
    }
}

impl std::fmt::Display for GdpHullQuadraticFallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "row[{}]", self.source.index())?;
        self.write_details(f)
    }
}

impl std::fmt::Display for GdpHullQuadraticFallbackReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotQuadratic => "not quadratic",
            Self::UncopiedCoordinate => "uncopied coordinate",
            Self::Nonconvex => "nonconvex",
            Self::CurvatureDimension => "too many coupled variables to certify",
            Self::UnboundedEpigraph => "unbounded epigraph",
            Self::NegativeConeHead => "cone head may change sign",
            Self::InexactConeShape => "inexact cone shape",
            Self::ConeMemberLinearTerm => "linear term on cone member",
            Self::NegativeConeConstant => "negative cone constant",
            Self::Equality => "equality",
            Self::UnsupportedCone => "unsupported cone",
        })
    }
}

impl std::fmt::Display for GdpHullFallbackForm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Perspective => "perspective",
            Self::Homogeneous => "homogenization",
        })
    }
}

/// Activation shared by unused branches of a flat exactly-one group.
/// `weight = 1 - sum(binary indicators in excluded)`, where excluded branches are
/// those using the copied coordinate. Several coordinates can share one weight.
#[derive(Clone, Debug)]
pub struct GdpHullBranchSumMapping {
    pub source: DisjunctionId,
    pub excluded: Vec<BooleanId>,
    pub weight: crate::GeneratedVarId,
}

/// A nonempty inclusive activation pattern.
/// Weights are continuous.
/// The original binary indicators determine the unique pattern at integer points.
#[derive(Clone, Debug)]
pub struct GdpHullPatternMapping {
    pub source: DisjunctionId,
    pub selected: Vec<BooleanId>,
    pub weight: crate::GeneratedVarId,
}

/// Logical decision and its algebraic binary counterpart in a report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdpBooleanMapping {
    pub source: BooleanId,
    pub binary: VarId,
}

/// Generated selection, aggregation and bound rows for a source disjunction.
#[derive(Clone, Debug)]
pub struct GdpDisjunctionArtifacts {
    pub source: DisjunctionId,
    pub constraints: Vec<crate::GeneratedConstraintId>,
    pub method: GdpMethodKind,
}

/// Rows newly emitted for an assertion, including shared predicate definitions.
#[derive(Clone, Debug)]
pub struct GdpLogicalArtifacts {
    pub source: LogicalConstraintId,
    pub constraints: Vec<crate::GeneratedConstraintId>,
}

/// Origin of the nonnegative M used for one side of a conditional row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BigMOrigin {
    Explicit,
    Estimated,
    DisjunctionFallback,
    GlobalFallback,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BigMSide {
    pub value: f64,
    pub origin: BigMOrigin,
}

#[derive(Clone, Debug)]
pub struct GdpBigMTerm {
    pub indicator: BooleanId,
    /// Nonnegative relaxation amount multiplying `1 - indicator` on this side.
    pub lower: Option<f64>,
    pub upper: Option<f64>,
}

/// A generated algebraic row or second-order cone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GdpGeneratedConstraint {
    Algebraic(crate::GeneratedConstraintId),
    SecondOrderCone(crate::GeneratedSocConstraintId),
}

impl GdpGeneratedConstraint {
    #[must_use]
    pub const fn algebraic(self) -> Option<crate::GeneratedConstraintId> {
        match self {
            Self::Algebraic(id) => Some(id),
            Self::SecondOrderCone(_) => None,
        }
    }

    #[must_use]
    pub const fn second_order_cone(self) -> Option<crate::GeneratedSocConstraintId> {
        match self {
            Self::SecondOrderCone(id) => Some(id),
            Self::Algebraic(_) => None,
        }
    }
}

impl From<crate::GeneratedConstraintId> for GdpGeneratedConstraint {
    fn from(id: crate::GeneratedConstraintId) -> Self {
        Self::Algebraic(id)
    }
}

impl From<crate::GeneratedSocConstraintId> for GdpGeneratedConstraint {
    fn from(id: crate::GeneratedSocConstraintId) -> Self {
        Self::SecondOrderCone(id)
    }
}

#[derive(Clone, Debug)]
pub struct GdpRowArtifacts {
    pub source: DisjunctConstraintId,
    pub constraints: Vec<GdpGeneratedConstraint>,
    pub lower_m: Option<BigMSide>,
    pub upper_m: Option<BigMSide>,
    /// Actual child and ancestor relaxation amounts when a side was
    /// tightened hierarchically.
    pub hierarchical_m: Vec<GdpBigMTerm>,
}

/// Generated cones and rows for one conditional explicit cone.
#[derive(Clone, Debug)]
pub struct GdpSocArtifacts {
    pub source: DisjunctSocConstraintId,
    pub constraints: Vec<GdpGeneratedConstraint>,
    /// Head relaxation `M` of a conic Big-M cone `||w|| <= t + M (1 - y)`.
    pub upper_m: Option<BigMSide>,
    pub head_copies: Vec<crate::GeneratedVarId>,
}

/// Planning work across all pending groups, including nested expansion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdpPlanningStatistics {
    /// Row objects built or cloned during planning, including final planned rows.
    pub row_expansions: usize,
    /// Largest private expression arena, including cloned source nodes.
    /// Zero when no private arena was needed. This is not a byte-memory bound.
    pub private_expression_nodes: usize,
}

/// Source-to-generated provenance for a single successful transformation call.
/// Reports returned by reformulation carry the target model's identity.
/// Constructing a report from owned artifact data produces an unbound report.
#[derive(Clone, Debug, Default)]
pub struct GdpReformulationReport(Arc<GdpReformulationReportData>, Option<ModelId>);

impl std::ops::Deref for GdpReformulationReport {
    type Target = GdpReformulationReportData;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for GdpReformulationReport {
    fn deref_mut(&mut self) -> &mut Self::Target {
        Arc::make_mut(&mut self.0)
    }
}

impl From<GdpReformulationReportData> for GdpReformulationReport {
    fn from(data: GdpReformulationReportData) -> Self {
        Self(Arc::new(data), None)
    }
}

impl GdpReformulationReport {
    /// Owning model, or `None` for manually constructed, unbound reports.
    pub const fn model_id(&self) -> Option<ModelId> {
        self.1
    }

    /// Display every generated variable and algebraic row using this model's names.
    /// `Display` on the report itself prints a compact count summary.
    ///
    /// # Panics
    /// Panics for a foreign model. Formatting panics for unknown IDs or conflicting
    /// mutable registry or arena borrows. Unbound reports trust the supplied model.
    #[must_use]
    pub fn display<'a>(
        &'a self,
        model: &'a crate::ModelCore,
    ) -> crate::reformulation::ReformulationDisplay<'a> {
        self.assert_model(model);
        crate::reformulation::ReformulationDisplay::gdp(self, model)
    }

    /// Borrow every auxiliary variable created by this call in registry order.
    /// Source Boolean counterparts are excluded.
    /// The iterator and yielded entries borrow the registry immutably until dropped.
    ///
    /// # Panics
    /// Panics for a foreign model, an unknown variable ID, or a mutably borrowed registry.
    pub fn generated_variables<'model>(
        &self,
        model: &'model crate::ModelCore,
    ) -> impl ExactSizeIterator<Item = Ref<'model, crate::Variable>> + use<'model> {
        self.assert_model(model);
        crate::reformulation::inspection::variables(model, self.0.generated_variables.clone())
    }

    fn assert_model(&self, model: &crate::ModelCore) {
        assert!(
            self.model_id().is_none_or(|owner| owner == model.id()),
            "reformulation report belongs to a different model"
        );
    }

    /// Checked activation handle for a copy at this index in `hull_variables`.
    /// Returns `None` for an invalid index or an unbound report.
    pub fn hull_activation(&self, index: usize) -> Option<GdpHullActivationHandle> {
        Some(GdpHullActivationHandle {
            model_id: self.1?,
            kind: self.hull_variables.get(index)?.activation_kind,
        })
    }

    /// Activation handles in copy order. Unbound reports yield no handles.
    pub fn hull_activations(&self) -> impl Iterator<Item = GdpHullActivationHandle> + '_ {
        self.1.into_iter().flat_map(|model_id| {
            self.hull_variables
                .iter()
                .map(move |copy| GdpHullActivationHandle { model_id, kind: copy.activation_kind })
        })
    }

    #[doc(hidden)]
    pub fn __with_model_id(mut self, model_id: ModelId) -> Self {
        self.1 = Some(model_id);
        self
    }

    /// Consume the report into independently owned artifacts, moving the data
    /// when uniquely held or copying it when other reports still share it.
    pub fn into_owned(self) -> GdpReformulationReportData {
        Arc::unwrap_or_clone(self.0)
    }
}

/// Owned artifact vectors behind a [`GdpReformulationReport`]. Field access and
/// iteration work through the report. Use `into_owned` to move individual fields.
#[derive(Clone, Debug, Default)]
pub struct GdpReformulationReportData {
    pub planning: GdpPlanningStatistics,
    /// Complete appended variable-index range (`VarId::index`), excluding
    /// source Boolean counterparts. Empty when this call creates no variables.
    pub generated_variables: std::ops::Range<usize>,
    /// Complete appended algebraic-row index range (`ConstraintId::index`),
    /// including copy bounds and aggregation rows without a source-row origin.
    pub generated_rows: std::ops::Range<usize>,
    /// Appended SOC-constraint index range (`SocConstraintId::index`).
    pub generated_soc_constraints: std::ops::Range<usize>,
    /// All registered Boolean decisions, including previously transformed ones.
    pub booleans: Vec<GdpBooleanMapping>,
    /// Auxiliary variables created by this call. Boolean counterparts are in `booleans`.
    pub variables: Vec<crate::GeneratedVarId>,
    pub rows: Vec<GdpRowArtifacts>,
    pub soc_constraints: Vec<GdpSocArtifacts>,
    pub disjunctions: Vec<GdpDisjunctionArtifacts>,
    /// Rows newly emitted for each assertion.
    pub logical_constraints: Vec<GdpLogicalArtifacts>,
    pub hull_variables: Vec<GdpHullVariableMapping>,
    pub hull_patterns: Vec<GdpHullPatternMapping>,
    pub hull_branch_sums: Vec<GdpHullBranchSumMapping>,
    pub hull_epigraphs: Vec<GdpHullEpigraphMapping>,
    pub hull_unshifted: Vec<GdpHullUnshiftedMapping>,
    pub hull_quadratic_fallbacks: Vec<GdpHullQuadraticFallback>,
}

impl GdpReformulationReportData {
    pub fn hull_quadratic_losses(&self) -> impl Iterator<Item = &GdpHullQuadraticFallback> {
        self.hull_quadratic_fallbacks.iter().filter(|fallback| fallback.is_loss())
    }
}

/// Owned copy of GDP source records. Later model changes do not affect it.
#[derive(Clone, Debug, Default)]
pub struct GdpSnapshot {
    pub booleans: Vec<BooleanRecord>,
    pub rows: Vec<DisjunctConstraintRecord>,
    pub soc_constraints: Vec<DisjunctSocConstraintRecord>,
    pub disjunctions: Vec<DisjunctionRecord>,
    pub logical_constraints: Vec<LogicalConstraintRecord>,
}

/// Borrowed inspection of GDP source records. Holds an immutable registry borrow
/// until dropped. Use [`Model::gdp_snapshot`](crate::ModelCore::gdp_snapshot) to retain an independent copy.
#[derive(Debug)]
pub struct GdpView<'a> {
    data: Ref<'a, GdpSnapshot>,
}

impl std::ops::Deref for GdpView<'_> {
    type Target = GdpSnapshot;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

/// Named cursors into append-only source registries, shared with planners.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GdpPendingStarts {
    pub rows: usize,
    pub soc_constraints: usize,
    pub disjunctions: usize,
    pub logical_constraints: usize,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct GdpData {
    snapshot: GdpSnapshot,
    reports: Vec<GdpReformulationReport>,
    locked_variables: FxHashSet<VarId>,
    locked_constraints: FxHashSet<ConstraintId>,
    pending_starts: GdpPendingStarts,
    names: FxHashSet<SmolStr>,
    auto_sequences: FxHashMap<(Option<BooleanId>, SmolStr), u64>,
}

impl std::ops::Deref for GdpData {
    type Target = GdpSnapshot;

    fn deref(&self) -> &Self::Target {
        &self.snapshot
    }
}

impl GdpData {
    fn register_boolean(&mut self, name: SmolStr, binary: VarId) {
        self.names.insert(name.clone());
        self.snapshot.booleans.push(BooleanRecord {
            name,
            binary,
            owner: None,
            parent: None,
            state: DisjunctState::Open,
        });
    }

    fn register_disjunction(
        &mut self,
        name: SmolStr,
        branches: &[BooleanHandle<'_>],
        kind: DisjunctionKind,
        parent: Option<BooleanId>,
    ) -> DisjunctionId {
        assert!(!self.names.contains(&name), "GDP name {name:?} already registered");

        if let Some(p) = parent {
            assert!(
                self.snapshot.booleans[p.index()].state == DisjunctState::Open,
                "cannot edit a transformed disjunct"
            );
        }

        for branch in branches {
            let record = &self.snapshot.booleans[branch.id.index()];
            assert!(record.owner.is_none(), "a disjunct can belong to only one disjunction");
            assert!(record.state == DisjunctState::Open, "cannot reuse a transformed disjunct");
            let mut ancestor = parent;

            while let Some(p) = ancestor {
                assert_ne!(p, branch.id, "cyclic GDP nesting");
                ancestor = self.snapshot.booleans[p.index()].parent;
            }
        }

        let id = DisjunctionId(
            u32::try_from(self.snapshot.disjunctions.len()).expect("disjunction ID overflow"),
        );

        for branch in branches {
            self.snapshot.booleans[branch.id.index()].owner = Some(id);
            self.snapshot.booleans[branch.id.index()].parent = parent;
        }

        self.names.insert(name.clone());
        self.snapshot.disjunctions.push(DisjunctionRecord {
            name,
            branches: branches.iter().map(|b| b.id).collect(),
            kind,
            parent,
            state: ReformulationState::Pending,
        });
        id
    }

    fn register_logic(
        &mut self,
        name: SmolStr,
        expression: LogicalExpr,
        parent: Option<BooleanId>,
    ) -> LogicalConstraintId {
        assert!(!self.names.contains(&name), "GDP name {name:?} already registered");

        if let Some(p) = parent {
            assert!(
                self.snapshot.booleans[p.index()].state == DisjunctState::Open,
                "cannot edit a transformed disjunct"
            );
        }

        let id = LogicalConstraintId(
            u32::try_from(self.snapshot.logical_constraints.len())
                .expect("logical constraint ID overflow"),
        );
        self.names.insert(name.clone());
        self.snapshot.logical_constraints.push(LogicalConstraintRecord {
            name,
            expression,
            parent,
            state: ReformulationState::Pending,
        });
        id
    }

    fn register_row(
        &mut self,
        name: SmolStr,
        indicator: BooleanId,
        c: PreparedScalarConstraint,
    ) -> DisjunctConstraintId {
        assert!(
            self.snapshot.booleans[indicator.index()].state == DisjunctState::Open,
            "cannot edit a transformed disjunct"
        );
        assert!(!self.names.contains(&name), "GDP name {name:?} already registered");
        let id = DisjunctConstraintId(
            u32::try_from(self.snapshot.rows.len()).expect("conditional row ID overflow"),
        );
        self.names.insert(name.clone());
        self.snapshot.rows.push(DisjunctConstraintRecord {
            name,
            indicator,
            semantic: c.semantic.into_pair(),
            lhs: c.view.lhs,
            lower: c.view.lower,
            upper: c.view.upper,
            state: ReformulationState::Pending,
        });
        id
    }

    fn register_soc(
        &mut self,
        name: SmolStr,
        indicator: BooleanId,
        kind: crate::SocKind,
        components: crate::SharedSlice<ExprId>,
    ) -> DisjunctSocConstraintId {
        assert!(
            self.snapshot.booleans[indicator.index()].state == DisjunctState::Open,
            "cannot edit a transformed disjunct"
        );
        assert!(!self.names.contains(&name), "GDP name {name:?} already registered");
        crate::soc::assert_soc_dimension(kind, components.len());
        let id = DisjunctSocConstraintId(
            u32::try_from(self.snapshot.soc_constraints.len())
                .expect("conditional cone ID overflow"),
        );
        self.names.insert(name.clone());
        self.snapshot.soc_constraints.push(DisjunctSocConstraintRecord {
            name,
            indicator,
            kind,
            components,
            state: ReformulationState::Pending,
        });
        id
    }

    fn finish(
        &mut self,
        report: GdpReformulationReport,
        variables: Vec<VarId>,
        constraints: Vec<ConstraintId>,
    ) {
        for row in &report.rows {
            let record = &mut self.snapshot.rows[row.source.index()];
            record.state = ReformulationState::Reformulated;
            self.snapshot.booleans[record.indicator.index()].state = DisjunctState::Sealed;
        }

        for cone in &report.soc_constraints {
            let record = &mut self.snapshot.soc_constraints[cone.source.index()];
            record.state = ReformulationState::Reformulated;
            self.snapshot.booleans[record.indicator.index()].state = DisjunctState::Sealed;
        }

        for artifacts in &report.disjunctions {
            let record = &mut self.snapshot.disjunctions[artifacts.source.index()];
            record.state = ReformulationState::Reformulated;

            for &boolean in &record.branches {
                self.snapshot.booleans[boolean.index()].state = DisjunctState::Sealed;
            }

            if let Some(parent) = record.parent {
                self.snapshot.booleans[parent.index()].state = DisjunctState::Sealed;
            }
        }

        for artifacts in &report.logical_constraints {
            let record = &mut self.snapshot.logical_constraints[artifacts.source.index()];
            record.state = ReformulationState::Reformulated;

            if let Some(parent) = record.parent {
                self.snapshot.booleans[parent.index()].state = DisjunctState::Sealed;
            }
        }

        self.locked_variables.extend(variables);
        self.locked_constraints.extend(constraints);
        self.pending_starts = GdpPendingStarts {
            rows: self.rows.len(),
            soc_constraints: self.soc_constraints.len(),
            disjunctions: self.disjunctions.len(),
            logical_constraints: self.logical_constraints.len(),
        };

        if !report.rows.is_empty()
            || !report.soc_constraints.is_empty()
            || !report.disjunctions.is_empty()
            || !report.logical_constraints.is_empty()
        {
            self.reports.push(report);
        }
    }

    /// Whether `report` lists every pending row, cone, disjunction, and logical
    /// constraint exactly once, with no other sources.
    fn covers_pending(&self, report: &GdpReformulationReport) -> bool {
        fn covers(pending: std::ops::Range<usize>, sources: impl Iterator<Item = usize>) -> bool {
            let mut seen = vec![false; pending.len()];
            for source in sources {
                let Some(slot) = source.checked_sub(pending.start).and_then(|i| seen.get_mut(i))
                else {
                    return false;
                };
                if std::mem::replace(slot, true) {
                    return false;
                }
            }

            seen.into_iter().all(|covered| covered)
        }

        let starts = self.pending_starts;
        covers(starts.rows..self.rows.len(), report.rows.iter().map(|a| a.source.index()))
            && covers(
                starts.soc_constraints..self.soc_constraints.len(),
                report.soc_constraints.iter().map(|a| a.source.index()),
            )
            && covers(
                starts.disjunctions..self.disjunctions.len(),
                report.disjunctions.iter().map(|a| a.source.index()),
            )
            && covers(
                starts.logical_constraints..self.logical_constraints.len(),
                report.logical_constraints.iter().map(|a| a.source.index()),
            )
    }

    #[inline]
    pub(crate) fn has_pending(&self) -> bool {
        // Check the cheap incremental assertion path first.
        self.logical_constraints.len() != self.pending_starts.logical_constraints
            || self.rows.len() != self.pending_starts.rows
            || self.soc_constraints.len() != self.pending_starts.soc_constraints
            || self.disjunctions.len() != self.pending_starts.disjunctions
    }

    pub(crate) fn locks_variable(&self, id: VarId) -> bool {
        self.locked_variables.contains(&id)
    }

    pub(crate) fn locks_constraint(&self, id: ConstraintId) -> bool {
        self.locked_constraints.contains(&id)
    }
}

macro_rules! component_lookup {
    ($id_method:ident, $named:ident, $rebind:ident, $field:ident, $id:ident, $handle:ident) => {
        impl ModelCore {
            pub fn $id_method(&self, name: &str) -> Option<$id> {
                self.gdp
                    .borrow()
                    .$field
                    .iter()
                    .position(|r| r.name == name)
                    .and_then(|i| u32::try_from(i).ok())
                    .map($id)
            }

            pub fn $named(&self, name: &str) -> Option<$handle> {
                self.$id_method(name).and_then(|id| self.$rebind(id))
            }

            /// Bind a source ID to this model, including an independent clone.
            /// Numeric IDs are local to a model. This does not validate provenance.
            pub fn $rebind(&self, id: $id) -> Option<$handle> {
                (id.index() < self.gdp.borrow().$field.len())
                    .then_some($handle { id, model_id: self.id() })
            }
        }
    };
}
component_lookup!(
    disjunct_constraint_id,
    disjunct_constraint_handle,
    disjunct_constraint_handle_from_id,
    rows,
    DisjunctConstraintId,
    DisjunctConstraintHandle
);
component_lookup!(
    disjunct_soc_constraint_id,
    disjunct_soc_constraint_handle,
    disjunct_soc_constraint_handle_from_id,
    soc_constraints,
    DisjunctSocConstraintId,
    DisjunctSocConstraintHandle
);
component_lookup!(
    disjunction_id,
    disjunction_handle,
    disjunction_handle_from_id,
    disjunctions,
    DisjunctionId,
    DisjunctionHandle
);
component_lookup!(
    logical_constraint_id,
    logical_constraint_handle,
    logical_constraint_handle_from_id,
    logical_constraints,
    LogicalConstraintId,
    LogicalConstraintHandle
);

fn check_logic(model: &ModelCore, expression: &LogicalExpr) {
    let mut stack = vec![expression];

    while let Some(e) = stack.pop() {
        match e {
            LogicalExpr::Boolean { id, model_id } => {
                assert_eq!(
                    *model_id,
                    model.id(),
                    "logical expression belongs to a different model"
                );
                assert!(id.index() < model.gdp.borrow().booleans.len(), "unknown Boolean ID");
            }
            LogicalExpr::Not(e) => stack.push(e),
            LogicalExpr::And(es)
            | LogicalExpr::Or(es)
            | LogicalExpr::Cardinality { terms: es, .. } => stack.extend(es),
            LogicalExpr::Xor(a, b) | LogicalExpr::Implies(a, b) | LogicalExpr::Iff(a, b) => {
                stack.push(a);
                stack.push(b);
            }
            LogicalExpr::Literal(_) => {}
        }
    }
}

impl ModelCore {
    /// Inspect the logical and conditional source representation.
    pub fn gdp(&self) -> GdpView<'_> {
        GdpView { data: Ref::map(self.gdp.borrow(), |d| &d.snapshot) }
    }

    /// Take an owned snapshot without retaining a borrow of the model registry.
    pub fn gdp_snapshot(&self) -> GdpSnapshot {
        self.gdp.borrow().snapshot.clone()
    }

    // TODO: Add public add_disjunct, add_disjunction and add_logical_constraint
    // methods on Model and DisjunctContext.
    // We can back them by the macro registration paths.

    pub fn boolean_id(&self, name: &str) -> Option<BooleanId> {
        self.gdp
            .borrow()
            .booleans
            .iter()
            .position(|b| b.name == name)
            .and_then(|i| u32::try_from(i).ok())
            .map(BooleanId)
    }

    pub(crate) fn rebind_gdp_logic_identity(&self) {
        let mut gdp = self.gdp.borrow_mut();
        for row in &mut gdp.snapshot.rows {
            row.semantic.function.rebind_model(self.id());
        }
        // Rebind the small report wrappers while retaining shared artifact data.
        for report in &mut gdp.reports {
            report.1 = Some(self.id());
        }
        for record in &mut gdp.snapshot.logical_constraints {
            let mut stack = vec![&mut record.expression];

            while let Some(e) = stack.pop() {
                match e {
                    LogicalExpr::Boolean { model_id, .. } => *model_id = self.id(),
                    LogicalExpr::Not(e) => stack.push(e),
                    LogicalExpr::And(es)
                    | LogicalExpr::Or(es)
                    | LogicalExpr::Cardinality { terms: es, .. } => stack.extend(es),
                    LogicalExpr::Xor(a, b)
                    | LogicalExpr::Implies(a, b)
                    | LogicalExpr::Iff(a, b) => {
                        stack.push(a);
                        stack.push(b);
                    }
                    LogicalExpr::Literal(_) => {}
                }
            }
        }
    }

    /// Register a logical decision and its algebraic binary counterpart.
    ///
    /// # Panics
    /// Panics for duplicate GDP names or numeric ID exhaustion.
    #[doc(hidden)]
    pub(crate) fn __untyped_add_boolean(&self, name: impl Into<SmolStr>) -> BooleanHandle<'_> {
        let name = name.into();
        assert!(!self.gdp.borrow().names.contains(&name), "GDP name {name:?} already registered");
        let index = u32::try_from(self.gdp.borrow().booleans.len()).expect("Boolean ID overflow");
        let binary_name = self.__gdp_unique_variable_name(&format!("__oximo_gdp_boolean{index}"));
        let binary =
            self.__untyped_var(binary_name).binary().build().var_id().expect("binary variable");
        self.gdp.borrow_mut().register_boolean(name, binary);
        BooleanHandle::new(self, BooleanId(index))
    }

    /// Rebind a numeric Boolean ID to this model, including an independent clone.
    ///
    /// # Panics
    /// Panics if the ID is not registered on this model.
    pub(crate) fn boolean_handle(&self, id: BooleanId) -> BooleanHandle<'_> {
        assert!(id.index() < self.gdp.borrow().booleans.len(), "unknown Boolean ID");
        BooleanHandle::new(self, id)
    }

    pub(crate) fn boolean_handle_by_name(&self, name: &str) -> Option<BooleanHandle<'_>> {
        self.boolean_id(name).and_then(|id| self.boolean_handle_from_id(id))
    }

    /// Bind a model-local numeric ID without panicking for an unknown ID.
    pub(crate) fn boolean_handle_from_id(&self, id: BooleanId) -> Option<BooleanHandle<'_>> {
        (id.index() < self.gdp.borrow().booleans.len()).then_some(BooleanHandle::new(self, id))
    }

    #[doc(hidden)]
    pub fn __gdp_context<'a, T: Target>(
        &'a self,
        indicator: BooleanHandle<'a, T>,
    ) -> DisjunctContext<'a, T> {
        assert_eq!(indicator.model_id(), self.id(), "foreign GDP indicator");
        indicator.context()
    }

    #[doc(hidden)]
    pub(crate) fn __untyped_gdp_disjunction<'a>(
        &'a self,
        name: impl Into<SmolStr>,
        branches: impl IntoIterator<Item = BooleanHandle<'a>>,
        kind: DisjunctionKind,
    ) -> DisjunctionHandle {
        self.register_disjunction(name.into(), branches.into_iter().collect(), kind, None)
    }

    fn register_disjunction(
        &self,
        name: SmolStr,
        branches: Vec<BooleanHandle<'_>>,
        kind: DisjunctionKind,
        parent: Option<BooleanId>,
    ) -> DisjunctionHandle {
        assert!(!branches.is_empty(), "a disjunction must have at least one branch");
        let mut seen = FxHashSet::default();

        for branch in &branches {
            assert_eq!(branch.model_id(), self.id(), "foreign disjunction branch");
            assert!(seen.insert(branch.id), "duplicate disjunction branch");
        }

        let id = self.gdp.borrow_mut().register_disjunction(name, &branches, kind, parent);
        DisjunctionHandle { id, model_id: self.id() }
    }

    pub(crate) fn __untyped_gdp_logic(
        &self,
        name: impl Into<SmolStr>,
        expression: impl Into<LogicalExpr>,
    ) -> LogicalConstraintHandle {
        self.register_logic(name.into(), expression.into(), None)
    }

    fn register_logic(
        &self,
        name: SmolStr,
        expression: LogicalExpr,
        parent: Option<BooleanId>,
    ) -> LogicalConstraintHandle {
        check_logic(self, &expression);
        let id = self.gdp.borrow_mut().register_logic(name, expression, parent);
        LogicalConstraintHandle { id, model_id: self.id() }
    }

    #[doc(hidden)]
    pub fn __gdp_family_over<K: FromIndexKey, T>(
        &self,
        prefix: &str,
        set: &Set<K>,
        mut rule: impl FnMut(K, String) -> T,
    ) -> GdpFamily<K, T> {
        set.data().assert_distinct_keys();
        let values = set
            .iter_ref()
            .map(|key| rule(K::from_key_ref(key), format!("{prefix}[{key}]")))
            .collect();
        GdpFamily { values, set: Arc::clone(set.data()), marker: PhantomData }
    }

    #[doc(hidden)]
    pub fn __gdp_pending_starts(&self) -> GdpPendingStarts {
        self.gdp.borrow().pending_starts
    }

    #[doc(hidden)]
    pub fn __gdp_auto_name(&self, prefix: &str) -> String {
        self.next_gdp_auto_name(prefix, None)
    }

    fn next_gdp_auto_name(&self, prefix: &str, parent: Option<BooleanId>) -> String {
        let mut data = self.gdp.borrow_mut();
        let key = (parent, SmolStr::new(prefix));
        loop {
            let sequence = data.auto_sequences.entry(key.clone()).or_default();
            let name = format!("_{prefix}{sequence}");
            *sequence = sequence.checked_add(1).expect("GDP name space exhausted");
            let scoped_name = parent.map_or_else(
                || name.clone(),
                |id| format!("{}::{name}", data.snapshot.booleans[id.index()].name),
            );

            if !data.names.contains(scoped_name.as_str()) {
                return name;
            }
        }
    }

    pub fn gdp_reformulations(&self) -> Ref<'_, [GdpReformulationReport]> {
        Ref::map(self.gdp.borrow(), |d| d.reports.as_slice())
    }

    #[doc(hidden)]
    pub fn __gdp_clone(&self) -> ModelCore {
        self.clone_preserving_ids_with_capacity(0, 0, 0)
    }

    #[doc(hidden)]
    pub fn __gdp_reserve(&self, variables: usize, constraints: usize, nodes: usize) {
        self.variables.borrow_mut().reserve(variables);
        self.var_names.borrow_mut().reserve(variables);
        self.constraints.borrow_mut().reserve(constraints);
        self.constraint_names_mut().reserve(constraints);
        self.arena.borrow_mut().__reserve_nodes(nodes);
    }

    /// Record a completed GDP reformulation. Used by `oximo-gdp`.
    ///
    /// This hook is trusted and cannot verify that the reported artifacts
    /// correctly reformulate their sources. Only `oximo-gdp` should call it.
    ///
    /// # Panics
    /// Panics before modifying the model if `report` does not list every pending
    /// GDP row, cone, disjunction, and logical constraint exactly once, or if any
    /// variable in `variables` does not belong to the model.
    #[doc(hidden)]
    pub fn __gdp_finish(
        &self,
        report: GdpReformulationReport,
        variables: Vec<VarId>,
        parameters: Vec<ParamId>,
        constraints: Vec<ConstraintId>,
    ) {
        assert!(
            self.gdp.borrow().covers_pending(&report),
            "a GDP reformulation report must name every pending GDP source exactly once, \
             and no other source"
        );
        let num_variables = self.num_variables();
        assert!(
            variables.iter().all(|id| id.index() < num_variables),
            "a GDP reformulation report names a variable the model does not have"
        );
        self.lock_bound_parameters(variables.iter().copied(), "GDP");
        self.gdp.borrow_mut().finish(report, variables, constraints);
        self.arena.borrow_mut().__lock_parameters(parameters);
    }

    #[doc(hidden)]
    pub fn __gdp_unique_variable_name(&self, base: &str) -> String {
        crate::reformulation::helpers::unique_variable_name(self, base).to_string()
    }
}

impl ReformulatedModel {
    /// Complete GDP reformulation history carried by this transformed model.
    #[must_use]
    pub fn gdp_reformulations(&self) -> Ref<'_, [GdpReformulationReport]> {
        self.model().gdp_reformulations()
    }
}

/// Constraint receiver for a disjunct block.
/// This does not dereference to `Model`, so variables and
/// objectives cannot accidentally become conditional.
///
/// Rows and cones added here need the same function-in-set support from the
/// target `T` as rows added to the model.
pub struct DisjunctContext<'a, T: Target = Untyped> {
    model: &'a ModelCore,
    indicator: BooleanId,
    target: PhantomData<fn() -> T>,
}

impl<T: Target> Clone for DisjunctContext<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Target> Copy for DisjunctContext<'_, T> {}

impl<T: Target> std::fmt::Debug for DisjunctContext<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DisjunctContext")
            .field("model", &self.model)
            .field("indicator", &self.indicator)
            .finish()
    }
}

impl<'a, T: Target> DisjunctContext<'a, T> {
    fn qualify(&self, name: &str) -> String {
        format!("{}::{name}", self.model.gdp.borrow().booleans[self.indicator.index()].name)
    }

    #[doc(hidden)]
    pub fn __sum_context(&self) -> &'a ExprArenaCell {
        self.model.__sum_context()
    }

    /// Register a conditional scalar row, with names scoped to this disjunct.
    ///
    /// # Panics
    /// Panics for foreign expressions, duplicate names, invalid bounds, ID
    /// exhaustion, or edits to an already transformed disjunct.
    pub fn add_constraint<C: ScalarConstraintInput>(
        &self,
        name: impl Into<SmolStr>,
        c: C,
    ) -> DisjunctConstraintHandle
    where
        T: Supports<C::Function, C::Set>,
    {
        self.row(name, c)
    }

    fn row(
        &self,
        name: impl Into<SmolStr>,
        c: impl ScalarConstraintInput,
    ) -> DisjunctConstraintHandle {
        let c = c.into_scalar_input();
        c.validate(self.model.id(), self.model.arena.__node_count());
        let name = SmolStr::new(self.qualify(&name.into()));
        let id = self.model.gdp.borrow_mut().register_row(name, self.indicator, c);
        DisjunctConstraintHandle { id, model_id: self.model.id() }
    }

    #[doc(hidden)]
    pub fn __add_constraint_auto<C: ScalarConstraintInput>(&self, c: C) -> DisjunctConstraintHandle
    where
        T: Supports<C::Function, C::Set>,
    {
        self.row(self.__gdp_auto_name("c"), c)
    }

    /// Register a conditional explicit cone `||terms||_2 <= t`, with names
    /// scoped to this disjunct.
    ///
    /// # Panics
    /// Panics under the conditions of [`Model::add_soc_constraint`](crate::Model::add_soc_constraint), for
    /// duplicate GDP names, or for edits to an already transformed disjunct.
    pub fn add_soc_constraint<A: IntoAffineFunction<'a>, B: SocMember<'a>>(
        &self,
        name: impl Into<SmolStr>,
        terms: impl IntoIterator<Item = A>,
        t: B,
    ) -> DisjunctSocConstraintHandle
    where
        T: Supports<VectorAffineData, SecondOrderCone>,
    {
        self.cone(name, terms, t)
    }

    /// Register a conditional rotated cone `||terms||_2^2 <= 2 u v`,
    /// `u, v >= 0`, with names scoped to this disjunct.
    ///
    /// # Panics
    /// Panics under the conditions of [`Self::add_soc_constraint`].
    pub fn add_rotated_soc_constraint<
        A: IntoAffineFunction<'a>,
        U: SocMember<'a>,
        V: SocMember<'a>,
    >(
        &self,
        name: impl Into<SmolStr>,
        terms: impl IntoIterator<Item = A>,
        u: U,
        v: V,
    ) -> DisjunctSocConstraintHandle
    where
        T: Supports<VectorAffineData, RotatedSecondOrderCone>,
    {
        self.cone(name, terms, RotatedHead(u, v))
    }

    /// Backs `soc_constraint!` inside a disjunct body.
    #[doc(hidden)]
    pub fn __add_soc_constraint_head<A: IntoAffineFunction<'a>, B: SocHeadInput<'a>>(
        &self,
        name: impl Into<SmolStr>,
        terms: impl IntoIterator<Item = A>,
        head: B,
    ) -> DisjunctSocConstraintHandle
    where
        T: Supports<VectorAffineData, B::Set>,
    {
        self.cone(name, terms, head)
    }

    fn cone<A: IntoAffineFunction<'a>, B: SocHeadInput<'a>>(
        &self,
        name: impl Into<SmolStr>,
        terms: impl IntoIterator<Item = A>,
        head: B,
    ) -> DisjunctSocConstraintHandle {
        let name = SmolStr::new(self.qualify(&name.into()));
        let pending = crate::model::PendingSoc::new(name, terms, head, &self.model.arena);
        let id = self.model.gdp.borrow_mut().register_soc(
            pending.name,
            self.indicator,
            pending.kind,
            pending.components,
        );
        DisjunctSocConstraintHandle { id, model_id: self.model.id() }
    }

    #[doc(hidden)]
    pub fn __add_soc_constraint_auto<A: IntoAffineFunction<'a>, B: SocHeadInput<'a>>(
        &self,
        terms: impl IntoIterator<Item = A>,
        head: B,
    ) -> DisjunctSocConstraintHandle
    where
        T: Supports<VectorAffineData, B::Set>,
    {
        self.cone(self.__gdp_auto_name("soc"), terms, head)
    }

    #[doc(hidden)]
    pub fn __add_soc_constraints_over<K, I, A, B>(
        &self,
        prefix: &str,
        set: &Set<K>,
        rule: impl Fn(K) -> (I, B),
    ) -> GdpFamily<K, DisjunctSocConstraintHandle>
    where
        K: FromIndexKey,
        I: IntoIterator<Item = A>,
        A: IntoAffineFunction<'a>,
        B: SocHeadInput<'a>,
        T: Supports<VectorAffineData, B::Set>,
    {
        self.model.__gdp_family_over(prefix, set, |k, name| {
            let (terms, head) = rule(k);
            self.cone(name, terms, head)
        })
    }

    #[doc(hidden)]
    pub fn __add_range<D: FunctionDegree, B1: IntoRhs<'a, D>, B2: IntoRhs<'a, D>>(
        &self,
        name: &str,
        mid: Expr<'a, D>,
        lo: B1,
        hi: B2,
    ) -> GdpRangeHandles
    where
        T: crate::target::SupportsRange<'a, D, B1, B2, crate::target::DisjunctRange>,
    {
        self.range(name, mid, lo, hi)
    }

    fn range<D: FunctionDegree, B1: IntoRhs<'a, D>, B2: IntoRhs<'a, D>>(
        &self,
        name: &str,
        mid: Expr<'a, D>,
        lo: B1,
        hi: B2,
    ) -> GdpRangeHandles {
        if let (Some(lower), Some(upper)) = (lo.const_bound(), hi.const_bound()) {
            GdpRangeHandles::Interval(self.row(
                name,
                crate::Constraint::new(mid.into_function(), crate::Interval { lower, upper }),
            ))
        } else {
            GdpRangeHandles::Split {
                lower: self.row(format!("{name}_lo"), mid.clone().ge(lo)),
                upper: self.row(format!("{name}_hi"), mid.le(hi)),
            }
        }
    }

    #[doc(hidden)]
    pub fn __add_range_auto<D: FunctionDegree, B1: IntoRhs<'a, D>, B2: IntoRhs<'a, D>>(
        &self,
        mid: Expr<'a, D>,
        lo: B1,
        hi: B2,
    ) -> GdpRangeHandles
    where
        T: crate::target::SupportsRange<'a, D, B1, B2, crate::target::DisjunctRange>,
    {
        if lo.const_bound().is_some() && hi.const_bound().is_some() {
            self.range(&self.__gdp_auto_name("c"), mid, lo, hi)
        } else {
            GdpRangeHandles::Split {
                lower: self.row(self.__gdp_auto_name("c"), mid.clone().ge(lo)),
                upper: self.row(self.__gdp_auto_name("c"), mid.le(hi)),
            }
        }
    }

    #[doc(hidden)]
    pub fn __add_constraints_over<K: FromIndexKey, C: ScalarConstraintInput>(
        &self,
        prefix: &str,
        set: &Set<K>,
        rule: impl Fn(K) -> C,
    ) -> GdpFamily<K, DisjunctConstraintHandle>
    where
        T: Supports<C::Function, C::Set>,
    {
        self.model.__gdp_family_over(prefix, set, |k, name| self.row(name, rule(k)))
    }

    #[doc(hidden)]
    pub fn __add_range_constraints_over<
        K: FromIndexKey,
        D: FunctionDegree,
        B1: IntoRhs<'a, D>,
        B2: IntoRhs<'a, D>,
    >(
        &self,
        prefix: &str,
        set: &Set<K>,
        rule: impl Fn(K) -> (Expr<'a, D>, B1, B2),
    ) -> GdpFamily<K, GdpRangeHandles>
    where
        T: crate::target::SupportsRange<'a, D, B1, B2, crate::target::DisjunctRange>,
    {
        self.model.__gdp_family_over(prefix, set, |k, name| {
            let (mid, lo, hi) = rule(k);
            self.range(&name, mid, lo, hi)
        })
    }

    #[doc(hidden)]
    pub fn __gdp_family_over<K: FromIndexKey, V>(
        &self,
        prefix: &str,
        set: &Set<K>,
        rule: impl FnMut(K, String) -> V,
    ) -> GdpFamily<K, V> {
        self.model.__gdp_family_over(prefix, set, rule)
    }

    #[doc(hidden)]
    pub fn __gdp_auto_name(&self, prefix: &str) -> String {
        self.model.next_gdp_auto_name(prefix, Some(self.indicator))
    }

    /// Register a logical decision with a name scoped to this disjunct.
    ///
    /// # Panics
    /// Panics for duplicate names, ID exhaustion, or a transformed context.
    pub fn add_boolean(&self, name: impl Into<SmolStr>) -> BooleanHandle<'a, T>
    where
        T: Supports<SingleVariable, Binary>,
    {
        assert!(
            self.model.gdp.borrow().booleans[self.indicator.index()].state == DisjunctState::Open,
            "cannot edit a transformed disjunct"
        );
        self.model.__untyped_add_boolean(self.qualify(&name.into())).with_target()
    }

    #[doc(hidden)]
    pub fn __gdp_disjunct(
        &self,
        name: impl Into<SmolStr>,
        rule: impl FnOnce(DisjunctContext<'a, T>),
    ) -> BooleanHandle<'a, T>
    where
        T: Supports<SingleVariable, Binary>,
    {
        let indicator = self.add_boolean(name);
        rule(indicator.context());
        indicator
    }

    #[doc(hidden)]
    pub fn __gdp_disjunction(
        &self,
        name: impl Into<SmolStr>,
        branches: impl IntoIterator<Item = BooleanHandle<'a, T>>,
        kind: DisjunctionKind,
    ) -> DisjunctionHandle
    where
        T: Supports<SingleVariable, Binary>,
    {
        self.model.register_disjunction(
            self.qualify(&name.into()).into(),
            branches.into_iter().map(BooleanHandle::untyped).collect(),
            kind,
            Some(self.indicator),
        )
    }

    #[doc(hidden)]
    pub fn __gdp_logic(
        &self,
        name: impl Into<SmolStr>,
        expression: impl Into<LogicalExpr>,
    ) -> LogicalConstraintHandle
    where
        T: Supports<SingleVariable, Binary>,
    {
        self.model.register_logic(
            self.qualify(&name.into()).into(),
            expression.into(),
            Some(self.indicator),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_finish_report_must_cover_every_pending_source() {
        use crate::prelude::*;
        let model = Model::untyped("pending");
        variable!(model, x);
        let a = disjunct!(model, a, |d| {
            constraint!(d, x >= 1.0);
        });
        let b = disjunct!(model, b, |d| {
            constraint!(d, x <= 0.0);
        });
        disjunction!(model, choose, [a, b]);
        let forged = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            model.__gdp_finish(GdpReformulationReport::default(), vec![], vec![], vec![]);
        }));
        assert!(forged.is_err());
        assert!(model.has_unreformulated_gdp());
    }

    #[test]
    fn a_finish_report_naming_a_source_twice_or_out_of_range_changes_nothing() {
        use crate::prelude::*;
        let model = Model::untyped("malformed report");
        variable!(model, x);
        disjunct!(model, a, |d| {
            constraint!(d, x >= 1.0);
        });
        let row = |index| GdpRowArtifacts {
            source: DisjunctConstraintId(index),
            constraints: Vec::new(),
            lower_m: None,
            upper_m: None,
            hierarchical_m: Vec::new(),
        };
        for rows in [vec![row(0), row(0)], vec![row(0), row(7)]] {
            let report: GdpReformulationReport =
                GdpReformulationReportData { rows, ..Default::default() }.into();
            let forged = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                model.__gdp_finish(report, vec![], vec![], vec![]);
            }));
            assert!(forged.is_err());
            assert!(model.has_unreformulated_gdp());
            assert_eq!(
                model.gdp().rows[0].state,
                ReformulationState::Pending,
                "the malformed report changed the model"
            );
        }
    }

    #[test]
    #[expect(
        clippy::redundant_clone,
        reason = "the regression verifies Clone preserves logical expressions"
    )]
    fn logical_clone_preserves_variants_child_order_and_provenance() {
        let model = crate::Model::untyped("logical cloning");
        let a = model.add_boolean("a");
        let b = model.add_boolean("b");
        let expression = logical_and([
            a.into(),
            true.into(),
            !b,
            a ^ b,
            implies(a, !b),
            iff(b, a),
            logical_or([b, a]),
            logical_and(std::iter::empty::<bool>()),
            logical_or(std::iter::empty::<bool>()),
            exactly(2, [a, a, b]),
            at_most(1, [a, b]),
            at_least(0, [b, a]),
        ]);
        assert_eq!(format!("{:?}", expression.clone()), format!("{expression:?}"));
    }

    #[test]
    fn mixed_deep_logical_trees_clone_and_drop_on_a_small_stack() {
        std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn(|| {
                let model = crate::Model::untyped("mixed deep logic");
                let a = model.add_boolean("a");
                let b = model.add_boolean("b");
                let mut expression: LogicalExpr = a.into();

                for index in 0..20_000 {
                    expression = match index % 7 {
                        0 => !expression,
                        1 => logical_and([expression, a.into()]),
                        2 => logical_or([b.into(), expression]),
                        3 => expression ^ a,
                        4 => implies(a, expression),
                        5 => iff(expression, b),
                        _ => exactly(index % 3, [expression, a.into(), false.into()]),
                    };
                }

                let mut copy = expression.clone();
                copy.clone_from(&expression);
                drop(expression);
                drop(copy);
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
