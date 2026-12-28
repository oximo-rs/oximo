//! Compile-time solver targets and function-in-set support declarations.
//!
//! A backend declares how each function-in-set pair reaches the solver by
//! implementing [`Supports<F, S>`] with one of these routes.
//!
//! - [`Native`]: the backend accepts the pair as is.
//! - [`NativeIf<C>`]: the backend accepts the pair if the solve-time
//!   [`Condition`] `C` holds, for example, cone recognition.
//! - [`After<R>`]: the backend needs the pair reformulated by [`Reformulation`]
//!   `R`. The user must call the reformulation method before solving. Otherwise,
//!   solving fails, identifying the unsupported pair.
//! - [`NativeIfElse<C, R>`]: the backend accepts the pair when `C` holds
//!   and otherwise requires reformulation with `R`.
//!
//! A pair without a `Supports` implementation is unsupported. Typed models
//! reject unsupported pairs at compile time. Backends are also [`Target`]s.
//!
//! [`Untyped`] accepts all pairs and defers support checks until solving.

use std::marker::PhantomData;

use crate::constraint::{ConstantRhs, ExpressionRhs, IntoRhs};
use crate::function_set::{FunctionDegree, GreaterThan, Interval, LessThan};

mod private {
    /// Seals [`Covers`](super::Covers), preventing implementations outside this crate.
    #[derive(Debug)]
    pub struct Token;

    pub trait Sealed {}
    impl Sealed for super::Untyped {}

    /// Indices a tuple member may cover in a backend.
    /// [`Any`](super::index::Any) is excluded, so an `Untyped` member covers nothing.
    #[diagnostic::on_unimplemented(
        message = "the model's target does not include this solver",
        label = "an `Untyped` tuple member covers no backend",
        note = "add the solver to the target tuple, or use `Model::into_untyped` to check when solving"
    )]
    pub trait MemberIndex {}
    impl MemberIndex for super::index::Itself {}
    impl MemberIndex for super::index::Handle {}
    impl<I> MemberIndex for super::index::First<I> {}
    impl<I> MemberIndex for super::index::Second<I> {}
    impl<I> MemberIndex for super::index::Third<I> {}
    impl<I> MemberIndex for super::index::Fourth<I> {}
}

/// A compile-time solver target:
/// - [`Untyped`],
/// - a backend,
/// - a tuple of up four backends.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a solver target",
    note = "targets are `Untyped`, backends declared with `oximo_solver::profile!`, and tuples of up to four backends"
)]
pub trait Target: 'static {}

/// Accepts every function-in-set pair and defers support checks until solving.
#[derive(Clone, Copy, Debug)]
pub enum Untyped {}
impl Target for Untyped {}

/// Implemented only by [`Untyped`] for operations without a compile-time pair.
///
/// Extension traits can use `T: IsUntyped` to restrict methods to untyped models
/// and report the missing bound on typed models.
#[diagnostic::on_unimplemented(
    message = "this operation needs an untyped model, not one targeting `{Self}`",
    label = "carries no compile-time function-in-set pair",
    note = "call `Model::into_untyped` first, or use the typed registration methods"
)]
pub trait IsUntyped: Target + Sized + private::Sealed {}

impl IsUntyped for Untyped {}

/// A solve-time condition attached to a [`NativeIf`] route.
pub trait Condition: 'static {
    const INFO: ConditionInfo;
}

/// Documentation and diagnostics for a [`Condition`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConditionInfo {
    pub name: &'static str,
    pub description: &'static str,
    pub resolution: ConditionResolution,
}

/// Determines how a solve-time check resolves a [`Condition`] for a pair
/// declared `native if` that condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConditionResolution {
    /// The requirement alternative must support the classified or recognized
    /// form of the pair.
    ByAlternative,
    /// The backend's option-dependent profile resolves the pair to a concrete
    /// route or removes it.
    ByProfile,
    /// The backend validates the condition when solving, so the pair counts
    /// as supported.
    ByBackend,
}

/// An explicit reformulation represented by a type.
///
/// Declares the pairs it emits, allowing a backend to accept the original pair
/// only if it supports every emitted pair.
pub trait Reformulation: 'static {
    type Emits: PairList;
    const INFO: ReformulationInfo;
}

/// Documentation and diagnostics for a [`Reformulation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReformulationInfo {
    pub name: &'static str,
    pub apply: &'static str,
    pub copy: &'static str,
}

/// Describes at runtime how a pair reaches the solver, for docs and diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteKind {
    Native,
    NativeIf(ConditionInfo),
    After(ReformulationInfo),
    NativeIfElse(ConditionInfo, ReformulationInfo),
    /// Checked only when solving, for [`Untyped`] and tuple targets.
    Deferred,
}

impl RouteKind {
    /// The route of a dynamic-degree scalar function in a set where affine
    /// functions take this route, as [`Route::Dynamic`] at the type level.
    #[must_use]
    pub const fn dynamic(self) -> Self {
        let degree = <conditions::RuntimeDegree as Condition>::INFO;
        match self {
            Self::Native | Self::NativeIf(_) => Self::NativeIf(degree),
            Self::After(reformulation) | Self::NativeIfElse(_, reformulation) => {
                Self::NativeIfElse(degree, reformulation)
            }
            Self::Deferred => Self::Deferred,
        }
    }
}

/// A type-level route. See the [module documentation](self).
pub trait Route: 'static {
    const KIND: RouteKind;
    /// The route of a dynamic-degree scalar function in a set where affine
    /// functions take this route.
    type Dynamic: Route;
}

/// Routes that reach the solver without an explicit reformulation.
pub trait Direct: Route {}

/// The backend accepts the pair as is.
#[derive(Clone, Copy, Debug)]
pub enum Native {}

/// The backend accepts the pair when the solve-time condition `C` holds.
#[derive(Debug)]
pub struct NativeIf<C: Condition>(PhantomData<fn() -> C>);

/// The user must apply the explicit reformulation `R` before solving.
#[derive(Debug)]
pub struct After<R: Reformulation>(PhantomData<fn() -> R>);

/// Native when `C` holds, otherwise the user must apply `R` before solving.
#[derive(Debug)]
pub struct NativeIfElse<C: Condition, R: Reformulation>(PhantomData<fn() -> (C, R)>);

/// Checked when solving. The route of [`Untyped`] targets.
#[derive(Clone, Copy, Debug)]
pub enum Deferred {}

/// The joint route of a tuple target member pair.
#[derive(Debug)]
pub struct Joint<A, B>(PhantomData<fn() -> (A, B)>);

impl Route for Native {
    const KIND: RouteKind = RouteKind::Native;
    type Dynamic = NativeIf<conditions::RuntimeDegree>;
}
impl Direct for Native {}
impl<C: Condition> Route for NativeIf<C> {
    const KIND: RouteKind = RouteKind::NativeIf(C::INFO);
    type Dynamic = NativeIf<conditions::RuntimeDegree>;
}
impl<C: Condition> Direct for NativeIf<C> {}
impl<R: Reformulation> Route for After<R> {
    const KIND: RouteKind = RouteKind::After(R::INFO);
    type Dynamic = NativeIfElse<conditions::RuntimeDegree, R>;
}
impl<C: Condition, R: Reformulation> Route for NativeIfElse<C, R> {
    const KIND: RouteKind = RouteKind::NativeIfElse(C::INFO, R::INFO);
    type Dynamic = NativeIfElse<conditions::RuntimeDegree, R>;
}
impl Route for Deferred {
    const KIND: RouteKind = RouteKind::Deferred;
    type Dynamic = Deferred;
}
impl Direct for Deferred {}
impl<A: Route, B: Route> Route for Joint<A, B> {
    /// [`Native`] when every member is native, otherwise [`Deferred`].
    const KIND: RouteKind = match (A::KIND, B::KIND) {
        (RouteKind::Native, RouteKind::Native) => RouteKind::Native,
        _ => RouteKind::Deferred,
    };
    type Dynamic = Joint<A::Dynamic, B::Dynamic>;
}
impl<A: Direct, B: Direct> Direct for Joint<A, B> {}

/// A function-in-set pair at the type level.
#[derive(Debug)]
pub struct Pair<F, S>(PhantomData<fn() -> (F, S)>);

/// A tuple of up to eight [`Pair`]s, for example a [`Reformulation`]'s output.
pub trait PairList: 'static {}

/// Whether the target `T` supports the function-in-set pair `F`-in-`S`.
///
/// `F` is the owned function type (`Function::Owned`), such as
/// `ScalarFunctionData<Affine>`, and `S` is the set type.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot solve `{F}`-in-`{S}`",
    label = "no native support and no explicit reformulation into supported pairs",
    note = "see the generated support table in the documentation of `{Self}`",
    note = "or build the model with `Model::untyped` to defer the check to solve time"
)]
pub trait Supports<F: 'static, S: 'static>: Target {
    /// How this pair reaches the solver.
    type Route: Route;
}

impl<F: 'static, S: 'static> Supports<F, S> for Untyped {
    type Route = Deferred;
}

/// Whether `T` accepts every pair of the list without a further reformulation.
#[diagnostic::on_unimplemented(
    message = "`{Self}` does not directly support every pair in `{L}`",
    label = "a declared reformulation emits a pair this target cannot solve"
)]
pub trait SupportsAll<L: PairList>: Target {}

impl PairList for () {}
impl<T: Target> SupportsAll<()> for T {}

/// Whether `T` accepts every pair the explicit reformulation `R` emits, so a
/// typed model may apply `R`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot apply the reformulation `{R}`",
    label = "the reformulation emits a pair this target cannot solve"
)]
pub trait CanApply<R: Reformulation>: SupportsAll<R::Emits> {}

impl<T: SupportsAll<R::Emits>, R: Reformulation> CanApply<R> for T {}

/// The scalar sets whose dynamic-degree functions are classified when
/// solving. `profile!` admits `ScalarDynamic`, `AnyScalar` and `ScalarConstant`
/// functions in these sets wherever it admits `ScalarAffine`.
pub trait DynamicScalarSet: 'static {}

macro_rules! pair_lists {
    ($(($($f:ident $s:ident),+)),+ $(,)?) => {$(
        impl<$($f: 'static, $s: 'static),+> PairList for ($(Pair<$f, $s>,)+) {}
        impl<T: Target, $($f: 'static, $s: 'static),+> SupportsAll<($(Pair<$f, $s>,)+)> for T
        where
            $(T: Supports<$f, $s, Route: Direct>,)+
        {
        }
    )+};
}

pair_lists!(
    (F1 S1),
    (F1 S1, F2 S2),
    (F1 S1, F2 S2, F3 S3),
    (F1 S1, F2 S2, F3 S3, F4 S4),
    (F1 S1, F2 S2, F3 S3, F4 S4, F5 S5),
    (F1 S1, F2 S2, F3 S3, F4 S4, F5 S5, F6 S6),
    (F1 S1, F2 S2, F3 S3, F4 S4, F5 S5, F6 S6, F7 S7),
    (F1 S1, F2 S2, F3 S3, F4 S4, F5 S5, F6 S6, F7 S7, F8 S8),
);

/// Range rows registered on a model (see [`SupportsRange`]).
#[derive(Debug)]
pub enum ModelRange {}

/// Range rows registered in a GDP disjunct (see [`SupportsRange`]).
#[derive(Debug)]
pub enum DisjunctRange {}

/// Whether `T` supports the rows of the range `lo <= mid <= hi`, with `mid` of
/// degree `D` and bounds `B1`, `B2`.
///
/// Row registration depends on the bounds' [`IntoRhs::Kind`].
/// Constant bounds register one `Interval` row when `mid` is affine.
/// Constant, variable, parameter, and affine middles always use this form.
/// Other middles are classified when added. They register either split
/// `GreaterThan` and `LessThan` rows of their degree, or one `Interval` row
/// if classified as affine. The latter is checked as affine when solving.
///
/// A disjunct (`Rows = DisjunctRange`) always keeps constant bounds as one
/// `Interval` row.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot solve the rows of this range constraint",
    label = "a row this range registers has no route on the target",
    note = "constant bounds on an affine middle register one `Interval` row; other ranges register `GreaterThan` and `LessThan` rows"
)]
pub trait SupportsRange<
    'a,
    D: FunctionDegree,
    B1: IntoRhs<'a, D>,
    B2: IntoRhs<'a, D>,
    Rows = ModelRange,
    K = (<B1 as IntoRhs<'a, D>>::Kind, <B2 as IntoRhs<'a, D>>::Kind),
>: Target
{
}

impl<'a, T, D, B1, B2, Rows> SupportsRange<'a, D, B1, B2, Rows, (ConstantRhs, ConstantRhs)> for T
where
    T: ConstantRange<D, Rows>,
    D: FunctionDegree,
    B1: IntoRhs<'a, D>,
    B2: IntoRhs<'a, D>,
{
}

macro_rules! symbolic_ranges {
    ($(($lower:ty, $upper:ty)),+ $(,)?) => {$(
        impl<'a, T, D, B1, B2, Rows> SupportsRange<'a, D, B1, B2, Rows, ($lower, $upper)> for T
        where
            T: Supports<<B1::Degree as FunctionDegree>::OwnedRelation, GreaterThan>
                + Supports<<B2::Degree as FunctionDegree>::OwnedRelation, LessThan>,
            D: FunctionDegree,
            B1: IntoRhs<'a, D>,
            B2: IntoRhs<'a, D>,
        {
        }
    )+};
}

symbolic_ranges!(
    (ConstantRhs, ExpressionRhs),
    (ExpressionRhs, ConstantRhs),
    (ExpressionRhs, ExpressionRhs),
);

mod range_rows {
    use super::{FunctionDegree, Target};

    /// The rows of a range with constant bounds and a middle of degree `D`
    /// (see [`SupportsRange`](super::SupportsRange)).
    pub trait ConstantRange<D: FunctionDegree, Rows>: Target {}
}
use range_rows::ConstantRange;

impl<T, D: FunctionDegree> ConstantRange<D, DisjunctRange> for T where
    T: Supports<D::OwnedFunction, Interval>
{
}

macro_rules! affine_constant_ranges {
    ($($degree:ty),+) => {$(
        impl<T> ConstantRange<$degree, ModelRange> for T where
            T: Supports<<$degree as FunctionDegree>::OwnedFunction, Interval>
        {
        }
    )+};
}

// A middle of a higher static degree registers split `GreaterThan` and
// `LessThan` rows of its degree, or, when it classifies as affine when added,
// one `Interval` row, which solving checks as affine.
macro_rules! classified_constant_ranges {
    ($($degree:ty),+) => {$(
        impl<T> ConstantRange<$degree, ModelRange> for T where
            T: Supports<crate::ScalarFunctionData<oximo_expr::Affine>, Interval>
                + Supports<<$degree as FunctionDegree>::OwnedFunction, GreaterThan>
                + Supports<<$degree as FunctionDegree>::OwnedFunction, LessThan>
        {
        }
    )+};
}

affine_constant_ranges!(
    oximo_expr::Constant,
    oximo_expr::Affine,
    oximo_expr::VariableDegree,
    oximo_expr::ParameterDegree
);
classified_constant_ranges!(oximo_expr::Quadratic, oximo_expr::Nonlinear, oximo_expr::Dynamic);

macro_rules! tuple_targets {
    ($(($first:ident $(, $rest:ident)+)),+ $(,)?) => {$(
        impl<$first: Target $(, $rest: Target)+> Target for ($first, $($rest),+) {}

        impl<F: 'static, S: 'static, $first $(, $rest)+> Supports<F, S> for ($first, $($rest),+)
        where
            $first: Supports<F, S>,
            $($rest: Supports<F, S>,)+
        {
            type Route = tuple_targets!(@joint $first $(, $rest)+);
        }
    )+};
    (@joint $last:ident) => { <$last as Supports<F, S>>::Route };
    (@joint $head:ident $(, $tail:ident)+) => {
        Joint<<$head as Supports<F, S>>::Route, tuple_targets!(@joint $($tail),+)>
    };
}

tuple_targets!((A, B), (A, B, C), (A, B, C, D));

/// Type-level index of the backend a target covers.
pub mod index {
    #[derive(Debug)]
    pub enum Itself {}
    /// An [`Untyped`](super::Untyped) target covers every backend.
    #[derive(Debug)]
    pub enum Any {}
    /// A [`SolverHandle`](super::SolverHandle) of the target backend, such as
    /// its persistent solver.
    #[derive(Debug)]
    pub enum Handle {}
    /// The first member of a tuple target covers the backend via `I`.
    #[derive(Debug)]
    pub struct First<I>(core::marker::PhantomData<I>);
    /// The second member of a tuple target covers the backend via `I`.
    #[derive(Debug)]
    pub struct Second<I>(core::marker::PhantomData<I>);
    /// The third member of a tuple target covers the backend via `I`.
    #[derive(Debug)]
    pub struct Third<I>(core::marker::PhantomData<I>);
    /// The fourth member of a tuple target covers the backend via `I`.
    #[derive(Debug)]
    pub struct Fourth<I>(core::marker::PhantomData<I>);
}

/// A solver type that solves the models of another backend's target, such as
/// a persistent handle.
#[diagnostic::on_unimplemented(
    message = "the model's target does not include `{Self}`",
    label = "`{Self}` is not a target of this model",
    note = "a `Model<T>` is solved by `T`, each member of a tuple `T`, their persistent handles, or any solver when `T` is `Untyped`",
    note = "add `{Self}` to the target tuple, or use `Model::into_untyped` to check when solving"
)]
pub trait SolverHandle {
    /// The backend whose target this handle accepts.
    type Base: Target;
}

/// Whether a model typed with target `T` can be solved by backend `B`.
///
/// The trait is sealed and follows these rules:
///
/// - A backend covers itself;
/// - A backend covers its [`SolverHandle`]s;
/// - [`Untyped`] covers every solver;
/// - A tuple covers any solver covered by one of its members.
///
/// Generic code needs one extra type parameter for the inferred index.
///
/// ```ignore
/// fn solve_with<S, T, I>(solver: &mut S, model: &Model<T>, opts: &S::Options)
///     -> Result<SolverResult, SolverError>
/// where
///     S: Solver,
///     T: Covers<S, I>,
/// {
///     solver.solve(model, opts)
/// }
/// ```
#[diagnostic::on_unimplemented(
    message = "the model targets `{Self}`, which does not include `{B}`",
    label = "this backend is not a target of the model",
    note = "add `{B}` to the target tuple, or use `Model::into_untyped` to check when solving"
)]
pub trait Covers<B, I>: Target {
    #[doc(hidden)]
    fn __sealed(_: private::Token);
}

macro_rules! covers {
    ($([$($g:tt)*] $b:ty, $i:ty => $t:ty $(where $($w:tt)*)?;)+) => {$(
        impl<$($g)*> Covers<$b, $i> for $t $(where $($w)*)? {
            fn __sealed(_: private::Token) {}
        }
    )+};
}

covers! {
    [B: Target] B, index::Itself => B;
    [B: Target, H: SolverHandle<Base = B>] H, index::Handle => B;
    [B] B, index::Any => Untyped;
    [X, I: private::MemberIndex, A: Covers<X, I>, B: Target] X, index::First<I> => (A, B);
    [X, I: private::MemberIndex, A: Target, B: Covers<X, I>] X, index::Second<I> => (A, B);
    [X, I: private::MemberIndex, A: Covers<X, I>, B: Target, C: Target] X, index::First<I> => (A, B, C);
    [X, I: private::MemberIndex, A: Target, B: Covers<X, I>, C: Target] X, index::Second<I> => (A, B, C);
    [X, I: private::MemberIndex, A: Target, B: Target, C: Covers<X, I>] X, index::Third<I> => (A, B, C);
    [X, I: private::MemberIndex, A: Covers<X, I>, B: Target, C: Target, D: Target]
        X, index::First<I> => (A, B, C, D);
    [X, I: private::MemberIndex, A: Target, B: Covers<X, I>, C: Target, D: Target]
        X, index::Second<I> => (A, B, C, D);
    [X, I: private::MemberIndex, A: Target, B: Target, C: Covers<X, I>, D: Target]
        X, index::Third<I> => (A, B, C, D);
    [X, I: private::MemberIndex, A: Target, B: Target, C: Target, D: Covers<X, I>]
        X, index::Fourth<I> => (A, B, C, D);
}

/// Checks at runtime whether an existing model can be retargeted to this
/// target through [`Model::retarget`](crate::Model::retarget).
///
/// `oximo_solver::profile!` implements this for every declared backend.
pub trait CheckedTarget: Target {
    type Report: AdmissionReport;

    /// Check every pair `model` holds.
    ///
    /// # Errors
    ///
    /// Returns the report of every pair the target does not admit.
    fn admission(model: &crate::ModelCore) -> Result<(), Self::Report>;

    /// Whether the target takes `function`-in-`set` without an explicit
    /// reformulation, as [`Supports`] with a [`Direct`] route states at compile time.
    fn supports_directly(function: crate::SemanticType, set: crate::SemanticType) -> bool;
}

/// The report of a failed [`CheckedTarget::admission`].
pub trait AdmissionReport: std::fmt::Display + std::fmt::Debug {
    /// Combine the reports of two members of a tuple target.
    #[must_use]
    fn join(self, other: Self) -> Self;
}

impl AdmissionReport for std::convert::Infallible {
    fn join(self, _: Self) -> Self {
        self
    }
}

impl CheckedTarget for Untyped {
    type Report = std::convert::Infallible;

    fn admission(_: &crate::ModelCore) -> Result<(), Self::Report> {
        Ok(())
    }

    fn supports_directly(_: crate::SemanticType, _: crate::SemanticType) -> bool {
        true
    }
}

macro_rules! tuple_admission {
    ($(($first:ident $(, $rest:ident)+)),+ $(,)?) => {$(
        impl<$first: CheckedTarget $(, $rest: CheckedTarget<Report = $first::Report>)+> CheckedTarget
            for ($first, $($rest),+)
        {
            type Report = $first::Report;

            fn admission(model: &crate::ModelCore) -> Result<(), Self::Report> {
                let mut joint = $first::admission(model).err();
                $(
                    if let Err(report) = $rest::admission(model) {
                        joint = Some(match joint {
                            Some(previous) => previous.join(report),
                            None => report,
                        });
                    }
                )+
                joint.map_or(Ok(()), Err)
            }

            fn supports_directly(
                function: crate::SemanticType,
                set: crate::SemanticType,
            ) -> bool {
                $first::supports_directly(function, set)
                    $(&& $rest::supports_directly(function, set))+
            }
        }
    )+};
}

tuple_admission!((A, B), (A, B, C), (A, B, C, D));

/// Built-in function-in-set types under short names.
///
/// Single identifiers in `profile!` declarations refer to items in this
/// module. Custom functions, sets, conditions, and reformulations use paths
/// such as `self::MySet`. Diagnostics and support tables use these names
/// through [`short_name`](vocabulary::short_name).
pub mod vocabulary {
    use crate::SemanticType;
    use crate::semantic::ScalarFunctionData;
    use oximo_expr::{Affine, Constant, Dynamic, Nonlinear, Quadratic};

    pub use super::conditions::{ConeRepresentable, RuntimeDegree, SelectedConfiguration};
    pub use super::reformulations::{IndicatorBigM, SosBinary};
    pub use crate::{
        Binary, EqualTo, GreaterThan, IndicatorSet, Integer, Interval, LessThan, ObjectiveSet,
        PositiveSemidefiniteCone, RotatedSecondOrderCone, SecondOrderCone, SemiContinuous,
        SemiInteger, SingleVariable, Sos1, Sos2, SpecialOrderedSet,
    };

    /// An affine scalar function.
    pub type ScalarAffine = ScalarFunctionData<Affine>;

    /// A quadratic scalar function.
    pub type ScalarQuadratic = ScalarFunctionData<Quadratic>;

    /// A nonlinear scalar function.
    pub type ScalarNonlinear = ScalarFunctionData<Nonlinear>;

    /// A constant scalar function; it takes the affine route.
    pub type ScalarConstant = ScalarFunctionData<Constant>;

    /// A scalar function whose degree is classified when solving.
    pub type ScalarDynamic = ScalarFunctionData<Dynamic>;

    /// A scalar function of any degree, classified when solving.
    pub type AnyScalar = crate::AnyScalarFunctionData;

    /// An affine vector function, the member list of a cone.
    pub type VectorAffine = crate::VectorAffineData;

    /// A symmetric affine matrix function.
    pub type SymmetricAffine = crate::SymmetricAffineData;

    /// A list of variables, the members of an SOS constraint.
    pub type VariableVector = crate::VariableVectorData;

    /// An indicator, a binary variable that activates an affine row.
    pub type Indicator = crate::IndicatorFunctionData;

    /// A built-in function or set.
    pub type Named = (fn() -> SemanticType, &'static str);

    /// The built-in functions and their short names, in documentation order.
    pub const FUNCTIONS: &[Named] = &[
        (SemanticType::of::<SingleVariable>, "SingleVariable"),
        (SemanticType::of::<ScalarConstant>, "ScalarConstant"),
        (SemanticType::of::<ScalarAffine>, "ScalarAffine"),
        (SemanticType::of::<ScalarQuadratic>, "ScalarQuadratic"),
        (SemanticType::of::<ScalarNonlinear>, "ScalarNonlinear"),
        (SemanticType::of::<ScalarDynamic>, "ScalarDynamic"),
        (SemanticType::of::<AnyScalar>, "AnyScalar"),
        (SemanticType::of::<VectorAffine>, "VectorAffine"),
        (SemanticType::of::<SymmetricAffine>, "SymmetricAffine"),
        (SemanticType::of::<VariableVector>, "VariableVector"),
        (SemanticType::of::<Indicator>, "Indicator"),
    ];

    /// Defines all built-in sets.
    ///
    /// Generates [`SETS`], the scalar-set predicates, [`DynamicScalarSet`](super::DynamicScalarSet)
    /// for comparison and objective sets, and [`ScalarConstraintSet`](crate::function_set::ScalarConstraintSet)
    /// for comparison sets.
    macro_rules! set_vocabulary {
        (
            variables: [$($variable:ident),+],
            comparisons: [$($comparison:ident),+],
            objective: $objective:ident,
            others: [$($other:ident),+] $(,)?
        ) => {
            pub const SETS: &[Named] = &[
                $((SemanticType::of::<$variable>, stringify!($variable)),)+
                $((SemanticType::of::<$comparison>, stringify!($comparison)),)+
                (SemanticType::of::<$objective>, stringify!($objective)),
                $((SemanticType::of::<$other>, stringify!($other)),)+
            ];

            /// Whether `set` is a scalar comparison set:
            #[doc = concat!($("`", stringify!($comparison), "` "),+)]
            #[must_use]
            pub fn is_scalar_comparison_set(set: SemanticType) -> bool {
                $(set.is::<$comparison>())||+
            }

            /// Whether `set` implements
            /// [`DynamicScalarSet`](super::DynamicScalarSet).
            #[must_use]
            pub fn is_scalar_set(set: SemanticType) -> bool {
                is_scalar_comparison_set(set) || set.is::<$objective>()
            }

            $(
                impl super::DynamicScalarSet for $comparison {}
                impl crate::function_set::sealed::ScalarSet for $comparison {}
                impl crate::function_set::ScalarConstraintSet for $comparison {}
            )+
            impl super::DynamicScalarSet for $objective {}
        };
    }

    set_vocabulary! {
        variables: [Integer, Binary, SemiContinuous, SemiInteger],
        comparisons: [LessThan, GreaterThan, EqualTo, Interval],
        objective: ObjectiveSet,
        others: [
            SecondOrderCone,
            RotatedSecondOrderCone,
            PositiveSemidefiniteCone,
            IndicatorSet,
            Sos1,
            Sos2,
            SpecialOrderedSet
        ],
    }

    /// The short name and documentation position of a built-in function or set.
    #[must_use]
    pub fn lookup(ty: SemanticType) -> Option<(usize, &'static str)> {
        FUNCTIONS
            .iter()
            .chain(SETS)
            .enumerate()
            .find(|(_, (of, _))| of() == ty)
            .map(|(rank, (_, name))| (rank, *name))
    }

    /// The short name of a built-in function or set.
    #[must_use]
    pub fn short_name(ty: SemanticType) -> Option<&'static str> {
        lookup(ty).map(|(_, name)| name)
    }
}

/// Built-in solve-time conditions.
pub mod conditions {
    use super::{Condition, ConditionInfo, ConditionResolution};

    /// The expression degree is classified when solving, and the classified
    /// pair must be supported. Used for dynamic-degree scalar functions.
    #[derive(Debug)]
    pub enum RuntimeDegree {}
    impl Condition for RuntimeDegree {
        const INFO: ConditionInfo = ConditionInfo {
            name: "RuntimeDegree",
            description: "the expression degree is classified when solving",
            resolution: ConditionResolution::ByAlternative,
        };
    }

    /// The quadratic row must be recognized as a second-order cone when solving.
    #[derive(Debug)]
    pub enum ConeRepresentable {}
    impl Condition for ConeRepresentable {
        const INFO: ConditionInfo = ConditionInfo {
            name: "ConeRepresentable",
            description: "the quadratic row must be recognized as a second-order cone",
            resolution: ConditionResolution::ByAlternative,
        };
    }

    /// The selected backend configuration (options or sub-solver) must support the pair.
    #[derive(Debug)]
    pub enum SelectedConfiguration {}
    impl Condition for SelectedConfiguration {
        const INFO: ConditionInfo = ConditionInfo {
            name: "SelectedConfiguration",
            description: "the selected solver configuration must support the pair",
            resolution: ConditionResolution::ByProfile,
        };
    }
}

/// The built-in explicit reformulations.
pub mod reformulations {
    use super::{Pair, Reformulation, ReformulationInfo};
    use crate::semantic::ScalarFunctionData;
    use crate::{Binary, GreaterThan, LessThan, SingleVariable};
    use oximo_expr::Affine;

    /// Indicator constraints replaced by Big-M rows, applied with
    /// [`Model::reformulate_indicators`](crate::Model::reformulate_indicators).
    #[derive(Debug)]
    pub enum IndicatorBigM {}
    impl Reformulation for IndicatorBigM {
        type Emits = (
            Pair<ScalarFunctionData<Affine>, LessThan>,
            Pair<ScalarFunctionData<Affine>, GreaterThan>,
        );
        const INFO: ReformulationInfo = ReformulationInfo {
            name: "IndicatorBigM",
            apply: "Model::reformulate_indicators",
            copy: "Model::to_reformulated_indicator_model",
        };
    }

    /// SOS1/SOS2 constraints replaced by binary variables and Big-M rows, applied
    /// with [`Model::reformulate_sos`](crate::Model::reformulate_sos).
    #[derive(Debug)]
    pub enum SosBinary {}
    impl Reformulation for SosBinary {
        type Emits = (
            Pair<SingleVariable, Binary>,
            Pair<ScalarFunctionData<Affine>, LessThan>,
            Pair<ScalarFunctionData<Affine>, GreaterThan>,
        );
        const INFO: ReformulationInfo = ReformulationInfo {
            name: "SosBinary",
            apply: "Model::reformulate_sos",
            copy: "Model::to_reformulated_sos_model",
        };
    }

    /// Disjunctions, conditional rows, and logical constraints replaced by
    /// algebraic rows using `oximo_gdp`'s `reformulate_gdp`.
    ///
    /// [`Emits`](Reformulation::Emits) lists the pairs required by every GDP
    /// model, including binary variables for Boolean decisions and affine rows
    /// for selection, logic, linking, and bounds.
    ///
    /// Generated rows from a disjunct's own rows and cones depend on its contents.
    /// The target must already support the source pairs, and their reformulations
    /// remain within its supported capabilities.
    ///
    /// | source    | generated                                             |
    /// |-----------|-------------------------------------------------------|
    /// | affine    | affine                                                |
    /// | quadratic | quadratic, or a cone or nonlinear row `T` supports    |
    /// | nonlinear | nonlinear or of lower degree                          |
    /// | cone      | a cone, or a quadratic row, whichever `T` supports    |
    #[cfg(feature = "gdp")]
    #[derive(Debug)]
    pub enum GdpReformulation {}
    #[cfg(feature = "gdp")]
    impl Reformulation for GdpReformulation {
        type Emits = (
            Pair<SingleVariable, Binary>,
            Pair<ScalarFunctionData<Affine>, LessThan>,
            Pair<ScalarFunctionData<Affine>, GreaterThan>,
            Pair<ScalarFunctionData<Affine>, crate::EqualTo>,
        );
        const INFO: ReformulationInfo = ReformulationInfo {
            name: "GdpReformulation",
            apply: "GdpReformulateExt::reformulate_gdp",
            copy: "GdpReformulateExt::to_reformulated_gdp_model",
        };
    }
}

/// Capability bundles group [`Supports`] bounds for generic code.
///
/// Each bundle is implemented for targets that support all its pairs.
/// Bundles only simplify trait bounds and do not classify models.
///
/// ```
/// use oximo_core::prelude::*;
/// use oximo_core::target::bundles::{AffineRows, Integers};
///
/// fn add_choice<T: AffineRows + Integers>(model: &Model<T>) {
///     variable!(model, left, Bin);
///     variable!(model, right, Bin);
///     constraint!(model, one, left + right == 1.0);
/// }
///
/// add_choice(&Model::untyped("untyped"));
/// ```
pub mod bundles {
    use super::Supports;
    use crate::{
        Affine, Binary, EqualTo, GreaterThan, Integer, Interval, LessThan, Nonlinear, ObjectiveSet,
        PositiveSemidefiniteCone, Quadratic, RotatedSecondOrderCone, ScalarFunctionData,
        SecondOrderCone, SingleVariable, SymmetricAffineData, VectorAffineData,
    };

    macro_rules! bundle {
        ($(#[$doc:meta])* $name:ident: $($f:ty => $s:ty),+ $(,)?) => {
            $(#[$doc])*
            pub trait $name: $(Supports<$f, $s> +)+ {}
            impl<T: $(Supports<$f, $s> +)+> $name for T {}
        };
    }

    bundle!(
        /// Affine rows in every scalar comparison set.
        AffineRows:
        ScalarFunctionData<Affine> => LessThan,
        ScalarFunctionData<Affine> => GreaterThan,
        ScalarFunctionData<Affine> => EqualTo,
        ScalarFunctionData<Affine> => Interval,
    );
    bundle!(
        /// Quadratic rows in every scalar comparison set.
        QuadraticRows:
        ScalarFunctionData<Quadratic> => LessThan,
        ScalarFunctionData<Quadratic> => GreaterThan,
        ScalarFunctionData<Quadratic> => EqualTo,
        ScalarFunctionData<Quadratic> => Interval,
    );
    bundle!(
        /// Nonlinear rows in every scalar comparison set.
        NonlinearRows:
        ScalarFunctionData<Nonlinear> => LessThan,
        ScalarFunctionData<Nonlinear> => GreaterThan,
        ScalarFunctionData<Nonlinear> => EqualTo,
        ScalarFunctionData<Nonlinear> => Interval,
    );
    bundle!(
        /// An affine objective.
        AffineObjective: ScalarFunctionData<Affine> => ObjectiveSet,
    );
    bundle!(
        /// A quadratic objective.
        QuadraticObjective: ScalarFunctionData<Quadratic> => ObjectiveSet,
    );
    bundle!(
        /// A nonlinear objective.
        NonlinearObjective: ScalarFunctionData<Nonlinear> => ObjectiveSet,
    );
    bundle!(
        /// Integer and binary variables.
        Integers: SingleVariable => Integer, SingleVariable => Binary,
    );
    bundle!(
        /// Standard and rotated second-order cones.
        SecondOrderCones:
        VectorAffineData => SecondOrderCone,
        VectorAffineData => RotatedSecondOrderCone,
    );
    bundle!(
        /// Positive semidefinite cones.
        PsdCones: SymmetricAffineData => PositiveSemidefiniteCone,
    );
}
