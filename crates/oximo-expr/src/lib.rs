#![doc = include_str!("../README.md")]
#![deny(unsafe_code)]

mod affine_builder;
mod affine_split;
mod analysis;
mod arena;
mod captured;
mod classify;
mod coeff_accum;
mod compensated_sum;
mod constant;
mod convexity;
pub mod degree;
mod eval;
mod fold;
mod handle;
mod hessian;
mod linear;
mod model_error;
mod ops;
mod quadratic;
mod quadratic_builder;
mod render;
mod simplify;
#[doc(hidden)]
pub mod sum_support;
mod sync;
mod visit;

pub use affine_builder::AffineBuilder;
pub use affine_split::{AffineResidual, WeightedExpr, split_affine};
pub use analysis::ExpressionOperator;
#[doc(hidden)]
pub use analysis::{ExpressionAnalysis, ExpressionSummary};
pub use arena::{
    BinaryOp, CENTROPY_Z, Children, ExprArena, ExprArenaBatchGuard, ExprArenaCell,
    ExprArenaSnapshot, ExprArenaWriteGuard, ExprId, ExprIdRemap, ExprNode, ForkOutput,
    FrozenExprArena, ModelId, ModelMismatchError, ParamId, ParameterSnapshot, UnaryOp, VarId,
};
pub use captured::CapturedExpr;
#[cfg(test)]
pub use classify::ClassificationStats;
pub use classify::{ExprClass, classify};
#[doc(hidden)]
pub use constant::ConstantValues;
pub use convexity::{CurvatureError, QuadraticFactor, RotatedHeads, RotatedQuadratic};
pub use degree::{
    Affine, BinaryDegree, Constant, Degree, Dynamic, ExpressionDegree, LeafDegree, Nonlinear,
    ParameterDegree, PowDegree, Quadratic, UnaryDegree, VariableDegree,
};
pub use eval::{EvalContext, EvalError, WithParameters, evaluate};
pub use handle::{ClassifiedExpr, Expr, ExprInput, ParameterHandle, VariableHandle};
pub use hessian::{
    HessianConversionError, HessianConversionErrorKind, LowerTriangularHessian,
    QuadraticImportError,
};
pub use linear::{LinearTerms, describe_nonlinear_term, extract_linear, split_linear};
pub use model_error::{Bound, ModelError};
#[doc(hidden)]
pub use ops::ExtremaBuilder;
pub use ops::dot;
pub use quadratic::{QuadraticTerms, extract_quadratic, extract_quadratic_shared};
pub use quadratic_builder::{QuadraticBuildError, QuadraticBuilder};
pub use render::{DISPLAY_LIMIT, RenderLimit, render_expr, render_linear_terms, write_expr};
pub use simplify::simplify;
pub use sum_support::{WeightedTerm, weighted_term};
pub use visit::{Visitor, walk, walk_shared};
