#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

extern crate self as oximo_core;

#[doc(hidden)]
#[path = "macro_support.rs"]
pub mod __macro_support;
pub mod constraint;
pub mod display;
pub mod domain;
pub mod error;
pub mod function_set;
#[cfg(feature = "gdp")]
pub mod gdp;
pub mod indexed;
pub mod indicator;
pub mod matrix;
pub mod model;
pub mod objective;
pub mod param;
pub mod prelude;
pub mod psd;
pub mod reformulation;
pub mod semantic;
pub mod set;
mod shared;
pub mod soc;
pub mod sos;
pub mod sum;
pub mod target;
pub mod var;

pub use constraint::{
    AffineRhs, AlgebraicConstraint, ConstantRhs, ConstraintHandle, ConstraintId, ExpressionRhs,
    IntoRhs, RangeConstraintHandles, RangeConstraintIds, Relate, ScalarConstraintHandle,
    ScalarDualHandleError, ScalarDualQuery, Sense,
};
#[cfg(feature = "gdp")]
pub use display::{
    BooleanDisplay, DisjunctConstraintDisplay, DisjunctSocConstraintDisplay, DisjunctionDisplay,
    GdpDisplay, GdpHullQuadraticFallbackDisplay, LogicalConstraintDisplay, LogicalExprDisplay,
};
pub use display::{
    ConstraintDisplay, ExprDisplay, IndicatorDisplay, ObjectiveDisplay, SemanticConstraintDisplay,
    SocDisplay, SosDisplay,
};
pub use domain::Domain;
pub use error::{Error, Result};
pub use indexed::{
    IndexedConstraint, IndexedIndicatorConstraint, IndexedParam, IndexedRangeConstraint,
    IndexedRangeIndicatorConstraint, IndexedVar,
};
pub use indicator::{
    IndicatorConstraint, IndicatorConstraintHandle, IndicatorConstraintId,
    RangeIndicatorConstraintHandles, RangeIndicatorConstraintIds,
};
pub use model::{
    ConstraintRef, IndexedVarBuilder, Model, ModelConstraints, ModelCore, ModelParameterSnapshot,
    ModelPrefix, ModelSignature, ParameterDependencies, ParameterTarget, RetargetError,
    display_index_key,
};
pub use objective::{Objective, ObjectiveFunction, ObjectiveSense, SemanticObjective};
pub use oximo_expr::ModelError;
pub use param::{Parameter, ParameterDeclarations};
pub use reformulation::{
    IndicatorReformulationArtifacts, IndicatorReformulationOptions, ReformulatedModel,
    ReformulationDisplay, ReformulationError, SosReformulationArtifacts, SosReformulationOptions,
};
#[doc(hidden)]
pub use semantic::ScalarConstraintSource;
pub use semantic::{
    ConstraintOrigin, ConstraintUpdateError, Erased, FunctionKind, FunctionRef,
    FunctionRepresentationRef, FunctionValue, ImmutableSemanticFunction, IndicatorFunctionData,
    IndicatorSet, ScalarConstraintMetadata, ScalarConstraintView, ScalarFunctionData,
    SemanticConstraint, SemanticConstraintId, SemanticConstraintRef, SemanticFunction,
    SemanticPair, SemanticPairRef, SemanticType, SetRef, SetValue, SpecialOrderedSet,
    SymmetricAffineData, VariableVectorData, VariableVectorRef, VectorAffineData,
};
pub use set::{
    Axis, FromIndexKey, FromIndexKeyRef, IndexKey, IndexKeyRef, IndexTuple, KeyCat, LookupKey,
    ScalarKey, Set, SetIter,
};
pub use shared::SharedSlice;
pub use smol_str::SmolStr;
#[doc(hidden)]
pub use soc::{
    __detect_soc_from_quadratic, __is_detected_soc_from_quadratic, __soc_head_variables,
};
pub use soc::{
    RotatedSocConstraintHandle, SocConstraint, SocConstraintHandle, SocConstraintId, SocForm,
    SocHead, SocKind, rotate_heads,
};
pub use sos::{SosConstraint, SosConstraintHandle, SosConstraintId, SosKind, SosMember, SosType};
pub use sum::SumDomain;
pub use target::{
    CanApply, CheckedTarget, Covers, DynamicScalarSet, IsUntyped, SolverHandle, Supports,
    SupportsAll, Target, Untyped,
};
pub use var::{Bound, IntoBound, ResolvedVariable, VarBuilder, Variable, var_name};

// Re-export the expression handle so downstream code does not need a separate
// `oximo-expr` import.
pub use oximo_expr::{
    AffineBuilder, CapturedExpr, Children, DISPLAY_LIMIT, EvalError, Expr, ExprArena,
    ExprArenaCell, ExprArenaSnapshot, ExprArenaWriteGuard, ExprId, ExprInput, ExprNode, ModelId,
    ModelMismatchError, ParamId, ParameterHandle, ParameterSnapshot, QuadraticBuildError,
    QuadraticBuilder, RenderLimit, UnaryOp, VarId, VariableHandle, WeightedTerm,
    describe_nonlinear_term, dot, render_expr, render_linear_terms, weighted_term, write_expr,
};

pub use oximo_macros::{
    constraint, indicator_constraint, max, min, objective, param, psd_constraint, set,
    soc_constraint, sos_constraint, sum, symmetric_variable, variable,
};

pub use crate::function_set::{
    AffineConstraintIr, AnyScalarFunction, AnyScalarFunctionData, Binary, Constraint, EqualTo,
    Function, FunctionInSet, GreaterThan, Integer, Interval, IntoAffineConstraint,
    IntoAffineFunction, IntoFunction, LessThan, LowerConstraint, ObjectiveSet,
    RotatedSecondOrderCone, RotatedSocConstraintIr, ScalarAffineFunction, ScalarDynamicFunction,
    ScalarNonlinearFunction, ScalarQuadraticFunction, SecondOrderCone, SemiContinuous, SemiInteger,
    Set as ConstraintSet, SingleVariable, SocMember, SocSet, Sos1, Sos2, VectorAffineFunction,
};
pub use oximo_expr::{Affine, Constant, Degree, Dynamic, Nonlinear, Quadratic};

pub use matrix::{MatrixScalar, SymmetricMatrix, SymmetricMatrixError, triangle_len};
pub use psd::{
    IntoAffineMatrixEntry, IntoSymmetricAffineFunction, PositiveSemidefiniteCone, PsdConstraint,
    PsdConstraintHandle, PsdConstraintId, PsdConstraintIr, SymmetricAffineFunction,
};

pub use model::SemanticConstraints;

pub use crate::reformulation::{
    GeneratedConstraintId, GeneratedSocConstraintId, GeneratedVarId, ReformulationProvenance,
    ReformulationVarId,
};
