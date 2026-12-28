pub use crate::ModelError;
pub use crate::SmolStr;
pub use crate::constraint::{
    AffineRhs, AlgebraicConstraint, ConstantRhs, ConstraintHandle, ConstraintId, ExpressionRhs,
    IntoRhs, RangeConstraintHandles, RangeConstraintIds, Relate, Sense,
};
#[cfg(feature = "gdp")]
pub use crate::display::{
    BooleanDisplay, DisjunctConstraintDisplay, DisjunctSocConstraintDisplay, DisjunctionDisplay,
    GdpDisplay, LogicalConstraintDisplay, LogicalExprDisplay,
};
pub use crate::domain::Domain;
pub use crate::error::Error;
#[cfg(feature = "gdp")]
pub use crate::gdp::{
    BigMOrigin, BigMSide, BooleanHandle, BooleanId, BooleanRecord, BoundSide, Cardinality,
    DisjunctConstraintHandle, DisjunctConstraintId, DisjunctConstraintRecord, DisjunctContext,
    DisjunctHandle, DisjunctSocConstraintHandle, DisjunctSocConstraintId,
    DisjunctSocConstraintRecord, DisjunctState, DisjunctionHandle, DisjunctionId, DisjunctionKind,
    DisjunctionRecord, GdpBigMTerm, GdpBooleanMapping, GdpDisjunctionArtifacts, GdpFamily,
    GdpGeneratedConstraint, GdpHullActivation, GdpHullActivationHandle, GdpHullBranchSumMapping,
    GdpHullPatternMapping, GdpHullVariableMapping, GdpLogicalArtifacts, GdpMethodKind,
    GdpPlanningStatistics, GdpRangeHandles, GdpReformulationReport, GdpReformulationReportData,
    GdpRowArtifacts, GdpSnapshot, GdpSocArtifacts, GdpView, LogicalConstraintHandle,
    LogicalConstraintId, LogicalConstraintRecord, LogicalExpr, ReformulationState, at_least,
    at_most, exactly, iff, implies, logical_and, logical_or,
};
pub use crate::indexed::{
    IndexedConstraint, IndexedIndicatorConstraint, IndexedParam, IndexedRangeConstraint,
    IndexedRangeIndicatorConstraint, IndexedVar,
};
pub use crate::indicator::{
    IndicatorConstraint, IndicatorConstraintHandle, IndicatorConstraintId,
    RangeIndicatorConstraintHandles, RangeIndicatorConstraintIds,
};
pub use crate::model::{
    ConstraintRef, IndexedVarBuilder, Model, ModelConstraints, ModelCore, ModelParameterSnapshot,
    ModelSignature, ParameterDependencies, ParameterTarget, RetargetError, display_index_key,
};
pub use crate::objective::{Objective, ObjectiveSense};
pub use crate::param::{Parameter, ParameterDeclarations};
pub use crate::reformulation::{
    IndicatorReformulationArtifacts, IndicatorReformulationOptions, ReformulatedModel,
    ReformulationError, SosReformulationArtifacts, SosReformulationOptions,
};
pub use crate::set::{
    FromIndexKey, FromIndexKeyRef, IndexKey, IndexKeyRef, IndexTuple, LookupKey, Set, SetIter,
};
pub use crate::soc::{
    RotatedSocConstraintHandle, SocConstraint, SocConstraintHandle, SocConstraintId, SocForm,
    SocHead, SocKind,
};
pub use crate::sos::{
    SosConstraint, SosConstraintHandle, SosConstraintId, SosKind, SosMember, SosType,
};
pub use crate::sum::SumDomain;
pub use crate::var::{Bound, IntoBound, ResolvedVariable, VarBuilder, Variable};
pub use oximo_expr::{
    AffineBuilder, CapturedExpr, Children, Expr, ExprId, ExprInput, ModelId, ModelMismatchError,
    ParamId, ParameterHandle, ParameterSnapshot, QuadraticBuildError, QuadraticBuilder, UnaryOp,
    VarId, VariableHandle, WeightedTerm, dot, weighted_term,
};
#[cfg(feature = "gdp")]
pub use oximo_macros::{
    boolean_variable, disjunct, disjunct_constraint, disjunction, logical_constraint,
};

pub use oximo_macros::{
    constraint, indicator_constraint, max, min, objective, param, psd_constraint, set,
    soc_constraint, sos_constraint, sum, symmetric_variable, variable,
};

pub use crate::function_set::{
    AffineConstraintIr, AnyScalarFunction, Binary, Constraint, EqualTo, Function, FunctionInSet,
    GreaterThan, Integer, Interval, IntoAffineConstraint, IntoAffineFunction, IntoFunction,
    LessThan, LowerConstraint, ObjectiveSet, RotatedSecondOrderCone, ScalarAffineFunction,
    ScalarDynamicFunction, ScalarNonlinearFunction, ScalarQuadraticFunction, SecondOrderCone,
    SemiContinuous, SemiInteger, Set as ConstraintSet, SingleVariable, SocMember, SocSet, Sos1,
    Sos2, VectorAffineFunction,
};
pub use crate::target::{
    CanApply, CheckedTarget, Covers, DynamicScalarSet, IsUntyped, SolverHandle, Supports,
    SupportsAll, Target, Untyped,
};
pub use oximo_expr::{Affine, Constant, Degree, Dynamic, Nonlinear, Quadratic};

pub use crate::matrix::{MatrixScalar, SymmetricMatrix, SymmetricMatrixError, triangle_len};
pub use crate::psd::{
    IntoAffineMatrixEntry, IntoSymmetricAffineFunction, PositiveSemidefiniteCone, PsdConstraint,
    PsdConstraintHandle, PsdConstraintId, PsdConstraintIr, SymmetricAffineFunction,
};

pub use crate::semantic::{
    ConstraintOrigin, FunctionKind, FunctionRepresentationRef, ImmutableSemanticFunction,
    ScalarFunctionData, SemanticConstraintId, SemanticFunction, SemanticType, VariableVectorRef,
};

pub use crate::objective::{ObjectiveFunction, SemanticObjective};

pub use crate::{ScalarConstraintHandle, ScalarDualHandleError, ScalarDualQuery};

pub use crate::reformulation::{
    GeneratedConstraintId, GeneratedSocConstraintId, GeneratedVarId, ReformulationProvenance,
    ReformulationVarId,
};
