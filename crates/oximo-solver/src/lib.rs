#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

extern crate self as oximo_solver;

pub use oximo_expr::{BinaryOp, ExprClass, UnaryOp};
pub use oximo_macros::profile;

#[doc(no_inline)]
pub use oximo_core as core;

pub mod translation;
pub use translation::{
    AffineRowTranslator, PreparedConstraint, TranslationContext, TypedConstraintTranslator,
};
pub mod capability;
pub use capability::{
    CombinationRule, CompatibilityReport, PairSignature, ProfileCache, RequirementAlternative,
    RequirementDiagnostic, RequirementSupport, RouteKind, SolverProfile, SupportEntry,
};
pub mod requirements;
pub use requirements::{
    ExpressionOperator, ModelFeatures, ModelRequirements, Requirement, RequirementEntity,
    RequirementEntry, RequirementOrigin,
};
pub mod incremental;
pub mod infeasibility;
pub mod model_ext;
pub mod options;
pub mod persistent;
pub mod prepare;
pub mod psd;
pub mod reconstruct;
#[doc(hidden)]
pub mod resident;
pub mod result;
pub mod retarget;
pub mod soc_duals;
pub mod solution_values;
pub use soc_duals::{SocDualRef, SocDuals};
pub use solution_values::{
    SolutionIndexError, SolutionIter, SolutionKeys, SolutionValueId, SolutionValues,
    SolutionValuesIter,
};
pub mod solver;
pub mod status;

pub use incremental::{Snapshot, snapshot};
pub use infeasibility::{Iis, IisReport, InfeasibilityDiagnosis, VarBoundKind, is_infeasible};
pub use model_ext::{DefaultBackend, ModelPersistentExt, ModelSolveExt, PersistentModel};
pub use options::{HasUniversal, UniversalOptions, UniversalOptionsExt};
pub use persistent::PersistentSolver;
pub use result::{
    ConstraintEvaluation, DualStatus, ModelReport, ParameterSnapshot, SocEvaluation, SolutionPoint,
    SolverResult,
};
pub use retarget::{CheckedTarget, RetargetError};
pub use solver::Solver;
pub use status::{PrimalStatus, SolverError, TerminationStatus};
