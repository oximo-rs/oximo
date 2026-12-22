//! Explicit, solver-independent model reformulations.
//!
//! `reformulate*` operations append to the source model after validating the
//! complete plan. `to_reformulated_*` operations preserve the source and operate
//! on an independent clone. Both forms preserve existing variable and constraint
//! IDs.

mod display;
mod error;
mod ids;
pub(crate) mod inspection;
mod provenance;
pub use ids::{
    GeneratedConstraintId, GeneratedSocConstraintId, GeneratedVarId, ReformulationVarId,
};
pub use provenance::ReformulationProvenance;
pub(crate) mod helpers;
mod indicator;
mod model;
mod sos;
mod writer;

pub use display::ReformulationDisplay;
pub use error::ReformulationError;
pub use indicator::{IndicatorReformulationArtifacts, IndicatorReformulationOptions};
pub use model::ReformulatedModel;
pub use sos::{SosReformulationArtifacts, SosReformulationOptions};
#[doc(hidden)]
pub use writer::ReformulationWriter;
