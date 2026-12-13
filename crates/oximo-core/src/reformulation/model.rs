//! Shared wrapper for independently transformed models.

use std::ops::Deref;

use crate::{Model, ModelCore, Target, Untyped};

/// An independent transformed model plus source-to-generated provenance.
///
/// The underlying model retains each transformation's history and the source
/// model's compile-time [`Target`] since reformulations only emit pairs their
/// target supports.
/// Methods specific to a reformulation live alongside its implementation.
#[derive(Debug)]
pub struct ReformulatedModel<T: Target = Untyped> {
    model: Model<T>,
}

impl ReformulatedModel<Untyped> {
    /// Wrap a model after an explicit transformation has completed.
    #[doc(hidden)]
    pub fn __from_model(model: Model<Untyped>) -> Self {
        Self { model }
    }
}

impl<T: Target> ReformulatedModel<T> {
    /// Keep the source model's target.
    pub(crate) fn with_target<U: Target>(self) -> ReformulatedModel<U> {
        ReformulatedModel { model: Model::from_core(self.model.into_core()) }
    }

    #[must_use]
    pub fn model(&self) -> &Model<T> {
        &self.model
    }

    #[must_use]
    pub fn into_model(self) -> Model<T> {
        self.model
    }
}

impl<T: Target> Deref for ReformulatedModel<T> {
    type Target = Model<T>;

    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

impl<T: Target> AsRef<ModelCore> for ReformulatedModel<T> {
    fn as_ref(&self) -> &ModelCore {
        self.model.core()
    }
}

impl<T: Target> std::fmt::Display for ReformulatedModel<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.model, f)
    }
}
