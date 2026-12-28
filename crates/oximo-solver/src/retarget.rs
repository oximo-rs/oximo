//! Runtime-checked conversion of an untyped model to a compile-time target.
//!
//! Models read from files or built by target-generic code use
//! [`Model<Untyped>`](oximo_core::Model).
//! [`Model::retarget`](oximo_core::Model::retarget) checks their existing pairs
//! against a backend's static profile and returns a `Model<B>`. Subsequent
//! additions are then checked at compile time.
//!
//! ```
//! use oximo_core::prelude::*;
//! use oximo_solver::profile;
//!
//! profile! {
//!     /// An LP-only backend.
//!     pub struct LpOnly;
//!     name = "LP only";
//!     ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
//!     operators = all;
//! }
//!
//! let model = Model::untyped("read from a file");
//! {
//!     variable!(model, 0.0 <= x <= 1.0);
//!     constraint!(model, cap, x <= 0.5);
//! }
//!
//! // Retargeting moves the model.
//! let typed: Model<LpOnly> = model.retarget::<LpOnly>().unwrap();
//! let x = typed.variable_handle(typed.variable_id("x").unwrap());
//! constraint!(typed, floor, x >= 0.1); // checked at compile time from here on
//!
//! let model = Model::untyped("integer");
//! {
//!     variable!(model, y, Int);
//! }
//! let error = model.retarget::<LpOnly>().unwrap_err();
//! assert!(error.to_string().contains("LP only"));
//! let model = error.into_model(); // returned unchanged
//! assert_eq!(model.num_variables(), 1);
//! ```

use oximo_core::target::{AdmissionReport, RouteKind};
use oximo_core::{ModelCore, SemanticType, Untyped};

use crate::capability::{
    CompatibilityReport, PairSignature, RequirementAlternative, RequirementDiagnostic,
    SolverProfile,
};
use crate::requirements::{ModelRequirements, Requirement, RequirementEntity, RequirementOrigin};

pub use oximo_core::target::CheckedTarget;

/// A model whose pairs its new backend target does not admit.
pub type RetargetError<T = Untyped> = oximo_core::RetargetError<T, CompatibilityReport>;

impl AdmissionReport for CompatibilityReport {
    /// Diagnostics from both members.
    fn join(mut self, other: Self) -> Self {
        fn merge(into: &mut Vec<RequirementDiagnostic>, from: Vec<RequirementDiagnostic>) {
            for diagnostic in from {
                let existing = into.iter_mut().find(|existing| {
                    existing.requirement == diagnostic.requirement
                        && existing.origins == diagnostic.origins
                });
                match existing {
                    Some(existing) => {
                        let reasons = existing.reason.split("; ");
                        if !reasons.into_iter().any(|reason| reason == diagnostic.reason) {
                            existing.reason = format!("{}; {}", existing.reason, diagnostic.reason);
                        }
                    }
                    None => into.push(diagnostic),
                }
            }
        }

        self.solver = format!("{} + {}", self.solver, other.solver);
        merge(&mut self.errors, other.errors);
        merge(&mut self.conditions, other.conditions);

        self
    }
}

/// Check the pairs held by `model` against `profile` for
/// [`CheckedTarget::admission`].
///
/// A pair is admitted if the profile declares a route for it, including an
/// explicit reformulation that has not yet been applied. Inactive constraints
/// count unless they can no longer be enabled, as with reformulated SOS and
/// indicator sources.
///
/// # Errors
///
/// Returns a report of all pairs the profile does not admit.
pub fn admission(profile: &SolverProfile, model: &ModelCore) -> Result<(), CompatibilityReport> {
    let pending_gdp = model.has_unreformulated_gdp();
    if !pending_gdp
        && admission_report(profile, &crate::requirements::for_matching(model)).errors.is_empty()
        && inactive_rejections(profile, model, false).is_empty()
    {
        return Ok(());
    }

    let mut report = admission_report(profile, &crate::requirements::for_validation(model));
    report.errors.extend(inactive_rejections(profile, model, true));
    if pending_gdp {
        report.errors.push(RequirementDiagnostic::new(
            Requirement::GdpReformulated,
            vec![RequirementOrigin {
                entity: RequirementEntity::Model,
                location: "model".into(),
                declared_constraint: None,
            }],
            "pending disjuncts are not checked against a target: reformulate the GDP \
             model, then retarget the result",
        ));
    }

    Err(report)
}

/// Whether `profile` takes `function`-in-`set` without an explicit
/// reformulation, for [`CheckedTarget::supports_directly`].
#[must_use]
pub fn supports_directly(
    profile: &SolverProfile,
    function: SemanticType,
    set: SemanticType,
) -> bool {
    let direct = |signature| {
        matches!(
            profile.route(signature),
            Some(RouteKind::Native | RouteKind::NativeIf(_) | RouteKind::Deferred)
        )
    };
    let signature = PairSignature { function, set };

    crate::capability::unqualified_sos_kinds(signature)
        .map_or_else(|| direct(signature), |kinds| kinds.into_iter().all(direct))
}

/// Inactive constraints that can be enabled again and whose pair the profile
/// does not admit. A selected alternative lowering is what enabling the row
/// adds, so its pair is checked in place of the declared one.
fn inactive_rejections(
    profile: &SolverProfile,
    model: &ModelCore,
    details: bool,
) -> Vec<RequirementDiagnostic> {
    let records = model.semantic_constraints_ref();
    let arena = model.arena();
    let mut rejected = Vec::new();
    for record in records.iter().filter(|record| !record.active) {
        let signature = crate::requirements::selected_lowering(model, record.id, &arena)
            .map(|lowering| lowering.pair)
            .or_else(|| record.pair.set.sos_kind().map(crate::capability::sos_signature))
            .unwrap_or_else(|| PairSignature {
                function: record.pair.function.signature(),
                set: record.pair.set.signature(),
            });
        if profile.declares_signature(signature) || !model.can_reactivate(record.id) {
            continue;
        }

        if !details {
            return vec![RequirementDiagnostic::new(
                Requirement::Pair(signature),
                Vec::new(),
                String::new(),
            )];
        }

        rejected.push(RequirementDiagnostic::new(
            Requirement::Pair(signature),
            vec![RequirementOrigin {
                entity: RequirementEntity::Constraint(record.id),
                location: format!("inactive constraint {:?}", record.name),
                declared_constraint: Some(signature),
            }],
            format!(
                "{} declares no route for this pair, which enabling it would add",
                profile.name
            ),
        ));
    }

    rejected
}

fn admission_report(
    profile: &SolverProfile,
    requirements: &ModelRequirements,
) -> CompatibilityReport {
    let mut report =
        CompatibilityReport { solver: profile.name.to_string(), ..CompatibilityReport::default() };
    for entry in &requirements.entries {
        let mut pairs = entry.alternatives.iter().map(|requirement| match requirement {
            Requirement::Pair(signature) => Some(profile.declares_signature(*signature)),
            _ => None,
        });

        // Only entries made entirely of pairs are compile-time facts.
        let Some(admitted) = pairs.try_fold(false, |any, admitted| Some(any || admitted?)) else {
            continue;
        };
        if admitted {
            continue;
        }

        let Some(requirement) = entry.alternatives.first() else {
            // As in `SolverProfile::check`, an entry without alternatives is unmet.
            report.errors.push(RequirementDiagnostic::adapter(
                "requirement alternatives",
                "no representation alternatives supplied",
            ));
            continue;
        };

        let mut diagnostic = RequirementDiagnostic::new(
            requirement.clone(),
            entry.origins.clone(),
            format!("{} declares no route for this pair", profile.name),
        );
        diagnostic.alternatives = entry
            .alternatives
            .iter()
            .cloned()
            .map(|requirement| RequirementAlternative {
                requirement,
                support: crate::RequirementSupport::Unsupported,
            })
            .collect();
        report.errors.push(diagnostic);
    }

    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joined_reports_keep_one_copy_of_a_shared_diagnostic() {
        let report = |solver: &str, errors: &[(&'static str, &str)]| CompatibilityReport {
            solver: solver.into(),
            errors: errors
                .iter()
                .map(|(location, reason)| RequirementDiagnostic::adapter(location, *reason))
                .collect(),
            ..CompatibilityReport::default()
        };
        let joined =
            report("a", &[("pair", "a declares no route"), ("x", "same"), ("y", "only a")])
                .join(report(
                    "b",
                    &[("pair", "b declares no route"), ("x", "same"), ("z", "only b")],
                ))
                .join(report("c", &[("pair", "c declares no route")]));
        assert_eq!(joined.solver, "a + b + c");
        let reasons: Vec<_> = joined.errors.iter().map(|d| d.reason.as_str()).collect();
        assert_eq!(
            reasons,
            [
                "a declares no route; b declares no route; c declares no route",
                "same",
                "only a",
                "only b"
            ]
        );
    }
}
