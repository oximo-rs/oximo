//! Declared solver profiles and accumulated compatibility reports.

use std::borrow::Cow;

use crate::{
    ExpressionOperator, ModelFeatures, ModelRequirements, Requirement, RequirementEntity,
    RequirementOrigin,
};
pub use oximo_core::target::{ConditionInfo, ConditionResolution, ReformulationInfo, RouteKind};
use oximo_core::{
    Affine, FunctionKind, Nonlinear, ObjectiveSet, Quadratic, ScalarFunctionData,
    SemanticConstraintId, SemanticType, Sos1, Sos2, SosType,
};
use oximo_expr::ExprClass;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PairSignature {
    pub function: SemanticType,
    pub set: SemanticType,
}
impl PairSignature {
    pub fn of<F: 'static, S: 'static>() -> Self {
        Self { function: SemanticType::of::<F>(), set: SemanticType::of::<S>() }
    }
}

/// External uncertainty is explicit and does not imply confirmed compatibility.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequirementSupport {
    Supported,
    Unsupported,
    Conditional(&'static str),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequirementAlternative {
    pub requirement: Requirement,
    pub support: RequirementSupport,
}

#[derive(Clone, Debug)]
pub struct RequirementDiagnostic {
    /// Primary failure, or the alternative supplying a conditional acceptance.
    pub requirement: Requirement,
    pub origins: Vec<RequirementOrigin>,
    /// Every considered representation and its resolved support result.
    pub alternatives: Vec<RequirementAlternative>,
    pub reason: String,
}
impl RequirementDiagnostic {
    pub fn new(
        requirement: Requirement,
        origins: Vec<RequirementOrigin>,
        reason: impl Into<String>,
    ) -> Self {
        let alternatives = vec![RequirementAlternative {
            requirement: requirement.clone(),
            support: RequirementSupport::Unsupported,
        }];
        Self { requirement, origins, alternatives, reason: reason.into() }
    }

    /// First constraint origin, when one exists.
    pub fn constraint(&self) -> Option<SemanticConstraintId> {
        self.origins.iter().find_map(|origin| match origin.entity {
            RequirementEntity::Constraint(id) => Some(id),
            _ => None,
        })
    }

    /// All captured source locations, in declaration order.
    pub fn location(&self) -> String {
        self.origins.iter().map(|origin| origin.location.as_str()).collect::<Vec<_>>().join(", ")
    }

    pub fn adapter(location: &'static str, reason: impl Into<String>) -> Self {
        Self::new(
            Requirement::AdapterRestriction(location),
            vec![RequirementOrigin {
                entity: RequirementEntity::Model,
                location: location.into(),
                declared_constraint: None,
            }],
            reason,
        )
    }
}

#[derive(Clone, Debug, Default)]
pub struct CompatibilityReport {
    pub solver: String,
    pub errors: Vec<RequirementDiagnostic>,
    pub conditions: Vec<RequirementDiagnostic>,
}
impl CompatibilityReport {
    /// Whether a solve attempt is allowed; external uncertainty may remain.
    pub fn is_supported(&self) -> bool {
        self.errors.is_empty()
    }

    pub fn is_confirmed(&self) -> bool {
        self.errors.is_empty() && self.conditions.is_empty()
    }

    /// # Errors
    /// Returns the complete typed compatibility report when requirements are unmet.
    pub fn into_result(self) -> Result<(), crate::SolverError> {
        if self.is_supported() {
            Ok(())
        } else {
            Err(crate::SolverError::IncompatibleModel(Box::new(self)))
        }
    }
}
impl std::fmt::Display for CompatibilityReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} model compatibility", self.solver)?;
        for diagnostic in &self.errors {
            write!(
                f,
                "\n{}: unmet {}: {}",
                diagnostic.location(),
                diagnostic.requirement,
                diagnostic.reason
            )?;
            display_alternatives(f, diagnostic)?;
        }
        for diagnostic in &self.conditions {
            write!(
                f,
                "\n{}: conditional {}: {}",
                diagnostic.location(),
                diagnostic.requirement,
                diagnostic.reason
            )?;
            display_alternatives(f, diagnostic)?;
        }
        Ok(())
    }
}

fn display_alternatives(
    f: &mut std::fmt::Formatter<'_>,
    diagnostic: &RequirementDiagnostic,
) -> std::fmt::Result {
    if diagnostic.alternatives.len() > 1 {
        for alternative in &diagnostic.alternatives {
            write!(f, "\n  alternative {}: ", alternative.requirement)?;
            match alternative.support {
                RequirementSupport::Supported => f.write_str("supported")?,
                RequirementSupport::Unsupported => f.write_str("unsupported")?,
                RequirementSupport::Conditional(reason) => write!(f, "conditional: {reason}")?,
            }
        }
    }
    Ok(())
}

/// One declared function-in-set pair and the route it takes to the solver.
#[derive(Clone, Copy, Debug)]
pub struct SupportEntry {
    function: fn() -> SemanticType,
    set: fn() -> SemanticType,
    pub route: RouteKind,
}

impl SupportEntry {
    /// Declare `F`-in-`S` with `route`. `F` is the owned function representation.
    pub const fn new<F: 'static, S: 'static>(route: RouteKind) -> Self {
        Self { function: SemanticType::of::<F>, set: SemanticType::of::<S>, route }
    }

    pub fn function(&self) -> SemanticType {
        (self.function)()
    }

    pub fn set(&self) -> SemanticType {
        (self.set)()
    }

    pub fn signature(&self) -> PairSignature {
        PairSignature { function: self.function(), set: self.set() }
    }
}

/// The bit set of `operators`, for static profiles.
pub const fn operator_bits(operators: &[ExpressionOperator]) -> u64 {
    let mut bits = 0;
    let mut index = 0;
    while index < operators.len() {
        bits |= operators[index].bit();
        index += 1;
    }
    bits
}

/// A whole-model restriction that no single pair expresses, for example a
/// backend that solves quadratic objectives and integer variables, but not both.
#[derive(Clone, Debug)]
pub struct CombinationRule {
    pub rejects: fn(&ModelFeatures) -> bool,
    pub reason: std::borrow::Cow<'static, str>,
}

/// Function-in-set support for one backend configuration.
///
/// Backends declare their profile with [`crate::profile!`], which generates
/// the support table and implements [`oximo_core::Supports`] for compile-time
/// checks. Unlisted pairs and operators are unsupported.
#[derive(Clone, Debug)]
pub struct SolverProfile {
    pub name: Cow<'static, str>,
    entries: Cow<'static, [SupportEntry]>,
    operators: u64,
    rules: Cow<'static, [CombinationRule]>,
    uncertainty: Option<&'static str>,
}

impl SolverProfile {
    /// A profile from a static table, as generated by [`crate::profile!`].
    pub const fn from_static(
        name: &'static str,
        entries: &'static [SupportEntry],
        operators: u64,
        rules: &'static [CombinationRule],
    ) -> Self {
        Self {
            name: Cow::Borrowed(name),
            entries: Cow::Borrowed(entries),
            operators,
            rules: Cow::Borrowed(rules),
            uncertainty: None,
        }
    }

    /// An empty profile that supports nothing.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: Cow::Owned(name.into()),
            entries: Cow::Borrowed(&[]),
            operators: 0,
            rules: Cow::Borrowed(&[]),
            uncertainty: None,
        }
    }

    /// Declared pairs, in declaration order.
    pub fn entries(&self) -> &[SupportEntry] {
        &self.entries
    }

    /// Whole-model restrictions.
    pub fn rules(&self) -> &[CombinationRule] {
        &self.rules
    }

    /// Supported expression operators.
    pub fn operators(&self) -> impl Iterator<Item = ExpressionOperator> + '_ {
        ExpressionOperator::ALL.iter().copied().filter(|operator| self.supports_operator(*operator))
    }

    pub fn supports_operator(&self, operator: ExpressionOperator) -> bool {
        self.operators & operator.bit() != 0
    }

    /// Declare or replace the route of `F`-in-`S`.
    #[must_use]
    pub fn with_pair<F: 'static, S: 'static>(self, route: RouteKind) -> Self {
        self.with_entries([SupportEntry::new::<F, S>(route)])
    }

    /// Declare or replace several pairs.
    #[must_use]
    pub fn with_entries(mut self, entries: impl IntoIterator<Item = SupportEntry>) -> Self {
        for entry in entries {
            let signature = entry.signature();
            let owned = self.entries.to_mut();
            owned.retain(|existing| existing.signature() != signature);
            owned.push(entry);
        }
        self
    }

    /// Remove `F`-in-`S`, for configurations that narrow a backend's support.
    #[must_use]
    pub fn without_pair<F: 'static, S: 'static>(mut self) -> Self {
        let signature = PairSignature::of::<F, S>();
        if self.entries.iter().any(|entry| entry.signature() == signature) {
            self.entries.to_mut().retain(|entry| entry.signature() != signature);
        }
        self
    }

    #[must_use]
    pub fn reject_combination(
        mut self,
        rejects: fn(&ModelFeatures) -> bool,
        reason: impl Into<std::borrow::Cow<'static, str>>,
    ) -> Self {
        self.rules.to_mut().push(CombinationRule { rejects, reason: reason.into() });
        self
    }

    #[must_use]
    pub fn with_external_uncertainty(mut self, reason: &'static str) -> Self {
        self.uncertainty = Some(reason);
        self
    }

    #[must_use]
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = Cow::Owned(name.into());
        self
    }

    /// The declared route for a pair.
    /// Scalar functions match by expression class.
    /// A dynamic-degree scalar function in a scalar set uses the affine route,
    /// with its degree classified at solve time ([`RouteKind::dynamic`]), as
    /// generated by `profile!`.
    pub fn route(&self, signature: PairSignature) -> Option<RouteKind> {
        let function = match signature.function.function_kind() {
            FunctionKind::Scalar(Some(class)) => scalar_signature(class),
            FunctionKind::Scalar(None)
                if oximo_core::target::vocabulary::is_scalar_set(signature.set) =>
            {
                let affine = PairSignature {
                    function: SemanticType::of::<ScalarFunctionData<Affine>>(),
                    set: signature.set,
                };
                return self.route(affine).map(RouteKind::dynamic);
            }
            _ => signature.function,
        };

        self.entries
            .iter()
            .find(|entry| entry.function() == function && entry.set() == signature.set)
            .map(|entry| entry.route)
    }

    /// Whether the profile declares any route for `F`-in-`S`, including routes
    /// through conditions or explicit reformulations. Determines whether a typed
    /// model accepts the pair. Use [`Self::is_confirmed`] to check whether the
    /// pair is accepted at solve time without conditions.
    pub fn declares<F: 'static, S: 'static>(&self) -> bool {
        self.declares_signature(PairSignature::of::<F, S>())
    }

    /// [`Self::declares`] for a runtime signature. As in the impls `profile!`
    /// generates, an unqualified SOS signature needs both kinds.
    pub fn declares_signature(&self, signature: PairSignature) -> bool {
        if let Some(kinds) = unqualified_sos_kinds(signature) {
            return kinds.into_iter().all(|kind| self.route(kind).is_some());
        }

        self.route(signature).is_some()
    }

    /// Whether support for this SOS kind is confirmed. Use `sos_support` to
    /// retain conditional support details.
    pub fn is_sos_confirmed(&self, kind: SosType) -> bool {
        matches!(self.sos_support(kind), RequirementSupport::Supported)
    }

    /// Whether solving accepts `F`-in-`S` without conditions, explicit
    /// reformulations or external uncertainty. Use `constraint_support` to
    /// retain conditional support details, and [`Self::declares`] to ask
    /// whether a typed model accepts the pair.
    pub fn is_confirmed<F: 'static, S: 'static>(&self) -> bool {
        matches!(
            self.constraint_support(PairSignature::of::<F, S>()),
            RequirementSupport::Supported
        )
    }

    /// Resolve kind-specific SOS support, including conditions.
    pub fn sos_support(&self, kind: SosType) -> RequirementSupport {
        self.support(&Requirement::Pair(sos_signature(kind)))
    }

    pub fn constraint_support(&self, signature: PairSignature) -> RequirementSupport {
        self.support(&Requirement::Pair(signature))
    }

    /// Support for objectives of `function`, in either sense.
    pub fn objective_support(&self, function: SemanticType) -> RequirementSupport {
        self.support(&Requirement::Pair(PairSignature {
            function,
            set: SemanticType::of::<ObjectiveSet>(),
        }))
    }

    /// Support for one requirement.
    ///
    ///Pairs whose conditions depend on a classified alternative, such as a
    /// dynamic-degree scalar function, report
    /// [`Unsupported`](RequirementSupport::Unsupported). The classified pair
    /// determines support when solving. With
    /// [external uncertainty](Self::with_external_uncertainty), supported pairs
    /// are reported as conditional because the external component determines
    /// support. [`check`](Self::check) reports that uncertainty once for the
    /// model combination.
    pub fn support(&self, requirement: &Requirement) -> RequirementSupport {
        match self.resolve(requirement) {
            RequirementSupport::Supported if matches!(requirement, Requirement::Pair(_)) => self
                .uncertainty
                .map_or(RequirementSupport::Supported, RequirementSupport::Conditional),
            support => support,
        }
    }

    fn resolve(&self, requirement: &Requirement) -> RequirementSupport {
        let supported = match requirement {
            Requirement::ObjectiveDeclared
            | Requirement::GdpReformulated
            | Requirement::AdapterRestriction(_) => false,
            Requirement::Pair(signature) => return query_constraint(self, *signature),
            Requirement::Operator(operator) => self.supports_operator(*operator),
            Requirement::Combination(features) => {
                !self.rules.iter().any(|rule| (rule.rejects)(features))
            }
        };
        if supported {
            if let Some(reason) =
                self.uncertainty.filter(|_| matches!(requirement, Requirement::Combination(_)))
            {
                return RequirementSupport::Conditional(reason);
            }
            RequirementSupport::Supported
        } else {
            RequirementSupport::Unsupported
        }
    }

    /// Check the current model's structural requirements, reusing only revision-valid summaries.
    /// Local numeric and adapter route checks belong to `Solver::validate_model`.
    pub fn check_model(&self, model: &oximo_core::ModelCore) -> CompatibilityReport {
        let requirements = crate::requirements::for_matching(model);
        self.check_with_origins(model, &requirements)
    }

    /// Create a lowering context for `model` and check compatibility using the
    /// same analysis that will be used for lowering.
    ///
    /// # Errors
    /// Returns [`crate::SolverError::IncompatibleModel`] if the model is
    /// incompatible, or propagates errors from
    /// [`crate::prepare::LoweringContext::new`].
    #[doc(hidden)]
    pub fn prepare_checked<'a>(
        &self,
        model: &'a oximo_core::ModelCore,
    ) -> Result<crate::prepare::LoweringContext<'a>, crate::SolverError> {
        self.check_preparation(model, || crate::prepare::LoweringContext::new(model))
    }

    /// Check `model` using the context captured by `prepare`.
    ///
    /// If no context can capture the model, return the full report
    /// from [`Self::check_model`] instead.
    pub(crate) fn check_preparation<'a>(
        &self,
        model: &'a oximo_core::ModelCore,
        prepare: impl FnOnce() -> Result<crate::prepare::LoweringContext<'a>, crate::SolverError>,
    ) -> Result<crate::prepare::LoweringContext<'a>, crate::SolverError> {
        if model.ensure_objective_declared().is_err() || model.has_unreformulated_gdp() {
            self.check_model(model).into_result()?;
        }
        let prepared = prepare()?;
        self.check_prepared(model, &prepared)?.into_result()?;

        Ok(prepared)
    }

    /// Match the same requirements and retain the same diagnostic origins using
    /// a preparation's captured numeric analysis. Reject stale or foreign views.
    ///
    /// # Errors
    /// Returns an error when the preparation no longer describes this model.
    #[doc(hidden)]
    pub fn check_prepared(
        &self,
        model: &oximo_core::ModelCore,
        prepared: &crate::prepare::LoweringContext<'_>,
    ) -> Result<CompatibilityReport, crate::SolverError> {
        prepared.ensure_matches(model)?;
        let requirements = crate::requirements::for_prepared(model, prepared, false);
        let report = self.check_with_prepared_origins(model, &requirements, Some(prepared));
        prepared.ensure_matches(model)?;
        Ok(report)
    }

    pub(crate) fn check_with_origins(
        &self,
        model: &oximo_core::ModelCore,
        requirements: &ModelRequirements,
    ) -> CompatibilityReport {
        self.check_with_prepared_origins(model, requirements, None)
    }

    /// Check requirements and ensure errors and conditions identify their model sources.
    ///
    /// Return the initial report when every diagnostic already has origins with
    /// nonempty locations. Otherwise, rebuild requirements with source names and
    /// check again, reusing captured analysis from `prepared` when supplied or
    /// reading the current model when it is absent.
    fn check_with_prepared_origins(
        &self,
        model: &oximo_core::ModelCore,
        requirements: &ModelRequirements,
        prepared: Option<&crate::prepare::LoweringContext<'_>>,
    ) -> CompatibilityReport {
        let report = self.check(requirements);
        if report.errors.iter().chain(&report.conditions).all(|diagnostic| {
            !diagnostic.origins.is_empty()
                && diagnostic.origins.iter().all(|origin| !origin.location.is_empty())
        }) {
            report
        } else {
            // Materialize source names only when we need them.
            self.check(&prepared.map_or_else(
                || crate::requirements::for_validation(model),
                |p| crate::requirements::for_prepared(model, p, true),
            ))
        }
    }

    pub fn check(&self, requirements: &ModelRequirements) -> CompatibilityReport {
        let mut report =
            CompatibilityReport { solver: self.name.to_string(), ..CompatibilityReport::default() };

        for entry in &requirements.entries {
            let mut condition = None;
            let mut supports = smallvec::SmallVec::<[RequirementSupport; 3]>::new();
            if entry.alternatives.iter().enumerate().any(|(index, r)| {
                let support = self.resolve(r);
                supports.push(support.clone());
                match support {
                    RequirementSupport::Supported => true,
                    RequirementSupport::Conditional(reason) => {
                        // Name the first conditional alternative, the declared pair
                        // when it is conditional.
                        condition.get_or_insert((index, reason));
                        false
                    }
                    RequirementSupport::Unsupported => false,
                }
            }) {
                continue;
            }
            let alternatives = entry
                .alternatives
                .iter()
                .cloned()
                .zip(supports)
                .map(|(requirement, support)| RequirementAlternative { requirement, support })
                .collect();

            if let Some((index, reason)) = condition {
                report.conditions.push(RequirementDiagnostic {
                    requirement: entry.alternatives[index].clone(),
                    origins: entry.origins.clone(),
                    alternatives,
                    reason: reason.into(),
                });
                continue;
            }
            let Some(requirement) = entry.alternatives.first() else {
                report.errors.push(RequirementDiagnostic::adapter(
                    "requirement alternatives",
                    "no representation alternatives supplied",
                ));
                continue;
            };

            let reason = match requirement {
                Requirement::ObjectiveDeclared => {
                    "no objective or feasibility direction declared".into()
                }
                Requirement::GdpReformulated => "GDP requires explicit reformulation".into(),
                Requirement::Pair(_) => entry
                    .alternatives
                    .iter()
                    .find_map(|alternative| match alternative {
                        Requirement::Pair(signature) => {
                            self.route(*signature).and_then(route_reformulation)
                        }
                        _ => None,
                    })
                    .map_or_else(
                        || "unsupported function/set pair".into(),
                        |info| {
                            format!(
                                "requires explicit reformulation ({}): call {} or {} before solving",
                                info.name, info.apply, info.copy
                            )
                        },
                    ),
                Requirement::Combination(features) => self
                    .rules
                    .iter()
                    .filter(|rule| (rule.rejects)(features))
                    .map(|rule| rule.reason.as_ref())
                    .collect::<Vec<_>>()
                    .join("; "),
                _ => "unsupported by this solver configuration".into(),
            };
            report.errors.push(RequirementDiagnostic {
                requirement: requirement.clone(),
                origins: entry.origins.clone(),
                alternatives,
                reason: if reason.is_empty() {
                    "unsupported model combination".into()
                } else {
                    reason
                },
            });
        }
        report
    }
}

/// Option-dependent profiles, built once per distinct option key.
#[derive(Debug)]
pub struct ProfileCache<K> {
    entries: std::sync::Mutex<Vec<(K, &'static SolverProfile)>>,
}

impl<K: PartialEq> ProfileCache<K> {
    /// An empty cache, for a `static`.
    #[must_use]
    pub const fn new() -> Self {
        Self { entries: std::sync::Mutex::new(Vec::new()) }
    }

    /// Returns the profile for `key`, building it on the first call.
    /// The key is owned only when inserted, and `build` runs outside the lock.
    /// Concurrent misses may build the same key, but only the first result is cached.
    /// If `build` panics, nothing is cached and a later call tries again.
    pub fn get<Q>(&self, key: &Q, build: impl FnOnce() -> SolverProfile) -> &'static SolverProfile
    where
        Q: ?Sized + PartialEq + ToOwned<Owned = K>,
        K: std::borrow::Borrow<Q>,
    {
        let lock = || self.entries.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let find = |entries: &[(K, &'static SolverProfile)]| {
            entries.iter().find(|(cached, _)| cached.borrow() == key).map(|(_, profile)| *profile)
        };
        if let Some(profile) = find(&lock()) {
            return profile;
        }

        let built = build();
        let mut entries = lock();
        if let Some(profile) = find(&entries) {
            return profile;
        }

        let profile: &'static SolverProfile = Box::leak(Box::new(built));
        entries.push((key.to_owned(), profile));

        profile
    }
}

impl<K: PartialEq> Default for ProfileCache<K> {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn scalar_signature(class: ExprClass) -> SemanticType {
    match class {
        ExprClass::Linear => SemanticType::of::<ScalarFunctionData<Affine>>(),
        ExprClass::Quadratic => SemanticType::of::<ScalarFunctionData<Quadratic>>(),
        ExprClass::Nonlinear => SemanticType::of::<ScalarFunctionData<Nonlinear>>(),
    }
}

/// Check whether the signature is a scalar inequality, equality, or interval set.
pub(crate) fn scalar_set(signature: SemanticType) -> bool {
    oximo_core::target::vocabulary::is_scalar_comparison_set(signature)
}

/// The reformulation a route asks the user to apply, if any.
fn route_reformulation(route: RouteKind) -> Option<ReformulationInfo> {
    match route {
        RouteKind::After(info) | RouteKind::NativeIfElse(_, info) => Some(info),
        RouteKind::Native | RouteKind::NativeIf(_) | RouteKind::Deferred => None,
    }
}

/// The signature of one SOS kind.
pub(crate) fn sos_signature(kind: SosType) -> PairSignature {
    match kind {
        SosType::Sos1 => PairSignature::of::<oximo_core::VariableVectorData, Sos1>(),
        SosType::Sos2 => PairSignature::of::<oximo_core::VariableVectorData, Sos2>(),
    }
}

pub(crate) fn unqualified_sos_kinds(signature: PairSignature) -> Option<[PairSignature; 2]> {
    (signature.function.is::<oximo_core::VariableVectorData>()
        && signature.set.is::<oximo_core::SpecialOrderedSet>())
    .then(|| [SosType::Sos1, SosType::Sos2].map(sos_signature))
}

/// Resolve a declared route at solve time.
///
/// - `NativeIf` follows its [`ConditionResolution`]. A requirement alternative
///   decides support through classification or recognition, so the declared
///   pair remains unsupported. The backend's option-dependent
///   [`Solver::profile`](crate::Solver::profile) leaves it conditional until
///   resolved. Backend-local validation confirms support.
/// - `NativeIfElse` remains unsupported until an alternative or profile
///   rewrite resolves the condition. The error names the required
///   reformulation.
/// - `Deferred`, used by untyped targets, makes no support promise. It is
///   conditional only in a manually constructed profile.
fn route_support(route: RouteKind) -> RequirementSupport {
    match route {
        RouteKind::NativeIf(info) => match info.resolution {
            ConditionResolution::ByAlternative => RequirementSupport::Unsupported,
            ConditionResolution::ByProfile => RequirementSupport::Conditional(info.description),
            ConditionResolution::ByBackend => RequirementSupport::Supported,
        },
        RouteKind::Native => RequirementSupport::Supported,
        RouteKind::Deferred => RequirementSupport::Conditional(
            "the profile defers this pair to the backend's own check when solving",
        ),
        RouteKind::After(_) | RouteKind::NativeIfElse(..) => RequirementSupport::Unsupported,
    }
}

/// Determine support for a function/set pair independently of model combinations.
fn query_constraint(solver: &SolverProfile, signature: PairSignature) -> RequirementSupport {
    if signature.function.is::<oximo_core::VariableVectorData>()
        && signature.set.is::<oximo_core::SpecialOrderedSet>()
    {
        // An unqualified SOS signature promises both kinds.
        // A concrete model instead requires its resolved kind.
        let kind = |kind| solver.resolve(&Requirement::Pair(sos_signature(kind)));
        return match (kind(SosType::Sos1), kind(SosType::Sos2)) {
            (RequirementSupport::Unsupported, _) | (_, RequirementSupport::Unsupported) => {
                RequirementSupport::Unsupported
            }
            (RequirementSupport::Supported, RequirementSupport::Supported) => {
                RequirementSupport::Supported
            }
            (RequirementSupport::Conditional(a), RequirementSupport::Conditional(b)) if a != b => {
                RequirementSupport::Conditional(
                    "SOS1 and SOS2 have separate support conditions; query sos_support for each kind",
                )
            }
            (RequirementSupport::Conditional(reason), _)
            | (_, RequirementSupport::Conditional(reason)) => {
                RequirementSupport::Conditional(reason)
            }
        };
    }

    // A runtime-classified scalar takes a `RuntimeDegree` route.
    solver.route(signature).map_or(RequirementSupport::Unsupported, route_support)
}
