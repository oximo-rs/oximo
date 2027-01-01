//! Inside-out Hull with local child auxiliaries and scoped aggregation equations.
//!
//! - Hector D. Perez and Ignacio E. Grossmann (2024), "Extensions to generalized
//!   disjunctive programming: hierarchical structures and first-order logic",
//!   Optimization and Engineering 25, 959–998, section 3.3.
//!   <https://doi.org/10.1007/s11081-023-09831-x>
//! - Kevin C. Furman, Nicolas W. Sawaya, and Ignacio E. Grossmann (2020),
//!   "A computationally useful algebraic representation of nonlinear disjunctive
//!   convex sets using the perspective function", Computational Optimization and
//!   Applications 76, 589–614.
//!   <https://doi.org/10.1007/s10589-020-00176-0>
//! - Sergey Gusev and David E. Bernal Neira, "Exact Hull Reformulation for
//!   Quadratically Constrained Generalized Disjunctive Programs",
//!   <https://doi.org/10.48550/arXiv.2508.16093>
//! - Sebastián Ceria and João Soares (1999), "Convex programming for disjunctive
//!   convex optimization", Mathematical Programming 86, 595–614.
//!   <https://doi.org/10.1007/s101070050106>

use super::big_m::{
    BigMRowAnalysis, ConicBigM, analyze_big_m_row, checked_big_m_row, conic_big_m, row_m,
};
use super::plan::{Linear, PlanBuilder, Products, check_private_nodes, push_weighted};
use super::{
    GdpError, GdpHullDomainContext, GdpHullScope, GdpMethod, GdpReformulationOptions,
    GdpSizeLimits, Hull, HullConeForm, HullInclusivePolicy, HullQuadratic, Overrides,
};
use crate::bounds::{BoundError, Bounder, Bounds};
use oximo_core::ModelCore;
use oximo_core::gdp::{
    BooleanId, BoundSide, DisjunctConstraintId, DisjunctConstraintRecord, DisjunctSocConstraintId,
    DisjunctionId, DisjunctionKind, GdpDisjunctionArtifacts, GdpHullActivation,
    GdpHullBranchSumMapping, GdpHullEpigraphMapping, GdpHullFallbackForm, GdpHullPatternMapping,
    GdpHullQuadraticFallback, GdpHullQuadraticFallbackReason, GdpHullUnshiftedMapping,
    GdpHullVariableMapping, GdpMethodKind, GdpPendingStarts, GdpRowArtifacts, GdpSnapshot,
    GdpSocArtifacts,
};
use oximo_core::{
    Domain, ExprArena, ExprId, ExprNode, GeneratedConstraintId, GeneratedSocConstraintId,
    GeneratedVarId, SocHead, VarId,
};
use oximo_expr::{
    AffineResidual, CurvatureError, EvalContext, LinearTerms, ParamId, QuadraticFactor,
    QuadraticTerms, RotatedHeads, RotatedQuadratic, WeightedExpr, evaluate, extract_linear,
    split_affine, split_linear,
};
use rustc_hash::{FxHashMap, FxHashSet};
use smol_str::SmolStr;
use std::collections::hash_map::Entry;
use std::sync::Arc;

/// All private-arena appends pass through a checked node budget.
struct PlanningArena {
    inner: ExprArena,
    limit: Option<usize>,
    // Reused by row construction, DAG rewrites and mixed Big-M analysis.
    coefficient_slots: FxHashMap<VarId, usize>,
    // Normalization removes zero terms, so its slot indices cannot be used
    // for recovery. Rebuild values here while retaining the map's capacity.
    recovery_coefficients: FxHashMap<VarId, f64>,
}

impl std::ops::Deref for PlanningArena {
    type Target = ExprArena;

    fn deref(&self) -> &ExprArena {
        &self.inner
    }
}

impl PlanningArena {
    fn new(source: &ExprArena, limit: Option<usize>) -> Result<Self, GdpError> {
        check_private_nodes(source.len(), limit)?;

        Ok(Self {
            inner: source.__clone_with_additional_capacity(0),
            limit,
            coefficient_slots: FxHashMap::default(),
            recovery_coefficients: FxHashMap::default(),
        })
    }

    fn push(&mut self, node: ExprNode) -> Result<ExprId, GdpError> {
        let required = self.inner.len().checked_add(1).ok_or(GdpError::Capacity)?;
        check_private_nodes(required, self.limit)?;

        Ok(self.inner.push(node))
    }

    fn affine_body(&mut self, mut linear: Linear) -> Result<RowBody, GdpError> {
        linear.normalize(&mut self.coefficient_slots)?;

        Ok(RowBody::normalized_affine(linear))
    }

    /// Expose affine coefficients before substituting active selectors.
    fn split_source(
        &mut self,
        root: ExprId,
    ) -> Result<(LinearTerms<'static>, Vec<WeightedExpr>), GdpError> {
        let (affine, residual) = split_affine(self, root);
        let affine = affine.into_owned();
        if !affine.constant.is_finite() || affine.coeffs.iter().any(|&(_, c)| !c.is_finite()) {
            return Err(GdpError::NumericOverflow);
        }

        if matches!(self.get(root), ExprNode::Add(_) | ExprNode::Unary(oximo_expr::UnaryOp::Neg, _))
            && matches!(residual[..], [AffineResidual::Full(term)] if term.id() == root)
            && extract_linear(self, root).is_some()
        {
            return Err(GdpError::NumericOverflow);
        }

        let mut parts = Vec::with_capacity(residual.len());
        for residual in residual {
            let mut term = residual.source();
            if let AffineResidual::Full(_) = residual {
                parts.push(term);
                continue;
            }
            let ExprNode::Quadratic(q) = self.get(term.id()) else {
                unreachable!("quadratic residual must reference a Quadratic node")
            };
            if !q.linear().is_empty() || q.constant() != 0.0 {
                let stripped = oximo_expr::QuadraticTerms::from_coefficients(
                    q.quadratic().to_vec(),
                    Vec::new(),
                    0.0,
                )
                .expect("validated polynomial subset");
                term = term.with_id(self.push(ExprNode::Quadratic(Arc::new(stripped)))?);
            }
            parts.push(term);
        }

        Ok((affine, parts))
    }

    fn weighted(&mut self, term: WeightedExpr) -> Result<ExprId, GdpError> {
        push_weighted(term, |node| self.push(node))
    }

    fn constant(&mut self, value: f64) -> Result<ExprId, GdpError> {
        self.push(ExprNode::Const(value))
    }

    fn var(&mut self, variable: VarId) -> Result<ExprId, GdpError> {
        self.push(ExprNode::Var(variable))
    }

    fn linear(&mut self, coeffs: Vec<(VarId, f64)>, constant: f64) -> Result<ExprId, GdpError> {
        self.push(ExprNode::Linear { coeffs, constant })
    }
}

pub(super) fn validate_method(method: GdpMethod) -> Result<(), GdpError> {
    if let GdpMethod::Hull(settings) = method {
        if !settings.epsilon.is_finite() || settings.epsilon <= 0.0 || settings.epsilon >= 1.0 {
            return Err(GdpError::InvalidHullEpsilon(settings.epsilon));
        }

        if matches!(settings.inclusive_policy, HullInclusivePolicy::Enumerate { max_patterns: 0 }) {
            return Err(GdpError::HullPatternLimit { disjunction: "settings".into(), limit: 0 });
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum Origin {
    Numeric(usize),
    Disjunction(usize),
    Bounds(usize),
    Unshifted(usize),
    Epigraph(usize),
    Cone(usize),
}

/// Whether a coordinate is physical or local to a Boolean activation subtree.
#[derive(Clone, Copy, Debug)]
enum CoordinateScope {
    Physical,
    ActivationLocal { owner: BooleanId },
}

#[derive(Clone, Copy, Debug)]
enum RowKind {
    Source(DisjunctConstraintId),
    SourceCone(DisjunctSocConstraintId),
    CopyBound,
    Selection,
    PatternExclusion,
    Aggregation { source: VarId, coordinates: CoordinateScope },
    Reformulated,
}

impl RowKind {
    fn source_constraint(self) -> Option<DisjunctConstraintId> {
        match self {
            Self::Source(source) => Some(source),
            _ => None,
        }
    }

    fn source_cone(self) -> Option<DisjunctSocConstraintId> {
        match self {
            Self::SourceCone(source) => Some(source),
            _ => None,
        }
    }
}

/// A local row holds without another ancestor reformulation when its
/// activation is zero.
#[derive(Clone, Copy, Debug)]
enum RowEnforcement {
    Conditional,
    Homogeneous { activation: GdpHullActivation },
    Perspective { activation: GdpHullActivation },
}

impl RowEnforcement {
    fn local_activation(self) -> Option<GdpHullActivation> {
        match self {
            Self::Conditional => None,
            Self::Homogeneous { activation } | Self::Perspective { activation } => Some(activation),
        }
    }
}

#[derive(Clone, Debug)]
struct AffineBody {
    linear: Linear,
    support: Arc<[VarId]>,
}

/// Explicit cone `||members|| <= t` or `||members||^2 <= 2 u v`, `u, v >= 0`.
#[derive(Clone, Debug)]
struct ConeBody {
    members: Vec<Linear>,
    head: SocHead<Linear>,
    /// Exact algebraic form of a CEHR cone, `sign*x'Qx - 2 u v`.
    expression: Option<ExprId>,
    signed_heads: bool,
    relaxed: bool,
    /// Every coordinate of a component.
    support: Arc<[VarId]>,
}

#[derive(Clone, Debug)]
enum RowBody {
    Affine(Arc<AffineBody>),
    Expression(ExprId),
    Cone(Arc<ConeBody>),
}

impl ConeBody {
    fn new(
        members: Vec<Linear>,
        head: SocHead<Linear>,
        expression: Option<ExprId>,
        signed_heads: bool,
    ) -> Self {
        let mut support: Vec<_> = members
            .iter()
            .chain(head.iter())
            .flat_map(|l| l.terms.iter().map(|&(v, _)| v))
            .collect();
        support.sort_unstable_by_key(|v| v.index());
        support.dedup();
        Self { members, head, expression, signed_heads, relaxed: false, support: support.into() }
    }

    const fn relaxed(mut self, relaxed: bool) -> Self {
        self.relaxed = relaxed;
        self
    }

    /// `||L'u||^2 <= 2 (t/2) y` for `sign*u'Qu <= t*y` with `sign*Q = L L'`,
    /// where `coordinates` maps the factor's variables to `u`.
    fn epigraph(
        factor: &QuadraticFactor,
        coordinates: &FxHashMap<VarId, VarId>,
        epigraph: VarId,
        guard: &Linear,
        expression: ExprId,
    ) -> Self {
        let members = factor
            .rows()
            .map(|f| Linear {
                constant: 0.0,
                terms: f.iter().map(|&(v, c)| (coordinates[&v], c)).collect(),
            })
            .collect();
        let head = SocHead::Rotated(Linear::variable(epigraph).scaled(0.5), guard.clone());
        Self::new(members, head, Some(expression), false)
    }
}

impl RowBody {
    /// The caller has normalized the coefficients and checked finite numbers.
    fn normalized_affine(linear: Linear) -> Self {
        let mut support: Vec<_> = linear.terms.iter().map(|&(v, _)| v).collect();
        support.sort_unstable_by_key(|v| v.index());

        Self::Affine(Arc::new(AffineBody { linear, support: support.into() }))
    }

    fn split<'a>(&'a self, arena: &'a ExprArena) -> (LinearTerms<'a>, Vec<WeightedExpr>) {
        match self {
            Self::Affine(body) => {
                (LinearTerms::borrowed(&body.linear.terms, body.linear.constant), Vec::new())
            }
            Self::Expression(root) => split_linear(arena, *root),
            Self::Cone(_) => unreachable!("cone rows are handled before splitting"),
        }
    }
}

#[derive(Clone, Debug)]
struct Row {
    body: RowBody,
    lower: f64,
    upper: f64,
    name: SmolStr,
    origins: Vec<Origin>,
    kind: RowKind,
    enforcement: RowEnforcement,
    /// Roundoff allowance from source coefficients, propagated unchanged through
    /// transformations so large reference/M coefficients cannot inflate it.
    roundoff: f64,
}

struct PreparedSource {
    body: RowBody,
    offsets: Vec<f64>,
    roundoff: f64,
}

impl PreparedSource {
    fn row(
        &self,
        source: &DisjunctConstraintRecord,
        index: usize,
        start: usize,
    ) -> Result<Row, GdpError> {
        let (lower, upper) = if self.offsets.is_empty() {
            (source.lower, source.upper)
        } else {
            (
                substitute_bound(
                    source.lower,
                    &self.offsets,
                    self.roundoff,
                    (&source.name, BoundSide::Lower),
                )?,
                substitute_bound(
                    source.upper,
                    &self.offsets,
                    self.roundoff,
                    (&source.name, BoundSide::Upper),
                )?,
            )
        };

        Ok(Row {
            body: self.body.clone(),
            lower,
            upper,
            roundoff: self.roundoff,
            name: source.name.clone(),
            origins: vec![Origin::Numeric(index - start)],
            kind: RowKind::Source(DisjunctConstraintId(u32::try_from(index).expect("row ID"))),
            enforcement: RowEnforcement::Conditional,
        })
    }
}

/// Coordinates used by each branch and the branches using each coordinate.
struct HullSupport {
    coordinates: Vec<VarId>,
    branches: Vec<Vec<VarId>>,
    using: FxHashMap<VarId, Vec<usize>>,
}

impl HullSupport {
    fn copy_count(&self, combined: &FxHashMap<VarId, Linear>) -> Result<usize, GdpError> {
        self.coordinates.iter().try_fold(0_usize, |count, variable| {
            let copies = if combined.contains_key(variable) {
                self.using[variable].len() + 1
            } else {
                self.branches.len()
            };

            count.checked_add(copies).ok_or(GdpError::Capacity)
        })
    }
}

struct Substitution {
    activation: GdpHullActivation,
    branch: Option<BooleanId>,
    scope: GdpHullScope,
    guard: Linear,
    denominator: Option<ExprId>,
    copies: FxHashMap<VarId, VarId>,
    nonlinear_map: FxHashMap<VarId, ExprId>,
    nonlinear_cache: FxHashMap<ExprId, ExprId>,
    perspectives: FxHashMap<ExprId, Perspective>,
    references: Arc<FxHashMap<VarId, f64>>,
}

impl Substitution {
    /// The coordinate standing for `v` in this branch.
    fn copy(&self, v: VarId) -> VarId {
        self.copies.get(&v).copied().unwrap_or(v)
    }
}

#[derive(Clone)]
struct Perspective {
    body: ExprId,
    correction: Linear,
}

/// The form chosen for one side of a quadratic row.
enum SideForm {
    /// Exact cone rows, already built.
    Cone(Vec<Row>),
    /// A form without a cone.
    Fallback(GdpHullFallbackForm),
}

/// A row's affine part in copies, with corrections, and its perspective terms.
struct PerspectiveRow {
    transformed: Linear,
    parts: Vec<WeightedExpr>,
}

struct ReferenceContext<'a>(&'a FxHashMap<VarId, f64>);

impl EvalContext for ReferenceContext<'_> {
    fn var(&self, v: VarId) -> Option<f64> {
        Some(self.0.get(&v).copied().unwrap_or(0.0))
    }

    fn param(&self, _: ParamId) -> Option<f64> {
        None
    }
}

struct Compiler<'a> {
    model: &'a ModelCore,
    options: &'a GdpReformulationOptions,
    data: &'a GdpSnapshot,
    plan: &'a mut PlanBuilder,
    arena: PlanningArena,
    boxes: Vec<Bounds>,
    references: FxHashMap<VarId, f64>,
    binary_booleans: FxHashMap<VarId, BooleanId>,
    local_origins: FxHashMap<VarId, BooleanId>,
    provenance: oximo_core::ReformulationProvenance,
    enter: Vec<usize>,
    leave: Vec<usize>,
    enumeration_above: Vec<bool>,
    methods: &'a FxHashMap<DisjunctionId, GdpMethod>,
    overrides: &'a Overrides,
    row_reports: Vec<GdpRowArtifacts>,
    soc_reports: Vec<GdpSocArtifacts>,
    disjunction_reports: Vec<GdpDisjunctionArtifacts>,
    row_start: usize,
    soc_start: usize,
    disjunction_start: usize,
    domain_checks: Vec<(ExprId, SmolStr, GdpHullScope)>,
    pure_big_m: FxHashSet<BooleanId>,
    supports: FxHashMap<ExprId, Arc<[VarId]>>,
    prepared_sources: FxHashMap<(BooleanId, ExprId), PreparedSource>,
    activation_nodes: FxHashMap<GdpHullActivation, ExprId>,
    branch_sum_weights: FxHashMap<VarId, DisjunctionId>,
    has_children: Vec<bool>,
    unshifted: FxHashMap<VarId, VarId>,
}

impl PlanBuilder {
    pub(super) fn plan_hull(
        &mut self,
        model: &ModelCore,
        options: &GdpReformulationOptions,
        data: &GdpSnapshot,
        starts: GdpPendingStarts,
        methods: &FxHashMap<DisjunctionId, GdpMethod>,
        overrides: &Overrides,
    ) -> Result<(), GdpError> {
        let (row_start, soc_start) = (starts.rows, starts.soc_constraints);
        let disjunction_start = starts.disjunctions;
        if row_start == data.rows.len()
            && soc_start == data.soc_constraints.len()
            && disjunction_start == data.disjunctions.len()
        {
            return Ok(());
        }

        let source_arena = model.arena();
        let pure_big_m = big_m_components(data, options, methods);

        if !pure_big_m.is_empty() {
            self.plan_big_m(model, options, data, starts, methods, overrides, Some(&pure_big_m))?;
        }

        let boxes = effective_boxes(model, self, options, data, starts)?;
        let references = options
            .reference_points
            .iter()
            .map(|(&(.., v), &a)| (v.expect("validated reference handle"), a))
            .collect();
        let mut arena =
            PlanningArena::new(&source_arena, options.planning_limits.expression_nodes)?;
        for node in std::mem::take(&mut self.generated_nodes) {
            arena.push(node)?;
        }
        let mut compiler = Compiler {
            model,
            options,
            data,
            plan: self,
            arena,
            boxes,
            references,
            binary_booleans: data
                .booleans
                .iter()
                .enumerate()
                .map(|(i, b)| (b.binary, BooleanId(u32::try_from(i).expect("Boolean ID"))))
                .collect(),
            local_origins: FxHashMap::default(),
            provenance: oximo_core::ReformulationProvenance::capture(model),
            enter: vec![0; data.booleans.len()],
            leave: vec![0; data.booleans.len()],
            enumeration_above: vec![false; data.booleans.len()],
            methods,
            overrides,
            row_start,
            soc_start,
            disjunction_start,
            domain_checks: Vec::new(),
            pure_big_m,
            supports: FxHashMap::default(),
            prepared_sources: FxHashMap::default(),
            activation_nodes: FxHashMap::default(),
            branch_sum_weights: FxHashMap::default(),
            has_children: vec![false; data.booleans.len()],
            unshifted: FxHashMap::default(),
            row_reports: data
                .rows
                .iter()
                .enumerate()
                .skip(row_start)
                .map(|(i, _)| GdpRowArtifacts {
                    source: DisjunctConstraintId(u32::try_from(i).expect("row ID")),
                    constraints: Vec::new(),
                    lower_m: None,
                    upper_m: None,
                    hierarchical_m: Vec::new(),
                })
                .collect(),
            soc_reports: (soc_start..data.soc_constraints.len()).map(empty_soc_report).collect(),
            disjunction_reports: data
                .disjunctions
                .iter()
                .enumerate()
                .skip(disjunction_start)
                .map(|(i, _)| GdpDisjunctionArtifacts {
                    source: DisjunctionId(u32::try_from(i).expect("disjunction ID")),
                    constraints: Vec::new(),
                    method: GdpMethodKind::Hull,
                })
                .collect(),
        };
        compiler.compile()?;

        compiler.plan.report.planning.private_expression_nodes = compiler.arena.len();
        let mut nodes = compiler.arena.inner.__into_nodes();
        nodes.drain(..source_arena.len());
        compiler.plan.generated_nodes = nodes;

        compiler.plan.report.rows.extend(
            compiler
                .row_reports
                .into_iter()
                .filter(|r| !compiler.pure_big_m.contains(&data.rows[r.source.index()].indicator)),
        );
        compiler.plan.report.rows.sort_unstable_by_key(|r| r.source.index());
        compiler.plan.report.soc_constraints.extend(compiler.soc_reports.into_iter().filter(|r| {
            !compiler.pure_big_m.contains(&data.soc_constraints[r.source.index()].indicator)
        }));
        compiler.plan.report.soc_constraints.sort_unstable_by_key(|r| r.source.index());

        compiler.plan.report.disjunctions.extend(compiler.disjunction_reports);

        Ok(())
    }
}

fn empty_soc_report(index: usize) -> GdpSocArtifacts {
    GdpSocArtifacts {
        source: DisjunctSocConstraintId(u32::try_from(index).expect("cone ID")),
        constraints: Vec::new(),
        upper_m: None,
        head_copies: Vec::new(),
    }
}

fn effective_boxes(
    model: &ModelCore,
    plan: &mut PlanBuilder,
    options: &GdpReformulationOptions,
    data: &GdpSnapshot,
    starts: GdpPendingStarts,
) -> Result<Vec<Bounds>, GdpError> {
    let arena = model.arena();

    for row in &data.rows[starts.rows..] {
        plan.dependencies(&arena, row.lhs);
    }
    for cone in &data.soc_constraints[starts.soc_constraints..] {
        for &root in cone.components() {
            plan.dependencies(&arena, root);
        }
    }

    let source = model.resolved_variables();
    let mut bounder = Bounder::new(&arena, &source);
    if options.bound_tightening {
        bounder.tighten_global(model.constraints().algebraic(), &plan.locked_variables);
    }

    for &root in bounder.supporting_roots() {
        plan.dependencies(&arena, root);
    }
    plan.locked_constraints.extend(bounder.supporting_constraints());

    let mut boxes = source
        .iter()
        .map(|v| bounder.variable(v.id).map_err(|_| GdpError::InvalidExpression(v.name.clone())))
        .collect::<Result<Vec<_>, _>>()?;
    boxes.extend(plan.variable_bounds().map(|(lower, upper)| Bounds { lower, upper }));
    Ok(boxes)
}

impl Compiler<'_> {
    fn method(&self, index: usize) -> GdpMethod {
        self.methods
            .get(&DisjunctionId(u32::try_from(index).expect("disjunction ID")))
            .copied()
            .unwrap_or(self.options.default_method)
    }

    fn patterns(&self, index: usize, settings: Hull) -> Result<usize, GdpError> {
        let d = &self.data.disjunctions[index];
        let HullInclusivePolicy::Enumerate { max_patterns } = settings.inclusive_policy else {
            return Err(GdpError::InclusiveHull(d.name.clone()));
        };
        let count = u32::try_from(d.branches.len())
            .ok()
            .and_then(|n| 1_usize.checked_shl(n))
            .and_then(|n| n.checked_sub(1));
        count.filter(|&n| n <= max_patterns).ok_or_else(|| GdpError::HullPatternLimit {
            disjunction: d.name.clone(),
            limit: max_patterns,
        })
    }

    fn compile(&mut self) -> Result<(), GdpError> {
        let mut blocks = self.source_blocks()?;
        let mut order: Vec<_> = (self.disjunction_start..self.data.disjunctions.len()).collect();
        order.sort_unstable_by_key(|&i| {
            self.data.disjunctions[i]
                .branches
                .iter()
                .map(|b| self.leave[b.index()])
                .max()
                .unwrap_or(0)
        });
        for i in order {
            let d = &self.data.disjunctions[i];
            let parent = d.parent;
            let branches = d.branches.clone();
            let method = self.method(i);
            let pattern_start = self.plan.report.hull_patterns.len();

            let result = match method {
                GdpMethod::Hull(h) if d.kind == DisjunctionKind::AtLeastOne => {
                    self.enumerate(i, &branches, &mut blocks, h)?
                }
                GdpMethod::Hull(h) => {
                    let inputs = branches
                        .iter()
                        .map(|&b| {
                            (
                                Some(b),
                                Linear::variable(self.data.booleans[b.index()].binary),
                                std::mem::take(&mut blocks[b.index()]),
                            )
                        })
                        .collect();
                    self.hull(Some(i), inputs, h, None)?
                }
                GdpMethod::BigM(_) => {
                    let mut result = Vec::new();
                    for &b in &branches {
                        for row in std::mem::take(&mut blocks[b.index()]) {
                            result.extend(self.big_m(row, b)?);
                        }
                    }
                    result
                }
            };

            self.deliver(result, parent, &mut blocks)?;
            self.scoped_selection(i, parent, pattern_start, &mut blocks)?;
        }

        // Unowned Booleans represent standalone conditional blocks.
        for (i, b) in self.data.booleans.iter().enumerate() {
            if b.owner.is_some() || blocks[i].is_empty() {
                continue;
            }

            let boolean = BooleanId(u32::try_from(i).expect("Boolean ID"));
            let rows = std::mem::take(&mut blocks[i]);
            let result = match self.options.default_method {
                GdpMethod::BigM(_) => {
                    let mut out = Vec::new();
                    for row in rows {
                        out.extend(self.big_m(row, boolean)?);
                    }
                    out
                }
                GdpMethod::Hull(h) => {
                    let guard = Linear::variable(b.binary);
                    self.hull(
                        None,
                        vec![(Some(boolean), guard.clone(), rows), (None, guard.not(), Vec::new())],
                        h,
                        None,
                    )?
                }
            };

            self.deliver(result, None, &mut blocks)?;
        }

        let mut bounder = Bounder::from_boxes(&self.arena, &self.boxes);

        for (root, name, scope) in &self.domain_checks {
            bounder.analyze(*root).map_err(|e| match e {
                BoundError::Domain { operation, arguments } => GdpError::UnsafeHullDomain {
                    constraint: name.clone(),
                    operation,
                    arguments,
                    scope: *scope,
                    scope_name: self.scope_name(*scope),
                    context: GdpHullDomainContext::GeneratedBox,
                },
                BoundError::InvalidNumber => GdpError::InvalidExpression(name.clone()),
            })?;
        }

        Ok(())
    }

    /// An enumerating ancestor copies descendant selectors and pattern weights.
    /// Their selection equations must hold within each ancestor pattern, as well
    /// as on the recombined original variables. In exclusive trees they stay local
    /// and the ordinary global selection equations already provide these links.
    fn scoped_selection(
        &mut self,
        index: usize,
        parent: Option<BooleanId>,
        pattern_start: usize,
        blocks: &mut [Vec<Row>],
    ) -> Result<(), GdpError> {
        let Some(parent) = parent.filter(|p| self.enumeration_above[p.index()]) else {
            return Ok(());
        };
        let d = &self.data.disjunctions[index];
        let sum = d.branches.iter().fold(Linear::constant(-1.0), |sum, b| {
            sum.add(Linear::variable(self.data.booleans[b.index()].binary))
        });
        let mut equations = vec![(sum, d.kind == DisjunctionKind::ExactlyOne)];
        let patterns = &self.plan.report.hull_patterns[pattern_start..];
        if !patterns.is_empty() {
            let sum = patterns.iter().fold(Linear::constant(-1.0), |sum, pattern| {
                sum.add(Linear::variable(pattern.weight.raw_id()))
            });
            equations.push((sum, true));

            for &b in &d.branches {
                let sum = patterns.iter().filter(|pattern| pattern.selected.contains(&b)).fold(
                    Linear::variable(self.data.booleans[b.index()].binary).scaled(-1.0),
                    |sum, pattern| sum.add(Linear::variable(pattern.weight.raw_id())),
                );
                equations.push((sum, true));
            }
        }

        for (body, equality) in equations {
            self.plan.record_row_expansions(1)?;
            blocks[parent.index()].push(Row {
                body: self.arena.affine_body(body)?,
                lower: 0.0,
                upper: if equality { 0.0 } else { f64::INFINITY },
                name: "Hull scoped selection".into(),
                origins: vec![Origin::Disjunction(index - self.disjunction_start)],
                kind: RowKind::Selection,
                enforcement: RowEnforcement::Conditional,
                roundoff: 32.0 * f64::EPSILON,
            });
        }

        Ok(())
    }

    fn source_blocks(&mut self) -> Result<Vec<Vec<Row>>, GdpError> {
        // Check exponential sizes before allocating any pattern data.
        for i in self.disjunction_start..self.data.disjunctions.len() {
            if let GdpMethod::Hull(h) = self.method(i)
                && self.data.disjunctions[i].kind == DisjunctionKind::AtLeastOne
            {
                self.patterns(i, h)?;
            }
        }

        let mut children = vec![Vec::new(); self.data.booleans.len()];

        for (i, b) in self.data.booleans.iter().enumerate() {
            if let Some(p) = b.parent {
                children[p.index()].push(i);
            }
        }

        for (i, children) in children.iter().enumerate() {
            self.has_children[i] = !children.is_empty();
        }

        let mut clock = 0;
        let mut stack: Vec<_> = self
            .data
            .booleans
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, b)| b.parent.is_none())
            .map(|(i, _)| (i, false, false))
            .collect();

        while let Some((i, visited, inherited)) = stack.pop() {
            if visited {
                self.leave[i] = clock;
                clock += 1;
                continue;
            }

            let enumerating = self.data.booleans[i].owner.is_some_and(|d| {
                self.data.disjunctions[d.index()].kind == DisjunctionKind::AtLeastOne
                    && matches!(self.method(d.index()), GdpMethod::Hull(_))
            });
            self.enumeration_above[i] = inherited || enumerating;
            self.enter[i] = clock;
            clock += 1;
            stack.push((i, true, inherited));
            stack.extend(children[i].iter().rev().map(|&c| (c, false, inherited || enumerating)));
        }

        let mut blocks: Vec<Vec<Row>> = vec![Vec::new(); self.data.booleans.len()];
        let mut source_caches: FxHashMap<BooleanId, FxHashMap<ExprId, ExprId>> =
            FxHashMap::default();
        for i in self.row_start..self.data.rows.len() {
            let source = &self.data.rows[i];
            if self.pure_big_m.contains(&source.indicator) {
                continue;
            }

            self.plan.record_row_expansions(1)?;
            let cache = source_caches.entry(source.indicator).or_default();
            let row = self.source_row(i, cache)?;
            blocks[source.indicator.index()].push(row);
        }

        for i in self.soc_start..self.data.soc_constraints.len() {
            let indicator = self.data.soc_constraints[i].indicator;
            if self.pure_big_m.contains(&indicator) {
                continue;
            }

            self.plan.record_row_expansions(1)?;
            let row = self.source_cone(i)?;
            blocks[indicator.index()].push(row);
        }

        Ok(blocks)
    }

    /// Selectors of `branch` and its Big-M ancestors below the first Hull one,
    /// left unsubstituted because an explicit M bounds the source as written.
    /// Empty without an override.
    fn big_m_selectors(&self, branch: BooleanId, overridden: bool) -> FxHashSet<VarId> {
        let mut selectors = FxHashSet::default();
        let mut current = overridden.then_some(branch);
        while let Some(b) = current {
            let record = &self.data.booleans[b.index()];
            let method =
                record.owner.map_or(self.options.default_method, |d| self.method(d.index()));
            if !matches!(method, GdpMethod::BigM(_)) {
                break;
            }
            selectors.insert(record.binary);
            current = record.parent;
        }
        selectors
    }

    /// The affine cone row `||members|| <= head` of disjunct cone `index`, with
    /// active selectors fixed to one except [`Self::big_m_selectors`].
    fn source_cone(&mut self, index: usize) -> Result<Row, GdpError> {
        let source = &self.data.soc_constraints[index];
        let id = DisjunctSocConstraintId(u32::try_from(index).expect("cone ID"));
        let retained =
            self.big_m_selectors(source.indicator, self.overrides.cones.contains_key(&id));
        let affine = |compiler: &mut Self, root: ExprId| {
            let (terms, residual) = compiler.arena.split_source(root)?;
            if !residual.is_empty() {
                return Err(GdpError::InvalidExpression(source.name.clone()));
            }

            let mut linear = Linear::default();
            let mut constant = RecoverySum::default();
            constant.add(terms.constant)?;
            for &(variable, coefficient) in terms.coeffs.iter() {
                if compiler.selector_is_active(variable, source.indicator)
                    && !retained.contains(&variable)
                {
                    constant.add(coefficient)?;
                } else {
                    linear.terms.push((variable, coefficient));
                }
            }
            linear.constant = constant.value()?;
            constant.add(-linear.constant)?;
            let error = constant.value()?.abs();
            let roundoff = coefficient_roundoff(linear.terms.iter().map(|&(_, c)| c));
            let tolerance = recovery_tolerance(linear.constant, roundoff);
            if error > tolerance {
                return Err(GdpError::HullRowPrecisionLoss {
                    constraint: source.name.clone(),
                    side: BoundSide::Upper,
                    error,
                    tolerance,
                });
            }
            linear.normalize(&mut compiler.arena.coefficient_slots)?;
            Ok(linear)
        };

        let members =
            source.terms().iter().map(|&root| affine(self, root)).collect::<Result<Vec<_>, _>>()?;
        let head = source.head().try_map(|root| affine(self, root))?;
        let roundoff = coefficient_roundoff(
            members.iter().chain(head.iter()).flat_map(|l| l.terms.iter().map(|&(_, c)| c)),
        );

        Ok(Row {
            body: RowBody::Cone(Arc::new(ConeBody::new(members, head, None, true))),
            lower: f64::NEG_INFINITY,
            upper: 0.0,
            name: source.name.clone(),
            origins: vec![Origin::Cone(index - self.soc_start)],
            kind: RowKind::SourceCone(id),
            enforcement: RowEnforcement::Conditional,
            roundoff,
        })
    }

    /// With `algebraic`, an explicit cone written as its algebraic form, plus
    /// `head >= 0` rows when the cone itself had to enforce them.
    fn algebraic(&mut self, mut row: Row, algebraic: bool) -> Result<Vec<Row>, GdpError> {
        let RowBody::Cone(cone) = &row.body else {
            return Ok(vec![row]);
        };
        if !algebraic {
            return Ok(vec![row]);
        }

        let cone = Arc::clone(cone);
        let mut output = Vec::with_capacity(1 + cone.head.component_count());
        let mut head = cone.head.clone();
        let copied = cone.relaxed && cone.expression.is_none();
        if copied {
            let bounder = Bounder::from_boxes(&self.arena.inner, &self.boxes);
            let upper = |h: &Linear| {
                bounder.affine_box(h.constant, &h.terms).map_or(f64::INFINITY, |b| b.upper)
            };
            let copies;
            (head, copies) = self.plan.head_copies(self.model, head, upper)?;
            for (copy, definition, upper) in copies {
                self.boxes.push(Bounds { lower: 0.0, upper });
                self.plan.locked_variables.insert(copy);
                for origin in &row.origins {
                    if let Origin::Cone(i) = *origin {
                        self.soc_reports[i].head_copies.push(GeneratedVarId::from_raw(copy));
                    }
                }
                self.plan.record_row_expansions(1)?;
                output.push(Row {
                    body: self.arena.affine_body(definition)?,
                    lower: 0.0,
                    upper: 0.0,
                    name: row.name.clone(),
                    origins: row.origins.clone(),
                    kind: RowKind::Reformulated,
                    enforcement: row.enforcement,
                    roundoff: row.roundoff,
                });
            }
        }
        row.body = match cone.expression {
            Some(expression) => RowBody::Expression(expression),
            None => Products::cone(&cone.members, &head).body(&mut self.arena)?,
        };
        if cone.signed_heads {
            let signed = |h: &&Linear| !h.is_nonnegative_constant() && (!copied || h.is_constant());
            for head in head.iter().filter(signed) {
                self.plan.record_row_expansions(1)?;
                output.push(Row {
                    body: self.arena.affine_body(head.clone())?,
                    lower: 0.0,
                    upper: f64::INFINITY,
                    name: row.name.clone(),
                    origins: row.origins.clone(),
                    kind: RowKind::Reformulated,
                    enforcement: row.enforcement,
                    roundoff: row.roundoff,
                });
            }
        }
        output.insert(0, row);
        Ok(output)
    }

    fn selector_is_active(&self, variable: VarId, branch: BooleanId) -> bool {
        self.binary_booleans.get(&variable).is_some_and(|b| {
            self.enter[b.index()] <= self.enter[branch.index()]
                && self.leave[branch.index()] <= self.leave[b.index()]
        })
    }

    fn source_row(
        &mut self,
        index: usize,
        cache: &mut FxHashMap<ExprId, ExprId>,
    ) -> Result<Row, GdpError> {
        let source = &self.data.rows[index];
        let id = DisjunctConstraintId(u32::try_from(index).expect("row ID"));
        let retained =
            self.big_m_selectors(source.indicator, self.overrides.rows.contains_key(&id));
        let mut private_cache = FxHashMap::default();
        let cache = if retained.is_empty() { cache } else { &mut private_cache };
        let key = (source.indicator, source.lhs);
        if retained.is_empty()
            && let Some(prepared) = self.prepared_sources.get(&key)
        {
            return prepared.row(source, index, self.row_start);
        }

        // Split before selector substitution: rewriting the whole affine body
        // first can round away a small constant next to a large selector term.
        let (terms, residual) = self.arena.split_source(source.lhs)?;
        let nonlinear_source = !residual.is_empty();
        let constant = terms.constant;
        let coefficients = terms.coeffs.into_owned();
        let mut affine = Linear::default();
        let mut offsets = vec![constant];

        for (variable, coefficient) in coefficients {
            if self.selector_is_active(variable, source.indicator) && !retained.contains(&variable)
            {
                offsets.push(coefficient);
            } else {
                affine.terms.push((variable, coefficient));
            }
        }

        let residual = self.source_residuals(
            source.indicator,
            &retained,
            residual,
            &mut affine,
            &mut offsets,
            cache,
        )?;
        affine.normalize(&mut self.arena.coefficient_slots)?;
        let roundoff = coefficient_roundoff(
            affine.terms.iter().map(|&(_, c)| c).chain(residual.iter().map(|_| 1.0)),
        );
        if offsets.len() == 1 {
            affine.constant = constant;
            offsets.clear();
        }

        let body = if residual.is_empty() {
            RowBody::normalized_affine(affine)
        } else {
            RowBody::Expression(residual_body(&mut self.arena, affine, &residual)?)
        };
        let prepared = PreparedSource { body, offsets, roundoff };
        let row = prepared.row(source, index, self.row_start)?;
        if nonlinear_source && retained.is_empty() {
            self.prepared_sources.insert(key, prepared);
        }

        Ok(row)
    }

    fn source_residuals(
        &mut self,
        branch: BooleanId,
        retained: &FxHashSet<VarId>,
        residual: Vec<WeightedExpr>,
        affine: &mut Linear,
        offsets: &mut Vec<f64>,
        cache: &mut FxHashMap<ExprId, ExprId>,
    ) -> Result<Vec<WeightedExpr>, GdpError> {
        let mut map = FxHashMap::default();

        for term in &residual {
            for &v in self.expression_support(term.id()).iter() {
                if self.selector_is_active(v, branch)
                    && !retained.contains(&v)
                    && !map.contains_key(&v)
                {
                    map.insert(v, self.arena.constant(1.0)?);
                }
            }
        }

        let mut nonlinear = Vec::new();
        for mut term in residual {
            term = term.with_id(rewrite(&mut self.arena, term.id(), &map, cache)?);
            if let Some(terms) = extract_linear(&self.arena, term.id()) {
                // Selector substitution can turn a nonlinear term into an
                // affine one.
                let weight = term.weight();

                if terms.constant != 0.0 {
                    offsets.push(weight * terms.constant);
                }

                affine.terms.extend(terms.coeffs.iter().map(|&(v, c)| (v, weight * c)));
            } else {
                nonlinear.push(term);
            }
        }

        Ok(nonlinear)
    }

    fn local_owner(&self, variable: VarId) -> Option<BooleanId> {
        self.local_origins.get(&variable).or_else(|| self.binary_booleans.get(&variable)).copied()
    }

    fn coordinate_scope(
        &self,
        variable: VarId,
        locals: Option<&FxHashSet<VarId>>,
    ) -> CoordinateScope {
        if locals.is_some_and(|locals| locals.contains(&variable)) {
            CoordinateScope::ActivationLocal {
                owner: self.local_owner(variable).expect("local coordinate owner"),
            }
        } else {
            CoordinateScope::Physical
        }
    }

    fn row_is_local_to(&self, row: &Row, branch: Option<BooleanId>) -> bool {
        match row.enforcement.local_activation() {
            Some(GdpHullActivation::Indicator { binary, .. }) => self.is_local(binary, branch),
            Some(GdpHullActivation::Pattern { weight, .. }) => {
                self.is_local(weight.raw_id(), branch)
            }
            // A complementary on/off branch belongs to a standalone block.
            _ => false,
        }
    }

    fn is_local(&self, variable: VarId, branch: Option<BooleanId>) -> bool {
        let Some(branch) = branch else {
            return false;
        };
        self.local_owner(variable).is_some_and(|b| {
            self.enter[branch.index()] <= self.enter[b.index()]
                && self.leave[b.index()] <= self.leave[branch.index()]
        })
    }

    fn deliver(
        &mut self,
        rows: Vec<Row>,
        parent: Option<BooleanId>,
        blocks: &mut [Vec<Row>],
    ) -> Result<(), GdpError> {
        for row in rows {
            match parent {
                Some(parent)
                    if !self.row_is_local_to(&row, Some(parent))
                        || self.enumeration_above[parent.index()] =>
                {
                    blocks[parent.index()].push(row);
                }
                _ => {
                    let algebraic = matches!(row.body, RowBody::Cone(_))
                        && (self.plan.algebraic_cones() || self.algebraic_cones_above(parent));
                    for row in self.algebraic(row, algebraic)? {
                        self.emit(row)?;
                    }
                }
            }
        }

        Ok(())
    }

    /// Whether a Hull disjunction owning `branch` or one of its ancestors
    /// writes cones algebraically.
    fn algebraic_cones_above(&self, mut branch: Option<BooleanId>) -> bool {
        while let Some(b) = branch {
            let Some(owner) = self.data.booleans[b.index()].owner else {
                return matches!(
                    self.options.default_method,
                    GdpMethod::Hull(hull) if hull.cone_form() == Some(HullConeForm::Algebraic)
                );
            };
            if let GdpMethod::Hull(hull) = self.method(owner.index())
                && hull.cone_form() == Some(HullConeForm::Algebraic)
            {
                return true;
            }
            branch = self.data.disjunctions[owner.index()].parent;
        }

        false
    }

    fn expression_support(&mut self, root: ExprId) -> Arc<[VarId]> {
        self.supports.entry(root).or_insert_with(|| variables(&self.arena, root).into()).clone()
    }

    fn row_support(&mut self, row: &Row) -> Arc<[VarId]> {
        match &row.body {
            RowBody::Affine(body) => Arc::clone(&body.support),
            RowBody::Expression(root) => self.expression_support(*root),
            RowBody::Cone(cone) => Arc::clone(&cone.support),
        }
    }

    fn activation_node(
        &mut self,
        kind: GdpHullActivation,
        guard: &Linear,
    ) -> Result<ExprId, GdpError> {
        if let Some(&node) = self.activation_nodes.get(&kind) {
            return Ok(node);
        }

        let node = linear(&mut self.arena, guard.clone())?;

        self.activation_nodes.insert(kind, node);
        Ok(node)
    }

    fn emit(&mut self, row: Row) -> Result<(), GdpError> {
        if let RowBody::Cone(cone) = row.body {
            debug_assert!(row.kind.source_cone().is_none(), "unrelaxed source cone");
            let ConeBody { members, head, .. } = Arc::unwrap_or_clone(cone);
            let generated =
                GeneratedSocConstraintId::from_raw(self.plan.cone(self.model, members, head)?);
            for origin in row.origins {
                match origin {
                    Origin::Numeric(i) => self.row_reports[i].constraints.push(generated.into()),
                    Origin::Cone(i) => self.soc_reports[i].constraints.push(generated.into()),
                    Origin::Epigraph(i) => {
                        self.plan.report.hull_epigraphs[i].cones.push(generated.into());
                    }
                    Origin::Disjunction(_) | Origin::Bounds(_) | Origin::Unshifted(_) => {}
                }
            }
            return Ok(());
        }

        let id = match row.body {
            RowBody::Affine(body) => self.plan.numeric_row(
                self.model,
                None,
                Arc::unwrap_or_clone(body).linear,
                row.lower,
                row.upper,
            )?,
            RowBody::Expression(root) => self.plan.row(
                self.model,
                Some(&[WeightedExpr::once(root)]),
                Linear::default(),
                row.lower,
                row.upper,
            )?,
            RowBody::Cone(_) => unreachable!("cones are emitted above"),
        };

        let generated = GeneratedConstraintId::from_raw(id);
        for origin in row.origins {
            match origin {
                Origin::Numeric(i) => self.row_reports[i].constraints.push(generated.into()),
                Origin::Cone(i) => self.soc_reports[i].constraints.push(generated.into()),
                Origin::Disjunction(i) => self.disjunction_reports[i].constraints.push(generated),
                Origin::Bounds(i) => self.plan.report.hull_variables[i].constraints.push(generated),
                Origin::Unshifted(i) => {
                    self.plan.report.hull_unshifted[i].constraints.push(generated);
                }
                Origin::Epigraph(i) => {
                    self.plan.report.hull_epigraphs[i].cones.push(generated.into());
                }
            }
        }

        Ok(())
    }

    fn auxiliary(
        &mut self,
        lower: f64,
        upper: f64,
        local: Option<BooleanId>,
    ) -> Result<VarId, GdpError> {
        let id = self.plan.variable(self.model, Domain::Real, lower, upper)?;
        debug_assert_eq!(id.index(), self.boxes.len());
        self.boxes.push(Bounds { lower, upper });

        if let Some(b) = local {
            self.local_origins.insert(id, b);
        }
        self.plan.locked_variables.insert(id);

        Ok(id)
    }

    fn copy(
        &mut self,
        source: VarId,
        disjunction: Option<usize>,
        branch: Option<BooleanId>,
        guard: &Linear,
        reference: f64,
        rows: &mut Vec<Row>,
    ) -> Result<VarId, GdpError> {
        self.plan.check_hull_copies(1)?;
        self.plan.record_row_expansions(2)?;

        let interval = self.boxes[source.index()];
        if !interval.lower.is_finite() || !interval.upper.is_finite() {
            return Err(GdpError::MissingHullBounds { variable: self.variable_name(source) });
        }

        let bounds = [interval.lower, interval.upper];
        let lower = bounds[0] - reference;
        let upper = bounds[1] - reference;

        if reference != 0.0 {
            for (bound, shifted) in [(bounds[0], lower), (bounds[1], upper)] {
                if shifted.is_finite() && ((shifted + reference) - bound).abs() > 1e-9 * bound.abs()
                {
                    return Err(GdpError::HullReferencePrecisionLoss {
                        variable: self.variable_name(source),
                        reference,
                    });
                }
            }
        }

        let copy = self.auxiliary(lower.min(0.0), upper.max(0.0), branch)?;

        let activation_kind = self.activation_kind(disjunction, guard);
        let activation = self.activation_node(activation_kind, guard)?;
        let indicator = match activation_kind {
            GdpHullActivation::Indicator { indicator, .. } => Some(indicator),
            _ => None,
        };

        let mapping = self.plan.report.hull_variables.len();
        self.plan.report.hull_variables.push(GdpHullVariableMapping {
            source: self.provenance.variable_origin(source),
            generated: GeneratedVarId::from_raw(copy),
            disjunction: disjunction
                .map(|i| DisjunctionId(u32::try_from(i).expect("disjunction ID"))),
            indicator,
            activation,
            activation_kind,
            reference,
            bounds,
            constraints: Vec::new(),
        });

        let mut origins = vec![Origin::Bounds(mapping)];
        if let Some(i) = disjunction {
            origins.push(Origin::Disjunction(i - self.disjunction_start));
        }

        for (coefficient, lo, hi) in [(lower, 0.0, f64::INFINITY), (upper, f64::NEG_INFINITY, 0.0)]
        {
            let body = self
                .arena
                .affine_body(Linear::variable(copy).add(guard.clone().scaled(-coefficient)))?;
            rows.push(Row {
                body,
                lower: lo,
                upper: hi,
                name: "Hull variable bound".into(),
                origins: origins.clone(),
                kind: RowKind::CopyBound,
                enforcement: RowEnforcement::Homogeneous { activation: activation_kind },
                roundoff: 32.0 * f64::EPSILON,
            });
        }

        Ok(copy)
    }

    fn variable_name(&self, variable: VarId) -> SmolStr {
        self.model
            .variables()
            .get(variable.index())
            .map_or_else(|| format!("Hull copy {}", variable.index()).into(), |v| v.name.clone())
    }

    fn scope_name(&self, scope: GdpHullScope) -> SmolStr {
        match scope {
            GdpHullScope::Disjunction(id) => self.data.disjunctions[id.index()].name.clone(),
            GdpHullScope::Standalone(id) => self.data.booleans[id.index()].name.clone(),
        }
    }

    fn activation_kind(&self, disjunction: Option<usize>, guard: &Linear) -> GdpHullActivation {
        let (variable, coefficient) = guard.terms[0];
        if let Some(&indicator) = self.binary_booleans.get(&variable) {
            if coefficient < 0.0 {
                GdpHullActivation::Complement { indicator, binary: variable }
            } else {
                GdpHullActivation::Indicator { indicator, binary: variable }
            }
        } else if let Some(&disjunction) = self.branch_sum_weights.get(&variable) {
            GdpHullActivation::BranchSum { disjunction, weight: GeneratedVarId::from_raw(variable) }
        } else {
            GdpHullActivation::Pattern {
                disjunction: DisjunctionId(
                    u32::try_from(disjunction.expect("pattern scope")).expect("disjunction ID"),
                ),
                weight: GeneratedVarId::from_raw(variable),
            }
        }
    }

    /// Identical source boxes can be combined only outside nested scopes.
    fn can_combine_unused(&self, disjunction: Option<usize>) -> bool {
        disjunction.is_some_and(|i| {
            let group = &self.data.disjunctions[i];
            group.parent.is_none()
                && group.kind == DisjunctionKind::ExactlyOne
                && group.branches.iter().all(|b| !self.has_children[b.index()])
        })
    }

    fn unused_branch_guards(
        &mut self,
        disjunction: Option<usize>,
        inputs: &[(Option<BooleanId>, Linear, Vec<Row>)],
        support: &HullSupport,
    ) -> Result<FxHashMap<VarId, Linear>, GdpError> {
        let mut unused_guards = FxHashMap::default();
        let mut shared_activations: FxHashMap<Vec<BooleanId>, Linear> = FxHashMap::default();

        if self.can_combine_unused(disjunction) && inputs.len() >= 3 {
            for &variable in &support.coordinates {
                let using = &support.using[&variable];
                if inputs.len() - using.len() < 2 {
                    continue;
                }

                let used: Vec<_> =
                    using.iter().map(|&i| inputs[i].0.expect("flat branch")).collect();
                let guard = if let Some(guard) = shared_activations.get(&used) {
                    guard.clone()
                } else {
                    let guard = if used.len() == 1 {
                        Linear::variable(self.data.booleans[used[0].index()].binary).not()
                    } else {
                        let weight = self.auxiliary(0.0, 1.0, None)?;
                        let source = DisjunctionId(
                            u32::try_from(disjunction.expect("flat group"))
                                .expect("disjunction ID"),
                        );

                        self.branch_sum_weights.insert(weight, source);
                        let equation = used.iter().fold(
                            Linear::variable(weight).add(Linear::constant(-1.0)),
                            |row, b| {
                                row.add(Linear::variable(self.data.booleans[b.index()].binary))
                            },
                        );

                        self.plan.record_row_expansions(1)?;
                        let body = self.arena.affine_body(equation)?;
                        self.emit(Row {
                            body,
                            lower: 0.0,
                            upper: 0.0,
                            name: "Hull unused branch activation".into(),
                            origins: vec![Origin::Disjunction(
                                source.index() - self.disjunction_start,
                            )],
                            kind: RowKind::Selection,
                            enforcement: RowEnforcement::Conditional,
                            roundoff: 32.0 * f64::EPSILON,
                        })?;

                        self.plan.report.hull_branch_sums.push(GdpHullBranchSumMapping {
                            source,
                            excluded: used.clone(),
                            weight: GeneratedVarId::from_raw(weight),
                        });

                        Linear::variable(weight)
                    };

                    shared_activations.insert(used, guard.clone());
                    guard
                };

                unused_guards.insert(variable, guard);
            }
        }

        Ok(unused_guards)
    }

    fn branch_supports(
        &mut self,
        inputs: &[(Option<BooleanId>, Linear, Vec<Row>)],
        disaggregate_local: bool,
    ) -> HullSupport {
        let mut using: FxHashMap<VarId, Vec<usize>> = FxHashMap::default();
        let mut branches = Vec::with_capacity(inputs.len());

        for (index, (branch, _, rows)) in inputs.iter().enumerate() {
            let mut used = FxHashSet::default();

            for row in rows {
                if self.row_is_local_to(row, *branch) && !disaggregate_local {
                    continue;
                }

                used.extend(
                    self.row_support(row)
                        .iter()
                        .copied()
                        .filter(|&v| disaggregate_local || !self.is_local(v, *branch)),
                );
            }

            let mut used: Vec<_> = used.into_iter().collect();
            used.sort_unstable_by_key(|v| v.index());

            for &variable in &used {
                using.entry(variable).or_default().push(index);
            }
            branches.push(used);
        }

        let mut coordinates: Vec<_> = using.keys().copied().collect();
        coordinates.sort_unstable_by_key(|v| v.index());

        HullSupport { coordinates, branches, using }
    }

    /// Copies and bounds first, then perspectives.
    fn hull(
        &mut self,
        disjunction: Option<usize>,
        inputs: Vec<(Option<BooleanId>, Linear, Vec<Row>)>,
        settings: Hull,
        local_coordinates: Option<&FxHashSet<VarId>>,
    ) -> Result<Vec<Row>, GdpError> {
        let disaggregate_local = local_coordinates.is_some();
        let algebraic_cones = settings.cone_form() == Some(HullConeForm::Algebraic);
        let support = self.branch_supports(&inputs, disaggregate_local);
        let unused_guards = if disaggregate_local {
            FxHashMap::default()
        } else {
            self.unused_branch_guards(disjunction, &inputs, &support)?
        };

        // Local selectors and child auxiliaries vanish with the enclosing group.
        // Keep their coordinates unshifted so unconditional recombination also
        // vanishes.
        let references: FxHashMap<_, _> = support
            .coordinates
            .iter()
            .filter(|&&v| {
                matches!(self.coordinate_scope(v, local_coordinates), CoordinateScope::Physical)
            })
            .filter_map(|v| self.references.get(v).map(|&a| (*v, a)))
            .collect();
        let references = Arc::new(references);
        self.plan.check_hull_copies(support.copy_count(&unused_guards)?)?;

        let mut output = Vec::new();
        let mut aggregates: FxHashMap<VarId, Linear> =
            support.coordinates.iter().map(|&v| (v, Linear::default())).collect();
        let full_support: Vec<_> = support
            .coordinates
            .iter()
            .copied()
            .filter(|v| !unused_guards.contains_key(v))
            .collect();

        for ((branch, guard, rows), mut used) in inputs.into_iter().zip(support.branches) {
            used.retain(|v| unused_guards.contains_key(v));
            used.extend_from_slice(&full_support);
            used.sort_unstable_by_key(|v| v.index());

            let mut copies = FxHashMap::default();
            for v in used {
                let reference = references.get(&v).copied().unwrap_or(0.0);
                let copy = self.copy(v, disjunction, branch, &guard, reference, &mut output)?;
                aggregates.get_mut(&v).expect("support").terms.push((copy, 1.0));
                copies.insert(v, copy);
            }

            let scope = disjunction.map_or_else(
                || GdpHullScope::Standalone(self.binary_booleans[&guard.terms[0].0]),
                |i| {
                    GdpHullScope::Disjunction(DisjunctionId(
                        u32::try_from(i).expect("disjunction ID"),
                    ))
                },
            );
            let mut substitution = Substitution {
                activation: self.activation_kind(disjunction, &guard),
                branch,
                scope,
                guard,
                denominator: None,
                copies,
                nonlinear_map: FxHashMap::default(),
                nonlinear_cache: FxHashMap::default(),
                perspectives: FxHashMap::default(),
                references: Arc::clone(&references),
            };

            for row in rows {
                if self.row_is_local_to(&row, branch) && !disaggregate_local {
                    output.extend(self.algebraic(row, algebraic_cones)?);
                    continue;
                }

                output.extend(self.hull_row(row, settings, &mut substitution)?);
            }
        }

        for &v in &support.coordinates {
            let Some(guard) = unused_guards.get(&v) else { continue };

            let reference = references.get(&v).copied().unwrap_or(0.0);
            let copy = self.copy(v, disjunction, None, guard, reference, &mut output)?;
            aggregates.get_mut(&v).expect("support").terms.push((copy, 1.0));
        }

        for v in support.coordinates {
            self.plan.record_row_expansions(1)?;
            let a = references.get(&v).copied().unwrap_or(0.0);
            let body = self.arena.affine_body(
                aggregates
                    .remove(&v)
                    .expect("support")
                    .add(Linear::variable(v).scaled(-1.0))
                    .add(Linear::constant(a)),
            )?;

            output.push(Row {
                body,
                lower: 0.0,
                upper: 0.0,
                name: "Hull aggregation".into(),
                origins: disjunction
                    .map(|i| vec![Origin::Disjunction(i - self.disjunction_start)])
                    .unwrap_or_default(),
                kind: RowKind::Aggregation {
                    source: v,
                    coordinates: self.coordinate_scope(v, local_coordinates),
                },
                enforcement: RowEnforcement::Conditional,
                roundoff: 32.0 * f64::EPSILON,
            });
        }

        Ok(output)
    }

    fn hull_row(
        &mut self,
        row: Row,
        settings: Hull,
        substitution: &mut Substitution,
    ) -> Result<Vec<Row>, GdpError> {
        let (lower, upper) = (row.lower, row.upper);
        if !matches!(row.body, RowBody::Expression(_))
            || sides(lower, upper).len() < 2
            || self.plan.nonlinear(lower, f64::INFINITY)
                == self.plan.nonlinear(f64::NEG_INFINITY, upper)
        {
            return self.uniform_hull_row(row, None, settings, substitution);
        }

        let below = Row { upper: f64::INFINITY, ..row.clone() };
        let above = Row { lower: f64::NEG_INFINITY, ..row };
        let mut output =
            self.uniform_hull_row(below, Some(BoundSide::Lower), settings, substitution)?;
        output.extend(self.uniform_hull_row(
            above,
            Some(BoundSide::Upper),
            settings,
            substitution,
        )?);

        Ok(output)
    }

    /// Hull of a row whose sides all support nonlinear rows, or none does.
    /// `split` is the side of the source row that it holds, if not every side.
    fn uniform_hull_row(
        &mut self,
        row: Row,
        split: Option<BoundSide>,
        settings: Hull,
        substitution: &mut Substitution,
    ) -> Result<Vec<Row>, GdpError> {
        if let RowBody::Cone(cone) = &row.body {
            let cone = Arc::clone(cone);
            let algebraic = settings.cone_form() == Some(HullConeForm::Algebraic);
            let row = self.hull_cone(&row, &cone, substitution)?;
            return self.algebraic(row, algebraic);
        }

        let (terms, residual) = row.body.split(&self.arena);
        let terms = terms.into_owned();

        let requested = settings.quadratic();
        let nonlinear = self.plan.nonlinear(row.lower, row.upper);
        let settings = if nonlinear || requested != HullQuadratic::Perspective {
            settings
        } else if self.plan.algebraic_cones() {
            settings.with_quadratic(HullQuadratic::Conic(HullConeForm::Algebraic))
        } else {
            settings.with_quadratic(HullQuadratic::Conic(HullConeForm::Explicit))
        };

        if settings.quadratic() != HullQuadratic::Perspective && !residual.is_empty() {
            match self.homogeneous_residual(&terms, &residual, substitution, nonlinear)? {
                Ok(quadratic) => {
                    return self.homogeneous_hull_row(
                        row,
                        (&terms, &residual),
                        &quadratic,
                        substitution,
                        settings,
                    );
                }
                Err(reason) if requested != HullQuadratic::Perspective => {
                    self.record_fallback(
                        &row,
                        split,
                        reason,
                        (GdpHullFallbackForm::Perspective, None),
                    );
                }
                Err(_) => {}
            }
        }

        let perspective = self.perspective_row(&row, &terms, &residual, settings, substitution)?;
        let mut output = Vec::new();
        for side in sides(row.lower, row.upper) {
            self.plan.record_row_expansions(1)?;
            output.push(self.perspective_side(&row, &terms, &perspective, substitution, side)?);
        }

        Ok(output)
    }

    /// The affine part in copies and the perspectives of a row.
    fn perspective_row(
        &mut self,
        row: &Row,
        terms: &LinearTerms<'_>,
        residual: &[WeightedExpr],
        settings: Hull,
        substitution: &mut Substitution,
    ) -> Result<PerspectiveRow, GdpError> {
        let mut transformed = lifted(substitution, terms);
        let mut parts = Vec::with_capacity(residual.len());

        for term in residual {
            let part = self.perspective(term.id(), &row.name, settings, substitution)?;
            transformed = transformed.add(part.correction.scaled(term.weight()));
            parts.push(term.with_id(part.body));
        }

        Ok(PerspectiveRow { transformed, parts })
    }

    /// One perspective side of a row whose other sides may use other forms.
    fn lazy_perspective_side(
        &mut self,
        row: &Row,
        (terms, residual): (&LinearTerms<'_>, &[WeightedExpr]),
        perspective: &mut Option<PerspectiveRow>,
        (settings, substitution): (Hull, &mut Substitution),
        side: (f64, f64, f64),
    ) -> Result<Row, GdpError> {
        if perspective.is_none() {
            *perspective =
                Some(self.perspective_row(row, terms, residual, settings, substitution)?);
        }
        let perspective = perspective.as_ref().expect("built above");
        self.perspective_side(row, terms, perspective, substitution, side)
    }

    /// One side `lower <= body - bound*guard <= upper` of a perspective row.
    fn perspective_side(
        &mut self,
        row: &Row,
        terms: &LinearTerms<'_>,
        PerspectiveRow { transformed, parts }: &PerspectiveRow,
        substitution: &Substitution,
        (bound, lower, upper): (f64, f64, f64),
    ) -> Result<Row, GdpError> {
        let affine = transformed.clone().add(substitution.guard.clone().scaled(-bound));
        let side = if lower.is_finite() { BoundSide::Lower } else { BoundSide::Upper };
        let bounded = checked_hull_body(
            &mut self.arena,
            affine,
            parts,
            terms,
            substitution,
            bound,
            (&row.name, side, row.roundoff),
        )?;
        if let RowBody::Expression(root) = bounded {
            self.domain_checks.push((root, row.name.clone(), substitution.scope));
        }

        Ok(Row {
            body: bounded,
            lower,
            upper,
            name: row.name.clone(),
            origins: row.origins.clone(),
            kind: RowKind::Reformulated,
            enforcement: if parts.is_empty() {
                RowEnforcement::Homogeneous { activation: substitution.activation }
            } else {
                RowEnforcement::Perspective { activation: substitution.activation }
            },
            roundoff: row.roundoff,
        })
    }

    /// The residual as one quadratic, or why the row needs the general
    /// perspective. `nonlinear` states whether the row may use it.
    ///
    /// # Errors
    /// Fails when the coefficients overflow and nonlinear rows are unavailable.
    fn homogeneous_residual(
        &self,
        terms: &LinearTerms<'_>,
        residual: &[WeightedExpr],
        substitution: &Substitution,
        nonlinear: bool,
    ) -> Result<Result<QuadraticTerms, GdpHullQuadraticFallbackReason>, GdpError> {
        let mut parts = Vec::with_capacity(residual.len());
        for term in residual {
            let Some(q) = oximo_expr::extract_quadratic(&self.arena, term.id()) else {
                return Ok(Err(GdpHullQuadraticFallbackReason::NotQuadratic));
            };
            parts.push((q, term.weight()));
        }

        let copied = |v: VarId| substitution.copies.contains_key(&v);
        if nonlinear
            && (!terms.coeffs.iter().all(|&(v, _)| copied(v))
                || !parts.iter().all(|(q, _)| q.variables().all(copied)))
        {
            return Ok(Err(GdpHullQuadraticFallbackReason::UncopiedCoordinate));
        }

        let mut quadratic = Vec::new();
        let mut linear = Vec::new();
        let mut constant = 0.0;
        for (q, weight) in &parts {
            quadratic.extend(q.quadratic().iter().map(|&(a, b, c)| (a, b, weight * c)));
            linear.extend(q.linear().iter().map(|&(v, c)| (v, weight * c)));
            constant += weight * q.constant();
        }

        match QuadraticTerms::from_coefficients(quadratic, linear, constant) {
            Ok(terms) => Ok(Ok(terms)),
            Err(_) if nonlinear => Ok(Err(GdpHullQuadraticFallbackReason::NotQuadratic)),
            Err(_) => Err(GdpError::NumericOverflow),
        }
    }

    /// The source row that a row is reported under and may build cones for.
    fn quadratic_source(&self, row: &Row) -> Option<DisjunctConstraintId> {
        row.kind.source_constraint().or_else(|| {
            if self.plan.nonlinear(row.lower, row.upper) {
                return None;
            }
            row.origins.iter().find_map(|origin| match *origin {
                Origin::Numeric(i) => {
                    let index = u32::try_from(self.row_start + i).expect("row ID");
                    Some(DisjunctConstraintId(index))
                }
                _ => None,
            })
        })
    }

    /// Record a source row that did not use the requested form.
    fn record_fallback(
        &mut self,
        row: &Row,
        side: Option<BoundSide>,
        reason: GdpHullQuadraticFallbackReason,
        (used, convex): (GdpHullFallbackForm, Option<bool>),
    ) {
        if let Some(source) = self.quadratic_source(row) {
            self.plan
                .report
                .hull_quadratic_fallbacks
                .push(GdpHullQuadraticFallback::new(source, side, reason, used, convex));
        }
    }

    /// Exact quadratic Hull: `y^2 * h(x)` with `x = z/y + r`, written as a
    /// polynomial in the copies `z` and the activation `y`.
    ///
    /// Each coordinate `z` becomes `u = z + r*y`.
    /// Conic and Auto settings choose each side's form with [`Self::side_form`].
    fn homogeneous_hull_row(
        &mut self,
        row: Row,
        (source_terms, source_parts): (&LinearTerms<'_>, &[WeightedExpr]),
        residual: &QuadraticTerms,
        substitution: &mut Substitution,
        settings: Hull,
    ) -> Result<Vec<Row>, GdpError> {
        let mut perspective = None;
        let cone_form = settings.cone_form();
        let (merged, exact_merge) = merged_linear(source_terms, residual);
        let constant = source_terms.constant + residual.constant();
        let exact_merge =
            exact_merge && exact_sum(source_terms.constant, residual.constant()).is_some();
        if !constant.is_finite() || merged.iter().any(|(_, c)| !c.is_finite()) {
            return Err(GdpError::NumericOverflow);
        }
        let terms = &LinearTerms::owned(merged, constant);

        // The affine part in unshifted copies, built only for the sides that use it.
        let mut transformed = None;

        // Cancelled or hidden affine terms where the exact affine Hull applies.
        let affine_only = residual.quadratic().is_empty();

        // The quadratic part in copies, `z'Qz`.
        // References enter only the compensated expansion below.
        let mut quadratic = Products::default();
        for &(a, b, c) in residual.quadratic() {
            quadratic.quadratic.push((substitution.copy(a), substitution.copy(b), c));
        }

        let factor =
            cone_form == Some(HullConeForm::Explicit) && self.quadratic_source(&row).is_some();
        let mut curvature = Curvature::new(residual, factor);

        let mut output = Vec::new();
        for (bound, lower, upper) in sides(row.lower, row.upper) {
            self.plan.record_row_expansions(1)?;
            let side = if lower.is_finite() { BoundSide::Lower } else { BoundSide::Upper };
            let diagnostic = (&row.name, side, row.roundoff);

            let body = if affine_only {
                let affine =
                    self.side_affine(&mut transformed, terms, substitution, bound, diagnostic)?;
                self.arena.affine_body(affine)?
            } else {
                let sign = match (lower.is_finite(), upper.is_finite()) {
                    (true, false) => Some(-1.0),
                    (false, true) => Some(1.0),
                    _ => None,
                };
                let conic = sign.map(|sign| ConicSide { sign, bound, exact_merge });
                match self.side_form(
                    &row,
                    (side, conic),
                    (terms, residual),
                    (&mut curvature, &mut transformed),
                    (settings, substitution),
                )? {
                    SideForm::Cone(rows) => {
                        output.extend(rows);
                        continue;
                    }
                    SideForm::Fallback(GdpHullFallbackForm::Perspective) => {
                        output.push(self.lazy_perspective_side(
                            &row,
                            (source_terms, source_parts),
                            &mut perspective,
                            (settings, substitution),
                            (bound, lower, upper),
                        )?);
                        continue;
                    }
                    SideForm::Fallback(_) => {}
                }

                self.side_affine(&mut transformed, terms, substitution, bound, diagnostic)?;
                let expansion = reference_expansion(terms, residual, substitution, bound)?;
                let mut products = quadratic.clone();
                products.multiply(&substitution.guard, &expansion, 1.0);
                products.body(&mut self.arena)?
            };

            output.push(Row {
                body,
                lower,
                upper,
                name: row.name.clone(),
                origins: row.origins.clone(),
                kind: RowKind::Reformulated,
                enforcement: RowEnforcement::Homogeneous { activation: substitution.activation },
                roundoff: row.roundoff,
            });
        }

        Ok(output)
    }

    /// The form of one side of a row with a quadratic part, with `conic`
    /// absent for an equality. Records fallbacks of source rows.
    fn side_form(
        &mut self,
        row: &Row,
        (side, conic): (BoundSide, Option<ConicSide>),
        (terms, residual): (&LinearTerms<'_>, &QuadraticTerms),
        (curvature, transformed): (&mut Curvature<'_>, &mut Option<Linear>),
        (settings, substitution): (Hull, &Substitution),
    ) -> Result<SideForm, GdpError> {
        use GdpHullFallbackForm::{Homogeneous, Perspective};
        use GdpHullQuadraticFallbackReason::{CurvatureDimension, Equality, UnsupportedCone};
        let homogeneous = SideForm::Fallback(Homogeneous);
        let Some(cone_form) = settings.cone_form() else { return Ok(homogeneous) };
        let auto = matches!(settings.quadratic(), HullQuadratic::Auto(_));
        let source = self.quadratic_source(row);

        // An equality keeps the exact homogeneous form.
        let Some(conic) = conic else {
            self.record_fallback(row, None, Equality, (Homogeneous, Some(false)));
            return Ok(homogeneous);
        };
        if source.is_none() && !auto {
            return Ok(homogeneous);
        }

        let ConicSide { sign, bound, .. } = conic;
        let (lower, upper) = match side {
            BoundSide::Lower => (0.0, f64::INFINITY),
            BoundSide::Upper => (f64::NEG_INFINITY, 0.0),
        };
        let shape = curvature.shape(sign);

        // A rotated shape `||Fx||^2 - c y z` is indefinite.
        let convex = match shape {
            Ok(Shape::Convex(_)) => Some(true),
            Err(CurvatureDimension) => None,
            Ok(Shape::Rotated(_)) | Err(_) => Some(false),
        };
        let used = if auto && convex != Some(false) && self.plan.nonlinear(lower, upper) {
            Perspective
        } else {
            Homogeneous
        };
        let Some(source) = source else { return Ok(SideForm::Fallback(used)) };

        let rows = match shape {
            Ok(_) if !self.plan.writes_cone(lower, upper) => Err(UnsupportedCone),
            Ok(Shape::Convex(factor)) => {
                let diagnostic = (&row.name, side, row.roundoff);
                let affine =
                    self.side_affine(transformed, terms, substitution, bound, diagnostic)?;
                self.conic_side(
                    row,
                    (source, sign, side, bound),
                    terms,
                    (residual, factor.as_deref()),
                    &affine,
                    substitution,
                )?
            }
            Ok(Shape::Rotated(rotated)) => self.rotated_side(
                row,
                conic,
                terms,
                (residual, &rotated),
                substitution,
                cone_form == HullConeForm::Algebraic,
            )?,
            Err(reason) => Err(reason),
        };

        Ok(match rows {
            Ok(rows) => SideForm::Cone(rows),
            Err(reason) => {
                self.record_fallback(row, Some(side), reason, (used, convex));
                SideForm::Fallback(used)
            }
        })
    }

    /// The checked affine row `transformed - bound*guard` of one side, with
    /// `transformed` the affine part in unshifted copies.
    fn side_affine(
        &mut self,
        transformed: &mut Option<Linear>,
        terms: &LinearTerms<'_>,
        substitution: &Substitution,
        bound: f64,
        diagnostic: (&SmolStr, BoundSide, f64),
    ) -> Result<Linear, GdpError> {
        let guard = &substitution.guard;
        let transformed = transformed.get_or_insert_with(|| lifted(substitution, terms));
        checked_affine(
            &mut self.arena,
            transformed.clone().add(guard.clone().scaled(-bound)),
            terms,
            substitution,
            bound,
            diagnostic,
        )
    }

    /// Conic exact Hull of one convex side `sign * h(x) <= 0`.
    /// With a nonempty `factor` of `sign*Q`, the cone is explicit.
    fn conic_side(
        &mut self,
        row: &Row,
        (source, sign, side, bound): (DisjunctConstraintId, f64, BoundSide, f64),
        terms: &LinearTerms<'_>,
        (residual, factor): (&QuadraticTerms, Option<&QuadraticFactor>),
        affine: &Linear,
        substitution: &Substitution,
    ) -> Result<Result<Vec<Row>, GdpHullQuadraticFallbackReason>, GdpError> {
        // At an integer point `t <= -sign*(c'x + d)`, bounded over the box.
        // And here `terms` already holds the residual's affine part.
        let mut upper = -sign * (terms.constant - bound);
        let mut magnitude = terms.constant.abs() + bound.abs();
        for &(v, c) in terms.coeffs.iter() {
            let interval = self.boxes[v.index()];
            let term = (-sign * c * interval.lower).max(-sign * c * interval.upper);
            upper += term;
            magnitude += term.abs();
        }

        // Round outward since each product and sum has relative error at most
        // `EPSILON / 2`, so `(2n + 2)*EPSILON*magnitude` covers the accumulated
        // error of the `2n + 1` operations above.
        #[expect(clippy::cast_precision_loss, reason = "row length is far below 2^52")]
        let operations = 2.0 * terms.coeffs.len() as f64 + 2.0;
        let upper = (upper + operations * f64::EPSILON * magnitude).next_up();

        // Generated variables need finite bounds.
        if !upper.is_finite() {
            return Ok(Err(GdpHullQuadraticFallbackReason::UnboundedEpigraph));
        }
        let upper = upper.max(0.0);

        self.plan.record_row_expansions(2)?;
        let guard = &substitution.guard;
        let epigraph = self.auxiliary(0.0, upper, substitution.branch)?;
        let activation = self.activation_node(substitution.activation, guard)?;
        let epigraph_index = self.plan.report.hull_epigraphs.len();
        self.plan.report.hull_epigraphs.push(GdpHullEpigraphMapping {
            source,
            side,
            generated: GeneratedVarId::from_raw(epigraph),
            disjunction: match substitution.scope {
                GdpHullScope::Disjunction(id) => Some(id),
                GdpHullScope::Standalone(_) => None,
            },
            indicator: match substitution.activation {
                GdpHullActivation::Indicator { indicator, .. } => Some(indicator),
                _ => None,
            },
            activation,
            activation_kind: substitution.activation,
            upper,
            cones: Vec::new(),
        });

        // Solvers usually recognize `s'Qs <= t * y` as a rotated cone only when `y`
        // appears in the bilinear term alone.
        // Shifted copies get an unshifted variable `s = z + r*y` defined by a homogeneous row.
        let mut output = Vec::new();
        let mut coordinates = FxHashMap::default();
        for &(a, b, _) in residual.quadratic() {
            for v in [a, b] {
                if coordinates.contains_key(&v) {
                    continue;
                }
                let coordinate = self.unshifted_coordinate(v, substitution, &mut output)?;
                coordinates.insert(v, coordinate);
            }
        }

        let mut cone = Products::default();
        for &(a, b, c) in residual.quadratic() {
            cone.multiply(
                &Linear::variable(coordinates[&a]),
                &Linear::variable(coordinates[&b]),
                sign * c,
            );
        }
        cone.multiply(&Linear::variable(epigraph), guard, -1.0);
        let mut cone_body = cone.body(&mut self.arena)?;
        if let (Some(factor), RowBody::Expression(expression)) = (factor, &cone_body)
            && !factor.is_empty()
        {
            let cone = ConeBody::epigraph(factor, &coordinates, epigraph, guard, *expression);
            cone_body = RowBody::Cone(Arc::new(cone));
        }

        let mut origins = row.origins.clone();
        origins.push(Origin::Epigraph(epigraph_index));
        let rows = [
            (cone_body, row.roundoff),
            (
                self.arena
                    .affine_body(Linear::variable(epigraph).add(affine.clone().scaled(sign)))?,
                row.roundoff,
            ),
            (
                self.arena
                    .affine_body(Linear::variable(epigraph).add(guard.clone().scaled(-upper)))?,
                32.0 * f64::EPSILON,
            ),
        ];

        output.extend(rows.into_iter().enumerate().map(|(i, (body, roundoff))| Row {
            body,
            lower: f64::NEG_INFINITY,
            upper: 0.0,
            name: row.name.clone(),
            origins: if i == 0 { origins.clone() } else { row.origins.clone() },
            kind: RowKind::Reformulated,
            enforcement: RowEnforcement::Homogeneous { activation: substitution.activation },
            roundoff,
        }));

        Ok(Ok(output))
    }

    /// Conic exact Hull of one rotated-cone side `sign * h(x) <= 0`.
    ///
    /// The side reads `||Fx||^2 - 2 u v + k <= 0` with `2 u v` the head product
    /// plus its affine terms (see [`HeadSplit`]). Where `u` and `v` keep one sign over
    /// the box and `k >= 0`, this is the rotated cone `||(Fx, sqrt(k))||^2 <= 2 u v`.
    /// A shape with `k < 0` is not convex and falls back.
    /// `F` factors the remainder as in [`QuadraticTerms::rotated_convex_factor`] or
    /// [`QuadraticTerms::rotated_concave_factor`].
    fn rotated_side(
        &mut self,
        row: &Row,
        ConicSide { sign, bound, exact_merge }: ConicSide,
        terms: &LinearTerms<'_>,
        (residual, rotated): (&QuadraticTerms, &RotatedQuadratic),
        substitution: &Substitution,
        algebraic: bool,
    ) -> Result<Result<Vec<Row>, GdpHullQuadraticFallbackReason>, GdpError> {
        use GdpHullQuadraticFallbackReason::{ConeMemberLinearTerm, NegativeConeHead, Nonconvex};
        let (factor, heads, scale) = (rotated.factor(), rotated.heads(), rotated.scale());
        let (head_y, head_z) = heads.pair();
        let mut member_variables = None;

        // Affine terms only on the heads, `a_y y + a_z z`.
        // A square head splits its term `a t` as `(a/2) t + (a/2) t`.
        let (mut linear_y, mut linear_z) = (0.0, 0.0);
        for &(v, c) in terms.coeffs.iter() {
            let c = sign * c;
            match heads {
                RotatedHeads::Square(t) if v == t => {
                    let Some(half) = exact_half(c) else {
                        return Ok(Err(GdpHullQuadraticFallbackReason::InexactConeShape));
                    };
                    (linear_y, linear_z) = (half, half);
                }
                RotatedHeads::Product(y, _) if v == y => linear_y = c,
                RotatedHeads::Product(_, z) if v == z => linear_z = c,

                // TODO: complete the square, `||F(x + d)||^2` with `2Qd = b`,
                // once the shift `d` can be certified.
                _ if member_variables
                    .get_or_insert_with(|| {
                        factor.rows().flatten().map(|&(w, _)| w).collect::<FxHashSet<_>>()
                    })
                    .contains(&v) =>
                {
                    return Ok(Err(ConeMemberLinearTerm));
                }

                // `x'Qx - w` with an indefinite `Q` and a free `w` is never convex.
                _ => return Ok(Err(Nonconvex)),
            }
        }

        // `k = sign*(d - bound) + beta*delta`, see [`HeadSplit`].
        // The merged row and every step here must be exact, or the cone would not be
        // the source row.
        let offset = exact_merge
            .then(|| exact_sum(terms.constant, -bound))
            .flatten()
            .map(|offset| sign * offset);
        let split = match HeadSplit::new(scale, (linear_y, linear_z), offset) {
            Ok(split) => split,
            Err(reason) => return Ok(Err(reason)),
        };
        let constant = split.constant;

        let (box_y, box_z) = (self.boxes[head_y.index()], self.boxes[head_z.index()]);
        let bounds = |(p, q): (f64, f64), b: Bounds, orientation: f64| {
            [b.lower, b.upper].into_iter().all(|x| nonnegative(orientation * p, x, orientation * q))
        };
        let orientation = if bounds(split.u, box_y, 1.0) && bounds(split.v, box_z, 1.0) {
            1.0
        } else if bounds(split.u, box_y, -1.0) && bounds(split.v, box_z, -1.0) {
            -1.0
        } else {
            return Ok(Err(NegativeConeHead));
        };

        let root = sqrt_down(constant);

        if factor.is_empty() && root <= 0.0 {
            return Ok(Ok(Vec::new()));
        }

        let is_head = |v: VarId| v == head_y || v == head_z;
        let remainder =
            residual.quadratic().iter().filter(|&&(a, b, _)| !is_head(a) && !is_head(b));

        let mut output = Vec::new();
        let mut coordinates = FxHashMap::default();
        let remainder_variables = remainder.clone().flat_map(|&(a, b, _)| [a, b]);
        let factor_variables = factor.rows().flatten().map(|&(v, _)| v);
        for v in factor_variables.chain(remainder_variables).chain([head_y, head_z]) {
            if let Entry::Vacant(entry) = coordinates.entry(v) {
                entry.insert(self.unshifted_coordinate(v, substitution, &mut output)?);
            }
        }

        let guard = &substitution.guard;
        let coordinate = |out: &mut Linear, v: VarId, c: f64| out.terms.push((coordinates[&v], c));
        let members: Vec<_> = factor
            .rows()
            .map(|row| Linear { constant: 0.0, terms: row.to_vec() })
            .chain((root > 0.0).then(|| Linear::constant(root)))
            .map(|member| homogenized(&member, guard, coordinate))
            .collect();
        let head = |variable: VarId, (p, q): (f64, f64)| {
            let head = Linear { constant: q, terms: vec![(variable, p)] };
            homogenized(&head, guard, coordinate).scaled(orientation)
        };
        let (u, v) = (head(head_y, split.u), head(head_z, split.v));

        let mut products = Products::default();
        for &(a, b, c) in remainder {
            products.quadratic.push((coordinates[&a], coordinates[&b], sign * c));
        }
        products.multiply(guard, guard, constant);
        products.multiply(&u, &v, -2.0);
        let RowBody::Expression(expression) = products.body(&mut self.arena)? else {
            unreachable!("products build expression bodies")
        };

        // The fallback check above certified both heads' signs.
        let cone = ConeBody::new(members, SocHead::Rotated(u, v), Some(expression), false);
        let cone = Row {
            body: RowBody::Cone(Arc::new(cone)),
            lower: f64::NEG_INFINITY,
            upper: 0.0,
            name: row.name.clone(),
            origins: row.origins.clone(),
            kind: RowKind::Reformulated,
            enforcement: RowEnforcement::Homogeneous { activation: substitution.activation },
            roundoff: row.roundoff,
        };
        output.extend(self.algebraic(cone, algebraic)?);

        Ok(Ok(output))
    }

    /// The copy itself without a reference, otherwise a local variable
    /// `s = z + r*y`, so `s = y*x` at integer points.
    ///
    /// Coordinates are shared by all conic rows of a copy within one
    /// transformation call.
    fn unshifted_coordinate(
        &mut self,
        v: VarId,
        substitution: &Substitution,
        output: &mut Vec<Row>,
    ) -> Result<VarId, GdpError> {
        let copy = substitution.copy(v);
        let reference = substitution.references.get(&v).copied().unwrap_or(0.0);
        if reference == 0.0 {
            return Ok(copy);
        }
        if let Some(&coordinate) = self.unshifted.get(&copy) {
            return Ok(coordinate);
        }

        self.plan.record_row_expansions(1)?;
        let interval = self.boxes[v.index()];
        let coordinate =
            self.auxiliary(interval.lower.min(0.0), interval.upper.max(0.0), substitution.branch)?;
        self.unshifted.insert(copy, coordinate);

        let mapping = self.plan.report.hull_unshifted.len();
        self.plan.report.hull_unshifted.push(GdpHullUnshiftedMapping {
            copy: GeneratedVarId::from_raw(copy),
            generated: GeneratedVarId::from_raw(coordinate),
            constraints: Vec::new(),
        });

        let body = self.arena.affine_body(
            Linear::variable(coordinate)
                .add(Linear::variable(copy).scaled(-1.0))
                .add(substitution.guard.clone().scaled(-reference)),
        )?;

        output.push(Row {
            body,
            lower: 0.0,
            upper: 0.0,
            name: "Hull unshifted copy".into(),
            origins: vec![Origin::Unshifted(mapping)],
            kind: RowKind::CopyBound,
            enforcement: RowEnforcement::Homogeneous { activation: substitution.activation },
            roundoff: 32.0 * f64::EPSILON,
        });

        Ok(coordinate)
    }

    /// Exact Hull of a cone.
    fn hull_cone(
        &mut self,
        row: &Row,
        cone: &ConeBody,
        substitution: &Substitution,
    ) -> Result<Row, GdpError> {
        self.plan.record_row_expansions(1)?;
        let homogenized = |linear: &Linear| {
            let mut coefficient = RecoverySum::default();
            coefficient.add(linear.constant)?;
            let mut terms = Vec::with_capacity(linear.terms.len());
            for &(v, c) in &linear.terms {
                if let Some(&copy) = substitution.copies.get(&v) {
                    let reference = substitution.references.get(&v).copied().unwrap_or(0.0);
                    coefficient.add_product(c, reference)?;
                    terms.push((copy, c));
                } else {
                    terms.push((v, c));
                }
            }

            let value = coefficient.value()?;
            coefficient.add(-value)?;
            let error = coefficient.value()?.abs();
            let roundoff = coefficient_roundoff(terms.iter().map(|&(_, c)| c));
            let tolerance = recovery_tolerance(value, roundoff);
            if error > tolerance {
                return Err(GdpError::HullRowPrecisionLoss {
                    constraint: row.name.clone(),
                    side: BoundSide::Upper,
                    error,
                    tolerance,
                });
            }

            let guard = if value == 0.0 {
                Linear::default()
            } else {
                substitution.guard.clone().scaled(value)
            };
            Ok(guard.add(Linear { constant: 0.0, terms }))
        };

        let members = cone.members.iter().map(homogenized).collect::<Result<Vec<_>, _>>()?;
        let head = cone.head.as_ref().try_map(homogenized)?;

        Ok(Row {
            body: RowBody::Cone(Arc::new(
                ConeBody::new(members, head, None, cone.signed_heads).relaxed(cone.relaxed),
            )),
            lower: f64::NEG_INFINITY,
            upper: 0.0,
            name: row.name.clone(),
            origins: row.origins.clone(),
            kind: RowKind::Reformulated,
            enforcement: RowEnforcement::Homogeneous { activation: substitution.activation },
            roundoff: row.roundoff,
        })
    }

    fn perspective(
        &mut self,
        root: ExprId,
        name: &SmolStr,
        settings: Hull,
        substitution: &mut Substitution,
    ) -> Result<Perspective, GdpError> {
        if let Some(part) = substitution.perspectives.get(&root) {
            return Ok(part.clone());
        }

        let denominator = if let Some(node) = substitution.denominator {
            node
        } else {
            let node = linear(
                &mut self.arena,
                Linear::constant(settings.epsilon)
                    .add(substitution.guard.clone().scaled(1.0 - settings.epsilon)),
            )?;
            substitution.denominator = Some(node);
            node
        };

        for &v in self.expression_support(root).iter() {
            if let Entry::Vacant(entry) = substitution.nonlinear_map.entry(v) {
                let copy = substitution.copies.get(&v).copied().unwrap_or(v);
                let a = if substitution.copies.contains_key(&v) {
                    substitution.references.get(&v).copied().unwrap_or(0.0)
                } else {
                    0.0
                };

                let numerator = self.arena.var(copy)?;
                let quotient = self.arena.push(ExprNode::Div(numerator, denominator))?;
                entry.insert(add_constant(&mut self.arena, quotient, a)?);
            }
        }

        let value = evaluate(&self.arena, root, &ReferenceContext(&substitution.references))
            .map_err(|_| GdpError::InvalidExpression(name.clone()))?;

        if !value.is_finite() {
            let reference_boxes: Vec<_> = self
                .boxes
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    let variable = VarId(u32::try_from(i).expect("variable ID"));
                    Bounds::point(substitution.references.get(&variable).copied().unwrap_or(0.0))
                })
                .collect();
            let error = Bounder::from_boxes(&self.arena, &reference_boxes).analyze(root).err();
            return Err(match error {
                Some(BoundError::Domain { operation, arguments }) => GdpError::UnsafeHullDomain {
                    constraint: name.clone(),
                    operation,
                    arguments,
                    scope: substitution.scope,
                    scope_name: self.scope_name(substitution.scope),
                    context: GdpHullDomainContext::Reference,
                },
                _ => GdpError::InvalidExpression(name.clone()),
            });
        }

        let rewritten = rewrite(
            &mut self.arena,
            root,
            &substitution.nonlinear_map,
            &mut substitution.nonlinear_cache,
        )?;
        let product =
            self.arena.push(ExprNode::Mul([denominator, rewritten].into_iter().collect()))?;
        let correction = substitution.guard.clone().not().scaled(-settings.epsilon * value);
        let part = Perspective { body: product, correction };
        substitution.perspectives.insert(root, part.clone());

        Ok(part)
    }

    fn big_m(&mut self, row: Row, branch: BooleanId) -> Result<Vec<Row>, GdpError> {
        if self.row_is_local_to(&row, Some(branch)) {
            return Ok(vec![row]);
        }

        if let RowBody::Cone(cone) = &row.body {
            let cone = Arc::clone(cone);
            return self.conic_big_m(&row, &cone, branch);
        }

        let BigMRowAnalysis { bounds, mut affine, residual } = match &row.body {
            RowBody::Affine(body) => super::big_m::analyze_big_m_affine(
                &Bounder::from_boxes(&self.arena, &self.boxes),
                &body.linear,
                &row.name,
            )?,
            RowBody::Expression(root) => analyze_big_m_row(
                &mut Bounder::from_boxes(&self.arena.inner, &self.boxes),
                *root,
                &row.name,
                &mut self.arena.coefficient_slots,
            )?,
            RowBody::Cone(_) => unreachable!("cones are relaxed above"),
        };

        let explicit = row
            .kind
            .source_constraint()
            .and_then(|id| self.overrides.rows.get(&id).copied())
            .unwrap_or_default();
        let amounts = row_m(
            Bounds { lower: row.lower, upper: row.upper },
            bounds,
            &row.name,
            &self.data.booleans[branch.index()],
            self.options,
            self.methods,
            explicit,
        )?;

        if let Some(id) = row.kind.source_constraint() {
            let report = &mut self.row_reports[id.index() - self.row_start];
            report.lower_m = amounts[0];
            report.upper_m = amounts[1];
        }

        let constant = std::mem::take(&mut affine.constant);
        let mut output = Vec::new();
        for (amount, bound, side) in
            [(amounts[0], row.lower, BoundSide::Lower), (amounts[1], row.upper, BoundSide::Upper)]
        {
            let Some(amount) = amount else {
                continue;
            };

            self.plan.record_row_expansions(1)?;
            let shift = if side == BoundSide::Lower { -amount.value } else { amount.value };
            let (body, shifted) = checked_big_m_row(
                affine.clone(),
                self.data.booleans[branch.index()].binary,
                bound - constant,
                shift,
                &row.name,
                side,
            )?;

            let affine = body.add(Linear::constant(-shifted));
            let body = if residual.is_empty() {
                self.arena.affine_body(affine)?
            } else {
                let affine_node = linear(&mut self.arena, affine)?;
                let mut parts = vec![affine_node];
                for &term in &residual {
                    parts.push(self.arena.weighted(term)?);
                }
                RowBody::Expression(self.arena.push(ExprNode::Add(parts.into_iter().collect()))?)
            };

            output.push(Row {
                body,
                lower: if side == BoundSide::Lower { 0.0 } else { f64::NEG_INFINITY },
                upper: if side == BoundSide::Upper { 0.0 } else { f64::INFINITY },
                name: row.name.clone(),
                origins: row.origins.clone(),
                kind: RowKind::Reformulated,
                enforcement: RowEnforcement::Conditional,
                roundoff: row.roundoff,
            });
        }

        Ok(output)
    }

    /// Conic Big-M `||w|| <= t + M (1 - y)` of a cone row.
    fn conic_big_m(
        &mut self,
        row: &Row,
        cone: &ConeBody,
        branch: BooleanId,
    ) -> Result<Vec<Row>, GdpError> {
        let source = row.kind.source_cone();
        let bounder = Bounder::from_boxes(&self.arena.inner, &self.boxes);
        let ConicBigM { members, head, m } = conic_big_m(
            &bounder,
            &cone.members,
            &cone.head,
            &row.name,
            &self.data.booleans[branch.index()],
            self.options,
            self.methods,
            source.and_then(|id| self.overrides.cones.get(&id).copied()),
            &mut self.arena.coefficient_slots,
        )?;

        if let Some(id) = source {
            self.soc_reports[id.index() - self.soc_start].upper_m = Some(m);
        }

        self.plan.record_row_expansions(1)?;
        let head = SocHead::Standard(head);

        Ok(vec![Row {
            body: RowBody::Cone(Arc::new(ConeBody::new(members, head, None, true).relaxed(true))),
            lower: f64::NEG_INFINITY,
            upper: 0.0,
            name: row.name.clone(),
            origins: row.origins.clone(),
            kind: RowKind::Reformulated,
            enforcement: RowEnforcement::Conditional,
            roundoff: row.roundoff,
        }])
    }

    fn enumerate(
        &mut self,
        index: usize,
        branches: &[BooleanId],
        blocks: &mut [Vec<Row>],
        settings: Hull,
    ) -> Result<Vec<Row>, GdpError> {
        let count = self.patterns(index, settings)?;
        self.plan.check_size(count, branches.len() + 1, 0)?;

        let mut inputs = Vec::with_capacity(count);
        let mut sum = Linear::default();
        let mut selected_sums = vec![Linear::default(); branches.len()];
        let mut locals = FxHashSet::default();
        let check_expansion = self.options.size_limits != GdpSizeLimits::default();
        let mut group_support = FxHashSet::default();
        let mut absent_locals = Vec::with_capacity(branches.len());

        for &branch in branches {
            let mut local = FxHashSet::default();

            for row in &blocks[branch.index()] {
                let support = self.row_support(row);

                if check_expansion {
                    group_support.extend(support.iter().copied());
                }

                local.extend(support.iter().copied().filter(|&v| self.is_local(v, Some(branch))));
            }

            locals.extend(local.iter().copied());
            let mut local: Vec<_> = local.into_iter().collect();
            local.sort_unstable_by_key(|v| v.index());
            absent_locals.push(local);
        }
        if check_expansion {
            // Every pattern copies the union support, including absent locals.
            let copies = count.checked_mul(group_support.len()).ok_or(GdpError::Capacity)?;
            self.plan.check_hull_copies(copies)?;
        }

        for mask in 1..=count {
            let selected: Vec<_> = branches
                .iter()
                .enumerate()
                .filter(|(j, _)| mask & (1 << j) != 0)
                .map(|(_, &b)| b)
                .collect();
            let weight = self.auxiliary(0.0, 1.0, selected.first().copied())?;
            let guard = Linear::variable(weight);
            sum = sum.add(guard.clone());

            let mut rows = Vec::new();
            for (j, &b) in branches.iter().enumerate() {
                if mask & (1 << j) != 0 {
                    selected_sums[j].terms.push((weight, 1.0));
                    self.plan.record_row_expansions(blocks[b.index()].len())?;
                    rows.extend(blocks[b.index()].iter().cloned());
                } else {
                    // Descendant selectors and child copies must be zero in a
                    // pattern where their branch is not selected.
                    self.plan.record_row_expansions(absent_locals[j].len())?;
                    for &v in &absent_locals[j] {
                        rows.push(Row {
                            body: self.arena.affine_body(Linear::variable(v))?,
                            lower: 0.0,
                            upper: 0.0,
                            name: "inactive pattern local".into(),
                            origins: Vec::new(),
                            kind: RowKind::PatternExclusion,
                            enforcement: RowEnforcement::Conditional,
                            roundoff: 32.0 * f64::EPSILON,
                        });
                    }
                }
            }
            self.plan.report.hull_patterns.push(GdpHullPatternMapping {
                source: DisjunctionId(u32::try_from(index).expect("disjunction ID")),
                selected,
                weight: GeneratedVarId::from_raw(weight),
            });

            inputs.push((
                selected_first(self.plan.report.hull_patterns.last().expect("pattern")),
                guard,
                rows,
            ));
        }

        for &b in branches {
            blocks[b.index()].clear();
        }

        let parent = self.data.disjunctions[index].parent;
        let parent_guard = parent.map_or_else(
            || Linear::constant(1.0),
            |b| Linear::variable(self.data.booleans[b.index()].binary),
        );
        let origin = Origin::Disjunction(index - self.disjunction_start);
        for expression in std::iter::once(sum.add(parent_guard.scaled(-1.0))).chain(
            selected_sums.into_iter().zip(branches).map(|(s, b)| {
                s.add(Linear::variable(self.data.booleans[b.index()].binary).scaled(-1.0))
            }),
        ) {
            self.plan.record_row_expansions(1)?;
            let body = self.arena.affine_body(expression)?;
            self.emit(Row {
                body,
                lower: 0.0,
                upper: 0.0,
                name: "Hull pattern selection".into(),
                origins: vec![origin],
                kind: RowKind::Selection,
                enforcement: RowEnforcement::Conditional,
                roundoff: 32.0 * f64::EPSILON,
            })?;
        }

        let result = self.hull(Some(index), inputs, settings, Some(&locals))?;
        self.emit_local_recombinations(result)
    }

    fn emit_local_recombinations(&mut self, rows: Vec<Row>) -> Result<Vec<Row>, GdpError> {
        let mut pending = Vec::new();

        for row in rows {
            if let RowKind::Aggregation {
                source,
                coordinates: CoordinateScope::ActivationLocal { owner },
            } = row.kind
            {
                debug_assert!(self.is_local(source, Some(owner)));
                self.emit(row)?;
            } else {
                pending.push(row);
            }
        }

        Ok(pending)
    }
}

/// Entire Boolean subtrees containing only Big-M use its existing estimator,
/// hierarchy tightening, and provenance, even beside independent Hull groups.
fn big_m_components(
    data: &GdpSnapshot,
    options: &GdpReformulationOptions,
    methods: &FxHashMap<DisjunctionId, GdpMethod>,
) -> FxHashSet<BooleanId> {
    let mut children = vec![Vec::new(); data.booleans.len()];

    for (i, b) in data.booleans.iter().enumerate() {
        if let Some(p) = b.parent {
            children[p.index()].push(i);
        }
    }

    let mut roots = vec![0; data.booleans.len()];
    let mut mixed = vec![false; data.booleans.len()];
    let mut stack: Vec<_> = data
        .booleans
        .iter()
        .enumerate()
        .filter(|(_, b)| b.parent.is_none())
        .map(|(i, _)| (i, i))
        .collect();

    while let Some((i, root)) = stack.pop() {
        roots[i] = root;
        let method = data.booleans[i]
            .owner
            .and_then(|d| methods.get(&d))
            .copied()
            .unwrap_or(options.default_method);
        mixed[root] |= matches!(method, GdpMethod::Hull(_));
        stack.extend(children[i].iter().map(|&c| (c, root)));
    }

    roots
        .into_iter()
        .enumerate()
        .filter(|(_, root)| !mixed[*root])
        .map(|(i, _)| BooleanId(u32::try_from(i).expect("Boolean ID")))
        .collect()
}

#[expect(clippy::float_cmp, reason = "only exactly equal interval endpoints define an equality")]
fn sides(lower: f64, upper: f64) -> Vec<(f64, f64, f64)> {
    if lower == upper && lower.is_finite() {
        return vec![(lower, 0.0, 0.0)];
    }

    let mut result = Vec::with_capacity(2);

    if lower.is_finite() {
        result.push((lower, 0.0, f64::INFINITY));
    }

    if upper.is_finite() {
        result.push((upper, f64::NEG_INFINITY, 0.0));
    }

    result
}

fn selected_first(pattern: &GdpHullPatternMapping) -> Option<BooleanId> {
    pattern.selected.first().copied()
}

/// Normalize a generated affine row and check it against its source at
/// activation one.
fn checked_affine(
    arena: &mut PlanningArena,
    mut generated: Linear,
    source: &LinearTerms<'_>,
    substitution: &Substitution,
    bound: f64,
    diagnostic: (&SmolStr, BoundSide, f64),
) -> Result<Linear, GdpError> {
    generated.normalize(&mut arena.coefficient_slots)?;
    check_active_row(
        &LinearTerms::borrowed(&generated.terms, generated.constant),
        source,
        substitution,
        bound,
        diagnostic,
        &mut arena.recovery_coefficients,
    )?;

    Ok(generated)
}

/// Normalize the complete affine part, including nonlinear perspective
/// corrections, before checking and committing exactly that representation.
fn checked_hull_body(
    arena: &mut PlanningArena,
    generated: Linear,
    residual: &[WeightedExpr],
    source: &LinearTerms<'_>,
    substitution: &Substitution,
    bound: f64,
    diagnostic: (&SmolStr, BoundSide, f64),
) -> Result<RowBody, GdpError> {
    let generated = checked_affine(arena, generated, source, substitution, bound, diagnostic)?;

    if residual.is_empty() {
        return Ok(RowBody::normalized_affine(generated));
    }

    Ok(RowBody::Expression(residual_body(arena, generated, residual)?))
}

fn residual_body(
    arena: &mut PlanningArena,
    affine: Linear,
    residual: &[WeightedExpr],
) -> Result<ExprId, GdpError> {
    if affine.terms.is_empty() && affine.constant == 0.0 && residual.len() == 1 {
        return arena.weighted(residual[0]);
    }

    let affine = linear(arena, affine)?;
    let mut parts = vec![affine];

    for &term in residual {
        parts.push(arena.weighted(term)?);
    }

    arena.push(ExprNode::Add(parts.into_iter().collect()))
}

/// A few ulps on the retained source coefficients, independent of selector
/// offsets, reference magnitudes and later generated coefficients.
fn coefficient_roundoff(coefficients: impl Iterator<Item = f64>) -> f64 {
    let mut scale: f64 = 0.0;
    let mut count = 0.0;

    for coefficient in coefficients {
        scale = scale.max(coefficient.abs());
        count += 1.0;
    }

    (32.0 * f64::EPSILON * scale) * count
}

fn recovery_tolerance(effective_bound: f64, roundoff: f64) -> f64 {
    if effective_bound == 0.0 { roundoff } else { 1e-9 * effective_bound.abs() }
}

/// Move the original constant and active selectors to each finite bound in one
/// compensated sum.
/// Validate against those original components before storing the rounded bound.
fn substitute_bound(
    bound: f64,
    offsets: &[f64],
    roundoff: f64,
    (name, side): (&SmolStr, BoundSide),
) -> Result<f64, GdpError> {
    if !bound.is_finite() {
        return Ok(bound);
    }

    let mut sum = RecoverySum::default();
    sum.add(bound)?;

    for &offset in offsets {
        sum.add(-offset)?;
    }

    let effective = sum.value()?;
    sum.add(-effective)?;
    let error = sum.value()?.abs();
    let tolerance = recovery_tolerance(effective, roundoff);

    if error > tolerance {
        return Err(GdpError::HullRowPrecisionLoss {
            constraint: name.clone(),
            side,
            error,
            tolerance,
        });
    }

    Ok(effective)
}

/// Undo every copy shift at activation one.
fn check_active_row(
    generated: &LinearTerms<'_>,
    source: &LinearTerms<'_>,
    substitution: &Substitution,
    bound: f64,
    (name, side, roundoff): (&SmolStr, BoundSide, f64),
    coefficients: &mut FxHashMap<VarId, f64>,
) -> Result<(), GdpError> {
    let failure = |error, tolerance| GdpError::HullRowPrecisionLoss {
        constraint: name.clone(),
        side,
        error,
        tolerance,
    };

    coefficients.clear();
    coefficients.extend(generated.coeffs.iter().copied());

    debug_assert_eq!(substitution.guard.terms.len(), 1);
    let (indicator, coefficient) = substitution.guard.terms[0];
    let active = (1.0 - substitution.guard.constant) / coefficient;

    let mut expected = RecoverySum::default();
    expected.add(bound)?;
    expected.add(-source.constant)?;

    let mut difference = RecoverySum::default();
    difference.add(-generated.constant)?;
    difference.add_product(-coefficients.get(&indicator).copied().unwrap_or(0.0), active)?;
    difference.add(-bound)?;
    difference.add(source.constant)?;

    for &(variable, source_coefficient) in source.coeffs.iter() {
        let target = substitution.copy(variable);
        let generated_coefficient = coefficients.get(&target).copied().unwrap_or(0.0);

        if target != indicator {
            let error = (generated_coefficient - source_coefficient).abs();
            let tolerance = 1e-9 * source_coefficient.abs();

            if error > tolerance {
                return Err(failure(error, tolerance));
            }

            if let Some(&reference) = substitution.references.get(&variable) {
                difference.add_product(generated_coefficient, reference)?;
            }
        }

        if variable == indicator {
            expected.add_product(-source_coefficient, active)?;
            difference.add_product(source_coefficient, active)?;

            if target != indicator {
                difference.add_product(-generated_coefficient, active)?;
            }
        }
    }

    let error = difference.value()?.abs();
    let tolerance = recovery_tolerance(expected.value()?, roundoff);

    if error > tolerance {
        return Err(failure(error, tolerance));
    }

    Ok(())
}

#[derive(Default)]
struct RecoverySum {
    sum: f64,
    correction: f64,
}

impl RecoverySum {
    fn add(&mut self, value: f64) -> Result<(), GdpError> {
        let next = self.sum + value;

        if !value.is_finite() || !next.is_finite() {
            return Err(GdpError::NumericOverflow);
        }
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;

        Ok(())
    }

    fn add_product(&mut self, coefficient: f64, value: f64) -> Result<(), GdpError> {
        let product = coefficient * value;
        self.add(product)?;

        // Recover multiplication roundoff too.
        self.add(coefficient.mul_add(value, -product))
    }

    fn value(&self) -> Result<f64, GdpError> {
        let value = self.sum + self.correction;

        if value.is_finite() { Ok(value) } else { Err(GdpError::NumericOverflow) }
    }
}

/// The degree-one part of the exact quadratic Hull, expanded at the
/// references `r` with compensated sums:
///
/// ```text
/// y^2 * (h(z/y + r) - bound) = z'Qz + y * (grad h(r)'z + (h(r) - bound) * y).
/// ```
fn reference_expansion(
    terms: &LinearTerms<'_>,
    residual: &QuadraticTerms,
    substitution: &Substitution,
    bound: f64,
) -> Result<Linear, GdpError> {
    let reference = |v: VarId| substitution.references.get(&v).copied().unwrap_or(0.0);
    let mut gradient: Vec<(VarId, RecoverySum)> = Vec::new();
    let mut index: FxHashMap<VarId, usize> = FxHashMap::default();
    let mut slot = |v: VarId, gradient: &mut Vec<(VarId, RecoverySum)>| {
        *index.entry(v).or_insert_with(|| {
            gradient.push((v, RecoverySum::default()));
            gradient.len() - 1
        })
    };

    let mut value = RecoverySum::default();
    value.add(terms.constant)?;
    value.add(-bound)?;
    for &(v, c) in terms.coeffs.iter() {
        let i = slot(v, &mut gradient);
        gradient[i].1.add(c)?;
        value.add_product(c, reference(v))?;
    }

    for &(a, b, q) in residual.quadratic() {
        let (ra, rb) = (reference(a), reference(b));
        let i = slot(a, &mut gradient);
        if a == b {
            gradient[i].1.add_product(q, ra)?;
            gradient[i].1.add_product(q, ra)?;
        } else {
            gradient[i].1.add_product(q, rb)?;
            let j = slot(b, &mut gradient);
            gradient[j].1.add_product(q, ra)?;
        }

        // `ra * rb` split exactly.
        let product = ra * rb;
        if product.is_finite() {
            value.add_product(q, product)?;
            value.add_product(q, ra.mul_add(rb, -product))?;
        } else {
            let scaled = q * ra;
            value.add_product(scaled, rb)?;
            value.add_product(q.mul_add(ra, -scaled), rb)?;
        }
    }

    let mut expansion = substitution.guard.clone().scaled(value.value()?);
    for (v, sum) in gradient {
        let copy = Linear::variable(substitution.copy(v));
        expansion = expansion.add(copy.scaled(sum.value()?));
    }

    Ok(expansion)
}

/// `terms` with its constant on the guard and each copied coordinate replaced by
/// its unshifted copy `z + r*y`.
fn lifted(substitution: &Substitution, terms: &LinearTerms<'_>) -> Linear {
    let mut shift = terms.constant;
    let mut coordinates = Vec::with_capacity(terms.coeffs.len());
    for &(v, c) in terms.coeffs.iter() {
        if let Some(&copy) = substitution.copies.get(&v) {
            shift += c * substitution.references.get(&v).copied().unwrap_or(0.0);
            coordinates.push((copy, c));
        } else {
            coordinates.push((v, c));
        }
    }

    let guard = substitution.guard.clone().scaled(shift);
    guard.add(Linear { constant: 0.0, terms: coordinates })
}

impl Products {
    fn body(self, arena: &mut PlanningArena) -> Result<RowBody, GdpError> {
        let body = self.terms()?;
        Ok(RowBody::Expression(arena.push(ExprNode::Quadratic(Arc::new(body)))?))
    }
}

/// Factor rows `L'` of `sign*Q = L L'`, when cones are explicit.
type Factor = Option<Arc<QuadraticFactor>>;

/// Certified shape of `sign * x'Qx`.
#[derive(Clone)]
enum Shape {
    /// Convex, with a factor if requested.
    Convex(Factor),
    /// `||F x||^2 - c y z`, a rotated cone where both heads share a sign.
    Rotated(Arc<RotatedQuadratic>),
}

/// Convexity of `sign * x'Qx`, computed on demand once per sign.
struct Curvature<'a> {
    terms: &'a QuadraticTerms,
    /// Whether to factor `sign*Q` for a convex shape.
    factor: bool,
    /// Results for the upper (`+Q`) and lower (`-Q`) sides.
    cache: [Option<Result<Shape, GdpHullQuadraticFallbackReason>>; 2],
}

impl<'a> Curvature<'a> {
    fn new(terms: &'a QuadraticTerms, factor: bool) -> Self {
        Self { terms, factor, cache: [None, None] }
    }

    /// Whether `sign * x'Qx` is convex, with a factor of `sign * Q` if requested,
    /// or else a rotated cone.
    fn shape(&mut self, sign: f64) -> Result<Shape, GdpHullQuadraticFallbackReason> {
        let slot = usize::from(sign < 0.0);
        let (terms, factor) = (self.terms, self.factor);
        self.cache[slot]
            .get_or_insert_with(|| {
                let rotated = if sign > 0.0 {
                    terms.rotated_convex_factor()
                } else {
                    terms.rotated_concave_factor()
                };
                let certified = match rotated {
                    Ok(Some(rotated)) => Ok(Some(Shape::Rotated(Arc::new(rotated)))),
                    Ok(None) => match (sign < 0.0, factor) {
                        (false, true) => {
                            terms.convex_factor().map(|f| f.map(|f| Some(Arc::new(f))))
                        }
                        (true, true) => {
                            terms.concave_factor().map(|f| f.map(|f| Some(Arc::new(f))))
                        }
                        (false, false) => terms.is_convex().map(|convex| convex.then_some(None)),
                        (true, false) => terms.is_concave().map(|concave| concave.then_some(None)),
                    }
                    .map(|factor| factor.map(Shape::Convex)),
                    Err(error) => Err(error),
                };
                match certified {
                    Ok(Some(shape)) => Ok(shape),
                    Err(CurvatureError::Dimension { .. }) => {
                        Err(GdpHullQuadraticFallbackReason::CurvatureDimension)
                    }

                    // Uncertified.
                    Ok(None) | Err(_) => Err(GdpHullQuadraticFallbackReason::Nonconvex),
                }
            })
            .clone()
    }
}

/// Linear coefficients of the row and its quadratic residual, merged by variable,
/// and whether every merge was exact.
fn merged_linear(terms: &LinearTerms<'_>, residual: &QuadraticTerms) -> (Vec<(VarId, f64)>, bool) {
    let mut merged: Vec<_> = terms.coeffs.iter().chain(residual.linear()).copied().collect();
    merged.sort_unstable_by_key(|(v, _)| v.index());
    let mut exact = true;
    merged.dedup_by(|later, kept| {
        let same = later.0 == kept.0;
        if same {
            exact &= exact_sum(kept.1, later.1).is_some();
            kept.1 += later.1;
        }
        same
    });
    merged.retain(|&(_, c)| c != 0.0);

    (merged, exact)
}

/// One side `sign * h(x) <= 0` of a row with the given `bound`.
#[derive(Clone, Copy)]
struct ConicSide {
    sign: f64,
    bound: f64,
    exact_merge: bool,
}

/// The head part `-c y z + a_y y + a_z z + offset` of a rotated side written
/// exactly as `-2 u v + k`, with `u = p_u y + q_u` and `v = p_v z + q_v`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct HeadSplit {
    /// `(p_u, q_u)`.
    u: (f64, f64),
    /// `(p_v, q_v)`.
    v: (f64, f64),
    /// `k >= 0`.
    constant: f64,
}

impl HeadSplit {
    /// The first exact split, from `(alpha y + beta)(gamma z + delta)` with
    /// `alpha gamma = c`, `alpha delta = -a_y`, `beta gamma = -a_z`, and
    /// `k = offset + beta delta`, halved on one side for `2 u v`.
    fn new(
        scale: f64,
        (linear_y, linear_z): (f64, f64),
        offset: Option<f64>,
    ) -> Result<Self, GdpHullQuadraticFallbackReason> {
        use GdpHullQuadraticFallbackReason::{InexactConeShape, NegativeConeConstant};
        let offset = offset.ok_or(InexactConeShape)?;
        let candidates = [scale, 1.0, -linear_y, scale / -linear_z];
        for alpha in candidates.into_iter().filter(|a| a.is_finite() && *a != 0.0) {
            let Some(split) = Self::with(scale, (linear_y, linear_z), offset, alpha) else {
                continue;
            };
            if split.constant < 0.0 {
                return Err(NegativeConeConstant);
            }
            return Ok(split);
        }
        Err(InexactConeShape)
    }

    fn with(scale: f64, (linear_y, linear_z): (f64, f64), offset: f64, alpha: f64) -> Option<Self> {
        let gamma = scale / alpha;
        let delta = -linear_y / alpha;
        let beta = -linear_z / gamma;
        exactly(alpha, gamma, scale)?;
        exactly(alpha, delta, -linear_y)?;
        exactly(beta, gamma, -linear_z)?;
        let constant = exact_sum(offset, exact_product(beta, delta)?)?;

        let halved = |p, q| exact_half(p).zip(exact_half(q));
        let (u, v) = if let Some(u) = halved(alpha, beta) {
            (u, (gamma, delta))
        } else {
            ((alpha, beta), halved(gamma, delta)?)
        };
        Some(Self { u, v, constant })
    }
}

/// `a * b`, when it is exactly `expected`.
#[expect(clippy::float_cmp, reason = "a quotient must reproduce its source exactly")]
fn exactly(a: f64, b: f64, expected: f64) -> Option<()> {
    (exact_product(a, b)? == expected).then_some(())
}

/// `sqrt(k)` rounded down, so `root^2 <= k` and the cone relaxes by at most an ulp.
fn sqrt_down(k: f64) -> f64 {
    let root = k.sqrt();
    let excess = root.mul_add(root, -k);
    if excess > 0.0 || (excess == 0.0 && exact_product(root, root) != Some(k)) {
        root.next_down()
    } else {
        root
    }
}

/// Whether `p x + q >= 0`, decided on the singly rounded `fma`, whose sign is
/// exact. A negative value that underflows rounds to `-0` and counts as negative.
fn nonnegative(p: f64, x: f64, q: f64) -> bool {
    let value = p.mul_add(x, q);
    !value.is_nan() && !value.is_sign_negative()
}

/// `a / 2` when exact in floating point.
#[expect(clippy::float_cmp, reason = "the halves must add back to `a` exactly")]
fn exact_half(a: f64) -> Option<f64> {
    let half = a / 2.0;
    (half * 2.0 == a).then_some(half)
}

/// `a + b` when exact in floating point.
fn exact_sum(a: f64, b: f64) -> Option<f64> {
    let sum = a + b;
    let b_part = sum - a;
    let error = (a - (sum - b_part)) + (b - b_part);
    (sum.is_finite() && error == 0.0).then_some(sum)
}

/// `a * b` when exact in floating point.
///
/// A normal product is exact when the product of the odd
/// significands of `a` and `b` fits in 53 bits.
/// Subnormal products are rejected.
fn exact_product(a: f64, b: f64) -> Option<f64> {
    let product = a * b;
    if a == 0.0 || b == 0.0 {
        return product.is_finite().then_some(product);
    }
    let fits = u128::from(odd_significand(a)) * u128::from(odd_significand(b)) < 1 << 53;
    (product.is_normal() && fits).then_some(product)
}

/// The significand of a finite nonzero `x` without its trailing zero bits.
fn odd_significand(x: f64) -> u64 {
    let bits = x.to_bits();
    let fraction = bits & ((1 << 52) - 1);
    let significand = if x.is_normal() { fraction | 1 << 52 } else { fraction };
    significand >> significand.trailing_zeros()
}

/// `constant*guard + sum c*coordinate(v)` for `constant + sum c*v`, where
/// `add(out, v, c)` adds `c*coordinate(v)` to `out`.
fn homogenized(
    linear: &Linear,
    guard: &Linear,
    mut add: impl FnMut(&mut Linear, VarId, f64),
) -> Linear {
    let mut result = if linear.constant == 0.0 {
        Linear::default()
    } else {
        guard.clone().scaled(linear.constant)
    };

    for &(v, c) in &linear.terms {
        add(&mut result, v, c);
    }

    result
}

fn linear(arena: &mut PlanningArena, mut expression: Linear) -> Result<ExprId, GdpError> {
    expression.normalize(&mut arena.coefficient_slots)?;
    u32::try_from(arena.len()).map_err(|_| GdpError::Capacity)?;
    arena.linear(expression.terms, expression.constant)
}

fn add_constant(
    arena: &mut PlanningArena,
    value: ExprId,
    constant: f64,
) -> Result<ExprId, GdpError> {
    if constant == 0.0 {
        Ok(value)
    } else {
        let c = arena.constant(constant)?;
        arena.push(ExprNode::Add([value, c].into_iter().collect()))
    }
}

fn variables(arena: &ExprArena, root: ExprId) -> Vec<VarId> {
    let mut seen = FxHashSet::default();
    let mut variables = FxHashSet::default();
    let mut stack = vec![root];

    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }

        match arena.get(id) {
            ExprNode::Var(v) => {
                variables.insert(*v);
            }
            ExprNode::Linear { coeffs, .. } => {
                variables.extend(coeffs.iter().filter(|(_, c)| *c != 0.0).map(|(v, _)| *v));
            }
            ExprNode::Quadratic(q) => variables.extend(q.variables()),
            ExprNode::Add(cs) | ExprNode::Mul(cs) | ExprNode::Min(cs) | ExprNode::Max(cs) => {
                stack.extend(cs);
            }
            ExprNode::Unary(_, c) => stack.push(*c),
            ExprNode::Pow(a, b)
            | ExprNode::Div(a, b)
            | ExprNode::Atan2(a, b)
            | ExprNode::Binary(_, a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            _ => {}
        }
    }

    let mut result: Vec<_> = variables.into_iter().collect();
    result.sort_unstable_by_key(|v| v.index());

    result
}

/// Iterative memoized substitution. Parameters are frozen at the locked snapshot.
fn rewrite(
    arena: &mut PlanningArena,
    root: ExprId,
    map: &FxHashMap<VarId, ExprId>,
    cache: &mut FxHashMap<ExprId, ExprId>,
) -> Result<ExprId, GdpError> {
    let mut stack = vec![(root, false)];

    while let Some((id, visited)) = stack.pop() {
        if cache.contains_key(&id) {
            continue;
        }

        let node = arena.get(id).clone();
        if !visited {
            stack.push((id, true));
            match &node {
                ExprNode::Add(cs) | ExprNode::Mul(cs) | ExprNode::Min(cs) | ExprNode::Max(cs) => {
                    stack.extend(cs.iter().map(|&c| (c, false)));
                }
                ExprNode::Unary(_, c) => stack.push((*c, false)),
                ExprNode::Pow(a, b)
                | ExprNode::Div(a, b)
                | ExprNode::Atan2(a, b)
                | ExprNode::Binary(_, a, b) => {
                    stack.push((*a, false));
                    stack.push((*b, false));
                }
                _ => {}
            }

            continue;
        }

        u32::try_from(arena.len()).map_err(|_| GdpError::Capacity)?;
        let child = |c| cache[&c];
        let unchanged = match &node {
            ExprNode::Linear { coeffs, .. } => !coeffs.iter().any(|(v, _)| map.contains_key(v)),
            ExprNode::Quadratic(q) => !q.variables().any(|v| map.contains_key(&v)),
            ExprNode::Add(cs) | ExprNode::Mul(cs) | ExprNode::Min(cs) | ExprNode::Max(cs) => {
                cs.iter().all(|&c| child(c) == c)
            }
            ExprNode::Unary(_, c) => child(*c) == *c,
            ExprNode::Pow(a, b)
            | ExprNode::Div(a, b)
            | ExprNode::Atan2(a, b)
            | ExprNode::Binary(_, a, b) => child(*a) == *a && child(*b) == *b,
            _ => false,
        };

        if unchanged {
            cache.insert(id, id);
            continue;
        }

        let rewritten = match node {
            ExprNode::Var(v) => map.get(&v).copied().unwrap_or(id),
            ExprNode::Param(p) => arena.constant(arena.param_value(p))?,
            ExprNode::Const(_) => id,
            ExprNode::Linear { coeffs, constant } => {
                let mut affine = Linear::constant(constant);
                let mut residual = Vec::new();

                for (v, c) in coeffs {
                    if c == 0.0 {
                        continue;
                    }

                    if let Some(&substitution) = map.get(&v) {
                        if let Some(terms) = extract_linear(arena, substitution) {
                            affine = affine.add(
                                Linear {
                                    constant: terms.constant,
                                    terms: terms.coeffs.into_owned(),
                                }
                                .scaled(c),
                            );
                        } else {
                            let coefficient = arena.constant(c)?;
                            residual.push(arena.push(ExprNode::Mul(
                                [coefficient, substitution].into_iter().collect(),
                            ))?);
                        }
                    } else {
                        affine.terms.push((v, c));
                    }
                }

                let affine = linear(arena, affine)?;

                if residual.is_empty() {
                    affine
                } else {
                    residual.push(affine);
                    arena.push(ExprNode::Add(residual.into_iter().collect()))?
                }
            }
            ExprNode::Quadratic(q) => substitute_quadratic(arena, &q, map)?,

            ExprNode::Add(cs) => arena.push(ExprNode::Add(cs.into_iter().map(child).collect()))?,
            ExprNode::Mul(cs) => arena.push(ExprNode::Mul(cs.into_iter().map(child).collect()))?,
            ExprNode::Min(cs) => arena.push(ExprNode::Min(cs.into_iter().map(child).collect()))?,
            ExprNode::Max(cs) => arena.push(ExprNode::Max(cs.into_iter().map(child).collect()))?,
            ExprNode::Unary(op, c) => arena.push(ExprNode::Unary(op, child(c)))?,
            ExprNode::Pow(a, b) => arena.push(ExprNode::Pow(child(a), child(b)))?,
            ExprNode::Div(a, b) => arena.push(ExprNode::Div(child(a), child(b)))?,
            ExprNode::Atan2(a, b) => arena.push(ExprNode::Atan2(child(a), child(b)))?,
            ExprNode::Binary(op, a, b) => arena.push(ExprNode::Binary(op, child(a), child(b)))?,
        };

        cache.insert(id, rewritten);
    }

    Ok(cache[&root])
}

fn substitute_quadratic(
    arena: &mut PlanningArena,
    q: &oximo_expr::QuadraticTerms,
    map: &FxHashMap<VarId, ExprId>,
) -> Result<ExprId, GdpError> {
    let mut terms = vec![arena.constant(q.constant())?];
    for &(v, c) in q.linear() {
        let x = if let Some(&id) = map.get(&v) { id } else { arena.var(v)? };
        let c = arena.constant(c)?;
        terms.push(arena.push(ExprNode::Mul([c, x].into_iter().collect()))?);
    }
    for (a, b, c) in q.quadratic().iter().copied() {
        let x = if let Some(&id) = map.get(&a) { id } else { arena.var(a)? };
        let y = if let Some(&id) = map.get(&b) { id } else { arena.var(b)? };
        let c = arena.constant(c)?;
        terms.push(arena.push(ExprNode::Mul([c, x, y].into_iter().collect()))?);
    }

    arena.push(ExprNode::Add(terms.into_iter().collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_splits_take_the_first_exact_scale() {
        use GdpHullQuadraticFallbackReason::{InexactConeShape, NegativeConeConstant};
        let split = |scale, linear, offset| HeadSplit::new(scale, linear, Some(offset));

        // `yz`: `alpha = 1`, halved on `u`.
        let plain = split(1.0, (0.0, 0.0), 0.0).unwrap();
        assert_eq!((plain.u, plain.v, plain.constant), ((0.5, 0.0), (1.0, 0.0), 0.0));

        // `3yz + y` needs `alpha = 1`, `y (3z + 1)`, since `1/3` rounds.
        let alternative = split(3.0, (-1.0, 0.0), 0.0).unwrap();
        assert_eq!((alternative.u, alternative.v), ((0.5, 0.0), (3.0, 1.0)));

        // `3yz + 3z = 3(y + 1) z`, from `alpha = c`.
        let shifted = split(3.0, (0.0, -3.0), 0.0).unwrap();
        assert_eq!((shifted.u, shifted.v), ((1.5, 1.5), (1.0, 0.0)));

        // `k = offset + a_y a_z / c`.
        let constant = split(1.0, (0.5, -1.0), 2.5).unwrap();
        assert_eq!(constant.constant, 2.0);
        assert_eq!(split(1.0, (0.5, -1.0), 0.0), Err(NegativeConeConstant));

        // `3yz + y + z = (3y + 1)(z + 1/3) - 1/3` has no exact split.
        assert_eq!(split(3.0, (-1.0, -1.0), 1.0), Err(InexactConeShape));
        assert_eq!(HeadSplit::new(1.0, (0.0, 0.0), None), Err(InexactConeShape));

        // A subnormal scale cannot be certified, since `alpha gamma` underflows.
        assert_eq!(split(f64::from_bits(1), (0.0, 0.0), 0.0), Err(InexactConeShape));

        // Large powers of two stay exact: `2^1000 (y + 1) z`.
        let (big, half) = (2f64.powi(1000), 2f64.powi(999));
        let large = split(big, (0.0, -big), 0.0).unwrap();
        assert_eq!((large.u, large.v), ((half, half), (1.0, 0.0)));
    }

    #[test]
    fn square_roots_round_down() {
        let ks =
            [0.0, 1.0, 2.0, 3.0, 4.0, 0.1, 1e300, 1e-300, f64::from_bits(1), f64::MIN_POSITIVE];
        for k in ks {
            let root = sqrt_down(k);
            let scale = if k < 1e-200 { 2f64.powi(600) } else { 1.0 };
            let (scaled_root, scaled_k) = (root * scale, k * scale * scale);
            assert!(scaled_root.mul_add(scaled_root, -scaled_k) <= 0.0, "k={k}: root^2 <= k");
            let up = root.next_up() * scale;
            assert!(up.mul_add(up, -scaled_k) >= 0.0, "k={k}: at most an ulp below");
        }
        // Exact squares keep their root.
        assert_eq!(sqrt_down(4.0), 2.0);
        assert_eq!(sqrt_down(1.0), 1.0);
    }

    #[test]
    fn exact_products_reject_underflow() {
        assert_eq!(exact_product(3.0, 0.5), Some(1.5));
        assert_eq!(exact_product(3.0, 1.0 / 3.0), None);
        assert_eq!(exact_product(1e-200, 1e-200), None, "underflows to zero");
        assert_eq!(exact_product(0.0, 1e300), Some(0.0));
        assert_eq!(exact_product(0.0, f64::INFINITY), None);

        let (a, b) = (1.0 + f64::EPSILON, f64::from_bits(1 << 52 | 1));
        assert!(b.is_normal() && (a * b).is_normal());
        assert_eq!(a.mul_add(b, -(a * b)), 0.0, "the fma residual underflows");
        assert_eq!(exact_product(a, b), None);
        assert_eq!(exact_product(2f64.powi(600), 2f64.powi(-1000)), Some(2f64.powi(-400)));
        assert_eq!(exact_product(-0.75, 2f64.powi(1000)), Some(-0.75 * 2f64.powi(1000)));
        assert!(nonnegative(1.0, -1.0, 1.0));
        assert!(!nonnegative(1e-200, -1e-200, 0.0), "a negative underflow stays negative");
        assert!(!nonnegative(1.0, f64::NEG_INFINITY, 1.0));
    }

    #[test]
    fn source_splitting_preserves_small_affine_terms_and_materializes_only_monomials() {
        let mut source = ExprArena::new();
        let variable = VarId(0);
        let children = [1e16, 1.0, -1e16]
            .into_iter()
            .map(|value| {
                source.push(ExprNode::Quadratic(Arc::new(
                    oximo_expr::QuadraticTerms::from_coefficients(
                        vec![(variable, variable, 1.0)],
                        vec![(variable, value)],
                        value,
                    )
                    .unwrap(),
                )))
            })
            .collect();
        let root = source.push(ExprNode::Add(children));
        let mut arena = PlanningArena::new(&source, None).unwrap();
        let (affine, residual) = arena.split_source(root).unwrap();
        assert_eq!(affine.constant, 1.0);
        assert_eq!(affine.coeffs.as_ref(), &[(variable, 1.0)]);
        assert_eq!(residual.len(), 3);

        for term in residual {
            let ExprNode::Quadratic(terms) = arena.get(term.id()) else {
                panic!("materialized quadratic")
            };
            assert_eq!(terms.constant(), 0.0);
            assert_eq!(terms.linear(), []);
            assert_eq!(terms.quadratic(), &[(variable, variable, 1.0)]);
        }

        let mut limited = PlanningArena::new(&source, Some(source.len())).unwrap();
        assert!(matches!(limited.split_source(root), Err(GdpError::PlanningLimit { .. })));
    }

    #[test]
    fn source_splitting_scales_summands_of_shared_sums() {
        let mut source = ExprArena::new();
        let variable = VarId(0);
        let x = source.var(variable);
        let sine = source.push(ExprNode::Unary(oximo_expr::UnaryOp::Sin, x));
        let quadratic = source.push(ExprNode::Quadratic(Arc::new(
            QuadraticTerms::from_coefficients(
                vec![(variable, variable, 1.0)],
                vec![(variable, 3.0)],
                0.5,
            )
            .unwrap(),
        )));
        let sum = source.push(ExprNode::Add([sine, quadratic].into_iter().collect()));
        let twice = source.push(ExprNode::Add([sum, sum].into_iter().collect()));
        let root = source.push(ExprNode::Unary(oximo_expr::UnaryOp::Neg, twice));
        let mut arena = PlanningArena::new(&source, None).unwrap();
        let (affine, residual) = arena.split_source(root).unwrap();
        assert_eq!(affine.coeffs.as_ref(), &[(variable, -6.0)]);
        assert_eq!(residual.len(), 2);

        for value in [-1.5, 0.0, 2.0] {
            let point = [value];
            let split = affine.constant
                + affine.coeffs[0].1 * value
                + residual
                    .iter()
                    .map(|term| term.weight() * evaluate(&arena, term.id(), &&point[..]).unwrap())
                    .sum::<f64>();
            let expected = evaluate(&source, root, &&point[..]).unwrap();
            assert!((split - expected).abs() < 1e-12, "{split} != {expected}");
        }
    }

    #[test]
    fn source_splitting_rejects_nonfinite_affine_results() {
        let mut source = ExprArena::new();
        for value in [f64::INFINITY, f64::NAN, f64::MAX] {
            let constant = source.constant(value);
            let root = source.push(ExprNode::Add([constant, constant].into_iter().collect()));
            let mut arena = PlanningArena::new(&source, None).unwrap();
            assert!(matches!(arena.split_source(root), Err(GdpError::NumericOverflow)));
        }

        let mut root = source.var(VarId(0));
        for _ in 0..1024 {
            root = source.push(ExprNode::Add([root, root].into_iter().collect()));
        }
        let mut arena = PlanningArena::new(&source, None).unwrap();
        assert!(matches!(arena.split_source(root), Err(GdpError::NumericOverflow)));
    }
}
