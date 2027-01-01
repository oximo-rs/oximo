//! Conditional numeric rows and disjunction selection.

use super::plan::{Linear, PlanBuilder, standard_cone};
use super::{BigMValues, GdpError, GdpMethod, GdpReformulationOptions, Overrides};
use crate::bounds::{BoundError, BoundScopes, Bounder, Bounds, PropagationScratch};
use oximo_core::ModelCore;
use oximo_core::gdp::{
    BigMOrigin, BigMSide, BooleanId, BooleanRecord, BoundSide, DisjunctConstraintId,
    DisjunctSocConstraintId, DisjunctionId, DisjunctionKind, GdpBigMTerm, GdpDisjunctionArtifacts,
    GdpMethodKind, GdpPendingStarts, GdpRowArtifacts, GdpSnapshot, GdpSocArtifacts,
};
use oximo_core::{ExprId, SocHead, VarId};
use oximo_expr::{WeightedExpr, extract_linear, split_linear};
use rustc_hash::{FxHashMap, FxHashSet};
use smol_str::SmolStr;

pub(super) fn validate_m(value: Option<f64>) -> Result<(), GdpError> {
    if let Some(value) = value
        && (!value.is_finite() || value < 0.0)
    {
        return Err(GdpError::InvalidBigM(value));
    }

    Ok(())
}

pub(super) fn method_m(method: GdpMethod) -> Option<f64> {
    match method {
        GdpMethod::BigM(m) => m.fallback,
        GdpMethod::Hull(_) => None,
    }
}

fn side_m(
    required: f64,
    explicit: Option<f64>,
    local: Option<f64>,
    global: Option<f64>,
    name: &SmolStr,
    side: BoundSide,
) -> Result<BigMSide, GdpError> {
    if let Some(value) = explicit {
        return Ok(BigMSide { value, origin: BigMOrigin::Explicit });
    }

    if required.is_finite() || required == f64::NEG_INFINITY {
        return Ok(BigMSide { value: required.max(0.0), origin: BigMOrigin::Estimated });
    }

    if let Some(value) = local {
        return Ok(BigMSide { value, origin: BigMOrigin::DisjunctionFallback });
    }

    if let Some(value) = global {
        return Ok(BigMSide { value, origin: BigMOrigin::GlobalFallback });
    }

    Err(GdpError::MissingBigM { constraint: name.clone(), side })
}

fn checked_big_m_bound(
    bound: f64,
    shift: f64,
    name: &SmolStr,
    side: BoundSide,
) -> Result<f64, GdpError> {
    let shifted = bound + shift;

    if !bound.is_finite() || !shifted.is_finite() {
        return Err(GdpError::NumericOverflow);
    }

    // When the indicator is one, the solver cancels this shift against its
    // coefficient. Finite arithmetic can still erase a small active bound.
    // Require recovery within 1e-9 relative error.
    if ((shifted - shift) - bound).abs() > 1e-9 * bound.abs() {
        return Err(GdpError::PrecisionLoss { constraint: name.clone(), side });
    }

    Ok(shifted)
}

/// Shift a normalized affine body and bound together, including any existing
/// coefficient of the row's indicator. At indicator = 1, both shifts must cancel
/// without changing the original coefficient or effective active bound.
pub(super) fn checked_big_m_row(
    mut body: Linear,
    indicator: VarId,
    bound: f64,
    shift: f64,
    name: &SmolStr,
    side: BoundSide,
) -> Result<(Linear, f64), GdpError> {
    let shifted_bound = checked_big_m_bound(bound, shift, name, side)?;

    if let Some((_, coefficient)) = body.terms.iter_mut().find(|(v, _)| *v == indicator) {
        checked_coefficient(coefficient, bound, shifted_bound, shift, name, side)?;
    } else {
        body.terms.push((indicator, shift));
    }

    Ok((body, shifted_bound))
}

fn checked_coefficient(
    coefficient: &mut f64,
    bound: f64,
    shifted_bound: f64,
    shift: f64,
    name: &SmolStr,
    side: BoundSide,
) -> Result<(), GdpError> {
    let shifted_coefficient = checked_big_m_bound(*coefficient, shift, name, side)?;

    // Individually recoverable large values can still lose their small
    // difference. Check the active row after substituting indicator = 1.
    let active_bound = bound - *coefficient;
    let recovered_bound = shifted_bound - shifted_coefficient;

    if active_bound.is_finite()
        && (recovered_bound - active_bound).abs() > 1e-9 * active_bound.abs()
    {
        return Err(GdpError::PrecisionLoss { constraint: name.clone(), side });
    }
    *coefficient = shifted_coefficient;

    Ok(())
}

fn hierarchical_method(
    options: &GdpReformulationOptions,
    methods: &FxHashMap<DisjunctionId, GdpMethod>,
    boolean: &BooleanRecord,
) -> bool {
    let method =
        boolean.owner.and_then(|id| methods.get(&id)).copied().unwrap_or(options.default_method);
    match method {
        GdpMethod::BigM(settings) => options.bound_tightening && settings.hierarchical_tightening(),
        GdpMethod::Hull(_) => false,
    }
}

/// Split the global M into telescoping child/ancestor amounts.
/// Each context includes every ancestor above it.
/// The amounts sum to at least the global M when the entire branch is inactive.
/// Round differences outward as well.
///
/// Perez, H.D., Grossmann, I.E. Extensions to generalized disjunctive programming:
/// hierarchical structures and first-order logic. Optim Eng 25, 959–998 (2024).
/// Theorem 2, equations (8a)-(12).
/// https://doi.org/10.1007/s11081-023-09831-x
fn hierarchical_terms(
    indicator: BooleanId,
    contexts: &[(BooleanId, Bounds)],
    lower: f64,
    upper: f64,
    lower_m: Option<BigMSide>,
    upper_m: Option<BigMSide>,
) -> Vec<GdpBigMTerm> {
    if contexts.is_empty() {
        return Vec::new();
    }

    let mut child =
        GdpBigMTerm { indicator, lower: lower_m.map(|m| m.value), upper: upper_m.map(|m| m.value) };
    let mut terms = Vec::with_capacity(contexts.len() + 1);
    let mut improved = false;

    for &(parent, body) in contexts {
        let mut split = |previous: &mut Option<f64>, required: f64| {
            previous.as_mut().map(|previous| {
                let local = previous.min(round_up(required).max(0.0));
                let difference = round_up(*previous - local);
                improved |= difference > 0.0;
                *previous = local;
                difference
            })
        };

        terms.push(GdpBigMTerm {
            indicator: parent,
            lower: split(&mut child.lower, lower - body.lower),
            upper: split(&mut child.upper, body.upper - upper),
        });
    }

    if !improved {
        return Vec::new();
    }

    terms.insert(0, child);
    terms
}

fn checked_hierarchical_row(
    mut body: Linear,
    mut bound: f64,
    terms: &[GdpBigMTerm],
    data: &GdpSnapshot,
    diagnostic: (&SmolStr, BoundSide),
    slots: &mut Vec<usize>,
) -> Result<(Linear, f64), GdpError> {
    let (name, side) = diagnostic;

    // Locate each indicator once. The same indices serve both individual
    // shifts and the complete active-bound check, in the original term order.
    slots.clear();
    body.terms.reserve(terms.len());

    for term in terms {
        let binary = data.booleans[term.indicator.index()].binary;
        let slot = body.terms.iter().position(|(variable, _)| *variable == binary);
        slots.push(slot.unwrap_or_else(|| {
            body.terms.push((binary, 0.0));
            body.terms.len() - 1
        }));
    }

    let active_bound = |body: &Linear, bound: f64| {
        // Sum before subtracting to avoid intermediate cancellation when
        // substituting the indicators one at a time.
        bound - slots.iter().map(|&slot| body.terms[slot].1).sum::<f64>()
    };

    let original = active_bound(&body, bound);

    for (term, &slot) in terms.iter().zip(slots.iter()) {
        let shift = match side {
            BoundSide::Lower => -term.lower.expect("lower M"),
            BoundSide::Upper => term.upper.expect("upper M"),
        };

        let shifted_bound = checked_big_m_bound(bound, shift, name, side)?;
        checked_coefficient(&mut body.terms[slot].1, bound, shifted_bound, shift, name, side)?;
        bound = shifted_bound;
    }

    let recovered = active_bound(&body, bound);

    if original.is_finite() && (recovered - original).abs() > 1e-9 * original.abs() {
        return Err(GdpError::PrecisionLoss { constraint: name.clone(), side });
    }

    Ok((body, bound))
}

fn parent_scopes(
    plan: &mut PlanBuilder,
    bounder: &Bounder<'_>,
    data: &GdpSnapshot,
    options: &GdpReformulationOptions,
    methods: &FxHashMap<DisjunctionId, GdpMethod>,
    row_start: usize,
) -> Option<BoundScopes> {
    // Build only ancestor contexts needed by pending numeric rows.
    // We keep sparse deltas.
    let parents: Vec<_> = data.rows[row_start..]
        .iter()
        .filter_map(|row| {
            let boolean = &data.booleans[row.indicator.index()];
            boolean.parent.filter(|_| hierarchical_method(options, methods, boolean))
        })
        .collect();
    if parents.is_empty() {
        None
    } else {
        let mut first = vec![usize::MAX; data.booleans.len()];
        let mut next = vec![usize::MAX; data.rows.len()];

        for (index, row) in data.rows.iter().enumerate().rev() {
            next[index] = first[row.indicator.index()];
            first[row.indicator.index()] = index;
        }

        let mut scopes = BoundScopes::new(bounder, data.booleans.len());
        let mut stack = Vec::new();
        let mut scratch = PropagationScratch::default();

        for parent in parents {
            let mut ancestor = Some(parent);

            while let Some(id) = ancestor {
                if scopes.contains(id) {
                    break;
                }
                stack.push(id);
                ancestor = data.booleans[id.index()].parent;
            }

            while let Some(id) = stack.pop() {
                let boolean = &data.booleans[id.index()];
                let mut local = bounder.scoped_reusing(&scopes, boolean.parent, &mut scratch);
                local.assume_true(boolean.binary);
                local.tighten_rows_reusing(
                    std::iter::successors(
                        (first[id.index()] != usize::MAX).then_some(first[id.index()]),
                        |&index| (next[index] != usize::MAX).then_some(next[index]),
                    )
                    .map(|index| {
                        let row = &data.rows[index];
                        (row.lhs, row.lower, row.upper)
                    }),
                    None,
                    &mut scratch,
                );

                for &root in local.supporting_roots() {
                    plan.dependencies(bounder.arena(), root);
                }

                let bounds = local.into_context(&mut scratch);
                scopes.insert(id, boolean.parent, bounds);
            }
        }
        Some(scopes)
    }
}

/// Shared M precedence and outward rounding for source and generated rows.
/// Only the supplied numeric enclosure differs between the planning paths.
pub(super) fn row_m(
    interval: Bounds,
    body: Bounds,
    name: &SmolStr,
    boolean: &BooleanRecord,
    options: &GdpReformulationOptions,
    methods: &FxHashMap<DisjunctionId, GdpMethod>,
    explicit: BigMValues,
) -> Result<[Option<BigMSide>; 2], GdpError> {
    let local = boolean.owner.and_then(|id| methods.get(&id).copied()).and_then(method_m);
    let global = options.fallback.or_else(|| method_m(options.default_method));
    let mut amounts = [None, None];

    for (slot, bound, required, asserted, side) in [
        (0, interval.lower, interval.lower - body.lower, explicit.lower, BoundSide::Lower),
        (1, interval.upper, body.upper - interval.upper, explicit.upper, BoundSide::Upper),
    ] {
        if bound.is_finite() {
            amounts[slot] = Some(side_m(round_up(required), asserted, local, global, name, side)?);
        }
    }

    Ok(amounts)
}

fn estimate_contexts(
    contexts: &mut Vec<(BooleanId, Bounds)>,
    local: &mut Bounder<'_>,
    data: &GdpSnapshot,
    row: &oximo_core::gdp::DisjunctConstraintRecord,
    body: Bounds,
    affine: &Linear,
    has_residual: bool,
) {
    let mut ancestor = data.booleans[row.indicator.index()].parent;

    while let Some(id) = ancestor {
        contexts.push((id, body));
        ancestor = data.booleans[id.index()].parent;
    }

    contexts.reverse();

    for (parent, bounds) in contexts.iter_mut() {
        local.set_scope(*parent);

        // Global domain validation already succeeded.
        // If a tighter numerical enclosure cannot be computed,
        // keep the global M.
        let estimate = if has_residual {
            local.analyze(row.lhs).map(|analysis| analysis.bounds)
        } else {
            local.affine_box(affine.constant, &affine.terms)
        };

        if let Ok(estimate) = estimate {
            *bounds = estimate;
        }
    }
}

/// A cone relaxed as `||members|| <= head + M (1 - y)`.
pub(super) struct ConicBigM {
    pub(super) members: Vec<Linear>,
    pub(super) head: Linear,
    pub(super) m: BigMSide,
}

/// Conic Big-M of `||members|| <= head` for the indicator `binary`, with
/// `M >= sup (||members|| - head)` over the bounder's box.
#[expect(clippy::too_many_arguments, reason = "shared M precedence inputs")]
pub(super) fn conic_big_m(
    bounder: &Bounder<'_>,
    members: &[Linear],
    head: &SocHead<Linear>,
    name: &SmolStr,
    boolean: &BooleanRecord,
    options: &GdpReformulationOptions,
    methods: &FxHashMap<DisjunctionId, GdpMethod>,
    explicit: Option<f64>,
    slots: &mut FxHashMap<VarId, usize>,
) -> Result<ConicBigM, GdpError> {
    let (mut members, mut head) = standard_cone(members, head);

    // We merge terms like `u - 2 v` with `u = v` so cancellation tightens M.
    for component in members.iter_mut().chain([&mut head]) {
        component.normalize(slots)?;
    }
    let interval = |linear: &Linear| {
        bounder
            .affine_box(linear.constant, &linear.terms)
            .map_err(|_| GdpError::InvalidExpression(name.clone()))
    };

    let radii = members
        .iter()
        .map(|member| interval(member).map(|b| b.lower.abs().max(b.upper.abs())))
        .collect::<Result<Vec<_>, _>>()?;
    let required = norm_upper(&radii) - interval(&head)?.lower;
    let required = if required.is_nan() { f64::INFINITY } else { required };

    let [_, m] = row_m(
        Bounds { lower: f64::NEG_INFINITY, upper: 0.0 },
        Bounds { lower: f64::NEG_INFINITY, upper: required },
        name,
        boolean,
        options,
        methods,
        BigMValues { lower: None, upper: explicit },
    )?;
    let m = m.expect("a finite upper side has an M");

    let negated =
        Linear { constant: 0.0, terms: head.terms.iter().map(|&(v, c)| (v, -c)).collect() };
    let (body, bound) =
        checked_big_m_row(negated, boolean.binary, head.constant, m.value, name, BoundSide::Upper)?;
    let head =
        Linear { constant: bound, terms: body.terms.iter().map(|&(v, c)| (v, -c)).collect() };

    Ok(ConicBigM { members, head, m })
}

/// Domain validation, affine extraction and coefficient normalization are shared
/// by pure Big-M forests and Big-M stages inside mixed Hull hierarchies.
pub(super) struct BigMRowAnalysis {
    pub(super) bounds: Bounds,
    pub(super) affine: Linear,
    pub(super) residual: Vec<WeightedExpr>,
}

pub(super) fn analyze_big_m_affine(
    bounder: &Bounder<'_>,
    affine: &Linear,
    name: &SmolStr,
) -> Result<BigMRowAnalysis, GdpError> {
    let bounds = bounder
        .affine_box(affine.constant, &affine.terms)
        .map_err(|_| GdpError::InvalidExpression(name.clone()))?;

    Ok(BigMRowAnalysis { bounds, affine: affine.clone(), residual: Vec::new() })
}

pub(super) fn analyze_big_m_row(
    bounder: &mut Bounder<'_>,
    root: ExprId,
    name: &SmolStr,
    slots: &mut FxHashMap<VarId, usize>,
) -> Result<BigMRowAnalysis, GdpError> {
    let analysis = bounder.analyze(root).map_err(|error| match error {
        BoundError::Domain { operation, .. } => {
            GdpError::UnsafeDomain { constraint: name.clone(), operation }
        }
        BoundError::InvalidNumber => GdpError::InvalidExpression(name.clone()),
    })?;
    // Bounds and affine coefficients belong to the same parameter snapshot.
    let (terms, residual) = analysis
        .affine
        .map_or_else(|| split_linear(bounder.arena(), root), |terms| (terms, Vec::new()));
    let mut affine = Linear { constant: terms.constant, terms: terms.coeffs.into_owned() };
    affine.normalize(slots)?;
    Ok(BigMRowAnalysis { bounds: analysis.bounds, affine, residual })
}

impl PlanBuilder {
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "optional filtering preserves the existing Big-M engine in mixed forests"
    )]
    pub(super) fn plan_big_m(
        &mut self,
        model: &ModelCore,
        options: &GdpReformulationOptions,
        data: &GdpSnapshot,
        starts: GdpPendingStarts,
        methods: &FxHashMap<DisjunctionId, GdpMethod>,
        overrides: &Overrides,
        selected: Option<&FxHashSet<BooleanId>>,
    ) -> Result<(), GdpError> {
        let row_start = starts.rows;
        if row_start == data.rows.len() && starts.soc_constraints == data.soc_constraints.len() {
            return Ok(());
        }

        let vars = model.resolved_variables();
        let arena = model.arena();

        for row in &data.rows[row_start..] {
            self.dependencies(&arena, row.lhs);
        }
        for cone in &data.soc_constraints[starts.soc_constraints..] {
            for &root in cone.components() {
                self.dependencies(&arena, root);
            }
        }

        let mut bounder = Bounder::new(&arena, &vars);

        if options.bound_tightening {
            bounder.tighten_global(model.constraints().algebraic(), &self.locked_variables);
        }

        for &root in bounder.supporting_roots() {
            self.dependencies(&arena, root);
        }
        self.locked_constraints.extend(bounder.supporting_constraints());

        let scopes = parent_scopes(self, &bounder, data, options, methods, row_start);
        let mut local_bounder = scopes.as_ref().map(|scopes| bounder.scoped(scopes, None));
        let mut contexts = Vec::new();
        let mut coefficient_slots = FxHashMap::default();
        let mut indicator_slots = Vec::new();

        for (index, row) in data.rows.iter().enumerate().skip(row_start) {
            if selected.is_some_and(|s| !s.contains(&row.indicator)) {
                continue;
            }
            let source = DisjunctConstraintId(index.try_into().map_err(|_| GdpError::Capacity)?);
            let BigMRowAnalysis { bounds: body, affine: mut body_linear, residual } =
                analyze_big_m_row(&mut bounder, row.lhs, &row.name, &mut coefficient_slots)?;
            let body_source = (!residual.is_empty()).then_some(residual.as_slice());

            // Cancel the source constant against the bound before applying M.
            let boolean = &data.booleans[row.indicator.index()];
            let [lower_m, upper_m] = row_m(
                Bounds { lower: row.lower, upper: row.upper },
                body,
                &row.name,
                boolean,
                options,
                methods,
                overrides.rows.get(&source).copied().unwrap_or_default(),
            )?;

            contexts.clear();

            if hierarchical_method(options, methods, boolean)
                && let Some(local) = &mut local_bounder
            {
                estimate_contexts(
                    &mut contexts,
                    local,
                    data,
                    row,
                    body,
                    &body_linear,
                    !residual.is_empty(),
                );
            }

            let hierarchical_m = hierarchical_terms(
                row.indicator,
                &contexts,
                row.lower,
                row.upper,
                lower_m,
                upper_m,
            );
            let body_constant = std::mem::take(&mut body_linear.constant);
            let mut constraints = Vec::new();

            for (side, amount, bound) in [
                (BoundSide::Lower, lower_m, row.lower - body_constant),
                (BoundSide::Upper, upper_m, row.upper - body_constant),
            ] {
                let Some(amount) = amount else { continue };

                let affine = if side == BoundSide::Lower && upper_m.is_some() {
                    body_linear.clone()
                } else {
                    std::mem::take(&mut body_linear)
                };

                let (affine, bound) = if hierarchical_m.is_empty() {
                    let shift = if side == BoundSide::Lower { -amount.value } else { amount.value };
                    checked_big_m_row(affine, boolean.binary, bound, shift, &row.name, side)?
                } else {
                    checked_hierarchical_row(
                        affine,
                        bound,
                        &hierarchical_m,
                        data,
                        (&row.name, side),
                        &mut indicator_slots,
                    )?
                };

                let (lower, upper) = if side == BoundSide::Lower {
                    (bound, f64::INFINITY)
                } else {
                    (f64::NEG_INFINITY, bound)
                };

                constraints.push(self.numeric_row(model, body_source, affine, lower, upper)?);
            }

            self.report.rows.push(GdpRowArtifacts {
                source,
                constraints: constraints
                    .into_iter()
                    .map(|id| oximo_core::GeneratedConstraintId::from_raw(id).into())
                    .collect(),
                lower_m,
                upper_m,
                hierarchical_m,
            });
        }

        for (index, cone) in data.soc_constraints.iter().enumerate().skip(starts.soc_constraints) {
            if selected.is_some_and(|s| !s.contains(&cone.indicator)) {
                continue;
            }
            let source = DisjunctSocConstraintId(index.try_into().map_err(|_| GdpError::Capacity)?);
            let mut affine = |root: ExprId| {
                let terms = extract_linear(&arena, root)
                    .ok_or_else(|| GdpError::InvalidExpression(cone.name.clone()))?;
                let mut linear =
                    Linear { constant: terms.constant, terms: terms.coeffs.into_owned() };
                linear.normalize(&mut coefficient_slots)?;
                Ok::<_, GdpError>(linear)
            };
            let members =
                cone.terms().iter().map(|&root| affine(root)).collect::<Result<Vec<_>, _>>()?;
            let head = cone.head().try_map(&mut affine)?;
            let relaxed = conic_big_m(
                &bounder,
                &members,
                &head,
                &cone.name,
                &data.booleans[cone.indicator.index()],
                options,
                methods,
                overrides.cones.get(&source).copied(),
                &mut coefficient_slots,
            )?;
            let (constraints, head_copies) =
                self.cone_constraints(model, relaxed.members, SocHead::Standard(relaxed.head))?;

            self.report.soc_constraints.push(GdpSocArtifacts {
                source,
                constraints,
                upper_m: Some(relaxed.m),
                head_copies,
            });
        }

        Ok(())
    }

    pub(super) fn plan_disjunctions(
        &mut self,
        model: &ModelCore,
        data: &GdpSnapshot,
        disjunction_start: usize,
    ) -> Result<(), GdpError> {
        for (i, d) in data.disjunctions.iter().enumerate().skip(disjunction_start) {
            let start = self.row_count();
            let parent = d.parent.map_or_else(
                || Linear::constant(1.0),
                |p| Linear::variable(data.booleans[p.index()].binary),
            );
            let mut sum = Linear::default();

            for b in &d.branches {
                let value = Linear::variable(data.booleans[b.index()].binary);
                sum = sum.add(value.clone());

                if d.parent.is_some() && d.kind == DisjunctionKind::AtLeastOne {
                    self.row(
                        model,
                        None,
                        value.add(parent.clone().scaled(-1.0)),
                        f64::NEG_INFINITY,
                        0.0,
                    )?;
                }
            }

            self.row(
                model,
                None,
                sum.add(parent.scaled(-1.0)),
                0.0,
                if d.kind == DisjunctionKind::ExactlyOne { 0.0 } else { f64::INFINITY },
            )?;
            let ids = self.row_ids(start)?;
            self.report.disjunctions.push(GdpDisjunctionArtifacts {
                source: DisjunctionId(u32::try_from(i).map_err(|_| GdpError::Capacity)?),
                constraints: ids
                    .into_iter()
                    .map(oximo_core::GeneratedConstraintId::from_raw)
                    .collect(),
                method: GdpMethodKind::BigM,
            });
        }

        Ok(())
    }
}

/// An upper bound on `||radii||`, scaled by the largest radius so the squares
/// cannot overflow.
fn norm_upper(radii: &[f64]) -> f64 {
    let scale = radii.iter().copied().fold(0.0_f64, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }

    let mut squares = 0.0_f64;
    for &radius in radii.iter().filter(|&&r| r > 0.0) {
        let ratio = radius / scale;

        // The extra ulp covers ratios whose square underflows.
        squares = (squares + ratio * ratio).next_up();
    }
    round_up(round_up(squares.sqrt()) * scale)
}

fn round_up(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 { value.next_up() } else { value }
}
