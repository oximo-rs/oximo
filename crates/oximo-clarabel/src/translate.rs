//! Translate an oximo [`Model`] into Clarabel's conic form
//! `min 0.5 x'Px + q'x  s.t.  Ax + s = b, s in K` and read the result back.
//!
//! Row layout:
//! 1. `ZeroCone`: equality constraints, then fixed variables (`lb == ub`).
//! 2. `NonnegativeCone`: `<=` rows as `(+a, ub)`, `>=` rows as `(-a, -lb)`,
//!    two-sided ranges as both, then finite variable bounds.
//! 3. One `SecondOrderCone` block per cone constraint, explicit
//!    [`SocConstraint`]s first, then SOC-shaped quadratic constraints detected
//!    by shared prepared lowering in constraint order. Each block is
//!    `s0 = bound(x), s_i = term_i(x)` via `A` rows holding the negated
//!    affine coefficients.
//!
//! A `Maximize` objective negates `P`/`q` on the way in and the objective
//! value and scalar row duals on the way out. Scalar duals follow the LP
//! convention `gradient = A' y` of the problem as posed. PSD cone multipliers
//! retain their cone sign for either objective sense and use separate block
//! readback metadata. SOC blocks and variable-bound rows carry no
//! [`ConstraintId`]. Reduced costs are not reported.

use oximo_solver::SolutionValues;
// TODO: Add convex-QCP-to-SOC reformulation?

use oximo_core::PsdConstraintId;
use oximo_solver::prepare::{AffineTerms, LoweringContext, PreparedExpressions};
#[cfg(feature = "sdp")]
use oximo_solver::psd::svec_coordinates;
use oximo_solver::psd::{PsdTriangleOrder, unpack_svec};
use oximo_solver::reconstruct::{DualProjection, ObjectiveTransform, finalize_result};

use std::time::{Duration, Instant};

use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver, SolverStatus, SupportedConeT};
use oximo_core::{
    ConstraintId, Model, ObjectiveSense, ResolvedVariable, Sense, SocConstraintId, SocForm,
    var_name,
};
use oximo_expr::{ExprArena, ExprId, ExprNode, LinearTerms, describe_nonlinear_term};
use oximo_solver::{
    DualStatus, PrimalStatus, SolutionPoint, SolverError, SolverResult, TerminationStatus,
};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::{ClarabelDirectSolve, ClarabelOptions};

const PAR_ROW_THRESHOLD: usize = 256;

/// The linear-or-conic view of one algebraic constraint.
#[derive(Debug)]
enum Row<'a> {
    Lin(AffineTerms<'a>),
    Soc(SocForm),
}

/// `(row, col, value)` sparse-matrix entries.
type Triplets = Vec<(usize, usize, f64)>;

/// Accumulates the Clarabel `A` rows (as [`Triplets`]), the `b` vector, and the
/// per-row dual mapping while constraints and bounds are lowered into cone rows.
#[derive(Default)]
struct Rows {
    a_trip: Triplets,
    b: Vec<f64>,
    row_duals: Vec<Option<DualProjection<ConstraintId>>>,
}

impl Rows {
    fn with_capacity(rows: usize, nonzeros: usize) -> Self {
        Self {
            a_trip: Vec::with_capacity(nonzeros),
            b: Vec::with_capacity(rows),
            row_duals: Vec::with_capacity(rows),
        }
    }

    /// Append one `A` row `scale * t.coeffs` with right-hand side `rhs`, carrying
    /// no dual. The caller attaches one with `set_last_dual` when the row maps
    /// back to a constraint.
    fn push(&mut self, t: &LinearTerms<'_>, scale: f64, rhs: f64) {
        let row = self.b.len();
        for &(var, coef) in t.coeffs.iter() {
            self.a_trip.push((row, var.index(), scale * coef));
        }
        self.b.push(rhs);
        self.row_duals.push(None);
    }

    /// Append a single-entry row `scale * x_col = rhs` (a fixed variable or a
    /// finite bound), carrying no dual.
    fn push_bound(&mut self, col: usize, scale: f64, rhs: f64) {
        let row = self.b.len();
        self.a_trip.push((row, col, scale));
        self.b.push(rhs);
        self.row_duals.push(None);
    }

    /// Attach a dual mapping to the row just pushed.
    fn set_last_dual(&mut self, id: ConstraintId, scale: f64) {
        *self.row_duals.last_mut().unwrap() = Some(DualProjection { source: id, scale });
    }
}

/// Readback metadata, turn a solved [`DefaultSolver`] back into a
/// generic [`SolverResult`].
pub(crate) struct Meta {
    num_variables: usize,
    /// `-1.0` for a maximize objective (Clarabel always minimizes), else `1.0`.
    sign: f64,
    /// Folded objective constant, added back after solving.
    obj_constant: f64,
    /// Per `A`-row dual mapping: `Some((constraint, scale))`, or `None` for
    /// bound/cone rows that carry no [`ConstraintId`].
    row_duals: Vec<Option<DualProjection<ConstraintId>>>,
    /// Row index of each SOC block's `s0` entry.
    soc_block_starts: Vec<usize>,
    /// The leading SOC blocks, one per active explicit cone (duals reported).
    explicit_socs: Vec<ExplicitSocBlock>,
    psd_blocks: Vec<(PsdConstraintId, usize, usize)>,
    parameters: oximo_solver::ParameterSnapshot,
}

/// One explicit cone's Clarabel block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExplicitSocBlock {
    id: SocConstraintId,
    /// Block size, equal to the source cone's dimension.
    size: usize,
    kind: oximo_core::SocKind,
}

/// A translated Clarabel problem, conic data plus the [`Meta`] to read its
/// solution back. The persistent handle keeps the last one to test whether an
/// in-place [`DefaultSolver::update_data`] is possible.
pub(crate) struct Problem {
    pub(crate) p_mat: CscMatrix<f64>,
    pub(crate) q: Vec<f64>,
    pub(crate) a_mat: CscMatrix<f64>,
    pub(crate) b: Vec<f64>,
    pub(crate) cones: Vec<SupportedConeT<f64>>,
    pub(crate) meta: Meta,
    slots: Option<UpdateSlots>,
    bound_layout: Vec<(bool, bool, bool)>,
    detected_layout: FxHashMap<ConstraintId, (usize, usize)>,
}

#[derive(Default)]
struct UpdateSlots {
    algebraic: Vec<Vec<(usize, f64)>>,
    bounds: Vec<Vec<(usize, f64)>>,
    bound_layout: Vec<(bool, bool, bool)>,
    detected: FxHashMap<ConstraintId, (usize, usize)>,
    matrix_rows: Vec<Vec<(usize, usize)>>,
}

#[derive(Default)]
pub(crate) struct NumericUpdate {
    pub p: (Vec<usize>, Vec<f64>),
    pub q: (Vec<usize>, Vec<f64>),
    pub a: (Vec<usize>, Vec<f64>),
    pub b: (Vec<usize>, Vec<f64>),
}

fn replace_value(
    buffer: &mut [f64],
    updates: &mut (Vec<usize>, Vec<f64>),
    slot: usize,
    value: f64,
) {
    if buffer[slot].to_bits() != value.to_bits() {
        buffer[slot] = value;
        updates.0.push(slot);
        updates.1.push(value);
    }
}

fn bound_layout(v: &ResolvedVariable) -> (bool, bool, bool) {
    (v.lb.is_finite(), v.ub.is_finite(), v.lb.is_finite() && v.lb.total_cmp(&v.ub).is_eq())
}

fn update_slots(
    prepared: &LoweringContext<'_>,
    a: &CscMatrix<f64>,
    duals: &[Option<DualProjection<ConstraintId>>],
    layouts: Vec<(bool, bool, bool)>,
    detected: FxHashMap<ConstraintId, (usize, usize)>,
) -> UpdateSlots {
    let constraints = prepared.constraints().algebraic();
    let mut slots = UpdateSlots {
        algebraic: vec![Vec::new(); constraints.len()],
        bounds: vec![Vec::new(); layouts.len()],
        bound_layout: layouts,
        detected,
        matrix_rows: vec![Vec::new(); a.m],
    };
    for (row, projection) in duals.iter().enumerate() {
        if let Some(p) = projection {
            slots.algebraic[p.source.index()].push((row, -p.scale));
        }
    }
    let equalities = duals
        .iter()
        .flatten()
        .filter(|p| matches!(constraints[p.source.index()].as_single(), Some((Sense::Eq, _))))
        .count();
    let mut cursor = equalities;
    for (index, layout) in slots.bound_layout.iter().enumerate() {
        if layout.2 {
            slots.bounds[index].push((cursor, 1.0));
            cursor += 1;
        }
    }
    cursor += duals.iter().filter(|p| p.is_some()).count() - equalities;
    for (index, layout) in slots.bound_layout.iter().enumerate() {
        if layout.2 {
            continue;
        }
        if layout.1 {
            slots.bounds[index].push((cursor, 1.0));
            cursor += 1;
        }
        if layout.0 {
            slots.bounds[index].push((cursor, -1.0));
            cursor += 1;
        }
    }
    for col in 0..a.n {
        for slot in a.colptr[col]..a.colptr[col + 1] {
            slots.matrix_rows[a.rowval[slot]].push((col, slot));
        }
    }
    slots
}

impl Problem {
    /// Update only the numeric slots belonging to dirty source entities.
    #[expect(clippy::too_many_lines, reason = "one numeric update case per native source kind")]
    pub(crate) fn refresh(
        &mut self,
        prepared: &LoweringContext<'_>,
        change: &oximo_solver::resident::PreparationChange,
    ) -> Result<Option<NumericUpdate>, SolverError> {
        use oximo_core::ParameterTarget;
        use oximo_solver::resident::PreparationChange;
        if matches!(change, PreparationChange::Full) {
            return Ok(None);
        }
        let mut delta = NumericUpdate::default();
        if let PreparationChange::Selected(targets) = change {
            if self.slots.is_none()
                && targets.iter().any(|t| !matches!(t, ParameterTarget::Objective))
            {
                self.slots = Some(update_slots(
                    prepared,
                    &self.a_mat,
                    &self.meta.row_duals,
                    std::mem::take(&mut self.bound_layout),
                    std::mem::take(&mut self.detected_layout),
                ));
            }
            for target in targets {
                match target {
                    ParameterTarget::Objective => {
                        let (sign, triplets, q, constant) = objective_data(prepared, self.q.len())?;
                        let p = csc_from_triplets(self.q.len(), self.q.len(), triplets);
                        if p.colptr != self.p_mat.colptr || p.rowval != self.p_mat.rowval {
                            return Ok(None);
                        }
                        for (i, &v) in p.nzval.iter().enumerate() {
                            replace_value(&mut self.p_mat.nzval, &mut delta.p, i, v);
                        }
                        for (i, &v) in q.iter().enumerate() {
                            replace_value(&mut self.q, &mut delta.q, i, v);
                        }
                        self.meta.sign = sign;
                        self.meta.obj_constant = constant;
                    }
                    ParameterTarget::VariableBound(id) => {
                        let slots = self.slots.as_ref().expect("persistent slots");
                        let v = &prepared.variables()[id.index()];

                        // Detected cones may rely on bound signs for normalization.
                        if slots.bound_layout[id.index()] != bound_layout(v)
                            || !slots.detected.is_empty()
                        {
                            return Ok(None);
                        }
                        for &(row, scale) in &slots.bounds[id.index()] {
                            let rhs =
                                if bound_layout(v).2 || scale < 0.0 { scale * v.lb } else { v.ub };
                            replace_value(&mut self.b, &mut delta.b, row, rhs);
                        }
                    }
                    ParameterTarget::Algebraic(id) => {
                        let row = &prepared.constraints().algebraic()[id.index()];
                        let detected = self
                            .slots
                            .as_ref()
                            .expect("persistent slots")
                            .detected
                            .get(id)
                            .copied();
                        if let Some((start, size)) = detected {
                            let Some(form) = prepared.detected_soc(row) else {
                                return Ok(None);
                            };
                            let form = form.into_standard();
                            if !self.refresh_cone(start, size, &form, &mut delta) {
                                return Ok(None);
                            }
                        } else {
                            let Some(terms) = prepared.linear(row.lhs) else {
                                return Ok(None);
                            };
                            let native = self.slots.as_ref().expect("persistent slots").algebraic
                                [id.index()]
                            .clone();
                            for (slot, scale) in native {
                                let rhs = if scale < 0.0 {
                                    -row.lower + terms.constant
                                } else {
                                    row.upper - terms.constant
                                };
                                if !self.refresh_row(slot, &terms, scale, rhs, &mut delta) {
                                    return Ok(None);
                                }
                            }
                        }
                    }
                    ParameterTarget::SecondOrderCone(id) => {
                        if !prepared.constraints().second_order_cones()[id.index()].active {
                            continue;
                        }
                        let Some(block) =
                            self.meta.explicit_socs.iter().position(|source| source.id == *id)
                        else {
                            return Ok(None);
                        };
                        let form = prepared
                            .explicit_soc(&prepared.constraints().second_order_cones()[id.index()])?
                            .into_standard();
                        let start = self.meta.soc_block_starts[block];
                        let size = self.meta.explicit_socs[block].size;
                        if !self.refresh_cone(start, size, &form, &mut delta) {
                            return Ok(None);
                        }
                    }
                    ParameterTarget::PositiveSemidefinite(id) => {
                        if !prepared.constraints().positive_semidefinite()[id.index()].active {
                            continue;
                        }
                        let Some(&(_, start, side)) =
                            self.meta.psd_blocks.iter().find(|(source, _, _)| source == id)
                        else {
                            return Ok(None);
                        };
                        let matrix = prepared.explicit_psd(
                            &prepared.constraints().positive_semidefinite()[id.index()],
                        )?;
                        if matrix.side_dimension() != side {
                            return Ok(None);
                        }

                        // Upper-column svec uses sqrt(2) on off-diagonal entries.
                        let mut k = 0;
                        for col in 0..side {
                            for row in 0..=col {
                                let scale = if row == col { 1.0 } else { 2.0_f64.sqrt() };
                                let entry = &matrix.upper_triangle()[k];
                                if !self.refresh_row(
                                    start + k,
                                    entry,
                                    -scale,
                                    scale * entry.constant,
                                    &mut delta,
                                ) {
                                    return Ok(None);
                                }
                                k += 1;
                            }
                        }
                    }
                    _ => return Ok(None),
                }
            }
        }
        self.meta.parameters = prepared.arena().parameter_snapshot();
        Ok(Some(delta))
    }

    fn refresh_cone(
        &mut self,
        start: usize,
        size: usize,
        form: &SocForm,
        delta: &mut NumericUpdate,
    ) -> bool {
        debug_assert!(!form.head.is_rotated(), "Clarabel cones are in standard form");
        if size != form.dimension() {
            return false;
        }
        for (i, terms) in form.components().enumerate() {
            if !self.refresh_row(start + i, terms, -1.0, terms.constant, delta) {
                return false;
            }
        }
        true
    }

    fn refresh_row(
        &mut self,
        row: usize,
        terms: &LinearTerms<'_>,
        scale: f64,
        rhs: f64,
        delta: &mut NumericUpdate,
    ) -> bool {
        let slots = &self.slots.as_ref().expect("persistent slots").matrix_rows[row];
        let mut desired =
            terms.coeffs.iter().map(|(v, c)| (v.index(), scale * c)).collect::<Vec<_>>();
        desired.sort_unstable_by_key(|(col, _)| *col);
        // Extraction canonicalizes duplicate variable coefficients,
        // so CSC support must remain identical.
        if slots.len() != desired.len()
            || slots.iter().zip(&desired).any(|((col, _), (other, _))| col != other)
        {
            return false;
        }
        for ((_, slot), (_, value)) in slots.iter().zip(desired) {
            replace_value(&mut self.a_mat.nzval, &mut delta.a, *slot, value);
        }
        replace_value(&mut self.b, &mut delta.b, row, rhs);
        true
    }

    /// True when `other` shares this problem's dimensions, cone layout, and
    /// `P`/`A` sparsity patterns.
    pub(crate) fn same_structure(&self, other: &Problem) -> bool {
        self.q.len() == other.q.len()
            && self.b.len() == other.b.len()
            && self.cones == other.cones
            && self.p_mat.colptr == other.p_mat.colptr
            && self.p_mat.rowval == other.p_mat.rowval
            && self.a_mat.colptr == other.a_mat.colptr
            && self.a_mat.rowval == other.a_mat.rowval
    }
}

/// Translate `model` into a Clarabel problem, solve, and return the generic
/// [`SolverResult`].
///
/// # Errors
///
/// Returns [`SolverError::UnsupportedKind`] for anything but continuous
/// LP/QP/SOCP/SDP, [`SolverError::Backend`] for semicontinuous/semi-integer
/// domains or a Clarabel setup failure, and [`SolverError::Nonlinear`] if an
/// expression defeats extraction.
pub fn solve(model: &Model, opts: &ClarabelOptions) -> Result<SolverResult, SolverError> {
    let problem = check_and_build(model)?;
    let settings = build_settings(opts);
    let mut solver = DefaultSolver::new(
        &problem.p_mat,
        &problem.q,
        &problem.a_mat,
        &problem.b,
        &problem.cones,
        settings,
    )
    .map_err(|e| SolverError::Backend(format!("Clarabel setup: {e:?}")))?;
    let started = Instant::now();
    solver.solve();
    let elapsed = started.elapsed();
    Ok(read_result(&solver, &problem.meta, model, elapsed))
}

/// Check `model` against the Clarabel profile, then translate it into
/// Clarabel's conic form without solving.
///
/// # Errors
///
/// Returns [`SolverError::IncompatibleModel`] when the compatibility check
/// fails, the lowering-context error for a missing objective or unreformulated
/// GDP, [`SolverError::UnsupportedSos`] or [`SolverError::UnsupportedIndicator`]
/// for SOS or indicator constraints, [`SolverError::UnsupportedConstraint`] for
/// PSD constraints without the `sdp` feature, and otherwise the translation
/// errors of [`build_problem`].
///
/// # Panics
///
/// Panics if variable or constraint indices overflow `u32`.
fn check_and_build(model: &Model) -> Result<Problem, SolverError> {
    if model.ensure_objective_declared().is_err() || model.has_unreformulated_gdp() {
        crate::PROFILE.check_model(model).into_result()?;
    }

    let prepared = LoweringContext::new(model)?;
    crate::PROFILE.check_prepared(model, &prepared)?.into_result()?;

    if model.has_active_sos_constraints() {
        return Err(SolverError::UnsupportedSos);
    }
    if model.has_active_indicator_constraints() {
        return Err(SolverError::UnsupportedIndicator);
    }
    if model.has_active_psd_constraints() && !cfg!(feature = "sdp") {
        return Err(SolverError::UnsupportedConstraint(
            "PSD (enable a clarabel-sdp BLAS provider feature)",
        ));
    }

    build_problem_prepared_with(model, &prepared, None, false)
}

/// Translate `model` into Clarabel's conic form without solving or checking
/// solver compatibility.
///
/// # Errors
///
/// Returns [`SolverError::UnsupportedSos`] or
/// [`SolverError::UnsupportedIndicator`] for SOS or indicator constraints,
/// [`SolverError::UnsupportedConstraint`] for PSD constraints without the `sdp`
/// feature, [`SolverError::UnsupportedKind`] for anything but continuous
/// LP/QP/SOCP/SDP, [`SolverError::Backend`] for a semicontinuous/semi-integer
/// domain or an out-of-arena SOC member, and [`SolverError::Nonlinear`] if an
/// expression defeats extraction.
///
/// # Panics
///
/// Panics if variable or constraint indices overflow `u32`.
#[cfg(any(test, feature = "benchmark-support"))]
pub(crate) fn build_problem(model: &Model) -> Result<Problem, SolverError> {
    if model.has_active_sos_constraints() {
        return Err(SolverError::UnsupportedSos);
    }
    if model.has_active_indicator_constraints() {
        return Err(SolverError::UnsupportedIndicator);
    }
    build_problem_with(model, None)
}

#[cfg(any(test, feature = "benchmark-support"))]
fn build_problem_with(model: &Model, parallel: Option<bool>) -> Result<Problem, SolverError> {
    if model.has_active_psd_constraints() && !cfg!(feature = "sdp") {
        return Err(SolverError::UnsupportedConstraint(
            "PSD (enable a clarabel-sdp BLAS provider feature)",
        ));
    }
    let prepared = LoweringContext::new(model)?;
    build_problem_prepared_with(model, &prepared, parallel, false)
}

pub(crate) fn build_problem_prepared(
    model: &Model,
    prepared: &LoweringContext<'_>,
) -> Result<Problem, SolverError> {
    if model.has_active_sos_constraints() {
        return Err(SolverError::UnsupportedSos);
    }
    if model.has_active_indicator_constraints() {
        return Err(SolverError::UnsupportedIndicator);
    }
    if model.has_active_psd_constraints() && !cfg!(feature = "sdp") {
        return Err(SolverError::UnsupportedConstraint(
            "PSD (enable a clarabel-sdp BLAS provider feature)",
        ));
    }
    build_problem_prepared_with(model, prepared, None, true)
}

#[expect(clippy::too_many_lines)]
fn build_problem_prepared_with(
    _model: &Model,
    prepared: &LoweringContext<'_>,
    parallel: Option<bool>,
    retain_slots: bool,
) -> Result<Problem, SolverError> {
    let kind = prepared.kind();
    if !crate::supported(kind) {
        return Err(SolverError::UnsupportedKind(kind));
    }
    let vars = prepared.variables();
    reject_semi_domains(vars)?;
    let n = vars.len();

    let (sign, p_trip, q, obj_constant) = objective_data(prepared, n)?;
    let rows = classify_rows(prepared, parallel)?;
    let socs = prepared.constraints().second_order_cones();
    let direct = parallel.is_none().then(|| direct_soc_capacity(prepared.arena(), socs)).flatten();
    let explicit_forms =
        if direct.is_some() { Vec::new() } else { explicit_soc_forms(prepared, socs, parallel)? };
    let (mut row_capacity, mut nonzero_capacity, mut soc_capacity) =
        translation_capacities(prepared, &rows, &explicit_forms);
    if let Some((row_count, nonzeros, cones)) = direct {
        row_capacity += row_count;
        nonzero_capacity += nonzeros;
        soc_capacity += cones;
    }

    let acc = Rows::with_capacity(row_capacity, nonzero_capacity);
    let (mut acc, m_zero, m_nonneg) = linear_rows(prepared, &rows, acc);
    let (soc_sizes, soc_block_starts, n_explicit) = soc_blocks(
        &rows,
        &explicit_forms,
        &mut acc,
        soc_capacity,
        direct.map(|_| (prepared.arena(), socs)),
    );

    #[cfg_attr(not(feature = "sdp"), allow(unused_mut))]
    let mut cones = build_cones(m_zero, m_nonneg, &soc_sizes);
    #[cfg_attr(not(feature = "sdp"), allow(unused_mut))]
    let mut psd_blocks = Vec::new();
    #[cfg(feature = "sdp")]
    for (index, constraint) in
        prepared.constraints().positive_semidefinite().iter().enumerate().filter(|(_, c)| c.active)
    {
        let matrix = prepared.explicit_psd(constraint)?;
        let n = matrix.side_dimension();
        psd_blocks.push((
            PsdConstraintId(u32::try_from(index).expect("PSD count overflow")),
            acc.b.len(),
            n,
        ));
        for (k, scale) in svec_coordinates(n, PsdTriangleOrder::UpperColumn) {
            let entry = &matrix.upper_triangle()[k];
            acc.push(entry, -scale, scale * entry.constant);
        }
        cones.push(SupportedConeT::PSDTriangleConeT(n));
    }

    let Rows { a_trip, b, row_duals } = acc;
    let m = b.len();
    let a_mat = csc_from_triplets(m, n, a_trip);
    let p_mat = csc_from_triplets(n, n, p_trip);
    let mut detected_layout = FxHashMap::default();
    if retain_slots {
        let mut block = n_explicit;
        for (index, row) in rows.iter().enumerate() {
            if let Row::Soc(form) = row {
                detected_layout.insert(
                    ConstraintId(u32::try_from(index).expect("row ID")),
                    (soc_block_starts[block], form.dimension()),
                );
                block += 1;
            }
        }
    }
    let explicit_socs: Vec<ExplicitSocBlock> = socs
        .iter()
        .enumerate()
        .filter(|(_, c)| c.active)
        .map(|(i, c)| ExplicitSocBlock {
            id: SocConstraintId(u32::try_from(i).expect("SOC count overflow")),
            size: c.dimension(),
            kind: c.kind(),
        })
        .collect();
    debug_assert_eq!(explicit_socs.len(), n_explicit);
    let problem = Problem {
        p_mat,
        q,
        a_mat,
        b,
        cones,
        slots: None,
        bound_layout: if retain_slots {
            prepared.variables().iter().map(bound_layout).collect()
        } else {
            Vec::new()
        },
        detected_layout,
        meta: Meta {
            num_variables: n,
            sign,
            obj_constant,
            row_duals,
            soc_block_starts,
            explicit_socs,
            psd_blocks,
            parameters: prepared.arena().parameter_snapshot(),
        },
    };
    Ok(problem)
}

/// The objective in Clarabel form: `sign` (`-1` maximize, else `+1`. It negates
/// `P`/`q` so a maximize is posed as a minimize.), the upper-triangular `P`
/// triplets, the `q` vector, and the folded constant.
///
/// `extract_quadratic` supplies polynomial coefficients. Clarabel uses
/// `0.5*x'P*x`, so diagonal entries are doubled at this boundary and
/// lower-triangle pairs are transposed to the upper triangle.
fn objective_data(
    prepared: &LoweringContext<'_>,
    n: usize,
) -> Result<(f64, Triplets, Vec<f64>, f64), SolverError> {
    let objective = prepared.objective();
    let sign = match objective.as_ref().map(|o| o.sense) {
        Some(ObjectiveSense::Maximize) => -1.0,
        _ => 1.0,
    };
    let Some(obj) = objective.as_ref() else {
        return Ok((sign, Triplets::new(), vec![0.0; n], 0.0));
    };
    let quad = prepared.require_quadratic(obj.expr, || "the objective".into())?;
    let mut q = vec![0.0; n];
    for &(var, coef) in quad.linear() {
        q[var.index()] += sign * coef;
    }
    let p_trip = quad
        .checked_hessian_entries()
        .map(|entry| entry.map(|(row, col, h)| (col.index(), row.index(), sign * h)))
        .collect::<Result<_, _>>()?;
    Ok((sign, p_trip, q, quad.constant()))
}

/// Classify every algebraic constraint as linear or SOC. The kind gate
/// guarantees a quadratic constraint detects as SOC, so a miss here is a
/// genuine nonlinear.
#[cfg(any(test, feature = "benchmark-support"))]
fn classify_rows_with(model: &Model, parallel: Option<bool>) -> Result<usize, SolverError> {
    let prepared = LoweringContext::new(model)?;
    classify_rows(&prepared, parallel).map(|rows| rows.len())
}

fn classify_rows<'a>(
    prepared: &'a LoweringContext<'_>,
    parallel: Option<bool>,
) -> Result<Vec<Row<'a>>, SolverError> {
    let arena = prepared.arena();
    let vars = prepared.variables();
    let model_constraints = prepared.constraints();
    let constraints = model_constraints.algebraic();
    let arena_ref = arena;
    let vars_ref = vars;
    let expressions: &PreparedExpressions = prepared;
    let classify_non_linear = |c: &oximo_core::AlgebraicConstraint| {
        expressions.detected_soc(vars_ref, c).map(|form| Row::Soc(form.into_standard())).ok_or_else(
            || SolverError::Nonlinear {
                location: format!("constraint {:?}", c.name),
                term: describe_nonlinear_term(arena_ref, c.lhs, &|v| var_name(vars_ref, v))
                    .unwrap_or_else(|| "<nonlinear>".into()),
            },
        )
    };

    // Preserve the very cheap LP fast path by extracting affine rows serially
    // and then fan out only a large set of quadratic/SOC candidates.
    // This means LP rows never take the Rayon path.
    let mut rows: Vec<Option<Row<'_>>> = (0..constraints.len()).map(|_| None).collect();
    let mut pending = Vec::new();

    for (index, constraint) in constraints.iter().enumerate() {
        match prepared.linear(constraint.lhs) {
            Some(terms) => rows[index] = Some(Row::Lin(terms)),
            None => pending.push((index, constraint)),
        }
    }
    let use_parallel =
        parallel.unwrap_or(pending.len() >= PAR_ROW_THRESHOLD && rayon::current_num_threads() > 1);
    if use_parallel {
        let detected: Vec<Result<Row<'_>, SolverError>> =
            pending.par_iter().map(|(_, c)| classify_non_linear(c)).collect();
        for ((index, _), result) in pending.into_iter().zip(detected) {
            rows[index] = Some(result?);
        }
    } else {
        for (index, constraint) in pending {
            rows[index] = Some(classify_non_linear(constraint)?);
        }
    }
    Ok(rows.into_iter().map(Option::unwrap).collect())
}

/// Exact capacities for the final Clarabel row vectors and SOC metadata.
fn translation_capacities(
    prepared: &LoweringContext<'_>,
    rows: &[Row<'_>],
    explicit_forms: &[SocForm],
) -> (usize, usize, usize) {
    let vars = prepared.variables();
    let model_constraints = prepared.constraints();
    let constraints = model_constraints.algebraic();
    let is_fixed = |v: &ResolvedVariable| v.lb.is_finite() && v.lb.total_cmp(&v.ub).is_eq();
    let mut row_count = 0;
    let mut nonzero_count = 0;

    for (constraint, row) in constraints.iter().zip(rows) {
        let Row::Lin(terms) = row else { continue };
        let multiplicity =
            usize::from(constraint.as_single().is_some()) + usize::from(constraint.is_range());
        row_count += multiplicity;
        nonzero_count += multiplicity * terms.coeffs.len();
    }
    for var in vars {
        let multiplicity = if is_fixed(var) {
            1
        } else {
            usize::from(var.ub.is_finite()) + usize::from(var.lb.is_finite())
        };
        row_count += multiplicity;
        nonzero_count += multiplicity;
    }

    let detected_forms = rows.iter().filter_map(|row| match row {
        Row::Soc(form) => Some(form),
        Row::Lin(_) => None,
    });
    let mut soc_count = 0;
    for form in explicit_forms.iter().chain(detected_forms) {
        soc_count += 1;
        row_count += form.dimension();
        nonzero_count += form.components().map(|term| term.coeffs.len()).sum::<usize>();
    }
    (row_count, nonzero_count, soc_count)
}

/// Lower the linear constraints and variable bounds into cone rows: the
/// `ZeroCone` block (equalities, then fixed variables) followed by the
/// `NonnegativeCone` block (inequalities/ranges, then finite bounds). Returns
/// the accumulated [`Rows`] and the two block sizes.
fn linear_rows(
    prepared: &LoweringContext<'_>,
    rows: &[Row<'_>],
    mut acc: Rows,
) -> (Rows, usize, usize) {
    let vars = prepared.variables();
    let model_constraints = prepared.constraints();
    let constraints = model_constraints.algebraic();
    let is_fixed = |v: &ResolvedVariable| v.lb.is_finite() && v.lb.total_cmp(&v.ub).is_eq();
    // ZeroCone rows: equalities, then fixed variables.
    for (i, (con, row)) in constraints.iter().zip(rows).enumerate() {
        if let Row::Lin(lt) = row
            && let Some((Sense::Eq, rhs)) = con.as_single()
        {
            let id = ConstraintId(u32::try_from(i).expect("constraint count overflow"));
            acc.push(lt, 1.0, rhs - lt.constant);
            acc.set_last_dual(id, -1.0);
        }
    }
    for var in vars.iter().filter(|&v| is_fixed(v)) {
        acc.push_bound(var.id.index(), 1.0, var.lb);
    }
    let m_zero = acc.b.len();

    // NonnegativeCone rows: inequalities and ranges, then variable bounds.
    for (i, (con, row)) in constraints.iter().zip(rows).enumerate() {
        let Row::Lin(lt) = row else { continue };
        let id = ConstraintId(u32::try_from(i).expect("constraint count overflow"));
        match con.as_single() {
            Some((Sense::Le, rhs)) => {
                acc.push(lt, 1.0, rhs - lt.constant);
                acc.set_last_dual(id, -1.0);
            }
            Some((Sense::Ge, rhs)) => {
                acc.push(lt, -1.0, -(rhs - lt.constant));
                acc.set_last_dual(id, 1.0);
            }
            None if con.is_range() => {
                acc.push(lt, -1.0, -(con.lower - lt.constant));
                acc.set_last_dual(id, 1.0);
                acc.push(lt, 1.0, con.upper - lt.constant);
                acc.set_last_dual(id, -1.0);
            }
            Some((Sense::Eq, _)) | None => {}
        }
    }
    for var in vars.iter().filter(|&v| !is_fixed(v)) {
        if var.ub.is_finite() {
            acc.push_bound(var.id.index(), 1.0, var.ub);
        }
        if var.lb.is_finite() {
            acc.push_bound(var.id.index(), -1.0, -var.lb);
        }
    }
    let m_nonneg = acc.b.len() - m_zero;

    (acc, m_zero, m_nonneg)
}

/// Append the second-order-cone blocks (explicit cones first, then detected
/// ones) to `acc`. Returns each block's size, the row index of each block's
/// `s0` entry, and how many leading blocks are explicit cones.
///
/// Only explicit cones' duals are reported: their bound multiplier `z0` maps
/// back to the constraint, whereas `SocForm` normalizes away a detected cone's
/// original quadratic scaling, so its `z0` cannot be mapped back.
fn soc_blocks(
    rows: &[Row<'_>],
    explicit_forms: &[SocForm],
    acc: &mut Rows,
    soc_capacity: usize,
    direct: Option<(&ExprArena, &[oximo_core::SocConstraint])>,
) -> (Vec<usize>, Vec<usize>, usize) {
    let detected_forms = rows.iter().filter_map(|r| match r {
        Row::Soc(f) => Some(f),
        Row::Lin(_) => None,
    });

    let mut n_explicit = explicit_forms.len();
    let mut soc_sizes: Vec<usize> = Vec::with_capacity(soc_capacity);
    let mut soc_block_starts: Vec<usize> = Vec::with_capacity(soc_capacity);

    if let Some((arena, socs)) = direct {
        for soc in socs.iter().filter(|soc| soc.active) {
            soc_block_starts.push(acc.b.len());
            match soc.head() {
                oximo_core::SocHead::Standard(t) => push_direct_soc_row(acc, arena, t),
                oximo_core::SocHead::Rotated(u, v) => {
                    // Exact standard rewrite `[(u+v)/sqrt2, (u-v)/sqrt2, w...]`.
                    let (sum, diff) = oximo_core::rotate_heads(
                        &direct_soc_terms(arena, u),
                        &direct_soc_terms(arena, v),
                    );
                    acc.push(&sum, -1.0, sum.constant);
                    acc.push(&diff, -1.0, diff.constant);
                }
            }
            for &root in soc.terms() {
                push_direct_soc_row(acc, arena, root);
            }
            soc_sizes.push(soc.dimension());
            n_explicit += 1;
        }
    }

    for form in explicit_forms.iter().chain(detected_forms) {
        debug_assert!(!form.head.is_rotated(), "Clarabel cones are in standard form");
        soc_block_starts.push(acc.b.len());
        for row in form.components() {
            acc.push(row, -1.0, row.constant);
        }
        soc_sizes.push(form.dimension());
    }
    (soc_sizes, soc_block_starts, n_explicit)
}

/// Affine terms of a direct-storage SOC root (see [`direct_soc_capacity`]).
fn direct_soc_terms(arena: &ExprArena, root: ExprId) -> LinearTerms<'_> {
    match arena.get(root) {
        ExprNode::Var(variable) => LinearTerms::owned(vec![(*variable, 1.0)], 0.0),
        ExprNode::Linear { coeffs, constant } => LinearTerms::borrowed(coeffs, *constant),
        ExprNode::Const(value) => LinearTerms::owned(Vec::new(), *value),
        ExprNode::Param(parameter) => LinearTerms::owned(
            Vec::new(),
            arena.try_param_value(*parameter).expect("checked parameter"),
        ),
        _ => unreachable!("direct SOC storage checked against the same immutable arena"),
    }
}

/// Estimate row, matrix nonzero, and cone counts for active explicit SOC constraints
/// whose components can be written directly from their stored arena nodes.
///
/// Returns `None` for an empty registry or when an active component needs expression
/// extraction, so the caller uses the general SOC translation path.
fn direct_soc_capacity(
    arena: &ExprArena,
    socs: &[oximo_core::SocConstraint],
) -> Option<(usize, usize, usize)> {
    if socs.is_empty() {
        return None;
    }

    let (mut rows, mut nonzeros, mut cones) = (0, 0, 0);

    for soc in socs.iter().filter(|soc| soc.active) {
        cones += 1;

        let head_len = soc.kind().head_len();
        let mut head_nonzeros = 0;
        for (index, &root) in soc.components().iter().enumerate() {
            let count = match arena.get(root) {
                ExprNode::Var(_) => 1,
                ExprNode::Const(_) => 0,
                ExprNode::Param(id) if arena.try_param_value(*id).is_some() => 0,
                ExprNode::Linear { coeffs, .. } => coeffs.len(),
                _ => return None,
            };
            if index < head_len {
                head_nonzeros += count;
            }
            nonzeros += count;
            rows += 1;
        }
        if soc.kind() == oximo_core::SocKind::Rotated {
            nonzeros += head_nonzeros;
        }
    }

    Some((rows, nonzeros, cones))
}

fn push_direct_soc_row(rows: &mut Rows, arena: &ExprArena, root: ExprId) {
    match arena.get(root) {
        ExprNode::Var(variable) => rows.push_bound(variable.index(), -1.0, 0.0),
        ExprNode::Linear { coeffs, constant } => {
            rows.push(&LinearTerms::borrowed(coeffs, *constant), -1.0, *constant);
        }
        ExprNode::Const(value) => {
            rows.b.push(*value);
            rows.row_duals.push(None);
        }
        ExprNode::Param(parameter) => {
            rows.b.push(arena.try_param_value(*parameter).expect("checked parameter"));
            rows.row_duals.push(None);
        }
        _ => unreachable!("direct SOC storage checked against the same immutable arena"),
    }
}

fn explicit_soc_forms(
    prepared: &PreparedExpressions,
    socs: &[oximo_core::SocConstraint],
    parallel: Option<bool>,
) -> Result<Vec<SocForm>, SolverError> {
    // Rotated cones are rewritten as standard cones.
    // `read_result` rotates their duals back.
    let extract =
        |s: &oximo_core::SocConstraint| prepared.explicit_soc(s).map(SocForm::into_standard);
    let use_parallel = parallel.unwrap_or(false);
    let explicit_results: Vec<Result<SocForm, SolverError>> = if use_parallel {
        socs.par_iter().filter(|s| s.active).map(extract).collect()
    } else {
        socs.iter().filter(|s| s.active).map(extract).collect()
    };
    explicit_results.into_iter().collect()
}

/// Assemble the cone list in row order: zero cone, nonnegative cone, then one
/// second-order cone per SOC block.
fn build_cones(m_zero: usize, m_nonneg: usize, soc_sizes: &[usize]) -> Vec<SupportedConeT<f64>> {
    let mut cones = Vec::with_capacity(2 + soc_sizes.len());
    if m_zero > 0 {
        cones.push(SupportedConeT::ZeroConeT(m_zero));
    }
    if m_nonneg > 0 {
        cones.push(SupportedConeT::NonnegativeConeT(m_nonneg));
    }
    cones.extend(soc_sizes.iter().map(|&k| SupportedConeT::SecondOrderConeT(k)));
    cones
}

/// Read a solved [`DefaultSolver`] back into a generic [`SolverResult`],
/// applying the sign/constant folding and dual mapping recorded in `meta`.
pub(crate) fn read_result(
    solver: &DefaultSolver<f64>,
    meta: &Meta,
    model: &Model,
    elapsed: Duration,
) -> SolverResult {
    let model_id = model.id();
    let native_status = solver.solution.status;
    let termination = map_status(native_status);
    let has_point = status_has_point(native_status);

    let mut solutions = Vec::new();
    let mut dual = SolutionValues::default();
    let mut soc_dual = oximo_solver::SocDuals::new();
    let mut psd_dual = FxHashMap::default();
    let mut dual_mapping_valid = true;
    if has_point {
        let primal =
            oximo_solver::reconstruct::project_dense_primal(&solver.solution.x, meta.num_variables)
                .unwrap_or_default();
        let objective = ObjectiveTransform { sign: meta.sign, offset: meta.obj_constant }
            .restore(solver.solution.obj_val);
        solutions.push(SolutionPoint {
            model_id,
            primal,
            objective,
            parameters: meta.parameters.clone(),
        });
    }
    if native_status == SolverStatus::Solved {
        dual = SolutionValues::missing(model.constraints().algebraic().len());
        for (r, &z) in solver.solution.z.iter().enumerate() {
            if let Some(Some(projection)) = meta.row_duals.get(r)
                && projection.try_accumulate(&mut dual, z, meta.sign).is_err()
            {
                dual_mapping_valid = false;
            }
        }

        for (block, &start) in meta.explicit_socs.iter().zip(&meta.soc_block_starts) {
            let Some(z) = solver.solution.z.get(start..start + block.size) else {
                dual_mapping_valid = false;
                continue;
            };
            soc_dual.insert_from_standard(block.id, block.kind, z);
        }

        for &(id, start, n) in &meta.psd_blocks {
            if let Some(values) = solver.solution.z.get(start..start + oximo_core::triangle_len(n))
                && let Some(matrix) = unpack_svec(n, values, PsdTriangleOrder::UpperColumn)
            {
                psd_dual.insert(id, matrix);
            }
        }
    }
    let primal_status = PrimalStatus::infer(&termination, !solutions.is_empty());
    let best_bound = if native_status == SolverStatus::Solved {
        mapped_objective_bound(meta, solver.solution.obj_val, solver.solution.obj_val_dual)
    } else {
        None
    };

    finalize_result(
        SolverResult {
            semantic_dual: FxHashMap::default(),
            model_id,
            termination,
            primal_status,
            dual_status: if native_status == SolverStatus::Solved && dual_mapping_valid {
                DualStatus::FeasiblePoint
            } else if has_point {
                DualStatus::Unknown
            } else {
                DualStatus::NoSolution
            },
            solutions,
            dual,
            soc_dual,
            psd_dual,
            reduced_costs: SolutionValues::default(),
            best_bound,
            gap: None,
            solve_time: elapsed,
            iterations: u64::from(solver.info.iterations),
            node_count: None,
            raw_status: Some(format!("{native_status:?}").into()),
            raw_log: (!dual_mapping_valid).then(|| "Ignored native multiplier coordinates outside captured slot counts; dual certificate unavailable.".to_owned()),
            solver_name: Some(crate::NAME.into()),
            solver_version: None,
            parameters: meta.parameters.clone(),
        },
        model,
        meta.num_variables,
    )
}

/// Map Clarabel's primal and dual objectives back to the model's objective
/// convention.
fn mapped_objective_bound(meta: &Meta, _primal: f64, dual: f64) -> Option<f64> {
    let transform = ObjectiveTransform { sign: meta.sign, offset: meta.obj_constant };
    transform.restore(dual)
}

/// Assemble an `m x n` [`CscMatrix`] from `(row, col, value)` triplets,
/// merging duplicates.
fn csc_from_triplets(m: usize, n: usize, mut trip: Triplets) -> CscMatrix<f64> {
    trip.sort_unstable_by_key(|&(row, col, _)| (col, row));
    let mut colptr = vec![0_usize; n + 1];
    let mut rowval: Vec<usize> = Vec::with_capacity(trip.len());
    let mut nzval: Vec<f64> = Vec::with_capacity(trip.len());
    let mut last: Option<(usize, usize)> = None;
    for (row, col, val) in trip {
        if last == Some((row, col)) {
            *nzval.last_mut().unwrap() += val;
        } else {
            colptr[col + 1] += 1;
            rowval.push(row);
            nzval.push(val);
            last = Some((row, col));
        }
    }
    for col in 0..n {
        colptr[col + 1] += colptr[col];
    }
    CscMatrix::new(m, n, colptr, rowval, nzval)
}

pub(crate) fn build_settings(o: &ClarabelOptions) -> DefaultSettings<f64> {
    let mut s = DefaultSettings {
        verbose: o.universal.verbose.unwrap_or(false),
        ..DefaultSettings::default()
    };
    if let Some(d) = o.universal.time_limit {
        s.time_limit = d.as_secs_f64();
    }
    // Universal `threads` feeds Clarabel's `max_threads` (only affects
    // multithreaded KKT solvers, the default qdldl solver is single-threaded).
    if let Some(n) = o.universal.threads {
        s.max_threads = n;
    }
    if let Some(m) = o.direct_solve_method {
        s.direct_solve_method = kkt_str(m).to_string();
    }

    // Every scalar `ClarabelOptions` field shares its name with the matching
    // `DefaultSettings` field, so apply each verbatim when set.
    macro_rules! apply_opt {
        ($($field:ident),* $(,)?) => {
            $(if let Some(v) = o.$field { s.$field = v; })*
        };
    }
    apply_opt!(
        max_iter,
        max_step_fraction,
        tol_gap_abs,
        tol_gap_rel,
        tol_feas,
        tol_infeas_abs,
        tol_infeas_rel,
        tol_ktratio,
        reduced_tol_gap_abs,
        reduced_tol_gap_rel,
        reduced_tol_feas,
        reduced_tol_infeas_abs,
        reduced_tol_infeas_rel,
        reduced_tol_ktratio,
        equilibrate_enable,
        equilibrate_max_iter,
        equilibrate_min_scaling,
        equilibrate_max_scaling,
        linesearch_backtrack_step,
        min_switch_step_length,
        min_terminate_step_length,
        static_regularization_enable,
        static_regularization_constant,
        static_regularization_proportional,
        dynamic_regularization_enable,
        dynamic_regularization_eps,
        dynamic_regularization_delta,
        iterative_refinement_enable,
        iterative_refinement_reltol,
        iterative_refinement_abstol,
        iterative_refinement_max_iter,
        iterative_refinement_stop_ratio,
        presolve_enable,
        input_sparse_dropzeros,
    );
    #[cfg(feature = "sdp")]
    {
        apply_opt!(chordal_decomposition_enable, chordal_decomposition_compact);
        if let Some(method) = o.chordal_decomposition_merge_method {
            s.chordal_decomposition_merge_method = match method {
                crate::ClarabelChordalMerge::None => "none",
                crate::ClarabelChordalMerge::ParentChild => "parent_child",
                crate::ClarabelChordalMerge::CliqueGraph => "clique_graph",
            }
            .into();
        }
        s.chordal_decomposition_complete_dual = true;
    }
    s
}

/// Lower a [`ClarabelDirectSolve`] to the string Clarabel's settings expect.
fn kkt_str(m: ClarabelDirectSolve) -> &'static str {
    match m {
        ClarabelDirectSolve::Auto => "auto",
        ClarabelDirectSolve::Qdldl => "qdldl",
        #[cfg(feature = "faer")]
        ClarabelDirectSolve::Faer => "faer",
    }
}

fn reject_semi_domains(vars: &[ResolvedVariable]) -> Result<(), SolverError> {
    for v in vars {
        if v.domain.semi_threshold().is_some() {
            return Err(SolverError::Backend(format!(
                "variable {} has a semicontinuous/semi-integer domain, \
                which Clarabel does not support",
                v.name
            )));
        }
    }
    Ok(())
}

fn map_status(s: SolverStatus) -> TerminationStatus {
    match s {
        SolverStatus::Solved => TerminationStatus::Optimal,
        SolverStatus::AlmostSolved => TerminationStatus::Feasible,
        SolverStatus::PrimalInfeasible => TerminationStatus::Infeasible,
        SolverStatus::DualInfeasible => TerminationStatus::Unbounded,
        other @ (SolverStatus::AlmostPrimalInfeasible | SolverStatus::AlmostDualInfeasible) => {
            TerminationStatus::Other(format!("{other:?}"))
        }
        SolverStatus::MaxIterations => TerminationStatus::IterationLimit,
        SolverStatus::MaxTime => TerminationStatus::TimeLimit,
        SolverStatus::NumericalError | SolverStatus::InsufficientProgress => {
            TerminationStatus::NumericError
        }
        SolverStatus::Unsolved => TerminationStatus::NotSolved,
        other @ SolverStatus::CallbackTerminated => TerminationStatus::Other(format!("{other:?}")),
    }
}

fn status_has_point(status: SolverStatus) -> bool {
    matches!(status, SolverStatus::Solved | SolverStatus::AlmostSolved)
}

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
#[expect(clippy::cast_precision_loss)]
#[allow(clippy::wildcard_imports)]
pub mod benchmark_support {
    use oximo_core::constraint::Relate;

    use super::*;

    /// Crossover candidate used only to size the preprocessing benchmark cases.
    pub const ROW_THRESHOLD: usize = PAR_ROW_THRESHOLD;
    /// Crossover candidate used only to size the preprocessing benchmark cases.
    pub const SOC_THRESHOLD: usize = 1_024;

    pub fn row_model(rows: usize, soc: bool) -> Model {
        let model = Model::new("clarabel_row_bench");
        let x = model.__var("x").build();
        let y = model.__var("y").build();
        let t = model.__var("t").lb(0.0).build();
        model.__minimize(t);
        for i in 0..rows {
            let lhs = if soc {
                x.powi(2) + y.powi(2) - t.powi(2)
            } else {
                (x + 2.0 * y - t).into_dynamic()
            };
            model.__add_constraint_auto(lhs.le(if soc { 0.0 } else { i as f64 + 10.0 }));
        }
        model
    }

    pub fn qp_model(rows: usize) -> Model {
        let model = Model::new("clarabel_qp_bench");
        let x = model.__var("x").build();
        let y = model.__var("y").build();
        model.__minimize(x.powi(2) + y.powi(2));
        for i in 0..rows {
            model.__add_constraint_auto((x + 2.0 * y).le(i as f64 + 10.0));
        }
        model
    }

    pub fn explicit_soc_model(count: usize) -> Model {
        let model = Model::new("clarabel_explicit_soc_bench");
        let x = model.__var("x").build();
        let y = model.__var("y").build();
        let t = model.__var("t").lb(0.0).build();
        for i in 0..count {
            model.add_soc_constraint(format!("soc{i}"), [x, y], t);
        }
        model.__minimize(t);
        model
    }

    pub fn classify(model: &Model, parallel: bool) -> Result<usize, SolverError> {
        classify_rows_with(model, Some(parallel))
    }

    pub fn explicit_socs(model: &Model, parallel: bool) -> Result<usize, SolverError> {
        let prepared = LoweringContext::new(model)?;
        explicit_soc_forms(&prepared, prepared.constraints().second_order_cones(), Some(parallel))
            .map(|forms| forms.len())
    }

    pub fn translate(model: &Model) -> Result<(usize, usize, usize), SolverError> {
        build_problem(model)
            .map(|problem| (problem.a_mat.nzval.len(), problem.b.len(), problem.cones.len()))
    }
}

#[cfg(test)]
#[expect(clippy::cast_precision_loss)]
mod tests {
    use oximo_core::prelude::*;
    use oximo_solver::UniversalOptionsExt;

    use super::*;

    #[test]
    fn objective_hessian_conversion_transposes_pairs_and_checks_overflow() {
        let model = Model::new("checked Hessian");
        variable!(model, x);
        variable!(model, y);
        objective!(model, Max, -3.0 * x.square() - 5.0 * x * y);

        let prepared = LoweringContext::new(&model).unwrap();
        let (_, hessian, _, _) = objective_data(&prepared, 2).unwrap();
        assert_eq!(hessian, [(0, 0, 6.0), (0, 1, 5.0)]);

        drop(prepared);
        objective!(model, Min, 1e308 * x.square());
        let prepared = LoweringContext::new(&model).unwrap();
        assert!(matches!(
            objective_data(&prepared, 2).unwrap_err(),
            SolverError::Hessian(error)
                if error.kind == oximo_expr::HessianConversionErrorKind::DiagonalOverflow
        ));
    }

    #[test]
    fn concurrent_rebinding_keeps_native_bound_rows_and_coefficients_in_one_snapshot() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicBool, Ordering};

        let model = Model::new("consistent native bounds");
        param!(model, cap = 1.0);
        variable!(model, 0.0 <= x <= cap);
        objective!(model, Min, cap * x);
        let stop = AtomicBool::new(false);
        let start = Barrier::new(2);
        std::thread::scope(|scope| {
            let stop_ref = &stop;
            let start_ref = &start;
            let writer = scope.spawn(move || {
                start_ref.wait();
                while !stop_ref.load(Ordering::Relaxed) {
                    cap.set_param_value(1.0).unwrap();
                    cap.set_param_value(2.0).unwrap();
                }
            });
            start.wait();
            let consistent = (0..512).all(|_| {
                let problem = super::build_problem(&model).unwrap();
                let value = problem.meta.parameters.value(cap.param_id().unwrap()).unwrap();
                problem.q == [value] && problem.b == [value, 0.0]
            });
            stop.store(true, Ordering::Relaxed);
            writer.join().unwrap();
            assert!(consistent, "native data mixed parameter assignments");
        });
    }

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    #[test]
    fn approximate_points_skip_duals_and_bad_mappings_withhold_only_duals() {
        let model = Model::new("readback coordinate mismatch");

        variable!(model, x >= 0.0);
        variable!(model, y >= 0.0);
        constraint!(model, row, x + y >= 1.0);
        objective!(model, Min, x + y);

        let mut problem = build_problem(&model).unwrap();
        let mut solver = DefaultSolver::new(
            &problem.p_mat,
            &problem.q,
            &problem.a_mat,
            &problem.b,
            &problem.cones,
            build_settings(&ClarabelOptions::default().verbose(false)),
        )
        .unwrap();
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved);

        problem.meta.row_duals.iter_mut().flatten().next().unwrap().source = ConstraintId(999);
        let invalid = read_result(&solver, &problem.meta, &model, Duration::ZERO);
        assert!(invalid.has_solution());
        assert_eq!(invalid.dual_status, DualStatus::Unknown);
        assert_eq!(invalid.dual.slot_count(), 0);
        assert!(invalid.raw_log.as_deref().unwrap().contains("outside captured slot counts"));

        solver.solution.status = SolverStatus::AlmostSolved;
        let approximate = read_result(&solver, &problem.meta, &model, Duration::ZERO);
        assert!(approximate.has_solution());
        assert_eq!(approximate.dual_status, DualStatus::Unknown);
        assert_eq!(approximate.dual.slot_count(), 0);
        assert_eq!(approximate.soc_dual.slot_count(), 0);
        assert!(approximate.raw_log.is_none(), "approximate points must not inspect dual mappings");
    }

    #[test]
    fn only_solution_statuses_admit_primal_and_dual_points() {
        assert!(status_has_point(SolverStatus::Solved));
        assert!(status_has_point(SolverStatus::AlmostSolved));
        assert!(!status_has_point(SolverStatus::MaxIterations));
        assert!(!status_has_point(SolverStatus::MaxTime));
    }

    #[test]
    fn approximate_certificates_do_not_claim_proven_infeasibility() {
        assert_eq!(map_status(SolverStatus::Solved), TerminationStatus::Optimal);
        assert_eq!(map_status(SolverStatus::AlmostSolved), TerminationStatus::Feasible);
        for status in [SolverStatus::AlmostPrimalInfeasible, SolverStatus::AlmostDualInfeasible] {
            assert_eq!(map_status(status), TerminationStatus::Other(format!("{status:?}")));
            assert!(!status_has_point(status));
        }
        assert_eq!(map_status(SolverStatus::PrimalInfeasible), TerminationStatus::Infeasible);
        assert_eq!(map_status(SolverStatus::DualInfeasible), TerminationStatus::Unbounded);
    }

    #[test]
    fn finite_dual_objective_maps_bound_and_gap() {
        let meta = Meta {
            num_variables: 0,
            sign: -1.0,
            obj_constant: 5.0,
            row_duals: Vec::new(),
            soc_block_starts: Vec::new(),
            psd_blocks: Vec::new(),
            explicit_socs: Vec::new(),
            parameters: oximo_solver::ParameterSnapshot::default(),
        };

        let bound = mapped_objective_bound(&meta, -10.0, -8.0);
        assert_eq!(bound, Some(13.0));
    }

    #[test]
    fn nonfinite_primal_does_not_discard_an_independent_finite_bound() {
        let meta = Meta {
            num_variables: 0,
            sign: 1.0,
            obj_constant: 0.0,
            row_duals: Vec::new(),
            soc_block_starts: Vec::new(),
            psd_blocks: Vec::new(),
            explicit_socs: Vec::new(),
            parameters: oximo_solver::ParameterSnapshot::default(),
        };

        for (primal, dual) in
            [(f64::NAN, 1.0), (1.0, f64::NAN), (f64::INFINITY, 1.0), (1.0, f64::NEG_INFINITY)]
        {
            assert_eq!(
                mapped_objective_bound(&meta, primal, dual),
                dual.is_finite().then_some(dual)
            );
        }
    }

    #[test]
    fn forced_serial_and_parallel_translation_are_identical() {
        let m = Model::new("ordered");
        variable!(m, x);
        variable!(m, y);
        variable!(m, t >= 0.0);
        for i in 0..PAR_ROW_THRESHOLD + 3 {
            if i % 2 == 0 {
                m.__add_constraint_auto((x + (i as f64 + 1.0) * y).le(i as f64 + 10.0));
            } else {
                m.__add_constraint_auto((x.powi(2) + y.powi(2) - t.powi(2)).le(0.0));
            }
        }
        for i in 0..PAR_ROW_THRESHOLD + 3 {
            m.add_soc_constraint(format!("soc{i}"), [x, y], t);
        }
        objective!(m, Min, t);

        let serial = build_problem_with(&m, Some(false)).unwrap();
        let parallel = build_problem_with(&m, Some(true)).unwrap();
        let automatic = build_problem(&m).unwrap();
        assert_eq!(serial.p_mat.colptr, parallel.p_mat.colptr);
        assert_eq!(serial.p_mat.rowval, parallel.p_mat.rowval);
        assert_eq!(serial.p_mat.nzval, parallel.p_mat.nzval);
        assert_eq!(serial.q, parallel.q);
        assert_eq!(serial.a_mat.colptr, parallel.a_mat.colptr);
        assert_eq!(serial.a_mat.rowval, parallel.a_mat.rowval);
        assert_eq!(serial.a_mat.nzval, parallel.a_mat.nzval);
        assert_eq!(serial.b, parallel.b);
        assert_eq!(serial.cones, parallel.cones);
        assert_eq!(serial.meta.row_duals, parallel.meta.row_duals);
        assert_eq!(serial.meta.soc_block_starts, parallel.meta.soc_block_starts);
        assert_eq!(serial.meta.explicit_socs, parallel.meta.explicit_socs);
        assert_eq!(serial.a_mat.colptr, automatic.a_mat.colptr);
        assert_eq!(serial.a_mat.rowval, automatic.a_mat.rowval);
        assert_eq!(serial.a_mat.nzval, automatic.a_mat.nzval);
        assert_eq!(serial.b, automatic.b);
        assert_eq!(serial.cones, automatic.cones);
        assert_eq!(serial.meta.row_duals, automatic.meta.row_duals);
    }

    #[test]
    fn automatic_large_detected_soc_translation_matches_forced_paths() {
        let m = Model::new("automatic_detected_soc");
        variable!(m, x);
        variable!(m, y);
        variable!(m, t >= 0.0);
        objective!(m, Min, t);
        for _ in 0..PAR_ROW_THRESHOLD + 3 {
            m.__add_constraint_auto((x.powi(2) + y.powi(2) - t.powi(2)).le(0.0));
        }

        let serial = build_problem_with(&m, Some(false)).unwrap();
        let automatic = build_problem(&m).unwrap();
        let parallel = build_problem_with(&m, Some(true)).unwrap();
        assert_eq!(serial.a_mat.colptr, automatic.a_mat.colptr);
        assert_eq!(serial.a_mat.rowval, automatic.a_mat.rowval);
        assert_eq!(serial.a_mat.nzval, automatic.a_mat.nzval);
        assert_eq!(serial.b, automatic.b);
        assert_eq!(serial.cones, automatic.cones);
        assert_eq!(automatic.a_mat.colptr, parallel.a_mat.colptr);
        assert_eq!(automatic.a_mat.rowval, parallel.a_mat.rowval);
        assert_eq!(automatic.a_mat.nzval, parallel.a_mat.nzval);
        assert_eq!(automatic.b, parallel.b);
        assert_eq!(automatic.cones, parallel.cones);
    }

    #[test]
    fn direct_soc_emission_matches_extraction_with_parameters_and_inactive_ids() {
        let model = Model::new("direct SOC reference");
        variable!(model, x);
        variable!(model, t >= 0.0);
        param!(model, p = 2.0);
        objective!(model, Max, -t);
        constraint!(model, detected, x.square() - t.square() <= 0.0);
        let disabled = model.add_soc_constraint("disabled", [x], t);
        model.set_constraint_active(disabled, false).unwrap();
        model.add_soc_constraint(
            "direct",
            [
                x.into_affine_function().expression(),
                (x + 2.0),
                model.__constant(-0.0).into_affine_function().expression(),
                p.into_affine_function().expression(),
            ],
            2.0 * t + 3.0,
        );
        model.add_rotated_soc_constraint("rotated", [x + 1.0], 3.0 * x + 2.0 * t, t);

        let compare = || {
            let direct = build_problem(&model).unwrap();
            let extracted = build_problem_with(&model, Some(false)).unwrap();
            assert_eq!(direct.a_mat.colptr, extracted.a_mat.colptr);
            assert_eq!(direct.a_mat.rowval, extracted.a_mat.rowval);
            assert_eq!(direct.a_mat.nzval, extracted.a_mat.nzval);
            assert_eq!(
                direct.b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                extracted.b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(direct.q, extracted.q);
            assert_eq!(direct.cones, extracted.cones);
            assert_eq!(direct.meta.row_duals, extracted.meta.row_duals);
            assert_eq!(direct.meta.soc_block_starts, extracted.meta.soc_block_starts);
            assert_eq!(direct.meta.explicit_socs, extracted.meta.explicit_socs);
        };

        for value in [0.0, 2.0, 5.0] {
            model.set_param(p, value).unwrap();
            assert!(direct_soc_capacity(&model.arena(), &model.soc_constraints()).is_some());
            compare();
        }
        model.add_soc_constraint("compound", [p * x], t + 1.0);
        assert!(direct_soc_capacity(&model.arena(), &model.soc_constraints()).is_none());
        compare();
    }

    #[test]
    fn parallel_row_classification_keeps_first_error_order() {
        let m = Model::new("errors");
        variable!(m, x);
        variable!(m, y);
        variable!(m, z);
        m.__add_constraint("first", (x * y * z).le(1.0));
        m.__add_constraint("second", x.exp().le(2.0));
        objective!(m, Min, x);
        let serial = classify_rows_with(&m, Some(false)).unwrap_err();
        let automatic = classify_rows_with(&m, None).unwrap_err();
        let parallel = classify_rows_with(&m, Some(true)).unwrap_err();
        assert_eq!(serial.to_string(), parallel.to_string());
        assert_eq!(serial.to_string(), automatic.to_string());
        assert!(serial.to_string().contains("first"));
    }

    #[test]
    fn lp_known_optimum_maximize() {
        // max 3x + 2y  s.t.  x + y <= 4, 0 <= x, y <= 3.
        // Optimum x = 3, y = 1, objective 11.
        let m = Model::new("lp");
        variable!(m, 0.0 <= x <= 3.0);
        variable!(m, 0.0 <= y <= 3.0);
        constraint!(m, cap, x + y <= 4.0);
        objective!(m, Max, 3.0 * x + 2.0 * y);
        assert_eq!(m.kind(), ModelKind::LP);

        let res = solve(&m, &ClarabelOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(close(res.objective().unwrap(), 11.0, 1e-6));
        assert!(close(res.value_of(x).unwrap().unwrap(), 3.0, 1e-6));
        assert!(close(res.value_of(y).unwrap().unwrap(), 1.0, 1e-6));
    }

    #[test]
    fn lp_range_constraint() {
        // min x + y  s.t.  1 <= x + y <= 3, x, y >= 0. Optimum objective 1.
        let m = Model::new("range");
        variable!(m, x >= 0.0);
        variable!(m, y >= 0.0);
        constraint!(m, band, 1.0 <= x + y <= 3.0);
        objective!(m, Min, x + y);

        let res = solve(&m, &ClarabelOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(close(res.objective().unwrap(), 1.0, 1e-6));
    }

    #[test]
    fn qp_cvxopt_quickstart() {
        // min 2 x0^2 + x0 x1 + x1^2 + x0 + x1  s.t.  x0 + x1 = 1, x >= 0.
        // x = [0.25, 0.75], objective = 1.875.
        let m = Model::new("cvxopt");
        variable!(m, x0 >= 0.0);
        variable!(m, x1 >= 0.0);
        constraint!(m, eq, x0 + x1 == 1.0);
        objective!(m, Min, 2.0 * x0.powi(2) + x0 * x1 + x1.powi(2) + x0 + x1);
        assert_eq!(m.kind(), ModelKind::QP);

        let res = solve(&m, &ClarabelOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(close(res.value_of(x0).unwrap().unwrap(), 0.25, 1e-5));
        assert!(close(res.value_of(x1).unwrap().unwrap(), 0.75, 1e-5));
        assert!(close(res.objective().unwrap(), 1.875, 1e-5));
    }

    #[test]
    fn qp_objective_constant_is_added_back() {
        // min (x - 1)^2  ->  x = 1, objective 0 (folded constant 1).
        let m = Model::new("shift");
        variable!(m, -5.0 <= x <= 5.0);
        objective!(m, Min, (x - 1.0).powi(2));
        assert_eq!(m.kind(), ModelKind::QP);

        let res = solve(&m, &ClarabelOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(close(res.value_of(x).unwrap().unwrap(), 1.0, 1e-5));
        assert!(res.objective().unwrap().abs() < 1e-5);
    }

    #[test]
    fn explicit_socp_min_linear_over_disk() {
        // min x + y  s.t.  ||(x, y)||_2 <= 1. Optimum objective -sqrt(2).
        // KKT: (1, 1) + z0 * (x, y)/||(x, y)|| = 0  =>  z0 = sqrt(2).
        let m = Model::new("socp");
        variable!(m, x);
        variable!(m, y);
        variable!(m, t >= 0.0);
        m.fix(t, 1.0).unwrap();
        let disk = m.add_soc_constraint("disk", [x, y], t);
        objective!(m, Min, x + y);
        assert_eq!(m.kind(), ModelKind::SOCP);

        let res = solve(&m, &ClarabelOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(close(res.objective().unwrap(), -std::f64::consts::SQRT_2, 1e-6));

        let z0 = res
            .soc_dual_of(disk)
            .expect("matching model")
            .expect("SOC dual missing")
            .standard_bound()
            .expect("standard cone");
        assert!(close(z0, std::f64::consts::SQRT_2, 1e-6), "z0 = {z0}");
    }

    #[test]
    fn detected_socp_hypotenuse() {
        // min t  s.t.  x^2 + y^2 <= t^2, t >= 0, x = 3, y = 4. Optimum t = 5.
        let m = Model::new("socp_detected");
        variable!(m, x);
        variable!(m, y);
        variable!(m, t >= 0.0);
        m.fix(x, 3.0).unwrap();
        m.fix(y, 4.0).unwrap();
        constraint!(m, cone, x.powi(2) + y.powi(2) <= t.powi(2));
        objective!(m, Min, t);
        assert_eq!(m.kind(), ModelKind::SOCP);

        let res = solve(&m, &ClarabelOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(close(res.objective().unwrap(), 5.0, 1e-5));
    }

    #[test]
    fn socp_with_quadratic_objective() {
        // min x^2 + y  s.t.  ||(x, y)|| <= 2, y >= -2: unconstrained in x at
        // x = 0, then y = -2 on the cone boundary. Objective -2.
        let m = Model::new("socp_qobj");
        variable!(m, x);
        variable!(m, y);
        variable!(m, t >= 0.0);
        m.fix(t, 2.0).unwrap();
        m.add_soc_constraint("disk", [x, y], t);
        objective!(m, Min, x.powi(2) + y);
        assert_eq!(m.kind(), ModelKind::SOCP);

        let res = solve(&m, &ClarabelOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(close(res.objective().unwrap(), -2.0, 1e-5));
    }

    #[test]
    fn milp_is_unsupported() {
        let m = Model::new("milp");
        variable!(m, 0.0 <= x <= 5.0, Int);
        objective!(m, Min, x);
        let err = solve(&m, &ClarabelOptions::default()).unwrap_err();
        assert!(
            matches!(err, SolverError::IncompatibleModel(report) if report.errors.iter().any(|d| matches!(d.requirement, oximo_solver::Requirement::Combination(f) if f.kind == ModelKind::MILP)))
        );
    }

    #[test]
    fn qcp_is_unsupported() {
        // Bilinear constraint is not SOC-shaped, so this stays QCP and is
        // rejected.
        let m = Model::new("qcp");
        variable!(m, x >= 0.0);
        variable!(m, y >= 0.0);
        constraint!(m, c, x * y <= 4.0);
        objective!(m, Min, x + y);
        let err = solve(&m, &ClarabelOptions::default()).unwrap_err();
        assert!(
            matches!(err, SolverError::IncompatibleModel(report) if report.errors.iter().any(|d| matches!(d.requirement, oximo_solver::Requirement::Combination(f) if f.kind == ModelKind::QCP)))
        );
    }

    #[test]
    fn nlp_is_unsupported() {
        let m = Model::new("nlp");
        variable!(m, x >= 0.1);
        objective!(m, Min, x.sin());
        let err = solve(&m, &ClarabelOptions::default()).unwrap_err();
        assert!(
            matches!(err, SolverError::IncompatibleModel(report) if report.errors.iter().any(|d| matches!(d.requirement, oximo_solver::Requirement::Combination(f) if f.kind == ModelKind::NLP)))
        );
    }

    #[test]
    fn semi_domain_is_rejected() {
        let m = Model::new("semi");
        variable!(m, s <= 10.0, SemiCont(2.0));
        objective!(m, Min, s);
        let err = solve(&m, &ClarabelOptions::default()).unwrap_err();
        assert!(
            matches!(err, SolverError::IncompatibleModel(report) if report.errors.iter().any(|d| matches!(d.requirement, oximo_solver::Requirement::Combination(f) if f.kind == ModelKind::MILP)))
        );
    }

    #[test]
    fn infeasible_lp_is_reported() {
        let m = Model::new("infeas");
        variable!(m, 0.0 <= x <= 1.0);
        constraint!(m, c, x >= 2.0);
        objective!(m, Min, x);
        let res = solve(&m, &ClarabelOptions::default()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Infeasible);
        assert!(!res.has_solution());
    }

    #[test]
    fn lp_dual_signs_match_highs() {
        // min 2x + 3y  s.t.  x + y >= 2, x - y <= 1, x, y >= 0.
        fn build() -> Model {
            let m = Model::new("duals");
            variable!(m, x >= 0.0);
            variable!(m, y >= 0.0);
            constraint!(m, demand, x + y >= 2.0);
            constraint!(m, link, x - y <= 1.0);
            objective!(m, Min, 2.0 * x + 3.0 * y);
            m
        }

        let m = build();
        let ours = solve(&m, &ClarabelOptions::default()).unwrap();
        let reference = oximo_highs::solve(&m, &oximo_highs::HighsOptions::default()).unwrap();
        assert_eq!(ours.termination, TerminationStatus::Optimal);
        for (id, want) in &reference.dual {
            let got = ours.dual.get(id).unwrap_or(0.0);
            assert!(close(got, want, 1e-5), "dual {id:?}: clarabel {got} vs highs {want}");
        }
    }

    /// Every option set to a valid, near-default value.
    fn all_options_set() -> ClarabelOptions {
        ClarabelOptions::default()
            .threads(1)
            .direct_solve_method(ClarabelDirectSolve::Auto)
            .max_iter(500)
            .max_step_fraction(0.99)
            .tol_gap_abs(1e-8)
            .tol_gap_rel(1e-8)
            .tol_feas(1e-8)
            .tol_infeas_abs(1e-8)
            .tol_infeas_rel(1e-8)
            .tol_ktratio(1e-6)
            .reduced_tol_gap_abs(5e-5)
            .reduced_tol_gap_rel(5e-5)
            .reduced_tol_feas(1e-4)
            .reduced_tol_infeas_abs(5e-12)
            .reduced_tol_infeas_rel(5e-5)
            .reduced_tol_ktratio(1e-4)
            .equilibrate_enable(true)
            .equilibrate_max_iter(10)
            .equilibrate_min_scaling(1e-4)
            .equilibrate_max_scaling(1e4)
            .linesearch_backtrack_step(0.8)
            .min_switch_step_length(1e-1)
            .min_terminate_step_length(1e-4)
            .static_regularization_enable(true)
            .static_regularization_constant(1e-8)
            .static_regularization_proportional(1e-30)
            .dynamic_regularization_enable(true)
            .dynamic_regularization_eps(1e-13)
            .dynamic_regularization_delta(2e-7)
            .iterative_refinement_enable(true)
            .iterative_refinement_reltol(1e-13)
            .iterative_refinement_abstol(1e-12)
            .iterative_refinement_max_iter(10)
            .iterative_refinement_stop_ratio(5.0)
            .presolve_enable(true)
            .input_sparse_dropzeros(false)
    }

    #[test]
    fn builder_sets_all_fields() {
        let o = all_options_set();
        // universal + enum + a representative scalar of each type.
        assert_eq!(o.universal.threads, Some(1));
        assert_eq!(o.direct_solve_method, Some(ClarabelDirectSolve::Auto));
        assert_eq!(o.max_iter, Some(500)); // u32
        assert_eq!(o.tol_gap_abs, Some(1e-8)); // f64
        assert_eq!(o.reduced_tol_infeas_abs, Some(5e-12));
        assert_eq!(o.equilibrate_max_iter, Some(10));
        assert_eq!(o.presolve_enable, Some(true)); // bool
        assert_eq!(o.input_sparse_dropzeros, Some(false));
        assert_eq!(o.iterative_refinement_stop_ratio, Some(5.0));
    }

    #[test]
    fn apply_all_options_solves() {
        // Setting every option must still produce settings `DefaultSolver::new`
        // accepts and an LP that solves to the known optimum.
        let m = Model::new("lp");
        variable!(m, 0.0 <= x <= 3.0);
        variable!(m, 0.0 <= y <= 3.0);
        constraint!(m, cap, x + y <= 4.0);
        objective!(m, Max, 3.0 * x + 2.0 * y);

        let res = solve(&m, &all_options_set()).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(close(res.objective().unwrap(), 11.0, 1e-6));
    }

    #[test]
    fn direct_solve_method_qdldl_solves() {
        let m = Model::new("lp");
        variable!(m, 0.0 <= x <= 3.0);
        variable!(m, 0.0 <= y <= 3.0);
        constraint!(m, cap, x + y <= 4.0);
        objective!(m, Max, 3.0 * x + 2.0 * y);

        let opts = ClarabelOptions::default().direct_solve_method(ClarabelDirectSolve::Qdldl);
        let res = solve(&m, &opts).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(close(res.objective().unwrap(), 11.0, 1e-6));
    }

    #[cfg(feature = "faer")]
    #[test]
    fn direct_solve_method_faer_solves() {
        let m = Model::new("lp");
        variable!(m, 0.0 <= x <= 3.0);
        variable!(m, 0.0 <= y <= 3.0);
        constraint!(m, cap, x + y <= 4.0);
        objective!(m, Max, 3.0 * x + 2.0 * y);

        let opts = ClarabelOptions::default().direct_solve_method(ClarabelDirectSolve::Faer);
        let res = solve(&m, &opts).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(close(res.objective().unwrap(), 11.0, 1e-6));
    }

    #[test]
    fn low_max_iter_caps_iterations() {
        let m = Model::new("cvxopt");
        variable!(m, x0 >= 0.0);
        variable!(m, x1 >= 0.0);
        constraint!(m, eq, x0 + x1 == 1.0);
        objective!(m, Min, 2.0 * x0.powi(2) + x0 * x1 + x1.powi(2) + x0 + x1);

        let res = solve(&m, &ClarabelOptions::default().max_iter(1)).unwrap();
        assert!(res.iterations <= 1, "iterations = {}", res.iterations);
        if res.termination == TerminationStatus::IterationLimit {
            assert!(!res.has_solution());
            assert_eq!(res.dual_status, DualStatus::NoSolution);
        }
    }

    #[test]
    fn threads_maps_to_max_threads() {
        let m = Model::new("lp");
        variable!(m, 0.0 <= x <= 3.0);
        variable!(m, 0.0 <= y <= 3.0);
        constraint!(m, cap, x + y <= 4.0);
        objective!(m, Max, 3.0 * x + 2.0 * y);

        let res = solve(&m, &ClarabelOptions::default().threads(2)).unwrap();
        assert_eq!(res.termination, TerminationStatus::Optimal);
        assert!(close(res.objective().unwrap(), 11.0, 1e-6));
    }
    #[test]
    fn refresh_rebuilds_for_a_missing_active_soc_mapping() {
        use oximo_core::prelude::*;
        use oximo_solver::resident::PreparationChange;
        let m = Model::new("missing active SOC mapping");

        param!(m, p = 1.0);
        variable!(m, -2.0 <= x <= 2.0);
        param!(m, radius = 3.0);
        soc_constraint!(m, cone, [p * x] <= radius);
        objective!(m, Max, x);

        let prepared = LoweringContext::new(&m).unwrap();
        let change = PreparationChange::Selected(
            vec![oximo_core::ParameterTarget::SecondOrderCone(oximo_core::SocConstraintId(0))]
                .into(),
        );
        let mut problem = build_problem_prepared(&m, &prepared).unwrap();
        problem.meta.explicit_socs.clear();
        assert!(problem.refresh(&prepared, &change).unwrap().is_none());
    }
}
