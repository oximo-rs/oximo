use oximo_core::ModelCore;
use oximo_core::PsdConstraintId;
use oximo_solver::SolutionValues;
use oximo_solver::prepare::{LoweringContext, PolynomialTerms};
use oximo_solver::psd::{PsdTriangleOrder, svec_coordinates, unpack_svec};
use oximo_solver::reconstruct::finalize_result;
use std::time::{Duration, Instant};

use mosek::{
    Boundkey, Dinfitem, Iinfitem, Liinfitem, Objsense, Prosta, Rescode, Solsta, Soltype,
    Streamtype, Task, TaskCB, Variabletype,
};
use oximo_core::{
    ConstraintId, IndicatorConstraintId, ModelSignature, ObjectiveSense, Sense, SocConstraintId,
    SocKind,
};
use oximo_expr::{LinearTerms, QuadraticTerms, VarId};
use oximo_solver::{
    DualStatus, PrimalStatus, SolutionPoint, SolverError, SolverResult, TerminationStatus,
};
use rustc_hash::FxHashMap;
use std::collections::BTreeSet;

use crate::MosekOptions;

#[derive(Debug)]
pub(crate) struct Meta {
    pub parameters: oximo_solver::ParameterSnapshot,
    pub(crate) signature: ModelSignature,
    row_by_constraint: Vec<Option<i32>>,
    explicit_accs: Vec<(SocConstraintId, i64, usize, SocKind)>,
    psd_accs: Vec<(PsdConstraintId, i64, usize)>,
    detected_accs: Vec<(ConstraintId, i64, usize, SocKind)>,
    indicator_afes: Vec<(IndicatorConstraintId, i64)>,
    quadratic_objective: bool,
    quadratic_rows: BTreeSet<usize>,
}

impl Meta {
    /// Reject quadratic terms next to cones or indicators.
    /// MOSEK fails on problems with quadratic terms next to cones or indicators,
    /// with error 1501 ("The problem contains both conic and nonlinear
    /// constraints") or 1550 ("An invalid optimizer").
    fn ensure_one_quadratic_form(&self, model: &ModelCore) -> Result<(), SolverError> {
        let conic = !(self.explicit_accs.is_empty()
            && self.detected_accs.is_empty()
            && self.psd_accs.is_empty()
            && self.indicator_afes.is_empty());

        let location = if !conic {
            return Ok(());
        } else if let Some(&row) = self.quadratic_rows.first() {
            format!("constraint {:?}", model.constraints().algebraic()[row].name)
        } else if self.quadratic_objective {
            "the objective".into()
        } else {
            return Ok(());
        };

        Err(SolverError::Nonlinear {
            location,
            term: "quadratic terms next to cones or indicators; write them as a cone".into(),
        })
    }
}

/// Reusable native upload buffers.
#[derive(Default)]
struct TaskScratch {
    indices: Vec<i32>,
    columns: Vec<i32>,
    values: Vec<f64>,
    acc_rhs: Vec<f64>,
}

/// Translate and solve an oximo model with a fresh MOSEK task.
///
/// # Errors
///
/// Returns an error for unsupported model kinds or variable domains, invalid
/// expressions, and native MOSEK setup, optimization, or solution-query errors.
pub fn solve(model: &ModelCore, opts: &MosekOptions) -> Result<SolverResult, SolverError> {
    let profile = oximo_solver::Solver::profile(&crate::Mosek, opts);
    let prepared = profile.prepare_checked(model)?;
    let (mut task, meta) = build_task_prepared(model, opts, &prepared)?;
    solve_task(model, &mut task, &meta)
}

/// Build a callback-capable MOSEK task from a lowering context.
///
/// The model should already pass the profile check (`prepare_checked`).
pub(crate) fn build_task_prepared(
    model: &ModelCore,
    opts: &MosekOptions,
    prepared: &LoweringContext<'_>,
) -> Result<(TaskCB, Meta), SolverError> {
    prepared.ensure_lowers(oximo_solver::prepare::Lowers {
        semicontinuous: false,
        sos: false,
        ..oximo_solver::prepare::Lowers::ALL
    })?;
    if crate::psd_conflict(prepared.signature()) {
        return Err(SolverError::UnsupportedConstraint(
            "PSD with discrete variables, quadratic or nonlinear terms, or indicators",
        ));
    }
    let task =
        Task::new().ok_or_else(|| SolverError::Backend("MOSEK: failed to create task".into()))?;
    let mut task = task.with_callbacks();
    let quadratic_objective = build_base(&model.name, prepared, &mut task)?;
    opts.apply_cb(&mut task)?;

    if opts.universal.verbose.unwrap_or(false) {
        task.put_stream_callback(Streamtype::LOG, |message| print!("{message}"))
            .map_err(backend)?;
    }
    let mut meta = build_rows_and_cones(prepared, prepared.signature(), &mut task)?;
    meta.quadratic_objective = quadratic_objective;

    Ok((task, meta))
}

/// Optimize an already built task and read its result.
pub(crate) fn solve_task(
    model: &ModelCore,
    task: &mut TaskCB,
    meta: &Meta,
) -> Result<SolverResult, SolverError> {
    meta.ensure_one_quadratic_form(model)?;
    let started = Instant::now();
    let trm = task.optimize().map_err(backend)?;
    let elapsed = started.elapsed();
    extract_result(model, task, meta, trm, elapsed)
}

/// Add the variables and the objective. Returns whether it has quadratic terms.
fn build_base(
    name: &str,
    prepared: &LoweringContext<'_>,
    task: &mut TaskCB,
) -> Result<bool, SolverError> {
    let variables = prepared.variables();
    let objective = prepared.objective();
    let quad = objective.as_ref().map_or_else(
        || Ok(oximo_solver::prepare::Extracted::Owned(QuadraticTerms::default())),
        |obj| prepared.require_quadratic(obj.expr, || "the objective".into()),
    )?;

    task.put_task_name(name).map_err(backend)?;
    task.append_vars(count_i32(variables.len(), "variables")?).map_err(backend)?;
    for variable in variables {
        let j = index_i32(variable.id.index(), "variable")?;
        task.put_var_name(j, &variable.name).map_err(backend)?;
        let (key, lower, upper) = bounds(variable.lb, variable.ub);
        task.put_var_bound(j, key, lower, upper).map_err(backend)?;
        if variable.domain.is_integer() {
            task.put_var_type(j, Variabletype::TYPE_INT).map_err(backend)?;
        }
    }

    for &(variable, coefficient) in quad.linear() {
        task.put_c_j(index_i32(variable.index(), "variable")?, coefficient).map_err(backend)?;
    }
    task.put_cfix(quad.constant()).map_err(backend)?;
    let mut scratch = TaskScratch::default();
    put_q_objective(task, &quad, &mut scratch)?;
    task.put_obj_sense(objective.as_ref().map_or(Objsense::MINIMIZE, |obj| match obj.sense {
        ObjectiveSense::Minimize => Objsense::MINIMIZE,
        ObjectiveSense::Maximize => Objsense::MAXIMIZE,
    }))
    .map_err(backend)?;

    let initial_type =
        if variables.iter().any(|v| v.domain.is_integer()) { Soltype::ITG } else { Soltype::ITR };
    let mut has_initial = false;
    for variable in variables {
        if let Some(value) = variable.initial {
            let j = index_i32(variable.id.index(), "variable")?;
            task.put_xx_slice(initial_type, j, j + 1, &[value]).map_err(backend)?;
            has_initial = true;
        }
    }
    if has_initial && initial_type == Soltype::ITG {
        task.put_int_param(mosek::Iparam::MIO_CONSTRUCT_SOL, mosek::Onoffkey::ON)
            .map_err(backend)?;
    }
    Ok(!quad.quadratic().is_empty())
}

#[expect(
    clippy::too_many_lines,
    reason = "native layout and source mapping are assembled together"
)]
fn build_rows_and_cones(
    prepared: &LoweringContext<'_>,
    signature: ModelSignature,
    task: &mut TaskCB,
) -> Result<Meta, SolverError> {
    let model_constraints = prepared.constraints();
    let constraints = model_constraints.algebraic();
    let mut row_by_constraint = vec![None; constraints.len()];
    let mut detected = Vec::new();
    let mut quadratic_rows = BTreeSet::new();
    let mut scratch = TaskScratch::default();

    for (id, constraint) in constraints.iter().enumerate() {
        // Direct affine rows remain borrowed. Every other row is traversed once
        // as a quadratic and retained through detection/native emission.
        let terms = prepared
            .require_polynomial(constraint.lhs, || format!("constraint {:?}", constraint.name))?;
        if let PolynomialTerms::Quadratic(terms) = &terms
            && let Some(form) =
                oximo_core::__detect_soc_from_quadratic(prepared.variables(), constraint, terms)
        {
            detected.push((id, form));
            continue;
        }
        let (linear, constant) = match &terms {
            PolynomialTerms::Affine(terms) => (terms.coeffs.as_ref(), terms.constant),
            PolynomialTerms::Quadratic(terms) => (terms.linear(), terms.constant()),
        };
        let row = task.get_num_con().map_err(backend)?;
        task.append_cons(1).map_err(backend)?;
        task.put_con_name(row, &constraint.name).map_err(backend)?;
        put_linear_row(task, row, linear, &mut scratch)?;
        let (key, lower, upper) = {
            let (lower, upper) = oximo_solver::prepare::shifted_bounds(constraint, constant);
            bounds(lower, upper)
        };
        task.put_con_bound(row, key, lower, upper).map_err(backend)?;
        if let PolynomialTerms::Quadratic(terms) = terms {
            put_q_constraint(task, row, &terms, &mut scratch)?;
            if !terms.quadratic().is_empty() {
                quadratic_rows.insert(id);
            }
        }
        row_by_constraint[id] = Some(row);
    }

    let socs = prepared.constraints().second_order_cones();
    let mut explicit_accs = Vec::with_capacity(socs.len());
    let mut next_afe = 0_i64;
    let mut next_acc = 0_i64;
    for (id, soc) in socs.iter().enumerate().filter(|(_, c)| c.active) {
        let form = prepared.explicit_soc(soc)?;
        let dim = append_soc(task, &form, &mut next_afe, &mut scratch)?;
        task.put_acc_name(next_acc, &soc.name).map_err(backend)?;
        explicit_accs.push((
            SocConstraintId(u32::try_from(id).map_err(|_| overflow("SOC constraint"))?),
            next_acc,
            dim,
            form.kind(),
        ));
        next_acc += 1;
    }
    let mut detected_accs = Vec::new();
    for (id, form) in detected {
        let dim = append_soc(task, &form, &mut next_afe, &mut scratch)?;
        detected_accs.push((
            ConstraintId(u32::try_from(id).map_err(|_| overflow("row ID"))?),
            next_acc,
            dim,
            form.kind(),
        ));
        task.put_acc_name(next_acc, &constraints[id].name).map_err(backend)?;
        next_acc += 1;
    }

    let mut psd_accs = Vec::new();
    for (index, constraint) in
        prepared.constraints().positive_semidefinite().iter().enumerate().filter(|(_, c)| c.active)
    {
        let matrix = prepared.explicit_psd(constraint)?;
        let n = matrix.side_dimension();
        let dim = oximo_core::triangle_len(n);
        let native_dim = i64::try_from(dim).map_err(|_| overflow("PSD dimension"))?;
        task.append_afes(native_dim).map_err(backend)?;
        let first = next_afe;
        for (k, scale) in svec_coordinates(n, PsdTriangleOrder::LowerColumn) {
            let entry = &matrix.upper_triangle()[k];
            let scaled = LinearTerms {
                coeffs: entry
                    .coeffs
                    .iter()
                    .map(|&(var, c)| (var, c * scale))
                    .collect::<Vec<_>>()
                    .into(),
                constant: entry.constant * scale,
            };
            put_afe(task, next_afe, &scaled, &mut scratch)?;
            next_afe += 1;
        }
        let domain = task.append_svec_psd_cone_domain(native_dim).map_err(backend)?;
        scratch.acc_rhs.clear();
        scratch.acc_rhs.resize(dim, 0.0);
        task.append_acc_seq(domain, first, &scratch.acc_rhs).map_err(backend)?;
        task.put_acc_name(next_acc, &constraint.name).map_err(backend)?;
        psd_accs.push((
            PsdConstraintId(u32::try_from(index).map_err(|_| overflow("PSD count"))?),
            next_acc,
            n,
        ));
        next_acc += 1;
    }

    let indicator_afes = append_indicators(prepared, task, &mut next_afe, &mut scratch)?;

    Ok(Meta {
        parameters: prepared.arena().parameter_snapshot(),
        signature,
        row_by_constraint,
        explicit_accs,
        psd_accs,
        detected_accs,
        indicator_afes,
        quadratic_objective: false,
        quadratic_rows,
    })
}

fn append_indicators(
    prepared: &LoweringContext<'_>,
    task: &mut TaskCB,
    next_afe: &mut i64,
    scratch: &mut TaskScratch,
) -> Result<Vec<(IndicatorConstraintId, i64)>, SolverError> {
    let constraints = prepared.constraints();
    let mut result = Vec::new();
    for (djc, (source, indicator)) in
        constraints.indicators().iter().enumerate().filter(|(_, c)| c.active).enumerate()
    {
        let djc = i64::try_from(djc).map_err(|_| overflow("DJC index"))?;
        let terms = prepared.require_linear(indicator.lhs, || {
            format!("indicator constraint {:?}", indicator.name)
        })?;
        let trigger_afe = *next_afe;
        let body_afe = trigger_afe + 1;
        result.push((
            IndicatorConstraintId(u32::try_from(source).map_err(|_| overflow("indicator ID"))?),
            body_afe,
        ));
        task.append_afes(2).map_err(backend)?;
        task.put_afe_f_entry(
            trigger_afe,
            index_i32(indicator.trigger.index(), "indicator trigger")?,
            1.0,
        )
        .map_err(backend)?;
        put_afe(task, body_afe, &terms, scratch)?;
        *next_afe += 2;

        let zero = task.append_rzero_domain(1).map_err(backend)?;
        let mut domains = vec![zero];
        let mut afes = vec![trigger_afe];
        let mut shifts = vec![f64::from(u8::from(indicator.active_value))];
        if let Some((sense, rhs)) = indicator.as_single() {
            let domain = match sense {
                Sense::Eq => task.append_rzero_domain(1),
                Sense::Ge => task.append_rplus_domain(1),
                Sense::Le => task.append_rminus_domain(1),
            }
            .map_err(backend)?;
            domains.push(domain);
            afes.push(body_afe);
            shifts.push(rhs);
        } else if indicator.is_range() {
            domains.push(task.append_rplus_domain(1).map_err(backend)?);
            afes.push(body_afe);
            shifts.push(indicator.lower);
            domains.push(task.append_rminus_domain(1).map_err(backend)?);
            afes.push(body_afe);
            shifts.push(indicator.upper);
        }
        // Inactive clause: trigger = 1-active_value.
        domains.push(zero);
        afes.push(trigger_afe);
        shifts.push(f64::from(u8::from(!indicator.active_value)));
        let active_domains = i64::try_from(domains.len() - 1).map_err(|_| overflow("DJC term"))?;
        task.append_djcs(1).map_err(backend)?;
        task.put_djc(djc, &domains, &afes, &shifts, &[active_domains, 1]).map_err(backend)?;
        task.put_djc_name(djc, &indicator.name).map_err(backend)?;
    }
    Ok(result)
}

fn append_soc(
    task: &mut TaskCB,
    form: &oximo_core::SocForm,
    next_afe: &mut i64,
    scratch: &mut TaskScratch,
) -> Result<usize, SolverError> {
    let dim = form.dimension();
    task.append_afes(i64::try_from(dim).map_err(|_| overflow("SOC dimension"))?)
        .map_err(backend)?;
    let first = *next_afe;
    for (offset, terms) in form.components().enumerate() {
        put_afe(
            task,
            first + i64::try_from(offset).map_err(|_| overflow("AFE index"))?,
            terms,
            scratch,
        )?;
    }
    let size = i64::try_from(dim).map_err(|_| overflow("SOC dimension"))?;

    // MOSEK's rotated domain is `2 x0 x1 >= ||x2:||^2`.
    let domain = if form.head.is_rotated() {
        task.append_r_quadratic_cone_domain(size)
    } else {
        task.append_quadratic_cone_domain(size)
    }
    .map_err(backend)?;
    scratch.acc_rhs.clear();
    scratch.acc_rhs.resize(dim, 0.0);
    task.append_acc_seq(domain, first, &scratch.acc_rhs).map_err(backend)?;
    *next_afe += i64::try_from(dim).map_err(|_| overflow("AFE count"))?;
    Ok(dim)
}

fn put_afe(
    task: &mut TaskCB,
    afe: i64,
    terms: &LinearTerms<'_>,
    scratch: &mut TaskScratch,
) -> Result<(), SolverError> {
    fill_linear_buffers(terms.coeffs.as_ref(), scratch)?;
    task.put_afe_f_row(afe, &scratch.indices, &scratch.values).map_err(backend)?;
    task.put_afe_g(afe, terms.constant).map_err(backend)
}

#[expect(clippy::too_many_lines, reason = "one numeric update case per native source kind")]
pub(crate) fn refresh_task(
    prepared: &LoweringContext<'_>,
    change: &oximo_solver::resident::PreparationChange,
    task: &mut TaskCB,
    meta: &mut Meta,
) -> Result<bool, SolverError> {
    use oximo_core::ParameterTarget;
    use oximo_solver::resident::PreparationChange;
    if matches!(change, PreparationChange::Full) {
        return Ok(false);
    }
    let mut scratch = TaskScratch::default();
    if let PreparationChange::Selected(targets) = change {
        if !meta.detected_accs.is_empty()
            && targets.iter().any(|t| matches!(t, ParameterTarget::VariableBound(_)))
        {
            return Ok(false);
        }
        for target in targets {
            match target {
                ParameterTarget::Objective => {
                    let q = match prepared.objective() {
                        Some(o) => prepared.require_quadratic(o.expr, || "the objective".into())?,
                        None => oximo_solver::prepare::Extracted::Owned(QuadraticTerms::default()),
                    };
                    let mut costs = vec![0.0; prepared.variables().len()];
                    for &(id, c) in q.linear() {
                        costs[id.index()] = c;
                    }
                    task.put_c_slice(0, index_i32(costs.len(), "variable count")?, &costs)
                        .map_err(backend)?;
                    task.put_cfix(q.constant()).map_err(backend)?;
                    fill_q_triplets(&q, &mut scratch)?;
                    task.put_q_obj(&scratch.indices, &scratch.columns, &scratch.values)
                        .map_err(backend)?;
                    meta.quadratic_objective = !q.quadratic().is_empty();
                }
                ParameterTarget::VariableBound(id) => {
                    let v = &prepared.variables()[id.index()];
                    let (key, lower, upper) = bounds(v.lb, v.ub);
                    task.put_var_bound(index_i32(id.index(), "variable")?, key, lower, upper)
                        .map_err(backend)?;
                }
                ParameterTarget::Algebraic(id) => {
                    let row = &prepared.constraints().algebraic()[id.index()];
                    let q = prepared
                        .require_quadratic(row.lhs, || format!("constraint {:?}", row.name))?;
                    let form =
                        oximo_core::__detect_soc_from_quadratic(prepared.variables(), row, &q);
                    if let Some((_, acc, dim, kind)) =
                        meta.detected_accs.iter().find(|(source, ..)| source == id)
                    {
                        let Some(form) = form else {
                            return Ok(false);
                        };
                        if !refresh_soc(task, *acc, *dim, *kind, &form, &mut scratch)? {
                            return Ok(false);
                        }
                    } else {
                        if form.is_some() {
                            return Ok(false);
                        }
                        let Some(native) = meta.row_by_constraint[id.index()] else {
                            return Ok(false);
                        };
                        put_linear_row(task, native, q.linear(), &mut scratch)?;
                        let (key, lower, upper) =
                            bounds(row.lower - q.constant(), row.upper - q.constant());
                        task.put_con_bound(native, key, lower, upper).map_err(backend)?;
                        fill_q_triplets(&q, &mut scratch)?;
                        task.put_q_con_k(
                            native,
                            &scratch.indices,
                            &scratch.columns,
                            &scratch.values,
                        )
                        .map_err(backend)?;
                        if q.quadratic().is_empty() {
                            meta.quadratic_rows.remove(&id.index());
                        } else {
                            meta.quadratic_rows.insert(id.index());
                        }
                    }
                }
                ParameterTarget::SecondOrderCone(id) => {
                    if !prepared.constraints().second_order_cones()[id.index()].active {
                        continue;
                    }
                    let Some((_, acc, dim, kind)) =
                        meta.explicit_accs.iter().find(|(source, ..)| source == id)
                    else {
                        return Ok(false);
                    };
                    {
                        let form = prepared.explicit_soc(
                            &prepared.constraints().second_order_cones()[id.index()],
                        )?;
                        if !refresh_soc(task, *acc, *dim, *kind, &form, &mut scratch)? {
                            return Ok(false);
                        }
                    }
                }
                ParameterTarget::PositiveSemidefinite(id) => {
                    if !prepared.constraints().positive_semidefinite()[id.index()].active {
                        continue;
                    }
                    let Some((_, acc, side)) =
                        meta.psd_accs.iter().find(|(source, _, _)| source == id)
                    else {
                        return Ok(false);
                    };
                    {
                        let matrix = prepared.explicit_psd(
                            &prepared.constraints().positive_semidefinite()[id.index()],
                        )?;
                        if matrix.side_dimension() != *side {
                            return Ok(false);
                        }
                        let mut afes = vec![0; oximo_core::triangle_len(*side)];
                        task.get_acc_afe_idx_list(*acc, &mut afes).map_err(backend)?;
                        for (afe, (k, scale)) in afes
                            .into_iter()
                            .zip(svec_coordinates(*side, PsdTriangleOrder::LowerColumn))
                        {
                            let entry = &matrix.upper_triangle()[k];
                            let scaled = LinearTerms {
                                coeffs: entry
                                    .coeffs
                                    .iter()
                                    .map(|&(id, c)| (id, scale * c))
                                    .collect::<Vec<_>>()
                                    .into(),
                                constant: scale * entry.constant,
                            };
                            put_afe(task, afe, &scaled, &mut scratch)?;
                        }
                    }
                }
                ParameterTarget::Indicator(id) => {
                    if !prepared.constraints().indicators()[id.index()].active {
                        continue;
                    }
                    let Some((_, afe)) =
                        meta.indicator_afes.iter().find(|(source, _)| source == id)
                    else {
                        return Ok(false);
                    };
                    {
                        let row = &prepared.constraints().indicators()[id.index()];
                        let terms = prepared
                            .require_linear(row.lhs, || format!("indicator {:?}", row.name))?;
                        put_afe(task, *afe, &terms, &mut scratch)?;
                    }
                }
                _ => return Ok(false),
            }
        }
    }
    meta.signature = prepared.signature();
    meta.parameters = prepared.arena().parameter_snapshot();
    Ok(true)
}

fn refresh_soc(
    task: &mut TaskCB,
    acc: i64,
    dimension: usize,
    kind: SocKind,
    form: &oximo_core::SocForm,
    scratch: &mut TaskScratch,
) -> Result<bool, SolverError> {
    if dimension != form.dimension() || kind != form.kind() {
        return Ok(false);
    }
    let mut afes = vec![0; dimension];
    task.get_acc_afe_idx_list(acc, &mut afes).map_err(backend)?;
    for (afe, terms) in afes.into_iter().zip(form.components()) {
        put_afe(task, afe, terms, scratch)?;
    }
    Ok(true)
}

fn put_linear_row(
    task: &mut TaskCB,
    row: i32,
    terms: &[(VarId, f64)],
    scratch: &mut TaskScratch,
) -> Result<(), SolverError> {
    fill_linear_buffers(terms, scratch)?;
    task.put_a_row(row, &scratch.indices, &scratch.values).map_err(backend)
}

fn fill_linear_buffers(
    terms: &[(VarId, f64)],
    scratch: &mut TaskScratch,
) -> Result<(), SolverError> {
    scratch.indices.clear();
    scratch.values.clear();
    scratch.indices.reserve(terms.len().saturating_sub(scratch.indices.capacity()));
    scratch.values.reserve(terms.len().saturating_sub(scratch.values.capacity()));
    for &(variable, value) in terms {
        scratch.indices.push(index_i32(variable.index(), "variable")?);
        scratch.values.push(value);
    }
    Ok(())
}

fn put_q_objective(
    task: &mut TaskCB,
    terms: &QuadraticTerms,
    scratch: &mut TaskScratch,
) -> Result<(), SolverError> {
    if terms.quadratic().is_empty() {
        return Ok(());
    }
    fill_q_triplets(terms, scratch)?;
    task.put_q_obj(&scratch.indices, &scratch.columns, &scratch.values).map_err(backend)
}

fn put_q_constraint(
    task: &mut TaskCB,
    row: i32,
    terms: &QuadraticTerms,
    scratch: &mut TaskScratch,
) -> Result<(), SolverError> {
    if terms.quadratic().is_empty() {
        return Ok(());
    }
    fill_q_triplets(terms, scratch)?;
    task.put_q_con_k(row, &scratch.indices, &scratch.columns, &scratch.values).map_err(backend)
}

fn fill_q_triplets(terms: &QuadraticTerms, scratch: &mut TaskScratch) -> Result<(), SolverError> {
    scratch.indices.clear();
    scratch.columns.clear();
    scratch.values.clear();
    let len = terms.quadratic().len();
    scratch.indices.reserve(len.saturating_sub(scratch.indices.capacity()));
    scratch.columns.reserve(len.saturating_sub(scratch.columns.capacity()));
    scratch.values.reserve(len.saturating_sub(scratch.values.capacity()));
    for entry in terms.checked_hessian_entries() {
        let (row, column, value) = entry?;
        scratch.indices.push(index_i32(row.index(), "variable")?);
        scratch.columns.push(index_i32(column.index(), "variable")?);
        scratch.values.push(value);
    }
    Ok(())
}

fn extract_result(
    model: &ModelCore,
    task: &TaskCB,
    meta: &Meta,
    trm: i32,
    elapsed: Duration,
) -> Result<SolverResult, SolverError> {
    let mixed_integer = meta.signature.has_discrete_variables();
    let solution_type = select_solution(task, mixed_integer);
    let solution_status = task.get_sol_sta(solution_type).unwrap_or(Solsta::UNKNOWN);
    let problem_status = task.get_pro_sta(solution_type).unwrap_or(Prosta::UNKNOWN);
    let termination = map_status(solution_status, problem_status, trm);
    let solution_defined = task.solution_def(solution_type).unwrap_or(false);
    let has_point = solution_defined && has_primal_solution(solution_status);
    let has_dual = !mixed_integer && solution_defined && has_dual_solution(solution_status);

    let variables = model.resolved_variables();
    let mut solutions = Vec::new();
    let mut dual = SolutionValues::default();
    let mut soc_dual = oximo_solver::SocDuals::new();
    let mut psd_dual = FxHashMap::default();
    let maximize = model.objective().as_ref().is_some_and(|o| o.sense == ObjectiveSense::Maximize);
    let mut reduced_costs = SolutionValues::default();
    if has_point {
        let mut values = vec![0.0; variables.len()];
        task.get_xx(solution_type, &mut values).map_err(backend)?;
        let primal = oximo_solver::reconstruct::project_owned_primal(values, variables.len())
            .unwrap_or_default();
        let objective = task.get_primal_obj(solution_type).ok().filter(|value| value.is_finite());
        solutions.push(SolutionPoint {
            model_id: model.id(),
            primal,
            objective,
            parameters: meta.parameters.clone(),
        });
    }
    if has_dual {
        collect_continuous_duals(
            task,
            solution_type,
            meta,
            variables.len(),
            &mut dual,
            &mut reduced_costs,
        )?;
        collect_continuous_soc_duals(task, solution_type, meta, maximize, &mut soc_dual);
        for &(id, acc, n) in &meta.psd_accs {
            let mut values = vec![0.0; oximo_core::triangle_len(n)];
            if task.get_acc_dot_y(solution_type, acc, &mut values).is_ok() {
                // MOSEK returns objective-signed ACC multipliers. Restore the
                // objective-independent PSD cone multiplier used by oximo.
                if maximize {
                    for value in &mut values {
                        *value = -*value;
                    }
                }
                if let Some(matrix) = unpack_svec(n, &values, PsdTriangleOrder::LowerColumn) {
                    psd_dual.insert(id, matrix);
                }
            }
        }
    }

    let bound_defined = mixed_integer
        && task.get_int_inf(Iinfitem::MIO_OBJ_BOUND_DEFINED).is_ok_and(|defined| defined != 0);
    let best_bound = bound_defined
        .then(|| task.get_dou_inf(Dinfitem::MIO_OBJ_BOUND).ok())
        .flatten()
        .filter(|value| value.is_finite());
    let iterations = iteration_count(task, mixed_integer);
    let node_count = mixed_integer
        .then(|| task.get_int_inf(Iinfitem::MIO_NUM_SOLVED_NODES).ok())
        .flatten()
        .and_then(|count| u64::try_from(count).ok());
    let dual_status = if has_dual { DualStatus::FeasiblePoint } else { DualStatus::NoSolution };
    let (mut major, mut minor, mut revision) = (0, 0, 0);
    let solver_version = mosek::get_version(&mut major, &mut minor, &mut revision)
        .ok()
        .map(|()| format!("{major}.{minor}.{revision}").into());
    Ok(finalize_result(
        SolverResult {
            semantic_dual: FxHashMap::default(),
            model_id: model.id(),
            termination,
            primal_status: PrimalStatus::NoSolution,
            dual_status,
            solutions,
            dual,
            soc_dual,
            psd_dual,
            reduced_costs,
            best_bound,
            gap: mixed_integer.then(|| task.get_dou_inf(Dinfitem::MIO_OBJ_REL_GAP).ok()).flatten(),
            solve_time: elapsed,
            iterations,
            node_count,
            raw_status: Some(
                format!("solution={solution_status}, problem={problem_status}, termination={trm}")
                    .into(),
            ),
            raw_log: None,
            solver_name: Some(crate::Mosek::NAME.into()),
            solver_version,
            parameters: meta.parameters.clone(),
        },
        model,
        variables.len(),
    ))
}

fn collect_continuous_duals(
    task: &TaskCB,
    solution_type: i32,
    meta: &Meta,
    num_variables: usize,
    dual: &mut SolutionValues<ConstraintId>,
    reduced_costs: &mut SolutionValues<VarId>,
) -> Result<(), SolverError> {
    *dual = SolutionValues::missing(meta.row_by_constraint.len());
    *reduced_costs = SolutionValues::missing(num_variables);
    let num_rows = usize::try_from(task.get_num_con().map_err(backend)?)
        .map_err(|_| overflow("constraint"))?;
    let mut row_duals = vec![0.0; num_rows];
    task.get_y(solution_type, &mut row_duals).map_err(backend)?;
    for (id, row) in meta.row_by_constraint.iter().enumerate() {
        if let Some(row) = row
            && let Some(&value) = row_duals.get(usize::try_from(*row).unwrap_or(usize::MAX))
        {
            dual.set(
                ConstraintId(u32::try_from(id).map_err(|_| overflow("constraint"))?),
                Some(value),
            );
        }
    }

    let mut lower = vec![0.0; num_variables];
    let mut upper = vec![0.0; num_variables];
    task.get_slx(solution_type, &mut lower).map_err(backend)?;
    task.get_sux(solution_type, &mut upper).map_err(backend)?;
    for (index, (lower, upper)) in lower.into_iter().zip(upper).enumerate() {
        reduced_costs.set(
            VarId(u32::try_from(index).map_err(|_| overflow("variable"))?),
            Some(lower - upper),
        );
    }
    Ok(())
}

fn collect_continuous_soc_duals(
    task: &TaskCB,
    solution_type: i32,
    meta: &Meta,
    maximize: bool,
    soc_dual: &mut oximo_solver::SocDuals,
) {
    let mut dot_y = Vec::new();
    for &(id, acc, dim, _) in &meta.explicit_accs {
        dot_y.clear();
        dot_y.resize(dim, 0.0);
        if task.get_acc_dot_y(solution_type, acc, &mut dot_y).is_ok() {
            if maximize {
                for value in &mut dot_y {
                    *value = -*value;
                }
            }
            soc_dual.insert(id, &dot_y);
        }
    }
}

fn has_primal_solution(solution_status: i32) -> bool {
    matches!(
        solution_status,
        Solsta::OPTIMAL | Solsta::INTEGER_OPTIMAL | Solsta::PRIM_FEAS | Solsta::PRIM_AND_DUAL_FEAS
    )
}

fn has_dual_solution(solution_status: i32) -> bool {
    matches!(solution_status, Solsta::OPTIMAL | Solsta::DUAL_FEAS | Solsta::PRIM_AND_DUAL_FEAS)
}

fn select_solution(task: &TaskCB, mixed_integer: bool) -> i32 {
    if mixed_integer {
        return Soltype::ITG;
    }
    if task.solution_def(Soltype::ITR).unwrap_or(false) {
        Soltype::ITR
    } else if task.solution_def(Soltype::BAS).unwrap_or(false) {
        Soltype::BAS
    } else {
        Soltype::ITR
    }
}

fn iteration_count(task: &TaskCB, mixed_integer: bool) -> u64 {
    let nonnegative = |value: i64| u64::try_from(value.max(0)).unwrap_or(0);
    if mixed_integer {
        return [
            task.get_lint_inf(Liinfitem::MIO_INTPNT_ITER).unwrap_or(0),
            task.get_lint_inf(Liinfitem::MIO_SIMPLEX_ITER).unwrap_or(0),
        ]
        .into_iter()
        .map(nonnegative)
        .sum();
    }
    nonnegative(i64::from(task.get_int_inf(Iinfitem::INTPNT_ITER).unwrap_or(0)))
        + nonnegative(task.get_lint_inf(Liinfitem::SIMPLEX_ITER).unwrap_or(0))
}

fn map_status(solution: i32, problem: i32, trm: i32) -> TerminationStatus {
    if matches!(solution, Solsta::OPTIMAL | Solsta::INTEGER_OPTIMAL) {
        return TerminationStatus::Optimal;
    }
    if matches!(solution, Solsta::PRIM_INFEAS_CER)
        || matches!(problem, Prosta::PRIM_INFEAS | Prosta::PRIM_AND_DUAL_INFEAS)
    {
        return TerminationStatus::Infeasible;
    }
    if matches!(solution, Solsta::DUAL_INFEAS_CER) || problem == Prosta::DUAL_INFEAS {
        return TerminationStatus::Unbounded;
    }
    if problem == Prosta::PRIM_INFEAS_OR_UNBOUNDED {
        return TerminationStatus::InfeasibleOrUnbounded;
    }
    if matches!(solution, Solsta::PRIM_ILLPOSED_CER | Solsta::DUAL_ILLPOSED_CER)
        || problem == Prosta::ILL_POSED
    {
        return TerminationStatus::NumericError;
    }
    match trm {
        Rescode::TRM_MAX_TIME | Rescode::TRM_SERVER_MAX_TIME => TerminationStatus::TimeLimit,
        Rescode::TRM_MAX_ITERATIONS => TerminationStatus::IterationLimit,
        Rescode::TRM_MIO_NUM_BRANCHES => TerminationStatus::NodeLimit,
        Rescode::TRM_MIO_NUM_RELAXS => TerminationStatus::WorkLimit,
        Rescode::TRM_NUM_MAX_NUM_INT_SOLUTIONS => TerminationStatus::SolutionLimit,
        Rescode::TRM_OBJECTIVE_RANGE => TerminationStatus::ObjectiveLimit,
        Rescode::TRM_SERVER_MAX_MEMORY => TerminationStatus::MemoryLimit,
        Rescode::TRM_USER_CALLBACK | Rescode::TRM_LOST_RACE => TerminationStatus::Interrupted,
        Rescode::TRM_NUMERICAL_PROBLEM | Rescode::TRM_STALL => TerminationStatus::NumericError,
        _ if matches!(solution, Solsta::PRIM_FEAS | Solsta::PRIM_AND_DUAL_FEAS) => {
            TerminationStatus::Feasible
        }
        Rescode::OK => TerminationStatus::NotSolved,
        _ => TerminationStatus::Other(format!("MOSEK termination code {trm}")),
    }
}

fn bounds(lower: f64, upper: f64) -> (i32, f64, f64) {
    match (lower.is_finite(), upper.is_finite()) {
        (false, false) => (Boundkey::FR, 0.0, 0.0),
        (true, false) => (Boundkey::LO, lower, 0.0),
        (false, true) => (Boundkey::UP, 0.0, upper),
        (true, true) if lower.total_cmp(&upper).is_eq() => (Boundkey::FX, lower, upper),
        (true, true) => (Boundkey::RA, lower, upper),
    }
}

fn count_i32(count: usize, what: &str) -> Result<i32, SolverError> {
    i32::try_from(count).map_err(|_| overflow(what))
}

fn index_i32(index: usize, what: &str) -> Result<i32, SolverError> {
    i32::try_from(index).map_err(|_| overflow(what))
}

fn overflow(what: &str) -> SolverError {
    SolverError::Backend(format!("MOSEK: {what} count exceeds the native index range"))
}

fn backend(message: String) -> SolverError {
    SolverError::Backend(format!("MOSEK: {message}"))
}

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
#[expect(clippy::cast_precision_loss)]
#[allow(clippy::wildcard_imports)]
pub mod benchmark_support {
    use oximo_core::Model;
    use oximo_core::constraint::Relate;

    use super::*;

    /// Crossover candidate used only to size the preprocessing benchmark cases.
    pub const ROW_THRESHOLD: usize = 1_024;
    /// Crossover candidate used only to size the preprocessing benchmark cases.
    pub const SOC_THRESHOLD: usize = 1_024;

    pub fn row_model(rows: usize, degree: usize) -> Model {
        let model = Model::untyped("mosek_prepare_bench");
        let x = model.__var("x").lb(-5.0).ub(5.0).build();
        let y = model.__var("y").lb(-5.0).ub(5.0).build();
        let t = model.__var("t").lb(0.0).build();
        for i in 0..rows {
            let (lhs, rhs) = match degree {
                1 => ((x + 2.0 * y - t).into_dynamic(), i as f64 + 10.0),
                2 => (x.powi(2) + y, i as f64 + 10.0),
                _ => (x.powi(2) + y.powi(2) - t.powi(2), 0.0),
            };
            model.__add_constraint_auto(lhs.le(rhs));
        }
        model.__minimize(t);
        model
    }

    pub fn explicit_soc_model(count: usize) -> Model {
        let model = Model::untyped("mosek_explicit_soc_bench");
        let x = model.__var("x").build();
        let y = model.__var("y").build();
        let t = model.__var("t").lb(0.0).build();
        for i in 0..count {
            model.add_soc_constraint(format!("soc{i}"), [x, y], t);
        }
        model.__minimize(t);
        model
    }

    /// Build and destroy a complete native task, without optimization.
    pub fn translate(model: &ModelCore) -> Result<usize, SolverError> {
        let prepared = crate::Mosek::static_profile().prepare_checked(model)?;
        let built = build_task_prepared(model, &MosekOptions::default(), &prepared)?;
        std::hint::black_box(&built);
        Ok(model.num_variables())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapped_duplicate_affine_row_uploads_merged_coefficient() {
        use oximo_core::prelude::*;

        let model = Model::untyped("wrapped duplicate affine row");
        variable!(model, x);
        let row = constraint!(model, row, x <= 4.0);
        objective!(model, Min, x);

        let arena = model.__sum_context();
        let root = {
            let mut arena = arena.borrow_mut();
            let affine =
                arena.linear(vec![(x.var_id().unwrap(), 2.0), (x.var_id().unwrap(), -1.0)], 0.0);
            let zero = arena.constant(0.0);
            arena.push(oximo_expr::ExprNode::Add(vec![affine, zero].into()))
        };

        let expression = oximo_expr::Expr::new(root, arena).as_affine().unwrap();
        model.set_constraint_function(row, expression.into_function()).unwrap();
        let prepared = LoweringContext::new(&model).unwrap();
        let (task, _) = build_task_prepared(&model, &MosekOptions::default(), &prepared).unwrap();
        assert_eq!(task.get_aij(0, 0).unwrap(), 1.0);
    }

    #[test]
    fn native_hessian_upload_uses_checked_polynomial_conversion() {
        let terms = QuadraticTerms::from_coefficients(
            vec![(VarId(0), VarId(0), 3.0), (VarId(1), VarId(0), 5.0)],
            Vec::new(),
            0.0,
        )
        .unwrap();
        let mut scratch = TaskScratch::default();
        fill_q_triplets(&terms, &mut scratch).unwrap();
        assert_eq!(scratch.indices, [0, 1]);
        assert_eq!(scratch.columns, [0, 0]);
        assert_eq!(scratch.values, [6.0, 5.0]);

        let terms =
            QuadraticTerms::from_coefficients(vec![(VarId(0), VarId(0), 1e308)], Vec::new(), 0.0)
                .unwrap();
        assert!(matches!(
            fill_q_triplets(&terms, &mut scratch).unwrap_err(),
            SolverError::Hessian(error)
                if error.kind == oximo_expr::HessianConversionErrorKind::DiagonalOverflow
        ));
    }

    #[test]
    fn separates_primal_and_dual_solution_statuses() {
        assert!(has_primal_solution(Solsta::OPTIMAL));
        assert!(has_dual_solution(Solsta::OPTIMAL));
        assert!(has_primal_solution(Solsta::PRIM_FEAS));
        assert!(!has_dual_solution(Solsta::PRIM_FEAS));
        assert!(!has_primal_solution(Solsta::DUAL_FEAS));
        assert!(has_dual_solution(Solsta::DUAL_FEAS));
        assert!(has_primal_solution(Solsta::PRIM_AND_DUAL_FEAS));
        assert!(has_dual_solution(Solsta::PRIM_AND_DUAL_FEAS));
        assert!(has_primal_solution(Solsta::INTEGER_OPTIMAL));
        assert!(!has_dual_solution(Solsta::INTEGER_OPTIMAL));
    }

    #[test]
    fn maps_native_limit_and_failure_codes() {
        assert_eq!(
            map_status(Solsta::PRIM_FEAS, Prosta::UNKNOWN, Rescode::TRM_MAX_TIME),
            TerminationStatus::TimeLimit
        );
        assert_eq!(
            map_status(Solsta::PRIM_FEAS, Prosta::UNKNOWN, Rescode::TRM_MAX_ITERATIONS),
            TerminationStatus::IterationLimit
        );
        assert_eq!(
            map_status(Solsta::PRIM_FEAS, Prosta::UNKNOWN, Rescode::TRM_MIO_NUM_BRANCHES),
            TerminationStatus::NodeLimit
        );
        assert_eq!(
            map_status(Solsta::PRIM_FEAS, Prosta::UNKNOWN, Rescode::TRM_MIO_NUM_RELAXS),
            TerminationStatus::WorkLimit
        );
        assert_eq!(
            map_status(Solsta::PRIM_FEAS, Prosta::UNKNOWN, Rescode::TRM_NUM_MAX_NUM_INT_SOLUTIONS),
            TerminationStatus::SolutionLimit
        );
        assert_eq!(
            map_status(Solsta::PRIM_FEAS, Prosta::UNKNOWN, Rescode::TRM_SERVER_MAX_MEMORY),
            TerminationStatus::MemoryLimit
        );
        assert_eq!(
            map_status(Solsta::UNKNOWN, Prosta::UNKNOWN, Rescode::TRM_USER_CALLBACK),
            TerminationStatus::Interrupted
        );
        assert_eq!(
            map_status(Solsta::UNKNOWN, Prosta::ILL_POSED, Rescode::TRM_NUMERICAL_PROBLEM),
            TerminationStatus::NumericError
        );
    }

    #[test]
    fn maps_problem_certificates() {
        assert_eq!(
            map_status(Solsta::UNKNOWN, Prosta::PRIM_INFEAS, Rescode::OK),
            TerminationStatus::Infeasible
        );
        assert_eq!(
            map_status(Solsta::UNKNOWN, Prosta::DUAL_INFEAS, Rescode::OK),
            TerminationStatus::Unbounded
        );
        assert_eq!(
            map_status(Solsta::UNKNOWN, Prosta::PRIM_INFEAS_OR_UNBOUNDED, Rescode::OK),
            TerminationStatus::InfeasibleOrUnbounded
        );
    }
    #[test]
    fn refresh_rebuilds_for_a_missing_active_soc_mapping() {
        use oximo_core::prelude::*;
        use oximo_solver::resident::PreparationChange;
        let m = Model::untyped("missing active SOC mapping");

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
        let (mut task, mut meta) =
            build_task_prepared(&m, &MosekOptions::default(), &prepared).unwrap();
        meta.explicit_accs.clear();
        assert!(!refresh_task(&prepared, &change, &mut task, &mut meta).unwrap());
    }

    #[test]
    #[expect(clippy::many_single_char_names)]
    fn soc_refresh_rebuilds_when_the_cone_kind_changes_at_equal_dimension() {
        use oximo_core::prelude::*;

        let standard = Model::untyped("standard cone");
        variable!(standard, x);
        variable!(standard, y);
        variable!(standard, t >= 0.0);
        standard.add_soc_constraint("cone", [x, y], t);
        objective!(standard, Min, t);

        let rotated = Model::untyped("rotated cone");
        variable!(rotated, x);
        variable!(rotated, u >= 0.0);
        variable!(rotated, v >= 0.0);
        rotated.add_rotated_soc_constraint("cone", [x], u, v);
        objective!(rotated, Min, u + v);

        let prepared = LoweringContext::new(&standard).unwrap();
        let (mut task, meta) =
            build_task_prepared(&standard, &MosekOptions::default(), &prepared).unwrap();
        let (_, acc, dim, kind) = meta.explicit_accs[0];
        assert_eq!(kind, SocKind::Standard);

        let mut scratch = TaskScratch::default();
        let same = prepared.explicit_soc(&prepared.constraints().second_order_cones()[0]).unwrap();
        assert!(refresh_soc(&mut task, acc, dim, kind, &same, &mut scratch).unwrap());

        let other = LoweringContext::new(&rotated).unwrap();
        let swapped = other.explicit_soc(&other.constraints().second_order_cones()[0]).unwrap();
        assert_eq!(swapped.dimension(), dim);
        assert!(!refresh_soc(&mut task, acc, dim, kind, &swapped, &mut scratch).unwrap());
    }
}
