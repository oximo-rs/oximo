use oximo_core::ModelCore;
use oximo_solver::SolutionValues;
use oximo_solver::prepare::{LoweringContext, PreparedExpressions};
use oximo_solver::reconstruct::{finalize_result, require_active_dual_evidence};
use std::borrow::Cow;
use std::fmt::Write as FmtWrite;
use std::process::Stdio;
use std::time::Instant;
use std::{fs, io};

use oximo_core::{
    AlgebraicConstraint, ConstraintId, Domain, ModelId, ModelMismatchError, Objective,
    ObjectiveSense, ResolvedVariable, Sense, SocConstraint, SocConstraintId, SocForm, VarId,
};
use oximo_expr::{
    BinaryOp, CENTROPY_Z, ConstantValues, ExprArena, ExprId, ExprNode, LinearTerms, UnaryOp,
};
use oximo_solver::{
    DualStatus, Iis, PrimalStatus, SolutionPoint, SolverError, SolverResult, TerminationStatus,
    VarBoundKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::BaronOptions;
use crate::options::write_options;

const RES_NAME: &str = "res.lst";
const TIM_NAME: &str = "tim.lst";
const BAR_NAME: &str = "problem.bar";

/// Write `model` to a temporary BARON `.bar` file, execute the `baron`
/// executable, and return the parsed [`SolverResult`].
///
/// `exec` is an optional override for the BARON executable path. `None` uses
/// `"baron"` resolved from `PATH`. [`BaronOptions::baron_path`] takes precedence
/// over `exec`.
///
/// # Errors
///
/// Returns [`SolverError`] on constructs BARON's `.bar` format cannot represent
/// (e.g. `tan`, `atan2`, semicontinuous/semi-integer variables), a missing BARON
/// executable, a BARON run that produced no times file, or I/O failures.
///
/// # Panics
///
/// Panics if variable indices overflow `u32`.
pub fn solve(
    model: &ModelCore,
    opts: &BaronOptions,
    exec: Option<&str>,
) -> Result<SolverResult, SolverError> {
    let prepared =
        oximo_solver::Solver::profile(&crate::Baron::default(), opts).prepare_checked(model)?;
    let sense = model.objective().as_ref().map_or(ObjectiveSense::Minimize, |o| o.sense);
    let parameters = prepared.arena().parameter_snapshot();
    let (bar, var_order, con_order, soc_order, soc_forms) =
        build_bar_prepared(model, &prepared, opts).map_err(translation_rejection)?;
    let run = run_baron(&bar, opts, exec)?;
    let mut result = parse_solution(
        &run.tim,
        &run.res,
        sense,
        run.elapsed,
        run.raw_log,
        &var_order,
        &con_order,
        &soc_order,
        &soc_forms,
        model.id(),
        &parameters,
    );

    debug_assert!(result.dual.slot_count() <= model.constraints().algebraic().len());
    debug_assert!(result.soc_dual.slot_count() <= model.num_soc_constraints());
    debug_assert!(result.reduced_costs.slot_count() <= var_order.len());

    require_active_dual_evidence(
        &mut result,
        con_order.iter().copied(),
        prepared.constraints().second_order_cones(),
    );
    Ok(finalize_result(result, model, var_order.len()))
}

/// Build `model`, run BARON with IIS search enabled, and when BARON reports the
/// model infeasible, parse the irreducible infeasible subsystem it prints in the
/// results file.
///
/// If the caller has not set `CompIIS`, it is enabled (`CompIIS: 1`). A user-chosen
/// `CompIIS` algorithm is left untouched.
///
/// # Errors
///
/// Returns a [`SolverError`] on the same conditions as [`solve`], or when the model is
/// not infeasible (there is nothing to diagnose).
///
/// # Panics
///
/// Panics if variable indices overflow `u32`.
pub fn compute_iis(
    model: &ModelCore,
    opts: &BaronOptions,
    exec: Option<&str>,
) -> Result<Iis, SolverError> {
    let prepared =
        oximo_solver::Solver::profile(&crate::Baron::default(), opts).prepare_checked(model)?;

    let iis_opts = if opts.has_comp_iis() { opts.clone() } else { opts.clone().comp_iis(1) };
    let (bar, _var_order, _con_order, _soc_order, _soc_bounds) =
        build_bar_prepared(model, &prepared, &iis_opts).map_err(translation_rejection)?;
    let run = run_baron(&bar, &iis_opts, exec)?;

    let termination = map_status(&run.res, tim_model_status(&run.tim));
    if !termination.is_infeasible() {
        return Err(SolverError::Backend(format!(
            "cannot compute an IIS: model is not infeasible ({termination:?})"
        )));
    }

    let iis = parse_iis(&run.res);
    if iis.is_empty() {
        return Err(SolverError::Backend(
            "BARON reported the model infeasible but emitted no IIS block \
             (CompIIS may have failed or been unable to isolate a subsystem)"
                .to_string(),
        ));
    }
    Ok(iis)
}

/// The text files BARON leaves in its working directory after a run.
struct BaronRun {
    /// Contents of the times file (`tim.lst`): the single status line.
    tim: String,
    /// Contents of the results file (`res.lst`): the primal/dual blocks and, when
    /// `CompIIS` is on, the IIS listing.
    res: String,
    elapsed: std::time::Duration,
    /// Captured stdout/stderr, surfaced on failure (`None` when the run succeeded or
    /// output was streamed in verbose mode).
    raw_log: Option<String>,
}

/// Write `bar` to a fresh temp directory, execute BARON, read back its times and
/// results files, then remove the directory. Shared by [`solve`] and [`compute_iis`].
///
/// # Errors
///
/// Returns a [`SolverError`] if the temp directory or `.bar` file cannot be written,
/// the `baron` executable is missing, or BARON produced no times file (a syntax or
/// license error that never reached the solve).
fn run_baron(bar: &str, opts: &BaronOptions, exec: Option<&str>) -> Result<BaronRun, SolverError> {
    // - Temp directory. Created atomically under a random name, so concurrent
    //   solves never share a directory, even across processes. Removed on drop.
    let tmp = tempfile::Builder::new()
        .prefix("oximo_baron_")
        .tempdir()
        .map_err(|e| SolverError::Backend(format!("cannot create temp dir: {e}")))?;
    let tmp_dir = tmp.path();

    let bar_path = tmp_dir.join(BAR_NAME);
    fs::write(&bar_path, bar)
        .map_err(|e| SolverError::Backend(format!("cannot write .bar file: {e}")))?;

    // - Execute BARON.
    let baron_exec =
        opts.baron_path.as_deref().and_then(std::path::Path::to_str).or(exec).unwrap_or("baron");
    let verbose = opts.universal.verbose.unwrap_or(false);

    let started = Instant::now();
    let mut cmd = std::process::Command::new(baron_exec);
    cmd.arg(BAR_NAME);
    cmd.current_dir(tmp_dir);

    let launch_err = |e: io::Error| {
        if e.kind() == io::ErrorKind::NotFound {
            SolverError::Backend(format!(
                "BARON executable '{baron_exec}' not found. \
                Install BARON and ensure it is on PATH, or set the 'baron_path' option."
            ))
        } else {
            SolverError::Backend(format!("failed to launch BARON: {e}"))
        }
    };

    // When verbose, stream BARON's output to the terminal. Otherwise capture it
    // so we can surface it on failure.
    let (exit_ok, raw_log) = if verbose {
        let status =
            cmd.stdout(Stdio::inherit()).stderr(Stdio::inherit()).status().map_err(launch_err)?;
        (status.success(), None)
    } else {
        let out = cmd.output().map_err(launch_err)?;
        let log = if out.status.success() {
            None
        } else {
            let mut s = String::from_utf8_lossy(&out.stdout).into_owned();
            if !out.stderr.is_empty() {
                s.push('\n');
                s.push_str(&String::from_utf8_lossy(&out.stderr));
            }
            Some(s)
        };
        (out.status.success(), log)
    };
    let elapsed = started.elapsed();

    // - Parse the times file (status) and results file (primal).
    let tim_path = tmp_dir.join(TIM_NAME);
    if !tim_path.exists() {
        // BARON never reached the solve (syntax/license error). Surface its log.
        let detail = raw_log.unwrap_or_else(|| {
            if exit_ok {
                "BARON produced no times file and emitted no output.".to_string()
            } else {
                "BARON exited with a non-zero exit code and produced no times file.".to_string()
            }
        });
        return Err(SolverError::Backend(format!("BARON did not produce a solution.\n{detail}")));
    }

    let tim = fs::read_to_string(&tim_path)
        .map_err(|e| SolverError::Backend(format!("cannot read times file: {e}")))?;
    let res = fs::read_to_string(tmp_dir.join(RES_NAME)).unwrap_or_default();

    Ok(BaronRun { tim, res, elapsed, raw_log })
}

/// Everything `solve` needs from the `.bar` writer: the file text, the
/// variable declaration order (see [`write_var_declarations`]) used to decode
/// BARON's numeric solution-pool blocks, the constraint emit-order (see
/// [`write_equations`]) used to fold range duals back onto their
/// `ConstraintId`, the emitted SOC row order, and the affine members of each
/// active explicit cone, used to rescale its squared-row price to the cone
/// dual.
type BarParts =
    (String, Vec<VarId>, Vec<ConstraintId>, Vec<SocRowKey>, Vec<(SocConstraintId, SocForm)>);

/// Check the complete translation, including operator restrictions, without running BARON.
pub(crate) fn validate_model(model: &ModelCore, opts: &BaronOptions) -> Result<(), SolverError> {
    build_bar(model, opts).map(|_| ())
}

/// Build the `.bar` input. Constraint families BARON lacks (PSD, SOS,
/// indicators) are rejected by the profile before this runs.
fn build_bar(model: &ModelCore, opts: &BaronOptions) -> Result<BarParts, SolverError> {
    let prepared = LoweringContext::new(model)?;
    build_bar_prepared(model, &prepared, opts)
}

fn build_bar_prepared(
    model: &ModelCore,
    prepared: &LoweringContext<'_>,
    opts: &BaronOptions,
) -> Result<BarParts, SolverError> {
    let vars = prepared.variables();
    let model_constraints = prepared.constraints();
    let constraints = model_constraints.algebraic();
    let soc_forms = explicit_soc_forms(prepared, prepared.constraints().second_order_cones())?;
    let objective = prepared.objective();

    let mut bar = String::with_capacity(4096);
    write_options(&mut bar, opts, RES_NAME, TIM_NAME);
    let var_order = write_var_declarations(&mut bar, vars)?;
    write_bounds(&mut bar, vars);
    let convex_equation_ids = opts
        .convex_equation_handles()
        .iter()
        .map(|handle| {
            if handle.model_id() == model.id() {
                handle.try_row_id().ok_or_else(|| {
                    SolverError::Backend(
                        "BARON convex-equation assertion requires an algebraic row".into(),
                    )
                })
            } else {
                let mismatch = ModelMismatchError::new(model.id(), handle.model_id());
                Err(SolverError::Backend(format!(
                    "BARON convex-equation assertion has a {mismatch}"
                )))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let integer_vars: FxHashSet<VarId> = vars
        .iter()
        .filter(|v| matches!(v.domain, Domain::Binary | Domain::Integer))
        .map(|v| v.id)
        .collect();
    let is_integer = |v: VarId| integer_vars.contains(&v);
    let (con_order, soc_order) = write_equations(
        &mut bar,
        prepared,
        constraints,
        &soc_forms,
        &convex_equation_ids,
        &is_integer,
    )?;
    write_objective(&mut bar, prepared, objective, &is_integer)?;
    write_starting_point(&mut bar, vars);
    Ok((bar, var_order, con_order, soc_order, soc_forms))
}

/// The affine members of every active explicit cone, keyed by cone ID.
fn explicit_soc_forms(
    prepared: &PreparedExpressions,
    socs: &[SocConstraint],
) -> Result<Vec<(SocConstraintId, SocForm)>, SolverError> {
    socs.iter()
        .enumerate()
        .filter(|(_, soc)| soc.active)
        .map(|(index, soc)| {
            let id = SocConstraintId(u32::try_from(index).expect("SOC count overflow"));
            Ok((id, prepared.explicit_soc(soc)?))
        })
        .collect()
}

/// Whether an affine member has no variable with a nonzero coefficient.
fn is_constant(terms: &LinearTerms<'_>) -> bool {
    terms.coeffs.iter().all(|&(_, coefficient)| coefficient == 0.0)
}

/// The sign rows `head >= 0` of a squared cone lowering, with their name
/// suffixes.
fn soc_sign_rows<'f>(
    name: &str,
    form: &'f SocForm,
) -> Result<Vec<(&'static str, &'f LinearTerms<'static>)>, SolverError> {
    if form.components().all(is_constant) {
        return Err(SolverError::Backend(format!(
            "second-order cone {name:?} has no variables; BARON requires every constraint to \
             contain at least one variable"
        )));
    }
    let mut rows = Vec::with_capacity(form.head.component_count());
    for (suffix, head) in ["_sign", "_sign2"].into_iter().zip(form.head.iter()) {
        if !is_constant(head) {
            rows.push((suffix, head));
        } else if head.constant < 0.0 {
            return Err(SolverError::Backend(format!(
                "second-order cone {name:?} has the negative constant head {}, so it is empty",
                head.constant
            )));
        }
    }
    Ok(rows)
}

// - .bar writers

/// Emit the `BINARY_VARIABLES` / `INTEGER_VARIABLES` / `POSITIVE_VARIABLES` /
/// `VARIABLES` declaration sections.
///
/// Returns the variable `VarId`s in the order they are declared (binary,
/// integer, positive, free). BARON numbers variables 1-based in this order, so
/// the result maps "Variable no. `k`" back to a `VarId` when parsing the
/// enumerated solution pool.
fn write_var_declarations(
    bar: &mut String,
    vars: &[ResolvedVariable],
) -> Result<Vec<VarId>, SolverError> {
    let (mut bin, mut int, mut pos, mut free) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for v in vars {
        match v.domain {
            Domain::Binary => bin.push(v),
            Domain::Integer => int.push(v),
            // A continuous variable with a zero lower bound is exactly BARON's
            // POSITIVE_VARIABLES; everything else (free, negative, finite lb) is
            // a general VARIABLES with explicit bounds emitted below.
            Domain::Real if v.lb == 0.0 => pos.push(v),
            Domain::Real => free.push(v),
            Domain::SemiContinuous { .. } | Domain::SemiInteger { .. } => {
                return Err(SolverError::Backend(format!(
                    "variable x{} has a semicontinuous/semi-integer domain, \
                    which BARON's .bar format cannot represent",
                    v.id.index()
                )));
            }
        }
    }
    write_var_section(bar, "BINARY_VARIABLES", &bin);
    write_var_section(bar, "INTEGER_VARIABLES", &int);
    write_var_section(bar, "POSITIVE_VARIABLES", &pos);
    write_var_section(bar, "VARIABLES", &free);
    writeln!(bar).unwrap();
    let order = bin.iter().chain(&int).chain(&pos).chain(&free).map(|v| v.id).collect();
    Ok(order)
}

fn write_var_section(bar: &mut String, header: &str, vars: &[&ResolvedVariable]) {
    if vars.is_empty() {
        return;
    }
    write!(bar, "{header} ").unwrap();
    for (k, v) in vars.iter().enumerate() {
        if k > 0 {
            write!(bar, ", ").unwrap();
        }
        write!(bar, "x{}", v.id.index()).unwrap();
    }
    writeln!(bar, ";").unwrap();
}

fn write_bounds(bar: &mut String, vars: &[ResolvedVariable]) {
    let mut lo = String::new();
    let mut hi = String::new();
    for v in vars {
        let i = v.id.index();
        if let Some(lb) = lower_bound_to_emit(v) {
            writeln!(lo, "x{i}: {};", fmt(lb)).unwrap();
        }
        if let Some(ub) = upper_bound_to_emit(v) {
            writeln!(hi, "x{i}: {};", fmt(ub)).unwrap();
        }
    }
    if !lo.is_empty() {
        writeln!(bar, "LOWER_BOUNDS{{").unwrap();
        bar.push_str(&lo);
        writeln!(bar, "}}").unwrap();
        writeln!(bar).unwrap();
    }
    if !hi.is_empty() {
        writeln!(bar, "UPPER_BOUNDS{{").unwrap();
        bar.push_str(&hi);
        writeln!(bar, "}}").unwrap();
        writeln!(bar).unwrap();
    }
}

/// The lower bound to write, or `None` when it equals the implied default for
/// the variable's declaration section (so we avoid redundant lines).
fn lower_bound_to_emit(v: &ResolvedVariable) -> Option<f64> {
    if !v.lb.is_finite() {
        return None;
    }
    match v.domain {
        // Binary defaults to [0, 1]. Real with lb == 0 sits in POSITIVE_VARIABLES.
        Domain::Binary | Domain::Real if v.lb == 0.0 => None,
        _ => Some(v.lb),
    }
}

fn upper_bound_to_emit(v: &ResolvedVariable) -> Option<f64> {
    if !v.ub.is_finite() {
        return None;
    }
    match v.domain {
        // Binary defaults to an upper bound of 1. Only emit when overridden.
        Domain::Binary if (v.ub - 1.0).abs() < f64::EPSILON => None,
        _ => Some(v.ub),
    }
}

type EquationRow = (&'static str, &'static str, f64);

fn equation_rows(c: &AlgebraicConstraint) -> [Option<EquationRow>; 2] {
    oximo_solver::prepare::row_sides(c).map(|side| {
        side.map(|(sense, rhs)| {
            let suffix =
                if c.is_range() { if sense == Sense::Ge { "_lo" } else { "_hi" } } else { "" };
            let op = match sense {
                Sense::Le => "<=",
                Sense::Ge => ">=",
                Sense::Eq => "==",
            };
            (suffix, op, rhs)
        })
    })
}

/// Write the `EQUATIONS` block, returning the algebraic and active-SOC emit-order maps.
/// The `ConstraintId` behind each emitted equation, in BARON's 1-based
/// "Constraint no." order. BARON has no two-sided equation,
/// so a range emits two rows (`c{i}_lo`/`c{i}_hi`) that both map back
/// to the one `ConstraintId`. The dual parser folds them together so
/// positional indices stay correct.
fn write_equations(
    bar: &mut String,
    prepared: &PreparedExpressions,
    constraints: &[AlgebraicConstraint],
    socs: &[(SocConstraintId, SocForm)],
    convex_equation_ids: &[ConstraintId],
    is_integer: &dyn Fn(VarId) -> bool,
) -> Result<(Vec<ConstraintId>, Vec<SocRowKey>), SolverError> {
    let arena = prepared.arena();
    let mut emit_map: Vec<ConstraintId> = Vec::with_capacity(constraints.len());
    let mut soc_order = Vec::new();
    let mut names: Vec<String> = Vec::with_capacity(constraints.len() + 2 * socs.len());
    let mut bodies = String::new();

    for (i, c) in constraints.iter().enumerate() {
        let rows = equation_rows(c);
        if rows.iter().all(Option::is_none) {
            // Free `[-inf, +inf]` row
            continue;
        }
        // BARON rejects a constraint whose expression evaluates to a constant,
        // so surface a clear error instead of emitting an invalid `.bar`.
        if !expr_has_var(arena, c.lhs) {
            return Err(SolverError::Backend(format!(
                "constraint '{}' has no variables (its left-hand side is constant); \
                BARON requires every constraint to contain at least one variable",
                c.name
            )));
        }
        let id = ConstraintId(u32::try_from(i).expect("constraint count overflow"));
        for (suffix, op, rhs) in rows.into_iter().flatten() {
            names.push(format!("c{i}{suffix}"));
            emit_map.push(id);
            write!(bodies, "c{i}{suffix}: ").unwrap();
            write_constraint_body(&mut bodies, prepared, c.lhs, op, rhs, is_integer)?;
        }
    }

    let mut soc_rows = Vec::with_capacity(socs.len());
    for (id, form) in socs {
        let i = id.index();
        let signs = soc_sign_rows(&format!("soc{i}"), form)?;
        names.push(format!("soc{i}"));
        names.extend(signs.iter().map(|(suffix, _)| format!("soc{i}{suffix}")));
        // The quadratic row price and each head's sign-row price both feed the
        // cone dual.
        soc_order.push((*id, None));
        soc_order
            .extend(signs.iter().map(|(suffix, _)| (*id, Some(usize::from(*suffix == "_sign2")))));
        soc_rows.push((*id, form, signs));
    }
    let convex_names = convex_equation_names(constraints, convex_equation_ids)?;
    if names.is_empty() {
        return Ok((emit_map, soc_order));
    }

    writeln!(bar, "EQUATIONS {};", names.join(", ")).unwrap();
    if !convex_names.is_empty() {
        writeln!(bar, "CONVEX_EQUATIONS {};", convex_names.join(", ")).unwrap();
    }
    bar.push_str(&bodies);
    write_soc_rows(bar, &soc_rows)?;
    writeln!(bar).unwrap();
    Ok((emit_map, soc_order))
}

/// Resolve user-supplied algebraic IDs to the exact BARON row names emitted by
/// [`write_equations`]. A range becomes two BARON rows and is rejected: asserting
/// convexity for both sides is not implied by convexity of the combined range.
fn convex_equation_names(
    constraints: &[AlgebraicConstraint],
    requested: &[ConstraintId],
) -> Result<Vec<String>, SolverError> {
    let mut names = Vec::with_capacity(requested.len());
    for &id in requested {
        let Some(constraint) = constraints.get(id.index()) else {
            return Err(SolverError::Backend(format!(
                "BARON convex-equation assertion references unknown algebraic constraint {id:?}"
            )));
        };
        if !constraint.active {
            return Err(SolverError::Backend(format!(
                "BARON convex-equation assertion references inactive constraint '{}' ({id:?})",
                constraint.name
            )));
        }
        if constraint.is_range() {
            return Err(SolverError::Backend(format!(
                "BARON convex-equation assertion cannot mark two-sided range constraint '{}' \
                 ({id:?}); express it as separate single-sided constraints and mark only the \
                 convex sides",
                constraint.name
            )));
        }
        let Some((suffix, _, _)) = equation_rows(constraint).into_iter().flatten().next() else {
            return Err(SolverError::Backend(format!(
                "BARON convex-equation assertion references constraint '{}' ({id:?}), which \
                 emits no equation",
                constraint.name
            )));
        };
        names.push(format!("c{}{suffix}", id.index()));
    }
    Ok(names)
}

/// One active cone's emitted rows: the cone ID, its affine members and the
/// sign rows chosen by [`soc_sign_rows`].
type SocRows<'f> = (SocConstraintId, &'f SocForm, Vec<(&'static str, &'f LinearTerms<'static>)>);

/// Emit each explicit SOC constraint as a polynomial row plus sign rows.
///
/// Standard `||terms||_2 <= t`: `(term_1)^2 + ... - (t)^2 <= 0` and `t >= 0`.
/// Rotated `||terms||_2^2 <= 2 u v`: `(term_1)^2 + ... - 2 * (u) * (v) <= 0`
/// with `u >= 0` and `v >= 0`.
fn write_soc_rows(bar: &mut String, socs: &[SocRows<'_>]) -> Result<(), SolverError> {
    for (id, form, signs) in socs {
        let i = id.index();
        write!(bar, "soc{i}: ").unwrap();
        for (k, term) in form.terms.iter().enumerate() {
            if k > 0 {
                write!(bar, " + ").unwrap();
            }
            write!(bar, "(").unwrap();
            write_linear(bar, term, true)?;
            write!(bar, ")^2").unwrap();
        }
        match &form.head {
            oximo_core::SocHead::Standard(t) => {
                write!(bar, " - (").unwrap();
                write_linear(bar, t, true)?;
                writeln!(bar, ")^2 <= 0;").unwrap();
            }
            oximo_core::SocHead::Rotated(u, v) => {
                write!(bar, " - 2 * (").unwrap();
                write_linear(bar, u, true)?;
                write!(bar, ") * (").unwrap();
                write_linear(bar, v, true)?;
                writeln!(bar, ") <= 0;").unwrap();
            }
        }
        for (suffix, head) in signs {
            write!(bar, "soc{i}{suffix}: ").unwrap();
            write_linear(bar, head, true)?;
            writeln!(bar, " >= 0;").unwrap();
        }
    }
    Ok(())
}

/// Emit one constraint body `<lhs> <op> <rhs>;`. Linear constraints fold the
/// constant into the RHS (canonical `lhs <op> rhs`). Nonlinear ones emit the
/// full LHS and keep the original RHS.
fn write_constraint_body(
    bar: &mut String,
    prepared: &PreparedExpressions,
    lhs: ExprId,
    op: &str,
    rhs: f64,
    is_integer: &dyn Fn(VarId) -> bool,
) -> Result<(), SolverError> {
    let arena = prepared.arena();
    if let Some(t) = prepared.linear(lhs) {
        let adjusted_rhs = rhs - t.constant;
        check_finite(adjusted_rhs)?;
        write_linear(bar, &t, false)?;
        writeln!(bar, " {op} {};", fmt(adjusted_rhs)).unwrap();
    } else {
        write_bar_expr(bar, arena, lhs, &ConstantValues::default(), is_integer)?;
        writeln!(bar, " {op} {};", fmt(rhs)).unwrap();
    }
    Ok(())
}

fn write_objective(
    bar: &mut String,
    prepared: &PreparedExpressions,
    objective: Option<&Objective>,
    is_integer: &dyn Fn(VarId) -> bool,
) -> Result<(), SolverError> {
    let arena = prepared.arena();
    write!(bar, "OBJ: ").unwrap();
    match objective {
        // BARON requires an objective. A feasibility problem minimizes a constant.
        None => writeln!(bar, "minimize 0;").unwrap(),
        Some(o) => {
            let kw = match o.sense {
                ObjectiveSense::Minimize => "minimize",
                ObjectiveSense::Maximize => "maximize",
            };
            write!(bar, "{kw} ").unwrap();
            if let Some(t) = prepared.linear(o.expr) {
                write_linear(bar, &t, true)?;
            } else {
                write_bar_expr(bar, arena, o.expr, &ConstantValues::default(), is_integer)?;
            }
            writeln!(bar, ";").unwrap();
        }
    }
    writeln!(bar).unwrap();
    Ok(())
}

fn write_starting_point(bar: &mut String, vars: &[ResolvedVariable]) {
    if !vars.iter().any(|v| v.initial.is_some()) {
        return;
    }
    writeln!(bar, "STARTING_POINT{{").unwrap();
    for v in vars {
        if let Some(val) = v.initial {
            writeln!(bar, "x{}: {};", v.id.index(), fmt(val)).unwrap();
        }
    }
    writeln!(bar, "}}").unwrap();
    writeln!(bar).unwrap();
}

/// Append the linear expression `t` to `bar` as a standalone BARON expression.
fn write_linear(
    bar: &mut String,
    t: &LinearTerms<'_>,
    include_constant: bool,
) -> Result<(), SolverError> {
    check_finite(t.constant)?;
    let mut first = true;
    for &(v, coef) in t.coeffs.iter() {
        if coef == 0.0 {
            continue;
        }
        check_finite(coef)?;
        let idx = v.index();
        if first {
            write!(bar, "{}*x{idx}", fmt(coef)).unwrap();
            first = false;
        } else if coef < 0.0 {
            write!(bar, " - {}*x{idx}", fmt(-coef)).unwrap();
        } else {
            write!(bar, " + {}*x{idx}", fmt(coef)).unwrap();
        }
    }
    if include_constant && t.constant != 0.0 {
        if first {
            write!(bar, "{}", fmt(t.constant)).unwrap();
            first = false;
        } else if t.constant < 0.0 {
            write!(bar, " - {}", fmt(-t.constant)).unwrap();
        } else {
            write!(bar, " + {}", fmt(t.constant)).unwrap();
        }
    }
    if first {
        write!(bar, "0").unwrap();
    }
    Ok(())
}

/// Check if a value is finite.
/// BARON reports optimal solutions for models with undefined or infinite numbers.
fn check_finite(value: f64) -> Result<(), SolverError> {
    if value.is_finite() {
        return Ok(());
    }

    Err(SolverError::Backend(format!("a constant or coefficient has the value {value}")))
}

/// Stack-safe infix printer for a BARON-compatible expression.
#[expect(clippy::too_many_lines, reason = "exhaustive stack machine preserves BARON formatting")]
fn write_bar_expr(
    bar: &mut String,
    arena: &ExprArena,
    id: ExprId,
    constants: &ConstantValues,
    is_integer: &dyn Fn(VarId) -> bool,
) -> Result<(), SolverError> {
    enum Task {
        Node(ExprId),
        Text(&'static str),
        Constant(f64),
        BinaryRight(ExprId, bool),
    }
    let mut pending = vec![Task::Node(id)];
    while let Some(task) = pending.pop() {
        let mut id = match task {
            Task::Text(text) => {
                bar.push_str(text);
                continue;
            }
            Task::Constant(value) => {
                write_bar_constant(bar, value);
                continue;
            }
            Task::BinaryRight(right, product) => {
                bar.push_str(if product { " * " } else { " + " });
                pending.push(Task::Text(")"));
                right
            }
            Task::Node(id) => id,
        };
        loop {
            if let Some(value) = constants.value(arena, id) {
                check_finite(value)?;
                write_bar_constant(bar, value);

                break;
            }

            match arena.get(id) {
                ExprNode::Var(v) => write!(bar, "x{}", v.index()).unwrap(),
                ExprNode::Const(_) | ExprNode::Param(_) => unreachable!("written above"),
                ExprNode::Linear { coeffs, constant } => {
                    bar.push('(');
                    write_linear(bar, &LinearTerms::borrowed(coeffs, *constant), true)?;
                    bar.push(')');
                }
                ExprNode::Quadratic(q) => {
                    bar.push('(');
                    write_linear(bar, &LinearTerms::borrowed(q.linear(), q.constant()), true)?;
                    for (a, b, c) in q.quadratic().iter().copied() {
                        check_finite(c)?;
                        write!(bar, " + ({} * x{} * x{})", fmt(c), a.index(), b.index()).unwrap();
                    }
                    bar.push(')');
                }
                ExprNode::Add(children) | ExprNode::Mul(children) => {
                    let separator =
                        if matches!(arena.get(id), ExprNode::Add(_)) { " + " } else { " * " };
                    bar.push('(');
                    if children.len() == 2 {
                        pending.push(Task::BinaryRight(
                            children[1],
                            matches!(arena.get(id), ExprNode::Mul(_)),
                        ));
                        id = children[0];
                        continue;
                    }
                    pending.push(Task::Text(")"));
                    for (index, child) in children.iter().enumerate().rev() {
                        pending.push(Task::Node(*child));
                        if index > 0 {
                            pending.push(Task::Text(separator));
                        }
                    }
                }
                ExprNode::Pow(base, exponent) => {
                    check_power(constants, arena, *base, *exponent, is_integer)?;
                    bar.push('(');
                    pending.extend([
                        Task::Text(")"),
                        Task::Node(*exponent),
                        Task::Text(" ^ "),
                        Task::Node(*base),
                    ]);
                }
                ExprNode::Div(num, den) => {
                    if constant_argument(constants, arena, *den) == Some(0.0) {
                        return Err(division_by_zero());
                    }
                    bar.push('(');
                    pending.extend([
                        Task::Text(")"),
                        Task::Node(*den),
                        Task::Text(" / "),
                        Task::Node(*num),
                    ]);
                }
                ExprNode::Unary(op, child) => {
                    let (prefix, suffix) = match op {
                        UnaryOp::Neg => ("(-", ")"),
                        UnaryOp::Exp => ("exp(", ")"),
                        UnaryOp::Log => ("log(", ")"),
                        UnaryOp::Log10 => ("log10(", ")"),
                        UnaryOp::Sqrt => ("((", ") ^ 0.5)"),
                        UnaryOp::Exp2 => ("(2 ^ (", "))"),
                        UnaryOp::Abs => ("abs(", ")"),
                        UnaryOp::Sin => ("sin(", ")"),
                        UnaryOp::Cos => ("cos(", ")"),
                        UnaryOp::Atan => ("arctan(", ")"),
                        UnaryOp::Tanh => ("tanh(", ")"),
                        UnaryOp::Floor => ("floor(", ")"),
                        UnaryOp::Ceil => ("ceil(", ")"),
                        UnaryOp::Trunc => ("trunc(", ")"),
                        UnaryOp::Round => ("round(", ")"),
                        UnaryOp::Fract => ("frac(", ")"),
                        UnaryOp::Entropy => ("entropy(", ")"),
                        // BARON's `errorf` is the standard normal CDF.
                        UnaryOp::NormCdf => ("errorf(", ")"),
                        UnaryOp::Cbrt
                        | UnaryOp::Expm1
                        | UnaryOp::Log2
                        | UnaryOp::Log1p
                        | UnaryOp::Tan
                        | UnaryOp::Asin
                        | UnaryOp::Acos
                        | UnaryOp::Sinh
                        | UnaryOp::Cosh
                        | UnaryOp::Asinh
                        | UnaryOp::Acosh
                        | UnaryOp::Atanh => {
                            return Err(SolverError::UnsupportedNonlinearOperator {
                                backend: "BARON",
                                operator: op.name(),
                            });
                        }
                    };
                    bar.push_str(prefix);
                    pending.extend([Task::Text(suffix), Task::Node(*child)]);
                }
                ExprNode::Binary(op, left, right) => {
                    let literal = match op {
                        BinaryOp::Rem => {
                            let divisor = constant_argument(constants, arena, *right);
                            if !divisor.is_some_and(|c| c != 0.0 && c.is_finite()) {
                                return Err(SolverError::Backend(
                                    "BARON requires the divisor of mod(x, c) to be a nonzero \
                                     constant"
                                        .into(),
                                ));
                            }
                            divisor
                        }
                        BinaryOp::SignPow => {
                            let exponent = constant_argument(constants, arena, *right);
                            if !exponent.is_some_and(|p| p > 0.0 && p.is_finite()) {
                                return Err(SolverError::Backend(
                                    "BARON requires the exponent of signpower(x, p) to be a \
                                     positive constant"
                                        .into(),
                                ));
                            }
                            exponent
                        }
                        BinaryOp::CEntropy => None,
                    };
                    bar.push_str(op.name());
                    bar.push('(');

                    // Pin BARON's `centropy` offset to oximo's.
                    pending.push(Task::Text(if *op == BinaryOp::CEntropy {
                        CENTROPY_SUFFIX
                    } else {
                        ")"
                    }));
                    pending.extend([
                        literal.map_or(Task::Node(*right), Task::Constant),
                        Task::Text(", "),
                        Task::Node(*left),
                    ]);
                }
                ExprNode::Min(children) | ExprNode::Max(children) => {
                    bar.push_str(if matches!(arena.get(id), ExprNode::Min(_)) {
                        "min("
                    } else {
                        "max("
                    });
                    pending.push(Task::Text(")"));
                    for (index, child) in children.iter().enumerate().rev() {
                        pending.push(Task::Node(*child));
                        if index > 0 {
                            pending.push(Task::Text(", "));
                        }
                    }
                }
                ExprNode::Atan2(_, _) => {
                    return Err(SolverError::UnsupportedNonlinearOperator {
                        backend: "BARON",
                        operator: "atan2",
                    });
                }
            }
            break;
        }
    }
    Ok(())
}

/// BARON reads `-2 ^ x` as `-(2 ^ x)`.
fn write_bar_constant(bar: &mut String, value: f64) {
    if value.is_sign_negative() {
        write!(bar, "({})", fmt(value)).unwrap();
    } else {
        write!(bar, "{}", fmt(value)).unwrap();
    }
}

/// `, 1e-20)`: closes `centropy(x, y, Z)` with `Z =` [`CENTROPY_Z`].
const CENTROPY_SUFFIX: &str = ", 1e-20)";
const _: () = assert!(CENTROPY_Z == 1e-20);

/// The value of a constant or parameter argument, as BARON reads it.
fn constant_argument(constants: &ConstantValues, arena: &ExprArena, id: ExprId) -> Option<f64> {
    match arena.get(id) {
        ExprNode::Linear { coeffs, constant } if coeffs.iter().all(|(_, c)| *c == 0.0) => {
            Some(*constant)
        }
        _ => constants.value(arena, id),
    }
}

/// Raise an error if we have a division by zero.
/// BARON reports optimal solutions for models that divide by zero.
fn division_by_zero() -> SolverError {
    SolverError::Backend("division by zero: constant denominator is 0".into())
}

/// BARON accepts `x ^ y` natively, but a negative constant base with a
/// variable exponent needs an integer exponent (BARON 2026.12.9). We accept
/// it only when the exponent is a single integer or binary variable.
fn check_power(
    constants: &ConstantValues,
    arena: &ExprArena,
    base: ExprId,
    exponent: ExprId,
    is_integer: &dyn Fn(VarId) -> bool,
) -> Result<(), SolverError> {
    let negative = constant_argument(constants, arena, base).is_some_and(|base| base < 0.0);
    if !negative || constant_argument(constants, arena, exponent).is_some() {
        return Ok(());
    }

    match arena.get(exponent) {
        ExprNode::Var(v) if is_integer(*v) => Ok(()),
        _ => Err(SolverError::Backend(
            "BARON requires an integer exponent for a power with a negative constant base; \
             use a single integer or binary variable as the exponent"
                .into(),
        )),
    }
}

/// Whether `id` references at least one variable (vs. evaluating to a constant).
/// Used to enforce BARON's rule that every constraint contains a variable.
fn expr_has_var(arena: &ExprArena, id: ExprId) -> bool {
    let mut pending = vec![id];
    let mut seen = FxHashSet::default();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        match arena.get(id) {
            ExprNode::Var(_) => return true,
            ExprNode::Linear { coeffs, .. } => {
                if coeffs.iter().any(|(_, c)| *c != 0.0) {
                    return true;
                }
            }
            ExprNode::Quadratic(q) => {
                if q.variables().next().is_some() {
                    return true;
                }
            }
            ExprNode::Unary(_, child) => pending.push(*child),
            ExprNode::Pow(a, b) | ExprNode::Div(a, b) | ExprNode::Atan2(a, b) | ExprNode::Binary(_, a, b) => {
                pending.extend([*b, *a]);
            }
            ExprNode::Add(children)
            | ExprNode::Mul(children)
            | ExprNode::Min(children)
            // Rightmost children of deferred sums are often variable leaves.
            | ExprNode::Max(children) => pending.extend(children.iter().copied()),
            ExprNode::Const(_) | ExprNode::Param(_) => {}
        }
    }
    false
}

/// Format an `f64` for use in a `.bar` file.
fn fmt(v: f64) -> String {
    if v == f64::INFINITY {
        return "1e51".into();
    }
    if v == f64::NEG_INFINITY {
        return "-1e51".into();
    }
    format!("{v}")
}

// - Result parsing

/// Parse BARON's times file (`tim.lst`) and results file (`res.lst`).
///
/// Read BARON's model status from the times file (`tim.lst`). The 9th whitespace
/// token of its single status line. Defaults to `5` (a BARON status oximo maps to an
/// `Other` termination) when the field is absent or unparseable.
fn tim_model_status(tim: &str) -> i64 {
    tim.split_whitespace().nth(8).and_then(|s| s.parse::<i64>().ok()).unwrap_or(5)
}

/// The times file is a single whitespace-separated line of 16 fields (manual
/// Section 9.3.1). Field positions (0-indexed here): `[5]` lower bound, `[6]`
/// upper bound, `[7]` solver status, `[8]` model status, `[9]` missing bounds,
/// `[10]` branch-and-reduce iterations, `[11]` node where the optimum was found
/// (`-3` => no solution), `[12]` max nodes in memory, `[13]` CPU time, `[14]`
/// wall time, `[15]` work units. The termination reason comes from
/// the `res.lst` banner (see [`map_status`]), not the numeric `[7]` solver status.
#[expect(clippy::too_many_arguments)]
fn parse_solution(
    tim: &str,
    res: &str,
    sense: ObjectiveSense,
    elapsed: std::time::Duration,
    mut raw_log: Option<String>,
    var_order: &[VarId],
    con_order: &[ConstraintId],
    soc_order: &[SocRowKey],
    soc_forms: &[(SocConstraintId, SocForm)],
    model_id: ModelId,
    parameters: &oximo_solver::ParameterSnapshot,
) -> SolverResult {
    let tokens: Vec<&str> = tim.split_whitespace().collect();
    let int_at = |i: usize| tokens.get(i).and_then(|s| s.parse::<i64>().ok());
    let float_at = |i: usize| tokens.get(i).and_then(|s| parse_baron_float(s));

    let model_status = tim_model_status(tim);
    let lower = float_at(5);
    let upper = float_at(6);
    let node_count = int_at(10).and_then(|n| u64::try_from(n).ok());
    let iterations = node_count.unwrap_or(0);
    let nodeopt = int_at(11);

    let termination = map_status(res, model_status);
    // BARON has a usable point when the model status says optimal (`1`) or
    // intermediate-feasible (`4`). The solution node (`nodeopt`) only
    // controls whether a primal vector is available.
    let has_sol = matches!(model_status, 1 | 4);

    // For minimization the incumbent is the upper bound, for maximization the
    // lower bound (the other field is the dual/relaxation bound).
    let objective = match sense {
        ObjectiveSense::Minimize => upper,
        ObjectiveSense::Maximize => lower,
    };

    let mut ignored_coordinates = 0;
    let mut solutions = if has_sol && nodeopt != Some(-3) {
        parse_results(res, var_order, sense, parameters, &mut ignored_coordinates)
    } else {
        Vec::new()
    };

    // BARON prints each solution's exact objective. Only when the status says a
    // solution exists but no primal block was parsed do we fall back to the times
    // file so `result_count` still reflects that a solution exists.
    if has_sol && solutions.is_empty() {
        solutions.push(SolutionPoint {
            model_id,
            primal: SolutionValues::default(),
            objective,
            parameters: parameters.clone(),
        });
    }

    let (dual, reduced_costs, soc_prices) = if has_sol {
        parse_dual_solution(res, var_order, con_order, soc_order)
    } else {
        (SolutionValues::default(), SolutionValues::default(), FxHashMap::default())
    };

    // Rescale each SOC squared-row price to the cone's dual vector.
    let mut soc_dual = oximo_solver::SocDuals::new();
    if let Some(best) = solutions.first().filter(|_| !soc_prices.is_empty()) {
        soc_dual = oximo_solver::SocDuals::from_squared_rows_with_signs(
            soc_forms.iter().map(|(id, form)| (*id, form)),
            |id| soc_prices.get(&(id, None)).copied(),
            |id, head| soc_prices.get(&(id, Some(head))).copied(),
            |v| best.primal.get(v),
        );
    }

    let has_captured_multipliers = dual.values().chain(reduced_costs.values()).any(f64::is_finite)
        || soc_dual.iter().any(|(_, z)| z.iter().all(|value| value.is_finite()));
    let dual_reported = has_sol && res.to_ascii_lowercase().contains("corresponding dual solution");
    let empty_dual_section = dual_reported
        && !has_captured_multipliers
        && !(var_order.is_empty() && con_order.is_empty() && soc_forms.is_empty());
    record_readback_diagnostics(&mut raw_log, ignored_coordinates, empty_dual_section);

    let best_bound = match sense {
        ObjectiveSense::Minimize => lower,
        ObjectiveSense::Maximize => upper,
    };
    let raw_status = termination_banner(res)
        .map_or_else(|| format!("model_status={model_status}"), str::to_owned);
    let dual_available = dual_reported && !empty_dual_section;

    SolverResult {
        semantic_dual: FxHashMap::default(),
        model_id,
        solutions,
        dual,
        soc_dual,
        psd_dual: FxHashMap::default(),
        reduced_costs,
        termination,
        primal_status: PrimalStatus::NoSolution,
        dual_status: if dual_available {
            DualStatus::FeasiblePoint
        } else if has_sol {
            DualStatus::Unknown
        } else {
            DualStatus::NoSolution
        },
        best_bound,
        gap: None,
        solve_time: elapsed,
        iterations,
        node_count,
        raw_status: Some(raw_status.into()),
        raw_log,
        solver_name: Some(crate::Baron::NAME.into()),
        solver_version: baron_version(res),
        parameters: parameters.clone(),
    }
}

fn record_readback_diagnostics(raw_log: &mut Option<String>, ignored: usize, empty_duals: bool) {
    if ignored == 0 && !empty_duals {
        return;
    }
    let log = raw_log.get_or_insert_with(String::new);
    if !log.is_empty() {
        log.push('\n');
    }
    if ignored != 0 {
        let _ = write!(
            log,
            "Ignored {ignored} solution coordinates outside captured slot counts; ignored primal records may leave a point incomplete."
        );
    }
    if empty_duals {
        if ignored != 0 {
            log.push('\n');
        }
        log.push_str(
            "Reported dual section captured no usable multipliers; dual status is Unknown.",
        );
    }
}

enum BaronBanner {
    Completion,
    WorkLimit,
    NodeLimit,
    IterationLimit,
    TimeLimit,
    NumericError,
    Interrupted,
    Feasible,
    MemoryLimit,
    MissingBounds,
}

fn matched_banner(log: &str) -> Option<BaronBanner> {
    if log.contains("work units exceeded") {
        Some(BaronBanner::WorkLimit)
    } else if log.contains("nodes in memory") {
        Some(BaronBanner::NodeLimit)
    } else if log.contains("bar iterations") {
        Some(BaronBanner::IterationLimit)
    } else if log.contains("time exceeded") {
        Some(BaronBanner::TimeLimit)
    } else if log.contains("numerically sensitive") {
        Some(BaronBanner::NumericError)
    } else if log.contains("search interrupted by user") || log.contains("access violation") {
        Some(BaronBanner::Interrupted)
    } else if log.contains("heuristic termination") {
        Some(BaronBanner::Feasible)
    } else if log.contains("insufficient memory") {
        Some(BaronBanner::MemoryLimit)
    } else if log.contains("appropriate variable bounds") {
        Some(BaronBanner::MissingBounds)
    } else if log.contains("completion") {
        Some(BaronBanner::Completion)
    } else {
        None
    }
}

/// Determine the [`TerminationStatus`] from BARON's results-file termination banner
/// (BARON manual, Section 5.2 "Termination messages, model and solver statuses").
///
/// BARON prints exactly one `*** ... ***` banner at the end of `res.lst`. We map
/// it to a termination reason. `Normal completion` carries no limit/error reason,
/// so it (and any unrecognized output) defers to the numeric model status via
/// [`model_status_termination`]. Whether a usable point exists is tracked
/// separately via [`PrimalStatus`], so a limit- or heuristic-terminated run still
/// keeps its incumbent.
fn map_status(res: &str, model_status: i64) -> TerminationStatus {
    let log = res.to_ascii_lowercase();

    match matched_banner(&log) {
        Some(BaronBanner::WorkLimit) => {
            // *** Max. allowable work units exceeded ***
            TerminationStatus::WorkLimit
        }
        Some(BaronBanner::NodeLimit) => {
            // *** Max. allowable nodes in memory reached ***
            TerminationStatus::NodeLimit
        }
        Some(BaronBanner::IterationLimit) => {
            // *** Max. allowable BaR iterations reached ***
            TerminationStatus::IterationLimit
        }
        Some(BaronBanner::TimeLimit) => {
            // *** Max. allowable time exceeded ***
            TerminationStatus::TimeLimit
        }
        Some(BaronBanner::NumericError) => {
            // *** Problem is numerically sensitive ***
            TerminationStatus::NumericError
        }
        Some(BaronBanner::Interrupted) => {
            // *** Search interrupted by user *** / *** ... access violation ... ***
            TerminationStatus::Interrupted
        }
        Some(BaronBanner::Feasible) => {
            // *** Heuristic termination ***, feasible found, global optimality not
            // guaranteed (DeltaTerm).
            TerminationStatus::Feasible
        }
        Some(BaronBanner::MemoryLimit) => {
            // *** Insufficient Memory for Data structures ***
            TerminationStatus::MemoryLimit
        }
        Some(BaronBanner::MissingBounds) => {
            // *** User did not provide appropriate variable bounds ***, relaxation
            // bounds may be invalid, so neither globality nor infeasibility is
            // guaranteed. Feasibility, if any, is still reflected in the primal status.
            TerminationStatus::Other("baron_missing_bounds".into())
        }
        Some(BaronBanner::Completion) | None => {
            // *** Normal completion *** or no recognizable banner.
            // The model status is the authoritative outcome.
            model_status_termination(model_status)
        }
    }
}

fn termination_banner(res: &str) -> Option<&str> {
    res.lines().map(str::trim).find(|line| {
        line.starts_with("***") && matched_banner(&line.to_ascii_lowercase()).is_some()
    })
}

fn baron_version(res: &str) -> Option<Cow<'static, str>> {
    for line in res.lines() {
        let lower = line.to_ascii_lowercase();
        let Some(position) = lower.find("baron version") else {
            continue;
        };
        let version = line[position + "baron version".len()..]
            .trim()
            .trim_start_matches([':', '='])
            .split_whitespace()
            .next()?;
        let version = version.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.');
        if !version.is_empty() {
            return Some(version.to_owned().into());
        }
    }
    None
}

/// Outcome implied by BARON's numeric model status, used on normal completion or
/// when `res.lst` carries no recognizable termination banner. `1`=optimal,
/// `2`=infeasible, `3`=unbounded, `4`=intermediate feasible (a normal completion
/// that reports a feasible point is a solved global optimum), `5`=unknown.
fn model_status_termination(model_status: i64) -> TerminationStatus {
    match model_status {
        1 | 4 => TerminationStatus::Optimal,
        2 => TerminationStatus::Infeasible,
        3 => TerminationStatus::Unbounded,
        n => TerminationStatus::Other(format!("baron_model_status_{n}")),
    }
}

/// Parse the primal solutions from BARON's results file (`res.lst`), best first.
///
/// When BARON enumerates a pool (`NumSol > 1`) it prints the distinct points
/// after `*** Normal completion ***` as numeric blocks (see
/// [`parse_solution_pool`]). Each has its own objective, but in the order it
/// found them. We need to sort the pool by objective per the
/// optimization `sense`, so index `0` is the incumbent.
fn parse_results(
    res: &str,
    var_order: &[VarId],
    sense: ObjectiveSense,
    parameters: &oximo_solver::ParameterSnapshot,
    ignored: &mut usize,
) -> Vec<SolutionPoint> {
    let mut pool = parse_solution_pool(res, var_order, parameters, ignored);
    if pool.is_empty() {
        return parse_best_table(res, parameters, var_order.len(), ignored).into_iter().collect();
    }
    pool.sort_by(|a, b| {
        let ord = match sense {
            ObjectiveSense::Maximize => b.objective.partial_cmp(&a.objective),
            ObjectiveSense::Minimize => a.objective.partial_cmp(&b.objective),
        };
        ord.unwrap_or(std::cmp::Ordering::Equal)
    });
    pool
}

/// Parse the enumerated solution pool BARON prints after its termination
/// banner (e.g. `*** Normal completion ***`):
///
/// ```text
///  >>> Objective value is:        <obj>
///  >>> Corresponding solution vector is:
///  >>> Variable no.       Value
///  >>>      1             <v1>
///  >>>      2             <v2>
/// ```
///
/// one block per distinct point, best first. Variable numbers are 1-based
/// positions in the `.bar` declaration order, so `var_order[k - 1]` is the
/// `VarId` for "Variable no. `k`". Only the post-completion region is scanned.
///
/// Returns empty when BARON printed no pool (e.g. a time-limited run).
fn parse_solution_pool(
    res: &str,
    var_order: &[VarId],
    parameters: &oximo_solver::ParameterSnapshot,
    ignored: &mut usize,
) -> Vec<SolutionPoint> {
    // BARON prints the pool after its termination banner, which is
    // `Normal completion` or, since 2026.11.15, e.g. `Problem is numerically
    // sensitive` for the same enumeration.
    let Some(pos) = termination_banner(res).and_then(|banner| res.find(banner)) else {
        return Vec::new();
    };
    let strip = |l: &str| l.trim_start().trim_start_matches(">>>").trim().to_string();

    let mut out: Vec<SolutionPoint> = Vec::new();
    let mut last_obj: Option<f64> = None;
    let mut lines = res[pos..].lines().peekable();

    while let Some(line) = lines.next() {
        let t = strip(line);
        if t.starts_with("Objective value is") {
            last_obj = t.rsplit(':').next().and_then(parse_baron_float);
        } else if t.starts_with("Corresponding dual solution")
            || t.starts_with("The best solution found")
        {
            break;
        } else if t.starts_with("Corresponding solution vector") {
            let mut primal = SolutionValues::missing(var_order.len());
            while let Some(peek) = lines.peek() {
                let p = strip(peek);
                if p.is_empty()
                    || p.starts_with("Objective value is")
                    || p.starts_with("Corresponding")
                    || p.starts_with("The best solution found")
                {
                    break;
                }
                lines.next();
                let parts: Vec<&str> = p.split_whitespace().collect();
                if let (Some(k), Some(val)) = (
                    parts.first().and_then(|s| s.parse::<usize>().ok()),
                    parts.get(1).and_then(|s| parse_baron_float(s)),
                ) {
                    if let Some(&id) = k.checked_sub(1).and_then(|index| var_order.get(index)) {
                        if primal.try_set(id, Some(val)).is_err() {
                            *ignored += 1;
                        }
                    } else {
                        // Untrusted pool positions outside the translation are ignored.
                        *ignored += 1;
                    }
                }
            }
            if !primal.is_empty() {
                out.push(SolutionPoint {
                    model_id: ModelId::UNASSIGNED,
                    primal,
                    objective: last_obj,
                    parameters: parameters.clone(),
                });
            }
        }
    }
    out
}

/// An appended SOC row where the cone ID with `None` for its squared quadratic row,
/// or `Some(h)` for the `head >= 0` sign row of head `h`.
type SocRowKey = (SocConstraintId, Option<usize>);

/// `(dual, reduced_costs, soc_prices)` parsed from BARON's dual section.
/// `soc_prices` keys the raw price of each appended SOC row by [`SocRowKey`].
type DualParts = (SolutionValues<ConstraintId>, SolutionValues<VarId>, FxHashMap<SocRowKey, f64>);

/// Parse the dual solution BARON prints
///
/// Variable marginals are reduced costs, keyed by 1-based position in the
/// `.bar` declaration order (`var_order`, as in [`parse_solution_pool`]).
/// Constraint prices are duals, keyed by 1-based position in the `EQUATIONS`
/// order, mapped through `con_order`; positions past `con_order` are the
/// appended SOC `(quadratic row, sign row)` pairs mapped through `soc_order`.
/// Values are passed through with BARON's sign convention.
///
/// Returns empty maps when the section is absent (e.g. an older BARON with `WantDual` off, or
/// BARON reported "No dual information is available").
fn parse_dual_solution(
    res: &str,
    var_order: &[VarId],
    con_order: &[ConstraintId],
    soc_order: &[SocRowKey],
) -> DualParts {
    // BARON may print the dual vector more than once (e.g. for a solution
    // found during preprocessing and again after `*** Normal completion ***`);
    // the last block is the one for the final best point.
    let Some(pos) = res.rfind("Corresponding dual solution vector") else {
        return (SolutionValues::default(), SolutionValues::default(), FxHashMap::default());
    };
    let mut dual = SolutionValues::missing(
        con_order.iter().map(|id| id.index().saturating_add(1)).max().unwrap_or(0),
    );
    let mut reduced_costs = SolutionValues::missing(var_order.len());
    let mut soc_prices: FxHashMap<SocRowKey, f64> = FxHashMap::default();
    let strip = |l: &str| l.trim_start().trim_start_matches(">>>").trim().to_string();

    // Marginals first, then prices once the `Constraint no. Price` header is
    // seen. Both subsections are optional
    let mut in_prices = false;
    for line in res[pos..].lines().skip(1) {
        let t = strip(line);
        if t.is_empty() || t.starts_with("The best solution found") {
            break;
        }
        if t.contains("Price") {
            in_prices = true;
            continue;
        }
        if t.contains("Marginal") {
            continue;
        }
        let parts: Vec<&str> = t.split_whitespace().collect();
        let (Some(k), Some(val)) = (
            parts.first().and_then(|s| s.parse::<usize>().ok()),
            parts.get(1).and_then(|s| parse_baron_float(s)),
        ) else {
            break;
        };
        if k == 0 {
            continue;
        }
        if in_prices {
            if let Some(&id) = con_order.get(k - 1) {
                let _ = oximo_solver::reconstruct::try_accumulate_dual(&mut dual, id, val, 1.0);
            } else if let Some(&key) = soc_order.get(k - con_order.len() - 1) {
                soc_prices.insert(key, val);
            }
        } else if k <= var_order.len() {
            // Declaration order is bounded independently of the text position.
            let _ = reduced_costs.try_set(var_order[k - 1], Some(val));
        }
    }
    (dual, reduced_costs, soc_prices)
}

/// Parse the single `"The best solution found is:"` table: rows of
/// `x{VarId} xlo xbest xup`, with the value in the third whitespace column and a
/// trailing `"... objective value of: X"` line. Returns `None` when the banner
/// is absent.
fn parse_best_table(
    res: &str,
    parameters: &oximo_solver::ParameterSnapshot,
    num_variables: usize,
    ignored: &mut usize,
) -> Option<SolutionPoint> {
    let pos = res.find("The best solution found")?;
    let mut primal = SolutionValues::missing(num_variables);
    let mut objective = None;
    let mut started = false;
    for line in res[pos..].lines().skip(1) {
        if line.contains("objective value of") {
            objective = line.split_whitespace().last().and_then(parse_baron_float);
            break;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if let (Some(&p0), Some(&p2)) = (parts.first(), parts.get(2))
            && let (Some(idx), Some(val)) = (extract_index(p0), parse_baron_float(p2))
        {
            // Out-of-range text IDs deliberately remain missing.
            if (idx as usize) < num_variables {
                let _ = primal.try_set(VarId(idx), Some(val));
            } else {
                *ignored += 1;
            }
            started = true;
            continue;
        }
        if started {
            break;
        }
    }
    (!primal.is_empty() || objective.is_some()).then_some(SolutionPoint {
        model_id: ModelId::UNASSIGNED,
        primal,
        objective,
        parameters: parameters.clone(),
    })
}

/// Parse BARON's IIS listing from the results file (`res.lst`).
///
/// For an infeasible model solved with `CompIIS`, BARON prints:
///
/// ```text
///  IIS contains 1 row and 2 columns as follows:
///   c0   Upper
///   x0   Lower
///   x1   Lower
/// ```
///
/// Each entry is `<name>   <side>`. Names follow the writer's convention
/// ([`write_equations`]/[`write_var_section`]). `c{n}`/`c{n}_lo`/`c{n}_hi` are
/// constraint rows, `soc{n}`/`soc{n}_sign` are SOC rows, and `x{n}` are variable
/// columns whose `side` (`Lower`/`Upper`) selects the bound. Row entries carry a side
/// too, but it is informational. Returns an empty [`Iis`] when no IIS block is present.
///
/// The banner is matched on `"IS contains"` so both `"IIS contains ..."` (a proven
/// irreducible set) and `"(I)IS contains ..."` (BARON's label when irreducibility
/// cannot be guaranteed) are handled.
fn parse_iis(res: &str) -> Iis {
    let mut iis = Iis::default();
    let Some(pos) = res.find("IS contains") else {
        return iis;
    };
    let start = res[pos..].find("as follows:").map_or(res.len(), |a| pos + a + "as follows:".len());

    let mut seen_con: FxHashSet<u32> = FxHashSet::default();
    let mut seen_soc: FxHashSet<u32> = FxHashSet::default();
    let mut started = false;
    for line in res[start..].lines() {
        let t = line.trim();
        if t.is_empty() {
            if started {
                break;
            }
            continue;
        }
        if t.starts_with("***") {
            break;
        }
        let mut parts = t.split_whitespace();
        let Some(name) = parts.next() else { continue };
        let side = parts.next();
        // Classify by name prefix (check `x` and `soc` before the bare `c`).
        if name.starts_with('x') {
            if let Some(i) = extract_index(name) {
                iis.var_bounds.push((VarId(i), side_kind(side)));
                started = true;
            }
        } else if name.starts_with("soc") {
            if let Some(i) = extract_index(name) {
                if seen_soc.insert(i) {
                    iis.soc_constraints.push(SocConstraintId(i));
                }
                started = true;
            }
        } else if name.starts_with('c') {
            if let Some(i) = extract_index(name) {
                if seen_con.insert(i) {
                    iis.constraints.push(ConstraintId(i));
                }
                started = true;
            }
        } else if started {
            break;
        }
    }
    iis
}

/// Map BARON's IIS bound-side label (`Lower`/`Upper`) to a [`VarBoundKind`],
/// defaulting to the lower bound for anything unrecognized.
fn side_kind(side: Option<&str>) -> VarBoundKind {
    match side {
        Some(s) if s.eq_ignore_ascii_case("upper") => VarBoundKind::Upper,
        _ => VarBoundKind::Lower,
    }
}

/// Recover the variable index from a synthetic `x{i}` name by reading its digits.
fn extract_index(name: &str) -> Option<u32> {
    let digits: String =
        name.chars().skip_while(|c| !c.is_ascii_digit()).take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Parse a BARON-formatted float, tolerating its infinity sentinels and the
/// leading-decimal-point form it prints for values in `(-1, 1)` (e.g. `-.9999`).
fn parse_baron_float(s: &str) -> Option<f64> {
    match s.trim() {
        "" => None,
        "inf" | "Inf" | "+inf" | "+Inf" => Some(f64::INFINITY),
        "-inf" | "-Inf" => Some(f64::NEG_INFINITY),
        other => {
            if let Some(rest) = other.strip_prefix("-.") {
                format!("-0.{rest}").parse().ok()
            } else if let Some(rest) = other.strip_prefix('.') {
                format!("0.{rest}").parse().ok()
            } else {
                other.parse().ok()
            }
        }
    }
}

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
#[expect(clippy::cast_precision_loss)]
#[allow(clippy::wildcard_imports)]
pub mod benchmark_support {
    use oximo_core::Model;
    use oximo_core::constraint::Relate;
    use rayon::prelude::*;

    use super::*;

    /// Crossover candidate used only to size the preprocessing benchmark cases.
    pub const THRESHOLD: usize = 1_024;

    pub fn model(rows: usize, degree: usize) -> Model {
        let model = Model::untyped("baron_render_bench");
        let x = model.__var("x").lb(-5.0).ub(5.0).build();
        let y = model.__var("y").lb(-5.0).ub(5.0).build();
        let z = model.__var("z").lb(-5.0).ub(5.0).build();
        model.__minimize(x + y + z);
        for i in 0..rows {
            let lhs = match degree {
                1 => (x + 2.0 * y - z).into_dynamic(),
                2 => x.powi(2) + y * z + x,
                _ => (x * y * z + x.exp()).into_dynamic(),
            };
            model.__add_constraint_auto(lhs.le(i as f64 + 10.0));
        }
        model
    }

    pub fn render_equations(model: &ModelCore, parallel: bool) -> Result<String, SolverError> {
        let arena = PreparedExpressions::new((*model.arena()).clone());
        let constraints = model.constraints().algebraic().to_vec();
        let socs = explicit_soc_forms(&arena, &model.soc_constraints())?;
        let mut out = String::new();
        let map = if parallel {
            render_parallel(&mut out, &arena, &constraints, &socs)?
        } else {
            write_equations(&mut out, &arena, &constraints, &socs, &[], &|_| false)?.0
        };
        std::hint::black_box(map);
        Ok(out)
    }

    fn render_parallel(
        out: &mut String,
        arena: &PreparedExpressions,
        constraints: &[AlgebraicConstraint],
        socs: &[(SocConstraintId, SocForm)],
    ) -> Result<Vec<ConstraintId>, SolverError> {
        let mut emit_map = Vec::with_capacity(constraints.len());
        if constraints.is_empty() && socs.is_empty() {
            return Ok(emit_map);
        }
        let mut names = Vec::with_capacity(constraints.len() + 2 * socs.len());
        for (i, c) in constraints.iter().enumerate() {
            let id = ConstraintId(u32::try_from(i).expect("constraint count overflow"));
            for (suffix, _, _) in equation_rows(c).into_iter().flatten() {
                names.push(format!("c{i}{suffix}"));
                emit_map.push(id);
            }
        }

        let mut soc_rows = Vec::with_capacity(socs.len());
        for (id, form) in socs {
            let i = id.index();
            let signs = soc_sign_rows(&format!("soc{i}"), form)?;
            names.push(format!("soc{i}"));
            names.extend(signs.iter().map(|(suffix, _)| format!("soc{i}{suffix}")));
            soc_rows.push((*id, form, signs));
        }
        writeln!(out, "EQUATIONS {};", names.join(", ")).unwrap();
        let fragments: Vec<String> = constraints
            .par_iter()
            .enumerate()
            .map(|(i, c)| constraint_fragment(arena, i, c))
            .collect::<Result<_, _>>()?;
        for fragment in fragments {
            out.push_str(&fragment);
        }
        write_soc_rows(out, &soc_rows)?;
        writeln!(out).unwrap();
        Ok(emit_map)
    }

    fn constraint_fragment(
        arena: &PreparedExpressions,
        index: usize,
        c: &AlgebraicConstraint,
    ) -> Result<String, SolverError> {
        if !expr_has_var(arena, c.lhs) {
            return Err(SolverError::Backend(format!(
                "constraint '{}' has no variables (its left-hand side is constant); BARON requires every constraint to contain at least one variable",
                c.name
            )));
        }
        let mut out = String::new();
        for (suffix, op, rhs) in equation_rows(c).into_iter().flatten() {
            write!(out, "c{index}{suffix}: ").unwrap();
            write_constraint_body(&mut out, arena, c.lhs, op, rhs, &|_| false)?;
        }
        Ok(out)
    }
}

fn translation_rejection(error: SolverError) -> SolverError {
    SolverError::IncompatibleModel(Box::new(oximo_solver::CompatibilityReport {
        solver: crate::Baron::NAME.into(),
        errors: vec![oximo_solver::RequirementDiagnostic::adapter(
            "BARON translation",
            error.to_string(),
        )],
        ..oximo_solver::CompatibilityReport::default()
    }))
}

#[cfg(test)]
mod tests {

    use oximo_core::prelude::*;

    use super::*;

    fn finalize_parsed(mut result: SolverResult, num_variables: usize) -> SolverResult {
        assert_eq!(result.model_id, ModelId::UNASSIGNED);
        let model = Model::untyped("parsed result fixture");
        let variables: Vec<_> =
            (0..num_variables).map(|index| model.__var(format!("x{index}")).build()).collect();
        if let Some(x) = variables.first() {
            for index in 0..result.dual.slot_count() {
                model.add_constraint(format!("row{index}"), (*x).le(1.0));
            }
            for index in 0..result.soc_dual.slot_count() {
                model.add_soc_constraint(format!("cone{index}"), [*x], x);
            }
        }
        for (index, &value) in result.parameters.values().iter().enumerate() {
            model.__param(format!("p{index}"), value);
        }
        result.model_id = model.id();
        finalize_result(result, &model, num_variables)
    }
    fn render(model: &Model) -> String {
        build_bar(model, &BaronOptions::default()).expect("build_bar").0
    }

    #[test]
    fn expressions_reuse_the_values_of_their_constants() {
        let model = Model::untyped("shared constants");
        variable!(model, 1.0 <= x <= 9.0);
        param!(model, p = 1.0);
        let shared = p + p.sin() + p.cos() + p.exp() + p.sqrt() + p.tanh();
        let body = (x.sin() / shared.clone() + x.cos() % shared).id();

        let constants = ConstantValues::default();
        let write = |constants: &ConstantValues| {
            let mut bar = String::new();
            write_bar_expr(&mut bar, &model.arena(), body, constants, &|_| false).unwrap();
            bar
        };
        let first = write(&constants);
        p.set_param_value(2.0).unwrap();
        assert_eq!(write(&constants), first);
        assert_ne!(write(&ConstantValues::default()), first);
    }

    #[test]
    fn constant_zero_divisors_are_rejected() {
        let model = Model::untyped("zero divisor");
        variable!(model, 1.0 <= x <= 9.0);
        variable!(model, 1.0 <= y <= 9.0);
        param!(model, p = 1.0);
        let bodies = [
            (x / p).into_dynamic(),
            (x.sin() / p).into_dynamic(),
            (x * y / (3.0 * p)).into_dynamic(),
            (x / p.sin()).into_dynamic(),
            (x + (y / p).exp()).into_dynamic(),
        ];
        reject_at_zero(&model, p, bodies, "division by zero");

        let body = x / y + p.powi(2) * x + p.pow(y);
        objective!(model, Min, body);
        p.set_param_value(0.0).unwrap();
        assert!(build_bar(&model, &BaronOptions::default()).is_ok());
    }

    #[test]
    fn constants_without_a_finite_value_are_rejected() {
        let model = Model::untyped("undefined constant");
        variable!(model, 1.0 <= x <= 9.0);
        variable!(model, 1.0 <= y <= 9.0);
        param!(model, p = 1.0);
        let huge = 1e200 / (p + 1e-200);
        let bodies = [
            (p.log() * x).into_dynamic(),
            (x * y * p.log()).into_dynamic(),
            (x.exp() + p.log()).into_dynamic(),
            (x.exp() * (p - 0.5).sqrt()).into_dynamic(),
            (p.powi(-1) * x).into_dynamic(),
            (p.powf(-0.5) * x.sin()).into_dynamic(),
            (x.sin() / (1.0 / p)).into_dynamic(),
            (&huge * x).into_dynamic(),
            (x.sin() + (&huge * x).exp()).into_dynamic(),
        ];
        reject_at_zero(&model, p, bodies, "a constant or coefficient has the value");

        soc_constraint!(model, cone, [1e200 * p * p * x] <= y);
        objective!(model, Min, x);
        for (value, accepted) in [(1.0, true), (1e100, false)] {
            p.set_param_value(value).unwrap();
            assert_eq!(build_bar(&model, &BaronOptions::default()).is_ok(), accepted);
        }
    }

    #[test]
    fn overflowing_right_hand_sides_are_rejected() {
        for kind in ["upper", "lower", "equality", "range"] {
            let model = Model::untyped(kind);
            variable!(model, x);
            param!(model, p = 708.0);
            objective!(model, Min, x);
            let offset = p.exp();
            match kind {
                "upper" => {
                    constraint!(model, row, x - offset <= 1e308);
                }
                "lower" => {
                    constraint!(model, row, x + offset >= -1e308);
                }
                "equality" => {
                    constraint!(model, row, x - offset == 1e308);
                }
                _ => {
                    constraint!(model, row, 0.0 <= x - offset <= 1e308);
                }
            }

            let bound = 1e308 + 708.0_f64.exp();
            let side = match kind {
                "lower" => format!(">= {}", -bound),
                "equality" => format!("== {bound}"),
                _ => format!("<= {bound}"),
            };
            let output = render(&model);
            assert!(output.contains(&format!("1*x0 {side};")), "{output}");

            p.set_param_value(709.0).unwrap();
            let error = build_bar(&model, &BaronOptions::default()).expect_err(kind);
            assert!(error.to_string().contains("a constant or coefficient has the value"));
        }
    }

    #[test]
    fn parts_without_variables_are_written_as_values() {
        let model = Model::untyped("values");
        variable!(model, x >= 1.0);
        param!(model, p = 0.0);
        let body = x.exp() * p.tan() + x.pow(p.exp() * 3.0) - (p.cos() + x).log();
        constraint!(model, row, body <= 5.0);
        constraint!(model, powers, x.powf(-1e-17) + x.powf(1e-17) * x.exp() <= 5.0);
        objective!(model, Min, x);
        let output = render(&model);
        assert!(output.contains("(exp(x0) * 0)"), "{output}");
        assert!(output.contains("((x0 ^ (-0.00000000000000001)) + (1 * exp(x0)))"), "{output}");
        assert!(output.contains("(x0 ^ 3)"), "{output}");
        assert!(output.contains("log((1 + x0))"), "{output}");
    }

    /// Use each body in a row and in the objective. Only `p = 0` is an error.
    fn reject_at_zero<'a>(
        model: &Model,
        p: Expr<'_, oximo_expr::ParameterDegree>,
        bodies: impl IntoIterator<Item = Expr<'a>>,
        message: &str,
    ) {
        let options = BaronOptions::default();
        for body in bodies {
            objective!(model, Min, 0.0);
            let row = model
                .add_constraint(format!("row{}", model.num_constraints()), body.clone().le(5.0));
            for in_objective in [false, true] {
                if in_objective {
                    model.set_constraint_active(row, false).unwrap();
                    objective!(model, Min, body.clone());
                }
                for value in [1.0, 0.0, -0.0, 2.0] {
                    p.set_param_value(value).unwrap();
                    let result = build_bar(model, &options).map(|_| ());
                    if value == 0.0 {
                        let error = result.unwrap_err().to_string();
                        assert!(error.contains(message), "{error}");
                    } else {
                        result.unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn inactive_soc_is_absent_from_equation_declarations_and_bodies() {
        let model = Model::untyped("disabled SOC");
        variable!(model, x);
        variable!(model, t >= 0.0);
        let disabled = model.add_soc_constraint("disabled", [x], t);
        model.add_soc_constraint("active", [x], t);
        model.set_constraint_active(disabled, false).unwrap();
        objective!(model, Min, t);
        let output = build_bar(&model, &BaronOptions::default()).unwrap().0;
        assert!(!output.contains("soc0"), "{output}");
        assert!(output.contains("soc1"), "{output}");
    }

    #[test]
    fn deferred_affine_sum_in_nonlinear_row_renders_without_stack_overflow() {
        let m = Model::untyped("deep affine row");
        variable!(m, x[i in 0..20_000]);
        let sum = (0..20_000)
            .map(|i| oximo_expr::Expr::<oximo_expr::Affine>::from(x[i]))
            .reduce(|a, b| a + b)
            .unwrap();
        m.add_constraint("row", sum.exp().le(1.0));
        objective!(m, Min, x[0]);
        let output = render(&m);
        assert!(output.contains("exp("));
        assert!(output.contains("x19999"));
    }

    #[test]
    fn deeply_nested_nonlinear_objective_and_row_render_without_stack_overflow() {
        let m = Model::untyped("deep nonlinear row");
        variable!(m, x);
        let mut expression = x.exp();
        for _ in 0..20_000 {
            expression = expression.exp();
        }
        m.add_constraint("row", expression.clone().le(1.0));
        objective!(m, Min, expression);
        let output = render(&m);
        assert_eq!(output.matches("exp(").count(), 2 * 20_001);
    }

    #[test]
    fn variable_detection_handles_deep_and_shared_constant_subtrees() {
        let m = Model::untyped("deep constant");
        variable!(m, x);
        let mut constant = m.__constant(1.0).exp();
        for _ in 0..20_000 {
            constant = constant.exp();
        }
        for _ in 0..40 {
            constant = constant.clone() + constant;
        }
        let arena = m.arena();
        assert!(!expr_has_var(&arena, constant.id()));
        drop(arena);
        let expression = constant + x;
        assert!(expr_has_var(&m.arena(), expression.id()));
    }

    #[test]
    fn lp_emits_minimize_and_positive_vars() {
        let m = Model::untyped("lp");
        variable!(m, 0.0 <= x <= 10.0);
        variable!(m, 0.0 <= y <= 10.0);
        constraint!(m, c, x + y <= 5.0);
        objective!(m, Min, x + 2.0 * y);
        let bar = render(&m);
        assert!(bar.contains("POSITIVE_VARIABLES x0, x1;"), "{bar}");
        assert!(bar.contains("OBJ: minimize"), "{bar}");
        assert!(bar.contains("EQUATIONS c0;"), "{bar}");
        assert!(bar.contains("<= 5"), "{bar}");
        assert!(bar.contains("UPPER_BOUNDS{"), "{bar}");
    }

    #[test]
    fn convex_equation_hint_names_selected_rows_before_their_definitions() {
        let m = Model::untyped("convex_rows");
        variable!(m, -1.0 <= x <= 1.0);
        variable!(m, -1.0 <= y <= 1.0);
        let disk = constraint!(m, disk, x.powi(2) + y.powi(2) <= 1.0);
        constraint!(m, cap, x + y <= 1.0);
        objective!(m, Min, x + y);

        let options = BaronOptions::default().convex_equations([disk, disk]);
        let bar = build_bar(&m, &options).expect("build convex equation hint").0;
        assert!(bar.contains("EQUATIONS c0, c1;"), "{bar}");
        assert!(bar.contains("CONVEX_EQUATIONS c0;"), "{bar}");
        let declaration = bar.find("CONVEX_EQUATIONS c0;").unwrap();
        let definition = bar.find("c0:").unwrap();
        assert!(declaration < definition, "declaration must precede equation body:\n{bar}");
    }

    #[test]
    fn convex_equation_hint_rejects_unknown_id() {
        let m = Model::untyped("unknown_convex_row");
        variable!(m, 0.0 <= x <= 1.0);
        constraint!(m, cap, x <= 1.0);
        objective!(m, Min, x);

        let error =
            convex_equation_names(m.constraints().algebraic(), &[ConstraintId(99)]).unwrap_err();
        assert!(error.to_string().contains("unknown algebraic constraint"), "{error}");
    }

    #[test]
    fn convex_equation_hint_rejects_foreign_handle_with_colliding_id() {
        let target = Model::untyped("target");
        variable!(target, x);
        constraint!(target, target_row, x <= 1.0);
        objective!(target, Min, x);

        let foreign = Model::untyped("foreign");
        variable!(foreign, y);
        let foreign_row = constraint!(foreign, foreign_row, y <= 2.0);

        let error =
            build_bar(&target, &BaronOptions::default().convex_equation(foreign_row)).unwrap_err();
        assert!(error.to_string().contains("model mismatch"), "{error}");
        assert_eq!(foreign_row.row_id(), ConstraintId(0));
    }

    #[test]
    fn convex_equation_hint_rejects_free_and_two_sided_rows() {
        let m = Model::untyped("invalid_convex_rows");
        variable!(m, -1.0 <= x <= 1.0);
        let free = m.__add_constraint_interval("free", x, f64::NEG_INFINITY, f64::INFINITY);
        let range = m.__add_constraint_interval("range", x, -0.5, 0.5);
        objective!(m, Min, x);

        let free = m.constraint_handle_from_id(free).unwrap();
        let range = m.constraint_handle_from_id(range).unwrap();

        let free_error = build_bar(&m, &BaronOptions::default().convex_equation(free)).unwrap_err();
        assert!(free_error.to_string().contains("emits no equation"), "{free_error}");

        let range_error =
            build_bar(&m, &BaronOptions::default().convex_equation(range)).unwrap_err();
        assert!(range_error.to_string().contains("two-sided range"), "{range_error}");
    }

    #[test]
    fn convex_equation_hint_rejects_inactive_row() {
        let m = Model::untyped("inactive_convex_row");
        variable!(m, 0.0 <= x <= 1.0);
        constraint!(m, cap, x <= 1.0);
        let mut constraints = m.constraints().algebraic().to_vec();
        constraints[0].active = false;

        let error = convex_equation_names(&constraints, &[ConstraintId(0)]).unwrap_err();
        assert!(error.to_string().contains("inactive constraint"), "{error}");
    }

    #[test]
    fn free_variable_emits_lower_and_upper_bounds() {
        let m = Model::untyped("free");
        variable!(m, -5.0 <= x <= 5.0);
        objective!(m, Min, x * x);
        let bar = render(&m);
        assert!(bar.contains("VARIABLES x0;"), "{bar}");
        assert!(bar.contains("LOWER_BOUNDS{"), "{bar}");
        assert!(bar.contains("x0: -5;"), "{bar}");
        assert!(bar.contains("x0: 5;"), "{bar}");
    }

    #[test]
    fn nlp_emits_exp_and_log() {
        let m = Model::untyped("nlp");
        variable!(m, 0.1 <= x <= 10.0);
        objective!(m, Min, (1.0 + x).log() + x.exp());
        let bar = render(&m);
        assert!(bar.contains("log("), "{bar}");
        assert!(bar.contains("exp("), "{bar}");
    }

    #[test]
    fn minlp_partitions_binary_integer_and_continuous() {
        let m = Model::untyped("minlp");
        variable!(m, b, Bin);
        variable!(m, 0.0 <= n <= 5.0, Int);
        variable!(m, 0.0 <= y <= 10.0);
        constraint!(m, budget, b + n + y <= 8.0);
        objective!(m, Max, (1.0 + y).log() + 2.0 * b + n);
        let bar = render(&m);
        assert!(bar.contains("BINARY_VARIABLES x0;"), "{bar}");
        assert!(bar.contains("INTEGER_VARIABLES x1;"), "{bar}");
        assert!(bar.contains("POSITIVE_VARIABLES x2;"), "{bar}");
        assert!(bar.contains("OBJ: maximize"), "{bar}");
    }

    #[test]
    fn explicit_soc_emits_squared_rows_and_sign_row() {
        let m = Model::untyped("socp");
        variable!(m, -10.0 <= x <= 10.0);
        variable!(m, -10.0 <= y <= 10.0);
        variable!(m, t >= 0.0);
        m.add_soc_constraint("cone", [x, y], t);
        constraint!(m, c, x + y >= 1.0);
        objective!(m, Min, t);
        assert!(m.signature().is_second_order_conic());
        assert!(!m.signature().has_discrete_variables());

        let bar = render(&m);
        assert!(bar.contains("EQUATIONS c0, soc0, soc0_sign;"), "declares SOC rows last:\n{bar}");
        assert!(bar.contains("soc0: "), "emits SOC row:\n{bar}");
        assert!(bar.contains(")^2"), "squares members:\n{bar}");
        assert!(bar.contains(")^2 <= 0;"), "row against 0:\n{bar}");
        assert!(bar.contains("soc0_sign: "), "emits sign row:\n{bar}");
        assert!(bar.contains(">= 0;"), "sign row nonneg:\n{bar}");
    }

    #[test]
    fn abs_is_native() {
        let m = Model::untyped("absbar");
        variable!(m, -10.0 <= x <= 10.0);
        objective!(m, Min, x.abs());
        let bar = render(&m);
        assert!(bar.contains("abs(x0)"), "expected native abs:\n{bar}");
        assert!(!bar.contains("^ 0.5"), "must not rewrite abs:\n{bar}");
    }

    #[test]
    fn integer_power_uses_caret() {
        let m = Model::untyped("pow");
        variable!(m, -10.0 <= x <= 10.0);
        objective!(m, Min, x.powi(3));
        let bar = render(&m);
        assert!(bar.contains(" ^ 3)"), "expected caret power:\n{bar}");
    }

    #[test]
    fn constant_base_uses_native_caret() {
        let m = Model::untyped("cbpow");
        variable!(m, 0.0 <= x <= 5.0);
        let two = Expr::constant(x.arena(), 2.0);
        objective!(m, Min, two.pow(x));
        let bar = render(&m);
        assert!(bar.contains("2 ^ x0"), "expected native b^x:\n{bar}");
        assert!(!bar.contains("exp("), "constant base must not rewrite to exp/log:\n{bar}");
    }

    #[test]
    fn variable_exponent_is_a_native_power() {
        let m = Model::untyped("vpow");
        variable!(m, 0.1 <= x <= 10.0);
        variable!(m, 0.1 <= y <= 10.0);
        objective!(m, Min, x.pow(y));
        let bar = render(&m);
        assert!(bar.contains("(x0 ^ x1)"), "{bar}");
        assert!(!bar.contains("exp(") && !bar.contains("log("), "no exp/log rewrite:\n{bar}");
    }

    #[test]
    fn negative_constant_base_requires_an_integer_exponent() {
        let m = Model::untyped("negbase");
        variable!(m, 0.0 <= y <= 3.0);
        let base = Expr::constant(y.arena(), -2.0);
        objective!(m, Min, base.pow(y));
        let error = build_bar(&m, &BaronOptions::default()).unwrap_err();
        assert!(error.to_string().contains("integer exponent"), "{error}");

        let m = Model::untyped("negbase_int");
        variable!(m, 0.0 <= n <= 3.0, Int);
        let base = Expr::constant(n.arena(), -2.0);
        objective!(m, Min, base.pow(n));
        assert!(render(&m).contains("((-2) ^ x0)"));
    }

    #[test]
    fn added_functions_use_supported_powers_and_native_log10() {
        let m = Model::untyped("added_functions");
        variable!(m, 0.1 <= x <= 10.0);
        objective!(m, Min, x.sqrt() + x.exp2() + x.log10());
        let bar = render(&m);
        assert!(bar.contains(") ^ 0.5)"), "sqrt mapping:\n{bar}");
        assert!(bar.contains("2 ^ ("), "exp2 mapping:\n{bar}");
        assert!(bar.contains("log10(x0)"), "log10 mapping:\n{bar}");
    }

    #[test]
    fn baron_2026_12_functions_are_native() {
        let m = Model::untyped("native_functions");
        variable!(m, 0.1 <= x <= 10.0);
        variable!(m, 0.1 <= y <= 10.0);
        let terms: [Expr; 15] = [
            x.sin(),
            x.cos(),
            x.atan(),
            x.tanh(),
            x.floor(),
            x.ceil(),
            x.trunc(),
            x.round(),
            x.fract(),
            x.entropy(),
            x.norm_cdf(),
            x % 3.0,
            x.signpow(1.5),
            x.centropy(y),
            x.min(y).max(x + y),
        ]
        .map(Into::into);
        let objective = terms.into_iter().reduce(|a, b| a + b).unwrap();
        objective!(m, Min, objective);
        let bar = render(&m);
        for expected in [
            "sin(x0)",
            "cos(x0)",
            "arctan(x0)",
            "tanh(x0)",
            "floor(x0)",
            "ceil(x0)",
            "trunc(x0)",
            "round(x0)",
            "frac(x0)",
            "entropy(x0)",
            "errorf(x0)",
            "mod(x0, 3)",
            "signpower(x0, 1.5)",
            "centropy(x0, x1, 1e-20)",
            "max(min(x0, x1), ",
        ] {
            assert!(bar.contains(expected), "missing {expected}:\n{bar}");
        }
    }

    #[test]
    fn mod_requires_a_nonzero_constant_divisor() {
        for zero in [false, true] {
            let m = Model::untyped("mod");
            variable!(m, 1.0 <= x <= 5.0);
            variable!(m, 1.0 <= y <= 5.0);
            let expression = if zero { x % 0.0 } else { x % y };
            objective!(m, Min, expression);
            let error = build_bar(&m, &BaronOptions::default()).unwrap_err();
            assert!(error.to_string().contains("nonzero constant"), "{error}");
        }
    }

    #[test]
    fn constant_operands_are_folded() {
        let m = Model::untyped("fold");
        variable!(m, 1.0 <= x <= 5.0);
        let two = Expr::constant(x.arena(), 4.0).sqrt();
        objective!(m, Min, x.modulo(two));
        let bar = render(&m);
        assert!(bar.contains("mod(x0, 2)"), "{bar}");
    }

    #[test]
    fn quadratic_constraint_keeps_rhs() {
        let m = Model::untyped("qcp");
        variable!(m, 0.0 <= x <= 5.0);
        variable!(m, 0.0 <= y <= 5.0);
        constraint!(m, xy, x * y <= 4.0);
        objective!(m, Min, x + y);
        let bar = render(&m);
        assert!(bar.contains("x0") && bar.contains("x1"), "{bar}");
        assert!(bar.contains("<= 4;"), "{bar}");
    }

    #[test]
    fn feasibility_problem_minimizes_zero() {
        let m = Model::untyped("feas");
        variable!(m, 0.0 <= x <= 1.0);
        constraint!(m, c, x <= 1.0);
        objective!(m, Feasibility);
        let bar = render(&m);
        assert!(bar.contains("OBJ: minimize 0;"), "{bar}");
    }

    #[test]
    fn the_renderer_accepts_exactly_the_profile_operators() {
        use oximo_solver::ExpressionOperator as Op;
        type Build = for<'a> fn(&Expr<'a>, &Expr<'a>) -> Expr<'a>;
        let unary: [(UnaryOp, Build); 29] = [
            (UnaryOp::Abs, |x, _| x.abs().into()),
            (UnaryOp::Sqrt, |x, _| x.sqrt().into()),
            (UnaryOp::Cbrt, |x, _| x.cbrt().into()),
            (UnaryOp::Exp, |x, _| x.exp().into()),
            (UnaryOp::Exp2, |x, _| x.exp2().into()),
            (UnaryOp::Expm1, |x, _| x.expm1().into()),
            (UnaryOp::Log, |x, _| x.log().into()),
            (UnaryOp::Log2, |x, _| x.log2().into()),
            (UnaryOp::Log10, |x, _| x.log10().into()),
            (UnaryOp::Log1p, |x, _| x.log1p().into()),
            (UnaryOp::Sin, |x, _| x.sin().into()),
            (UnaryOp::Cos, |x, _| x.cos().into()),
            (UnaryOp::Tan, |x, _| x.tan().into()),
            (UnaryOp::Asin, |x, _| x.asin().into()),
            (UnaryOp::Acos, |x, _| x.acos().into()),
            (UnaryOp::Atan, |x, _| x.atan().into()),
            (UnaryOp::Sinh, |x, _| x.sinh().into()),
            (UnaryOp::Cosh, |x, _| x.cosh().into()),
            (UnaryOp::Tanh, |x, _| x.tanh().into()),
            (UnaryOp::Asinh, |x, _| x.asinh().into()),
            (UnaryOp::Acosh, |x, _| x.acosh().into()),
            (UnaryOp::Atanh, |x, _| x.atanh().into()),
            (UnaryOp::Floor, |x, _| x.floor().into()),
            (UnaryOp::Ceil, |x, _| x.ceil().into()),
            (UnaryOp::Trunc, |x, _| x.trunc().into()),
            (UnaryOp::Round, |x, _| x.round().into()),
            (UnaryOp::Fract, |x, _| x.fract().into()),
            (UnaryOp::Entropy, |x, _| x.entropy().into()),
            (UnaryOp::NormCdf, |x, _| x.norm_cdf().into()),
        ];
        let binary: [(Op, Build); 7] = [
            (Op::Atan2, |x, y| x.atan2(y).into()),
            (Op::Min, |x, y| x.min(y).into()),
            (Op::Max, |x, y| x.max(y).into()),
            (Op::VariablePower, |x, y| x.pow(y)),
            (Op::Binary(BinaryOp::Rem), |x, _| (x % 2.0).into()),
            (Op::Binary(BinaryOp::SignPow), |x, _| x.signpow(1.5).into()),
            (Op::Binary(BinaryOp::CEntropy), |x, y| x.centropy(y).into()),
        ];
        let cases = unary.into_iter().map(|(op, build)| (Op::Unary(op), build)).chain(binary);
        let profile = crate::Baron::static_profile();
        for (operator, build) in cases {
            let m = Model::untyped("operator");
            variable!(m, 0.5 <= x <= 0.9);
            variable!(m, 0.5 <= y <= 0.9);
            let (x, y): (Expr, Expr) = (x.into(), y.into());
            objective!(m, Min, build(&x, &y));
            assert_eq!(
                build_bar(&m, &BaronOptions::default()).is_ok(),
                profile.supports_operator(operator),
                "renderer and profile disagree on {operator}"
            );
        }
    }

    #[test]
    fn tan_is_rejected() {
        let m = Model::untyped("trig");
        variable!(m, -1.0 <= x <= 1.0);
        objective!(m, Min, x.tan());
        let err = build_bar(&m, &BaronOptions::default()).unwrap_err();
        assert!(matches!(
            err,
            SolverError::UnsupportedNonlinearOperator { backend: "BARON", operator: "tan" }
        ));
    }

    #[test]
    fn structural_extrema_are_native_and_n_ary() {
        let m = Model::untyped("extrema");
        variable!(m, -1.0 <= x <= 1.0);
        variable!(m, -1.0 <= y <= 1.0);
        variable!(m, -1.0 <= z <= 1.0);
        objective!(m, Min, x.min(y).min(z));
        let bar = render(&m);
        assert!(bar.contains("min(x0, x1, x2)"), "{bar}");
    }

    #[test]
    fn semicontinuous_is_rejected() {
        let m = Model::untyped("semi");
        variable!(m, x <= 10.0, SemiCont(1.0));
        objective!(m, Min, x);
        let err = build_bar(&m, &BaronOptions::default()).unwrap_err();
        assert!(matches!(err, SolverError::Backend(_)));
    }

    #[test]
    fn constant_constraint_is_rejected() {
        let m = Model::untyped("constc");
        variable!(m, 0.0 <= x <= 5.0);
        // x - x folds to a constant left-hand side, which BARON would reject.
        constraint!(m, trivial, x - x <= 1.0);
        objective!(m, Min, x);
        let err = build_bar(&m, &BaronOptions::default()).unwrap_err();
        match err {
            SolverError::Backend(msg) => assert!(msg.contains("no variables"), "{msg}"),
            other => panic!("expected Backend error, got {other:?}"),
        }
    }

    #[test]
    fn binary_fixed_to_one_emits_lower_bound() {
        let m = Model::untyped("fix1");
        variable!(m, b, Bin);
        m.fix(b, 1.0).unwrap();
        objective!(m, Min, b);
        let bar = render(&m);
        assert!(bar.contains("BINARY_VARIABLES x0;"), "{bar}");
        // lb=1 differs from the binary default 0, so it must be emitted.
        assert!(bar.contains("LOWER_BOUNDS{"), "{bar}");
        assert!(bar.contains("x0: 1;"), "fixed-to-1 binary must pin lb:\n{bar}");
    }

    #[test]
    fn binary_fixed_to_zero_emits_upper_bound() {
        let m = Model::untyped("fix0");
        variable!(m, b, Bin);
        m.fix(b, 0.0).unwrap();
        objective!(m, Min, b);
        let bar = render(&m);
        // ub=0 differs from the binary default 1, so it must be emitted.
        assert!(bar.contains("UPPER_BOUNDS{"), "{bar}");
        assert!(bar.contains("x0: 0;"), "fixed-to-0 binary must pin ub:\n{bar}");
    }

    #[test]
    fn starting_point_emitted_when_initial_set() {
        let m = Model::untyped("start");
        variable!(m, 0.0 <= x <= 10.0);
        m.set_initial(x, 3.5).unwrap();
        objective!(m, Min, x * x);
        let bar = render(&m);
        assert!(bar.contains("STARTING_POINT{"), "{bar}");
        assert!(bar.contains("x0: 3.5;"), "{bar}");
    }

    #[test]
    fn termination_from_banner() {
        // `map_status(res, model_status)`. The results-file banner
        // (manual, Section 5.2) drives the termination reason,
        // the model status is the fallback.
        let nc = "*** Normal completion ***";
        assert_eq!(map_status(nc, 1), TerminationStatus::Optimal);
        assert_eq!(map_status(nc, 2), TerminationStatus::Infeasible);
        assert_eq!(map_status(nc, 3), TerminationStatus::Unbounded);
        // Limit / interrupt banners are authoritative regardless of model status,
        // and a feasible incumbent is kept via the primal status.
        assert_eq!(
            map_status("*** Max. allowable work units exceeded ***", 4),
            TerminationStatus::WorkLimit
        );
        assert_eq!(
            map_status("*** Max. allowable nodes in memory reached ***", 4),
            TerminationStatus::NodeLimit
        );
        assert_eq!(
            map_status("*** Max. allowable BaR iterations reached ***", 4),
            TerminationStatus::IterationLimit
        );
        assert_eq!(
            map_status("*** Max. allowable time exceeded ***", 4),
            TerminationStatus::TimeLimit
        );
        assert_eq!(
            map_status("*** Problem is numerically sensitive ***", 4),
            TerminationStatus::NumericError
        );
        assert_eq!(
            map_status("*** Search interrupted by user ***", 4),
            TerminationStatus::Interrupted
        );
        assert_eq!(map_status("*** Heuristic termination ***", 4), TerminationStatus::Feasible);
        assert_eq!(
            map_status("*** Insufficient Memory for Data structures ***", 4),
            TerminationStatus::MemoryLimit
        );
        assert_eq!(
            map_status("*** User did not provide appropriate variable bounds ***", 4),
            TerminationStatus::Other("baron_missing_bounds".into())
        );
        // No recognizable banner falls back to the model status.
        assert_eq!(map_status("", 1), TerminationStatus::Optimal);
    }

    #[test]
    fn mapped_banners_preserve_raw_status() {
        let cases = [
            ("*** Normal completion ***", 1, TerminationStatus::Optimal),
            ("*** Max. allowable work units exceeded ***", 4, TerminationStatus::WorkLimit),
            ("*** Max. allowable nodes in memory reached ***", 4, TerminationStatus::NodeLimit),
            ("*** Max. allowable BaR iterations reached ***", 4, TerminationStatus::IterationLimit),
            ("*** Max. allowable time exceeded ***", 4, TerminationStatus::TimeLimit),
            ("*** Problem is numerically sensitive ***", 4, TerminationStatus::NumericError),
            ("*** Search interrupted by user ***", 4, TerminationStatus::Interrupted),
            ("*** BARON stopped after an access violation ***", 4, TerminationStatus::Interrupted),
            ("*** Heuristic termination ***", 4, TerminationStatus::Feasible),
            ("*** Insufficient Memory for Data structures ***", 4, TerminationStatus::MemoryLimit),
            (
                "*** User did not provide appropriate variable bounds ***",
                4,
                TerminationStatus::Other("baron_missing_bounds".into()),
            ),
        ];

        for (banner, model_status, expected) in cases {
            assert_eq!(map_status(banner, model_status), expected);
            assert_eq!(termination_banner(banner), Some(banner));

            let tim = format!("m 0 0 0 0 0 0 1 {model_status} 0 0 0 0 0 0.0");
            let result = finalize_parsed(
                parse_solution(
                    &tim,
                    banner,
                    ObjectiveSense::Minimize,
                    std::time::Duration::ZERO,
                    None,
                    &[],
                    &[],
                    &[],
                    &[],
                    ModelId::UNASSIGNED,
                    &oximo_solver::ParameterSnapshot::default(),
                ),
                0,
            );
            assert_eq!(result.termination, expected);
            assert_eq!(result.raw_status.as_deref(), Some(banner));
        }
    }

    #[test]
    fn parse_tim_picks_objective_by_sense() {
        // name ncon nvar a b lower upper solver model c iters nodeopt ... wall
        let tim = "m 1 2 0 0 1.5 9.5 1 1 0 42 7 0 0 0.42";
        let r = finalize_parsed(
            parse_solution(
                tim,
                "",
                ObjectiveSense::Minimize,
                std::time::Duration::ZERO,
                None,
                &[],
                &[],
                &[],
                &[],
                ModelId::UNASSIGNED,
                &oximo_solver::ParameterSnapshot::default(),
            ),
            0,
        );
        assert_eq!(r.termination, TerminationStatus::Optimal);
        assert_eq!(r.objective(), Some(9.5)); // upper bound for minimize
        assert_eq!(r.iterations, 42); // branch-and-reduce iterations from tim[10]
        assert_eq!(r.node_count, Some(42));
        assert!(r.raw_status.as_deref().unwrap().contains("model_status=1"));
        let r = finalize_parsed(
            parse_solution(
                tim,
                "",
                ObjectiveSense::Maximize,
                std::time::Duration::ZERO,
                None,
                &[],
                &[],
                &[],
                &[],
                ModelId::UNASSIGNED,
                &oximo_solver::ParameterSnapshot::default(),
            ),
            0,
        );
        assert_eq!(r.objective(), Some(1.5)); // lower bound for maximize
    }

    #[test]
    fn absent_dual_section_has_no_coordinate_buffers() {
        let variables: Vec<_> = (0..1_000_000).map(VarId).collect();
        let (dual, reduced, prices) = parse_dual_solution(
            "No dual information is available",
            &variables,
            &[ConstraintId(999_999)],
            &[],
        );
        assert_eq!(dual.slot_count(), 0);
        assert_eq!(reduced.slot_count(), 0);
        assert!(prices.is_empty());
    }

    #[test]
    fn last_dual_banner_without_captured_multipliers_is_unknown() {
        let parameters = oximo_solver::ParameterSnapshot::default();
        let primal = "The best solution found is:\nx0 0 0 1\nThe above solution has an objective value of: 0\n";
        let banner = "\n >>> Corresponding dual solution vector is:\n >>> Variable no. Marginal\n";
        for blocks in [
            format!("{banner}invalid\n"),
            format!("{banner}1 0\n{banner}invalid\n"),
            format!("{banner}1 inf\n"),
        ] {
            let parsed = parse_solution(
                "m 0 1 0 0 0 0 1 1 0 0 0 0 0 0",
                &format!("{primal}{blocks}"),
                ObjectiveSense::Minimize,
                std::time::Duration::ZERO,
                Some("native log".into()),
                &[VarId(0)],
                &[],
                &[],
                &[],
                ModelId::UNASSIGNED,
                &parameters,
            );
            assert_eq!(parsed.dual_status, DualStatus::Unknown);
            assert_eq!(parsed.value(VarId(0)), Some(0.0));
            assert!(
                parsed
                    .raw_log
                    .as_deref()
                    .unwrap()
                    .contains("native log\nReported dual section captured no usable multipliers")
            );
        }

        let parsed = parse_solution(
            "m 0 1 0 0 0 0 1 1 0 0 0 0 0 0",
            &format!("{primal}{banner}1 0\n"),
            ObjectiveSense::Minimize,
            std::time::Duration::ZERO,
            None,
            &[VarId(0)],
            &[],
            &[],
            &[],
            ModelId::UNASSIGNED,
            &parameters,
        );
        assert_eq!(parsed.dual_status, DualStatus::FeasiblePoint);
        assert_eq!(parsed.reduced_costs.get(VarId(0)), Some(0.0));
        assert!(parsed.raw_log.is_none());
    }

    #[test]
    fn active_native_groups_require_their_own_multiplier_evidence() {
        let model = Model::untyped("native evidence groups");
        variable!(model, x);

        let row = constraint!(model, row, x >= 0.0);
        let cone = soc_constraint!(model, cone, [x] <= x);
        for (row_active, soc_active, capture_row, capture_soc, expected) in [
            (true, false, false, false, DualStatus::Unknown),
            (false, true, false, false, DualStatus::Unknown),
            (false, false, false, false, DualStatus::FeasiblePoint),
            (true, false, true, false, DualStatus::FeasiblePoint),
            (false, true, false, true, DualStatus::FeasiblePoint),
            (true, true, true, false, DualStatus::Unknown),
            (true, true, true, true, DualStatus::FeasiblePoint),
        ] {
            model.set_constraint_active(row, row_active).unwrap();
            model.set_constraint_active(cone, soc_active).unwrap();
            let mut result = SolverResult::for_model(&model);
            result.add_solution([(VarId(0), 0.0)].into_iter().collect(), None);
            result.dual_status = DualStatus::FeasiblePoint;
            result.reduced_costs.insert(VarId(0), 0.0);
            if capture_row {
                result.dual.insert(row.row_id(), 0.0);
            }
            if capture_soc {
                result.soc_dual.insert(cone.soc_id(), &[0.0, 0.0]);
            }
            let con_order = if row_active { vec![row.row_id()] } else { Vec::new() };
            require_active_dual_evidence(
                &mut result,
                con_order.iter().copied(),
                &model.soc_constraints(),
            );

            let result = finalize_result(result, &model, 1);
            assert_eq!(result.dual_status, expected);
            assert!(result.has_solution());

            if expected == DualStatus::Unknown {
                assert!(result.reduced_costs.is_empty());
            }
        }
    }

    #[test]
    fn ignored_best_table_coordinates_warn_when_the_point_is_discarded() {
        let text = "The best solution found is:\nx0 0 0 1\nx4294967295 0 9 10\nThe above solution has an objective value of: 0\n";
        let parsed = parse_solution(
            "m 0 2 0 0 0 0 1 1 0 0 0 0 0 0",
            text,
            ObjectiveSense::Minimize,
            std::time::Duration::ZERO,
            None,
            &[VarId(0), VarId(1)],
            &[],
            &[],
            &[],
            ModelId::UNASSIGNED,
            &oximo_solver::ParameterSnapshot::default(),
        );
        assert!(parsed.raw_log.as_deref().unwrap().contains("Ignored 1"));

        let finalized = finalize_parsed(parsed, 2);
        assert!(!finalized.has_solution());
        assert!(
            finalized
                .raw_log
                .as_deref()
                .unwrap()
                .contains("primal records may leave a point incomplete")
        );
    }

    #[test]
    fn best_table_ignores_out_of_range_ids_without_filling_missing_values() {
        let point = parse_best_table("The best solution found is:\nx0 0 0 1\nx4294967295 0 9 10\nThe above solution has an objective value of: 0\n", &oximo_solver::ParameterSnapshot::default(), 2, &mut 0).unwrap();
        assert_eq!(point.primal.slot_count(), 2);
        assert_eq!(point.primal.len(), 1);
        assert_eq!(point.value(VarId(0)), Some(0.0));
        assert_eq!(point.value(VarId(1)), None);
    }

    #[test]
    fn parse_res_extracts_primal() {
        let mut arena = ExprArena::new();
        let p = arena.new_param(2.0);
        let parameters = arena.parameter_snapshot();
        arena.set_param_value(p, 4.0).unwrap();
        let res = "\
junk line
The best solution found is:

  variable     xlo      xbest    xup
  x0           0.0      1.25     10
  x1           0.0      3.50     10

The above solution has an objective value of:    0.0
";
        let blocks = parse_results(
            res,
            &[VarId(0), VarId(1)],
            ObjectiveSense::Minimize,
            &parameters,
            &mut 0,
        );
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].primal.get(VarId(0)), Some(1.25));
        assert_eq!(blocks[0].primal.get(VarId(1)), Some(3.5));
        assert_eq!(blocks[0].parameters.value(p), Some(2.0));
        assert_eq!(blocks[0].parameters.values().as_ptr(), parameters.values().as_ptr());
    }

    #[test]
    fn parse_res_extracts_multiple_solutions() {
        let mut arena = ExprArena::new();
        let p = arena.new_param(2.0);
        let parameters = arena.parameter_snapshot();
        arena.set_param_value(p, 4.0).unwrap();
        let res = "\
                         *** Normal completion ***

 >>> Objective value is:           0.0000000000000000000000
 >>> Corresponding solution vector is:
 >>> Variable no.              Value
 >>>       1             1.0000000010231691049967
 >>>       2             1.0000000010231691049967

 >>> Objective value is:           0.0000000000000000000000
 >>> Corresponding solution vector is:
 >>> Variable no.              Value
 >>>       1            -.99999999996972754878755
 >>>       2            0.99999999997690125486116

 >>> Corresponding dual solution vector is:
 >>> Variable no.              Marginal
 >>>       1             0.0000000000000000000000

The best solution found is:

  variable     xlo      xbest                          xup
  x0           -2       1.00000000102316910499667e+00  2
  x1           -2       1.00000000102316910499667e+00  2

The above solution has an objective value of:  0.0000000000000000000000
";
        let blocks = parse_results(
            res,
            &[VarId(0), VarId(1)],
            ObjectiveSense::Minimize,
            &parameters,
            &mut 0,
        );
        assert_eq!(blocks.len(), 2, "expected two solution blocks: {blocks:?}");
        assert!((blocks[0].primal.get(VarId(0)).unwrap() - 1.0).abs() < 1e-6);
        assert!((blocks[0].primal.get(VarId(1)).unwrap() - 1.0).abs() < 1e-6);
        assert!((blocks[1].primal.get(VarId(0)).unwrap() + 1.0).abs() < 1e-6);
        assert!((blocks[1].primal.get(VarId(1)).unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(blocks[1].objective, Some(0.0));
        for point in &blocks {
            assert_eq!(point.parameters.value(p), Some(2.0));
            assert_eq!(point.parameters.values().as_ptr(), parameters.values().as_ptr());
        }
    }

    #[test]
    fn parse_res_reads_the_pool_after_a_numerically_sensitive_banner() {
        let res = "\
 >>> Objective value is:           0.0
 >>> Corresponding solution vector is:
 >>> Variable no.              Value
 >>>       1             0.0

                  *** Problem is numerically sensitive ***

 >>> Objective value is:           1.0
 >>> Corresponding solution vector is:
 >>> Variable no.              Value
 >>>       1             1.0

 >>> Objective value is:           2.0
 >>> Corresponding solution vector is:
 >>> Variable no.              Value
 >>>       1             2.0

The best solution found is:
";
        let blocks = parse_results(
            res,
            &[VarId(0)],
            ObjectiveSense::Maximize,
            &oximo_solver::ParameterSnapshot::default(),
            &mut 0,
        );
        let objectives: Vec<_> = blocks.iter().map(|b| b.objective).collect();
        assert_eq!(objectives, [Some(2.0), Some(1.0)], "pool after the banner, best first");
    }

    #[test]
    fn parse_dual_extracts_marginals_and_prices() {
        let res = "\
                         *** Normal completion ***

 >>> Objective value is:           5.0000000000000000000000
 >>> Corresponding solution vector is:
 >>> Variable no.              Value
 >>>       1             1.0000000000000000000000
 >>>       2             4.0000000000000000000000

 >>> Corresponding dual solution vector is:
 >>> Variable no.              Marginal
 >>>       1             0.0000000000000000000000
 >>>       2            -.50000000000000000000000
 >>> Constraint no.             Price
 >>>       1             2.0000000000000000000000
 >>>       2            -.25000000000000000000000

The best solution found is:

  variable     xlo      xbest    xup
  x0           0.0      1.0      10
  x1           0.0      4.0      10

The above solution has an objective value of:    5.0
";
        let (dual, rc, _soc) = parse_dual_solution(
            res,
            &[VarId(0), VarId(1)],
            &[ConstraintId(0), ConstraintId(1)],
            &[],
        );
        assert_eq!(rc.get(VarId(0)), Some(0.0));
        assert_eq!(rc.get(VarId(1)), Some(-0.5));
        assert_eq!(dual.get(ConstraintId(0)), Some(2.0));
        assert_eq!(dual.get(ConstraintId(1)), Some(-0.25));
        assert_eq!(dual.len(), 2);
        assert_eq!(rc.len(), 2);
    }

    #[test]
    fn parse_dual_takes_last_block_when_printed_twice() {
        let res = "\
 Solving bounding LP
 >>> Preprocessing found feasible solution
 >>> Objective value is:           6.0
 >>> Corresponding solution vector is:
 >>> Variable no.              Value
 >>>       1             6.0000000000000000000000

 >>> Corresponding dual solution vector is:
 >>> Variable no.              Marginal
 >>>       1             9.0000000000000000000000
 >>> Constraint no.            Price
 >>>       1             9.0000000000000000000000


                         *** Normal completion ***

 >>> Objective value is:           5.0
 >>> Corresponding solution vector is:
 >>> Variable no.              Value
 >>>       1             5.0000000000000000000000

 >>> Corresponding dual solution vector is:
 >>> Variable no.              Marginal
 >>>       1             0.0000000000000000000000
 >>> Constraint no.            Price
 >>>       1             1.0000000000000000000000

The best solution found is:
";
        let (dual, rc, _soc) = parse_dual_solution(res, &[VarId(0)], &[ConstraintId(0)], &[]);
        assert_eq!(rc.get(VarId(0)), Some(0.0));
        assert_eq!(dual.get(ConstraintId(0)), Some(1.0));
    }

    #[test]
    fn parse_dual_folds_range_rows_onto_one_constraint() {
        let res = "\
 >>> Corresponding dual solution vector is:
 >>> Variable no.              Marginal
 >>>       1             0.0000000000000000000000
 >>> Constraint no.             Price
 >>>       1             2.0000000000000000000000
 >>>       2            -.50000000000000000000000
";
        let (dual, _rc, _soc) =
            parse_dual_solution(res, &[VarId(0)], &[ConstraintId(0), ConstraintId(0)], &[]);
        assert_eq!(dual.len(), 1);
        assert_eq!(dual.get(ConstraintId(0)), Some(1.5)); // 2.0 + (-0.5)
    }

    #[test]
    fn parse_dual_maps_soc_rows_past_constraint_order() {
        let res = "\
 >>> Corresponding dual solution vector is:
 >>> Variable no.              Marginal
 >>>       1             0.0000000000000000000000
 >>> Constraint no.             Price
 >>>       1             2.0000000000000000000000
 >>>       2            -.75000000000000000000000
 >>>       3             0.0000000000000000000000
";
        let (dual, _rc, soc) = parse_dual_solution(
            res,
            &[VarId(0)],
            &[ConstraintId(0)],
            &[(SocConstraintId(0), None), (SocConstraintId(0), Some(0))],
        );
        assert_eq!(dual.get(ConstraintId(0)), Some(2.0));
        assert_eq!(dual.len(), 1);
        assert_eq!(soc.get(&(SocConstraintId(0), None)), Some(&-0.75));
        assert_eq!(soc.get(&(SocConstraintId(0), Some(0))), Some(&0.0));
        assert_eq!(soc.len(), 2);
    }

    #[test]
    fn soc_duals_follow_emitted_ids_across_inactive_cones() {
        let model = Model::untyped("sparse active SOCs");

        variable!(model, 0.0 <= x <= 10.0);
        objective!(model, Feasibility);
        let row = model.__add_constraint_interval("range", x, 0.0, 10.0);
        let cones: Vec<_> = [1.0, 2.0, 3.0, 4.0, 5.0]
            .into_iter()
            .enumerate()
            .map(|(i, scale)| model.add_soc_constraint(format!("cone{i}"), [x], scale * x))
            .collect();
        for i in [0, 2, 4] {
            model.set_constraint_active(cones[i], false).unwrap();
        }
        let (bar, var_order, con_order, soc_order, soc_bounds) =
            build_bar(&model, &BaronOptions::default()).unwrap();
        assert!(bar.contains("EQUATIONS c0_lo, c0_hi, soc1, soc1_sign, soc3, soc3_sign;"));
        assert_eq!(
            soc_order,
            vec![
                (cones[1].soc_id(), None),
                (cones[1].soc_id(), Some(0)),
                (cones[3].soc_id(), None),
                (cones[3].soc_id(), Some(0)),
            ]
        );

        let res = "The best solution found is:\nx0 0 2 10\nThe above solution has an objective value of: 0\n\n\
 >>> Corresponding dual solution vector is:\n\
 >>> Constraint no. Price\n\
 >>> 1 1.5\n\
 >>> 2 -0.5\n\
 >>> 3 -0.75\n\
 >>> 4 99\n\
 >>> 5 -1.25\n\
 >>> 6 98\n\
 >>> 7 97\n";
        let mut result = parse_solution(
            "m 6 1 0 0 0 0 1 1 0 0 0 0 0 0",
            res,
            ObjectiveSense::Minimize,
            std::time::Duration::ZERO,
            None,
            &var_order,
            &con_order,
            &soc_order,
            &soc_bounds,
            model.id(),
            &model.arena().parameter_snapshot(),
        );
        require_active_dual_evidence(
            &mut result,
            con_order.iter().copied(),
            &model.soc_constraints(),
        );

        let result = finalize_result(result, &model, var_order.len());
        assert_eq!(result.dual_status, DualStatus::FeasiblePoint);
        assert_eq!(result.dual.get(row), Some(1.0));
        assert_eq!(result.soc_dual.get(cones[1].soc_id()).map(|z| z[0]), Some(6.0 + 99.0));
        assert_eq!(result.soc_dual.get(cones[3].soc_id()).map(|z| z[0]), Some(20.0 + 98.0));
        assert_eq!(result.soc_dual.len(), 2);

        for i in [0, 2, 4] {
            assert_eq!(result.soc_dual.get(cones[i].soc_id()), None);
        }
    }

    #[test]
    fn free_row_from_infinite_bound_emits_no_equation() {
        let capacity = [f64::INFINITY, 10.0];
        let m = Model::untyped("freerow");
        variable!(m, 0.0 <= x[i in 0..2] <= 10.0);
        constraint!(m, cap[i in 0..2], x[i] <= capacity[i]);
        objective!(m, Max, x[0] + x[1]);

        let (bar, _vars, con_order, _soc_order, _soc) =
            build_bar(&m, &BaronOptions::default()).expect("build_bar");

        assert!(bar.contains("EQUATIONS c1;"), "{bar}");
        assert!(!bar.contains("c0"), "free row must emit nothing: {bar}");
        assert_eq!(con_order, vec![ConstraintId(1)], "{con_order:?}");
    }

    #[cfg(feature = "benchmark-support")]
    #[test]
    fn benchmark_render_uses_equation_rows_for_ranges() {
        let m = Model::untyped("benchmark-range");
        let x = m.__var("x").lb(-5.0).ub(5.0).build();
        m.__add_constraint_interval("free", x, f64::NEG_INFINITY, f64::INFINITY);
        m.__add_constraint_interval("range", x, 1.0, 3.0);

        let parallel = super::benchmark_support::render_equations(&m, true).unwrap();
        let serial = super::benchmark_support::render_equations(&m, false).unwrap();

        assert_eq!(parallel, serial, "benchmark rendering must preserve BARON output");
        assert!(parallel.contains("EQUATIONS c1_lo, c1_hi;"), "{parallel}");
        assert!(parallel.contains("c1_lo:") && parallel.contains("c1_hi:"), "{parallel}");
        assert!(!parallel.contains("c0"), "unconstrained row must emit nothing: {parallel}");
    }

    #[cfg(feature = "benchmark-support")]
    #[test]
    fn benchmark_render_rejects_soc_terms_without_finite_coefficients() {
        let model = Model::untyped("benchmark-soc");
        variable!(model, x);
        variable!(model, t >= 0.0);
        param!(model, p = 1.0);
        soc_constraint!(model, cone, [p * x + p * x] <= t);

        let render = |parallel| super::benchmark_support::render_equations(&model, parallel);
        assert_eq!(render(true).unwrap(), render(false).unwrap());

        p.set_param_value(1e308).unwrap();
        for parallel in [false, true] {
            let error = render(parallel).unwrap_err().to_string();
            assert!(error.contains("a constant or coefficient has the value"), "{error}");
        }
    }

    #[test]
    fn parse_dual_absent_section_leaves_maps_empty() {
        let res = "\
                         *** Normal completion ***

 >>> Objective value is:           5.0
 >>> Corresponding solution vector is:
 >>> Variable no.              Value
 >>>       1             1.0

No dual information is available.

The best solution found is:
";
        let (dual, rc, soc) = parse_dual_solution(res, &[VarId(0)], &[ConstraintId(0)], &[]);
        assert!(dual.is_empty());
        assert!(rc.is_empty());
        assert!(soc.is_empty());
    }

    #[test]
    fn parse_solution_populates_duals_alongside_pool() {
        let tim = "m 1 2 0 0 0 0 1 1 0 42 7 0 0 0.42";
        let res = "\
                         *** Normal completion ***

 >>> Objective value is:           0.0000000000000000000000
 >>> Corresponding solution vector is:
 >>> Variable no.              Value
 >>>       1             1.0000000000000000000000
 >>>       2             1.0000000000000000000000

 >>> Objective value is:           0.0000000000000000000000
 >>> Corresponding solution vector is:
 >>> Variable no.              Value
 >>>       1            -.99999999996972754878755
 >>>       2            0.99999999997690125486116

 >>> Corresponding dual solution vector is:
 >>> Variable no.              Marginal
 >>>       1             0.0000000000000000000000
 >>>       2             1.5000000000000000000000
 >>> Constraint no.             Price
 >>>       1            -3.0000000000000000000000

The best solution found is:

  variable     xlo      xbest    xup
  x0           -2       1.0      2
  x1           -2       1.0      2

The above solution has an objective value of:  0.0
";
        let r = finalize_parsed(
            parse_solution(
                tim,
                res,
                ObjectiveSense::Minimize,
                std::time::Duration::ZERO,
                None,
                &[VarId(0), VarId(1)],
                &[ConstraintId(0)],
                &[],
                &[],
                ModelId::UNASSIGNED,
                &oximo_solver::ParameterSnapshot::default(),
            ),
            2,
        );
        assert_eq!(r.result_count(), 2);
        assert_eq!(r.reduced_costs.get(VarId(1)), Some(1.5));
        assert_eq!(r.dual.get(ConstraintId(0)), Some(-3.0));
        assert_eq!(r.dual.len(), 1);
    }

    #[test]
    fn parse_iis_extracts_rows_and_columns() {
        // Captured from a real BARON run (CompIIS: 1) on an infeasible model.
        let res = "\
 >>> Problem solved during preprocessing
 Lower bound is   infinity
 IIS contains 1 row and 2 columns as follows:
  c0   Upper
  x0   Lower
  x1   Lower


                         *** Normal completion ***
";
        let iis = parse_iis(res);
        assert_eq!(iis.constraints, vec![ConstraintId(0)]);
        assert_eq!(iis.soc_constraints, Vec::<oximo_core::SocConstraintId>::new());
        assert_eq!(
            iis.var_bounds,
            vec![(VarId(0), VarBoundKind::Lower), (VarId(1), VarBoundKind::Lower)]
        );
    }

    #[test]
    fn parse_iis_maps_ranges_and_socs_and_dedups() {
        let res = "\
 IIS contains 3 rows and 1 column as follows:
  c2_lo   Lower
  c2_hi   Upper
  soc0   Upper
  soc0_sign   Lower
  x5   Upper
";
        let iis = parse_iis(res);
        assert_eq!(iis.constraints, vec![ConstraintId(2)]);
        assert_eq!(iis.soc_constraints, vec![SocConstraintId(0)]);
        assert_eq!(iis.var_bounds, vec![(VarId(5), VarBoundKind::Upper)]);
    }

    #[test]
    fn parse_iis_handles_non_guaranteed_banner() {
        let res = "\
 >>> Problem solved during preprocessing
 Lower bound is   infinity
 Irreducibility of the IS provided cannot be guaranteed
 (I)IS contains 2 rows and 0 columns as follows:
  c0   Lower
  c1   Upper


                         *** Normal completion ***
";
        let iis = parse_iis(res);
        assert_eq!(iis.constraints, vec![ConstraintId(0), ConstraintId(1)]);
        assert_eq!(iis.var_bounds, Vec::<(VarId, VarBoundKind)>::new());
    }

    #[test]
    fn parse_iis_absent_block_is_empty() {
        let res = "*** Normal completion ***\nThe best solution found is:\n";
        assert!(parse_iis(res).is_empty());
    }

    #[test]
    fn no_solution_node_minus_three_leaves_primal_empty() {
        // model=1 (optimal) but nodeopt = -3 => no solution vector. We surface a
        // result without a point, because it carries no primal data,
        // so it must NOT count as a usable solution.
        let tim = "m 1 1 0 0 0 0 1 1 0 0 -3 0 0 0.01";
        let res = "The best solution found is:\n\n\n  x0  0  9.9\n";
        let r = finalize_parsed(
            parse_solution(
                tim,
                res,
                ObjectiveSense::Minimize,
                std::time::Duration::ZERO,
                None,
                &[VarId(0)],
                &[],
                &[],
                &[],
                ModelId::UNASSIGNED,
                &oximo_solver::ParameterSnapshot::default(),
            ),
            1,
        );
        assert_eq!(r.result_count(), 0);
        assert_eq!(r.primal_status, PrimalStatus::NoSolution);
        assert!(r.primal().is_none());
        assert!(r.value(VarId(0)).is_none(), "nodeopt -3 must not yield a variable value");
    }
}
