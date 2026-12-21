use oximo_core::ModelCore;
use oximo_solver::prepare::{AffineTerms, LoweringContext, PreparedExpressions};
use oximo_solver::reconstruct::{finalize_result, require_active_dual_evidence};
use oximo_solver::{SolutionValueId, SolutionValues};
use std::borrow::Cow;
use std::fmt::Write as FmtWrite;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use std::{fs, io};

static SOLVE_ID: AtomicU64 = AtomicU64::new(0);

use oximo_core::{
    AlgebraicConstraint, ConstraintId, Domain, IndicatorConstraint, ModelId, ModelSignature,
    Objective, ObjectiveSense, ResolvedVariable, Sense, SocConstraint, SocConstraintId,
    SosConstraint, SosMember, SosType, VarId,
};
use oximo_expr::{BinaryOp, ExprArena, ExprId, ExprNode, LinearTerms, UnaryOp};
use oximo_solver::{
    DualStatus, PrimalStatus, SolutionPoint, SolverError, SolverResult, TerminationStatus,
};
use rustc_hash::FxHashMap;

use crate::GamsOptions;
use crate::options::write_options;

/// Write `model` to a temporary GAMS `.gms` file, execute the GAMS solver, and
/// return the parsed [`SolverResult`].
///
/// `exec` is an optional override for the GAMS executable path; `None` uses
/// `"gams"` resolved from `PATH`.
///
/// # Errors
///
/// Returns [`SolverError`] on an unsupported model structure, nonlinear expressions,
/// a missing GAMS executable, GAMS compilation errors, or I/O failures.
///
/// # Panics
///
/// Panics if variable indices overflow `u32`.
#[expect(clippy::too_many_lines)]
pub fn solve(
    model: &ModelCore,
    opts: &GamsOptions,
    exec: Option<&str>,
) -> Result<SolverResult, SolverError> {
    let prepared =
        oximo_solver::Solver::profile(&crate::Gams::default(), opts).prepare_checked(model)?;
    let parameters = prepared.arena().parameter_snapshot();
    let mixed_integer = prepared.signature().has_discrete_variables();
    let solve_type = validated_solve_type(&prepared, opts)?;
    for indicator in prepared.constraints().indicators().iter().filter(|c| c.active) {
        prepared.require_linear(indicator.lhs, || {
            format!("the consequent of indicator constraint {:?}", indicator.name)
        })?;
    }
    let vars = prepared.variables();
    let model_constraints = prepared.constraints();
    let constraints = model_constraints.algebraic();
    let socs = prepared.constraints().second_order_cones();
    let sos_constraints = prepared.constraints().special_ordered_sets();
    let indicators = prepared.constraints().indicators();
    let objective = prepared.objective();
    let sense = objective.as_ref().map_or(ObjectiveSense::Minimize, |o| o.sense);
    // The affine members of each active explicit cone, kept to rescale the
    // squared-form `eq_soc{i}` marginal back to the cone dual after the solve
    // (see `parseoximo_solution`).
    let soc_forms = explicit_soc_forms(&prepared, socs)?;

    let sense_kw = match sense {
        ObjectiveSense::Minimize => "minimizing",
        ObjectiveSense::Maximize => "maximizing",
    };

    let mut gms = String::with_capacity(4096);
    let solver_opt = build_model_section(
        &mut gms,
        solve_type,
        &prepared,
        vars,
        constraints,
        socs,
        sos_constraints,
        indicators,
        objective,
        sense_kw,
        opts,
    )?;

    // - Temp directory
    // Combine timestamp with a per-process atomic counter so concurrent
    // invocations (e.g. parallel threads) never share a directory.
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let id = SOLVE_ID.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!("oximo_gams_{ts}_{id}"));
    fs::create_dir_all(&tmp_dir)
        .map_err(|e| SolverError::Backend(format!("cannot create temp dir: {e}")))?;

    let sol_path = tmp_dir.join("solution.txt");
    write_solution_puts(&mut gms, vars.len(), constraints, &soc_forms);

    // - Write .gms file
    let gms_path = tmp_dir.join("model.gms");
    fs::write(&gms_path, &gms)
        .map_err(|e| SolverError::Backend(format!("cannot write .gms file: {e}")))?;

    // - Write solver opt file (if any)
    if let Some((ref fname, ref content)) = solver_opt {
        fs::write(tmp_dir.join(fname), content)
            .map_err(|e| SolverError::Backend(format!("cannot write solver opt file: {e}")))?;
    }

    // - Execute GAMS
    let gams_exec =
        opts.gams_path.as_deref().and_then(std::path::Path::to_str).or(exec).unwrap_or("gams");

    let verbose = opts.universal.verbose.unwrap_or(false);

    let started = Instant::now();
    let mut cmd = std::process::Command::new(gams_exec);
    cmd.arg(&gms_path);
    if !verbose {
        cmd.arg("lo=0");
    }
    cmd.current_dir(&tmp_dir);

    // When verbose, inherit stdio so that GAMS writes directly to the terminal in
    // real time. When silent, capture output so errors can be surfaced later.
    let launch_err = |e: io::Error| {
        let _ = fs::remove_dir_all(&tmp_dir);
        if e.kind() == io::ErrorKind::NotFound {
            SolverError::Backend(format!(
                "GAMS executable '{gams_exec}' not found. \
                Install GAMS and ensure it is on PATH, or set the 'gams_path' option."
            ))
        } else {
            SolverError::Backend(format!("failed to launch GAMS: {e}"))
        }
    };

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

    // - Parse solution file
    // Check the solution file before the exit code: GAMS may return a
    // non-zero exit on infeasible/unbounded models while still writing a
    // valid modelstat to the PUT file.
    let mut result = if sol_path.exists() {
        let content = fs::read_to_string(&sol_path)
            .map_err(|e| SolverError::Backend(format!("cannot read solution file: {e}")))?;
        let mut result = parseoximo_solution(
            &content,
            &soc_forms,
            mixed_integer,
            elapsed,
            raw_log,
            &parameters,
            (vars.len(), constraints.len()),
        );
        // If a sub-solver wrote a solution pool (e.g. CPLEX `solnpool`), surface
        // every pooled point. The model itself emits no GDX, so any pool GDX in
        // the run directory came from the user's option file.
        if result.solutions.first().is_some_and(|point| {
            point.primal.len() == vars.len()
                && point
                    .primal
                    .as_dense()
                    .is_some_and(|values| values.iter().all(|value| value.is_finite()))
        }) {
            let (pool, ignored) =
                read_solution_pool(&tmp_dir, gams_exec, sense, &parameters, vars.len());
            if ignored != 0 {
                let log = result.raw_log.get_or_insert_with(String::new);
                if !log.is_empty() {
                    log.push('\n');
                }
                let _ = write!(
                    log,
                    "Ignored {ignored} pool variable coordinates outside captured slot counts; affected points may be incomplete."
                );
            }

            if !pool.is_empty()
                && let Some(incumbent) = result.solutions.pop()
            {
                result.solutions = merge_pool(incumbent, pool);
            }
        }
        result
    } else {
        // No solution file. GAMS must have failed before the Solve statement
        // (compilation error, license error, etc.).  Fall back to the listing.
        let listing = fs::read_to_string(tmp_dir.join("model.lst")).unwrap_or_default();
        let _ = fs::remove_dir_all(&tmp_dir);
        let report = summarize_listing(&listing);
        let detail = if exit_ok {
            format!("GAMS did not produce a solution file.\n{report}")
        } else {
            format!("GAMS exited with a non-zero exit code.\n{report}")
        };
        return Err(SolverError::Backend(detail));
    };

    let _ = fs::remove_dir_all(&tmp_dir);
    result.solver_name = Some(gams_solver_label(opts));
    result.model_id = model.id();
    require_active_dual_evidence(&mut result, active_dual_rows(constraints), socs);
    Ok(finalize_result(result, model, vars.len()))
}

fn active_dual_rows(rows: &[AlgebraicConstraint]) -> impl Iterator<Item = ConstraintId> + '_ {
    rows.iter()
        .enumerate()
        .filter(|(_, row)| row.active && (row.lower.is_finite() || row.upper.is_finite()))
        .map(|(index, _)| ConstraintId(u32::try_from(index).unwrap()))
}

/// Backend label for the result: `GAMS/<sub-solver>` when a sub-solver is
/// configured, otherwise just `GAMS`. When none is set, GAMS selects its own
/// default solver for the model type, whose name we do not resolve here.
fn gams_solver_label(opts: &GamsOptions) -> Cow<'static, str> {
    match &opts.solver {
        Some(cfg) => Cow::Owned(format!("{}/{}", crate::Gams::NAME, cfg.gams_name())),
        None => Cow::Borrowed(crate::Gams::NAME),
    }
}

/// Extract the compilation-error section from a GAMS `.lst` listing.
///
/// A raw listing echoes every source line of the model with the diagnostics
/// buried among them on lines prefixed by `****`.
/// This keeps those `****` marker lines word for word, each preceded by the source
/// line it points at, and drops the unrelated echo. The markers are kept as GAMS
/// prints them so the `$<code>` carets stay aligned under the offending column,
/// and the listing's `\r\n` endings are normalized to `\n` so the result renders
/// across multiple lines instead of collapsing onto one.
/// If no `****` markers are found (e.g. a license or runtime failure)
/// the original listing is returned so no detail is lost.
fn summarize_listing(listing: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    let mut last_src: Option<&str> = None;
    let mut src_emitted = false;

    for raw in listing.lines() {
        let line = raw.trim_end();
        if let Some(rest) = line.strip_prefix("****") {
            if rest.contains("ERROR(S)") || rest.contains("WARNING(S)") {
                out.push(line);
                continue;
            }
            if !src_emitted {
                if let Some(src) = last_src {
                    out.push(src);
                }
                src_emitted = true;
            }
            out.push(line);
        } else if !line.trim().is_empty() {
            last_src = Some(line);
            src_emitted = false;
        }
    }

    if out.is_empty() {
        return listing.trim_end().to_string();
    }
    out.join("\n")
}

fn write_solution_puts(
    gms: &mut String,
    n_variables: usize,
    constraints: &[AlgebraicConstraint],
    soc_forms: &[(SocConstraintId, oximo_core::SocForm)],
) {
    writeln!(gms, "File oximo_sol / 'solution.txt' /;").unwrap();
    writeln!(gms, "Put oximo_sol;").unwrap();
    writeln!(gms, "Put 'STATUS=' oximo_m.modelstat:0:0 /;").unwrap();
    writeln!(gms, "Put 'SOLVESTAT=' oximo_m.solvestat:0:0 /;").unwrap();
    writeln!(gms, "Put 'ITER=' oximo_m.iterusd:0:0 /;").unwrap();
    writeln!(gms, "Put 'OBJVAL=' v_obj.l:0:15 /;").unwrap();
    writeln!(gms, "Put 'OBJEST=' oximo_m.objest:0:15 /;").unwrap();
    writeln!(gms, "Put 'NODUSD=' oximo_m.nodusd:0:0 /;").unwrap();
    writeln!(gms, "Put 'MARGINALS=' oximo_m.marginals:0:0 /;").unwrap();
    writeln!(gms, "Put 'SOLVER_VERSION=' oximo_m.sysVer:0:15 /;").unwrap();

    for i in 0..n_variables {
        writeln!(gms, "Put '{i}=' v{i}.l:0:15 /;").unwrap();
    }

    // Marginals are emitted for every model kind and GAMS decides
    // which ones to populate based on the solve type and solver capabilities.
    for i in 0..n_variables {
        writeln!(gms, "Put 'R{i}=' v{i}.m:0:15 /;").unwrap();
    }
    // A two-sided range is emitted as two equations (`_lo`/`_hi`), summing their
    // marginals into one `D{i}` keeps the dual keyed by the single `ConstraintId`.
    for (i, c) in constraints.iter().enumerate() {
        if c.is_range() {
            writeln!(gms, "Put 'D{i}=' (eq_c{i}_lo.m + eq_c{i}_hi.m):0:15 /;").unwrap();
        } else {
            writeln!(gms, "Put 'D{i}=' eq_c{i}.m:0:15 /;").unwrap();
        }
    }
    write_soc_marginal_puts(gms, soc_forms);
    writeln!(gms, "Putclose oximo_sol;").unwrap();
}

/// Emit `Z{i}=` PUT lines reading each lowered SOC row's marginal, mirroring
/// the `D{i}` constraint-dual lines.
fn write_soc_marginal_puts(gms: &mut String, soc_forms: &[(SocConstraintId, oximo_core::SocForm)]) {
    for (id, form) in soc_forms {
        let i = id.index();
        writeln!(gms, "Put 'Z{i}=' eq_soc{i}.m:0:15 /;").unwrap();
        for h in form.head.iter().enumerate().filter(|(_, head)| !is_constant(head)).map(|(h, _)| h)
        {
            let suffix = SOC_SIGN_SUFFIXES[h];
            writeln!(gms, "Put 'Y{i}_{h}=' eq_soc{i}{suffix}.m:0:15 /;").unwrap();
        }
    }
}

/// Parse the PUT-generated solution file.
///
/// `soc_bounds` holds the affine bound side of each explicit SOC constraint
/// (in `SocConstraintId` order), the squared-row marginal parsed is rescaled.
#[expect(clippy::too_many_lines)]
fn parseoximo_solution(
    content: &str,
    soc_forms: &[(SocConstraintId, oximo_core::SocForm)],
    mixed_integer: bool,
    elapsed: std::time::Duration,
    mut raw_log: Option<String>,
    parameters: &oximo_solver::ParameterSnapshot,
    counts: (usize, usize),
) -> SolverResult {
    let mut modelstat: Option<i32> = None;
    let mut solvestat: Option<i32> = None;
    let mut obj_val: Option<f64> = None;
    let mut best_bound: Option<f64> = None;
    let mut node_count: Option<u64> = None;
    let mut marginals: Option<bool> = None;
    let mut solver_version: Option<Cow<'static, str>> = None;
    let mut iterations: u64 = 0;

    for line in content.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("STATUS=") {
            modelstat = parse_gams_int(rest);
        } else if let Some(rest) = line.strip_prefix("SOLVESTAT=") {
            solvestat = parse_gams_int(rest);
        } else if let Some(rest) = line.strip_prefix("OBJVAL=") {
            obj_val = parse_gams_float(rest);
        } else if let Some(rest) = line.strip_prefix("OBJEST=") {
            // GAMS defines `objEst` as a best-possible-objective estimate for
            // mixed-integer models. It is not a generic certified bound for
            // continuous LP/QP/NLP solves.
            if mixed_integer {
                best_bound = parse_gams_float(rest);
            }
        } else if let Some(rest) = line.strip_prefix("NODUSD=") {
            node_count = parse_gams_u64(rest);
        } else if let Some(rest) = line.strip_prefix("MARGINALS=") {
            marginals = parse_gams_int(rest).map(|value| value != 0);
        } else if let Some(rest) = line.strip_prefix("SOLVER_VERSION=") {
            let version = rest.trim();
            if !version.is_empty() {
                solver_version = Some(version.to_owned().into());
            }
        } else if let Some(rest) = line.strip_prefix("ITER=")
            && let Some(n) = parse_gams_u64(rest)
        {
            iterations = n;
        }
    }

    let modelstat = modelstat.unwrap_or(13);
    let solvestat = solvestat.unwrap_or(0);
    let termination = map_status(modelstat, solvestat);
    let has_sol = modelstat_has_solution(modelstat);

    let has_duals = has_sol && marginals == Some(true);
    let mut primal = SolutionValues::default();
    let mut dual = SolutionValues::default();
    let mut reduced_costs = SolutionValues::default();
    let mut soc_marginals = SolutionValues::default();
    let mut soc_sign_marginals: std::collections::HashMap<(u32, usize), f64> =
        std::collections::HashMap::new();
    let mut ignored = [0; 4];
    if has_sol {
        for line in content.lines().map(str::trim) {
            let (kind, record) = if let Some(rest) = line.strip_prefix('R') {
                (1, rest)
            } else if let Some(rest) = line.strip_prefix('D') {
                (2, rest)
            } else if let Some(rest) = line.strip_prefix('Z') {
                (3, rest)
            } else if let Some(rest) = line.strip_prefix('Y') {
                if has_duals
                    && let Some((name, text)) = rest.split_once('=')
                    && let Some((cone, head)) = name.split_once('_')
                    && let (Ok(cone), Ok(head), Some(value)) = (
                        cone.trim().parse::<u32>(),
                        head.trim().parse::<usize>(),
                        parse_gams_float(text.trim()),
                    )
                {
                    soc_sign_marginals.insert((cone, head), value);
                }
                continue;
            } else {
                (0, line)
            };
            let Some((name, text)) = record.split_once('=') else {
                continue;
            };
            let (Ok(index), Some(value)) =
                (name.trim().parse::<u32>(), parse_gams_float(text.trim()))
            else {
                continue;
            };
            match kind {
                0 => set_put_value(&mut primal, counts.0, VarId(index), value, &mut ignored[0]),
                1 if has_duals => {
                    set_put_value(
                        &mut reduced_costs,
                        counts.0,
                        VarId(index),
                        value,
                        &mut ignored[1],
                    );
                }
                2 if has_duals => {
                    set_put_value(&mut dual, counts.1, ConstraintId(index), value, &mut ignored[2]);
                }
                3 if has_duals => set_put_value(
                    &mut soc_marginals,
                    soc_forms.last().map_or(0, |(id, _)| id.index() + 1),
                    SocConstraintId(index),
                    value,
                    &mut ignored[3],
                ),
                _ => {}
            }
        }
    }
    let ignored_total: usize = ignored.iter().sum();
    if ignored_total != 0 {
        let log = raw_log.get_or_insert_with(String::new);
        if !log.is_empty() {
            log.push('\n');
        }
        let _ = write!(
            log,
            "Ignored {ignored_total} solution coordinates outside captured slot counts (primal: {}, reduced costs: {}, algebraic duals: {}, SOC duals: {}).",
            ignored[0], ignored[1], ignored[2], ignored[3],
        );
        if ignored[0] != 0 {
            log.push_str(" Primal points may be incomplete.");
        }
    }

    // Rescale each lowered SOC row's marginal to the cone's dual vector using
    // the members' values at the primal point.
    let mut soc_dual = oximo_solver::SocDuals::new();
    if has_duals && !soc_marginals.is_empty() {
        soc_dual = oximo_solver::SocDuals::from_squared_rows_with_signs(
            soc_forms.iter().map(|(id, form)| (*id, form)),
            |id| soc_marginals.get(id),
            |id, head| soc_sign_marginals.get(&(id.0, head)).copied().filter(|m| m.is_finite()),
            |v| primal.get(v),
        );
    }

    let has_captured_multipliers = dual.values().chain(reduced_costs.values()).any(f64::is_finite)
        || soc_dual.iter().any(|(_, z)| z.iter().all(|value| value.is_finite()));
    let empty_dual_section =
        has_duals && !has_captured_multipliers && (counts != (0, 0) || !soc_forms.is_empty());
    if empty_dual_section {
        let log = raw_log.get_or_insert_with(String::new);
        if !log.is_empty() {
            log.push('\n');
        }
        log.push_str(
            "Reported dual section captured no usable multipliers; dual status is Unknown.",
        );
    }

    // The PUT solution file holds only the incumbent. `solve` augments this with
    // a sub-solver solution pool (if one was written) read from the run dir's GDX.
    let solutions = if has_sol {
        vec![SolutionPoint {
            model_id: ModelId::UNASSIGNED,
            primal,
            objective: obj_val,
            parameters: parameters.clone(),
        }]
    } else {
        Vec::new()
    };
    SolverResult {
        model_id: ModelId::UNASSIGNED,
        solutions,
        semantic_dual: FxHashMap::default(),
        dual: if has_sol { dual } else { SolutionValues::default() },
        soc_dual,
        psd_dual: FxHashMap::default(),
        reduced_costs: if has_sol { reduced_costs } else { SolutionValues::default() },
        termination,
        primal_status: PrimalStatus::NoSolution,
        dual_status: match marginals {
            Some(true) if empty_dual_section => DualStatus::Unknown,
            Some(true) if has_sol => DualStatus::FeasiblePoint,
            Some(_) => DualStatus::NoSolution,
            None => DualStatus::Unknown,
        },
        best_bound,
        gap: None,
        solve_time: elapsed,
        iterations,
        node_count: mixed_integer.then_some(node_count).flatten(),
        raw_status: Some(
            format!(
                "modelstat={modelstat} ({}), solvestat={solvestat} ({})",
                model_status_label(modelstat),
                solve_status_label(solvestat)
            )
            .into(),
        ),
        raw_log,
        solver_name: Some(crate::Gams::NAME.into()),
        solver_version,
        parameters: parameters.clone(),
    }
}

fn set_put_value<I: SolutionValueId>(
    values: &mut SolutionValues<I>,
    slot_count: usize,
    id: I,
    value: f64,
    ignored: &mut usize,
) {
    if id.index() >= slot_count {
        *ignored += 1;
        return;
    }
    if values.slot_count() == 0 {
        *values = SolutionValues::missing(slot_count);
    }
    let _ = values.try_set(id, Some(value));
}

/// Read a sub-solver solution pool from the GAMS run directory.
///
/// A sub-solver `solnpool` option (CPLEX/Gurobi/Xpress) writes each alternative
/// solution to its own GDX file plus an index GDX. oximo's generated model emits
/// no GDX of its own, so every `*.gdx` in `tmp_dir` belongs to the pool. Each is
/// dumped with `gdxdump` and parsed for the model's `v{i}` variable levels.
///
/// Returns the points best-first by `sense` and the number of out-of-range
/// numeric variable symbols, including symbols from discarded members.
fn read_solution_pool(
    tmp_dir: &Path,
    gams_exec: &str,
    sense: ObjectiveSense,
    parameters: &oximo_solver::ParameterSnapshot,
    num_variables: usize,
) -> (Vec<SolutionPoint>, usize) {
    let gdxdump = gdxdump_path(gams_exec);
    let Ok(entries) = fs::read_dir(tmp_dir) else {
        return (Vec::new(), 0);
    };
    let mut members: Vec<SolutionPoint> = Vec::new();
    let mut ignored = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("gdx") {
            continue;
        }
        let Ok(out) = std::process::Command::new(&gdxdump).arg(&path).output() else {
            continue;
        };
        if !out.status.success() {
            continue;
        }
        let dump = String::from_utf8_lossy(&out.stdout);
        if let Some(pt) = parse_pool_member(&dump, parameters, num_variables, &mut ignored) {
            members.push(pt);
        }
    }
    members.sort_by(|a, b| {
        let ord = match sense {
            ObjectiveSense::Maximize => b.objective.partial_cmp(&a.objective),
            ObjectiveSense::Minimize => a.objective.partial_cmp(&b.objective),
        };
        ord.unwrap_or(std::cmp::Ordering::Equal)
    });
    (members, ignored)
}

/// The incumbent followed by every pool member that is a different point.
fn merge_pool(incumbent: SolutionPoint, pool: Vec<SolutionPoint>) -> Vec<SolutionPoint> {
    let mut merged = Vec::with_capacity(pool.len() + 1);
    let others: Vec<_> = pool.into_iter().filter(|m| !same_point(&incumbent, m)).collect();
    merged.push(incumbent);
    merged.extend(others);
    merged
}

/// Whether two points have the same primal values, up to printing precision.
fn same_point(a: &SolutionPoint, b: &SolutionPoint) -> bool {
    a.primal.len() == b.primal.len()
        && (0..a.primal.slot_count().max(b.primal.slot_count())).all(|i| {
            let id = VarId(u32::try_from(i).unwrap_or(u32::MAX));
            match (a.value(id), b.value(id)) {
                (None, None) => true,
                (Some(x), Some(y)) => (x - y).abs() <= 1e-7 * (1.0 + x.abs().max(y.abs())),
                _ => false,
            }
        })
}

/// `gdxdump` lives beside the `gams` executable.
/// Fall back to `PATH` when only a bare command name is known.
fn gdxdump_path(gams_exec: &str) -> PathBuf {
    let exe = if cfg!(windows) { "gdxdump.exe" } else { "gdxdump" };
    match Path::new(gams_exec).parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join(exe),
        _ => PathBuf::from("gdxdump"),
    }
}

/// Parse one pool member's `gdxdump` text into a [`SolutionPoint`].
///
/// Each model variable is dumped as `<type> Variable v{i} /L <level> /;` (or an
/// empty record `/ /` for a default-zero level). The objective variable `v_obj`
/// carries the point's objective. Returns `None` for a GDX with no `v{i}`
/// symbols in range (e.g. the pool index file). Out-of-range numeric `v{i}`
/// symbols increment `ignored` even if the member is discarded. Other foreign
/// symbols are unrelated to the model's variable coordinates and are ignored.
fn parse_pool_member(
    dump: &str,
    parameters: &oximo_solver::ParameterSnapshot,
    num_variables: usize,
    ignored: &mut usize,
) -> Option<SolutionPoint> {
    let mut primal = SolutionValues::missing(num_variables);
    let mut objective: Option<f64> = None;
    for line in dump.lines() {
        let Some(pos) = line.find("Variable ") else {
            continue;
        };
        let rest = &line[pos + "Variable ".len()..];
        let name_end = rest.find(|c: char| c.is_whitespace() || c == '/').unwrap_or(rest.len());
        let name = &rest[..name_end];
        if name == "v_obj" {
            objective = Some(parse_gdx_level(line));
        } else if let Some(idx) = name.strip_prefix('v').and_then(|d| d.parse::<u32>().ok()) {
            if (idx as usize) < primal.slot_count() {
                primal.set(VarId(idx), Some(parse_gdx_level(line)));
            } else {
                *ignored += 1;
            }
        }
    }
    if primal.is_empty() {
        None
    } else {
        Some(SolutionPoint {
            model_id: ModelId::UNASSIGNED,
            primal,
            objective,
            parameters: parameters.clone(),
        })
    }
}

/// Extract the `L` (level) field from a `gdxdump` variable record line, e.g.
/// `binary Variable v0 /L 1 /;` -> `1.0`. An empty record (`/ /`) or a missing
/// `L` field means the default level of `0.0`.
fn parse_gdx_level(line: &str) -> f64 {
    let (Some(start), Some(end)) = (line.find('/'), line.rfind('/')) else {
        return 0.0;
    };
    if end <= start {
        return 0.0;
    }
    let mut tokens = line[start + 1..end].split_whitespace();
    while let Some(tok) = tokens.next() {
        if tok == "L" {
            return tokens.next().map_or(0.0, |v| v.trim_end_matches(',').parse().unwrap_or(0.0));
        }
    }
    0.0
}

/// Map a GAMS solve to a [`TerminationStatus`].
///
/// GAMS reports two orthogonal codes, which line up with our two-axis result:
/// `solvestat` (the *solver termination condition* — why the run stopped) drives
/// the [`TerminationStatus`], while `modelstat` (the *model status* — what kind
/// of solution exists) drives feasibility/primal status (see
/// [`modelstat_has_solution`]) and disambiguates the outcome on normal
/// completion.
///
/// `solvestat` table:
///  1 = Normal, 2 = Iteration, 3 = Resource (time), 4 = Terminated by solver,
///  5 = Evaluation error, 6 = Capability (model beyond solver), 7 = License,
///  8 = User (interrupt), 9 = Setup error, 10 = Solver error,
///  11 = Internal error, 12 = Skipped, 13 = System error.
///
/// On a normal completion the `solvestat` carries no outcome, so we defer to
/// [`modelstat_termination`].
///
/// Reference: GAMS `SolveStat` codes,
/// <https://www.gams.com/latest/docs/apis/python/classgams_1_1control_1_1workspace_1_1SolveStat.html>
fn map_status(modelstat: i32, solvestat: i32) -> TerminationStatus {
    match solvestat {
        1 => modelstat_termination(modelstat),
        2 => TerminationStatus::IterationLimit,
        3 => TerminationStatus::TimeLimit,
        // "Terminated by solver" / "User request": abnormal early stops that may
        // still carry an incumbent.
        4 | 8 => TerminationStatus::Interrupted,
        // Evaluation / solver / internal / system errors.
        5 | 10 | 11 | 13 => TerminationStatus::NumericError,
        6 => TerminationStatus::Other("gams_solver_capability".into()),
        7 => TerminationStatus::LicenseError,
        9 => TerminationStatus::Other("gams_setup_error".into()),
        12 => TerminationStatus::NotSolved,
        n => TerminationStatus::Other(format!("gams_solvestat_{n}")),
    }
}

/// Termination from the GAMS `modelstat` when the solver completed normally
/// (`solvestat == 1`), so the model status is the authoritative outcome.
///
/// Full modelstat table (codes 1-19):
///  1 = Optimal, 2 = Locally Optimal, 3 = Unbounded, 4 = Infeasible,
///  5 = Locally Infeasible, 6 = Intermediate Infeasible, 7 = Feasible Solution,
///  8 = Integer Solution, 9 = Intermediate Non-integer, 10 = Integer Infeasible,
///  11 = Lic Problem No Solution, 12 = Error Unknown, 13 = Error No Solution,
///  14 = No Solution Returned, 15 = Solved Unique, 16 = Solved,
///  17 = Solved Singular, 18 = Unbounded-No Solution, 19 = Infeasible-No Solution.
///
/// Reference: GAMS `ModelStat` codes,
/// <https://www.gams.com/latest/docs/apis/python/classgams_1_1control_1_1workspace_1_1ModelStat.html>
fn modelstat_termination(modelstat: i32) -> TerminationStatus {
    match modelstat {
        1 => TerminationStatus::Optimal,
        2 => TerminationStatus::LocallyOptimal,
        7 | 8 | 15 | 16 | 17 => TerminationStatus::Feasible,
        3 | 18 => TerminationStatus::Unbounded,
        4 | 10 | 19 => TerminationStatus::Infeasible,
        5 => TerminationStatus::LocallyInfeasible,
        11 => TerminationStatus::LicenseError,
        n => TerminationStatus::Other(format!("gams_modelstat_{n}")),
    }
}

/// GAMS model-status codes that carry a usable primal point.
fn modelstat_has_solution(modelstat: i32) -> bool {
    matches!(modelstat, 1 | 2 | 7 | 8 | 15 | 16 | 17)
}

fn model_status_label(status: i32) -> &'static str {
    match status {
        1 => "optimal",
        2 => "locally optimal",
        3 => "unbounded",
        4 => "infeasible",
        5 => "locally infeasible",
        6 => "intermediate infeasible",
        7 => "feasible",
        8 => "integer solution",
        9 => "intermediate non-integer",
        10 => "integer infeasible",
        11 => "license problem",
        12 => "error unknown",
        13 => "error no solution",
        14 => "no solution returned",
        15 => "solved unique",
        16 => "solved",
        17 => "solved singular",
        18 => "unbounded no solution",
        19 => "infeasible no solution",
        _ => "unknown",
    }
}

fn solve_status_label(status: i32) -> &'static str {
    match status {
        1 => "normal",
        2 => "iteration limit",
        3 => "resource limit",
        4 => "terminated by solver",
        5 => "evaluation error",
        6 => "capability error",
        7 => "license error",
        8 => "user interrupt",
        9 => "setup error",
        10 => "solver error",
        11 => "internal error",
        12 => "skipped",
        13 => "system error",
        _ => "unknown",
    }
}

// - Helpers

/// Write the formulation portion of the `.gms` file: title, variables, bounds,
/// equations, options, model, and solve statement. Returns the solve type
/// (`"LP"` / `"MIP"` / `"NLP"` / `"MINLP"` / `"QCP"` / `"MIQCP"`) and any
/// solver-options file pair `(filename, content)` the caller should also
/// persist alongside the `.gms`.
#[expect(clippy::too_many_arguments)]
fn build_model_section(
    gms: &mut String,
    solve_type: &str,
    prepared: &PreparedExpressions,
    vars: &[ResolvedVariable],
    constraints: &[AlgebraicConstraint],
    socs: &[SocConstraint],
    sos_constraints: &[SosConstraint],
    indicators: &[IndicatorConstraint],
    objective: Option<&Objective>,
    sense_kw: &str,
    opts: &GamsOptions,
) -> Result<Option<(String, String)>, SolverError> {
    let solver_opt = build_solver_opt(opts, indicators);

    write_preamble(gms);
    write_var_declarations(gms, vars);
    write_sos_declarations(gms, sos_constraints);
    write_bounds_and_initials(gms, vars, sos_constraints);
    write_equations(gms, prepared, constraints, socs, sos_constraints, indicators, objective)?;
    write_scip_indicator_file(gms, opts, indicators);
    write_options(gms, opts, solve_type);
    write_model_and_solve(gms, solve_type, sense_kw, solver_opt.is_some());

    Ok(solver_opt)
}

/// The GAMS model type oximo emits for a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GamsModelType {
    Lp,
    Mip,
    Qcp,
    Miqcp,
    Nlp,
    Dnlp,
    Minlp,
}

impl GamsModelType {
    pub(crate) const ALL: [Self; 7] =
        [Self::Lp, Self::Mip, Self::Qcp, Self::Miqcp, Self::Nlp, Self::Dnlp, Self::Minlp];

    /// Derive the model type from the model's function-in-set signature.
    pub(crate) fn of(signature: ModelSignature, nonsmooth: bool) -> Self {
        let discrete = signature.has_discrete_variables();
        if signature.has_nonlinear() {
            match (discrete, nonsmooth) {
                (true, _) => Self::Minlp,
                (false, true) => Self::Dnlp,
                (false, false) => Self::Nlp,
            }
        } else if signature.objective_class() == oximo_expr::ExprClass::Quadratic
            || signature.has_quadratic_rows()
            || signature.has_second_order_cones()
        {
            if discrete { Self::Miqcp } else { Self::Qcp }
        } else if discrete {
            Self::Mip
        } else {
            Self::Lp
        }
    }

    /// The GAMS solve-statement keyword.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Lp => "LP",
            Self::Mip => "MIP",
            Self::Qcp => "QCP",
            Self::Miqcp => "MIQCP",
            Self::Nlp => "NLP",
            Self::Dnlp => "DNLP",
            Self::Minlp => "MINLP",
        }
    }

    /// A combination rule rejecting models of this type, for sub-solvers
    /// that do not accept it.
    pub(crate) fn rule(self) -> oximo_solver::CombinationRule {
        use oximo_solver::ModelFeatures;
        fn rejects<const TYPE: u8>(f: &ModelFeatures) -> bool {
            GamsModelType::of(f.signature, f.has_variable_nonsmooth) as u8 == TYPE
        }
        oximo_solver::CombinationRule {
            rejects: match self {
                Self::Lp => rejects::<{ GamsModelType::Lp as u8 }>,
                Self::Mip => rejects::<{ GamsModelType::Mip as u8 }>,
                Self::Qcp => rejects::<{ GamsModelType::Qcp as u8 }>,
                Self::Miqcp => rejects::<{ GamsModelType::Miqcp as u8 }>,
                Self::Nlp => rejects::<{ GamsModelType::Nlp as u8 }>,
                Self::Dnlp => rejects::<{ GamsModelType::Dnlp as u8 }>,
                Self::Minlp => rejects::<{ GamsModelType::Minlp as u8 }>,
            },
            reason: format!("the selected GAMS solver does not support {} models", self.as_str())
                .into(),
        }
    }
}

/// The GAMS solve type of a checked model, also rejecting operators GAMS
/// cannot write.
///
/// The profile's combination rules admit the sub-solver from the model's
/// features before preparation, while the solve type comes from the prepared
/// model.
fn validated_solve_type(
    prepared: &LoweringContext<'_>,
    opts: &GamsOptions,
) -> Result<&'static str, SolverError> {
    let nonsmooth = analyze_gams_expressions(prepared)?;
    let model_type = GamsModelType::of(prepared.signature(), nonsmooth);
    if let Some(solver) = &opts.solver
        && !solver.supports_model_type(model_type)
    {
        return Err(SolverError::Backend(format!(
            "GAMS solver {} does not support {} models; select a solver that supports {}",
            solver.gams_name(),
            model_type.as_str(),
            model_type.as_str()
        )));
    }
    Ok(model_type.as_str())
}

/// Native indicator mappings require a recognized, explicitly selected interface.
pub(crate) fn indicator_supported(opts: &GamsOptions) -> bool {
    let Some(config) = opts.solver.as_ref() else {
        return false;
    };
    if matches!(
        config,
        crate::GamsSolverConfig::Named(crate::GamsSolver::Custom(_))
            | crate::GamsSolverConfig::Raw(crate::GamsSolver::Custom(_), _)
    ) {
        return false;
    }
    matches!(config.gams_name(), "COPT" | "CPLEX" | "GUROBI" | "SCIP" | "XPRESS")
}

/// Validate GAMS's expression-local vocabulary and detect active,
/// variable-dependent nonsmooth primitives that require DNLP routing.
fn analyze_gams_expressions(prepared: &LoweringContext<'_>) -> Result<bool, SolverError> {
    let arena = prepared.arena();
    let mut depends_on_var = vec![false; arena.len()];
    for (index, node) in arena.nodes().iter().enumerate() {
        let dep = |id: ExprId| depends_on_var[id.index()];
        depends_on_var[index] = match node {
            ExprNode::Const(_) | ExprNode::Param(_) => false,
            ExprNode::Var(_) => true,
            ExprNode::Linear { coeffs, .. } => !coeffs.is_empty(),
            ExprNode::Quadratic(q) => q.variables().next().is_some(),
            ExprNode::Unary(_, child) => dep(*child),
            ExprNode::Pow(a, b)
            | ExprNode::Div(a, b)
            | ExprNode::Atan2(a, b)
            | ExprNode::Binary(_, a, b) => dep(*a) || dep(*b),
            ExprNode::Add(children)
            | ExprNode::Mul(children)
            | ExprNode::Min(children)
            | ExprNode::Max(children) => children.iter().any(|child| dep(*child)),
        };
    }

    let mut roots = Vec::new();
    if let Some(objective) = prepared.objective() {
        roots.push(objective.expr);
    }
    roots.extend(
        prepared
            .constraints()
            .algebraic()
            .iter()
            .filter(|constraint| constraint.active)
            .map(|constraint| constraint.lhs),
    );
    let mut seen = vec![false; arena.len()];
    let mut nonsmooth = false;
    while let Some(id) = roots.pop() {
        if std::mem::replace(&mut seen[id.index()], true) {
            continue;
        }
        match arena.get(id) {
            ExprNode::Unary(op, child) => {
                if !crate::Gams::static_profile()
                    .supports_operator(oximo_solver::ExpressionOperator::Unary(*op))
                {
                    return Err(SolverError::UnsupportedNonlinearOperator {
                        backend: "GAMS",
                        operator: op.name(),
                    });
                }
                nonsmooth |=
                    (op.is_nonsmooth() || op.is_discontinuous()) && depends_on_var[id.index()];
                roots.push(*child);
            }
            ExprNode::Binary(op, a, b) => {
                if !crate::Gams::static_profile()
                    .supports_operator(oximo_solver::ExpressionOperator::Binary(*op))
                {
                    return Err(SolverError::UnsupportedNonlinearOperator {
                        backend: "GAMS",
                        operator: op.name(),
                    });
                }
                nonsmooth |= op.is_discontinuous() && depends_on_var[id.index()];
                roots.push(*a);
                roots.push(*b);
            }
            ExprNode::Min(children) | ExprNode::Max(children) => {
                nonsmooth |= depends_on_var[id.index()];
                roots.extend(children.iter().copied());
            }
            ExprNode::Add(children) | ExprNode::Mul(children) => {
                roots.extend(children.iter().copied());
            }
            ExprNode::Pow(a, b) | ExprNode::Div(a, b) | ExprNode::Atan2(a, b) => {
                roots.push(*a);
                roots.push(*b);
            }
            ExprNode::Const(_)
            | ExprNode::Var(_)
            | ExprNode::Param(_)
            | ExprNode::Linear { .. }
            | ExprNode::Quadratic(_) => {}
        }
    }
    Ok(nonsmooth)
}

fn build_solver_opt(
    opts: &GamsOptions,
    indicators: &[IndicatorConstraint],
) -> Option<(String, String)> {
    opts.solver.as_ref().and_then(|cfg| {
        let mut buf = String::new();
        let mut wrote = cfg.write_opt_file(&mut buf);
        if indicators.iter().any(|c| c.active) {
            if cfg.gams_name() == "SCIP" {
                writeln!(buf, "gams/indicatorfile=\"indicators.txt\"").unwrap();
            } else if matches!(cfg.gams_name(), "COPT" | "CPLEX" | "GUROBI" | "XPRESS") {
                write_indicator_mappings(&mut buf, indicators);
            }
            wrote = true;
        }
        wrote.then(|| (format!("{}.opt", cfg.gams_name().to_ascii_lowercase()), buf))
    })
}

fn write_indicator_mappings(out: &mut String, indicators: &[IndicatorConstraint]) {
    for (index, constraint) in indicators.iter().enumerate().filter(|(_, c)| c.active) {
        let trigger = constraint.trigger.index();
        let value = u8::from(constraint.active_value);
        if constraint.as_single().is_some() {
            writeln!(out, "indic eq_ind{index}$v{trigger} {value}").unwrap();
        } else if constraint.is_range() {
            writeln!(out, "indic eq_ind{index}_lo$v{trigger} {value}").unwrap();
            writeln!(out, "indic eq_ind{index}_hi$v{trigger} {value}").unwrap();
        }
    }
}

fn write_scip_indicator_file(
    gms: &mut String,
    opts: &GamsOptions,
    indicators: &[IndicatorConstraint],
) {
    if opts.solver.as_ref().is_some_and(|cfg| cfg.gams_name() == "SCIP")
        && indicators.iter().any(|c| c.active)
    {
        writeln!(gms, "$onecho > indicators.txt").unwrap();
        write_indicator_mappings(gms, indicators);
        writeln!(gms, "$offecho").unwrap();
    }
}

fn write_preamble(gms: &mut String) {
    writeln!(gms, "$title oximo_model").unwrap();
    writeln!(gms, "$offSymList").unwrap();
    writeln!(gms, "$offSymXRef").unwrap();
    writeln!(gms, "option solprint = off;").unwrap();
    writeln!(gms, "option limrow = 0;").unwrap();
    writeln!(gms, "option limcol = 0;").unwrap();
    writeln!(gms).unwrap();
}

/// Emit `Variables`, `Binary Variables`, `Integer Variables`,
/// `Semicont Variables`, `Semiint Variables` sections.
fn write_var_declarations(gms: &mut String, vars: &[ResolvedVariable]) {
    let (mut cont, mut bin, mut int, mut semicont, mut semiint) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for v in vars {
        match v.domain {
            Domain::Binary => bin.push(v),
            Domain::Integer => int.push(v),
            Domain::SemiContinuous { .. } => semicont.push(v),
            Domain::SemiInteger { .. } => semiint.push(v),
            Domain::Real => cont.push(v),
        }
    }

    write!(gms, "Variables\n    v_obj").unwrap();
    for v in &cont {
        write!(gms, ", v{}", v.id.index()).unwrap();
    }
    writeln!(gms, ";").unwrap();

    write_typed_var_section(gms, "Binary Variables", &bin);
    write_typed_var_section(gms, "Integer Variables", &int);
    write_typed_var_section(gms, "Semicont Variables", &semicont);
    write_typed_var_section(gms, "Semiint Variables", &semiint);
    writeln!(gms).unwrap();
}

fn write_typed_var_section(gms: &mut String, header: &str, vars: &[&ResolvedVariable]) {
    if vars.is_empty() {
        return;
    }
    write!(gms, "{header}\n    ").unwrap();
    for (k, v) in vars.iter().enumerate() {
        if k > 0 {
            write!(gms, ", ").unwrap();
        }
        write!(gms, "v{}", v.id.index()).unwrap();
    }
    writeln!(gms, ";").unwrap();
}

/// Emit one indexed GAMS SOS variable for each active oximo SOS constraint.
///
/// GAMS defines an SOS over the right-most ordered index of an `SOS1 Variable`
/// or `SOS2 Variable`. A dedicated auxiliary variable per constraint also lets
/// one original oximo variable participate in multiple SOS constraints.
fn write_sos_declarations(gms: &mut String, constraints: &[SosConstraint]) {
    for (sos_id, constraint) in active_sos_constraints(constraints) {
        write!(gms, "Set oximo_sos{sos_id}_members / ").unwrap();
        for member_index in 0..constraint.members.len() {
            if member_index > 0 {
                write!(gms, ", ").unwrap();
            }
            write!(gms, "m{member_index}").unwrap();
        }
        writeln!(gms, " /;").unwrap();
        let keyword = match constraint.sos_type {
            SosType::Sos1 => "SOS1",
            SosType::Sos2 => "SOS2",
        };
        writeln!(gms, "{keyword} Variable oximo_sos{sos_id}(oximo_sos{sos_id}_members);").unwrap();
    }
    if constraints.iter().any(|constraint| constraint.active) {
        writeln!(gms).unwrap();
    }
}

fn write_bounds_and_initials(
    gms: &mut String,
    vars: &[ResolvedVariable],
    sos_constraints: &[SosConstraint],
) {
    for v in vars {
        write_var_bounds(gms, v);
    }
    for v in vars {
        if let Some(val) = v.initial {
            writeln!(gms, "v{}.l = {};", v.id.index(), fmt(val)).unwrap();
        }
    }
    write_sos_bounds_and_initials(gms, vars, sos_constraints);
    writeln!(gms).unwrap();
}

/// GAMS SOS variables default to a zero lower bound.
/// oximo SOS members may be signed, so we make the linked auxiliaries free
/// below and let the equality link plus the original variable's
/// bounds/domain determine their feasible values.
fn write_sos_bounds_and_initials(
    gms: &mut String,
    vars: &[ResolvedVariable],
    constraints: &[SosConstraint],
) {
    for (sos_id, constraint) in active_sos_constraints(constraints) {
        for (member_index, member) in ordered_sos_members(constraint).into_iter().enumerate() {
            writeln!(gms, "oximo_sos{sos_id}.lo('m{member_index}') = -Inf;").unwrap();
            if let Some(initial) = vars[member.variable.index()].initial {
                writeln!(gms, "oximo_sos{sos_id}.l('m{member_index}') = {};", fmt(initial))
                    .unwrap();
            }
        }
    }
}

fn write_var_bounds(gms: &mut String, v: &ResolvedVariable) {
    let i = v.id.index();
    if matches!(v.domain, Domain::Binary) {
        // Default binary bounds are [0, 1], only emit when overridden or fixed.
        if (v.lb - v.ub).abs() < f64::EPSILON {
            writeln!(gms, "v{i}.fx = {};", fmt(v.lb)).unwrap();
            return;
        }
        if v.lb.abs() > f64::EPSILON {
            writeln!(gms, "v{i}.lo = {};", fmt(v.lb)).unwrap();
        }
        if (v.ub - 1.0).abs() > f64::EPSILON {
            writeln!(gms, "v{i}.up = {};", fmt(v.ub)).unwrap();
        }
        return;
    }
    // Semicont/semiint variables: GAMS reads `.lo` as the gap floor (the value
    // is 0 or in `[.lo, .up]`), so emit the threshold there rather than `lb`.
    if let Some(thr) = v.domain.semi_threshold() {
        writeln!(gms, "v{i}.lo = {};", fmt(thr)).unwrap();
        if v.ub.is_finite() {
            writeln!(gms, "v{i}.up = {};", fmt(v.ub)).unwrap();
        }
        return;
    }
    if v.lb == f64::NEG_INFINITY {
        writeln!(gms, "v{i}.lo = -Inf;").unwrap();
    } else if v.lb.is_finite() {
        writeln!(gms, "v{i}.lo = {};", fmt(v.lb)).unwrap();
    }
    if v.ub.is_finite() {
        writeln!(gms, "v{i}.up = {};", fmt(v.ub)).unwrap();
    }
}

#[expect(clippy::too_many_lines)]
fn write_equations(
    gms: &mut String,
    prepared: &PreparedExpressions,
    constraints: &[AlgebraicConstraint],
    socs: &[SocConstraint],
    sos_constraints: &[SosConstraint],
    indicators: &[IndicatorConstraint],
    objective: Option<&Objective>,
) -> Result<(), SolverError> {
    let arena = prepared.arena();
    write!(gms, "Equations\n    eq_obj").unwrap();
    for (i, c) in constraints.iter().enumerate() {
        if c.as_single().is_some() {
            write!(gms, ", eq_c{i}").unwrap();
        } else {
            write!(gms, ", eq_c{i}_lo, eq_c{i}_hi").unwrap();
        }
    }

    write_soc_equation_names(gms, prepared, socs);

    for (sos_id, constraint) in active_sos_constraints(sos_constraints) {
        for member_index in 0..constraint.members.len() {
            write!(gms, ", eq_sos{sos_id}_m{member_index}").unwrap();
        }
    }
    for (index, constraint) in indicators.iter().enumerate().filter(|(_, c)| c.active) {
        if constraint.as_single().is_some() {
            write!(gms, ", eq_ind{index}").unwrap();
        } else if constraint.is_range() {
            write!(gms, ", eq_ind{index}_lo, eq_ind{index}_hi").unwrap();
        }
    }
    let mut triggers = std::collections::BTreeSet::new();
    for constraint in indicators.iter().filter(|c| c.active) {
        triggers.insert(constraint.trigger.index());
    }
    for trigger in &triggers {
        write!(gms, ", eq_ind_use{trigger}").unwrap();
    }
    writeln!(gms, ";").unwrap();
    writeln!(gms).unwrap();

    match objective {
        None => writeln!(gms, "eq_obj..  v_obj =e= 0;").unwrap(),
        Some(obj) => {
            let obj_form = ExprForm::prepared(prepared, obj.expr);
            write!(gms, "eq_obj..  v_obj =e=").unwrap();
            write_form(gms, arena, &obj_form, true);
            writeln!(gms, ";").unwrap();
        }
    }

    for (ci, c) in constraints.iter().enumerate() {
        if let Some((sense, rhs)) = c.as_single() {
            let sense_str = match sense {
                Sense::Le => "=l=",
                Sense::Ge => "=g=",
                Sense::Eq => "=e=",
            };
            write!(gms, "eq_c{ci}..").unwrap();
            match ExprForm::prepared(prepared, c.lhs) {
                ExprForm::Linear(t) => {
                    let adjusted_rhs = rhs - t.constant;
                    write_linear(gms, &t, false);
                    writeln!(gms, " {sense_str} {};", fmt(adjusted_rhs)).unwrap();
                }
                ExprForm::Nonlinear(id) => {
                    write_gams_expr(gms, arena, id, true);
                    writeln!(gms, " {sense_str} {};", fmt(rhs)).unwrap();
                }
            }
        } else {
            match ExprForm::prepared(prepared, c.lhs) {
                ExprForm::Linear(t) => {
                    let lo = c.lower - t.constant;
                    let hi = c.upper - t.constant;
                    write!(gms, "eq_c{ci}_lo..").unwrap();
                    write_linear(gms, &t, false);
                    writeln!(gms, " =g= {};", fmt(lo)).unwrap();
                    write!(gms, "eq_c{ci}_hi..").unwrap();
                    write_linear(gms, &t, false);
                    writeln!(gms, " =l= {};", fmt(hi)).unwrap();
                }
                ExprForm::Nonlinear(id) => {
                    write!(gms, "eq_c{ci}_lo..").unwrap();
                    write_gams_expr(gms, arena, id, true);
                    writeln!(gms, " =g= {};", fmt(c.lower)).unwrap();
                    write!(gms, "eq_c{ci}_hi..").unwrap();
                    write_gams_expr(gms, arena, id, true);
                    writeln!(gms, " =l= {};", fmt(c.upper)).unwrap();
                }
            }
        }
    }
    write_soc_equations(gms, prepared, socs);
    write_sos_link_equations(gms, sos_constraints);
    for (index, constraint) in indicators.iter().enumerate().filter(|(_, c)| c.active) {
        let terms = prepared.linear(constraint.lhs).ok_or_else(|| SolverError::Nonlinear {
            location: format!("the consequent of indicator constraint {:?}", constraint.name),
            term: "a non-affine term".into(),
        })?;
        if let Some((sense, rhs)) = constraint.as_single() {
            let relation = match sense {
                Sense::Le => "=l=",
                Sense::Ge => "=g=",
                Sense::Eq => "=e=",
            };
            write!(gms, "eq_ind{index}..").unwrap();
            write_linear(gms, &terms, false);
            writeln!(gms, " {relation} {};", fmt(rhs - terms.constant)).unwrap();
        } else if constraint.is_range() {
            write!(gms, "eq_ind{index}_lo..").unwrap();
            write_linear(gms, &terms, false);
            writeln!(gms, " =g= {};", fmt(constraint.lower - terms.constant)).unwrap();
            write!(gms, "eq_ind{index}_hi..").unwrap();
            write_linear(gms, &terms, false);
            writeln!(gms, " =l= {};", fmt(constraint.upper - terms.constant)).unwrap();
        }
    }
    for trigger in triggers {
        writeln!(gms, "eq_ind_use{trigger}.. v{trigger} =g= 0;").unwrap();
    }
    writeln!(gms).unwrap();
    Ok(())
}

/// Link each ordered GAMS SOS component to the corresponding original oximo
/// variable. Sorting by weight since it is what gives SOS2 its oximo adjacency order.
fn write_sos_link_equations(gms: &mut String, constraints: &[SosConstraint]) {
    for (sos_id, constraint) in active_sos_constraints(constraints) {
        for (member_index, member) in ordered_sos_members(constraint).into_iter().enumerate() {
            writeln!(
                gms,
                "eq_sos{sos_id}_m{member_index}.. oximo_sos{sos_id}('m{member_index}') =e= v{};",
                member.variable.index()
            )
            .unwrap();
        }
    }
}

fn active_sos_constraints(
    constraints: &[SosConstraint],
) -> impl Iterator<Item = (usize, &SosConstraint)> {
    constraints.iter().enumerate().filter(|(_, constraint)| constraint.active)
}

fn ordered_sos_members(constraint: &SosConstraint) -> Vec<&SosMember> {
    let mut members: Vec<_> = constraint.members.iter().collect();
    members.sort_by(|left, right| left.weight.total_cmp(&right.weight));
    members
}

/// The affine members of every active explicit cone, keyed by cone ID.
///
/// # Errors
/// Returns a backend error for a cone with a negative constant head, which is
/// empty (see [`soc_sign_rows`]).
fn explicit_soc_forms(
    prepared: &PreparedExpressions,
    socs: &[SocConstraint],
) -> Result<Vec<(SocConstraintId, oximo_core::SocForm)>, SolverError> {
    socs.iter()
        .enumerate()
        .filter(|(_, soc)| soc.active)
        .map(|(index, soc)| {
            let form = prepared.explicit_soc(soc)?;
            if let Some(head) =
                form.head.iter().find(|head| is_constant(head) && head.constant < 0.0)
            {
                return Err(SolverError::Backend(format!(
                    "second-order cone {:?} has the negative constant head {}, so it is empty",
                    soc.name, head.constant
                )));
            }
            Ok((SocConstraintId(u32::try_from(index).expect("SOC count overflow")), form))
        })
        .collect()
}

/// Whether an affine member has no variable with a nonzero coefficient.
fn is_constant(terms: &LinearTerms<'_>) -> bool {
    terms.coeffs.iter().all(|&(_, coefficient)| coefficient == 0.0)
}

/// Equation-name suffix of the sign row of head `0` and head `1`.
const SOC_SIGN_SUFFIXES: [&str; 2] = ["_sign", "_sign2"];

/// The `head >= 0` sign rows of a squared cone lowering, with their name
/// suffixes. Squaring loses the head signs, so each head with variables needs
/// one. A constant head emits no row: [`explicit_soc_forms`] already rejected a
/// negative one, and a nonnegative one holds trivially.
fn soc_sign_rows<'p>(
    prepared: &'p PreparedExpressions,
    soc: &SocConstraint,
) -> Vec<(&'static str, AffineTerms<'p>)> {
    SOC_SIGN_SUFFIXES
        .into_iter()
        .zip(soc.head().iter())
        .map(|(suffix, &root)| {
            (suffix, prepared.linear(root).expect("SOC head is validated affine"))
        })
        .filter(|(_, head)| !is_constant(head))
        .collect()
}

/// Declare every active cone's quadratic row and sign rows.
fn write_soc_equation_names(
    gms: &mut String,
    prepared: &PreparedExpressions,
    socs: &[SocConstraint],
) {
    for (i, soc) in socs.iter().enumerate().filter(|(_, c)| c.active) {
        write!(gms, ", eq_soc{i}").unwrap();
        for (suffix, _) in soc_sign_rows(prepared, soc) {
            write!(gms, ", eq_soc{i}{suffix}").unwrap();
        }
    }
}

/// Emit each explicit SOC constraint as a quadratic row plus sign rows.
///
/// Standard `||terms||_2 <= t`: `sqr(term_1) + ... =l= sqr(t)` and `t =g= 0`
/// (squaring loses the sign). Rotated `||terms||_2^2 <= 2 u v`:
/// `sqr(term_1) + ... =l= 2 * (u) * (v)` with `u =g= 0` and `v =g= 0`.
fn write_soc_equations(gms: &mut String, prepared: &PreparedExpressions, socs: &[SocConstraint]) {
    for (i, s) in socs.iter().enumerate().filter(|(_, c)| c.active) {
        write!(gms, "eq_soc{i}.. ").unwrap();

        for (k, &term) in s.terms().iter().enumerate() {
            if k > 0 {
                write!(gms, " +").unwrap();
            }
            let t = prepared.linear(term).expect("SOC members are validated affine");
            write!(gms, " sqr(").unwrap();
            write_linear(gms, &t, true);
            write!(gms, " )").unwrap();
        }
        let head = |root| prepared.linear(root).expect("SOC head is validated affine");
        match s.head() {
            oximo_core::SocHead::Standard(t) => {
                write!(gms, " =l= sqr(").unwrap();
                write_linear(gms, &head(t), true);
                writeln!(gms, " );").unwrap();
            }
            oximo_core::SocHead::Rotated(u, v) => {
                write!(gms, " =l= 2 * (").unwrap();
                write_linear(gms, &head(u), true);
                write!(gms, " ) * (").unwrap();
                write_linear(gms, &head(v), true);
                writeln!(gms, " );").unwrap();
            }
        }
        for (suffix, head) in soc_sign_rows(prepared, s) {
            write!(gms, "eq_soc{i}{suffix}..").unwrap();
            write_linear(gms, &head, true);
            writeln!(gms, " =g= 0;").unwrap();
        }
    }
}

fn write_model_and_solve(gms: &mut String, solve_type: &str, sense_kw: &str, has_opt: bool) {
    writeln!(gms, "Model oximo_m / all /;").unwrap();
    if has_opt {
        writeln!(gms, "oximo_m.optfile = 1;").unwrap();
    }
    writeln!(gms, "Solve oximo_m using {solve_type} {sense_kw} v_obj;").unwrap();
    writeln!(gms).unwrap();
}

/// Captured form of an expression for GAMS emission.
enum ExprForm<'a> {
    Linear(oximo_solver::prepare::AffineTerms<'a>),
    Nonlinear(ExprId),
}

impl<'a> ExprForm<'a> {
    fn prepared(prepared: &'a PreparedExpressions, id: ExprId) -> Self {
        prepared.linear(id).map_or(Self::Nonlinear(id), Self::Linear)
    }
}

/// Append a captured expression form to `gms`.
fn write_form(gms: &mut String, arena: &ExprArena, form: &ExprForm<'_>, include_constant: bool) {
    match form {
        ExprForm::Linear(t) => write_linear(gms, t, include_constant),
        ExprForm::Nonlinear(id) => write_gams_expr(gms, arena, *id, true),
    }
}

/// Append the linear expression `t` to `gms`.
/// When `include_constant` is true, the constant term is included; otherwise
/// only variable terms are emitted (used for constraints where the constant is
/// folded into the RHS).
fn write_linear(gms: &mut String, t: &LinearTerms<'_>, include_constant: bool) {
    let mut first = true;
    for &(v, coef) in t.coeffs.iter() {
        if coef == 0.0 {
            continue;
        }
        let idx = v.index();
        if first {
            write!(gms, " {}*v{idx}", fmt(coef)).unwrap();
            first = false;
        } else if coef < 0.0 {
            write!(gms, " - {}*v{idx}", fmt(-coef)).unwrap();
        } else {
            write!(gms, " + {}*v{idx}", fmt(coef)).unwrap();
        }
    }
    if include_constant && t.constant != 0.0 {
        if first {
            write!(gms, " {}", fmt(t.constant)).unwrap();
            first = false;
        } else if t.constant < 0.0 {
            write!(gms, " - {}", fmt(-t.constant)).unwrap();
        } else {
            write!(gms, " + {}", fmt(t.constant)).unwrap();
        }
    }
    if first {
        write!(gms, " 0").unwrap();
    }
}

/// Stack-safe infix printer for a GAMS-compatible expression.
#[expect(clippy::too_many_lines, reason = "exhaustive stack machine preserves GAMS formatting")]
fn write_gams_expr(gms: &mut String, arena: &ExprArena, id: ExprId, leading_space: bool) {
    enum Task {
        Node(ExprId, bool),
        Text(&'static str),
        IntegerPowerEnd(f64),
        BinaryRight(ExprId, bool),
    }
    let mut pending = vec![Task::Node(id, leading_space)];
    while let Some(task) = pending.pop() {
        let (mut id, mut leading_space) = match task {
            Task::Text(text) => {
                gms.push_str(text);
                continue;
            }
            Task::IntegerPowerEnd(exponent) => {
                write!(gms, ", {:.0})", exponent.round()).unwrap();
                continue;
            }
            Task::BinaryRight(right, product) => {
                gms.push_str(if product { " *" } else { " +" });
                pending.push(Task::Text(")"));
                (right, true)
            }
            Task::Node(id, leading_space) => (id, leading_space),
        };
        loop {
            if leading_space {
                gms.push(' ');
            }
            match arena.get(id) {
                ExprNode::Const(c) => write_gams_constant(gms, *c),
                ExprNode::Var(v) => write!(gms, "v{}", v.index()).unwrap(),
                ExprNode::Param(p) => write_gams_constant(gms, arena.param_value(*p)),
                ExprNode::Linear { coeffs, constant } => {
                    gms.push('(');
                    write_linear(gms, &LinearTerms::borrowed(coeffs, *constant), true);
                    gms.push_str(" )");
                }
                ExprNode::Quadratic(q) => {
                    gms.push('(');
                    write_linear(gms, &LinearTerms::borrowed(q.linear(), q.constant()), true);
                    for (a, b, c) in q.quadratic().iter().copied() {
                        write!(gms, " + ({} * v{} * v{})", fmt(c), a.index(), b.index()).unwrap();
                    }
                    gms.push_str(" )");
                }
                ExprNode::Unary(UnaryOp::Neg, inner) => {
                    gms.push_str("(-");
                    pending.extend([Task::Text(")"), Task::Node(*inner, true)]);
                }
                ExprNode::Add(children)
                | ExprNode::Mul(children)
                | ExprNode::Min(children)
                | ExprNode::Max(children) => {
                    let (prefix, separator, space) = match arena.get(id) {
                        ExprNode::Add(_) => ("(", " +", true),
                        ExprNode::Mul(_) => ("(", " *", true),
                        ExprNode::Min(_) => ("min(", ", ", false),
                        _ => ("max(", ", ", false),
                    };
                    gms.push_str(prefix);
                    // Retain one continuation per deferred binary prefix.
                    if space && children.len() == 2 {
                        pending.push(Task::BinaryRight(
                            children[1],
                            matches!(arena.get(id), ExprNode::Mul(_)),
                        ));
                        id = children[0];
                        leading_space = true;
                        continue;
                    }
                    pending.push(Task::Text(")"));
                    for (index, child) in children.iter().enumerate().rev() {
                        pending.push(Task::Node(*child, space));
                        if index > 0 {
                            pending.push(Task::Text(separator));
                        }
                    }
                }
                ExprNode::Pow(base, exponent) => {
                    // GAMS ** rejects negative bases.
                    // Integer power() accepts them so we cap the exponent
                    // to keep the existing conversion rule safe.
                    if let ExprNode::Const(c) = arena.get(*exponent)
                        && (c - c.round()).abs() < f64::EPSILON
                        && c.abs() <= 1e9
                    {
                        gms.push_str("power(");
                        pending.extend([Task::IntegerPowerEnd(*c), Task::Node(*base, false)]);
                    } else {
                        gms.push('(');
                        pending.extend([
                            Task::Text(")"),
                            Task::Node(*exponent, true),
                            Task::Text(" **"),
                            Task::Node(*base, false),
                        ]);
                    }
                }
                ExprNode::Div(num, den) => {
                    gms.push('(');
                    pending.extend([
                        Task::Text(")"),
                        Task::Node(*den, true),
                        Task::Text(" /"),
                        Task::Node(*num, false),
                    ]);
                }
                ExprNode::Unary(op, child) => {
                    if *op == UnaryOp::Exp2 {
                        gms.push_str("(2 ** ");
                    } else {
                        gms.push_str(gams_unary_name(*op));
                        gms.push('(');
                    }
                    pending.extend([Task::Text(")"), Task::Node(*child, false)]);
                }
                ExprNode::Binary(BinaryOp::CEntropy, left, right) => {
                    gms.push('(');
                    pending.extend([
                        Task::Text(" + 1e-20)))"),
                        Task::Node(*right, false),
                        Task::Text(" + 1e-20) - log("),
                        Task::Node(*left, false),
                        Task::Text(" * (log("),
                        Task::Node(*left, false),
                    ]);
                }
                ExprNode::Binary(op, left, right) => {
                    gms.push_str(match op {
                        BinaryOp::Rem => "mod(",
                        BinaryOp::SignPow => "signPower(",
                        BinaryOp::CEntropy => unreachable!(),
                    });
                    pending.extend([
                        Task::Text(")"),
                        Task::Node(*right, false),
                        Task::Text(", "),
                        Task::Node(*left, false),
                    ]);
                }
                ExprNode::Atan2(y, x) => {
                    gms.push_str("arctan2(");
                    pending.extend([
                        Task::Text(")"),
                        Task::Node(*x, false),
                        Task::Text(", "),
                        Task::Node(*y, false),
                    ]);
                }
            }
            break;
        }
    }
}

const _: () = assert!(oximo_expr::CENTROPY_Z == 1e-20);

/// GAMS reads `-2 ** x` as `-(2 ** x)`.
fn write_gams_constant(gms: &mut String, value: f64) {
    if value.is_sign_negative() {
        write!(gms, "({})", fmt(value)).unwrap();
    } else {
        write!(gms, "{}", fmt(value)).unwrap();
    }
}

fn gams_unary_name(op: UnaryOp) -> &'static str {
    match op {
        UnaryOp::Abs => "abs",
        UnaryOp::Sqrt => "sqrt",
        UnaryOp::Exp => "exp",
        UnaryOp::Log => "log",
        UnaryOp::Log2 => "log2",
        UnaryOp::Log10 => "log10",
        UnaryOp::Sin => "sin",
        UnaryOp::Cos => "cos",
        UnaryOp::Tan => "tan",
        UnaryOp::Asin => "arcsin",
        UnaryOp::Acos => "arccos",
        UnaryOp::Atan => "arctan",
        UnaryOp::Sinh => "sinh",
        UnaryOp::Cosh => "cosh",
        UnaryOp::Tanh => "tanh",
        UnaryOp::Floor => "floor",
        UnaryOp::Ceil => "ceil",
        UnaryOp::Trunc => "trunc",
        UnaryOp::Round => "round",
        UnaryOp::Fract => "frac",
        UnaryOp::Entropy => "entropy",
        // GAMS's `errorf` is the standard normal CDF.
        UnaryOp::NormCdf => "errorf",
        UnaryOp::Neg | UnaryOp::Exp2 => unreachable!(),
        UnaryOp::Cbrt
        | UnaryOp::Expm1
        | UnaryOp::Log1p
        | UnaryOp::Asinh
        | UnaryOp::Acosh
        | UnaryOp::Atanh => {
            unreachable!("GAMS expression validation rejects {op}")
        }
    }
}

/// Format an `f64` for use in a GAMS file.
fn fmt(v: f64) -> String {
    if v == f64::INFINITY {
        return "+Inf".into();
    }
    if v == f64::NEG_INFINITY {
        return "-Inf".into();
    }
    format!("{v}")
}

/// Parse a GAMS-formatted integer (may be written as `"1"` or `"1.000"`).
fn parse_gams_int(s: &str) -> Option<i32> {
    let trimmed = s.trim();
    // GAMS writes modelstat/solvestat with the `:0:0` PUT format, so we
    // normally see a bare integer.
    let head = trimmed.split_once('.').map_or(trimmed, |(int, _)| int);
    head.parse::<i32>().ok()
}

/// Parse a non-negative GAMS integer (e.g. `iterusd` under `:0:0`) into `u64`,
/// tolerating a trailing `.0` fraction.
fn parse_gams_u64(s: &str) -> Option<u64> {
    let trimmed = s.trim();
    let head = trimmed.split_once('.').map_or(trimmed, |(int, _)| int);
    head.parse::<u64>().ok()
}

/// Parse a GAMS-formatted float, tolerating GAMS special tokens.
fn parse_gams_float(s: &str) -> Option<f64> {
    match s.trim() {
        "INF" | "+INF" | "Inf" | "+Inf" => Some(f64::INFINITY),
        "-INF" | "-Inf" => Some(f64::NEG_INFINITY),
        "EPS" => Some(0.0),
        "NA" | "UNDF" => None,
        other => other.parse().ok(),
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
        let model = Model::untyped("gams_render_bench");
        let x = model.__var("x").lb(-5.0).ub(5.0).build();
        let y = model.__var("y").lb(-5.0).ub(5.0).build();
        let z = model.__var("z").lb(-5.0).ub(5.0).build();
        model.__minimize(x + y + z);
        for i in 0..rows {
            let lhs = match degree {
                1 => (x + 2.0 * y - z).into_dynamic(),
                2 => x.powi(2) + y * z + x,
                _ => (x * y * z + x.sin()).into_dynamic(),
            };
            model.__add_constraint_auto(lhs.le(i as f64 + 10.0));
        }
        model
    }

    /// Check the model against the default GAMS profile, then render its rows
    /// and cones as GAMS equations.
    ///
    /// # Errors
    /// Returns the compatibility report of an unsupported model, or the
    /// translation error of a row GAMS cannot write.
    pub fn render_equations(model: &ModelCore, parallel: bool) -> Result<String, SolverError> {
        drop(
            oximo_solver::Solver::profile(&crate::Gams::default(), &GamsOptions::default())
                .prepare_checked(model)?,
        );
        let arena = PreparedExpressions::new((*model.arena()).clone());
        let constraints = model.constraints().algebraic().to_vec();
        let socs = model.soc_constraints().clone();
        let mut out = String::new();
        if parallel {
            write_parallel(&mut out, &arena, &constraints, &socs);
        } else {
            write_equations(&mut out, &arena, &constraints, &socs, &[], &[], None)?;
        }
        Ok(out)
    }

    fn write_parallel(
        out: &mut String,
        arena: &PreparedExpressions,
        constraints: &[AlgebraicConstraint],
        socs: &[SocConstraint],
    ) {
        write!(out, "Equations\n    eq_obj").unwrap();
        for (i, c) in constraints.iter().enumerate() {
            if c.as_single().is_some() {
                write!(out, ", eq_c{i}").unwrap();
            } else {
                write!(out, ", eq_c{i}_lo, eq_c{i}_hi").unwrap();
            }
        }

        write_soc_equation_names(out, arena, socs);
        writeln!(out, ";\n").unwrap();
        writeln!(out, "eq_obj..  v_obj =e= 0;").unwrap();
        let fragments: Vec<String> = constraints
            .par_iter()
            .enumerate()
            .map(|(i, c)| constraint_fragment(arena, i, c))
            .collect();
        for fragment in fragments {
            out.push_str(&fragment);
        }
        write_soc_equations(out, arena, socs);
        writeln!(out).unwrap();
    }

    fn constraint_fragment(
        arena: &PreparedExpressions,
        index: usize,
        c: &AlgebraicConstraint,
    ) -> String {
        let mut out = String::new();
        if let Some((sense, rhs)) = c.as_single() {
            let sense = match sense {
                Sense::Le => "=l=",
                Sense::Ge => "=g=",
                Sense::Eq => "=e=",
            };
            write!(out, "eq_c{index}..").unwrap();
            match ExprForm::prepared(arena, c.lhs) {
                ExprForm::Linear(terms) => {
                    write_linear(&mut out, &terms, false);
                    writeln!(out, " {sense} {};", fmt(rhs - terms.constant)).unwrap();
                }
                ExprForm::Nonlinear(id) => {
                    write_gams_expr(&mut out, arena, id, true);
                    writeln!(out, " {sense} {};", fmt(rhs)).unwrap();
                }
            }
        } else {
            match ExprForm::prepared(arena, c.lhs) {
                ExprForm::Linear(terms) => {
                    write!(out, "eq_c{index}_lo..").unwrap();
                    write_linear(&mut out, &terms, false);
                    writeln!(out, " =g= {};", fmt(c.lower - terms.constant)).unwrap();
                    write!(out, "eq_c{index}_hi..").unwrap();
                    write_linear(&mut out, &terms, false);
                    writeln!(out, " =l= {};", fmt(c.upper - terms.constant)).unwrap();
                }
                ExprForm::Nonlinear(id) => {
                    write!(out, "eq_c{index}_lo..").unwrap();
                    write_gams_expr(&mut out, arena, id, true);
                    writeln!(out, " =g= {};", fmt(c.lower)).unwrap();
                    write!(out, "eq_c{index}_hi..").unwrap();
                    write_gams_expr(&mut out, arena, id, true);
                    writeln!(out, " =l= {};", fmt(c.upper)).unwrap();
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use oximo_core::prelude::*;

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
    fn render(model: &Model, opts: &GamsOptions) -> String {
        let _arena = model.arena();
        let vars = model.resolved_variables();
        let model_constraints = model.constraints();
        let constraints = model_constraints.algebraic();
        let socs = model.soc_constraints();
        let sos_constraints = model.sos_constraints();
        let indicators = model.indicator_constraints();
        let objective = model.objective();
        let sense_kw = match objective.as_ref().map_or(ObjectiveSense::Minimize, |o| o.sense) {
            ObjectiveSense::Minimize => "minimizing",
            ObjectiveSense::Maximize => "maximizing",
        };
        let mut gms = String::new();
        let prepared = LoweringContext::new(model).unwrap();
        let solve_type =
            GamsModelType::of(model.signature(), analyze_gams_expressions(&prepared).unwrap())
                .as_str();
        build_model_section(
            &mut gms,
            solve_type,
            &prepared,
            &vars,
            constraints,
            &socs,
            &sos_constraints,
            &indicators,
            objective.as_ref(),
            sense_kw,
            opts,
        )
        .unwrap();
        let soc_forms = explicit_soc_forms(&prepared, &socs).unwrap();
        write_solution_puts(&mut gms, vars.len(), constraints, &soc_forms);
        gms
    }

    #[test]
    #[ignore = "requires an installed GAMS executable on PATH"]
    fn gams_compiles_complete_script_with_an_inactive_soc() {
        let model = Model::untyped("GAMS cone activity compilation");
        variable!(model, x);
        variable!(model, t >= 0.0);
        let inactive = model.add_soc_constraint("inactive", [x], t);
        model.add_soc_constraint("active", [x], t);
        model.set_constraint_active(inactive, false).unwrap();
        objective!(model, Min, t);

        let script = render(&model, &GamsOptions::default());
        let dir = std::env::temp_dir().join(format!(
            "oximo_gams_activity_{}_{}",
            std::process::id(),
            SOLVE_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("activity.gms"), script).unwrap();
        let output = std::process::Command::new("gams")
            .current_dir(&dir)
            .args(["activity.gms", "action=c", "lo=0"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "GAMS compilation failed: {:?}\n{}\n{}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
            fs::read_to_string(dir.join("activity.lst")).unwrap_or_default()
        );
    }

    #[test]
    fn complete_script_omits_inactive_soc_declarations_bodies_and_marginals() {
        let model = Model::untyped("disabled SOC");
        variable!(model, x);
        variable!(model, t >= 0.0);
        let disabled = model.add_soc_constraint("disabled", [x], t);
        model.add_soc_constraint("active", [x], t);
        model.set_constraint_active(disabled, false).unwrap();
        objective!(model, Min, t);
        let output = render(&model, &GamsOptions::default());
        assert!(!output.contains("soc0"), "{output}");
        assert!(output.contains("eq_soc1.."), "{output}");
        assert!(!output.contains("Put 'Z0='"), "{output}");
        assert!(output.contains("Put 'Z1=' eq_soc1.m:0:15 /;"), "{output}");
        assert!(output.contains("Putclose oximo_sol;"), "{output}");

        let retained = model.constraint_handle("active").unwrap();
        model.set_constraint_active(retained, false).unwrap();
        let output = render(&model, &GamsOptions::default());
        assert!(!output.contains("eq_soc"), "{output}");
        assert!(!output.contains("Put 'Z"), "{output}");
        assert!(output.contains("Putclose oximo_sol;"), "{output}");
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
        let output = render(&m, &GamsOptions::default());
        assert!(output.contains("exp("));
        assert!(output.contains("v19999"));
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
        let output = render(&m, &GamsOptions::default());
        assert_eq!(output.matches("exp(").count(), 2 * 20_001);
    }

    #[test]
    fn parsed_ids_are_bounded_and_pool_absence_differs_from_default_zero() {
        let parameters = oximo_solver::ParameterSnapshot::default();
        let result = parseoximo_solution(
            "STATUS=1\nSOLVESTAT=1\n0=0\n4294967295=7\nR4294967295=9\nD4294967295=8\n",
            &[],
            false,
            std::time::Duration::ZERO,
            None,
            &parameters,
            (2, 1),
        );

        let primal = result.primal().unwrap();
        assert_eq!(primal.slot_count(), 2);
        assert_eq!(primal.len(), 1);
        assert_eq!(primal.get(VarId(0)), Some(0.0));
        assert_eq!(primal.get(VarId(1)), None);
        assert!(result.dual.is_empty());
        assert_eq!(result.dual.slot_count(), 0);
        assert!(result.reduced_costs.is_empty());
        assert!(result.raw_log.as_deref().unwrap().contains("outside captured slot counts"));

        let point = parse_pool_member(
            "Variable v0 / /;\nVariable v4294967295 /L 9 /;\n",
            &parameters,
            2,
            &mut 0,
        )
        .unwrap();
        assert_eq!(point.primal.slot_count(), 2);
        assert_eq!(point.value(VarId(0)), Some(0.0));
        assert_eq!(point.value(VarId(1)), None);
    }

    #[test]
    fn reported_marginals_need_captured_values_for_nonempty_problems() {
        let parameters = oximo_solver::ParameterSnapshot::default();
        for prices in ["", "D9=1\nR9=1\nZ9=1\n", "D0=invalid\n", "R0=INF\nD0=NaN\n"] {
            let text = format!("STATUS=1\nSOLVESTAT=1\nMARGINALS=1\n0=0\n{prices}");
            let result = parseoximo_solution(
                &text,
                &[],
                false,
                std::time::Duration::ZERO,
                Some("native log".into()),
                &parameters,
                (1, 1),
            );
            assert_eq!(result.dual_status, DualStatus::Unknown);
            assert_eq!(result.value(VarId(0)), Some(0.0));

            let log = result.raw_log.as_deref().unwrap();
            assert!(log.starts_with("native log\n"));
            assert!(log.contains("captured no usable multipliers"));
            assert!(!log.contains("primal points are discarded"));

            if prices.starts_with("D9") {
                assert!(log.contains("Ignored 3"));
            }
        }
        for (counts, records) in [((1, 1), "0=0\nR0=0\n"), ((0, 0), "")] {
            let result = parseoximo_solution(
                &format!("STATUS=1\nSOLVESTAT=1\nMARGINALS=1\n{records}"),
                &[],
                false,
                std::time::Duration::ZERO,
                None,
                &parameters,
                counts,
            );
            assert_eq!(result.dual_status, DualStatus::FeasiblePoint);
            assert!(result.raw_log.is_none());
        }
    }

    #[test]
    fn ignored_coordinates_report_kinds_and_only_primal_losses_warn_about_points() {
        let parameters = oximo_solver::ParameterSnapshot::default();
        for (records, primal, reduced, rows, socs) in [
            ("R9=1\n", 0, 1, 0, 0),
            ("D9=1\n", 0, 0, 1, 0),
            ("Z9=1\n", 0, 0, 0, 1),
            ("9=1\nR9=1\nD9=1\nZ9=1\n", 1, 1, 1, 1),
        ] {
            let result = parseoximo_solution(
                &format!("STATUS=1\nSOLVESTAT=1\nMARGINALS=1\n0=0\nR0=0\n{records}"),
                &[],
                false,
                std::time::Duration::ZERO,
                None,
                &parameters,
                (1, 1),
            );

            let log = result.raw_log.as_deref().unwrap();
            assert!(log.contains(&format!("primal: {primal}, reduced costs: {reduced}, algebraic duals: {rows}, SOC duals: {socs}")));
            assert_eq!(log.contains("Primal points may be incomplete"), primal != 0);
        }
    }

    #[test]
    fn active_groups_need_their_own_duals_and_inactive_prices_do_not_substitute() {
        let model = Model::untyped("dual evidence groups");

        variable!(model, x);
        let row = constraint!(model, row, x >= 0.0);
        let inactive = constraint!(model, inactive, x <= 1.0);
        constraint!(model, free, x <= f64::INFINITY);
        let cone = soc_constraint!(model, cone, [x] <= x);
        let inactive_cone = soc_constraint!(model, inactive_cone, [x] <= x);
        model.set_constraint_active(inactive, false).unwrap();
        model.set_constraint_active(inactive_cone, false).unwrap();
        let x_terms = LinearTerms { coeffs: vec![(VarId(0), 1.0)].into(), constant: 0.0 };
        let form = oximo_core::SocForm {
            head: oximo_core::SocHead::Standard(x_terms.clone()),
            terms: vec![x_terms],
        };
        let bounds = vec![(cone.soc_id(), form.clone()), (inactive_cone.soc_id(), form)];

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
            let mut text =
                "STATUS=1\nSOLVESTAT=1\nMARGINALS=1\n0=0\nR0=0\nD1=0\nZ1=0\nY1_0=0\n".to_owned();

            if capture_row {
                text.push_str("D0=0\n");
            }

            if capture_soc {
                text.push_str("Z0=0\nY0_0=0\n");
            }

            let mut result = parseoximo_solution(
                &text,
                &bounds,
                false,
                std::time::Duration::ZERO,
                None,
                &oximo_solver::ParameterSnapshot::default(),
                (1, 3),
            );
            assert_eq!(result.dual_status, DualStatus::FeasiblePoint);

            require_active_dual_evidence(
                &mut result,
                active_dual_rows(model.constraints().algebraic()),
                &model.soc_constraints(),
            );
            result.model_id = model.id();
            let result = finalize_result(result, &model, 1);
            assert_eq!(result.dual_status, expected);
            assert!(result.has_solution());

            if expected == DualStatus::Unknown {
                assert!(result.reduced_costs.is_empty());
                assert!(
                    result
                        .raw_log
                        .as_deref()
                        .unwrap()
                        .contains("No multiplier captured for active")
                );
            }
        }
    }

    #[test]
    fn pool_diagnostics_count_numeric_foreign_ids_even_for_discarded_members() {
        let parameters = oximo_solver::ParameterSnapshot::default();
        let mut ignored = 0;
        let member = parse_pool_member(
            "Variable v0 / /;\nVariable v999 /L 4 /;\nVariable unrelated /L 7 /;\n",
            &parameters,
            2,
            &mut ignored,
        )
        .unwrap();
        assert_eq!(ignored, 1);
        assert_eq!(member.value(VarId(0)), Some(0.0));
        assert_eq!(member.value(VarId(1)), None);
        assert!(
            parse_pool_member("Variable v999 /L 4 /;\n", &parameters, 2, &mut ignored).is_none()
        );
        assert_eq!(ignored, 2);
    }

    #[test]
    fn unusable_statuses_and_unavailable_marginals_do_not_allocate_arrays() {
        for status in [3, 4] {
            let text =
                format!("0=1\nR0=1\nD0=1\nZ0=1\nMARGINALS=1\nSTATUS={status}\nSOLVESTAT=1\n");
            let result = parseoximo_solution(
                &text,
                &[],
                false,
                std::time::Duration::ZERO,
                None,
                &oximo_solver::ParameterSnapshot::default(),
                (1_000_000, 1_000_000),
            );
            assert!(result.solutions.is_empty());
            assert_eq!(result.dual.slot_count(), 0);
            assert_eq!(result.reduced_costs.slot_count(), 0);
            assert_eq!(result.soc_dual.slot_count(), 0);
        }
        let result = parseoximo_solution(
            "STATUS=1\nSOLVESTAT=1\n0=0\nD0=1\nR0=1\n",
            &[],
            false,
            std::time::Duration::ZERO,
            None,
            &oximo_solver::ParameterSnapshot::default(),
            (1, 1_000_000),
        );
        assert_eq!(result.value(VarId(0)), Some(0.0));
        assert_eq!(result.dual.slot_count(), 0);
        assert_eq!(result.reduced_costs.slot_count(), 0);
    }

    #[test]
    fn parses_iterations_from_put_file() {
        // The PUT solution file emits `ITER=` from `oximo_m.iterusd`.
        let content = "STATUS=1\nSOLVESTAT=1\nITER=42\nOBJVAL=10.0\n0=2.5\n";
        let r = finalize_parsed(
            parseoximo_solution(
                content,
                &[],
                false,
                std::time::Duration::ZERO,
                None,
                &oximo_solver::ParameterSnapshot::default(),
                (1, 1),
            ),
            1,
        );
        assert_eq!(r.termination, TerminationStatus::Optimal);
        assert_eq!(r.iterations, 42);
        assert_eq!(r.best_bound, Some(10.0));
        assert_eq!(r.gap, None);
        assert!(r.raw_status.as_deref().unwrap().contains("modelstat=1 (optimal)"));
    }

    #[test]
    fn pool_merge_keeps_the_incumbent_first_and_drops_only_its_own_copy() {
        let point = |x: f64, y: f64, objective: f64| SolutionPoint {
            model_id: ModelId::UNASSIGNED,
            primal: [(VarId(0), x), (VarId(1), y)].into_iter().collect(),
            objective: Some(objective),
            parameters: oximo_solver::ParameterSnapshot::default(),
        };
        let incumbent = point(1.0, 2.0, 5.0);
        let pool = vec![point(2.0, 1.0, 5.0), point(1.0, 2.0 + 1e-12, 5.0), point(0.0, 0.0, 6.0)];
        let merged = merge_pool(incumbent, pool);
        let values: Vec<_> =
            merged.iter().map(|p| (p.value(VarId(0)), p.value(VarId(1)))).collect();
        assert_eq!(
            values,
            [(Some(1.0), Some(2.0)), (Some(2.0), Some(1.0)), (Some(0.0), Some(0.0))]
        );
    }

    #[test]
    fn put_and_gdx_points_share_translation_parameters_before_normalization() {
        let model = Model::untyped("parsed parameter snapshots");
        param!(model, p = 2.0);
        variable!(model, x);
        let parameters = model.arena().parameter_snapshot();
        model.set_param(p, 4.0).unwrap();
        let mut result = parseoximo_solution(
            "STATUS=1\nSOLVESTAT=1\nOBJVAL=6\n0=3\n",
            &[],
            false,
            std::time::Duration::ZERO,
            None,
            &parameters,
            (1, 1),
        );
        assert_eq!(result.parameters.values().as_ptr(), parameters.values().as_ptr());
        assert_eq!(
            result.best().unwrap().parameters.values().as_ptr(),
            parameters.values().as_ptr()
        );
        let pool = parse_pool_member(
            "positive Variable v0 /L 4 /;\nVariable v_obj /L 8 /;\n",
            &parameters,
            1,
            &mut 0,
        )
        .unwrap();
        assert_eq!(pool.parameters.values().as_ptr(), parameters.values().as_ptr());
        result.solutions.push(pool);
        result.model_id = model.id();
        let result = finalize_result(result, &model, 1);
        assert_eq!(result.value_of(p * x), Ok(Some(6.0)));
        assert_eq!(result.solution(1).unwrap().value_of(p * x), Ok(Some(8.0)));
        assert_eq!(result.value_of_with_current_parameters(p * x), Ok(Some(12.0)));
    }

    #[test]
    fn parses_bound_nodes_marginals_and_solver_version() {
        let content = "STATUS=8\nSOLVESTAT=3\nOBJVAL=10\nOBJEST=8\nNODUSD=17\nMARGINALS=1\nSOLVER_VERSION=13.0.1\n0=2.5\nD0=1.0\n";
        let r = finalize_parsed(
            parseoximo_solution(
                content,
                &[],
                true,
                std::time::Duration::ZERO,
                None,
                &oximo_solver::ParameterSnapshot::default(),
                (1, 1),
            ),
            1,
        );
        assert_eq!(r.termination, TerminationStatus::TimeLimit);
        assert_eq!(r.best_bound, Some(8.0));
        assert_eq!(r.gap, None);
        assert_eq!(r.node_count, Some(17));
        assert_eq!(r.dual_status, DualStatus::FeasiblePoint);
        assert_eq!(r.solver_version.as_deref(), Some("13.0.1"));
        assert!(r.raw_status.as_deref().unwrap().contains("solvestat=3 (resource limit)"));
    }

    #[test]
    fn integer_solution_status_keeps_reported_gap() {
        let content = "STATUS=8\nSOLVESTAT=1\nOBJVAL=10\nOBJEST=8\n0=2.5\n";
        let r = finalize_parsed(
            parseoximo_solution(
                content,
                &[],
                true,
                std::time::Duration::ZERO,
                None,
                &oximo_solver::ParameterSnapshot::default(),
                (1, 1),
            ),
            1,
        );
        assert_eq!(r.termination, TerminationStatus::Feasible);
        assert_eq!(r.best_bound, Some(8.0));
        assert_eq!(r.gap, None);
    }

    #[test]
    fn feasible_model_statuses_do_not_synthesize_global_bounds() {
        for status in [7, 8, 15, 16, 17] {
            let content = format!("STATUS={status}\nSOLVESTAT=1\nOBJVAL=10\n0=2.5\n");
            let result = finalize_parsed(
                parseoximo_solution(
                    &content,
                    &[],
                    false,
                    std::time::Duration::ZERO,
                    None,
                    &oximo_solver::ParameterSnapshot::default(),
                    (1, 1),
                ),
                1,
            );
            assert_eq!(result.termination, TerminationStatus::Feasible);
            assert_eq!(result.primal_status, PrimalStatus::FeasiblePoint);
            assert_eq!(result.best_bound, None);
            assert_eq!(result.gap, None);
        }

        let result = finalize_parsed(
            parseoximo_solution(
                "STATUS=6\nSOLVESTAT=1\nOBJVAL=10\n0=2.5\n",
                &[],
                false,
                std::time::Duration::ZERO,
                None,
                &oximo_solver::ParameterSnapshot::default(),
                (1, 1),
            ),
            1,
        );
        assert_eq!(result.termination, TerminationStatus::Other("gams_modelstat_6".into()));
        assert!(!result.has_solution());
    }

    #[test]
    fn time_limit_uses_model_status_as_point_evidence() {
        for (status, has_point) in [(8, true), (14, false)] {
            let content = format!("STATUS={status}\nSOLVESTAT=3\nOBJVAL=10\nOBJEST=8\n0=2.5\n");
            let result = finalize_parsed(
                parseoximo_solution(
                    &content,
                    &[],
                    true,
                    std::time::Duration::ZERO,
                    None,
                    &oximo_solver::ParameterSnapshot::default(),
                    (1, 1),
                ),
                1,
            );
            assert_eq!(result.termination, TerminationStatus::TimeLimit);
            assert_eq!(result.has_solution(), has_point);
            assert!(result.gap.is_none());
            assert_eq!(result.best_bound, Some(8.0));
            assert!(result.dual.is_empty());
        }
    }

    #[test]
    fn extreme_objective_bound_gap_does_not_overflow() {
        let content =
            format!("STATUS=8\nSOLVESTAT=3\nOBJVAL={}\nOBJEST={}\n0=2.5\n", f64::MAX, -f64::MAX);
        let r = finalize_parsed(
            parseoximo_solution(
                &content,
                &[],
                true,
                std::time::Duration::ZERO,
                None,
                &oximo_solver::ParameterSnapshot::default(),
                (1, 1),
            ),
            1,
        );
        assert_eq!(r.best_bound, Some(-f64::MAX));
        assert_eq!(r.gap, None);
    }

    #[test]
    fn continuous_objest_is_not_treated_as_a_global_bound() {
        let content = "STATUS=7\nSOLVESTAT=3\nOBJVAL=10\nOBJEST=8\n0=2.5\n";
        let r = finalize_parsed(
            parseoximo_solution(
                content,
                &[],
                false,
                std::time::Duration::ZERO,
                None,
                &oximo_solver::ParameterSnapshot::default(),
                (1, 1),
            ),
            1,
        );
        assert_eq!(r.termination, TerminationStatus::TimeLimit);
        assert_eq!(r.best_bound, None);
        assert_eq!(r.gap, None);
        assert_eq!(r.node_count, None);
    }

    #[test]
    fn missing_objest_tokens_remain_unset() {
        for token in ["NA", "UNDF"] {
            let content = format!("STATUS=8\nSOLVESTAT=3\nOBJVAL=10\nOBJEST={token}\n0=2.5\n");
            let r = finalize_parsed(
                parseoximo_solution(
                    &content,
                    &[],
                    false,
                    std::time::Duration::ZERO,
                    None,
                    &oximo_solver::ParameterSnapshot::default(),
                    (1, 1),
                ),
                1,
            );
            assert_eq!(r.best_bound, None, "OBJEST={token}");
            assert_eq!(r.gap, None, "OBJEST={token}");
        }
    }

    #[test]
    fn soc_marginal_is_rescaled_to_norm_form() {
        let content =
            "STATUS=1\nSOLVESTAT=1\nOBJVAL=-1.0\nMARGINALS=1\n0=-1.0\n1=1.5\nZ0=-0.75\nY0_0=0\n";
        let bound = oximo_core::SocForm {
            head: oximo_core::SocHead::Standard(LinearTerms {
                coeffs: vec![(VarId(1), 1.0)].into(),
                constant: 0.5,
            }),
            // One term `x0`, matching the fixture cones' dimension.
            terms: vec![LinearTerms { coeffs: vec![(VarId(0), 1.0)].into(), constant: 0.0 }],
        };

        for index in [0_usize, 1] {
            let content = content
                .replace("Z0=", &format!("Z{index}="))
                .replace("Y0_0=", &format!("Y{index}_0="));
            let bounds: Vec<_> = (0..=index)
                .map(|i| (SocConstraintId(u32::try_from(i).unwrap()), bound.clone()))
                .collect();
            let result = finalize_parsed(
                parseoximo_solution(
                    &content,
                    &bounds,
                    false,
                    std::time::Duration::ZERO,
                    None,
                    &oximo_solver::ParameterSnapshot::default(),
                    (2, 0),
                ),
                2,
            );
            let id = SocConstraintId(u32::try_from(index).unwrap());
            assert_eq!(result.soc_dual.len(), 1);
            // z = 2 |m| (t, -w) with t = 1.5 + 0.5 and w = -1.
            let z = result.soc_dual.get(id).expect("SOC dual missing");
            assert!((z[0] - 3.0).abs() < 1e-9 && (z[1] - 1.5).abs() < 1e-9, "{id:?}: {z:?}");
        }
    }

    #[test]
    fn put_section_reads_soc_marginals() {
        let mut gms = String::new();
        let model = Model::untyped("SOC puts");
        variable!(model, x);
        variable!(model, t >= 0.0);
        model.add_soc_constraint("first", [x], t);
        model.add_soc_constraint("second", [x], t);
        model.__minimize(t);
        let prepared = LoweringContext::new(&model).unwrap();
        let forms = explicit_soc_forms(&prepared, &model.soc_constraints()).unwrap();
        write_soc_marginal_puts(&mut gms, &forms);
        assert!(gms.contains("Put 'Z0=' eq_soc0.m:0:15 /;"), "{gms}");
        assert!(gms.contains("Put 'Y0_0=' eq_soc0_sign.m:0:15 /;"), "{gms}");
        assert!(gms.contains("Put 'Z1=' eq_soc1.m:0:15 /;"), "{gms}");
    }

    #[test]
    fn termination_is_driven_by_solvestat() {
        // solvestat (args are `(modelstat, solvestat)`).
        // Normal completion defers to modelstat.
        assert_eq!(map_status(1, 1), TerminationStatus::Optimal);
        assert_eq!(map_status(2, 1), TerminationStatus::LocallyOptimal);
        assert_eq!(map_status(7, 1), TerminationStatus::Feasible);
        assert_eq!(map_status(9, 1), TerminationStatus::Other("gams_modelstat_9".into()));
        assert_eq!(map_status(8, 1), TerminationStatus::Feasible);
        assert_eq!(map_status(4, 1), TerminationStatus::Infeasible);
        assert_eq!(map_status(3, 1), TerminationStatus::Unbounded);
        assert_eq!(map_status(8, 2), TerminationStatus::IterationLimit);
        assert_eq!(map_status(7, 3), TerminationStatus::TimeLimit);
        assert_eq!(map_status(8, 8), TerminationStatus::Interrupted);
        assert_eq!(map_status(8, 4), TerminationStatus::Interrupted);
        assert_eq!(map_status(1, 5), TerminationStatus::NumericError);
        assert_eq!(map_status(1, 12), TerminationStatus::NotSolved);
        assert_eq!(map_status(1, 7), TerminationStatus::LicenseError);
        assert_eq!(map_status(5, 1), TerminationStatus::LocallyInfeasible);
    }

    #[test]
    fn intermediate_noninteger_carries_no_solution() {
        assert!(!modelstat_has_solution(9));
        assert!(modelstat_has_solution(8));
    }

    #[test]
    fn solver_label_names_subsolver() {
        use crate::solver_options::{GamsCplexOptions, GamsSolverConfig};
        let opts =
            GamsOptions::default().solver(GamsSolverConfig::Cplex(GamsCplexOptions::default()));
        assert_eq!(gams_solver_label(&opts).as_ref(), "GAMS/CPLEX");
        // No sub-solver configured: GAMS picks its own default, so just "GAMS".
        assert_eq!(gams_solver_label(&GamsOptions::default()).as_ref(), "GAMS");
    }

    #[test]
    fn indicators_require_supported_explicit_solver_and_preserve_options() {
        use crate::solver_options::{GamsCplexOptions, GamsSolverConfig};
        let model = Model::untyped("indicator");
        variable!(model, b, Binary);
        variable!(model, x);
        indicator_constraint!(model, cap, b == 1 => x <= 3.0);
        objective!(model, Max, x);
        let indicator_errors = |opts: &GamsOptions| {
            oximo_solver::Solver::validate_model(&crate::Gams::default(), &model, opts)
                .errors
                .iter()
                .filter(|error| error.reason.contains("IndicatorBigM"))
                .count()
        };
        assert_eq!(indicator_errors(&GamsOptions::default()), 1);
        let opts = GamsOptions::default().solver(GamsSolverConfig::Cplex(GamsCplexOptions {
            raw: vec!["threads 2".into()],
            ..Default::default()
        }));
        assert_eq!(indicator_errors(&opts), 0);
        let gms = render(&model, &opts);
        assert!(gms.contains("eq_ind0.."), "{gms}");
        assert!(gms.contains("eq_ind_use0.. v0 =g= 0;"), "{gms}");
        let (_, option_file) = build_solver_opt(&opts, &model.indicator_constraints()).unwrap();
        assert!(option_file.contains("threads 2"), "{option_file}");
        assert!(option_file.contains("indic eq_ind0$v0 1"), "{option_file}");
    }

    #[test]
    fn parse_gams_u64_tolerates_trailing_fraction() {
        assert_eq!(parse_gams_u64("1234"), Some(1234));
        assert_eq!(parse_gams_u64("  88.0 "), Some(88));
        assert_eq!(parse_gams_u64("NA"), None);
    }

    #[test]
    fn linear_objective_uses_lp_solve_type() {
        let m = Model::untyped("lp");
        variable!(m, 0.0 <= x <= 10.0);
        variable!(m, 0.0 <= y <= 10.0);
        constraint!(m, c, x + y <= 5.0);
        objective!(m, Min, x + 2.0 * y);
        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains("Solve oximo_m using LP minimizing v_obj;"), "got:\n{gms}");
    }

    #[test]
    fn feasibility_minimizes_zero_with_lp_solve_type() {
        let m = Model::untyped("feas");
        variable!(m, 0.0 <= x <= 10.0);
        variable!(m, 0.0 <= y <= 10.0);
        constraint!(m, c, x + y == 5.0);
        objective!(m, Feasibility);
        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains("eq_obj..  v_obj =e= 0;"), "got:\n{gms}");
        assert!(gms.contains("Solve oximo_m using LP minimizing v_obj;"), "got:\n{gms}");
    }

    #[test]
    fn nlp_uses_transcendental_and_picks_nlp_solve_type() {
        let m = Model::untyped("nlp");
        variable!(m, -std::f64::consts::PI <= x <= std::f64::consts::PI);
        objective!(m, Min, x.sin() + x.exp());
        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains("Solve oximo_m using NLP minimizing v_obj;"), "got:\n{gms}");
        assert!(gms.contains("sin("), "expected sin(...) in objective:\n{gms}");
        assert!(gms.contains("exp("), "expected exp(...) in objective:\n{gms}");
    }

    #[test]
    fn abs_objective_emits_abs_func() {
        let m = Model::untyped("absnlp");
        variable!(m, -5.0 <= x <= 5.0);
        objective!(m, Min, x.abs());
        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains("Solve oximo_m using DNLP minimizing v_obj;"), "got:\n{gms}");
        assert!(gms.contains("abs("), "expected abs(...) in objective:\n{gms}");
    }

    #[test]
    fn baron_style_functions_emit_gams_intrinsics() {
        let m = Model::untyped("intrinsics");
        variable!(m, 0.5 <= x <= 5.0);
        variable!(m, 0.5 <= y <= 5.0);
        objective!(m, Min, x.entropy() + x.norm_cdf() + x.signpow(1.5) + x.centropy(y));
        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains("Solve oximo_m using NLP minimizing v_obj;"), "got:\n{gms}");

        for expected in
            ["entropy(", "errorf(", "signPower(", "(v0 * (log(v0 + 1e-20) - log(v1 + 1e-20)))"]
        {
            assert!(gms.contains(expected), "missing {expected}:\n{gms}");
        }
    }

    #[test]
    fn step_functions_route_to_dnlp() {
        let m = Model::untyped("steps");
        variable!(m, -5.0 <= x <= 5.0);
        objective!(m, Min, x.floor() + x.ceil() + x.trunc() + x.round() + x.fract() + x % 2.0);
        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains("Solve oximo_m using DNLP minimizing v_obj;"), "got:\n{gms}");

        for expected in ["floor(", "ceil(", "trunc(", "round(", "frac(", "mod("] {
            assert!(gms.contains(expected), "missing {expected}:\n{gms}");
        }
    }

    #[test]
    fn minlp_nonlinear_knapsack_routes_to_minlp_solve_type() {
        let m = Model::untyped("minlp");
        variable!(m, x, Bin);
        variable!(m, 0.0 <= y <= 10.0);
        constraint!(m, budget, x + y <= 8.0);
        objective!(m, Max, (1.0 + y).log() + 2.0 * x);
        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains("Solve oximo_m using MINLP maximizing v_obj;"), "got:\n{gms}");
        assert!(gms.contains("log("), "expected log(...) in objective:\n{gms}");
    }

    #[test]
    fn min_max_render_natively_and_mixed_integer_nonsmooth_stays_minlp() {
        let m = Model::untyped("nonsmooth_minlp");
        variable!(m, b, Bin);
        variable!(m, -2.0 <= x <= 2.0);
        objective!(m, Max, x.min(b - x).max(x + b));
        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains("min("), "{gms}");
        assert!(gms.contains("max("), "{gms}");
        assert!(gms.contains("Solve oximo_m using MINLP maximizing v_obj;"), "{gms}");
    }

    #[test]
    fn added_smooth_functions_render_with_gams_spellings() {
        let m = Model::untyped("gams_functions");
        variable!(m, 0.5 <= x <= 0.9);
        let e = x.sqrt()
            + x.exp2()
            + x.tan()
            + x.asin()
            + x.acos()
            + x.atan()
            + x.sinh()
            + x.cosh()
            + x.tanh()
            + x.log2()
            + x.log10()
            + x.atan2(x + 1.0);
        objective!(m, Min, e);
        let gms = render(&m, &GamsOptions::default());
        for spelling in [
            "sqrt(", "2 ** ", "tan(", "arcsin(", "arccos(", "arctan(", "sinh(", "cosh(", "tanh(",
            "log2(", "log10(", "arctan2(",
        ] {
            assert!(gms.contains(spelling), "missing {spelling}:\n{gms}");
        }
        assert!(gms.contains("using NLP"), "{gms}");
    }

    #[test]
    fn unsupported_gams_unary_families_fail_with_typed_error() {
        for name in ["cbrt", "expm1", "log1p", "asinh"] {
            let m = Model::untyped(name);
            variable!(m, x);
            let expr = match name {
                "cbrt" => x.cbrt(),
                "expm1" => x.expm1(),
                "log1p" => x.log1p(),
                "asinh" => x.asinh(),
                _ => unreachable!(),
            };
            objective!(m, Min, expr);
            let prepared = LoweringContext::new(&m).unwrap();
            assert!(matches!(
                analyze_gams_expressions(&prepared),
                Err(SolverError::UnsupportedNonlinearOperator { backend: "GAMS", operator })
                    if operator == name
            ));
        }
    }

    #[test]
    fn model_type_follows_the_signature() {
        let of = |m: &Model| GamsModelType::of(m.signature(), false);
        let m = Model::untyped("lp");
        variable!(m, 0.0 <= x <= 1.0);
        objective!(m, Min, x);
        assert_eq!(of(&m), GamsModelType::Lp);
        variable!(m, _z, Bin);
        assert_eq!(of(&m), GamsModelType::Mip);

        let m = Model::untyped("qp");
        variable!(m, 0.0 <= x <= 1.0);
        objective!(m, Min, x * x);
        assert_eq!(of(&m), GamsModelType::Qcp, "QP routes through QCP");
        variable!(m, _z, Int);
        assert_eq!(of(&m), GamsModelType::Miqcp, "MIQP routes through MIQCP");

        let m = Model::untyped("socp");
        variable!(m, x);
        variable!(m, t >= 0.0);
        m.add_soc_constraint("cone", [x], t);
        objective!(m, Min, t);
        assert_eq!(of(&m), GamsModelType::Qcp, "SOCP routes through QCP");

        let m = Model::untyped("nlp");
        variable!(m, 0.1 <= x <= 1.0);
        objective!(m, Min, x.exp());
        assert_eq!(of(&m), GamsModelType::Nlp);
        assert_eq!(GamsModelType::of(m.signature(), true), GamsModelType::Dnlp);
        variable!(m, _z, Bin);
        assert_eq!(of(&m), GamsModelType::Minlp);
        assert_eq!(GamsModelType::of(m.signature(), true), GamsModelType::Minlp);

        let solve_types: Vec<_> = GamsModelType::ALL.iter().map(|t| t.as_str()).collect();
        assert_eq!(solve_types, ["LP", "MIP", "QCP", "MIQCP", "NLP", "DNLP", "MINLP"]);
    }

    #[test]
    fn sos_constraints_emit_ordered_signed_auxiliaries_and_links() {
        let m = Model::untyped("sos_render");
        let x = m.__var("x").bounds(-2.0, 2.0).initial(-1.0).build();
        let y = m.__var("y").bounds(0.0, 3.0).build();
        let z = m.__var("z").bounds(0.0, 4.0).build();
        objective!(m, Max, x + y + z);
        // Input order is z, x, y.
        // GAMS adjacency must follow weights x, y, z.
        sos_constraint!(m, ordered, SOS2, [(z, 30.0), (x, 10.0), (y, 20.0)]);
        // A second set overlaps the first one, requiring its own SOS auxiliary.
        sos_constraint!(m, choice, SOS1, [(z, 2.0), (x, 1.0)]);

        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains("Set oximo_sos0_members / m0, m1, m2 /;"), "got:\n{gms}");
        assert!(gms.contains("SOS2 Variable oximo_sos0(oximo_sos0_members);"), "got:\n{gms}");
        assert!(gms.contains("SOS1 Variable oximo_sos1(oximo_sos1_members);"), "got:\n{gms}");
        assert!(gms.contains("oximo_sos0.lo('m0') = -Inf;"), "got:\n{gms}");
        assert!(gms.contains("oximo_sos0.l('m0') = -1;"), "got:\n{gms}");
        assert!(
            gms.contains("eq_sos0_m0.. oximo_sos0('m0') =e= v0;"),
            "lowest weight should link x:\n{gms}"
        );
        assert!(
            gms.contains("eq_sos0_m1.. oximo_sos0('m1') =e= v1;"),
            "middle weight should link y:\n{gms}"
        );
        assert!(
            gms.contains("eq_sos0_m2.. oximo_sos0('m2') =e= v2;"),
            "highest weight should link z:\n{gms}"
        );
        assert!(
            gms.contains("eq_sos1_m0.. oximo_sos1('m0') =e= v0;"),
            "overlapping set should independently link x:\n{gms}"
        );
        assert!(gms.contains("Solve oximo_m using MIP maximizing v_obj;"), "got:\n{gms}");
    }

    #[test]
    fn inactive_sos_constraints_emit_nothing() {
        let constraints = vec![SosConstraint {
            name: "inactive".into(),
            sos_type: SosType::Sos1,
            members: vec![SosMember { variable: VarId(0), weight: 1.0 }],
            active: false,
        }];
        let vars = vec![ResolvedVariable {
            id: VarId(0),
            name: "x".into(),
            domain: Domain::Real,
            lb: f64::NEG_INFINITY,
            ub: f64::INFINITY,
            initial: Some(1.0),
        }];
        let mut gms = String::new();
        write_sos_declarations(&mut gms, &constraints);
        write_sos_bounds_and_initials(&mut gms, &vars, &constraints);
        write_sos_link_equations(&mut gms, &constraints);
        assert!(gms.is_empty(), "inactive SOS leaked into GAMS:\n{gms}");
    }

    #[test]
    fn explicit_soc_emits_sqr_rows_and_sign_row() {
        let m = Model::untyped("socp");
        variable!(m, -10.0 <= x <= 10.0);
        variable!(m, -10.0 <= y <= 10.0);
        variable!(m, t >= 0.0);
        m.add_soc_constraint("cone", [x, y], t);
        objective!(m, Min, x + y);
        assert!(m.signature().is_second_order_conic());
        assert!(!m.signature().has_discrete_variables());

        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains("eq_soc0, eq_soc0_sign"), "declares SOC equations:\n{gms}");
        assert!(gms.contains("eq_soc0.. "), "emits SOC row:\n{gms}");
        assert!(gms.contains("sqr("), "uses sqr():\n{gms}");
        assert!(gms.contains("=l= sqr("), "bound side squared:\n{gms}");
        assert!(gms.contains("eq_soc0_sign.."), "emits sign row:\n{gms}");
        assert!(gms.contains("=g= 0;"), "sign row nonneg:\n{gms}");
        assert!(gms.contains("Solve oximo_m using QCP minimizing v_obj;"), "got:\n{gms}");
    }

    #[test]
    fn subsolver_capabilities_cover_new_kinds() {
        use crate::GamsSolver;
        use crate::solver_options::GamsSolverConfig;
        let cplex = GamsSolverConfig::from(GamsSolver::Cplex);
        assert!(cplex.supports_model_type(GamsModelType::Qcp));
        assert!(cplex.supports_model_type(GamsModelType::Qcp), "SOCP routes through QCP");
        assert!(cplex.supports_model_type(GamsModelType::Miqcp));
        let highs = GamsSolverConfig::from(GamsSolver::Highs);
        assert!(!highs.supports_model_type(GamsModelType::Qcp), "HiGHS under GAMS is LP/MIP only");
        assert!(!highs.supports_model_type(GamsModelType::Qcp));
    }

    #[test]
    fn quadratic_constraint_emits_full_expression_against_rhs() {
        let m = Model::untyped("qcp");
        variable!(m, 0.0 <= x <= 5.0);
        variable!(m, 0.0 <= y <= 5.0);
        constraint!(m, xy, x * y <= 4.0);
        objective!(m, Min, x + y);
        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains("Solve oximo_m using QCP minimizing v_obj;"), "got:\n{gms}");
        // The product term must appear on the LHS, the user RHS untouched.
        assert!(gms.contains("v0") && gms.contains("v1"), "vars missing:\n{gms}");
        assert!(gms.contains("=l= 4"), "expected =l= 4 on the right:\n{gms}");
    }

    #[test]
    fn integer_power_uses_power_func() {
        let m = Model::untyped("pow");
        variable!(m, -10.0 <= x <= 10.0);
        objective!(m, Min, x.powi(3));
        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains("power("), "expected power(...) for int Pow:\n{gms}");
        assert!(gms.contains(", 3)"), "expected exponent 3:\n{gms}");
        assert!(gms.contains("Solve oximo_m using NLP minimizing v_obj;"), "got:\n{gms}");
    }

    #[test]
    fn real_power_falls_back_to_double_star() {
        let m = Model::untyped("rpow");
        variable!(m, 0.1 <= x <= 10.0);
        objective!(m, Min, x.powf(0.5));
        let gms = render(&m, &GamsOptions::default());
        assert!(gms.contains(" **"), "expected ** for real Pow:\n{gms}");
    }

    #[test]
    fn the_emitted_solve_type_is_checked_against_the_selected_solver() {
        use crate::GamsSolver;
        use crate::solver_options::{GamsCplexOptions, GamsIpoptOptions, GamsSolverConfig};

        let nonsmooth = Model::untyped("dnlp");
        variable!(nonsmooth, -1.0 <= y <= 2.0);
        objective!(nonsmooth, Min, y.abs());
        let prepared = LoweringContext::new(&nonsmooth).unwrap();
        let solve_type = |solver: Option<GamsSolverConfig>| {
            let options = match solver {
                Some(solver) => GamsOptions::default().solver(solver),
                None => GamsOptions::default(),
            };
            validated_solve_type(&prepared, &options)
        };

        let error = solve_type(Some(GamsSolverConfig::Cplex(GamsCplexOptions::default())))
            .unwrap_err()
            .to_string();
        assert!(error.contains("CPLEX does not support DNLP models"), "{error}");

        let ipopt = GamsSolverConfig::Ipopt(GamsIpoptOptions::default());
        assert_eq!(solve_type(Some(ipopt)).unwrap(), "DNLP");
        assert_eq!(solve_type(None).unwrap(), "DNLP", "GAMS picks the default solver");
        let custom = GamsSolverConfig::Named(GamsSolver::Custom("MYSOLVER".into()));
        assert_eq!(solve_type(Some(custom)).unwrap(), "DNLP", "unknown solvers are not validated");
    }

    #[test]
    fn the_profile_rejects_model_types_the_selected_solver_lacks() {
        use crate::GamsSolver;
        use crate::solver_options::{GamsCplexOptions, GamsIpoptOptions, GamsSolverConfig};
        use oximo_solver::Solver;

        let nlp = Model::untyped("nlp");
        variable!(nlp, 0.1 <= x <= 2.0);
        objective!(nlp, Min, x.exp());
        let nonsmooth = Model::untyped("dnlp");
        variable!(nonsmooth, -1.0 <= y <= 2.0);
        objective!(nonsmooth, Min, y.abs());
        let integer = Model::untyped("mip");
        variable!(integer, 0.0 <= z <= 3.0, Int);
        objective!(integer, Min, z);
        let accepts = |solver: GamsSolverConfig, model: &Model| {
            crate::Gams::default()
                .profile(&GamsOptions::default().solver(solver))
                .check_model(model)
                .is_supported()
        };
        let cplex = || GamsSolverConfig::Cplex(GamsCplexOptions::default());
        let ipopt = || GamsSolverConfig::Ipopt(GamsIpoptOptions::default());

        let report = crate::Gams::default()
            .profile(&GamsOptions::default().solver(cplex()))
            .check_model(&nlp)
            .to_string();
        assert!(report.contains("does not support NLP models"), "{report}");
        assert!(!accepts(cplex(), &nonsmooth), "CPLEX does not accept DNLP");
        assert!(accepts(ipopt(), &nlp));
        assert!(accepts(ipopt(), &nonsmooth), "IPOPT accepts DNLP");
        assert!(!accepts(ipopt(), &integer), "IPOPT does not accept MIP");
        for options in [
            GamsOptions::default(),
            GamsOptions::default().solver(GamsSolver::Custom("MYSOLVER".into())),
        ] {
            assert!(crate::Gams::default().profile(&options).check_model(&integer).is_supported());
        }
    }
}
