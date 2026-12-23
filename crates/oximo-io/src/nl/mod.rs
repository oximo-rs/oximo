//! AMPL `.nl` file format writer.
//!
//! `.nl` is the de facto interchange format for nonlinear and mixed-integer
//! nonlinear models. Any ASL-linked solver (Ipopt, BARON, Couenne, Bonmin,
//! Knitro) reads it.
//!
//! Three entry points:
//! - [`write_nl`] / [`to_nl_string`]: default ASCII output with comments.
//! - [`write_nl_with`] / [`to_nl_string_with`]: caller controls
//!   format / precision / comments / NaN-Inf handling / F-S-V-d hooks via
//!   [`WriteOptions`].
//! - [`write_nl_files`]: write `<stub>.nl` plus optional `<stub>.row` and
//!   `<stub>.col` sidecar name files. Required by tools that look up
//!   user-readable names by index.
//!
//! References:
//! - D. M. Gay, "Writing .nl Files," Sandia National Laboratories, Albuquerque, NM, USA, Tech. Rep.
//!   SAND2005-7907P; 526059, Nov. 2005. \[Online]\. Available: <https://ampl.github.io/nlwrite.pdf>
//!   (accessed June 2, 2026).
//! - AMPL Optimization, Inc. "nl-writer2.cc," in mp, GitHub repository. \[Online]\.
//!   Available: <https://github.com/ampl/mp/blob/develop/nl-writer2/src/nl-writer2.cc>
//!   (accessed: June 2, 2026).
//! - AMPL Optimization, Inc. "Hooking Your Solver to AMPL," by David M. Gay. \[Online]\.
//!   Available: <https://ampl.com/wp-content/uploads/Hooking-Your-Solver-to-AMPL-by-David-M.-Gay.pdf>
//!   (accessed: June 3, 2026).

// TODO: Missing features:
// - Hollerith strings

mod analyze;
mod emit_expr;
mod header;
mod options;
mod permute;
mod reader;
mod segments;
mod writer;

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
pub use analyze::benchmark_support;

pub use options::{
    Complementarity, DefinedVar, ImportedFunction, NlFormat, SuffixData, SuffixFlavour, SuffixKind,
    WriteOptions,
};
pub use reader::{read_nl, read_nl_file};

use oximo_core::ModelCore;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::error::IoError;
use writer::Writer;

/// Write `model` to `out` using default options (ASCII, comments on,
/// shortest-round-trip numbers, error on NaN/Inf).
///
/// # Errors
///
/// Returns [`IoError`] on missing objective, unsupported nodes, or I/O failure.
pub fn write_nl<W: Write>(model: &ModelCore, out: &mut W) -> Result<(), IoError> {
    write_nl_with(model, out, &WriteOptions::default())
}

/// Convenience: render the `.nl` file into a `String` using default options
/// (ASCII, so the result is always valid UTF-8).
///
/// # Errors
///
/// Returns [`IoError`] on missing objective, unsupported nodes, or I/O failure.
pub fn to_nl_string(model: &ModelCore) -> Result<String, IoError> {
    to_nl_string_with(model, &WriteOptions::default())
}

/// Write `model` to `out`, honouring `opts`.
///
/// A feasibility model (`objective!(m, Feasibility)`) declares zero objectives
/// in the header and writes no `O` segment.
///
/// # Errors
///
/// Returns [`IoError`] on an undeclared objective, unsupported nodes,
/// second-order cone constraints ([`IoError::Conic`]; the NL format has no
/// conic segment), or I/O failure.
pub fn write_nl_with<W: Write>(
    model: &ModelCore,
    out: &mut W,
    opts: &WriteOptions,
) -> Result<(), IoError> {
    if model.has_active_psd_constraints() {
        return Err(IoError::Conic);
    }
    if model.has_active_soc_constraints() {
        return Err(IoError::soc(model));
    }
    if model.has_active_sos_constraints() {
        return Err(IoError::UnsupportedNl {
            section: "SOS".into(),
            feature: "SOS constraints have no native NL segment".into(),
        });
    }
    if model.has_active_indicator_constraints() {
        return Err(IoError::UnsupportedNl {
            section: "INDICATORS".into(),
            feature: "indicator constraints have no native NL segment".into(),
        });
    }
    let vars = model.resolved_variables();
    let model_constraints = model.constraints();
    let constraints = model_constraints.algebraic();
    // A feasibility model writes a header with zero objectives and no `O`
    // segment; only a model that declared no direction at all is an error.
    model.ensure_objective_declared().map_err(|_| IoError::NoObjective)?;
    model.ensure_gdp_reformulated().map_err(|_| IoError::UnreformulatedGdp)?;
    let objective = model.objective().clone();

    let arena = model.arena();
    let analysis = analyze::Analysis::build(
        &arena,
        &vars,
        constraints,
        objective.as_ref(),
        opts.nonfinite_strings,
    )?;
    let perm = permute::Permutation::build(&vars, &analysis);
    let stats = header::Stats::build(&vars, constraints, &analysis, &perm, opts);

    let mut w = Writer::new(out, opts);
    header::write_header(&mut w, model, &stats, opts)?;
    segments::write_segments(
        &mut w,
        &arena,
        &vars,
        constraints,
        objective.as_ref(),
        &analysis,
        &perm,
        &stats,
        opts,
    )?;
    Ok(())
}

/// Convenience: render the `.nl` file into a `String`. ASCII output only.
///
/// # Errors
///
/// Returns [`IoError::BinaryToString`] when `opts.format` is
/// [`NlFormat::Binary`] (binary output is not UTF-8, so use [`write_nl_with`]
/// with a byte sink instead), or [`IoError`] on an undeclared objective,
/// unsupported nodes, or I/O failure.
pub fn to_nl_string_with(model: &ModelCore, opts: &WriteOptions) -> Result<String, IoError> {
    if opts.format == NlFormat::Binary {
        return Err(IoError::BinaryToString);
    }
    let mut buf = Vec::new();
    write_nl_with(model, &mut buf, opts)?;
    // ASCII output is always valid UTF-8
    // TODO: See if there is a better approach
    String::from_utf8(buf).map_err(|_| IoError::BinaryToString)
}

/// Write `<stub>.nl`, plus the `<stub>.row` (constraint names) and
/// `<stub>.col` (variable names) sidecars when `opts.aux_files` is set.
/// Variable/constraint names are written in NL (permuted) order, one per line,
/// matching the convention expected by AMPL.
///
/// The sidecars are always written alongside the `.nl` (same stub, `.row` /
/// `.col` extensions).
///
/// # Errors
///
/// Returns [`IoError`] on I/O failure or model-content errors.
pub fn write_nl_files(model: &ModelCore, stub: &Path, opts: &WriteOptions) -> Result<(), IoError> {
    model.ensure_gdp_reformulated().map_err(|_| IoError::UnreformulatedGdp)?;
    write_file(&stub.with_extension("nl"), |f| write_nl_with(model, f, opts))?;
    if opts.aux_files {
        write_aux_files(model, stub, opts.nonfinite_strings)?;
    }
    Ok(())
}

/// Create `path` and write it through a buffer, reporting errors from the final flush.
fn write_file(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<(), IoError>,
) -> Result<(), IoError> {
    let mut f = BufWriter::new(File::create(path)?);
    write(&mut f)?;
    f.flush()?;
    Ok(())
}

fn write_aux_files(model: &ModelCore, stub: &Path, nonfinite_strings: bool) -> Result<(), IoError> {
    let vars = model.resolved_variables();
    let model_constraints = model.constraints();
    let constraints = model_constraints.algebraic();
    model.ensure_objective_declared().map_err(|_| IoError::NoObjective)?;
    model.ensure_gdp_reformulated().map_err(|_| IoError::UnreformulatedGdp)?;
    let objective = model.objective().clone();

    let arena = model.arena();
    let analysis = analyze::Analysis::build(
        &arena,
        &vars,
        constraints,
        objective.as_ref(),
        nonfinite_strings,
    )?;
    let perm = permute::Permutation::build(&vars, &analysis);

    write_file(&stub.with_extension("row"), |f| {
        for &orig in &perm.con_order {
            writeln!(f, "{}", constraints[orig].name)?;
        }
        // AMPL `.row` includes objective names after constraint names.
        // oximo has at most one objective (for now), and none at all for a
        // feasibility model.
        if objective.is_some() {
            writeln!(f, "{}", model.name)?;
        }
        Ok(())
    })?;
    write_file(&stub.with_extension("col"), |f| {
        for &vid in &perm.var_order {
            writeln!(f, "{}", vars[vid.index()].name)?;
        }
        Ok(())
    })
}
