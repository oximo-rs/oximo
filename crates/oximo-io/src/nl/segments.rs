//! Emit the body segments of the `.nl` file in canonical ASL order (D. M. Gay,
//! Table 13): F, S, V, C, L, O, d, x, r, b, k, J, G. F / S / d are emitted
//! only when the caller provides data via `WriteOptions`, oximo's `Model`
//! carries no source for them. V segments define shared subexpressions.

use std::io::Write;

use oximo_core::{AlgebraicConstraint, Objective, ObjectiveSense, ResolvedVariable, Sense};
use oximo_expr::{AffineResidual, ExprArena, ExprId, VarId};
use rustc_hash::FxHashMap;

use super::analyze::{Analysis, Row};
use super::attachments::{Attachments, Complement, Suffix, SuffixEntries};
use super::emit_expr::{AffineDefinition, Emitter};
use super::options::{ArgumentCount, ImportedFunction, WriteOptions};
use super::permute::Permutation;
use super::sharing::Sharing;
use super::writer::Writer;
use crate::error::IoError;

#[expect(clippy::too_many_arguments)]
pub(crate) fn write_segments<W: Write>(
    w: &mut Writer<'_, W>,
    arena: &ExprArena,
    vars: &[ResolvedVariable],
    constraints: &[AlgebraicConstraint],
    objective: Option<&Objective>,
    analysis: &Analysis,
    perm: &Permutation,
    sharing: &Sharing,
    attachments: &Attachments<'_>,
    opts: &WriteOptions,
) -> Result<(), IoError> {
    let Attachments { suffixes, duals, complements } = attachments;
    write_f_segments(w, &opts.functions)?;
    write_s_segments(w, suffixes)?;
    let mut emitter = Emitter::new(arena, &perm.var_index, sharing);
    for id in sharing.common() {
        write_v_segment(w, sharing, id, 0, &mut emitter)?;
    }
    write_c_segments(w, perm, analysis, complements, sharing, &mut emitter)?;
    write_o_segment(w, perm, objective, analysis.obj.as_ref(), sharing, &mut emitter)?;
    write_d_segment(w, duals)?;
    write_x_segment(w, vars, perm)?;
    write_r_segment(w, constraints, perm, analysis, complements)?;
    write_b_segment(w, vars, perm)?;
    write_k_segment(w, vars, perm, analysis)?;
    write_j_segments(w, perm, analysis)?;
    write_g_segment(w, perm, analysis)?;
    Ok(())
}

fn write_f_segments<W: Write>(
    w: &mut Writer<'_, W>,
    functions: &[ImportedFunction],
) -> Result<(), IoError> {
    for (i, f) in functions.iter().enumerate() {
        let n_args = match f.n_args {
            ArgumentCount::Exact(n) => i64::from(n),
            ArgumentCount::AtLeast(n) => -i64::from(n) - 1,
        };
        let index = i64::try_from(i).expect("F index");
        w.seg_header(b'F', &[index, i64::from(f.allow_string_args), n_args], Some(&f.name))?;
    }
    Ok(())
}

fn write_s_segments<W: Write>(
    w: &mut Writer<'_, W>,
    suffixes: &[Suffix<'_>],
) -> Result<(), IoError> {
    for Suffix { name, kind, entries } in suffixes {
        let len = match entries {
            SuffixEntries::Int(values) => values.len(),
            SuffixEntries::Real(values) => values.len(),
        };
        if len == 0 {
            continue;
        }

        let len = i64::try_from(len).expect("S n");
        w.seg_header(b'S', &[i64::from(*kind), len], Some(name))?;
        match entries {
            SuffixEntries::Int(values) => {
                for &(index, value) in values {
                    w.int(i64::from(index))?;
                    w.sep()?;
                    w.int(i64::from(value))?;
                    w.eor()?;
                }
            }

            SuffixEntries::Real(values) => write_pairs(w, values)?,
        }
    }

    Ok(())
}

fn write_pairs<W: Write>(w: &mut Writer<'_, W>, values: &[(u32, f64)]) -> Result<(), IoError> {
    for &(index, value) in values {
        w.int(i64::from(index))?;
        w.sep()?;
        w.dbl(value)?;
        w.eor()?;
    }

    Ok(())
}

/// Define `id`. `owner` is `0` when several bodies use it, `m + 1` when only
/// row `m` does, and `n_con + 1` when only the objective does.
fn write_v_segment<W: Write>(
    w: &mut Writer<'_, W>,
    sharing: &Sharing,
    id: ExprId,
    owner: usize,
    emitter: &mut Emitter<'_, '_>,
) -> Result<(), IoError> {
    let index = i64::from(sharing.defined_index(id).expect("shared expression has an index"));
    let owner = i64::try_from(owner).expect("V owner");
    let Some(AffineDefinition { constant, terms }) = emitter.affine_definition(id)? else {
        w.seg_header(b'V', &[index, 0, owner], None)?;
        return emitter.body(w, id);
    };
    w.seg_header(b'V', &[index, i64::try_from(terms.len()).expect("V terms"), owner], None)?;
    write_pairs(w, &terms)?;

    w.num(constant)
}

fn write_c_segments<W: Write>(
    w: &mut Writer<'_, W>,
    perm: &Permutation,
    analysis: &Analysis,
    complements: &FxHashMap<usize, Complement>,
    sharing: &Sharing,
    emitter: &mut Emitter<'_, '_>,
) -> Result<(), IoError> {
    let mut definitions = sharing.row().iter().peekable();
    for (nl_idx, &orig_idx) in perm.con_order.iter().enumerate() {
        while let Some(&(_, id)) = definitions.next_if(|&&(row, _)| row as usize == nl_idx) {
            write_v_segment(w, sharing, id, nl_idx + 1, emitter)?;
        }
        w.seg_header(b'C', &[i64::try_from(nl_idx).expect("Cidx")], None)?;
        let constant = complements.get(&orig_idx).map_or(0.0, |complement| complement.constant);
        write_body(w, constant, &analysis.cons[orig_idx].residual, emitter)?;
    }

    assert!(definitions.next().is_none(), "every row definition is written before its row");
    Ok(())
}

/// Write the `O` segment.
/// Feasibility models declare zero objectives, so there is no `O` segment.
fn write_o_segment<W: Write>(
    w: &mut Writer<'_, W>,
    perm: &Permutation,
    objective: Option<&Objective>,
    obj: Option<&Row>,
    sharing: &Sharing,
    emitter: &mut Emitter<'_, '_>,
) -> Result<(), IoError> {
    let (Some(objective), Some(obj)) = (objective, obj) else {
        return Ok(());
    };
    for &id in sharing.objective() {
        write_v_segment(w, sharing, id, perm.con_order.len() + 1, emitter)?;
    }

    let sense_flag: i64 = match objective.sense {
        ObjectiveSense::Minimize => 0,
        ObjectiveSense::Maximize => 1,
    };
    w.seg_header(b'O', &[0, sense_flag], None)?;

    write_body(w, obj.linear.constant, &obj.residual, emitter)
}

/// Write a nonlinear body with the constant that has no other place.
fn write_body<W: Write>(
    w: &mut Writer<'_, W>,
    constant: f64,
    residual: &[AffineResidual],
    emitter: &mut Emitter<'_, '_>,
) -> Result<(), IoError> {
    if residual.is_empty() {
        return w.num(constant);
    }
    if constant != 0.0 {
        w.op(0)?;
        w.num(constant)?;
    }

    emitter.residual(w, residual)
}

fn write_x_segment<W: Write>(
    w: &mut Writer<'_, W>,
    vars: &[ResolvedVariable],
    perm: &Permutation,
) -> Result<(), IoError> {
    let count = vars.iter().filter(|v| v.initial.is_some()).count();
    if count == 0 {
        return Ok(());
    }
    w.seg_header(b'x', &[i64::try_from(count).expect("x n")], None)?;
    for &vid in &perm.var_order {
        let v = &vars[vid.index()];
        if let Some(val) = v.initial {
            let nl_idx = perm.var_index[vid.index()];
            w.int(i64::from(nl_idx))?;
            w.sep()?;
            w.dbl(val)?;
            w.eor()?;
        }
    }
    Ok(())
}

fn write_d_segment<W: Write>(w: &mut Writer<'_, W>, duals: &[(u32, f64)]) -> Result<(), IoError> {
    if duals.is_empty() {
        return Ok(());
    }
    w.seg_header(b'd', &[i64::try_from(duals.len()).expect("d n")], None)?;
    write_pairs(w, duals)
}

/// `r` segment (D. M. Gay, Table 17).
fn write_r_segment<W: Write>(
    w: &mut Writer<'_, W>,
    constraints: &[AlgebraicConstraint],
    perm: &Permutation,
    analysis: &Analysis,
    complements: &FxHashMap<usize, Complement>,
) -> Result<(), IoError> {
    w.seg_header(b'r', &[], None)?;
    for &orig_idx in &perm.con_order {
        if let Some(complement) = complements.get(&orig_idx) {
            w.bound_type(5)?;
            w.sep()?;
            w.int(i64::from(complement.bounds))?;
            w.sep()?;
            w.int(i64::from(complement.variable) + 1)?;
            w.eor()?;
            continue;
        }
        let c = &constraints[orig_idx];
        let lin_const = analysis.cons[orig_idx].linear.constant;
        // `r`-segment line types (D. M. Gay, Table 17): 0 = `lo <= body <= hi`
        // (range, two values), 1 = upper, 2 = lower, 3 = free, 4 = equality.
        match c.as_single() {
            Some((Sense::Le, rhs)) => {
                w.bound_type(1)?;
                w.sep()?;
                w.dbl(rhs - lin_const)?;
                w.eor()?;
            }
            Some((Sense::Ge, rhs)) => {
                w.bound_type(2)?;
                w.sep()?;
                w.dbl(rhs - lin_const)?;
                w.eor()?;
            }
            Some((Sense::Eq, rhs)) => {
                w.bound_type(4)?;
                w.sep()?;
                w.dbl(rhs - lin_const)?;
                w.eor()?;
            }
            None if c.is_range() => {
                w.bound_type(0)?;
                w.sep()?;
                w.dbl(c.lower - lin_const)?;
                w.sep()?;
                w.dbl(c.upper - lin_const)?;
                w.eor()?;
            }
            None => {
                w.bound_type(3)?;
                w.eor()?;
            }
        }
    }
    Ok(())
}

/// `b` segment (D. M. Gay, Table 17)
fn write_b_segment<W: Write>(
    w: &mut Writer<'_, W>,
    vars: &[ResolvedVariable],
    perm: &Permutation,
) -> Result<(), IoError> {
    w.seg_header(b'b', &[], None)?;
    for &vid in &perm.var_order {
        let v = &vars[vid.index()];
        let lb = v.lb;
        let ub = v.ub;
        let lo_inf = lb == f64::NEG_INFINITY;
        let hi_inf = ub == f64::INFINITY;
        if lb.is_finite() && ub.is_finite() && (lb - ub).abs() == 0.0 {
            w.bound_type(4)?;
            w.sep()?;
            w.dbl(lb)?;
            w.eor()?;
        } else {
            match (lo_inf, hi_inf) {
                (true, true) => {
                    w.bound_type(3)?;
                    w.eor()?;
                }
                (true, false) => {
                    w.bound_type(1)?;
                    w.sep()?;
                    w.dbl(ub)?;
                    w.eor()?;
                }
                (false, true) => {
                    w.bound_type(2)?;
                    w.sep()?;
                    w.dbl(lb)?;
                    w.eor()?;
                }
                (false, false) => {
                    w.bound_type(0)?;
                    w.sep()?;
                    w.dbl(lb)?;
                    w.sep()?;
                    w.dbl(ub)?;
                    w.eor()?;
                }
            }
        }
    }
    Ok(())
}

/// Fill `entries` with the row's J coefficients in NL-index order.
fn row_entries(
    row: &Row,
    row_vars: &[VarId],
    var_index: &[u32],
    coefs: &mut [f64],
    entries: &mut Vec<(u32, f64)>,
) {
    for &(v, coef) in row.linear.coeffs.iter() {
        coefs[v.index()] = coef;
    }
    entries.clear();
    entries.extend(
        row_vars.iter().map(|v| (var_index[v.index()], std::mem::take(&mut coefs[v.index()]))),
    );
    entries.sort_unstable_by_key(|(col, _)| *col);
}

fn write_k_segment<W: Write>(
    w: &mut Writer<'_, W>,
    vars: &[ResolvedVariable],
    perm: &Permutation,
    analysis: &Analysis,
) -> Result<(), IoError> {
    let n_var = vars.len();
    if n_var == 0 {
        return Ok(());
    }
    let mut col_counts = vec![0usize; n_var];
    for row_vars in analysis.constraint_vars_iter() {
        for v in row_vars {
            let nl_col = perm.var_index[v.index()] as usize;
            col_counts[nl_col] += 1;
        }
    }
    w.seg_header(b'k', &[i64::try_from(n_var - 1).expect("k n")], None)?;
    let mut acc = 0usize;
    for count in col_counts.iter().take(n_var - 1) {
        acc += count;
        w.int(i64::try_from(acc).expect("k acc"))?;
        w.eor()?;
    }
    Ok(())
}

fn write_j_segments<W: Write>(
    w: &mut Writer<'_, W>,
    perm: &Permutation,
    analysis: &Analysis,
) -> Result<(), IoError> {
    let mut coefs = vec![0.0; perm.var_index.len()];
    let mut entries = Vec::new();
    for (nl_idx, &orig_idx) in perm.con_order.iter().enumerate() {
        let row_vars = analysis.constraint_vars(orig_idx);
        if row_vars.is_empty() {
            continue;
        }
        row_entries(&analysis.cons[orig_idx], row_vars, &perm.var_index, &mut coefs, &mut entries);
        w.seg_header(
            b'J',
            &[i64::try_from(nl_idx).expect("J idx"), i64::try_from(entries.len()).expect("J nz")],
            None,
        )?;
        for &(col, coef) in &entries {
            w.int(i64::from(col))?;
            w.sep()?;
            w.dbl(coef)?;
            w.eor()?;
        }
    }
    Ok(())
}

fn write_g_segment<W: Write>(
    w: &mut Writer<'_, W>,
    perm: &Permutation,
    analysis: &Analysis,
) -> Result<(), IoError> {
    let Some(obj) = analysis.obj.as_ref().filter(|_| !analysis.obj_vars.is_empty()) else {
        return Ok(());
    };
    let mut coefs = vec![0.0; perm.var_index.len()];
    let mut entries = Vec::new();
    row_entries(obj, &analysis.obj_vars, &perm.var_index, &mut coefs, &mut entries);
    w.seg_header(b'G', &[0, i64::try_from(entries.len()).expect("G nz")], None)?;
    for (col, coef) in entries {
        w.int(i64::from(col))?;
        w.sep()?;
        w.dbl(coef)?;
        w.eor()?;
    }
    Ok(())
}
