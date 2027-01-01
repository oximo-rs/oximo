//! Suffixes, dual seeds and complementarity from [`WriteOptions`].

use oximo_core::{AlgebraicConstraint, ConstraintId, ResolvedVariable, Sense};
use oximo_expr::VarId;
use rustc_hash::{FxHashMap, FxHashSet};

use super::analyze::Analysis;
use super::options::{SuffixTarget, SuffixValues, WriteOptions};
use super::permute::Permutation;
use crate::error::IoError;

/// Bit of the suffix kind word that marks real values (D. M. Gay, Table 14).
pub(crate) const REAL_SUFFIX: i32 = 4;

#[derive(Debug)]
pub(crate) struct Attachments<'a> {
    pub(crate) suffixes: Vec<Suffix<'a>>,
    pub(crate) duals: Vec<(u32, f64)>,
    pub(crate) complements: FxHashMap<usize, Complement>,
}

#[derive(Debug)]
pub(crate) struct Suffix<'a> {
    pub(crate) name: &'a str,
    pub(crate) kind: i32,
    pub(crate) entries: SuffixEntries,
}

#[derive(Debug)]
pub(crate) enum SuffixEntries {
    Int(Vec<(u32, i32)>),
    Real(Vec<(u32, f64)>),
}

/// The `5 k i` line of a constraint (D. M. Gay, Table 17).
#[derive(Copy, Clone, Debug)]
pub(crate) struct Complement {
    /// Finite bounds of the variable: `1` lower, `2` upper, `3` both.
    pub(crate) bounds: u8,
    pub(crate) variable: u32,
    pub(crate) shifted: bool,
    /// Constant of the body.
    pub(crate) constant: f64,
}

impl<'a> Attachments<'a> {
    pub(crate) fn resolve(
        opts: &'a WriteOptions,
        vars: &[ResolvedVariable],
        constraints: &[AlgebraicConstraint],
        analysis: &Analysis,
        perm: &Permutation,
    ) -> Result<Self, IoError> {
        for function in &opts.functions {
            check_name(&function.name).map_err(|message| {
                invalid("functions", format!("`{}`: {message}", function.name))
            })?;
        }

        let mut rows = Vec::new();
        if !(opts.dual_init.is_empty() && opts.suffixes.is_empty()) {
            rows = vec![0; constraints.len()];
            for (nl_index, &row) in perm.con_order.iter().enumerate() {
                rows[row] = u32::try_from(nl_index).expect("constraint count overflow");
            }
        }

        let positions =
            Positions { variables: &perm.var_index, rows, objective: analysis.obj.is_some() };

        let mut suffixes = Vec::with_capacity(opts.suffixes.len());
        let mut names = FxHashSet::default();
        for suffix in &opts.suffixes {
            let name = suffix.name.as_str();
            let error = |message| invalid("suffixes", format!("`{name}`: {message}"));
            check_name(name).map_err(error)?;
            let (kind, entries) = match &suffix.values {
                SuffixValues::Int(target) => {
                    let (kind, entries) = positions.entries(target).map_err(error)?;
                    (kind, SuffixEntries::Int(entries))
                }
                SuffixValues::Real(target) => {
                    let (kind, entries) = positions.entries(target).map_err(error)?;
                    (kind | REAL_SUFFIX, SuffixEntries::Real(entries))
                }
            };
            if !names.insert((name, kind & !REAL_SUFFIX)) {
                return Err(error("the name is used twice for the same target".into()));
            }

            suffixes.push(Suffix { name, kind, entries });
        }

        let duals = positions
            .constraints(&opts.dual_init)
            .map_err(|message| invalid("dual_init", message))?;

        let mut complements = FxHashMap::default();
        for &(row, variable) in &opts.complementarity {
            let error = |message| invalid("complementarity", message);
            let (Some(constraint), Some(resolved)) =
                (constraints.get(row.0 as usize), vars.get(variable.index()))
            else {
                return Err(error(format!("{row:?} or {variable:?} is not in the model")));
            };

            let constant = analysis.cons[row.0 as usize].linear.constant;
            let complement =
                complement(constraint, resolved, positions.variables[variable.index()], constant)
                    .map_err(error)?;
            if complements.insert(row.0 as usize, complement).is_some() {
                return Err(error(format!("constraint `{}` is listed twice", constraint.name)));
            }
        }

        let complements =
            complements.into_iter().filter_map(|(row, value)| Some((row, value?))).collect();

        Ok(Self { suffixes, duals, complements })
    }

    /// Complementarity counts of header line 3.
    pub(crate) fn complement_counts(&self, analysis: &Analysis) -> [usize; 4] {
        let mut counts = [0; 4];
        for (&row, complement) in &self.complements {
            counts[usize::from(analysis.cons[row].is_nonlinear())] += 1;
            counts[2] += usize::from(complement.bounds == 3);
            counts[3] += usize::from(complement.shifted);
        }

        counts
    }
}

/// The line for `constraint` complementing `variable`, or `None` if the
/// variable is free and the pair is just an equality.
fn complement(
    constraint: &AlgebraicConstraint,
    variable: &ResolvedVariable,
    nl_index: u32,
    constant: f64,
) -> Result<Option<Complement>, String> {
    let (bounds, rhs) = match (
        variable.lb.is_finite(),
        variable.ub.is_finite(),
        constraint.as_single(),
        constraint.is_range(),
    ) {
        (true, false, Some((Sense::Ge, rhs)), _) => (1, rhs),
        (false, true, Some((Sense::Le, rhs)), _) => (2, rhs),
        (true, true, None, false) => (3, 0.0),
        (false, false, Some((Sense::Eq, _)), _) => return Ok(None),
        (lower, upper, ..) => {
            let needed = match (lower, upper) {
                (true, false) => "a lower bound only, so the constraint must be `body >= rhs`",
                (false, true) => "an upper bound only, so the constraint must be `body <= rhs`",
                (true, true) => "two bounds, so the constraint must have none",
                (false, false) => "no bounds, so the constraint must be an equality",
            };
            return Err(format!(
                "constraint `{}` cannot complement variable `{}`, which has {needed}",
                constraint.name, variable.name
            ));
        }
    };

    Ok(Some(Complement {
        bounds,
        variable: nl_index,
        shifted: bounds != 3 && variable.lb != 0.0,
        constant: constant - rhs,
    }))
}

/// Positions in the file of the model's entities.
struct Positions<'a> {
    variables: &'a [u32],
    rows: Vec<u32>,
    objective: bool,
}

impl Positions<'_> {
    /// The kind of entity (D. M. Gay, Table 14) and the entries of a suffix.
    fn entries<T: Copy>(&self, target: &SuffixTarget<T>) -> Result<(i32, Vec<(u32, T)>), String> {
        Ok(match target {
            SuffixTarget::Variables(values) => {
                let position = |id: VarId| self.variables.get(id.index()).copied();
                (0, translate(values, position)?)
            }
            SuffixTarget::Constraints(values) => (1, self.constraints(values)?),
            SuffixTarget::Objective(_) if !self.objective => {
                return Err("the model has no objective".into());
            }
            SuffixTarget::Objective(value) => (2, vec![(0, *value)]),
            SuffixTarget::Problem(value) => (3, vec![(0, *value)]),
        })
    }

    fn constraints<T: Copy>(&self, values: &[(ConstraintId, T)]) -> Result<Vec<(u32, T)>, String> {
        translate(values, |id| self.rows.get(id.0 as usize).copied())
    }
}

/// Replace the IDs by positions, in file order.
fn translate<I: Copy + std::fmt::Debug, T: Copy>(
    values: &[(I, T)],
    position: impl Fn(I) -> Option<u32>,
) -> Result<Vec<(u32, T)>, String> {
    let mut entries = values
        .iter()
        .map(|&(id, value)| {
            let index = position(id).ok_or_else(|| format!("{id:?} is not in the model"))?;
            Ok((index, id, value))
        })
        .collect::<Result<Vec<_>, String>>()?;
    entries.sort_by_key(|&(index, ..)| index);
    if let Some(pair) = entries.windows(2).find(|pair| pair[0].0 == pair[1].0) {
        return Err(format!("{:?} is listed twice", pair[0].1));
    }

    Ok(entries.into_iter().map(|(index, _, value)| (index, value)).collect())
}

/// Whitespace ends a name in the file.
fn check_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.contains(|c: char| c.is_whitespace() || c.is_control()) {
        return Err("the name is empty or contains whitespace".into());
    }

    Ok(())
}

fn invalid(option: &'static str, message: String) -> IoError {
    IoError::InvalidNlOption { option, message }
}
