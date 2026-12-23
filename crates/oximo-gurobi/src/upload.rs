//! Native row buffers built off the Gurobi thread and uploaded in batches.
//!
//! Gurobi's C API is serial, so parallelism is focused on preparing plain
//! native buffers by using CSR-formatted rows with native column indices,
//! NUL-terminated names, and owned quadratic, nonlinear or general-constraint payloads.

use std::ffi::{CStr, CString};
use std::fmt::Write as _;

use gurobi_rs::{Constr, ConstrSense, GenConstr, NLConstr, QConstr, Var};
use oximo_core::Sense;
use oximo_solver::SolverError;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::translate::map_gurobi_err;

/// How expensive one item of a row family is to build off-thread.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Weight {
    /// Affine rows, cheap to build.
    Light,
    /// Quadratic extraction, nonlinear lowering and cone planning.
    Heavy,
}

impl Weight {
    /// Item count from which the family is built on the Rayon pool.
    pub(crate) const fn threshold(self) -> usize {
        match self {
            Self::Light => 1_024,
            Self::Heavy => 256,
        }
    }

    /// Smallest chunk worth handing to a worker.
    const fn min_chunk(self) -> usize {
        match self {
            Self::Light => 256,
            Self::Heavy => 32,
        }
    }
}

/// Whether, and how finely, a row family is split across the Rayon pool.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Split {
    parallel: bool,
    min_chunk: usize,
}

impl Split {
    pub(crate) const SERIAL: Self = Self { parallel: false, min_chunk: usize::MAX };

    /// Parallel with chunks of at least `min_chunk` items.
    #[cfg(test)]
    pub(crate) const fn chunks_of(min_chunk: usize) -> Self {
        Self { parallel: true, min_chunk }
    }

    /// Split `items` items of `weight`.
    /// `force` overrides the automatic choice.
    pub(crate) fn new(weight: Weight, items: usize, force: Option<bool>) -> Self {
        let parallel = force
            .unwrap_or_else(|| items >= weight.threshold() && rayon::current_num_threads() > 1);

        Self { parallel, min_chunk: weight.min_chunk() }
    }

    /// Chunk length giving each worker a few chunks to balance uneven rows.
    fn chunk_len(self, items: usize) -> usize {
        (items / (4 * rayon::current_num_threads())).max(self.min_chunk)
    }
}

/// Applies f to order-preserving chunks of items, using a single chunk
/// in serial mode or multiple chunks on the Rayon thread pool otherwise.
///
/// Returns the first error in item order to ensure deterministic error reporting.
pub(crate) fn chunked<T, R, F>(items: &[T], split: Split, f: F) -> Result<Vec<R>, SolverError>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &[T]) -> Result<R, SolverError> + Sync,
{
    if !split.parallel || items.is_empty() {
        return Ok(vec![f(0, items)?]);
    }
    let len = split.chunk_len(items.len());
    let failed = FirstFailure::default();
    let results: Vec<_> = items
        .par_chunks(len)
        .enumerate()
        .map(|(i, chunk)| failed.run(i, || f(i * len, chunk)))
        .collect();

    collect_in_order(results)
}

/// [`chunked`] over mutable items, so chunks can move data out of them.
pub(crate) fn chunked_mut<T, R, F>(
    items: &mut [T],
    split: Split,
    f: F,
) -> Result<Vec<R>, SolverError>
where
    T: Send,
    R: Send,
    F: Fn(usize, &mut [T]) -> Result<R, SolverError> + Sync,
{
    if !split.parallel || items.is_empty() {
        return Ok(vec![f(0, items)?]);
    }
    let len = split.chunk_len(items.len());
    let failed = FirstFailure::default();
    let results: Vec<_> = items
        .par_chunks_mut(len)
        .enumerate()
        .map(|(i, chunk)| failed.run(i, || f(i * len, chunk)))
        .collect();
    collect_in_order(results)
}

/// The lowest failed chunk so far, so later chunks can skip their work.
struct FirstFailure(AtomicUsize);

impl Default for FirstFailure {
    fn default() -> Self {
        Self(AtomicUsize::new(usize::MAX))
    }
}

impl FirstFailure {
    /// Run chunk `i` unless an earlier chunk has already failed.
    fn run<R>(
        &self,
        i: usize,
        f: impl FnOnce() -> Result<R, SolverError>,
    ) -> Option<Result<R, SolverError>> {
        if i > self.0.load(Ordering::Relaxed) {
            return None;
        }
        let result = f();
        if result.is_err() {
            self.0.fetch_min(i, Ordering::Relaxed);
        }
        Some(result)
    }
}

/// Chunk results in order, or the first error in item order.
fn collect_in_order<R>(
    results: Vec<Option<Result<R, SolverError>>>,
) -> Result<Vec<R>, SolverError> {
    results
        .into_iter()
        .map(|result| result.expect("a skipped chunk follows a failed one"))
        .collect()
}

/// A buffer built per chunk and concatenated in item order.
pub(crate) trait Batch: Default + Send {
    /// Append `other` after `self`, preserving row order.
    fn append(&mut self, other: Self) -> Result<(), SolverError>;
}

impl<T: Send> Batch for Vec<T> {
    fn append(&mut self, other: Self) -> Result<(), SolverError> {
        self.extend(other);
        Ok(())
    }
}

impl<A: Batch, B: Batch> Batch for (A, B) {
    fn append(&mut self, other: Self) -> Result<(), SolverError> {
        self.0.append(other.0)?;
        self.1.append(other.1)
    }
}

/// Concatenate per-chunk batches in order.
pub(crate) fn concat<B: Batch>(chunks: Vec<B>) -> Result<B, SolverError> {
    let mut chunks = chunks.into_iter();
    let mut all = chunks.next().unwrap_or_default();
    for chunk in chunks {
        all.append(chunk)?;
    }

    Ok(all)
}

/// Build one batch from `items` in order, in chunks as `split` decides.
/// `row` gets each item's position in `items`.
pub(crate) fn build_batch<T, B, F>(items: &[T], split: Split, row: F) -> Result<B, SolverError>
where
    T: Sync,
    B: Batch,
    F: Fn(&mut B, usize, &T) -> Result<(), SolverError> + Sync,
{
    concat(chunked(items, split, |start, chunk| {
        let mut batch = B::default();
        for (offset, item) in chunk.iter().enumerate() {
            row(&mut batch, start + offset, item)?;
        }

        Ok(batch)
    })?)
}

#[cfg(test)]
pub(crate) fn cname(name: &str) -> Result<CString, SolverError> {
    CString::new(name).map_err(|_| nul_error(name))
}

/// A native name, written straight into a name buffer.
pub(crate) trait Name {
    fn write_to(&self, out: &mut String);
}

impl Name for &str {
    fn write_to(&self, out: &mut String) {
        out.push_str(self);
    }
}

impl Name for std::fmt::Arguments<'_> {
    fn write_to(&self, out: &mut String) {
        out.write_fmt(*self).expect("writing to a String cannot fail");
    }
}

/// Rejection of a native name with an interior NUL.
fn nul_error(name: &str) -> SolverError {
    SolverError::Backend(format!("Gurobi: name {name:?} contains a nul byte"))
}

/// `name` as a C string.
pub(crate) fn cname_of(name: impl Name) -> Result<CString, SolverError> {
    let mut text = String::new();
    name.write_to(&mut text);
    CString::new(text).map_err(|error| nul_error(&String::from_utf8_lossy(&error.into_vec())))
}

/// NUL-terminated names stored back to back in one buffer.
#[derive(Debug, Default)]
pub(crate) struct Names {
    bytes: String,
    ends: Vec<usize>,
}

impl Names {
    pub(crate) fn len(&self) -> usize {
        self.ends.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Append `name`, rejecting an interior NUL.
    pub(crate) fn push(&mut self, name: impl Name) -> Result<(), SolverError> {
        let start = self.bytes.len();
        name.write_to(&mut self.bytes);
        if self.bytes[start..].contains('\0') {
            let name = self.bytes.split_off(start);
            return Err(nul_error(&name));
        }
        self.bytes.push('\0');
        self.ends.push(self.bytes.len());

        Ok(())
    }

    /// Name `i`.
    pub(crate) fn get(&self, i: usize) -> &CStr {
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        CStr::from_bytes_with_nul(&self.bytes.as_bytes()[start..self.ends[i]])
            .expect("names hold no interior nul")
    }

    /// Every name, in order, for a batch upload.
    pub(crate) fn refs(&self) -> Vec<&CStr> {
        (0..self.len()).map(|i| self.get(i)).collect()
    }

    pub(crate) fn reserve(&mut self, names: usize, bytes: usize) {
        self.ends.reserve(names);
        self.bytes.reserve(bytes);
    }
}

impl Batch for Names {
    fn append(&mut self, other: Self) -> Result<(), SolverError> {
        let base = self.bytes.len();
        self.bytes.push_str(&other.bytes);
        self.ends.extend(other.ends.iter().map(|&end| end + base));
        Ok(())
    }
}

pub(crate) fn native_sense(sense: Sense) -> ConstrSense {
    match sense {
        Sense::Le => ConstrSense::Less,
        Sense::Ge => ConstrSense::Greater,
        Sense::Eq => ConstrSense::Equal,
    }
}

/// Returns the native column index corresponding to a model variable.
pub(crate) fn model_column(index: usize) -> Result<i32, SolverError> {
    i32::try_from(index)
        .map_err(|_| SolverError::Backend("variable index exceeds Gurobi's i32 range".into()))
}

fn offset(len: usize) -> Result<i32, SolverError> {
    i32::try_from(len)
        .map_err(|_| SolverError::Backend("row nonzeros exceed Gurobi's i32 range".into()))
}

/// Sort `(key, value)` pairs, sum repeated keys and drop zero entries.
pub(crate) fn merge_terms<K: Ord + Copy>(terms: &mut Vec<(K, f64)>) {
    if terms.windows(2).all(|pair| pair[0].0 < pair[1].0) && terms.iter().all(|t| t.1 != 0.0) {
        return;
    }

    terms.sort_by_key(|&(key, _)| key);
    terms.dedup_by(|next, kept| {
        let same = next.0 == kept.0;
        if same {
            kept.1 += next.1;
        }
        same
    });

    terms.retain(|&(_, value)| value != 0.0);
}

/// Merge `terms` in `scratch` and return them sorted, unique and nonzero.
fn merged<K: Ord + Copy>(
    scratch: &mut Vec<(K, f64)>,
    terms: impl IntoIterator<Item = (K, f64)>,
) -> &[(K, f64)] {
    scratch.clear();
    scratch.extend(terms);
    merge_terms(scratch);
    scratch
}

/// Named sparse rows in CSR form.
#[derive(Default)]
struct Csr {
    beg: Vec<i32>,
    ind: Vec<i32>,
    val: Vec<f64>,
    names: Names,
    scratch: Vec<(i32, f64)>,
}

impl Csr {
    fn push(
        &mut self,
        name: impl Name,
        terms: impl IntoIterator<Item = (i32, f64)>,
    ) -> Result<(), SolverError> {
        let start = offset(self.ind.len())?;
        self.names.push(name)?;
        self.beg.push(start);
        for &(column, value) in merged(&mut self.scratch, terms) {
            self.ind.push(column);
            self.val.push(value);
        }

        Ok(())
    }

    fn reserve(&mut self, rows: usize, nonzeros: usize, name_bytes: usize) {
        self.beg.reserve(rows);
        self.ind.reserve(nonzeros);
        self.val.reserve(nonzeros);
        self.names.reserve(rows, name_bytes);
    }

    fn append(&mut self, other: Self) -> Result<(), SolverError> {
        let base = offset(self.ind.len())?;
        offset(self.ind.len() + other.ind.len())?;
        self.beg.extend(other.beg.iter().map(|&start| start + base));
        self.ind.extend(other.ind);
        self.val.extend(other.val);
        self.names.append(other.names)?;

        Ok(())
    }
}

/// Single-sided linear rows `terms sense rhs`.
#[derive(Default)]
pub(crate) struct LinearRows {
    csr: Csr,
    sense: Vec<ConstrSense>,
    rhs: Vec<f64>,
}

impl LinearRows {
    pub(crate) fn len(&self) -> usize {
        self.csr.names.len()
    }

    /// Append `terms sense rhs`, summing repeated columns.
    pub(crate) fn push(
        &mut self,
        name: impl Name,
        terms: impl IntoIterator<Item = (i32, f64)>,
        sense: ConstrSense,
        rhs: f64,
    ) -> Result<(), SolverError> {
        self.csr.push(name, terms)?;
        self.sense.push(sense);
        self.rhs.push(rhs);
        Ok(())
    }

    /// Reserve room for `rows` more rows with `nonzeros` terms and
    /// `name_bytes` bytes of names.
    pub(crate) fn reserve(&mut self, rows: usize, nonzeros: usize, name_bytes: usize) {
        self.csr.reserve(rows, nonzeros, name_bytes);
        self.sense.reserve(rows);
        self.rhs.reserve(rows);
    }

    /// Upload every row with one native call.
    pub(crate) fn upload(&self, model: &mut gurobi_rs::Model) -> Result<Vec<Constr>, SolverError> {
        if self.len() == 0 {
            return Ok(Vec::new());
        }

        let Csr { beg, ind, val, names, .. } = &self.csr;
        model
            .add_constrs_csr(beg, ind, val, &self.sense, &self.rhs, &names.refs())
            .map_err(map_gurobi_err)
    }
}

impl Batch for LinearRows {
    fn append(&mut self, other: Self) -> Result<(), SolverError> {
        self.csr.append(other.csr)?;
        self.sense.extend(other.sense);
        self.rhs.extend(other.rhs);

        Ok(())
    }
}

/// Linear range rows `lower <= terms <= upper`.
#[derive(Default)]
pub(crate) struct RangeRows {
    csr: Csr,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl RangeRows {
    /// Reserve room like [`LinearRows::reserve`].
    pub(crate) fn reserve(&mut self, rows: usize, nonzeros: usize, name_bytes: usize) {
        self.csr.reserve(rows, nonzeros, name_bytes);
        self.lower.reserve(rows);
        self.upper.reserve(rows);
    }

    /// Append `lower <= terms <= upper`, summing repeated cols.
    pub(crate) fn push(
        &mut self,
        name: impl Name,
        terms: impl IntoIterator<Item = (i32, f64)>,
        lower: f64,
        upper: f64,
    ) -> Result<(), SolverError> {
        self.csr.push(name, terms)?;
        self.lower.push(lower);
        self.upper.push(upper);

        Ok(())
    }

    /// Upload every range with one native call
    ///
    /// Returns slacks and rows.
    pub(crate) fn upload(
        &self,
        model: &mut gurobi_rs::Model,
    ) -> Result<(Vec<Var>, Vec<Constr>), SolverError> {
        if self.csr.names.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let Csr { beg, ind, val, names, .. } = &self.csr;
        model
            .add_ranges_csr(beg, ind, val, &self.lower, &self.upper, &names.refs())
            .map_err(map_gurobi_err)
    }
}

impl Batch for RangeRows {
    fn append(&mut self, other: Self) -> Result<(), SolverError> {
        self.csr.append(other.csr)?;
        self.lower.extend(other.lower);
        self.upper.extend(other.upper);
        Ok(())
    }
}

/// Quadratic rows with merged native indices, stored as flat arrays.
#[derive(Default)]
pub(crate) struct QuadRows {
    lbeg: Vec<usize>,
    lind: Vec<i32>,
    lval: Vec<f64>,
    qbeg: Vec<usize>,
    qrow: Vec<i32>,
    qcol: Vec<i32>,
    qval: Vec<f64>,
    sense: Vec<ConstrSense>,
    rhs: Vec<f64>,
    names: Names,
    lscratch: Vec<(i32, f64)>,
    qscratch: Vec<((i32, i32), f64)>,
}

impl QuadRows {
    pub(crate) fn len(&self) -> usize {
        self.names.len()
    }

    /// Append `linear + quadratic sense rhs`, summing repeated entries.
    pub(crate) fn push(
        &mut self,
        name: impl Name,
        linear: impl IntoIterator<Item = (i32, f64)>,
        quadratic: impl IntoIterator<Item = (i32, i32, f64)>,
        sense: ConstrSense,
        rhs: f64,
    ) -> Result<(), SolverError> {
        self.names.push(name)?;
        self.lbeg.push(self.lind.len());
        for &(column, value) in merged(&mut self.lscratch, linear) {
            self.lind.push(column);
            self.lval.push(value);
        }

        self.qbeg.push(self.qval.len());
        let quadratic = quadratic.into_iter().map(|(row, column, value)| ((row, column), value));
        for &((row, column), value) in merged(&mut self.qscratch, quadratic) {
            self.qrow.push(row);
            self.qcol.push(column);
            self.qval.push(value);
        }

        self.sense.push(sense);
        self.rhs.push(rhs);
        Ok(())
    }

    /// Upload every row in order.
    pub(crate) fn upload(&self, model: &mut gurobi_rs::Model) -> Result<Vec<QConstr>, SolverError> {
        (0..self.len())
            .map(|i| {
                let l = self.lbeg[i]..self.lbeg.get(i + 1).copied().unwrap_or(self.lind.len());
                let q = self.qbeg[i]..self.qbeg.get(i + 1).copied().unwrap_or(self.qval.len());
                model
                    .add_qconstr_raw(
                        self.names.get(i),
                        &self.lind[l.clone()],
                        &self.lval[l],
                        &self.qrow[q.clone()],
                        &self.qcol[q.clone()],
                        &self.qval[q],
                        self.sense[i],
                        self.rhs[i],
                    )
                    .map_err(map_gurobi_err)
            })
            .collect()
    }
}

impl Batch for QuadRows {
    fn append(&mut self, other: Self) -> Result<(), SolverError> {
        let (lbase, qbase) = (self.lind.len(), self.qval.len());
        self.lbeg.extend(other.lbeg.iter().map(|&start| start + lbase));
        self.qbeg.extend(other.qbeg.iter().map(|&start| start + qbase));
        self.lind.extend(other.lind);
        self.lval.extend(other.lval);
        self.qrow.extend(other.qrow);
        self.qcol.extend(other.qcol);
        self.qval.extend(other.qval);
        self.sense.extend(other.sense);
        self.rhs.extend(other.rhs);
        self.names.append(other.names)
    }
}

/// Add continuous columns with one native call, skipping it when empty.
pub(crate) fn add_columns(
    model: &mut gurobi_rs::Model,
    lb: &[f64],
    ub: &[f64],
    names: &Names,
) -> Result<Vec<Var>, SolverError> {
    if names.is_empty() {
        return Ok(Vec::new());
    }

    let vtype = vec![gurobi_rs::VarType::Continuous; names.len()];
    model.add_vars_raw(&[], lb, ub, &vtype, &names.refs()).map_err(map_gurobi_err)
}

/// One native general constraint with native column indices.
pub(crate) enum GeneralRow {
    Abs { name: CString, result: i32, argument: i32 },
    Extremum { name: CString, result: i32, arguments: Vec<i32>, is_min: bool },
}

impl GeneralRow {
    pub(crate) fn upload(&self, model: &mut gurobi_rs::Model) -> Result<GenConstr, SolverError> {
        match self {
            Self::Abs { name, result, argument } => {
                model.add_genconstr_abs_raw(name, *result, *argument)
            }
            Self::Extremum { name, result, arguments, is_min: true } => {
                model.add_genconstr_min_raw(name, *result, arguments, gurobi_rs::INFINITY)
            }
            Self::Extremum { name, result, arguments, is_min: false } => {
                model.add_genconstr_max_raw(name, *result, arguments, -gurobi_rs::INFINITY)
            }
        }
        .map_err(map_gurobi_err)
    }
}

/// An expression tree in Gurobi's preorder arrays, with native column indices
/// in the `data` of its `Variable` nodes.
pub(crate) struct NativeTree {
    pub opcode: Vec<i32>,
    pub data: Vec<f64>,
    pub parent: Vec<i32>,
}

/// One native nonlinear constraint `tree sense rhs`.
pub(crate) struct NlRow {
    pub name: CString,
    pub tree: NativeTree,
    pub sense: ConstrSense,
    pub rhs: f64,
}

impl NlRow {
    pub(crate) fn upload(&self, model: &mut gurobi_rs::Model) -> Result<NLConstr, SolverError> {
        let NativeTree { opcode, data, parent } = &self.tree;
        model
            .add_nlconstr_raw(&self.name, opcode, data, parent, self.sense, self.rhs)
            .map_err(map_gurobi_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_merge_repeated_columns_and_concatenate_in_order() {
        let items: Vec<usize> = (0..1_000).collect();
        let build = |parallel| {
            let split = Split::new(Weight::Light, items.len(), Some(parallel));
            build_batch(&items, split, |rows: &mut LinearRows, _, &i| {
                let i32_i = i32::try_from(i).unwrap();
                rows.push(
                    format_args!("r{i}"),
                    [(i32_i % 7 + 1, 1.0), (0, 2.0), (i32_i % 7 + 1, 3.0)],
                    ConstrSense::Less,
                    f64::from(i32_i),
                )
            })
            .unwrap()
        };

        let (serial, parallel) = (build(false), build(true));
        assert_eq!(serial.csr.beg, parallel.csr.beg);
        assert_eq!(serial.csr.ind, parallel.csr.ind);
        assert_eq!(serial.csr.val, parallel.csr.val);
        assert_eq!(serial.rhs, parallel.rhs);
        assert_eq!(serial.csr.names.refs(), parallel.csr.names.refs());
        assert_eq!(serial.csr.names.get(999), c"r999");
        assert_eq!(&serial.csr.ind[..2], &[0, 1]);
        assert_eq!(&serial.csr.val[..2], &[2.0, 4.0]);
        assert_eq!(serial.csr.beg[999], 2 * 999);
    }

    #[test]
    fn quadratic_batches_merge_rows_and_keep_offsets() {
        let mut first = QuadRows::default();
        first
            .push("a", [(2, 1.0), (0, 1.0), (2, 1.0)], [(1, 1, 2.0)], ConstrSense::Less, 1.0)
            .unwrap();
        let mut second = QuadRows::default();
        second
            .push("b", [(1, 3.0)], [(0, 1, 1.0), (0, 0, 1.0), (0, 1, 1.0)], ConstrSense::Equal, 0.0)
            .unwrap();
        first.append(second).unwrap();
        assert_eq!(first.len(), 2);
        assert_eq!(
            (first.lbeg.as_slice(), first.lind.as_slice()),
            ([0, 2].as_slice(), [0, 2, 1].as_slice())
        );
        assert_eq!(first.lval, [1.0, 2.0, 3.0]);
        assert_eq!(first.qbeg, [0, 1]);
        assert_eq!(
            (first.qrow.as_slice(), first.qcol.as_slice()),
            ([1, 0, 0].as_slice(), [1, 0, 1].as_slice())
        );
        assert_eq!(first.qval, [2.0, 1.0, 2.0]);
    }

    #[test]
    fn merges_keep_sorted_unique_nonzero_entries() {
        let mut linear = vec![(3, 1.0), (1, 2.0), (3, 4.0), (2, 1.0), (2, -1.0), (4, 0.0)];
        merge_terms(&mut linear);
        assert_eq!(linear, [(1, 2.0), (3, 5.0)]);

        let mut quadratic =
            vec![((1, 2), 1.0), ((0, 0), 2.0), ((1, 2), 3.0), ((2, 1), 1.0), ((0, 1), 0.0)];
        merge_terms(&mut quadratic);
        assert_eq!(quadratic, [((0, 0), 2.0), ((1, 2), 4.0), ((2, 1), 1.0)]);

        let mut ordered = vec![(0, 1.0), (5, 0.0)];
        merge_terms(&mut ordered);
        assert_eq!(ordered, [(0, 1.0)]);
    }

    #[test]
    fn names_reject_interior_nul_and_keep_earlier_names() {
        let mut names = Names::default();
        names.push("first").unwrap();
        let error = names.push(format_args!("bad{}name", '\0')).unwrap_err();
        assert_eq!(error.to_string(), cname("bad\0name").unwrap_err().to_string());
        names.push(format_args!("x{}", 7)).unwrap();
        assert_eq!(names.refs(), [c"first", c"x7"]);

        let mut more = Names::default();
        more.push("").unwrap();
        names.append(more).unwrap();
        assert_eq!(names.get(2), c"");
    }

    #[test]
    fn parallel_chunks_report_the_first_error_in_item_order() {
        let items: Vec<usize> = (0..4_096).collect();
        for failing in [[3_000, 100], [17, 4_000], [4_095, 4_094]] {
            let result = chunked(&items, Split::chunks_of(32), |_, chunk| {
                match chunk.iter().find(|item| failing.contains(item)) {
                    Some(item) => Err(SolverError::Backend(item.to_string())),
                    None => Ok(chunk.len()),
                }
            });
            let first = failing.iter().min().unwrap().to_string();
            assert!(matches!(result, Err(SolverError::Backend(item)) if item == first));
        }
        let lens = chunked(&items, Split::chunks_of(32), |_, chunk| Ok(chunk.len())).unwrap();
        assert_eq!(lens.iter().sum::<usize>(), items.len());
    }

    #[test]
    fn heavy_families_split_below_the_light_minimum() {
        let split = Split::new(Weight::Heavy, 256, Some(true));
        assert!(split.chunk_len(256) < 256);
        assert_eq!(Split::new(Weight::Light, 256, Some(true)).chunk_len(256), 256);
    }
}
