//! Validated numeric polynomial construction.

use rustc_hash::FxHashMap;
use thiserror::Error;

use crate::arena::ArenaAccess;
use crate::degree::AddDegree;
use crate::linear::as_linear;
use crate::{
    Affine, Expr, ExprArenaCell, ExprInput, ExprNode, Quadratic, QuadraticTerms, VarId,
    VariableHandle,
};

/// A numeric quadratic could not be constructed.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuadraticBuildError {
    #[error("quadratic input belongs to another expression arena")]
    ForeignArena,
    #[error("quadratic input must be affine")]
    NotAffine,
    #[error("quadratic input must be polynomial of degree at most two")]
    NotQuadratic,
    #[error("parameter-dependent coefficients are unsupported")]
    ParameterizedInput,
    #[error("input coefficients must be finite")]
    NonFiniteInput,
    #[error("an intermediate coefficient product overflowed")]
    ProductOverflow,
    #[error("an accumulated coefficient overflowed")]
    AccumulationOverflow,
    #[error("input cannot be expanded into finite quadratic coefficients")]
    ExpansionFailed,
}

/// Reusable numeric quadratic accumulator using ordinary, uncompensated summation.
///
/// `add_product(c, x, y)` expands `(c * x) * y`, including offsets and repeated
/// variables. Parameters are rejected, including at zero weight.
/// Additions write no arena nodes. Regrouping coefficients can change floating-point rounding.
///
/// ```
/// use oximo_expr::{Expr, ExprArena, ExprArenaCell, QuadraticBuilder, VarId};
/// # fn main() -> Result<(), oximo_expr::QuadraticBuildError> {
/// let arena = ExprArenaCell::new(ExprArena::new());
/// let x = Expr::from_var(&arena, VarId(0));
///
/// let mut builder = QuadraticBuilder::new(&arena);
/// builder.add_monomial(3.0, x, x)?; // stores the coefficient 3 for x*x
/// let first = builder.build();
/// builder.add_quadratic(2.0, &first)?; // retains the source's arena identity
/// builder.add_linear(2.0, x)?;
/// let second = builder.build(); // reset after each build
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct QuadraticBuilder<'a> {
    arena: &'a ExprArenaCell,
    coefficients: Accumulator,
    scratch: Accumulator,
    term: Accumulator,
    in_term: bool,
    square_scratch: Vec<f64>,
}

/// Coefficients are accumulated in polynomial units, including subnormal diagonals.
#[derive(Clone, Debug, Default)]
pub(crate) struct Accumulator {
    pub(crate) linear: Buffer<(VarId, f64)>,
    pub(crate) quadratic: Buffer<(VarId, VarId, f64)>,
    pub(crate) constant: f64,
}

/// A coefficient buffer.
///
/// Entries are appended and merged by stable sorting, preserving insertion
/// order for equal keys. Keys in `slots` are updated in place. Other keys are
/// appended and merged at the next compaction.
#[derive(Clone, Debug)]
pub(crate) struct Buffer<T: Entry> {
    entries: Vec<T>,
    compacted: usize,
    /// `sum(|c|)` bound.
    magnitude: f64,
    slots: FxHashMap<T::Key, f64>,
    exact: bool,
    initial: usize,
    index_pending: bool,
    /// Compactions since the buffer was cleared.
    compactions: u32,
}

impl<T: Entry> Default for Buffer<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            compacted: 0,
            magnitude: 0.0,
            slots: FxHashMap::default(),
            exact: false,
            initial: 0,
            index_pending: false,
            compactions: 0,
        }
    }
}

/// Read access to lengths and capacity.
impl<T: Entry> std::ops::Deref for Buffer<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.entries
    }
}

/// Compact once a buffer has at least this many raw entries and has doubled.
const COMPACT_THRESHOLD: usize = 64;

fn checked(value: f64, error: QuadraticBuildError) -> Result<f64, QuadraticBuildError> {
    if value.is_finite() { Ok(value) } else { Err(error) }
}
fn finite(value: f64) -> Result<f64, QuadraticBuildError> {
    checked(value, QuadraticBuildError::NonFiniteInput)
}
fn product(a: f64, b: f64) -> Result<f64, QuadraticBuildError> {
    checked(a * b, QuadraticBuildError::ProductOverflow)
}
fn sum(a: f64, b: f64) -> Result<f64, QuadraticBuildError> {
    checked(a + b, QuadraticBuildError::AccumulationOverflow)
}

/// A cheap uniqueness certificate that does not reorder raw affine inputs.
fn monotonic_variables(coeffs: &[(VarId, f64)]) -> bool {
    coeffs.windows(2).all(|w| w[0].0.0 < w[1].0.0) || coeffs.windows(2).all(|w| w[0].0.0 > w[1].0.0)
}

fn triangular_len(n: usize) -> Option<usize> {
    let next = n.checked_add(1)?;
    if n.is_multiple_of(2) { (n / 2).checked_mul(next) } else { n.checked_mul(next / 2) }
}

/// The open term's state before a part, for [`QuadraticBuilder::part_fits`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct PartMark {
    lengths: (usize, usize),
    compactions: (u32, u32),
}

/// One coefficient entry with its key order and value access.
pub(crate) trait Entry: Copy {
    type Key: Ord + Copy + std::hash::Hash + std::fmt::Debug;
    fn key(&self) -> Self::Key;
    fn coefficient(&self) -> f64;
    fn value(&mut self) -> &mut f64;
}

impl Entry for (VarId, f64) {
    type Key = u32;
    #[inline]
    fn key(&self) -> u32 {
        self.0.0
    }

    #[inline]
    fn coefficient(&self) -> f64 {
        self.1
    }

    #[inline]
    fn value(&mut self) -> &mut f64 {
        &mut self.1
    }
}

impl Entry for (VarId, VarId, f64) {
    type Key = (u32, u32);
    #[inline]
    fn key(&self) -> (u32, u32) {
        (self.1.0, self.0.0)
    }

    #[inline]
    fn coefficient(&self) -> f64 {
        self.2
    }

    #[inline]
    fn value(&mut self) -> &mut f64 {
        &mut self.2
    }
}

impl<T: Entry> Buffer<T> {
    pub(crate) fn reserve(&mut self, additional: usize) {
        self.entries.reserve(additional);
    }

    /// Allocate the expected capacity at once.
    fn reserve_initial(&mut self) {
        if self.entries.capacity() == 0 {
            self.entries.reserve(self.initial);
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.compacted = 0;
        self.magnitude = 0.0;
        self.slots.clear();
        self.exact = false;
        self.index_pending = false;
        self.compactions = 0;
    }

    /// Add a nonzero, finite entry.
    #[expect(clippy::inline_always, reason = "per-term sum path; LLVM stops inlining it otherwise")]
    #[inline(always)]
    fn add(&mut self, entry: T, periodic: bool) -> Result<(), QuadraticBuildError> {
        let magnitude = self.magnitude + entry.coefficient().abs();
        if !magnitude.is_finite() {
            return self.add_exact(entry, periodic);
        }

        self.magnitude = magnitude;
        if !self.add_indexed(entry) {
            self.push(entry, periodic);
        }

        Ok(())
    }

    /// Add `entry` in place if its key is indexed.
    #[expect(clippy::inline_always, reason = "per-term sum path; LLVM stops inlining it otherwise")]
    #[inline(always)]
    fn add_indexed(&mut self, entry: T) -> bool {
        if self.slots.is_empty() {
            if !self.index_pending {
                return false;
            }
            self.index();
        }

        match self.slots.get_mut(&entry.key()) {
            Some(value) => {
                *value += entry.coefficient();
                true
            }
            None => false,
        }
    }

    #[inline(never)]
    fn push(&mut self, entry: T, periodic: bool) {
        self.reserve_initial();
        self.entries.push(entry);
        if periodic {
            self.maybe_compact();
        }
    }

    /// Compact a buffer that has doubled since the last compaction, and index
    /// it if keys are repeating.
    fn maybe_compact(&mut self) {
        let len = self.entries.len();
        if len >= COMPACT_THRESHOLD && len >= 2 * self.compacted {
            let first = self.compactions == 0;
            self.compact();
            if !self.exact && (first || (len - self.entries.len()) * 4 >= len) {
                self.index();
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn index(&mut self) {
        self.index_pending = false;
        self.slots.clear();
        self.slots.extend(self.entries.iter().map(|entry| (entry.key(), entry.coefficient())));
    }

    /// Sort by key, merge equal keys in insertion order, remove exact zeros, and
    /// recompute the bound. Drop the index unless the bound remains infinite,
    /// in which case exact mode is preserved.
    fn compact(&mut self) {
        self.fold();
        if self.exact {
            self.index();
        } else {
            self.slots.clear();
        }
    }

    /// Compact entries for a read-only merge without building an index.
    fn compact_unindexed(&mut self) {
        self.fold();
        self.exact = false;
        self.slots.clear();
    }

    /// Write indexed running values back into their entries.
    fn sync(&mut self) {
        if !self.slots.is_empty() {
            for entry in &mut self.entries {
                if let Some(&value) = self.slots.get(&entry.key()) {
                    *entry.value() = value;
                }
            }
        }
    }

    /// The coefficient of the entry at `index`.
    fn coefficient_at(&self, index: usize) -> f64 {
        let entry = &self.entries[index];
        self.slots.get(&entry.key()).copied().unwrap_or_else(|| entry.coefficient())
    }

    /// Number of distinct keys with a nonzero insertion-order sum among the first
    /// `len` entries.
    fn unique_nonzero(&self, len: usize) -> usize {
        let mut sorted: Vec<_> =
            (0..len).map(|i| (self.entries[i].key(), self.coefficient_at(i))).collect();
        sorted.sort_by_key(|&(key, _)| key);

        sorted
            .chunk_by(|a, b| a.0 == b.0)
            .filter(|group| group.iter().map(|&(_, c)| c).sum::<f64>() != 0.0)
            .count()
    }

    /// Sort, fold and recompute the bound; see [`Self::compact`].
    fn fold(&mut self) {
        self.sync();
        self.compactions = self.compactions.wrapping_add(1);
        let entries = &mut self.entries;
        entries.sort_by_key(Entry::key);
        let mut write = 0;
        for read in 0..entries.len() {
            let mut entry = entries[read];
            if write > 0 && entries[write - 1].key() == entry.key() {
                *entries[write - 1].value() += *entry.value();
                if entries[write - 1].coefficient() == 0.0 {
                    write -= 1;
                }
            } else if entry.coefficient() != 0.0 {
                entries[write] = entry;
                write += 1;
            }
        }

        entries.truncate(write);
        self.compacted = write;
        self.magnitude = entries.iter().map(|entry| entry.coefficient().abs()).sum();
        self.exact = !self.magnitude.is_finite();
        self.index_pending = false;
    }

    /// Make every entry unique and indexed.
    fn enter_exact(&mut self) {
        if !self.exact {
            self.compact();
        }
        if !self.exact {
            self.exact = true;
            self.magnitude = f64::INFINITY;
            self.index();
        }
    }

    /// Insertion once `sum(|c|)` is unbounded.
    #[cold]
    #[inline(never)]
    fn add_exact(&mut self, entry: T, periodic: bool) -> Result<(), QuadraticBuildError> {
        self.enter_exact();
        let key = entry.key();
        if let Some(value) = self.slots.get_mut(&key) {
            // Cancellation leaves a zero in place; compaction drops it.
            *value = sum(*value, entry.coefficient())?;
        } else {
            self.slots.insert(key, entry.coefficient());
            self.push(entry, periodic);
        }

        Ok(())
    }

    /// Check that merging `other` cannot overflow.
    /// May enter exact mode without changing any coefficients.
    fn check_merge(&mut self, other: &Self) -> Result<(), QuadraticBuildError> {
        if (self.magnitude + other.magnitude).is_finite() {
            return Ok(());
        }
        self.enter_exact();
        for entry in &other.entries {
            if let Some(&value) = self.slots.get(&entry.key()) {
                sum(value, entry.coefficient())?;
            }
        }

        Ok(())
    }

    /// Absorb the compacted `other` after `check_merge`.
    fn absorb(&mut self, other: &mut Self) {
        if !other.entries.is_empty() {
            self.reserve_initial();
        }

        if self.exact {
            for &entry in &other.entries {
                let key = entry.key();
                if let Some(value) = self.slots.get_mut(&key) {
                    *value += entry.coefficient();
                } else {
                    self.slots.insert(key, entry.coefficient());
                    self.entries.push(entry);
                }
            }
        } else if self.entries.is_empty() && other.entries.capacity() > self.entries.capacity() {
            // Adopt a larger scratch buffer outright.
            std::mem::swap(&mut self.entries, &mut other.entries);
            self.compacted = self.entries.len();
            self.magnitude = other.magnitude;
            self.slots.clear();
            self.index_pending = self.compacted >= COMPACT_THRESHOLD;
        } else {
            self.magnitude += other.magnitude;
            for &entry in &other.entries {
                if !self.add_indexed(entry) {
                    self.entries.push(entry);
                }
            }

            self.maybe_compact();
        }

        other.clear();
    }
}

impl Accumulator {
    /// Preallocate each buffer for `terms` additions, capped
    /// at the compaction threshold.
    fn expect_terms(&mut self, terms: usize) {
        let initial = terms.min(COMPACT_THRESHOLD);
        self.linear.initial = initial;
        self.quadratic.initial = initial;
    }

    pub(crate) fn clear(&mut self) {
        self.linear.clear();
        self.quadratic.clear();
        self.constant = 0.0;
    }

    fn compact(&mut self) {
        self.linear.compact();
        self.quadratic.compact();
    }

    #[expect(clippy::inline_always, reason = "per-term sum path; LLVM stops inlining it otherwise")]
    #[inline(always)]
    pub(crate) fn add_linear(&mut self, v: VarId, c: f64) -> Result<(), QuadraticBuildError> {
        self.add_linear_with(v, c, true)
    }

    /// Adds the linear term `c * v`, rejecting non-finite `c` and dropping zeros.
    /// `periodic` controls whether the accumulator may compact along the way.
    #[expect(clippy::inline_always, reason = "per-term sum path; LLVM stops inlining it otherwise")]
    #[inline(always)]
    fn add_linear_with(
        &mut self,
        v: VarId,
        c: f64,
        periodic: bool,
    ) -> Result<(), QuadraticBuildError> {
        finite(c)?;
        if c == 0.0 {
            return Ok(());
        }
        self.linear.add((v, c), periodic)
    }

    #[expect(clippy::inline_always, reason = "per-term sum path; LLVM stops inlining it otherwise")]
    #[inline(always)]
    pub(crate) fn add_quadratic(
        &mut self,
        a: VarId,
        b: VarId,
        c: f64,
    ) -> Result<(), QuadraticBuildError> {
        self.add_quadratic_with(a, b, c, true)
    }

    /// See [`Self::add_linear_with`].
    #[expect(clippy::inline_always, reason = "per-term sum path; LLVM stops inlining it otherwise")]
    #[inline(always)]
    fn add_quadratic_with(
        &mut self,
        a: VarId,
        b: VarId,
        c: f64,
        periodic: bool,
    ) -> Result<(), QuadraticBuildError> {
        finite(c)?;
        if c == 0.0 {
            return Ok(());
        }
        let entry = if a.0 >= b.0 { (a, b, c) } else { (b, a, c) };
        self.quadratic.add(entry, periodic)
    }

    /// Check every destination before changing any entry, then move `other`'s
    /// summed entries into `self`, leaving `other` empty.
    fn merge(&mut self, other: &mut Self) -> Result<(), QuadraticBuildError> {
        other.linear.compact_unindexed();
        other.quadratic.compact_unindexed();
        let constant = sum(self.constant, other.constant)?;
        self.linear.check_merge(&other.linear)?;
        self.quadratic.check_merge(&other.quadratic)?;

        self.constant = constant;
        self.linear.absorb(&mut other.linear);
        self.quadratic.absorb(&mut other.quadratic);
        other.clear();
        Ok(())
    }

    /// Merge all entries and reset, retaining buffer capacity.
    pub(crate) fn finish(&mut self) -> QuadraticTerms {
        self.compact();
        let terms = QuadraticTerms::from_canonical_parts(
            self.quadratic.entries.clone(),
            self.linear.entries.clone(),
            self.constant,
        );
        self.clear();
        terms
    }

    /// Consume a one-shot accumulator without copying its buffers.
    pub(crate) fn into_terms(mut self) -> QuadraticTerms {
        self.compact();
        QuadraticTerms::from_canonical_parts(
            self.quadratic.entries,
            self.linear.entries,
            self.constant,
        )
    }

    fn add_leaf(&mut self, leaf: NumericLeaf<'_>, scale: f64) -> Result<(), QuadraticBuildError> {
        match leaf {
            NumericLeaf::Affine(coeffs, constant) => {
                self.constant = sum(self.constant, product(finite(constant)?, scale)?)?;
                for &(v, c) in coeffs {
                    self.add_linear(v, product(finite(c)?, scale)?)?;
                }
            }
            NumericLeaf::Quadratic(q) => {
                self.constant = sum(self.constant, product(q.constant(), scale)?)?;
                for &(v, c) in q.linear() {
                    self.add_linear(v, product(c, scale)?)?;
                }
                for &(a, b, h) in q.quadratic() {
                    self.add_quadratic(a, b, product(h, scale)?)?;
                }
            }
            NumericLeaf::Var(v) => self.add_linear(v, scale)?,
        }

        Ok(())
    }
}

impl<'a> QuadraticBuilder<'a> {
    pub fn new(arena: &'a ExprArenaCell) -> Self {
        Self::with_capacity(arena, 0, 0)
    }

    /// Builds a sum of `terms` terms. Pending coefficient buffers are preallocated
    /// on first use for up to `terms` additions, capped at the compaction threshold.
    /// Per-term buffers remain unsized and are bounded by the eager limit.
    pub(crate) fn for_sum(arena: &'a ExprArenaCell, terms: usize) -> Self {
        let mut builder = Self::new(arena);
        builder.coefficients.expect_terms(terms);
        builder
    }

    /// Reserve distinct linear variables and distinct unordered quadratic pairs.
    pub fn with_capacity(arena: &'a ExprArenaCell, linear: usize, quadratic: usize) -> Self {
        let mut coefficients = Accumulator::default();
        coefficients.linear.reserve(linear);
        coefficients.quadratic.reserve(quadratic);
        Self {
            arena,
            coefficients,
            scratch: Accumulator::default(),
            term: Accumulator::default(),
            in_term: false,
            square_scratch: Vec::new(),
        }
    }

    /// Add a finite constant.
    ///
    /// # Errors
    /// Rejects nonfinite input or accumulation overflow atomically.
    pub fn add_constant(&mut self, c: f64) -> Result<&mut Self, QuadraticBuildError> {
        self.coefficients.constant = sum(self.coefficients.constant, finite(c)?)?;
        Ok(self)
    }

    /// Add a linear coefficient using a checked variable handle.
    /// Zero weights still validate the variable's arena.
    ///
    /// # Errors
    /// Rejects foreign variables, nonfinite input or accumulation overflow atomically.
    #[inline]
    pub fn add_linear(
        &mut self,
        c: f64,
        variable: VariableHandle<'a>,
    ) -> Result<&mut Self, QuadraticBuildError> {
        finite(c)?;
        if !std::ptr::eq(self.arena, variable.arena()) {
            return Err(QuadraticBuildError::ForeignArena);
        }
        self.add_linear_raw(c, variable.known_var_id())
    }

    /// Add the coefficient of `first * second`, with no diagonal scaling.
    /// Zero weights still validate both variable handles' arenas.
    ///
    /// # Errors
    /// Rejects foreign variables, nonfinite input or accumulation overflow atomically.
    #[inline]
    pub fn add_monomial(
        &mut self,
        c: f64,
        first: VariableHandle<'a>,
        second: VariableHandle<'a>,
    ) -> Result<&mut Self, QuadraticBuildError> {
        finite(c)?;
        if !std::ptr::eq(self.arena, first.arena()) || !std::ptr::eq(self.arena, second.arena()) {
            return Err(QuadraticBuildError::ForeignArena);
        }
        self.add_monomial_raw(c, first.known_var_id(), second.known_var_id())
    }

    /// Add a linear coefficient using a raw, arena-local variable ID.
    /// The caller must ensure the ID belongs to this builder's arena. Raw IDs
    /// carry no model identity, so foreign IDs cannot be detected.
    /// Prefer [`Self::add_linear`] for checked variable handles.
    ///
    /// # Errors
    /// Rejects nonfinite input or accumulation overflow atomically.
    #[inline]
    pub fn add_linear_raw(
        &mut self,
        c: f64,
        variable: VarId,
    ) -> Result<&mut Self, QuadraticBuildError> {
        self.coefficients.add_linear(variable, c)?;
        Ok(self)
    }

    /// Add the coefficient of `first * second` using raw variable IDs, with no
    /// diagonal scaling. The caller must ensure both IDs belong to this builder's
    /// arena.
    ///
    /// Raw IDs carry no model identity, so foreign IDs cannot be detected.
    /// Prefer [`Self::add_monomial`] for checked variable handles.
    ///
    /// # Errors
    /// Rejects nonfinite input or accumulation overflow atomically.
    #[inline]
    pub fn add_monomial_raw(
        &mut self,
        c: f64,
        first: VarId,
        second: VarId,
    ) -> Result<&mut Self, QuadraticBuildError> {
        self.coefficients.add_quadratic(first, second, c)?;
        Ok(self)
    }

    /// Add a weighted numeric affine expression, accepting owned or borrowed handles.
    /// Zero weights still validate the input class and arena.
    ///
    /// # Errors
    /// Rejects foreign, parameter-dependent, non-affine or nonfinite inputs and overflow atomically.
    pub fn add_term<E>(&mut self, c: f64, expression: E) -> Result<&mut Self, QuadraticBuildError>
    where
        E: ExprInput<'a>,
        E::Degree: AddDegree<Affine, Output = Affine>,
    {
        self.add_expr(c, expression)
    }

    /// Runtime-checked counterpart of [`Self::add_term`], accepting dynamic handles.
    /// Input must be numeric affine; use [`Self::add_quadratic`] for quadratic
    /// handles. Zero weights still validate the arena and expression class.
    ///
    /// # Errors
    /// Rejects foreign, parameter-dependent, non-affine or nonfinite inputs and overflow atomically.
    pub fn add_expr<E: ExprInput<'a>>(
        &mut self,
        c: f64,
        expression: E,
    ) -> Result<&mut Self, QuadraticBuildError> {
        finite(c)?;
        let expression = expression.as_expression();
        if !std::ptr::eq(self.arena, expression.arena()) {
            return Err(QuadraticBuildError::ForeignArena);
        }
        if let Some(variable) = expression.cached_var_id() {
            self.coefficients.add_linear(variable, c)?;
            return Ok(self);
        }

        self.arena.with_ref(|arena| {
            if let ExprNode::Var(v) = arena.get(expression.id) {
                return self.coefficients.add_linear(*v, c);
            }
            self.scratch.clear();
            let terms = numeric_affine(arena, expression.id)?;
            self.scratch.constant = product(c, finite(terms.constant)?)?;
            for &(v, a) in terms.coeffs.iter() {
                self.scratch.add_linear(v, product(c, finite(a)?)?)?;
            }
            self.coefficients.merge(&mut self.scratch)
        })?;

        Ok(self)
    }

    /// Add `scale * expression` to the open term if it is a numeric leaf.
    pub(crate) fn add_numeric_leaf<D: crate::Degree>(
        &mut self,
        scale: f64,
        expression: &Expr<'a, D>,
    ) -> Result<bool, QuadraticBuildError> {
        debug_assert!(self.in_term, "a partial leaf must be discarded with its term");
        finite(scale)?;
        if !std::ptr::eq(self.arena, expression.arena()) {
            return Err(QuadraticBuildError::ForeignArena);
        }
        if let Some(variable) = expression.cached_var_id() {
            self.coefficients.add_linear(variable, scale)?;
            return Ok(true);
        }
        // The raw id: publishing would re-enter the arena lock.
        self.arena.with_ref(|arena| {
            let Some(leaf) = numeric_leaf(arena.get(expression.id)) else {
                return Ok(false);
            };
            self.coefficients.add_leaf(leaf, scale)?;
            Ok(true)
        })
    }

    /// Add a weighted numeric polynomial of degree at most two from a checked handle.
    /// Accepts owned or borrowed handles, including dynamic expressions.
    /// Parameters are rejected rather than frozen at their current values.
    /// Zero scales still validate the arena, input structure and coefficients.
    /// Copies coefficients without publishing the source or allocating arena nodes.
    ///
    /// # Errors
    /// Rejects foreign, parameter-dependent, nonpolynomial or nonfinite inputs,
    /// unrepresentable expansions, nonfinite scales, and coefficient overflow atomically.
    pub fn add_quadratic<E: ExprInput<'a>>(
        &mut self,
        scale: f64,
        expression: E,
    ) -> Result<&mut Self, QuadraticBuildError> {
        finite(scale)?;
        let expression = expression.as_expression();
        if !std::ptr::eq(self.arena, expression.arena()) {
            return Err(QuadraticBuildError::ForeignArena);
        }
        if let Some(variable) = expression.cached_var_id() {
            self.coefficients.add_linear(variable, scale)?;
            return Ok(self);
        }
        self.arena.with_ref(|arena| {
            self.scratch.clear();
            if let Some(leaf) = numeric_leaf(arena.get(expression.id)) {
                self.scratch.add_leaf(leaf, scale)?;
            } else {
                crate::fold::validate_numeric_inputs(arena, expression.id, false).map_err(
                    |error| match error {
                        crate::fold::NumericInputError::Parameterized => {
                            QuadraticBuildError::ParameterizedInput
                        }
                        crate::fold::NumericInputError::NonFinite => {
                            QuadraticBuildError::NonFiniteInput
                        }
                    },
                )?;
                if crate::classify::classify_access(arena, expression.id)
                    > crate::ExprClass::Quadratic
                {
                    return Err(QuadraticBuildError::NotQuadratic);
                }
                let terms = crate::quadratic::extract_quadratic_access(arena, expression.id)
                    .ok_or(QuadraticBuildError::ExpansionFailed)?;
                self.scratch.add_leaf(NumericLeaf::Quadratic(&terms), scale)?;
            }
            self.coefficients.merge(&mut self.scratch)
        })?;
        Ok(self)
    }

    /// Add existing polynomial, linear and constant coefficients directly.
    /// The caller must ensure all raw variable IDs in `terms` belong to this
    /// builder's arena. Coefficient data carries no model identity, so foreign
    /// IDs cannot be detected.
    /// Use [`Self::add_quadratic`] when the source is an expression handle.
    ///
    /// # Errors
    /// Rejects nonfinite scale, product overflow or accumulation overflow atomically.
    pub fn add_quadratic_raw(
        &mut self,
        scale: f64,
        terms: &QuadraticTerms,
    ) -> Result<&mut Self, QuadraticBuildError> {
        finite(scale)?;
        self.scratch.clear();
        self.scratch.add_leaf(NumericLeaf::Quadratic(terms), scale)?;
        self.coefficients.merge(&mut self.scratch)?;

        Ok(self)
    }

    /// Expand `(c * lhs) * rhs` with a finite intermediate after each multiplication.
    /// Zero weights still validate both input classes and arenas.
    ///
    /// # Errors
    /// Rejects foreign, parameter-dependent, non-affine or nonfinite inputs and overflow atomically.
    #[inline]
    pub fn add_product<L, R>(
        &mut self,
        c: f64,
        lhs: L,
        rhs: R,
    ) -> Result<&mut Self, QuadraticBuildError>
    where
        L: ExprInput<'a>,
        R: ExprInput<'a>,
        L::Degree: AddDegree<Affine, Output = Affine>,
        R::Degree: AddDegree<Affine, Output = Affine>,
    {
        finite(c)?;
        let (lhs, rhs) = (lhs.as_expression(), rhs.as_expression());
        if !std::ptr::eq(self.arena, lhs.arena()) || !std::ptr::eq(self.arena, rhs.arena()) {
            return Err(QuadraticBuildError::ForeignArena);
        }
        if let (Some(first), Some(second)) = (lhs.cached_var_id(), rhs.cached_var_id()) {
            self.coefficients.add_quadratic(first, second, c)?;
            return Ok(self);
        }

        self.arena.with_ref(|arena| {
            if let (ExprNode::Var(a), ExprNode::Var(b)) = (arena.get(lhs.id), arena.get(rhs.id)) {
                return self.coefficients.add_quadratic(*a, *b, c);
            }
            self.scratch.clear();
            let left = numeric_affine(arena, lhs.id)?;
            let right = numeric_affine(arena, rhs.id)?;
            let left_unique = monotonic_variables(&left.coeffs);
            let right_unique =
                if lhs.id == rhs.id { left_unique } else { monotonic_variables(&right.coeffs) };
            let periodic = !(left_unique && right_unique);
            let (scratch, square) = (&mut self.scratch, &mut self.square_scratch);
            if c != 0.0
                && (left.constant != 0.0 || right.constant != 0.0)
                && left_unique
                && right_unique
                && let Some(n) = left.coeffs.len().checked_add(right.coeffs.len())
            {
                scratch.linear.reserve(n);
            }
            let offset = product(c, finite(left.constant)?)?;
            scratch.constant = product(offset, finite(right.constant)?)?;
            let mut min_scaled = f64::INFINITY;
            let mut min_right = f64::INFINITY;
            for &(v, a) in left.coeffs.iter() {
                let scaled = product(c, finite(a)?)?;
                scratch.add_linear_with(v, product(scaled, finite(right.constant)?)?, periodic)?;
                min_scaled = min_scaled.min(scaled.abs());
            }
            for &(v, b) in right.coeffs.iter() {
                let value = finite(b)?;
                scratch.add_linear_with(v, product(offset, value)?, periodic)?;
                min_right = min_right.min(value.abs());
            }

            // Uniqueness alone does not imply dense output since products can be
            // zero or underflow.
            let smallest = min_scaled * min_right;
            let dense = left_unique && right_unique && smallest != 0.0 && smallest.is_finite();
            if dense {
                let pairs = if lhs.id == rhs.id {
                    triangular_len(left.coeffs.len())
                } else {
                    left.coeffs.len().checked_mul(right.coeffs.len())
                };

                if let Some(n) = pairs {
                    scratch.quadratic.reserve(n);
                }
            }

            if dense
                && lhs.id == rhs.id
                && left.coeffs.len() >= 32
                && let Some(n) = triangular_len(left.coeffs.len())
            {
                square.clear();
                square.resize(n, 0.0);

                // Keep every ordered multiplication and addition
                // Only replace hash lookups by positional indices.
                let mut row = 0;
                for (i, &(_, x)) in left.coeffs.iter().enumerate() {
                    let scaled = product(c, finite(x)?)?;
                    let mut column = 0;
                    for (j, &(_, y)) in right.coeffs.iter().enumerate() {
                        let value = product(scaled, finite(y)?)?;
                        if value != 0.0 {
                            let slot = if j <= i { row + j } else { column + i };
                            square[slot] = sum(square[slot], value)?;
                        }
                        column += j + 1;
                    }
                    row += i + 1;
                }

                let mut slot = 0;
                for (i, &(a, _)) in left.coeffs.iter().enumerate() {
                    for &(b, _) in &left.coeffs[..=i] {
                        scratch.add_quadratic_with(a, b, square[slot], periodic)?;
                        slot += 1;
                    }
                }
            } else {
                for &(a, x) in left.coeffs.iter() {
                    let scaled = product(c, finite(x)?)?;
                    for &(b, y) in right.coeffs.iter() {
                        let value = product(scaled, finite(y)?)?;
                        if value != 0.0 {
                            scratch.add_quadratic_with(a, b, value, periodic)?;
                        }
                    }
                }
            }
            self.coefficients.merge(scratch)
        })?;

        Ok(self)
    }

    /// Starts a term, later additions go to a separate accumulator until
    /// [`Self::end_term`].
    pub(crate) fn begin_term(&mut self) {
        self.in_term = true;
        std::mem::swap(&mut self.coefficients, &mut self.term);
    }

    /// Merge the term started by [Self::begin_term] if it has at most `limit`
    /// raw entries and the result remains finite. Otherwise, discard it without
    /// changing pending coefficients.
    pub(crate) fn end_term(&mut self, accepted: bool) -> bool {
        self.in_term = false;
        std::mem::swap(&mut self.coefficients, &mut self.term);
        let merged = accepted && self.coefficients.merge(&mut self.term).is_ok();
        self.term.clear();

        merged
    }

    /// Mark the open term before a later part is added. `None` in exact mode,
    /// which updates entries in place, so a part's own entries cannot be told
    /// apart.
    pub(crate) fn begin_part(&self) -> Option<PartMark> {
        let term = &self.coefficients;
        if term.linear.exact || term.quadratic.exact {
            return None;
        }

        Some(PartMark {
            lengths: (term.linear.len(), term.quadratic.len()),
            compactions: (term.linear.compactions, term.quadratic.compactions),
        })
    }

    /// Whether the operators would fold the part added since `begin_part`
    /// eagerly, as `add_small` and the affine sum check do.
    pub(crate) fn part_fits(&self, mark: PartMark) -> bool {
        let term = &self.coefficients;

        // A compaction while adding means the entries reached the threshold,
        // past the limit, or the bound overflowed into exact mode.
        if (term.linear.compactions, term.quadratic.compactions) != mark.compactions {
            return false;
        }

        let (linear, quadratic) = mark.lengths;
        let total = term.linear.len() + term.quadratic.len();
        total <= MAX_EAGER_COEFFICIENTS
            || term.linear.unique_nonzero(linear)
                + term.quadratic.unique_nonzero(quadratic)
                + (total - linear - quadratic)
                <= MAX_EAGER_COEFFICIENTS
    }

    /// Discard pending coefficients, retaining allocated capacity.
    pub fn clear(&mut self) -> &mut Self {
        self.coefficients.clear();
        self.scratch.clear();
        self.term.clear();
        self
    }

    /// Emit one fresh node and reset, retaining accumulator capacity.
    pub fn build(&mut self) -> Expr<'a, Quadratic> {
        let terms = self.build_terms();
        Expr::build(self.arena, |arena| push_quadratic(arena, terms))
    }

    /// Finish and reset without allocating any expression node, retaining capacity.
    pub fn build_terms(&mut self) -> QuadraticTerms {
        self.coefficients.finish()
    }
}

fn numeric_affine(
    arena: &(impl ArenaAccess + ?Sized),
    id: crate::ExprId,
) -> Result<crate::LinearTerms<'_>, QuadraticBuildError> {
    as_linear(arena, id, false).ok_or_else(|| {
        if crate::classify::classify_access(arena, id) <= crate::ExprClass::Linear {
            QuadraticBuildError::ParameterizedInput
        } else {
            QuadraticBuildError::NotAffine
        }
    })
}

pub(crate) fn push_quadratic(
    arena: &mut (impl ArenaAccess + ?Sized),
    terms: QuadraticTerms,
) -> crate::ExprId {
    if terms.quadratic.is_empty() {
        let sign = terms.coefficient_sign();
        let mut linear = terms.linear;
        if sign.is_sign_negative() {
            for (_, coefficient) in &mut linear {
                *coefficient = -*coefficient;
            }
        }
        crate::linear::push_linear(arena, crate::LinearTerms::owned(linear, terms.constant))
    } else {
        arena.push(ExprNode::Quadratic(std::sync::Arc::new(terms)))
    }
}

#[derive(Debug, Default)]
pub(crate) struct QuadraticSlots {
    linear: FxHashMap<VarId, usize>,
    quadratic: FxHashMap<(VarId, VarId), usize>,
    linear_initialized: bool,
    quadratic_initialized: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum NumericLeaf<'a> {
    Affine(&'a [(VarId, f64)], f64),
    Quadratic(&'a QuadraticTerms),
    Var(VarId),
}
pub(crate) fn numeric_leaf(node: &ExprNode) -> Option<NumericLeaf<'_>> {
    match node {
        ExprNode::Linear { coeffs, constant } => Some(NumericLeaf::Affine(coeffs, *constant)),
        ExprNode::Quadratic(q) => Some(NumericLeaf::Quadratic(q)),
        ExprNode::Var(v) => Some(NumericLeaf::Var(*v)),
        ExprNode::Const(c) => Some(NumericLeaf::Affine(&[], *c)),
        _ => None,
    }
}

/// Sum an unsorted leaf's duplicate keys.
#[cold]
#[inline(never)]
fn normalize(leaf: NumericLeaf<'_>) -> Option<QuadraticTerms> {
    let mut normalized = Accumulator::default();
    normalized.add_leaf(leaf, 1.0).ok()?;

    Some(normalized.into_terms())
}

/// Add `scale * right` to `left` in place, merging matching coefficients and
/// removing exact cancellations.
pub(crate) fn merge_unique(
    left: &mut QuadraticTerms,
    slots: &mut QuadraticSlots,
    right: NumericLeaf<'_>,
    scale: f64,
) -> Option<()> {
    let single;
    let (linear, quadratic, offset) = match right {
        NumericLeaf::Affine(coeffs, c) => {
            if !monotonic_variables(coeffs) {
                return merge_unique(
                    left,
                    slots,
                    NumericLeaf::Quadratic(&normalize(right)?),
                    scale,
                );
            }
            (coeffs, &[][..], c)
        }
        NumericLeaf::Quadratic(q) => (q.linear(), q.quadratic(), q.constant()),
        NumericLeaf::Var(v) => {
            single = [(v, 1.0)];
            (&single[..], &[][..], 0.0)
        }
    };

    finite(scale).ok()?;
    if !linear.is_empty() && !slots.linear_initialized {
        slots.linear.extend(left.linear.iter().enumerate().map(|(i, &(v, _))| (v, i)));
        slots.linear_initialized = true;
    }
    if !quadratic.is_empty() && !slots.quadratic_initialized {
        slots
            .quadratic
            .extend(left.quadratic.iter().enumerate().map(|(i, &(a, b, _))| ((a, b), i)));
        slots.quadratic_initialized = true;
    }

    let constant = sum(left.constant, product(finite(offset).ok()?, scale).ok()?).ok()?;
    let coefficient_scale = scale * left.coefficient_sign();
    let mut linear_values_changed = false;
    let mut linear_order_changed = false;
    for &(v, c) in linear {
        let slot = slots.linear.get(&v);
        let current = slot.map_or(0.0, |&i| left.linear[i].1);
        let value = sum(current, product(finite(c).ok()?, coefficient_scale).ok()?).ok()?;
        linear_values_changed |= value.to_bits() != current.to_bits();
        linear_order_changed |= if slot.is_some() { value == 0.0 } else { value != 0.0 };
    }

    let mut quadratic_values_changed = false;
    let mut quadratic_order_changed = false;
    for &(a, b, h) in quadratic {
        let slot = slots.quadratic.get(&(a, b));
        let current = slot.map_or(0.0, |&i| left.quadratic[i].2);
        let value = sum(current, product(h, coefficient_scale).ok()?).ok()?;
        quadratic_values_changed |= value.to_bits() != current.to_bits();
        quadratic_order_changed |= if slot.is_some() { value == 0.0 } else { value != 0.0 };
    }

    if linear_values_changed || linear_order_changed {
        left.invalidate_linear(linear_order_changed);
    }
    if quadratic_values_changed || quadratic_order_changed {
        left.invalidate_quadratic(quadratic_order_changed);
    }

    left.constant = constant;
    for &(v, c) in linear {
        let delta = c * coefficient_scale;
        if let Some(&i) = slots.linear.get(&v) {
            left.linear[i].1 += delta;
            if left.linear[i].1 == 0.0 {
                left.linear.swap_remove(i);
                slots.linear.remove(&v);
                if let Some(&(moved, _)) = left.linear.get(i) {
                    slots.linear.insert(moved, i);
                }
            }
        } else if delta != 0.0 {
            slots.linear.insert(v, left.linear.len());
            left.linear.push((v, delta));
        }
    }

    for &(a, b, h) in quadratic {
        let delta = h * coefficient_scale;
        if let Some(&i) = slots.quadratic.get(&(a, b)) {
            left.quadratic[i].2 += delta;
            if left.quadratic[i].2 == 0.0 {
                left.quadratic.swap_remove(i);
                slots.quadratic.remove(&(a, b));
                if let Some(&(x, y, _)) = left.quadratic.get(i) {
                    slots.quadratic.insert((x, y), i);
                }
            }
        } else if delta != 0.0 {
            slots.quadratic.insert((a, b), left.quadratic.len());
            left.quadratic.push((a, b, delta));
        }
    }

    Some(())
}

pub(crate) fn accumulate_nodes(
    nodes: &mut [ExprNode],
    lhs: usize,
    rhs: usize,
    slots: &mut QuadraticSlots,
    scale: f64,
) -> Option<()> {
    if lhs == rhs {
        let ExprNode::Quadratic(left) = &mut nodes[lhs] else {
            return None;
        };
        return scale_unique(std::sync::Arc::get_mut(left)?, slots, 1.0 + scale);
    }

    let (left, right) = if lhs < rhs {
        let (head, tail) = nodes.split_at_mut(rhs);
        (&mut head[lhs], &tail[0])
    } else {
        let (head, tail) = nodes.split_at_mut(lhs);
        (&mut tail[0], &head[rhs])
    };

    let ExprNode::Quadratic(left) = left else {
        return None;
    };

    merge_unique(std::sync::Arc::get_mut(left)?, slots, numeric_leaf(right)?, scale)
}

#[expect(clippy::float_cmp, reason = "exact negation can flip the stored coefficient sign")]
pub(crate) fn scale_unique(
    left: &mut QuadraticTerms,
    slots: &mut QuadraticSlots,
    scale: f64,
) -> Option<()> {
    finite(scale).ok()?;
    let constant = product(left.constant, scale).ok()?;
    if scale == -1.0 {
        left.negate();
        return Some(());
    }
    for c in left.linear.iter().map(|&(_, c)| c).chain(left.quadratic.iter().map(|&(_, _, h)| h)) {
        product(c, scale).ok()?;
    }

    left.invalidate_view();
    left.constant = constant;
    for (_, c) in &mut left.linear {
        *c *= scale;
    }
    for (_, _, h) in &mut left.quadratic {
        *h *= scale;
    }

    let len = left.linear.len() + left.quadratic.len();
    left.linear.retain(|&(_, c)| c != 0.0);
    left.quadratic.retain(|&(_, _, h)| h != 0.0);
    if len != left.linear.len() + left.quadratic.len() {
        *slots = QuadraticSlots::default();
    }

    Some(())
}

pub(crate) const MAX_EAGER_COEFFICIENTS: usize = 32;
fn leaf_count(node: &ExprNode) -> usize {
    match node {
        ExprNode::Linear { coeffs, .. } => coeffs.len(),
        ExprNode::Quadratic(q) => q.linear.len().saturating_add(q.quadratic.len()),
        ExprNode::Const(_) => 0,
        ExprNode::Var(_) => 1,
        _ => usize::MAX,
    }
}
pub(crate) fn add_small(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: crate::ExprId,
    rhs: crate::ExprId,
    scale: f64,
) -> Option<crate::ExprId> {
    let (left, right) = (arena.get(lhs), arena.get(rhs));
    if !matches!(left, ExprNode::Quadratic(_)) && !matches!(right, ExprNode::Quadratic(_)) {
        return None;
    }
    if leaf_count(left).saturating_add(leaf_count(right)) > MAX_EAGER_COEFFICIENTS {
        return None;
    }

    let terms = sum_leaves([
        numeric_leaf(left).map(|l| (l, 1.0)),
        numeric_leaf(right).map(|r| (r, scale)),
    ])?;
    Some(push_quadratic(arena, terms))
}

/// Sum scaled leaves.
#[inline(never)]
fn sum_leaves<'n>(
    leaves: impl IntoIterator<Item = Option<(NumericLeaf<'n>, f64)>>,
) -> Option<QuadraticTerms> {
    let mut acc = Accumulator::default();
    for leaf in leaves {
        let (leaf, scale) = leaf?;
        acc.add_leaf(leaf, scale).ok()?;
    }

    Some(acc.into_terms())
}

pub(crate) fn product_small(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: crate::ExprId,
    rhs: crate::ExprId,
) -> Option<crate::ExprId> {
    if let Some(id) = scale_product(arena, lhs, rhs) {
        return Some(id);
    }
    if matches!(arena.get(lhs), ExprNode::Const(_)) || matches!(arena.get(rhs), ExprNode::Const(_))
    {
        return None;
    }

    if let (
        ExprNode::Linear { coeffs: left, constant: left_constant },
        ExprNode::Linear { coeffs: right, constant: right_constant },
    ) = (arena.get(lhs), arena.get(rhs))
        && (lhs == rhs
            || (left_constant.to_bits() == right_constant.to_bits()
                && left.len() == right.len()
                && left
                    .iter()
                    .zip(right)
                    .all(|(&(a, x), &(b, y))| a == b && x.to_bits() == y.to_bits())))
    {
        // Retain a shared factor for domain checks and stable nonlinear
        // evaluation.
        return Some(arena.push(ExprNode::Mul([lhs, lhs].into_iter().collect())));
    }

    let monomial = |id| match arena.get(id) {
        ExprNode::Var(v) => Some((*v, 1.0)),
        ExprNode::Linear { coeffs, constant } if *constant == 0.0 && coeffs.len() == 1 => {
            Some(coeffs[0])
        }
        _ => None,
    };
    if let (Some((left, a)), Some((right, b))) = (monomial(lhs), monomial(rhs)) {
        let c = product(a, b).ok()?;
        let h = c;
        let (a, b) = if left.0 >= right.0 { (left, right) } else { (right, left) };
        let quadratic = if h == 0.0 { Vec::new() } else { vec![(a, b, h)] };
        return Some(push_quadratic(
            arena,
            QuadraticTerms::from_canonical_parts(quadratic, Vec::new(), 0.0),
        ));
    }

    let count = |id| match arena.get(id) {
        ExprNode::Linear { coeffs, .. } => Some(coeffs.len()),
        ExprNode::Var(_) => Some(1),
        _ => None,
    };
    let (n, m) = (count(lhs)?, count(rhs)?);
    if n == 0 || m == 0 || n.saturating_mul(m) > MAX_EAGER_COEFFICIENTS {
        return None;
    }
    let left = as_linear(arena, lhs, false)?;
    let right = as_linear(arena, rhs, false)?;
    let result = expand_product((&left.coeffs, left.constant), (&right.coeffs, right.constant));
    drop(left);
    drop(right);

    Some(push_quadratic(arena, result?))
}

/// Expand `(sum a*x + p)(sum b*y + q)` into one coefficient set.
#[inline(never)]
fn expand_product(
    (left, p): (&[(VarId, f64)], f64),
    (right, q): (&[(VarId, f64)], f64),
) -> Option<QuadraticTerms> {
    let mut delta = Accumulator { constant: product(p, q).ok()?, ..Accumulator::default() };
    for &(v, a) in left {
        delta.add_linear(v, product(a, q).ok()?).ok()?;
    }

    for &(v, b) in right {
        delta.add_linear(v, product(b, p).ok()?).ok()?;
    }

    for &(a, x) in left {
        for &(b, y) in right {
            delta.add_quadratic(a, b, product(x, y).ok()?).ok()?;
        }
    }

    Some(delta.into_terms())
}

fn scale_product(
    arena: &mut (impl ArenaAccess + ?Sized),
    lhs: crate::ExprId,
    rhs: crate::ExprId,
) -> Option<crate::ExprId> {
    let (q, scale) = match (arena.get(lhs), arena.get(rhs)) {
        (ExprNode::Quadratic(q), ExprNode::Const(c))
        | (ExprNode::Const(c), ExprNode::Quadratic(q)) => (q, *c),
        _ => return None,
    };
    finite(scale).ok()?;
    let constant = product(q.constant(), scale).ok()?;
    let mut linear = q.linear().to_vec();
    let mut quadratic = q.quadratic().to_vec();
    for (_, c) in &mut linear {
        *c = product(*c, scale).ok()?;
    }
    for (_, _, h) in &mut quadratic {
        *h = product(*h, scale).ok()?;
    }

    linear.retain(|&(_, c)| c != 0.0);
    quadratic.retain(|&(_, _, h)| h != 0.0);

    Some(push_quadratic(arena, QuadraticTerms::from_canonical_parts(quadratic, linear, constant)))
}
pub(crate) fn sum_numeric(
    arena: &mut (impl ArenaAccess + ?Sized),
    ids: &[crate::ExprId],
) -> Option<crate::ExprId> {
    let mut count = 0usize;
    let mut quadratic = false;
    for &id in ids {
        let node = arena.get(id);
        quadratic |= matches!(node, ExprNode::Quadratic(_));
        count = count.saturating_add(leaf_count(node));
        if count > MAX_EAGER_COEFFICIENTS {
            return None;
        }
    }
    if !quadratic {
        return None;
    }
    let leaves = ids.iter().map(|&id| numeric_leaf(arena.get(id)).map(|leaf| (leaf, 1.0)));
    let terms = sum_leaves(leaves)?;
    Some(push_quadratic(arena, terms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExprArena, evaluate};

    #[test]
    fn repeated_products_allocate_by_output_support() {
        for (weight, left_coefficient, right_coefficient, expected) in [
            (0.0, 1.0, 1.0, 0),
            (-0.0, 1.0, 1.0, 0),
            (1.0, 0.0, 1.0, 0),
            (1.0, 1e-200, 1e-200, 0),
            (1e-200, 1e-200, 1.0, 0),
            (1.0, 1e-160, 1e-160, 1),
            (1.0, 2.0, 3.0, 1),
        ] {
            let mut raw = crate::ExprArena::new();
            let left = raw.linear(vec![(VarId(0), left_coefficient)], 0.0);
            let right = raw.linear(vec![(VarId(1), right_coefficient)], 0.0);
            let arena = ExprArenaCell::new(raw);
            let left = Expr::new(left, &arena).into_affine().unwrap();
            let right = Expr::new(right, &arena).into_affine().unwrap();
            let mut builder = QuadraticBuilder::new(&arena);
            let mut reference = Reference::default();
            let coefficients = |v, c| [(VarId(v), c)];
            let (left_terms, right_terms) =
                (coefficients(0, left_coefficient), coefficients(1, right_coefficient));
            let left_terms = crate::LinearTerms::borrowed(&left_terms, 0.0);
            let right_terms = crate::LinearTerms::borrowed(&right_terms, 0.0);
            for _ in 0..1024 {
                builder.add_product(weight, &left, &right).unwrap();
                ordered_product_reference(&mut reference, weight, &left_terms, &right_terms)
                    .unwrap();
            }
            assert_accumulator_bits(&builder.coefficients, &reference);
            assert_eq!(builder.coefficients.merged().1.len(), expected);
            assert_eq!(builder.coefficients.linear.capacity(), 0);
            if expected == 0 {
                assert_eq!(builder.coefficients.quadratic.capacity(), 0);
            }
            assert!(builder.coefficients.quadratic.capacity() <= 2 * COMPACT_THRESHOLD);
        }
    }

    #[test]
    fn repeated_sums_stay_bounded_for_duplicates_cancellation_and_segment_reuse() {
        for distinct in [1, 16, 28, 29, 56, 112, 113, 224, 448, 1024] {
            for offsets in [false, true] {
                let arena = ExprArenaCell::new(crate::ExprArena::new());
                let factors: Vec<_> = (0..distinct)
                    .map(|i| {
                        let x = Expr::from_var(&arena, VarId(i));
                        if offsets { x + 1.0 } else { x.into_affine().unwrap() }
                    })
                    .collect();
                let constant = if offsets { 1.0 } else { 0.0 };
                let y = Expr::from_var(&arena, VarId(distinct));
                let right = if offsets { y + 1.0 } else { y.into_affine().unwrap() };
                let right_coefficients = [(VarId(distinct), 1.0)];
                let right_terms = crate::LinearTerms::borrowed(&right_coefficients, constant);
                let mut builder = QuadraticBuilder::new(&arena);

                for adjacent in [false, true] {
                    let mut reference = Reference::default();
                    for i in 0..4096 {
                        let index =
                            usize::try_from(if adjacent { i / 2 } else { i } % distinct).unwrap();
                        let negative = if adjacent { i % 2 == 1 } else { i >= 2048 };
                        let weight = if negative { -1.0 } else { 1.0 };
                        builder.add_product(weight, &factors[index], &right).unwrap();
                        let left = [(VarId(u32::try_from(index).unwrap()), 1.0)];
                        let left = crate::LinearTerms::borrowed(&left, constant);
                        ordered_product_reference(&mut reference, weight, &left, &right_terms)
                            .unwrap();
                        // Compaction bounds the buffers.
                        let bound =
                            4 * (usize::try_from(distinct).unwrap() + 1).max(COMPACT_THRESHOLD);
                        assert!(builder.coefficients.linear.capacity() <= bound);
                        assert!(builder.coefficients.quadratic.capacity() <= bound);
                    }
                    assert_accumulator_bits(&builder.coefficients, &reference);
                    let (linear, quadratic, constant) = reference.merged();
                    let actual = builder.build_terms();
                    assert_eq!(actual.linear(), linear);
                    assert_eq!(actual.quadratic(), quadratic);
                    assert_eq!(actual.constant().to_bits(), constant.to_bits());
                }
            }
        }
    }

    #[test]
    fn rejected_products_do_not_reserve_or_change_pending_coefficients() {
        let arena = ExprArenaCell::new(crate::ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0)).into_affine().unwrap();
        let mut builder = QuadraticBuilder::new(&arena);
        for i in 0..28 {
            builder.add_monomial_raw(1.0, VarId(i), VarId(i)).unwrap();
        }

        let capacity = builder.coefficients.quadratic.capacity();
        for weight in [f64::NAN, f64::INFINITY] {
            assert_eq!(
                builder.add_product(weight, &x, &x).unwrap_err(),
                QuadraticBuildError::NonFiniteInput
            );
            assert_eq!(builder.coefficients.quadratic.len(), 28);
            assert_eq!(builder.coefficients.quadratic.capacity(), capacity);
        }

        let other = ExprArenaCell::new(crate::ExprArena::new());
        let foreign = Expr::from_var(&other, VarId(0)).into_affine().unwrap();
        assert_eq!(
            builder.add_product(0.0, &x, &foreign).unwrap_err(),
            QuadraticBuildError::ForeignArena
        );
        assert_eq!(builder.coefficients.quadratic.capacity(), capacity);
    }
    #[test]
    fn finish_preserves_sparse_and_cancelled_support_and_reuses_capacity() {
        for capacity in [16, 4096] {
            for cancelled in [0, 8, 16] {
                let mut acc = Accumulator::default();
                acc.linear.reserve(capacity);
                acc.quadratic.reserve(capacity);
                let capacities = (acc.linear.capacity(), acc.quadratic.capacity());
                for i in (0..16).rev() {
                    let v = VarId(i);
                    let c = if i == 15 { f64::from_bits(1) } else { 1.0 };
                    acc.add_linear(v, c).unwrap();
                    acc.add_quadratic(v, v, c).unwrap();
                    if i < cancelled {
                        acc.add_linear(v, -c).unwrap();
                        acc.add_quadratic(v, v, -c).unwrap();
                    }
                }
                acc.constant = 3.0;
                let terms = acc.finish();
                let expected: Vec<_> = (cancelled..16)
                    .map(|i| (VarId(i), if i == 15 { f64::from_bits(1) } else { 1.0 }))
                    .collect();
                assert_eq!(terms.linear(), expected);
                assert_eq!(
                    terms.quadratic(),
                    expected.iter().map(|&(v, c)| (v, v, c)).collect::<Vec<_>>()
                );
                assert_eq!(terms.constant(), 3.0);
                assert!(acc.linear.capacity() >= capacities.0);
                assert!(acc.quadratic.capacity() >= capacities.1);
                assert!(acc.linear.is_empty() && acc.quadratic.is_empty());

                let empty = acc.finish();
                assert!(empty.linear().is_empty() && empty.quadratic().is_empty());
                assert_eq!(empty.constant(), 0.0);

                acc.add_linear(VarId(42), 2.0).unwrap();
                assert_eq!(acc.finish().linear(), [(VarId(42), 2.0)]);
            }
        }
    }

    #[test]
    fn unique_merge_initializes_only_the_needed_index() {
        for quadratic_first in [false, true] {
            let mut left = QuadraticTerms::from_coefficients(
                (0..64).map(|i| (VarId(i), VarId(i), 3.0)).collect(),
                (0..64).map(|i| (VarId(i), 2.0)).collect(),
                2.0,
            )
            .unwrap();
            let mut slots = QuadraticSlots::default();

            merge_unique(&mut left, &mut slots, NumericLeaf::Affine(&[], 3.0), 1.0).unwrap();
            assert!(!slots.linear_initialized && !slots.quadratic_initialized);
            assert_eq!(slots.linear.capacity(), 0);
            assert_eq!(slots.quadratic.capacity(), 0);

            let first = QuadraticTerms::from_coefficients(
                if quadratic_first { vec![(VarId(0), VarId(0), 1.0)] } else { vec![] },
                if quadratic_first { vec![] } else { vec![(VarId(0), 1.0)] },
                0.0,
            )
            .unwrap();
            let leaf = if quadratic_first {
                NumericLeaf::Quadratic(&first)
            } else {
                NumericLeaf::Affine(first.linear(), 0.0)
            };

            merge_unique(&mut left, &mut slots, leaf, 1.0).unwrap();
            assert_eq!(slots.linear_initialized, !quadratic_first);
            assert_eq!(slots.quadratic_initialized, quadratic_first);
            if quadratic_first {
                assert_eq!(slots.linear.capacity(), 0);
            } else {
                assert_eq!(slots.quadratic.capacity(), 0);
            }

            let mixed = QuadraticTerms::from_coefficients(
                vec![(VarId(1), VarId(1), -3.0), (VarId(64), VarId(64), 5.0)],
                vec![(VarId(1), -2.0), (VarId(64), 4.0)],
                0.0,
            )
            .unwrap();
            merge_unique(&mut left, &mut slots, NumericLeaf::Quadratic(&mixed), 1.0).unwrap();
            merge_unique(&mut left, &mut slots, NumericLeaf::Quadratic(&mixed), 1.0).unwrap();
            assert!(slots.linear_initialized && slots.quadratic_initialized);

            let mut expected_linear: Vec<_> = (0..64).map(|i| (VarId(i), 2.0)).collect();
            expected_linear[0].1 += if quadratic_first { 0.0 } else { 1.0 };
            expected_linear[1].1 = -2.0;
            expected_linear.push((VarId(64), 8.0));
            let mut expected_quadratic: Vec<_> =
                (0..64).map(|i| (VarId(i), VarId(i), 3.0)).collect();
            expected_quadratic[0].2 += if quadratic_first { 1.0 } else { 0.0 };
            expected_quadratic[1].2 = -3.0;
            expected_quadratic.push((VarId(64), VarId(64), 10.0));
            assert_eq!(left.linear(), expected_linear);
            assert_eq!(left.quadratic(), expected_quadratic);
            assert_eq!(left.constant().to_bits(), 5.0_f64.to_bits());
        }
    }

    #[test]
    fn unique_merge_accepts_any_affine_order_and_folds_duplicates() {
        let start = || {
            QuadraticTerms::from_coefficients(
                vec![(VarId(0), VarId(0), 1.0)],
                vec![(VarId(1), 1.0), (VarId(2), 3.0)],
                0.5,
            )
            .unwrap()
        };
        let (one, two, three) = ((VarId(1), 4.0), (VarId(2), 1.5), (VarId(3), 5.0));
        for coeffs in [
            &[one, two, three][..],
            &[three, two, one],
            &[two, three, one],
            &[three, (VarId(2), 1.0), (VarId(2), 0.5), one],
            &[(VarId(3), 2.0), two, one, (VarId(3), 3.0)],
        ] {
            let mut left = start();
            let mut slots = QuadraticSlots::default();
            merge_unique(&mut left, &mut slots, NumericLeaf::Affine(coeffs, 2.0), -2.0).unwrap();

            let mut linear = left.linear().to_vec();
            linear.sort_by_key(|&(v, _)| v.0);
            assert_eq!(linear, [(VarId(1), -7.0), (VarId(3), -10.0)], "{coeffs:?}");
            assert_eq!(left.quadratic(), start().quadratic());
            assert_eq!(left.constant().to_bits(), (-3.5_f64).to_bits());
        }

        let overflow = [(VarId(3), 1e308), (VarId(3), 1e308), (VarId(1), 1.0)];
        let mut left = start();
        let mut slots = QuadraticSlots::default();
        assert!(
            merge_unique(&mut left, &mut slots, NumericLeaf::Affine(&overflow, 2.0), 1.0).is_none()
        );
        assert_eq!(left.linear(), start().linear());
        assert_eq!(left.quadratic(), start().quadratic());
        assert_eq!(left.constant().to_bits(), 0.5_f64.to_bits());
    }

    #[test]
    fn scaling_removals_reset_partially_initialized_indices() {
        for quadratic_first in [false, true] {
            let tiny = f64::from_bits(1);
            let mut left = QuadraticTerms::from_coefficients(
                vec![(VarId(0), VarId(0), tiny), (VarId(1), VarId(1), 6.0)],
                vec![(VarId(0), tiny), (VarId(1), 4.0)],
                0.0,
            )
            .unwrap();
            let mut slots = QuadraticSlots::default();
            let quadratic =
                QuadraticTerms::from_coefficients(vec![(VarId(1), VarId(1), 2.0)], vec![], 0.0)
                    .unwrap();
            let first = if quadratic_first {
                NumericLeaf::Quadratic(&quadratic)
            } else {
                NumericLeaf::Var(VarId(1))
            };
            merge_unique(&mut left, &mut slots, first, 1.0).unwrap();
            scale_unique(&mut left, &mut slots, 0.5).unwrap();
            assert!(!slots.linear_initialized && !slots.quadratic_initialized);
            assert_eq!(slots.linear.capacity(), 0);
            assert_eq!(slots.quadratic.capacity(), 0);

            merge_unique(&mut left, &mut slots, NumericLeaf::Var(VarId(1)), 1.0).unwrap();
            assert!(!slots.quadratic_initialized);

            merge_unique(&mut left, &mut slots, NumericLeaf::Quadratic(&quadratic), 1.0).unwrap();
            assert_eq!(left.linear(), [(VarId(1), if quadratic_first { 3.0 } else { 3.5 })]);
            assert_eq!(
                left.quadratic(),
                [(VarId(1), VarId(1), if quadratic_first { 6.0 } else { 5.0 })]
            );
        }
    }

    impl Accumulator {
        #[expect(clippy::type_complexity, reason = "test-only view")]
        fn merged(&self) -> (Vec<(VarId, f64)>, Vec<(VarId, VarId, f64)>, f64) {
            let mut copy = self.clone();
            copy.compact();
            (copy.linear.entries, copy.quadratic.entries, copy.constant)
        }
    }

    #[derive(Debug, Default)]
    struct Reference {
        linear: std::collections::BTreeMap<u32, f64>,
        quadratic: std::collections::BTreeMap<(u32, u32), f64>,
        constant: f64,
    }

    impl Reference {
        fn add_linear(&mut self, v: VarId, c: f64) -> Result<(), QuadraticBuildError> {
            finite(c)?;
            if c != 0.0 {
                let current = self.linear.get(&v.0).copied().unwrap_or(0.0);
                self.linear.insert(v.0, sum(current, c)?);
            }
            Ok(())
        }

        fn add_quadratic(&mut self, a: VarId, b: VarId, c: f64) -> Result<(), QuadraticBuildError> {
            finite(c)?;
            if c != 0.0 {
                let key = (a.0.min(b.0), a.0.max(b.0));
                let current = self.quadratic.get(&key).copied().unwrap_or(0.0);
                self.quadratic.insert(key, sum(current, c)?);
            }
            Ok(())
        }

        fn merge(&mut self, other: &mut Self) -> Result<(), QuadraticBuildError> {
            let constant = sum(self.constant, other.constant)?;
            for (v, &c) in &other.linear {
                sum(self.linear.get(v).copied().unwrap_or(0.0), c)?;
            }
            for (pair, &h) in &other.quadratic {
                sum(self.quadratic.get(pair).copied().unwrap_or(0.0), h)?;
            }
            self.constant = constant;
            for (&v, &c) in &other.linear {
                *self.linear.entry(v).or_default() += c;
            }
            for (&pair, &h) in &other.quadratic {
                *self.quadratic.entry(pair).or_default() += h;
            }
            Ok(())
        }

        #[expect(clippy::type_complexity, reason = "test-only view")]
        fn merged(&self) -> (Vec<(VarId, f64)>, Vec<(VarId, VarId, f64)>, f64) {
            (
                self.linear
                    .iter()
                    .filter(|&(_, &c)| c != 0.0)
                    .map(|(&v, &c)| (VarId(v), c))
                    .collect(),
                self.quadratic
                    .iter()
                    .filter(|&(_, &h)| h != 0.0)
                    .map(|(&(b, a), &h)| (VarId(a), VarId(b), h))
                    .collect(),
                self.constant,
            )
        }
    }

    /// Frozen ordered expansion and merge from before scratch optimizations.
    fn ordered_product_reference(
        destination: &mut Reference,
        c: f64,
        left: &crate::LinearTerms<'_>,
        right: &crate::LinearTerms<'_>,
    ) -> Result<(), QuadraticBuildError> {
        finite(c)?;
        let mut scratch = Reference::default();
        let offset = product(c, finite(left.constant)?)?;
        scratch.constant = product(offset, finite(right.constant)?)?;

        for &(v, a) in left.coeffs.iter() {
            scratch.add_linear(v, product(product(c, finite(a)?)?, finite(right.constant)?)?)?;
        }
        for &(v, b) in right.coeffs.iter() {
            scratch.add_linear(v, product(offset, finite(b)?)?)?;
        }
        for &(a, x) in left.coeffs.iter() {
            let scaled = product(c, finite(x)?)?;
            for &(b, y) in right.coeffs.iter() {
                scratch.add_quadratic(a, b, product(scaled, finite(y)?)?)?;
            }
        }

        let constant = sum(destination.constant, scratch.constant)?;
        for (v, &value) in &scratch.linear {
            sum(destination.linear.get(v).copied().unwrap_or(0.0), value)?;
        }
        for (pair, &value) in &scratch.quadratic {
            sum(destination.quadratic.get(pair).copied().unwrap_or(0.0), value)?;
        }

        destination.constant = constant;
        for (&v, &value) in &scratch.linear {
            *destination.linear.entry(v).or_default() += value;
        }
        for (&pair, &value) in &scratch.quadratic {
            *destination.quadratic.entry(pair).or_default() += value;
        }

        Ok(())
    }

    #[expect(clippy::type_complexity, reason = "test-only view")]
    fn assert_merged_bits(
        actual: (Vec<(VarId, f64)>, Vec<(VarId, VarId, f64)>, f64),
        expected: (Vec<(VarId, f64)>, Vec<(VarId, VarId, f64)>, f64),
    ) {
        let bits =
            |(linear, quadratic, constant): (Vec<(VarId, f64)>, Vec<(VarId, VarId, f64)>, f64)| {
                (
                    linear.into_iter().map(|(v, c)| (v, c.to_bits())).collect::<Vec<_>>(),
                    quadratic.into_iter().map(|(a, b, h)| (a, b, h.to_bits())).collect::<Vec<_>>(),
                    constant.to_bits(),
                )
            };
        assert_eq!(bits(actual), bits(expected));
    }

    fn assert_accumulator_bits(actual: &Accumulator, expected: &Reference) {
        assert_merged_bits(actual.merged(), expected.merged());
    }

    #[test]
    fn product_scratch_matches_original_order_and_atomic_errors() {
        let mut random = 0x1234_5678_9abc_def0_u64;
        let values = [0.0, -0.0, 0.1, 0.3, -0.7, 1.1, f64::from_bits(1), 1e-200, 1e150];
        for n in [8_u32, 32, 33, 64, 256] {
            for layout in 0..4 {
                let coeffs: Vec<_> = (0..n)
                    .map(|i| {
                        random = random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        let variable = match layout {
                            0 => i,
                            1 => n - i - 1,
                            2 => i % 16,
                            _ => (i * 17) % n,
                        };
                        (VarId(variable), values[(random >> 32) as usize % values.len()])
                    })
                    .collect();

                for (weight, offset) in [(0.1, 0.3), (-0.7, -0.0), (0.0, 1.0), (1e200, 0.0)] {
                    let mut raw = ExprArena::new();
                    let id = raw.linear(coeffs.clone(), offset);
                    let separate = raw.linear(coeffs.clone(), offset);
                    let arena = ExprArenaCell::new(raw);
                    let left = Expr::new(id, &arena).into_affine().unwrap();
                    for right_id in [id, separate] {
                        let right = Expr::new(right_id, &arena).into_affine().unwrap();
                        let terms = crate::LinearTerms::borrowed(&coeffs, offset);
                        let mut builder = QuadraticBuilder::with_capacity(&arena, 16, 64);
                        let mut expected = Reference::default();
                        for _ in 0..3 {
                            let reference =
                                ordered_product_reference(&mut expected, weight, &terms, &terms);
                            let actual = builder.add_product(weight, &left, &right).map(|_| ());
                            assert_eq!(actual, reference, "n={n}, layout={layout}, c={weight}");
                            assert_accumulator_bits(&builder.coefficients, &expected);
                        }

                        builder.build_terms();
                        expected = Reference::default();
                        let reference =
                            ordered_product_reference(&mut expected, 0.1, &terms, &terms);
                        assert_eq!(builder.add_product(0.1, &left, &right).map(|_| ()), reference);

                        assert_accumulator_bits(&builder.coefficients, &expected);
                        builder.clear();
                        assert_accumulator_bits(&builder.coefficients, &Reference::default());
                    }
                }
            }
        }
    }

    #[test]
    fn square_failures_leave_pending_coefficients_and_allow_reuse() {
        for (weight, large, error) in [
            (2.0, f64::MAX, QuadraticBuildError::ProductOverflow),
            (1.0, 1e200, QuadraticBuildError::ProductOverflow),
            (1.0, 1e154, QuadraticBuildError::AccumulationOverflow),
            (0.0, f64::NAN, QuadraticBuildError::NonFiniteInput),
            (0.0, f64::INFINITY, QuadraticBuildError::NonFiniteInput),
        ] {
            let mut raw = ExprArena::new();
            let bad = raw.linear((0..32).map(|i| (VarId(i), large)).collect(), 0.0);
            let good = raw.linear((0..32).map(|i| (VarId(i), 0.3)).collect(), -0.0);
            let arena = ExprArenaCell::new(raw);
            let bad = Expr::new(bad, &arena).into_affine().unwrap();
            let good = Expr::new(good, &arena).into_affine().unwrap();

            let mut builder = QuadraticBuilder::new(&arena);
            builder.add_constant(7.0).unwrap();
            builder.add_linear_raw(3.0, VarId(0)).unwrap();
            assert_eq!(builder.add_product(weight, &bad, &bad).unwrap_err(), error);

            let mut expected = Reference { constant: 7.0, ..Reference::default() };
            expected.add_linear(VarId(0), 3.0).unwrap();
            assert_accumulator_bits(&builder.coefficients, &expected);

            let coeffs: Vec<_> = (0..32).map(|i| (VarId(i), 0.3)).collect();
            let terms = crate::LinearTerms::borrowed(&coeffs, -0.0);
            ordered_product_reference(&mut expected, 0.1, &terms, &terms).unwrap();
            builder.add_product(0.1, &good, &good).unwrap();
            assert_accumulator_bits(&builder.coefficients, &expected);
        }
    }

    #[test]
    fn merges_validate_every_destination_before_any_change() {
        let mut destination = Accumulator::default();
        destination.add_quadratic(VarId(0), VarId(0), f64::MAX).unwrap();
        let mut scratch = Accumulator::default();
        scratch.add_linear(VarId(1), 2.0).unwrap();
        scratch.add_quadratic(VarId(0), VarId(0), f64::MAX).unwrap();
        assert_eq!(destination.merge(&mut scratch), Err(QuadraticBuildError::AccumulationOverflow));
        assert_eq!(*destination.linear, []);
        assert_eq!(scratch.linear.len(), 1, "a failed merge must not transfer entries");
        assert_eq!(destination.merged().1, [(VarId(0), VarId(0), f64::MAX)]);

        destination.clear();
        scratch.constant = -0.0;
        destination.merge(&mut scratch).unwrap();
        assert_eq!(destination.constant.to_bits(), 0.0_f64.to_bits());
        assert_eq!(destination.merged().0, [(VarId(1), 2.0)]);
        assert_eq!(*scratch.linear, []);
        assert_eq!(*scratch.quadratic, []);
    }

    #[test]
    fn near_overflow_inputs_switch_to_exact_insertion_and_back() {
        let mut acc = Accumulator::default();
        acc.add_linear(VarId(0), f64::MAX).unwrap();
        acc.add_linear(VarId(1), f64::MAX).unwrap();
        assert!(acc.linear.exact);
        assert_eq!(
            acc.add_linear(VarId(0), f64::MAX),
            Err(QuadraticBuildError::AccumulationOverflow)
        );

        acc.add_linear(VarId(0), -f64::MAX).unwrap();
        acc.add_linear(VarId(1), -f64::MAX).unwrap();
        acc.add_linear(VarId(2), 1.0).unwrap();
        acc.add_linear(VarId(2), 2.0).unwrap();
        assert_eq!(acc.linear.len(), 3);
        assert_eq!(
            (0..3).map(|i| acc.linear.coefficient_at(i)).collect::<Vec<_>>(),
            [0.0, 0.0, 3.0]
        );

        // Compaction finds a fb.
        acc.linear.compact();
        assert!(!acc.linear.exact);
        assert_eq!(acc.linear.magnitude, 3.0);

        acc.add_linear(VarId(2), 1.0).unwrap();
        assert_eq!(acc.linear.len(), 2);
        assert_eq!(acc.finish().linear(), [(VarId(2), 4.0)]);
    }

    #[test]
    fn exact_mode_matches_running_sums_for_insertions_and_merges() {
        let values = [f64::MAX, -f64::MAX, 0.75 * f64::MAX, 1.0, -0.5, 1e300, -1e300];
        for merge_every in [0, 3, 17] {
            let mut acc = Accumulator::default();
            let mut scratch = Accumulator::default();
            let mut reference = Reference::default();
            let mut pending = Reference::default();
            for i in 0..5_000_usize {
                let v = VarId(u32::try_from(i * 7 % 37).unwrap());
                let w = VarId(u32::try_from(i * 5 % 11).unwrap());
                let c = values[i * 3 % values.len()];
                if merge_every == 0 {
                    assert_eq!(acc.add_linear(v, c), reference.add_linear(v, c));
                    assert_eq!(acc.add_quadratic(v, w, c), reference.add_quadratic(v, w, c));

                    continue;
                }
                let staged = scratch.add_linear(v, c).and(scratch.add_quadratic(v, w, c));
                let expected = pending.add_linear(v, c).and(pending.add_quadratic(v, w, c));
                assert_eq!(staged, expected);

                if staged.is_err() {
                    scratch.clear();
                    pending = Reference::default();
                } else if i % merge_every == 0 {
                    assert_eq!(acc.merge(&mut scratch), reference.merge(&mut pending));
                    scratch.clear();
                    pending = Reference::default();
                }
            }

            assert_accumulator_bits(&acc, &reference);
            assert!(acc.linear.len() <= 2 * 37_usize.max(COMPACT_THRESHOLD));
        }
    }

    #[test]
    fn duplicate_variable_leaves_round_like_the_unfused_operators() {
        let mut raw = ExprArena::new();
        let first = raw.linear(vec![(VarId(0), 0.1)], 0.0);
        let duplicate = raw.linear(vec![(VarId(0), 0.2), (VarId(0), 0.3)], 0.0);
        let arena = ExprArenaCell::new(raw);
        let first = Expr::<crate::Dynamic>::new(first, &arena);
        let duplicate = Expr::<crate::Dynamic>::new(duplicate, &arena);
        assert_ne!(((0.1 + 0.2) + 0.3_f64).to_bits(), (0.1 + (0.2 + 0.3_f64)).to_bits());

        for scale in [1.0, 3.0] {
            let mut builder = QuadraticBuilder::new(&arena);
            builder.begin_term();
            assert_eq!(builder.add_numeric_leaf(1.0, &first), Ok(true));
            assert_eq!(builder.add_numeric_leaf(scale, &duplicate), Ok(true));
            assert!(builder.end_term(true));

            let fused = builder.build_terms();
            let unfused = first.clone() + scale * duplicate.clone();
            let mut reference = QuadraticBuilder::new(&arena);
            reference.add_quadratic(1.0, &unfused).unwrap();
            let unfused = reference.build_terms();
            assert_eq!(fused.linear().len(), 1);
            assert_eq!(fused.linear()[0].1.to_bits(), unfused.linear()[0].1.to_bits());
        }
    }

    #[test]
    fn merges_compact_the_source_without_indexing_and_keep_it_usable() {
        let mut destination = Accumulator::default();
        destination.add_linear(VarId(0), f64::MAX).unwrap();
        let mut scratch = Accumulator::default();
        let mut pending = Reference::default();
        for (v, c) in [(0, f64::MAX), (1, f64::MAX), (1, -f64::MAX), (2, 1.0)] {
            scratch.add_linear(VarId(v), c).unwrap();
            pending.add_linear(VarId(v), c).unwrap();
        }
        assert!(scratch.linear.exact);
        assert_eq!(destination.merge(&mut scratch), Err(QuadraticBuildError::AccumulationOverflow));
        assert!(scratch.linear.slots.is_empty() && !scratch.linear.exact);

        for (v, c) in [(0, -f64::MAX), (1, f64::MAX), (3, 2.0)] {
            assert_eq!(scratch.add_linear(VarId(v), c), pending.add_linear(VarId(v), c));
        }

        assert_accumulator_bits(&scratch, &pending);
    }

    #[test]
    fn distinct_keys_skip_the_index_and_repeats_build_it() {
        let mut acc = Accumulator::default();
        for i in 0..4096 {
            acc.add_linear(VarId(i), 1.0).unwrap();
        }
        assert!(acc.linear.slots.is_empty(), "no repeats: the first index is dropped");

        let period = u32::try_from(COMPACT_THRESHOLD).unwrap();
        let mut periodic = Accumulator::default();
        for i in 0..period {
            periodic.add_linear(VarId(i), 1.0).unwrap();
        }
        assert_eq!(periodic.linear.slots.len(), COMPACT_THRESHOLD, "the first compaction indexes");

        for i in 0..4 * period {
            periodic.add_linear(VarId(i % period), 1.0).unwrap();
        }
        assert_eq!(
            periodic.linear.len(),
            COMPACT_THRESHOLD,
            "repeats with that period stay in place"
        );

        let mut repeated = Accumulator::default();
        for i in 0..4096 {
            repeated.add_linear(VarId(i % 16), 1.0).unwrap();
        }
        assert_eq!(repeated.linear.slots.len(), 16);
        assert_eq!(repeated.linear.len(), 16, "repeats update the indexed prefix in place");
    }

    #[test]
    fn unique_products_expand_without_scratch_compaction_and_index_on_adoption() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let coeffs: Vec<_> = (0..64).map(|i| (VarId(i), 1.0 + f64::from(i))).collect();
        let expression: Expr<'_, Affine> =
            Expr::build(&arena, |a| a.push(ExprNode::Linear { coeffs, constant: 0.0 }));
        let x = Expr::from_var(&arena, VarId(3));

        let mut builder = QuadraticBuilder::new(&arena);
        builder.add_product(1.0, &expression, &expression).unwrap();
        assert_eq!(builder.coefficients.quadratic.len(), 64 * 65 / 2);
        assert!(builder.coefficients.quadratic.slots.is_empty());

        let before = builder.coefficients.quadratic.len();
        builder.add_product(1.0, &x, &x).unwrap();
        assert_eq!(builder.coefficients.quadratic.slots.len(), before);
        assert_eq!(builder.coefficients.quadratic.len(), before, "updated in place");
    }

    #[test]
    fn compaction_preserves_insertion_order_sums_and_bounds_duplicates() {
        let mut acc = Accumulator::default();
        let mut reference = Reference::default();
        let values = [0.1, 0.2, -0.3, 1e-300, 7.0, -7.0, 1e16, 1.0];
        for i in 0..20_000_usize {
            let v = VarId(u32::try_from(i * 7 % 37).unwrap());
            let w = VarId(u32::try_from(i * 11 % 29).unwrap());
            let c = values[i % values.len()];
            acc.add_linear(v, c).unwrap();
            acc.add_quadratic(v, w, c).unwrap();
            reference.add_linear(v, c).unwrap();
            reference.add_quadratic(v, w, c).unwrap();
            assert!(acc.linear.len() <= 2 * 37_usize.max(COMPACT_THRESHOLD));
            assert!(acc.quadratic.len() <= 2 * (37_usize * 29).max(COMPACT_THRESHOLD));
        }

        assert_accumulator_bits(&acc, &reference);
    }

    #[test]
    fn square_cross_products_are_not_doubled() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let coeffs: Vec<_> = (0..32).map(|i| (VarId(i), if i == 0 { 0.1 } else { 0.3 })).collect();
        let expression: Expr<'_, Affine> =
            Expr::build(&arena, |a| a.push(ExprNode::Linear { coeffs, constant: 0.0 }));
        let mut builder = QuadraticBuilder::new(&arena);
        builder.add_product(0.1, &expression, &expression).unwrap();
        let first = (0.1_f64 * 0.1) * 0.3;
        let second = (0.1_f64 * 0.3) * 0.1;
        assert_ne!((first + second).to_bits(), (2.0 * first).to_bits());

        let (_, quadratic, _) = builder.coefficients.merged();
        let entry = quadratic.iter().find(|&&(a, b, _)| (a, b) == (VarId(1), VarId(0))).unwrap();
        assert_eq!(entry.2.to_bits(), (first + second).to_bits());
    }

    #[test]
    fn duplicate_products_do_not_reserve_the_contribution_cartesian_product() {
        let mut raw = ExprArena::new();
        let id = raw.linear((0..256).map(|i| (VarId(i % 16), 1.0)).collect(), 0.0);
        let arena = ExprArenaCell::new(raw);
        let expression = Expr::new(id, &arena).into_affine().unwrap();
        let mut builder = QuadraticBuilder::with_capacity(&arena, 128, 256);
        let reserved_linear = builder.coefficients.linear.capacity();
        builder.add_product(1.0, &expression, &expression).unwrap();
        assert_eq!(builder.coefficients.linear.capacity(), reserved_linear);
        assert_eq!(builder.coefficients.quadratic.len(), 136);
        assert!(builder.coefficients.quadratic.capacity() < 1024);
        assert!(builder.scratch.quadratic.capacity() < 1024);
        assert_eq!(builder.square_scratch, [] as [f64; 0]);
        assert_eq!(triangular_len(0), Some(0));
        assert_eq!(triangular_len(256), Some(32_896));
        assert_eq!(triangular_len(usize::MAX), None);
    }

    #[test]
    fn empty_and_sparse_products_allocate_by_output_support() {
        for (weight, coefficient, first, count) in [
            (0.0, 1.0, 1.0, 0),
            (-0.0, 1.0, 1.0, 0),
            (1.0, 1e-200, 1e-200, 0),
            (1e-200, 1e-200, 1e-200, 0),
            (1.0, 0.0, 0.0, 0),
            (1.0, 1e-200, 1e-160, 1),
            (1.0, 0.0, 2.0, 1),
        ] {
            let coeffs: Vec<_> =
                (0..1024).map(|i| (VarId(i), if i == 0 { first } else { coefficient })).collect();
            let mut raw = ExprArena::new();
            let left = raw.linear(coeffs.clone(), 0.0);
            let separate = raw.linear(coeffs.clone(), 0.0);
            let arena = ExprArenaCell::new(raw);
            let left = Expr::new(left, &arena).into_affine().unwrap();

            for right_id in [left.id, separate] {
                let right = Expr::new(right_id, &arena).into_affine().unwrap();
                let mut builder = QuadraticBuilder::new(&arena);
                builder.add_product(weight, &left, &right).unwrap();
                let terms = crate::LinearTerms::borrowed(&coeffs, 0.0);
                let mut expected = Reference::default();
                ordered_product_reference(&mut expected, weight, &terms, &terms).unwrap();
                assert_accumulator_bits(&builder.coefficients, &expected);
                assert_eq!(builder.coefficients.quadratic.len(), count);
                assert_eq!(builder.coefficients.linear.capacity(), 0);
                assert_eq!(builder.scratch.linear.capacity(), 0);
                assert_eq!(builder.square_scratch.capacity(), 0);
                assert_eq!(builder.scratch.quadratic.capacity(), 0);
                if count == 0 {
                    assert_eq!(builder.coefficients.quadratic.capacity(), 0);
                } else {
                    assert!(builder.coefficients.quadratic.capacity() <= 4);
                }
            }
        }
    }

    #[test]
    fn sparse_product_fallback_preserves_validation_and_atomic_errors() {
        for (weight, large, invalid) in [
            (0.0, 1.0, Some(f64::NAN)),
            (0.0, 1.0, Some(f64::INFINITY)),
            (1.0, 1e200, Some(f64::NAN)),
            (1.0, 1e200, None),
            (1.0, 1e154, None),
        ] {
            let mut coeffs: Vec<_> =
                (0..1024).map(|i| (VarId(i), if i < 2 { large } else { 1e-200 })).collect();
            if let Some(value) = invalid {
                coeffs.last_mut().unwrap().1 = value;
            }

            let mut raw = ExprArena::new();
            let id = raw.linear(coeffs.clone(), 0.0);
            let arena = ExprArenaCell::new(raw);
            let expression = Expr::new(id, &arena).into_affine().unwrap();
            let mut builder = QuadraticBuilder::new(&arena);
            builder.add_constant(7.0).unwrap();
            builder.add_linear_raw(3.0, VarId(0)).unwrap();

            let mut expected = Reference { constant: 7.0, ..Reference::default() };
            expected.add_linear(VarId(0), 3.0).unwrap();
            let terms = crate::LinearTerms::borrowed(&coeffs, 0.0);
            let reference = ordered_product_reference(&mut expected, weight, &terms, &terms);
            assert!(reference.is_err());
            assert_eq!(
                builder.add_product(weight, &expression, &expression).map(|_| ()),
                reference
            );

            assert_accumulator_bits(&builder.coefficients, &expected);
            let good = Expr::from_var(&arena, VarId(0)) + 2.0;
            builder.add_product(0.0, &good, &good).unwrap();
            assert_accumulator_bits(&builder.coefficients, &expected);
        }
    }

    #[test]
    fn square_destination_overflow_is_atomic_after_successful_expansion() {
        let mut raw = ExprArena::new();
        let id = raw
            .linear((0..32).map(|i| (VarId(i), if i == 0 { 1e154 } else { 0.0 })).collect(), 0.0);
        let arena = ExprArenaCell::new(raw);
        let expression = Expr::new(id, &arena).into_affine().unwrap();

        let mut builder = QuadraticBuilder::new(&arena);
        builder.add_monomial_raw(f64::MAX, VarId(0), VarId(0)).unwrap();
        builder.add_constant(9.0).unwrap();
        assert_eq!(
            builder.add_product(1.0, &expression, &expression).unwrap_err(),
            QuadraticBuildError::AccumulationOverflow
        );

        let terms = builder.build_terms();
        assert_eq!(terms.constant(), 9.0);
        assert_eq!(terms.quadratic(), [(VarId(0), VarId(0), f64::MAX)]);

        builder.add_product(0.0, &expression, &expression).unwrap();
        assert_eq!(builder.build_terms().quadratic(), []);
    }

    #[test]
    fn checked_variable_insertions_need_no_arena_reads() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(42));
        let y = Expr::from_var(&arena, VarId(99));
        arena.reset_access_count();
        let dynamic = x.as_dynamic();
        let affine = y.into_affine().unwrap();
        let narrowed = dynamic.as_affine().unwrap();
        let mut builder = QuadraticBuilder::new(&arena);
        builder.add_linear(2.0, x).unwrap();
        builder.add_monomial(3.0, x, y).unwrap();
        builder.add_expr(4.0, &dynamic).unwrap();
        builder.add_term(5.0, &affine).unwrap();
        builder.add_product(6.0, &narrowed, &affine).unwrap();
        assert_eq!(arena.access_count(), 0);
        let terms = builder.build_terms();
        assert_eq!(terms.linear(), [(VarId(42), 6.0), (VarId(99), 5.0)]);
        assert_eq!(terms.quadratic(), [(VarId(99), VarId(42), 9.0)]);
    }

    #[test]
    fn compacted_variables_remain_available_without_arena_reads() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(42));
        let y = Expr::from_var(&arena, VarId(99));
        arena.reset_access_count();
        let compacted_x = x.compact();
        let compacted_y = y.as_dynamic().into_affine().unwrap().compact();
        assert_eq!(compacted_x.id(), x.id());
        assert_eq!(compacted_y.id(), y.id());

        let mut builder = QuadraticBuilder::new(&arena);
        assert_eq!(compacted_x.var_id(), Some(VarId(42)));
        assert_eq!(compacted_y.var_id(), Some(VarId(99)));
        builder.add_term(2.0, &compacted_x).unwrap();
        builder.add_expr(3.0, &compacted_y).unwrap();
        builder.add_product(4.0, &compacted_x, &compacted_y).unwrap();
        assert_eq!(arena.access_count(), 0);

        let terms = builder.build_terms();
        assert_eq!(terms.linear(), [(VarId(42), 2.0), (VarId(99), 3.0)]);
        assert_eq!(terms.quadratic(), [(VarId(99), VarId(42), 4.0)]);
    }

    #[test]
    fn checked_quadratic_copies_do_not_publish_the_source() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let source = x * x;
        let root = source.transient_id();
        let mut builder = QuadraticBuilder::new(&arena);
        arena.reset_access_count();
        builder.add_quadratic(2.0, &source).unwrap();
        assert_eq!(arena.access_count(), 1);

        let copied = builder.build_terms();
        let grown = source + x;
        assert_eq!(grown.id(), root);
        assert_eq!(copied.linear(), []);
        assert_eq!(copied.quadratic(), [(VarId(0), VarId(0), 2.0)]);
    }

    #[test]
    fn checked_quadratic_variable_inputs_need_no_arena_reads() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(42));
        let mut builder = QuadraticBuilder::new(&arena);
        arena.reset_access_count();
        builder.add_quadratic(2.0, x).unwrap();
        builder.add_quadratic(3.0, x.as_dynamic()).unwrap();
        assert_eq!(arena.access_count(), 0);
        assert_eq!(builder.build_terms().linear(), [(VarId(42), 5.0)]);
    }

    #[test]
    fn right_growing_sums_retain_the_larger_unique_destination() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let mut builder = QuadraticBuilder::new(&arena);
        for i in 0..64 {
            builder.add_monomial_raw(1.0, VarId(i), VarId(i)).unwrap();
        }
        let mut q = builder.build();
        let root = q.id;
        for _ in 0..4096 {
            q = x * x + q;
        }
        assert_eq!(q.id, root, "a small fresh left term must not absorb the growing right prefix");

        let q = x + q;
        assert_eq!(
            q.id, root,
            "a borrowed affine left input can also accumulate into the owned right root"
        );

        let alias = q.as_dynamic();
        let changed = x * x + q;
        assert_ne!(changed.id, root, "the larger destination must still respect permanent sealing");
        assert_eq!(
            crate::extract_quadratic(&arena.borrow(), alias.id())
                .unwrap()
                .hessian_entries()
                .collect::<Vec<_>>()[0]
                .2,
            8194.0
        );
    }

    #[test]
    fn consuming_conversions_preserve_ownership_and_borrowed_views_seal() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        for mode in 0..4 {
            let q = x * x;
            let root = q.id;
            let q = match mode {
                0 => q.into_dynamic(),
                1 => {
                    let q: Expr = q.into();
                    q.into_quadratic().unwrap().into_dynamic()
                }
                2 => q.into_nonlinear().into_quadratic().unwrap().into_dynamic(),
                _ => match q.into_classified() {
                    crate::ClassifiedExpr::Quadratic(q) => q.into_dynamic(),
                    _ => panic!("quadratic"),
                },
            };
            assert_eq!((q + x).id, root);
        }

        let q = x * x;
        let root = q.id;
        let alias = q.as_nonlinear();
        assert_ne!((q + x).id, root);
        assert_eq!(evaluate(&arena.borrow(), alias.id(), &&[2.0][..]).unwrap(), 4.0);
    }

    #[test]
    fn weighted_products_apply_the_weight_first_in_every_contribution() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let y = Expr::from_var(&arena, VarId(1));
        let mut builder = QuadraticBuilder::new(&arena);

        // Constant, left-linear, right-linear, and quadratic contributions.
        for (left, right) in [
            (
                Expr::constant(&arena, f64::MAX).as_dynamic(),
                Expr::constant(&arena, 2.0).as_dynamic(),
            ),
            ((f64::MAX * x).as_dynamic(), Expr::constant(&arena, 2.0).as_dynamic()),
            (Expr::constant(&arena, f64::MAX).as_dynamic(), (2.0 * y).as_dynamic()),
            ((f64::MAX * x).as_dynamic(), (2.0 * y).as_dynamic()),
        ] {
            builder
                .add_product(0.5, left.as_affine().unwrap(), right.as_affine().unwrap())
                .unwrap();
            let q = builder.build();
            let terms = crate::extract_quadratic(&arena.borrow(), q.id()).unwrap();
            assert_eq!(
                terms.constant()
                    + terms.linear().iter().map(|&(_, c)| c).sum::<f64>()
                    + terms
                        .hessian_entries()
                        .collect::<Vec<_>>()
                        .iter()
                        .map(|&(_, _, h)| h)
                        .sum::<f64>(),
                f64::MAX
            );
        }

        builder.add_product(1e200, 1e-200 * x, 1e-200 * y).unwrap();
        let q = builder.build();
        let terms = crate::extract_quadratic(&arena.borrow(), q.id()).unwrap();
        assert_eq!(terms.hessian_entries().collect::<Vec<_>>(), [(VarId(1), VarId(0), 1e-200)]);
    }

    #[test]
    fn failures_preserve_pending_coefficients_and_scratch_is_reusable() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let y = Expr::from_var(&arena, VarId(1));
        let mut builder = QuadraticBuilder::new(&arena);
        builder.add_constant(7.0).unwrap().add_linear(3.0, x).unwrap();
        assert_eq!(
            builder.add_product(f64::MAX, 2.0 * x, 0.5 * y).unwrap_err(),
            QuadraticBuildError::ProductOverflow
        );

        builder.add_linear(f64::MAX, y).unwrap();
        assert_eq!(
            builder.add_term(f64::MAX, x + y + 1.0).unwrap_err(),
            QuadraticBuildError::AccumulationOverflow
        );

        let q = builder.build();
        let terms = crate::extract_quadratic(&arena.borrow(), q.id()).unwrap();
        assert_eq!(terms.constant(), 7.0);
        assert_eq!(terms.linear(), [(VarId(0), 3.0), (VarId(1), f64::MAX)]);

        builder.add_constant(9.0).unwrap();
        builder.clear().add_constant(4.0).unwrap();
        let constant = builder.build();
        assert_eq!(
            crate::extract_quadratic(&arena.borrow(), constant.id()).unwrap().constant(),
            4.0
        );

        let zero = builder.build();
        assert_eq!(crate::extract_quadratic(&arena.borrow(), zero.id()).unwrap().constant(), 0.0);
    }

    #[test]
    fn checked_coefficients_normalize_and_preserve_subnormal_hessians() {
        let tiny = f64::from_bits(1);
        let terms = QuadraticTerms::from_coefficients(
            vec![
                (VarId(0), VarId(2), 3.0),
                (VarId(1), VarId(1), tiny),
                (VarId(2), VarId(0), -1.0),
                (VarId(0), VarId(0), 0.0),
            ],
            vec![(VarId(2), 1.0), (VarId(0), 2.0), (VarId(2), -1.0)],
            0.0,
        )
        .unwrap();
        assert!(terms.is_canonical());
        assert_eq!(terms.quadratic(), [(VarId(2), VarId(0), 2.0), (VarId(1), VarId(1), tiny)]);
        assert_eq!(terms.linear(), [(VarId(0), 2.0)]);

        for bad in [f64::NAN, f64::INFINITY] {
            assert!(
                QuadraticTerms::from_coefficients(vec![(VarId(0), VarId(0), bad)], Vec::new(), 0.0)
                    .is_err()
            );
        }
        assert_eq!(
            QuadraticTerms::from_coefficients(
                vec![(VarId(0), VarId(1), f64::MAX); 2],
                Vec::new(),
                0.0
            )
            .unwrap_err(),
            QuadraticBuildError::AccumulationOverflow
        );

        let arena = ExprArenaCell::new(ExprArena::new());
        let raw = arena.borrow_mut().push(ExprNode::Quadratic(std::sync::Arc::new(terms)));
        let summed: Expr = std::iter::once(Expr::new(raw, &arena)).sum();
        assert_eq!(summed.id, raw);

        let q = crate::extract_quadratic(&arena.borrow(), summed.id()).unwrap();
        assert_eq!(q.quadratic()[1].2.to_bits(), 1);

        let doubled: Expr =
            [Expr::new(raw, &arena), Expr::constant(&arena, 1.0).as_dynamic()].into_iter().sum();
        assert_eq!(
            crate::extract_quadratic(&arena.borrow(), doubled.id()).unwrap().quadratic()[1]
                .2
                .to_bits(),
            1
        );

        let scaled = Expr::new(raw, &arena) * 2.0;
        assert_eq!(
            crate::extract_quadratic(&arena.borrow(), scaled.id()).unwrap().quadratic()[1]
                .2
                .to_bits(),
            2
        );
    }

    #[test]
    fn raw_linear_inputs_are_normalized_in_both_addition_orders() {
        for reverse in [false, true] {
            for shared in [false, true] {
                let arena = ExprArenaCell::new(ExprArena::new());
                let x = Expr::from_var(&arena, VarId(0));
                let raw = arena
                    .borrow_mut()
                    .linear(vec![(VarId(2), 0.0), (VarId(0), 1.0), (VarId(0), 2.0)], 0.0);
                let q = x * x;
                let q = if shared { q.clone() } else { q };
                let sum =
                    if reverse { q + Expr::new(raw, &arena) } else { Expr::new(raw, &arena) + q };
                let snapshot = arena.borrow();
                let ExprNode::Quadratic(q) = snapshot.get(sum.id()) else {
                    panic!("direct quadratic")
                };
                assert!(q.is_canonical());
                assert_eq!(q.linear(), [(VarId(0), 3.0)]);
            }
        }
    }

    #[test]
    fn fresh_powers_sums_and_scaling_keep_unique_roots() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let two = Expr::constant(&arena, 2.0);
        for mode in 0..6 {
            let before = arena.with_ref(|a| a.len());
            let q = match mode {
                0 => x.square().into_dynamic(),
                1 => x.powi(2),
                2 => x.powf(2.0),
                3 => std::iter::once(x.powi(2)).sum(),
                4 => Expr::__sum_terms(std::iter::once(x.powi(2))).unwrap(),
                _ => x.pow(&two),
            };
            assert_eq!(arena.with_ref(|a| a.len()), before + 1);

            let root = q.id;
            let count = arena.with_ref(|a| a.len());
            let q = -(q * 2.0);
            let q = q + x;
            assert_eq!(q.id, root);
            assert_eq!(arena.with_ref(|a| a.len()), count);
        }
        let q: Expr = [x.powi(2), x.powi(2)].into_iter().sum();
        let root = q.id;
        assert_eq!((q + x).id, root);

        let original = x.powi(2);
        let id = original.id;
        let reused = original.powi(1);
        assert!(!reused.owned, "a borrowed identity power must not recover ownership");

        let _ = reused + x;
        assert_eq!(evaluate(&arena.borrow(), id, &&[3.0][..]).unwrap(), 9.0);
    }

    #[test]
    fn eager_sums_obey_the_coefficient_budget() {
        for count in [31, 32, 33, 4096] {
            let arena = ExprArenaCell::new(ExprArena::new());
            let x = Expr::from_var(&arena, VarId(0));
            let sum: Expr = (0..count).map(|_| x.powi(2)).sum();
            let snapshot = arena.borrow();
            assert_eq!(
                matches!(snapshot.get(sum.id()), ExprNode::Quadratic(_)),
                count <= MAX_EAGER_COEFFICIENTS
            );
        }
    }

    #[test]
    fn published_views_are_canonical_after_unordered_growth_cancellation_and_scaling() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let vars: Vec<_> = (0..64).map(|i| Expr::from_var(&arena, VarId(i))).collect();
        let mut q = vars[0] * vars[0];
        let root = q.id;
        for i in (1..64).rev() {
            q = q + vars[i] * vars[(i + 1) % 64] + vars[i];
        }
        q = q - vars[20] * vars[21] - vars[20];
        let q = -(q * 2.0);
        assert_eq!(q.id, root);

        let snapshot = arena.borrow();
        let ExprNode::Quadratic(terms) = snapshot.get(q.id()) else { panic!("compact quadratic") };
        assert!(terms.is_canonical());
        assert!(!terms.linear().iter().any(|&(v, _)| v == VarId(20)));
        assert!(
            !terms
                .hessian_entries()
                .collect::<Vec<_>>()
                .iter()
                .any(|&(a, b, _)| (a, b) == (VarId(21), VarId(20)))
        );
        assert!(std::ptr::eq(terms.linear().as_ptr(), terms.linear().as_ptr()));
    }

    #[test]
    fn failed_unique_scaling_does_not_change_the_original() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let q = (f64::MAX / 2.0) * x * x;
        let root = q.id;
        let result = q * 4.0;
        assert_ne!(result.id, root);

        let snapshot = arena.borrow();
        let ExprNode::Quadratic(before) = snapshot.get(root) else { panic!("compact quadratic") };
        assert_eq!(before.quadratic(), [(VarId(0), VarId(0), f64::MAX / 2.0)]);
    }

    #[test]
    fn builder_and_unique_accumulation_work_inside_a_fork() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let mut batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let mut forks = vec![arena.__with_fork(snapshot.clone(), || {
            let mut builder = QuadraticBuilder::new(&arena);
            builder.add_product(2.0, x, x).unwrap();
            let q = builder.build();
            let id = q.id;
            let q = -(q + x) * 2.0;
            assert_eq!(q.id, id);
            q.id()
        })];
        drop(snapshot);
        let remaps = batch.merge(&mut forks);
        let root = remaps[0].apply(forks[0].value);
        drop(batch);
        assert_eq!(evaluate(&arena.borrow(), root, &&[3.0][..]).unwrap(), -42.0);
    }

    #[test]
    fn checked_factored_quadratic_ingestion_works_inside_a_fork() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let mut batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let mut forks = vec![arena.__with_fork(snapshot.clone(), || {
            let source = (x + 1.0).square();
            let mut builder = QuadraticBuilder::new(&arena);
            builder.add_quadratic(2.0, &source).unwrap();
            builder.add_quadratic(1.0, x).unwrap();
            builder.build().into_id()
        })];
        drop(snapshot);
        let remaps = batch.merge(&mut forks);
        let root = remaps[0].apply(forks[0].value);
        drop(batch);
        assert_eq!(evaluate(&arena.borrow(), root, &&[3.0][..]).unwrap(), 35.0);
    }

    #[test]
    fn scalar_offsets_keep_large_unique_quadratics_compact() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let mut builder = QuadraticBuilder::new(&arena);
        for i in 0..64 {
            let x = Expr::from_var(&arena, VarId(i));
            builder.add_product(1.0, x, x).unwrap();
        }
        let q = builder.build();
        let original = q.id;
        let q = q + 3.0 - 1;
        assert_eq!(q.id, original);

        let snapshot = arena.borrow();
        let ExprNode::Quadratic(terms) = snapshot.get(q.id) else { panic!("compact quadratic") };
        assert_eq!(terms.constant, 2.0);
        assert_eq!(terms.quadratic.len(), 64);
    }

    #[test]
    fn unique_sums_reuse_the_root_and_sharing_seals_permanently() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let y = Expr::from_var(&arena, VarId(1));
        let mut q = x * x;
        let original = q.id;
        for _ in 0..4096 {
            q = q + x * y;
        }
        assert_eq!(q.id, original, "unique accumulation must not copy the prefix");

        {
            let _alias = q.clone();
        }
        q = q + x * y;
        assert_ne!(q.id, original, "dropping an alias must not recover uniqueness");

        let snapshot = arena.borrow();
        assert_eq!(evaluate(&snapshot, original, &&[2.0, 3.0][..]).unwrap(), 24580.0);
        assert_eq!(evaluate(&snapshot, q.id, &&[2.0, 3.0][..]).unwrap(), 24586.0);
    }

    #[test]
    fn published_ids_snapshots_and_parent_insertion_protect_coefficients() {
        for mode in 0..4 {
            let arena = ExprArenaCell::new(ExprArena::new());
            let x = Expr::from_var(&arena, VarId(0));
            let mut q = x * x;
            let original = q.id;
            match mode {
                0 => {
                    let _ = q.publish_id();
                }
                1 => {
                    let _ = arena.borrow();
                }
                2 => {
                    let _ = q.sin();
                }
                _ => {
                    let _ = Expr::new(original, &arena);
                }
            }
            q = q + x * x;
            assert_ne!(q.id, original);

            let snapshot = arena.borrow();
            assert_eq!(evaluate(&snapshot, original, &&[3.0][..]).unwrap(), 9.0);
            assert_eq!(evaluate(&snapshot, q.id, &&[3.0][..]).unwrap(), 18.0);
        }
    }

    #[test]
    fn speculative_overflow_keeps_the_previous_polynomial_intact() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let q = (f64::MAX * 0.75) * x * x;
        let original = q.id;
        let result = q + (f64::MAX / 2.0) * x * x;
        let snapshot = arena.borrow();
        let ExprNode::Quadratic(q) = snapshot.get(original) else { panic!("compact quadratic") };
        assert_eq!(q.quadratic[0].2, f64::MAX * 0.75);
        assert_ne!(result.id, original);
    }

    #[test]
    fn raw_duplicate_delta_is_validated_before_mutation() {
        let arena = ExprArenaCell::new(ExprArena::new());
        let x = Expr::from_var(&arena, VarId(0));
        let q = x * x;
        let original = q.id;
        let raw = arena.with_mut(|a| {
            a.push(ExprNode::Linear {
                coeffs: vec![(VarId(0), f64::MAX), (VarId(0), f64::MAX)],
                constant: 0.0,
            })
        });
        let result = q + Expr::new(raw, &arena);
        assert_ne!(result.id, original);

        let snapshot = arena.borrow();
        let ExprNode::Quadratic(before) = snapshot.get(original) else {
            panic!("compact quadratic")
        };
        assert_eq!(before.linear.as_slice(), []);
        assert_eq!(before.quadratic[0].2, 1.0);
    }
}
