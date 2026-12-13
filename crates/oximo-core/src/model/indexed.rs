//! Indexed family construction and worker-local expression preparation.

use crate::var::{Bound, IntoBound};
use oximo_expr::ModelError;

#[cfg(feature = "benchmark-support")]
use super::benchmark_support::{IndexedPhase, PhaseTimer};
use super::constraints::{PendingConstraint, PendingOrigin, PendingSoc, PendingSos};
use super::variables::{PendingParam, PendingVar};
use super::{ModelCore, arena_key, assert_expr_arena, validate_batch_names};
use crate::constraint::{ConstraintHandle, IntoRhs, RangeConstraintHandles, Relate};
use crate::domain::Domain;
use crate::function_set::{
    Constraint, GreaterThan, Interval, IntoAffineConstraint, IntoAffineFunction, IntoFunction,
    LessThan, ScalarFunction, validate_bounds,
};
use crate::indexed::{
    IndexedConstraint, IndexedFamily, IndexedIndicatorConstraint, IndexedParam,
    IndexedRangeConstraint, IndexedRangeIndicatorConstraint, IndexedVar,
};
use crate::indicator::{IndicatorConstraintHandle, RangeIndicatorConstraintHandles};
use crate::set::{FromIndexKey, IndexKey, IndexKeyRef, LookupKey, Set, SetData};
use crate::sos::{SosMember, SosType, validate_members};
use crate::{
    IntoSymmetricAffineFunction, PositiveSemidefiniteCone, PsdConstraint, PsdConstraintId,
};
use oximo_expr::{Expr, ExprClass, ExprInput, ModelMismatchError};
use rayon::prelude::*;
use smol_str::SmolStr;
use std::fmt::Write;
use std::marker::PhantomData;

const PAR_INDEXED_METADATA_THRESHOLD: usize = 1_024;
const PAR_INDEXED_ALGEBRAIC_THRESHOLD: usize = 512;
const PAR_INDEXED_RANGE_THRESHOLD: usize = 512;
const PAR_INDEXED_SOC_THRESHOLD: usize = 256;
const PAR_INDEXED_SOS_THRESHOLD: usize = 512;

fn indexed_parallel(len: usize, forced: Option<bool>, threshold: usize) -> bool {
    forced.unwrap_or(len >= threshold && rayon::current_num_threads() > 1)
}

fn indexed_chunk_size(len: usize) -> usize {
    let chunks = rayon::current_num_threads().saturating_mul(4).max(1);
    len.div_ceil(chunks).max(1)
}

#[derive(Debug)]
struct PendingRangeBatch {
    rows: Vec<PendingConstraint>,
    row_counts: Vec<u8>,
}

fn prepare_range<
    'a,
    D: crate::function_set::FunctionDegree,
    B1: IntoRhs<'a, D>,
    B2: IntoRhs<'a, D>,
    E: ExprInput<'a, Degree = D>,
>(
    name: SmolStr,
    mid: E,
    lo: B1,
    hi: B2,
) -> (PendingConstraint, Option<PendingConstraint>) {
    let mid = mid.into_expression();
    let origin = name.clone();
    let mut pending = if let (Some(lower), Some(upper)) = (lo.const_bound(), hi.const_bound()) {
        let function = mid.into_function();
        validate_bounds(lower, upper);

        if function.is_affine() {
            (
                PendingConstraint::from_expr(
                    name,
                    Constraint::new(function, Interval { lower, upper }),
                ),
                None,
            )
        } else {
            (
                PendingConstraint::from_expr(
                    format!("{name}_lo").into(),
                    Constraint::new(function.clone(), GreaterThan(lower)),
                ),
                Some(PendingConstraint::from_expr(
                    format!("{name}_hi").into(),
                    Constraint::new(function, LessThan(upper)),
                )),
            )
        }
    } else {
        (
            PendingConstraint::from_expr(format!("{name}_lo").into(), mid.clone().ge(lo)),
            Some(PendingConstraint::from_expr(format!("{name}_hi").into(), mid.le(hi))),
        )
    };

    if let Some(second) = &mut pending.1 {
        let origin = std::sync::Arc::new(origin);
        pending.0.origin = PendingOrigin::Range(std::sync::Arc::clone(&origin));
        second.origin = PendingOrigin::Range(origin);
    } else {
        pending.0.origin = PendingOrigin::RangeName;
    }
    pending
}

fn prepare_soc<'a, A: IntoAffineFunction<'a>, B: crate::function_set::SocHeadInput<'a>>(
    name: SmolStr,
    terms: impl IntoIterator<Item = A>,
    bound: B,
    arena: &'a oximo_expr::ExprArenaCell,
) -> PendingSoc {
    PendingSoc::new(name, terms, bound, arena)
}

impl ModelCore {
    /// Macro-facing entry point backing the indexed form of the `variable!`
    /// macro. Not part of the stable public API.
    #[doc(hidden)]
    pub(crate) fn __untyped_indexed_var<'a, K>(
        &'a self,
        name: impl Into<String>,
        set: &Set<K>,
    ) -> IndexedVarBuilder<'a, K> {
        IndexedVarBuilder {
            model: self,
            base_name: name.into(),
            set: std::sync::Arc::clone(set.data()),
            lb: Bound::Constant(f64::NEG_INFINITY),
            ub: Bound::Constant(f64::INFINITY),
            lb_by: None,
            ub_by: None,
            domain: Domain::Real,
            parallel: None,
            _k: PhantomData,
            _t: PhantomData,
        }
    }

    /// Macro-facing entry point backing the indexed form of the `param!` macro
    /// (`param!(m, cost[i in items] = data[i])`). Registers one scalar parameter
    /// per key, evaluating `value` on the typed key, and returns an
    /// [`IndexedParam`]. Not part of the stable public API.
    /// Large families may evaluate `value` concurrently, so it must be safe to
    /// call from multiple worker threads.
    ///
    /// # Panics
    ///
    /// Panics if a per-key parameter name collides with one already registered.
    #[doc(hidden)]
    pub fn __indexed_param<'a, K, F>(
        &'a self,
        name: impl Into<String>,
        set: &Set<K>,
        value: F,
    ) -> IndexedParam<'a, K>
    where
        K: FromIndexKey,
        F: Fn(K) -> f64 + Send + Sync,
    {
        self.indexed_param_with(name.into(), set, &value, None)
    }

    pub(super) fn indexed_param_with<'a, K, F>(
        &'a self,
        base: String,
        set: &Set<K>,
        value: &F,
        forced_parallel: Option<bool>,
    ) -> IndexedParam<'a, K>
    where
        K: FromIndexKey,
        F: Fn(K) -> f64 + Send + Sync,
    {
        set.data().assert_distinct_keys();
        let len = set.len();
        if !indexed_parallel(len, forced_parallel, PAR_INDEXED_METADATA_THRESHOLD) {
            self.parameters.borrow_mut().reserve(len);
            self.param_names.borrow_mut().reserve(len);
            self.arena.borrow_mut().__reserve_nodes(len);
            let handles = set
                .iter_ref()
                .map(|key| {
                    let name = format_index_name_small(&base, key);
                    self.register_param(name, value(K::from_key_ref(key)))
                })
                .collect();
            return IndexedFamily::new(set.data(), handles, self.id());
        }
        let prepare = |key: IndexKeyRef<'_>| PendingParam {
            name: format_index_name_small(&base, key),
            value: value(K::from_key_ref(key)),
        };
        let prepared: Vec<_> = set.par_iter_ref().map(prepare).collect();
        let handles = self.register_params_batch(&prepared);
        drop(prepared);
        IndexedFamily::new(set.data(), handles, self.id())
    }

    /// Re-bind the parameter at `key` of an indexed family to `value`. Takes
    /// effect on the next solve.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `params` belongs to another model.
    /// Missing keys, frozen parameters, invalid values, and inverted bounds are errors.
    pub fn set_param_idx<K>(
        &self,
        params: &IndexedParam<'_, K>,
        key: impl LookupKey,
        value: f64,
    ) -> std::result::Result<(), ModelError> {
        self.ensure_model_id(params.model_id())?;
        let e = params.get(key).ok_or(ModelError::InvalidHandle("indexed parameter key"))?;
        let id = e.param_id().ok_or(ModelError::InvalidHandle("indexed parameter entry"))?;
        self.set_param_id(id, value)
    }

    /// Current value bound to the parameter at `key` of an indexed family.
    /// Returns `Ok(None)` if the key is absent and [`ModelMismatchError`] if the
    /// family belongs to another model.
    ///
    /// # Errors
    ///
    /// Returns [`ModelMismatchError`] if `params` belongs to another model.
    pub fn param_value_idx<K>(
        &self,
        params: &IndexedParam<'_, K>,
        key: impl LookupKey,
    ) -> std::result::Result<Option<f64>, ModelMismatchError> {
        self.ensure_model_id(params.model_id())?;
        params.get(key).map_or(Ok(None), |e| self.param_value_of(e))
    }

    /// Macro-facing entry point backing the indexed-family form of the
    /// `constraint!` macro. The closure receives the index as a typed value `K`
    /// (any [`FromIndexKey`]: `i64`, `i32`, `usize`, `String`, raw `IndexKey`, or
    /// tuples up to arity 4). Not part of the stable public API.
    #[doc(hidden)]
    pub(crate) fn __untyped_add_constraints_over<'a, K, F, C>(
        &'a self,
        name_prefix: &str,
        set: &Set<K>,
        rule: F,
    ) -> IndexedConstraint<K, C::Function, C::Set>
    where
        K: FromIndexKey,
        F: Fn(K) -> C + Send + Sync,
        C: crate::function_set::ScalarConstraintInput,
    {
        self.add_constraints_over_with(name_prefix, set, &rule, None)
    }

    pub(super) fn add_constraints_over_with<'a, K, F, C>(
        &'a self,
        name_prefix: &str,
        set: &Set<K>,
        rule: &F,
        forced_parallel: Option<bool>,
    ) -> IndexedConstraint<K, C::Function, C::Set>
    where
        K: FromIndexKey,
        F: Fn(K) -> C + Send + Sync,
        C: crate::function_set::ScalarConstraintInput,
    {
        set.data().assert_distinct_keys();
        let keys: Vec<IndexKeyRef<'_>> = set.iter_ref().collect();

        if !indexed_parallel(keys.len(), forced_parallel, PAR_INDEXED_ALGEBRAIC_THRESHOLD) {
            self.reserve_scalar_family(keys.len());
            let mut ids = Vec::with_capacity(keys.len());

            for key in &keys {
                let constraint = rule(K::from_key_ref(*key));
                let name: SmolStr = format_index_name_small(name_prefix, key);
                let handle = self.__core_add_constraint(name, constraint);
                ids.push(ConstraintHandle::new(handle.id(), self.id()));
            }
            return IndexedConstraint::new(set.data(), ids);
        }

        #[cfg(feature = "benchmark-support")]
        let mut phases = PhaseTimer::new();

        let arena = &self.arena;
        let mut batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let chunk_size = indexed_chunk_size(keys.len());
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::Setup);

        let mut forks: Vec<_> = keys
            .par_chunks(chunk_size)
            .map(|chunk| {
                arena.__with_fork(snapshot.clone(), || {
                    chunk
                        .iter()
                        .map(|key| {
                            let name = format_index_name_small(name_prefix, key);
                            let constraint = rule(K::from_key_ref(*key)).into_scalar_input();
                            constraint.validate(arena.model_id(), arena.__node_count());
                            PendingConstraint::from_expr(name, constraint)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        drop(snapshot);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::WorkerPreparation);
        {
            let existing = self.constraint_names();
            validate_batch_names(
                |name| existing.contains_key(name),
                forks.iter().flat_map(|fork| fork.value.iter().map(|item| &item.name)),
                "constraint",
                keys.len(),
            );
        }
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::NameValidation);

        let remaps = batch.merge(&mut forks);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::ArenaMerge);

        for (fork, remap) in forks.iter_mut().zip(remaps) {
            for item in &mut fork.value {
                item.remap(remap);
            }
        }

        let pending = forks.into_iter().flat_map(|fork| fork.value);
        drop(batch);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::RootRemapping);
        let registered = self.register_prevalidated_constraints_batch(pending, keys.len());
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::Registration);

        let ids = registered.into_iter().map(|id| ConstraintHandle::new(id, self.id()));
        let result = IndexedConstraint::new(set.data(), ids);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::HandleAssembly);

        result
    }

    /// Macro-facing entry point for a two-sided range family. Each key maps to
    /// one interval row or separate lower/upper rows (see [`Self::__add_range`]).
    #[doc(hidden)]
    pub(crate) fn __untyped_add_range_constraints_over<
        'a,
        K,
        B1,
        B2,
        F,
        D: crate::function_set::FunctionDegree,
        E: ExprInput<'a, Degree = D>,
    >(
        &'a self,
        name: &str,
        set: &Set<K>,
        rule: F,
    ) -> IndexedRangeConstraint<K>
    where
        K: FromIndexKey,
        B1: IntoRhs<'a, D>,
        B2: IntoRhs<'a, D>,
        F: Fn(K) -> (E, B1, B2) + Send + Sync,
    {
        self.add_range_constraints_over_with(name, set, &rule, None)
    }

    pub(super) fn add_range_constraints_over_with<
        'a,
        K,
        B1,
        B2,
        F,
        D: crate::function_set::FunctionDegree,
        E: ExprInput<'a, Degree = D>,
    >(
        &'a self,
        name: &str,
        set: &Set<K>,
        rule: &F,
        forced_parallel: Option<bool>,
    ) -> IndexedRangeConstraint<K>
    where
        K: FromIndexKey,
        B1: IntoRhs<'a, D>,
        B2: IntoRhs<'a, D>,
        F: Fn(K) -> (E, B1, B2) + Send + Sync,
    {
        set.data().assert_distinct_keys();
        let keys: Vec<IndexKeyRef<'_>> = set.iter_ref().collect();

        if !indexed_parallel(keys.len(), forced_parallel, PAR_INDEXED_RANGE_THRESHOLD) {
            self.reserve_scalar_family(keys.len());
            let mut ids = Vec::with_capacity(keys.len());

            for key in &keys {
                let (mid, lo, hi) = rule(K::from_key_ref(*key));
                self.assert_expr_belongs(mid.as_expression());
                ids.push(self.__untyped_add_range(
                    &format_index_name_small(name, key),
                    mid,
                    lo,
                    hi,
                ));
            }
            return IndexedRangeConstraint::new(set.data(), ids);
        }

        #[cfg(feature = "benchmark-support")]
        let mut phases = PhaseTimer::new();

        let arena = &self.arena;
        let expected_arena = arena_key(arena);
        let mut batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let chunk_size = indexed_chunk_size(keys.len());
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::Setup);

        let mut forks: Vec<_> = keys
            .par_chunks(chunk_size)
            .map(|chunk| {
                arena.__with_fork(snapshot.clone(), || {
                    let mut prepared = PendingRangeBatch {
                        rows: Vec::with_capacity(chunk.len()),
                        row_counts: Vec::with_capacity(chunk.len()),
                    };
                    for key in chunk {
                        let (mid, lo, hi) = rule(K::from_key_ref(*key));
                        assert_expr_arena(mid.as_expression(), expected_arena);
                        let (first, upper) =
                            prepare_range(format_index_name_small(name, key), mid, lo, hi);
                        prepared.row_counts.push(if upper.is_some() { 2 } else { 1 });
                        prepared.rows.push(first);
                        prepared.rows.extend(upper);
                    }
                    prepared
                })
            })
            .collect();
        drop(snapshot);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::WorkerPreparation);
        let row_count = forks.iter().map(|fork| fork.value.rows.len()).sum();
        {
            let existing = self.constraint_names();
            validate_batch_names(
                |name| existing.contains_key(name),
                forks.iter().flat_map(|fork| fork.value.rows.iter().map(|item| &item.name)),
                "constraint",
                row_count,
            );
        }
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::NameValidation);

        let remaps = batch.merge(&mut forks);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::ArenaMerge);
        let mut row_counts = Vec::with_capacity(keys.len());

        for (fork, remap) in forks.iter_mut().zip(remaps) {
            for item in &mut fork.value.rows {
                item.remap(remap);
            }
            row_counts.extend_from_slice(&fork.value.row_counts);
        }

        let pending = forks.into_iter().flat_map(|fork| fork.value.rows);
        drop(batch);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::RootRemapping);
        let mut ids = self.register_prevalidated_constraints_batch(pending, row_count).into_iter();
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::Registration);
        let groups = row_counts.into_iter().map(|count| {
            let first = ids.next().expect("range row ID missing");

            match count {
                1 => RangeConstraintHandles::Interval(ConstraintHandle::new(first, self.id())),
                2 => RangeConstraintHandles::Split {
                    lower: ConstraintHandle::new(first, self.id()),
                    upper: ConstraintHandle::new(
                        ids.next().expect("upper range row ID missing"),
                        self.id(),
                    ),
                },
                _ => unreachable!("range must lower to one or two rows"),
            }
        });

        let result = IndexedRangeConstraint::new(set.data(), groups);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::HandleAssembly);

        result
    }

    /// Transactional indexed PSD registration with deterministic worker arena remapping.
    #[doc(hidden)]
    pub(crate) fn __untyped_add_psd_constraints_over<'a, K, M, F>(
        &'a self,
        prefix: &str,
        set: &Set<K>,
        rule: F,
    ) where
        K: FromIndexKey,
        M: IntoSymmetricAffineFunction<'a>,
        F: Fn(K) -> M + Send + Sync,
    {
        let keys: Vec<IndexKeyRef<'_>> = set.iter_ref().collect();
        let arena = &self.arena;
        let expected_arena = arena_key(arena);
        let mut batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let prepare = |chunk: &[IndexKeyRef<'_>]| {
            arena.__with_fork(snapshot.clone(), || {
                chunk
                    .iter()
                    .map(|key| {
                        let function =
                            rule(K::from_key_ref(*key)).__into_symmetric_affine_function(arena);
                        for entry in function.matrix().upper_triangle() {
                            assert_expr_arena(entry, expected_arena);
                        }
                        (
                            format_index_name_small(prefix, key),
                            function.matrix().map(Expr::publish_id),
                        )
                    })
                    .collect::<Vec<_>>()
            })
        };
        let mut forks: Vec<_> = if indexed_parallel(keys.len(), None, PAR_INDEXED_SOC_THRESHOLD) {
            keys.par_chunks(indexed_chunk_size(keys.len())).map(prepare).collect()
        } else {
            vec![prepare(&keys)]
        };
        drop(snapshot);
        let mut names = self.psd_names_mut();
        validate_batch_names(
            |name| names.contains_key(name),
            forks.iter().flat_map(|fork| fork.value.iter().map(|(name, _)| name)),
            "PSD constraint",
            keys.len(),
        );
        let mut all = self.psd_constraints.borrow_mut();
        let final_count = all.len().checked_add(keys.len()).expect("PSD count overflow");
        if final_count > 0 {
            u32::try_from(final_count - 1).expect("PSD count overflow");
        }
        let remaps = batch.merge(&mut forks);
        drop(batch);
        for (fork, remap) in forks.into_iter().zip(remaps) {
            for (name, matrix) in fork.value {
                let id = PsdConstraintId(u32::try_from(all.len()).expect("PSD count overflow"));
                let matrix = matrix.map(|&entry| remap.apply(entry));
                self.record_semantic(
                    id.into(),
                    name.clone(),
                    crate::SemanticPair {
                        function: crate::FunctionValue::new(crate::SymmetricAffineData {
                            model_id: self.id(),
                            matrix: matrix.clone(),
                        }),
                        set: crate::SetValue::new(PositiveSemidefiniteCone {
                            side_dimension: matrix.side_dimension(),
                        }),
                    },
                );
                all.push(PsdConstraint { name: name.clone(), matrix, active: true });
                names.insert(name, id);
            }
        }
        self.invalidate_signature();
    }

    /// Macro-facing entry point backing the indexed-family form of the
    /// `soc_constraint!` macro: one cone per key, named `{prefix}[{key}]`. The
    /// closure returns the cone's `(terms, bound)` pair for each typed key.
    /// Not part of the stable public API.
    #[doc(hidden)]
    pub(crate) fn __untyped_add_soc_constraints_over<
        'a,
        K,
        T,
        F,
        A: IntoAffineFunction<'a>,
        B: crate::function_set::SocHeadInput<'a>,
    >(
        &'a self,
        name_prefix: &str,
        set: &Set<K>,
        rule: F,
    ) where
        K: FromIndexKey,
        T: IntoIterator<Item = A>,
        F: Fn(K) -> (T, B) + Send + Sync,
    {
        self.add_soc_constraints_over_with(name_prefix, set, &rule, None);
    }

    pub(super) fn add_soc_constraints_over_with<
        'a,
        K,
        T,
        F,
        A: IntoAffineFunction<'a>,
        B: crate::function_set::SocHeadInput<'a>,
    >(
        &'a self,
        name_prefix: &str,
        set: &Set<K>,
        rule: &F,
        forced_parallel: Option<bool>,
    ) where
        K: FromIndexKey,
        T: IntoIterator<Item = A>,
        F: Fn(K) -> (T, B) + Send + Sync,
    {
        let keys: Vec<IndexKeyRef<'_>> = set.iter_ref().collect();

        if !indexed_parallel(keys.len(), forced_parallel, PAR_INDEXED_SOC_THRESHOLD) {
            self.soc_constraints.borrow_mut().reserve(keys.len());
            self.soc_names_mut().reserve(keys.len());

            for key in &keys {
                let name: SmolStr = format_index_name_small(name_prefix, key);
                let (terms, bound) = rule(K::from_key_ref(*key));
                self.__untyped_add_soc_constraint_head(name, terms, bound);
            }
            return;
        }

        #[cfg(feature = "benchmark-support")]
        let mut phases = PhaseTimer::new();
        let arena = &self.arena;
        let mut batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let chunk_size = indexed_chunk_size(keys.len());
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::Setup);
        let mut forks: Vec<_> = keys
            .par_chunks(chunk_size)
            .map(|chunk| {
                arena.__with_fork(snapshot.clone(), || {
                    chunk
                        .iter()
                        .map(|key| {
                            let name = format_index_name_small(name_prefix, key);
                            let (terms, bound) = rule(K::from_key_ref(*key));
                            prepare_soc(name, terms, bound, arena)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        drop(snapshot);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::WorkerPreparation);
        {
            let existing = self.soc_names();
            validate_batch_names(
                |name| existing.contains_key(name),
                forks.iter().flat_map(|fork| fork.value.iter().map(|item| &item.name)),
                "SOC constraint",
                keys.len(),
            );
        }
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::NameValidation);
        let remaps = batch.merge(&mut forks);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::ArenaMerge);

        for (fork, remap) in forks.iter_mut().zip(remaps) {
            for item in &mut fork.value {
                item.remap(remap);
            }
        }

        let pending = forks.into_iter().flat_map(|fork| fork.value);
        drop(batch);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::RootRemapping);
        self.register_prevalidated_soc_batch(pending, keys.len());
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::Registration);
    }

    fn add_pending_sos_over(
        &self,
        keys: Vec<IndexKeyRef<'_>>,
        sos_type: SosType,
        forced_parallel: Option<bool>,
        prepare: impl Fn(&IndexKeyRef<'_>) -> PendingSos + Send + Sync,
    ) {
        if !indexed_parallel(keys.len(), forced_parallel, PAR_INDEXED_SOS_THRESHOLD) {
            self.sos_constraints.borrow_mut().reserve(keys.len());
            self.sos_names_mut().reserve(keys.len());

            for key in &keys {
                self.register_sos_one(sos_type, prepare(key));
            }
            return;
        }

        #[cfg(feature = "benchmark-support")]
        let mut phases = PhaseTimer::new();
        let arena = &self.arena;
        let batch = arena.__begin_batch();
        let snapshot = batch.snapshot();
        let chunk_size = indexed_chunk_size(keys.len());
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::Setup);
        let forks: Vec<_> = keys
            .par_chunks(chunk_size)
            .map(|chunk| {
                arena.__with_fork(snapshot.clone(), || {
                    chunk.iter().map(&prepare).collect::<Vec<_>>()
                })
            })
            .collect();
        drop(snapshot);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::WorkerPreparation);
        {
            let existing = self.sos_names();
            validate_batch_names(
                |name| existing.contains_key(name),
                forks.iter().flat_map(|fork| fork.value.iter().map(|item| &item.name)),
                "SOS constraint",
                keys.len(),
            );
        }
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::NameValidation);
        // Valid SOS members contain only VarIds, so no expression-root remap is needed.
        drop(batch);
        let pending = forks.into_iter().flat_map(|fork| fork.value);
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::RootRemapping);
        self.register_prevalidated_sos_batch(sos_type, pending, keys.len());
        #[cfg(feature = "benchmark-support")]
        phases.mark(IndexedPhase::Registration);
    }

    #[doc(hidden)]
    pub(crate) fn __untyped_add_sos_constraints_over<'a, K, T, F, E: ExprInput<'a>>(
        &'a self,
        name_prefix: &str,
        set: &Set<K>,
        sos_type: SosType,
        rule: F,
    ) where
        K: FromIndexKey,
        T: IntoIterator<Item = (E, f64)>,
        F: Fn(K) -> T + Send + Sync,
    {
        self.add_sos_constraints_over_with(name_prefix, set, sos_type, &rule, None);
    }

    pub(super) fn add_sos_constraints_over_with<'a, K, T, F, E: ExprInput<'a>>(
        &'a self,
        name_prefix: &str,
        set: &Set<K>,
        sos_type: SosType,
        rule: &F,
        forced_parallel: Option<bool>,
    ) where
        K: FromIndexKey,
        T: IntoIterator<Item = (E, f64)>,
        F: Fn(K) -> T + Send + Sync,
    {
        let keys: Vec<IndexKeyRef<'_>> = set.iter_ref().collect();
        let expected_arena = arena_key(&self.arena);
        self.add_pending_sos_over(keys, sos_type, forced_parallel, |key| {
            let name: SmolStr = format_index_name_small(name_prefix, key);
            let members: Vec<_> = rule(K::from_key_ref(*key))
                .into_iter()
                .map(|(expr, weight)| {
                    let expr = expr.as_expression();
                    assert_expr_arena(expr, expected_arena);
                    let variable = expr.var_id().expect("SOS members must be bare variables");
                    SosMember { variable, weight }
                })
                .collect();
            validate_members(&name, &members);
            PendingSos { name, members }
        });
    }

    #[doc(hidden)]
    pub(crate) fn __untyped_add_sos_constraints_over_auto_weights<'a, K, T, F, E: ExprInput<'a>>(
        &'a self,
        name_prefix: &str,
        set: &Set<K>,
        sos_type: SosType,
        rule: F,
    ) where
        K: FromIndexKey,
        T: IntoIterator<Item = E>,
        F: Fn(K) -> T + Send + Sync,
    {
        self.add_sos_constraints_over_auto_weights_with(name_prefix, set, sos_type, &rule, None);
    }

    pub(super) fn add_sos_constraints_over_auto_weights_with<'a, K, T, F, E: ExprInput<'a>>(
        &'a self,
        name_prefix: &str,
        set: &Set<K>,
        sos_type: SosType,
        rule: &F,
        forced_parallel: Option<bool>,
    ) where
        K: FromIndexKey,
        T: IntoIterator<Item = E>,
        F: Fn(K) -> T + Send + Sync,
    {
        let keys: Vec<IndexKeyRef<'_>> = set.iter_ref().collect();
        let expected_arena = arena_key(&self.arena);
        self.add_pending_sos_over(keys, sos_type, forced_parallel, |key| {
            let name: SmolStr = format_index_name_small(name_prefix, key);
            let members: Vec<_> = rule(K::from_key_ref(*key))
                .into_iter()
                .enumerate()
                .map(|(index, expr)| {
                    let weight = index
                        .checked_add(1)
                        .and_then(|index| u32::try_from(index).ok())
                        .expect("SOS member count exceeds positional weight range");
                    let expr = expr.as_expression();
                    assert_expr_arena(expr, expected_arena);
                    let variable = expr.var_id().expect("SOS members must be bare variables");
                    SosMember { variable, weight: f64::from(weight) }
                })
                .collect();
            validate_members(&name, &members);
            PendingSos { name, members }
        });
    }

    #[doc(hidden)]
    pub(crate) fn __untyped_add_indicator_constraints_over<'a, K, F, C, E: ExprInput<'a>>(
        &'a self,
        prefix: &str,
        set: &Set<K>,
        rule: F,
    ) -> IndexedIndicatorConstraint<K>
    where
        K: FromIndexKey,
        F: Fn(K) -> (E, bool, C),
        C: IntoAffineConstraint<'a>,
    {
        set.data().assert_distinct_keys();
        let keys: Vec<IndexKeyRef<'_>> = set.iter_ref().collect();
        let pending: Vec<_> = keys
            .iter()
            .map(|key| {
                let (trigger, value, consequent) = rule(K::from_key_ref(*key));
                let trigger = self.indicator_trigger(trigger.into_expression().into_dynamic());
                self.prepare_indicator(
                    format_index_name_small(prefix, key),
                    trigger,
                    value,
                    consequent,
                )
            })
            .collect();
        let handles = self
            .register_indicators_batch(pending)
            .into_iter()
            .map(|id| IndicatorConstraintHandle::new(id, self.id()))
            .collect();
        IndexedIndicatorConstraint::new(set.data(), handles)
    }

    #[doc(hidden)]
    pub(crate) fn __untyped_add_indicator_ranges_over<
        'a,
        K,
        B1,
        B2,
        F,
        T: ExprInput<'a>,
        E: IntoAffineFunction<'a>,
    >(
        &'a self,
        prefix: &str,
        set: &Set<K>,
        rule: F,
    ) -> IndexedRangeIndicatorConstraint<K>
    where
        K: FromIndexKey,
        B1: crate::constraint::AffineRhs<'a>,
        B2: crate::constraint::AffineRhs<'a>,
        F: Fn(K) -> (T, bool, E, B1, B2),
    {
        set.data().assert_distinct_keys();
        let keys: Vec<IndexKeyRef<'_>> = set.iter_ref().collect();
        let mut pending = Vec::new();
        let mut row_counts = Vec::with_capacity(keys.len());
        for key in &keys {
            let (trigger, value, mid, lo, hi) = rule(K::from_key_ref(*key));
            let mid = mid.into_affine_function().expression();
            self.assert_expr_belongs(&mid);
            let trigger = self.indicator_trigger(trigger.into_expression().into_dynamic());
            let name = format_index_name_small(prefix, key);

            if let (Some(lower), Some(upper)) = (lo.const_bound(), hi.const_bound())
                && mid.__class() == ExprClass::Linear
            {
                pending.push(self.prepare_indicator_interval(
                    name,
                    trigger,
                    value,
                    mid.publish_id(),
                    lower,
                    upper,
                ));
                row_counts.push(1_u8);
            } else {
                pending.push(self.prepare_indicator(
                    format!("{name}_lo").into(),
                    trigger,
                    value,
                    mid.clone().ge(lo).into_checked_affine(),
                ));
                pending.push(self.prepare_indicator(
                    format!("{name}_hi").into(),
                    trigger,
                    value,
                    mid.le(hi).into_checked_affine(),
                ));
                row_counts.push(2_u8);
            }
        }
        let mut ids = self.register_indicators_batch(pending).into_iter();
        let handles = row_counts
            .into_iter()
            .map(|count| {
                let lower = IndicatorConstraintHandle::new(
                    ids.next().expect("indicator range ID missing"),
                    self.id(),
                );

                match count {
                    1 => RangeIndicatorConstraintHandles::Interval(lower),
                    2 => RangeIndicatorConstraintHandles::Split {
                        lower,
                        upper: IndicatorConstraintHandle::new(
                            ids.next().expect("upper indicator range ID missing"),
                            self.id(),
                        ),
                    },
                    _ => unreachable!("indicator range must lower to one or two rows"),
                }
            })
            .collect();
        IndexedRangeIndicatorConstraint::new(set.data(), handles)
    }
}

/// Builder for a collection of scalar variables indexed by a [`Set`].
///
/// For example, `flow[i]` for `i in 0..3` registers `flow[0]`, `flow[1]`, and
/// `flow[2]` as separate scalar variables in the model. Call `.build()` to get
/// an [`IndexedVar`] that maps each key to its [`Expr`] handle. Bounds and
/// domain set here apply uniformly to every scalar in the collection.
type BoundFn<'a> = Box<dyn Fn(IndexKeyRef<'_>) -> Bound + Send + Sync + 'a>;

#[must_use = "IndexedVarBuilder does nothing until you call .build()"]
pub struct IndexedVarBuilder<'a, K = IndexKey, T: crate::Target = crate::Untyped> {
    model: &'a ModelCore,
    base_name: String,
    set: std::sync::Arc<SetData>,
    lb: Bound,
    ub: Bound,
    lb_by: Option<BoundFn<'a>>,
    ub_by: Option<BoundFn<'a>>,
    domain: Domain,
    parallel: Option<bool>,
    _k: PhantomData<fn() -> K>,
    _t: PhantomData<fn() -> T>,
}

impl<'a, K, T: crate::Target> IndexedVarBuilder<'a, K, T> {
    /// Reinterpret the builder for another target (used by typed models).
    pub(crate) fn with_target<U: crate::Target>(self) -> IndexedVarBuilder<'a, K, U> {
        let Self { model, base_name, set, lb, ub, lb_by, ub_by, domain, parallel, .. } = self;
        IndexedVarBuilder {
            model,
            base_name,
            set,
            lb,
            ub,
            lb_by,
            ub_by,
            domain,
            parallel,
            _k: PhantomData,
            _t: PhantomData,
        }
    }
}

impl<'a, K, T: crate::Target> std::fmt::Debug for IndexedVarBuilder<'a, K, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndexedVarBuilder")
            .field("base_name", &self.base_name)
            .field("keys", &self.set.len())
            .field("lb", &self.lb)
            .field("ub", &self.ub)
            .field("per_key_lb", &self.lb_by.is_some())
            .field("per_key_ub", &self.ub_by.is_some())
            .field("domain", &self.domain)
            .finish()
    }
}

impl<'a, K, T: crate::Target> IndexedVarBuilder<'a, K, T> {
    /// # Panics
    /// Panics for a foreign handle or a composed bound expression.
    pub fn lb(mut self, v: impl IntoBound<'a>) -> Self {
        self.lb = v.into_bound(self.model).expect("invalid lower bound");
        self
    }
    /// # Panics
    /// Panics for a foreign handle or a composed bound expression.
    pub fn ub(mut self, v: impl IntoBound<'a>) -> Self {
        self.ub = v.into_bound(self.model).expect("invalid upper bound");
        self
    }
    /// # Panics
    /// Panics for a foreign handle or a composed bound expression.
    pub fn bounds(mut self, lb: impl IntoBound<'a>, ub: impl IntoBound<'a>) -> Self {
        self.lb = lb.into_bound(self.model).expect("invalid lower bound");
        self.ub = ub.into_bound(self.model).expect("invalid upper bound");
        self
    }
    /// Per-key lower bound. Overrides [`Self::lb`] when both are set.
    ///
    /// The closure receives a typed index value via [`FromIndexKey`].
    /// Annotate the argument to select the projection:
    /// ```ignore
    /// .lb_by(|(p, q): (String, String)| floor_for(&p, &q))
    /// .lb_by(|i: usize| lower_bounds[i])
    /// ```
    /// # Panics
    /// Panics if an indexed bound is foreign or is not a bare parameter.
    pub fn lb_by<F, B>(mut self, f: F) -> Self
    where
        K: FromIndexKey,
        F: Fn(K) -> B + 'a,
        B: IntoBound<'a>,
        F: Send + Sync,
    {
        let model_id = self.model.id();
        self.lb_by = Some(Box::new(move |k: IndexKeyRef<'_>| {
            f(K::from_key_ref(k))
                .__into_bound_for_model(model_id)
                .expect("invalid indexed lower bound")
        }));
        self
    }
    /// Per-key upper bound. Overrides [`Self::ub`] when both are set.
    ///
    /// The closure receives a typed index value via [`FromIndexKey`]; annotate
    /// the argument to select the projection:
    /// ```ignore
    /// .ub_by(|(p, q): (String, String)| capacity_for(&p, &q))
    /// .ub_by(|i: usize| upper_bounds[i])
    /// ```
    /// # Panics
    /// Panics if an indexed bound is foreign or is not a bare parameter.
    pub fn ub_by<F, B>(mut self, f: F) -> Self
    where
        K: FromIndexKey,
        F: Fn(K) -> B + 'a,
        B: IntoBound<'a>,
        F: Send + Sync,
    {
        let model_id = self.model.id();
        self.ub_by = Some(Box::new(move |k: IndexKeyRef<'_>| {
            f(K::from_key_ref(k))
                .__into_bound_for_model(model_id)
                .expect("invalid indexed upper bound")
        }));
        self
    }

    /// Set a runtime [`Domain`], checked when solving. A runtime value has no
    /// compile-time pair, so only untyped models accept it; typed models use
    /// the typed setters such as `integer`.
    pub fn domain(mut self, d: Domain) -> Self
    where
        T: crate::target::IsUntyped,
    {
        self.domain = d;
        self
    }
    /// `SingleVariable`-in-[`Integer`](crate::Integer) for every member.
    pub fn integer(mut self) -> Self
    where
        T: crate::Supports<crate::SingleVariable, crate::Integer>,
    {
        self.domain = Domain::Integer;
        self
    }
    /// `SingleVariable`-in-[`SemiContinuous`](crate::SemiContinuous) for every member.
    pub fn semi_continuous(mut self, threshold: f64) -> Self
    where
        T: crate::Supports<crate::SingleVariable, crate::SemiContinuous>,
    {
        self.domain = Domain::SemiContinuous { threshold };
        self
    }
    /// `SingleVariable`-in-[`SemiInteger`](crate::SemiInteger) for every member.
    pub fn semi_integer(mut self, threshold: f64) -> Self
    where
        T: crate::Supports<crate::SingleVariable, crate::SemiInteger>,
    {
        self.domain = Domain::SemiInteger { threshold };
        self
    }
    /// `SingleVariable`-in-[`Binary`](crate::Binary) for every member, with bounds `[0, 1]`.
    pub fn binary(mut self) -> Self
    where
        T: crate::Supports<crate::SingleVariable, crate::Binary>,
    {
        self.domain = Domain::Binary;
        self.lb = Bound::Constant(0.0);
        self.ub = Bound::Constant(1.0);
        self
    }

    /// Register one scalar variable per key and return the [`IndexedVar`] handle.
    ///
    /// # Panics
    /// Panics if a scalar variable name collides with one already registered.
    pub fn build(self) -> IndexedVar<'a, K> {
        let Self { model, base_name, set, lb, ub, lb_by, ub_by, domain, parallel, _k, _t } = self;
        set.assert_distinct_keys();
        let len = set.len();

        if !indexed_parallel(len, parallel, PAR_INDEXED_METADATA_THRESHOLD) {
            if len > 0 && len < PAR_INDEXED_METADATA_THRESHOLD {
                model.variables.borrow_mut().reserve(len);
                model.var_names.borrow_mut().reserve(len);
                model.arena.borrow_mut().__reserve_nodes(len);
            }

            let handles = set
                .key_refs()
                .map(|key| {
                    let scalar_name = format_index_name_small(&base_name, key);
                    let lo = lb_by.as_ref().map_or(lb, |f| f(key));
                    let hi = ub_by.as_ref().map_or(ub, |f| f(key));
                    {
                        let mut builder = model.__untyped_var(scalar_name);
                        builder.lb = lo;
                        builder.ub = hi;
                        builder.domain(domain).build()
                    }
                })
                .collect();
            return IndexedFamily::new(&set, handles, model.id());
        }

        let prepare = |&key: &IndexKeyRef<'_>| PendingVar {
            name: format_index_name_small(&base_name, key),
            lb: lb_by.as_ref().map_or(lb, |f| f(key)),
            ub: ub_by.as_ref().map_or(ub, |f| f(key)),
        };
        let prepared: Vec<_> = set.par_key_refs().map(|key| prepare(&key)).collect();
        let handles = model.register_vars_batch(&prepared, domain);
        drop(prepared);
        IndexedFamily::new(&set, handles, model.id())
    }

    #[cfg(any(test, feature = "benchmark-support"))]
    pub(super) fn parallel_for_benchmark(mut self, parallel: bool) -> Self {
        self.parallel = Some(parallel);
        self
    }
}

#[cfg(test)]
pub(super) fn format_index_name<'k>(base: &str, key: impl Into<IndexKeyRef<'k>>) -> String {
    let mut out = String::with_capacity(base.len() + 4);
    out.push_str(base);
    out.push('[');
    write_key_parts(&mut out, key.into());
    out.push(']');
    out
}

// Indexed variable names usually fit SmolStr's inline storage.
pub(super) fn format_index_name_small<'k>(base: &str, key: impl Into<IndexKeyRef<'k>>) -> SmolStr {
    let mut out = smol_str::SmolStrBuilder::new();
    out.push_str(base);
    out.push('[');
    write_key_parts(&mut out, key.into());
    out.push(']');
    out.finish()
}

// Writes strings straight into the name buffer.
fn write_key_parts(out: &mut impl Write, key: IndexKeyRef<'_>) {
    match key {
        IndexKeyRef::Int(i) => write!(out, "{i}").unwrap(),
        IndexKeyRef::Str(s) => out.write_str(s).unwrap(),
        IndexKeyRef::Tuple(parts) => {
            for (i, p) in parts.iter().enumerate() {
                if i > 0 {
                    out.write_char(',').unwrap();
                }
                write_key_parts(out, p.into());
            }
        }
    }
}

/// Public render of an `IndexKey`'s textual form, used when deriving
/// auto-generated names for indexed-family constraints.
pub fn display_index_key(key: &IndexKey) -> String {
    IndexKeyRef::from(key).to_string()
}

impl ModelCore {
    fn reserve_scalar_family(&self, count: usize) {
        self.constraints.borrow_mut().reserve(count);
        self.constraint_names_mut().reserve(count);
    }
}
