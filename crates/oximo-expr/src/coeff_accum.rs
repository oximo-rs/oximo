//! Accumulation of `(VarId, coefficient)` terms in first-seen order.

use rustc_hash::FxHashMap;

use crate::arena::VarId;
use crate::compensated_sum::CompensatedSum;

const MAX_SCANNED_COEFFICIENTS: usize = 8;

/// A running coefficient.
pub(crate) trait Accumulate {
    fn start(value: f64) -> Self;
    fn accumulate(&mut self, value: f64);
}

impl Accumulate for f64 {
    #[inline]
    fn start(value: f64) -> Self {
        value
    }

    #[inline]
    fn accumulate(&mut self, value: f64) {
        *self += value;
    }
}

impl Accumulate for CompensatedSum {
    #[inline]
    fn start(value: f64) -> Self {
        let mut sum = Self::default();
        sum.add(value);
        sum
    }

    #[inline]
    fn accumulate(&mut self, value: f64) {
        self.add(value);
    }
}

/// Accumulates terms, merging duplicate variables while preserving their
/// first-seen order.
#[derive(Debug)]
pub(crate) struct CoeffAccum<T = f64> {
    coeffs: Vec<(VarId, T)>,
    hashed: bool,
    slot: FxHashMap<VarId, usize>,
    range: (u32, u32),
    gap: (u32, u32),
    hit: usize,
}

impl<T: Accumulate> CoeffAccum<T> {
    /// Create an accumulator with room for `n` coefficients.
    pub(crate) fn with_capacity(n: usize) -> Self {
        Self {
            coeffs: Vec::with_capacity(n),
            hashed: false,
            slot: FxHashMap::default(),
            range: (0, 0),
            gap: (0, 0),
            hit: 0,
        }
    }

    /// Make room for `n` more distinct variables.
    pub(crate) fn reserve(&mut self, n: usize) {
        self.coeffs.reserve(n);
        if self.hashed {
            self.slot.reserve(n);
        }
    }

    /// Remove every coefficient, retaining the allocations.
    pub(crate) fn clear(&mut self) {
        self.coeffs.clear();
        self.slot.clear();
        self.hashed = false;
        self.range = (0, 0);
        self.gap = (0, 0);
        self.hit = 0;
    }

    /// Coefficients in the order their variables were first added.
    pub(crate) fn terms(&self) -> &[(VarId, T)] {
        &self.coeffs
    }

    /// Move the coefficients out with their allocation, leaving an empty
    /// accumulator that retains only the hash table's.
    pub(crate) fn take_coeffs(&mut self) -> Vec<(VarId, T)> {
        let coeffs = std::mem::take(&mut self.coeffs);
        self.clear();

        coeffs
    }

    pub(crate) fn into_coeffs(self) -> Vec<(VarId, T)> {
        self.coeffs
    }

    pub(crate) fn extend_from_slice(&mut self, terms: &[(VarId, f64)]) {
        for &(v, c) in terms {
            self.add(v, c);
        }
    }

    /// Add `c` to `v`'s running coefficient, appending `v` the first time it is
    /// seen.
    #[inline]
    pub(crate) fn add(&mut self, v: VarId, c: f64) {
        if !self.hashed && self.add_unhashed(v, c) {
            return;
        }

        self.add_hashed(v, c);
    }

    #[expect(clippy::inline_always, reason = "a call per term slows unordered sums")]
    #[inline(always)]
    fn add_hashed(&mut self, v: VarId, c: f64) {
        match self.slot.entry(v) {
            std::collections::hash_map::Entry::Occupied(slot) => {
                self.coeffs[*slot.get()].1.accumulate(c);
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(self.coeffs.len());
                self.coeffs.push((v, T::start(c)));
            }
        }
    }

    /// Add a term without hashing.
    /// Returns `false`, with the coefficients so far indexed.
    #[inline]
    fn add_unhashed(&mut self, v: VarId, c: f64) -> bool {
        let Some(last) = self.coeffs.len().checked_sub(1) else {
            self.range = (v.0, v.0);
            self.gap = (0, 0);
            self.coeffs.push((v, T::start(c)));
            return true;
        };

        if self.claim_new(v.0) {
            self.coeffs.push((v, T::start(c)));
            return true;
        }

        for position in [self.hit + 1, last, 0, self.hit.wrapping_sub(1)] {
            if let Some((var, value)) = self.coeffs.get_mut(position)
                && *var == v
            {
                value.accumulate(c);
                self.hit = position;
                return true;
            }
        }

        self.scan_or_index(v, c)
    }

    /// Return whether `var` is certainly not in the non-empty `coeffs`, and
    /// record it if so.
    #[inline]
    fn claim_new(&mut self, var: u32) -> bool {
        let (low, high) = self.range;
        let opened = if var > high {
            self.range.1 = var;
            (high, var)
        } else if var < low {
            self.range.0 = var;
            (var, low)
        } else if self.gap.0 < var && var < self.gap.1 {
            if var - self.gap.0 < self.gap.1 - var {
                self.gap.0 = var;
            } else {
                self.gap.1 = var;
            }
            return true;
        } else {
            return false;
        };

        if opened.1 - opened.0 > self.gap.1 - self.gap.0 {
            self.gap = opened;
        }

        true
    }

    #[inline(never)]
    fn scan_or_index(&mut self, v: VarId, c: f64) -> bool {
        if self.coeffs.len() <= MAX_SCANNED_COEFFICIENTS {
            if let Some(position) = self.coeffs.iter().position(|(var, _)| *var == v) {
                self.coeffs[position].1.accumulate(c);
                self.hit = position;
            } else {
                self.coeffs.push((v, T::start(c)));
            }
            return true;
        }

        self.slot.reserve(self.coeffs.capacity());
        self.slot.extend(self.coeffs.iter().enumerate().map(|(slot, &(v, _))| (v, slot)));
        self.hashed = true;

        false
    }

    #[cfg(test)]
    pub(crate) fn term_capacity(&self) -> usize {
        self.coeffs.capacity()
    }

    #[cfg(test)]
    pub(crate) fn table_capacity(&self) -> usize {
        self.slot.capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const LONG: u32 = 48;

    /// Compared by bits.
    trait Bits: Accumulate + Copy {
        fn bits(self) -> (u64, u64);
    }

    impl Bits for f64 {
        fn bits(self) -> (u64, u64) {
            (self.to_bits(), 0)
        }
    }

    impl Bits for CompensatedSum {
        fn bits(self) -> (u64, u64) {
            let (sum, correction) = self.parts();
            (sum.to_bits(), correction.to_bits())
        }
    }

    fn bits<T: Bits>(coeffs: &[(VarId, T)]) -> Vec<(VarId, (u64, u64))> {
        coeffs.iter().map(|&(v, c)| (v, c.bits())).collect()
    }

    fn hash_only_reference<T: Bits>(terms: &[(VarId, f64)]) -> Vec<(VarId, (u64, u64))> {
        let mut coeffs: Vec<(VarId, T)> = Vec::new();
        let mut slot = FxHashMap::default();
        for &(v, c) in terms {
            let index = *slot.entry(v).or_insert(coeffs.len());
            if index == coeffs.len() {
                coeffs.push((v, T::start(c)));
            } else {
                coeffs[index].1.accumulate(c);
            }
        }
        bits(&coeffs)
    }

    fn check_cases<T: Bits>() {
        const MAX: u32 = u32::MAX;
        let interleaved = |i: u32| i / 2 + (i % 2) * LONG;
        let cases: Vec<(&str, Vec<u32>, bool)> = vec![
            ("empty", vec![], false),
            ("adjacent repeats", vec![0, 0, 3, 3, 3, 7], false),
            ("ascending", (0..LONG).collect(), false),
            ("descending", (0..LONG).rev().collect(), false),
            ("three passes", (0..3 * LONG).map(|i| i % LONG).collect(), false),
            ("growing passes", (0..LONG).chain(0..2 * LONG).chain(0..LONG).collect(), false),
            ("reversed repeat", (0..LONG).chain((0..LONG).rev()).collect(), false),
            ("descending repeat", (0..LONG).rev().chain((0..LONG).rev()).collect(), false),
            ("back and forth", (0..LONG).chain((0..LONG).rev()).chain(0..LONG).collect(), false),
            ("interleaved", (0..LONG).map(interleaved).collect(), false),
            ("interleaved repeat", (0..2 * LONG).map(|i| interleaved(i % LONG)).collect(), false),
            ("three families", (0..LONG).map(|i| i / 3 + (i % 3) * LONG).collect(), true),
            ("shuffled", (0..LONG).map(|i| i * 35 % LONG).collect(), true),
            ("second pass with new variables", (0..LONG).step_by(2).chain(0..LONG).collect(), true),
            // Small cases after large ones, so `reused` has spare capacity.
            ("small shuffled", vec![0, 5, 2, 7, 4, 1, 6, 3, 1, 6, 0, 3], false),
            ("extremes", vec![MAX, 0, 1, MAX - 1, MAX - 1, 1, 0, MAX], false),
            ("extremes outwards", vec![MAX / 2, MAX - 1, 1, MAX, 0, MAX / 2], false),
            ("smallest first", vec![0, MAX, 0, MAX, 1], false),
        ];
        let mut reused = CoeffAccum::<T>::with_capacity(0);

        for (name, variables, hashed) in &cases {
            for weights in [[0.1, 0.2, 0.3], [1.0, -1.0, 1.0], [-0.0, 0.0, -0.0], [1e308; 3]] {
                let terms: Vec<_> = variables
                    .iter()
                    .zip(weights.iter().cycle())
                    .map(|(&v, &c)| (VarId(v), c))
                    .collect();
                let expected = hash_only_reference::<T>(&terms);

                let mut fresh = CoeffAccum::<T>::with_capacity(terms.len());
                fresh.extend_from_slice(&terms);
                assert_eq!(bits(fresh.terms()), expected, "{name} {weights:?}");
                assert_eq!(fresh.hashed, *hashed, "{name}");

                reused.clear();
                let (head, tail) = terms.split_at(terms.len() / 2);
                reused.extend_from_slice(head);
                reused.reserve(200);
                reused.extend_from_slice(tail);
                assert_eq!(bits(reused.terms()), expected, "reused {name} {weights:?}");
                assert_eq!(reused.hashed, *hashed, "reused {name}");
            }
        }
    }

    #[test]
    fn accumulation_matches_a_hash_only_reference() {
        check_cases::<f64>();
        check_cases::<CompensatedSum>();
    }

    #[test]
    fn mixed_runs_accumulate_like_a_hash_only_reference() {
        let mut state = 1_u32;
        let mut random = |bound: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % bound
        };

        let mut acc = CoeffAccum::<f64>::with_capacity(0);
        let mut hashed = 0;
        for round in 0..5_000 {
            let span = [4, 40, 400][round % 3];
            let mut terms = Vec::new();
            for _ in 0..=random(6) {
                let (start, stride) = (random(span), random(4));
                let descending = random(2) == 0;
                for i in 0..random(24) {
                    let offset = i * stride;
                    let v = if descending { start.saturating_sub(offset) } else { start + offset };
                    terms.push((VarId(v), 0.1 * f64::from(1 + random(9))));
                }
            }

            acc.clear();
            acc.extend_from_slice(&terms);
            assert_eq!(bits(acc.terms()), hash_only_reference::<f64>(&terms), "{terms:?}");

            hashed += u32::from(acc.hashed);
        }
        assert!((500..4_500).contains(&hashed), "both lookups must be covered: {hashed}");
    }

    #[test]
    fn taking_coefficients_leaves_a_reusable_accumulator() {
        let mut acc = CoeffAccum::<f64>::with_capacity(0);
        acc.extend_from_slice(&(0..LONG).map(|i| (VarId(i * 35 % LONG), 1.0)).collect::<Vec<_>>());
        assert!(acc.hashed);
        assert_eq!(acc.take_coeffs().len(), LONG as usize);
        assert!(acc.terms().is_empty() && !acc.hashed);

        acc.extend_from_slice(&[(VarId(5), 1.0), (VarId(0), 2.0), (VarId(5), 3.0)]);
        assert_eq!(acc.take_coeffs(), [(VarId(5), 4.0), (VarId(0), 2.0)]);
    }
}
