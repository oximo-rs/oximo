//! Numerical curvature certificates for quadratic polynomials.

use rustc_hash::FxHashMap;

use crate::{HessianConversionError, QuadraticTerms, VarId};

/// Why the curvature of a quadratic polynomial could not be decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CurvatureError {
    /// A block of coupled variables is larger than the dense check accepts.
    #[error(
        "a block of {dimension} coupled variables exceeds the dense limit of {}",
        QuadraticTerms::MAX_CURVATURE_DIMENSION
    )]
    Dimension { dimension: usize },
    /// A Hessian entry is not finite.
    #[error(transparent)]
    Hessian(#[from] HessianConversionError),
}

/// Sparse rows `f_k` of a factored quadratic form `sum_k (f_k'x)^2`,
/// stored row-compressed.
#[derive(Clone, Debug, PartialEq)]
pub struct QuadraticFactor {
    offsets: Vec<usize>,
    entries: Vec<(VarId, f64)>,
}

impl Default for QuadraticFactor {
    fn default() -> Self {
        Self { offsets: vec![0], entries: Vec::new() }
    }
}

impl QuadraticFactor {
    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Row `k` as `(variable, coefficient)` pairs without zeros.
    #[must_use]
    pub fn row(&self, k: usize) -> &[(VarId, f64)] {
        &self.entries[self.offsets[k]..self.offsets[k + 1]]
    }

    /// All rows in order.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[(VarId, f64)]> + '_ {
        (0..self.len()).map(|k| self.row(k))
    }

    /// `sum_k (f_k'x)^2`, with `value(v)` the coordinate of `v`.
    pub fn evaluate(&self, mut value: impl FnMut(VarId) -> f64) -> f64 {
        self.rows().map(|row| row.iter().map(|&(v, c)| c * value(v)).sum::<f64>().powi(2)).sum()
    }

    /// Append a row, dropping zero coefficients. Empty rows are skipped.
    fn push_row(&mut self, row: impl IntoIterator<Item = (VarId, f64)>) {
        self.entries.extend(row.into_iter().filter(|&(_, c)| c != 0.0));
        if self.entries.len() > *self.offsets.last().expect("offsets start at zero") {
            self.offsets.push(self.entries.len());
        }
    }
}

/// The negative part `-scale * y * z` or `-scale * t^2` of a [`RotatedQuadratic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotatedHeads {
    /// A cross term `y * z` on two distinct variables.
    Product(VarId, VarId),
    /// A square `t^2`.
    Square(VarId),
}

impl RotatedHeads {
    /// The two factors of the head product, `(t, t)` for a square.
    #[must_use]
    pub fn pair(self) -> (VarId, VarId) {
        match self {
            Self::Product(y, z) => (y, z),
            Self::Square(t) => (t, t),
        }
    }
}

/// `x'Qx = ||F x||^2 - scale*heads` (or `-x'Qx` for the concave side), from
/// [`QuadraticTerms::rotated_convex_factor`] or [`QuadraticTerms::rotated_concave_factor`].
#[derive(Clone, Debug, PartialEq)]
pub struct RotatedQuadratic {
    factor: QuadraticFactor,
    heads: RotatedHeads,
    scale: f64,
}

impl RotatedQuadratic {
    /// Rows of `F`, over variables other than the heads.
    #[must_use]
    pub fn factor(&self) -> &QuadraticFactor {
        &self.factor
    }

    /// The variables of the negative head term.
    #[must_use]
    pub fn heads(&self) -> RotatedHeads {
        self.heads
    }

    /// The positive `scale` of the head term.
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale
    }
}

impl QuadraticTerms {
    /// Largest block of coupled quadratic variables whose curvature is
    /// checked.
    pub const MAX_CURVATURE_DIMENSION: usize = 512;

    /// Whether the polynomial is convex (positive semidefinite Hessian).
    ///
    /// Necessary conditions on the coefficients are checked exactly
    /// (a negative square coefficient, or a cross term on a variable without a
    /// square term). Other conditions are numerical were each coupled block is
    /// scaled to a unit diagonal and factored, and pivots below a tight tolerance
    /// relative to that diagonal count as zero.
    ///
    /// # Errors
    /// Returns [`CurvatureError::Dimension`] when a block of coupled
    /// variables exceeds [`Self::MAX_CURVATURE_DIMENSION`], and
    /// [`CurvatureError::Hessian`] when doubling a square coefficient
    /// overflows.
    pub fn is_convex(&self) -> Result<bool, CurvatureError> {
        self.semidefinite(1.0, None, false)
    }

    /// Whether the polynomial is concave, that is, whether its negation is
    /// convex. See [`Self::is_convex`].
    ///
    /// # Errors
    /// Same as [`Self::is_convex`].
    pub fn is_concave(&self) -> Result<bool, CurvatureError> {
        self.semidefinite(-1.0, None, false)
    }

    /// Rows with `sum_k (f_k'x)^2 = x'Qx` for the quadratic part, or `None`
    /// when not convex.
    ///
    /// Remainders that [`Self::is_convex`] treats as zero (entries within a
    /// tight tolerance of the unit-scaled diagonal) are dropped, so the factored
    /// form may fall short of `x'Qx` by about that tolerance times the scaled
    /// squared norm. A cone built from it is then a slight relaxation.
    ///
    /// # Errors
    /// Same as [`Self::is_convex`].
    pub fn convex_factor(&self) -> Result<Option<QuadraticFactor>, CurvatureError> {
        let mut factor = QuadraticFactor::default();
        Ok(self.semidefinite(1.0, Some(&mut factor), false)?.then_some(factor))
    }

    /// Like [`Self::convex_factor`], for `-x'Qx`.
    ///
    /// # Errors
    /// Same as [`Self::is_convex`].
    pub fn concave_factor(&self) -> Result<Option<QuadraticFactor>, CurvatureError> {
        let mut factor = QuadraticFactor::default();
        Ok(self.semidefinite(-1.0, Some(&mut factor), false)?.then_some(factor))
    }

    /// Rotated-cone shape of `x'Qx`, as `||F x||^2 - scale*y*z` with
    /// `F` a factor of a convex remainder, or `None` when there is no such shape.
    ///
    /// Recognized head shapes:
    /// - one negative cross term `-scale * y * z` on two variables
    ///   that have no other quadratic entry, [`RotatedHeads::Product`],
    /// - one negative square `-scale * t^2` on a variable that has no other quadratic
    ///   entry, [`RotatedHeads::Square`].
    ///
    /// The set `x'Qx <= 0` is a rotated cone only where both heads have the
    /// same sign. Checking that is left to the caller.
    ///
    /// # Errors
    /// Same as [`Self::is_convex`].
    pub fn rotated_convex_factor(&self) -> Result<Option<RotatedQuadratic>, CurvatureError> {
        self.rotated_factor(false)
    }

    /// Like [`Self::rotated_convex_factor`], for `-x'Qx`.
    ///
    /// # Errors
    /// Same as [`Self::is_convex`].
    pub fn rotated_concave_factor(&self) -> Result<Option<RotatedQuadratic>, CurvatureError> {
        self.rotated_factor(true)
    }

    /// Rotated-cone shape of `x'Qx`, or of `-x'Qx` when `concave`.
    fn rotated_factor(&self, concave: bool) -> Result<Option<RotatedQuadratic>, CurvatureError> {
        let sign = if concave { -1.0 } else { 1.0 };
        if self.quadratic().iter().all(|&(_, _, coefficient)| sign * coefficient >= 0.0) {
            return Ok(None);
        }

        let mut entries: FxHashMap<VarId, usize> = FxHashMap::default();
        for &(row, column, _) in self.quadratic() {
            *entries.entry(row).or_default() += 1;
            if row != column {
                *entries.entry(column).or_default() += 1;
            }
        }

        let mut head = None;
        for (index, &(row, column, coefficient)) in self.quadratic().iter().enumerate() {
            if sign * coefficient >= 0.0 || entries[&row] != 1 || entries[&column] != 1 {
                continue;
            }
            if head.is_some() {
                return Ok(None);
            }
            head = Some((index, row, column, -sign * coefficient));
        }
        let Some((index, row, column, scale)) = head else {
            return Ok(None);
        };

        let remainder = self
            .quadratic()
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != index)
            .map(|(_, &entry)| entry)
            .collect();
        let remainder = Self::from_canonical_parts(remainder, Vec::new(), 0.0);
        let mut factor = QuadraticFactor::default();
        if !remainder.semidefinite(sign, Some(&mut factor), true)? {
            return Ok(None);
        }

        // Stored pairs have `row >= column`.
        let heads = if row == column {
            RotatedHeads::Square(row)
        } else {
            RotatedHeads::Product(column, row)
        };
        Ok(Some(RotatedQuadratic { factor, heads, scale }))
    }

    /// Whether `sign` times the Hessian is positive semidefinite.
    ///
    /// `strict` certifies coupled blocks without the numerical tolerance.
    fn semidefinite(
        &self,
        sign: f64,
        mut factor: Option<&mut QuadraticFactor>,
        strict: bool,
    ) -> Result<bool, CurvatureError> {
        let mut index: FxHashMap<VarId, usize> = FxHashMap::default();
        let mut variables = Vec::new();
        let mut diagonal = Vec::new();
        let mut cross = Vec::new();
        for entry in self.checked_hessian_entries() {
            let (row, column, value) = entry?;
            let mut position = |v: VarId| {
                *index.entry(v).or_insert_with(|| {
                    diagonal.push(0.0);
                    variables.push(v);
                    diagonal.len() - 1
                })
            };
            let (i, j) = (position(row), position(column));
            if i == j {
                diagonal[i] += sign * value;
            } else if value != 0.0 {
                cross.push((i, j, sign * value));
            }
        }

        // Exact necessary conditions:
        // - nonnegative diagonal,
        // - no coupling through a zero diagonal entry.
        if diagonal.iter().any(|&d| d < 0.0)
            || cross.iter().any(|&(i, j, _)| diagonal[i] == 0.0 || diagonal[j] == 0.0)
        {
            return Ok(false);
        }

        // `x'Qx = x'Hx / 2`, so a factor row scales by `sqrt(d / 2)`.
        let member = |d: f64| (d * 0.5).sqrt();
        if let Some(factor) = factor.as_deref_mut() {
            let mut coupled = vec![false; diagonal.len()];
            for &(i, j, _) in &cross {
                coupled[i] = true;
                coupled[j] = true;
            }
            for (i, &d) in diagonal.iter().enumerate() {
                if !coupled[i] {
                    factor.push_row([(variables[i], member(d))]);
                }
            }
        }

        for (members, entries) in blocks(diagonal.len(), &cross) {
            let n = members.len();
            if n > Self::MAX_CURVATURE_DIMENSION {
                return Err(CurvatureError::Dimension { dimension: n });
            }

            // Scale to a unit diagonal.
            let mut local = FxHashMap::default();
            let mut scale = Vec::with_capacity(n);
            let mut row_scale = Vec::with_capacity(n);
            for (k, &i) in members.iter().enumerate() {
                local.insert(i, k);
                scale.push(diagonal[i].sqrt());
                row_scale.push(member(diagonal[i]));
            }

            let mut matrix = vec![0.0; n * n];
            for k in 0..n {
                matrix[k * n + k] = 1.0;
            }
            for (i, j, value) in entries {
                let (a, b) = (local[&i], local[&j]);
                let scaled = value / scale[a] / scale[b];
                matrix[a * n + b] += scaled;
                matrix[b * n + a] += scaled;
            }

            let semidefinite = match factor.as_deref_mut() {
                Some(factor) => factor_semidefinite::<true>(n, matrix, strict, |row| {
                    factor.push_row(row.map(|(k, c)| (variables[members[k]], c * row_scale[k])));
                }),
                None => factor_semidefinite::<false>(n, matrix, strict, |_| {}),
            };
            if !semidefinite {
                return Ok(false);
            }
        }

        Ok(true)
    }
}

/// A cross term `(row, column, value)` in local positions.
type Entry = (usize, usize, f64);

/// Variables of one coupled block and the cross terms among them.
type Block = (Vec<usize>, Vec<Entry>);

/// Group cross terms into blocks of variables connected by cross terms.
/// Variables without cross terms belong to no block.
fn blocks(n: usize, cross: &[Entry]) -> Vec<Block> {
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }

    let mut parent: Vec<usize> = (0..n).collect();
    for &(i, j, _) in cross {
        let (a, b) = (root(&mut parent, i), root(&mut parent, j));
        parent[a.max(b)] = a.min(b);
    }

    let mut block = vec![usize::MAX; n];
    let mut result: Vec<Block> = Vec::new();
    for &(i, j, value) in cross {
        let r = root(&mut parent, i);
        if block[r] == usize::MAX {
            block[r] = result.len();
            result.push(Default::default());
        }
        result[block[r]].1.push((i, j, value));
    }
    for i in 0..n {
        let r = root(&mut parent, i);
        if block[r] != usize::MAX {
            result[block[r]].0.push(i);
        }
    }

    result
}

#[cfg(test)]
fn positive_semidefinite(n: usize, a: Vec<f64>) -> bool {
    factor_semidefinite::<false>(n, a, false, |_| {})
}

/// Symmetric elimination with diagonal pivoting on a dense row-major matrix
/// whose diagonal is at most about one.
/// Returns whether `a` is semidefinite.
///
/// Pivots below a tolerance relative to the unit diagonal count as zero.
///
/// With `strict`, the certificate uses no tolerance.
fn factor_semidefinite<const ROWS: bool>(
    n: usize,
    mut a: Vec<f64>,
    strict: bool,
    mut row: impl FnMut(&mut dyn Iterator<Item = (usize, f64)>),
) -> bool {
    #[expect(clippy::cast_precision_loss, reason = "dimension is at most 512")]
    let negligible = 64.0 * f64::EPSILON * n as f64;
    let tolerance = if strict { 0.0 } else { negligible };
    let mut order: Vec<usize> = if ROWS { (0..n).collect() } else { Vec::new() };

    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j])).expect("rows");
        if p != k {
            for c in 0..n {
                a.swap(k * n + c, p * n + c);
            }
            for r in 0..n {
                a.swap(r * n + k, r * n + p);
            }
            if ROWS {
                order.swap(k, p);
            }
        }

        let pivot = a[k * n + k];
        if pivot.is_nan() || pivot <= tolerance {
            return (k..n).all(|i| (k..n).all(|j| a[i * n + j].abs() <= tolerance));
        }

        for i in k + 1..n {
            let coupling = a[i * n + k];
            if coupling * coupling > pivot * (a[i * n + i] + tolerance) {
                return false;
            }
        }

        if ROWS && pivot > negligible {
            let root = pivot.sqrt();
            row(&mut (k..n).map(|i| (order[i], a[i * n + k] / root)).filter(|&(_, c)| c != 0.0));
        }

        for i in k + 1..n {
            let factor = a[i * n + k] / pivot;
            if factor == 0.0 {
                continue;
            }
            let (head, tail) = a.split_at_mut(i * n);
            let pivot_row = &head[k * n + k + 1..k * n + n];
            for (x, &y) in tail[k + 1..n].iter_mut().zip(pivot_row) {
                *x -= factor * y;
            }
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terms(quadratic: Vec<(VarId, VarId, f64)>) -> QuadraticTerms {
        QuadraticTerms::from_coefficients(quadratic, Vec::new(), 0.0).unwrap()
    }

    /// `sum (x_i - x_{i-1})^2` over a chain of `n` variables.
    fn chain(n: u32) -> QuadraticTerms {
        terms(
            (0..n)
                .flat_map(|i| {
                    let square = if i == 0 || i == n - 1 { 1.0 } else { 2.0 };
                    let cross = (i > 0).then(|| (VarId(i), VarId(i - 1), -2.0));
                    std::iter::once((VarId(i), VarId(i), square)).chain(cross)
                })
                .collect(),
        )
    }

    #[test]
    fn semidefiniteness_accepts_singular_and_rejects_indefinite_matrices() {
        let psd = |n, a: &[f64]| positive_semidefinite(n, a.to_vec());

        assert!(psd(2, &[1.0, 1.0, 1.0, 1.0]));
        assert!(psd(3, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.5, 0.25]));
        assert!(psd(2, &[0.0; 4]));
        assert!(!psd(2, &[1.0, 2.0, 2.0, 1.0]));
        assert!(!psd(2, &[0.0, 1.0, 1.0, 0.0]));
        assert!(!psd(2, &[1.0, 0.0, 0.0, -1e-6]));
        assert!(!psd(3, &[1.0, 0.0, 0.0, 0.0, 0.0, 1e-3, 0.0, 1e-3, 0.0]));
        assert!(!psd(2, &[1.0, 1.0 + 1e-10, 1.0 + 1e-10, 1.0]));
    }

    #[test]
    fn strict_factors_certify_roundoff_pivots_without_emitting_them() {
        let rows = |a: &[f64], strict| {
            let mut count = 0;
            let certified = factor_semidefinite::<true>(2, a.to_vec(), strict, |_| count += 1);
            certified.then_some(count)
        };

        let tiny = 2f64.powi(-54);
        let positive = [1.0, 0.5, 0.5, 0.25 + tiny];
        assert_eq!(rows(&positive, true), Some(1));
        assert_eq!(rows(&positive, false), Some(1));

        let negative = [1.0, 0.5, 0.5, 0.25 - tiny];
        assert_eq!(rows(&negative, true), None);
        assert_eq!(rows(&negative, false), Some(1));
        assert_eq!(rows(&[1.0, 0.5, 0.5, 1.0], true), Some(2));
    }

    #[test]
    fn curvature_follows_the_sign_of_the_hessian() {
        let (x, y) = (VarId(0), VarId(1));

        let affine = terms(Vec::new());
        assert_eq!((affine.is_convex(), affine.is_concave()), (Ok(true), Ok(true)));

        let squares = terms(vec![(x, x, 1.0), (y, y, 2.0)]);
        assert_eq!((squares.is_convex(), squares.is_concave()), (Ok(true), Ok(false)));

        let saddle = terms(vec![(x, x, 1.0), (y, y, -1.0)]);
        assert_eq!((saddle.is_convex(), saddle.is_concave()), (Ok(false), Ok(false)));

        let bilinear = terms(vec![(y, x, 1.0)]);
        assert_eq!((bilinear.is_convex(), bilinear.is_concave()), (Ok(false), Ok(false)));

        let negated = terms(vec![(x, x, -1.0), (y, x, 2.0), (y, y, -1.0)]);
        assert_eq!((negated.is_convex(), negated.is_concave()), (Ok(false), Ok(true)));
    }

    #[test]
    fn curvature_is_relative_to_each_variable_and_not_the_largest_entry() {
        let (x, y) = (VarId(0), VarId(1));

        assert_eq!(terms(vec![(x, x, 1e20), (y, y, -1.0)]).is_convex(), Ok(false));

        // Det 1e20 - (1e10 + 1)^2 < 0.
        let b = 1e10 + 1.0;
        let coupled = terms(vec![(x, x, 0.5e20), (y, x, b), (y, y, 0.5)]);
        assert_eq!(coupled.is_convex(), Ok(false));

        // (1e10 x + y)^2, convex and singular.
        let square = terms(vec![(x, x, 1e20), (y, x, 2e10), (y, y, 1.0)]);
        assert_eq!(square.is_convex(), Ok(true));
        assert_eq!(terms(vec![(x, x, 1.0), (y, x, 1e-300)]).is_convex(), Ok(false));
    }

    #[test]
    fn curvature_checks_independent_blocks_beyond_the_dense_limit() {
        // sum (x_2i - x_2i+1)^2 over 1000 pairs.
        let pairs = (0..2000).step_by(2).flat_map(|i| {
            let (a, b) = (VarId(i), VarId(i + 1));
            [(a, a, 1.0), (b, a, -2.0), (b, b, 1.0)]
        });
        let separable = terms(pairs.collect());
        assert_eq!(separable.is_convex(), Ok(true));
        assert_eq!(separable.is_concave(), Ok(false));

        let max = u32::try_from(QuadraticTerms::MAX_CURVATURE_DIMENSION).unwrap();
        assert_eq!(chain(max).is_convex(), Ok(true));
    }

    /// `sum_k (f_k'x)^2` at `x`.
    fn factored(rows: &QuadraticFactor, x: &[f64]) -> f64 {
        rows.evaluate(|v| x[v.index()])
    }

    #[test]
    fn factors_reproduce_the_quadratic_part() {
        let q = QuadraticTerms::from_coefficients(
            vec![
                (VarId(0), VarId(0), 2.0),
                (VarId(0), VarId(1), 2.0),
                (VarId(1), VarId(1), 3.0),
                (VarId(2), VarId(2), 4.0),
                (VarId(2), VarId(3), -4.0),
                (VarId(3), VarId(3), 1.0),
                (VarId(4), VarId(4), 0.5),
            ],
            vec![(VarId(0), 7.0)],
            1.0,
        )
        .unwrap();
        let rows = q.convex_factor().unwrap().unwrap();
        assert_eq!(rows.len(), 4, "the singular block contributes one row");

        for x in [[1.0, -2.0, 0.5, 3.0, -1.0], [0.3, 0.1, -4.0, 2.0, 6.0]] {
            let exact =
                2.0 * x[0] * x[0] + 2.0 * x[0] * x[1] + 3.0 * x[1] * x[1] + 4.0 * x[2] * x[2]
                    - 4.0 * x[2] * x[3]
                    + x[3] * x[3]
                    + 0.5 * x[4] * x[4];
            assert!((factored(&rows, &x) - exact).abs() <= 1e-12 * exact.abs().max(1.0));
        }
        assert_eq!(q.concave_factor().unwrap(), None);

        let negated = terms(vec![(VarId(0), VarId(0), -3.0), (VarId(0), VarId(1), 1.0)]);
        assert_eq!(negated.concave_factor().unwrap(), None, "coupling through a zero diagonal");

        for (c, root) in [(1.0, 1.0), (4.0, 2.0), (0.25, 0.5), (2.0, 2f64.sqrt())] {
            let rows = terms(vec![(VarId(0), VarId(0), c)]).convex_factor().unwrap().unwrap();
            assert_eq!(rows.row(0), [(VarId(0), root)], "c={c}");
        }
        let rotated = terms(vec![(VarId(0), VarId(0), 1.0), (VarId(2), VarId(1), -1.0)]);
        let rotated = rotated.rotated_convex_factor().unwrap().unwrap();
        assert_eq!(rotated.factor().row(0), [(VarId(0), 1.0)], "x^2 - y z");

        let concave = terms(vec![(VarId(1), VarId(1), -3.0)]);
        let rows = concave.concave_factor().unwrap().unwrap();
        assert!((factored(&rows, &[0.0, 2.0]) - 12.0).abs() < 1e-12);
        assert_eq!(chain(6).is_convex(), Ok(chain(6).convex_factor().unwrap().is_some()));
    }

    #[test]
    fn rotated_factors_split_one_isolated_head_from_a_convex_remainder() {
        let (x, w, y, z) = (VarId(0), VarId(1), VarId(2), VarId(3));
        let rotated = |q: Vec<(VarId, VarId, f64)>, sign: f64| {
            let quadratic = terms(q);
            if sign > 0.0 {
                quadratic.rotated_convex_factor()
            } else {
                quadratic.rotated_concave_factor()
            }
            .unwrap()
        };

        // x^2 - 3 y z.
        let cone = vec![(x, x, 1.0), (z, y, -3.0)];
        let found = rotated(cone.clone(), 1.0).unwrap();
        assert_eq!((found.heads(), found.scale()), (RotatedHeads::Product(y, z), 3.0));
        assert!((factored(found.factor(), &[2.0, 0.0, 0.0, 0.0]) - 4.0).abs() < 1e-12);

        let negated = cone.iter().map(|&(a, b, c)| (a, b, -c)).collect();
        assert_eq!(rotated(negated, -1.0), Some(found));
        assert_eq!(rotated(cone, -1.0), None);

        let block = rotated(vec![(x, x, 1.0), (w, x, -1.0), (w, w, 1.0), (z, y, -2.0)], 1.0);
        let block = block.unwrap();
        assert_eq!(block.heads(), RotatedHeads::Product(y, z));

        let at = [1.0, 3.0, 0.0, 0.0];
        assert!((factored(block.factor(), &at) - 7.0).abs() < 1e-12);

        //`-y z`, `x^2 - 4 t^2`.
        let hyperbolic = rotated(vec![(z, y, -1.0)], 1.0).unwrap();
        assert!(hyperbolic.factor().is_empty());

        let square = rotated(vec![(x, x, 1.0), (z, z, -4.0)], 1.0).unwrap();
        assert_eq!((square.heads(), square.scale()), (RotatedHeads::Square(z), 4.0));
        assert_eq!(square.heads().pair(), (z, z));
        assert_eq!(rotated(vec![(x, x, 1.0), (z, y, 1.0)], 1.0), None, "positive bilinear");
        assert_eq!(rotated(vec![(w, x, -1.0), (z, y, -1.0)], 1.0), None, "two heads");
        assert_eq!(rotated(vec![(y, y, 1.0), (z, y, -1.0)], 1.0), None, "squared head");
        assert_eq!(rotated(vec![(x, x, 1.0), (y, x, 1.0), (z, y, -1.0)], 1.0), None);
        assert_eq!(rotated(vec![(x, x, 1.0), (w, w, -1.0), (z, y, -1.0)], 1.0), None);
        assert_eq!(rotated(vec![(x, x, 1.0)], 1.0), None, "no head");

        let singular = vec![(x, x, 1.0), (w, x, -2.0), (w, w, 1.0), (z, y, -1.0)];
        assert!(rotated(singular, 1.0).is_some());

        let near = vec![(x, x, 1.0), (w, x, 2.0 * (1.0 + 1e-15)), (w, w, 1.0)];
        assert_eq!(terms(near.clone()).is_convex(), Ok(true));
        let near_cone = near.into_iter().chain([(z, y, -1.0)]).collect();
        assert_eq!(rotated(near_cone, 1.0), None, "negative pivot within the tolerance");
    }

    #[test]
    fn curvature_rejects_oversized_blocks() {
        let n = QuadraticTerms::MAX_CURVATURE_DIMENSION + 1;
        assert_eq!(
            chain(u32::try_from(n).unwrap()).is_convex(),
            Err(CurvatureError::Dimension { dimension: n })
        );
    }
}
