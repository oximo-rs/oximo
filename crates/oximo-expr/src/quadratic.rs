use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::arena::{ArenaAccess, ExprArena, ExprId, ExprNode, UnaryOp, VarId};
use crate::constant::ConstantValues;

/// Canonical polynomial coefficients of a degree-at-most-two expression.
///
/// ```text
/// f(x) = constant + sum_i linear_i * x_i + sum_(i,j) quadratic_ij * x_i * x_j
/// ```
/// Each unordered variable pair is stored once, with the larger variable first.
/// Diagonal and off-diagonal entries both carry the coefficient as written.
/// Derivatives and solver matrices are derived explicitly at their respective boundaries.
#[derive(Clone, Debug)]
pub struct QuadraticTerms {
    /// Stored terms `(row, col, coefficient)`.
    /// Each pair has `row >= col`.
    pub(crate) quadratic: Vec<(VarId, VarId, f64)>,
    /// Stored linear coefficients.
    pub(crate) linear: Vec<(VarId, f64)>,
    /// The constant term `f(0)`.
    pub(crate) constant: f64,
    linear_ordered: bool,
    quadratic_ordered: bool,
    // Shared sign of the nonconstant coefficients.
    negated: bool,
    canonical: std::sync::OnceLock<Box<CanonicalCoefficients>>,
}

impl Default for QuadraticTerms {
    fn default() -> Self {
        Self::from_canonical_parts(Vec::new(), Vec::new(), 0.0)
    }
}

#[derive(Clone, Debug, Default)]
struct CanonicalCoefficients {
    linear: std::sync::OnceLock<Vec<(VarId, f64)>>,
    quadratic: std::sync::OnceLock<Vec<(VarId, VarId, f64)>>,
    diagonal_magnitudes: std::sync::OnceLock<Option<(f64, f64)>>,
}

impl QuadraticTerms {
    /// Construct from ordinary quadratic and linear coefficients and a constant.
    /// Merge duplicates, orient unordered pairs, sort by column then row, and
    /// remove exact zeros. A diagonal coefficient `c` means `c*x*x`.
    ///
    /// # Errors
    /// Rejects nonfinite input or coefficient accumulation overflow.
    pub fn from_coefficients(
        quadratic: Vec<(VarId, VarId, f64)>,
        linear: Vec<(VarId, f64)>,
        constant: f64,
    ) -> Result<Self, crate::QuadraticBuildError> {
        let mut acc = crate::quadratic_builder::Accumulator::default();
        if !constant.is_finite() {
            return Err(crate::QuadraticBuildError::NonFiniteInput);
        }
        acc.constant = constant;
        for (v, c) in linear {
            acc.add_linear(v, c)?;
        }
        for (a, b, c) in quadratic {
            acc.add_quadratic(a, b, c)?;
        }
        Ok(acc.into_terms())
    }

    /// Import full lower-triangle Hessian entries explicitly.
    /// Diagonals are halved once.
    ///
    /// # Errors
    /// Rejects nonfinite input, accumulation overflow, or a diagonal whose exact
    /// half is unrepresentable (including odd subnormal Hessian entries).
    pub fn from_hessian(
        hessian: Vec<(VarId, VarId, f64)>,
        linear: Vec<(VarId, f64)>,
        constant: f64,
    ) -> Result<Self, crate::QuadraticImportError> {
        let hessian = crate::LowerTriangularHessian::new(hessian)?;
        let mut terms = Self::from_coefficients(Vec::new(), linear, constant)?;
        terms.quadratic = hessian.into_polynomial_coefficients()?;
        Ok(terms)
    }

    pub(crate) fn from_canonical_parts(
        quadratic: Vec<(VarId, VarId, f64)>,
        linear: Vec<(VarId, f64)>,
        constant: f64,
    ) -> Self {
        Self {
            quadratic,
            linear,
            constant,
            linear_ordered: true,
            quadratic_ordered: true,
            negated: false,
            canonical: std::sync::OnceLock::new(),
        }
    }

    /// Sorted, unique, nonzero linear coefficients.
    pub fn linear(&self) -> &[(VarId, f64)] {
        if self.linear_ordered && !self.negated {
            &self.linear
        } else {
            self.canonical().linear.get_or_init(|| {
                let mut linear = self.linear.clone();
                if self.negated {
                    for (_, coefficient) in &mut linear {
                        *coefficient = -*coefficient;
                    }
                }
                if !self.linear_ordered {
                    linear.sort_unstable_by_key(|(v, _)| v.0);
                }
                linear
            })
        }
    }

    /// Sorted, unique, nonzero polynomial coefficients, each unordered pair once.
    pub fn quadratic(&self) -> &[(VarId, VarId, f64)] {
        if self.quadratic_ordered && !self.negated {
            &self.quadratic
        } else {
            self.canonical().quadratic.get_or_init(|| {
                let mut quadratic = self.quadratic.clone();
                if self.negated {
                    for (_, _, coefficient) in &mut quadratic {
                        *coefficient = -*coefficient;
                    }
                }
                if !self.quadratic_ordered {
                    quadratic.sort_unstable_by_key(|(a, b, _)| (b.0, a.0));
                }
                quadratic
            })
        }
    }

    /// Minimum and maximum absolute diagonal polynomial coefficient, or `None`
    /// when there are no diagonal terms.
    pub fn diagonal_coefficient_magnitude_bounds(&self) -> Option<(f64, f64)> {
        *self.canonical().diagonal_magnitudes.get_or_init(|| {
            let mut minimum = f64::INFINITY;
            let mut maximum: f64 = 0.0;
            for &(row, column, coefficient) in &self.quadratic {
                if row == column {
                    minimum = minimum.min(coefficient.abs());
                    maximum = maximum.max(coefficient.abs());
                }
            }
            (maximum != 0.0).then_some((minimum, maximum))
        })
    }

    /// Allocated coefficient storage, including cached views and summaries.
    pub fn coefficient_storage_bytes(&self) -> usize {
        let bytes = |linear: usize, quadratic: usize| {
            linear * std::mem::size_of::<(VarId, f64)>()
                + quadratic * std::mem::size_of::<(VarId, VarId, f64)>()
        };
        bytes(self.linear.capacity(), self.quadratic.capacity())
            + self.canonical.get().map_or(0, |v| {
                std::mem::size_of::<CanonicalCoefficients>()
                    + bytes(
                        v.linear.get().map_or(0, Vec::capacity),
                        v.quadratic.get().map_or(0, Vec::capacity),
                    )
            })
    }

    pub fn constant(&self) -> f64 {
        self.constant
    }

    /// Whether the public coefficient view is canonical and finite.
    pub fn is_canonical(&self) -> bool {
        self.constant.is_finite()
            && self.linear().iter().all(|&(_, c)| c.is_finite() && c != 0.0)
            && self.linear().windows(2).all(|w| w[0].0.0 < w[1].0.0)
            && self.quadratic().iter().all(|&(a, b, h)| a.0 >= b.0 && h.is_finite() && h != 0.0)
            && self.quadratic().windows(2).all(|w| (w[0].1.0, w[0].0.0) < (w[1].1.0, w[1].0.0))
    }

    fn canonical(&self) -> &CanonicalCoefficients {
        self.canonical.get_or_init(Box::default)
    }

    pub(crate) fn invalidate_linear(&mut self, order_changed: bool) {
        self.linear_ordered &= !order_changed;
        if let Some(cache) = self.canonical.get_mut() {
            cache.linear.take();
        }
    }

    pub(crate) fn invalidate_quadratic(&mut self, order_changed: bool) {
        self.quadratic_ordered &= !order_changed;
        if let Some(cache) = self.canonical.get_mut() {
            cache.quadratic.take();
            cache.diagonal_magnitudes.take();
        }
    }

    pub(crate) fn invalidate_view(&mut self) {
        self.canonical.take();
    }

    pub(crate) fn coefficient_sign(&self) -> f64 {
        if self.negated { -1.0 } else { 1.0 }
    }

    /// Negate validated finite coefficients.
    pub(crate) fn negate(&mut self) {
        self.negated = !self.negated;
        self.constant = -self.constant;
        self.invalidate_view();
    }

    fn canonical_clone(&self) -> Self {
        Self::from_canonical_parts(self.quadratic().to_vec(), self.linear().to_vec(), self.constant)
    }

    /// Full lower-triangle second derivatives.
    ///
    /// The mathematical Hessian can overflow even when the polynomial coefficients are finite.
    /// Use [`Self::checked_hessian_entries`] when a finite solver matrix is required.
    pub fn hessian_entries(&self) -> impl ExactSizeIterator<Item = (VarId, VarId, f64)> + '_ {
        self.quadratic().iter().map(|&(a, b, c)| (a, b, if a == b { 2.0 * c } else { c }))
    }

    /// Variable IDs used by the affine and quadratic coefficients (duplicates allowed).
    pub fn variables(&self) -> impl Iterator<Item = VarId> + '_ {
        self.linear()
            .iter()
            .map(|&(v, _)| v)
            .chain(self.quadratic().iter().flat_map(|&(a, b, _)| [a, b]))
    }

    fn polynomial(&self) -> Poly {
        let sign = self.coefficient_sign();
        let mut poly = Poly {
            linear: self.linear.iter().map(|&(v, c)| (v, sign * c)).collect(),
            constant: self.constant,
            ..Poly::default()
        };
        for &(a, b, c) in &self.quadratic {
            poly.quad.insert(pair(a, b), sign * c);
        }
        poly
    }
}

/// Internal accumulator while walking the expression. `quad` keys are ordered
/// `(min, max)` variable pairs and hold the polynomial coefficient of
/// `x_i * x_j`, including the coefficient of `x_i^2` on the diagonal.
#[derive(Clone, Default)]
struct Poly {
    quad: FxHashMap<(VarId, VarId), f64>,
    linear: FxHashMap<VarId, f64>,
    constant: f64,
}

impl Poly {
    fn add_monomial(&mut self, term: Monomial) {
        match term.degree {
            0 => self.constant += term.coefficient,
            1 => {
                self.constant += 0.0;
                *self.linear.entry(term.variables[0]).or_insert(0.0) += term.coefficient;
            }
            2 => {
                self.constant += 0.0;
                *self.quad.entry(pair(term.variables[0], term.variables[1])).or_insert(0.0) +=
                    term.coefficient;

                // Preserve the general product's zero linear entries for a
                // surrounding nonfinite scale.
                self.linear.entry(term.variables[0]).or_insert(0.0);
                self.linear.entry(term.variables[1]).or_insert(0.0);
            }
            _ => unreachable!("bounded monomial degree"),
        }
    }

    fn constant(c: f64) -> Self {
        Self { constant: c, ..Self::default() }
    }

    fn var(v: VarId) -> Self {
        let mut linear = FxHashMap::with_capacity_and_hasher(1, FxBuildHasher);
        linear.insert(v, 1.0);
        Self { linear, ..Self::default() }
    }

    fn is_constant(&self) -> bool {
        self.is_linear() && self.linear.is_empty()
    }

    fn is_linear(&self) -> bool {
        self.quad.is_empty()
    }

    fn coefficients(&self) -> impl Iterator<Item = &f64> {
        self.linear.values().chain(self.quad.values())
    }

    fn coefficients_mut(&mut self) -> impl Iterator<Item = &mut f64> {
        self.linear.values_mut().chain(self.quad.values_mut())
    }

    fn scale(mut self, s: f64) -> Self {
        self.constant *= s;
        for c in self.coefficients_mut() {
            *c *= s;
        }
        self
    }

    fn divide(mut self, divisor: f64) -> Self {
        self.constant /= divisor;
        for c in self.coefficients_mut() {
            *c /= divisor;
        }

        self
    }

    fn neg(self) -> Self {
        self.scale(-1.0)
    }

    fn add_assign(&mut self, other: Poly) {
        self.constant += other.constant;
        for (v, c) in other.linear {
            *self.linear.entry(v).or_insert(0.0) += c;
        }
        for (k, c) in other.quad {
            *self.quad.entry(k).or_insert(0.0) += c;
        }
    }
}

/// Ordered `(min, max)` variable pair, used as the canonical quad key.
fn pair(a: VarId, b: VarId) -> (VarId, VarId) {
    if a.0 <= b.0 { (a, b) } else { (b, a) }
}

/// Multiply two linear polynomials, producing the degree-2 product. Both
/// operands must be linear (`quad` empty), the caller guarantees this.
fn mul_linear(a: &Poly, b: &Poly) -> Poly {
    let mut out = Poly::constant(a.constant * b.constant);
    // a.constant * b.linear + b.constant * a.linear
    for (v, c) in &b.linear {
        *out.linear.entry(*v).or_insert(0.0) += a.constant * c;
    }
    for (v, c) in &a.linear {
        *out.linear.entry(*v).or_insert(0.0) += b.constant * c;
    }
    // a.linear[i] * b.linear[j] -> quad term x_i x_j
    for (vi, ci) in &a.linear {
        for (vj, cj) in &b.linear {
            *out.quad.entry(pair(*vi, *vj)).or_insert(0.0) += ci * cj;
        }
    }
    out
}

/// Expand a square with one hash insertion per unordered pair.
fn square_linear(p: &Poly) -> Poly {
    let n = p.linear.len();
    let mut out = Poly {
        constant: p.constant * p.constant,
        linear: FxHashMap::with_capacity_and_hasher(n, FxBuildHasher),
        quad: FxHashMap::with_capacity_and_hasher(n * (n + 1) / 2, FxBuildHasher),
    };

    let terms: Vec<_> = p.linear.iter().map(|(&v, &c)| (v, c)).collect();
    for (i, &(vi, ci)) in terms.iter().enumerate() {
        let linear = p.constant * ci;
        out.linear.insert(vi, (0.0 + linear) + linear);
        out.quad.insert((vi, vi), 0.0 + ci * ci);
        for &(vj, cj) in &terms[i + 1..] {
            let product = ci * cj;
            out.quad.insert(pair(vi, vj), (0.0 + product) + product);
        }
    }

    out
}

/// Recursively interpret `id` as a polynomial of degree `<= 2`. Returns `None`
/// for anything of higher degree and for functions of variables. Parameters and
/// functions of them fold to their live value (a degree-0 constant).
#[cfg(test)]
fn recursive_poly(arena: &ExprArena, id: ExprId) -> Option<Poly> {
    let constant = || {
        crate::constant::constant_value(arena, id)
            .filter(|value| value.is_finite())
            .map(Poly::constant)
    };
    match arena.node(id) {
        ExprNode::Const(c) => Some(Poly::constant(*c)),
        ExprNode::Var(v) => Some(Poly::var(*v)),
        ExprNode::Linear { coeffs, constant } => {
            let mut linear: FxHashMap<VarId, f64> =
                FxHashMap::with_capacity_and_hasher(coeffs.len(), FxBuildHasher);
            for (v, c) in coeffs {
                *linear.entry(*v).or_insert(0.0) += *c;
            }
            Some(Poly { linear, constant: *constant, ..Poly::default() })
        }
        ExprNode::Quadratic(q) => Some(q.polynomial()),
        ExprNode::Unary(UnaryOp::Neg, inner) => recursive_poly(arena, *inner).map(Poly::neg),
        ExprNode::Add(children) => {
            let mut acc = Poly::default();
            for child in children {
                acc.add_assign(recursive_poly(arena, *child)?);
            }
            Some(acc)
        }
        ExprNode::Mul(children) => {
            let mut acc = Poly::constant(1.0);
            for child in children {
                let p = recursive_poly(arena, *child)?;
                acc = if acc.is_constant() {
                    p.scale(acc.constant)
                } else if p.is_constant() {
                    acc.scale(p.constant)
                } else if acc.is_linear() && p.is_linear() {
                    mul_linear(&acc, &p)
                } else {
                    return None;
                };
            }
            Some(acc)
        }
        ExprNode::Pow(base, exp) => {
            let ExprNode::Const(e) = arena.node(*exp) else { return constant() };
            if !e.is_finite() || (*e - e.round()).abs() >= f64::EPSILON || *e < 0.0 {
                return constant();
            }
            match e.round() {
                n if n < 0.5 => Some(Poly::constant(1.0)),
                n if n < 1.5 => recursive_poly(arena, *base),
                n if n < 2.5 => {
                    let p = recursive_poly(arena, *base)?;
                    if !p.is_linear() {
                        return None;
                    }
                    Some(mul_linear(&p, &p))
                }
                _ => constant(),
            }
        }
        ExprNode::Param(p) => Some(Poly::constant(arena.param_value(*p))),
        ExprNode::Div(num, den) => {
            let divisor = crate::constant::constant_value(arena, *den)
                .filter(|divisor| divisor.is_finite() && *divisor != 0.0)?;
            recursive_poly(arena, *num).map(|poly| poly.divide(divisor))
        }
        ExprNode::Atan2(_, _)
        | ExprNode::Binary(_, _, _)
        | ExprNode::Min(_)
        | ExprNode::Max(_)
        | ExprNode::Unary(_, _) => constant(),
    }
}

struct PolyFolder<'a, A: ArenaAccess + ?Sized> {
    arena: &'a A,
    root: ExprId,
    flatten_sums: &'a std::cell::Cell<Option<bool>>,
    sum_magnitude: &'a std::cell::Cell<f64>,
    constants: &'a ConstantValues,
}

/// A bounded probe for a single term.
#[derive(Clone, Copy)]
struct Monomial {
    variables: [VarId; 2],
    degree: usize,
    coefficient: f64,
}

const MONOMIAL_VISITS: usize = 64;

fn monomial(arena: &(impl ArenaAccess + ?Sized), id: ExprId) -> Option<Monomial> {
    let mut remaining = MONOMIAL_VISITS;
    monomial_with_budget(arena, id, 0, &mut remaining)
}

#[expect(clippy::float_cmp, reason = "only exact squares and zero constant terms qualify")]
fn monomial_with_budget(
    arena: &(impl ArenaAccess + ?Sized),
    id: ExprId,
    depth: usize,
    remaining: &mut usize,
) -> Option<Monomial> {
    if depth == 8 {
        return None;
    }

    // Depth alone cannot bound repeated visits to shared, wide products.
    *remaining = remaining.checked_sub(1)?;
    let constant = |coefficient| Monomial { variables: [VarId(0); 2], degree: 0, coefficient };
    let term = match arena.get(id) {
        ExprNode::Const(c) => constant(*c),
        ExprNode::Param(p) => constant(arena.param_value(*p)),
        ExprNode::Var(v) => Monomial { variables: [*v, *v], degree: 1, coefficient: 1.0 },
        ExprNode::Linear { coeffs, constant: c } if coeffs.is_empty() => constant(*c),
        ExprNode::Linear { coeffs, constant: c } if coeffs.len() == 1 && *c == 0.0 => {
            Monomial { variables: [coeffs[0].0; 2], degree: 1, coefficient: 0.0 + coeffs[0].1 }
        }
        ExprNode::Unary(UnaryOp::Neg, child) => {
            let mut term = monomial_with_budget(arena, *child, depth + 1, remaining)?;
            term.coefficient *= -1.0;
            term
        }
        ExprNode::Mul(children) => {
            let mut acc = constant(1.0);
            for &child in children {
                let term = monomial_with_budget(arena, child, depth + 1, remaining)?;
                if acc.degree + term.degree > 2 {
                    return None;
                }

                let coefficient = if acc.degree == 0 || term.degree == 0 {
                    acc.coefficient * term.coefficient
                } else {
                    0.0 + acc.coefficient * term.coefficient
                };

                for &v in &term.variables[..term.degree] {
                    acc.variables[acc.degree] = v;
                    acc.degree += 1;
                }
                acc.coefficient = coefficient;
                if !coefficient.is_finite() {
                    return None;
                }
            }

            acc
        }
        ExprNode::Pow(base, exponent) if matches!(arena.get(*exponent), ExprNode::Const(e) if *e == 2.0) =>
        {
            let mut term = monomial_with_budget(arena, *base, depth + 1, remaining)?;
            if term.degree > 1 {
                return None;
            }

            term.variables[1] = term.variables[0];
            term.degree *= 2;
            term.coefficient = 0.0 + term.coefficient * term.coefficient;
            term
        }
        _ => return None,
    };

    term.coefficient.is_finite().then_some(term)
}

fn flat_monomials(arena: &(impl ArenaAccess + ?Sized), children: &[ExprId]) -> Option<Poly> {
    if !children.first().into_iter().chain(children.last()).any(|&id| {
        matches!(
            arena.get(id),
            ExprNode::Mul(_) | ExprNode::Pow(_, _) | ExprNode::Unary(UnaryOp::Neg, _)
        )
    }) {
        return None;
    }

    monomial(arena, *children.first()?)?;
    monomial(arena, *children.last()?)?;
    let mut acc = Poly {
        quad: FxHashMap::with_capacity_and_hasher(children.len(), FxBuildHasher),
        ..Poly::default()
    };
    for &child in children {
        let term = monomial(arena, child)?;
        acc.add_monomial(term);
    }

    Some(acc)
}

#[inline(never)]
fn flat_poly(arena: &(impl ArenaAccess + ?Sized), children: &[ExprId]) -> Option<Poly> {
    let terminal = |id| match arena.get(id) {
        ExprNode::Const(_) | ExprNode::Var(_) | ExprNode::Param(_) => true,
        ExprNode::Linear { coeffs, .. } => coeffs.len() <= 1,
        _ => false,
    };
    if children.first().is_some_and(|&id| !terminal(id))
        || children.last().is_some_and(|&id| !terminal(id))
    {
        return None;
    }
    let mut acc = Poly::default();
    for &child in children {
        match arena.get(child) {
            ExprNode::Var(var) => {
                *acc.linear.entry(*var).or_insert(0.0) += 1.0;
                acc.constant += 0.0;
            }
            ExprNode::Const(value) => acc.constant += value,
            ExprNode::Param(param) => acc.constant += arena.param_value(*param),
            ExprNode::Linear { coeffs, constant } if coeffs.len() <= 1 => {
                for &(var, coefficient) in coeffs {
                    // Poly's ordinary leaf path first adds the coefficient
                    // to +0; preserve that IEEE sign behavior here too.
                    *acc.linear.entry(var).or_insert(0.0) += 0.0 + coefficient;
                }
                acc.constant += constant;
            }
            _ => return None,
        }
    }
    Some(acc)
}
enum PolyOp {
    Add,
    Mul,
    Neg,
    Identity,
    Square,
    Divide(f64),
}
struct PolyState<'a> {
    rest: &'a [ExprId],
    pending: crate::fold::SumFrames<'a>,
    value: Option<Poly>,
    op: PolyOp,
}

impl<A: ArenaAccess + ?Sized> PolyFolder<'_, A> {
    /// The finite value of an operator node without variables.
    fn constant(&self, id: ExprId) -> Option<Poly> {
        self.constants
            .get(self.arena, id, true)
            .filter(|value| value.is_finite())
            .map(Poly::constant)
    }
}

impl<'a, A: ArenaAccess + ?Sized> crate::fold::Folder for PolyFolder<'a, A> {
    type Value = Poly;
    type State = PolyState<'a>;

    fn start(&self, id: ExprId) -> std::ops::ControlFlow<Option<Poly>, Self::State> {
        use std::ops::ControlFlow::{Break, Continue};
        let (rest, op, value) = match self.arena.get(id) {
            ExprNode::Const(c) => return Break(Some(Poly::constant(*c))),
            ExprNode::Param(p) => return Break(Some(Poly::constant(self.arena.param_value(*p)))),
            ExprNode::Var(v) => return Break(Some(Poly::var(*v))),
            ExprNode::Linear { coeffs, constant } => {
                let mut linear = FxHashMap::with_capacity_and_hasher(coeffs.len(), FxBuildHasher);
                for &(v, c) in coeffs {
                    *linear.entry(v).or_insert(0.0) += c;
                }
                return Break(Some(Poly { linear, constant: *constant, ..Poly::default() }));
            }
            ExprNode::Quadratic(q) => return Break(Some(q.polynomial())),
            ExprNode::Add(c) => {
                if let Some(poly) = flat_monomials(self.arena, c) {
                    return Break(Some(poly));
                }
                (c.as_slice(), PolyOp::Add, Poly::default())
            }
            ExprNode::Mul(c) if c.len() == 2 && c[0] == c[1] => {
                (&c[..1], PolyOp::Square, Poly::default())
            }
            ExprNode::Mul(c) => (c.as_slice(), PolyOp::Mul, Poly::constant(1.0)),
            ExprNode::Unary(UnaryOp::Neg, c) => {
                (std::slice::from_ref(c), PolyOp::Neg, Poly::default())
            }
            ExprNode::Pow(base, exp) => {
                let ExprNode::Const(e) = self.arena.get(*exp) else {
                    return Break(self.constant(id));
                };
                if !e.is_finite() || (*e - e.round()).abs() >= f64::EPSILON || *e < 0.0 {
                    return Break(self.constant(id));
                }
                let op = match e.round() {
                    n if n < 0.5 => return Break(Some(Poly::constant(1.0))),
                    n if n < 1.5 => PolyOp::Identity,
                    n if n < 2.5 => PolyOp::Square,
                    _ => return Break(self.constant(id)),
                };
                (std::slice::from_ref(base), op, Poly::default())
            }
            ExprNode::Div(numerator, denominator) => {
                let divisor = self.constant(*denominator).map(|poly| poly.constant);
                let Some(divisor) = divisor.filter(|&divisor| divisor != 0.0) else {
                    return Break(None);
                };
                (std::slice::from_ref(numerator), PolyOp::Divide(divisor), Poly::default())
            }
            ExprNode::Unary(..)
            | ExprNode::Atan2(..)
            | ExprNode::Binary(..)
            | ExprNode::Min(_)
            | ExprNode::Max(_) => return Break(self.constant(id)),
        };
        Continue(PolyState { rest, pending: None, op, value: Some(value) })
    }

    fn next(&self, state: &mut Self::State) -> std::ops::ControlFlow<Option<Poly>, ExprId> {
        use std::ops::ControlFlow::{Break, Continue};
        if state.value.is_none() {
            return Break(None);
        }
        loop {
            let Some((&child, tail)) = state.rest.split_first() else {
                if let Some((next, previous_constant)) =
                    state.pending.as_mut().and_then(|frames| frames.pop())
                {
                    let acc = state.value.as_mut().expect("checked above");
                    acc.constant += previous_constant;
                    state.rest = next;
                    continue;
                }
                break;
            };
            state.rest = tail;
            if matches!(state.op, PolyOp::Add) {
                let acc = state.value.as_mut().expect("checked above");
                // Avoid creating a one-entry hash table for every variable in a sum.
                match self.arena.get(child) {
                    ExprNode::Var(v) => {
                        acc.constant += 0.0;
                        *acc.linear.entry(*v).or_insert(0.0) += 1.0;
                        crate::fold::record_sum_magnitude(self.sum_magnitude, 1.0);
                        continue;
                    }
                    ExprNode::Const(c) => {
                        acc.constant += c;
                        crate::fold::record_sum_magnitude(self.sum_magnitude, *c);
                        continue;
                    }
                    ExprNode::Param(p) => {
                        let value = self.arena.param_value(*p);
                        acc.constant += value;
                        crate::fold::record_sum_magnitude(self.sum_magnitude, value);
                        continue;
                    }
                    ExprNode::Quadratic(q) => {
                        // We borrow the stored coefficients since converting each leaf
                        // to Poly would allocate maps only to merge and discard them.
                        let sign = q.coefficient_sign();
                        acc.constant += q.constant;
                        let mut magnitude = 0.0;
                        for &(v, c) in &q.linear {
                            let c = sign * c;
                            *acc.linear.entry(v).or_insert(0.0) += c;
                            magnitude += c.abs();
                        }
                        for &(a, b, c) in &q.quadratic {
                            let c = sign * c;
                            *acc.quad.entry(pair(a, b)).or_insert(0.0) += c;
                            magnitude += c.abs();
                        }

                        crate::fold::record_sum_magnitude(
                            self.sum_magnitude,
                            q.constant.abs() + magnitude,
                        );

                        continue;
                    }
                    _ => {}
                }

                // Nested sums may be inlined by the DAG folder before start()
                // sees them, so we accumulate their monomials directly too.
                if let Some(term) = monomial(self.arena, child) {
                    if term.degree == 2 && acc.quad.is_empty() {
                        acc.quad.reserve(tail.len() + 1);
                    }
                    crate::fold::record_sum_magnitude(self.sum_magnitude, term.coefficient);
                    acc.add_monomial(term);
                    continue;
                }
            }

            return Continue(child);
        }

        Break(state.value.take())
    }

    fn accept(&self, state: &mut Self::State, p: Poly) {
        if matches!(state.op, PolyOp::Add) {
            crate::fold::record_sum_magnitude(
                self.sum_magnitude,
                p.constant.abs() + p.coefficients().map(|c| c.abs()).sum::<f64>(),
            );
            state.value.as_mut().expect("successful sum").add_assign(p);
            return;
        }
        let acc = state.value.take().expect("failed products terminate before requesting children");
        state.value = match state.op {
            PolyOp::Add => unreachable!("handled above"),
            PolyOp::Mul if acc.is_constant() => Some(p.scale(acc.constant)),
            PolyOp::Mul if p.is_constant() => Some(acc.scale(p.constant)),
            PolyOp::Mul if acc.is_linear() && p.is_linear() => Some(mul_linear(&acc, &p)),
            PolyOp::Neg => Some(p.neg()),
            PolyOp::Identity => Some(p),
            PolyOp::Divide(divisor) => Some(p.divide(divisor)),
            PolyOp::Square if p.is_linear() => Some(square_linear(&p)),
            PolyOp::Mul | PolyOp::Square => None,
        };
    }

    fn inline(&self, state: &mut Self::State, child: ExprId) -> bool {
        if matches!(state.op, PolyOp::Add)
            && let ExprNode::Add(children) = self.arena.get(child)
        {
            let flatten = self.flatten_sums.get().unwrap_or_else(|| {
                let flatten = !crate::linear::bounded_affine(self.arena, &[self.root], true);
                self.flatten_sums.set(Some(flatten));
                flatten
            });
            if !flatten {
                return false;
            }
            let acc = state.value.as_mut().expect("successful sum");
            state.pending.get_or_insert_with(Box::default).push((state.rest, acc.constant));
            acc.constant = 0.0;
            state.rest = children;
            return true;
        }
        false
    }
}

fn as_poly(arena: &(impl ArenaAccess + ?Sized), mut id: ExprId) -> Option<Poly> {
    let mut negations = 0;
    while let ExprNode::Unary(UnaryOp::Neg, child) = arena.get(id) {
        id = *child;
        negations += 1;
    }
    if negations == 0
        && let ExprNode::Add(children) = arena.get(id)
        && let Some(poly) = flat_poly(arena, children)
    {
        return Some(poly);
    }
    let flatten_sums = std::cell::Cell::new(None);
    let sum_magnitude = std::cell::Cell::new(0.0);
    let constants = ConstantValues::default();
    let mut value = crate::fold::fold(
        arena,
        id,
        PolyFolder {
            arena,
            root: id,
            flatten_sums: &flatten_sums,
            sum_magnitude: &sum_magnitude,
            constants: &constants,
        },
    )?;
    if flatten_sums.get() == Some(true)
        && (!sum_magnitude.get().is_finite()
            || !value.constant.is_finite()
            || value.coefficients().any(|c| !c.is_finite()))
        && crate::fold::finite_inputs(arena, &[id], true)
    {
        value = crate::fold::fold(
            arena,
            id,
            PolyFolder {
                arena,
                root: id,
                flatten_sums: &std::cell::Cell::new(Some(false)),
                sum_magnitude: &std::cell::Cell::new(f64::INFINITY),
                constants: &constants,
            },
        )?;
    }
    if negations != 0 {
        for coefficient in value.coefficients_mut() {
            for _ in 0..negations {
                *coefficient *= -1.0;
            }
        }
        for _ in 0..negations {
            value.constant *= -1.0;
        }
    }
    Some(value)
}

/// Snapshot the quadratic structure of `id`, if it is a polynomial of degree
/// `<= 2`. Returns the polynomial quadratic and linear
/// coefficients, and the constant (see [`QuadraticTerms`]).
///
/// `None` is returned for any expression `classify` would call
/// `Nonlinear` (degree `> 2`, transcendentals, non-integer/negative powers,
/// division by an expression with variables). Parameters are folded to their
/// current arena values, so a polynomial whose coefficients are parameters or
/// functions of them is still extracted.
///
/// A purely linear (or constant) expression yields no quadratic terms.
/// Nonfinite extracted coefficients (including arithmetic overflow) return `None`.
pub fn extract_quadratic(arena: &ExprArena, id: ExprId) -> Option<QuadraticTerms> {
    extract_quadratic_access(arena, id)
}

pub(crate) fn extract_quadratic_access(
    arena: &(impl ArenaAccess + ?Sized),
    id: ExprId,
) -> Option<QuadraticTerms> {
    if let ExprNode::Quadratic(q) = arena.get(id) {
        return Some(q.canonical_clone());
    }
    dense_expanded_quadratic(arena, id)
        .or_else(|| as_poly(arena, id).map(canonicalize))
        .filter(QuadraticTerms::is_canonical)
}

/// Share compact coefficients without copying their vectors.
///
/// A compact quadratic root is published before sharing so later consuming
/// arithmetic cannot change it in place. Other representations return newly
/// extracted coefficients without publishing the root.
pub fn extract_quadratic_shared(
    arena: &ExprArena,
    id: ExprId,
) -> Option<std::sync::Arc<QuadraticTerms>> {
    if let ExprNode::Quadratic(terms) = arena.get(id) {
        arena.seal(id);
        return Some(std::sync::Arc::clone(terms));
    }
    extract_quadratic(arena, id).map(std::sync::Arc::new)
}

fn canonicalize(poly: Poly) -> QuadraticTerms {
    let mut quadratic: Vec<_> =
        poly.quad.into_iter().filter(|(_, c)| *c != 0.0).map(|((lo, hi), c)| (hi, lo, c)).collect();
    let mut linear: Vec<_> = poly.linear.into_iter().filter(|(_, c)| *c != 0.0).collect();
    linear.sort_unstable_by_key(|(v, _)| v.0);
    quadratic.sort_unstable_by_key(|(r, c, _)| (c.0, r.0));
    QuadraticTerms::from_canonical_parts(quadratic, linear, poly.constant)
}

/// Recognize compact quadratic monomials without treating them as expanded
/// products, whose Poly representation also includes zero linear entries.
fn dense_monomial(arena: &(impl ArenaAccess + ?Sized), id: ExprId) -> Option<Monomial> {
    if let ExprNode::Quadratic(q) = arena.get(id) {
        let &[(a, b, c)] = q.quadratic.as_slice() else { return None };
        if !q.linear.is_empty() || q.constant != 0.0 {
            return None;
        }

        let coefficient = q.coefficient_sign() * c;
        return coefficient.is_finite().then_some(Monomial {
            variables: [a, b],
            degree: 2,
            coefficient,
        });
    }

    monomial(arena, id)
}

/// Extract canonical quadratic coefficients from a wide sum of expanded or
/// compact quadratic monomials, optionally combined with a leading affine node.
///
/// Accumulate duplicate terms in a dense triangular buffer for variable IDs
/// `0..64`, remove exact zeros, and emit canonical polynomial pairs, linear
/// coefficients, and constant in canonical order without hashing or sorting.
///
/// Return `None` when the expression shape, variable IDs, or finite accumulation
/// requirements do not fit this path, allowing `extract_quadratic` to fall back
/// to the general polynomial extractor.
fn dense_expanded_quadratic(
    arena: &(impl ArenaAccess + ?Sized),
    root: ExprId,
) -> Option<QuadraticTerms> {
    const VARIABLES: usize = 64;
    const TRIANGLE: usize = VARIABLES * (VARIABLES + 1) / 2;
    const MIN_TERMS: usize = 128;

    let ExprNode::Add(children) = arena.get(root) else { return None };
    let (affine, terms) = if children.len() >= MIN_TERMS {
        if let ExprNode::Linear { coeffs, constant } = arena.get(children[0]) {
            (Some((coeffs, *constant)), &children[1..])
        } else {
            (None, children.as_slice())
        }
    } else if let [linear, quadratic] = children.as_slice()
        && let ExprNode::Linear { coeffs, constant } = arena.get(*linear)
        && let ExprNode::Add(terms) = arena.get(*quadratic)
        && terms.len() >= MIN_TERMS
    {
        (Some((coeffs, *constant)), terms.as_slice())
    } else {
        return None;
    };

    // Reject common large-variable sums before allocating dense scratch.
    for &endpoint in [terms.first()?, terms.last()?] {
        let term = dense_monomial(arena, endpoint)?;
        if term.degree != 2 || term.variables.iter().any(|v| v.index() >= VARIABLES) {
            return None;
        }
    }
    let mut linear = [0.0_f64; VARIABLES];
    let mut constant = 0.0;

    if let Some((coeffs, offset)) = affine {
        if !offset.is_finite() {
            return None;
        }
        constant += offset;
        for &(v, c) in coeffs {
            let value = linear.get_mut(v.index())?;
            *value += c;
            if !value.is_finite() {
                return None;
            }
        }
    }

    let mut quadratic = vec![0.0_f64; TRIANGLE];
    let mut magnitude = 0.0_f64;
    for &id in terms {
        let term = dense_monomial(arena, id)?;
        if term.degree != 2 {
            return None;
        }
        let (lo, hi) = pair(term.variables[0], term.variables[1]);
        let (lo, hi) = (lo.index(), hi.index());
        if hi >= VARIABLES {
            return None;
        }

        // Column-major triangular order.
        let index = lo * (2 * VARIABLES - lo + 1) / 2 + hi - lo;
        quadratic[index] += term.coefficient;
        magnitude += term.coefficient.abs();
        if !quadratic[index].is_finite() || !magnitude.is_finite() {
            return None;
        }
    }

    let mut output = Vec::with_capacity(terms.len().min(TRIANGLE));
    let mut index = 0;
    for col in 0..VARIABLES {
        for row in col..VARIABLES {
            let coefficient = quadratic[index];
            index += 1;
            if coefficient != 0.0 {
                output.push((
                    VarId(u32::try_from(row).expect("bounded dense row")),
                    VarId(u32::try_from(col).expect("bounded dense column")),
                    coefficient,
                ));
            }
        }
    }

    let linear = linear
        .into_iter()
        .enumerate()
        .filter(|&(_, coefficient)| coefficient != 0.0)
        .map(|(v, coefficient)| {
            (VarId(u32::try_from(v).expect("bounded dense variable")), coefficient)
        })
        .collect();

    Some(QuadraticTerms::from_canonical_parts(output, linear, constant))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coefficient_views_follow_negation_scaling_and_cancellation() {
        use crate::quadratic_builder::{NumericLeaf, QuadraticSlots, merge_unique, scale_unique};

        let mut terms = QuadraticTerms::from_coefficients(
            vec![(VarId(0), VarId(0), 2.0), (VarId(1), VarId(1), 3.0)],
            vec![(VarId(0), 4.0)],
            5.0,
        )
        .unwrap();
        let mut slots = QuadraticSlots::default();
        assert_eq!(terms.diagonal_coefficient_magnitude_bounds(), Some((2.0, 3.0)));

        scale_unique(&mut terms, &mut slots, -1.0).unwrap();
        assert_eq!(terms.linear(), [(VarId(0), -4.0)]);
        assert_eq!(
            terms.hessian_entries().collect::<Vec<_>>(),
            [(VarId(0), VarId(0), -4.0), (VarId(1), VarId(1), -6.0)]
        );
        assert_eq!(terms.constant().to_bits(), (-5.0_f64).to_bits());
        assert_eq!(terms.diagonal_coefficient_magnitude_bounds(), Some((2.0, 3.0)));

        scale_unique(&mut terms, &mut slots, 2.0).unwrap();
        let delta = QuadraticTerms::from_coefficients(
            vec![(VarId(0), VarId(0), 4.0), (VarId(1), VarId(1), 6.0)],
            vec![(VarId(0), 8.0)],
            0.0,
        )
        .unwrap();
        merge_unique(&mut terms, &mut slots, NumericLeaf::Quadratic(&delta), 1.0).unwrap();
        assert_eq!(terms.linear(), []);
        assert_eq!(terms.quadratic(), []);
        assert_eq!(terms.diagonal_coefficient_magnitude_bounds(), None);
        assert_eq!(terms.constant().to_bits(), (-10.0_f64).to_bits());

        scale_unique(&mut terms, &mut slots, -1.0).unwrap();
        assert_eq!(terms.constant().to_bits(), 10.0_f64.to_bits());
        assert!(terms.is_canonical());
    }

    #[test]
    fn negated_coefficients_survive_general_parent_extraction() {
        let arena = crate::ExprArenaCell::new(ExprArena::new());
        let x = crate::Expr::from_var(&arena, VarId(0));
        let y = crate::Expr::from_var(&arena, VarId(1));
        let parameter = arena.borrow_mut().new_param(2.0);
        let p = crate::Expr::from_param(&arena, parameter);
        let expression = p * (3.0 - (x.square() + y.square() + 2.0 * x + 5.0));
        let terms = extract_quadratic(&arena.borrow(), expression.id()).unwrap();
        assert_eq!(terms.quadratic(), [(VarId(0), VarId(0), -2.0), (VarId(1), VarId(1), -2.0)]);
        assert_eq!(terms.linear(), [(VarId(0), -4.0)]);
        assert_eq!(terms.constant().to_bits(), (-4.0_f64).to_bits());
    }

    #[test]
    fn negated_affine_coefficients_survive_node_emission() {
        use crate::quadratic_builder::{QuadraticSlots, push_quadratic, scale_unique};

        let mut terms =
            QuadraticTerms::from_coefficients(vec![], vec![(VarId(0), 2.0)], 3.0).unwrap();
        scale_unique(&mut terms, &mut QuadraticSlots::default(), -1.0).unwrap();
        let mut arena = ExprArena::new();
        let root = push_quadratic(&mut arena, terms);
        let linear = crate::extract_linear(&arena, root).unwrap();
        assert_eq!(linear.coeffs.as_ref(), [(VarId(0), -2.0)]);
        assert_eq!(linear.constant.to_bits(), (-3.0_f64).to_bits());
        assert_eq!(
            crate::evaluate(&arena, root, &&[4.0][..]).unwrap().to_bits(),
            (-11.0_f64).to_bits()
        );
    }

    #[test]
    fn coefficient_construction_accepts_finite_diagonals_without_doubling() {
        let mut arena = ExprArena::new();
        let cell = crate::ExprArenaCell::new(ExprArena::new());
        let mut builder = crate::QuadraticBuilder::new(&cell);
        builder.add_monomial_raw(1e308, VarId(0), VarId(0)).unwrap();
        assert_eq!(builder.build_terms().quadratic(), [(VarId(0), VarId(0), 1e308)]);

        builder.add_monomial_raw(1e308, VarId(0), VarId(0)).unwrap();
        builder.add_monomial_raw(-1e308, VarId(0), VarId(0)).unwrap();
        assert_eq!(builder.build_terms().quadratic(), []);

        builder.add_monomial_raw(f64::MAX, VarId(0), VarId(0)).unwrap();
        assert_eq!(
            builder.add_monomial_raw(f64::MAX, VarId(0), VarId(0)).unwrap_err(),
            crate::QuadraticBuildError::AccumulationOverflow
        );
        assert_eq!(builder.build_terms().quadratic()[0].2, f64::MAX);

        let terms =
            QuadraticTerms::from_coefficients(vec![(VarId(0), VarId(0), 1e308)], Vec::new(), 0.0)
                .unwrap();
        assert_eq!(terms.quadratic(), [(VarId(0), VarId(0), 1e308)]);
        assert!(terms.hessian_entries().next().unwrap().2.is_infinite());

        let root = arena.push(ExprNode::Quadratic(std::sync::Arc::new(terms)));
        assert_eq!(crate::evaluate(&arena, root, &&[0.0][..]).unwrap(), 0.0);
    }

    #[test]
    fn hessian_import_is_explicit_and_rejects_lossy_diagonal_conversion() {
        let tiny = f64::from_bits(1);
        for h in [tiny, 3.0 * tiny, f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1)] {
            assert_eq!(
                QuadraticTerms::from_hessian(vec![(VarId(0), VarId(0), h)], Vec::new(), 0.0)
                    .unwrap_err(),
                crate::QuadraticImportError::Hessian(crate::HessianConversionError {
                    row: VarId(0),
                    column: VarId(0),
                    value: h,
                    kind: crate::HessianConversionErrorKind::InexactDiagonal
                })
            );
        }

        let terms = QuadraticTerms::from_hessian(
            vec![(VarId(0), VarId(0), tiny), (VarId(0), VarId(0), tiny)],
            Vec::new(),
            0.0,
        )
        .unwrap();
        assert_eq!(terms.quadratic()[0].2.to_bits(), tiny.to_bits());

        let terms = QuadraticTerms::from_hessian(
            vec![(VarId(0), VarId(0), 6.0), (VarId(1), VarId(0), 5.0)],
            Vec::new(),
            0.0,
        )
        .unwrap();
        assert_eq!(terms.quadratic(), [(VarId(0), VarId(0), 3.0), (VarId(1), VarId(0), 5.0)]);
    }

    fn assert_same_terms(actual: &QuadraticTerms, expected: &QuadraticTerms) {
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        assert!(same(actual.constant, expected.constant), "constant");
        assert_eq!(actual.linear.len(), expected.linear.len());
        assert_eq!(actual.quadratic.len(), expected.quadratic.len());

        for (&(v, a), &(w, b)) in actual.linear.iter().zip(&expected.linear) {
            assert_eq!(v, w);
            assert!(same(a, b), "linear {v:?}: {a} != {b}");
        }
        for (&(r, c, a), &(s, d, b)) in actual.quadratic.iter().zip(&expected.quadratic) {
            assert_eq!((r, c), (s, d));
            assert!(same(a, b), "Hessian ({r:?}, {c:?}): {a} != {b}");
        }
    }

    #[test]
    fn dense_expanded_sums_match_general_extraction_across_parameters_and_grouping() {
        let mut arena = ExprArena::new();
        let vars: Vec<_> = (0..50).map(|v| arena.var(VarId(v))).collect();
        let parameter = arena.new_param(1.0);
        let p = arena.param(parameter);
        let mut terms = smallvec::SmallVec::new();
        for i in 0..650 {
            let coefficient = arena.push(ExprNode::Const(if i % 3 == 0 { -1.5 } else { 0.75 }));
            let scaled = arena.push(ExprNode::Mul(smallvec::smallvec![coefficient, p]));
            terms.push(arena.push(ExprNode::Mul(smallvec::smallvec![
                scaled,
                vars[i % 50],
                vars[(i * 7) % 50],
            ])));
        }

        let affine = arena.push(ExprNode::Linear {
            coeffs: vec![(VarId(0), 1e16), (VarId(0), -1e16), (VarId(0), 1.0), (VarId(49), -3.0)],
            constant: -0.0,
        });
        let sum = arena.push(ExprNode::Add(terms.clone()));
        let nested = arena.push(ExprNode::Add(smallvec::smallvec![affine, sum]));
        terms.insert(0, affine);
        let flat = arena.push(ExprNode::Add(terms));
        for value in [1.0, 0.0, -0.0, -1.0, 1e-300, 1e300] {
            arena.set_param_value(parameter, value).unwrap();
            for root in [sum, nested, flat] {
                let expected = canonicalize(as_poly(&arena, root).unwrap());
                let actual = extract_quadratic(&arena, root).unwrap();
                assert_same_terms(&actual, &expected);
                assert!(dense_expanded_quadratic(&arena, root).is_some());
            }
        }

        let product = arena.push(ExprNode::Mul(smallvec::smallvec![vars[49], vars[3]]));
        let zero = arena.push(ExprNode::Const(0.0));
        let padding = arena.push(ExprNode::Mul(smallvec::smallvec![zero, vars[0], vars[0]]));
        let mut terms = vec![padding; 650];
        terms[0] = product;
        let root = arena.push(ExprNode::Add(terms.into()));
        let actual = dense_expanded_quadratic(&arena, root).unwrap();
        assert_eq!(actual.quadratic, vec![(VarId(49), VarId(3), 1.0)]);
    }

    #[test]
    fn dense_expanded_sums_fall_back_for_sparse_ids_overflow_and_nonlinear_terms() {
        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let far = arena.var(VarId(1_000_000));
        let product = arena.push(ExprNode::Mul(smallvec::smallvec![x, x]));
        let sparse = arena.push(ExprNode::Mul(smallvec::smallvec![x, far]));
        let huge = arena.push(ExprNode::Const(1e308));
        let overflow = arena.push(ExprNode::Mul(smallvec::smallvec![huge, x, x]));
        let nonlinear = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        let infinity = arena.push(ExprNode::Const(f64::INFINITY));
        let nan = arena.push(ExprNode::Const(f64::NAN));
        let infinite = arena.push(ExprNode::Mul(smallvec::smallvec![infinity, x, x]));
        let not_a_number = arena.push(ExprNode::Mul(smallvec::smallvec![nan, x, x]));

        for middle in [sparse, overflow, nonlinear, infinite, not_a_number] {
            let mut terms: smallvec::SmallVec<_> = vec![product; 130].into();
            terms[64] = middle;
            if middle == overflow {
                terms[65] = overflow;
            }

            let root = arena.push(ExprNode::Add(terms));
            assert!(dense_expanded_quadratic(&arena, root).is_none());

            let expected =
                as_poly(&arena, root).map(canonicalize).filter(QuadraticTerms::is_canonical);
            let actual = extract_quadratic(&arena, root);
            match (actual, expected) {
                (Some(a), Some(b)) => assert_same_terms(&a, &b),
                (None, None) => {}
                _ => panic!("fallback changed polynomial recognition"),
            }
        }
    }

    #[test]
    fn dense_expanded_sums_preserve_randomized_coefficient_bits_and_triangle_boundaries() {
        let mut seed = 0x6412_9e37_u64;
        for _ in 0..64 {
            let mut arena = ExprArena::new();
            let vars: Vec<_> = (0..64).map(|v| arena.var(VarId(v))).collect();
            let mut terms = smallvec::SmallVec::new();
            for _ in 0..256 {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let i = usize::try_from((seed >> 32) % 64).unwrap();
                let j = usize::try_from((seed >> 40) % 64).unwrap();
                let value = [0.0, -0.0, 1.0, -1.0, 1e-300, 1e300]
                    [usize::try_from((seed >> 48) % 6).unwrap()];
                let c = arena.push(ExprNode::Const(value));
                terms.push(arena.push(ExprNode::Mul(smallvec::smallvec![c, vars[i], vars[j]])));
            }
            let root = arena.push(ExprNode::Add(terms));
            let fast = dense_expanded_quadratic(&arena, root).expect("bounded dense sum");
            assert_same_terms(&fast, &canonicalize(as_poly(&arena, root).unwrap()));
        }
    }

    fn assert_same_poly(actual: &Poly, expected: &Poly) {
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
        assert!(same(actual.constant, expected.constant), "constant");
        assert_eq!(actual.linear.len(), expected.linear.len(), "linear keys");
        assert_eq!(actual.quad.len(), expected.quad.len(), "quadratic keys");

        for (v, &c) in &expected.linear {
            assert!(same(actual.linear[v], c), "linear {v:?}: {} != {c}", actual.linear[v]);
        }

        for (v, &c) in &expected.quad {
            assert!(same(actual.quad[v], c), "quadratic {v:?}: {} != {c}", actual.quad[v]);
        }
    }

    #[test]
    fn dense_compact_monomials_match_recursive_extraction_and_preserve_views() {
        for count in [127, 128, 129] {
            let cell = crate::ExprArenaCell::new(ExprArena::new());
            let x = crate::Expr::from_var(&cell, VarId(0));
            let y = crate::Expr::from_var(&cell, VarId(63));
            let mut children = smallvec::SmallVec::new();
            for i in 0..count {
                let coefficient = [1.0, -1.0, f64::from_bits(1), 1e300, -1e300][i % 5];
                let term = coefficient * x * y;
                assert!(matches!(cell.borrow().get(term.id()), ExprNode::Quadratic(_)));
                children.push(term.id());
            }

            let mut arena = cell.borrow_mut();
            let sum = arena.push(ExprNode::Add(children.clone()));
            let affine = arena.push(ExprNode::Linear {
                coeffs: vec![(VarId(0), 1.0), (VarId(63), -3.0)],
                constant: -0.0,
            });
            let nested = arena.push(ExprNode::Add(smallvec![affine, sum]));
            children.insert(0, affine);

            let flat = arena.push(ExprNode::Add(children));
            for (root, eligible) in [(sum, count >= 128), (nested, count >= 128), (flat, true)] {
                let expected = canonicalize(recursive_poly(&arena, root).unwrap());
                assert_same_terms(&extract_quadratic(&arena, root).unwrap(), &expected);
                let dense = dense_expanded_quadratic(&*arena, root);
                assert_eq!(dense.is_some(), eligible);
                if let Some(actual) = dense {
                    assert_same_terms(&actual, &expected);
                }
            }

            let mut negated =
                QuadraticTerms::from_canonical_parts(vec![(VarId(63), VarId(0), 2.0)], vec![], 0.0);
            negated.negate();
            let compact = arena.push(ExprNode::Quadratic(std::sync::Arc::new(negated)));
            let a = arena.var(VarId(0));
            let b = arena.var(VarId(63));
            let expanded = arena.push(ExprNode::Mul(smallvec![a, b]));
            let mixed = arena.push(ExprNode::Add(
                (0..128).map(|i| if i % 2 == 0 { compact } else { expanded }).collect(),
            ));
            assert_same_terms(
                &dense_expanded_quadratic(&*arena, mixed).unwrap(),
                &canonicalize(recursive_poly(&arena, mixed).unwrap()),
            );

            for node in arena.nodes() {
                if let ExprNode::Quadratic(q) = node {
                    assert!(q.canonical.get().is_none(), "extraction must borrow raw storage");
                }
            }
        }
    }

    #[test]
    fn compact_sum_leaves_preserve_general_arithmetic_and_lazy_views() {
        let mut arena = ExprArena::new();
        let mut q = QuadraticTerms::from_canonical_parts(
            vec![(VarId(64), VarId(1), 2.0), (VarId(0), VarId(0), f64::from_bits(3))],
            vec![(VarId(64), -4.0), (VarId(1), f64::from_bits(1))],
            -0.0,
        );
        q.invalidate_linear(true);
        q.invalidate_quadratic(true);
        q.negate();

        let q = std::sync::Arc::new(q);
        let child = arena.push(ExprNode::Quadratic(std::sync::Arc::clone(&q)));
        let parameter = arena.new_param(1.0);
        let p = arena.param(parameter);
        let scaled = arena.push(ExprNode::Mul(smallvec![p, child]));
        let nested = arena.push(ExprNode::Add(smallvec![child, scaled]));
        let root = arena.push(ExprNode::Add(smallvec![nested, child, nested]));
        for value in [1.0, -1.0, 0.0, -0.0] {
            arena.set_param_value(parameter, value).unwrap();
            let expected = recursive_poly(&arena, root).unwrap();
            assert_same_poly(&as_poly(&arena, root).unwrap(), &expected);
            let expected = canonicalize(expected);
            let actual = extract_quadratic(&arena, root);
            assert_eq!(actual.is_some(), expected.is_canonical());

            if let Some(actual) = actual {
                assert_same_terms(&actual, &expected);
            }
        }

        for value in [f64::INFINITY, f64::NAN] {
            let factor = arena.push(ExprNode::Const(value));
            let scaled = arena.push(ExprNode::Mul(smallvec![child, factor]));
            let root = arena.push(ExprNode::Add(smallvec![child, scaled]));
            assert_same_poly(
                &as_poly(&arena, root).unwrap(),
                &recursive_poly(&arena, root).unwrap(),
            );
            assert!(extract_quadratic(&arena, root).is_none());
        }
        assert!(q.canonical.get().is_none());
    }

    #[test]
    fn compact_dense_fallbacks_and_grouped_overflow_match_recursive_extraction() {
        let mut arena = ExprArena::new();
        let compact = |arena: &mut ExprArena, quadratic, linear, constant| {
            arena.push(ExprNode::Quadratic(std::sync::Arc::new(
                QuadraticTerms::from_canonical_parts(quadratic, linear, constant),
            )))
        };
        let ordinary = compact(&mut arena, vec![(VarId(0), VarId(0), 1.0)], vec![], 0.0);
        let sparse = compact(&mut arena, vec![(VarId(64), VarId(0), 1.0)], vec![], 0.0);
        let rich = compact(&mut arena, vec![(VarId(0), VarId(0), 2.0)], vec![(VarId(0), 3.0)], 4.0);
        let multiple = compact(
            &mut arena,
            vec![(VarId(0), VarId(0), 1.0), (VarId(1), VarId(0), 2.0)],
            vec![],
            0.0,
        );
        let empty = compact(&mut arena, vec![], vec![], -0.0);
        let huge = compact(&mut arena, vec![(VarId(0), VarId(0), 1e308)], vec![], 0.0);
        let nonfinite = compact(&mut arena, vec![(VarId(0), VarId(0), f64::INFINITY)], vec![], 0.0);
        let x = arena.var(VarId(0));
        let nonlinear = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        for special in [sparse, rich, multiple, empty, huge, nonfinite, nonlinear] {
            for position in [0, 64, 129] {
                let mut children = vec![ordinary; 130];
                children[position] = special;
                if special == huge {
                    children[65] = huge;
                }
                let root = arena.push(ExprNode::Add(children.into()));
                assert!(dense_expanded_quadratic(&arena, root).is_none());

                let expected = recursive_poly(&arena, root)
                    .map(canonicalize)
                    .filter(QuadraticTerms::is_canonical);
                let actual = extract_quadratic(&arena, root);
                assert_eq!(actual.is_some(), expected.is_some());

                if let (Some(actual), Some(expected)) = (actual, expected) {
                    assert_same_terms(&actual, &expected);
                }
            }
        }
        for constant_only in [false, true] {
            let (quadratic, constant) = if constant_only {
                (vec![], 1e308)
            } else {
                (vec![(VarId(0), VarId(0), 1e308)], 0.0)
            };

            let positive = compact(&mut arena, quadratic.clone(), vec![], constant);
            let negative = compact(
                &mut arena,
                quadratic.into_iter().map(|(a, b, c)| (a, b, -c)).collect(),
                vec![],
                -constant,
            );
            let inner = arena.push(ExprNode::Add(smallvec![positive, positive]));
            let root = arena.push(ExprNode::Add(smallvec![negative, inner]));
            assert!(!canonicalize(recursive_poly(&arena, root).unwrap()).is_canonical());
            assert!(extract_quadratic(&arena, root).is_none(), "preserve grouped overflow");
        }
    }

    #[test]
    fn compact_diagonal_bits_survive_general_parent_extraction() {
        for h in
            [f64::from_bits(1), f64::from_bits(3), f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1)]
        {
            let mut arena = ExprArena::new();
            let parameter = arena.new_param(1.0);
            let p = arena.param(parameter);
            let x = arena.var(VarId(0));
            let three = arena.constant(3.0);
            let q = arena.push(ExprNode::Quadratic(std::sync::Arc::new(
                QuadraticTerms::from_coefficients(vec![(VarId(0), VarId(0), h)], Vec::new(), 0.0)
                    .unwrap(),
            )));
            let neg = arena.push(ExprNode::Unary(UnaryOp::Neg, q));
            let scaled = arena.push(ExprNode::Mul(smallvec![p, q]));
            let reversed = arena.push(ExprNode::Mul(smallvec![q, p]));
            let offset = arena.push(ExprNode::Add(smallvec![q, three]));
            let wide = arena.push(ExprNode::Add(vec![q; 65].into()));
            let square = arena.push(ExprNode::Mul(smallvec![x, x]));
            let minus_square = arena.push(ExprNode::Unary(UnaryOp::Neg, square));
            let mixed = arena.push(ExprNode::Add(smallvec![square, minus_square, q]));
            let shared = arena.push(ExprNode::Add(smallvec![scaled, reversed]));
            for (root, expected) in [
                (neg, -h),
                (scaled, h),
                (reversed, h),
                (offset, h),
                (wide, 65.0 * h),
                (mixed, h),
                (shared, 2.0 * h),
            ] {
                let terms = extract_quadratic(&arena, root).unwrap();
                assert_eq!(terms.quadratic().len(), 1, "root {root:?}, h={h:e}");
                assert_eq!(
                    terms.quadratic()[0].2.to_bits(),
                    expected.to_bits(),
                    "root {root:?}, h={h:e}"
                );
                assert_same_poly(
                    &as_poly(&arena, root).unwrap(),
                    &recursive_poly(&arena, root).unwrap(),
                );
            }

            arena.set_param_value(parameter, -1.0).unwrap();
            assert_eq!(
                extract_quadratic(&arena, scaled).unwrap().quadratic()[0].2.to_bits(),
                (-h).to_bits()
            );

            let cubic = arena.push(ExprNode::Mul(smallvec![q, x]));
            assert!(extract_quadratic(&arena, cubic).is_none());
        }
    }

    #[test]
    fn diagonal_bounds_follow_mutations_without_copying_ordered_coefficients() {
        use crate::quadratic_builder::{NumericLeaf, QuadraticSlots, merge_unique, scale_unique};
        let mut q = QuadraticTerms::from_coefficients(
            vec![(VarId(0), VarId(0), -2.0), (VarId(1), VarId(1), 4.0)],
            vec![],
            0.0,
        )
        .unwrap();
        assert_eq!(q.diagonal_coefficient_magnitude_bounds(), Some((2.0, 4.0)));

        let cache = q.canonical.get().unwrap();
        assert!(cache.linear.get().is_none());
        assert!(cache.quadratic.get().is_none());

        let mut slots = QuadraticSlots::default();
        scale_unique(&mut q, &mut slots, 0.5).unwrap();
        assert_eq!(q.diagonal_coefficient_magnitude_bounds(), Some((1.0, 2.0)));

        let delta = QuadraticTerms::from_coefficients(
            vec![(VarId(1), VarId(1), -2.0), (VarId(2), VarId(2), 3.0)],
            vec![],
            0.0,
        )
        .unwrap();
        merge_unique(&mut q, &mut slots, NumericLeaf::Quadratic(&delta), 1.0).unwrap();
        assert_eq!(q.diagonal_coefficient_magnitude_bounds(), Some((1.0, 3.0)));
        assert!(q.is_canonical());

        scale_unique(&mut q, &mut slots, 0.0).unwrap();
        assert_eq!(q.diagonal_coefficient_magnitude_bounds(), None);
        assert_eq!(q.quadratic(), []);
    }

    #[test]
    fn merge_invalidates_only_the_affected_canonical_state() {
        use crate::quadratic_builder::{NumericLeaf, QuadraticSlots, merge_unique};
        let mut q = QuadraticTerms::from_hessian(
            vec![(VarId(0), VarId(0), 2.0)],
            vec![(VarId(0), 1.0)],
            0.0,
        )
        .unwrap();
        let mut slots = QuadraticSlots::default();
        merge_unique(&mut q, &mut slots, NumericLeaf::Affine(&[], 3.0), 1.0).unwrap();
        assert!(q.linear_ordered && q.quadratic_ordered);
        assert!(q.canonical.get().is_none());

        merge_unique(&mut q, &mut slots, NumericLeaf::Var(VarId(0)), 1.0).unwrap();
        assert!(q.linear_ordered, "existing-key updates retain vector order");
        assert_eq!(q.linear(), [(VarId(0), 2.0)]);

        merge_unique(&mut q, &mut slots, NumericLeaf::Var(VarId(2)), 1.0).unwrap();
        assert!(!q.linear_ordered);
        assert!(q.quadratic_ordered);

        let pointer = q.linear().as_ptr();
        merge_unique(&mut q, &mut slots, NumericLeaf::Affine(&[], 4.0), 1.0).unwrap();
        assert_eq!(q.linear().as_ptr(), pointer, "constant-only updates retain the cached view");

        merge_unique(&mut q, &mut slots, NumericLeaf::Var(VarId(5)), 0.0).unwrap();
        assert_eq!(q.linear().as_ptr(), pointer, "zero-weight updates retain the cached view");

        merge_unique(&mut q, &mut slots, NumericLeaf::Var(VarId(2)), f64::from_bits(1)).unwrap();
        assert_eq!(q.linear().as_ptr(), pointer, "rounded-away changes retain the cached view");

        merge_unique(&mut q, &mut slots, NumericLeaf::Var(VarId(2)), 2.0).unwrap();
        assert!(
            q.canonical.get().unwrap().linear.get().is_none(),
            "changed values discard stale cached values"
        );
        assert_eq!(q.linear(), [(VarId(0), 2.0), (VarId(2), 3.0)]);

        merge_unique(&mut q, &mut slots, NumericLeaf::Var(VarId(2)), -3.0).unwrap();
        assert!(q.is_canonical());
        assert_eq!(q.linear(), [(VarId(0), 2.0)]);
    }

    #[test]
    fn canonical_views_are_initialized_independently() {
        for linear_first in [false, true] {
            let mut q = QuadraticTerms::from_canonical_parts(
                vec![(VarId(2), VarId(2), 4.0), (VarId(0), VarId(0), -2.0)],
                vec![(VarId(2), 3.0), (VarId(0), 1.0)],
                0.0,
            );
            q.invalidate_linear(true);
            q.invalidate_quadratic(true);
            q.negate();
            let raw_bytes = q.coefficient_storage_bytes();
            let cache_bytes = std::mem::size_of::<CanonicalCoefficients>();

            if linear_first {
                assert_eq!(q.linear(), [(VarId(0), -1.0), (VarId(2), -3.0)]);
            } else {
                assert_eq!(q.quadratic(), [(VarId(0), VarId(0), 2.0), (VarId(2), VarId(2), -4.0)]);
            }
            let cache = q.canonical.get().unwrap();
            assert_eq!(cache.linear.get().is_some(), linear_first);
            assert_eq!(cache.quadratic.get().is_some(), !linear_first);
            assert!(cache.diagonal_magnitudes.get().is_none());
            let view_bytes = if linear_first {
                2 * std::mem::size_of::<(VarId, f64)>()
            } else {
                2 * std::mem::size_of::<(VarId, VarId, f64)>()
            };
            assert_eq!(q.coefficient_storage_bytes(), raw_bytes + cache_bytes + view_bytes);

            assert_eq!(q.diagonal_coefficient_magnitude_bounds(), Some((2.0, 4.0)));
            assert_eq!(q.coefficient_storage_bytes(), raw_bytes + cache_bytes + view_bytes);
            assert_eq!(cache.linear.get().is_some(), linear_first);
            assert_eq!(cache.quadratic.get().is_some(), !linear_first);
            assert!(q.is_canonical());
        }
    }

    #[test]
    fn affine_edits_preserve_quadratic_order_and_cached_views() {
        use crate::quadratic_builder::{NumericLeaf, QuadraticSlots, merge_unique};
        for unordered in [false, true] {
            for negated in [false, true] {
                let mut q = QuadraticTerms::from_coefficients(
                    vec![
                        (VarId(0), VarId(0), -2.0),
                        (VarId(1), VarId(1), 4.0),
                        (VarId(3), VarId(3), 3.0),
                    ],
                    vec![(VarId(0), 1.0), (VarId(2), 2.0), (VarId(4), 3.0)],
                    0.0,
                )
                .unwrap();
                let mut slots = QuadraticSlots::default();
                if unordered {
                    let delta = QuadraticTerms::from_canonical_parts(
                        vec![(VarId(2), VarId(2), 5.0)],
                        vec![],
                        0.0,
                    );
                    merge_unique(&mut q, &mut slots, NumericLeaf::Quadratic(&delta), 1.0).unwrap();
                }
                if negated {
                    q.negate();
                }
                let sign = q.coefficient_sign();
                let expected = q.quadratic().to_vec();
                let pointer = q.quadratic().as_ptr();
                let bounds = q.diagonal_coefficient_magnitude_bounds();
                let cache_pointer = std::ptr::from_ref(q.canonical());

                for (leaf, scale) in [
                    (NumericLeaf::Var(VarId(1)), sign),
                    (NumericLeaf::Var(VarId(2)), 2.0 * sign),
                    (NumericLeaf::Var(VarId(0)), -sign),
                    (NumericLeaf::Affine(&[], 7.0), 1.0),
                    (NumericLeaf::Var(VarId(4)), f64::from_bits(1)),
                    (NumericLeaf::Var(VarId(5)), 0.0),
                ] {
                    merge_unique(&mut q, &mut slots, leaf, scale).unwrap();
                    assert!(q.is_canonical());
                    assert_eq!(q.quadratic_ordered, !unordered);
                    assert_eq!(q.quadratic(), expected);
                    assert_eq!(q.quadratic().as_ptr(), pointer);
                    assert_eq!(std::ptr::from_ref(q.canonical()), cache_pointer);
                    let cache = q.canonical.get().unwrap();
                    assert_eq!(cache.quadratic.get().is_some(), unordered || negated);
                    assert_eq!(cache.diagonal_magnitudes.get().copied(), Some(bounds));
                }
                assert_eq!(
                    q.linear(),
                    [(VarId(1), sign), (VarId(2), 4.0 * sign), (VarId(4), 3.0 * sign)]
                );
            }
        }
    }

    #[test]
    fn quadratic_edits_preserve_linear_views_and_refresh_diagonal_bounds() {
        use crate::quadratic_builder::{NumericLeaf, QuadraticSlots, merge_unique, scale_unique};
        let mut q = QuadraticTerms::from_canonical_parts(
            vec![(VarId(0), VarId(0), -2.0), (VarId(2), VarId(2), 4.0)],
            vec![(VarId(2), 3.0), (VarId(0), 1.0)],
            0.0,
        );
        q.invalidate_linear(true);
        q.negate();
        let pointer = q.linear().as_ptr();
        q.quadratic();
        assert_eq!(q.diagonal_coefficient_magnitude_bounds(), Some((2.0, 4.0)));
        let mut slots = QuadraticSlots::default();

        for (variable, coefficient, bounds) in [
            (VarId(0), 1.0, (3.0, 4.0)),
            (VarId(1), 5.0, (3.0, 5.0)),
            (VarId(2), 4.0, (3.0, 5.0)),
            (VarId(0), -3.0, (5.0, 5.0)),
        ] {
            let delta = QuadraticTerms::from_canonical_parts(
                vec![(variable, variable, coefficient)],
                vec![],
                0.0,
            );
            merge_unique(&mut q, &mut slots, NumericLeaf::Quadratic(&delta), 1.0).unwrap();
            let cache = q.canonical.get().unwrap();
            assert!(cache.linear.get().is_some());
            assert!(cache.quadratic.get().is_none());
            assert!(cache.diagonal_magnitudes.get().is_none());
            assert!(!q.linear_ordered);
            assert_eq!(q.linear().as_ptr(), pointer);
            assert_eq!(q.linear(), [(VarId(0), -1.0), (VarId(2), -3.0)]);
            assert_eq!(q.diagonal_coefficient_magnitude_bounds(), Some(bounds));
            assert!(q.is_canonical());
        }
        assert_eq!(q.quadratic(), [(VarId(1), VarId(1), 5.0)]);

        scale_unique(&mut q, &mut slots, 0.5).unwrap();
        assert_eq!(q.linear(), [(VarId(0), -0.5), (VarId(2), -1.5)]);
        assert_eq!(q.quadratic(), [(VarId(1), VarId(1), 2.5)]);
        assert_eq!(q.diagonal_coefficient_magnitude_bounds(), Some((2.5, 2.5)));
        q.negate();
        assert_eq!(q.linear(), [(VarId(0), 0.5), (VarId(2), 1.5)]);
        assert_eq!(q.quadratic(), [(VarId(1), VarId(1), -2.5)]);
        assert_eq!(q.diagonal_coefficient_magnitude_bounds(), Some((2.5, 2.5)));
    }

    #[test]
    fn monomial_sums_preserve_grouping_parameters_and_ieee_fallbacks() {
        use smallvec::smallvec;
        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let y = arena.var(VarId(1));
        let p = arena.new_param(1.5);
        let parameter = arena.param(p);
        let mut terms = smallvec::SmallVec::new();
        for c in [0.0, -0.0, 1.5, -3.0, 1e-300, 1e300] {
            let coefficient = arena.push(ExprNode::Const(c));
            let cx = arena.push(ExprNode::Mul(smallvec![coefficient, x]));
            terms.push(arena.push(ExprNode::Mul(smallvec![cx, y])));
            let compact =
                arena.push(ExprNode::Linear { coeffs: vec![(VarId(0), c)], constant: 0.0 });
            terms.push(arena.push(ExprNode::Mul(smallvec![compact, y])));
        }

        terms.push(arena.push(ExprNode::Mul(smallvec![parameter, x, x])));
        let sum = arena.push(ExprNode::Add(terms));
        assert!(
            flat_monomials(
                &arena,
                match arena.node(sum) {
                    ExprNode::Add(c) => c,
                    _ => unreachable!(),
                }
            )
            .is_some()
        );

        for c in [2.0, 0.0, -1.0] {
            arena.set_param_value(p, c).unwrap();
            assert_same_poly(&as_poly(&arena, sum).unwrap(), &recursive_poly(&arena, sum).unwrap());
        }
        arena.set_param_value(p, 1.5).unwrap();
        let infinity = arena.push(ExprNode::Const(f64::INFINITY));
        let scaled = arena.push(ExprNode::Mul(smallvec![sum, infinity]));
        assert_same_poly(
            &as_poly(&arena, scaled).unwrap(),
            &recursive_poly(&arena, scaled).unwrap(),
        );

        for c in [f64::INFINITY, f64::NAN] {
            let coefficient = arena.push(ExprNode::Const(c));
            let term = arena.push(ExprNode::Mul(smallvec![coefficient, x, y]));
            let mixed = arena.push(ExprNode::Add(smallvec![term, sum]));
            assert_same_poly(
                &as_poly(&arena, mixed).unwrap(),
                &recursive_poly(&arena, mixed).unwrap(),
            );
        }
        let nonlinear = arena.push(ExprNode::Unary(UnaryOp::Sin, y));
        let mixed = arena.push(ExprNode::Add(smallvec![sum, nonlinear]));
        assert!(as_poly(&arena, mixed).is_none());
    }

    #[test]
    fn affine_squares_match_ordered_products_at_float_extremes() {
        for constant in [0.0, -0.0, 1.5, 1e308, f64::INFINITY, f64::NAN] {
            let mut p = Poly::constant(constant);
            for (i, coefficient) in
                [0.0, -0.0, 1e-308, -1e-154, 1.0, 1e154, 1e308].into_iter().enumerate()
            {
                p.linear.insert(VarId(u32::try_from(i).unwrap()), coefficient);
            }
            assert_same_poly(&square_linear(&p), &mul_linear(&p, &p));
        }
    }

    #[test]
    fn deep_monomials_use_the_stack_safe_fallback() {
        use smallvec::smallvec;
        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let one = arena.push(ExprNode::Const(1.0));
        let mut term = arena.push(ExprNode::Mul(smallvec![x, x]));
        for _ in 0..10_000 {
            term = arena.push(ExprNode::Mul(smallvec![one, term]));
        }

        let root = arena.push(ExprNode::Add(smallvec![term, x]));
        assert!(monomial(&arena, term).is_none());

        let result = extract_quadratic(&arena, root).unwrap();
        assert_eq!(result.quadratic, vec![(VarId(0), VarId(0), 1.0)]);
        assert_eq!(result.linear, vec![(VarId(0), 1.0)]);
    }

    #[test]
    fn shared_monomial_probes_fall_back_after_a_bounded_number_of_visits() {
        for fanout in [2, 4, 8, 32] {
            let mut arena = ExprArena::new();
            let parameter = arena.new_param(1.0);
            let mut term = arena.param(parameter);
            for _ in 0..7 {
                term = arena.push(ExprNode::Mul(vec![term; fanout].into()));
            }

            let x = arena.var(VarId(0));
            let children = [term, x];
            let root = arena.push(ExprNode::Add(children.as_slice().into()));
            let mut remaining = MONOMIAL_VISITS;
            assert!(monomial_with_budget(&arena, term, 0, &mut remaining).is_none());
            assert_eq!(remaining, 0, "the visit budget must stop the probe");
            assert!(flat_monomials(&arena, &children).is_none());

            for value in [-1.0, 0.0, 1.0] {
                arena.set_param_value(parameter, value).unwrap();
                let result = extract_quadratic(&arena, root).unwrap();
                assert_eq!(result.quadratic, Vec::<(VarId, VarId, f64)>::new());
                assert_eq!(result.linear, vec![(VarId(0), 1.0)]);
                assert_eq!(result.constant, value.abs());
            }
        }
    }

    #[test]
    fn iterative_poly_matches_recursive_arithmetic() {
        let (arena, ids) = crate::fold::test_arena();
        for id in ids {
            let bits = |p: Poly| {
                let mut linear: Vec<_> =
                    p.linear.into_iter().map(|(v, c)| (v, c.to_bits())).collect();
                let mut quad: Vec<_> = p.quad.into_iter().map(|(v, c)| (v, c.to_bits())).collect();
                linear.sort_unstable_by_key(|(v, _)| v.0);
                quad.sort_unstable_by_key(|((a, b), _)| (a.0, b.0));
                (p.constant.to_bits(), linear, quad)
            };
            assert_eq!(
                as_poly(&arena, id).map(bits),
                recursive_poly(&arena, id).map(bits),
                "node {id:?}"
            );
        }
    }
    use crate::arena::{ExprArena, ExprNode, VarId};
    use smallvec::smallvec;

    fn var(arena: &mut ExprArena, i: u32) -> ExprId {
        arena.push(ExprNode::Var(VarId(i)))
    }

    fn v(i: u32) -> VarId {
        VarId(i)
    }

    #[test]
    fn square_stores_its_polynomial_coefficient() {
        // x0^2 -> Hessian (0,0,2), no linear, constant 0.
        let mut a = ExprArena::new();
        let x = var(&mut a, 0);
        let two = a.push(ExprNode::Const(2.0));
        let sq = a.push(ExprNode::Pow(x, two));
        let q = extract_quadratic(&a, sq).unwrap();
        assert_eq!(q.quadratic, vec![(v(0), v(0), 1.0)]);
        assert_eq!(q.linear, Vec::<(VarId, f64)>::new());
        assert!(q.constant.abs() < f64::EPSILON);
    }

    #[test]
    fn bilinear_off_diagonal() {
        let mut a = ExprArena::new();
        let x = var(&mut a, 0);
        let y = var(&mut a, 1);
        let xy = a.push(ExprNode::Mul(smallvec![x, y]));
        let q = extract_quadratic(&a, xy).unwrap();
        assert_eq!(q.quadratic, vec![(v(1), v(0), 1.0)]);
        assert_eq!(q.linear, Vec::<(VarId, f64)>::new());
    }

    #[test]
    fn cvxopt_objective_recovers_hessian() {
        // 2*x0^2 + x0*x1 + x1^2 + x0 + x1 -> Q = [[4,1],[1,2]], c = [1,1].
        let mut a = ExprArena::new();
        let x0 = var(&mut a, 0);
        let x1 = var(&mut a, 1);
        let two = a.push(ExprNode::Const(2.0));
        let x0sq = a.push(ExprNode::Pow(x0, two));
        let term0 = a.push(ExprNode::Mul(smallvec![two, x0sq]));
        let x0x1 = a.push(ExprNode::Mul(smallvec![x0, x1]));
        let two_b = a.push(ExprNode::Const(2.0));
        let x1sq = a.push(ExprNode::Pow(x1, two_b));
        let sum = a.push(ExprNode::Add(smallvec![term0, x0x1, x1sq, x0, x1]));
        let q = extract_quadratic(&a, sum).unwrap();
        assert_eq!(q.quadratic, vec![(v(0), v(0), 2.0), (v(1), v(0), 1.0), (v(1), v(1), 1.0)]);
        assert_eq!(q.linear, vec![(v(0), 1.0), (v(1), 1.0)]);
        assert!(q.constant.abs() < f64::EPSILON);
    }

    #[test]
    fn square_of_sum_cross_term() {
        // (x0 + x1)^2 = x0^2 + 2 x0 x1 + x1^2 -> Q = [[2,2],[2,2]].
        let mut a = ExprArena::new();
        let x0 = var(&mut a, 0);
        let x1 = var(&mut a, 1);
        let sum = a.push(ExprNode::Add(smallvec![x0, x1]));
        let two = a.push(ExprNode::Const(2.0));
        let sq = a.push(ExprNode::Pow(sum, two));
        let q = extract_quadratic(&a, sq).unwrap();
        assert_eq!(q.quadratic, vec![(v(0), v(0), 1.0), (v(1), v(0), 2.0), (v(1), v(1), 1.0)]);
    }

    #[test]
    fn linear_only_has_empty_hessian() {
        // 3*x0 + 5 -> empty quadratic, linear [(0,3)], constant 5.
        let mut a = ExprArena::new();
        let x = var(&mut a, 0);
        let three = a.push(ExprNode::Const(3.0));
        let mul = a.push(ExprNode::Mul(smallvec![three, x]));
        let five = a.push(ExprNode::Const(5.0));
        let expr = a.push(ExprNode::Add(smallvec![mul, five]));
        let q = extract_quadratic(&a, expr).unwrap();
        assert_eq!(q.quadratic, Vec::<(VarId, VarId, f64)>::new());
        assert_eq!(q.linear, vec![(v(0), 3.0)]);
        assert!((q.constant - 5.0).abs() < f64::EPSILON);
    }

    #[test]
    fn constant_only() {
        let mut a = ExprArena::new();
        let c = a.push(ExprNode::Const(7.0));
        let q = extract_quadratic(&a, c).unwrap();
        assert_eq!(q.quadratic, Vec::<(VarId, VarId, f64)>::new());
        assert_eq!(q.linear, Vec::<(VarId, f64)>::new());
        assert!((q.constant - 7.0).abs() < f64::EPSILON);
    }

    #[test]
    fn negation_flips_signs() {
        let mut a = ExprArena::new();
        let x = var(&mut a, 0);
        let two = a.push(ExprNode::Const(2.0));
        let sq = a.push(ExprNode::Pow(x, two));
        let inner = a.push(ExprNode::Add(smallvec![sq, x]));
        let neg = a.push(ExprNode::Unary(UnaryOp::Neg, inner));
        let q = extract_quadratic(&a, neg).unwrap();
        assert_eq!(q.quadratic, vec![(v(0), v(0), -1.0)]);
        assert_eq!(q.linear, vec![(v(0), -1.0)]);
    }

    #[test]
    fn cubic_is_none() {
        let mut a = ExprArena::new();
        let x = var(&mut a, 0);
        let three = a.push(ExprNode::Const(3.0));
        let cube = a.push(ExprNode::Pow(x, three));
        assert!(extract_quadratic(&a, cube).is_none());
    }

    #[test]
    fn triple_product_is_none() {
        let mut a = ExprArena::new();
        let x = var(&mut a, 0);
        let y = var(&mut a, 1);
        let z = var(&mut a, 2);
        let prod = a.push(ExprNode::Mul(smallvec![x, y, z]));
        assert!(extract_quadratic(&a, prod).is_none());
    }

    #[test]
    fn transcendental_is_none() {
        let mut a = ExprArena::new();
        let x = var(&mut a, 0);
        let s = a.push(ExprNode::Unary(UnaryOp::Sin, x));
        assert!(extract_quadratic(&a, s).is_none());
    }

    #[test]
    fn const_times_square_scales() {
        let mut a = ExprArena::new();
        let x = var(&mut a, 0);
        let y = var(&mut a, 1);
        let xy = a.push(ExprNode::Mul(smallvec![x, y]));
        let three = a.push(ExprNode::Const(3.0));
        let scaled = a.push(ExprNode::Mul(smallvec![three, xy]));
        let q = extract_quadratic(&a, scaled).unwrap();
        assert_eq!(q.quadratic, vec![(v(1), v(0), 3.0)]);
    }
}
