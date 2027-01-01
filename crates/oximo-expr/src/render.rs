//! Shared infix rendering of arena expressions.
//! Used by the public display adapters in `oximo-core` and by
//! the nonlinear-term error messages ([`describe_nonlinear_term`](crate::describe_nonlinear_term)).

use std::fmt::{self, Write};

use crate::affine_split::WeightedExpr;
use crate::arena::{ExprArena, ExprId, ExprNode, UnaryOp, VarId};
use crate::linear::{LinearTerms, split_linear};

// Precedence levels for parenthesizing nodes.
const PREC_ADD: u8 = 1;
const PREC_MUL: u8 = 2;
/// Signs and powers.
/// `^` is right-associative and binds tighter than a sign.
const PREC_UNARY: u8 = 3;
/// Names, nonnegative numbers and calls.
const PREC_ATOM: u8 = 4;

/// Default size limit, in characters, for one displayed expression.
///
pub const DISPLAY_LIMIT: usize = 4_000;

/// How much of an expression to write.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RenderLimit {
    /// Stop at the first name, number or operator that doesn't fit in this many
    /// characters, and write `...` in place of the rest.
    Characters(usize),
    /// The whole expression.
    Unlimited,
}

/// [`DISPLAY_LIMIT`] characters.
impl Default for RenderLimit {
    fn default() -> Self {
        Self::Characters(DISPLAY_LIMIT)
    }
}

/// Render `id` as a canonical infix string, resolving each [`VarId`] to a
/// display name via `resolve`.
/// The linear part first, then any nonlinear residual summands, each once with
/// its number of occurrences.
/// Signs are folded into the joins, and a value-less expression
/// is rendered as `0`.
///
/// Parameters render as their current arena value.
/// Like [`split_linear`](crate::split_linear), rendering publishes residual IDs, permanently disabling
/// their in-place quadratic accumulation on a live arena or write guard.
pub fn render_expr(
    arena: &ExprArena,
    id: ExprId,
    resolve: &impl Fn(VarId) -> String,
    limit: RenderLimit,
) -> String {
    render(limit, |out| out.expr(arena, id, resolve))
}

/// Write the text of [`render_expr`] to `out`.
///
/// # Errors
/// Returns the error of the underlying writer.
pub fn write_expr(
    out: &mut impl Write,
    arena: &ExprArena,
    id: ExprId,
    resolve: &impl Fn(VarId) -> String,
    limit: RenderLimit,
) -> fmt::Result {
    Output::new(out, limit).expr(arena, id, resolve)
}

/// Render a [`LinearTerms`] snapshot by:
/// - zero coefficients skipped,
/// - unit magnitudes omitted,
/// - multiplication implicit,
/// - the constant last.
///
/// An empty expression renders as `0`.
pub fn render_linear_terms(
    t: &LinearTerms<'_>,
    resolve: &impl Fn(VarId) -> String,
    limit: RenderLimit,
) -> String {
    render(limit, |out| out.sum(&t.coeffs, t.constant, &[], resolve))
}

/// Render one residual summand.
pub(crate) fn render_term(
    arena: &ExprArena,
    term: WeightedExpr,
    resolve: &impl Fn(VarId) -> String,
    limit: RenderLimit,
) -> String {
    render(limit, |out| out.term(arena, term, true, resolve))
}

fn render(
    limit: RenderLimit,
    write: impl FnOnce(&mut Output<'_, String>) -> fmt::Result,
) -> String {
    let mut text = String::new();
    write(&mut Output::new(&mut text, limit)).expect("writing to a String cannot fail");
    text
}

/// Text sink that replaces everything past its limit with a single `...`.
struct Output<'w, W> {
    out: &'w mut W,
    left: Option<usize>,
    cut: bool,
}

impl<'w, W: Write> Output<'w, W> {
    fn new(out: &'w mut W, limit: RenderLimit) -> Self {
        let left = match limit {
            RenderLimit::Characters(limit) => Some(limit),
            RenderLimit::Unlimited => None,
        };

        Self { out, left, cut: false }
    }

    /// Write an operand or an opening token. If it doesn't fit, write `...`
    /// instead. Returns whether it was written.
    fn text(&mut self, text: &str) -> Result<bool, fmt::Error> {
        if self.cut {
            return Ok(false);
        }

        if self.left.is_some_and(|left| left < text.len() && left < text.chars().count()) {
            self.cut = true;
            self.out.write_str("...")?;
            return Ok(false);
        }

        self.join(text)?;

        Ok(true)
    }

    /// Write a separator or sign, which an operand or `...` always follows.
    fn join(&mut self, text: &str) -> fmt::Result {
        if self.cut {
            return Ok(());
        }

        if let Some(left) = &mut self.left {
            *left = left.saturating_sub(text.chars().count());
        }

        self.out.write_str(text)
    }

    /// Close a token accepted by [`Self::text`], even past the limit.
    fn close(&mut self, text: &str) -> fmt::Result {
        self.out.write_str(text)
    }

    /// Join the next summand, sign-aware.
    fn sign(&mut self, negative: bool, first: bool) -> fmt::Result {
        match (first, negative) {
            (true, true) => self.join("-"),
            (true, false) => Ok(()),
            (false, true) => self.join(" - "),
            (false, false) => self.join(" + "),
        }
    }

    fn expr(
        &mut self,
        arena: &ExprArena,
        id: ExprId,
        resolve: &impl Fn(VarId) -> String,
    ) -> fmt::Result {
        let (linear, residual) = split_linear(arena, id);
        let mut first = self.linear(&linear.coeffs, linear.constant, true, resolve)?;
        for &term in &residual {
            if self.cut {
                return Ok(());
            }

            self.term(arena, term, first, resolve)?;
            first = false;
        }

        if first { self.text("0").map(drop) } else { Ok(()) }
    }

    fn term(
        &mut self,
        arena: &ExprArena,
        term: WeightedExpr,
        first: bool,
        resolve: &impl Fn(VarId) -> String,
    ) -> fmt::Result {
        let negative = term.is_negative();
        self.sign(negative, first)?;
        let prec = if !term.is_unit() {
            self.text(&fmt_num(term.magnitude()))?;
            self.join(" * ")?;
            PREC_MUL
        } else if negative {
            PREC_UNARY
        } else {
            PREC_ADD
        };
        self.node(arena, term.id(), prec, resolve)
    }

    /// Write a linear part followed by quadratic monomials, or `0` without any.
    #[expect(clippy::float_cmp, reason = "only an exact unit coefficient can be omitted")]
    fn sum(
        &mut self,
        coeffs: &[(VarId, f64)],
        constant: f64,
        quadratic: &[(VarId, VarId, f64)],
        resolve: &impl Fn(VarId) -> String,
    ) -> fmt::Result {
        let mut first = self.linear(coeffs, constant, true, resolve)?;
        for &(a, b, c) in quadratic {
            if self.cut {
                return Ok(());
            }

            self.sign(c.is_sign_negative(), first)?;
            first = false;
            let (a, b) = (resolve(a), resolve(b));
            if c.abs() == 1.0 {
                self.text(&format!("{b} * {a}"))?;
            } else {
                self.text(&format!("{} * {b} * {a}", fmt_num(c.abs())))?;
            }
        }

        if first { self.text("0").map(drop) } else { Ok(()) }
    }

    /// Append the nonzero linear summands, returning whether none was written
    /// and the next summand is still the first one.
    fn linear(
        &mut self,
        coeffs: &[(VarId, f64)],
        constant: f64,
        mut first: bool,
        resolve: &impl Fn(VarId) -> String,
    ) -> Result<bool, fmt::Error> {
        for &(v, c) in coeffs {
            if self.cut {
                return Ok(first);
            }

            if c == 0.0 {
                continue;
            }

            self.sign(c < 0.0, first)?;
            first = false;
            let mag = c.abs();
            if (mag - 1.0).abs() < f64::EPSILON {
                self.text(&resolve(v))?;
            } else {
                self.text(&format!("{} {}", fmt_num(mag), resolve(v)))?;
            }
        }
        if constant != 0.0 {
            self.sign(constant < 0.0, first)?;
            first = false;
            self.text(&fmt_num(constant.abs()))?;
        }

        Ok(first)
    }

    /// Write an arena node. `parent_prec` is the precedence of the surrounding
    /// context.
    fn node(
        &mut self,
        arena: &ExprArena,
        id: ExprId,
        parent_prec: u8,
        resolve: &impl Fn(VarId) -> String,
    ) -> fmt::Result {
        let mut pending: Tasks<'_> = smallvec::smallvec![Task::Node(id, parent_prec)];
        while let Some(task) = pending.pop() {
            match task {
                Task::Join(text) => self.join(text)?,
                Task::Close => self.close(")")?,
                Task::Children { list, first } if !self.cut => {
                    let Some((&child, rest)) = list.children.split_first() else { continue };
                    if !first {
                        self.join(list.separator)?;
                    }
                    let list = List { children: rest, ..list };
                    pending.push(Task::Children { list, first: false });
                    pending.push(Task::Node(child, list.prec));
                }
                Task::Children { .. } => {}
                Task::Add(children, first) => {
                    self.add(arena, &mut pending, children, first, resolve)?;
                }
                Task::Node(..) if self.cut => {}
                Task::Node(id, parent_prec) => {
                    self.visit(arena, &mut pending, id, parent_prec, resolve)?;
                }
            }
        }
        Ok(())
    }

    /// Write `prefix`, an opening token, and schedule its closing parenthesis.
    /// Returns `false` once the limit is reached.
    fn open(&mut self, pending: &mut Tasks<'_>, prefix: &str) -> Result<bool, fmt::Error> {
        let open = self.text(prefix)?;
        if open {
            pending.push(Task::Close);
        }
        Ok(open)
    }

    fn visit<'a>(
        &mut self,
        arena: &'a ExprArena,
        pending: &mut Tasks<'a>,
        id: ExprId,
        parent_prec: u8,
        resolve: &impl Fn(VarId) -> String,
    ) -> fmt::Result {
        let node = arena.get(id);
        let prec = match node {
            ExprNode::Linear { coeffs, constant } => linear_prec(coeffs, *constant),
            ExprNode::Add(_) | ExprNode::Quadratic(_) => PREC_ADD,
            ExprNode::Mul(_) | ExprNode::Div(_, _) => PREC_MUL,
            ExprNode::Unary(UnaryOp::Neg, _) | ExprNode::Pow(_, _) => PREC_UNARY,
            ExprNode::Const(value) if *value < 0.0 => PREC_UNARY,
            ExprNode::Param(p) if arena.param_value(*p) < 0.0 => PREC_UNARY,
            _ => PREC_ATOM,
        };
        if prec < parent_prec && !self.open(pending, "(")? {
            return Ok(());
        }
        match node {
            ExprNode::Const(c) => self.text(&fmt_num(*c)).map(drop)?,
            ExprNode::Var(v) => self.text(&resolve(*v)).map(drop)?,
            ExprNode::Param(p) => self.text(&fmt_num(arena.param_value(*p))).map(drop)?,
            ExprNode::Linear { coeffs, constant } => self.sum(coeffs, *constant, &[], resolve)?,
            ExprNode::Quadratic(q) => {
                self.sum(q.linear(), q.constant(), q.quadratic(), resolve)?;
            }
            ExprNode::Add(children) => pending.push(Task::Add(children, true)),
            ExprNode::Mul(children) => {
                let list = List { children, prec: PREC_MUL, separator: " * " };
                pending.push(Task::Children { list, first: true });
            }
            ExprNode::Unary(UnaryOp::Neg, child) => {
                if self.text("-")? {
                    pending.push(Task::Node(*child, PREC_UNARY));
                }
            }
            ExprNode::Pow(base, exponent) => {
                push_pair(pending, [(*base, PREC_ATOM), (*exponent, PREC_UNARY)], "^");
            }
            ExprNode::Div(num, den) => {
                push_pair(pending, [(*num, PREC_MUL), (*den, PREC_UNARY)], " / ");
            }
            ExprNode::Unary(op, child) => {
                if self.call(pending, op.name())? {
                    pending.push(Task::Node(*child, PREC_ADD));
                }
            }
            ExprNode::Atan2(y, x) => {
                if self.call(pending, "atan2")? {
                    push_pair(pending, [(*y, PREC_ADD), (*x, PREC_ADD)], ", ");
                }
            }
            ExprNode::Binary(op, left, right) => {
                if self.call(pending, op.name())? {
                    push_pair(pending, [(*left, PREC_ADD), (*right, PREC_ADD)], ", ");
                }
            }
            ExprNode::Min(children) | ExprNode::Max(children) => {
                let name = if matches!(node, ExprNode::Min(_)) { "min" } else { "max" };
                if self.call(pending, name)? {
                    let list = List { children, prec: PREC_ADD, separator: ", " };
                    pending.push(Task::Children { list, first: true });
                }
            }
        }

        Ok(())
    }

    fn call(&mut self, pending: &mut Tasks<'_>, name: &str) -> Result<bool, fmt::Error> {
        self.open(pending, &format!("{name}("))
    }

    fn add<'a>(
        &mut self,
        arena: &ExprArena,
        pending: &mut Tasks<'a>,
        children: &'a [ExprId],
        mut first: bool,
        resolve: &impl Fn(VarId) -> String,
    ) -> fmt::Result {
        if self.cut {
            return Ok(());
        }
        let Some((&child, rest)) = children.split_first() else {
            return if first { self.text("0").map(drop) } else { Ok(()) };
        };
        match arena.get(child) {
            ExprNode::Linear { coeffs, constant } => {
                first = self.linear(coeffs, *constant, first, resolve)?;
                pending.push(Task::Add(rest, first));
            }
            ExprNode::Const(value) if *value < 0.0 => {
                self.sign(true, first)?;
                self.text(&fmt_num(-value))?;
                pending.push(Task::Add(rest, false));
            }
            ExprNode::Param(p) if arena.param_value(*p) < 0.0 => {
                self.sign(true, first)?;
                self.text(&fmt_num(-arena.param_value(*p)))?;
                pending.push(Task::Add(rest, false));
            }
            node => {
                let (negative, child, prec) = if let ExprNode::Unary(UnaryOp::Neg, inner) = node {
                    (true, *inner, PREC_UNARY)
                } else {
                    (false, child, PREC_ADD)
                };
                self.sign(negative, first)?;
                pending.push(Task::Add(rest, false));
                pending.push(Task::Node(child, prec));
            }
        }

        Ok(())
    }
}

enum Task<'a> {
    Node(ExprId, u8),
    Join(&'static str),
    Close,
    Children { list: List<'a>, first: bool },
    Add(&'a [ExprId], bool),
}

#[derive(Copy, Clone)]
struct List<'a> {
    children: &'a [ExprId],
    prec: u8,
    separator: &'static str,
}

type Tasks<'a> = smallvec::SmallVec<[Task<'a>; 16]>;

fn push_pair(pending: &mut Tasks<'_>, [first, second]: [(ExprId, u8); 2], separator: &'static str) {
    pending.extend([
        Task::Node(second.0, second.1),
        Task::Join(separator),
        Task::Node(first.0, first.1),
    ]);
}

/// Precedence of the text written for a linear node.
fn linear_prec(coeffs: &[(VarId, f64)], constant: f64) -> u8 {
    let mut coefficients = coeffs.iter().map(|&(_, c)| c).filter(|c| *c != 0.0);
    match (coefficients.next(), coefficients.next()) {
        (None, _) if constant >= 0.0 => PREC_ATOM,
        (Some(c), None) if constant == 0.0 && (c - 1.0).abs() < f64::EPSILON => PREC_ATOM,
        (Some(c), None) if constant == 0.0 && c >= 0.0 => PREC_MUL,
        _ => PREC_ADD,
    }
}

/// Render an `f64` compactly (shortest round-trip).
pub(crate) fn fmt_num(v: f64) -> String {
    if v == 0.0 { "0".to_string() } else { format!("{v}") }
}

#[cfg(test)]
mod tests {
    #[test]
    fn unique_quadratic_rendering_uses_canonical_linear_order() {
        let arena = crate::ExprArenaCell::new(crate::ExprArena::new());
        let vars: Vec<_> = (0..3).map(|i| crate::Expr::from_var(&arena, VarId(i))).collect();
        let q = vars[0] * vars[0] + vars[2] + vars[1];
        let text = render_expr(
            &arena.borrow(),
            q.id(),
            &|v| format!("x{}", v.index()),
            RenderLimit::Unlimited,
        );
        assert_eq!(text, "x1 + x2 + x0 * x0");
    }
    use super::*;
    use crate::arena::{ExprArena, ExprNode, VarId};

    fn names(v: VarId) -> String {
        match v.0 {
            0 => "x".to_string(),
            1 => "y".to_string(),
            2 => "z".to_string(),
            n => format!("v{n}"),
        }
    }

    fn lt(coeffs: Vec<(u32, f64)>, constant: f64) -> LinearTerms<'static> {
        LinearTerms {
            coeffs: std::borrow::Cow::Owned(
                coeffs.into_iter().map(|(v, c)| (VarId(v), c)).collect(),
            ),
            constant,
        }
    }

    #[test]
    fn linear_terms_are_sign_aware() {
        let t = lt(vec![(0, 1.0), (1, 2.0), (2, -3.0)], 0.0);
        assert_eq!(render_linear_terms(&t, &names, RenderLimit::Unlimited), "x + 2 y - 3 z");
    }

    #[test]
    fn leading_negative_and_constant() {
        let t = lt(vec![(0, -1.0)], 2.0);
        assert_eq!(render_linear_terms(&t, &names, RenderLimit::Unlimited), "-x + 2");
        let t = lt(vec![(0, 1.0)], -2.5);
        assert_eq!(render_linear_terms(&t, &names, RenderLimit::Unlimited), "x - 2.5");
    }

    #[test]
    fn zero_coeffs_skipped_and_empty_is_zero() {
        let t = lt(vec![(0, 0.0), (1, 1.0)], 0.0);
        assert_eq!(render_linear_terms(&t, &names, RenderLimit::Unlimited), "y");
        assert_eq!(render_linear_terms(&lt(vec![], 0.0), &names, RenderLimit::Unlimited), "0");
        assert_eq!(render_linear_terms(&lt(vec![], -0.0), &names, RenderLimit::Unlimited), "0");
    }

    #[test]
    fn linear_terms_can_be_limited() {
        let t = lt(vec![(0, 1.0), (1, 2.0), (2, -3.0)], 0.0);
        let text = render_linear_terms(&t, &names, RenderLimit::Characters(7));
        assert_eq!(text, "x + 2 y - ...");
    }

    #[test]
    fn constant_only() {
        assert_eq!(render_linear_terms(&lt(vec![], 5.0), &names, RenderLimit::Unlimited), "5");
        assert_eq!(render_linear_terms(&lt(vec![], -5.0), &names, RenderLimit::Unlimited), "-5");
    }

    #[test]
    fn expr_linear_and_nonlinear_mix() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let y = arena.push(ExprNode::Var(VarId(1)));
        let z = arena.push(ExprNode::Var(VarId(2)));
        let two = arena.constant(2.0);
        let two_z = arena.push(ExprNode::Mul(smallvec::smallvec![two, z]));
        let prod = arena.push(ExprNode::Mul(smallvec::smallvec![x, y]));
        let sum = arena.push(ExprNode::Add(smallvec::smallvec![two_z, prod]));
        assert_eq!(render_expr(&arena, sum, &names, RenderLimit::default()), "2 z + x * y");
    }

    #[test]
    fn nonlinear_summands_keep_their_order() {
        let mut arena = ExprArena::new();
        let [x, y] = [0, 1].map(|v| arena.push(ExprNode::Var(VarId(v))));
        let [sin, exp] = [UnaryOp::Sin, UnaryOp::Exp].map(|op| arena.push(ExprNode::Unary(op, x)));
        let cos = arena.push(ExprNode::Unary(UnaryOp::Cos, y));
        let inner = arena.push(ExprNode::Add(smallvec::smallvec![sin, cos]));
        let sum = arena.push(ExprNode::Add(smallvec::smallvec![inner, exp]));
        let text = |id| render_expr(&arena, id, &names, RenderLimit::default());
        assert_eq!(text(sum), "sin(x) + cos(y) + exp(x)");
        assert_eq!(crate::describe_nonlinear_term(&arena, sum, &names).unwrap(), "sin(x)");

        let twice = arena.push(ExprNode::Add(smallvec::smallvec![inner, exp, inner]));
        let text = render_expr(&arena, twice, &names, RenderLimit::default());
        assert_eq!(text, "2 * sin(x) + 2 * cos(y) + exp(x)");
    }

    #[test]
    fn expr_negated_residual() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let s = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        let neg = arena.push(ExprNode::Unary(UnaryOp::Neg, s));
        assert_eq!(render_expr(&arena, neg, &names, RenderLimit::default()), "-sin(x)");

        let y = arena.push(ExprNode::Var(VarId(1)));
        let sum = arena.push(ExprNode::Add(smallvec::smallvec![y, neg]));
        assert_eq!(render_expr(&arena, sum, &names, RenderLimit::default()), "y - sin(x)");
    }

    #[test]
    fn expr_pure_linear_uses_split() {
        let mut arena = ExprArena::new();
        let e = arena.push(ExprNode::Linear {
            coeffs: vec![(VarId(0), 3.0), (VarId(1), -1.0)],
            constant: 1.5,
        });
        assert_eq!(render_expr(&arena, e, &names, RenderLimit::default()), "3 x - y + 1.5");
    }

    #[test]
    fn precedence_parenthesizes_sums_in_products() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let y = arena.push(ExprNode::Var(VarId(1)));
        let one = arena.constant(1.0);
        let sum = arena.push(ExprNode::Add(smallvec::smallvec![x, one]));
        let prod = arena.push(ExprNode::Mul(smallvec::smallvec![sum, y]));
        assert_eq!(render_expr(&arena, prod, &names, RenderLimit::default()), "(x + 1) * y");
    }

    #[test]
    fn text_keeps_the_meaning_of_quotients_and_powers() {
        let mut arena = ExprArena::new();
        let [x, y, z] = [0, 1, 2].map(|v| arena.push(ExprNode::Var(VarId(v))));
        let two = arena.constant(2.0);
        let minus_two = arena.constant(-2.0);
        let parameter = arena.new_param(-3.0);
        let parameter = arena.param(parameter);
        let linear = |c, constant| ExprNode::Linear { coeffs: vec![(VarId(1), c)], constant };
        let [unit_y, two_y, minus_y, shifted_y] =
            [linear(1.0, 0.0), linear(2.0, 0.0), linear(-1.0, 0.0), linear(1.0, 1.0)]
                .map(|node| arena.push(node));
        let product = arena.push(ExprNode::Mul(smallvec::smallvec![y, z]));
        let quotient = arena.push(ExprNode::Div(y, z));
        let power = arena.push(ExprNode::Pow(x, y));
        let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, x));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        for (node, expected) in [
            (ExprNode::Div(x, product), "x / (y * z)"),
            (ExprNode::Div(x, quotient), "x / (y / z)"),
            (ExprNode::Div(product, x), "y * z / x"),
            (ExprNode::Div(quotient, x), "y / z / x"),
            (ExprNode::Div(x, power), "x / x^y"),
            (ExprNode::Div(x, unit_y), "x / y"),
            (ExprNode::Div(x, two_y), "x / (2 y)"),
            (ExprNode::Div(x, minus_y), "x / (-y)"),
            (ExprNode::Div(x, shifted_y), "x / (y + 1)"),
            (ExprNode::Pow(negated, y), "(-x)^y"),
            (ExprNode::Pow(minus_two, y), "(-2)^y"),
            (ExprNode::Pow(parameter, y), "(-3)^y"),
            (ExprNode::Pow(two, y), "2^y"),
            (ExprNode::Pow(power, z), "(x^y)^z"),
            (ExprNode::Pow(z, power), "z^x^y"),
            (ExprNode::Pow(z, negated), "z^-x"),
            (ExprNode::Pow(z, product), "z^(y * z)"),
            (ExprNode::Pow(sine, two), "sin(x)^2"),
            (ExprNode::Pow(unit_y, two), "y^2"),
            (ExprNode::Unary(UnaryOp::Neg, power), "-x^y"),
        ] {
            let id = arena.push(node);
            assert_eq!(render_expr(&arena, id, &names, RenderLimit::default()), expected);
        }
    }

    #[test]
    fn nested_add_is_sign_aware() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let y = arena.push(ExprNode::Var(VarId(1)));
        let prod = arena.push(ExprNode::Mul(smallvec::smallvec![x, y]));
        let neg_z = arena.push(ExprNode::Linear { coeffs: vec![(VarId(2), -1.0)], constant: 0.0 });
        let sum = arena.push(ExprNode::Add(smallvec::smallvec![prod, neg_z]));
        let s = arena.push(ExprNode::Unary(UnaryOp::Sin, sum));
        assert_eq!(render_expr(&arena, s, &names, RenderLimit::default()), "sin(x * y - z)");
    }

    #[test]
    fn negative_param_in_nonlinear_add_is_sign_aware() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let pid = arena.new_param(-3.0);
        let p = arena.param(pid);
        let sum = arena.push(ExprNode::Add(smallvec::smallvec![x, p]));
        let s = arena.push(ExprNode::Unary(UnaryOp::Sin, sum));
        assert_eq!(render_expr(&arena, s, &names, RenderLimit::default()), "sin(x - 3)");

        arena.set_param_value(pid, 3.0).unwrap();
        assert_eq!(render_expr(&arena, s, &names, RenderLimit::default()), "sin(x + 3)");
    }

    #[test]
    fn linear_node_inside_product_parenthesizes_when_needed() {
        let mut arena = ExprArena::new();
        let y = arena.push(ExprNode::Var(VarId(1)));
        let two_x = arena.push(ExprNode::Linear { coeffs: vec![(VarId(0), 2.0)], constant: 0.0 });
        let prod = arena.push(ExprNode::Mul(smallvec::smallvec![two_x, y]));
        assert_eq!(render_expr(&arena, prod, &names, RenderLimit::default()), "2 x * y");

        let sum = arena.push(ExprNode::Linear { coeffs: vec![(VarId(0), 1.0)], constant: 1.0 });
        let prod2 = arena.push(ExprNode::Mul(smallvec::smallvec![sum, y]));
        assert_eq!(render_expr(&arena, prod2, &names, RenderLimit::default()), "(x + 1) * y");
    }

    #[test]
    fn negative_zero_constant_renders_as_zero() {
        assert_eq!(fmt_num(-0.0), "0");
        let mut arena = ExprArena::new();
        let c = arena.constant(-0.0);
        assert_eq!(render_expr(&arena, c, &names, RenderLimit::default()), "0");
    }

    fn write(arena: &ExprArena, id: ExprId, limit: usize) -> String {
        let mut out = String::new();
        write_expr(&mut out, arena, id, &names, RenderLimit::Characters(limit)).unwrap();
        out
    }

    #[test]
    fn limit_cuts_every_shape_and_closes_open_parentheses() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let y = arena.push(ExprNode::Var(VarId(1)));
        let sum = arena.push(ExprNode::Add(smallvec::smallvec![x, y]));
        let sin = arena.push(ExprNode::Unary(UnaryOp::Sin, sum));
        let power = arena.push(ExprNode::Pow(sin, y));
        let root = arena.push(ExprNode::Atan2(power, x));
        assert_eq!(
            render_expr(&arena, root, &names, RenderLimit::default()),
            "atan2(sin(x + y)^y, x)"
        );

        for (limit, expected) in [
            (0, "..."),
            (5, "..."),
            (6, "atan2(...)"),
            (10, "atan2(sin(...))"),
            (11, "atan2(sin(x + ...))"),
            (15, "atan2(sin(x + y)^...)"),
            (17, "atan2(sin(x + y)^y, ...)"),
            (20, "atan2(sin(x + y)^y, x)"),
        ] {
            assert_eq!(write(&arena, root, limit), expected, "limit {limit}");
        }

        let wide = arena.push(ExprNode::Linear {
            coeffs: (0..100_000).map(|i| (VarId(i), 1.0)).collect(),
            constant: 1.0,
        });
        assert_eq!(write(&arena, wide, 5), "x + y + ...");

        let product = arena.push(ExprNode::Mul((0..100_000).map(|_| sum).collect()));
        assert_eq!(write(&arena, product, 8), "(x + y) * ...");

        let smallest = arena.push(ExprNode::Min((0..100_000).map(|_| sum).collect()));
        assert_eq!(write(&arena, smallest, 10), "min(x + y, ...)");
    }

    #[test]
    fn limit_cuts_nested_negations() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let mut sine_of_negations = |count| {
            let mut id = x;
            for _ in 0..count {
                id = arena.push(ExprNode::Unary(UnaryOp::Neg, id));
            }

            arena.push(ExprNode::Unary(UnaryOp::Sin, id))
        };
        let [short, long] = [3, 10_000].map(&mut sine_of_negations);

        assert_eq!(write(&arena, long, 20), format!("sin({}...)", "-".repeat(16)));
        for (limit, expected) in
            [(4, "sin(...)"), (6, "sin(--...)"), (7, "sin(---...)"), (8, "sin(---x)")]
        {
            assert_eq!(write(&arena, short, limit), expected, "limit {limit}");
        }

        let text = render_expr(&arena, long, &names, RenderLimit::Unlimited);
        assert_eq!(text, format!("sin({}x)", "-".repeat(10_000)));
    }

    #[test]
    fn names_that_do_not_fit_are_dropped_whole() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let y = arena.push(ExprNode::Var(VarId(1)));
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, y));
        let root = arena.push(ExprNode::Mul(smallvec::smallvec![x, sine]));
        let long = |v: VarId| if v.0 == 0 { "é".repeat(10) } else { "ü".repeat(5_000) };
        let text = |limit| {
            let mut out = String::new();
            write_expr(&mut out, &arena, root, &long, RenderLimit::Characters(limit)).unwrap();
            out
        };
        assert_eq!(text(9), "...");
        assert_eq!(text(10), format!("{} * ...", "é".repeat(10)));
        assert_eq!(
            render_expr(&arena, root, &long, RenderLimit::default()),
            format!("{} * sin(...)", "é".repeat(10))
        );
        assert_eq!(
            render_expr(&arena, root, &long, RenderLimit::Unlimited).chars().count(),
            10 + 3 + 4 + 5_000 + 1
        );
    }

    #[test]
    fn shared_expressions_have_bounded_text() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let mut nested = x;
        for _ in 0..60 {
            let square = arena.push(ExprNode::Mul(smallvec::smallvec![nested, nested]));
            let sum = arena.push(ExprNode::Add(smallvec::smallvec![square, x]));
            nested = arena.push(ExprNode::Unary(UnaryOp::Sin, sum));
        }
        let text = write(&arena, nested, DISPLAY_LIMIT);
        assert!(text.len() < 2 * DISPLAY_LIMIT, "{}", text.len());
        assert_eq!(text.matches("...").count(), 1);
        assert_eq!(text.matches('(').count(), text.matches(')').count());

        let message = crate::describe_nonlinear_term(&arena, nested, &names).unwrap();
        assert_eq!(message, write(&arena, nested, 200));
        assert!(message.len() < 400, "{}", message.len());
    }

    #[test]
    fn shared_sums_render_each_summand_once_with_its_count() {
        let mut arena = ExprArena::new();
        let x = arena.push(ExprNode::Var(VarId(0)));
        let y = arena.push(ExprNode::Var(VarId(1)));
        let sin = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
        let mut root = arena.push(ExprNode::Add(smallvec::smallvec![y, sin]));
        for _ in 0..40 {
            root = arena.push(ExprNode::Add(smallvec::smallvec![root, root]));
        }
        let count = 1_u64 << 40;
        assert_eq!(
            render_expr(&arena, root, &names, RenderLimit::default()),
            format!("{count} y + {count} * sin(x)")
        );

        let negated = arena.push(ExprNode::Unary(UnaryOp::Neg, root));
        assert_eq!(
            render_expr(&arena, negated, &names, RenderLimit::default()),
            format!("-{count} y - {count} * sin(x)")
        );
        assert_eq!(
            crate::describe_nonlinear_term(&arena, negated, &names).unwrap(),
            format!("-{count} * sin(x)")
        );

        let cancelled = arena.push(ExprNode::Add(smallvec::smallvec![root, negated]));
        assert_eq!(render_expr(&arena, cancelled, &names, RenderLimit::default()), "0");
    }
}
