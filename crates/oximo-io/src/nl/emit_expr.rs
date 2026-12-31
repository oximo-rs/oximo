//! Translate an `ExprNode` subtree into NL opcodes via the [`Writer`].
//!
//! Mapping (D. M. Gay, operator Tables 4 unary, 6 binary, 8 n-ary, 11 n-ary operators).
//!
//! | `ExprNode`          | NL opcode                                   |
//! |---------------------|---------------------------------------------|
//! | `Const(c)`          | `n<c>` (binary picks `s`/`l`/`n`)           |
//! | `Var(v)`            | `v<permuted_idx>`                           |
//! | `Unary(Neg, x)`     | `o16`                                       |
//! | `Add(2)`            | `o0` (binary plus)                          |
//! | `Add(>=3)`          | `o54 <N>` (n-ary sumlist)                   |
//! | `Mul(2)`            | `o2` (binary times)                         |
//! | `Mul(>=3)`          | left-folded `o2` chain                      |
//! | `Pow(b, e)`         | `o5`                                        |
//! | `Div(n, d)`         | `o3`                                        |
//! | `Unary`             | documented unary opcodes (see `emit_unary`) |
//! | `Atan2(y, x)`       | `o48`                                       |
//! | `Unary(Floor/Ceil)` | `o13`/`o14`                                 |
//! | `Unary(Trunc, x)`   | `o58` (`trunc(x, 0)`)                       |
//! | `Binary(Rem)`       | `o4`                                        |
//! | `Min/Max`           | `o11`/`o12` with arity and children         |
//! | `Linear`            | expanded to `o54 <N+1>` of `o2 n_c v`       |
//! | shared node         | `v<index>` of its `V` segment               |
//! | no variables        | `n<value>`, if finite                       |

use std::io::Write;

use oximo_expr::{
    AffineResidual, BinaryOp, ExprArena, ExprId, ExprNode, LinearTerms, UnaryOp, VarId,
    extract_linear,
};

use super::sharing::{Class, Sharing};
use super::writer::Writer;
use crate::error::IoError;

/// Expression emission for one export.
pub(crate) struct Emitter<'a, 's> {
    arena: &'a ExprArena,
    var_index: &'s [u32],
    sharing: &'s Sharing,
    linear: Vec<(ExprId, LinearTerms<'a>)>,
}

/// The parts of an affine `V` segment.
pub(crate) struct AffineDefinition {
    pub(crate) constant: f64,
    pub(crate) terms: Vec<(u32, f64)>,
}

enum Task {
    Node(ExprId),
    Num(f64),
}

impl<'a, 's> Emitter<'a, 's> {
    pub(crate) fn new(arena: &'a ExprArena, var_index: &'s [u32], sharing: &'s Sharing) -> Self {
        Self { arena, var_index, sharing, linear: Vec::new() }
    }

    fn extract(&mut self, id: ExprId) -> Option<&LinearTerms<'a>> {
        if let Some(index) = self.linear.iter().position(|(root, _)| *root == id) {
            return Some(&self.linear[index].1);
        }
        let terms = extract_linear(self.arena, id)?;
        if self.linear.len() == 8 {
            self.linear.remove(0);
        }
        self.linear.push((id, terms));
        self.linear.last().map(|(_, terms)| terms)
    }

    /// Emit a sum of weighted nonlinear summands.
    pub(crate) fn residual<W: Write>(
        &mut self,
        w: &mut Writer<'_, W>,
        residual: &[AffineResidual],
    ) -> Result<(), IoError> {
        match residual.len() {
            0 => w.num(0.0)?,
            1 => {}
            2 => w.op(0)?,
            n => {
                w.op(54)?;
                w.int(i64::try_from(n).expect("arity"))?;
                w.eor()?;
            }
        }

        residual.iter().try_for_each(|&summand| self.summand(w, summand))
    }

    fn summand<W: Write>(
        &mut self,
        w: &mut Writer<'_, W>,
        residual: AffineResidual,
    ) -> Result<(), IoError> {
        let source = residual.source();
        if !source.is_unit() {
            w.op(2)?;
            w.num(source.weight())?;
        } else if source.is_negative() {
            w.op(16)?;
        }
        match residual {
            AffineResidual::Full(_) => self.expr(w, source.id()),
            AffineResidual::QuadraticPart(_) => {
                let ExprNode::Quadratic(q) = self.arena.get(source.id()) else {
                    unreachable!("quadratic residual must reference a Quadratic node")
                };
                emit_quadratic(w, self.var_index, q, false)
            }
        }
    }

    /// Emit an expression, referring to defined variables where they exist.
    pub(crate) fn expr<W: Write>(
        &mut self,
        w: &mut Writer<'_, W>,
        id: ExprId,
    ) -> Result<(), IoError> {
        match self.sharing.defined_index(id) {
            Some(index) => Ok(w.var(index)?),
            None => self.body(w, id),
        }
    }

    /// The definition of `id`, or `None` if it is not affine.
    pub(crate) fn affine_definition(
        &mut self,
        id: ExprId,
    ) -> Result<Option<AffineDefinition>, IoError> {
        if self.sharing.class(id) != Class::Affine {
            return Ok(None);
        }

        let var_index = self.var_index;
        let terms = self.extract(id).expect("classified as affine");
        let mut coefficients = Vec::with_capacity(terms.coeffs.len());
        for &(v, c) in terms.coeffs.iter().filter(|(_, c)| *c != 0.0) {
            let index = var_index.get(v.index()).copied();
            let index = index.ok_or_else(|| IoError::UnknownVar(format!("#{}", v.index())))?;
            coefficients.push((index, c));
        }

        coefficients.sort_unstable_by_key(|&(index, _)| index);

        Ok(Some(AffineDefinition { constant: terms.constant, terms: coefficients }))
    }

    /// Emit the operator tree of `root`, even when `root` itself is defined.
    #[expect(clippy::too_many_lines, reason = "one match arm per operator")]
    pub(crate) fn body<W: Write>(
        &mut self,
        w: &mut Writer<'_, W>,
        root: ExprId,
    ) -> Result<(), IoError> {
        let arena = self.arena;
        let var_index = self.var_index;
        let mut pending = vec![Task::Node(root)];
        while let Some(task) = pending.pop() {
            let id = match task {
                Task::Node(id) => id,
                Task::Num(value) => {
                    w.num(value)?;
                    continue;
                }
            };

            if id != root
                && let Some(index) = self.sharing.defined_index(id)
            {
                w.var(index)?;
                continue;
            }

            if let Some(value) = self.sharing.value(id) {
                w.num(value)?;
                continue;
            }

            // We normalize maximal affine arithmetic inside nonlinear expressions.
            if matches!(
                arena.get(id),
                ExprNode::Add(_)
                    | ExprNode::Mul(_)
                    | ExprNode::Div(_, _)
                    | ExprNode::Pow(_, _)
                    | ExprNode::Unary(UnaryOp::Neg, _)
            ) && matches!(self.sharing.class(id), Class::Affine | Class::Unseen)
                && let Some(terms) = self.extract(id)
                && terms.constant.is_finite()
                && terms.coeffs.iter().all(|(_, coefficient)| coefficient.is_finite())
            {
                emit_linear_inline(w, var_index, &terms.coeffs, terms.constant)?;
                continue;
            }
            match arena.get(id) {
                ExprNode::Const(c) => w.num(*c)?,
                ExprNode::Var(v) => {
                    let idx = var_index
                        .get(v.index())
                        .copied()
                        .ok_or_else(|| IoError::UnknownVar(format!("#{}", v.index())))?;
                    w.var(idx)?;
                }
                ExprNode::Param(p) => w.num(arena.param_value(*p))?,
                ExprNode::Unary(UnaryOp::Trunc, x) => {
                    w.op(58)?;
                    pending.push(Task::Num(0.0));
                    pending.push(Task::Node(*x));
                }
                ExprNode::Unary(op, x) => {
                    emit_unary(w, *op)?;
                    pending.push(Task::Node(*x));
                }
                ExprNode::Add(children) => {
                    match children.len() {
                        0 => w.num(0.0)?,
                        1 => {}
                        2 => w.op(0)?,
                        n => {
                            w.op(54)?;
                            w.int(i64::try_from(n).expect("arity"))?;
                            w.eor()?;
                        }
                    }
                    pending.extend(children.iter().rev().copied().map(Task::Node));
                }
                ExprNode::Mul(children) => {
                    if children.is_empty() {
                        w.num(1.0)?;
                    } else {
                        for _ in 1..children.len() {
                            w.op(2)?;
                        }
                        pending.extend(children.iter().rev().copied().map(Task::Node));
                    }
                }
                ExprNode::Pow(b, e) => {
                    w.op(5)?;
                    pending.extend([Task::Node(*e), Task::Node(*b)]);
                }
                ExprNode::Div(num, den) => {
                    w.op(3)?;
                    pending.extend([Task::Node(*den), Task::Node(*num)]);
                }
                ExprNode::Atan2(y, x) => {
                    w.op(48)?;
                    pending.extend([Task::Node(*x), Task::Node(*y)]);
                }
                ExprNode::Binary(BinaryOp::Rem, x, c) => {
                    w.op(4)?;
                    pending.extend([Task::Node(*c), Task::Node(*x)]);
                }
                ExprNode::Binary(op, _, _) => {
                    return Err(IoError::UnsupportedNonlinearOperator { operator: op.name() });
                }
                ExprNode::Min(children) | ExprNode::Max(children) => {
                    w.op(if matches!(arena.get(id), ExprNode::Min(_)) { 11 } else { 12 })?;
                    w.int(i64::try_from(children.len()).expect("arity"))?;
                    w.eor()?;
                    pending.extend(children.iter().rev().copied().map(Task::Node));
                }
                ExprNode::Linear { coeffs, constant } => {
                    emit_linear_inline(w, var_index, coeffs, *constant)?;
                }
                ExprNode::Quadratic(q) => emit_quadratic(w, var_index, q, true)?,
            }
        }

        Ok(())
    }
}

fn emit_quadratic<W: Write>(
    w: &mut Writer<'_, W>,
    var_index: &[u32],
    q: &oximo_expr::QuadraticTerms,
    include_affine: bool,
) -> Result<(), IoError> {
    let has_affine = include_affine && (!q.linear().is_empty() || q.constant() != 0.0);
    let n = q.quadratic().len() + usize::from(has_affine);
    match n {
        0 => return w.num(0.0),
        1 => {}
        2 => w.op(0)?,
        _ => {
            w.op(54)?;
            w.int(i64::try_from(n).expect("arity"))?;
            w.eor()?;
        }
    }
    if has_affine {
        emit_linear_inline(w, var_index, q.linear(), q.constant())?;
    }
    for (a, b, c) in q.quadratic().iter().copied() {
        w.op(2)?;
        emit_term(w, var_index, a, c)?;
        emit_term(w, var_index, b, 1.0)?;
    }
    Ok(())
}

fn emit_unary<W: Write>(w: &mut Writer<'_, W>, op: UnaryOp) -> Result<(), IoError> {
    if op == UnaryOp::Exp2 {
        w.op(5)?;
        w.num(2.0)?;
        return Ok(());
    }
    let opcode = match op {
        UnaryOp::Neg => 16,
        UnaryOp::Abs => 15,
        UnaryOp::Sqrt => 39,
        UnaryOp::Exp => 44,
        UnaryOp::Log => 43,
        UnaryOp::Log10 => 42,
        UnaryOp::Sin => 41,
        UnaryOp::Cos => 46,
        UnaryOp::Tan => 38,
        UnaryOp::Asin => 51,
        UnaryOp::Acos => 53,
        UnaryOp::Atan => 49,
        UnaryOp::Sinh => 40,
        UnaryOp::Cosh => 45,
        UnaryOp::Tanh => 37,
        UnaryOp::Asinh => 50,
        UnaryOp::Acosh => 52,
        UnaryOp::Atanh => 47,
        UnaryOp::Floor => 13,
        UnaryOp::Ceil => 14,
        UnaryOp::Cbrt
        | UnaryOp::Expm1
        | UnaryOp::Log2
        | UnaryOp::Log1p
        | UnaryOp::Round
        | UnaryOp::Fract
        | UnaryOp::Entropy
        | UnaryOp::NormCdf => {
            return Err(IoError::UnsupportedNonlinearOperator { operator: op.name() });
        }
        UnaryOp::Exp2 | UnaryOp::Trunc => unreachable!(),
    };
    w.op(opcode)?;
    Ok(())
}

/// Expand a `Linear { coeffs, constant }` node into an `o54` sumlist when it
/// appears as a sub-expression inside a nonlinear residual.
fn emit_linear_inline<W: Write>(
    w: &mut Writer<'_, W>,
    var_index: &[u32],
    coeffs: &[(VarId, f64)],
    constant: f64,
) -> Result<(), IoError> {
    let nonzero = || coeffs.iter().copied().filter(|(_, c)| *c != 0.0);
    let has_const = constant != 0.0;
    let n = nonzero().count() + usize::from(has_const);
    if n == 0 {
        return w.num(0.0);
    }
    if n == 1 {
        if has_const {
            return w.num(constant);
        }
        let (v, c) = nonzero().next().expect("one nonzero coefficient");
        return emit_term(w, var_index, v, c);
    }
    if n == 2 {
        w.op(0)?;
        for (v, c) in nonzero() {
            emit_term(w, var_index, v, c)?;
        }
        if has_const {
            w.num(constant)?;
        }
        return Ok(());
    }
    w.op(54)?;
    w.int(i64::try_from(n).expect("arity"))?;
    w.eor()?;
    for (v, c) in nonzero() {
        emit_term(w, var_index, v, c)?;
    }
    if has_const {
        w.num(constant)?;
    }
    Ok(())
}

fn emit_term<W: Write>(
    w: &mut Writer<'_, W>,
    var_index: &[u32],
    v: VarId,
    c: f64,
) -> Result<(), IoError> {
    let idx = var_index
        .get(v.index())
        .copied()
        .ok_or_else(|| IoError::UnknownVar(format!("#{}", v.index())))?;
    if (c - 1.0).abs() == 0.0 {
        w.var(idx)?;
    } else {
        w.op(2)?;
        w.num(c)?;
        w.var(idx)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_quadratics_omit_empty_affine_children() {
        let x = VarId(0);
        let y = VarId(1);
        let monomials = [(x, x, 1.0), (y, x, 1.0), (y, y, 1.0)];
        let var_index = [0, 1];
        let opts = super::super::options::WriteOptions::ascii_lean();
        let expected = [
            "n0\n",
            "o2\nv0\nv0\n",
            "o0\no2\nv0\nv0\no2\nv1\nv0\n",
            "o54\n3\no2\nv0\nv0\no2\nv1\nv0\no2\nv1\nv1\n",
        ];

        for (count, expected) in expected.into_iter().enumerate() {
            for constant in [0.0, -0.0] {
                let terms = oximo_expr::QuadraticTerms::from_coefficients(
                    monomials[..count].to_vec(),
                    Vec::new(),
                    constant,
                )
                .unwrap();
                for include_affine in [false, true] {
                    let mut bytes = Vec::new();
                    emit_quadratic(
                        &mut Writer::new(&mut bytes, &opts),
                        &var_index,
                        &terms,
                        include_affine,
                    )
                    .unwrap();
                    assert_eq!(String::from_utf8(bytes).unwrap(), expected);
                }
            }
        }
    }

    #[test]
    fn nonfinite_extracted_terms_keep_tree_encoding() {
        let mut arena = ExprArena::new();
        let var = arena.var(VarId(0));
        let large = arena.constant(f64::MAX);
        let scaled = arena.push(ExprNode::Mul(vec![large, var].into()));
        let constant_overflow = arena.push(ExprNode::Add(vec![large, large].into()));
        let coefficient_overflow = arena.push(ExprNode::Add(vec![scaled, scaled].into()));
        let var_index = [0];
        let opts = super::super::options::WriteOptions::ascii_lean();
        for (root, child) in [
            (constant_overflow, format!("n{}\n", f64::MAX)),
            (coefficient_overflow, format!("o2\nn{}\nv0\n", f64::MAX)),
        ] {
            let mut bytes = Vec::new();
            let sharing = Sharing::of_objective(&arena, 1, root);
            Emitter::new(&arena, &var_index, &sharing)
                .expr(&mut Writer::new(&mut bytes, &opts), root)
                .expect("finite source terms must export despite extraction overflow");
            assert_eq!(String::from_utf8(bytes).unwrap(), format!("o0\n{child}{child}"));
        }
    }

    #[test]
    fn export_cache_is_bounded_and_new_exports_observe_rebinding() {
        let mut arena = ExprArena::new();
        let pid = arena.new_param(2.0);
        let parameter = arena.push(ExprNode::Param(pid));
        let var = arena.var(VarId(0));
        let roots: Vec<_> = (0..9)
            .map(|i| {
                let constant = arena.constant(f64::from(i));
                arena.push(ExprNode::Add(vec![var, parameter, constant].into()))
            })
            .collect();
        let sharing = Sharing::default();
        let mut cache = Emitter::new(&arena, &[0], &sharing);
        for (i, &root) in roots.iter().enumerate() {
            let terms = cache.extract(root).unwrap();
            assert_eq!(terms.coeffs.as_ref(), [(VarId(0), 1.0)]);
            assert_eq!(terms.constant, 2.0 + f64::from(u32::try_from(i).unwrap()));
            assert!(cache.linear.len() <= 8);
        }
        assert_eq!(cache.linear.len(), 8);
        assert!(cache.linear.iter().all(|(root, _)| *root != roots[0]));

        let stored = cache.extract(roots[8]).unwrap().coeffs.as_ptr();
        assert_eq!(cache.extract(roots[8]).unwrap().coeffs.as_ptr(), stored);

        drop(cache);
        arena.set_param_value(pid, 3.0).unwrap();
        let mut next_export = Emitter::new(&arena, &[0], &sharing);
        assert_eq!(next_export.extract(roots[8]).unwrap().constant, 11.0);
    }
}
