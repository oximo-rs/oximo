//! Conversion from oximo's expression arena to POUNCE's FBBT tapes.

use oximo_core::ModelCore;
use oximo_core::{ExprArenaSnapshot, ExprId, ExprNode, UnaryOp};
use oximo_solver::SolverError;
use pounce_rs::{FbbtOp, FbbtTape};
use rustc_hash::FxHashMap;

/// Build one tape per algebraic constraint.
/// Unsupported operators are kept as opaque slots so the builder
/// can safely fall back to callback evaluation.
pub(crate) fn constraint_tapes(model: &ModelCore) -> Vec<Option<FbbtTape>> {
    let arena = model.arena();
    let mut slots = FxHashMap::default();
    model
        .constraints()
        .algebraic()
        .iter()
        .map(|constraint| Some(tape_for(&arena, constraint.lhs, &mut slots)))
        .collect()
}

/// Validate tapes before handing them to the low-level TNLP presolve path.
/// The builder path performs this validation inside `pounce-rs`.
pub(crate) fn checked_constraint_tapes(
    model: &ModelCore,
) -> Result<Vec<Option<FbbtTape>>, SolverError> {
    let tapes = constraint_tapes(model);
    for (constraint, tape) in tapes.iter().enumerate() {
        let Some(tape) = tape else { continue };
        if let Some(slot) = tape.first_invalid_slot() {
            return Err(SolverError::Backend(format!(
                "oximo-pounce: generated FBBT tape rejected for constraint {constraint}: invalid operand at slot {slot}"
            )));
        }
        for (slot, op) in tape.ops.iter().enumerate() {
            match *op {
                FbbtOp::Var(variable) if variable >= model.num_variables() => {
                    return Err(SolverError::Backend(format!(
                        "oximo-pounce: generated FBBT tape rejected for constraint {constraint}: variable index {variable} at slot {slot} is out of range"
                    )));
                }
                FbbtOp::Const(value) if !value.is_finite() => {
                    return Err(SolverError::Backend(format!(
                        "oximo-pounce: generated FBBT tape rejected for constraint {constraint}: non-finite constant at slot {slot}"
                    )));
                }
                _ => {}
            }
        }
    }
    Ok(tapes)
}

fn tape_for(
    arena: &ExprArenaSnapshot<'_>,
    root: ExprId,
    slots: &mut FxHashMap<ExprId, usize>,
) -> FbbtTape {
    let mut ops = Vec::new();
    slots.clear();
    let mut pending = vec![(root, false)];
    while let Some((id, finish)) = pending.pop() {
        if slots.contains_key(&id) {
            continue;
        }
        if !finish {
            pending.push((id, true));
            match arena.get(id) {
                ExprNode::Unary(
                    UnaryOp::Neg
                    | UnaryOp::Sin
                    | UnaryOp::Cos
                    | UnaryOp::Exp
                    | UnaryOp::Log
                    | UnaryOp::Abs
                    | UnaryOp::Sqrt,
                    child,
                ) => {
                    pending.push((*child, false));
                }
                ExprNode::Pow(base, _) => pending.push((*base, false)),
                ExprNode::Div(left, right) => pending.extend([(*right, false), (*left, false)]),
                ExprNode::Add(children) | ExprNode::Mul(children) => {
                    pending.extend(children.iter().rev().map(|&child| (child, false)));
                }
                // Unsupported nodes deliberately hide their descendants.
                _ => {}
            }
            continue;
        }
        emit(arena, id, &mut ops, slots);
    }
    FbbtTape { ops }
}

fn emit(
    arena: &ExprArenaSnapshot<'_>,
    id: ExprId,
    ops: &mut Vec<FbbtOp>,
    slots: &mut FxHashMap<ExprId, usize>,
) -> usize {
    if let Some(&slot) = slots.get(&id) {
        return slot;
    }
    let slot = match arena.get(id) {
        ExprNode::Const(value) => push(ops, FbbtOp::Const(*value)),
        ExprNode::Param(param) => push(ops, FbbtOp::Const(arena.param_value(*param))),
        ExprNode::Var(var) => push(ops, FbbtOp::Var(var.index())),
        ExprNode::Unary(UnaryOp::Neg, child) => {
            let a = slots[child];
            push(ops, FbbtOp::Neg(a))
        }
        ExprNode::Unary(UnaryOp::Sin, child) => {
            let a = slots[child];
            push(ops, FbbtOp::Sin(a))
        }
        ExprNode::Unary(UnaryOp::Cos, child) => {
            let a = slots[child];
            push(ops, FbbtOp::Cos(a))
        }
        ExprNode::Unary(UnaryOp::Exp, child) => {
            let a = slots[child];
            push(ops, FbbtOp::Exp(a))
        }
        ExprNode::Unary(UnaryOp::Log, child) => {
            let a = slots[child];
            push(ops, FbbtOp::Ln(a))
        }
        ExprNode::Unary(UnaryOp::Abs, child) => {
            let a = slots[child];
            push(ops, FbbtOp::Abs(a))
        }
        ExprNode::Unary(UnaryOp::Sqrt, child) => {
            let a = slots[child];
            push(ops, FbbtOp::Sqrt(a))
        }
        ExprNode::Unary(_, _)
        | ExprNode::Atan2(_, _)
        | ExprNode::Binary(_, _, _)
        | ExprNode::Min(_)
        | ExprNode::Max(_) => push(ops, FbbtOp::Opaque),
        ExprNode::Div(lhs, rhs) => {
            let a = slots[lhs];
            let b = slots[rhs];
            push(ops, FbbtOp::Div(a, b))
        }
        ExprNode::Pow(base, exponent) => {
            let a = slots[base];
            match constant_value(arena, *exponent) {
                Some(0.5) => push(ops, FbbtOp::Sqrt(a)),
                Some(value)
                    if value.is_finite()
                        && value >= 0.0
                        && value.fract() == 0.0
                        && value <= f64::from(u32::MAX) =>
                {
                    push(ops, FbbtOp::PowInt(a, integer_exponent(value)))
                }
                _ => push(ops, FbbtOp::Opaque),
            }
        }
        ExprNode::Add(children) => fold(children.as_slice(), ops, slots, 0.0, true),
        ExprNode::Mul(children) => fold(children.as_slice(), ops, slots, 1.0, false),
        ExprNode::Linear { coeffs, constant } => {
            let mut acc = push(ops, FbbtOp::Const(*constant));
            ops.reserve(coeffs.len().saturating_mul(4));
            for (var, coefficient) in coeffs {
                let variable = push(ops, FbbtOp::Var(var.index()));
                let factor = push(ops, FbbtOp::Const(*coefficient));
                let term = push(ops, FbbtOp::Mul(variable, factor));
                acc = push(ops, FbbtOp::Add(acc, term));
            }
            acc
        }
        ExprNode::Quadratic(q) => {
            let mut acc = push(ops, FbbtOp::Const(q.constant()));
            for &(v, c) in q.linear() {
                let x = push(ops, FbbtOp::Var(v.index()));
                let c = push(ops, FbbtOp::Const(c));
                let term = push(ops, FbbtOp::Mul(c, x));
                acc = push(ops, FbbtOp::Add(acc, term));
            }
            for (a, b, c) in q.quadratic().iter().copied() {
                let x = push(ops, FbbtOp::Var(a.index()));
                let product = if a == b {
                    push(ops, FbbtOp::PowInt(x, 2))
                } else {
                    let y = push(ops, FbbtOp::Var(b.index()));
                    push(ops, FbbtOp::Mul(x, y))
                };
                let c = push(ops, FbbtOp::Const(c));
                let term = push(ops, FbbtOp::Mul(c, product));
                acc = push(ops, FbbtOp::Add(acc, term));
            }
            acc
        }
    };
    slots.insert(id, slot);
    slot
}

fn fold(
    children: &[ExprId],
    ops: &mut Vec<FbbtOp>,
    slots: &mut FxHashMap<ExprId, usize>,
    identity: f64,
    add: bool,
) -> usize {
    let mut acc = push(ops, FbbtOp::Const(identity));
    for &child in children {
        let next = slots[&child];
        acc =
            if add { push(ops, FbbtOp::Add(acc, next)) } else { push(ops, FbbtOp::Mul(acc, next)) };
    }
    acc
}

fn constant_value(arena: &ExprArenaSnapshot<'_>, id: ExprId) -> Option<f64> {
    match arena.get(id) {
        ExprNode::Const(value) => Some(*value),
        ExprNode::Param(param) => Some(arena.param_value(*param)),
        _ => None,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the caller proves the finite value is an integer in the u32 range"
)]
fn integer_exponent(value: f64) -> u32 {
    value as u32
}

#[inline]
fn push(ops: &mut Vec<FbbtOp>, op: FbbtOp) -> usize {
    let index = ops.len();
    ops.push(op);
    index
}

#[cfg(test)]
mod tests {
    use super::*;
    use oximo_core::{Model, constraint, objective, param, variable};

    #[test]
    fn deep_affine_and_nonlinear_tapes_are_stack_safe_and_valid() {
        let model = Model::untyped("deep_fbbt");
        variable!(model, x[i in 0..20_000]);
        let sum = (0..20_000)
            .map(|i| oximo_expr::Expr::<oximo_expr::Affine>::from(x[i]))
            .reduce(|a, b| a + b)
            .unwrap();
        constraint!(model, row, sum.exp() <= 1.0);
        let mut nested = x[0].sin();
        for _ in 0..20_000 {
            nested = nested.sin();
        }
        constraint!(model, nested_row, nested <= 1.0);
        let tapes = checked_constraint_tapes(&model).unwrap();
        let first = tapes[0].as_ref().unwrap();
        assert_eq!(first.ops.iter().filter(|op| matches!(op, FbbtOp::Var(_))).count(), 20_000);
        assert!(matches!(first.ops.last(), Some(FbbtOp::Exp(_))));
        assert_eq!(
            tapes[1].as_ref().unwrap().ops.iter().filter(|op| matches!(op, FbbtOp::Sin(_))).count(),
            20_001
        );
    }

    #[test]
    fn reused_scratch_keeps_tapes_independent_and_refreshes_parameters() {
        let model = Model::untyped("fbbt_refresh");
        param!(model, p = 2.0);
        variable!(model, x);
        let shared = x.pow(p);
        constraint!(model, first, &shared <= 1.0);
        constraint!(model, second, shared <= 2.0);

        for (expected, exponent) in [(2, 2.0), (3, 3.0)] {
            model.set_param(p, exponent).expect("parameter belongs to model");
            let tapes = constraint_tapes(&model);
            for tape in tapes.into_iter().flatten() {
                assert_eq!(tape.first_invalid_slot(), None);
                assert!(
                    matches!(tape.ops.as_slice(), [FbbtOp::Var(0), FbbtOp::PowInt(0, n)] if *n == expected)
                );
            }
        }
    }

    #[test]
    fn emits_valid_tape_for_quadratic_constraint() {
        let model = Model::untyped("fbbt");
        variable!(model, -2.0 <= x <= 2.0);
        objective!(model, Min, x);
        constraint!(model, c, x * x <= 1.0);
        let tape = constraint_tapes(&model).remove(0).unwrap();
        assert_eq!(tape.first_invalid_slot(), None);
        assert!(tape.ops.iter().any(|op| matches!(op, FbbtOp::Mul(..) | FbbtOp::PowInt(..))));
    }

    #[test]
    fn emits_supported_nodes_and_opaque_powers() {
        let model = Model::untyped("fbbt_nodes");
        param!(model, exponent = 3.0);
        variable!(model, -2.0 <= x <= 2.0);
        variable!(model, -2.0 <= y <= 2.0);

        let constant = model.__constant(4.0);
        let arena = model.arena();
        let constant_tape = tape_for(&arena, constant.id(), &mut FxHashMap::default());
        assert!(matches!(constant_tape.ops.as_slice(), [FbbtOp::Const(4.0)]));

        let shared = x.sin();
        constraint!(model, unary, -shared + x.cos() + x.exp() + x.log() + x.abs() <= 100.0);
        constraint!(model, division, x.sin() / (y + 1.0) <= 100.0);
        constraint!(model, square_root, x.sqrt() <= 100.0);
        constraint!(model, integer_power, x.powi(3) <= 100.0);
        constraint!(model, parameter_power, x.pow(exponent) <= 100.0);
        constraint!(model, variable_power, x.pow(y) <= 100.0);
        constraint!(model, opaque_addition, x.cbrt() + x.atan2(y) <= 100.0);
        constraint!(model, linear, 2.0 * x + 3.0 * y + 1.0 <= 100.0);
        constraint!(model, constant, model.__constant(1.0) <= 2.0);

        let tapes = constraint_tapes(&model);
        assert_eq!(tapes.len(), 9);
        let ops = tapes.into_iter().flatten().flat_map(|tape| tape.ops).collect::<Vec<_>>();

        assert!(ops.iter().any(|op| matches!(op, FbbtOp::Neg(..))));
        assert!(ops.iter().any(|op| matches!(op, FbbtOp::Sin(..))));
        assert!(ops.iter().any(|op| matches!(op, FbbtOp::Cos(..))));
        assert!(ops.iter().any(|op| matches!(op, FbbtOp::Exp(..))));
        assert!(ops.iter().any(|op| matches!(op, FbbtOp::Ln(..))));
        assert!(ops.iter().any(|op| matches!(op, FbbtOp::Abs(..))));
        assert!(ops.iter().any(|op| matches!(op, FbbtOp::Div(..))));
        assert!(ops.iter().any(|op| matches!(op, FbbtOp::Sqrt(..))));
        assert!(ops.iter().any(|op| matches!(op, FbbtOp::PowInt(_, 3))));
        assert!(ops.iter().any(|op| matches!(op, FbbtOp::Opaque)));
        assert!(ops.iter().any(|op| matches!(op, FbbtOp::Add(..))));
        assert!(ops.iter().any(|op| matches!(op, FbbtOp::Mul(..))));
    }

    #[test]
    fn memoizes_reused_expression_slots() {
        let model = Model::untyped("fbbt_memo");
        variable!(model, -2.0 <= x <= 2.0);
        let shared = x.sin();
        constraint!(model, reused, &shared + &shared <= 1.0);

        let tape = constraint_tapes(&model).remove(0).unwrap();
        let sin_slot = tape.ops.iter().position(|op| matches!(op, FbbtOp::Sin(..))).unwrap();
        assert_eq!(tape.ops.iter().filter(|op| matches!(op, FbbtOp::Sin(..))).count(), 1);
        assert_eq!(
            tape.ops
                .iter()
                .filter(|op| matches!(op, FbbtOp::Add(left, right) if *left == sin_slot || *right == sin_slot))
                .count(),
            2
        );
    }
}
