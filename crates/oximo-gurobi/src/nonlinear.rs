//! Lower nonlinear oximo expressions onto Gurobi expression trees.
//!
//! A nonlinear `<=`, `>=` or `==` row becomes one native tree.
//! An objective is split into a polynomial part and a tree for its other terms.
//!
//! Each constraint records a [`Recipe`] of auxiliary columns and definitions over
//! symbolic [`Col`]umns, so rows can be lowered in parallel.
//! [`flush`] adds every auxiliary column in one call, remaps the
//! recipes to native indices, and uploads their rows in a few batches.

use gurobi_rs::Opcode;
use gurobi_rs::prelude::*;
use oximo_core::Sense;
use oximo_expr::{BinaryOp, ExprArena, ExprId, ExprNode, UnaryOp, VarId, extract_linear};
use oximo_solver::SolverError;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::translate::{GurobiRow, map_gurobi_err};
use crate::upload::{
    Batch, GeneralRow, LinearRows, Name, Names, NativeTree, NlRow, QuadRows, Split, add_columns,
    chunked, chunked_mut, cname_of, concat, merge_terms, native_sense,
};

/// A column referenced while lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Col {
    Model(u32),
    Aux(u32),
}

impl Col {
    /// The native index once auxiliary columns start at `first_aux`, for
    /// columns already checked to fit in Gurobi's `i32` range.
    pub(crate) fn native(self, first_aux: i32) -> i32 {
        match self {
            Self::Model(v) => i32::try_from(v).expect("checked model column"),
            Self::Aux(k) => first_aux + i32::try_from(k).expect("checked auxiliary column"),
        }
    }
}

/// `constant + sum(coeff * col)`.
#[derive(Clone, Debug, Default)]
pub(crate) struct Lin {
    pub terms: Vec<(Col, f64)>,
    pub constant: f64,
}

/// `lin + sum(coeff * row * col)`.
#[derive(Clone, Debug, Default)]
pub(crate) struct Quad {
    pub lin: Lin,
    pub terms: Vec<(Col, Col, f64)>,
}

/// A value that can stay on Gurobi's direct linear/quadratic fast path, or a
/// col containing a native nonlinear expression-tree result.
#[derive(Clone, Debug)]
pub(crate) enum LoweredExpr {
    Linear(Lin),
    Quadratic(Quad),
    Var(Col),
}

/// A definition generated while lowering one original nonlinear constraint.
/// IIS membership of any of these definitions is attributed to that original
/// constraint by the translation layer.
pub(crate) enum GeneratedConstraint {
    Linear(Constr),
    Quadratic(QConstr),
    General(GenConstr),
    Nonlinear(NLConstr),
}

/// A name `aux_{tag}_{n}` whose `n` is local to the recipe until flushed.
#[derive(Clone, Copy, Debug)]
struct AuxName {
    tag: &'static str,
    local: u32,
}

impl AuxName {
    /// The native name once the recipe's names start at `base`.
    fn native(self, base: u32) -> NativeAuxName {
        NativeAuxName { tag: self.tag, number: base.saturating_add(self.local) }
    }
}

/// A flushed auxiliary name, written straight into a name buffer.
#[derive(Clone, Copy, Debug)]
struct NativeAuxName {
    tag: &'static str,
    number: u32,
}

impl Name for NativeAuxName {
    fn write_to(&self, out: &mut String) {
        format_args!("aux_{}_{}", self.tag, self.number).write_to(out);
    }
}

#[derive(Debug)]
struct AuxColumn {
    name: AuxName,
    lb: f64,
    ub: f64,
}

/// Auxiliary definition, in emission order.
#[derive(Debug)]
enum Definition {
    /// `result == value`
    Linear {
        name: AuxName,
        result: Col,
        value: Lin,
    },
    /// `result == value`
    Quadratic {
        name: AuxName,
        result: Col,
        value: Quad,
    },
    Abs {
        name: AuxName,
        result: Col,
        argument: Col,
    },
    Extremum {
        name: AuxName,
        result: Col,
        arguments: Vec<Col>,
        is_min: bool,
    },
    /// `tree == 0`
    Nl {
        name: AuxName,
        tree: TreeBuilder,
    },
}

/// Auxiliary columns and definitions recorded while lowering one expression.
#[derive(Debug, Default)]
pub(crate) struct Recipe {
    aux: Vec<AuxColumn>,
    definitions: Vec<Definition>,
    /// Number of local name indices used.
    names: u32,
}

impl Recipe {
    #[cfg(test)]
    pub(crate) fn definitions(&self) -> usize {
        self.definitions.len()
    }
}

/// How a nonlinear root is represented.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RootForm {
    /// One expression tree, for a root used exactly once.
    Tree,
    /// An auxiliary column, which several rows can share.
    Column,
}

/// The value of a lowered root.
pub(crate) enum Root {
    Expr(LoweredExpr),
    Tree(TreeBuilder),
}

/// A lowered root together with the definitions it depends on.
pub(crate) struct Lowered {
    pub recipe: Recipe,
    pub value: Root,
}

/// A lowered objective `polynomial + tree`.
pub(crate) struct LoweredObjective {
    pub recipe: Recipe,
    pub polynomial: Quad,
    pub tree: Option<TreeBuilder>,
}

pub(crate) struct LoweringCtx {
    n_vars: usize,
    recipe: Recipe,
    quadratic_cache: FxHashMap<ExprId, Option<LoweredExpr>>,
    materialized: FxHashMap<ExprId, Col>,
    reference_counts: FxHashMap<ExprId, usize>,
    scratch: Scratch,
}

/// Traversal buffers (lowering many rows reuses their capacity).
#[derive(Debug, Default)]
struct Scratch {
    references: Vec<ExprId>,
    affine: FxHashMap<ExprId, Option<bool>>,
    probes: Vec<Probe>,
    region: Vec<(ExprId, bool)>,
    dependency_seen: FxHashSet<ExprId>,
    dependencies: Vec<(ExprId, bool, bool)>,
    tree: Vec<(ExprId, Option<usize>)>,
}

/// A pending step of [`try_quadratic`].
#[derive(Clone, Copy, Debug)]
enum Probe {
    Visit(ExprId),
    Next { parent: ExprId, position: usize },
}

impl LoweringCtx {
    pub(crate) fn new(n_vars: usize) -> Self {
        LoweringCtx {
            n_vars,
            recipe: Recipe::default(),
            quadratic_cache: FxHashMap::default(),
            materialized: FxHashMap::default(),
            reference_counts: FxHashMap::default(),
            scratch: Scratch::default(),
        }
    }

    /// Finish lowering, returning every definition recorded so far.
    #[cfg(test)]
    pub(crate) fn into_recipe(self) -> Recipe {
        self.recipe
    }

    fn next_name(&mut self, tag: &'static str) -> AuxName {
        let local = self.recipe.names;
        self.recipe.names = self.recipe.names.saturating_add(1);
        AuxName { tag, local }
    }

    fn new_aux(&mut self, tag: &'static str, lb: f64, ub: f64) -> Col {
        let name = self.next_name(tag);
        let index = u32::try_from(self.recipe.aux.len()).expect("auxiliary count overflow");
        self.recipe.aux.push(AuxColumn { name, lb, ub });
        Col::Aux(index)
    }

    fn variable(&self, v: VarId) -> Result<Col, SolverError> {
        if v.index() < self.n_vars {
            Ok(Col::Model(v.0))
        } else {
            Err(SolverError::Backend(format!("variable index {} is out of range", v.0)))
        }
    }
}

fn linear_from_var(v: Col) -> Lin {
    Lin { terms: vec![(v, 1.0)], constant: 0.0 }
}

fn linear_constant(c: f64) -> Lin {
    Lin { terms: Vec::new(), constant: c }
}

fn quad_from_linear(lin: Lin) -> Quad {
    Quad { lin, terms: Vec::new() }
}

fn add_linears(mut a: Lin, b: Lin) -> Lin {
    a.constant += b.constant;
    a.terms.extend(b.terms);
    a
}

fn add_quads(mut a: Quad, b: Quad) -> Quad {
    a.lin = add_linears(a.lin, b.lin);
    a.terms.extend(b.terms);
    a
}

/// Sum repeated columns and pairs and drop zero terms.
fn coalesce_quad(q: &mut Quad) {
    merge_terms(&mut q.lin.terms);
    q.terms.sort_by_key(|&(a, b, _)| (a, b));
    q.terms.dedup_by(|next, kept| {
        let same = (next.0, next.1) == (kept.0, kept.1);
        if same {
            kept.2 += next.2;
        }

        same
    });

    q.terms.retain(|&(_, _, c)| c != 0.0);
}

fn coalesce(value: &mut LoweredExpr) {
    match value {
        LoweredExpr::Linear(lin) => merge_terms(&mut lin.terms),
        LoweredExpr::Quadratic(q) => coalesce_quad(q),
        LoweredExpr::Var(_) => {}
    }
}

fn scale_linear(mut e: Lin, k: f64) -> Lin {
    e.constant *= k;
    for (_, c) in &mut e.terms {
        *c *= k;
    }
    e
}

fn scale_quad(mut e: Quad, k: f64) -> Quad {
    e.lin = scale_linear(e.lin, k);
    for (_, _, c) in &mut e.terms {
        *c *= k;
    }
    e
}

fn linear_is_constant(e: &Lin) -> bool {
    e.terms.is_empty()
}

fn multiply_linears(a: &Lin, b: &Lin) -> Quad {
    let mut q = Quad { lin: linear_constant(a.constant * b.constant), terms: Vec::new() };
    q.lin.terms.extend(a.terms.iter().map(|&(va, ca)| (va, ca * b.constant)));
    q.lin.terms.extend(b.terms.iter().map(|&(vb, cb)| (vb, a.constant * cb)));
    for &(va, ca) in &a.terms {
        for &(vb, cb) in &b.terms {
            q.terms.push((va, vb, ca * cb));
        }
    }
    coalesce_quad(&mut q);
    q
}

fn into_linexpr(l: LoweredExpr) -> Lin {
    match l {
        LoweredExpr::Linear(e) => e,
        LoweredExpr::Var(v) => linear_from_var(v),
        LoweredExpr::Quadratic(_) => panic!("internal: expected a linear expression"),
    }
}

fn try_add(a: LoweredExpr, b: LoweredExpr) -> LoweredExpr {
    use LoweredExpr::{Linear, Quadratic, Var};
    match (a, b) {
        (Linear(x), Linear(y)) => Linear(add_linears(x, y)),
        (Quadratic(x), Quadratic(y)) => Quadratic(add_quads(x, y)),
        (Quadratic(x), other) | (other, Quadratic(x)) => {
            Quadratic(add_quads(x, quad_from_linear(into_linexpr(other))))
        }
        (Var(v), Linear(y)) | (Linear(y), Var(v)) => Linear(add_linears(y, linear_from_var(v))),
        (Var(v), Var(w)) => Linear(add_linears(linear_from_var(v), linear_from_var(w))),
    }
}

fn try_scale(l: LoweredExpr, k: f64) -> LoweredExpr {
    match l {
        LoweredExpr::Linear(e) => LoweredExpr::Linear(scale_linear(e, k)),
        LoweredExpr::Quadratic(e) => LoweredExpr::Quadratic(scale_quad(e, k)),
        LoweredExpr::Var(v) => LoweredExpr::Linear(scale_linear(linear_from_var(v), k)),
    }
}

fn try_mul(values: Vec<LoweredExpr>) -> Option<LoweredExpr> {
    let mut acc = LoweredExpr::Linear(linear_constant(1.0));
    for value in values {
        acc = match (acc, value) {
            (LoweredExpr::Linear(a), LoweredExpr::Linear(b)) => {
                if linear_is_constant(&a) {
                    LoweredExpr::Linear(scale_linear(b, a.constant))
                } else if linear_is_constant(&b) {
                    LoweredExpr::Linear(scale_linear(a, b.constant))
                } else {
                    LoweredExpr::Quadratic(multiply_linears(&a, &b))
                }
            }
            (LoweredExpr::Quadratic(a), LoweredExpr::Linear(b)) => {
                if linear_is_constant(&b) {
                    LoweredExpr::Quadratic(scale_quad(a, b.constant))
                } else {
                    return None;
                }
            }
            (LoweredExpr::Linear(a), LoweredExpr::Quadratic(b)) => {
                if linear_is_constant(&a) {
                    LoweredExpr::Quadratic(scale_quad(b, a.constant))
                } else {
                    return None;
                }
            }
            (LoweredExpr::Quadratic(_), LoweredExpr::Quadratic(_)) => return None,
            (LoweredExpr::Var(_), _) | (_, LoweredExpr::Var(_)) => {
                unreachable!("quadratic probe normalizes variables")
            }
        };
    }
    Some(acc)
}

fn affine_terms(
    ctx: &LoweringCtx,
    coeffs: &[(VarId, f64)],
    constant: f64,
) -> Result<Lin, SolverError> {
    let terms = coeffs
        .iter()
        .map(|&(var, coeff)| Ok((ctx.variable(var)?, coeff)))
        .collect::<Result<_, SolverError>>()?;
    Ok(Lin { terms, constant })
}

/// Probe whether an expression is representable directly as linear or
/// quadratic.
fn try_quadratic(
    arena: &ExprArena,
    id: ExprId,
    ctx: &mut LoweringCtx,
) -> Result<Option<LoweredExpr>, SolverError> {
    if let Some(value) = ctx.quadratic_cache.get(&id) {
        return Ok(value.clone());
    }
    if let Some(terms) = extract_linear(arena, id) {
        let value = LoweredExpr::Linear(affine_terms(ctx, &terms.coeffs, terms.constant)?);
        ctx.quadratic_cache.insert(id, Some(value.clone()));
        return Ok(Some(value));
    }

    let mut scratch = Scratch {
        affine: std::mem::take(&mut ctx.scratch.affine),
        probes: std::mem::take(&mut ctx.scratch.probes),
        region: std::mem::take(&mut ctx.scratch.region),
        ..Scratch::default()
    };
    scratch.probes.clear();
    let probed = probe_quadratic(arena, id, ctx, &mut scratch);
    ctx.scratch.affine = scratch.affine;
    ctx.scratch.probes = scratch.probes;
    ctx.scratch.region = scratch.region;
    probed?;
    Ok(ctx.quadratic_cache[&id].clone())
}

/// Children probed before a node itself.
fn probe_children(arena: &ExprArena, id: ExprId) -> &[ExprId] {
    match arena.get(id) {
        ExprNode::Unary(UnaryOp::Neg, child) => std::slice::from_ref(child),
        ExprNode::Add(children) | ExprNode::Mul(children) => children.as_slice(),
        ExprNode::Pow(base, exp) if as_const(arena, *exp).is_some() => std::slice::from_ref(base),
        ExprNode::Div(num, den) if as_const(arena, *den).is_some() => std::slice::from_ref(num),
        _ => &[],
    }
}

/// Fill the quadratic cache for `id`.
fn probe_quadratic(
    arena: &ExprArena,
    id: ExprId,
    ctx: &mut LoweringCtx,
    scratch: &mut Scratch,
) -> Result<(), SolverError> {
    scratch.probes.push(Probe::Visit(id));
    while let Some(probe) = scratch.probes.pop() {
        let (current, position) = match probe {
            Probe::Next { parent, position } => {
                let child = probe_children(arena, parent)[position - 1];
                if ctx.quadratic_cache[&child].is_none() {
                    cache_quadratic_none(ctx, parent);
                    continue;
                }
                (parent, position)
            }
            Probe::Visit(current) => {
                if ctx.quadratic_cache.contains_key(&current) {
                    continue;
                }
                if current != id
                    && affine_region(arena, current, &mut scratch.affine, &mut scratch.region)
                        .is_some()
                    && let Some(terms) = extract_linear(arena, current)
                {
                    let value = affine_terms(ctx, &terms.coeffs, terms.constant)?;
                    ctx.quadratic_cache.insert(current, Some(LoweredExpr::Linear(value)));
                    continue;
                }
                if let ExprNode::Div(_, den) = arena.get(current)
                    && as_const(arena, *den) == Some(0.0)
                {
                    return Err(SolverError::Backend(
                        "division by zero: constant denominator is 0".into(),
                    ));
                }
                (current, 0)
            }
        };
        if let Some(&child) = probe_children(arena, current).get(position) {
            scratch.probes.push(Probe::Next { parent: current, position: position + 1 });
            scratch.probes.push(Probe::Visit(child));
        } else {
            probe_quadratic_node(arena, current, ctx)?;
        }
    }
    Ok(())
}

/// Return `Some(false)` if the region is constant, `Some(true)` if it is affine
/// and contains variables, or `None` if extraction cannot use an affine fast path.
/// Memoize results and inspect descendants only for operators supported by linear extraction.
#[expect(clippy::float_cmp, reason = "validated exponents are exact integers")]
fn affine_region(
    arena: &ExprArena,
    root: ExprId,
    cache: &mut FxHashMap<ExprId, Option<bool>>,
    pending: &mut Vec<(ExprId, bool)>,
) -> Option<bool> {
    if let Some(value) = cache.get(&root) {
        return *value;
    }
    pending.clear();
    pending.push((root, false));
    while let Some((id, finish)) = pending.pop() {
        if cache.contains_key(&id) {
            continue;
        }
        let value = match arena.get(id) {
            ExprNode::Const(_) | ExprNode::Param(_) => Some(false),
            ExprNode::Var(_) => Some(true),
            ExprNode::Linear { coeffs, .. } => Some(!coeffs.is_empty()),
            ExprNode::Add(children) | ExprNode::Mul(children) if !finish => {
                pending.push((id, true));
                pending.extend(children.iter().rev().map(|&child| (child, false)));
                continue;
            }
            ExprNode::Add(children) => children
                .iter()
                .try_fold(false, |vars, child| cache[child].map(|child_vars| vars || child_vars)),
            ExprNode::Mul(children) => {
                let mut vars = false;
                children
                    .iter()
                    .try_for_each(|child| match cache[child] {
                        Some(false) => Some(()),
                        Some(true) if !vars => {
                            vars = true;
                            Some(())
                        }
                        _ => None,
                    })
                    .map(|()| vars)
            }
            ExprNode::Unary(UnaryOp::Neg, child) if finish => cache[child],
            ExprNode::Unary(UnaryOp::Neg, child) => {
                pending.extend([(id, true), (*child, false)]);
                continue;
            }
            ExprNode::Pow(base, exponent) => {
                let ExprNode::Const(e) = arena.get(*exponent) else {
                    cache.insert(id, None);
                    continue;
                };
                if !e.is_finite() || *e < 0.0 || (*e - e.round()).abs() >= f64::EPSILON {
                    None
                } else if e.round() == 0.0 {
                    Some(false)
                } else if !finish {
                    pending.extend([(id, true), (*base, false)]);
                    continue;
                } else {
                    cache[base].filter(|vars| !vars || e.round() == 1.0)
                }
            }
            _ => None,
        };
        cache.insert(id, value);
    }
    cache[&root]
}

fn quadratic_child(ctx: &LoweringCtx, id: ExprId) -> Option<LoweredExpr> {
    ctx.quadratic_cache[&id].clone()
}

fn probe_quadratic_node(
    arena: &ExprArena,
    id: ExprId,
    ctx: &mut LoweringCtx,
) -> Result<Option<LoweredExpr>, SolverError> {
    let value = match arena.get(id) {
        ExprNode::Const(c) => LoweredExpr::Linear(linear_constant(*c)),
        ExprNode::Param(p) => LoweredExpr::Linear(linear_constant(arena.param_value(*p))),
        ExprNode::Var(v) => LoweredExpr::Linear(linear_from_var(ctx.variable(*v)?)),
        ExprNode::Linear { coeffs, constant } => {
            LoweredExpr::Linear(affine_terms(ctx, coeffs, *constant)?)
        }
        ExprNode::Quadratic(q) => {
            let lin = affine_terms(ctx, q.linear(), q.constant())?;
            let terms = q
                .quadratic()
                .iter()
                .map(|&(a, b, c)| Ok((ctx.variable(a)?, ctx.variable(b)?, c)))
                .collect::<Result<_, SolverError>>()?;
            LoweredExpr::Quadratic(Quad { lin, terms })
        }
        ExprNode::Unary(UnaryOp::Neg, inner) => {
            let Some(inner) = quadratic_child(ctx, *inner) else {
                return Ok(cache_quadratic_none(ctx, id));
            };
            try_scale(inner, -1.0)
        }
        ExprNode::Add(children) => {
            let mut acc = LoweredExpr::Linear(linear_constant(0.0));
            for child in children {
                let Some(value) = quadratic_child(ctx, *child) else {
                    return Ok(cache_quadratic_none(ctx, id));
                };
                acc = try_add(acc, value);
            }
            coalesce(&mut acc);
            acc
        }
        ExprNode::Mul(children) => {
            let mut values = Vec::with_capacity(children.len());
            for child in children {
                let Some(value) = quadratic_child(ctx, *child) else {
                    return Ok(cache_quadratic_none(ctx, id));
                };
                values.push(value);
            }
            let Some(value) = try_mul(values) else {
                return Ok(cache_quadratic_none(ctx, id));
            };
            value
        }
        ExprNode::Pow(base, exp) => {
            let Some(alpha) = as_const(arena, *exp) else {
                return Ok(cache_quadratic_none(ctx, id));
            };
            let Some(base) = quadratic_child(ctx, *base) else {
                return Ok(cache_quadratic_none(ctx, id));
            };
            if alpha == 0.0 {
                LoweredExpr::Linear(linear_constant(1.0))
            } else if (alpha - 1.0).abs() < f64::EPSILON {
                base
            } else if (alpha - 2.0).abs() < f64::EPSILON {
                let LoweredExpr::Linear(base) = base else {
                    return Ok(cache_quadratic_none(ctx, id));
                };
                LoweredExpr::Quadratic(multiply_linears(&base, &base))
            } else {
                return Ok(cache_quadratic_none(ctx, id));
            }
        }
        ExprNode::Div(num, den) => {
            let Some(den) = as_const(arena, *den) else {
                return Ok(cache_quadratic_none(ctx, id));
            };
            if den == 0.0 {
                return Err(SolverError::Backend(
                    "division by zero: constant denominator is 0".into(),
                ));
            }
            let Some(num) = quadratic_child(ctx, *num) else {
                return Ok(cache_quadratic_none(ctx, id));
            };
            try_scale(num, 1.0 / den)
        }
        ExprNode::Unary(_, _)
        | ExprNode::Atan2(_, _)
        | ExprNode::Binary(_, _, _)
        | ExprNode::Min(_)
        | ExprNode::Max(_) => {
            return Ok(cache_quadratic_none(ctx, id));
        }
    };
    ctx.quadratic_cache.insert(id, Some(value.clone()));
    Ok(Some(value))
}

fn cache_quadratic_none(ctx: &mut LoweringCtx, id: ExprId) -> Option<LoweredExpr> {
    ctx.quadratic_cache.insert(id, None);
    None
}

fn for_each_child(node: &ExprNode, f: &mut impl FnMut(ExprId)) {
    match node {
        ExprNode::Add(children)
        | ExprNode::Mul(children)
        | ExprNode::Min(children)
        | ExprNode::Max(children) => {
            for child in children {
                f(*child);
            }
        }
        ExprNode::Unary(_, inner) => f(*inner),
        ExprNode::Pow(base, exp)
        | ExprNode::Div(base, exp)
        | ExprNode::Atan2(base, exp)
        | ExprNode::Binary(_, base, exp) => {
            f(*base);
            f(*exp);
        }
        ExprNode::Const(_)
        | ExprNode::Param(_)
        | ExprNode::Var(_)
        | ExprNode::Linear { .. }
        | ExprNode::Quadratic(_) => {}
    }
}

/// How many operands across the subtrees of `roots` refer to each node, counting
/// each root once more.
fn reference_counts(
    arena: &ExprArena,
    roots: &[ExprId],
    scratch: &mut Scratch,
    counts: &mut FxHashMap<ExprId, usize>,
) {
    let stack = &mut scratch.references;
    stack.clear();
    counts.clear();
    for &root in roots {
        let count = counts.entry(root).or_insert(0);
        *count += 1;
        if *count == 1 {
            stack.push(root);
        }
    }

    while let Some(id) = stack.pop() {
        for_each_child(arena.get(id), &mut |child| {
            let count = counts.entry(child).or_insert(0);
            *count += 1;
            if *count == 1 {
                stack.push(child);
            }
        });
    }
}

#[derive(Debug)]
pub(crate) struct TreeBuilder {
    opcode: Vec<i32>,
    data: Vec<f64>,
    parent: Vec<i32>,
    columns: Vec<(usize, Col)>,
    materializing: Option<ExprId>,
}

impl TreeBuilder {
    fn new(materializing: Option<ExprId>) -> Self {
        Self {
            opcode: Vec::new(),
            data: Vec::new(),
            parent: Vec::new(),
            columns: Vec::new(),
            materializing,
        }
    }

    /// Push a `Variable` node whose native index is filled in when flushed.
    fn push_col(&mut self, col: Col, parent: Option<usize>) -> Result<usize, SolverError> {
        let index = self.push(Opcode::Variable, 0.0, parent)?;
        self.columns.push((index, col));
        Ok(index)
    }

    fn push(
        &mut self,
        opcode: Opcode,
        data: f64,
        parent: Option<usize>,
    ) -> Result<usize, SolverError> {
        let index = self.opcode.len();
        let parent = parent.map_or(Ok(-1), i32::try_from).map_err(|_| {
            SolverError::Backend("nonlinear expression tree parent index exceeds i32".into())
        })?;
        self.opcode.push(opcode as i32);
        self.data.push(data);
        self.parent.push(parent);
        Ok(index)
    }

    /// The n-ary `opcode` node to put operands of `parent` under, which is
    /// `parent` itself when it already applies `opcode`.
    fn push_nary(&mut self, opcode: Opcode, parent: Option<usize>) -> Result<usize, SolverError> {
        match parent {
            Some(index) if self.opcode[index] == opcode as i32 => Ok(index),
            _ => self.push(opcode, 0.0, parent),
        }
    }

    /// Fill in the native index of every `Variable` node.
    pub(crate) fn into_native(mut self, column: impl Fn(Col) -> i32) -> NativeTree {
        for (position, col) in self.columns {
            self.data[position] = f64::from(column(col));
        }
        NativeTree { opcode: self.opcode, data: self.data, parent: self.parent }
    }
}

fn as_const(arena: &ExprArena, id: ExprId) -> Option<f64> {
    match arena.get(id) {
        ExprNode::Const(c) => Some(*c),
        ExprNode::Param(p) => Some(arena.param_value(*p)),
        _ => None,
    }
}

/// Apply the n-ary `opcode` to `ids`, scheduling them in reverse for preorder
/// traversal.
fn append_operands(
    ids: &[ExprId],
    opcode: Opcode,
    identity: f64,
    parent: Option<usize>,
    tree: &mut TreeBuilder,
    pending: &mut Vec<(ExprId, Option<usize>)>,
) -> Result<(), SolverError> {
    match ids {
        [] => {
            tree.push(Opcode::Constant, identity, parent)?;
        }
        [id] => pending.push((*id, parent)),
        _ => {
            let operator = tree.push_nary(opcode, parent)?;
            pending.extend(ids.iter().rev().map(|&id| (id, Some(operator))));
        }
    }
    Ok(())
}

/// Push `coefficient * factors`, leaving out a coefficient of one.
#[expect(clippy::float_cmp, reason = "only an exact one can be left out")]
fn append_term(
    ctx: &LoweringCtx,
    coefficient: f64,
    factors: &[VarId],
    parent: Option<usize>,
    tree: &mut TreeBuilder,
) -> Result<(), SolverError> {
    let scaled = coefficient != 1.0;
    let parent = if factors.len() + usize::from(scaled) > 1 {
        Some(tree.push_nary(Opcode::Multiply, parent)?)
    } else {
        parent
    };

    if scaled {
        tree.push(Opcode::Constant, coefficient, parent)?;
    }

    for &variable in factors {
        tree.push_col(ctx.variable(variable)?, parent)?;
    }

    Ok(())
}

/// Push `constant + sum(c * x) + sum(c * x * y)` as one n-ary sum.
fn append_polynomial(
    ctx: &LoweringCtx,
    constant: f64,
    linear: &[(VarId, f64)],
    quadratic: &[(VarId, VarId, f64)],
    parent: Option<usize>,
    tree: &mut TreeBuilder,
) -> Result<(), SolverError> {
    let terms = linear.len() + quadratic.len();
    let has_constant = constant != 0.0 || terms == 0;
    let parent = if terms + usize::from(has_constant) > 1 {
        Some(tree.push_nary(Opcode::Plus, parent)?)
    } else {
        parent
    };

    if has_constant {
        tree.push(Opcode::Constant, constant, parent)?;
    }

    for &(a, b, coefficient) in quadratic {
        append_term(ctx, coefficient, &[a, b], parent, tree)?;
    }

    for &(variable, coefficient) in linear {
        append_term(ctx, coefficient, &[variable], parent, tree)?;
    }

    Ok(())
}

fn materialize_lowered(ctx: &mut LoweringCtx, value: LoweredExpr) -> Col {
    match value {
        LoweredExpr::Var(v) => v,
        LoweredExpr::Linear(value) => {
            let result = ctx.new_aux("affine", f64::NEG_INFINITY, f64::INFINITY);
            let name = ctx.next_name("affine_eq");
            ctx.recipe.definitions.push(Definition::Linear { name, result, value });
            result
        }
        LoweredExpr::Quadratic(value) => {
            let result = ctx.new_aux("quadratic", f64::NEG_INFINITY, f64::INFINITY);
            let name = ctx.next_name("quadratic_eq");
            ctx.recipe.definitions.push(Definition::Quadratic { name, result, value });
            result
        }
    }
}

fn materialize_abs(ctx: &mut LoweringCtx, inner: ExprId) -> Result<Col, SolverError> {
    let argument = materialized_argument(ctx, inner)?;
    let result = ctx.new_aux("abs", 0.0, f64::INFINITY);
    let name = ctx.next_name("abs_def");
    ctx.recipe.definitions.push(Definition::Abs { name, result, argument });
    Ok(result)
}

/// Check every node reachable from `roots` in one pass.
pub(crate) fn validate_supported(
    arena: &ExprArena,
    roots: impl IntoIterator<Item = ExprId>,
) -> Result<(), SolverError> {
    let mut seen = vec![false; arena.len()];
    let mut stack: Vec<_> = roots.into_iter().collect();
    while let Some(id) = stack.pop() {
        if std::mem::replace(&mut seen[id.index()], true) {
            continue;
        }
        check_node(arena, id, &mut stack)?;
    }
    Ok(())
}

/// Operator checks for many bodies, one at a time, sharing what was checked.
#[derive(Debug, Default)]
pub(crate) struct OperatorValidator {
    seen: FxHashSet<ExprId>,
    stack: Vec<ExprId>,
}

impl OperatorValidator {
    pub(crate) fn validate(&mut self, arena: &ExprArena, root: ExprId) -> Result<(), SolverError> {
        self.stack.clear();
        self.stack.push(root);
        while let Some(id) = self.stack.pop() {
            if !self.seen.insert(id) {
                continue;
            }
            check_node(arena, id, &mut self.stack)?;
        }
        Ok(())
    }
}

fn check_signpow_exponent(arena: &ExprArena, exponent: ExprId) -> Result<(), SolverError> {
    if as_const(arena, exponent).is_some_and(|p| p >= 1.0 && p.is_finite()) {
        Ok(())
    } else {
        Err(SolverError::Backend("Gurobi signpower requires a constant exponent >= 1".into()))
    }
}

/// Reject an unsupported operator or constant zero denominator at `id`, then
/// queue its children.
fn check_node(arena: &ExprArena, id: ExprId, stack: &mut Vec<ExprId>) -> Result<(), SolverError> {
    match arena.get(id) {
        ExprNode::Unary(op, child) => {
            if !crate::supports_operator(oximo_solver::ExpressionOperator::Unary(*op)) {
                return Err(SolverError::UnsupportedNonlinearOperator {
                    backend: "Gurobi",
                    operator: op.name(),
                });
            }
            stack.push(*child);
        }
        ExprNode::Add(children)
        | ExprNode::Mul(children)
        | ExprNode::Min(children)
        | ExprNode::Max(children) => stack.extend(children.iter().copied()),
        ExprNode::Div(a, b) => {
            if as_const(arena, *b) == Some(0.0) {
                return Err(SolverError::Backend(
                    "division by zero: constant denominator is 0".into(),
                ));
            }
            stack.push(*a);
            stack.push(*b);
        }
        ExprNode::Pow(a, b) => {
            stack.push(*a);
            stack.push(*b);
        }
        ExprNode::Atan2(_, _) => {
            return Err(SolverError::UnsupportedNonlinearOperator {
                backend: "Gurobi",
                operator: "atan2",
            });
        }
        ExprNode::Binary(op, a, b) => {
            if !crate::supports_operator(oximo_solver::ExpressionOperator::Binary(*op)) {
                return Err(SolverError::UnsupportedNonlinearOperator {
                    backend: "Gurobi",
                    operator: op.name(),
                });
            }
            if *op == BinaryOp::SignPow {
                check_signpow_exponent(arena, *b)?;
            }
            stack.push(*a);
            stack.push(*b);
        }
        ExprNode::Const(_)
        | ExprNode::Var(_)
        | ExprNode::Param(_)
        | ExprNode::Linear { .. }
        | ExprNode::Quadratic(_) => {}
    }
    Ok(())
}

fn materialize_extrema(
    ctx: &mut LoweringCtx,
    children: &[ExprId],
    is_min: bool,
) -> Result<Col, SolverError> {
    let mut arguments = Vec::with_capacity(children.len());
    for child in children {
        let argument = materialized_argument(ctx, *child)?;
        arguments.push(argument);
    }
    let (tag, definition) = if is_min { ("min", "min_def") } else { ("max", "max_def") };
    let result = ctx.new_aux(tag, f64::NEG_INFINITY, f64::INFINITY);
    let name = ctx.next_name(definition);
    ctx.recipe.definitions.push(Definition::Extremum { name, result, arguments, is_min });
    Ok(result)
}

fn materialized_argument(ctx: &LoweringCtx, id: ExprId) -> Result<Col, SolverError> {
    ctx.materialized.get(&id).copied().ok_or_else(|| {
        SolverError::Backend("internal: nonlinear argument was not materialized".into())
    })
}

fn materialize_shared(
    ctx: &mut LoweringCtx,
    arena: &ExprArena,
    id: ExprId,
) -> Result<Col, SolverError> {
    if let Some(&result) = ctx.materialized.get(&id) {
        return Ok(result);
    }
    let result = if let Some(value) = try_quadratic(arena, id, ctx)? {
        materialize_lowered(ctx, value)
    } else {
        match arena.get(id) {
            ExprNode::Unary(UnaryOp::Abs, inner) => materialize_abs(ctx, *inner)?,
            ExprNode::Min(children) => materialize_extrema(ctx, children, true)?,
            ExprNode::Max(children) => materialize_extrema(ctx, children, false)?,
            _ => native_expr(ctx, arena, id)?,
        }
    };
    ctx.materialized.insert(id, result);
    Ok(result)
}

fn append_tree(
    ctx: &mut LoweringCtx,
    arena: &ExprArena,
    id: ExprId,
    parent: Option<usize>,
    tree: &mut TreeBuilder,
) -> Result<(), SolverError> {
    let mut pending = std::mem::take(&mut ctx.scratch.tree);
    pending.clear();
    pending.push((id, parent));
    let appended = append_pending(ctx, arena, tree, &mut pending);
    ctx.scratch.tree = pending;
    appended
}

#[expect(clippy::too_many_lines)]
fn append_pending(
    ctx: &mut LoweringCtx,
    arena: &ExprArena,
    tree: &mut TreeBuilder,
    pending: &mut Vec<(ExprId, Option<usize>)>,
) -> Result<(), SolverError> {
    while let Some((id, parent)) = pending.pop() {
        if tree.materializing != Some(id)
            && let Some(&result) = ctx.materialized.get(&id)
        {
            tree.push_col(result, parent)?;
            continue;
        }
        match arena.get(id) {
            ExprNode::Const(c) => {
                tree.push(Opcode::Constant, *c, parent)?;
            }
            ExprNode::Param(p) => {
                tree.push(Opcode::Constant, arena.param_value(*p), parent)?;
            }
            ExprNode::Var(v) => {
                tree.push_col(ctx.variable(*v)?, parent)?;
            }
            ExprNode::Linear { coeffs, constant } => {
                append_polynomial(ctx, *constant, coeffs, &[], parent, tree)?;
            }
            ExprNode::Quadratic(q) => {
                append_polynomial(ctx, q.constant(), q.linear(), q.quadratic(), parent, tree)?;
            }
            ExprNode::Unary(UnaryOp::Neg, inner) => {
                let op = tree.push(Opcode::Uminus, 0.0, parent)?;
                pending.push((*inner, Some(op)));
            }
            ExprNode::Add(children) => {
                append_operands(children, Opcode::Plus, 0.0, parent, tree, pending)?;
            }
            ExprNode::Mul(children) => {
                append_operands(children, Opcode::Multiply, 1.0, parent, tree, pending)?;
            }
            ExprNode::Pow(base, exp) => {
                let op = tree.push(Opcode::Pow, 0.0, parent)?;
                pending.push((*exp, Some(op)));
                pending.push((*base, Some(op)));
            }
            ExprNode::Div(num, den) => {
                if let Some(0.0) = as_const(arena, *den) {
                    return Err(SolverError::Backend(
                        "division by zero: constant denominator is 0".into(),
                    ));
                }
                let op = tree.push(Opcode::Divide, 0.0, parent)?;
                pending.push((*den, Some(op)));
                pending.push((*num, Some(op)));
            }
            ExprNode::Unary(op, inner)
                if matches!(
                    op,
                    UnaryOp::Sqrt
                        | UnaryOp::Sin
                        | UnaryOp::Cos
                        | UnaryOp::Tan
                        | UnaryOp::Exp
                        | UnaryOp::Log
                        | UnaryOp::Log2
                        | UnaryOp::Log10
                        | UnaryOp::Tanh
                ) =>
            {
                let opcode = match op {
                    UnaryOp::Sqrt => Opcode::Sqrt,
                    UnaryOp::Sin => Opcode::Sin,
                    UnaryOp::Cos => Opcode::Cos,
                    UnaryOp::Tan => Opcode::Tan,
                    UnaryOp::Exp => Opcode::Exp,
                    UnaryOp::Log => Opcode::Log,
                    UnaryOp::Log2 => Opcode::Log2,
                    UnaryOp::Log10 => Opcode::Log10,
                    UnaryOp::Tanh => Opcode::Tanh,
                    _ => unreachable!(),
                };
                let op = tree.push(opcode, 0.0, parent)?;
                pending.push((*inner, Some(op)));
            }
            ExprNode::Unary(UnaryOp::Exp2, inner) => {
                let op = tree.push(Opcode::Pow, 0.0, parent)?;
                tree.push(Opcode::Constant, 2.0, Some(op))?;
                pending.push((*inner, Some(op)));
            }
            ExprNode::Unary(UnaryOp::Abs, inner) => {
                let result = materialize_abs(ctx, *inner)?;
                tree.push_col(result, parent)?;
            }
            ExprNode::Min(children) | ExprNode::Max(children) => {
                let result =
                    materialize_extrema(ctx, children, matches!(arena.get(id), ExprNode::Min(_)))?;
                tree.push_col(result, parent)?;
            }
            ExprNode::Unary(op, _) => {
                return Err(SolverError::UnsupportedNonlinearOperator {
                    backend: "Gurobi",
                    operator: op.name(),
                });
            }
            ExprNode::Binary(BinaryOp::SignPow, base, exp) => {
                check_signpow_exponent(arena, *exp)?;
                let op = tree.push(Opcode::SignPow, 0.0, parent)?;
                pending.push((*exp, Some(op)));
                pending.push((*base, Some(op)));
            }
            ExprNode::Binary(op, _, _) => {
                return Err(SolverError::UnsupportedNonlinearOperator {
                    backend: "Gurobi",
                    operator: op.name(),
                });
            }
            ExprNode::Atan2(_, _) => {
                return Err(SolverError::UnsupportedNonlinearOperator {
                    backend: "Gurobi",
                    operator: "atan2",
                });
            }
        }
    }
    Ok(())
}

/// Define a column by `f(x) - column == 0`.
fn native_expr(ctx: &mut LoweringCtx, arena: &ExprArena, id: ExprId) -> Result<Col, SolverError> {
    let result = ctx.new_aux("nl", f64::NEG_INFINITY, f64::INFINITY);
    let mut tree = TreeBuilder::new(Some(id));
    let minus = tree.push(Opcode::Minus, 0.0, None)?;
    append_tree(ctx, arena, id, Some(minus), &mut tree)?;
    tree.push_col(result, Some(minus))?;
    let name = ctx.next_name("nl_def");
    ctx.recipe.definitions.push(Definition::Nl { name, tree });
    ctx.materialized.insert(id, result);
    Ok(result)
}

/// Schedule auxiliary definitions before emitting trees that reference them.
fn materialize_dependencies(
    ctx: &mut LoweringCtx,
    arena: &ExprArena,
    roots: &[ExprId],
    root_required: bool,
) -> Result<(), SolverError> {
    let mut seen = std::mem::take(&mut ctx.scratch.dependency_seen);
    let mut pending = std::mem::take(&mut ctx.scratch.dependencies);
    seen.clear();
    pending.clear();
    let visited = visit_dependencies(ctx, arena, roots, root_required, &mut seen, &mut pending);
    ctx.scratch.dependency_seen = seen;
    ctx.scratch.dependencies = pending;
    visited
}

fn visit_dependencies(
    ctx: &mut LoweringCtx,
    arena: &ExprArena,
    roots: &[ExprId],
    root_required: bool,
    seen: &mut FxHashSet<ExprId>,
    pending: &mut Vec<(ExprId, bool, bool)>,
) -> Result<(), SolverError> {
    pending.extend(roots.iter().rev().map(|&root| (root, root_required, false)));
    while let Some((id, required, finish)) = pending.pop() {
        if finish {
            materialize_shared(ctx, arena, id)?;
            continue;
        }
        if ctx.materialized.contains_key(&id) {
            continue;
        }
        let node = arena.get(id);
        let general =
            matches!(node, ExprNode::Unary(UnaryOp::Abs, _) | ExprNode::Min(_) | ExprNode::Max(_));
        let leaf = matches!(node, ExprNode::Const(_) | ExprNode::Param(_) | ExprNode::Var(_));
        let shared = ctx.reference_counts.get(&id).is_some_and(|&count| count > 1) && !leaf;
        let required = required || general || shared;
        // An earlier inline visit does not satisfy a later abs/min/max argument.
        if !seen.insert(id) && !required {
            continue;
        }
        if required {
            if let Some(value) = try_quadratic(arena, id, ctx)? {
                let result = materialize_lowered(ctx, value);
                ctx.materialized.insert(id, result);
                continue;
            }
            pending.push((id, true, true));
        }
        // Abs/min/max require variable arguments even for unshared polynomial
        // children. Other operators inline unshared children in their tree.
        for_each_child(node, &mut |child| pending.push((child, general, false)));
    }
    Ok(())
}

/// Lower `id` to a polynomial or, when it is not one, to a column.
pub(crate) fn lower(
    arena: &ExprArena,
    id: ExprId,
    ctx: &mut LoweringCtx,
) -> Result<LoweredExpr, SolverError> {
    if let Some(value) = try_quadratic(arena, id, ctx)? {
        return Ok(value);
    }
    reference_counts(arena, &[id], &mut ctx.scratch, &mut ctx.reference_counts);
    materialize_dependencies(ctx, arena, &[id], true)?;
    Ok(LoweredExpr::Var(materialized_argument(ctx, id)?))
}

/// Lower `id` to a polynomial or, when it is not one, to an expression tree.
fn lower_native(arena: &ExprArena, id: ExprId, ctx: &mut LoweringCtx) -> Result<Root, SolverError> {
    if let Some(value) = try_quadratic(arena, id, ctx)? {
        return Ok(Root::Expr(value));
    }

    reference_counts(arena, &[id], &mut ctx.scratch, &mut ctx.reference_counts);
    materialize_dependencies(ctx, arena, &[id], false)?;
    if let Some(&column) = ctx.materialized.get(&id) {
        return Ok(Root::Expr(LoweredExpr::Var(column)));
    }

    let mut tree = TreeBuilder::new(None);
    append_tree(ctx, arena, id, None, &mut tree)?;

    Ok(Root::Tree(tree))
}

impl LoweringCtx {
    /// Lower `root` into a recipe without touching the native model. The
    /// context's caches are cleared, keeping their capacity for the next root.
    pub(crate) fn lower_root(
        &mut self,
        arena: &ExprArena,
        root: ExprId,
        form: RootForm,
    ) -> Result<Lowered, SolverError> {
        self.quadratic_cache.clear();
        self.materialized.clear();
        self.reference_counts.clear();
        self.scratch.affine.clear();
        let value = match form {
            RootForm::Column => lower(arena, root, self).map(Root::Expr),
            RootForm::Tree => lower_native(arena, root, self),
        };
        let recipe = std::mem::take(&mut self.recipe);
        Ok(Lowered { recipe, value: value? })
    }
}

/// One term `+id` or, when `negated`, `-id` of an objective.
#[derive(Clone, Copy, Debug)]
struct Addend {
    id: ExprId,
    negated: bool,
}

/// Split an objective into the polynomial terms of its sum and the other terms.
fn split_objective(
    arena: &ExprArena,
    root: ExprId,
    ctx: &mut LoweringCtx,
) -> Result<(Quad, Vec<Addend>), SolverError> {
    if let Some(value) = try_quadratic(arena, root, ctx)? {
        let mut polynomial = Quad::default();
        add_signed(&mut polynomial, value, false);
        return Ok((polynomial, Vec::new()));
    }

    reference_counts(arena, &[root], &mut ctx.scratch, &mut ctx.reference_counts);
    let mut polynomial = Quad::default();
    let mut nonlinear = Vec::new();
    let mut pending = vec![Addend { id: root, negated: false }];
    while let Some(addend) = pending.pop() {
        let Addend { id, negated } = addend;
        let shared = ctx.reference_counts[&id] > 1;
        match arena.get(id) {
            ExprNode::Add(children) if !shared => {
                pending.extend(children.iter().rev().map(|&id| Addend { id, negated }));
            }
            ExprNode::Unary(UnaryOp::Neg, inner) if !shared => {
                pending.push(Addend { id: *inner, negated: !negated });
            }
            _ => match try_quadratic(arena, id, ctx)? {
                Some(value) => add_signed(&mut polynomial, value, negated),
                None => nonlinear.push(addend),
            },
        }
    }

    Ok((polynomial, nonlinear))
}

/// Add `value` or, when `negated`, `-value` to `total`.
fn add_signed(total: &mut Quad, value: LoweredExpr, negated: bool) {
    let value = if negated { try_scale(value, -1.0) } else { value };
    let lin = match value {
        LoweredExpr::Quadratic(quad) => {
            total.terms.extend(quad.terms);
            quad.lin
        }
        other => into_linexpr(other),
    };
    total.lin.constant += lin.constant;
    total.lin.terms.extend(lin.terms);
}

/// Lower an objective to `polynomial + tree`.
pub(crate) fn lower_objective(
    arena: &ExprArena,
    root: ExprId,
    n_vars: usize,
) -> Result<LoweredObjective, SolverError> {
    let mut ctx = LoweringCtx::new(n_vars);
    let (mut polynomial, mut nonlinear) = split_objective(arena, root, &mut ctx)?;
    if nonlinear.is_empty() {
        return Ok(LoweredObjective { recipe: ctx.recipe, polynomial, tree: None });
    }

    let roots: Vec<_> = nonlinear.iter().map(|addend| addend.id).collect();
    reference_counts(arena, &roots, &mut ctx.scratch, &mut ctx.reference_counts);
    materialize_dependencies(&mut ctx, arena, &roots, false)?;
    nonlinear.retain(|&Addend { id, negated }| {
        let column = ctx.materialized.get(&id);
        if let Some(&column) = column {
            add_signed(&mut polynomial, LoweredExpr::Var(column), negated);
        }
        column.is_none()
    });

    let tree = if nonlinear.is_empty() {
        None
    } else {
        let mut tree = TreeBuilder::new(None);
        let sum =
            if nonlinear.len() > 1 { Some(tree.push(Opcode::Plus, 0.0, None)?) } else { None };
        for Addend { id, negated } in nonlinear {
            let parent = if negated { Some(tree.push(Opcode::Uminus, 0.0, sum)?) } else { sum };
            append_tree(&mut ctx, arena, id, parent, &mut tree)?;
        }
        Some(tree)
    };

    Ok(LoweredObjective { recipe: ctx.recipe, polynomial, tree })
}

/// The comparison rows a lowered constraint body takes part in.
#[derive(Clone, Copy)]
pub(crate) struct RowSpec<'a> {
    pub name: &'a str,
    pub single: Option<(Sense, f64)>,
    pub lower: f64,
    pub upper: f64,
}

impl RowSpec<'_> {
    /// A tree when the body appears in exactly one native row.
    pub(crate) fn root_form(&self) -> RootForm {
        let once = match self.single {
            Some((_, rhs)) => rhs.is_finite(),
            None => self.lower.is_finite() != self.upper.is_finite(),
        };
        if once { RootForm::Tree } else { RootForm::Column }
    }

    /// Visit native rows `(name, sense, rhs)`, skipping infinite sides. A
    /// single row keeps the constraint name; two-sided rows are suffixed `_{i}`.
    pub(crate) fn each_row<E>(
        &self,
        mut f: impl FnMut(RowName<'_>, Sense, f64) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<SolverError>,
    {
        let sides = match self.single {
            Some(pair) => [Some(pair), None],
            None => [Some((Sense::Ge, self.lower)), Some((Sense::Le, self.upper))],
        };
        for (i, (sense, rhs)) in
            sides.into_iter().flatten().filter(|(_, rhs)| rhs.is_finite()).enumerate()
        {
            let side = (i > 0 || self.single.is_none()).then_some(i);
            f(RowName { name: self.name, side }, sense, rhs)?;
        }
        Ok(())
    }
}

/// The native name of one comparison row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowName<'a> {
    name: &'a str,
    side: Option<usize>,
}

impl Name for RowName<'_> {
    fn write_to(&self, out: &mut String) {
        self.name.write_to(out);
        if let Some(side) = self.side {
            format_args!("_{side}").write_to(out);
        }
    }
}

/// Native handles created for one lowered expression.
pub(crate) struct Flushed {
    /// Comparison rows from the [`RowSpec`], in its row order.
    pub rows: Vec<GurobiRow>,
    pub generated: Vec<GeneratedConstraint>,
    /// Auxiliary columns, indexed by [`Col::Aux`].
    pub variables: Vec<Var>,
}

/// How many native rows of each kind one item contributed to a chunk.
#[derive(Clone, Copy, Default)]
struct RowCounts {
    /// Linear definitions followed by linear comparison rows.
    linear: usize,
    linear_definitions: usize,
    /// Quadratic definitions followed by quadratic comparison rows.
    quadratic: usize,
    quadratic_definitions: usize,
    general: usize,
    nonlinear: usize,
    nonlinear_definitions: usize,
}

/// Native buffers for a run of consecutive items.
#[derive(Default)]
struct NativeChunk {
    linear: LinearRows,
    quadratic: QuadRows,
    general: Vec<GeneralRow>,
    nonlinear: Vec<NlRow>,
    counts: Vec<RowCounts>,
}

impl Batch for NativeChunk {
    fn append(&mut self, other: Self) -> Result<(), SolverError> {
        self.linear.append(other.linear)?;
        self.quadratic.append(other.quadratic)?;
        self.general.extend(other.general);
        self.nonlinear.extend(other.nonlinear);
        self.counts.extend(other.counts);
        Ok(())
    }
}

/// Remap one lowered item to native indices and append its rows to `chunk`.
fn push_native(
    chunk: &mut NativeChunk,
    lowered: &mut Lowered,
    spec: Option<RowSpec<'_>>,
    name_base: u32,
    aux_base: i32,
) -> Result<(), SolverError> {
    // `flush` checked that every model and auxiliary column fits in i32.
    let column = |col: Col| col.native(aux_base);

    let (linear_start, quadratic_start) = (chunk.linear.len(), chunk.quadratic.len());
    let (general_start, nonlinear_start) = (chunk.general.len(), chunk.nonlinear.len());
    for definition in std::mem::take(&mut lowered.recipe.definitions) {
        match definition {
            Definition::Linear { name, result, value } => {
                let terms = value.terms.iter().map(|&(col, c)| (column(col), -c));
                chunk.linear.push(
                    name.native(name_base),
                    terms.chain(std::iter::once((column(result), 1.0))),
                    ConstrSense::Equal,
                    value.constant,
                )?;
            }
            Definition::Quadratic { name, result, value } => {
                let terms = value.lin.terms.iter().map(|&(col, c)| (column(col), -c));
                chunk.quadratic.push(
                    name.native(name_base),
                    terms.chain(std::iter::once((column(result), 1.0))),
                    value.terms.iter().map(|&(a, b, c)| (column(a), column(b), -c)),
                    ConstrSense::Equal,
                    value.lin.constant,
                )?;
            }
            Definition::Abs { name, result, argument } => chunk.general.push(GeneralRow::Abs {
                name: cname_of(name.native(name_base))?,
                result: column(result),
                argument: column(argument),
            }),
            Definition::Extremum { name, result, arguments, is_min } => {
                chunk.general.push(GeneralRow::Extremum {
                    name: cname_of(name.native(name_base))?,
                    result: column(result),
                    arguments: arguments.into_iter().map(column).collect(),
                    is_min,
                });
            }
            Definition::Nl { name, tree } => chunk.nonlinear.push(NlRow {
                name: cname_of(name.native(name_base))?,
                tree: tree.into_native(column),
                sense: ConstrSense::Equal,
                rhs: 0.0,
            }),
        }
    }
    let linear_definitions = chunk.linear.len() - linear_start;
    let quadratic_definitions = chunk.quadratic.len() - quadratic_start;
    let nonlinear_definitions = chunk.nonlinear.len() - nonlinear_start;

    if let Some(spec) = spec {
        spec.each_row(|name, sense, rhs| {
            let sense = native_sense(sense);
            let value = match &mut lowered.value {
                Root::Expr(value) => value,
                Root::Tree(tree) => {
                    debug_assert!(spec.root_form() == RootForm::Tree, "a tree is used by one row");
                    let tree = std::mem::replace(tree, TreeBuilder::new(None));
                    chunk.nonlinear.push(NlRow {
                        name: cname_of(name)?,
                        tree: tree.into_native(column),
                        sense,
                        rhs,
                    });
                    return Ok(());
                }
            };
            match value {
                LoweredExpr::Linear(e) => {
                    let terms = e.terms.iter().map(|&(col, c)| (column(col), c));
                    chunk.linear.push(name, terms, sense, rhs - e.constant)?;
                }
                LoweredExpr::Var(v) => chunk.linear.push(name, [(column(*v), 1.0)], sense, rhs)?,
                LoweredExpr::Quadratic(q) => chunk.quadratic.push(
                    name,
                    q.lin.terms.iter().map(|&(col, c)| (column(col), c)),
                    q.terms.iter().map(|&(a, b, c)| (column(a), column(b), c)),
                    sense,
                    rhs - q.lin.constant,
                )?,
            }
            Ok::<(), SolverError>(())
        })?;
    }
    chunk.counts.push(RowCounts {
        linear: chunk.linear.len() - linear_start,
        linear_definitions,
        quadratic: chunk.quadratic.len() - quadratic_start,
        quadratic_definitions,
        general: chunk.general.len() - general_start,
        nonlinear: chunk.nonlinear.len() - nonlinear_start,
        nonlinear_definitions,
    });
    Ok(())
}

/// Native index of the first of `columns`, checking that they are contiguous
/// and that every index up to the last one fits in Gurobi's `i32` range.
pub(crate) fn first_native_index(
    model: &mut gurobi_rs::Model,
    columns: &[Var],
) -> Result<i32, SolverError> {
    let (Some(first), Some(last)) = (columns.first(), columns.last()) else {
        return Ok(0);
    };
    // In lazy update mode (`UpdateMode=0`) new columns get a native index only
    // after an update, and raw uploads reject pending ones.
    if model.var_index(first) == Err(gurobi_rs::Error::ModelObjectPending) {
        model.update().map_err(map_gurobi_err)?;
    }
    let first = model.var_index(first).map_err(map_gurobi_err)?;
    let last = model.var_index(last).map_err(map_gurobi_err)?;
    if usize::try_from(last - first).ok() != Some(columns.len() - 1) {
        return Err(SolverError::Backend(
            "Gurobi: auxiliary columns were not added contiguously".into(),
        ));
    }

    // Model cols precede auxs, so this bounds every native index.
    if last == i32::MAX {
        return Err(SolverError::Backend("auxiliary column exceeds Gurobi's i32 range".into()));
    }
    Ok(first)
}

/// Upload lowered expressions.
///
/// Auxiliary names continue `aux_counter` in item order.
pub(crate) fn flush(
    model: &mut gurobi_rs::Model,
    items: &mut [(Lowered, Option<RowSpec<'_>>)],
    aux_counter: &mut u32,
    split: Split,
) -> Result<Vec<Flushed>, SolverError> {
    let mut name_bases = Vec::with_capacity(items.len());
    let mut aux_offsets = Vec::with_capacity(items.len());
    let mut aux_total = 0_usize;
    for (lowered, _) in items.iter() {
        name_bases.push(*aux_counter);
        *aux_counter = aux_counter.saturating_add(lowered.recipe.names);
        aux_offsets.push(aux_total);
        aux_total += lowered.recipe.aux.len();
    }

    let columns = chunked(items, split, |start, chunk| {
        let mut names = Names::default();
        let mut bounds = Vec::new();
        for (offset, (lowered, _)) in chunk.iter().enumerate() {
            for aux in &lowered.recipe.aux {
                names.push(aux.name.native(name_bases[start + offset]))?;
                bounds.push((aux.lb, aux.ub));
            }
        }
        Ok((names, bounds))
    })?;
    let mut names = Names::default();
    let (mut lb, mut ub) = (Vec::with_capacity(aux_total), Vec::with_capacity(aux_total));
    for (chunk_names, bounds) in columns {
        names.append(chunk_names)?;
        for (l, u) in bounds {
            lb.push(l);
            ub.push(u);
        }
    }
    let aux = add_columns(model, &lb, &ub, &names)?;
    let first_aux = first_native_index(model, &aux)?;

    // Remap recipes to native indices and names off-thread.
    let chunks = chunked_mut(items, split, |start, chunk| {
        let mut native = NativeChunk::default();
        for (offset, (lowered, spec)) in chunk.iter_mut().enumerate() {
            let i = start + offset;
            let aux_base = first_aux + i32::try_from(aux_offsets[i]).expect("checked column range");
            push_native(&mut native, lowered, *spec, name_bases[i], aux_base)?;
        }
        Ok(native)
    })?;
    let native = concat(chunks)?;

    let mut linear = native.linear.upload(model)?.into_iter();
    let mut quadratic = native.quadratic.upload(model)?.into_iter();
    let mut general = native
        .general
        .iter()
        .map(|row| row.upload(model))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter();
    let mut nonlinear = native
        .nonlinear
        .iter()
        .map(|row| row.upload(model))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter();

    let mut flushed = Vec::with_capacity(items.len());
    for (i, counts) in native.counts.into_iter().enumerate() {
        let mut rows = Vec::new();
        let mut generated = Vec::new();
        for (k, handle) in linear.by_ref().take(counts.linear).enumerate() {
            if k < counts.linear_definitions {
                generated.push(GeneratedConstraint::Linear(handle));
            } else {
                rows.push(GurobiRow::Lin(handle));
            }
        }
        for (k, handle) in quadratic.by_ref().take(counts.quadratic).enumerate() {
            if k < counts.quadratic_definitions {
                generated.push(GeneratedConstraint::Quadratic(handle));
            } else {
                rows.push(GurobiRow::Quad(handle));
            }
        }
        generated.extend(general.by_ref().take(counts.general).map(GeneratedConstraint::General));
        for (k, handle) in nonlinear.by_ref().take(counts.nonlinear).enumerate() {
            if k < counts.nonlinear_definitions {
                generated.push(GeneratedConstraint::Nonlinear(handle));
            } else {
                rows.push(GurobiRow::Nl(handle));
            }
        }
        let start = aux_offsets[i];
        let variables = aux[start..start + items[i].0.recipe.aux.len()].to_vec();
        flushed.push(Flushed { rows, generated, variables });
    }
    Ok(flushed)
}

/// Sum repeated columns of a symbolic linear expression, dropping zeros.
pub(crate) fn merged_linear(lin: &Lin) -> Vec<(Col, f64)> {
    let mut terms = lin.terms.clone();
    merge_terms(&mut terms);
    terms
}

/// Sum repeated pairs of a symbolic quadratic expression, dropping zeros.
pub(crate) fn merged_quadratic(quad: &Quad) -> Vec<(Col, Col, f64)> {
    let mut terms: Vec<_> = quad.terms.iter().map(|&(a, b, c)| ((a, b), c)).collect();
    merge_terms(&mut terms);
    terms.into_iter().map(|((a, b), c)| (a, b, c)).collect()
}

#[cfg(test)]
impl Quad {
    /// Rebuild a native expression over model columns, in insertion order.
    pub(crate) fn to_native(&self, vars: &[Var]) -> gurobi_rs::expr::QuadExpr {
        let var = |col: Col| match col {
            Col::Model(v) => vars[v as usize],
            Col::Aux(_) => panic!("auxiliary columns have no native handle"),
        };
        let mut e = gurobi_rs::expr::QuadExpr::new();
        e.add_constant(self.lin.constant);
        for &(v, c) in &self.lin.terms {
            e.add_term(c, var(v));
        }
        for &(a, b, c) in &self.terms {
            e.add_qterm(c, var(a), var(b));
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet_model(name: &str, env: &Env) -> Model {
        let mut model = Model::with_env(name, env).unwrap();
        model.set_param(gurobi_rs::param::OutputFlag, 0).unwrap();
        model
    }

    #[test]
    fn general_arguments_can_be_materialized_after_inline_leaf_visits() {
        let env = Env::new("").unwrap();
        let mut model = quiet_model("argument_order", &env);
        model.add_var("x", Continuous, 0.0, 1.0, 1.0, []).unwrap();
        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let pid = arena.new_param(-2.0);
        let p = arena.param(pid);
        let constant = arena.constant(-2.0);
        let zero = arena.constant(0.0);
        let mut counter = 0;
        for argument in [x, p, constant] {
            for kind in 0..3 {
                for reversed in [false, true] {
                    let smooth = arena.push(ExprNode::Unary(UnaryOp::Sin, argument));
                    let general = arena.push(match kind {
                        0 => ExprNode::Unary(UnaryOp::Abs, argument),
                        1 => ExprNode::Min(vec![argument, zero].into()),
                        _ => ExprNode::Max(vec![argument, zero].into()),
                    });
                    let children = if reversed { [smooth, general] } else { [general, smooth] };
                    let root = arena.push(ExprNode::Add(children.to_vec().into()));
                    let mut ctx = LoweringCtx::new(1);
                    let value = lower(&arena, root, &mut ctx).unwrap();
                    let variable = argument == x;
                    assert_eq!(matches!(value, LoweredExpr::Var(_)), variable);
                    assert_eq!(ctx.materialized.contains_key(&argument), variable);
                    let lowered = Lowered { recipe: ctx.into_recipe(), value: Root::Expr(value) };
                    flush(&mut model, &mut [(lowered, None)], &mut counter, Split::SERIAL).unwrap();
                }
            }
        }
        model.update().unwrap();
    }

    #[test]
    fn mixed_polynomial_probes_retain_only_maximal_affine_regions() {
        use oximo_expr::{Expr, ExprArenaCell};
        let cell = ExprArenaCell::new(ExprArena::new());
        let vars: Vec<_> = (0..4096).map(|i| Expr::from_var(&cell, VarId(i))).collect();
        let sum = vars
            .iter()
            .copied()
            .map(oximo_expr::Expr::<oximo_expr::Affine>::from)
            .reduce(|a, b| a + b)
            .unwrap();
        let sine = vars[0].sin();
        let quadratic = (vars[0]) * (vars[0]);
        let roots = [
            (sine.clone() + sum.clone()).id(),
            (sum.clone() + sine).id(),
            (quadratic.clone() + sum.clone()).id(),
            (sum.clone() + quadratic).id(),
        ];
        let arena = cell.borrow();
        for (index, root) in roots.into_iter().enumerate() {
            let mut ctx = LoweringCtx::new(4096);
            let value = try_quadratic(&arena, root, &mut ctx).unwrap();
            if index < 2 {
                assert!(value.is_none());
            } else {
                let Some(LoweredExpr::Quadratic(value)) = value else {
                    panic!("quadratic plus affine sum must stay quadratic");
                };
                assert_eq!(value.terms.len(), 1);
                assert_eq!(merged_linear(&value.lin).len(), 4096);
                assert!(
                    value
                        .lin
                        .terms
                        .iter()
                        .all(|&(_, coefficient)| coefficient.to_bits() == 1.0_f64.to_bits())
                );
            }
            let retained: usize = ctx
                .quadratic_cache
                .values()
                .map(|value| match value {
                    Some(LoweredExpr::Linear(value)) => value.terms.len(),
                    _ => 0,
                })
                .sum();
            assert!(retained <= 4097, "cached {retained} affine coefficient entries");
            if index == 0 {
                assert!(
                    !ctx.quadratic_cache.contains_key(&sum.id()),
                    "failed first child must stop probing siblings"
                );
            } else {
                assert!(ctx.quadratic_cache.contains_key(&sum.id()));
            }
        }
    }

    /// The tree of `id`, whose variables are model columns, as `(opcode, data, parent)`.
    fn native_tree(arena: &ExprArena, id: ExprId, n_vars: usize) -> Vec<(i32, f64, i32)> {
        let mut tree = TreeBuilder::new(None);
        append_tree(&mut LoweringCtx::new(n_vars), arena, id, None, &mut tree).unwrap();
        let NativeTree { opcode, data, parent } = tree.into_native(|col| col.native(0));
        opcode.into_iter().zip(data).zip(parent).map(|((op, data), up)| (op, data, up)).collect()
    }

    #[test]
    fn sums_and_products_become_one_operator_in_operand_order() {
        const VARIABLE: i32 = Opcode::Variable as i32;
        const CONSTANT: i32 = Opcode::Constant as i32;
        for (opcode, identity) in [(Opcode::Plus, 0.0), (Opcode::Multiply, 1.0)] {
            let mut arena = ExprArena::new();
            let xs: Vec<_> = (0..3).map(|i| arena.var(VarId(i))).collect();
            let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, xs[1]));
            let node = |ids: Vec<ExprId>| match opcode {
                Opcode::Plus => ExprNode::Add(ids.into()),
                _ => ExprNode::Mul(ids.into()),
            };
            let many = arena.push(node(vec![xs[0], sine, xs[2]]));
            let one = arena.push(node(vec![xs[2]]));
            let none = arena.push(node(vec![]));
            assert_eq!(
                native_tree(&arena, many, 3),
                [
                    (opcode as i32, 0.0, -1),
                    (VARIABLE, 0.0, 0),
                    (Opcode::Sin as i32, 0.0, 0),
                    (VARIABLE, 1.0, 2),
                    (VARIABLE, 2.0, 0),
                ]
            );
            assert_eq!(native_tree(&arena, one, 3), [(VARIABLE, 2.0, -1)]);
            assert_eq!(native_tree(&arena, none, 3), [(CONSTANT, identity, -1)]);
        }
    }

    #[test]
    fn nested_sums_and_products_share_one_operator() {
        const VARIABLE: i32 = Opcode::Variable as i32;
        const CONSTANT: i32 = Opcode::Constant as i32;
        const PLUS: i32 = Opcode::Plus as i32;
        const MULTIPLY: i32 = Opcode::Multiply as i32;
        let mut arena = ExprArena::new();
        let xs: Vec<_> = (0..3).map(|i| arena.var(VarId(i))).collect();
        let affine = arena.push(ExprNode::Linear {
            coeffs: vec![(VarId(0), 2.0), (VarId(1), 1.0)],
            constant: 5.0,
        });
        let sine = arena.push(ExprNode::Unary(UnaryOp::Sin, xs[2]));
        let sum = arena.push(ExprNode::Add(vec![affine, sine].into()));
        assert_eq!(
            native_tree(&arena, sum, 3),
            [
                (PLUS, 0.0, -1),
                (CONSTANT, 5.0, 0),
                (MULTIPLY, 0.0, 0),
                (CONSTANT, 2.0, 2),
                (VARIABLE, 0.0, 2),
                (VARIABLE, 1.0, 0),
                (Opcode::Sin as i32, 0.0, 0),
                (VARIABLE, 2.0, 6),
            ]
        );

        let inner = arena.push(ExprNode::Mul(vec![xs[0], xs[1]].into()));
        let product = arena.push(ExprNode::Mul(vec![inner, xs[2]].into()));
        assert_eq!(
            native_tree(&arena, product, 3),
            [(MULTIPLY, 0.0, -1), (VARIABLE, 0.0, 0), (VARIABLE, 1.0, 0), (VARIABLE, 2.0, 0)]
        );
    }

    #[test]
    fn polynomial_trees_leave_out_unit_coefficients_and_zero_constants() {
        const VARIABLE: i32 = Opcode::Variable as i32;
        const CONSTANT: i32 = Opcode::Constant as i32;
        const PLUS: i32 = Opcode::Plus as i32;
        const MULTIPLY: i32 = Opcode::Multiply as i32;
        let (x, y) = (VarId(0), VarId(1));
        let ctx = LoweringCtx::new(2);
        let polynomial = |constant, linear: &[_], quadratic: &[_]| {
            let mut tree = TreeBuilder::new(None);
            append_polynomial(&ctx, constant, linear, quadratic, None, &mut tree).unwrap();
            let NativeTree { opcode, data, parent } = tree.into_native(|col| col.native(0));
            let nodes = opcode.into_iter().zip(data).zip(parent);
            nodes.map(|((op, data), up)| (op, data, up)).collect::<Vec<_>>()
        };
        assert_eq!(polynomial(0.0, &[], &[]), [(CONSTANT, 0.0, -1)]);
        assert_eq!(polynomial(0.0, &[(y, 1.0)], &[]), [(VARIABLE, 1.0, -1)]);
        assert_eq!(
            polynomial(0.0, &[], &[(x, y, 1.0)]),
            [(MULTIPLY, 0.0, -1), (VARIABLE, 0.0, 0), (VARIABLE, 1.0, 0)]
        );
        assert_eq!(
            polynomial(5.0, &[(x, 1.0), (y, -2.0)], &[(x, x, 3.0)]),
            [
                (PLUS, 0.0, -1),
                (CONSTANT, 5.0, 0),
                (MULTIPLY, 0.0, 0),
                (CONSTANT, 3.0, 2),
                (VARIABLE, 0.0, 2),
                (VARIABLE, 0.0, 2),
                (VARIABLE, 0.0, 0),
                (MULTIPLY, 0.0, 0),
                (CONSTANT, -2.0, 7),
                (VARIABLE, 1.0, 7),
            ]
        );
    }

    #[test]
    fn shared_quadratic_sums_coalesce_repeated_pairs() {
        let mut ctx = LoweringCtx::new(2);
        let mut arena = ExprArena::new();
        let (x, y) = (arena.var(VarId(0)), arena.var(VarId(1)));
        let mut sum = arena.push(ExprNode::Mul(vec![x, y].into()));
        let x_plus_x = arena.push(ExprNode::Add(vec![x, x].into()));
        sum = arena.push(ExprNode::Add(vec![sum, x_plus_x].into()));
        for _ in 0..40 {
            sum = arena.push(ExprNode::Add(vec![sum, sum].into()));
        }

        let LoweredExpr::Quadratic(value) = lower(&arena, sum, &mut ctx).unwrap() else {
            panic!("shared sum must stay quadratic");
        };
        let scale = 2.0_f64.powi(40);
        assert_eq!(value.terms, [(Col::Model(0), Col::Model(1), scale)]);
        assert_eq!(value.lin.terms, [(Col::Model(0), 2.0 * scale)]);

        let a = Lin { terms: vec![(Col::Model(0), 1.0), (Col::Model(0), 2.0)], constant: 0.0 };
        let product = multiply_linears(&a, &a);
        assert_eq!(product.terms, [(Col::Model(0), Col::Model(0), 9.0)]);
    }

    #[test]
    fn deep_probes_and_auxiliary_dependencies_are_stack_safe() {
        std::thread::Builder::new()
            .stack_size(512 * 1024)
            .spawn(|| {
                let env = Env::new("").unwrap();
                let mut model = quiet_model("deep_lowering", &env);
                model.add_var("x", Continuous, 0.0, 0.0, 0.0, []).unwrap();
                let mut ctx = LoweringCtx::new(1);
                let mut arena = ExprArena::new();
                let x = arena.var(VarId(0));
                let one = arena.constant(1.0);
                let two = arena.constant(2.0);
                let three = arena.constant(3.0);

                // A polynomial path with no linear-extraction shortcut.
                let mut quadratic = arena.push(ExprNode::Pow(x, two));
                for _ in 0..20_000 {
                    quadratic = arena.push(ExprNode::Div(quadratic, one));
                }
                let LoweredExpr::Quadratic(value) = lower(&arena, quadratic, &mut ctx).unwrap()
                else {
                    panic!("deep division must stay quadratic");
                };
                assert_eq!(value.terms, [(Col::Model(0), Col::Model(0), 1.0)]);
                assert_eq!(ctx.recipe.definitions.len(), 0);

                // A failed polynomial probe must also unwind iteratively.
                let mut negated = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
                for _ in 0..20_000 {
                    negated = arena.push(ExprNode::Unary(UnaryOp::Neg, negated));
                }
                lower(&arena, negated, &mut ctx).unwrap();
                assert_eq!(ctx.recipe.definitions.len(), 1);

                let mut power = x;
                for _ in 0..10_000 {
                    power = arena.push(ExprNode::Pow(power, three));
                }
                lower(&arena, power, &mut ctx).unwrap();
                assert_eq!(ctx.recipe.definitions.len(), 2);

                // Alternate native general constraints and nonlinear trees.
                let mut general = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
                for _ in 0..1_000 {
                    general = arena.push(ExprNode::Unary(UnaryOp::Abs, general));
                    general = arena.push(ExprNode::Min(vec![general, x].into()));
                    general = arena.push(ExprNode::Max(vec![general, x].into()));
                }
                lower(&arena, general, &mut ctx).unwrap();

                // Shared nonlinear descendants are defined once, then reused.
                let mut shared = arena.push(ExprNode::Unary(UnaryOp::Sin, x));
                for _ in 0..1_000 {
                    let sum = arena.push(ExprNode::Add(vec![shared, shared].into()));
                    shared = arena.push(ExprNode::Unary(UnaryOp::Sin, sum));
                }
                let before = ctx.recipe.definitions.len();
                let first = lower(&arena, shared, &mut ctx).unwrap();
                assert_eq!(ctx.recipe.definitions.len() - before, 1_001);
                let before = ctx.recipe.definitions.len();
                let second = lower(&arena, shared, &mut ctx).unwrap();
                assert_eq!(ctx.recipe.definitions.len(), before);
                match (&first, &second) {
                    (LoweredExpr::Var(a), LoweredExpr::Var(b)) => assert_eq!(a, b),
                    _ => panic!("shared nonlinear expression must use an auxiliary variable"),
                }

                // Every recorded definition uploads against native indices.
                let definitions = ctx.recipe.definitions.len();
                let lowered = Lowered { recipe: ctx.into_recipe(), value: Root::Expr(first) };
                let flushed =
                    flush(&mut model, &mut [(lowered, None)], &mut 0, Split::SERIAL).unwrap();
                assert_eq!(flushed[0].generated.len(), definitions);
                model.update().unwrap();
                let general_count: i32 = model.get_attr(gurobi_rs::attr::NumGenConstrs).unwrap();
                assert!(general_count > 0);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn flushed_rows_keep_serial_names_and_native_indices() {
        let env = Env::new("").unwrap();
        let mut arena = ExprArena::new();
        let x = arena.var(VarId(0));
        let y = arena.var(VarId(1));
        let roots: Vec<_> = (0..3)
            .map(|_| {
                let product = arena.push(ExprNode::Mul(vec![x, y, x].into()));
                let exp = arena.push(ExprNode::Unary(UnaryOp::Exp, y));
                let abs = arena.push(ExprNode::Unary(UnaryOp::Abs, x));
                arena.push(ExprNode::Add(vec![product, exp, abs].into()))
            })
            .collect();
        let upload = |split| {
            let mut model = quiet_model("names", &env);
            model.add_var("x", Continuous, 0.0, -1.0, 1.0, []).unwrap();
            model.add_var("y", Continuous, 0.0, -1.0, 1.0, []).unwrap();
            let mut items: Vec<_> = roots
                .iter()
                .enumerate()
                .map(|(i, &root)| {
                    let name = ["r0", "r1", "r2"][i];
                    let spec =
                        RowSpec { name, single: Some((Sense::Le, 1.0)), lower: 0.0, upper: 0.0 };
                    (
                        LoweringCtx::new(2).lower_root(&arena, root, RootForm::Tree).unwrap(),
                        Some(spec),
                    )
                })
                .collect();
            let mut counter = 5;
            let flushed = flush(&mut model, &mut items, &mut counter, split).unwrap();
            model.update().unwrap();
            let names: Vec<String> = flushed
                .iter()
                .flat_map(|row| &row.variables)
                .map(|v| model.get_obj_attr(gurobi_rs::attr::VarName, v).unwrap())
                .collect();
            let indices: Vec<i32> = flushed
                .iter()
                .flat_map(|row| &row.variables)
                .map(|v| model.var_index(v).unwrap())
                .collect();
            (counter, names, indices)
        };
        let (counter, names, indices) = upload(Split::SERIAL);
        assert_eq!(upload(Split::chunks_of(1)), (counter, names.clone(), indices.clone()));

        let expected: Vec<String> = (0..3)
            .flat_map(|row| {
                let base = 5 + 4 * row;
                [format!("aux_affine_{base}"), format!("aux_abs_{}", base + 2)]
            })
            .collect();
        assert_eq!(names, expected);
        assert_eq!(counter, 5 + 3 * 4);
        assert_eq!(indices, (2..2 + i32::try_from(names.len()).unwrap()).collect::<Vec<_>>());
    }
}
