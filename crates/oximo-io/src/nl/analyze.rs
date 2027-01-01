//! Per-row classification.
//!
//! For each constraint and the objective we run `split_affine` on the body.
//! The result is a `Row { linear, residual }` where:
//!
//! - `linear` carries the linear coefficients (goes into `J`/`G` segments
//!   and into the RHS constant shift).
//! - `residual` holds nonlinear summands (emitted in the corresponding `C`/`O`
//!   segment), and is empty when the whole body is purely linear.
//!
//! Each row also caches the union of variables appearing anywhere in the body
//! (linear OR nonlinear), used to size the Jacobian/gradient sparsity. The
//! variable sets `nl_vars_c`, `nl_vars_o` only count vars appearing inside the
//! nonlinear residual.

use oximo_core::{AlgebraicConstraint, Domain, Objective, ResolvedVariable};
use oximo_expr::{AffineResidual, ExprArena, ExprId, ExprNode, LinearTerms, VarId, split_affine};
use rustc_hash::{FxHashMap, FxHashSet};

use super::sharing::for_each_child;
use crate::error::IoError;

#[derive(Clone, Debug)]
pub(crate) struct Row {
    pub(crate) linear: LinearTerms<'static>,
    /// Nonlinear summands of the body, empty when the row is purely linear.
    pub(crate) residual: Vec<AffineResidual>,
}

/// How the nodes walked so far use a node.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Use {
    Never,
    Once,
    /// More than once.
    Shared,
    /// Shared.
    Settled,
}

/// Finds the variables of nonlinear bodies.
struct Supports<'a> {
    arena: &'a ExprArena,
    nonfinite_strings: bool,
    /// The last walk that reached each node, or 0.
    reached: Vec<u32>,
    walks: u32,
    uses: Vec<Use>,
    #[cfg(test)]
    steps: usize,
    stored: FxHashMap<ExprId, Box<[VarId]>>,
    stored_monomials: FxHashMap<ExprId, Box<[VarId]>>,
}

/// What one walk found.
#[derive(Default)]
struct Walk {
    variables: FxHashSet<VarId>,
    /// Nodes and coefficients looked at.
    steps: usize,
    /// Those that an earlier walk had looked at.
    repeated: usize,
    /// Nodes of earlier walks that are [`Use::Shared`].
    shared: Vec<ExprId>,
}

/// Whether variables that took `steps` to find are worth storing.
fn is_slow(steps: usize, variables: &FxHashSet<VarId>) -> bool {
    steps > 2 * variables.len() + 32
}

impl<'a> Supports<'a> {
    fn new(arena: &'a ExprArena, nonfinite_strings: bool) -> Self {
        Self {
            arena,
            nonfinite_strings,
            reached: Vec::new(),
            walks: 0,
            uses: Vec::new(),
            #[cfg(test)]
            steps: 0,
            stored: FxHashMap::default(),
            stored_monomials: FxHashMap::default(),
        }
    }

    /// Variables in a nonlinear residual.
    /// Non-finite constants are errors only when `nonfinite_strings` is disabled.
    /// Otherwise, the writer emits them as `Infinity` or `NaN`.
    fn variables(&mut self, residual: AffineResidual) -> Result<FxHashSet<VarId>, IoError> {
        let root = residual.source().id();
        if matches!(residual, AffineResidual::QuadraticPart(_)) {
            return self.monomial_variables(root);
        }

        if self.reached.is_empty() {
            self.reached = vec![0; self.arena.len()];
            self.uses = vec![Use::Never; self.arena.len()];
        }

        self.count_use(root);
        let Walk { variables, repeated, shared, .. } = self.walk(root)?;
        if is_slow(repeated, &variables) {
            self.store(shared, 2 * repeated)?;
        }

        Ok(variables)
    }

    fn monomial_variables(&mut self, id: ExprId) -> Result<FxHashSet<VarId>, IoError> {
        if let Some(stored) = self.stored_monomials.get(&id) {
            return Ok(stored.iter().copied().collect());
        }

        let ExprNode::Quadratic(q) = self.arena.get(id) else {
            unreachable!("quadratic residual must reference a Quadratic node")
        };
        self.check(q.quadratic().iter().map(|&(_, _, c)| c), "a quadratic coefficient")?;
        let variables = q.quadratic().iter().flat_map(|&(a, b, _)| [a, b]).collect();
        if is_slow(q.quadratic().len(), &variables) {
            self.stored_monomials.insert(id, variables.iter().copied().collect());
        }

        Ok(variables)
    }

    /// Store the variables of those `nodes` that are slow to walk, in about
    /// `budget` steps. The nodes left over stay candidates for later bodies.
    fn store(&mut self, mut nodes: Vec<ExprId>, mut budget: usize) -> Result<(), IoError> {
        nodes.sort_unstable_by_key(|id| id.index());
        for id in nodes {
            let Walk { variables, steps, .. } = self.walk(id)?;
            self.uses[id.index()] = Use::Settled;
            if is_slow(steps, &variables) {
                self.stored.insert(id, variables.into_iter().collect());
            }

            budget = budget.saturating_sub(steps);
            if budget == 0 {
                break;
            }
        }

        Ok(())
    }

    fn walk(&mut self, root: ExprId) -> Result<Walk, IoError> {
        self.walks += 1;
        let mut found = Walk::default();
        let variables = &mut found.variables;
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            let last = std::mem::replace(&mut self.reached[id.index()], self.walks);
            if last == self.walks {
                continue;
            }

            let node = self.arena.get(id);
            let mut steps = 1;
            if let Some(stored) = self.stored.get(&id) {
                variables.extend(stored);
                steps += stored.len();
            } else {
                match node {
                    ExprNode::Const(value) => self.check([*value], "an expression constant")?,
                    ExprNode::Param(p) => {
                        self.check([self.arena.param_value(*p)], "a parameter")?;
                    }
                    ExprNode::Var(v) => {
                        variables.insert(*v);
                    }
                    ExprNode::Linear { coeffs, constant } => {
                        variables.extend(coeffs.iter().map(|&(v, _)| v));
                        steps += coeffs.len();
                        self.check([*constant], "a linear expression constant")?;
                    }
                    ExprNode::Quadratic(q) => {
                        variables.extend(q.variables());
                        steps += q.linear().len() + q.quadratic().len();
                        let numbers = std::iter::once(q.constant())
                            .chain(q.linear().iter().map(|&(_, c)| c))
                            .chain(q.quadratic().iter().map(|&(_, _, c)| c));
                        self.check(numbers, "a quadratic coefficient")?;
                    }
                    _ => for_each_child(node, |child| {
                        pending.push(child);
                        if last == 0 {
                            self.count_use(child);
                        }
                    }),
                }
            }

            found.steps += steps;
            if last != 0 {
                found.repeated += steps;
                if self.uses[id.index()] == Use::Shared {
                    found.shared.push(id);
                }
            }
        }
        #[cfg(test)]
        {
            self.steps += found.steps;
        }

        Ok(found)
    }

    fn count_use(&mut self, id: ExprId) {
        let uses = &mut self.uses[id.index()];
        *uses = match *uses {
            Use::Never => Use::Once,
            Use::Once => Use::Shared,
            other => other,
        };
    }

    fn check(&self, numbers: impl IntoIterator<Item = f64>, location: &str) -> Result<(), IoError> {
        if self.nonfinite_strings {
            return Ok(());
        }
        match numbers.into_iter().find(|value| !value.is_finite()) {
            Some(value) => Err(IoError::InvalidNumber { value, location: location.into() }),
            None => Ok(()),
        }
    }
}

impl Row {
    pub(crate) fn is_nonlinear(&self) -> bool {
        !self.residual.is_empty()
    }
}

#[derive(Debug)]
pub(crate) struct Analysis {
    pub(crate) cons: Vec<Row>,
    /// `None` for a feasibility model, which NL writes with zero objectives.
    pub(crate) obj: Option<Row>,
    /// Concatenated sorted variable supports for all constraint rows.
    cons_vars: Vec<VarId>,
    /// Row starts into `cons_vars`.
    cons_var_offsets: Vec<usize>,
    pub(crate) obj_vars: Vec<VarId>,
    pub(crate) nl_vars_c: FxHashSet<VarId>,
    pub(crate) nl_vars_o: FxHashSet<VarId>,
}

impl Analysis {
    pub(crate) fn constraint_vars(&self, row: usize) -> &[VarId] {
        &self.cons_vars[self.cons_var_offsets[row]..self.cons_var_offsets[row + 1]]
    }

    pub(crate) fn constraint_vars_iter(&self) -> impl Iterator<Item = &[VarId]> {
        self.cons_var_offsets.windows(2).map(|range| &self.cons_vars[range[0]..range[1]])
    }

    pub(crate) fn jacobian_nnz(&self) -> usize {
        self.cons_vars.len()
    }

    pub(crate) fn build(
        arena: &ExprArena,
        vars: &[ResolvedVariable],
        constraints: &[AlgebraicConstraint],
        objective: Option<&Objective>,
        nonfinite_strings: bool,
    ) -> Result<Self, IoError> {
        for v in vars {
            match v.domain {
                Domain::Real | Domain::Integer | Domain::Binary => {}
                Domain::SemiContinuous { .. } => {
                    return Err(IoError::UnsupportedDomain("SemiContinuous"));
                }
                Domain::SemiInteger { .. } => {
                    return Err(IoError::UnsupportedDomain("SemiInteger"));
                }
            }
        }

        let mut nl_vars_c: FxHashSet<VarId> = FxHashSet::default();
        let mut supports = Supports::new(arena, nonfinite_strings);
        let mut nl_vars_o: FxHashSet<VarId> = FxHashSet::default();
        let mut cons: Vec<Row> = Vec::with_capacity(constraints.len());
        let mut cons_vars = Vec::new();
        let mut cons_var_offsets = Vec::with_capacity(constraints.len() + 1);
        cons_var_offsets.push(0);

        for c in constraints {
            let (linear, residual) = split_affine(arena, c.lhs);

            if residual.is_empty()
                && linear.coeffs.windows(2).all(|pair| pair[0].0.index() < pair[1].0.index())
            {
                cons_vars.extend(linear.coeffs.iter().map(|(var, _)| *var));
            } else {
                let mut all: FxHashSet<_> = linear.coeffs.iter().map(|(var, _)| *var).collect();

                for r in &residual {
                    let found = supports.variables(*r)?;
                    nl_vars_c.extend(&found);
                    all.extend(found);
                }

                let start = cons_vars.len();
                cons_vars.extend(all);
                cons_vars[start..].sort_by_key(|v| v.0);
            }

            cons.push(Row { linear: linear.into_owned(), residual });
            cons_var_offsets.push(cons_vars.len());
        }

        let mut obj_all = FxHashSet::default();
        let obj = match objective {
            Some(objective) => {
                let (obj_linear, obj_residual) = split_affine(arena, objective.expr);
                for (v, _) in obj_linear.coeffs.iter() {
                    obj_all.insert(*v);
                }
                for r in &obj_residual {
                    let found = supports.variables(*r)?;
                    nl_vars_o.extend(&found);
                    obj_all.extend(found);
                }
                Some(Row { linear: obj_linear.into_owned(), residual: obj_residual })
            }
            None => None,
        };

        Ok(Self {
            cons,
            obj,
            cons_vars,
            cons_var_offsets,
            obj_vars: sorted(obj_all),
            nl_vars_c,
            nl_vars_o,
        })
    }
}

fn sorted(set: FxHashSet<VarId>) -> Vec<VarId> {
    let mut v: Vec<VarId> = set.into_iter().collect();
    v.sort_by_key(|v| v.0);
    v
}

#[cfg(test)]
mod tests {
    use oximo_core::{Model, constraint::Relate};
    use oximo_expr::{Expr, WeightedExpr, walk_shared};

    use super::*;

    fn residual(id: ExprId) -> AffineResidual {
        AffineResidual::Full(WeightedExpr::once(id))
    }

    fn variables_of(arena: &ExprArena, id: ExprId) -> FxHashSet<VarId> {
        struct Variables(FxHashSet<VarId>);
        impl oximo_expr::Visitor for Variables {
            fn visit(&mut self, _: &ExprArena, _: ExprId, node: &ExprNode) {
                match node {
                    ExprNode::Var(v) => drop(self.0.insert(*v)),
                    ExprNode::Linear { coeffs, .. } => {
                        self.0.extend(coeffs.iter().map(|&(v, _)| v));
                    }
                    ExprNode::Quadratic(q) => self.0.extend(q.variables()),
                    _ => {}
                }
            }
        }
        let mut found = Variables(FxHashSet::default());
        walk_shared(arena, id, &mut found);
        found.0
    }

    #[test]
    fn shared_levels_are_walked_a_few_times() {
        const LEVELS: usize = 2_000;
        let mut arena = ExprArena::new();
        let x = [0, 1, 2].map(|i| arena.var(VarId(i)));
        let mut level = arena.push(ExprNode::Unary(oximo_expr::UnaryOp::Sin, x[0]));
        let mut bodies = Vec::new();
        for i in 0..LEVELS {
            let other = x[usize::from(i > LEVELS / 2)];
            let square = arena.push(ExprNode::Mul([level, level].into_iter().collect()));
            let sum = arena.push(ExprNode::Add([square, other].into_iter().collect()));
            level = arena.push(ExprNode::Unary(oximo_expr::UnaryOp::Sin, sum));
            bodies.push(arena.push(ExprNode::Mul([level, x[2]].into_iter().collect())));
        }
        let mut reversed = bodies.clone();
        reversed.reverse();
        let mut mixed = bodies.clone();
        mixed.sort_by_key(|id| id.index() * 7_919 % 1_009);
        for order in [bodies, reversed, mixed] {
            let mut supports = Supports::new(&arena, false);
            for &id in &order {
                let expected = variables_of(&arena, id);
                assert_eq!(supports.variables(residual(id)).unwrap(), expected);
            }
            assert!(supports.steps < 100 * LEVELS, "{} steps", supports.steps);
        }
    }

    #[test]
    fn affine_supports_preserve_zeros_and_normalize_noncanonical_rows() {
        let model = Model::untyped("supports");
        let x = model.__var("x").build();
        let y = model.__var("y").build();
        let z = model.__var("z").build();
        let [vx, vy, vz] = [x, y, z].map(|expr| expr.var_id().unwrap());

        for coefficients in [
            vec![(vx, 0.0), (vy, 2.0), (vz, 3.0)],
            vec![(vz, 3.0), (vx, 1.0), (vx, -1.0)],
            Vec::new(),
        ] {
            let id = x.arena().borrow_mut().linear(coefficients, 1.0);
            model.__add_constraint_auto(Expr::new(id, x.arena()).le(5.0));
        }
        model.__add_constraint_auto((x + y * z).le(5.0));

        let arena = model.arena();
        let variables = model.resolved_variables();
        let constraints = model.constraints();
        let analysis = Analysis::build(&arena, &variables, constraints.algebraic(), None, false)
            .expect("supported rows");

        assert_eq!(analysis.constraint_vars(0), &[vx, vy, vz]);
        assert_eq!(analysis.constraint_vars(1), &[vx, vz]);
        assert_eq!(analysis.constraint_vars(2), &[]);
        assert_eq!(analysis.constraint_vars(3), &[vx, vy, vz]);
        assert_eq!(analysis.jacobian_nnz(), 8);
        assert_eq!(analysis.nl_vars_c, FxHashSet::from_iter([vy, vz]));
    }
}

#[cfg(feature = "benchmark-support")]
#[doc(hidden)]
#[expect(clippy::cast_precision_loss)]
#[allow(clippy::wildcard_imports)]
pub mod benchmark_support {
    use oximo_core::Model;
    use oximo_core::constraint::Relate;
    use rayon::prelude::*;

    use super::*;

    /// Crossover candidate used only to size the preprocessing benchmark cases.
    pub const THRESHOLD: usize = 1_024;

    pub fn model(rows: usize, degree: usize) -> Model {
        let model = Model::untyped("analysis_bench");
        let x = model.__var("x").lb(-5.0).ub(5.0).build();
        let y = model.__var("y").lb(-5.0).ub(5.0).build();
        let z = model.__var("z").lb(-5.0).ub(5.0).build();
        model.__minimize(x + y + z);
        for i in 0..rows {
            let lhs = match degree {
                1 => (x + 2.0 * y - z).into_dynamic(),
                2 => x.powi(2) + y * z,
                _ => (x * y * z + x.sin()).into_dynamic(),
            };
            model.__add_constraint_auto(lhs.le(i as f64 + 10.0));
        }
        model
    }

    pub fn analyze(model: &Model, parallel: bool) -> Result<usize, IoError> {
        let arena = model.arena();
        let vars = model.resolved_variables();
        let model_constraints = model.constraints();
        let constraints = model_constraints.algebraic();
        let objective = model.try_objective().map_err(|_| IoError::NoObjective)?;
        let arena_ref = &*arena;
        let analysis = build(arena_ref, &vars, constraints, &objective, parallel)?;
        Ok(analysis.cons.len()
            + analysis.jacobian_nnz()
            + analysis.obj_vars.len()
            + analysis.nl_vars_c.len()
            + analysis.nl_vars_o.len())
    }

    fn row(
        supports: &mut Supports<'_>,
        c: &AlgebraicConstraint,
    ) -> Result<(Row, Vec<VarId>, FxHashSet<VarId>), IoError> {
        let (linear, residual) = split_affine(supports.arena, c.lhs);
        let mut all: FxHashSet<VarId> = linear.coeffs.iter().map(|(v, _)| *v).collect();
        let mut nonlinear = FxHashSet::default();
        for r in &residual {
            nonlinear.extend(supports.variables(*r)?);
        }
        all.extend(nonlinear.iter().copied());
        Ok((Row { linear: linear.into_owned(), residual }, sorted(all), nonlinear))
    }

    fn build(
        arena: &ExprArena,
        vars: &[ResolvedVariable],
        constraints: &[AlgebraicConstraint],
        objective: &Objective,
        parallel: bool,
    ) -> Result<Analysis, IoError> {
        for v in vars {
            if matches!(v.domain, Domain::SemiContinuous { .. }) {
                return Err(IoError::UnsupportedDomain("SemiContinuous"));
            }
            if matches!(v.domain, Domain::SemiInteger { .. }) {
                return Err(IoError::UnsupportedDomain("SemiInteger"));
            }
        }
        let mut supports = Supports::new(arena, false);
        let rows = if parallel {
            constraints
                .par_iter()
                .map_init(|| Supports::new(arena, false), row)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            constraints.iter().map(|c| row(&mut supports, c)).collect::<Result<Vec<_>, _>>()?
        };
        let mut cons = Vec::with_capacity(rows.len());
        let mut cons_vars = Vec::new();
        let mut cons_var_offsets = Vec::with_capacity(rows.len() + 1);
        let mut nl_vars_c = FxHashSet::default();
        cons_var_offsets.push(0);
        for (row, support, used) in rows {
            cons.push(row);
            cons_vars.extend(support);
            cons_var_offsets.push(cons_vars.len());
            nl_vars_c.extend(used);
        }
        let (obj_linear, obj_residual) = split_affine(arena, objective.expr);
        let mut obj_all: FxHashSet<VarId> = obj_linear.coeffs.iter().map(|(v, _)| *v).collect();
        let mut nl_vars_o = FxHashSet::default();
        for residual in &obj_residual {
            nl_vars_o.extend(supports.variables(*residual)?);
        }
        obj_all.extend(nl_vars_o.iter().copied());
        let obj = Some(Row { linear: obj_linear.into_owned(), residual: obj_residual });
        let obj_vars = sorted(obj_all);
        Ok(Analysis { cons, obj, cons_vars, cons_var_offsets, obj_vars, nl_vars_c, nl_vars_o })
    }
}
