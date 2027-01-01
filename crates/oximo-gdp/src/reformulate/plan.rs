//! Shared row planning, validation, and atomic application.

use super::big_m::{method_m, validate_m};
use super::logic::LogicCompiler;
use super::{
    GdpError, GdpModelSize, GdpPlanningLimits, GdpPlanningSummary, GdpReformulationOptions,
    GdpSizeLimits, RowForms, RowFunction, set_label,
};
use oximo_core::ModelCore;
use oximo_core::gdp::{
    BooleanId, GdpBooleanMapping, GdpGeneratedConstraint, GdpPendingStarts, GdpReformulationReport,
    GdpReformulationReportData,
};
use oximo_core::reformulation::ReformulationWriter;
use oximo_core::{
    Constraint, ConstraintId, Domain, EqualTo, Expr, ExprId, ExprNode, FunctionInSet, GreaterThan,
    LessThan, ParamId, ScalarAffineFunction, ScalarDynamicFunction, ScalarNonlinearFunction,
    SocConstraintId, SocHead, UnaryOp, VarId,
};
use oximo_core::{GeneratedConstraintId, GeneratedSocConstraintId, GeneratedVarId};
use oximo_expr::{ExprArena, ExprClass, QuadraticTerms, WeightedExpr};
use rustc_hash::{FxHashMap, FxHashSet};

/// The standard cone `||members|| <= head` equivalent to a cone with this head.
/// A rotated cone `||w||^2 <= 2 u v`, `u, v >= 0` becomes
/// `||(2 w, u - 2 v)|| <= u + 2 v`.
pub(super) fn standard_cone(members: &[Linear], head: &SocHead<Linear>) -> (Vec<Linear>, Linear) {
    match head {
        SocHead::Standard(t) => (members.to_vec(), t.clone()),
        SocHead::Rotated(u, v) => (
            members
                .iter()
                .map(|w| w.clone().scaled(2.0))
                .chain([u.clone().add(v.clone().scaled(-2.0))])
                .collect(),
            u.clone().add(v.clone().scaled(2.0)),
        ),
    }
}

/// Check the size of a private expression arena, including cloned source nodes,
/// before it is allocated or grown.
pub(super) fn check_private_nodes(required: usize, limit: Option<usize>) -> Result<(), GdpError> {
    u32::try_from(required).map_err(|_| GdpError::Capacity)?;

    match limit {
        Some(limit) if required > limit => {
            Err(GdpError::PlanningLimit { resource: "private expression nodes", required, limit })
        }
        _ => Ok(()),
    }
}

/// Head copies `s` with their definitions `s - head` and upper bounds.
pub(super) type HeadCopies = Vec<(VarId, Linear, f64)>;

/// Polynomial coefficients accumulated from products of affine forms.
#[derive(Clone, Default)]
pub(super) struct Products {
    pub(super) quadratic: Vec<(VarId, VarId, f64)>,
    pub(super) linear: Vec<(VarId, f64)>,
    pub(super) constant: f64,
}

impl Products {
    /// Add `scale*a*b`.
    pub(super) fn multiply(&mut self, a: &Linear, b: &Linear, scale: f64) {
        if scale == 0.0 {
            return;
        }

        for &(u, x) in &a.terms {
            for &(v, y) in &b.terms {
                self.quadratic.push((u, v, scale * x * y));
            }
            self.linear.push((u, scale * x * b.constant));
        }
        for &(v, y) in &b.terms {
            self.linear.push((v, scale * a.constant * y));
        }

        self.constant += scale * a.constant * b.constant;
    }

    /// `||members||^2 - t^2` or `||members||^2 - 2 u v`, nonpositive on the cone.
    pub(super) fn cone(members: &[Linear], head: &SocHead<Linear>) -> Self {
        let mut products = Self::default();
        for member in members {
            products.multiply(member, member, 1.0);
        }
        match head {
            SocHead::Standard(t) => products.multiply(t, t, -1.0),
            SocHead::Rotated(u, v) => products.multiply(u, v, -2.0),
        }
        products
    }

    pub(super) fn terms(self) -> Result<QuadraticTerms, GdpError> {
        QuadraticTerms::from_coefficients(self.quadratic, self.linear, self.constant)
            .map_err(|_| GdpError::NumericOverflow)
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct Linear {
    pub(super) constant: f64,
    pub(super) terms: Vec<(VarId, f64)>,
}

impl Linear {
    pub(super) fn constant(x: f64) -> Self {
        Self { constant: x, terms: Vec::new() }
    }

    pub(super) fn variable(v: VarId) -> Self {
        Self { constant: 0.0, terms: vec![(v, 1.0)] }
    }

    pub(super) fn scaled(mut self, scale: f64) -> Self {
        self.constant *= scale;

        for (_, c) in &mut self.terms {
            *c *= scale;
        }
        self
    }

    pub(super) fn add(mut self, rhs: Self) -> Self {
        self.constant += rhs.constant;
        self.terms.extend(rhs.terms);
        self
    }

    pub(super) fn not(self) -> Self {
        Self::constant(1.0).add(self.scaled(-1.0))
    }

    pub(super) fn is_constant(&self) -> bool {
        self.terms.iter().all(|&(_, c)| c == 0.0)
    }

    /// A constant `>= 0`, so a sign row on it would be redundant.
    pub(super) fn is_nonnegative_constant(&self) -> bool {
        self.is_constant() && self.constant >= 0.0
    }

    pub(super) fn normalize(
        &mut self,
        slots: &mut FxHashMap<VarId, usize>,
    ) -> Result<(), GdpError> {
        slots.clear();
        let mut length = 0;

        for i in 0..self.terms.len() {
            let (variable, coefficient) = self.terms[i];

            if !coefficient.is_finite() {
                return Err(GdpError::NumericOverflow);
            }

            if let Some(&slot) = slots.get(&variable) {
                self.terms[slot].1 += coefficient;

                if !self.terms[slot].1.is_finite() {
                    return Err(GdpError::NumericOverflow);
                }
            } else {
                slots.insert(variable, length);
                self.terms[length] = (variable, coefficient);
                length += 1;
            }
        }

        self.terms.truncate(length);
        self.terms.retain(|(_, coefficient)| *coefficient != 0.0);

        if !self.constant.is_finite() {
            return Err(GdpError::NumericOverflow);
        }

        Ok(())
    }
}

#[derive(Debug)]
struct Row {
    name: String,
    residual: Vec<WeightedExpr>,
    linear: Linear,
    lower: f64,
    upper: f64,
    canonical: bool,
    /// How to declare a row with a residual, chosen by [`PlanBuilder::validate`].
    function: RowFunction,
}

/// Register `lower <= function <= upper` in the set its bounds describe.
/// [`PlanBuilder::validate`] rejects two distinct finite bounds.
#[expect(clippy::float_cmp, reason = "only exactly equal bounds define an equality")]
fn add_row<F>(model: &ReformulationWriter<'_>, name: String, function: F, lower: f64, upper: f64)
where
    F: FunctionInSet<EqualTo> + FunctionInSet<LessThan> + FunctionInSet<GreaterThan>,
{
    if lower == upper {
        model.add_constraint(name, Constraint::new(function, EqualTo(lower)));
    } else if lower == f64::NEG_INFINITY {
        model.add_constraint(name, Constraint::new(function, LessThan(upper)));
    } else {
        model.add_constraint(name, Constraint::new(function, GreaterThan(lower)));
    }
}

/// [`add_row`] for a body that is not affine, declared as `function`.
fn add_expression_row(
    model: &ReformulationWriter<'_>,
    name: String,
    (body, function): (Expr<'_>, RowFunction),
    lower: f64,
    upper: f64,
) {
    match function {
        RowFunction::Classified => {
            add_row(model, name, ScalarDynamicFunction::from(body), lower, upper);
        }
        RowFunction::Nonlinear => {
            add_row(model, name, ScalarNonlinearFunction::from(body), lower, upper);
        }
    }
}

/// Cone `||members|| <= t` or rotated cone `||members||^2 <= 2 u v`, `u, v >= 0`.
#[derive(Debug)]
struct Cone {
    name: String,
    members: Vec<Linear>,
    head: SocHead<Linear>,
}

impl Cone {
    fn components_mut(&mut self) -> impl Iterator<Item = &mut Linear> {
        let (first, second) = match &mut self.head {
            SocHead::Standard(t) => (t, None),
            SocHead::Rotated(u, v) => (u, Some(v)),
        };
        std::iter::once(first).chain(second).chain(&mut self.members)
    }

    /// Register the validated cone.
    fn apply(self, model: &ReformulationWriter<'_>) {
        let affine = |linear: Linear| {
            let mut arena = model.__sum_context().borrow_mut();
            let id = if linear.terms.is_empty() {
                arena.constant(linear.constant)
            } else {
                arena.linear(linear.terms, linear.constant)
            };
            drop(arena);
            ScalarAffineFunction::from(Expr::__from_affine_node(id, model.__sum_context()))
        };
        let Self { name, members, head } = self;
        let members: Vec<_> = members.into_iter().map(affine).collect();
        match head {
            SocHead::Standard(t) => {
                model.add_soc_constraint(name, members, affine(t));
            }
            SocHead::Rotated(u, v) => {
                model.add_rotated_soc_constraint(name, members, affine(u), affine(v));
            }
        }
    }
}

#[derive(Debug)]
pub(super) struct PlanBuilder {
    variables: Vec<(VarId, String, Domain, f64, f64)>,
    rows: Vec<Row>,
    cones: Vec<Cone>,
    pub(super) report: GdpReformulationReportData,
    pub(super) locked_variables: FxHashSet<VarId>,
    pub(super) locked_parameters: FxHashSet<ParamId>,
    pub(super) locked_constraints: FxHashSet<ConstraintId>,
    dependency_nodes: FxHashSet<ExprId>,
    dependency_stack: Vec<ExprId>,
    expression_nodes: usize,
    next_variable: usize,
    next_constraint: usize,
    next_cone: usize,
    source_constraints: usize,
    size_limits: GdpSizeLimits,
    planning_limits: GdpPlanningLimits,
    cone_output: super::GdpConeOutput,
    pub(super) forms: RowForms,
    pub(super) logic: LogicCompiler,
    pub(super) generated_nodes: Vec<ExprNode>,
    pub(super) source_nodes: usize,
}

#[derive(Debug)]
pub(super) struct ValidatedPlan(PlanBuilder);

impl PlanBuilder {
    pub(super) fn build(
        model: &ModelCore,
        options: &GdpReformulationOptions,
        forms: RowForms,
    ) -> Result<ValidatedPlan, GdpError> {
        let options = &*options.planned(forms);
        let data = model.gdp();

        validate_m(options.fallback)?;
        validate_m(method_m(options.default_method))?;
        super::hull::validate_method(options.default_method)?;

        for (&handle, &method) in &options.methods {
            if handle.model_id() != model.id() || handle.id().index() >= data.disjunctions.len() {
                return Err(GdpError::ForeignHandle("disjunction"));
            }

            validate_m(method_m(method))?;
            super::hull::validate_method(method)?;
        }

        for (&(model_id, variable), &value) in &options.reference_points {
            if model_id != model.id()
                || variable.is_some_and(|v| v.index() >= model.num_variables())
            {
                return Err(GdpError::ForeignHandle("Hull reference variable"));
            }

            if variable.is_none() {
                return Err(GdpError::ExpectedHullReferenceVariable);
            }

            if !value.is_finite() {
                return Err(GdpError::InvalidHullReference(value));
            }
        }

        for (&handle, &values) in &options.big_m {
            if handle.model_id() != model.id() || handle.id().index() >= data.rows.len() {
                return Err(GdpError::ForeignHandle("conditional row"));
            }

            validate_m(values.lower)?;
            validate_m(values.upper)?;
        }

        for (&handle, &value) in &options.soc_big_m {
            if handle.model_id() != model.id() || handle.id().index() >= data.soc_constraints.len()
            {
                return Err(GdpError::ForeignHandle("conditional cone"));
            }

            validate_m(Some(value))?;
        }

        let methods: FxHashMap<_, _> = options.methods.iter().map(|(h, m)| (h.id(), *m)).collect();
        let overrides = super::Overrides {
            rows: options.big_m.iter().map(|(h, m)| (h.id(), *m)).collect(),
            cones: options.soc_big_m.iter().map(|(h, m)| (h.id(), *m)).collect(),
        };
        let mut plan = Self {
            variables: Vec::new(),
            rows: Vec::new(),
            cones: Vec::new(),
            report: GdpReformulationReportData::default(),
            locked_variables: FxHashSet::default(),
            locked_parameters: FxHashSet::default(),
            locked_constraints: FxHashSet::default(),
            dependency_nodes: FxHashSet::default(),
            dependency_stack: Vec::new(),
            expression_nodes: 0,
            next_variable: model.num_variables(),
            next_constraint: model.constraints().algebraic().len(),
            next_cone: model.num_soc_constraints(),
            source_constraints: model.num_constraints(),
            size_limits: options.size_limits,
            planning_limits: options.planning_limits,
            cone_output: options.cone_output,
            forms,
            logic: LogicCompiler::new(data.booleans.len() + 2),
            generated_nodes: Vec::new(),
            source_nodes: model.arena().len(),
        };

        plan.check_size(0, 0, 0)?;
        plan.report.booleans = data
            .booleans
            .iter()
            .enumerate()
            .map(|(i, b)| GdpBooleanMapping {
                source: BooleanId(u32::try_from(i).expect("Boolean ID")),
                binary: b.binary,
            })
            .collect();

        if !model.has_unreformulated_gdp() {
            return plan.validate(&model.arena(), &data);
        }

        let arena = model.arena();
        let starts = model.__gdp_pending_starts();
        let GdpPendingStarts {
            disjunctions: disjunction_start,
            logical_constraints: logical_start,
            ..
        } = starts;

        let has_hull = matches!(options.default_method, super::GdpMethod::Hull(_))
            || methods.values().any(|m| matches!(m, super::GdpMethod::Hull(_)));

        if has_hull {
            plan.plan_hull(model, options, &data, starts, &methods, &overrides)?;
        } else {
            plan.plan_big_m(model, options, &data, starts, &methods, &overrides, None)?;
        }

        plan.selection_rows(model, &data, disjunction_start, options, &methods)?;
        plan.plan_logic(model, &data, logical_start)?;

        plan.validate(&arena, &data)
    }

    fn selection_rows(
        &mut self,
        model: &ModelCore,
        data: &oximo_core::gdp::GdpSnapshot,
        disjunction_start: usize,
        options: &GdpReformulationOptions,
        methods: &FxHashMap<oximo_core::gdp::DisjunctionId, super::GdpMethod>,
    ) -> Result<(), GdpError> {
        let selection_start = self.report.disjunctions.len();
        self.plan_disjunctions(model, data, disjunction_start)?;

        if selection_start != 0 {
            let slots: FxHashMap<_, _> = self.report.disjunctions[..selection_start]
                .iter()
                .enumerate()
                .map(|(i, d)| (d.source, i))
                .collect();

            for artifacts in self.report.disjunctions.drain(selection_start..).collect::<Vec<_>>() {
                if let Some(&slot) = slots.get(&artifacts.source) {
                    self.report.disjunctions[slot].constraints.extend(artifacts.constraints);
                } else {
                    self.report.disjunctions.push(artifacts);
                }
            }
        }

        for d in &mut self.report.disjunctions {
            d.method = match methods.get(&d.source).copied().unwrap_or(options.default_method) {
                super::GdpMethod::BigM(_) => oximo_core::gdp::GdpMethodKind::BigM,
                super::GdpMethod::Hull(_) => oximo_core::gdp::GdpMethodKind::Hull,
            };
        }

        Ok(())
    }

    /// Choose how each row that is not affine is declared.
    ///
    /// # Errors
    /// Fails when the target supports no declaration of a row, or when
    /// classifying rows needs more private nodes than the planning limit.
    fn choose_functions(
        &mut self,
        source: &ExprArena,
        data: &oximo_core::gdp::GdpSnapshot,
    ) -> Result<(), GdpError> {
        let forms = self.forms;
        let mut arena = None;

        for (index, row) in self.rows.iter_mut().enumerate() {
            if row.residual.is_empty() || forms.takes_every_class(row.lower, row.upper) {
                continue;
            }

            let arena = if let Some(arena) = &arena {
                arena
            } else {
                let additional = self.generated_nodes.len();
                let required = source.len().checked_add(additional).ok_or(GdpError::Capacity)?;
                check_private_nodes(required, self.planning_limits.expression_nodes)?;
                let largest = &mut self.report.planning.private_expression_nodes;
                *largest = required.max(*largest);

                let mut private = source.__clone_with_additional_capacity(additional);
                for node in &self.generated_nodes {
                    private.push(node.clone());
                }
                arena.insert(private)
            };
            let class = row
                .residual
                .iter()
                .map(|term| oximo_expr::classify(arena, term.id()))
                .max()
                .unwrap_or(ExprClass::Linear);

            let Some(function) = forms.function(class, row.lower, row.upper) else {
                let id = ConstraintId(
                    u32::try_from(self.next_constraint + index).map_err(|_| GdpError::Capacity)?,
                );
                let id = GeneratedConstraintId::from_raw(id).into();
                let rows = self.report.rows.iter();
                let cones = self.report.soc_constraints.iter();
                let constraint = rows
                    .filter(|artifacts| artifacts.constraints.contains(&id))
                    .map(|artifacts| &data.rows[artifacts.source.index()].name)
                    .chain(
                        cones
                            .filter(|artifacts| artifacts.constraints.contains(&id))
                            .map(|artifacts| &data.soc_constraints[artifacts.source.index()].name),
                    )
                    .next()
                    .cloned()
                    .unwrap_or_else(|| row.name.as_str().into());

                return Err(GdpError::UnsupportedRow {
                    constraint,
                    function: if class == ExprClass::Quadratic { "quadratic" } else { "nonlinear" },
                    set: set_label(row.lower, row.upper),
                });
            };
            row.function = function;
        }

        Ok(())
    }

    fn validate(
        mut self,
        arena: &ExprArena,
        data: &oximo_core::gdp::GdpSnapshot,
    ) -> Result<ValidatedPlan, GdpError> {
        self.compact_nodes();
        self.choose_functions(arena, data)?;

        // Merge and validate during planning so failure cannot leave appended
        // variables or rows behind.
        let mut coefficient_slots = FxHashMap::default();

        for row in &mut self.rows {
            if row.canonical {
                row.linear.terms.retain(|(_, coefficient)| *coefficient != 0.0);
            } else {
                row.linear.normalize(&mut coefficient_slots)?;
            }

            if row.lower.is_nan()
                || row.upper.is_nan()
                || row.lower == f64::INFINITY
                || row.upper == f64::NEG_INFINITY
            {
                return Err(GdpError::NumericOverflow);
            }

            // `GdpReformulation` emits no `Interval` rows.
            #[expect(clippy::float_cmp, reason = "only exactly equal bounds define an equality")]
            let one_set = row.lower == row.upper
                || row.lower == f64::NEG_INFINITY
                || row.upper == f64::INFINITY;
            debug_assert!(one_set, "generated rows are one-sided or equalities");
            if !one_set {
                return Err(GdpError::Internal("a generated row has two distinct finite bounds"));
            }
        }

        for cone in &mut self.cones {
            for component in cone.components_mut() {
                component.normalize(&mut coefficient_slots)?;
            }
        }

        let base_nodes = self
            .variables
            .len()
            .checked_add(self.generated_nodes.len())
            .ok_or(GdpError::Capacity)?;
        self.expression_nodes = self.rows.iter().try_fold(base_nodes, |total, row| {
            total
                .checked_add(1 + usize::from(!row.residual.is_empty()))
                .and_then(|count| {
                    count.checked_add(row.residual.iter().copied().map(weight_nodes).sum())
                })
                .ok_or(GdpError::Capacity)
        })?;

        self.expression_nodes =
            self.cones.iter().try_fold(self.expression_nodes, |total, cone| {
                total
                    .checked_add(cone.members.len() + cone.head.component_count())
                    .ok_or(GdpError::Capacity)
            })?;
        u32::try_from(arena.len().checked_add(self.expression_nodes).ok_or(GdpError::Capacity)?)
            .map_err(|_| GdpError::Capacity)?;

        self.check_size(0, 0, self.expression_nodes)?;
        Ok(ValidatedPlan(self))
    }

    /// Check total sizes, using a lower bound on nodes until DAG compaction.
    pub(super) fn check_size(
        &self,
        additional_variables: usize,
        additional_rows: usize,
        expression_nodes: usize,
    ) -> Result<(), GdpError> {
        if self.size_limits == GdpSizeLimits::default() {
            return Ok(());
        }

        let variables =
            self.variables.len().checked_add(additional_variables).ok_or(GdpError::Capacity)?;
        let rows =
            self.constraint_count().checked_add(additional_rows).ok_or(GdpError::Capacity)?;
        let minimum_nodes = variables.checked_add(rows).ok_or(GdpError::Capacity)?;

        for (resource, initial, generated, limit) in [
            ("variables", self.next_variable, variables, self.size_limits.variables),
            ("constraints", self.source_constraints, rows, self.size_limits.constraints),
            (
                "expression nodes",
                self.source_nodes,
                expression_nodes.max(minimum_nodes),
                self.size_limits.expression_nodes,
            ),
        ] {
            let required = initial.checked_add(generated).ok_or(GdpError::Capacity)?;

            if let Some(limit) = limit
                && required > limit
            {
                return Err(GdpError::SizeLimit { resource, required, limit });
            }
        }

        Ok(())
    }

    pub(super) fn record_row_expansions(&mut self, count: usize) -> Result<(), GdpError> {
        let required =
            self.report.planning.row_expansions.checked_add(count).ok_or(GdpError::Capacity)?;

        if let Some(limit) = self.planning_limits.row_expansions
            && required > limit
        {
            return Err(GdpError::PlanningLimit { resource: "row expansions", required, limit });
        }

        self.report.planning.row_expansions = required;

        Ok(())
    }

    /// Each copy must contribute two distinct bound rows, even when ancestors
    /// transform them.
    pub(super) fn check_hull_copies(&self, additional: usize) -> Result<(), GdpError> {
        if self.size_limits == GdpSizeLimits::default() {
            return Ok(());
        }

        let copies =
            self.report.hull_variables.len().checked_add(additional).ok_or(GdpError::Capacity)?;
        let rows = copies.checked_mul(2).ok_or(GdpError::Capacity)?;

        self.check_size(additional, rows.saturating_sub(self.constraint_count()), 0)
    }

    /// Planned algebraic rows and cones.
    fn constraint_count(&self) -> usize {
        self.rows.len() + self.cones.len()
    }

    /// Affine fast paths need no expression rewrites in the committed arena.
    /// Retain only nonlinear DAGs and report activations, preserving sharing.
    fn compact_nodes(&mut self) {
        if self.generated_nodes.is_empty() {
            return;
        }

        let mut reachable = vec![false; self.generated_nodes.len()];
        let mut stack: Vec<_> = self
            .rows
            .iter()
            .flat_map(|r| r.residual.iter().map(|t| t.id()))
            .chain(self.report.hull_variables.iter().map(|m| m.activation))
            .chain(self.report.hull_epigraphs.iter().map(|m| m.activation))
            .collect();

        while let Some(id) = stack.pop() {
            if id.index() < self.source_nodes {
                continue;
            }

            let slot = id.index() - self.source_nodes;
            if std::mem::replace(&mut reachable[slot], true) {
                continue;
            }

            match &self.generated_nodes[slot] {
                ExprNode::Add(cs) | ExprNode::Mul(cs) | ExprNode::Min(cs) | ExprNode::Max(cs) => {
                    stack.extend(cs);
                }
                ExprNode::Unary(_, c) => stack.push(*c),
                ExprNode::Pow(a, b)
                | ExprNode::Div(a, b)
                | ExprNode::Atan2(a, b)
                | ExprNode::Binary(_, a, b) => {
                    stack.push(*a);
                    stack.push(*b);
                }
                _ => {}
            }
        }

        let mut remapping = vec![ExprId(0); reachable.len()];
        let mut next = self.source_nodes;

        for (i, &keep) in reachable.iter().enumerate() {
            if keep {
                remapping[i] = ExprId(u32::try_from(next).expect("planned expression ID"));
                next += 1;
            }
        }

        let remap = |id: ExprId| {
            if id.index() < self.source_nodes {
                id
            } else {
                remapping[id.index() - self.source_nodes]
            }
        };

        self.generated_nodes = std::mem::take(&mut self.generated_nodes)
            .into_iter()
            .enumerate()
            .filter_map(|(i, mut node)| {
                if !reachable[i] {
                    return None;
                }

                remap_node(&mut node, &remap);
                Some(node)
            })
            .collect();

        for row in &mut self.rows {
            for term in &mut row.residual {
                *term = term.with_id(remap(term.id()));
            }
        }

        for mapping in &mut self.report.hull_variables {
            mapping.activation = remap(mapping.activation);
        }
        for mapping in &mut self.report.hull_epigraphs {
            mapping.activation = remap(mapping.activation);
        }
    }

    pub(super) fn row_count(&self) -> usize {
        self.rows.len()
    }

    pub(super) fn row_ids(&self, start: usize) -> Result<Vec<ConstraintId>, GdpError> {
        (start..self.rows.len())
            .map(|i| {
                u32::try_from(self.next_constraint + i)
                    .map(ConstraintId)
                    .map_err(|_| GdpError::Capacity)
            })
            .collect()
    }

    pub(super) fn row(
        &mut self,
        model: &ModelCore,
        source: Option<&[WeightedExpr]>,
        linear: Linear,
        lower: f64,
        upper: f64,
    ) -> Result<ConstraintId, GdpError> {
        self.check_size(0, 1, 0)?;
        self.record_row_expansions(1)?;
        let index = self.next_constraint.checked_add(self.rows.len()).ok_or(GdpError::Capacity)?;
        let id = ConstraintId(u32::try_from(index).map_err(|_| GdpError::Capacity)?);
        let mut name = format!("__oximo_gdp_row{index}");

        if model.constraint_id(&name).is_some() {
            let base = name;
            let mut suffix = 1_u64;
            name = format!("{base}_{suffix}");

            while model.constraint_id(&name).is_some() {
                suffix += 1;
                name = format!("{base}_{suffix}");
            }
        }

        // Distinct row indices have disjoint names.
        self.rows.push(Row {
            name,
            residual: source.unwrap_or_default().to_vec(),
            linear,
            lower,
            upper,
            canonical: false,
            function: RowFunction::Classified,
        });

        Ok(id)
    }

    /// Plan the cone `||members|| <= t` or `||members||^2 <= 2 u v`.
    pub(super) fn cone(
        &mut self,
        model: &ModelCore,
        members: Vec<Linear>,
        head: SocHead<Linear>,
    ) -> Result<SocConstraintId, GdpError> {
        debug_assert!(!members.is_empty(), "a planned cone needs a member");
        debug_assert!(self.cone_output != super::GdpConeOutput::Algebraic, "algebraic cone output");
        let (members, head) = match (self.cone_output, head) {
            (super::GdpConeOutput::Standard, head @ SocHead::Rotated(..)) => {
                let (members, head) = standard_cone(&members, &head);
                (members, SocHead::Standard(head))
            }

            // `||w|| <= t` iff `||w||^2 <= 2 (t / 2) t`, `t >= 0`.
            (super::GdpConeOutput::Rotated, SocHead::Standard(t)) => {
                (members, SocHead::Rotated(t.clone().scaled(0.5), t))
            }
            (_, head) => (members, head),
        };
        self.check_size(0, 1, 0)?;
        self.record_row_expansions(1)?;
        let index = self.next_cone.checked_add(self.cones.len()).ok_or(GdpError::Capacity)?;
        let id = SocConstraintId(u32::try_from(index).map_err(|_| GdpError::Capacity)?);
        let mut name = format!("__oximo_gdp_cone{index}");

        if model.soc_constraint_id(&name).is_some() {
            let base = name;
            let mut suffix = 1_u64;
            name = format!("{base}_{suffix}");

            while model.soc_constraint_id(&name).is_some() {
                suffix += 1;
                name = format!("{base}_{suffix}");
            }
        }

        self.cones.push(Cone { name, members, head });

        Ok(id)
    }

    /// Whether cones must be written as quadratic rows.
    pub(super) fn algebraic_cones(&self) -> bool {
        self.cone_output == super::GdpConeOutput::Algebraic
    }

    /// Whether a cone can replace the quadratic side `lower <= body <= upper`,
    /// as an explicit cone or as a quadratic `<=` row.
    pub(super) fn writes_cone(&self, lower: f64, upper: f64) -> bool {
        self.forms.writes_cone(self.cone_output, lower, upper)
    }

    /// Whether every side of `lower <= body <= upper` can be a nonlinear row.
    pub(super) fn nonlinear(&self, lower: f64, upper: f64) -> bool {
        self.forms.rows.nonlinear.covers(lower, upper)
    }

    /// Plan a relaxed cone in the backend's form, with the head copies that
    /// algebraic output squares.
    pub(super) fn cone_constraints(
        &mut self,
        model: &ModelCore,
        members: Vec<Linear>,
        head: SocHead<Linear>,
    ) -> Result<(Vec<GdpGeneratedConstraint>, Vec<GeneratedVarId>), GdpError> {
        if !self.algebraic_cones() {
            let id = self.cone(model, members, head)?;
            return Ok((vec![GeneratedSocConstraintId::from_raw(id).into()], Vec::new()));
        }

        let (head, copies) = self.head_copies(model, head, |_| f64::INFINITY)?;
        let terms = Products::cone(&members, &head).terms()?;
        let index = self.source_nodes.checked_add(self.generated_nodes.len());
        let node = ExprId(index.and_then(|i| u32::try_from(i).ok()).ok_or(GdpError::Capacity)?);
        self.generated_nodes.push(ExprNode::Quadratic(std::sync::Arc::new(terms)));
        let residual = [WeightedExpr::once(node)];
        let mut ids =
            vec![self.row(model, Some(&residual), Linear::default(), f64::NEG_INFINITY, 0.0)?];
        for (_, definition, _) in &copies {
            ids.push(self.row(model, None, definition.clone(), 0.0, 0.0)?);
        }

        // Carries `head >= 0` as their lb.
        for head in head.iter().filter(|head| head.is_constant() && !head.is_nonnegative_constant())
        {
            ids.push(self.row(model, None, head.clone(), 0.0, f64::INFINITY)?);
        }

        let constraints = ids.into_iter().map(|id| GeneratedConstraintId::from_raw(id).into());
        let copies = copies.into_iter().map(|(v, ..)| GeneratedVarId::from_raw(v));
        Ok((constraints.collect(), copies.collect()))
    }

    /// Replace each nonconstant head component `h` by a copy `s` in `[0, inf)`.
    /// Returns the new head and each copy with its definition `s - h`.
    pub(super) fn head_copies(
        &mut self,
        model: &ModelCore,
        head: SocHead<Linear>,
        mut upper: impl FnMut(&Linear) -> f64,
    ) -> Result<(SocHead<Linear>, HeadCopies), GdpError> {
        let mut copies = Vec::new();
        let head = head.try_map(|component| {
            if component.is_constant() {
                return Ok(component);
            }
            let upper = upper(&component).max(0.0);
            let copy = self.push_variable(model, Domain::Real, 0.0, upper)?;
            copies.push((copy, Linear::variable(copy).add(component.scaled(-1.0)), upper));
            Ok::<_, GdpError>(Linear::variable(copy))
        })?;

        Ok((head, copies))
    }

    /// Numeric bodies are normalized before checked shifts append or update
    /// distinct indicator coefficients.
    pub(super) fn numeric_row(
        &mut self,
        model: &ModelCore,
        source: Option<&[WeightedExpr]>,
        linear: Linear,
        lower: f64,
        upper: f64,
    ) -> Result<ConstraintId, GdpError> {
        let id = self.row(model, source, linear, lower, upper)?;
        self.rows.last_mut().expect("appended row").canonical = true;

        Ok(id)
    }

    /// Bounds of the planned variables, in ID order.
    pub(super) fn variable_bounds(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.variables.iter().map(|&(_, _, _, lower, upper)| (lower, upper))
    }

    pub(super) fn auxiliary(&mut self, model: &ModelCore) -> Result<Linear, GdpError> {
        Ok(Linear::variable(self.variable(model, Domain::Binary, 0.0, 1.0)?))
    }

    pub(super) fn variable(
        &mut self,
        model: &ModelCore,
        domain: Domain,
        lower: f64,
        upper: f64,
    ) -> Result<VarId, GdpError> {
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(GdpError::NumericOverflow);
        }

        self.push_variable(model, domain, lower, upper)
    }

    fn push_variable(
        &mut self,
        model: &ModelCore,
        domain: Domain,
        lower: f64,
        upper: f64,
    ) -> Result<VarId, GdpError> {
        self.check_size(1, 0, 0)?;
        let index =
            self.next_variable.checked_add(self.variables.len()).ok_or(GdpError::Capacity)?;
        let id = VarId(u32::try_from(index).map_err(|_| GdpError::Capacity)?);
        let name = model.__gdp_unique_variable_name(&format!("__oximo_gdp_aux{index}"));
        self.variables.push((id, name, domain, lower, upper));
        self.report.variables.push(oximo_core::GeneratedVarId::from_raw(id));

        Ok(id)
    }

    pub(super) fn dependencies(&mut self, arena: &oximo_expr::ExprArena, root: ExprId) {
        self.dependency_stack.push(root);

        while let Some(id) = self.dependency_stack.pop() {
            if !self.dependency_nodes.insert(id) {
                continue;
            }

            match arena.get(id) {
                ExprNode::Var(v) => {
                    self.locked_variables.insert(*v);
                }
                ExprNode::Param(p) => {
                    self.locked_parameters.insert(*p);
                }
                ExprNode::Linear { coeffs, .. } => self
                    .locked_variables
                    .extend(coeffs.iter().filter(|(_, c)| *c != 0.0).map(|(v, _)| *v)),
                ExprNode::Quadratic(q) => self.locked_variables.extend(q.variables()),
                ExprNode::Add(cs) | ExprNode::Mul(cs) | ExprNode::Min(cs) | ExprNode::Max(cs) => {
                    self.dependency_stack.extend(cs);
                }
                ExprNode::Unary(_, c) => self.dependency_stack.push(*c),
                ExprNode::Pow(a, b)
                | ExprNode::Div(a, b)
                | ExprNode::Atan2(a, b)
                | ExprNode::Binary(_, a, b) => {
                    self.dependency_stack.push(*a);
                    self.dependency_stack.push(*b);
                }
                ExprNode::Const(_) => {}
            }
        }
    }
}

impl ValidatedPlan {
    pub(super) fn summary(&self) -> GdpPlanningSummary {
        let plan = &self.0;
        let generated = GdpModelSize {
            variables: plan.variables.len(),
            constraints: plan.constraint_count(),
            expression_nodes: plan.expression_nodes,
        };

        GdpPlanningSummary {
            planning: plan.report.planning,
            generated,
            total: GdpModelSize {
                variables: plan.next_variable + generated.variables,
                constraints: plan.source_constraints + generated.constraints,
                expression_nodes: plan.source_nodes + generated.expression_nodes,
            },
            hull_copies: plan.report.hull_variables.len(),
            hull_patterns: plan.report.hull_patterns.len(),
        }
    }

    pub(super) fn apply(self, model: &ReformulationWriter<'_>) -> GdpReformulationReport {
        let Self(plan) = self;
        let PlanBuilder {
            variables,
            rows,
            cones,
            report,
            locked_variables,
            locked_parameters,
            locked_constraints,
            expression_nodes,
            generated_nodes,
            source_nodes,
            next_variable,
            next_constraint,
            next_cone,
            ..
        } = plan;

        let mut report = report;
        report.generated_variables = next_variable..next_variable + variables.len();
        report.generated_rows = next_constraint..next_constraint + rows.len();
        report.generated_soc_constraints = next_cone..next_cone + cones.len();
        let shift = variables.len();
        let remap = |id: ExprId| {
            if id.index() < source_nodes {
                id
            } else {
                ExprId(u32::try_from(id.index() + shift).expect("validated expression capacity"))
            }
        };

        for mapping in &mut report.hull_variables {
            mapping.activation = remap(mapping.activation);
        }
        for mapping in &mut report.hull_epigraphs {
            mapping.activation = remap(mapping.activation);
        }

        let report = GdpReformulationReport::from(report).__with_model_id(model.id());

        if report.rows.is_empty()
            && report.soc_constraints.is_empty()
            && report.disjunctions.is_empty()
            && report.logical_constraints.is_empty()
        {
            return report;
        }

        model.__gdp_reserve(variables.len(), rows.len(), expression_nodes);

        for (id, name, domain, lower, upper) in variables {
            let variable = model.var(name).domain(domain).bounds(lower, upper).build();
            assert_eq!(variable.var_id(), Some(id));
        }

        {
            let mut arena = model.__sum_context().borrow_mut();

            for mut node in generated_nodes {
                remap_node(&mut node, &remap);
                arena.push(node);
            }
        }

        for row in rows {
            let mut arena = model.__sum_context().borrow_mut();
            let correction = if row.linear.terms.is_empty() {
                arena.constant(row.linear.constant)
            } else {
                arena.linear(row.linear.terms, row.linear.constant)
            };

            let affine = row.residual.is_empty();
            let id = if affine {
                correction
            } else {
                let children = row
                    .residual
                    .into_iter()
                    .map(|term| {
                        let term = term.with_id(remap(term.id()));
                        let Ok(id) = push_weighted(term, |node| {
                            Ok::<_, std::convert::Infallible>(arena.push(node))
                        });
                        id
                    })
                    .chain(std::iter::once(correction))
                    .collect();
                arena.push(ExprNode::Add(children))
            };

            drop(arena);
            let context = model.__sum_context();

            if affine {
                let function = ScalarAffineFunction::from(Expr::__from_affine_node(id, context));
                add_row(model, row.name, function, row.lower, row.upper);
            } else {
                // Nonlinear residuals retain symbolic bodies.
                let body = Expr::new(id, context);
                add_expression_row(model, row.name, (body, row.function), row.lower, row.upper);
            }
        }

        for cone in cones {
            cone.apply(model);
        }

        model.__gdp_finish(
            report.clone(),
            locked_variables.into_iter().collect(),
            locked_parameters.into_iter().collect(),
            locked_constraints.into_iter().collect(),
        );

        report
    }
}

/// Nodes that [`push_weighted`] adds for `term`.
fn weight_nodes(term: WeightedExpr) -> usize {
    match (term.is_unit(), term.is_negative()) {
        (true, false) => 0,
        (true, true) => 1,
        (false, _) => 2,
    }
}

/// Write `term` as a single node.
pub(super) fn push_weighted<E>(
    term: WeightedExpr,
    mut push: impl FnMut(ExprNode) -> Result<ExprId, E>,
) -> Result<ExprId, E> {
    match (term.is_unit(), term.is_negative()) {
        (true, false) => Ok(term.id()),
        (true, true) => push(ExprNode::Unary(UnaryOp::Neg, term.id())),
        (false, _) => {
            let weight = push(ExprNode::Const(term.weight()))?;
            push(ExprNode::Mul([weight, term.id()].into_iter().collect()))
        }
    }
}

fn remap_node(node: &mut ExprNode, remap: &impl Fn(ExprId) -> ExprId) {
    match node {
        ExprNode::Add(cs) | ExprNode::Mul(cs) | ExprNode::Min(cs) | ExprNode::Max(cs) => {
            for id in cs {
                *id = remap(*id);
            }
        }
        ExprNode::Unary(_, id) => *id = remap(*id),
        ExprNode::Pow(a, b)
        | ExprNode::Div(a, b)
        | ExprNode::Atan2(a, b)
        | ExprNode::Binary(_, a, b) => {
            *a = remap(*a);
            *b = remap(*b);
        }
        _ => {}
    }
}
