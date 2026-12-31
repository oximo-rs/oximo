//! Human-readable rendering of models, constraints, objectives, and expressions.
//!
//! Everything here is a lazy adapter holding `&Model`. The model's `RefCell`s
//! are borrowed at format time, so do not format one while holding a mutable
//! borrow of the arena or registries.

use std::fmt;

use oximo_expr::{Expr, ExprArena, ExprId, RenderLimit, VarId};

use crate::constraint::{ConstraintId, Sense};
use crate::domain::Domain;
use crate::indicator::IndicatorConstraintId;
use crate::model::ModelCore;
use crate::soc::SocConstraintId;
use crate::sos::SosConstraintId;
use crate::var::{ResolvedVariable as Variable, var_name};

#[cfg(feature = "gdp")]
mod gdp;
#[cfg(feature = "gdp")]
pub use gdp::{
    BooleanDisplay, DisjunctConstraintDisplay, DisjunctSocConstraintDisplay, DisjunctionDisplay,
    GdpDisplay, GdpHullQuadraticFallbackDisplay, LogicalConstraintDisplay, LogicalExprDisplay,
};

/// Compact `f64` rendering (shortest round-trip).
fn fmt_num(v: f64) -> String {
    if v == 0.0 { "0".to_string() } else { format!("{v}") }
}

/// Write one expression, cut at [`DISPLAY_LIMIT`](crate::DISPLAY_LIMIT) unless `f` is alternate.
pub(crate) fn write_expr(
    f: &mut fmt::Formatter<'_>,
    arena: &ExprArena,
    id: ExprId,
    resolve: &impl Fn(VarId) -> String,
) -> fmt::Result {
    let limit = render_limit(f);
    oximo_expr::write_expr(f, arena, id, resolve, limit)
}

fn render_limit(f: &fmt::Formatter<'_>) -> RenderLimit {
    if f.alternate() { RenderLimit::Unlimited } else { RenderLimit::default() }
}

/// Write one indented line.
pub(crate) fn write_line(f: &mut fmt::Formatter<'_>, item: &impl fmt::Display) -> fmt::Result {
    f.write_str("  ")?;
    item.fmt(f)?;
    f.write_str("\n")
}

/// Displays one expression as infix algebra, e.g. `3 x + 4 y - z`.
/// Built by [`Model::display_expr`](crate::ModelCore::display_expr)/[`Model::display_expr_id`](crate::ModelCore::display_expr_id).
#[derive(Debug)]
pub struct ExprDisplay<'a> {
    model: &'a ModelCore,
    id: ExprId,
}

impl fmt::Display for ExprDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let arena = self.model.arena.borrow();
        let vars = self.model.variables.borrow();
        write_expr(f, &arena, self.id, &|v| var_name(&vars, v))
    }
}

/// Displays one constraint as `name: lhs <= rhs` (or a range / equality).
/// Built by [`Model::display_row`](crate::ModelCore::display_row).
#[derive(Debug)]
pub struct ConstraintDisplay<'a> {
    model: &'a ModelCore,
    id: ConstraintId,
}

impl fmt::Display for ConstraintDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let arena = self.model.arena.borrow();
        let vars = self.model.variables.borrow();
        let constraints = self.model.constraints.borrow();
        let c = &constraints[self.id.index()];
        let resolve = |v| var_name(&vars, v);
        write!(f, "{}: ", c.name)?;
        if c.is_range() {
            write!(f, "{} {} ", fmt_num(c.lower), Sense::Le)?;
        }
        write_expr(f, &arena, c.lhs, &resolve)?;
        match c.as_single() {
            Some((sense, rhs)) => write!(f, " {sense} {}", fmt_num(rhs))?,
            None if c.is_range() => write!(f, " {} {}", Sense::Le, fmt_num(c.upper))?,
            None => f.write_str(" free")?,
        }
        if !c.active {
            f.write_str(" (inactive)")?;
        }
        Ok(())
    }
}

/// Displays the objective as `minimize <expr>`/`maximize <expr>`/`feasibility`.
/// Built by [`Model::display_objective`](crate::ModelCore::display_objective).
#[derive(Debug)]
pub struct ObjectiveDisplay<'a> {
    model: &'a ModelCore,
}

impl fmt::Display for ObjectiveDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.model.is_feasibility() {
            return f.write_str("feasibility");
        }
        // Copy `(sense, expr)` out so the objective borrow ends before the
        // expression rendering takes its own borrows.
        let obj = self.model.objective.borrow().as_ref().map(|o| (o.sense, o.expr));
        let Some((sense, expr)) = obj else {
            return f.write_str("(no objective)");
        };
        write!(f, "{sense} ")?;

        ExprDisplay { model: self.model, id: expr }.fmt(f)
    }
}

/// Displays one second-order cone constraint as `name: ||t1, t2|| <= bound`.
/// Built by [`Model::display_soc`](crate::ModelCore::display_soc).
#[derive(Debug)]
pub struct SocDisplay<'a> {
    model: &'a ModelCore,
    id: SocConstraintId,
}

#[derive(Debug)]
pub struct SosDisplay<'a> {
    model: &'a ModelCore,
    id: SosConstraintId,
}

#[derive(Debug)]
pub struct IndicatorDisplay<'a> {
    model: &'a ModelCore,
    id: IndicatorConstraintId,
}

impl fmt::Display for IndicatorDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let arena = self.model.arena.borrow();
        let vars = self.model.variables.borrow();
        let indicators = self.model.indicator_constraints.borrow();
        let c = &indicators[self.id.index()];
        let resolve = |v| var_name(&vars, v);
        write!(f, "{}: {} = {} -> ", c.name, resolve(c.trigger), u8::from(c.active_value))?;
        if c.is_range() {
            write!(f, "{} <= ", fmt_num(c.lower))?;
        }
        write_expr(f, &arena, c.lhs, &resolve)?;
        match c.as_single() {
            Some((sense, rhs)) => write!(f, " {sense} {}", fmt_num(rhs))?,
            None if c.is_range() => write!(f, " <= {}", fmt_num(c.upper))?,
            None => f.write_str(" free")?,
        }
        if !c.active {
            f.write_str(" (inactive)")?;
        }
        Ok(())
    }
}

impl fmt::Display for SosDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let vars = self.model.variables.borrow();
        let sos = self.model.sos_constraints.borrow();
        let c = &sos[self.id.index()];
        write!(f, "{}: {} [", c.name, c.sos_type)?;
        for (i, member) in c.members.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{}: {}", var_name(&vars, member.variable), fmt_num(member.weight))?;
        }
        f.write_str("]")?;
        if !c.active {
            f.write_str(" (inactive)")?;
        }
        Ok(())
    }
}

impl fmt::Display for SocDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let arena = self.model.arena.borrow();
        let vars = self.model.variables.borrow();
        let socs = self.model.soc_constraints.borrow();
        let c = &socs[self.id.index()];
        write!(f, "{}: ", c.name)?;
        write_soc_body(f, &arena, c.terms(), c.head(), &|v| var_name(&vars, v))?;
        if !c.active {
            f.write_str(" (inactive)")?;
        }
        Ok(())
    }
}

/// `||w|| <= t` or `||w||^2 <= 2 (u) (v), u >= 0, v >= 0`.
pub(crate) fn write_soc_body(
    f: &mut fmt::Formatter<'_>,
    arena: &ExprArena,
    terms: &[ExprId],
    head: crate::SocHead<ExprId>,
    resolve: &impl Fn(VarId) -> String,
) -> fmt::Result {
    f.write_str("||")?;
    for (i, t) in terms.iter().enumerate() {
        if i > 0 {
            f.write_str(", ")?;
        }
        write_expr(f, arena, *t, resolve)?;
    }
    match head {
        crate::SocHead::Standard(t) => {
            write!(f, "|| {} ", Sense::Le)?;
            write_expr(f, arena, t, resolve)
        }
        crate::SocHead::Rotated(u, v) => {
            let limit = render_limit(f);
            let mut text = [String::new(), String::new()];
            for (text, id) in text.iter_mut().zip([u, v]) {
                oximo_expr::write_expr(text, arena, id, resolve, limit)?;
            }

            let [u, v] = text;
            write!(f, "||^2 {} 2 ({u}) ({v}), {u} {} 0, {v} {} 0", Sense::Le, Sense::Ge, Sense::Ge)
        }
    }
}

/// One `vars` section line: bounds relation plus a domain suffix,
/// e.g. `0 <= y <= 1, binary`.
fn write_var_line(f: &mut fmt::Formatter<'_>, v: &Variable) -> fmt::Result {
    match (v.lb.is_finite(), v.ub.is_finite()) {
        (true, true) if v.lb.total_cmp(&v.ub).is_eq() => {
            write!(f, "{} = {}", v.name, fmt_num(v.lb))?;
        }
        (true, true) => write!(f, "{} <= {} <= {}", fmt_num(v.lb), v.name, fmt_num(v.ub))?,
        (true, false) => write!(f, "{} >= {}", v.name, fmt_num(v.lb))?,
        (false, true) => write!(f, "{} <= {}", v.name, fmt_num(v.ub))?,
        (false, false) => write!(f, "{} free", v.name)?,
    }
    if v.domain == Domain::Real { Ok(()) } else { write!(f, ", {}", v.domain) }
}

impl ModelCore {
    /// Display adapter for an expression handle, resolving variable names
    /// against this model.
    #[must_use]
    pub fn display_expr<D: oximo_expr::Degree>(&self, e: Expr<'_, D>) -> ExprDisplay<'_> {
        self.display_expr_id(e.id())
    }

    /// Display adapter for a raw [`ExprId`] (as stored in constraints and the
    /// objective).
    #[must_use]
    pub fn display_expr_id(&self, id: ExprId) -> ExprDisplay<'_> {
        ExprDisplay { model: self, id }
    }

    /// Display adapter for one algebraic constraint.
    #[must_use]
    pub fn display_row(&self, id: ConstraintId) -> ConstraintDisplay<'_> {
        ConstraintDisplay { model: self, id }
    }

    /// Display adapter for the objective (`minimize <expr>`/`maximize <expr>`/
    /// `feasibility`/`(no objective)`).
    #[must_use]
    pub fn display_objective(&self) -> ObjectiveDisplay<'_> {
        ObjectiveDisplay { model: self }
    }

    /// Display adapter for one second-order cone constraint.
    #[must_use]
    pub fn display_soc(&self, id: SocConstraintId) -> SocDisplay<'_> {
        SocDisplay { model: self, id }
    }

    #[must_use]
    pub fn display_sos(&self, id: SosConstraintId) -> SosDisplay<'_> {
        SosDisplay { model: self, id }
    }

    #[must_use]
    pub fn display_indicator(&self, id: IndicatorConstraintId) -> IndicatorDisplay<'_> {
        IndicatorDisplay { model: self, id }
    }
}

/// Pretty-print the whole model as readable algebra:
///
/// ```text
/// Model 'diet'
/// minimize 3 x + 4 y
/// s.t.
///   c1: x + 2 y <= 14
///   c2: 3 x - y >= 0
/// vars
///   x >= 0
///   y >= 0
/// ```
///
/// Sections (`s.t.`, `vars`, `params`) are omitted when empty. The objective
/// line is omitted when no objective was declared.
impl fmt::Display for ModelCore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Model '{}'", self.name)?;
        #[cfg(feature = "gdp")]
        {
            let data = self.gdp.borrow();
            if !data.booleans.is_empty()
                || !data.rows.is_empty()
                || !data.soc_constraints.is_empty()
                || !data.disjunctions.is_empty()
                || !data.logical_constraints.is_empty()
            {
                let pending = data.has_pending();
                writeln!(
                    f,
                    "GDP: {} Boolean decisions, {} conditional rows, {} disjunctions, {} logical constraints ({})",
                    data.booleans.len(),
                    data.rows.len(),
                    data.disjunctions.len(),
                    data.logical_constraints.len(),
                    if pending { "pending reformulation" } else { "reformulated" }
                )?;
            }
        }

        if self.is_feasibility() || self.objective.borrow().is_some() {
            self.display_objective().fmt(f)?;
            writeln!(f)?;
        }
        #[cfg(feature = "gdp")]
        self.display_gdp().fmt(f)?;
        let n_constraints = self.constraints.borrow().len();
        let n_socs = self.soc_constraints.borrow().len();
        let n_sos = self.sos_constraints.borrow().len();
        let n_indicators = self.indicator_constraints.borrow().len();
        if n_constraints + n_socs + n_sos + n_indicators + self.num_psd_constraints() > 0 {
            let n_constraints = u32::try_from(n_constraints).expect("constraint count fits u32");
            let n_socs = u32::try_from(n_socs).expect("soc count fits u32");
            let n_sos = u32::try_from(n_sos).expect("sos count fits u32");
            let n_indicators = u32::try_from(n_indicators).expect("indicator count fits u32");
            writeln!(f, "s.t.")?;

            for i in 0..n_constraints {
                write_line(f, &self.display_row(ConstraintId(i)))?;
            }

            for i in 0..n_socs {
                write_line(f, &self.display_soc(SocConstraintId(i)))?;
            }
            for constraint in self.psd_constraints.borrow().iter() {
                let arena = self.arena.borrow();
                let vars = self.variables.borrow();
                write!(
                    f,
                    "  {}: symmetric {}x{} [",
                    constraint.name,
                    constraint.matrix.side_dimension(),
                    constraint.matrix.side_dimension()
                )?;
                for (index, &entry) in constraint.matrix.upper_triangle().iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    write_expr(f, &arena, entry, &|v| var_name(&vars, v))?;
                }
                writeln!(f, "] in PSD{}", if constraint.active { "" } else { " (inactive)" })?;
            }
            for i in 0..n_sos {
                write_line(f, &self.display_sos(SosConstraintId(i)))?;
            }
            for i in 0..n_indicators {
                write_line(f, &self.display_indicator(IndicatorConstraintId(i)))?;
            }
        }
        {
            let vars = self.resolved_variables();
            if !vars.is_empty() {
                writeln!(f, "vars")?;
                for v in &vars {
                    f.write_str("  ")?;
                    write_var_line(f, v)?;
                    writeln!(f)?;
                }
            }
        }
        let params = self.parameters.borrow();
        if !params.is_empty() {
            let arena = self.arena.borrow();
            writeln!(f, "params")?;
            for p in params.iter() {
                writeln!(f, "  {} = {}", p.name, fmt_num(arena.param_value(p.id)))?;
            }
        }
        Ok(())
    }
}

/// Render a source constraint with its original function and set.
#[derive(Debug)]
pub struct SemanticConstraintDisplay<'a> {
    model: &'a ModelCore,
    handle: crate::ConstraintHandle,
}

impl ModelCore {
    /// Render the semantic source, independently of its lowered rows.
    ///
    /// # Errors
    /// Returns an ownership error for a handle from another model.
    pub fn display_constraint<F, S>(
        &self,
        handle: crate::ConstraintHandle<F, S>,
    ) -> Result<SemanticConstraintDisplay<'_>, oximo_expr::ModelMismatchError> {
        self.ensure_model_id(handle.model_id())?;
        Ok(SemanticConstraintDisplay { model: self, handle: handle.erase() })
    }
}

impl fmt::Display for SemanticConstraintDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let record = self
            .model
            .semantic_constraint(self.handle)
            .map_err(|_| fmt::Error)?
            .ok_or(fmt::Error)?;
        match record.id {
            crate::SemanticConstraintId::SecondOrderCone(id) => {
                return self.model.display_soc(id).fmt(f);
            }
            crate::SemanticConstraintId::SpecialOrderedSet(id) => {
                return self.model.display_sos(id).fmt(f);
            }
            crate::SemanticConstraintId::Indicator(id) => {
                return self.model.display_indicator(id).fmt(f);
            }
            _ => {}
        }
        write!(f, "{}: ", record.name)?;

        if let Some(root) = match record.pair.function.representation() {
            crate::FunctionRepresentationRef::Scalar(root) => Some(root),
            _ => None,
        } {
            self.model.display_expr_id(root).fmt(f)?;
        } else {
            write!(f, "{:?}", record.pair.function)?;
        }

        let set = record.pair.set;

        if let Some(value) = set.downcast_ref::<crate::LessThan>() {
            write!(f, " <= {}", fmt_num(value.0))?;
        } else if let Some(value) = set.downcast_ref::<crate::GreaterThan>() {
            write!(f, " >= {}", fmt_num(value.0))?;
        } else if let Some(value) = set.downcast_ref::<crate::EqualTo>() {
            write!(f, " = {}", fmt_num(value.0))?;
        } else if let Some(value) = set.downcast_ref::<crate::Interval>() {
            write!(f, " in [{}, {}]", fmt_num(value.lower), fmt_num(value.upper))?;
        } else {
            write!(f, " in {set:?}")?;
        }

        if !record.active {
            f.write_str(" (inactive)")?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::constraint::Relate;
    use crate::sos::SosType;

    #[test]
    fn full_model_snapshot() {
        let m = crate::Model::untyped("diet");
        let x = m.__untyped_var("x").lb(0.0).build();
        let y = m.__untyped_var("y").lb(0.0).build();
        m.__core_add_constraint("c1", (x + 2.0 * y).le(14.0));
        m.__core_add_constraint("c2", (3.0 * x - y).ge(0.0));
        m.__core_minimize(3.0 * x + 4.0 * y);

        let expected = "Model 'diet'\n\
                        minimize 3 x + 4 y\n\
                        s.t.\n\
                        \x20 c1: x + 2 y <= 14\n\
                        \x20 c2: 3 x - y >= 0\n\
                        vars\n\
                        \x20 x >= 0\n\
                        \x20 y >= 0\n";
        assert_eq!(format!("{m}"), expected);
    }

    #[test]
    fn constraint_variants_render() {
        let m = crate::Model::untyped("t");
        let x = m.__untyped_var("x").build();
        let eq = m.__core_add_constraint("e", x.eq(5.0));
        assert_eq!(m.display_row(eq.row_id()).to_string(), "e: x = 5");

        m.__untyped_add_range("r", x, 2.0, 10.0);
        let r = m.constraint_id("r").unwrap();
        assert_eq!(m.display_row(r).to_string(), "r: 2 <= x <= 10");

        let ge = m.__core_add_constraint("g", x.ge(1.0));
        m.constraints.borrow_mut()[ge.index()].active = false;
        assert_eq!(m.display_row(ge.row_id()).to_string(), "g: x >= 1 (inactive)");
    }

    #[test]
    fn objective_and_feasibility() {
        let m = crate::Model::untyped("t");
        let x = m.__untyped_var("x").build();
        assert_eq!(m.display_objective().to_string(), "(no objective)");
        m.__core_maximize(x);
        assert_eq!(m.display_objective().to_string(), "maximize x");

        let f = crate::Model::untyped("f");
        f.__feasibility();
        assert_eq!(f.display_objective().to_string(), "feasibility");
        assert!(format!("{f}").contains("feasibility\n"));
    }

    #[test]
    fn var_lines_cover_domains_and_bounds() {
        let m = crate::Model::untyped("t");
        m.__untyped_var("a").bounds(0.0, 5.0).build();
        m.__untyped_var("b").binary().build();
        m.__untyped_var("c").integer().build();
        m.__untyped_var("d").build();
        m.__untyped_var("e").ub(3.0).build();
        m.__untyped_var("g").fix(2.0).build();
        m.__untyped_var("h")
            .lb(0.0)
            .domain(crate::Domain::SemiContinuous { threshold: 2.0 })
            .build();
        m.__untyped_var("i").domain(crate::Domain::SemiInteger { threshold: 3.0 }).build();

        let out = format!("{m}");
        assert!(out.contains("  0 <= a <= 5\n"), "{out}");
        assert!(out.contains("  0 <= b <= 1, binary\n"), "{out}");
        assert!(out.contains("  c free, integer\n"), "{out}");
        assert!(out.contains("  d free\n"), "{out}");
        assert!(out.contains("  e <= 3\n"), "{out}");
        assert!(out.contains("  g = 2\n"), "{out}");
        assert!(out.contains("  h >= 0, semi-continuous(2)\n"), "{out}");
        assert!(out.contains("  i free, semi-integer(3)\n"), "{out}");
    }

    #[test]
    fn params_section_shows_current_values() {
        let m = crate::Model::untyped("t");
        let x = m.__untyped_var("x").build();
        let price = m.__param("price", 4.0);
        m.__core_minimize(price * x);
        let out = format!("{m}");
        assert!(out.contains("minimize 4 x\n"), "{out}");
        assert!(out.contains("params\n  price = 4\n"), "{out}");

        price.set_param_value(7.5).unwrap();
        let out = format!("{m}");
        assert!(out.contains("minimize 7.5 x\n"), "{out}");
        assert!(out.contains("params\n  price = 7.5\n"), "{out}");
    }

    #[test]
    fn soc_row_renders_in_model_display() {
        let m = crate::Model::untyped("t");
        let x = m.__untyped_var("x").build();
        let y = m.__untyped_var("y").build();
        let t = m.__untyped_var("t").lb(0.0).build();
        let id = m.add_soc_constraint("q1", [x, y], t);
        assert_eq!(m.display_soc(id.soc_id()).to_string(), "q1: ||x, y|| <= t");
        assert!(format!("{m}").contains("  q1: ||x, y|| <= t\n"));
    }

    #[test]
    fn sos_row_renders_after_soc_in_model_display() {
        let m = crate::Model::untyped("t");
        let x = m.__untyped_var("x").build();
        let y = m.__untyped_var("y").build();
        let t = m.__untyped_var("t").lb(0.0).build();
        m.add_soc_constraint("q1", [x, y], t);
        let id = m.add_sos_constraint("choice", SosType::Sos1, [(x, 1.0), (y, 2.5)]);
        m.__core_minimize(x + y);

        assert_eq!(m.display_sos(id.sos_id()).to_string(), "choice: SOS1 [x: 1, y: 2.5]");
        let out = format!("{m}");
        let soc_pos = out.find("  q1: ||x, y|| <= t\n").expect("SOC block");
        let sos_pos = out.find("  choice: SOS1 [x: 1, y: 2.5]\n").expect("SOS block");
        assert!(soc_pos < sos_pos, "SOC must render before SOS:\n{out}");
    }

    #[test]
    fn display_expr_renders_nonlinear() {
        let m = crate::Model::untyped("t");
        let x = m.__untyped_var("x").build();
        let y = m.__untyped_var("y").build();
        let e = x * y - y;
        assert_eq!(m.display_expr(e).to_string(), "-y + x * y");
    }
}
