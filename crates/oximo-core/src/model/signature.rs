//! Function-in-set structure summaries and cache invalidation.

use super::ModelCore;
use crate::soc::is_detected_soc;
use crate::var::ResolvedVariable;
use oximo_expr::{ExprArena, ExprClass, ExprId, QuadraticTerms, classify};
use rayon::prelude::*;
use std::fmt;

pub(super) const PAR_SIGNATURE_THRESHOLD: usize = 256;

/// Estimate quadratic-analysis work for parallelization decisions.
///
/// Inspect at most sixteen nodes, descending through unary nodes and sums
/// with at most eight terms. Count wide sums and products by their width,
/// affine nodes by their coefficient count, and other nodes as one unit.
fn quadratic_work_hint(arena: &ExprArena, root: ExprId) -> usize {
    use oximo_expr::ExprNode;
    let mut pending: smallvec::SmallVec<[ExprId; 16]> = smallvec::smallvec![root];
    let mut work = 0_usize;
    for _ in 0..16 {
        let Some(id) = pending.pop() else { break };
        match arena.get(id) {
            ExprNode::Add(children) if children.len() <= 8 => {
                pending.extend_from_slice(children);
            }
            ExprNode::Add(children) | ExprNode::Mul(children) => {
                work = work.saturating_add(children.len());
            }
            ExprNode::Linear { coeffs, .. } => work = work.saturating_add(coeffs.len()),
            ExprNode::Quadratic(q) => {
                work = work.saturating_add(q.linear().len()).saturating_add(q.quadratic().len());
            }
            ExprNode::Unary(_, child) => pending.push(*child),
            _ => work = work.saturating_add(1),
        }
    }

    work
}

/// Check whether quadratic rows are worth processing in parallel for SOC recognition.
fn parallel_quadratic_analysis(
    arena: &ExprArena,
    rows: &[&crate::AlgebraicConstraint],
    workers: usize,
) -> bool {
    if workers <= 1 || rows.len() < 4 {
        return false;
    }

    let mut work = 0_usize;
    rows.len() >= PAR_SIGNATURE_THRESHOLD
        || rows.iter().any(|row| {
            work = work.saturating_add(quadratic_work_hint(arena, row.lhs));
            work >= 4_096
        })
}

/// Classify the function-in-set pairs in a model's active declarations for
/// the current parameter values.
///
/// Backends use their profile to check compatibility and the signature to
/// choose lowering paths, such as linear fast paths or dual support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent function-in-set facts can coexist in any combination"
)]
pub struct ModelSignature {
    objective: ExprClass,
    quadratic_rows: bool,
    cone_rows: bool,
    nonlinear_rows: bool,
    explicit_soc: bool,
    psd: bool,
    discrete: bool,
    indicators: bool,
    sos: bool,
}

impl ModelSignature {
    /// The objective's degree class, or `Affine` for feasibility models.
    pub fn objective_class(self) -> ExprClass {
        self.objective
    }

    /// Whether any variable is in `Integer`, `Binary`, `SemiContinuous` or
    /// `SemiInteger`, or any active SOS1/SOS2 constraint exists.
    pub fn has_discrete_variables(self) -> bool {
        self.discrete
    }

    /// Whether the objective or any active scalar row is nonlinear.
    pub fn has_nonlinear(self) -> bool {
        self.objective == ExprClass::Nonlinear || self.nonlinear_rows
    }

    /// Whether any active scalar row is nonlinear.
    pub fn has_nonlinear_rows(self) -> bool {
        self.nonlinear_rows
    }

    /// Whether any active scalar row is quadratic and not recognized as a cone.
    pub fn has_quadratic_rows(self) -> bool {
        self.quadratic_rows
    }

    /// Whether any active quadratic row is recognized as a second-order cone.
    pub fn has_recognized_cones(self) -> bool {
        self.cone_rows
    }

    /// Whether any active explicit `VectorAffine`-in-(rotated) second-order cone exists.
    pub fn has_explicit_soc(self) -> bool {
        self.explicit_soc
    }

    /// Whether any explicit or recognized second-order cone exists.
    pub fn has_second_order_cones(self) -> bool {
        self.explicit_soc || self.cone_rows
    }

    /// Whether any active `SymmetricAffine`-in-PSD-cone constraint exists.
    pub fn has_psd(self) -> bool {
        self.psd
    }

    /// Whether any active indicator constraint exists.
    pub fn has_indicators(self) -> bool {
        self.indicators
    }

    /// Whether any active SOS1/SOS2 constraint exists.
    pub fn has_sos(self) -> bool {
        self.sos
    }

    /// Whether every active row and the objective are affine and no cone exists.
    /// Discrete variables, SOS and indicator constraints are allowed.
    pub fn is_linear(self) -> bool {
        self.objective == ExprClass::Linear
            && !self.quadratic_rows
            && !self.cone_rows
            && !self.nonlinear_rows
            && !self.explicit_soc
            && !self.psd
    }

    /// Whether the model is a QP or MIQP
    ///
    /// A quadratic objective, affine active rows, and no cones.
    /// Discrete variables, SOS, and indicator constraints are allowed.
    pub fn is_quadratic_objective_only(self) -> bool {
        self.objective == ExprClass::Quadratic
            && !self.quadratic_rows
            && !self.cone_rows
            && !self.nonlinear_rows
            && !self.explicit_soc
            && !self.psd
    }

    /// Update quadratic-row classifications after re-recognizing cones.
    /// Used during persistent preparation.
    #[doc(hidden)]
    #[must_use]
    pub fn __with_quadratic_rows(mut self, quadratic_rows: bool, cone_rows: bool) -> Self {
        self.quadratic_rows = quadratic_rows;
        self.cone_rows = cone_rows;

        self
    }

    /// Whether the model contains only affine expressions and recognized cones,
    /// with no PSD constraints, and has at least one cone.
    pub fn is_second_order_conic(self) -> bool {
        !self.has_nonlinear() && !self.quadratic_rows && !self.psd && self.has_second_order_cones()
    }
}

impl fmt::Display for ModelSignature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let objective = match self.objective {
            ExprClass::Linear => "affine",
            ExprClass::Quadratic => "quadratic",
            ExprClass::Nonlinear => "nonlinear",
        };
        write!(f, "{objective} objective")?;
        let facts = [
            (self.quadratic_rows, "quadratic rows"),
            (self.nonlinear_rows, "nonlinear rows"),
            (self.cone_rows, "recognized cones"),
            (self.explicit_soc, "second-order cones"),
            (self.psd, "PSD cones"),
            (self.indicators, "indicators"),
            (self.sos, "SOS"),
            (self.discrete, "discrete variables"),
        ];
        for (present, name) in facts {
            if present {
                write!(f, ", {name}")?;
            }
        }
        Ok(())
    }
}

impl ModelCore {
    pub(crate) fn invalidate_signature(&self) {
        self.cached_signature.set(None);
    }

    /// Summarize the active model's function-in-set pairs.
    ///
    /// The result is cached and invalidated when variables, constraints,
    /// the objective, or parameter values change.
    pub fn signature(&self) -> ModelSignature {
        let arena = self.arena.borrow();
        let revision = arena.parameter_revision();
        if let Some(signature) = self.cached_signature.get()
            && revision == self.cached_signature_parameter_revision.get()
        {
            return signature;
        }

        let signature =
            self.infer_signature_impl(&arena, self.has_discrete_variables(), None, || {
                let vars =
                    self.variables.borrow().iter().map(|v| v.resolved(&arena)).collect::<Vec<_>>();
                let arena = &*arena;
                move |row: &crate::AlgebraicConstraint| is_detected_soc(arena, &vars, row)
            });
        self.cached_signature.set(Some(signature));
        self.cached_signature_parameter_revision.set(revision);

        signature
    }

    /// Summarize model metadata for the given parameter assignment.
    ///
    /// `arena` and `vars` must belong to the same model snapshot.
    #[doc(hidden)]
    pub fn __signature_at(&self, arena: &ExprArena, vars: &[ResolvedVariable]) -> ModelSignature {
        let discrete = vars.iter().any(|v| v.domain.requires_discrete_choice());
        self.infer_signature_impl(arena, discrete, None, || {
            |row: &crate::AlgebraicConstraint| is_detected_soc(arena, vars, row)
        })
    }

    fn has_discrete_variables(&self) -> bool {
        self.variables.borrow().iter().any(|v| v.domain.requires_discrete_choice())
    }

    /// Summarize using the snapshot-owned coefficients from solver preparation.
    #[doc(hidden)]
    pub fn __signature_with_quadratic_at<Q: std::ops::Deref<Target = QuadraticTerms>>(
        &self,
        arena: &ExprArena,
        vars: &[ResolvedVariable],
        quadratic: &(impl Fn(ExprId) -> Option<Q> + Sync),
    ) -> ModelSignature {
        let discrete = vars.iter().any(|v| v.domain.requires_discrete_choice());
        self.infer_signature_impl(arena, discrete, None, || {
            |row: &crate::AlgebraicConstraint| {
                quadratic(row.lhs)
                    .is_some_and(|q| crate::soc::__is_detected_soc_from_quadratic(vars, row, &q))
            }
        })
    }

    /// Infer the signature using the specified serial or parallel cone-recognition
    /// mode, without accessing the cache. Used by benchmarks and parity tests.
    #[cfg(any(test, feature = "benchmark-support"))]
    pub(super) fn infer_signature_with(&self, parallel: Option<bool>) -> ModelSignature {
        let arena = self.arena.borrow();
        let vars = self.variables.borrow().iter().map(|v| v.resolved(&arena)).collect::<Vec<_>>();
        let discrete = vars.iter().any(|v| v.domain.requires_discrete_choice());

        self.infer_signature_impl(&arena, discrete, parallel, || {
            |row: &crate::AlgebraicConstraint| is_detected_soc(&arena, &vars, row)
        })
    }

    #[cfg(any(test, feature = "benchmark-support"))]
    pub(super) fn infer_signature(&self, parallel: bool) -> ModelSignature {
        self.infer_signature_with(Some(parallel))
    }

    /// Classify all active rows, then recognize cones among quadratic rows.
    fn infer_signature_impl<F: Fn(&crate::AlgebraicConstraint) -> bool + Sync>(
        &self,
        arena: &ExprArena,
        discrete_variables: bool,
        parallel: Option<bool>,
        soc: impl FnOnce() -> F,
    ) -> ModelSignature {
        let sos = self.sos_constraints.borrow().iter().any(|constraint| constraint.active);
        let discrete = sos || discrete_variables;
        let objective =
            self.objective.borrow().as_ref().map_or(ExprClass::Linear, |o| classify(arena, o.expr));

        let mut nonlinear_rows = false;
        let mut quadratic_rows = false;
        let mut cone_rows = false;
        {
            let constraints = self.constraints.borrow();
            let mut quadratic = Vec::new();
            for c in constraints.iter().filter(|c| c.active) {
                match classify(arena, c.lhs) {
                    ExprClass::Linear => {}
                    ExprClass::Quadratic => quadratic.push(c),
                    ExprClass::Nonlinear => nonlinear_rows = true,
                }
            }

            if nonlinear_rows || objective == ExprClass::Nonlinear {
                quadratic_rows = !quadratic.is_empty();
            } else if !quadratic.is_empty() {
                let is_soc = soc();
                let use_parallel = parallel.unwrap_or_else(|| {
                    parallel_quadratic_analysis(arena, &quadratic, rayon::current_num_threads())
                });
                if use_parallel {
                    (cone_rows, quadratic_rows) = quadratic
                        .par_iter()
                        .map(|c| {
                            let detected = is_soc(c);
                            (detected, !detected)
                        })
                        .reduce(
                            || (false, false),
                            |left, right| (left.0 || right.0, left.1 || right.1),
                        );
                } else {
                    for c in quadratic {
                        if is_soc(c) {
                            cone_rows = true;
                        } else {
                            quadratic_rows = true;
                        }
                    }
                }
            }
        }

        ModelSignature {
            objective,
            quadratic_rows,
            cone_rows,
            nonlinear_rows,
            explicit_soc: self.has_active_soc_constraints(),
            psd: self.has_active_psd_constraints(),
            discrete,
            indicators: self.has_active_indicator_constraints(),
            sos,
        }
    }
}

#[cfg(test)]
mod supplied_analysis_tests {
    use super::*;
    use crate::prelude::*;
    use std::sync::Arc;

    #[test]
    fn supplied_coefficients_do_not_read_or_update_signature_cache() {
        let model = crate::Model::untyped("supplied SOC cache isolation");
        variable!(model, x);
        variable!(model, t >= 0.0);
        constraint!(model, x * x - t * t <= 0.0);

        let arena = model.arena();
        let variables = model.resolved_variables();
        let missing_coefficients = |_: ExprId| None::<Arc<QuadraticTerms>>;
        let unrecognized =
            model.__signature_with_quadratic_at(&arena, &variables, &missing_coefficients);
        assert!(unrecognized.has_quadratic_rows());
        assert!(!unrecognized.has_recognized_cones());
        assert_eq!(model.cached_signature.get(), None);
        assert!(model.signature().is_second_order_conic());
        assert!(
            model
                .__signature_with_quadratic_at(&arena, &variables, &missing_coefficients)
                .has_quadratic_rows()
        );
        assert!(model.signature().has_recognized_cones());
    }

    #[test]
    fn few_wide_quadratic_rows_use_work_based_parallelism_with_signature_parity() {
        let model = crate::Model::untyped("wide quadratic classification");
        let x: Vec<_> = (0..50).map(|i| model.__untyped_var(format!("x{i}")).build()).collect();
        for row in 0..10 {
            let terms = (0..650).map(|i| x[i % 50] * x[(i / 50 + row) % 50]);
            let lhs = Expr::__sum_terms_in(model.__sum_context(), terms);
            model.__untyped_add_constraint_auto(lhs.le(1.0));
        }
        objective!(model, Min, x[0]);

        let arena = model.arena();
        let constraints = model.constraints();
        let rows: Vec<_> = constraints.algebraic().iter().collect();
        assert!(!parallel_quadratic_analysis(&arena, &rows, 1));
        assert!(parallel_quadratic_analysis(&arena, &rows, 6));
        assert!(!parallel_quadratic_analysis(&arena, &rows[..1], 6));
        assert!(model.infer_signature(false).has_quadratic_rows());
        assert_eq!(model.infer_signature(false), model.infer_signature(true));
        assert_eq!(model.infer_signature(false), model.infer_signature_with(None));

        let small = crate::Model::untyped("small quadratic classification");
        variable!(small, y);
        for _ in 0..10 {
            constraint!(small, y * y <= 1.0);
        }
        objective!(small, Min, y);

        let arena = small.arena();
        let constraints = small.constraints();
        let rows: Vec<_> = constraints.algebraic().iter().collect();
        assert!(!parallel_quadratic_analysis(&arena, &rows, 6));
    }

    #[test]
    fn supplied_coefficients_preserve_forced_serial_and_parallel_classification() {
        let model = crate::Model::untyped("supplied SOC analysis");
        variable!(model, x);
        variable!(model, t >= 0.0);
        param!(model, p = 1.0);
        for scale in 1..=300 {
            model.__untyped_add_constraint_auto((f64::from(scale) * p * x * x - t * t).le(0.0));
        }
        objective!(model, Min, t);

        for value in [1.0, 0.0, 2.0] {
            model.set_param(p, value).unwrap();
            let arena = model.arena();
            let variables = model.resolved_variables();
            let rows = model.constraints();
            let coefficients: rustc_hash::FxHashMap<_, _> = rows
                .algebraic()
                .iter()
                .map(|row| {
                    (row.lhs, Arc::new(oximo_expr::extract_quadratic(&arena, row.lhs).unwrap()))
                })
                .collect();
            let predicate = |row: &crate::AlgebraicConstraint| {
                crate::__is_detected_soc_from_quadratic(&variables, row, &coefficients[&row.lhs])
            };

            let discrete = variables.iter().any(|v| v.domain.requires_discrete_choice());
            let serial = model.infer_signature_impl(&arena, discrete, Some(false), || &predicate);
            let parallel = model.infer_signature_impl(&arena, discrete, Some(true), || &predicate);
            assert_eq!(serial, parallel);
            assert_eq!(serial, model.infer_signature(false));
            assert_eq!(
                serial,
                model.__signature_with_quadratic_at(&arena, &variables, &|id| coefficients
                    .get(&id)
                    .cloned())
            );
        }
    }

    #[test]
    fn nonlinear_models_report_quadratic_rows_without_cone_recognition() {
        let model = crate::Model::untyped("nonlinear skips cone recognition");
        variable!(model, x);
        variable!(model, t >= 0.0);
        constraint!(model, x * x - t * t <= 0.0);
        constraint!(model, x.exp() <= 2.0);
        objective!(model, Min, t);

        let signature = model.signature();
        assert!(signature.has_nonlinear_rows());
        assert!(signature.has_quadratic_rows());
        assert!(!signature.has_recognized_cones());
    }
}
