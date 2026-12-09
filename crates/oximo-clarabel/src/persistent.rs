use std::time::Instant;

use clarabel::solver::{DefaultSolver, IPSolver};
use oximo_core::Model;
use oximo_solver::prepare::LoweringContext;
use oximo_solver::resident::PersistentPreparation;
use oximo_solver::{Solver, SolverError, SolverResult};

use crate::translate::{Problem, build_problem_prepared, build_settings, read_result};
use crate::{ClarabelOptions, NAME};

/// The resident Clarabel solver plus the [`Problem`] it was built from. The
/// stored problem carries the sparsity pattern / cone layout used to decide
/// whether the next solve can update in place, and the [`crate::translate::Meta`]
/// used to read results back.
struct State {
    solver: DefaultSolver<f64>,
    problem: Problem,
}

/// A stateful Clarabel handle that keeps the built solver resident across
/// solves.
///
/// Created by [`Clarabel::persistent`](crate::Clarabel). When the next model
/// has the same dimensions, cone layout and `P`/`A` sparsity pattern, only the
/// numeric data (`P`, `q`, `A`, `b`) is overwritten in place via Clarabel's
/// [`update_data`](clarabel::solver::DefaultSolver::update_data), reusing the
/// KKT symbolic factorization instead of rebuilding it. Any structural change
/// — added/removed rows or columns, a changed sparsity pattern, a new cone, a
/// flipped constraint sense that moves a row between cones — triggers a
/// transparent full rebuild, so every result matches a cold
/// [`Clarabel::solve`](crate::Clarabel).
///
/// Clarabel is an interior-point method and does not warm-start from the
/// previous iterate, so iteration counts are unchanged; the saving is the
/// skipped setup (equilibration structure, symbolic factorization, allocations).
///
/// In-place updates are rejected by Clarabel when presolve or structural-zero
/// dropping or SDP chordal decomposition altered the problem, in which case
/// the handle falls back to a rebuild. Set `presolve_enable(false)`,
/// `input_sparse_dropzeros(false)` and, for SDP, `chordal_decomposition_enable(false)`
/// to keep the fast path available. Disabling decomposition can increase the
/// cost of solving each PSD block.
///
/// A preflight rejection retains resident state.
/// A native solve failure leaves the handle without a resident model;
/// the next call rebuilds from scratch.
#[derive(Default)]
pub struct ClarabelPersistent {
    state: Option<State>,
    preparation: PersistentPreparation,
    #[cfg(test)]
    updates: usize,
}

impl std::fmt::Debug for ClarabelPersistent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClarabelPersistent").field("resident", &self.state.is_some()).finish()
    }
}

impl ClarabelPersistent {
    /// A fresh handle with no model loaded. The first solve builds it.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Drop the resident solver so the next [`solve`](Solver::solve) rebuilds
    /// from scratch. After this, the next solve behaves exactly like a cold
    /// [`Clarabel::solve`](crate::Clarabel).
    pub fn reset(&mut self) {
        self.state = None;
        self.preparation.clear();
    }

    /// Translate the model, update the resident solver in place when the
    /// structure is unchanged (else rebuild), then solve.
    fn solve_resident(
        &mut self,
        model: &Model,
        prepared: &LoweringContext<'_>,
        opts: &ClarabelOptions,
    ) -> Result<SolverResult, SolverError> {
        if model.has_active_sos_constraints() {
            return Err(SolverError::UnsupportedSos);
        }
        if model.has_active_indicator_constraints() {
            return Err(SolverError::UnsupportedIndicator);
        }
        let settings = build_settings(opts);

        if let Some(state) = self.state.as_mut()
            && let Some(delta) = state.problem.refresh(prepared, self.preparation.change())?
            && state.solver.update_settings(settings.clone()).is_ok()
            && (delta.p.0.is_empty() || state.solver.update_P(&delta.p).is_ok())
            && (delta.q.0.is_empty() || state.solver.update_q(&delta.q).is_ok())
            && (delta.a.0.is_empty() || state.solver.update_A(&delta.a).is_ok())
            && (delta.b.0.is_empty() || state.solver.update_b(&delta.b).is_ok())
        {
            #[cfg(test)]
            {
                self.updates += 1;
            }
            let started = Instant::now();
            state.solver.solve();
            return Ok(read_result(&state.solver, &state.problem.meta, model, started.elapsed()));
        }
        let new = build_problem_prepared(model, prepared)?;

        // Fast path: same structure, and Clarabel accepts both the settings
        // update (no immutable setting changed) and the data update (structure
        // not altered by presolve / dropped zeros). Any failure means rebuild.
        let mut updated = false;
        if let Some(state) = self.state.as_mut()
            && state.problem.same_structure(&new)
            && state.solver.update_settings(settings.clone()).is_ok()
            && state.solver.update_data(&new.p_mat, &new.q, &new.a_mat, &new.b).is_ok()
        {
            updated = true;
        }

        if updated {
            #[cfg(test)]
            {
                self.updates += 1;
            }
            // Refresh the readback metadata (objective sign/constant, dual map).
            self.state.as_mut().expect("resident on fast path").problem = new;
        } else {
            let solver =
                DefaultSolver::new(&new.p_mat, &new.q, &new.a_mat, &new.b, &new.cones, settings)
                    .map_err(|e| SolverError::Backend(format!("Clarabel setup: {e:?}")))?;
            self.state = Some(State { solver, problem: new });
        }

        let state = self.state.as_mut().expect("state present before solve");
        let started = Instant::now();
        state.solver.solve();
        let elapsed = started.elapsed();
        Ok(read_result(&state.solver, &state.problem.meta, model, elapsed))
    }
}

impl Solver for ClarabelPersistent {
    type Options = ClarabelOptions;

    fn profile(&self, opts: &Self::Options) -> std::borrow::Cow<'_, oximo_solver::SolverProfile> {
        oximo_solver::Solver::profile(&crate::Clarabel, opts)
    }
    fn validate_requirements(
        &self,
        model: &oximo_core::Model,
        opts: &Self::Options,
        requirements: &oximo_solver::ModelRequirements,
    ) -> Vec<oximo_solver::RequirementDiagnostic> {
        oximo_solver::Solver::validate_requirements(&crate::Clarabel, model, opts, requirements)
    }
    fn name(&self) -> &str {
        NAME
    }

    fn solve(
        &mut self,
        model: &Model,
        opts: &ClarabelOptions,
    ) -> Result<SolverResult, SolverError> {
        let prepared = self.preparation.prepare_checked(model, &crate::PROFILE, || Ok(()))?;

        match self.solve_resident(model, &prepared, opts) {
            Ok(result) => {
                self.preparation.commit();
                Ok(result)
            }
            Err(e) => {
                self.state = None;
                self.preparation.clear();
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use oximo_core::prelude::*;
    use oximo_solver::{PersistentSolver, Solver, SolverError, TerminationStatus};

    use crate::{Clarabel, ClarabelOptions};

    #[test]
    fn persistent_parameter_snapshots_refresh_on_native_reuse() {
        let model = Model::new("resident parameter snapshots");
        param!(model, p = 2.0);
        param!(model, unused = 7.0);
        variable!(model, 0.0 <= x <= 3.0);
        objective!(model, Max, p * x);
        let opts = ClarabelOptions::default().presolve_enable(false).input_sparse_dropzeros(false);
        let mut solver = Clarabel.persistent();
        let first = solver.solve(&model, &opts).unwrap();
        assert!(first.has_solution());
        assert_eq!(solver.updates, 0);

        model.set_param(unused, 9.0).unwrap();
        let second = solver.solve(&model, &opts).unwrap();
        assert!(second.has_solution());
        assert_eq!(solver.updates, 1, "unused-only change must reuse the native problem");
        assert!((second.objective().unwrap() - first.objective().unwrap()).abs() < 1e-5);
        assert_eq!(second.value_of(unused), Ok(Some(9.0)));
        assert_eq!(first.value_of(unused), Ok(Some(7.0)));

        model.set_param(p, 4.0).unwrap();
        let third = solver.solve(&model, &opts).unwrap();
        assert!(third.has_solution());
        assert_eq!(solver.updates, 2, "objective coefficient change must update in place");
        let x_value = third.value_of(x).unwrap().unwrap();
        assert_eq!(third.value_of(p * x), Ok(Some(4.0 * x_value)));
        assert_eq!(first.value_of(p), Ok(Some(2.0)));

        param!(model, added = 11.0);
        let fourth = solver.solve(&model, &opts).unwrap();
        assert!(fourth.has_solution());
        assert_eq!(solver.updates, 3, "adding an unused parameter must reuse the native problem");
        assert_eq!(fourth.value_of(added), Ok(Some(11.0)));
        assert_eq!(third.value_of(added), Ok(None));
        for point in &fourth.solutions {
            assert_eq!(point.parameters.values().as_ptr(), fourth.parameters.values().as_ptr());
        }
    }

    /// Relative closeness: two independent interior-point solves stop within
    /// the solver tolerance, not bit-for-bit, so scale by magnitude.
    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(1.0)
    }

    #[test]
    fn symbolic_bound_sweep_updates_and_rebuilds_match_cold_solves() {
        let model = Model::new("resident symbolic bounds");
        param!(model, cap = 5.0);
        variable!(model, 0.0 <= x <= cap);
        objective!(model, Max, x);
        let options =
            ClarabelOptions::default().presolve_enable(false).input_sparse_dropzeros(false);
        let mut solver = Clarabel.persistent();

        for (value, updates) in [(5.0, 0), (8.0, 1), (0.0, 1), (3.0, 1), (7.0, 2)] {
            cap.set_param_value(value).unwrap();
            let warm = solver.solve(&model, &options).unwrap();
            let cold = Clarabel.solve(&model, &options).unwrap();
            assert_eq!(warm.termination, TerminationStatus::Optimal);
            assert!(close(warm.value_of(x).unwrap().unwrap(), value));
            assert!(close(warm.objective().unwrap(), cold.objective().unwrap()));
            assert_eq!(warm.parameters.value(cap.param_id().unwrap()), Some(value));
            assert_eq!(solver.updates, updates);
        }
    }

    /// A parameter in an objective coefficient changes `q` only: the sparsity
    /// pattern is untouched, so the handle updates in place and must match the
    /// cold solve across the sweep.
    #[test]
    fn persistent_matches_cold_on_objective_sweep() {
        let m = Model::new("pricing");
        param!(m, p1 = 0.0);
        variable!(m, x1 >= 0.0);
        variable!(m, x2 >= 0.0);
        constraint!(m, labor, 2.0 * x1 + x2 <= 100.0);
        constraint!(m, material, x1 + 3.0 * x2 <= 90.0);
        objective!(m, Max, p1 * x1 + 5.0 * x2);

        let mut solver = Clarabel.persistent();
        for price in [1.0, 1.6, 2.0, 5.0, 11.0] {
            p1.set_param_value(price).unwrap();
            let s = solver.solve(&m, &ClarabelOptions::default()).unwrap();
            let c = Clarabel.solve(&m, &ClarabelOptions::default()).unwrap();
            assert_eq!(s.termination, TerminationStatus::Optimal, "price {price}");
            assert!(close(s.objective().unwrap(), c.objective().unwrap()), "price {price}");
            assert!(
                close(s.value_of(x1).unwrap().unwrap(), c.value_of(x1).unwrap().unwrap()),
                "price {price}"
            );
        }
    }

    /// A parameter in a right-hand side changes `b` only. Unlike the HiGHS
    /// handle (which rebuilds on rhs changes), Clarabel can push this through
    /// the in-place update; results must still match the cold solve.
    #[test]
    fn persistent_matches_cold_on_rhs_sweep() {
        let m = Model::new("capacity");
        param!(m, cap = 100.0);
        variable!(m, x1 >= 0.0);
        variable!(m, x2 >= 0.0);
        constraint!(m, labor, 2.0 * x1 + x2 <= cap);
        constraint!(m, material, x1 + 3.0 * x2 <= 90.0);
        objective!(m, Max, 3.0 * x1 + 5.0 * x2);

        let mut solver = Clarabel.persistent();
        for c in [100.0, 60.0, 140.0] {
            cap.set_param_value(c).unwrap();
            let s = solver.solve(&m, &ClarabelOptions::default()).unwrap();
            let cold = Clarabel.solve(&m, &ClarabelOptions::default()).unwrap();
            assert_eq!(s.termination, TerminationStatus::Optimal, "cap {c}");
            assert!(close(s.objective().unwrap(), cold.objective().unwrap()), "cap {c}");
        }
    }

    /// A parameter in a matrix coefficient changes an `A` value, keeping the
    /// sparsity pattern: still the in-place path.
    #[test]
    fn persistent_matches_cold_on_matrix_coeff_sweep() {
        let m = Model::new("coeff");
        param!(m, a = 2.0);
        variable!(m, x1 >= 0.0);
        variable!(m, x2 >= 0.0);
        constraint!(m, labor, a * x1 + x2 <= 100.0);
        objective!(m, Max, 3.0 * x1 + 5.0 * x2);

        let mut solver = Clarabel.persistent();
        for av in [2.0, 1.0, 4.0] {
            a.set_param_value(av).unwrap();
            let s = solver.solve(&m, &ClarabelOptions::default()).unwrap();
            let cold = Clarabel.solve(&m, &ClarabelOptions::default()).unwrap();
            assert_eq!(s.termination, TerminationStatus::Optimal, "a {av}");
            assert!(close(s.objective().unwrap(), cold.objective().unwrap()), "a {av}");
        }
    }

    /// Fixing a variable moves it from bound rows to a zero-cone row: a
    /// structural change the handle must absorb via a rebuild, still matching
    /// the cold solve.
    #[test]
    fn persistent_rebuilds_on_structural_change() {
        let m = Model::new("feas");
        variable!(m, 0.0 <= x <= 10.0);
        variable!(m, 0.0 <= y <= 10.0);
        constraint!(m, c, x + y == 5.0);
        objective!(m, Min, x + 2.0 * y);

        let mut solver = Clarabel.persistent();
        let r = solver.solve(&m, &ClarabelOptions::default()).unwrap();
        assert!(r.has_solution(), "termination = {:?}", r.termination);

        m.fix(x, 2.0).unwrap();
        let r2 = solver.solve(&m, &ClarabelOptions::default()).unwrap();
        let cold = Clarabel.solve(&m, &ClarabelOptions::default()).unwrap();
        assert!(close(r2.value_of(x).unwrap().unwrap(), 2.0));
        assert!(close(r2.value_of(y).unwrap().unwrap(), 3.0));
        assert!(close(r2.objective().unwrap(), cold.objective().unwrap()));
    }

    /// An SOCP with a swept objective coefficient exercises the fast path with
    /// a second-order cone in the layout.
    #[test]
    fn persistent_socp_objective_sweep() {
        let m = Model::new("socp");
        param!(m, wt = 1.0);
        variable!(m, x);
        variable!(m, y);
        variable!(m, t >= 0.0);
        m.fix(t, 1.0).unwrap();
        m.add_soc_constraint("disk", [x, y], t); // ||(x, y)|| <= 1
        objective!(m, Min, wt * x + y);

        let mut solver = Clarabel.persistent();
        for wv in [1.0, 2.0, 0.5] {
            wt.set_param_value(wv).unwrap();
            let warm = solver.solve(&m, &ClarabelOptions::default()).unwrap();
            let cold = Clarabel.solve(&m, &ClarabelOptions::default()).unwrap();
            assert_eq!(warm.termination, TerminationStatus::Optimal, "wt {wv}");
            assert!(close(warm.objective().unwrap(), cold.objective().unwrap()), "wt {wv}");
        }
    }

    #[cfg(feature = "sdp")]
    #[test]
    fn persistent_sparse_psd_rebuilds_after_chordal_update_rejection() {
        use clarabel::solver::DataUpdateError;

        let m = Model::new("sparse PSD");
        variable!(m, t);
        param!(m, p = 1.0);
        let identity = SymmetricMatrix::from_upper_fn(8, |i, j| f64::from(u8::from(i == j)));
        let path = SymmetricMatrix::from_upper_fn(8, |i, j| f64::from(u8::from(j == i + 1)));
        let matrix = t * identity - p * path;
        let cone = psd_constraint!(m, &matrix);
        objective!(m, Min, t);
        let options = ClarabelOptions::default()
            .presolve_enable(false)
            .tol_gap_abs(1e-10)
            .tol_gap_rel(1e-10)
            .tol_feas(1e-10);
        let mut solver = Clarabel.persistent();
        let first = solver.solve(&m, &options).unwrap();
        assert_eq!(first.termination, TerminationStatus::Optimal);

        m.set_param(p, 2.0).unwrap();
        let new = crate::translate::build_problem(&m).unwrap();
        let state = solver.state.as_mut().unwrap();
        assert!(state.problem.same_structure(&new));
        assert!(matches!(
            state.solver.update_data(&new.p_mat, &new.q, &new.a_mat, &new.b),
            Err(DataUpdateError::ChordalDecompositionIsActive)
        ));

        let result = solver.solve(&m, &options).unwrap();
        assert_eq!(result.termination, TerminationStatus::Optimal);
        let angle = std::f64::consts::PI / 9.0;
        assert!(close(result.objective().unwrap(), 4.0 * angle.cos()));
        let primal = result.value_of_matrix(&matrix).unwrap().unwrap();
        let dual = result.psd_dual_of(cone).unwrap().unwrap();
        // F[0,7] is structurally zero, so its nonzero dual entry must be
        // supplied by PSD completion rather than zero-filled clique readback.
        assert!(close(dual[(0, 7)], 2.0 / 9.0 * angle.sin() * (8.0 * angle).sin()));
        assert!(close(dual.trace(), 1.0));
        assert!(close(primal.frobenius(dual), 0.0));
    }

    #[cfg(feature = "sdp")]
    #[test]
    fn persistent_sparse_psd_chordal_settings_preserve_duals_and_updates() {
        use crate::ClarabelChordalMerge::{CliqueGraph, None, ParentChild};

        let m = Model::new("chordal settings");
        variable!(m, t);
        param!(m, p = 1.0);
        let matrix = SymmetricMatrix::from_upper_fn(8, |i, j| -> Expr<'_, Affine> {
            if i == j { t.into() } else { (-p * f64::from(u8::from(j == i + 1))).into() }
        });
        let cone = psd_constraint!(m, &matrix);
        objective!(m, Min, t);
        let mut solver = Clarabel.persistent();
        let angle = std::f64::consts::PI / 9.0;
        // Changing immutable chordal settings must rebuild the resident solver.
        for (scale, enable, compact, merge) in [
            (1.0, true, false, None),
            (2.0, false, true, CliqueGraph),
            (0.5, true, true, ParentChild),
            (3.0, false, false, None),
        ] {
            let options = ClarabelOptions::default()
                .presolve_enable(false)
                .chordal_decomposition_enable(enable)
                .chordal_decomposition_compact(compact)
                .chordal_decomposition_merge_method(merge)
                .tol_gap_abs(1e-10)
                .tol_gap_rel(1e-10)
                .tol_feas(1e-10);
            m.set_param(p, scale).unwrap();
            let result = solver.solve(&m, &options).unwrap();
            assert_eq!(result.termination, TerminationStatus::Optimal);
            assert!(close(result.objective().unwrap(), scale * 2.0 * angle.cos()));
            let dual = result.psd_dual_of(cone).unwrap().unwrap();
            assert!(close(dual[(0, 7)], 2.0 / 9.0 * angle.sin() * (8.0 * angle).sin()));
            assert!(close(dual.trace(), 1.0));
            if !enable {
                assert!(solver.state.as_ref().unwrap().solver.is_data_update_allowed());
            }
            m.set_param(p, scale * 1.5).unwrap();
            let updated = solver.solve(&m, &options).unwrap();
            assert!(close(updated.objective().unwrap(), scale * 3.0 * angle.cos()));
        }
    }

    #[cfg(feature = "sdp")]
    #[test]
    fn persistent_psd_coefficients_keep_native_updates_available_at_zero() {
        let m = Model::new("PSD coefficient");
        variable!(m, t);
        variable!(m, x);
        m.fix(x, 1.0).unwrap();
        param!(m, p = 1.0);
        psd_constraint!(m, SymmetricMatrix::from_upper_triangle(2, [t.into(), p * x, t.into()]));
        objective!(m, Min, t);
        let options = ClarabelOptions::default().presolve_enable(false);
        let mut solver = Clarabel.persistent();
        solver.solve(&m, &options).unwrap();

        for coefficient in [2.0_f64, 0.0, -2.0] {
            m.set_param(p, coefficient).unwrap();
            let new = crate::translate::build_problem(&m).unwrap();
            let state = solver.state.as_ref().unwrap();
            assert!(state.problem.same_structure(&new));
            assert!(state.solver.is_data_update_allowed());
            let result = solver.solve(&m, &options).unwrap();
            assert_eq!(result.termination, TerminationStatus::Optimal);
            assert!(close(result.objective().unwrap(), coefficient.abs()));
        }
    }

    #[test]
    fn persistent_reset_then_solve_ok() {
        let m = Model::new("pricing");
        param!(m, p1 = 0.0);
        variable!(m, x1 >= 0.0);
        variable!(m, x2 >= 0.0);
        constraint!(m, labor, 2.0 * x1 + x2 <= 100.0);
        objective!(m, Max, p1 * x1 + 5.0 * x2);

        let mut solver = Clarabel.persistent();
        p1.set_param_value(2.0).unwrap();
        let first = solver.solve(&m, &ClarabelOptions::default()).unwrap();
        assert_eq!(first.termination, TerminationStatus::Optimal);

        solver.reset();
        let after = solver.solve(&m, &ClarabelOptions::default()).unwrap();
        assert_eq!(after.termination, TerminationStatus::Optimal);
        assert!(close(first.objective().unwrap(), after.objective().unwrap()));
    }

    #[test]
    fn persistent_unsupported_kind_returns_a_compatibility_report() {
        let m = Model::new("milp");
        variable!(m, 0.0 <= x <= 5.0, Int);
        objective!(m, Min, x);
        let mut solver = Clarabel.persistent();
        let err = solver.solve(&m, &ClarabelOptions::default()).unwrap_err();
        assert!(
            matches!(err, SolverError::IncompatibleModel(report) if report.errors.iter().any(|d| matches!(d.requirement, oximo_solver::Requirement::Combination(f) if f.kind == ModelKind::MILP)))
        );
    }
    #[test]
    fn preflight_rejection_preserves_the_resident_model_and_update_path() {
        let model = Model::new("retained resident");
        variable!(model, 1.0 <= x <= 3.0);
        objective!(model, Min, x);

        let options = ClarabelOptions::default();
        let mut solver = Clarabel.persistent();
        solver.solve(&model, &options).unwrap();
        assert!(solver.state.is_some());

        let rejected = Model::new("unsupported resident replacement");
        variable!(rejected, z, Integer);
        objective!(rejected, Min, z.square());

        let before = solver.updates;
        let error = solver.solve(&rejected, &options).unwrap_err();
        assert!(matches!(error, SolverError::IncompatibleModel(_)));
        assert!(solver.state.is_some());
        assert_eq!(solver.updates, before);

        let result = solver.solve(&model, &options).unwrap();
        assert!((result.objective().unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(solver.updates, before + 1);
    }
}
