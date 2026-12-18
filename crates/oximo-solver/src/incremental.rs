use oximo_core::ModelCore;
use std::{borrow::Cow, hash::Hasher};

use oximo_core::{ObjectiveSense, ResolvedVariable};
use oximo_expr::VarId;
use rustc_hash::FxHasher;

use crate::status::SolverError;

/// Column-aligned snapshot of the quantities a persistent backend can push to a
/// resident model without rebuilding it (objective linear coefficients, the
/// objective constant, and variable bounds) plus a structural `fingerprint` of
/// everything it cannot push.
///
/// Two snapshots of the same model whose `fingerprint`s match differ only in
/// pushable quantities, so a backend may update those in place and warm-start. A
/// fingerprint mismatch means the structure changed and the model must be rebuilt.
/// All vectors are indexed in [`Model::variables`](oximo_core::ModelCore::variables) (column) order.
///
/// This is solver-agnostic, each backend's persistent handle computes a baseline
/// snapshot when it (re)builds and a fresh one on each re-solve, pushes the diffs
/// its API supports, and rebuilds on a fingerprint mismatch.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    /// Objective linear coefficient per variable, in column order.
    pub obj_costs: Vec<f64>,
    /// Constant term of the (linear) objective.
    pub obj_constant: f64,
    /// Lower bound per variable, in column order.
    pub lb: Vec<f64>,
    /// Upper bound per variable, in column order.
    pub ub: Vec<f64>,
    /// Hash of the structural parts that the fast path cannot push.
    pub fingerprint: u64,
    /// Parameters used to extract this snapshot's native coefficients.
    pub parameters: oximo_expr::ParameterSnapshot,
}

/// Compute the incremental [`Snapshot`] of a linear model (`LP`/`MILP`).
///
/// The objective and every constraint must be linear, the snapshot is the basis
/// for a persistent backend's warm re-solve fast path and is only meaningful for
/// linear models (a quadratic/nonlinear model always rebuilds).
///
/// # Errors
///
/// Returns [`SolverError::Nonlinear`] if the objective or any constraint is not
/// linear, or [`SolverError::UnsupportedConstraint`] if the model has
/// second-order cones (explicit [`oximo_core::SocConstraint`]s or SOC-shaped
/// quadratic constraints recognized by [`Model::signature`](oximo_core::ModelCore::signature)).
pub fn snapshot(model: &ModelCore) -> Result<Snapshot, SolverError> {
    if model.has_active_psd_constraints() {
        return Err(SolverError::UnsupportedConstraint("PSD"));
    }
    let prepared = crate::prepare::LoweringContext::new(model)?;

    snapshot_prepared(model, &prepared, SnapshotObjective::RequireLinear)
}

/// How [`snapshot_prepared`] treats the objective.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotObjective {
    /// Reject a quadratic objective with [`SolverError::Nonlinear`].
    RequireLinear,
    /// Capture only the affine part of a quadratic objective.
    /// The caller tracks the quadratic part itself.
    AffinePart,
}

/// Capture a linear snapshot from an already captured solve-time view.
///
/// # Errors
/// Returns an error if `prepared` no longer matches `model`, or the model
/// has rows a linear snapshot cannot capture.
#[doc(hidden)]
pub fn snapshot_prepared(
    model: &ModelCore,
    prepared: &crate::prepare::LoweringContext<'_>,
    objective: SnapshotObjective,
) -> Result<Snapshot, SolverError> {
    prepared.ensure_matches(model)?;
    if model.has_active_psd_constraints() {
        return Err(SolverError::UnsupportedConstraint("PSD"));
    }
    if prepared.signature().has_second_order_cones() {
        return Err(SolverError::UnsupportedConstraint("second-order cone"));
    }
    let vars = prepared.variables();
    let model_constraints = prepared.constraints();
    let constraints = model_constraints.algebraic();

    let sense = prepared.objective().map_or(ObjectiveSense::Minimize, |o| o.sense);
    let mut obj_by_id = vec![0.0; vars.len()];
    let obj_constant = affine_objective(prepared, objective, &mut obj_by_id)?;

    let mut obj_costs = Vec::with_capacity(vars.len());
    let mut lb = Vec::with_capacity(vars.len());
    let mut ub = Vec::with_capacity(vars.len());
    let mut hasher = FxHasher::default();
    hasher.write_usize(model.name.len());
    hasher.write(model.name.as_bytes());
    hash_header(&mut hasher, vars, sense);
    for v in vars {
        obj_costs.push(obj_by_id[v.id.index()]);
        lb.push(v.lb);
        ub.push(v.ub);
    }

    let mut row_terms = Vec::new();
    for c in constraints {
        hasher.write_usize(c.name.len());
        hasher.write(c.name.as_bytes());
        let t = prepared.require_linear(c.lhs, || format!("constraint {:?}", c.name))?;
        hash_row(
            &mut hasher,
            c.lower - t.constant,
            c.upper - t.constant,
            &t.coeffs,
            &mut row_terms,
        );
    }

    for sos in prepared.constraints().special_ordered_sets() {
        if !sos.active {
            continue;
        }
        hasher.write_u8(match sos.sos_type {
            oximo_core::SosType::Sos1 => 1,
            oximo_core::SosType::Sos2 => 2,
        });
        hasher.write_usize(sos.members.len());
        for member in &sos.members {
            hasher.write_u32(member.variable.0);
            hasher.write_u64(member.weight.to_bits());
        }
    }

    for indicator in prepared.constraints().indicators() {
        if !indicator.active {
            continue;
        }
        let terms = prepared.require_linear(indicator.lhs, || {
            format!("indicator constraint {:?}", indicator.name)
        })?;
        hasher.write_u8(3);
        hasher.write_u32(indicator.trigger.0);
        hasher.write_u8(u8::from(indicator.active_value));
        hash_row(
            &mut hasher,
            indicator.lower - terms.constant,
            indicator.upper - terms.constant,
            &terms.coeffs,
            &mut row_terms,
        );
    }

    Ok(Snapshot {
        parameters: prepared.arena().parameter_snapshot(),
        obj_costs,
        obj_constant,
        lb,
        ub,
        fingerprint: hasher.finish(),
    })
}

/// Refresh objective/bound-only changes without re-extracting or hashing rows.
/// Row edits do a conservative full-fingerprint path.
///
/// # Errors
/// As [`snapshot_prepared`].
#[doc(hidden)]
pub fn refresh_snapshot<'a>(
    model: &ModelCore,
    prepared: &crate::prepare::LoweringContext<'_>,
    change: &crate::resident::PreparationChange,
    base: &'a Snapshot,
    objective: SnapshotObjective,
) -> Result<Cow<'a, Snapshot>, SolverError> {
    prepared.ensure_matches(model)?;
    use crate::resident::PreparationChange;
    use oximo_core::ParameterTarget;
    if matches!(change, PreparationChange::Full)
        || matches!(change, PreparationChange::Selected(targets) if targets.iter().any(|target|
            !matches!(target, ParameterTarget::Objective | ParameterTarget::VariableBound(_))))
    {
        return snapshot_prepared(model, prepared, objective).map(Cow::Owned);
    }
    if matches!(change, PreparationChange::Unchanged)
        || matches!(change, PreparationChange::Selected(targets) if targets.is_empty())
    {
        return Ok(Cow::Borrowed(base));
    }
    let mut fresh = base.clone();
    fresh.parameters = prepared.arena().parameter_snapshot();
    if change.contains(ParameterTarget::Objective) {
        fresh.obj_costs.fill(0.0);
        fresh.obj_constant = affine_objective(prepared, objective, &mut fresh.obj_costs)?;
    }
    if let PreparationChange::Selected(targets) = change {
        for target in targets {
            if let ParameterTarget::VariableBound(id) = target {
                let variable = &prepared.variables()[id.index()];
                fresh.lb[id.index()] = variable.lb;
                fresh.ub[id.index()] = variable.ub;
            }
        }
    }
    Ok(Cow::Owned(fresh))
}

/// Write the objective's affine coefficients into `costs` (zeroed, by
/// variable index) and return its constant, under the `objective` contract.
fn affine_objective(
    prepared: &crate::prepare::LoweringContext<'_>,
    objective: SnapshotObjective,
    costs: &mut [f64],
) -> Result<f64, SolverError> {
    let Some(expr) = prepared.objective().map(|o| o.expr) else {
        return Ok(0.0);
    };

    match objective {
        SnapshotObjective::RequireLinear => {
            let terms = prepared.require_linear(expr, || "the objective".into())?;
            for &(id, value) in terms.coeffs.iter() {
                costs[id.index()] = value;
            }

            Ok(terms.constant)
        }
        SnapshotObjective::AffinePart => {
            let terms = prepared.require_quadratic(expr, || "the objective".into())?;
            for &(id, value) in terms.linear() {
                costs[id.index()] = value;
            }

            Ok(terms.constant())
        }
    }
}

/// Hash the parts that decide column count, integrality, and objective sense.
fn hash_header(h: &mut FxHasher, vars: &[ResolvedVariable], sense: ObjectiveSense) {
    h.write_usize(vars.len());
    h.write_u8(match sense {
        ObjectiveSense::Minimize => 0,
        ObjectiveSense::Maximize => 1,
    });
    for v in vars {
        use oximo_core::Domain;
        h.write_u8(match v.domain {
            Domain::Real => 0,
            Domain::Integer => 1,
            Domain::Binary => 2,
            Domain::SemiContinuous { .. } => 3,
            Domain::SemiInteger { .. } => 4,
        });
        if let Some(threshold) = v.domain.semi_threshold() {
            h.write_u64(threshold.to_bits());
        }
        h.write_usize(v.name.len());
        h.write(v.name.as_bytes());
        h.write_u8(u8::from(v.initial.is_some()));
        if let Some(initial) = v.initial {
            h.write_u64(initial.to_bits());
        }
    }
}

/// Hash one constraint row: its (constant-folded) bounds and its `(column, coeff)`
/// terms, sorted so the hash is independent of extraction order.
fn hash_row(
    h: &mut FxHasher,
    lower: f64,
    upper: f64,
    coeffs: &[(VarId, f64)],
    terms: &mut Vec<(usize, u64)>,
) {
    h.write_u64(lower.to_bits());
    h.write_u64(upper.to_bits());
    terms.clear();
    terms.extend(coeffs.iter().map(|(v, c)| (v.index(), c.to_bits())));
    terms.sort_unstable();
    for &(vi, cb) in terms.iter() {
        h.write_usize(vi);
        h.write_u64(cb);
    }
}

#[cfg(test)]
mod tests {
    use oximo_core::prelude::*;

    use super::snapshot;

    #[test]
    fn prepared_snapshot_rejects_active_psd_like_the_public_snapshot() {
        let m = Model::untyped("PSD snapshot guard");
        variable!(m, x);
        psd_constraint!(m, SymmetricMatrix::from_upper_triangle(1, [x]));
        objective!(m, Min, x);
        let prepared = crate::prepare::LoweringContext::new(&m).unwrap();
        assert!(matches!(
            super::snapshot_prepared(&m, &prepared, super::SnapshotObjective::RequireLinear),
            Err(crate::SolverError::UnsupportedConstraint("PSD"))
        ));
        assert!(matches!(snapshot(&m), Err(crate::SolverError::UnsupportedConstraint("PSD"))));
    }

    #[test]
    fn snapshots_reject_a_context_captured_from_another_model() {
        let m = Model::untyped("snapshot model");
        variable!(m, 0.0 <= x <= 2.0);
        objective!(m, Max, x);
        let base = snapshot(&m).unwrap();
        let other = Model::untyped("another model");
        variable!(other, 0.0 <= y <= 1.0);
        objective!(other, Max, y);
        let prepared = crate::prepare::LoweringContext::new(&other).unwrap();
        let stale = |result: Result<(), crate::SolverError>| {
            matches!(result, Err(crate::SolverError::Backend(message))
                if message.contains("no longer matches"))
        };
        assert!(stale(
            super::snapshot_prepared(&m, &prepared, super::SnapshotObjective::RequireLinear)
                .map(|_| ())
        ));
        assert!(stale(
            super::refresh_snapshot(
                &m,
                &prepared,
                &crate::resident::PreparationChange::Unchanged,
                &base,
                super::SnapshotObjective::RequireLinear,
            )
            .map(|_| ())
        ));
    }

    #[test]
    fn unchanged_numeric_snapshot_is_borrowed_after_unused_parameter_change() {
        let m = Model::untyped("borrowed numeric baseline");
        param!(m, unused = 1.0);
        variable!(m, 0.0 <= x <= 2.0);
        objective!(m, Max, x);
        let base = snapshot(&m).unwrap();
        unused.set_param_value(2.0).unwrap();
        let prepared = crate::prepare::LoweringContext::new(&m).unwrap();
        let fresh = super::refresh_snapshot(
            &m,
            &prepared,
            &crate::resident::PreparationChange::Unchanged,
            &base,
            super::SnapshotObjective::RequireLinear,
        )
        .unwrap();
        assert!(matches!(fresh, std::borrow::Cow::Borrowed(_)));
        assert!(std::ptr::eq(fresh.as_ref(), &raw const base));
        assert_ne!(base.parameters.values(), prepared.arena().parameter_snapshot().values());
    }

    #[test]
    fn row_scratch_preserves_fingerprint_bits_across_different_widths() {
        use oximo_expr::VarId;
        use rustc_hash::FxHasher;
        use std::hash::Hasher;

        let rows = [
            vec![(VarId(9), -0.0), (VarId(1), 2.0), (VarId(9), 0.0)],
            vec![],
            vec![(VarId(3), f64::from_bits(0x7ff8_0000_0000_0001))],
            vec![(VarId(1), 1.0)],
        ];
        let mut expected = FxHasher::default();
        let mut actual = FxHasher::default();
        let mut scratch = Vec::new();
        for row in rows {
            expected.write_u64((-1.0_f64).to_bits());
            expected.write_u64(2.0_f64.to_bits());
            let mut sorted: Vec<_> = row.iter().map(|(v, c)| (v.index(), c.to_bits())).collect();
            sorted.sort_unstable();
            for (var, bits) in sorted {
                expected.write_usize(var);
                expected.write_u64(bits);
            }
            super::hash_row(&mut actual, -1.0, 2.0, &row, &mut scratch);
            assert_eq!(actual.finish(), expected.finish());
        }
    }

    #[test]
    fn objective_coeff_change_keeps_fingerprint() {
        let m = Model::untyped("t");
        param!(m, p = 1.0);
        variable!(m, x >= 0.0);
        variable!(m, y >= 0.0);
        constraint!(m, c, x + y <= 10.0);
        objective!(m, Max, p * x + 2.0 * y);

        let s1 = snapshot(&m).unwrap();
        p.set_param_value(5.0).unwrap();
        let s2 = snapshot(&m).unwrap();
        assert_eq!(s1.fingerprint, s2.fingerprint, "structure unchanged");
        assert_ne!(s1.obj_costs, s2.obj_costs, "coefficient moved");
    }

    #[test]
    fn bound_change_keeps_fingerprint() {
        let m = Model::untyped("t");
        variable!(m, x >= 0.0);
        constraint!(m, c, x <= 10.0);
        objective!(m, Max, x);

        let s1 = snapshot(&m).unwrap();
        m.fix(x, 3.0).unwrap();
        let s2 = snapshot(&m).unwrap();
        assert_eq!(s1.fingerprint, s2.fingerprint, "structure unchanged");
        assert_ne!(s1.ub, s2.ub, "bound moved");
    }

    #[test]
    fn reformulated_inactive_sos_snapshots_as_linear_structure() {
        let m = Model::untyped("reformulated_sos");
        variable!(m, 0.0 <= x <= 1.0);
        variable!(m, 0.0 <= y <= 1.0);
        sos_constraint!(m, choice, SOS1, [x, y]);
        objective!(m, Max, x + y);

        let transformed = m
            .to_reformulated_sos_model(SosReformulationOptions::default())
            .expect("bounded SOS reformulates");
        assert!(!transformed.has_active_sos_constraints());
        assert!(snapshot(&transformed).is_ok());
    }

    #[test]
    fn constraint_rhs_change_breaks_fingerprint() {
        let m = Model::untyped("t");
        param!(m, cap = 10.0);
        variable!(m, x >= 0.0);
        constraint!(m, c, x <= cap);
        objective!(m, Max, x);

        let s1 = snapshot(&m).unwrap();
        cap.set_param_value(20.0).unwrap();
        let s2 = snapshot(&m).unwrap();
        assert_ne!(s1.fingerprint, s2.fingerprint, "row bound changed");
    }

    #[test]
    fn constraint_coeff_change_breaks_fingerprint() {
        let m = Model::untyped("t");
        param!(m, a = 1.0);
        variable!(m, x >= 0.0);
        variable!(m, y >= 0.0);
        constraint!(m, c, a * x + y <= 10.0);
        objective!(m, Max, x + y);

        let s1 = snapshot(&m).unwrap();
        a.set_param_value(3.0).unwrap();
        let s2 = snapshot(&m).unwrap();
        assert_ne!(s1.fingerprint, s2.fingerprint, "matrix coefficient changed");
    }

    #[test]
    fn nonlinear_objective_is_rejected() {
        let m = Model::untyped("t");
        variable!(m, x >= 0.0);
        objective!(m, Min, x.powi(2));
        assert!(snapshot(&m).is_err());
    }

    #[test]
    fn soc_constraint_is_rejected() {
        let m = Model::untyped("t");
        variable!(m, x >= 0.0);
        variable!(m, t >= 0.0);
        m.add_soc_constraint("cone", [x], t);
        objective!(m, Min, t);
        assert!(matches!(
            snapshot(&m),
            Err(crate::status::SolverError::UnsupportedConstraint("second-order cone"))
        ));
    }

    #[test]
    fn feasibility_is_a_zero_objective() {
        let m = Model::untyped("feas");
        variable!(m, x >= 0.0);
        variable!(m, y >= 0.0);
        constraint!(m, c, x + y == 5.0);
        objective!(m, Feasibility);

        let s = snapshot(&m).expect("feasibility model snapshots");
        assert!(s.obj_costs.iter().all(|&c| c.abs() < 1e-12), "costs = {:?}", s.obj_costs);
        assert!(s.obj_constant.abs() < 1e-12, "constant = {}", s.obj_constant);
    }

    #[test]
    fn undeclared_objective_is_rejected() {
        let m = Model::untyped("undeclared");
        variable!(m, x >= 0.0);
        constraint!(m, c, x <= 5.0);
        assert!(matches!(
            snapshot(&m),
            Err(crate::status::SolverError::Core(oximo_core::Error::NoObjective))
        ));
    }
}
