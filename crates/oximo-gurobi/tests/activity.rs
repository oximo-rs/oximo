use oximo_core::prelude::*;
use oximo_gurobi::{Gurobi, GurobiOptions};
use oximo_solver::{PersistentSolver, Solver};

#[test]
fn inactive_cones_are_omitted_and_active_cones_retain_source_ids() {
    let model = Model::untyped("SOC activity");

    variable!(model, 3.0 <= fixed_x <= 3.0);
    variable!(model, bound >= 0.0);
    let inactive = model.add_soc_constraint("disabled", [fixed_x], bound);
    let active = model.add_soc_constraint("retained", [fixed_x], bound);
    objective!(model, Min, bound);
    model.set_constraint_active(inactive, false).unwrap();
    let options = GurobiOptions::default().qcp_dual(1);

    let mut solver = Gurobi;
    let result = solver.solve(&model, &options).unwrap();
    assert!((result.value_of(bound).unwrap().unwrap() - 3.0).abs() < 1e-5);
    assert!(result.soc_dual_of(inactive).unwrap().is_none());
    assert!(result.soc_dual_of(active).unwrap().is_some());

    let mut resident = solver.persistent();
    let _ = resident.solve(&model, &options).unwrap();
    model.set_constraint_active(active, false).unwrap();
    assert!(model.signature().is_linear());
    assert!(!model.signature().has_discrete_variables());

    for result in
        [solver.solve(&model, &options).unwrap(), resident.solve(&model, &options).unwrap()]
    {
        assert!(result.value_of(bound).unwrap().unwrap().abs() < 1e-5);
        assert!(result.soc_dual_of(active).unwrap().is_none());
    }
    assert_eq!(inactive.soc_id().index(), 0);
    assert_eq!(active.soc_id().index(), 1);
}
