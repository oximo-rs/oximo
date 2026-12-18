//! The fused planning walk must reject exactly what the separate operator
//! validation rejects, with the same error.

use super::*;
use oximo_core::Model;
use oximo_core::prelude::*;
use oximo_expr::{Expr, ExprNode, UnaryOp};
use oximo_solver::ExpressionOperator;
use oximo_solver::resident::PreparationChange;

fn outcomes(model: &Model) -> (Result<(), String>, Result<(), String>) {
    let prepared = LoweringContext::new(model).unwrap();
    let validated = validate_prepared(model, &prepared).map_err(|e| e.to_string());
    let prepared = LoweringContext::new(model).unwrap();
    let planned = plan_prepared(model, &prepared, &GurobiOptions::default(), false)
        .map(drop)
        .map_err(|e| e.to_string());
    (validated, planned)
}

/// Builds a body from `x` and a parameter.
type Body = Box<dyn Fn(&Model, ExprId, ExprId) -> ExprId>;

/// Bodies built around `x`, each with an optional operator problem.
fn bodies() -> Vec<(String, Body)> {
    let mut bodies: Vec<(String, Body)> = vec![
        ("x/p".into(), Box::new(|m, x, p| push(m, ExprNode::Div(x, p)))),
        (
            "x/0".into(),
            Box::new(|m, x, _| {
                let zero = push(m, ExprNode::Const(0.0));
                push(m, ExprNode::Div(x, zero))
            }),
        ),
        ("atan2".into(), Box::new(|m, x, _| push(m, ExprNode::Atan2(x, x)))),
        ("x^y".into(), Box::new(|m, x, p| push(m, ExprNode::Pow(x, p)))),
    ];
    for operator in ExpressionOperator::ALL {
        if let ExpressionOperator::Unary(op) = *operator
            && op != UnaryOp::Neg
        {
            bodies
                .push((op.name().into(), Box::new(move |m, x, _| push(m, ExprNode::Unary(op, x)))));
        }
    }
    bodies
}

fn push(model: &Model, node: ExprNode) -> ExprId {
    model.__sum_context().borrow_mut().push(node)
}

/// Places of a body in a model.
#[derive(Clone, Copy, Debug)]
enum Place {
    Row,
    Sum,
    Abs,
    Min,
    Shared,
    ZeroPower,
    Free,
    Range,
    Objective,
}

const PLACES: [Place; 9] = [
    Place::Row,
    Place::Sum,
    Place::Abs,
    Place::Min,
    Place::Shared,
    Place::ZeroPower,
    Place::Free,
    Place::Range,
    Place::Objective,
];

fn model_with(place: Place, body: &dyn Fn(&Model, ExprId, ExprId) -> ExprId, p: f64) -> Model {
    let model = Model::untyped("planning parity");
    variable!(model, 1.0 <= x <= 2.0);
    param!(model, denominator = p);
    let x = (x + 0.0).id();
    let body = body(&model, x, denominator.id());
    let root = match place {
        Place::Row | Place::Free | Place::Range | Place::Objective => body,
        Place::Sum => push(&model, ExprNode::Add(vec![body, x].into())),
        Place::Abs => push(&model, ExprNode::Unary(UnaryOp::Abs, body)),
        Place::Min => push(&model, ExprNode::Min(vec![body, x].into())),
        Place::Shared => {
            let square = push(&model, ExprNode::Mul(vec![body, body].into()));
            push(&model, ExprNode::Add(vec![square, body].into()))
        }
        Place::ZeroPower => {
            let zero = push(&model, ExprNode::Const(0.0));
            let power = push(&model, ExprNode::Pow(body, zero));
            push(&model, ExprNode::Add(vec![power, x].into()))
        }
    };
    let root = Expr::new(root, model.__sum_context());
    let (lower, upper) = match place {
        Place::Free => (f64::NEG_INFINITY, f64::INFINITY),
        Place::Range => (-5.0, 5.0),
        _ => (f64::NEG_INFINITY, 5.0),
    };
    if matches!(place, Place::Objective) {
        model.__minimize(root);
    } else {
        model.add_constraint(
            "row",
            Constraint::new(root.into_function(), Interval { lower, upper }),
        );
        model.__minimize(Expr::new(x, model.__sum_context()));
    }
    model
}

#[test]
fn planning_rejects_exactly_what_operator_validation_rejects() {
    let mut rejected = 0;
    for (name, body) in bodies() {
        for place in PLACES {
            for p in [0.0, 2.0] {
                let model = model_with(place, &*body, p);
                let (validated, planned) = outcomes(&model);
                assert_eq!(validated, planned, "{name} at {place:?} with p = {p}");
                rejected += usize::from(validated.is_err());
            }
        }
    }
    assert!(rejected > 2 * PLACES.len());
}

#[test]
fn zero_powers_do_not_hide_zero_denominators_in_affine_rows() {
    let model = Model::untyped("hidden zero denominator");
    variable!(model, 1.0 <= x <= 2.0);
    param!(model, p = 0.0);
    let lhs = (x + (x / p).powi(0)).as_affine().unwrap();
    let root = lhs.id();
    constraint!(model, row, lhs <= 3.0);
    objective!(model, Min, x);

    let prepared = LoweringContext::new(&model).unwrap();
    assert!(prepared.linear(root).is_some(), "extraction folds the zero power away");
    let Err(error) = plan_prepared(&model, &prepared, &GurobiOptions::default(), false) else {
        panic!("a hidden zero denominator must be rejected");
    };
    assert!(error.to_string().contains("division by zero"));
}

#[test]
fn rejected_row_replacement_keeps_resident_rows() {
    let model = Model::untyped("rejected replacement");
    variable!(model, 1.0 <= x <= 2.0);
    param!(model, p = 1.0);
    let row = constraint!(model, row, (x / p).exp() <= 10.0);
    objective!(model, Min, x);

    let env = quiet_env();
    let prepared = LoweringContext::new(&model).unwrap();
    let mut built = build_prepared(&model, &GurobiOptions::default(), &env, &prepared).unwrap();
    drop(prepared);
    let rows = built.constrs[row.index()].rows.len();
    assert!(rows > 0);

    model.set_param(p, 0.0).unwrap();
    let prepared = LoweringContext::new(&model).unwrap();
    let change = PreparationChange::Selected(
        vec![oximo_core::ParameterTarget::Algebraic(row.row_id())].into(),
    );
    let error = built.refresh(&prepared, &change).unwrap_err();
    assert!(error.to_string().contains("division by zero"));
    assert_eq!(built.constrs[row.index()].rows.len(), rows);
}

fn quiet_env() -> Env {
    let mut env = default_env().unwrap();
    env.set(gurobi_rs::param::OutputFlag, 0).unwrap();
    env
}

#[test]
fn resident_refresh_validates_changed_bodies_before_mutation() {
    use oximo_solver::{Solver, UniversalOptionsExt};

    let model = Model::untyped("resident zero denominator");
    variable!(model, 1.0 <= x <= 2.0);
    param!(model, p = 1.0);
    // Affine after extraction: the zero power hides the division.
    let lhs = (x + (x / p).powi(0)).as_affine().unwrap();
    constraint!(model, hidden, lhs <= 3.0);
    constraint!(model, lowered, (x / p).exp() <= 10.0);
    objective!(model, Min, x);

    let options = GurobiOptions::default().verbose(false);
    let mut solver = crate::GurobiPersistent::new();
    let first = solver.solve(&model, &options).unwrap();

    p.set_param_value(0.0).unwrap();
    let error = solver.solve(&model, &options).unwrap_err();
    assert!(error.to_string().contains("division by zero"), "{error}");

    p.set_param_value(1.0).unwrap();
    let again = solver.solve(&model, &options).unwrap();
    assert_eq!(again.objective(), first.objective());
}

#[test]
fn shared_validation_across_rows_still_rejects_zero_denominators() {
    let model = Model::untyped("shared zero powers");
    variable!(model, 1.0 <= x <= 2.0);
    variable!(model, 1.0 <= y <= 2.0);
    param!(model, p = 1.0);
    let hidden = (y / p).powi(0);
    for i in 0..600 {
        let lhs = (x + hidden.clone()).as_affine().unwrap();
        model.add_constraint(
            format!("row{i}"),
            Constraint::new(lhs.into_function(), Interval { lower: f64::NEG_INFINITY, upper: 9.0 }),
        );
    }
    objective!(model, Min, x);

    for parallel in [false, true] {
        let options = GurobiOptions::default().parallel_build(parallel);
        p.set_param_value(1.0).unwrap();
        let prepared = LoweringContext::new(&model).unwrap();
        plan_prepared(&model, &prepared, &options, false).unwrap();

        p.set_param_value(0.0).unwrap();
        let prepared = LoweringContext::new(&model).unwrap();
        let Err(error) = plan_prepared(&model, &prepared, &options, false) else {
            panic!("a shared zero denominator must be rejected");
        };
        assert!(error.to_string().contains("division by zero"));
    }
}
