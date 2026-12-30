use oximo_core::prelude::*;

fn main() {
    let m = Model::untyped("compound assignment");
    variable!(m, x);
    variable!(m, y);
    param!(m, p = 2.0);
    let point = [3.0, 5.0];
    let value = |id| oximo_expr::evaluate(&m.arena(), id, &&point[..]).unwrap();

    let mut balance: Vec<_> = (0..3).map(|_| m.affine_zero()).collect();
    for (t, row) in (0_i32..).zip(&mut balance) {
        *row += f64::from(t) * x;
        *row -= p * y;
        *row += 1;
        *row -= 0.5;
        *row *= 4.0;
        *row /= 2;
        row.add_term(-1.0, y).add_term(2.0, x + 1.0);
    }
    let shared = x + y;
    balance[0] += &shared;
    balance[1] -= &shared;
    balance[2] += x;
    let values: Vec<_> = balance.iter().map(|row| value(row.id())).collect();
    assert_eq!(values, [-8.0, -18.0, -1.0]);
    for row in balance {
        constraint!(m, row <= 4.0);
    }

    let mut scaled = x + 1.0;
    scaled *= p;
    scaled *= &p;
    assert_eq!(value(scaled.id()), 16.0);

    let mut cost = x * y;
    cost += x;
    cost -= shared;
    cost *= 2.0;
    assert_eq!(value(cost.id()), 20.0);
    let mut dynamic = cost.into_dynamic();
    dynamic += x.sin();
    dynamic /= 2.0;
    dynamic *= y;
    dynamic /= x;
    dynamic.add_term(2.0, y.cos());
    let expected = (20.0 + 3.0_f64.sin()) / 2.0 * 5.0 / 3.0 + 2.0 * 5.0_f64.cos();
    assert!((value(dynamic.id()) - expected).abs() < 1e-12);
    objective!(m, Min, dynamic);
}
