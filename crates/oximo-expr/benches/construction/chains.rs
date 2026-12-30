use std::hint::black_box;
use std::time::Instant;

use oximo_expr::{Affine, Expr, ExprArena, ExprArenaCell, ExprId, VarId, evaluate, extract_linear};

use crate::allocation;

/// Distinct variables in each `interleaved_sum` accumulator.
const INTERLEAVED_TERMS: u32 = 100;

fn cancellation_fixture(kind: &str, n: u32) -> (ExprArena, ExprId) {
    let cell = ExprArenaCell::new(ExprArena::new());
    let vars: Vec<_> = (0..n).map(|i| Expr::from_var(&cell, VarId(i))).collect();
    let sum =
        vars.iter().copied().map(Expr::<oximo_expr::Affine>::from).reduce(|a, b| a + b).unwrap();
    let pid = cell.borrow_mut().new_param(2.0);
    let p = Expr::from_param(&cell, pid);
    let input = if kind == "cancel_add" { sum.clone() - sum + p } else { (sum.clone() - sum) * p };
    let arena = (*cell.borrow()).clone();
    (arena, input.id())
}

/// A sum of `n` groups of `width` variables and a parameter.
fn grouped_sum(cell: &ExprArenaCell, n: u32, width: u32) -> Expr<'_, Affine> {
    let group = |group: u32| {
        let first = group * width;
        (first + 1..first + width).fold(2.0 * Expr::from_var(cell, VarId(first)), |sum, i| {
            sum + 2.0 * Expr::from_var(cell, VarId(i))
        })
    };
    let pid = cell.borrow_mut().new_param(2.0);

    (1..n).fold(group(0), |sum, i| sum + group(i)) + Expr::from_param(cell, pid)
}

/// Multiply every sum by every variable, timing only the products.
fn factor_products(sums: u32, products: u32, n: u32, width: u32) -> (u128, usize) {
    let cell = ExprArenaCell::new(ExprArena::new());
    let factors: Vec<_> = (0..sums).map(|_| grouped_sum(&cell, n, width)).collect();
    let variables: Vec<_> = (0..products).map(|i| Expr::from_var(&cell, VarId(i))).collect();
    let start = Instant::now();
    for &variable in &variables {
        for factor in &factors {
            black_box(factor * variable);
        }
    }

    let elapsed = start.elapsed().as_nanos();
    let nodes = cell.borrow().len();

    (elapsed, nodes)
}

fn construct(kind: &str, n: u32, fixture: Option<&(ExprArena, ExprId)>) -> (u128, usize) {
    let start = Instant::now();
    // Retain the original complete-operation scope, using a bounded fresh arena.
    if let Some((snapshot, input)) = fixture {
        let cell = ExprArenaCell::new(snapshot.clone());
        black_box(Expr::new(*input, &cell) * Expr::from_var(&cell, VarId(0)));
        let nodes = cell.borrow().len();
        drop(cell);
        return (start.elapsed().as_nanos(), nodes);
    }
    let cell = ExprArenaCell::new(ExprArena::new());
    if let Some((case, width)) = kind.split_once("_factor/") {
        let width = width.parse().expect("group width");
        return match case {
            "shared" => factor_products(1, 64, n, width),
            "single" => factor_products(16, 1, n, width),
            _ => factor_products(n, 16, 4, width),
        };
    }

    if kind == "scaled_sum" {
        let variables: Vec<_> = (0..16).map(|i| Expr::from_var(&cell, VarId(i))).collect();
        let mut expression = 1.0 * variables[0];
        for i in 0..n as usize {
            expression *= 0.5;
            expression += variables[i % variables.len()];
        }
        black_box(expression);
        let nodes = cell.borrow().len();
        drop(cell);
        return (start.elapsed().as_nanos(), nodes);
    }

    if kind == "right_subtraction" {
        let variables: Vec<_> = (0..n).map(|i| Expr::from_var(&cell, VarId(i))).collect();
        let mut expression = variables[0].square();
        for variable in &variables[1..] {
            expression = variable.square() - expression;
        }
        black_box(expression);
        let nodes = cell.borrow().len();
        drop(cell);
        return (start.elapsed().as_nanos(), nodes);
    }

    if kind == "interleaved_sum" {
        let variables: Vec<_> =
            (0..INTERLEAVED_TERMS).map(|i| Expr::from_var(&cell, VarId(i))).collect();
        let mut sums: Vec<Expr<'_, Affine>> = (0..n).map(|_| 1.0 * variables[0]).collect();
        for &variable in &variables[1..] {
            for sum in &mut sums {
                *sum += 2.0 * variable;
            }
        }
        black_box(&sums);
        let nodes = cell.borrow().len();
        drop(sums);
        drop(cell);
        return (start.elapsed().as_nanos(), nodes);
    }

    if kind == "small_subtraction" {
        let variables: Vec<_> = (0..n).map(|i| Expr::from_var(&cell, VarId(i))).collect();
        let mut expression = 1.0 * variables[0];
        for &variable in &variables[1..] {
            expression -= 2.0 * variable;
        }
        black_box(expression);
        let nodes = cell.borrow().len();
        drop(cell);
        return (start.elapsed().as_nanos(), nodes);
    }

    if matches!(kind, "sum" | "symbolic_sum") {
        let pid = cell.borrow_mut().new_param(2.0);
        let p = Expr::from_param(&cell, pid);
        let expression = (0..n)
            .map(|i| {
                let x = Expr::from_var(&cell, VarId(i));
                if kind == "symbolic_sum" { (p * x).into_dynamic() } else { x.into_dynamic() }
            })
            .reduce(|a, b| a + b)
            .unwrap();
        black_box(expression);
        let nodes = cell.borrow().len();
        drop(cell);
        return (start.elapsed().as_nanos(), nodes);
    }

    let x = Expr::from_var(&cell, VarId(0));
    let mut expression = x.into_dynamic();
    for _ in 1..n {
        expression = match kind {
            "powers" => expression.powi(2),
            "quadratic" => expression + x * x,
            "product" => expression * x,
            _ => panic!("unknown construction case: {kind}"),
        };
    }

    black_box(expression);
    let nodes = cell.borrow().len();
    drop(cell);

    (start.elapsed().as_nanos(), nodes)
}

pub fn measure_cases(filter: Option<&str>) {
    for (kind, sizes) in [
        ("product", &[32, 500, 1000, 2000, 4000][..]),
        ("powers", &[32, 1000, 4000][..]),
        ("quadratic", &[32, 4096][..]),
        ("right_subtraction", &[256, 1024, 4096][..]),
        ("sum", &[32, 4096][..]),
        ("symbolic_sum", &[32, 4096][..]),
        ("interleaved_sum", &[1, 64, 1000, 10_000][..]),
        ("small_subtraction", &[8, 32][..]),
        ("scaled_sum", &[256][..]),
        ("shared_factor/1", &[1000][..]),
        ("shared_factor/32", &[50, 1000][..]),
        ("single_factor/1", &[8, 1000][..]),
        ("single_factor/32", &[2, 50, 1000][..]),
        ("nested_factor/32", &[60, 70, 1000][..]),
        ("cancel_add", &[64, 4096][..]),
        ("cancel_scale", &[64, 4096][..]),
    ] {
        for &n in sizes {
            if filter.is_some_and(|value| value != format!("{kind}/{n}")) {
                continue;
            }
            let fixture = kind.starts_with("cancel").then(|| cancellation_fixture(kind, n));
            if let Some((snapshot, input)) = &fixture {
                let cell = ExprArenaCell::new(snapshot.clone());
                let expression = Expr::new(*input, &cell) * Expr::from_var(&cell, VarId(0));
                assert!(expression.as_affine().is_ok());
                assert!(extract_linear(&cell.borrow(), expression.id()).is_some());
                let values = vec![3.0; n as usize];
                let expected = if kind == "cancel_add" { 6.0 } else { 0.0 };
                let actual = evaluate(&cell.borrow(), expression.id(), &&values[..]).unwrap();
                assert!((actual - expected).abs() < 1e-12);
                eprintln!("correct=true");
            }
            let warmup = construct(kind, n, fixture.as_ref()).0.max(1);
            let iterations = (10_000_000 / warmup).clamp(1, 128);
            let mut samples = [0; 7];
            for sample in &mut samples {
                *sample =
                    (0..iterations).map(|_| construct(kind, n, fixture.as_ref()).0).sum::<u128>()
                        / iterations;
            }
            samples.sort_unstable();
            let mut nodes = 0;
            let (calls, bytes, peak) = allocation::allocations(|| {
                nodes = construct(kind, n, fixture.as_ref()).1;
            });
            // Stored-coefficient accounting is specific to the affine matrix.
            println!("{kind},chain,{n},build,{},{calls},{bytes},{peak},{nodes},", samples[3]);
        }
    }
}
