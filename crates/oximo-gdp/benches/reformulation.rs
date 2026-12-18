//! Run with `cargo bench -p oximo-gdp --bench reformulation`.

use criterion::measurement::WallTime;
use criterion::{
    BatchSize, BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
};
use oximo_expr::ExprNode;
use oximo_gdp::prelude::*;
use oximo_solver::prepare::PreparedExpressions;
use std::hint::black_box;

fn selection(width: usize, nested: bool) -> Model {
    let model = Model::untyped("selection");
    let parent = nested.then(|| model.add_boolean("parent"));
    let branches: Vec<_> = (0..width).map(|i| model.add_boolean(format!("b{i}"))).collect();
    if let Some(parent) = parent {
        disjunction!(model, branches, parent = parent);
    } else {
        disjunction!(model, branches);
    }
    model
}

fn predicate(width: usize, kind: &str) -> Model {
    let model = Model::untyped("assertion");
    let branches: Vec<_> = (0..width).map(|i| model.add_boolean(format!("b{i}"))).collect();
    let formula = match kind {
        "exactly" => exactly(width / 2, branches),
        "and" => logical_and(branches),
        _ => logical_or(branches),
    };
    logical_constraint!(model, formula);
    model
}

fn shared(rows: usize, depth: usize) -> Model {
    let model = Model::untyped("shared expression");
    variable!(model, 0.0 <= x <= 1.0);
    let indicator = model.add_boolean("active");
    let mut arena = model.__sum_context().borrow_mut();
    let mut source = x.id();
    for _ in 0..depth {
        source = arena.push(ExprNode::Unary(UnaryOp::Neg, source));
    }
    drop(arena);
    let expression: Expr = Expr::new(source, model.__sum_context());
    for i in 0..rows {
        indicator.context().add_constraint(format!("r{i}"), expression.clone().le(2.0));
    }
    model
}

fn shared_shifted(rows: usize, depth: usize) -> Model {
    let model = Model::untyped("shared expression with distinct roots");

    variable!(model, 0.0 <= x <= 1.0);
    let indicator = model.add_boolean("active");

    let mut arena = model.__sum_context().borrow_mut();
    let mut source = x.id();
    for _ in 0..depth {
        source = arena.push(ExprNode::Unary(UnaryOp::Neg, source));
    }
    drop(arena);
    for i in 0..rows {
        let offset = model.__param(format!("p{i}"), 1.0);
        let root = model
            .__sum_context()
            .borrow_mut()
            .push(ExprNode::Add([source, offset.id()].into_iter().collect()));
        let expression: Expr = Expr::new(root, model.__sum_context());
        indicator.context().add_constraint(format!("r{i}"), expression.le(2.0));
    }
    model
}

fn history(count: usize) -> Model {
    let model = Model::untyped("history");

    for i in 0..count {
        let boolean = model.add_boolean(format!("b{i}"));
        logical_constraint!(model, boolean);
    }

    model.reformulate_gdp(GdpReformulationOptions::default()).unwrap();
    model
}

fn sparse_arena(unrelated: usize) -> Model {
    let model = Model::untyped("sparse GDP arena");

    variable!(model, 0.0 <= x <= 10.0);
    let active = model.add_boolean("active");

    let mut arena = model.__sum_context().borrow_mut();
    for _ in 0..unrelated {
        arena.push(ExprNode::Const(0.0));
    }
    let source = arena.push(ExprNode::Unary(UnaryOp::Neg, x.id()));
    drop(arena);
    let expression: Expr = Expr::new(source, model.__sum_context());
    active.context().add_constraint("row", expression.ge(-2.0));
    model
}

fn compound_logic(count: usize, kind: &str) -> Model {
    let model = Model::untyped("compound logic");

    let booleans: Vec<_> = (0..=count).map(|i| model.add_boolean(format!("b{i}"))).collect();
    for pair in booleans.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let formula = match kind {
            "implies" => implies(a, b),
            "iff" => iff(a, b),
            _ => a ^ b,
        };
        logical_constraint!(model, formula);
    }

    model
}

fn measure(
    group: &mut BenchmarkGroup<'_, WallTime>,
    case: &str,
    size: usize,
    repetitions: usize,
    setup: impl Fn() -> Model,
) {
    group.throughput(Throughput::Elements(repetitions as u64));
    group.bench_function(BenchmarkId::new(case, size), |bencher| {
        bencher.iter_batched_ref(
            &setup,
            |model| {
                for _ in 0..repetitions {
                    black_box(model.reformulate_gdp(GdpReformulationOptions::default()).unwrap());
                }
            },
            BatchSize::PerIteration,
        );
    });
}

fn measure_preparation(group: &mut BenchmarkGroup<'_, WallTime>, rows: usize, extraction: bool) {
    let case = if extraction { "shared_preparation_extract" } else { "shared_preparation_kind" };

    group.throughput(Throughput::Elements(rows as u64));
    group.bench_function(BenchmarkId::new(case, rows), |bencher| {
        bencher.iter_batched_ref(
            || {
                let model = shared(rows, 1000);
                model.reformulate_gdp(GdpReformulationOptions::default()).unwrap();
                let expressions = PreparedExpressions::new((*model.arena()).clone());

                (model, expressions)
            },
            |(model, expressions)| {
                if extraction {
                    for row in model.constraints().algebraic() {
                        black_box(expressions.linear(row.lhs).unwrap());
                    }
                } else {
                    black_box(model.signature());
                }
            },
            BatchSize::PerIteration,
        );
    });
}

fn measure_incremental(group: &mut BenchmarkGroup<'_, WallTime>, history: usize) {
    let case = "incremental_history";

    group.throughput(Throughput::Elements(20));
    group.bench_function(BenchmarkId::new(case, history), |bencher| {
        bencher.iter_batched_ref(
            || {
                let model = Model::untyped(case);
                let b = model.add_boolean("b");

                for _ in 0..history {
                    logical_constraint!(model, b);
                }
                model.reformulate_gdp(GdpReformulationOptions::default()).unwrap();

                // Exclude the one-time vector growth after the initial batch.
                logical_constraint!(model, b);
                model.reformulate_gdp(GdpReformulationOptions::default()).unwrap();

                let boolean = b.id();

                (model, boolean)
            },
            |(model, boolean)| {
                let b = model.boolean_handle(*boolean);

                for _ in 0..20 {
                    logical_constraint!(model, b);
                    black_box(model.reformulate_gdp(GdpReformulationOptions::default()).unwrap());
                }
            },
            BatchSize::PerIteration,
        );
    });
}

fn reformulation(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("gdp/reformulation");

    for width in [1000, 16_000] {
        measure(&mut group, "selection", width, 1, || selection(width, false));
        measure(&mut group, "nested_selection", width, 1, || selection(width, true));
    }

    for kind in ["exactly", "and", "or"] {
        measure(&mut group, kind, 1000, 1, || predicate(1000, kind));
    }

    for rows in [100, 1000] {
        measure(&mut group, "shared_depth_1000", rows, 1, || shared(rows, 1000));
        measure(&mut group, "shared_shifted_depth_1000", rows, 1, || shared_shifted(rows, 1000));
    }

    measure(&mut group, "no_op_history", 10_000, 20, || history(10_000));

    for kind in ["implies", "iff", "xor"] {
        measure(&mut group, kind, 1000, 1, || compound_logic(1000, kind));
    }

    for rows in [100, 1000] {
        measure_preparation(&mut group, rows, false);
        measure_preparation(&mut group, rows, true);
    }

    for unrelated in [0, 200_000, 1_000_000] {
        measure(&mut group, "sparse_arena", unrelated, 1, || sparse_arena(unrelated));
    }

    for count in [1000, 100_000] {
        measure_incremental(&mut group, count);
    }

    group.finish();
}

criterion_group!(benches, reformulation);
criterion_main!(benches);
