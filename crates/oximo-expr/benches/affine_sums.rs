//! Criterion timings for coefficient accumulation in affine sums.
//! Run `cargo bench -p oximo-expr --bench affine_sums`.

use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use oximo_expr::{
    AffineBuilder, Expr, ExprArena, ExprArenaCell, ExprNode, VarId, VariableHandle, extract_linear,
};

const SIZES: [u32; 6] = [8, 16, 32, 64, 4_096, 200_000];
const MIN_TERMS: u32 = 8_192;
const FIRST_REUSES: u32 = 64;

type Order = fn(u32, u32) -> u32;

/// Variable index of term `i` out of `n`.
const ORDERS: [(&str, Order); 8] = [
    ("ascending", |i, _| i),
    ("descending", |i, n| n - 1 - i),
    ("repeated", |i, n| i % (n / 2)),
    ("interleaved", |i, n| i / 2 + (i % 2) * (n / 2)),
    ("reversed_repeat", |i, n| if i < n / 2 { i } else { n - 1 - i }),
    ("interleaved_repeat", |i, n| {
        let i = i % (n / 2);
        i / 2 + (i % 2) * (n / 4)
    }),
    ("few_shuffled", |i, _| i.wrapping_mul(2_654_435_761) >> 28),
    ("shuffled", |i, n| i * if n <= 16 { 5 } else { 7_919 } % n),
];

fn variables(arena: &ExprArenaCell, n: u32, order: Order) -> Vec<VariableHandle<'_>> {
    (0..n).map(|i| Expr::from_var(arena, VarId(order(i, n)))).collect()
}

fn build(n: u32, order: Order, repeats: u32, compensated: bool) -> Duration {
    let arena = ExprArenaCell::new(ExprArena::new());
    let terms = variables(&arena, n, order);
    let start = Instant::now();
    for _ in 0..repeats {
        let mut builder = if compensated {
            AffineBuilder::with_capacity_compensated(&arena, terms.len())
        } else {
            AffineBuilder::with_capacity(&arena, terms.len())
        };

        for &term in &terms {
            builder.add_term(2.0, term);
        }

        black_box(builder.finish());
    }

    start.elapsed()
}

/// A builder that has emitted one sum of 4,096 ascending variables.
fn used_builder(arena: &ExprArenaCell) -> AffineBuilder<'_> {
    let mut builder = AffineBuilder::new(arena);
    for term in variables(arena, 4_096, |i, _| i) {
        builder.add_term(2.0, term);
    }

    black_box(builder.build());
    builder
}

fn build_first_reuse(n: u32, order: Order) -> Duration {
    let arena = ExprArenaCell::new(ExprArena::new());
    let mut builders: Vec<_> = (0..FIRST_REUSES).map(|_| used_builder(&arena)).collect();
    let terms = variables(&arena, n, order);
    let start = Instant::now();
    for builder in &mut builders {
        for &term in &terms {
            builder.add_term(2.0, term);
        }

        black_box(builder.build());
    }

    start.elapsed()
}

fn build_reused(n: u32, order: Order, repeats: u32) -> Duration {
    let arena = ExprArenaCell::new(ExprArena::new());
    let mut builder = used_builder(&arena);
    let terms = variables(&arena, n, order);
    let start = Instant::now();
    for _ in 0..repeats {
        for &term in &terms {
            builder.add_term(2.0, term);
        }

        black_box(builder.build());
    }

    start.elapsed()
}

fn bench(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("affine_sums");
    for n in SIZES {
        let repeats = MIN_TERMS.div_ceil(n);
        group.throughput(Throughput::Elements(u64::from(n) * u64::from(repeats)));
        for (name, order) in ORDERS {
            for (kind, compensated) in [("builder", false), ("compensated", true)] {
                group.bench_function(BenchmarkId::new(format!("{kind}/{name}"), n), |b| {
                    b.iter_custom(|iters| {
                        (0..iters).map(|_| build(n, order, repeats, compensated)).sum()
                    });
                });
            }

            if n <= 32 {
                group.bench_function(BenchmarkId::new(format!("reused/{name}"), n), |b| {
                    b.iter_custom(|iters| {
                        (0..iters).map(|_| build_reused(n, order, repeats)).sum()
                    });
                });
            }

            let mut arena = ExprArena::new();
            let children = (0..n).map(|i| arena.var(VarId(order(i, n)))).collect();
            let root = arena.push(ExprNode::Add(children));
            group.bench_function(BenchmarkId::new(format!("extract/{name}"), n), |b| {
                b.iter(|| {
                    for _ in 0..repeats {
                        black_box(extract_linear(&arena, black_box(root)).unwrap());
                    }
                });
            });
        }
    }

    for n in [8, 32] {
        group.throughput(Throughput::Elements(u64::from(n * FIRST_REUSES)));
        for (name, order) in ORDERS {
            if matches!(name, "ascending" | "shuffled") {
                group.bench_function(BenchmarkId::new(format!("first_reuse/{name}"), n), |b| {
                    b.iter_custom(|iters| (0..iters).map(|_| build_first_reuse(n, order)).sum());
                });
            }
        }
    }

    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));
    targets = bench
}
criterion_main!(benches);
