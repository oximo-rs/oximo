#[cfg(feature = "_benchmark-proprietary")]
use criterion::Criterion;

#[cfg(feature = "_benchmark-proprietary")]
use super::common::sizes;

#[cfg(feature = "_benchmark-proprietary")]
/// Measure Gurobi preprocessing before serial FFI uploads.
pub fn bench(criterion: &mut Criterion) {
    use oximo_gurobi::benchmark_support as support;

    // Measures complete native model construction, with one Gurobi environment
    // reused across iterations and optimization excluded.
    let env = support::environment().unwrap();
    let mut translation = criterion.benchmark_group("preprocessing/gurobi_translation");
    translation.sample_size(20);
    type Builder = Box<dyn Fn(usize) -> oximo::prelude::Model>;
    let builders: [(&str, Builder); 7] = [
        ("lp", Box::new(|rows| support::model(rows, 1))),
        ("qcp", Box::new(|rows| support::model(rows, 2))),
        ("nlp", Box::new(|rows| support::model(rows, 3))),
        ("lp_dense", Box::new(support::lp_dense)),
        ("qcp_spread", Box::new(support::qcp)),
        ("nlp_mixed", Box::new(support::nlp)),
        ("soc", Box::new(support::soc)),
    ];
    for (kind, build) in &builders {
        for (size, rows) in sizes(support::THRESHOLD) {
            let model = build(rows);
            translation.throughput(criterion::Throughput::Elements(rows as u64));
            translation.bench_with_input(
                criterion::BenchmarkId::new(format!("{kind}/{size}/{rows}"), "auto"),
                &model,
                |bencher, model| {
                    bencher.iter(|| {
                        std::hint::black_box(
                            support::translate_with(std::hint::black_box(model), &env, None)
                                .unwrap(),
                        )
                    });
                },
            );
        }
    }
    translation.finish();

    let mut crossover = criterion.benchmark_group("preprocessing/gurobi_crossover");
    crossover.sample_size(20);
    for (kind, build) in &builders[3..] {
        for rows in super::common::crossover_sizes() {
            let model = build(rows);
            super::common::pair(&mut crossover, &format!("{kind}/{rows}"), rows, &model, |m, p| {
                support::translate_with(m, &env, Some(p)).unwrap()
            });
        }
    }
    crossover.finish();
}

#[cfg(not(feature = "_benchmark-proprietary"))]
/// Leave the Gurobi groups absent unless proprietary benchmarks are enabled.
pub fn bench(_criterion: &mut criterion::Criterion) {}
