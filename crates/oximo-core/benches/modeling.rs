//! Criterion timings for building whole models.
//! Run `cargo bench -p oximo-core --bench modeling`.

use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::measurement::WallTime;
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, SamplingMode, Throughput, criterion_group,
    criterion_main,
};
use oximo_core::prelude::*;
use rayon::ThreadPool;

/// Arcs entering and leaving each node of `network`.
const DEGREE: usize = 8;

fn float(value: usize) -> f64 {
    f64::from(u32::try_from(value).unwrap())
}

fn timed<T>(iterations: u64, mut build: impl FnMut() -> T) -> Duration {
    (0..iterations)
        .map(|_| {
            let start = Instant::now();
            let value = black_box(build());
            let elapsed = start.elapsed();
            drop(value);
            elapsed
        })
        .sum()
}

/// Ship from `n` plants to `n` markets: `n * n` variables and `2 * n` rows.
fn transport(n: usize, costs: &[f64]) -> Model {
    let model = Model::untyped("transport");

    let plants = Set::range(0..n);
    let markets = Set::range(0..n);

    variable!(model, x[i in plants, j in markets] >= 0.0);
    constraint!(model, supply[i in plants], sum!(x[i, j] for j in markets) <= 100.0);
    constraint!(model, demand[j in markets], sum!(x[i, j] for i in plants) >= 1.0);
    objective!(model, Min, sum!(costs[i * n + j] * x[i, j] for i in plants, j in markets));

    model
}

/// [`transport`] with string keys.
fn transport_strings(names: &[String]) -> Model {
    let model = Model::untyped("transport_strings");

    let plants = Set::strings(names.iter().map(String::as_str));
    let markets = Set::strings(names.iter().map(String::as_str));

    variable!(model, x[i in plants, j in markets] >= 0.0);
    constraint!(model, supply[i in plants], sum!(x[&i, &j] for j in markets) <= 100.0);
    constraint!(model, demand[j in markets], sum!(x[&i, &j] for i in plants) >= 1.0);
    objective!(model, Min, sum!(2.0 * x[&i, &j] for i in plants, j in markets));

    model
}

/// One variable and one two-term row per key.
fn family(n: usize) -> Model {
    let model = Model::untyped("family");

    let keys = Set::range(0..n);

    variable!(model, 0.0 <= x[i in keys] <= 10.0);
    constraint!(model, link[i in keys], x[i] - 0.5 * x[(i + 1) % n] <= 1.0);

    model
}

/// One variable and one single-term row per string key.
fn family_strings(names: &[String]) -> Model {
    let model = Model::untyped("family_strings");

    let keys = Set::strings(names.iter().map(String::as_str));

    variable!(model, x[k in keys] >= 0.0);
    constraint!(model, limit[k in keys], x[&k] <= 1.0);

    model
}

fn family_variables(n: usize) -> Model {
    let model = Model::untyped("family_variables");
    let keys = Set::range(0..n);
    variable!(model, 0.0 <= _x[i in keys] <= 10.0);

    model
}

/// Variables and rows registered one at a time under the given names, as file
/// readers do.
fn single_names(names: &[String]) -> Model {
    let model = Model::untyped("single_names");

    for name in names {
        let x = model.__var(name.as_str()).build();
        model.__add_constraint(name.as_str(), x.le(1.0));
    }

    model
}

/// Tuple keys whose names have to be checked one by one.
fn family_with_commas(sites: &Set<SmolStr>, n: usize) -> Model {
    let model = Model::untyped("family_with_commas");
    let keys = sites * &Set::range(0..n);
    variable!(model, _x[k in keys] >= 0.0);

    model
}

/// Arcs entering each node, in no particular order.
/// Arcs leaving node `k` are `k * DEGREE..(k + 1) * DEGREE`.
fn incoming_arcs(nodes: usize) -> Vec<Vec<usize>> {
    let arcs = nodes * DEGREE;
    let mut incoming: Vec<_> = (0..arcs).map(|arc| arc * 7_919 % arcs).collect();
    incoming
        .chunks_mut(DEGREE)
        .map(|arcs| {
            arcs.swap(1, 6);
            arcs.swap(2, 5);
            arcs.to_vec()
        })
        .collect()
}

/// Flow balance over `2 * DEGREE` unordered arcs per node.
fn network(incoming: &[Vec<usize>]) -> Model {
    let model = Model::untyped("network");

    let nodes = Set::range(0..incoming.len());
    let arcs = Set::range(0..incoming.len() * DEGREE);

    variable!(model, 0.0 <= flow[a in arcs] <= 10.0);
    constraint!(
        model,
        balance[k in nodes],
        sum!(flow[a] for a in incoming[k].as_slice())
            - sum!(flow[a] for a in k * DEGREE..(k + 1) * DEGREE)
            == 0.0
    );

    model
}

/// An objective over `n` terms, where term `i` uses variable `order[i]`.
fn wide_sum(order: &[usize]) -> Model {
    let model = Model::untyped("wide_sum");

    let keys = Set::range(0..order.len());
    variable!(model, x[i in keys] >= 0.0);
    objective!(model, Min, sum!(float(i) * x[order[i]] for i in keys));

    model
}

struct Runner<'a, 'b> {
    group: BenchmarkGroup<'a, WallTime>,
    pools: &'b [(&'static str, ThreadPool)],
}

impl Runner<'_, '_> {
    fn case<T>(&mut self, name: &str, size: usize, variables: usize, build: impl Fn() -> T + Sync) {
        self.group.throughput(Throughput::Elements(variables as u64));
        for (threads, pool) in self.pools {
            self.group.bench_function(BenchmarkId::new(format!("{name}/{threads}"), size), |b| {
                b.iter_custom(|iterations| pool.install(|| timed(iterations, &build)));
            });
        }
    }
}

fn bench(criterion: &mut Criterion) {
    let pools = [("1t", 1), ("6t", 6)].map(|(name, threads)| {
        (name, rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap())
    });

    let mut group = criterion.benchmark_group("modeling");
    group.sampling_mode(SamplingMode::Flat);
    let mut runner = Runner { group, pools: &pools };

    for n in [32, 128, 400] {
        let costs: Vec<_> = (0..n * n).map(|i| 1.0 + float(i % 97)).collect();
        let names: Vec<_> = (0..n).map(|i| format!("site{i}")).collect();
        runner.case("transport", n, n * n, || transport(n, &costs));
        runner.case("transport_strings", n, n * n, || transport_strings(&names));
        let long_names: Vec<_> = (0..n).map(|i| format!("distribution-center-{i:05}")).collect();
        runner.case("transport_long_strings", n, n * n, || transport_strings(&long_names));
        runner.case("product_set", n, n * n, || &Set::range(0..n) * &Set::range(0..n));
        runner.case("product_set_strings", n, n * n, || {
            &Set::strings(names.iter().map(String::as_str))
                * &Set::strings(names.iter().map(String::as_str))
        });
    }

    for n in [8_192, 200_000] {
        runner.case("family", n, n, || family(n));
        let names: Vec<_> = (0..n).map(|i| format!("site{i}")).collect();
        runner.case("family_strings", n, n, || family_strings(&names));
        runner.case("family_variables", n, n, || family_variables(n));
    }

    for n in [128, 8_192, 200_000] {
        let one_base: Vec<_> = (0..n).map(|i| format!("x[{i}]")).collect();
        let four_bases: Vec<_> =
            (0..n).map(|i| format!("{}[{}]", ["x", "y", "flow", "stock"][i % 4], i / 4)).collect();
        runner.case("single_names", n, n, || single_names(&one_base));
        runner.case("single_names_four_bases", n, n, || single_names(&four_bases));
        runner.case("family_first_lookup", n, n, || {
            let model = family_variables(n);
            assert!(model.variable_id("_x[7]").is_some());
            model
        });
    }

    for n in [16, 128, 632] {
        runner.case("symmetric_variables", n, n * (n + 1) / 2, || {
            let model = Model::untyped("symmetric_variables");
            drop(model.add_symmetric_variable("x", n));
            model
        });
    }

    let sites = Set::strings((0..32).map(|i| format!("site,{i}")));
    for n in [8, 256, 6_250] {
        runner.case("family_with_commas", n, sites.len() * n, || family_with_commas(&sites, n));
    }

    for nodes in [1_024, 25_000] {
        let incoming = incoming_arcs(nodes);
        runner.case("network", nodes, nodes * DEGREE, || network(&incoming));
    }

    for n in [32, 4_096, 200_000] {
        let ascending: Vec<_> = (0..n).collect();
        let descending: Vec<_> = (0..n).rev().collect();
        let repeated: Vec<_> = (0..n).map(|i| i % (n / 2)).collect();
        runner.case("wide_sum_ascending", n, n, || wide_sum(&ascending));
        runner.case("wide_sum_descending", n, n, || wide_sum(&descending));
        runner.case("wide_sum_repeated", n, n, || wide_sum(&repeated));
    }

    runner.group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));
    targets = bench
}
criterion_main!(benches);
