# oximo-solver

Solver trait, result types, status codes, and shared option building blocks for [oximo](https://github.com/oximo-rs/oximo).

This crate defines the contract that backend crates implement. End users interact with concrete backends (`Highs`, `Gurobi`, `Gams`) exposed by the umbrella `oximo` crate, they do not depend on this crate directly unless they are writing a new backend.

## Usage

```toml
[dependencies]
oximo-solver = "0.9.0"
oximo-core   = "0.9.0"
```

## Solving a model

Every backend implements `Solver`. Build a model, pick a backend, and call
`solve` with that backend's options:

```rust,ignore
use oximo::prelude::*;
use oximo::solvers::Highs;

let m = Model::<Highs>::new("production");
variable!(m, x >= 0.0);
constraint!(m, x >= 2.0);
objective!(m, Min, x);

let result = Highs.solve(&m, &HighsOptions::default())?;
println!("objective = {:?}", result.objective());
```

A model typed for one backend can also be solved directly with
`m.solve(&HighsOptions::default())`:

```rust
use oximo_core::prelude::*;
use oximo_solver::{DefaultBackend, ModelSolveExt, SolverError, SolverResult};

fn solve_twice<B: DefaultBackend>(
    model: &Model<B>,
    quick: &B::Options,
    precise: &B::Options,
) -> Result<SolverResult, SolverError> {
    let first = model.solve(quick)?;
    if first.has_solution() { Ok(first) } else { model.solve(precise) }
}
```

Each call uses a new default solver. To solve repeatedly, bind the model to a
persistent handle, which reuses the backend model between solves:

```rust,ignore
let mut solver = m.persistent();
let first = solver.solve(&options)?;
price.set_param_value(2.0)?;
let second = solver.solve(&options)?;
```

Call `solve` on the solver when it is configured or not named by the model's type
(untyped models and tuple targets). To bind a model to a handle from a configured
solver, use `PersistentModel::new(&model, solver.persistent())`.

### Typed and untyped models

The type parameter on `Model` says which solvers you intend to use. It decides
when you hear about something the solver cannot handle:

| You build                | You can solve it with | Unsupported function-in-set pairs are reported |
| ------------------------ | --------------------- | ---------------------------------------------- |
| `Model<Highs>`           | HiGHS                 | as compile errors¹                             |
| `Model<(Highs, Gurobi)>` | HiGHS or Gurobi       | as compile errors¹                             |
| `Model::untyped(..)`     | any solver            | by `solve`, as `IncompatibleModel`             |

¹ Except rows of dynamic degree, whose degree is classified and checked by `solve`.

Solving a `Model<Highs>` with Clarabel does not compile. Use an untyped model
when the solver is chosen at runtime, and call `model.retarget::<Highs>()` to
check an untyped model (for example one read from a file) and get a
`Model<Highs>` back.

A typed model can still fail at solve time: operators, whole-model rules and
pairs that need an explicit reformulation are checked by `solve`. See
[Model compatibility](#model-compatibility) to run the same checks up front.

## Model compatibility

`ModelRequirements::infer(&model)` captures typed domains, function/set pairs,
objective sense, SOS kinds, operators, prerequisites, and combination facts. Its
owned entries retain every source ID/name and the original constraint signature.
Inactive constraints and unreachable expression nodes contribute no requirements.
Selected lowerings are authoritative; runtime narrowing and existing quadratic
cone recognition provide alternative supported interfaces.

`solver.profile(&options).check(&requirements)` matches that snapshot against the
adapter's declarations. `profile.check_model(&model)` checks current structural
requirements directly, reusing revision-valid summaries and materializing source
names only for diagnostics that need them. Profile queries such as
`constraint_support(PairSignature::of::<F, S>())`, `objective_support`,
`declares::<F, S>()` (a typed model accepts the pair) and
`is_confirmed::<F, S>()` (solving accepts it without conditions) describe
individual pairs. Whole-model matching also checks combinations.

`solver.validate_model(&model, &options)` additionally runs local data and route
checks without starting a native solver. Both paths return `CompatibilityReport`:

| Query            | Meaning                                                         |
| ---------------- | --------------------------------------------------------------- |
| `is_supported()` | No known incompatibilities; a solve attempt is allowed.         |
| `is_confirmed()` | No incompatibilities or unresolved conditions.                  |
| `errors`         | Typed unmet requirements with all source locations and reasons. |
| `conditions`     | Explicit uncertainty, such as an unknown external GAMS solver.  |

Each diagnostic retains `alternatives`, pairing every considered requirement
with its resolved support result. Failed native representations remain available
alongside the original function signature, including in formatted reports.

```rust
use oximo_core::prelude::*;
use oximo_solver::{ExprClass, ModelRequirements, profile};

profile! {
    /// An LP/MILP/QP adapter.
    pub struct Adapter;
    name = "LP/MILP/QP adapter";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    ScalarQuadratic in [ObjectiveSet] => native;
    SingleVariable in [Integer] => native;
    operators = all;
    reject(
        |f| f.signature.has_discrete_variables()
            && f.signature.objective_class() == ExprClass::Quadratic,
        "no quadratic objectives with discrete variables"
    );
}

let model = Model::untyped("inspect");
variable!(model, x, Integer);
objective!(model, Min, x.square());

let report = Adapter::static_profile().check(&ModelRequirements::infer(&model));
// Every pair is supported, but the combination rule rejects the model.
assert!(!report.is_supported());
```

## Shared preparation and reconstruction

Create a fresh `prepare::LoweringContext` for each model build. It captures
parameter values and exposes the original IDs, bounds, activity flags and semantic
declarations.

Adapters remain responsible for native layouts, supported representations,
coordinate mappings, status decoding, and evidence that primal points, duals and
global bounds are available. Finish every assembled result with
`reconstruct::finalize_result`, passing the source model and variable count captured
during translation.

## `SolverResult`

`termination` records why the solve stopped, while `primal_status` records whether a usable
point came back.

| Field           | Type                           | Description                                       |
| --------------- | ------------------------------ | ------------------------------------------------- |
| `termination`   | `TerminationStatus`            | Why the solve stopped                             |
| `primal_status` | `PrimalStatus`                 | Whether a usable primal point is available        |
| `solutions`     | `Vec<SolutionPoint>`           | Primal points, best first (empty if no solution)  |
| `dual`          | `SolutionValues<ConstraintId>` | Stored algebraic-row duals at the best point      |
| `reduced_costs` | `SolutionValues<VarId>`        | Variable reduced costs at the best point          |
| `best_bound`    | `Option<f64>`                  | Dual/relaxation bound (branch-and-bound backends) |
| `gap`           | `Option<f64>`                  | Relative optimality gap, when reported            |
| `solve_time`    | `Duration`                     | Wall time around the solve call                   |
| `iterations`    | `u64`                          | Simplex iteration count (if reported)             |
| `raw_log`       | `Option<String>`               | Solver stdout/stderr                              |

Each `SolutionPoint` holds the `primal` variable values (`SolutionValues<VarId>`) and that point's `objective` (`Option<f64>`). Index `0` is the best/incumbent.
Backends with solution pools return the extra points after it.

## Result accessors

```rust,ignore
result.objective()            // Option<f64>, best solution's objective
result.value_of(expr)         // Result<Option<f64>, ModelMismatchError>
result.value(var_id)          // Option<f64>, primal value by VarId (best solution)
result.dual_of(scalar_handle) // Result<Option<f64>, ModelMismatchError>
result.best()                 // Option<&SolutionPoint>, same as .solution(0)
result.solution(i)            // Option<&SolutionPoint>, i-th pooled point
result.result_count()         // usize, number of returned points
result.has_solution()         // true when a usable primal point is available
result.report(&model)         // Result<ModelReport, ModelMismatchError>

// Indexed variables
result.value_of_idx(&flow, "nyc")                           // Result<Option<f64>, ModelMismatchError>
result.values_of(&flow)?                                    // Iterator<(IndexKeyRef, f64)>
result.values_of(&flow)?.filter(|(_, v)| *v != 0.0)         // nonzero only
```

Expression, matrix, algebraic-constraint, and SOC queries use the parameter
values captured for the solve. Changing a model parameter does not change an
old result's answers. Each result and pooled `SolutionPoint` stores its model
identity and an immutable `ParameterSnapshot`, shared without retaining the
expression arena.

Snapshot queries return `Ok(None)` for missing primal variables or parameters
added after the solve. Newly constructed expressions can use captured parameters.
Constraint definitions and bounds still come from the supplied model.

Use `dual_of(scalar_handle)` for the multiplier of the original scalar constraint. The raw
`dual` storage uses stored algebraic rows, whose scaling may differ. If a solver or
transformation cannot supply an original-constraint multiplier, `dual_of` returns
`None`.

## `TerminationStatus`

Why the solve stopped (complementary to whether a point was returned).

| Variant                 | Meaning                                                |
| ----------------------- | ------------------------------------------------------ |
| `Optimal`               | Proven globally optimal                                |
| `LocallyOptimal`        | A local optimum                                        |
| `Infeasible`            | No feasible solution exists                            |
| `Unbounded`             | Objective is unbounded                                 |
| `InfeasibleOrUnbounded` | Infeasible or unbounded; solver could not tell which   |
| `IterationLimit`        | Stopped at an iteration limit                          |
| `TimeLimit`             | Stopped at a time limit                                |
| `NodeLimit`             | Stopped at a branch-and-bound node limit               |
| `Interrupted`           | Stopped early (user limit/interrupt, sub-optimal stop) |
| `NumericError`          | Solver reported numerical difficulties                 |
| `NotSolved`             | Default, solve not yet called                          |
| `Other(String)`         | Backend-specific status not covered above              |

## `PrimalStatus`

| Variant         | Meaning                                           |
| --------------- | ------------------------------------------------- |
| `NoSolution`    | No primal point is available                      |
| `FeasiblePoint` | A feasible point is available, not proven optimal |
| `OptimalPoint`  | A proven-optimal point is available               |

## `SolverError`

| Variant                     | Cause                                                           |
| --------------------------- | --------------------------------------------------------------- |
| `IncompatibleModel(report)` | A function-in-set pair, operator or combination is unsupported  |
| `NoObjective`               | Model has no objective set                                      |
| `Nonlinear`                 | Backend cannot handle nonlinear expressions                     |
| `Backend(String)`           | Backend-reported error (e.g. license failure, bad option)       |
| `Core(Error)`               | Error from `oximo-core`                                         |

## Universal options

All backend options structs embed `UniversalOptions` and implement `HasUniversal`, which enables the `UniversalOptionsExt` blanket impl:

```rust,ignore
use oximo_solver::UniversalOptionsExt;
use std::time::Duration;

let opts = MyBackendOptions::default()
    .time_limit(Duration::from_secs(120))
    .threads(4)
    .verbose(true);
```

| Method                  | Field        | Type               |
| ----------------------- | ------------ | ------------------ |
| `.time_limit(Duration)` | `time_limit` | `Option<Duration>` |
| `.threads(u32)`         | `threads`    | `Option<u32>`      |
| `.verbose(bool)`        | `verbose`    | `Option<bool>`     |

### Implementing `HasUniversal` for a new backend

```rust
use oximo_solver::{HasUniversal, UniversalOptions};

#[derive(Default)]
pub struct MyOptions {
    universal: UniversalOptions,
    // backend-specific fields ...
}

impl HasUniversal for MyOptions {
    fn universal(&self) -> &UniversalOptions { &self.universal }
    fn universal_mut(&mut self) -> &mut UniversalOptions { &mut self.universal }
}
```

## Projecting reformulated results

`to_reformulated_*` returns an independent model that preserves source IDs and
appends generated variables, rows, and cones. `SourceProjection` maps a result
solved on that model back to the source:

```rust,ignore
let plan = SourceProjectionPlan::capture(&source);
let transformed = source.to_reformulated_sos_model(options)?;
let result = solver.solve(&transformed, &solver_options)?;

let projected = SourceProjection::with_plan(&source, &plan)
    .from_transformed(&transformed)
    .with_objective(ObjectiveTransform { sign: 1.0, offset: 0.0 })
    .reevaluate_objective_expr(x + y)?
    .project(result)?;
```

The projection drops generated variables, algebraic rows, SOC/PSD cones, and
their reduced costs and multipliers. It rebinds provenance to the source
identity and preserves the solve-time source parameter values.

For an in-place reformulation (`reformulate_sos`, `reformulate_indicators`),
capture a `SourceProjectionPlan` before transforming, then omit `from_transformed`
because the result already belongs to the source identity.

## Declaring a profile

Backends declare their function-in-set support once with `profile!`. One
declaration produces the backend type, its compile-time
`oximo_core::Supports<F, S>` impls, a generated support table in the type's
rustdoc, and the `&'static` runtime profile returned by `static_profile()`:

```rust
oximo_solver::profile! {
    /// An LP/MILP backend.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct MyLp;

    name = "MyLp";
    ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
    SingleVariable in [Integer, Binary] => native;

    // Admitted, but the user must call `Model::reformulate_indicators` first.
    Indicator in [IndicatorSet] => after(IndicatorBigM);
    operators = all;
}

let profile = MyLp::static_profile();
assert_eq!(profile.name, "MyLp");
assert!(profile.entries().len() > 5);
```

Routes are `native`, `native_if(Condition)` (checked when solving),
`after(Reformulation)` (an explicit reformulation the user applies) and
`native_if_else(Condition, Reformulation)`.

## Writing a new backend

Mirror the layout of an existing backend crate (`oximo-highs`, `oximo-gurobi`, `oximo-gams`):

1. `lib.rs`: the backend type declared with `profile!` + `impl Solver`. `profile()` returns `Cow::Borrowed(Self::static_profile())`, or a narrowed copy for option-dependent backends. `solve_core()` delegates to `translate::solve`.
2. `options.rs`: converts `MyOptions` into the backend's native option calls.
3. `translate.rs`: `ModelCore` -> backend conversion and result extraction.

`solve` calls `solve_core` without checking the model, so `solve_core` must call `self.validate_model(model, opts).into_result()?` before any native setup. Backends whose profile depends on options cache one profile per configuration with `ProfileCache`.

For a persistent handle, add `impl SolverHandle for MyPersistent { type Base = My; }` so models typed for `My` can be solved by the handle. Add an optional dep + feature in `oximo/Cargo.toml` and re-export the type under `oximo::solvers`.

## License

MIT OR Apache-2.0
