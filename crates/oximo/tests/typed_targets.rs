//! Compile-time function-in-set support of typed models against real backends.
//!
//! rustc renders type paths in diagnostics differently once more crates are
//! linked, so the stderr snapshots are compared only with exactly the
//! `highs` and `clarabel` backend features:
//! `cargo test -p oximo --features highs,clarabel --test typed_targets`.
#![cfg(not(oximo_enzyme))]

#[test]
fn typed_targets_compile() {
    trybuild::TestCases::new().pass("tests/ui/pass/*.rs");
}

#[test]
#[cfg_attr(
    any(
        feature = "gurobi",
        feature = "mosek",
        feature = "gams",
        feature = "baron",
        feature = "pounce",
        feature = "scip",
        feature = "scip-system",
        feature = "gdp",
        feature = "clarabel-sdp"
    ),
    ignore = "stderr snapshots are compared only with exactly the `highs` and `clarabel` features"
)]
fn typed_targets_fail_to_compile() {
    trybuild::TestCases::new().compile_fail("tests/ui/fail/*.rs");
}
