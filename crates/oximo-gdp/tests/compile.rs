#[test]
fn gdp_modeling_type_boundary() {
    let cases = trybuild::TestCases::new();
    cases.pass("tests/ui/pass/*.rs");
    cases.compile_fail("tests/ui/fail/*.rs");
    cases.pass("tests/ui/target_pass/*.rs");
    cases.compile_fail("tests/ui/target_fail/*.rs");
}
