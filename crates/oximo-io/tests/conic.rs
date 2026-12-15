//! Every text format rejects models with explicit second-order cone
//! constraints: LP/MPS/NL have no conic representation.

use oximo_core::prelude::*;
use oximo_io::{
    IoError, MpsQuadraticFormat, MpsWriteOptions, to_lp_string, to_mps_string, to_mps_string_with,
    to_nl_string,
};

fn soc_model() -> Model {
    let m = Model::untyped("socp");
    variable!(m, x);
    variable!(m, y);
    variable!(m, t >= 0.0);
    m.add_soc_constraint("cone", [x, y], t);
    constraint!(m, c0, x + y >= 1.0);
    objective!(m, Min, t);
    m
}

#[test]
fn lp_writer_rejects_soc_constraints() {
    assert!(matches!(to_lp_string(&soc_model()), Err(IoError::Conic)));
}

#[test]
fn mps_writer_rejects_soc_constraints() {
    assert!(matches!(to_mps_string(&soc_model()), Err(IoError::Conic)));
}

#[test]
fn mps_writer_rejects_soc_constraints_when_indicators_are_present() {
    let m = Model::untyped("mixed_conic_indicator");
    variable!(m, x);
    variable!(m, y);
    variable!(m, t >= 0.0);
    variable!(m, enabled, Binary);
    m.add_soc_constraint("cone", [x, y], t);
    indicator_constraint!(m, gated, enabled == 1 => x <= 2.0);
    objective!(m, Min, t);

    assert!(matches!(to_mps_string(&m), Err(IoError::Conic)));
}

#[test]
#[expect(clippy::many_single_char_names)]
fn text_writers_keep_detected_cones_as_quadratic_rows() {
    let m = Model::untyped("detected");
    variable!(m, x);
    variable!(m, y);
    variable!(m, t >= 0.0);
    variable!(m, u >= 0.0);
    variable!(m, v >= 0.0);
    constraint!(m, standard, x * x <= t * t);
    constraint!(m, rotated, x * x + y * y <= 2.0 * u * v);
    objective!(m, Min, t + u + v);
    assert!(m.signature().is_second_order_conic());
    assert!(!m.signature().has_discrete_variables());

    let lp = to_lp_string(&m).expect("LP export");
    assert!(lp.contains("rotated"), "{lp}");
    for format in [MpsQuadraticFormat::Gurobi, MpsQuadraticFormat::Cplex, MpsQuadraticFormat::Mosek]
    {
        let options = MpsWriteOptions { quadratic_format: format };
        to_mps_string_with(&m, &options).expect("MPS export");
    }
    to_nl_string(&m).expect("NL export");
}

#[test]
fn nl_writer_rejects_soc_constraints() {
    assert!(matches!(to_nl_string(&soc_model()), Err(IoError::Conic)));
}

fn sos_model() -> Model {
    let m = Model::untyped("sos");
    variable!(m, x);
    variable!(m, y);
    sos_constraint!(m, choice, SOS1, [x, y]);
    objective!(m, Min, x + y);
    m
}

#[test]
fn nl_writer_rejects_sos_constraints() {
    assert!(matches!(
        to_nl_string(&sos_model()),
        Err(IoError::UnsupportedNl { section, .. }) if section == "SOS"
    ));
}

#[test]
fn mosek_mps_writer_rejects_sos_constraints() {
    let options = MpsWriteOptions { quadratic_format: MpsQuadraticFormat::Mosek };
    assert!(matches!(
        to_mps_string_with(&sos_model(), &options),
        Err(IoError::UnsupportedMps { section, .. }) if section == "SOS"
    ));
}

#[test]
fn text_writers_omit_reformulated_source_sos_constraints() {
    let transformed = sos_model()
        .to_reformulated_sos_model(SosReformulationOptions::default().with_fallback_big_m(10.0))
        .expect("SOS reformulation");

    let lp = to_lp_string(&transformed).expect("reformulated LP");
    assert!(!lp.contains("\nSOS\n"));

    for format in [MpsQuadraticFormat::Gurobi, MpsQuadraticFormat::Cplex, MpsQuadraticFormat::Mosek]
    {
        let options = MpsWriteOptions { quadratic_format: format };
        let mps = to_mps_string_with(&transformed, &options).expect("reformulated MPS");
        assert!(!mps.contains("\nSOS\n"));
    }
}

#[test]
fn all_exporters_reject_psd_even_with_nonlinear_model_kind() {
    let m = Model::untyped("psd");
    variable!(m, x);
    psd_constraint!(m, SymmetricMatrix::from_upper_triangle(1, [x]));
    objective!(m, Min, x.exp());
    assert!(m.signature().has_nonlinear());
    assert!(!m.signature().has_discrete_variables());
    assert!(matches!(to_lp_string(&m), Err(IoError::Conic)));
    assert!(matches!(to_mps_string(&m), Err(IoError::Conic)));
    assert!(matches!(to_nl_string(&m), Err(IoError::Conic)));
}

#[test]
fn all_text_formats_export_the_lp_after_disabling_a_cone() {
    let model = soc_model();
    let handle = model.constraint_handle("cone").unwrap();
    model.set_constraint_active(handle, false).unwrap();
    assert!(model.signature().is_linear());
    assert!(!model.signature().has_discrete_variables());
    assert!(to_lp_string(&model).is_ok());
    assert!(to_mps_string(&model).is_ok());
    assert!(to_nl_string(&model).is_ok());
}
