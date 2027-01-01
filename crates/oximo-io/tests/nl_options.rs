//! Tests for the `.nl` writer's option surface: comments toggle, precision,
//! NaN/Inf strings, binary format, .row/.col sidecar, and F/S/d/r hooks.

use oximo_core::prelude::*;
use oximo_expr::VarId;
use oximo_io::{
    ArgumentCount, ImportedFunction, IoError, NlFormat, SuffixData, SuffixTarget, SuffixValues,
    WriteOptions, read_nl, to_nl_string_with, write_nl_files, write_nl_with,
};
use tempfile::TempDir;

fn simple_lp() -> Model {
    let m = Model::untyped("opt");
    variable!(m, x);
    variable!(m, y);
    objective!(m, Min, x + 2.0 * y);
    constraint!(m, c0, x + y >= 3.0);
    m
}

#[test]
fn no_comments() {
    let m = simple_lp();
    let s = to_nl_string_with(&m, &WriteOptions::ascii_lean()).expect("write");
    assert!(s.starts_with("g3 1 1 0\n"));
    assert!(!s.contains('#'));
    assert!(!s.contains('\t'));
}

#[test]
fn precision_knob() {
    let m = {
        let m = Model::untyped("p");
        variable!(m, x);
        objective!(m, Min, x * std::f64::consts::PI);
        constraint!(m, c0, x >= 0.0);
        m
    };
    let mut opts = WriteOptions::ascii_lean();
    opts.precision = Some(4);
    let s = to_nl_string_with(&m, &opts).expect("write");
    // Pi appears in the G segment as a coefficient. With 4 sig digits we
    // expect "3.142e0" via Rust's {:.3e} format.
    assert!(s.contains("3.142e0"), "expected 4-sig-digit pi in output, got:\n{s}");
}

#[test]
fn nonfinite_strings() {
    let m = {
        let m = Model::untyped("nf");
        variable!(m, f64::NEG_INFINITY <= x <= f64::INFINITY);
        objective!(m, Min, x);
        constraint!(m, c0, x >= 0.0);
        m
    };
    // Default strict mode passes because bounds use the `b 3` (free) line
    // rather than emitting NEG_INFINITY/INFINITY as numbers.
    let s = to_nl_string_with(&m, &WriteOptions::default()).expect("default");
    assert!(s.contains("\nb\n3\n"));
    // But if we deliberately bake an Inf into a constraint constant, default
    // mode errors. With `nonfinite_strings = true` it emits "Infinity".
    // Here we just sanity-check the option flag exists and is wired.
    let opts = WriteOptions { nonfinite_strings: true, ..Default::default() };
    let s2 = to_nl_string_with(&m, &opts).expect("nonfinite ok");
    assert_eq!(s, s2); // no NaN/Inf actually present, output unchanged
}

#[test]
fn nonfinite_constant_in_residual() {
    let m = Model::untyped("nf_res");
    variable!(m, x);
    objective!(m, Min, f64::INFINITY * x.sin());
    constraint!(m, c0, x >= 0.0);

    assert!(
        matches!(
            to_nl_string_with(&m, &WriteOptions::default()),
            Err(IoError::InvalidNumber { .. })
        ),
        "default strict mode must reject the non-finite constant"
    );

    let opts = WriteOptions { nonfinite_strings: true, ..Default::default() };
    let s = to_nl_string_with(&m, &opts).expect("nonfinite ok");
    assert!(s.contains("Infinity"), "expected Infinity constant in:\n{s}");
}

#[test]
fn rejects_semi_domains() {
    let m = Model::untyped("semic");
    variable!(m, 0.0 <= x <= 10.0, SemiCont(2.0));
    objective!(m, Min, x);
    let err = to_nl_string_with(&m, &WriteOptions::default()).unwrap_err();
    assert!(
        matches!(err, IoError::UnsupportedDomain(d) if d == "SemiContinuous"),
        "expected UnsupportedDomain(SemiContinuous), got {err:?}"
    );

    let m = Model::untyped("semii");
    variable!(m, 0.0 <= x <= 10.0, SemiInt(2.0));
    objective!(m, Min, x);
    let err = to_nl_string_with(&m, &WriteOptions::default()).unwrap_err();
    assert!(
        matches!(err, IoError::UnsupportedDomain(d) if d == "SemiInteger"),
        "expected UnsupportedDomain(SemiInteger), got {err:?}"
    );
}

#[test]
fn binary_header_marker() {
    let m = simple_lp();
    let mut buf = Vec::new();
    write_nl_with(&m, &mut buf, &WriteOptions::binary()).expect("binary");
    assert_eq!(&buf[..2], b"b3", "binary header must start with `b3`");
    // ASCII header line is still present (newline between line 1 and rest).
    assert!(buf.contains(&b'\n'));
}

#[test]
fn binary_ignores_comments() {
    // `comments` is ASCII-only. In binary mode it must be ignored, so
    // comments=true and comments=false produce byte-identical output.
    let m = simple_lp();
    let mut with_comments = Vec::new();
    write_nl_with(
        &m,
        &mut with_comments,
        &WriteOptions { format: NlFormat::Binary, comments: true, ..Default::default() },
    )
    .expect("binary");
    let mut without_comments = Vec::new();
    write_nl_with(&m, &mut without_comments, &WriteOptions::binary()).expect("binary");
    assert_eq!(with_comments, without_comments, "comments must not affect binary output");
}

#[test]
fn binary_to_string_errors() {
    // Binary output is not UTF-8, so the string helper refuses it instead of
    // panicking; binary callers must use the byte-sink `write_nl_with`.
    let m = simple_lp();
    let err = to_nl_string_with(&m, &WriteOptions::binary()).unwrap_err();
    assert!(matches!(err, IoError::BinaryToString));
}

#[test]
fn aux_files_sidecar() {
    let m = simple_lp();
    let dir = TempDir::new().expect("tempdir");
    let stub = dir.path().join("problem");
    let mut opts = WriteOptions::ascii_lean();
    opts.aux_files = true;
    write_nl_files(&m, &stub, &opts).expect("files");

    let row = std::fs::read_to_string(dir.path().join("problem.row")).expect("row");
    let col = std::fs::read_to_string(dir.path().join("problem.col")).expect("col");
    assert!(row.starts_with("c0\n"), "row file should list c0 first: {row}");
    assert!(row.contains("\nopt\n"), "row file should include objective name: {row}");
    assert_eq!(col, "x\ny\n");

    // Header should now carry nonzero max_name_len.
    let nl = std::fs::read_to_string(dir.path().join("problem.nl")).expect("nl");
    assert!(nl.contains("\n 2 1\n"), "header max-name-len: {nl}");
}

#[test]
fn files_larger_than_the_write_buffer_are_complete() {
    let m = Model::untyped("large");
    variable!(m, x[i in 0..2000] >= 0.0);
    constraint!(m, cap[i in 0..2000], 2.0 * x[i] <= 4.0);
    objective!(m, Min, sum!(x[i] for i in 0..2000));

    let dir = TempDir::new().expect("tempdir");
    let stub = dir.path().join("large");
    for mut opts in [WriteOptions::ascii_lean(), WriteOptions::binary()] {
        opts.aux_files = true;
        write_nl_files(&m, &stub, &opts).expect("files");

        let mut expected = Vec::new();
        write_nl_with(&m, &mut expected, &opts).expect("write");
        assert!(expected.len() > 16 * 1024);
        assert!(std::fs::read(stub.with_extension("nl")).expect("nl") == expected);

        let row = std::fs::read_to_string(stub.with_extension("row")).expect("row");
        assert_eq!(row.lines().count(), 2001);
        assert!(row.ends_with("cap[1999]\nlarge\n"));

        let col = std::fs::read_to_string(stub.with_extension("col")).expect("col");
        assert_eq!(col.lines().count(), 2000);
        assert!(col.ends_with("x[1999]\n"));
    }
}

#[test]
fn f_segment_hook() {
    let m = simple_lp();
    let mut opts = WriteOptions::ascii_lean();
    opts.functions.push(ImportedFunction {
        name: "myfunc".into(),
        allow_string_args: true,
        n_args: ArgumentCount::AtLeast(0),
    });
    for n_args in [ArgumentCount::AtLeast(2), ArgumentCount::Exact(2)] {
        let name = "other".into();
        opts.functions.push(ImportedFunction { name, allow_string_args: false, n_args });
    }

    let s = to_nl_string_with(&m, &opts).expect("write");
    assert!(s.contains("\nF0 1 -1 myfunc\nF1 0 -3 other\nF2 0 2 other\n"), "{s}");

    // Header line 6, slot 2 (functions) should reflect n_funcs = 3; slot 1
    // (linear network variables) stays 0.
    assert!(s.contains("\n 0 3 0 1\n"), "header n_funcs == 3: {s}");
}

#[cfg(unix)]
#[test]
fn replaced_files_keep_their_permissions() {
    use std::fs::{File, Permissions, set_permissions};
    use std::os::unix::fs::PermissionsExt;

    let m = simple_lp();
    let dir = TempDir::new().expect("tempdir");
    let stub = dir.path().join("model");
    let export = || {
        write_nl_files(&m, &stub, &WriteOptions { aux_files: true, ..WriteOptions::ascii() })
            .expect("files");
    };
    let mode = |path: &std::path::Path| {
        std::fs::metadata(path).expect("metadata").permissions().mode() & 0o777
    };
    let files = ["nl", "row", "col"].map(|extension| stub.with_extension(extension));

    export();
    let default = dir.path().join("default");
    File::create(&default).expect("create");
    for file in &files {
        assert_eq!(mode(file), mode(&default), "{}", file.display());
    }

    for existing in [0o600, 0o640, 0o666] {
        for file in &files {
            std::fs::write(file, "old").expect("write");
            set_permissions(file, Permissions::from_mode(existing)).expect("permissions");
        }

        export();
        for file in &files {
            assert_eq!(mode(file), existing, "{}", file.display());
            assert_ne!(std::fs::read(file).expect("read"), b"old", "{}", file.display());
        }
    }
}

#[test]
fn failed_exports_keep_the_existing_file() {
    let dir = TempDir::new().expect("tempdir");
    let stub = dir.path().join("model");
    let m = simple_lp();
    write_nl_files(&m, &stub, &WriteOptions::ascii()).expect("files");

    let nl = stub.with_extension("nl");
    let before = std::fs::read(&nl).expect("nl");

    let values = SuffixValues::Int(SuffixTarget::Problem(1));
    let suffixes = vec![suffix("two words", values)];
    let options = WriteOptions { suffixes, ..Default::default() };
    assert!(write_nl_files(&m, &stub, &options).is_err());

    let unsupported = Model::untyped("unsupported");
    variable!(unsupported, x);
    objective!(unsupported, Min, x.cbrt());
    assert!(write_nl_files(&unsupported, &stub, &WriteOptions::ascii()).is_err());

    assert!(std::fs::read(&nl).expect("nl") == before);
    assert_eq!(std::fs::read_dir(dir.path()).expect("dir").count(), 1);

    write_nl_files(&m, &stub, &WriteOptions::binary()).expect("files");
    assert!(std::fs::read(&nl).expect("nl").starts_with(b"b3"));
    assert_eq!(std::fs::read_dir(dir.path()).expect("dir").count(), 1);
}

fn suffix(name: &str, values: SuffixValues) -> SuffixData {
    SuffixData { name: name.into(), values }
}

fn binary(m: &Model, options: WriteOptions) -> Vec<u8> {
    let mut bytes = Vec::new();
    let options = WriteOptions { format: NlFormat::Binary, comments: false, ..options };
    write_nl_with(m, &mut bytes, &options).unwrap();
    bytes
}

/// The nonlinear variable and row come first in the file, so positions and IDs
/// differ.
fn reordered() -> Model {
    let m = Model::untyped("reordered");
    variable!(m, x >= 0.0);
    variable!(m, y >= 0.0);
    constraint!(m, linear, x + y >= 1.0);
    constraint!(m, curved, y.exp() <= 9.0);
    objective!(m, Min, x + y);
    m
}

#[test]
fn suffixes_and_duals_use_model_ids() {
    let m = reordered();
    let [x, y] = ["x", "y"].map(|name| m.variable_id(name).unwrap());
    let [linear, curved] = ["linear", "curved"].map(|name| m.constraint_id(name).unwrap());
    let options = WriteOptions {
        suffixes: vec![
            suffix("priority", SuffixValues::Int(SuffixTarget::Variables(vec![(x, 5), (y, 3)]))),
            suffix("scale", SuffixValues::Real(SuffixTarget::Constraints(vec![(linear, 0.5)]))),
            suffix("scale", SuffixValues::Int(SuffixTarget::Objective(7))),
            suffix("limit", SuffixValues::Real(SuffixTarget::Problem(2.5))),
            suffix("unused", SuffixValues::Int(SuffixTarget::Variables(Vec::new()))),
        ],
        dual_init: vec![(linear, 1.5), (curved, -2.0)],
        ..WriteOptions::ascii_lean()
    };

    let s = to_nl_string_with(&m, &options).unwrap();
    let suffixes =
        "S0 2 priority\n0 3\n1 5\nS5 1 scale\n1 0.5\nS2 1 scale\n0 7\nS7 1 limit\n0 2.5\n";
    assert!(s.contains(suffixes), "{s}");
    assert!(s.contains("d2\n0 -2\n1 1.5\n"), "{s}");
    assert!(!s.contains("unused"));

    let bytes = binary(&m, options);
    let int = [&b"priority"[..], &[0, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0, b'S']].concat();
    let real = [&b"scale"[..], &[1, 0, 0, 0], &0.5_f64.to_le_bytes(), b"S"].concat();
    for expected in [int, real] {
        assert!(bytes.windows(expected.len()).any(|window| window == expected));
    }

    for file in [s.as_bytes(), &bytes] {
        assert_eq!(read_nl(file).unwrap().resolved_variables().len(), 2);
    }
}

#[test]
fn options_that_do_not_fit_the_model_are_rejected() {
    let m = reordered();
    let x = m.variable_id("x").unwrap();
    let row = m.constraint_id("linear").unwrap();
    let with = |change: &dyn Fn(&mut WriteOptions)| {
        let mut options = WriteOptions::default();
        change(&mut options);
        match to_nl_string_with(&m, &options).unwrap_err() {
            IoError::InvalidNlOption { option, message } => (option, message),
            error => panic!("{error}"),
        }
    };
    let variables = |values| SuffixValues::Int(SuffixTarget::Variables(values));
    for (name, values, expected) in [
        ("a", variables(vec![(VarId(9), 1)]), "`a`: VarId(9) is not in the model"),
        ("a", variables(vec![(x, 1), (x, 2)]), "`a`: VarId(0) is listed twice"),
        ("a b", variables(vec![(x, 1)]), "`a b`: the name is empty or contains whitespace"),
    ] {
        let (option, message) = with(&|o| o.suffixes = vec![suffix(name, values.clone())]);
        assert_eq!((option, message.as_str()), ("suffixes", expected));
    }

    let twice = [
        suffix("a", variables(vec![(x, 1)])),
        suffix("a", SuffixValues::Real(SuffixTarget::Variables(vec![(x, 1.5)]))),
    ];
    let (option, message) = with(&|o| o.suffixes = twice.to_vec());
    let expected = "`a`: the name is used twice for the same target";
    assert_eq!((option, message.as_str()), ("suffixes", expected));

    let (option, message) = with(&|o| {
        let name = "f\n0".into();
        let n_args = ArgumentCount::Exact(1);
        o.functions = vec![ImportedFunction { name, allow_string_args: false, n_args }];
    });
    let expected = "`f\n0`: the name is empty or contains whitespace";
    assert_eq!((option, message.as_str()), ("functions", expected));

    let (option, message) = with(&|o| o.dual_init = vec![(row, 1.0), (row, 2.0)]);
    assert_eq!((option, message.as_str()), ("dual_init", "ConstraintId(0) is listed twice"));

    let (option, message) = with(&|o| o.complementarity = vec![(row, x), (row, x)]);
    assert_eq!(
        (option, message.as_str()),
        ("complementarity", "constraint `linear` is listed twice")
    );

    let curved = m.constraint_id("curved").unwrap();
    let (_, message) = with(&|o| o.complementarity = vec![(curved, x)]);
    let expected = "constraint `curved` cannot complement variable `x`, which has a lower bound \
                    only, so the constraint must be `body >= rhs`";
    assert_eq!(message, expected);

    let m = Model::untyped("feasibility");
    variable!(m, _x);
    objective!(m, Feasibility);
    let values = SuffixValues::Int(SuffixTarget::Objective(1));
    let options = WriteOptions { suffixes: vec![suffix("goal", values)], ..Default::default() };
    assert!(to_nl_string_with(&m, &options).is_err());
}

#[test]
fn complementarity_is_declared_in_the_header() {
    let m = Model::untyped("comp");
    variable!(m, at_zero >= 0.0);
    variable!(m, shifted >= 1.0);
    variable!(m, below <= 4.0);
    variable!(m, 0.0 <= both <= 2.0);
    variable!(m, free);
    let sum = at_zero + shifted + below + both + free;
    let unbounded = Interval { lower: f64::NEG_INFINITY, upper: f64::INFINITY };
    let rows = [
        m.add_constraint("low", (&sum + 1.0).ge(3.0)).row_id(),
        m.add_constraint("curved", (below.exp() + shifted).ge(5.0)).row_id(),
        m.add_constraint("high", (&sum).le(7.0)).row_id(),
        m.add_constraint("open", Constraint::new((&sum + 6.0).into_function(), unbounded)).row_id(),
        m.add_constraint("equal", (&sum).eq(8.0)).row_id(),
    ];
    objective!(m, Min, at_zero);
    let ids = ["at_zero", "shifted", "below", "both", "free"].map(|n| m.variable_id(n).unwrap());
    let options = WriteOptions {
        complementarity: rows.into_iter().zip(ids).collect(),
        ..WriteOptions::ascii_lean()
    };
    let s = to_nl_string_with(&m, &options).unwrap();
    assert_eq!(s.lines().nth(2), Some(" 1 0 3 1 1 2"), "{s}");
    assert!(s.contains("\nr\n5 1 3\n5 1 2\n5 2 1\n5 3 4\n4 8\n"), "{s}");

    for file in [s.as_bytes(), &binary(&m, options)] {
        let error = read_nl(file).unwrap_err();
        assert!(
            matches!(&error, IoError::UnsupportedNl { section, feature }
                if section == "r" && feature == "complementarity"),
            "{error}"
        );
    }
    assert!(s.contains("C0\no0\nn-5\no44\nv0\nC1\nn-2\nC2\nn-7\nC3\nn6\nC4\nn0\n"), "{s}");
}

#[test]
fn format_default_is_ascii() {
    assert_eq!(WriteOptions::default().format, NlFormat::Ascii);
}
