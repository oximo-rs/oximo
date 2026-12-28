//! Checks `docs/support-matrix.md` against every backend's `profile!`.
//!
//! After changing a profile, regenerate the file with `OXIMO_UPDATE_SUPPORT_MATRIX=1`:
//!
//! ```text
//! OXIMO_UPDATE_SUPPORT_MATRIX=1 cargo test -p oximo --test support_matrix \
//!     --features highs,clarabel,scip,gurobi,mosek,baron,pounce,gams
//! ```

use std::borrow::Cow;
use std::fmt::Write as _;

use oximo::core::SemanticType;
use oximo::core::target::{RouteKind, vocabulary};
use oximo::solver::{ExpressionOperator, PairSignature, SolverProfile};
use oximo::solvers::{Baron, Clarabel, Gams, Gurobi, Highs, Mosek, Pounce, Scip};

#[test]
#[cfg_attr(
    feature = "clarabel-sdp",
    ignore = "`clarabel-sdp` adds a PSD row the committed matrix leaves out"
)]
fn support_matrix_is_current() {
    let rendered = render(&[
        Highs::static_profile(),
        Clarabel::static_profile(),
        Scip::static_profile(),
        Gurobi::static_profile(),
        Mosek::static_profile(),
        Baron::static_profile(),
        Pounce::static_profile(),
        Gams::static_profile(),
    ]);
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/docs/support-matrix.md");
    if std::env::var_os("OXIMO_UPDATE_SUPPORT_MATRIX").is_some() {
        std::fs::write(path, rendered).expect("write docs/support-matrix.md");
        return;
    }
    let committed =
        std::fs::read_to_string(path).expect("read docs/support-matrix.md").replace("\r\n", "\n");
    assert!(
        committed == rendered,
        "docs/support-matrix.md is out of date; rerun this test with OXIMO_UPDATE_SUPPORT_MATRIX=1 to regenerate it"
    );
}

#[test]
fn gdp_backends_support_every_set_of_a_row_class() {
    use oximo::core::{
        Affine, Binary, EqualTo, GreaterThan, Interval, LessThan, Nonlinear, Quadratic,
        ScalarFunctionData, SingleVariable,
    };

    let sets = [
        SemanticType::of::<LessThan>(),
        SemanticType::of::<GreaterThan>(),
        SemanticType::of::<EqualTo>(),
        SemanticType::of::<Interval>(),
    ];
    for profile in [
        Highs::static_profile(),
        Clarabel::static_profile(),
        Scip::static_profile(),
        Gurobi::static_profile(),
        Mosek::static_profile(),
        Baron::static_profile(),
        Pounce::static_profile(),
        Gams::static_profile(),
    ] {
        if !profile.declares::<SingleVariable, Binary>() {
            continue;
        }

        let supported = [
            SemanticType::of::<ScalarFunctionData<Affine>>(),
            SemanticType::of::<ScalarFunctionData<Quadratic>>(),
            SemanticType::of::<ScalarFunctionData<Nonlinear>>(),
        ]
        .map(|function| {
            let direct =
                sets.map(|set| oximo::solver::retarget::supports_directly(profile, function, set));
            assert!(
                direct == [true; 4] || direct == [false; 4],
                "{}: `{}` is supported in only some sets",
                profile.name,
                display_name(function)
            );
            direct[0]
        });

        let [affine, quadratic, nonlinear] = supported;
        assert!(affine, "{}", profile.name);
        assert!(quadratic || !nonlinear, "{}", profile.name);
    }
}

/// A pair-by-backend table.
fn render(profiles: &[&SolverProfile]) -> String {
    let mut rows: Vec<(SemanticType, SemanticType)> = Vec::new();
    for profile in profiles {
        for entry in profile.entries() {
            let pair = (entry.function(), entry.set());
            if !rows.contains(&pair) {
                rows.push(pair);
            }
        }
    }
    rows.sort_by_cached_key(|(function, set)| (rank(*function), rank(*set)));

    let header: Vec<String> = ["Function".to_owned(), "Set".to_owned()]
        .into_iter()
        .chain(profiles.iter().map(|profile| profile.name.to_string()))
        .collect();
    let body: Vec<Vec<String>> =
        rows.iter()
            .map(|(function, set)| {
                let pair = PairSignature { function: *function, set: *set };
                [format!("`{}`", display_name(*function)), format!("`{}`", display_name(*set))]
                    .into_iter()
                    .chain(profiles.iter().map(|profile| {
                        profile.route(pair).map_or_else(|| "-".to_owned(), route_cell)
                    }))
                    .collect()
            })
            .collect();

    let mut out = String::new();
    write_table(&mut out, &header, &body);

    out.push_str("\n### Operators and combination rules\n");
    for profile in profiles {
        let supported: Vec<_> = profile.operators().collect();
        let excluded: Vec<String> = ExpressionOperator::ALL
            .iter()
            .filter(|operator| !supported.contains(operator))
            .map(|operator| format!("`{operator}`"))
            .collect();
        let operators = if excluded.is_empty() {
            "all operators".to_owned()
        } else {
            format!("all operators except {}", excluded.join(", "))
        };
        let _ = write!(out, "\n- **{}**: {operators}.", profile.name);
        for rule in profile.rules() {
            let _ = write!(out, " Rejects: {}.", rule.reason.trim_end_matches('.'));
        }
    }
    out.push('\n');
    out
}

fn write_table(out: &mut String, header: &[String], body: &[Vec<String>]) {
    let width = |cell: &String| cell.chars().count();
    let mut widths: Vec<usize> = header.iter().map(width).collect();
    for row in body {
        for (column, cell) in row.iter().enumerate() {
            widths[column] = widths[column].max(width(cell));
        }
    }

    for column in &mut widths {
        *column = (*column).max(3);
    }

    let mut line = |cells: &mut dyn Iterator<Item = String>| {
        out.push('|');
        for (cell, column) in cells.zip(&widths) {
            let pad = column - cell.chars().count();
            let _ = write!(out, " {cell}{} |", " ".repeat(pad));
        }
        out.push('\n');
    };
    line(&mut header.iter().cloned());
    line(&mut widths.iter().map(|column| "-".repeat(*column)));
    for row in body {
        line(&mut row.iter().cloned());
    }
}

fn route_cell(route: RouteKind) -> String {
    match route {
        RouteKind::Native => "native".into(),
        RouteKind::NativeIf(condition) => format!("native if `{}`", condition.name),
        RouteKind::After(reformulation) => format!("after `{}`", reformulation.name),
        RouteKind::NativeIfElse(condition, reformulation) => {
            format!("native if `{}`, otherwise after `{}`", condition.name, reformulation.name)
        }
        RouteKind::Deferred => "when solving".into(),
    }
}

/// Documentation position, then the displayed name.
fn rank(ty: SemanticType) -> (usize, Cow<'static, str>) {
    let position = vocabulary::lookup(ty).map_or(usize::MAX, |(rank, _)| rank);
    (position, display_name(ty))
}

/// The vocabulary name of a built-in function or set.
fn display_name(ty: SemanticType) -> Cow<'static, str> {
    vocabulary::short_name(ty).map_or_else(|| short_type_name(ty.name()).into(), Cow::Borrowed)
}

fn short_type_name(name: &str) -> String {
    let mut short = String::with_capacity(name.len());
    let mut segment = String::new();
    for ch in name.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == ':' {
            segment.push(ch);
        } else {
            short.push_str(segment.rsplit("::").next().unwrap_or(&segment));
            segment.clear();
            short.push(ch);
        }
    }

    short.push_str(segment.rsplit("::").next().unwrap_or(&segment));
    short
}
