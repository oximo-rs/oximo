//! End-to-end checks of the human-readable model display built through the
//! macro API.

use oximo::prelude::*;

#[test]
fn model_display_matches_grammar() {
    let m = Model::untyped("diet");
    variable!(m, x >= 0.0);
    variable!(m, y >= 0.0);
    constraint!(m, c1, x + 2.0 * y <= 14.0);
    constraint!(m, c2, 3.0 * x - y >= 0.0);
    objective!(m, Min, 3.0 * x + 4.0 * y);

    let expected = "Model 'diet'\n\
                    minimize 3 x + 4 y\n\
                    s.t.\n\
                    \x20 c1: x + 2 y <= 14\n\
                    \x20 c2: 3 x - y >= 0\n\
                    vars\n\
                    \x20 x >= 0\n\
                    \x20 y >= 0\n";
    assert_eq!(m.to_string(), expected);
}

#[test]
fn display_covers_range_soc_and_domains() {
    let m = Model::untyped("mix");
    variable!(m, x >= 0.0);
    variable!(m, y, Bin);
    variable!(m, t >= 0.0);
    constraint!(m, band, 1.0 <= x + t <= 4.0);
    soc_constraint!(m, disk, [x, t] <= x + 1.0);
    objective!(m, Max, x + y);

    let out = m.to_string();
    assert!(out.contains("maximize x + y\n"), "{out}");
    assert!(out.contains("  band: 1 <= x + t <= 4\n"), "{out}");
    assert!(out.contains("  disk: ||x, t|| <= x + 1\n"), "{out}");
    assert!(out.contains("  0 <= y <= 1, binary\n"), "{out}");
}

#[test]
fn display_expr_and_constraint_adapters() {
    let m = Model::untyped("adapters");
    variable!(m, x);
    variable!(m, y);
    constraint!(m, c, x * y - y <= 3.0);
    let c = m.constraint_id("c").unwrap();
    assert_eq!(m.display_row(c).to_string(), "c: -y + x * y <= 3");
    assert_eq!(m.display_expr(2.0 * x - y).to_string(), "2 x - y");
}

#[test]
fn params_render_current_binding() {
    let m = Model::untyped("params");
    variable!(m, x >= 0.0);
    param!(m, price = 4.0);
    objective!(m, Min, price * x);

    let out = m.to_string();
    assert!(out.contains("minimize 4 x\n"), "{out}");
    assert!(out.contains("params\n  price = 4\n"), "{out}");

    m.set_param(price, 7.5).unwrap();
    let out = m.to_string();
    assert!(out.contains("minimize 7.5 x\n"), "{out}");
    assert!(out.contains("params\n  price = 7.5\n"), "{out}");
}

#[test]
fn long_expressions_are_cut_unless_alternate() {
    let m = Model::untyped("long");
    variable!(m, x[i in 0..2_000]);
    let e = x[0].sin();
    let mut nested = e;
    for _ in 0..60 {
        nested = (nested.clone() * nested + x[1]).sin();
    }

    let wide = (0..2_000).map(|i| 1.0 * x[i]).reduce(|a, b| a + b).unwrap();
    m.add_constraint("wide", wide.clone().le(1.0));
    m.add_constraint("nested", nested.clone().le(1.0));
    m.add_constraint("short", (x[0] * x[1]).le(1.0));
    constraint!(m, range, -1.0 <= wide.clone() <= 1.0);
    m.add_soc_constraint("cone", [wide.clone()], 1.0 * x[0]);
    objective!(m, Min, nested);

    let out = m.to_string();
    let expression_lines = out.lines().take_while(|line| *line != "vars");
    for line in expression_lines {
        assert!(line.len() < 9_000, "{}", line.len());
        assert_eq!(line.matches('(').count(), line.matches(')').count());
    }

    assert_eq!(out.matches("...").count(), 5, "every long expression is cut once");
    assert!(out.contains(" + ... <= 1\n"), "{out}");
    assert!(out.contains("  short: x[0] * x[1] <= 1\n"), "{out}");
    assert!(out.contains("  range: -1 <= x[0] + x[1]"), "{out}");

    let affine = Model::untyped("affine");
    variable!(affine, y[i in 0..2_000]);
    let wide = (0..2_000).map(|i| 1.0 * y[i]).reduce(|a, b| a + b).unwrap();
    affine.add_constraint("row", wide.clone().le(1.0));
    let trigger = affine.constraint_id("row").unwrap();
    objective!(affine, Min, wide);

    let full = format!("{affine:#}");
    assert!(!full.contains("..."), "{full}");
    assert_eq!(full.matches(" + y[1999]").count(), 2);
    assert!(affine.to_string().contains("..."));
    assert!(format!("{:#}", affine.display_row(trigger)).ends_with(" + y[1999] <= 1"));
    assert!(format!("{:#}", affine.display_objective()).ends_with(" + y[1999]"));
}

#[test]
fn alternate_form_reaches_cones_and_semantic_constraints() {
    let m = Model::untyped("cones");
    variable!(m, x[i in 0..2_000]);
    let wide = || (0..2_000).map(|i| 1.0 * x[i]).reduce(|a, b| a + b).unwrap();
    let row = m.add_constraint("row", wide().le(1.0));
    let soc = m.add_rotated_soc_constraint("soc", [wide()], wide(), wide() + 1.0);
    psd_constraint!(m, psd, SymmetricMatrix::from_upper_triangle(1, [wide()]));
    objective!(m, Min, x[0]);

    let last = " + x[1999]";
    let texts = [
        (
            format!("{}", m.display_constraint(row).unwrap()),
            format!("{:#}", m.display_constraint(row).unwrap()),
            1,
        ),
        (
            format!("{}", m.display_constraint(soc).unwrap()),
            format!("{:#}", m.display_constraint(soc).unwrap()),
            5,
        ),
        (m.to_string(), format!("{m:#}"), 7),
    ];
    for (cut, full, count) in texts {
        assert_eq!((cut.matches("...").count(), cut.matches(last).count()), (count, 0));
        assert_eq!((full.matches("...").count(), full.matches(last).count()), (0, count));
    }
}
