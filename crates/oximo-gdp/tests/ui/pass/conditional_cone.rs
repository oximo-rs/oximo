use oximo_gdp::prelude::*;

fn main() {
    let m = Model::untyped("conditional cone");
    variable!(m, x);
    variable!(m, t);
    variable!(m, y[i in 0..2]);
    disjunct!(m, branch, |d| {
        soc_constraint!(d, [x] <= t);
        soc_constraint!(d, named, [x, x + 1.0] in soc(t));
        soc_constraint!(d, rotated, [x] in rotated(t, 2.0));
        soc_constraint!(d, family[i in 0..2], [y[i]] <= t);
    });

    let gdp = m.gdp();
    let names: Vec<_> = gdp.soc_constraints.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        ["branch::_soc0", "branch::named", "branch::rotated", "branch::family[0]", "branch::family[1]"]
    );
    assert_eq!(gdp.soc_constraints[2].kind, SocKind::Rotated);
    assert_eq!(m.num_soc_constraints(), 0);
}
