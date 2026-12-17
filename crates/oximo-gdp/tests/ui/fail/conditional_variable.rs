use oximo_gdp::prelude::*;
fn main() {
    let m=Model::untyped("conditional variable");
    disjunct!(m,branch,|d| {variable!(d,x);});
}
