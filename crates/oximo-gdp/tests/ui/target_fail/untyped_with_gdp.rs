use oximo_gdp::prelude::*;

fn main() {
    let model = Model::untyped("gdp");
    let _ = model.with_gdp(BigM::default());
}
