use oximo_core::prelude::*;
fn main(){let model=Model::untyped("raw bound");model.__var("x").ub(Bound::Parameter(ParamId(0))).build();}
