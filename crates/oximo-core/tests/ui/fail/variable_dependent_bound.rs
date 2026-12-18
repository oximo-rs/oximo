use oximo_core::prelude::*;
fn main(){let model=Model::untyped("variable bound");variable!(model,y);variable!(model,x<=y);}
