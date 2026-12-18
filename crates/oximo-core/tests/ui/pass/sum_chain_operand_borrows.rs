use oximo_core::prelude::*;

// `(x * x + &offsets[0]) + { offsets.clear(); x }` ends the borrow of
// `offsets[0]` in the first addition, before `clear()` runs.
fn main() {
    let m = Model::untyped("sum chain operand borrows");
    variable!(m, x);
    let mut offsets = vec![1.0 * x];
    let _ = sum!(m, x * x + &offsets[0] + { offsets.clear(); x } for _i in 0..1);
    assert!(offsets.is_empty());
}
