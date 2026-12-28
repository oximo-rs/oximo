use oximo_expr::Expr;

use crate::set::{FromIndexKey, Set};

/// Domain over which the `sum!` macro iterates. Lets a single sum accept either
/// a [`Set`] (with typed key decoding via [`FromIndexKey`]) or a borrowed slice
/// of `Copy` keys, without intermediate conversions.
///
/// Returns an iterator (rather than taking a callback) so the trait method
/// monomorphizes through to the loop body in [`__sum_over`], allowing inlining
/// in hot sums. Implementations are typically one line.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a valid index domain over key type `{K}`",
    label = "the domain's keys are not `{K}`",
    note = "the loop/closure binding type must match the domain's keys",
    note = "for a `Set<T>` write `for x in set` (the key type is inferred) or annotate `for x: T in set`. Integer ranges yield `usize`/`i64`/`i32`. A slice/`Vec`/array yields its element type"
)]
pub trait SumDomain<K> {
    fn keys(&self) -> impl Iterator<Item = K> + '_;
}

// A typed set yields exactly its own key type.
// The single `SumDomain` impl for `Set<K>`, so `sum!`/`constraint!`
// can infer the closure parameter without an annotation
// (the erased `Set` defaulted to `Set<IndexKey>`).
impl<K: FromIndexKey> SumDomain<K> for Set<K> {
    fn keys(&self) -> impl Iterator<Item = K> + '_ {
        self.iter_ref().map(K::from_key_ref)
    }
}

impl<K: Copy> SumDomain<K> for [K] {
    fn keys(&self) -> impl Iterator<Item = K> + '_ {
        self.iter().copied()
    }
}

impl<K: Copy> SumDomain<K> for Vec<K> {
    fn keys(&self) -> impl Iterator<Item = K> + '_ {
        self.iter().copied()
    }
}

impl<K: Copy, const N: usize> SumDomain<K> for [K; N] {
    fn keys(&self) -> impl Iterator<Item = K> + '_ {
        self.iter().copied()
    }
}

// Forward through a reference, so a domain that is itself a reference (e.g. a
// `&Set` function parameter passed to `sum!`/`constraint!`) is accepted.
impl<K, D: SumDomain<K> + ?Sized> SumDomain<K> for &D {
    fn keys(&self) -> impl Iterator<Item = K> + '_ {
        (**self).keys()
    }
}

// Integer ranges as sum domains. Iteration is lazy, so `sum!(x[i] for i in 0..n)`
// allocates nothing. Provided for the common integer types the `sum!`/`constraint!`
// macros default to.
impl SumDomain<usize> for std::ops::Range<usize> {
    fn keys(&self) -> impl Iterator<Item = usize> + '_ {
        self.clone()
    }
}

impl SumDomain<i64> for std::ops::Range<i64> {
    fn keys(&self) -> impl Iterator<Item = i64> + '_ {
        self.clone()
    }
}

impl SumDomain<i32> for std::ops::Range<i32> {
    fn keys(&self) -> impl Iterator<Item = i32> + '_ {
        self.clone()
    }
}

/// Sum an expression over every element of a domain.
///
/// Reads as the mathematical `sum_{k in domain} f(k)`. The closure parameter is
/// either decoded from the domain's [`crate::set::IndexKey`] via [`FromIndexKey`] (when
/// the domain is a [`Set`]) or yielded directly (when the domain is a slice
/// of `Copy` keys).
///
/// # Panics
/// Panics if `domain` is empty, because there is no generated expression from
/// which to recover an arena. Use the anchored macro form
/// `sum!(model, body for key in domain)` when the domain may be empty.
/// Macro-facing entry point backing the `sum!` macro. Not part of the stable
/// public API.
#[doc(hidden)]
pub fn __sum_over<'a, E: oximo_expr::sum_support::SumTerm<'a>, K, D, F>(
    domain: &D,
    f: F,
) -> Expr<'a, E::Degree>
where
    D: SumDomain<K> + ?Sized,
    F: FnMut(K) -> E,
{
    E::sum_terms(domain.keys().map(f), None).expect("sum_over on empty domain")
}

#[cfg(test)]
mod tests {
    use oximo_expr::extract_linear;
    use smol_str::SmolStr;

    use super::*;

    #[test]
    fn sum_over_finishes_callbacks_before_rejecting_foreign_arena() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let model = crate::Model::untyped("local");
        let other = crate::Model::untyped("foreign");
        let x = model.__untyped_var("x").build();
        let y = other.__untyped_var("y").build();
        let mut visited = Vec::new();
        let before = model.arena().len();
        let result = catch_unwind(AssertUnwindSafe(|| {
            __sum_over(&(0..4_usize), |i| {
                visited.push(i);
                if i == 1 { y } else { x }
            })
        }));
        assert!(result.is_err());
        assert_eq!(visited, [0, 1, 2, 3]);
        assert_eq!(model.arena().len(), before);
    }

    #[test]
    fn sum_over_keeps_child_order_for_inline_and_spilled_sums() {
        let model = crate::Model::untyped("sum_order");
        let keys = Set::range(0..8_usize);
        let x = model.__untyped_indexed_var("x", &keys).build();
        for count in [1_usize, 4, 8] {
            let total = __sum_over(&(0..count), |i| x[count - i - 1]);
            let arena = model.arena();
            if count == 1 {
                assert_eq!(total.id(), x[0_usize].id());
            } else {
                let oximo_expr::ExprNode::Add(children) = arena.get(total.id()) else {
                    panic!("sum must keep its flat Add representation");
                };
                assert_eq!(
                    children.as_slice(),
                    &(0..count).rev().map(|i| x[i].id()).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn sum_over_scalar_set() {
        let m = crate::Model::untyped("scalar");
        let items = Set::range(0..4);
        let x = m.__untyped_indexed_var("x", &items).lb(0.0).build();

        let total = __sum_over(&items, |i: usize| x[i]);
        let arena = m.arena();
        let terms = extract_linear(&arena, total.id()).expect("linear");
        assert_eq!(terms.coeffs.len(), 4);
        assert!(terms.coeffs.iter().all(|(_, c)| (c - 1.0).abs() < f64::EPSILON));
    }

    #[test]
    fn sum_over_tuple_set() {
        let m = crate::Model::untyped("tuple");
        let plants = Set::strings(["seattle", "san-diego"]);
        let markets = Set::strings(["nyc", "chicago", "topeka"]);
        let routes = &plants * &markets;
        let x = m.__untyped_indexed_var("x", &routes).lb(0.0).build();

        let total = __sum_over(&routes, |(p, q): (SmolStr, SmolStr)| x[(p, q)]);
        let arena = m.arena();
        let terms = extract_linear(&arena, total.id()).expect("linear");
        assert_eq!(terms.coeffs.len(), 6);
    }

    #[test]
    fn nested_sum_over_double_sum() {
        let m = crate::Model::untyped("nested");
        let plants = Set::strings(["a", "b"]);
        let markets = Set::strings(["x", "y", "z"]);
        let routes = &plants * &markets;
        let x = m.__untyped_indexed_var("x", &routes).lb(0.0).build();

        let total = __sum_over(&plants, |p: SmolStr| __sum_over(&markets, |q: SmolStr| x[(&p, q)]));
        let arena = m.arena();
        let terms = extract_linear(&arena, total.id()).expect("linear");
        assert_eq!(terms.coeffs.len(), 6);
    }

    #[test]
    fn sum_over_passes_typed_usize_key() {
        let m = crate::Model::untyped("usizekey");
        let items = Set::range(0..3);
        let x = m.__untyped_indexed_var("x", &items).lb(0.0).build();

        let total = __sum_over(&items, |i: usize| x[i]);
        let arena = m.arena();
        let terms = extract_linear(&arena, total.id()).expect("linear");
        assert_eq!(terms.coeffs.len(), 3);
    }

    #[test]
    fn sum_over_slice_of_usize() {
        let m = crate::Model::untyped("slice");
        let items = Set::range(0..5);
        let x = m.__untyped_indexed_var("x", &items).lb(0.0).build();

        let picked: &[usize] = &[0, 2, 4];
        let total = __sum_over(picked, |i: usize| x[i]);
        let arena = m.arena();
        let terms = extract_linear(&arena, total.id()).expect("linear");
        assert_eq!(terms.coeffs.len(), 3);
    }

    #[test]
    fn sum_over_vec_of_usize() {
        let m = crate::Model::untyped("vec");
        let items = Set::range(0..5);
        let x = m.__untyped_indexed_var("x", &items).lb(0.0).build();

        let picked: Vec<usize> = vec![1, 3];
        let total = __sum_over(&picked, |i: usize| x[i]);
        let arena = m.arena();
        let terms = extract_linear(&arena, total.id()).expect("linear");
        assert_eq!(terms.coeffs.len(), 2);
    }

    #[test]
    fn sum_over_array_of_usize() {
        let m = crate::Model::untyped("array");
        let items = Set::range(0..5);
        let x = m.__untyped_indexed_var("x", &items).lb(0.0).build();

        let picked: [usize; 4] = [0, 1, 2, 3];
        let total = __sum_over(&picked, |i: usize| x[i]);
        let arena = m.arena();
        let terms = extract_linear(&arena, total.id()).expect("linear");
        assert_eq!(terms.coeffs.len(), 4);
    }

    #[test]
    #[should_panic(expected = "sum_over on empty domain")]
    fn sum_over_empty_set_panics() {
        let m = crate::Model::untyped("empty");
        let empty = Set::range(0..0);
        let _x = m.__untyped_indexed_var("x", &Set::range(0..1)).lb(0.0).build();
        let _: Expr = __sum_over(&empty, |_: usize| -> Expr { panic!("closure should not run") });
    }

    #[test]
    #[should_panic(expected = "sum_over on empty domain")]
    fn sum_over_empty_slice_panics() {
        let m = crate::Model::untyped("empty_slice");
        let _x = m.__untyped_indexed_var("x", &Set::range(0..1)).lb(0.0).build();
        let empty: &[usize] = &[];
        let _: Expr = __sum_over(empty, |_: usize| -> Expr { panic!("closure should not run") });
    }
}
