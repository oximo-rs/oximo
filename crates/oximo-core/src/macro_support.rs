//! Runtime support items the `oximo-macros` procedural macros expand into.
//!
//! This module is NOT part of the stable public API. It exists so that the
//! `variable!`/`constraint!`/`objective!`/`sum!`/`param!` macros have a
//! fully-qualified path (`<crate>::__macro_support::...`) to reference
//! regardless of how the user brought the macros into scope. Items here
//! are re-exports of the real modeling surface plus a couple of helpers.

pub use crate::constraint::Relate;
pub use crate::domain::Domain;
pub use crate::function_set::{RotatedHead, SocHeadInput, Sos1, Sos2};
#[cfg(feature = "gdp")]
pub use crate::gdp::DisjunctionKind;
pub use crate::set::{FromIndexKey, FromIndexKeyRef, IndexKeyRef, KeyCat, Set};
pub use crate::sum::__sum_over as sum_over;
pub use crate::sum::SumDomain;
pub use oximo_expr::ExtremaBuilder;
pub use oximo_expr::sum_support::{
    ProductOperand, ProductResult, ProductValue, SumCollector, SumPartsDispatch, SumProduct,
    SumTerm, evaluate_sum_term, finish_product, parts_tag, parts_tag_of, parts_type,
    product_left_tag, product_right_type, product_tag,
};

/// Own the index key through the callback, then convert its returned input.
pub fn evaluate_sum_callback<'a, K, E: SumTerm<'a>>(
    key: K,
    callback: impl FnOnce(K) -> E,
) -> E::Evaluated {
    evaluate_sum_term(callback(key))
}

/// Sum over a domain while retaining a model-owned additive identity for an
/// empty domain. This is the implementation behind the anchored
/// `sum!(model, body for ...)` form.
#[must_use]
pub fn sum_over_in<'a, E: SumTerm<'a>, K, D, F>(
    arena: &'a oximo_expr::ExprArenaCell,
    domain: &D,
    f: F,
) -> oximo_expr::Expr<'a, E::Degree>
where
    D: SumDomain<K> + ?Sized,
    F: FnMut(K) -> E,
{
    E::sum_terms(domain.keys().map(f), Some(arena)).expect("anchored sum has an identity")
}

/// Combine collected `sum!` terms. Ordinary inputs retain flat sum construction;
/// weighted inputs use affine accumulation.
#[must_use]
pub fn sum_terms<'a, E: SumTerm<'a>>(terms: Vec<E>) -> oximo_expr::Expr<'a, E::Degree> {
    E::sum_terms(terms.into_iter(), None).expect("Expr::sum on empty iterator")
}

/// Combine collected terms, returning a model-owned zero when the collection
/// is empty. This is used by the filtered anchored `sum!` form.
#[must_use]
pub fn sum_terms_in<'a, E: SumTerm<'a>>(
    arena: &'a oximo_expr::ExprArenaCell,
    terms: Vec<E>,
) -> oximo_expr::Expr<'a, E::Degree> {
    E::sum_terms(terms.into_iter(), Some(arena)).expect("anchored sum has an identity")
}

/// Filter a [`Set`] by a typed predicate over its decoded keys. Backs the
/// filtered family form `name[i in dom if cond]` of `variable!`/`constraint!`.
pub fn filter_keys<K, F>(set: &Set<K>, pred: F) -> Set<K>
where
    K: FromIndexKey,
    F: FnMut(K) -> bool,
{
    set.filter_typed(pred)
}

/// Owned variant of [`filter_keys`].
///
/// Moves the set so tuple/string payloads are not cloned
/// per element. Used by the `variable!`/`constraint!`/`set!`
/// macros when the domain is a temporary (e.g. a `product`).
pub fn filter_keys_owned<K, F>(set: Set<K>, pred: F) -> Set<K>
where
    K: FromIndexKey,
    F: FnMut(K) -> bool,
{
    set.into_filter_typed(pred)
}

/// Typed key iterator over a sum/constraint domain. Backs the filtered form of
/// the `sum!` macro (`sum!(.. for i in dom if cond)`), which iterates and skips
/// non-matching keys rather than summing zero terms.
pub fn keys_of<K, D: SumDomain<K> + ?Sized>(d: &D) -> impl Iterator<Item = K> + '_ {
    d.keys()
}

use num_traits::PrimInt;

/// Conversion into an owned [`Set`], used by the `variable!`/`constraint!`
/// macros to turn an index domain (`i in 0..n`, `i in some_set`) into the
/// [`Set`] the indexed `variable!` form expects. The associated `Key` is
/// the type the domain's keys decode to, so the macro can infer the closure
/// parameter type. Integer ranges decode to `usize`. The macro always passes
/// the domain by reference; the blanket impl for `&S` forwards through, so a
/// domain that is itself a `&Set` (e.g. a function parameter) also works.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a valid index domain for a `variable!`/`constraint!` family",
    label = "not an index domain",
    note = "use a `Set`, an integer range `a..b` / `a..=b`, or a reference to one"
)]
pub trait IntoSet {
    type Key;
    fn into_set(self) -> Set<Self::Key>;
}

impl<K> IntoSet for Set<K> {
    type Key = K;
    fn into_set(self) -> Set<K> {
        self
    }
}

impl<T: PrimInt> IntoSet for std::ops::Range<T> {
    type Key = usize;
    fn into_set(self) -> Set<usize> {
        Set::range(self)
    }
}

impl<T: PrimInt> IntoSet for std::ops::RangeInclusive<T> {
    type Key = usize;
    fn into_set(self) -> Set<usize> {
        let start = self.start().to_i64().expect("range start out of i64 range");
        let end = self.end().to_i64().expect("range end out of i64 range");
        Set::dense_i64(start, end.checked_add(1).expect("inclusive range end overflows i64"))
    }
}

impl<S: IntoSet + Clone> IntoSet for &S {
    type Key = S::Key;
    fn into_set(self) -> Set<S::Key> {
        (*self).clone().into_set()
    }
}

/// Normalize a macro index domain into an owned [`Set`], preserving its key type.
pub fn as_set<S: IntoSet>(s: S) -> Set<S::Key> {
    s.into_set()
}

/// Cartesian product of two index domains, composing their key types. Used by
/// the `variable!`/`constraint!` macros to combine multiple `pat in domain`
/// clauses.
#[must_use]
pub fn product<A, B>(a: &Set<A>, b: &Set<B>) -> Set<<A as KeyCat<B>>::Out>
where
    A: KeyCat<B>,
{
    Set::product(a, b)
}

pub use crate::function_set::IntoAffineFunction;
