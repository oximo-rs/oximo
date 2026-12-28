use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::ops::Mul;
use std::sync::{Arc, OnceLock};

use hashbrown::HashTable;
use hashbrown::hash_table::Entry;
use num_traits::PrimInt;
use rayon::prelude::*;
use rustc_hash::FxHasher;
use smallvec::SmallVec;
use smol_str::SmolStr;

// Note: I used `Box<[IndexKey]>` over:
//   - `Vec<IndexKey>`: saves one word
//     (no capacity field) since tuples are never mutated after construction.
//
//   - `SmallVec<[IndexKey; N]>` is rejected by the compiler: recursive size
//      cycle

/// Heap-allocated tuple key payload. Immutable after construction.
pub type IndexTuple = Box<[IndexKey]>;

/// Runtime representation of a [`Set`]. The key type is tracked only at the type
/// level (via [`Set`]'s phantom parameter), so the stored representation is
/// identical for every `K` and carries no per-key type information.
#[derive(Clone, Debug)]
enum SetRepr {
    Range(Vec<i64>),
    Strings(Vec<SmolStr>),
    Tuples(Vec<IndexTuple>),
}

impl SetRepr {
    fn len(&self) -> usize {
        match self {
            Self::Range(v) => v.len(),
            Self::Strings(v) => v.len(),
            Self::Tuples(v) => v.len(),
        }
    }
}

/// A single contiguous integer axis of a dense index grid.
/// Carried by [`Set`] (see its internal `axes`) so an [`crate::IndexedVar`]
/// built over a range can store its scalars densely and map
/// a key to a flat offset without hashing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Axis {
    pub start: i64,
    pub len: usize,
}

/// A finite, ordered index set, parameterized by the type `K` its keys decode to.
///
/// `K` is a phantom marker: the runtime representation is the same erased
/// payload regardless of `K`, so carrying the key type costs nothing at runtime.
/// It exists so the `variable!`/`constraint!`/`sum!` macros can infer the
/// closure parameter type from the set instead of requiring an annotation.
///
/// Supports integer ranges (`K = usize`), string lists (`K = String`), and
/// arbitrary tuple lists (built via [`Set::product`] / the `&a * &b` operator.
///
/// `axes` is `Some` exactly when the set is a dense integer grid
/// and records the per-axis extents.
/// It is `None` for empty sets, string sets, integer sets with gaps,
/// duplicates, or out-of-order keys, and filtered tuple sets.
pub struct Set<K = IndexKey> {
    data: Arc<SetData>,
    _k: PhantomData<fn() -> K>,
}

/// Shared payload of a [`Set`].
pub(crate) struct SetData {
    repr: SetRepr,
    axes: Option<Box<[Axis]>>,
    known_distinct: bool,
    lookup: OnceLock<Lookup>,
    operands: Option<[Operand; 2]>,
}

/// One side of an unfiltered product.
struct Operand {
    set: Arc<SetData>,
    arity: usize,
}

// Manual `Clone`/`Debug` so they hold for every `K`
impl<K> Clone for Set<K> {
    fn clone(&self) -> Self {
        Self { data: Arc::clone(&self.data), _k: PhantomData }
    }
}

impl<K> std::fmt::Debug for Set<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.data.repr, f)
    }
}

impl<K> Set<K> {
    fn from_data(repr: SetRepr, axes: Option<Box<[Axis]>>, known_distinct: bool) -> Self {
        debug_assert!(
            axes.as_ref().is_none_or(|a| a.iter().map(|a| a.len).product::<usize>() == repr.len()),
            "grid axes do not match the set's key count"
        );

        let data = SetData { repr, axes, known_distinct, lookup: OnceLock::new(), operands: None };
        Self { data: Arc::new(data), _k: PhantomData }
    }

    /// Wrap a string or tuple payload (no grid axes).
    fn from_repr(repr: SetRepr, known_distinct: bool) -> Self {
        debug_assert!(!matches!(repr, SetRepr::Range(_)), "integer sets go through `from_vals`");
        Self::from_data(repr, None, known_distinct)
    }

    /// Per-axis extents when this set is a dense integer grid (a range or a
    /// product of ranges), else `None`. When present, keys map to positions
    /// arithmetically.
    pub(crate) fn axes(&self) -> Option<&[Axis]> {
        self.data.axes.as_deref()
    }

    /// The shared payload indexed families keep for key iteration and lookup.
    pub(crate) fn data(&self) -> &Arc<SetData> {
        &self.data
    }

    /// Iterate the keys in order as borrowed [`IndexKeyRef`]s.
    /// Decode one with [`FromIndexKey::from_key_ref`] or [`IndexKeyRef::into_owned`].
    pub fn iter_ref(
        &self,
    ) -> impl ExactSizeIterator<Item = IndexKeyRef<'_>> + DoubleEndedIterator + '_ {
        self.data.key_refs()
    }

    /// Build a tuple set directly from an iterator of keys.
    pub fn tuples<I, T>(iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<IndexTuple>,
    {
        Self::from_repr(SetRepr::Tuples(iter.into_iter().map(Into::into).collect()), false)
    }

    /// Filter keys with a predicate. Preserves the original variant where
    /// possible.
    #[must_use]
    pub fn filter<F>(&self, mut f: F) -> Self
    where
        F: FnMut(&IndexKey) -> bool,
    {
        let trusted_ascending = self.is_dense_run();
        let distinct = self.data.distinct_without_lookup();
        let repr = match &self.data.repr {
            SetRepr::Range(v) => {
                return Self::from_vals(
                    v.iter().copied().filter(|i| f(&IndexKey::Int(*i))).collect(),
                    trusted_ascending,
                    distinct,
                );
            }
            SetRepr::Strings(v) => SetRepr::Strings(
                v.iter()
                    .filter_map(|s| {
                        let key = IndexKey::Str(s.clone());
                        if f(&key) {
                            match key {
                                IndexKey::Str(owned) => Some(owned),
                                _ => unreachable!(),
                            }
                        } else {
                            None
                        }
                    })
                    .collect(),
            ),
            SetRepr::Tuples(v) => SetRepr::Tuples(
                v.iter()
                    .filter_map(|t| {
                        let key = IndexKey::Tuple(t.clone());
                        f(&key).then(|| match key {
                            IndexKey::Tuple(owned) => owned,
                            _ => unreachable!(),
                        })
                    })
                    .collect(),
            ),
        };
        Self::from_repr(repr, distinct)
    }

    /// Filter keys with a predicate, consuming the set.
    #[must_use]
    pub fn into_filter<F>(self, mut f: F) -> Self
    where
        F: FnMut(&IndexKey) -> bool,
    {
        let trusted_ascending = self.is_dense_run();
        let distinct = self.data.distinct_without_lookup();

        // We only consume the keys when no family or clone shares them.
        let data = match Arc::try_unwrap(self.data) {
            Ok(data) => data,
            Err(shared) => return Self { data: shared, _k: PhantomData }.filter(f),
        };

        let repr = match data.repr {
            SetRepr::Range(v) => {
                return Self::from_vals(
                    v.into_iter().filter(|i| f(&IndexKey::Int(*i))).collect(),
                    trusted_ascending,
                    distinct,
                );
            }
            SetRepr::Strings(v) => SetRepr::Strings(
                v.into_iter()
                    .filter_map(|s| {
                        let key = IndexKey::Str(s);
                        let keep = f(&key);
                        match key {
                            IndexKey::Str(owned) => keep.then_some(owned),
                            _ => unreachable!(),
                        }
                    })
                    .collect(),
            ),
            SetRepr::Tuples(v) => SetRepr::Tuples(
                v.into_iter()
                    .filter_map(|t| {
                        let key = IndexKey::Tuple(t);
                        let keep = f(&key);
                        match key {
                            IndexKey::Tuple(owned) => keep.then_some(owned),
                            _ => unreachable!(),
                        }
                    })
                    .collect(),
            ),
        };
        Self::from_repr(repr, distinct)
    }

    /// Filter keys with a predicate over the typed, by-value decoded key.
    ///
    /// Unlike [`Self::filter`] (which hands the closure a raw [`IndexKey`]), the
    /// key is decoded to `K` first, so a product set yields native tuples and no
    /// manual `as_tuple().unwrap()` unpacking is needed. The receiver's `K` pins
    /// the closure parameter, so it usually needs no annotation.
    ///
    /// ```
    /// use oximo_core::Set;
    /// let plants = Set::strings(["seattle", "san-diego"]);
    /// // No-self-loop arcs; keys decoded to `(SmolStr, SmolStr)`.
    /// let arcs = (&plants * &plants).filter_typed(|(p, q)| p != q);
    /// assert_eq!(arcs.len(), 2);
    /// ```
    #[must_use]
    pub fn filter_typed<F>(&self, mut pred: F) -> Self
    where
        K: FromIndexKey,
        F: FnMut(K) -> bool,
    {
        self.filter_ref(|k| pred(K::from_key_ref(k)))
    }

    /// Borrowed-key filter that passes [`IndexKeyRef`] to the predicate.
    /// Use when the set is borrowed and the filtered fraction is small or tuple
    /// arity is large.
    #[must_use]
    pub fn filter_ref<F>(&self, mut f: F) -> Self
    where
        F: FnMut(IndexKeyRef<'_>) -> bool,
    {
        let trusted_ascending = self.is_dense_run();
        let distinct = self.data.distinct_without_lookup();
        let repr = match &self.data.repr {
            SetRepr::Range(v) => {
                return Self::from_vals(
                    v.iter().copied().filter(|i| f(IndexKeyRef::Int(*i))).collect(),
                    trusted_ascending,
                    distinct,
                );
            }
            SetRepr::Strings(v) => SetRepr::Strings(
                v.iter().filter(|s| f(IndexKeyRef::Str(s.as_str()))).cloned().collect(),
            ),
            SetRepr::Tuples(v) => {
                SetRepr::Tuples(v.iter().filter(|t| f(IndexKeyRef::Tuple(t))).cloned().collect())
            }
        };
        Self::from_repr(repr, distinct)
    }

    /// Consuming variant of [`Self::filter_ref`].
    #[must_use]
    pub fn into_filter_ref<F>(self, mut f: F) -> Self
    where
        F: FnMut(IndexKeyRef<'_>) -> bool,
    {
        let trusted_ascending = self.is_dense_run();
        let distinct = self.data.distinct_without_lookup();
        let data = match Arc::try_unwrap(self.data) {
            Ok(data) => data,
            Err(shared) => return Self { data: shared, _k: PhantomData }.filter_ref(f),
        };
        let repr = match data.repr {
            SetRepr::Range(v) => {
                return Self::from_vals(
                    v.into_iter().filter(|i| f(IndexKeyRef::Int(*i))).collect(),
                    trusted_ascending,
                    distinct,
                );
            }
            SetRepr::Strings(v) => SetRepr::Strings(
                v.into_iter().filter(|s| f(IndexKeyRef::Str(s.as_str()))).collect(),
            ),
            SetRepr::Tuples(v) => SetRepr::Tuples(
                v.into_iter().filter(|t| f(IndexKeyRef::Tuple(t.as_ref()))).collect(),
            ),
        };
        Self::from_repr(repr, distinct)
    }

    /// Consuming typed filter that moves the set (see [`Self::into_filter`]).
    #[must_use]
    pub fn into_filter_typed<F>(self, mut pred: F) -> Self
    where
        K: FromIndexKey,
        F: FnMut(K) -> bool,
    {
        self.into_filter_ref(|k| pred(K::from_key_ref(k)))
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the backing representation is the integer-range variant.
    pub fn is_range(&self) -> bool {
        matches!(self.data.repr, SetRepr::Range(_))
    }

    /// Whether the backing representation is the string-list variant.
    pub fn is_strings(&self) -> bool {
        matches!(self.data.repr, SetRepr::Strings(_))
    }

    /// Whether the backing representation is the tuple-list variant.
    pub fn is_tuples(&self) -> bool {
        matches!(self.data.repr, SetRepr::Tuples(_))
    }

    /// Cartesian product of two sets. Inner tuple keys are flattened so a
    /// product `(a * b) * c` yields 3-element tuples, not nested 2-tuples.
    ///
    /// # Panics
    /// Panics if `a.len() * b.len()` overflows `usize`.
    #[must_use]
    pub fn product<B>(a: &Set<K>, b: &Set<B>) -> Set<<K as KeyCat<B>>::Out>
    where
        K: KeyCat<B>,
    {
        let a_len = a.len();
        let b_len = b.len();
        let total = a_len.checked_mul(b_len).expect("Set::product size overflow");

        let axes = match (a.axes(), b.axes()) {
            (Some(aa), Some(bb)) => {
                let mut v = Vec::with_capacity(aa.len() + bb.len());
                v.extend_from_slice(aa);
                v.extend_from_slice(bb);
                Some(v.into_boxed_slice())
            }
            _ => None,
        };

        // Below this size, rayon dispatch overhead may dominate, so we stay serial.
        // TODO: benchmark and tune this threshold.
        const PAR_THRESHOLD: usize = 4096;
        let out: Vec<IndexTuple> = if total < PAR_THRESHOLD {
            let mut out = Vec::with_capacity(total);
            for ka in a {
                for kb in b {
                    let mut parts: Vec<IndexKey> = Vec::new();
                    push_flat(&mut parts, ka.clone());
                    push_flat(&mut parts, kb);
                    out.push(parts.into_boxed_slice());
                }
            }
            out
        } else {
            let a_keys: Vec<IndexKey> = a.iter().collect();
            let b_keys: Vec<IndexKey> = b.iter().collect();
            (0..total)
                .into_par_iter()
                .map(|i| {
                    let mut parts: Vec<IndexKey> = Vec::new();
                    push_flat(&mut parts, a_keys[i / b_len].clone());
                    push_flat(&mut parts, b_keys[i % b_len].clone());
                    parts.into_boxed_slice()
                })
                .collect()
        };

        let distinct =
            a.data.has_uniform_arity() && a.data.keys_distinct() && b.data.keys_distinct();
        let mut set = Set::from_data(SetRepr::Tuples(out), axes, distinct);

        if distinct && set.axes().is_none() {
            let operand = |set: &Arc<SetData>| {
                Some(Operand { set: Arc::clone(set), arity: set.flat_arity()? })
            };
            let operands = operand(&a.data).zip(operand(&b.data)).map(|(a, b)| [a, b]);
            Arc::get_mut(&mut set.data).expect("unshared new set").operands = operands;
        }

        set
    }
}

impl Set<usize> {
    /// Build an integer index set from a range over any primitive integer
    /// type. Accepts `Range<i64>`, `Range<i32>`, `Range<usize>`, etc.
    ///
    /// The keys decode to `usize`.
    /// Negative elements are accepted into the payload but panic when
    /// decoded to `usize`.
    ///
    /// # Panics
    /// Panics if either range bound does not fit in `i64`.
    #[must_use]
    pub fn range<T: PrimInt>(r: std::ops::Range<T>) -> Self {
        let start = r.start.to_i64().expect("range start out of i64 range");
        let end = r.end.to_i64().expect("range end out of i64 range");
        Self::dense_i64(start, end)
    }

    /// Build a dense contiguous integer set from an `i64` half-open range,
    /// recording the single axis so the resulting [`IndexedVar`] stores densely.
    /// Shared by [`Self::range`] and the `RangeInclusive` `IntoSet` path.
    pub(crate) fn dense_i64(start: i64, end: i64) -> Self {
        let vals: Vec<i64> = (start..end).collect();
        let len = vals.len();
        // Empty sets carry no axes, whichever constructor built them.
        let axes = (len > 0).then(|| Box::from([Axis { start, len }]));
        Self::from_data(SetRepr::Range(vals), axes, true)
    }

    /// Build an integer index set from an iterator of any primitive integer
    /// type. Useful when keys are sparse or computed.
    ///
    /// Keys keep the iterator's order. When they form a strictly ascending run
    /// of consecutive integers (e.g. `from_ints(3..8)`), the set is a dense grid.
    /// Integer sets with gaps use a direct-address table when dense enough, else a hash table.
    ///
    /// # Panics
    /// Panics if any element does not fit in `i64`.
    pub fn from_ints<T, I>(iter: I) -> Self
    where
        T: PrimInt,
        I: IntoIterator<Item = T>,
    {
        let vals =
            iter.into_iter().map(|v| v.to_i64().expect("element out of i64 range")).collect();
        Self::from_vals(vals, false, false)
    }
}

impl<K> Set<K> {
    /// Whether this is a single dense integer axis, whose subsequences are
    /// always ascending and duplicate-free.
    fn is_dense_run(&self) -> bool {
        matches!((&self.data.repr, self.axes()), (SetRepr::Range(_), Some([_])))
    }

    /// Wrap collected integers, recording a dense axis if they form a strictly
    /// ascending sequence of consecutive integers..
    fn from_vals(vals: Vec<i64>, trusted_ascending: bool, known_distinct: bool) -> Self {
        debug_assert!(
            !trusted_ascending || vals.windows(2).all(|w| w[0] < w[1]),
            "`trusted_ascending` values are not strictly ascending"
        );

        let contiguous = match (vals.first(), vals.last()) {
            (Some(&first), Some(&last)) if trusted_ascending => {
                i128::from(last) - i128::from(first) + 1 == vals.len() as i128
            }
            // Grid order must equal set order.
            (Some(_), Some(_)) => is_consecutive(&vals),
            _ => false,
        };
        let axes = contiguous.then(|| Box::from([Axis { start: vals[0], len: vals.len() }]));

        Self::from_data(SetRepr::Range(vals), axes, known_distinct || trusted_ascending)
    }
}

impl Set<SmolStr> {
    /// Build an index set from strings, in order.
    pub fn strings<I, S>(iter: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<SmolStr>,
    {
        Self::from_repr(SetRepr::Strings(iter.into_iter().map(Into::into).collect()), false)
    }
}

/// Whether `vals` is a non-empty sequence of consecutive integers starting at `first`, without overflow.
fn is_consecutive(vals: &[i64]) -> bool {
    const CHUNK: usize = 64;
    let Some(&first) = vals.first() else { return false };
    if i128::from(first) + vals.len() as i128 - 1 > i128::from(i64::MAX) {
        return false;
    }

    let mut expected = first;
    for chunk in vals.chunks(CHUNK) {
        let mut ok = true;
        for (offset, &v) in (0_i64..).zip(chunk) {
            ok &= v == expected.wrapping_add(offset);
        }
        if !ok {
            return false;
        }

        #[expect(clippy::cast_possible_wrap, reason = "chunk length is at most CHUNK")]
        let step = chunk.len() as i64;
        expected = expected.wrapping_add(step);
    }

    true
}

fn push_flat(dst: &mut Vec<IndexKey>, k: IndexKey) {
    match k {
        IndexKey::Tuple(inner) => dst.extend(inner.into_vec()),
        other => dst.push(other),
    }
}

fn make_tuple<I: IntoIterator<Item = IndexKey>>(items: I) -> IndexTuple {
    let mut v: Vec<IndexKey> = Vec::new();
    for k in items {
        push_flat(&mut v, k);
    }
    v.into_boxed_slice()
}

impl<A, B> Mul<&Set<B>> for &Set<A>
where
    A: KeyCat<B>,
{
    type Output = Set<<A as KeyCat<B>>::Out>;
    fn mul(self, rhs: &Set<B>) -> Self::Output {
        Set::product(self, rhs)
    }
}

/// Type-level concatenation of index key types, mirroring the runtime tuple
/// flattening in [`Set::product`]. The arity ceiling is 4, matching the
/// [`FromIndexKey`]/`From<(...)>` tuple implementations.
#[diagnostic::on_unimplemented(
    message = "cannot form a Cartesian product index key from `{Self}` and `{Rhs}`",
    label = "no product key for `{Self}` * `{Rhs}`",
    note = "`&a * &b` composes scalar keys (`usize`/`i64`/`i32`/`SmolStr`/`String`) into flat tuples up to arity 4. A 5th axis or a non-scalar operand is unsupported"
)]
pub trait KeyCat<Rhs> {
    type Out;
}

/// Marker for non-tuple ("scalar") index key types. Lets [`KeyCat`] distinguish
/// the scalar base case from the tuple-extension cases without overlap.
pub trait ScalarKey {}
impl ScalarKey for usize {}
impl ScalarKey for i32 {}
impl ScalarKey for i64 {}
impl ScalarKey for String {}
impl ScalarKey for SmolStr {}
impl ScalarKey for IndexKey {}

impl<A: ScalarKey, B: ScalarKey> KeyCat<B> for A {
    type Out = (A, B);
}

impl<A, B, C: ScalarKey> KeyCat<C> for (A, B) {
    type Out = (A, B, C);
}

impl<A, B, C, D: ScalarKey> KeyCat<D> for (A, B, C) {
    type Out = (A, B, C, D);
}

// Right-associated / tuple-on-the-right products (`a * (b * c)`,
// `(a * b) * (c * d)`). The macros only ever left-fold with a scalar right
// operand, but `Set::product` flattens both sides, so we keep manual
// products associative up to the arity-4 ceiling.
impl<A: ScalarKey, B, C> KeyCat<(B, C)> for A {
    type Out = (A, B, C);
}

impl<A: ScalarKey, B, C, D> KeyCat<(B, C, D)> for A {
    type Out = (A, B, C, D);
}

impl<A, B, C, D> KeyCat<(C, D)> for (A, B) {
    type Out = (A, B, C, D);
}

/// A serializable index key from a [`Set`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum IndexKey {
    Int(i64),
    Str(SmolStr),
    Tuple(IndexTuple),
}

impl IndexKey {
    /// Build a tuple key from any iterable of convertible items. Nested tuple
    /// keys are flattened.
    pub fn tuple<I, T>(iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<IndexKey>,
    {
        Self::Tuple(make_tuple(iter.into_iter().map(Into::into)))
    }

    pub fn as_i64(&self) -> Option<i64> {
        if let Self::Int(v) = self { Some(*v) } else { None }
    }

    pub fn as_str(&self) -> Option<&str> {
        if let Self::Str(s) = self { Some(s.as_str()) } else { None }
    }

    pub fn as_tuple(&self) -> Option<&[IndexKey]> {
        if let Self::Tuple(t) = self { Some(&t[..]) } else { None }
    }
}

/// Borrowed view of an [`IndexKey`].
///
/// Hashes, compares and displays like the owned key it borrows from, so it can
/// key a `HashMap` or be compared with an [`IndexKey`] directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexKeyRef<'a> {
    Int(i64),
    Str(&'a str),
    Tuple(&'a [IndexKey]),
}

impl<'a> IndexKeyRef<'a> {
    /// Owned copy of the borrowed key.
    /// Strings longer than `SmolStr`'s inline capacity and tuples allocate.
    #[must_use]
    pub fn into_owned(self) -> IndexKey {
        match self {
            Self::Int(v) => IndexKey::Int(v),
            Self::Str(s) => IndexKey::Str(SmolStr::new(s)),
            Self::Tuple(t) => IndexKey::Tuple(t.into()),
        }
    }

    pub fn as_i64(self) -> Option<i64> {
        if let Self::Int(v) = self { Some(v) } else { None }
    }
    pub fn as_str(self) -> Option<&'a str> {
        if let Self::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_tuple(self) -> Option<&'a [IndexKey]> {
        if let Self::Tuple(t) = self { Some(t) } else { None }
    }
}

/// Typed projection of a borrowed [`IndexKeyRef`].
/// Like [`FromIndexKey`] but decodes from a borrow.
pub trait FromIndexKeyRef<'a>: Sized {
    fn from_index_key_ref(k: IndexKeyRef<'a>) -> Self;
}

impl<'a> FromIndexKeyRef<'a> for IndexKey {
    fn from_index_key_ref(k: IndexKeyRef<'a>) -> Self {
        k.into_owned()
    }
}

impl<'a> FromIndexKeyRef<'a> for i64 {
    fn from_index_key_ref(k: IndexKeyRef<'a>) -> Self {
        k.as_i64().unwrap_or_else(|| panic!("expected Int key, got {k:?}"))
    }
}

impl<'a> FromIndexKeyRef<'a> for i32 {
    fn from_index_key_ref(k: IndexKeyRef<'a>) -> Self {
        let v = i64::from_index_key_ref(k);
        i32::try_from(v).unwrap_or_else(|_| panic!("key {v} out of i32 range"))
    }
}

impl<'a> FromIndexKeyRef<'a> for usize {
    fn from_index_key_ref(k: IndexKeyRef<'a>) -> Self {
        let v = i64::from_index_key_ref(k);
        usize::try_from(v).unwrap_or_else(|_| panic!("key {v} out of usize range"))
    }
}

impl<'a> FromIndexKeyRef<'a> for String {
    fn from_index_key_ref(k: IndexKeyRef<'a>) -> Self {
        k.as_str().unwrap_or_else(|| panic!("expected Str key, got {k:?}")).to_owned()
    }
}

impl<'a> FromIndexKeyRef<'a> for SmolStr {
    #[inline]
    fn from_index_key_ref(k: IndexKeyRef<'a>) -> Self {
        Self::new(k.as_str().unwrap_or_else(|| panic!("expected Str key, got {k:?}")))
    }
}

impl<'a> FromIndexKeyRef<'a> for &'a str {
    fn from_index_key_ref(k: IndexKeyRef<'a>) -> Self {
        k.as_str().unwrap_or_else(|| panic!("expected Str key, got {k:?}"))
    }
}

fn tuple_parts_ref<'a>(k: IndexKeyRef<'a>, expected: usize) -> &'a [IndexKey] {
    let p = k.as_tuple().unwrap_or_else(|| panic!("expected Tuple key, got {k:?}"));
    assert_eq!(p.len(), expected, "expected tuple of arity {expected}, got arity {}", p.len());
    p
}

impl<'a, A, B> FromIndexKeyRef<'a> for (A, B)
where
    A: FromIndexKeyRef<'a>,
    B: FromIndexKeyRef<'a>,
{
    fn from_index_key_ref(k: IndexKeyRef<'a>) -> Self {
        let p = tuple_parts_ref(k, 2);
        (
            A::from_index_key_ref(IndexKeyRef::from(&p[0])),
            B::from_index_key_ref(IndexKeyRef::from(&p[1])),
        )
    }
}

impl<'a, A, B, C> FromIndexKeyRef<'a> for (A, B, C)
where
    A: FromIndexKeyRef<'a>,
    B: FromIndexKeyRef<'a>,
    C: FromIndexKeyRef<'a>,
{
    fn from_index_key_ref(k: IndexKeyRef<'a>) -> Self {
        let p = tuple_parts_ref(k, 3);
        (
            A::from_index_key_ref(IndexKeyRef::from(&p[0])),
            B::from_index_key_ref(IndexKeyRef::from(&p[1])),
            C::from_index_key_ref(IndexKeyRef::from(&p[2])),
        )
    }
}

impl<'a, A, B, C, D> FromIndexKeyRef<'a> for (A, B, C, D)
where
    A: FromIndexKeyRef<'a>,
    B: FromIndexKeyRef<'a>,
    C: FromIndexKeyRef<'a>,
    D: FromIndexKeyRef<'a>,
{
    fn from_index_key_ref(k: IndexKeyRef<'a>) -> Self {
        let p = tuple_parts_ref(k, 4);
        (
            A::from_index_key_ref(IndexKeyRef::from(&p[0])),
            B::from_index_key_ref(IndexKeyRef::from(&p[1])),
            C::from_index_key_ref(IndexKeyRef::from(&p[2])),
            D::from_index_key_ref(IndexKeyRef::from(&p[3])),
        )
    }
}

impl<'a> From<&IndexKeyRef<'a>> for IndexKeyRef<'a> {
    fn from(k: &IndexKeyRef<'a>) -> Self {
        *k
    }
}

// Here we don't do `From<IndexKeyRef> for IndexKey` since it would make
// `IndexKeyRef: Into<IndexKey>` and collide with `Index<IndexKeyRef>` on
// indexed families.

impl<'a> From<&'a str> for IndexKeyRef<'a> {
    fn from(s: &'a str) -> Self {
        Self::Str(s)
    }
}

impl<'a> From<&'a String> for IndexKeyRef<'a> {
    fn from(s: &'a String) -> Self {
        Self::Str(s.as_str())
    }
}

impl<'a> From<&'a SmolStr> for IndexKeyRef<'a> {
    fn from(s: &'a SmolStr) -> Self {
        Self::Str(s.as_str())
    }
}

impl From<i64> for IndexKeyRef<'static> {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<i32> for IndexKeyRef<'static> {
    fn from(v: i32) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<usize> for IndexKeyRef<'static> {
    fn from(v: usize) -> Self {
        Self::Int(i64::try_from(v).expect("usize -> i64 overflow"))
    }
}

impl PartialEq<IndexKey> for IndexKeyRef<'_> {
    fn eq(&self, other: &IndexKey) -> bool {
        *self == IndexKeyRef::from(other)
    }
}

impl PartialEq<IndexKeyRef<'_>> for IndexKey {
    fn eq(&self, other: &IndexKeyRef<'_>) -> bool {
        IndexKeyRef::from(self) == *other
    }
}

impl PartialEq<str> for IndexKeyRef<'_> {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == Some(other)
    }
}

impl PartialEq<&str> for IndexKeyRef<'_> {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == Some(*other)
    }
}

/// Renders the key as it appears in generated names, using `3`, `nyc`, or
/// comma-joined tuple parts such as `nyc,3`.
impl std::fmt::Display for IndexKeyRef<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Int(i) => write!(f, "{i}"),
            Self::Str(s) => f.write_str(s),
            Self::Tuple(parts) => {
                for (i, part) in parts.iter().enumerate() {
                    if i > 0 {
                        f.write_str(",")?;
                    }
                    std::fmt::Display::fmt(&IndexKeyRef::from(part), f)?;
                }
                Ok(())
            }
        }
    }
}

/// A key accepted by indexed-family lookups (`get`, `x[...]`,
/// `value_of_idx`, `set_param_idx`, ...).
pub trait LookupKey {
    /// Call `f` with this key in borrowed form.
    fn with_key<R>(self, f: impl FnOnce(IndexKeyRef<'_>) -> R) -> R;
}

macro_rules! lookup_key_via_ref {
    ($($t:ty),* $(,)?) => {$(
        impl LookupKey for $t {
            #[inline]
            fn with_key<R>(self, f: impl FnOnce(IndexKeyRef<'_>) -> R) -> R {
                f(IndexKeyRef::from(self))
            }
        }
    )*};
}

macro_rules! lookup_key_via_deref {
    ($($t:ty),* $(,)?) => {$(
        impl LookupKey for $t {
            #[inline]
            fn with_key<R>(self, f: impl FnOnce(IndexKeyRef<'_>) -> R) -> R {
                f(IndexKeyRef::from(*self))
            }
        }
    )*};
}

lookup_key_via_ref!(
    i64,
    i32,
    usize,
    &str,
    &String,
    &SmolStr,
    &IndexKey,
    IndexKeyRef<'_>,
    &IndexKeyRef<'_>
);
lookup_key_via_deref!(&i64, &i32, &usize, &&str, &&String, &&SmolStr);

impl LookupKey for String {
    #[inline]
    fn with_key<R>(self, f: impl FnOnce(IndexKeyRef<'_>) -> R) -> R {
        f(IndexKeyRef::Str(&self))
    }
}

impl LookupKey for SmolStr {
    #[inline]
    fn with_key<R>(self, f: impl FnOnce(IndexKeyRef<'_>) -> R) -> R {
        f(IndexKeyRef::Str(&self))
    }
}

impl LookupKey for IndexKey {
    #[inline]
    fn with_key<R>(self, f: impl FnOnce(IndexKeyRef<'_>) -> R) -> R {
        f(IndexKeyRef::from(&self))
    }
}

/// Look up a tuple key from its parts.
#[inline]
fn with_tuple_key<R, const N: usize>(
    parts: [IndexKey; N],
    f: impl FnOnce(IndexKeyRef<'_>) -> R,
) -> R {
    if parts.iter().any(|p| matches!(p, IndexKey::Tuple(_))) {
        f(IndexKeyRef::Tuple(&make_tuple(parts)))
    } else {
        f(IndexKeyRef::Tuple(&parts))
    }
}

impl<A: Into<IndexKey>, B: Into<IndexKey>> LookupKey for (A, B) {
    #[inline]
    fn with_key<R>(self, f: impl FnOnce(IndexKeyRef<'_>) -> R) -> R {
        with_tuple_key([self.0.into(), self.1.into()], f)
    }
}

impl<A: Into<IndexKey>, B: Into<IndexKey>, C: Into<IndexKey>> LookupKey for (A, B, C) {
    #[inline]
    fn with_key<R>(self, f: impl FnOnce(IndexKeyRef<'_>) -> R) -> R {
        with_tuple_key([self.0.into(), self.1.into(), self.2.into()], f)
    }
}

impl<A, B, C, D> LookupKey for (A, B, C, D)
where
    A: Into<IndexKey>,
    B: Into<IndexKey>,
    C: Into<IndexKey>,
    D: Into<IndexKey>,
{
    #[inline]
    fn with_key<R>(self, f: impl FnOnce(IndexKeyRef<'_>) -> R) -> R {
        with_tuple_key([self.0.into(), self.1.into(), self.2.into(), self.3.into()], f)
    }
}

impl<'a> From<&'a IndexKey> for IndexKeyRef<'a> {
    fn from(k: &'a IndexKey) -> Self {
        match k {
            IndexKey::Int(v) => IndexKeyRef::Int(*v),
            IndexKey::Str(s) => IndexKeyRef::Str(s.as_str()),
            IndexKey::Tuple(t) => IndexKeyRef::Tuple(t),
        }
    }
}

impl From<i64> for IndexKey {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<i32> for IndexKey {
    fn from(v: i32) -> Self {
        Self::Int(i64::from(v))
    }
}

impl From<usize> for IndexKey {
    fn from(v: usize) -> Self {
        Self::Int(i64::try_from(v).expect("usize -> i64 overflow"))
    }
}

impl From<&str> for IndexKey {
    fn from(s: &str) -> Self {
        Self::Str(SmolStr::new(s))
    }
}

impl From<String> for IndexKey {
    fn from(s: String) -> Self {
        Self::Str(SmolStr::from(s))
    }
}

impl From<&String> for IndexKey {
    fn from(s: &String) -> Self {
        Self::Str(SmolStr::new(s.as_str()))
    }
}

impl From<SmolStr> for IndexKey {
    fn from(s: SmolStr) -> Self {
        Self::Str(s)
    }
}

impl From<&SmolStr> for IndexKey {
    #[inline]
    fn from(s: &SmolStr) -> Self {
        Self::Str(s.clone())
    }
}

// Reference conversions.
impl From<&usize> for IndexKey {
    fn from(v: &usize) -> Self {
        Self::from(*v)
    }
}

impl From<&i64> for IndexKey {
    fn from(v: &i64) -> Self {
        Self::Int(*v)
    }
}

impl From<&i32> for IndexKey {
    fn from(v: &i32) -> Self {
        Self::Int(i64::from(*v))
    }
}

impl From<&&str> for IndexKey {
    fn from(s: &&str) -> Self {
        Self::Str(SmolStr::new(*s))
    }
}

impl From<&&SmolStr> for IndexKey {
    fn from(s: &&SmolStr) -> Self {
        Self::Str((*s).clone())
    }
}

impl From<&&String> for IndexKey {
    fn from(s: &&String) -> Self {
        Self::Str(SmolStr::new(s.as_str()))
    }
}

impl<A, B> From<(A, B)> for IndexKey
where
    A: Into<IndexKey>,
    B: Into<IndexKey>,
{
    fn from(t: (A, B)) -> Self {
        Self::Tuple(make_tuple([t.0.into(), t.1.into()]))
    }
}

impl<A, B, C> From<(A, B, C)> for IndexKey
where
    A: Into<IndexKey>,
    B: Into<IndexKey>,
    C: Into<IndexKey>,
{
    fn from(t: (A, B, C)) -> Self {
        Self::Tuple(make_tuple([t.0.into(), t.1.into(), t.2.into()]))
    }
}

impl<A, B, C, D> From<(A, B, C, D)> for IndexKey
where
    A: Into<IndexKey>,
    B: Into<IndexKey>,
    C: Into<IndexKey>,
    D: Into<IndexKey>,
{
    fn from(t: (A, B, C, D)) -> Self {
        Self::Tuple(make_tuple([t.0.into(), t.1.into(), t.2.into(), t.3.into()]))
    }
}

/// Typed projection of an [`IndexKey`]. Implementations panic when the
/// key's shape does not match the target type, the same contract as
/// [`crate::indexed::IndexedVar`] indexing on a missing key.
///
/// Used by the indexed-family `constraint!` macro (and similar rule helpers) to
/// give the closure typed indices directly:
///
/// ```ignore
/// constraint!(m, supply[(p, m) in &plants * &markets], {
///     // p, m are `SmolStr`, no manual unpack
///     ...
/// });
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a valid index key type",
    label = "cannot be decoded from an index key",
    note = "index keys decode to `usize`, `i64`, `i32`, `SmolStr`, `String`, `IndexKey`, or a tuple of those up to arity 4",
    note = "annotate the binding to one of these (e.g. `for k: usize in set`) or match the `Set`'s key type"
)]
pub trait FromIndexKey: Sized {
    fn from_index_key(k: &IndexKey) -> Self;

    /// Decode from a borrowed key, as yielded by indexed-family iteration.
    fn from_key_ref(k: IndexKeyRef<'_>) -> Self {
        Self::from_index_key(&k.into_owned())
    }
}

impl FromIndexKey for IndexKey {
    fn from_index_key(k: &IndexKey) -> Self {
        k.clone()
    }

    fn from_key_ref(k: IndexKeyRef<'_>) -> Self {
        k.into_owned()
    }
}

impl FromIndexKey for i64 {
    fn from_index_key(k: &IndexKey) -> Self {
        k.as_i64().unwrap_or_else(|| panic!("expected Int key, got {k:?}"))
    }
    fn from_key_ref(k: IndexKeyRef<'_>) -> Self {
        <i64 as FromIndexKeyRef>::from_index_key_ref(k)
    }
}

impl FromIndexKey for i32 {
    fn from_index_key(k: &IndexKey) -> Self {
        let v = i64::from_index_key(k);
        i32::try_from(v).unwrap_or_else(|_| panic!("key {v} out of i32 range"))
    }
    fn from_key_ref(k: IndexKeyRef<'_>) -> Self {
        <i32 as FromIndexKeyRef>::from_index_key_ref(k)
    }
}

impl FromIndexKey for usize {
    fn from_index_key(k: &IndexKey) -> Self {
        let v = i64::from_index_key(k);
        usize::try_from(v).unwrap_or_else(|_| panic!("key {v} out of usize range"))
    }
    fn from_key_ref(k: IndexKeyRef<'_>) -> Self {
        <usize as FromIndexKeyRef>::from_index_key_ref(k)
    }
}

impl FromIndexKey for SmolStr {
    fn from_index_key(k: &IndexKey) -> Self {
        match k {
            IndexKey::Str(s) => s.clone(),
            _ => panic!("expected Str key, got {k:?}"),
        }
    }
    #[inline]
    fn from_key_ref(k: IndexKeyRef<'_>) -> Self {
        <SmolStr as FromIndexKeyRef>::from_index_key_ref(k)
    }
}

impl FromIndexKey for String {
    fn from_index_key(k: &IndexKey) -> Self {
        k.as_str().unwrap_or_else(|| panic!("expected Str key, got {k:?}")).to_owned()
    }
    fn from_key_ref(k: IndexKeyRef<'_>) -> Self {
        <String as FromIndexKeyRef>::from_index_key_ref(k)
    }
}

fn tuple_parts<'a>(k: &'a IndexKey, expected: usize) -> &'a [IndexKey] {
    let p = k.as_tuple().unwrap_or_else(|| panic!("expected Tuple key, got {k:?}"));
    assert_eq!(p.len(), expected, "expected tuple of arity {expected}, got arity {}", p.len());
    p
}

impl<A, B> FromIndexKey for (A, B)
where
    A: FromIndexKey,
    B: FromIndexKey,
{
    fn from_index_key(k: &IndexKey) -> Self {
        let p = tuple_parts(k, 2);
        (A::from_index_key(&p[0]), B::from_index_key(&p[1]))
    }
    fn from_key_ref(k: IndexKeyRef<'_>) -> Self {
        let p = tuple_parts_ref(k, 2);
        (A::from_key_ref((&p[0]).into()), B::from_key_ref((&p[1]).into()))
    }
}

impl<A, B, C> FromIndexKey for (A, B, C)
where
    A: FromIndexKey,
    B: FromIndexKey,
    C: FromIndexKey,
{
    fn from_index_key(k: &IndexKey) -> Self {
        let p = tuple_parts(k, 3);
        (A::from_index_key(&p[0]), B::from_index_key(&p[1]), C::from_index_key(&p[2]))
    }
    fn from_key_ref(k: IndexKeyRef<'_>) -> Self {
        let p = tuple_parts_ref(k, 3);
        (
            A::from_key_ref((&p[0]).into()),
            B::from_key_ref((&p[1]).into()),
            C::from_key_ref((&p[2]).into()),
        )
    }
}

impl<A, B, C, D> FromIndexKey for (A, B, C, D)
where
    A: FromIndexKey,
    B: FromIndexKey,
    C: FromIndexKey,
    D: FromIndexKey,
{
    fn from_index_key(k: &IndexKey) -> Self {
        let p = tuple_parts(k, 4);
        (
            A::from_index_key(&p[0]),
            B::from_index_key(&p[1]),
            C::from_index_key(&p[2]),
            D::from_index_key(&p[3]),
        )
    }
    fn from_key_ref(k: IndexKeyRef<'_>) -> Self {
        let p = tuple_parts_ref(k, 4);
        (
            A::from_key_ref((&p[0]).into()),
            B::from_key_ref((&p[1]).into()),
            C::from_key_ref((&p[2]).into()),
            D::from_key_ref((&p[3]).into()),
        )
    }
}

impl<'a, K> IntoIterator for &'a Set<K> {
    type Item = IndexKey;
    type IntoIter = SetIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<K> Set<K> {
    pub fn iter(&self) -> SetIter<'_> {
        SetIter { repr: &self.data.repr, pos: 0 }
    }

    /// Parallel [`Self::iter_ref`].
    pub fn par_iter_ref(&self) -> impl IndexedParallelIterator<Item = IndexKeyRef<'_>> + '_ {
        self.data.par_key_refs()
    }

    pub fn par_iter(&self) -> impl ParallelIterator<Item = IndexKey> + '_ {
        (0..self.len()).into_par_iter().map(|i| match &self.data.repr {
            SetRepr::Range(v) => IndexKey::Int(v[i]),
            SetRepr::Strings(v) => IndexKey::Str(v[i].clone()),
            SetRepr::Tuples(v) => IndexKey::Tuple(v[i].clone()),
        })
    }
}

#[derive(Debug)]
pub struct SetIter<'a> {
    repr: &'a SetRepr,
    pos: usize,
}

impl<'a> Iterator for SetIter<'a> {
    type Item = IndexKey;

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.repr.len() - self.pos;
        (remaining, Some(remaining))
    }

    fn next(&mut self) -> Option<Self::Item> {
        let out = match self.repr {
            SetRepr::Range(v) => v.get(self.pos).copied().map(IndexKey::Int),
            SetRepr::Strings(v) => v.get(self.pos).cloned().map(IndexKey::Str),
            SetRepr::Tuples(v) => v.get(self.pos).cloned().map(IndexKey::Tuple),
        };
        if out.is_some() {
            self.pos += 1;
        }
        out
    }
}

/// Key -> position lookup of a set without grid axes.
enum Lookup {
    /// Distinct integers with a sufficiently small range for direct addressing.
    Slots(IntSlots),
    /// Positions hashed by the key they point at.
    /// `distinct` is false when a key repeats.
    Hash { table: HashTable<u32>, distinct: bool },
}

/// Direct-address table for an integer domain with gaps.
struct IntSlots {
    start: i64,
    slots: Box<[u32]>,
}

impl IntSlots {
    /// Empty-slot marker.
    const ABSENT: u32 = u32::MAX;
    /// Span cap.
    const MAX_SPAN_PER_KEY: usize = 4;

    /// Table over `vals`, or `None` if they are empty, too sparse, or a key
    /// repeats.
    fn build(vals: &[i64]) -> Option<Self> {
        if vals.is_empty() || vals.len() >= Self::ABSENT as usize {
            return None;
        }

        let (min, max) =
            vals.iter().fold((i64::MAX, i64::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        let span = usize::try_from(i128::from(max) - i128::from(min) + 1).ok()?;
        if span > vals.len().saturating_mul(Self::MAX_SPAN_PER_KEY) {
            return None;
        }

        let mut slots = vec![Self::ABSENT; span].into_boxed_slice();
        for (position, &v) in vals.iter().enumerate() {
            let slot = &mut slots[usize::try_from(v - min).ok()?];
            if *slot != Self::ABSENT {
                return None;
            }

            *slot = u32::try_from(position).ok()?;
        }

        Some(Self { start: min, slots })
    }

    #[inline]
    fn get(&self, v: i64) -> Option<usize> {
        let offset = usize::try_from(v.checked_sub(self.start)?).ok()?;
        let slot = *self.slots.get(offset)?;

        (slot != Self::ABSENT).then_some(slot as usize)
    }
}

impl Operand {
    /// Position of the operand's key made of `parts`.
    fn position(&self, parts: &[IndexKey]) -> Option<usize> {
        match (&self.set.repr, parts) {
            (SetRepr::Tuples(_), _) => self.set.position(IndexKeyRef::Tuple(parts)),
            (_, [part]) => self.set.position(part.into()),
            _ => None,
        }
    }
}

impl SetData {
    pub(crate) fn len(&self) -> usize {
        self.repr.len()
    }

    pub(crate) fn axes(&self) -> Option<&[Axis]> {
        self.axes.as_deref()
    }

    /// Borrowed key at `position` (set order).
    #[inline]
    pub(crate) fn key_ref(&self, position: usize) -> IndexKeyRef<'_> {
        match &self.repr {
            SetRepr::Range(v) => IndexKeyRef::Int(v[position]),
            SetRepr::Strings(v) => IndexKeyRef::Str(v[position].as_str()),
            SetRepr::Tuples(v) => IndexKeyRef::Tuple(&v[position]),
        }
    }

    /// Borrowed keys in set order.
    pub(crate) fn par_key_refs(&self) -> impl IndexedParallelIterator<Item = IndexKeyRef<'_>> + '_ {
        (0..self.len()).into_par_iter().map(|i| self.key_ref(i))
    }

    pub(crate) fn key_refs(
        &self,
    ) -> impl ExactSizeIterator<Item = IndexKeyRef<'_>> + DoubleEndedIterator + '_ {
        match &self.repr {
            SetRepr::Range(v) => KeyRefs::Int(v.iter()),
            SetRepr::Strings(v) => KeyRefs::Str(v.iter()),
            SetRepr::Tuples(v) => KeyRefs::Tuple(v.iter()),
        }
    }

    /// Position of `key` in set order, or `None` if absent.
    #[expect(
        clippy::inline_always,
        reason = "dense `x[i]` hot path; the lookup case is out of line"
    )]
    #[inline(always)]
    pub(crate) fn position(&self, key: IndexKeyRef<'_>) -> Option<usize> {
        match &self.axes {
            Some(axes) => grid_offset(axes, key),
            None => self.position_by_lookup(key),
        }
    }

    #[inline(never)]
    pub(crate) fn position_by_lookup(&self, key: IndexKeyRef<'_>) -> Option<usize> {
        if let Some([a, b]) = &self.operands {
            let (left, right) = key.as_tuple()?.split_at_checked(a.arity)?;
            return Some(a.position(left)? * b.set.len() + b.position(right)?);
        }

        match self.lookup() {
            Lookup::Slots(slots) => match key {
                IndexKeyRef::Int(v) => slots.get(v),
                _ => None,
            },
            Lookup::Hash { table, .. } => {
                table.find(hash_key(key), |&p| self.key_ref(p as usize) == key).map(|&p| p as usize)
            }
        }
    }

    /// Position of the key given as integer coordinates, for a set without grid
    /// axes.
    pub(crate) fn position_coords_by_lookup(&self, coords: &[usize]) -> Option<usize> {
        if let [single] = coords {
            return self.position(IndexKeyRef::Int(i64::try_from(*single).ok()?));
        }

        // Coordinates beyond `i64` cannot name a key.
        let parts = coords
            .iter()
            .map(|&c| i64::try_from(c).ok().map(IndexKey::Int))
            .collect::<Option<SmallVec<[IndexKey; 4]>>>()?;

        self.position(IndexKeyRef::Tuple(&parts))
    }

    /// Reject a set that repeats a key, so a family over it maps each key to
    /// exactly one entry and lookup reaches every entry iteration yields.
    ///
    /// # Panics
    /// Panics if any key occurs more than once.
    pub(crate) fn assert_distinct_keys(&self) {
        assert!(self.keys_distinct(), "an indexed family's set must not repeat a key");
    }

    /// Whether no key repeats, building the lookup only when how the set was
    /// built does not already tell.
    fn keys_distinct(&self) -> bool {
        self.distinct_without_lookup()
            || match self.lookup() {
                Lookup::Slots(_) => true,
                Lookup::Hash { distinct, .. } => *distinct,
            }
    }

    /// Whether the set is known to be distinct without building its lookup.
    /// `false` means unknown.
    fn distinct_without_lookup(&self) -> bool {
        self.axes.is_some()
            || self.known_distinct
            || matches!(
                self.lookup.get(),
                Some(Lookup::Slots(_) | Lookup::Hash { distinct: true, .. })
            )
    }

    /// Whether every key has the same flattened arity.
    fn has_uniform_arity(&self) -> bool {
        match &self.repr {
            SetRepr::Range(_) | SetRepr::Strings(_) => true,
            SetRepr::Tuples(v) => v.windows(2).all(|w| w[0].len() == w[1].len()),
        }
    }

    /// Parts each key adds to a product key, or `None` if keys differ or nest.
    fn flat_arity(&self) -> Option<usize> {
        let SetRepr::Tuples(tuples) = &self.repr else { return Some(1) };
        let arity = tuples.first().map_or(0, |parts| parts.len());
        let is_flat = |part: &IndexKey| !matches!(part, IndexKey::Tuple(_));

        tuples
            .iter()
            .all(|parts| parts.len() == arity && parts.iter().all(is_flat))
            .then_some(arity)
    }

    /// Whether distinct keys are known to have distinct text in member names.
    pub(crate) fn renders_distinct_names(&self) -> bool {
        let SetRepr::Tuples(tuples) = &self.repr else { return true };
        let Some(first) = tuples.first() else { return true };

        self.axes.is_some()
            || tuples.iter().all(|parts| {
                !parts.is_empty()
                    && parts.len() == first.len()
                    && parts.iter().zip(first).all(|parts| match parts {
                        (IndexKey::Int(_), IndexKey::Int(_)) => true,
                        (IndexKey::Str(part), IndexKey::Str(_)) => !part.contains(','),
                        _ => false,
                    })
            })
    }

    /// Position of the key whose text in member names is `text`, for a set
    /// accepted by [`Self::renders_distinct_names`].
    pub(crate) fn position_by_text(&self, text: &str) -> Option<usize> {
        let integer = |text: &str| {
            let value: i64 = text.parse().ok()?;
            let canonical = match text.strip_prefix('-').unwrap_or(text).as_bytes() {
                [b'0'] => text == "0",
                [first, ..] => (b'1'..=b'9').contains(first),
                [] => false,
            };
            canonical.then_some(value)
        };

        match &self.repr {
            SetRepr::Range(_) => self.position(IndexKeyRef::Int(integer(text)?)),
            SetRepr::Strings(_) => self.position(IndexKeyRef::Str(text)),
            SetRepr::Tuples(tuples) => {
                let kinds = tuples.first()?;
                let mut parts = SmallVec::<[IndexKey; 4]>::new();
                for part in text.split(',') {
                    parts.push(match kinds.get(parts.len())? {
                        IndexKey::Int(_) => IndexKey::Int(integer(part)?),
                        _ => IndexKey::Str(part.into()),
                    });
                }
                self.position(IndexKeyRef::Tuple(&parts))
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn lookup_built_for_test(&self) -> Option<()> {
        self.lookup.get().map(|_| ())
    }

    fn lookup(&self) -> &Lookup {
        self.lookup.get_or_init(|| self.build_lookup())
    }

    /// Builds a lookup table, using direct addressing for eligible integer ranges
    /// and hashing otherwise. Duplicate keys map to their last position.
    fn build_lookup(&self) -> Lookup {
        if let SetRepr::Range(vals) = &self.repr
            && let Some(slots) = IntSlots::build(vals)
        {
            return Lookup::Slots(slots);
        }

        let len = self.len();
        assert!(u32::try_from(len).is_ok(), "set too large to index: {len} keys");

        let mut table = HashTable::with_capacity(len);
        let mut distinct = true;
        let rehash = |&p: &u32| hash_key(self.key_ref(p as usize));
        for position in 0..len {
            let key = self.key_ref(position);

            #[expect(clippy::cast_possible_truncation, reason = "len checked against u32 above")]
            let position = position as u32;

            match table.entry(hash_key(key), |&p| self.key_ref(p as usize) == key, rehash) {
                Entry::Occupied(mut slot) => {
                    distinct = false;
                    *slot.get_mut() = position;
                }
                Entry::Vacant(slot) => {
                    slot.insert(position);
                }
            }
        }

        Lookup::Hash { table, distinct }
    }
}

/// Hash of a borrowed key.
fn hash_key(key: IndexKeyRef<'_>) -> u64 {
    let mut h = FxHasher::default();
    key.hash(&mut h);
    h.finish()
}

/// Position of a key value along one axis, or `None` if out of `[start, start+len)`.
#[inline]
fn axis_index(a: &Axis, v: i64) -> Option<usize> {
    let d = v.checked_sub(a.start)?;
    let u = usize::try_from(d).ok()?;
    (u < a.len).then_some(u)
}

/// Computes the row-major flat offset of a key in a dense grid, with axis 0
/// as the outermost dimension. Returns `None` if the key has the wrong shape
/// or any coordinate is out of range.
#[inline]
pub(crate) fn grid_offset(axes: &[Axis], key: IndexKeyRef<'_>) -> Option<usize> {
    match (axes, key) {
        ([a], IndexKeyRef::Int(v)) => axis_index(a, v),
        (axes, IndexKeyRef::Tuple(parts)) if axes.len() > 1 && parts.len() == axes.len() => {
            let mut off = 0usize;
            for (a, p) in axes.iter().zip(parts) {
                off = off.checked_mul(a.len)?.checked_add(axis_index(a, p.as_i64()?)?)?;
            }

            Some(off)
        }
        _ => None,
    }
}

/// Row-major flat offset from raw integer coordinates (key values).
pub(crate) fn grid_offset_coords(axes: &[Axis], coords: &[usize]) -> Option<usize> {
    if coords.len() != axes.len() {
        return None;
    }
    let mut off = 0usize;
    for (a, &c) in axes.iter().zip(coords) {
        off = off.checked_mul(a.len)?.checked_add(axis_index(a, i64::try_from(c).ok()?)?)?;
    }

    Some(off)
}

/// Borrowed keys in set order.
enum KeyRefs<'a> {
    Int(std::slice::Iter<'a, i64>),
    Str(std::slice::Iter<'a, SmolStr>),
    Tuple(std::slice::Iter<'a, IndexTuple>),
}

impl<'a> Iterator for KeyRefs<'a> {
    type Item = IndexKeyRef<'a>;

    #[inline]
    fn next(&mut self) -> Option<IndexKeyRef<'a>> {
        match self {
            Self::Int(it) => it.next().map(|&v| IndexKeyRef::Int(v)),
            Self::Str(it) => it.next().map(|s| IndexKeyRef::Str(s.as_str())),
            Self::Tuple(it) => it.next().map(|t| IndexKeyRef::Tuple(t)),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }
}

impl DoubleEndedIterator for KeyRefs<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        match self {
            Self::Int(it) => it.next_back().map(|&v| IndexKeyRef::Int(v)),
            Self::Str(it) => it.next_back().map(|s| IndexKeyRef::Str(s.as_str())),
            Self::Tuple(it) => it.next_back().map(|t| IndexKeyRef::Tuple(t)),
        }
    }
}

impl ExactSizeIterator for KeyRefs<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Int(it) => it.len(),
            Self::Str(it) => it.len(),
            Self::Tuple(it) => it.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(set: &SetData) -> &'static str {
        if set.axes().is_some() {
            return "dense";
        }
        match set.lookup() {
            Lookup::Slots(_) => "slots",
            Lookup::Hash { .. } => "hash",
        }
    }

    fn check_positions<K>(set: &Set<K>, by_operand: bool) {
        assert_eq!(set.data.operands.is_some(), by_operand, "{set:?}");
        for (position, key) in set.iter().enumerate() {
            assert_eq!(set.data.position((&key).into()), Some(position), "{key:?}");

            let parts = key.as_tuple().unwrap();
            let longer: Vec<_> = parts.iter().cloned().chain([IndexKey::Int(0)]).collect();
            assert_eq!(set.data.position(IndexKeyRef::Tuple(&longer)), None);
            assert_eq!(set.data.position(IndexKeyRef::Tuple(&parts[1..])), None);
            for changed in 0..parts.len() {
                let mut parts = parts.to_vec();
                parts[changed] = "absent".into();
                assert_eq!(set.data.position(IndexKeyRef::Tuple(&parts)), None);
            }
        }
        for absent in [IndexKeyRef::Int(0), IndexKeyRef::Str("a"), IndexKeyRef::Tuple(&[])] {
            assert_eq!(set.data.position(absent), None);
        }
        assert!(!by_operand || set.data.lookup.get().is_none());
    }

    #[test]
    fn products_are_looked_up_by_operand() {
        let sites = Set::strings(["a", "b", "c"]);
        let gaps = Set::from_ints([5, -2, 40]);
        let days = Set::range(1..4usize);
        let none = Set::strings(Vec::<SmolStr>::new());

        check_positions(&(&sites * &sites), true);
        check_positions(&(&sites * &days), true);
        check_positions(&(&days * &gaps), true);
        check_positions(&(&(&days * &sites) * &gaps), true);
        check_positions(&(&days * &(&sites * &gaps)), true);
        check_positions(&(&(&sites * &days) * &(&days * &sites)), true);
        check_positions(
            &(&(&sites * &days).filter_typed(|(s, d)| s != "b" || d == 2) * &gaps),
            true,
        );
        check_positions(&(&sites * &none), true);
        check_positions(&(&none * &sites), true);
    }

    #[test]
    fn other_sets_of_tuples_are_looked_up_by_key() {
        let sites = Set::strings(["a", "b", "c"]);
        let pairs = &sites * &sites;
        check_positions(&pairs.filter_typed(|(s, t)| s != t), false);
        check_positions(&pairs.clone().into_filter_typed(|(s, t)| s != t), false);

        let nested: Set<(IndexKey, IndexKey)> =
            Set::tuples([vec![IndexKey::Int(1), IndexKey::from((2i64, 3i64))]]);
        check_positions(&Set::product(&sites, &nested), false);
        let mixed: Set<(IndexKey, IndexKey)> = Set::tuples([
            vec![IndexKey::Int(1), IndexKey::Int(2)],
            vec![IndexKey::Int(1), IndexKey::Int(2), IndexKey::Int(3)],
        ]);
        check_positions(&Set::product(&sites, &mixed), false);

        let repeated = &Set::strings(["a", "a"]) * &sites;
        assert!(repeated.data.operands.is_none());

        let key = IndexKey::from(("a", "b"));
        assert_eq!(repeated.data.position((&key).into()), Some(4));
    }

    #[test]
    fn integer_sets_pick_the_cheapest_lookup() {
        assert_eq!(kind(Set::range(0..4).data()), "dense");
        assert_eq!(kind(Set::from_ints([3, 4, 5]).data()), "dense");
        assert_eq!(kind(Set::from_ints([0, 2, 4]).data()), "slots");
        assert_eq!(kind(Set::from_ints([2, 1, 0]).data()), "slots");

        let dup = Set::from_ints([5, 6, 5]);
        assert_eq!(kind(dup.data()), "hash");
        assert_eq!(dup.data().position(IndexKeyRef::Int(5)), Some(2));
        let rejected = std::panic::catch_unwind(|| dup.data().assert_distinct_keys());
        assert!(rejected.is_err());
        Set::from_ints([0, 2, 4]).data().assert_distinct_keys();
        Set::strings(["a", "b"]).data().assert_distinct_keys();
        assert_eq!(kind(Set::from_ints([0, 1_000]).data()), "hash");
        assert_eq!(kind(Set::from_ints(Vec::<i64>::new()).data()), "hash");
        assert_eq!(Set::from_ints(Vec::<i64>::new()).data().position(IndexKeyRef::Int(0)), None);
    }

    #[test]
    fn filtering_keeps_dense_runs_dense() {
        let r = Set::range(0..10);
        assert_eq!(
            r.filter_ref(|k| k.as_i64() >= Some(3)).axes(),
            Some(&[Axis { start: 3, len: 7 }][..])
        );
        assert_eq!(r.filter_ref(|k| k.as_i64() != Some(5)).axes(), None);
        assert_eq!(r.filter_ref(|_| false).axes(), None);

        let s = Set::from_ints([9, 1, 2, 3]);
        assert_eq!(
            s.filter_ref(|k| k.as_i64() < Some(9)).axes(),
            Some(&[Axis { start: 1, len: 3 }][..])
        );
        assert_eq!(s.into_filter_ref(|k| k.as_i64() != Some(2)).axes(), None);
    }

    #[test]
    fn edge_integer_runs() {
        let top = Set::from_ints([i64::MAX - 1, i64::MAX]);
        assert_eq!(top.axes(), Some(&[Axis { start: i64::MAX - 1, len: 2 }][..]));
        assert_eq!(top.data().position(IndexKeyRef::Int(i64::MAX)), Some(1));
        assert_eq!(Set::from_ints([1, 1, 2]).axes(), None);
        assert_eq!(Set::range(5..5).axes(), None);
        assert_eq!(
            Set::from_ints([i64::MIN, i64::MAX]).data().position(IndexKeyRef::Int(i64::MAX)),
            Some(1)
        );
    }

    #[test]
    fn key_refs_hash_compare_and_display_like_owned_keys() {
        fn fx(k: impl Hash) -> u64 {
            let mut h = FxHasher::default();
            k.hash(&mut h);
            h.finish()
        }

        let keys = [
            IndexKey::Int(-4),
            IndexKey::from("long_named_index_that_spills_to_heap"),
            IndexKey::from(("nyc", 3_usize)),
        ];
        for key in &keys {
            let r = IndexKeyRef::from(key);
            assert_eq!(fx(r), fx(key));
            assert_eq!(hash_key(r), fx(key));
            assert_eq!(r, *key);
            assert_eq!(*key, r);
            assert_eq!(r.into_owned(), *key);
        }
        assert_eq!(IndexKeyRef::from(&keys[2]).to_string(), "nyc,3");
        assert_eq!(IndexKeyRef::from(&keys[0]).to_string(), "-4");
        assert_eq!(IndexKeyRef::from(&keys[1]), "long_named_index_that_spills_to_heap");
        assert_eq!(IndexKeyRef::from(7_usize), IndexKey::Int(7));
    }

    #[test]
    fn hashed_lookup_finds_every_string_and_tuple_key() {
        let s = Set::strings(["a", "long_named_index_that_spills_to_heap", "c"]);
        let pairs = &s * &Set::from_ints([7, 9]);
        for set in [s.data(), pairs.data()] {
            assert_eq!(kind(set), "hash");
            for (position, key) in set.key_refs().enumerate() {
                assert_eq!(set.position(key), Some(position));
                assert_eq!(set.position((&key.into_owned()).into()), Some(position));
            }

            assert_eq!(set.position(IndexKeyRef::Int(0)), None);
        }

        let missing = IndexKey::from(("a", 8_usize));
        assert_eq!(pairs.data().position((&missing).into()), None);
        assert_eq!(pairs.data().position_coords_by_lookup(&[7]), None);
    }

    #[test]
    fn distinct_products_and_filters_skip_the_hashed_check() {
        let names = Set::strings(["a", "b", "c"]);
        let pairs = &names * &Set::from_ints([7, 9]);
        let kept = pairs.filter_ref(|k| k.as_tuple().is_some_and(|t| t[1] != IndexKey::Int(9)));
        for set in [&pairs, &kept] {
            set.data().assert_distinct_keys();
            assert!(set.data().lookup.get().is_none());
        }

        let repeated = &Set::strings(["a", "a"]) * &Set::range(0..2);
        assert!(!repeated.data().keys_distinct());

        // Mixed-arity left keys can flatten to the same tuple: (1)+(2,3) == (1,2)+(3).
        let ints = |v: &[i64]| v.iter().map(|&i| IndexKey::Int(i)).collect::<IndexTuple>();
        let left = Set::<IndexKey>::tuples([ints(&[1]), ints(&[1, 2])]);
        let right = Set::<IndexKey>::tuples([ints(&[2, 3]), ints(&[3])]);
        assert!(!(&left * &right).data().keys_distinct());
    }

    #[test]
    fn clones_share_one_payload_and_lookup() {
        let s = Set::from_ints([0, 2, 4]);
        let t = s.clone();
        assert!(Arc::ptr_eq(s.data(), t.data()));
        assert_eq!(kind(s.data()), "slots");
        assert!(t.data().lookup.get().is_some());
    }

    #[test]
    fn typed_decode_from_refs_matches_owned_decode() {
        let set = &(&Set::strings(["p", "q"]) * &Set::range(0..2)) * &Set::from_ints([-1, 5]);
        for key in set.data().key_refs() {
            let owned = key.into_owned();
            assert_eq!(
                <(String, usize, i64)>::from_key_ref(key),
                <(String, usize, i64)>::from_index_key(&owned)
            );
            assert_eq!(IndexKey::from_key_ref(key), owned);
        }
    }
}
