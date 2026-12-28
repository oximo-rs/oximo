use std::marker::PhantomData;
use std::ops::Index;
use std::sync::Arc;

use oximo_expr::{Expr, ModelId};

use crate::constraint::{ConstraintHandle, RangeConstraintHandles};
use crate::indicator::{IndicatorConstraintHandle, RangeIndicatorConstraintHandles};
use crate::set::{
    Axis, FromIndexKey, IndexKey, IndexKeyRef, LookupKey, SetData, grid_offset, grid_offset_coords,
};

/// Owned, ordered IDs over a shared set.
#[derive(Clone)]
struct ConstraintFamilyStorage<T> {
    values: Vec<T>,
    set: Arc<SetData>,
}

impl<T: Copy> ConstraintFamilyStorage<T> {
    fn new(set: &Arc<SetData>, values: impl IntoIterator<Item = T>) -> Self {
        let values: Vec<T> = values.into_iter().collect();
        assert_eq!(values.len(), set.len(), "constraint family value count must match its set");
        set.assert_distinct_keys();
        Self { values, set: Arc::clone(set) }
    }

    fn get(&self, key: IndexKeyRef<'_>) -> Option<T> {
        self.set.position(key).map(|position| self.values[position])
    }

    fn entries(&self) -> impl Iterator<Item = (IndexKeyRef<'_>, T)> + '_ {
        self.set.key_refs().zip(self.values.iter().copied())
    }
}

impl<T: Copy + std::fmt::Debug> std::fmt::Debug for ConstraintFamilyStorage<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.entries()).finish()
    }
}

macro_rules! constraint_family {
    ($(#[$doc:meta])* $name:ident, $value:ty) => {
        $(#[$doc])*
        pub struct $name<K = IndexKey> {
            storage: ConstraintFamilyStorage<$value>,
            _marker: PhantomData<fn() -> K>,
        }

        impl<K> Clone for $name<K> {
            fn clone(&self) -> Self {
                Self { storage: self.storage.clone(), _marker: PhantomData }
            }
        }

        impl<K> std::fmt::Debug for $name<K> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($name)).field("entries", &self.storage).finish()
            }
        }

        impl<K> $name<K> {
            pub(crate) fn new(set: &Arc<SetData>, values: impl IntoIterator<Item = $value>) -> Self {
                Self { storage: ConstraintFamilyStorage::new(set, values), _marker: PhantomData }
            }

            /// Number of domain entries (not the number of lowered rows).
            pub fn len(&self) -> usize {
                self.storage.values.len()
            }

            pub fn is_empty(&self) -> bool {
                self.storage.values.is_empty()
            }

            /// Look up an entry, returning `None` for missing or filtered-out keys.
            pub fn get(&self, key: impl LookupKey) -> Option<$value> {
                key.with_key(|key| self.storage.get(key))
            }
        }

        impl<K: FromIndexKey> $name<K> {
            /// Iterate typed keys and copied IDs in the original domain order.
            pub fn iter(&self) -> impl Iterator<Item = (K, $value)> + '_ {
                self.storage.entries().map(|(key, value)| (K::from_key_ref(key), value))
            }
        }
    };
}

/// Indexed typed constraints in domain order.
pub struct IndexedConstraint<K = IndexKey, F = crate::semantic::Erased, S = crate::semantic::Erased>
{
    storage: ConstraintFamilyStorage<ConstraintHandle<F, S>>,
    _marker: PhantomData<fn() -> K>,
}

impl<K, F, S> Clone for IndexedConstraint<K, F, S> {
    fn clone(&self) -> Self {
        Self { storage: self.storage.clone(), _marker: PhantomData }
    }
}

impl<K, F, S> std::fmt::Debug for IndexedConstraint<K, F, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndexedConstraint").field("entries", &self.storage).finish()
    }
}

impl<K, F, S> IndexedConstraint<K, F, S> {
    pub(crate) fn new(
        set: &Arc<SetData>,
        values: impl IntoIterator<Item = ConstraintHandle<F, S>>,
    ) -> Self {
        Self { storage: ConstraintFamilyStorage::new(set, values), _marker: PhantomData }
    }

    pub fn len(&self) -> usize {
        self.storage.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.storage.values.is_empty()
    }

    pub fn get(&self, key: impl LookupKey) -> Option<ConstraintHandle<F, S>> {
        key.with_key(|key| self.storage.get(key))
    }
}

impl<K: FromIndexKey, F, S> IndexedConstraint<K, F, S> {
    pub fn iter(&self) -> impl Iterator<Item = (K, ConstraintHandle<F, S>)> + '_ {
        self.storage.entries().map(|(key, value)| (K::from_key_ref(key), value))
    }
}

/// Owned handles returned by an indexed single-relation indicator declaration.
#[derive(Clone, Debug)]
pub struct IndexedIndicatorConstraint<K = IndexKey> {
    storage: ConstraintFamilyStorage<IndicatorConstraintHandle>,
    _marker: PhantomData<fn() -> K>,
}

impl<K> IndexedIndicatorConstraint<K> {
    pub(crate) fn new(set: &Arc<SetData>, values: Vec<IndicatorConstraintHandle>) -> Self {
        Self { storage: ConstraintFamilyStorage::new(set, values), _marker: PhantomData }
    }
    pub fn len(&self) -> usize {
        self.storage.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.storage.values.is_empty()
    }

    pub fn get(&self, key: impl LookupKey) -> Option<IndicatorConstraintHandle> {
        key.with_key(|key| self.storage.get(key))
    }
}

impl<K: FromIndexKey> IndexedIndicatorConstraint<K> {
    pub fn iter(&self) -> impl Iterator<Item = (K, IndicatorConstraintHandle)> + '_ {
        self.storage.entries().map(|(key, value)| (K::from_key_ref(key), value))
    }
}

/// Owned handles returned by an indexed two-sided indicator declaration.
#[derive(Clone, Debug)]
pub struct IndexedRangeIndicatorConstraint<K = IndexKey> {
    storage: ConstraintFamilyStorage<RangeIndicatorConstraintHandles>,
    _marker: PhantomData<fn() -> K>,
}

impl<K> IndexedRangeIndicatorConstraint<K> {
    pub(crate) fn new(set: &Arc<SetData>, values: Vec<RangeIndicatorConstraintHandles>) -> Self {
        Self { storage: ConstraintFamilyStorage::new(set, values), _marker: PhantomData }
    }
    pub fn len(&self) -> usize {
        self.storage.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.storage.values.is_empty()
    }

    pub fn get(&self, key: impl LookupKey) -> Option<RangeIndicatorConstraintHandles> {
        key.with_key(|key| self.storage.get(key))
    }
}

impl<K: FromIndexKey> IndexedRangeIndicatorConstraint<K> {
    pub fn iter(&self) -> impl Iterator<Item = (K, RangeIndicatorConstraintHandles)> + '_ {
        self.storage.entries().map(|(key, value)| (K::from_key_ref(key), value))
    }
}

constraint_family!(
    /// Owned handle returned by an indexed two-sided range `constraint!` declaration.
    ///
    /// Each key maps to one interval ID or separate lower/upper IDs. Entries can
    /// have different lowering forms within the same family.
    IndexedRangeConstraint,
    RangeConstraintHandles
);

mod sealed {
    pub trait Sealed {}
}

/// Marker selecting which kind of indexed family an [`IndexedFamily`] is.
///
/// Sealed implementation detail: implemented only for [`VarFamily`] and
/// [`ParamFamily`]. It exists so [`IndexedVar`] and [`IndexedParam`] are distinct
/// types (only a parameter family can be re-bound) while sharing one
/// implementation.
#[doc(hidden)]
pub trait Family: sealed::Sealed {
    type Degree: oximo_expr::LeafDegree;
    /// Type name used in [`Debug`](std::fmt::Debug) output.
    const NAME: &'static str;
}

/// Marker for an indexed family of decision variables ([`IndexedVar`]).
#[doc(hidden)]
#[derive(Debug)]
pub struct VarFamily;

/// Marker for an indexed family of parameters ([`IndexedParam`]).
#[doc(hidden)]
#[derive(Debug)]
pub struct ParamFamily;

impl sealed::Sealed for VarFamily {}
impl sealed::Sealed for ParamFamily {}
impl Family for VarFamily {
    type Degree = oximo_expr::VariableDegree;
    const NAME: &'static str = "IndexedVar";
}
impl Family for ParamFamily {
    type Degree = oximo_expr::ParameterDegree;
    const NAME: &'static str = "IndexedParam";
}

/// Indexed family: maps an `IndexKey` to a single-element `Expr` (a variable or a
/// parameter), tagged with the key type `K` its domain decodes to and the family
/// kind `F`.
///
/// You normally name this through the [`IndexedVar`]/[`IndexedParam`] aliases,
/// constructed by the indexed form of the `variable!`/`param!` macros.
///
/// The family stores only its values, in domain order, and shares its keys and
/// key lookup with the [`Set`](crate::Set) it was built over.
pub struct IndexedFamily<'a, K = IndexKey, F: Family = VarFamily> {
    pub(crate) data: Vec<Expr<'a, F::Degree>>,
    /// Copy of the set's grid axes, so dense indexing (`x[i]`, `x.at([i, j])`)
    /// reads them without first going through the shared set.
    axes: Option<Box<[Axis]>>,
    pub(crate) set: Arc<SetData>,
    pub(crate) model_id: ModelId,
    pub(crate) _marker: PhantomData<fn() -> (K, F)>,
}

/// Indexed family of decision variables; see [`IndexedFamily`].
pub type IndexedVar<'a, K = IndexKey> = IndexedFamily<'a, K, VarFamily>;

/// Indexed family of re-bindable parameters; see [`IndexedFamily`].
///
/// Re-bind a single entry with [`Model::set_param_idx`](crate::ModelCore::set_param_idx).
pub type IndexedParam<'a, K = IndexKey> = IndexedFamily<'a, K, ParamFamily>;

impl<'a, K, F: Family> Clone for IndexedFamily<'a, K, F> {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            axes: self.axes.clone(),
            set: Arc::clone(&self.set),
            model_id: self.model_id,
            _marker: PhantomData,
        }
    }
}

impl<'a, K, F: Family> std::fmt::Debug for IndexedFamily<'a, K, F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct(F::NAME).field("len", &self.len()).field("dense", &self.is_dense()).finish()
    }
}

impl<'a, K, F: Family> IndexedFamily<'a, K, F> {
    /// Family over `set` with one value per key, in set order.
    pub(crate) fn new(
        set: &Arc<SetData>,
        data: Vec<Expr<'a, F::Degree>>,
        model_id: ModelId,
    ) -> Self {
        assert_eq!(data.len(), set.len(), "indexed family value count must match its set");
        set.assert_distinct_keys();
        Self {
            data,
            axes: set.axes().map(Box::from),
            set: Arc::clone(set),
            model_id,
            _marker: PhantomData,
        }
    }

    /// Identity of the model that created this indexed family.
    #[must_use]
    pub const fn model_id(&self) -> ModelId {
        self.model_id
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the domain is a dense integer grid (a contiguous range, or a
    /// product of those), so keys map to offsets arithmetically.
    pub fn is_dense(&self) -> bool {
        self.axes.is_some()
    }

    /// Per-axis lengths when stored densely, else `None`.
    pub fn shape(&self) -> Option<Box<[usize]>> {
        self.axes.as_deref().map(|axes| axes.iter().map(|a| a.len).collect())
    }

    /// Iterate `(key, value)` pairs in domain order. Keys are borrowed from the
    /// set.
    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = (IndexKeyRef<'_>, &Expr<'a, F::Degree>)> + DoubleEndedIterator + '_
    {
        self.set.key_refs().zip(self.data.iter())
    }

    /// Look up an entry by any [`LookupKey`].
    pub fn get(&self, key: impl LookupKey) -> Option<Expr<'a, F::Degree>> {
        key.with_key(|key| self.position(key)).map(|position| self.data[position])
    }

    #[expect(
        clippy::inline_always,
        reason = "dense `x[i]` hot path; the lookup case is out of line"
    )]
    #[inline(always)]
    fn position(&self, key: IndexKeyRef<'_>) -> Option<usize> {
        match &self.axes {
            Some(axes) => grid_offset(axes, key),
            None => self.set.position_by_lookup(key),
        }
    }

    /// Zero-allocation typed index by integer coordinates.
    /// On a dense family this maps straight to a flat offset with no
    /// `IndexKey` built. On a sparse family it falls back to building a key.
    ///
    /// # Panics
    /// Panics if the coordinates are out of range/not present.
    pub fn at<const N: usize>(&self, coords: [usize; N]) -> Expr<'a, F::Degree> {
        *self.get_ref(&coords).expect("indexed family: coordinates not present")
    }

    /// Fallible form of [`Self::at`].
    pub fn get_at<const N: usize>(&self, coords: [usize; N]) -> Option<Expr<'a, F::Degree>> {
        self.get_ref(&coords).copied()
    }

    fn get_ref(&self, coords: &[usize]) -> Option<&Expr<'a, F::Degree>> {
        let position = match &self.axes {
            Some(axes) => grid_offset_coords(axes, coords),
            None => self.set.position_coords_by_lookup(coords),
        };
        position.map(|position| &self.data[position])
    }

    #[inline]
    fn entry(&self, key: impl LookupKey) -> &Expr<'a, F::Degree> {
        match key.with_key(|key| self.position(key)) {
            Some(position) => &self.data[position],
            None => key_not_present(),
        }
    }
}

#[cold]
#[inline(never)]
fn key_not_present() -> ! {
    panic!("indexed family: key not present")
}

impl<'a, K: FromIndexKey, F: Family> IndexedFamily<'a, K, F> {
    /// Iterate the family's entries with each key decoded to the typed `K`.
    pub fn keys(&self) -> impl Iterator<Item = (K, Expr<'a, F::Degree>)> + '_ {
        self.iter().map(|(k, e)| (K::from_key_ref(k), *e))
    }
}

impl<'a, K, F: Family, Q: LookupKey> Index<Q> for IndexedFamily<'a, K, F> {
    type Output = Expr<'a, F::Degree>;
    #[inline]
    fn index(&self, key: Q) -> &Self::Output {
        self.entry(key)
    }
}

impl<'a, K, F: Family, const N: usize> Index<[usize; N]> for IndexedFamily<'a, K, F> {
    type Output = Expr<'a, F::Degree>;
    fn index(&self, coords: [usize; N]) -> &Self::Output {
        self.get_ref(&coords).expect("indexed family: coordinates not present")
    }
}

#[cfg(test)]
mod tests {
    use crate::constraint::Relate;
    use crate::set::{IndexKey, IndexKeyRef, Set};
    use smol_str::SmolStr;
    use std::sync::Arc;

    #[test]
    fn families_over_one_set_share_its_keys_and_lookup() {
        let model = crate::Model::untyped("shared_set");
        let set = Set::strings(["a", "b", "c"]);
        let x = model.__untyped_indexed_var("x", &set).build();
        let p = model.__indexed_param("p", &set, |_: SmolStr| 1.0);
        assert!(Arc::ptr_eq(&x.set, &p.set));
        assert_eq!(
            x.iter().map(|(k, _)| k.into_owned()).collect::<Vec<_>>(),
            [IndexKey::from("a"), IndexKey::from("b"), IndexKey::from("c")]
        );
        assert_eq!(p.keys().map(|(k, _)| k).collect::<Vec<SmolStr>>(), ["a", "b", "c"]);
        assert!(x.set.lookup_built_for_test().is_some());
        assert!(p.get("b").is_some());

        let rows = model.__untyped_add_constraints_over("r", &set, |s: SmolStr| x[s].le(1.0));
        assert!(Arc::ptr_eq(&x.set, &rows.storage.set));
        assert_eq!(rows.get("b"), rows.iter().nth(1).map(|(_, id)| id));
        assert_eq!(
            x.get(IndexKey::from("c")).map(|e| e.id()),
            x.iter().last().map(|(_, e)| e.id())
        );
        assert_eq!(
            p.get(IndexKeyRef::from(&IndexKey::from("a"))).map(|e| e.id()),
            p.get("a").map(|e| e.id())
        );
    }
}
