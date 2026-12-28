//! Name lookup.

use std::collections::hash_map::{Entry, VacantEntry};
use std::sync::Arc;

use rustc_hash::FxHashMap;
use smol_str::SmolStr;

use crate::set::SetData;

/// Base name and index set of a family whose members are named `base[key]`.
pub(crate) type FamilyKeys<'a> = (&'a str, &'a Arc<SetData>);

/// Families registered without hashing their names.
///
/// Two names can only be equal if the text before their first `[` is.
#[derive(Clone, Default)]
pub(crate) struct FamilyNames {
    families: FxHashMap<SmolStr, Family>,
    hashed_bases: BaseFilter,
}

#[derive(Clone)]
struct Family {
    set: Arc<SetData>,
    first: u32,
}

impl FamilyNames {
    /// Whether each name in the family is known to be unique across keys and
    /// distinct from all registered names.
    pub(crate) fn can_defer(&self, (base, set): FamilyKeys<'_>) -> bool {
        !base.contains('[')
            && !self.families.contains_key(base)
            && !self.hashed_bases.may_contain(base)
            && set.renders_distinct_names()
    }

    /// Register a family accepted by [`Self::can_defer`].
    pub(crate) fn defer(&mut self, (base, set): FamilyKeys<'_>, first: u32) {
        let previous = self.families.insert(base.into(), Family { set: Arc::clone(set), first });
        debug_assert!(previous.is_none(), "deferred family {base:?} reuses a base name");
    }

    /// Record a name that is hashed elsewhere, so no later family defers past it.
    #[inline]
    pub(crate) fn record(&mut self, name: &str) {
        self.hashed_bases.insert(name);
    }

    /// Index of the named member of a deferred family.
    #[inline]
    pub(crate) fn get(&self, name: &str) -> Option<u32> {
        if self.families.is_empty() { None } else { self.find(name) }
    }

    fn find(&self, name: &str) -> Option<u32> {
        let (base, rest) = name.split_once('[')?;
        let family = self.families.get(base)?;
        let position = family.set.position_by_text(rest.strip_suffix(']')?)?;

        Some(family.first + u32::try_from(position).expect("checked member count"))
    }
}

/// Approximate set of base names.
#[derive(Clone, Default)]
struct BaseFilter([u64; 16]);

impl BaseFilter {
    /// Word and bit for the text before the first `[`, and whether there is one.
    #[inline]
    fn slot(name: &str) -> (usize, u64, bool) {
        let mut hash = 0u32;
        let mut bracket = false;
        for &byte in name.as_bytes() {
            if byte == b'[' {
                bracket = true;
                break;
            }

            hash = (hash ^ u32::from(byte)).wrapping_mul(0x9E37_79B1).rotate_left(15);
        }

        ((hash >> 6) as usize % 16, 1 << (hash % 64), bracket)
    }

    /// Insert the base of a name. Names without one are ignored.
    #[inline]
    fn insert(&mut self, name: &str) {
        let (word, bit, bracket) = Self::slot(name);
        if bracket {
            self.0[word] |= bit;
        }
    }

    fn may_contain(&self, base: &str) -> bool {
        let (word, bit, _) = Self::slot(base);
        self.0[word] & bit != 0
    }
}

/// Indices of variables or parameters by name.
#[derive(Clone, Default)]
pub(crate) struct NameIndex {
    entries: FxHashMap<SmolStr, u32>,
    families: FamilyNames,
}

impl NameIndex {
    pub(crate) fn get(&self, name: &str) -> Option<u32> {
        self.entries.get(name).copied().or_else(|| self.families.get(name))
    }

    /// Reserve space for additional hashed names.
    pub(crate) fn reserve(&mut self, additional: usize) {
        self.entries.reserve(additional);
    }

    /// The entry for a new name, or `None` if it is registered.
    #[inline]
    pub(crate) fn vacant(&mut self, name: &SmolStr) -> Option<VacantEntry<'_, SmolStr, u32>> {
        if self.families.get(name).is_some() {
            return None;
        }
        let Entry::Vacant(entry) = self.entries.entry(name.clone()) else { return None };
        self.families.record(name);
        Some(entry)
    }

    /// Register a batch numbered from `first`, or nothing if a name is rejected.
    ///
    /// # Panics
    /// Panics if a name is registered or occurs more than once.
    pub(crate) fn insert_batch<'n>(
        &mut self,
        family: Option<FamilyKeys<'_>>,
        names: impl ExactSizeIterator<Item = &'n SmolStr> + Clone,
        first: usize,
        kind: &str,
    ) {
        let Some(last_offset) = names.len().checked_sub(1) else { return };
        u32::try_from(first + last_offset).expect("checked member count");

        if let Some(family) = family.filter(|&family| self.families.can_defer(family)) {
            self.families.defer(family, u32::try_from(first).expect("checked member count"));
            return;
        }

        self.entries.reserve(names.len());
        for (offset, name) in names.clone().enumerate() {
            if let Some(entry) = self.vacant(name) {
                entry.insert(u32::try_from(first + offset).expect("checked member count"));
                continue;
            }

            let repeated = self.get(name).is_some_and(|index| index as usize >= first);
            for added in names.take(offset) {
                self.entries.remove(added);
            }

            assert!(!repeated, "{kind} name {name:?} occurs more than once");
            panic!("{kind} name {name:?} already registered");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use smol_str::SmolStr;

    use super::NameIndex;
    use crate::prelude::*;
    use crate::{IndexKey, SemanticConstraintId};

    fn panic_message(attempt: impl FnOnce()) -> String {
        let panic = catch_unwind(AssertUnwindSafe(attempt)).expect_err("name must be rejected");
        panic.downcast_ref::<String>().cloned().unwrap_or_default()
    }

    fn family<K>(model: &Model, base: &str, set: &Set<K>) {
        drop(model.__untyped_indexed_var(base, set).build());
    }

    fn scalar(model: &Model, name: &str) {
        model.__untyped_var(name).build();
    }

    fn deferred(model: &Model, base: &str) -> bool {
        model.var_names.borrow().families.families.contains_key(base)
    }

    fn id(model: &Model, name: &str) -> Option<u32> {
        model.variable_id(name).map(|id| id.0)
    }

    #[test]
    fn members_are_found_by_their_exact_names() {
        let ints = Set::range(0..3usize);
        let gaps = Set::from_ints((-20..20).filter(|i| i % 7 == 0));
        let strings = Set::strings(["a", "b,c", "d]", "e[1]", "", "1"]);
        let plain = Set::strings(["p", "", "q]", "1"]);
        let model = Model::untyped("lookup");
        scalar(&model, "first");
        family(&model, "x", &ints);
        family(&model, "gaps", &gaps);
        family(&model, "s", &strings);
        family(&model, "grid", &(&ints * &ints));
        family(&model, "mixed", &(&ints * &plain));
        family(&model, "", &(&(&plain * &gaps) * &ints));
        for base in ["x", "gaps", "s", "grid", "mixed", ""] {
            assert!(deferred(&model, base), "{base}");
        }

        for (index, variable) in model.variables().iter().enumerate() {
            let found = id(&model, &variable.name);
            assert_eq!(found, Some(u32::try_from(index).unwrap()), "{}", variable.name);
        }
        for absent in [
            "x",
            "x[",
            "x[]",
            "x[3]",
            "x[01]",
            "x[+1]",
            "x[-0]",
            "x[ 1]",
            "x[1",
            "x[1]]",
            "x[1,1]",
            "x[99999999999999999999]",
            "gaps[-07]",
            "gaps[1]",
            "s[c]",
            "grid[1]",
            "grid[1,1,1]",
            "grid[1,01]",
            "grid[1,3]",
            "grid[,]",
            "mixed[1]",
            "mixed[p,1]",
            "mixed[1,r]",
            "y[0]",
            "[0]",
            "[]",
            "",
        ] {
            assert_eq!(id(&model, absent), None, "{absent}");
        }
    }

    #[test]
    fn duplicates_are_rejected_in_every_order_without_changing_the_model() {
        let keys = Set::range(0..4usize);
        let registered = "variable name \"x[2]\" already registered";

        let model = Model::untyped("family first");
        family(&model, "x", &keys);
        assert!(
            panic_message(|| scalar(&model, "x[2]")).contains("\"x[2]\" is already registered")
        );
        assert!(panic_message(|| family(&model, "x", &Set::range(2..6usize))).contains(registered));
        assert_eq!(model.num_variables(), 4);
        assert_eq!(id(&model, "x[5]"), None);

        scalar(&model, "x[7]");
        family(&model, "x", &Set::range(8..10usize));
        assert_eq!(
            ["x[3]", "x[7]", "x[9]"].map(|name| id(&model, name)),
            [Some(3), Some(4), Some(6)]
        );
        assert!(panic_message(|| family(&model, "x", &Set::range(9..12usize))).contains("x[9]"));

        let model = Model::untyped("scalar first");
        scalar(&model, "x[2]");
        assert!(panic_message(|| family(&model, "x", &keys)).contains(registered));
        assert_eq!(model.num_variables(), 1);
        assert_eq!(["x[1]", "x[2]"].map(|name| id(&model, name)), [None, Some(0)]);

        family(&model, "x", &Set::range(3..5usize));
        assert!(!deferred(&model, "x"));
        assert_eq!(id(&model, "x[4]"), Some(2));
    }

    #[test]
    fn batches_may_end_at_the_final_id() {
        let first = usize::try_from(u32::MAX).unwrap();
        let set = Set::range(0..1usize);
        let name = SmolStr::new("x[0]");
        for family in [None, Some(("x", set.data()))] {
            let mut index = NameIndex::default();
            index.insert_batch(family, std::iter::once(&name), first, "variable");
            assert_eq!(index.families.families.contains_key("x"), family.is_some());
            assert_eq!(index.get("x[0]"), Some(u32::MAX));
        }
    }

    #[test]
    fn ambiguous_names_are_not_deferred() {
        let tuple = |parts: &[IndexKey]| parts.to_vec().into_boxed_slice();
        let (one, two) = (IndexKey::Int(1), IndexKey::Int(2));
        let text = |text: &str| IndexKey::Str(text.into());
        let nested = |parts: &[IndexKey]| IndexKey::Tuple(tuple(parts));
        let ambiguous = [
            [tuple(&[one.clone(), two.clone()]), tuple(&[text("1"), two.clone()])],
            [tuple(&[text("a,b"), text("c")]), tuple(&[text("a"), text("b,c")])],
            [tuple(&[text("1,2")]), tuple(&[one.clone(), two.clone()])],
            [
                tuple(&[one.clone(), nested(&[two.clone(), one.clone()])]),
                tuple(&[nested(&[one.clone(), two.clone()]), one.clone()]),
            ],
        ];
        for keys in ambiguous {
            let model = Model::untyped("ambiguous");
            let set: Set = Set::tuples(keys.clone());
            let message = panic_message(|| family(&model, "x", &set));
            assert!(message.contains("occurs more than once"), "{keys:?}: {message}");
            assert_eq!(model.num_variables(), 0);
        }

        for bracket_first in [true, false] {
            let model = Model::untyped("bracket");
            let families = [("x[0]", Set::strings(["1"])), ("x", Set::strings(["0][1"]))];
            let (first, second) = if bracket_first { (0, 1) } else { (1, 0) };
            family(&model, families[first].0, &families[first].1);
            let message = panic_message(|| family(&model, families[second].0, &families[second].1));
            assert!(message.contains("\"x[0][1]\" already registered"), "{message}");
        }
    }

    #[test]
    fn lookups_change_no_revision_and_forks_stay_independent() {
        let model = Model::untyped("fork");
        family(&model, "x", &Set::range(0..3usize));
        let early = model.fork();
        let revision = model.var_names.revision();
        assert_eq!(id(&model, "x[1]"), Some(1));
        assert_eq!(model.var_names.revision(), revision);

        let late = model.fork();
        family(&late, "y", &Set::range(0..2usize));
        for fork in [&early, &late] {
            assert_eq!(id(fork, "x[2]"), Some(2));
            assert!(panic_message(|| scalar(fork, "x[0]")).contains("x[0]"));
        }
        assert_eq!(id(&late, "y[1]"), Some(4));
        assert_eq!(id(&model, "y[1]"), None);
    }

    #[test]
    fn parameters_are_found_and_checked() {
        let model = Model::untyped("parameters");
        let keys = Set::range(0..3usize);
        let _ = model.__indexed_param("p", &keys, |i: usize| if i == 1 { 5.0 } else { 0.0 });
        assert_eq!(
            model.param_value(model.parameter_id("p[1]").unwrap()).to_bits(),
            5.0f64.to_bits()
        );
        assert!(model.parameter_id("p[3]").is_none());

        let again = panic_message(|| drop(model.__indexed_param("p", &keys, |_: usize| 0.0)));
        assert!(again.contains("parameter name \"p[0]\" already registered"), "{again}");
        assert!(panic_message(|| _ = model.__param("p[2]", 0.0)).contains("p[2]"));
    }

    #[test]
    fn rows_share_names_only_across_registries() {
        let rows = 2_000usize;
        for cones_first in [false, true] {
            let model = Model::untyped("rows");
            variable!(model, x[i in 0..rows]);
            variable!(model, t >= 0.0);
            let scalars = || drop(constraint!(model, c[i in 0..rows], x[i] <= 1.0));
            let cones = || {
                soc_constraint!(model, c[i in 0..3usize], [x[i]] <= t);
            };
            if cones_first {
                cones();
                scalars();
            } else {
                scalars();
                cones();
            }

            let is_deferred =
                model.semantic_names.borrow().families_for_test().families.contains_key("c");
            assert_eq!(is_deferred, !cones_first);
            assert_eq!(model.constraint_id("c[1999]").map(|id| id.0), Some(1_999));
            assert_eq!(model.constraint_id("c[1]").map(|id| id.0), Some(1));
            assert_eq!(model.soc_constraint_id("c[1]").map(|id| id.0), Some(1));
            assert!(model.contains_constraint_name("c[7]"));
            assert!(!model.contains_constraint_name("c[2000]"));
            assert!(model.constraint_handle("c[1]").is_none());
            assert!(model.constraint_handle("c[7]").is_some());

            let ids: Vec<_> = model.semantic_names.borrow().ids("c[2]").collect();
            let mut expected: Vec<SemanticConstraintId> =
                vec![crate::ConstraintId(2).into(), crate::SocConstraintId(2).into()];
            if cones_first {
                expected.reverse();
            }
            assert_eq!(ids, expected);

            let count = model.num_constraints();
            for message in [
                panic_message(scalars),
                panic_message(cones),
                panic_message(|| {
                    model.__add_constraint("c[5]", x[0usize].ge(0.0));
                }),
            ] {
                assert!(message.contains("already registered"), "{message}");
            }
            assert_eq!(model.num_constraints(), count);
        }
    }
}
