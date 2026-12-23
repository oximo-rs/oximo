//! Dense-storage fast path for `IndexedVar` over integer-range grids.
//!
//! Range / product-of-range domains (and contiguous ascending `from_ints`/filtered
//! ranges) store densely; string, gapped `from_ints`, and non-contiguous
//! filtered families are sparse.

use oximo_core::prelude::*;

#[test]
fn range_family_is_dense_1d() {
    let m = Model::untyped("d1");
    variable!(m, x[i in 0..5] >= 0.0);
    assert!(x.is_dense());
    assert_eq!(x.shape().as_deref(), Some(&[5usize][..]));
    assert_eq!(x.len(), 5);
}

#[test]
fn product_family_is_dense_2d() {
    let m = Model::untyped("d2");
    variable!(m, b[i in 0..3, n in 0..4] >= 0.0);
    assert!(b.is_dense());
    assert_eq!(b.shape().as_deref(), Some(&[3usize, 4][..]));
    assert_eq!(b.len(), 12);

    // The universal key path, the `at` method, and the array `Index` all resolve
    // to the same scalar.
    for i in 0..3 {
        for n in 0..4 {
            let via_key = b[(i, n)];
            let via_at = b.at([i, n]);
            let via_arr = b[[i, n]];
            assert_eq!(via_key.var_id(), via_at.var_id());
            assert_eq!(via_key.var_id(), via_arr.var_id());
        }
    }
    assert!(b.get_at([3, 0]).is_none());
    assert!(b.get_at([0, 4]).is_none());
}

#[test]
fn range_inclusive_is_dense() {
    let m = Model::untyped("dinc");
    variable!(m, st[s in 0..2, n in 0..=3] >= 0.0);
    assert!(st.is_dense());
    assert_eq!(st.shape().as_deref(), Some(&[2usize, 4][..]));
    assert_eq!(st.len(), 8);
    assert_eq!(st[(1, 3)].var_id(), st.at([1, 3]).var_id());
    assert!(st.get_at([0, 4]).is_none());
}

#[test]
fn nonzero_start_offsets_correctly() {
    let m = Model::untyped("dstart");
    variable!(m, x[i in 2..5] >= 0.0);
    assert!(x.is_dense());
    assert_eq!(x.shape().as_deref(), Some(&[3usize][..]));
    // Coordinates are key values: `at([2])` and key `2` hit the same scalar.
    assert_eq!(x[2].var_id(), x.at([2]).var_id());
    assert_eq!(x[4].var_id(), x.get_at([4]).unwrap().var_id());
    assert!(x.get(5).is_none());
    assert!(x.get_at([5]).is_none());
}

#[test]
fn iter_and_keys_preserve_order_when_dense() {
    let m = Model::untyped("diter");
    variable!(m, x[i in 0..3] >= 0.0);
    // Dense iteration is deterministic and in key order.
    let got: Vec<i64> = x.iter().map(|(k, _)| k.as_i64().unwrap()).collect();
    assert_eq!(got, vec![0, 1, 2]);
    let typed: Vec<usize> = x.keys().map(|(k, _)| k).collect();
    assert_eq!(typed, vec![0, 1, 2]);
}

#[test]
fn string_family_is_sparse() {
    let m = Model::untyped("sstr");
    let plants = Set::strings(["a", "b", "c"]);
    variable!(m, x[p in plants] >= 0.0);
    assert!(!x.is_dense());
    assert_eq!(x.shape(), None);
    assert_eq!(x.len(), 3);
    assert!(x.get("a").is_some());
    assert!(x.get("z").is_none());
}

#[test]
fn sparse_from_ints_is_not_dense() {
    let m = Model::untyped("ssparse");
    let s = Set::from_ints(vec![0usize, 2, 4]);
    variable!(m, x[i in s] >= 0.0);
    assert!(!x.is_dense());
    assert_eq!(x.len(), 3);
    assert!(x.get(0).is_some());
    assert!(x.get(2).is_some());
    assert!(x.get(1).is_none());
}

#[test]
fn filtered_family_is_not_dense() {
    let m = Model::untyped("sfilter");
    variable!(m, x[i in 0..5 if i % 2 == 0] >= 0.0);
    // Filtering breaks contiguity, so the family falls back to sparse storage.
    assert!(!x.is_dense());
    assert_eq!(x.shape(), None);
    assert_eq!(x.len(), 3);
    assert_eq!(x[0].var_id(), x.get(0).unwrap().var_id());
    assert!(x.get(1).is_none());
}

#[test]
#[should_panic(expected = "key not present")]
fn dense_index_out_of_range_panics() {
    let m = Model::untyped("dpanic");
    variable!(m, b[i in 0..2, n in 0..2] >= 0.0);
    let _ = b[(2, 0)];
}

#[test]
fn contiguous_from_ints_is_dense() {
    for (keys, start) in
        [((0..5).collect::<Vec<i64>>(), 0), ((3..8).collect(), 3), ((-3..3).collect(), -3)]
    {
        let m = Model::untyped("contig");
        let s = Set::from_ints(keys.iter().copied());
        variable!(m, x[i in s] >= 0.0);
        assert!(x.is_dense(), "{keys:?}");
        assert_eq!(x.shape().as_deref(), Some(&[keys.len()][..]));
        for (pos, &k) in keys.iter().enumerate() {
            assert_eq!(x.get(k).unwrap().var_id(), x.iter().nth(pos).unwrap().1.var_id());
        }
        assert!(x.get(start - 1).is_none());
        assert!(x.get(start + i64::try_from(keys.len()).unwrap()).is_none());
    }
}

#[test]
fn unordered_from_ints_is_not_dense() {
    let m = Model::untyped("unordered");
    let s = Set::from_ints([2_i64, 1, 0]);
    variable!(m, x[i in s] >= 0.0);
    assert!(!x.is_dense());
    let order: Vec<i64> = x.iter().map(|(k, _)| k.as_i64().unwrap()).collect();
    assert_eq!(order, [2, 1, 0]);
    assert!(x.get(1).is_some());
    assert!(x.get(3).is_none());
}

#[test]
fn filtered_contiguous_run_is_dense() {
    let m = Model::untyped("fprefix");
    let s = Set::range(0..10usize).filter_typed(|i| (2..6).contains(&i));
    variable!(m, x[i in s] >= 0.0);
    assert!(x.is_dense());
    assert_eq!(x.shape().as_deref(), Some(&[4][..]));
    assert!(x.get(1).is_none());
    assert!(x.get(2).is_some());
    assert!(x.get(5).is_some());
    assert!(x.get(6).is_none());
}

#[test]
fn product_of_contiguous_from_ints_is_dense() {
    let m = Model::untyped("fprod");
    let a = Set::from_ints(1..4usize);
    let b = Set::range(0..2usize);
    let ab = &a * &b;
    variable!(m, x[(i, j) in ab] >= 0.0);
    assert!(x.is_dense());
    assert_eq!(x.shape().as_deref(), Some(&[3, 2][..]));
    assert!(x.get((3, 1)).is_some());
    assert!(x.get((0, 0)).is_none());
}

#[test]
fn gapped_int_family_looks_up_without_hashing_in_key_order() {
    let m = Model::untyped("gaps");
    let s = Set::from_ints([10_i64, 4, 6, 12]);
    variable!(m, x[i in s] >= 0.0);
    assert!(!x.is_dense());
    assert_eq!(x.shape(), None);
    assert_eq!(x.len(), 4);
    // Insertion (domain) order, not hash order.
    let order: Vec<i64> = x.iter().map(|(k, _)| k.as_i64().unwrap()).collect();
    assert_eq!(order, [10, 4, 6, 12]);
    for k in [4_i64, 6, 10, 12] {
        assert!(x.get(k).is_some());
        assert_eq!(x[k].var_id(), x.get(k).unwrap().var_id());
    }
    for k in [3_i64, 5, 11, 13, -1, i64::MIN, i64::MAX] {
        assert!(x.get(k).is_none());
    }
    assert_eq!(x.at([6]).var_id(), x[6_i64].var_id());
    assert!(x.get_at([5]).is_none());
    assert!(x.get_at([4, 0]).is_none());
    assert!(x.get("a").is_none());
}

#[test]
fn very_sparse_and_extreme_int_families_still_look_up() {
    let m = Model::untyped("very_sparse");
    let s = Set::from_ints([0_i64, 1_000_000, i64::MIN, i64::MAX]);
    variable!(m, x[i in s] >= 0.0);
    assert!(!x.is_dense());
    for k in [0_i64, 1_000_000, i64::MIN, i64::MAX] {
        assert!(x.get(k).is_some());
    }
    assert!(x.get(1).is_none());
}

#[test]
fn get_at_out_of_range_coordinates_is_none_on_sparse_grids() {
    let m = Model::untyped("coords");
    let s = &Set::from_ints([0, 2]) * &Set::range(0..2usize);
    variable!(m, x[(i, j) in s] >= 0.0);
    assert!(!x.is_dense());
    for (i, j) in [(0, 0), (0, 1), (2, 0), (2, 1)] {
        let via_key = x[(i, j)];
        assert_eq!(via_key.var_id(), x.at([i, j]).var_id());
        assert_eq!(via_key.var_id(), x[[i, j]].var_id());
        assert_eq!(via_key.var_id(), x.get_at([i, j]).unwrap().var_id());
    }
    assert!(x.get_at([1, 0]).is_none());
    assert!(x.get_at([usize::MAX, 0]).is_none());
    assert!(x.get_at([usize::MAX]).is_none());
}

#[test]
fn integer_edge_domains() {
    let m = Model::untyped("edges");
    let top = Set::from_ints([i64::MAX - 1, i64::MAX]);
    variable!(m, x[i in top] >= 0.0);
    assert!(x.is_dense());
    assert!(x.get(i64::MAX).is_some());
    assert!(x.get(i64::MIN).is_none());
}

#[test]
fn empty_sets_are_never_dense() {
    let m = Model::untyped("empty");
    for s in [
        Set::range(5..5),
        Set::from_ints(Vec::<i64>::new()),
        Set::range(0..3).filter_ref(|_| false),
    ] {
        variable!(m, x[i in s] >= 0.0);
        assert!(!x.is_dense());
        assert_eq!(x.shape(), None);
        assert!(x.get(5).is_none());
    }
}
