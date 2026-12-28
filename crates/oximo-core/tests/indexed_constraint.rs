#![deny(unused_variables)]

use oximo_core::prelude::*;

#[test]
fn scalar_relations_still_return_ids() {
    let m = Model::untyped("scalar_ids");
    variable!(m, x);
    let named: ConstraintHandle<_, _> = constraint!(m, capacity, x <= 10.0);
    let anonymous: ConstraintHandle<_, _> = constraint!(m, x >= 0.0);
    let computed: ConstraintHandle<_, _> = constraint!(m, name = format!("fixed_{}", 2), x == 2.0);
    assert_eq!(m.constraint_handle("capacity"), Some(named.erase()));
    assert_eq!(m.constraint_handle("_c0"), Some(anonymous.erase()));
    assert_eq!(m.constraint_handle("fixed_2"), Some(computed.erase()));
}

#[test]
fn dense_family_returns_actual_ids_and_owns_its_entries() {
    let cover = {
        let m = Model::untyped("dense_ids");
        variable!(m, x);
        constraint!(m, prior, x >= 0.0);
        let cover: IndexedConstraint<usize, _, _> = constraint!(m, cover[_i in 3..6], x <= 10.0);
        assert_eq!(cover.len(), 3);
        assert!(!cover.is_empty());
        for (i, cid) in cover.iter() {
            assert_eq!(m.constraint_handle(&format!("cover[{i}]")), Some(cid.erase()));
            assert_eq!(cover.get(i), Some(cid));
        }
        cover
    };
    assert_eq!(
        cover.iter().map(|(key, handle)| (key, handle.row_id())).collect::<Vec<_>>(),
        vec![(3, ConstraintId(1)), (4, ConstraintId(2)), (5, ConstraintId(3)),]
    );
    assert_eq!(cover.get(2), None);
    assert_eq!(cover.get(-1), None);
    assert_eq!(cover.get(6), None);
    assert_eq!(cover.get((3, 0)), None);
    assert_eq!(cover.get("3"), None);
    assert_eq!(cover.clone().iter().collect::<Vec<_>>(), cover.iter().collect::<Vec<_>>());
    assert!(format!("{cover:?}").contains("IndexedConstraint"));
}

#[test]
fn dense_tuple_lookup_uses_each_axis_offset() {
    let m = Model::untyped("grid_ids");
    variable!(m, x);
    let grid: IndexedConstraint<(usize, usize), _, _> =
        constraint!(m, grid[_i in 2..4, _j in 5..8], x <= 1.0);
    let expected = [(2, 5), (2, 6), (2, 7), (3, 5), (3, 6), (3, 7)];
    assert_eq!(grid.iter().map(|(key, _)| key).collect::<Vec<_>>(), expected);
    for (key, cid) in grid.iter() {
        assert_eq!(grid.get(key), Some(cid));
        assert_eq!(m.constraint_handle(&format!("grid[{},{}]", key.0, key.1)), Some(cid.erase()));
    }
    assert_eq!(grid.get((2, 8)), None);
    assert_eq!(grid.get((1, 5)), None);
    assert_eq!(grid.get(2), None);
}

#[test]
fn sparse_and_filtered_domains_preserve_order() {
    let m = Model::untyped("sparse_ids");
    variable!(m, x);
    let indices = Set::from_ints([7, 3, 20]);
    let sparse: IndexedConstraint<usize, _, _> = constraint!(m, sparse[_i in indices], x <= 5.0);
    assert_eq!(sparse.iter().map(|(i, _)| i).collect::<Vec<_>>(), [7, 3, 20]);
    for (i, cid) in sparse.iter() {
        assert_eq!(sparse.get(i), Some(cid));
        assert_eq!(m.constraint_handle(&format!("sparse[{i}]")), Some(cid.erase()));
    }
    assert_eq!(sparse.get(0), None);
    let filtered = constraint!(m, filtered[i in 0..6 if i % 2 == 0], x >= 0.0);
    assert_eq!(filtered.iter().map(|(i, _)| i).collect::<Vec<_>>(), [0, 2, 4]);
    assert_eq!(filtered.get(1), None);
    assert_eq!(filtered.get(4).map(ConstraintHandle::erase), m.constraint_handle("filtered[4]"));
}

#[test]
fn string_and_filtered_tuple_domains_support_lookup() {
    let m = Model::untyped("string_ids");
    variable!(m, x);
    let plants = Set::strings(["west", "skip", "east"]);
    let supply: IndexedConstraint<SmolStr, _, _> =
        constraint!(m, supply[p in plants if p != "skip"], x <= 5.0);
    assert_eq!(supply.iter().map(|(p, _)| p).collect::<Vec<_>>(), ["west", "east"]);
    assert_eq!(supply.get("skip"), None);
    assert_eq!(
        supply.get("east").map(ConstraintHandle::erase),
        m.constraint_handle("supply[east]")
    );
    let grid: IndexedConstraint<(SmolStr, usize), _, _> =
        constraint!(m, grid[p in plants, i in 1..3 if p != "skip" && i == 2], x >= 0.0);
    assert_eq!(grid.len(), 2);
    for ((p, i), cid) in grid.iter() {
        assert_eq!(grid.get((p.as_str(), i)), Some(cid));
        assert_eq!(m.constraint_handle(&format!("grid[{p},{i}]")), Some(cid.erase()));
    }
    assert_eq!(grid.get(("west", 1)), None);
}

#[test]
fn empty_domains_return_empty_handles() {
    let m = Model::untyped("empty_ids");
    variable!(m, x);
    let empty = constraint!(m, empty[_i in 0..0], x <= 1.0);
    let filtered = constraint!(m, filtered[i in 0..3 if i > 5], x <= 1.0);
    for family in [empty, filtered] {
        assert!(family.is_empty());
        assert_eq!(family.len(), 0);
        assert_eq!(family.iter().count(), 0);
        assert_eq!(family.get(0), None);
    }
    let ranges: IndexedRangeConstraint<usize> = constraint!(m, ranges[_i in 0..0], 0.0 <= x <= 1.0);
    assert!(ranges.is_empty());
    assert_eq!(ranges.iter().count(), 0);
    assert_eq!(ranges.get(0), None);
    assert_eq!(m.num_constraints(), 0);
}

#[test]
fn scalar_ranges_return_named_and_anonymous_groups() {
    let m = Model::untyped("range_ids");
    variable!(m, x);
    param!(m, lo = 0.0);
    let band: RangeConstraintHandles = constraint!(m, band, 0.0 <= x <= 4.0);
    assert_eq!(
        band,
        RangeConstraintHandles::Interval(
            m.require_scalar_dual_handle(m.constraint_handle("band").unwrap()).unwrap()
        )
    );
    let reversed = constraint!(m, name = format!("band_{}", 2), 4.0 >= x >= 0.0);
    assert_eq!(
        reversed,
        RangeConstraintHandles::Interval(
            m.require_scalar_dual_handle(m.constraint_handle("band_2").unwrap()).unwrap()
        )
    );
    let auto = constraint!(m, 0.0 <= x <= 4.0);
    assert_eq!(
        auto,
        RangeConstraintHandles::Interval(
            m.require_scalar_dual_handle(m.constraint_handle("_c0").unwrap()).unwrap()
        )
    );
    let split = constraint!(m, symbolic, lo <= x <= 4.0);
    assert_eq!(
        split,
        RangeConstraintHandles::Split {
            lower: m
                .require_scalar_dual_handle(m.constraint_handle("symbolic_lo").unwrap())
                .unwrap(),
            upper: m
                .require_scalar_dual_handle(m.constraint_handle("symbolic_hi").unwrap())
                .unwrap(),
        }
    );
    let nonlinear = constraint!(m, name = "nonlinear".to_owned(), 4.0 >= x.powi(2) >= 0.0);
    assert_eq!(
        nonlinear,
        RangeConstraintHandles::Split {
            lower: m
                .require_scalar_dual_handle(m.constraint_handle("nonlinear_lo").unwrap())
                .unwrap(),
            upper: m
                .require_scalar_dual_handle(m.constraint_handle("nonlinear_hi").unwrap())
                .unwrap(),
        }
    );
    let auto_split = constraint!(m, lo <= x <= 4.0);
    assert_eq!(
        auto_split,
        RangeConstraintHandles::Split {
            lower: m.require_scalar_dual_handle(m.constraint_handle("_c1").unwrap()).unwrap(),
            upper: m.require_scalar_dual_handle(m.constraint_handle("_c2").unwrap()).unwrap(),
        }
    );
}

#[test]
fn range_family_can_mix_interval_and_split_entries() {
    let m = Model::untyped("mixed_range_ids");
    variable!(m, x);
    constraint!(m, prior, x >= 0.0);
    let bodies = [x.as_dynamic(), x.powi(2), (x + 1.0).as_dynamic()];
    let ranges: IndexedRangeConstraint<usize> =
        constraint!(m, ranges[i in 0..3], 4.0 >= &bodies[i] >= 0.0);
    assert_eq!(ranges.len(), 3);
    assert_eq!(m.num_constraints(), 5);
    assert_eq!(
        ranges.iter().map(|(key, handles)| (key, handles.ids())).collect::<Vec<_>>(),
        vec![
            (0, RangeConstraintIds::Interval(ConstraintId(1))),
            (1, RangeConstraintIds::Split { lower: ConstraintId(2), upper: ConstraintId(3) }),
            (2, RangeConstraintIds::Interval(ConstraintId(4))),
        ]
    );
    assert_eq!(ranges.get(3), None);
    for (i, ids) in ranges.iter() {
        assert_eq!(ranges.get(i), Some(ids));
    }
    assert_eq!(ranges.clone().iter().collect::<Vec<_>>(), ranges.iter().collect::<Vec<_>>());
    assert!(format!("{ranges:?}").contains("IndexedRangeConstraint"));

    let keys = Set::strings(["last", "skip", "first"]);
    let sparse = constraint!(m, sparse[k in keys if k != "skip"], 0.0 <= x <= 4.0);
    assert_eq!(sparse.iter().map(|(k, _)| k).collect::<Vec<_>>(), ["last", "first"]);
    assert_eq!(sparse.get("skip"), None);
    assert_eq!(
        sparse.get("first"),
        Some(RangeConstraintHandles::Interval(
            m.require_scalar_dual_handle(m.constraint_handle("sparse[first]").unwrap()).unwrap()
        ))
    );
}

#[test]
fn index_used_only_in_format_string_still_binds() {
    let m = Model::untyped("fmt_ids");
    variable!(m, x);
    let f: IndexedConstraint<usize, _, _> =
        constraint!(m, f[i in 0..2], x <= format!("{i}").parse::<f64>().unwrap());
    assert_eq!(f.len(), 2);
    let g: IndexedConstraint<usize, _, _> =
        constraint!(m, g[i in 0..4 if !format!("{i}").is_empty()], x <= 1.0);
    assert_eq!(g.len(), 4);
}

#[test]
fn tuple_bindings_can_move_string_keys_after_generated_borrow() {
    let m = Model::untyped("moved_keys");
    variable!(m, x);
    let keys = Set::strings(["2", "3"]);
    let domain = &keys * &Set::range(0..2);
    // `key` is unused in the filter, `guard` is unused in the rule, and
    // into_bytes consumes the String after the generated acknowledgement.
    let moved = constraint!(m, moved[(key, guard) in domain if guard == 1],
        x <= f64::from(String::from(key).into_bytes()[0] - b'0'));
    assert_eq!(moved.len(), 2);
    let rows = m.constraints();
    for (key, expected) in [("2", 2.0), ("3", 3.0)] {
        let id = moved.get((key, 1)).unwrap();
        assert!((rows.algebraic()[id.index()].upper - expected).abs() < f64::EPSILON);
    }
}

#[test]
fn sums_acknowledge_unused_bindings_and_allow_moves() {
    let m = Model::untyped("sum_bindings");
    variable!(m, x);
    let keys = Set::strings(["2", "3"]);
    let domain = &keys * &Set::range(0..2);
    // Deliberately use a non-underscore name for the unused index: denying
    // unused_variables makes this fail if generated acknowledgements regress.
    let unfiltered =
        sum!(f64::from(String::from(key).into_bytes()[0] - b'0') * x for (key, unused) in domain);
    let filtered = sum!(f64::from(String::from(key).into_bytes()[0] - b'0') * x for (key, unused) in domain if true);
    let nested = sum!(f64::from(String::from(key).into_bytes()[0] - b'0') * x for unused in 0..2, key in keys if true);
    let arena = m.arena();
    for total in [unfiltered, filtered, nested] {
        let linear = oximo_expr::extract_linear(&arena, total.id()).unwrap();
        assert_eq!(linear.coeffs.len(), 1);
        assert!((linear.coeffs[0].1 - 10.0).abs() < f64::EPSILON);
    }
}

#[test]
fn gapped_and_contiguous_int_domains_support_lookup() {
    let m = Model::untyped("int_ids");
    variable!(m, x);
    let gaps = Set::from_ints([4, 0, 2]);
    let gapped: IndexedConstraint<usize, _, _> = constraint!(m, gapped[_i in gaps], x <= 5.0);

    assert_eq!(gapped.iter().map(|(i, _)| i).collect::<Vec<_>>(), [4, 0, 2]);
    for (i, cid) in gapped.iter() {
        assert_eq!(gapped.get(i), Some(cid));
        assert_eq!(m.constraint_handle(&format!("gapped[{i}]")), Some(cid.erase()));
    }
    assert_eq!(gapped.get(1), None);
    assert_eq!(gapped.get(5), None);

    let contig = Set::from_ints(5..9);
    let rows: IndexedConstraint<usize, _, _> = constraint!(m, contig[_i in contig], x <= 5.0);
    for (i, cid) in rows.iter() {
        assert_eq!(rows.get(i), Some(cid));
        assert_eq!(m.constraint_handle(&format!("contig[{i}]")), Some(cid.erase()));
    }
    assert_eq!(rows.get(4), None);
    assert_eq!(rows.get(9), None);
}

#[test]
#[expect(clippy::needless_borrows_for_generic_args, reason = "checks the reference key forms")]
fn every_key_form_reaches_the_same_entry() {
    let m = Model::untyped("key_forms");
    let names = Set::strings(["west", "a_plant_name_longer_than_twenty_three"]);
    variable!(m, x[_p in names] >= 0.0);
    param!(m, cap[_p in names] = 1.0);
    let rows: IndexedConstraint<SmolStr, _, _> = constraint!(m, supply[p in names], x[p] <= 5.0);

    let long = String::from("a_plant_name_longer_than_twenty_three");
    let owned = IndexKey::from(long.as_str());
    use smol_str::SmolStr;
    let id = x.get(long.as_str()).unwrap().id();
    for got in [
        x.get(&long),
        x.get(&&long),
        x.get(long.clone()),
        x.get(SmolStr::new(&long)),
        x.get(&owned),
        x.get(owned.clone()),
        x.get(IndexKeyRef::from(&owned)),
    ] {
        assert_eq!(got.map(|e| e.id()), Some(id));
    }
    assert_eq!(x[&long].id(), id);
    assert_eq!(x[IndexKeyRef::from("west")].id(), x["west"].id());
    assert!(x.get("east").is_none());
    assert_eq!(rows.get(&long), rows.get(owned));

    m.set_param_idx(&cap, "west", 4.0).unwrap();
    assert_eq!(m.param_value_idx(&cap, &String::from("west")), Ok(Some(4.0)));
    assert_eq!(m.param_value_idx(&cap, "east"), Ok(None));
    assert!(m.set_param_idx(&cap, "east", 1.0).is_err());

    for (key, e) in x.iter() {
        assert_eq!(x.get(key).map(|f| f.id()), Some(e.id()));
        assert_eq!(key, key.into_owned());
    }
    use rayon::prelude::*;
    let borrowed: Vec<IndexKeyRef<'_>> = names.par_iter_ref().collect();
    assert_eq!(borrowed, names.iter_ref().collect::<Vec<_>>());
}

#[test]
#[expect(clippy::needless_borrows_for_generic_args, reason = "checks the reference key forms")]
fn integer_and_tuple_keys_by_value_or_reference() {
    let model = Model::untyped("int_tuple_keys");
    let idx: Vec<usize> = vec![0, 2, 4];
    let gapped = Set::from_ints(idx.iter().copied());
    variable!(model, y[_i in gapped]);

    for i in &idx {
        assert_eq!(y.get(i).map(|e| e.id()), y.get(*i).map(|e| e.id()));
        assert!(y.get(i).is_some());
    }

    let (wide, narrow) = (2_i64, 2_i32);
    assert_eq!(y.get(&wide).map(|e| e.id()), y.get(&narrow).map(|e| e.id()));

    let names = Set::strings(["a", "b"]);
    let grid = &names * &Set::range(0..3);
    variable!(model, z[_k in grid]);
    let pair = IndexKey::from(("b", 2));
    let id = z.get(&pair).unwrap().id();
    assert_eq!(z.get(("b", 2)).unwrap().id(), id);
    assert_eq!(z.get((String::from("b"), 2_usize)).unwrap().id(), id);
    assert_eq!(z[("b", 2)].id(), id);
    assert!(z.get(("b", 3)).is_none());
    assert!(z.get(("b", 2, 0)).is_none());

    let cube = &grid * &Set::range(0..2);
    variable!(model, w[_k in cube]);
    let flat = w.get(("a", 1, 1)).unwrap().id();
    assert_eq!(w.get((("a", 1), 1)).unwrap().id(), flat);
    assert_eq!(w.get((IndexKey::from(("a", 1)), 1)).unwrap().id(), flat);
}

#[test]
fn one_tuple_keys_are_rejected_whether_or_not_the_set_is_dense() {
    let m = Model::untyped("one_tuples");
    let dense = Set::from_ints([3, 4, 5]);
    let gapped = Set::from_ints([3, 5, 7]);
    variable!(m, d[_i in dense]);
    variable!(m, g[_i in gapped]);
    assert!(d.is_dense() && !g.is_dense());

    let one = IndexKey::Tuple(vec![IndexKey::Int(5)].into_boxed_slice());
    assert!(d.get(5).is_some() && g.get(5).is_some());
    assert!(d.get(&one).is_none());
    assert!(g.get(&one).is_none());
}

#[test]
fn consuming_filter_on_a_set_a_family_shares_keeps_the_family_intact() {
    let m = Model::untyped("shared_filter");
    let s = Set::strings(["a", "b", "c", "d"]);
    variable!(m, x[_k in s]);
    let kept = s.clone().into_filter(|k| k.as_str() != Some("b"));
    let kept_ref = s.clone().into_filter_ref(|k| k != "c");
    assert_eq!(kept.iter_ref().collect::<Vec<_>>(), ["a", "c", "d"]);
    assert_eq!(kept_ref.iter_ref().collect::<Vec<_>>(), ["a", "b", "d"]);

    assert_eq!(x.iter().map(|(k, _)| k.to_string()).collect::<Vec<_>>(), ["a", "b", "c", "d"]);
    let only = Set::from_ints([1, 2, 3, 5]).into_filter_ref(|k| k.as_i64() != Some(5));
    assert!(only.is_range());
    assert_eq!(only.len(), 3);
}
