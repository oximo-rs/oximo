//! Which function-in-set pairs each backend solves, and how.
//!
//! Each backend declares the pairs it accepts once, with
//! [`profile!`](crate::solver::profile). A model typed for a backend,
//! `Model::<Highs>::new(..)`, rejects other pairs at compile time;
//! [`Model::untyped`](crate::core::Model::untyped) defers the check until
//! solving, and [`Model::retarget`](crate::core::Model::retarget) types an
//! existing model. In the table, `native if …` is checked when solving, and
//! `after …` means the named reformulation must be called before solving. The
//! [`target`](crate::core::target) module describes these routes.
//!
//! Options-dependent backends (GAMS, Pounce) list the union over all
//! configurations; the selected configuration narrows it when solving.
//! Clarabel also accepts `SymmetricAffineFunction`-in-`PositiveSemidefiniteCone`
//! with its `sdp` feature. Each backend's own documentation carries the same
//! table with links.
//!
#![doc = include_str!("../docs/support-matrix.md")]
