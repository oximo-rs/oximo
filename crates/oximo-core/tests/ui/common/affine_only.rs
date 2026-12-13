//! A stand-in for a backend declared with `oximo_solver::profile!`: affine
//! rows only, shared by the target compile-fail cases.

use oximo_core::prelude::*;
use oximo_core::target::Native;

pub enum AffineOnly {}
impl Target for AffineOnly {}
impl Supports<ScalarFunctionData<Affine>, LessThan> for AffineOnly {
    type Route = Native;
}
impl Supports<ScalarFunctionData<Affine>, GreaterThan> for AffineOnly {
    type Route = Native;
}
impl Supports<ScalarFunctionData<Affine>, Interval> for AffineOnly {
    type Route = Native;
}
