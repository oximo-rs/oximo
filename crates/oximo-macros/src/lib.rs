#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use proc_macro2::{Delimiter, Spacing, TokenStream as TokenStream2, TokenTree};
use quote::quote;
use syn::Ident;

mod bind;
mod constraint;
mod extrema;
#[cfg(feature = "gdp")]
mod gdp;
mod index;
mod indicator;
mod objective;
mod param;
mod profile;
mod psd;
mod set;
mod soc;
mod sos;
mod sum;
mod variable;

use bind::{Binds, IndexBind};

/// The path of the first candidate crate the caller depends on.
///
/// Each candidate specifies a crate name and a path relative to its root.
/// When expanded inside a candidate crate, the macro uses its library name.
pub(crate) fn dependency_path(
    candidates: &[(&str, TokenStream2)],
    macro_name: &str,
) -> syn::Result<TokenStream2> {
    for (crate_name_text, suffix) in candidates {
        if let Ok(found) = crate_name(crate_name_text) {
            let name = match found {
                FoundCrate::Itself => crate_name_text.replace('-', "_"),
                FoundCrate::Name(name) => name,
            };
            let id = Ident::new(&name, proc_macro2::Span::call_site());
            return Ok(quote!(::#id #suffix));
        }
    }
    let names: Vec<_> = candidates.iter().map(|(name, _)| format!("`{name}`")).collect();
    Err(syn::Error::new(
        proc_macro2::Span::call_site(),
        format!("`{macro_name}` needs a dependency on one of {}", names.join(", ")),
    ))
}

/// Resolve the path to `__macro_support` through `oximo`, `oximo-core`, or
/// `oximo-gdp`.
fn oximo_root() -> syn::Result<TokenStream2> {
    dependency_path(
        &[("oximo", quote!()), ("oximo-core", quote!()), ("oximo-gdp", quote!())],
        "oximo macros",
    )
}

/// `variable!(model, spec)`, declare a decision variable (or an indexed family)
/// and bind it to a local of the same name. See the crate docs for the grammar.
#[proc_macro]
pub fn variable(input: TokenStream) -> TokenStream {
    variable::expand(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// `constraint!(model, [name|name[idx]], lhs <op> rhs)`, register a constraint,
/// an auto-named anonymous constraint, or an indexed family of constraints.
///
/// Single relations return `ConstraintHandle` for scalars and `IndexedConstraint<K>`
/// for families. Two-sided ranges return `RangeConstraintHandles` for scalars and
/// `IndexedRangeConstraint<K>` for families. Bind a result explicitly with
/// `let handle = constraint!(...)` to query the registered rows.
#[proc_macro]
pub fn constraint(input: TokenStream) -> TokenStream {
    constraint::expand(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// Register a native binary-triggered affine constraint.
/// `indicator_constraint!(model, [name|name[idx]], binary == 0|1 => relation)`.
#[proc_macro]
pub fn indicator_constraint(input: TokenStream) -> TokenStream {
    indicator::expand(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// Declare a scalar or indexed logical decision and bind it locally.
#[cfg(feature = "gdp")]
#[proc_macro]
pub fn boolean_variable(input: TokenStream) -> TokenStream {
    gdp::expand(input.into(), gdp::Kind::Boolean)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Group conditional constraints: `disjunct!(model, name, |d| { ... })`.
#[cfg(feature = "gdp")]
#[proc_macro]
pub fn disjunct(input: TokenStream) -> TokenStream {
    gdp::expand(input.into(), gdp::Kind::Disjunct)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Attach a scalar or indexed conditional row to a logical decision.
#[cfg(feature = "gdp")]
#[proc_macro]
pub fn disjunct_constraint(input: TokenStream) -> TokenStream {
    gdp::conditional(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// Register a disjunction, selecting exactly one branch by default.
#[cfg(feature = "gdp")]
#[proc_macro]
pub fn disjunction(input: TokenStream) -> TokenStream {
    gdp::expand(input.into(), gdp::Kind::Disjunction)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Assert a Boolean proposition or cardinality predicate.
#[cfg(feature = "gdp")]
#[proc_macro]
pub fn logical_constraint(input: TokenStream) -> TokenStream {
    gdp::expand(input.into(), gdp::Kind::Logic)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// `soc_constraint!(model, [name|name = expr|name[idx]], [terms] <= bound)`,
/// register the second-order cone constraint `||terms||_2 <= bound` (every
/// term and the bound must be affine), an auto-named anonymous cone, or an
/// indexed family of cones.
/// `[terms] in soc(bound)` is the same standard cone;
/// `[terms] in rotated(u, v)` registers the rotated cone
/// `||terms||_2^2 <= 2 u v` with `u, v >= 0` instead.
#[proc_macro]
pub fn soc_constraint(input: TokenStream) -> TokenStream {
    soc::expand(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// `sos_constraint!(model, [name|name[idx]], SOS1|SOS2, [var, ...])`.
/// Explicit weights can be supplied as `[(var, weight), ...]`.
/// The short form assigns consecutive weights starting at one.
#[proc_macro]
pub fn sos_constraint(input: TokenStream) -> TokenStream {
    sos::expand(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// `objective!(model, Min|Max, expr)`, set the model objective and sense.
/// `objective!(model, Feasibility)` (also `feasibility`/`feas`) declares a
/// feasibility problem with no objective to optimize.
#[proc_macro]
pub fn objective(input: TokenStream) -> TokenStream {
    objective::expand(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// `sum!(body for pat in domain[, pat in domain ...])`, algebraic summation,
/// feeding one accumulator by default. To allow an empty domain (or an empty
/// filter), anchor the sum to its model: `sum!(model, body for pat in domain)`.
/// Sums written inside `constraint!`, `soc_constraint!`, `objective!`, or an
/// anchored sum inherit its expression context automatically. Selected terms
/// must belong to that model. Standalone unanchored sums require a first term.
///
/// Outermost products of `f64`/`i32` weights and statically affine oximo handles
/// accumulate through `AffineBuilder`. This can change floating-point rounding. Use
/// `sum!(model, unfused: body for pat in domain)` to disable the rewrite and retain
/// nested index summation, including in nested sums.
/// Products of two statically affine handles, optionally with one `f64`/`i32`
/// weight, accumulate through `QuadraticBuilder` without intermediate monomial
/// nodes.
#[proc_macro]
pub fn sum(input: TokenStream) -> TokenStream {
    sum::expand(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// `min!(body for pat in domain[, pat in domain ...][ if cond])`, an indexed minimum.
/// Empty inner domains are skipped.
///
/// # Panics
///
/// Panics when no terms survive (empty iteration or every key filtered out),
/// or when surviving terms belong to different expression arenas.
#[proc_macro]
pub fn min(input: TokenStream) -> TokenStream {
    extrema::expand(input.into(), extrema::Extremum::Min)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// `max!(body for pat in domain[, pat in domain ...][ if cond])`, an indexed maximum.
/// Empty inner domains are skipped.
///
/// # Panics
///
/// Panics when no terms survive (empty iteration or every key filtered out),
/// or when surviving terms belong to different expression arenas.
#[proc_macro]
pub fn max(input: TokenStream) -> TokenStream {
    extrema::expand(input.into(), extrema::Extremum::Max)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// `param!(model, name = value)`, declare a re-bindable scalar parameter and
/// bind it to a local of the same name.
#[proc_macro]
pub fn param(input: TokenStream) -> TokenStream {
    param::expand(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// `set!(name = domain)`, bind a local to an index `Set`. A plain right side
/// (`0..5`, `a * b`) is normalized to an owned set (a top-level `*` is a borrowing
/// Cartesian product). A `pat in domain[ if cond]` comprehension builds (and
/// optionally filters) the set. See the crate docs.
#[proc_macro]
pub fn set(input: TokenStream) -> TokenStream {
    set::expand(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

// ---------------------------------------------------------------------------
// Shared token-walking helpers. The macros must accept forms that are not valid
// `syn::Expr` (indexed `name[i in set]`, chained `lb <= x <= ub`), so a few
// splits are done at the raw token-tree level.
// ---------------------------------------------------------------------------

/// Relational operator recognized inside `constraint!`/`variable!`.
#[derive(Copy, Clone, PartialEq, Eq)]
enum RelOp {
    Le,
    Ge,
    Eq,
}

impl RelOp {
    /// The `Relate` method this operator maps to.
    fn method(self) -> Ident {
        let name = match self {
            RelOp::Le => "le",
            RelOp::Ge => "ge",
            RelOp::Eq => "eq",
        };
        Ident::new(name, proc_macro2::Span::call_site())
    }
}

/// Parse a list separated by top-level commas, allowing one trailing comma.
fn parse_comma_list(ts: TokenStream2, missing: &str) -> syn::Result<Vec<TokenStream2>> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    for tt in ts {
        if let TokenTree::Punct(p) = &tt
            && p.as_char() == ','
        {
            if cur.is_empty() {
                return Err(syn::Error::new(p.span(), missing));
            }
            out.push(cur.drain(..).collect());
            continue;
        }
        cur.push(tt);
    }
    if !cur.is_empty() {
        out.push(cur.into_iter().collect());
    }
    Ok(out)
}

/// Split a token stream on top-level relational operators (`==`, `<=`, `>=`),
/// returning the intervening segments and the operators between them.
fn split_relops(ts: &TokenStream2) -> (Vec<TokenStream2>, Vec<RelOp>) {
    let tts: Vec<TokenTree> = ts.clone().into_iter().collect();
    let mut segs: Vec<TokenStream2> = Vec::new();
    let mut ops: Vec<RelOp> = Vec::new();
    let mut cur: Vec<TokenTree> = Vec::new();

    let mut i = 0;
    while i < tts.len() {
        if let TokenTree::Punct(p1) = &tts[i]
            && p1.spacing() == Spacing::Joint
            && i + 1 < tts.len()
            && let TokenTree::Punct(p2) = &tts[i + 1]
        {
            let op = match (p1.as_char(), p2.as_char()) {
                ('<', '=') => Some(RelOp::Le),
                ('>', '=') => Some(RelOp::Ge),
                ('=', '=') => Some(RelOp::Eq),
                _ => None,
            };
            if let Some(op) = op {
                segs.push(cur.drain(..).collect());
                ops.push(op);
                i += 2;
                continue;
            }
        }
        cur.push(tts[i].clone());
        i += 1;
    }
    segs.push(cur.into_iter().collect());
    (segs, ops)
}

/// A parsed `name` or `name[binds]` "core" of a `variable!`/`constraint!`
/// declaration. `cond` holds an optional `if` filter on the index family.
struct Named {
    name: Ident,
    binds: Option<Vec<IndexBind>>,
    cond: Option<syn::Expr>,
}

/// Parse a `name`/`name[i in dom, ...]` core out of a token segment.
fn parse_named(seg: TokenStream2) -> syn::Result<Named> {
    let tts: Vec<TokenTree> = seg.into_iter().collect();
    let span = tts.first().map_or_else(proc_macro2::Span::call_site, TokenTree::span);
    let TokenTree::Ident(name) = tts
        .first()
        .cloned()
        .ok_or_else(|| syn::Error::new(span, "expected a variable/constraint name identifier"))?
    else {
        return Err(syn::Error::new(span, "expected a name identifier"));
    };

    let (binds, cond) = match tts.get(1) {
        None => (None, None),
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Bracket => {
            let parsed: Binds = syn::parse2(g.stream())?;
            if parsed.binds.is_empty() {
                return Err(syn::Error::new(
                    g.span(),
                    "index family needs at least one binding, e.g. `name[i in domain]`",
                ));
            }
            (Some(parsed.binds), parsed.cond)
        }
        Some(other) => {
            return Err(syn::Error::new(other.span(), "expected `[index in domain, ...]`"));
        }
    };
    if let Some(extra) = tts.get(2) {
        return Err(syn::Error::new(extra.span(), "unexpected tokens after the index bindings"));
    }
    Ok(Named { name, binds, cond })
}

/// Build an owned `Set` token expression from one or more index bindings.
fn build_set(binds: &[IndexBind], root: &TokenStream2) -> syn::Result<TokenStream2> {
    let Some((first, rest)) = binds.split_first() else {
        return Err(syn::Error::new(
            proc_macro2::Span::call_site(),
            "an index family needs at least one binding",
        ));
    };
    let dom = &first.domain;
    let acc = quote!(#root::__macro_support::as_set(&(#dom)));
    Ok(rest.iter().fold(acc, |set, b| {
        let dom = &b.domain;
        quote!(#root::__macro_support::product(
            &(#set),
            &(#root::__macro_support::as_set(&(#dom))),
        ))
    }))
}

/// Take the next operand segment of a relation.
fn next_seg(segs: &mut std::vec::IntoIter<TokenStream2>) -> syn::Result<TokenStream2> {
    segs.next().ok_or_else(|| {
        syn::Error::new(proc_macro2::Span::call_site(), "malformed relation: missing an operand")
    })
}

/// Declare a real symmetric matrix: `symmetric_variable!(model, X[n])`.
#[proc_macro]
pub fn symmetric_variable(input: TokenStream) -> TokenStream {
    psd::symmetric_variable(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// Register a PSD matrix constraint: `psd_constraint!(model, [name,] matrix)`.
#[proc_macro]
pub fn psd_constraint(input: TokenStream) -> TokenStream {
    psd::constraint(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

/// Declare a backend's function-in-set support.
///
/// Generates the backend struct with a support table in its documentation,
/// `Supports<F, S>` implementations, checks that declared reformulations emit
/// supported pairs, `Backend::NAME`, and `Backend::static_profile()` for
/// solve-time checks.
///
/// ```ignore
/// oximo_solver::profile! {
///     /// A linear solver.
///     #[derive(Debug, Default, Clone, Copy)]
///     pub struct MyLp;
///
///     name = "MyLp";
///     ScalarAffine in [LessThan, GreaterThan, EqualTo, Interval, ObjectiveSet] => native;
///     SingleVariable in [Integer, Binary] => native;
///     Indicator in [IndicatorSet] => after(IndicatorBigM);
///     operators = all;
///     reject(|f| f.signature.has_psd(), "no PSD cones");
/// }
/// ```
///
/// Single identifiers refer to items in `oximo_core::target::vocabulary`.
/// This includes functions, sets, conditions, and reformulations.
/// Custom items must use paths, such as `self::MySet`.
///
/// Supported routes are `native`, `native_if(Condition)`,
/// `after(Reformulation)`, and `native_if_else(Condition, Reformulation)`.
#[proc_macro]
pub fn profile(input: TokenStream) -> TokenStream {
    profile::expand(input.into()).unwrap_or_else(syn::Error::into_compile_error).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comma_lists_allow_empty_input_and_one_trailing_comma() {
        for (source, expected) in [("", 0), ("a", 1), ("a,", 1), ("a,b", 2), ("a,b,", 2)] {
            let parts = parse_comma_list(source.parse().unwrap(), "missing entry").unwrap();
            assert_eq!(parts.len(), expected, "{source}");
            assert!(parts.iter().all(|part| !part.is_empty()));
        }
    }

    #[test]
    fn comma_lists_reject_missing_entries() {
        for source in [",", ",,", ",a,b", "a,,b", "a,b,,", "a,b,,,", "a,,b,"] {
            let error = parse_comma_list(source.parse().unwrap(), "missing entry").unwrap_err();
            assert_eq!(error.to_string(), "missing entry", "{source}");
        }
    }

    #[test]
    fn comma_lists_keep_nested_groups_intact() {
        let parts = parse_comma_list(
            "f(a,b), [c,d,], { let e = (1,2); e },".parse().unwrap(),
            "missing entry",
        )
        .unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].to_string(), "f (a , b)");
        assert_eq!(parts[1].to_string(), "[c , d ,]");
    }
}
