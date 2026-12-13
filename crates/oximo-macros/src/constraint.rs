//! `constraint!(model, [name | name = expr | name[i in dom, ...]], <relation>)`,
//! where `<relation>` is `lhs <op> rhs` or a two-sided range `lo <= e <= hi`
//! (`hi >= e >= lo`). A range with constant bounds and a linear body becomes a
//! single interval constraint named `{name}`; expression/parameter bounds or a
//! nonlinear body lower to two rows, `{name}_lo` and `{name}_hi`.

use proc_macro2::{Spacing, Span, TokenStream as TokenStream2, TokenTree};
use quote::quote;
use syn::Expr;

use crate::bind::{IndexBind, family_closure_param, filtered_set, mark_bindings_used};
use crate::{
    Named, RelOp, build_set, next_seg, oximo_root, parse_comma_list, parse_named, split_relops,
};

pub(crate) fn expand(input: TokenStream2) -> syn::Result<TokenStream2> {
    let parts = parse_comma_list(input, "missing macro argument")?;
    let mut parts = parts.into_iter();
    let model_ts = parts.next().ok_or_else(|| {
        syn::Error::new(Span::call_site(), "constraint! needs a model expression")
    })?;
    let mut sums = crate::sum::ModelSums::new(syn::parse2(model_ts)?);
    let model = sums.receiver();

    let first = parts.next().ok_or_else(|| {
        syn::Error::new_spanned(&model, "constraint! needs a relational expression")
    })?;
    let second = parts.next();
    if let Some(extra) = parts.next() {
        return Err(syn::Error::new_spanned(extra, "unexpected trailing tokens in constraint!"));
    }

    let root = oximo_root()?;

    let expanded = match second {
        None => register_anonymous(&model, build_relations(first, &root, &mut sums)?),
        Some(rel_tokens) => {
            // Computed name at run-time: `constraint!(m, name = expr, <relation>)`.
            if let Some(name_expr) = computed_name(&first) {
                let rel = build_relations(rel_tokens, &root, &mut sums)?;
                return Ok(sums.wrap(register_computed(&model, &name_expr, rel)));
            }

            let Named { name, binds, cond } = parse_named(first)?;
            let name_str = name.to_string();
            if let Some(binds) = &binds {
                sums.indexed(binds);
            }
            let rel = build_relations(rel_tokens, &root, &mut sums)?;
            match binds {
                None => register_named(&model, &name_str, rel),
                Some(binds) => {
                    let set = build_set(&binds, &root)?;
                    let set = filtered_set(set, &binds, cond.as_ref(), &root);
                    register_family(&model, &name_str, &set, &binds, rel)
                }
            }
        }
    };
    Ok(sums.wrap(expanded))
}

/// Detect the computed-name form `name = EXPR` in the name slot, returning the
/// `EXPR` tokens. The literal marker `name` keeps a bare ident a literal name.
/// Shared with `soc_constraint!`.
pub(crate) fn computed_name(first: &TokenStream2) -> Option<TokenStream2> {
    let mut it = first.clone().into_iter();
    match it.next()? {
        TokenTree::Ident(id) if id == "name" => {}
        _ => return None,
    }
    match it.next()? {
        TokenTree::Punct(p) if p.as_char() == '=' && p.spacing() == Spacing::Alone => {}
        _ => return None,
    }
    let expr: TokenStream2 = it.collect();
    (!expr.is_empty()).then_some(expr)
}

/// A constraint relation: a single `lhs <op> rhs`, or a two-sided range that
/// lowers to two rows.
#[expect(clippy::large_enum_variant)]
pub(crate) enum Relations {
    Single(TokenStream2),
    Range { mid: Expr, lo: Expr, hi: Expr },
}

fn parse_seg(ts: TokenStream2, sums: &mut crate::sum::ModelSums) -> syn::Result<Expr> {
    sums.rewrite(crate::index::parse_value_expr(ts)?)
}

/// Split the relation on its relational operators. One operator yields a
/// [`Relations::Single`]. Two like operators (`<= <=` or `>= >=`) a
/// [`Relations::Range`].
pub(crate) fn build_relations(
    tokens: TokenStream2,
    root: &TokenStream2,
    sums: &mut crate::sum::ModelSums,
) -> syn::Result<Relations> {
    let (segs, ops) = split_relops(&tokens);
    match (segs.len(), ops.as_slice()) {
        (2, [op]) => {
            let method = op.method();
            let mut segs = segs.into_iter();
            let lhs = parse_seg(next_seg(&mut segs)?, sums)?;
            let rhs = parse_seg(next_seg(&mut segs)?, sums)?;
            Ok(Relations::Single(quote!( #root::__macro_support::Relate::#method(#lhs, #rhs) )))
        }
        (3, [a, b]) => {
            let mut segs = segs.into_iter();
            let s0 = parse_seg(next_seg(&mut segs)?, sums)?;
            let mid = parse_seg(next_seg(&mut segs)?, sums)?;
            let s2 = parse_seg(next_seg(&mut segs)?, sums)?;
            match (a, b) {
                // lo <= mid <= hi
                (RelOp::Le, RelOp::Le) => Ok(Relations::Range { mid, lo: s0, hi: s2 }),
                // hi >= mid >= lo
                (RelOp::Ge, RelOp::Ge) => Ok(Relations::Range { mid, lo: s2, hi: s0 }),
                _ => Err(syn::Error::new_spanned(
                    tokens,
                    "a two-sided range must use `<=` twice (`lo <= e <= hi`) or `>=` twice (`hi >= e >= lo`)",
                )),
            }
        }
        _ => Err(syn::Error::new_spanned(
            tokens,
            "constraint must contain exactly one `==`/`<=`/`>=`, or be a two-sided range `lo <= e <= hi`",
        )),
    }
}

fn register_anonymous(model: &Expr, rel: Relations) -> TokenStream2 {
    match rel {
        Relations::Single(r) => quote!( (#model).__add_constraint_auto(#r) ),
        Relations::Range { mid, lo, hi } => quote! {
            (#model).__add_range_auto(#mid, #lo, #hi)
        },
    }
}

fn register_named(model: &Expr, name_str: &str, rel: Relations) -> TokenStream2 {
    match rel {
        Relations::Single(r) => quote!( (#model).add_constraint(#name_str, #r) ),
        Relations::Range { mid, lo, hi } => quote! {
            (#model).__add_range(#name_str, #mid, #lo, #hi)
        },
    }
}

fn register_computed(model: &Expr, name_expr: &TokenStream2, rel: Relations) -> TokenStream2 {
    match rel {
        Relations::Single(r) => quote!( (#model).add_constraint(#name_expr, #r) ),
        Relations::Range { mid, lo, hi } => quote! {{
            let __name = #name_expr;
            (#model).__add_range(&__name, #mid, #lo, #hi)
        }},
    }
}

fn register_family(
    model: &Expr,
    name_str: &str,
    set: &TokenStream2,
    binds: &[IndexBind],
    rel: Relations,
) -> TokenStream2 {
    let param = family_closure_param(binds);
    let used = mark_bindings_used(binds);
    match rel {
        Relations::Single(r) => quote! {
            (#model).__add_constraints_over(#name_str, &(#set), |#param| { #used #r })
        },
        Relations::Range { mid, lo, hi } => quote! {
            (#model).__add_range_constraints_over(#name_str, &(#set), |#param| { #used (#mid, #lo, #hi) })
        },
    }
}
