//! Indexed sums with an explicit or enclosing model's expression context.

use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::{ToTokens, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::visit_mut::{self, VisitMut};
use syn::{Expr, Ident, Token};

use crate::{IndexBind, oximo_root};

struct SumInput {
    model: Option<Expr>,
    unfused: bool,
    body: Expr,
    binds: Vec<IndexBind>,
    cond: Option<Expr>,
}

impl Parse for SumInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let (mut unfused, first) = parse_body(input)?;
        let (model, body) = if !unfused && input.peek(Token![,]) {
            input.parse::<Token![,]>()?;
            let parsed = parse_body(input)?;
            unfused = parsed.0;
            (Some(first), parsed.1)
        } else {
            (None, first)
        };
        input.parse::<Token![for]>()?;
        let binds = Punctuated::<IndexBind, Token![,]>::parse_separated_nonempty(input)?;
        let cond = if input.peek(Token![if]) {
            input.parse::<Token![if]>()?;
            Some(input.parse::<Expr>()?)
        } else {
            None
        };
        if !input.is_empty() {
            return Err(input.error("unexpected tokens after `sum!` clauses"));
        }
        Ok(Self { model, unfused, body, binds: binds.into_iter().collect(), cond })
    }
}

fn parse_body(input: ParseStream) -> syn::Result<(bool, Expr)> {
    let fork = input.fork();
    let unfused = fork.parse::<Ident>().is_ok_and(|ident| ident == "unfused")
        && fork.peek(Token![:])
        && !fork.peek(Token![::]);
    if unfused {
        input.parse::<Ident>()?;
        input.parse::<Token![:]>()?;
    }
    Ok((unfused, input.parse()?))
}

#[derive(Clone)]
struct Context {
    model: Expr,
    arena: Ident,
}

/// Bind a model once and project its thread-safe expression context before
/// constructing an indexed callback. The registries never enter the callback.
pub(crate) struct ModelSums {
    context: Context,
    receiver: Ident,
    captures: Captures,
}

impl ModelSums {
    pub(crate) fn new(model: Expr) -> Self {
        Self {
            context: Context {
                model,
                arena: Ident::new("__oximo_model_arena", Span::mixed_site()),
            },
            receiver: Ident::new("__oximo_model_receiver", Span::mixed_site()),
            captures: Captures::default(),
        }
    }

    pub(crate) fn receiver(&self) -> Expr {
        let receiver = &self.receiver;
        syn::parse_quote!(#receiver)
    }

    pub(crate) fn indexed(&mut self, binds: &[IndexBind]) {
        self.captures.hoist = true;
        for bind in binds {
            self.captures.block_pattern(&bind.pat);
        }
    }

    pub(crate) fn rewrite(&mut self, expr: Expr) -> syn::Result<Expr> {
        rewrite(expr, Some(&self.context), &mut self.captures)
    }

    pub(crate) fn wrap(&self, body: TokenStream2) -> TokenStream2 {
        let model = &self.context.model;
        let arena = &self.context.arena;
        let receiver = &self.receiver;
        let captures = self
            .captures
            .bindings
            .iter()
            .map(|(name, model)| quote!(let #name = (#model).__sum_context();));
        quote! {{
            let #receiver = &(#model);
            let #arena = #receiver.__sum_context();
            #(#captures)*
            #body
        }}
    }
}

#[derive(Default)]
struct Captures {
    hoist: bool,
    unfused: bool,
    bindings: Vec<(Ident, Expr)>,
    blocked: Vec<String>,
}

impl Captures {
    fn block_pattern(&mut self, pat: &syn::Pat) {
        struct Names<'a>(&'a mut Vec<String>);
        impl VisitMut for Names<'_> {
            fn visit_pat_ident_mut(&mut self, pat: &mut syn::PatIdent) {
                self.0.push(pat.ident.to_string());
                visit_mut::visit_pat_ident_mut(self, pat);
            }
        }
        Names(&mut self.blocked).visit_pat_mut(&mut pat.clone());
    }

    fn stable_key(&self, model: &Expr) -> Option<String> {
        let key = stable_model(model)?;
        let root = key.split(['.', ':', ' ']).next()?;
        (!self.blocked.iter().any(|name| name == root)).then_some(key)
    }
}

// Parentheses and shared borrows do not change the model named by an anchor.
fn stable_model(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Paren(e) => stable_model(&e.expr),
        Expr::Group(e) => stable_model(&e.expr),
        Expr::Reference(e) if e.mutability.is_none() => stable_model(&e.expr),
        Expr::Path(_) => Some(expr.to_token_stream().to_string()),
        Expr::Field(e) => {
            Some(format!("{}.{}", stable_model(&e.base)?, e.member.to_token_stream()))
        }
        _ => None,
    }
}

/// Visit Rust expressions, expanding nested oximo sums with the same context.
struct Rewriter<'a> {
    context: Option<&'a Context>,
    error: Option<syn::Error>,
    captures: &'a mut Captures,
}

impl VisitMut for Rewriter<'_> {
    // Runtime model context must not be projected into constant expressions.
    fn visit_expr_repeat_mut(&mut self, expression: &mut syn::ExprRepeat) {
        self.visit_attributes_mut(&mut expression.attrs);
        self.visit_expr_mut(&mut expression.expr);
    }

    fn visit_expr_const_mut(&mut self, _expression: &mut syn::ExprConst) {}

    fn visit_type_mut(&mut self, _ty: &mut syn::Type) {}

    fn visit_generic_argument_mut(&mut self, argument: &mut syn::GenericArgument) {
        match argument {
            syn::GenericArgument::Const(_) | syn::GenericArgument::AssocConst(_) => {}
            _ => visit_mut::visit_generic_argument_mut(self, argument),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if self.error.is_some() {
            return;
        }
        let scope = self.captures.blocked.len();
        if let Expr::Macro(call) = expr
            && is_sum_path(&call.mac.path)
        {
            match expand_in(call.mac.tokens.clone(), self.context, self.captures)
                .and_then(syn::parse2)
            {
                Ok(expanded) => *expr = expanded,
                Err(error) => self.error = Some(error),
            }
        } else {
            visit_mut::visit_expr_mut(self, expr);
        }
        self.captures.blocked.truncate(scope);
    }

    fn visit_expr_match_mut(&mut self, expr: &mut syn::ExprMatch) {
        self.visit_attributes_mut(&mut expr.attrs);
        self.visit_expr_mut(&mut expr.expr);
        for arm in &mut expr.arms {
            let arm_scope = self.captures.blocked.len();
            self.visit_attributes_mut(&mut arm.attrs);
            self.visit_pat_mut(&mut arm.pat);
            self.visit_expr_mut(&mut arm.body);
            self.captures.blocked.truncate(arm_scope);
        }
    }

    fn visit_expr_let_mut(&mut self, expr: &mut syn::ExprLet) {
        self.visit_attributes_mut(&mut expr.attrs);
        self.visit_expr_mut(&mut expr.expr);
        self.visit_pat_mut(&mut expr.pat);
    }

    fn visit_expr_for_loop_mut(&mut self, expr: &mut syn::ExprForLoop) {
        self.visit_attributes_mut(&mut expr.attrs);
        if let Some(label) = &mut expr.label {
            self.visit_label_mut(label);
        }
        self.visit_expr_mut(&mut expr.expr);
        self.visit_pat_mut(&mut expr.pat);
        self.visit_block_mut(&mut expr.body);
    }

    fn visit_pat_mut(&mut self, pat: &mut syn::Pat) {
        self.captures.block_pattern(pat);
    }

    fn visit_stmt_mut(&mut self, stmt: &mut syn::Stmt) {
        if let syn::Stmt::Macro(call) = stmt
            && is_sum_path(&call.mac.path)
        {
            let semi = call.semi_token;
            let mut expr =
                Expr::Macro(syn::ExprMacro { attrs: call.attrs.clone(), mac: call.mac.clone() });
            self.visit_expr_mut(&mut expr);
            *stmt = syn::Stmt::Expr(expr, semi);
        } else {
            visit_mut::visit_stmt_mut(self, stmt);
        }
    }

    fn visit_local_mut(&mut self, local: &mut syn::Local) {
        self.visit_attributes_mut(&mut local.attrs);
        if let Some(init) = &mut local.init {
            self.visit_expr_mut(&mut init.expr);
            if let Some((_, diverge)) = &mut init.diverge {
                self.visit_expr_mut(diverge);
            }
        }
        self.visit_pat_mut(&mut local.pat);
    }

    fn visit_item_mut(&mut self, _item: &mut syn::Item) {
        // A nested function/item cannot capture the surrounding arena.
    }
}

fn rewrite(
    mut expr: Expr,
    context: Option<&Context>,
    captures: &mut Captures,
) -> syn::Result<Expr> {
    let mut rewriter = Rewriter { context, error: None, captures };
    rewriter.visit_expr_mut(&mut expr);
    match rewriter.error {
        Some(error) => Err(error),
        None => Ok(expr),
    }
}

fn is_sum_path(path: &syn::Path) -> bool {
    if path.is_ident("sum") {
        return true;
    }
    let root = oximo_root().ok().and_then(|root| syn::parse2::<syn::Path>(root).ok());
    path.segments.len() == 2
        && path.segments.last().is_some_and(|part| part.ident == "sum")
        && path.segments.first().is_some_and(|part| {
            part.ident == "oximo"
                || part.ident == "oximo_core"
                || root.as_ref().is_some_and(|root| part.ident == root.segments[0].ident)
        })
}

pub(crate) fn expand(input: TokenStream2) -> syn::Result<TokenStream2> {
    expand_in(input, None, &mut Captures::default())
}

fn expand_in(
    input: TokenStream2,
    inherited: Option<&Context>,
    captures: &mut Captures,
) -> syn::Result<TokenStream2> {
    let input = crate::index::rewrite_index_subscripts(input)?;
    let SumInput { model, unfused, body, mut binds, cond } = syn::parse2(input)?;
    let root = oximo_root()?;
    let mut anchor = TokenStream2::new();
    let context = match model {
        Some(model) => {
            if let Some(parent) = inherited
                && let Some(key) = captures.stable_key(&model)
                && stable_model(&parent.model).as_ref() == Some(&key)
            {
                Some(parent.clone())
            } else if captures.hoist && captures.stable_key(&model).is_some() {
                let arena = Ident::new(
                    &format!("__oximo_sum_capture_{}", captures.bindings.len()),
                    Span::mixed_site(),
                );
                captures.bindings.push((arena.clone(), model.clone()));
                Some(Context { model, arena })
            } else {
                let arena = Ident::new("__oximo_sum_model", Span::mixed_site());
                anchor = quote!(let #arena = (#model).__sum_context(););
                Some(Context { model, arena })
            }
        }
        None => inherited.cloned(),
    };
    let scope = captures.blocked.len();
    let previous_unfused = captures.unfused;
    captures.unfused |= unfused;
    let unfused = captures.unfused;
    for bind in &mut binds {
        if captures.unfused {
            bind.domain = rewrite(bind.domain.clone(), None, captures)?;
        }
        captures.block_pattern(&bind.pat);
    }
    let body = rewrite(body, context.as_ref(), captures)?;
    let body = if captures.unfused { quote!(#body) } else { fuse_product(&body, &root) };
    let cond = cond.map(|cond| rewrite(cond, context.as_ref(), captures)).transpose()?;
    captures.unfused = previous_unfused;
    captures.blocked.truncate(scope);

    if cond.is_none()
        && (unfused
            || binds.len() == 1
            || binds.iter().skip(1).any(|bind| has_control_flow(&bind.domain, false)))
    {
        let mut expr = body;
        for b in binds.iter().rev() {
            let param = b.closure_param();
            let used = crate::bind::mark_bindings_used(std::slice::from_ref(b));
            let domain = &b.domain;
            expr = if let Some(context) = &context {
                let arena = &context.arena;
                quote!(#root::__macro_support::sum_over_in(
                    #arena, &(#domain), |#param| { #used #expr },
                ))
            } else {
                quote!(#root::__macro_support::sum_over(&(#domain), |#param| { #used #expr }))
            };
        }
        return Ok(quote! {{ #anchor #expr }});
    }

    Ok(expand_loops(anchor, body, &binds, cond, context.as_ref(), &root))
}

fn expand_loops(
    anchor: TokenStream2,
    body: TokenStream2,
    binds: &[IndexBind],
    cond: Option<Expr>,
    context: Option<&Context>,
    root: &TokenStream2,
) -> TokenStream2 {
    let terms = Ident::new("__terms", Span::mixed_site());
    let filtered = cond.is_some();
    // Only literal inner ranges have an iteration count independent of outer
    // bindings and body side effects.
    let inner_count = if filtered {
        None
    } else {
        binds
            .iter()
            .skip(1)
            .try_fold(1_usize, |count, bind| count.checked_mul(literal_range_len(&bind.domain)?))
    };
    let mut inner = if let Some(cond) = cond {
        quote! { if #cond { #terms.push(#body); } }
    } else {
        TokenStream2::new()
    };
    for (index, b) in binds.iter().rev().enumerate() {
        let pat = &b.pat;
        let used = crate::bind::mark_bindings_used(std::slice::from_ref(b));
        let domain = &b.domain;
        let keys = if let Some(ty) = b.keys_of_type() {
            quote!(#root::__macro_support::keys_of::<#ty, _>(&(#domain)))
        } else {
            quote!(#root::__macro_support::keys_of(&(#domain)))
        };
        let count = (index + 1 == binds.len()).then_some(inner_count).flatten();
        let iter = Ident::new("__oximo_sum_keys", Span::mixed_site());
        let loop_keys = if count.is_some() { quote!(#iter) } else { keys.clone() };
        let loop_body = if !filtered && index == 0 {
            let key = Ident::new("__oximo_sum_key", Span::mixed_site());
            let param = b.closure_param();

            // Match the iterator callback's ownership.
            quote! {
                for #key in #loop_keys {
                    #terms.push(#root::__macro_support::evaluate_sum_callback(
                        #key, |#param| { #used #body }
                    ));
                }
            }
        } else {
            quote! {
                for #pat in #loop_keys {
                    #used
                    #inner
                }
            }
        };
        inner = if let Some(count) = count {
            let count = count as u128;
            let length = Ident::new("__oximo_sum_count", Span::mixed_site());
            quote! {
                match #keys {
                    #iter => {
                        #terms.reserve(
                            <::core::primitive::usize as ::core::convert::TryFrom<
                                ::core::primitive::u128
                            >>::try_from(#count).ok().and_then(|#length| {
                                ::core::iter::Iterator::size_hint(&#iter).0.checked_mul(#length)
                            }).unwrap_or(0)
                        );
                        #loop_body
                    }
                }
            }
        } else {
            loop_body
        };
    }
    let arena = if let Some(context) = &context {
        let arena = &context.arena;
        quote!(::core::option::Option::Some(#arena))
    } else {
        quote!(::core::option::Option::None)
    };
    let empty_message = if filtered {
        "sum! with an `if` filter produced no terms; use sum!(model, ...)"
    } else {
        "sum_over on empty domain"
    };
    quote! {{
        #anchor
        let mut #terms = #root::__macro_support::SumCollector::new(#arena);
        #inner
        #terms.finish().expect(#empty_message)
    }}
}

fn literal_range_len(domain: &Expr) -> Option<usize> {
    let range = match domain {
        Expr::Range(range) if range.attrs.is_empty() => range,
        Expr::Paren(paren) if paren.attrs.is_empty() => return literal_range_len(&paren.expr),
        _ => return None,
    };
    let integer = |bound: &Option<Box<Expr>>| {
        let Expr::Lit(literal) = bound.as_deref()? else { return None };
        let syn::Lit::Int(integer) = &literal.lit else { return None };
        if !literal.attrs.is_empty() {
            return None;
        }
        integer.base10_parse::<usize>().ok()
    };
    let start = integer(&range.start)?;
    let end = integer(&range.end)?;
    match range.limits {
        syn::RangeLimits::HalfOpen(_) => Some(end.saturating_sub(start)),
        syn::RangeLimits::Closed(_) if start <= end => end.checked_sub(start)?.checked_add(1),
        syn::RangeLimits::Closed(_) => Some(0),
    }
}

fn has_control_flow(body: &Expr, include_loop_exits: bool) -> bool {
    struct ControlFlow {
        found: bool,
        include_loop_exits: bool,
    }
    impl VisitMut for ControlFlow {
        fn visit_expr_mut(&mut self, expression: &mut Expr) {
            if matches!(
                expression,
                Expr::Return(_) | Expr::Try(_) | Expr::Yield(_) | Expr::Macro(_)
            ) || self.include_loop_exits
                && matches!(expression, Expr::Break(_) | Expr::Continue(_))
            {
                self.found = true;
            } else {
                visit_mut::visit_expr_mut(self, expression);
            }
        }
    }
    let mut control_flow = ControlFlow { found: false, include_loop_exits };
    control_flow.visit_expr_mut(&mut body.clone());
    control_flow.found
}

fn fuse_product(body: &Expr, root: &TokenStream2) -> TokenStream2 {
    match body {
        Expr::Paren(expr) if expr.attrs.is_empty() => return fuse_product(&expr.expr, root),
        Expr::Group(expr) if expr.attrs.is_empty() => return fuse_product(&expr.expr, root),
        _ => {}
    }
    if has_control_flow(body, true) {
        return quote!(#body);
    }
    if let Some(parts) = sum_chain(body) {
        return fuse_parts(&parts, root);
    }
    if product_parts(body).is_none() {
        return quote!(#body);
    }

    let recursive = product_count(body) <= 2;
    let expanded = lower_product(body, root, recursive, &std::cell::Cell::new(0), &|term| term);
    quote! {{
        use #root::__macro_support::SumProduct as _;
        use #root::__macro_support::ProductResult as _;
        #expanded
    }}
}

/// Most parts a fused `+`/`-` body may have, while longer bodies stay unfused.
const MAX_SUM_PARTS: usize = 8;

/// Split a left-associative `p1 +- p2 +- ...` body with at least one product
/// part into its parts.
fn sum_chain(body: &Expr) -> Option<Vec<(bool, &Expr)>> {
    let mut parts = Vec::new();
    let mut current = body;
    loop {
        match current {
            Expr::Paren(expr) if expr.attrs.is_empty() => current = &expr.expr,
            Expr::Group(expr) if expr.attrs.is_empty() => current = &expr.expr,
            Expr::Binary(expr)
                if expr.attrs.is_empty()
                    && matches!(expr.op, syn::BinOp::Add(_) | syn::BinOp::Sub(_)) =>
            {
                parts.push((matches!(expr.op, syn::BinOp::Sub(_)), &*expr.right));
                current = &expr.left;
            }
            _ => {
                parts.push((false, current));
                break;
            }
        }
    }

    parts.reverse();
    (parts.len() >= 2
        && parts.len() <= MAX_SUM_PARTS
        && parts.iter().any(|(_, part)| product_parts(part).is_some())
        && parts.iter().skip(2).all(|(_, part)| is_inert(part)))
    .then_some(parts)
}

/// Whether `expr` has no calls, blocks, macros, assignments or `&mut`, so it
/// cannot mutate or move what an earlier part borrows.
fn is_inert(expr: &Expr) -> bool {
    match expr {
        Expr::Lit(_) | Expr::Path(_) => true,
        Expr::Paren(e) => is_inert(&e.expr),
        Expr::Group(e) => is_inert(&e.expr),
        Expr::Field(e) => is_inert(&e.base),
        Expr::Index(e) => is_inert(&e.expr) && is_inert(&e.index),
        Expr::Reference(e) => e.mutability.is_none() && is_inert(&e.expr),
        Expr::Unary(e) => is_inert(&e.expr),
        Expr::Cast(e) => is_inert(&e.expr),
        Expr::Binary(e) => {
            !matches!(
                e.op,
                syn::BinOp::AddAssign(_)
                    | syn::BinOp::SubAssign(_)
                    | syn::BinOp::MulAssign(_)
                    | syn::BinOp::DivAssign(_)
                    | syn::BinOp::RemAssign(_)
                    | syn::BinOp::BitXorAssign(_)
                    | syn::BinOp::BitAndAssign(_)
                    | syn::BinOp::BitOrAssign(_)
                    | syn::BinOp::ShlAssign(_)
                    | syn::BinOp::ShrAssign(_)
            ) && is_inert(&e.left)
                && is_inert(&e.right)
        }
        _ => false,
    }
}

/// Fuse the parts when their types all allow it. Otherwise apply the source
/// operators, each before the next part is evaluated.
fn fuse_parts(parts: &[(bool, &Expr)], root: &TokenStream2) -> TokenStream2 {
    let counter = std::cell::Cell::new(0);
    let lowered = |part: &Expr| {
        if product_parts(part).is_some() {
            lower_product(part, root, product_count(part) <= 2, &counter, &|term| term)
        } else {
            let part = unparenthesized(part);
            quote!(#root::__macro_support::ProductValue(#part))
        }
    };
    let names: Vec<_> = (0..parts.len())
        .map(|index| Ident::new(&format!("__oximo_part_{index}"), Span::mixed_site()))
        .collect();
    let signs = parts.iter().map(|&(negated, _)| negated);
    let mut combine = quote!();
    for (index, (&(negated, _), name)) in parts.iter().zip(&names).enumerate() {
        combine = match (index, negated) {
            (0, _) => quote!(#name),
            (_, true) => quote!(#combine - #name),
            (_, false) => quote!(#combine + #name),
        };
    }

    let all = Ident::new("__oximo_parts", Span::mixed_site());
    let tag = Ident::new("__oximo_parts_tag", Span::mixed_site());
    let witness = Ident::new("__oximo_parts_type", Span::mixed_site());
    let fuse = Ident::new("__oximo_parts_fuse", Span::mixed_site());
    let mut fused = quote! {
        match (#(#names,)*) {
            #all => {
                #root::__macro_support::parts_type(#witness, &#all);
                let #tag = #root::__macro_support::parts_tag(&#all);
                (&&#tag).sum_parts(#all, [#(#signs),*], |(#(#names,)*)| #combine)
            }
        }
    };
    for (&(_, part), name) in parts.iter().zip(&names).rev() {
        let part = lowered(part);
        fused = quote!(match #part { #name => #fused });
    }

    let total = Ident::new("__oximo_parts_total", Span::mixed_site());
    let materialize = quote!(#root::__macro_support::ProductOperand::materialize);
    let mut unfused = quote!(#total);
    for (index, &(negated, part)) in parts.iter().enumerate().rev() {
        let part = lowered(part);
        let value = match (index, negated) {
            (0, _) => quote!(#materialize(#part)),
            (_, true) => quote!(#total - #materialize(#part)),
            (_, false) => quote!(#total + #materialize(#part)),
        };
        unfused = quote!(match #value { #total => #unfused });
    }

    quote! {{
        use #root::__macro_support::SumProduct as _;
        use #root::__macro_support::ProductResult as _;
        use #root::__macro_support::SumPartsDispatch as _;
        let #witness = ::core::marker::PhantomData;
        let mut #fuse = ::core::option::Option::None;
        loop {
            match #fuse {
                ::core::option::Option::Some(true) => break #fused,
                ::core::option::Option::Some(false) => {
                    let #tag = #root::__macro_support::parts_tag_of(#witness);
                    break (&&#tag).unfused(#unfused);
                }
                ::core::option::Option::None => {
                    let #tag = #root::__macro_support::parts_tag_of(#witness);
                    #fuse = ::core::option::Option::Some((&&#tag).fusible());
                }
            }
        }
    }}
}

/// Drop grouping that would become redundant inside a call argument.
fn unparenthesized(expr: &Expr) -> &Expr {
    match expr {
        Expr::Paren(inner) if inner.attrs.is_empty() => unparenthesized(&inner.expr),
        Expr::Group(inner) if inner.attrs.is_empty() => unparenthesized(&inner.expr),
        _ => expr,
    }
}

fn product_parts(body: &Expr) -> Option<(&Expr, &Expr)> {
    match body {
        Expr::Paren(expr) if expr.attrs.is_empty() => product_parts(&expr.expr),
        Expr::Group(expr) if expr.attrs.is_empty() => product_parts(&expr.expr),
        Expr::Binary(expr) if matches!(expr.op, syn::BinOp::Mul(_)) && expr.attrs.is_empty() => {
            Some((&expr.left, &expr.right))
        }
        _ => None,
    }
}

fn product_count(body: &Expr) -> usize {
    product_parts(body).map_or(0, |(left, right)| 1 + product_count(left) + product_count(right))
}

fn lower_product(
    body: &Expr,
    root: &TokenStream2,
    recursive: bool,
    counter: &std::cell::Cell<usize>,
    continuation: &dyn Fn(TokenStream2) -> TokenStream2,
) -> TokenStream2 {
    match body {
        Expr::Paren(expr) if expr.attrs.is_empty() => {
            return lower_product(&expr.expr, root, recursive, counter, continuation);
        }
        Expr::Group(expr) if expr.attrs.is_empty() => {
            return lower_product(&expr.expr, root, recursive, counter, continuation);
        }
        _ => {}
    }
    let fresh = |label: &str| {
        let index = counter.get();
        counter.set(index + 1);
        Ident::new(&format!("__oximo_product_{label}_{index}"), Span::mixed_site())
    };
    if let Some((left, right)) = product_parts(body) {
        let nested_left = product_parts(left).is_some();
        let operands = fresh("operands");
        let tag = fresh("tag");
        let result = fresh("result");
        let native_left = Ident::new("__oximo_native_left", Span::mixed_site());
        let native_right = Ident::new("__oximo_native_right", Span::mixed_site());
        let dispatch = |left, right| {
            let next = continuation(quote!(#result));
            quote! {
                match (#left, #right) {
                    #operands => {
                        let #tag = #root::__macro_support::product_tag(&#operands);
                        let #result = (&&#tag).sum_product(#operands)
                            .finish_product(|#native_left, #native_right| #native_left * #native_right);
                        #next
                    }
                }
            }
        };
        if recursive {
            return lower_product(left, root, true, counter, &|left| {
                if !nested_left {
                    return lower_product(right, root, true, counter, &|right| {
                        dispatch(left.clone(), right)
                    });
                }
                let witness = fresh("right_type");
                let preparation = fresh("preparation");
                let prepared = fresh("prepared");
                let pending = fresh("pending");
                let finish = fresh("finish");
                let right_operand = fresh("right");
                let next = lower_product(right, root, true, counter, &|right| {
                    quote! {
                        match #right {
                            #right_operand => {
                                #root::__macro_support::product_right_type(#witness, &#right_operand);
                                break #root::__macro_support::finish_product(#finish, #right_operand);
                            }
                        }
                    }
                });
                let operation = dispatch(quote!(#prepared), quote!(#right_operand));

                // We type-check the RHS arm first so autoref dispatch knows its
                // type. At runtime the preparation arm runs first.
                quote! {
                    let #witness = ::core::marker::PhantomData;
                    let mut #pending = ::core::option::Option::Some(#left);
                    let mut #finish = ::core::option::Option::None;
                    loop {
                        if let ::core::option::Option::Some(#finish) = #finish.take() {
                            #next
                        } else {
                            let #preparation = #root::__macro_support::product_left_tag(
                                #pending.as_ref().unwrap(), #witness
                            );
                            let #prepared = (&&#preparation).prepare_left(#pending.take().unwrap());
                            #finish = ::core::option::Option::Some(
                                #preparation.bind_finish(move |#right_operand| { #operation })
                            );
                        }
                    }
                }
            });
        }
        return dispatch(
            quote!(#root::__macro_support::ProductValue(#left)),
            quote!(#root::__macro_support::ProductValue(#right)),
        );
    }
    let value = fresh("value");
    let next = continuation(quote!(#root::__macro_support::ProductValue(#value)));
    quote! { match #body { #value => { #next } } }
}
