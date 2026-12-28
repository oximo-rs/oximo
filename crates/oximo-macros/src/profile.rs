//! `profile!`: declare a backend's function-in-set support.
//!
//! Generates the backend struct with a support table in its documentation,
//! compile-time `Supports` implementations, checks that declared
//! reformulations emit pairs the backend supports directly, and a static
//! runtime `SolverProfile`.

use proc_macro2::TokenStream as TokenStream2;
use quote::{ToTokens, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{
    Attribute, ExprClosure, Ident, ItemStruct, LitStr, Path, Token, bracketed, parenthesized,
};

/// Resolve the path prefix of `oximo-solver`, directly or through the umbrella crate.
fn solver_root() -> syn::Result<TokenStream2> {
    crate::dependency_path(&[("oximo-solver", quote!()), ("oximo", quote!(::solver))], "profile!")
}

enum Route {
    Native,
    NativeIf(Path),
    After(Path),
    NativeIfElse(Path, Path),
}

impl Parse for Route {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let kind: Ident = input.parse()?;
        match kind.to_string().as_str() {
            "native" => Ok(Self::Native),
            "native_if" => {
                let content;
                parenthesized!(content in input);
                let condition = content.parse()?;
                expect_end(&content, "`native_if` takes one condition")?;
                Ok(Self::NativeIf(condition))
            }
            "after" => {
                let content;
                parenthesized!(content in input);
                let reformulation = content.parse()?;
                expect_end(&content, "`after` takes one reformulation")?;
                Ok(Self::After(reformulation))
            }
            "native_if_else" => {
                let content;
                parenthesized!(content in input);
                let condition = content.parse()?;
                content.parse::<Token![,]>()?;
                let reformulation = content.parse()?;
                expect_end(&content, "`native_if_else` takes a condition and a reformulation")?;
                Ok(Self::NativeIfElse(condition, reformulation))
            }
            _ => Err(syn::Error::new(
                kind.span(),
                "expected `native`, `native_if(C)`, `after(R)` or `native_if_else(C, R)`",
            )),
        }
    }
}

/// Fail on tokens left inside a delimited group.
fn expect_end(content: ParseStream, message: &str) -> syn::Result<()> {
    if content.is_empty() { Ok(()) } else { Err(content.error(message)) }
}

/// Fail on attributes before a line that takes none.
fn reject_attrs(attrs: &[Attribute], line: &str) -> syn::Result<()> {
    match attrs.first() {
        Some(attr) => Err(syn::Error::new_spanned(
            attr,
            format!("attributes are not allowed on {line}; only pair entries take `#[cfg(..)]`"),
        )),
        None => Ok(()),
    }
}

struct Entry {
    attrs: Vec<Attribute>,
    function: Path,
    sets: Vec<Path>,
    route: Route,
}

enum OperatorItem {
    Unary(Ident),
    Binary(Ident),
    Plain(Ident),
}

impl Parse for OperatorItem {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let ident: Ident = input.parse()?;
        if ident == "Unary" {
            let content;
            parenthesized!(content in input);
            let op = content.parse()?;
            expect_end(&content, "`Unary(..)` takes one operator")?;
            Ok(Self::Unary(op))
        } else if ident == "Binary" {
            let content;
            parenthesized!(content in input);
            let op = content.parse()?;
            expect_end(&content, "`Binary(..)` takes one operator")?;
            Ok(Self::Binary(op))
        } else {
            Ok(Self::Plain(ident))
        }
    }
}

impl OperatorItem {
    fn name(&self) -> String {
        match self {
            Self::Unary(op) | Self::Binary(op) | Self::Plain(op) => op.to_string(),
        }
    }
}

enum Operators {
    All,
    AllExcept(Vec<OperatorItem>),
    Only(Vec<OperatorItem>),
}

struct Rule {
    rejects: ExprClosure,
    reason: LitStr,
}

struct ProfileInput {
    item: ItemStruct,
    name: LitStr,
    entries: Vec<Entry>,
    operators: Operators,
    rules: Vec<Rule>,
}

fn operator_list(input: ParseStream) -> syn::Result<Vec<OperatorItem>> {
    let content;
    let brackets = bracketed!(content in input);
    let items: Vec<_> =
        Punctuated::<OperatorItem, Token![,]>::parse_terminated(&content)?.into_iter().collect();
    if items.is_empty() {
        return Err(syn::Error::new(brackets.span.join(), "list at least one operator"));
    }
    Ok(items)
}

impl Parse for ProfileInput {
    #[expect(clippy::too_many_lines, reason = "one linear pass over the declaration grammar")]
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let item: ItemStruct = input.parse()?;
        if !item.generics.params.is_empty() {
            return Err(syn::Error::new_spanned(
                &item.generics,
                "backend structs cannot be generic",
            ));
        }
        if let Some(clause) = &item.generics.where_clause {
            return Err(syn::Error::new_spanned(
                clause,
                "backend structs cannot have a `where` clause",
            ));
        }
        let mut name = None;
        let mut entries = Vec::new();
        let mut operators = None;
        let mut rules = Vec::new();

        while !input.is_empty() {
            let attrs = input.call(Attribute::parse_outer)?;
            if input.peek(Ident) && input.peek2(Token![=]) {
                reject_attrs(&attrs, "`name =` and `operators =`")?;
                let key: Ident = input.parse()?;
                input.parse::<Token![=]>()?;
                let duplicate = match key.to_string().as_str() {
                    "name" => name.is_some(),
                    "operators" => operators.is_some(),
                    _ => false,
                };
                if duplicate {
                    return Err(syn::Error::new(key.span(), format!("duplicate `{key} =`")));
                }
                match key.to_string().as_str() {
                    "name" => {
                        let value = input.parse::<LitStr>()?;
                        if value.value().trim().is_empty() {
                            return Err(syn::Error::new_spanned(value, "the name cannot be empty"));
                        }
                        name = Some(value);
                    }
                    "operators" => {
                        operators = Some(if input.peek(syn::token::Bracket) {
                            Operators::Only(operator_list(input)?)
                        } else {
                            let all: Ident = input.parse()?;
                            if all != "all" {
                                return Err(syn::Error::new(
                                    all.span(),
                                    "expected `all` or `[..]`",
                                ));
                            }
                            if input.peek(Ident) {
                                let except: Ident = input.parse()?;
                                if except != "except" {
                                    return Err(syn::Error::new(
                                        except.span(),
                                        "expected `except`",
                                    ));
                                }
                                Operators::AllExcept(operator_list(input)?)
                            } else {
                                Operators::All
                            }
                        });
                    }
                    _ => return Err(syn::Error::new(key.span(), "expected `name` or `operators`")),
                }
                input.parse::<Token![;]>()?;
                continue;
            }
            if input.peek(Ident)
                && input.peek2(syn::token::Paren)
                && input.fork().parse::<Ident>()? == "reject"
            {
                reject_attrs(&attrs, "`reject(..)`")?;
                input.parse::<Ident>()?;
                let content;
                parenthesized!(content in input);
                let rejects = content.parse()?;
                content.parse::<Token![,]>()?;
                let reason: LitStr = content.parse()?;
                expect_end(&content, "`reject` takes a closure and a reason")?;
                if reason.value().trim().is_empty() {
                    return Err(syn::Error::new_spanned(reason, "the reason cannot be empty"));
                }
                input.parse::<Token![;]>()?;
                rules.push(Rule { rejects, reason });
                continue;
            }

            if let Some(attr) = attrs.iter().find(|attr| !attr.path().is_ident("cfg")) {
                return Err(syn::Error::new_spanned(
                    attr,
                    "pair entries take only `#[cfg(..)]` attributes",
                ));
            }
            for attr in &attrs {
                attr.meta.require_list()?;
            }
            let function: Path = input.parse()?;
            input.parse::<Token![in]>()?;
            let content;
            let brackets = bracketed!(content in input);
            let sets: Vec<Path> =
                Punctuated::<Path, Token![,]>::parse_terminated(&content)?.into_iter().collect();
            if sets.is_empty() {
                return Err(syn::Error::new(brackets.span.join(), "list at least one set"));
            }
            input.parse::<Token![=>]>()?;
            let route = input.parse()?;
            input.parse::<Token![;]>()?;
            entries.push(Entry { attrs, function, sets, route });
        }

        let name = name.ok_or_else(|| input.error("missing `name = \"..\";`"))?;
        if entries.is_empty() {
            return Err(input.error("declare at least one `Function in [Set, ..] => route;` pair"));
        }
        let operators = operators.ok_or_else(|| {
            input.error(
                "missing `operators = all;`, `operators = all except [..];` or `operators = [..];`",
            )
        })?;
        let mut pairs = std::collections::HashSet::new();
        for entry in &entries {
            validate_entry(entry)?;
            let mut cfgs: Vec<String> = entry
                .attrs
                .iter()
                .map(|attr| attr.to_token_stream().to_string().replace(' ', ""))
                .collect();
            cfgs.sort();
            for set in &entry.sets {
                let key = (cfgs.clone(), item_key(&entry.function), item_key(set));
                if !pairs.insert(key) {
                    return Err(syn::Error::new_spanned(
                        set,
                        format!(
                            "`{}` in `{}` is declared twice",
                            path_text(&entry.function),
                            path_text(set)
                        ),
                    ));
                }
            }
        }
        Ok(Self { item, name, entries, operators, rules })
    }
}

/// Resolve a function, set, condition, or reformulation.
/// Single identifiers refer to `oximo_core::target::vocabulary` while
///  longer paths are used as written.
fn resolve(path: &Path, core: &TokenStream2) -> TokenStream2 {
    match path.get_ident() {
        Some(ident) => quote!(#core::target::vocabulary::#ident),
        None => path.to_token_stream(),
    }
}

/// The short names of `oximo_core::target::vocabulary`.
const VOCABULARY: [&str; 27] = [
    "SingleVariable",
    "ScalarConstant",
    "ScalarAffine",
    "ScalarQuadratic",
    "ScalarNonlinear",
    "ScalarDynamic",
    "AnyScalar",
    "VectorAffine",
    "SymmetricAffine",
    "VariableVector",
    "Indicator",
    "Integer",
    "Binary",
    "SemiContinuous",
    "SemiInteger",
    "LessThan",
    "GreaterThan",
    "EqualTo",
    "Interval",
    "ObjectiveSet",
    "SecondOrderCone",
    "RotatedSecondOrderCone",
    "PositiveSemidefiniteCone",
    "IndicatorSet",
    "Sos1",
    "Sos2",
    "SpecialOrderedSet",
];

/// Returns the vocabulary name of a built-in item, matching only its last path
/// segment. Thus `oximo_core::VectorAffineData`,
/// `target::vocabulary::VectorAffine`, and `VectorAffine` are equivalent.
/// `ScalarFunctionData<D>` maps to the name of degree `D`.
fn vocabulary_name(path: &Path) -> Option<&'static str> {
    let last = path.segments.last()?;
    let name = last.ident.to_string();
    if name == "ScalarFunctionData" {
        let syn::PathArguments::AngleBracketed(args) = &last.arguments else { return None };
        let [syn::GenericArgument::Type(syn::Type::Path(degree))] =
            args.args.iter().collect::<Vec<_>>()[..]
        else {
            return None;
        };

        return match degree.path.segments.last()?.ident.to_string().as_str() {
            "Affine" => Some("ScalarAffine"),
            "Quadratic" => Some("ScalarQuadratic"),
            "Nonlinear" => Some("ScalarNonlinear"),
            "Constant" => Some("ScalarConstant"),
            "Dynamic" => Some("ScalarDynamic"),
            _ => None,
        };
    }

    if !last.arguments.is_none() {
        return None;
    }

    let alias = match name.as_str() {
        "VectorAffineData" => "VectorAffine",
        "SymmetricAffineData" => "SymmetricAffine",
        "VariableVectorData" => "VariableVector",
        "IndicatorFunctionData" => "Indicator",
        "AnyScalarFunctionData" => "AnyScalar",
        other => other,
    };

    VOCABULARY.iter().copied().find(|known| *known == alias)
}

/// The key two spellings of the same declared item share.
fn item_key(path: &Path) -> String {
    vocabulary_name(path).map_or_else(|| path_text(path), str::to_owned)
}

/// Reject declarations whose impls the macro generates itself.
fn validate_entry(entry: &Entry) -> syn::Result<()> {
    const DERIVED_FUNCTIONS: [&str; 3] = ["ScalarConstant", "ScalarDynamic", "AnyScalar"];

    if let Some(name) = vocabulary_name(&entry.function)
        && DERIVED_FUNCTIONS.contains(&name)
    {
        return Err(syn::Error::new_spanned(
            &entry.function,
            format!(
                "`{name}` is admitted wherever `ScalarAffine` is, by an impl `profile!` \
                 generates; declare `ScalarAffine` instead"
            ),
        ));
    }

    for path in std::iter::once(&entry.function).chain(&entry.sets) {
        if vocabulary_name(path) == Some("SpecialOrderedSet") {
            return Err(syn::Error::new_spanned(
                path,
                "declare `VariableVector in [Sos1]` and `VariableVector in [Sos2]`; \
                 the `SpecialOrderedSet` pair is generated from them",
            ));
        }
    }

    Ok(())
}

/// A documentation link to a declared item, resolved like [`resolve`].
fn doc_link(path: &Path, core_doc: &str) -> String {
    if let Some(ident) = path.get_ident() {
        format!("[`{ident}`]({core_doc}::target::vocabulary::{ident})")
    } else {
        let text = path_text(path);
        format!("[`{text}`]({text})")
    }
}

fn path_text(path: &Path) -> String {
    path.to_token_stream().to_string().replace(' ', "")
}

fn route_tokens(route: &Route, core: &TokenStream2) -> (TokenStream2, TokenStream2) {
    let target = quote!(#core::target);
    match route {
        Route::Native => (quote!(#target::Native), quote!(#target::RouteKind::Native)),
        Route::NativeIf(c) => {
            let c = resolve(c, core);
            (
                quote!(#target::NativeIf<#c>),
                quote!(#target::RouteKind::NativeIf(<#c as #target::Condition>::INFO)),
            )
        }
        Route::After(r) => {
            let r = resolve(r, core);
            (
                quote!(#target::After<#r>),
                quote!(#target::RouteKind::After(<#r as #target::Reformulation>::INFO)),
            )
        }
        Route::NativeIfElse(c, r) => {
            let c = resolve(c, core);
            let r = resolve(r, core);
            (
                quote!(#target::NativeIfElse<#c, #r>),
                quote!(#target::RouteKind::NativeIfElse(
                    <#c as #target::Condition>::INFO,
                    <#r as #target::Reformulation>::INFO
                )),
            )
        }
    }
}

fn route_doc(route: &Route, core_doc: &str) -> String {
    match route {
        Route::Native => "native".into(),
        Route::NativeIf(c) => format!("native if {}", doc_link(c, core_doc)),
        Route::After(r) => format!("after {}", doc_link(r, core_doc)),
        Route::NativeIfElse(c, r) => {
            format!(
                "native if {}, otherwise after {}",
                doc_link(c, core_doc),
                doc_link(r, core_doc)
            )
        }
    }
}

fn operator_tokens(items: &[OperatorItem], solver: &TokenStream2) -> TokenStream2 {
    let operators = items.iter().map(|item| match item {
        OperatorItem::Unary(op) => {
            quote!(#solver::ExpressionOperator::Unary(#solver::UnaryOp::#op))
        }
        OperatorItem::Binary(op) => {
            quote!(#solver::ExpressionOperator::Binary(#solver::BinaryOp::#op))
        }
        OperatorItem::Plain(op) => quote!(#solver::ExpressionOperator::#op),
    });
    quote!(#solver::capability::operator_bits(&[#(#operators),*]))
}

fn cfg_attrs(attrs: &[Attribute]) -> Vec<&Attribute> {
    attrs.iter().filter(|attr| attr.path().is_ident("cfg")).collect()
}

/// Turn `#[cfg(x)]` into `#[cfg_attr(x, doc = text)]` so table rows follow features.
fn cfg_doc(attrs: &[&Attribute], text: &str) -> TokenStream2 {
    if attrs.is_empty() {
        return quote!(#[doc = #text]);
    }

    // Parsing accepts only list-form `cfg`s.
    let predicates = attrs.iter().filter_map(|attr| attr.meta.require_list().ok()).map(|list| {
        let tokens = &list.tokens;
        quote!(#tokens)
    });
    quote!(#[cfg_attr(all(#(#predicates),*), doc = #text)])
}

#[expect(
    clippy::too_many_lines,
    reason = "one pass emits impls, runtime entries, assertions and docs"
)]
pub(crate) fn expand(input: TokenStream2) -> syn::Result<TokenStream2> {
    let ProfileInput { mut item, name, entries, operators, rules } = syn::parse2(input)?;
    let solver = solver_root()?;
    let core = quote!(#solver::core);
    let core_doc =
        solver.to_string().replace(' ', "").trim_start_matches("::").to_owned() + "::core";
    let backend = &item.ident;

    let mut impls = Vec::new();
    let mut runtime = Vec::new();
    let mut assertions = Vec::new();
    let mut rows = Vec::new();

    // `VariableVector` in `Sos1` and in `Sos2`.
    let mut sos_kinds: [Vec<(Vec<&Attribute>, TokenStream2)>; 2] = [Vec::new(), Vec::new()];

    for entry in &entries {
        let cfgs = cfg_attrs(&entry.attrs);
        let function = resolve(&entry.function, &core);
        let function_doc = doc_link(&entry.function, &core_doc);
        let (route_type, route_kind) = route_tokens(&entry.route, &core);
        let mut set_docs = Vec::new();

        for set in &entry.sets {
            let set_ty = resolve(set, &core);
            set_docs.push(doc_link(set, &core_doc));
            impls.push(quote! {
                #(#cfgs)*
                impl #core::Supports<#function, #set_ty> for #backend {
                    type Route = #route_type;
                }
            });
            runtime.push(quote! {
                #(#cfgs)*
                #solver::SupportEntry::new::<#function, #set_ty>(#route_kind),
            });
            if vocabulary_name(&entry.function) == Some("VariableVector") {
                let kind = match vocabulary_name(set) {
                    Some("Sos1") => Some(0),
                    Some("Sos2") => Some(1),
                    _ => None,
                };
                if let Some(kind) = kind {
                    sos_kinds[kind].push((cfgs.clone(), route_type.clone()));
                }
            }
        }

        if let Route::After(r) | Route::NativeIfElse(_, r) = &entry.route {
            let r = resolve(r, &core);
            assertions.push(quote! {
                #(#cfgs)*
                let _ = __oximo_assert_emits::<#backend, <#r as #core::target::Reformulation>::Emits>;
            });
        }

        let row = format!(
            "| {function_doc} | {} | {} |",
            set_docs.join(", "),
            route_doc(&entry.route, &core_doc)
        );
        rows.push(cfg_doc(&cfgs, &row));
    }

    // A runtime `SosType` registers `VariableVector`-in-`SpecialOrderedSet`,
    // admitted when both kinds are, as `SolverProfile` admits it at run time.
    for (cfgs1, route1) in &sos_kinds[0] {
        for (cfgs2, route2) in &sos_kinds[1] {
            let route = if route1.to_string() == route2.to_string() {
                route1.clone()
            } else {
                quote!(#core::target::Joint<#route1, #route2>)
            };
            impls.push(quote! {
                #(#cfgs1)*
                #(#cfgs2)*
                impl #core::Supports<#core::VariableVectorData, #core::SpecialOrderedSet>
                    for #backend
                {
                    type Route = #route;
                }
            });
        }
    }

    // Constant and dynamic-degree scalars are admitted wherever affine
    // functions are, in scalar sets.
    // Constants take the affine route while dynamic functions are classified when solving.
    let affine = quote!(#core::ScalarFunctionData<#core::Affine>);
    let affine_route = quote!(<#backend as #core::Supports<#affine, S>>::Route);
    for (function, route) in [
        (quote!(#core::ScalarFunctionData<#core::Constant>), affine_route.clone()),
        (
            quote!(#core::ScalarFunctionData<#core::Dynamic>),
            quote!(<#affine_route as #core::target::Route>::Dynamic),
        ),
        (
            quote!(#core::AnyScalarFunctionData),
            quote!(<#affine_route as #core::target::Route>::Dynamic),
        ),
    ] {
        impls.push(quote! {
            impl<S: #core::target::DynamicScalarSet> #core::Supports<#function, S> for #backend
            where
                #backend: #core::Supports<#affine, S>,
            {
                type Route = #route;
            }
        });
    }

    let (operator_bits, operator_doc) = match &operators {
        Operators::All => (
            quote!(#solver::capability::operator_bits(#solver::ExpressionOperator::ALL)),
            "All expression operators.".to_owned(),
        ),
        Operators::AllExcept(items) => {
            let excluded = operator_tokens(items, &solver);
            let names: Vec<_> = items.iter().map(|item| format!("`{}`", item.name())).collect();
            (
                quote!(#solver::capability::operator_bits(#solver::ExpressionOperator::ALL) & !#excluded),
                format!("All expression operators except {}.", names.join(", ")),
            )
        }
        Operators::Only(items) => {
            let names: Vec<_> = items.iter().map(|item| format!("`{}`", item.name())).collect();
            (operator_tokens(items, &solver), format!("Only {}.", names.join(", ")))
        }
    };

    let rule_tokens = rules.iter().map(|Rule { rejects, reason }| {
        quote!(#solver::CombinationRule {
            rejects: #rejects,
            reason: ::std::borrow::Cow::Borrowed(#reason),
        },)
    });
    let rule_docs: Vec<String> =
        rules.iter().map(|rule| format!("- {}", rule.reason.value())).collect();

    let header = [
        String::new(),
        "# Supported function-in-set pairs".into(),
        String::new(),
        format!(
            "Generated by `profile!`. Models typed with [`Model::<{backend}>`]({core_doc}::Model) \
             reject other pairs at compile time; untyped models reject them when solving."
        ),
        String::new(),
        "| Function | Sets | Support |".into(),
        "|---|---|---|".into(),
    ];
    let mut footer = vec![
        String::new(),
        format!(
            "Constant and dynamic-degree functions ([`ScalarConstant`]({core_doc}::target::vocabulary::ScalarConstant), \
             [`ScalarDynamic`]({core_doc}::target::vocabulary::ScalarDynamic), \
             [`AnyScalar`]({core_doc}::target::vocabulary::AnyScalar)) are accepted wherever \
             `ScalarAffine` is; the degree of a dynamic function is classified when solving."
        ),
        String::new(),
        format!("**Operators.** {operator_doc}"),
    ];
    if !rule_docs.is_empty() {
        footer.push(String::new());
        footer.push("**Combination rules.** Checked when solving:".into());
        footer.push(String::new());
        footer.extend(rule_docs);
    }

    let header_attrs = header.iter().map(|line| quote!(#[doc = #line]));
    let footer_attrs = footer.iter().map(|line| quote!(#[doc = #line]));
    let existing = std::mem::take(&mut item.attrs);
    let (docs, other): (Vec<_>, Vec<_>) =
        existing.into_iter().partition(|attr| attr.path().is_ident("doc"));

    // A `#[cfg]` on the struct gates everything generated for it.
    let item_cfgs: Vec<_> = other.iter().filter(|attr| attr.path().is_ident("cfg")).collect();
    let impls = impls.iter().map(|tokens| quote!(#(#item_cfgs)* #tokens));
    let vis = &item.vis;
    let struct_token = &item.struct_token;
    let fields = &item.fields;
    let semi = &item.semi_token;
    let profile_name = name.value();
    let static_doc = format!("The static support profile of {profile_name}.");

    Ok(quote! {
        #(#docs)*
        #(#header_attrs)*
        #(#rows)*
        #(#footer_attrs)*
        #(#other)*
        #vis #struct_token #backend #fields #semi

        #(#item_cfgs)*
        impl #core::Target for #backend {}

        #(#impls)*

        #(#item_cfgs)*
        const _: () = {
            #[allow(dead_code)]
            fn __oximo_assert_emits<T, L>()
            where
                T: #core::SupportsAll<L>,
                L: #core::target::PairList,
            {
            }
            #(#assertions)*
        };

        #(#item_cfgs)*
        impl #backend {
            #vis const NAME: &'static str = #name;

            #[doc = #static_doc]
            #[doc = ""]
            #[doc = "Option-dependent backends narrow this profile in `Solver::profile`."]
            #vis fn static_profile() -> &'static #solver::SolverProfile {
                static PROFILE: #solver::SolverProfile = #solver::SolverProfile::from_static(
                    #backend::NAME,
                    &[#(#runtime)*],
                    #operator_bits,
                    &[#(#rule_tokens)*],
                );
                &PROFILE
            }
        }

        #(#item_cfgs)*
        impl #core::target::CheckedTarget for #backend {
            type Report = #solver::CompatibilityReport;

            fn admission(model: &#core::ModelCore) -> ::core::result::Result<(), Self::Report> {
                #solver::retarget::admission(#backend::static_profile(), model)
            }

            fn supports_directly(
                function: #core::SemanticType,
                set: #core::SemanticType,
            ) -> bool {
                #solver::retarget::supports_directly(#backend::static_profile(), function, set)
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::ProfileInput;
    use quote::quote;

    fn parse(body: proc_macro2::TokenStream) -> Result<(), String> {
        syn::parse2::<ProfileInput>(quote! {
            pub struct Backend;
            name = "backend";
            #body
            operators = all;
        })
        .map(drop)
        .map_err(|error| error.to_string())
    }

    fn rejects(body: proc_macro2::TokenStream, message: &str) {
        let error = parse(body).expect_err("the declaration is rejected");
        assert!(error.contains(message), "{error:?} does not mention {message:?}");
    }

    #[test]
    fn accepts_every_route_form() {
        parse(quote! {
            ScalarAffine in [LessThan, GreaterThan] => native;
            #[cfg(feature = "q")]
            ScalarQuadratic in [LessThan] => native_if(ConeRepresentable);
            Indicator in [IndicatorSet] => after(IndicatorBigM);
            VariableVector in [Sos1] => native_if_else(SelectedConfiguration, SosBinary);
            VariableVector in [Sos2] => after(SosBinary);
            self::Custom in [self::CustomSet] => native;
            reject(|f| f.signature.has_psd(), "no PSD");
        })
        .unwrap();
    }

    #[test]
    fn rejects_input_it_would_discard() {
        rejects(
            quote!(ScalarAffine in [LessThan] => after(IndicatorBigM, extra);),
            "one reformulation",
        );
        rejects(
            quote!(ScalarAffine in [LessThan] => native_if(RuntimeDegree, extra);),
            "one condition",
        );
        rejects(
            quote!(ScalarAffine in [LessThan] => native_if_else(A, B, C);),
            "a condition and a reformulation",
        );
        rejects(quote!(ScalarAffine in [] => native;), "at least one set");
        rejects(quote!(#[doc = "x"] ScalarAffine in [LessThan] => native;), "only `#[cfg(..)]`");
        rejects(quote!(#[cfg = "x"] ScalarAffine in [LessThan] => native;), "expected `(`");
        rejects(
            quote!(ScalarAffine in [LessThan] => native; #[cfg(x)] reject(|_| true, "r");),
            "not allowed on `reject(..)`",
        );
        rejects(
            quote!(ScalarAffine in [LessThan] => native; reject(|_| true, "r", extra);),
            "a closure and a reason",
        );
        rejects(quote!(ScalarAffine in [LessThan] => native; reject(|_| true, " ");), "reason");
    }

    #[test]
    fn rejects_empty_names_operators_and_profiles() {
        let empty_name = syn::parse2::<ProfileInput>(quote! {
            pub struct Backend;
            name = "";
            ScalarAffine in [LessThan] => native;
            operators = all;
        });
        assert!(empty_name.is_err());
        let no_operators = syn::parse2::<ProfileInput>(quote! {
            pub struct Backend;
            name = "backend";
            ScalarAffine in [LessThan] => native;
            operators = all except [];
        });
        assert!(no_operators.is_err());
        let attributed_operators = syn::parse2::<ProfileInput>(quote! {
            pub struct Backend;
            name = "backend";
            ScalarAffine in [LessThan] => native;
            #[cfg(x)]
            operators = all;
        });
        assert!(attributed_operators.is_err());
        rejects(quote!(), "at least one");
        let where_clause = syn::parse2::<ProfileInput>(quote! {
            pub struct Backend where u8: Copy;
            name = "backend";
            ScalarAffine in [LessThan] => native;
            operators = all;
        });
        assert!(where_clause.is_err());
    }

    #[test]
    fn rejects_pairs_the_macro_generates_or_spells_differently() {
        rejects(quote!(ScalarDynamic in [LessThan] => native;), "declare `ScalarAffine`");
        rejects(quote!(AnyScalar in [LessThan] => native;), "declare `ScalarAffine`");
        rejects(quote!(ScalarConstant in [LessThan] => native;), "declare `ScalarAffine`");
        rejects(quote!(VariableVector in [SpecialOrderedSet] => native;), "generated from them");
        rejects(
            quote!(VariableVector in [oximo_core::SpecialOrderedSet] => native;),
            "generated from them",
        );
        rejects(
            quote!(oximo_core::AnyScalarFunctionData in [LessThan] => native;),
            "declare `ScalarAffine`",
        );
        rejects(
            quote!(oximo_core::ScalarFunctionData<oximo_core::Constant> in [LessThan] => native;),
            "declare `ScalarAffine`",
        );
        rejects(
            quote!(ScalarFunctionData<Dynamic> in [LessThan] => native;),
            "declare `ScalarAffine`",
        );
    }

    #[test]
    fn detects_duplicates_across_spellings_and_cfg_order() {
        rejects(
            quote! {
                ScalarAffine in [LessThan] => native;
                oximo_core::target::vocabulary::ScalarAffine in [LessThan] => native;
            },
            "declared twice",
        );
        rejects(
            quote! {
                #[cfg(a)] #[cfg(b)] ScalarAffine in [LessThan] => native;
                #[cfg(b)] #[cfg(a)] ScalarAffine in [LessThan] => native;
            },
            "declared twice",
        );
        rejects(
            quote! {
                VectorAffine in [SecondOrderCone] => native;
                oximo_core::VectorAffineData in [oximo_core::SecondOrderCone] => native;
            },
            "declared twice",
        );
        rejects(
            quote! {
                ScalarAffine in [LessThan] => native;
                ScalarFunctionData<oximo_core::Affine> in [LessThan] => native;
            },
            "declared twice",
        );
        rejects(
            quote!(ScalarAffine in [LessThan] => native; operators = [Unary(Exp, Log)];),
            "one operator",
        );
        parse(quote! {
            #[cfg(a)] ScalarAffine in [LessThan] => native;
            #[cfg(not(a))] ScalarAffine in [LessThan] => after(IndicatorBigM);
        })
        .unwrap();
    }
}
