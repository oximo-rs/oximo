//! Sum-of-products bodies (`p1 +- p2 +- ...`) accumulated term by term.
//!
//! Parts are accumulated in a per-term buffer and merged once.
//! Terms that cannot be folded numerically remain symbolic and are built
//! using the source operators. This includes parameters, nonlinear or
//! compound parts, and additions exceeding `MAX_EAGER_COEFFICIENTS`.

use std::marker::PhantomData;

use rustc_hash::FxHashMap;

use super::product::{Expansion, ProductOperand, ProductValue, QuadraticProduct};
use super::{SumTerm, WeightedTerm, sealed};
use crate::quadratic_builder::push_quadratic;
use crate::{
    Degree, Dynamic, Expr, ExprArenaCell, ExprId, ExprInput, ExpressionDegree, QuadraticBuilder,
    QuadraticTerms,
};

type Counts = FxHashMap<ExprId, Option<usize>>;

fn negated(negate: bool, value: f64) -> f64 {
    if negate { -value } else { value }
}

/// One part of a fused sum-of-products body.
pub trait Part<'a>: ProductOperand {
    /// Whether the part is an integer, which the source operators add as one.
    const INTEGER: bool = false;

    /// The arena of an expression part; `None` for numeric scalars.
    fn arena(&self) -> Option<&'a ExprArenaCell>;

    /// Whether every expression this part holds belongs to `arena`.
    fn in_arena(&self, arena: &'a ExprArenaCell) -> bool;

    /// Add `self`, or `-self` when `negate`, to the builder's current term,
    /// or report that the part must stay symbolic.
    fn accumulate(
        &self,
        negate: bool,
        builder: &mut QuadraticBuilder<'a>,
        counts: &mut Counts,
    ) -> bool;
}

impl<'a, D: ExpressionDegree> Part<'a> for QuadraticProduct<'a, D> {
    fn arena(&self) -> Option<&'a ExprArenaCell> {
        Some(self.left.arena())
    }

    fn in_arena(&self, arena: &'a ExprArenaCell) -> bool {
        std::ptr::eq(arena, self.left.arena()) && std::ptr::eq(arena, self.right.arena())
    }

    fn accumulate(
        &self,
        negate: bool,
        builder: &mut QuadraticBuilder<'a>,
        counts: &mut Counts,
    ) -> bool {
        matches!(self.expansion(counts), Expansion::Numeric)
            && builder.add_product(negated(negate, self.weight), &self.left, &self.right).is_ok()
    }
}

impl<'a, D: Degree> Part<'a> for WeightedTerm<'a, D> {
    fn arena(&self) -> Option<&'a ExprArenaCell> {
        Some(self.expression.arena())
    }

    fn in_arena(&self, arena: &'a ExprArenaCell) -> bool {
        std::ptr::eq(arena, self.expression.arena())
    }

    fn accumulate(&self, negate: bool, builder: &mut QuadraticBuilder<'a>, _: &mut Counts) -> bool {
        matches!(
            builder.add_numeric_leaf(negated(negate, self.coefficient), &self.expression),
            Ok(true)
        )
    }
}

// Only oximo's own expression handles fuse.
macro_rules! expression_parts {
    ($($input:ty),*) => {$(
        impl<'a, 'b, D: Degree> Part<'a> for ProductValue<$input> {
            fn arena(&self) -> Option<&'a ExprArenaCell> {
                Some(self.0.arena())
            }

            fn in_arena(&self, arena: &'a ExprArenaCell) -> bool {
                std::ptr::eq(arena, self.0.arena())
            }

            fn accumulate(
                &self,
                negate: bool,
                builder: &mut QuadraticBuilder<'a>,
                _: &mut Counts,
            ) -> bool {
                matches!(builder.add_numeric_leaf(negated(negate, 1.0), &self.0), Ok(true))
            }
        }
    )*};
}
expression_parts!(Expr<'a, D>, &'b Expr<'a, D>);

macro_rules! scalar_parts {
    ($($scalar:ty => $integer:literal),*) => {$(
        impl<'a> Part<'a> for ProductValue<$scalar> {
            const INTEGER: bool = $integer;

            fn arena(&self) -> Option<&'a ExprArenaCell> {
                None
            }

            fn in_arena(&self, _: &'a ExprArenaCell) -> bool {
                true
            }

            fn accumulate(
                &self,
                negate: bool,
                builder: &mut QuadraticBuilder<'a>,
                _: &mut Counts,
            ) -> bool {
                builder.add_constant(negated(negate, f64::from(self.0))).is_ok()
            }
        }
    )*};
}
scalar_parts!(f64 => false, i32 => true);

/// The parts of one body, in source order.
pub trait PartList: Sized {
    /// The parts as their source operator operands.
    type Originals;
    /// Whether each part is subtracted.
    type Signs: Copy + std::fmt::Debug;
    fn materialize(self) -> Self::Originals;
}

/// Parts that can all be accumulated numerically.
pub trait FusedParts<'a>: PartList {
    /// Two leading integers add with integer overflow in the source
    /// operators, so the body stays unfused.
    const FUSIBLE: bool;
    fn arena(&self) -> Option<&'a ExprArenaCell>;
    fn in_arena(&self, arena: &'a ExprArenaCell) -> bool;
    fn accumulate(
        &self,
        signs: Self::Signs,
        builder: &mut QuadraticBuilder<'a>,
        counts: &mut Counts,
    ) -> bool;
}

macro_rules! part_tuples {
    ($len:literal; $($part:ident $index:tt),+) => {
        impl<$($part: ProductOperand),+> PartList for ($($part,)+) {
            type Originals = ($($part::Original,)+);
            type Signs = [bool; $len];
            fn materialize(self) -> Self::Originals {
                ($(self.$index.materialize(),)+)
            }
        }

        impl<'a, $($part: Part<'a>),+> FusedParts<'a> for ($($part,)+) {
            const FUSIBLE: bool = {
                let integers = [$($part::INTEGER),+];
                !(integers[0] && integers[1])
            };

            fn arena(&self) -> Option<&'a ExprArenaCell> {
                None $(.or_else(|| self.$index.arena()))+
            }

            fn in_arena(&self, arena: &'a ExprArenaCell) -> bool {
                true $(&& self.$index.in_arena(arena))+
            }

            fn accumulate(
                &self,
                signs: [bool; $len],
                builder: &mut QuadraticBuilder<'a>,
                counts: &mut Counts,
            ) -> bool {
                $(
                    // Every `+` after the first part must fit the eager limit.
                    let mark = if $index == 0 { None } else { builder.begin_part() };
                    if ($index != 0 && mark.is_none())
                        || !self.$index.accumulate(signs[$index], builder, counts)
                        || mark.is_some_and(|mark| !builder.part_fits(mark))
                    {
                        return false;
                    }
                )+
                true
            }
        }
    };
}
part_tuples!(2; A 0, B 1);
part_tuples!(3; A 0, B 1, C 2);
part_tuples!(4; A 0, B 1, C 2, D 3);
part_tuples!(5; A 0, B 1, C 2, D 3, E 4);
part_tuples!(6; A 0, B 1, C 2, D 3, E 4, F 5);
part_tuples!(7; A 0, B 1, C 2, D 3, E 4, F 5, G 6);
part_tuples!(8; A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7);

/// A type-only receiver for autoref dispatch at the macro call site.
#[derive(Debug)]
pub struct PartsTag<T>(PhantomData<fn(T)>);

pub fn parts_tag<T>(_: &T) -> PartsTag<T> {
    PartsTag(PhantomData)
}

/// The tag of the parts type that `parts_type` records.
pub fn parts_tag_of<T>(_: PhantomData<T>) -> PartsTag<T> {
    PartsTag(PhantomData)
}

/// Record the parts type before the code that chooses how to evaluate them.
pub fn parts_type<T>(_: PhantomData<T>, _: &T) {}

/// Fuse the parts when all of them support it, else apply the source operators.
pub trait SumPartsDispatch<T: PartList> {
    type Output<O>;
    fn fusible(self) -> bool;
    fn sum_parts<O>(
        self,
        parts: T,
        signs: T::Signs,
        combine: fn(T::Originals) -> O,
    ) -> Self::Output<O>;
    /// Wrap the value of the source operators applied one by one.
    fn unfused<O>(self, value: O) -> Self::Output<O>;
}

impl<'a, T: FusedParts<'a>> SumPartsDispatch<T> for &&PartsTag<T> {
    type Output<O> = FusedSum<T, O>;
    fn fusible(self) -> bool {
        T::FUSIBLE
    }
    fn sum_parts<O>(
        self,
        parts: T,
        signs: T::Signs,
        combine: fn(T::Originals) -> O,
    ) -> FusedSum<T, O> {
        FusedSum(Fused::Parts { parts, signs, combine })
    }
    fn unfused<O>(self, value: O) -> FusedSum<T, O> {
        FusedSum(Fused::Value(value))
    }
}

impl<T: PartList> SumPartsDispatch<T> for &PartsTag<T> {
    type Output<O> = ProductValue<O>;
    fn fusible(self) -> bool {
        false
    }
    fn sum_parts<O>(
        self,
        parts: T,
        _: T::Signs,
        combine: fn(T::Originals) -> O,
    ) -> ProductValue<O> {
        ProductValue(combine(parts.materialize()))
    }
    fn unfused<O>(self, value: O) -> ProductValue<O> {
        ProductValue(value)
    }
}

/// One iteration of a fused sum-of-products body.
pub struct FusedSum<T: PartList, O>(Fused<T, O>);

enum Fused<T: PartList, O> {
    Parts {
        parts: T,
        signs: T::Signs,
        combine: fn(T::Originals) -> O,
    },
    /// The source operators' value, for parts that do not fuse.
    Value(O),
}

impl<T: PartList, O> FusedSum<T, O> {
    fn into_value(self) -> O {
        match self.0 {
            Fused::Parts { parts, combine, .. } => combine(parts.materialize()),
            Fused::Value(value) => value,
        }
    }
}

impl<'a, T: FusedParts<'a>, O: ExprInput<'a>> FusedSum<T, O> {
    fn arena(&self) -> Option<&'a ExprArenaCell> {
        match &self.0 {
            Fused::Parts { parts, .. } => parts.arena(),
            Fused::Value(value) => Some(value.as_expression().arena()),
        }
    }

    fn in_arena(&self, arena: &'a ExprArenaCell) -> bool {
        match &self.0 {
            Fused::Parts { parts, .. } => parts.in_arena(arena),
            Fused::Value(value) => std::ptr::eq(arena, value.as_expression().arena()),
        }
    }
}

impl<T: PartList + std::fmt::Debug, O: std::fmt::Debug> std::fmt::Debug for FusedSum<T, O> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Fused::Parts { parts, signs, .. } => {
                f.debug_struct("FusedSum").field("parts", parts).field("signs", signs).finish()
            }
            Fused::Value(value) => f.debug_tuple("FusedSum").field(value).finish(),
        }
    }
}

#[derive(Debug)]
enum Segment<S> {
    Numeric(QuadraticTerms),
    Symbolic(S),
}

/// Numeric terms stream into one builder while others become ordered segments.
#[derive(Debug)]
pub struct PartsBuffer<'a, S> {
    arena: Option<&'a ExprArenaCell>,
    anchored: bool,
    same_arena: bool,
    builder: Option<QuadraticBuilder<'a>>,
    pending: bool,
    segments: Vec<Segment<S>>,
    coefficient_counts: Counts,
    terms: usize,
}

impl<S> PartsBuffer<'_, S> {
    fn flush(&mut self) {
        if self.pending {
            self.segments.push(Segment::Numeric(self.builder.as_mut().unwrap().build_terms()));
            self.pending = false;
        }
    }
}

impl<'a, T, O> sealed::Term<'a> for FusedSum<T, O>
where
    T: FusedParts<'a>,
    O: ExprInput<'a>,
{
}

impl<'a, T, O> SumTerm<'a> for FusedSum<T, O>
where
    T: FusedParts<'a>,
    O: ExprInput<'a>,
{
    type Degree = <O::Degree as Degree>::Computed;
    type Buffer = PartsBuffer<'a, Self>;
    type Evaluated = Self;

    fn evaluate(self) -> Self {
        self
    }

    fn buffer(arena: Option<&'a ExprArenaCell>, terms: usize) -> Self::Buffer {
        PartsBuffer {
            arena,
            anchored: arena.is_some(),
            same_arena: true,
            builder: None,
            pending: false,
            segments: Vec::new(),
            coefficient_counts: FxHashMap::default(),
            terms,
        }
    }

    fn reserve(buffer: &mut Self::Buffer, additional: usize) {
        buffer.terms = buffer.terms.max(additional);
    }

    fn push(buffer: &mut Self::Buffer, term: Self) {
        let Some(arena) = buffer.arena.or_else(|| term.arena()) else {
            debug_assert!(
                false,
                "a sum-of-products body yielding an expression has an expression part"
            );
            buffer.segments.push(Segment::Symbolic(term));
            return;
        };
        buffer.arena = Some(arena);
        if !term.in_arena(arena) {
            buffer.same_arena = false;
            return;
        }

        if let Fused::Parts { parts, signs, .. } = &term.0 {
            let builder = buffer
                .builder
                .get_or_insert_with(|| QuadraticBuilder::for_sum(arena, buffer.terms));
            builder.begin_term();
            let accepted = parts.accumulate(*signs, builder, &mut buffer.coefficient_counts);
            if builder.end_term(accepted) {
                buffer.pending = true;
                return;
            }
        }

        buffer.flush();
        buffer.segments.push(Segment::Symbolic(term));
    }

    fn finish(mut buffer: Self::Buffer) -> Option<Expr<'a, Self::Degree>> {
        assert!(
            buffer.same_arena,
            "{}",
            if buffer.anchored {
                "sum! terms belong to a different model"
            } else {
                "expressions belong to different arenas"
            }
        );
        let Some(arena) = buffer.arena else {
            return Expr::__sum_terms(buffer.segments.into_iter().map(|segment| match segment {
                Segment::Symbolic(term) => term.into_value().into_expression(),
                Segment::Numeric(_) => unreachable!("numeric segments need an arena"),
            }))
            .map(Expr::into_degree);
        };
        if buffer.segments.is_empty() {
            return Some(
                buffer
                    .builder
                    .unwrap_or_else(|| QuadraticBuilder::new(arena))
                    .build()
                    .into_degree(),
            );
        }
        buffer.flush();

        Some(
            Expr::__sum_terms_in(
                arena,
                buffer.segments.into_iter().map(|segment| match segment {
                    Segment::Numeric(terms) => {
                        Expr::<Dynamic>::build(arena, |arena| push_quadratic(arena, terms))
                    }
                    Segment::Symbolic(term) => term.into_value().into_expression().into_dynamic(),
                }),
            )
            .into_degree(),
        )
    }
}
