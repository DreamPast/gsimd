use crate::{NarrowableNumTrait, NumTrait, WidenableNumTrait};

mod common;
pub use common::CommonSimdTrait;

mod float;
pub use float::FloatSimdTrait;

mod int;
pub use int::IntSimdTrait;

mod math;
pub use math::{Float32MathSimdTrait, Float64MathSimdTrait};

pub trait FloatTransmutableSimdTrait: CommonSimdTrait {
    type FloatSimd: FloatSimdTrait<Mask = Self::Mask, IntSimd = Self::IntSimd, UintSimd = Self::UintSimd>;
    fn transmute_float(self) -> Self::FloatSimd;
}

pub trait WidenableSimdTrait: CommonSimdTrait<Scalar: WidenableNumTrait> {
    /// SIMD type with twice the scalar width and half the lane count.
    type WidenedSimd: CommonSimdTrait<Scalar = <Self::Scalar as WidenableNumTrait>::Widened>;
    /// Widens the lower half of the lanes with sign-extended.
    fn widen_lower(self) -> Self::WidenedSimd;
    /// Widens the upper half of the lanes with sign-extended.
    fn widen_higher(self) -> Self::WidenedSimd;
    /// Multiplies the lower half of the lanes after widening.
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        self.widen_lower() * rhs.widen_lower()
    }
    /// Multiplies the upper half of the lanes after widening.
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        self.widen_higher() * rhs.widen_higher()
    }
    /// Multiplies the lower half of the lanes after widening and adds `acc`.
    #[inline(always)]
    fn widen_mul_add_lower(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        self.widen_mul_lower(rhs) + acc
    }
    /// Multiplies the upper half of the lanes after widening and adds `acc`.
    #[inline(always)]
    fn widen_mul_add_higher(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        self.widen_mul_higher(rhs) + acc
    }
    /// Pairwise widen multiply-add.
    ///
    /// Each output lane `i` is
    /// `self[2*i] * rhs[2*i] + self[2*i+1] * rhs[2*i+1]`, evaluated in the
    /// widened scalar type.
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd
    where
        <Self::Scalar as WidenableNumTrait>::Widened: NumTrait,
    {
        Self::WidenedSimd::from_fn(
            #[inline(always)]
            |i| {
                let lo = i * 2;
                let hi = lo + 1;
                self[lo]
                    .widen()
                    .fast_mul(rhs[lo].widen())
                    .fast_add(self[hi].widen().fast_mul(rhs[hi].widen()))
            },
        )
    }
    /// Dot product evaluated in the widened scalar type.
    ///
    /// The reduction order is lane order and the widened scalar's fast arithmetic
    /// is used for each multiply-add step.
    #[inline(always)]
    fn dot_widen(self, rhs: Self) -> <Self::Scalar as WidenableNumTrait>::Widened
    where
        <Self::Scalar as WidenableNumTrait>::Widened: NumTrait,
    {
        let products = self.pairwise_widen_mul_add(rhs);
        products.reduce_add()
    }
}

pub trait NarrowableSimdTrait: CommonSimdTrait<Scalar: NarrowableNumTrait> {
    /// SIMD type with half the scalar width and twice the lane count.
    type NarrowedSimd: CommonSimdTrait<Scalar = <Self::Scalar as NarrowableNumTrait>::Narrowed>;
    /// Combines two vectors by converting each lane to the narrower scalar type.
    ///
    /// For integer, this is a wrapping/truncating conversion.
    /// For floating-point, this converts round in platform-defined way.
    fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd;
    /// Combines two vectors by saturating each lane to the narrower scalar range.
    fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd;
}
