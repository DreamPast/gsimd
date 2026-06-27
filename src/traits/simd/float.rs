use core::ops::{Div, DivAssign};

use crate::{CommonSimdTrait, FloatTrait};

/// Trait for floating-point SIMD vector types.
///
/// Extends [`CommonSimdTrait`] with floating-point-specific operations.
pub trait FloatSimdTrait:
    CommonSimdTrait<Scalar: FloatTrait> + Div<Self, Output = Self> + DivAssign<Self>
{
    /// Produces a mask indicating which lanes are finite.
    fn is_finite(self) -> Self::Mask;
    /// Produces a mask indicating which lanes are infinite (positive or negative).
    fn is_infinity(self) -> Self::Mask;
    /// Produces a mask indicating which lanes are normal floating-point values.
    fn is_normal(self) -> Self::Mask;
    /// Produces a mask indicating which lanes are subnormal (denormal) values.
    fn is_subnormal(self) -> Self::Mask;
    /// Produces a mask indicating which lanes are NaN.
    fn is_nan(self) -> Self::Mask;
    /// Produces a mask indicating which lanes are zero (positive or negative).
    fn is_zero(self) -> Self::Mask;

    /// Produces a mask indicating which lanes are positive infinity.
    fn is_positive_infinity(self) -> Self::Mask;
    /// Produces a mask indicating which lanes are negative infinity.
    fn is_negative_infinity(self) -> Self::Mask;
    /// Produces a mask indicating which lanes are positive zero.
    fn is_positive_zero(self) -> Self::Mask;
    /// Produces a mask indicating which lanes are negative zero.
    fn is_negative_zero(self) -> Self::Mask;
    /// Produces a mask indicating lanes where either `self` or `rhs` is NaN.
    #[inline(always)]
    fn is_either_nan(self, rhs: Self) -> Self::Mask {
        self.is_nan() | rhs.is_nan()
    }

    /// Lane-wise masked division.
    ///
    /// For each lane, returns `self / rhs` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_div(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        (self / rhs).blend(mask, alter)
    }
    /// Lane-wise zero-masked division.
    ///
    /// For each lane, returns `self / rhs` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_div(self, mask: Self::Mask, rhs: Self) -> Self {
        (self / rhs).blendz(mask)
    }

    /// Returns a vector with all lanes set to NaN.
    #[inline(always)]
    fn nan() -> Self {
        Self::splat(Self::Scalar::NAN)
    }
    /// Returns a vector with all lanes set to positive infinity.
    #[inline(always)]
    fn inf() -> Self {
        Self::splat(Self::Scalar::INFINITY)
    }
    /// Returns a vector with all lanes set to negative infinity.
    #[inline(always)]
    fn neg_inf() -> Self {
        Self::splat(Self::Scalar::NEG_INFINITY)
    }

    /// Approximate reciprocal: `1.0 / self` for each lane.
    #[inline(always)]
    fn estimated_recip(self) -> Self {
        Self::one() / self
    }
    /// Lane-wise square root.
    fn sqrt(self) -> Self;
    /// Approximate reciprocal square root for each lane.
    ///
    /// Computed as `self.sqrt().estimated_recip()`.
    #[inline(always)]
    fn estimated_rsqrt(self) -> Self {
        self.sqrt().estimated_recip()
    }

    /// Lane-wise truncation (round toward zero).
    fn trunc(self) -> Self;
    /// Lane-wise ceiling (round toward positive infinity).
    fn ceil(self) -> Self;
    /// Lane-wise floor (round toward negative infinity).
    fn floor(self) -> Self;
    /// Lane-wise round half away from zero.
    fn round_away(self) -> Self;
    /// Lane-wise round half to even.
    fn round_even(self) -> Self;

    /// Lane-wise truncation to signed integers (round toward zero).
    fn trunc_int(self) -> Self::IntSimd;
    /// Lane-wise ceiling to signed integers (round toward positive infinity).
    fn ceil_int(self) -> Self::IntSimd;
    /// Lane-wise floor to signed integers (round toward negative infinity).
    fn floor_int(self) -> Self::IntSimd;
    /// Lane-wise round half away from zero to signed integers.
    fn round_away_int(self) -> Self::IntSimd;
    /// Lane-wise round half to even to signed integers.
    fn round_even_int(self) -> Self::IntSimd;

    /// Lane-wise fast truncation to signed integers (round toward zero).
    fn fast_trunc_int(self) -> Self::IntSimd;
    /// Lane-wise fast ceiling to signed integers (round toward positive infinity).
    fn fast_ceil_int(self) -> Self::IntSimd;
    /// Lane-wise fast floor to signed integers (round toward negative infinity).
    fn fast_floor_int(self) -> Self::IntSimd;
    /// Lane-wise fast round half away from zero to signed integers.
    fn fast_round_away_int(self) -> Self::IntSimd;
    /// Lane-wise fast round half to even to signed integers.
    fn fast_round_even_int(self) -> Self::IntSimd;
}
