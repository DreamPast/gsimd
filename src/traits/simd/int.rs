use crate::{CommonSimdTrait, IntTrait, NumTrait};
use core::ops::{
    BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Shl, ShlAssign, Shr,
    ShrAssign,
};

/// Trait for integer SIMD vector types.
///
/// Extends [`CommonSimdTrait`] with integer-specific operations.
pub trait IntSimdTrait:
    CommonSimdTrait<Scalar: IntTrait>
    + BitAnd<Self, Output = Self>
    + BitOr<Self, Output = Self>
    + BitXor<Self, Output = Self>
    + Not<Output = Self>
    + Shl<Self, Output = Self>
    + Shr<Self, Output = Self>
    //
    + BitAndAssign<Self>
    + BitOrAssign<Self>
    + BitXorAssign<Self>
    + ShlAssign<Self>
    + ShrAssign<Self>
    //
    + Eq
    + Ord
{
    /// Lane-wise high-half multiplication.
    ///
    /// Returns the upper half of each full-width lane product. Signed integer
    /// lanes use signed multiplication; unsigned lanes use unsigned multiplication.
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        self.zip_map(rhs, Self::Scalar::mulhi)
    }

    /// Lane-wise bitwise `!self & rhs`.
    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        !self & rhs
    }
    /// Lane-wise bitwise XNOR: `!(self ^ rhs)`.
    #[inline(always)]
    fn exclusive_neither(self, rhs: Self) -> Self {
        !(self ^ rhs)
    }
    /// Lane-wise bit select using `self` as a bit mask.
    ///
    /// For every bit, returns the bit from `yes` where the corresponding bit in
    /// `self` is set, and the bit from `no` otherwise.
    #[inline(always)]
    fn bitselect(self, yes: Self, no: Self) -> Self {
        no ^ (self & (yes ^ no))
    }

    /// Lane-wise masked bitwise AND.
    ///
    /// For each lane, returns `self & rhs` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_and(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        (self & rhs).blend(mask, alter)
    }
    /// Lane-wise masked bitwise OR.
    ///
    /// For each lane, returns `self | rhs` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_or(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        (self | rhs).blend(mask, alter)
    }
    /// Lane-wise masked bitwise XOR.
    ///
    /// For each lane, returns `self ^ rhs` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_xor(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        (self ^ rhs).blend(mask, alter)
    }
    /// Lane-wise masked bitwise NOT.
    ///
    /// For each lane, returns `!self` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_not(self, mask: Self::Mask, alter: Self) -> Self {
        (!self).blend(mask , alter)
    }
    /// Lane-wise masked `not_then_and`.
    ///
    /// For each lane, returns `!self & rhs` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_not_then_and(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        self.not_then_and(rhs).blend(mask, alter)
    }

    /// Lane-wise zero-masked bitwise AND.
    ///
    /// For each lane, returns `self & rhs` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_and(self, mask: Self::Mask, rhs: Self) -> Self {
        (self & rhs).blendz(mask)
    }
    /// Lane-wise zero-masked bitwise OR.
    ///
    /// For each lane, returns `self | rhs` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_or(self, mask: Self::Mask, rhs: Self) -> Self {
        (self | rhs).blendz(mask)
    }
    /// Lane-wise zero-masked bitwise XOR.
    ///
    /// For each lane, returns `self ^ rhs` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_xor(self, mask: Self::Mask, rhs: Self) -> Self {
        (self ^ rhs).blendz(mask)
    }
    /// Lane-wise zero-masked bitwise NOT.
    ///
    /// For each lane, returns `!self` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_not(self, mask: Self::Mask) -> Self {
       (!self).blendz(mask)
    }
    /// Lane-wise zero-masked `not_then_and`.
    ///
    /// For each lane, returns `!self & rhs` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_not_then_and(self, mask: Self::Mask, rhs: Self) -> Self {
        self.not_then_and(rhs).blendz(mask)
    }

    /// Bitwise AND reduction across all lanes.
    #[inline(always)]
    fn reduce_and(self) -> Self::Scalar {
        self.reduce(
            #[inline(always)]
            |a, b| a & b,
        )
    }
    /// Bitwise OR reduction across all lanes.
    #[inline(always)]
    fn reduce_or(self) -> Self::Scalar {
        self.reduce(
            #[inline(always)]
            |a, b| a | b,
        )
    }
    /// Bitwise XOR reduction across all lanes.
    #[inline(always)]
    fn reduce_xor(self) -> Self::Scalar {
        self.reduce(
            #[inline(always)]
            |a, b| a ^ b,
        )
    }
    /// Lane-wise average rounded toward negative infinity.
    ///
    /// This is computed without overflowing the lane type.
    #[inline(always)]
    fn avg_floor(self, rhs: Self) -> Self {
        (self & rhs) + ((self ^ rhs) >> Self::one())
    }
    /// Lane-wise average rounded toward positive infinity.
    ///
    /// This is computed without overflowing the lane type.
    #[inline(always)]
    fn avg_ceil(self, rhs: Self) -> Self {
        (self | rhs) - ((self ^ rhs) >> Self::one())
    }
    /// Lane-wise absolute difference in the lane type.
    ///
    /// For signed integer lanes, differences that do not fit in the signed lane
    /// type wrap in the same way as scalar two's-complement arithmetic.
    #[inline(always)]
    fn abs_diff(self, rhs: Self) -> Self {
        self.simd_max(rhs) - self.simd_min(rhs)
    }
    /// Produces a mask indicating which lanes contain even integer values.
    #[inline(always)]
    fn is_even_integer(self) -> Self::Mask {
        Self::simd_eq(self & Self::one(), Self::zero())
    }
    /// Produces a mask indicating which lanes contain odd integer values.
    #[inline(always)]
    fn is_odd_integer(self) -> Self::Mask {
        Self::simd_ne(self & Self::one(), Self::zero())
    }

    /// Lane-wise saturating addition.
    fn saturating_add(self, rhs: Self) -> Self;
    /// Lane-wise saturating subtraction.
    fn saturating_sub(self, rhs: Self) -> Self;
    /// Lane-wise saturating absolute value.
    fn saturating_abs(self) -> Self;
    /// Lane-wise saturating negation.
    fn saturating_neg(self) -> Self;

    /// Lane-wise masked saturating addition.
    ///
    /// For each lane, returns `self.saturating_add(rhs)` where the mask is set,
    /// and `alter` otherwise.
    #[inline(always)]
    fn mask_saturating_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        self.saturating_add(rhs).blend(mask,  alter)
    }
    /// Lane-wise masked saturating subtraction.
    ///
    /// For each lane, returns `self.saturating_sub(rhs)` where the mask is set,
    /// and `alter` otherwise.
    #[inline(always)]
    fn mask_saturating_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        self.saturating_sub(rhs).blend(mask,  alter)
    }
    /// Lane-wise masked saturating absolute value.
    ///
    /// For each lane, returns `self.saturating_abs()` where the mask is set,
    /// and `alter` otherwise.
    #[inline(always)]
    fn mask_saturating_abs(self, mask: Self::Mask, alter: Self) -> Self {
        self.saturating_abs().blend(mask,  alter)
    }
    /// Lane-wise masked saturating negation.
    ///
    /// For each lane, returns `self.saturating_neg()` where the mask is set,
    /// and `alter` otherwise.
    #[inline(always)]
    fn mask_saturating_neg(self, mask: Self::Mask, alter: Self) -> Self {
        self.saturating_neg().blend(mask,  alter)
    }

    /// Lane-wise zero-masked saturating addition.
    ///
    /// For each lane, returns `self.saturating_add(rhs)` where the mask is set,
    /// and zero otherwise.
    #[inline(always)]
    fn maskz_saturating_add(self, mask: Self::Mask, rhs: Self) -> Self {
        self.saturating_add(rhs).blendz(mask)
    }
    /// Lane-wise zero-masked saturating subtraction.
    ///
    /// For each lane, returns `self.saturating_sub(rhs)` where the mask is set,
    /// and zero otherwise.
    #[inline(always)]
    fn maskz_saturating_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        self.saturating_sub(rhs).blendz(mask)
    }
    /// Lane-wise zero-masked saturating absolute value.
    ///
    /// For each lane, returns `self.saturating_abs()` where the mask is set,
    /// and zero otherwise.
    #[inline(always)]
    fn maskz_saturating_abs(self, mask: Self::Mask) -> Self {
        self.saturating_abs().blendz(mask)
    }
    /// Lane-wise zero-masked saturating negation.
    ///
    /// For each lane, returns `self.saturating_neg()` where the mask is set,
    /// and zero otherwise.
    #[inline(always)]
    fn maskz_saturating_neg(self, mask: Self::Mask) -> Self {
        self.saturating_neg().blendz(mask)
    }

    /// Lane-wise rotate left by `count` bits.
    fn rol(self, count: Self) -> Self;
    /// Lane-wise rotate right by `count` bits.
    fn ror(self, count: Self) -> Self;

    /// Lane-wise masked shift left.
    ///
    /// For each lane, returns `self << count` where the mask is set, and `alter` otherwise.
    /// Every lane's shift count must be less than the scalar lane bit width.
    #[inline(always)]
    fn mask_shl(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        ( self << count).blend(mask, alter)
    }
    /// Lane-wise masked shift right.
    ///
    /// For each lane, returns `self >> count` where the mask is set, and `alter` otherwise.
    /// Every lane's shift count must be less than the scalar lane bit width.
    #[inline(always)]
    fn mask_shr(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        ( self >> count).blend(mask, alter)
    }

    /// Lane-wise zero-masked shift left.
    ///
    /// For each lane, returns `self << count` where the mask is set, and zero otherwise.
    /// Every lane's shift count must be less than the scalar lane bit width.
    #[inline(always)]
    fn maskz_shl(self, mask: Self::Mask, count: Self) -> Self {
        ( self << count).blendz(mask)
    }
    /// Lane-wise zero-masked shift right.
    ///
    /// For each lane, returns `self >> count` where the mask is set, and zero otherwise.
    /// Every lane's shift count must be less than the scalar lane bit width.
    #[inline(always)]
    fn maskz_shr(self, mask: Self::Mask, count: Self) -> Self {
        ( self >> count).blendz(mask)
    }

    /// Uniform shift left by `count` bits across all lanes.
    ///
    /// `count` must be less than the scalar lane bit width.
    #[inline(always)]
    fn shl_same(self, count: usize) -> Self {
        debug_assert!(count < core::mem::size_of::<Self::Scalar>() * 8);
        self << Self::splat(Self::Scalar::from_usize(count))
    }
    /// Uniform shift right by `count` bits across all lanes.
    ///
    /// `count` must be less than the scalar lane bit width.
    #[inline(always)]
    fn shr_same(self, count: usize) -> Self {
        debug_assert!(count < core::mem::size_of::<Self::Scalar>() * 8);
        self >> Self::splat(Self::Scalar::from_usize(count))
    }
    /// Uniform rotate left by `count` bits across all lanes.
    #[inline(always)]
    fn rol_same(self, count: usize) -> Self {
        debug_assert!(count < core::mem::size_of::<Self::Scalar>() * 8);
        self.rol(Self::splat(Self::Scalar::from_usize(count)))
    }
    /// Uniform rotate right by `count` bits across all lanes.
    #[inline(always)]
    fn ror_same(self, count: usize) -> Self {
        debug_assert!(count < core::mem::size_of::<Self::Scalar>() * 8);
        self.ror(Self::splat(Self::Scalar::from_usize(count)))
    }

    /// Lane-wise population count (number of set bits).
    #[inline(always)]
    fn popcount(self) -> Self {
        self.map(
            #[inline(always)]
            |x| Self::Scalar::from_u32(x.popcount()),
        )
    }
    /// Lane-wise masked population count.
    ///
    /// For each lane, returns `self.popcount()` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_popcount(self, mask: Self::Mask, alter: Self) -> Self {
        self.popcount().blend(mask, alter)
    }
    /// Lane-wise zero-masked population count.
    ///
    /// For each lane, returns `self.popcount()` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_popcount(self, mask: Self::Mask) -> Self {
        self.popcount().blendz(mask)
    }

    /// Lane-wise count of leading zero bits.
    #[inline(always)]
    fn clz(self) -> Self {
        self.map(
            #[inline(always)]
            |x| Self::Scalar::from_u32(x.clz()),
        )
    }
    /// Lane-wise masked leading zero count.
    ///
    /// For each lane, returns `self.clz()` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_clz(self, mask: Self::Mask, alter: Self) -> Self {
        self.clz().blend(mask, alter)
    }
    /// Lane-wise zero-masked leading zero count.
    ///
    /// For each lane, returns `self.clz()` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_clz(self, mask: Self::Mask) -> Self {
        self.clz().blendz(mask)
    }

    /// Lane-wise count of trailing zero bits.
    #[inline(always)]
    fn ctz(self) -> Self {
        self.map(
            #[inline(always)]
            |x| Self::Scalar::from_u32(x.ctz()),
        )
    }
    /// Lane-wise masked trailing zero count.
    ///
    /// For each lane, returns `self.ctz()` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_ctz(self, mask: Self::Mask, alter: Self) -> Self {
        self.ctz().blend(mask, alter)
    }
    /// Lane-wise zero-masked trailing zero count.
    ///
    /// For each lane, returns `self.ctz()` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_ctz(self, mask: Self::Mask) -> Self {
        self.ctz().blendz(mask)
    }

    /// Lane-wise bit reversal.
    #[inline(always)]
    fn bitreverse(self) -> Self {
        self.map(
            #[inline(always)]
            |x| x.bitreverse(),
        )
    }
    /// Lane-wise masked bit reversal.
    ///
    /// For each lane, returns `self.bitreverse()` where the mask is set, and
    /// `alter` otherwise.
    #[inline(always)]
    fn mask_bitreverse(self, mask: Self::Mask, alter: Self) -> Self {
        self.bitreverse().blend(mask, alter)
    }
    /// Lane-wise zero-masked bit reversal.
    ///
    /// For each lane, returns `self.bitreverse()` where the mask is set, and zero
    /// otherwise.
    #[inline(always)]
    fn maskz_bitreverse(self, mask: Self::Mask) -> Self {
        self.bitreverse().blendz(mask)
    }
}
