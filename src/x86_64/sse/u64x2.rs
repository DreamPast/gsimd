use core::arch::x86_64::*;

use super::super::I32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, MaskTrait,
    x86_64::macros::{impl_arith, impl_bitop, impl_x86_narrow_128, trait_impl_shuffle_sse_i64},
};

impl_x86_narrow_128!(Uint64x2, Uint32x4, i64_i32, unsigned);

impl FloatTransmutableSimdTrait for Uint64x2 {
    type FloatSimd = Float64x2;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { Float64x2(_mm_castsi128_pd(self.0)) }
    }
}

impl CommonSimdTrait for Uint64x2 {
    type Scalar = u64;
    type Mask = Mask2;
    type FixedArray = [u64; 2];

    type IntSimd = Int64x2;
    type UintSimd = Self;
    #[inline(always)]
    fn transmute_int(self) -> Int64x2 {
        Int64x2(self.0)
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint64x2 {
        self
    }

    #[inline(always)]
    fn simd_lt(self, rhs: Self) -> Self::Mask {
        unsafe {
            let sign = _mm_set1_epi64x(i64::MIN);
            let l = _mm_xor_si128(self.0, sign);
            let r = _mm_xor_si128(rhs.0, sign);
            Mask2(_mm_cmpgt_epi64(r, l))
        }
    }
    #[inline(always)]
    fn simd_le(self, rhs: Self) -> Self::Mask {
        self.simd_lt(rhs) | self.simd_eq(rhs)
    }
    #[inline(always)]
    fn simd_gt(self, rhs: Self) -> Self::Mask {
        rhs.simd_lt(self)
    }
    #[inline(always)]
    fn simd_ge(self, rhs: Self) -> Self::Mask {
        rhs.simd_le(self)
    }
    #[inline(always)]
    fn simd_eq(self, rhs: Self) -> Self::Mask {
        Mask2(unsafe { _mm_cmpeq_epi64(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ne(self, rhs: Self) -> Self::Mask {
        !self.simd_eq(rhs)
    }

    trait_impl_uint_sign!();

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm_set1_epi64x(value as i64)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm_setzero_si128()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        Self(Int64x2::scalar_other_zero(value as i64).0)
    }
    #[inline(always)]
    fn iota() -> Self {
        Self(Self::IntSimd::iota().0)
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        Self(Self::IntSimd::iota_reverse().0)
    }
    trait_impl_int_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe {
            Self(_mm_or_si128(
                _mm_and_si128(mask.0, self.0),
                _mm_andnot_si128(mask.0, no.0),
            ))
        }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm_movemask_pd(_mm_castsi128_pd(self.0)) as u32 as usize }
    }

    trait_impl_shuffle_sse_i64!();
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe { Self(_mm_shuffle_epi32::<0b01001110>(self.0)) }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        match OFFSET {
            0 => self,
            1 => self.reverse(),
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        match OFFSET {
            0 => self,
            1 => self.reverse(),
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            (
                Self(_mm_unpacklo_epi64(self.0, rhs.0)),
                Self(_mm_unpackhi_epi64(self.0, rhs.0)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            (
                Self(_mm_unpacklo_epi64(self.0, rhs.0)),
                Self(_mm_unpackhi_epi64(self.0, rhs.0)),
            )
        }
    }
}

impl_arith!(Uint64x2, _mm_add_epi64, _mm_sub_epi64);

impl IntSimdTrait for Uint64x2 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe { Self(crate::x86_64::macros::mulhi_epu64_128(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm_andnot_si128(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        crate::generic::fallback::uint_saturating_add(self, rhs)
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        crate::generic::fallback::uint_saturating_sub(self, rhs)
    }
    #[inline(always)]
    fn saturating_abs(self) -> Self {
        self
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        Self::zero()
    }

    #[inline(always)]
    fn rol(self, count: Self) -> Self {
        self.zip_map(
            count,
            #[inline(always)]
            |x, y| x.rotate_left(y as u32),
        )
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        self.zip_map(
            count,
            #[inline(always)]
            |x, y| x.rotate_right(y as u32),
        )
    }
}

impl_bitop!(Uint64x2, 128);

impl I32ShiftConstSimdTrait for Uint64x2 {
    #[inline(always)]
    fn shl_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm_slli_epi64::<COUNT>(self.0)) }
    }
    #[inline(always)]
    fn shr_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm_srli_epi64::<COUNT>(self.0)) }
    }
}

impl_for_simd_common!(Uint64x2);
impl_for_simd_int!(Uint64x2);
