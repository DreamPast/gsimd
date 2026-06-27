use core::arch::x86_64::*;

use super::super::I32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, IntSimdTrait, WidenableSimdTrait,
    x86_64::macros::{
        compact_odd_bits_to_usize, impl_arith, impl_bitop, impl_x86_narrow_128,
        trait_impl_deinterleave_sse_i16, trait_impl_rotate_sse_i16,
        trait_impl_shuffle_between_sse_i16, trait_impl_shuffle_sse_i16,
    },
};

impl WidenableSimdTrait for Int16x8 {
    type WidenedSimd = Int32x4;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Int32x4(_mm_cvtepi16_epi32(self.0)) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Int32x4(_mm_cvtepi16_epi32(_mm_srli_si128(self.0, 8))) }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Int32x4(_mm_madd_epi16(self.0, rhs.0)) }
    }
}

impl_x86_narrow_128!(Int16x8, Int8x16, i16_i8, _mm_packs_epi16);

impl CommonSimdTrait for Int16x8 {
    type Scalar = i16;
    type Mask = Mask8;
    type FixedArray = [i16; 8];

    type IntSimd = Self;
    type UintSimd = Uint16x8;
    #[inline(always)]
    fn transmute_int(self) -> Int16x8 {
        self
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint16x8 {
        Uint16x8(self.0)
    }

    #[inline(always)]
    fn simd_lt(self, rhs: Self) -> Self::Mask {
        rhs.simd_gt(self)
    }
    #[inline(always)]
    fn simd_le(self, rhs: Self) -> Self::Mask {
        !self.simd_gt(rhs)
    }
    #[inline(always)]
    fn simd_gt(self, rhs: Self) -> Self::Mask {
        Mask8(unsafe { _mm_cmpgt_epi16(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ge(self, rhs: Self) -> Self::Mask {
        !self.simd_lt(rhs)
    }
    #[inline(always)]
    fn simd_eq(self, rhs: Self) -> Self::Mask {
        Mask8(unsafe { _mm_cmpeq_epi16(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ne(self, rhs: Self) -> Self::Mask {
        !self.simd_eq(rhs)
    }

    trait_impl_sint_sign!();
    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(_mm_abs_epi16(self.0)) }
    }

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm_set1_epi16(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm_setzero_si128()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe { Self(_mm_setr_epi16(value, 0, 0, 0, 0, 0, 0, 0)) }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe { Self(_mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7)) }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe { Self(_mm_setr_epi16(7, 6, 5, 4, 3, 2, 1, 0)) }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm_max_epi16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm_min_epi16(self.0, rhs.0)) }
    }
    trait_impl_int_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm_blendv_epi8(no.0, self.0, mask.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        compact_odd_bits_to_usize(unsafe { _mm_movemask_epi8(self.0) as u32 })
    }

    trait_impl_shuffle_sse_i16!();
    trait_impl_shuffle_between_sse_i16!();
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let rev = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
            Self(_mm_shuffle_epi8(self.0, rev))
        }
    }
    trait_impl_rotate_sse_i16!();
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            (
                Self(_mm_unpacklo_epi16(self.0, rhs.0)),
                Self(_mm_unpackhi_epi16(self.0, rhs.0)),
            )
        }
    }
    trait_impl_deinterleave_sse_i16!();
}

impl_arith!(Int16x8, _mm_add_epi16, _mm_sub_epi16);

impl IntSimdTrait for Int16x8 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe { Self(_mm_mulhi_epi16(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm_andnot_si128(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        unsafe { Self(_mm_adds_epi16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        unsafe { Self(_mm_subs_epi16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_abs(self) -> Self {
        unsafe {
            let abs = _mm_abs_epi16(self.0);
            let min = _mm_cmpeq_epi16(self.0, _mm_set1_epi16(i16::MIN));
            Self(_mm_add_epi16(abs, min))
        }
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        unsafe { Self(_mm_subs_epi16(_mm_setzero_si128(), self.0)) }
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

impl_bitop!(Int16x8, 128);

impl I32ShiftConstSimdTrait for Int16x8 {
    #[inline(always)]
    fn shl_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm_slli_epi16::<COUNT>(self.0)) }
    }
    #[inline(always)]
    fn shr_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm_srai_epi16::<COUNT>(self.0)) }
    }
}

impl_for_simd_common!(Int16x8);
impl_for_simd_int!(Int16x8);
