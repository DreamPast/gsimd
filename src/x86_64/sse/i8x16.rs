use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, IntSimdTrait, WidenableSimdTrait,
    x86_64::macros::{
        impl_arith, impl_bitop, trait_impl_deinterleave_sse_i8, trait_impl_rotate_sse_i8,
        trait_impl_shuffle_sse_i8,
    },
};

impl WidenableSimdTrait for Int8x16 {
    type WidenedSimd = Int16x8;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Int16x8(_mm_cvtepi8_epi16(self.0)) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Int16x8(_mm_cvtepi8_epi16(_mm_srli_si128(self.0, 8))) }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let lo = _mm_mullo_epi16(_mm_cvtepi8_epi16(self.0), _mm_cvtepi8_epi16(rhs.0));
            let hi = _mm_mullo_epi16(
                _mm_cvtepi8_epi16(_mm_srli_si128(self.0, 8)),
                _mm_cvtepi8_epi16(_mm_srli_si128(rhs.0, 8)),
            );
            let lo_sum = pairwise_sum_i16x8(lo);
            let hi_sum = pairwise_sum_i16x8(hi);
            Int16x8(_mm_unpacklo_epi64(lo_sum, hi_sum))
        }
    }
}

#[inline(always)]
unsafe fn pairwise_sum_i16x8(v: __m128i) -> __m128i {
    unsafe {
        let swapped = _mm_shufflehi_epi16::<0b10110001>(_mm_shufflelo_epi16::<0b10110001>(v));
        let sums = _mm_add_epi16(v, swapped);
        let compact = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 13, 12, 9, 8, 5, 4, 1, 0);
        _mm_shuffle_epi8(sums, compact)
    }
}

impl CommonSimdTrait for Int8x16 {
    type Scalar = i8;
    type Mask = Mask16;
    type FixedArray = [i8; 16];

    type IntSimd = Self;
    type UintSimd = Uint8x16;
    #[inline(always)]
    fn transmute_int(self) -> Int8x16 {
        self
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint8x16 {
        Uint8x16(self.0)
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
        Mask16(unsafe { _mm_cmpgt_epi8(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ge(self, rhs: Self) -> Self::Mask {
        !self.simd_lt(rhs)
    }
    #[inline(always)]
    fn simd_eq(self, rhs: Self) -> Self::Mask {
        Mask16(unsafe { _mm_cmpeq_epi8(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ne(self, rhs: Self) -> Self::Mask {
        !self.simd_eq(rhs)
    }

    trait_impl_sint_sign!();
    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(_mm_abs_epi8(self.0)) }
    }

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm_set1_epi8(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm_setzero_si128()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe {
            Self(_mm_setr_epi8(
                value, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ))
        }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe {
            Self(_mm_setr_epi8(
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            ))
        }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe {
            Self(_mm_setr_epi8(
                15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
            ))
        }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm_max_epi8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm_min_epi8(self.0, rhs.0)) }
    }
    trait_impl_int_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm_blendv_epi8(no.0, self.0, mask.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm_movemask_epi8(self.0) as u32 as usize }
    }

    trait_impl_shuffle_sse_i8!();
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let rev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
            Self(_mm_shuffle_epi8(self.0, rev))
        }
    }
    trait_impl_rotate_sse_i8!();
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            (
                Self(_mm_unpacklo_epi8(self.0, rhs.0)),
                Self(_mm_unpackhi_epi8(self.0, rhs.0)),
            )
        }
    }
    trait_impl_deinterleave_sse_i8!();
}

impl_arith!(Int8x16, _mm_add_epi8, _mm_sub_epi8);

impl IntSimdTrait for Int8x16 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe {
            let lo = _mm_mullo_epi16(_mm_cvtepi8_epi16(self.0), _mm_cvtepi8_epi16(rhs.0));
            let hi = _mm_mullo_epi16(
                _mm_cvtepi8_epi16(_mm_srli_si128::<8>(self.0)),
                _mm_cvtepi8_epi16(_mm_srli_si128::<8>(rhs.0)),
            );
            Self(_mm_packs_epi16(
                _mm_srai_epi16::<8>(lo),
                _mm_srai_epi16::<8>(hi),
            ))
        }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm_andnot_si128(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        unsafe { Self(_mm_adds_epi8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        unsafe { Self(_mm_subs_epi8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_abs(self) -> Self {
        unsafe {
            let abs = _mm_abs_epi8(self.0);
            let min = _mm_cmpeq_epi8(self.0, _mm_set1_epi8(i8::MIN));
            Self(_mm_add_epi8(abs, min))
        }
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        unsafe { Self(_mm_subs_epi8(_mm_setzero_si128(), self.0)) }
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

impl_bitop!(Int8x16, 128);

impl_for_simd_common!(Int8x16);
impl_for_simd_int!(Int8x16);
