use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, IntSimdTrait, WidenableSimdTrait,
    x86_64::macros::{
        avx2_rotate_left_bytes, impl_arith, impl_bitop, trait_impl_deinterleave_avx2_i8,
        trait_impl_rotate_avx2_i8, trait_impl_shuffle_avx2_i8,
    },
};

impl WidenableSimdTrait for Int8x32 {
    type WidenedSimd = Int16x16;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Int16x16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Int16x16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(self.0))) }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let lo = _mm256_mullo_epi16(
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(self.0)),
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(rhs.0)),
            );
            let hi = _mm256_mullo_epi16(
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(self.0)),
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(rhs.0)),
            );
            let lo_sum = pairwise_sum_i16x16(lo);
            let hi_sum = pairwise_sum_i16x16(hi);
            Int16x16(_mm256_inserti128_si256::<1>(
                lo_sum,
                _mm256_castsi256_si128(hi_sum),
            ))
        }
    }
}

#[inline(always)]
unsafe fn pairwise_sum_i16x16(v: __m256i) -> __m256i {
    unsafe {
        let swapped = _mm256_shufflehi_epi16::<0b10110001>(_mm256_shufflelo_epi16::<0b10110001>(v));
        let sums = _mm256_add_epi16(v, swapped);
        let compact = _mm256_set_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, 13, 12, 9, 8, 5, 4, 1, 0, -1, -1, -1, -1, -1, -1, -1,
            -1, 13, 12, 9, 8, 5, 4, 1, 0,
        );
        _mm256_permute4x64_epi64::<0x08>(_mm256_shuffle_epi8(sums, compact))
    }
}

impl CommonSimdTrait for Int8x32 {
    type Scalar = i8;
    type Mask = Mask32;
    type FixedArray = [i8; 32];

    type IntSimd = Self;
    type UintSimd = Uint8x32;
    #[inline(always)]
    fn transmute_int(self) -> Int8x32 {
        self
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint8x32 {
        Uint8x32(self.0)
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
        Mask32(unsafe { _mm256_cmpgt_epi8(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ge(self, rhs: Self) -> Self::Mask {
        !self.simd_lt(rhs)
    }
    #[inline(always)]
    fn simd_eq(self, rhs: Self) -> Self::Mask {
        Mask32(unsafe { _mm256_cmpeq_epi8(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ne(self, rhs: Self) -> Self::Mask {
        !self.simd_eq(rhs)
    }

    trait_impl_sint_sign!();
    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(_mm256_abs_epi8(self.0)) }
    }

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm256_set1_epi8(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm256_setzero_si256()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe {
            Self(_mm256_setr_epi8(
                value, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0,
            ))
        }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe {
            Self(_mm256_setr_epi8(
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31,
            ))
        }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe {
            Self(_mm256_setr_epi8(
                31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11,
                10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
            ))
        }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_max_epi8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_min_epi8(self.0, rhs.0)) }
    }
    trait_impl_int_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe {
            Self(_mm256_or_si256(
                _mm256_and_si256(mask.0, self.0),
                _mm256_andnot_si256(mask.0, no.0),
            ))
        }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm256_movemask_epi8(self.0) as u32 as usize }
    }

    trait_impl_shuffle_avx2_i8!();
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let rev = _mm256_setr_epi8(
                15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
                7, 6, 5, 4, 3, 2, 1, 0,
            );
            let shuf = _mm256_shuffle_epi8(self.0, rev);
            Self(_mm256_permute2x128_si256::<0x01>(shuf, shuf))
        }
    }
    trait_impl_rotate_avx2_i8!();
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let lo = _mm256_unpacklo_epi8(self.0, rhs.0);
            let hi = _mm256_unpackhi_epi8(self.0, rhs.0);
            (
                Self(_mm256_permute2x128_si256::<0x20>(lo, hi)),
                Self(_mm256_permute2x128_si256::<0x31>(lo, hi)),
            )
        }
    }
    trait_impl_deinterleave_avx2_i8!();
}

impl_arith!(Int8x32, _mm256_add_epi8, _mm256_sub_epi8);

impl IntSimdTrait for Int8x32 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe {
            let lo = _mm256_mullo_epi16(
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(self.0)),
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(rhs.0)),
            );
            let hi = _mm256_mullo_epi16(
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(self.0)),
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(rhs.0)),
            );
            let packed = _mm256_packs_epi16(_mm256_srai_epi16::<8>(lo), _mm256_srai_epi16::<8>(hi));
            Self(_mm256_permute4x64_epi64::<0b1101_1000>(packed))
        }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_andnot_si256(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_adds_epi8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_subs_epi8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_abs(self) -> Self {
        unsafe {
            let abs = _mm256_abs_epi8(self.0);
            let min = _mm256_cmpeq_epi8(self.0, _mm256_set1_epi8(i8::MIN));
            Self(_mm256_add_epi8(abs, min))
        }
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        unsafe { Self(_mm256_subs_epi8(_mm256_setzero_si256(), self.0)) }
    }

    #[inline(always)]
    fn rol(self, count: Self) -> Self {
        unsafe {
            Self(crate::x86_64::macros::x86_rol_epi8_via_epi32!(
                256, self.0, count.0
            ))
        }
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        unsafe {
            Self(crate::x86_64::macros::x86_ror_epi8_via_epi32!(
                256, self.0, count.0
            ))
        }
    }
}

impl_bitop!(Int8x32, 256);

impl_for_simd_common!(Int8x32);
impl_for_simd_int!(Int8x32);
