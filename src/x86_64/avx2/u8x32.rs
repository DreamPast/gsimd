use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, IntSimdTrait, MaskTrait, WidenableSimdTrait,
    x86_64::macros::{
        avx2_rotate_left_bytes, impl_arith, impl_bitop, trait_impl_deinterleave_avx2_i8,
        trait_impl_rotate_avx2_i8, trait_impl_shuffle_avx2_i8,
    },
};

impl WidenableSimdTrait for Uint8x32 {
    type WidenedSimd = Uint16x16;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Uint16x16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Uint16x16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(self.0))) }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let lo = _mm256_mullo_epi16(
                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(self.0)),
                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rhs.0)),
            );
            let hi = _mm256_mullo_epi16(
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(self.0)),
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(rhs.0)),
            );
            let lo_sum = pairwise_sum_i16x16(lo);
            let hi_sum = pairwise_sum_i16x16(hi);
            Uint16x16(_mm256_inserti128_si256::<1>(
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

impl CommonSimdTrait for Uint8x32 {
    type Scalar = u8;
    type Mask = Mask32;
    type FixedArray = [u8; 32];

    type IntSimd = Int8x32;
    type UintSimd = Self;
    #[inline(always)]
    fn transmute_int(self) -> Int8x32 {
        Int8x32(self.0)
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint8x32 {
        self
    }

    #[inline(always)]
    fn simd_lt(self, rhs: Self) -> Self::Mask {
        unsafe {
            let sign = _mm256_set1_epi8(i8::MIN);
            let l = _mm256_xor_si256(self.0, sign);
            let r = _mm256_xor_si256(rhs.0, sign);
            Mask32(_mm256_cmpgt_epi8(r, l))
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
        Mask32(unsafe { _mm256_cmpeq_epi8(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ne(self, rhs: Self) -> Self::Mask {
        !self.simd_eq(rhs)
    }

    trait_impl_uint_sign!();

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm256_set1_epi8(value as i8)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm256_setzero_si256()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        Self(Int8x32::scalar_other_zero(value as i8).0)
    }
    #[inline(always)]
    fn iota() -> Self {
        Self(Self::IntSimd::iota().0)
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        Self(Self::IntSimd::iota_reverse().0)
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_max_epu8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_min_epu8(self.0, rhs.0)) }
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

impl_arith!(Uint8x32, _mm256_add_epi8, _mm256_sub_epi8);

impl IntSimdTrait for Uint8x32 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe {
            let lo = _mm256_mullo_epi16(
                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(self.0)),
                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rhs.0)),
            );
            let hi = _mm256_mullo_epi16(
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(self.0)),
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(rhs.0)),
            );
            let packed =
                _mm256_packus_epi16(_mm256_srli_epi16::<8>(lo), _mm256_srli_epi16::<8>(hi));
            Self(_mm256_permute4x64_epi64::<0b1101_1000>(packed))
        }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_andnot_si256(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_adds_epu8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_subs_epu8(self.0, rhs.0)) }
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
    fn avg_floor(self, rhs: Self) -> Self {
        self.avg_ceil(rhs) - ((self ^ rhs) & Self::one())
    }
    #[inline(always)]
    fn avg_ceil(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_avg_epu8(self.0, rhs.0)) }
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

impl_bitop!(Uint8x32, 256);

impl_for_simd_common!(Uint8x32);
impl_for_simd_int!(Uint8x32);
