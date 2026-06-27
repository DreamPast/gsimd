use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, IntSimdTrait, NarrowableSimdTrait, WidenableSimdTrait,
    mask::bit_mask::BitMask32,
    x86_64::macros::{
        call_for_rotate_left, call_for_rotate_right, impl_arith, impl_bitop, trait_impl_comp,
    },
};

impl WidenableSimdTrait for Int8x32 {
    type WidenedSimd = Int16x16;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Int16x16(unsafe { _mm256_cvtepi8_epi16(_mm256_castsi256_si128(self.0)) })
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Int16x16(unsafe { _mm256_cvtepi8_epi16(_mm256_extracti128_si256(self.0, 1)) })
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let lo = _mm256_mullo_epi16(
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(self.0)),
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(rhs.0)),
            );
            let hi = _mm256_mullo_epi16(
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(self.0, 1)),
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(rhs.0, 1)),
            );
            Int16x16(pack_pair_sums_i16x16(lo, hi))
        }
    }
}

#[inline(always)]
unsafe fn pack_pair_sums_i16x16(lo: __m256i, hi: __m256i) -> __m256i {
    unsafe {
        let swap = _mm256_set_epi16(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
        let compact = _mm256_set_epi16(14, 12, 10, 8, 6, 4, 2, 0, 14, 12, 10, 8, 6, 4, 2, 0);
        let lo_sum = _mm256_add_epi16(lo, _mm256_permutexvar_epi16(swap, lo));
        let hi_sum = _mm256_add_epi16(hi, _mm256_permutexvar_epi16(swap, hi));
        let lo_pair = _mm256_permutexvar_epi16(compact, lo_sum);
        let hi_pair = _mm256_permutexvar_epi16(compact, hi_sum);
        _mm256_inserti128_si256::<1>(lo_pair, _mm256_castsi256_si128(hi_pair))
    }
}

impl CommonSimdTrait for Int8x32 {
    type Scalar = i8;
    type Mask = BitMask32;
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

    crate::x86_64::macros::trait_impl_mask_load_storeu_avx512!(
        _mm256_mask_loadu_epi8,
        _mm256_mask_storeu_epi8,
        _mm256_setzero_si256,
        *const i8,
        *mut i8
    );

    trait_impl_comp!(
        BitMask32,
        _mm256_cmp_epi8_mask,
        _MM_CMPINT_LT,
        _MM_CMPINT_LE,
        _MM_CMPINT_NLE,
        _MM_CMPINT_NLT,
        _MM_CMPINT_EQ,
        _MM_CMPINT_NE,
    );

    trait_impl_sint_sign!();
    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(_mm256_abs_epi8(self.0)) }
    }
    #[inline(always)]
    fn mask_abs(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_abs_epi8(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_abs(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm256_maskz_abs_epi8(mask.0, self.0)) }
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
        unsafe { Self(_mm256_mask_blend_epi8(mask.0, no.0, self.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm256_movepi8_mask(self.0) as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm256_permutexvar_epi8(indices.0, self.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe { Self(_mm256_permutex2var_epi8(indices.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        self.shuffle(Self::iota_reverse())
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_left!(_mm256_set_epi8, OFFSET, 32);
            Self(_mm256_permutexvar_epi8(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_right!(_mm256_set_epi8, OFFSET, 32);
            Self(_mm256_permutexvar_epi8(idx, self.0))
        }
    }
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
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm256_set_epi8(
                62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32, 30, 28, 26, 24, 22,
                20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0,
            );
            let idx2 = _mm256_set_epi8(
                63, 61, 59, 57, 55, 53, 51, 49, 47, 45, 43, 41, 39, 37, 35, 33, 31, 29, 27, 25, 23,
                21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1,
            );
            (
                Self(_mm256_permutex2var_epi8(self.0, idx1, rhs.0)),
                Self(_mm256_permutex2var_epi8(self.0, idx2, rhs.0)),
            )
        }
    }

    #[inline(always)]
    fn mask_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_add_epi8(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_sub_epi8(alter.0, mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn maskz_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_add_epi8(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_sub_epi8(mask.0, self.0, rhs.0)) }
    }
}

impl_arith!(Int8x32, _mm256_add_epi8, _mm256_sub_epi8);

impl IntSimdTrait for Int8x32 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe {
            let lo = Int16x16(_mm256_srai_epi16::<8>(_mm256_mullo_epi16(
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(self.0)),
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(rhs.0)),
            )));
            let hi = Int16x16(_mm256_srai_epi16::<8>(_mm256_mullo_epi16(
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(self.0, 1)),
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256(rhs.0, 1)),
            )));
            lo.narrow_combine(hi)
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
    fn mask_saturating_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_adds_epi8(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_saturating_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_subs_epi8(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_saturating_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_adds_epi8(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_saturating_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_subs_epi8(mask.0, self.0, rhs.0)) }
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
    fn mask_saturating_abs(self, mask: Self::Mask, alter: Self) -> Self {
        self.saturating_abs().blend(mask, alter)
    }
    #[inline(always)]
    fn mask_saturating_neg(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe {
            Self(_mm256_mask_subs_epi8(
                alter.0,
                mask.0,
                _mm256_setzero_si256(),
                self.0,
            ))
        }
    }
    #[inline(always)]
    fn maskz_saturating_abs(self, mask: Self::Mask) -> Self {
        self.saturating_abs().blendz(mask)
    }
    #[inline(always)]
    fn maskz_saturating_neg(self, mask: Self::Mask) -> Self {
        unsafe {
            Self(_mm256_maskz_subs_epi8(
                mask.0,
                _mm256_setzero_si256(),
                self.0,
            ))
        }
    }

    #[inline(always)]
    fn rol(self, count: Self) -> Self {
        unsafe {
            Self(crate::x86_64::macros::x86_rol_epi8_via_epi16!(
                256, self.0, count.0
            ))
        }
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        unsafe {
            Self(crate::x86_64::macros::x86_ror_epi8_via_epi16!(
                256, self.0, count.0
            ))
        }
    }

    #[inline(always)]
    fn popcount(self) -> Self {
        unsafe { Self(_mm256_popcnt_epi8(self.0)) }
    }
    #[inline(always)]
    fn mask_popcount(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_popcnt_epi8(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_popcount(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm256_maskz_popcnt_epi8(mask.0, self.0)) }
    }
}

impl_bitop!(Int8x32, 256);

impl_for_simd_common!(Int8x32);
impl_for_simd_int!(Int8x32);
