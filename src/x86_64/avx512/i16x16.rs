use core::arch::x86_64::*;

use super::super::I32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, IntSimdTrait, WidenableSimdTrait,
    mask::bit_mask::BitMask16,
    x86_64::macros::{
        call_for_rotate_left, call_for_rotate_right, impl_arith, impl_bitop,
        impl_x86_narrow_avx512_256, trait_impl_comp,
    },
};

impl WidenableSimdTrait for Int16x16 {
    type WidenedSimd = Int32x8;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Int32x8(unsafe { _mm256_cvtepi16_epi32(_mm256_castsi256_si128(self.0)) })
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Int32x8(unsafe { _mm256_cvtepi16_epi32(_mm256_extracti128_si256(self.0, 1)) })
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Int32x8(_mm256_maskz_madd_epi16(u8::MAX, self.0, rhs.0)) }
    }
}

impl_x86_narrow_avx512_256!(
    Int16x16,
    Int8x32,
    _mm256_cvtepi16_epi8,
    _mm256_cvtsepi16_epi8
);

impl CommonSimdTrait for Int16x16 {
    type Scalar = i16;
    type Mask = BitMask16;
    type FixedArray = [i16; 16];

    type IntSimd = Self;
    type UintSimd = Uint16x16;
    #[inline(always)]
    fn transmute_int(self) -> Int16x16 {
        self
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint16x16 {
        Uint16x16(self.0)
    }

    crate::x86_64::macros::trait_impl_mask_load_storeu_avx512!(
        _mm256_mask_loadu_epi16,
        _mm256_mask_storeu_epi16,
        _mm256_setzero_si256,
        *const i16,
        *mut i16
    );

    trait_impl_comp!(
        BitMask16,
        _mm256_cmp_epi16_mask,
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
        unsafe { Self(_mm256_abs_epi16(self.0)) }
    }
    #[inline(always)]
    fn mask_abs(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_abs_epi16(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_abs(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm256_maskz_abs_epi16(mask.0, self.0)) }
    }

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm256_set1_epi16(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm256_setzero_si256()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe {
            Self(_mm256_setr_epi16(
                value, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ))
        }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe {
            Self(_mm256_setr_epi16(
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            ))
        }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe {
            Self(_mm256_setr_epi16(
                15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
            ))
        }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_max_epi16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_min_epi16(self.0, rhs.0)) }
    }
    trait_impl_int_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm256_mask_blend_epi16(mask.0, no.0, self.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm256_movepi16_mask(self.0) as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm256_permutexvar_epi16(indices.0, self.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe { Self(_mm256_permutex2var_epi16(indices.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let indices = _mm256_set_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            Self(_mm256_permutexvar_epi16(indices, self.0))
        }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_left!(_mm256_set_epi16, OFFSET, 16);
            Self(_mm256_permutexvar_epi16(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_right!(_mm256_set_epi16, OFFSET, 16);
            Self(_mm256_permutexvar_epi16(idx, self.0))
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let lo = _mm256_unpacklo_epi16(self.0, rhs.0);
            let hi = _mm256_unpackhi_epi16(self.0, rhs.0);
            (
                Self(_mm256_permute2x128_si256::<0x20>(lo, hi)),
                Self(_mm256_permute2x128_si256::<0x31>(lo, hi)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm256_set_epi16(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
            let idx2 = _mm256_set_epi16(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
            (
                Self(_mm256_permutex2var_epi16(self.0, idx1, rhs.0)),
                Self(_mm256_permutex2var_epi16(self.0, idx2, rhs.0)),
            )
        }
    }

    #[inline(always)]
    fn mask_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_add_epi16(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_sub_epi16(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_mul(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_mullo_epi16(alter.0, mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn maskz_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_add_epi16(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_sub_epi16(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_mul(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_mullo_epi16(mask.0, self.0, rhs.0)) }
    }
}

impl_arith!(
    Int16x16,
    _mm256_add_epi16,
    _mm256_sub_epi16,
    _mm256_mullo_epi16
);

impl IntSimdTrait for Int16x16 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_mulhi_epi16(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_andnot_si256(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_adds_epi16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_subs_epi16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_saturating_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_adds_epi16(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_saturating_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_subs_epi16(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_saturating_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_adds_epi16(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_saturating_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_subs_epi16(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_abs(self) -> Self {
        unsafe {
            let abs = _mm256_abs_epi16(self.0);
            let min = _mm256_cmpeq_epi16(self.0, _mm256_set1_epi16(i16::MIN));
            Self(_mm256_add_epi16(abs, min))
        }
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        unsafe { Self(_mm256_subs_epi16(_mm256_setzero_si256(), self.0)) }
    }
    #[inline(always)]
    fn mask_saturating_abs(self, mask: Self::Mask, alter: Self) -> Self {
        self.saturating_abs().blend(mask, alter)
    }
    #[inline(always)]
    fn mask_saturating_neg(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe {
            Self(_mm256_mask_subs_epi16(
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
            Self(_mm256_maskz_subs_epi16(
                mask.0,
                _mm256_setzero_si256(),
                self.0,
            ))
        }
    }

    #[inline(always)]
    fn rol(self, count: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi16(15));
            let neg_count = _mm256_sub_epi16(_mm256_set1_epi16(16), count);
            Self(_mm256_or_si256(
                _mm256_sllv_epi16(self.0, count),
                _mm256_srlv_epi16(self.0, neg_count),
            ))
        }
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi16(15));
            let neg_count = _mm256_sub_epi16(_mm256_set1_epi16(16), count);
            Self(_mm256_or_si256(
                _mm256_srlv_epi16(self.0, count),
                _mm256_sllv_epi16(self.0, neg_count),
            ))
        }
    }

    #[inline(always)]
    fn mask_shl(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi16(15));
            Self(_mm256_mask_sllv_epi16(alter.0, mask.0, self.0, count))
        }
    }
    #[inline(always)]
    fn mask_shr(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi16(15));
            Self(_mm256_mask_srav_epi16(alter.0, mask.0, self.0, count))
        }
    }

    #[inline(always)]
    fn maskz_shl(self, mask: Self::Mask, count: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi16(15));
            Self(_mm256_maskz_sllv_epi16(mask.0, self.0, count))
        }
    }
    #[inline(always)]
    fn maskz_shr(self, mask: Self::Mask, count: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi16(15));
            Self(_mm256_maskz_srav_epi16(mask.0, self.0, count))
        }
    }

    #[inline(always)]
    fn popcount(self) -> Self {
        unsafe { Self(_mm256_popcnt_epi16(self.0)) }
    }
    #[inline(always)]
    fn mask_popcount(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_popcnt_epi16(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_popcount(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm256_maskz_popcnt_epi16(mask.0, self.0)) }
    }
}

impl_bitop!(
    Int16x16,
    256,
    _mm256_and_si256,
    _mm256_set1_epi16,
    15,
    _mm256_sllv_epi16,
    _mm256_srav_epi16
);

impl I32ShiftConstSimdTrait for Int16x16 {
    #[inline(always)]
    fn shl_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm256_slli_epi16::<COUNT>(self.0)) }
    }
    #[inline(always)]
    fn shr_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm256_srai_epi16::<COUNT>(self.0)) }
    }
}

impl_for_simd_common!(Int16x16);
impl_for_simd_int!(Int16x16);
