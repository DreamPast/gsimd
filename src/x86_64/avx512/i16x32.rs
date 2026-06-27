use core::arch::x86_64::*;

use super::super::U32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, IntSimdTrait, WidenableSimdTrait,
    mask::bit_mask::BitMask32,
    x86_64::macros::{
        call_for_rotate_left, call_for_rotate_right, impl_arith, impl_bitop,
        impl_x86_narrow_avx512_512, trait_impl_comp,
    },
};

impl WidenableSimdTrait for Int16x32 {
    type WidenedSimd = Int32x16;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Int32x16(unsafe { _mm512_cvtepi16_epi32(_mm512_castsi512_si256(self.0)) })
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Int32x16(unsafe { _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(self.0, 1)) })
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Int32x16(_mm512_madd_epi16(self.0, rhs.0)) }
    }
}

impl_x86_narrow_avx512_512!(
    Int16x32,
    Int8x64,
    _mm512_cvtepi16_epi8,
    _mm512_cvtsepi16_epi8
);

impl CommonSimdTrait for Int16x32 {
    type Scalar = i16;
    type Mask = BitMask32;
    type FixedArray = [i16; 32];

    type IntSimd = Self;
    type UintSimd = Uint16x32;
    #[inline(always)]
    fn transmute_int(self) -> Int16x32 {
        self
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint16x32 {
        Uint16x32(self.0)
    }

    crate::x86_64::macros::trait_impl_mask_load_storeu_avx512!(
        _mm512_mask_loadu_epi16,
        _mm512_mask_storeu_epi16,
        _mm512_setzero_si512,
        *const i16,
        *mut i16
    );

    trait_impl_comp!(
        BitMask32,
        _mm512_cmp_epi16_mask,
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
        unsafe { Self(_mm512_abs_epi16(self.0)) }
    }
    #[inline(always)]
    fn mask_abs(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_abs_epi16(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_abs(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm512_maskz_abs_epi16(mask.0, self.0)) }
    }

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm512_set1_epi16(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm512_setzero_si512()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe {
            Self(_mm512_set_epi16(
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, value,
            ))
        }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe {
            Self(_mm512_set_epi16(
                31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11,
                10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
            ))
        }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe {
            Self(_mm512_set_epi16(
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31,
            ))
        }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_max_epi16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_min_epi16(self.0, rhs.0)) }
    }
    trait_impl_int_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm512_mask_blend_epi16(mask.0, no.0, self.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm512_movepi16_mask(self.0) as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm512_permutexvar_epi16(indices.0, self.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe { Self(_mm512_permutex2var_epi16(indices.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe { Self(_mm512_permutexvar_epi16(Self::iota_reverse().0, self.0)) }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_left!(_mm512_set_epi16, OFFSET, 32);
            Self(_mm512_permutexvar_epi16(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_right!(_mm512_set_epi16, OFFSET, 32);
            Self(_mm512_permutexvar_epi16(idx, self.0))
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm512_set_epi16(
                47, 15, 46, 14, 45, 13, 44, 12, 43, 11, 42, 10, 41, 9, 40, 8, 39, 7, 38, 6, 37, 5,
                36, 4, 35, 3, 34, 2, 33, 1, 32, 0,
            );
            let idx2 = _mm512_set_epi16(
                63, 31, 62, 30, 61, 29, 60, 28, 59, 27, 58, 26, 57, 25, 56, 24, 55, 23, 54, 22, 53,
                21, 52, 20, 51, 19, 50, 18, 49, 17, 48, 16,
            );
            (
                Self(_mm512_permutex2var_epi16(self.0, idx1, rhs.0)),
                Self(_mm512_permutex2var_epi16(self.0, idx2, rhs.0)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm512_set_epi16(
                62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32, 30, 28, 26, 24, 22,
                20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0,
            );
            let idx2 = _mm512_set_epi16(
                63, 61, 59, 57, 55, 53, 51, 49, 47, 45, 43, 41, 39, 37, 35, 33, 31, 29, 27, 25, 23,
                21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1,
            );
            (
                Self(_mm512_permutex2var_epi16(self.0, idx1, rhs.0)),
                Self(_mm512_permutex2var_epi16(self.0, idx2, rhs.0)),
            )
        }
    }

    #[inline(always)]
    fn mask_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_add_epi16(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_sub_epi16(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_mul(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_mullo_epi16(alter.0, mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn maskz_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_add_epi16(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_sub_epi16(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_mul(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_mullo_epi16(mask.0, self.0, rhs.0)) }
    }
}

impl_arith!(
    Int16x32,
    _mm512_add_epi16,
    _mm512_sub_epi16,
    _mm512_mullo_epi16
);

impl IntSimdTrait for Int16x32 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_mulhi_epi16(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_andnot_si512(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_adds_epi16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_subs_epi16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_saturating_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_adds_epi16(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_saturating_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_subs_epi16(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_saturating_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_adds_epi16(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_saturating_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_subs_epi16(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_abs(self) -> Self {
        unsafe {
            let abs = _mm512_abs_epi16(self.0);
            let min = _mm512_cmpeq_epi16_mask(self.0, _mm512_set1_epi16(i16::MIN));
            Self(_mm512_mask_add_epi16(abs, min, abs, _mm512_set1_epi16(-1)))
        }
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        unsafe { Self(_mm512_subs_epi16(_mm512_setzero_si512(), self.0)) }
    }
    #[inline(always)]
    fn mask_saturating_abs(self, mask: Self::Mask, alter: Self) -> Self {
        self.saturating_abs().blend(mask, alter)
    }
    #[inline(always)]
    fn mask_saturating_neg(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe {
            Self(_mm512_mask_subs_epi16(
                alter.0,
                mask.0,
                _mm512_setzero_si512(),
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
            Self(_mm512_maskz_subs_epi16(
                mask.0,
                _mm512_setzero_si512(),
                self.0,
            ))
        }
    }

    #[inline(always)]
    fn rol(self, count: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi16(15));
            let neg_count = _mm512_sub_epi16(_mm512_set1_epi16(16), count);
            Self(_mm512_or_si512(
                _mm512_sllv_epi16(self.0, count),
                _mm512_srlv_epi16(self.0, neg_count),
            ))
        }
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi16(15));
            let neg_count = _mm512_sub_epi16(_mm512_set1_epi16(16), count);
            Self(_mm512_or_si512(
                _mm512_srlv_epi16(self.0, count),
                _mm512_sllv_epi16(self.0, neg_count),
            ))
        }
    }

    #[inline(always)]
    fn mask_shl(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi16(15));
            Self(_mm512_mask_sllv_epi16(alter.0, mask.0, self.0, count))
        }
    }
    #[inline(always)]
    fn mask_shr(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi16(15));
            Self(_mm512_mask_srav_epi16(alter.0, mask.0, self.0, count))
        }
    }

    #[inline(always)]
    fn maskz_shl(self, mask: Self::Mask, count: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi16(15));
            Self(_mm512_maskz_sllv_epi16(mask.0, self.0, count))
        }
    }
    #[inline(always)]
    fn maskz_shr(self, mask: Self::Mask, count: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi16(15));
            Self(_mm512_maskz_srav_epi16(mask.0, self.0, count))
        }
    }

    #[inline(always)]
    fn popcount(self) -> Self {
        unsafe { Self(_mm512_popcnt_epi16(self.0)) }
    }
    #[inline(always)]
    fn mask_popcount(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_popcnt_epi16(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_popcount(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm512_maskz_popcnt_epi16(mask.0, self.0)) }
    }
}

impl_bitop!(
    Int16x32,
    512,
    _mm512_and_si512,
    _mm512_set1_epi16,
    15,
    _mm512_sllv_epi16,
    _mm512_srav_epi16
);

impl U32ShiftConstSimdTrait for Int16x32 {
    #[inline(always)]
    fn shl_same_const<const COUNT: u32>(self) -> Self {
        unsafe { Self(_mm512_slli_epi16(self.0, COUNT)) }
    }
    #[inline(always)]
    fn shr_same_const<const COUNT: u32>(self) -> Self {
        unsafe { Self(_mm512_srai_epi16(self.0, COUNT)) }
    }
}

impl_for_simd_common!(Int16x32);
impl_for_simd_int!(Int16x32);
