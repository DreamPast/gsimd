use core::arch::x86_64::*;

use super::super::U32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, IntSimdTrait, MaskTrait, WidenableSimdTrait,
    mask::bit_mask::BitMask32,
    x86_64::macros::{
        call_for_rotate_left, call_for_rotate_right, impl_arith, impl_bitop,
        impl_x86_narrow_avx512_512, trait_impl_comp,
    },
};

impl WidenableSimdTrait for Uint16x32 {
    type WidenedSimd = Uint32x16;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Uint32x16(unsafe { _mm512_cvtepu16_epi32(_mm512_castsi512_si256(self.0)) })
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Uint32x16(unsafe { _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(self.0, 1)) })
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let lo = _mm512_mullo_epi32(
                _mm512_cvtepu16_epi32(_mm512_castsi512_si256(self.0)),
                _mm512_cvtepu16_epi32(_mm512_castsi512_si256(rhs.0)),
            );
            let hi = _mm512_mullo_epi32(
                _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(self.0, 1)),
                _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(rhs.0, 1)),
            );
            let idx = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
            let lo_sum = _mm512_add_epi32(lo, _mm512_permutexvar_epi32(idx, lo));
            let hi_sum = _mm512_add_epi32(hi, _mm512_permutexvar_epi32(idx, hi));
            let lo_pair = _mm512_maskz_compress_epi32(0x5555, lo_sum);
            let hi_pair = _mm512_maskz_compress_epi32(0x5555, hi_sum);
            Uint32x16(_mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm512_castsi512_si256(lo_pair)),
                _mm512_castsi512_si256(hi_pair),
            ))
        }
    }
}

impl_x86_narrow_avx512_512!(
    Uint16x32,
    Uint8x64,
    _mm512_cvtepi16_epi8,
    unsigned,
    u8::MAX as u16
);

impl CommonSimdTrait for Uint16x32 {
    type Scalar = u16;
    type Mask = BitMask32;
    type FixedArray = [u16; 32];

    type IntSimd = Int16x32;
    type UintSimd = Self;
    #[inline(always)]
    fn transmute_int(self) -> Int16x32 {
        Int16x32(self.0)
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint16x32 {
        self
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
        _mm512_cmp_epu16_mask,
        _MM_CMPINT_LT,
        _MM_CMPINT_LE,
        _MM_CMPINT_NLE,
        _MM_CMPINT_NLT,
        _MM_CMPINT_EQ,
        _MM_CMPINT_NE,
    );

    trait_impl_uint_sign!();

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm512_set1_epi16(value as i16)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm512_setzero_si512()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        Self(Int16x32::scalar_other_zero(value as i16).0)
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
        unsafe { Self(_mm512_max_epu16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_min_epu16(self.0, rhs.0)) }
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
        let (lo, hi) = Int16x32(self.0).deinterleave(Int16x32(rhs.0));
        (Self(lo.0), Self(hi.0))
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
    Uint16x32,
    _mm512_add_epi16,
    _mm512_sub_epi16,
    _mm512_mullo_epi16
);

impl IntSimdTrait for Uint16x32 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_mulhi_epu16(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_andnot_si512(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_adds_epu16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_subs_epu16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_saturating_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_adds_epu16(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_saturating_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_subs_epu16(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_saturating_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_adds_epu16(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_saturating_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_subs_epu16(mask.0, self.0, rhs.0)) }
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
        unsafe { Self(_mm512_avg_epu16(self.0, rhs.0)) }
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
            Self(_mm512_mask_srlv_epi16(alter.0, mask.0, self.0, count))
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
            Self(_mm512_maskz_srlv_epi16(mask.0, self.0, count))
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
    Uint16x32,
    512,
    _mm512_and_si512,
    _mm512_set1_epi16,
    15,
    _mm512_sllv_epi16,
    _mm512_srlv_epi16
);

impl U32ShiftConstSimdTrait for Uint16x32 {
    #[inline(always)]
    fn shl_same_const<const COUNT: u32>(self) -> Self {
        unsafe { Self(_mm512_slli_epi16(self.0, COUNT)) }
    }
    #[inline(always)]
    fn shr_same_const<const COUNT: u32>(self) -> Self {
        unsafe { Self(_mm512_srli_epi16(self.0, COUNT)) }
    }
}

impl_for_simd_common!(Uint16x32);
impl_for_simd_int!(Uint16x32);
