use core::arch::x86_64::*;

use super::super::I32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, WidenableSimdTrait,
    mask::bit_mask::BitMask8,
    x86_64::macros::{
        call_for_rotate_left, call_for_rotate_right, impl_arith, impl_bitop,
        impl_x86_narrow_avx512_256, trait_impl_comp,
    },
};

impl WidenableSimdTrait for Int32x8 {
    type WidenedSimd = Int64x4;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Int64x4(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Int64x4(_mm256_cvtepi32_epi64(_mm256_extracti128_si256(self.0, 1))) }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let lo = _mm256_mullo_epi64(
                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(self.0)),
                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(rhs.0)),
            );
            let hi = _mm256_mullo_epi64(
                _mm256_cvtepi32_epi64(_mm256_extracti128_si256(self.0, 1)),
                _mm256_cvtepi32_epi64(_mm256_extracti128_si256(rhs.0, 1)),
            );
            let idx = _mm256_set_epi64x(2, 3, 0, 1);
            let lo_sum = _mm256_add_epi64(lo, _mm256_permutexvar_epi64(idx, lo));
            let hi_sum = _mm256_add_epi64(hi, _mm256_permutexvar_epi64(idx, hi));
            let lo_pair = _mm256_maskz_compress_epi64(0x5, lo_sum);
            let hi_pair = _mm256_maskz_compress_epi64(0x5, hi_sum);
            Int64x4(_mm256_inserti128_si256::<1>(
                lo_pair,
                _mm256_castsi256_si128(hi_pair),
            ))
        }
    }
}

impl_x86_narrow_avx512_256!(
    Int32x8,
    Int16x16,
    _mm256_cvtepi32_epi16,
    _mm256_cvtsepi32_epi16
);

impl FloatTransmutableSimdTrait for Int32x8 {
    type FloatSimd = Float32x8;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { Float32x8(_mm256_castsi256_ps(self.0)) }
    }
}

impl CommonSimdTrait for Int32x8 {
    type Scalar = i32;
    type Mask = BitMask8;
    type FixedArray = [i32; 8];

    type IntSimd = Self;
    type UintSimd = Uint32x8;
    #[inline(always)]
    fn transmute_int(self) -> Int32x8 {
        self
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint32x8 {
        Uint32x8(self.0)
    }

    trait_impl_comp!(
        BitMask8,
        _mm256_cmp_epi32_mask,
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
        unsafe { Self(_mm256_abs_epi32(self.0)) }
    }
    #[inline(always)]
    fn mask_abs(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_abs_epi32(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_abs(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm256_maskz_abs_epi32(mask.0, self.0)) }
    }

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm256_set1_epi32(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm256_setzero_si256()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe { Self(_mm256_setr_epi32(value, 0, 0, 0, 0, 0, 0, 0)) }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe { Self(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)) }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe { Self(_mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)) }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_max_epi32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_min_epi32(self.0, rhs.0)) }
    }
    trait_impl_int_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm256_mask_blend_epi32(mask.0, no.0, self.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm256_movepi32_mask(self.0) as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm256_permutexvar_epi32(indices.0, self.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe { Self(_mm256_permutex2var_epi32(indices.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let indices = _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            Self(_mm256_permutexvar_epi32(indices, self.0))
        }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_left!(_mm256_set_epi32, OFFSET, 8);
            Self(_mm256_permutexvar_epi32(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_right!(_mm256_set_epi32, OFFSET, 8);
            Self(_mm256_permutexvar_epi32(idx, self.0))
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let lo = _mm256_unpacklo_epi32(self.0, rhs.0);
            let hi = _mm256_unpackhi_epi32(self.0, rhs.0);
            (
                Self(_mm256_permute2x128_si256::<0x20>(lo, hi)),
                Self(_mm256_permute2x128_si256::<0x31>(lo, hi)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm256_set_epi32(14, 12, 10, 8, 6, 4, 2, 0);
            let idx2 = _mm256_set_epi32(15, 13, 11, 9, 7, 5, 3, 1);
            (
                Self(_mm256_permutex2var_epi32(self.0, idx1, rhs.0)),
                Self(_mm256_permutex2var_epi32(self.0, idx2, rhs.0)),
            )
        }
    }

    #[inline(always)]
    fn mask_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_add_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_sub_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_mul(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_mullo_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn maskz_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_add_epi32(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_sub_epi32(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_mul(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_mullo_epi32(mask.0, self.0, rhs.0)) }
    }
    crate::x86_64::macros::trait_impl_compress_expand_avx512!(epi32, 256);
}

impl_arith!(
    Int32x8,
    _mm256_add_epi32,
    _mm256_sub_epi32,
    _mm256_mullo_epi32
);

impl IntSimdTrait for Int32x8 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe {
            let even = _mm256_srli_epi64::<32>(_mm256_mul_epi32(self.0, rhs.0));
            let odd = _mm256_srli_epi64::<32>(_mm256_mul_epi32(
                _mm256_srli_epi64::<32>(self.0),
                _mm256_srli_epi64::<32>(rhs.0),
            ));
            let lo = _mm256_unpacklo_epi32(even, odd);
            let hi = _mm256_unpackhi_epi32(even, odd);
            Self(_mm256_unpacklo_epi64(lo, hi))
        }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_andnot_si256(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mask_and(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_and_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_or(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_or_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_xor(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_xor_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_not(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe {
            Self(_mm256_mask_xor_epi32(
                alter.0,
                mask.0,
                self.0,
                _mm256_set1_epi32(-1),
            ))
        }
    }
    #[inline(always)]
    fn mask_not_then_and(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_andnot_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn maskz_and(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_and_epi32(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_or(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_or_epi32(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_xor(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_xor_epi32(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_not(self, mask: Self::Mask) -> Self {
        unsafe {
            Self(_mm256_maskz_xor_epi32(
                mask.0,
                self.0,
                _mm256_set1_epi32(-1),
            ))
        }
    }
    #[inline(always)]
    fn maskz_not_then_and(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_andnot_epi32(mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        crate::generic::fallback::sint_saturating_add(self, rhs)
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        crate::generic::fallback::sint_saturating_sub(self, rhs)
    }
    #[inline(always)]
    fn saturating_abs(self) -> Self {
        unsafe {
            let abs = _mm256_abs_epi32(self.0);
            let min = _mm256_cmpeq_epi32(self.0, _mm256_set1_epi32(i32::MIN));
            Self(_mm256_add_epi32(abs, min))
        }
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        unsafe {
            let neg = _mm256_sub_epi32(_mm256_setzero_si256(), self.0);
            let min = _mm256_cmpeq_epi32(self.0, _mm256_set1_epi32(i32::MIN));
            Self(_mm256_add_epi32(neg, min))
        }
    }

    #[inline(always)]
    fn rol(self, count: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi32(31));
            let neg_count = _mm256_sub_epi32(_mm256_set1_epi32(32), count);
            Self(_mm256_or_si256(
                _mm256_sllv_epi32(self.0, count),
                _mm256_srlv_epi32(self.0, neg_count),
            ))
        }
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi32(31));
            let neg_count = _mm256_sub_epi32(_mm256_set1_epi32(32), count);
            Self(_mm256_or_si256(
                _mm256_srlv_epi32(self.0, count),
                _mm256_sllv_epi32(self.0, neg_count),
            ))
        }
    }

    #[inline(always)]
    fn mask_shl(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi32(31));
            Self(_mm256_mask_sllv_epi32(alter.0, mask.0, self.0, count))
        }
    }
    #[inline(always)]
    fn mask_shr(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi32(31));
            Self(_mm256_mask_srav_epi32(alter.0, mask.0, self.0, count))
        }
    }

    #[inline(always)]
    fn maskz_shl(self, mask: Self::Mask, count: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi32(31));
            Self(_mm256_maskz_sllv_epi32(mask.0, self.0, count))
        }
    }
    #[inline(always)]
    fn maskz_shr(self, mask: Self::Mask, count: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi32(31));
            Self(_mm256_maskz_srav_epi32(mask.0, self.0, count))
        }
    }

    #[inline(always)]
    fn popcount(self) -> Self {
        unsafe { Self(_mm256_popcnt_epi32(self.0)) }
    }
    #[inline(always)]
    fn mask_popcount(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_popcnt_epi32(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_popcount(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm256_maskz_popcnt_epi32(mask.0, self.0)) }
    }

    #[inline(always)]
    fn clz(self) -> Self {
        unsafe { Self(_mm256_lzcnt_epi32(self.0)) }
    }
    #[inline(always)]
    fn mask_clz(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_lzcnt_epi32(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_clz(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm256_maskz_lzcnt_epi32(mask.0, self.0)) }
    }
}

impl_bitop!(
    Int32x8,
    256,
    _mm256_and_si256,
    _mm256_set1_epi32,
    31,
    _mm256_sllv_epi32,
    _mm256_srav_epi32
);

impl I32ShiftConstSimdTrait for Int32x8 {
    #[inline(always)]
    fn shl_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm256_slli_epi32::<COUNT>(self.0)) }
    }
    #[inline(always)]
    fn shr_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm256_srai_epi32::<COUNT>(self.0)) }
    }
}

impl_for_simd_common!(Int32x8);
impl_for_simd_int!(Int32x8);
