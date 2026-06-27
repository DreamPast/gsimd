use core::arch::x86_64::*;

use super::super::U32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, WidenableSimdTrait,
    mask::bit_mask::BitMask16,
    x86_64::macros::{
        call_for_rotate_left, call_for_rotate_right, impl_arith, impl_bitop,
        impl_x86_narrow_avx512_512, trait_impl_comp,
    },
};

impl WidenableSimdTrait for Int32x16 {
    type WidenedSimd = Int64x8;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Int64x8(unsafe { _mm512_cvtepi32_epi64(_mm512_castsi512_si256(self.0)) })
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Int64x8(unsafe { _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(self.0, 1)) })
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let even = _mm512_mul_epi32(self.0, rhs.0);
            let odd = _mm512_mul_epi32(_mm512_srli_epi64(self.0, 32), _mm512_srli_epi64(rhs.0, 32));
            Int64x8(_mm512_add_epi64(even, odd))
        }
    }
}

impl_x86_narrow_avx512_512!(
    Int32x16,
    Int16x32,
    _mm512_cvtepi32_epi16,
    _mm512_cvtsepi32_epi16
);

impl FloatTransmutableSimdTrait for Int32x16 {
    type FloatSimd = Float32x16;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { Float32x16(_mm512_castsi512_ps(self.0)) }
    }
}

impl CommonSimdTrait for Int32x16 {
    type Scalar = i32;
    type Mask = BitMask16;
    type FixedArray = [i32; 16];

    type IntSimd = Self;
    type UintSimd = Uint32x16;
    #[inline(always)]
    fn transmute_int(self) -> Int32x16 {
        self
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint32x16 {
        Uint32x16(self.0)
    }

    trait_impl_comp!(
        BitMask16,
        _mm512_cmp_epi32_mask,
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
        unsafe { Self(_mm512_abs_epi32(self.0)) }
    }
    #[inline(always)]
    fn mask_abs(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_abs_epi32(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_abs(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm512_maskz_abs_epi32(mask.0, self.0)) }
    }

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm512_set1_epi32(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm512_setzero_si512()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe {
            Self(_mm512_set_epi32(
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, value,
            ))
        }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe {
            Self(_mm512_set_epi32(
                15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
            ))
        }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe {
            Self(_mm512_set_epi32(
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            ))
        }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_max_epi32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_min_epi32(self.0, rhs.0)) }
    }
    trait_impl_int_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm512_mask_blend_epi32(mask.0, no.0, self.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm512_movepi32_mask(self.0) as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm512_permutexvar_epi32(indices.0, self.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe { Self(_mm512_permutex2var_epi32(indices.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let indices = _mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            Self(_mm512_permutexvar_epi32(indices, self.0))
        }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_left!(_mm512_set_epi32, OFFSET, 16);
            Self(_mm512_permutexvar_epi32(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_right!(_mm512_set_epi32, OFFSET, 16);
            Self(_mm512_permutexvar_epi32(idx, self.0))
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm512_set_epi32(23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
            let idx2 =
                _mm512_set_epi32(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8);
            (
                Self(_mm512_permutex2var_epi32(self.0, idx1, rhs.0)),
                Self(_mm512_permutex2var_epi32(self.0, idx2, rhs.0)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
            let idx2 = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
            (
                Self(_mm512_permutex2var_epi32(self.0, idx1, rhs.0)),
                Self(_mm512_permutex2var_epi32(self.0, idx2, rhs.0)),
            )
        }
    }

    #[inline(always)]
    fn reduce_add(self) -> Self::Scalar {
        unsafe { _mm512_reduce_add_epi32(self.0) }
    }
    #[inline(always)]
    fn reduce_mul(self) -> Self::Scalar {
        unsafe { _mm512_reduce_mul_epi32(self.0) }
    }
    #[inline(always)]
    fn reduce_min(self) -> Self::Scalar {
        unsafe { _mm512_reduce_min_epi32(self.0) }
    }
    #[inline(always)]
    fn reduce_max(self) -> Self::Scalar {
        unsafe { _mm512_reduce_max_epi32(self.0) }
    }

    #[inline(always)]
    fn mask_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_add_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_sub_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_mul(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_mullo_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn maskz_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_add_epi32(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_sub_epi32(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_mul(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_mullo_epi32(mask.0, self.0, rhs.0)) }
    }
    crate::x86_64::macros::trait_impl_compress_expand_avx512!(epi32, 512);
}

impl_arith!(
    Int32x16,
    _mm512_add_epi32,
    _mm512_sub_epi32,
    _mm512_mullo_epi32
);

impl IntSimdTrait for Int32x16 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe {
            let even = _mm512_srli_epi64::<32>(_mm512_mul_epi32(self.0, rhs.0));
            let odd = _mm512_srli_epi64::<32>(_mm512_mul_epi32(
                _mm512_srli_epi64::<32>(self.0),
                _mm512_srli_epi64::<32>(rhs.0),
            ));
            let lo = _mm512_unpacklo_epi32(even, odd);
            let hi = _mm512_unpackhi_epi32(even, odd);
            Self(_mm512_unpacklo_epi64(lo, hi))
        }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_andnot_si512(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mask_and(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_and_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_or(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_or_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_xor(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_xor_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_not(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe {
            Self(_mm512_mask_xor_epi32(
                alter.0,
                mask.0,
                self.0,
                _mm512_set1_epi32(-1),
            ))
        }
    }
    #[inline(always)]
    fn mask_not_then_and(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_andnot_epi32(alter.0, mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn maskz_and(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_and_epi32(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_or(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_or_epi32(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_xor(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_xor_epi32(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_not(self, mask: Self::Mask) -> Self {
        unsafe {
            Self(_mm512_maskz_xor_epi32(
                mask.0,
                self.0,
                _mm512_set1_epi32(-1),
            ))
        }
    }
    #[inline(always)]
    fn maskz_not_then_and(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_andnot_epi32(mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn reduce_and(self) -> Self::Scalar {
        unsafe { _mm512_reduce_and_epi32(self.0) }
    }
    #[inline(always)]
    fn reduce_or(self) -> Self::Scalar {
        unsafe { _mm512_reduce_or_epi32(self.0) }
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
            let abs = _mm512_abs_epi32(self.0);
            let min = _mm512_cmpeq_epi32_mask(self.0, _mm512_set1_epi32(i32::MIN));
            Self(_mm512_mask_add_epi32(abs, min, abs, _mm512_set1_epi32(-1)))
        }
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        unsafe {
            let neg = _mm512_sub_epi32(_mm512_setzero_si512(), self.0);
            let min = _mm512_cmpeq_epi32_mask(self.0, _mm512_set1_epi32(i32::MIN));
            Self(_mm512_mask_add_epi32(neg, min, neg, _mm512_set1_epi32(-1)))
        }
    }

    #[inline(always)]
    fn rol(self, count: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi32(31));
            let neg_count = _mm512_sub_epi32(_mm512_set1_epi32(32), count);
            Self(_mm512_or_si512(
                _mm512_sllv_epi32(self.0, count),
                _mm512_srlv_epi32(self.0, neg_count),
            ))
        }
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi32(31));
            let neg_count = _mm512_sub_epi32(_mm512_set1_epi32(32), count);
            Self(_mm512_or_si512(
                _mm512_srlv_epi32(self.0, count),
                _mm512_sllv_epi32(self.0, neg_count),
            ))
        }
    }

    #[inline(always)]
    fn mask_shl(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi32(31));
            Self(_mm512_mask_sllv_epi32(alter.0, mask.0, self.0, count))
        }
    }
    #[inline(always)]
    fn mask_shr(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi32(31));
            Self(_mm512_mask_srav_epi32(alter.0, mask.0, self.0, count))
        }
    }

    #[inline(always)]
    fn maskz_shl(self, mask: Self::Mask, count: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi32(31));
            Self(_mm512_maskz_sllv_epi32(mask.0, self.0, count))
        }
    }
    #[inline(always)]
    fn maskz_shr(self, mask: Self::Mask, count: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi32(31));
            Self(_mm512_maskz_srav_epi32(mask.0, self.0, count))
        }
    }

    #[inline(always)]
    fn popcount(self) -> Self {
        unsafe { Self(_mm512_popcnt_epi32(self.0)) }
    }
    #[inline(always)]
    fn mask_popcount(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_popcnt_epi32(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_popcount(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm512_maskz_popcnt_epi32(mask.0, self.0)) }
    }

    #[inline(always)]
    fn clz(self) -> Self {
        unsafe { Self(_mm512_lzcnt_epi32(self.0)) }
    }
    #[inline(always)]
    fn mask_clz(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_lzcnt_epi32(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_clz(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm512_maskz_lzcnt_epi32(mask.0, self.0)) }
    }
}

impl_bitop!(
    Int32x16,
    512,
    _mm512_and_si512,
    _mm512_set1_epi32,
    31,
    _mm512_sllv_epi32,
    _mm512_srav_epi32
);

impl U32ShiftConstSimdTrait for Int32x16 {
    #[inline(always)]
    fn shl_same_const<const COUNT: u32>(self) -> Self {
        unsafe { Self(_mm512_slli_epi32(self.0, COUNT)) }
    }
    #[inline(always)]
    fn shr_same_const<const COUNT: u32>(self) -> Self {
        unsafe { Self(_mm512_srai_epi32(self.0, COUNT)) }
    }
}

impl_for_simd_common!(Int32x16);
impl_for_simd_int!(Int32x16);
