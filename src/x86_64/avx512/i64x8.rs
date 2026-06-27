use core::arch::x86_64::*;

use super::super::U32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait,
    mask::bit_mask::BitMask8,
    x86_64::macros::{
        call_for_rotate_left, call_for_rotate_right, impl_arith, impl_bitop,
        impl_x86_narrow_avx512_512, trait_impl_comp,
    },
};

impl_x86_narrow_avx512_512!(
    Int64x8,
    Int32x16,
    _mm512_cvtepi64_epi32,
    _mm512_cvtsepi64_epi32
);

impl FloatTransmutableSimdTrait for Int64x8 {
    type FloatSimd = Float64x8;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { Float64x8(_mm512_castsi512_pd(self.0)) }
    }
}

impl CommonSimdTrait for Int64x8 {
    type Scalar = i64;
    type Mask = BitMask8;
    type FixedArray = [i64; 8];

    type IntSimd = Self;
    type UintSimd = Uint64x8;
    #[inline(always)]
    fn transmute_int(self) -> Int64x8 {
        self
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint64x8 {
        Uint64x8(self.0)
    }

    trait_impl_comp!(
        BitMask8,
        _mm512_cmp_epi64_mask,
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
        unsafe { Self(_mm512_abs_epi64(self.0)) }
    }
    #[inline(always)]
    fn mask_abs(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_abs_epi64(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_abs(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm512_maskz_abs_epi64(mask.0, self.0)) }
    }

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm512_set1_epi64(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm512_setzero_si512()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe { Self(_mm512_set_epi64(0, 0, 0, 0, 0, 0, 0, value)) }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe { Self(_mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0)) }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe { Self(_mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7)) }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_max_epi64(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_min_epi64(self.0, rhs.0)) }
    }
    trait_impl_int_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm512_mask_blend_epi64(mask.0, no.0, self.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm512_movepi64_mask(self.0) as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm512_permutexvar_epi64(indices.0, self.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe { Self(_mm512_permutex2var_epi64(indices.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let indices = _mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7);
            Self(_mm512_permutexvar_epi64(indices, self.0))
        }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_left!(_mm512_set_epi64, OFFSET, 8);
            Self(_mm512_permutexvar_epi64(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_right!(_mm512_set_epi64, OFFSET, 8);
            Self(_mm512_permutexvar_epi64(idx, self.0))
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0);
            let idx2 = _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4);
            (
                Self(_mm512_permutex2var_epi64(self.0, idx1, rhs.0)),
                Self(_mm512_permutex2var_epi64(self.0, idx2, rhs.0)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
            let idx2 = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
            (
                Self(_mm512_permutex2var_epi64(self.0, idx1, rhs.0)),
                Self(_mm512_permutex2var_epi64(self.0, idx2, rhs.0)),
            )
        }
    }

    #[inline(always)]
    fn reduce_add(self) -> Self::Scalar {
        unsafe { _mm512_reduce_add_epi64(self.0) }
    }
    #[inline(always)]
    fn reduce_mul(self) -> Self::Scalar {
        unsafe { _mm512_reduce_mul_epi64(self.0) }
    }
    #[inline(always)]
    fn reduce_min(self) -> Self::Scalar {
        unsafe { _mm512_reduce_min_epi64(self.0) }
    }
    #[inline(always)]
    fn reduce_max(self) -> Self::Scalar {
        unsafe { _mm512_reduce_max_epi64(self.0) }
    }

    #[inline(always)]
    fn mask_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_add_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_sub_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_mul(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_mullo_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn maskz_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_add_epi64(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_sub_epi64(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_mul(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_mullo_epi64(mask.0, self.0, rhs.0)) }
    }
    crate::x86_64::macros::trait_impl_compress_expand_avx512!(epi64, 512);
}

impl_arith!(
    Int64x8,
    _mm512_add_epi64,
    _mm512_sub_epi64,
    _mm512_mullo_epi64
);

impl IntSimdTrait for Int64x8 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe { Self(crate::x86_64::macros::mulhi_epi64_512(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_andnot_si512(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mask_and(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_and_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_or(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_or_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_xor(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_xor_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_not(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe {
            Self(_mm512_mask_xor_epi64(
                alter.0,
                mask.0,
                self.0,
                _mm512_set1_epi64(-1),
            ))
        }
    }
    #[inline(always)]
    fn mask_not_then_and(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_andnot_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn maskz_and(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_and_epi64(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_or(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_or_epi64(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_xor(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_xor_epi64(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_not(self, mask: Self::Mask) -> Self {
        unsafe {
            Self(_mm512_maskz_xor_epi64(
                mask.0,
                self.0,
                _mm512_set1_epi64(-1),
            ))
        }
    }
    #[inline(always)]
    fn maskz_not_then_and(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_andnot_epi64(mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn reduce_and(self) -> Self::Scalar {
        unsafe { _mm512_reduce_and_epi64(self.0) }
    }
    #[inline(always)]
    fn reduce_or(self) -> Self::Scalar {
        unsafe { _mm512_reduce_or_epi64(self.0) }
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
            let abs = _mm512_abs_epi64(self.0);
            let min = _mm512_cmpeq_epi64_mask(self.0, _mm512_set1_epi64(i64::MIN));
            Self(_mm512_mask_add_epi64(abs, min, abs, _mm512_set1_epi64(-1)))
        }
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        unsafe {
            let neg = _mm512_sub_epi64(_mm512_setzero_si512(), self.0);
            let min = _mm512_cmpeq_epi64_mask(self.0, _mm512_set1_epi64(i64::MIN));
            Self(_mm512_mask_add_epi64(neg, min, neg, _mm512_set1_epi64(-1)))
        }
    }

    #[inline(always)]
    fn rol(self, count: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi64(63));
            let neg_count = _mm512_sub_epi64(_mm512_set1_epi64(64), count);
            Self(_mm512_or_si512(
                _mm512_sllv_epi64(self.0, count),
                _mm512_srlv_epi64(self.0, neg_count),
            ))
        }
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi64(63));
            let neg_count = _mm512_sub_epi64(_mm512_set1_epi64(64), count);
            Self(_mm512_or_si512(
                _mm512_srlv_epi64(self.0, count),
                _mm512_sllv_epi64(self.0, neg_count),
            ))
        }
    }

    #[inline(always)]
    fn mask_shl(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi64(63));
            Self(_mm512_mask_sllv_epi64(alter.0, mask.0, self.0, count))
        }
    }
    #[inline(always)]
    fn mask_shr(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi64(63));
            Self(_mm512_mask_srav_epi64(alter.0, mask.0, self.0, count))
        }
    }

    #[inline(always)]
    fn maskz_shl(self, mask: Self::Mask, count: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi64(63));
            Self(_mm512_maskz_sllv_epi64(mask.0, self.0, count))
        }
    }
    #[inline(always)]
    fn maskz_shr(self, mask: Self::Mask, count: Self) -> Self {
        unsafe {
            let count = _mm512_and_si512(count.0, _mm512_set1_epi64(63));
            Self(_mm512_maskz_srav_epi64(mask.0, self.0, count))
        }
    }

    #[inline(always)]
    fn popcount(self) -> Self {
        unsafe { Self(_mm512_popcnt_epi64(self.0)) }
    }
    #[inline(always)]
    fn mask_popcount(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_popcnt_epi64(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_popcount(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm512_maskz_popcnt_epi64(mask.0, self.0)) }
    }

    #[inline(always)]
    fn clz(self) -> Self {
        unsafe { Self(_mm512_lzcnt_epi64(self.0)) }
    }
    #[inline(always)]
    fn mask_clz(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_lzcnt_epi64(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_clz(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm512_maskz_lzcnt_epi64(mask.0, self.0)) }
    }
}

impl_bitop!(
    Int64x8,
    512,
    _mm512_and_si512,
    _mm512_set1_epi64,
    63,
    _mm512_sllv_epi64,
    _mm512_srav_epi64
);

impl U32ShiftConstSimdTrait for Int64x8 {
    #[inline(always)]
    fn shl_same_const<const COUNT: u32>(self) -> Self {
        unsafe { Self(_mm512_slli_epi64(self.0, COUNT)) }
    }
    #[inline(always)]
    fn shr_same_const<const COUNT: u32>(self) -> Self {
        unsafe { Self(_mm512_srai_epi64(self.0, COUNT)) }
    }
}

impl_for_simd_common!(Int64x8);
impl_for_simd_int!(Int64x8);
