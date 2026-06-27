use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, FloatSimdTrait, NarrowableSimdTrait,
    mask::bit_mask::BitMask8,
    x86_64::{
        FPCLASS_DENORMAL, FPCLASS_NEG_INF, FPCLASS_NEG_ZERO, FPCLASS_POS_INF, FPCLASS_POS_ZERO,
        FPCLASS_QNAN, FPCLASS_SNAN,
        macros::{
            call_for_rotate_left, call_for_rotate_right, impl_arith, trait_impl_comp,
            trait_impl_float_round, trait_impl_round_int_native,
        },
    },
};

impl NarrowableSimdTrait for Float64x8 {
    type NarrowedSimd = Float32x16;

    #[inline(always)]
    fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
        unsafe {
            let lo_f32 = _mm512_cvtpd_ps(self.0);
            let hi_f32 = _mm512_cvtpd_ps(hi.0);
            Float32x16(_mm512_insertf32x8(
                _mm512_castps256_ps512(lo_f32),
                hi_f32,
                1,
            ))
        }
    }

    #[inline(always)]
    fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
        let lo = self.simd_clamp(
            Self::splat(-(f32::MAX as f64)),
            Self::splat(f32::MAX as f64),
        );
        let hi = hi.simd_clamp(
            Self::splat(-(f32::MAX as f64)),
            Self::splat(f32::MAX as f64),
        );
        Self::narrow_combine(lo, hi)
    }
}

impl CommonSimdTrait for Float64x8 {
    type Scalar = f64;
    type Mask = BitMask8;
    type FixedArray = [f64; 8];

    type IntSimd = Int64x8;
    type UintSimd = Uint64x8;
    #[inline(always)]
    fn transmute_int(self) -> Int64x8 {
        unsafe { Int64x8(_mm512_castpd_si512(self.0)) }
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint64x8 {
        unsafe { Uint64x8(_mm512_castpd_si512(self.0)) }
    }

    #[inline(always)]
    fn mul_add(self, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm512_fmadd_pd(self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn mul_sub(self, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm512_fmsub_pd(self.0, mul.0, sub.0)) }
    }
    #[inline(always)]
    fn neg_mul_add(self, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm512_fnmadd_pd(self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn neg_mul_sub(self, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm512_fnmsub_pd(self.0, mul.0, sub.0)) }
    }

    trait_impl_comp!(
        BitMask8,
        _mm512_cmp_pd_mask,
        _CMP_LT_OQ,
        _CMP_LE_OQ,
        _CMP_GT_OQ,
        _CMP_GE_OQ,
        _CMP_EQ_OQ,
        _CMP_NEQ_UQ,
    );

    trait_impl_float_sign!();

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm512_set1_pd(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm512_setzero_pd()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe { Self(_mm512_set_pd(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, value)) }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe { Self(_mm512_set_pd(7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0)) }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe { Self(_mm512_set_pd(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)) }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_max_pd(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_min_pd(self.0, rhs.0)) }
    }
    trait_impl_float_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm512_mask_blend_pd(mask.0, no.0, self.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm512_movepi64_mask(_mm512_castpd_si512(self.0)) as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm512_permutexvar_pd(indices.0, self.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe { Self(_mm512_permutex2var_pd(self.0, indices.0, rhs.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let idx = _mm512_set_epi64(0, 1, 2, 3, 4, 5, 6, 7);
            Self(_mm512_permutexvar_pd(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_left!(_mm512_set_epi64, OFFSET, 8);
            Self(_mm512_permutexvar_pd(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_right!(_mm512_set_epi64, OFFSET, 8);
            Self(_mm512_permutexvar_pd(idx, self.0))
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm512_set_epi64(11, 3, 10, 2, 9, 1, 8, 0);
            let idx2 = _mm512_set_epi64(15, 7, 14, 6, 13, 5, 12, 4);
            (
                Self(_mm512_permutex2var_pd(self.0, idx1, rhs.0)),
                Self(_mm512_permutex2var_pd(self.0, idx2, rhs.0)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
            let idx2 = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
            (
                Self(_mm512_permutex2var_pd(self.0, idx1, rhs.0)),
                Self(_mm512_permutex2var_pd(self.0, idx2, rhs.0)),
            )
        }
    }

    #[inline(always)]
    fn reduce_add(self) -> Self::Scalar {
        unsafe { _mm512_reduce_add_pd(self.0) }
    }
    #[inline(always)]
    fn reduce_mul(self) -> Self::Scalar {
        unsafe { _mm512_reduce_mul_pd(self.0) }
    }
    #[inline(always)]
    fn reduce_min(self) -> Self::Scalar {
        unsafe { _mm512_reduce_min_pd(self.0) }
    }
    #[inline(always)]
    fn reduce_max(self) -> Self::Scalar {
        unsafe { _mm512_reduce_max_pd(self.0) }
    }

    #[inline(always)]
    fn mask_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_add_pd(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_sub_pd(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_mul(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_mul_pd(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm512_mask_fmadd_pd(self.0, mask.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn mask_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm512_mask_fmsub_pd(self.0, mask.0, mul.0, sub.0)) }
    }
    #[inline(always)]
    fn mask_neg_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm512_mask_fnmadd_pd(self.0, mask.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn mask_neg_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm512_mask_fnmsub_pd(self.0, mask.0, mul.0, sub.0)) }
    }

    #[inline(always)]
    fn maskz_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_add_pd(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_sub_pd(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_mul(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_mul_pd(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm512_maskz_fmadd_pd(mask.0, self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn maskz_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm512_maskz_fmsub_pd(mask.0, self.0, mul.0, sub.0)) }
    }
    #[inline(always)]
    fn maskz_neg_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm512_maskz_fnmadd_pd(mask.0, self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn maskz_neg_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm512_maskz_fnmsub_pd(mask.0, self.0, mul.0, sub.0)) }
    }
    crate::x86_64::macros::trait_impl_compress_expand_avx512!(pd, 512);
}

impl_arith!(
    float,
    Float64x8,
    _mm512_add_pd,
    _mm512_sub_pd,
    _mm512_mul_pd
);

impl FloatSimdTrait for Float64x8 {
    #[inline(always)]
    fn is_either_nan(self, rhs: Self) -> Self::Mask {
        unsafe { BitMask8(_mm512_cmp_pd_mask(self.0, rhs.0, _CMP_UNORD_Q)) }
    }

    #[inline(always)]
    fn is_finite(self) -> Self::Mask {
        unsafe {
            BitMask8(!_mm512_fpclass_pd_mask(
                self.0,
                FPCLASS_QNAN | FPCLASS_SNAN | FPCLASS_POS_INF | FPCLASS_NEG_INF,
            ))
        }
    }
    #[inline(always)]
    fn is_infinity(self) -> Self::Mask {
        unsafe {
            BitMask8(_mm512_fpclass_pd_mask(
                self.0,
                FPCLASS_POS_INF | FPCLASS_NEG_INF,
            ))
        }
    }
    #[inline(always)]
    fn is_normal(self) -> Self::Mask {
        unsafe {
            BitMask8(!_mm512_fpclass_pd_mask(
                self.0,
                FPCLASS_QNAN
                    | FPCLASS_SNAN
                    | FPCLASS_POS_INF
                    | FPCLASS_NEG_INF
                    | FPCLASS_DENORMAL
                    | FPCLASS_POS_ZERO
                    | FPCLASS_NEG_ZERO,
            ))
        }
    }
    #[inline(always)]
    fn is_subnormal(self) -> Self::Mask {
        unsafe { BitMask8(_mm512_fpclass_pd_mask(self.0, FPCLASS_DENORMAL)) }
    }
    #[inline(always)]
    fn is_nan(self) -> Self::Mask {
        unsafe { BitMask8(_mm512_fpclass_pd_mask(self.0, FPCLASS_QNAN | FPCLASS_SNAN)) }
    }
    #[inline(always)]
    fn is_zero(self) -> Self::Mask {
        unsafe {
            BitMask8(_mm512_fpclass_pd_mask(
                self.0,
                FPCLASS_POS_ZERO | FPCLASS_NEG_ZERO,
            ))
        }
    }

    #[inline(always)]
    fn is_positive_infinity(self) -> Self::Mask {
        unsafe { BitMask8(_mm512_fpclass_pd_mask(self.0, FPCLASS_POS_INF)) }
    }
    #[inline(always)]
    fn is_negative_infinity(self) -> Self::Mask {
        unsafe { BitMask8(_mm512_fpclass_pd_mask(self.0, FPCLASS_NEG_INF)) }
    }
    #[inline(always)]
    fn is_positive_zero(self) -> Self::Mask {
        unsafe { BitMask8(_mm512_fpclass_pd_mask(self.0, FPCLASS_POS_ZERO)) }
    }
    #[inline(always)]
    fn is_negative_zero(self) -> Self::Mask {
        unsafe { BitMask8(_mm512_fpclass_pd_mask(self.0, FPCLASS_NEG_ZERO)) }
    }

    #[inline(always)]
    fn mask_div(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_div_pd(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_div(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_div_pd(mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn estimated_recip(self) -> Self {
        unsafe { Self(_mm512_rcp14_pd(self.0)) }
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Self(_mm512_sqrt_pd(self.0)) }
    }
    #[inline(always)]
    fn estimated_rsqrt(self) -> Self {
        unsafe { Self(_mm512_rsqrt14_pd(self.0)) }
    }

    trait_impl_float_round!(_mm512_roundscale_pd);
    trait_impl_round_int_native!(f64, i64, Int64x8, _mm512_cvttpd_epi64);
}

impl core::ops::Div for Float64x8 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_div_pd(self.0, rhs.0)) }
    }
}

impl_for_simd_common!(Float64x8);
impl_for_simd_float!(Float64x8);
