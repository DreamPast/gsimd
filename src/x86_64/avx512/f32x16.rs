use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, FloatSimdTrait, WidenableSimdTrait,
    mask::bit_mask::BitMask16,
    x86_64::{
        FPCLASS_DENORMAL, FPCLASS_NEG_INF, FPCLASS_NEG_ZERO, FPCLASS_POS_INF, FPCLASS_POS_ZERO,
        FPCLASS_QNAN, FPCLASS_SNAN,
        macros::{
            call_for_rotate_left, call_for_rotate_right, impl_arith, trait_impl_comp,
            trait_impl_float_round, trait_impl_round_int_native,
        },
    },
};

impl WidenableSimdTrait for Float32x16 {
    type WidenedSimd = Float64x8;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Float64x8(_mm512_cvtps_pd(_mm512_castps512_ps256(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe {
            let hi = _mm512_extractf32x8_ps::<1>(self.0);
            Float64x8(_mm512_cvtps_pd(hi))
        }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let self_hi = _mm512_extractf32x8_ps::<1>(self.0);
            let rhs_hi = _mm512_extractf32x8_ps::<1>(rhs.0);
            let lo = _mm512_mul_pd(
                _mm512_cvtps_pd(_mm512_castps512_ps256(self.0)),
                _mm512_cvtps_pd(_mm512_castps512_ps256(rhs.0)),
            );
            let hi = _mm512_mul_pd(_mm512_cvtps_pd(self_hi), _mm512_cvtps_pd(rhs_hi));
            let lo_sum = _mm512_add_pd(lo, _mm512_permute_pd::<0b01010101>(lo));
            let hi_sum = _mm512_add_pd(hi, _mm512_permute_pd::<0b01010101>(hi));
            let lo_pair = _mm512_maskz_compress_pd(0x55, lo_sum);
            let hi_pair = _mm512_maskz_compress_pd(0x55, hi_sum);
            Float64x8(_mm512_insertf64x4::<1>(
                _mm512_castpd256_pd512(_mm512_castpd512_pd256(lo_pair)),
                _mm512_castpd512_pd256(hi_pair),
            ))
        }
    }
}

impl CommonSimdTrait for Float32x16 {
    type Scalar = f32;
    type Mask = BitMask16;
    type FixedArray = [f32; 16];

    type IntSimd = Int32x16;
    type UintSimd = Uint32x16;
    #[inline(always)]
    fn transmute_int(self) -> Int32x16 {
        unsafe { Int32x16(_mm512_castps_si512(self.0)) }
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint32x16 {
        unsafe { Uint32x16(_mm512_castps_si512(self.0)) }
    }

    #[inline(always)]
    fn mul_add(self, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm512_fmadd_ps(self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn mul_sub(self, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm512_fmsub_ps(self.0, mul.0, sub.0)) }
    }
    #[inline(always)]
    fn neg_mul_add(self, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm512_fnmadd_ps(self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn neg_mul_sub(self, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm512_fnmsub_ps(self.0, mul.0, sub.0)) }
    }

    trait_impl_comp!(
        BitMask16,
        _mm512_cmp_ps_mask,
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
        unsafe { Self(_mm512_set1_ps(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm512_setzero_ps()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe {
            Self(_mm512_set_ps(
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, value,
            ))
        }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe {
            Self(_mm512_set_ps(
                15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0,
                0.0,
            ))
        }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe {
            Self(_mm512_set_ps(
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                15.0,
            ))
        }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_max_ps(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_min_ps(self.0, rhs.0)) }
    }
    trait_impl_float_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm512_mask_blend_ps(mask.0, no.0, self.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm512_movepi32_mask(_mm512_castps_si512(self.0)) as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm512_permutexvar_ps(indices.0, self.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe { Self(_mm512_permutex2var_ps(self.0, indices.0, rhs.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let idx = _mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            Self(_mm512_permutexvar_ps(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_left!(_mm512_set_epi32, OFFSET, 16);
            Self(_mm512_permutexvar_ps(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_right!(_mm512_set_epi32, OFFSET, 16);
            Self(_mm512_permutexvar_ps(idx, self.0))
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm512_set_epi32(23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
            let idx2 =
                _mm512_set_epi32(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8);
            (
                Self(_mm512_permutex2var_ps(self.0, idx1, rhs.0)),
                Self(_mm512_permutex2var_ps(self.0, idx2, rhs.0)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
            let idx2 = _mm512_set_epi32(31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
            (
                Self(_mm512_permutex2var_ps(self.0, idx1, rhs.0)),
                Self(_mm512_permutex2var_ps(self.0, idx2, rhs.0)),
            )
        }
    }

    #[inline(always)]
    fn reduce_add(self) -> Self::Scalar {
        unsafe { _mm512_reduce_add_ps(self.0) }
    }
    #[inline(always)]
    fn reduce_mul(self) -> Self::Scalar {
        unsafe { _mm512_reduce_mul_ps(self.0) }
    }
    #[inline(always)]
    fn reduce_min(self) -> Self::Scalar {
        unsafe { _mm512_reduce_min_ps(self.0) }
    }
    #[inline(always)]
    fn reduce_max(self) -> Self::Scalar {
        unsafe { _mm512_reduce_max_ps(self.0) }
    }

    #[inline(always)]
    fn mask_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_add_ps(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_sub_ps(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_mul(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_mul_ps(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm512_mask_fmadd_ps(self.0, mask.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn mask_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm512_mask_fmsub_ps(self.0, mask.0, mul.0, sub.0)) }
    }
    #[inline(always)]
    fn mask_neg_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm512_mask_fnmadd_ps(self.0, mask.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn mask_neg_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm512_mask_fnmsub_ps(self.0, mask.0, mul.0, sub.0)) }
    }

    #[inline(always)]
    fn maskz_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_add_ps(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_sub_ps(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_mul(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_mul_ps(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm512_maskz_fmadd_ps(mask.0, self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn maskz_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm512_maskz_fmsub_ps(mask.0, self.0, mul.0, sub.0)) }
    }
    #[inline(always)]
    fn maskz_neg_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm512_maskz_fnmadd_ps(mask.0, self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn maskz_neg_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm512_maskz_fnmsub_ps(mask.0, self.0, mul.0, sub.0)) }
    }
    crate::x86_64::macros::trait_impl_compress_expand_avx512!(ps, 512);
}

impl_arith!(
    float,
    Float32x16,
    _mm512_add_ps,
    _mm512_sub_ps,
    _mm512_mul_ps
);

impl FloatSimdTrait for Float32x16 {
    #[inline(always)]
    fn is_either_nan(self, rhs: Self) -> Self::Mask {
        unsafe { BitMask16(_mm512_cmp_ps_mask(self.0, rhs.0, _CMP_UNORD_Q)) }
    }

    #[inline(always)]
    fn is_finite(self) -> Self::Mask {
        unsafe {
            BitMask16(!_mm512_fpclass_ps_mask(
                self.0,
                FPCLASS_QNAN | FPCLASS_SNAN | FPCLASS_POS_INF | FPCLASS_NEG_INF,
            ))
        }
    }
    #[inline(always)]
    fn is_infinity(self) -> Self::Mask {
        unsafe {
            BitMask16(_mm512_fpclass_ps_mask(
                self.0,
                FPCLASS_POS_INF | FPCLASS_NEG_INF,
            ))
        }
    }
    #[inline(always)]
    fn is_normal(self) -> Self::Mask {
        unsafe {
            BitMask16(!_mm512_fpclass_ps_mask(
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
        unsafe { BitMask16(_mm512_fpclass_ps_mask(self.0, FPCLASS_DENORMAL)) }
    }
    #[inline(always)]
    fn is_nan(self) -> Self::Mask {
        unsafe { BitMask16(_mm512_fpclass_ps_mask(self.0, FPCLASS_QNAN | FPCLASS_SNAN)) }
    }
    #[inline(always)]
    fn is_zero(self) -> Self::Mask {
        unsafe {
            BitMask16(_mm512_fpclass_ps_mask(
                self.0,
                FPCLASS_POS_ZERO | FPCLASS_NEG_ZERO,
            ))
        }
    }

    #[inline(always)]
    fn is_positive_infinity(self) -> Self::Mask {
        unsafe { BitMask16(_mm512_fpclass_ps_mask(self.0, FPCLASS_POS_INF)) }
    }
    #[inline(always)]
    fn is_negative_infinity(self) -> Self::Mask {
        unsafe { BitMask16(_mm512_fpclass_ps_mask(self.0, FPCLASS_NEG_INF)) }
    }
    #[inline(always)]
    fn is_positive_zero(self) -> Self::Mask {
        unsafe { BitMask16(_mm512_fpclass_ps_mask(self.0, FPCLASS_POS_ZERO)) }
    }
    #[inline(always)]
    fn is_negative_zero(self) -> Self::Mask {
        unsafe { BitMask16(_mm512_fpclass_ps_mask(self.0, FPCLASS_NEG_ZERO)) }
    }

    #[inline(always)]
    fn mask_div(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_div_ps(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_div(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_div_ps(mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn estimated_recip(self) -> Self {
        unsafe { Self(_mm512_rcp14_ps(self.0)) }
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Self(_mm512_sqrt_ps(self.0)) }
    }
    #[inline(always)]
    fn estimated_rsqrt(self) -> Self {
        unsafe { Self(_mm512_rsqrt14_ps(self.0)) }
    }

    trait_impl_float_round!(_mm512_roundscale_ps);
    trait_impl_round_int_native!(f32, i32, Int32x16, _mm512_cvttps_epi32);
}

impl core::ops::Div for Float32x16 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_div_ps(self.0, rhs.0)) }
    }
}

impl_for_simd_common!(Float32x16);
impl_for_simd_float!(Float32x16);
