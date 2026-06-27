use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, FloatSimdTrait, NarrowableSimdTrait,
    mask::bit_mask::BitMask4,
    x86_64::{
        FPCLASS_DENORMAL, FPCLASS_NEG_INF, FPCLASS_NEG_ZERO, FPCLASS_POS_INF, FPCLASS_POS_ZERO,
        FPCLASS_QNAN, FPCLASS_SNAN,
        macros::{
            call_for_rotate_left, call_for_rotate_right, impl_arith, trait_impl_comp,
            trait_impl_float_round, trait_impl_round_int_native,
        },
    },
};

impl NarrowableSimdTrait for Float64x4 {
    type NarrowedSimd = Float32x8;

    #[inline(always)]
    fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
        unsafe {
            let lo_f32 = _mm256_cvtpd_ps(self.0);
            let hi_f32 = _mm256_cvtpd_ps(hi.0);
            Float32x8(_mm256_insertf128_ps(
                _mm256_castps128_ps256(lo_f32),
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

impl CommonSimdTrait for Float64x4 {
    type Scalar = f64;
    type Mask = BitMask4;
    type FixedArray = [f64; 4];

    type IntSimd = Int64x4;
    type UintSimd = Uint64x4;
    #[inline(always)]
    fn transmute_int(self) -> Int64x4 {
        unsafe { Int64x4(_mm256_castpd_si256(self.0)) }
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint64x4 {
        unsafe { Uint64x4(_mm256_castpd_si256(self.0)) }
    }

    #[inline(always)]
    fn mul_add(self, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm256_fmadd_pd(self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn mul_sub(self, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm256_fmsub_pd(self.0, mul.0, sub.0)) }
    }
    #[inline(always)]
    fn neg_mul_add(self, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm256_fnmadd_pd(self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn neg_mul_sub(self, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm256_fnmsub_pd(self.0, mul.0, sub.0)) }
    }

    trait_impl_comp!(
        BitMask4,
        _mm256_cmp_pd_mask,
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
        unsafe { Self(_mm256_set1_pd(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm256_setzero_pd()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe { Self(_mm256_setr_pd(value, 0.0, 0.0, 0.0)) }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe { Self(_mm256_setr_pd(0.0, 1.0, 2.0, 3.0)) }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe { Self(_mm256_setr_pd(3.0, 2.0, 1.0, 0.0)) }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_max_pd(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_min_pd(self.0, rhs.0)) }
    }
    trait_impl_float_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm256_mask_blend_pd(mask.0, no.0, self.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm256_movepi64_mask(_mm256_castpd_si256(self.0)) as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm256_permutexvar_pd(indices.0, self.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe { Self(_mm256_permutex2var_pd(self.0, indices.0, rhs.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let idx = _mm256_set_epi64x(0, 1, 2, 3);
            Self(_mm256_permutexvar_pd(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_left!(_mm256_set_epi64x, OFFSET, 4);
            Self(_mm256_permutexvar_pd(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_right!(_mm256_set_epi64x, OFFSET, 4);
            Self(_mm256_permutexvar_pd(idx, self.0))
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let lo = _mm256_unpacklo_pd(self.0, rhs.0);
            let hi = _mm256_unpackhi_pd(self.0, rhs.0);
            (
                Self(_mm256_permute2f128_pd::<0x20>(lo, hi)),
                Self(_mm256_permute2f128_pd::<0x31>(lo, hi)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm256_set_epi64x(6, 4, 2, 0);
            let idx2 = _mm256_set_epi64x(7, 5, 3, 1);
            (
                Self(_mm256_permutex2var_pd(self.0, idx1, rhs.0)),
                Self(_mm256_permutex2var_pd(self.0, idx2, rhs.0)),
            )
        }
    }

    #[inline(always)]
    fn mask_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_add_pd(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_sub_pd(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_mul(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_mul_pd(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm256_mask_fmadd_pd(self.0, mask.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn mask_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm256_mask_fmsub_pd(self.0, mask.0, mul.0, sub.0)) }
    }
    #[inline(always)]
    fn mask_neg_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm256_mask_fnmadd_pd(self.0, mask.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn mask_neg_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm256_mask_fnmsub_pd(self.0, mask.0, mul.0, sub.0)) }
    }

    #[inline(always)]
    fn maskz_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_add_pd(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_sub_pd(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_mul(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_mul_pd(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm256_maskz_fmadd_pd(mask.0, self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn maskz_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm256_maskz_fmsub_pd(mask.0, self.0, mul.0, sub.0)) }
    }
    #[inline(always)]
    fn maskz_neg_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm256_maskz_fnmadd_pd(mask.0, self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn maskz_neg_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm256_maskz_fnmsub_pd(mask.0, self.0, mul.0, sub.0)) }
    }
    crate::x86_64::macros::trait_impl_compress_expand_avx512!(pd, 256);
}

impl_arith!(
    float,
    Float64x4,
    _mm256_add_pd,
    _mm256_sub_pd,
    _mm256_mul_pd
);

impl FloatSimdTrait for Float64x4 {
    #[inline(always)]
    fn is_either_nan(self, rhs: Self) -> Self::Mask {
        unsafe { BitMask4(_mm256_cmp_pd_mask(self.0, rhs.0, _CMP_UNORD_Q)) }
    }

    #[inline(always)]
    fn is_finite(self) -> Self::Mask {
        unsafe {
            BitMask4(!_mm256_fpclass_pd_mask(
                self.0,
                FPCLASS_QNAN | FPCLASS_SNAN | FPCLASS_POS_INF | FPCLASS_NEG_INF,
            ))
        }
    }
    #[inline(always)]
    fn is_infinity(self) -> Self::Mask {
        unsafe {
            BitMask4(_mm256_fpclass_pd_mask(
                self.0,
                FPCLASS_POS_INF | FPCLASS_NEG_INF,
            ))
        }
    }
    #[inline(always)]
    fn is_normal(self) -> Self::Mask {
        unsafe {
            BitMask4(!_mm256_fpclass_pd_mask(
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
        unsafe { BitMask4(_mm256_fpclass_pd_mask(self.0, FPCLASS_DENORMAL)) }
    }
    #[inline(always)]
    fn is_nan(self) -> Self::Mask {
        unsafe { BitMask4(_mm256_fpclass_pd_mask(self.0, FPCLASS_QNAN | FPCLASS_SNAN)) }
    }
    #[inline(always)]
    fn is_zero(self) -> Self::Mask {
        unsafe {
            BitMask4(_mm256_fpclass_pd_mask(
                self.0,
                FPCLASS_POS_ZERO | FPCLASS_NEG_ZERO,
            ))
        }
    }

    #[inline(always)]
    fn is_positive_infinity(self) -> Self::Mask {
        unsafe { BitMask4(_mm256_fpclass_pd_mask(self.0, FPCLASS_POS_INF)) }
    }
    #[inline(always)]
    fn is_negative_infinity(self) -> Self::Mask {
        unsafe { BitMask4(_mm256_fpclass_pd_mask(self.0, FPCLASS_NEG_INF)) }
    }
    #[inline(always)]
    fn is_positive_zero(self) -> Self::Mask {
        unsafe { BitMask4(_mm256_fpclass_pd_mask(self.0, FPCLASS_POS_ZERO)) }
    }
    #[inline(always)]
    fn is_negative_zero(self) -> Self::Mask {
        unsafe { BitMask4(_mm256_fpclass_pd_mask(self.0, FPCLASS_NEG_ZERO)) }
    }

    #[inline(always)]
    fn mask_div(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_div_pd(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_div(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_div_pd(mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn estimated_recip(self) -> Self {
        unsafe { Self(_mm256_rcp14_pd(self.0)) }
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Self(_mm256_sqrt_pd(self.0)) }
    }
    #[inline(always)]
    fn estimated_rsqrt(self) -> Self {
        unsafe { Self(_mm256_rsqrt14_pd(self.0)) }
    }

    trait_impl_float_round!(_mm256_roundscale_pd);
    trait_impl_round_int_native!(f64, i64, Int64x4, _mm256_cvttpd_epi64);
}

impl core::ops::Div for Float64x4 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_div_pd(self.0, rhs.0)) }
    }
}

impl_for_simd_common!(Float64x4);
impl_for_simd_float!(Float64x4);
