use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, FloatSimdTrait, MaskTrait, NarrowableSimdTrait,
    x86_64::macros::{
        impl_arith, trait_impl_comp, trait_impl_float_round, trait_impl_shuffle_sse_f64,
    },
};

impl NarrowableSimdTrait for Float64x2 {
    type NarrowedSimd = Float32x4;

    #[inline(always)]
    fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
        unsafe { Float32x4(_mm_movelh_ps(_mm_cvtpd_ps(self.0), _mm_cvtpd_ps(hi.0))) }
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

impl Float64x2 {
    #[inline(always)]
    fn mask_from_cmp(v: __m128d) -> Mask2 {
        unsafe { Mask2(_mm_castpd_si128(v)) }
    }
}

impl CommonSimdTrait for Float64x2 {
    type Scalar = f64;
    type Mask = Mask2;
    type FixedArray = [f64; 2];

    type IntSimd = Int64x2;
    type UintSimd = Uint64x2;
    #[inline(always)]
    fn transmute_int(self) -> Int64x2 {
        unsafe { Int64x2(_mm_castpd_si128(self.0)) }
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint64x2 {
        unsafe { Uint64x2(_mm_castpd_si128(self.0)) }
    }

    trait_impl_comp!(
        Self::mask_from_cmp,
        _mm_cmp_pd,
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
        unsafe { Self(_mm_set1_pd(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm_setzero_pd()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe { Self(_mm_setr_pd(value, 0.0)) }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe { Self(_mm_setr_pd(0.0, 1.0)) }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe { Self(_mm_setr_pd(1.0, 0.0)) }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm_max_pd(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm_min_pd(self.0, rhs.0)) }
    }
    trait_impl_float_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm_blendv_pd(no.0, self.0, _mm_castsi128_pd(mask.0))) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm_movemask_pd(self.0) as u32 as usize }
    }

    trait_impl_shuffle_sse_f64!();
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe { Self(_mm_permute_pd::<0b01>(self.0)) }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        match OFFSET {
            0 => self,
            1 => unsafe { Self(_mm_permute_pd::<0b01>(self.0)) },
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        match OFFSET {
            0 => self,
            1 => unsafe { Self(_mm_permute_pd::<0b01>(self.0)) },
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            (
                Self(_mm_unpacklo_pd(self.0, rhs.0)),
                Self(_mm_unpackhi_pd(self.0, rhs.0)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            (
                Self(_mm_unpacklo_pd(self.0, rhs.0)),
                Self(_mm_unpackhi_pd(self.0, rhs.0)),
            )
        }
    }
}

impl_arith!(float, Float64x2, _mm_add_pd, _mm_sub_pd, _mm_mul_pd);

impl FloatSimdTrait for Float64x2 {
    #[inline(always)]
    fn is_either_nan(self, rhs: Self) -> Self::Mask {
        Self::mask_from_cmp(unsafe { _mm_cmp_pd::<_CMP_UNORD_Q>(self.0, rhs.0) })
    }

    #[inline(always)]
    fn is_finite(self) -> Self::Mask {
        Mask2::from_fn(
            #[inline(always)]
            |i| self[i].is_finite(),
        )
    }
    #[inline(always)]
    fn is_infinity(self) -> Self::Mask {
        Mask2::from_fn(
            #[inline(always)]
            |i| self[i].is_infinite(),
        )
    }
    #[inline(always)]
    fn is_normal(self) -> Self::Mask {
        Mask2::from_fn(
            #[inline(always)]
            |i| self[i].is_normal(),
        )
    }
    #[inline(always)]
    fn is_subnormal(self) -> Self::Mask {
        Mask2::from_fn(
            #[inline(always)]
            |i| self[i].classify() == core::num::FpCategory::Subnormal,
        )
    }
    #[inline(always)]
    fn is_nan(self) -> Self::Mask {
        self.simd_ne(self)
    }
    #[inline(always)]
    fn is_zero(self) -> Self::Mask {
        self.simd_eq(Self::zero())
    }

    #[inline(always)]
    fn is_positive_infinity(self) -> Self::Mask {
        self.simd_eq(Self::splat(f64::INFINITY))
    }
    #[inline(always)]
    fn is_negative_infinity(self) -> Self::Mask {
        self.simd_eq(Self::splat(f64::NEG_INFINITY))
    }
    #[inline(always)]
    fn is_positive_zero(self) -> Self::Mask {
        self.transmute_uint().simd_eq(Self::UintSimd::splat(0))
    }
    #[inline(always)]
    fn is_negative_zero(self) -> Self::Mask {
        use crate::IntTrait;
        self.transmute_uint().simd_eq(Self::UintSimd::splat(
            <Self::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK,
        ))
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Self(_mm_sqrt_pd(self.0)) }
    }

    trait_impl_float_round!(_mm_round_pd);
    trait_impl_round_int!(f64, i64);
}

impl core::ops::Div for Float64x2 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        unsafe { Self(_mm_div_pd(self.0, rhs.0)) }
    }
}

impl_for_simd_common!(Float64x2);
impl_for_simd_float!(Float64x2);
