use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, FloatSimdTrait, MaskTrait, WidenableSimdTrait,
    x86_64::macros::{
        impl_arith, trait_impl_comp, trait_impl_float_round, trait_impl_round_int_native,
        trait_impl_shuffle_sse_f32,
    },
};

impl WidenableSimdTrait for Float32x4 {
    type WidenedSimd = Float64x2;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Float64x2(_mm_cvtps_pd(self.0)) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Float64x2(_mm_cvtps_pd(_mm_movehl_ps(self.0, self.0))) }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let lo = _mm_mul_pd(_mm_cvtps_pd(self.0), _mm_cvtps_pd(rhs.0));
            let hi = _mm_mul_pd(
                _mm_cvtps_pd(_mm_movehl_ps(self.0, self.0)),
                _mm_cvtps_pd(_mm_movehl_ps(rhs.0, rhs.0)),
            );
            let lo_sum = _mm_add_pd(lo, _mm_shuffle_pd::<1>(lo, lo));
            let hi_sum = _mm_add_pd(hi, _mm_shuffle_pd::<1>(hi, hi));
            Float64x2(_mm_unpacklo_pd(lo_sum, hi_sum))
        }
    }
}

impl Float32x4 {
    #[inline(always)]
    fn mask_from_cmp(v: __m128) -> Mask4 {
        unsafe { Mask4(_mm_castps_si128(v)) }
    }
}

impl CommonSimdTrait for Float32x4 {
    type Scalar = f32;
    type Mask = Mask4;
    type FixedArray = [f32; 4];

    type IntSimd = Int32x4;
    type UintSimd = Uint32x4;
    #[inline(always)]
    fn transmute_int(self) -> Int32x4 {
        unsafe { Int32x4(_mm_castps_si128(self.0)) }
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint32x4 {
        unsafe { Uint32x4(_mm_castps_si128(self.0)) }
    }

    trait_impl_comp!(
        Self::mask_from_cmp,
        _mm_cmp_ps,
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
        unsafe { Self(_mm_set1_ps(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm_setzero_ps()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe { Self(_mm_setr_ps(value, 0.0, 0.0, 0.0)) }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe { Self(_mm_setr_ps(0.0, 1.0, 2.0, 3.0)) }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe { Self(_mm_setr_ps(3.0, 2.0, 1.0, 0.0)) }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm_max_ps(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm_min_ps(self.0, rhs.0)) }
    }
    trait_impl_float_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm_blendv_ps(no.0, self.0, _mm_castsi128_ps(mask.0))) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm_movemask_ps(self.0) as u32 as usize }
    }

    trait_impl_shuffle_sse_f32!();
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe { Self(_mm_shuffle_ps::<0b00011011>(self.0, self.0)) }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        match OFFSET {
            0 => self,
            1 => unsafe { Self(_mm_shuffle_ps::<0b00111001>(self.0, self.0)) },
            2 => unsafe { Self(_mm_shuffle_ps::<0b01001110>(self.0, self.0)) },
            3 => unsafe { Self(_mm_shuffle_ps::<0b10010011>(self.0, self.0)) },
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        match OFFSET {
            0 => self,
            1 => unsafe { Self(_mm_shuffle_ps::<0b10010011>(self.0, self.0)) },
            2 => unsafe { Self(_mm_shuffle_ps::<0b01001110>(self.0, self.0)) },
            3 => unsafe { Self(_mm_shuffle_ps::<0b00111001>(self.0, self.0)) },
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            (
                Self(_mm_unpacklo_ps(self.0, rhs.0)),
                Self(_mm_unpackhi_ps(self.0, rhs.0)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            (
                Self(_mm_shuffle_ps::<0b10_00_10_00>(self.0, rhs.0)),
                Self(_mm_shuffle_ps::<0b11_01_11_01>(self.0, rhs.0)),
            )
        }
    }
}

impl_arith!(float, Float32x4, _mm_add_ps, _mm_sub_ps, _mm_mul_ps);

impl FloatSimdTrait for Float32x4 {
    #[inline(always)]
    fn is_either_nan(self, rhs: Self) -> Self::Mask {
        Self::mask_from_cmp(unsafe { _mm_cmp_ps::<_CMP_UNORD_Q>(self.0, rhs.0) })
    }

    #[inline(always)]
    fn is_finite(self) -> Self::Mask {
        Mask4::from_fn(
            #[inline(always)]
            |i| self[i].is_finite(),
        )
    }
    #[inline(always)]
    fn is_infinity(self) -> Self::Mask {
        Mask4::from_fn(
            #[inline(always)]
            |i| self[i].is_infinite(),
        )
    }
    #[inline(always)]
    fn is_normal(self) -> Self::Mask {
        Mask4::from_fn(
            #[inline(always)]
            |i| self[i].is_normal(),
        )
    }
    #[inline(always)]
    fn is_subnormal(self) -> Self::Mask {
        Mask4::from_fn(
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
        self.simd_eq(Self::splat(f32::INFINITY))
    }
    #[inline(always)]
    fn is_negative_infinity(self) -> Self::Mask {
        self.simd_eq(Self::splat(f32::NEG_INFINITY))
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
        unsafe { Self(_mm_sqrt_ps(self.0)) }
    }

    trait_impl_float_round!(_mm_round_ps);
    trait_impl_round_int_native!(f32, i32, Int32x4, _mm_cvttps_epi32);
}

impl core::ops::Div for Float32x4 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        unsafe { Self(_mm_div_ps(self.0, rhs.0)) }
    }
}

impl_for_simd_common!(Float32x4);
impl_for_simd_float!(Float32x4);
