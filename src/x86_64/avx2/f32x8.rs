use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, FloatSimdTrait, MaskTrait, WidenableSimdTrait,
    x86_64::macros::{
        call_for_rotate_left, call_for_rotate_right, impl_arith, trait_impl_comp,
        trait_impl_float_round, trait_impl_round_int_native,
    },
};

impl WidenableSimdTrait for Float32x8 {
    type WidenedSimd = Float64x4;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Float64x4(_mm256_cvtps_pd(_mm256_castps256_ps128(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe {
            let hi = _mm256_extractf128_ps::<1>(self.0);
            Float64x4(_mm256_cvtps_pd(hi))
        }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let self_hi = _mm256_extractf128_ps::<1>(self.0);
            let rhs_hi = _mm256_extractf128_ps::<1>(rhs.0);
            let lo = _mm256_mul_pd(
                _mm256_cvtps_pd(_mm256_castps256_ps128(self.0)),
                _mm256_cvtps_pd(_mm256_castps256_ps128(rhs.0)),
            );
            let hi = _mm256_mul_pd(_mm256_cvtps_pd(self_hi), _mm256_cvtps_pd(rhs_hi));
            Float64x4(pack_pair_sums_pd256(lo, hi))
        }
    }
}

#[inline(always)]
unsafe fn pack_pair_sums_pd256(lo: __m256d, hi: __m256d) -> __m256d {
    unsafe {
        let lo_sum = _mm256_add_pd(lo, _mm256_permute_pd::<0b0101>(lo));
        let hi_sum = _mm256_add_pd(hi, _mm256_permute_pd::<0b0101>(hi));
        let lo_pair = _mm_unpacklo_pd(
            _mm256_castpd256_pd128(lo_sum),
            _mm256_extractf128_pd::<1>(lo_sum),
        );
        let hi_pair = _mm_unpacklo_pd(
            _mm256_castpd256_pd128(hi_sum),
            _mm256_extractf128_pd::<1>(hi_sum),
        );
        _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(lo_pair), hi_pair)
    }
}

impl Float32x8 {
    #[inline(always)]
    fn mask_from_cmp(v: __m256) -> Mask8 {
        unsafe { Mask8(_mm256_castps_si256(v)) }
    }
}

impl CommonSimdTrait for Float32x8 {
    type Scalar = f32;
    type Mask = Mask8;
    type FixedArray = [f32; 8];

    type IntSimd = Int32x8;
    type UintSimd = Uint32x8;
    #[inline(always)]
    fn transmute_int(self) -> Int32x8 {
        unsafe { Int32x8(_mm256_castps_si256(self.0)) }
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint32x8 {
        unsafe { Uint32x8(_mm256_castps_si256(self.0)) }
    }

    crate::x86_64::macros::trait_impl_mask_load_store_avx2!(
        _mm256_maskload_ps,
        _mm256_maskstore_ps,
        *const f32,
        *mut f32
    );
    crate::x86_64::macros::trait_impl_gather_avx2!(ps);

    #[inline(always)]
    fn mul_add(self, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm256_fmadd_ps(self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn mul_sub(self, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm256_fmsub_ps(self.0, mul.0, sub.0)) }
    }
    #[inline(always)]
    fn neg_mul_add(self, mul: Self, add: Self) -> Self {
        unsafe { Self(_mm256_fnmadd_ps(self.0, mul.0, add.0)) }
    }
    #[inline(always)]
    fn neg_mul_sub(self, mul: Self, sub: Self) -> Self {
        unsafe { Self(_mm256_fnmsub_ps(self.0, mul.0, sub.0)) }
    }

    trait_impl_comp!(
        Self::mask_from_cmp,
        _mm256_cmp_ps,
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
        unsafe { Self(_mm256_set1_ps(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm256_setzero_ps()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe { Self(_mm256_setr_ps(value, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)) }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe { Self(_mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)) }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe { Self(_mm256_setr_ps(7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0)) }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_max_ps(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_min_ps(self.0, rhs.0)) }
    }
    trait_impl_float_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm256_blendv_ps(no.0, self.0, _mm256_castsi256_ps(mask.0))) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm256_movemask_ps(self.0) as u32 as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm256_permutevar8x32_ps(self.0, indices.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe {
            let rhs_mask = _mm256_castsi256_ps(_mm256_cmpgt_epi32(indices.0, _mm256_set1_epi32(7)));
            let lhs = _mm256_permutevar8x32_ps(self.0, indices.0);
            let rhs = _mm256_permutevar8x32_ps(rhs.0, indices.0);
            Self(_mm256_blendv_ps(lhs, rhs, rhs_mask))
        }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
            Self(_mm256_permutevar8x32_ps(self.0, idx))
        }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_left!(_mm256_set_epi32, OFFSET, 8);
            Self(_mm256_permutevar8x32_ps(self.0, idx))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_right!(_mm256_set_epi32, OFFSET, 8);
            Self(_mm256_permutevar8x32_ps(self.0, idx))
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let lo = _mm256_unpacklo_ps(self.0, rhs.0);
            let hi = _mm256_unpackhi_ps(self.0, rhs.0);
            (
                Self(_mm256_permute2f128_ps::<0x20>(lo, hi)),
                Self(_mm256_permute2f128_ps::<0x31>(lo, hi)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx_even = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
            let idx_odd = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
            let a_even = _mm256_permutevar8x32_ps(self.0, idx_even);
            let b_even = _mm256_permutevar8x32_ps(rhs.0, idx_even);
            let a_odd = _mm256_permutevar8x32_ps(self.0, idx_odd);
            let b_odd = _mm256_permutevar8x32_ps(rhs.0, idx_odd);
            (
                Self(_mm256_permute2f128_ps::<0x20>(a_even, b_even)),
                Self(_mm256_permute2f128_ps::<0x20>(a_odd, b_odd)),
            )
        }
    }
}

impl_arith!(
    float,
    Float32x8,
    _mm256_add_ps,
    _mm256_sub_ps,
    _mm256_mul_ps
);

impl FloatSimdTrait for Float32x8 {
    #[inline(always)]
    fn is_either_nan(self, rhs: Self) -> Self::Mask {
        Self::mask_from_cmp(unsafe { _mm256_cmp_ps::<_CMP_UNORD_Q>(self.0, rhs.0) })
    }

    #[inline(always)]
    fn is_finite(self) -> Self::Mask {
        Mask8::from_fn(
            #[inline(always)]
            |i| self[i].is_finite(),
        )
    }
    #[inline(always)]
    fn is_infinity(self) -> Self::Mask {
        Mask8::from_fn(
            #[inline(always)]
            |i| self[i].is_infinite(),
        )
    }
    #[inline(always)]
    fn is_normal(self) -> Self::Mask {
        Mask8::from_fn(
            #[inline(always)]
            |i| self[i].is_normal(),
        )
    }
    #[inline(always)]
    fn is_subnormal(self) -> Self::Mask {
        Mask8::from_fn(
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
        self.transmute_uint()
            .simd_eq(Self::UintSimd::splat(i32::MIN as u32))
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Self(_mm256_sqrt_ps(self.0)) }
    }

    trait_impl_float_round!(_mm256_round_ps);
    trait_impl_round_int_native!(f32, i32, Int32x8, _mm256_cvttps_epi32);
}

impl core::ops::Div for Float32x8 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_div_ps(self.0, rhs.0)) }
    }
}

impl_for_simd_common!(Float32x8);
impl_for_simd_float!(Float32x8);
