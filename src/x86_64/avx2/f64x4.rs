use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, FloatSimdTrait, MaskTrait, NarrowableSimdTrait,
    x86_64::macros::{
        avx2_i64_shuffle_indices, impl_arith, trait_impl_comp, trait_impl_float_round,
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

impl Float64x4 {
    #[inline(always)]
    fn mask_from_cmp(v: __m256d) -> Mask4 {
        unsafe { Mask4(_mm256_castpd_si256(v)) }
    }
}

impl CommonSimdTrait for Float64x4 {
    type Scalar = f64;
    type Mask = Mask4;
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

    crate::x86_64::macros::trait_impl_mask_load_store_avx2!(
        _mm256_maskload_pd,
        _mm256_maskstore_pd,
        *const f64,
        *mut f64
    );
    crate::x86_64::macros::trait_impl_gather_avx2!(pd);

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
        Self::mask_from_cmp,
        _mm256_cmp_pd,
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
        unsafe { Self(_mm256_blendv_pd(no.0, self.0, _mm256_castsi256_pd(mask.0))) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm256_movemask_pd(self.0) as u32 as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe {
            Self(_mm256_castsi256_pd(_mm256_permutevar8x32_epi32(
                _mm256_castpd_si256(self.0),
                avx2_i64_shuffle_indices!(indices.0),
            )))
        }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe {
            let rhs_mask =
                _mm256_castsi256_pd(_mm256_cmpgt_epi64(indices.0, _mm256_set1_epi64x(3)));
            let indices32 = avx2_i64_shuffle_indices!(indices.0);
            let lhs = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(
                _mm256_castpd_si256(self.0),
                indices32,
            ));
            let rhs = _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(
                _mm256_castpd_si256(rhs.0),
                indices32,
            ));
            Self(_mm256_blendv_pd(lhs, rhs, rhs_mask))
        }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe { Self(_mm256_permute4x64_pd::<0b0001_1011>(self.0)) }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        match OFFSET {
            0 => self,
            1 => unsafe { Self(_mm256_permute4x64_pd::<0b0011_1001>(self.0)) },
            2 => unsafe { Self(_mm256_permute4x64_pd::<0b0100_1110>(self.0)) },
            3 => unsafe { Self(_mm256_permute4x64_pd::<0b1001_0011>(self.0)) },
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        match OFFSET {
            0 => self,
            1 => unsafe { Self(_mm256_permute4x64_pd::<0b1001_0011>(self.0)) },
            2 => unsafe { Self(_mm256_permute4x64_pd::<0b0100_1110>(self.0)) },
            3 => unsafe { Self(_mm256_permute4x64_pd::<0b0011_1001>(self.0)) },
            _ => unreachable!(),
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
            let a_even = _mm256_permute4x64_pd::<0x88>(self.0);
            let b_even = _mm256_permute4x64_pd::<0x88>(rhs.0);
            let a_odd = _mm256_permute4x64_pd::<0xDD>(self.0);
            let b_odd = _mm256_permute4x64_pd::<0xDD>(rhs.0);
            (
                Self(_mm256_permute2f128_pd::<0x20>(a_even, b_even)),
                Self(_mm256_permute2f128_pd::<0x20>(a_odd, b_odd)),
            )
        }
    }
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
        Self::mask_from_cmp(unsafe { _mm256_cmp_pd::<_CMP_UNORD_Q>(self.0, rhs.0) })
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
        self.transmute_uint()
            .simd_eq(Self::UintSimd::splat(i64::MIN as u64))
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        unsafe { Self(_mm256_sqrt_pd(self.0)) }
    }

    trait_impl_float_round!(_mm256_round_pd);
    trait_impl_round_int!(f64, i64);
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
