use core::arch::x86_64::*;

use super::super::I32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, WidenableSimdTrait,
    x86_64::macros::{impl_arith, impl_bitop, impl_x86_narrow_256},
};

impl WidenableSimdTrait for Int32x8 {
    type WidenedSimd = Int64x4;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Int64x4(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Int64x4(_mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(self.0))) }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let even = _mm256_mul_epi32(self.0, rhs.0);
            let odd = _mm256_mul_epi32(_mm256_srli_epi64(self.0, 32), _mm256_srli_epi64(rhs.0, 32));
            Int64x4(_mm256_add_epi64(even, odd))
        }
    }
}

impl_x86_narrow_256!(Int32x8, Int16x16, i32_i16, _mm256_packs_epi32);

impl FloatTransmutableSimdTrait for Int32x8 {
    type FloatSimd = Float32x8;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { Float32x8(_mm256_castsi256_ps(self.0)) }
    }
}

impl CommonSimdTrait for Int32x8 {
    type Scalar = i32;
    type Mask = Mask8;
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

    crate::x86_64::macros::trait_impl_mask_load_store_avx2!(
        _mm256_maskload_epi32,
        _mm256_maskstore_epi32,
        *const i32,
        *mut i32
    );
    crate::x86_64::macros::trait_impl_gather_avx2!(epi32);

    #[inline(always)]
    fn simd_lt(self, rhs: Self) -> Self::Mask {
        rhs.simd_gt(self)
    }
    #[inline(always)]
    fn simd_le(self, rhs: Self) -> Self::Mask {
        !self.simd_gt(rhs)
    }
    #[inline(always)]
    fn simd_gt(self, rhs: Self) -> Self::Mask {
        Mask8(unsafe { _mm256_cmpgt_epi32(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ge(self, rhs: Self) -> Self::Mask {
        !self.simd_lt(rhs)
    }
    #[inline(always)]
    fn simd_eq(self, rhs: Self) -> Self::Mask {
        Mask8(unsafe { _mm256_cmpeq_epi32(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ne(self, rhs: Self) -> Self::Mask {
        !self.simd_eq(rhs)
    }

    trait_impl_sint_sign!();
    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(_mm256_abs_epi32(self.0)) }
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
        unsafe {
            Self(_mm256_or_si256(
                _mm256_and_si256(mask.0, self.0),
                _mm256_andnot_si256(mask.0, no.0),
            ))
        }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm256_movemask_ps(_mm256_castsi256_ps(self.0)) as u32 as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm256_permutevar8x32_epi32(self.0, indices.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe {
            let rhs_mask = _mm256_cmpgt_epi32(indices.0, _mm256_set1_epi32(7));
            let lhs = _mm256_permutevar8x32_epi32(self.0, indices.0);
            let rhs = _mm256_permutevar8x32_epi32(rhs.0, indices.0);
            Self(_mm256_or_si256(
                _mm256_and_si256(rhs_mask, rhs),
                _mm256_andnot_si256(rhs_mask, lhs),
            ))
        }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
            Self(_mm256_permutevar8x32_epi32(self.0, idx))
        }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = _mm256_setr_epi32(
                (OFFSET % 8) as i32,
                ((OFFSET + 1) % 8) as i32,
                ((OFFSET + 2) % 8) as i32,
                ((OFFSET + 3) % 8) as i32,
                ((OFFSET + 4) % 8) as i32,
                ((OFFSET + 5) % 8) as i32,
                ((OFFSET + 6) % 8) as i32,
                ((OFFSET + 7) % 8) as i32,
            );
            Self(_mm256_permutevar8x32_epi32(self.0, idx))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = _mm256_setr_epi32(
                ((8 - OFFSET) % 8) as i32,
                ((9 - OFFSET) % 8) as i32,
                ((10 - OFFSET) % 8) as i32,
                ((11 - OFFSET) % 8) as i32,
                ((12 - OFFSET) % 8) as i32,
                ((13 - OFFSET) % 8) as i32,
                ((14 - OFFSET) % 8) as i32,
                ((15 - OFFSET) % 8) as i32,
            );
            Self(_mm256_permutevar8x32_epi32(self.0, idx))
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
            let idx_even = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
            let idx_odd = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
            let a_even = _mm256_permutevar8x32_epi32(self.0, idx_even);
            let b_even = _mm256_permutevar8x32_epi32(rhs.0, idx_even);
            let a_odd = _mm256_permutevar8x32_epi32(self.0, idx_odd);
            let b_odd = _mm256_permutevar8x32_epi32(rhs.0, idx_odd);
            (
                Self(_mm256_permute2x128_si256::<0x20>(a_even, b_even)),
                Self(_mm256_permute2x128_si256::<0x20>(a_odd, b_odd)),
            )
        }
    }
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
