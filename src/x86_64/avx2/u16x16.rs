use core::arch::x86_64::*;

use super::super::I32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, IntSimdTrait, MaskTrait, WidenableSimdTrait,
    x86_64::macros::{
        avx2_rotate_left_bytes, compact_odd_bits_to_usize, impl_arith, impl_bitop,
        impl_x86_narrow_256, trait_impl_deinterleave_avx2_i16, trait_impl_rotate_avx2_i16,
        trait_impl_shuffle_avx2_i16, trait_impl_shuffle_between_avx2_i16,
    },
};

impl WidenableSimdTrait for Uint16x16 {
    type WidenedSimd = Uint32x8;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Uint32x8(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Uint32x8(_mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(self.0))) }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let lo = _mm256_mullo_epi32(
                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(self.0)),
                _mm256_cvtepu16_epi32(_mm256_castsi256_si128(rhs.0)),
            );
            let hi = _mm256_mullo_epi32(
                _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(self.0)),
                _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(rhs.0)),
            );
            let idx = _mm256_set_epi32(6, 4, 2, 0, 6, 4, 2, 0);
            let lo_sum = _mm256_add_epi32(lo, _mm256_shuffle_epi32::<0b10110001>(lo));
            let hi_sum = _mm256_add_epi32(hi, _mm256_shuffle_epi32::<0b10110001>(hi));
            let lo_pair = _mm256_permutevar8x32_epi32(lo_sum, idx);
            let hi_pair = _mm256_permutevar8x32_epi32(hi_sum, idx);
            Uint32x8(_mm256_inserti128_si256::<1>(
                lo_pair,
                _mm256_castsi256_si128(hi_pair),
            ))
        }
    }
}

impl_x86_narrow_256!(Uint16x16, Uint8x32, i16_i8, unsigned);

impl CommonSimdTrait for Uint16x16 {
    type Scalar = u16;
    type Mask = Mask16;
    type FixedArray = [u16; 16];

    type IntSimd = Int16x16;
    type UintSimd = Self;
    #[inline(always)]
    fn transmute_int(self) -> Int16x16 {
        Int16x16(self.0)
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint16x16 {
        self
    }

    #[inline(always)]
    fn simd_lt(self, rhs: Self) -> Self::Mask {
        unsafe {
            let sign = _mm256_set1_epi16(i16::MIN);
            let l = _mm256_xor_si256(self.0, sign);
            let r = _mm256_xor_si256(rhs.0, sign);
            Mask16(_mm256_cmpgt_epi16(r, l))
        }
    }
    #[inline(always)]
    fn simd_le(self, rhs: Self) -> Self::Mask {
        self.simd_lt(rhs) | self.simd_eq(rhs)
    }
    #[inline(always)]
    fn simd_gt(self, rhs: Self) -> Self::Mask {
        rhs.simd_lt(self)
    }
    #[inline(always)]
    fn simd_ge(self, rhs: Self) -> Self::Mask {
        rhs.simd_le(self)
    }
    #[inline(always)]
    fn simd_eq(self, rhs: Self) -> Self::Mask {
        Mask16(unsafe { _mm256_cmpeq_epi16(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ne(self, rhs: Self) -> Self::Mask {
        !self.simd_eq(rhs)
    }

    trait_impl_uint_sign!();

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm256_set1_epi16(value as i16)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm256_setzero_si256()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        Self(Int16x16::scalar_other_zero(value as i16).0)
    }
    #[inline(always)]
    fn iota() -> Self {
        Self(Self::IntSimd::iota().0)
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        Self(Self::IntSimd::iota_reverse().0)
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_max_epu16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_min_epu16(self.0, rhs.0)) }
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
        compact_odd_bits_to_usize(unsafe { _mm256_movemask_epi8(self.0) as u32 })
    }

    trait_impl_shuffle_avx2_i16!();
    trait_impl_shuffle_between_avx2_i16!();
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let rev = _mm256_setr_epi8(
                14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9,
                6, 7, 4, 5, 2, 3, 0, 1,
            );
            let shuf = _mm256_shuffle_epi8(self.0, rev);
            Self(_mm256_permute2x128_si256::<0x01>(shuf, shuf))
        }
    }
    trait_impl_rotate_avx2_i16!();
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let lo = _mm256_unpacklo_epi16(self.0, rhs.0);
            let hi = _mm256_unpackhi_epi16(self.0, rhs.0);
            (
                Self(_mm256_permute2x128_si256::<0x20>(lo, hi)),
                Self(_mm256_permute2x128_si256::<0x31>(lo, hi)),
            )
        }
    }
    trait_impl_deinterleave_avx2_i16!();
}

impl_arith!(
    Uint16x16,
    _mm256_add_epi16,
    _mm256_sub_epi16,
    _mm256_mullo_epi16
);

impl IntSimdTrait for Uint16x16 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_mulhi_epu16(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_andnot_si256(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_adds_epu16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_subs_epu16(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_abs(self) -> Self {
        self
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        Self::zero()
    }
    #[inline(always)]
    fn avg_floor(self, rhs: Self) -> Self {
        self.avg_ceil(rhs) - ((self ^ rhs) & Self::one())
    }
    #[inline(always)]
    fn avg_ceil(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_avg_epu16(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn rol(self, count: Self) -> Self {
        unsafe {
            Self(crate::x86_64::macros::x86_rol_epi16_via_epi32!(
                256, self.0, count.0
            ))
        }
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        unsafe {
            Self(crate::x86_64::macros::x86_ror_epi16_via_epi32!(
                256, self.0, count.0
            ))
        }
    }
}

impl_bitop!(Uint16x16, 256);

impl I32ShiftConstSimdTrait for Uint16x16 {
    #[inline(always)]
    fn shl_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm256_slli_epi16::<COUNT>(self.0)) }
    }
    #[inline(always)]
    fn shr_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm256_srli_epi16::<COUNT>(self.0)) }
    }
}

impl_for_simd_common!(Uint16x16);
impl_for_simd_int!(Uint16x16);
