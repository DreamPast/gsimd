use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, IntSimdTrait, MaskTrait, NarrowableSimdTrait, WidenableSimdTrait,
    mask::bit_mask::BitMask64,
    x86_64::macros::{
        call_for_rotate_left, call_for_rotate_right, impl_arith, impl_bitop, trait_impl_comp,
    },
};

impl WidenableSimdTrait for Uint8x64 {
    type WidenedSimd = Uint16x32;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Uint16x32(unsafe { _mm512_cvtepu8_epi16(_mm512_castsi512_si256(self.0)) })
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Uint16x32(unsafe { _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(self.0, 1)) })
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let lo = _mm512_mullo_epi16(
                _mm512_cvtepu8_epi16(_mm512_castsi512_si256(self.0)),
                _mm512_cvtepu8_epi16(_mm512_castsi512_si256(rhs.0)),
            );
            let hi = _mm512_mullo_epi16(
                _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(self.0, 1)),
                _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(rhs.0, 1)),
            );
            Uint16x32(pack_pair_sums_i16x32(lo, hi))
        }
    }
}

#[inline(always)]
unsafe fn pack_pair_sums_i16x32(lo: __m512i, hi: __m512i) -> __m512i {
    unsafe {
        let swap = _mm512_set_epi16(
            30, 31, 28, 29, 26, 27, 24, 25, 22, 23, 20, 21, 18, 19, 16, 17, 14, 15, 12, 13, 10, 11,
            8, 9, 6, 7, 4, 5, 2, 3, 0, 1,
        );
        let compact = _mm512_set_epi16(
            30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0, 30, 28, 26, 24, 22, 20, 18,
            16, 14, 12, 10, 8, 6, 4, 2, 0,
        );
        let lo_sum = _mm512_add_epi16(lo, _mm512_permutexvar_epi16(swap, lo));
        let hi_sum = _mm512_add_epi16(hi, _mm512_permutexvar_epi16(swap, hi));
        let lo_pair = _mm512_permutexvar_epi16(compact, lo_sum);
        let hi_pair = _mm512_permutexvar_epi16(compact, hi_sum);
        _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_castsi512_si256(lo_pair)),
            _mm512_castsi512_si256(hi_pair),
        )
    }
}

impl CommonSimdTrait for Uint8x64 {
    type Scalar = u8;
    type Mask = BitMask64;
    type FixedArray = [u8; 64];

    type IntSimd = Int8x64;
    type UintSimd = Self;
    #[inline(always)]
    fn transmute_int(self) -> Int8x64 {
        Int8x64(self.0)
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint8x64 {
        self
    }

    crate::x86_64::macros::trait_impl_mask_load_storeu_avx512!(
        _mm512_mask_loadu_epi8,
        _mm512_mask_storeu_epi8,
        _mm512_setzero_si512,
        *const i8,
        *mut i8
    );

    trait_impl_comp!(
        BitMask64,
        _mm512_cmp_epu8_mask,
        _MM_CMPINT_LT,
        _MM_CMPINT_LE,
        _MM_CMPINT_NLE,
        _MM_CMPINT_NLT,
        _MM_CMPINT_EQ,
        _MM_CMPINT_NE,
    );

    trait_impl_uint_sign!();

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm512_set1_epi8(value as i8)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm512_setzero_si512()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        Self(Int8x64::scalar_other_zero(value as i8).0)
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
        unsafe { Self(_mm512_max_epu8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_min_epu8(self.0, rhs.0)) }
    }
    trait_impl_int_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm512_mask_blend_epi8(mask.0, no.0, self.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm512_movepi8_mask(self.0) as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm512_permutexvar_epi8(indices.0, self.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe { Self(_mm512_permutex2var_epi8(indices.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        self.shuffle(Self::iota_reverse().transmute_int())
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_left!(_mm512_set_epi8, OFFSET, 64);
            Self(_mm512_permutexvar_epi8(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_right!(_mm512_set_epi8, OFFSET, 64);
            Self(_mm512_permutexvar_epi8(idx, self.0))
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm512_set_epi8(
                95, 31, 94, 30, 93, 29, 92, 28, 91, 27, 90, 26, 89, 25, 88, 24, 87, 23, 86, 22, 85,
                21, 84, 20, 83, 19, 82, 18, 81, 17, 80, 16, 79, 15, 78, 14, 77, 13, 76, 12, 75, 11,
                74, 10, 73, 9, 72, 8, 71, 7, 70, 6, 69, 5, 68, 4, 67, 3, 66, 2, 65, 1, 64, 0,
            );
            let idx2 = _mm512_set_epi8(
                127, 63, 126, 62, 125, 61, 124, 60, 123, 59, 122, 58, 121, 57, 120, 56, 119, 55,
                118, 54, 117, 53, 116, 52, 115, 51, 114, 50, 113, 49, 112, 48, 111, 47, 110, 46,
                109, 45, 108, 44, 107, 43, 106, 42, 105, 41, 104, 40, 103, 39, 102, 38, 101, 37,
                100, 36, 99, 35, 98, 34, 97, 33, 96, 32,
            );
            (
                Self(_mm512_permutex2var_epi8(self.0, idx1, rhs.0)),
                Self(_mm512_permutex2var_epi8(self.0, idx2, rhs.0)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        let (lo, hi) = Int8x64(self.0).deinterleave(Int8x64(rhs.0));
        (Self(lo.0), Self(hi.0))
    }

    #[inline(always)]
    fn mask_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_add_epi8(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_sub_epi8(alter.0, mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn maskz_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_add_epi8(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_sub_epi8(mask.0, self.0, rhs.0)) }
    }
}

impl_arith!(Uint8x64, _mm512_add_epi8, _mm512_sub_epi8);

impl IntSimdTrait for Uint8x64 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe {
            let lo = Uint16x32(_mm512_srli_epi16::<8>(_mm512_mullo_epi16(
                _mm512_cvtepu8_epi16(_mm512_castsi512_si256(self.0)),
                _mm512_cvtepu8_epi16(_mm512_castsi512_si256(rhs.0)),
            )));
            let hi = Uint16x32(_mm512_srli_epi16::<8>(_mm512_mullo_epi16(
                _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(self.0, 1)),
                _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(rhs.0, 1)),
            )));
            lo.narrow_combine(hi)
        }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_andnot_si512(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_adds_epu8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_subs_epu8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_saturating_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_adds_epu8(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_saturating_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_subs_epu8(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_saturating_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_adds_epu8(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_saturating_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_subs_epu8(mask.0, self.0, rhs.0)) }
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
        unsafe { Self(_mm512_avg_epu8(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn rol(self, count: Self) -> Self {
        unsafe {
            Self(crate::x86_64::macros::x86_rol_epi8_via_epi16!(
                512, self.0, count.0
            ))
        }
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        unsafe {
            Self(crate::x86_64::macros::x86_ror_epi8_via_epi16!(
                512, self.0, count.0
            ))
        }
    }

    #[inline(always)]
    fn popcount(self) -> Self {
        unsafe { Self(_mm512_popcnt_epi8(self.0)) }
    }
    #[inline(always)]
    fn mask_popcount(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_popcnt_epi8(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_popcount(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm512_maskz_popcnt_epi8(mask.0, self.0)) }
    }
}

impl_bitop!(Uint8x64, 512);

impl_for_simd_common!(Uint8x64);
impl_for_simd_int!(Uint8x64);
