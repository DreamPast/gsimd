use core::arch::x86_64::*;

use super::*;
use crate::{
    CommonSimdTrait, IntSimdTrait, NarrowableSimdTrait, WidenableSimdTrait,
    mask::bit_mask::BitMask64,
    x86_64::macros::{
        call_for_rotate_left, call_for_rotate_right, impl_arith, impl_bitop, trait_impl_comp,
    },
};

impl WidenableSimdTrait for Int8x64 {
    type WidenedSimd = Int16x32;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Int16x32(unsafe { _mm512_cvtepi8_epi16(_mm512_castsi512_si256(self.0)) })
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Int16x32(unsafe { _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(self.0, 1)) })
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let lo = _mm512_mullo_epi16(
                _mm512_cvtepi8_epi16(_mm512_castsi512_si256(self.0)),
                _mm512_cvtepi8_epi16(_mm512_castsi512_si256(rhs.0)),
            );
            let hi = _mm512_mullo_epi16(
                _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(self.0, 1)),
                _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(rhs.0, 1)),
            );
            Int16x32(pack_pair_sums_i16x32(lo, hi))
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

impl CommonSimdTrait for Int8x64 {
    type Scalar = i8;
    type Mask = BitMask64;
    type FixedArray = [i8; 64];

    type IntSimd = Self;
    type UintSimd = Uint8x64;
    #[inline(always)]
    fn transmute_int(self) -> Int8x64 {
        self
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint8x64 {
        Uint8x64(self.0)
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
        _mm512_cmp_epi8_mask,
        _MM_CMPINT_LT,
        _MM_CMPINT_LE,
        _MM_CMPINT_NLE,
        _MM_CMPINT_NLT,
        _MM_CMPINT_EQ,
        _MM_CMPINT_NE,
    );

    trait_impl_sint_sign!();
    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(_mm512_abs_epi8(self.0)) }
    }
    #[inline(always)]
    fn mask_abs(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_abs_epi8(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_abs(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm512_maskz_abs_epi8(mask.0, self.0)) }
    }

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm512_set1_epi8(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm512_setzero_si512()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe {
            Self(_mm512_set_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, value,
            ))
        }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe {
            Self(_mm512_set_epi8(
                63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43,
                42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22,
                21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
            ))
        }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe {
            Self(_mm512_set_epi8(
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
                44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
            ))
        }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_max_epi8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_min_epi8(self.0, rhs.0)) }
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
        unsafe { Self(_mm512_permutexvar_epi8(Self::iota_reverse().0, self.0)) }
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
        unsafe {
            let idx1 = _mm512_set_epi8(
                126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96, 94,
                92, 90, 88, 86, 84, 82, 80, 78, 76, 74, 72, 70, 68, 66, 64, 62, 60, 58, 56, 54, 52,
                50, 48, 46, 44, 42, 40, 38, 36, 34, 32, 30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10,
                8, 6, 4, 2, 0,
            );
            let idx2 = _mm512_set_epi8(
                127, 125, 123, 121, 119, 117, 115, 113, 111, 109, 107, 105, 103, 101, 99, 97, 95,
                93, 91, 89, 87, 85, 83, 81, 79, 77, 75, 73, 71, 69, 67, 65, 63, 61, 59, 57, 55, 53,
                51, 49, 47, 45, 43, 41, 39, 37, 35, 33, 31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11,
                9, 7, 5, 3, 1,
            );
            (
                Self(_mm512_permutex2var_epi8(self.0, idx1, rhs.0)),
                Self(_mm512_permutex2var_epi8(self.0, idx2, rhs.0)),
            )
        }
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

impl_arith!(Int8x64, _mm512_add_epi8, _mm512_sub_epi8);

impl IntSimdTrait for Int8x64 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe {
            let lo = Int16x32(_mm512_srai_epi16::<8>(_mm512_mullo_epi16(
                _mm512_cvtepi8_epi16(_mm512_castsi512_si256(self.0)),
                _mm512_cvtepi8_epi16(_mm512_castsi512_si256(rhs.0)),
            )));
            let hi = Int16x32(_mm512_srai_epi16::<8>(_mm512_mullo_epi16(
                _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(self.0, 1)),
                _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(rhs.0, 1)),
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
        unsafe { Self(_mm512_adds_epi8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        unsafe { Self(_mm512_subs_epi8(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_saturating_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_adds_epi8(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_saturating_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm512_mask_subs_epi8(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_saturating_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_adds_epi8(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_saturating_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm512_maskz_subs_epi8(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn saturating_abs(self) -> Self {
        unsafe {
            let abs = _mm512_abs_epi8(self.0);
            let min = _mm512_cmpeq_epi8_mask(self.0, _mm512_set1_epi8(i8::MIN));
            Self(_mm512_mask_add_epi8(abs, min, abs, _mm512_set1_epi8(-1)))
        }
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        unsafe { Self(_mm512_subs_epi8(_mm512_setzero_si512(), self.0)) }
    }
    #[inline(always)]
    fn mask_saturating_abs(self, mask: Self::Mask, alter: Self) -> Self {
        self.saturating_abs().blend(mask, alter)
    }
    #[inline(always)]
    fn mask_saturating_neg(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe {
            Self(_mm512_mask_subs_epi8(
                alter.0,
                mask.0,
                _mm512_setzero_si512(),
                self.0,
            ))
        }
    }
    #[inline(always)]
    fn maskz_saturating_abs(self, mask: Self::Mask) -> Self {
        self.saturating_abs().blendz(mask)
    }
    #[inline(always)]
    fn maskz_saturating_neg(self, mask: Self::Mask) -> Self {
        unsafe {
            Self(_mm512_maskz_subs_epi8(
                mask.0,
                _mm512_setzero_si512(),
                self.0,
            ))
        }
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

impl_bitop!(Int8x64, 512);

impl_for_simd_common!(Int8x64);
impl_for_simd_int!(Int8x64);
