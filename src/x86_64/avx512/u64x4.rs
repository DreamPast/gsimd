use core::{
    arch::x86_64::*,
    ops::{BitAnd, BitOr},
};

use super::super::I32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, MaskTrait,
    mask::bit_mask::BitMask4,
    x86_64::macros::{
        call_for_rotate_left, call_for_rotate_right, impl_arith, impl_bitop,
        impl_x86_narrow_avx512_256, trait_impl_comp,
    },
};

impl_x86_narrow_avx512_256!(
    Uint64x4,
    Uint32x8,
    _mm256_cvtepi64_epi32,
    unsigned,
    u32::MAX as u64
);

impl FloatTransmutableSimdTrait for Uint64x4 {
    type FloatSimd = Float64x4;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { Float64x4(_mm256_castsi256_pd(self.0)) }
    }
}

impl CommonSimdTrait for Uint64x4 {
    type Scalar = u64;
    type Mask = BitMask4;
    type FixedArray = [u64; 4];

    type IntSimd = Int64x4;
    type UintSimd = Self;
    #[inline(always)]
    fn transmute_int(self) -> Int64x4 {
        Int64x4(self.0)
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint64x4 {
        self
    }

    trait_impl_comp!(
        BitMask4,
        _mm256_cmp_epu64_mask,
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
        unsafe { Self(_mm256_set1_epi64x(value as i64)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm256_setzero_si256()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        Self(Int64x4::scalar_other_zero(value as i64).0)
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
        unsafe { Self(_mm256_max_epu64(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_min_epu64(self.0, rhs.0)) }
    }
    trait_impl_int_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe { Self(_mm256_mask_blend_epi64(mask.0, no.0, self.0)) }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm256_movepi64_mask(self.0) as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { Self(_mm256_permutexvar_epi64(indices.0, self.0)) }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe { Self(_mm256_permutex2var_epi64(indices.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let indices = _mm256_set_epi64x(0, 1, 2, 3);
            Self(_mm256_permutexvar_epi64(indices, self.0))
        }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_left!(_mm256_set_epi64x, OFFSET, 4);
            Self(_mm256_permutexvar_epi64(idx, self.0))
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        unsafe {
            let idx = call_for_rotate_right!(_mm256_set_epi64x, OFFSET, 4);
            Self(_mm256_permutexvar_epi64(idx, self.0))
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let lo = _mm256_unpacklo_epi64(self.0, rhs.0);
            let hi = _mm256_unpackhi_epi64(self.0, rhs.0);
            (
                Self(_mm256_permute2x128_si256::<0x20>(lo, hi)),
                Self(_mm256_permute2x128_si256::<0x31>(lo, hi)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let idx1 = _mm256_set_epi64x(6, 4, 2, 0);
            let idx2 = _mm256_set_epi64x(7, 5, 3, 1);
            (
                Self(_mm256_permutex2var_epi64(self.0, idx1, rhs.0)),
                Self(_mm256_permutex2var_epi64(self.0, idx2, rhs.0)),
            )
        }
    }

    #[inline(always)]
    fn mask_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_add_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_sub_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_mul(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_mullo_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn maskz_add(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_add_epi64(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_sub_epi64(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_mul(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_mullo_epi64(mask.0, self.0, rhs.0)) }
    }
    crate::x86_64::macros::trait_impl_compress_expand_avx512!(epi64, 256);
}

impl_arith!(
    Uint64x4,
    _mm256_add_epi64,
    _mm256_sub_epi64,
    _mm256_mullo_epi64
);

impl IntSimdTrait for Uint64x4 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe { Self(crate::x86_64::macros::mulhi_epu64_256(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm256_andnot_si256(self.0, rhs.0)) }
    }

    #[inline(always)]
    fn mask_and(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_and_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_or(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_or_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_xor(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_xor_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn mask_not(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe {
            Self(_mm256_mask_xor_epi64(
                alter.0,
                mask.0,
                self.0,
                _mm256_set1_epi64x(-1),
            ))
        }
    }
    #[inline(always)]
    fn mask_not_then_and(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_andnot_epi64(alter.0, mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn maskz_and(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_and_epi64(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_or(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_or_epi64(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_xor(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_xor_epi64(mask.0, self.0, rhs.0)) }
    }
    #[inline(always)]
    fn maskz_not(self, mask: Self::Mask) -> Self {
        unsafe {
            Self(_mm256_maskz_xor_epi64(
                mask.0,
                self.0,
                _mm256_set1_epi64x(-1),
            ))
        }
    }
    #[inline(always)]
    fn maskz_not_then_and(self, mask: Self::Mask, rhs: Self) -> Self {
        unsafe { Self(_mm256_maskz_andnot_epi64(mask.0, self.0, rhs.0)) }
    }

    #[inline(always)]
    fn reduce_and(self) -> Self::Scalar {
        self.fold_left(!0u64, <u64 as BitAnd>::bitand)
    }
    #[inline(always)]
    fn reduce_or(self) -> Self::Scalar {
        self.fold_left(0u64, <u64 as BitOr>::bitor)
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        crate::generic::fallback::uint_saturating_add(self, rhs)
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        crate::generic::fallback::uint_saturating_sub(self, rhs)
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
    fn rol(self, count: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi64x(63));
            let neg_count = _mm256_sub_epi64(_mm256_set1_epi64x(64), count);
            Self(_mm256_or_si256(
                _mm256_sllv_epi64(self.0, count),
                _mm256_srlv_epi64(self.0, neg_count),
            ))
        }
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi64x(63));
            let neg_count = _mm256_sub_epi64(_mm256_set1_epi64x(64), count);
            Self(_mm256_or_si256(
                _mm256_srlv_epi64(self.0, count),
                _mm256_sllv_epi64(self.0, neg_count),
            ))
        }
    }

    #[inline(always)]
    fn mask_shl(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi64x(63));
            Self(_mm256_mask_sllv_epi64(alter.0, mask.0, self.0, count))
        }
    }
    #[inline(always)]
    fn mask_shr(self, mask: Self::Mask, count: Self, alter: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi64x(63));
            Self(_mm256_mask_srlv_epi64(alter.0, mask.0, self.0, count))
        }
    }

    #[inline(always)]
    fn maskz_shl(self, mask: Self::Mask, count: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi64x(63));
            Self(_mm256_maskz_sllv_epi64(mask.0, self.0, count))
        }
    }
    #[inline(always)]
    fn maskz_shr(self, mask: Self::Mask, count: Self) -> Self {
        unsafe {
            let count = _mm256_and_si256(count.0, _mm256_set1_epi64x(63));
            Self(_mm256_maskz_srlv_epi64(mask.0, self.0, count))
        }
    }

    #[inline(always)]
    fn popcount(self) -> Self {
        unsafe { Self(_mm256_popcnt_epi64(self.0)) }
    }
    #[inline(always)]
    fn mask_popcount(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_popcnt_epi64(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_popcount(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm256_maskz_popcnt_epi64(mask.0, self.0)) }
    }

    #[inline(always)]
    fn clz(self) -> Self {
        unsafe { Self(_mm256_lzcnt_epi64(self.0)) }
    }
    #[inline(always)]
    fn mask_clz(self, mask: Self::Mask, alter: Self) -> Self {
        unsafe { Self(_mm256_mask_lzcnt_epi64(alter.0, mask.0, self.0)) }
    }
    #[inline(always)]
    fn maskz_clz(self, mask: Self::Mask) -> Self {
        unsafe { Self(_mm256_maskz_lzcnt_epi64(mask.0, self.0)) }
    }
}

impl_bitop!(
    Uint64x4,
    256,
    _mm256_and_si256,
    _mm256_set1_epi64x,
    63,
    _mm256_sllv_epi64,
    _mm256_srlv_epi64
);

impl I32ShiftConstSimdTrait for Uint64x4 {
    #[inline(always)]
    fn shl_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm256_slli_epi64::<COUNT>(self.0)) }
    }
    #[inline(always)]
    fn shr_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm256_srli_epi64::<COUNT>(self.0)) }
    }
}

impl_for_simd_common!(Uint64x4);
impl_for_simd_int!(Uint64x4);
