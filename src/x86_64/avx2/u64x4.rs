use core::arch::x86_64::*;

use super::super::I32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, MaskTrait,
    x86_64::macros::{avx2_i64_shuffle_indices, impl_arith, impl_bitop, impl_x86_narrow_256},
};

impl_x86_narrow_256!(Uint64x4, Uint32x8, i64_i32, unsigned);

impl FloatTransmutableSimdTrait for Uint64x4 {
    type FloatSimd = Float64x4;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { Float64x4(_mm256_castsi256_pd(self.0)) }
    }
}

impl CommonSimdTrait for Uint64x4 {
    type Scalar = u64;
    type Mask = Mask4;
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

    crate::x86_64::macros::trait_impl_mask_load_store_avx2!(
        _mm256_maskload_epi64,
        _mm256_maskstore_epi64,
        *const i64,
        *mut i64
    );
    crate::x86_64::macros::trait_impl_gather_avx2!(epi64);

    #[inline(always)]
    fn simd_lt(self, rhs: Self) -> Self::Mask {
        unsafe {
            let sign = _mm256_set1_epi64x(i64::MIN);
            let l = _mm256_xor_si256(self.0, sign);
            let r = _mm256_xor_si256(rhs.0, sign);
            Mask4(_mm256_cmpgt_epi64(r, l))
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
        Mask4(unsafe { _mm256_cmpeq_epi64(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ne(self, rhs: Self) -> Self::Mask {
        !self.simd_eq(rhs)
    }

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
        unsafe { _mm256_movemask_pd(_mm256_castsi256_pd(self.0)) as u32 as usize }
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe {
            Self(_mm256_permutevar8x32_epi32(
                self.0,
                avx2_i64_shuffle_indices!(indices.0),
            ))
        }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe {
            let rhs_mask = _mm256_cmpgt_epi64(indices.0, _mm256_set1_epi64x(3));
            let indices32 = avx2_i64_shuffle_indices!(indices.0);
            let lhs = _mm256_permutevar8x32_epi32(self.0, indices32);
            let rhs = _mm256_permutevar8x32_epi32(rhs.0, indices32);
            Self(_mm256_or_si256(
                _mm256_and_si256(rhs_mask, rhs),
                _mm256_andnot_si256(rhs_mask, lhs),
            ))
        }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe { Self(_mm256_permute4x64_epi64::<0b0001_1011>(self.0)) }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        match OFFSET {
            0 => self,
            1 => unsafe { Self(_mm256_permute4x64_epi64::<0b0011_1001>(self.0)) },
            2 => unsafe { Self(_mm256_permute4x64_epi64::<0b0100_1110>(self.0)) },
            3 => unsafe { Self(_mm256_permute4x64_epi64::<0b1001_0011>(self.0)) },
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        match OFFSET {
            0 => self,
            1 => unsafe { Self(_mm256_permute4x64_epi64::<0b1001_0011>(self.0)) },
            2 => unsafe { Self(_mm256_permute4x64_epi64::<0b0100_1110>(self.0)) },
            3 => unsafe { Self(_mm256_permute4x64_epi64::<0b0011_1001>(self.0)) },
            _ => unreachable!(),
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
            let a_even = _mm256_permute4x64_epi64::<0x88>(self.0);
            let b_even = _mm256_permute4x64_epi64::<0x88>(rhs.0);
            let a_odd = _mm256_permute4x64_epi64::<0xDD>(self.0);
            let b_odd = _mm256_permute4x64_epi64::<0xDD>(rhs.0);
            (
                Self(_mm256_permute2x128_si256::<0x20>(a_even, b_even)),
                Self(_mm256_permute2x128_si256::<0x20>(a_odd, b_odd)),
            )
        }
    }
}

impl_arith!(Uint64x4, _mm256_add_epi64, _mm256_sub_epi64);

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
