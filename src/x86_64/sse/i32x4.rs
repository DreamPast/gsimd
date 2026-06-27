use core::arch::x86_64::*;

use super::super::I32ShiftConstSimdTrait;
use super::*;
use crate::{
    CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, WidenableSimdTrait,
    x86_64::macros::{
        impl_arith, impl_bitop, impl_x86_narrow_128, trait_impl_shuffle_between_sse_i32,
        trait_impl_shuffle_sse_i32,
    },
};

impl WidenableSimdTrait for Int32x4 {
    type WidenedSimd = Int64x2;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Int64x2(_mm_cvtepi32_epi64(self.0)) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Int64x2(_mm_cvtepi32_epi64(_mm_srli_si128(self.0, 8))) }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let even = _mm_mul_epi32(self.0, rhs.0);
            let odd = _mm_mul_epi32(_mm_srli_epi64(self.0, 32), _mm_srli_epi64(rhs.0, 32));
            Int64x2(_mm_add_epi64(even, odd))
        }
    }
}

impl_x86_narrow_128!(Int32x4, Int16x8, i32_i16, _mm_packs_epi32);

impl FloatTransmutableSimdTrait for Int32x4 {
    type FloatSimd = Float32x4;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { Float32x4(_mm_castsi128_ps(self.0)) }
    }
}

impl CommonSimdTrait for Int32x4 {
    type Scalar = i32;
    type Mask = Mask4;
    type FixedArray = [i32; 4];

    type IntSimd = Self;
    type UintSimd = Uint32x4;
    #[inline(always)]
    fn transmute_int(self) -> Int32x4 {
        self
    }
    #[inline(always)]
    fn transmute_uint(self) -> Uint32x4 {
        Uint32x4(self.0)
    }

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
        Mask4(unsafe { _mm_cmpgt_epi32(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ge(self, rhs: Self) -> Self::Mask {
        !self.simd_lt(rhs)
    }
    #[inline(always)]
    fn simd_eq(self, rhs: Self) -> Self::Mask {
        Mask4(unsafe { _mm_cmpeq_epi32(self.0, rhs.0) })
    }
    #[inline(always)]
    fn simd_ne(self, rhs: Self) -> Self::Mask {
        !self.simd_eq(rhs)
    }

    trait_impl_sint_sign!();
    #[inline(always)]
    fn abs(self) -> Self {
        unsafe { Self(_mm_abs_epi32(self.0)) }
    }

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        unsafe { Self(_mm_set1_epi32(value)) }
    }
    #[inline(always)]
    fn zero() -> Self {
        unsafe { Self(_mm_setzero_si128()) }
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        unsafe { Self(_mm_setr_epi32(value, 0, 0, 0)) }
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe { Self(_mm_setr_epi32(0, 1, 2, 3)) }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe { Self(_mm_setr_epi32(3, 2, 1, 0)) }
    }

    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        unsafe { Self(_mm_max_epi32(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        unsafe { Self(_mm_min_epi32(self.0, rhs.0)) }
    }
    trait_impl_int_minmax!();

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        unsafe {
            Self(_mm_or_si128(
                _mm_and_si128(mask.0, self.0),
                _mm_andnot_si128(mask.0, no.0),
            ))
        }
    }

    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        unsafe { _mm_movemask_ps(_mm_castsi128_ps(self.0)) as u32 as usize }
    }

    trait_impl_shuffle_sse_i32!();
    trait_impl_shuffle_between_sse_i32!();
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe { Self(_mm_shuffle_epi32::<0b00011011>(self.0)) }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        match OFFSET {
            0 => self,
            1 => unsafe { Self(_mm_shuffle_epi32::<0b00111001>(self.0)) },
            2 => unsafe { Self(_mm_shuffle_epi32::<0b01001110>(self.0)) },
            3 => unsafe { Self(_mm_shuffle_epi32::<0b10010011>(self.0)) },
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        assert!(OFFSET < Self::LANES);
        match OFFSET {
            0 => self,
            1 => unsafe { Self(_mm_shuffle_epi32::<0b10010011>(self.0)) },
            2 => unsafe { Self(_mm_shuffle_epi32::<0b01001110>(self.0)) },
            3 => unsafe { Self(_mm_shuffle_epi32::<0b00111001>(self.0)) },
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            (
                Self(_mm_unpacklo_epi32(self.0, rhs.0)),
                Self(_mm_unpackhi_epi32(self.0, rhs.0)),
            )
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        unsafe {
            let lhs_even = _mm_shuffle_epi32::<0b0000_1000>(self.0);
            let rhs_even = _mm_shuffle_epi32::<0b0000_1000>(rhs.0);
            let lhs_odd = _mm_shuffle_epi32::<0b0000_1101>(self.0);
            let rhs_odd = _mm_shuffle_epi32::<0b0000_1101>(rhs.0);
            (
                Self(_mm_unpacklo_epi64(lhs_even, rhs_even)),
                Self(_mm_unpacklo_epi64(lhs_odd, rhs_odd)),
            )
        }
    }
}

impl_arith!(Int32x4, _mm_add_epi32, _mm_sub_epi32, _mm_mullo_epi32);

impl IntSimdTrait for Int32x4 {
    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        unsafe {
            let even = _mm_srli_epi64::<32>(_mm_mul_epi32(self.0, rhs.0));
            let odd = _mm_srli_epi64::<32>(_mm_mul_epi32(
                _mm_srli_si128::<4>(self.0),
                _mm_srli_si128::<4>(rhs.0),
            ));
            let lo = _mm_unpacklo_epi32(even, odd);
            let hi = _mm_unpackhi_epi32(even, odd);
            Self(_mm_unpacklo_epi64(lo, hi))
        }
    }

    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        unsafe { Self(_mm_andnot_si128(self.0, rhs.0)) }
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
            let abs = _mm_abs_epi32(self.0);
            let min = _mm_cmpeq_epi32(self.0, _mm_set1_epi32(i32::MIN));
            Self(_mm_add_epi32(abs, min))
        }
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        unsafe {
            let neg = _mm_sub_epi32(_mm_setzero_si128(), self.0);
            let min = _mm_cmpeq_epi32(self.0, _mm_set1_epi32(i32::MIN));
            Self(_mm_add_epi32(neg, min))
        }
    }

    #[inline(always)]
    fn rol(self, count: Self) -> Self {
        self.zip_map(
            count,
            #[inline(always)]
            |x, y| x.rotate_left(y as u32),
        )
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        self.zip_map(
            count,
            #[inline(always)]
            |x, y| x.rotate_right(y as u32),
        )
    }
}

impl_bitop!(Int32x4, 128);

impl I32ShiftConstSimdTrait for Int32x4 {
    #[inline(always)]
    fn shl_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm_slli_epi32::<COUNT>(self.0)) }
    }
    #[inline(always)]
    fn shr_same_const<const COUNT: i32>(self) -> Self {
        unsafe { Self(_mm_srai_epi32::<COUNT>(self.0)) }
    }
}

impl_for_simd_common!(Int32x4);
impl_for_simd_int!(Int32x4);
