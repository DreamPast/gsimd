use core::arch::wasm32::*;

use super::*;
use crate::wasm32::simd128::macros::impl_wasm_sint;
use crate::{CommonSimdTrait, IntSimdTrait, WidenableSimdTrait};

impl WidenableSimdTrait for Int8x16 {
    type WidenedSimd = Int16x8;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Int16x8(i16x8_extend_low_i8x16(self.0))
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Int16x8(i16x8_extend_high_i8x16(self.0))
    }
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        Int16x8(i16x8_extmul_low_i8x16(self.0, rhs.0))
    }
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        Int16x8(i16x8_extmul_high_i8x16(self.0, rhs.0))
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        let lo = i16x8_extmul_low_i8x16(self.0, rhs.0);
        let hi = i16x8_extmul_high_i8x16(self.0, rhs.0);
        let lo_sum = i16x8_add(
            lo,
            i8x16_shuffle::<2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13>(lo, lo),
        );
        let hi_sum = i16x8_add(
            hi,
            i8x16_shuffle::<2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13>(hi, hi),
        );
        Int16x8(i8x16_shuffle::<
            0,
            1,
            4,
            5,
            8,
            9,
            12,
            13,
            16,
            17,
            20,
            21,
            24,
            25,
            28,
            29,
        >(lo_sum, hi_sum))
    }
}

#[inline(always)]
fn i8x16_mul_wrapping(a: v128, b: v128) -> v128 {
    crate::wasm32::simd128::macros::wasm_trunc_narrow!(
        i16_i8,
        i16x8_extmul_low_i8x16(a, b),
        i16x8_extmul_high_i8x16(a, b)
    )
}

#[inline(always)]
fn i8x16_mulhi(a: v128, b: v128) -> v128 {
    i8x16_narrow_i16x8(
        i16x8_shr(i16x8_extmul_low_i8x16(a, b), 8),
        i16x8_shr(i16x8_extmul_high_i8x16(a, b), 8),
    )
}

impl_wasm_sint!(
    Int8x16,
    i8,
    16,
    super::mask::Mask16,
    Int8x16,
    Uint8x16,
    [i8x16_splat, i8x16_bitmask, i8x16_shuffle],
    [i8x16_add, i8x16_sub, i8x16_mul_wrapping, i8x16_mulhi],
    [i8x16_lt, i8x16_le, i8x16_gt, i8x16_ge, i8x16_eq, i8x16_ne],
    i8x16_abs
);
