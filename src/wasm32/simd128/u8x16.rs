use core::arch::wasm32::*;

use super::*;
use crate::wasm32::simd128::macros::impl_wasm_uint;
use crate::{CommonSimdTrait, IntSimdTrait, MaskTrait, WidenableSimdTrait};

impl WidenableSimdTrait for Uint8x16 {
    type WidenedSimd = Uint16x8;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Uint16x8(u16x8_extend_low_u8x16(self.0))
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Uint16x8(u16x8_extend_high_u8x16(self.0))
    }
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        Uint16x8(u16x8_extmul_low_u8x16(self.0, rhs.0))
    }
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        Uint16x8(u16x8_extmul_high_u8x16(self.0, rhs.0))
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        let lo = u16x8_extmul_low_u8x16(self.0, rhs.0);
        let hi = u16x8_extmul_high_u8x16(self.0, rhs.0);
        let lo_sum = i16x8_add(
            lo,
            i8x16_shuffle::<2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13>(lo, lo),
        );
        let hi_sum = i16x8_add(
            hi,
            i8x16_shuffle::<2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13>(hi, hi),
        );
        Uint16x8(i8x16_shuffle::<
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
fn u8x16_mul_wrapping(a: v128, b: v128) -> v128 {
    crate::wasm32::simd128::macros::wasm_trunc_narrow!(
        i16_i8,
        u16x8_extmul_low_u8x16(a, b),
        u16x8_extmul_high_u8x16(a, b)
    )
}

#[inline(always)]
fn u8x16_mulhi(a: v128, b: v128) -> v128 {
    u8x16_narrow_i16x8(
        u16x8_shr(u16x8_extmul_low_u8x16(a, b), 8),
        u16x8_shr(u16x8_extmul_high_u8x16(a, b), 8),
    )
}

impl_wasm_uint!(
    Uint8x16,
    u8,
    16,
    super::mask::Mask16,
    Int8x16,
    Uint8x16,
    [u8x16_splat, i8x16_bitmask, i8x16_shuffle],
    [i8x16_add, i8x16_sub, u8x16_mul_wrapping, u8x16_mulhi],
    [u8x16_lt, u8x16_le, u8x16_gt, u8x16_ge, i8x16_eq, i8x16_ne]
);
