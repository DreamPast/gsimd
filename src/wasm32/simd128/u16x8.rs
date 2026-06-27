use core::arch::wasm32::*;

use super::*;
use crate::wasm32::simd128::macros::{impl_wasm_narrow, impl_wasm_uint};
use crate::{CommonSimdTrait, IntSimdTrait, MaskTrait, WidenableSimdTrait};

impl WidenableSimdTrait for Uint16x8 {
    type WidenedSimd = Uint32x4;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Uint32x4(u32x4_extend_low_u16x8(self.0))
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Uint32x4(u32x4_extend_high_u16x8(self.0))
    }
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        Uint32x4(u32x4_extmul_low_u16x8(self.0, rhs.0))
    }
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        Uint32x4(u32x4_extmul_high_u16x8(self.0, rhs.0))
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        let lo = u32x4_extmul_low_u16x8(self.0, rhs.0);
        let hi = u32x4_extmul_high_u16x8(self.0, rhs.0);
        let lo_sum = i32x4_add(
            lo,
            i8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11>(lo, lo),
        );
        let hi_sum = i32x4_add(
            hi,
            i8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11>(hi, hi),
        );
        Uint32x4(i8x16_shuffle::<
            0,
            1,
            2,
            3,
            8,
            9,
            10,
            11,
            16,
            17,
            18,
            19,
            24,
            25,
            26,
            27,
        >(lo_sum, hi_sum))
    }
}

impl_wasm_narrow!(Uint16x8, Uint8x16, i16_i8, unsigned);

#[inline(always)]
fn u16x8_mulhi(a: v128, b: v128) -> v128 {
    u16x8_narrow_i32x4(
        u32x4_shr(u32x4_extmul_low_u16x8(a, b), 16),
        u32x4_shr(u32x4_extmul_high_u16x8(a, b), 16),
    )
}

impl_wasm_uint!(
    Uint16x8,
    u16,
    8,
    super::mask::Mask8,
    Int16x8,
    Uint16x8,
    [u16x8_splat, i16x8_bitmask, i16x8_shuffle],
    [i16x8_add, i16x8_sub, i16x8_mul, u16x8_mulhi],
    [u16x8_lt, u16x8_le, u16x8_gt, u16x8_ge, i16x8_eq, i16x8_ne]
);
