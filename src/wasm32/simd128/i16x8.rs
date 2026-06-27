use core::arch::wasm32::*;

use super::*;
use crate::wasm32::simd128::macros::{impl_wasm_narrow, impl_wasm_sint};
use crate::{CommonSimdTrait, IntSimdTrait, WidenableSimdTrait};

impl WidenableSimdTrait for Int16x8 {
    type WidenedSimd = Int32x4;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Int32x4(i32x4_extend_low_i16x8(self.0))
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Int32x4(i32x4_extend_high_i16x8(self.0))
    }
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        Int32x4(i32x4_extmul_low_i16x8(self.0, rhs.0))
    }
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        Int32x4(i32x4_extmul_high_i16x8(self.0, rhs.0))
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        Int32x4(i32x4_dot_i16x8(self.0, rhs.0))
    }
}

impl_wasm_narrow!(Int16x8, Int8x16, i16_i8, i8x16_narrow_i16x8);

#[inline(always)]
fn i16x8_mulhi(a: v128, b: v128) -> v128 {
    i16x8_narrow_i32x4(
        i32x4_shr(i32x4_extmul_low_i16x8(a, b), 16),
        i32x4_shr(i32x4_extmul_high_i16x8(a, b), 16),
    )
}

impl_wasm_sint!(
    Int16x8,
    i16,
    8,
    super::mask::Mask8,
    Int16x8,
    Uint16x8,
    [i16x8_splat, i16x8_bitmask, i16x8_shuffle],
    [i16x8_add, i16x8_sub, i16x8_mul, i16x8_mulhi],
    [i16x8_lt, i16x8_le, i16x8_gt, i16x8_ge, i16x8_eq, i16x8_ne],
    i16x8_abs
);
