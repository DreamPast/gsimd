use core::arch::wasm32::*;

use super::*;
use crate::wasm32::simd128::macros::{impl_wasm_narrow, impl_wasm_sint};
use crate::{CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, WidenableSimdTrait};

impl WidenableSimdTrait for Int32x4 {
    type WidenedSimd = Int64x2;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Int64x2(i64x2_extend_low_i32x4(self.0))
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Int64x2(i64x2_extend_high_i32x4(self.0))
    }
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        Int64x2(i64x2_extmul_low_i32x4(self.0, rhs.0))
    }
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        Int64x2(i64x2_extmul_high_i32x4(self.0, rhs.0))
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        let lo = i64x2_extmul_low_i32x4(self.0, rhs.0);
        let hi = i64x2_extmul_high_i32x4(self.0, rhs.0);
        let lo_sum = i64x2_add(
            lo,
            i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(lo, lo),
        );
        let hi_sum = i64x2_add(
            hi,
            i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(hi, hi),
        );
        Int64x2(i8x16_shuffle::<
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
        >(lo_sum, hi_sum))
    }
}

impl_wasm_narrow!(Int32x4, Int16x8, i32_i16, i16x8_narrow_i32x4);

#[inline(always)]
fn i32x4_mulhi(a: v128, b: v128) -> v128 {
    i8x16_shuffle::<4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31>(
        i64x2_extmul_low_i32x4(a, b),
        i64x2_extmul_high_i32x4(a, b),
    )
}

impl_wasm_sint!(
    Int32x4,
    i32,
    4,
    super::mask::Mask4,
    Int32x4,
    Uint32x4,
    [i32x4_splat, i32x4_bitmask, i32x4_shuffle],
    [i32x4_add, i32x4_sub, i32x4_mul, i32x4_mulhi],
    [i32x4_lt, i32x4_le, i32x4_gt, i32x4_ge, i32x4_eq, i32x4_ne],
    i32x4_abs
);

impl FloatTransmutableSimdTrait for Int32x4 {
    type FloatSimd = Float32x4;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { core::mem::transmute(self) }
    }
}
