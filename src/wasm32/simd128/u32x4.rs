use core::arch::wasm32::*;

use super::*;
use crate::wasm32::simd128::macros::{impl_wasm_narrow, impl_wasm_uint};
use crate::{
    CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, MaskTrait, WidenableSimdTrait,
};

impl WidenableSimdTrait for Uint32x4 {
    type WidenedSimd = Uint64x2;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Uint64x2(u64x2_extend_low_u32x4(self.0))
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        Uint64x2(u64x2_extend_high_u32x4(self.0))
    }
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        Uint64x2(u64x2_extmul_low_u32x4(self.0, rhs.0))
    }
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        Uint64x2(u64x2_extmul_high_u32x4(self.0, rhs.0))
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        let lo = u64x2_extmul_low_u32x4(self.0, rhs.0);
        let hi = u64x2_extmul_high_u32x4(self.0, rhs.0);
        let lo_sum = i64x2_add(
            lo,
            i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(lo, lo),
        );
        let hi_sum = i64x2_add(
            hi,
            i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(hi, hi),
        );
        Uint64x2(i8x16_shuffle::<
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

impl_wasm_narrow!(Uint32x4, Uint16x8, i32_i16, unsigned);

#[inline(always)]
fn u32x4_mulhi(a: v128, b: v128) -> v128 {
    i8x16_shuffle::<4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31>(
        u64x2_extmul_low_u32x4(a, b),
        u64x2_extmul_high_u32x4(a, b),
    )
}

impl_wasm_uint!(
    Uint32x4,
    u32,
    4,
    super::mask::Mask4,
    Int32x4,
    Uint32x4,
    [u32x4_splat, i32x4_bitmask, i32x4_shuffle],
    [i32x4_add, i32x4_sub, i32x4_mul, u32x4_mulhi],
    [u32x4_lt, u32x4_le, u32x4_gt, u32x4_ge, i32x4_eq, i32x4_ne]
);

impl FloatTransmutableSimdTrait for Uint32x4 {
    type FloatSimd = Float32x4;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { core::mem::transmute(self) }
    }
}
