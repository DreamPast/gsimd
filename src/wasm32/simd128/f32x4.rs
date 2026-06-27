use core::arch::wasm32::*;

use super::*;
use crate::traits::FloatTrait;
use crate::wasm32::simd128::macros::impl_wasm_float;
use crate::{CommonSimdTrait, FloatSimdTrait, WidenableSimdTrait};

impl WidenableSimdTrait for Float32x4 {
    type WidenedSimd = Float64x2;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        Float64x2(f64x2_promote_low_f32x4(self.0))
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        let hi =
            i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0, 0, 0, 0, 0>(self.0, self.0);
        Float64x2(f64x2_promote_low_f32x4(hi))
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        let self_hi =
            i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0, 0, 0, 0, 0>(self.0, self.0);
        let rhs_hi =
            i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0, 0, 0, 0, 0>(rhs.0, rhs.0);
        let lo = f64x2_mul(
            f64x2_promote_low_f32x4(self.0),
            f64x2_promote_low_f32x4(rhs.0),
        );
        let hi = f64x2_mul(
            f64x2_promote_low_f32x4(self_hi),
            f64x2_promote_low_f32x4(rhs_hi),
        );
        let lo_sum = f64x2_add(
            lo,
            i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(lo, lo),
        );
        let hi_sum = f64x2_add(
            hi,
            i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(hi, hi),
        );
        Float64x2(i8x16_shuffle::<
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

impl_wasm_float!(
    Float32x4,
    f32,
    i32,
    4,
    super::mask::Mask4,
    Int32x4,
    Uint32x4,
    [f32x4_splat, i32x4_bitmask, i32x4_shuffle],
    [f32x4_add, f32x4_sub, f32x4_mul, f32x4_div],
    [f32x4_lt, f32x4_le, f32x4_gt, f32x4_ge, f32x4_eq, f32x4_ne],
    f32x4_neg,
    f32x4_sqrt,
    f32x4_min,
    f32x4_max,
    [f32x4_floor, f32x4_ceil, f32x4_trunc, f32x4_nearest]
);
