use core::arch::wasm32::*;

use super::*;
use crate::traits::FloatTrait;
use crate::wasm32::simd128::macros::impl_wasm_float;
use crate::{CommonSimdTrait, FloatSimdTrait, NarrowableSimdTrait};

impl NarrowableSimdTrait for Float64x2 {
    type NarrowedSimd = Float32x4;

    #[inline(always)]
    fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
        let lo_f32 = f32x4_demote_f64x2_zero(self.0);
        let hi_f32 = f32x4_demote_f64x2_zero(hi.0);
        Float32x4(i8x16_shuffle::<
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
        >(lo_f32, hi_f32))
    }

    #[inline(always)]
    fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
        let lo = self.simd_clamp(
            Self::splat(-(f32::MAX as f64)),
            Self::splat(f32::MAX as f64),
        );
        let hi = hi.simd_clamp(
            Self::splat(-(f32::MAX as f64)),
            Self::splat(f32::MAX as f64),
        );
        Self::narrow_combine(lo, hi)
    }
}

impl_wasm_float!(
    Float64x2,
    f64,
    i64,
    2,
    super::mask::Mask2,
    Int64x2,
    Uint64x2,
    [f64x2_splat, i64x2_bitmask, i64x2_shuffle],
    [f64x2_add, f64x2_sub, f64x2_mul, f64x2_div],
    [f64x2_lt, f64x2_le, f64x2_gt, f64x2_ge, f64x2_eq, f64x2_ne],
    f64x2_neg,
    f64x2_sqrt,
    f64x2_min,
    f64x2_max,
    [f64x2_floor, f64x2_ceil, f64x2_trunc, f64x2_nearest]
);
