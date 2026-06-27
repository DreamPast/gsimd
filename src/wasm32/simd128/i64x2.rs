use core::arch::wasm32::*;

use super::*;
use crate::traits::IntTrait;
use crate::wasm32::simd128::macros::{impl_wasm_narrow, impl_wasm_sint};
use crate::{CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait};

impl_wasm_narrow!(Int64x2, Int32x4, i64_i32, signed);

#[inline(always)]
fn i64x2_mulhi(a: v128, b: v128) -> v128 {
    let aa: [i64; 2] = unsafe { core::mem::transmute(a) };
    let bb: [i64; 2] = unsafe { core::mem::transmute(b) };
    let rr = [aa[0].mulhi(bb[0]), aa[1].mulhi(bb[1])];
    unsafe { core::mem::transmute(rr) }
}

impl_wasm_sint!(
    Int64x2,
    i64,
    2,
    super::mask::Mask2,
    Int64x2,
    Uint64x2,
    [i64x2_splat, i64x2_bitmask, i64x2_shuffle],
    [i64x2_add, i64x2_sub, i64x2_mul, i64x2_mulhi],
    [i64x2_lt, i64x2_le, i64x2_gt, i64x2_ge, i64x2_eq, i64x2_ne],
    i64x2_abs
);

impl FloatTransmutableSimdTrait for Int64x2 {
    type FloatSimd = Float64x2;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { core::mem::transmute(self) }
    }
}
