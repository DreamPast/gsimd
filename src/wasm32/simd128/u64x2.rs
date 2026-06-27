use core::arch::wasm32::*;

use super::*;
use crate::traits::IntTrait;
use crate::wasm32::simd128::macros::{impl_wasm_narrow, impl_wasm_uint};
use crate::{CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, MaskTrait};

impl_wasm_narrow!(Uint64x2, Uint32x4, i64_i32, unsigned);

#[inline(always)]
fn u64x2_lt_wrap(a: v128, b: v128) -> v128 {
    let sign = i64x2_splat(i64::MIN);
    i64x2_lt(v128_xor(a, sign), v128_xor(b, sign))
}
#[inline(always)]
fn u64x2_le_wrap(a: v128, b: v128) -> v128 {
    let sign = i64x2_splat(i64::MIN);
    i64x2_le(v128_xor(a, sign), v128_xor(b, sign))
}
#[inline(always)]
fn u64x2_gt_wrap(a: v128, b: v128) -> v128 {
    u64x2_lt_wrap(b, a)
}
#[inline(always)]
fn u64x2_ge_wrap(a: v128, b: v128) -> v128 {
    u64x2_le_wrap(b, a)
}

#[inline(always)]
fn u64x2_mulhi(a: v128, b: v128) -> v128 {
    let aa: [u64; 2] = unsafe { core::mem::transmute(a) };
    let bb: [u64; 2] = unsafe { core::mem::transmute(b) };
    let rr = [aa[0].mulhi(bb[0]), aa[1].mulhi(bb[1])];
    unsafe { core::mem::transmute(rr) }
}

impl_wasm_uint!(
    Uint64x2,
    u64,
    2,
    super::mask::Mask2,
    Int64x2,
    Uint64x2,
    [u64x2_splat, i64x2_bitmask, i64x2_shuffle],
    [i64x2_add, i64x2_sub, i64x2_mul, u64x2_mulhi],
    [
        u64x2_lt_wrap,
        u64x2_le_wrap,
        u64x2_gt_wrap,
        u64x2_ge_wrap,
        i64x2_eq,
        i64x2_ne
    ]
);

impl FloatTransmutableSimdTrait for Uint64x2 {
    type FloatSimd = Float64x2;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { core::mem::transmute(self) }
    }
}
