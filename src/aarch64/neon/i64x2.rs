use core::arch::aarch64::*;

use super::*;
use crate::aarch64::neon::macros::{impl_neon_narrow, impl_neon_sint};
use crate::traits::IntTrait;
use crate::{CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait};

impl_neon_narrow!(
    Int64x2,
    Int32x4,
    [vmovn_s64, vmovn_high_s64],
    [vqmovn_s64, vqmovn_high_s64]
);

#[inline(always)]
fn i64x2_mul_wrapping(a: int64x2_t, b: int64x2_t) -> int64x2_t {
    let aa: [i64; 2] = unsafe { core::mem::transmute(a) };
    let bb: [i64; 2] = unsafe { core::mem::transmute(b) };
    let rr: [i64; 2] = [aa[0].wrapping_mul(bb[0]), aa[1].wrapping_mul(bb[1])];
    unsafe { core::mem::transmute(rr) }
}

#[inline(always)]
unsafe fn i64x2_mulhi(a: int64x2_t, b: int64x2_t) -> int64x2_t {
    let aa: [i64; 2] = unsafe { core::mem::transmute(a) };
    let bb: [i64; 2] = unsafe { core::mem::transmute(b) };
    let rr: [i64; 2] = [aa[0].mulhi(bb[0]), aa[1].mulhi(bb[1])];
    unsafe { core::mem::transmute(rr) }
}

impl_neon_sint!(
    Int64x2,
    i64,
    2,
    s64,
    super::mask::Mask2,
    Int64x2,
    Uint64x2,
    [vdupq_n_s64],
    [vaddq_s64, vsubq_s64, i64x2_mul_wrapping, i64x2_mulhi],
    [vcltq_s64, vcleq_s64, vcgtq_s64, vcgeq_s64, vceqq_s64],
    vabsq_s64
);

impl FloatTransmutableSimdTrait for Int64x2 {
    type FloatSimd = Float64x2;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { core::mem::transmute(self) }
    }
}
