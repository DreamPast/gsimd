use core::arch::aarch64::*;

use super::*;
use crate::aarch64::neon::macros::{impl_neon_narrow, impl_neon_uint};
use crate::traits::IntTrait;
use crate::{CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, MaskTrait};

impl_neon_narrow!(
    Uint64x2,
    Uint32x4,
    [vmovn_u64, vmovn_high_u64],
    [vqmovn_u64, vqmovn_high_u64]
);

#[inline(always)]
fn u64x2_mul_wrapping(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    unsafe {
        let a32 = vreinterpretq_u32_u64(a);
        let b32 = vreinterpretq_u32_u64(b);
        let a_lo = vuzp1q_u32(a32, a32);
        let a_hi = vuzp2q_u32(a32, a32);
        let b_lo = vuzp1q_u32(b32, b32);
        let b_hi = vuzp2q_u32(b32, b32);

        let lo = vmull_u32(vget_low_u32(a_lo), vget_low_u32(b_lo));
        let cross1 = vmull_u32(vget_low_u32(a_lo), vget_low_u32(b_hi));
        let cross2 = vmull_u32(vget_low_u32(a_hi), vget_low_u32(b_lo));
        let cross = vaddq_u64(cross1, cross2);
        vaddq_u64(lo, vshlq_n_u64::<32>(cross))
    }
}

#[inline(always)]
unsafe fn u64x2_mulhi(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let aa: [u64; 2] = unsafe { core::mem::transmute(a) };
    let bb: [u64; 2] = unsafe { core::mem::transmute(b) };
    let rr: [u64; 2] = [aa[0].mulhi(bb[0]), aa[1].mulhi(bb[1])];
    unsafe { core::mem::transmute(rr) }
}

impl_neon_uint!(
    Uint64x2,
    u64,
    2,
    u64,
    super::mask::Mask2,
    Int64x2,
    Uint64x2,
    [vdupq_n_u64],
    [vaddq_u64, vsubq_u64, u64x2_mul_wrapping, u64x2_mulhi],
    [vcltq_u64, vcleq_u64, vcgtq_u64, vcgeq_u64, vceqq_u64]
);

impl FloatTransmutableSimdTrait for Uint64x2 {
    type FloatSimd = Float64x2;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { core::mem::transmute(self) }
    }
}
