use core::arch::aarch64::*;

use super::*;
use crate::aarch64::neon::macros::{impl_neon_narrow, impl_neon_uint};
use crate::{
    CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, MaskTrait, WidenableSimdTrait,
};

impl WidenableSimdTrait for Uint32x4 {
    type WidenedSimd = Uint64x2;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Uint64x2(vmovl_u32(vget_low_u32(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Uint64x2(vmovl_u32(vget_high_u32(self.0))) }
    }
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Uint64x2(vmull_u32(vget_low_u32(self.0), vget_low_u32(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Uint64x2(vmull_u32(vget_high_u32(self.0), vget_high_u32(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_add_lower(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        unsafe { Uint64x2(vmlal_u32(acc.0, vget_low_u32(self.0), vget_low_u32(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_add_higher(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        unsafe {
            Uint64x2(vmlal_u32(
                acc.0,
                vget_high_u32(self.0),
                vget_high_u32(rhs.0),
            ))
        }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            Uint64x2(vpaddq_u64(
                vmull_u32(vget_low_u32(self.0), vget_low_u32(rhs.0)),
                vmull_u32(vget_high_u32(self.0), vget_high_u32(rhs.0)),
            ))
        }
    }
}

impl_neon_narrow!(
    Uint32x4,
    Uint16x8,
    [vmovn_u32, vmovn_high_u32],
    [vqmovn_u32, vqmovn_high_u32]
);

#[inline(always)]
unsafe fn u32x4_mulhi(a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
    unsafe {
        vcombine_u32(
            vshrn_n_u64::<32>(vmull_u32(vget_low_u32(a), vget_low_u32(b))),
            vshrn_n_u64::<32>(vmull_u32(vget_high_u32(a), vget_high_u32(b))),
        )
    }
}

impl_neon_uint!(
    Uint32x4,
    u32,
    4,
    u32,
    super::mask::Mask4,
    Int32x4,
    Uint32x4,
    [vdupq_n_u32],
    [vaddq_u32, vsubq_u32, vmulq_u32, u32x4_mulhi],
    [vcltq_u32, vcleq_u32, vcgtq_u32, vcgeq_u32, vceqq_u32]
);

impl FloatTransmutableSimdTrait for Uint32x4 {
    type FloatSimd = Float32x4;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { core::mem::transmute(self) }
    }
}
