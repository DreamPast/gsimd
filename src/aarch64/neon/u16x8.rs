use core::arch::aarch64::*;

use super::*;
use crate::aarch64::neon::macros::{impl_neon_narrow, impl_neon_uint};
use crate::{CommonSimdTrait, IntSimdTrait, MaskTrait, WidenableSimdTrait};

impl WidenableSimdTrait for Uint16x8 {
    type WidenedSimd = Uint32x4;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Uint32x4(vmovl_u16(vget_low_u16(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Uint32x4(vmovl_u16(vget_high_u16(self.0))) }
    }
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Uint32x4(vmull_u16(vget_low_u16(self.0), vget_low_u16(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Uint32x4(vmull_u16(vget_high_u16(self.0), vget_high_u16(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_add_lower(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        unsafe { Uint32x4(vmlal_u16(acc.0, vget_low_u16(self.0), vget_low_u16(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_add_higher(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        unsafe {
            Uint32x4(vmlal_u16(
                acc.0,
                vget_high_u16(self.0),
                vget_high_u16(rhs.0),
            ))
        }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            Uint32x4(vpaddq_u32(
                vmull_u16(vget_low_u16(self.0), vget_low_u16(rhs.0)),
                vmull_u16(vget_high_u16(self.0), vget_high_u16(rhs.0)),
            ))
        }
    }
}

impl_neon_narrow!(
    Uint16x8,
    Uint8x16,
    [vmovn_u16, vmovn_high_u16],
    [vqmovn_u16, vqmovn_high_u16]
);

#[inline(always)]
unsafe fn u16x8_mulhi(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
    unsafe {
        vcombine_u16(
            vshrn_n_u32::<16>(vmull_u16(vget_low_u16(a), vget_low_u16(b))),
            vshrn_n_u32::<16>(vmull_u16(vget_high_u16(a), vget_high_u16(b))),
        )
    }
}

impl_neon_uint!(
    Uint16x8,
    u16,
    8,
    u16,
    super::mask::Mask8,
    Int16x8,
    Uint16x8,
    [vdupq_n_u16],
    [vaddq_u16, vsubq_u16, vmulq_u16, u16x8_mulhi],
    [vcltq_u16, vcleq_u16, vcgtq_u16, vcgeq_u16, vceqq_u16]
);
