use core::arch::aarch64::*;

use super::*;
use crate::aarch64::neon::macros::impl_neon_uint;
use crate::{CommonSimdTrait, IntSimdTrait, MaskTrait, WidenableSimdTrait};

impl WidenableSimdTrait for Uint8x16 {
    type WidenedSimd = Uint16x8;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Uint16x8(vmovl_u8(vget_low_u8(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Uint16x8(vmovl_u8(vget_high_u8(self.0))) }
    }
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Uint16x8(vmull_u8(vget_low_u8(self.0), vget_low_u8(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Uint16x8(vmull_u8(vget_high_u8(self.0), vget_high_u8(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_add_lower(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        unsafe { Uint16x8(vmlal_u8(acc.0, vget_low_u8(self.0), vget_low_u8(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_add_higher(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        unsafe { Uint16x8(vmlal_u8(acc.0, vget_high_u8(self.0), vget_high_u8(rhs.0))) }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            Uint16x8(vpaddq_u16(
                vmull_u8(vget_low_u8(self.0), vget_low_u8(rhs.0)),
                vmull_u8(vget_high_u8(self.0), vget_high_u8(rhs.0)),
            ))
        }
    }
}

#[inline(always)]
fn u8x16_mul_wrapping(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    unsafe {
        vcombine_u8(
            vmovn_u16(vmull_u8(vget_low_u8(a), vget_low_u8(b))),
            vmovn_u16(vmull_u8(vget_high_u8(a), vget_high_u8(b))),
        )
    }
}

#[inline(always)]
unsafe fn u8x16_mulhi(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    unsafe {
        vcombine_u8(
            vshrn_n_u16::<8>(vmull_u8(vget_low_u8(a), vget_low_u8(b))),
            vshrn_n_u16::<8>(vmull_u8(vget_high_u8(a), vget_high_u8(b))),
        )
    }
}

impl_neon_uint!(
    Uint8x16,
    u8,
    16,
    u8,
    super::mask::Mask16,
    Int8x16,
    Uint8x16,
    [vdupq_n_u8],
    [vaddq_u8, vsubq_u8, u8x16_mul_wrapping, u8x16_mulhi],
    [vcltq_u8, vcleq_u8, vcgtq_u8, vcgeq_u8, vceqq_u8]
);
