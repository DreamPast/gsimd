use core::arch::aarch64::*;

use super::*;
use crate::aarch64::neon::macros::impl_neon_sint;
use crate::{CommonSimdTrait, IntSimdTrait, WidenableSimdTrait};

impl WidenableSimdTrait for Int8x16 {
    type WidenedSimd = Int16x8;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Int16x8(vmovl_s8(vget_low_s8(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Int16x8(vmovl_s8(vget_high_s8(self.0))) }
    }
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Int16x8(vmull_s8(vget_low_s8(self.0), vget_low_s8(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Int16x8(vmull_s8(vget_high_s8(self.0), vget_high_s8(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_add_lower(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        unsafe { Int16x8(vmlal_s8(acc.0, vget_low_s8(self.0), vget_low_s8(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_add_higher(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        unsafe { Int16x8(vmlal_s8(acc.0, vget_high_s8(self.0), vget_high_s8(rhs.0))) }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            Int16x8(vpaddq_s16(
                vmull_s8(vget_low_s8(self.0), vget_low_s8(rhs.0)),
                vmull_s8(vget_high_s8(self.0), vget_high_s8(rhs.0)),
            ))
        }
    }
}

#[inline(always)]
fn i8x16_mul_wrapping(a: int8x16_t, b: int8x16_t) -> int8x16_t {
    unsafe {
        vcombine_s8(
            vmovn_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b))),
            vmovn_s16(vmull_s8(vget_high_s8(a), vget_high_s8(b))),
        )
    }
}

#[inline(always)]
unsafe fn i8x16_mulhi(a: int8x16_t, b: int8x16_t) -> int8x16_t {
    unsafe {
        vcombine_s8(
            vshrn_n_s16::<8>(vmull_s8(vget_low_s8(a), vget_low_s8(b))),
            vshrn_n_s16::<8>(vmull_s8(vget_high_s8(a), vget_high_s8(b))),
        )
    }
}

impl_neon_sint!(
    Int8x16,
    i8,
    16,
    s8,
    super::mask::Mask16,
    Int8x16,
    Uint8x16,
    [vdupq_n_s8],
    [vaddq_s8, vsubq_s8, i8x16_mul_wrapping, i8x16_mulhi],
    [vcltq_s8, vcleq_s8, vcgtq_s8, vcgeq_s8, vceqq_s8],
    vabsq_s8
);
