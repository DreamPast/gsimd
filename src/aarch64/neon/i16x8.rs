use core::arch::aarch64::*;

use super::*;
use crate::aarch64::neon::macros::{impl_neon_narrow, impl_neon_sint};
use crate::{CommonSimdTrait, IntSimdTrait, WidenableSimdTrait};

impl WidenableSimdTrait for Int16x8 {
    type WidenedSimd = Int32x4;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Int32x4(vmovl_s16(vget_low_s16(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Int32x4(vmovl_s16(vget_high_s16(self.0))) }
    }
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Int32x4(vmull_s16(vget_low_s16(self.0), vget_low_s16(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Int32x4(vmull_s16(vget_high_s16(self.0), vget_high_s16(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_add_lower(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        unsafe { Int32x4(vmlal_s16(acc.0, vget_low_s16(self.0), vget_low_s16(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_add_higher(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        unsafe {
            Int32x4(vmlal_s16(
                acc.0,
                vget_high_s16(self.0),
                vget_high_s16(rhs.0),
            ))
        }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            Int32x4(vpaddq_s32(
                vmull_s16(vget_low_s16(self.0), vget_low_s16(rhs.0)),
                vmull_s16(vget_high_s16(self.0), vget_high_s16(rhs.0)),
            ))
        }
    }
}

impl_neon_narrow!(
    Int16x8,
    Int8x16,
    [vmovn_s16, vmovn_high_s16],
    [vqmovn_s16, vqmovn_high_s16]
);

#[inline(always)]
unsafe fn i16x8_mulhi(a: int16x8_t, b: int16x8_t) -> int16x8_t {
    unsafe {
        vcombine_s16(
            vshrn_n_s32::<16>(vmull_s16(vget_low_s16(a), vget_low_s16(b))),
            vshrn_n_s32::<16>(vmull_s16(vget_high_s16(a), vget_high_s16(b))),
        )
    }
}

impl_neon_sint!(
    Int16x8,
    i16,
    8,
    s16,
    super::mask::Mask8,
    Int16x8,
    Uint16x8,
    [vdupq_n_s16],
    [vaddq_s16, vsubq_s16, vmulq_s16, i16x8_mulhi],
    [vcltq_s16, vcleq_s16, vcgtq_s16, vcgeq_s16, vceqq_s16],
    vabsq_s16
);
