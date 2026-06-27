use core::arch::aarch64::*;

use super::*;
use crate::aarch64::neon::macros::{impl_neon_narrow, impl_neon_sint};
use crate::{CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, WidenableSimdTrait};

impl WidenableSimdTrait for Int32x4 {
    type WidenedSimd = Int64x2;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Int64x2(vmovl_s32(vget_low_s32(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Int64x2(vmovl_s32(vget_high_s32(self.0))) }
    }
    #[inline(always)]
    fn widen_mul_lower(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Int64x2(vmull_s32(vget_low_s32(self.0), vget_low_s32(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_higher(self, rhs: Self) -> Self::WidenedSimd {
        unsafe { Int64x2(vmull_s32(vget_high_s32(self.0), vget_high_s32(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_add_lower(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        unsafe { Int64x2(vmlal_s32(acc.0, vget_low_s32(self.0), vget_low_s32(rhs.0))) }
    }
    #[inline(always)]
    fn widen_mul_add_higher(self, rhs: Self, acc: Self::WidenedSimd) -> Self::WidenedSimd {
        unsafe {
            Int64x2(vmlal_s32(
                acc.0,
                vget_high_s32(self.0),
                vget_high_s32(rhs.0),
            ))
        }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            Int64x2(vpaddq_s64(
                vmull_s32(vget_low_s32(self.0), vget_low_s32(rhs.0)),
                vmull_s32(vget_high_s32(self.0), vget_high_s32(rhs.0)),
            ))
        }
    }
}

impl_neon_narrow!(
    Int32x4,
    Int16x8,
    [vmovn_s32, vmovn_high_s32],
    [vqmovn_s32, vqmovn_high_s32]
);

#[inline(always)]
unsafe fn i32x4_mulhi(a: int32x4_t, b: int32x4_t) -> int32x4_t {
    unsafe {
        vcombine_s32(
            vshrn_n_s64::<32>(vmull_s32(vget_low_s32(a), vget_low_s32(b))),
            vshrn_n_s64::<32>(vmull_s32(vget_high_s32(a), vget_high_s32(b))),
        )
    }
}

impl_neon_sint!(
    Int32x4,
    i32,
    4,
    s32,
    super::mask::Mask4,
    Int32x4,
    Uint32x4,
    [vdupq_n_s32],
    [vaddq_s32, vsubq_s32, vmulq_s32, i32x4_mulhi],
    [vcltq_s32, vcleq_s32, vcgtq_s32, vcgeq_s32, vceqq_s32],
    vabsq_s32
);

impl FloatTransmutableSimdTrait for Int32x4 {
    type FloatSimd = Float32x4;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        unsafe { core::mem::transmute(self) }
    }
}
