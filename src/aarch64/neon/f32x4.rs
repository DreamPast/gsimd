use core::arch::aarch64::*;

use super::*;
use crate::aarch64::neon::macros::impl_neon_float;
use crate::{CommonSimdTrait, FloatSimdTrait, WidenableSimdTrait};

impl WidenableSimdTrait for Float32x4 {
    type WidenedSimd = Float64x2;

    #[inline(always)]
    fn widen_lower(self) -> Self::WidenedSimd {
        unsafe { Float64x2(vcvt_f64_f32(vget_low_f32(self.0))) }
    }
    #[inline(always)]
    fn widen_higher(self) -> Self::WidenedSimd {
        unsafe { Float64x2(vcvt_f64_f32(vget_high_f32(self.0))) }
    }
    #[inline(always)]
    fn pairwise_widen_mul_add(self, rhs: Self) -> Self::WidenedSimd {
        unsafe {
            let lo = vmulq_f64(
                vcvt_f64_f32(vget_low_f32(self.0)),
                vcvt_f64_f32(vget_low_f32(rhs.0)),
            );
            let hi = vmulq_f64(
                vcvt_f64_f32(vget_high_f32(self.0)),
                vcvt_f64_f32(vget_high_f32(rhs.0)),
            );
            Float64x2(vpaddq_f64(lo, hi))
        }
    }
}

impl_neon_float!(
    Float32x4,
    f32,
    i32,
    4,
    f32,
    super::mask::Mask4,
    Int32x4,
    Uint32x4,
    [vdupq_n_f32],
    [vaddq_f32, vsubq_f32, vmulq_f32, vdivq_f32],
    [vcltq_f32, vcleq_f32, vcgtq_f32, vcgeq_f32, vceqq_f32],
    vnegq_f32,
    vabsq_f32,
    vfmaq_f32,
    vfmsq_f32,
    vsqrtq_f32,
    vmaxq_f32,
    vminq_f32,
    [vmaxnmq_f32, vminnmq_f32],
    [vrecpeq_f32, vrsqrteq_f32],
    [vrndmq_f32, vrndpq_f32, vrndq_f32, vrndnq_f32, vrndaq_f32],
    vcvtq_s32_f32
);
