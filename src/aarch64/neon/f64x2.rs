use core::arch::aarch64::*;

use super::*;
use crate::aarch64::neon::macros::impl_neon_float;
use crate::{CommonSimdTrait, FloatSimdTrait, NarrowableSimdTrait};

impl NarrowableSimdTrait for Float64x2 {
    type NarrowedSimd = Float32x4;

    #[inline(always)]
    fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
        unsafe {
            let lo_f32 = vcvt_f32_f64(self.0);
            let hi_f32 = vcvt_f32_f64(hi.0);
            Float32x4(vcombine_f32(lo_f32, hi_f32))
        }
    }

    #[inline(always)]
    fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
        let lo = self.simd_clamp(
            Self::splat(-(f32::MAX as f64)),
            Self::splat(f32::MAX as f64),
        );
        let hi = hi.simd_clamp(
            Self::splat(-(f32::MAX as f64)),
            Self::splat(f32::MAX as f64),
        );
        Self::narrow_combine(lo, hi)
    }
}

impl_neon_float!(
    Float64x2,
    f64,
    i64,
    2,
    f64,
    super::mask::Mask2,
    Int64x2,
    Uint64x2,
    [vdupq_n_f64],
    [vaddq_f64, vsubq_f64, vmulq_f64, vdivq_f64],
    [vcltq_f64, vcleq_f64, vcgtq_f64, vcgeq_f64, vceqq_f64],
    vnegq_f64,
    vabsq_f64,
    vfmaq_f64,
    vfmsq_f64,
    vsqrtq_f64,
    vmaxq_f64,
    vminq_f64,
    [vmaxnmq_f64, vminnmq_f64],
    [vrecpeq_f64, vrsqrteq_f64],
    [vrndmq_f64, vrndpq_f64, vrndq_f64, vrndnq_f64, vrndaq_f64],
    vcvtq_s64_f64
);
