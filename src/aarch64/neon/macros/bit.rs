macro_rules! neon_bitselect {
    ($mask:expr, $yes:expr, $no:expr) => {{
        unsafe {
            let mask: core::arch::aarch64::uint8x16_t = core::mem::transmute($mask.0);
            let yes: core::arch::aarch64::uint8x16_t = core::mem::transmute($yes.0);
            let no: core::arch::aarch64::uint8x16_t = core::mem::transmute($no.0);
            Self(core::mem::transmute(core::arch::aarch64::vbslq_u8(
                mask, yes, no,
            )))
        }
    }};
}

macro_rules! neon_not_then_and {
    ($a:expr, $b:expr) => {{
        unsafe {
            let a: core::arch::aarch64::uint8x16_t = core::mem::transmute($a.0);
            let b: core::arch::aarch64::uint8x16_t = core::mem::transmute($b.0);
            Self(core::mem::transmute(core::arch::aarch64::vbicq_u8(b, a)))
        }
    }};
}

macro_rules! neon_maskz_not {
    ($a:expr, $mask:expr) => {{
        unsafe {
            let a: core::arch::aarch64::uint8x16_t = core::mem::transmute($a.0);
            let mask: core::arch::aarch64::uint8x16_t = core::mem::transmute($mask.0);
            Self(core::mem::transmute(core::arch::aarch64::vbicq_u8(mask, a)))
        }
    }};
}

macro_rules! neon_bitreverse {
    ($a:expr, s8) => {
        unsafe {
            let bytes: core::arch::aarch64::uint8x16_t = core::mem::transmute($a.0);
            Self(core::mem::transmute(core::arch::aarch64::vrbitq_u8(bytes)))
        }
    };
    ($a:expr, u8) => {
        unsafe {
            let bytes: core::arch::aarch64::uint8x16_t = core::mem::transmute($a.0);
            Self(core::mem::transmute(core::arch::aarch64::vrbitq_u8(bytes)))
        }
    };
    ($a:expr, s16) => {
        unsafe {
            let bytes: core::arch::aarch64::uint8x16_t = core::mem::transmute($a.0);
            let bits = core::arch::aarch64::vrbitq_u8(bytes);
            Self(core::mem::transmute(core::arch::aarch64::vrev16q_u8(bits)))
        }
    };
    ($a:expr, u16) => {
        unsafe {
            let bytes: core::arch::aarch64::uint8x16_t = core::mem::transmute($a.0);
            let bits = core::arch::aarch64::vrbitq_u8(bytes);
            Self(core::mem::transmute(core::arch::aarch64::vrev16q_u8(bits)))
        }
    };
    ($a:expr, s32) => {
        unsafe {
            let bytes: core::arch::aarch64::uint8x16_t = core::mem::transmute($a.0);
            let bits = core::arch::aarch64::vrbitq_u8(bytes);
            Self(core::mem::transmute(core::arch::aarch64::vrev32q_u8(bits)))
        }
    };
    ($a:expr, u32) => {
        unsafe {
            let bytes: core::arch::aarch64::uint8x16_t = core::mem::transmute($a.0);
            let bits = core::arch::aarch64::vrbitq_u8(bytes);
            Self(core::mem::transmute(core::arch::aarch64::vrev32q_u8(bits)))
        }
    };
    ($a:expr, s64) => {
        unsafe {
            let bytes: core::arch::aarch64::uint8x16_t = core::mem::transmute($a.0);
            let bits = core::arch::aarch64::vrbitq_u8(bytes);
            Self(core::mem::transmute(core::arch::aarch64::vrev64q_u8(bits)))
        }
    };
    ($a:expr, u64) => {
        unsafe {
            let bytes: core::arch::aarch64::uint8x16_t = core::mem::transmute($a.0);
            let bits = core::arch::aarch64::vrbitq_u8(bytes);
            Self(core::mem::transmute(core::arch::aarch64::vrev64q_u8(bits)))
        }
    };
}

macro_rules! neon_popcount {
    (s8, $Simd:ty, $a:expr) => {{
        let bytes: core::arch::aarch64::uint8x16_t = unsafe { core::mem::transmute($a.0) };
        unsafe { Self(core::mem::transmute(core::arch::aarch64::vcntq_u8(bytes))) }
    }};
    (u8, $Simd:ty, $a:expr) => {
        unsafe { Self(core::arch::aarch64::vcntq_u8($a.0)) }
    };
    (s16, $Simd:ty, $a:expr) => {{
        let bytes: core::arch::aarch64::uint8x16_t = unsafe { core::mem::transmute($a.0) };
        let counts = unsafe { core::arch::aarch64::vcntq_u8(bytes) };
        unsafe {
            Self(core::mem::transmute(core::arch::aarch64::vpaddlq_u8(
                counts,
            )))
        }
    }};
    (u16, $Simd:ty, $a:expr) => {{
        let bytes: core::arch::aarch64::uint8x16_t = unsafe { core::mem::transmute($a.0) };
        let counts = unsafe { core::arch::aarch64::vcntq_u8(bytes) };
        unsafe {
            Self(core::mem::transmute(core::arch::aarch64::vpaddlq_u8(
                counts,
            )))
        }
    }};
    (s32, $Simd:ty, $a:expr) => {{
        let bytes: core::arch::aarch64::uint8x16_t = unsafe { core::mem::transmute($a.0) };
        let counts = unsafe { core::arch::aarch64::vcntq_u8(bytes) };
        let halves = unsafe { core::arch::aarch64::vpaddlq_u8(counts) };
        unsafe {
            Self(core::mem::transmute(core::arch::aarch64::vpaddlq_u16(
                halves,
            )))
        }
    }};
    (u32, $Simd:ty, $a:expr) => {{
        let bytes: core::arch::aarch64::uint8x16_t = unsafe { core::mem::transmute($a.0) };
        let counts = unsafe { core::arch::aarch64::vcntq_u8(bytes) };
        let halves = unsafe { core::arch::aarch64::vpaddlq_u8(counts) };
        unsafe {
            Self(core::mem::transmute(core::arch::aarch64::vpaddlq_u16(
                halves,
            )))
        }
    }};
    (s64, $Simd:ty, $a:expr) => {{
        let bytes: core::arch::aarch64::uint8x16_t = unsafe { core::mem::transmute($a.0) };
        let counts = unsafe { core::arch::aarch64::vcntq_u8(bytes) };
        let halves = unsafe { core::arch::aarch64::vpaddlq_u8(counts) };
        let words = unsafe { core::arch::aarch64::vpaddlq_u16(halves) };
        unsafe {
            Self(core::mem::transmute(core::arch::aarch64::vpaddlq_u32(
                words,
            )))
        }
    }};
    (u64, $Simd:ty, $a:expr) => {{
        let bytes: core::arch::aarch64::uint8x16_t = unsafe { core::mem::transmute($a.0) };
        let counts = unsafe { core::arch::aarch64::vcntq_u8(bytes) };
        let halves = unsafe { core::arch::aarch64::vpaddlq_u8(counts) };
        let words = unsafe { core::arch::aarch64::vpaddlq_u16(halves) };
        unsafe { Self(core::arch::aarch64::vpaddlq_u32(words)) }
    }};
}

macro_rules! neon_clz {
    ($a:expr, s8) => {
        unsafe { Self(core::arch::aarch64::vclzq_s8($a.0)) }
    };
    ($a:expr, u8) => {
        unsafe { Self(core::arch::aarch64::vclzq_u8($a.0)) }
    };
    ($a:expr, s16) => {
        unsafe { Self(core::arch::aarch64::vclzq_s16($a.0)) }
    };
    ($a:expr, u16) => {
        unsafe { Self(core::arch::aarch64::vclzq_u16($a.0)) }
    };
    ($a:expr, s32) => {
        unsafe { Self(core::arch::aarch64::vclzq_s32($a.0)) }
    };
    ($a:expr, u32) => {
        unsafe { Self(core::arch::aarch64::vclzq_u32($a.0)) }
    };
    ($a:expr, s64) => {
        $a.map(
            #[inline(always)]
            |x| {
                <<Self as $crate::CommonSimdTrait>::Scalar as $crate::NumTrait>::from_u32(
                    <i64 as $crate::IntTrait>::clz(x),
                )
            },
        )
    };
    ($a:expr, u64) => {
        $a.map(
            #[inline(always)]
            |x| {
                <<Self as $crate::CommonSimdTrait>::Scalar as $crate::NumTrait>::from_u32(
                    <u64 as $crate::IntTrait>::clz(x),
                )
            },
        )
    };
}

macro_rules! neon_ctz {
    ($a:expr, $tag:tt) => {{
        let reversed = $crate::aarch64::neon::macros::neon_bitreverse!($a, $tag);
        $crate::aarch64::neon::macros::neon_clz!(reversed, $tag)
    }};
}

macro_rules! neon_impl_clz_ctz {
    (s64) => {};
    (u64) => {};
    ($Tag:tt) => {
        #[inline(always)]
        fn clz(self) -> Self {
            $crate::aarch64::neon::macros::neon_clz!(self, $Tag)
        }
        #[inline(always)]
        fn ctz(self) -> Self {
            $crate::aarch64::neon::macros::neon_ctz!(self, $Tag)
        }
    };
}

macro_rules! neon_reduce_add {
    (s8, $a:expr) => {
        unsafe { core::arch::aarch64::vaddvq_s8($a.0) }
    };
    (s16, $a:expr) => {
        unsafe { core::arch::aarch64::vaddvq_s16($a.0) }
    };
    (s32, $a:expr) => {
        unsafe { core::arch::aarch64::vaddvq_s32($a.0) }
    };
    (s64, $a:expr) => {
        unsafe { core::arch::aarch64::vaddvq_s64($a.0) }
    };
    (u8, $a:expr) => {
        unsafe { core::arch::aarch64::vaddvq_u8($a.0) }
    };
    (u16, $a:expr) => {
        unsafe { core::arch::aarch64::vaddvq_u16($a.0) }
    };
    (u32, $a:expr) => {
        unsafe { core::arch::aarch64::vaddvq_u32($a.0) }
    };
    (u64, $a:expr) => {
        unsafe { core::arch::aarch64::vaddvq_u64($a.0) }
    };
}

macro_rules! neon_impl_reduce_minmax {
    (s64) => {};
    (u64) => {};
    (s8) => {
        #[inline(always)]
        fn reduce_min(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vminvq_s8(self.0) }
        }
        #[inline(always)]
        fn reduce_max(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vmaxvq_s8(self.0) }
        }
    };
    (s16) => {
        #[inline(always)]
        fn reduce_min(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vminvq_s16(self.0) }
        }
        #[inline(always)]
        fn reduce_max(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vmaxvq_s16(self.0) }
        }
    };
    (s32) => {
        #[inline(always)]
        fn reduce_min(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vminvq_s32(self.0) }
        }
        #[inline(always)]
        fn reduce_max(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vmaxvq_s32(self.0) }
        }
    };
    (u8) => {
        #[inline(always)]
        fn reduce_min(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vminvq_u8(self.0) }
        }
        #[inline(always)]
        fn reduce_max(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vmaxvq_u8(self.0) }
        }
    };
    (u16) => {
        #[inline(always)]
        fn reduce_min(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vminvq_u16(self.0) }
        }
        #[inline(always)]
        fn reduce_max(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vmaxvq_u16(self.0) }
        }
    };
    (u32) => {
        #[inline(always)]
        fn reduce_min(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vminvq_u32(self.0) }
        }
        #[inline(always)]
        fn reduce_max(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vmaxvq_u32(self.0) }
        }
    };
}

pub(in crate::aarch64::neon) use neon_bitreverse;
pub(in crate::aarch64::neon) use neon_bitselect;
pub(in crate::aarch64::neon) use neon_clz;
pub(in crate::aarch64::neon) use neon_ctz;
pub(in crate::aarch64::neon) use neon_impl_clz_ctz;
pub(in crate::aarch64::neon) use neon_impl_reduce_minmax;
pub(in crate::aarch64::neon) use neon_maskz_not;
pub(in crate::aarch64::neon) use neon_not_then_and;
pub(in crate::aarch64::neon) use neon_popcount;
pub(in crate::aarch64::neon) use neon_reduce_add;
