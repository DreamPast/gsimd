macro_rules! neon_shuffle_control {
    ($indices:expr, s8) => {{
        let local = core::arch::aarch64::vandq_s8($indices, core::arch::aarch64::vdupq_n_s8(15));
        core::arch::aarch64::vreinterpretq_u8_s8(local)
    }};
    ($indices:expr, u8) => {
        $crate::aarch64::neon::macros::neon_shuffle_control!($indices, s8)
    };
    ($indices:expr, s16) => {{
        let local = core::arch::aarch64::vandq_s16($indices, core::arch::aarch64::vdupq_n_s16(7));
        let base =
            core::arch::aarch64::vmulq_n_s16(core::arch::aarch64::vshlq_n_s16::<1>(local), 0x0101);
        let offsets = core::arch::aarch64::vreinterpretq_u8_u64(core::arch::aarch64::vcombine_u64(
            core::arch::aarch64::vcreate_u64(0x0100_0100_0100_0100),
            core::arch::aarch64::vcreate_u64(0x0100_0100_0100_0100),
        ));
        core::arch::aarch64::vaddq_u8(core::arch::aarch64::vreinterpretq_u8_s16(base), offsets)
    }};
    ($indices:expr, u16) => {
        $crate::aarch64::neon::macros::neon_shuffle_control!($indices, s16)
    };
    ($indices:expr, s32) => {{
        let local = core::arch::aarch64::vandq_s32($indices, core::arch::aarch64::vdupq_n_s32(3));
        let base = core::arch::aarch64::vmulq_n_s32(
            core::arch::aarch64::vshlq_n_s32::<2>(local),
            0x0101_0101,
        );
        let offsets = core::arch::aarch64::vreinterpretq_u8_u64(core::arch::aarch64::vcombine_u64(
            core::arch::aarch64::vcreate_u64(0x0302_0100_0302_0100),
            core::arch::aarch64::vcreate_u64(0x0302_0100_0302_0100),
        ));
        core::arch::aarch64::vaddq_u8(core::arch::aarch64::vreinterpretq_u8_s32(base), offsets)
    }};
    ($indices:expr, u32) => {
        $crate::aarch64::neon::macros::neon_shuffle_control!($indices, s32)
    };
    ($indices:expr, f32) => {
        $crate::aarch64::neon::macros::neon_shuffle_control!($indices, s32)
    };
    ($indices:expr, s64) => {{
        let local = core::arch::aarch64::vandq_s64($indices, core::arch::aarch64::vdupq_n_s64(1));
        let lane1_mask = core::arch::aarch64::vceqq_s64(local, core::arch::aarch64::vdupq_n_s64(1));
        let lane0 = core::arch::aarch64::vreinterpretq_u8_u64(core::arch::aarch64::vcombine_u64(
            core::arch::aarch64::vcreate_u64(0x0706_0504_0302_0100),
            core::arch::aarch64::vcreate_u64(0x0706_0504_0302_0100),
        ));
        let lane1 = core::arch::aarch64::vreinterpretq_u8_u64(core::arch::aarch64::vcombine_u64(
            core::arch::aarch64::vcreate_u64(0x0f0e_0d0c_0b0a_0908),
            core::arch::aarch64::vcreate_u64(0x0f0e_0d0c_0b0a_0908),
        ));
        core::arch::aarch64::vbslq_u8(
            core::arch::aarch64::vreinterpretq_u8_u64(lane1_mask),
            lane1,
            lane0,
        )
    }};
    ($indices:expr, u64) => {
        $crate::aarch64::neon::macros::neon_shuffle_control!($indices, s64)
    };
    ($indices:expr, f64) => {
        $crate::aarch64::neon::macros::neon_shuffle_control!($indices, s64)
    };
}

macro_rules! neon_shuffle {
    ($value:expr, $indices:expr, $tag:tt) => {{
        let table: core::arch::aarch64::uint8x16_t = core::mem::transmute($value);
        let control = $crate::aarch64::neon::macros::neon_shuffle_control!($indices, $tag);
        core::mem::transmute(core::arch::aarch64::vqtbl1q_u8(table, control))
    }};
}

macro_rules! neon_shuffle_between {
    ($lhs:expr, $indices:expr, $rhs:expr, $tag:tt) => {{
        let table = core::arch::aarch64::uint8x16x2_t(
            core::mem::transmute($lhs),
            core::mem::transmute($rhs),
        );
        let control = $crate::aarch64::neon::macros::neon_shuffle_control!($indices, $tag);
        core::mem::transmute(core::arch::aarch64::vqtbl2q_u8(table, control))
    }};
}

macro_rules! _neon_reverse {
    ($v:expr, s8) => {
        unsafe {
            let rev = core::arch::aarch64::vrev64q_s8($v);
            core::arch::aarch64::vextq_s8::<8>(rev, rev)
        }
    };
    ($v:expr, u8) => {
        unsafe {
            let rev = core::arch::aarch64::vrev64q_u8($v);
            core::arch::aarch64::vextq_u8::<8>(rev, rev)
        }
    };
    ($v:expr, s16) => {
        unsafe {
            let rev = core::arch::aarch64::vrev64q_s16($v);
            core::arch::aarch64::vextq_s16::<4>(rev, rev)
        }
    };
    ($v:expr, u16) => {
        unsafe {
            let rev = core::arch::aarch64::vrev64q_u16($v);
            core::arch::aarch64::vextq_u16::<4>(rev, rev)
        }
    };
    ($v:expr, s32) => {
        unsafe {
            let rev = core::arch::aarch64::vrev64q_s32($v);
            core::arch::aarch64::vextq_s32::<2>(rev, rev)
        }
    };
    ($v:expr, u32) => {
        unsafe {
            let rev = core::arch::aarch64::vrev64q_u32($v);
            core::arch::aarch64::vextq_u32::<2>(rev, rev)
        }
    };
    ($v:expr, f32) => {
        unsafe {
            let rev = core::arch::aarch64::vrev64q_f32($v);
            core::arch::aarch64::vextq_f32::<2>(rev, rev)
        }
    };
    ($v:expr, s64) => {{ unsafe { core::arch::aarch64::vextq_s64::<1>($v, $v) } }};
    ($v:expr, u64) => {{ unsafe { core::arch::aarch64::vextq_u64::<1>($v, $v) } }};
    ($v:expr, f64) => {{ unsafe { core::arch::aarch64::vextq_f64::<1>($v, $v) } }};
}

macro_rules! _neon_rotate_left {
    ($v:expr, s8, $offset:expr) => {{
        match $offset % 16 {
            0 => $v,
            1 => unsafe { core::arch::aarch64::vextq_s8::<1>($v, $v) },
            2 => unsafe { core::arch::aarch64::vextq_s8::<2>($v, $v) },
            3 => unsafe { core::arch::aarch64::vextq_s8::<3>($v, $v) },
            4 => unsafe { core::arch::aarch64::vextq_s8::<4>($v, $v) },
            5 => unsafe { core::arch::aarch64::vextq_s8::<5>($v, $v) },
            6 => unsafe { core::arch::aarch64::vextq_s8::<6>($v, $v) },
            7 => unsafe { core::arch::aarch64::vextq_s8::<7>($v, $v) },
            8 => unsafe { core::arch::aarch64::vextq_s8::<8>($v, $v) },
            9 => unsafe { core::arch::aarch64::vextq_s8::<9>($v, $v) },
            10 => unsafe { core::arch::aarch64::vextq_s8::<10>($v, $v) },
            11 => unsafe { core::arch::aarch64::vextq_s8::<11>($v, $v) },
            12 => unsafe { core::arch::aarch64::vextq_s8::<12>($v, $v) },
            13 => unsafe { core::arch::aarch64::vextq_s8::<13>($v, $v) },
            14 => unsafe { core::arch::aarch64::vextq_s8::<14>($v, $v) },
            15 => unsafe { core::arch::aarch64::vextq_s8::<15>($v, $v) },
            _ => unreachable!(),
        }
    }};
    ($v:expr, u8, $offset:expr) => {{
        match $offset % 16 {
            0 => $v,
            1 => unsafe { core::arch::aarch64::vextq_u8::<1>($v, $v) },
            2 => unsafe { core::arch::aarch64::vextq_u8::<2>($v, $v) },
            3 => unsafe { core::arch::aarch64::vextq_u8::<3>($v, $v) },
            4 => unsafe { core::arch::aarch64::vextq_u8::<4>($v, $v) },
            5 => unsafe { core::arch::aarch64::vextq_u8::<5>($v, $v) },
            6 => unsafe { core::arch::aarch64::vextq_u8::<6>($v, $v) },
            7 => unsafe { core::arch::aarch64::vextq_u8::<7>($v, $v) },
            8 => unsafe { core::arch::aarch64::vextq_u8::<8>($v, $v) },
            9 => unsafe { core::arch::aarch64::vextq_u8::<9>($v, $v) },
            10 => unsafe { core::arch::aarch64::vextq_u8::<10>($v, $v) },
            11 => unsafe { core::arch::aarch64::vextq_u8::<11>($v, $v) },
            12 => unsafe { core::arch::aarch64::vextq_u8::<12>($v, $v) },
            13 => unsafe { core::arch::aarch64::vextq_u8::<13>($v, $v) },
            14 => unsafe { core::arch::aarch64::vextq_u8::<14>($v, $v) },
            15 => unsafe { core::arch::aarch64::vextq_u8::<15>($v, $v) },
            _ => unreachable!(),
        }
    }};
    ($v:expr, s16, $offset:expr) => {{
        match $offset % 8 {
            0 => $v,
            1 => unsafe { core::arch::aarch64::vextq_s16::<1>($v, $v) },
            2 => unsafe { core::arch::aarch64::vextq_s16::<2>($v, $v) },
            3 => unsafe { core::arch::aarch64::vextq_s16::<3>($v, $v) },
            4 => unsafe { core::arch::aarch64::vextq_s16::<4>($v, $v) },
            5 => unsafe { core::arch::aarch64::vextq_s16::<5>($v, $v) },
            6 => unsafe { core::arch::aarch64::vextq_s16::<6>($v, $v) },
            7 => unsafe { core::arch::aarch64::vextq_s16::<7>($v, $v) },
            _ => unreachable!(),
        }
    }};
    ($v:expr, u16, $offset:expr) => {{
        match $offset % 8 {
            0 => $v,
            1 => unsafe { core::arch::aarch64::vextq_u16::<1>($v, $v) },
            2 => unsafe { core::arch::aarch64::vextq_u16::<2>($v, $v) },
            3 => unsafe { core::arch::aarch64::vextq_u16::<3>($v, $v) },
            4 => unsafe { core::arch::aarch64::vextq_u16::<4>($v, $v) },
            5 => unsafe { core::arch::aarch64::vextq_u16::<5>($v, $v) },
            6 => unsafe { core::arch::aarch64::vextq_u16::<6>($v, $v) },
            7 => unsafe { core::arch::aarch64::vextq_u16::<7>($v, $v) },
            _ => unreachable!(),
        }
    }};
    ($v:expr, s32, $offset:expr) => {{
        match $offset % 4 {
            0 => $v,
            1 => unsafe { core::arch::aarch64::vextq_s32::<1>($v, $v) },
            2 => unsafe { core::arch::aarch64::vextq_s32::<2>($v, $v) },
            3 => unsafe { core::arch::aarch64::vextq_s32::<3>($v, $v) },
            _ => unreachable!(),
        }
    }};
    ($v:expr, u32, $offset:expr) => {{
        match $offset % 4 {
            0 => $v,
            1 => unsafe { core::arch::aarch64::vextq_u32::<1>($v, $v) },
            2 => unsafe { core::arch::aarch64::vextq_u32::<2>($v, $v) },
            3 => unsafe { core::arch::aarch64::vextq_u32::<3>($v, $v) },
            _ => unreachable!(),
        }
    }};
    ($v:expr, f32, $offset:expr) => {{
        match $offset % 4 {
            0 => $v,
            1 => unsafe { core::arch::aarch64::vextq_f32::<1>($v, $v) },
            2 => unsafe { core::arch::aarch64::vextq_f32::<2>($v, $v) },
            3 => unsafe { core::arch::aarch64::vextq_f32::<3>($v, $v) },
            _ => unreachable!(),
        }
    }};
    ($v:expr, s64, $offset:expr) => {{
        match $offset % 2 {
            0 => $v,
            1 => unsafe { core::arch::aarch64::vextq_s64::<1>($v, $v) },
            _ => unreachable!(),
        }
    }};
    ($v:expr, u64, $offset:expr) => {{
        match $offset % 2 {
            0 => $v,
            1 => unsafe { core::arch::aarch64::vextq_u64::<1>($v, $v) },
            _ => unreachable!(),
        }
    }};
    ($v:expr, f64, $offset:expr) => {{
        match $offset % 2 {
            0 => $v,
            1 => unsafe { core::arch::aarch64::vextq_f64::<1>($v, $v) },
            _ => unreachable!(),
        }
    }};
}

macro_rules! _neon_rotate_right {
    ($v:expr, $tag:tt, $lanes:expr, $offset:expr) => {
        $crate::aarch64::neon::macros::_neon_rotate_left!(
            $v,
            $tag,
            ($lanes - ($offset % $lanes)) % $lanes
        )
    };
}

macro_rules! _neon_interleave_lo {
    ($v1:expr, $v2:expr, s8) => {
        unsafe { core::arch::aarch64::vzip1q_s8($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u8) => {
        unsafe { core::arch::aarch64::vzip1q_u8($v1, $v2) }
    };
    ($v1:expr, $v2:expr, s16) => {
        unsafe { core::arch::aarch64::vzip1q_s16($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u16) => {
        unsafe { core::arch::aarch64::vzip1q_u16($v1, $v2) }
    };
    ($v1:expr, $v2:expr, s32) => {
        unsafe { core::arch::aarch64::vzip1q_s32($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u32) => {
        unsafe { core::arch::aarch64::vzip1q_u32($v1, $v2) }
    };
    ($v1:expr, $v2:expr, f32) => {
        unsafe { core::arch::aarch64::vzip1q_f32($v1, $v2) }
    };
    ($v1:expr, $v2:expr, s64) => {
        unsafe { core::arch::aarch64::vzip1q_s64($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u64) => {
        unsafe { core::arch::aarch64::vzip1q_u64($v1, $v2) }
    };
    ($v1:expr, $v2:expr, f64) => {
        unsafe { core::arch::aarch64::vzip1q_f64($v1, $v2) }
    };
}

macro_rules! _neon_interleave_hi {
    ($v1:expr, $v2:expr, s8) => {
        unsafe { core::arch::aarch64::vzip2q_s8($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u8) => {
        unsafe { core::arch::aarch64::vzip2q_u8($v1, $v2) }
    };
    ($v1:expr, $v2:expr, s16) => {
        unsafe { core::arch::aarch64::vzip2q_s16($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u16) => {
        unsafe { core::arch::aarch64::vzip2q_u16($v1, $v2) }
    };
    ($v1:expr, $v2:expr, s32) => {
        unsafe { core::arch::aarch64::vzip2q_s32($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u32) => {
        unsafe { core::arch::aarch64::vzip2q_u32($v1, $v2) }
    };
    ($v1:expr, $v2:expr, f32) => {
        unsafe { core::arch::aarch64::vzip2q_f32($v1, $v2) }
    };
    ($v1:expr, $v2:expr, s64) => {
        unsafe { core::arch::aarch64::vzip2q_s64($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u64) => {
        unsafe { core::arch::aarch64::vzip2q_u64($v1, $v2) }
    };
    ($v1:expr, $v2:expr, f64) => {
        unsafe { core::arch::aarch64::vzip2q_f64($v1, $v2) }
    };
}

macro_rules! _neon_deinterleave_a {
    ($v1:expr, $v2:expr, s8) => {
        unsafe { core::arch::aarch64::vuzp1q_s8($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u8) => {
        unsafe { core::arch::aarch64::vuzp1q_u8($v1, $v2) }
    };
    ($v1:expr, $v2:expr, s16) => {
        unsafe { core::arch::aarch64::vuzp1q_s16($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u16) => {
        unsafe { core::arch::aarch64::vuzp1q_u16($v1, $v2) }
    };
    ($v1:expr, $v2:expr, s32) => {
        unsafe { core::arch::aarch64::vuzp1q_s32($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u32) => {
        unsafe { core::arch::aarch64::vuzp1q_u32($v1, $v2) }
    };
    ($v1:expr, $v2:expr, f32) => {
        unsafe { core::arch::aarch64::vuzp1q_f32($v1, $v2) }
    };
    ($v1:expr, $v2:expr, s64) => {
        unsafe { core::arch::aarch64::vuzp1q_s64($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u64) => {
        unsafe { core::arch::aarch64::vuzp1q_u64($v1, $v2) }
    };
    ($v1:expr, $v2:expr, f64) => {
        unsafe { core::arch::aarch64::vuzp1q_f64($v1, $v2) }
    };
}

macro_rules! _neon_deinterleave_b {
    ($v1:expr, $v2:expr, s8) => {
        unsafe { core::arch::aarch64::vuzp2q_s8($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u8) => {
        unsafe { core::arch::aarch64::vuzp2q_u8($v1, $v2) }
    };
    ($v1:expr, $v2:expr, s16) => {
        unsafe { core::arch::aarch64::vuzp2q_s16($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u16) => {
        unsafe { core::arch::aarch64::vuzp2q_u16($v1, $v2) }
    };
    ($v1:expr, $v2:expr, s32) => {
        unsafe { core::arch::aarch64::vuzp2q_s32($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u32) => {
        unsafe { core::arch::aarch64::vuzp2q_u32($v1, $v2) }
    };
    ($v1:expr, $v2:expr, f32) => {
        unsafe { core::arch::aarch64::vuzp2q_f32($v1, $v2) }
    };
    ($v1:expr, $v2:expr, s64) => {
        unsafe { core::arch::aarch64::vuzp2q_s64($v1, $v2) }
    };
    ($v1:expr, $v2:expr, u64) => {
        unsafe { core::arch::aarch64::vuzp2q_u64($v1, $v2) }
    };
    ($v1:expr, $v2:expr, f64) => {
        unsafe { core::arch::aarch64::vuzp2q_f64($v1, $v2) }
    };
}

macro_rules! impl_neon_narrow {
    ($Wide:ty, $Narrow:ty, [$trunc_low:ident, $trunc_high:ident], [$sat_low:ident, $sat_high:ident]) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe { <$Narrow>::from($trunc_high($trunc_low(self.0), hi.0)) }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe { <$Narrow>::from($sat_high($sat_low(self.0), hi.0)) }
            }
        }
    };
}

pub(in crate::aarch64::neon) use _neon_deinterleave_a;
pub(in crate::aarch64::neon) use _neon_deinterleave_b;
pub(in crate::aarch64::neon) use _neon_interleave_hi;
pub(in crate::aarch64::neon) use _neon_interleave_lo;
pub(in crate::aarch64::neon) use _neon_reverse;
pub(in crate::aarch64::neon) use _neon_rotate_left;
pub(in crate::aarch64::neon) use _neon_rotate_right;
pub(in crate::aarch64::neon) use impl_neon_narrow;
pub(in crate::aarch64::neon) use neon_shuffle;
pub(in crate::aarch64::neon) use neon_shuffle_between;
pub(in crate::aarch64::neon) use neon_shuffle_control;
