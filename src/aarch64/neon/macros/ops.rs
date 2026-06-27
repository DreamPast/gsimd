macro_rules! _impl_arith {
    (_add_sub_mul, $Simd: ty, $add:ident, $sub:ident, $mul:ident) => {
        impl core::ops::Add for $Simd {
            type Output = Self;
            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                unsafe { Self($add(self.0, rhs.0)) }
            }
        }
        impl core::ops::Sub for $Simd {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                unsafe { Self($sub(self.0, rhs.0)) }
            }
        }
        impl core::ops::Mul for $Simd {
            type Output = Self;
            #[inline(always)]
            #[allow(unused_unsafe)]
            fn mul(self, rhs: Self) -> Self {
                unsafe { Self($mul(self.0, rhs.0)) }
            }
        }
    };
    ($Simd: ty, $add:ident, $sub:ident, $mul:ident) => {
        crate::aarch64::neon::macros::_impl_arith!(_add_sub_mul, $Simd, $add, $sub, $mul);
        impl core::ops::Neg for $Simd {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self::zero() - self
            }
        }
    };
    ($Simd: ty, $add:ident, $sub:ident, $mul:ident, $neg:ident) => {
        crate::aarch64::neon::macros::_impl_arith!(_add_sub_mul, $Simd, $add, $sub, $mul);
        impl core::ops::Neg for $Simd {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                unsafe { Self($neg(self.0)) }
            }
        }
    };
}

macro_rules! _impl_compare {
    (signed, $Mask:ty, $lt:ident, $le:ident, $gt:ident, $ge:ident, $eq:ident) => {
        #[inline(always)]
        fn simd_lt(self, rhs: Self) -> Self::Mask {
            unsafe {
                let raw = $lt(self.0, rhs.0);
                <$Mask>::from_neon_raw(core::mem::transmute(raw))
            }
        }
        #[inline(always)]
        fn simd_le(self, rhs: Self) -> Self::Mask {
            unsafe {
                let raw = $le(self.0, rhs.0);
                <$Mask>::from_neon_raw(core::mem::transmute(raw))
            }
        }
        #[inline(always)]
        fn simd_gt(self, rhs: Self) -> Self::Mask {
            unsafe {
                let raw = $gt(self.0, rhs.0);
                <$Mask>::from_neon_raw(core::mem::transmute(raw))
            }
        }
        #[inline(always)]
        fn simd_ge(self, rhs: Self) -> Self::Mask {
            unsafe {
                let raw = $ge(self.0, rhs.0);
                <$Mask>::from_neon_raw(core::mem::transmute(raw))
            }
        }
        #[inline(always)]
        fn simd_eq(self, rhs: Self) -> Self::Mask {
            unsafe {
                let raw = $eq(self.0, rhs.0);
                <$Mask>::from_neon_raw(core::mem::transmute(raw))
            }
        }
        #[inline(always)]
        fn simd_ne(self, rhs: Self) -> Self::Mask {
            unsafe {
                use core::arch::aarch64::*;
                let raw = $eq(self.0, rhs.0);
                let raw_u8: uint8x16_t = core::mem::transmute(raw);
                let not_raw = vmvnq_u8(raw_u8);
                <$Mask>::from_neon_raw(core::mem::transmute(not_raw))
            }
        }
    };
    (unsigned, $Mask:ty, $lt:ident, $le:ident, $gt:ident, $ge:ident, $eq:ident) => {
        #[inline(always)]
        fn simd_lt(self, rhs: Self) -> Self::Mask {
            unsafe {
                let raw = $lt(self.0, rhs.0);
                <$Mask>::from_neon_raw(core::mem::transmute(raw))
            }
        }
        #[inline(always)]
        fn simd_le(self, rhs: Self) -> Self::Mask {
            unsafe {
                let raw = $le(self.0, rhs.0);
                <$Mask>::from_neon_raw(core::mem::transmute(raw))
            }
        }
        #[inline(always)]
        fn simd_gt(self, rhs: Self) -> Self::Mask {
            unsafe {
                let raw = $gt(self.0, rhs.0);
                <$Mask>::from_neon_raw(core::mem::transmute(raw))
            }
        }
        #[inline(always)]
        fn simd_ge(self, rhs: Self) -> Self::Mask {
            unsafe {
                let raw = $ge(self.0, rhs.0);
                <$Mask>::from_neon_raw(core::mem::transmute(raw))
            }
        }
        #[inline(always)]
        fn simd_eq(self, rhs: Self) -> Self::Mask {
            unsafe {
                let raw = $eq(self.0, rhs.0);
                <$Mask>::from_neon_raw(core::mem::transmute(raw))
            }
        }
        #[inline(always)]
        fn simd_ne(self, rhs: Self) -> Self::Mask {
            unsafe {
                use core::arch::aarch64::*;
                let raw = $eq(self.0, rhs.0);
                let raw_u8: uint8x16_t = core::mem::transmute(raw);
                let not_raw = vmvnq_u8(raw_u8);
                <$Mask>::from_neon_raw(core::mem::transmute(not_raw))
            }
        }
    };
}

macro_rules! neon_shl {
    ($value:expr, $count:expr, s8) => {{ core::arch::aarch64::vshlq_s8($value, $count) }};
    ($value:expr, $count:expr, s16) => {{ core::arch::aarch64::vshlq_s16($value, $count) }};
    ($value:expr, $count:expr, s32) => {{ core::arch::aarch64::vshlq_s32($value, $count) }};
    ($value:expr, $count:expr, s64) => {{ core::arch::aarch64::vshlq_s64($value, $count) }};
    ($value:expr, $count:expr, u8) => {{ core::arch::aarch64::vshlq_u8($value, core::arch::aarch64::vreinterpretq_s8_u8($count)) }};
    ($value:expr, $count:expr, u16) => {{ core::arch::aarch64::vshlq_u16($value, core::arch::aarch64::vreinterpretq_s16_u16($count)) }};
    ($value:expr, $count:expr, u32) => {{ core::arch::aarch64::vshlq_u32($value, core::arch::aarch64::vreinterpretq_s32_u32($count)) }};
    ($value:expr, $count:expr, u64) => {{ core::arch::aarch64::vshlq_u64($value, core::arch::aarch64::vreinterpretq_s64_u64($count)) }};
}
pub(in crate::aarch64::neon) use neon_shl;

macro_rules! neon_shr {
    ($value:expr, $count:expr, s8) => {{ core::arch::aarch64::vshlq_s8($value, core::arch::aarch64::vnegq_s8($count)) }};
    ($value:expr, $count:expr, s16) => {{ core::arch::aarch64::vshlq_s16($value, core::arch::aarch64::vnegq_s16($count)) }};
    ($value:expr, $count:expr, s32) => {{ core::arch::aarch64::vshlq_s32($value, core::arch::aarch64::vnegq_s32($count)) }};
    ($value:expr, $count:expr, s64) => {{ core::arch::aarch64::vshlq_s64($value, core::arch::aarch64::vnegq_s64($count)) }};
    ($value:expr, $count:expr, u8) => {{
        core::arch::aarch64::vshlq_u8(
            $value,
            core::arch::aarch64::vnegq_s8(core::arch::aarch64::vreinterpretq_s8_u8($count)),
        )
    }};
    ($value:expr, $count:expr, u16) => {{
        core::arch::aarch64::vshlq_u16(
            $value,
            core::arch::aarch64::vnegq_s16(core::arch::aarch64::vreinterpretq_s16_u16($count)),
        )
    }};
    ($value:expr, $count:expr, u32) => {{
        core::arch::aarch64::vshlq_u32(
            $value,
            core::arch::aarch64::vnegq_s32(core::arch::aarch64::vreinterpretq_s32_u32($count)),
        )
    }};
    ($value:expr, $count:expr, u64) => {{
        core::arch::aarch64::vshlq_u64(
            $value,
            core::arch::aarch64::vnegq_s64(core::arch::aarch64::vreinterpretq_s64_u64($count)),
        )
    }};
}
pub(in crate::aarch64::neon) use neon_shr;

macro_rules! neon_shl_same {
    (u8, $a:expr, $count:expr) => {{
        unsafe {
            match $count {
                0 => Self($a),
                1 => Self(core::arch::aarch64::vshlq_n_u8::<1>($a)),
                2 => Self(core::arch::aarch64::vshlq_n_u8::<2>($a)),
                3 => Self(core::arch::aarch64::vshlq_n_u8::<3>($a)),
                4 => Self(core::arch::aarch64::vshlq_n_u8::<4>($a)),
                5 => Self(core::arch::aarch64::vshlq_n_u8::<5>($a)),
                6 => Self(core::arch::aarch64::vshlq_n_u8::<6>($a)),
                7 => Self(core::arch::aarch64::vshlq_n_u8::<7>($a)),
                _ => unreachable!(),
            }
        }
    }};
    (u32, $a:expr, $count:expr) => {{
        unsafe {
            match $count {
                0 => Self($a),
                1 => Self(core::arch::aarch64::vshlq_n_u32::<1>($a)),
                2 => Self(core::arch::aarch64::vshlq_n_u32::<2>($a)),
                3 => Self(core::arch::aarch64::vshlq_n_u32::<3>($a)),
                4 => Self(core::arch::aarch64::vshlq_n_u32::<4>($a)),
                5 => Self(core::arch::aarch64::vshlq_n_u32::<5>($a)),
                6 => Self(core::arch::aarch64::vshlq_n_u32::<6>($a)),
                7 => Self(core::arch::aarch64::vshlq_n_u32::<7>($a)),
                8 => Self(core::arch::aarch64::vshlq_n_u32::<8>($a)),
                9 => Self(core::arch::aarch64::vshlq_n_u32::<9>($a)),
                10 => Self(core::arch::aarch64::vshlq_n_u32::<10>($a)),
                11 => Self(core::arch::aarch64::vshlq_n_u32::<11>($a)),
                12 => Self(core::arch::aarch64::vshlq_n_u32::<12>($a)),
                13 => Self(core::arch::aarch64::vshlq_n_u32::<13>($a)),
                14 => Self(core::arch::aarch64::vshlq_n_u32::<14>($a)),
                15 => Self(core::arch::aarch64::vshlq_n_u32::<15>($a)),
                16 => Self(core::arch::aarch64::vshlq_n_u32::<16>($a)),
                17 => Self(core::arch::aarch64::vshlq_n_u32::<17>($a)),
                18 => Self(core::arch::aarch64::vshlq_n_u32::<18>($a)),
                19 => Self(core::arch::aarch64::vshlq_n_u32::<19>($a)),
                20 => Self(core::arch::aarch64::vshlq_n_u32::<20>($a)),
                21 => Self(core::arch::aarch64::vshlq_n_u32::<21>($a)),
                22 => Self(core::arch::aarch64::vshlq_n_u32::<22>($a)),
                23 => Self(core::arch::aarch64::vshlq_n_u32::<23>($a)),
                24 => Self(core::arch::aarch64::vshlq_n_u32::<24>($a)),
                25 => Self(core::arch::aarch64::vshlq_n_u32::<25>($a)),
                26 => Self(core::arch::aarch64::vshlq_n_u32::<26>($a)),
                27 => Self(core::arch::aarch64::vshlq_n_u32::<27>($a)),
                28 => Self(core::arch::aarch64::vshlq_n_u32::<28>($a)),
                29 => Self(core::arch::aarch64::vshlq_n_u32::<29>($a)),
                30 => Self(core::arch::aarch64::vshlq_n_u32::<30>($a)),
                31 => Self(core::arch::aarch64::vshlq_n_u32::<31>($a)),
                _ => unreachable!(),
            }
        }
    }};
    ($Tag:tt, $a:expr, $count:expr) => {{
        Self($a)
            << Self::splat(
                <<Self as $crate::CommonSimdTrait>::Scalar as $crate::NumTrait>::from_usize($count),
            )
    }};
}

macro_rules! neon_shr_same {
    (u16, $a:expr, $count:expr) => {{
        unsafe {
            match $count {
                0 => Self($a),
                1 => Self(core::arch::aarch64::vshrq_n_u16::<1>($a)),
                2 => Self(core::arch::aarch64::vshrq_n_u16::<2>($a)),
                3 => Self(core::arch::aarch64::vshrq_n_u16::<3>($a)),
                4 => Self(core::arch::aarch64::vshrq_n_u16::<4>($a)),
                5 => Self(core::arch::aarch64::vshrq_n_u16::<5>($a)),
                6 => Self(core::arch::aarch64::vshrq_n_u16::<6>($a)),
                7 => Self(core::arch::aarch64::vshrq_n_u16::<7>($a)),
                8 => Self(core::arch::aarch64::vshrq_n_u16::<8>($a)),
                9 => Self(core::arch::aarch64::vshrq_n_u16::<9>($a)),
                10 => Self(core::arch::aarch64::vshrq_n_u16::<10>($a)),
                11 => Self(core::arch::aarch64::vshrq_n_u16::<11>($a)),
                12 => Self(core::arch::aarch64::vshrq_n_u16::<12>($a)),
                13 => Self(core::arch::aarch64::vshrq_n_u16::<13>($a)),
                14 => Self(core::arch::aarch64::vshrq_n_u16::<14>($a)),
                15 => Self(core::arch::aarch64::vshrq_n_u16::<15>($a)),
                _ => unreachable!(),
            }
        }
    }};
    (u32, $a:expr, $count:expr) => {{
        unsafe {
            match $count {
                0 => Self($a),
                1 => Self(core::arch::aarch64::vshrq_n_u32::<1>($a)),
                2 => Self(core::arch::aarch64::vshrq_n_u32::<2>($a)),
                3 => Self(core::arch::aarch64::vshrq_n_u32::<3>($a)),
                4 => Self(core::arch::aarch64::vshrq_n_u32::<4>($a)),
                5 => Self(core::arch::aarch64::vshrq_n_u32::<5>($a)),
                6 => Self(core::arch::aarch64::vshrq_n_u32::<6>($a)),
                7 => Self(core::arch::aarch64::vshrq_n_u32::<7>($a)),
                8 => Self(core::arch::aarch64::vshrq_n_u32::<8>($a)),
                9 => Self(core::arch::aarch64::vshrq_n_u32::<9>($a)),
                10 => Self(core::arch::aarch64::vshrq_n_u32::<10>($a)),
                11 => Self(core::arch::aarch64::vshrq_n_u32::<11>($a)),
                12 => Self(core::arch::aarch64::vshrq_n_u32::<12>($a)),
                13 => Self(core::arch::aarch64::vshrq_n_u32::<13>($a)),
                14 => Self(core::arch::aarch64::vshrq_n_u32::<14>($a)),
                15 => Self(core::arch::aarch64::vshrq_n_u32::<15>($a)),
                16 => Self(core::arch::aarch64::vshrq_n_u32::<16>($a)),
                17 => Self(core::arch::aarch64::vshrq_n_u32::<17>($a)),
                18 => Self(core::arch::aarch64::vshrq_n_u32::<18>($a)),
                19 => Self(core::arch::aarch64::vshrq_n_u32::<19>($a)),
                20 => Self(core::arch::aarch64::vshrq_n_u32::<20>($a)),
                21 => Self(core::arch::aarch64::vshrq_n_u32::<21>($a)),
                22 => Self(core::arch::aarch64::vshrq_n_u32::<22>($a)),
                23 => Self(core::arch::aarch64::vshrq_n_u32::<23>($a)),
                24 => Self(core::arch::aarch64::vshrq_n_u32::<24>($a)),
                25 => Self(core::arch::aarch64::vshrq_n_u32::<25>($a)),
                26 => Self(core::arch::aarch64::vshrq_n_u32::<26>($a)),
                27 => Self(core::arch::aarch64::vshrq_n_u32::<27>($a)),
                28 => Self(core::arch::aarch64::vshrq_n_u32::<28>($a)),
                29 => Self(core::arch::aarch64::vshrq_n_u32::<29>($a)),
                30 => Self(core::arch::aarch64::vshrq_n_u32::<30>($a)),
                31 => Self(core::arch::aarch64::vshrq_n_u32::<31>($a)),
                _ => unreachable!(),
            }
        }
    }};
    ($Tag:tt, $a:expr, $count:expr) => {{
        Self($a)
            >> Self::splat(
                <<Self as $crate::CommonSimdTrait>::Scalar as $crate::NumTrait>::from_usize($count),
            )
    }};
}

macro_rules! _impl_bitop {
    ($Simd: ty, $Tag:tt) => {
        impl core::ops::BitAnd for $Simd {
            type Output = Self;
            #[inline(always)]
            fn bitand(self, rhs: Self) -> Self {
                unsafe {
                    let a: uint8x16_t = core::mem::transmute(self.0);
                    let b: uint8x16_t = core::mem::transmute(rhs.0);
                    Self(core::mem::transmute(core::arch::aarch64::vandq_u8(a, b)))
                }
            }
        }
        impl core::ops::BitOr for $Simd {
            type Output = Self;
            #[inline(always)]
            fn bitor(self, rhs: Self) -> Self {
                unsafe {
                    let a: uint8x16_t = core::mem::transmute(self.0);
                    let b: uint8x16_t = core::mem::transmute(rhs.0);
                    Self(core::mem::transmute(core::arch::aarch64::vorrq_u8(a, b)))
                }
            }
        }
        impl core::ops::BitXor for $Simd {
            type Output = Self;
            #[inline(always)]
            fn bitxor(self, rhs: Self) -> Self {
                unsafe {
                    let a: uint8x16_t = core::mem::transmute(self.0);
                    let b: uint8x16_t = core::mem::transmute(rhs.0);
                    Self(core::mem::transmute(core::arch::aarch64::veorq_u8(a, b)))
                }
            }
        }
        impl core::ops::Not for $Simd {
            type Output = Self;
            #[inline(always)]
            fn not(self) -> Self {
                unsafe {
                    let a: uint8x16_t = core::mem::transmute(self.0);
                    Self(core::mem::transmute(core::arch::aarch64::vmvnq_u8(a)))
                }
            }
        }

        impl core::ops::Shl for $Simd {
            type Output = Self;
            #[inline(always)]
            fn shl(self, rhs: Self) -> Self {
                unsafe {
                    Self($crate::aarch64::neon::macros::neon_shl!(
                        self.0, rhs.0, $Tag
                    ))
                }
            }
        }
        impl core::ops::Shr for $Simd {
            type Output = Self;
            #[inline(always)]
            fn shr(self, rhs: Self) -> Self {
                unsafe {
                    Self($crate::aarch64::neon::macros::neon_shr!(
                        self.0, rhs.0, $Tag
                    ))
                }
            }
        }
    };
}

pub(in crate::aarch64::neon) use _impl_arith;
pub(in crate::aarch64::neon) use _impl_bitop;
pub(in crate::aarch64::neon) use _impl_compare;
pub(in crate::aarch64::neon) use neon_shl_same;
pub(in crate::aarch64::neon) use neon_shr_same;
