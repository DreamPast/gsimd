macro_rules! _impl_arith {
    (_add_sub_mul, $Simd: ty, $add:ident, $sub:ident, $mul:ident) => {
        impl core::ops::Add for $Simd {
            type Output = Self;
            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                Self($add(self.0, rhs.0))
            }
        }
        impl core::ops::Sub for $Simd {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                Self($sub(self.0, rhs.0))
            }
        }
        impl core::ops::Mul for $Simd {
            type Output = Self;
            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                Self($mul(self.0, rhs.0))
            }
        }
    };
    ($Simd: ty, $add:ident, $sub:ident, $mul:ident) => {
        crate::wasm32::simd128::macros::_impl_arith!(_add_sub_mul, $Simd, $add, $sub, $mul);
        impl core::ops::Neg for $Simd {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self::zero() - self
            }
        }
    };
    ($Simd: ty, $add:ident, $sub:ident, $mul:ident, $neg: ident) => {
        crate::wasm32::simd128::macros::_impl_arith!(_add_sub_mul, $Simd, $add, $sub, $mul);
        impl core::ops::Neg for $Simd {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self($neg(self.0))
            }
        }
    };
}

macro_rules! _impl_compare {
    ($Mask:ty, $lt:ident, $le:ident, $gt:ident, $ge:ident, $eq:ident, $ne:ident) => {
        #[inline(always)]
        fn simd_lt(self, rhs: Self) -> Self::Mask {
            <$Mask>::from_v128($lt(self.0, rhs.0))
        }
        #[inline(always)]
        fn simd_le(self, rhs: Self) -> Self::Mask {
            <$Mask>::from_v128($le(self.0, rhs.0))
        }
        #[inline(always)]
        fn simd_gt(self, rhs: Self) -> Self::Mask {
            <$Mask>::from_v128($gt(self.0, rhs.0))
        }
        #[inline(always)]
        fn simd_ge(self, rhs: Self) -> Self::Mask {
            <$Mask>::from_v128($ge(self.0, rhs.0))
        }
        #[inline(always)]
        fn simd_eq(self, rhs: Self) -> Self::Mask {
            <$Mask>::from_v128($eq(self.0, rhs.0))
        }
        #[inline(always)]
        fn simd_ne(self, rhs: Self) -> Self::Mask {
            <$Mask>::from_v128($ne(self.0, rhs.0))
        }
    };
}

macro_rules! _impl_bitop {
    ($Simd: ty) => {
        impl core::ops::BitAnd for $Simd {
            type Output = Self;
            #[inline(always)]
            fn bitand(self, rhs: Self) -> Self {
                Self(v128_and(self.0, rhs.0))
            }
        }
        impl core::ops::BitOr for $Simd {
            type Output = Self;
            #[inline(always)]
            fn bitor(self, rhs: Self) -> Self {
                Self(v128_or(self.0, rhs.0))
            }
        }
        impl core::ops::BitXor for $Simd {
            type Output = Self;
            #[inline(always)]
            fn bitxor(self, rhs: Self) -> Self {
                Self(v128_xor(self.0, rhs.0))
            }
        }
        impl core::ops::Not for $Simd {
            type Output = Self;
            #[inline(always)]
            fn not(self) -> Self {
                Self(v128_not(self.0))
            }
        }

        impl core::ops::Shl for $Simd {
            type Output = Self;
            #[inline(always)]
            fn shl(self, rhs: Self) -> Self {
                self.zip_map(
                    rhs,
                    #[inline(always)]
                    |x, y| unsafe { x.unchecked_shl(y as u32) },
                )
            }
        }
        impl core::ops::Shr for $Simd {
            type Output = Self;
            #[inline(always)]
            fn shr(self, rhs: Self) -> Self {
                self.zip_map(
                    rhs,
                    #[inline(always)]
                    |x, y| unsafe { x.unchecked_shr(y as u32) },
                )
            }
        }
    };
}

macro_rules! wasm_avg_ceil_unsigned {
    (u8, $Simd:ty, $a:expr, $b:expr) => {
        <$Simd>::from(u8x16_avgr($a.0, $b.0))
    };
    (u16, $Simd:ty, $a:expr, $b:expr) => {
        <$Simd>::from(u16x8_avgr($a.0, $b.0))
    };
    ($raw:ty, $Simd:ty, $a:expr, $b:expr) => {
        ($a | $b) - (($a ^ $b) >> <$Simd as $crate::CommonSimdTrait>::one())
    };
}

macro_rules! wasm_bitselect {
    ($mask:expr, $yes:expr, $no:expr) => {
        Self(core::arch::wasm32::v128_bitselect($yes.0, $no.0, $mask.0))
    };
}

macro_rules! wasm_shl_same {
    (i8, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(i8x16_shl($a.0, $count as u32))
    };
    (u8, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(i8x16_shl($a.0, $count as u32))
    };
    (i16, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(i16x8_shl($a.0, $count as u32))
    };
    (u16, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(i16x8_shl($a.0, $count as u32))
    };
    (i32, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(i32x4_shl($a.0, $count as u32))
    };
    (u32, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(i32x4_shl($a.0, $count as u32))
    };
    (i64, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(i64x2_shl($a.0, $count as u32))
    };
    (u64, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(i64x2_shl($a.0, $count as u32))
    };
}

macro_rules! wasm_shr_same {
    (i8, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(i8x16_shr($a.0, $count as u32))
    };
    (u8, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(u8x16_shr($a.0, $count as u32))
    };
    (i16, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(i16x8_shr($a.0, $count as u32))
    };
    (u16, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(u16x8_shr($a.0, $count as u32))
    };
    (i32, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(i32x4_shr($a.0, $count as u32))
    };
    (u32, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(u32x4_shr($a.0, $count as u32))
    };
    (i64, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(i64x2_shr($a.0, $count as u32))
    };
    (u64, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(u64x2_shr($a.0, $count as u32))
    };
}

macro_rules! wasm_shr_same_bits {
    (i8, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(u8x16_shr($a.0, $count as u32))
    };
    (u8, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(u8x16_shr($a.0, $count as u32))
    };
    (i16, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(u16x8_shr($a.0, $count as u32))
    };
    (u16, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(u16x8_shr($a.0, $count as u32))
    };
    (i32, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(u32x4_shr($a.0, $count as u32))
    };
    (u32, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(u32x4_shr($a.0, $count as u32))
    };
    (i64, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(u64x2_shr($a.0, $count as u32))
    };
    (u64, $Simd:ty, $a:expr, $count:expr) => {
        <$Simd>::from(u64x2_shr($a.0, $count as u32))
    };
}

macro_rules! wasm_popcount {
    (i8, $Simd:ty, $a:expr) => {
        <$Simd>::from(i8x16_popcnt($a.0))
    };
    (u8, $Simd:ty, $a:expr) => {
        <$Simd>::from(i8x16_popcnt($a.0))
    };
    ($raw:ty, $Simd:ty, $a:expr) => {
        $a.map(
            #[inline(always)]
            |x| {
                <<$Simd as $crate::CommonSimdTrait>::Scalar as $crate::NumTrait>::from_u32(
                    <$raw as $crate::IntTrait>::popcount(x),
                )
            },
        )
    };
}

pub(in crate::wasm32::simd128) use _impl_arith;
pub(in crate::wasm32::simd128) use _impl_bitop;
pub(in crate::wasm32::simd128) use _impl_compare;
pub(in crate::wasm32::simd128) use wasm_avg_ceil_unsigned;
pub(in crate::wasm32::simd128) use wasm_bitselect;
pub(in crate::wasm32::simd128) use wasm_popcount;
pub(in crate::wasm32::simd128) use wasm_shl_same;
pub(in crate::wasm32::simd128) use wasm_shr_same;
pub(in crate::wasm32::simd128) use wasm_shr_same_bits;
