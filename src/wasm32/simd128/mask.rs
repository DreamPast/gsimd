use core::arch::wasm32::*;
use core::ops::{BitAnd, BitOr, BitXor, Not};

use crate::MaskTrait;

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Mask16(pub(super) v128);

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Mask8(pub(super) v128);

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Mask4(pub(super) v128);

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Mask2(pub(super) v128);

macro_rules! impl_mask_ops {
    ($Mask:ident) => {
        impl PartialEq for $Mask {
            #[inline(always)]
            fn eq(&self, other: &Self) -> bool {
                self.to_u64() == other.to_u64()
            }
        }
        impl Eq for $Mask {}
        impl BitAnd for $Mask {
            type Output = Self;
            #[inline(always)]
            fn bitand(self, rhs: Self) -> Self::Output {
                Self(v128_and(self.0, rhs.0))
            }
        }
        impl BitOr for $Mask {
            type Output = Self;
            #[inline(always)]
            fn bitor(self, rhs: Self) -> Self::Output {
                Self(v128_or(self.0, rhs.0))
            }
        }
        impl BitXor for $Mask {
            type Output = Self;
            #[inline(always)]
            fn bitxor(self, rhs: Self) -> Self::Output {
                Self(v128_xor(self.0, rhs.0))
            }
        }
        impl Not for $Mask {
            type Output = Self;
            #[inline(always)]
            fn not(self) -> Self::Output {
                Self(v128_not(self.0))
            }
        }
        impl IntoIterator for $Mask {
            type Item = bool;
            type IntoIter = <<Self as MaskTrait>::FixedArray as IntoIterator>::IntoIter;
            #[inline(always)]
            fn into_iter(self) -> Self::IntoIter {
                self.to_array().into_iter()
            }
        }
        impl core::fmt::Debug for $Mask {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_tuple(stringify!($Mask))
                    .field(&self.to_array())
                    .finish()
            }
        }
    };
}

impl_mask_ops!(Mask16);
impl_mask_ops!(Mask8);
impl_mask_ops!(Mask4);
impl_mask_ops!(Mask2);

macro_rules! impl_from_v128 {
    ($Mask:ident) => {
        impl $Mask {
            #[inline(always)]
            pub(super) fn from_v128(v: v128) -> Self {
                Self(v)
            }
        }
    };
}

impl_from_v128!(Mask16);
impl_from_v128!(Mask8);
impl_from_v128!(Mask4);
impl_from_v128!(Mask2);

macro_rules! impl_mask_trait {
    ($Mask:ident, $n:literal, $elem:ty, $bitmask_fn:ident, $all_true:expr) => {
        impl MaskTrait for $Mask {
            #[inline(always)]
            fn all(self) -> bool {
                self.to_u64() == $all_true
            }
            #[inline(always)]
            fn any(self) -> bool {
                self.to_u64() != 0
            }
            #[inline(always)]
            fn none(self) -> bool {
                self.to_u64() == 0
            }

            #[inline(always)]
            fn splat(value: bool) -> Self {
                if value {
                    Self::splat_true()
                } else {
                    Self::splat_false()
                }
            }
            #[inline(always)]
            fn splat_true() -> Self {
                Self(i8x16_splat(-1))
            }
            #[inline(always)]
            fn splat_false() -> Self {
                Self(i8x16_splat(0))
            }

            type FixedArray = [bool; $n];
            #[inline(always)]
            fn from_array(array: Self::FixedArray) -> Self {
                let lanes: [$elem; $n] = core::array::from_fn(
                    #[inline(always)]
                    |i| if array[i] { -1 } else { 0 },
                );
                Self(unsafe { core::mem::transmute(lanes) })
            }
            #[inline(always)]
            fn to_array(self) -> Self::FixedArray {
                let bits = self.to_u64();
                core::array::from_fn(
                    #[inline(always)]
                    |i| (bits & (1 << i)) != 0,
                )
            }

            #[inline(always)]
            fn test(&self, index: usize) -> bool {
                assert!(index < $n);
                (self.to_u64() & (1 << index)) != 0
            }
            #[inline(always)]
            fn set(&mut self, index: usize, value: bool) {
                assert!(index < $n);
                let mut m = self.to_u64();
                if value {
                    m |= 1 << index;
                } else {
                    m &= !(1 << index);
                }
                *self = Self::from_u64(m);
            }

            #[inline(always)]
            fn first_set(self) -> Option<usize> {
                let m = self.to_u64();
                if m == 0 {
                    None
                } else {
                    Some(m.trailing_zeros() as usize)
                }
            }
            #[inline(always)]
            fn last_set(self) -> Option<usize> {
                let m = self.to_u64();
                if m == 0 {
                    None
                } else {
                    Some((u64::BITS as usize - 1) - m.leading_zeros() as usize)
                }
            }
            #[inline(always)]
            fn count(self) -> usize {
                self.to_u64().count_ones() as usize
            }

            #[inline(always)]
            fn reverse(self) -> Self {
                let m = self.to_u64();
                let mut r = 0u64;
                for i in 0..$n {
                    if (m & (1 << i)) != 0 {
                        r |= 1 << ($n - 1 - i);
                    }
                }
                Self::from_u64(r)
            }

            #[inline(always)]
            fn to_u64(self) -> u64 {
                { $bitmask_fn(self.0) as u64 }
            }
            #[inline(always)]
            fn from_u64(mask: u64) -> Self {
                let lanes: [$elem; $n] = core::array::from_fn(
                    #[inline(always)]
                    |i| if (mask & (1 << i)) != 0 { -1 } else { 0 },
                );
                Self(unsafe { core::mem::transmute(lanes) })
            }
        }
    };
}

impl_mask_trait!(Mask16, 16, i8, i8x16_bitmask, 0xFFFF);
impl_mask_trait!(Mask8, 8, i16, i16x8_bitmask, 0xFF);
impl_mask_trait!(Mask4, 4, i32, i32x4_bitmask, 0x0F);
impl_mask_trait!(Mask2, 2, i64, i64x2_bitmask, 0x03);
