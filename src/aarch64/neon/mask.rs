use core::arch::aarch64::*;
use core::ops::{BitAnd, BitOr, BitXor, Not};

use crate::MaskTrait;

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Mask16(pub(super) int8x16_t);

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Mask8(pub(super) int8x16_t);

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Mask4(pub(super) int8x16_t);

#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Mask2(pub(super) int8x16_t);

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
                unsafe { Self(vandq_s8(self.0, rhs.0)) }
            }
        }
        impl BitOr for $Mask {
            type Output = Self;
            #[inline(always)]
            fn bitor(self, rhs: Self) -> Self::Output {
                unsafe { Self(vorrq_s8(self.0, rhs.0)) }
            }
        }
        impl BitXor for $Mask {
            type Output = Self;
            #[inline(always)]
            fn bitxor(self, rhs: Self) -> Self::Output {
                unsafe { Self(veorq_s8(self.0, rhs.0)) }
            }
        }
        impl Not for $Mask {
            type Output = Self;
            #[inline(always)]
            fn not(self) -> Self::Output {
                unsafe { Self(vmvnq_s8(self.0)) }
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

macro_rules! impl_from_neon_raw {
    ($Mask:ident) => {
        impl $Mask {
            #[inline(always)]
            pub(super) fn from_neon_raw(v: int8x16_t) -> Self {
                Self(v)
            }
        }
    };
}

impl_from_neon_raw!(Mask16);
impl_from_neon_raw!(Mask8);
impl_from_neon_raw!(Mask4);
impl_from_neon_raw!(Mask2);

macro_rules! mask_to_bitmask {
    ($raw:expr, $n:expr, $stride:expr) => {{
        let bytes: [u8; 16] = unsafe { core::mem::transmute($raw) };
        let mut result: u64 = 0;
        let mut i = 0;
        while i < $n {
            result |= ((bytes[i * $stride + ($stride - 1)] >> 7) as u64) << i;
            i += 1;
        }
        result
    }};
}

macro_rules! impl_mask_trait {
    ($Mask:ident, $n:literal, $stride:literal, $all_true:expr) => {
        impl $Mask {
            #[inline(always)]
            pub(super) fn to_bitmask_from_raw(raw: int8x16_t) -> u64 {
                mask_to_bitmask!(raw, $n, $stride)
            }
        }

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
                unsafe { Self(vdupq_n_s8(-1)) }
            }
            #[inline(always)]
            fn splat_false() -> Self {
                unsafe { Self(vdupq_n_s8(0)) }
            }

            type FixedArray = [bool; $n];
            #[inline(always)]
            fn from_array(array: Self::FixedArray) -> Self {
                let mut bytes = [0u8; 16];
                for i in 0..$n {
                    if array[i] {
                        for j in 0..$stride {
                            bytes[i * $stride + j] = 0xFF;
                        }
                    }
                }
                unsafe { Self(core::mem::transmute(bytes)) }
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
                Self::to_bitmask_from_raw(self.0)
            }
            #[inline(always)]
            fn from_u64(mask: u64) -> Self {
                let mut bytes = [0u8; 16];
                for i in 0..$n {
                    if (mask & (1 << i)) != 0 {
                        for j in 0..$stride {
                            bytes[i * $stride + j] = 0xFF;
                        }
                    }
                }
                unsafe { Self(core::mem::transmute(bytes)) }
            }
        }
    };
}

impl_mask_trait!(Mask16, 16, 1, 0xFFFF);
impl_mask_trait!(Mask8, 8, 2, 0xFF);
impl_mask_trait!(Mask4, 4, 4, 0x0F);
impl_mask_trait!(Mask2, 2, 8, 0x03);
