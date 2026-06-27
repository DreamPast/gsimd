#![allow(unused)]

use crate::MaskTrait;
use core::ops::{BitAnd, BitOr, BitXor, Not};

macro_rules! define_mask_base {
    ($Mask: ident, $Raw:ty, $n: literal) => {
        #[repr(transparent)]
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
        pub struct $Mask(pub(crate) $Raw);

        impl BitOr for $Mask {
            type Output = Self;
            #[inline(always)]
            fn bitor(self, rhs: Self) -> Self::Output {
                Self(self.0 | rhs.0)
            }
        }
        impl BitAnd for $Mask {
            type Output = Self;
            #[inline(always)]
            fn bitand(self, rhs: Self) -> Self::Output {
                Self(self.0 & rhs.0)
            }
        }
        impl BitXor for $Mask {
            type Output = Self;
            #[inline(always)]
            fn bitxor(self, rhs: Self) -> Self::Output {
                Self(self.0 ^ rhs.0)
            }
        }

        impl MaskTrait for $Mask {
            #[inline(always)]
            fn all(self) -> bool {
                self.0 == <$Mask>::_ALL_TRUE
            }
            #[inline(always)]
            fn any(self) -> bool {
                self.0 != 0
            }
            #[inline(always)]
            fn none(self) -> bool {
                self.0 == 0
            }

            #[inline(always)]
            fn splat(value: bool) -> Self {
                Self(if value { <$Mask>::_ALL_TRUE } else { 0 })
            }
            #[inline(always)]
            fn splat_true() -> Self {
                Self(<$Mask>::_ALL_TRUE)
            }
            #[inline(always)]
            fn splat_false() -> Self {
                Self(0)
            }

            type FixedArray = [bool; $n];
            #[inline(always)]
            fn from_array(array: Self::FixedArray) -> Self {
                let mut raw = 0;
                for (i, &bit) in array.iter().enumerate() {
                    if bit {
                        raw |= (1 as $Raw) << i;
                    }
                }
                Self(raw)
            }
            #[inline(always)]
            fn to_array(self) -> Self::FixedArray {
                let mut array = [false; $n];
                for i in 0..$n {
                    array[i] = (self.0 & ((1 as $Raw) << i)) != 0;
                }
                array
            }

            #[inline(always)]
            fn test(&self, index: usize) -> bool {
                assert!(index < $n);
                (self.0 & ((1 as $Raw) << index)) != 0
            }
            #[inline(always)]
            fn set(&mut self, index: usize, value: bool) {
                assert!(index < $n);
                if value {
                    self.0 |= (1 as $Raw) << index;
                } else {
                    self.0 &= !((1 as $Raw) << index);
                }
            }

            #[inline(always)]
            fn first_set(self) -> Option<usize> {
                if self.0 == 0 {
                    None
                } else {
                    Some(self.0.trailing_zeros() as usize)
                }
            }
            #[inline(always)]
            fn last_set(self) -> Option<usize> {
                if self.0 == 0 {
                    None
                } else {
                    Some((<$Raw>::BITS as usize - 1) - self.0.leading_zeros() as usize)
                }
            }
            #[inline(always)]
            fn count(self) -> usize {
                self.0.count_ones() as usize
            }

            #[inline(always)]
            fn reverse(self) -> Self {
                let mut reversed = 0;
                for i in 0..$n {
                    if (self.0 & ((1 as $Raw) << i)) != 0 {
                        reversed |= (1 as $Raw) << ($n - 1 - i);
                    }
                }
                Self(reversed)
            }

            #[inline(always)]
            fn to_u64(self) -> u64 {
                self.0 as u64
            }
            #[inline(always)]
            fn from_u64(mask: u64) -> Self {
                Self((mask & (<$Mask>::_ALL_TRUE as u64)) as $Raw)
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
    };
}
macro_rules! define_incomplete_mask {
    ($Mask: ident, $Raw:ty, $splat_true:expr) => {
        impl $Mask {
            const _ALL_TRUE: $Raw = $splat_true;
        }
        impl Not for $Mask {
            type Output = Self;
            #[inline(always)]
            fn not(self) -> Self::Output {
                Self(self.0 ^ $splat_true)
            }
        }
    };
}
macro_rules! define_complete_mask {
    ($Mask: ident, $Raw:ty) => {
        impl $Mask {
            const _ALL_TRUE: $Raw = (0 as $Raw).wrapping_sub(1);
        }
        impl Not for $Mask {
            type Output = Self;
            #[inline(always)]
            fn not(self) -> Self::Output {
                Self(!self.0)
            }
        }
    };
}

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct BitMask1(pub(crate) bool);

impl BitAnd for BitMask1 {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}
impl BitOr for BitMask1 {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}
impl BitXor for BitMask1 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self::Output {
        Self(self.0 ^ rhs.0)
    }
}
impl Not for BitMask1 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self::Output {
        Self(!self.0)
    }
}

impl MaskTrait for BitMask1 {
    #[inline(always)]
    fn all(self) -> bool {
        self.0
    }
    #[inline(always)]
    fn any(self) -> bool {
        self.0
    }
    #[inline(always)]
    fn none(self) -> bool {
        !self.0
    }

    #[inline(always)]
    fn splat(value: bool) -> Self {
        Self(value)
    }
    #[inline(always)]
    fn splat_true() -> Self {
        Self(true)
    }
    #[inline(always)]
    fn splat_false() -> Self {
        Self(false)
    }

    type FixedArray = [bool; 1];
    #[inline(always)]
    fn from_array(array: Self::FixedArray) -> Self {
        Self(array[0])
    }
    #[inline(always)]
    fn to_array(self) -> Self::FixedArray {
        [self.0]
    }

    #[inline(always)]
    fn test(&self, index: usize) -> bool {
        assert!(index == 0);
        self.0
    }
    #[inline(always)]
    fn set(&mut self, index: usize, value: bool) {
        assert!(index == 0);
        self.0 = value;
    }

    #[inline(always)]
    fn first_set(self) -> Option<usize> {
        if self.0 { Some(0) } else { None }
    }
    #[inline(always)]
    fn last_set(self) -> Option<usize> {
        if self.0 { Some(0) } else { None }
    }
    #[inline(always)]
    fn count(self) -> usize {
        if self.0 { 1 } else { 0 }
    }

    #[inline(always)]
    fn reverse(self) -> Self {
        self
    }

    #[inline(always)]
    fn to_u64(self) -> u64 {
        self.0 as u64
    }
    #[inline(always)]
    fn from_u64(mask: u64) -> Self {
        Self((mask & 1) != 0)
    }
}
impl IntoIterator for BitMask1 {
    type Item = bool;
    type IntoIter = <<Self as MaskTrait>::FixedArray as IntoIterator>::IntoIter;
    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.to_array().into_iter()
    }
}

define_mask_base!(BitMask2, u8, 2);
define_incomplete_mask!(BitMask2, u8, 0b11);

define_mask_base!(BitMask4, u8, 4);
define_incomplete_mask!(BitMask4, u8, 0xF);

define_mask_base!(BitMask8, u8, 8);
define_complete_mask!(BitMask8, u8);

define_mask_base!(BitMask16, u16, 16);
define_complete_mask!(BitMask16, u16);

define_mask_base!(BitMask32, u32, 32);
define_complete_mask!(BitMask32, u32);

define_mask_base!(BitMask64, u64, 64);
define_complete_mask!(BitMask64, u64);
