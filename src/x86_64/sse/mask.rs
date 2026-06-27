use core::arch::x86_64::*;
use core::mem::transmute;
use core::ops::{BitAnd, BitOr, BitXor, Not};

use crate::MaskTrait;

#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct Mask16(pub(super) __m128i);

#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct Mask8(pub(super) __m128i);

#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct Mask4(pub(super) __m128i);

#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct Mask2(pub(super) __m128i);

macro_rules! impl_mask {
    ($Mask:ident, $T: ty, $N: expr) => {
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
                unsafe { Self(_mm_and_si128(self.0, rhs.0)) }
            }
        }
        impl BitOr for $Mask {
            type Output = Self;
            #[inline(always)]
            fn bitor(self, rhs: Self) -> Self::Output {
                unsafe { Self(_mm_or_si128(self.0, rhs.0)) }
            }
        }
        impl BitXor for $Mask {
            type Output = Self;
            #[inline(always)]
            fn bitxor(self, rhs: Self) -> Self::Output {
                unsafe { Self(_mm_xor_si128(self.0, rhs.0)) }
            }
        }
        impl Not for $Mask {
            type Output = Self;
            #[inline(always)]
            fn not(self) -> Self::Output {
                unsafe { Self(_mm_xor_si128(self.0, _mm_set1_epi32(-1))) }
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

        impl MaskTrait for $Mask {
            #[inline(always)]
            fn all(self) -> bool {
                self.to_bitmask() == const { (1 << $N) - 1 }
            }
            #[inline(always)]
            fn any(self) -> bool {
                self.to_bitmask() != 0
            }
            #[inline(always)]
            fn none(self) -> bool {
                self.to_bitmask() == 0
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
                unsafe { Self(_mm_set1_epi8(-1)) }
            }
            #[inline(always)]
            fn splat_false() -> Self {
                unsafe { Self(_mm_setzero_si128()) }
            }

            type FixedArray = [bool; $N];
            #[inline(always)]
            fn from_array(array: Self::FixedArray) -> Self {
                let lanes: [$T; { $N }] = core::array::from_fn(
                    #[inline(always)]
                    |i| {
                        if unsafe { *array.get_unchecked(i) } {
                            -1
                        } else {
                            0
                        }
                    },
                );
                unsafe { Self(_mm_loadu_si128(lanes.as_ptr() as *const __m128i)) }
            }
            #[inline(always)]
            fn to_array(self) -> Self::FixedArray {
                let arr = unsafe { transmute::<__m128i, [$T; { $N }]>(self.0) };
                core::array::from_fn(
                    #[inline(always)]
                    |i| (unsafe { *arr.get_unchecked(i) } != 0),
                )
            }

            #[inline(always)]
            fn test(&self, index: usize) -> bool {
                unsafe { transmute::<__m128i, [$T; { $N }]>(self.0)[index] != 0 }
            }
            #[inline(always)]
            fn set(&mut self, index: usize, value: bool) {
                unsafe {
                    *(&raw mut self.0 as *mut $T).add(index) = if value { -1 } else { 0 };
                }
            }

            #[inline(always)]
            fn first_set(self) -> Option<usize> {
                let m = self.to_bitmask();
                if m == 0 {
                    None
                } else {
                    Some(m.trailing_zeros() as usize)
                }
            }
            #[inline(always)]
            fn last_set(self) -> Option<usize> {
                let m = self.to_bitmask();
                if m == 0 {
                    None
                } else {
                    Some(31 - m.leading_zeros() as usize)
                }
            }
            #[inline(always)]
            fn count(self) -> usize {
                self.to_bitmask().count_ones() as usize
            }

            #[inline(always)]
            fn reverse(self) -> Self {
                unsafe {
                    let arr = transmute::<__m128i, [$T; $N]>(self.0);
                    let lanes: [_; $N] = core::array::from_fn(
                        #[inline(always)]
                        |i| arr[const { $N - 1 } - i],
                    );
                    Self(_mm_loadu_si128(lanes.as_ptr() as *const __m128i))
                }
            }

            #[inline(always)]
            fn to_u64(self) -> u64 {
                self.to_bitmask() as u64
            }
            #[inline(always)]
            fn from_u64(mask: u64) -> Self {
                let lanes: [$T; { $N }] = core::array::from_fn(
                    #[inline(always)]
                    |i| {
                        if (mask.wrapping_shr(i as u32) & 1) != 0 {
                            -1
                        } else {
                            0
                        }
                    },
                );
                unsafe { Self(_mm_loadu_si128(lanes.as_ptr() as *const __m128i)) }
            }
        }
    };
}

impl_mask!(Mask16, i8, 16);
impl_mask!(Mask8, i16, 8);
impl_mask!(Mask4, i32, 4);
impl_mask!(Mask2, i64, 2);

impl Mask16 {
    #[inline(always)]
    fn to_bitmask(self) -> u32 {
        unsafe { _mm_movemask_epi8(self.0) as u32 }
    }
}
impl Mask8 {
    #[inline(always)]
    fn to_bitmask(self) -> u32 {
        unsafe { _mm_movemask_epi8(_mm_packs_epi16(self.0, _mm_setzero_si128())) as u32 }
    }
}
impl Mask4 {
    #[inline(always)]
    fn to_bitmask(self) -> u32 {
        unsafe { _mm_movemask_ps(_mm_castsi128_ps(self.0)) as u32 }
    }
}
impl Mask2 {
    #[inline(always)]
    fn to_bitmask(self) -> u32 {
        unsafe { _mm_movemask_pd(_mm_castsi128_pd(self.0)) as u32 }
    }
}
