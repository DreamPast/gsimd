use core::ops::{BitAnd, BitOr, BitXor, Not};

use crate::{
    MaskTrait,
    traits::FixedArrayTrait,
    util::{
        array::{map_array, zip_map_array},
        uninit::MaybeUninitArrayLike,
    },
};

#[derive(Clone, Copy, Debug)]
pub struct MaskConcated<Mask: MaskTrait, const REPEAT: usize, const NEW_N: usize>(
    pub(crate) [Mask; REPEAT],
);

impl<Mask: MaskTrait, const REPEAT: usize, const NEW_N: usize> BitAnd
    for MaskConcated<Mask, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(zip_map_array(&self.0, &rhs.0, Mask::bitand))
    }
}
impl<Mask: MaskTrait, const REPEAT: usize, const NEW_N: usize> BitOr
    for MaskConcated<Mask, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(zip_map_array(&self.0, &rhs.0, Mask::bitor))
    }
}
impl<Mask: MaskTrait, const REPEAT: usize, const NEW_N: usize> BitXor
    for MaskConcated<Mask, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self::Output {
        Self(zip_map_array(&self.0, &rhs.0, Mask::bitxor))
    }
}
impl<Mask: MaskTrait, const REPEAT: usize, const NEW_N: usize> Not
    for MaskConcated<Mask, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self::Output {
        Self(map_array(&self.0, Mask::not))
    }
}
impl<Mask: MaskTrait, const REPEAT: usize, const NEW_N: usize> PartialEq
    for MaskConcated<Mask, REPEAT, NEW_N>
{
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.0.iter().zip(other.0.iter()).all(
            #[inline(always)]
            |(a, b)| a == b,
        )
    }
}
impl<Mask: MaskTrait, const REPEAT: usize, const NEW_N: usize> Eq
    for MaskConcated<Mask, REPEAT, NEW_N>
{
}

impl<Mask: MaskTrait, const REPEAT: usize, const NEW_N: usize> MaskTrait
    for MaskConcated<Mask, REPEAT, NEW_N>
{
    #[inline(always)]
    fn all(self) -> bool {
        self.0.iter().all(
            #[inline(always)]
            |m| m.all(),
        )
    }
    #[inline(always)]
    fn any(self) -> bool {
        self.0.iter().any(
            #[inline(always)]
            |m| m.any(),
        )
    }
    #[inline(always)]
    fn none(self) -> bool {
        self.0.iter().all(
            #[inline(always)]
            |m| m.none(),
        )
    }

    #[inline(always)]
    fn splat(value: bool) -> Self {
        Self([Mask::splat(value); REPEAT])
    }
    #[inline(always)]
    fn splat_true() -> Self {
        Self([Mask::splat_true(); REPEAT])
    }
    #[inline(always)]
    fn splat_false() -> Self {
        Self([Mask::splat_false(); REPEAT])
    }

    type FixedArray = [bool; NEW_N];
    #[inline(always)]
    fn from_array(array: Self::FixedArray) -> Self {
        let array =
            unsafe { core::ptr::read(&array as *const _ as *const [Mask::FixedArray; REPEAT]) };
        Self(map_array(&array, Mask::from_array))
    }
    #[inline(always)]
    fn to_array(self) -> Self::FixedArray {
        let array = map_array(&self.0, Mask::to_array);
        unsafe { core::ptr::read(&array as *const _ as *const Self::FixedArray) }
    }

    #[inline(always)]
    fn test(&self, mut index: usize) -> bool {
        for m in &self.0 {
            let len = Mask::FixedArray::LENGTH;
            if index < len {
                return m.test(index);
            } else {
                index -= len;
            }
        }
        unreachable!()
    }
    #[inline(always)]
    fn set(&mut self, mut index: usize, value: bool) {
        for m in &mut self.0 {
            let len = Mask::FixedArray::LENGTH;
            if index < len {
                m.set(index, value);
                return;
            } else {
                index -= len;
            }
        }
        unreachable!()
    }

    #[inline(always)]
    fn first_set(self) -> Option<usize> {
        let mut ret: usize = 0;
        for m in self.0 {
            if let Some(idx) = m.first_set() {
                return Some(unsafe { ret.unchecked_add(idx) });
            } else {
                ret = unsafe { ret.unchecked_add(Mask::FixedArray::LENGTH) };
            }
        }
        None
    }
    #[inline(always)]
    fn last_set(self) -> Option<usize> {
        let mut ret = const { NEW_N - Mask::FixedArray::LENGTH };
        for m in self.0.iter().rev() {
            if let Some(idx) = m.last_set() {
                return Some(unsafe { ret.unchecked_add(idx) });
            } else {
                ret = ret.wrapping_sub(Mask::FixedArray::LENGTH);
            }
        }
        None
    }
    #[inline(always)]
    fn count(self) -> usize {
        self.0
            .iter()
            .map(
                #[inline(always)]
                |m| m.count(),
            )
            .sum()
    }

    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let mut ret = MaybeUninitArrayLike::uninit();
            for i in 0..REPEAT {
                ret.set(i, self.0[REPEAT - 1 - i].reverse());
            }
            ret.assume_init()
        }
    }

    #[inline(always)]
    fn to_u64(self) -> u64 {
        let mut ret = 0;
        let mut shifts = 0;
        for m in &self.0 {
            if shifts >= 64 {
                break;
            }
            ret |= m.to_u64().wrapping_shl(shifts as u32);
            shifts += Mask::FixedArray::LENGTH;
        }
        ret
    }
    #[inline(always)]
    fn from_u64(mask: u64) -> Self {
        let mut ret = MaybeUninitArrayLike::uninit();
        unsafe {
            let mut i = 0;
            let mut mask = mask;
            while mask != 0 && i < REPEAT {
                ret.set(i, Mask::from_u64(mask));
                mask = mask.wrapping_shr(Mask::FixedArray::LENGTH as u32);
                i += 1;
            }
            while i < REPEAT {
                ret.set(i, Mask::splat_false());
                i += 1;
            }
            ret.assume_init()
        }
    }
}

impl<Mask: MaskTrait, const REPEAT: usize, const NEW_N: usize> IntoIterator
    for MaskConcated<Mask, REPEAT, NEW_N>
{
    type Item = bool;
    type IntoIter = <<Self as MaskTrait>::FixedArray as IntoIterator>::IntoIter;
    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.to_array().into_iter()
    }
}
