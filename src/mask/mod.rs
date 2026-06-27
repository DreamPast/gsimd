use core::{
    borrow::Borrow,
    fmt::Debug,
    ops::{BitAnd, BitOr, BitXor, Not},
};

use crate::{FixedArrayTrait, util::uninit::MaybeUninitArrayLike};

/// Trait for SIMD boolean masks.
///
/// Unlike [`CommonSimdTrait`](crate::CommonSimdTrait), this trait does **not**
/// guarantee that the mask has the same in-memory layout as `[bool; N]`.
pub trait MaskTrait:
    Sized
    + Copy
    + Debug
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
    + Not<Output = Self>
    + Eq
    + IntoIterator<Item = bool>
{
    /// Returns `true` if all lanes are set.
    fn all(self) -> bool;
    /// Returns `true` if at least one lane is set.
    fn any(self) -> bool;
    /// Returns `true` if no lane is set.
    fn none(self) -> bool;

    /// Broadcasts `value` to all lanes.
    fn splat(value: bool) -> Self;
    /// Returns a mask with all lanes set to `true`.
    fn splat_true() -> Self;
    /// Returns a mask with all lanes set to `false`.
    fn splat_false() -> Self;

    /// The fixed-size boolean array type used for conversion.
    type FixedArray: FixedArrayTrait<Element = bool>;
    /// The number of lanes.
    const LANES: usize = Self::FixedArray::LENGTH;
    /// Constructs a mask from a fixed-size boolean array.
    fn from_array(array: Self::FixedArray) -> Self;
    /// Converts the mask to a fixed-size boolean array.
    fn to_array(self) -> Self::FixedArray;

    /// Reads the boolean value of the lane at `index`.
    fn test(&self, index: usize) -> bool;
    /// Writes `value` to the lane at `index`.
    fn set(&mut self, index: usize, value: bool);

    /// Returns the index of the first set lane (lowest index), or `None` if none are set.
    fn first_set(self) -> Option<usize>;
    /// Returns the index of the last set lane (highest index), or `None` if none are set.
    fn last_set(self) -> Option<usize>;
    /// Returns the number of set lanes.
    fn count(self) -> usize;

    /// Reverses the order of lanes.
    fn reverse(self) -> Self;

    /// Packs the mask into a `u64` bitmask, with each set lane mapping to a set bit.
    fn to_u64(self) -> u64;
    /// Unpacks a `u64` bitmask into a mask.
    fn from_u64(mask: u64) -> Self;

    /// Constructs a mask from a slice of `bool`.
    ///
    /// Returns `None` if the slice has fewer than [`Self::LANES`] elements.
    #[inline(always)]
    fn try_from_slice(slice: &[bool]) -> Option<Self> {
        if slice.len() >= Self::LANES {
            Some(Self::from_array(unsafe {
                core::ptr::read(slice.as_ptr() as *const _)
            }))
        } else {
            None
        }
    }
    /// Writes the mask into a slice of `bool`.
    ///
    /// Returns `None` if the slice has fewer than [`Self::LANES`] elements.
    #[inline(always)]
    fn try_to_slice(&self, slice: &mut [bool]) -> Option<()> {
        if slice.len() >= Self::LANES {
            unsafe { core::ptr::write(slice.as_mut_ptr() as *mut _, self.to_array()) };
            Some(())
        } else {
            None
        }
    }

    /// Constructs a mask from a slice, filling any remaining lanes with `init`.
    #[inline(always)]
    fn from_slice_other(slice: &[bool], init: bool) -> Self {
        let mut arr = MaybeUninitArrayLike::filled(init);
        unsafe {
            for i in 0..Self::LANES.min(slice.len()) {
                arr.set(i, *slice.get_unchecked(i));
            }
            Self::from_array(arr.assume_init())
        }
    }
    /// Constructs a mask from a slice, filling any remaining lanes with `false`.
    #[inline(always)]
    fn from_slice_other_zero(slice: &[bool]) -> Self {
        let mut arr = MaybeUninitArrayLike::zeroed();
        unsafe {
            for i in 0..Self::LANES.min(slice.len()) {
                arr.set(i, *slice.get_unchecked(i));
            }
            Self::from_array(arr.assume_init())
        }
    }

    /// Constructs a mask from an iterator of `bool`-like values.
    ///
    /// Returns `None` if the iterator yields fewer than [`Self::LANES`] elements.
    #[inline(always)]
    fn try_from_iter<T>(iter: impl Iterator<Item = T>) -> Option<Self>
    where
        T: Borrow<bool>,
    {
        unsafe {
            Some(Self::from_array(
                MaybeUninitArrayLike::try_from_iter(iter)?.assume_init(),
            ))
        }
    }
    /// Constructs a mask from an iterator, filling any remaining lanes with `init`.
    #[inline(always)]
    fn from_iter_other<T>(iter: impl Iterator<Item = T>, init: bool) -> Self
    where
        T: Borrow<bool>,
    {
        unsafe { Self::from_array(MaybeUninitArrayLike::from_iter_other(iter, init).assume_init()) }
    }
    /// Constructs a mask from an iterator, filling any remaining lanes with `false`.
    #[inline(always)]
    fn from_iter_other_zero<T>(iter: impl Iterator<Item = T>) -> Self
    where
        T: Borrow<bool>,
    {
        unsafe { Self::from_array(MaybeUninitArrayLike::from_iter_other_zero(iter).assume_init()) }
    }

    /// Constructs a mask by calling `f` for each lane index from 0 to
    /// [`Self::LANES`] - 1, assigning the returned `bool` to that lane.
    #[inline(always)]
    fn from_fn(f: impl FnMut(usize) -> bool) -> Self {
        unsafe { Self::from_array(MaybeUninitArrayLike::from_fn(f).assume_init()) }
    }
}

mod concat_mask;
pub(crate) use concat_mask::MaskConcated;

pub(crate) mod bit_mask;
