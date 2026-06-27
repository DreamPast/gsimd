use core::{
    borrow::{Borrow, BorrowMut},
    iter::FusedIterator,
    ops::{
        Index, IndexMut, Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive,
    },
};

pub trait FixedArrayTrait: Copy
    + Sized
    + IntoIterator<Item = Self::Element, IntoIter: DoubleEndedIterator + ExactSizeIterator + FusedIterator>
    //
    + AsRef<[Self::Element]>
    + AsMut<[Self::Element]>
    + Borrow<[Self::Element]>
    + BorrowMut<[Self::Element]>
    //
    + Index<usize, Output = <[Self::Element] as Index<usize>>::Output>
    + Index<Range<usize>, Output = <[Self::Element] as Index<Range<usize>>>::Output>
    + Index<RangeInclusive<usize>, Output = <[Self::Element] as Index<RangeInclusive<usize>>>::Output>
    + Index<RangeFrom<usize>, Output = <[Self::Element] as Index<RangeFrom<usize>>>::Output>
    + Index<RangeTo<usize>, Output = <[Self::Element] as Index<RangeTo<usize>>>::Output>
    + Index<
        RangeToInclusive<usize>,
        Output = <[Self::Element] as Index<RangeToInclusive<usize>>>::Output,
    > + Index<RangeFull, Output = <[Self::Element] as Index<RangeFull>>::Output>
    //
    + IndexMut<usize, Output = <[Self::Element] as Index<usize>>::Output>
    + IndexMut<Range<usize>, Output = <[Self::Element] as Index<Range<usize>>>::Output>
    + IndexMut<
        RangeInclusive<usize>,
        Output = <[Self::Element] as Index<RangeInclusive<usize>>>::Output,
    > + IndexMut<RangeFrom<usize>, Output = <[Self::Element] as Index<RangeFrom<usize>>>::Output>
    + IndexMut<RangeTo<usize>, Output = <[Self::Element] as Index<RangeTo<usize>>>::Output>
    + IndexMut<
        RangeToInclusive<usize>,
        Output = <[Self::Element] as Index<RangeToInclusive<usize>>>::Output,
    > + IndexMut<RangeFull, Output = <[Self::Element] as Index<RangeFull>>::Output>
{
    type Element;
    const LENGTH: usize;

    fn as_ptr(&self) -> *const Self::Element;
    fn as_mut_ptr(&mut self) -> *mut Self::Element;

    /// # Safety
    ///
    /// `index` must be in bounds for this fixed-size array.
    #[inline(always)]
    unsafe fn get_unchecked(&self, index: usize) -> &Self::Element {
        unsafe { &*self.as_ptr().wrapping_add(index) }
    }
    /// # Safety
    ///
    /// `index` must be in bounds for this fixed-size array, and the returned
    /// reference must be the only active mutable reference to that element.
    #[inline(always)]
    unsafe fn get_unchecked_mut(&mut self, index: usize) -> &mut Self::Element {
        unsafe { &mut *self.as_mut_ptr().wrapping_add(index) }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[Self::Element] {
        unsafe { core::slice::from_raw_parts(self.as_ptr(), Self::LENGTH) }
    }
    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [Self::Element] {
        unsafe { core::slice::from_raw_parts_mut(self.as_mut_ptr(), Self::LENGTH) }
    }
}
impl<T: Copy, const N: usize> FixedArrayTrait for [T; N] {
    type Element = T;
    const LENGTH: usize = N;

    #[inline(always)]
    fn as_ptr(&self) -> *const Self::Element {
        self as *const Self::Element
    }
    #[inline(always)]
    fn as_mut_ptr(&mut self) -> *mut Self::Element {
        self as *mut Self::Element
    }
}
