use crate::{FixedArrayTrait, util::uninit::MaybeUninitArrayLike};
use core::{
    borrow::{Borrow, BorrowMut},
    iter::FusedIterator,
    ops::{
        Index, IndexMut, Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive,
    },
};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct MultiFixedArray<T: Copy, const N: usize = 2>(pub(crate) [T; N]);

pub(crate) struct MultiFixedArrayIter<T: FixedArrayTrait<Element: Copy>, const N: usize> {
    arr: MaybeUninitArrayLike<[T; N], T::Element>,
    start: usize,
    end: usize,
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> Iterator for MultiFixedArrayIter<T, N> {
    type Item = T::Element;
    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        if self.start != self.end {
            let item = unsafe { self.arr.get(self.start) };
            self.start = self.start.wrapping_add(1);
            Some(item)
        } else {
            None
        }
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = unsafe { self.end.unchecked_sub(self.start) };
        (remaining, Some(remaining))
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> DoubleEndedIterator
    for MultiFixedArrayIter<T, N>
{
    #[inline(always)]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.start != self.end {
            self.end = self.end.wrapping_sub(1);
            let item = unsafe { self.arr.get(self.end) };
            Some(item)
        } else {
            None
        }
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> ExactSizeIterator
    for MultiFixedArrayIter<T, N>
{
    #[inline(always)]
    fn len(&self) -> usize {
        unsafe { self.end.unchecked_sub(self.start) }
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> FusedIterator
    for MultiFixedArrayIter<T, N>
{
}

impl<T: FixedArrayTrait<Element: Copy>, const N: usize> IntoIterator for MultiFixedArray<T, N> {
    type Item = T::Element;
    type IntoIter = MultiFixedArrayIter<T, N>;
    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        MultiFixedArrayIter {
            arr: MaybeUninitArrayLike::new(self.0),
            start: 0,
            end: const { T::LENGTH * N },
        }
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> FixedArrayTrait for MultiFixedArray<T, N> {
    type Element = T::Element;
    const LENGTH: usize = N * T::LENGTH;

    #[inline(always)]
    fn as_ptr(&self) -> *const Self::Element {
        self.0.as_ptr() as *const Self::Element
    }
    #[inline(always)]
    fn as_mut_ptr(&mut self) -> *mut Self::Element {
        self.0.as_mut_ptr() as *mut Self::Element
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> AsRef<[T::Element]>
    for MultiFixedArray<T, N>
{
    #[inline(always)]
    fn as_ref(&self) -> &[T::Element] {
        unsafe { core::slice::from_raw_parts(self.as_ptr(), Self::LENGTH) }
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> AsMut<[T::Element]>
    for MultiFixedArray<T, N>
{
    #[inline(always)]
    fn as_mut(&mut self) -> &mut [T::Element] {
        unsafe { core::slice::from_raw_parts_mut(self.as_mut_ptr(), Self::LENGTH) }
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> Borrow<[T::Element]>
    for MultiFixedArray<T, N>
{
    #[inline(always)]
    fn borrow(&self) -> &[T::Element] {
        self.as_ref()
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> BorrowMut<[T::Element]>
    for MultiFixedArray<T, N>
{
    #[inline(always)]
    fn borrow_mut(&mut self) -> &mut [T::Element] {
        self.as_mut()
    }
}

impl<T: FixedArrayTrait<Element: Copy>, const N: usize> Index<usize> for MultiFixedArray<T, N> {
    type Output = <[T::Element] as Index<usize>>::Output;
    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        self.as_ref().index(index)
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> Index<Range<usize>>
    for MultiFixedArray<T, N>
{
    type Output = <[T::Element] as Index<Range<usize>>>::Output;
    #[inline(always)]
    fn index(&self, index: Range<usize>) -> &Self::Output {
        self.as_ref().index(index)
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> Index<RangeInclusive<usize>>
    for MultiFixedArray<T, N>
{
    type Output = <[T::Element] as Index<RangeInclusive<usize>>>::Output;
    #[inline(always)]
    fn index(&self, index: RangeInclusive<usize>) -> &Self::Output {
        self.as_ref().index(index)
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> Index<RangeFrom<usize>>
    for MultiFixedArray<T, N>
{
    type Output = <[T::Element] as Index<RangeFrom<usize>>>::Output;
    #[inline(always)]
    fn index(&self, index: RangeFrom<usize>) -> &Self::Output {
        self.as_ref().index(index)
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> Index<RangeTo<usize>>
    for MultiFixedArray<T, N>
{
    type Output = <[T::Element] as Index<RangeTo<usize>>>::Output;
    #[inline(always)]
    fn index(&self, index: RangeTo<usize>) -> &Self::Output {
        self.as_ref().index(index)
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> Index<RangeToInclusive<usize>>
    for MultiFixedArray<T, N>
{
    type Output = <[T::Element] as Index<RangeToInclusive<usize>>>::Output;
    #[inline(always)]
    fn index(&self, index: RangeToInclusive<usize>) -> &Self::Output {
        self.as_ref().index(index)
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> Index<RangeFull> for MultiFixedArray<T, N> {
    type Output = <[T::Element] as Index<RangeFull>>::Output;
    #[inline(always)]
    fn index(&self, index: RangeFull) -> &Self::Output {
        self.as_ref().index(index)
    }
}

impl<T: FixedArrayTrait<Element: Copy>, const N: usize> IndexMut<usize> for MultiFixedArray<T, N> {
    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        self.as_mut().index_mut(index)
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> IndexMut<Range<usize>>
    for MultiFixedArray<T, N>
{
    #[inline(always)]
    fn index_mut(&mut self, index: Range<usize>) -> &mut Self::Output {
        self.as_mut().index_mut(index)
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> IndexMut<RangeInclusive<usize>>
    for MultiFixedArray<T, N>
{
    #[inline(always)]
    fn index_mut(&mut self, index: RangeInclusive<usize>) -> &mut Self::Output {
        self.as_mut().index_mut(index)
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> IndexMut<RangeFrom<usize>>
    for MultiFixedArray<T, N>
{
    #[inline(always)]
    fn index_mut(&mut self, index: RangeFrom<usize>) -> &mut Self::Output {
        self.as_mut().index_mut(index)
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> IndexMut<RangeTo<usize>>
    for MultiFixedArray<T, N>
{
    #[inline(always)]
    fn index_mut(&mut self, index: RangeTo<usize>) -> &mut Self::Output {
        self.as_mut().index_mut(index)
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> IndexMut<RangeToInclusive<usize>>
    for MultiFixedArray<T, N>
{
    #[inline(always)]
    fn index_mut(&mut self, index: RangeToInclusive<usize>) -> &mut Self::Output {
        self.as_mut().index_mut(index)
    }
}
impl<T: FixedArrayTrait<Element: Copy>, const N: usize> IndexMut<RangeFull>
    for MultiFixedArray<T, N>
{
    #[inline(always)]
    fn index_mut(&mut self, index: RangeFull) -> &mut Self::Output {
        self.as_mut().index_mut(index)
    }
}

#[inline(always)]
pub unsafe fn map_to<T, R>(
    iter: impl Iterator<Item = T>,
    mut f: impl FnMut(T) -> R,
    mut out: *mut R,
) {
    unsafe {
        for item in iter {
            out.write(f(item));
            out = out.add(1);
        }
    }
}

#[inline(always)]
pub unsafe fn map_array_to<T: Copy, R: Copy, const N: usize>(
    arr: &[T; N],
    mut f: impl FnMut(T) -> R,
    out: *mut R,
) {
    unsafe {
        for i in 0..N {
            out.add(i).write(f(*arr.get_unchecked(i)));
        }
    }
}
#[inline(always)]
pub fn map_array<T: Copy, R: Copy, const N: usize>(arr: &[T; N], f: impl FnMut(T) -> R) -> [R; N] {
    unsafe {
        let mut ret = MaybeUninitArrayLike::uninit();
        map_array_to(arr, f, ret.as_mut_ptr());
        ret.assume_init()
    }
}

#[inline(always)]
pub unsafe fn zip_map_array_to<T1: Copy, T2: Copy, R: Copy, const N: usize>(
    arr1: &[T1; N],
    arr2: &[T2; N],
    mut f: impl FnMut(T1, T2) -> R,
    out: *mut R,
) {
    unsafe {
        for i in 0..N {
            out.add(i)
                .write(f(*arr1.get_unchecked(i), *arr2.get_unchecked(i)));
        }
    }
}
#[inline(always)]
pub fn zip_map_array<T1: Copy, T2: Copy, R: Copy, const N: usize>(
    arr1: &[T1; N],
    arr2: &[T2; N],
    f: impl FnMut(T1, T2) -> R,
) -> [R; N] {
    unsafe {
        let mut ret = MaybeUninitArrayLike::uninit();
        zip_map_array_to(arr1, arr2, f, ret.as_mut_ptr());
        ret.assume_init()
    }
}

#[inline(always)]
pub unsafe fn zip3_map_array_to<T1: Copy, T2: Copy, T3: Copy, R: Copy, const N: usize>(
    arr1: &[T1; N],
    arr2: &[T2; N],
    arr3: &[T3; N],
    mut f: impl FnMut(T1, T2, T3) -> R,
    out: *mut R,
) {
    unsafe {
        for i in 0..N {
            out.add(i).write(f(
                *arr1.get_unchecked(i),
                *arr2.get_unchecked(i),
                *arr3.get_unchecked(i),
            ));
        }
    }
}
#[inline(always)]
pub fn zip3_map_array<T1: Copy, T2: Copy, T3: Copy, R: Copy, const N: usize>(
    arr1: &[T1; N],
    arr2: &[T2; N],
    arr3: &[T3; N],
    f: impl FnMut(T1, T2, T3) -> R,
) -> [R; N] {
    unsafe {
        let mut ret = MaybeUninitArrayLike::uninit();
        zip3_map_array_to(arr1, arr2, arr3, f, ret.as_mut_ptr());
        ret.assume_init()
    }
}
