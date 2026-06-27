use core::borrow::Borrow;

#[derive(Copy, Clone)]
pub struct MaybeUninitArrayLike<Outer: Copy, Element: Copy> {
    uninit: core::mem::MaybeUninit<Outer>,
    _marker: core::marker::PhantomData<Element>,
}

#[allow(unused)]
impl<Outer: Copy, Element: Copy> MaybeUninitArrayLike<Outer, Element> {
    const LEN: usize = core::mem::size_of::<Outer>() / core::mem::size_of::<Element>();
    const _REM: () = const {
        assert!(core::mem::size_of::<Outer>().is_multiple_of(core::mem::size_of::<Element>()))
    };

    #[inline(always)]
    pub const fn uninit() -> Self {
        Self {
            uninit: core::mem::MaybeUninit::uninit(),
            _marker: core::marker::PhantomData,
        }
    }

    #[inline(always)]
    pub const fn new(val: Outer) -> Self {
        Self {
            uninit: core::mem::MaybeUninit::new(val),
            _marker: core::marker::PhantomData,
        }
    }

    #[inline(always)]
    pub const fn zeroed() -> Self {
        Self {
            uninit: core::mem::MaybeUninit::zeroed(),
            _marker: core::marker::PhantomData,
        }
    }

    #[inline(always)]
    pub const fn filled(value: Element) -> Self {
        let mut uninit = Self::uninit();
        unsafe {
            let mut i = 0;
            while i < Self::LEN {
                uninit.set(i, value);
                i = i.unchecked_add(1);
            }
        }
        uninit
    }

    #[inline(always)]
    pub fn try_from_iter<T>(mut iter: impl Iterator<Item = T>) -> Option<Self>
    where
        T: Borrow<Element>,
    {
        let mut uninit = Self::uninit();
        unsafe {
            for i in 0..Self::LEN {
                if let Some(val) = iter.next() {
                    uninit.set(i, *val.borrow());
                } else {
                    return None;
                }
            }
        }
        Some(uninit)
    }
    #[inline(always)]
    pub fn from_iter_other<T>(mut iter: impl Iterator<Item = T>, init: Element) -> Self
    where
        T: Borrow<Element>,
    {
        let mut uninit = Self::filled(init);
        unsafe {
            for i in 0..Self::LEN {
                if let Some(val) = iter.next() {
                    uninit.set(i, *val.borrow());
                } else {
                    break;
                }
            }
        }
        uninit
    }
    #[inline(always)]
    pub fn from_iter_other_zero<T>(mut iter: impl Iterator<Item = T>) -> Self
    where
        T: Borrow<Element>,
    {
        let mut uninit = Self::zeroed();
        unsafe {
            for i in 0..Self::LEN {
                if let Some(val) = iter.next() {
                    uninit.set(i, *val.borrow());
                } else {
                    break;
                }
            }
        }
        uninit
    }

    #[inline(always)]
    pub fn from_fn(mut f: impl FnMut(usize) -> Element) -> Self {
        let mut uninit = Self::uninit();
        unsafe {
            for i in 0..Self::LEN {
                uninit.set(i, f(i));
            }
        }
        uninit
    }

    #[inline(always)]
    pub const unsafe fn as_mut_ptr(&mut self) -> *mut Element {
        self.uninit.as_mut_ptr() as *mut Element
    }
    #[inline(always)]
    pub const unsafe fn as_mut_outer_ptr(&mut self) -> *mut Outer {
        self.uninit.as_mut_ptr()
    }

    #[inline(always)]
    pub const unsafe fn get(&self, idx: usize) -> Element {
        unsafe {
            let ptr = self.uninit.as_ptr() as *const Element;
            ptr.wrapping_add(idx).read()
        }
    }
    #[inline(always)]
    pub const unsafe fn set(&mut self, idx: usize, value: Element) {
        unsafe {
            let ptr = self.uninit.as_mut_ptr() as *mut Element;
            ptr.wrapping_add(idx).write(value);
        }
    }

    #[inline(always)]
    pub const unsafe fn assume_init(self) -> Outer {
        unsafe { self.uninit.assume_init() }
    }
    #[inline(always)]
    pub const unsafe fn assume_init_ref(&self) -> &Outer {
        unsafe { self.uninit.assume_init_ref() }
    }
    #[inline(always)]
    pub const unsafe fn assume_init_mut(&mut self) -> &mut Outer {
        unsafe { self.uninit.assume_init_mut() }
    }
}
