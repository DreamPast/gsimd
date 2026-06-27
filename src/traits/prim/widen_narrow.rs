pub trait WidenableNumTrait: Copy {
    type Widened: Copy;
    fn widen(self) -> Self::Widened;
}

pub trait NarrowableNumTrait: Copy {
    type Narrowed: Copy;
    fn narrow(self) -> Self::Narrowed;
    fn saturating_narrow(self) -> Self::Narrowed;
}

macro_rules! impl_int_widenable_num {
    ($src:ty, $dst:ty) => {
        impl WidenableNumTrait for $src {
            type Widened = $dst;
            #[inline(always)]
            fn widen(self) -> Self::Widened {
                self as $dst
            }
        }
    };
}

macro_rules! impl_int_narrowable_num {
    ($src:ty, $dst:ty) => {
        impl NarrowableNumTrait for $src {
            type Narrowed = $dst;
            #[inline(always)]
            fn narrow(self) -> Self::Narrowed {
                self as $dst
            }
            #[inline(always)]
            fn saturating_narrow(self) -> Self::Narrowed {
                self.clamp(<$dst>::MIN as $src, <$dst>::MAX as $src) as $dst
            }
        }
    };
}

macro_rules! impl_float_widenable_num {
    ($src:ty, $dst:ty) => {
        impl WidenableNumTrait for $src {
            type Widened = $dst;
            #[inline(always)]
            fn widen(self) -> Self::Widened {
                self as $dst
            }
        }
    };
}

macro_rules! impl_float_narrowable_num {
    ($src:ty, $dst:ty) => {
        impl NarrowableNumTrait for $src {
            type Narrowed = $dst;
            #[inline(always)]
            fn narrow(self) -> Self::Narrowed {
                self as $dst
            }
            #[inline(always)]
            fn saturating_narrow(self) -> Self::Narrowed {
                self.clamp(-(<$dst>::MAX as $src), <$dst>::MAX as $src)
                    .narrow()
            }
        }
    };
}

impl_int_widenable_num!(i8, i16);
impl_int_widenable_num!(i16, i32);
impl_int_widenable_num!(i32, i64);
impl_int_widenable_num!(u8, u16);
impl_int_widenable_num!(u16, u32);
impl_int_widenable_num!(u32, u64);

impl_int_narrowable_num!(i16, i8);
impl_int_narrowable_num!(i32, i16);
impl_int_narrowable_num!(i64, i32);
impl_int_narrowable_num!(u16, u8);
impl_int_narrowable_num!(u32, u16);
impl_int_narrowable_num!(u64, u32);

impl_float_widenable_num!(f32, f64);
impl_float_narrowable_num!(f64, f32);
