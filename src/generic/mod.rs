use crate::traits::CommonSimdTrait;

mod float;
pub use float::{Float32, Float64};

mod int;
pub use int::{Int8, Int16, Int32, Int64, Uint8, Uint16, Uint32, Uint64};

mod concat;
pub(crate) use concat::SimdConcated;

/// A simple wrapper around a scalar value that implements [`CommonSimdTrait`]
/// with a single lane.
pub type UnitSimd<T> = <T as UnitSimdDetect<T>>::Simd;

/// Maps a scalar type to its single-lane wrapper type.
pub trait UnitSimdDetect<T>: Copy + Sized + core::fmt::Debug {
    type Simd: CommonSimdTrait<Scalar = T> + From<T> + Into<T>;
}

impl UnitSimdDetect<i8> for i8 {
    type Simd = Int8;
}
impl UnitSimdDetect<i16> for i16 {
    type Simd = Int16;
}
impl UnitSimdDetect<i32> for i32 {
    type Simd = Int32;
}
impl UnitSimdDetect<i64> for i64 {
    type Simd = Int64;
}
impl UnitSimdDetect<u8> for u8 {
    type Simd = Uint8;
}
impl UnitSimdDetect<u16> for u16 {
    type Simd = Uint16;
}
impl UnitSimdDetect<u32> for u32 {
    type Simd = Uint32;
}
impl UnitSimdDetect<u64> for u64 {
    type Simd = Uint64;
}
impl UnitSimdDetect<f32> for f32 {
    type Simd = Float32;
}
impl UnitSimdDetect<f64> for f64 {
    type Simd = Float64;
}

pub(crate) mod fallback;

/// A generic SIMD vector with exactly `N` lanes, built by concatenating
/// [`UnitSimd`] vectors.
pub type GenericSimd<T, const N: usize> = SimdConcated<UnitSimd<T>, N, N>;

#[cfg(false)]
mod M {
    macro_rules! impl_generic_widenable {
        ($Scalar:ty, $n: literal) => {
            impl WidenableSimdTrait for GenericSimd<$Scalar, $n> {
                type WidenedSimd = GenericSimd<<$Scalar as WidenableNumTrait>::Widened, { $n / 2 }>;
                #[inline(always)]
                fn widen_lower(self) -> Self::WidenedSimd {
                    Self::WidenedSimd::from_fn(|i| self[i].widen())
                }
                #[inline(always)]
                fn widen_higher(self) -> Self::WidenedSimd {
                    Self::WidenedSimd::from_fn(|i| {
                        self[unsafe { i.unchecked_add({ $n / 2 }) }].widen()
                    })
                }
            }
        };
    }
    macro_rules! impl_generic_narrowable {
        ($Scalar: ty, $n: literal) => {
            impl NarrowableSimdTrait for GenericSimd<$Scalar, $n> {
                type NarrowedSimd =
                    GenericSimd<<$Scalar as NarrowableNumTrait>::Narrowed, { $n * 2 }>;
                #[inline(always)]
                fn narrow_combine(lo: Self, hi: Self) -> Self::NarrowedSimd {
                    Self::NarrowedSimd::from_fn(|i| {
                        if i < $n {
                            lo[i].narrow()
                        } else {
                            hi[unsafe { i.unchecked_sub($n) }].narrow()
                        }
                    })
                }
                #[inline(always)]
                fn saturating_narrow_combine(lo: Self, hi: Self) -> Self::NarrowedSimd {
                    Self::NarrowedSimd::from_fn(|i| {
                        if i < $n {
                            lo[i].saturating_narrow()
                        } else {
                            hi[unsafe { i.unchecked_sub($n) }].saturating_narrow()
                        }
                    })
                }
            }
        };
    }
    macro_rules! impl_generic_float_narrowable {
        ($Scalar: ty, $n: literal) => {
            impl NarrowableSimdTrait for GenericSimd<$Scalar, $n> {
                type NarrowedSimd =
                    GenericSimd<<$Scalar as NarrowableNumTrait>::Narrowed, { $n * 2 }>;
                #[inline(always)]
                fn narrow_combine(lo: Self, hi: Self) -> Self::NarrowedSimd {
                    Self::NarrowedSimd::from_fn(|i| {
                        if i < $n {
                            lo[i].narrow()
                        } else {
                            hi[unsafe { i.unchecked_sub($n) }].narrow()
                        }
                    })
                }
                #[inline(always)]
                fn saturating_narrow_combine(lo: Self, hi: Self) -> Self::NarrowedSimd {
                    let lo = lo.simd_clamp(
                        Self::splat(-(<$Scalar as NarrowableNumTrait>::Narrowed::MAX as $Scalar)),
                        Self::splat(<$Scalar as NarrowableNumTrait>::Narrowed::MAX as $Scalar),
                    );
                    let hi = hi.simd_clamp(
                        Self::splat(-(<$Scalar as NarrowableNumTrait>::Narrowed::MAX as $Scalar)),
                        Self::splat(<$Scalar as NarrowableNumTrait>::Narrowed::MAX as $Scalar),
                    );
                    Self::narrow_combine(lo, hi)
                }
            }
        };
    }

    macro_rules! impl_concat_widenable {
        ($src_lanes:literal, $dst_lanes:literal) => {
            impl<T, const REPEAT: usize> WidenableSimdTrait for SimdConcated<T, REPEAT, $src_lanes>
            where
                T: WidenableSimdTrait,
                T::Scalar: WidenableNumTrait,
                SimdConcated<T, REPEAT, $src_lanes>: CommonSimdTrait<Scalar = T::Scalar>,
                SimdConcated<T::WidenedSimd, REPEAT, $dst_lanes>:
                    CommonSimdTrait<Scalar = <T::Scalar as WidenableNumTrait>::Widened>,
            {
                type WidenedSimd = SimdConcated<T::WidenedSimd, REPEAT, $dst_lanes>;

                #[inline(always)]
                fn widen_lower(self) -> Self::WidenedSimd {
                    Self::WidenedSimd::from_fn(|i| self[i].widen())
                }

                #[inline(always)]
                fn widen_higher(self) -> Self::WidenedSimd {
                    Self::WidenedSimd::from_fn(|i| {
                        self[unsafe { i.unchecked_add($dst_lanes) }].widen()
                    })
                }
            }
        };
    }

    macro_rules! impl_concat_narrowable {
        ($src_lanes:literal, $dst_lanes:literal) => {
            impl<T, const REPEAT: usize> NarrowableSimdTrait for SimdConcated<T, REPEAT, $src_lanes>
            where
                T: NarrowableSimdTrait,
                T::Scalar: NarrowableNumTrait,
                SimdConcated<T, REPEAT, $src_lanes>: CommonSimdTrait<Scalar = T::Scalar>,
                SimdConcated<T::NarrowedSimd, REPEAT, $dst_lanes>:
                    CommonSimdTrait<Scalar = <T::Scalar as NarrowableNumTrait>::Narrowed>,
            {
                type NarrowedSimd = SimdConcated<T::NarrowedSimd, REPEAT, $dst_lanes>;

                #[inline(always)]
                fn narrow_combine(lo: Self, hi: Self) -> Self::NarrowedSimd {
                    Self::NarrowedSimd::from_fn(|i| {
                        if i < $src_lanes {
                            lo[i].narrow()
                        } else {
                            hi[unsafe { i.unchecked_sub($src_lanes) }].narrow()
                        }
                    })
                }

                #[inline(always)]
                fn saturating_narrow_combine(lo: Self, hi: Self) -> Self::NarrowedSimd {
                    Self::NarrowedSimd::from_fn(|i| {
                        if i < $src_lanes {
                            lo[i].saturating_narrow()
                        } else {
                            hi[unsafe { i.unchecked_sub($src_lanes) }].saturating_narrow()
                        }
                    })
                }
            }
        };
    }

    impl_concat_widenable!(2, 1);
    impl_concat_widenable!(4, 2);
    impl_concat_widenable!(8, 4);
    impl_concat_widenable!(16, 8);
    impl_concat_widenable!(32, 16);
    impl_concat_widenable!(64, 32);

    impl_concat_narrowable!(1, 2);
    impl_concat_narrowable!(2, 4);
    impl_concat_narrowable!(4, 8);
    impl_concat_narrowable!(8, 16);
    impl_concat_narrowable!(16, 32);
    impl_concat_narrowable!(32, 64);

    macro_rules! impl_generic_widen_narrow_pair {
        ($src:ty, $dst:ty) => {
            impl_generic_widenable!($src, 2);
            impl_generic_widenable!($src, 4);
            impl_generic_widenable!($src, 8);
            impl_generic_widenable!($src, 16);
            impl_generic_widenable!($src, 32);
            impl_generic_widenable!($src, 64);

            impl_generic_narrowable!($dst, 1);
            impl_generic_narrowable!($dst, 2);
            impl_generic_narrowable!($dst, 4);
            impl_generic_narrowable!($dst, 8);
            impl_generic_narrowable!($dst, 16);
            impl_generic_narrowable!($dst, 32);
        };
    }

    impl_generic_widen_narrow_pair!(i8, i16);
    impl_generic_widen_narrow_pair!(i16, i32);
    impl_generic_widen_narrow_pair!(i32, i64);
    impl_generic_widen_narrow_pair!(u8, u16);
    impl_generic_widen_narrow_pair!(u16, u32);
    impl_generic_widen_narrow_pair!(u32, u64);

    impl_generic_widenable!(f32, 2);
    impl_generic_widenable!(f32, 4);
    impl_generic_widenable!(f32, 8);
    impl_generic_widenable!(f32, 16);
    impl_generic_widenable!(f32, 32);
    impl_generic_widenable!(f32, 64);

    impl_generic_float_narrowable!(f64, 1);
    impl_generic_float_narrowable!(f64, 2);
    impl_generic_float_narrowable!(f64, 4);
    impl_generic_float_narrowable!(f64, 8);
    impl_generic_float_narrowable!(f64, 16);
    impl_generic_float_narrowable!(f64, 32);
}
