use crate::generic::UnitSimdDetect;
use core::ops::{Add, Mul, Sub};

pub trait NumTrait:
    Sized
    + Copy
    + PartialOrd
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + UnitSimdDetect<Self>
{
    fn fast_add(self, rhs: Self) -> Self;
    fn fast_mul(self, rhs: Self) -> Self;
    #[inline(always)]
    fn fast_min(self, rhs: Self) -> Self {
        if self < rhs { self } else { rhs }
    }
    #[inline(always)]
    fn fast_max(self, rhs: Self) -> Self {
        if self > rhs { self } else { rhs }
    }

    fn from_u32(val: u32) -> Self;
    fn from_usize(val: usize) -> Self;

    const LARGEST: Self;
    const SMALLEST: Self;

    const ZERO: Self;
    const ONE: Self;
}

macro_rules! define_int {
    ($raw:ty) => {
        impl NumTrait for $raw {
            #[inline(always)]
            fn fast_add(self, rhs: Self) -> Self {
                self.wrapping_add(rhs)
            }
            #[inline(always)]
            fn fast_mul(self, rhs: Self) -> Self {
                self.wrapping_mul(rhs)
            }

            #[inline(always)]
            fn from_u32(val: u32) -> Self {
                val as Self
            }
            #[inline(always)]
            fn from_usize(val: usize) -> Self {
                val as Self
            }

            const LARGEST: Self = <$raw>::MAX;
            const SMALLEST: Self = <$raw>::MIN;

            const ZERO: Self = 0;
            const ONE: Self = 1;
        }
    };
}
define_int!(i8);
define_int!(i16);
define_int!(i32);
define_int!(i64);

define_int!(u8);
define_int!(u16);
define_int!(u32);
define_int!(u64);

macro_rules! define_float {
    ($raw:ty) => {
        impl NumTrait for $raw {
            #[inline(always)]
            fn fast_add(self, rhs: Self) -> Self {
                self + rhs
            }
            #[inline(always)]
            fn fast_mul(self, rhs: Self) -> Self {
                self * rhs
            }

            #[inline(always)]
            fn from_u32(val: u32) -> Self {
                val as Self
            }
            #[inline(always)]
            fn from_usize(val: usize) -> Self {
                val as Self
            }

            const LARGEST: Self = <$raw>::INFINITY;
            const SMALLEST: Self = <$raw>::NEG_INFINITY;

            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
        }
    };
}
define_float!(f32);
define_float!(f64);
