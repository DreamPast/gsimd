use super::*;
use core::ops::{BitAnd, BitOr, BitXor};
pub trait IntTrait:
    NumTrait + BitAnd<Self, Output = Self> + BitOr<Self, Output = Self> + BitXor<Self, Output = Self>
{
    fn is_zero(self) -> bool;

    fn ctz(self) -> u32;
    fn clz(self) -> u32;
    fn popcount(self) -> u32;
    fn bitreverse(self) -> Self;
    fn wrapping_abs_diff(self, rhs: Self) -> Self;

    fn rem_usize(self, rhs: usize) -> usize;
    fn to_usize(self) -> usize;

    fn mulhi(self, rhs: Self) -> Self;

    const SIGN_MASK: Self;
    const MANTISSA_MASK: Self;
    const FULL: Self;
}

macro_rules! define {
    ($Raw:ty, $Wide: ty) => {
        impl IntTrait for $Raw {
            #[inline(always)]
            fn is_zero(self) -> bool {
                self == 0
            }

            #[inline(always)]
            fn ctz(self) -> u32 {
                self.trailing_zeros()
            }
            #[inline(always)]
            fn clz(self) -> u32 {
                self.leading_zeros()
            }
            #[inline(always)]
            fn popcount(self) -> u32 {
                self.count_ones()
            }
            #[inline(always)]
            fn bitreverse(self) -> Self {
                self.reverse_bits()
            }
            #[inline(always)]
            fn wrapping_abs_diff(self, rhs: Self) -> Self {
                if self >= rhs {
                    self.wrapping_sub(rhs)
                } else {
                    rhs.wrapping_sub(self)
                }
            }

            #[inline(always)]
            fn rem_usize(self, rhs: usize) -> usize {
                (self as usize) % rhs
            }
            #[inline(always)]
            fn to_usize(self) -> usize {
                self as usize
            }

            #[inline(always)]
            fn mulhi(self, rhs: Self) -> Self {
                ((self as $Wide).wrapping_mul(rhs as $Wide)
                    >> const { core::mem::size_of::<$Raw>() * 8 }) as $Raw
            }

            const SIGN_MASK: Self = (1 as Self) << (core::mem::size_of::<Self>() * 8 - 1);
            const MANTISSA_MASK: Self =
                ((1 as Self) << (core::mem::size_of::<Self>() * 8 - 1)).wrapping_sub(1);
            const FULL: Self = (0 as $Raw).wrapping_sub(1);
        }
    };
}

define!(i8, i16);
define!(i16, i32);
define!(i32, i64);
define!(i64, i128);

define!(u8, u16);
define!(u16, u32);
define!(u32, u64);
define!(u64, u128);

pub trait SintTrait: IntTrait {}
impl SintTrait for i8 {}
impl SintTrait for i16 {}
impl SintTrait for i32 {}
impl SintTrait for i64 {}

pub trait UintTrait: IntTrait {}
impl UintTrait for u8 {}
impl UintTrait for u16 {}
impl UintTrait for u32 {}
impl UintTrait for u64 {}
