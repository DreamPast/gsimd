use crate::{
    CommonSimdTrait, FloatSimdTrait,
    generic::{Int32, Int64, Uint32, Uint64},
    mask::bit_mask::BitMask1,
    traits::FloatTrait,
};

macro_rules! define_float {
    ($Name:ident, $Raw:ty, $IntRaw:ty, $IntSimd:ty, $UintSimd:ty) => {
        #[derive(Copy, Clone)]
        #[repr(transparent)]
        pub struct $Name($Raw);

        impl CommonSimdTrait for $Name {
            type Scalar = $Raw;
            type Mask = BitMask1;
            type FixedArray = [$Raw; 1];

            type IntSimd = $IntSimd;
            type UintSimd = $UintSimd;
            #[inline(always)]
            fn transmute_int(self) -> Self::IntSimd {
                <$IntSimd>::splat(self.0.to_bits() as <$IntSimd as CommonSimdTrait>::Scalar)
            }
            #[inline(always)]
            fn transmute_uint(self) -> Self::UintSimd {
                <$UintSimd>::splat(self.0.to_bits() as <$UintSimd as CommonSimdTrait>::Scalar)
            }

            #[inline(always)]
            fn mul_add(self, mul: Self, add: Self) -> Self {
                Self(self.0.mul_add(mul.0, add.0))
            }
            #[inline(always)]
            fn mul_sub(self, mul: Self, sub: Self) -> Self {
                Self(self.0.mul_add(mul.0, -sub.0))
            }

            #[inline(always)]
            fn simd_lt(self, rhs: Self) -> Self::Mask {
                BitMask1(self.0 < rhs.0)
            }
            #[inline(always)]
            fn simd_le(self, rhs: Self) -> Self::Mask {
                BitMask1(self.0 <= rhs.0)
            }
            #[inline(always)]
            fn simd_eq(self, rhs: Self) -> Self::Mask {
                BitMask1(self.0 == rhs.0)
            }
            #[inline(always)]
            fn simd_ne(self, rhs: Self) -> Self::Mask {
                BitMask1(self.0 != rhs.0)
            }

            #[inline(always)]
            fn is_sign_positive(self) -> Self::Mask {
                BitMask1(self.0.is_sign_positive())
            }
            #[inline(always)]
            fn is_sign_negative(self) -> Self::Mask {
                BitMask1(self.0.is_sign_negative())
            }
            #[inline(always)]
            fn abs(self) -> Self {
                Self(self.0.abs())
            }
            #[inline(always)]
            fn copysign(self, sign: Self) -> Self {
                Self(self.0.copysign(sign.0))
            }

            #[inline(always)]
            fn splat(value: Self::Scalar) -> Self {
                Self(value)
            }
            #[inline(always)]
            fn zero() -> Self {
                Self(0.0)
            }
            #[inline(always)]
            fn scalar_other_zero(value: Self::Scalar) -> Self {
                Self(value)
            }
            #[inline(always)]
            fn iota() -> Self {
                Self(0.0)
            }
            #[inline(always)]
            fn iota_reverse() -> Self {
                Self(0.0)
            }

            #[inline(always)]
            fn simd_max(self, rhs: Self) -> Self {
                Self(<$Raw as FloatTrait>::ieee_max(self.0, rhs.0))
            }
            #[inline(always)]
            fn simd_max_number(self, rhs: Self) -> Self {
                Self(<$Raw as FloatTrait>::ieee_max_number(self.0, rhs.0))
            }

            #[inline(always)]
            fn simd_min(self, rhs: Self) -> Self {
                Self(<$Raw as FloatTrait>::ieee_min(self.0, rhs.0))
            }
            #[inline(always)]
            fn simd_min_number(self, rhs: Self) -> Self {
                Self(<$Raw as FloatTrait>::ieee_min_number(self.0, rhs.0))
            }

            #[inline(always)]
            fn blend(self, mask: Self::Mask, no: Self) -> Self {
                if mask.0 { self } else { no }
            }

            #[inline(always)]
            fn extract_most_effective_bits(self) -> usize {
                self.0.is_sign_negative() as usize
            }

            #[inline(always)]
            fn shuffle(self, indices: Self::IntSimd) -> Self {
                debug_assert!(indices.0 == 0);
                self
            }
            #[inline(always)]
            fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
                debug_assert!(indices.0 == 0 || indices.0 == 1);
                if indices.0 == 0 { self } else { rhs }
            }
            #[inline(always)]
            fn reverse(self) -> Self {
                self
            }
            #[inline(always)]
            fn rotate_left<const OFFSET: usize>(self) -> Self {
                self
            }
            #[inline(always)]
            fn rotate_right<const OFFSET: usize>(self) -> Self {
                self
            }
            #[inline(always)]
            fn interleave(self, rhs: Self) -> (Self, Self) {
                (self, rhs)
            }
            #[inline(always)]
            fn deinterleave(self, rhs: Self) -> (Self, Self) {
                (self, rhs)
            }

            #[inline(always)]
            fn reduce_add(self) -> Self::Scalar {
                self.0
            }
            #[inline(always)]
            fn reduce_mul(self) -> Self::Scalar {
                self.0
            }
            #[inline(always)]
            fn reduce_min(self) -> Self::Scalar {
                self.0
            }
            #[inline(always)]
            fn reduce_max(self) -> Self::Scalar {
                self.0
            }
        }

        impl core::ops::Add for $Name {
            type Output = Self;
            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                Self(self.0 + rhs.0)
            }
        }
        impl core::ops::Sub for $Name {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                Self(self.0 - rhs.0)
            }
        }
        impl core::ops::Mul for $Name {
            type Output = Self;
            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                Self(self.0 * rhs.0)
            }
        }
        impl core::ops::Neg for $Name {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self(-self.0)
            }
        }

        impl FloatSimdTrait for $Name {
            #[inline(always)]
            fn is_finite(self) -> Self::Mask {
                BitMask1(self.0.is_finite())
            }
            #[inline(always)]
            fn is_infinity(self) -> Self::Mask {
                BitMask1(self.0.is_infinite())
            }
            #[inline(always)]
            fn is_normal(self) -> Self::Mask {
                BitMask1(self.0.is_normal())
            }
            #[inline(always)]
            fn is_subnormal(self) -> Self::Mask {
                BitMask1(self.0.is_subnormal())
            }
            #[inline(always)]
            fn is_nan(self) -> Self::Mask {
                BitMask1(self.0.is_nan())
            }
            #[inline(always)]
            fn is_zero(self) -> Self::Mask {
                BitMask1(self.0 == 0.0)
            }

            #[inline(always)]
            fn is_positive_infinity(self) -> Self::Mask {
                BitMask1(self.0 == <$Raw>::INFINITY)
            }
            #[inline(always)]
            fn is_negative_infinity(self) -> Self::Mask {
                BitMask1(self.0 == <$Raw>::NEG_INFINITY)
            }
            #[inline(always)]
            fn is_positive_zero(self) -> Self::Mask {
                BitMask1(self.0.to_bits() == (0.0 as $Raw).to_bits())
            }
            #[inline(always)]
            fn is_negative_zero(self) -> Self::Mask {
                BitMask1(self.0.to_bits() == (-0.0 as $Raw).to_bits())
            }

            #[inline(always)]
            fn sqrt(self) -> Self {
                Self(<$Raw as FloatTrait>::sqrt(self.0))
            }

            #[inline(always)]
            fn trunc(self) -> Self {
                Self(<$Raw as FloatTrait>::trunc(self.0))
            }
            #[inline(always)]
            fn ceil(self) -> Self {
                Self(<$Raw as FloatTrait>::ceil(self.0))
            }
            #[inline(always)]
            fn floor(self) -> Self {
                Self(<$Raw as FloatTrait>::floor(self.0))
            }
            #[inline(always)]
            fn round_away(self) -> Self {
                Self(<$Raw as FloatTrait>::round_away(self.0))
            }
            #[inline(always)]
            fn round_even(self) -> Self {
                Self(<$Raw as FloatTrait>::round_even(self.0))
            }

            trait_impl_round_int!($Raw, $IntRaw);
        }

        impl core::ops::Div for $Name {
            type Output = Self;
            #[inline(always)]
            fn div(self, rhs: Self) -> Self {
                Self(self.0 / rhs.0)
            }
        }

        impl From<$Name> for $Raw {
            #[inline(always)]
            fn from(value: $Name) -> Self {
                value.0
            }
        }

        impl_for_simd_common!($Name);
        impl_for_simd_float!($Name);
    };
}

define_float!(Float32, f32, i32, Int32, Uint32);
define_float!(Float64, f64, i64, Int64, Uint64);
