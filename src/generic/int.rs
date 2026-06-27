use crate::{
    CommonSimdTrait, FloatTransmutableSimdTrait, IntSimdTrait, MaskTrait,
    generic::{Float32, Float64},
    mask::bit_mask::BitMask1,
    traits::IntTrait,
};

// CommonSimdTrait: abs, is_sign_positive, is_sign_negative, extract_most_effective_bits, ?copysign
// IntSimdTrait: saturating_abs
macro_rules! define_int {
    ($Name:ident, $Raw:ty, $IntSimd:ty, $UintSimd:ty, $base_impl:ident, $int_impl:ident) => {
        #[derive(Copy, Clone)]
        #[repr(transparent)]
        pub struct $Name(pub(crate) $Raw);

        impl CommonSimdTrait for $Name {
            type Scalar = $Raw;
            type Mask = BitMask1;
            type FixedArray = [$Raw; 1];

            type IntSimd = $IntSimd;
            type UintSimd = $UintSimd;
            #[inline(always)]
            fn transmute_int(self) -> Self::IntSimd {
                <$IntSimd>::splat(self.0 as <$IntSimd as CommonSimdTrait>::Scalar)
            }
            #[inline(always)]
            fn transmute_uint(self) -> Self::UintSimd {
                <$UintSimd>::splat(self.0 as <$UintSimd as CommonSimdTrait>::Scalar)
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
            fn splat(value: Self::Scalar) -> Self {
                Self(value)
            }
            #[inline(always)]
            fn zero() -> Self {
                Self(0)
            }
            #[inline(always)]
            fn scalar_other_zero(value: Self::Scalar) -> Self {
                Self(value)
            }
            #[inline(always)]
            fn iota() -> Self {
                Self(0)
            }
            #[inline(always)]
            fn iota_reverse() -> Self {
                Self(0)
            }

            #[inline(always)]
            fn simd_fast_max(self, rhs: Self) -> Self {
                if self.0 > rhs.0 { self } else { rhs }
            }
            #[inline(always)]
            fn simd_fast_min(self, rhs: Self) -> Self {
                if self.0 < rhs.0 { self } else { rhs }
            }
            trait_impl_int_minmax!();

            #[inline(always)]
            fn blend(self, mask: Self::Mask, no: Self) -> Self {
                if mask.0 { self } else { no }
            }

            #[inline(always)]
            fn index_of(self, value: Self::Scalar) -> Option<usize> {
                if self.0 == value { Some(0) } else { None }
            }
            #[inline(always)]
            fn last_index_of(self, value: Self::Scalar) -> Option<usize> {
                if self.0 == value { Some(0) } else { None }
            }
            #[inline(always)]
            fn count(self, value: Self::Scalar) -> usize {
                if self.0 == value { 1 } else { 0 }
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

            $base_impl!();
        }

        impl core::ops::Add for $Name {
            type Output = Self;
            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                Self(self.0.wrapping_add(rhs.0))
            }
        }
        impl core::ops::Sub for $Name {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                Self(self.0.wrapping_sub(rhs.0))
            }
        }
        impl core::ops::Mul for $Name {
            type Output = Self;
            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                Self(self.0.wrapping_mul(rhs.0))
            }
        }
        impl core::ops::Neg for $Name {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self(self.0.wrapping_neg())
            }
        }

        impl IntSimdTrait for $Name {
            #[inline(always)]
            fn mulhi(self, rhs: Self) -> Self {
                Self(self.0.mulhi(rhs.0))
            }

            #[inline(always)]
            fn reduce_and(self) -> Self::Scalar {
                self.0
            }
            #[inline(always)]
            fn reduce_or(self) -> Self::Scalar {
                self.0
            }
            #[inline(always)]
            fn reduce_xor(self) -> Self::Scalar {
                self.0
            }

            #[inline(always)]
            fn saturating_add(self, rhs: Self) -> Self {
                Self(self.0.saturating_add(rhs.0))
            }
            #[inline(always)]
            fn saturating_sub(self, rhs: Self) -> Self {
                Self(self.0.saturating_sub(rhs.0))
            }

            #[inline(always)]
            fn rol(self, count: Self) -> Self {
                Self(self.0.rotate_left(count.0 as u32))
            }
            #[inline(always)]
            fn ror(self, count: Self) -> Self {
                Self(self.0.rotate_right(count.0 as u32))
            }

            #[inline(always)]
            fn popcount(self) -> Self {
                Self(self.0.count_ones() as $Raw)
            }
            #[inline(always)]
            fn clz(self) -> Self {
                Self(self.0.leading_zeros() as $Raw)
            }
            #[inline(always)]
            fn ctz(self) -> Self {
                Self(self.0.trailing_zeros() as $Raw)
            }

            $int_impl!();
        }

        impl core::ops::BitAnd for $Name {
            type Output = Self;
            #[inline(always)]
            fn bitand(self, rhs: Self) -> Self {
                Self(self.0 & rhs.0)
            }
        }
        impl core::ops::BitOr for $Name {
            type Output = Self;
            #[inline(always)]
            fn bitor(self, rhs: Self) -> Self {
                Self(self.0 | rhs.0)
            }
        }
        impl core::ops::BitXor for $Name {
            type Output = Self;
            #[inline(always)]
            fn bitxor(self, rhs: Self) -> Self {
                Self(self.0 ^ rhs.0)
            }
        }
        impl core::ops::Not for $Name {
            type Output = Self;
            #[inline(always)]
            fn not(self) -> Self {
                Self(!self.0)
            }
        }
        impl core::ops::Shl<Self> for $Name {
            type Output = Self;
            #[inline(always)]
            fn shl(self, rhs: Self) -> Self {
                unsafe { Self(self.0.unchecked_shl(rhs.0 as u32)) }
            }
        }
        impl core::ops::Shr<Self> for $Name {
            type Output = Self;
            #[inline(always)]
            fn shr(self, rhs: Self) -> Self {
                unsafe { Self(self.0.unchecked_shr(rhs.0 as u32)) }
            }
        }

        impl From<$Name> for $Raw {
            #[inline(always)]
            fn from(value: $Name) -> Self {
                value.0
            }
        }

        impl_for_simd_common!($Name);
        impl_for_simd_int!($Name);
    };
}

macro_rules! sint_impl_base {
    () => {
        #[inline(always)]
        fn abs(self) -> Self {
            Self(self.0.wrapping_abs())
        }
        #[inline(always)]
        fn is_sign_positive(self) -> Self::Mask {
            BitMask1(self.0 >= 0)
        }
        #[inline(always)]
        fn is_sign_negative(self) -> Self::Mask {
            BitMask1(self.0 < 0)
        }
        #[inline(always)]
        fn extract_most_effective_bits(self) -> usize {
            self.0.is_negative() as usize
        }
    };
}
macro_rules! sint_impl_int {
    () => {
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            crate::generic::fallback::sint_saturating_abs(self)
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            crate::generic::fallback::sint_saturating_neg(self)
        }
    };
}

macro_rules! uint_impl_base {
    () => {
        #[inline(always)]
        fn abs(self) -> Self {
            self
        }
        #[inline(always)]
        fn is_sign_positive(self) -> Self::Mask {
            BitMask1::splat_true()
        }
        #[inline(always)]
        fn is_sign_negative(self) -> Self::Mask {
            BitMask1::splat_false()
        }
        #[inline(always)]
        fn extract_most_effective_bits(self) -> usize {
            ((self.0 & Self::Scalar::SIGN_MASK) != 0) as usize
        }
        #[inline(always)]
        fn copysign(self, _sign: Self) -> Self {
            self
        }
    };
}
macro_rules! uint_impl_int {
    () => {
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            crate::generic::fallback::uint_saturating_abs(self)
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            crate::generic::fallback::uint_saturating_neg(self)
        }
    };
}

define_int!(Int8, i8, Int8, Uint8, sint_impl_base, sint_impl_int);
define_int!(Int16, i16, Int16, Uint16, sint_impl_base, sint_impl_int);
define_int!(Int32, i32, Int32, Uint32, sint_impl_base, sint_impl_int);
define_int!(Int64, i64, Int64, Uint64, sint_impl_base, sint_impl_int);

define_int!(Uint8, u8, Int8, Uint8, uint_impl_base, uint_impl_int);
define_int!(Uint16, u16, Int16, Uint16, uint_impl_base, uint_impl_int);
define_int!(Uint32, u32, Int32, Uint32, uint_impl_base, uint_impl_int);
define_int!(Uint64, u64, Int64, Uint64, uint_impl_base, uint_impl_int);

impl FloatTransmutableSimdTrait for Int32 {
    type FloatSimd = Float32;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        Float32::splat(f32::from_bits(self.0 as u32))
    }
}

impl FloatTransmutableSimdTrait for Uint32 {
    type FloatSimd = Float32;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        Float32::splat(f32::from_bits(self.0))
    }
}

impl FloatTransmutableSimdTrait for Int64 {
    type FloatSimd = Float64;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        Float64::splat(f64::from_bits(self.0 as u64))
    }
}

impl FloatTransmutableSimdTrait for Uint64 {
    type FloatSimd = Float64;

    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        Float64::splat(f64::from_bits(self.0))
    }
}
