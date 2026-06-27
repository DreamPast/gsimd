macro_rules! impl_wasm_float {
    (
        $Simd:ident, $Raw:ty, $IntRaw:ty, $L:tt, $Mask:ty, $IntSimd:ty, $UintSimd:ty,
        [$splat:ident, $bitmask:ident, $shuffle:ident],
        [$add:ident, $sub:ident, $mul:ident, $div:ident],
        [$lt:ident, $le:ident, $gt:ident, $ge:ident, $eq:ident, $ne:ident],
       $neg:ident, $sqrt:ident, $min:ident, $max:ident,
        [$floor:ident, $ceil:ident, $trunc:ident, $nearest:ident]
    ) => {
        impl CommonSimdTrait for $Simd {
            type Scalar = $Raw;
            type Mask = $Mask;
            type FixedArray = [$Raw; $L];

            type IntSimd = $IntSimd;
            type UintSimd = $UintSimd;

            #[inline(always)]
            fn transmute_int(self) -> Self::IntSimd {
                unsafe { core::mem::transmute(self) }
            }
            #[inline(always)]
            fn transmute_uint(self) -> Self::UintSimd {
                unsafe { core::mem::transmute(self) }
            }

            crate::wasm32::simd128::macros::_impl_compare!($Mask, $lt, $le, $gt, $ge, $eq, $ne);

            trait_impl_float_sign!();

            #[inline(always)]
            fn splat(value: Self::Scalar) -> Self {
                Self($splat(value))
            }
            #[inline(always)]
            fn zero() -> Self {
                Self::splat(0.0)
            }
            #[inline(always)]
            fn scalar_other_zero(value: Self::Scalar) -> Self {
                let mut arr = [0.0; $L];
                arr[0] = value;
                Self::from_array(arr)
            }
            #[inline(always)]
            fn iota() -> Self {
                Self::from_fn(
                    #[inline(always)]
                    |i| i as $Raw,
                )
            }
            #[inline(always)]
            fn iota_reverse() -> Self {
                Self::from_fn(
                    #[inline(always)]
                    |i| ($L - 1 - i) as $Raw,
                )
            }

            #[inline(always)]
            fn simd_fast_max(self, rhs: Self) -> Self {
                Self($max(self.0, rhs.0))
            }
            #[inline(always)]
            fn simd_fast_min(self, rhs: Self) -> Self {
                Self($min(self.0, rhs.0))
            }
            trait_impl_float_minmax!();

            #[inline(always)]
            fn blend(self, mask: Self::Mask, no: Self) -> Self {
                Self(v128_bitselect(self.0, no.0, mask.0))
            }

            #[inline(always)]
            fn extract_most_effective_bits(self) -> usize {
                $bitmask(self.0) as usize
            }

            #[inline(always)]
            fn shuffle(self, indices: Self::IntSimd) -> Self {
                Self($crate::wasm32::simd128::macros::wasm_shuffle!(
                    self.0, indices.0, $L
                ))
            }
            #[inline(always)]
            fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
                Self($crate::wasm32::simd128::macros::wasm_shuffle_between!(
                    self.0, indices.0, rhs.0, $L
                ))
            }
            #[inline(always)]
            fn reverse(self) -> Self {
                Self($crate::wasm32::simd128::macros::shuffle_self_reverse!(
                    $shuffle, $L, self.0
                ))
            }
            #[inline(always)]
            fn rotate_left<const OFFSET: usize>(self) -> Self {
                let off = OFFSET % $L;
                Self($crate::wasm32::simd128::macros::wasm_rotate_left_const!(
                    $shuffle, $L, self.0, off
                ))
            }
            #[inline(always)]
            fn rotate_right<const OFFSET: usize>(self) -> Self {
                let off = OFFSET % $L;
                Self($crate::wasm32::simd128::macros::wasm_rotate_right_const!(
                    $shuffle, $L, self.0, off
                ))
            }
            #[inline(always)]
            fn interleave(self, rhs: Self) -> (Self, Self) {
                (
                    Self($crate::wasm32::simd128::macros::shuffle_interleave_lo!(
                        $shuffle, $L, self.0, rhs.0
                    )),
                    Self($crate::wasm32::simd128::macros::shuffle_interleave_hi!(
                        $shuffle, $L, self.0, rhs.0
                    )),
                )
            }
            #[inline(always)]
            fn deinterleave(self, rhs: Self) -> (Self, Self) {
                (
                    Self($crate::wasm32::simd128::macros::shuffle_deinterleave_a!(
                        $shuffle, $L, self.0, rhs.0
                    )),
                    Self($crate::wasm32::simd128::macros::shuffle_deinterleave_b!(
                        $shuffle, $L, self.0, rhs.0
                    )),
                )
            }
        }

        crate::wasm32::simd128::macros::_impl_arith!($Simd, $add, $sub, $mul, $neg);

        impl FloatSimdTrait for $Simd {
            #[inline(always)]
            fn is_finite(self) -> Self::Mask {
                !self.simd_ne(self)
                    & !self.simd_eq(Self::splat(<$Raw>::INFINITY))
                    & !self.simd_eq(Self::splat(<$Raw>::NEG_INFINITY))
            }
            #[inline(always)]
            fn is_infinity(self) -> Self::Mask {
                self.simd_eq(Self::splat(<$Raw>::INFINITY))
                    | self.simd_eq(Self::splat(<$Raw>::NEG_INFINITY))
            }
            #[inline(always)]
            fn is_normal(self) -> Self::Mask {
                let is_finite = self.is_finite();
                let abs_self = self.abs();
                let ge_min = abs_self.simd_ge(Self::splat(<$Raw>::MIN_POSITIVE));
                is_finite & ge_min
            }
            #[inline(always)]
            fn is_subnormal(self) -> Self::Mask {
                let abs_self = self.abs();
                let not_zero = !self.simd_eq(Self::zero());
                let lt_min = abs_self.simd_lt(Self::splat(<$Raw>::MIN_POSITIVE));
                not_zero & lt_min
            }
            #[inline(always)]
            fn is_nan(self) -> Self::Mask {
                self.simd_ne(self)
            }
            #[inline(always)]
            fn is_zero(self) -> Self::Mask {
                self.simd_eq(Self::zero())
            }

            #[inline(always)]
            fn is_positive_infinity(self) -> Self::Mask {
                self.simd_eq(Self::splat(<$Raw>::INFINITY))
            }
            #[inline(always)]
            fn is_negative_infinity(self) -> Self::Mask {
                self.simd_eq(Self::splat(<$Raw>::NEG_INFINITY))
            }
            #[inline(always)]
            fn is_positive_zero(self) -> Self::Mask {
                self.transmute_uint().simd_eq(Self::UintSimd::splat(0))
            }
            #[inline(always)]
            fn is_negative_zero(self) -> Self::Mask {
                use crate::IntTrait;
                self.transmute_uint().simd_eq(Self::UintSimd::splat(
                    <Self::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK,
                ))
            }

            #[inline(always)]
            fn sqrt(self) -> Self {
                Self($sqrt(self.0))
            }
            #[inline(always)]
            fn trunc(self) -> Self {
                Self($trunc(self.0))
            }
            #[inline(always)]
            fn ceil(self) -> Self {
                Self($ceil(self.0))
            }
            #[inline(always)]
            fn floor(self) -> Self {
                Self($floor(self.0))
            }
            #[inline(always)]
            fn round_away(self) -> Self {
                self.map(
                    #[inline(always)]
                    |x| x.round_away(),
                )
            }
            #[inline(always)]
            fn round_even(self) -> Self {
                Self($nearest(self.0))
            }

            trait_impl_round_int!($Raw, $IntRaw);
        }

        impl core::ops::Div for $Simd {
            type Output = Self;
            #[inline(always)]
            fn div(self, rhs: Self) -> Self {
                Self($div(self.0, rhs.0))
            }
        }

        impl_for_simd_common!($Simd);
        impl_for_simd_float!($Simd);
    };
}

pub(in crate::wasm32::simd128) use impl_wasm_float;
