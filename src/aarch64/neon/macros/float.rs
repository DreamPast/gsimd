macro_rules! neon_reduce_add_float {
    (f32, $v:expr) => {
        unsafe { core::arch::aarch64::vaddvq_f32($v.0) }
    };
    (f64, $v:expr) => {
        unsafe { core::arch::aarch64::vaddvq_f64($v.0) }
    };
}

macro_rules! neon_impl_reduce_minmax_float {
    (f32) => {
        #[inline(always)]
        fn reduce_min(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vminvq_f32(self.0) }
        }
        #[inline(always)]
        fn reduce_max(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vmaxvq_f32(self.0) }
        }
    };
    (f64) => {
        #[inline(always)]
        fn reduce_min(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vminvq_f64(self.0) }
        }
        #[inline(always)]
        fn reduce_max(self) -> Self::Scalar {
            unsafe { core::arch::aarch64::vmaxvq_f64(self.0) }
        }
    };
}

macro_rules! impl_neon_float {
    (
        $Simd:ident, $Raw:ty, $IntRaw:ty, $L:tt, $Tag:tt, $Mask:ty, $IntSimd:ty, $UintSimd:ty,
        [$splat:ident],
        [$add:ident, $sub:ident, $mul:ident, $div:ident],
        [$lt:ident, $le:ident, $gt:ident, $ge:ident, $eq:ident],
        $neg:ident, $abs:ident, $fma:ident, $fms:ident, $sqrt:ident, $max:ident, $min:ident,
        [$max_num:ident, $min_num:ident],
        [$recip:ident, $rsqrt:ident],
        [$floor:ident, $ceil:ident, $trunc:ident, $nearest:ident, $away:ident],
        $cvt_int:ident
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

            crate::aarch64::neon::macros::_impl_compare!(signed, $Mask, $lt, $le, $gt, $ge, $eq);

            #[inline(always)]
            fn is_sign_positive(self) -> Self::Mask {
                use $crate::IntTrait;
                let sign_mask = <Self::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK;
                (self.transmute_uint() & Self::UintSimd::splat(sign_mask))
                    .simd_eq(Self::UintSimd::zero())
            }
            #[inline(always)]
            fn is_sign_negative(self) -> Self::Mask {
                use $crate::IntTrait;
                let sign_mask = <Self::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK;
                (self.transmute_uint() & Self::UintSimd::splat(sign_mask))
                    .simd_ne(Self::UintSimd::zero())
            }
            #[inline(always)]
            fn abs(self) -> Self {
                unsafe { Self($abs(self.0)) }
            }
            #[inline(always)]
            fn mask_abs(self, mask: Self::Mask, alter: Self) -> Self {
                self.abs().blend(mask, alter)
            }
            #[inline(always)]
            fn maskz_abs(self, mask: Self::Mask) -> Self {
                self.abs().blendz(mask)
            }
            #[inline(always)]
            fn copysign(self, sign: Self) -> Self {
                use $crate::IntTrait;
                let sign_mask = <Self::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK;
                let value_mask = <Self::UintSimd as CommonSimdTrait>::Scalar::FULL ^ sign_mask;
                let value = self.transmute_uint() & Self::UintSimd::splat(value_mask);
                let sign = sign.transmute_uint() & Self::UintSimd::splat(sign_mask);
                unsafe { core::mem::transmute(value | sign) }
            }

            #[inline(always)]
            fn splat(value: Self::Scalar) -> Self {
                unsafe { Self($splat(value)) }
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
                unsafe { Self($max(self.0, rhs.0)) }
            }
            #[inline(always)]
            fn simd_fast_min(self, rhs: Self) -> Self {
                unsafe { Self($min(self.0, rhs.0)) }
            }
            #[inline(always)]
            fn simd_max(self, rhs: Self) -> Self {
                unsafe { Self($max(self.0, rhs.0)) }
            }
            #[inline(always)]
            fn simd_max_number(self, rhs: Self) -> Self {
                unsafe { Self($max_num(self.0, rhs.0)) }
            }
            #[inline(always)]
            fn simd_min(self, rhs: Self) -> Self {
                unsafe { Self($min(self.0, rhs.0)) }
            }
            #[inline(always)]
            fn simd_min_number(self, rhs: Self) -> Self {
                unsafe { Self($min_num(self.0, rhs.0)) }
            }

            #[inline(always)]
            fn blend(self, mask: Self::Mask, no: Self) -> Self {
                unsafe {
                    let mask_u8: uint8x16_t = core::mem::transmute(mask.0);
                    let yes_u8: uint8x16_t = core::mem::transmute(self.0);
                    let no_u8: uint8x16_t = core::mem::transmute(no.0);
                    Self(core::mem::transmute(core::arch::aarch64::vbslq_u8(
                        mask_u8, yes_u8, no_u8,
                    )))
                }
            }

            #[inline(always)]
            fn extract_most_effective_bits(self) -> usize {
                unsafe { <$Mask>::to_bitmask_from_raw(core::mem::transmute(self.0)) as usize }
            }

            #[inline(always)]
            fn shuffle(self, indices: Self::IntSimd) -> Self {
                unsafe {
                    Self($crate::aarch64::neon::macros::neon_shuffle!(
                        self.0, indices.0, $Tag
                    ))
                }
            }
            #[inline(always)]
            fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
                unsafe {
                    Self($crate::aarch64::neon::macros::neon_shuffle_between!(
                        self.0, indices.0, rhs.0, $Tag
                    ))
                }
            }
            #[inline(always)]
            fn reverse(self) -> Self {
                Self(crate::aarch64::neon::macros::_neon_reverse!(self.0, $Tag))
            }
            #[inline(always)]
            fn rotate_left<const OFFSET: usize>(self) -> Self {
                Self($crate::aarch64::neon::macros::_neon_rotate_left!(
                    self.0, $Tag, OFFSET
                ))
            }
            #[inline(always)]
            fn rotate_right<const OFFSET: usize>(self) -> Self {
                Self($crate::aarch64::neon::macros::_neon_rotate_right!(
                    self.0, $Tag, $L, OFFSET
                ))
            }
            #[inline(always)]
            fn interleave(self, rhs: Self) -> (Self, Self) {
                (
                    Self(crate::aarch64::neon::macros::_neon_interleave_lo!(
                        self.0, rhs.0, $Tag
                    )),
                    Self(crate::aarch64::neon::macros::_neon_interleave_hi!(
                        self.0, rhs.0, $Tag
                    )),
                )
            }
            #[inline(always)]
            fn deinterleave(self, rhs: Self) -> (Self, Self) {
                (
                    Self(crate::aarch64::neon::macros::_neon_deinterleave_a!(
                        self.0, rhs.0, $Tag
                    )),
                    Self(crate::aarch64::neon::macros::_neon_deinterleave_b!(
                        self.0, rhs.0, $Tag
                    )),
                )
            }

            #[inline(always)]
            fn mul_add(self, mul: Self, add: Self) -> Self {
                unsafe { Self($fma(add.0, self.0, mul.0)) }
            }
            #[inline(always)]
            fn mul_sub(self, mul: Self, sub: Self) -> Self {
                unsafe { Self($fma($neg(sub.0), self.0, mul.0)) }
            }
            #[inline(always)]
            fn neg_mul_add(self, mul: Self, add: Self) -> Self {
                unsafe { Self($fms(add.0, self.0, mul.0)) }
            }
            #[inline(always)]
            fn neg_mul_sub(self, mul: Self, sub: Self) -> Self {
                unsafe { Self($fms($neg(sub.0), self.0, mul.0)) }
            }
            #[inline(always)]
            fn reduce_add(self) -> Self::Scalar {
                $crate::aarch64::neon::macros::neon_reduce_add_float!($Tag, self)
            }
            $crate::aarch64::neon::macros::neon_impl_reduce_minmax_float!($Tag);
        }

        crate::aarch64::neon::macros::_impl_arith!($Simd, $add, $sub, $mul, $neg);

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
                unsafe { Self($sqrt(self.0)) }
            }
            #[inline(always)]
            fn estimated_recip(self) -> Self {
                unsafe { Self($recip(self.0)) }
            }
            #[inline(always)]
            fn estimated_rsqrt(self) -> Self {
                unsafe { Self($rsqrt(self.0)) }
            }
            #[inline(always)]
            fn trunc(self) -> Self {
                unsafe { Self($trunc(self.0)) }
            }
            #[inline(always)]
            fn ceil(self) -> Self {
                unsafe { Self($ceil(self.0)) }
            }
            #[inline(always)]
            fn floor(self) -> Self {
                unsafe { Self($floor(self.0)) }
            }
            #[inline(always)]
            fn round_away(self) -> Self {
                unsafe { Self($away(self.0)) }
            }
            #[inline(always)]
            fn round_even(self) -> Self {
                unsafe { Self($nearest(self.0)) }
            }

            $crate::aarch64::neon::macros::trait_impl_round_int_native!(
                $Raw, $IntRaw, $IntSimd, $cvt_int
            );
        }

        impl core::ops::Div for $Simd {
            type Output = Self;
            #[inline(always)]
            fn div(self, rhs: Self) -> Self {
                unsafe { Self($div(self.0, rhs.0)) }
            }
        }

        impl_for_simd_common!($Simd);
        impl_for_simd_float!($Simd);
    };
}

macro_rules! trait_impl_round_int_native {
    ($FloatRaw:ty, $IntRaw:ty, $IntSimd:ty, $cvt:ident) => {
        #[inline(always)]
        fn trunc_int(self) -> Self::IntSimd {
            let rounded = self.trunc();
            rounded.fast_trunc_int().blend(
                rounded.simd_ge(Self::splat(<$IntRaw>::MIN as $FloatRaw))
                    & rounded.simd_lt(Self::splat((<$IntRaw>::MAX as $FloatRaw) + 1.0)),
                <Self::IntSimd as $crate::CommonSimdTrait>::zero(),
            )
        }
        #[inline(always)]
        fn fast_trunc_int(self) -> Self::IntSimd {
            unsafe { <$IntSimd>::from($cvt(self.0)) }
        }
        #[inline(always)]
        fn ceil_int(self) -> Self::IntSimd {
            let rounded = self.ceil();
            rounded.fast_trunc_int().blend(
                rounded.simd_ge(Self::splat(<$IntRaw>::MIN as $FloatRaw))
                    & rounded.simd_lt(Self::splat((<$IntRaw>::MAX as $FloatRaw) + 1.0)),
                <Self::IntSimd as $crate::CommonSimdTrait>::zero(),
            )
        }
        #[inline(always)]
        fn fast_ceil_int(self) -> Self::IntSimd {
            unsafe { <$IntSimd>::from($cvt(self.ceil().0)) }
        }
        #[inline(always)]
        fn floor_int(self) -> Self::IntSimd {
            let rounded = self.floor();
            rounded.fast_trunc_int().blend(
                rounded.simd_ge(Self::splat(<$IntRaw>::MIN as $FloatRaw))
                    & rounded.simd_lt(Self::splat((<$IntRaw>::MAX as $FloatRaw) + 1.0)),
                <Self::IntSimd as $crate::CommonSimdTrait>::zero(),
            )
        }
        #[inline(always)]
        fn fast_floor_int(self) -> Self::IntSimd {
            unsafe { <$IntSimd>::from($cvt(self.floor().0)) }
        }
        #[inline(always)]
        fn round_away_int(self) -> Self::IntSimd {
            let rounded = self.round_away();
            rounded.fast_trunc_int().blend(
                rounded.simd_ge(Self::splat(<$IntRaw>::MIN as $FloatRaw))
                    & rounded.simd_lt(Self::splat((<$IntRaw>::MAX as $FloatRaw) + 1.0)),
                <Self::IntSimd as $crate::CommonSimdTrait>::zero(),
            )
        }
        #[inline(always)]
        fn fast_round_away_int(self) -> Self::IntSimd {
            unsafe { <$IntSimd>::from($cvt(self.round_away().0)) }
        }
        #[inline(always)]
        fn round_even_int(self) -> Self::IntSimd {
            let rounded = self.round_even();
            rounded.fast_trunc_int().blend(
                rounded.simd_ge(Self::splat(<$IntRaw>::MIN as $FloatRaw))
                    & rounded.simd_lt(Self::splat((<$IntRaw>::MAX as $FloatRaw) + 1.0)),
                <Self::IntSimd as $crate::CommonSimdTrait>::zero(),
            )
        }
        #[inline(always)]
        fn fast_round_even_int(self) -> Self::IntSimd {
            unsafe { <$IntSimd>::from($cvt(self.round_even().0)) }
        }
    };
}

pub(in crate::aarch64::neon) use impl_neon_float;
pub(in crate::aarch64::neon) use neon_impl_reduce_minmax_float;
pub(in crate::aarch64::neon) use neon_reduce_add_float;
pub(in crate::aarch64::neon) use trait_impl_round_int_native;
