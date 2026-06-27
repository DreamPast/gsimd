#![allow(unused_macros)]

macro_rules! _impl_assign_binary {
    (
        $Simd:ident $([ $($simd_generic:tt)* ])*,
        $Op:ident, $op: ident, $sign:tt
        $(, [$($impl_args:tt)*] [$($where_clause:tt)*] )*
    ) => {
        impl $(<$($impl_args)*>)? core::ops::$Op for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            #[inline(always)]
            fn $op(&mut self, rhs: Self) {
                *self = ((*self) $sign (rhs));
            }
        }
    };
}
macro_rules! _impl_binop {
    (
        $Simd:ident $([ $($simd_generic:tt)* ])*,
        $Op:ident, $op: ident
        $(, [$($impl_args:tt)*] [$($where_clause:tt)*] )*
    ) => {
        impl $(<$($impl_args)*>)? core::ops::$Op<<$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::Scalar>
            for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            type Output = Self;
            #[inline(always)]
            fn $op(self, rhs: <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::Scalar) -> Self {
                <Self as core::ops::$Op>::$op(self, Self::splat(rhs))
            }
        }
    };
}
macro_rules! _impl_scalar_assign_binary {
    (
        $Simd:ident $([ $($simd_generic:tt)* ])*,
        $Op:ident, $op: ident, $sign:tt
        $(, [$($impl_args:tt)*] [$($where_clause:tt)*] )*
    ) => {
        impl $(<$($impl_args)*>)? core::ops::$Op<<$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::Scalar>
            for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            #[inline(always)]
            fn $op(&mut self, rhs: <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::Scalar) {
                *self = ((*self) $sign Self::splat(rhs));
            }
        }
    };
}
macro_rules! _impl_reverse_binop {
    (
        $Simd:ident $([ $($simd_generic:tt)* ])*,
        $Op:ident, $op: ident
        $(, [$($impl_args:tt)*] [$($where_clause:tt)*] )*
    ) => {
        impl $(<$($impl_args)*>)? core::ops::$Op<$Simd$(<$($simd_generic)*>)?>
            for <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::Scalar
        where $($($where_clause)*)?
        {
            type Output = $Simd$(<$($simd_generic)*>)?;
            #[inline(always)]
            fn $op(self, rhs: $Simd$(<$($simd_generic)*>)?) -> Self::Output {
                <Self::Output as core::ops::$Op>::$op(Self::Output::splat(self), rhs)
            }
        }
    };
}

macro_rules! impl_for_simd_common {
    ($Simd:ident $([ $($simd_generic:tt)* ])* $(, [$($impl_args:tt)*] [$($where_clause:tt)*] )*) => {
        _impl_binop!($Simd$([$($simd_generic)*])?, Add, add $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_binop!($Simd$([$($simd_generic)*])?, Sub, sub $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_binop!($Simd$([$($simd_generic)*])?, Mul, mul $(,[$($impl_args)*] [$($where_clause)*])*);

        _impl_scalar_assign_binary!($Simd$([$($simd_generic)*])?, AddAssign, add_assign, + $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_scalar_assign_binary!($Simd$([$($simd_generic)*])?, SubAssign, sub_assign, - $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_scalar_assign_binary!($Simd$([$($simd_generic)*])?, MulAssign, mul_assign, * $(,[$($impl_args)*] [$($where_clause)*])*);

        _impl_reverse_binop!($Simd$([$($simd_generic)*])?, Add, add $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_reverse_binop!($Simd$([$($simd_generic)*])?, Sub, sub $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_reverse_binop!($Simd$([$($simd_generic)*])?, Mul, mul $(,[$($impl_args)*] [$($where_clause)*])*);

        impl_for_simd_common_without_scalar_op!($Simd$([$($simd_generic)*])? $(,[$($impl_args)*] [$($where_clause)*])*);

        impl $(<$($impl_args)*>)? From<<$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::Scalar>
            for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            #[inline(always)]
            fn from(scalar: <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::Scalar) -> Self {
                Self::splat(scalar)
            }
        }
    };
}
macro_rules! impl_for_simd_common_without_scalar_op {
    ($Simd:ident $([ $($simd_generic:tt)* ])* $(, [$($impl_args:tt)*] [$($where_clause:tt)*] )*) => {
        _impl_assign_binary!($Simd$([$($simd_generic)*])?, AddAssign, add_assign, + $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_assign_binary!($Simd$([$($simd_generic)*])?, SubAssign, sub_assign, - $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_assign_binary!($Simd$([$($simd_generic)*])?, MulAssign, mul_assign, * $(,[$($impl_args)*] [$($where_clause)*])*);

        impl $(<$($impl_args)*>)? Default for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            #[inline(always)]
            fn default() -> Self {
                Self::zero()
            }
        }

        impl $(<$($impl_args)*>)? PartialEq for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            #[inline(always)]
            fn eq(&self, other: &Self) -> bool {
                self.eq_all(*other)
            }
        }
        #[allow(clippy::non_canonical_partial_ord_impl)]
        impl $(<$($impl_args)*>)? PartialOrd for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            #[inline(always)]
            fn partial_cmp(&self, rhs: &Self) -> Option<core::cmp::Ordering> {
                use $crate::mask::MaskTrait;
                let idx = self.simd_eq(*rhs).first_set()?;
                self[idx].partial_cmp(&rhs[idx])
            }
        }

        impl $(<$($impl_args)*>)? From<<$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::FixedArray>
            for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            #[inline(always)]
            fn from(arr: <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::FixedArray) -> Self {
                Self::from_array(arr)
            }
        }
        impl $(<$($impl_args)*>)? From<$Simd$(<$($simd_generic)*>)?>
            for <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::FixedArray
        where $($($where_clause)*)?
        {
            #[inline(always)]
            fn from(simd: $Simd$(<$($simd_generic)*>)?) -> Self {
                simd.to_array()
            }
        }

        impl $(<$($impl_args)*>)? core::fmt::Debug for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            #[inline(always)]
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                core::write!(
                    f,
                    "{}[{};{}",
                    stringify!($Simd),
                    core::any::type_name::<<Self as CommonSimdTrait>::Scalar>(),
                    <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::LANES
                )?;
                f.debug_tuple("]").field(self.as_array()).finish()
            }
        }
        impl $(<$($impl_args)*>)? IntoIterator for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            type Item = <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::Scalar;
            type IntoIter =
                <<$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::FixedArray as IntoIterator>::IntoIter;
            #[inline(always)]
            fn into_iter(self) -> Self::IntoIter {
                self.to_array().into_iter()
            }
        }
        impl <'a $(, $($impl_args)*)*> IntoIterator for &'a $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            type Item = &'a <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::Scalar;
            type IntoIter =
                <&'a <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::FixedArray as IntoIterator>::IntoIter;
            #[inline(always)]
            fn into_iter(self) -> Self::IntoIter {
                self.as_array().iter()
            }
        }
        impl <'a $(, $($impl_args)*)*> IntoIterator for &'a mut $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            type Item = &'a mut <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::Scalar;
            type IntoIter =
                <&'a mut <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::FixedArray as IntoIterator>::IntoIter;
            #[inline(always)]
            fn into_iter(self) -> Self::IntoIter {
                self.as_mut_array().iter_mut()
            }
        }

        impl $(<$($impl_args)*>)? core::ops::Index<usize> for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            type Output = <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::Scalar;
            #[inline(always)]
            fn index(&self, index: usize) -> &Self::Output {
                debug_assert!(index < <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::LANES);
                unsafe { self.as_array().get_unchecked(index) }
            }
        }
        impl $(<$($impl_args)*>)? core::ops::IndexMut<usize> for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            #[inline(always)]
            fn index_mut(&mut self, index: usize) -> &mut Self::Output {
                debug_assert!(index < <$Simd$(<$($simd_generic)*>)? as CommonSimdTrait>::LANES);
                unsafe { self.as_mut_array().get_unchecked_mut(index) }
            }
        }
    };
}

macro_rules! impl_for_simd_int {
    ($Simd:ident $([ $($simd_generic:tt)* ])* $(, [$($impl_args:tt)*] [$($where_clause:tt)*] )*) => {
        _impl_binop!($Simd$([$($simd_generic)*])?, BitAnd, bitand $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_binop!($Simd$([$($simd_generic)*])?, BitOr, bitor $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_binop!($Simd$([$($simd_generic)*])?, BitXor, bitxor $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_binop!($Simd$([$($simd_generic)*])?, Shl, shl $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_binop!($Simd$([$($simd_generic)*])?, Shr, shr $(,[$($impl_args)*] [$($where_clause)*])*);

        _impl_scalar_assign_binary!($Simd$([$($simd_generic)*])?, BitAndAssign, bitand_assign, & $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_scalar_assign_binary!($Simd$([$($simd_generic)*])?, BitOrAssign, bitor_assign, | $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_scalar_assign_binary!($Simd$([$($simd_generic)*])?, BitXorAssign, bitxor_assign, ^ $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_scalar_assign_binary!($Simd$([$($simd_generic)*])?, ShlAssign, shl_assign, << $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_scalar_assign_binary!($Simd$([$($simd_generic)*])?, ShrAssign, shr_assign, >> $(,[$($impl_args)*] [$($where_clause)*])*);

        _impl_reverse_binop!($Simd$([$($simd_generic)*])?, BitAnd, bitand $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_reverse_binop!($Simd$([$($simd_generic)*])?, BitOr, bitor $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_reverse_binop!($Simd$([$($simd_generic)*])?, BitXor, bitxor $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_reverse_binop!($Simd$([$($simd_generic)*])?, Shl, shl $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_reverse_binop!($Simd$([$($simd_generic)*])?, Shr, shr $(,[$($impl_args)*] [$($where_clause)*])*);

        impl_for_simd_int_without_scalar_op!($Simd$([$($simd_generic)*])? $(,[$($impl_args)*] [$($where_clause)*])*);
    };
}
macro_rules! impl_for_simd_int_without_scalar_op {
    ($Simd:ident $([ $($simd_generic:tt)* ])* $(, [$($impl_args:tt)*] [$($where_clause:tt)*] )*) => {
        _impl_assign_binary!($Simd$([$($simd_generic)*])?, BitAndAssign, bitand_assign, & $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_assign_binary!($Simd$([$($simd_generic)*])?, BitOrAssign, bitor_assign, | $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_assign_binary!($Simd$([$($simd_generic)*])?, BitXorAssign, bitxor_assign, ^ $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_assign_binary!($Simd$([$($simd_generic)*])?, ShlAssign, shl_assign, << $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_assign_binary!($Simd$([$($simd_generic)*])?, ShrAssign, shr_assign, >> $(,[$($impl_args)*] [$($where_clause)*])*);

        impl $(<$($impl_args)*>)* Eq for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)? {}
        impl $(<$($impl_args)*>)* Ord for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            #[inline(always)]
            fn cmp(&self, other: &Self) -> core::cmp::Ordering {
                unsafe { self.partial_cmp(other).unwrap_unchecked() }
            }
        }
    };
}

macro_rules! impl_for_simd_float {
    ($Simd:ident $([ $($simd_generic:tt)* ])* $(, [$($impl_args:tt)*] [$($where_clause:tt)*] )*) => {
        _impl_binop!($Simd$([$($simd_generic)*])?, Div, div $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_scalar_assign_binary!($Simd$([$($simd_generic)*])?, DivAssign, div_assign, / $(,[$($impl_args)*] [$($where_clause)*])*);
        _impl_reverse_binop!($Simd$([$($simd_generic)*])?, Div, div $(,[$($impl_args)*] [$($where_clause)*])*);

        impl $(<$($impl_args)*>)* crate::FloatTransmutableSimdTrait for $Simd$(<$($simd_generic)*>)?
        where $($($where_clause)*)?
        {
            type FloatSimd = Self;
            fn transmute_float(self) -> Self::FloatSimd {
                self
            }
        }

        impl_for_simd_float_without_scalar_op!($Simd$([$($simd_generic)*])? $(,[$($impl_args)*] [$($where_clause)*])*);
    };
}
macro_rules! impl_for_simd_float_without_scalar_op {
    ($Simd:ident $([ $($simd_generic:tt)* ])* $(, [$($impl_args:tt)*] [$($where_clause:tt)*] )*) => {
        _impl_assign_binary!($Simd$([$($simd_generic)*])?, DivAssign, div_assign, / $(,[$($impl_args)*] [$($where_clause)*])*);
    };
}

// not include `simd_fast_min` and `simd_fast_max`
macro_rules! trait_impl_float_minmax {
    () => {
        #[inline(always)]
        fn simd_max(self, rhs: Self) -> Self {
            $crate::generic::fallback::float_simd_max(self, rhs)
        }
        #[inline(always)]
        fn simd_max_number(self, rhs: Self) -> Self {
            $crate::generic::fallback::float_simd_max_number(self, rhs)
        }

        #[inline(always)]
        fn simd_min(self, rhs: Self) -> Self {
            $crate::generic::fallback::float_simd_min(self, rhs)
        }
        #[inline(always)]
        fn simd_min_number(self, rhs: Self) -> Self {
            $crate::generic::fallback::float_simd_min_number(self, rhs)
        }
    };
}
macro_rules! trait_impl_round_int {
    ($FloatRaw:ty, $IntRaw:ty) => {
        #[inline(always)]
        fn trunc_int(self) -> Self::IntSimd {
            <Self::IntSimd as $crate::CommonSimdTrait>::from_fn(
                #[inline(always)]
                |i| {
                    let x = <$FloatRaw as $crate::FloatTrait>::trunc(self[i]);
                    let xf = <$FloatRaw as $crate::FloatTrait>::to_f64(x);
                    if xf >= (<$IntRaw>::MIN as f64) && xf < ((<$IntRaw>::MAX as f64) + 1.0) {
                        unsafe { x.to_int_unchecked::<$IntRaw>() }
                    } else {
                        0
                    }
                },
            )
        }
        #[inline(always)]
        fn fast_trunc_int(self) -> Self::IntSimd {
            <Self::IntSimd as $crate::CommonSimdTrait>::from_fn(
                #[inline(always)]
                |i| unsafe {
                    <$FloatRaw as $crate::FloatTrait>::trunc(self[i]).to_int_unchecked::<$IntRaw>()
                },
            )
        }
        #[inline(always)]
        fn ceil_int(self) -> Self::IntSimd {
            <Self::IntSimd as $crate::CommonSimdTrait>::from_fn(
                #[inline(always)]
                |i| {
                    let x = <$FloatRaw as $crate::FloatTrait>::ceil(self[i]);
                    let xf = <$FloatRaw as $crate::FloatTrait>::to_f64(x);
                    if xf >= (<$IntRaw>::MIN as f64) && xf < ((<$IntRaw>::MAX as f64) + 1.0) {
                        unsafe { x.to_int_unchecked::<$IntRaw>() }
                    } else {
                        0
                    }
                },
            )
        }
        #[inline(always)]
        fn fast_ceil_int(self) -> Self::IntSimd {
            <Self::IntSimd as $crate::CommonSimdTrait>::from_fn(
                #[inline(always)]
                |i| unsafe {
                    <$FloatRaw as $crate::FloatTrait>::ceil(self[i]).to_int_unchecked::<$IntRaw>()
                },
            )
        }
        #[inline(always)]
        fn floor_int(self) -> Self::IntSimd {
            <Self::IntSimd as $crate::CommonSimdTrait>::from_fn(
                #[inline(always)]
                |i| {
                    let x = <$FloatRaw as $crate::FloatTrait>::floor(self[i]);
                    let xf = <$FloatRaw as $crate::FloatTrait>::to_f64(x);
                    if xf >= (<$IntRaw>::MIN as f64) && xf < ((<$IntRaw>::MAX as f64) + 1.0) {
                        unsafe { x.to_int_unchecked::<$IntRaw>() }
                    } else {
                        0
                    }
                },
            )
        }
        #[inline(always)]
        fn fast_floor_int(self) -> Self::IntSimd {
            <Self::IntSimd as $crate::CommonSimdTrait>::from_fn(
                #[inline(always)]
                |i| unsafe {
                    <$FloatRaw as $crate::FloatTrait>::floor(self[i]).to_int_unchecked::<$IntRaw>()
                },
            )
        }
        #[inline(always)]
        fn round_away_int(self) -> Self::IntSimd {
            <Self::IntSimd as $crate::CommonSimdTrait>::from_fn(
                #[inline(always)]
                |i| {
                    let x = <$FloatRaw as $crate::FloatTrait>::round_away(self[i]);
                    let xf = <$FloatRaw as $crate::FloatTrait>::to_f64(x);
                    if xf >= (<$IntRaw>::MIN as f64) && xf < ((<$IntRaw>::MAX as f64) + 1.0) {
                        unsafe { x.to_int_unchecked::<$IntRaw>() }
                    } else {
                        0
                    }
                },
            )
        }
        #[inline(always)]
        fn fast_round_away_int(self) -> Self::IntSimd {
            <Self::IntSimd as $crate::CommonSimdTrait>::from_fn(
                #[inline(always)]
                |i| unsafe {
                    <$FloatRaw as $crate::FloatTrait>::round_away(self[i])
                        .to_int_unchecked::<$IntRaw>()
                },
            )
        }
        #[inline(always)]
        fn round_even_int(self) -> Self::IntSimd {
            <Self::IntSimd as $crate::CommonSimdTrait>::from_fn(
                #[inline(always)]
                |i| {
                    let x = <$FloatRaw as $crate::FloatTrait>::round_even(self[i]);
                    let xf = <$FloatRaw as $crate::FloatTrait>::to_f64(x);
                    if xf >= (<$IntRaw>::MIN as f64) && xf < ((<$IntRaw>::MAX as f64) + 1.0) {
                        unsafe { x.to_int_unchecked::<$IntRaw>() }
                    } else {
                        0
                    }
                },
            )
        }
        #[inline(always)]
        fn fast_round_even_int(self) -> Self::IntSimd {
            <Self::IntSimd as $crate::CommonSimdTrait>::from_fn(
                #[inline(always)]
                |i| unsafe {
                    <$FloatRaw as $crate::FloatTrait>::round_even(self[i])
                        .to_int_unchecked::<$IntRaw>()
                },
            )
        }
    };
}
macro_rules! trait_impl_int_minmax {
    () => {
        #[inline(always)]
        fn simd_max(self, rhs: Self) -> Self {
            self.simd_fast_max(rhs)
        }
        #[inline(always)]
        fn simd_max_number(self, rhs: Self) -> Self {
            self.simd_fast_max(rhs)
        }

        #[inline(always)]
        fn simd_min(self, rhs: Self) -> Self {
            self.simd_fast_min(rhs)
        }
        #[inline(always)]
        fn simd_min_number(self, rhs: Self) -> Self {
            self.simd_fast_min(rhs)
        }
    };
}
// is_sign_positive, is_sign_negative
macro_rules! trait_impl_sint_sign {
    () => {
        #[inline(always)]
        fn is_sign_positive(self) -> Self::Mask {
            self.simd_ge(Self::zero())
        }
        #[inline(always)]
        fn is_sign_negative(self) -> Self::Mask {
            self.simd_lt(Self::zero())
        }
    };
}
// is_sign_positive, is_sign_negative, abs, copysign
macro_rules! trait_impl_uint_sign {
    () => {
        #[inline(always)]
        fn is_sign_positive(self) -> Self::Mask {
            Self::Mask::splat_true()
        }
        #[inline(always)]
        fn is_sign_negative(self) -> Self::Mask {
            Self::Mask::splat_false()
        }
        #[inline(always)]
        fn abs(self) -> Self {
            self
        }
        #[inline(always)]
        fn copysign(self, _sign: Self) -> Self {
            self
        }
    };
}
// is_sign_positive, is_sign_negative, abs, copysign
macro_rules! trait_impl_float_sign {
    () => {
        #[inline(always)]
        fn is_sign_positive(self) -> Self::Mask {
            $crate::generic::fallback::float_is_sign_positive(self)
        }
        #[inline(always)]
        fn is_sign_negative(self) -> Self::Mask {
            $crate::generic::fallback::float_is_sign_negative(self)
        }
        #[inline(always)]
        fn abs(self) -> Self {
            $crate::generic::fallback::float_abs(self)
        }
        #[inline(always)]
        fn mask_abs(self, mask: Self::Mask, alter: Self) -> Self {
            $crate::generic::fallback::float_mask_abs(self, mask, alter)
        }
        #[inline(always)]
        fn maskz_abs(self, mask: Self::Mask) -> Self {
            $crate::generic::fallback::float_maskz_abs(self, mask)
        }
        #[inline(always)]
        fn copysign(self, sign: Self) -> Self {
            $crate::generic::fallback::float_copysign(self, sign)
        }
    };
}

macro_rules! impl_neg_for_float {
    ($Simd: ty) => {
        impl core::ops::Neg for $Simd {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                $crate::generic::fallback::float_neg(self)
            }
        }
    };
}
macro_rules! impl_from_internal {
    ($Simd: ty, $Internal: ty) => {
        impl From<$Internal> for $Simd {
            #[inline(always)]
            fn from(value: $Internal) -> Self {
                Self(value)
            }
        }
        impl From<$Simd> for $Internal {
            #[inline(always)]
            fn from(value: $Simd) -> Self {
                value.0
            }
        }
    };
}

macro_rules! _expand_detect {
    (_lower, $Simd: ty, $N: literal) => {
        impl $crate::SimdDetect<$N> for <$Simd as $crate::CommonSimdTrait>::Scalar {
            type Simd = $crate::generic::GenericSimd<<$Simd as $crate::CommonSimdTrait>::Scalar, $N>;
            const IS_NATIVE: bool = const { if ($N) == 1 { true } else { false } };
        }
    };
    (lower, $Simd: ty, 1) => {
    };
    (lower, $Simd: ty, 2) => {
        _expand_detect!(_lower, $Simd, 1);
    };
    (lower, $Simd: ty, 4) => {
        _expand_detect!(lower, $Simd, 2);
        _expand_detect!(_lower, $Simd, 2);
    };
    (lower, $Simd: ty, 8) => {
        _expand_detect!(lower, $Simd, 4);
        _expand_detect!(_lower, $Simd, 4);
    };
    (lower, $Simd: ty, 16) => {
        _expand_detect!(lower, $Simd, 8);
        _expand_detect!(_lower, $Simd, 8);
    };
    (lower, $Simd: ty, 32) => {
        _expand_detect!(lower, $Simd, 16);
        _expand_detect!(_lower, $Simd, 16);
    };
    (lower, $Simd: ty, 64) => {
        _expand_detect!(lower, $Simd, 32);
        _expand_detect!(_lower, $Simd, 32);
    };
    //
    (_upper, $Simd: ty, $N: literal) => {
        impl $crate::SimdDetect<$N> for <$Simd as $crate::CommonSimdTrait>::Scalar {
            type Simd
                = $crate::generic::SimdConcated<$Simd, { $N / <$Simd as $crate::CommonSimdTrait>::LANES }, $N>;
            const IS_NATIVE: bool = false;
        }
    };
    (upper, $Simd: ty, 64) => {
    };
    (upper, $Simd: ty, 32) => {
        _expand_detect!(_upper, $Simd, 64);
    };
    (upper, $Simd: ty, 16) => {
        _expand_detect!(upper, $Simd, 32);
        _expand_detect!(_upper, $Simd, 32);
    };
    (upper, $Simd: ty, 8) => {
        _expand_detect!(upper, $Simd, 16);
        _expand_detect!(_upper, $Simd, 16);
    };
    (upper, $Simd: ty, 4) => {
        _expand_detect!(upper, $Simd, 8);
        _expand_detect!(_upper, $Simd, 8);
    };
    (upper, $Simd: ty, 2) => {
        _expand_detect!(upper, $Simd, 4);
        _expand_detect!(_upper, $Simd, 4);
    };
    (upper, $Simd: ty, 1) => {
        _expand_detect!(upper, $Simd, 2);
        _expand_detect!(_upper, $Simd, 2);
    };
    //
    (native, $lanes: expr, $Simd: ty) => {
        impl $crate::SimdDetect<$lanes> for <$Simd as $crate::CommonSimdTrait>::Scalar {
            type Simd = $Simd;
            const IS_NATIVE: bool = true;
        }
    };
    (native, $lanes: expr, $Simd: ty, $($RestSimd: ty),+) => {
        impl $crate::SimdDetect<$lanes> for <$Simd as $crate::CommonSimdTrait>::Scalar {
            type Simd = $Simd;
            const IS_NATIVE: bool = true;
        }
        _expand_detect!(native, { ($lanes) * 2 }, $($RestSimd),+);
    };
    //
    (head, $Simd: ty $(, $RestSimd: ty)* $(,)?) => {
        $Simd
    };
    //
    (tail, $Simd: ty) => {
        $Simd
    };
    (tail, $Simd: ty, $($RestSimd: ty),+) => {
        _expand_detect!(tail, $($RestSimd),+)
    };
}
macro_rules! expand_detect {
    ($min_lanes: tt, $max_lanes: tt, $($Simd: ty),+) => {
        _expand_detect!(native, $min_lanes, $($Simd),+);
        _expand_detect!(upper, _expand_detect!(tail, $($Simd),+), $max_lanes);
        _expand_detect!(lower, _expand_detect!(head, $($Simd),+), $min_lanes);
        impl $crate::SimdMaxDetect for <_expand_detect!(tail, $($Simd),+) as $crate::CommonSimdTrait>::Scalar {
            type Simd = _expand_detect!(tail, $($Simd),+);
        }
    };
}
macro_rules! fallback_detect {
    () => {
        impl $crate::SimdMaxDetect for i8 {
            type Simd = $crate::generic::UnitSimd<i8>;
        }
        impl $crate::SimdMaxDetect for i16 {
            type Simd = $crate::generic::UnitSimd<i16>;
        }
        impl $crate::SimdMaxDetect for i32 {
            type Simd = $crate::generic::UnitSimd<i32>;
        }
        impl $crate::SimdMaxDetect for i64 {
            type Simd = $crate::generic::UnitSimd<i64>;
        }

        impl $crate::SimdMaxDetect for u8 {
            type Simd = $crate::generic::UnitSimd<u8>;
        }
        impl $crate::SimdMaxDetect for u16 {
            type Simd = $crate::generic::UnitSimd<u16>;
        }
        impl $crate::SimdMaxDetect for u32 {
            type Simd = $crate::generic::UnitSimd<u32>;
        }
        impl $crate::SimdMaxDetect for u64 {
            type Simd = $crate::generic::UnitSimd<u64>;
        }

        impl $crate::SimdMaxDetect for f32 {
            type Simd = $crate::generic::UnitSimd<f32>;
        }
        impl $crate::SimdMaxDetect for f64 {
            type Simd = $crate::generic::UnitSimd<f64>;
        }

        impl<T, const N: usize> $crate::SimdDetect<N> for T
        where
            T: $crate::generic::UnitSimdDetect<T>,
        {
            type Simd = $crate::generic::GenericSimd<T, N>;
            const IS_NATIVE: bool = const { if N == 1 { true } else { false } };
        }
    };
}
