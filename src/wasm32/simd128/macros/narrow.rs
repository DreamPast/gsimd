macro_rules! wasm_trunc_narrow {
    (i16_i8, $lo:expr, $hi:expr) => {
        i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>($lo, $hi)
    };
    (i32_i16, $lo:expr, $hi:expr) => {
        i8x16_shuffle::<0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29>($lo, $hi)
    };
    (i64_i32, $lo:expr, $hi:expr) => {
        i8x16_shuffle::<0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27>($lo, $hi)
    };
}

macro_rules! impl_wasm_narrow {
    ($Wide:ty, $Narrow:ty, i16_i8, unsigned) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                <$Narrow>::from($crate::wasm32::simd128::macros::wasm_trunc_narrow!(
                    i16_i8, self.0, hi.0
                ))
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                let lo = self.simd_min(Self::splat(u8::MAX as u16));
                let hi = hi.simd_min(Self::splat(u8::MAX as u16));
                Self::narrow_combine(lo, hi)
            }
        }
    };
    ($Wide:ty, $Narrow:ty, i32_i16, unsigned) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                <$Narrow>::from($crate::wasm32::simd128::macros::wasm_trunc_narrow!(
                    i32_i16, self.0, hi.0
                ))
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                let lo = self.simd_min(Self::splat(u16::MAX as u32));
                let hi = hi.simd_min(Self::splat(u16::MAX as u32));
                Self::narrow_combine(lo, hi)
            }
        }
    };
    ($Wide:ty, $Narrow:ty, i64_i32, signed) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                <$Narrow>::from($crate::wasm32::simd128::macros::wasm_trunc_narrow!(
                    i64_i32, self.0, hi.0
                ))
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                let lo =
                    self.simd_clamp(Self::splat(i32::MIN as i64), Self::splat(i32::MAX as i64));
                let hi = hi.simd_clamp(Self::splat(i32::MIN as i64), Self::splat(i32::MAX as i64));
                Self::narrow_combine(lo, hi)
            }
        }
    };
    ($Wide:ty, $Narrow:ty, i64_i32, unsigned) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                <$Narrow>::from($crate::wasm32::simd128::macros::wasm_trunc_narrow!(
                    i64_i32, self.0, hi.0
                ))
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                let lo = self.simd_min(Self::splat(u32::MAX as u64));
                let hi = hi.simd_min(Self::splat(u32::MAX as u64));
                Self::narrow_combine(lo, hi)
            }
        }
    };
    ($Wide:ty, $Narrow:ty, $kind:tt, $sat:ident) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                <$Narrow>::from($crate::wasm32::simd128::macros::wasm_trunc_narrow!(
                    $kind, self.0, hi.0
                ))
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                <$Narrow>::from($sat(self.0, hi.0))
            }
        }
    };
}

pub(in crate::wasm32::simd128) use impl_wasm_narrow;
pub(in crate::wasm32::simd128) use wasm_trunc_narrow;
