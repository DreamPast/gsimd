macro_rules! wasm_saturating_signed {
    (i8) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            Self(core::arch::wasm32::i8x16_add_sat(self.0, rhs.0))
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            Self(core::arch::wasm32::i8x16_sub_sat(self.0, rhs.0))
        }
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            let abs = core::arch::wasm32::i8x16_abs(self.0);
            let min =
                core::arch::wasm32::i8x16_eq(self.0, core::arch::wasm32::i8x16_splat(i8::MIN));
            Self(core::arch::wasm32::i8x16_add(abs, min))
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            Self(core::arch::wasm32::i8x16_sub_sat(
                core::arch::wasm32::i8x16_splat(0),
                self.0,
            ))
        }
    };
    (i16) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            Self(core::arch::wasm32::i16x8_add_sat(self.0, rhs.0))
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            Self(core::arch::wasm32::i16x8_sub_sat(self.0, rhs.0))
        }
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            let abs = core::arch::wasm32::i16x8_abs(self.0);
            let min =
                core::arch::wasm32::i16x8_eq(self.0, core::arch::wasm32::i16x8_splat(i16::MIN));
            Self(core::arch::wasm32::i16x8_add(abs, min))
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            Self(core::arch::wasm32::i16x8_sub_sat(
                core::arch::wasm32::i16x8_splat(0),
                self.0,
            ))
        }
    };
    (i32) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            $crate::generic::fallback::sint_saturating_add(self, rhs)
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            $crate::generic::fallback::sint_saturating_sub(self, rhs)
        }
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            let abs = core::arch::wasm32::i32x4_abs(self.0);
            let min =
                core::arch::wasm32::i32x4_eq(self.0, core::arch::wasm32::i32x4_splat(i32::MIN));
            Self(core::arch::wasm32::i32x4_add(abs, min))
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            let neg = core::arch::wasm32::i32x4_sub(core::arch::wasm32::i32x4_splat(0), self.0);
            let min =
                core::arch::wasm32::i32x4_eq(self.0, core::arch::wasm32::i32x4_splat(i32::MIN));
            Self(core::arch::wasm32::i32x4_add(neg, min))
        }
    };
    (i64) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            $crate::generic::fallback::sint_saturating_add(self, rhs)
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            $crate::generic::fallback::sint_saturating_sub(self, rhs)
        }
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            let abs = core::arch::wasm32::i64x2_abs(self.0);
            let min =
                core::arch::wasm32::i64x2_eq(self.0, core::arch::wasm32::i64x2_splat(i64::MIN));
            Self(core::arch::wasm32::i64x2_add(abs, min))
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            let neg = core::arch::wasm32::i64x2_sub(core::arch::wasm32::i64x2_splat(0), self.0);
            let min =
                core::arch::wasm32::i64x2_eq(self.0, core::arch::wasm32::i64x2_splat(i64::MIN));
            Self(core::arch::wasm32::i64x2_add(neg, min))
        }
    };
    ($raw:ty) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            $crate::generic::fallback::sint_saturating_add(self, rhs)
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            $crate::generic::fallback::sint_saturating_sub(self, rhs)
        }
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            $crate::generic::fallback::sint_saturating_abs(self)
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            $crate::generic::fallback::sint_saturating_neg(self)
        }
    };
}

macro_rules! impl_wasm_sint {
    (
        $Simd:ident, $Raw:tt, $L:tt, $Mask:ty, $IntSimd:ty, $UintSimd:ty,
        [$splat:ident, $bitmask:ident, $shuffle:ident],
        [$add:ident, $sub:ident, $mul:ident, $mulhi:ident],
        [$lt:ident, $le:ident, $gt:ident, $ge:ident, $eq:ident, $ne:ident],
        $abs:ident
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

            trait_impl_sint_sign!();
            #[inline(always)]
            fn abs(self) -> Self {
                Self($abs(self.0))
            }

            #[inline(always)]
            fn splat(value: Self::Scalar) -> Self {
                Self($splat(value))
            }
            #[inline(always)]
            fn zero() -> Self {
                Self::splat(0)
            }
            #[inline(always)]
            fn scalar_other_zero(value: Self::Scalar) -> Self {
                let mut arr = [0; $L];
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
            trait_impl_int_minmax!();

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

        crate::wasm32::simd128::macros::_impl_arith!($Simd, $add, $sub, $mul);

        impl IntSimdTrait for $Simd {
            $crate::wasm32::simd128::macros::wasm_saturating_signed!($Raw);

            #[inline(always)]
            fn mulhi(self, rhs: Self) -> Self {
                Self($mulhi(self.0, rhs.0))
            }
            #[inline(always)]
            fn bitselect(self, yes: Self, no: Self) -> Self {
                $crate::wasm32::simd128::macros::wasm_bitselect!(self, yes, no)
            }

            #[inline(always)]
            fn rol(self, count: Self) -> Self {
                self.zip_map(
                    count,
                    #[inline(always)]
                    |x, y| x.rotate_left(y as u32),
                )
            }
            #[inline(always)]
            fn ror(self, count: Self) -> Self {
                self.zip_map(
                    count,
                    #[inline(always)]
                    |x, y| x.rotate_right(y as u32),
                )
            }

            #[inline(always)]
            fn rol_same(self, count: usize) -> Self {
                debug_assert!(count < core::mem::size_of::<Self::Scalar>() * 8);
                let bits = core::mem::size_of::<Self::Scalar>() * 8;
                if count == 0 {
                    self
                } else {
                    $crate::wasm32::simd128::macros::wasm_shl_same!($Raw, $Simd, self, count)
                        | $crate::wasm32::simd128::macros::wasm_shr_same_bits!(
                            $Raw,
                            $Simd,
                            self,
                            bits - count
                        )
                }
            }
            #[inline(always)]
            fn ror_same(self, count: usize) -> Self {
                debug_assert!(count < core::mem::size_of::<Self::Scalar>() * 8);
                let bits = core::mem::size_of::<Self::Scalar>() * 8;
                if count == 0 {
                    self
                } else {
                    $crate::wasm32::simd128::macros::wasm_shr_same_bits!($Raw, $Simd, self, count)
                        | $crate::wasm32::simd128::macros::wasm_shl_same!(
                            $Raw,
                            $Simd,
                            self,
                            bits - count
                        )
                }
            }

            #[inline(always)]
            fn popcount(self) -> Self {
                $crate::wasm32::simd128::macros::wasm_popcount!($Raw, $Simd, self)
            }
        }

        crate::wasm32::simd128::macros::_impl_bitop!($Simd);

        impl_for_simd_common!($Simd);
        impl_for_simd_int!($Simd);
    };
}

pub(in crate::wasm32::simd128) use impl_wasm_sint;
pub(in crate::wasm32::simd128) use wasm_saturating_signed;
