macro_rules! wasm_saturating_unsigned {
    (u8) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            Self(core::arch::wasm32::u8x16_add_sat(self.0, rhs.0))
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            Self(core::arch::wasm32::u8x16_sub_sat(self.0, rhs.0))
        }
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            self
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            Self::zero()
        }
    };
    (u16) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            $crate::generic::fallback::uint_saturating_add(self, rhs)
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            $crate::generic::fallback::uint_saturating_sub(self, rhs)
        }
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            self
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            Self::zero()
        }
    };
    ($raw:ty) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            $crate::generic::fallback::uint_saturating_add(self, rhs)
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            $crate::generic::fallback::uint_saturating_sub(self, rhs)
        }
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            self
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            Self::zero()
        }
    };
}

macro_rules! impl_wasm_uint {
    (
        $Simd:ident, $Raw:tt, $L:tt, $Mask:ty, $IntSimd:ty, $UintSimd:ty,
        [$splat:ident, $bitmask:ident, $shuffle:ident],
        [$add:ident, $sub:ident, $mul:ident, $mulhi:ident],
        [$lt:ident, $le:ident, $gt:ident, $ge:ident, $eq:ident, $ne:ident]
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
                self
            }

            crate::wasm32::simd128::macros::_impl_compare!($Mask, $lt, $le, $gt, $ge, $eq, $ne);
            trait_impl_uint_sign!();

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
            $crate::wasm32::simd128::macros::wasm_saturating_unsigned!($Raw);

            #[inline(always)]
            fn mulhi(self, rhs: Self) -> Self {
                Self($mulhi(self.0, rhs.0))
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
                        | $crate::wasm32::simd128::macros::wasm_shr_same!(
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
                    $crate::wasm32::simd128::macros::wasm_shr_same!($Raw, $Simd, self, count)
                        | $crate::wasm32::simd128::macros::wasm_shl_same!(
                            $Raw,
                            $Simd,
                            self,
                            bits - count
                        )
                }
            }

            #[inline(always)]
            fn avg_floor(self, rhs: Self) -> Self {
                self.avg_ceil(rhs) - ((self ^ rhs) & Self::one())
            }
            #[inline(always)]
            fn avg_ceil(self, rhs: Self) -> Self {
                $crate::wasm32::simd128::macros::wasm_avg_ceil_unsigned!($Raw, $Simd, self, rhs)
            }
            #[inline(always)]
            fn abs_diff(self, rhs: Self) -> Self {
                self.simd_fast_max(rhs) - self.simd_fast_min(rhs)
            }
            #[inline(always)]
            fn bitselect(self, yes: Self, no: Self) -> Self {
                $crate::wasm32::simd128::macros::wasm_bitselect!(self, yes, no)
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

pub(in crate::wasm32::simd128) use impl_wasm_uint;
pub(in crate::wasm32::simd128) use wasm_saturating_unsigned;
