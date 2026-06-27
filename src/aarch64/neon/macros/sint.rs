macro_rules! neon_saturating_signed {
    (i8) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqaddq_s8(self.0, rhs.0)) }
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqsubq_s8(self.0, rhs.0)) }
        }
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            unsafe { Self(core::arch::aarch64::vqabsq_s8(self.0)) }
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            unsafe { Self(core::arch::aarch64::vqnegq_s8(self.0)) }
        }
    };
    (i16) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqaddq_s16(self.0, rhs.0)) }
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqsubq_s16(self.0, rhs.0)) }
        }
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            unsafe { Self(core::arch::aarch64::vqabsq_s16(self.0)) }
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            unsafe { Self(core::arch::aarch64::vqnegq_s16(self.0)) }
        }
    };
    (i32) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqaddq_s32(self.0, rhs.0)) }
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqsubq_s32(self.0, rhs.0)) }
        }
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            unsafe { Self(core::arch::aarch64::vqabsq_s32(self.0)) }
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            unsafe { Self(core::arch::aarch64::vqnegq_s32(self.0)) }
        }
    };
    (i64) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqaddq_s64(self.0, rhs.0)) }
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqsubq_s64(self.0, rhs.0)) }
        }
        #[inline(always)]
        fn saturating_abs(self) -> Self {
            unsafe { Self(core::arch::aarch64::vqabsq_s64(self.0)) }
        }
        #[inline(always)]
        fn saturating_neg(self) -> Self {
            unsafe { Self(core::arch::aarch64::vqnegq_s64(self.0)) }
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

macro_rules! impl_neon_sint {
    (
        $Simd:ident, $Raw:ty, $L:tt, $Tag:tt, $Mask:ty, $IntSimd:ty, $UintSimd:ty,
        [$splat:ident],
        [$add:ident, $sub:ident, $mul:ident, $mulhi:ident],
        [$lt:ident, $le:ident, $gt:ident, $ge:ident, $eq:ident],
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

            crate::aarch64::neon::macros::_impl_compare!(signed, $Mask, $lt, $le, $gt, $ge, $eq);

            trait_impl_sint_sign!();
            #[inline(always)]
            fn abs(self) -> Self {
                unsafe { Self($abs(self.0)) }
            }

            #[inline(always)]
            fn splat(value: Self::Scalar) -> Self {
                unsafe { Self($splat(value)) }
            }
            #[inline(always)]
            fn zero() -> Self {
                Self::splat(unsafe { core::mem::zeroed() })
            }
            #[inline(always)]
            fn scalar_other_zero(value: Self::Scalar) -> Self {
                let mut arr = [unsafe { core::mem::zeroed() }; $L];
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
            fn reduce_add(self) -> Self::Scalar {
                $crate::aarch64::neon::macros::neon_reduce_add!($Tag, self)
            }
            $crate::aarch64::neon::macros::neon_impl_reduce_minmax!($Tag);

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
        }

        crate::aarch64::neon::macros::_impl_arith!($Simd, $add, $sub, $mul);

        impl IntSimdTrait for $Simd {
            $crate::aarch64::neon::macros::neon_saturating_signed!($Raw);

            #[inline(always)]
            fn mulhi(self, rhs: Self) -> Self {
                unsafe { Self($mulhi(self.0, rhs.0)) }
            }
            #[inline(always)]
            fn not_then_and(self, rhs: Self) -> Self {
                $crate::aarch64::neon::macros::neon_not_then_and!(self, rhs)
            }
            #[inline(always)]
            fn maskz_not(self, mask: Self::Mask) -> Self {
                $crate::aarch64::neon::macros::neon_maskz_not!(self, mask)
            }
            #[inline(always)]
            fn bitselect(self, yes: Self, no: Self) -> Self {
                $crate::aarch64::neon::macros::neon_bitselect!(self, yes, no)
            }

            #[inline(always)]
            fn rol(self, count: Self) -> Self {
                let value = self.transmute_uint();
                let count = count.transmute_uint();
                let bits = <$UintSimd as $crate::CommonSimdTrait>::splat(
                    <<$UintSimd as $crate::CommonSimdTrait>::Scalar as $crate::NumTrait>::from_usize(
                        core::mem::size_of::<$Raw>() * 8,
                    ),
                );
                let mask = <$UintSimd as $crate::CommonSimdTrait>::splat(
                    <<$UintSimd as $crate::CommonSimdTrait>::Scalar as $crate::NumTrait>::from_usize(
                        core::mem::size_of::<$Raw>() * 8 - 1,
                    ),
                );
                let count = count & mask;
                (value << count | value >> (bits - count))
                    .transmute_int()
            }
            #[inline(always)]
            fn ror(self, count: Self) -> Self {
                let value = self.transmute_uint();
                let count = count.transmute_uint();
                let bits = <$UintSimd as $crate::CommonSimdTrait>::splat(
                    <<$UintSimd as $crate::CommonSimdTrait>::Scalar as $crate::NumTrait>::from_usize(
                        core::mem::size_of::<$Raw>() * 8,
                    ),
                );
                let mask = <$UintSimd as $crate::CommonSimdTrait>::splat(
                    <<$UintSimd as $crate::CommonSimdTrait>::Scalar as $crate::NumTrait>::from_usize(
                        core::mem::size_of::<$Raw>() * 8 - 1,
                    ),
                );
                let count = count & mask;
                (value >> count | value << (bits - count))
                    .transmute_int()
            }

            #[inline(always)]
            fn popcount(self) -> Self {
                $crate::aarch64::neon::macros::neon_popcount!($Tag, $Simd, self)
            }
            $crate::aarch64::neon::macros::neon_impl_clz_ctz!($Tag);
            #[inline(always)]
            fn bitreverse(self) -> Self {
                $crate::aarch64::neon::macros::neon_bitreverse!(self, $Tag)
            }
        }

        crate::aarch64::neon::macros::_impl_bitop!($Simd, $Tag);

        impl_for_simd_common!($Simd);
        impl_for_simd_int!($Simd);
    };
}

pub(in crate::aarch64::neon) use impl_neon_sint;
pub(in crate::aarch64::neon) use neon_saturating_signed;
