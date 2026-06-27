macro_rules! neon_saturating_unsigned {
    (u8) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqaddq_u8(self.0, rhs.0)) }
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqsubq_u8(self.0, rhs.0)) }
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
            unsafe { Self(core::arch::aarch64::vqaddq_u16(self.0, rhs.0)) }
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqsubq_u16(self.0, rhs.0)) }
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
    (u32) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqaddq_u32(self.0, rhs.0)) }
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqsubq_u32(self.0, rhs.0)) }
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
    (u64) => {
        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqaddq_u64(self.0, rhs.0)) }
        }
        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            unsafe { Self(core::arch::aarch64::vqsubq_u64(self.0, rhs.0)) }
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

macro_rules! neon_avg_floor_unsigned {
    (u8, $Simd:ty, $a:expr, $b:expr) => {
        unsafe { Self(core::arch::aarch64::vhaddq_u8($a.0, $b.0)) }
    };
    (u16, $Simd:ty, $a:expr, $b:expr) => {
        unsafe { Self(core::arch::aarch64::vhaddq_u16($a.0, $b.0)) }
    };
    ($tag:tt, $Simd:ty, $a:expr, $b:expr) => {
        ($a & $b) + (($a ^ $b) >> <$Simd as $crate::CommonSimdTrait>::one())
    };
}

macro_rules! neon_avg_ceil_unsigned {
    (u8, $Simd:ty, $a:expr, $b:expr) => {
        unsafe { Self(core::arch::aarch64::vrhaddq_u8($a.0, $b.0)) }
    };
    (u16, $Simd:ty, $a:expr, $b:expr) => {
        unsafe { Self(core::arch::aarch64::vrhaddq_u16($a.0, $b.0)) }
    };
    ($tag:tt, $Simd:ty, $a:expr, $b:expr) => {
        ($a | $b) - (($a ^ $b) >> <$Simd as $crate::CommonSimdTrait>::one())
    };
}

macro_rules! neon_abs_diff_unsigned {
    (u8, $a:expr, $b:expr) => {
        unsafe { Self(core::arch::aarch64::vabdq_u8($a.0, $b.0)) }
    };
    (u16, $a:expr, $b:expr) => {
        unsafe { Self(core::arch::aarch64::vabdq_u16($a.0, $b.0)) }
    };
    (u32, $a:expr, $b:expr) => {
        unsafe { Self(core::arch::aarch64::vabdq_u32($a.0, $b.0)) }
    };
    ($tag:tt, $a:expr, $b:expr) => {
        $a.simd_fast_max($b) - $a.simd_fast_min($b)
    };
}

macro_rules! impl_neon_uint {
    (
        $Simd:ident, $Raw:ty, $L:tt, $Tag:tt, $Mask:ty, $IntSimd:ty, $UintSimd:ty,
        [$splat:ident],
        [$add:ident, $sub:ident, $mul:ident, $mulhi:ident],
        [$lt:ident, $le:ident, $gt:ident, $ge:ident, $eq:ident]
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

            crate::aarch64::neon::macros::_impl_compare!(unsigned, $Mask, $lt, $le, $gt, $ge, $eq);
            trait_impl_uint_sign!();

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
            $crate::aarch64::neon::macros::neon_saturating_unsigned!($Raw);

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
            fn rol(self, count: Self) -> Self {
                let bits = Self::splat(<$Raw as $crate::NumTrait>::from_usize(
                    core::mem::size_of::<$Raw>() * 8,
                ));
                let mask = Self::splat(<$Raw as $crate::NumTrait>::from_usize(
                    core::mem::size_of::<$Raw>() * 8 - 1,
                ));
                let count = count & mask;
                self << count | self >> (bits - count)
            }
            #[inline(always)]
            fn ror(self, count: Self) -> Self {
                let bits = Self::splat(<$Raw as $crate::NumTrait>::from_usize(
                    core::mem::size_of::<$Raw>() * 8,
                ));
                let mask = Self::splat(<$Raw as $crate::NumTrait>::from_usize(
                    core::mem::size_of::<$Raw>() * 8 - 1,
                ));
                let count = count & mask;
                self >> count | self << (bits - count)
            }
            #[inline(always)]
            fn shl_same(self, count: usize) -> Self {
                debug_assert!(count < core::mem::size_of::<Self::Scalar>() * 8);
                $crate::aarch64::neon::macros::neon_shl_same!($Tag, self.0, count)
            }
            #[inline(always)]
            fn shr_same(self, count: usize) -> Self {
                debug_assert!(count < core::mem::size_of::<Self::Scalar>() * 8);
                $crate::aarch64::neon::macros::neon_shr_same!($Tag, self.0, count)
            }

            #[inline(always)]
            fn avg_floor(self, rhs: Self) -> Self {
                $crate::aarch64::neon::macros::neon_avg_floor_unsigned!($Tag, $Simd, self, rhs)
            }
            #[inline(always)]
            fn avg_ceil(self, rhs: Self) -> Self {
                $crate::aarch64::neon::macros::neon_avg_ceil_unsigned!($Tag, $Simd, self, rhs)
            }
            #[inline(always)]
            fn abs_diff(self, rhs: Self) -> Self {
                $crate::aarch64::neon::macros::neon_abs_diff_unsigned!($Tag, self, rhs)
            }
            #[inline(always)]
            fn bitselect(self, yes: Self, no: Self) -> Self {
                $crate::aarch64::neon::macros::neon_bitselect!(self, yes, no)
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

pub(in crate::aarch64::neon) use impl_neon_uint;
pub(in crate::aarch64::neon) use neon_abs_diff_unsigned;
pub(in crate::aarch64::neon) use neon_avg_ceil_unsigned;
pub(in crate::aarch64::neon) use neon_avg_floor_unsigned;
pub(in crate::aarch64::neon) use neon_saturating_unsigned;
