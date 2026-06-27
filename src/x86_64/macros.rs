use core::arch::x86_64::*;

macro_rules! impl_bitop {
    (_and_or_xor_not, $Simd: ty, $and: ident, $or: ident, $xor: ident, $fill: ident) => {
        impl core::ops::BitAnd for $Simd {
            type Output = Self;
            #[inline(always)]
            fn bitand(self, rhs: Self) -> Self {
                unsafe { Self($and(self.0, rhs.0)) }
            }
        }
        impl core::ops::BitOr for $Simd {
            type Output = Self;
            #[inline(always)]
            fn bitor(self, rhs: Self) -> Self {
                unsafe { Self($or(self.0, rhs.0)) }
            }
        }
        impl core::ops::BitXor for $Simd {
            type Output = Self;
            #[inline(always)]
            fn bitxor(self, rhs: Self) -> Self {
                unsafe { Self($xor(self.0, rhs.0)) }
            }
        }
        impl core::ops::Not for $Simd {
            type Output = Self;
            #[inline(always)]
            fn not(self) -> Self {
                unsafe { Self($xor(self.0, $fill(-1))) }
            }
        }
    };
    (_shl_shr, $Simd: ty, $shl: ident, $shr: ident) => {
        impl core::ops::Shl for $Simd {
            type Output = Self;
            #[inline(always)]
            fn shl(self, rhs: Self) -> Self {
                unsafe { Self($shl(self.0, rhs.0)) }
            }
        }
        impl core::ops::Shr for $Simd {
            type Output = Self;
            #[inline(always)]
            fn shr(self, rhs: Self) -> Self {
                unsafe { Self($shr(self.0, rhs.0)) }
            }
        }
    };
    (_shl_shr, $Simd: ty, $and: ident, $set: ident, $mask: expr, $shl: ident, $shr: ident) => {
        impl core::ops::Shl for $Simd {
            type Output = Self;
            #[inline(always)]
            fn shl(self, rhs: Self) -> Self {
                unsafe { Self($shl(self.0, rhs.0)) }
            }
        }
        impl core::ops::Shr for $Simd {
            type Output = Self;
            #[inline(always)]
            fn shr(self, rhs: Self) -> Self {
                unsafe { Self($shr(self.0, rhs.0)) }
            }
        }
    };
    (_shl_shr, $Simd: ty) => {
        impl core::ops::Shl for $Simd {
            type Output = Self;
            #[inline(always)]
            fn shl(self, rhs: Self) -> Self {
                self.zip_map(
                    rhs,
                    #[inline(always)]
                    |x, y| unsafe { x.unchecked_shl(y as u32) },
                )
            }
        }
        impl core::ops::Shr for $Simd {
            type Output = Self;
            #[inline(always)]
            fn shr(self, rhs: Self) -> Self {
                self.zip_map(
                    rhs,
                    #[inline(always)]
                    |x, y| unsafe { x.unchecked_shr(y as u32) },
                )
            }
        }
    };

    (and_or_xor_not, $Simd: ty, 512) => {
        impl_bitop!(
            _and_or_xor_not,
            $Simd,
            _mm512_and_si512,
            _mm512_or_si512,
            _mm512_xor_si512,
            _mm512_set1_epi32
        );
    };
    (and_or_xor_not, $Simd: ty, 256) => {
        impl_bitop!(
            _and_or_xor_not,
            $Simd,
            _mm256_and_si256,
            _mm256_or_si256,
            _mm256_xor_si256,
            _mm256_set1_epi32
        );
    };
    (and_or_xor_not, $Simd: ty, 128) => {
        impl_bitop!(
            _and_or_xor_not,
            $Simd,
            _mm_and_si128,
            _mm_or_si128,
            _mm_xor_si128,
            _mm_set1_epi32
        );
    };

    ($Simd: ty, $N: tt) => {
        impl_bitop!(and_or_xor_not, $Simd, $N);
        impl_bitop!(_shl_shr, $Simd);
    };
    ($Simd: ty, $N: tt, $shl: ident, $shr: ident) => {
        impl_bitop!(and_or_xor_not, $Simd, $N);
        impl_bitop!(_shl_shr, $Simd, $shl, $shr);
    };
    ($Simd: ty, $N: tt, $and: ident, $set: ident, $mask: expr, $shl: ident, $shr: ident) => {
        impl_bitop!(and_or_xor_not, $Simd, $N);
        impl_bitop!(_shl_shr, $Simd, $and, $set, $mask, $shl, $shr);
    };
}
macro_rules! impl_arith {
    (_add_sub, $Simd: ty, $add: ident, $sub: ident) => {
        impl core::ops::Add for $Simd {
            type Output = Self;
            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                unsafe { Self($add(self.0, rhs.0)) }
            }
        }
        impl core::ops::Sub for $Simd {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                unsafe { Self($sub(self.0, rhs.0)) }
            }
        }
    };
    (float, $Simd: ty, $add: ident, $sub: ident, $mul: ident) => {
        impl_arith!(_add_sub, $Simd, $add, $sub);
        impl core::ops::Mul for $Simd {
            type Output = Self;
            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                unsafe { Self($mul(self.0, rhs.0)) }
            }
        }
        impl_neg_for_float!($Simd);
    };
    ($Simd: ty, $add: ident, $sub: ident, $mul: ident) => {
        impl_arith!(_add_sub, $Simd, $add, $sub);
        impl core::ops::Mul for $Simd {
            type Output = Self;
            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                unsafe { Self($mul(self.0, rhs.0)) }
            }
        }
        impl core::ops::Neg for $Simd {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self::zero() - self
            }
        }
    };
    ($Simd: ty, $add: ident, $sub: ident) => {
        impl_arith!(_add_sub, $Simd, $add, $sub);
        impl core::ops::Mul for $Simd {
            type Output = Self;
            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                self.zip_map(
                    rhs,
                    #[inline(always)]
                    |x, y| x.wrapping_mul(y),
                )
            }
        }
        impl core::ops::Neg for $Simd {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self::zero() - self
            }
        }
    };
}
pub(super) use impl_arith;
pub(super) use impl_bitop;

macro_rules! x86_rol_epi8_via_epi16 {
    (256, $value:expr, $count:expr) => {{
        let byte_mask = core::arch::x86_64::_mm256_set1_epi16(0x00ff);
        let bit_mask = core::arch::x86_64::_mm256_set1_epi16(7);
        let width = core::arch::x86_64::_mm256_set1_epi16(8);
        let lo_value = core::arch::x86_64::_mm256_and_si256($value, byte_mask);
        let hi_value = core::arch::x86_64::_mm256_srli_epi16::<8>($value);
        let lo_count = core::arch::x86_64::_mm256_and_si256($count, bit_mask);
        let hi_count = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi16::<8>($count),
            bit_mask,
        );
        let lo_rot = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_or_si256(
                core::arch::x86_64::_mm256_sllv_epi16(lo_value, lo_count),
                core::arch::x86_64::_mm256_srlv_epi16(
                    lo_value,
                    core::arch::x86_64::_mm256_sub_epi16(width, lo_count),
                ),
            ),
            byte_mask,
        );
        let hi_rot =
            core::arch::x86_64::_mm256_slli_epi16::<8>(core::arch::x86_64::_mm256_and_si256(
                core::arch::x86_64::_mm256_or_si256(
                    core::arch::x86_64::_mm256_sllv_epi16(hi_value, hi_count),
                    core::arch::x86_64::_mm256_srlv_epi16(
                        hi_value,
                        core::arch::x86_64::_mm256_sub_epi16(width, hi_count),
                    ),
                ),
                byte_mask,
            ));
        core::arch::x86_64::_mm256_or_si256(lo_rot, hi_rot)
    }};
    (512, $value:expr, $count:expr) => {{
        let byte_mask = core::arch::x86_64::_mm512_set1_epi16(0x00ff);
        let bit_mask = core::arch::x86_64::_mm512_set1_epi16(7);
        let width = core::arch::x86_64::_mm512_set1_epi16(8);
        let lo_value = core::arch::x86_64::_mm512_and_si512($value, byte_mask);
        let hi_value = core::arch::x86_64::_mm512_srli_epi16::<8>($value);
        let lo_count = core::arch::x86_64::_mm512_and_si512($count, bit_mask);
        let hi_count = core::arch::x86_64::_mm512_and_si512(
            core::arch::x86_64::_mm512_srli_epi16::<8>($count),
            bit_mask,
        );
        let lo_rot = core::arch::x86_64::_mm512_and_si512(
            core::arch::x86_64::_mm512_or_si512(
                core::arch::x86_64::_mm512_sllv_epi16(lo_value, lo_count),
                core::arch::x86_64::_mm512_srlv_epi16(
                    lo_value,
                    core::arch::x86_64::_mm512_sub_epi16(width, lo_count),
                ),
            ),
            byte_mask,
        );
        let hi_rot =
            core::arch::x86_64::_mm512_slli_epi16::<8>(core::arch::x86_64::_mm512_and_si512(
                core::arch::x86_64::_mm512_or_si512(
                    core::arch::x86_64::_mm512_sllv_epi16(hi_value, hi_count),
                    core::arch::x86_64::_mm512_srlv_epi16(
                        hi_value,
                        core::arch::x86_64::_mm512_sub_epi16(width, hi_count),
                    ),
                ),
                byte_mask,
            ));
        core::arch::x86_64::_mm512_or_si512(lo_rot, hi_rot)
    }};
}
pub(super) use x86_rol_epi8_via_epi16;

macro_rules! x86_ror_epi8_via_epi16 {
    (256, $value:expr, $count:expr) => {{
        let byte_mask = core::arch::x86_64::_mm256_set1_epi16(0x00ff);
        let bit_mask = core::arch::x86_64::_mm256_set1_epi16(7);
        let width = core::arch::x86_64::_mm256_set1_epi16(8);
        let lo_value = core::arch::x86_64::_mm256_and_si256($value, byte_mask);
        let hi_value = core::arch::x86_64::_mm256_srli_epi16::<8>($value);
        let lo_count = core::arch::x86_64::_mm256_and_si256($count, bit_mask);
        let hi_count = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi16::<8>($count),
            bit_mask,
        );
        let lo_rot = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_or_si256(
                core::arch::x86_64::_mm256_srlv_epi16(lo_value, lo_count),
                core::arch::x86_64::_mm256_sllv_epi16(
                    lo_value,
                    core::arch::x86_64::_mm256_sub_epi16(width, lo_count),
                ),
            ),
            byte_mask,
        );
        let hi_rot =
            core::arch::x86_64::_mm256_slli_epi16::<8>(core::arch::x86_64::_mm256_and_si256(
                core::arch::x86_64::_mm256_or_si256(
                    core::arch::x86_64::_mm256_srlv_epi16(hi_value, hi_count),
                    core::arch::x86_64::_mm256_sllv_epi16(
                        hi_value,
                        core::arch::x86_64::_mm256_sub_epi16(width, hi_count),
                    ),
                ),
                byte_mask,
            ));
        core::arch::x86_64::_mm256_or_si256(lo_rot, hi_rot)
    }};
    (512, $value:expr, $count:expr) => {{
        let byte_mask = core::arch::x86_64::_mm512_set1_epi16(0x00ff);
        let bit_mask = core::arch::x86_64::_mm512_set1_epi16(7);
        let width = core::arch::x86_64::_mm512_set1_epi16(8);
        let lo_value = core::arch::x86_64::_mm512_and_si512($value, byte_mask);
        let hi_value = core::arch::x86_64::_mm512_srli_epi16::<8>($value);
        let lo_count = core::arch::x86_64::_mm512_and_si512($count, bit_mask);
        let hi_count = core::arch::x86_64::_mm512_and_si512(
            core::arch::x86_64::_mm512_srli_epi16::<8>($count),
            bit_mask,
        );
        let lo_rot = core::arch::x86_64::_mm512_and_si512(
            core::arch::x86_64::_mm512_or_si512(
                core::arch::x86_64::_mm512_srlv_epi16(lo_value, lo_count),
                core::arch::x86_64::_mm512_sllv_epi16(
                    lo_value,
                    core::arch::x86_64::_mm512_sub_epi16(width, lo_count),
                ),
            ),
            byte_mask,
        );
        let hi_rot =
            core::arch::x86_64::_mm512_slli_epi16::<8>(core::arch::x86_64::_mm512_and_si512(
                core::arch::x86_64::_mm512_or_si512(
                    core::arch::x86_64::_mm512_srlv_epi16(hi_value, hi_count),
                    core::arch::x86_64::_mm512_sllv_epi16(
                        hi_value,
                        core::arch::x86_64::_mm512_sub_epi16(width, hi_count),
                    ),
                ),
                byte_mask,
            ));
        core::arch::x86_64::_mm512_or_si512(lo_rot, hi_rot)
    }};
}
pub(super) use x86_ror_epi8_via_epi16;

macro_rules! x86_rol_epi16_via_epi32 {
    (256, $value:expr, $count:expr) => {{
        let word_mask = core::arch::x86_64::_mm256_set1_epi32(0x0000_ffff);
        let bit_mask = core::arch::x86_64::_mm256_set1_epi32(15);
        let width = core::arch::x86_64::_mm256_set1_epi32(16);
        let lo_value = core::arch::x86_64::_mm256_and_si256($value, word_mask);
        let hi_value = core::arch::x86_64::_mm256_srli_epi32::<16>($value);
        let lo_count = core::arch::x86_64::_mm256_and_si256($count, bit_mask);
        let hi_count = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi32::<16>($count),
            bit_mask,
        );
        let lo_rot = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_or_si256(
                core::arch::x86_64::_mm256_sllv_epi32(lo_value, lo_count),
                core::arch::x86_64::_mm256_srlv_epi32(
                    lo_value,
                    core::arch::x86_64::_mm256_sub_epi32(width, lo_count),
                ),
            ),
            word_mask,
        );
        let hi_rot =
            core::arch::x86_64::_mm256_slli_epi32::<16>(core::arch::x86_64::_mm256_and_si256(
                core::arch::x86_64::_mm256_or_si256(
                    core::arch::x86_64::_mm256_sllv_epi32(hi_value, hi_count),
                    core::arch::x86_64::_mm256_srlv_epi32(
                        hi_value,
                        core::arch::x86_64::_mm256_sub_epi32(width, hi_count),
                    ),
                ),
                word_mask,
            ));
        core::arch::x86_64::_mm256_or_si256(lo_rot, hi_rot)
    }};
}
pub(super) use x86_rol_epi16_via_epi32;

macro_rules! x86_ror_epi16_via_epi32 {
    (256, $value:expr, $count:expr) => {{
        let word_mask = core::arch::x86_64::_mm256_set1_epi32(0x0000_ffff);
        let bit_mask = core::arch::x86_64::_mm256_set1_epi32(15);
        let width = core::arch::x86_64::_mm256_set1_epi32(16);
        let lo_value = core::arch::x86_64::_mm256_and_si256($value, word_mask);
        let hi_value = core::arch::x86_64::_mm256_srli_epi32::<16>($value);
        let lo_count = core::arch::x86_64::_mm256_and_si256($count, bit_mask);
        let hi_count = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi32::<16>($count),
            bit_mask,
        );
        let lo_rot = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_or_si256(
                core::arch::x86_64::_mm256_srlv_epi32(lo_value, lo_count),
                core::arch::x86_64::_mm256_sllv_epi32(
                    lo_value,
                    core::arch::x86_64::_mm256_sub_epi32(width, lo_count),
                ),
            ),
            word_mask,
        );
        let hi_rot =
            core::arch::x86_64::_mm256_slli_epi32::<16>(core::arch::x86_64::_mm256_and_si256(
                core::arch::x86_64::_mm256_or_si256(
                    core::arch::x86_64::_mm256_srlv_epi32(hi_value, hi_count),
                    core::arch::x86_64::_mm256_sllv_epi32(
                        hi_value,
                        core::arch::x86_64::_mm256_sub_epi32(width, hi_count),
                    ),
                ),
                word_mask,
            ));
        core::arch::x86_64::_mm256_or_si256(lo_rot, hi_rot)
    }};
}
pub(super) use x86_ror_epi16_via_epi32;

macro_rules! x86_rol_epi8_via_epi32 {
    (256, $value:expr, $count:expr) => {{
        let byte_mask = core::arch::x86_64::_mm256_set1_epi32(0x0000_00ff);
        let bit_mask = core::arch::x86_64::_mm256_set1_epi32(7);
        let width = core::arch::x86_64::_mm256_set1_epi32(8);
        let lane0_value = core::arch::x86_64::_mm256_and_si256($value, byte_mask);
        let lane1_value = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi32::<8>($value),
            byte_mask,
        );
        let lane2_value = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi32::<16>($value),
            byte_mask,
        );
        let lane3_value = core::arch::x86_64::_mm256_srli_epi32::<24>($value);
        let lane0_count = core::arch::x86_64::_mm256_and_si256($count, bit_mask);
        let lane1_count = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi32::<8>($count),
            bit_mask,
        );
        let lane2_count = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi32::<16>($count),
            bit_mask,
        );
        let lane3_count = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi32::<24>($count),
            bit_mask,
        );
        let lane0_rot = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_or_si256(
                core::arch::x86_64::_mm256_sllv_epi32(lane0_value, lane0_count),
                core::arch::x86_64::_mm256_srlv_epi32(
                    lane0_value,
                    core::arch::x86_64::_mm256_sub_epi32(width, lane0_count),
                ),
            ),
            byte_mask,
        );
        let lane1_rot =
            core::arch::x86_64::_mm256_slli_epi32::<8>(core::arch::x86_64::_mm256_and_si256(
                core::arch::x86_64::_mm256_or_si256(
                    core::arch::x86_64::_mm256_sllv_epi32(lane1_value, lane1_count),
                    core::arch::x86_64::_mm256_srlv_epi32(
                        lane1_value,
                        core::arch::x86_64::_mm256_sub_epi32(width, lane1_count),
                    ),
                ),
                byte_mask,
            ));
        let lane2_rot =
            core::arch::x86_64::_mm256_slli_epi32::<16>(core::arch::x86_64::_mm256_and_si256(
                core::arch::x86_64::_mm256_or_si256(
                    core::arch::x86_64::_mm256_sllv_epi32(lane2_value, lane2_count),
                    core::arch::x86_64::_mm256_srlv_epi32(
                        lane2_value,
                        core::arch::x86_64::_mm256_sub_epi32(width, lane2_count),
                    ),
                ),
                byte_mask,
            ));
        let lane3_rot =
            core::arch::x86_64::_mm256_slli_epi32::<24>(core::arch::x86_64::_mm256_and_si256(
                core::arch::x86_64::_mm256_or_si256(
                    core::arch::x86_64::_mm256_sllv_epi32(lane3_value, lane3_count),
                    core::arch::x86_64::_mm256_srlv_epi32(
                        lane3_value,
                        core::arch::x86_64::_mm256_sub_epi32(width, lane3_count),
                    ),
                ),
                byte_mask,
            ));
        core::arch::x86_64::_mm256_or_si256(
            core::arch::x86_64::_mm256_or_si256(lane0_rot, lane1_rot),
            core::arch::x86_64::_mm256_or_si256(lane2_rot, lane3_rot),
        )
    }};
}
pub(super) use x86_rol_epi8_via_epi32;

macro_rules! x86_ror_epi8_via_epi32 {
    (256, $value:expr, $count:expr) => {{
        let byte_mask = core::arch::x86_64::_mm256_set1_epi32(0x0000_00ff);
        let bit_mask = core::arch::x86_64::_mm256_set1_epi32(7);
        let width = core::arch::x86_64::_mm256_set1_epi32(8);
        let lane0_value = core::arch::x86_64::_mm256_and_si256($value, byte_mask);
        let lane1_value = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi32::<8>($value),
            byte_mask,
        );
        let lane2_value = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi32::<16>($value),
            byte_mask,
        );
        let lane3_value = core::arch::x86_64::_mm256_srli_epi32::<24>($value);
        let lane0_count = core::arch::x86_64::_mm256_and_si256($count, bit_mask);
        let lane1_count = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi32::<8>($count),
            bit_mask,
        );
        let lane2_count = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi32::<16>($count),
            bit_mask,
        );
        let lane3_count = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_srli_epi32::<24>($count),
            bit_mask,
        );
        let lane0_rot = core::arch::x86_64::_mm256_and_si256(
            core::arch::x86_64::_mm256_or_si256(
                core::arch::x86_64::_mm256_srlv_epi32(lane0_value, lane0_count),
                core::arch::x86_64::_mm256_sllv_epi32(
                    lane0_value,
                    core::arch::x86_64::_mm256_sub_epi32(width, lane0_count),
                ),
            ),
            byte_mask,
        );
        let lane1_rot =
            core::arch::x86_64::_mm256_slli_epi32::<8>(core::arch::x86_64::_mm256_and_si256(
                core::arch::x86_64::_mm256_or_si256(
                    core::arch::x86_64::_mm256_srlv_epi32(lane1_value, lane1_count),
                    core::arch::x86_64::_mm256_sllv_epi32(
                        lane1_value,
                        core::arch::x86_64::_mm256_sub_epi32(width, lane1_count),
                    ),
                ),
                byte_mask,
            ));
        let lane2_rot =
            core::arch::x86_64::_mm256_slli_epi32::<16>(core::arch::x86_64::_mm256_and_si256(
                core::arch::x86_64::_mm256_or_si256(
                    core::arch::x86_64::_mm256_srlv_epi32(lane2_value, lane2_count),
                    core::arch::x86_64::_mm256_sllv_epi32(
                        lane2_value,
                        core::arch::x86_64::_mm256_sub_epi32(width, lane2_count),
                    ),
                ),
                byte_mask,
            ));
        let lane3_rot =
            core::arch::x86_64::_mm256_slli_epi32::<24>(core::arch::x86_64::_mm256_and_si256(
                core::arch::x86_64::_mm256_or_si256(
                    core::arch::x86_64::_mm256_srlv_epi32(lane3_value, lane3_count),
                    core::arch::x86_64::_mm256_sllv_epi32(
                        lane3_value,
                        core::arch::x86_64::_mm256_sub_epi32(width, lane3_count),
                    ),
                ),
                byte_mask,
            ));
        core::arch::x86_64::_mm256_or_si256(
            core::arch::x86_64::_mm256_or_si256(lane0_rot, lane1_rot),
            core::arch::x86_64::_mm256_or_si256(lane2_rot, lane3_rot),
        )
    }};
}
pub(super) use x86_ror_epi8_via_epi32;

macro_rules! trait_impl_comp {
    ($Mask:expr, $fn:ident, $lt:expr, $le:expr, $gt:expr, $ge:expr, $eq:expr, $ne:expr $(,)?) => {
        #[inline(always)]
        fn simd_lt(self, rhs: Self) -> Self::Mask {
            unsafe { $Mask($fn(self.0, rhs.0, $lt)) }
        }
        #[inline(always)]
        fn simd_le(self, rhs: Self) -> Self::Mask {
            unsafe { $Mask($fn(self.0, rhs.0, $le)) }
        }
        #[inline(always)]
        fn simd_gt(self, rhs: Self) -> Self::Mask {
            unsafe { $Mask($fn(self.0, rhs.0, $gt)) }
        }
        #[inline(always)]
        fn simd_ge(self, rhs: Self) -> Self::Mask {
            unsafe { $Mask($fn(self.0, rhs.0, $ge)) }
        }
        #[inline(always)]
        fn simd_eq(self, rhs: Self) -> Self::Mask {
            unsafe { $Mask($fn(self.0, rhs.0, $eq)) }
        }
        #[inline(always)]
        fn simd_ne(self, rhs: Self) -> Self::Mask {
            unsafe { $Mask($fn(self.0, rhs.0, $ne)) }
        }
    };
}
macro_rules! trait_impl_float_round {
    ($fn:ident) => {
        #[inline(always)]
        fn trunc(self) -> Self {
            unsafe { Self($fn(self.0, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)) }
        }
        #[inline(always)]
        fn ceil(self) -> Self {
            unsafe { Self($fn(self.0, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC)) }
        }
        #[inline(always)]
        fn floor(self) -> Self {
            unsafe { Self($fn(self.0, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)) }
        }
        #[inline(always)]
        fn round_away(self) -> Self {
            use crate::traits::FloatTrait;
            self.map(
                #[inline(always)]
                |x| x.round_away(),
            )
        }
        #[inline(always)]
        fn round_even(self) -> Self {
            unsafe { Self($fn(self.0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)) }
        }
    };
}
pub(super) use trait_impl_comp;
pub(super) use trait_impl_float_round;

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
pub(super) use trait_impl_round_int_native;

macro_rules! trait_impl_mask_load_store_avx512 {
    ($loadu:ident, $load:ident, $storeu:ident, $store:ident, $zero:ident, $const_ptr:ty, $mut_ptr:ty) => {
        #[inline(always)]
        unsafe fn mask_load_from_ptr(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe { Self($loadu(alter.0, mask.0, ptr as $const_ptr)) }
        }
        #[inline(always)]
        unsafe fn maskz_load_from_ptr(mask: Self::Mask, ptr: *const Self::Scalar) -> Self {
            unsafe { Self($loadu($zero(), mask.0, ptr as $const_ptr)) }
        }
        #[inline(always)]
        unsafe fn mask_load_from_ptr_aligned(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe { Self($load(alter.0, mask.0, ptr as $const_ptr)) }
        }
        #[inline(always)]
        unsafe fn maskz_load_from_ptr_aligned(mask: Self::Mask, ptr: *const Self::Scalar) -> Self {
            unsafe { Self($load($zero(), mask.0, ptr as $const_ptr)) }
        }
        #[inline(always)]
        unsafe fn mask_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) {
            unsafe { $storeu(ptr as $mut_ptr, mask.0, self.0) }
        }
        #[inline(always)]
        unsafe fn mask_store_to_ptr_aligned(&self, mask: Self::Mask, ptr: *mut Self::Scalar) {
            unsafe { $store(ptr as $mut_ptr, mask.0, self.0) }
        }
    };
}
pub(super) use trait_impl_mask_load_store_avx512;

macro_rules! trait_impl_mask_load_storeu_avx512 {
    ($loadu:ident, $storeu:ident, $zero:ident, $const_ptr:ty, $mut_ptr:ty) => {
        #[inline(always)]
        unsafe fn mask_load_from_ptr(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe { Self($loadu(alter.0, mask.0, ptr as $const_ptr)) }
        }
        #[inline(always)]
        unsafe fn maskz_load_from_ptr(mask: Self::Mask, ptr: *const Self::Scalar) -> Self {
            unsafe { Self($loadu($zero(), mask.0, ptr as $const_ptr)) }
        }
        #[inline(always)]
        unsafe fn mask_load_from_ptr_aligned(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe { Self::mask_load_from_ptr(mask, ptr, alter) }
        }
        #[inline(always)]
        unsafe fn maskz_load_from_ptr_aligned(mask: Self::Mask, ptr: *const Self::Scalar) -> Self {
            unsafe { Self::maskz_load_from_ptr(mask, ptr) }
        }
        #[inline(always)]
        unsafe fn mask_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) {
            unsafe { $storeu(ptr as $mut_ptr, mask.0, self.0) }
        }
        #[inline(always)]
        unsafe fn mask_store_to_ptr_aligned(&self, mask: Self::Mask, ptr: *mut Self::Scalar) {
            unsafe { self.mask_store_to_ptr(mask, ptr) }
        }
    };
}
pub(super) use trait_impl_mask_load_storeu_avx512;

macro_rules! trait_impl_gather_scatter_avx512 {
    (unmasked $gather:ident, $mask_gather:ident, $scatter:ident, $mask_scatter:ident, $zero:ident, $const_ptr:ty, $mut_ptr:ty, $scale:expr) => {
        #[inline(always)]
        unsafe fn gather_from_ptr(base: *const Self::Scalar, indices: Self::IntSimd) -> Self {
            unsafe { Self($gather::<$scale>(indices.0, base as $const_ptr)) }
        }
        #[inline(always)]
        unsafe fn mask_gather_from_ptr(
            mask: Self::Mask,
            base: *const Self::Scalar,
            indices: Self::IntSimd,
            alter: Self,
        ) -> Self {
            unsafe {
                Self($mask_gather::<$scale>(
                    alter.0,
                    mask.0,
                    indices.0,
                    base as $const_ptr,
                ))
            }
        }
        #[inline(always)]
        unsafe fn maskz_gather_from_ptr(
            mask: Self::Mask,
            base: *const Self::Scalar,
            indices: Self::IntSimd,
        ) -> Self {
            unsafe {
                Self($mask_gather::<$scale>(
                    $zero(),
                    mask.0,
                    indices.0,
                    base as $const_ptr,
                ))
            }
        }
        #[inline(always)]
        unsafe fn scatter_to_ptr(&self, base: *mut Self::Scalar, indices: Self::IntSimd) {
            unsafe { $scatter::<$scale>(base as $mut_ptr, indices.0, self.0) }
        }
        #[inline(always)]
        unsafe fn mask_scatter_to_ptr(
            &self,
            mask: Self::Mask,
            base: *mut Self::Scalar,
            indices: Self::IntSimd,
        ) {
            unsafe { $mask_scatter::<$scale>(base as $mut_ptr, mask.0, indices.0, self.0) }
        }
    };
    ($gather:ident, $scatter:ident, $mask_scatter:ident, $zero:ident, $const_ptr:ty, $mut_ptr:ty, $full_mask:expr, $scale:expr) => {
        #[inline(always)]
        unsafe fn gather_from_ptr(base: *const Self::Scalar, indices: Self::IntSimd) -> Self {
            unsafe {
                Self($gather::<$scale>(
                    $zero(),
                    $full_mask,
                    indices.0,
                    base as $const_ptr,
                ))
            }
        }
        #[inline(always)]
        unsafe fn mask_gather_from_ptr(
            mask: Self::Mask,
            base: *const Self::Scalar,
            indices: Self::IntSimd,
            alter: Self,
        ) -> Self {
            unsafe {
                Self($gather::<$scale>(
                    alter.0,
                    mask.0,
                    indices.0,
                    base as $const_ptr,
                ))
            }
        }
        #[inline(always)]
        unsafe fn maskz_gather_from_ptr(
            mask: Self::Mask,
            base: *const Self::Scalar,
            indices: Self::IntSimd,
        ) -> Self {
            unsafe {
                Self($gather::<$scale>(
                    $zero(),
                    mask.0,
                    indices.0,
                    base as $const_ptr,
                ))
            }
        }
        #[inline(always)]
        unsafe fn scatter_to_ptr(&self, base: *mut Self::Scalar, indices: Self::IntSimd) {
            unsafe { $scatter::<$scale>(base as $mut_ptr, indices.0, self.0) }
        }
        #[inline(always)]
        unsafe fn mask_scatter_to_ptr(
            &self,
            mask: Self::Mask,
            base: *mut Self::Scalar,
            indices: Self::IntSimd,
        ) {
            unsafe { $mask_scatter::<$scale>(base as $mut_ptr, mask.0, indices.0, self.0) }
        }
    };
}
pub(super) use trait_impl_gather_scatter_avx512;

macro_rules! trait_impl_gather_avx2 {
    (epi32) => {
        #[inline(always)]
        unsafe fn gather_from_ptr(base: *const Self::Scalar, indices: Self::IntSimd) -> Self {
            unsafe { Self(_mm256_i32gather_epi32::<4>(base as *const i32, indices.0)) }
        }
        #[inline(always)]
        unsafe fn mask_gather_from_ptr(
            mask: Self::Mask,
            base: *const Self::Scalar,
            indices: Self::IntSimd,
            alter: Self,
        ) -> Self {
            unsafe {
                Self(_mm256_mask_i32gather_epi32::<4>(
                    alter.0,
                    base as *const i32,
                    indices.0,
                    mask.0,
                ))
            }
        }
        #[inline(always)]
        unsafe fn maskz_gather_from_ptr(
            mask: Self::Mask,
            base: *const Self::Scalar,
            indices: Self::IntSimd,
        ) -> Self {
            unsafe {
                Self(_mm256_mask_i32gather_epi32::<4>(
                    _mm256_setzero_si256(),
                    base as *const i32,
                    indices.0,
                    mask.0,
                ))
            }
        }
    };
    (epi64) => {
        #[inline(always)]
        unsafe fn gather_from_ptr(base: *const Self::Scalar, indices: Self::IntSimd) -> Self {
            unsafe { Self(_mm256_i64gather_epi64::<8>(base as *const i64, indices.0)) }
        }
        #[inline(always)]
        unsafe fn mask_gather_from_ptr(
            mask: Self::Mask,
            base: *const Self::Scalar,
            indices: Self::IntSimd,
            alter: Self,
        ) -> Self {
            unsafe {
                Self(_mm256_mask_i64gather_epi64::<8>(
                    alter.0,
                    base as *const i64,
                    indices.0,
                    mask.0,
                ))
            }
        }
        #[inline(always)]
        unsafe fn maskz_gather_from_ptr(
            mask: Self::Mask,
            base: *const Self::Scalar,
            indices: Self::IntSimd,
        ) -> Self {
            unsafe {
                Self(_mm256_mask_i64gather_epi64::<8>(
                    _mm256_setzero_si256(),
                    base as *const i64,
                    indices.0,
                    mask.0,
                ))
            }
        }
    };
    (ps) => {
        #[inline(always)]
        unsafe fn gather_from_ptr(base: *const Self::Scalar, indices: Self::IntSimd) -> Self {
            unsafe { Self(_mm256_i32gather_ps::<4>(base, indices.0)) }
        }
        #[inline(always)]
        unsafe fn mask_gather_from_ptr(
            mask: Self::Mask,
            base: *const Self::Scalar,
            indices: Self::IntSimd,
            alter: Self,
        ) -> Self {
            unsafe {
                Self(_mm256_mask_i32gather_ps::<4>(
                    alter.0,
                    base,
                    indices.0,
                    _mm256_castsi256_ps(mask.0),
                ))
            }
        }
        #[inline(always)]
        unsafe fn maskz_gather_from_ptr(
            mask: Self::Mask,
            base: *const Self::Scalar,
            indices: Self::IntSimd,
        ) -> Self {
            unsafe {
                Self(_mm256_mask_i32gather_ps::<4>(
                    _mm256_setzero_ps(),
                    base,
                    indices.0,
                    _mm256_castsi256_ps(mask.0),
                ))
            }
        }
    };
    (pd) => {
        #[inline(always)]
        unsafe fn gather_from_ptr(base: *const Self::Scalar, indices: Self::IntSimd) -> Self {
            unsafe { Self(_mm256_i64gather_pd::<8>(base, indices.0)) }
        }
        #[inline(always)]
        unsafe fn mask_gather_from_ptr(
            mask: Self::Mask,
            base: *const Self::Scalar,
            indices: Self::IntSimd,
            alter: Self,
        ) -> Self {
            unsafe {
                Self(_mm256_mask_i64gather_pd::<8>(
                    alter.0,
                    base,
                    indices.0,
                    _mm256_castsi256_pd(mask.0),
                ))
            }
        }
        #[inline(always)]
        unsafe fn maskz_gather_from_ptr(
            mask: Self::Mask,
            base: *const Self::Scalar,
            indices: Self::IntSimd,
        ) -> Self {
            unsafe {
                Self(_mm256_mask_i64gather_pd::<8>(
                    _mm256_setzero_pd(),
                    base,
                    indices.0,
                    _mm256_castsi256_pd(mask.0),
                ))
            }
        }
    };
}
pub(super) use trait_impl_gather_avx2;

macro_rules! trait_impl_mask_load_store_avx2 {
    ($load:ident, $store:ident, $const_ptr:ty, $mut_ptr:ty) => {
        #[inline(always)]
        unsafe fn mask_load_from_ptr(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            let loaded = unsafe { Self($load(ptr as $const_ptr, mask.0)) };
            loaded.blend(mask, alter)
        }
        #[inline(always)]
        unsafe fn maskz_load_from_ptr(mask: Self::Mask, ptr: *const Self::Scalar) -> Self {
            unsafe { Self($load(ptr as $const_ptr, mask.0)) }
        }
        #[inline(always)]
        unsafe fn mask_load_from_ptr_aligned(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe { Self::mask_load_from_ptr(mask, ptr, alter) }
        }
        #[inline(always)]
        unsafe fn maskz_load_from_ptr_aligned(mask: Self::Mask, ptr: *const Self::Scalar) -> Self {
            unsafe { Self::maskz_load_from_ptr(mask, ptr) }
        }
        #[inline(always)]
        unsafe fn mask_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) {
            unsafe { $store(ptr as $mut_ptr, mask.0, self.0) }
        }
        #[inline(always)]
        unsafe fn mask_store_to_ptr_aligned(&self, mask: Self::Mask, ptr: *mut Self::Scalar) {
            unsafe { self.mask_store_to_ptr(mask, ptr) }
        }
    };
}
pub(super) use trait_impl_mask_load_store_avx2;

macro_rules! trait_impl_compress_expand_avx512 {
    (epi32, 512) => {
        crate::x86_64::macros::trait_impl_mask_load_store_avx512!(
            _mm512_mask_loadu_epi32,
            _mm512_mask_load_epi32,
            _mm512_mask_storeu_epi32,
            _mm512_mask_store_epi32,
            _mm512_setzero_si512,
            *const i32,
            *mut i32
        );
        crate::x86_64::macros::trait_impl_gather_scatter_avx512!(
            unmasked
            _mm512_i32gather_epi32,
            _mm512_mask_i32gather_epi32,
            _mm512_i32scatter_epi32,
            _mm512_mask_i32scatter_epi32,
            _mm512_setzero_si512,
            *const i32,
            *mut i32,
            4
        );
        #[inline(always)]
        fn compress(self, mask: Self::Mask) -> Self {
            unsafe { Self(_mm512_maskz_compress_epi32(mask.0, self.0)) }
        }
        #[inline(always)]
        fn expand(mask: Self::Mask, packed: Self, alter: Self) -> Self {
            unsafe { Self(_mm512_mask_expand_epi32(alter.0, mask.0, packed.0)) }
        }
        #[inline(always)]
        unsafe fn compress_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) -> usize {
            unsafe { _mm512_mask_compressstoreu_epi32(ptr as *mut i32, mask.0, self.0) };
            mask.0.count_ones() as usize
        }
        #[inline(always)]
        unsafe fn expand_load_from_ptr(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe {
                Self(_mm512_mask_expandloadu_epi32(
                    alter.0,
                    mask.0,
                    ptr as *const i32,
                ))
            }
        }
    };
    (epi32, 256) => {
        crate::x86_64::macros::trait_impl_mask_load_store_avx512!(
            _mm256_mask_loadu_epi32,
            _mm256_mask_load_epi32,
            _mm256_mask_storeu_epi32,
            _mm256_mask_store_epi32,
            _mm256_setzero_si256,
            *const i32,
            *mut i32
        );
        crate::x86_64::macros::trait_impl_gather_scatter_avx512!(
            _mm256_mmask_i32gather_epi32,
            _mm256_i32scatter_epi32,
            _mm256_mask_i32scatter_epi32,
            _mm256_setzero_si256,
            *const i32,
            *mut i32,
            u8::MAX,
            4
        );
        #[inline(always)]
        fn compress(self, mask: Self::Mask) -> Self {
            unsafe { Self(_mm256_maskz_compress_epi32(mask.0, self.0)) }
        }
        #[inline(always)]
        fn expand(mask: Self::Mask, packed: Self, alter: Self) -> Self {
            unsafe { Self(_mm256_mask_expand_epi32(alter.0, mask.0, packed.0)) }
        }
        #[inline(always)]
        unsafe fn compress_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) -> usize {
            unsafe { _mm256_mask_compressstoreu_epi32(ptr as *mut i32, mask.0, self.0) };
            mask.0.count_ones() as usize
        }
        #[inline(always)]
        unsafe fn expand_load_from_ptr(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe {
                Self(_mm256_mask_expandloadu_epi32(
                    alter.0,
                    mask.0,
                    ptr as *const i32,
                ))
            }
        }
    };
    (epi64, 512) => {
        crate::x86_64::macros::trait_impl_mask_load_store_avx512!(
            _mm512_mask_loadu_epi64,
            _mm512_mask_load_epi64,
            _mm512_mask_storeu_epi64,
            _mm512_mask_store_epi64,
            _mm512_setzero_si512,
            *const i64,
            *mut i64
        );
        crate::x86_64::macros::trait_impl_gather_scatter_avx512!(
            unmasked
            _mm512_i64gather_epi64,
            _mm512_mask_i64gather_epi64,
            _mm512_i64scatter_epi64,
            _mm512_mask_i64scatter_epi64,
            _mm512_setzero_si512,
            *const i64,
            *mut i64,
            8
        );
        #[inline(always)]
        fn compress(self, mask: Self::Mask) -> Self {
            unsafe { Self(_mm512_maskz_compress_epi64(mask.0, self.0)) }
        }
        #[inline(always)]
        fn expand(mask: Self::Mask, packed: Self, alter: Self) -> Self {
            unsafe { Self(_mm512_mask_expand_epi64(alter.0, mask.0, packed.0)) }
        }
        #[inline(always)]
        unsafe fn compress_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) -> usize {
            unsafe { _mm512_mask_compressstoreu_epi64(ptr as *mut i64, mask.0, self.0) };
            mask.0.count_ones() as usize
        }
        #[inline(always)]
        unsafe fn expand_load_from_ptr(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe {
                Self(_mm512_mask_expandloadu_epi64(
                    alter.0,
                    mask.0,
                    ptr as *const i64,
                ))
            }
        }
    };
    (epi64, 256) => {
        crate::x86_64::macros::trait_impl_mask_load_store_avx512!(
            _mm256_mask_loadu_epi64,
            _mm256_mask_load_epi64,
            _mm256_mask_storeu_epi64,
            _mm256_mask_store_epi64,
            _mm256_setzero_si256,
            *const i64,
            *mut i64
        );
        crate::x86_64::macros::trait_impl_gather_scatter_avx512!(
            _mm256_mmask_i64gather_epi64,
            _mm256_i64scatter_epi64,
            _mm256_mask_i64scatter_epi64,
            _mm256_setzero_si256,
            *const i64,
            *mut i64,
            u8::MAX,
            8
        );
        #[inline(always)]
        fn compress(self, mask: Self::Mask) -> Self {
            unsafe { Self(_mm256_maskz_compress_epi64(mask.0, self.0)) }
        }
        #[inline(always)]
        fn expand(mask: Self::Mask, packed: Self, alter: Self) -> Self {
            unsafe { Self(_mm256_mask_expand_epi64(alter.0, mask.0, packed.0)) }
        }
        #[inline(always)]
        unsafe fn compress_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) -> usize {
            unsafe { _mm256_mask_compressstoreu_epi64(ptr as *mut i64, mask.0, self.0) };
            mask.0.count_ones() as usize
        }
        #[inline(always)]
        unsafe fn expand_load_from_ptr(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe {
                Self(_mm256_mask_expandloadu_epi64(
                    alter.0,
                    mask.0,
                    ptr as *const i64,
                ))
            }
        }
    };
    (ps, 512) => {
        crate::x86_64::macros::trait_impl_mask_load_store_avx512!(
            _mm512_mask_loadu_ps,
            _mm512_mask_load_ps,
            _mm512_mask_storeu_ps,
            _mm512_mask_store_ps,
            _mm512_setzero_ps,
            *const f32,
            *mut f32
        );
        crate::x86_64::macros::trait_impl_gather_scatter_avx512!(
            unmasked
            _mm512_i32gather_ps,
            _mm512_mask_i32gather_ps,
            _mm512_i32scatter_ps,
            _mm512_mask_i32scatter_ps,
            _mm512_setzero_ps,
            *const f32,
            *mut f32,
            4
        );
        #[inline(always)]
        fn compress(self, mask: Self::Mask) -> Self {
            unsafe { Self(_mm512_maskz_compress_ps(mask.0, self.0)) }
        }
        #[inline(always)]
        fn expand(mask: Self::Mask, packed: Self, alter: Self) -> Self {
            unsafe { Self(_mm512_mask_expand_ps(alter.0, mask.0, packed.0)) }
        }
        #[inline(always)]
        unsafe fn compress_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) -> usize {
            unsafe { _mm512_mask_compressstoreu_ps(ptr, mask.0, self.0) };
            mask.0.count_ones() as usize
        }
        #[inline(always)]
        unsafe fn expand_load_from_ptr(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe { Self(_mm512_mask_expandloadu_ps(alter.0, mask.0, ptr)) }
        }
    };
    (ps, 256) => {
        crate::x86_64::macros::trait_impl_mask_load_store_avx512!(
            _mm256_mask_loadu_ps,
            _mm256_mask_load_ps,
            _mm256_mask_storeu_ps,
            _mm256_mask_store_ps,
            _mm256_setzero_ps,
            *const f32,
            *mut f32
        );
        crate::x86_64::macros::trait_impl_gather_scatter_avx512!(
            _mm256_mmask_i32gather_ps,
            _mm256_i32scatter_ps,
            _mm256_mask_i32scatter_ps,
            _mm256_setzero_ps,
            *const f32,
            *mut f32,
            u8::MAX,
            4
        );
        #[inline(always)]
        fn compress(self, mask: Self::Mask) -> Self {
            unsafe { Self(_mm256_maskz_compress_ps(mask.0, self.0)) }
        }
        #[inline(always)]
        fn expand(mask: Self::Mask, packed: Self, alter: Self) -> Self {
            unsafe { Self(_mm256_mask_expand_ps(alter.0, mask.0, packed.0)) }
        }
        #[inline(always)]
        unsafe fn compress_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) -> usize {
            unsafe { _mm256_mask_compressstoreu_ps(ptr, mask.0, self.0) };
            mask.0.count_ones() as usize
        }
        #[inline(always)]
        unsafe fn expand_load_from_ptr(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe { Self(_mm256_mask_expandloadu_ps(alter.0, mask.0, ptr)) }
        }
    };
    (pd, 512) => {
        crate::x86_64::macros::trait_impl_mask_load_store_avx512!(
            _mm512_mask_loadu_pd,
            _mm512_mask_load_pd,
            _mm512_mask_storeu_pd,
            _mm512_mask_store_pd,
            _mm512_setzero_pd,
            *const f64,
            *mut f64
        );
        crate::x86_64::macros::trait_impl_gather_scatter_avx512!(
            unmasked
            _mm512_i64gather_pd,
            _mm512_mask_i64gather_pd,
            _mm512_i64scatter_pd,
            _mm512_mask_i64scatter_pd,
            _mm512_setzero_pd,
            *const f64,
            *mut f64,
            8
        );
        #[inline(always)]
        fn compress(self, mask: Self::Mask) -> Self {
            unsafe { Self(_mm512_maskz_compress_pd(mask.0, self.0)) }
        }
        #[inline(always)]
        fn expand(mask: Self::Mask, packed: Self, alter: Self) -> Self {
            unsafe { Self(_mm512_mask_expand_pd(alter.0, mask.0, packed.0)) }
        }
        #[inline(always)]
        unsafe fn compress_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) -> usize {
            unsafe { _mm512_mask_compressstoreu_pd(ptr, mask.0, self.0) };
            mask.0.count_ones() as usize
        }
        #[inline(always)]
        unsafe fn expand_load_from_ptr(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe { Self(_mm512_mask_expandloadu_pd(alter.0, mask.0, ptr)) }
        }
    };
    (pd, 256) => {
        crate::x86_64::macros::trait_impl_mask_load_store_avx512!(
            _mm256_mask_loadu_pd,
            _mm256_mask_load_pd,
            _mm256_mask_storeu_pd,
            _mm256_mask_store_pd,
            _mm256_setzero_pd,
            *const f64,
            *mut f64
        );
        crate::x86_64::macros::trait_impl_gather_scatter_avx512!(
            _mm256_mmask_i64gather_pd,
            _mm256_i64scatter_pd,
            _mm256_mask_i64scatter_pd,
            _mm256_setzero_pd,
            *const f64,
            *mut f64,
            u8::MAX,
            8
        );
        #[inline(always)]
        fn compress(self, mask: Self::Mask) -> Self {
            unsafe { Self(_mm256_maskz_compress_pd(mask.0, self.0)) }
        }
        #[inline(always)]
        fn expand(mask: Self::Mask, packed: Self, alter: Self) -> Self {
            unsafe { Self(_mm256_mask_expand_pd(alter.0, mask.0, packed.0)) }
        }
        #[inline(always)]
        unsafe fn compress_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) -> usize {
            unsafe { _mm256_mask_compressstoreu_pd(ptr, mask.0, self.0) };
            mask.0.count_ones() as usize
        }
        #[inline(always)]
        unsafe fn expand_load_from_ptr(
            mask: Self::Mask,
            ptr: *const Self::Scalar,
            alter: Self,
        ) -> Self {
            unsafe { Self(_mm256_mask_expandloadu_pd(alter.0, mask.0, ptr)) }
        }
    };
}
pub(super) use trait_impl_compress_expand_avx512;

macro_rules! impl_x86_narrow_128 {
    ($Wide:ty, $Narrow:ty, i16_i8, unsigned) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let mask = _mm_setr_epi8(
                        0, 2, 4, 6, 8, 10, 12, 14, -128, -128, -128, -128, -128, -128, -128, -128,
                    );
                    <$Narrow>::from(_mm_or_si128(
                        _mm_shuffle_epi8(self.0, mask),
                        _mm_slli_si128::<8>(_mm_shuffle_epi8(hi.0, mask)),
                    ))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                let lo = self.simd_min(Self::splat(u8::MAX as u16));
                let hi = hi.simd_min(Self::splat(u8::MAX as u16));
                Self::narrow_combine(lo, hi)
            }
        }
    };
    ($Wide:ty, $Narrow:ty, i16_i8, $sat:ident) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let mask = _mm_setr_epi8(
                        0, 2, 4, 6, 8, 10, 12, 14, -128, -128, -128, -128, -128, -128, -128, -128,
                    );
                    <$Narrow>::from(_mm_or_si128(
                        _mm_shuffle_epi8(self.0, mask),
                        _mm_slli_si128::<8>(_mm_shuffle_epi8(hi.0, mask)),
                    ))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe { <$Narrow>::from($sat(self.0, hi.0)) }
            }
        }
    };
    ($Wide:ty, $Narrow:ty, i32_i16, unsigned) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let mask = _mm_setr_epi8(
                        0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
                    );
                    <$Narrow>::from(_mm_or_si128(
                        _mm_shuffle_epi8(self.0, mask),
                        _mm_slli_si128::<8>(_mm_shuffle_epi8(hi.0, mask)),
                    ))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                let lo = self.simd_min(Self::splat(u16::MAX as u32));
                let hi = hi.simd_min(Self::splat(u16::MAX as u32));
                Self::narrow_combine(lo, hi)
            }
        }
    };
    ($Wide:ty, $Narrow:ty, i32_i16, $sat:ident) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let mask = _mm_setr_epi8(
                        0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
                    );
                    <$Narrow>::from(_mm_or_si128(
                        _mm_shuffle_epi8(self.0, mask),
                        _mm_slli_si128::<8>(_mm_shuffle_epi8(hi.0, mask)),
                    ))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe { <$Narrow>::from($sat(self.0, hi.0)) }
            }
        }
    };
    ($Wide:ty, $Narrow:ty, i64_i32, signed) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let mask = _mm_setr_epi8(
                        0, 1, 2, 3, 8, 9, 10, 11, -128, -128, -128, -128, -128, -128, -128, -128,
                    );
                    <$Narrow>::from(_mm_or_si128(
                        _mm_shuffle_epi8(self.0, mask),
                        _mm_slli_si128::<8>(_mm_shuffle_epi8(hi.0, mask)),
                    ))
                }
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
                unsafe {
                    let mask = _mm_setr_epi8(
                        0, 1, 2, 3, 8, 9, 10, 11, -128, -128, -128, -128, -128, -128, -128, -128,
                    );
                    <$Narrow>::from(_mm_or_si128(
                        _mm_shuffle_epi8(self.0, mask),
                        _mm_slli_si128::<8>(_mm_shuffle_epi8(hi.0, mask)),
                    ))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                let lo = self.simd_min(Self::splat(u32::MAX as u64));
                let hi = hi.simd_min(Self::splat(u32::MAX as u64));
                Self::narrow_combine(lo, hi)
            }
        }
    };
}

macro_rules! impl_x86_narrow_256 {
    ($Wide:ty, $Narrow:ty, i16_i8, unsigned) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let mask = _mm256_setr_epi8(
                        0, 2, 4, 6, 8, 10, 12, 14, -128, -128, -128, -128, -128, -128, -128, -128,
                        0, 2, 4, 6, 8, 10, 12, 14, -128, -128, -128, -128, -128, -128, -128, -128,
                    );
                    let packed = _mm256_or_si256(
                        _mm256_shuffle_epi8(self.0, mask),
                        _mm256_slli_si256::<8>(_mm256_shuffle_epi8(hi.0, mask)),
                    );
                    <$Narrow>::from(_mm256_permute4x64_epi64::<0b1101_1000>(packed))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                let lo = self.simd_min(Self::splat(u8::MAX as u16));
                let hi = hi.simd_min(Self::splat(u8::MAX as u16));
                Self::narrow_combine(lo, hi)
            }
        }
    };
    ($Wide:ty, $Narrow:ty, i16_i8, $sat:ident) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let mask = _mm256_setr_epi8(
                        0, 2, 4, 6, 8, 10, 12, 14, -128, -128, -128, -128, -128, -128, -128, -128,
                        0, 2, 4, 6, 8, 10, 12, 14, -128, -128, -128, -128, -128, -128, -128, -128,
                    );
                    let packed = _mm256_or_si256(
                        _mm256_shuffle_epi8(self.0, mask),
                        _mm256_slli_si256::<8>(_mm256_shuffle_epi8(hi.0, mask)),
                    );
                    <$Narrow>::from(_mm256_permute4x64_epi64::<0b1101_1000>(packed))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    <$Narrow>::from(_mm256_permute4x64_epi64::<0b1101_1000>($sat(self.0, hi.0)))
                }
            }
        }
    };
    ($Wide:ty, $Narrow:ty, i32_i16, unsigned) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let mask = _mm256_setr_epi8(
                        0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
                        0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
                    );
                    let packed = _mm256_or_si256(
                        _mm256_shuffle_epi8(self.0, mask),
                        _mm256_slli_si256::<8>(_mm256_shuffle_epi8(hi.0, mask)),
                    );
                    <$Narrow>::from(_mm256_permute4x64_epi64::<0b1101_1000>(packed))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                let lo = self.simd_min(Self::splat(u16::MAX as u32));
                let hi = hi.simd_min(Self::splat(u16::MAX as u32));
                Self::narrow_combine(lo, hi)
            }
        }
    };
    ($Wide:ty, $Narrow:ty, i32_i16, $sat:ident) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let mask = _mm256_setr_epi8(
                        0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
                        0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
                    );
                    let packed = _mm256_or_si256(
                        _mm256_shuffle_epi8(self.0, mask),
                        _mm256_slli_si256::<8>(_mm256_shuffle_epi8(hi.0, mask)),
                    );
                    <$Narrow>::from(_mm256_permute4x64_epi64::<0b1101_1000>(packed))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    <$Narrow>::from(_mm256_permute4x64_epi64::<0b1101_1000>($sat(self.0, hi.0)))
                }
            }
        }
    };
    ($Wide:ty, $Narrow:ty, i64_i32, signed) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let mask = _mm256_setr_epi8(
                        0, 1, 2, 3, 8, 9, 10, 11, -128, -128, -128, -128, -128, -128, -128, -128,
                        0, 1, 2, 3, 8, 9, 10, 11, -128, -128, -128, -128, -128, -128, -128, -128,
                    );
                    let packed = _mm256_or_si256(
                        _mm256_shuffle_epi8(self.0, mask),
                        _mm256_slli_si256::<8>(_mm256_shuffle_epi8(hi.0, mask)),
                    );
                    <$Narrow>::from(_mm256_permute4x64_epi64::<0b1101_1000>(packed))
                }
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
                unsafe {
                    let mask = _mm256_setr_epi8(
                        0, 1, 2, 3, 8, 9, 10, 11, -128, -128, -128, -128, -128, -128, -128, -128,
                        0, 1, 2, 3, 8, 9, 10, 11, -128, -128, -128, -128, -128, -128, -128, -128,
                    );
                    let packed = _mm256_or_si256(
                        _mm256_shuffle_epi8(self.0, mask),
                        _mm256_slli_si256::<8>(_mm256_shuffle_epi8(hi.0, mask)),
                    );
                    <$Narrow>::from(_mm256_permute4x64_epi64::<0b1101_1000>(packed))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                let lo = self.simd_min(Self::splat(u32::MAX as u64));
                let hi = hi.simd_min(Self::splat(u32::MAX as u64));
                Self::narrow_combine(lo, hi)
            }
        }
    };
}

pub(super) use impl_x86_narrow_128;
pub(super) use impl_x86_narrow_256;

macro_rules! impl_x86_narrow_avx512_256 {
    ($Wide:ty, $Narrow:ty, $trunc:ident, unsigned, $max:expr) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let lo = $trunc(self.0);
                    let hi = $trunc(hi.0);
                    <$Narrow>::from(_mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                let lo = self.simd_min(Self::splat($max));
                let hi = hi.simd_min(Self::splat($max));
                Self::narrow_combine(lo, hi)
            }
        }
    };
    ($Wide:ty, $Narrow:ty, $trunc:ident, $sat:ident) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let lo = $trunc(self.0);
                    let hi = $trunc(hi.0);
                    <$Narrow>::from(_mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let lo = $sat(self.0);
                    let hi = $sat(hi.0);
                    <$Narrow>::from(_mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1))
                }
            }
        }
    };
}

macro_rules! impl_x86_narrow_avx512_512 {
    ($Wide:ty, $Narrow:ty, $trunc:ident, unsigned, $max:expr) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let lo = $trunc(self.0);
                    let hi = $trunc(hi.0);
                    <$Narrow>::from(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                let lo = self.simd_min(Self::splat($max));
                let hi = hi.simd_min(Self::splat($max));
                Self::narrow_combine(lo, hi)
            }
        }
    };
    ($Wide:ty, $Narrow:ty, $trunc:ident, $sat:ident) => {
        impl $crate::NarrowableSimdTrait for $Wide {
            type NarrowedSimd = $Narrow;
            #[inline(always)]
            fn narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let lo = $trunc(self.0);
                    let hi = $trunc(hi.0);
                    <$Narrow>::from(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1))
                }
            }
            #[inline(always)]
            fn saturating_narrow_combine(self, hi: Self) -> Self::NarrowedSimd {
                unsafe {
                    let lo = $sat(self.0);
                    let hi = $sat(hi.0);
                    <$Narrow>::from(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1))
                }
            }
        }
    };
}

pub(super) use impl_x86_narrow_avx512_256;
pub(super) use impl_x86_narrow_avx512_512;

#[inline(always)]
pub(super) unsafe fn mulhi_epu64_128(lhs: __m128i, rhs: __m128i) -> __m128i {
    unsafe {
        let mask = _mm_set1_epi64x(0xffff_ffff);
        let lhs_hi = _mm_srli_epi64::<32>(lhs);
        let rhs_hi = _mm_srli_epi64::<32>(rhs);
        let lo_lo = _mm_mul_epu32(lhs, rhs);
        let lo_hi = _mm_mul_epu32(lhs, rhs_hi);
        let hi_lo = _mm_mul_epu32(lhs_hi, rhs);
        let hi_hi = _mm_mul_epu32(lhs_hi, rhs_hi);
        let carry = _mm_srli_epi64::<32>(_mm_add_epi64(
            _mm_add_epi64(_mm_srli_epi64::<32>(lo_lo), _mm_and_si128(lo_hi, mask)),
            _mm_and_si128(hi_lo, mask),
        ));
        _mm_add_epi64(
            _mm_add_epi64(hi_hi, _mm_srli_epi64::<32>(lo_hi)),
            _mm_add_epi64(_mm_srli_epi64::<32>(hi_lo), carry),
        )
    }
}

#[inline(always)]
pub(super) unsafe fn mulhi_epi64_128(lhs: __m128i, rhs: __m128i) -> __m128i {
    unsafe {
        let unsigned = mulhi_epu64_128(lhs, rhs);
        let zero = _mm_setzero_si128();
        let lhs_neg = _mm_cmpgt_epi64(zero, lhs);
        let rhs_neg = _mm_cmpgt_epi64(zero, rhs);
        _mm_sub_epi64(
            _mm_sub_epi64(unsigned, _mm_and_si128(lhs_neg, rhs)),
            _mm_and_si128(rhs_neg, lhs),
        )
    }
}

#[inline(always)]
pub(super) unsafe fn mulhi_epu64_256(lhs: __m256i, rhs: __m256i) -> __m256i {
    unsafe {
        let mask = _mm256_set1_epi64x(0xffff_ffff);
        let lhs_hi = _mm256_srli_epi64::<32>(lhs);
        let rhs_hi = _mm256_srli_epi64::<32>(rhs);
        let lo_lo = _mm256_mul_epu32(lhs, rhs);
        let lo_hi = _mm256_mul_epu32(lhs, rhs_hi);
        let hi_lo = _mm256_mul_epu32(lhs_hi, rhs);
        let hi_hi = _mm256_mul_epu32(lhs_hi, rhs_hi);
        let carry = _mm256_srli_epi64::<32>(_mm256_add_epi64(
            _mm256_add_epi64(
                _mm256_srli_epi64::<32>(lo_lo),
                _mm256_and_si256(lo_hi, mask),
            ),
            _mm256_and_si256(hi_lo, mask),
        ));
        _mm256_add_epi64(
            _mm256_add_epi64(hi_hi, _mm256_srli_epi64::<32>(lo_hi)),
            _mm256_add_epi64(_mm256_srli_epi64::<32>(hi_lo), carry),
        )
    }
}

#[inline(always)]
pub(super) unsafe fn mulhi_epi64_256(lhs: __m256i, rhs: __m256i) -> __m256i {
    unsafe {
        let unsigned = mulhi_epu64_256(lhs, rhs);
        let zero = _mm256_setzero_si256();
        let lhs_neg = _mm256_cmpgt_epi64(zero, lhs);
        let rhs_neg = _mm256_cmpgt_epi64(zero, rhs);
        _mm256_sub_epi64(
            _mm256_sub_epi64(unsigned, _mm256_and_si256(lhs_neg, rhs)),
            _mm256_and_si256(rhs_neg, lhs),
        )
    }
}

#[inline(always)]
pub(super) unsafe fn mulhi_epu64_512(lhs: __m512i, rhs: __m512i) -> __m512i {
    unsafe {
        let mask = _mm512_set1_epi64(0xffff_ffff);
        let lhs_hi = _mm512_srli_epi64::<32>(lhs);
        let rhs_hi = _mm512_srli_epi64::<32>(rhs);
        let lo_lo = _mm512_mul_epu32(lhs, rhs);
        let lo_hi = _mm512_mul_epu32(lhs, rhs_hi);
        let hi_lo = _mm512_mul_epu32(lhs_hi, rhs);
        let hi_hi = _mm512_mul_epu32(lhs_hi, rhs_hi);
        let carry = _mm512_srli_epi64::<32>(_mm512_add_epi64(
            _mm512_add_epi64(
                _mm512_srli_epi64::<32>(lo_lo),
                _mm512_and_si512(lo_hi, mask),
            ),
            _mm512_and_si512(hi_lo, mask),
        ));
        _mm512_add_epi64(
            _mm512_add_epi64(hi_hi, _mm512_srli_epi64::<32>(lo_hi)),
            _mm512_add_epi64(_mm512_srli_epi64::<32>(hi_lo), carry),
        )
    }
}

#[inline(always)]
pub(super) unsafe fn mulhi_epi64_512(lhs: __m512i, rhs: __m512i) -> __m512i {
    unsafe {
        let unsigned = mulhi_epu64_512(lhs, rhs);
        let zero = _mm512_setzero_si512();
        let lhs_neg = _mm512_cmpgt_epi64_mask(zero, lhs);
        let rhs_neg = _mm512_cmpgt_epi64_mask(zero, rhs);
        _mm512_sub_epi64(
            _mm512_sub_epi64(unsigned, _mm512_maskz_mov_epi64(lhs_neg, rhs)),
            _mm512_maskz_mov_epi64(rhs_neg, lhs),
        )
    }
}

#[inline(always)]
pub(super) fn compact_odd_bits_to_usize(mask: u32) -> usize {
    let mut bits = (mask >> 1) & 0x5555_5555;
    bits = (bits | (bits >> 1)) & 0x3333_3333;
    bits = (bits | (bits >> 2)) & 0x0f0f_0f0f;
    bits = (bits | (bits >> 4)) & 0x00ff_00ff;
    bits = (bits | (bits >> 8)) & 0x0000_ffff;
    bits as usize
}

macro_rules! trait_impl_deinterleave_sse_i8 {
    () => {
        #[inline(always)]
        fn deinterleave(self, rhs: Self) -> (Self, Self) {
            unsafe {
                let even = _mm_setr_epi8(
                    0, 2, 4, 6, 8, 10, 12, 14, -128, -128, -128, -128, -128, -128, -128, -128,
                );
                let odd = _mm_setr_epi8(
                    1, 3, 5, 7, 9, 11, 13, 15, -128, -128, -128, -128, -128, -128, -128, -128,
                );
                (
                    Self(_mm_or_si128(
                        _mm_shuffle_epi8(self.0, even),
                        _mm_slli_si128::<8>(_mm_shuffle_epi8(rhs.0, even)),
                    )),
                    Self(_mm_or_si128(
                        _mm_shuffle_epi8(self.0, odd),
                        _mm_slli_si128::<8>(_mm_shuffle_epi8(rhs.0, odd)),
                    )),
                )
            }
        }
    };
}

macro_rules! trait_impl_deinterleave_sse_i16 {
    () => {
        #[inline(always)]
        fn deinterleave(self, rhs: Self) -> (Self, Self) {
            unsafe {
                let even = _mm_setr_epi8(
                    0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
                );
                let odd = _mm_setr_epi8(
                    2, 3, 6, 7, 10, 11, 14, 15, -128, -128, -128, -128, -128, -128, -128, -128,
                );
                (
                    Self(_mm_or_si128(
                        _mm_shuffle_epi8(self.0, even),
                        _mm_slli_si128::<8>(_mm_shuffle_epi8(rhs.0, even)),
                    )),
                    Self(_mm_or_si128(
                        _mm_shuffle_epi8(self.0, odd),
                        _mm_slli_si128::<8>(_mm_shuffle_epi8(rhs.0, odd)),
                    )),
                )
            }
        }
    };
}

macro_rules! trait_impl_deinterleave_avx2_i8 {
    () => {
        #[inline(always)]
        fn deinterleave(self, rhs: Self) -> (Self, Self) {
            unsafe {
                let even = _mm256_setr_epi8(
                    0, 2, 4, 6, 8, 10, 12, 14, -128, -128, -128, -128, -128, -128, -128, -128, 0,
                    2, 4, 6, 8, 10, 12, 14, -128, -128, -128, -128, -128, -128, -128, -128,
                );
                let odd = _mm256_setr_epi8(
                    1, 3, 5, 7, 9, 11, 13, 15, -128, -128, -128, -128, -128, -128, -128, -128, 1,
                    3, 5, 7, 9, 11, 13, 15, -128, -128, -128, -128, -128, -128, -128, -128,
                );
                let self_even =
                    _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_shuffle_epi8(self.0, even));
                let rhs_even =
                    _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_shuffle_epi8(rhs.0, even));
                let self_odd =
                    _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_shuffle_epi8(self.0, odd));
                let rhs_odd =
                    _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_shuffle_epi8(rhs.0, odd));
                (
                    Self(_mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm256_castsi256_si128(self_even)),
                        _mm256_castsi256_si128(rhs_even),
                        1,
                    )),
                    Self(_mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm256_castsi256_si128(self_odd)),
                        _mm256_castsi256_si128(rhs_odd),
                        1,
                    )),
                )
            }
        }
    };
}

macro_rules! trait_impl_deinterleave_avx2_i16 {
    () => {
        #[inline(always)]
        fn deinterleave(self, rhs: Self) -> (Self, Self) {
            unsafe {
                let even = _mm256_setr_epi8(
                    0, 1, 4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128, 0, 1,
                    4, 5, 8, 9, 12, 13, -128, -128, -128, -128, -128, -128, -128, -128,
                );
                let odd = _mm256_setr_epi8(
                    2, 3, 6, 7, 10, 11, 14, 15, -128, -128, -128, -128, -128, -128, -128, -128, 2,
                    3, 6, 7, 10, 11, 14, 15, -128, -128, -128, -128, -128, -128, -128, -128,
                );
                let self_even =
                    _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_shuffle_epi8(self.0, even));
                let rhs_even =
                    _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_shuffle_epi8(rhs.0, even));
                let self_odd =
                    _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_shuffle_epi8(self.0, odd));
                let rhs_odd =
                    _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_shuffle_epi8(rhs.0, odd));
                (
                    Self(_mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm256_castsi256_si128(self_even)),
                        _mm256_castsi256_si128(rhs_even),
                        1,
                    )),
                    Self(_mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm256_castsi256_si128(self_odd)),
                        _mm256_castsi256_si128(rhs_odd),
                        1,
                    )),
                )
            }
        }
    };
}

macro_rules! trait_impl_shuffle_sse_i16 {
    () => {
        #[inline(always)]
        fn shuffle(self, indices: Self::IntSimd) -> Self {
            unsafe {
                let local_indices = _mm_and_si128(indices.0, _mm_set1_epi16(7));
                let offsets = _mm_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1);
                let base =
                    _mm_mullo_epi16(_mm_slli_epi16::<1>(local_indices), _mm_set1_epi16(0x0101));
                Self(_mm_shuffle_epi8(self.0, _mm_add_epi8(base, offsets)))
            }
        }
    };
}

macro_rules! trait_impl_rotate_sse_i8 {
    () => {
        #[inline(always)]
        fn rotate_left<const OFFSET: usize>(self) -> Self {
            assert!(OFFSET < Self::LANES);
            match OFFSET {
                0 => self,
                1 => unsafe { Self(_mm_alignr_epi8::<1>(self.0, self.0)) },
                2 => unsafe { Self(_mm_alignr_epi8::<2>(self.0, self.0)) },
                3 => unsafe { Self(_mm_alignr_epi8::<3>(self.0, self.0)) },
                4 => unsafe { Self(_mm_alignr_epi8::<4>(self.0, self.0)) },
                5 => unsafe { Self(_mm_alignr_epi8::<5>(self.0, self.0)) },
                6 => unsafe { Self(_mm_alignr_epi8::<6>(self.0, self.0)) },
                7 => unsafe { Self(_mm_alignr_epi8::<7>(self.0, self.0)) },
                8 => unsafe { Self(_mm_alignr_epi8::<8>(self.0, self.0)) },
                9 => unsafe { Self(_mm_alignr_epi8::<9>(self.0, self.0)) },
                10 => unsafe { Self(_mm_alignr_epi8::<10>(self.0, self.0)) },
                11 => unsafe { Self(_mm_alignr_epi8::<11>(self.0, self.0)) },
                12 => unsafe { Self(_mm_alignr_epi8::<12>(self.0, self.0)) },
                13 => unsafe { Self(_mm_alignr_epi8::<13>(self.0, self.0)) },
                14 => unsafe { Self(_mm_alignr_epi8::<14>(self.0, self.0)) },
                15 => unsafe { Self(_mm_alignr_epi8::<15>(self.0, self.0)) },
                _ => unreachable!(),
            }
        }

        #[inline(always)]
        fn rotate_right<const OFFSET: usize>(self) -> Self {
            assert!(OFFSET < Self::LANES);
            match OFFSET {
                0 => self,
                1 => unsafe { Self(_mm_alignr_epi8::<15>(self.0, self.0)) },
                2 => unsafe { Self(_mm_alignr_epi8::<14>(self.0, self.0)) },
                3 => unsafe { Self(_mm_alignr_epi8::<13>(self.0, self.0)) },
                4 => unsafe { Self(_mm_alignr_epi8::<12>(self.0, self.0)) },
                5 => unsafe { Self(_mm_alignr_epi8::<11>(self.0, self.0)) },
                6 => unsafe { Self(_mm_alignr_epi8::<10>(self.0, self.0)) },
                7 => unsafe { Self(_mm_alignr_epi8::<9>(self.0, self.0)) },
                8 => unsafe { Self(_mm_alignr_epi8::<8>(self.0, self.0)) },
                9 => unsafe { Self(_mm_alignr_epi8::<7>(self.0, self.0)) },
                10 => unsafe { Self(_mm_alignr_epi8::<6>(self.0, self.0)) },
                11 => unsafe { Self(_mm_alignr_epi8::<5>(self.0, self.0)) },
                12 => unsafe { Self(_mm_alignr_epi8::<4>(self.0, self.0)) },
                13 => unsafe { Self(_mm_alignr_epi8::<3>(self.0, self.0)) },
                14 => unsafe { Self(_mm_alignr_epi8::<2>(self.0, self.0)) },
                15 => unsafe { Self(_mm_alignr_epi8::<1>(self.0, self.0)) },
                _ => unreachable!(),
            }
        }
    };
}

macro_rules! trait_impl_rotate_sse_i16 {
    () => {
        #[inline(always)]
        fn rotate_left<const OFFSET: usize>(self) -> Self {
            assert!(OFFSET < Self::LANES);
            match OFFSET {
                0 => self,
                1 => unsafe { Self(_mm_alignr_epi8::<2>(self.0, self.0)) },
                2 => unsafe { Self(_mm_alignr_epi8::<4>(self.0, self.0)) },
                3 => unsafe { Self(_mm_alignr_epi8::<6>(self.0, self.0)) },
                4 => unsafe { Self(_mm_alignr_epi8::<8>(self.0, self.0)) },
                5 => unsafe { Self(_mm_alignr_epi8::<10>(self.0, self.0)) },
                6 => unsafe { Self(_mm_alignr_epi8::<12>(self.0, self.0)) },
                7 => unsafe { Self(_mm_alignr_epi8::<14>(self.0, self.0)) },
                _ => unreachable!(),
            }
        }

        #[inline(always)]
        fn rotate_right<const OFFSET: usize>(self) -> Self {
            assert!(OFFSET < Self::LANES);
            match OFFSET {
                0 => self,
                1 => unsafe { Self(_mm_alignr_epi8::<14>(self.0, self.0)) },
                2 => unsafe { Self(_mm_alignr_epi8::<12>(self.0, self.0)) },
                3 => unsafe { Self(_mm_alignr_epi8::<10>(self.0, self.0)) },
                4 => unsafe { Self(_mm_alignr_epi8::<8>(self.0, self.0)) },
                5 => unsafe { Self(_mm_alignr_epi8::<6>(self.0, self.0)) },
                6 => unsafe { Self(_mm_alignr_epi8::<4>(self.0, self.0)) },
                7 => unsafe { Self(_mm_alignr_epi8::<2>(self.0, self.0)) },
                _ => unreachable!(),
            }
        }
    };
}

macro_rules! trait_impl_shuffle_sse_i8 {
    () => {
        #[inline(always)]
        fn shuffle(self, indices: Self::IntSimd) -> Self {
            unsafe {
                let local_indices = _mm_and_si128(indices.0, _mm_set1_epi8(15));
                Self(_mm_shuffle_epi8(self.0, local_indices))
            }
        }

        #[inline(always)]
        fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
            unsafe {
                let local_indices = _mm_and_si128(indices.0, _mm_set1_epi8(15));
                let lhs = _mm_shuffle_epi8(self.0, local_indices);
                let rhs = _mm_shuffle_epi8(rhs.0, local_indices);
                let rhs_mask = _mm_cmpgt_epi8(indices.0, _mm_set1_epi8(15));
                Self(_mm_blendv_epi8(lhs, rhs, rhs_mask))
            }
        }
    };
}

macro_rules! trait_impl_shuffle_between_sse_i16 {
    () => {
        #[inline(always)]
        fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
            unsafe {
                let local_indices = _mm_and_si128(indices.0, _mm_set1_epi16(7));
                let offsets = _mm_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1);
                let base =
                    _mm_mullo_epi16(_mm_slli_epi16::<1>(local_indices), _mm_set1_epi16(0x0101));
                let control = _mm_add_epi8(base, offsets);
                let lhs = _mm_shuffle_epi8(self.0, control);
                let rhs = _mm_shuffle_epi8(rhs.0, control);
                let rhs_mask = _mm_cmpgt_epi16(indices.0, _mm_set1_epi16(7));
                Self(_mm_blendv_epi8(lhs, rhs, rhs_mask))
            }
        }
    };
}

macro_rules! trait_impl_shuffle_between_sse_i32 {
    () => {
        #[inline(always)]
        fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
            unsafe {
                let local_indices = _mm_and_si128(indices.0, _mm_set1_epi32(3));
                let offsets = _mm_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3);
                let base = _mm_mullo_epi32(
                    _mm_slli_epi32::<2>(local_indices),
                    _mm_set1_epi32(0x0101_0101),
                );
                let control = _mm_add_epi8(base, offsets);
                let lhs = _mm_shuffle_epi8(self.0, control);
                let rhs = _mm_shuffle_epi8(rhs.0, control);
                let rhs_mask = _mm_cmpgt_epi32(indices.0, _mm_set1_epi32(3));
                Self(_mm_blendv_epi8(lhs, rhs, rhs_mask))
            }
        }
    };
}

macro_rules! trait_impl_shuffle_sse_i32 {
    () => {
        #[inline(always)]
        fn shuffle(self, indices: Self::IntSimd) -> Self {
            unsafe {
                let local_indices = _mm_and_si128(indices.0, _mm_set1_epi32(3));
                let offsets = _mm_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3);
                let base = _mm_mullo_epi32(
                    _mm_slli_epi32::<2>(local_indices),
                    _mm_set1_epi32(0x0101_0101),
                );
                Self(_mm_shuffle_epi8(self.0, _mm_add_epi8(base, offsets)))
            }
        }
    };
}

macro_rules! trait_impl_shuffle_sse_f32 {
    () => {
        #[inline(always)]
        fn shuffle(self, indices: Self::IntSimd) -> Self {
            unsafe {
                let local_indices = _mm_and_si128(indices.0, _mm_set1_epi32(3));
                let offsets = _mm_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3);
                let base = _mm_mullo_epi32(
                    _mm_slli_epi32::<2>(local_indices),
                    _mm_set1_epi32(0x0101_0101),
                );
                Self(_mm_castsi128_ps(_mm_shuffle_epi8(
                    _mm_castps_si128(self.0),
                    _mm_add_epi8(base, offsets),
                )))
            }
        }

        #[inline(always)]
        fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
            unsafe {
                let local_indices = _mm_and_si128(indices.0, _mm_set1_epi32(3));
                let offsets = _mm_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3);
                let base = _mm_mullo_epi32(
                    _mm_slli_epi32::<2>(local_indices),
                    _mm_set1_epi32(0x0101_0101),
                );
                let control = _mm_add_epi8(base, offsets);
                let lhs = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_castps_si128(self.0), control));
                let rhs = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_castps_si128(rhs.0), control));
                let rhs_mask = _mm_castsi128_ps(_mm_cmpgt_epi32(indices.0, _mm_set1_epi32(3)));
                Self(_mm_blendv_ps(lhs, rhs, rhs_mask))
            }
        }
    };
}

macro_rules! trait_impl_shuffle_sse_i64 {
    () => {
        #[inline(always)]
        fn shuffle(self, indices: Self::IntSimd) -> Self {
            unsafe {
                let local_indices = _mm_and_si128(indices.0, _mm_set1_epi64x(1));
                let lane1_mask = _mm_cmpeq_epi64(local_indices, _mm_set1_epi64x(1));
                let lane0 = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7);
                let lane1 =
                    _mm_setr_epi8(8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15);
                let control = _mm_blendv_epi8(lane0, lane1, lane1_mask);
                Self(_mm_shuffle_epi8(self.0, control))
            }
        }

        #[inline(always)]
        fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
            unsafe {
                let local_indices = _mm_and_si128(indices.0, _mm_set1_epi64x(1));
                let lane1_mask = _mm_cmpeq_epi64(local_indices, _mm_set1_epi64x(1));
                let lane0 = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7);
                let lane1 =
                    _mm_setr_epi8(8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15);
                let control = _mm_blendv_epi8(lane0, lane1, lane1_mask);
                let lhs = _mm_shuffle_epi8(self.0, control);
                let rhs = _mm_shuffle_epi8(rhs.0, control);
                let rhs_mask = _mm_cmpgt_epi64(indices.0, _mm_set1_epi64x(1));
                Self(_mm_blendv_epi8(lhs, rhs, rhs_mask))
            }
        }
    };
}

macro_rules! trait_impl_shuffle_sse_f64 {
    () => {
        #[inline(always)]
        fn shuffle(self, indices: Self::IntSimd) -> Self {
            unsafe {
                let local_indices = _mm_and_si128(indices.0, _mm_set1_epi64x(1));
                let lane1_mask = _mm_cmpeq_epi64(local_indices, _mm_set1_epi64x(1));
                let lane0 = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7);
                let lane1 =
                    _mm_setr_epi8(8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15);
                let control = _mm_blendv_epi8(lane0, lane1, lane1_mask);
                Self(_mm_castsi128_pd(_mm_shuffle_epi8(
                    _mm_castpd_si128(self.0),
                    control,
                )))
            }
        }

        #[inline(always)]
        fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
            unsafe {
                let local_indices = _mm_and_si128(indices.0, _mm_set1_epi64x(1));
                let lane1_mask = _mm_cmpeq_epi64(local_indices, _mm_set1_epi64x(1));
                let lane0 = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7);
                let lane1 =
                    _mm_setr_epi8(8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15);
                let control = _mm_blendv_epi8(lane0, lane1, lane1_mask);
                let lhs = _mm_castsi128_pd(_mm_shuffle_epi8(_mm_castpd_si128(self.0), control));
                let rhs = _mm_castsi128_pd(_mm_shuffle_epi8(_mm_castpd_si128(rhs.0), control));
                let rhs_mask = _mm_castsi128_pd(_mm_cmpgt_epi64(indices.0, _mm_set1_epi64x(1)));
                Self(_mm_blendv_pd(lhs, rhs, rhs_mask))
            }
        }
    };
}

macro_rules! trait_impl_shuffle_avx2_i8 {
    () => {
        #[inline(always)]
        fn shuffle(self, indices: Self::IntSimd) -> Self {
            unsafe {
                let local_indices = _mm256_and_si256(indices.0, _mm256_set1_epi8(15));
                let lo_src = _mm256_permute2x128_si256::<0x00>(self.0, self.0);
                let hi_src = _mm256_permute2x128_si256::<0x11>(self.0, self.0);
                let lo = _mm256_shuffle_epi8(lo_src, local_indices);
                let hi = _mm256_shuffle_epi8(hi_src, local_indices);
                let hi_mask = _mm256_cmpgt_epi8(indices.0, _mm256_set1_epi8(15));
                Self(_mm256_blendv_epi8(lo, hi, hi_mask))
            }
        }

        #[inline(always)]
        fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
            unsafe {
                let local_indices = _mm256_and_si256(indices.0, _mm256_set1_epi8(15));
                let lhs_lo_src = _mm256_permute2x128_si256::<0x00>(self.0, self.0);
                let lhs_hi_src = _mm256_permute2x128_si256::<0x11>(self.0, self.0);
                let rhs_lo_src = _mm256_permute2x128_si256::<0x00>(rhs.0, rhs.0);
                let rhs_hi_src = _mm256_permute2x128_si256::<0x11>(rhs.0, rhs.0);

                let lhs_lo = _mm256_shuffle_epi8(lhs_lo_src, local_indices);
                let lhs_hi = _mm256_shuffle_epi8(lhs_hi_src, local_indices);
                let rhs_lo = _mm256_shuffle_epi8(rhs_lo_src, local_indices);
                let rhs_hi = _mm256_shuffle_epi8(rhs_hi_src, local_indices);

                let gt15 = _mm256_cmpgt_epi8(indices.0, _mm256_set1_epi8(15));
                let gt31 = _mm256_cmpgt_epi8(indices.0, _mm256_set1_epi8(31));
                let gt47 = _mm256_cmpgt_epi8(indices.0, _mm256_set1_epi8(47));
                let lhs_part = _mm256_blendv_epi8(lhs_lo, lhs_hi, gt15);
                let rhs_part = _mm256_blendv_epi8(rhs_lo, rhs_hi, gt47);
                Self(_mm256_blendv_epi8(lhs_part, rhs_part, gt31))
            }
        }
    };
}

macro_rules! trait_impl_shuffle_avx2_i16 {
    () => {
        #[inline(always)]
        fn shuffle(self, indices: Self::IntSimd) -> Self {
            unsafe {
                let local_indices = _mm256_and_si256(indices.0, _mm256_set1_epi16(7));
                let base = _mm256_mullo_epi16(
                    _mm256_slli_epi16::<1>(local_indices),
                    _mm256_set1_epi16(0x0101),
                );
                let offsets = _mm256_setr_epi8(
                    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
                    0, 1, 0, 1, 0, 1,
                );
                let control = _mm256_add_epi8(base, offsets);

                let lo_src = _mm256_permute2x128_si256::<0x00>(self.0, self.0);
                let hi_src = _mm256_permute2x128_si256::<0x11>(self.0, self.0);
                let lo = _mm256_shuffle_epi8(lo_src, control);
                let hi = _mm256_shuffle_epi8(hi_src, control);
                let hi_mask = _mm256_cmpgt_epi16(indices.0, _mm256_set1_epi16(7));
                Self(_mm256_blendv_epi8(lo, hi, hi_mask))
            }
        }
    };
}

macro_rules! trait_impl_shuffle_between_avx2_i16 {
    () => {
        #[inline(always)]
        fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
            unsafe {
                let local_indices = _mm256_and_si256(indices.0, _mm256_set1_epi16(7));
                let base = _mm256_mullo_epi16(
                    _mm256_slli_epi16::<1>(local_indices),
                    _mm256_set1_epi16(0x0101),
                );
                let offsets = _mm256_setr_epi8(
                    0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
                    0, 1, 0, 1, 0, 1,
                );
                let control = _mm256_add_epi8(base, offsets);

                let lhs_lo_src = _mm256_permute2x128_si256::<0x00>(self.0, self.0);
                let lhs_hi_src = _mm256_permute2x128_si256::<0x11>(self.0, self.0);
                let rhs_lo_src = _mm256_permute2x128_si256::<0x00>(rhs.0, rhs.0);
                let rhs_hi_src = _mm256_permute2x128_si256::<0x11>(rhs.0, rhs.0);

                let lhs_lo = _mm256_shuffle_epi8(lhs_lo_src, control);
                let lhs_hi = _mm256_shuffle_epi8(lhs_hi_src, control);
                let rhs_lo = _mm256_shuffle_epi8(rhs_lo_src, control);
                let rhs_hi = _mm256_shuffle_epi8(rhs_hi_src, control);

                let gt7 = _mm256_cmpgt_epi16(indices.0, _mm256_set1_epi16(7));
                let gt15 = _mm256_cmpgt_epi16(indices.0, _mm256_set1_epi16(15));
                let gt23 = _mm256_cmpgt_epi16(indices.0, _mm256_set1_epi16(23));
                let lhs_part = _mm256_blendv_epi8(lhs_lo, lhs_hi, gt7);
                let rhs_part = _mm256_blendv_epi8(rhs_lo, rhs_hi, gt23);
                Self(_mm256_blendv_epi8(lhs_part, rhs_part, gt15))
            }
        }
    };
}

pub(super) use trait_impl_deinterleave_avx2_i8;
pub(super) use trait_impl_deinterleave_avx2_i16;
pub(super) use trait_impl_deinterleave_sse_i8;
pub(super) use trait_impl_deinterleave_sse_i16;
pub(super) use trait_impl_rotate_sse_i8;
pub(super) use trait_impl_rotate_sse_i16;
pub(super) use trait_impl_shuffle_avx2_i8;
pub(super) use trait_impl_shuffle_avx2_i16;
pub(super) use trait_impl_shuffle_between_avx2_i16;
pub(super) use trait_impl_shuffle_between_sse_i16;
pub(super) use trait_impl_shuffle_between_sse_i32;
pub(super) use trait_impl_shuffle_sse_f32;
pub(super) use trait_impl_shuffle_sse_f64;
pub(super) use trait_impl_shuffle_sse_i8;
pub(super) use trait_impl_shuffle_sse_i16;
pub(super) use trait_impl_shuffle_sse_i32;
pub(super) use trait_impl_shuffle_sse_i64;

macro_rules! avx2_i64_shuffle_indices {
    ($indices:expr) => {{
        let doubled = _mm256_slli_epi64::<1>($indices);
        let pairs = _mm256_shuffle_epi32::<0b1010_0000>(doubled);
        _mm256_add_epi32(pairs, _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1))
    }};
}

pub(super) use avx2_i64_shuffle_indices;

macro_rules! avx2_rotate_left_bytes {
    ($v:expr, $offset:expr) => {{
        let swapped = _mm256_permute2x128_si256::<0x01>($v, $v);
        match $offset {
            0 => $v,
            1 => _mm256_alignr_epi8::<1>(swapped, $v),
            2 => _mm256_alignr_epi8::<2>(swapped, $v),
            3 => _mm256_alignr_epi8::<3>(swapped, $v),
            4 => _mm256_alignr_epi8::<4>(swapped, $v),
            5 => _mm256_alignr_epi8::<5>(swapped, $v),
            6 => _mm256_alignr_epi8::<6>(swapped, $v),
            7 => _mm256_alignr_epi8::<7>(swapped, $v),
            8 => _mm256_alignr_epi8::<8>(swapped, $v),
            9 => _mm256_alignr_epi8::<9>(swapped, $v),
            10 => _mm256_alignr_epi8::<10>(swapped, $v),
            11 => _mm256_alignr_epi8::<11>(swapped, $v),
            12 => _mm256_alignr_epi8::<12>(swapped, $v),
            13 => _mm256_alignr_epi8::<13>(swapped, $v),
            14 => _mm256_alignr_epi8::<14>(swapped, $v),
            15 => _mm256_alignr_epi8::<15>(swapped, $v),
            16 => swapped,
            17 => _mm256_alignr_epi8::<1>($v, swapped),
            18 => _mm256_alignr_epi8::<2>($v, swapped),
            19 => _mm256_alignr_epi8::<3>($v, swapped),
            20 => _mm256_alignr_epi8::<4>($v, swapped),
            21 => _mm256_alignr_epi8::<5>($v, swapped),
            22 => _mm256_alignr_epi8::<6>($v, swapped),
            23 => _mm256_alignr_epi8::<7>($v, swapped),
            24 => _mm256_alignr_epi8::<8>($v, swapped),
            25 => _mm256_alignr_epi8::<9>($v, swapped),
            26 => _mm256_alignr_epi8::<10>($v, swapped),
            27 => _mm256_alignr_epi8::<11>($v, swapped),
            28 => _mm256_alignr_epi8::<12>($v, swapped),
            29 => _mm256_alignr_epi8::<13>($v, swapped),
            30 => _mm256_alignr_epi8::<14>($v, swapped),
            31 => _mm256_alignr_epi8::<15>($v, swapped),
            _ => unreachable!(),
        }
    }};
}

macro_rules! trait_impl_rotate_avx2_i8 {
    () => {
        #[inline(always)]
        fn rotate_left<const OFFSET: usize>(self) -> Self {
            assert!(OFFSET < Self::LANES);
            unsafe { Self(avx2_rotate_left_bytes!(self.0, OFFSET)) }
        }

        #[inline(always)]
        fn rotate_right<const OFFSET: usize>(self) -> Self {
            assert!(OFFSET < Self::LANES);
            unsafe {
                Self(avx2_rotate_left_bytes!(
                    self.0,
                    (Self::LANES - OFFSET) % Self::LANES
                ))
            }
        }
    };
}

macro_rules! trait_impl_rotate_avx2_i16 {
    () => {
        #[inline(always)]
        fn rotate_left<const OFFSET: usize>(self) -> Self {
            assert!(OFFSET < Self::LANES);
            unsafe { Self(avx2_rotate_left_bytes!(self.0, OFFSET * 2)) }
        }

        #[inline(always)]
        fn rotate_right<const OFFSET: usize>(self) -> Self {
            assert!(OFFSET < Self::LANES);
            unsafe {
                Self(avx2_rotate_left_bytes!(
                    self.0,
                    ((Self::LANES - OFFSET) % Self::LANES) * 2
                ))
            }
        }
    };
}

pub(super) use avx2_rotate_left_bytes;
pub(super) use trait_impl_rotate_avx2_i8;
pub(super) use trait_impl_rotate_avx2_i16;

macro_rules! call_for_rotate_left {
    ($fn: ident, $offset:expr, 4) => {
        $fn(
            const { (($offset + 3) % Self::LANES) as _ },
            const { (($offset + 2) % Self::LANES) as _ },
            const { (($offset + 1) % Self::LANES) as _ },
            const { (($offset + 0) % Self::LANES) as _ },
        )
    };
    ($fn: ident, $offset:expr, 8) => {
        $fn(
            const { (($offset + 7) % Self::LANES) as _ },
            const { (($offset + 6) % Self::LANES) as _ },
            const { (($offset + 5) % Self::LANES) as _ },
            const { (($offset + 4) % Self::LANES) as _ },
            const { (($offset + 3) % Self::LANES) as _ },
            const { (($offset + 2) % Self::LANES) as _ },
            const { (($offset + 1) % Self::LANES) as _ },
            const { (($offset + 0) % Self::LANES) as _ },
        )
    };
    ($fn: ident, $offset:expr, 16) => {
        $fn(
            const { (($offset + 15) % Self::LANES) as _ },
            const { (($offset + 14) % Self::LANES) as _ },
            const { (($offset + 13) % Self::LANES) as _ },
            const { (($offset + 12) % Self::LANES) as _ },
            const { (($offset + 11) % Self::LANES) as _ },
            const { (($offset + 10) % Self::LANES) as _ },
            const { (($offset + 9) % Self::LANES) as _ },
            const { (($offset + 8) % Self::LANES) as _ },
            const { (($offset + 7) % Self::LANES) as _ },
            const { (($offset + 6) % Self::LANES) as _ },
            const { (($offset + 5) % Self::LANES) as _ },
            const { (($offset + 4) % Self::LANES) as _ },
            const { (($offset + 3) % Self::LANES) as _ },
            const { (($offset + 2) % Self::LANES) as _ },
            const { (($offset + 1) % Self::LANES) as _ },
            const { (($offset + 0) % Self::LANES) as _ },
        )
    };
    ($fn: ident, $offset:expr, 32) => {
        $fn(
            const { (($offset + 31) % Self::LANES) as _ },
            const { (($offset + 30) % Self::LANES) as _ },
            const { (($offset + 29) % Self::LANES) as _ },
            const { (($offset + 28) % Self::LANES) as _ },
            const { (($offset + 27) % Self::LANES) as _ },
            const { (($offset + 26) % Self::LANES) as _ },
            const { (($offset + 25) % Self::LANES) as _ },
            const { (($offset + 24) % Self::LANES) as _ },
            const { (($offset + 23) % Self::LANES) as _ },
            const { (($offset + 22) % Self::LANES) as _ },
            const { (($offset + 21) % Self::LANES) as _ },
            const { (($offset + 20) % Self::LANES) as _ },
            const { (($offset + 19) % Self::LANES) as _ },
            const { (($offset + 18) % Self::LANES) as _ },
            const { (($offset + 17) % Self::LANES) as _ },
            const { (($offset + 16) % Self::LANES) as _ },
            const { (($offset + 15) % Self::LANES) as _ },
            const { (($offset + 14) % Self::LANES) as _ },
            const { (($offset + 13) % Self::LANES) as _ },
            const { (($offset + 12) % Self::LANES) as _ },
            const { (($offset + 11) % Self::LANES) as _ },
            const { (($offset + 10) % Self::LANES) as _ },
            const { (($offset + 9) % Self::LANES) as _ },
            const { (($offset + 8) % Self::LANES) as _ },
            const { (($offset + 7) % Self::LANES) as _ },
            const { (($offset + 6) % Self::LANES) as _ },
            const { (($offset + 5) % Self::LANES) as _ },
            const { (($offset + 4) % Self::LANES) as _ },
            const { (($offset + 3) % Self::LANES) as _ },
            const { (($offset + 2) % Self::LANES) as _ },
            const { (($offset + 1) % Self::LANES) as _ },
            const { (($offset + 0) % Self::LANES) as _ },
        )
    };
    ($fn: ident, $offset:expr, 64) => {
        $fn(
            const { (($offset + 63) % Self::LANES) as _ },
            const { (($offset + 62) % Self::LANES) as _ },
            const { (($offset + 61) % Self::LANES) as _ },
            const { (($offset + 60) % Self::LANES) as _ },
            const { (($offset + 59) % Self::LANES) as _ },
            const { (($offset + 58) % Self::LANES) as _ },
            const { (($offset + 57) % Self::LANES) as _ },
            const { (($offset + 56) % Self::LANES) as _ },
            const { (($offset + 55) % Self::LANES) as _ },
            const { (($offset + 54) % Self::LANES) as _ },
            const { (($offset + 53) % Self::LANES) as _ },
            const { (($offset + 52) % Self::LANES) as _ },
            const { (($offset + 51) % Self::LANES) as _ },
            const { (($offset + 50) % Self::LANES) as _ },
            const { (($offset + 49) % Self::LANES) as _ },
            const { (($offset + 48) % Self::LANES) as _ },
            const { (($offset + 47) % Self::LANES) as _ },
            const { (($offset + 46) % Self::LANES) as _ },
            const { (($offset + 45) % Self::LANES) as _ },
            const { (($offset + 44) % Self::LANES) as _ },
            const { (($offset + 43) % Self::LANES) as _ },
            const { (($offset + 42) % Self::LANES) as _ },
            const { (($offset + 41) % Self::LANES) as _ },
            const { (($offset + 40) % Self::LANES) as _ },
            const { (($offset + 39) % Self::LANES) as _ },
            const { (($offset + 38) % Self::LANES) as _ },
            const { (($offset + 37) % Self::LANES) as _ },
            const { (($offset + 36) % Self::LANES) as _ },
            const { (($offset + 35) % Self::LANES) as _ },
            const { (($offset + 34) % Self::LANES) as _ },
            const { (($offset + 33) % Self::LANES) as _ },
            const { (($offset + 32) % Self::LANES) as _ },
            const { (($offset + 31) % Self::LANES) as _ },
            const { (($offset + 30) % Self::LANES) as _ },
            const { (($offset + 29) % Self::LANES) as _ },
            const { (($offset + 28) % Self::LANES) as _ },
            const { (($offset + 27) % Self::LANES) as _ },
            const { (($offset + 26) % Self::LANES) as _ },
            const { (($offset + 25) % Self::LANES) as _ },
            const { (($offset + 24) % Self::LANES) as _ },
            const { (($offset + 23) % Self::LANES) as _ },
            const { (($offset + 22) % Self::LANES) as _ },
            const { (($offset + 21) % Self::LANES) as _ },
            const { (($offset + 20) % Self::LANES) as _ },
            const { (($offset + 19) % Self::LANES) as _ },
            const { (($offset + 18) % Self::LANES) as _ },
            const { (($offset + 17) % Self::LANES) as _ },
            const { (($offset + 16) % Self::LANES) as _ },
            const { (($offset + 15) % Self::LANES) as _ },
            const { (($offset + 14) % Self::LANES) as _ },
            const { (($offset + 13) % Self::LANES) as _ },
            const { (($offset + 12) % Self::LANES) as _ },
            const { (($offset + 11) % Self::LANES) as _ },
            const { (($offset + 10) % Self::LANES) as _ },
            const { (($offset + 9) % Self::LANES) as _ },
            const { (($offset + 8) % Self::LANES) as _ },
            const { (($offset + 7) % Self::LANES) as _ },
            const { (($offset + 6) % Self::LANES) as _ },
            const { (($offset + 5) % Self::LANES) as _ },
            const { (($offset + 4) % Self::LANES) as _ },
            const { (($offset + 3) % Self::LANES) as _ },
            const { (($offset + 2) % Self::LANES) as _ },
            const { (($offset + 1) % Self::LANES) as _ },
            const { (($offset + 0) % Self::LANES) as _ },
        )
    };
}
macro_rules! call_for_rotate_right {
    ($fn: ident, $offset:expr, 4) => {
        call_for_rotate_left!($fn, Self::LANES.wrapping_sub($offset), 4)
    };
    ($fn: ident, $offset:expr, 8) => {
        call_for_rotate_left!($fn, Self::LANES.wrapping_sub($offset), 8)
    };
    ($fn: ident, $offset:expr, 16) => {
        call_for_rotate_left!($fn, Self::LANES.wrapping_sub($offset), 16)
    };
    ($fn: ident, $offset:expr, 32) => {
        call_for_rotate_left!($fn, Self::LANES.wrapping_sub($offset), 32)
    };
    ($fn: ident, $offset:expr, 64) => {
        call_for_rotate_left!($fn, Self::LANES.wrapping_sub($offset), 64)
    };
}
pub(super) use call_for_rotate_left;
pub(super) use call_for_rotate_right;
