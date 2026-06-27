#[macro_use]
mod common;
use common::*;
use gsimd::prelude::*;
#[test]
pub fn and() {
    dispatch_test!(simd[int], [a, b], a & b);
}
#[test]
pub fn or() {
    dispatch_test!(simd[int], [a, b], a | b);
}
#[test]
pub fn not() {
    dispatch_test!(simd[int], [a], !a);
}
#[test]
pub fn xor() {
    dispatch_test!(simd[int], [a, b], a ^ b);
}
#[test]
pub fn not_then_and() {
    dispatch_test!(simd[int], [a, b], a.not_then_and(b));
}
#[test]
pub fn exclusive_neither() {
    dispatch_test!(simd[int], [a, b], a.exclusive_neither(b));
}
#[test]
pub fn bitselect() {
    dispatch_test!(simd[int], [m, a, b], m.bitselect(a, b));
}

#[test]
pub fn mulhi() {
    dispatch_test!(simd_same[int], [a, b], a.mulhi(b));
}

#[test]
pub fn mask_and() {
    dispatch_test!(mask_simd[int], [m, a, b, t], a.mask_and(m, b, t));
}
#[test]
pub fn mask_or() {
    dispatch_test!(mask_simd[int], [m, a, b, t], a.mask_or(m, b, t));
}
#[test]
pub fn mask_xor() {
    dispatch_test!(mask_simd[int], [m, a, b, t], a.mask_xor(m, b, t));
}
#[test]
pub fn mask_not() {
    dispatch_test!(mask_simd[int], [m, a, t], a.mask_not(m, t));
}
#[test]
pub fn mask_not_then_and() {
    dispatch_test!(mask_simd[int], [m, a, b, t], a.mask_not_then_and(m, b, t));
}

#[test]
pub fn maskz_and() {
    dispatch_test!(mask_simd[int], [m, a, b], a.maskz_and(m, b));
}
#[test]
pub fn maskz_or() {
    dispatch_test!(mask_simd[int], [m, a, b], a.maskz_or(m, b));
}
#[test]
pub fn maskz_xor() {
    dispatch_test!(mask_simd[int], [m, a, b], a.maskz_xor(m, b));
}
#[test]
pub fn maskz_not() {
    dispatch_test!(mask_simd[int], [m, a], a.maskz_not(m));
}
#[test]
pub fn maskz_not_then_and() {
    dispatch_test!(mask_simd[int], [m, a, b], a.maskz_not_then_and(m, b));
}

const fn simd_bits<T: CommonSimdTrait>() -> u32 {
    (std::mem::size_of::<T::Scalar>() * 8) as u32
}

#[test]
pub fn shl() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for val in 0..simd_bits::<$Simd>() {
                for [simd] in rand_simd_generator::<$Simd, 1>() {
                    let shifts = <$Simd>::splat(val as <$Simd as CommonSimdTrait>::Scalar);
                    let got = simd << shifts;
                    let expected = to_gsimd!($Simd, simd) << to_gsimd!($Simd, shifts);
                    assert_iter_same(got, expected, (simd, val));
                }
            }
        };
    }
    dispatch_for!(int, MACRO);
}
#[test]
pub fn shr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for val in 0..simd_bits::<$Simd>() {
                for [simd] in rand_simd_generator::<$Simd, 1>() {
                    let shifts = <$Simd>::splat(val as <$Simd as CommonSimdTrait>::Scalar);
                    let got = simd >> shifts;
                    let expected = to_gsimd!($Simd, simd) >> to_gsimd!($Simd, shifts);
                    assert_iter_same(got, expected, (simd, val));
                }
            }
        };
    }
    dispatch_for!(int, MACRO);
}
#[test]
pub fn shl_same() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for val in 0..simd_bits::<$Simd>() {
                for [simd] in rand_simd_generator::<$Simd, 1>() {
                    let got = simd.shl_same(val as usize);
                    let expected = to_gsimd!($Simd, simd).shl_same(val as usize);
                    assert_iter_same(got, expected, (simd, val));
                }
            }
        };
    }
    dispatch_for!(int, MACRO);
}
#[test]
pub fn shr_same() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for val in 0..simd_bits::<$Simd>() {
                for [simd] in rand_simd_generator::<$Simd, 1>() {
                    let got = simd.shr_same(val as usize);
                    let expected = to_gsimd!($Simd, simd).shr_same(val as usize);
                    assert_iter_same(got, expected, (simd, val));
                }
            }
        };
    }
    dispatch_for!(int, MACRO);
}

#[test]
pub fn mask_shl() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for val in 0..simd_bits::<$Simd>() {
                for [simd, alter] in rand_simd_generator::<$Simd, 2>() {
                    let shifts = <$Simd>::splat(val as <$Simd as CommonSimdTrait>::Scalar);
                    let mask = rand_mask();
                    let got = simd.mask_shl(mask, shifts, alter);
                    let expected = to_gsimd!($Simd, simd).mask_shl(
                        to_gmask!($Simd, mask),
                        to_gsimd!($Simd, shifts),
                        to_gsimd!($Simd, alter),
                    );
                    assert_iter_same(got, expected, (simd, val));
                }
            }
        };
    }
    dispatch_for!(int, MACRO);
}
#[test]
pub fn mask_shr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for val in 0..simd_bits::<$Simd>() {
                for [simd, alter] in rand_simd_generator::<$Simd, 2>() {
                    let shifts = <$Simd>::splat(val as <$Simd as CommonSimdTrait>::Scalar);
                    let mask = rand_mask();
                    let got = simd.mask_shr(mask, shifts, alter);
                    let expected = to_gsimd!($Simd, simd).mask_shr(
                        to_gmask!($Simd, mask),
                        to_gsimd!($Simd, shifts),
                        to_gsimd!($Simd, alter),
                    );
                    assert_iter_same(got, expected, (simd, val));
                }
            }
        };
    }
    dispatch_for!(int, MACRO);
}
#[test]
pub fn maskz_shl() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for val in 0..simd_bits::<$Simd>() {
                for [simd] in rand_simd_generator::<$Simd, 1>() {
                    let shifts = <$Simd>::splat(val as <$Simd as CommonSimdTrait>::Scalar);
                    let mask = rand_mask();
                    let got = simd.maskz_shl(mask, shifts);
                    let expected = to_gsimd!($Simd, simd)
                        .maskz_shl(to_gmask!($Simd, mask), to_gsimd!($Simd, shifts));
                    assert_iter_same(got, expected, (simd, val));
                }
            }
        };
    }
    dispatch_for!(int, MACRO);
}
#[test]
pub fn maskz_shr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for val in 0..simd_bits::<$Simd>() {
                for [simd] in rand_simd_generator::<$Simd, 1>() {
                    let shifts = <$Simd>::splat(val as <$Simd as CommonSimdTrait>::Scalar);
                    let mask = rand_mask();
                    let got = simd.maskz_shr(mask, shifts);
                    let expected = to_gsimd!($Simd, simd)
                        .maskz_shr(to_gmask!($Simd, mask), to_gsimd!($Simd, shifts));
                    assert_iter_same(got, expected, (simd, val));
                }
            }
        };
    }
    dispatch_for!(int, MACRO);
}

#[test]
pub fn rol() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for val in 0..simd_bits::<$Simd>() {
                for [simd] in rand_simd_generator::<$Simd, 1>() {
                    let shifts = <$Simd>::splat(val as <$Simd as CommonSimdTrait>::Scalar);
                    let got = simd.rol(shifts);
                    let expected = to_gsimd!($Simd, simd).rol(to_gsimd!($Simd, shifts));
                    assert_iter_same(got, expected, (simd, val));
                }
            }
        };
    }
    dispatch_for!(int, MACRO);
}
#[test]
pub fn ror() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for val in 0..simd_bits::<$Simd>() {
                for [simd] in rand_simd_generator::<$Simd, 1>() {
                    let shifts = <$Simd>::splat(val as <$Simd as CommonSimdTrait>::Scalar);
                    let got = simd.ror(shifts);
                    let expected = to_gsimd!($Simd, simd).ror(to_gsimd!($Simd, shifts));
                    assert_iter_same(got, expected, (simd, val));
                }
            }
        };
    }
    dispatch_for!(int, MACRO);
}

#[test]
pub fn popcount() {
    dispatch_test!(simd[int], [a], a.popcount());
}
#[test]
pub fn mask_popcount() {
    dispatch_test!(mask_simd[int], [m, a, t], a.mask_popcount(m, t));
}
#[test]
pub fn maskz_popcount() {
    dispatch_test!(mask_simd[int], [m, a], a.maskz_popcount(m));
}

#[test]
pub fn clz() {
    dispatch_test!(simd[int], [a], a.clz());
}
#[test]
pub fn mask_clz() {
    dispatch_test!(mask_simd[int], [m, a, t], a.mask_clz(m, t));
}
#[test]
pub fn maskz_clz() {
    dispatch_test!(mask_simd[int], [m, a], a.maskz_clz(m));
}

#[test]
pub fn ctz() {
    dispatch_test!(simd[int], [a], a.ctz());
}
#[test]
pub fn mask_ctz() {
    dispatch_test!(mask_simd[int], [m, a, t], a.mask_ctz(m, t));
}
#[test]
pub fn maskz_ctz() {
    dispatch_test!(mask_simd[int], [m, a], a.maskz_ctz(m));
}
#[test]
pub fn bitreverse() {
    dispatch_test!(simd[int], [a], a.bitreverse());
}
#[test]
pub fn mask_bitreverse() {
    dispatch_test!(mask_simd[int], [m, a, t], a.mask_bitreverse(m, t));
}
#[test]
pub fn maskz_bitreverse() {
    dispatch_test!(mask_simd[int], [m, a], a.maskz_bitreverse(m));
}

#[test]
pub fn avg_floor() {
    dispatch_test!(simd_same[int], [a, b], a.avg_floor(b));
}
#[test]
pub fn avg_ceil() {
    dispatch_test!(simd_same[int], [a, b], a.avg_ceil(b));
}
#[test]
pub fn abs_diff() {
    dispatch_test!(simd_same[int], [a, b], a.abs_diff(b));
}

#[test]
pub fn rol_same() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for val in 0..simd_bits::<$Simd>() {
                for [simd] in rand_simd_generator::<$Simd, 1>() {
                    let got = simd.rol_same(val as usize);
                    let expected = to_gsimd!($Simd, simd).rol_same(val as usize);
                    assert_iter_same(got, expected, (simd, val));
                }
            }
        };
    }
    dispatch_for!(int, MACRO);
}
#[test]
pub fn ror_same() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for val in 0..simd_bits::<$Simd>() {
                for [simd] in rand_simd_generator::<$Simd, 1>() {
                    let got = simd.ror_same(val as usize);
                    let expected = to_gsimd!($Simd, simd).ror_same(val as usize);
                    assert_iter_same(got, expected, (simd, val));
                }
            }
        };
    }
    dispatch_for!(int, MACRO);
}

#[test]
pub fn extract_most_effective_bits() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let got = simd.extract_most_effective_bits();
                let expected = to_gsimd!($Simd, simd).extract_most_effective_bits();
                assert_one_same(got, expected, (simd));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[cfg(target_arch = "x86_64")]
mod shift_const {
    use super::common::*;
    use gsimd::prelude::*;

    use gsimd::x86_64::{I32ShiftConstSimdTrait, U32ShiftConstSimdTrait};

    macro_rules! test_one {
        ($Simd:ty, $cfunc:ident, $nfunc:ident, [$($COUNT:literal),*]) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                $({
                    let got = simd.$cfunc::<$COUNT>();
                    let expected = to_gsimd!($Simd, simd).$nfunc($COUNT as usize);
                    assert_iter_same(got, expected, (simd, $COUNT as u32));
                })*
            }
        };
    }

    macro_rules! test_all {
        ($ty:ty, [$($c:literal),*]) => {
            test_one!($ty, shl_same_const, shl_same, [$($c),*]);
            test_one!($ty, shr_same_const, shr_same, [$($c),*]);
            test_one!($ty, rol_same_const, rol_same, [$($c),*]);
            test_one!($ty, ror_same_const, ror_same, [$($c),*]);
        };
    }

    macro_rules! test_all_no_shr {
        ($ty:ty, [$($c:literal),*]) => {
            test_one!($ty, shl_same_const, shl_same, [$($c),*]);
            test_one!($ty, rol_same_const, rol_same, [$($c),*]);
            test_one!($ty, ror_same_const, ror_same, [$($c),*]);
        };
    }

    #[test]
    pub fn sse_shift_const() {
        if !std::is_x86_feature_detected!("sse4.1") {
            return;
        }
        use gsimd::x86_64::sse::*;
        test_all!(
            Uint16x8,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        test_all!(
            Int16x8,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        test_all!(
            Uint32x4,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31
            ]
        );
        test_all!(
            Int32x4,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31
            ]
        );
        test_all!(
            Uint64x2,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
                44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
            ]
        );
        test_all_no_shr!(
            Int64x2,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
                44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
            ]
        );
    }

    #[test]
    pub fn avx2_shift_const() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        use gsimd::x86_64::avx2::*;
        test_all!(
            Uint16x16,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        test_all!(
            Int16x16,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        test_all!(
            Uint32x8,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31
            ]
        );
        test_all!(
            Int32x8,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31
            ]
        );
        test_all!(
            Uint64x4,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
                44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
            ]
        );
        test_all_no_shr!(
            Int64x4,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
                44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
            ]
        );
    }

    macro_rules! has_avx512 {
        () => {
            std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512dq")
                && std::is_x86_feature_detected!("avx512vl")
        };
    }

    #[test]
    pub fn avx512_256_shift_const() {
        if !has_avx512!() {
            return;
        }
        use gsimd::x86_64::avx512::*;
        test_all!(
            Uint16x16,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        test_all!(
            Int16x16,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        test_all!(
            Uint32x8,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31
            ]
        );
        test_all!(
            Int32x8,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31
            ]
        );
        test_all!(
            Uint64x4,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
                44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
            ]
        );
        test_all_no_shr!(
            Int64x4,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
                44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
            ]
        );
    }

    #[test]
    pub fn avx512_512_shift_const() {
        if !has_avx512!() {
            return;
        }
        use gsimd::x86_64::avx512::*;
        test_all!(
            Uint16x32,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        test_all!(
            Int16x32,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        test_all!(
            Uint32x16,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31
            ]
        );
        test_all!(
            Int32x16,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31
            ]
        );
    }

    #[test]
    pub fn avx512_512_shift_const_u64x8() {
        if !has_avx512!() {
            return;
        }
        use gsimd::x86_64::avx512::*;
        test_all!(
            Uint64x8,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
                44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
            ]
        );
    }

    #[test]
    pub fn avx512_512_shift_const_i64x8() {
        if !has_avx512!() {
            return;
        }
        use gsimd::x86_64::avx512::*;
        test_all_no_shr!(
            Int64x8,
            [
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
                44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
            ]
        );
    }
}
