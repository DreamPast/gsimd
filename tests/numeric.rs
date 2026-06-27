#[macro_use]
mod common;
use common::*;
use gsimd::prelude::*;

#[test]
pub fn add() {
    dispatch_test!(simd, [a, b], a + b);
}
#[test]
pub fn sub() {
    dispatch_test!(simd, [a, b], a - b);
}
#[test]
pub fn mul() {
    dispatch_test!(simd, [a, b], a * b);
}
#[test]
pub fn mul_add() {
    dispatch_test!(simd, [a, b, c], a.mul_add(b, c));
}
#[test]
pub fn mul_sub() {
    dispatch_test!(simd, [a, b, c], a.mul_sub(b, c));
}
#[test]
pub fn neg_mul_add() {
    dispatch_test!(simd, [a, b, c], a.neg_mul_add(b, c));
}
#[test]
pub fn neg_mul_sub() {
    dispatch_test!(simd, [a, b, c], a.neg_mul_sub(b, c));
}

#[test]
pub fn mask_add() {
    dispatch_test!(mask_simd, [m, a, b, t], a.mask_add(m, b, t));
}
#[test]
pub fn mask_sub() {
    dispatch_test!(mask_simd, [m, a, b, t], a.mask_sub(m, b, t));
}
#[test]
pub fn mask_mul() {
    dispatch_test!(mask_simd, [m, a, b, t], a.mask_mul(m, b, t));
}
#[test]
pub fn mask_mul_add() {
    dispatch_test!(mask_simd, [m, a, b, t], a.mask_mul_add(m, b, t));
}
#[test]
pub fn mask_mul_sub() {
    dispatch_test!(mask_simd, [m, a, b, t], a.mask_mul_sub(m, b, t));
}
#[test]
pub fn mask_neg_mul_add() {
    dispatch_test!(mask_simd, [m, a, b, t], a.mask_neg_mul_add(m, b, t));
}
#[test]
pub fn mask_neg_mul_sub() {
    dispatch_test!(mask_simd, [m, a, b, t], a.mask_neg_mul_sub(m, b, t));
}

#[test]
pub fn maskz_add() {
    dispatch_test!(mask_simd, [m, a, b], a.maskz_add(m, b));
}
#[test]
pub fn maskz_sub() {
    dispatch_test!(mask_simd, [m, a, b], a.maskz_sub(m, b));
}
#[test]
pub fn maskz_mul() {
    dispatch_test!(mask_simd, [m, a, b], a.maskz_mul(m, b));
}
#[test]
pub fn maskz_mul_add() {
    dispatch_test!(mask_simd, [m, a, b, c], a.maskz_mul_add(m, b, c));
}
#[test]
pub fn maskz_mul_sub() {
    dispatch_test!(mask_simd, [m, a, b, c], a.maskz_mul_sub(m, b, c));
}
#[test]
pub fn maskz_neg_mul_add() {
    dispatch_test!(mask_simd, [m, a, b, c], a.maskz_neg_mul_add(m, b, c));
}
#[test]
pub fn maskz_neg_mul_sub() {
    dispatch_test!(mask_simd, [m, a, b, c], a.maskz_neg_mul_sub(m, b, c));
}

#[test]
pub fn abs() {
    dispatch_test!(simd_same, [a], a.abs());
}
#[test]
pub fn neg() {
    dispatch_test!(simd_same, [a], -a);
}
#[test]
pub fn copysign() {
    dispatch_test!(simd_same, [a, b], a.copysign(b));
}
#[test]
pub fn mask_abs() {
    dispatch_test!(mask_simd_same, [m, a, t], a.mask_abs(m, t));
}
#[test]
pub fn maskz_abs() {
    dispatch_test!(mask_simd_same, [m, a], a.maskz_abs(m));
}

#[test]
pub fn div() {
    dispatch_test!(simd[float], [a, b], a / b);
}
#[test]
pub fn mask_div() {
    dispatch_test!(mask_simd[float], [m, a, b, t], a.mask_div(m, b, t));
}
#[test]
pub fn maskz_div() {
    dispatch_test!(mask_simd[float], [m, a, b], a.maskz_div(m, b));
}

#[test]
pub fn sqrt() {
    dispatch_test!(simd[float], [a], a.sqrt());
}

trait EstimatedEq {
    fn estimated_eq(got: Self, expected: Self) -> bool;
}
impl EstimatedEq for f32 {
    #[inline(always)]
    fn estimated_eq(got: Self, expected: Self) -> bool {
        if !got.is_finite() || !expected.is_finite() {
            (got.is_nan() && expected.is_nan()) || got == expected
        } else {
            let abs_err = (got - expected).abs();
            let scale = expected.abs().max(1e-3);
            abs_err <= 1e-3 * scale
        }
    }
}
impl EstimatedEq for f64 {
    #[inline(always)]
    fn estimated_eq(got: Self, expected: Self) -> bool {
        if !got.is_finite() || !expected.is_finite() {
            (got.is_nan() && expected.is_nan()) || got == expected
        } else {
            let abs_err = (got - expected).abs();
            let scale = expected.abs().max(1e-3);
            abs_err <= 1e-3 * scale
        }
    }
}

#[test]
pub fn estimated_recip() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for _ in 0..repeats() {
                let [simd] = rand_simd::<$Simd, _>();
                let got = simd.estimated_recip();
                let expected = to_gsimd!($Simd, simd).estimated_recip();
                assert_iter(
                    got,
                    expected,
                    |g, r| {
                        <<$Simd as CommonSimdTrait>::Scalar as EstimatedEq>::estimated_eq(*g, *r)
                    },
                    simd,
                );
            }
        };
    }
    dispatch_for!(float, MACRO);
}

#[test]
pub fn estimated_rsqrt() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for _ in 0..repeats() {
                let [simd] = rand_simd::<$Simd, _>();
                let got = simd.estimated_rsqrt();
                let expected = to_gsimd!($Simd, simd).estimated_rsqrt();
                assert_iter(
                    got,
                    expected,
                    |g, r| {
                        <<$Simd as CommonSimdTrait>::Scalar as EstimatedEq>::estimated_eq(*g, *r)
                    },
                    simd,
                );
            }
        };
    }
    dispatch_for!(float, MACRO);
}

#[test]
pub fn saturating_add() {
    dispatch_test!(simd[int], [a, b], a.saturating_add(b));
}
#[test]
pub fn saturating_sub() {
    dispatch_test!(simd[int], [a, b], a.saturating_sub(b));
}
#[test]
pub fn saturating_abs() {
    dispatch_test!(simd[int], [a], a.saturating_abs());
}
#[test]
pub fn saturating_neg() {
    dispatch_test!(simd[int], [a], a.saturating_neg());
}

#[test]
pub fn mask_saturating_add() {
    dispatch_test!(mask_simd[int], [m, a, b, t], a.mask_saturating_add(m, b, t));
}
#[test]
pub fn mask_saturating_sub() {
    dispatch_test!(mask_simd[int], [m, a, b, t], a.mask_saturating_sub(m, b, t));
}
#[test]
pub fn mask_saturating_abs() {
    dispatch_test!(mask_simd[int], [m, a, b], a.mask_saturating_abs(m, b));
}
#[test]
pub fn mask_saturating_neg() {
    dispatch_test!(mask_simd[int], [m, a, b], a.mask_saturating_neg(m, b));
}

#[test]
pub fn maskz_saturating_add() {
    dispatch_test!(mask_simd[int], [m, a, b], a.maskz_saturating_add(m, b));
}
#[test]
pub fn maskz_saturating_sub() {
    dispatch_test!(mask_simd[int], [m, a, b], a.maskz_saturating_sub(m, b));
}
#[test]
pub fn maskz_saturating_abs() {
    dispatch_test!(mask_simd[int], [m, a], a.maskz_saturating_abs(m));
}
#[test]
pub fn maskz_saturating_neg() {
    dispatch_test!(mask_simd[int], [m, a], a.maskz_saturating_neg(m));
}

#[test]
pub fn reduce_add() {
    dispatch_test!(simd_reduce, [a], a.reduce_add());
}
#[test]
pub fn reduce_mul() {
    dispatch_test!(simd_reduce, [a], a.reduce_mul());
}
#[test]
pub fn reduce_min() {
    dispatch_test!(simd_reduce, [a], a.reduce_min());
}
#[test]
pub fn reduce_max() {
    dispatch_test!(simd_reduce, [a], a.reduce_max());
}

#[test]
pub fn reduce_and() {
    dispatch_test!(simd_reduce[int], [a], a.reduce_and());
}
#[test]
pub fn reduce_or() {
    dispatch_test!(simd_reduce[int], [a], a.reduce_or());
}
#[test]
pub fn reduce_xor() {
    dispatch_test!(simd_reduce[int], [a], a.reduce_xor());
}

#[test]
pub fn reduce() {
    dispatch_test!(simd_reduce, [a], a.reduce(|x, _y| x));
}

#[test]
pub fn reduce_reverse() {
    dispatch_test!(simd_reduce, [a], a.reduce_reverse(|x, _y| x));
}

#[test]
pub fn fold_left() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let got = simd.fold_left(simd.first(), |acc, _x| acc);
                let expected =
                    to_gsimd!($Simd, simd).fold_left(to_gsimd!($Simd, simd).first(), |acc, _x| acc);
                assert_one_close(got, expected, simd);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
pub fn fold_right() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let got = simd.fold_right(simd.first(), |_x, acc| acc);
                let expected = to_gsimd!($Simd, simd)
                    .fold_right(to_gsimd!($Simd, simd).first(), |_x, acc| acc);
                assert_one_close(got, expected, simd);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
pub fn trunc() {
    dispatch_test!(simd[float], [a], a.trunc());
}
#[test]
pub fn ceil() {
    dispatch_test!(simd[float], [a], a.ceil());
}
#[test]
pub fn floor() {
    dispatch_test!(simd[float], [a], a.floor());
}
#[test]
pub fn round_away() {
    dispatch_test!(simd[float], [a], a.round_away());
}
#[test]
pub fn round_even() {
    dispatch_test!(simd[float], [a], a.round_even());
}
