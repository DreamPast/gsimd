#[macro_use]
mod common;
use common::*;
use gsimd::{generic::GenericSimd, prelude::*};
#[test]
fn shuffle() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let simd = <$Simd>::iota();
            for _ in 0..repeats() {
                let [indices] = rand_nonnegative_simd(<$Simd>::LANES as _);
                assert_iter_same(
                    simd.shuffle(indices),
                    to_gsimd!($Simd, simd)
                        .shuffle(to_gsimd!(<$Simd as CommonSimdTrait>::IntSimd, indices)),
                    (simd, indices),
                )
            }
        };
    }
    dispatch_for!(all, MACRO);
}
#[test]
fn shuffle_between() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let simd1 = <$Simd>::iota();
            let simd2 = <$Simd>::iota() + <$Simd>::splat(<$Simd>::LANES as _);
            for _ in 0..repeats() {
                let [indices] = rand_nonnegative_simd((<$Simd>::LANES * 2) as _);
                assert_iter_same(
                    simd1.shuffle_between(indices, simd2),
                    to_gsimd!($Simd, simd1).shuffle_between(
                        to_gsimd!(<$Simd as CommonSimdTrait>::IntSimd, indices),
                        to_gsimd!($Simd, simd2),
                    ),
                    (simd1, simd2, indices),
                )
            }
        };
    }
    dispatch_for!(all, MACRO);
}

mod rotate {
    use super::{CheckTrait, CommonSimdTrait, assert_iter_same, rand_simd};
    pub struct IntergerMarker<const N: usize>;
    pub trait RotateTestTrait<T: CommonSimdTrait>
    where
        rand::distr::StandardUniform: rand::distr::Distribution<T::Scalar>,
        T::Scalar: CheckTrait,
    {
        type GSimd: CommonSimdTrait<Scalar = T::Scalar>;
        fn to_gsimd(simd: T) -> Self::GSimd {
            Self::GSimd::from_slice_other_zero(simd.as_slice())
        }
        fn rotate_left();
        fn rotate_right();
    }
    macro_rules! expand_rotate_test {
        ($N: literal, $( $n: literal ),+) => {
            impl<T: CommonSimdTrait> RotateTestTrait<T> for IntergerMarker<$N>
            where
                rand::distr::StandardUniform: rand::distr::Distribution<T::Scalar>,
                T::Scalar: CheckTrait,
            {
                type GSimd = gsimd::generic::GenericSimd<<T as CommonSimdTrait>::Scalar, $N>;
                fn rotate_left() {
                    let [simd] = rand_simd::<T, _>();
                    $(assert_iter_same(
                        simd.rotate_left::<$n>(),
                        Self::to_gsimd(simd).rotate_left::<$n>(),
                        (simd, $n),
                    );)+
                }
                fn rotate_right() {
                    let [simd] = rand_simd::<T, _>();
                    $(assert_iter_same(
                        simd.rotate_right::<$n>(),
                        Self::to_gsimd(simd).rotate_right::<$n>(),
                        (simd, $n),
                    );)+
                }
            }
        };
    }
    expand_rotate_test!(1, 0);
    expand_rotate_test!(2, 0, 1);
    expand_rotate_test!(4, 0, 1, 2, 3);
    expand_rotate_test!(8, 0, 1, 2, 3, 4, 5, 6, 7);
    expand_rotate_test!(16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    expand_rotate_test!(
        32, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
        24, 25, 26, 27, 28, 29, 30, 31
    );
    expand_rotate_test!(
        64, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
        24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
        47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
    );
}

#[test]
fn rotate_left() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            <rotate::IntergerMarker<{ <$Simd>::LANES }> as rotate::RotateTestTrait<$Simd>>::rotate_left()
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn rotate_right() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            <rotate::IntergerMarker<{ <$Simd>::LANES }> as rotate::RotateTestTrait<$Simd>>::rotate_right()
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn reverse() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let simd = <$Simd>::iota();
            assert_iter_same(simd.reverse(), to_gsimd!($Simd, simd).reverse(), simd);
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn interleave() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let simd1 = <$Simd>::iota();
            let simd2 = <$Simd>::iota() + <$Simd>::splat(<$Simd>::LANES as _);

            let (got0, got1) = simd1.interleave(simd2);
            let (exp0, exp1) = to_gsimd!($Simd, simd1).interleave(to_gsimd!($Simd, simd2));

            assert_iter_same(got0, exp0, (simd1, simd2, "0"));
            assert_iter_same(got1, exp1, (simd1, simd2, "1"));
        };
    }
    dispatch_for!(all, MACRO);
}
#[test]
fn deinterleave() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let simd1 = <$Simd>::iota();
            let simd2 = <$Simd>::iota() + <$Simd>::splat(<$Simd>::LANES as _);

            let (got0, got1) = simd1.deinterleave(simd2);
            let (exp0, exp1) = to_gsimd!($Simd, simd1).deinterleave(to_gsimd!($Simd, simd2));

            assert_iter_same(got0, exp0, (simd1, simd2, "0"));
            assert_iter_same(got1, exp1, (simd1, simd2, "1"));
        };
    }
    dispatch_for!(all, MACRO);
}

macro_rules! compare_widen {
    ($scalar:ty, $lanes:literal, [$($value:expr),+ $(,)?]) => {{
        type Native = gsimd::Simd<$scalar, $lanes>;
        type Generic = GenericSimd<$scalar, $lanes>;

        const VALUES: &[$scalar] = &[$($value),+];
        let native = Native::from_fn(|i| VALUES[i % VALUES.len()]);
        let generic = Generic::from_array(native.to_array());
        assert_iter_close(native.widen_lower(), generic.widen_lower(), (stringify!($scalar), $lanes, "widen_lower"));
        assert_iter_close(native.widen_higher(), generic.widen_higher(), (stringify!($scalar), $lanes, "widen_higher"));
        assert_iter_close(native.widen_mul_lower(native), generic.widen_mul_lower(generic), (stringify!($scalar), $lanes, "widen_mul_lower"));
        assert_iter_close(native.widen_mul_higher(native), generic.widen_mul_higher(generic), (stringify!($scalar), $lanes, "widen_mul_higher"));
        assert_iter_close(native.pairwise_widen_mul_add(native), generic.pairwise_widen_mul_add(generic), (stringify!($scalar), $lanes, "pairwise_widen_mul_add"));
        assert_one_close(native.dot_widen(native), generic.dot_widen(generic), (stringify!($scalar), $lanes, "dot_widen"));

        for [native, rhs] in rand_simd_generator::<Native, 2>() {
            let generic = Generic::from_array(native.to_array());
            let generic_rhs = Generic::from_array(rhs.to_array());
            assert_iter_close(native.widen_lower(), generic.widen_lower(), (native, "widen_lower"));
            assert_iter_close(native.widen_higher(), generic.widen_higher(), (native, "widen_higher"));
            assert_iter_close(native.widen_mul_lower(rhs), generic.widen_mul_lower(generic_rhs), (native, rhs, "widen_mul_lower"));
            assert_iter_close(native.widen_mul_higher(rhs), generic.widen_mul_higher(generic_rhs), (native, rhs, "widen_mul_higher"));
            assert_iter_close(
                native.widen_mul_add_lower(rhs, native.widen_lower()),
                generic.widen_mul_add_lower(generic_rhs, generic.widen_lower()),
                (native, rhs, "widen_mul_add_lower"),
            );
            assert_iter_close(
                native.widen_mul_add_higher(rhs, native.widen_higher()),
                generic.widen_mul_add_higher(generic_rhs, generic.widen_higher()),
                (native, rhs, "widen_mul_add_higher"),
            );
            assert_iter_close(
                native.pairwise_widen_mul_add(rhs),
                generic.pairwise_widen_mul_add(generic_rhs),
                (native, rhs, "pairwise_widen_mul_add"),
            );
            assert_one_close(native.dot_widen(rhs), generic.dot_widen(generic_rhs), (native, rhs, "dot_widen"));
        }
    }};
}

macro_rules! compare_widen_lanes {
    ($scalar:ty, [$($value:expr),+ $(,)?]) => {{
        compare_widen!($scalar, 2, [$($value),+]);
        compare_widen!($scalar, 4, [$($value),+]);
        compare_widen!($scalar, 8, [$($value),+]);
        compare_widen!($scalar, 16, [$($value),+]);
        compare_widen!($scalar, 32, [$($value),+]);
        compare_widen!($scalar, 64, [$($value),+]);
    }};
}

macro_rules! compare_narrow {
    ($scalar:ty, $lanes:literal, [$($value:expr),+ $(,)?]) => {{
        type Native = gsimd::Simd<$scalar, $lanes>;
        type Generic = GenericSimd<$scalar, $lanes>;

        const VALUES: &[$scalar] = &[$($value),+];
        let lo = Native::from_fn(|i| VALUES[i % VALUES.len()]);
        let hi = Native::from_fn(|i| VALUES[(i + $lanes) % VALUES.len()]);
        let generic_lo = Generic::from_array(lo.to_array());
        let generic_hi = Generic::from_array(hi.to_array());
        assert_iter_close(
            lo.narrow_combine(hi),
            generic_lo.narrow_combine(generic_hi),
            (stringify!($scalar), $lanes, "narrow_combine_boundaries"),
        );
        assert_iter_close(
            lo.saturating_narrow_combine(hi),
            generic_lo.saturating_narrow_combine(generic_hi),
            (stringify!($scalar), $lanes, "saturating_narrow_combine_boundaries"),
        );

        for [lo, hi] in rand_simd_generator::<Native, 2>() {
            let generic_lo = Generic::from_array(lo.to_array());
            let generic_hi = Generic::from_array(hi.to_array());
            assert_iter_close(lo.narrow_combine(hi), generic_lo.narrow_combine(generic_hi), (lo, hi, "narrow_combine"));
            assert_iter_close(
                lo.saturating_narrow_combine(hi),
                generic_lo.saturating_narrow_combine(generic_hi),
                (lo, hi, "saturating_narrow_combine"),
            );
        }
    }};
}

macro_rules! compare_narrow_lanes {
    ($scalar:ty, [$($value:expr),+ $(,)?]) => {{
        compare_narrow!($scalar, 1, [$($value),+]);
        compare_narrow!($scalar, 2, [$($value),+]);
        compare_narrow!($scalar, 4, [$($value),+]);
        compare_narrow!($scalar, 8, [$($value),+]);
        compare_narrow!($scalar, 16, [$($value),+]);
        compare_narrow!($scalar, 32, [$($value),+]);
    }};
}

#[test]
fn widen_i8() {
    compare_widen_lanes!(i8, [i8::MIN, i8::MIN + 1, -1, 0, 1, i8::MAX - 1, i8::MAX]);
}

#[test]
fn widen_i16() {
    compare_widen_lanes!(
        i16,
        [i16::MIN, i16::MIN + 1, -1, 0, 1, i16::MAX - 1, i16::MAX]
    );
}

#[test]
fn widen_i32() {
    compare_widen_lanes!(
        i32,
        [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX]
    );
}

#[test]
fn widen_u8() {
    compare_widen_lanes!(u8, [0, 1, u8::MAX - 1, u8::MAX]);
}

#[test]
fn widen_u16() {
    compare_widen_lanes!(u16, [0, 1, u16::MAX - 1, u16::MAX]);
}

#[test]
fn widen_u32() {
    compare_widen_lanes!(u32, [0, 1, u32::MAX - 1, u32::MAX]);
}

#[test]
fn widen_float() {
    compare_widen_lanes!(
        f32,
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ]
    );
}

#[test]
fn narrow_signed_integer() {
    compare_narrow_lanes!(
        i16,
        [
            i16::MIN,
            i8::MIN as i16 - 1,
            i8::MIN as i16,
            i8::MIN as i16 + 1,
            -1,
            0,
            1,
            i8::MAX as i16 - 1,
            i8::MAX as i16,
            i8::MAX as i16 + 1,
            i16::MAX,
        ]
    );
    compare_narrow_lanes!(
        i32,
        [
            i32::MIN,
            i16::MIN as i32 - 1,
            i16::MIN as i32,
            i16::MIN as i32 + 1,
            -1,
            0,
            1,
            i16::MAX as i32 - 1,
            i16::MAX as i32,
            i16::MAX as i32 + 1,
            i32::MAX,
        ]
    );
    compare_narrow_lanes!(
        i64,
        [
            i64::MIN,
            i32::MIN as i64 - 1,
            i32::MIN as i64,
            i32::MIN as i64 + 1,
            -1,
            0,
            1,
            i32::MAX as i64 - 1,
            i32::MAX as i64,
            i32::MAX as i64 + 1,
            i64::MAX,
        ]
    );
}

#[test]
fn narrow_unsigned_integer() {
    compare_narrow_lanes!(
        u16,
        [
            0,
            1,
            u8::MAX as u16 - 1,
            u8::MAX as u16,
            u8::MAX as u16 + 1,
            u16::MAX
        ]
    );
    compare_narrow_lanes!(
        u32,
        [
            0,
            1,
            u16::MAX as u32 - 1,
            u16::MAX as u32,
            u16::MAX as u32 + 1,
            u32::MAX
        ]
    );
    compare_narrow_lanes!(
        u64,
        [
            0,
            1,
            u32::MAX as u64 - 1,
            u32::MAX as u64,
            u32::MAX as u64 + 1,
            u64::MAX
        ]
    );
}

#[test]
fn narrow_float() {
    compare_narrow_lanes!(
        f64,
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::MIN_POSITIVE as f64,
            -(f32::MIN_POSITIVE as f64),
            f32::MAX as f64,
            -(f32::MAX as f64),
            (f32::MAX as f64) * 2.0,
            -((f32::MAX as f64) * 2.0),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ]
    );
}

fn safe_i32(x: f32) -> i32 {
    let x = x as f64;
    if x >= i32::MIN as f64 && x < (i32::MAX as f64 + 1.0) {
        x as i32
    } else {
        0
    }
}

fn safe_i64(x: f64) -> i64 {
    if x >= i64::MIN as f64 && x < (i64::MAX as f64 + 1.0) {
        x as i64
    } else {
        0
    }
}

macro_rules! test_round_int_f32 {
    ($T:ty) => {{
        let values = [
            -3.7,
            -2.5,
            -1.5,
            -0.5,
            0.5,
            1.5,
            2.5,
            3.7,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            i32::MIN as f32,
            2147483520.0,
            2147483648.0,
        ];
        let simd = <$T>::from_fn(|i| values[i % values.len()]);

        let check = |got: <$T as CommonSimdTrait>::IntSimd, round: fn(f32) -> f32| {
            let expected = (0..<$T>::LANES).map(|i| safe_i32(round(simd[i])));
            assert_iter_same(got, expected, simd);
        };
        check(simd.trunc_int(), f32::trunc);
        check(simd.ceil_int(), f32::ceil);
        check(simd.floor_int(), f32::floor);
        check(simd.round_away_int(), f32::round);
        check(
            simd.round_even_int(),
            <f32 as gsimd::traits::FloatTrait>::round_even,
        );

        let fast_values = [-3.7, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.7];
        let fast_simd = <$T>::from_fn(|i| fast_values[i % fast_values.len()]);
        let check_fast = |got: <$T as CommonSimdTrait>::IntSimd, round: fn(f32) -> f32| {
            let expected = (0..<$T>::LANES).map(|i| round(fast_simd[i]) as i32);
            assert_iter_same(got, expected, fast_simd);
        };
        check_fast(fast_simd.fast_trunc_int(), f32::trunc);
        check_fast(fast_simd.fast_ceil_int(), f32::ceil);
        check_fast(fast_simd.fast_floor_int(), f32::floor);
        check_fast(fast_simd.fast_round_away_int(), f32::round);
        check_fast(
            fast_simd.fast_round_even_int(),
            <f32 as gsimd::traits::FloatTrait>::round_even,
        );
    }};
}

macro_rules! test_round_int_f64 {
    ($T:ty) => {{
        let values = [
            -3.7,
            -2.5,
            -1.5,
            -0.5,
            0.5,
            1.5,
            2.5,
            3.7,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            i64::MIN as f64,
            9223372036854774784.0,
            9223372036854775808.0,
        ];
        let simd = <$T>::from_fn(|i| values[i % values.len()]);

        let check = |got: <$T as CommonSimdTrait>::IntSimd, round: fn(f64) -> f64| {
            let expected = (0..<$T>::LANES).map(|i| safe_i64(round(simd[i])));
            assert_iter_same(got, expected, simd);
        };
        check(simd.trunc_int(), f64::trunc);
        check(simd.ceil_int(), f64::ceil);
        check(simd.floor_int(), f64::floor);
        check(simd.round_away_int(), f64::round);
        check(
            simd.round_even_int(),
            <f64 as gsimd::traits::FloatTrait>::round_even,
        );

        let fast_values = [-3.7, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.7];
        let fast_simd = <$T>::from_fn(|i| fast_values[i % fast_values.len()]);
        let check_fast = |got: <$T as CommonSimdTrait>::IntSimd, round: fn(f64) -> f64| {
            let expected = (0..<$T>::LANES).map(|i| round(fast_simd[i]) as i64);
            assert_iter_same(got, expected, fast_simd);
        };
        check_fast(fast_simd.fast_trunc_int(), f64::trunc);
        check_fast(fast_simd.fast_ceil_int(), f64::ceil);
        check_fast(fast_simd.fast_floor_int(), f64::floor);
        check_fast(fast_simd.fast_round_away_int(), f64::round);
        check_fast(
            fast_simd.fast_round_even_int(),
            <f64 as gsimd::traits::FloatTrait>::round_even,
        );
    }};
}

#[test]
pub fn round_int() {
    dispatch_for!(f32, test_round_int_f32);
    dispatch_for!(f64, test_round_int_f64);
}
