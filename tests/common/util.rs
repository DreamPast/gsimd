use core::mem::{MaybeUninit, transmute_copy};
use gsimd::{
    IntSimdTrait, IntTrait, MaskTrait, NumTrait,
    traits::{CommonSimdTrait, FloatTrait},
};
use rand::random;
use std::{borrow::Borrow, fmt::Debug, ops::Rem, sync::OnceLock};

mod check {
    use gsimd::traits::FloatTrait;

    pub fn nan_eq<T: FloatTrait>(a: T, b: T) -> bool {
        let a_isnan = a != a;
        let b_isnan = b != b;
        if a_isnan != b_isnan {
            false
        } else if a_isnan {
            true
        } else {
            false
        }
    }
    pub trait CheckTrait: Copy {
        fn is_close(a: Self, b: Self) -> bool;
        fn is_same(a: Self, b: Self) -> bool;
        fn special_values() -> &'static [Self];
    }

    impl CheckTrait for f32 {
        fn is_close(a: f32, b: f32) -> bool {
            const EPSILON: f32 = 1e-6;
            nan_eq(a, b) || {
                if !a.is_finite() || !b.is_finite() || (a == 0.0 && b == 0.0) {
                    return a.bits_eq(b);
                }
                let (a_abs, b_abs) = (a.abs(), b.abs());
                (a - b).abs() <= EPSILON * a_abs.max(b_abs).max(1.0)
            }
        }
        fn is_same(a: f32, b: f32) -> bool {
            nan_eq(a, b) || a.bits_eq(b)
        }
        fn special_values() -> &'static [Self] {
            &[
                0.0,
                -0.0,
                1.0,
                -1.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
            ]
        }
    }
    impl CheckTrait for f64 {
        fn is_close(a: f64, b: f64) -> bool {
            use gsimd::traits::FloatTrait;
            const EPSILON: f64 = 1e-12;
            nan_eq(a, b) || {
                if !a.is_finite() || !b.is_finite() || (a == 0.0 && b == 0.0) {
                    return a.bits_eq(b);
                }
                let (a_abs, b_abs) = (a.abs(), b.abs());
                (a - b).abs() <= EPSILON * a_abs.max(b_abs).max(1.0)
            }
        }
        fn is_same(a: f64, b: f64) -> bool {
            nan_eq(a, b) || a.bits_eq(b)
        }
        fn special_values() -> &'static [Self] {
            &[
                0.0,
                -0.0,
                1.0,
                -1.0,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ]
        }
    }

    macro_rules! impl_int {
        ($T:ty) => {
            impl CheckTrait for $T {
                fn is_close(a: $T, b: $T) -> bool {
                    a == b
                }
                fn is_same(a: $T, b: $T) -> bool {
                    a == b
                }
                fn special_values() -> &'static [Self] {
                    &[
                        0 as $T,
                        1 as $T,
                        const { (0 as $T).wrapping_sub(1) },
                        <$T>::MAX,
                        const { <$T>::MIN.wrapping_add(1) },
                        <$T>::MIN,
                    ]
                }
            }
        };
        ($($T:ty),*) => {
            $(impl_int!($T);)*
        };
    }
    impl_int!(i8, i16, i32, i64, u8, u16, u32, u64, isize, usize);
    impl CheckTrait for bool {
        fn is_close(a: bool, b: bool) -> bool {
            a == b
        }
        fn is_same(a: bool, b: bool) -> bool {
            a == b
        }
        fn special_values() -> &'static [Self] {
            &[false, true]
        }
    }
}
pub use check::{CheckTrait, nan_eq};

#[inline(always)]
pub fn panic_one<T1: Debug, T2: Debug>(got: T1, expected: T2, op_hint: impl Debug) -> ! {
    panic!(
        "assertion failed: got {:?}, expected {:?} (operation={:?})",
        got, expected, op_hint
    );
}

#[inline(always)]
pub fn assert_one<T: Debug + Copy>(
    got: T,
    expected: T,
    check_func: impl Fn(T, T) -> bool,
    op_hint: impl Debug,
) {
    if !check_func(got, expected) {
        panic_one(got, expected, op_hint);
    }
}
#[inline(always)]
pub fn assert_one_close<T: Debug + CheckTrait>(got: T, expected: T, op_hint: impl Debug) {
    assert_one(got, expected, T::is_close, op_hint);
}
#[inline(always)]
pub fn assert_one_same<T: Debug + CheckTrait>(got: T, expected: T, op_hint: impl Debug) {
    assert_one(got, expected, T::is_same, op_hint);
}

#[inline(always)]
pub fn assert_iter<T: Debug + Copy>(
    got: impl IntoIterator<Item: Borrow<T>>,
    expected: impl IntoIterator<Item: Borrow<T>>,
    check_func: impl Fn(&T, &T) -> bool,
    op_hint: impl Debug,
) {
    let mut idx: usize = 0;
    let mut lhs = got.into_iter();
    let mut rhs = expected.into_iter();
    while let Some(lv) = lhs.next() {
        if let Some(rv) = rhs.next() {
            if !check_func(lv.borrow(), rv.borrow()) {
                panic!(
                    "assertion failed: got {:?}, expected {:?} (index={}, operation={:?})",
                    lv.borrow(),
                    rv.borrow(),
                    idx,
                    op_hint
                );
            }
        } else {
            panic!(
                "assertion failed: expected elements are fewer than got (index={}, operation={:?})",
                idx, op_hint
            )
        }
        idx += 1;
    }
    if let Some(_) = rhs.next() {
        panic!(
            "assertion failed: got has fewer elements than expected (index={}, operation={:?})",
            idx, op_hint
        )
    }
}
#[inline(always)]
pub fn assert_iter_close<T: Debug + CheckTrait>(
    got: impl IntoIterator<Item: Borrow<T>>,
    expected: impl IntoIterator<Item: Borrow<T>>,
    op_hint: impl Debug,
) {
    assert_iter(got, expected, |a, b| T::is_close(*a, *b), op_hint);
}
#[inline(always)]
pub fn assert_iter_same<T: Debug + CheckTrait>(
    got: impl IntoIterator<Item: Borrow<T>>,
    expected: impl IntoIterator<Item: Borrow<T>>,
    op_hint: impl Debug,
) {
    assert_iter(got, expected, |a, b| T::is_same(*a, *b), op_hint);
}

#[inline(always)]
pub fn rand_simd_one<T: CommonSimdTrait>() -> T
where
    rand::distr::StandardUniform: rand::distr::Distribution<T::Scalar>,
{
    T::from_fn(|_| random())
}
#[inline(always)]
pub fn rand_simd<T: CommonSimdTrait, const N: usize>() -> [T; N]
where
    rand::distr::StandardUniform: rand::distr::Distribution<T::Scalar>,
{
    core::array::from_fn(|_| rand_simd_one())
}
#[inline(always)]
pub fn rand_mask<T: MaskTrait>() -> T {
    T::from_fn(|_| random())
}
#[inline(always)]
pub fn rand_nonnegative_simd<T: IntSimdTrait, const N: usize>(
    max_value: <T::UintSimd as CommonSimdTrait>::Scalar,
) -> [T; N]
where
    rand::distr::StandardUniform:
        rand::distr::Distribution<<T::UintSimd as CommonSimdTrait>::Scalar>,
    <T::UintSimd as CommonSimdTrait>::Scalar:
        Rem<Output = <T::UintSimd as CommonSimdTrait>::Scalar> + IntTrait,
{
    core::array::from_fn(|_| {
        T::from_fn(|_| unsafe {
            transmute_copy(&(random::<<T::UintSimd as CommonSimdTrait>::Scalar>() % max_value))
        })
    })
}

pub fn rand_scalar_generator<T, const ARGS: usize>() -> impl Iterator<Item = [T; ARGS]>
where
    rand::distr::StandardUniform: rand::distr::Distribution<T>,
    T: CheckTrait + 'static,
{
    struct SpecialValuesIterator<T, const ARGS: usize>
    where
        rand::distr::StandardUniform: rand::distr::Distribution<T>,
        T: CheckTrait + 'static,
    {
        arr: [T; ARGS],
        idx: [usize; ARGS],
    }
    impl<T, const ARGS: usize> Iterator for SpecialValuesIterator<T, ARGS>
    where
        rand::distr::StandardUniform: rand::distr::Distribution<T>,
        T: CheckTrait + 'static,
    {
        type Item = [T; ARGS];
        fn next(&mut self) -> Option<Self::Item> {
            let slice = <T as CheckTrait>::special_values();
            self.idx[0] += 1;
            for i in 0.. {
                if self.idx[i] >= slice.len() {
                    self.idx[i] = 0;
                    self.arr[i] = slice[self.idx[i]];
                    if i + 1 < ARGS {
                        self.idx[i + 1] += 1;
                    } else {
                        return None;
                    }
                } else {
                    self.arr[i] = slice[self.idx[i]];
                    break;
                }
            }
            Some(self.arr)
        }
    }

    let slice = <T as CheckTrait>::special_values();
    SpecialValuesIterator::<T, ARGS> {
        arr: [slice[0]; ARGS],
        idx: [0; ARGS],
    }
    .chain(std::iter::repeat_with(|| core::array::from_fn(|_| random())).take(repeats()))
}
pub fn rand_simd_generator<T: CommonSimdTrait, const ARGS: usize>()
-> impl Iterator<Item = [T; ARGS]>
where
    rand::distr::StandardUniform: rand::distr::Distribution<T::Scalar>,
    T::Scalar: CheckTrait + 'static,
{
    struct SpecialValuesIterator<T: CommonSimdTrait, const ARGS: usize>
    where
        rand::distr::StandardUniform: rand::distr::Distribution<T::Scalar>,
        T::Scalar: CheckTrait + 'static,
    {
        arr: [T; ARGS],
        idx: [usize; ARGS],
    }
    impl<T: CommonSimdTrait, const ARGS: usize> Iterator for SpecialValuesIterator<T, ARGS>
    where
        rand::distr::StandardUniform: rand::distr::Distribution<T::Scalar>,
        T::Scalar: CheckTrait,
    {
        type Item = [T; ARGS];
        fn next(&mut self) -> Option<Self::Item> {
            let slice = <T::Scalar as CheckTrait>::special_values();
            self.idx[0] += 1;
            for i in 0.. {
                if self.idx[i] >= slice.len() {
                    self.idx[i] = 0;
                    self.arr[i] = T::splat(slice[self.idx[i]]);
                    if i + 1 < ARGS {
                        self.idx[i + 1] += 1;
                    } else {
                        return None;
                    }
                } else {
                    self.arr[i] = T::splat(slice[self.idx[i]]);
                    break;
                }
            }
            Some(self.arr)
        }
    }

    let slice = <T::Scalar as CheckTrait>::special_values();
    SpecialValuesIterator::<T, ARGS> {
        arr: [T::splat(slice[0]); ARGS],
        idx: [0; ARGS],
    }
    .chain(std::iter::repeat_with(rand_simd::<T, ARGS>).take(repeats()))
}
pub fn rand_mask_generator<T: MaskTrait>() -> impl Iterator<Item = T> {
    [
        T::splat_true(),
        T::splat_false(),
        T::from_slice_other_zero(&[true]),
        T::from_slice_other(&[false], true),
    ]
    .into_iter()
    .chain(std::iter::repeat_with(rand_mask::<T>).take(repeats()))
}

#[cfg(debug_assertions)]
const DEFAULT_REPEATS: usize = 1_000;
#[cfg(not(debug_assertions))]
const DEFAULT_REPEATS: usize = 100_000;

pub fn repeats() -> usize {
    static REPEATS: OnceLock<usize> = OnceLock::new();

    *REPEATS.get_or_init(|| {
        let val = std::env::var("REPEATS")
            .map(|value| {
                value.parse::<usize>().unwrap_or_else(|error| {
                    panic!("failed to parse REPEATS={value:?} as usize: {error}")
                })
            })
            .unwrap_or(DEFAULT_REPEATS);
        print!("[repeats: {val}]");
        val
    })
}
