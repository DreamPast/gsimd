#[macro_use]
mod common;
use common::*;
use gsimd::{MaskTrait, prelude::*};

fn pack_bits(bits: &[bool]) -> u64 {
    bits.iter().enumerate().fold(
        0u64,
        |acc, (i, &bit)| {
            if bit { acc | (1u64 << i) } else { acc }
        },
    )
}

#[test]
fn splat() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            assert_iter_same(
                <Mask>::splat(true),
                [true; <Mask>::LANES],
                std::any::type_name::<Mask>(),
            );
            assert_iter_same(
                <Mask>::splat(false),
                [false; <Mask>::LANES],
                std::any::type_name::<Mask>(),
            );
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn splat_true_false() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            assert_iter_same(
                <Mask>::splat_true(),
                [true; <Mask>::LANES],
                std::any::type_name::<Mask>(),
            );
            assert_iter_same(
                <Mask>::splat_false(),
                [false; <Mask>::LANES],
                std::any::type_name::<Mask>(),
            );
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn all_any_none() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for mask in rand_mask_generator::<Mask>() {
                let arr = mask.to_array();
                assert_eq!(mask.all(), arr.iter().all(|&x| x), "{arr:?}");
                assert_eq!(mask.any(), arr.iter().any(|&x| x), "{arr:?}");
                assert_eq!(mask.none(), arr.iter().all(|&x| !x), "{arr:?}");
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn from_array_to_array() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for mask in rand_mask_generator::<Mask>() {
                let arr = mask.to_array();
                assert_iter_same(arr, mask, mask);
                let rebuilt = <Mask>::from_array(arr);
                assert_iter_same(rebuilt, mask, mask);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn test_get_and_set() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for mask in rand_mask_generator::<Mask>() {
                let arr = mask.to_array();
                for i in 0..<Mask>::LANES {
                    assert_one_same(mask.test(i), arr[i], (mask, i));
                }

                let mut mutated = mask;
                for i in 0..<Mask>::LANES {
                    mutated.set(i, !arr[i]);
                }
                let mut expected = arr;
                for x in expected.iter_mut() {
                    *x = !*x;
                }
                assert_iter_same(mutated, expected, mask);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn first_last_count() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for mask in rand_mask_generator::<Mask>() {
                let arr = mask.to_array();
                assert_eq!(mask.first_set(), arr.iter().position(|&x| x), "{arr:?}");
                assert_eq!(mask.last_set(), arr.iter().rposition(|&x| x), "{arr:?}");
                assert_eq!(mask.count(), arr.iter().filter(|&&x| x).count(), "{arr:?}");
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn reverse() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for mask in rand_mask_generator::<Mask>() {
                let mut expected = mask.to_array();
                expected.reverse();
                assert_iter_same(mask.reverse(), expected, mask);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn and() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for (a, b) in core::iter::repeat_with(|| (rand_mask::<Mask>(), rand_mask::<Mask>()))
                .take(repeats())
            {
                let expected = a.into_iter().zip(b.into_iter()).map(|(x, y)| x & y);
                assert_iter_same(a & b, expected, (a, b));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn or() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for (a, b) in core::iter::repeat_with(|| (rand_mask::<Mask>(), rand_mask::<Mask>()))
                .take(repeats())
            {
                let expected = a.into_iter().zip(b.into_iter()).map(|(x, y)| x | y);
                assert_iter_same(a | b, expected, (a, b));
            }
        };
    }
    dispatch_for!(all, MACRO);
}
#[test]
fn xor() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for (a, b) in core::iter::repeat_with(|| (rand_mask::<Mask>(), rand_mask::<Mask>()))
                .take(repeats())
            {
                let expected = a.into_iter().zip(b.into_iter()).map(|(x, y)| x ^ y);
                assert_iter_same(a ^ b, expected, (a, b));
            }
        };
    }
    dispatch_for!(all, MACRO);
}
#[test]
fn not() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for mask in rand_mask_generator::<Mask>() {
                let expected = mask.into_iter().map(|x| !x);
                assert_iter_same(!mask, expected, mask);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn from_or_to_u64() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for mask in rand_mask_generator::<Mask>() {
                let arr = mask.to_array();
                let packed = pack_bits(&arr);
                assert_eq!(mask.to_u64(), packed, "{arr:?}");
                assert_eq!(<Mask>::from_u64(packed), mask, "{arr:?}");

                let with_extra_bits = if <Mask>::LANES >= 64 {
                    packed
                } else {
                    packed | (!0u64 << <Mask>::LANES)
                };
                assert_eq!(
                    <Mask>::from_u64(with_extra_bits).to_u64(),
                    packed,
                    "{arr:?}"
                );
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn from_fn() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            let mask = <Mask>::from_fn(|i| i % 2 == 0);
            let expected = <Mask>::from_array(core::array::from_fn(|i| i % 2 == 0)).to_array();
            assert_iter_same(mask, expected, std::any::type_name::<Mask>());
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn try_from_iter() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for n in 0..=<Mask>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(rand::random).take(n).collect();
                let result = <Mask>::try_from_iter(vec.iter());
                if n < <Mask>::LANES {
                    assert!(result.is_none(), "{n}");
                } else {
                    assert_iter_same(result.unwrap(), &vec, (&vec, n));
                }
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn from_iter_other() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for n in 0..=<Mask>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(rand::random).take(n).collect();
                let val = rand::random();
                let result = <Mask>::from_iter_other(vec.iter(), val);
                let check_iter = vec
                    .iter()
                    .chain(std::iter::repeat(&val))
                    .take(<Mask>::LANES);
                assert_iter_same(result, check_iter, (&vec, val, n));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn from_iter_other_zero() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for n in 0..=<Mask>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(rand::random).take(n).collect();
                let result = <Mask>::from_iter_other_zero(vec.iter());
                let check_iter = vec
                    .iter()
                    .chain(std::iter::repeat(&false))
                    .take(<Mask>::LANES);
                assert_iter_same(result, check_iter, (&vec, n));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn try_from_slice() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for n in 0..=<Mask>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(rand::random).take(n).collect();
                let result = <Mask>::try_from_slice(vec.as_slice());
                if n < <Mask>::LANES {
                    assert!(result.is_none(), "{n}");
                } else {
                    assert_iter_same(result.unwrap(), &vec, (&vec, n));
                }
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn try_to_slice() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for n in 0..=<Mask>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(rand::random).take(n).collect();
                let mut ovec: Vec<_> = std::iter::repeat_with(rand::random).take(n).collect();
                let original = ovec.clone();
                let mask = <Mask>::from_iter_other_zero(vec.iter());
                let result = mask.try_to_slice(ovec.as_mut_slice());
                if n < <Mask>::LANES {
                    assert!(result.is_none(), "{n}");
                    assert_iter_same::<bool>(&ovec, &original, (&vec, &original, n));
                } else {
                    assert_iter_same::<bool>(&ovec, &vec, (&vec, n));
                }
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn from_slice_other() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for n in 0..=<Mask>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(rand::random).take(n).collect();
                let val = rand::random();
                let result = <Mask>::from_slice_other(vec.as_slice(), val);
                let check_iter = vec
                    .iter()
                    .chain(std::iter::repeat(&val))
                    .take(<Mask>::LANES);
                assert_iter_same(result, check_iter, (&vec, val, n));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn from_slice_other_zero() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for n in 0..=<Mask>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(rand::random).take(n).collect();
                let result = <Mask>::from_slice_other_zero(vec.as_slice());
                let check_iter = vec
                    .iter()
                    .chain(std::iter::repeat(&false))
                    .take(<Mask>::LANES);
                assert_iter_same(result, check_iter, (&vec, n));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn into_iter() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            type Mask = <$Simd as CommonSimdTrait>::Mask;
            for mask in rand_mask_generator::<Mask>() {
                assert_iter_same(mask, mask.to_array(), mask);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
pub fn lt() {
    dispatch_test!(simd, [a, b], a.simd_lt(b));
}
#[test]
pub fn le() {
    dispatch_test!(simd, [a, b], a.simd_le(b));
}
#[test]
pub fn gt() {
    dispatch_test!(simd, [a, b], a.simd_gt(b));
}
#[test]
pub fn ge() {
    dispatch_test!(simd, [a, b], a.simd_ge(b));
}
#[test]
pub fn eq() {
    dispatch_test!(simd, [a, b], a.simd_eq(b));
}
#[test]
pub fn ne() {
    dispatch_test!(simd, [a, b], a.simd_ne(b));
}

#[test]
pub fn lt_all() {
    dispatch_test!(simd_reduce, [a, b], a.lt_all(b));
}
#[test]
pub fn le_all() {
    dispatch_test!(simd_reduce, [a, b], a.le_all(b));
}
#[test]
pub fn gt_all() {
    dispatch_test!(simd_reduce, [a, b], a.gt_all(b));
}
#[test]
pub fn ge_all() {
    dispatch_test!(simd_reduce, [a, b], a.ge_all(b));
}
#[test]
pub fn eq_all() {
    dispatch_test!(simd_reduce, [a, b], a.eq_all(b));
}
#[test]
pub fn ne_all() {
    dispatch_test!(simd_reduce, [a, b], a.ne_all(b));
}

#[test]
pub fn lt_any() {
    dispatch_test!(simd_reduce, [a, b], a.lt_any(b));
}
#[test]
pub fn le_any() {
    dispatch_test!(simd_reduce, [a, b], a.le_any(b));
}
#[test]
pub fn gt_any() {
    dispatch_test!(simd_reduce, [a, b], a.gt_any(b));
}
#[test]
pub fn ge_any() {
    dispatch_test!(simd_reduce, [a, b], a.ge_any(b));
}
#[test]
pub fn eq_any() {
    dispatch_test!(simd_reduce, [a, b], a.eq_any(b));
}
#[test]
pub fn ne_any() {
    dispatch_test!(simd_reduce, [a, b], a.ne_any(b));
}

#[test]
pub fn lt_none() {
    dispatch_test!(simd_reduce, [a, b], a.lt_none(b));
}
#[test]
pub fn le_none() {
    dispatch_test!(simd_reduce, [a, b], a.le_none(b));
}
#[test]
pub fn gt_none() {
    dispatch_test!(simd_reduce, [a, b], a.gt_none(b));
}
#[test]
pub fn ge_none() {
    dispatch_test!(simd_reduce, [a, b], a.ge_none(b));
}
#[test]
pub fn eq_none() {
    dispatch_test!(simd_reduce, [a, b], a.eq_none(b));
}
#[test]
pub fn ne_none() {
    dispatch_test!(simd_reduce, [a, b], a.ne_none(b));
}

#[test]
pub fn simd_max() {
    dispatch_test!(simd_same, [a, b], a.simd_max(b));
}
#[test]
pub fn simd_max_number() {
    dispatch_test!(simd_same, [a, b], a.simd_max_number(b));
}
#[test]
pub fn simd_fast_max() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for _ in 0..repeats() {
                let simd1 = filter_simd(rand_simd::<$Simd, 1>()[0]);
                let simd2 = filter_simd(rand_simd::<$Simd, 1>()[0]);
                assert_iter_same(
                    simd1.simd_fast_max(simd2),
                    to_gsimd!($Simd, simd1).simd_fast_max(to_gsimd!($Simd, simd2)),
                    (simd1, simd2),
                );
            }
        };
    }
    dispatch_for!(float, MACRO);
    dispatch_test!(simd[int], [a, b], a.simd_fast_max(b));
}
#[test]
pub fn simd_min() {
    dispatch_test!(simd_same, [a, b], a.simd_min(b));
}

#[test]
pub fn simd_min_number() {
    dispatch_test!(simd_same, [a, b], a.simd_min_number(b));
}
#[test]
pub fn simd_fast_min() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for _ in 0..repeats() {
                let simd1 = filter_simd(rand_simd::<$Simd, 1>()[0]);
                let simd2 = filter_simd(rand_simd::<$Simd, 1>()[0]);
                assert_iter_same(
                    simd1.simd_fast_min(simd2),
                    to_gsimd!($Simd, simd1).simd_fast_min(to_gsimd!($Simd, simd2)),
                    (simd1, simd2),
                );
            }
        };
    }
    dispatch_for!(float, MACRO);
    dispatch_test!(simd[int], [a, b], a.simd_fast_min(b));
}
#[test]
pub fn simd_clamp() {
    dispatch_test!(
        simd_same,
        [a, lo, hi],
        a.simd_clamp(lo.simd_min(hi), lo.simd_max(hi))
    );
}
#[test]
pub fn simd_fast_clamp() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for _ in 0..repeats() {
                let simd = filter_simd(rand_simd::<$Simd, 1>()[0]);
                let lo = filter_simd(rand_simd::<$Simd, 1>()[0]);
                let hi = filter_simd(rand_simd::<$Simd, 1>()[0]);
                let (lo, hi) = (lo.simd_fast_min(hi), lo.simd_fast_max(hi));
                assert_iter_same(
                    simd.simd_fast_clamp(lo, hi),
                    to_gsimd!($Simd, simd)
                        .simd_fast_clamp(to_gsimd!($Simd, lo), to_gsimd!($Simd, hi)),
                    (simd, lo, hi),
                );
            }
        };
    }
    dispatch_for!(float, MACRO);
    dispatch_test!(
        simd[int],
        [a, lo, hi],
        a.simd_fast_clamp(lo.simd_min(hi), hi.simd_max(hi))
    );
}

fn filter_simd<T: FloatSimdTrait>(simd: T) -> T {
    let simd = simd.rblend(simd.is_zero(), T::zero());
    let simd = simd.blend(simd.is_finite(), T::zero());
    simd
}

#[test]
pub fn is_sign_positive() {
    dispatch_test!(simd, [a], a.is_sign_positive());
}
#[test]
pub fn is_sign_negative() {
    dispatch_test!(simd, [a], a.is_sign_negative());
}
#[test]
pub fn is_either_nan() {
    dispatch_test!(simd[float], [a, b], a.is_either_nan(b));
}

#[test]
pub fn is_finite() {
    dispatch_test!(simd[float], [a], a.is_finite());
}
#[test]
pub fn is_infinity() {
    dispatch_test!(simd[float], [a], a.is_infinity());
}
#[test]
pub fn is_normal() {
    dispatch_test!(simd[float], [a], a.is_normal());
}
#[test]
pub fn is_subnormal() {
    dispatch_test!(simd[float], [a], a.is_subnormal());
}
#[test]
pub fn is_nan() {
    dispatch_test!(simd[float], [a], a.is_nan());
}
#[test]
pub fn is_zero() {
    dispatch_test!(simd[float], [a], a.is_zero());
}

#[test]
pub fn is_positive_infinity() {
    dispatch_test!(simd[float], [a], a.is_positive_infinity());
}
#[test]
pub fn is_negative_infinity() {
    dispatch_test!(simd[float], [a], a.is_negative_infinity());
}
#[test]
pub fn is_positive_zero() {
    dispatch_test!(simd[float], [a], a.is_positive_zero());
}
#[test]
pub fn is_negative_zero() {
    dispatch_test!(simd[float], [a], a.is_negative_zero());
}

#[test]
pub fn is_even_integer() {
    dispatch_test!(simd[int], [a], a.is_even_integer());
}
#[test]
pub fn is_odd_integer() {
    dispatch_test!(simd[int], [a], a.is_odd_integer());
}

#[test]
pub fn index_of() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let idx = rand::random::<u64>() % (<$Simd>::LANES as u64 * 2);
                let scalar = if idx < (<$Simd>::LANES as u64) {
                    simd.as_array()[idx as usize]
                } else {
                    rand::random()
                };
                let got = simd.index_of(scalar);
                let expected = to_gsimd!($Simd, simd).index_of(scalar);
                assert_one(got, expected, |a, b| a == b, (simd, scalar));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
pub fn last_index_of() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let idx = rand::random::<u64>() % (<$Simd>::LANES as u64 * 2);
                let scalar = if idx < (<$Simd>::LANES as u64) {
                    simd.as_array()[idx as usize]
                } else {
                    rand::random()
                };
                let got = simd.last_index_of(scalar);
                let expected = to_gsimd!($Simd, simd).last_index_of(scalar);
                assert_one(got, expected, |a, b| a == b, (simd, scalar));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
pub fn count() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let idx = rand::random::<u64>() % (<$Simd>::LANES as u64 * 2);
                let scalar = if idx < (<$Simd>::LANES as u64) {
                    simd.as_array()[idx as usize]
                } else {
                    rand::random()
                };
                let got = simd.count(scalar);
                let expected = to_gsimd!($Simd, simd).count(scalar);
                assert_one(got, expected, |a, b| a == b, (simd, scalar));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
pub fn blend() {
    dispatch_test!(mask_simd, [m, y, n], y.blend(m, n));
}

#[test]
pub fn if_then_zero_else() {
    dispatch_test!(mask_simd, [m, y], y.blendz(m));
}

#[test]
pub fn rblend() {
    dispatch_test!(mask_simd, [m, n, y], n.rblend(m, y));
}
