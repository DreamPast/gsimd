#[macro_use]
mod common;
use common::*;
use gsimd::{MaskTrait, prelude::*};
#[test]
fn splat() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [val] in rand_scalar_generator::<<$Simd as CommonSimdTrait>::Scalar, 1>() {
                assert_iter_same(<$Simd>::splat(val), [val; <$Simd>::LANES], val);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn zero() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            assert_iter_same(
                <$Simd>::zero(),
                [0 as <$Simd as CommonSimdTrait>::Scalar; <$Simd>::LANES],
                0 as <$Simd as CommonSimdTrait>::Scalar,
            );
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn one() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            assert_iter_same(
                <$Simd>::one(),
                [1 as <$Simd as CommonSimdTrait>::Scalar; <$Simd>::LANES],
                1 as <$Simd as CommonSimdTrait>::Scalar,
            );
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn iota() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            assert_iter_same(
                <$Simd>::iota(),
                <GSimd!($Simd)>::iota(),
                std::any::type_name::<$Simd>(),
            );
        };
    }
    dispatch_for!(all, MACRO);
}
#[test]
fn iota_reverse() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            assert_iter_same(
                <$Simd>::iota_reverse(),
                <GSimd!($Simd)>::iota_reverse(),
                std::any::type_name::<$Simd>(),
            );
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn nan() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            assert_iter_same(
                <$Simd>::nan(),
                [<$Simd as CommonSimdTrait>::Scalar::NAN; <$Simd as CommonSimdTrait>::LANES],
                <$Simd as CommonSimdTrait>::Scalar::NAN,
            );
        };
    }
    dispatch_for!(float, MACRO);
}
#[test]
fn inf() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            assert_iter_same(
                <$Simd>::inf(),
                [<$Simd as CommonSimdTrait>::Scalar::INFINITY; <$Simd as CommonSimdTrait>::LANES],
                <$Simd as CommonSimdTrait>::Scalar::INFINITY,
            );
        };
    }
    dispatch_for!(float, MACRO);
}
#[test]
fn neg_inf() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            assert_iter_same(
                <$Simd>::neg_inf(),
                [<$Simd as CommonSimdTrait>::Scalar::NEG_INFINITY;
                    <$Simd as CommonSimdTrait>::LANES],
                <$Simd as CommonSimdTrait>::Scalar::NEG_INFINITY,
            );
        };
    }
    dispatch_for!(float, MACRO);
}

#[test]
fn scalar_other_zero() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [val] in rand_scalar_generator::<<$Simd as CommonSimdTrait>::Scalar, 1>() {
                let got = <$Simd>::scalar_other_zero(val);
                let expected = <GSimd!($Simd)>::scalar_other_zero(val);
                assert_iter_same(got, expected, val);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn first() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let got = simd.first();
                let expected = to_gsimd!($Simd, simd).first();
                assert_one_same(got, expected, simd);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn from_fn() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let got = <$Simd>::from_fn(|i| (i + 1) as _);
            let expected = <GSimd!($Simd)>::from_fn(|i| (i + 1) as _);
            assert_iter_same(got, expected, std::any::type_name::<$Simd>());
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn map() {
    use gsimd::NumTrait;
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let got = simd.map(|x| x.fast_add(x));
                let expected = to_gsimd!($Simd, simd).map(|x| x.fast_add(x));
                assert_iter_same(got, expected, simd);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn zip_map() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [a, b] in rand_simd_generator::<$Simd, 2>() {
                let got = a.zip_map(b, |x, _| x);
                let expected = to_gsimd!($Simd, a).zip_map(to_gsimd!($Simd, b), |x, _| x);
                assert_iter_same(got, expected, (a, b));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn transmute_int() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let got = simd.transmute_int();
                let expected = to_gsimd!($Simd, simd).transmute_int();
                assert_iter_same(got, expected, simd);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn transmute_uint() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let got = simd.transmute_uint();
                let expected = to_gsimd!($Simd, simd).transmute_uint();
                assert_iter_same(got, expected, simd);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn transmute_float() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let got = simd.transmute_float();
                let expected = to_gsimd!($Simd, simd).transmute_float();
                assert_iter_same(got, expected, simd);
            }
        };
    }
    dispatch_for!(i32, MACRO);
    dispatch_for!(i64, MACRO);
    dispatch_for!(f32, MACRO);
    dispatch_for!(f64, MACRO);
}

#[test]
fn from_array_to_array() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let arr = simd.to_array();
                let rebuilt = <$Simd>::from_array(arr);
                assert_iter_same(rebuilt, simd, simd);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn as_array() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let simd = <$Simd>::iota();
            let ptr = &simd as *const _ as *const <$Simd as CommonSimdTrait>::Scalar;
            assert!(std::ptr::eq(simd.as_array().as_ptr(), ptr));
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn as_mut_array() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let mut simd = <$Simd>::iota();
            let ptr = &mut simd as *mut _ as *mut <$Simd as CommonSimdTrait>::Scalar;
            assert!(std::ptr::eq(simd.as_mut_array().as_ptr(), ptr));
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn as_slice() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let simd = <$Simd>::zero();
            assert!(std::ptr::eq(simd.as_slice(), simd.as_array().as_slice()));
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn as_mut_slice() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let mut simd = <$Simd>::zero();
            assert!(std::ptr::eq(
                simd.as_mut_slice(),
                simd.as_mut_array().as_mut_slice()
            ));
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn load_from_ptr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let [raw] = rand_simd::<$Simd, _>();
            let simd = unsafe { <$Simd>::load_from_ptr(raw.as_slice().as_ptr()) };
            assert_iter_same(simd, raw, raw);
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn load_from_ptr_aligned() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let [raw] = rand_simd::<$Simd, _>();
            let simd = unsafe { <$Simd>::load_from_ptr_aligned(raw.as_slice().as_ptr()) };
            assert_iter_same(simd, raw, raw);
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn mask_load_from_ptr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for (mask, [raw, alter]) in rand_mask_generator::<<$Simd as CommonSimdTrait>::Mask>()
                .zip(rand_simd_generator::<$Simd, 2>())
            {
                let values = raw.to_array();
                let got =
                    unsafe { <$Simd>::mask_load_from_ptr(mask, values.as_slice().as_ptr(), alter) };
                let expected = <$Simd>::from_fn(|i| if mask.test(i) { raw[i] } else { alter[i] });
                assert_iter_same(got, expected, (mask, raw, alter));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn maskz_load_from_ptr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for (mask, [raw]) in rand_mask_generator::<<$Simd as CommonSimdTrait>::Mask>()
                .zip(rand_simd_generator::<$Simd, 1>())
            {
                let values = raw.to_array();
                let got = unsafe { <$Simd>::maskz_load_from_ptr(mask, values.as_slice().as_ptr()) };
                let expected = <$Simd>::from_fn(|i| {
                    if mask.test(i) {
                        raw[i]
                    } else {
                        <<$Simd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::ZERO
                    }
                });
                assert_iter_same(got, expected, (mask, raw));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn mask_load_from_ptr_aligned() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for (mask, [raw, alter]) in rand_mask_generator::<<$Simd as CommonSimdTrait>::Mask>()
                .zip(rand_simd_generator::<$Simd, 2>())
            {
                let got = unsafe {
                    <$Simd>::mask_load_from_ptr_aligned(mask, raw.as_slice().as_ptr(), alter)
                };
                let expected = <$Simd>::from_fn(|i| if mask.test(i) { raw[i] } else { alter[i] });
                assert_iter_same(got, expected, (mask, raw, alter));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn maskz_load_from_ptr_aligned() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for (mask, [raw]) in rand_mask_generator::<<$Simd as CommonSimdTrait>::Mask>()
                .zip(rand_simd_generator::<$Simd, 1>())
            {
                let got =
                    unsafe { <$Simd>::maskz_load_from_ptr_aligned(mask, raw.as_slice().as_ptr()) };
                let expected = <$Simd>::from_fn(|i| {
                    if mask.test(i) {
                        raw[i]
                    } else {
                        <<$Simd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::ZERO
                    }
                });
                assert_iter_same(got, expected, (mask, raw));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn store_to_ptr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let [raw] = rand_simd::<$Simd, _>();
            let mut out = vec![0 as <$Simd as CommonSimdTrait>::Scalar; <$Simd>::LANES];
            unsafe { raw.store_to_ptr(out.as_mut_ptr()) };
            assert_iter_same(out, raw, raw);
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn store_to_ptr_aligned() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let [raw] = rand_simd::<$Simd, _>();
            let mut out = std::mem::MaybeUninit::<$Simd>::uninit();
            unsafe {
                raw.store_to_ptr(out.as_mut_ptr() as *mut _);
                assert_iter_same(out.assume_init(), raw, raw);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn mask_store_to_ptr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for (mask, [raw, alter]) in rand_mask_generator::<<$Simd as CommonSimdTrait>::Mask>()
                .zip(rand_simd_generator::<$Simd, 2>())
            {
                let mut out = alter.to_array();
                unsafe { raw.mask_store_to_ptr(mask, out.as_mut_slice().as_mut_ptr()) };
                let expected = <$Simd>::from_fn(|i| if mask.test(i) { raw[i] } else { alter[i] });
                assert_iter_same(out, expected, (mask, raw, alter));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn mask_store_to_ptr_aligned() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for (mask, [raw, alter]) in rand_mask_generator::<<$Simd as CommonSimdTrait>::Mask>()
                .zip(rand_simd_generator::<$Simd, 2>())
            {
                let mut out = alter;
                unsafe { raw.mask_store_to_ptr_aligned(mask, &mut out as *mut _ as *mut _) };
                let expected = <$Simd>::from_fn(|i| if mask.test(i) { raw[i] } else { alter[i] });
                assert_iter_same(out, expected, (mask, raw, alter));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn gather_from_ptr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [raw] in rand_simd_generator::<$Simd, 1>() {
                let values = raw.to_array();
                let indices = <$Simd as CommonSimdTrait>::IntSimd::from_fn(|i| {
                    <<<$Simd as CommonSimdTrait>::IntSimd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::from_usize(
                        <$Simd>::LANES - 1 - i,
                    )
                });
                let got = unsafe { <$Simd>::gather_from_ptr(values.as_slice().as_ptr(), indices) };
                let expected = <$Simd>::from_fn(|i| raw[<$Simd>::LANES - 1 - i]);
                assert_iter_same(got, expected, raw);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn mask_gather_from_ptr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for (mask, [raw, alter]) in rand_mask_generator::<<$Simd as CommonSimdTrait>::Mask>()
                .zip(rand_simd_generator::<$Simd, 2>())
            {
                let values = raw.to_array();
                let indices = <$Simd as CommonSimdTrait>::IntSimd::from_fn(|i| {
                    <<<$Simd as CommonSimdTrait>::IntSimd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::from_usize(
                        <$Simd>::LANES - 1 - i,
                    )
                });
                let got = unsafe {
                    <$Simd>::mask_gather_from_ptr(
                        mask,
                        values.as_slice().as_ptr(),
                        indices,
                        alter,
                    )
                };
                let expected = <$Simd>::from_fn(|i| {
                    if mask.test(i) {
                        raw[<$Simd>::LANES - 1 - i]
                    } else {
                        alter[i]
                    }
                });
                assert_iter_same(got, expected, (mask, raw, alter));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn maskz_gather_from_ptr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for (mask, [raw]) in rand_mask_generator::<<$Simd as CommonSimdTrait>::Mask>()
                .zip(rand_simd_generator::<$Simd, 1>())
            {
                let values = raw.to_array();
                let indices = <$Simd as CommonSimdTrait>::IntSimd::from_fn(|i| {
                    <<<$Simd as CommonSimdTrait>::IntSimd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::from_usize(
                        <$Simd>::LANES - 1 - i,
                    )
                });
                let got = unsafe {
                    <$Simd>::maskz_gather_from_ptr(mask, values.as_slice().as_ptr(), indices)
                };
                let expected = <$Simd>::from_fn(|i| {
                    if mask.test(i) {
                        raw[<$Simd>::LANES - 1 - i]
                    } else {
                        <<$Simd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::ZERO
                    }
                });
                assert_iter_same(got, expected, (mask, raw));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn scatter_to_ptr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [raw] in rand_simd_generator::<$Simd, 1>() {
                let indices = <$Simd as CommonSimdTrait>::IntSimd::from_fn(|i| {
                    <<<$Simd as CommonSimdTrait>::IntSimd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::from_usize(
                        <$Simd>::LANES - 1 - i,
                    )
                });
                let mut out =
                    [<<$Simd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::ZERO; <$Simd>::LANES];
                unsafe { raw.scatter_to_ptr(out.as_mut_slice().as_mut_ptr(), indices) };
                let expected = <$Simd>::from_fn(|i| raw[<$Simd>::LANES - 1 - i]);
                assert_iter_same(out, expected, raw);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn mask_scatter_to_ptr() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for (mask, [raw, alter]) in rand_mask_generator::<<$Simd as CommonSimdTrait>::Mask>()
                .zip(rand_simd_generator::<$Simd, 2>())
            {
                let indices = <$Simd as CommonSimdTrait>::IntSimd::from_fn(|i| {
                    <<<$Simd as CommonSimdTrait>::IntSimd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::from_usize(
                        <$Simd>::LANES - 1 - i,
                    )
                });
                let mut out = alter.to_array();
                unsafe { raw.mask_scatter_to_ptr(mask, out.as_mut_slice().as_mut_ptr(), indices) };
                let expected = <$Simd>::from_fn(|i| {
                    let src = <$Simd>::LANES - 1 - i;
                    if mask.test(src) { raw[src] } else { alter[i] }
                });
                assert_iter_same(out, expected, (mask, raw, alter));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn compress_expand() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for (mask, [raw, alter]) in rand_mask_generator::<<$Simd as CommonSimdTrait>::Mask>()
                .zip(rand_simd_generator::<$Simd, 2>())
            {
                let compressed = raw.compress(mask);
                let mut expected_arr =
                    [<<$Simd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::ZERO; <$Simd>::LANES];
                let mut next = 0;
                for i in 0..<$Simd>::LANES {
                    if mask.test(i) {
                        expected_arr[next] = raw[i];
                        next += 1;
                    }
                }
                assert_iter_same(compressed, expected_arr, (mask, raw));

                let expanded = <$Simd>::expand(mask, compressed, alter);
                let expected = <$Simd>::from_fn(|i| if mask.test(i) { raw[i] } else { alter[i] });
                assert_iter_same(expanded, expected, (mask, raw, alter));

                let expanded_zero = <$Simd>::expandz(mask, compressed);
                let expected_zero = <$Simd>::from_fn(|i| {
                    if mask.test(i) {
                        raw[i]
                    } else {
                        <<$Simd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::ZERO
                    }
                });
                assert_iter_same(expanded_zero, expected_zero, (mask, raw));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn compress_store_expand_load() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for (mask, [raw, alter]) in rand_mask_generator::<<$Simd as CommonSimdTrait>::Mask>()
                .zip(rand_simd_generator::<$Simd, 2>())
            {
                let mut compact =
                    [<<$Simd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::ZERO; <$Simd>::LANES];
                let written =
                    unsafe { raw.compress_store_to_ptr(mask, compact.as_mut_slice().as_mut_ptr()) };
                assert_one_same(written, mask.count(), (mask, raw));

                let expanded = unsafe {
                    <$Simd>::expand_load_from_ptr(mask, compact.as_slice().as_ptr(), alter)
                };
                let expected = <$Simd>::from_fn(|i| if mask.test(i) { raw[i] } else { alter[i] });
                assert_iter_same(expanded, expected, (mask, raw, alter));

                let expanded_zero =
                    unsafe { <$Simd>::expandz_load_from_ptr(mask, compact.as_slice().as_ptr()) };
                let expected_zero = <$Simd>::from_fn(|i| {
                    if mask.test(i) {
                        raw[i]
                    } else {
                        <<$Simd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::ZERO
                    }
                });
                assert_iter_same(expanded_zero, expected_zero, (mask, raw));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn index_and_index_mut() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                for i in 0..<$Simd>::LANES {
                    assert_one_same(simd[i], simd.as_array()[i], (simd, i));
                }

                let mut updated = simd;
                for i in 0..<$Simd>::LANES {
                    updated[i] = simd[<$Simd>::LANES - 1 - i];
                }
                let expected = <$Simd>::from_fn(|i| simd[<$Simd>::LANES - 1 - i]);
                assert_iter_same(updated, expected, simd);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn iter_and_iter_mut() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                assert_iter_same::<<$Simd as CommonSimdTrait>::Scalar>(
                    simd.iter(),
                    simd.as_slice(),
                    simd,
                );

                let mut updated = <$Simd>::zero();
                for (i, lane) in updated.iter_mut().enumerate() {
                    *lane = simd[<$Simd>::LANES - 1 - i];
                }
                let expected = <$Simd>::from_fn(|i| simd[<$Simd>::LANES - 1 - i]);
                assert_iter_same(updated, expected, simd);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn into_iter() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd] in rand_simd_generator::<$Simd, 1>() {
                let collected: Vec<_> = simd.into_iter().collect();
                assert_iter_same(collected, simd.as_slice(), simd);
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn try_from_iter() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for n in 0..=<$Simd>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(|| rand::random()).take(n).collect();
                let result = <$Simd>::try_from_iter(vec.iter());
                if n < <$Simd>::LANES {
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
            for n in 0..=<$Simd>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(|| rand::random()).take(n).collect();
                let val = rand::random();
                let result = <$Simd>::from_iter_other(vec.iter(), val);
                let check_iter = vec
                    .iter()
                    .chain(std::iter::repeat(&val))
                    .take(<$Simd>::LANES);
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
            for n in 0..=<$Simd>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(|| rand::random()).take(n).collect();
                let result = <$Simd>::from_iter_other_zero(vec.iter());
                let check_iter = vec
                    .iter()
                    .chain(std::iter::repeat(
                        &<<$Simd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::ZERO,
                    ))
                    .take(<$Simd>::LANES);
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
            for n in 0..=<$Simd>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(|| rand::random()).take(n).collect();
                let result = <$Simd>::try_from_slice(vec.as_slice());
                if n < <$Simd>::LANES {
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
fn from_slice() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd, extra] in rand_simd_generator::<$Simd, 2>() {
                let mut vec = Vec::from(simd.to_array());
                vec.extend_from_slice(extra.as_slice());
                let got = <$Simd>::from_slice(vec.as_slice());
                assert_iter_same(got, simd, (&vec, simd));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn to_slice() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for [simd, extra] in rand_simd_generator::<$Simd, 2>() {
                let mut out = Vec::from(extra.to_array());
                out.extend_from_slice(extra.as_slice());
                let tail = out[<$Simd>::LANES..].to_vec();
                simd.to_slice(out.as_mut_slice());

                assert_iter_same::<<$Simd as CommonSimdTrait>::Scalar>(
                    &out[..<$Simd>::LANES],
                    simd.as_slice(),
                    (simd, extra),
                );
                assert_iter_same::<<$Simd as CommonSimdTrait>::Scalar>(
                    &out[<$Simd>::LANES..],
                    tail.as_slice(),
                    (simd, extra),
                );
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn try_to_slice() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            for n in 0..=<$Simd>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(|| rand::random()).take(n).collect();
                let mut ovec: Vec<_> = std::iter::repeat_with(|| rand::random()).take(n).collect();
                let simd = <$Simd>::from_iter_other_zero(vec.iter());
                let result = simd.try_to_slice(ovec.as_mut_slice());
                if n < <$Simd>::LANES {
                    assert!(result.is_none(), "{n}");
                } else {
                    assert_iter_same::<<$Simd as CommonSimdTrait>::Scalar>(&ovec, &vec, (&vec, n));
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
            for n in 0..=<$Simd>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(|| rand::random()).take(n).collect();
                let val = rand::random();
                let result = <$Simd>::from_slice_other(vec.as_slice(), val);
                let check_iter = vec
                    .iter()
                    .chain(std::iter::repeat(&val))
                    .take(<$Simd>::LANES);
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
            for n in 0..=<$Simd>::LANES {
                let vec: Vec<_> = std::iter::repeat_with(|| rand::random()).take(n).collect();
                let result = <$Simd>::from_slice_other_zero(vec.as_slice());
                let check_iter = vec
                    .iter()
                    .chain(std::iter::repeat(
                        &<<$Simd as CommonSimdTrait>::Scalar as gsimd::NumTrait>::ZERO,
                    ))
                    .take(<$Simd>::LANES);
                assert_iter_same(result, check_iter, (&vec, n));
            }
        };
    }
    dispatch_for!(all, MACRO);
}

#[test]
fn split_slice() {
    macro_rules! MACRO {
        ($Simd: ty) => {
            let mut arr = Box::new([0 as <$Simd as CommonSimdTrait>::Scalar; 1024]);
            let expected: [_; 1024] =
                core::array::from_fn(|i| i as <$Simd as CommonSimdTrait>::Scalar);
            for start in 0..1024 {
                {
                    let slice = &mut arr[start..];
                    let (head, mid, tail) = <$Simd>::split_mut_slice(slice);
                    let mut idx = 0;
                    for x in head {
                        *x = idx as _;
                        idx += 1;
                    }
                    for x in mid {
                        *x = <$Simd>::from_fn(|i| (idx + i) as _);
                        idx += <$Simd>::LANES;
                    }
                    for x in tail {
                        *x = idx as _;
                        idx += 1;
                    }
                }
                let slice = &arr[start..];
                {
                    let len = slice.len();
                    assert_iter_same::<<$Simd as CommonSimdTrait>::Scalar>(
                        slice,
                        &expected[..len],
                        start,
                    );
                }
                {
                    let (head, mid, tail) = <$Simd>::split_slice(slice);
                    let mut idx = 0;
                    for x in head {
                        assert_one_same(*x, idx as _, (start, idx));
                        idx += 1;
                    }
                    for x in mid {
                        assert_iter_same(*x, <$Simd>::from_fn(|i| (idx + i) as _), (start, idx));
                        idx += <$Simd>::LANES;
                    }
                    for x in tail {
                        assert_one_same(*x, idx as _, (start, idx));
                        idx += 1;
                    }
                }
            }
        };
    }
    dispatch_for!(all, MACRO);
}
