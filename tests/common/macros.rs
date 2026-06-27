macro_rules! GSimd {
    ($Simd: ty) => {
        gsimd::generic::GenericSimd<
            <$Simd as gsimd::traits::CommonSimdTrait>::Scalar,
            { <$Simd as gsimd::traits::CommonSimdTrait>::LANES },
        >
    };
}
macro_rules! to_gsimd {
    ($Simd: ty, $val: expr) => {
        unsafe { core::mem::transmute::<$Simd, GSimd!($Simd)>($val) }
    };
}

macro_rules! to_gmask {
    ($Simd: ty, $mask: expr) => {{
        use gsimd::MaskTrait;
        <<GSimd!($Simd) as gsimd::traits::CommonSimdTrait>::Mask as gsimd::MaskTrait>::from_array(
            ($mask).to_array(),
        )
    }};
}

macro_rules! dispatch_for {
    (_item, $MACRO: tt, $Scalar: ty, $N: literal) => {
        // if <$Scalar as gsimd::SimdDetect<$N>>::IS_NATIVE {
        //     $MACRO!(gsimd::Simd<$Scalar, $N>);
        // }
        { $MACRO!(gsimd::Simd<$Scalar, $N>); }
    };
    (_generic, $MACRO: tt, $Scalar: ty) => {
        dispatch_for!(_item, $MACRO, $Scalar, 2);
        dispatch_for!(_item, $MACRO, $Scalar, 4);
        dispatch_for!(_item, $MACRO, $Scalar, 8);
        dispatch_for!(_item, $MACRO, $Scalar, 16);
        dispatch_for!(_item, $MACRO, $Scalar, 32);
        dispatch_for!(_item, $MACRO, $Scalar, 64);
    };
    //
    (i8, $MACRO: tt) => {
        dispatch_for!(_generic, $MACRO, i8);

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        { $MACRO!(gsimd::x86_64::avx2::Int8x32); }
    };
    (i16, $MACRO: tt) => {
        dispatch_for!(_generic, $MACRO, i16);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        { $MACRO!(gsimd::x86_64::avx2::Int16x16); }
    };
    (i32, $MACRO: tt) => {
        dispatch_for!(_generic, $MACRO, i32);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        { $MACRO!(gsimd::x86_64::avx2::Int32x8); }
    };
    (i64, $MACRO: tt) => {
        dispatch_for!(_generic, $MACRO, i64);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        { $MACRO!(gsimd::x86_64::avx2::Int64x4); }
    };
    (u8, $MACRO: tt) => {
        dispatch_for!(_generic, $MACRO, u8);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        { $MACRO!(gsimd::x86_64::avx2::Uint8x32); }
    };
    (u16, $MACRO: tt) => {
        dispatch_for!(_generic, $MACRO, u16);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        { $MACRO!(gsimd::x86_64::avx2::Uint16x16); }
    };
    (u32, $MACRO: tt) => {
        dispatch_for!(_generic, $MACRO, u32);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        { $MACRO!(gsimd::x86_64::avx2::Uint32x8); }
    };
    (u64, $MACRO: tt) => {
        dispatch_for!(_generic, $MACRO, u64);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        { $MACRO!(gsimd::x86_64::avx2::Uint64x4); }
    };
    (f32, $MACRO: tt) => {
        dispatch_for!(_generic, $MACRO, f32);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        { $MACRO!(gsimd::x86_64::avx2::Float32x8); }
    };
    (f64, $MACRO: tt) => {
        dispatch_for!(_generic, $MACRO, f64);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        { $MACRO!(gsimd::x86_64::avx2::Float64x4); }
    };
    //
    (int, $MACRO: tt) => {
        dispatch_for!(i8, $MACRO);
        dispatch_for!(i16, $MACRO);
        dispatch_for!(i32, $MACRO);
        dispatch_for!(i64, $MACRO);
        dispatch_for!(u8, $MACRO);
        dispatch_for!(u16, $MACRO);
        dispatch_for!(u32, $MACRO);
        dispatch_for!(u64, $MACRO);
    };
    (float, $MACRO: tt) => {
        dispatch_for!(f32, $MACRO);
        dispatch_for!(f64, $MACRO);
    };
    (all, $MACRO: tt) => {
        dispatch_for!(float, $MACRO);
        dispatch_for!(int, $MACRO);
    };
    //
    (, $MACRO: tt) => {
        dispatch_for!(float, $MACRO);
        dispatch_for!(int, $MACRO);
    };
}

macro_rules! _tuple_conv_to_gsimd {
    ($T: ty, [ $( $Id: ident ),* ]) => {
        $( let $Id = to_gsimd!($T, $Id); )*
    };
}

macro_rules! dispatch_test {
    (simd $([ $select: tt ])?, [ $( $Id: ident ),* ], $expr: expr) => {{
        macro_rules! MACRO {
            ($T: ty) => {
                for [ $( $Id ),* ] in common::rand_simd_generator::<$T, _>() {
                    let got = { $expr };
                    _tuple_conv_to_gsimd!($T, [ $( $Id ),* ]);
                    assert_iter_close(got, { $expr }, [ $( $Id ),* ]);
                }
            };
        }
        dispatch_for!($($select)?, MACRO);
    }};
    (simd_same $([ $select: tt ])?, [ $( $Id: ident ),* ], $expr: expr) => {{
        macro_rules! MACRO {
            ($T: ty) => {
                for [ $( $Id ),* ] in common::rand_simd_generator::<$T, _>() {
                    let got = { $expr };
                    _tuple_conv_to_gsimd!($T, [ $( $Id ),* ]);
                    assert_iter_same(got, { $expr }, [ $( $Id ),* ]);
                }
            };
        }
        dispatch_for!($($select)?, MACRO);
    }};
    (mask_simd $([ $select: tt ])?, [ $mask: ident, $( $Id: ident ),* ], $expr: expr) => {{
        macro_rules! MACRO {
            ($T: ty) => {
                for ($mask, [ $( $Id ),* ]) in core::iter::repeat_with(rand_mask)
                    .zip(common::rand_simd_generator::<$T, _>())
                {
                    let got = { $expr };
                    _tuple_conv_to_gsimd!($T, [ $( $Id ),* ]);
                    let $mask = to_gmask!($T, $mask);
                    assert_iter_close(got, { $expr }, [ $( $Id ),* ]);
                }
            };
        }
        dispatch_for!($($select)?, MACRO);
    }};
    (mask_simd_same $([ $select: tt ])?, [ $mask: ident, $( $Id: ident ),* ], $expr: expr) => {{
        macro_rules! MACRO {
            ($T: ty) => {
                for ($mask, [ $( $Id ),* ]) in core::iter::repeat_with(rand_mask)
                    .zip(common::rand_simd_generator::<$T, _>())
                {
                    let got = { $expr };
                    _tuple_conv_to_gsimd!($T, [ $( $Id ),* ]);
                    let $mask = to_gmask!($T, $mask);
                    assert_iter_same(got, { $expr }, [ $( $Id ),* ]);
                }
            };
        }
        dispatch_for!($($select)?, MACRO);
    }};
    (simd_reduce $([ $select: tt ])?, [ $( $Id: ident ),* ], $expr: expr) => {{
        macro_rules! MACRO {
            ($T: ty) => {
                for [ $( $Id ),* ] in common::rand_simd_generator::<$T, _>() {
                    let got = { $expr };
                    _tuple_conv_to_gsimd!($T, [ $( $Id ),* ]);
                    assert_one_close(got, { $expr }, [ $( $Id ),* ]);
                }
            };
        }
        dispatch_for!($($select)?, MACRO);
    }};
}
