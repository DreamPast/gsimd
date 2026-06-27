#![allow(unused)]

use crate::FloatTransmutableSimdTrait;
use crate::traits::NumTrait;
use crate::{
    CommonSimdTrait, FloatSimdTrait, FloatTrait, IntSimdTrait, IntTrait, SintTrait, UintTrait,
};

#[inline(always)]
pub fn sint_saturating_add<T: IntSimdTrait<Scalar: SintTrait>>(lhs: T, rhs: T) -> T {
    let int_max = T::splat(<T as CommonSimdTrait>::Scalar::LARGEST);
    let int_min = T::splat(<T as CommonSimdTrait>::Scalar::SMALLEST);

    let sum = lhs + rhs;
    let overflow_mask = ((sum ^ lhs) & (sum ^ rhs)).simd_lt(T::zero());
    let neg_mask = lhs.simd_lt(T::zero());

    T::blend(int_min, neg_mask, int_max).blend(overflow_mask, sum)
}
#[inline(always)]
pub fn sint_saturating_sub<T: IntSimdTrait<Scalar: SintTrait>>(lhs: T, rhs: T) -> T {
    let int_max = T::splat(<T as CommonSimdTrait>::Scalar::LARGEST);
    let int_min = T::splat(<T as CommonSimdTrait>::Scalar::SMALLEST);

    let diff = lhs - rhs;
    let overflow_mask = ((lhs ^ diff) & (lhs ^ rhs)).simd_lt(T::zero());
    let neg_mask = lhs.simd_lt(T::zero());

    T::blend(int_min, neg_mask, int_max).blend(overflow_mask, diff)
}
#[inline(always)]
pub fn sint_saturating_abs<T: IntSimdTrait<Scalar: SintTrait>>(lhs: T) -> T {
    T::splat(<T as CommonSimdTrait>::Scalar::LARGEST).blend(
        lhs.simd_eq(T::splat(<T as CommonSimdTrait>::Scalar::SMALLEST)),
        lhs.abs(),
    )
}
#[inline(always)]
pub fn sint_saturating_neg<T: IntSimdTrait<Scalar: SintTrait>>(lhs: T) -> T {
    T::splat(<T as CommonSimdTrait>::Scalar::LARGEST).blend(
        lhs.simd_eq(T::splat(<T as CommonSimdTrait>::Scalar::SMALLEST)),
        -lhs,
    )
}

#[inline(always)]
pub fn uint_saturating_add<T: IntSimdTrait<Scalar: UintTrait>>(lhs: T, rhs: T) -> T {
    let sum = lhs + rhs;
    T::splat(<T as CommonSimdTrait>::Scalar::LARGEST).blend(sum.simd_lt(lhs), sum)
}
#[inline(always)]
pub fn uint_saturating_sub<T: IntSimdTrait<Scalar: UintTrait>>(lhs: T, rhs: T) -> T {
    (lhs - rhs).blendz(lhs.simd_gt(rhs))
}
#[inline(always)]
pub fn uint_saturating_abs<T: IntSimdTrait<Scalar: UintTrait>>(lhs: T) -> T {
    lhs
}
#[inline(always)]
pub fn uint_saturating_neg<T: IntSimdTrait<Scalar: UintTrait>>(_lhs: T) -> T {
    T::zero()
}

#[inline(always)]
pub fn float_simd_max<T: FloatSimdTrait>(lhs: T, rhs: T) -> T {
    let sign_mask = T::UintSimd::simd_lt(
        lhs.transmute_uint()
            & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK),
        rhs.transmute_uint()
            & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK),
    );
    let comp_mask = lhs.simd_gt(rhs);
    let good_ret = lhs.blend(sign_mask | comp_mask, rhs);
    T::splat(T::Scalar::NAN).blend(lhs.is_either_nan(rhs), good_ret)
}
#[inline(always)]
pub fn float_simd_max_number<T: FloatSimdTrait>(lhs: T, rhs: T) -> T {
    let lhs = rhs.blend(lhs.is_nan(), lhs);
    let rhs = lhs.blend(rhs.is_nan(), rhs);
    let sign_mask = T::UintSimd::simd_lt(
        lhs.transmute_uint()
            & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK),
        rhs.transmute_uint()
            & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK),
    );
    let comp_mask = lhs.simd_gt(rhs);
    lhs.blend(sign_mask | comp_mask, rhs)
}

#[inline(always)]
pub fn float_simd_min<T: FloatSimdTrait>(lhs: T, rhs: T) -> T {
    let sign_mask = T::UintSimd::simd_gt(
        lhs.transmute_uint()
            & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK),
        rhs.transmute_uint()
            & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK),
    );
    let comp_mask = lhs.simd_lt(rhs);
    let good_ret = lhs.blend(sign_mask | comp_mask, rhs);
    T::splat(T::Scalar::NAN).blend(lhs.is_either_nan(rhs), good_ret)
}
#[inline(always)]
pub fn float_simd_min_number<T: FloatSimdTrait>(lhs: T, rhs: T) -> T {
    let lhs = rhs.blend(lhs.is_nan(), lhs);
    let rhs = lhs.blend(rhs.is_nan(), rhs);
    let sign_mask = T::UintSimd::simd_gt(
        lhs.transmute_uint()
            & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK),
        rhs.transmute_uint()
            & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK),
    );
    let comp_mask = lhs.simd_lt(rhs);
    lhs.blend(sign_mask | comp_mask, rhs)
}

#[inline(always)]
pub fn float_is_sign_positive<T: FloatSimdTrait>(simd: T) -> T::Mask {
    (simd.transmute_uint()
        & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK))
    .simd_eq(T::UintSimd::zero())
}
#[inline(always)]
pub fn float_is_sign_negative<T: FloatSimdTrait>(simd: T) -> T::Mask {
    (simd.transmute_uint()
        & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK))
    .simd_eq(T::UintSimd::splat(
        <T::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK,
    ))
}
#[inline(always)]
pub fn float_abs<T: FloatSimdTrait<UintSimd: FloatTransmutableSimdTrait<FloatSimd = T>>>(
    simd: T,
) -> T {
    (simd.transmute_uint()
        & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::MANTISSA_MASK))
    .transmute_float()
}
#[inline(always)]
pub fn float_mask_abs<T: FloatSimdTrait<UintSimd: FloatTransmutableSimdTrait<FloatSimd = T>>>(
    simd: T,
    mask: T::Mask,
    alter: T,
) -> T {
    (simd.transmute_uint().mask_and(
        mask,
        T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::MANTISSA_MASK),
        alter.transmute_uint(),
    ))
    .transmute_float()
}
#[inline(always)]
pub fn float_maskz_abs<T: FloatSimdTrait<UintSimd: FloatTransmutableSimdTrait<FloatSimd = T>>>(
    simd: T,
    mask: T::Mask,
) -> T {
    (simd.transmute_uint().maskz_and(
        mask,
        T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::MANTISSA_MASK),
    ))
    .transmute_float()
}
#[inline(always)]
pub fn float_copysign<T: FloatSimdTrait<UintSimd: FloatTransmutableSimdTrait<FloatSimd = T>>>(
    simd: T,
    sign: T,
) -> T {
    let lhs_nosign = simd.transmute_uint()
        & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::MANTISSA_MASK);
    let sign_bits = sign.transmute_uint()
        & T::UintSimd::splat(<T::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK);
    (lhs_nosign | sign_bits).transmute_float()
}

#[inline(always)]
pub fn float_neg<T: FloatSimdTrait<UintSimd: FloatTransmutableSimdTrait<FloatSimd = T>>>(
    simd: T,
) -> T {
    (simd.transmute_uint()
        ^ (<T as CommonSimdTrait>::UintSimd::splat(
            <<T as CommonSimdTrait>::UintSimd as CommonSimdTrait>::Scalar::SIGN_MASK,
        )))
    .transmute_float()
}

#[inline(always)]
pub fn shuffle<T: CommonSimdTrait>(simd: T, indices: T::IntSimd) -> T {
    T::from_fn(
        #[inline(always)]
        |i| simd[indices[i].to_usize()],
    )
}
#[inline(always)]
pub fn shuffle_between<T: CommonSimdTrait>(lhs: T, indices: T::IntSimd, rhs: T) -> T {
    T::from_fn(
        #[inline(always)]
        |i| {
            let idx = indices[i].to_usize();
            if indices[i].to_usize() < T::LANES {
                lhs[idx]
            } else {
                rhs[unsafe { idx.unchecked_sub(T::LANES) }]
            }
        },
    )
}
