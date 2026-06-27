use core::ops;

use crate::{
    FloatTransmutableSimdTrait,
    mask::MaskConcated,
    traits::{CommonSimdTrait, FixedArrayTrait, FloatSimdTrait, IntSimdTrait, IntTrait, NumTrait},
    util::{
        array::{MultiFixedArray, map_array, map_to, zip_map_array, zip3_map_array},
        uninit::MaybeUninitArrayLike,
    },
};

#[repr(transparent)]
#[derive(Copy, Clone)]
pub struct SimdConcated<T: CommonSimdTrait, const REPEAT: usize, const NEW_N: usize>([T; REPEAT]);

impl<T: CommonSimdTrait, const REPEAT: usize, const NEW_N: usize> SimdConcated<T, REPEAT, NEW_N> {
    #[inline(always)]
    fn inner_reduce(
        self,
        mut inner: impl FnMut(T) -> T::Scalar,
        mut outer: impl FnMut(T::Scalar, T::Scalar) -> T::Scalar,
    ) -> T::Scalar {
        let mut r = inner(unsafe { *self.0.get_unchecked(0) });
        debug_assert!(REPEAT > 0);
        for i in 1..REPEAT {
            r = outer(r, inner(unsafe { *self.0.get_unchecked(i) }));
        }
        r
    }

    #[inline(always)]
    fn inner_all(self, rhs: Self, mut f: impl FnMut(T, T) -> bool) -> bool {
        for i in 0..REPEAT {
            unsafe {
                if !f(*self.0.get_unchecked(i), *rhs.0.get_unchecked(i)) {
                    return false;
                }
            }
        }
        true
    }
    #[inline(always)]
    fn inner_any(self, rhs: Self, mut f: impl FnMut(T, T) -> bool) -> bool {
        for i in 0..REPEAT {
            unsafe {
                if f(*self.0.get_unchecked(i), *rhs.0.get_unchecked(i)) {
                    return true;
                }
            }
        }
        false
    }
}

impl<T: CommonSimdTrait, const REPEAT: usize, const NEW_N: usize> CommonSimdTrait
    for SimdConcated<T, REPEAT, NEW_N>
{
    type Scalar = T::Scalar;
    type Mask = MaskConcated<T::Mask, REPEAT, NEW_N>;
    type FixedArray = [T::Scalar; NEW_N];

    type IntSimd = SimdConcated<T::IntSimd, REPEAT, NEW_N>;
    type UintSimd = SimdConcated<T::UintSimd, REPEAT, NEW_N>;
    #[inline(always)]
    fn transmute_int(self) -> Self::IntSimd {
        SimdConcated::<T::IntSimd, REPEAT, NEW_N>(map_array(&self.0, T::transmute_int))
    }
    #[inline(always)]
    fn transmute_uint(self) -> Self::UintSimd {
        SimdConcated::<T::UintSimd, REPEAT, NEW_N>(map_array(&self.0, T::transmute_uint))
    }

    #[inline(always)]
    fn mul_add(self, mul: Self, add: Self) -> Self {
        Self(zip3_map_array(&self.0, &mul.0, &add.0, T::mul_add))
    }
    #[inline(always)]
    fn mul_sub(self, mul: Self, sub: Self) -> Self {
        Self(zip3_map_array(&self.0, &mul.0, &sub.0, T::mul_sub))
    }
    #[inline(always)]
    fn neg_mul_add(self, mul: Self, add: Self) -> Self {
        Self(zip3_map_array(&self.0, &mul.0, &add.0, T::neg_mul_add))
    }
    #[inline(always)]
    fn neg_mul_sub(self, mul: Self, sub: Self) -> Self {
        Self(zip3_map_array(&self.0, &mul.0, &sub.0, T::neg_mul_sub))
    }

    #[inline(always)]
    fn simd_lt(self, rhs: Self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(zip_map_array(&self.0, &rhs.0, T::simd_lt))
    }
    #[inline(always)]
    fn simd_le(self, rhs: Self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(zip_map_array(&self.0, &rhs.0, T::simd_le))
    }
    #[inline(always)]
    fn simd_gt(self, rhs: Self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(zip_map_array(&self.0, &rhs.0, T::simd_gt))
    }
    #[inline(always)]
    fn simd_ge(self, rhs: Self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(zip_map_array(&self.0, &rhs.0, T::simd_ge))
    }
    #[inline(always)]
    fn simd_eq(self, rhs: Self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(zip_map_array(&self.0, &rhs.0, T::simd_eq))
    }
    #[inline(always)]
    fn simd_ne(self, rhs: Self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(zip_map_array(&self.0, &rhs.0, T::simd_ne))
    }

    #[inline(always)]
    fn lt_all(self, rhs: Self) -> bool {
        self.inner_all(rhs, T::lt_all)
    }
    #[inline(always)]
    fn le_all(self, rhs: Self) -> bool {
        self.inner_all(rhs, T::le_all)
    }
    #[inline(always)]
    fn gt_all(self, rhs: Self) -> bool {
        self.inner_all(rhs, T::gt_all)
    }
    #[inline(always)]
    fn ge_all(self, rhs: Self) -> bool {
        self.inner_all(rhs, T::ge_all)
    }
    #[inline(always)]
    fn eq_all(self, rhs: Self) -> bool {
        self.inner_all(rhs, T::eq_all)
    }
    #[inline(always)]
    fn ne_all(self, rhs: Self) -> bool {
        self.inner_all(rhs, T::ne_all)
    }

    #[inline(always)]
    fn lt_any(self, rhs: Self) -> bool {
        self.inner_any(rhs, T::lt_any)
    }
    #[inline(always)]
    fn le_any(self, rhs: Self) -> bool {
        self.inner_any(rhs, T::le_any)
    }
    #[inline(always)]
    fn gt_any(self, rhs: Self) -> bool {
        self.inner_any(rhs, T::gt_any)
    }
    #[inline(always)]
    fn ge_any(self, rhs: Self) -> bool {
        self.inner_any(rhs, T::ge_any)
    }
    #[inline(always)]
    fn eq_any(self, rhs: Self) -> bool {
        self.inner_any(rhs, T::eq_any)
    }
    #[inline(always)]
    fn ne_any(self, rhs: Self) -> bool {
        self.inner_any(rhs, T::ne_any)
    }

    #[inline(always)]
    fn lt_none(self, rhs: Self) -> bool {
        self.inner_all(rhs, T::lt_none)
    }
    #[inline(always)]
    fn le_none(self, rhs: Self) -> bool {
        self.inner_all(rhs, T::le_none)
    }
    #[inline(always)]
    fn gt_none(self, rhs: Self) -> bool {
        self.inner_all(rhs, T::gt_none)
    }
    #[inline(always)]
    fn ge_none(self, rhs: Self) -> bool {
        self.inner_all(rhs, T::ge_none)
    }
    #[inline(always)]
    fn eq_none(self, rhs: Self) -> bool {
        self.inner_all(rhs, T::eq_none)
    }
    #[inline(always)]
    fn ne_none(self, rhs: Self) -> bool {
        self.inner_all(rhs, T::ne_none)
    }

    #[inline(always)]
    fn is_sign_positive(self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(map_array(&self.0, T::is_sign_positive))
    }
    #[inline(always)]
    fn is_sign_negative(self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(map_array(&self.0, T::is_sign_negative))
    }
    #[inline(always)]
    fn abs(self) -> Self {
        Self(map_array(&self.0, T::abs))
    }
    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        Self(zip_map_array(&self.0, &sign.0, T::copysign))
    }

    #[inline(always)]
    fn splat(value: Self::Scalar) -> Self {
        Self([T::splat(value); REPEAT])
    }
    #[inline(always)]
    fn zero() -> Self {
        Self([T::zero(); REPEAT])
    }
    #[inline(always)]
    fn scalar_other_zero(value: Self::Scalar) -> Self {
        let mut ret = Self::zero();
        ret[0] = value;
        ret
    }
    #[inline(always)]
    fn iota() -> Self {
        unsafe {
            use crate::traits::NumTrait;
            MaybeUninitArrayLike::from_fn(T::Scalar::from_usize).assume_init()
        }
    }
    #[inline(always)]
    fn iota_reverse() -> Self {
        unsafe {
            use crate::traits::NumTrait;
            MaybeUninitArrayLike::from_fn(
                #[inline(always)]
                |i| T::Scalar::from_usize((const { NEW_N - 1 }).unchecked_sub(i)),
            )
            .assume_init()
        }
    }

    #[inline(always)]
    fn simd_max(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, T::simd_max))
    }
    #[inline(always)]
    fn simd_max_number(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, T::simd_max_number))
    }
    #[inline(always)]
    fn simd_fast_max(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, T::simd_fast_max))
    }

    #[inline(always)]
    fn simd_min(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, T::simd_min))
    }
    #[inline(always)]
    fn simd_min_number(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, T::simd_min_number))
    }
    #[inline(always)]
    fn simd_fast_min(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, T::simd_fast_min))
    }

    #[inline(always)]
    fn simd_clamp(self, lo: Self, hi: Self) -> Self {
        Self(zip3_map_array(&self.0, &lo.0, &hi.0, T::simd_clamp))
    }
    #[inline(always)]
    fn simd_fast_clamp(self, lo: Self, hi: Self) -> Self {
        Self(zip3_map_array(&self.0, &lo.0, &hi.0, T::simd_fast_clamp))
    }

    #[inline(always)]
    fn blend(self, mask: Self::Mask, no: Self) -> Self {
        Self(zip3_map_array(&self.0, &mask.0, &no.0, T::blend))
    }
    #[inline(always)]
    fn blendz(self, mask: Self::Mask) -> Self {
        Self(zip_map_array(&self.0, &mask.0, T::blendz))
    }

    #[inline(always)]
    fn index_of(self, value: Self::Scalar) -> Option<usize> {
        let mut idx: usize = 0;
        for m in self.0.iter() {
            if let Some(i) = T::index_of(*m, value) {
                return Some(unsafe { idx.unchecked_add(i) });
            }
            idx = unsafe { idx.unchecked_add(T::LANES) };
        }
        None
    }
    #[inline(always)]
    fn last_index_of(self, value: Self::Scalar) -> Option<usize> {
        let mut idx: usize = const { T::LANES * (REPEAT - 1) };
        for m in self.0.iter().rev() {
            if let Some(i) = T::last_index_of(*m, value) {
                return Some(unsafe { idx.unchecked_add(i) });
            }
            idx = idx.wrapping_sub(T::LANES);
        }
        None
    }
    #[inline(always)]
    fn count(self, value: Self::Scalar) -> usize {
        self.0
            .iter()
            .map(
                #[inline(always)]
                |m| T::count(*m, value),
            )
            .sum()
    }
    #[inline(always)]
    fn extract_most_effective_bits(self) -> usize {
        let mut r = 0;
        for m in self.0.iter().rev() {
            r <<= T::LANES;
            r |= T::extract_most_effective_bits(*m);
        }
        r
    }

    #[inline(always)]
    fn shuffle(self, indices: Self::IntSimd) -> Self {
        unsafe { MaybeUninitArrayLike::from_fn(|i| self[indices[i].to_usize()]).assume_init() }
    }
    #[inline(always)]
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self {
        unsafe {
            MaybeUninitArrayLike::from_fn(|i| {
                let idx = indices[i].to_usize();
                if idx < NEW_N {
                    self[idx]
                } else {
                    rhs[idx.unchecked_sub(NEW_N)]
                }
            })
            .assume_init()
        }
    }
    #[inline(always)]
    fn reverse(self) -> Self {
        unsafe {
            let mut ret = MaybeUninitArrayLike::uninit();
            map_to(
                self.0.iter().rev(),
                #[inline(always)]
                |x| x.reverse(),
                ret.as_mut_ptr(),
            );
            ret.assume_init()
        }
    }
    #[inline(always)]
    fn rotate_left<const OFFSET: usize>(self) -> Self {
        let offset = const { OFFSET % NEW_N };
        let mut ret = MaybeUninitArrayLike::uninit();
        unsafe {
            for i in offset..NEW_N {
                ret.set(i - offset, self[i]);
            }
            for i in 0..offset {
                ret.set(NEW_N - offset + i, self[i]);
            }
            ret.assume_init()
        }
    }
    #[inline(always)]
    fn rotate_right<const OFFSET: usize>(self) -> Self {
        let offset = const { OFFSET % NEW_N };
        let mut ret = MaybeUninitArrayLike::uninit();
        unsafe {
            for i in 0..(NEW_N - offset) {
                ret.set(i + offset, self[i]);
            }
            for i in (NEW_N - offset)..NEW_N {
                ret.set(i - (NEW_N - offset), self[i]);
            }
            ret.assume_init()
        }
    }
    #[inline(always)]
    fn interleave(self, rhs: Self) -> (Self, Self) {
        let mut ret = MaybeUninitArrayLike::uninit();
        unsafe {
            let mut ptr: *mut T = ret.as_mut_ptr();
            for (m1, m2) in self.0.iter().zip(rhs.0.iter()) {
                let (i1, i2) = T::interleave(*m1, *m2);
                ptr.write(i1);
                ptr = ptr.add(1);
                ptr.write(i2);
                ptr = ptr.add(1);
            }
            let ret: MultiFixedArray<Self, 2> = ret.assume_init();
            (ret.0[0], ret.0[1])
        }
    }
    #[inline(always)]
    fn deinterleave(self, rhs: Self) -> (Self, Self) {
        let mut ret1 = MaybeUninitArrayLike::uninit();
        let mut ret2 = MaybeUninitArrayLike::uninit();
        let arg = MultiFixedArray::<Self, 2>([self, rhs]);
        let ptr = &arg as *const _ as *const T;
        unsafe {
            for i in 0..REPEAT {
                let (d1, d2) = T::deinterleave(*ptr.add(i + i), *ptr.add(i + i + 1));
                ret1.set(i, d1);
                ret2.set(i, d2);
            }
            (ret1.assume_init(), ret2.assume_init())
        }
    }

    #[inline(always)]
    fn reduce_add(self) -> Self::Scalar {
        self.inner_reduce(T::reduce_add, Self::Scalar::fast_add)
    }
    #[inline(always)]
    fn reduce_mul(self) -> Self::Scalar {
        self.inner_reduce(T::reduce_mul, Self::Scalar::fast_mul)
    }
    #[inline(always)]
    fn reduce_min(self) -> Self::Scalar {
        self.inner_reduce(T::reduce_min, Self::Scalar::fast_min)
    }
    #[inline(always)]
    fn reduce_max(self) -> Self::Scalar {
        self.inner_reduce(T::reduce_max, Self::Scalar::fast_max)
    }
}

impl<T: CommonSimdTrait, const REPEAT: usize, const NEW_N: usize> ops::Add
    for SimdConcated<T, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, <T as ops::Add>::add))
    }
}
impl<T: CommonSimdTrait, const REPEAT: usize, const NEW_N: usize> ops::Sub
    for SimdConcated<T, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, <T as ops::Sub>::sub))
    }
}
impl<T: CommonSimdTrait, const REPEAT: usize, const NEW_N: usize> ops::Mul
    for SimdConcated<T, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, <T as ops::Mul>::mul))
    }
}
impl<T: CommonSimdTrait, const REPEAT: usize, const NEW_N: usize> ops::Neg
    for SimdConcated<T, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self::Output {
        Self(map_array(&self.0, <T as ops::Neg>::neg))
    }
}

impl<T: FloatSimdTrait, const REPEAT: usize, const NEW_N: usize> FloatSimdTrait
    for SimdConcated<T, REPEAT, NEW_N>
{
    #[inline(always)]
    fn is_finite(self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(map_array(&self.0, T::is_finite))
    }
    #[inline(always)]
    fn is_infinity(self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(map_array(&self.0, T::is_infinity))
    }
    #[inline(always)]
    fn is_normal(self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(map_array(&self.0, T::is_normal))
    }
    #[inline(always)]
    fn is_subnormal(self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(map_array(&self.0, T::is_subnormal))
    }
    #[inline(always)]
    fn is_nan(self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(map_array(&self.0, T::is_nan))
    }
    #[inline(always)]
    fn is_zero(self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(map_array(&self.0, T::is_zero))
    }

    #[inline(always)]
    fn is_positive_infinity(self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(map_array(&self.0, T::is_positive_infinity))
    }
    #[inline(always)]
    fn is_negative_infinity(self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(map_array(&self.0, T::is_negative_infinity))
    }
    #[inline(always)]
    fn is_positive_zero(self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(map_array(&self.0, T::is_positive_zero))
    }
    #[inline(always)]
    fn is_negative_zero(self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(map_array(&self.0, T::is_negative_zero))
    }
    #[inline(always)]
    fn is_either_nan(self, rhs: Self) -> Self::Mask {
        MaskConcated::<T::Mask, REPEAT, NEW_N>(zip_map_array(&self.0, &rhs.0, T::is_either_nan))
    }

    #[inline(always)]
    fn estimated_recip(self) -> Self {
        Self(map_array(&self.0, T::estimated_recip))
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(map_array(&self.0, T::sqrt))
    }
    #[inline(always)]
    fn estimated_rsqrt(self) -> Self {
        Self(map_array(&self.0, T::estimated_rsqrt))
    }

    #[inline(always)]
    fn trunc(self) -> Self {
        Self(map_array(&self.0, T::trunc))
    }
    #[inline(always)]
    fn trunc_int(self) -> Self::IntSimd {
        SimdConcated::<T::IntSimd, REPEAT, NEW_N>(map_array(&self.0, T::trunc_int))
    }
    #[inline(always)]
    fn fast_trunc_int(self) -> Self::IntSimd {
        SimdConcated::<T::IntSimd, REPEAT, NEW_N>(map_array(&self.0, T::fast_trunc_int))
    }
    #[inline(always)]
    fn ceil(self) -> Self {
        Self(map_array(&self.0, T::ceil))
    }
    #[inline(always)]
    fn ceil_int(self) -> Self::IntSimd {
        SimdConcated::<T::IntSimd, REPEAT, NEW_N>(map_array(&self.0, T::ceil_int))
    }
    #[inline(always)]
    fn fast_ceil_int(self) -> Self::IntSimd {
        SimdConcated::<T::IntSimd, REPEAT, NEW_N>(map_array(&self.0, T::fast_ceil_int))
    }
    #[inline(always)]
    fn floor(self) -> Self {
        Self(map_array(&self.0, T::floor))
    }
    #[inline(always)]
    fn floor_int(self) -> Self::IntSimd {
        SimdConcated::<T::IntSimd, REPEAT, NEW_N>(map_array(&self.0, T::floor_int))
    }
    #[inline(always)]
    fn fast_floor_int(self) -> Self::IntSimd {
        SimdConcated::<T::IntSimd, REPEAT, NEW_N>(map_array(&self.0, T::fast_floor_int))
    }
    #[inline(always)]
    fn round_away(self) -> Self {
        Self(map_array(&self.0, T::round_away))
    }
    #[inline(always)]
    fn round_away_int(self) -> Self::IntSimd {
        SimdConcated::<T::IntSimd, REPEAT, NEW_N>(map_array(&self.0, T::round_away_int))
    }
    #[inline(always)]
    fn fast_round_away_int(self) -> Self::IntSimd {
        SimdConcated::<T::IntSimd, REPEAT, NEW_N>(map_array(&self.0, T::fast_round_away_int))
    }
    #[inline(always)]
    fn round_even(self) -> Self {
        Self(map_array(&self.0, T::round_even))
    }
    #[inline(always)]
    fn round_even_int(self) -> Self::IntSimd {
        SimdConcated::<T::IntSimd, REPEAT, NEW_N>(map_array(&self.0, T::round_even_int))
    }
    #[inline(always)]
    fn fast_round_even_int(self) -> Self::IntSimd {
        SimdConcated::<T::IntSimd, REPEAT, NEW_N>(map_array(&self.0, T::fast_round_even_int))
    }
}

impl<T: FloatSimdTrait, const REPEAT: usize, const NEW_N: usize> ops::Div
    for SimdConcated<T, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, <T as ops::Div>::div))
    }
}

impl<T: IntSimdTrait, const REPEAT: usize, const NEW_N: usize> IntSimdTrait
    for SimdConcated<T, REPEAT, NEW_N>
{
    #[inline(always)]
    fn not_then_and(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, T::not_then_and))
    }
    #[inline(always)]
    fn exclusive_neither(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, T::exclusive_neither))
    }

    #[inline(always)]
    fn mulhi(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, T::mulhi))
    }

    #[inline(always)]
    fn reduce_and(self) -> Self::Scalar {
        use core::ops::BitAnd;
        self.inner_reduce(T::reduce_and, Self::Scalar::bitand)
    }
    #[inline(always)]
    fn reduce_or(self) -> Self::Scalar {
        use core::ops::BitOr;
        self.inner_reduce(T::reduce_or, Self::Scalar::bitor)
    }
    #[inline(always)]
    fn reduce_xor(self) -> Self::Scalar {
        use core::ops::BitXor;
        self.inner_reduce(T::reduce_xor, Self::Scalar::bitxor)
    }

    #[inline(always)]
    fn saturating_add(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, T::saturating_add))
    }
    #[inline(always)]
    fn saturating_sub(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, T::saturating_sub))
    }
    #[inline(always)]
    fn saturating_abs(self) -> Self {
        Self(map_array(&self.0, T::saturating_abs))
    }
    #[inline(always)]
    fn saturating_neg(self) -> Self {
        Self(map_array(&self.0, T::saturating_neg))
    }

    #[inline(always)]
    fn rol(self, count: Self) -> Self {
        Self(zip_map_array(&self.0, &count.0, T::rol))
    }
    #[inline(always)]
    fn ror(self, count: Self) -> Self {
        Self(zip_map_array(&self.0, &count.0, T::ror))
    }

    #[inline(always)]
    fn shl_same(self, count: usize) -> Self {
        Self(map_array(
            &self.0,
            #[inline(always)]
            |m| m.shl_same(count),
        ))
    }
    #[inline(always)]
    fn shr_same(self, count: usize) -> Self {
        Self(map_array(
            &self.0,
            #[inline(always)]
            |m| m.shr_same(count),
        ))
    }
    #[inline(always)]
    fn rol_same(self, count: usize) -> Self {
        Self(map_array(
            &self.0,
            #[inline(always)]
            |m| m.rol_same(count),
        ))
    }
    #[inline(always)]
    fn ror_same(self, count: usize) -> Self {
        Self(map_array(
            &self.0,
            #[inline(always)]
            |m| m.ror_same(count),
        ))
    }

    #[inline(always)]
    fn popcount(self) -> Self {
        Self(map_array(&self.0, T::popcount))
    }
    #[inline(always)]
    fn clz(self) -> Self {
        Self(map_array(&self.0, T::clz))
    }
    #[inline(always)]
    fn ctz(self) -> Self {
        Self(map_array(&self.0, T::ctz))
    }
}

impl<T: IntSimdTrait, const REPEAT: usize, const NEW_N: usize> ops::BitAnd
    for SimdConcated<T, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, <T as ops::BitAnd>::bitand))
    }
}
impl<T: IntSimdTrait, const REPEAT: usize, const NEW_N: usize> ops::BitOr
    for SimdConcated<T, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, <T as ops::BitOr>::bitor))
    }
}
impl<T: IntSimdTrait, const REPEAT: usize, const NEW_N: usize> ops::BitXor
    for SimdConcated<T, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, <T as ops::BitXor>::bitxor))
    }
}
impl<T: IntSimdTrait, const REPEAT: usize, const NEW_N: usize> ops::Not
    for SimdConcated<T, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        Self(map_array(&self.0, <T as ops::Not>::not))
    }
}
impl<T: IntSimdTrait, const REPEAT: usize, const NEW_N: usize> ops::Shl
    for SimdConcated<T, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn shl(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, <T as ops::Shl>::shl))
    }
}
impl<T: IntSimdTrait, const REPEAT: usize, const NEW_N: usize> ops::Shr
    for SimdConcated<T, REPEAT, NEW_N>
{
    type Output = Self;
    #[inline(always)]
    fn shr(self, rhs: Self) -> Self {
        Self(zip_map_array(&self.0, &rhs.0, <T as ops::Shr>::shr))
    }
}

impl_for_simd_common_without_scalar_op!(
    SimdConcated [T, REPEAT, NEW_N],
    [T: CommonSimdTrait, const REPEAT: usize, const NEW_N: usize]
    []
);
impl_for_simd_int_without_scalar_op!(
    SimdConcated [T, REPEAT, NEW_N],
    [T: CommonSimdTrait, const REPEAT: usize, const NEW_N: usize]
    [T: IntSimdTrait]
);
impl_for_simd_float_without_scalar_op!(
    SimdConcated [T, REPEAT, NEW_N],
    [T: CommonSimdTrait, const REPEAT: usize, const NEW_N: usize]
    [T: FloatSimdTrait]
);

mod widen_narrow {
    use super::*;
    use crate::generic::{UnitSimd, UnitSimdDetect};
    use crate::traits::{
        NarrowableNumTrait, NarrowableSimdTrait, WidenableNumTrait, WidenableSimdTrait,
    };

    macro_rules! impl_widen {
        ($repeat: literal, $new_n: literal) => {
            impl<T: WidenableSimdTrait> WidenableSimdTrait for SimdConcated<T, $repeat, $new_n> {
                type WidenedSimd = SimdConcated<T::WidenedSimd, $repeat, { $new_n / 2 }>;
                fn widen_lower(self) -> Self::WidenedSimd {
                    unsafe {
                        MaybeUninitArrayLike::from_fn(
                            #[inline(always)]
                            |i| {
                                let m = self.0.get_unchecked(i >> 1);
                                if (i & 1) == 0 {
                                    m.widen_lower()
                                } else {
                                    m.widen_higher()
                                }
                            },
                        )
                        .assume_init()
                    }
                }
                fn widen_higher(self) -> Self::WidenedSimd {
                    unsafe {
                        MaybeUninitArrayLike::from_fn(
                            #[inline(always)]
                            |i| {
                                let m = self.0.get_unchecked((i >> 1) + const { $repeat / 2 });
                                if (i & 1) == 0 {
                                    m.widen_lower()
                                } else {
                                    m.widen_higher()
                                }
                            },
                        )
                        .assume_init()
                    }
                }
            }
        };
        ($repeat: literal, [$($new_n: literal),*]) => {
            $(impl_widen!($repeat, $new_n);)*
        };
        ($(($repeat: literal, $new_n_list: tt)),*) => {
            $(impl_widen!($repeat, $new_n_list);)*
        };
    }
    impl_widen!(
        (2, [4, 8, 16, 32, 64]),
        (4, [8, 16, 32, 64]),
        (8, [16, 32, 64]),
        (16, [32, 64]),
        (32, [64])
    );

    macro_rules! impl_unit_widen {
        ($n: literal) => {
            impl<T: CommonSimdTrait> WidenableSimdTrait for SimdConcated<T, $n, $n>
            where
                T::Scalar: WidenableNumTrait + UnitSimdDetect<T::Scalar>,
                <T::Scalar as WidenableNumTrait>::Widened:
                    UnitSimdDetect<<T::Scalar as WidenableNumTrait>::Widened>,
            {
                type WidenedSimd = SimdConcated<
                    UnitSimd<<T::Scalar as WidenableNumTrait>::Widened>,
                    { $n / 2 },
                    { $n / 2 },
                >;
                fn widen_lower(self) -> Self::WidenedSimd {
                    unsafe {
                        MaybeUninitArrayLike::from_fn(
                            #[inline(always)]
                            |i| self[i].widen(),
                        )
                        .assume_init()
                    }
                }
                fn widen_higher(self) -> Self::WidenedSimd {
                    unsafe {
                        MaybeUninitArrayLike::from_fn(
                            #[inline(always)]
                            |i| self[i + const { $n / 2 }].widen(),
                        )
                        .assume_init()
                    }
                }
            }
        };
        ($($n: literal),*) => {
            $(impl_unit_widen!($n);)*
        };
    }
    impl_unit_widen!(2, 4, 8, 16, 32, 64, 128);

    macro_rules! impl_narrow {
        ($repeat: literal, $new_n: literal) => {
            impl<T: NarrowableSimdTrait> NarrowableSimdTrait for SimdConcated<T, $repeat, $new_n> {
                type NarrowedSimd = SimdConcated<T::NarrowedSimd, $repeat, { $new_n * 2 }>;
                fn narrow_combine(self, other: Self) -> Self::NarrowedSimd {
                    unsafe {
                        MaybeUninitArrayLike::from_fn(
                            #[inline(always)]
                            |i| {
                                if i < const { $repeat / 2 } {
                                    (self.0.get_unchecked(i + i))
                                        .narrow_combine(*self.0.get_unchecked(i + i + 1))
                                } else {
                                    let i = i - const { $repeat / 2 };
                                    (other.0.get_unchecked(i + i))
                                        .narrow_combine(*other.0.get_unchecked(i + i + 1))
                                }
                            },
                        )
                        .assume_init()
                    }
                }
                fn saturating_narrow_combine(self, other: Self) -> Self::NarrowedSimd {
                    unsafe {
                        MaybeUninitArrayLike::from_fn(
                            #[inline(always)]
                            |i| {
                                if i < const { $repeat / 2 } {
                                    (self.0.get_unchecked(i + i))
                                        .saturating_narrow_combine(*self.0.get_unchecked(i + i + 1))
                                } else {
                                    let i = i - const { $repeat / 2 };
                                    (other.0).get_unchecked(i + i).saturating_narrow_combine(
                                        *other.0.get_unchecked(i + i + 1),
                                    )
                                }
                            },
                        )
                        .assume_init()
                    }
                }
            }
        };
        ($repeat: literal, [$($new_n: literal),*]) => {
            $(impl_narrow!($repeat, $new_n);)*
        };
        ($(($repeat: literal, $new_n_list: tt)),*) => {
            $(impl_narrow!($repeat, $new_n_list);)*
        };
    }
    impl_narrow!(
        (2, [4, 8, 16, 32]),
        (4, [8, 16, 32]),
        (8, [16, 32]),
        (16, [32])
    );

    macro_rules! impl_unit_narrow {
        ($n: literal) => {
            impl<T: CommonSimdTrait> NarrowableSimdTrait for SimdConcated<T, $n, $n>
            where
                T::Scalar: NarrowableNumTrait + UnitSimdDetect<T::Scalar>,
                <T::Scalar as NarrowableNumTrait>::Narrowed:
                    UnitSimdDetect<<T::Scalar as NarrowableNumTrait>::Narrowed>,
            {
                type NarrowedSimd = SimdConcated<
                    UnitSimd<<T::Scalar as NarrowableNumTrait>::Narrowed>,
                    { $n * 2 },
                    { $n * 2 },
                >;
                fn narrow_combine(self, other: Self) -> Self::NarrowedSimd {
                    unsafe {
                        MaybeUninitArrayLike::from_fn(
                            #[inline(always)]
                            |i| {
                                if i < $n {
                                    self[i].narrow()
                                } else {
                                    other[i.unchecked_sub($n)].narrow()
                                }
                            },
                        )
                        .assume_init()
                    }
                }
                fn saturating_narrow_combine(self, other: Self) -> Self::NarrowedSimd {
                    unsafe {
                        MaybeUninitArrayLike::from_fn(
                            #[inline(always)]
                            |i| {
                                if i < $n {
                                    self[i].saturating_narrow()
                                } else {
                                    other[i.unchecked_sub($n)].saturating_narrow()
                                }
                            },
                        )
                        .assume_init()
                    }
                }
            }
        };
        ($($n: literal),*) => {
            $(impl_unit_narrow!($n);)*
        };
    }
    impl_unit_narrow!(1, 2, 4, 8, 16, 32);
}

impl<T: FloatTransmutableSimdTrait, const REPEAT: usize, const NEW_N: usize>
    FloatTransmutableSimdTrait for SimdConcated<T, REPEAT, NEW_N>
{
    type FloatSimd = SimdConcated<T::FloatSimd, REPEAT, NEW_N>;
    #[inline(always)]
    fn transmute_float(self) -> Self::FloatSimd {
        SimdConcated::<T::FloatSimd, REPEAT, NEW_N>(map_array(&self.0, T::transmute_float))
    }
}
