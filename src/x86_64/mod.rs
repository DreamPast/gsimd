use crate::IntSimdTrait;

mod macros;

/// SIMD types using the AVX2 instruction set.
pub mod avx2;
/// SIMD types using the AVX-512 instruction set.
pub mod avx512;
/// SIMD types using SSE (baseline x86_64).
pub mod sse;

const FPCLASS_QNAN: i32 = 0x01;
const FPCLASS_POS_ZERO: i32 = 0x02;
const FPCLASS_NEG_ZERO: i32 = 0x04;
const FPCLASS_POS_INF: i32 = 0x08;
const FPCLASS_NEG_INF: i32 = 0x10;
const FPCLASS_DENORMAL: i32 = 0x20;
// const FPCLASS_NEGATIVE: i32 = 0x40;
const FPCLASS_SNAN: i32 = 0x80;

pub trait I32ShiftConstSimdTrait: IntSimdTrait
where
    Self::IntSimd: I32ShiftConstSimdTrait,
    Self::UintSimd: I32ShiftConstSimdTrait,
{
    fn shl_same_const<const COUNT: i32>(self) -> Self;
    fn shr_same_const<const COUNT: i32>(self) -> Self;
    fn rol_same_const<const COUNT: i32>(self) -> Self {
        debug_assert!(
            COUNT >= 0 && (COUNT as usize) < const { core::mem::size_of::<Self::Scalar>() * 8 }
        );
        if COUNT == 0 {
            self
        } else {
            let lo: Self = unsafe {
                core::mem::transmute_copy(&self.transmute_uint().shr_same(
                    const { core::mem::size_of::<Self::Scalar>() * 8 } - (COUNT as usize),
                ))
            };
            self.shl_same_const::<COUNT>() | lo
        }
    }
    fn ror_same_const<const COUNT: i32>(self) -> Self {
        debug_assert!(
            COUNT >= 0 && (COUNT as usize) < const { core::mem::size_of::<Self::Scalar>() * 8 }
        );
        if COUNT == 0 {
            self
        } else {
            let lo: Self = unsafe {
                core::mem::transmute_copy(&self.transmute_uint().shr_same_const::<COUNT>())
            };
            let hi = self
                .shl_same(const { core::mem::size_of::<Self::Scalar>() * 8 } - (COUNT as usize));
            lo | hi
        }
    }
}

pub trait U32ShiftConstSimdTrait: IntSimdTrait
where
    Self::IntSimd: U32ShiftConstSimdTrait,
    Self::UintSimd: U32ShiftConstSimdTrait,
{
    fn shl_same_const<const COUNT: u32>(self) -> Self;
    fn shr_same_const<const COUNT: u32>(self) -> Self;
    fn rol_same_const<const COUNT: u32>(self) -> Self {
        debug_assert!((COUNT as usize) < const { core::mem::size_of::<Self::Scalar>() * 8 });
        if COUNT == 0 {
            self
        } else {
            let lo: Self = unsafe {
                core::mem::transmute_copy(&self.transmute_uint().shr_same(
                    const { core::mem::size_of::<Self::Scalar>() * 8 } - (COUNT as usize),
                ))
            };
            self.shl_same_const::<COUNT>() | lo
        }
    }
    fn ror_same_const<const COUNT: u32>(self) -> Self {
        debug_assert!((COUNT as usize) < const { core::mem::size_of::<Self::Scalar>() * 8 });
        if COUNT == 0 {
            self
        } else {
            let lo: Self = unsafe {
                core::mem::transmute_copy(&self.transmute_uint().shr_same_const::<COUNT>())
            };
            let hi = self
                .shl_same(const { core::mem::size_of::<Self::Scalar>() * 8 } - (COUNT as usize));
            lo | hi
        }
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vl"
))]
mod avx512_detect {
    use super::{avx512, sse};
    expand_detect!(16, 64, sse::Int8x16, avx512::Int8x32, avx512::Int8x64);
    expand_detect!(8, 32, sse::Int16x8, avx512::Int16x16, avx512::Int16x32);
    expand_detect!(4, 16, sse::Int32x4, avx512::Int32x8, avx512::Int32x16);
    expand_detect!(2, 8, sse::Int64x2, avx512::Int64x4, avx512::Int64x8);

    expand_detect!(16, 64, sse::Uint8x16, avx512::Uint8x32, avx512::Uint8x64);
    expand_detect!(8, 32, sse::Uint16x8, avx512::Uint16x16, avx512::Uint16x32);
    expand_detect!(4, 16, sse::Uint32x4, avx512::Uint32x8, avx512::Uint32x16);
    expand_detect!(2, 8, sse::Uint64x2, avx512::Uint64x4, avx512::Uint64x8);

    expand_detect!(4, 16, sse::Float32x4, avx512::Float32x8, avx512::Float32x16);
    expand_detect!(2, 8, sse::Float64x2, avx512::Float64x4, avx512::Float64x8);
}

#[cfg(not(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vl"
)))]
#[cfg(target_feature = "avx2")]
mod avx2_detect {
    use super::{avx2, sse};

    expand_detect!(16, 32, sse::Int8x16, avx2::Int8x32);
    expand_detect!(8, 16, sse::Int16x8, avx2::Int16x16);
    expand_detect!(4, 8, sse::Int32x4, avx2::Int32x8);
    expand_detect!(2, 4, sse::Int64x2, avx2::Int64x4);

    expand_detect!(16, 32, sse::Uint8x16, avx2::Uint8x32);
    expand_detect!(8, 16, sse::Uint16x8, avx2::Uint16x16);
    expand_detect!(4, 8, sse::Uint32x4, avx2::Uint32x8);
    expand_detect!(2, 4, sse::Uint64x2, avx2::Uint64x4);

    expand_detect!(4, 8, sse::Float32x4, avx2::Float32x8);
    expand_detect!(2, 4, sse::Float64x2, avx2::Float64x4);
}

#[cfg(not(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vl"
)))]
#[cfg(not(target_feature = "avx2"))]
#[cfg(target_feature = "sse4.1")]
mod sse_detect {
    use super::sse;

    expand_detect!(16, 16, sse::Int8x16);
    expand_detect!(8, 8, sse::Int16x8);
    expand_detect!(4, 4, sse::Int32x4);
    expand_detect!(2, 2, sse::Int64x2);

    expand_detect!(16, 16, sse::Uint8x16);
    expand_detect!(8, 8, sse::Uint16x8);
    expand_detect!(4, 4, sse::Uint32x4);
    expand_detect!(2, 2, sse::Uint64x2);

    expand_detect!(4, 4, sse::Float32x4);
    expand_detect!(2, 2, sse::Float64x2);
}

#[cfg(not(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vl"
)))]
#[cfg(not(target_feature = "avx2"))]
#[cfg(not(target_feature = "sse4.1"))]
fallback_detect!();
