use crate::traits::CommonSimdTrait;

/// Resolves the widest native SIMD type available for a given scalar type.
pub trait SimdMaxDetect {
    /// The widest native SIMD type for the implementing scalar.
    type Simd: CommonSimdTrait;
}
/// The widest native SIMD type for scalar `T`.
pub type SimdMax<T> = <T as SimdMaxDetect>::Simd;

/// Resolves a native SIMD type with exactly `N` lanes for a given scalar type.
pub trait SimdDetect<const N: usize> {
    /// A native SIMD type with exactly `N` lanes.
    type Simd: CommonSimdTrait<FixedArray = [<Self::Simd as CommonSimdTrait>::Scalar; N]>;
    /// Whether this SIMD type is a native SIMD type or an emulated fallback.
    const IS_NATIVE: bool;
}
/// A native SIMD vector of `T` with exactly `N` lanes.
pub type Simd<T, const N: usize> = <T as SimdDetect<N>>::Simd;
