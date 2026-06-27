mod simd128;

#[cfg(target_feature = "simd128")]
mod detect {
    use super::simd128::*;

    expand_detect!(16, 16, Int8x16);
    expand_detect!(8, 8, Int16x8);
    expand_detect!(4, 4, Int32x4);
    expand_detect!(2, 2, Int64x2);

    expand_detect!(16, 16, Uint8x16);
    expand_detect!(8, 8, Uint16x8);
    expand_detect!(4, 4, Uint32x4);
    expand_detect!(2, 2, Uint64x2);

    expand_detect!(4, 4, Float32x4);
    expand_detect!(2, 2, Float64x2);
}

#[cfg(not(target_feature = "simd128"))]
fallback_detect!();
