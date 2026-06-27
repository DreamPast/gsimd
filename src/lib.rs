//! SIMD abstraction layer for Rust.
//!
//! `gsimd` provides a unified trait-based interface that abstracts over
//! platform-specific SIMD intrinsics, giving you lane-wise arithmetic, fused
//! multiply-add, masked operations, reductions, permutations, and more —
//! without writing any platform-specific code yourself.
//!
//! # Supported platforms
//!
//! | Target         | Backend                |
//! |----------------|------------------------|
//! | `x86_64`       | SSE 4.1, AVX2, AVX-512 |
//! | `aarch64`      | NEON                   |
//! | `wasm32`       | simd128                |
//! | Other targets  | Generic fallback       |
//!
//! # Feature flags
//!
//! By default the crate is `no_std` and does not depend on `std`. The `no_std`
//! feature is always active; when enabled, floating-point math functions
//! (truncation, rounding, FMA, etc.) are provided by `libm`.
//!
//! Enabling `force_fallback` skips all platform-specific SIMD backends and uses
//! the generic scalar implementation, even on targets with native SIMD support.
//!
//! # Quick start
//!
//! ```rust
//! use gsimd::prelude::*;
//!
//! let a = Simd::<f32, 8>::splat(2.0);
//! let b = Simd::<f32, 8>::iota();      // [0.0, 1.0, …, 7.0]
//!
//! // Fused multiply-add: a * b + 1
//! let c = a.mul_add(b, Simd::<f32, 8>::one());
//!
//! // Zero-masked addition: add a only where b >= 4.0
//! let mask = b.simd_ge(Simd::<f32, 8>::splat(4.0));
//! let d = c.maskz_add(mask, a);
//! assert_eq!(d[6], c[6] + a[6]);
//! assert_eq!(d[1], 0.0);
//!
//! // Sum reduction
//! let sum: f32 = d.reduce_add();
//! println!("sum = {}", sum);
//! ```

#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[macro_use]
mod util;

/// Common SIMD traits and scalar traits.
pub mod traits;
pub use traits::*;

/// SIMD mask types and the [`MaskTrait`] trait.
pub mod mask;
pub use mask::MaskTrait;

/// Generic (platform-agnostic) SIMD types.
pub mod generic;

#[cfg(not(target_arch = "wasm32"))]
#[cfg(not(target_arch = "x86_64"))]
#[cfg(not(target_arch = "aarch64"))]
#[cfg(not(feature = "force_fallback"))]
fallback_detect!();
/// AArch64 SIMD implementation (NEON).
#[cfg(target_arch = "aarch64")]
#[cfg(not(feature = "force_fallback"))]
pub mod aarch64;
/// WebAssembly SIMD implementation (wasm32).
#[cfg(target_arch = "wasm32")]
#[cfg(not(feature = "force_fallback"))]
pub mod wasm32;
/// x86\_64 SIMD implementation (SSE, AVX2, AVX-512).
#[cfg(target_arch = "x86_64")]
#[cfg(not(feature = "force_fallback"))]
pub mod x86_64;

#[cfg(feature = "force_fallback")]
fallback_detect!();

mod detect;
pub use detect::*;

/// Convenient re-exports of the most commonly used items.
pub mod prelude {
    pub use crate::{AsMutScalarSlice, AsScalarSlice};
    pub use crate::{CommonSimdTrait, FloatSimdTrait, IntSimdTrait};
    pub use crate::{
        Float32MathSimdTrait, Float64MathSimdTrait, FloatTransmutableSimdTrait,
        NarrowableSimdTrait, WidenableSimdTrait,
    };
    pub use crate::{Simd, SimdMax};
}
