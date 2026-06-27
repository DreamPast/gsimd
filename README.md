# gsimd

SIMD abstraction layer for Rust.

`gsimd` provides a unified trait-based interface that abstracts over
platform-specific SIMD intrinsics, giving you lane-wise arithmetic, fused
multiply-add, masked operations, reductions, permutations, and more —
without writing any platform-specific code yourself.

## Supported platforms

| Target        | Backend                |
|---------------|------------------------|
| `x86_64`      | SSE 4.1, AVX2, AVX-512 |
| `wasm32`      | simd128                |
| `aarch64`     | NEON                   |
| Other targets | Generic fallback       |

### Target feature requirements

The available backend depends on the target features enabled for the build.

#### `aarch64`

On `aarch64`, NEON is part of the baseline Rust target configuration, so
`gsimd` can use the NEON backend without any extra compiler flags.

#### `wasm32`

On `wasm32`, WebAssembly SIMD is not enabled unless the `simd128` target
feature is selected. When building for WebAssembly, pass `+simd128` through
`RUSTFLAGS`:

```bash
RUSTFLAGS="-C target-feature=+simd128" cargo build
```

#### `x86_64`

On `x86_64`, Rust's default portable target only assumes SSE2. For the full
SIMD experience on the current machine, you can ask the compiler to use the
features supported by the current CPU:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build
```

Alternatively, enable specific instruction sets explicitly, such as SSE 4.1
and AVX2:

```bash
RUSTFLAGS="-C target-feature=+sse4.1,+avx2" cargo build
```

If these target features are not enabled, `gsimd` falls back to the best
available implementation for the current build configuration.

## Quick start

```rust
use gsimd::prelude::*;

let a = Simd::<f32, 8>::splat(2.0);
let b = Simd::<f32, 8>::iota();      // [0.0, 1.0, …, 7.0]

// Fused multiply-add: a * b + 1
let c = a.mul_add(b, Simd::<f32, 8>::one());

// Zero-masked addition: add a only where b >= 4.0
let mask = b.simd_ge(Simd::<f32, 8>::splat(4.0));
let d = c.maskz_add(mask, a);
assert_eq!(d.as_array()[6], c[6] + a[6]);
assert_eq!(d.as_array()[1], 0.0);

// Sum reduction
let sum: f32 = d.reduce_add();
println!("sum = {}", sum);
```

## Features

| Feature           | Description |
|-------------------|-------------|
| `no_std`          | Enabled by default, the crate does not depend on `std`. Floating-point math functions are provided by `libm` when this feature is active. |
| `force_fallback`  | Skips all platform-specific SIMD backends and forces the use of the generic scalar implementation, even on targets with native SIMD support. |

## Safety and limits

The following inputs are outside the supported contract and must not be used:

- Shift counts greater than or equal to the scalar lane bit width.
- Calling aligned pointer load/store APIs, such as `load_from_ptr_aligned`
  and `store_to_ptr_aligned`, with unaligned memory.
- Any pointer read or write that touches memory outside the valid allocation,
  including masked, gather/scatter, compress-store, and expand-load operations.

## Expected unstable Rust features

`gsimd` is written against stable Rust where possible, but several parts of
the API would become simpler or more complete with currently unstable language
features:

- `#![feature(generic_const_exprs)]`: allows using generic parameters in const
  expressions, which would simplify the parameters needed for vector
  concatenation and related fixed-size operations.
- `#![feature(negative_impls)]`: provide negative trait reasoning for marker-trait
  based exclusion, which would allow `Simd` types containing generic lane types to
  overload scalar binary operations without conflicting with vector-vector overloads.
- `#![feature(const_eval_select)]`: enables const-context-dependent evaluation,
  which would make it possible to expose more operations as `const fn`.

## License

This project is licensed under the [MIT License](LICENSE).
