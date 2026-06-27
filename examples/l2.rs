use std::iter::repeat_with;

use gsimd::prelude::*;
use rand::{distr::StandardUniform, random};

pub fn rand_simd<Simd: CommonSimdTrait>(n: usize) -> Vec<Simd>
where
    StandardUniform: rand::distr::Distribution<<Simd as gsimd::traits::CommonSimdTrait>::Scalar>,
{
    repeat_with(|| Simd::from_fn(|_| random()))
        .take(n)
        .collect()
}

pub fn main() {
    type Simd = gsimd::SimdMax<f32>;

    let n = 1000_000 / Simd::LANES * Simd::LANES;
    let a = rand_simd::<Simd>(n);
    let b = rand_simd::<Simd>(n);

    let simd_result = a.iter().zip(&b).fold(0.0, |acc, (lv, rv)| {
        let diff = *lv - *rv;
        acc + (diff * diff).reduce_add()
    });
    let ord_result = a.iter().zip(&b).fold(0.0, |acc, (lv, rv)| {
        let mut r = 0.0;
        for (x, y) in lv.into_iter().zip(rv) {
            let diff = *x - *y;
            r += diff * diff;
        }
        acc + r
    });
    let result = a
        .as_scalar_slice()
        .iter()
        .zip(b.as_scalar_slice())
        .fold(0.0, |acc, (lv, rv)| {
            let diff = *lv - *rv;
            acc + diff * diff
        });

    println!("Simd results: {}", simd_result.sqrt());
    println!("Scalar results (same order): {}", ord_result.sqrt());
    println!("Scalar results: {}", result.sqrt());
}
