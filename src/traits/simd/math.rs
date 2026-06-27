use crate::FloatSimdTrait;

pub trait Float32MathSimdTrait: FloatSimdTrait<Scalar = f32> {}
impl<T: FloatSimdTrait<Scalar = f32>> Float32MathSimdTrait for T {}

pub trait Float64MathSimdTrait: FloatSimdTrait<Scalar = f64> {}
impl<T: FloatSimdTrait<Scalar = f64>> Float64MathSimdTrait for T {}
