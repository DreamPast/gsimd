use core::arch::x86_64::*;

mod mask;
use mask::*;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Int8x16(__m128i);
impl_from_internal!(Int8x16, __m128i);
mod i8x16;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Int16x8(__m128i);
impl_from_internal!(Int16x8, __m128i);
mod i16x8;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Int32x4(__m128i);
impl_from_internal!(Int32x4, __m128i);
mod i32x4;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Int64x2(__m128i);
impl_from_internal!(Int64x2, __m128i);
mod i64x2;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Uint8x16(__m128i);
impl_from_internal!(Uint8x16, __m128i);
mod u8x16;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Uint16x8(__m128i);
impl_from_internal!(Uint16x8, __m128i);
mod u16x8;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Uint32x4(__m128i);
impl_from_internal!(Uint32x4, __m128i);
mod u32x4;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Uint64x2(__m128i);
impl_from_internal!(Uint64x2, __m128i);
mod u64x2;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Float32x4(__m128);
impl_from_internal!(Float32x4, __m128);
mod f32x4;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Float64x2(__m128d);
impl_from_internal!(Float64x2, __m128d);
mod f64x2;
