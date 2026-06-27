use core::arch::x86_64::*;

mod mask;
use mask::*;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Int8x32(__m256i);
impl_from_internal!(Int8x32, __m256i);
mod i8x32;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Int16x16(__m256i);
impl_from_internal!(Int16x16, __m256i);
mod i16x16;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Int32x8(__m256i);
impl_from_internal!(Int32x8, __m256i);
mod i32x8;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Int64x4(__m256i);
impl_from_internal!(Int64x4, __m256i);
mod i64x4;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Uint8x32(__m256i);
impl_from_internal!(Uint8x32, __m256i);
mod u8x32;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Uint16x16(__m256i);
impl_from_internal!(Uint16x16, __m256i);
mod u16x16;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Uint32x8(__m256i);
impl_from_internal!(Uint32x8, __m256i);
mod u32x8;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Uint64x4(__m256i);
impl_from_internal!(Uint64x4, __m256i);
mod u64x4;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Float32x8(__m256);
impl_from_internal!(Float32x8, __m256);
mod f32x8;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Float64x4(__m256d);
impl_from_internal!(Float64x4, __m256d);
mod f64x4;
