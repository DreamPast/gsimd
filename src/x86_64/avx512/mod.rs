use core::arch::x86_64::*;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Int8x64(__m512i);
impl_from_internal!(Int8x64, __m512i);
mod i8x64;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Int8x32(__m256i);
impl_from_internal!(Int8x32, __m256i);
mod i8x32;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Int16x32(__m512i);
impl_from_internal!(Int16x32, __m512i);
mod i16x32;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Int16x16(__m256i);
impl_from_internal!(Int16x16, __m256i);
mod i16x16;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Int32x16(__m512i);
impl_from_internal!(Int32x16, __m512i);
mod i32x16;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Int32x8(__m256i);
impl_from_internal!(Int32x8, __m256i);
mod i32x8;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Int64x8(__m512i);
impl_from_internal!(Int64x8, __m512i);
mod i64x8;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Int64x4(__m256i);
impl_from_internal!(Int64x4, __m256i);
mod i64x4;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Uint8x64(__m512i);
impl_from_internal!(Uint8x64, __m512i);
mod u8x64;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Uint8x32(__m256i);
impl_from_internal!(Uint8x32, __m256i);
mod u8x32;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Uint16x32(__m512i);
impl_from_internal!(Uint16x32, __m512i);
mod u16x32;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Uint16x16(__m256i);
impl_from_internal!(Uint16x16, __m256i);
mod u16x16;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Uint32x16(__m512i);
impl_from_internal!(Uint32x16, __m512i);
mod u32x16;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Uint32x8(__m256i);
impl_from_internal!(Uint32x8, __m256i);
mod u32x8;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Uint64x8(__m512i);
impl_from_internal!(Uint64x8, __m512i);
mod u64x8;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Uint64x4(__m256i);
impl_from_internal!(Uint64x4, __m256i);
mod u64x4;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Float32x16(__m512);
impl_from_internal!(Float32x16, __m512);
mod f32x16;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Float32x8(__m256);
impl_from_internal!(Float32x8, __m256);
mod f32x8;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Float64x8(__m512d);
impl_from_internal!(Float64x8, __m512d);
mod f64x8;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct Float64x4(__m256d);
impl_from_internal!(Float64x4, __m256d);
mod f64x4;
