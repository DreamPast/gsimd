use core::arch::aarch64::*;

mod macros;
mod mask;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Int8x16(int8x16_t);
impl_from_internal!(Int8x16, int8x16_t);
mod i8x16;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Int16x8(int16x8_t);
impl_from_internal!(Int16x8, int16x8_t);
mod i16x8;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Int32x4(int32x4_t);
impl_from_internal!(Int32x4, int32x4_t);
mod i32x4;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Int64x2(int64x2_t);
impl_from_internal!(Int64x2, int64x2_t);
mod i64x2;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Uint8x16(uint8x16_t);
impl_from_internal!(Uint8x16, uint8x16_t);
mod u8x16;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Uint16x8(uint16x8_t);
impl_from_internal!(Uint16x8, uint16x8_t);
mod u16x8;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Uint32x4(uint32x4_t);
impl_from_internal!(Uint32x4, uint32x4_t);
mod u32x4;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Uint64x2(uint64x2_t);
impl_from_internal!(Uint64x2, uint64x2_t);
mod u64x2;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Float32x4(float32x4_t);
impl_from_internal!(Float32x4, float32x4_t);
mod f32x4;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Float64x2(float64x2_t);
impl_from_internal!(Float64x2, float64x2_t);
mod f64x2;
