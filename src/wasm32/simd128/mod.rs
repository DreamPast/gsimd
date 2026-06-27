use core::arch::wasm32::v128;

mod macros;
mod mask;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Int8x16(v128);
impl_from_internal!(Int8x16, v128);
mod i8x16;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Int16x8(v128);
impl_from_internal!(Int16x8, v128);
mod i16x8;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Int32x4(v128);
impl_from_internal!(Int32x4, v128);
mod i32x4;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Int64x2(v128);
impl_from_internal!(Int64x2, v128);
mod i64x2;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Uint8x16(v128);
impl_from_internal!(Uint8x16, v128);
mod u8x16;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Uint16x8(v128);
impl_from_internal!(Uint16x8, v128);
mod u16x8;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Uint32x4(v128);
impl_from_internal!(Uint32x4, v128);
mod u32x4;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Uint64x2(v128);
impl_from_internal!(Uint64x2, v128);
mod u64x2;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Float32x4(v128);
impl_from_internal!(Float32x4, v128);
mod f32x4;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Float64x2(v128);
impl_from_internal!(Float64x2, v128);
mod f64x2;
