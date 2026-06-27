#![allow(unused_macros)]

mod common;
mod float;
mod narrow;
mod shuffle;
mod sint;
mod uint;

pub(super) use common::{
    _impl_arith, _impl_bitop, _impl_compare, wasm_avg_ceil_unsigned, wasm_bitselect, wasm_popcount,
    wasm_shl_same, wasm_shr_same, wasm_shr_same_bits,
};
pub(super) use float::impl_wasm_float;
pub(super) use narrow::{impl_wasm_narrow, wasm_trunc_narrow};
pub(super) use shuffle::{
    shuffle_deinterleave_a, shuffle_deinterleave_b, shuffle_interleave_hi, shuffle_interleave_lo,
    shuffle_self_reverse, wasm_rotate_left_const, wasm_rotate_right_const, wasm_shuffle,
    wasm_shuffle_between, wasm_shuffle_control, wasm_shuffle_rhs_mask,
};
pub(super) use sint::{impl_wasm_sint, wasm_saturating_signed};
pub(super) use uint::{impl_wasm_uint, wasm_saturating_unsigned};
