macro_rules! wasm_shuffle_control {
    ($indices:expr, 16) => {
        core::arch::wasm32::v128_and($indices, core::arch::wasm32::i8x16_splat(15))
    };
    ($indices:expr, 8) => {{
        let local = core::arch::wasm32::v128_and($indices, core::arch::wasm32::i16x8_splat(7));
        let base = core::arch::wasm32::i16x8_mul(
            core::arch::wasm32::i16x8_shl(local, 1),
            core::arch::wasm32::i16x8_splat(0x0101),
        );
        core::arch::wasm32::i8x16_add(
            base,
            core::arch::wasm32::i8x16(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1),
        )
    }};
    ($indices:expr, 4) => {{
        let local = core::arch::wasm32::v128_and($indices, core::arch::wasm32::i32x4_splat(3));
        let base = core::arch::wasm32::i32x4_mul(
            core::arch::wasm32::i32x4_shl(local, 2),
            core::arch::wasm32::i32x4_splat(0x0101_0101),
        );
        core::arch::wasm32::i8x16_add(
            base,
            core::arch::wasm32::i8x16(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3),
        )
    }};
    ($indices:expr, 2) => {{
        let local = core::arch::wasm32::v128_and($indices, core::arch::wasm32::i64x2_splat(1));
        let lane1_mask = core::arch::wasm32::i64x2_eq(local, core::arch::wasm32::i64x2_splat(1));
        let lane0 = core::arch::wasm32::i8x16(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7);
        let lane1 =
            core::arch::wasm32::i8x16(8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15);
        core::arch::wasm32::v128_bitselect(lane1, lane0, lane1_mask)
    }};
}
pub(in crate::wasm32::simd128) use wasm_shuffle_control;

macro_rules! wasm_shuffle_rhs_mask {
    ($indices:expr, 16) => {
        core::arch::wasm32::i8x16_gt($indices, core::arch::wasm32::i8x16_splat(15))
    };
    ($indices:expr, 8) => {
        core::arch::wasm32::i16x8_gt($indices, core::arch::wasm32::i16x8_splat(7))
    };
    ($indices:expr, 4) => {
        core::arch::wasm32::i32x4_gt($indices, core::arch::wasm32::i32x4_splat(3))
    };
    ($indices:expr, 2) => {
        core::arch::wasm32::i64x2_gt($indices, core::arch::wasm32::i64x2_splat(1))
    };
}
pub(in crate::wasm32::simd128) use wasm_shuffle_rhs_mask;

macro_rules! wasm_shuffle {
    ($value:expr, $indices:expr, $lanes:tt) => {{
        let control = $crate::wasm32::simd128::macros::wasm_shuffle_control!($indices, $lanes);
        core::arch::wasm32::i8x16_swizzle($value, control)
    }};
}
pub(in crate::wasm32::simd128) use wasm_shuffle;

macro_rules! wasm_shuffle_between {
    ($lhs:expr, $indices:expr, $rhs:expr, $lanes:tt) => {{
        let control = $crate::wasm32::simd128::macros::wasm_shuffle_control!($indices, $lanes);
        let lhs = core::arch::wasm32::i8x16_swizzle($lhs, control);
        let rhs = core::arch::wasm32::i8x16_swizzle($rhs, control);
        let rhs_mask = $crate::wasm32::simd128::macros::wasm_shuffle_rhs_mask!($indices, $lanes);
        core::arch::wasm32::v128_bitselect(rhs, lhs, rhs_mask)
    }};
}
pub(in crate::wasm32::simd128) use wasm_shuffle_between;

macro_rules! shuffle_self_reverse {
    ($shuffle:ident, 2, $v:expr) => {
        $shuffle::<1, 0>($v, $v)
    };
    ($shuffle:ident, 4, $v:expr) => {
        $shuffle::<3, 2, 1, 0>($v, $v)
    };
    ($shuffle:ident, 8, $v:expr) => {
        $shuffle::<7, 6, 5, 4, 3, 2, 1, 0>($v, $v)
    };
    ($shuffle:ident, 16, $v:expr) => {
        $shuffle::<15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0>($v, $v)
    };
}

macro_rules! wasm_rotate_left_const {
    ($shuffle:ident, 2, $v:expr, $off:expr) => {
        match $off {
            0 => $v,
            _ => $shuffle::<1, 0>($v, $v),
        }
    };
    ($shuffle:ident, 4, $v:expr, $off:expr) => {
        match $off {
            0 => $v,
            1 => $shuffle::<1, 2, 3, 0>($v, $v),
            2 => $shuffle::<2, 3, 0, 1>($v, $v),
            _ => $shuffle::<3, 0, 1, 2>($v, $v),
        }
    };
    ($shuffle:ident, 8, $v:expr, $off:expr) => {
        match $off {
            0 => $v,
            1 => $shuffle::<1, 2, 3, 4, 5, 6, 7, 0>($v, $v),
            2 => $shuffle::<2, 3, 4, 5, 6, 7, 0, 1>($v, $v),
            3 => $shuffle::<3, 4, 5, 6, 7, 0, 1, 2>($v, $v),
            4 => $shuffle::<4, 5, 6, 7, 0, 1, 2, 3>($v, $v),
            5 => $shuffle::<5, 6, 7, 0, 1, 2, 3, 4>($v, $v),
            6 => $shuffle::<6, 7, 0, 1, 2, 3, 4, 5>($v, $v),
            _ => $shuffle::<7, 0, 1, 2, 3, 4, 5, 6>($v, $v),
        }
    };
    ($shuffle:ident, 16, $v:expr, $off:expr) => {
        match $off {
            0 => $v,
            1 => $shuffle::<1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0>($v, $v),
            2 => $shuffle::<2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1>($v, $v),
            3 => $shuffle::<3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2>($v, $v),
            4 => $shuffle::<4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3>($v, $v),
            5 => $shuffle::<5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4>($v, $v),
            6 => $shuffle::<6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5>($v, $v),
            7 => $shuffle::<7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6>($v, $v),
            8 => $shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>($v, $v),
            9 => $shuffle::<9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8>($v, $v),
            10 => $shuffle::<10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9>($v, $v),
            11 => $shuffle::<11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10>($v, $v),
            12 => $shuffle::<12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11>($v, $v),
            13 => $shuffle::<13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12>($v, $v),
            14 => $shuffle::<14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13>($v, $v),
            _ => $shuffle::<15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>($v, $v),
        }
    };
}

macro_rules! wasm_rotate_right_const {
    ($shuffle:ident, $lanes:tt, $v:expr, $off:expr) => {
        $crate::wasm32::simd128::macros::wasm_rotate_left_const!(
            $shuffle,
            $lanes,
            $v,
            ($lanes - $off) % $lanes
        )
    };
}

macro_rules! shuffle_interleave_lo {
    ($shuffle:ident, 2, $a:expr, $b:expr) => {
        $shuffle::<0, 2>($a, $b)
    };
    ($shuffle:ident, 4, $a:expr, $b:expr) => {
        $shuffle::<0, 4, 1, 5>($a, $b)
    };
    ($shuffle:ident, 8, $a:expr, $b:expr) => {
        $shuffle::<0, 8, 1, 9, 2, 10, 3, 11>($a, $b)
    };
    ($shuffle:ident, 16, $a:expr, $b:expr) => {
        $shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>($a, $b)
    };
}

macro_rules! shuffle_interleave_hi {
    ($shuffle:ident, 2, $a:expr, $b:expr) => {
        $shuffle::<1, 3>($a, $b)
    };
    ($shuffle:ident, 4, $a:expr, $b:expr) => {
        $shuffle::<2, 6, 3, 7>($a, $b)
    };
    ($shuffle:ident, 8, $a:expr, $b:expr) => {
        $shuffle::<4, 12, 5, 13, 6, 14, 7, 15>($a, $b)
    };
    ($shuffle:ident, 16, $a:expr, $b:expr) => {
        $shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>($a, $b)
    };
}

macro_rules! shuffle_deinterleave_a {
    ($shuffle:ident, 2, $lo:expr, $hi:expr) => {
        $shuffle::<0, 2>($lo, $hi)
    };
    ($shuffle:ident, 4, $lo:expr, $hi:expr) => {
        $shuffle::<0, 2, 4, 6>($lo, $hi)
    };
    ($shuffle:ident, 8, $lo:expr, $hi:expr) => {
        $shuffle::<0, 2, 4, 6, 8, 10, 12, 14>($lo, $hi)
    };
    ($shuffle:ident, 16, $lo:expr, $hi:expr) => {
        $shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>($lo, $hi)
    };
}

macro_rules! shuffle_deinterleave_b {
    ($shuffle:ident, 2, $lo:expr, $hi:expr) => {
        $shuffle::<1, 3>($lo, $hi)
    };
    ($shuffle:ident, 4, $lo:expr, $hi:expr) => {
        $shuffle::<1, 3, 5, 7>($lo, $hi)
    };
    ($shuffle:ident, 8, $lo:expr, $hi:expr) => {
        $shuffle::<1, 3, 5, 7, 9, 11, 13, 15>($lo, $hi)
    };
    ($shuffle:ident, 16, $lo:expr, $hi:expr) => {
        $shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>($lo, $hi)
    };
}

pub(in crate::wasm32::simd128) use shuffle_deinterleave_a;
pub(in crate::wasm32::simd128) use shuffle_deinterleave_b;
pub(in crate::wasm32::simd128) use shuffle_interleave_hi;
pub(in crate::wasm32::simd128) use shuffle_interleave_lo;
pub(in crate::wasm32::simd128) use shuffle_self_reverse;
pub(in crate::wasm32::simd128) use wasm_rotate_left_const;
pub(in crate::wasm32::simd128) use wasm_rotate_right_const;
