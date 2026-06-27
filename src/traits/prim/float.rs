use super::*;
use core::ops::Neg;

pub trait FloatTrait: NumTrait + Neg<Output = Self> {
    const NAN: Self;
    const INFINITY: Self;
    const NEG_INFINITY: Self;

    fn is_sign_positive(self) -> bool;
    fn is_sign_negative(self) -> bool;
    fn isnan(self) -> bool;

    #[inline(always)]
    fn ieee_max(self, rhs: Self) -> Self {
        if self.isnan() {
            self
        } else if rhs.isnan() {
            rhs
        } else {
            let x_neg = self.is_sign_negative();
            let y_neg = rhs.is_sign_negative();
            if x_neg != y_neg {
                if x_neg { rhs } else { self }
            } else {
                if self > rhs { self } else { rhs }
            }
        }
    }
    #[inline(always)]
    fn ieee_max_number(self, rhs: Self) -> Self {
        if rhs.isnan() {
            self
        } else if self.isnan() {
            rhs
        } else {
            let x_neg = self.is_sign_negative();
            let y_neg = rhs.is_sign_negative();
            if x_neg != y_neg {
                if x_neg { rhs } else { self }
            } else {
                if self > rhs { self } else { rhs }
            }
        }
    }
    #[inline(always)]
    fn ieee_min(self, rhs: Self) -> Self {
        if self.isnan() {
            self
        } else if rhs.isnan() {
            rhs
        } else {
            let x_neg = self.is_sign_negative();
            let y_neg = rhs.is_sign_negative();
            if x_neg != y_neg {
                if x_neg { self } else { rhs }
            } else {
                if self < rhs { self } else { rhs }
            }
        }
    }
    #[inline(always)]
    fn ieee_min_number(self, rhs: Self) -> Self {
        if rhs.isnan() {
            self
        } else if self.isnan() {
            rhs
        } else {
            let x_neg = self.is_sign_negative();
            let y_neg = rhs.is_sign_negative();
            if x_neg != y_neg {
                if x_neg { self } else { rhs }
            } else {
                if self < rhs { self } else { rhs }
            }
        }
    }

    fn bits_eq(self, rhs: Self) -> bool;

    fn sqrt(self) -> Self;
    fn mul_add(self, mul: Self, add: Self) -> Self;

    fn trunc(self) -> Self;
    fn ceil(self) -> Self;
    fn floor(self) -> Self;
    fn round_away(self) -> Self;
    fn round_even(self) -> Self;
    fn fast_round(self) -> Self;

    fn from_f32(val: f32) -> Self;
    fn to_f32(self) -> f32;
    fn from_f64(val: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl FloatTrait for f32 {
    const NAN: Self = Self::NAN;
    const INFINITY: Self = Self::INFINITY;
    const NEG_INFINITY: Self = Self::NEG_INFINITY;

    #[inline(always)]
    fn is_sign_positive(self) -> bool {
        f32::is_sign_positive(self)
    }
    #[inline(always)]
    fn is_sign_negative(self) -> bool {
        f32::is_sign_negative(self)
    }
    #[inline(always)]
    fn isnan(self) -> bool {
        f32::is_nan(self)
    }

    #[inline(always)]
    fn bits_eq(self, rhs: Self) -> bool {
        self.to_bits() == rhs.to_bits()
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        <Self as MathTrait>::sqrt(self)
    }
    #[inline(always)]
    fn mul_add(self, mul: Self, add: Self) -> Self {
        <Self as MathTrait>::fma(self, mul, add)
    }

    #[inline(always)]
    fn trunc(self) -> Self {
        <Self as MathTrait>::trunc(self)
    }
    #[inline(always)]
    fn ceil(self) -> Self {
        <Self as MathTrait>::ceil(self)
    }
    #[inline(always)]
    fn floor(self) -> Self {
        <Self as MathTrait>::floor(self)
    }
    #[inline(always)]
    fn round_away(self) -> Self {
        <Self as MathTrait>::round_away(self)
    }
    #[inline(always)]
    fn round_even(self) -> Self {
        <Self as MathTrait>::round_even(self)
    }
    #[inline(always)]
    fn fast_round(self) -> Self {
        self.round_away()
    }

    #[inline(always)]
    fn from_f32(val: f32) -> Self {
        val
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline(always)]
    fn from_f64(val: f64) -> Self {
        val as f32
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}
impl FloatTrait for f64 {
    const NAN: Self = Self::NAN;
    const INFINITY: Self = Self::INFINITY;
    const NEG_INFINITY: Self = Self::NEG_INFINITY;

    #[inline(always)]
    fn bits_eq(self, rhs: Self) -> bool {
        self.to_bits() == rhs.to_bits()
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        <Self as MathTrait>::sqrt(self)
    }
    #[inline(always)]
    fn mul_add(self, mul: Self, add: Self) -> Self {
        <Self as MathTrait>::fma(self, mul, add)
    }

    #[inline(always)]
    fn is_sign_positive(self) -> bool {
        f64::is_sign_positive(self)
    }
    #[inline(always)]
    fn is_sign_negative(self) -> bool {
        f64::is_sign_negative(self)
    }
    #[inline(always)]
    fn isnan(self) -> bool {
        f64::is_nan(self)
    }

    #[inline(always)]
    fn trunc(self) -> Self {
        <Self as MathTrait>::trunc(self)
    }
    #[inline(always)]
    fn ceil(self) -> Self {
        <Self as MathTrait>::ceil(self)
    }
    #[inline(always)]
    fn floor(self) -> Self {
        <Self as MathTrait>::floor(self)
    }
    #[inline(always)]
    fn round_away(self) -> Self {
        <Self as MathTrait>::round_away(self)
    }
    #[inline(always)]
    fn round_even(self) -> Self {
        <Self as MathTrait>::round_even(self)
    }
    #[inline(always)]
    fn fast_round(self) -> Self {
        self.round_away()
    }

    #[inline(always)]
    fn from_f32(val: f32) -> Self {
        val as f64
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self as f32
    }
    #[inline(always)]
    fn from_f64(val: f64) -> Self {
        val
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}
