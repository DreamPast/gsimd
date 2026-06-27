pub trait MathTrait {
    fn trunc(x: Self) -> Self;
    fn ceil(x: Self) -> Self;
    fn sqrt(x: Self) -> Self;
    fn floor(x: Self) -> Self;
    fn round_away(x: Self) -> Self;
    fn round_even(x: Self) -> Self;
    fn fma(a: Self, b: Self, c: Self) -> Self;
}

#[cfg(feature = "no_std")]
mod math_nostd {
    use super::MathTrait;
    impl MathTrait for f32 {
        #[inline(always)]
        fn trunc(x: f32) -> f32 {
            libm::truncf(x)
        }
        #[inline(always)]
        fn ceil(x: f32) -> f32 {
            libm::ceilf(x)
        }
        #[inline(always)]
        fn sqrt(x: f32) -> f32 {
            libm::sqrtf(x)
        }
        #[inline(always)]
        fn floor(x: f32) -> f32 {
            libm::floorf(x)
        }
        #[inline(always)]
        fn round_away(x: f32) -> f32 {
            libm::roundf(x)
        }
        #[inline(always)]
        fn round_even(x: f32) -> f32 {
            libm::roundevenf(x)
        }
        #[inline(always)]
        fn fma(a: f32, b: f32, c: f32) -> f32 {
            libm::fmaf(a, b, c)
        }
    }
    impl MathTrait for f64 {
        #[inline(always)]
        fn sqrt(x: f64) -> f64 {
            libm::sqrt(x)
        }
        #[inline(always)]
        fn trunc(x: f64) -> f64 {
            libm::trunc(x)
        }
        #[inline(always)]
        fn ceil(x: f64) -> f64 {
            libm::ceil(x)
        }
        #[inline(always)]
        fn floor(x: f64) -> f64 {
            libm::floor(x)
        }
        #[inline(always)]
        fn round_away(x: f64) -> f64 {
            libm::round(x)
        }
        #[inline(always)]
        fn round_even(x: f64) -> f64 {
            libm::roundeven(x)
        }
        #[inline(always)]
        fn fma(a: f64, b: f64, c: f64) -> f64 {
            libm::fma(a, b, c)
        }
    }
}

#[cfg(not(feature = "no_std"))]
mod math_std {
    extern crate std;
    use super::MathTrait;
    impl MathTrait for f32 {
        #[inline(always)]
        fn sqrt(x: f32) -> f32 {
            x.sqrt()
        }
        #[inline(always)]
        fn trunc(x: f32) -> f32 {
            x.trunc()
        }
        #[inline(always)]
        fn ceil(x: f32) -> f32 {
            x.ceil()
        }
        #[inline(always)]
        fn floor(x: f32) -> f32 {
            x.floor()
        }
        #[inline(always)]
        fn round_away(x: f32) -> f32 {
            x.round()
        }
        #[inline(always)]
        fn round_even(x: f32) -> f32 {
            x.round_ties_even()
        }
        #[inline(always)]
        fn fma(a: f32, b: f32, c: f32) -> f32 {
            a.mul_add(b, c)
        }
    }
    impl MathTrait for f64 {
        #[inline(always)]
        fn sqrt(x: f64) -> f64 {
            x.sqrt()
        }
        #[inline(always)]
        fn trunc(x: f64) -> f64 {
            x.trunc()
        }
        #[inline(always)]
        fn ceil(x: f64) -> f64 {
            x.ceil()
        }
        #[inline(always)]
        fn floor(x: f64) -> f64 {
            x.floor()
        }
        #[inline(always)]
        fn round_away(x: f64) -> f64 {
            x.round()
        }
        #[inline(always)]
        fn round_even(x: f64) -> f64 {
            x.round_ties_even()
        }
        #[inline(always)]
        fn fma(a: f64, b: f64, c: f64) -> f64 {
            a.mul_add(b, c)
        }
    }
}
