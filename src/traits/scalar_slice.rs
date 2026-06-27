use crate::traits::CommonSimdTrait;

pub trait AsScalarSlice<T: CommonSimdTrait> {
    fn as_scalar_slice(&self) -> &[T::Scalar];
}
pub trait AsMutScalarSlice<T: CommonSimdTrait>: AsScalarSlice<T> {
    fn as_mut_scalar_slice(&mut self) -> &mut [T::Scalar];
}

impl<Simd: CommonSimdTrait, T: AsRef<[Simd]>> AsScalarSlice<Simd> for T {
    #[inline(always)]
    fn as_scalar_slice(&self) -> &[Simd::Scalar] {
        unsafe {
            core::slice::from_raw_parts(
                self.as_ref().as_ptr() as *const Simd::Scalar,
                self.as_ref().len() * Simd::LANES,
            )
        }
    }
}
impl<Simd: CommonSimdTrait, T: AsMut<[Simd]> + AsRef<[Simd]>> AsMutScalarSlice<Simd> for T {
    #[inline(always)]
    fn as_mut_scalar_slice(&mut self) -> &mut [Simd::Scalar] {
        unsafe {
            core::slice::from_raw_parts_mut(
                self.as_mut().as_ptr() as *mut Simd::Scalar,
                self.as_mut().len() * Simd::LANES,
            )
        }
    }
}
