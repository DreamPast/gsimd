use core::{
    borrow::Borrow,
    iter::FusedIterator,
    ops::{Add, AddAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign},
};

use crate::{
    FixedArrayTrait, IntSimdTrait, IntTrait, MaskTrait, NumTrait,
    util::{split_to_aligned, uninit::MaybeUninitArrayLike},
};

/// Base trait for all SIMD vector types.
///
/// The in-memory layout of `Self` is identical to `[Self::Scalar; Self::LANES]`,
/// but `Self` may have stricter alignment requirements than `Self::Scalar`.
/// Consequently, converting a SIMD vector to a scalar slice via
/// [`as_slice`](Self::as_slice) or [`as_array`](Self::as_array) is always safe,
/// whereas constructing a vector from an arbitrary `&[Self::Scalar]` requires the
/// slice to meet the SIMD type's own alignment.
pub trait CommonSimdTrait:
    Sized
    + Copy
    + core::fmt::Debug
    //
    + Add<Self, Output = Self>
    + Sub<Self, Output = Self>
    + Mul<Self, Output = Self>
    + Neg<Output = Self>
    //
    + AddAssign<Self>
    + SubAssign<Self>
    + MulAssign<Self>
    //
    + PartialEq<Self>
    + PartialOrd<Self>
    //
    + From<Self::FixedArray>
    + Into<Self::FixedArray>
    + Default
    //
    + IntoIterator<Item = Self::Scalar, IntoIter: DoubleEndedIterator + ExactSizeIterator + FusedIterator>
    + Index<usize, Output = Self::Scalar>
    + IndexMut<usize, Output = Self::Scalar>
{
    /// The scalar element type.
    type Scalar: NumTrait;
    /// The mask type used for lane-wise selection.
    type Mask: MaskTrait;
    /// The fixed-size array type used for conversion.
    type FixedArray: FixedArrayTrait<Element = Self::Scalar>;
    /// The number of lanes.
    const LANES: usize = Self::FixedArray::LENGTH;
    /// The total bit-width of the SIMD vector.
    const BITS: usize = Self::LANES * size_of::<Self::Scalar>() * 8;

    /// The signed integer SIMD type of the same bit-width.
    type IntSimd: IntSimdTrait<Mask = Self::Mask, IntSimd = Self::IntSimd, UintSimd = Self::UintSimd>;
    /// The unsigned integer SIMD type of the same bit-width.
    type UintSimd: IntSimdTrait<Mask = Self::Mask, IntSimd = Self::IntSimd, UintSimd = Self::UintSimd>;
    /// Bitwise reinterpret as the corresponding signed integer SIMD type.
    fn transmute_int(self) -> Self::IntSimd;
    /// Bitwise reinterpret as the corresponding unsigned integer SIMD type.
    fn transmute_uint(self) -> Self::UintSimd;

    /// Fused multiply-add: `self * mul + add`.
    ///
    /// When the target supports a hardware FMA instruction, the multiply and add
    /// are fused for improved precision; otherwise they are performed separately.
    #[inline(always)]
    fn mul_add(self, mul: Self, add: Self) -> Self {
        self * mul + add
    }
    /// Fused multiply-sub: `self * mul - sub`.
    ///
    /// When the target supports a hardware FMA instruction, the multiply and
    /// subtract are fused; otherwise they are performed separately.
    #[inline(always)]
    fn mul_sub(self, mul: Self, sub: Self) -> Self {
        self * mul - sub
    }
    /// Negated fused multiply-add: `-(self * mul) + add`.
    ///
    /// When the target supports FMA, the multiply and add are fused;
    /// otherwise they fall back to separate operations.
    #[inline(always)]
    fn neg_mul_add(self, mul: Self, add: Self) -> Self {
        self.mul_add(-mul, add)
    }
    /// Negated fused multiply-sub: `-(self * mul) - sub`.
    ///
    /// When the target supports FMA, the multiply and subtract are fused;
    /// otherwise they fall back to separate operations.
    #[inline(always)]
    fn neg_mul_sub(self, mul: Self, sub: Self) -> Self {
        self.mul_sub(-mul, sub)
    }

    /// Lane-wise masked addition.
    ///
    /// For each lane, returns `self + rhs` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_add(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        (self + rhs).blend(mask, alter)
    }
    /// Lane-wise masked subtraction.
    ///
    /// For each lane, returns `self - rhs` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_sub(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        (self - rhs).blend(mask, alter)
    }
    /// Lane-wise masked multiplication.
    ///
    /// For each lane, returns `self * rhs` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_mul(self, mask: Self::Mask, rhs: Self, alter: Self) -> Self {
        (self * rhs).blend(mask, alter)
    }
    /// Lane-wise masked fused multiply-add.
    ///
    /// For each lane, returns `self.mul_add(mul, add)` where the mask is set,
    /// and the original `self` otherwise.
    #[inline(always)]
    fn mask_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        self.mul_add(mul, add).blend(mask,  self)
    }
    /// Lane-wise masked fused multiply-sub.
    ///
    /// For each lane, returns `self.mul_sub(mul, sub)` where the mask is set,
    /// and the original `self` otherwise.
    #[inline(always)]
    fn mask_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        self.mul_sub(mul, sub).blend(mask,  self)
    }
    /// Lane-wise masked negated fused multiply-add.
    ///
    /// For each lane, returns `self.neg_mul_add(mul, add)` where the mask is set,
    /// and the original `self` otherwise.
    #[inline(always)]
    fn mask_neg_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        self.neg_mul_add(mul, add).blend(mask,  self)
    }
    /// Lane-wise masked negated fused multiply-sub.
    ///
    /// For each lane, returns `self.neg_mul_sub(mul, sub)` where the mask is set,
    /// and the original `self` otherwise.
    #[inline(always)]
    fn mask_neg_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        self.neg_mul_sub(mul, sub).blend(mask,  self)
    }

    /// Lane-wise zero-masked addition.
    ///
    /// For each lane, returns `self + rhs` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_add(self, mask: Self::Mask, rhs: Self) -> Self {
        (self + rhs).blendz(mask)
    }
    /// Lane-wise zero-masked subtraction.
    ///
    /// For each lane, returns `self - rhs` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_sub(self, mask: Self::Mask, rhs: Self) -> Self {
        (self - rhs).blendz(mask)
    }
    /// Lane-wise zero-masked multiplication.
    ///
    /// For each lane, returns `self * rhs` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_mul(self, mask: Self::Mask, rhs: Self) -> Self {
        (self * rhs).blendz(mask)
    }
    /// Lane-wise zero-masked fused multiply-add.
    ///
    /// For each lane, returns `self.mul_add(mul, add)` where the mask is set,
    /// and zero otherwise.
    #[inline(always)]
    fn maskz_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        self.mul_add(mul, add).blendz(mask)
    }
    /// Lane-wise zero-masked fused multiply-sub.
    ///
    /// For each lane, returns `self.mul_sub(mul, sub)` where the mask is set,
    /// and zero otherwise.
    #[inline(always)]
    fn maskz_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        self.mul_sub(mul, sub).blendz(mask)
    }
    /// Lane-wise zero-masked negated fused multiply-add.
    ///
    /// For each lane, returns `self.neg_mul_add(mul, add)` where the mask is set,
    /// and zero otherwise.
    #[inline(always)]
    fn maskz_neg_mul_add(self, mask: Self::Mask, mul: Self, add: Self) -> Self {
        self.neg_mul_add(mul, add).blendz(mask)
    }
    /// Lane-wise zero-masked negated fused multiply-sub.
    ///
    /// For each lane, returns `self.neg_mul_sub(mul, sub)` where the mask is set,
    /// and zero otherwise.
    #[inline(always)]
    fn maskz_neg_mul_sub(self, mask: Self::Mask, mul: Self, sub: Self) -> Self {
        self.neg_mul_sub(mul, sub).blendz(mask)
    }

    /// Lane-wise less-than comparison, producing a mask.
    fn simd_lt(self, rhs: Self) -> Self::Mask;
    /// Lane-wise less-than-or-equal comparison, producing a mask.
    fn simd_le(self, rhs: Self) -> Self::Mask;
    /// Lane-wise greater-than comparison, producing a mask.
    #[inline(always)]
    fn simd_gt(self, rhs: Self) -> Self::Mask {
        rhs.simd_lt(self)
    }
    /// Lane-wise greater-than-or-equal comparison, producing a mask.
    #[inline(always)]
    fn simd_ge(self, rhs: Self) -> Self::Mask {
        rhs.simd_le(self)
    }
    /// Lane-wise equality comparison, producing a mask.
    fn simd_eq(self, rhs: Self) -> Self::Mask;
    /// Lane-wise inequality comparison, producing a mask.
    fn simd_ne(self, rhs: Self) -> Self::Mask;

    /// Returns `true` if all lanes satisfy `self < rhs`.
    #[inline(always)]
    fn lt_all(self, rhs: Self) -> bool {
        self.simd_lt(rhs).all()
    }
    /// Returns `true` if all lanes satisfy `self <= rhs`.
    #[inline(always)]
    fn le_all(self, rhs: Self) -> bool {
        self.simd_le(rhs).all()
    }
    /// Returns `true` if all lanes satisfy `self > rhs`.
    #[inline(always)]
    fn gt_all(self, rhs: Self) -> bool {
        self.simd_gt(rhs).all()
    }
    /// Returns `true` if all lanes satisfy `self >= rhs`.
    #[inline(always)]
    fn ge_all(self, rhs: Self) -> bool {
        self.simd_ge(rhs).all()
    }
    /// Returns `true` if all lanes satisfy `self == rhs`.
    #[inline(always)]
    fn eq_all(self, rhs: Self) -> bool {
        self.simd_eq(rhs).all()
    }
    /// Returns `true` if all lanes satisfy `self != rhs`.
    #[inline(always)]
    fn ne_all(self, rhs: Self) -> bool {
        self.simd_ne(rhs).all()
    }

    /// Returns `true` if any lane satisfies `self < rhs`.
    #[inline(always)]
    fn lt_any(self, rhs: Self) -> bool {
        self.simd_lt(rhs).any()
    }
    /// Returns `true` if any lane satisfies `self <= rhs`.
    #[inline(always)]
    fn le_any(self, rhs: Self) -> bool {
        self.simd_le(rhs).any()
    }
    /// Returns `true` if any lane satisfies `self > rhs`.
    #[inline(always)]
    fn gt_any(self, rhs: Self) -> bool {
        self.simd_gt(rhs).any()
    }
    /// Returns `true` if any lane satisfies `self >= rhs`.
    #[inline(always)]
    fn ge_any(self, rhs: Self) -> bool {
        self.simd_ge(rhs).any()
    }
    /// Returns `true` if any lane satisfies `self == rhs`.
    #[inline(always)]
    fn eq_any(self, rhs: Self) -> bool {
        self.simd_eq(rhs).any()
    }
    /// Returns `true` if any lane satisfies `self != rhs`.
    #[inline(always)]
    fn ne_any(self, rhs: Self) -> bool {
        self.simd_ne(rhs).any()
    }

    /// Returns `true` if no lane satisfies `self < rhs`.
    #[inline(always)]
    fn lt_none(self, rhs: Self) -> bool {
        self.simd_lt(rhs).none()
    }
    /// Returns `true` if no lane satisfies `self <= rhs`.
    #[inline(always)]
    fn le_none(self, rhs: Self) -> bool {
        self.simd_le(rhs).none()
    }
    /// Returns `true` if no lane satisfies `self > rhs`.
    #[inline(always)]
    fn gt_none(self, rhs: Self) -> bool {
        self.simd_gt(rhs).none()
    }
    /// Returns `true` if no lane satisfies `self >= rhs`.
    #[inline(always)]
    fn ge_none(self, rhs: Self) -> bool {
        self.simd_ge(rhs).none()
    }
    /// Returns `true` if no lane satisfies `self == rhs`.
    #[inline(always)]
    fn eq_none(self, rhs: Self) -> bool {
        self.simd_eq(rhs).none()
    }
    /// Returns `true` if no lane satisfies `self != rhs`.
    #[inline(always)]
    fn ne_none(self, rhs: Self) -> bool {
        self.simd_ne(rhs).none()
    }

    /// Produces a mask indicating lanes with a positive sign bit.
    fn is_sign_positive(self) -> Self::Mask;
    /// Produces a mask indicating lanes with a negative sign bit.
    fn is_sign_negative(self) -> Self::Mask;
    /// Lane-wise absolute value.
    fn abs(self) -> Self;
    /// Copies the sign from `sign` to `self`.
    ///
    /// Each result lane has the magnitude of `self` and the sign of `sign`.
    #[inline(always)]
    fn copysign(self, sign: Self) -> Self {
        let absv = self.abs();
       absv.blend(sign.is_sign_positive(),  -absv)
    }
    /// Masked absolute value.
    ///
    /// For each lane, returns `self.abs()` where the mask is set, and `alter` otherwise.
    #[inline(always)]
    fn mask_abs(self, mask: Self::Mask, alter: Self) -> Self {
       self.abs().blend(mask, alter)
    }
    /// Zero-masked absolute value.
    ///
    /// For each lane, returns `self.abs()` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn maskz_abs(self, mask: Self::Mask) -> Self {
        self.abs().blendz(mask)
    }

    /// Broadcasts `value` to all lanes.
    fn splat(value: Self::Scalar) -> Self;
    /// Returns a vector with all lanes set to zero.
    #[inline(always)]
    fn zero() -> Self {
        Self::splat(Self::Scalar::ZERO)
    }
    /// Returns a vector with all lanes set to one.
    #[inline(always)]
    fn one() -> Self {
        Self::splat(Self::Scalar::ONE)
    }
    /// Returns a vector whose first lane is `value` and all other lanes are zero.
    fn scalar_other_zero(value: Self::Scalar) -> Self;
    /// Returns a vector with increasing lane indices: `[0, 1, 2, ..., LANES - 1]`.
    fn iota() -> Self;
    /// Returns a vector with decreasing lane indices: `[LANES - 1, ..., 2, 1, 0]`.
    fn iota_reverse() -> Self;

    /// Loads a vector from an unaligned pointer.
    ///
    /// # Safety
    ///
    /// `ptr` must be valid for reading [`Self::LANES`] consecutive scalar values.
    /// Any out-of-bounds read is undefined behavior.
    #[inline(always)]
    unsafe fn load_from_ptr(ptr: *const Self::Scalar) -> Self {
        unsafe { core::ptr::read_unaligned(ptr as *const Self) }
    }
    /// Loads a vector from an aligned pointer.
    ///
    /// # Safety
    ///
    /// `ptr` must be aligned to the SIMD type's alignment and valid for reading
    /// [`Self::LANES`] consecutive scalar values. Using this function with
    /// unaligned memory or any out-of-bounds read is undefined behavior.
    #[inline(always)]
    unsafe fn load_from_ptr_aligned(ptr: *const Self::Scalar) -> Self {
        unsafe { core::ptr::read(ptr as *const Self) }
    }
    /// Loads selected lanes from an unaligned pointer.
    ///
    /// For each lane, reads from `ptr.add(lane)` where the mask is set, and uses
    /// the corresponding lane from `alter` otherwise.
    ///
    /// # Safety
    ///
    /// For every set mask lane `i`, `ptr.add(i)` must be valid for reading a
    /// scalar value. Any out-of-bounds read is undefined behavior.
    #[inline(always)]
    unsafe fn mask_load_from_ptr(
        mask: Self::Mask,
        ptr: *const Self::Scalar,
        alter: Self,
    ) -> Self {
        Self::from_fn(
            #[inline(always)]
            |i| {
                if mask.test(i) {
                    unsafe { ptr.add(i).read() }
                } else {
                    alter[i]
                }
            },
        )
    }
    /// Loads selected lanes from an unaligned pointer, using zero for inactive lanes.
    ///
    /// # Safety
    ///
    /// For every set mask lane `i`, `ptr.add(i)` must be valid for reading a
    /// scalar value. Any out-of-bounds read is undefined behavior.
    #[inline(always)]
    unsafe fn maskz_load_from_ptr(mask: Self::Mask, ptr: *const Self::Scalar) -> Self {
        Self::from_fn(
            #[inline(always)]
            |i| {
                if mask.test(i) {
                    unsafe { ptr.add(i).read() }
                } else {
                    Self::Scalar::ZERO
                }
            },
        )
    }
    /// Loads selected lanes from an aligned pointer.
    ///
    /// For each lane, reads from `ptr.add(lane)` where the mask is set, and uses
    /// the corresponding lane from `alter` otherwise.
    ///
    /// # Safety
    ///
    /// `ptr` must be aligned to the SIMD type's alignment. For every set mask
    /// lane `i`, `ptr.add(i)` must be valid for reading a scalar value. Using
    /// this function with unaligned memory or any out-of-bounds read is undefined
    /// behavior.
    #[inline(always)]
    unsafe fn mask_load_from_ptr_aligned(
        mask: Self::Mask,
        ptr: *const Self::Scalar,
        alter: Self,
    ) -> Self {
        unsafe { Self::mask_load_from_ptr(mask, ptr, alter) }
    }
    /// Loads selected lanes from an aligned pointer, using zero for inactive lanes.
    ///
    /// # Safety
    ///
    /// `ptr` must be aligned to the SIMD type's alignment. For every set mask
    /// lane `i`, `ptr.add(i)` must be valid for reading a scalar value. Using
    /// this function with unaligned memory or any out-of-bounds read is undefined
    /// behavior.
    #[inline(always)]
    unsafe fn maskz_load_from_ptr_aligned(mask: Self::Mask, ptr: *const Self::Scalar) -> Self {
        unsafe { Self::maskz_load_from_ptr(mask, ptr) }
    }
    /// Stores the vector to an unaligned pointer.
    ///
    /// # Safety
    ///
    /// `ptr` must be valid for writing [`Self::LANES`] consecutive scalar values.
    /// Any out-of-bounds write is undefined behavior.
    #[inline(always)]
    unsafe fn store_to_ptr(&self, ptr: *mut Self::Scalar) {
        unsafe { core::ptr::write_unaligned(ptr as *mut Self, *self) }
    }
    /// Stores the vector to an aligned pointer.
    ///
    /// # Safety
    ///
    /// `ptr` must be aligned to the SIMD type's alignment and valid for writing
    /// [`Self::LANES`] consecutive scalar values. Using this function with
    /// unaligned memory or any out-of-bounds write is undefined behavior.
    #[inline(always)]
    unsafe fn store_to_ptr_aligned(&self, ptr: *mut Self::Scalar) {
        unsafe { core::ptr::write(ptr as *mut Self, *self) }
    }
    /// Stores selected lanes to an unaligned pointer.
    ///
    /// For each lane, writes to `ptr.add(lane)` where the mask is set, and leaves
    /// inactive lanes untouched.
    ///
    /// # Safety
    ///
    /// For every set mask lane `i`, `ptr.add(i)` must be valid for writing a
    /// scalar value. Any out-of-bounds write is undefined behavior.
    #[inline(always)]
    unsafe fn mask_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) {
        for i in 0..Self::LANES {
            if mask.test(i) {
                unsafe { ptr.add(i).write(self[i]) };
            }
        }
    }
    /// Stores selected lanes to an aligned pointer.
    ///
    /// For each lane, writes to `ptr.add(lane)` where the mask is set, and leaves
    /// inactive lanes untouched.
    ///
    /// # Safety
    ///
    /// `ptr` must be aligned to the SIMD type's alignment. For every set mask
    /// lane `i`, `ptr.add(i)` must be valid for writing a scalar value. Using
    /// this function with unaligned memory or any out-of-bounds write is undefined
    /// behavior.
    #[inline(always)]
    unsafe fn mask_store_to_ptr_aligned(&self, mask: Self::Mask, ptr: *mut Self::Scalar) {
        unsafe { self.mask_store_to_ptr(mask, ptr) }
    }

    /// Gathers lanes from an unaligned base pointer using per-lane element offsets.
    ///
    /// `indices` are measured in scalar elements, not bytes.
    ///
    /// # Safety
    ///
    /// For every lane `i`, `base.add(indices[i] as usize)` must be valid for
    /// reading a scalar value. Any out-of-bounds read is undefined behavior.
    #[inline(always)]
    unsafe fn gather_from_ptr(base: *const Self::Scalar, indices: Self::IntSimd) -> Self {
        Self::from_fn(
            #[inline(always)]
            |i| unsafe { base.add(indices[i].to_usize()).read() },
        )
    }
    /// Gathers selected lanes from an unaligned base pointer using per-lane element offsets.
    ///
    /// Inactive lanes are copied from `alter`.
    ///
    /// # Safety
    ///
    /// For every set mask lane `i`, `base.add(indices[i] as usize)` must be
    /// valid for reading a scalar value. Any out-of-bounds read is undefined
    /// behavior.
    #[inline(always)]
    unsafe fn mask_gather_from_ptr(
        mask: Self::Mask,
        base: *const Self::Scalar,
        indices: Self::IntSimd,
        alter: Self,
    ) -> Self {
        Self::from_fn(
            #[inline(always)]
            |i| {
                if mask.test(i) {
                    unsafe { base.add(indices[i].to_usize()).read() }
                } else {
                    alter[i]
                }
            },
        )
    }
    /// Gathers selected lanes from an unaligned base pointer, using zero for inactive lanes.
    ///
    /// # Safety
    ///
    /// For every set mask lane `i`, `base.add(indices[i] as usize)` must be
    /// valid for reading a scalar value. Any out-of-bounds read is undefined
    /// behavior.
    #[inline(always)]
    unsafe fn maskz_gather_from_ptr(
        mask: Self::Mask,
        base: *const Self::Scalar,
        indices: Self::IntSimd,
    ) -> Self {
        Self::from_fn(
            #[inline(always)]
            |i| {
                if mask.test(i) {
                    unsafe { base.add(indices[i].to_usize()).read() }
                } else {
                    Self::Scalar::ZERO
                }
            },
        )
    }
    /// Scatters lanes to an unaligned base pointer using per-lane element offsets.
    ///
    /// `indices` are measured in scalar elements, not bytes.
    ///
    /// # Safety
    ///
    /// For every lane `i`, `base.add(indices[i] as usize)` must be valid for
    /// writing a scalar value. Any out-of-bounds write is undefined behavior.
    #[inline(always)]
    unsafe fn scatter_to_ptr(&self, base: *mut Self::Scalar, indices: Self::IntSimd) {
        for i in 0..Self::LANES {
            unsafe { base.add(indices[i].to_usize()).write(self[i]) };
        }
    }
    /// Scatters selected lanes to an unaligned base pointer using per-lane element offsets.
    ///
    /// Inactive lanes leave memory untouched.
    ///
    /// # Safety
    ///
    /// For every set mask lane `i`, `base.add(indices[i] as usize)` must be
    /// valid for writing a scalar value. Any out-of-bounds write is undefined
    /// behavior.
    #[inline(always)]
    unsafe fn mask_scatter_to_ptr(
        &self,
        mask: Self::Mask,
        base: *mut Self::Scalar,
        indices: Self::IntSimd,
    ) {
        for i in 0..Self::LANES {
            if mask.test(i) {
                unsafe { base.add(indices[i].to_usize()).write(self[i]) };
            }
        }
    }
    /// Packs selected lanes toward the front of the vector.
    ///
    /// Lanes selected by `mask` keep their relative order. Remaining lanes are zero.
    #[inline(always)]
    fn compress(self, mask: Self::Mask) -> Self {
        let mut next = 0;
        Self::from_fn(
            #[inline(always)]
            |_| {
                while next < Self::LANES && !mask.test(next) {
                    next += 1;
                }
                if next < Self::LANES {
                    let value = self[next];
                    next += 1;
                    value
                } else {
                    Self::Scalar::ZERO
                }
            },
        )
    }

    /// Expands packed lanes into positions selected by `mask`.
    ///
    /// Selected lanes are taken from the front of `packed`; inactive lanes are
    /// copied from `alter`.
    #[inline(always)]
    fn expand(mask: Self::Mask, packed: Self, alter: Self) -> Self {
        let mut next = 0;
        Self::from_fn(
            #[inline(always)]
            |i| {
                if mask.test(i) {
                    let value = packed[next];
                    next += 1;
                    value
                } else {
                    alter[i]
                }
            },
        )
    }
    /// Expands packed lanes into positions selected by `mask`, using zero for inactive lanes.
    #[inline(always)]
    fn expandz(mask: Self::Mask, packed: Self) -> Self {
        Self::expand(mask, packed, Self::zero())
    }
    /// Stores selected lanes contiguously to an unaligned pointer.
    ///
    /// Returns the number of scalar values written.
    ///
    /// # Safety
    ///
    /// `ptr` must be valid for writing `mask.count()` consecutive scalar values.
    /// Any out-of-bounds write is undefined behavior.
    #[inline(always)]
    unsafe fn compress_store_to_ptr(&self, mask: Self::Mask, ptr: *mut Self::Scalar) -> usize {
        let mut next = 0;
        for i in 0..Self::LANES {
            if mask.test(i) {
                unsafe { ptr.add(next).write(self[i]) };
                next += 1;
            }
        }
        next
    }
    /// Loads contiguous values into lanes selected by `mask`.
    ///
    /// Inactive lanes are copied from `alter`.
    ///
    /// # Safety
    ///
    /// `ptr` must be valid for reading `mask.count()` consecutive scalar values.
    /// Any out-of-bounds read is undefined behavior.
    #[inline(always)]
    unsafe fn expand_load_from_ptr(
        mask: Self::Mask,
        ptr: *const Self::Scalar,
        alter: Self,
    ) -> Self {
        let mut next = 0;
        Self::from_fn(
            #[inline(always)]
            |i| {
                if mask.test(i) {
                    let value = unsafe { ptr.add(next).read() };
                    next += 1;
                    value
                } else {
                    alter[i]
                }
            },
        )
    }
    /// Loads contiguous values into lanes selected by `mask`, using zero for inactive lanes.
    ///
    /// # Safety
    ///
    /// `ptr` must be valid for reading `mask.count()` consecutive scalar values.
    /// Any out-of-bounds read is undefined behavior.
    #[inline(always)]
    unsafe fn expandz_load_from_ptr(mask: Self::Mask, ptr: *const Self::Scalar) -> Self {
        unsafe { Self::expand_load_from_ptr(mask, ptr, Self::zero()) }
    }

    /// Constructs a vector from a fixed-size array.
    #[inline(always)]
    fn from_array(values: Self::FixedArray) -> Self {
        unsafe { Self::load_from_ptr(&values as *const _ as *const _) }
    }
    /// Converts the vector to a fixed-size array.
    #[inline(always)]
    fn to_array(&self) -> Self::FixedArray {
        *self.as_array()
    }

    /// Lane-wise maximum.
    ///
    /// For floating-point, NaN inputs are propagated and `-0.0` is ordered before `+0.0`.
    fn simd_max(self, rhs: Self) -> Self;
    /// Lane-wise maximum, returning the non-NaN input when exactly one input is NaN.
    ///
    /// If both inputs are NaN, NaN is returned. `-0.0` is ordered before `+0.0`.
    fn simd_max_number(self, rhs: Self) -> Self;
    /// Lane-wise fast approximate maximum.
    ///
    /// Uses the fastest available operation on the target. The relative order of NaN
    /// and `±0.0` is unspecified. On integer types this is equivalent to
    /// [`simd_max`](Self::simd_max).
    fn simd_fast_max(self, rhs: Self) -> Self {
        self.blend(self.simd_gt(rhs), rhs)
    }

    /// Lane-wise minimum.
    ///
    /// For floating-point, NaN inputs are propagated and `-0.0` is ordered before `+0.0`.
    fn simd_min(self, rhs: Self) -> Self;
    /// Lane-wise minimum, returning the non-NaN input when exactly one input is NaN.
    ///
    /// If both inputs are NaN, NaN is returned. `-0.0` is ordered before `+0.0`.
    fn simd_min_number(self, rhs: Self) -> Self;
    /// Lane-wise fast approximate minimum.
    ///
    /// Uses the fastest available operation on the target. The relative order of NaN
    /// and `±0.0` is unspecified. On integer types this is equivalent to
    /// [`simd_min`](Self::simd_min).
    fn simd_fast_min(self, rhs: Self) -> Self {
        self.blend(self.simd_lt(rhs), rhs)
    }

    /// Lane-wise clamp to the range `[lo, hi]`.
    #[inline(always)]
    fn simd_clamp(self, lo: Self, hi: Self) -> Self {
        self.simd_max(lo).simd_min(hi)
    }
    /// Lane-wise fast approximate clamp to the range `[lo, hi]`.
    ///
    /// Uses the fastest available operations on the target; the relative order of NaN
    /// and `±0.0` is unspecified.
    #[inline(always)]
    fn simd_fast_clamp(self, lo: Self, hi: Self) -> Self {
        self.simd_fast_max(lo).simd_fast_min(hi)
    }

    /// Lane-wise select: returns `self` where the mask is set, and `no` otherwise.
    fn blend(self, mask: Self::Mask, no: Self) -> Self;
    /// Lane-wise select with zero as the fallback value.
    ///
    /// Returns `self` where the mask is set, and zero otherwise.
    #[inline(always)]
    fn blendz(self, mask: Self::Mask) -> Self {
        self.blend(mask, Self::zero())
    }
    /// Lane-wise select with `yes` as the selected value.
    #[inline(always)]
    fn rblend(self, mask: Self::Mask, yes: Self) -> Self {
        Self::blend(yes, mask, self)
    }

    /// Returns the index of the first lane equal to `value`, or `None` if no match.
    #[inline(always)]
    fn index_of(self, value: Self::Scalar) -> Option<usize> {
        self.simd_eq(Self::splat(value)).first_set()
    }
    /// Returns the index of the last lane equal to `value`, or `None` if no match.
    #[inline(always)]
    fn last_index_of(self, value: Self::Scalar) -> Option<usize> {
        self.simd_eq(Self::splat(value)).last_set()
    }
    /// Returns the number of lanes equal to `value`.
    #[inline(always)]
    fn count(self, value: Self::Scalar) -> usize {
        self.simd_eq(Self::splat(value)).count()
    }
    /// Extracts the most significant bit of each lane and packs them into a `usize`.
    fn extract_most_effective_bits(self) -> usize;

    /// Permutes lanes according to the index vector `indices`.
    fn shuffle(self, indices: Self::IntSimd) -> Self;
    /// Permutes lanes drawn from `self` and `rhs` according to the index vector `indices`.
    fn shuffle_between(self, indices: Self::IntSimd, rhs: Self) -> Self;
    /// Reverses the order of lanes.
    fn reverse(self) -> Self;
    /// Rotates lanes left by `OFFSET` positions.
    fn rotate_left<const OFFSET: usize>(self) -> Self;
    /// Rotates lanes right by `OFFSET` positions.
    fn rotate_right<const OFFSET: usize>(self) -> Self;
    /// Interleaves the lower halves of `self` and `rhs`, and the upper halves.
    fn interleave(self, rhs: Self) -> (Self, Self);
    /// Deinterleaves two vectors; inverse of [`interleave`](Self::interleave).
    fn deinterleave(self, rhs: Self) -> (Self, Self);

    /// Sum reduction: returns the sum of all lanes.
    ///
    /// The reduction does not guarantee any particular evaluation or associativity
    /// order. If a precise ordering is required, use [`reduce`](Self::reduce) or
    /// [`fold_left`](Self::fold_left) instead.
    #[inline(always)]
    fn reduce_add(self) -> Self::Scalar {
        self.reduce(
            #[inline(always)]
            |a, b| a.fast_add(b),
        )
    }
    /// Product reduction: returns the product of all lanes.
    ///
    /// The reduction does not guarantee any particular evaluation or associativity
    /// order. If a precise ordering is required, use [`reduce`](Self::reduce) or
    /// [`fold_left`](Self::fold_left) instead.
    #[inline(always)]
    fn reduce_mul(self) -> Self::Scalar {
        self.reduce(
            #[inline(always)]
            |a, b| a.fast_mul(b),
        )
    }
    /// Minimum reduction: returns the minimum value across all lanes.
    #[inline(always)]
    fn reduce_min(self) -> Self::Scalar {
        self.reduce(
            #[inline(always)]
            |a, b| a.fast_min(b),
        )
    }
    /// Maximum reduction: returns the maximum value across all lanes.
    #[inline(always)]
    fn reduce_max(self) -> Self::Scalar {
        self.reduce(
            #[inline(always)]
            |a, b| a.fast_max(b),
        )
    }

    /// Reinterprets the vector as a reference to its underlying fixed-size array.
    #[inline(always)]
    fn as_array(&self) -> &Self::FixedArray {
        unsafe { &*(self as *const Self as *const Self::FixedArray) }
    }
    /// Reinterprets the vector as a mutable reference to its underlying fixed-size array.
    #[inline(always)]
    fn as_mut_array(&mut self) -> &mut Self::FixedArray {
        unsafe { &mut *(self as *mut Self as *mut Self::FixedArray) }
    }

    /// Views the vector as a slice of scalars.
    #[inline(always)]
    fn as_slice(&self) -> &[Self::Scalar] {
        self.as_array().as_slice()
    }
    /// Views the vector as a mutable slice of scalars.
    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [Self::Scalar] {
        self.as_mut_array().as_mut_slice()
    }

    /// Returns the value of the first lane (index 0).
    #[inline(always)]
    fn first(self) -> Self::Scalar {
        self[0]
    }

    /// Returns an iterator over immutable references to each scalar lane.
    #[inline(always)]
    fn iter(&self) -> core::slice::Iter<'_, Self::Scalar> {
        self.as_slice().iter()
    }
    /// Returns an iterator over mutable references to each scalar lane.
    #[inline(always)]
    fn iter_mut(&mut self) -> core::slice::IterMut<'_, Self::Scalar> {
        self.as_mut_slice().iter_mut()
    }

    /// Applies a function to each scalar lane, returning a new vector.
    #[inline(always)]
    fn map(self, mut f: impl FnMut(Self::Scalar) -> Self::Scalar) -> Self {
        unsafe {
            let mut ret = MaybeUninitArrayLike::uninit();
            for i in 0..Self::LANES {
                ret.set(i, f(self[i]));
            }
            ret.assume_init()
        }
    }
    /// Applies a binary function to each pair of corresponding lanes from `self` and
    /// `rhs`, returning a new vector.
    #[inline(always)]
    fn zip_map(
        self,
        rhs: Self,
        mut f: impl FnMut(Self::Scalar, Self::Scalar) -> Self::Scalar,
    ) -> Self {
        unsafe {
            MaybeUninitArrayLike::from_fn(|i| f(self[i], rhs[i])).assume_init()
        }
    }

    /// Generic left-to-right reduction over all lanes.
    ///
    /// Performs a sequential fold starting from the first lane and proceeding to the
    /// last. Use this when the order of operations matters.
    #[inline(always)]
    fn reduce(self, mut f: impl FnMut(Self::Scalar, Self::Scalar) -> Self::Scalar) -> Self::Scalar {
        debug_assert!(Self::LANES > 0);
        let mut r = self[0];
        for i in 1..Self::LANES {
            r = f(r, self[i]);
        }
        r
    }
    /// Generic right-to-left reduction over all lanes.
    /// 
    /// Performs a sequential fold starting from the last lane and proceeding to the
    /// first. Use this when the order of operations matters.
    #[inline(always)]
    fn reduce_reverse(self, mut f: impl FnMut(Self::Scalar, Self::Scalar) -> Self::Scalar) -> Self::Scalar {
        debug_assert!(Self::LANES > 0);
        let mut r = self[Self::LANES - 1];
        for i in (0..Self::LANES - 1).rev() {
            r = f(self[i], r);
        }
        r
    }
    /// Left fold with an initial value, processing lanes from first to last.
    #[inline(always)]
    fn fold_left<T: Copy>(self, init: T, mut f: impl FnMut(T, Self::Scalar) -> T) -> T {
        let mut r = init;
        for i in 0..Self::LANES {
            r = f(r, self[i]);
        }
        r
    }
    /// Right fold with an initial value, processing lanes from last to first.
    #[inline(always)]
    fn fold_right<T: Copy>(self, init: T, mut f: impl FnMut(Self::Scalar, T) -> T) -> T {
        let mut r = init;
        for i in (0..Self::LANES).rev() {
            r = f(self[i], r);
        }
        r
    }

    /// Constructs a vector from a slice of scalars.
    ///
    /// Returns `None` if the slice has fewer than [`Self::LANES`] elements.
    #[inline(always)]
    fn try_from_slice(slice: &[Self::Scalar]) -> Option<Self> {
        if slice.len() >= Self::LANES {
            unsafe { Some(Self::load_from_ptr(slice.as_ptr())) }
        } else {
            None
        }
    }
    /// Constructs a vector from a slice of scalars.
    /// 
    /// Panics if the slice has fewer than [`Self::LANES`] elements.
    #[inline(always)]
    fn from_slice(slice: &[Self::Scalar]) -> Self {
        Self::try_from_slice(slice).expect("slice has fewer elements than SIMD lanes")
    }
    /// Writes the vector into a slice of scalars.
    ///
    /// Returns `None` if the slice has fewer than [`Self::LANES`] elements.
    #[inline(always)]
    fn try_to_slice(&self, slice: &mut [Self::Scalar]) -> Option<()> {
        if slice.len() >= Self::LANES {
            unsafe { self.store_to_ptr(slice.as_mut_ptr()) };
            Some(())
        } else {
            None
        }
    }
    /// Writes the vector into a slice of scalars.
    ///
    /// Panics if the slice has fewer than [`Self::LANES`] elements.
    #[inline(always)]
    fn to_slice(&self, slice: &mut [Self::Scalar]) {
        self.try_to_slice(slice).expect("slice has fewer elements than SIMD lanes")
    }

    /// Constructs a vector from a slice, filling any remaining lanes with `init`.
    #[inline(always)]
    fn from_slice_other(slice: &[Self::Scalar], init: Self::Scalar) -> Self {
        Self::from_iter_other(slice.iter(), init)
    }
    /// Constructs a vector from a slice, filling any remaining lanes with zero.
    #[inline(always)]
    fn from_slice_other_zero(slice: &[Self::Scalar]) -> Self {
        let mut simd = Self::zero();
        for (wr, rd) in simd.as_mut_slice().iter_mut().zip(slice.iter()) {
            *wr = *rd;
        }
        simd
    }

    /// Splits a slice into a leading unaligned prefix, an aligned SIMD middle section,
    /// and a trailing unaligned suffix.
    #[inline(always)]
    fn split_slice(slice: &[Self::Scalar]) -> (&[Self::Scalar], &[Self], &[Self::Scalar]) {
        let info = split_to_aligned::<Self::Scalar, Self>(slice.as_ptr() as usize, slice.len());
        unsafe {
            (
                core::slice::from_raw_parts(slice.as_ptr(), info.start_len),
                core::slice::from_raw_parts(info.simd_addr as *const _, info.simd_num),
                core::slice::from_raw_parts(info.end_addr as *const _, info.end_len),
            )
        }
    }
    /// Splits a mutable slice into a leading unaligned prefix, an aligned SIMD middle
    /// section, and a trailing unaligned suffix.
    #[inline(always)]
    fn split_mut_slice(
        slice: &mut [Self::Scalar],
    ) -> (&mut [Self::Scalar], &mut [Self], &mut [Self::Scalar]) {
        let info = split_to_aligned::<Self::Scalar, Self>(slice.as_mut_ptr() as usize, slice.len());
        unsafe {
            (
                core::slice::from_raw_parts_mut(slice.as_mut_ptr(), info.start_len),
                core::slice::from_raw_parts_mut(info.simd_addr as *mut _, info.simd_num),
                core::slice::from_raw_parts_mut(info.end_addr as *mut _, info.end_len),
            )
        }
    }

    /// Constructs a vector from an iterator of scalar-like values.
    ///
    /// Returns `None` if the iterator yields fewer than [`Self::LANES`] elements.
    #[inline(always)]
    fn try_from_iter<T>(iter: impl Iterator<Item = T>) -> Option<Self>
    where
        T: Borrow<Self::Scalar>,
    {
        unsafe { MaybeUninitArrayLike::try_from_iter(iter).map(#[inline(always)] |x| x.assume_init()) }
    }
    /// Constructs a vector from an iterator, filling any remaining lanes with `init`.
    #[inline(always)]
    fn from_iter_other<T>(iter: impl Iterator<Item = T>, init: Self::Scalar) -> Self
    where
        T: Borrow<Self::Scalar>,
    {
        unsafe { MaybeUninitArrayLike::from_iter_other(iter, init).assume_init() }
    }
    /// Constructs a vector from an iterator, filling any remaining lanes with zero.
    #[inline(always)]
    fn from_iter_other_zero<T>(iter: impl Iterator<Item = T>) -> Self
    where
        T: Borrow<Self::Scalar>,
    {
        unsafe { MaybeUninitArrayLike::from_iter_other_zero(iter).assume_init() }
    }

    /// Constructs a vector by calling `f` for each lane index from 0 to
    /// [`Self::LANES`] - 1, assigning the returned scalar to that lane.
    #[inline(always)]
    fn from_fn(f: impl FnMut(usize) -> Self::Scalar) -> Self {
        unsafe { MaybeUninitArrayLike::from_fn(f).assume_init() }
    }
}
