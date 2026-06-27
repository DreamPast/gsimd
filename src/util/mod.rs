pub(crate) mod array;
#[macro_use]
pub(crate) mod macros;
pub(crate) mod uninit;

#[derive(Debug)]
pub struct SplitToAlignedResult {
    pub start_len: usize,
    pub simd_addr: usize,
    pub simd_num: usize,
    pub end_addr: usize,
    pub end_len: usize,
}
#[inline(always)]
pub(crate) const fn split_to_aligned<Scalar, Simd>(
    addr: usize,
    len: usize,
) -> SplitToAlignedResult {
    debug_assert!(core::mem::size_of::<Scalar>() != 0 && core::mem::align_of::<Scalar>() != 0);
    debug_assert!(core::mem::size_of::<Simd>() != 0 && core::mem::align_of::<Simd>() != 0);
    debug_assert!(core::mem::size_of::<Simd>().is_multiple_of(core::mem::size_of::<Scalar>()));
    unsafe {
        let align_rem = addr
            .checked_rem(core::mem::align_of::<Simd>())
            .unwrap_unchecked();
        let align_addr = if align_rem == 0 {
            addr
        } else {
            addr.unchecked_add(core::mem::align_of::<Simd>().unchecked_sub(align_rem))
        };

        let start_len = align_addr
            .unchecked_sub(addr)
            .checked_div(core::mem::size_of::<Scalar>())
            .unwrap_unchecked();
        if start_len > len {
            SplitToAlignedResult {
                start_len: len,
                simd_addr: const { core::mem::align_of::<Simd>() },
                simd_num: 0,
                end_addr: const { core::mem::align_of::<Simd>() },
                end_len: 0,
            }
        } else {
            let diff = len.unchecked_sub(start_len);
            let simd_num = diff
                .checked_div(
                    const { core::mem::size_of::<Simd>() / core::mem::size_of::<Scalar>() },
                )
                .unwrap_unchecked();
            let end_len = diff
                .checked_rem(
                    const { core::mem::size_of::<Simd>() / core::mem::size_of::<Scalar>() },
                )
                .unwrap_unchecked();
            SplitToAlignedResult {
                start_len,
                simd_addr: align_addr,
                simd_num,
                end_addr: align_addr
                    .unchecked_add(simd_num.unchecked_mul(core::mem::size_of::<Simd>())),
                end_len,
            }
        }
    }
}
