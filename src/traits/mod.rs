mod simd;
pub use simd::*;

mod scalar_slice;
pub use scalar_slice::{AsMutScalarSlice, AsScalarSlice};

mod prim;
pub use prim::{
    FloatTrait, IntTrait, NarrowableNumTrait, NumTrait, SintTrait, UintTrait, WidenableNumTrait,
};

mod array;
pub use array::FixedArrayTrait;
