use gsimd::SimdDetect;
use tabled::{builder::Builder, settings::Style};

fn detect_simd<T: SimdDetect<LANES>, const LANES: usize>() -> &'static str {
    if <T as SimdDetect<LANES>>::IS_NATIVE {
        "T"
    } else {
        ""
    }
}

fn type_dispatched_name<T>() -> [&'static str; 6]
where
    T: SimdDetect<2>
        + SimdDetect<4>
        + SimdDetect<8>
        + SimdDetect<16>
        + SimdDetect<32>
        + SimdDetect<64>,
{
    [
        detect_simd::<T, 2>(),
        detect_simd::<T, 4>(),
        detect_simd::<T, 8>(),
        detect_simd::<T, 16>(),
        detect_simd::<T, 32>(),
        detect_simd::<T, 64>(),
    ]
}

fn make_table<T: ToString, Line>(
    data: &[Line],
    row_headers: &[&str],
    col_headers: &[&str],
) -> String
where
    for<'a> &'a Line: IntoIterator<Item = &'a T>,
{
    let mut builder = Builder::default();

    let mut first_row = vec!["".to_string()];
    first_row.extend(col_headers.iter().map(|s| s.to_string()));
    builder.push_record(first_row);

    for (rh, row) in row_headers.iter().zip(data.iter()) {
        let mut r = vec![rh.to_string()];
        r.extend(row.into_iter().map(|v| v.to_string()));
        builder.push_record(r);
    }

    let mut table = builder.build();
    table.with(Style::modern());

    table.to_string()
}

fn main() {
    let vec = [
        type_dispatched_name::<i8>(),
        type_dispatched_name::<i16>(),
        type_dispatched_name::<i32>(),
        type_dispatched_name::<i64>(),
        type_dispatched_name::<u8>(),
        type_dispatched_name::<u16>(),
        type_dispatched_name::<u32>(),
        type_dispatched_name::<u64>(),
        type_dispatched_name::<f32>(),
        type_dispatched_name::<f64>(),
    ];

    let table = make_table(
        &vec,
        &[
            "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64",
        ],
        &["2", "4", "8", "16", "32", "64"],
    );
    println!("native SIMD:\n{}", table);
}
