// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Typed N-D arrays: a matrix and a volume, compressed with zstd, byte shuffling
//! and N-D tiles into a `.pmat` file; the file read back whole, one member read
//! alone, one member updated in place, and one slice of the volume read without
//! decoding the rest.
//!
//! Run with `cargo run --release -p jdai --example arrays`.

use jdai::api::{self, LoadOptions, SaveOptions};
use jdai::chunks::ChunkedArray;
use jdai::value::{NdArray, Order, Value};
use jdai::DType;

/// An N-D array of doubles or floats from its values, in row-major order.
fn array_f64(dims: &[u64], values: &[f64]) -> jdai::Result<Value> {
    let bytes = values.iter().flat_map(|d| d.to_le_bytes()).collect();
    Ok(Value::nd(NdArray::from_bytes(
        DType::Double,
        dims.to_vec(),
        Order::RowMajor,
        false,
        bytes,
    )?))
}

fn main() -> jdai::Result<()> {
    let path = std::env::temp_dir().join("jdai_example_phantom.pmat");
    let path = path.to_str().expect("a UTF-8 temporary path");

    // a 4x4 affine matrix of doubles
    let affine = array_f64(
        &[4, 4],
        &[
            1., 0., 0., -90., 0., 1., 0., -126., 0., 0., 1., -72., 0., 0., 0., 1.,
        ],
    )?;

    // a 128 x 128 x 64 volume of floats, filled element by element
    let (nx, ny, nz) = (128usize, 128usize, 64usize);
    let mut vol = NdArray::make(
        DType::Single,
        &[nx as u64, ny as u64, nz as u64],
        Order::RowMajor,
        false,
    )?;
    for (n, el) in vol.bytes_mut().chunks_exact_mut(4).enumerate() {
        let (i, j, k) = (n / (ny * nz), n / nz % ny, n % nz);
        let v = ((0.1 * i as f64).sin() * (0.1 * j as f64).cos() + 0.01 * k as f64) as f32;
        el.copy_from_slice(&v.to_le_bytes());
    }

    let mut doc = Value::object();
    doc.set("name", Value::string("phantom"));
    doc.set("affine", affine);
    doc.set("volume", Value::nd(vol));
    doc.set("version", Value::integer(1, DType::Int32));

    // the recommended settings for a small file that is fast to read
    let mut o = SaveOptions::default();
    o.jdata.compression = "zstd".into();
    o.jdata.shuffle = -1; // byte-shuffle by the element size
    o.jdata.chunk_auto = true; // tiles of 256 KiB to 1 MiB for arrays of 2 MiB or more
    api::save(path, &doc, &o)?; // .pmat: BJData with a JSON-Mmap table
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    println!(
        "saved {} MiB of floats in {} kB",
        (nx * ny * nz * 4) >> 20,
        size / 1000
    );

    // read it back whole
    let back = api::load(path, &LoadOptions::default())?;
    let a = back.at("affine")?.as_ndarray()?;
    println!(
        "read back the same: {}; affine {:?}, element (0, 3) = {}",
        back == doc,
        a.dims,
        a.get(3)
    );

    // only the members asked for, through the file's table
    let lo = LoadOptions {
        keys: vec!["name".into(), "version".into()],
        ..Default::default()
    };
    let part = api::load(path, &lo)?;
    println!("members read alone: {} ({})", part.size(), part.at("name")?);

    // one member changed in place
    api::update(path, "version", &Value::integer(2, DType::Int32), &o)?;
    println!("version now {}", api::load(path, &lo)?.at("version")?);

    // one slice of the volume: only the tiles it meets are decoded
    let mut tiles = ChunkedArray::default();
    if tiles.open(path, "volume", &LoadOptions::default())? {
        let slice = tiles.read(&[0, 0, 10], &[nx as u64, ny as u64, 11])?;
        println!("slice k = 10: {:?}", slice.as_ndarray()?.dims);
    }

    let _ = std::fs::remove_file(path);
    if back == doc {
        Ok(())
    } else {
        std::process::exit(1)
    }
}
