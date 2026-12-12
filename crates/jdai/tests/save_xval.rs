// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The save cross-validation: the bytes jdai-rs saves must be the bytes the
//! C++ jdai writes. The goldens in `tests/reference/save` are written by
//! `tests/xval/save_probe.cpp` against the reference library; the document is
//! the probe's `sample()` — a plain member, one with a dot in its name (the
//! one member "a.b"), a number, and a 1000-element array whose JSON form is
//! an annotated object with a payload worth a locator of its own.

use jdai::api::{save, save_bytes, Format, LoadOptions, MmapMode, SaveOptions};
use jdai::dtype::DType;
use jdai::value::{NdArray, Order, Value};
use std::path::Path;

/// The golden bytes the probe wrote.
fn golden(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("reference")
        .join("save")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("the golden {}: {e}", path.display()))
}

/// The probe's `sample()`: the same document, member for member.
fn sample() -> Value {
    let mut a = NdArray::make(DType::Double, &[1000], Order::RowMajor, false).unwrap();

    for (k, chunk) in a.bytes_mut().chunks_mut(8).enumerate() {
        chunk.copy_from_slice(&((k % 251) as f64).to_le_bytes());
    }

    Value::map(vec![
        ("name".to_string(), Value::string("scan")),
        ("a.b".to_string(), Value::string("dotted")),
        ("count".to_string(), Value::integer(7, DType::Int64)),
        ("img".to_string(), Value::nd(a)),
    ])
}

#[test]
fn the_saves_are_the_bytes_the_cpp_writes() {
    let v = sample();

    // save_bytes with a table on request: JSON and BJData
    let got = save_bytes(
        &v,
        &SaveOptions {
            format: Format::Json,
            mmap: MmapMode::On,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("json_on"));

    let got = save_bytes(
        &v,
        &SaveOptions {
            format: Format::Bjdata,
            mmap: MmapMode::On,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("bjdata_on"));

    // save_bytes without a table
    let got = save_bytes(
        &v,
        &SaveOptions {
            format: Format::Json,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("json_plain"));

    let got = save_bytes(
        &v,
        &SaveOptions {
            format: Format::Bjdata,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("bjdata_plain"));

    // save to a file: the default writes the table for the mmap extensions
    // (.pmat BJData, .jmat JSON) and not for a plain name
    let dir = std::env::temp_dir().join(format!("jdai-save-xval-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    for (name, gold) in [
        ("x.pmat", "file_pmat"),
        ("x.jmat", "file_jmat"),
        ("x.json", "file_plain"),
    ] {
        let p = dir.join(name);
        save(p.to_str().unwrap(), &v, &SaveOptions::default()).unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), golden(gold), "{name}");
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_cpp_files_read_back() {
    // the file goldens are written by the C++ save: they load whole, and a
    // keyed read lands on the members through their tables
    for (name, format) in [("file_pmat", Format::Bjdata), ("file_jmat", Format::Json)] {
        let bytes = golden(name);

        let lo = LoadOptions {
            format,
            ..Default::default()
        };
        let back = jdai::api::load_bytes(&bytes, &lo).unwrap();
        assert_eq!(back.get("name").unwrap().as_str().unwrap(), "scan");
        assert_eq!(back.get("a.b").unwrap().as_str().unwrap(), "dotted");
        assert_eq!(back.get("count").unwrap().as_i64().unwrap(), 7);
        assert!(back.get("img").unwrap().is_ndarray());

        let lo = LoadOptions {
            format,
            keys: vec![
                "count".to_string(),
                "a.b".to_string(),
                "missing".to_string(),
            ],
            ..Default::default()
        };
        let got = jdai::api::load_bytes(&bytes, &lo).unwrap();
        assert_eq!(got.as_object().unwrap().len(), 2);
        assert_eq!(got.get("count").unwrap().as_i64().unwrap(), 7);
        assert_eq!(got.get("a.b").unwrap().as_str().unwrap(), "dotted");

        // the array through the table: its bytes alone, decoded
        let lo = LoadOptions {
            format,
            keys: vec!["$.img".to_string()],
            ..Default::default()
        };
        let got = jdai::api::load_bytes(&bytes, &lo).unwrap();
        let img = got.get("$.img").unwrap();
        assert!(img.is_ndarray(), "the array is located");
        assert_eq!(img.as_ndarray().unwrap().numel(), 1000);
    }
}
