// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! jdai in a few lines: build a document, read and change it, write it as JSON
//! text and BJData bytes and read it back, find values by a JSON-Mmap path or a
//! JSON Pointer, and handle errors.
//!
//! Run with `cargo run -p jdai --example hello_jdata`.

use jdai::api::{load_bytes, save_bytes, Format, LoadOptions, SaveOptions};
use jdai::json::{self, JsonWriteOptions};
use jdai::value::{NdArray, Order, Value};
use jdai::DType;

fn main() -> jdai::Result<()> {
    // build a document: objects, lists, strings and typed numbers
    let mut doc = Value::object();
    doc.set("name", Value::string("scan"));
    let mut subject = Value::object();
    subject.set("id", Value::string("s01"));
    subject.set("age", Value::integer(31, DType::Int32));
    doc.set("subject", subject);
    doc.set(
        "tags",
        Value::list(vec![Value::string("T1"), Value::string("MNI")]),
    );
    // numbers of one type are a typed 1-D array (stored as such in BJData)
    let voxel: Vec<u8> = [1.0f64, 1.0, 1.5]
        .iter()
        .flat_map(|d| d.to_le_bytes())
        .collect();
    doc.set(
        "voxel",
        Value::nd(NdArray::from_bytes(
            DType::Double,
            vec![3],
            Order::RowMajor,
            false,
            voxel,
        )?),
    );

    // or parse it from JSON text: the same document
    let same = json::parse(
        r#"{"name": "scan", "subject": {"id": "s01", "age": 31}, "tags": ["T1", "MNI"], "voxel": [1.0, 1.0, 1.5]}"#,
    )?;
    let compact = JsonWriteOptions::default();
    println!(
        "built and parsed alike: {}",
        json::dump(&doc, &compact)? == json::dump(&same, &compact)?
    );

    // read and change it
    doc.set("modality", Value::string("MRI")); // members are created on assignment
    let id = doc.at("subject")?.at("id")?.as_str()?.to_string();
    let age = doc.at("subject")?.at("age")?.as_i64()?;
    let dz = doc.at("voxel")?.as_ndarray()?.get(2); // an element of the typed array
    println!("{id} is {age}, voxels are {dz} mm thick");
    for (key, value) in doc.at("subject")?.as_object()? {
        println!("  {}: {}", key.to_str_lossy(), value);
    }

    // JSON text, pretty-printed
    let pretty = JsonWriteOptions {
        indent: "  ".into(),
        ..Default::default()
    };
    println!("{}", json::dump(&doc, &pretty)?);

    // the same document as BJData bytes, and back
    let bytes = save_bytes(
        &doc,
        &SaveOptions {
            format: Format::Bjdata,
            ..Default::default()
        },
    )?;
    let back = load_bytes(&bytes, &LoadOptions::default())?;
    let text = json::dump(&doc, &compact)?;
    println!(
        "BJData: {} bytes, JSON: {} bytes; same: {}",
        bytes.len(),
        text.len(),
        back == doc
    );

    // find values by a JSON-Mmap path or a JSON Pointer
    let cfg = json::parse(r#"{"run": {"steps": [10, 20, 30], "label": "test"}}"#)?;
    println!(
        "{} {}",
        cfg.at_path("$.run.steps[1]")?,
        cfg.at_pointer("/run/label")?
    );

    // errors are values: a missing member, or a value of another kind
    if let Err(e) = cfg.at("missing") {
        println!("error: {e}");
    }
    if let Err(e) = cfg.at_path("$.run.label")?.as_i64() {
        println!("error: {e}");
    }

    if back == doc {
        Ok(())
    } else {
        std::process::exit(1)
    }
}
