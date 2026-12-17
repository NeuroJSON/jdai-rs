// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! jdai in a few lines: build a document, read and change it, write it as JSON
//! text and BJData bytes and read it back, find values by a JSON-Mmap path or a
//! JSON Pointer, and handle errors.
//!
//! Run with `cargo run -p jdai --example hello_jdata`.

use jdai::api::{load_bytes, save_bytes, Format, LoadOptions, SaveOptions};
use jdai::json::{self, JsonWriteOptions};
use jdai::{jdata, Value};

fn main() -> jdai::Result<()> {
    // build a document: objects, lists, strings and numbers, written as JSON;
    // a Vec of numbers is a typed 1-D array (stored as such in BJData)
    let mut doc = jdata!({
        "name": "scan",
        "subject": {"id": "s01", "age": 31},
        "tags": ["T1", "MNI"],
        "voxel": (vec![1.0, 1.0, 1.5])
    });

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
    doc["modality"] = "MRI".into(); // members are created on assignment
    doc["tags"].push("3T");
    let id: String = doc["subject"]["id"].get_as()?;
    let age: i32 = doc["subject"]["age"].get_as()?;
    let voxel: Vec<f64> = doc["voxel"].get_as()?; // from the typed array
    println!("{id} is {age}, voxels are {} mm thick", voxel[2]);
    for (key, value) in doc["subject"].items() {
        println!("  {key}: {value}");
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
        "{} {} {}",
        cfg.at_path("$.run.steps[1]")?,
        cfg.at_pointer("/run/label")?,
        cfg["run"]["steps"][2]
    );

    // a missing member reads as null with [], and is an error with at();
    // a value of another kind is an error
    println!("missing: {}", cfg["missing"].is_null());
    if let Err(e) = cfg.at("missing") {
        println!("error: {e}");
    }
    if let Err(e) = cfg["run"]["label"].get_as::<i64>() {
        println!("error: {e}");
    }

    if back == doc && back["modality"] == Value::string("MRI") {
        Ok(())
    } else {
        std::process::exit(1)
    }
}
