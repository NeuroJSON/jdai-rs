// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Records: a list of objects with the same members, here the fields of a Rust
//! struct, stored in BJData as a structure of arrays (one typed column per
//! member), and read back into the structs.
//!
//! Run with `cargo run -p jdai --example records`.

use jdai::api::{load_bytes, save_bytes, Format, LoadOptions, SaveOptions};
use jdai::{jdai_define_type, jdata, json, Value};

/// One electrode; jdai_define_type! makes it an object of its fields and back,
/// and a Vec of them a list of records.
#[derive(Debug, PartialEq)]
struct Electrode {
    name: String,
    x: f64,
    y: f64,
    z: f64,
    channel: i32,
}
jdai_define_type!(Electrode, name, x, y, z, channel);

fn main() -> jdai::Result<()> {
    // 64 electrodes, each an object with the same members
    let electrodes: Vec<Electrode> = (0..64)
        .map(|k| Electrode {
            name: format!("E{}", k + 1),
            x: 0.1 * k as f64,
            y: 0.2 * k as f64,
            z: 0.3 * k as f64,
            channel: k,
        })
        .collect();

    let session = jdata!({"date": "2026-11-27", "electrodes": (&electrodes[..])});
    let list = &session["electrodes"];
    println!("{}", json::dump(&list[0], &Default::default())?);
    println!("a list of {} records: {}", list.size(), list.is_records());

    // in BJData, the records are written as columns
    let bytes = save_bytes(
        &session,
        &SaveOptions {
            format: Format::Bjdata,
            ..Default::default()
        },
    )?;
    let text = json::dump(&session, &Default::default())?;
    println!("BJData: {} bytes (JSON: {})", bytes.len(), text.len());

    // and come back as the structs
    let back = load_bytes(&bytes, &LoadOptions::default())?;
    let again: Vec<Electrode> = back["electrodes"].get_as()?;
    let last = &again[63];
    println!("{} at ({}, {}, {})", last.name, last.x, last.y, last.z);

    if again == electrodes && back["date"] == Value::string("2026-11-27") {
        Ok(())
    } else {
        std::process::exit(1)
    }
}
