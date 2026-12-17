// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Records: a list of objects with the same members, stored in BJData as a
//! structure of arrays (one typed column per member), and read back.
//!
//! Run with `cargo run -p jdai --example records`.

use jdai::api::{load_bytes, save_bytes, Format, LoadOptions, SaveOptions};
use jdai::json;
use jdai::value::Value;
use jdai::DType;

fn main() -> jdai::Result<()> {
    // 64 electrodes, each an object with the same members
    let electrodes: Vec<Value> = (0..64)
        .map(|k| {
            let mut e = Value::object();
            e.set("name", Value::string(format!("E{}", k + 1)));
            e.set("x", Value::number(DType::Double, 0.1 * k as f64));
            e.set("y", Value::number(DType::Double, 0.2 * k as f64));
            e.set("z", Value::number(DType::Double, 0.3 * k as f64));
            e.set("channel", Value::integer(k, DType::Int32));
            e
        })
        .collect();

    let mut session = Value::object();
    session.set("date", Value::string("2026-11-27"));
    session.set("electrodes", Value::records(electrodes));
    let list = session.at("electrodes")?;
    println!("{}", json::dump(list.at_index(0)?, &Default::default())?);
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

    // and come back as records
    let back = load_bytes(&bytes, &LoadOptions::default())?;
    let last = back.at("electrodes")?.at_index(63)?;
    println!(
        "{} at ({}, {}, {})",
        last.at("name")?,
        last.at("x")?,
        last.at("y")?,
        last.at("z")?
    );

    if back.at("electrodes")?.size() == 64 && last.at("channel")?.as_i64()? == 63 {
        Ok(())
    } else {
        std::process::exit(1)
    }
}
