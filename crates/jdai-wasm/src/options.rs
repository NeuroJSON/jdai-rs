// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The mapping from the JavaScript options object of `load`/`save` (and
//! friends) to jdai's [`LoadOptions`] / [`SaveOptions`], ported from
//! `jdi/bindings/wasm/jdai-api.js`'s `loadFlags` / `serialize` so the two
//! bindings accept the same option names and mean the same by them.
//!
//! The options are read off a JavaScript object with `Reflect::get`; a field
//! that is absent or `undefined` leaves jdai's default in place. The names are
//! the C++ binding's: `format`, `decode`, `order`, `soa`, `compression`,
//! `level`, `compressMin`, `shuffle`, `compact`, `keepOrder`, `indent`,
//! `floatDigits`, `encode`, `keys`, `numericArrays`, `mmap`.

use jdai::api::{format_from_name, Format, LoadOptions, MmapMode, SaveOptions};
use jdai::bjwrite::SoA;
use jdai::jdata::{DecodeOptions, OrderMode};
use jdai::json::NonFinite;
use js_sys::{Array, Reflect};
use wasm_bindgen::JsCast;
use wasm_bindgen::JsValue;

use crate::convert::js_error;

/// One option field of the JavaScript options object, or `None` when it is
/// absent or `undefined`.
fn field(o: &JsValue, name: &str) -> Option<JsValue> {
    if !o.is_object() {
        return None;
    }

    match Reflect::get(o, &JsValue::from_str(name)) {
        Ok(v) if !v.is_undefined() => Some(v),
        _ => None,
    }
}

/// A field as a string, or `None`.
fn field_str(o: &JsValue, name: &str) -> Option<String> {
    field(o, name).and_then(|v| v.as_string())
}

/// A field as a boolean, or `None`.
fn field_bool(o: &JsValue, name: &str) -> Option<bool> {
    field(o, name).and_then(|v| v.as_bool())
}

/// A field as a number, or `None`.
fn field_f64(o: &JsValue, name: &str) -> Option<f64> {
    field(o, name).and_then(|v| v.as_f64())
}

/// A format name as [`Format`]: "" / "auto" takes it from the bytes, else the
/// named format.
fn format_arg(o: &JsValue) -> Result<Format, JsValue> {
    let s = field_str(o, "format").unwrap_or_default();
    if s.is_empty() || s == "auto" {
        return Ok(Format::Auto);
    }

    format_from_name(&s).ok_or_else(|| {
        js_error(&format!(
            "unknown format '{s}' (json, bjdata, ubjson, msgpack, yaml or auto)"
        ))
    })
}

/// The `order` option: "keep" (the file's memory order), "C"/"row" or
/// "F"/"col".
fn order_mode(o: &JsValue) -> Result<OrderMode, JsValue> {
    match field_str(o, "order").unwrap_or_default().as_str() {
        "C" | "c" | "row" => Ok(OrderMode::RowMajor),
        "F" | "f" | "col" | "column" => Ok(OrderMode::ColMajor),
        _ => Ok(OrderMode::Keep),
    }
}

/// The `keys` option (a name, a list of them, or absent) as
/// [`LoadOptions::keys`].
fn key_list(o: &JsValue) -> Result<Vec<String>, JsValue> {
    let Some(keys) = field(o, "keys") else {
        return Ok(Vec::new());
    };

    if let Some(s) = keys.as_string() {
        return Ok(vec![s]);
    }

    if !keys.is_object() {
        return Ok(Vec::new());
    }

    let arr: Array = keys.unchecked_into();
    let mut out = Vec::with_capacity(arr.length() as usize);
    for i in 0..arr.length() {
        if let Some(s) = arr.get(i).as_string() {
            out.push(s);
        }
    }

    Ok(out)
}

/// The load options for `load` / `loads` / `convert`.
#[allow(clippy::field_reassign_with_default)]
pub fn load_options(o: &JsValue) -> Result<LoadOptions, JsValue> {
    let mut lo = LoadOptions::default();
    lo.format = format_arg(o)?;
    lo.decode = field_bool(o, "decode").unwrap_or(true);
    lo.jdata.order = order_mode(o)?;
    lo.binary.soa_columns = field_str(o, "soa").as_deref() == Some("columns");
    lo.json.numeric_arrays = field_bool(o, "numericArrays").unwrap_or(false);
    lo.json.integers = true; // 1 is an int, as JSON readers agree
    lo.keys = key_list(o)?;
    lo.mmap = field_bool(o, "mmap").unwrap_or(true);
    Ok(lo)
}

/// The decode options for `decode`: the memory order the JData annotations are
/// read back in.
#[allow(clippy::field_reassign_with_default)]
pub fn decode_options(o: &JsValue) -> Result<DecodeOptions, JsValue> {
    let mut d = DecodeOptions::default();
    d.order = order_mode(o)?;
    Ok(d)
}

/// The `compression` option (a codec name, or a list of them — applied from the
/// last to the first) as jdai's comma-joined codec string.
fn compression_arg(o: &JsValue) -> Result<String, JsValue> {
    let Some(c) = field(o, "compression") else {
        return Ok(String::new());
    };

    let mut names: Vec<String> = Vec::new();
    if let Some(s) = c.as_string() {
        names.push(s);
    } else if c.is_object() {
        let arr: Array = c.unchecked_into();
        for i in 0..arr.length() {
            if let Some(s) = arr.get(i).as_string() {
                names.push(s);
            }
        }

        if names.is_empty() {
            return Err(js_error("compression: an empty list of codecs"));
        }
    }

    let mut out = String::new();
    for (k, name) in names.iter().enumerate() {
        if names.len() > 1 && (name.is_empty() || name.contains(',')) {
            return Err(js_error(&format!("compression: a codec name '{name}'")));
        }

        if !name.is_empty() && !jdai_codecs::zmat::has_method(name) {
            return Err(js_error(&format!("unknown compression '{name}'")));
        }

        if k > 0 {
            out.push(',');
        }

        out.push_str(name);
    }

    Ok(out)
}

/// The `shuffle` option (absent or false: none, true: by the element size, or
/// an int) as jdai's i64.
fn shuffle_arg(o: &JsValue) -> Result<i64, JsValue> {
    let Some(shuffle) = field(o, "shuffle") else {
        return Ok(0);
    };

    if let Some(b) = shuffle.as_bool() {
        return Ok(if b { -1 } else { 0 });
    }

    Ok(shuffle.as_f64().unwrap_or(0.0) as i64)
}

/// The `soa` option (absent or false: off, true or 'col': columns, 'row': rows)
/// as [`SoA`].
fn soa_arg(o: &JsValue) -> Result<SoA, JsValue> {
    let Some(soa) = field(o, "soa") else {
        // jdai's C++ default is columns; an absent option means the default
        return Ok(SoA::Column);
    };

    if let Some(b) = soa.as_bool() {
        return Ok(if b { SoA::Column } else { SoA::Off });
    }

    match field_str(o, "soa").unwrap_or_default().as_str() {
        "row" | "r" => Ok(SoA::Row),
        "col" | "c" | "column" => Ok(SoA::Column),
        _ => Ok(SoA::Column),
    }
}

/// The `indent` option (a number of spaces, or "\t") as the JSON writer's
/// indentation string.
fn indent_arg(o: &JsValue) -> Option<String> {
    let indent = field(o, "indent")?;

    if let Some(s) = indent.as_string() {
        return Some(s);
    }

    let n = indent.as_f64()?;
    Some(if n <= 0.0 {
        "\n".to_string() // indent=0: newlines without indentation
    } else {
        " ".repeat(n as usize)
    })
}

/// The save options for `save` / `dumps` / `convert`, mirroring the C++
/// `serialize`.
#[allow(clippy::field_reassign_with_default)]
pub fn save_options(o: &JsValue) -> Result<SaveOptions, JsValue> {
    let mut so = SaveOptions::default();
    so.format = format_arg(o)?;
    so.encode = field_bool(o, "encode").unwrap_or(true);
    so.jdata.compression = compression_arg(o)?;
    so.jdata.level = field_f64(o, "level").unwrap_or(0.0) as i32;
    // BJData holds N-D arrays natively (in either memory order): no annotation
    // needed for them
    so.jdata.annotate_nd = false;
    so.jdata.keep_order = field_bool(o, "keepOrder").unwrap_or(true);
    so.jdata.compress_min = field_f64(o, "compressMin").unwrap_or(300.0) as u64;
    so.jdata.shuffle = shuffle_arg(o)?;

    if let Some(indent) = indent_arg(o) {
        so.json.indent = indent;
    }

    so.json.float_digits = field_f64(o, "floatDigits").unwrap_or(0.0) as i32;
    so.json.nonfinite = match field_str(o, "nonfinite").unwrap_or_default().as_str() {
        "null" => NonFinite::Null,
        "literal" => NonFinite::Literal,
        "jdata" => NonFinite::JData,
        _ => NonFinite::Auto,
    };
    so.binary.soa = soa_arg(o)?;
    so.binary.compact = field_bool(o, "compact").unwrap_or(false);
    so.binary.typed_list_min = 0; // a list stays a list
    so.json.float_point = true; // 1.0 stays a float

    match field_bool(o, "mmap") {
        Some(true) => so.mmap = MmapMode::On,
        Some(false) => so.mmap = MmapMode::Off,
        None => {} // the default, Auto
    }

    Ok(so)
}
