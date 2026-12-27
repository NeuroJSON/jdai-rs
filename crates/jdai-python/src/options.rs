// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The mapping from the Python keyword arguments of `load`/`save` (and friends)
//! to jdai's [`LoadOptions`] / [`SaveOptions`], ported from `jdi`'s
//! `jdai_python.cpp` `format_arg` / `load_options` / `save_options` so the two
//! bindings accept the same arguments and mean the same by them.

use jdai::api::{format_from_name, Format, LoadOptions, MmapMode, SaveOptions};
use jdai::bjwrite::SoA;
use jdai::jdata::{DecodeOptions, OrderMode};
use jdai::json::NonFinite;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt, PyString};

/// A format name as [`Format`]: "" / "auto" takes it from the file name or the
/// bytes, else the named format.
pub fn format_arg(s: &str) -> PyResult<Format> {
    if s.is_empty() {
        return Ok(Format::Auto);
    }

    if s == "mp" || s == "msgpk" {
        return Ok(Format::MessagePack);
    }

    format_from_name(s).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "unknown format '{s}' (json, bjdata, ubjson, msgpack, yaml or auto)"
        ))
    })
}

fn value_error(msg: &str) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(msg.to_string())
}

/// A path argument: a `str`, `bytes`, or any `os.PathLike` (a `pathlib.Path`,
/// etc.), as the string jdai opens.
pub fn path_arg(ob: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(s) = ob.cast::<PyString>() {
        return Ok(s.to_str()?.to_string());
    }

    if let Ok(b) = ob.cast::<pyo3::types::PyBytes>() {
        return Ok(String::from_utf8_lossy(b.as_bytes()).into_owned());
    }

    // os.PathLike: __fspath__() -> str or bytes
    if let Ok(fs) = ob.getattr("__fspath__") {
        let res = fs.call0()?;

        if let Ok(s) = res.cast::<PyString>() {
            return Ok(s.to_str()?.to_string());
        }

        if let Ok(b) = res.cast::<pyo3::types::PyBytes>() {
            return Ok(String::from_utf8_lossy(b.as_bytes()).into_owned());
        }

        return Err(pyo3::exceptions::PyTypeError::new_err(
            "__fspath__() must return str or bytes",
        ));
    }

    Err(pyo3::exceptions::PyTypeError::new_err(
        "expected a path: str, bytes or os.PathLike",
    ))
}

/// The `order` argument: "keep" (the file's memory order), "C"/"row" or
/// "F"/"col".
pub fn order_mode(order: &str) -> PyResult<OrderMode> {
    match order {
        "C" | "c" | "row" => Ok(OrderMode::RowMajor),
        "F" | "f" | "col" | "column" => Ok(OrderMode::ColMajor),
        "" | "keep" | "K" => Ok(OrderMode::Keep),
        _ => Err(value_error("order must be 'keep', 'C' or 'F'")),
    }
}

/// The decode options for `decode`: the memory order the JData annotations are
/// read back in.
#[allow(clippy::field_reassign_with_default)]
pub fn decode_options(order: &str) -> PyResult<DecodeOptions> {
    let mut d = DecodeOptions::default();
    d.order = order_mode(order)?;
    Ok(d)
}

/// The `keys` argument (a name, a list of them, or None) as [`LoadOptions::keys`].
pub fn key_list(keys: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    let Some(keys) = keys else {
        return Ok(Vec::new());
    };

    if let Ok(s) = keys.cast::<PyString>() {
        return Ok(vec![s.to_str()?.to_string()]);
    }

    let mut out = Vec::new();
    for k in keys.try_iter()? {
        out.push(k?.extract()?);
    }

    Ok(out)
}

/// The load options for `load` / `loads`.
#[allow(clippy::too_many_arguments, clippy::field_reassign_with_default)]
pub fn load_options(
    format: &str,
    decode: bool,
    order: &str,
    soa: &str,
    zero_copy: bool,
    keys: Option<&Bound<'_, PyAny>>,
    mmap: bool,
) -> PyResult<LoadOptions> {
    let mut o = LoadOptions::default();
    o.format = format_arg(format)?;
    o.decode = decode;
    o.jdata.order = order_mode(order)?;
    o.binary.soa_columns = match soa {
        "columns" => true,
        "" | "records" => false,
        _ => return Err(value_error("soa must be 'records' or 'columns'")),
    };
    o.binary.zero_copy = zero_copy;
    o.json.integers = true; // 1 is an int, as json.loads reads it
    o.keys = key_list(keys)?;
    o.mmap = mmap;
    Ok(o)
}

/// The compression argument (None, a codec name, or a list of them — applied
/// from the last to the first) as jdai's comma-joined codec string.
fn compression_arg(compression: Option<&Bound<'_, PyAny>>) -> PyResult<String> {
    let Some(c) = compression else {
        return Ok(String::new());
    };

    let mut names: Vec<String> = Vec::new();
    if let Ok(s) = c.cast::<PyString>() {
        names.push(s.to_str()?.to_string());
    } else {
        for k in c.try_iter()? {
            names.push(k?.to_string());
        }

        if names.is_empty() {
            return Err(value_error("compression: an empty list of codecs"));
        }
    }

    let mut out = String::new();
    for (k, name) in names.iter().enumerate() {
        if names.len() > 1 && (name.is_empty() || name.contains(',')) {
            return Err(value_error(&format!("compression: a codec name '{name}'")));
        }

        if !name.is_empty() && !jdai_codecs::zmat::has_method(name) {
            return Err(value_error(&format!("unknown compression '{name}'")));
        }

        out.push_str(if k > 0 { "," } else { "" });
        out.push_str(name);
    }

    Ok(out)
}

/// The `shuffle` argument (None or False: none, True: by the element size, or an
/// int) as jdai's i64.
fn shuffle_arg(shuffle: Option<&Bound<'_, PyAny>>) -> PyResult<i64> {
    let Some(shuffle) = shuffle else {
        return Ok(0);
    };

    if let Ok(b) = shuffle.cast::<PyBool>() {
        return Ok(if b.is_true() { -1 } else { 0 });
    }

    shuffle.extract::<i64>()
}

/// The `chunks` argument ("auto", a shape, False: one payload, or a dict with
/// 'shape'/'index'/'slack'/'constants') applied to the options.
fn chunks_arg(chunks: Option<&Bound<'_, PyAny>>, o: &mut SaveOptions) -> PyResult<()> {
    let Some(chunks) = chunks else {
        return Ok(());
    };

    // {"shape": "auto" or [...], "index": bool, "slack": int, "constants": bool}
    let shape: Bound<'_, PyAny>;
    if let Ok(d) = chunks.cast::<pyo3::types::PyDict>() {
        if let Some(v) = d.get_item("index")? {
            o.jdata.chunk_index = v.extract()?;
        }

        if let Some(v) = d.get_item("constants")? {
            o.jdata.chunk_constants = v.extract()?;
        }

        if let Some(v) = d.get_item("slack")? {
            o.binary.chunk_slack = v.extract()?;
        }

        match d.get_item("shape")? {
            Some(s) => shape = s,
            None => return Ok(()),
        }
    } else {
        shape = chunks.clone();
    }

    if let Ok(s) = shape.cast::<PyString>() {
        if s.to_str()? != "auto" {
            return Err(value_error(
                "chunks must be 'auto', a shape, or a dict with 'shape'",
            ));
        }

        o.jdata.chunk_auto = true;
    } else if let Ok(b) = shape.cast::<PyBool>() {
        // (before the integers: a Python bool is one)
        if b.is_true() {
            return Err(value_error(
                "chunks must be 'auto', a shape, False (one payload), or a dict with 'shape'",
            ));
        }

        o.jdata.block_bytes = 0;
    } else if shape.is_none() {
        // {"shape": None}: as chunks=None
    } else if shape.cast::<PyInt>().is_ok() {
        o.jdata.chunks.push(shape.extract::<u64>()?);
    } else {
        for c in shape.try_iter()? {
            o.jdata.chunks.push(c?.extract::<u64>()?);
        }
    }

    Ok(())
}

/// The `soa` argument (None or False: off, True or 'col': columns, 'row': rows)
/// as [`SoA`], the extractor of the argument in `save` / `dumps` / `update`.
///
/// The argument's default is the Rust expression `SoA::Column` (what the C++
/// binding's `py::arg("soa") = "col"` default means), and an explicit `None`
/// reaches this extractor as the Python `None` object, so "omitted" and
/// "explicitly None" stay distinguishable — which an `Option` parameter cannot
/// express, PyO3 handing both the same `None`.
pub fn soa_arg(soa: &Bound<'_, PyAny>) -> PyResult<SoA> {
    if soa.is_none() {
        return Ok(SoA::Off);
    }

    if let Ok(b) = soa.cast::<PyBool>() {
        return Ok(if b.is_true() { SoA::Column } else { SoA::Off });
    }

    let s: String = soa.extract()?;
    match s.as_str() {
        "row" | "r" => Ok(SoA::Row),
        "col" | "c" | "column" => Ok(SoA::Column),
        _ => Err(value_error("soa must be None, 'col' or 'row'")),
    }
}

/// The save options for `save` / `dumps`, mirroring the C++ `save_options`.
#[allow(clippy::too_many_arguments, clippy::field_reassign_with_default)]
pub fn save_options(
    format: &str,
    encode: bool,
    compression: Option<&Bound<'_, PyAny>>,
    level: i32,
    compress_min: u64,
    annotate: bool,
    shuffle: Option<&Bound<'_, PyAny>>,
    chunks: Option<&Bound<'_, PyAny>>,
    indent: Option<&Bound<'_, PyAny>>,
    float_digits: i32,
    nonfinite: &str,
    soa: SoA,
    soa_threshold: f64,
    compact: bool,
    mmap: Option<&Bound<'_, PyAny>>,
    enums: bool,
    align: usize,
) -> PyResult<SaveOptions> {
    let mut o = SaveOptions::default();
    o.format = format_arg(format)?;
    o.encode = encode;
    o.jdata.compression = compression_arg(compression)?;
    o.jdata.level = level;
    // BJData holds N-D arrays natively (in either memory order): no annotation
    // needed for them
    o.jdata.annotate_nd = false;
    o.jdata.keep_order = true;
    o.jdata.compress_min = compress_min;
    o.jdata.annotate = annotate;
    o.jdata.shuffle = shuffle_arg(shuffle)?;
    chunks_arg(chunks, &mut o)?;

    if let Some(indent) = indent {
        if let Ok(s) = indent.cast::<PyString>() {
            o.json.indent = s.to_str()?.to_string();
        } else {
            let n = indent.extract::<i32>()?;
            o.json.indent = if n <= 0 {
                "\n".to_string() // indent=0: newlines without indentation, as json.dumps
            } else {
                " ".repeat(n as usize)
            };
        }
    }

    o.json.float_digits = float_digits;
    o.json.nonfinite = match nonfinite {
        "null" => NonFinite::Null,
        "literal" => NonFinite::Literal,
        "jdata" => NonFinite::JData,
        _ => {
            return Err(value_error(
                "nonfinite must be 'jdata', 'null' or 'literal'",
            ))
        }
    };
    o.binary.soa = soa;
    o.binary.soa_threshold = soa_threshold;
    o.binary.compact = compact;
    o.binary.typed_list_min = 0; // a list stays a list (numpy arrays are the typed ones)
    o.json.float_point = true; // 1.0 stays a float, as json.dumps writes it

    if let Some(mmap) = mmap {
        o.mmap = if mmap.extract::<bool>()? {
            MmapMode::On
        } else {
            MmapMode::Off
        };
    }

    o.jdata.enums = enums;
    o.binary.align = align;
    Ok(o)
}
