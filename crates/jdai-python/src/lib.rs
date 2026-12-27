// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! jdai's Python module — the PyO3 port of `jdi/bindings/python/jdai_python.cpp`,
//! so numpy and Python can use jdai: `jdai.load`, `jdai.save`, `jdai.dumps`,
//! `jdai.loads` and the rest, with numpy arrays for the typed N-D arrays.
//!
//! This is the FFI boundary into Python, so it is one of the places `unsafe`
//! lives (as in [`jdai-ffi`](../jdai_ffi/index.html)); the `jdai` library itself
//! stays `#![forbid(unsafe_code)]`.

// The #[pyfunction] wrapper PyO3 generates converts a `PyResult`'s error with
// `Into::into`, which for a function that already returns `PyErr` is the identity
// conversion; clippy sees that as a useless conversion at the signature. It is
// PyO3's boilerplate, not ours (as jdai-ffi allows the lints its own boundary draws).
#![allow(clippy::useless_conversion)]

mod convert;
mod direct;
mod options;
mod regions;

use ::jdai::bjwrite::SoA;
use pyo3::prelude::*;

// A jdai error, as the C++ binding's `JdaiError`: a `ValueError` subclass, so
// `except ValueError` also catches it.
pyo3::create_exception!(
    jdai,
    JdaiError,
    pyo3::exceptions::PyValueError,
    "A jdai error."
);

/// A BJData extension value (`'E'`): an integer type id and its bytes, as
/// `jdi`'s `PyExtension`.
// from_py_object: an Extension passed back in (to dumps) is taken by value
#[pyclass(from_py_object)]
#[derive(Clone)]
struct Extension {
    type_id: u64,
    data: Vec<u8>,
}

impl Extension {
    /// An extension value from a jdai one.
    fn from_jdai(e: &::jdai::value::Extension) -> Extension {
        Extension {
            type_id: e.type_id,
            data: e.bytes.clone(),
        }
    }
}

#[pymethods]
impl Extension {
    #[new]
    fn py_new(r#type: u64, data: Vec<u8>) -> Self {
        Extension {
            type_id: r#type,
            data,
        }
    }

    /// The type id.
    #[getter]
    fn get_type(&self) -> u64 {
        self.type_id
    }

    #[setter]
    fn set_type(&mut self, v: u64) {
        self.type_id = v;
    }

    /// The payload bytes.
    #[getter]
    fn get_data<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        Ok(pyo3::types::PyBytes::new(py, &self.data))
    }

    #[setter]
    fn set_data(&mut self, v: Vec<u8>) {
        self.data = v;
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.type_id == other.type_id && self.data == other.data
    }

    fn __repr__(&self) -> String {
        format!(
            "jdai.Extension(type={}, data={:?})",
            self.type_id,
            String::from_utf8_lossy(&self.data)
        )
    }
}

/// Whether the `keys` argument is a single string (rather than a list of keys):
/// a single key comes back as its value, not as a one-member object. The C++
/// binding's `key_list`'s `single`.
fn keys_single(keys: Option<&Bound<'_, PyAny>>) -> bool {
    keys.is_some_and(|k| k.cast::<pyo3::types::PyString>().is_ok())
}

/// The C++ binding's `keyed`: when keys were asked for, the loaded object must
/// hold every one of them (else a `KeyError` naming the missing), and a single
/// string key comes back as its value rather than a one-member object.
fn keyed(v: ::jdai::value::Value, keys: &[String], single: bool) -> PyResult<::jdai::value::Value> {
    if keys.is_empty() {
        return Ok(v);
    }

    let mut missing = Vec::new();

    for k in keys {
        if v.get(k).is_none() {
            missing.push(k.clone());
        }
    }

    if !missing.is_empty() {
        return Err(pyo3::exceptions::PyKeyError::new_err(missing.join(", ")));
    }

    if single {
        Ok(v.get(&keys[0])
            .cloned()
            .unwrap_or(::jdai::value::Value::Null))
    } else {
        Ok(v)
    }
}

/// Read a document. `format`: 'auto' (from the file name or the bytes), 'json',
/// 'bjdata', 'ubjson', 'msgpack', 'yaml'. `decode`: turn JData annotations into
/// numpy arrays. `order`: 'keep' (the file's memory order), 'C' or 'F'. `soa`:
/// structure-of-arrays records as 'records' or 'columns'. `keys`: read only
/// these top-level members (a name, a list, or `$`-paths). `view`: uncompressed
/// BJData arrays as numpy views of the mapped file instead of copies.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (path, format="auto", decode=true, order="keep", soa="records", keys=None, mmap=true, view=false))]
fn load(
    path: &Bound<'_, PyAny>,
    format: &str,
    decode: bool,
    order: &str,
    soa: &str,
    keys: Option<&Bound<'_, PyAny>>,
    mmap: bool,
    view: bool,
    py: Python<'_>,
) -> PyResult<Py<PyAny>> {
    let single = keys_single(keys);
    // a file object (anything with read() that is not a path): read it and
    // load the bytes; a text-mode file is JSON, a binary one is sniffed
    if path.hasattr("read")? && path.cast::<pyo3::types::PyString>().is_err() {
        let data = path.call_method0("read")?;

        if let Ok(s) = data.cast::<pyo3::types::PyString>() {
            let fmt = if format.is_empty() || format == "auto" {
                "json"
            } else {
                format
            };

            let o = options::load_options(fmt, decode, order, soa, false, keys, mmap)?;
            return load_owned(convert::encode_surrogateescape(s)?, o, single, py);
        }

        if let Ok(b) = data.cast::<pyo3::types::PyBytes>() {
            let o = options::load_options(format, decode, order, soa, false, keys, mmap)?;
            return load_owned(b.as_bytes().to_vec(), o, single, py);
        }

        return Err(pyo3::exceptions::PyTypeError::new_err(
            "jdai.load: a file object's read() must return bytes or str",
        ));
    }

    let path = options::path_arg(path)?;
    let o = options::load_options(format, decode, order, soa, view, keys, mmap)?;

    if o.keys.is_empty() {
        // straight to Python objects
        let mut b = direct::PyBuilder::new(py);
        let r = ::jdai::api::load_to(&path, &mut b, &o);
        return b.finish(r);
    }

    let v = ::jdai::api::load(&path, &o).map_err(convert::jdai_err)?;
    let v = keyed(v, &o.keys, single)?;
    convert::value_to_py(&v, py)
}

/// Read a document from bytes (or str: JSON or YAML text). Options as for
/// [`load`].
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (data, format="auto", decode=true, order="keep", soa="records", keys=None, mmap=true))]
fn loads(
    data: &Bound<'_, PyAny>,
    format: &str,
    decode: bool,
    order: &str,
    soa: &str,
    keys: Option<&Bound<'_, PyAny>>,
    mmap: bool,
    py: Python<'_>,
) -> PyResult<Py<PyAny>> {
    let single = keys_single(keys);
    let bytes = if let Ok(s) = data.cast::<pyo3::types::PyString>() {
        // a str is encoded with surrogateescape, the mirror of what `dumps`
        // returns: a lone surrogate (a byte that was not UTF-8) goes back to
        // that byte, so a document round-trips through text exactly
        convert::encode_surrogateescape(s)?
    } else if let Ok(b) = data.cast::<pyo3::types::PyBytes>() {
        b.as_bytes().to_vec()
    } else {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "jdai.loads: expected bytes or str",
        ));
    };

    let o = options::load_options(format, decode, order, soa, false, keys, mmap)?;
    load_owned(bytes, o, single, py)
}

/// The document in these bytes, as Python objects.
fn load_owned(
    bytes: Vec<u8>,
    mut o: ::jdai::api::LoadOptions,
    single: bool,
    py: Python<'_>,
) -> PyResult<Py<PyAny>> {
    if !o.keys.is_empty() {
        let v = ::jdai::api::load_bytes(&bytes, &o).map_err(convert::jdai_err)?;
        let v = keyed(v, &o.keys, single)?;
        return convert::value_to_py(&v, py);
    }

    // straight to Python objects, compressed payloads decoded where they are
    let owner = std::sync::Arc::new(::jdai::value::Owner::owned(bytes));
    o.binary.input_owner = Some(std::sync::Arc::clone(&owner));
    let mut b = direct::PyBuilder::new(py);
    let r = ::jdai::api::load_bytes_to(owner.bytes(), &mut b, &o);
    b.finish(r)
}

/// Write a document. `format`: 'auto' (from the file name; BJData otherwise),
/// 'json', 'bjdata', 'ubjson', 'msgpack', 'yaml'. `encode`: store numpy arrays
/// as JData annotations where the format needs them. `compression`: None, a
/// codec name, or a list of them. See the C++ binding's `save` for the rest.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (obj, path, format="auto", encode=true, compression=None, level=0, compress_min=300, annotate=false, shuffle=None, chunks=None, indent=None, float_digits=0, nonfinite="jdata", soa=SoA::Column, soa_threshold=0.5, compact=false, mmap=None, r#enum=true, align=0))]
fn save(
    obj: &Bound<'_, PyAny>,
    path: &Bound<'_, PyAny>,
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
    #[pyo3(from_py_with = options::soa_arg)] soa: SoA,
    soa_threshold: f64,
    compact: bool,
    mmap: Option<&Bound<'_, PyAny>>,
    r#enum: bool,
    align: usize,
    py: Python<'_>,
) -> PyResult<()> {
    // a file object (anything with write() that is not a path): a text-mode one
    // takes JSON, a binary one BJData, as the C++ binding does
    if path.hasattr("write")? && path.cast::<pyo3::types::PyString>().is_err() {
        let fmt = if format.is_empty() || format == "auto" {
            if path.hasattr("encoding")? {
                "json"
            } else {
                "bjdata"
            }
        } else {
            format
        };

        let o = options::save_options(
            fmt,
            encode,
            compression,
            level,
            compress_min,
            annotate,
            shuffle,
            chunks,
            indent,
            float_digits,
            nonfinite,
            soa,
            soa_threshold,
            compact,
            mmap,
            r#enum,
            align,
        )?;
        let v = convert::py_to_value(obj, py)?;
        let data = save_to_py(&v, &o, py)?;
        path.call_method1("write", (data,))?;

        return Ok(());
    }

    let path = options::path_arg(path)?;
    let v = convert::py_to_value(obj, py)?;
    let o = options::save_options(
        format,
        encode,
        compression,
        level,
        compress_min,
        annotate,
        shuffle,
        chunks,
        indent,
        float_digits,
        nonfinite,
        soa,
        soa_threshold,
        compact,
        mmap,
        r#enum,
        align,
    )?;
    ::jdai::api::save(&path, &v, &o).map_err(convert::jdai_err)
}

/// Write a document to bytes (BJData by default; format='json' or 'yaml' gives
/// str). Options as for [`save`].
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (obj, format="bjdata", encode=true, compression=None, level=0, compress_min=300, annotate=false, shuffle=None, chunks=None, indent=None, float_digits=0, nonfinite="jdata", soa=SoA::Column, soa_threshold=0.5, compact=false, mmap=None, r#enum=true, align=0))]
fn dumps(
    obj: &Bound<'_, PyAny>,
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
    #[pyo3(from_py_with = options::soa_arg)] soa: SoA,
    soa_threshold: f64,
    compact: bool,
    mmap: Option<&Bound<'_, PyAny>>,
    r#enum: bool,
    align: usize,
    py: Python<'_>,
) -> PyResult<Py<PyAny>> {
    let v = convert::py_to_value(obj, py)?;
    let o = options::save_options(
        format,
        encode,
        compression,
        level,
        compress_min,
        annotate,
        shuffle,
        chunks,
        indent,
        float_digits,
        nonfinite,
        soa,
        soa_threshold,
        compact,
        mmap,
        r#enum,
        align,
    )?;
    save_to_py(&v, &o, py)
}

/// The serialized document as a Python object: a `str` for JSON and YAML, bytes
/// for the rest, as `dumps` returns and `save` writes to a file object.
fn save_to_py(
    v: &::jdai::value::Value,
    o: &::jdai::api::SaveOptions,
    py: Python<'_>,
) -> PyResult<Py<PyAny>> {
    let bytes = ::jdai::api::save_bytes(v, o).map_err(convert::jdai_err)?;

    // JSON and YAML are text; the rest are bytes. The text carries the raw bytes
    // the writer produced (invalid UTF-8 kept as-is), so decode it with the same
    // surrogateescape the C++ binding uses: the round trip is exact.
    if matches!(
        o.format,
        ::jdai::api::Format::Json | ::jdai::api::Format::Yaml
    ) {
        Ok(convert::decode_surrogateescape(&bytes, py)?
            .into_any()
            .unbind())
    } else {
        Ok(pyo3::types::PyBytes::new(py, &bytes).into_any().unbind())
    }
}

/// JData-annotate the numpy arrays in a value, as `save` would: N-D, complex and
/// compressed arrays become dicts with `_ArrayType_`, `_ArraySize_`,
/// `_ArrayData_` / `_ArrayZipData_` ... (`base64`: the payloads as text, for
/// JSON). The annotated value, ready for a format with no arrays of its own.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (obj, compression=None, level=0, compress_min=300, annotate=false, shuffle=None, chunks=None, base64=false, r#enum=true))]
fn encode(
    obj: &Bound<'_, PyAny>,
    compression: Option<&Bound<'_, PyAny>>,
    level: i32,
    compress_min: u64,
    annotate: bool,
    shuffle: Option<&Bound<'_, PyAny>>,
    chunks: Option<&Bound<'_, PyAny>>,
    base64: bool,
    r#enum: bool,
    py: Python<'_>,
) -> PyResult<Py<PyAny>> {
    let mut o = options::save_options(
        "bjdata",
        true,
        compression,
        level,
        compress_min,
        annotate,
        shuffle,
        chunks,
        None,
        0,
        "jdata",
        SoA::Column,
        0.5,
        false,
        None,
        r#enum,
        0,
    )?;
    o.jdata.base64 = base64;
    let v = convert::py_to_value(obj, py)?;
    let e = ::jdai::jdata::encode(&v, &o.jdata).map_err(convert::jdai_err)?;
    convert::value_to_py(&e, py)
}

/// Turn the JData annotations in a value back into numpy arrays (`order`:
/// 'keep', 'C' or 'F').
#[pyfunction]
#[pyo3(signature = (obj, order="keep"))]
fn decode(obj: &Bound<'_, PyAny>, order: &str, py: Python<'_>) -> PyResult<Py<PyAny>> {
    let d = options::decode_options(order)?;
    let v = convert::py_to_value(obj, py)?;
    let r = ::jdai::jdata::decode(&v, &d).map_err(convert::jdai_err)?;
    convert::value_to_py(&r, py)
}

/// Replace one top-level member of a file that has a JSON-Mmap table, in place:
/// where the old value was when the new one fits there, else appended (the old
/// place then holds a `_DataReplace_` stub naming it). The options are `save`'s;
/// `repack`: repack the file afterwards when more than this share of it is moved
/// data (0: never).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (path, key, obj, format="auto", encode=true, compression=None, level=0, compress_min=300, annotate=false, shuffle=None, chunks=None, indent=None, float_digits=0, nonfinite="jdata", soa=SoA::Column, soa_threshold=0.5, compact=false, mmap=None, r#enum=true, align=0, repack=0.0))]
fn update(
    path: &Bound<'_, PyAny>,
    key: &str,
    obj: &Bound<'_, PyAny>,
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
    #[pyo3(from_py_with = options::soa_arg)] soa: SoA,
    soa_threshold: f64,
    compact: bool,
    mmap: Option<&Bound<'_, PyAny>>,
    r#enum: bool,
    align: usize,
    repack: f64,
    py: Python<'_>,
) -> PyResult<()> {
    let path = options::path_arg(path)?;
    let o = options::save_options(
        format,
        encode,
        compression,
        level,
        compress_min,
        annotate,
        shuffle,
        chunks,
        indent,
        float_digits,
        nonfinite,
        soa,
        soa_threshold,
        compact,
        mmap,
        r#enum,
        align,
    )?;
    let v = convert::py_to_value(obj, py)?;
    ::jdai::api::update(&path, key, &v, &o).map_err(convert::jdai_err)?;
    if repack > 0.0 && ::jdai::api::moved_fraction(&path).map_err(convert::jdai_err)? > repack {
        ::jdai::api::repack(&path, "", 16).map_err(convert::jdai_err)?;
    }

    Ok(())
}

/// The share of a file's bytes after its document: values and chunks moved by
/// updates, and what they left behind (0: nothing moved).
#[pyfunction]
fn moved_fraction(path: &Bound<'_, PyAny>) -> PyResult<f64> {
    let path = options::path_arg(path)?;
    ::jdai::api::moved_fraction(&path).map_err(convert::jdai_err)
}

/// Rewrite a file with a JSON-Mmap table compactly (as h5repack): values and
/// chunks moved by updates put back in place, what updates left behind dropped,
/// chunk lists written again with fresh slack and a new chunk index. Nothing is
/// decoded or recompressed. `out`: write there instead of replacing `path`.
/// Returns (bytes before, bytes after).
#[pyfunction]
#[pyo3(signature = (path, out=None, slack=16))]
fn repack(
    path: &Bound<'_, PyAny>,
    out: Option<&Bound<'_, PyAny>>,
    slack: usize,
) -> PyResult<(u64, u64)> {
    let path = options::path_arg(path)?;
    let out = match out {
        Some(o) => options::path_arg(o)?,
        None => String::new(),
    };
    ::jdai::api::repack(&path, &out, slack).map_err(convert::jdai_err)
}

/// The number of threads jdai uses (compression, array decoding).
#[pyfunction]
fn threads() -> usize {
    jdai_codecs::parallel::threads()
}

/// Set the number of threads jdai uses (0: the default, at most 8).
#[pyfunction]
fn set_threads(n: i32) {
    jdai_codecs::parallel::set_threads(n);
}

/// The most memory, in bytes, that freed large arrays keep for the next ones
/// (default 256 MiB; 0: none).
#[pyfunction]
fn set_buffer_cache(bytes: usize) {
    ::jdai::set_buffer_cache(bytes);
}

/// Testing only, as in the C++ binding: whether `save`/`dumps` write BJData
/// straight from the Python objects or through a jdai tree. This port always
/// takes the tree path — which writes the same bytes — so the switch is
/// accepted and ignored; the C++ suite's same-bytes check still holds.
#[pyfunction]
fn _set_direct(_on: bool) {}

/// The `jdai` module.
#[pymodule]
fn jdai(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", ::jdai::api::version())?;
    m.add("JdaiError", m.py().get_type::<JdaiError>())?;
    m.add_class::<Extension>()?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    m.add_function(wrap_pyfunction!(loads, m)?)?;
    m.add_function(wrap_pyfunction!(save, m)?)?;
    m.add_function(wrap_pyfunction!(dumps, m)?)?;
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(update, m)?)?;
    m.add_function(wrap_pyfunction!(moved_fraction, m)?)?;
    m.add_function(wrap_pyfunction!(repack, m)?)?;
    m.add_function(wrap_pyfunction!(regions::mmap, m)?)?;
    m.add_function(wrap_pyfunction!(regions::load_region, m)?)?;
    m.add_function(wrap_pyfunction!(regions::update_region, m)?)?;
    m.add_function(wrap_pyfunction!(threads, m)?)?;
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(set_buffer_cache, m)?)?;
    m.add_function(wrap_pyfunction!(_set_direct, m)?)?;
    Ok(())
}
