// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The bridge between jdai's [`Value`] tree and JavaScript values: every value
//! goes out as the JavaScript it reads as (null, a boolean, a number, a string,
//! an array, an object, an N-D array object, an extension, or a big number) and
//! comes back the same way.
//!
//! This mirrors `jdi/bindings/wasm/jdai-api.js`'s `toJS` / `fromJS`. jdai keeps
//! its array bytes little-endian, which is what WebAssembly is, so a typed
//! array of the matching element type reads them in place. An N-D array is a
//! plain object `{ data, shape, dtype, order, complex }`, the shape the C++
//! binding's `JDArray` has; `data` is a typed array (a `Uint8Array` for a 1-D
//! `byte` array and a string for a 1-D `char` array, as jdai intends binary and
//! text).

use jdai::dtype::DType;
use jdai::value::{Kind, NdArray, Order, Value};
use js_sys::{Array, BigInt, Object, Reflect};
use std::str::FromStr;
use wasm_bindgen::JsCast;
use wasm_bindgen::JsValue;

/// The deepest nesting [`to_js`] / [`from_js`] walk before giving up (a cyclic
/// JavaScript container would otherwise loop forever), as the C++ `kMaxDepth`.
const MAX_DEPTH: usize = 1024;

/// The largest integer a JavaScript number holds exactly (2^53 - 1).
const MAX_SAFE: f64 = 9_007_199_254_740_991.0;

/// A jdai error as a thrown JavaScript `Error`, prefixed as the C++ binding's.
pub fn jdai_err(e: jdai::error::Error) -> JsValue {
    js_sys::Error::new(&format!("jdai: {e}")).into()
}

/// A plain JavaScript `Error`.
pub fn js_error(msg: &str) -> JsValue {
    js_sys::Error::new(msg).into()
}

// ----------------------------------------------------------------------
// element types
// ----------------------------------------------------------------------

/// The jdai element type a JavaScript typed array's constructor name stands
/// for, or `None` when there is none.
fn dtype_of_ctor(name: &str) -> Option<DType> {
    Some(match name {
        "Int8Array" => DType::Int8,
        "Uint8Array" => DType::UInt8,
        "Int16Array" => DType::Int16,
        "Uint16Array" => DType::UInt16,
        "Int32Array" => DType::Int32,
        "Uint32Array" => DType::UInt32,
        "BigInt64Array" => DType::Int64,
        "BigUint64Array" => DType::UInt64,
        "Float32Array" => DType::Single,
        "Float64Array" => DType::Double,
        _ => return None,
    })
}

/// The constructor name of a JavaScript value that is a typed array, or `None`.
fn typed_array_name(x: &JsValue) -> Option<String> {
    Reflect::get(x, &JsValue::from_str("constructor"))
        .ok()
        .and_then(|c| Reflect::get(&c, &JsValue::from_str("name")).ok())
        .and_then(|n| n.as_string())
}

// ----------------------------------------------------------------------
// jdai values to JavaScript
// ----------------------------------------------------------------------

/// A jdai value as the JavaScript value it reads as.
pub fn to_js(v: &Value) -> JsValue {
    to_js_depth(v, 0)
}

fn to_js_depth(v: &Value, depth: usize) -> JsValue {
    if depth > MAX_DEPTH {
        return js_error("jdai: nesting deeper than 1024 (a circular reference?)");
    }

    match v.kind() {
        Kind::Null => JsValue::NULL,
        Kind::Bool => JsValue::from_bool(v.as_bool().unwrap_or(false)),
        Kind::Number => number_to_js(v),
        Kind::String => {
            // a JS string is UTF-16 and has no surrogateescape, so the bytes a
            // string holds that are not UTF-8 show as the replacement character
            // (as they did when the parser decoded them lossily)
            let bytes = v.as_bytes().unwrap_or(&[]);
            JsValue::from_str(&String::from_utf8_lossy(bytes))
        }
        Kind::BigNum => bignum_to_js(v),
        Kind::Array => {
            let a = Array::new();
            for item in v.as_array().unwrap_or(&[]) {
                a.push(&to_js_depth(item, depth + 1));
            }
            a.into()
        }
        Kind::Object => {
            let o = Object::new();
            for (k, val) in v.as_object().unwrap_or(&[]) {
                // an object key is a JS string (UTF-16). JS has no
                // surrogateescape, so a key that is not UTF-8 is converted
                // lossily here -- a documented limit of the wasm binding, which
                // the Python binding (surrogateescape) and the C++ one (bytes)
                // do not have. A failed set cannot happen to one we just made.
                let _ = Reflect::set(
                    &o,
                    &JsValue::from_str(&k.to_str_lossy()),
                    &to_js_depth(val, depth + 1),
                );
            }
            o.into()
        }
        Kind::Nd => match v.as_ndarray() {
            Ok(a) => ndarray_to_js(a),
            Err(_) => JsValue::NULL,
        },
        Kind::Ext => match v.as_extension() {
            Ok(e) => {
                let o = Object::new();
                let _ = Reflect::set(
                    &o,
                    &JsValue::from_str("extType"),
                    &JsValue::from_f64(e.type_id as f64),
                );
                let _ = Reflect::set(
                    &o,
                    &JsValue::from_str("data"),
                    &bytes_to_uint8_array(&e.bytes),
                );
                o.into()
            }
            Err(_) => JsValue::NULL,
        },
    }
}

/// A jdai number as a JavaScript number, or a `BigInt` when an integer is too
/// large for one to hold exactly, as the C++ `toJS` does.
fn number_to_js(v: &Value) -> JsValue {
    if v.is_integer() {
        if v.is_unsigned() {
            let u = v.as_u64().unwrap_or(0);
            if u <= MAX_SAFE as u64 {
                JsValue::from_f64(u as f64)
            } else {
                BigInt::from(u).into()
            }
        } else {
            let i = v.as_i64().unwrap_or(0);
            let f = i as f64;
            if (-MAX_SAFE..=MAX_SAFE).contains(&f) {
                JsValue::from_f64(f)
            } else {
                BigInt::from(i).into()
            }
        }
    } else {
        JsValue::from_f64(v.as_double().unwrap_or(0.0))
    }
}

/// A big number (or a JData byte stream) as a `BigInt` when it is a whole
/// number, else a string, as the C++ `toJS` does.
fn bignum_to_js(v: &Value) -> JsValue {
    let bytes = v.as_bytes().unwrap_or(&[]);
    let s = String::from_utf8_lossy(bytes);
    let whole = !s.is_empty()
        && s.chars()
            .enumerate()
            .all(|(k, c)| c.is_ascii_digit() || (k == 0 && (c == '-' || c == '+')));

    if whole {
        // BigInt's string form parses a decimal string of any size; a leading
        // '+' is not allowed, so drop it
        let t = s.strip_prefix('+').unwrap_or(&s);
        if let Ok(b) = BigInt::from_str(t) {
            return b.into();
        }
    }

    JsValue::from_str(&s)
}

/// A typed N-D array as the JavaScript N-D array object `{ data, shape,
/// dtype, order, complex }`, or — for a 1-D `byte`/`char` array — the
/// `Uint8Array` / string it holds.
fn ndarray_to_js(a: &NdArray) -> JsValue {
    // a 1-D byte or char array is binary/text, not a numeric array
    if (a.dtype == DType::Byte || a.dtype == DType::Char) && a.dims.len() == 1 && !a.complex {
        if a.dtype == DType::Byte {
            return bytes_to_uint8_array(a.bytes());
        }

        return JsValue::from_str(&String::from_utf8_lossy(a.bytes()));
    }

    let o = Object::new();
    let _ = Reflect::set(&o, &JsValue::from_str("data"), &ndarray_data(a));

    let shape = Array::new();
    for &d in &a.dims {
        shape.push(&JsValue::from_f64(d as f64));
    }
    let _ = Reflect::set(&o, &JsValue::from_str("shape"), &shape);
    let _ = Reflect::set(
        &o,
        &JsValue::from_str("dtype"),
        &JsValue::from_str(a.dtype.name()),
    );
    let _ = Reflect::set(
        &o,
        &JsValue::from_str("order"),
        &JsValue::from_str(if a.order == Order::RowMajor { "C" } else { "F" }),
    );
    let _ = Reflect::set(
        &o,
        &JsValue::from_str("complex"),
        &JsValue::from_bool(a.complex),
    );
    o.into()
}

/// The typed array holding an N-D array's bytes. jdai keeps them
/// little-endian, which WebAssembly is, so the bytes are copied in as they are;
/// a complex array's interleaved pairs go in as twice the element count of the
/// base type, which the `complex` flag next to it explains.
fn ndarray_data(a: &NdArray) -> JsValue {
    let n: usize = a.dims.iter().map(|&d| d as usize).product();
    let es = a.dtype.size();
    let count = n * if a.complex { 2 } else { 1 };
    let bytes = a.bytes();
    let want = count * es;

    // build the typed array over a fresh buffer, then copy jdai's bytes into it
    // through a Uint8Array view of that buffer (each element type's own copy
    // wants a Rust slice of that type, and the bytes are already little-endian)
    let ta = make_typed_array(a.dtype, count as u32);
    let buf = Reflect::get(&ta, &JsValue::from_str("buffer")).ok();
    if let (Some(buf), true) = (buf, bytes.len() == want) {
        let view = js_sys::Uint8Array::new_with_byte_offset_and_length(&buf, 0, want as u32);
        view.copy_from(bytes);
    }

    ta
}

/// A new JavaScript typed array of `count` elements of `dtype`, empty.
fn make_typed_array(dtype: DType, count: u32) -> JsValue {
    macro_rules! ta {
        ($t:ty) => {
            <$t>::new_with_length(count).into()
        };
    }

    match dtype {
        DType::Int8 => ta!(js_sys::Int8Array),
        DType::UInt8 => ta!(js_sys::Uint8Array),
        DType::Int16 => ta!(js_sys::Int16Array),
        DType::UInt16 => ta!(js_sys::Uint16Array),
        DType::Int32 => ta!(js_sys::Int32Array),
        DType::UInt32 => ta!(js_sys::Uint32Array),
        DType::Int64 => ta!(js_sys::BigInt64Array),
        DType::UInt64 => ta!(js_sys::BigUint64Array),
        // a half has no typed array of its own: the raw half bits
        DType::Half => ta!(js_sys::Uint16Array),
        DType::Single => ta!(js_sys::Float32Array),
        DType::Double => ta!(js_sys::Float64Array),
        DType::Bool | DType::Char | DType::Byte => ta!(js_sys::Uint8Array),
    }
}

/// A byte slice as a JavaScript `Uint8Array` (a copy).
fn bytes_to_uint8_array(bytes: &[u8]) -> JsValue {
    js_sys::Uint8Array::from(bytes).into()
}

// ----------------------------------------------------------------------
// JavaScript to jdai values
// ----------------------------------------------------------------------

/// A JavaScript value as a jdai value: null, boolean, number, string, array,
/// object, a typed array (or an N-D array object) as a typed N-D array, or an
/// extension object.
pub fn from_js(x: &JsValue) -> Result<Value, JsValue> {
    from_js_depth(x, 0)
}

fn from_js_depth(x: &JsValue, depth: usize) -> Result<Value, JsValue> {
    if depth > MAX_DEPTH {
        return Err(js_error(
            "jdai: nesting deeper than 1024 (a circular reference?)",
        ));
    }

    if x.is_null_or_undefined() {
        return Ok(Value::Null);
    }

    if let Some(b) = x.as_bool() {
        return Ok(Value::Bool(b));
    }

    if x.is_bigint() {
        return bigint_to_value(x);
    }

    if let Some(n) = x.as_f64() {
        // a whole one keeps an integer type, as the C++ `integer` does
        return Ok(number_from_f64(n));
    }

    if let Some(s) = x.as_string() {
        return Ok(Value::string(s));
    }

    if x.is_array() {
        let a: Array = x.clone().unchecked_into();
        let mut items = Vec::with_capacity(a.length() as usize);
        for i in 0..a.length() {
            items.push(from_js_depth(&a.get(i), depth + 1)?);
        }

        return Ok(Value::list(items));
    }

    // a typed array: a 1-D numeric array of its element type
    if let Some(name) = typed_array_name(x) {
        if let Some(dtype) = dtype_of_ctor(&name) {
            return typed_array_to_value(x, dtype);
        }
    }

    if !x.is_object() {
        return Err(js_error(&format!(
            "jdai cannot store a value of type {}",
            x.js_typeof().as_string().unwrap_or_default()
        )));
    }

    // an N-D array object: { data: typed array, shape }
    let data = Reflect::get(x, &JsValue::from_str("data")).unwrap_or(JsValue::UNDEFINED);
    let shape = Reflect::get(x, &JsValue::from_str("shape")).unwrap_or(JsValue::UNDEFINED);
    if data.is_object() && shape.is_object() && !data.is_null() && !shape.is_null() {
        return nd_array_object_to_value(x, &data);
    }

    // a plain object
    let obj: Object = x.clone().unchecked_into();
    let keys = Object::keys(&obj);
    let mut members = Vec::with_capacity(keys.length() as usize);
    for i in 0..keys.length() {
        let key = keys.get(i);
        let key = key.as_string().unwrap_or_default();
        let val =
            Reflect::get(x, &JsValue::from_str(&key)).map_err(|e| js_error(&format!("{e:?}")))?;
        members.push((key, from_js_depth(&val, depth + 1)?));
    }

    Ok(Value::map(members))
}

/// A JavaScript number as a jdai number: a whole one the smallest integer type
/// that holds it, else a double.
fn number_from_f64(n: f64) -> Value {
    if n.is_finite() && n == n.trunc() && n.abs() <= MAX_SAFE {
        let i = n as i64;
        if i >= 0 {
            return Value::integer(
                i,
                if i < 256 {
                    DType::UInt8
                } else if i < 32_768 {
                    DType::Int16
                } else if i < 65_536 {
                    DType::UInt16
                } else if i <= i32::MAX as i64 {
                    DType::Int32
                } else if i <= u32::MAX as i64 {
                    DType::UInt32
                } else {
                    DType::Int64
                },
            );
        }

        return Value::integer(
            i,
            if i >= -128 {
                DType::Int8
            } else if i >= -32_768 {
                DType::Int16
            } else if i >= i32::MIN as i64 {
                DType::Int32
            } else {
                DType::Int64
            },
        );
    }

    Value::number(DType::Double, n)
}

/// A JavaScript `BigInt` as a jdai number: an Int64 when it fits one, a UInt64
/// when it fits that, else a big number's text.
fn bigint_to_value(x: &JsValue) -> Result<Value, JsValue> {
    let b = BigInt::new(x).map_err(|e| js_error(&format!("{e:?}")))?;

    if let Ok(i) = i64::try_from(b.clone()) {
        return Ok(Value::integer(i, DType::Int64));
    }

    if let Ok(u) = u64::try_from(b.clone()) {
        return Ok(Value::uinteger(u, DType::UInt64));
    }

    // beyond 64 bits: keep its decimal text as a big number
    let s = b
        .to_string(10)
        .map_err(|e| js_error(&format!("{e:?}")))?
        .as_string()
        .unwrap_or_default();
    Ok(Value::bignum(s))
}

/// A JavaScript typed array as a jdai N-D array.
fn typed_array_to_value(x: &JsValue, dtype: DType) -> Result<Value, JsValue> {
    let len = Reflect::get(x, &JsValue::from_str("length"))
        .map_err(|e| js_error(&format!("{e:?}")))?
        .as_f64()
        .unwrap_or(0.0) as usize;

    let bytes = typed_array_bytes(x, dtype, len)?;
    let a = NdArray::from_bytes(dtype, vec![len as u64], Order::RowMajor, false, bytes)
        .map_err(jdai_err)?;
    Ok(Value::nd(a))
}

/// A typed array's bytes as a `Vec<u8>`, read through a `Uint8Array` view of
/// its buffer (jdai's bytes are little-endian, which WebAssembly is).
fn typed_array_bytes(x: &JsValue, dtype: DType, len: usize) -> Result<Vec<u8>, JsValue> {
    let es = dtype.size();
    let byte_len = Reflect::get(x, &JsValue::from_str("byteLength"))
        .ok()
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as usize;
    let byte_off = Reflect::get(x, &JsValue::from_str("byteOffset"))
        .ok()
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as usize;

    let buf =
        Reflect::get(x, &JsValue::from_str("buffer")).map_err(|e| js_error(&format!("{e:?}")))?;
    let view =
        js_sys::Uint8Array::new_with_byte_offset_and_length(&buf, byte_off as u32, byte_len as u32);
    let all = view.to_vec();

    let mut out = vec![0u8; len * es];
    let n = (len * es).min(all.len());
    out[..n].copy_from_slice(&all[..n]);
    Ok(out)
}

/// An N-D array object `{ data, shape, dtype, order, complex }` as a jdai
/// N-D array.
fn nd_array_object_to_value(x: &JsValue, data: &JsValue) -> Result<Value, JsValue> {
    let dtype_name = Reflect::get(x, &JsValue::from_str("dtype"))
        .ok()
        .and_then(|d| d.as_string())
        .unwrap_or_default();
    let dtype = DType::from_name(&dtype_name)
        .ok_or_else(|| js_error(&format!("jdai: unknown element type {dtype_name}")))?;

    let shape =
        Reflect::get(x, &JsValue::from_str("shape")).map_err(|e| js_error(&format!("{e:?}")))?;
    let shape_arr: Array = shape.unchecked_into();
    let mut dims = Vec::with_capacity(shape_arr.length() as usize);
    for i in 0..shape_arr.length() {
        dims.push(shape_arr.get(i).as_f64().unwrap_or(0.0) as u64);
    }

    let order = Reflect::get(x, &JsValue::from_str("order"))
        .ok()
        .and_then(|o| o.as_string())
        .unwrap_or_else(|| "C".into());
    let order = if order == "F" || order == "f" {
        Order::ColMajor
    } else {
        Order::RowMajor
    };

    let complex = Reflect::get(x, &JsValue::from_str("complex"))
        .ok()
        .and_then(|c| c.as_bool())
        .unwrap_or(false);

    let bytes = nd_data_bytes(data)?;
    let a = NdArray::from_bytes(dtype, dims, order, complex, bytes).map_err(jdai_err)?;
    Ok(Value::nd(a))
}

/// An N-D array object's `data` as bytes: a typed array's, or a string's (a
/// 1-D char/byte array the C++ binding gives as text or binary).
fn nd_data_bytes(data: &JsValue) -> Result<Vec<u8>, JsValue> {
    if let Some(name) = typed_array_name(data) {
        if let Some(dt) = dtype_of_ctor(&name) {
            let len = Reflect::get(data, &JsValue::from_str("length"))
                .map_err(|e| js_error(&format!("{e:?}")))?
                .as_f64()
                .unwrap_or(0.0) as usize;
            return typed_array_bytes(data, dt, len);
        }
    }

    if let Some(s) = data.as_string() {
        return Ok(s.into_bytes());
    }

    Err(js_error("jdai: an N-D array's data must be a typed array"))
}
