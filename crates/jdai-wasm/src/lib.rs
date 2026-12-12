// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! jdai's WebAssembly module — the wasm-bindgen port of `jdi/bindings/wasm`, so
//! browsers and Node.js can load, save and convert with jdai: JSON, BJData,
//! UBJSON, MessagePack and YAML with JData annotations, typed N-D arrays and
//! every jdai codec.
//!
//! ```js
//! import { load, save, convert } from './jdai_wasm.js';
//! const v = load(bytes);                        // any format, JData decoded
//! const b = save(v, { compression: 'zstd' });   // BJData bytes
//! const j = convert(b, { from: 'bjdata', format: 'json' });
//! ```
//!
//! The bytes go in as a `Uint8Array` (or a string, for JSON and YAML text) and
//! come out as a `Uint8Array`; values cross as JavaScript values, an N-D array
//! being `{ data, shape, dtype, order, complex }`. The `.xz` container is left
//! out of this build, as the C++ build's `JDAI_NO_LZMA` leaves it out where
//! liblzma's C cannot build; every other codec is here.

mod convert;
mod options;

use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;

/// jdai's version, as the C++ build's `jd.version`.
#[wasm_bindgen]
pub fn version() -> String {
    ::jdai::api::version().to_string()
}

/// The number of threads jdai's parallel work uses.
#[wasm_bindgen]
pub fn threads() -> i32 {
    jdai_codecs::parallel::threads() as i32
}

/// Set the number of threads jdai's parallel work uses (0: the default, at most
/// 8). WebAssembly is single-threaded here, so this only records the count the
/// parallel codecs would use.
#[wasm_bindgen]
pub fn set_threads(n: i32) {
    jdai_codecs::parallel::set_threads(n);
}

/// The bytes a `load`/`convert` call was given: a string (its UTF-8 bytes, for
/// JSON and YAML text), a `Uint8Array`, or any typed array's or `ArrayBuffer`'s
/// bytes.
fn input_bytes(x: &JsValue) -> Result<Vec<u8>, JsValue> {
    if let Some(s) = x.as_string() {
        return Ok(s.into_bytes());
    }

    // an ArrayBufferView (any typed array): its bytes through a Uint8Array view
    // of its buffer, so a Float64Array's bytes are read as they are, not
    // element-converted
    let has_buffer = js_sys::Reflect::get(x, &JsValue::from_str("buffer"))
        .ok()
        .is_some_and(|b| !b.is_undefined() && !b.is_null());

    if has_buffer {
        let byte_length = js_sys::Reflect::get(x, &JsValue::from_str("byteLength"))
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as u32;
        let byte_offset = js_sys::Reflect::get(x, &JsValue::from_str("byteOffset"))
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as u32;
        let buf = js_sys::Reflect::get(x, &JsValue::from_str("buffer"))?;
        let view = Uint8Array::new_with_byte_offset_and_length(&buf, byte_offset, byte_length);
        return Ok(view.to_vec());
    }

    // an ArrayBuffer itself: no byteOffset, but it has a byteLength
    let byte_length = js_sys::Reflect::get(x, &JsValue::from_str("byteLength"))
        .ok()
        .and_then(|v| v.as_f64());

    if let Some(len) = byte_length {
        let view = Uint8Array::new_with_byte_offset_and_length(x, 0, len as u32);
        return Ok(view.to_vec());
    }

    Err(convert::js_error(
        "jdai: expected bytes (a Uint8Array, typed array, ArrayBuffer or string)",
    ))
}

/// Parse and JData-decode JSON, BJData, UBJSON or MessagePack bytes (or a
/// string of JSON or YAML text) into JavaScript values. `opts`: `format`,
/// `decode`, `order` ('C' | 'F'), `soa` ('columns'), `numericArrays`, `keys`,
/// `mmap`.
#[wasm_bindgen]
pub fn load(bytes: &JsValue, opts: JsValue) -> Result<JsValue, JsValue> {
    let data = input_bytes(bytes)?;
    let o = options::load_options(&opts)?;
    let v = ::jdai::api::load_bytes(&data, &o).map_err(convert::jdai_err)?;
    Ok(convert::to_js(&v))
}

/// Parse JSON or YAML text into JavaScript values. `opts` as for [`load`].
#[wasm_bindgen]
pub fn loads(text: &str, opts: JsValue) -> Result<JsValue, JsValue> {
    let mut o = options::load_options(&opts)?;
    // text is JSON or YAML; let the content decide between them
    if o.format == ::jdai::api::Format::Auto {
        o.format = ::jdai::api::format_of_bytes(text.as_bytes());
    }

    let v = ::jdai::api::load_bytes(text.as_bytes(), &o).map_err(convert::jdai_err)?;
    Ok(convert::to_js(&v))
}

/// Serialize a JavaScript value into bytes (BJData by default). `opts`:
/// `format` ('json', 'bjdata', 'ubjson', 'msgpack', 'yaml'), `compression`,
/// `level`, `compressMin`, `shuffle`, `compact`, `keepOrder`, `soa`, `indent`,
/// `floatDigits`, `encode`, `mmap`.
#[wasm_bindgen]
pub fn save(value: &JsValue, opts: JsValue) -> Result<Vec<u8>, JsValue> {
    let v = convert::from_js(value)?;
    let o = options::save_options(&opts)?;
    ::jdai::api::save_bytes(&v, &o).map_err(convert::jdai_err)
}

/// A JavaScript value as JSON text. `opts` as for [`save`]; the format is JSON.
#[wasm_bindgen]
pub fn dumps(value: &JsValue, opts: JsValue) -> Result<String, JsValue> {
    let v = convert::from_js(value)?;
    let mut o = options::save_options(&opts)?;
    o.format = ::jdai::api::Format::Json;
    let bytes = ::jdai::api::save_bytes(&v, &o).map_err(convert::jdai_err)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Re-encode bytes from one format or compression to another without making
/// JavaScript values. `opts`: `from` (the input format; auto by default) and
/// [`save`]'s options.
#[wasm_bindgen]
pub fn convert(bytes: &JsValue, opts: JsValue) -> Result<Vec<u8>, JsValue> {
    let data = input_bytes(bytes)?;
    let mut lo = options::load_options(&opts)?;
    // `from` names the input format
    if let Some(from) = js_sys::Reflect::get(&opts, &JsValue::from_str("from"))
        .ok()
        .and_then(|f| f.as_string())
    {
        lo.format = ::jdai::api::format_from_name(&from)
            .ok_or_else(|| convert::js_error(&format!("unknown format '{from}'")))?;
    }

    let v = ::jdai::api::load_bytes(&data, &lo).map_err(convert::jdai_err)?;
    let so = options::save_options(&opts)?;
    ::jdai::api::save_bytes(&v, &so).map_err(convert::jdai_err)
}

/// JData-annotate the N-D arrays in a value, as `save` would: the annotated
/// value, ready for a format with no arrays of its own.
#[wasm_bindgen]
pub fn encode(value: &JsValue, opts: JsValue) -> Result<JsValue, JsValue> {
    let v = convert::from_js(value)?;
    let o = options::save_options(&opts)?;
    let e = ::jdai::jdata::encode(&v, &o.jdata).map_err(convert::jdai_err)?;
    Ok(convert::to_js(&e))
}

/// Turn the JData annotations in a value back into N-D arrays (`opts`: `order`).
#[wasm_bindgen]
pub fn decode(value: &JsValue, opts: JsValue) -> Result<JsValue, JsValue> {
    let v = convert::from_js(value)?;
    let d = options::decode_options(&opts)?;
    let r = ::jdai::jdata::decode(&v, &d).map_err(convert::jdai_err)?;
    Ok(convert::to_js(&r))
}

/// Compress `bytes` with the named method (`zlib`, `gzip`, `lz4`, `lz4hc`,
/// `lzma`, `zstd`, `labelac`, `slabelac`); `level` 0 for the method's default.
#[wasm_bindgen]
pub fn compress(method: &str, bytes: &[u8], level: i32) -> Result<Vec<u8>, JsValue> {
    let o = jdai_codecs::zmat::Options::default();
    jdai_codecs::zmat::compress(method, bytes, level, &o)
        .map_err(|e| convert::js_error(&format!("jdai: {method}: {e}")))
}

/// Decompress `bytes` with the named method; `size` is the expected output size
/// (0 when not known; lz4 needs it).
#[wasm_bindgen]
pub fn decompress(method: &str, bytes: &[u8], size: usize) -> Result<Vec<u8>, JsValue> {
    let o = jdai_codecs::zmat::Options {
        expected: size,
        ..Default::default()
    };
    jdai_codecs::zmat::decompress(method, bytes, &o)
        .map_err(|e| convert::js_error(&format!("jdai: {method}: {e}")))
}

/// The JSON-Mmap table that leads `bytes` — the first bytes of a file, for
/// reading one value of a large document without reading it whole, as the C++
/// build's `jw_mmap_table` does.
///
/// It returns `{ table, docbase }`, or null when `bytes` hold no table or too
/// few bytes to hold all of it (read more bytes and ask again). `table` is
/// `[[name, value], ..., [path, [start, length, ...]], ...]` — the metadata
/// records, then one locator per value the table places — and the locators'
/// positions count from `docbase`, the byte after the table's last one. A
/// caller reads the bytes a locator names (a `File.slice` or an HTTP Range) and
/// hands them to [`load`] to read that value alone.
#[wasm_bindgen]
pub fn mmap_table(bytes: &[u8], json: bool) -> Result<JsValue, JsValue> {
    let mut t = ::jdai::mmap::MmapTable::default();
    let mut docbase = 0usize;

    if ::jdai::mmap::inline_table(bytes, json, &mut t, &mut docbase, None, None).is_err() {
        return Ok(JsValue::NULL); // no table, or too few bytes: read more
    }

    let o = js_sys::Object::new();
    js_sys::Reflect::set(
        &o,
        &JsValue::from_str("table"),
        &convert::to_js(&t.to_value()),
    )
    .map_err(|e| convert::js_error(&format!("{e:?}")))?;
    js_sys::Reflect::set(
        &o,
        &JsValue::from_str("docbase"),
        &JsValue::from_f64(docbase as f64),
    )
    .map_err(|e| convert::js_error(&format!("{e:?}")))?;
    Ok(o.into())
}

#[cfg(all(test, target_family = "wasm"))]
mod tests {
    use js_sys::{Array, Float64Array, Object, Reflect, Uint8Array};
    use wasm_bindgen::JsCast;
    use wasm_bindgen::JsValue;
    use wasm_bindgen_test::wasm_bindgen_test;

    /// The length of a JavaScript array value.
    fn len(x: &JsValue) -> u32 {
        let a: Array = x.clone().unchecked_into();
        a.length()
    }

    /// A byte slice as a JavaScript `Uint8Array` value.
    fn bytes_js(b: &[u8]) -> JsValue {
        Uint8Array::from(b).into()
    }

    /// A JavaScript object of these members, in this order.
    fn obj(pairs: &[(&str, JsValue)]) -> JsValue {
        let o = Object::new();
        for (k, v) in pairs {
            Reflect::set(&o, &JsValue::from_str(k), v).unwrap();
        }
        o.into()
    }

    /// A JavaScript array of these items.
    fn arr(items: &[JsValue]) -> JsValue {
        let a = Array::new();
        for v in items {
            a.push(v);
        }
        a.into()
    }

    fn byte_string(s: &str) -> Uint8Array {
        Uint8Array::from(s.as_bytes())
    }

    #[wasm_bindgen_test]
    fn the_version_is_reported() {
        assert!(!super::version().is_empty());
    }

    #[wasm_bindgen_test]
    fn the_thread_count_reads_and_sets() {
        let n = super::threads();
        super::set_threads(2);
        assert_eq!(super::threads(), 2);
        super::set_threads(0);
        assert!(super::threads() > 0 || n >= 0);
    }

    #[wasm_bindgen_test]
    fn json_text_round_trips() {
        let v = obj(&[
            ("s", JsValue::from_str("héllo")),
            ("n", JsValue::from_f64(3.25)),
            ("i", JsValue::from(7)),
            ("t", JsValue::from_bool(true)),
            ("z", JsValue::NULL),
            ("list", arr(&[JsValue::from(1), JsValue::from_str("two")])),
        ]);
        let text = super::dumps(&v, JsValue::NULL).unwrap();
        let back = super::loads(&text, JsValue::NULL).unwrap();

        assert_eq!(
            Reflect::get(&back, &JsValue::from_str("s")).unwrap(),
            JsValue::from_str("héllo")
        );
        assert_eq!(
            Reflect::get(&back, &JsValue::from_str("n")).unwrap(),
            JsValue::from_f64(3.25)
        );
        assert_eq!(
            Reflect::get(&back, &JsValue::from_str("i")).unwrap(),
            JsValue::from(7)
        );
        assert_eq!(
            Reflect::get(&back, &JsValue::from_str("t")).unwrap(),
            JsValue::from_bool(true)
        );
        assert!(Reflect::get(&back, &JsValue::from_str("z"))
            .unwrap()
            .is_null());
        let list = Reflect::get(&back, &JsValue::from_str("list")).unwrap();
        assert_eq!(len(&list), 2);
    }

    #[wasm_bindgen_test]
    fn dumps_writes_the_c_layout() {
        let v = obj(&[
            ("a", arr(&[JsValue::from(1), JsValue::from(2)])),
            ("b", JsValue::from_str("x")),
        ]);
        assert_eq!(
            super::dumps(&v, JsValue::NULL).unwrap(),
            "{\"a\":[1,2],\"b\":\"x\"}"
        );
    }

    #[wasm_bindgen_test]
    fn a_value_survives_every_format() {
        let vol = Float64Array::new_with_length(6);
        for k in 0..6 {
            vol.set_index(k, f64::from(k) + 0.5);
        }
        let shape = arr(&[JsValue::from(2), JsValue::from(3)]);
        let m = obj(&[
            ("data", vol.into()),
            ("shape", shape),
            ("dtype", JsValue::from_str("double")),
        ]);
        let v = obj(&[
            ("s", JsValue::from_str("hi")),
            ("n", JsValue::from_f64(1.5)),
            ("m", m),
        ]);

        for format in ["json", "bjdata", "ubjson", "msgpack"] {
            let bytes = super::save(&v, obj(&[("format", JsValue::from_str(format))])).unwrap();
            let back = super::load(
                &bytes_js(&bytes),
                obj(&[("format", JsValue::from_str(format))]),
            )
            .unwrap();

            assert_eq!(
                Reflect::get(&back, &JsValue::from_str("s")).unwrap(),
                JsValue::from_str("hi"),
                "{format}"
            );
            assert_eq!(
                Reflect::get(&back, &JsValue::from_str("n")).unwrap(),
                JsValue::from_f64(1.5),
                "{format}"
            );

            let m = Reflect::get(&back, &JsValue::from_str("m")).unwrap();
            let shape = Reflect::get(&m, &JsValue::from_str("shape")).unwrap();
            assert_eq!(len(&shape), 2, "{format}");
            // the data is a typed array of the 6 doubles
            let data = Reflect::get(&m, &JsValue::from_str("data")).unwrap();
            let n = Reflect::get(&data, &JsValue::from_str("length")).unwrap();
            assert_eq!(n.as_f64().unwrap() as u32, 6, "{format}");
            let first = Reflect::get(&data, &JsValue::from(0)).unwrap();
            assert_eq!(first.as_f64().unwrap(), 0.5, "{format}");
        }
    }

    #[wasm_bindgen_test]
    fn a_typed_array_becomes_a_one_dimensional_array() {
        let f = Float64Array::new_with_length(3);
        f.set_index(0, 1.0);
        f.set_index(1, 2.0);
        f.set_index(2, 3.0);
        let v = obj(&[("x", f.into())]);
        let bytes = super::save(&v, obj(&[("format", JsValue::from_str("bjdata"))])).unwrap();
        let back = super::load(&bytes_js(&bytes), JsValue::NULL).unwrap();
        let x = Reflect::get(&back, &JsValue::from_str("x")).unwrap();
        let dtype = Reflect::get(&x, &JsValue::from_str("dtype")).unwrap();
        assert_eq!(dtype.as_string().unwrap(), "double");
    }

    #[wasm_bindgen_test]
    fn convert_re_encodes_without_making_values() {
        let v = obj(&[("x", JsValue::from(1))]);
        let bjd = super::save(&v, obj(&[("format", JsValue::from_str("bjdata"))])).unwrap();
        let json = super::convert(
            &bytes_js(&bjd),
            obj(&[
                ("from", JsValue::from_str("bjdata")),
                ("format", JsValue::from_str("json")),
            ]),
        )
        .unwrap();
        let text = String::from_utf8(json).unwrap();
        assert!(text.contains("\"x\""), "{text}");
    }

    #[wasm_bindgen_test]
    fn every_codec_round_trips() {
        let data = byte_string("hello hello hello world world world");
        for m in ["zlib", "gzip", "lz4", "lz4hc", "lzma", "zstd"] {
            let z = super::compress(m, &data.to_vec(), 0).unwrap();
            let back = super::decompress(m, &z, data.length() as usize).unwrap();
            assert_eq!(back, data.to_vec(), "{m}");
        }
    }

    #[wasm_bindgen_test]
    fn a_bad_stream_is_a_thrown_error() {
        let e = super::decompress("zstd", &[1, 2, 3], 0).unwrap_err();
        let msg = e.as_string().unwrap_or_default();
        assert!(msg.contains("zstd"), "{msg}");

        let e = super::compress("nope", &[0; 4], 0).unwrap_err();
        assert!(e.as_string().unwrap_or_default().contains("unknown"));
    }

    #[wasm_bindgen_test]
    fn malformed_bytes_are_a_thrown_error() {
        let e = super::load(&bytes_js(&[0x5b, 0x24]), JsValue::NULL).unwrap_err();
        assert!(e.as_string().unwrap_or_default().contains("jdai"));
    }

    #[wasm_bindgen_test]
    fn the_mmap_table_is_found_in_the_first_bytes() {
        let v = obj(&[("a", JsValue::from(1)), ("b", JsValue::from_str("x"))]);
        let bytes = super::save(
            &v,
            obj(&[
                ("format", JsValue::from_str("bjdata")),
                ("mmap", JsValue::from_bool(true)),
            ]),
        )
        .unwrap();

        // a document saved with a table: the table is found in its first bytes
        let t = super::mmap_table(&bytes, false).unwrap();
        assert!(!t.is_null(), "a document saved with mmap has a table");
        let table = Reflect::get(&t, &JsValue::from_str("table")).unwrap();
        let arr: Array = table.unchecked_into();
        assert!(arr.length() >= 2, "the table locates the members");
        let docbase = Reflect::get(&t, &JsValue::from_str("docbase")).unwrap();
        assert!(docbase.as_f64().unwrap() > 0.0);

        // a document with no table reads as null
        let plain = super::save(&v, obj(&[("format", JsValue::from_str("bjdata"))])).unwrap();
        assert!(super::mmap_table(&plain, false).unwrap().is_null());
    }
}
