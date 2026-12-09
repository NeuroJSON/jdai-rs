// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The one-call interface: [`load_bytes`] / [`save_bytes`] over buffers and
//! [`load`] / [`save`] over files, with the format taken from the options, the
//! path extension or the content (a port of the foundational part of
//! `src/api.cpp`).
//!
//! ```
//! use jdai::api::{save_bytes, load_bytes, Format, SaveOptions};
//! use jdai::value::Value;
//!
//! let v = Value::string("hello");
//! let mut o = SaveOptions::default();
//! o.format = Format::Json;
//! let text = save_bytes(&v, &o).unwrap();
//! assert_eq!(load_bytes(&text, &Default::default()).unwrap(), v);
//! ```
//!
//! # Limitations (later increments)
//!
//! This is the single-root, non-mmap layer only: the JSON-Mmap table that may
//! lead a document (multiple roots, `LoadOptions::keys`, in-place updates and
//! replacement records), `update`, `repack` and `ChunkedArray` are not ported
//! yet. YAML is read and written as JSON text until the YAML phase lands.

use crate::bjdata::{self, ReadOptions};
use crate::bjwrite::{self, WriteOptions};
use crate::error::Result;
use crate::jdata::{self, DecodeOptions, EncodeOptions};
use crate::json::{self, JsonReadOptions, JsonWriteOptions, NonFinite};
use crate::msgpack;
use crate::value::Value;

/// The stream format a document is in (C++ `jdai::Format`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Format {
    /// Take it from the path extension (files) or the content (bytes).
    #[default]
    Auto,
    /// JSON text.
    Json,
    /// BJData (binary JSON), Draft 4.
    Bjdata,
    /// UBJSON, Draft 12.
    Ubjson,
    /// MessagePack.
    MessagePack,
    /// YAML (experimental).
    Yaml,
}

/// The extension tables of C++ `jdai::format_of_path`: what a file name
/// suggests; [`Format::Auto`] when the extension is unknown or missing.
const JSON_EXTS: [&str; 11] = [
    "json", "jdt", "jnii", "jmsh", "jbids", "jdat", "jsn", "jmat", "jsnirf", "jdb_json", "jmmap",
];
const BJD_EXTS: [&str; 10] = [
    "bjd", "jdb", "bnii", "bmsh", "pmat", "jbat", "bjdata", "bsnirf", "jamm", "bmmap",
];

/// The format a file name suggests (`.json` `.jdt` `.jnii` `.jmsh` `.jbids`:
/// JSON; `.bjd` `.jdb` `.bnii` `.bmsh` `.pmat` `.jbat`: BJData; `.ubj`:
/// UBJSON; `.msgpack` `.mpk`: MessagePack; `.yaml` `.yml`: YAML), [`Format::Auto`]
/// when unknown.
///
/// Port of C++ `jdai::format_of_path`.
pub fn format_of_path(path: &str) -> Format {
    let e = lower_ext(path);

    if JSON_EXTS.contains(&e.as_str()) {
        return Format::Json;
    }

    if BJD_EXTS.contains(&e.as_str()) {
        return Format::Bjdata;
    }

    match e.as_str() {
        "ubj" | "ubjson" => Format::Ubjson,
        "msgpack" | "mpk" | "mp" => Format::MessagePack,
        "yaml" | "yml" => Format::Yaml,
        _ => Format::Auto,
    }
}

/// The part of a file name after the last `.`, lowercased; empty when there is
/// no dot, or when the dot belongs to a directory before the last `/` or `\`
/// (C++ `api.cpp`'s `lower_ext`).
fn lower_ext(path: &str) -> String {
    let slash = path.rfind(['/', '\\']);
    let dot = path.rfind('.');

    match dot {
        Some(d) if slash.is_none_or(|s| d >= s) => path[d + 1..].to_ascii_lowercase(),
        _ => String::new(),
    }
}

/// Whether `c` is one of the four white-space bytes JSON and BJData skip.
fn ws(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\r' | b'\n')
}

/// JSON or BJData for the value starting at `p[k]` (a bracket, or a scalar's
/// first byte); C++ `api.cpp`'s `sniff`.
fn sniff(p: &[u8], k: usize, depth: usize) -> Format {
    let c = p[k];

    if c == b'"' || c == b'-' || c.is_ascii_digit() || c == b't' || c == b'f' || c == b'n' {
        return Format::Json;
    }

    if (c != b'{' && c != b'[') || depth > 64 {
        return Format::Bjdata;
    }

    // after the bracket: JSON allows white space, BJData a marker never does
    let q = k + 1;

    if q >= p.len() || ws(p[q]) {
        return Format::Json;
    }

    let d = p[q];

    if c == b'{' {
        return if d == b'"' || d == b'}' {
            Format::Json
        } else {
            Format::Bjdata
        };
    }

    if d == b']' {
        return Format::Json; // [] reads the same in both
    }

    // a nested bracket or a marker: decided by the inner value
    sniff(p, q, depth + 1)
}

/// The format the bytes look like: a UTF-8 byte order mark makes it JSON, the
/// first non-white-space byte decides between MessagePack (its map, array and
/// string type bytes) and, via [`sniff`], JSON text or BJData.
///
/// Port of C++ `jdai::format_of_bytes`.
pub fn format_of_bytes(p: &[u8]) -> Format {
    if p.len() >= 3 && p[..3] == [0xEF, 0xBB, 0xBF] {
        return Format::Json;
    }

    let mut k = 0;

    while k < p.len() && ws(p[k]) {
        k += 1;
    }

    if k >= p.len() {
        return Format::Json; // nothing but white space: the parser says so
    }

    let c = p[k];

    // MessagePack maps, arrays and strings have type bytes no JSON or BJData
    // document starts with
    if (0x80..=0xBF).contains(&c) || (0xDC..=0xDF).contains(&c) {
        return Format::MessagePack;
    }

    sniff(p, k, 0)
}

/// The name of a format (`"json"`, `"bjdata"`, `"ubjson"`, `"msgpack"`,
/// `"yaml"`; `"auto"` for [`Format::Auto`]).
///
/// Port of C++ `jdai::format_name`.
pub fn format_name(f: Format) -> &'static str {
    match f {
        Format::Json => "json",
        Format::Bjdata => "bjdata",
        Format::Ubjson => "ubjson",
        Format::MessagePack => "msgpack",
        Format::Yaml => "yaml",
        Format::Auto => "auto",
    }
}

/// The format a name stands for, case-insensitive (`"json"`, `"jdata"`,
/// `"jdt"`; `"bjdata"`, `"bjd"`, `"binary"`, `"jdb"`; `"ubjson"`, `"ubj"`;
/// `"msgpack"`, `"messagepack"`, `"mpk"`; `"yaml"`, `"yml"`; `"auto"`), or
/// `None` when the name is unknown.
///
/// Port of C++ `jdai::format_from_name` (its `false` return is `None`).
pub fn format_from_name(name: &str) -> Option<Format> {
    match name.to_ascii_lowercase().as_str() {
        "json" | "jdata" | "jdt" => Some(Format::Json),
        "bjdata" | "bjd" | "binary" | "jdb" => Some(Format::Bjdata),
        "ubjson" | "ubj" => Some(Format::Ubjson),
        "msgpack" | "messagepack" | "mpk" => Some(Format::MessagePack),
        "yaml" | "yml" => Some(Format::Yaml),
        "auto" => Some(Format::Auto),
        _ => None,
    }
}

/// How a document is read (C++ `jdai::LoadOptions`, without the JSON-Mmap
/// table fields: `keys` and `mmap` come with the mmap file integration).
#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// The format to read as; [`Format::Auto`] takes it from the path extension
    /// (files) or the content (bytes).
    pub format: Format,
    /// Decode the JData annotations (C++ default: true).
    pub decode: bool,
    /// BJData/UBJSON/MessagePack settings.
    pub binary: ReadOptions,
    /// JSON text settings.
    pub json: JsonReadOptions,
    /// JData annotation settings (used when `decode`).
    pub jdata: DecodeOptions,
}

impl Default for LoadOptions {
    fn default() -> LoadOptions {
        LoadOptions {
            format: Format::Auto,
            decode: true,
            binary: ReadOptions::new(),
            json: JsonReadOptions::default(),
            jdata: DecodeOptions::default(),
        }
    }
}

/// How a document is written (C++ `jdai::SaveOptions`, without the `mmap`
/// field: the JSON-Mmap table comes with the mmap file integration).
#[derive(Clone, Debug)]
pub struct SaveOptions {
    /// The format to write as; [`Format::Auto`] writes BJData (and saves take
    /// it from the path extension).
    pub format: Format,
    /// Annotate arrays that need it: in BJData complex, N-D (> 2 dims) and
    /// compressed ones; in JSON, UBJSON and MessagePack every N-D array (they
    /// have no typed arrays of their own).
    pub encode: bool,
    /// JData annotation settings (`base64` is turned on by itself for JSON and
    /// YAML, `annotate` for every format but BJData).
    pub jdata: EncodeOptions,
    /// BJData/UBJSON/MessagePack settings.
    pub binary: WriteOptions,
    /// JSON text settings (`nonfinite` is resolved by [`json_options`] when it
    /// is [`NonFinite::Auto`]).
    pub json: JsonWriteOptions,
}

impl Default for SaveOptions {
    fn default() -> SaveOptions {
        SaveOptions {
            format: Format::Auto,
            encode: true,
            jdata: EncodeOptions::default(),
            binary: WriteOptions::default(),
            json: JsonWriteOptions::default(),
        }
    }
}

/// Parse bytes as the format `f` says (C++ `api.cpp`'s `parse_as`).
fn parse_as(f: Format, p: &[u8], o: &LoadOptions) -> Result<Value> {
    match f {
        Format::Json => json::parse_bytes(p, &o.json),
        Format::Ubjson => {
            let mut r = o.binary.clone();
            r.ubjson = true;
            bjdata::parse(p, &r)
        }
        Format::MessagePack => msgpack::parse(p, &o.binary),
        // TODO(yaml): a real YAML reader is a later phase; JSON text it reads
        // as itself for now (C++'s parse_yaml takes the same JsonReadOptions)
        Format::Yaml => json::parse_bytes(p, &o.json),
        Format::Auto | Format::Bjdata => bjdata::parse(p, &o.binary),
    }
}

/// The value with its JData annotations decoded when `o.decode` (C++
/// `api.cpp`'s `finish`).
fn finish(v: Value, o: &LoadOptions) -> Result<Value> {
    if o.decode {
        jdata::decode(&v, &o.jdata)
    } else {
        Ok(v)
    }
}

/// Parse bytes: the format from `o.format`, else [`format_of_bytes`].
///
/// A single-root document is the scope of this layer: a document whose JSON-Mmap
/// table leads several roots is parsed as the parsers return it (a list of the
/// roots), without the table's partial reads or moved values.
///
/// # Errors
///
/// As the format's parser ([`Error::Malformed`](crate::error::Error) with the
/// byte offset when it is known) and, with `decode`, as
/// [`jdata::decode`](crate::jdata::decode).
pub fn load_bytes(p: &[u8], o: &LoadOptions) -> Result<Value> {
    let f = if o.format != Format::Auto {
        o.format
    } else {
        format_of_bytes(p)
    };

    finish(parse_as(f, p, o)?, o)
}

/// Write a value as bytes in `o.format` (C++ `api.cpp`'s `save_bytes`, without
/// the JSON-Mmap table).
///
/// # Errors
///
/// As [`jdata::encode`](crate::jdata::encode) and the format's writer;
/// [`Error::Malformed`](crate::error::Error) for a value with no form in the
/// format (a complex N-D array in MessagePack, a NaN in a format that keeps no
/// numbers).
pub fn save_bytes(v: &Value, o: &SaveOptions) -> Result<Vec<u8>> {
    let f = if o.format == Format::Auto {
        Format::Bjdata
    } else {
        o.format
    };
    let e = encoded(v, o, f)?;

    match f {
        Format::Json => Ok(json::dump(&e, &json_options(o))?.into_bytes()),
        Format::Ubjson => {
            let mut w = o.binary.clone();
            w.ubjson = true;
            bjwrite::dump(&e, &w)
        }
        Format::MessagePack => msgpack::dump(&e, o.binary.compact, false),
        // TODO(yaml): a real YAML writer is a later phase; JSON text it reads
        // back as itself for now (C++'s dump_yaml writes NaN and Inf as YAML's
        // own, with o.json's float_digits and float_point)
        Format::Yaml => Ok(json::dump(&e, &json_options(o))?.into_bytes()),
        Format::Auto | Format::Bjdata => bjwrite::dump(&e, &o.binary),
    }
}

/// The value `encoded` writes for a format (C++ `api.cpp`'s `encoded`).
fn encoded(v: &Value, o: &SaveOptions, f: Format) -> Result<Value> {
    if !o.encode {
        return Ok(v.clone());
    }

    let mut e = o.jdata.clone();

    if f == Format::Json || f == Format::Yaml {
        e.base64 = true; // JSON and YAML hold no bytes
    }

    // JSON, UBJSON and MessagePack have no typed N-D arrays: every array is
    // annotated, so its type and shape come back (encode = false writes plain
    // nested lists instead)
    if f != Format::Bjdata {
        e.annotate = true;
    }

    jdata::encode(v, &e)
}

/// The JSON text options of a save (C++ `api.cpp`'s `json_options`).
fn json_options(o: &SaveOptions) -> JsonWriteOptions {
    let mut j = o.json.clone();

    if j.nonfinite == NonFinite::Auto {
        // NaN and Inf survive as JData strings in encoded documents; an
        // explicit Null is kept
        j.nonfinite = if o.encode {
            NonFinite::JData
        } else {
            NonFinite::Null
        };
    }

    j
}

/// Read a file: the format from `o.format`, else the path extension, else
/// [`format_of_bytes`] on its content (C++ `jdai::load`, read with `std::fs`
/// instead of mapped).
///
/// # Errors
///
/// [`Error::Io`](crate::error::Error) when the file cannot be read, else as
/// [`load_bytes`].
pub fn load(path: &str, o: &LoadOptions) -> Result<Value> {
    let bytes = std::fs::read(path)?;
    let mut lo = o.clone();

    if lo.format == Format::Auto {
        lo.format = format_of_path(path);
    }

    if lo.format == Format::Auto {
        lo.format = format_of_bytes(&bytes);
    }

    load_bytes(&bytes, &lo)
}

/// Write a value to a file: the format from `o.format`, else the path
/// extension, else BJData (C++ `jdai::save`, written with `std::fs`; without
/// the JSON-Mmap table the C++ takes for `.pmat` `.jmat` `.bmmap` `.jmmap`).
///
/// # Errors
///
/// [`Error::Io`](crate::error::Error) when the file cannot be written, else as
/// [`save_bytes`].
pub fn save(path: &str, v: &Value, o: &SaveOptions) -> Result<()> {
    let mut so = o.clone();

    if so.format == Format::Auto {
        so.format = format_of_path(path);
    }

    if so.format == Format::Auto {
        so.format = Format::Bjdata;
    }

    std::fs::write(path, save_bytes(v, &so)?)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::value::{NdArray, Order};

    #[test]
    fn the_extension_tables() {
        // as the C++ tests/test_api.cpp names test
        assert_eq!(format_of_path("a/b.JSON"), Format::Json);
        assert_eq!(format_of_path("x.jnii"), Format::Json);
        assert_eq!(format_of_path("x.bjd"), Format::Bjdata);
        assert_eq!(format_of_path("x.pmat"), Format::Bjdata);
        assert_eq!(format_of_path("x.ubj"), Format::Ubjson);
        assert_eq!(format_of_path("x.msgpack"), Format::MessagePack);
        assert_eq!(format_of_path("dir.json/file"), Format::Auto);
        assert_eq!(format_of_path("noext"), Format::Auto);
        assert_eq!(format_of_path("x.yaml"), Format::Yaml);
        assert_eq!(format_of_path("x.YML"), Format::Yaml);
        // a dot in a directory name does not make an extension
        assert_eq!(format_of_path("a.json/b"), Format::Auto);
        assert_eq!(format_of_path("a.bjd/c.json"), Format::Json);
        // as C++ lower_ext: a dot after the last slash is an extension even
        // with no name before it
        assert_eq!(format_of_path(".json"), Format::Json);
        assert_eq!(format_of_path("x.jdb_json"), Format::Json);
        assert_eq!(format_of_path("x.mp"), Format::MessagePack);
        assert_eq!(format_of_path("x.bjdata"), Format::Bjdata);
    }

    #[test]
    fn names_go_both_ways() {
        // as the C++ tests/test_api.cpp names test
        assert_eq!(format_from_name("BJData"), Some(Format::Bjdata));
        assert_eq!(format_from_name("xml"), None);
        assert_eq!(format_name(Format::MessagePack), "msgpack");
        assert_eq!(format_name(Format::Auto), "auto");

        for (name, f) in [
            ("json", Format::Json),
            ("JDATA", Format::Json),
            ("jdt", Format::Json),
            ("bjd", Format::Bjdata),
            ("binary", Format::Bjdata),
            ("jdb", Format::Bjdata),
            ("ubjson", Format::Ubjson),
            ("ubj", Format::Ubjson),
            ("msgpack", Format::MessagePack),
            ("messagepack", Format::MessagePack),
            ("mpk", Format::MessagePack),
            ("yaml", Format::Yaml),
            ("yml", Format::Yaml),
            ("auto", Format::Auto),
        ] {
            assert_eq!(format_from_name(name), Some(f), "{name}");
            assert_eq!(format_from_name(format_name(f)), Some(f));
        }
    }

    #[test]
    fn the_sniffer_sees_what_the_cpp_tests_say() {
        // as the C++ tests/test_api.cpp sniffing test
        assert_eq!(format_of_bytes(b"  [ 1 ]"), Format::Json);
        assert_eq!(format_of_bytes(b"[[1,2],[3]]"), Format::Json);
        assert_eq!(format_of_bytes(b"[[\"a\"]]"), Format::Json);
        assert_eq!(format_of_bytes(b"[[U\x01]"), Format::Bjdata);
        assert_eq!(format_of_bytes(b"[{\"a\":1}]"), Format::Json);
        assert_eq!(format_of_bytes(b"[{U\x01aT}]"), Format::Bjdata);
        assert_eq!(format_of_bytes(b"{}"), Format::Json);
        assert_eq!(format_of_bytes(b"\xEF\xBB\xBF{}"), Format::Json);
        assert_eq!(format_of_bytes(b"Z"), Format::Bjdata);
        assert_eq!(
            format_of_bytes(b"D\x00\x00\x00\x00\x00\x00\xf0\x3f"),
            Format::Bjdata
        );
        // scalars, empty and white space
        assert_eq!(format_of_bytes(b""), Format::Json);
        assert_eq!(format_of_bytes(b"  \t\r\n"), Format::Json);
        assert_eq!(format_of_bytes(b"42"), Format::Json);
        assert_eq!(format_of_bytes(b"-1.5e3"), Format::Json);
        assert_eq!(format_of_bytes(b"true"), Format::Json);
        assert_eq!(format_of_bytes(b"false"), Format::Json);
        assert_eq!(format_of_bytes(b"null"), Format::Json);
        assert_eq!(format_of_bytes(b"\"text\""), Format::Json);
        assert_eq!(format_of_bytes(b"["), Format::Json); // ends at the bracket
                                                         // MessagePack type bytes: fixmap/fixarray/fixstr families and the 16/32 ones
        assert_eq!(
            format_of_bytes(&[0x81, 0xA1, b'a', 0x01]),
            Format::MessagePack
        );
        assert_eq!(format_of_bytes(&[0x91, 0x01]), Format::MessagePack);
        assert_eq!(
            format_of_bytes(&[0xA3, b'a', b'b', b'c']),
            Format::MessagePack
        );
        assert_eq!(
            format_of_bytes(&[0xDC, 0x00, 0x02, 0x01, 0x02]),
            Format::MessagePack
        );
        assert_eq!(
            format_of_bytes(&[0xDF, 0, 0, 0, 2, 1, 2]),
            Format::MessagePack
        );
        // deeper than the depth limit: BJData
        let deep = vec![b'['; 70];
        assert_eq!(format_of_bytes(&deep), Format::Bjdata);
    }

    /// The C++ test's comparison: every member of `v` comes back the same,
    /// except the uint64 (MessagePack keeps no uint64 type for small values)
    /// and the records (checked by hand, as the C++ test does).
    fn same_doc(back: &Value, v: &Value) -> bool {
        let (Ok(bm), Ok(vm)) = (back.as_object(), v.as_object()) else {
            return back == v;
        };

        if bm.len() != vm.len() {
            return false;
        }

        for ((name, want), got) in vm.iter().zip(bm.iter()) {
            if *name != got.0 {
                return false;
            }

            if name == "u64" {
                if got.1.as_i64().ok() != Some(1234567890123) {
                    return false;
                }
                continue;
            }

            if name == "records" {
                let Ok(items) = got.1.as_array() else {
                    return false;
                };
                if items.len() != 3 {
                    return false;
                }
                if items[2].at("id").and_then(|x| x.as_i64()).ok() != Some(2) {
                    return false;
                }
                if items[2]
                    .at("name")
                    .and_then(|x| x.as_str().map(str::to_string))
                    .ok()
                    .as_deref()
                    != Some("c")
                {
                    return false;
                }
                continue;
            }

            if &got.1 != want {
                return false;
            }
        }

        true
    }

    /// The value of the C++ tests/test_api.cpp load_save test: text, NaN, Inf,
    /// a uint64, an Int16 matrix, a complex array, booleans, a big Single
    /// array and records.
    fn sample() -> Value {
        let mut v = Value::object();
        v.set("text", Value::string("世界"));
        v.set("nan", Value::number(DType::Double, f64::NAN));
        v.set("inf", Value::number(DType::Double, f64::INFINITY));
        v.set("u64", Value::uinteger(1234567890123, DType::UInt64));

        let mut m = NdArray::make(DType::Int16, &[3, 4], Order::ColMajor, false).unwrap();
        for k in 0..12usize {
            m.bytes_mut()[2 * k..2 * k + 2]
                .copy_from_slice(&(((k as i64) * 100 - 600) as i16).to_le_bytes());
        }
        v.set("matrix", Value::nd(m));

        let mut c = NdArray::make(DType::Double, &[2], Order::RowMajor, true).unwrap();
        let mut cv = Vec::new();
        for x in [1.0f64, 2.0, 3.0, 4.0] {
            cv.extend_from_slice(&x.to_le_bytes());
        }
        c.bytes_mut().copy_from_slice(&cv);
        v.set("complex", Value::nd(c));

        let mut b = NdArray::make(DType::Bool, &[5], Order::RowMajor, false).unwrap();
        for k in 0..5 {
            b.bytes_mut()[k] = (k & 1) as u8;
        }
        v.set("bools", Value::nd(b));

        let mut big = NdArray::make(DType::Single, &[50, 40], Order::RowMajor, false).unwrap();
        for k in 0..2000 {
            big.bytes_mut()[4 * k..4 * k + 4].copy_from_slice(&((k % 31) as f32).to_le_bytes());
        }
        v.set("big", Value::nd(big));

        let mut recs = Vec::new();
        for k in 0..3 {
            let mut r = Value::object();
            r.set("id", Value::integer(k, DType::Int32));
            r.set(
                "name",
                Value::string(String::from((b'a' + k as u8) as char)),
            );
            recs.push(r);
        }
        v.set("records", Value::list(recs));

        v
    }

    #[test]
    fn every_format_round_trips_bytes() {
        let v = sample();

        for f in [
            Format::Json,
            Format::Bjdata,
            Format::Ubjson,
            Format::MessagePack,
        ] {
            let so = SaveOptions {
                format: f,
                ..Default::default()
            };
            let bytes = save_bytes(&v, &so).unwrap();

            let lo = LoadOptions {
                format: f,
                ..Default::default()
            };
            let back = load_bytes(&bytes, &lo).unwrap();

            // the C++ test compares member by member: MessagePack keeps no
            // uint64 type for small values and the records' ids read back as
            // their encoding's integer type (same_doc allows both)
            assert!(same_doc(&back, &v), "{f:?}");
        }
    }

    #[test]
    fn auto_detects_and_encodes_for_json() {
        let v = sample();

        // Auto saves as BJData and the bytes sniff back as BJData
        let bytes = save_bytes(&v, &SaveOptions::default()).unwrap();
        assert_eq!(format_of_bytes(&bytes), Format::Bjdata);
        assert!(same_doc(
            &load_bytes(&bytes, &LoadOptions::default()).unwrap(),
            &v
        ));

        // JSON holds NaN and Inf as JData strings, and the matrix keeps its shape
        let so = SaveOptions {
            format: Format::Json,
            ..Default::default()
        };
        let text = save_bytes(&v, &so).unwrap();
        let s = String::from_utf8(text.clone()).unwrap();
        assert!(s.contains("\"_NaN_\""), "{s}");

        let back = load_bytes(&text, &LoadOptions::default()).unwrap();
        assert_eq!(
            back.at("matrix").unwrap().as_ndarray().unwrap().dims,
            vec![3, 4]
        );

        // raw: the annotations stay as they are
        let lo = LoadOptions {
            decode: false,
            ..Default::default()
        };
        let r = load_bytes(&text, &lo).unwrap();
        assert!(r.at("matrix").unwrap().is_object());
        assert!(r.at("nan").unwrap().is_string());
    }

    #[test]
    fn yaml_is_json_text_for_now() {
        // TODO(yaml): until the YAML phase lands, YAML reads and writes as JSON
        let v = sample();
        let so = SaveOptions {
            format: Format::Yaml,
            ..Default::default()
        };
        let bytes = save_bytes(&v, &so).unwrap();
        let lo = LoadOptions {
            format: Format::Yaml,
            ..Default::default()
        };
        assert!(same_doc(&load_bytes(&bytes, &lo).unwrap(), &v));
    }

    #[test]
    fn files_round_trip() {
        let dir = std::env::temp_dir().join(format!("jdai-api-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let v = sample();

        for name in ["a.json", "a.bjd", "a.ubj", "a.msgpack"] {
            let path = dir.join(name);
            let p = path.to_str().unwrap();
            save(p, &v, &SaveOptions::default()).unwrap();
            let back = load(p, &LoadOptions::default()).unwrap();
            assert!(same_doc(&back, &v), "{name}");
        }

        // an unknown extension: BJData on save, sniffed on load
        let path = dir.join("a.dat");
        let p = path.to_str().unwrap();
        save(p, &v, &SaveOptions::default()).unwrap();
        assert!(same_doc(&load(p, &LoadOptions::default()).unwrap(), &v));

        // a format asked for overrides the extension (on the read too: the
        // extension alone would take the bytes for BJData, as in C++)
        let so = SaveOptions {
            format: Format::Json,
            ..Default::default()
        };
        let path = dir.join("b.bjd");
        let p = path.to_str().unwrap();
        save(p, &v, &so).unwrap();
        let lo = LoadOptions {
            format: Format::Json,
            ..Default::default()
        };
        assert!(same_doc(&load(p, &lo).unwrap(), &v));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_file_is_an_io_error() {
        let e = load("/no/such/jdai/file.json", &LoadOptions::default()).unwrap_err();
        assert!(matches!(e, crate::error::Error::Io(_)), "{e}");
    }

    #[test]
    fn garbage_is_a_malformed_error() {
        // sniffed as BJData, the marker 'Z' is not one
        let e = load_bytes(b"Z\x01\x02", &LoadOptions::default()).unwrap_err();
        assert!(matches!(e, crate::error::Error::Malformed { .. }), "{e}");
    }
}
