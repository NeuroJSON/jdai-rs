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
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::jdata::{self, DecodeOptions, EncodeOptions};
use crate::json::{self, JsonReadOptions, JsonWriteOptions, NonFinite};
use crate::mmap::{self, MmapEntry, MmapTable};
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

/// How a document is read (C++ `jdai::LoadOptions`).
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
    /// The members to read of the top-level object (C++ `LoadOptions::keys`):
    /// a bare name (`a`) is a member, a name holding `.`, `[`, `]`, `'` or `\`
    /// is that one member quoted (`a.b` names the member "a.b", not a path),
    /// and a key starting with `$` is a path into the document (`$.a.b[2]`,
    /// `$` the document itself). Empty (the default) reads the whole
    /// document; with a table present, only the values the paths name are
    /// parsed, and a payload the table locates is read through it. The result
    /// is an object of the keys that were found, in the order asked and keyed
    /// by the original key strings; absent members are left out.
    pub keys: Vec<String>,
    /// Read through a JSON-Mmap table when one leads the document, even with
    /// no `keys` (C++ `LoadOptions::mmap`, default true): the table's locators
    /// then let an update replace values in place.
    pub mmap: bool,
}

impl Default for LoadOptions {
    fn default() -> LoadOptions {
        LoadOptions {
            format: Format::Auto,
            decode: true,
            binary: ReadOptions::new(),
            json: JsonReadOptions::default(),
            jdata: DecodeOptions::default(),
            keys: Vec::new(),
            mmap: true,
        }
    }
}

/// Whether a save writes a JSON-Mmap table before the document (C++
/// `jdai::SaveOptions::MmapMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MmapMode {
    /// Write one for the `.pmat`, `.jmat`, `.bmmap` and `.jmmap` files
    /// (the default, as C++ `MmapAuto`).
    #[default]
    Auto,
    /// Never.
    Off,
    /// Always, for JSON and BJData (any other format is an error).
    On,
}

/// How a document is written (C++ `jdai::SaveOptions`).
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
    /// A JSON-Mmap table before the document (mmap.rs; JSON and BJData):
    /// [`MmapMode::Auto`] writes one for `.pmat`, `.jmat`, `.bmmap` and
    /// `.jmmap` files.
    pub mmap: MmapMode,
}

impl Default for SaveOptions {
    fn default() -> SaveOptions {
        SaveOptions {
            format: Format::Auto,
            encode: true,
            jdata: EncodeOptions::default(),
            binary: WriteOptions::default(),
            json: JsonWriteOptions::default(),
            mmap: MmapMode::default(),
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
/// A JSON-Mmap table at the start of the bytes is honoured when
/// [`LoadOptions::mmap`](crate::api::LoadOptions::mmap) is set (the default):
/// with [`LoadOptions::keys`](crate::api::LoadOptions::keys), only the values
/// the table locates for those paths are read; without, the document after the
/// table is read whole. A document with no table reads whole, and `keys`
/// selects from it just the same. Either way a keyed read returns an object of
/// the keys that were found, in the order asked and keyed by the original key
/// strings; absent ones are left out.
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

    // a JSON-Mmap table leads the document: read through it. The format is
    // re-sniffed from the byte after the table (a table and its document can
    // be of different formats, and a table of JSON records sniffs as BJData:
    // `[[` with no white space before the record's quote)
    if o.mmap && matches!(f, Format::Json | Format::Bjdata | Format::Yaml) {
        let mut t = MmapTable::default();
        let mut docbase = 0;

        if mmap::inline_table(p, json_of(f), &mut t, &mut docbase, None).is_ok() {
            let dj = if o.format != Format::Auto {
                json_of(f)
            } else {
                format_of_bytes(&p[docbase..]) == Format::Json
            };

            let mut lo = o.clone();
            lo.format = if dj { Format::Json } else { Format::Bjdata };
            return load_table(p, &t, docbase, &lo);
        }
    }

    // no table: the document reads whole, and the keys select from it (C++
    // `api.cpp`'s no-table path: `finish(o.keys.empty() ? v : select_keys(v, o.keys), o)`)
    let v = parse_as(f, p, o)?;
    let v = if o.keys.is_empty() {
        v
    } else {
        select_keys(&v, &o.keys)
    };
    finish(v, o)
}

/// Whether a format reads its document as JSON text.
fn json_of(f: Format) -> bool {
    matches!(f, Format::Json | Format::Yaml)
}

/// Write a value as bytes in `o.format` (C++ `api.cpp`'s `save_bytes`).
///
/// With [`MmapMode::On`](crate::api::MmapMode::On), a JSON-Mmap table leads
/// the document: JSON text with its table, or the BJData document with
/// [`table_for_document`](crate::mmap::table_for_document)'s bytes before it;
/// any other format is an error.
///
/// # Errors
///
/// As [`jdata::encode`](crate::jdata::encode) and the format's writer;
/// [`Error::Malformed`](crate::error::Error) for a value with no form in the
/// format (a complex N-D array in MessagePack, a NaN in a format that keeps no
/// numbers) and for a table asked for in a format that has none.
pub fn save_bytes(v: &Value, o: &SaveOptions) -> Result<Vec<u8>> {
    let f = if o.format == Format::Auto {
        Format::Bjdata
    } else {
        o.format
    };
    let e = encoded(v, o, f)?;

    // a table on request (C++ `save_bytes`'s MmapOn path)
    if o.mmap == MmapMode::On {
        return match f {
            Format::Json => json_with_table(&e, o),
            Format::Bjdata => {
                let (doc, loc) = bjwrite::dump_located(&e, &o.binary)?;
                let mut out = mmap::table_for_document(&loc, doc.len() as u64, o.binary.align)?;
                out.extend_from_slice(&doc);
                Ok(out)
            }
            _ => Err(Error::bad(
                "JSON-Mmap tables are written for JSON and BJData",
            )),
        };
    }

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

/// JSON text with its table: `[table]\n{document}\n` (C++ `api.cpp`'s
/// `json_with_table`).
fn json_with_table(e: &Value, o: &SaveOptions) -> Result<Vec<u8>> {
    let jo = json_options(o);
    let (doc, loc) = json::dump_located(e, &jo)?;
    let mut out = mmap::table_for(&loc, doc.len() as u64, true, 2, 1)?;
    out.extend_from_slice(b"\n");
    out.extend_from_slice(doc.as_bytes());
    out.extend_from_slice(b"\n");
    Ok(out)
}

/// Whether a path's extension is one the JSON-Mmap table belongs to (C++
/// `api.cpp`'s `mmap_extension`).
fn mmap_extension(path: &str) -> bool {
    matches!(
        lower_ext(path).as_str(),
        "pmat" | "jmat" | "bmmap" | "jmmap"
    )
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

/// Read one value the table locates at `e`, or `None` when the locator has no
/// bytes or the value it holds does not end where the locator says (C++
/// `api.cpp`'s `located_value`).
fn read_located(p: &[u8], docbase: usize, e: &MmapEntry, o: &LoadOptions) -> Option<Value> {
    let f = o.format;
    let base = docbase;

    if e.length == 0 || e.start as usize > p.len().saturating_sub(base) {
        return None;
    }

    let a = base + (e.start - 1) as usize;
    let b = (a + e.length as usize).min(p.len());

    match f {
        Format::Json | Format::Yaml => {
            let mut j = o.json.clone();
            j.numeric_arrays = false; // the shape comes from the annotation
            match json::parse_one_at(p, b, a, &j) {
                Ok((v, end)) if end == b => Some(v),
                _ => None,
            }
        }
        Format::MessagePack => match msgpack::parse_at(&p[a..b], &o.binary) {
            Ok((v, end)) if a + end == b => Some(v),
            _ => None,
        },
        _ => match bjdata::parse_at(&p[a..b], &o.binary) {
            Ok((v, end)) if a + end == b => Some(v),
            _ => None,
        },
    }
}

/// The document after the table, read whole.
fn parse_document(p: &[u8], docbase: usize, o: &LoadOptions) -> Result<Value> {
    let v = match o.format {
        Format::Json | Format::Yaml => json::parse_bytes(&p[docbase..], &o.json)?,
        Format::MessagePack => msgpack::parse(&p[docbase..], &o.binary)?,
        _ => bjdata::parse(&p[docbase..], &o.binary)?,
    };

    Ok(v)
}

/// The path of a key: itself when it is a path (`$...`), else the name of a
/// top-level member (C++ `api.cpp`'s `key_path`, with `mmap.cpp`'s
/// `mmap_member` for the name).
fn key_path(key: &str) -> String {
    if key.starts_with('$') {
        key.to_string()
    } else {
        mmap::mmap_member("$", key)
    }
}

/// The members the keys name of a document, in the order asked and keyed by
/// the original key strings; absent ones are left out (C++ `api.cpp`'s
/// `select_keys`).
fn select_keys(v: &Value, keys: &[String]) -> Value {
    let mut m = Vec::new();

    for k in keys {
        if let Some(x) = mmap::mmap_lookup(v, &key_path(k)) {
            m.push((k.clone(), x.clone()));
        }
    }

    Value::map(m)
}

/// Read through the JSON-Mmap table `t` of a document starting at `docbase`.
///
/// With no `keys`, the document after the table is read whole. With `keys`,
/// each wanted path is read through the locator that names it; a path with no
/// locator of its own is walked inside the value of the locator that holds it
/// (its ancestor), or inside the document when no locator holds it. The result
/// is an object of the keys that were found, in the order asked, keyed by the
/// original key strings; absent ones are left out. A table that no longer
/// matches the file, or a key the table cannot locate, falls back to reading
/// the document whole and selecting the keys from it (C++ `api.cpp`'s
/// `keys_by_table` and its fallback in `load_bytes`).
fn load_table(p: &[u8], t: &MmapTable, docbase: usize, o: &LoadOptions) -> Result<Value> {
    // the document itself: read whole (the default with no keys)
    if o.keys.is_empty() {
        return finish(parse_document(p, docbase, o)?, o);
    }

    // a table that no longer matches the file is not trusted: the keys come
    // from a full parse (C++ `keys_by_table`'s ReferenceFileBytes check)
    let stale = match t.meta_value("ReferenceFileBytes") {
        Some(b) if b.is_number() => b.as_double().unwrap_or(f64::NAN) != p.len() as f64,
        _ => false,
    };

    if !stale {
        let mut m = Vec::new();
        let mut ok = true;

        for key in &o.keys {
            let path = key_path(key);

            // the locator: the path itself, else the longest listed path that
            // is a proper prefix of it (a `.` or `[` step continues it)
            let mut e: Option<&MmapEntry> = t.find(&path);

            for e2 in &t.entries {
                let prefix = e2.path.len() < path.len()
                    && path.starts_with(&e2.path)
                    && matches!(path.as_bytes().get(e2.path.len()), Some(b'.' | b'['));

                if prefix && e.is_none_or(|cur| e2.path.len() > cur.path.len()) {
                    e = Some(e2);
                }
            }

            let Some(e) = e else {
                ok = false; // not listed: the full parse tells whether it exists
                break;
            };

            // the value: the locator's bytes, ending where the locator says;
            // the rest of the path, inside it, when the locator holds a part
            let hv = match read_located(p, docbase, e, o) {
                Some(v) => v,
                None => {
                    ok = false;
                    break;
                }
            };

            let v = if e.path.len() < path.len() {
                let rest = format!("${}", &path[e.path.len()..]);

                match mmap::mmap_lookup(&hv, &rest) {
                    Some(x) => x.clone(),
                    None => {
                        ok = false;
                        break;
                    }
                }
            } else {
                hv
            };

            m.push((key.clone(), finish(v, o)?));
        }

        if ok {
            return Ok(Value::map(m));
        }
    }

    // the fallback: the document whole, the keys selected from it
    finish(select_keys(&parse_document(p, docbase, o)?, &o.keys), o)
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
/// extension, else BJData (C++ `jdai::save`, written with `std::fs`).
///
/// A JSON-Mmap table leads the document when [`SaveOptions::mmap`] is
/// [`MmapMode::On`](crate::api::MmapMode::On), or — by default — for the
/// `.pmat`, `.jmat`, `.bmmap` and `.jmmap` files written as JSON or BJData.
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

    // a table when asked for, or by default for the mmap file names (C++
    // `save`'s table test)
    so.mmap = if o.mmap == MmapMode::On
        || (o.mmap == MmapMode::Auto
            && mmap_extension(path)
            && matches!(so.format, Format::Json | Format::Bjdata))
    {
        MmapMode::On
    } else {
        MmapMode::Off
    };

    std::fs::write(path, save_bytes(v, &so)?)?;

    Ok(())
}

/// One value's bytes in the document format `f`: JSON text or BJData, written
/// as [`save_bytes`] writes that format (the JData `encode` step is left to the
/// caller, which updates a value of an already-encoded document).
fn dump_value(v: &Value, f: Format, o: &SaveOptions) -> Result<Vec<u8>> {
    match f {
        Format::Json | Format::Yaml => Ok(json::dump(v, &json_options(o))?.into_bytes()),
        _ => {
            let mut w = o.binary.clone();
            w.ubjson = f == Format::Ubjson;
            bjwrite::dump(v, &w)
        }
    }
}

/// The steps of a path with the first root's members and items, for applying an
/// update to a parsed document (root `0` only).
fn path_steps(path: &str) -> Option<Vec<crate::mmap::MmapStep>> {
    let (root, steps) = mmap::mmap_steps(path)?;

    if root == 0 {
        Some(steps)
    } else {
        None
    }
}

/// Set `val` at the steps of a parsed document, in place: an empty step list
/// replaces the whole value, a member step sets or adds a member, an item step
/// sets or grows an item.
fn set_path(v: &mut Value, steps: &[crate::mmap::MmapStep], val: Value) -> Result<()> {
    let Some(s) = steps.first() else {
        *v = val;
        return Ok(());
    };

    if s.index {
        if !v.is_array() && !v.is_null() {
            return Err(Error::Type(format!(
                "the value is not a list (it is {})",
                v.type_name()
            )));
        }

        if v.is_null() {
            *v = Value::array();
        }

        if let Value::Array(a) = v {
            let a = std::sync::Arc::make_mut(a);

            if a.len() <= s.i as usize {
                a.resize(s.i as usize + 1, Value::Null);
            }

            if steps.len() == 1 {
                a[s.i as usize] = val;
            } else {
                set_path(&mut a[s.i as usize], &steps[1..], val)?;
            }
        }

        return Ok(());
    }

    if !v.is_object() && !v.is_null() {
        return Err(Error::Type(format!(
            "the value is not an object (it is {})",
            v.type_name()
        )));
    }

    if v.is_null() {
        *v = Value::object();
    }

    if let Value::Object(o) = v {
        let o = std::sync::Arc::make_mut(o);

        match o.iter().position(|(k, _)| k == &s.name) {
            Some(i) => {
                if steps.len() == 1 {
                    o[i].1 = val;
                } else {
                    set_path(&mut o[i].1, &steps[1..], val)?;
                }
            }
            None => {
                if steps.len() != 1 {
                    return Err(Error::OutOfRange(format!(
                        "no member '{}' to update",
                        s.name
                    )));
                }

                o.push((s.name.clone(), val));
            }
        }
    }

    Ok(())
}

/// Replace the value at `target` in a JSON-Mmap document with `v`, returning
/// the rewritten bytes.
///
/// `target` is a key as [`LoadOptions::keys`](crate::api::LoadOptions::keys)
/// names one: a bare name is a top-level member (quoted when it holds `.`,
/// `[`, `]`, `'` or `\`), a key starting with `$` is a path into the document.
///
/// When a JSON-Mmap table leads the document and locates `target`, the new
/// value's bytes are spliced into the located range and the locators after it
/// shift to match, so the rest of the document is not touched (C++ `jdai::update`
/// in place). Otherwise the whole document is parsed, `target` is set to `v` in
/// it, and it is written back. A document with no table is rewritten without
/// one. The format is the document's own; [`SaveOptions::format`] only breaks a
/// tie when it is not [`Format::Auto`](crate::api::Format::Auto).
///
/// # Errors
///
/// [`Error::Malformed`](crate::error::Error) when the bytes are not a document
/// of its format, [`Error::OutOfRange`] when `target` names nothing to set in a
/// document that must be walked, and as [`dump_value`] and the writers.
pub fn update_bytes(p: &[u8], target: &str, v: &Value, o: &SaveOptions) -> Result<Vec<u8>> {
    let f = if o.format != Format::Auto {
        o.format
    } else {
        format_of_bytes(p)
    };

    // a JSON-Mmap table may lead the document
    let mut t = MmapTable::default();
    let mut docbase = 0;
    let mut embedded = false;
    let direct = matches!(f, Format::Json | Format::Bjdata | Format::Yaml)
        && mmap::inline_table(p, json_of(f), &mut t, &mut docbase, Some(&mut embedded)).is_ok()
        && !embedded;

    // the document's format, re-sniffed from the byte after the table when the
    // format was Auto (as load_bytes does)
    let dj = if o.format != Format::Auto {
        json_of(f)
    } else if direct {
        format_of_bytes(&p[docbase..]) == Format::Json
    } else {
        f == Format::Json || f == Format::Yaml
    };
    let dfmt = if dj { Format::Json } else { Format::Bjdata };

    let q = key_path(target);
    let nb = dump_value(v, dfmt, o)?;

    // the in-place path: a direct table that locates the target splices the new
    // bytes over the located range and shifts the locators after it
    if direct {
        if let Some(e) = t.find(&q) {
            let start = e.start as usize;
            let length = e.length as usize;
            let a = start - 1; // 0-based offset of the value within the document
            let doc = &p[docbase..];

            if start >= 1 && a + length <= doc.len() {
                let delta = nb.len() as i64 - length as i64;
                let mut newdoc = Vec::with_capacity(doc.len() + delta.max(0) as usize);
                newdoc.extend_from_slice(&doc[..a]);
                newdoc.extend_from_slice(&nb);
                newdoc.extend_from_slice(&doc[a + length..]);

                // the locators at and after the value move by the size change;
                // the document's own locator keeps its start and takes the new
                // length
                let end = start + length; // 1-based, one past the value
                let mut nt = MmapTable {
                    meta: t.meta.clone(),
                    ..Default::default()
                };

                for e2 in &t.entries {
                    let mut e2 = e2.clone();

                    if e2.path == q {
                        e2.length = nb.len() as u64;
                    } else if e2.start as usize >= end {
                        e2.start = (e2.start as i64 + delta) as u64;
                    }

                    if e2.path == "$" && e2.path != q {
                        e2.length = newdoc.len() as u64;
                    }

                    nt.entries.push(e2);
                }

                return finish_table(&nt, &newdoc, dj);
            }
        }
    }

    // the walk path: parse the document, set the target in it, write it back
    let base = if direct { docbase } else { 0 };
    let mut doc = parse_doc(&p[base..], dfmt)?;

    if q == "$" {
        doc = v.clone();
    } else {
        let steps =
            path_steps(&q).ok_or_else(|| Error::bad(format!("mmap: '{target}' is not a path")))?;
        set_path(&mut doc, &steps, v.clone())?;
    }

    let newdoc = dump_value(&doc, dfmt, o)?;

    if direct {
        let mut nt = MmapTable {
            meta: t.meta.clone(),
            ..Default::default()
        };
        nt.entries.push(MmapEntry {
            path: "$".into(),
            start: 1,
            length: newdoc.len() as u64,
            before: 0,
            after: 0,
            fields: 2,
        });

        finish_table(&nt, &newdoc, dj)
    } else {
        Ok(newdoc)
    }
}

/// A rewritten document with its table: the table bytes (fixed width, so a
/// later update can rewrite them in place), then the document. A
/// `ReferenceFileBytes` record, when the table has one, is set to the new
/// whole-file size.
fn finish_table(t: &MmapTable, doc: &[u8], j: bool) -> Result<Vec<u8>> {
    let probe = mmap::table_bytes(t, j)?;
    let total = probe.len() as u64 + doc.len() as u64;
    let mut nt = t.clone();

    if let Some(m) = nt.meta.iter_mut().find(|(k, _)| k == "ReferenceFileBytes") {
        m.1 = Value::uinteger(total, DType::UInt64);
    }

    let mut out = mmap::table_bytes(&nt, j)?;
    out.extend_from_slice(doc);
    Ok(out)
}

/// Parse one document of format `f` from the start of `p`.
fn parse_doc(p: &[u8], f: Format) -> Result<Value> {
    match f {
        Format::Json | Format::Yaml => json::parse_bytes(p, &JsonReadOptions::default()),
        _ => bjdata::parse(p, &ReadOptions::default()),
    }
}

/// Replace the value at `target` in a file in place, as [`update_bytes`] does
/// for its bytes: the format is taken from the path extension (or the content),
/// and the file is rewritten.
///
/// # Errors
///
/// [`Error::Io`](crate::error::Error) when the file cannot be read or written,
/// else as [`update_bytes`].
pub fn update(path: &str, target: &str, v: &Value, o: &SaveOptions) -> Result<()> {
    let bytes = std::fs::read(path)?;
    let mut uo = o.clone();

    if uo.format == Format::Auto {
        uo.format = format_of_path(path);
    }

    std::fs::write(path, update_bytes(&bytes, target, v, &uo)?)?;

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

    /// A JSON-Mmap document: a table of locators, then the document. The
    /// locators count from the byte after the table (1-based).
    fn mmap_doc(doc: &[u8]) -> Vec<u8> {
        let mut t = crate::mmap::MmapTable::default();
        t.meta
            .push(("MmapVersion".to_string(), Value::string("0.5")));
        t.entries.push(crate::mmap::MmapEntry {
            path: "$".into(),
            start: 1,
            length: doc.len() as u64,
            before: 0,
            after: 0,
            fields: 2,
        });

        let mut bytes = crate::mmap::table_bytes(&t, true).unwrap();
        bytes.extend_from_slice(doc);
        bytes
    }

    /// Where the first `needle` sits in `doc`: its 0-based byte offset.
    fn find(doc: &[u8], needle: &[u8]) -> usize {
        doc.windows(needle.len())
            .position(|w| w == needle)
            .expect("the needle")
    }

    /// The locator of `path` at `start`, `length` bytes long.
    fn entry(path: &str, start: u64, length: u64) -> crate::mmap::MmapEntry {
        crate::mmap::MmapEntry {
            path: path.into(),
            start,
            length,
            before: 0,
            after: 0,
            fields: 2,
        }
    }

    #[test]
    fn a_table_leading_a_document_reads_the_document() {
        let doc = br#"{"a":1,"b":[2,3]}"#;
        let bytes = mmap_doc(doc);

        // no keys: the document after the table, as if the table were not there
        let v = load_bytes(&bytes, &LoadOptions::default()).unwrap();
        assert_eq!(v.get("a").unwrap().as_i64().unwrap(), 1);
        assert_eq!(v.get("b").unwrap().as_array().unwrap().len(), 2);

        // the table itself is not the document: mmap = false reads the bytes as
        // they are (a list of records, then the document)
        let lo = LoadOptions {
            mmap: false,
            ..Default::default()
        };
        let v = load_bytes(&bytes, &lo).unwrap();
        assert!(v.is_array());
    }

    #[test]
    fn keyed_reads_take_one_value_from_the_table() {
        let doc = br#"{"a":1,"b":[2,3]}"#;

        // a member the locator names: read from its bytes alone
        let mut t = crate::mmap::MmapTable::default();
        t.meta
            .push(("MmapVersion".to_string(), Value::string("0.5")));
        t.entries.push(entry("$", 1, doc.len() as u64));
        // "a" is the first member: its value `1` sits right after `"a":`
        // (start counts from 1, the needle ends one past the 0-based offset)
        t.entries
            .push(entry("$.a", (find(doc, br#""a":"#) + 4) as u64 + 1, 1));
        let mut bytes = crate::mmap::table_bytes(&t, true).unwrap();
        bytes.extend_from_slice(doc);

        let lo = LoadOptions {
            keys: vec!["a".to_string()],
            ..Default::default()
        };
        let v = load_bytes(&bytes, &lo).unwrap();
        assert_eq!(v.get("a").unwrap().as_i64().unwrap(), 1);

        // a path with no locator of its own is walked inside the document; the
        // key is the path as asked (a bare `b[1]` would name the member
        // "b[1]", which is not there)
        let lo = LoadOptions {
            keys: vec!["$.b[1]".to_string()],
            ..Default::default()
        };
        let v = load_bytes(&bytes, &lo).unwrap();
        assert_eq!(v.get("$.b[1]").unwrap().as_i64().unwrap(), 3);

        // a path that is nowhere: left out, an empty object
        let lo = LoadOptions {
            keys: vec!["zz".to_string()],
            ..Default::default()
        };
        let v = load_bytes(&bytes, &lo).unwrap();
        assert!(v.as_object().unwrap().is_empty());
    }

    #[test]
    fn keyed_reads_work_in_bjdata_too() {
        // a BJData document behind a table of locators
        let doc = bjwrite::dump(
            &Value::map(vec![
                ("a".to_string(), Value::integer(7, DType::Int64)),
                ("b".to_string(), Value::integer(9, DType::Int64)),
            ]),
            &bjwrite::WriteOptions::default(),
        )
        .unwrap();

        let mut t = crate::mmap::MmapTable::default();
        t.meta
            .push(("MmapVersion".to_string(), Value::string("0.5")));
        t.entries.push(entry("$", 1, doc.len() as u64));
        // find "a" in the document: the int64 marker follows its key, then
        // the eight bytes of the value
        let pos = find(&doc, b"a");
        assert_eq!(doc[pos + 1], b'L', "the value is an int64");
        t.entries.push(entry("$.a", (pos + 2) as u64, 9));

        let mut bytes = crate::mmap::table_bytes(&t, false).unwrap();
        bytes.extend_from_slice(&doc);

        let lo = LoadOptions {
            format: Format::Bjdata,
            keys: vec!["a".to_string()],
            ..Default::default()
        };
        let v = load_bytes(&bytes, &lo).unwrap();
        assert_eq!(v.get("a").unwrap().as_i64().unwrap(), 7);

        // no keys: the whole document
        let lo = LoadOptions {
            format: Format::Bjdata,
            ..Default::default()
        };
        let v = load_bytes(&bytes, &lo).unwrap();
        assert_eq!(v.get("a").unwrap().as_i64().unwrap(), 7);
        assert_eq!(v.get("b").unwrap().as_i64().unwrap(), 9);
    }

    #[test]
    fn a_document_with_no_table_reads_as_before() {
        let v = load_bytes(br#"{"a":[1,2,3]}"#, &LoadOptions::default()).unwrap();
        assert_eq!(v.get("a").unwrap().as_array().unwrap().len(), 3);
    }

    #[test]
    fn keys_without_a_table_select_the_found_keys() {
        // no table: the document reads whole, and the keys select from it —
        // an object of the found keys, absent ones left out (C++ select_keys)
        let lo = LoadOptions {
            keys: vec!["a".to_string()],
            ..Default::default()
        };
        let v = load_bytes(br#"{"a":[1,2,3]}"#, &lo).unwrap();
        assert_eq!(v.get("a").unwrap().as_array().unwrap().len(), 3);

        // a name with a dot is the one member "a.b", not a path into it
        let lo = LoadOptions {
            keys: vec!["a.b".to_string()],
            ..Default::default()
        };
        let v = load_bytes(br#"{"a":{"b":1},"a.b":"dotted"}"#, &lo).unwrap();
        assert_eq!(v.as_object().unwrap().len(), 1);
        assert_eq!(v.get("a.b").unwrap().as_str().unwrap(), "dotted");

        // a name that is nowhere: an empty object
        let lo = LoadOptions {
            keys: vec!["zz".to_string()],
            ..Default::default()
        };
        let v = load_bytes(br#"{"a":1}"#, &lo).unwrap();
        assert!(v.as_object().unwrap().is_empty());

        // the order asked, and the original key strings as the keys
        let lo = LoadOptions {
            keys: vec!["n".to_string(), "a".to_string()],
            ..Default::default()
        };
        let v = load_bytes(br#"{"a":1,"n":2}"#, &lo).unwrap();
        let m = v.as_object().unwrap();
        assert_eq!(m[0].0, "n");
        assert_eq!(m[1].0, "a");
    }

    #[test]
    fn keys_name_members_and_paths() {
        // a bare name is a member; a name with a dot, bracket, quote or
        // backslash is quoted, so it names the one member however it looks;
        // a $ key is a path (C++ key_path and mmap_member)
        assert_eq!(key_path("a"), "$.a");
        assert_eq!(key_path("a.b"), "$['a.b']");
        assert_eq!(key_path("b[1]"), "$['b[1]']");
        // a double quote is no business of a path: the name goes dotted (as
        // C++'s moved_values test asks for the member `q"uote`)
        assert_eq!(key_path("q\"uote"), "$.q\"uote");
        // a single quote or a backslash is quoted, and escaped within
        assert_eq!(key_path("q'uote"), "$['q\\'uote']");
        assert_eq!(key_path("back\\slash"), "$['back\\\\slash']");
        assert_eq!(key_path(""), "$['']");
        assert_eq!(key_path("$.a[0]"), "$.a[0]");
    }

    /// A JSON-Mmap document of `doc` with a `$` locator, the locator `path` at
    /// `start` (1-based) and `length` bytes, and (optionally) more locators; the
    /// table bytes then the document.
    fn mmapped(doc: &[u8], j: bool, more: &[(&str, u64, u64)]) -> Vec<u8> {
        let mut t = crate::mmap::MmapTable::default();
        t.meta
            .push(("MmapVersion".to_string(), Value::string("0.5")));
        t.entries.push(entry("$", 1, doc.len() as u64));

        for (path, start, length) in more {
            t.entries.push(entry(path, *start, *length));
        }

        let mut bytes = crate::mmap::table_bytes(&t, j).unwrap();
        bytes.extend_from_slice(doc);
        bytes
    }

    #[test]
    fn an_update_splices_a_grown_value_in_place() {
        // {"a":1,"b":[2,3]}: the value of "a" is the single byte `1`
        let doc = br#"{"a":1,"b":[2,3]}"#;
        let a_start = (find(doc, br#""a":"#) + 4) as u64 + 1; // the `1`
        let b_start = (find(doc, br#"[2,3]"#) + 1) as u64; // the `[2,3]`
        let bytes = mmapped(doc, true, &[("$.a", a_start, 1), ("$.b", b_start, 5)]);

        // "a" grows from `1` to `100`: two bytes longer
        let out = update_bytes(
            &bytes,
            "$.a",
            &Value::integer(100, DType::Int64),
            &SaveOptions::default(),
        )
        .unwrap();

        // the document now reads as {"a":100,"b":[2,3]}
        let lo = LoadOptions::default();
        let v = load_bytes(&out, &lo).unwrap();
        assert_eq!(v.get("a").unwrap().as_i64().unwrap(), 100);
        assert_eq!(v.get("b").unwrap().as_array().unwrap().len(), 2);

        // the locator of "a" was rewritten in place; the one of "b" moved by the
        // two bytes the value grew, so a keyed read of it still lands on `[2,3]`
        let lo = LoadOptions {
            keys: vec!["$.b[1]".to_string()],
            ..Default::default()
        };
        let v = load_bytes(&out, &lo).unwrap();
        assert_eq!(v.get("$.b[1]").unwrap().as_i64().unwrap(), 3);

        // and the whole document still parses through the table: the `$` key
        // names the document itself, and the result is an object keyed by it
        let lo = LoadOptions {
            keys: vec!["$".to_string()],
            ..Default::default()
        };
        let v = load_bytes(&out, &lo).unwrap();
        assert_eq!(v.get("$").unwrap().get("a").unwrap().as_i64().unwrap(), 100);
    }

    #[test]
    fn an_update_splices_a_shrunk_value_in_place() {
        // {"a":100,"b":[2,3]}: "a" shrinks from `100` to `1`
        let doc = br#"{"a":100,"b":[2,3]}"#;
        let a_start = (find(doc, br#""a":"#) + 4) as u64 + 1;
        let bytes = mmapped(doc, true, &[("$.a", a_start, 3)]);

        let out = update_bytes(
            &bytes,
            "$.a",
            &Value::integer(1, DType::Int64),
            &SaveOptions::default(),
        )
        .unwrap();

        let v = load_bytes(&out, &LoadOptions::default()).unwrap();
        assert_eq!(v.get("a").unwrap().as_i64().unwrap(), 1);
        assert_eq!(v.get("b").unwrap().as_array().unwrap().len(), 2);
    }

    #[test]
    fn an_update_splices_a_bjdata_value_in_place() {
        // {"a":7,"b":9} as BJData: each value is an int64 marker plus eight bytes
        let doc = bjwrite::dump(
            &Value::map(vec![
                ("a".to_string(), Value::integer(7, DType::Int64)),
                ("b".to_string(), Value::integer(9, DType::Int64)),
            ]),
            &bjwrite::WriteOptions::default(),
        )
        .unwrap();

        let pos = find(&doc, b"a");
        assert_eq!(doc[pos + 1], b'L', "the value is an int64");
        let a_start = (pos + 2) as u64; // the marker and the eight bytes
        let bytes = mmapped(&doc, false, &[("$.a", a_start, 9)]);

        // replace "a" with a string: a different length, spliced in place
        let out = update_bytes(
            &bytes,
            "$.a",
            &Value::string("seven"),
            &SaveOptions {
                format: Format::Bjdata,
                ..Default::default()
            },
        )
        .unwrap();

        let lo = LoadOptions {
            format: Format::Bjdata,
            ..Default::default()
        };
        let v = load_bytes(&out, &lo).unwrap();
        assert_eq!(v.get("a").unwrap().as_str().unwrap(), "seven");
        assert_eq!(v.get("b").unwrap().as_i64().unwrap(), 9);
    }

    #[test]
    fn an_update_walks_a_document_with_only_the_root_locator() {
        // a table with just the `$` locator: the update parses the document,
        // sets the member, and writes it back
        let doc = br#"{"a":1,"b":[2,3]}"#;
        let bytes = mmapped(doc, true, &[]);

        let out = update_bytes(
            &bytes,
            "$.a",
            &Value::integer(42, DType::Int64),
            &SaveOptions::default(),
        )
        .unwrap();

        let v = load_bytes(&out, &LoadOptions::default()).unwrap();
        assert_eq!(v.get("a").unwrap().as_i64().unwrap(), 42);
        assert_eq!(v.get("b").unwrap().as_array().unwrap().len(), 2);
    }

    #[test]
    fn an_update_of_a_document_with_no_table_rewrites_it() {
        let doc = br#"{"a":1,"b":[2,3]}"#;
        let out = update_bytes(
            doc,
            "$.b[0]",
            &Value::integer(9, DType::Int64),
            &SaveOptions::default(),
        )
        .unwrap();

        let v = load_bytes(&out, &LoadOptions::default()).unwrap();
        assert_eq!(v.get("a").unwrap().as_i64().unwrap(), 1);
        assert_eq!(
            v.get("b").unwrap().as_array().unwrap()[0].as_i64().unwrap(),
            9
        );
        // a document with no table is rewritten without one: the bytes are the
        // document itself, not a table leading it
        assert_eq!(out[0], b'{', "the table was not added");
    }

    #[test]
    fn an_update_replaces_the_whole_document_for_the_root_path() {
        let doc = br#"{"a":1}"#;
        let bytes = mmapped(doc, true, &[]);

        let out = update_bytes(
            &bytes,
            "$",
            &Value::integer(7, DType::Int64),
            &SaveOptions::default(),
        )
        .unwrap();

        let v = load_bytes(&out, &LoadOptions::default()).unwrap();
        assert_eq!(v.as_i64().unwrap(), 7);
    }

    #[test]
    fn a_file_is_updated_in_place() {
        let dir = std::env::temp_dir().join(format!("jdai-update-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.json");
        let p = path.to_str().unwrap();

        let doc = br#"{"a":1,"b":[2,3]}"#;
        let bytes = mmapped(doc, true, &[]);
        std::fs::write(p, &bytes).unwrap();

        update(
            p,
            "$.a",
            &Value::integer(5, DType::Int64),
            &SaveOptions::default(),
        )
        .unwrap();

        let v = load(p, &LoadOptions::default()).unwrap();
        assert_eq!(v.get("a").unwrap().as_i64().unwrap(), 5);
        assert_eq!(v.get("b").unwrap().as_array().unwrap().len(), 2);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_save_writes_the_table_the_mmap_files_ask_for() {
        // C++ test_mmap.cpp's "no table unless asked for other names": the
        // default writes a table for the mmap extensions only, MmapOn forces
        // it, MmapOff suppresses it
        let v = Value::map(vec![
            ("name".to_string(), Value::string("scan")),
            ("count".to_string(), Value::integer(7, DType::Int64)),
        ]);

        let dir = std::env::temp_dir().join(format!("jdai-mmap-save-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let has_table = |p: &str, json: bool| {
            let bytes = std::fs::read(p).unwrap();
            let mut t = MmapTable::default();
            let mut docbase = 0;
            mmap::inline_table(&bytes, json, &mut t, &mut docbase, None).is_ok()
        };

        // the mmap extensions get the table by default, in their own format:
        // .pmat and .bmmap are BJData, .jmat and .jmmap JSON
        for (name, json) in [
            ("a.pmat", false),
            ("b.jmat", true),
            ("c.bmmap", false),
            ("d.jmmap", true),
        ] {
            let p = dir.join(name);
            let p = p.to_str().unwrap();
            save(p, &v, &SaveOptions::default()).unwrap();
            assert!(has_table(p, json), "{name} has its table");

            // the document reads back whole and keyed through the table
            let back = load(p, &LoadOptions::default()).unwrap();
            assert_eq!(back.get("name").unwrap().as_str().unwrap(), "scan");
            let bytes = std::fs::read(p).unwrap();
            let lo = LoadOptions {
                keys: vec!["count".to_string()],
                ..Default::default()
            };
            let got = load_bytes(&bytes, &lo).unwrap();
            assert_eq!(got.get("count").unwrap().as_i64().unwrap(), 7);
        }

        // a plain name: no table
        let p = dir.join("plain.json");
        let p = p.to_str().unwrap();
        save(p, &v, &SaveOptions::default()).unwrap();
        assert!(!has_table(p, true));

        // MmapOff suppresses the table even for the mmap names
        let p = dir.join("off.pmat");
        let p = p.to_str().unwrap();
        save(
            p,
            &v,
            &SaveOptions {
                mmap: MmapMode::Off,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!has_table(p, false));

        // MmapOn forces it where the default leaves it out
        let p = dir.join("on.json");
        let p = p.to_str().unwrap();
        save(
            p,
            &v,
            &SaveOptions {
                mmap: MmapMode::On,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(has_table(p, true));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_table_on_request_reads_back_keyed() {
        // the locators the writers record name the members they wrote: a
        // keyed read lands on each, and the whole document reads back too
        let v = Value::map(vec![
            ("name".to_string(), Value::string("scan")),
            ("a.b".to_string(), Value::string("dotted")),
            ("count".to_string(), Value::integer(7, DType::Int64)),
        ]);

        for (format, json) in [(Format::Json, true), (Format::Bjdata, false)] {
            let bytes = save_bytes(
                &v,
                &SaveOptions {
                    format,
                    mmap: MmapMode::On,
                    ..Default::default()
                },
            )
            .unwrap();

            let mut t = MmapTable::default();
            let mut docbase = 0;
            assert!(mmap::inline_table(&bytes, json, &mut t, &mut docbase, None).is_ok());
            assert!(t.find("$").is_some(), "the document is located");
            assert!(t.find("$.name").is_some(), "the member is located");
            // the dotted name is one member, quoted
            assert!(t.find("$['a.b']").is_some(), "the dotted member is located");

            let lo = LoadOptions {
                format,
                keys: vec!["name".to_string(), "a.b".to_string(), "missing".to_string()],
                ..Default::default()
            };
            let got = load_bytes(&bytes, &lo).unwrap();
            assert_eq!(got.as_object().unwrap().len(), 2);
            assert_eq!(got.get("name").unwrap().as_str().unwrap(), "scan");
            assert_eq!(got.get("a.b").unwrap().as_str().unwrap(), "dotted");

            let lo = LoadOptions {
                format,
                ..Default::default()
            };
            let back = load_bytes(&bytes, &lo).unwrap();
            assert_eq!(back.get("name").unwrap().as_str().unwrap(), "scan");
            assert_eq!(back.get("count").unwrap().as_i64().unwrap(), 7);
        }
    }
}
