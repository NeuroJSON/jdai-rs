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
//! The JSON-Mmap table that may lead a document, `LoadOptions::keys`,
//! in-place updates with replacement records, [`ChunkedArray`](crate::chunks::ChunkedArray)
//! (`crate::chunks`), `repack` and the zero-copy file views
//! ([`load_zero_copy`]) are ported; the
//! multi-root lists are not yet. YAML is read and written as JSON text until
//! the YAML phase lands.

use std::sync::Arc;

use crate::bjdata::{self, ReadOptions};
use crate::bjwrite::{self, WriteOptions};
use crate::builder::{Builder, DecodingBuilder};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::jdata::{self, DecodeOptions, EncodeOptions};
use crate::json::{self, JsonReadOptions, JsonWriteOptions, NonFinite};
use crate::mmap::{self, MmapEntry, MmapTable};
use crate::msgpack;
use crate::replace;
use crate::value::{Buffer, Order, Owner, Value};
use crate::yaml;

/// The library's version (C++ `jdai::version`).
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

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

    // NaN and Infinity, which JSON writers emit: the BJData markers N and I
    // could start them, but no BJData value goes on with those letters
    for w in [&b"NaN"[..], b"Infinity"] {
        let e = k + w.len();
        if p.len() >= e
            && p[k..e] == *w
            && (e == p.len() || ws(p[e]) || matches!(p[e], b',' | b']' | b'}'))
        {
            return Format::Json;
        }
    }

    // a plain scalar inside a collection: [a, b] is YAML, not a BJData marker
    // (the marker letters Z N T F i U I u l m L M h d D C S H B are BJData's)
    if depth > 0 && c.is_ascii_alphabetic() && !b"ZNTFiUIulmLMhdDCSHB".contains(&c) {
        return Format::Yaml;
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
        // BJData: a key's length marker, the $ and # of an optimized object, or
        // no-op padding; {a: 1} is a YAML flow mapping
        return if d == b'"' || d == b'}' {
            Format::Json
        } else if bjdata_int_marker(d) || d == b'$' || d == b'#' || d == b'N' {
            Format::Bjdata
        } else {
            Format::Yaml
        };
    }

    if d == b']' {
        return Format::Json; // [] reads the same in both
    }

    // a nested bracket or a marker: decided by the inner value
    sniff(p, q, depth + 1)
}

/// Whether `c` is one of BJData's integer markers (`iU Iu lmLM`), as an object
/// key's length is written. C++ `api.cpp`'s `bjdata_int_marker`.
fn bjdata_int_marker(c: u8) -> bool {
    matches!(c, b'i' | b'U' | b'I' | b'u' | b'l' | b'm' | b'L' | b'M')
}

/// The format the bytes look like: a UTF-8 byte order mark makes it text (JSON
/// or YAML), the first non-white-space byte decides between MessagePack (its map,
/// array and string type bytes), YAML text (via `yaml_text`) and, via
/// `sniff`, JSON or BJData.
///
/// Port of C++ `jdai::format_of_bytes`.
pub fn format_of_bytes(p: &[u8]) -> Format {
    let bom = p.len() >= 3 && p[..3] == [0xEF, 0xBB, 0xBF];
    let mut k = if bom { 3 } else { 0 };

    while k < p.len() && ws(p[k]) {
        k += 1;
    }

    if k >= p.len() {
        return Format::Json; // nothing but white space: the parser says so
    }

    let c = p[k];

    // MessagePack maps, arrays and strings have type bytes no JSON or BJData
    // document starts with
    if !bom && ((0x80..=0xBF).contains(&c) || (0xDC..=0xDF).contains(&c)) {
        return Format::MessagePack;
    }

    if c != b'{' && c != b'[' {
        if yaml_text(p, k) {
            return Format::Yaml;
        }

        if bom {
            return Format::Json;
        }
    }

    let f = sniff(p, k, 0);

    if bom && f == Format::Bjdata {
        Format::Json
    } else {
        f
    }
}

/// Whether the bytes from `k` look like YAML text rather than JSON or BJData: a
/// directive or a comment, a `- ` sequence entry, a quoted scalar that is a key
/// (`": "` after its closing quote), or a `": "` mapping on the first line (and
/// no binary byte on it). C++ `api.cpp`'s `yaml_text`.
fn yaml_text(p: &[u8], k: usize) -> bool {
    let n = p.len();
    let starts = |w: &[u8]| n - k >= w.len() && p[k..k + w.len()] == *w;

    if starts(b"---")
        || starts(b"%YAML")
        || starts(b"%TAG")
        || p[k] == b'#'
        || (p[k] == b'-' && (k + 1 == n || ws(p[k + 1])))
    {
        return true;
    }

    if p[k] == b'"' {
        // a quoted scalar: a key only when ": " follows its closing quote
        // (else a JSON string)
        let mut q = k + 1;

        while q < n && p[q] != b'"' && p[q] != b'\n' {
            q += if p[q] == b'\\' { 2 } else { 1 };
        }

        if q >= n || p[q] != b'"' {
            return false;
        }

        q += 1;

        while q < n && (p[q] == b' ' || p[q] == b'\t') {
            q += 1;
        }

        return q + 1 < n && p[q] == b':' && ws(p[q + 1]);
    }

    let end = (k + 4096).min(n);
    let mut q = k;

    while q < end && p[q] != b'\n' {
        if p[q] < 0x20 && p[q] != b'\t' && p[q] != b'\r' {
            return false; // binary, not text
        }

        if p[q] == b':' && q + 1 < n && ws(p[q + 1]) {
            return true;
        }

        q += 1;
    }

    false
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
    /// JSON text settings (`nonfinite` is resolved by `json_options` when it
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
        // C++'s parse_yaml takes the same JsonReadOptions (numeric_arrays,
        // integers, max_depth)
        Format::Yaml => yaml::parse_bytes(p, &o.json),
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
/// [`jdata::decode`].
pub fn load_bytes(p: &[u8], o: &LoadOptions) -> Result<Value> {
    let f = if o.format != Format::Auto {
        o.format
    } else {
        format_of_bytes(p)
    };

    if let Some(r) = load_in_place(p, f, o) {
        return r;
    }

    // a JSON-Mmap table leads the document: read through it. The format is
    // re-sniffed from the byte after the table (a table and its document can
    // be of different formats, and a table of JSON records sniffs as BJData:
    // `[[` with no white space before the record's quote)
    if o.mmap && matches!(f, Format::Json | Format::Bjdata) {
        let mut t = MmapTable::default();
        let mut docbase = 0;
        let mut embedded = false;
        let mut parsed = None;

        let found = mmap::inline_table(
            p,
            json_of(f),
            &mut t,
            &mut docbase,
            Some(&mut embedded),
            o.binary.input_owner.clone(),
            &mut parsed,
        )
        .is_ok();

        if found {
            let dj = if o.format != Format::Auto {
                json_of(f)
            } else {
                format_of_bytes(&p[docbase..]) == Format::Json
            };

            let mut lo = o.clone();
            lo.format = if dj { Format::Json } else { Format::Bjdata };

            // payloads are decoded where they are in the input, not from a copy;
            // the arrays that stay views of it are copied out at the end
            if !dj && o.decode && !o.binary.zero_copy && o.binary.input_owner.is_some() {
                lo.binary.zero_copy = true;
                return Ok(owned(load_table(p, &t, docbase, &lo, embedded)?));
            }

            return load_table(p, &t, docbase, &lo, embedded);
        }

        // no table: a JSON object with no embedded table was parsed to look for
        // one. That parse used the default JSON options, so it stands in for a
        // whole read only when this read would parse the same way (the common
        // case); otherwise the document is parsed below with these options.
        if let Some(v) = parsed.take() {
            if f == Format::Json && o.json == JsonReadOptions::default() {
                let v = if o.keys.is_empty() {
                    v
                } else {
                    select_keys(&v, &o.keys)
                };
                return finish(v, o);
            }

            // a BJData document was parsed with the default options too, its
            // typed arrays as views of the input: it stands in for a whole
            // read under the same options. The decode reads the compressed
            // payloads straight from the input, and whatever views remain are
            // copied out afterwards unless zero copy was asked for, so the
            // result is what the second parse would have given.
            if f == Format::Bjdata && reads_as_default(&o.binary) {
                let v = if o.keys.is_empty() {
                    v
                } else {
                    select_keys(&v, &o.keys)
                };
                let v = finish(v, o)?;
                return Ok(if o.binary.zero_copy { v } else { owned(v) });
            }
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

/// [`load_bytes`] for BJData and UBJSON whose compressed payloads are decoded
/// where they are in `p`, not copied from it first (C++ `load_bytes`'s
/// `payloads`). `None`: nothing to gain, or the document must be read through
/// its JSON-Mmap table.
fn load_in_place(p: &[u8], f: Format, o: &LoadOptions) -> Option<Result<Value>> {
    if !o.decode
        || !matches!(f, Format::Bjdata | Format::Ubjson)
        || o.binary.zero_copy
        || o.binary.input_owner.is_some()
    {
        return None;
    }

    let table = o.mmap && f == Format::Bjdata;
    let mut doc = p;

    if table {
        let mut lead = p.iter().filter(|c| **c != b'N');

        if lead.next() == Some(&b'[') && lead.next() == Some(&b'[') {
            if !o.keys.is_empty() {
                return None;
            }

            match alone_after_table(p, f, o)? {
                (from, to, false) => doc = &p[from..to],
                _ => return None,
            }
        }
    }

    let mut r = o.binary.clone();
    r.ubjson |= f == Format::Ubjson;
    let mark = Arc::new(Owner::owned(Vec::new()));
    let (v, several) = match bjdata::parse_in_place(doc, &r, &mark) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };

    // the first of several roots may be, or hold, a table
    if several && table && doc.len() == p.len() {
        return None;
    }

    let v = if o.keys.is_empty() {
        v
    } else {
        select_keys(&v, &o.keys)
    };
    let input = jdata::InPlace {
        mark: &mark,
        p: doc,
    };
    Some(jdata::decode_in_place(v, &o.jdata, input))
}

/// Where the document that a JSON-Mmap table at the start of `p` describes
/// begins and ends, and whether it is JSON, when it can be read by itself: no
/// value of it was moved behind it by an update. `None`: read it as a value.
fn alone_after_table(p: &[u8], f: Format, o: &LoadOptions) -> Option<(usize, usize, bool)> {
    let ws = |c: u8| matches!(c, b' ' | b'\t' | b'\n' | b'\r');
    let mut t = MmapTable::default();
    let mut docbase = 0;
    let mut embedded = false;
    mmap::inline_table(
        p,
        json_of(f),
        &mut t,
        &mut docbase,
        Some(&mut embedded),
        o.binary.input_owner.clone(),
        &mut None,
    )
    .ok()?;

    let json = if o.format != Format::Auto {
        json_of(f)
    } else {
        format_of_bytes(&p[docbase..]) == Format::Json
    };
    let doc = t.find("$")?;
    let end = doc.start.checked_sub(1)?.checked_add(doc.length)?;
    let docend = docbase.checked_add(usize::try_from(end).ok()?)?;
    let blank = |c: &u8| if json { ws(*c) } else { *c == b'N' };

    if embedded
        || t.entries.iter().any(|e| e.start > end)
        || !p.get(docend..)?.iter().all(blank)
        || docend <= docbase
    {
        return None;
    }

    Some((docbase, docend, json))
}

/// Parse bytes into a builder, as [`load_bytes`]: JSON, BJData, UBJSON and
/// MessagePack straight from the parser, their JData annotations decoded on the
/// way when [`decode`](LoadOptions::decode) is set (C++ `load_bytes(p, n, b,
/// o)`); other formats, `keys`, and documents with values moved by an update
/// through a [`Value`].
///
/// `p` must lie in [`input_owner`](crate::bjdata::ReadOptions::input_owner)'s
/// bytes when that is set; compressed payloads are then decoded where they are.
///
/// # Errors
///
/// As [`load_bytes`], and when the builder rejects an event.
pub fn load_bytes_to<B: Builder + ?Sized>(p: &[u8], b: &mut B, o: &LoadOptions) -> Result<()> {
    let mut f = if o.format != Format::Auto {
        o.format
    } else {
        format_of_bytes(p)
    };
    let mut direct = o.keys.is_empty()
        && match f {
            Format::Json => !o.json.numeric_arrays && !o.json.last_duplicate,
            Format::Bjdata | Format::Ubjson | Format::MessagePack => !o.binary.last_duplicate,
            _ => false,
        };
    let mut doc = p;

    if direct && o.mmap && matches!(f, Format::Json | Format::Bjdata) {
        // a first root that is a list starting with a list may be a JSON-Mmap
        // table; the document after it goes to the builder
        let q = if json_of(f) {
            p.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(p)
        } else {
            p
        };
        let mut lead = q.iter().filter(|c| {
            !(if json_of(f) {
                matches!(c, b' ' | b'\t' | b'\n' | b'\r')
            } else {
                **c == b'N'
            })
        });

        if lead.next() == Some(&b'[') && lead.next() == Some(&b'[') {
            match alone_after_table(p, f, o) {
                Some((from, to, json)) => {
                    doc = &p[from..to];
                    f = if json { Format::Json } else { Format::Bjdata };
                }
                None => direct = false,
            }
        }
    }

    if !direct {
        let mut r = Err(Error::bad("the document was not read"));
        b.heavy(&mut || r = load_bytes(p, o));
        return crate::builder::emit(&r?, b);
    }

    if !o.decode {
        return parse_to(f, doc, b, o);
    }

    let mut dec = DecodingBuilder::new(b, &o.jdata);

    if o.binary.input_owner.is_some() && !o.binary.zero_copy {
        dec.payloads();
    }

    parse_to(f, doc, &mut dec, o)
}

/// Parse bytes of one of the formats that have events into a builder.
fn parse_to<B: Builder + ?Sized>(f: Format, p: &[u8], b: &mut B, o: &LoadOptions) -> Result<()> {
    match f {
        Format::Json => json::parse_to(p, b, &o.json),
        Format::MessagePack => msgpack::parse_to(p, b, &o.binary),
        _ => {
            let mut r = o.binary.clone();
            r.ubjson |= f == Format::Ubjson;

            if !o.decode && !r.zero_copy {
                r.input_owner = None; // nothing decodes the payloads: no views
            }

            bjdata::parse_to(p, b, &r)
        }
    }
}

/// Read a file into a builder, as [`load`] and [`load_bytes_to`] (C++
/// `load(path, b, o)`).
///
/// # Errors
///
/// As [`load`], and when the builder rejects an event.
pub fn load_to<B: Builder + ?Sized>(path: &str, b: &mut B, o: &LoadOptions) -> Result<()> {
    let (owner, lo) = mapped(path, o)?;
    load_bytes_to(owner.bytes(), b, &lo)
}

/// Whether a format reads its document as JSON text (C++ passes
/// `f == Format::JSON` to the table readers; YAML has no JSON-Mmap table).
/// Whether a BJData read with these options parses as the default options do
/// (zero copy and its owner aside): the condition for reusing the parse that
/// looked for a table.
fn reads_as_default(r: &ReadOptions) -> bool {
    let d = ReadOptions::default();
    !r.ubjson
        && r.max_depth == d.max_depth
        && r.soa_columns == d.soa_columns
        && r.soa_marker == d.soa_marker
}

/// Whether a value holds a view of memory it does not own anywhere inside.
fn has_view(v: &Value) -> bool {
    match v {
        Value::Nd(a) => matches!(a.buf, Buffer::View { .. }),
        Value::Array(items) => items.items.iter().any(has_view),
        Value::Object(m) => m.iter().any(|(_, x)| has_view(x)),
        _ => false,
    }
}

/// The value with every view inside it copied into memory of its own (what a
/// parse without zero copy gives); untouched when it holds none.
pub(crate) fn owned(v: Value) -> Value {
    if !has_view(&v) {
        return v;
    }

    match v {
        Value::Nd(a) => {
            let mut a = Arc::unwrap_or_clone(a);
            a.buf = Buffer::copy_of(&a.buf);
            Value::Nd(Arc::new(a))
        }
        Value::Array(items) => {
            // the record mark survives the copy (C++ jdata keeps it too)
            let mut items = Arc::unwrap_or_clone(items);
            let records = items.records;
            Value::Array(Arc::new(crate::value::Recs {
                items: std::mem::take(&mut items.items)
                    .into_iter()
                    .map(owned)
                    .collect(),
                records,
            }))
        }
        Value::Object(m) => Value::Object(Arc::new(
            Arc::unwrap_or_clone(m)
                .into_iter()
                .map(|(k, x)| (k, owned(x)))
                .collect(),
        )),
        other => other,
    }
}

fn json_of(f: Format) -> bool {
    matches!(f, Format::Json)
}

/// Write a value as bytes in `o.format` (C++ `api.cpp`'s `save_bytes`).
///
/// With [`MmapMode::On`], a JSON-Mmap table leads
/// the document: JSON text with its table, or the BJData document with
/// [`table_for_document`](crate::mmap::table_for_document)'s bytes before it;
/// any other format is an error.
///
/// # Errors
///
/// As [`jdata::encode`] and the format's writer;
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
                // room for the whole document up front: extending a small table
                // buffer to the document's size would otherwise grow it by
                // doubling, copying the (large) payload on the way
                out.reserve(doc.len());
                out.extend_from_slice(&doc);
                Ok(out)
            }
            _ => Err(Error::bad(
                "JSON-Mmap tables are written for JSON and BJData",
            )),
        };
    }

    match f {
        Format::Json => json::dump_bytes(&e, &json_options(o)),
        Format::Ubjson => {
            let mut w = o.binary.clone();
            w.ubjson = true;
            bjwrite::dump(&e, &w)
        }
        Format::MessagePack => msgpack::dump(&e, o.binary.compact, false),
        // C++'s dump_yaml writes NaN and Inf as YAML's own (.nan, .inf), with
        // o.json's float_digits and float_point
        Format::Yaml => {
            let y = yaml::YamlWriteOptions {
                float_digits: o.json.float_digits,
                float_point: o.json.float_point,
                ..Default::default()
            };
            Ok(yaml::dump(&e, &y)?.into_bytes())
        }
        Format::Auto | Format::Bjdata => bjwrite::dump(&e, &o.binary),
    }
}

/// JSON text with its table: `[table]\n{document}\n` (C++ `api.cpp`'s
/// `json_with_table`).
fn json_with_table(e: &Value, o: &SaveOptions) -> Result<Vec<u8>> {
    let jo = json_options(o);
    let (doc, loc) = json::dump_located(e, &jo)?;
    let mut out = mmap::table_for(&loc, doc.len() as u64, true, 2, 1)?;
    // room for the document and the two newlines up front, so appending them
    // does not grow the buffer by doubling
    out.reserve(doc.len() + 2);
    out.extend_from_slice(b"\n");
    out.extend_from_slice(&doc);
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
pub(crate) fn read_located(
    p: &[u8],
    docbase: usize,
    e: &MmapEntry,
    o: &LoadOptions,
) -> Option<Value> {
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

/// The document after the table, read whole: one root, as C++ `api.cpp`'s
/// `parse_one` reads it — the roots after the document are the replacement
/// records, not part of it.
fn parse_document(p: &[u8], docbase: usize, o: &LoadOptions) -> Result<Value> {
    let v = match o.format {
        Format::Json | Format::Yaml => json::parse_one_at(p, p.len(), docbase, &o.json)?.0,
        Format::MessagePack => msgpack::parse_at(&p[docbase..], &o.binary)?.0,
        _ => bjdata::parse_at(&p[docbase..], &o.binary)?.0,
    };

    Ok(v)
}

/// The path of a key: itself when it is a path (`$...`), else the name of a
/// top-level member (C++ `api.cpp`'s `key_path`, with `mmap.cpp`'s
/// `mmap_member` for the name).
pub(crate) fn key_path(key: &str) -> String {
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
/// With no `keys`, the document after the table is read whole, the values an
/// in-place update moved after the document put back in their places. With
/// `keys`, each wanted path is read through the locator that names it; a path
/// with no locator of its own is walked inside the value of the locator that
/// holds it (its ancestor), or inside the document when no locator holds it.
/// The result is an object of the keys that were found, in the order asked,
/// keyed by the original key strings; absent ones are left out. A table that
/// no longer matches the file, or a key the table cannot locate, falls back to
/// reading the document whole and selecting the keys from it (C++ `api.cpp`'s
/// `keys_by_table` and its fallback in `load_bytes`).
fn load_table(
    p: &[u8],
    t: &MmapTable,
    docbase: usize,
    o: &LoadOptions,
    embedded: bool,
) -> Result<Value> {
    // where the document itself starts: past the white space or no-op bytes
    // that follow the table (the locators count from `docbase`, C++ `load_bytes`
    // parses from the byte after that white space)
    let docstart = {
        let json = matches!(o.format, Format::Json | Format::Yaml);
        let mut s = docbase;

        while s < p.len()
            && (if json {
                matches!(p[s], b' ' | b'\t' | b'\n' | b'\r')
            } else {
                p[s] == b'N'
            })
        {
            s += 1;
        }

        s
    };

    // the document itself: read whole, with the values an update moved put
    // back (C++ `load_bytes`'s `resolve_moved` on the document after the
    // table; an embedded table describes a header, not a moved document)
    if o.keys.is_empty() {
        let mut doc = parse_document(p, docstart, o)?;

        if !embedded {
            replace::resolve_moved(o.format, p, docbase, t, o, &mut doc)?;
        }

        return finish(doc, o);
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
                let prefix = e2.path.as_bytes().len() < path.len()
                    && path.as_bytes().starts_with(e2.path.as_bytes())
                    && matches!(
                        path.as_bytes().get(e2.path.as_bytes().len()),
                        Some(b'.' | b'[')
                    );

                if prefix
                    && e.is_none_or(|cur| e2.path.as_bytes().len() > cur.path.as_bytes().len())
                {
                    e = Some(e2);
                }
            }

            let Some(e) = e else {
                ok = false; // not listed: the full parse tells whether it exists
                break;
            };

            // a member's value follows its name (a value moved by an update
            // stands after the document): the bytes before it must be the
            // member's `:` or name, or the locator does not check out
            // (C++ `keys_by_table`)
            let docend = t
                .find("$")
                .map(|d| (d.start - 1 + d.length) as usize)
                .unwrap_or(0);
            let steps = mmap::mmap_steps(&e.path.to_str_lossy());

            if let Some((_, st)) = &steps {
                if let Some(last) = st.last().filter(|_| e.start >= 1) {
                    if !last.index && (t.find("$").is_none() || (e.start - 1) < docend as u64) {
                        let at = docbase + (e.start - 1 - e.before.min(e.start - 1)) as usize;
                        let good = if o.format == Format::Json || o.format == Format::Yaml {
                            at > 0 && p[at - 1] == b':'
                        } else {
                            at >= last.name.len()
                                && &p[at - last.name.len()..at] == last.name.as_bytes()
                        };

                        if !good {
                            ok = false;
                            break;
                        }
                    }
                }
            }

            // the value: the locator's bytes, ending where the locator says;
            // the rest of the path, inside it, when the locator holds a part
            let hv = match read_located(p, docbase, e, o) {
                Some(v) => v,
                None => {
                    ok = false;
                    break;
                }
            };

            let mut v = if e.path.as_bytes().len() < path.len() {
                let rest = format!("${}", &path[e.path.as_bytes().len()..]);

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

            // a value an update moved after the document: its stubs read
            // through the records there (C++ `keys_by_table`)
            if let Some(docend) = replace::data_after(o.format, p, docbase, t) {
                let mut roots = replace::Roots::new();
                roots.scan(o.format, p, docend, o);
                replace::resolve_stubs(o.format, p, docend, &mut roots, o, &mut v, &path)?;
            }

            m.push((key.clone(), finish(v, o)?));
        }

        if ok {
            return Ok(Value::map(m));
        }
    }

    // the fallback: the document whole, the values it moved put back, the keys
    // selected from it
    let mut doc = parse_document(p, docstart, o)?;

    if !embedded {
        replace::resolve_moved(o.format, p, docbase, t, o, &mut doc)?;
    }

    finish(select_keys(&doc, &o.keys), o)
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
/// [`format_of_bytes`] on its content. The file is mapped read-only, not read
/// into a fresh buffer (C++ `jdai::load` maps it), so a keyed read touches
/// only the members the table locates and a full load parses from the mapping
/// instead of a copy of the whole file. With [`zero_copy`](crate::bjdata::ReadOptions::zero_copy)
/// set, the typed arrays are views into the mapping rather than copies (the
/// [`Owner`] keeps it alive past the file handle);
/// writing one of those arrays copies its bytes out first, so the file and any
/// other view of it are untouched (as C++'s `MAP_PRIVATE` pages do).
///
/// # Errors
///
/// [`Error::Io`](crate::error::Error) when the file cannot be opened or
/// mapped, else as [`load_bytes`].
pub fn load(path: &str, o: &LoadOptions) -> Result<Value> {
    let (owner, lo) = mapped(path, o)?;
    load_bytes(owner.bytes(), &lo)
}

/// A file mapped, and the options to read it with: its format, and the mapping
/// as the owner of its bytes.
fn mapped(path: &str, o: &LoadOptions) -> Result<(Arc<Owner>, LoadOptions)> {
    let m = jdai_mmap::MappedFile::map(path).map_err(Error::Io)?;
    let mut lo = o.clone();

    if lo.format == Format::Auto {
        lo.format = format_of_path(path);
    }

    if lo.format == Format::Auto {
        lo.format = format_of_bytes(m.as_bytes());
    }

    // the owner keeps the mapping alive: for the zero-copy views when they are
    // asked for (C++ api.cpp's load: `lo.binary.input_owner = m.owner`), and
    // for the JSON-Mmap table sniff in load_bytes, whose slow-format fallback
    // parse then reads a document's typed arrays as views it drops rather than
    // copying the whole document to find there is no table
    let owner = Arc::new(Owner::mapped(m));
    lo.binary.input_owner = Some(Arc::clone(&owner));
    Ok((owner, lo))
}

/// Read a file with its typed arrays as views into a read-only mapping of it:
/// [`load`] with [`zero_copy`](crate::bjdata::ReadOptions::zero_copy) forced
/// on. No payload is copied, the arrays' bytes are the file's, and the mapping
/// outlives the file handle. Only BJData and UBJSON have typed arrays; a JSON
/// file's document reads as [`load`] does.
///
/// # The views alias the file
///
/// The returned arrays are views into the mapped file, so they mirror it: if
/// the file changes while a view is alive, the arrays' bytes change with it.
/// jdai's own writes do not do that silently — [`save`] replaces a path with a
/// live zero-copy mapping through a temporary file and a rename, so the view
/// keeps the old, still-valid inode (stable, never faulting, never silently
/// changed) while the path gets the new bytes; [`update`] rewrites in place and
/// still refuses such a path, so drop the view (or load with a copy) before
/// updating. [`repack`] likewise replaces the file through a temporary file and
/// rename.
///
/// What jdai cannot govern is everything else: another process writing the
/// file, or a direct file operation by the caller, can still change or truncate
/// it under a live mapping — and truncating can fault on access. Do not do that
/// while a view of the file is alive; use [`load`] (which copies) when the file
/// may change underneath.
///
/// # Errors
///
/// [`Error::Io`](crate::error::Error) when the file cannot be opened or
/// mapped, else as [`load_bytes`].
pub fn load_zero_copy(path: &str, o: &LoadOptions) -> Result<Value> {
    let mut lo = o.clone();
    lo.binary.zero_copy = true;
    load(path, &lo)
}

/// Write a value to a file: the format from `o.format`, else the path
/// extension, else BJData (C++ `jdai::save`). A file that is there already is
/// replaced in one step: when the save fails, it is unchanged.
///
/// A JSON-Mmap table leads the document when [`SaveOptions::mmap`] is
/// [`MmapMode::On`], or — by default — for the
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

    write_save(path, v, &so)
}

/// Write `pieces` as the file `path`, over an old one through a new file and a
/// rename: a save that fails leaves the old file, and live zero-copy views of
/// it keep their bytes.
pub(crate) fn write_pieces(path: &str, pieces: &[&[u8]]) -> Result<()> {
    let threads = jdai_codecs::parallel::threads();
    jdai_mmap::write_file(std::path::Path::new(path), pieces, threads).map_err(Error::Io)
}

/// The bytes of `save`, written to `path`: a top-level native array's payload
/// straight from the array's memory when it qualifies (C++
/// `save_bjdata_prefixed`), else the document buffer.
fn write_save(path: &str, v: &Value, so: &SaveOptions) -> Result<()> {
    // A top-level native array's payload is written straight from the array's
    // memory (C++ `save_bjdata_prefixed`): the header, then the payload, so a
    // large array reaches the file once instead of being copied into a document
    // buffer and written from there. Only the plain little-endian BJData case
    // with no table and no JData transformation qualifies — compression or
    // annotation would encode the array into something else, and the bytes path
    // below writes that; anything else also takes the bytes path.
    if so.format == Format::Bjdata
        && so.mmap == MmapMode::Off
        && !so.binary.ubjson
        && !so.binary.compact
    {
        if let Some(a) = v.ndarray_ref() {
            let in_order = a.order == Order::RowMajor
                || a.order_free()
                || (a.order == Order::ColMajor && so.binary.keep_order);
            let j = &so.jdata;
            // the bytes path runs `jdata::encode`, which leaves a plain array
            // untouched only when nothing below asks for a transformation
            let untransformed = !a.complex
                && a.dtype != DType::Bool
                && !(so.encode
                    && (j.annotate
                        || (j.annotate_nd && a.dims.len() > 2)
                        || (!j.compression.is_empty() && a.numel() as u64 > j.compress_min)));

            if in_order && untransformed && a.numel() > 0 {
                let header = bjwrite::dump_header_only(v, &so.binary)?;
                return write_pieces(path, &[&header, a.bytes()]);
            }
        }
    }

    // BJData: written in pieces (C++ `save_bjdata_prefixed`), the large
    // payloads straight from the arrays' memory and the table, if any, first
    // — not built into one buffer, then a table and that buffer into another
    if so.format == Format::Bjdata {
        let e = encoded(v, so, Format::Bjdata)?;
        let table = so.mmap == MmapMode::On;
        let mut loc = MmapTable::default();
        let (pieces, size) =
            bjwrite::dump_pieces(&e, &so.binary, if table { Some(&mut loc) } else { None })?;
        let head = if table {
            mmap::table_for_document(&loc, size as u64, so.binary.align)?
        } else {
            Vec::new()
        };
        let mut all: Vec<&[u8]> = Vec::with_capacity(pieces.len() + 1);
        all.push(&head);
        all.extend(pieces.iter().map(|p| p.bytes()));
        return write_pieces(path, &all);
    }

    write_pieces(path, &[&save_bytes(v, so)?])
}

/// Replace the value at `target` in a JSON-Mmap file with `v`, returning the
/// rewritten bytes (C++ `jdai::update`, which writes the file in place; here
/// the same bytes come back for the caller to write).
///
/// `target` is a key as [`LoadOptions::keys`](crate::api::LoadOptions::keys)
/// names one: a bare name is a top-level member (quoted when it holds `.`,
/// `[`, `]`, `'` or `\`), a key starting with `$` is a path into the document.
/// The file must lead with a JSON-Mmap table.
///
/// The new value goes where the old one was when it fits there (with its white
/// space or no-op bytes; the rest padded), else it is appended after the
/// document as a replacement record (JData `_DataReplace_`) and the old place
/// holds a stub that names it, as long as the stub fits. A stale table, a
/// member the table does not list, or a value with no room even for the stub
/// rewrites the whole file, with its table. The locators inside the old value
/// are dropped, and the table's `ReferenceFileBytes` follows the new size.
///
/// # Errors
///
/// [`Error::Malformed`](crate::error::Error) when the file has no JSON-Mmap
/// table, when `target` is not a member or a path in the document, when the
/// table cannot be rewritten in place (its numbers are not of fixed width),
/// and as [`save_bytes`] and the writers.
pub fn update_bytes(p: &[u8], target: &str, v: &Value, o: &SaveOptions) -> Result<Vec<u8>> {
    let f = if o.format != Format::Auto {
        o.format
    } else {
        format_of_bytes(p)
    };

    if !matches!(f, Format::Json | Format::Bjdata) {
        return Err(Error::bad(
            "update: only JSON and BJData files have JSON-Mmap tables",
        ));
    }

    let json = f == Format::Json;
    let mut t = MmapTable::default();
    let mut docbase = 0;

    if mmap::inline_table(p, json, &mut t, &mut docbase, None, None, &mut None).is_err() {
        return Err(Error::bad("update: the file has no JSON-Mmap table"));
    }

    // the table's own bytes: it must come out the same size (fixed-width
    // numbers), past a byte order mark and any white space
    let mut tstart = if json && p.len() >= 3 && &p[..3] == b"\xEF\xBB\xBF" {
        3
    } else {
        0
    };

    while tstart < docbase && p[tstart] != b'[' {
        tstart += 1;
    }

    let tsize = docbase - tstart;
    let fb = t.meta_value("ReferenceFileBytes");
    let stale =
        fb.is_some_and(|b| b.is_number() && b.as_double().unwrap_or(f64::NAN) != p.len() as f64);

    // key: a top-level member's name, or a path ("$.a.b[2]")
    let kp0 = key_path(target);
    let (_, steps) = mmap::mmap_steps(&kp0)
        .filter(|(r, s)| *r == 0 && !s.is_empty())
        .ok_or_else(|| {
            Error::bad(format!(
                "update: '{target}' is not a member or a path in the document"
            ))
        })?;

    let mut top = steps.len() == 1 && !steps[0].index; // a member of the root object
    let mut kp = kp0;
    let mut eidx = t.find(&kp).cloned();
    let mut nv = Vec::new();

    // the new value, encoded as save() would
    let mut so = o.clone();
    so.format = f;
    so.mmap = MmapMode::Off;

    if eidx.is_none() {
        // not listed: the listed value holding it, written again with the
        // change, when it fits
        let mut a: Option<&MmapEntry> = None;

        for e2 in &t.entries {
            let holds = e2.path.as_bytes().len() < kp.len()
                && matches!(
                    kp.as_bytes().get(e2.path.as_bytes().len()),
                    Some(b'.' | b'[')
                )
                && kp.as_bytes().starts_with(e2.path.as_bytes())
                && e2.path != "$";

            if holds && a.is_none_or(|cur| e2.path.as_bytes().len() > cur.path.as_bytes().len()) {
                a = Some(e2);
            }
        }

        if let Some(a) = a.filter(|_| !stale) {
            let ap = a.path.clone();
            let mut lo = LoadOptions {
                format: f,
                decode: false,
                ..Default::default()
            };
            lo.json.integers = true; // integers stay integers when written again
            let rest = format!("${}", &kp[ap.as_bytes().len()..]);

            if let Some(mut held) = read_located(p, docbase, a, &lo) {
                if let Some((_, rsteps)) = mmap::mmap_steps(&rest) {
                    if set_at(&mut held, &rsteps, encoded(v, &so, f)?).is_ok() {
                        let sa = SaveOptions {
                            format: f,
                            mmap: MmapMode::Off,
                            encode: false,
                            ..o.clone()
                        };

                        if let Ok(av) = save_bytes(&held, &sa) {
                            let ab = a.before.min(a.start - 1);

                            if (av.len() as u64) <= ab + a.length + a.after {
                                eidx = Some(a.clone());
                                kp = ap.to_str_lossy().into_owned();
                                top = false;
                                nv = av;
                            }
                        }
                    }
                }
            }
        }
    }

    // the new bytes: the value as save() writes it, in the file's format
    if nv.is_empty() {
        nv = save_bytes(v, &so)?;
    }

    let nvsize = nv.len() as u64;
    let pad = if json { b' ' } else { b'N' };
    let located = eidx.as_ref().is_some_and(|e| e.fields >= 2 && e.start > 0);
    let (region_at, region) = match eidx.as_ref().filter(|e| e.fields >= 2 && e.start > 0) {
        Some(e) => {
            let before = e.before.min(e.start - 1);
            (
                docbase + (e.start - 1 - before) as usize,
                before + e.length + e.after,
            )
        }
        None => (0, 0),
    };
    let refsize = replace::stub_bytes(999999, json).len() as u64; // room a stub may need

    if stale || !located || (nvsize > region && (!top || refsize > region)) {
        // not in place: the whole file again (with the member added or
        // replaced), with its table
        let mut lo = LoadOptions {
            format: f,
            decode: false,
            ..Default::default()
        };
        lo.json.integers = true; // integers stay integers when written again
        let docstart = {
            let mut s = docbase;

            while s < p.len()
                && (if json {
                    matches!(p[s], b' ' | b'\t' | b'\n' | b'\r')
                } else {
                    p[s] == b'N'
                })
            {
                s += 1;
            }

            s
        };
        let mut doc = parse_document(p, docstart, &lo)?;
        replace::resolve_moved(f, p, docbase, &t, &lo, &mut doc)?;
        set_at(&mut doc, &steps, encoded(v, &so, f)?)
            .map_err(|_| Error::bad(format!("update: '{target}' is not in the document")))?;

        let mut sw = o.clone();
        sw.format = f;
        sw.mmap = MmapMode::On;
        sw.encode = false;
        sw.json = json_options(o);
        return save_bytes(&doc, &sw);
    }

    let mut out;
    let mut filesize = p.len() as u64;

    if nvsize <= region {
        // written where the old value was, the rest of its region padded
        out = Vec::with_capacity(p.len());
        out.extend_from_slice(&p[..region_at]);
        out.extend_from_slice(&nv);
        out.extend(std::iter::repeat_n(pad, (region - nvsize) as usize));
        out.extend_from_slice(&p[region_at + region as usize..]);
        let ns = (region_at - docbase + 1) as u64;
        let nl = nvsize;
        let na = region - nvsize;
        update_entry(&mut t, &kp, ns, nl, na);
    } else {
        // appended as a replacement record, the k-th root after the document;
        // its old place holds the stub {"_DataReplace_": "$k"} (JData): the
        // record first, then the stub, then the table
        let docend = replace::data_after(f, p, docbase, &t).unwrap_or(p.len());
        let mut roots = replace::Roots::new();
        let mut lo = LoadOptions {
            format: f,
            decode: false,
            ..Default::default()
        };
        lo.json.integers = true; // integers stay integers when written again
        roots.scan(f, p, docend, &lo);
        let k = roots.span.len() as u64 + 1;
        let r#ref = replace::stub_bytes(k, json);

        if (r#ref.len() as u64) > region {
            return Err(Error::bad(
                "update: no room for the stub of the moved value",
            ));
        }

        let sep: &[u8] = if json { b"\n" } else { b"" };
        let pre = replace::record_prefix(&kp, json);
        let rec_at = p.len();
        out = Vec::with_capacity(p.len() + sep.len() + pre.len() + nv.len() + 1);
        out.extend_from_slice(&p[..region_at]);
        out.extend_from_slice(&r#ref);
        out.extend(std::iter::repeat_n(
            pad,
            (region - r#ref.len() as u64) as usize,
        ));
        out.extend_from_slice(&p[region_at + region as usize..]);
        out.extend_from_slice(sep);
        out.extend_from_slice(&pre);
        out.extend_from_slice(&nv);
        out.push(b'}');
        filesize = rec_at as u64 + sep.len() as u64 + pre.len() as u64 + nvsize + 1;
        let ns = rec_at as u64 + sep.len() as u64 + pre.len() as u64 - docbase as u64 + 1;
        update_entry(&mut t, &kp, ns, nvsize, 0);
    }

    // the table: the locators inside the old value point at nothing now, and
    // the file size follows; the table's own bytes must not change size
    for e2 in &mut t.entries {
        if e2.path.as_bytes().len() > kp.len()
            && matches!(e2.path.as_bytes().get(kp.len()), Some(b'.' | b'['))
            && e2.path.as_bytes().starts_with(kp.as_bytes())
        {
            e2.start = 0;
            e2.length = 0;
            e2.before = 0;
            e2.after = 0;
        }
    }

    for m in &mut t.meta {
        if m.0 == "ReferenceFileBytes" {
            m.1 = Value::uinteger(filesize, DType::UInt64);
        }
    }

    let tb = mmap::table_bytes(&t, json)?;

    if tb.len() != tsize {
        return Err(Error::bad(
            "update: the table cannot be rewritten in place (its numbers are not of fixed width)",
        ));
    }

    let mut fin = Vec::with_capacity(tstart + tb.len() + out.len() - docbase);
    fin.extend_from_slice(&p[..tstart]);
    fin.extend_from_slice(&tb);
    fin.extend_from_slice(&out[docbase..]);
    Ok(fin)
}

/// Set the entry of the path `path` in the table `t` to the new place of the
/// value written there.
fn update_entry(t: &mut MmapTable, path: &str, start: u64, length: u64, after: u64) {
    if let Some(e) = t.find_mut(path) {
        e.start = start;
        e.before = 0;
        e.length = length;
        e.after = after;
        e.fields = 4;
    }
}

/// Set the value at the steps of a path in a parsed document, as C++
/// `jdai::update`'s walk does: an item step needs the item there, a member step
/// needs the member there — only the last one adds a member when absent.
fn set_at(v: &mut Value, steps: &[crate::mmap::MmapStep], val: Value) -> Result<()> {
    let Some(s) = steps.first() else {
        *v = val;
        return Ok(());
    };

    if s.index {
        if !v.is_array() || s.i as usize >= v.size() {
            return Err(Error::bad("update: the path is not in the document"));
        }

        let Value::Array(a) = v else {
            unreachable!("checked an array")
        };
        let a = std::sync::Arc::make_mut(a);
        return set_at(&mut a.items[s.i as usize], &steps[1..], val);
    }

    if !v.is_object() {
        return Err(Error::bad("update: the path is not in the document"));
    }

    let found = v.get(&s.name).is_some();

    if !found && steps.len() != 1 {
        return Err(Error::bad("update: the path is not in the document"));
    }

    let Value::Object(m) = v else {
        unreachable!("checked an object")
    };
    let m = std::sync::Arc::make_mut(m);
    let i = match m.position(s.name.as_bytes()) {
        Some(i) => i,
        None => {
            m.push((s.name.clone().into(), Value::Null));
            m.len() - 1
        }
    };

    set_at(m.value_at_mut(i), &steps[1..], val)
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
    // As `save`: an in-place write (the tile path rewrites chunks in the file,
    // the other truncates and rewrites it) on a file this process has mapped
    // is refused, so a live zero-copy view is never truncated or silently
    // changed underneath.
    if jdai_mmap::is_mapped(std::path::Path::new(path)) {
        return Err(Error::bad(format!(
            "update: '{path}' has a live zero-copy mapping in this process; drop it (or load with a copy) before writing"
        )));
    }

    let mut uo = o.clone();

    if uo.format == Format::Auto {
        uo.format = format_of_path(path);
    }

    // the key must name a member or a path in the document, as C++ validates
    // before the tile path below (the root names neither)
    let kp = key_path(target);
    mmap::mmap_steps(&kp)
        .filter(|(r, s)| *r == 0 && !s.is_empty())
        .ok_or_else(|| {
            Error::bad(format!(
                "update: '{target}' is not a member or a path in the document"
            ))
        })?;

    // an array given for a listed member, in the form an array stored in tiles
    // takes: only its tiles whose chunks changed are rewritten when it is one
    // (C++ `api.cpp`'s `update_tiles`); otherwise, or when a chunk does not
    // fit, updated below
    if uo.format != Format::Json {
        if let Some(a) = v.ndarray_ref() {
            let mut ca = crate::chunks::ChunkedArray::default();

            if ca
                .open(path, target, &LoadOptions::default())
                .unwrap_or(false)
            {
                let st = ca.layout();
                let same = a.dims == ca.size()
                    && (uo.jdata.compression.is_empty() || uo.jdata.compression == st.compression);
                let same = if same && uo.jdata.chunk_auto {
                    // the stored tiles must be the ones auto_chunks would choose now
                    crate::jdata::auto_chunks(
                        &a.dims,
                        a.dtype.size() * if a.complex { 2 } else { 1 },
                    ) == st.chunks
                } else if same && !uo.jdata.chunks.is_empty() {
                    let mut c = uo.jdata.chunks.clone();

                    c.extend_from_slice(&a.dims[c.len()..]);

                    for k in 0..c.len().min(a.dims.len()) {
                        c[k] = c[k].max(1).min(a.dims[k]);
                    }

                    c == st.chunks
                } else {
                    same
                };

                if same {
                    let zero = vec![0u64; a.dims.len()];

                    if let Ok((true, _)) = ca.write_tiles(&zero, a, &uo.jdata) {
                        return Ok(());
                    }
                }
            }
        }
    }

    let bytes = std::fs::read(path)?;
    write_pieces(path, &[&update_bytes(&bytes, target, v, &uo)?])
}

/// The share of a file's bytes after its document (values and chunks moved by
/// updates, and what they left behind): 0 for a file without a JSON-Mmap table
/// or with nothing moved (C++ `jdai::moved_fraction`).
///
/// # Errors
///
/// [`Error::Io`](crate::error::Error) when the file cannot be read.
pub fn moved_fraction(path: &str) -> Result<f64> {
    let bytes = std::fs::read(path)?;
    let mut f = format_of_path(path);

    if f == Format::Auto {
        f = format_of_bytes(&bytes);
    }

    if !matches!(f, Format::Json | Format::Bjdata) || bytes.is_empty() {
        return Ok(0.0);
    }

    let mut t = MmapTable::default();
    let mut docbase = 0;

    if mmap::inline_table(
        &bytes,
        json_of(f),
        &mut t,
        &mut docbase,
        None,
        None,
        &mut None,
    )
    .is_err()
    {
        return Ok(0.0);
    }

    match replace::data_after(f, &bytes, docbase, &t) {
        Some(docend) => Ok((bytes.len() - docend) as f64 / bytes.len() as f64),
        None => Ok(0.0),
    }
}

/// Rewrite a file that has a JSON-Mmap table compactly (as h5repack does for
/// HDF5): values and chunks moved by updates (JData `_DataReplace_` stubs, and
/// the bare `"$k"` of older files) put back in their places, the expired
/// records and old copies left behind by updates dropped, chunk lists with an
/// `_ArrayChunkIndex_` written again with fresh slack (1/slack of each chunk,
/// 0: none) and a new index. Nothing is decoded or recompressed. The new file
/// is written beside the target and renamed over it. `out`: where to write
/// (empty: replace `path`). Returns the file sizes before and after (equal,
/// and nothing written, for a file without a table) (C++ `jdai::repack`).
///
/// # Errors
///
/// [`Error::Io`](crate::error::Error) when the file cannot be read, written or
/// renamed; [`Error::Malformed`](crate::error::Error) for a format without a
/// table; as [`save_bytes`] and the writers.
pub fn repack(path: &str, out: &str, slack: usize) -> Result<(u64, u64)> {
    let target = if out.is_empty() { path } else { out };
    let tmp = format!("{target}.repack-tmp");
    // the file is mapped, not read: a BJData document's typed arrays are
    // views into the mapping while it is written again (C++ `api.cpp`'s
    // repack), so no chunk payload is copied
    let m = jdai_mmap::MappedFile::map(path).map_err(Error::Io)?;
    let before = m.len() as u64;
    let mut f = format_of_path(path);

    if f == Format::Auto {
        f = format_of_bytes(m.as_bytes());
    }

    if !matches!(f, Format::Json | Format::Bjdata) {
        return Err(Error::bad(
            "repack: only JSON and BJData files have JSON-Mmap tables",
        ));
    }

    let mut t = MmapTable::default();
    let mut docbase = 0;

    if mmap::inline_table(
        m.as_bytes(),
        json_of(f),
        &mut t,
        &mut docbase,
        None,
        None,
        &mut None,
    )
    .is_err()
    {
        return Ok((before, before)); // no table: nothing was moved
    }

    // the document as stored (annotations and compressed chunks kept), moved
    // values put back
    let mut lo = LoadOptions {
        format: f,
        decode: false,
        ..Default::default()
    };
    lo.json.integers = true; // integers stay integers when written again

    let doc = if f == Format::Bjdata {
        let owner = Arc::new(Owner::mapped(m));
        lo.binary.zero_copy = true; // the chunks written from the old file's mapping
        lo.binary.input_owner = Some(Arc::clone(&owner));
        load_bytes(owner.bytes(), &lo)?
    } else {
        load_bytes(m.as_bytes(), &lo)?
    };

    let mut so = SaveOptions {
        format: f,
        encode: false,
        mmap: MmapMode::On,
        ..Default::default()
    };
    so.binary.chunk_slack = slack;
    so.binary.typed_list_min = 0; // lists stay lists (typed arrays are NDArrays already)
    save(&tmp, &doc, &so)?;

    if let Err(e) = std::fs::rename(&tmp, target) {
        let _ = std::fs::remove_file(&tmp);
        return Err(Error::Io(e));
    }

    let after = std::fs::metadata(target)?.len();
    Ok((before, after))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunks::ChunkedArray;
    use crate::dtype::DType;
    use crate::value::{Buffer, NdArray, Order};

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
    fn yaml_round_trip() {
        // YAML reads and writes as its own text, through the JData annotations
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
    fn yaml_round_trip_compressed() {
        // N-D and complex arrays through the JData annotations with compression,
        // as the C++ test_yaml.cpp save_load_jdata does
        let v = sample();
        for zip in [None, Some("zlib".to_string())] {
            let mut so = SaveOptions {
                format: Format::Yaml,
                ..Default::default()
            };
            if let Some(z) = &zip {
                so.jdata.compression = z.clone();
                so.jdata.compress_min = 0;
            }
            let bytes = save_bytes(&v, &so).unwrap();
            let lo = LoadOptions {
                format: Format::Yaml,
                ..Default::default()
            };
            assert!(
                same_doc(&load_bytes(&bytes, &lo).unwrap(), &v),
                "zip={zip:?}"
            );
        }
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
    fn a_bjdata_file_written_in_pieces_is_the_bytes_save_bytes_gives() {
        // save() writes BJData in pieces, the large payloads borrowed from the
        // arrays; the file must be exactly save_bytes' bytes, with a table,
        // alignment, compression, and a chunk index patched after its chunks
        let dir = std::env::temp_dir().join(format!("jdai-pieces-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut v = Value::object();
        for (k, n) in [("a", 300u64), ("b", 7), ("c", 200)] {
            let mut a = NdArray::make(DType::Double, &[n, n], Order::RowMajor, false).unwrap();
            for (i, x) in a.bytes_mut().chunks_mut(8).enumerate() {
                x.copy_from_slice(&((i % 977) as f64 * 0.5).to_le_bytes());
            }
            v.set(k, Value::nd(a));
        }
        v.set("note", Value::string("between the arrays"));
        let mut col = NdArray::make(DType::Int32, &[400, 300], Order::ColMajor, false).unwrap();
        col.bytes_mut()[0] = 9;
        v.set("col", Value::nd(col));

        let mut cases = Vec::new();
        cases.push(("plain.bjd", SaveOptions::default()));
        cases.push(("table.pmat", SaveOptions::default()));
        let mut al = SaveOptions::default();
        al.binary.align = 64;
        cases.push(("aligned.pmat", al));
        let mut z = SaveOptions::default();
        z.jdata.compression = "zlib".into();
        cases.push(("zlib.pmat", z));
        let mut ch = SaveOptions::default();
        ch.jdata.compression = "zstd".into();
        ch.jdata.chunks = vec![100, 100];
        ch.jdata.chunk_index = true;
        ch.jdata.level = 1;
        cases.push(("chunked.pmat", ch));
        let mut raw = SaveOptions::default();
        raw.jdata.chunks = vec![150, 300]; // uncompressed chunks of 360 KB
        raw.jdata.chunk_index = true;
        cases.push(("rawchunks.bjd", raw));

        for (name, so) in cases {
            let path = dir.join(name);
            let p = path.to_str().unwrap();
            save(p, &v, &so).unwrap();
            let mut sb = so.clone();
            sb.format = Format::Bjdata;
            sb.mmap = if name.ends_with(".pmat") {
                MmapMode::On
            } else {
                MmapMode::Off
            };
            let want = save_bytes(&v, &sb).unwrap();
            assert!(
                std::fs::read(p).unwrap() == want,
                "{name}: the file differs"
            );
            assert!(
                same_doc(&load(p, &LoadOptions::default()).unwrap(), &v),
                "{name}"
            );
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn two_documents_back_to_back_read_as_every_root() {
        // the table sniff parses only the first root; reusing it for the
        // read must not drop the second (load_bytes = the plain parse)
        let mut v = Value::object();
        v.set(
            "a",
            Value::nd(NdArray::make(DType::Double, &[2, 50], Order::RowMajor, false).unwrap()),
        );
        v.set("s", Value::string("x"));
        for f in [Format::Bjdata, Format::Json] {
            let so = SaveOptions {
                format: f,
                ..Default::default()
            };
            let one = save_bytes(&v, &so).unwrap();
            let mut two = one.clone();
            two.extend_from_slice(&one);
            let lo = LoadOptions {
                format: f,
                ..Default::default()
            };
            let mut plain = lo.clone();
            plain.mmap = false; // no table sniff: the reference
            assert!(same_doc(
                &load_bytes(&one, &lo).unwrap(),
                &load_bytes(&one, &plain).unwrap()
            ));
            let got = load_bytes(&two, &lo).unwrap();
            assert!(same_doc(&got, &load_bytes(&two, &plain).unwrap()), "{f:?}");
        }
    }

    #[test]
    fn a_plain_load_owns_its_arrays_and_holds_no_mapping() {
        // the table sniff parses a BJData document with its arrays as views of
        // the mapping, and a plain load reuses that parse: every view must be
        // copied out, so the result holds no mapping (update and save treat a
        // mapped path differently)
        let dir = std::env::temp_dir().join(format!("jdai-owned-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.bjd");
        let p = p.to_str().unwrap();
        let mut v = Value::object();
        let big = NdArray::make(DType::Double, &[1024, 1024], Order::RowMajor, false).unwrap();
        v.set("big", Value::nd(big)); // 8 MiB: the large-buffer path
        v.set(
            "small",
            Value::nd(NdArray::make(DType::Int32, &[3], Order::RowMajor, false).unwrap()),
        );
        v.set(
            "zip",
            Value::nd(NdArray::make(DType::Double, &[10, 10], Order::RowMajor, false).unwrap()),
        );
        let mut so = SaveOptions::default();
        so.jdata.compression = "zstd".into();
        so.jdata.compress_min = 1000; // "zip" is compressed, "small" is not
        save(p, &v, &so).unwrap();

        let back = load(p, &LoadOptions::default()).unwrap();
        assert!(same_doc(&back, &v));
        for k in ["big", "small", "zip"] {
            let a = back.get(k).unwrap().as_ndarray().unwrap();
            assert!(!matches!(a.buf, Buffer::View { .. }), "{k} is a view");
        }
        assert!(
            !jdai_mmap::is_mapped(std::path::Path::new(p)),
            "no mapping left"
        );

        // a keyed read of a plain file selects from the same parse
        let ko = LoadOptions {
            keys: vec!["small".into()],
            ..Default::default()
        };
        let one = load(p, &ko).unwrap();
        assert!(one.get("small").is_some() && one.get("big").is_none());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn payloads_decoded_in_the_input_give_what_copied_ones_do() {
        // noise, so that a payload is large enough to stay in the input
        let n = 64 * 64 * 32usize;
        let mut a = NdArray::make(DType::Single, &[64, 64, 32], Order::RowMajor, false).unwrap();
        let mut x = 1u32;
        for b in a.bytes_mut() {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (x >> 24) as u8 & 0x3f;
        }
        let raw = NdArray::from_buffer(
            DType::UInt8,
            vec![4 * n as u64],
            Order::RowMajor,
            false,
            Buffer::copy_of(a.bytes()),
        );
        let raw = Value::nd(raw.unwrap());
        let one = Value::map(vec![("x".to_string(), Value::nd(a))]);
        let save = |v: &Value, f: Format, table: bool, chunks: &[u64]| {
            let mut o = SaveOptions {
                format: f,
                ..Default::default()
            };
            o.jdata.compression = "lz4".into();
            o.jdata.shuffle = -1;
            o.jdata.chunks = chunks.to_vec();
            if table {
                o.mmap = MmapMode::On;
            }
            save_bytes(v, &o).unwrap()
        };
        let plain = |v: &Value| bjwrite::dump(v, &WriteOptions::default()).unwrap();
        let s = |t: &str| Value::string(t);
        let zip = |data: Value, more: Vec<(String, Value)>| {
            let mut m = vec![
                ("_ArrayType_".to_string(), s("uint8")),
                (
                    "_ArraySize_".to_string(),
                    Value::list(vec![Value::number(DType::Double, 4.0 * n as f64)]),
                ),
                ("_ArrayZipType_".to_string(), s("base64")),
                ("_ArrayZipData_".to_string(), data),
            ];
            m.extend(more);
            Value::map(m)
        };
        let whole = save(&one, Format::Bjdata, false, &[]);
        let docs = [
            whole.clone(),
            save(&one, Format::Bjdata, false, &[40, 40, 32]),
            save(&one, Format::Bjdata, true, &[]),
            save(&one, Format::Ubjson, false, &[]),
            // two documents, and one after an array of arrays
            [&whole[..], &whole[..]].concat(),
            [&b"[[U\x01]]"[..], &whole[..]].concat(),
            // payloads that no annotated array holds
            plain(&Value::map(vec![(
                "_ArrayZipData_".to_string(),
                raw.clone(),
            )])),
            plain(&Value::list(vec![Value::map(vec![
                (
                    "_ArrayZipData_".to_string(),
                    Value::list(vec![raw.clone(), s("a")]),
                ),
                ("b".to_string(), one.clone()),
            ])])),
            // one in a list without _ArrayChunks_, one in an object, a wrong one
            plain(&zip(Value::list(vec![raw.clone()]), vec![])),
            plain(&zip(
                Value::map(vec![("_ArrayZipData_".to_string(), raw.clone())]),
                vec![],
            )),
            plain(&zip(raw.clone(), vec![])),
            plain(&Value::map(vec![(
                "_ByteStream_".to_string(),
                Value::map(vec![("_ArrayZipData_".to_string(), raw.clone())]),
            )])),
            whole[..whole.len() - 9].to_vec(),
        ];
        let (mut read, mut left) = (0, 0);

        for (k, z) in docs.iter().enumerate() {
            let f = if k == 3 {
                Format::Ubjson
            } else {
                Format::Bjdata
            };

            for keys in [vec![], vec!["x".to_string()], vec!["nothing".to_string()]] {
                for decode in [true, false] {
                    let o = LoadOptions {
                        format: f,
                        keys: keys.clone(),
                        decode,
                        ..Default::default()
                    };
                    let mut viewing = o.clone();
                    // (views of an owner that keeps the input: not `load_in_place`)
                    let owner = Arc::new(Owner::owned(z.clone()));
                    viewing.binary.input_owner = Some(Arc::clone(&owner));
                    let (r, want) = (load_bytes(z, &o), load_bytes(owner.bytes(), &viewing));
                    left += usize::from(load_in_place(z, f, &o).is_none());

                    match (r, want) {
                        (Ok(r), Ok(want)) => {
                            read += 1;
                            assert!(!has_view(&r), "{k} {keys:?}");
                            assert!(plain(&r) == plain(&want), "{k} {keys:?}");
                        }
                        (Err(r), Err(want)) => assert_eq!(r.to_string(), want.to_string()),
                        (r, want) => panic!("{k} {keys:?}: {} {}", r.is_ok(), want.is_ok()),
                    }
                }
            }
        }

        assert!(read > 50 && left < docs.len() * 6 / 4 * 3, "{read} {left}");
    }

    #[test]
    fn a_zero_copy_load_views_its_arrays_and_writes_copy() {
        let dir = std::env::temp_dir().join(format!("jdai-zerocopy-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let v = sample();

        // a plain BJData file and one with a table
        let plain = dir.join("a.bjd");
        save(plain.to_str().unwrap(), &v, &SaveOptions::default()).unwrap();
        let mapped = dir.join("a.pmat");
        save(mapped.to_str().unwrap(), &v, &SaveOptions::default()).unwrap();
        let disk = std::fs::read(&plain).unwrap();

        // the arrays come back as views into the mapping, equal to a normal load
        let mut lo = LoadOptions::default();
        lo.binary.zero_copy = true;
        let zc = load_zero_copy(plain.to_str().unwrap(), &lo).unwrap();
        let owned = load(plain.to_str().unwrap(), &LoadOptions::default()).unwrap();
        assert!(same_doc(&zc, &owned));

        let m = zc.get("matrix").unwrap().as_ndarray().unwrap();
        assert!(matches!(m.buf, Buffer::View { .. }), "the matrix is a view");
        assert_eq!(
            m.bytes(),
            owned.get("matrix").unwrap().as_ndarray().unwrap().bytes()
        );

        // a keyed read goes through the table, and the views too
        let ko = LoadOptions {
            keys: vec!["matrix".into()],
            binary: ReadOptions {
                zero_copy: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let k = load_zero_copy(mapped.to_str().unwrap(), &ko).unwrap();
        let kn = load(mapped.to_str().unwrap(), &ko).unwrap();
        assert!(same_doc(&k, &kn));
        assert!(matches!(
            k.get("matrix").unwrap().as_ndarray().unwrap().buf,
            Buffer::View { .. }
        ));

        // writing a view copies the bytes out first: the file and a fresh load
        // are untouched (as C++'s MAP_PRIVATE pages)
        let mut a = zc.get("matrix").unwrap().as_ndarray().unwrap().clone();
        a.bytes_mut()[0] = 0xFF;
        assert_ne!(a.bytes(), m.bytes());
        assert_eq!(std::fs::read(&plain).unwrap(), disk);
        assert!(same_doc(
            &load(plain.to_str().unwrap(), &LoadOptions::default()).unwrap(),
            &owned
        ));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_live_zero_copy_view_survives_a_save_and_refuses_an_update() {
        let dir = std::env::temp_dir().join(format!("jdai-zc-guard-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let v = sample();
        let p = dir.join("g.pmat");
        save(p.to_str().unwrap(), &v, &SaveOptions::default()).unwrap();

        let mut lo = LoadOptions::default();
        lo.binary.zero_copy = true;
        let zc = load_zero_copy(p.to_str().unwrap(), &lo).unwrap();
        assert!(matches!(
            zc.get("matrix").unwrap().as_ndarray().unwrap().buf,
            Buffer::View { .. }
        ));

        // a save while the view is alive replaces the file through a temporary
        // file and a rename: the view keeps the old, still-valid inode (never
        // faulting, never silently changed) and the path gets the new bytes.
        // An update rewrites in place, so it is still refused while the view
        // is alive.
        let w = sample();
        save(p.to_str().unwrap(), &w, &SaveOptions::default()).unwrap();
        let e = update(p.to_str().unwrap(), "matrix", &w, &SaveOptions::default()).unwrap_err();
        assert!(e.to_string().contains("live zero-copy mapping"), "{e}");
        assert!(same_doc(&zc, &v), "the view still shows the old bytes");
        let now = load(p.to_str().unwrap(), &LoadOptions::default()).unwrap();
        assert!(same_doc(&now, &w), "the path holds the new bytes");

        // a plain load copies its arrays: its mapping is gone by the time it
        // returns, so it does not block a later write (a separate file)
        let q = dir.join("h.pmat");
        save(q.to_str().unwrap(), &v, &SaveOptions::default()).unwrap();
        let owned = load(q.to_str().unwrap(), &LoadOptions::default()).unwrap();
        assert!(same_doc(&owned, &v));
        save(q.to_str().unwrap(), &w, &SaveOptions::default()).unwrap();

        // once the view is dropped, the file is writable again
        drop(zc);
        save(p.to_str().unwrap(), &w, &SaveOptions::default()).unwrap();
        let back = load(p.to_str().unwrap(), &LoadOptions::default()).unwrap();
        assert!(same_doc(&back, &w));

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
    fn an_update_of_a_document_with_no_table_is_an_error() {
        // C++ test_mmap.cpp's update_in_place: a file without a JSON-Mmap
        // table cannot be updated — the update throws
        let doc = br#"{"a":1,"b":[2,3]}"#;
        let err = update_bytes(
            doc,
            "$.b[0]",
            &Value::integer(9, DType::Int64),
            &SaveOptions::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("no JSON-Mmap table"));
    }

    #[test]
    fn an_update_of_the_root_path_is_an_error() {
        // the root names no member or item: C++ `update` throws for it
        let doc = br#"{"a":1}"#;
        let bytes = mmapped(doc, true, &[]);
        let err = update_bytes(
            &bytes,
            "$",
            &Value::integer(7, DType::Int64),
            &SaveOptions::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("not a member or a path"));
    }

    #[test]
    fn an_update_moves_what_does_not_fit_and_reads_back() {
        // C++ test_mmap.cpp's update_in_place, in both file formats: a value
        // that fits is written where it was, one that does not moves after the
        // document behind a stub, and reads put it back
        let dir = std::env::temp_dir().join(format!("jdai-update-move-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        for (name, json) in [("u.pmat", false), ("u.jmat", true)] {
            let p = dir.join(name);
            let p = p.to_str().unwrap();
            let v = Value::map(vec![
                ("name".to_string(), Value::string("scan")),
                ("count".to_string(), Value::integer(7, DType::Int64)),
                (
                    "image".to_string(),
                    Value::nd(
                        NdArray::make(DType::Double, &[1000], Order::RowMajor, false).unwrap(),
                    ),
                ),
            ]);
            save(p, &v, &SaveOptions::default()).unwrap();
            let size0 = std::fs::metadata(p).unwrap().len();

            // fits: written where the old value was, the file the same size
            update(p, "name", &Value::string("ok"), &SaveOptions::default()).unwrap();
            assert_eq!(std::fs::metadata(p).unwrap().len(), size0);
            let back = load(p, &LoadOptions::default()).unwrap();
            assert_eq!(back.get("name").unwrap().as_str().unwrap(), "ok");
            let mut ko = LoadOptions {
                keys: vec!["name".to_string()],
                ..Default::default()
            };
            let back = load(p, &ko).unwrap();
            assert_eq!(back.get("name").unwrap().as_str().unwrap(), "ok");

            // too long: appended after the document, the old place refers to it
            let longer = Value::string("x".repeat(300));
            update(p, "name", &longer, &SaveOptions::default()).unwrap();
            assert!(std::fs::metadata(p).unwrap().len() > size0);
            let back = load(p, &LoadOptions::default()).unwrap();
            assert_eq!(back.get("name").unwrap().as_str().unwrap(), "x".repeat(300));
            assert_eq!(back.get("count").unwrap().as_i64().unwrap(), 7);
            assert!(back.get("image").unwrap().is_ndarray());
            let back = load(p, &ko).unwrap();
            assert_eq!(back.get("name").unwrap().as_str().unwrap(), "x".repeat(300));

            // moved again: it fits where it went
            update(p, "name", &Value::string("short"), &SaveOptions::default()).unwrap();
            let back = load(p, &LoadOptions::default()).unwrap();
            assert_eq!(back.get("name").unwrap().as_str().unwrap(), "short");
            update(
                p,
                "count",
                &Value::integer(8, DType::Int64),
                &SaveOptions::default(),
            )
            .unwrap();
            let back = load(p, &ko).unwrap();
            assert_eq!(back.get("name").unwrap().as_str().unwrap(), "short");
            ko.keys = vec!["count".to_string()];
            let back = load(p, &ko).unwrap();
            assert_eq!(back.get("count").unwrap().as_i64().unwrap(), 8);

            // the table's file size follows the moves
            let bytes = std::fs::read(p).unwrap();
            let mut t = MmapTable::default();
            let mut docbase = 0;
            mmap::inline_table(&bytes, json, &mut t, &mut docbase, None, None, &mut None).unwrap();
            assert_eq!(
                t.meta_value("ReferenceFileBytes")
                    .unwrap()
                    .as_u64()
                    .unwrap(),
                bytes.len() as u64
            );

            // a member the table does not list: the file is written again, with it
            update(
                p,
                "added",
                &Value::integer(5, DType::Int64),
                &SaveOptions::default(),
            )
            .unwrap();
            let back = load(p, &LoadOptions::default()).unwrap();
            assert_eq!(back.get("added").unwrap().as_i64().unwrap(), 5);
            assert_eq!(back.get("name").unwrap().as_str().unwrap(), "short");
            assert_eq!(back.get("count").unwrap().as_i64().unwrap(), 8);
            ko.keys = vec!["added".to_string()];
            let back = load(p, &ko).unwrap();
            assert_eq!(back.get("added").unwrap().as_i64().unwrap(), 5);

            // too small for a reference: written again too
            let hundred = Value::string("y".repeat(100));
            update(p, "count", &hundred, &SaveOptions::default()).unwrap();
            let back = load(p, &LoadOptions::default()).unwrap();
            assert_eq!(
                back.get("count").unwrap().as_str().unwrap(),
                "y".repeat(100)
            );
        }

        std::fs::remove_dir_all(&dir).unwrap();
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
    fn update_repack_and_table_errors() {
        let dir = std::env::temp_dir().join(format!("jdai-apierr-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let v = Value::map(vec![("a".to_string(), Value::from(1))]);
        // a table asked for a format that has none
        let mut so = SaveOptions {
            format: Format::MessagePack,
            mmap: MmapMode::On,
            ..Default::default()
        };
        assert!(save_bytes(&v, &so).is_err());
        so.format = Format::Yaml;
        assert!(save_bytes(&v, &so).is_err());
        // update, repack and moved_fraction of a MessagePack file
        let mp = dir.join("x.msgpack");
        let mp = mp.to_str().unwrap();
        save(mp, &v, &SaveOptions::default()).unwrap();
        assert!(update(mp, "a", &Value::from(2), &SaveOptions::default()).is_err());
        assert!(repack(mp, "", 16).is_err());
        assert_eq!(moved_fraction(mp).unwrap(), 0.0);
        // a file with a table: a path not in the document, a target that is no path
        let pm = dir.join("x.pmat");
        let pm = pm.to_str().unwrap();
        save(pm, &v, &SaveOptions::default()).unwrap();
        assert_eq!(moved_fraction(pm).unwrap(), 0.0);
        assert!(update(
            pm,
            "$.nope.deeper",
            &Value::from(2),
            &SaveOptions::default()
        )
        .is_err());
        // (a new top-level key is added as a member)
        update(pm, "nope", &Value::from(2), &SaveOptions::default()).unwrap();
        assert_eq!(
            load(pm, &LoadOptions::default()).unwrap()["nope"]
                .as_i64()
                .unwrap(),
            2
        );
        let (before, after) = repack(pm, "", 16).unwrap();
        assert!(before > 0 && after > 0);
        // a JSON file without a table: no moved values; update_bytes of YAML refused
        let js = dir.join("x.json");
        let js = js.to_str().unwrap();
        save(js, &v, &SaveOptions::default()).unwrap();
        assert_eq!(moved_fraction(js).unwrap(), 0.0);
        assert!(update_bytes(b"a: 1\n", "a", &Value::from(2), &SaveOptions::default()).is_err());
        // the format of short and ambiguous bytes
        assert_eq!(format_of_bytes(b"[]"), Format::Json);
        assert_eq!(format_of_bytes(b"  {}"), Format::Json);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_chunked_array_without_an_index_reads_regions() {
        // tiles without an _ArrayChunkIndex_: open finds _ArrayZipData_ by scanning the
        // record's members (after others, with no-op bytes among them) and a region read
        // skips the tiles before it; every region equals the same part of the whole array
        let dir = std::env::temp_dir().join(format!("jdai-noindex-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiles.pmat");
        let p = p.to_str().unwrap();
        let mut a = NdArray::make(DType::Int32, &[12, 10], Order::RowMajor, false).unwrap();
        for k in 0..120usize {
            a.bytes_mut()[k * 4..k * 4 + 4].copy_from_slice(&(k as i32 * 3 - 7).to_le_bytes());
        }
        for (zip, idx) in [("zlib", false), ("lz4", false), ("zstd", true)] {
            let mut so = SaveOptions::default();
            so.jdata.compression = zip.to_string();
            so.jdata.compress_min = 0;
            so.jdata.chunks = vec![5, 4];
            so.jdata.chunk_index = idx;
            let v = Value::map(vec![
                ("first".to_string(), Value::string("before")),
                ("vol".to_string(), Value::nd(a.clone())),
            ]);
            save(p, &v, &so).unwrap();
            let mut ca = ChunkedArray::default();
            assert!(ca.open(p, "vol", &LoadOptions::default()).unwrap(), "{zip}");
            assert_eq!(ca.indexed(), idx, "{zip}");
            assert_eq!(ca.size(), &[12, 10]);
            for (lo, hi) in [
                ([0u64, 0u64], [12u64, 10u64]),
                ([3, 2], [9, 7]),
                ([11, 9], [12, 10]),
                ([5, 4], [10, 8]),
            ] {
                let r = ca.read(&lo, &hi).unwrap();
                let r = r.as_ndarray().unwrap().to_order(Order::RowMajor);
                let w = (hi[1] - lo[1]) as usize;
                for i in lo[0]..hi[0] {
                    for j in lo[1]..hi[1] {
                        let k = ((i - lo[0]) as usize) * w + (j - lo[1]) as usize;
                        let want = (i * 10 + j) as i32 * 3 - 7;
                        assert_eq!(
                            r.bytes()[k * 4..k * 4 + 4],
                            want.to_le_bytes(),
                            "{zip} {lo:?}..{hi:?}"
                        );
                    }
                }
            }
            // an empty box reads as an empty array; one past the array is an error
            let empty = ca.read(&[2, 2], &[2, 5]).unwrap();
            assert_eq!(empty.as_ndarray().unwrap().dims, vec![0, 3], "{zip}");
            assert!(ca.read(&[0, 0], &[13, 10]).is_err(), "{zip}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn arrays_decoded_into_reused_memory() {
        // C++ `test_api.cpp`'s `buffer_cache`: the old contents of a freed large buffer never
        // show, whichever codec, one payload, blocks or tiles, a tile of one value included
        let dir = std::env::temp_dir().join(format!("jdai-reuse-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.pmat");
        let p = p.to_str().unwrap();
        let n = 1usize << 20;
        let mut a = NdArray::make(DType::Double, &[1024, 1024], Order::RowMajor, false).unwrap();
        for (k, b) in a.bytes_mut().chunks_exact_mut(8).enumerate() {
            let x = if k < n / 2 { 0.0 } else { (k / 7) as f64 };
            b.copy_from_slice(&x.to_le_bytes());
        }

        for method in ["zlib", "gzip", "zstd", "lz4", "lz4hc", "base64"] {
            for (shuffle, chunks) in [
                (0, vec![]),
                (8, vec![]),
                (0, vec![256, 256]),
                (8, vec![512]),
            ] {
                let mut so = SaveOptions::default();
                so.jdata.compression = method.to_string();
                so.jdata.shuffle = shuffle;
                so.jdata.chunk_constants = !chunks.is_empty();
                so.jdata.chunks = chunks.clone();
                save(
                    p,
                    &Value::map(vec![("a".to_string(), Value::nd(a.clone()))]),
                    &so,
                )
                .unwrap();

                for _ in 0..2 {
                    let mut old =
                        NdArray::make(DType::Double, &[n as u64], Order::RowMajor, false).unwrap();
                    old.bytes_mut().fill(0xA5);
                    drop(old);
                    let r = load(p, &LoadOptions::default()).unwrap();
                    let r = r.get("a").unwrap().as_ndarray().unwrap();
                    let same = r.to_order(Order::RowMajor).bytes() == a.bytes();
                    assert!(same, "{method} {shuffle} {chunks:?}");
                }
            }
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_chunk_index_of_4_or_8_bytes() {
        // C++ `test_more.cpp`'s `chunk_index_of_4_or_8_bytes`: offsets are uint32 when all
        // fit, else (or when a chunk's size is not known first) uint64; both are read, and an
        // index that points out of the list is not used
        let dir = std::env::temp_dir().join(format!("jdai-index48-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.pmat");
        let p = p.to_str().unwrap();
        let mut a = NdArray::make(DType::Int32, &[12, 10], Order::RowMajor, false).unwrap();
        let at = |k: usize| if k < 40 { 5 } else { k as i32 * 3 - 7 };
        for k in 0..120usize {
            a.bytes_mut()[k * 4..k * 4 + 4].copy_from_slice(&at(k).to_le_bytes());
        }
        let right = |indexed: bool| {
            let mut ca = ChunkedArray::default();
            assert!(ca.open(p, "vol", &LoadOptions::default()).unwrap());
            assert_eq!(ca.indexed(), indexed);
            let v = ca.read(&[3, 1], &[9, 4]).unwrap();
            let r = v.as_ndarray().unwrap().to_order(Order::RowMajor);
            for k in 0..18usize {
                assert_eq!(r.get(k), f64::from(at((3 + k / 3) * 10 + 1 + k % 3)));
            }
        };
        let name = b"_ArrayChunkIndex_[$";
        let find = |b: &[u8]| {
            b.windows(name.len())
                .position(|w| w == name)
                .map(|k| k + name.len())
                .unwrap()
        };

        for slack in [0usize, 16] {
            let mut so = SaveOptions::default();
            so.jdata.compression = "zlib".to_string();
            so.jdata.compress_min = 0;
            so.jdata.chunks = vec![4, 5];
            so.jdata.chunk_index = true;
            so.jdata.chunk_constants = true;
            so.binary.chunk_slack = slack;
            let doc = Value::map(vec![
                ("vol".to_string(), Value::nd(a.clone())),
                ("after".to_string(), Value::string("text")),
            ]);
            save(p, &doc, &so).unwrap();
            let b4 = std::fs::read(p).unwrap();
            let k = find(&b4);
            assert_eq!(&b4[k..k + 4], b"m#U\x07");
            right(true);

            // the last offset out of the list
            let mut bad = b4.clone();
            bad[k + 4 + 6 * 4..k + 4 + 7 * 4].fill(0xff);
            std::fs::write(p, &bad).unwrap();
            right(false);

            // written again undecoded: a new index for the new places
            std::fs::write(p, &b4).unwrap();
            let lo = LoadOptions {
                decode: false,
                ..LoadOptions::default()
            };
            let raw = load(p, &lo).unwrap();
            let mut ro = SaveOptions {
                encode: false,
                ..SaveOptions::default()
            };
            ro.binary.chunk_slack = 4;
            save(p, &raw, &ro).unwrap();
            right(true);

            // a chunk that is no byte stream, number or null: uint64
            let vol = raw.get("vol").unwrap();
            let members: Vec<(String, Value)> = vol
                .as_object()
                .unwrap()
                .iter()
                .map(|(name, v)| {
                    let name = String::from_utf8(name.as_bytes().to_vec()).unwrap();
                    let v = if name == "_ArrayZipData_" {
                        let mut items = v.as_array().unwrap().to_vec();
                        items[5] = Value::map(vec![("other".to_string(), Value::string("kind"))]);
                        Value::list(items)
                    } else {
                        v.clone()
                    };
                    (name, v)
                })
                .collect();
            save(
                p,
                &Value::map(vec![("vol".to_string(), Value::map(members))]),
                &ro,
            )
            .unwrap();
            let b8 = std::fs::read(p).unwrap();
            let k = find(&b8);
            assert_eq!(&b8[k..k + 4], b"M#U\x07");
            right(true);
            let mut bad = b8;
            bad[k + 4 + 6 * 8..k + 4 + 7 * 8].copy_from_slice(&(1u64 << 40).to_le_bytes());
            std::fs::write(p, &bad).unwrap();
            right(false);
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_chunked_array_reads_regions_and_rewrites_tiles() {
        // a 32x32x16 volume in 16x16x8 tiles, with an index and slack: regions
        // read and tiles rewritten in place (C++ test_more.cpp's
        // chunked_arrays, minus its repack and moved_fraction parts)
        let dir = std::env::temp_dir().join(format!("jdai-tiles-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tiles.pmat");
        let p = p.to_str().unwrap();

        // the volume: smooth in the first half, zeros in the second
        let mut a = NdArray::make(DType::Single, &[32, 32, 16], Order::RowMajor, false).unwrap();
        let half = a.numel() / 2;

        for k in 0..half {
            let v = (0.01 * k as f64).sin() as f32;
            a.bytes_mut()[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }

        let mut so = SaveOptions::default();
        so.jdata.compression = "zlib".to_string();
        so.jdata.compress_min = 0;
        so.jdata.chunks = vec![16, 16, 8];
        so.jdata.chunk_index = true;
        so.binary.chunk_slack = 4;

        let v = Value::map(vec![
            ("vol".to_string(), Value::nd(a.clone())),
            ("note".to_string(), Value::string("tiles")),
        ]);
        save(p, &v, &so).unwrap();

        // not an array in tiles: open says false, read and write throw
        let mut none = ChunkedArray::default();
        assert!(!none.indexed());
        assert!(none.read(&[0, 0, 0], &[1, 1, 1]).is_err());
        assert!(none.write_tiles(&[0, 0, 0], &a, &so.jdata).is_err());
        assert!(!none.open(p, "note", &LoadOptions::default()).unwrap());
        assert!(!none.open(p, "missing", &LoadOptions::default()).unwrap());

        let mut ca = ChunkedArray::default();
        assert!(ca.open(p, "vol", &LoadOptions::default()).unwrap());
        assert_eq!(ca.size(), &[32, 32, 16]);
        assert!(ca.indexed());
        let eo = ca.layout();
        assert_eq!(eo.compression, "zlib");
        assert_eq!(eo.chunks, vec![16, 16, 8]);
        assert!(eo.chunk_index);

        // the smallest box of whole tiles holding [3, 20, 9)..[5, 21, 10)
        let (blo, bhi) = ca.tile_box(&[3, 20, 9], &[5, 21, 10]);
        assert_eq!(blo, vec![0, 16, 8]);
        assert_eq!(bhi, vec![16, 32, 16]);
        let boxv = ca.read(&blo, &bhi).unwrap();
        assert!(boxv.is_ndarray());
        assert_eq!(boxv.as_ndarray().unwrap().dims, vec![16, 16, 8]);

        // the box's first element is the volume's element (0, 16, 8): 264
        let at = 264 * 4;
        let want = (0.01 * 264.0f64).sin() as f32;
        assert_eq!(boxv.as_ndarray().unwrap().bytes()[..4], want.to_le_bytes());

        // a tile of one value (a constant chunk) and a smooth one: both fit
        // their slots
        let mut nb = boxv.as_ndarray().unwrap().to_order(Order::RowMajor);

        for chunk in nb.bytes_mut().chunks_exact_mut(4) {
            chunk.copy_from_slice(&2.5f32.to_le_bytes());
        }

        let mut ec = eo.clone();
        ec.chunk_constants = true;
        let (ok, written) = ca.write_tiles(&blo, &nb, &ec).unwrap();
        assert!(ok);
        assert_eq!(written, 1);

        let mut again = ChunkedArray::default();
        assert!(again.open(p, "vol", &LoadOptions::default()).unwrap());
        let back = again.read(&blo, &bhi).unwrap();
        assert_eq!(
            back.as_ndarray().unwrap().bytes()[400..404],
            2.5f32.to_le_bytes()
        );
        let all = load(p, &LoadOptions::default()).unwrap();
        let vol = all.get("vol").unwrap();
        assert_eq!(
            vol.as_ndarray().unwrap().bytes()[at..at + 4],
            2.5f32.to_le_bytes()
        );

        // the same values again: nothing to write
        let (ok, written) = again.write_tiles(&blo, &nb, &ec).unwrap();
        assert!(ok);
        assert_eq!(written, 0);

        // noise does not fit the slot of a tile of zeros: the chunk moves after
        // the document as a replacement record, its slot holding a stub, and
        // reads back as written
        let mut third = ChunkedArray::default();
        assert!(third.open(p, "vol", &LoadOptions::default()).unwrap());
        let mut noise = nb.clone();
        let mut s = 12345u32;

        for chunk in noise.bytes_mut().chunks_exact_mut(4) {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            chunk.copy_from_slice(&((s as f32) * 1e-9f32).to_le_bytes());
        }

        let b2lo = [16, 0, 0];
        let (ok, written) = third.write_tiles(&b2lo, &noise, &eo).unwrap();
        assert!(ok);
        assert_eq!(written, 1);
        let all = load(p, &LoadOptions::default()).unwrap();
        let at2 = 8192 * 4; // the volume's element (16, 0, 0)
        assert_eq!(
            all.get("vol").unwrap().as_ndarray().unwrap().bytes()[at2..at2 + 4],
            noise.bytes()[..4]
        );

        let mut moved = ChunkedArray::default();
        assert!(moved.open(p, "vol", &LoadOptions::default()).unwrap());
        let back = moved.read(&b2lo, &[32, 16, 8]).unwrap();
        assert_eq!(
            back.as_ndarray().unwrap().bytes()[20..24],
            noise.bytes()[20..24]
        );

        // rewritten: in its record, which has room to grow
        let mut noise1 = noise.clone();
        noise1.bytes_mut()[..4].copy_from_slice(&1.0f32.to_le_bytes());
        let (ok, written) = moved.write_tiles(&b2lo, &noise1, &eo).unwrap();
        assert!(ok);
        assert_eq!(written, 1);
        let all = load(p, &LoadOptions::default()).unwrap();
        assert_eq!(
            all.get("vol").unwrap().as_ndarray().unwrap().bytes()[at2..at2 + 4],
            1.0f32.to_le_bytes()
        );

        // a box that is not made of whole tiles
        let mut fourth = ChunkedArray::default();
        assert!(fourth.open(p, "vol", &LoadOptions::default()).unwrap());
        let odd = NdArray::make(DType::Single, &[8, 16, 8], Order::RowMajor, false).unwrap();
        assert!(fourth.write_tiles(&[0, 0, 0], &odd, &eo).is_err());

        // tiles of one value saved as constant chunks, with no slack: their
        // slots hold just a number, too small for a stub
        let cpath = dir.join("tiles_const.pmat");
        let cpath = cpath.to_str().unwrap();
        let mut sc = so.clone();
        sc.jdata.chunk_constants = true;
        sc.binary.chunk_slack = 0;

        let cdoc = Value::map(vec![
            ("vol".to_string(), Value::nd(a.clone())),
            ("note".to_string(), Value::string("tiles")),
        ]);
        save(cpath, &cdoc, &sc).unwrap();
        let mut cc = ChunkedArray::default();
        assert!(cc.open(cpath, "vol", &LoadOptions::default()).unwrap());
        let (ok, written) = cc.write_tiles(&b2lo, &noise, &eo).unwrap();
        assert!(!ok);
        assert_eq!(written, 0);
        let all = load(cpath, &LoadOptions::default()).unwrap();
        assert_eq!(
            all.get("vol").unwrap().as_ndarray().unwrap().bytes()[at2..at2 + 4],
            0.0f32.to_le_bytes() // nothing written
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_update_of_a_tiled_array_rewrites_its_tiles() {
        // C++ `update`'s tile path: an array given for a member stored in
        // tiles, with its shape and layout unchanged, is rewritten tile by
        // tile in place; a different shape falls back to the whole rewrite
        let dir = std::env::temp_dir().join(format!("jdai-tiles-update-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("vol.pmat");
        let p = p.to_str().unwrap();

        let mut a = NdArray::make(DType::Single, &[32, 32, 16], Order::RowMajor, false).unwrap();

        for (k, chunk) in a.bytes_mut().chunks_exact_mut(4).enumerate() {
            chunk.copy_from_slice(&((k % 97) as f32).to_le_bytes());
        }

        let mut so = SaveOptions::default();
        so.jdata.compression = "zlib".to_string();
        so.jdata.compress_min = 0;
        so.jdata.chunks = vec![16, 16, 8];
        so.jdata.chunk_index = true;
        so.binary.chunk_slack = 4;

        let v = Value::map(vec![
            ("vol".to_string(), Value::nd(a.clone())),
            ("note".to_string(), Value::string("tiles")),
        ]);
        save(p, &v, &so).unwrap();

        // new values for the same member, same layout: the tiles are rewritten
        let mut b = a.clone();

        for chunk in b.bytes_mut().chunks_exact_mut(4) {
            chunk.copy_from_slice(&7.0f32.to_le_bytes());
        }

        update(p, "vol", &Value::nd(b), &so).unwrap();
        let back = load(p, &LoadOptions::default()).unwrap();
        assert_eq!(
            back.get("vol").unwrap().as_ndarray().unwrap().bytes()[..4],
            7.0f32.to_le_bytes()
        );
        assert_eq!(back.get("note").unwrap().as_str().unwrap(), "tiles");

        // a different shape: not the tile path — the member is rewritten whole
        // (with the layout options that fit it)
        let c = NdArray::make(DType::Single, &[8, 8], Order::RowMajor, false).unwrap();
        let mut po = SaveOptions::default();
        po.jdata.compression = "zlib".to_string();
        update(p, "vol", &Value::nd(c), &po).unwrap();
        let back = load(p, &LoadOptions::default()).unwrap();
        assert_eq!(
            back.get("vol").unwrap().as_ndarray().unwrap().dims,
            vec![8, 8]
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_moved_values_come_back_and_a_repack_compacts() {
        // C++ test_more.cpp's moved_values: members that outgrow their place
        // move after the document; reads and repack put them back
        let dir = std::env::temp_dir().join(format!("jdai-moved-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        for (name, format) in [("moved.pmat", Format::Bjdata), ("moved.jmat", Format::Json)] {
            let p = dir.join(name);
            let p = p.to_str().unwrap();

            // the old values leave room for a stub ({"_DataReplace_": "$k"}):
            // the new ones move
            let doc = Value::map(vec![
                ("a".to_string(), Value::string("a".repeat(40))),
                ("q\"uote".to_string(), Value::string("b".repeat(40))), // a name JSON escapes
                (
                    "b".to_string(),
                    Value::list(vec![Value::string("c".repeat(40)), Value::string("x")]),
                ),
                ("n".to_string(), Value::integer(3, DType::Int64)),
            ]);
            save(
                p,
                &doc,
                &SaveOptions {
                    format,
                    ..Default::default()
                },
            )
            .unwrap();

            let big = Value::map(vec![
                ("x".to_string(), Value::string("x".repeat(500))),
                (
                    "list".to_string(),
                    Value::list(vec![
                        Value::string("l0"),
                        Value::string("l1"),
                        Value::string("l2"),
                    ]),
                ),
            ]);
            update(p, "a", &big, &SaveOptions::default()).unwrap();
            update(
                p,
                "q\"uote",
                &Value::string("q".repeat(300)),
                &SaveOptions::default(),
            )
            .unwrap();
            update(
                p,
                "b",
                &Value::list(vec![
                    Value::map(vec![("deep".to_string(), Value::string("d".repeat(200)))]),
                    Value::string("seven"),
                ]),
                &SaveOptions::default(),
            )
            .unwrap();
            assert!(moved_fraction(p).unwrap() > 0.0);

            let all = load(
                p,
                &LoadOptions {
                    format,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(all.get("a").unwrap(), &big);
            assert_eq!(all.get("q\"uote").unwrap().as_str().unwrap().len(), 300);
            assert_eq!(
                all.get("b").unwrap().as_array().unwrap()[1]
                    .as_str()
                    .unwrap(),
                "seven"
            );
            assert_eq!(all.get("n").unwrap().as_i64().unwrap(), 3);

            let mut k = LoadOptions {
                format,
                keys: vec!["a".to_string(), "q\"uote".to_string(), "n".to_string()],
                ..Default::default()
            };
            let some = load(p, &k).unwrap();
            assert_eq!(some.as_object().unwrap().len(), 3);
            assert_eq!(some.get("a").unwrap(), &big);
            assert_eq!(some.get("n").unwrap().as_i64().unwrap(), 3);
            k.keys = vec!["$.a.list[2]".to_string(), "$.b[0].deep".to_string()];
            let deep = load(p, &k).unwrap();
            assert_eq!(deep.as_object().unwrap().len(), 2);
            assert_eq!(deep.get("$.a.list[2]").unwrap().as_str().unwrap(), "l2");
            assert_eq!(
                deep.get("$.b[0].deep").unwrap().as_str().unwrap().len(),
                200
            );
            k.keys = vec!["missing".to_string()];
            assert!(load(p, &k).unwrap().as_object().unwrap().is_empty());

            // a member that fits in place again, then a repack
            update(
                p,
                "n",
                &Value::integer(4, DType::Int64),
                &SaveOptions::default(),
            )
            .unwrap();
            let back = load(
                p,
                &LoadOptions {
                    format,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(back.get("n").unwrap().as_i64().unwrap(), 4);
            let (first, second) = repack(p, "", 16).unwrap();
            assert!(second < first);
            assert_eq!(moved_fraction(p).unwrap(), 0.0);
            let back = load(
                p,
                &LoadOptions {
                    format,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(back.get("a").unwrap(), &big);
        }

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
            mmap::inline_table(&bytes, json, &mut t, &mut docbase, None, None, &mut None).is_ok()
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
            assert!(
                mmap::inline_table(&bytes, json, &mut t, &mut docbase, None, None, &mut None)
                    .is_ok()
            );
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

    #[test]
    fn nan_and_infinity_text_is_json() {
        for t in [
            &b"[NaN, 1]"[..],
            b"[Infinity]",
            b"[[NaN]]",
            b"NaN",
            b"{\"a\":NaN}",
            b"[NaN]",
        ] {
            assert_eq!(
                format_of_bytes(t),
                Format::Json,
                "{}",
                String::from_utf8_lossy(t)
            );
        }
        // BJData that starts with the no-op marker and int16 marker stays BJData
        assert_eq!(format_of_bytes(b"[NU\x01]"), Format::Bjdata);
        assert_eq!(format_of_bytes(b"[I\x01\x00]"), Format::Bjdata);
    }
}
