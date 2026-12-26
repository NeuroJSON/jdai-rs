// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! JSON-Mmap tables (<https://neurojson.org/jsonmmap/draft1>, version 0.5): byte
//! locators of the values in a JSON or BJData document, for reading and
//! updating one value in place. Port of `mmap.cpp`.
//!
//! A table is an array of `[name, value]` records: metadata
//! (`["MmapVersion","0.5"]`, `["ReferenceFileBytes",N]`, ...) and locators
//! `[path, [start, length, before, after]]`:
//!
//! - `path`: `$` the document, `$k` the root `k` after it, `.key` or `['key']`
//!   a member, `[i]` an item
//! - `start`: the 1-based position of the value's first significant byte,
//!   counted from the byte after the table (an inline table) or from the start
//!   of the data (a standalone table)
//! - `length`: bytes from the first to the last significant byte
//! - `before`, `after`: the insignificant bytes around it (white space in JSON,
//!   the no-op `N` in BJData), room an in-place update may use
//!
//! This module also holds the table bytes themselves: [`table_bytes`] writes a
//! table with fixed-width numbers (so its size does not depend on the values
//! it holds, and an update can rewrite it in place), [`fast_table`] reads one
//! straight into an [`MmapTable`] without building a [`Value`], and
//! [`inline_table`] finds the table at the start of a mapped document.

use crate::bjdata;
use crate::bjwrite;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::json;
use std::sync::Arc;

use crate::value::{Key, Owner, Value};

/// One locator of a [`MmapTable`]: the bytes of one value of a document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MmapEntry {
    /// The path of the value (`$`, `$k`, `.key`, `['key']`, `[i]`). The bytes,
    /// not text: a member whose name is not UTF-8 keeps its name bytes in the
    /// path, as C++'s `std::string` does.
    pub path: Key,
    /// The 1-based position of the value's first significant byte.
    pub start: u64,
    /// The bytes from the first to the last significant byte.
    pub length: u64,
    /// The insignificant bytes before it.
    pub before: u64,
    /// The insignificant bytes after it.
    pub after: u64,
    /// How many locator numbers the table holds (2 to 4).
    pub fields: usize,
}

impl Default for MmapEntry {
    fn default() -> MmapEntry {
        MmapEntry {
            path: Key::from(""),
            start: 0,
            length: 0,
            before: 0,
            after: 0,
            fields: 2,
        }
    }
}

/// A JSON-Mmap table: the metadata records and the locators of a document.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MmapTable {
    /// The records whose name is not a path (metadata).
    pub meta: Vec<(String, Value)>,
    /// The locators, in the order the table holds them.
    pub entries: Vec<MmapEntry>,
}

impl MmapTable {
    /// The locator of a path, or `None` when the table has none.
    pub fn find(&self, path: &str) -> Option<&MmapEntry> {
        self.entries.iter().find(|e| e.path == path)
    }

    /// The locator of a path, mutably.
    pub fn find_mut(&mut self, path: &str) -> Option<&mut MmapEntry> {
        self.entries.iter_mut().find(|e| e.path == path)
    }

    /// A metadata value, or `None` when the table has none.
    pub fn meta_value(&self, name: &str) -> Option<&Value> {
        self.meta.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    /// The table as a value: `[[name, value], ..., [path, [start, length, ...]], ...]`.
    pub fn to_value(&self) -> Value {
        let mut t = Vec::with_capacity(self.meta.len() + self.entries.len());

        for (name, v) in &self.meta {
            t.push(Value::list(vec![Value::string(name.clone()), v.clone()]));
        }

        for e in &self.entries {
            let f = [e.start, e.length, e.before, e.after];
            let mut loc = Vec::with_capacity(e.fields.min(4));

            for &x in f.iter().take(e.fields.min(4)) {
                loc.push(Value::uinteger(x, DType::UInt64));
            }

            t.push(Value::list(vec![
                Value::string_bytes(e.path.as_bytes()),
                Value::list(loc),
            ]));
        }

        Value::list(t)
    }

    /// Read a table from a value; `None` when `v` is not one (an array of
    /// `[string, value]` records with at least one path or an `MmapVersion`).
    pub fn from_value(v: &Value) -> Option<MmapTable> {
        let items = v.as_array().ok()?;

        if items.is_empty() {
            return None;
        }

        let mut t = MmapTable::default();
        let mut table = false;

        for rec in items {
            let r = rec.as_array().ok()?;

            if r.len() < 2 || !r[0].is_string() {
                return None;
            }

            let name = r[0].as_str().ok()?;

            if name.starts_with('$') {
                let mut f = Vec::new();
                locator_numbers(&r[1], &mut f)?;

                let mut e = MmapEntry {
                    path: Key::from(name),
                    fields: f.len().min(4),
                    ..Default::default()
                };
                e.start = f.first().copied().unwrap_or(0);
                e.length = f.get(1).copied().unwrap_or(0);
                e.before = f.get(2).copied().unwrap_or(0);
                e.after = f.get(3).copied().unwrap_or(0);
                t.entries.push(e);
                table = true;
            } else {
                table |= name == "MmapVersion";
                t.meta.push((name.to_string(), r[1].clone()));
            }
        }

        if table {
            Some(t)
        } else {
            None
        }
    }
}

/// The numbers of a locator: a list of numbers, or a numeric N-D array.
fn locator_numbers(v: &Value, out: &mut Vec<u64>) -> Option<()> {
    out.clear();

    if let Ok(a) = v.as_ndarray() {
        if a.complex || !(a.dtype.is_integer() || a.dtype.is_float()) {
            return None;
        }

        for k in 0..a.numel() {
            let d = a.get(k);

            if d.is_nan() || d < 0.0 {
                return None;
            }

            out.push(d as u64);
        }

        return Some(());
    }

    let items = v.as_array().ok()?;

    for x in items {
        if !x.is_number() {
            return None;
        }

        let d = x.as_double().ok()?;

        if d.is_nan() || d < 0.0 {
            return None;
        }

        out.push(if x.dtype().is_integer() {
            x.as_u64().ok()?
        } else {
            d as u64
        });
    }

    Some(())
}

/// The path of a member: `base.key`, or `base['key']` when the key holds
/// `.`, `[`, `]`, `'` or `\`, or is empty (a `'` or `\` in it escaped by a
/// backslash).
pub fn mmap_member(base: &str, key: &str) -> String {
    // a UTF-8 base and key quote to a UTF-8 path
    String::from_utf8(mmap_member_bytes(base.as_bytes(), key.as_bytes()))
        .expect("a UTF-8 base and key build a UTF-8 path")
}

/// [`mmap_member`] over bytes: the key's bytes go into the path as they are, so
/// a member whose name is not UTF-8 keeps its name bytes in the locator path,
/// as C++'s `std::string` path does.
pub fn mmap_member_bytes(base: &[u8], key: &[u8]) -> Vec<u8> {
    let simple = !key.is_empty()
        && !key
            .iter()
            .any(|&c| matches!(c, b'.' | b'[' | b']' | b'\'' | b'\\'));

    if simple {
        let mut out = Vec::with_capacity(base.len() + key.len() + 1);
        out.extend_from_slice(base);
        out.push(b'.');
        out.extend_from_slice(key);
        return out;
    }

    let mut out = Vec::with_capacity(base.len() + key.len() + 4);
    out.extend_from_slice(base);
    out.extend_from_slice(b"['");

    for &c in key {
        if c == b'\'' || c == b'\\' {
            out.push(b'\\');
        }

        out.push(c);
    }

    out.extend_from_slice(b"']");
    out
}

/// The path of an array item: `base[i]`.
pub fn mmap_item(base: &str, i: u64) -> String {
    format!("{base}[{i}]")
}

/// One step of a path: a member name, or an item index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MmapStep {
    /// Whether the step is an item index rather than a member name.
    pub index: bool,
    /// The member name (when [`MmapStep::index`] is false).
    pub name: String,
    /// The item index (when [`MmapStep::index`] is true).
    pub i: u64,
}

/// The steps of a path (`$`, `$0` or `$k` first; then `.name`, `['name']`,
/// `[i]`), with the root number (`0` for `$` and `$0`); `None` when it is not a
/// path.
pub fn mmap_steps(path: &str) -> Option<(u64, Vec<MmapStep>)> {
    let b = path.as_bytes();

    if b.is_empty() || b[0] != b'$' {
        return None;
    }

    let mut k = 1;
    let mut r: u64 = 0;

    while k < b.len() && b[k].is_ascii_digit() {
        // a number past u64 is not a valid path (a corrupt index), not a wrap
        r = r.checked_mul(10)?.checked_add((b[k] - b'0') as u64)?;
        k += 1;
    }

    let mut steps = Vec::new();

    while k < b.len() {
        let mut s = MmapStep {
            index: false,
            name: String::new(),
            i: 0,
        };

        if b[k] == b'.' {
            // up to the next '.' or '['
            let mut e = k + 1;

            while e < b.len() && b[e] != b'.' && b[e] != b'[' {
                e += 1;
            }

            s.name = path[k + 1..e].to_string();
            k = e;
        } else if b[k] == b'[' && k + 1 < b.len() && b[k + 1] == b'\'' {
            k += 2;

            while k < b.len() && b[k] != b'\'' {
                if b[k] == b'\\' && k + 1 < b.len() {
                    k += 1;
                }

                // the byte is part of a (possibly multi-byte) UTF-8 character
                let c = path[k..].chars().next()?;
                s.name.push(c);
                k += c.len_utf8();
            }

            if k + 1 >= b.len() || b[k + 1] != b']' {
                return None;
            }

            k += 2;
        } else if b[k] == b'[' {
            let e = path[k..].find(']')? + k;

            if e == k + 1 {
                return None;
            }

            s.index = true;

            for &c in &b[k + 1..e] {
                if !c.is_ascii_digit() {
                    return None;
                }

                s.i = s.i.checked_mul(10)?.checked_add((c - b'0') as u64)?;
            }

            k = e + 1;
        } else {
            return None;
        }

        steps.push(s);
    }

    Some((r, steps))
}

/// Payloads of top-level annotated arrays at least this large get their own
/// locator (C++ `mmapi::kPayloadLocatorMin`).
pub const PAYLOAD_LOCATOR_MIN: u64 = 4096;

/// Whether a member name is a payload key worth a locator (C++
/// `mmapi::payload_key`).
pub fn payload_key(k: &str) -> bool {
    payload_key_bytes(k.as_bytes())
}

/// [`payload_key`] over bytes: the two payload key names are ASCII, so a member
/// name that is not UTF-8 is never one.
pub fn payload_key_bytes(k: &[u8]) -> bool {
    k == b"_ArrayZipData_" || k == b"_ArrayData_"
}

/// The table's bytes, every locator number (and integer metadata) of fixed
/// width: BJData int64 `L`, or JSON numbers padded with spaces to 20
/// characters; one record per line in JSON. C++ `mmapi::table_bytes`.
///
/// # Errors
///
/// [`Error::Malformed`] when a metadata value of the table is neither an
/// integer nor a string.
pub fn table_bytes(t: &MmapTable, j: bool) -> Result<Vec<u8>> {
    let mut out: Vec<u8> = Vec::new();
    out.push(b'[');

    if j {
        out.push(b'\n');
    }

    let mut first = true;

    for (name, v) in &t.meta {
        if !first && j {
            out.extend_from_slice(b",\n");
        }

        first = false;
        let fixed = v.is_integer();

        if j {
            out.push(b'[');
            out.extend_from_slice(json::quote(name).as_bytes());
            out.push(b',');

            if fixed {
                js_number(&mut out, v.as_u64()?);
            } else {
                out.extend_from_slice(
                    json::dump(v, &json::JsonWriteOptions::default())?.as_bytes(),
                );
            }

            out.push(b']');
        } else {
            out.push(b'[');
            bj_string(&mut out, name.as_bytes());

            if fixed {
                bj_int64(&mut out, v.as_u64()?);
            } else {
                let b = bjwrite::dump(v, &bjwrite::WriteOptions::default())?;
                out.extend_from_slice(&b);
            }

            out.push(b']');
        }
    }

    for e in &t.entries {
        if !first && j {
            out.extend_from_slice(b",\n");
        }

        first = false;
        let f = [e.start, e.length, e.before, e.after];

        if j {
            out.push(b'[');
            out.extend_from_slice(&json::quote_bytes(e.path.as_bytes()));
            out.extend_from_slice(b",[");

            for (k, &x) in f.iter().enumerate() {
                if k != 0 {
                    out.push(b',');
                }

                js_number(&mut out, x);
            }

            out.extend_from_slice(b"]]");
        } else {
            out.push(b'[');
            bj_string(&mut out, e.path.as_bytes());
            out.push(b'[');

            for &x in f.iter() {
                bj_int64(&mut out, x);
            }

            out.extend_from_slice(b"]]");
        }
    }

    if j {
        out.push(b'\n');
    }

    out.push(b']');
    Ok(out)
}

/// The table bytes before a BJData document of `docsize` bytes with these
/// locators (as [`crate::api::save`] writes it: `$` first, ReferenceFileBytes
/// the file's size). C++ `mmapi::table_for_document`.
///
/// # Errors
///
/// [`Error::Malformed`] when the table changed size when padded for `align`.
pub fn table_for_document(loc: &MmapTable, docsize: u64, align: usize) -> Result<Vec<u8>> {
    if align < 2 {
        return table_for(loc, docsize, false, 0, 0);
    }

    // the table, then no-op bytes up to a multiple of align, so that the
    // document's aligned payloads stay aligned in the file; the locators count
    // from the end of the table, so they move by the padding (the table's
    // numbers have fixed widths: its size stays the same)
    let n = table_for(loc, docsize, false, 0, 0)?.len();
    let pad = (align - n % align) % align;
    let mut t = table_for(loc, docsize, false, pad as u64, pad as u64)?;

    if t.len() != n {
        return Err(Error::bad(
            "bjdata: the JSON-Mmap table changed size when padded",
        ));
    }

    t.resize(t.len() + pad, b'N');
    Ok(t)
}

/// The table of a document of `docsize` bytes laid out with locators `loc`:
/// the whole file's size (table, separators extra, document) in
/// ReferenceFileBytes. C++ `api.cpp`'s `table_for`.
///
/// # Errors
///
/// As [`table_bytes`].
pub fn table_for(
    loc: &MmapTable,
    docsize: u64,
    j: bool,
    extra: u64,
    shift: u64,
) -> Result<Vec<u8>> {
    let mut t = MmapTable::default();
    t.meta
        .push(("MmapVersion".to_string(), Value::string("0.5")));
    t.meta.push((
        "ReferenceFileBytes".to_string(),
        Value::uinteger(0, DType::UInt64),
    ));
    t.entries = loc.entries.clone();

    // the document's own locator first (the writers record it last)
    if let Some(k) = t
        .entries
        .iter()
        .position(|e| e.path == "$")
        .filter(|&k| k > 0)
    {
        let e = t.entries.remove(k);
        t.entries.insert(0, e);
    }

    for e in t.entries.iter_mut() {
        e.start += shift;
        e.fields = 4;
    }

    // fixed-width numbers: the size does not depend on the value
    let probe = table_bytes(&t, j)?;
    t.meta[1].1 = Value::uinteger(probe.len() as u64 + extra + docsize, DType::UInt64);
    table_bytes(&t, j)
}

/// A BJData int64 (`L`, little-endian) of `v`.
fn bj_int64(out: &mut Vec<u8>, v: u64) {
    out.push(b'L');
    out.extend_from_slice(&v.to_le_bytes());
}

/// A BJData string.
fn bj_string(out: &mut Vec<u8>, s: &[u8]) {
    // a string always encodes; the bytes are ASCII, UTF-8, or a member name
    // that is not UTF-8, which stays as it is (C++'s `std::string` output)
    let b = bjwrite::dump(&Value::string_bytes(s), &bjwrite::WriteOptions::default())
        .unwrap_or_default();
    out.extend_from_slice(&b);
}

/// The digits of the largest uint64.
const JSON_WIDTH: usize = 20;

/// A JSON integer, padded with spaces to [`JSON_WIDTH`] characters.
fn js_number(out: &mut Vec<u8>, v: u64) {
    let d = v.to_string();
    out.extend_from_slice(d.as_bytes());

    for _ in d.len().min(JSON_WIDTH)..JSON_WIDTH {
        out.push(b' ');
    }
}

/// The reader of [`fast_table`]: every step false on anything unexpected.
struct TableScan<'a> {
    p: &'a [u8],
    n: usize,
    at: usize,
    json: bool,
}

impl<'a> TableScan<'a> {
    fn skip(&mut self) {
        if self.json {
            while self.at < self.n && matches!(self.p[self.at], b' ' | b'\n' | b'\r' | b'\t') {
                self.at += 1;
            }
        } else {
            while self.at < self.n && self.p[self.at] == b'N' {
                self.at += 1;
            }
        }
    }

    fn lit(&mut self, c: u8) -> bool {
        self.skip();

        if self.at < self.n && self.p[self.at] == c {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn peek(&mut self, c: u8) -> bool {
        self.skip();
        self.at < self.n && self.p[self.at] == c
    }

    /// A BJData integer of marker `m` (little-endian).
    fn bj_int(&mut self, m: u8, v: &mut i64, neg: &mut bool) -> bool {
        const SIZES: [usize; 8] = [1, 1, 2, 2, 4, 4, 8, 8];
        const MARKS: [u8; 8] = *b"iUIulmLM";
        let mut k = 0;

        while k < 8 && MARKS[k] != m {
            k += 1;
        }

        if k == 8 || self.at + SIZES[k] > self.n {
            return false;
        }

        let mut u: u64 = 0;

        for b in 0..SIZES[k] {
            u |= (self.p[self.at + b] as u64) << (8 * b);
        }

        self.at += SIZES[k];
        let is_signed = k % 2 == 0;
        let bits = 8 * SIZES[k];

        if is_signed && bits < 64 && (u >> (bits - 1)) & 1 == 1 {
            *v = (u | !0u64 << bits) as i64;
        } else {
            *v = u as i64;
        }

        *neg = is_signed && *v < 0;
        true
    }

    fn uint(&mut self, out: &mut u64) -> bool {
        self.skip();

        if self.at >= self.n {
            return false;
        }

        if self.json {
            let a = self.at;
            let mut v: u64 = 0;

            while self.at < self.n && self.p[self.at].is_ascii_digit() && self.at - a < JSON_WIDTH {
                // twenty digits can pass u64: such a number is not an offset
                match v
                    .checked_mul(10)
                    .and_then(|x| x.checked_add((self.p[self.at] - b'0') as u64))
                {
                    Some(x) => v = x,
                    None => return false,
                }
                self.at += 1;
            }

            if self.at == a
                || (self.at < self.n
                    && (matches!(self.p[self.at], b'.' | b'e' | b'E')
                        || self.p[self.at].is_ascii_digit()))
            {
                return false;
            }

            *out = v;
            return true;
        }

        let mut v: i64 = 0;
        let mut neg = false;

        if self.at >= self.n {
            return false;
        }

        let m = self.p[self.at];
        self.at += 1;

        if !self.bj_int(m, &mut v, &mut neg) || neg {
            return false;
        }

        *out = v as u64;
        true
    }

    fn str(&mut self, s: &mut String) -> bool {
        let mut q = String::new();

        if !self.view(&mut q) {
            return false;
        }

        *s = q;
        true
    }

    /// A string where it lies in the input (no copy).
    fn view(&mut self, q: &mut String) -> bool {
        self.skip();

        if self.at >= self.n {
            return false;
        }

        if self.json {
            if self.p[self.at] != b'"' {
                return false;
            }

            self.at += 1; // past the opening quote
            let a = self.at;

            while self.at < self.n && self.p[self.at] != b'"' {
                if self.p[self.at] == b'\\' || self.p[self.at] < 0x20 {
                    return false; // escapes: the general parser
                }

                self.at += 1;
            }

            if self.at >= self.n {
                return false;
            }

            *q = String::from_utf8_lossy(&self.p[a..self.at]).into_owned();
            self.at += 1;
            return true;
        }

        if self.p[self.at] == b'C' && self.at + 1 < self.n {
            // a one-character string ("$")
            *q = String::from_utf8_lossy(&self.p[self.at + 1..self.at + 2]).into_owned();
            self.at += 2;
            return true;
        }

        if self.p[self.at] != b'S' {
            return false;
        }

        self.at += 1;

        if self.at >= self.n {
            return false;
        }

        let m = self.p[self.at];
        self.at += 1;
        let mut l64: i64 = 0;
        let mut neg = false;

        if !self.bj_int(m, &mut l64, &mut neg) || neg || l64 as u64 > (self.n - self.at) as u64 {
            return false;
        }

        *q = String::from_utf8_lossy(&self.p[self.at..self.at + l64 as usize]).into_owned();
        self.at += l64 as usize;
        true
    }
}

/// Whether a locator path is wanted: `$`, one of `want`, or a path holding one.
fn wanted(q: &str, want: &[String]) -> bool {
    if q == "$" {
        return true;
    }

    for w in want {
        if w.len() >= q.len()
            && w.starts_with(q)
            && (w.len() == q.len() || matches!(w.as_bytes()[q.len()], b'.' | b'['))
        {
            return true;
        }
    }

    false
}

/// A direct table at `p[at]` read straight into `t`, no [`Value`] built:
/// records `[name, value]` with string or integer metadata and locators of 1
/// to 4 integers (as jdai and jsonlab write them). `at` is left past the
/// table. `want` (optional): keep only the locators of `$`, of these paths
/// and of the paths holding them. C++ `mmapi::fast_table`.
pub fn fast_table(
    p: &[u8],
    json: bool,
    at: &mut usize,
    t: &mut MmapTable,
    want: Option<&[String]>,
) -> bool {
    let mut s = TableScan {
        p,
        n: p.len(),
        at: *at,
        json,
    };
    let mut out = MmapTable::default();
    let mut versioned = false;

    if !s.lit(b'[') {
        return false;
    }

    let mut first = true;

    loop {
        if s.lit(b']') {
            break;
        }

        if !first && json && !s.lit(b',') {
            return false;
        }

        first = false;
        let mut nq = String::new();

        if !s.lit(b'[') || !s.view(&mut nq) || (json && !s.lit(b',')) {
            return false;
        }

        if nq.starts_with('$') {
            let mut f = [0u64; 4];
            let mut k = 0;

            if !s.lit(b'[') {
                return false;
            }

            while !s.lit(b']') {
                if k == 4 || (k != 0 && json && !s.lit(b',')) || !s.uint(&mut f[k]) {
                    return false;
                }

                k += 1;
            }

            if let Some(want) = want {
                if !wanted(&nq, want) {
                    if !s.lit(b']') {
                        return false;
                    }

                    continue; // not asked for
                }
            }

            out.entries.push(MmapEntry {
                path: Key::from(nq),
                start: f[0],
                length: f[1],
                before: f[2],
                after: f[3],
                fields: k,
            });
        } else {
            let name = nq;
            let mut sv = String::new();
            let mut iv: u64 = 0;

            if s.peek(b'"') || (!json && (s.peek(b'S') || s.peek(b'C'))) {
                if !s.str(&mut sv) {
                    return false;
                }

                versioned |= name == "MmapVersion";
                out.meta.push((name, Value::string(sv)));
            } else if s.uint(&mut iv) {
                versioned |= name == "MmapVersion";
                out.meta.push((name, Value::uinteger(iv, DType::UInt64)));
            } else {
                return false; // other metadata: the general parser
            }
        }

        if !s.lit(b']') {
            return false;
        }
    }

    if out.entries.is_empty() && !versioned {
        return false;
    }

    *t = out;
    *at = s.at;
    true
}

/// A table among the members of an object (the embedded form), up to `depth`
/// levels down. C++ `mmapi::embedded_table`.
pub fn embedded_table(v: &Value, depth: i32, t: &mut MmapTable) -> bool {
    let members = match v.as_object() {
        Ok(m) => m,
        Err(_) => return false,
    };

    for (_, val) in members {
        if val.is_array() {
            if let Some(nt) = MmapTable::from_value(val) {
                if !nt.entries.is_empty() {
                    *t = nt;
                    return true;
                }
            }
        }
    }

    if depth > 1 {
        for (_, val) in members {
            if embedded_table(val, depth - 1, t) {
                return true;
            }
        }
    }

    false
}

/// Parse a document and build a table of a locator for every root, member and
/// untyped-array item in it (the C++ `scan_mmap`): the file need not carry a
/// table, the scan reads it from the content. `json` picks the JSON parser,
/// else the BJData one (`ubjson` for its big-endian numbers); the values
/// themselves are dropped — only the locators matter.
///
/// # Errors
///
/// [`Error::Malformed`] with the byte position when the bytes are not a
/// document of that format.
pub fn scan_mmap(p: &[u8], json: bool, ubjson: bool) -> Result<MmapTable> {
    let mut t = MmapTable::default();

    if json {
        crate::json::parse_bytes_scanned(p, &crate::json::JsonReadOptions::default(), &mut t)?;
    } else {
        let o = crate::bjdata::ReadOptions {
            ubjson,
            ..crate::bjdata::ReadOptions::default()
        };
        crate::bjdata::parse_scanned(p, &o, &mut t)?;
    }

    Ok(t)
}

/// The inline table at the start of `p`: the first root itself (direct form),
/// or a member of it up to two levels down when it is an object (embedded
/// form: jsonlab's jsave puts it at `WorkspaceHeader._MMap_`); its table, and
/// `docbase`, the offset of the byte after the table's last significant byte
/// (where locator positions count from; the document itself starts past the
/// white space that may follow). `embedded` (optional): set to whether it was
/// embedded. C++ `mmapi::inline_table`.
///
/// `owner` (optional): what keeps `p` alive, passed to a slow-format table's
/// parse so its typed arrays are views into `p` rather than copies (C++
/// `inline_table`'s zero-copy fallback parse). Without it the fallback copies,
/// which is fine for the few callers that do not hold an owner.
///
/// `parsed`: when the bytes hold a document but no table -- an object with no
/// embedded table, or a first root that is not a table -- the document is
/// parsed to look for one, and that parse is handed back here (with the error)
/// so a whole read can use it instead of parsing the bytes a second time. The
/// parse uses the default [`JsonReadOptions`](crate::json::JsonReadOptions), so
/// a caller that reads with other options must not reuse it.
///
/// # Errors
///
/// [`Error::Malformed`] when the first root is not a table, or the bytes after
/// the table are not a document.
pub fn inline_table(
    p: &[u8],
    j: bool,
    t: &mut MmapTable,
    docbase: &mut usize,
    embedded: Option<&mut bool>,
    owner: Option<Arc<Owner>>,
    parsed: &mut Option<Value>,
) -> Result<()> {
    let mut at = 0;

    if j && p.len() >= 3 && &p[..3] == b"\xEF\xBB\xBF" {
        at = 3;
    }

    // a table starts with "[[" (white space or no-op bytes aside) and a string
    let mut q = at;

    while q < p.len()
        && (if j {
            matches!(p[q], b' ' | b'\t' | b'\n' | b'\r')
        } else {
            p[q] == b'N'
        })
    {
        q += 1;
    }

    if q + 2 >= p.len() || (p[q] != b'[' && p[q] != b'{') {
        return Err(Error::bad("mmap: no inline table"));
    }

    let mut inside = false;
    let mut first = Value::Null;
    let mut fat = q;
    let fast = p[q] == b'[' && fast_table(p, j, &mut fat, t, None);

    if fast {
        at = fat; // the common case: read without building a Value
    } else if j {
        let o = json::JsonReadOptions::default();
        let (v, end) = json::parse_one_at(p, p.len(), q, &o)?;
        first = v;
        at = end;
    } else {
        // the table is the only thing kept; the document after it is not parsed.
        // With an owner the parse is zero-copy (C++ `inline_table`'s fallback):
        // a typed-array first root becomes a view that is dropped with `first`,
        // not a copy of the payload - so a file that is a document and not a
        // table is rejected without its bytes ever being copied
        let mut o = bjdata::ReadOptions::default();

        // a zero-copy view is only sound when the bytes being parsed lie inside
        // the owner's; otherwise the fallback copies, as before
        let viewable = owner.as_ref().is_some_and(|own| {
            let ob = own.bytes();
            let base = ob.as_ptr() as usize;
            let start = p.as_ptr() as usize;
            start >= base && p.len() <= ob.len() && start - base <= ob.len() - p.len()
        });

        if viewable {
            // safe: the check above proved p lies inside the owner's bytes
            o.zero_copy = true;
            o.input_owner = owner;
        }

        let (v, n) = bjdata::parse_at(&p[q..], &o)?;
        first = v;
        at = q + n;
    }

    // the parsed root stands in for a whole read only when it is the whole
    // input (white space or no-op bytes aside): a second root after it (two
    // documents back to back) reads as a list of roots
    let whole = {
        let mut r = at;
        while r < p.len()
            && (if j {
                matches!(p[r], b' ' | b'\t' | b'\n' | b'\r')
            } else {
                p[r] == b'N'
            })
        {
            r += 1;
        }
        r >= p.len()
    };

    if !fast {
        if p[q] == b'[' {
            match MmapTable::from_value(&first) {
                Some(nt) => {
                    *t = nt;
                }
                // not a table: hand the parsed root back so a whole read can
                // use it instead of parsing the bytes a second time
                None => {
                    if whole {
                        *parsed = Some(first);
                    }
                    return Err(Error::bad("mmap: the first root is not a table"));
                }
            }
        } else if embedded_table(&first, 2, t) {
            inside = true;
        } else {
            if whole {
                *parsed = Some(first);
            }
            return Err(Error::bad("mmap: no embedded table"));
        }
    }

    // a table describes the document after it: nothing follows, nothing to describe
    let mut rest = at;

    while rest < p.len()
        && (if j {
            matches!(p[rest], b' ' | b'\t' | b'\n' | b'\r')
        } else {
            p[rest] == b'N'
        })
    {
        rest += 1;
    }

    if rest >= p.len() {
        return Err(Error::bad("mmap: the table has no document after it"));
    }

    if let Some(e) = embedded {
        *e = inside;
    }

    // positions count from the byte after the table's last significant byte
    // (C++ `inline_table`): the locators of a file count from there — past the
    // separator white space of the JSON form — and a table rewritten in place
    // keeps its own bytes. The document itself starts at `rest`, past the
    // white space or no-op bytes that follow the table.
    let mut end = at;

    if j {
        while end > 0 && matches!(p[end - 1], b' ' | b'\t' | b'\n' | b'\r') {
            end -= 1;
        }
    }

    *docbase = end;
    Ok(())
}

/// The value at a path in a document (root `0` only), or `None` when there is
/// none.
pub fn mmap_lookup<'a>(doc: &'a Value, path: &str) -> Option<&'a Value> {
    let (root, steps) = mmap_steps(path)?;

    if root != 0 {
        return None;
    }

    let mut v = doc;

    for s in &steps {
        v = if s.index {
            let items = v.as_array().ok()?;
            items.get(s.i as usize)?
        } else {
            v.get(&s.name)?
        };
    }

    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::{NdArray, Order};

    #[test]
    fn text_lengths_in_a_table_do_not_wrap() {
        // (found by cargo fuzz) a text of 2^64 - 1 bytes passed the length check
        let mut doc = b"[[SM".to_vec();
        doc.extend_from_slice(&[0xff; 10]);
        doc.extend_from_slice(b"z[N\x00\x00");
        assert!(crate::api::load_bytes(&doc, &crate::api::LoadOptions::default()).is_err());
    }

    #[test]
    fn numbers_past_u64_are_rejected_not_wrapped() {
        // (found by cargo fuzz) twenty and more digits in a path or an offset
        let big = "9".repeat(25);
        assert!(mmap_steps(&format!("${big}")).is_none());
        assert!(mmap_steps(&format!("$[{big}]")).is_none());
        let doc = format!("[[\",\",{big}");
        let _ = crate::api::load_bytes(doc.as_bytes(), &crate::api::LoadOptions::default());
    }

    /// Pad a string with spaces to at least `w` characters.
    trait PadTo {
        fn pad_to_width(&self, w: usize) -> String;
    }

    impl PadTo for str {
        fn pad_to_width(&self, w: usize) -> String {
            if self.len() >= w {
                self.to_string()
            } else {
                format!("{}{}", self, " ".repeat(w - self.len()))
            }
        }
    }

    fn u64_arr(v: &[u64]) -> Value {
        let mut b = Vec::with_capacity(v.len() * 8);

        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }

        Value::nd(
            NdArray::from_bytes(
                DType::UInt64,
                vec![v.len() as u64],
                Order::RowMajor,
                false,
                b,
            )
            .unwrap(),
        )
    }

    fn f64_arr(v: &[f64]) -> Value {
        let mut b = Vec::with_capacity(v.len() * 8);

        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }

        Value::nd(
            NdArray::from_bytes(
                DType::Double,
                vec![v.len() as u64],
                Order::RowMajor,
                false,
                b,
            )
            .unwrap(),
        )
    }

    #[test]
    fn member_paths_quote_when_needed() {
        assert_eq!(mmap_member("$", "foo"), "$.foo");
        assert_eq!(mmap_member("$.a", "b"), "$.a.b");
        assert_eq!(mmap_member("$", "a.b"), "$['a.b']");
        assert_eq!(mmap_member("$", "a[0]"), "$['a[0]']");
        assert_eq!(mmap_member("$", "a]b"), "$['a]b']");
        assert_eq!(mmap_member("$", ""), "$['']");
        // a quote or a backslash in the key is escaped
        assert_eq!(mmap_member("$", "a'b"), "$['a\\'b']");
        assert_eq!(mmap_member("$", "a\\b"), "$['a\\\\b']");
    }

    #[test]
    fn item_paths_are_brackets() {
        assert_eq!(mmap_item("$", 0), "$[0]");
        assert_eq!(mmap_item("$.a", 12), "$.a[12]");
    }

    #[test]
    fn steps_parse_the_whole_syntax() {
        // the document and the roots after it
        assert_eq!(mmap_steps("$"), Some((0, vec![])));
        assert_eq!(mmap_steps("$0"), Some((0, vec![])));
        assert_eq!(mmap_steps("$2"), Some((2, vec![])));
        assert_eq!(mmap_steps("$10"), Some((10, vec![])));

        // a member by name, quoted or bare
        assert_eq!(
            mmap_steps("$.foo"),
            Some((
                0,
                vec![MmapStep {
                    index: false,
                    name: "foo".into(),
                    i: 0
                }]
            ))
        );
        assert_eq!(
            mmap_steps("$['foo']"),
            Some((
                0,
                vec![MmapStep {
                    index: false,
                    name: "foo".into(),
                    i: 0
                }]
            ))
        );
        // an item by index
        assert_eq!(
            mmap_steps("$[3]"),
            Some((
                0,
                vec![MmapStep {
                    index: true,
                    name: String::new(),
                    i: 3
                }]
            ))
        );
        // several steps
        let (_, s) = mmap_steps("$.a[2].b").unwrap();
        assert_eq!(s.len(), 3);
        assert_eq!(s[0].name, "a");
        assert!(s[1].index && s[1].i == 2);
        assert_eq!(s[2].name, "b");

        // a quoted name holds the characters that would otherwise end it
        let (_, s) = mmap_steps("$['a.b']").unwrap();
        assert_eq!(s[0].name, "a.b");
        let (_, s) = mmap_steps("$['a\\'b']").unwrap();
        assert_eq!(s[0].name, "a'b");
        let (_, s) = mmap_steps("$['a\\\\b']").unwrap();
        assert_eq!(s[0].name, "a\\b");
        // a multi-byte character survives the byte-wise scan
        let (_, s) = mmap_steps("$['\u{1F600}']").unwrap();
        assert_eq!(s[0].name, "\u{1F600}");
    }

    #[test]
    fn steps_reject_malformed_paths() {
        assert_eq!(mmap_steps(""), None);
        assert_eq!(mmap_steps("foo"), None);
        assert_eq!(mmap_steps(".foo"), None);
        assert_eq!(mmap_steps("$["), None);
        assert_eq!(mmap_steps("$[x]"), None);
        assert_eq!(mmap_steps("$[]"), None);
        assert_eq!(mmap_steps("$['a'"), None); // no closing bracket
        assert_eq!(mmap_steps("$['a'b]"), None); // not closed by ']
        assert_eq!(mmap_steps("$.a["), None);
        assert_eq!(mmap_steps("$a"), None); // neither a root digit nor a step
        assert_eq!(mmap_steps("$2x"), None); // a root, then a non-step
    }

    #[test]
    fn lookup_walks_the_document() {
        let doc = Value::map(vec![
            (
                "a".to_string(),
                Value::map(vec![("b".to_string(), Value::integer(5, DType::Int64))]),
            ),
            (
                "c".to_string(),
                Value::list(vec![
                    Value::integer(10, DType::Int64),
                    Value::integer(20, DType::Int64),
                ]),
            ),
        ]);

        assert_eq!(mmap_lookup(&doc, "$").unwrap(), &doc);
        assert_eq!(mmap_lookup(&doc, "$.a.b").unwrap().as_i64().unwrap(), 5);
        assert_eq!(
            mmap_lookup(&doc, "$.a")
                .unwrap()
                .get("b")
                .unwrap()
                .as_i64()
                .unwrap(),
            5
        );
        assert_eq!(mmap_lookup(&doc, "$.c[1]").unwrap().as_i64().unwrap(), 20);
        assert_eq!(
            mmap_lookup(&doc, "$['c'][0]").unwrap().as_i64().unwrap(),
            10
        );

        // absent, out of range, and a root other than the document
        assert!(mmap_lookup(&doc, "$.z").is_none());
        assert!(mmap_lookup(&doc, "$.a.z").is_none());
        assert!(mmap_lookup(&doc, "$.c[5]").is_none());
        assert!(mmap_lookup(&doc, "$.c.z").is_none()); // a name into an array
        assert!(mmap_lookup(&doc, "$1.a").is_none());
        assert!(mmap_lookup(&doc, "nope").is_none());
    }

    #[test]
    fn a_table_round_trips_through_a_value() {
        let t = MmapTable {
            meta: vec![
                ("MmapVersion".to_string(), Value::string("0.5")),
                (
                    "ReferenceFileBytes".to_string(),
                    Value::uinteger(100, DType::UInt64),
                ),
            ],
            entries: vec![
                MmapEntry {
                    path: "$".into(),
                    start: 1,
                    length: 100,
                    before: 0,
                    after: 0,
                    fields: 2,
                },
                MmapEntry {
                    path: "$.a".into(),
                    start: 5,
                    length: 10,
                    before: 2,
                    after: 1,
                    fields: 4,
                },
            ],
        };

        let v = t.to_value();
        let back = MmapTable::from_value(&v).expect("a table");
        assert_eq!(back.meta.len(), 2);
        assert_eq!(back.meta[0].0, "MmapVersion");
        assert_eq!(back.meta[0].1.as_str().unwrap(), "0.5");
        assert_eq!(back.entries.len(), 2);
        assert_eq!(back.entries[0].path, "$");
        assert_eq!(back.entries[0].fields, 2);
        assert_eq!(back.entries[0].start, 1);
        assert_eq!(back.entries[0].length, 100);
        assert_eq!(back.entries[1].fields, 4);
        assert_eq!(back.entries[1].after, 1);
        // the whole table is unchanged
        assert_eq!(back, t);
    }

    #[test]
    fn locator_numbers_come_from_lists_and_arrays() {
        let mut f = Vec::new();

        // a list of integers and of floats
        assert!(locator_numbers(
            &Value::list(vec![
                Value::uinteger(1, DType::UInt64),
                Value::uinteger(2, DType::UInt64),
            ]),
            &mut f
        )
        .is_some());
        assert_eq!(f, vec![1, 2]);

        assert!(locator_numbers(
            &Value::list(vec![
                Value::number(DType::Double, 1.0),
                Value::number(DType::Double, 2.0),
            ]),
            &mut f
        )
        .is_some());
        assert_eq!(f, vec![1, 2]);

        // an N-D array of integers, and of floats
        assert!(locator_numbers(&u64_arr(&[3, 4, 5]), &mut f).is_some());
        assert_eq!(f, vec![3, 4, 5]);
        assert!(locator_numbers(&f64_arr(&[1.0, 2.0]), &mut f).is_some());
        assert_eq!(f, vec![1, 2]);

        // a negative, a non-number, a string and a map are not locators
        assert!(
            locator_numbers(&Value::list(vec![Value::integer(-1, DType::Int64)]), &mut f).is_none()
        );
        assert!(locator_numbers(&Value::string("x"), &mut f).is_none());
        assert!(locator_numbers(
            &Value::map(vec![("a".to_string(), Value::uinteger(1, DType::UInt64))]),
            &mut f
        )
        .is_none());
        assert!(locator_numbers(&Value::Null, &mut f).is_none());

        // a list holding a non-number, an N-D array with a negative element,
        // and a complex N-D array are not locators
        assert!(locator_numbers(
            &Value::list(vec![Value::uinteger(1, DType::UInt64), Value::string("x"),]),
            &mut f
        )
        .is_none());
        assert!(locator_numbers(&f64_arr(&[-1.0, 2.0]), &mut f).is_none());

        let mut cb = Vec::new();
        cb.extend_from_slice(&1.0f64.to_le_bytes());
        cb.extend_from_slice(&0.0f64.to_le_bytes());
        let cpx = NdArray::from_bytes(DType::Double, vec![1], Order::RowMajor, true, cb).unwrap();
        assert!(locator_numbers(&Value::nd(cpx), &mut f).is_none());
    }

    #[test]
    fn from_value_rejects_what_is_not_a_table() {
        // not an array, or empty
        assert!(MmapTable::from_value(&Value::integer(1, DType::Int64)).is_none());
        assert!(MmapTable::from_value(&Value::list(vec![])).is_none());

        // a record that is not [string, value]
        assert!(MmapTable::from_value(&Value::list(vec![Value::list(vec![
            Value::integer(1, DType::Int64),
            Value::Null,
        ])]))
        .is_none());
        assert!(
            MmapTable::from_value(&Value::list(vec![Value::list(vec![Value::string(
                "MmapVersion"
            ),])]))
            .is_none()
        );

        // a path whose locator is not numbers
        assert!(MmapTable::from_value(&Value::list(vec![Value::list(vec![
            Value::string("$"),
            Value::string("x"),
        ])]))
        .is_none());

        // records with no path and no MmapVersion are not a table
        assert!(MmapTable::from_value(&Value::list(vec![Value::list(vec![
            Value::string("Author"),
            Value::string("me"),
        ])]))
        .is_none());

        // an MmapVersion alone makes it a table
        let v = Value::list(vec![Value::list(vec![
            Value::string("MmapVersion"),
            Value::string("0.5"),
        ])]);
        assert!(MmapTable::from_value(&v).is_some());
    }

    #[test]
    fn find_and_meta_read_the_table() {
        let t = MmapTable {
            meta: vec![("MmapVersion".to_string(), Value::string("0.5"))],
            entries: vec![MmapEntry {
                path: "$.a".into(),
                start: 7,
                length: 3,
                fields: 2,
                ..Default::default()
            }],
        };

        assert!(t.find("$.a").is_some());
        assert_eq!(t.find("$.a").unwrap().start, 7);
        assert!(t.find("$.b").is_none());
        assert_eq!(
            t.meta_value("MmapVersion").unwrap().as_str().unwrap(),
            "0.5"
        );
        assert!(t.meta_value("Nope").is_none());

        let mut t = t;
        assert!(t.find_mut("$.a").is_some());
        t.find_mut("$.a").unwrap().start = 9;
        assert_eq!(t.find("$.a").unwrap().start, 9);
        assert!(t.find_mut("$.z").is_none());
    }

    fn sample_table() -> MmapTable {
        MmapTable {
            meta: vec![
                ("MmapVersion".to_string(), Value::string("0.5")),
                (
                    "ReferenceFileBytes".to_string(),
                    Value::uinteger(1234, DType::UInt64),
                ),
            ],
            entries: vec![
                MmapEntry {
                    path: "$".into(),
                    start: 1,
                    length: 100,
                    before: 0,
                    after: 0,
                    fields: 2,
                },
                MmapEntry {
                    path: "$.a".into(),
                    start: 5,
                    length: 10,
                    before: 2,
                    after: 1,
                    fields: 4,
                },
            ],
        }
    }

    #[test]
    fn table_bytes_writes_fixed_width_json() {
        let t = sample_table();
        let b = table_bytes(&t, true).unwrap();
        let s = String::from_utf8(b.clone()).unwrap();

        // one record per line, every locator number padded to 20 characters
        assert!(s.starts_with("[\n"));
        assert!(s.ends_with("\n]\n") || s.ends_with("\n]"));
        assert!(s.contains("[\"MmapVersion\",\"0.5\"]"));
        // the integer metadata and the locator numbers are space-padded
        assert!(s.contains(&"1234".pad_to_width(20)));
        assert!(s.contains(&"1".pad_to_width(20)));
        assert!(s.contains(&"100".pad_to_width(20)));
        assert!(s.contains(&"5".pad_to_width(20)));
        // and the bytes read back as the same table
        let v = crate::json::parse_bytes(&b, &Default::default()).unwrap();
        let back = MmapTable::from_value(&v).unwrap();
        assert_eq!(back.entries.len(), 2);
        assert_eq!(back.entries[1].after, 1);
    }

    #[test]
    fn table_bytes_writes_fixed_width_bjdata() {
        let t = sample_table();
        let b = table_bytes(&t, false).unwrap();
        // every locator number is an L int64: the table's size does not depend
        // on the values it holds
        let again = table_bytes(&sample_table(), false).unwrap();
        assert_eq!(b, again);
        // a bigger number keeps the width: same length
        let mut t2 = sample_table();
        t2.entries[0].start = u64::MAX;
        let b2 = table_bytes(&t2, false).unwrap();
        assert_eq!(b.len(), b2.len());
        // it reads back as the same table (the fixed-width form always holds
        // four locator numbers, so every entry comes back with fields 4)
        let v = bjdata::parse(&b, &Default::default()).unwrap();
        let back = MmapTable::from_value(&v).unwrap();
        assert_eq!(back.meta.len(), t.meta.len());

        for (k, (name, val)) in back.meta.iter().enumerate() {
            assert_eq!(name, &t.meta[k].0);

            if t.meta[k].1.is_integer() {
                assert_eq!(val.as_u64().unwrap(), t.meta[k].1.as_u64().unwrap());
            } else {
                assert_eq!(val.as_str().unwrap(), t.meta[k].1.as_str().unwrap());
            }
        }

        assert_eq!(back.entries.len(), t.entries.len());

        for (k, e) in back.entries.iter().enumerate() {
            assert_eq!(e.path, t.entries[k].path);
            assert_eq!(e.start, t.entries[k].start);
            assert_eq!(e.length, t.entries[k].length);
            assert_eq!(e.before, t.entries[k].before);
            assert_eq!(e.after, t.entries[k].after);
            assert_eq!(e.fields, 4);
        }
    }

    #[test]
    fn fast_table_reads_a_direct_table() {
        let t = sample_table();
        let b = table_bytes(&t, false).unwrap();
        let mut at = 0;
        let mut got = MmapTable::default();
        assert!(fast_table(&b, false, &mut at, &mut got, None));
        assert_eq!(at, b.len());
        assert_eq!(got.entries.len(), 2);
        assert_eq!(got.entries[0].path, "$");
        assert_eq!(got.entries[1].fields, 4);
        assert_eq!(got.meta.len(), 2);
        assert_eq!(got.meta[0].1.as_str().unwrap(), "0.5");
        assert_eq!(got.meta[1].1.as_u64().unwrap(), 1234);

        // JSON too, with its one-record-per-line layout
        let bj = table_bytes(&t, true).unwrap();
        let mut at = 0;
        let mut got = MmapTable::default();
        assert!(fast_table(&bj, true, &mut at, &mut got, None));
        assert_eq!(got.entries.len(), 2);

        // no table: not a list, or nothing in it
        let mut at = 0;
        let mut got = MmapTable::default();
        assert!(!fast_table(b"{\"a\":1}", false, &mut at, &mut got, None));
        assert!(!fast_table(b"[]", false, &mut at, &mut got, None));
        // a list of records with no path and no MmapVersion is not a table
        let mut at = 0;
        let mut got = MmapTable::default();
        assert!(!fast_table(
            b"[ [\"Author\",\"me\"] ]",
            true,
            &mut at,
            &mut got,
            None
        ));
    }

    #[test]
    fn fast_table_keeps_only_the_wanted_paths() {
        let t = sample_table();
        let b = table_bytes(&t, false).unwrap();
        let want = vec!["$.a".to_string()];
        let mut at = 0;
        let mut got = MmapTable::default();
        assert!(fast_table(&b, false, &mut at, &mut got, Some(&want)));
        // "$" is always kept; $.a is asked for; the rest is dropped
        assert_eq!(got.entries.len(), 2);
        assert_eq!(got.entries[0].path, "$");
        assert_eq!(got.entries[1].path, "$.a");

        // the ancestors of a wanted path are kept too (a keyed read parses the
        // whole listed value, then walks the rest of the path inside it)
        let mut t2 = sample_table();
        t2.entries.push(MmapEntry {
            path: "$.a.b".into(),
            start: 7,
            length: 3,
            fields: 2,
            ..Default::default()
        });
        let b2 = table_bytes(&t2, false).unwrap();
        let mut at = 0;
        let mut got = MmapTable::default();
        assert!(fast_table(
            &b2,
            false,
            &mut at,
            &mut got,
            Some(&["$.a.b".to_string()])
        ));
        // "$", "$.a" (the ancestor holding it) and "$.a.b" itself
        assert_eq!(got.entries.len(), 3);

        // a path below the wanted one is not kept
        let mut at = 0;
        let mut got = MmapTable::default();
        assert!(fast_table(
            &b2,
            false,
            &mut at,
            &mut got,
            Some(&["$.a".to_string()])
        ));
        assert_eq!(got.entries.len(), 2);
    }

    #[test]
    fn inline_table_finds_a_direct_table() {
        let t = sample_table();
        let doc = br#"{"a":1}"#.to_vec();
        let mut bytes = table_bytes(&t, true).unwrap();
        bytes.extend_from_slice(&doc);
        // no white space between them: the document starts right after
        let mut got = MmapTable::default();
        let mut docbase = 0;
        let mut embedded = None;
        inline_table(
            &bytes,
            true,
            &mut got,
            &mut docbase,
            embedded.as_mut(),
            None,
            &mut None,
        )
        .unwrap();
        assert_eq!(docbase, bytes.len() - doc.len());
        assert_eq!(got.entries.len(), 2);

        // a BOM is skipped
        let mut bom = b"\xEF\xBB\xBF".to_vec();
        bom.extend_from_slice(&bytes);
        let mut got = MmapTable::default();
        let mut docbase = 0;
        inline_table(&bom, true, &mut got, &mut docbase, None, None, &mut None).unwrap();
        assert_eq!(docbase, bom.len() - doc.len());

        // nothing after the table: no document to describe
        let only = table_bytes(&t, true).unwrap();
        let mut got = MmapTable::default();
        let mut docbase = 0;
        assert!(inline_table(&only, true, &mut got, &mut docbase, None, None, &mut None).is_err());
    }

    #[test]
    fn inline_table_finds_an_embedded_table() {
        // an object whose member holds the table, then the document it
        // describes (jsonlab's jsave form: the header, then the body)
        let t = sample_table();
        let tv = t.to_value();
        let tvs = crate::json::dump(&tv, &Default::default()).unwrap();
        let mut bytes = format!(r#"{{"WorkspaceHeader":{{"_MMap_":{tvs}}}}}"#).into_bytes();
        let hdr_end = bytes.len(); // docbase: right after the header's last byte
        bytes.extend_from_slice(b"\n");
        bytes.extend_from_slice(br#"{"WorkspaceData":{"x":1}}"#);
        let mut got = MmapTable::default();
        let mut docbase = 0;
        let mut embedded = false;
        inline_table(
            &bytes,
            true,
            &mut got,
            &mut docbase,
            Some(&mut embedded),
            None,
            &mut None,
        )
        .unwrap();
        assert!(embedded);
        assert_eq!(docbase, hdr_end);
        assert_eq!(got.entries.len(), 2);

        // a table alone describes nothing (C++ test_mmap's "alone.json")
        let alone = table_bytes(&t, true).unwrap();
        assert!(inline_table(&alone, true, &mut got, &mut docbase, None, None, &mut None).is_err());
    }

    #[test]
    fn inline_table_rejects_what_is_not_a_table() {
        // a document that is not a list of records
        let bytes = br#"{"a":1} {"b":2}"#.to_vec();
        let mut got = MmapTable::default();
        let mut docbase = 0;
        assert!(inline_table(&bytes, true, &mut got, &mut docbase, None, None, &mut None).is_err());

        // an empty buffer
        assert!(inline_table(b"", true, &mut got, &mut docbase, None, None, &mut None).is_err());

        // BJData: a list of records, then a document
        let t = sample_table();
        let mut bytes = table_bytes(&t, false).unwrap();
        bytes.extend_from_slice(b"\x5B\x01\x02\x5D"); // [1, 2]
        let doc_at = bytes.len() - 4;
        let mut got = MmapTable::default();
        let mut docbase = 0;
        inline_table(&bytes, false, &mut got, &mut docbase, None, None, &mut None).unwrap();
        assert_eq!(docbase, doc_at);
    }

    #[test]
    fn embedded_table_searches_the_members() {
        let t = sample_table();
        let mut out = MmapTable::default();

        // a table among the members of the object
        let v = Value::map(vec![("x".to_string(), t.to_value())]);
        assert!(embedded_table(&v, 2, &mut out));
        assert_eq!(out.entries.len(), 2);

        // one level down
        let v = Value::map(vec![(
            "h".to_string(),
            Value::map(vec![("t".to_string(), t.to_value())]),
        )]);
        assert!(embedded_table(&v, 2, &mut out));
        assert_eq!(out.entries.len(), 2);

        // too deep for the depth limit
        let v = Value::map(vec![(
            "h".to_string(),
            Value::map(vec![(
                "i".to_string(),
                Value::map(vec![("t".to_string(), t.to_value())]),
            )]),
        )]);
        assert!(!embedded_table(&v, 2, &mut out));

        // no table anywhere
        let v = Value::map(vec![("x".to_string(), Value::integer(1, DType::Int64))]);
        assert!(!embedded_table(&v, 2, &mut out));

        // not an object
        assert!(!embedded_table(
            &Value::integer(1, DType::Int64),
            2,
            &mut out
        ));
    }

    #[test]
    fn payload_keys_are_the_array_payloads() {
        assert!(payload_key("_ArrayZipData_"));
        assert!(payload_key("_ArrayData_"));
        assert!(!payload_key("_ArraySize_"));
        assert!(!payload_key("x"));
        assert_eq!(PAYLOAD_LOCATOR_MIN, 4096);
    }

    #[test]
    fn table_for_document_puts_the_document_locator_first() {
        // the writers record "$" last; the table puts it first
        let loc = MmapTable {
            meta: vec![],
            entries: vec![
                MmapEntry {
                    path: "$.a".into(),
                    start: 5,
                    length: 10,
                    before: 1,
                    after: 1,
                    fields: 4,
                },
                MmapEntry {
                    path: "$".into(),
                    start: 1,
                    length: 100,
                    before: 0,
                    after: 0,
                    fields: 2,
                },
            ],
        };

        let b = table_for_document(&loc, 100, 0).unwrap();
        let v = bjdata::parse(&b, &Default::default()).unwrap();
        let t = MmapTable::from_value(&v).unwrap();

        // the metadata comes first, "$" leads the locators
        assert_eq!(t.meta[0].0, "MmapVersion");
        assert_eq!(t.meta[0].1.as_str().unwrap(), "0.5");
        assert_eq!(t.meta[1].0, "ReferenceFileBytes");
        assert_eq!(t.entries[0].path, "$");
        assert_eq!(t.entries[1].path, "$.a");

        // every locator holds four numbers now
        assert_eq!(t.entries[0].fields, 4);
        assert_eq!(t.entries[1].fields, 4);

        // ReferenceFileBytes is the whole file: table + document
        let total = b.len() as u64 + 100;
        assert_eq!(t.meta[1].1.as_u64().unwrap(), total);
    }

    #[test]
    fn table_for_document_pads_to_the_alignment() {
        let loc = MmapTable {
            meta: vec![],
            entries: vec![MmapEntry {
                path: "$".into(),
                start: 1,
                length: 50,
                before: 0,
                after: 0,
                fields: 2,
            }],
        };

        let align = 64;
        let b = table_for_document(&loc, 50, align).unwrap();

        // the table plus its no-op padding is a multiple of align
        assert_eq!(b.len() % align, 0);
        // the padding is no-op bytes after the table's closing bracket
        assert_eq!(*b.last().unwrap(), b'N');

        // the locators moved by the padding (they count from the table's end)
        let v = bjdata::parse(&b, &Default::default()).unwrap();
        let t = MmapTable::from_value(&v).unwrap();
        let pad = b.len() - table_for_document(&loc, 50, 0).unwrap().len();
        assert_eq!(t.entries[0].start, 1 + pad as u64);
    }

    #[test]
    fn inline_table_counts_from_the_end_of_the_table() {
        // the document after the table starts on its own line: docbase is the
        // byte right after the table (C++ `inline_table` — the locators count
        // from there, past the separator white space), not where the document
        // starts
        let t = sample_table();
        let mut bytes = table_bytes(&t, true).unwrap();
        let tab = bytes.len();
        bytes.extend_from_slice(b"\n  {\"a\":1}");
        let mut got = MmapTable::default();
        let mut docbase = 0;
        inline_table(&bytes, true, &mut got, &mut docbase, None, None, &mut None).unwrap();
        assert_eq!(docbase, tab);
        assert_eq!(got.entries.len(), 2);

        // a document that starts with '[' (a list) after white space: the
        // table scan must not read its first item as a record
        let mut bytes = table_bytes(&t, true).unwrap();
        let tab = bytes.len();
        bytes.extend_from_slice(b"\n[1, 2, 3]");
        let mut got = MmapTable::default();
        let mut docbase = 0;
        inline_table(&bytes, true, &mut got, &mut docbase, None, None, &mut None).unwrap();
        assert_eq!(docbase, tab);
        assert_eq!(got.entries.len(), 2);
    }

    #[test]
    fn table_for_document_keeps_its_size_fixed_width() {
        // the numbers are of fixed width, so a larger locator value does not
        // change the table's size (an update rewrites it in place)
        let mk = |start: u64| MmapTable {
            meta: vec![],
            entries: vec![MmapEntry {
                path: "$".into(),
                start,
                length: 50,
                before: 0,
                after: 0,
                fields: 2,
            }],
        };

        let a = table_for_document(&mk(1), 100, 0).unwrap();
        let b = table_for_document(&mk(u64::MAX), 100, 0).unwrap();
        assert_eq!(a.len(), b.len());
    }

    /// The locator of `path`, as (start, length, before).
    fn loc(t: &MmapTable, path: &str) -> (u64, u64, u64) {
        let e = t
            .find(path)
            .unwrap_or_else(|| panic!("no locator for {path}"));
        (e.start, e.length, e.before)
    }

    #[test]
    fn scan_json_spec_example() {
        // JSON-Mmap Draft 1, "Locator vector": the JSON example and its table
        let s = b"{\"name\" :  \"Andy\" , \"schedule\": { \"Mon\": [ 10 , 14], \"Tue\": null, \"Wed\":10.5 } }";
        let t = scan_mmap(s, true, false).unwrap();
        assert_eq!(loc(&t, "$"), (1, 80, 0));
        assert_eq!(loc(&t, "$.name"), (12, 6, 2));
        assert_eq!(loc(&t, "$.schedule"), (33, 46, 1));
        assert_eq!(loc(&t, "$.schedule.Mon"), (42, 10, 1));
        assert_eq!(loc(&t, "$.schedule.Mon[1]"), (49, 2, 1));
        assert_eq!(loc(&t, "$.schedule.Tue"), (61, 4, 1));
        assert_eq!(loc(&t, "$.schedule.Wed"), (73, 4, 0));
    }

    #[test]
    fn scan_bjdata_spec_example() {
        // the same document as BJData
        let mut b =
            b"{U\x04nameSU\x04AndyU\x08schedule{U\x03Mon[i\x0ai\x0e]U\x03TueZU\x03Wedd".to_vec();
        b.extend_from_slice(&10.5f32.to_le_bytes());
        b.extend_from_slice(b"}}");
        let t = scan_mmap(&b, false, false).unwrap();
        assert_eq!(loc(&t, "$"), (1, 54, 0));
        assert_eq!(loc(&t, "$.name"), (8, 7, 0));
        assert_eq!(loc(&t, "$.schedule"), (25, 29, 0));
        assert_eq!(loc(&t, "$.schedule.Mon"), (31, 6, 0));
        assert_eq!(loc(&t, "$.schedule.Mon[1]"), (34, 2, 0));
        assert_eq!(loc(&t, "$.schedule.Tue"), (42, 1, 0));
        assert_eq!(loc(&t, "$.schedule.Wed"), (48, 5, 0));

        // no-op bytes before a value are its 'before', not part of it (a no-op
        // may precede an array element, not the value after a key)
        let pad = b"{U\x01a[NNNU\x05]}";
        let tp = scan_mmap(pad, false, false).unwrap();
        assert_eq!(loc(&tp, "$.a[0]"), (9, 2, 3));

        // several roots: $, $1, ...
        let roots = b"[U\x01]{U\x01xZ}";
        let tr = scan_mmap(roots, false, false).unwrap();
        assert_eq!(loc(&tr, "$"), (1, 4, 0));
        assert_eq!(loc(&tr, "$1"), (5, 6, 0));
        assert_eq!(loc(&tr, "$1.x"), (9, 1, 0));
    }

    #[test]
    fn scan_python_test_document() {
        // the locator the Python binding's test expects for the spec's document
        let s = b"{\"a\": [1, {\"b\": 2}], \"c\": \"x\"}";
        let t = scan_mmap(s, true, false).unwrap();
        let v = t.to_value();
        let recs = v.as_array().unwrap();
        assert!(recs.iter().any(|r| {
            let rr = r.as_array().unwrap();
            rr[0].as_str().unwrap() == "$.a[1].b"
                && rr[1]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|n| n.as_i64().unwrap())
                    .eq([17, 1, 1])
        }));
    }
}
