// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! YAML text reading and writing over jdai values — the Rust port of
//! `jdi/src/yaml.cpp`, read and written the way jsonlab's `loadyaml` and
//! `saveyaml` do, so the files go both ways.
//!
//! Reading: block mappings and sequences (also `- key: value` items and `- - x`
//! nesting), flow collections (`[...]` and `{...}`, over several lines too),
//! single- and double-quoted strings, plain scalars with jsonlab's (YAML 1.1)
//! types (`true`/`yes`/`on`, `false`/`no`/`off`, `null`/`~`, integers with `0x`
//! and `0o`, floats, `.inf`, `-.inf`, `.nan`), comments, block scalars (`|` and
//! `>`, with their chomping and indentation indicators), anchors (`&a`), aliases
//! (`*a`) and merge keys (`<<: *a`), the tags `!!str`, `!!int`, `!!float`,
//! `!!bool` and `!!null` (other tags are ignored), `%` directives and several
//! documents (`---`, `...`): one document gives its value, several a list of
//! them. Not read: complex keys (`? ` with a mapping or list), tabs as
//! indentation inside a nested node, multi-line keys.
//!
//! Writing: mappings as blocks (`key: value`), lists as blocks (`- item`), 1-D
//! numeric arrays as flow lists (`[1, 2, 3]`), N-D arrays as blocks of flow rows
//! (row-major), strings plain when they read back as the same string and
//! double-quoted otherwise, numbers as the JSON writer writes them (the
//! shortest text that reads back exactly), NaN and infinities as `.nan`, `.inf`
//! and `-.inf`.

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::json::{self, JsonReadOptions, JsonWriteOptions, NonFinite};
use crate::value::{Key, Kind, NdArray, Order, Value};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// The most nodes a YAML document's aliases may expand it to (or 16 per byte of
/// its text, when that is more); see `Parser::check_expansion`.
pub const MAX_EXPANSION: u64 = 1 << 20;

// ----------------------------------------------------------------------
// Scalars
// ----------------------------------------------------------------------

fn lower(s: &str) -> String {
    s.to_ascii_lowercase()
}

/// Whether `s[from..]` is all in `set` (an empty remainder is false, as the C++
/// `all_of` returns false when `from` is past the end).
fn all_of(s: &[u8], from: usize, set: &str) -> bool {
    if from >= s.len() {
        return false;
    }
    s[from..].iter().all(|c| set.as_bytes().contains(c))
}

/// A whole number in base 10 (sign allowed), 16 (`0x`) or 8 (`0o`). Returns the
/// magnitude with the sign folded in: the signed value, the unsigned value (when
/// it does not fit an int64) and which of the two it is.
fn parse_int(s: &str) -> Option<(i64, u64, bool)> {
    let b = s.as_bytes();
    let mut k = 0usize;
    let mut neg = false;

    if k < b.len() && (b[k] == b'+' || b[k] == b'-') {
        neg = b[k] == b'-';
        k += 1;
    }

    let mut base = 10;

    if b.len() > k + 2 && b[k] == b'0' && (b[k + 1] == b'x' || b[k + 1] == b'X') {
        base = 16;
        k += 2;
        if !all_of(b, k, "0123456789abcdefABCDEF") {
            return None;
        }
    } else if b.len() > k + 2 && b[k] == b'0' && (b[k + 1] == b'o' || b[k + 1] == b'O') {
        base = 8;
        k += 2;
        if !all_of(b, k, "01234567") {
            return None;
        }
    } else if !all_of(b, k, "0123456789") {
        return None;
    }

    // `from_str_radix` rejects a trailing character and an overflow (the C++
    // `strtoull`'s `*end` and `ERANGE`), so a number too large reads as a double.
    let v = u64::from_str_radix(&s[k..], base).ok()?;

    if neg {
        if v > (i64::MAX as u64) + 1 {
            return None;
        }
        Some((
            if v == (i64::MAX as u64) + 1 {
                i64::MIN
            } else {
                -(v as i64)
            },
            v,
            false,
        ))
    } else if v > i64::MAX as u64 {
        Some((0, v, true))
    } else {
        Some((v as i64, v, false))
    }
}

/// A decimal number with a fraction or an exponent (or a whole one too large for
/// int64). `parse` matches the C++ `all_of(s, 0, "0123456789+-.eE")` gate and the
/// at-least-one-digit rule; `full` then requires the whole text to parse.
fn parse_float(s: &str) -> Option<f64> {
    if s.is_empty() || !all_of(s.as_bytes(), 0, "0123456789+-.eE") {
        return None;
    }
    if !s.bytes().any(|c| c.is_ascii_digit()) {
        return None;
    }
    s.parse::<f64>().ok()
}

/// A number read from text: int64 (or uint64) when it is whole and `integers`
/// asks, or it is beyond 2^53 and `big_integers` allows, else a double.
fn number_value(i: i64, u: u64, is_unsigned: bool, o: &JsonReadOptions) -> Value {
    if is_unsigned {
        if o.big_integers || o.integers {
            Value::uinteger(u, DType::UInt64)
        } else {
            Value::number(DType::Double, u as f64)
        }
    } else if o.integers
        || (o.big_integers && !(-9_007_199_254_740_992..=9_007_199_254_740_992).contains(&i))
    {
        Value::integer(i, DType::Int64)
    } else {
        Value::number(DType::Double, i as f64)
    }
}

/// The value of a plain (unquoted) scalar, with jsonlab's YAML 1.1 types.
fn resolve_plain(s: &str, o: &JsonReadOptions) -> Value {
    if s.is_empty() || s == "~" {
        return Value::Null;
    }

    let l = lower(s);

    if l == "null" {
        return Value::Null;
    }
    if l == "true" || l == "yes" || l == "on" {
        return Value::Bool(true);
    }
    if l == "false" || l == "no" || l == "off" {
        return Value::Bool(false);
    }
    if l == ".inf" || l == "+.inf" {
        return Value::number(DType::Double, f64::INFINITY);
    }
    if l == "-.inf" {
        return Value::number(DType::Double, f64::NEG_INFINITY);
    }
    if l == ".nan" {
        return Value::number(DType::Double, f64::NAN);
    }

    let c = s.as_bytes()[0];

    if !(c.is_ascii_digit() || c == b'-' || c == b'+' || c == b'.') {
        return Value::string(s);
    }

    if let Some((i, u, uns)) = parse_int(s) {
        return number_value(i, u, uns, o);
    }

    // (a number too large for a double, as hex digits with an "E" in them can be,
    // stays text)
    if let Some(d) = parse_float(s) {
        if d.is_finite() {
            return Value::number(DType::Double, d);
        }
    }

    Value::string(s)
}

/// Whether a plain scalar `s` would read back as the string `s`.
fn reads_as_string(s: &str) -> bool {
    let o = JsonReadOptions::default();
    matches!(resolve_plain(s, &o), Value::String(_))
}

/// Append a code point as UTF-8 (the C++ `yaml_put_utf8`).
fn put_utf8(o: &mut String, cp: u32) {
    match char::from_u32(cp) {
        Some(c) => o.push(c),
        // an unpaired surrogate or a non-code-point has no UTF-8 form: U+FFFD
        None => o.push('\u{FFFD}'),
    }
}

// ----------------------------------------------------------------------
// Reading
// ----------------------------------------------------------------------

/// One input line: where it starts, where its content starts and ends (before a
/// comment and trailing blanks), its indentation and whether it is blank.
#[derive(Clone)]
pub(crate) struct Line {
    pub(crate) start: usize,
    pub(crate) b: usize,
    pub(crate) e: usize,
    pub(crate) ce: usize,
    pub(crate) indent: i64,
    pub(crate) blank: bool,
}

/// The nodes a value stands for, each shared one counted wherever it is.
pub(crate) fn node_count(v: &Value) -> u64 {
    fn size(v: &Value, seen: &mut HashMap<usize, u64>) -> u64 {
        let key = match v {
            Value::Array(a) => Arc::as_ptr(a) as *const () as usize,
            Value::Object(o) => Arc::as_ptr(o) as *const () as usize,
            _ => return 1,
        };
        if let Some(&n) = seen.get(&key) {
            return n;
        }
        let n = crate::stack::guard(|| match v {
            Value::Array(a) => a
                .items
                .iter()
                .fold(1u64, |n, x| n.saturating_add(size(x, seen))),
            Value::Object(o) => o
                .iter()
                .fold(1u64, |n, (_, x)| n.saturating_add(size(x, seen))),
            _ => 1,
        });
        seen.insert(key, n);
        n
    }

    // the whole tree is alive while it is counted, so no address is reused
    size(v, &mut HashMap::new())
}

/// An error when a document's nodes are more than allowed.
pub(crate) fn within(n: u64, limit: u64) -> Result<()> {
    if n > limit {
        return Err(Error::bad(format!(
            "yaml: the aliases expand the document to {n} nodes, more than the {limit} allowed"
        )));
    }
    Ok(())
}

/// Whether a value's text may fit in what is left: a byte per node and the
/// strings, unquoted.
fn text_fits(v: &Value, left: &mut u64) -> bool {
    fn take(left: &mut u64, n: u64) -> bool {
        let ok = n <= *left;
        *left = left.saturating_sub(n);
        ok
    }

    match v {
        Value::Array(a) => {
            take(left, 1) && crate::stack::guard(|| a.items.iter().all(|x| text_fits(x, left)))
        }
        Value::Object(o) => {
            take(left, 1)
                && crate::stack::guard(|| {
                    o.iter()
                        .all(|(k, x)| take(left, k.as_bytes().len() as u64) && text_fits(x, left))
                })
        }
        Value::String(s) => take(left, s.len() as u64 + 1),
        Value::Nd(a) => take(left, a.numel() as u64 + 1),
        _ => take(left, 1),
    }
}

/// Node properties: an anchor and a tag before a node.
#[derive(Default, Clone)]
pub(crate) struct Props {
    pub(crate) anchor: String,
    pub(crate) tag: String,
}

/// The members of a mapping being read, each key once. A long list is indexed by
/// hash, so that a new key is not compared with every earlier one.
#[derive(Default)]
struct Members {
    list: Vec<(Key, Value)>,
    /// where each key is; empty while they are few enough to look through
    places: HashMap<Key, usize>,
}

impl Members {
    fn find(&self, k: &Key) -> Option<usize> {
        if self.places.is_empty() {
            self.list.iter().position(|e| e.0 == *k)
        } else {
            self.places.get(k).copied()
        }
    }

    /// Add a member whose key is not there yet.
    fn push(&mut self, k: Key, v: Value) {
        if !self.places.is_empty() {
            self.places.insert(k.clone(), self.list.len());
        } else if self.list.len() == 32 {
            self.places = self.list.iter().map(|e| e.0.clone()).zip(0..).collect();
            self.places.insert(k.clone(), 32);
        }
        self.list.push((k, v));
    }

    /// Set a member's value, in its place when the key is there.
    fn set(&mut self, k: Key, v: Value) {
        match self.find(&k) {
            Some(i) => self.list[i].1 = v,
            None => self.push(k, v),
        }
    }
}

/// An entry of a block mapping, as far as [`Parser::entry`] reads it.
pub(crate) enum Entry {
    Value(String, Value),
    /// the value is on the lines after the current one
    Below(String),
    /// the value is the node at the current line (after "? key" and ": ")
    Node(String),
}

pub(crate) struct Parser<'a> {
    pub(crate) s: &'a [u8],
    n: usize,
    o: &'a JsonReadOptions,
    pub(crate) lines: Vec<Line>,
    pub(crate) i: usize,
    pub(crate) end: usize,
    pub(crate) anchors: BTreeMap<String, Value>,
    /// the lines of the text before `s`
    pub(crate) before: usize,
    /// what the anchors set since it was asked for stood for before
    pub(crate) undo: Option<Vec<(String, Option<Value>)>>,
    /// the text flow collections used as keys may still take
    key_room: u64,
}

impl Parser<'_> {
    pub(crate) fn bad(&self, line: usize, what: &str) -> Error {
        let at = if line < self.lines.len() {
            self.lines[line].b
        } else {
            self.n
        };
        let mut no = self.before + 1;
        for &b in self.s.iter().take(at.min(self.n)) {
            no += usize::from(b == b'\n');
        }
        Error::malformed(format!("yaml: line {no}: {what}"), at)
    }

    pub(crate) fn skip_blanks(&self, a: usize, e: usize) -> usize {
        let mut a = a;
        while a < e && (self.s[a] == b' ' || self.s[a] == b'\t') {
            a += 1;
        }
        a
    }

    pub(crate) fn is_marker(&self, k: usize, m: &[u8; 3]) -> bool {
        let l = &self.lines[k];
        !l.blank
            && l.indent == 0
            && l.e - l.b >= 3
            && &self.s[l.b..l.b + 3] == m
            && (l.e - l.b == 3 || self.s[l.b + 3] == b' ' || self.s[l.b + 3] == b'\t')
    }

    /// The lines: indentation, content and where a comment starts.
    fn split(&mut self) {
        let mut a = 0usize;
        if self.n >= 3 && self.s[0] == 0xEF && self.s[1] == 0xBB && self.s[2] == 0xBF {
            a = 3;
        }

        // (no line after the last line break)
        while a < self.n {
            let nl = self.s[a..].iter().position(|&c| c == b'\n').map(|p| a + p);
            let end = nl.unwrap_or(self.n);
            let l = self.line(a, end);
            self.lines.push(l);

            let Some(nl) = nl else { break };
            a = nl + 1;
        }
    }

    /// The line of `s[a..end)`, `end` being its line break or the text's end.
    pub(crate) fn line(&self, a: usize, end: usize) -> Line {
        let mut l = Line {
            start: a,
            e: if end > a && self.s[end - 1] == b'\r' {
                end - 1
            } else {
                end
            },
            b: a,
            ce: 0,
            indent: 0,
            blank: false,
        };
        // a tab in the indentation counts as one column (YAML forbids it;
        // jsonlab tolerates it)
        let b = self.skip_blanks(a, l.e);
        l.b = b;
        l.indent = (b - a) as i64;
        l.ce = self.content_end(b, l.e);
        l.blank = l.ce <= b;
        l
    }

    /// Where a line's content ends: before a comment (`#` after a blank, outside
    /// quotes) and trailing blanks.
    fn content_end(&self, b: usize, e: usize) -> usize {
        let mut q = 0u8;
        let mut k = b;
        while k < e {
            let c = self.s[k];
            if q != 0 {
                if q == b'"' && c == b'\\' {
                    k += 1;
                } else if c == q {
                    if q == b'\'' && k + 1 < e && self.s[k + 1] == b'\'' {
                        k += 1;
                    } else {
                        q = 0;
                    }
                }
                k += 1;
                continue;
            }
            if c == b'#' && (k == b || self.s[k - 1] == b' ' || self.s[k - 1] == b'\t') {
                break;
            }
            // a quote opens a quoted scalar only where a scalar can start
            if (c == b'"' || c == b'\'')
                && (k == b
                    || matches!(
                        self.s[k - 1],
                        b' ' | b'\t' | b'[' | b'{' | b',' | b':' | b'-'
                    ))
            {
                q = c;
            }
            k += 1;
        }
        // a backslash ending a double-quoted scalar's line steps past `e`
        let mut k = k.min(e);
        while k > b && (self.s[k - 1] == b' ' || self.s[k - 1] == b'\t') {
            k -= 1;
        }
        k
    }

    pub(crate) fn skip_blank_lines(&mut self) {
        while self.i < self.end && self.lines[self.i].blank {
            self.i += 1;
        }
    }

    /// `-` alone or `- ...` at the content's start.
    pub(crate) fn seq_entry(&self, l: &Line) -> bool {
        !l.blank
            && self.s[l.b] == b'-'
            && (l.b + 1 >= l.ce || self.s[l.b + 1] == b' ' || self.s[l.b + 1] == b'\t')
    }

    /// The `:` that ends a mapping key on line `l` (followed by a blank or the
    /// end, outside quotes and brackets), or `None`.
    pub(crate) fn key_colon(&self, l: &Line) -> Option<usize> {
        let e = l.ce;
        let mut k = l.b;
        self.props(&mut k, e); // (the key's properties first: "&a key:", "!!str key:")

        if k < e && self.s[k] == b'*' {
            // an alias as the key: "*a : value" (an anchor name may hold ':', so
            // "*a:" is an alias)
            while k < e && self.s[k] != b' ' && self.s[k] != b'\t' {
                k += 1;
            }
            k = self.skip_blanks(k, e);
            return self.colon_at(k, e);
        }

        if k < e && (self.s[k] == b'"' || self.s[k] == b'\'') {
            // a quoted key: its closing quote, then the colon
            let q = self.s[k];
            k += 1;
            while k < e {
                if q == b'"' && self.s[k] == b'\\' {
                    k += 2;
                    continue;
                }
                if self.s[k] == q {
                    if q == b'\'' && k + 1 < e && self.s[k + 1] == b'\'' {
                        k += 2;
                        continue;
                    }
                    break;
                }
                k += 1;
            }
            k = self.skip_blanks(k + 1, e);
            return self.colon_at(k, e);
        }

        if k < e && matches!(self.s[k], b'[' | b'{' | b'|' | b'>') {
            return None; // a flow collection or a block scalar
        }

        while k < e {
            if self.s[k] == b':' && (k + 1 >= e || self.s[k + 1] == b' ' || self.s[k + 1] == b'\t')
            {
                return Some(k);
            }
            k += 1;
        }

        None
    }

    /// A `:` at `k` followed by a blank or the end.
    fn colon_at(&self, k: usize, e: usize) -> Option<usize> {
        if k < e
            && self.s[k] == b':'
            && (k + 1 >= e || self.s[k + 1] == b' ' || self.s[k + 1] == b'\t')
        {
            Some(k)
        } else {
            None
        }
    }

    /// `&anchor` and `!tag` at `a[..e)`, in either order; `a` moves past them.
    pub(crate) fn props(&self, a: &mut usize, e: usize) -> Props {
        let mut p = Props::default();
        for _pass in 0..2 {
            if *a >= e || (self.s[*a] != b'&' && self.s[*a] != b'!') {
                break;
            }
            let c = self.s[*a];
            let k = Self::prop_end(self.s, *a, e);
            let name = String::from_utf8_lossy(&self.s[*a + 1..k]).into_owned();
            if c == b'&' {
                p.anchor = name;
            } else {
                p.tag = name;
                if p.tag.is_empty() {
                    p.tag = "!".into(); // the non-specific tag "!": a plain scalar is a string
                }
            }
            *a = self.skip_blanks(k, e);
        }
        p
    }

    /// The end of the property (`&anchor`, `!tag`) at `p[a]`, before `e`; a
    /// verbatim tag `!<...>` may hold any character but `>`.
    fn prop_end(p: &[u8], a: usize, e: usize) -> usize {
        let mut k = a + 1;
        if p[a] == b'!' && k < e && p[k] == b'<' {
            if let Some(g) = p[k..e].iter().position(|&c| c == b'>') {
                return k + g + 1;
            }
        }
        while k < e && !matches!(p[k], b' ' | b'\t' | b'\n' | b',' | b']' | b'}') {
            k += 1;
        }
        k
    }

    /// A tag that makes the node a string: `!!str` (its verbatim form), or the
    /// non-specific `!`.
    pub(crate) fn strtag(t: &str) -> bool {
        t == "!str" || t == "!" || t == "<tag:yaml.org,2002:str>"
    }

    /// `?` alone or `? ...` at `b` on line `l`: an explicit mapping key.
    pub(crate) fn qkey(&self, l: &Line, b: usize) -> bool {
        !l.blank
            && b < l.ce
            && self.s[b] == b'?'
            && (b + 1 >= l.ce || self.s[b + 1] == b' ' || self.s[b + 1] == b'\t')
    }
}

impl Parser<'_> {
    pub(crate) fn new<'a>(s: &'a [u8], o: &'a JsonReadOptions) -> Parser<'a> {
        Parser {
            s,
            n: s.len(),
            o,
            lines: Vec::new(),
            i: 0,
            end: 0,
            anchors: BTreeMap::new(),
            before: 0,
            undo: None,
            key_room: MAX_EXPANSION.max(16 * s.len() as u64),
        }
    }

    /// The documents of the text, one by one.
    fn documents(&mut self) -> Result<Vec<Value>> {
        self.split();
        let mut docs = Vec::new();
        let mut k = 0usize;

        // directives (%YAML, %TAG) before the first document
        while k < self.lines.len() && (self.lines[k].blank || self.s[self.lines[k].b] == b'%') {
            k += 1;
        }

        while k < self.lines.len() {
            // a document: up to the next "---" or "..." at column 0
            let mut first = k;
            let mut last = k;
            let mut marker = false;

            if self.is_marker(k, b"---") {
                marker = true;
                let c = self.skip_blanks(self.lines[k].b + 3, self.lines[k].ce);
                if c < self.lines[k].ce {
                    self.lines[k].b = c; // "--- value": the value starts there
                    self.lines[k].indent = 0; // (read as if at column 0)
                    first = k;
                } else {
                    first = k + 1;
                }
                last = k + 1;
            }

            while last < self.lines.len()
                && !self.is_marker(last, b"---")
                && !self.is_marker(last, b"...")
            {
                last += 1;
            }

            self.end = last;
            self.i = first;
            self.anchors.clear();
            self.skip_blank_lines();

            if self.i < self.end {
                let v = self.block(-1, 0)?;
                if !self.anchors.is_empty() {
                    self.check_expansion(&v)?;
                }
                self.skip_blank_lines();
                if self.i < self.end {
                    return Err(self.bad(self.i, "unexpected content (indentation?)"));
                }
                docs.push(v);
            } else if marker {
                docs.push(Value::Null); // an empty document
            }

            k = last;

            if k < self.lines.len() && self.is_marker(k, b"...") {
                k += 1;
                while k < self.lines.len()
                    && (self.lines[k].blank || self.s[self.lines[k].b] == b'%')
                {
                    k += 1;
                }
            }
        }

        Ok(docs)
    }

    /// A node (an explicit `? ` key, an alias) as a key's text: a string or a
    /// number.
    fn scalar_key(&self, v: &Value, line: usize) -> Result<String> {
        if let Value::String(s) = v {
            return Ok(String::from_utf8_lossy(s).into_owned());
        }
        if v.is_object() || v.is_array() || v.is_ndarray() {
            return Err(self.bad(
                line,
                "complex keys (a mapping or a list as a key) are not read",
            ));
        }
        self.scalar_text(v)
    }

    /// The tag's effect on a plain scalar: `!!str` (or the non-specific `!`) keeps
    /// the text, `!!float` forces a double, the rest are as resolved.
    fn tagged(&self, p: &Props, v: Value, plain: bool, text: &str) -> Value {
        if p.tag.is_empty() || !plain {
            return v;
        }
        if Self::strtag(&p.tag) {
            return Value::string(text); // !!str (or the non-specific "!"): the text as it is
        }
        if p.tag == "!float" && v.is_number() {
            if let Ok(d) = v.as_double() {
                return Value::number(DType::Double, d);
            }
        }
        v // !!int, !!bool, !!null: as resolved; other tags ignored
    }

    /// An error when the document's aliases make it more than [`MAX_EXPANSION`]
    /// nodes (or 16 per byte of the text, if more), counting each alias as the
    /// whole node it repeats: an alias shares its anchor's value, so reading is
    /// cheap, but decoding and writing walk every repetition, and nine lines of
    /// nested aliases ("billion laughs") stand for 10^9 nodes. The size is
    /// counted once per shared node, so the check itself stays linear.
    fn check_expansion(&self, v: &Value) -> Result<()> {
        let limit = MAX_EXPANSION.max(16 * self.s.len() as u64);
        within(node_count(v), limit)
    }

    fn remember(&mut self, p: &Props, v: &Value) {
        if !p.anchor.is_empty() {
            let old = self.anchors.insert(p.anchor.clone(), v.clone());
            if let Some(u) = &mut self.undo {
                u.push((p.anchor.clone(), old));
            }
        }
    }

    fn alias(&self, line: usize, name: &str) -> Result<Value> {
        match self.anchors.get(name) {
            Some(v) => Ok(v.clone()),
            None => Err(self.bad(line, &format!("an alias to an unknown anchor: *{name}"))),
        }
    }

    /// A rectangular list of numbers as one NDArray (`numeric_arrays`).
    fn pack(&self, items: Vec<Value>) -> Result<Value> {
        if !self.o.numeric_arrays || items.is_empty() {
            return Ok(Value::list(items));
        }

        let mut inner: Option<Vec<u64>> = None;

        for x in &items {
            let d: Vec<u64>;
            if matches!(x, Value::Number(_)) {
                d = Vec::new();
            } else if let Value::Nd(a) = x {
                if a.dtype == DType::Double && !a.complex {
                    d = a.dims.clone();
                } else {
                    return Ok(Value::list(items));
                }
            } else {
                return Ok(Value::list(items));
            }
            match &inner {
                None => inner = Some(d),
                Some(prev) if prev != &d => return Ok(Value::list(items)),
                _ => {}
            }
        }

        let inner = inner.unwrap_or_default();
        let mut dims = vec![items.len() as u64];
        dims.extend_from_slice(&inner);
        let mut a = NdArray::make(DType::Double, &dims, Order::RowMajor, false)?;
        let bytes = a.bytes_mut();

        if inner.is_empty() {
            for (k, it) in items.iter().enumerate() {
                let d = it.as_double()?;
                bytes[k * 8..k * 8 + 8].copy_from_slice(&d.to_le_bytes());
            }
        } else {
            let step = items[0].as_ndarray()?.numel();
            for (k, it) in items.iter().enumerate() {
                let b = it.as_ndarray()?.to_order(Order::RowMajor);
                let nb = b.nbytes();
                bytes[k * step * 8..(k + 1) * step * 8].copy_from_slice(&b.bytes()[..nb]);
            }
        }

        Ok(Value::nd(a))
    }

    /// A key in a flow collection as text. A list or a mapping is its JSON text,
    /// which doubles its quoting with every such key inside a key, and repeats
    /// whatever its aliases stand for: a few hundred bytes could ask for
    /// gigabytes. So the text of all such keys is limited, as the aliases' nodes
    /// are (see `check_expansion`), and a key past it is refused before it is
    /// written.
    fn flow_key(&mut self, v: &Value, line: usize) -> Result<String> {
        if let Value::String(s) = v {
            return Ok(String::from_utf8_lossy(s).into_owned());
        }
        if !(v.is_array() || v.is_object() || v.is_ndarray()) {
            return self.scalar_text(v);
        }
        if !text_fits(v, &mut self.key_room.clone()) {
            return Err(self.bad(
                line,
                "the lists and mappings used as keys take too much text",
            ));
        }
        let r = self.scalar_text(v)?;
        self.key_room = self.key_room.saturating_sub(r.len() as u64);
        Ok(r)
    }

    /// The text of a scalar used as a mapping key or inside a flow collection.
    fn scalar_text(&self, v: &Value) -> Result<String> {
        match v {
            Value::Null => Ok("null".into()),
            Value::Bool(b) => Ok(if *b { "true" } else { "false" }.into()),
            Value::Number(_) | Value::BigNum(_) => {
                let j = JsonWriteOptions {
                    nonfinite: NonFinite::Literal,
                    ..Default::default()
                };
                Ok(json::dump(v, &j)?)
            }
            other => Ok(json::dump(other, &JsonWriteOptions::default())?),
        }
    }
}

impl Parser<'_> {
    /// The node at the current line, nested deeper than `parent` (a block mapping,
    /// a block sequence or an inline value); a missing node (the next line not
    /// deeper) is null.
    pub(crate) fn block(&mut self, parent: i64, depth: usize) -> Result<Value> {
        crate::stack::guard_deep(depth, || self.block_here(parent, depth))
    }

    fn block_here(&mut self, parent: i64, depth: usize) -> Result<Value> {
        if depth > self.o.max_depth {
            return Err(self.bad(self.i, "nested too deeply"));
        }
        self.skip_blank_lines();
        if self.i >= self.end || self.lines[self.i].indent <= parent {
            return Ok(Value::Null);
        }

        let i = self.i;
        let ind = self.lines[i].indent;
        if self.seq_entry(&self.lines[i]) {
            return self.sequence(ind, depth);
        }

        // node properties alone on their line: the node follows on the next lines
        let ce = self.lines[i].ce;
        let mut a = self.lines[i].b;
        let p = self.props(&mut a, ce);

        if a != self.lines[i].b {
            if a >= ce {
                self.i += 1;
                let mut v = self.block(parent, depth + 1)?;
                if v.is_null() && Self::strtag(&p.tag) {
                    v = Value::string(""); // "!!str" with no node: an empty string
                }
                self.remember(&p, &v);
                return Ok(v);
            }
            if self.key_colon(&self.lines[i]).is_none() && !self.qkey(&self.lines[i], a) {
                self.lines[i].b = a; // "&a value" / "!!str value": the inline value after them
                return self.inline_value(parent, &p);
            }
        }

        if self.key_colon(&self.lines[i]).is_some() || self.qkey(&self.lines[i], self.lines[i].b) {
            return self.mapping(ind, depth);
        }

        self.inline_value(parent, &Props::default())
    }

    /// A block sequence at indentation `ind`.
    fn sequence(&mut self, ind: i64, depth: usize) -> Result<Value> {
        let mut items = Vec::new();
        while self.at_item(ind)? {
            self.past_indicator();
            items.push(self.block(ind, depth + 1)?);
        }
        self.pack(items)
    }

    /// A mapping key's text from `s[a..e)`.
    pub(crate) fn key_text(&mut self, line: usize, a: usize, e: usize) -> Result<String> {
        let mut e = e;
        while e > a && (self.s[e - 1] == b' ' || self.s[e - 1] == b'\t') {
            e -= 1;
        }

        if a < e && (self.s[a] == b'"' || self.s[a] == b'\'') {
            let t = String::from_utf8_lossy(&self.s[a..e]).into_owned();
            let mut at = 0usize;
            return self.quoted(&t, &mut at, line);
        }

        if a < e && self.s[a] == b'*' {
            // an alias as the key
            let name = String::from_utf8_lossy(&self.s[a + 1..e]).into_owned();
            let av = self.alias(line, &name)?;
            return self.scalar_key(&av, line);
        }

        if a < e && (self.s[a] == b'&' || self.s[a] == b'!') {
            // "!!str key:", "&a key:": the key after its properties
            let mut b = a;
            let p = self.props(&mut b, e);
            if b < e && b > a {
                let k = self.key_text(line, b, e)?;
                self.remember(&p, &Value::string(&k));
                return Ok(k);
            }
        }

        Ok(String::from_utf8_lossy(&self.s[a..e]).into_owned())
    }

    /// A block mapping at indentation `ind`.
    fn mapping(&mut self, ind: i64, depth: usize) -> Result<Value> {
        let mut m = Members::default();
        let mut merges: Vec<Value> = Vec::new();

        while self.at_entry(ind)? {
            let (key, v) = match self.entry(ind, depth)? {
                Entry::Value(k, v) => (k, v),
                Entry::Below(k) => (k, self.value_below(ind, depth)?),
                Entry::Node(k) => (k, self.block(ind, depth + 1)?),
            };

            if key == "<<" {
                merges.push(v); // merged after the explicit keys (they win)
                continue;
            }

            m.set(key.into(), v); // a repeated key: the last one wins
        }

        // the merged keys first, then the mapping's own (as PyYAML orders them);
        // an own key that was merged keeps the merged key's place
        let mut merged = self.members(&merges)?;
        if merged.list.is_empty() {
            return Ok(Value::map(m.list));
        }

        for (k, val) in m.list {
            merged.set(k, val);
        }

        Ok(Value::map(merged.list))
    }

    /// Whether another entry of the block mapping at indentation `ind` follows.
    pub(crate) fn at_entry(&mut self, ind: i64) -> Result<bool> {
        self.skip_blank_lines();
        if self.i >= self.end || self.lines[self.i].indent != ind {
            if self.i < self.end && self.lines[self.i].indent > ind {
                return Err(self.bad(self.i, "unexpected indentation in a mapping"));
            }
            return Ok(false);
        }
        // a list after "key:" at the same indentation ends the mapping
        Ok(!self.seq_entry(&self.lines[self.i]))
    }

    /// Whether another item of the block sequence at indentation `ind` follows.
    pub(crate) fn at_item(&mut self, ind: i64) -> Result<bool> {
        self.skip_blank_lines();
        if self.i >= self.end
            || self.lines[self.i].indent != ind
            || !self.seq_entry(&self.lines[self.i])
        {
            if self.i < self.end && self.lines[self.i].indent > ind {
                return Err(self.bad(self.i, "unexpected indentation in a list"));
            }
            return Ok(false);
        }
        Ok(true)
    }

    /// Move past the `-`, `?` or `:` of the current line, to the node after it,
    /// on this line or the next ones.
    pub(crate) fn past_indicator(&mut self) {
        let l = &self.lines[self.i];
        let rest = self.skip_blanks(l.b + 1, l.ce);
        if rest >= l.ce {
            self.i += 1; // the node is on the next lines (or null)
            return;
        }
        // read as a node starting at its column
        let l = &mut self.lines[self.i];
        l.b = rest;
        l.indent = (rest - l.start) as i64;
    }

    /// The entry at the current line of the block mapping at indentation `ind`:
    /// its key, and its value when it starts on the key's line or has an anchor.
    pub(crate) fn entry(&mut self, ind: i64, depth: usize) -> Result<Entry> {
        let i = self.i;

        if self.qkey(&self.lines[i], self.lines[i].b) {
            // "? key" (a node, on this line and deeper ones), then an optional
            // ": value" line
            self.past_indicator();
            let kv = self.block(ind, depth + 1)?;
            let key = self.scalar_key(&kv, self.i.saturating_sub(1))?;
            self.skip_blank_lines();
            if self.i < self.end {
                let l = &self.lines[self.i];
                if l.indent == ind && self.colon_at(l.b, l.ce).is_some() {
                    if self.skip_blanks(l.b + 1, l.ce) >= l.ce {
                        return Ok(Entry::Below(key));
                    }
                    self.past_indicator();
                    return Ok(Entry::Node(key));
                }
            }
            return Ok(Entry::Value(key, Value::Null));
        }

        let colon = match self.key_colon(&self.lines[i]) {
            Some(c) => c,
            None => return Err(self.bad(self.i, "a mapping entry without \"key: \"")),
        };
        let key = self.key_text(i, self.lines[i].b, colon)?;
        let mut a = self.skip_blanks(colon + 1, self.lines[i].ce);
        let p = self.props(&mut a, self.lines[i].ce);
        if a < self.lines[i].ce {
            self.lines[i].b = a;
            let v = self.inline_value(ind, &p)?;
            return Ok(Entry::Value(key, v));
        }
        if p.anchor.is_empty() {
            return Ok(Entry::Below(key));
        }
        let v = self.value_below(ind, depth)?;
        self.remember(&p, &v);
        Ok(Entry::Value(key, v))
    }

    /// The members the values of `<<` keys give, each name's first.
    pub(crate) fn merged(&self, merges: &[Value]) -> Result<Vec<(Key, Value)>> {
        Ok(self.members(merges)?.list)
    }

    fn members(&self, merges: &[Value]) -> Result<Members> {
        let mut merged = Members::default();
        for mg in merges {
            let src = match mg {
                Value::Array(a) => &a.items[..],
                _ => std::slice::from_ref(mg),
            };
            for sj in src {
                let Value::Object(sm) = sj else {
                    return Err(self.bad(
                        self.i.saturating_sub(1),
                        "\"<<\" merges a mapping (or a list of them)",
                    ));
                };
                for (k, val) in sm.iter() {
                    if merged.find(k).is_none() {
                        merged.push(k.clone(), val.clone());
                    }
                }
            }
        }
        Ok(merged)
    }

    /// A mapping value on the lines after the current one ("key:" or ":" ends it):
    /// deeper, or a list at the key's indentation, which may follow a line of the
    /// value's properties alone.
    pub(crate) fn value_below(&mut self, ind: i64, depth: usize) -> Result<Value> {
        self.i += 1;
        self.value_here(ind, depth)
    }

    /// As [`value_below`](Self::value_below), from the current line on.
    pub(crate) fn value_here(&mut self, ind: i64, depth: usize) -> Result<Value> {
        self.skip_blank_lines();

        if self.i < self.end && self.lines[self.i].indent > ind {
            let n = self.i;
            let mut a = self.lines[n].b;
            let p = self.props(&mut a, self.lines[n].ce);
            if a >= self.lines[n].ce && a != self.lines[n].b {
                let mut j = n + 1;
                while j < self.end && self.lines[j].blank {
                    j += 1;
                }
                if j < self.end && self.lines[j].indent == ind && self.seq_entry(&self.lines[j]) {
                    self.i = j;
                    let v = self.sequence(ind, depth + 1)?;
                    self.remember(&p, &v);
                    return Ok(v);
                }
            }
        }

        if self.i < self.end
            && self.lines[self.i].indent == ind
            && self.seq_entry(&self.lines[self.i])
        {
            return self.sequence(ind, depth + 1);
        }

        self.block(ind, depth + 1)
    }
}

impl Parser<'_> {
    /// The value at the current line's content (after "key:" or "- "): an alias, a
    /// block scalar, a flow collection (joined with the next lines until its
    /// brackets close), a quoted string, or a plain scalar (continued on deeper
    /// lines); the current line moves past it.
    fn inline_value(&mut self, parent: i64, p0: &Props) -> Result<Value> {
        let i = self.i;
        let (lb, lce, le) = (self.lines[i].b, self.lines[i].ce, self.lines[i].e);
        let mut a = lb;
        let mut p = p0.clone();

        if p.anchor.is_empty() && p.tag.is_empty() {
            p = self.props(&mut a, lce);
        }

        if a >= lce {
            self.i += 1;
            let v = self.block(parent, 1)?;
            self.remember(&p, &v);
            return Ok(v);
        }

        let c = self.s[a];

        if c == b'*' {
            let name = String::from_utf8_lossy(&self.s[a + 1..lce]).into_owned();
            self.i += 1;
            return self.alias(self.i - 1, &name);
        }

        if c == b'|' || c == b'>' {
            let v = Value::string(self.block_scalar(parent, a)?);
            self.remember(&p, &v);
            return Ok(v);
        }

        if c == b'[' || c == b'{' {
            let line = self.i;
            let mut t = String::from_utf8_lossy(&self.s[a..lce]).into_owned();
            self.i += 1;

            // the brackets may close on a later line
            let mut open = Open::default();
            open.brackets(t.as_bytes());
            while !open.balanced() && self.i < self.end {
                if !self.lines[self.i].blank {
                    let n = self.i;
                    t.push('\n');
                    t.push_str(&String::from_utf8_lossy(
                        &self.s[self.lines[n].b..self.lines[n].ce],
                    ));
                    open.brackets(t.as_bytes());
                }
                self.i += 1;
            }

            let mut at = 0usize;
            let v = self.flow(&t, &mut at, line, 0)?;
            at = Self::skip_ws(&t, at);
            if at < t.len() {
                return Err(self.bad(line, "unexpected text after a flow collection"));
            }
            self.remember(&p, &v);
            return Ok(v);
        }

        if c == b'"' || c == b'\'' {
            let line = self.i;
            let mut t = String::from_utf8_lossy(&self.s[a..le]).into_owned();
            self.i += 1;

            // a quoted string may continue on the next lines (quoted() folds the
            // line breaks)
            let mut open = Open::default();
            while !open.closed_quote(t.as_bytes()) && self.i < self.end {
                let n = self.i;
                t.push('\n');
                t.push_str(&String::from_utf8_lossy(
                    &self.s[self.lines[n].b..self.lines[n].e],
                ));
                self.i += 1;
            }

            let mut at = 0usize;
            let s = self.quoted(&t, &mut at, line)?;
            at = Self::skip_ws(&t, at);
            if at < t.len() && t.as_bytes()[at] != b'#' {
                return Err(self.bad(line, "unexpected text after a quoted string"));
            }
            let v = Value::string(s);
            self.remember(&p, &v);
            return Ok(v);
        }

        // a plain scalar, continued on deeper lines (a line break folds to a space,
        // empty lines to newlines)
        let mut t = String::from_utf8_lossy(&self.s[a..lce]).into_owned();
        self.i += 1;

        while self.i < self.end {
            let n = self.i;
            if self.lines[n].blank {
                let mut k = self.i;
                while k < self.end && self.lines[k].blank {
                    k += 1;
                }
                if k < self.end
                    && self.lines[k].indent > parent
                    && self.key_colon(&self.lines[k]).is_none()
                {
                    for _ in self.i..k {
                        t.push('\n');
                    }
                    self.i = k;
                    continue;
                }
                break;
            }

            // (a deeper "- x" continues the text: it is no list there)
            if self.lines[n].indent <= parent || self.key_colon(&self.lines[n]).is_some() {
                break;
            }

            t.push('\n');
            t.push_str(&String::from_utf8_lossy(
                &self.s[self.lines[n].b..self.lines[n].ce],
            ));
            self.i += 1;
        }

        let t = Self::fold_plain(&t);
        let v = if Self::strtag(&p.tag) {
            self.tagged(&p, Value::string(t.clone()), true, &t)
        } else {
            self.tagged(&p, resolve_plain(&t, self.o), true, &t)
        };
        self.remember(&p, &v);
        Ok(v)
    }

    /// A literal (`|`) or folded (`>`) block scalar: its header at `a` on the
    /// current line, its lines deeper than `parent`.
    fn block_scalar(&mut self, parent: i64, a: usize) -> Result<String> {
        let line = self.i;
        let folded = self.s[a] == b'>';
        let mut chomp = 0u8;
        let mut explicit_indent = 0i32;

        for k in a + 1..self.lines[line].ce {
            let c = self.s[k];
            if c == b'+' || c == b'-' {
                chomp = c;
            } else if c.is_ascii_digit() && c != b'0' {
                explicit_indent = (c - b'0') as i32;
            } else if c != b' ' && c != b'\t' {
                return Err(self.bad(line, "unexpected text after a block scalar's indicator"));
            }
        }

        self.i += 1;
        // its indentation: given, or that of its first non-blank line
        let mut ind = if explicit_indent != 0 {
            std::cmp::max(parent, 0) + explicit_indent as i64
        } else {
            -1
        };
        let mut rows: Vec<String> = Vec::new();
        let mut tabind = false; // (content indented by tabs, which YAML does not allow: read leniently)

        while self.i < self.end {
            let n = self.i;
            // the indentation is spaces only: a tab after it is content
            let w = self.lines[n].e - self.lines[n].start;
            let mut sp = 0usize;
            while sp < w && self.s[self.lines[n].start + sp] == b' ' {
                sp += 1;
            }
            let mut lind = sp as i64;
            let mut empty = sp == w; // nothing but spaces (a comment here is content)

            if tabind {
                lind = self.lines[n].indent;
                empty = self.lines[n].b >= self.lines[n].e;
            }

            if empty {
                // (spaces beyond the indentation are content)
                rows.push(if ind >= 0 && w > ind as usize {
                    String::from_utf8_lossy(
                        &self.s[self.lines[n].start + ind as usize..self.lines[n].start + w],
                    )
                    .into_owned()
                } else {
                    String::new()
                });
                self.i += 1;
                continue;
            }

            if ind < 0 {
                if lind <= parent
                    && self.lines[n].indent > parent
                    && self.lines[n].b < self.lines[n].e
                {
                    tabind = true;
                    lind = self.lines[n].indent;
                }
                if lind <= parent {
                    break;
                }
                ind = lind;
            }

            if lind < ind {
                break;
            }

            rows.push(
                String::from_utf8_lossy(
                    &self.s[self.lines[n].start + ind as usize..self.lines[n].e],
                )
                .into_owned(),
            );
            self.i += 1;
        }

        // trailing empty lines belong to the scalar only for keep (+)
        let mut used = rows.len();
        while used > 0 && rows[used - 1].is_empty() {
            used -= 1;
        }

        // lines after the scalar that were blank: give them back to the document
        let mut r = String::new();

        if folded {
            // a line break between two text lines folds to a space, or goes when
            // empty lines follow it (each a newline); it stays around more-indented
            // lines
            let mut empties = 0usize;
            let mut prev = -1i32; // the last text line: -1 none, 0 normal, 1 more-indented
            for row in &rows[..used] {
                if row.is_empty() {
                    empties += 1;
                    continue;
                }
                let more = row.as_bytes()[0] == b' ' || row.as_bytes()[0] == b'\t';
                if prev < 0 {
                    for _ in 0..empties {
                        r.push('\n');
                    }
                } else if prev == 0 && !more {
                    if empties > 0 {
                        for _ in 0..empties {
                            r.push('\n');
                        }
                    } else {
                        r.push(' ');
                    }
                } else {
                    for _ in 0..empties + 1 {
                        r.push('\n');
                    }
                }
                r.push_str(row);
                empties = 0;
                prev = i32::from(more);
            }
        } else {
            for (k, row) in rows[..used].iter().enumerate() {
                if k > 0 {
                    r.push('\n');
                }
                r.push_str(row);
            }
        }

        if chomp != b'-' && used > 0 {
            r.push('\n');
        }
        if chomp == b'+' {
            for _ in 0..rows.len() - used {
                r.push('\n');
            }
        }

        Ok(r)
    }
}

/// How far the end of a flow collection or a quoted string has been looked for
/// in its text, which grows by a line at a time.
#[derive(Default)]
struct Open {
    k: usize,
    depth: i32,
    q: u8,
}

impl Open {
    /// Whether the quoted string `b` is closed.
    fn closed_quote(&mut self, b: &[u8]) -> bool {
        let q = b[0];
        self.k = self.k.max(1);
        while self.k < b.len() {
            let k = self.k;
            if q == b'"' && b[k] == b'\\' {
                self.k += 1;
            } else if b[k] == q {
                if q == b'\'' && k + 1 < b.len() && b[k + 1] == b'\'' {
                    self.k += 1;
                } else {
                    return true;
                }
            }
            self.k += 1;
        }
        false
    }

    /// Whether every bracket seen is closed.
    fn balanced(&self) -> bool {
        self.depth <= 0
    }

    /// Count the brackets of a flow collection's text `b` (quotes skipped).
    fn brackets(&mut self, b: &[u8]) {
        while self.k < b.len() {
            let k = self.k;
            let c = b[k];
            if self.q != 0 {
                if self.q == b'"' && c == b'\\' {
                    self.k += 1;
                } else if c == self.q {
                    self.q = 0;
                }
                self.k += 1;
                continue;
            }
            if (c == b'"' || c == b'\'')
                && (k == 0 || matches!(b[k - 1], b' ' | b'\t' | b'\n' | b'[' | b'{' | b',' | b':'))
            {
                self.q = c; // (an apostrophe inside a plain scalar opens nothing)
            } else if c == b'[' || c == b'{' {
                self.depth += 1;
            } else if c == b']' || c == b'}' {
                self.depth -= 1;
            }
            self.k += 1;
        }
    }
}

impl Parser<'_> {
    fn skip_ws(t: &str, mut k: usize) -> usize {
        let b = t.as_bytes();
        while k < b.len() && matches!(b[k], b' ' | b'\t' | b'\n' | b'\r') {
            k += 1;
        }
        k
    }

    /// A single- or double-quoted string at `t[at]` (`at` moves past it).
    fn quoted(&self, t: &str, pos: &mut usize, line: usize) -> Result<String> {
        let b = t.as_bytes();
        let mut at = *pos;
        let q = b[at];
        at += 1;
        let mut r = String::new();
        let mut hard = 0usize; // r up to here may not lose trailing blanks (escapes)

        loop {
            if at >= b.len() {
                return Err(self.bad(line, "an unterminated quoted string"));
            }
            let c = b[at];
            at += 1;

            if c == b'\n' {
                // a line break in a multi-line string: the blanks around it go; one
                // break folds to a space, n breaks to n - 1 newlines
                while r.len() > hard
                    && (r.as_bytes()[r.len() - 1] == b' ' || r.as_bytes()[r.len() - 1] == b'\t')
                {
                    r.pop();
                }
                let f = Self::fold_breaks(t, &mut at);
                r.push_str(&f);
                continue;
            }

            if q == b'\'' {
                if c == b'\'' {
                    if at < b.len() && b[at] == b'\'' {
                        r.push('\'');
                        at += 1;
                        continue;
                    }
                    *pos = at;
                    return Ok(r);
                }
                push_char(&mut r, t, c, &mut at);
                continue;
            }

            if c == b'"' {
                *pos = at;
                return Ok(r);
            }

            if c != b'\\' {
                push_char(&mut r, t, c, &mut at);
                continue;
            }

            if at >= b.len() {
                return Err(self.bad(line, "an unterminated escape"));
            }
            let e = b[at];
            at += 1;
            let mut hex = 0u32;

            if e == b'\n' {
                let f = Self::fold_breaks(t, &mut at); // an escaped line break: joined
                if f != " " {
                    r.push_str(&f);
                }
                hard = r.len();
                continue;
            }

            match e {
                b'0' => r.push('\0'),
                b'a' => r.push('\u{7}'),
                b'b' => r.push('\u{8}'),
                b't' | b'\t' => r.push('\t'),
                b'n' => r.push('\n'),
                b'v' => r.push('\u{B}'),
                b'f' => r.push('\u{C}'),
                b'r' => r.push('\r'),
                b'e' => r.push('\u{1B}'),
                b' ' => r.push(' '),
                b'"' => r.push('"'),
                b'/' => r.push('/'),
                b'\\' => r.push('\\'),
                b'N' => put_utf8(&mut r, 0x85),
                b'_' => put_utf8(&mut r, 0xA0),
                b'L' => put_utf8(&mut r, 0x2028),
                b'P' => put_utf8(&mut r, 0x2029),
                b'x' => hex = 2,
                b'u' => hex = 4,
                b'U' => hex = 8,
                _ => return Err(self.bad(line, &format!("an unknown escape: \\{}", e as char))),
            }

            if hex != 0 {
                if at + hex as usize > b.len() {
                    return Err(self.bad(line, "a truncated escape"));
                }
                let mut cp = 0u32;
                for _ in 0..hex {
                    let h = b[at];
                    at += 1;
                    let Some(d) = char::from(h).to_digit(16) else {
                        return Err(self.bad(line, "a bad hex digit in an escape"));
                    };
                    cp = cp * 16 + d;
                }

                // a UTF-16 surrogate pair
                if hex == 4
                    && (0xD800..=0xDBFF).contains(&cp)
                    && at + 6 <= b.len()
                    && b[at] == b'\\'
                    && b[at + 1] == b'u'
                {
                    // (from the bytes: the 4 after "\\u" may end inside a multi-byte character)
                    let lo = std::str::from_utf8(&b[at + 2..at + 6])
                        .ok()
                        .and_then(|h| u32::from_str_radix(h, 16).ok())
                        .unwrap_or(0);
                    if (0xDC00..=0xDFFF).contains(&lo) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        at += 6;
                    }
                }

                if hex > 2 && ((0xD800..=0xDFFF).contains(&cp) || cp > 0x10FFFF) {
                    cp = 0xFFFD; // an unpaired surrogate (or no code point) has no UTF-8 form
                }

                if hex == 2 {
                    // \xHH: the byte (jsonlab's reading)
                    r.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                } else {
                    put_utf8(&mut r, cp);
                }
            }

            hard = r.len();
        }
    }

    /// A plain scalar's lines (joined by `\n`) folded: the blanks around each
    /// break go.
    fn fold_plain(t: &str) -> String {
        if !t.contains('\n') {
            return t.to_string();
        }
        let b = t.as_bytes();
        let mut r = String::with_capacity(t.len());
        let mut at = 0usize;
        while at < b.len() {
            let c = b[at];
            at += 1;
            if c != b'\n' {
                push_char(&mut r, t, c, &mut at);
                continue;
            }
            while !r.is_empty()
                && (r.as_bytes()[r.len() - 1] == b' ' || r.as_bytes()[r.len() - 1] == b'\t')
            {
                r.pop();
            }
            let f = Self::fold_breaks(t, &mut at);
            r.push_str(&f);
        }
        r
    }

    /// The folding of a line break just before `t[at]`, with the blanks and
    /// further breaks after it (`at` moves past them): one break is a space, n
    /// breaks are n - 1 newlines.
    fn fold_breaks(t: &str, pos: &mut usize) -> String {
        let b = t.as_bytes();
        let mut n = 1usize;
        let mut at = *pos;
        while at < b.len() && matches!(b[at], b'\n' | b' ' | b'\t' | b'\r') {
            n += usize::from(b[at] == b'\n');
            at += 1;
        }
        *pos = at;
        if n == 1 {
            " ".into()
        } else {
            "\n".repeat(n - 1)
        }
    }
}

impl Parser<'_> {
    /// A flow node at `t[at]`: `[..]`, `{..}`, a quoted or plain scalar, an alias.
    fn flow(&mut self, t: &str, pos: &mut usize, line: usize, depth: usize) -> Result<Value> {
        crate::stack::guard_deep(depth, || self.flow_here(t, pos, line, depth))
    }

    fn flow_here(&mut self, t: &str, pos: &mut usize, line: usize, depth: usize) -> Result<Value> {
        if depth > self.o.max_depth {
            return Err(self.bad(line, "nested too deeply"));
        }
        let b = t.as_bytes();
        let mut at = Self::skip_ws(t, *pos);

        if at + 1 < b.len() && b[at] == b'?' && matches!(b[at + 1], b' ' | b'\t' | b'\n') {
            at = Self::skip_ws(t, at + 1); // "? key" in a flow collection: an explicit key
        }

        if at >= b.len() {
            return Err(self.bad(line, "a flow collection ends early"));
        }

        // properties
        let mut p = Props::default();
        while at < b.len() && (b[at] == b'&' || b[at] == b'!') {
            let k = Self::prop_end(b, at, b.len());
            let name = String::from_utf8_lossy(&t.as_bytes()[at + 1..k]).into_owned();
            if b[at] == b'&' {
                p.anchor = name;
            } else {
                p.tag = name;
                if p.tag.is_empty() {
                    p.tag = "!".into();
                }
            }
            at = Self::skip_ws(t, k);
        }

        let c = if at < b.len() { b[at] } else { b',' };
        let v;

        if c == b'[' {
            at += 1;
            let mut items = Vec::new();
            loop {
                at = Self::skip_ws(t, at);
                if at < b.len() && b[at] == b']' {
                    at += 1;
                    break;
                }
                let mut x = self.flow(t, &mut at, line, depth + 1)?;
                at = Self::skip_ws(t, at);

                // "[a: 1]": a one-pair mapping inside a flow sequence
                if at < b.len() && b[at] == b':' {
                    at += 1;
                    let y = self.flow_value_after_colon(t, &mut at, line, depth + 1)?;
                    let key = self.flow_key(&x, line)?;
                    x = Value::map(vec![(key, y)]);
                    at = Self::skip_ws(t, at);
                }

                items.push(x);

                if at < b.len() && b[at] == b',' {
                    at += 1;
                    continue;
                }
                if at < b.len() && b[at] == b']' {
                    at += 1;
                    break;
                }
                return Err(self.bad(line, "',' or ']' was expected in a flow sequence"));
            }
            v = self.pack(items)?;
        } else if c == b'{' {
            at += 1;
            let mut m = Vec::new();
            loop {
                at = Self::skip_ws(t, at);
                if at < b.len() && b[at] == b'}' {
                    at += 1;
                    break;
                }
                let k = self.flow(t, &mut at, line, depth + 1)?;
                let key = self.flow_key(&k, line)?;
                at = Self::skip_ws(t, at);
                let mut val = Value::Null;
                if at < b.len() && b[at] == b':' {
                    at += 1;
                    val = self.flow_value_after_colon(t, &mut at, line, depth + 1)?;
                    at = Self::skip_ws(t, at);
                }
                m.push((key, val));

                if at < b.len() && b[at] == b',' {
                    at += 1;
                    continue;
                }
                if at < b.len() && b[at] == b'}' {
                    at += 1;
                    break;
                }
                return Err(self.bad(line, "',' or '}' was expected in a flow mapping"));
            }
            v = Value::map(m);
        } else if c == b'"' || c == b'\'' {
            let s = self.quoted(t, &mut at, line)?;
            v = Value::string(s);
        } else if c == b'*' {
            let mut k = at + 1;
            while k < b.len() && !matches!(b[k], b' ' | b'\t' | b',' | b']' | b'}') {
                k += 1;
            }
            let name = String::from_utf8_lossy(&t.as_bytes()[at + 1..k]).into_owned();
            v = self.alias(line, &name)?;
            at = k;
        } else {
            // a plain scalar: up to ',', ']' or '}' or ": " (or ':' before an
            // indicator or the end)
            let mut k = at;
            while k < b.len() {
                let d = b[k];
                if d == b',' || d == b']' || d == b'}' {
                    break;
                }
                if d == b':'
                    && (k + 1 >= b.len() || matches!(b[k + 1], b' ' | b'\t' | b',' | b']' | b'}'))
                {
                    break;
                }
                if d == b'#' && k > at && matches!(b[k - 1], b' ' | b'\t' | b'\n') {
                    break;
                }
                k += 1;
            }
            let mut e = k;
            while e > at && matches!(b[e - 1], b' ' | b'\t' | b'\n') {
                e -= 1;
            }
            let s = Self::fold_plain(&t[at..e]);
            at = k;
            v = if Self::strtag(&p.tag) {
                self.tagged(&p, Value::string(s.clone()), true, &s)
            } else {
                self.tagged(&p, resolve_plain(&s, self.o), true, &s)
            };
        }

        self.remember(&p, &v);
        *pos = at;
        Ok(v)
    }

    fn flow_value_after_colon(
        &mut self,
        t: &str,
        pos: &mut usize,
        line: usize,
        depth: usize,
    ) -> Result<Value> {
        let at = Self::skip_ws(t, *pos);
        if at >= t.len() || matches!(t.as_bytes()[at], b',' | b'}' | b']') {
            *pos = at;
            return Ok(Value::Null); // "{a: }": null
        }
        self.flow(t, pos, line, depth)
    }
}

// ----------------------------------------------------------------------
// Writing
// ----------------------------------------------------------------------

/// Whether YAML 1.1 readers (PyYAML, libyaml's resolvers) take plain `s` as
/// something other than a string: booleans, nulls, ints (0b, 0o, 017, 1_000,
/// base 60), floats, timestamps, `<<` and `=` — the resolvers' regular
/// expression, matched by hand one group of alternatives at a time, as C++
/// jdai's `yaml11_typed`:
///
/// ```text
/// [-+]?0b[0-1_]+ | [-+]?0[0-7_]+ | [-+]?(?:0|[1-9][0-9_]*) | [-+]?0x[0-9a-fA-F_]+
/// | [-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+ | [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?
/// | \.[0-9][0-9_]*(?:[eE][-+][0-9]+)? | [-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*
/// | [-+]?\.(?:inf|Inf|INF) | \.(?:nan|NaN|NAN)
/// | [0-9]{4}-[0-9][0-9]?-[0-9][0-9]?(?:(?:[Tt]|[ \t]+)[0-9][0-9]?:[0-9][0-9]:[0-9][0-9]
///   (?:\.[0-9]*)?(?:[ \t]*(?:Z|[-+][0-9][0-9]?(?::[0-9][0-9])?))?)? | << | =
/// ```
fn yaml11_typed(s: &str) -> bool {
    let c = match s.as_bytes().first() {
        Some(&c) => c,
        None => return false,
    };
    if !(c.is_ascii_digit() || c == b'+' || c == b'-' || c == b'.' || c == b'<' || c == b'=') {
        return false;
    }
    s == "<<"
        || s == "="
        || yaml11_int(s.as_bytes())
        || yaml11_base60(s.as_bytes())
        || yaml11_float(s)
        || yaml11_timestamp(s.as_bytes())
}

/// The yaml11_typed matchers' cursor over one string.
struct Scan11<'a> {
    b: &'a [u8],
    k: usize,
}

impl Scan11<'_> {
    fn end(&self) -> bool {
        self.k == self.b.len()
    }

    fn is(&self, c: u8) -> bool {
        self.b.get(self.k) == Some(&c)
    }

    fn digit(&self) -> bool {
        self.b.get(self.k).is_some_and(|c| c.is_ascii_digit())
    }

    fn eat(&mut self, c: u8) -> bool {
        let hit = self.is(c);
        if hit {
            self.k += 1;
        }
        hit
    }

    fn sign(&mut self) -> bool {
        self.eat(b'+') || self.eat(b'-')
    }

    /// `[0-9_]*`
    fn digits_(&mut self) {
        while self.digit() || self.is(b'_') {
            self.k += 1;
        }
    }

    /// A run of digits: its length.
    fn run(&mut self) -> usize {
        let k0 = self.k;
        while self.digit() {
            self.k += 1;
        }
        self.k - k0
    }

    /// `(:[0-5]?[0-9])+`
    fn base60(&mut self) -> bool {
        let mut any = false;
        while self.eat(b':') {
            let k0 = self.k;
            let n = self.run();
            if !(n == 1 || (n == 2 && self.b[k0] <= b'5')) {
                return false;
            }
            any = true;
        }
        any
    }

    /// `([eE][-+][0-9]+)?` then the end.
    fn exponent_end(&mut self) -> bool {
        // (the sign and digits are read only after an e)
        if (self.eat(b'e') || self.eat(b'E')) && (!self.sign() || self.run() == 0) {
            return false;
        }
        self.end()
    }
}

/// `[-+]?0b[0-1_]+`, `[-+]?0[0-7_]+`, `[-+]?(?:0|[1-9][0-9_]*)` or `[-+]?0x[0-9a-fA-F_]+`.
fn yaml11_int(b: &[u8]) -> bool {
    let mut c = Scan11 { b, k: 0 };
    c.sign();
    if c.eat(b'0') {
        if c.end() {
            return true;
        }
        let ok: fn(u8) -> bool = match b[c.k] {
            b'b' => {
                c.k += 1;
                |x| x == b'0' || x == b'1' || x == b'_'
            }
            b'x' => {
                c.k += 1;
                |x| x.is_ascii_hexdigit() || x == b'_'
            }
            _ => |x| (b'0'..=b'7').contains(&x) || x == b'_',
        };
        return !c.end() && b[c.k..].iter().all(|&x| ok(x));
    }
    if !c.digit() {
        return false;
    }
    c.digits_();
    c.end()
}

/// The base-60 integer `[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+` or float
/// `[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*`.
fn yaml11_base60(b: &[u8]) -> bool {
    let mut c = Scan11 { b, k: 0 };
    c.sign();
    if !c.digit() {
        return false;
    }
    let lead0 = b[c.k] == b'0';
    c.digits_();
    if !c.base60() {
        return false;
    }
    if c.end() {
        return !lead0;
    }
    if !c.eat(b'.') {
        return false;
    }
    c.digits_();
    c.end()
}

/// `[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?`, `\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?`,
/// `[-+]?\.(?:inf|Inf|INF)` or `\.(?:nan|NaN|NAN)`.
fn yaml11_float(s: &str) -> bool {
    let mut c = Scan11 {
        b: s.as_bytes(),
        k: 0,
    };
    let signed = c.sign();
    if c.eat(b'.') {
        let rest = &s[c.k..];
        if matches!(rest, "inf" | "Inf" | "INF") {
            return true;
        }
        if matches!(rest, "nan" | "NaN" | "NAN") {
            return !signed;
        }
        if signed || !c.digit() {
            return false;
        }
        c.digits_();
        return c.exponent_end();
    }
    if !c.digit() {
        return false;
    }
    c.digits_();
    if !c.eat(b'.') {
        return false;
    }
    c.digits_();
    c.exponent_end()
}

/// `[0-9]{4}-[0-9][0-9]?-[0-9][0-9]?` and an optional time:
/// `(?:[Tt]|[ \t]+)[0-9][0-9]?:[0-9][0-9]:[0-9][0-9](?:\.[0-9]*)?(?:[ \t]*(?:Z|[-+][0-9][0-9]?(?::[0-9][0-9])?))?`
fn yaml11_timestamp(b: &[u8]) -> bool {
    let mut c = Scan11 { b, k: 0 };
    let one_or_two = |n: usize| n == 1 || n == 2;
    if c.run() != 4 || !c.eat(b'-') || !one_or_two(c.run()) || !c.eat(b'-') || !one_or_two(c.run())
    {
        return false;
    }
    if c.end() {
        return true;
    }
    if !c.eat(b'T') && !c.eat(b't') {
        if !c.is(b' ') && !c.is(b'\t') {
            return false;
        }
        while c.is(b' ') || c.is(b'\t') {
            c.k += 1;
        }
    }
    if !one_or_two(c.run()) || !c.eat(b':') || c.run() != 2 || !c.eat(b':') || c.run() != 2 {
        return false;
    }
    if c.eat(b'.') {
        c.run();
    }
    if c.end() {
        return true;
    }
    // (spaces only before a zone)
    while c.is(b' ') || c.is(b'\t') {
        c.k += 1;
    }
    if c.eat(b'Z') {
        return c.end();
    }
    if !c.sign() || !one_or_two(c.run()) {
        return false;
    }
    if c.eat(b':') && c.run() != 2 {
        return false;
    }
    c.end()
}

/// Whether `s` can be written as a plain scalar: it reads back as the same string
/// (to this reader, jsonlab's and YAML 1.1 readers), and no character in it is
/// taken as YAML syntax.
fn plain_ok(s: &str) -> bool {
    if s.is_empty() || s.starts_with(' ') || s.ends_with(' ') || s.ends_with(':') {
        return false;
    }
    if "-?:,[]{}#&*!|>'\"%@`".contains(s.as_bytes()[0] as char) {
        return false;
    }
    let b = s.as_bytes();
    for k in 0..b.len() {
        let c = b[k];
        if c < 0x20 || c == 0x7F {
            return false;
        }
        if c == b':' && k + 1 < b.len() && (b[k + 1] == b' ' || b[k + 1] == b'\t') {
            return false;
        }
        if c == b'#' && k > 0 && (b[k - 1] == b' ' || b[k - 1] == b'\t') {
            return false;
        }
    }
    reads_as_string(s) && !yaml11_typed(s)
}

/// Appends the character whose first byte `c` is `t[*at - 1]`: an ASCII byte
/// as it is, a multi-byte one whole (`at` moves past it). Pushing `c as char`
/// would read each byte of a UTF-8 sequence as a Latin-1 character ("é" as
/// "Ã©").
fn push_char(r: &mut String, t: &str, c: u8, at: &mut usize) {
    if c < 0x80 {
        r.push(c as char);
        return;
    }
    let start = *at - 1;
    match t.get(start..).and_then(|s| s.chars().next()) {
        Some(ch) => {
            r.push(ch);
            *at = start + ch.len_utf8();
        }
        None => r.push('\u{FFFD}'), // not at a character's start: cannot happen for a &str walked this way
    }
}

/// A double-quoted scalar.
fn quote(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\0' => out.push_str("\\0"),
            _ => {
                if c < ' ' || c == '\u{7f}' {
                    out.push_str(&format!("\\x{:02x}", c as u32));
                } else {
                    out.push(c); // a non-ASCII character as its UTF-8, as C++ jdai
                }
            }
        }
    }
    out.push('"');
}

/// NaN, Infinity and -Infinity (the JSON writer's literals) as `.nan`, `.inf`
/// and `-.inf`.
fn yaml_numbers(json: &str) -> String {
    if !json.contains('N') && !json.contains('I') {
        return json.to_string();
    }
    let mut r = String::with_capacity(json.len());
    let b = json.as_bytes();
    let mut k = 0usize;
    while k < b.len() {
        if json[k..].starts_with("NaN") {
            r.push_str(".nan");
            k += 3;
        } else if json[k..].starts_with("Infinity") {
            r.push_str(".inf");
            k += 8;
        } else {
            let c = b[k];
            k += 1;
            push_char(&mut r, json, c, &mut k);
        }
    }
    r
}

/// How a value is written: inline (scalars, empty containers, 1-D arrays), or as
/// a block.
#[derive(PartialEq, Clone, Copy)]
enum BlockKind {
    Inline,
    Map,
    Seq,
}

struct YamlWriter<'a> {
    out: String,
    j: JsonWriteOptions,
    step: usize,
    _o: &'a YamlWriteOptions,
}

impl YamlWriter<'_> {
    fn new(o: &YamlWriteOptions) -> YamlWriter<'_> {
        let j = JsonWriteOptions {
            nonfinite: NonFinite::Literal,
            float_digits: o.float_digits,
            float_point: o.float_point,
            ..Default::default()
        };
        YamlWriter {
            out: String::new(),
            j,
            step: std::cmp::max(1, o.indent) as usize,
            _o: o,
        }
    }

    fn root(&mut self, v: &Value) -> Result<()> {
        match self.block_kind(v)? {
            BlockKind::Map => self.members(v, 0, false),
            BlockKind::Seq => self.items(v, 0, false),
            BlockKind::Inline => {
                self.out.push_str(&self.inline_text(v)?);
                self.out.push('\n');
                Ok(())
            }
        }
    }

    fn pad(&mut self, n: usize) {
        for _ in 0..n {
            self.out.push(' ');
        }
    }

    /// How `v` is written: inline, or as a block.
    fn block_kind(&self, v: &Value) -> Result<BlockKind> {
        if v.is_object() {
            return Ok(if v.as_object()?.is_empty() {
                BlockKind::Inline
            } else {
                BlockKind::Map
            });
        }
        if v.is_array() {
            // a list of scalars (numbers, booleans, nulls) on one line, as a numeric
            // array is
            let items = v.as_array()?;
            return Ok(if items.is_empty() || Self::scalar_row(v)? {
                BlockKind::Inline
            } else {
                BlockKind::Seq
            });
        }
        if let Value::Nd(a) = v {
            return Ok(
                if a.dims.len() >= 2
                    && a.numel() > 0
                    && !(a.dtype == DType::Char && a.dims.len() == 1)
                {
                    BlockKind::Seq
                } else {
                    BlockKind::Inline
                },
            );
        }
        Ok(BlockKind::Inline)
    }

    /// A list of numbers, booleans and nulls only.
    fn scalar_row(v: &Value) -> Result<bool> {
        for it in v.as_array()? {
            if !matches!(
                it.kind(),
                Kind::Number | Kind::Bool | Kind::Null | Kind::BigNum
            ) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn key_text(&self, k: &Key) -> Result<String> {
        // YAML is a text serialization: a key that is not UTF-8 cannot be
        // represented in it, so its bytes are converted lossily here (string
        // values are handled the same way below).
        let k = k.to_str_lossy();

        if plain_ok(&k) {
            return Ok(k.into_owned());
        }

        let mut r = String::new();
        quote(&mut r, &k);
        Ok(r)
    }

    /// A scalar, an empty container or a 1-D array on one line.
    fn inline_text(&self, v: &Value) -> Result<String> {
        match v {
            Value::Null => Ok("null".into()),
            Value::Bool(b) => Ok(if *b { "true" } else { "false" }.into()),
            Value::Number(_) | Value::BigNum(_) => Ok(yaml_numbers(&json::dump(v, &self.j)?)),
            Value::String(s) => {
                let s = String::from_utf8_lossy(s);
                if plain_ok(&s) {
                    Ok(s.into_owned())
                } else {
                    let mut r = String::new();
                    quote(&mut r, &s);
                    Ok(r)
                }
            }
            Value::Array(items) => {
                if items.items.is_empty() {
                    return Ok("[]".into());
                }
                let mut r = String::from("[");
                for (k, it) in items.items.iter().enumerate() {
                    if k > 0 {
                        r.push_str(", ");
                    }
                    r.push_str(&self.inline_text(it)?);
                }
                r.push(']');
                Ok(r)
            }
            // (a non-empty object is written as a block, so this is the empty one)
            Value::Object(_) => Ok("{}".into()),
            Value::Nd(a) => {
                if a.dtype == DType::Char && a.dims.len() == 1 {
                    let s = String::from_utf8_lossy(a.bytes()).into_owned();
                    return self.inline_text(&Value::string(s));
                }
                if a.numel() == 0 {
                    return Ok("[]".into());
                }
                Ok(Self::flow_row(&json::dump(v, &self.j)?))
            }
            Value::Ext(_) => Ok(yaml_numbers(&json::dump(v, &self.j)?)),
        }
    }

    /// A JSON array of numbers as a YAML flow row: ", " between the items.
    fn flow_row(json: &str) -> String {
        let mut r = String::with_capacity(json.len() + json.len() / 4);
        for c in json.chars() {
            r.push(c);
            if c == ',' {
                r.push(' ');
            }
        }
        yaml_numbers(&r)
    }

    /// After "key:" or "- " at column `col`: the value, inline or as a block below.
    fn value_after(&mut self, v: &Value, col: usize, in_seq: bool) -> Result<()> {
        let k = self.block_kind(v)?;
        if k == BlockKind::Inline {
            self.out.push(' ');
            self.out.push_str(&self.inline_text(v)?);
            self.out.push('\n');
            return Ok(());
        }
        if in_seq {
            // "- key: v" and "- - item": the first entry on the dash's line, the
            // others under it
            self.out.push(' ');
            if k == BlockKind::Map {
                self.members(v, col + 2, true)?;
            } else {
                self.items(v, col + 2, true)?;
            }
            return Ok(());
        }
        self.out.push('\n');
        if k == BlockKind::Map {
            self.members(v, col + self.step, false)?;
        } else {
            self.items(v, col + self.step, false)?;
        }
        Ok(())
    }

    fn members(&mut self, v: &Value, col: usize, first_inline: bool) -> Result<()> {
        crate::stack::guard(|| self.members_here(v, col, first_inline))
    }

    fn members_here(&mut self, v: &Value, col: usize, first_inline: bool) -> Result<()> {
        let m = v.as_object()?.to_vec();
        for (k, (key, val)) in m.iter().enumerate() {
            if k > 0 || !first_inline {
                self.pad(col);
            }
            self.out.push_str(&self.key_text(key)?);
            self.out.push(':');
            self.value_after(val, col, false)?;
        }
        Ok(())
    }

    fn items(&mut self, v: &Value, col: usize, first_inline: bool) -> Result<()> {
        crate::stack::guard(|| self.items_here(v, col, first_inline))
    }

    fn items_here(&mut self, v: &Value, col: usize, first_inline: bool) -> Result<()> {
        if let Value::Nd(a) = v {
            return self.rows(a, col, first_inline);
        }
        let it = v.as_array()?.to_vec();
        for (k, item) in it.iter().enumerate() {
            if k > 0 || !first_inline {
                self.pad(col);
            }
            self.out.push('-');
            self.value_after(item, col, true)?;
        }
        Ok(())
    }

    /// An N-D array as a block of its rows ("- [1, 2, 3]"), nested for N > 2.
    fn rows(&mut self, a0: &NdArray, col: usize, first_inline: bool) -> Result<()> {
        let a = if a0.order == Order::RowMajor || a0.order_free() {
            a0.clone()
        } else {
            a0.to_order(Order::RowMajor)
        };
        let json = json::dump(&Value::nd(a.clone()), &self.j)?;
        // the top-level items of the JSON text "[[...],[...]]"
        let mut parts: Vec<String> = Vec::new();
        let mut depth = 0i32;
        let mut from = 1usize;
        for (k, c) in json.bytes().enumerate() {
            if c == b'[' {
                depth += 1;
            } else if c == b']' {
                depth -= 1;
                if depth == 0 {
                    parts.push(json[from..k].to_string());
                }
            } else if c == b',' && depth == 1 {
                parts.push(json[from..k].to_string());
                from = k + 1;
            }
        }

        let deeper = a.dims.len() > 2;

        for (k, part) in parts.iter().enumerate() {
            if k > 0 || !first_inline {
                self.pad(col);
            }
            self.out.push('-');
            if !deeper {
                self.out.push(' ');
                self.out.push_str(&Self::flow_row(part));
                self.out.push('\n');
                continue;
            }
            // a sub-array: written as a nested block
            let d = &a.dims[1..];
            let mut sub = NdArray::make(a.dtype, d, Order::RowMajor, a.complex)?;
            let bytes = sub.bytes_mut().len();
            sub.bytes_mut()[..bytes].copy_from_slice(&a.bytes()[k * bytes..(k + 1) * bytes]);
            self.out.push(' ');
            self.rows(&sub, col + 2, true)?;
        }
        Ok(())
    }
}

// ----------------------------------------------------------------------
// The public API
// ----------------------------------------------------------------------

/// How YAML text is written.
#[derive(Clone)]
pub struct YamlWriteOptions {
    /// spaces per nesting level (at least 1)
    pub indent: i32,
    /// digits of doubles: 0 writes the shortest text that reads back exactly; N
    /// uses `%.Ng`
    pub float_digits: i32,
    /// whole floating-point numbers get ".0" (so they read back as floats)
    pub float_point: bool,
}

impl Default for YamlWriteOptions {
    fn default() -> Self {
        YamlWriteOptions {
            indent: 2,
            float_digits: 0,
            float_point: false,
        }
    }
}

/// The documents of YAML text one by one (`parse_yaml` makes a list of them when
/// there are several, which reads the same as one document that is a list).
pub fn parse_documents(p: &[u8], o: &JsonReadOptions) -> Result<Vec<Value>> {
    let mut x = Parser::new(p, o);
    x.documents()
}

/// Parse YAML text: one document's value, or a list of them when it holds
/// several. `JsonReadOptions` as for JSON text (`numeric_arrays` packs rectangular
/// lists of numbers into one NDArray; `integers` reads whole numbers as int64;
/// `max_depth`).
pub fn parse_bytes(p: &[u8], o: &JsonReadOptions) -> Result<Value> {
    let mut docs = parse_documents(p, o)?;
    if docs.is_empty() {
        return Ok(Value::Null);
    }
    if docs.len() == 1 {
        return Ok(docs.swap_remove(0));
    }
    Ok(Value::list(docs))
}

/// Parse YAML text (a `&str` convenience over [`parse_bytes`]).
pub fn parse(text: &str, o: &JsonReadOptions) -> Result<Value> {
    parse_bytes(text.as_bytes(), o)
}

/// Read a YAML file.
pub fn load(path: &str, o: &JsonReadOptions) -> Result<Value> {
    let bytes = std::fs::read(path)?;
    parse_bytes(&bytes, o)
}

/// How YAML text is written: see [`YamlWriteOptions`].
pub fn dump(v: &Value, o: &YamlWriteOptions) -> Result<String> {
    let mut w = YamlWriter::new(o);
    w.root(v)?;
    Ok(w.out)
}

/// Write a YAML file.
pub fn save(path: &str, v: &Value, o: &YamlWriteOptions) -> Result<()> {
    let text = dump(v, o)?;
    crate::api::write_pieces(path, &[text.as_bytes()])
}

// ----------------------------------------------------------------------
// Tests (ported from jdi/tests/test_yaml.cpp)
// ----------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn y(text: &str, numeric: bool) -> Value {
        let o = JsonReadOptions {
            numeric_arrays: numeric,
            integers: true,
            ..Default::default()
        };
        parse(text, &o).unwrap()
    }

    fn throws(text: &str) -> bool {
        parse(text, &JsonReadOptions::default()).is_err()
    }

    fn i64_of(v: &Value, key: &str) -> i64 {
        v.get(key).unwrap().as_i64().unwrap()
    }
    fn f64_of(v: &Value, key: &str) -> f64 {
        v.get(key).unwrap().as_double().unwrap()
    }
    fn s_of(v: &Value, key: &str) -> String {
        v.get(key).unwrap().as_str().unwrap().to_string()
    }

    #[test]
    fn scalars() {
        let v = y(
            "a: 1\nb: -2.5\nc: true\nd: no\ne: ~\nf: null\ng: .inf\nh: -.inf\ni: .nan\nj: 0x1F\nk: 0o17\n\
             l: hello world\nm: 'it''s'\nn: \"t\\tn\\nu\\u00e9\"\no: 12:30\np: 1e3\n",
            false,
        );
        assert_eq!(i64_of(&v, "a"), 1);
        assert_eq!(f64_of(&v, "b"), -2.5);
        assert!(v.get("c").unwrap().is_bool() && v.get("c").unwrap().as_bool().unwrap());
        assert!(v.get("d").unwrap().is_bool() && !v.get("d").unwrap().as_bool().unwrap());
        assert!(v.get("e").unwrap().is_null() && v.get("f").unwrap().is_null());
        let g = f64_of(&v, "g");
        assert!(g.is_infinite() && g > 0.0);
        let h = f64_of(&v, "h");
        assert!(h.is_infinite() && h < 0.0);
        assert!(f64_of(&v, "i").is_nan());
        assert_eq!(i64_of(&v, "j"), 31);
        assert_eq!(i64_of(&v, "k"), 15);
        assert_eq!(s_of(&v, "l"), "hello world");
        assert_eq!(s_of(&v, "m"), "it's");
        assert_eq!(s_of(&v, "n"), "t\tn\nu\u{e9}");
        assert!(v.get("o").unwrap().is_string() && s_of(&v, "o") == "12:30");
        assert_eq!(f64_of(&v, "p"), 1000.0);

        let u = y("a: \"\\ud800\"\nb: \"\\udc00x\"\nc: \"\\ud83d\\ude00\"\nd: \"\\U0000D800\"\ne: \"\\U00110000\"\n", false);
        assert_eq!(s_of(&u, "a"), "\u{FFFD}");
        assert_eq!(s_of(&u, "b"), "\u{FFFD}x");
        assert_eq!(s_of(&u, "c"), "\u{1F600}");
        assert_eq!(s_of(&u, "d"), "\u{FFFD}");
        assert_eq!(s_of(&u, "e"), "\u{FFFD}");

        assert_eq!(
            s_of(&y("q: 040000001400000003000000474E5500\n", false), "q"),
            "040000001400000003000000474E5500"
        );
    }

    #[test]
    fn comments_and_quotes() {
        let v = y(
            "# top\na: 1 # one\nb: \"x # y\"  # after\nc: 'p#q'\nd: a#b\nurl: http://h:80/x\n",
            false,
        );
        assert_eq!(i64_of(&v, "a"), 1);
        assert_eq!(s_of(&v, "b"), "x # y");
        assert_eq!(s_of(&v, "c"), "p#q");
        assert_eq!(s_of(&v, "d"), "a#b");
        assert_eq!(s_of(&v, "url"), "http://h:80/x");
    }

    #[test]
    fn blocks() {
        let v = y(
            "a:\n  b:\n    c: 1\n  d: [1, 2]\nlist:\n- x\n- y\nrecs:\n  - id: 1\n    v: a\n  - id: 2\n    v:\n      - 3\n\
             grid:\n  - - 1\n    - 2\n  - - 3\n    - 4\nempty:\nlast: 0\n",
            false,
        );
        assert_eq!(
            v.get("a")
                .unwrap()
                .get("b")
                .unwrap()
                .get("c")
                .unwrap()
                .as_i64()
                .unwrap(),
            1
        );
        assert_eq!(
            v.get("a")
                .unwrap()
                .get("d")
                .unwrap()
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(v.get("list").unwrap().as_array().unwrap().len(), 2);
        assert_eq!(
            v.get("list").unwrap().index(1).unwrap().as_str().unwrap(),
            "y"
        );
        assert_eq!(v.get("recs").unwrap().as_array().unwrap().len(), 2);
        assert_eq!(
            v.get("recs")
                .unwrap()
                .index(1)
                .unwrap()
                .get("v")
                .unwrap()
                .index(0)
                .unwrap()
                .as_i64()
                .unwrap(),
            3
        );
        assert_eq!(
            v.get("grid")
                .unwrap()
                .index(1)
                .unwrap()
                .index(0)
                .unwrap()
                .as_i64()
                .unwrap(),
            3
        );
        assert!(v.get("empty").unwrap().is_null());
        assert_eq!(i64_of(&v, "last"), 0);
    }

    #[test]
    fn flow() {
        let v = y("a: {x: 1, y: [1, 2, {z: 3}], 'w': \"q\"}\nb: [a, 'c d', \"e, f\"]\nc: []\nd: {}\ne: [1, 2,\n    3]\n", false);
        assert_eq!(
            v.get("a")
                .unwrap()
                .get("y")
                .unwrap()
                .index(2)
                .unwrap()
                .get("z")
                .unwrap()
                .as_i64()
                .unwrap(),
            3
        );
        assert_eq!(v.get("a").unwrap().get("w").unwrap().as_str().unwrap(), "q");
        assert_eq!(
            v.get("b").unwrap().index(2).unwrap().as_str().unwrap(),
            "e, f"
        );
        assert!(
            v.get("c").unwrap().is_array() && v.get("c").unwrap().as_array().unwrap().is_empty()
        );
        assert!(
            v.get("d").unwrap().is_object() && v.get("d").unwrap().as_object().unwrap().is_empty()
        );
        assert_eq!(v.get("e").unwrap().as_array().unwrap().len(), 3);
    }

    #[test]
    fn block_scalars() {
        let v = y("a: |\n  line 1\n  line 2\n\n  line 4\nb: >\n  one\n  two\n\n  three\nc: |-\n  text\nd: |+\n  text\n\ne: 1\n", false);
        assert_eq!(s_of(&v, "a"), "line 1\nline 2\n\nline 4\n");
        assert_eq!(s_of(&v, "b"), "one two\nthree\n");
        assert_eq!(s_of(&v, "c"), "text");
        assert_eq!(s_of(&v, "d"), "text\n\n");
        assert_eq!(i64_of(&v, "e"), 1);
    }

    #[test]
    fn folding() {
        let v = y(
            "a: \"one  \n   two\n\n  three\"\nb: 'x\n\n\n  y'\nc: \"p\\\n    q\"\nd: plain\n  text\n\n  more\n\
             e: Changes\n  - not a list\nf: [O'Connell, b]\n",
            false,
        );
        assert_eq!(s_of(&v, "a"), "one two\nthree");
        assert_eq!(s_of(&v, "b"), "x\n\ny");
        assert_eq!(s_of(&v, "c"), "pq");
        assert_eq!(s_of(&v, "d"), "plain text\nmore");
        assert_eq!(s_of(&v, "e"), "Changes - not a list");
        assert_eq!(
            v.get("f").unwrap().index(0).unwrap().as_str().unwrap(),
            "O'Connell"
        );

        let w = y(
            "a: >\n  text\n    more\n\n  next\nb: |\n  x\n    \n  y\nc: |+\n  k\n",
            false,
        );
        assert_eq!(s_of(&w, "a"), "text\n  more\n\nnext\n");
        assert_eq!(s_of(&w, "b"), "x\n  \ny\n");
        assert_eq!(s_of(&w, "c"), "k\n");
    }

    #[test]
    fn a_backslash_ending_a_quoted_line_is_not_read_past_the_end() {
        for t in ["{\"v\":\"h\\", "a: \"x\\", "- \"\\\n- 1\n", "\"\\"] {
            let _ = parse(t, &JsonReadOptions::default()); // an error or a value, never a panic
        }
    }

    #[test]
    fn aliases_that_expand_too_far_are_an_error() {
        let mut y = String::from("a0: &a0 [x, x, x, x, x, x, x, x, x, x]\n");
        for i in 1..9 {
            let refs = vec![format!("*a{}", i - 1); 10].join(", ");
            y += &format!("a{i}: &a{i} [{refs}]\n");
        }
        let e = parse(&y, &JsonReadOptions::default()).unwrap_err();
        assert!(e.to_string().contains("aliases expand"), "{e}");

        // a few repetitions are fine
        let v = parse("a: &a [1, 2]\nb: *a\nc: *a\n", &JsonReadOptions::default()).unwrap();
        assert_eq!(v.at("c").unwrap().size(), 2);
    }

    #[test]
    fn collections_as_flow_keys_are_limited() {
        let p = |t: &str| parse(t, &JsonReadOptions::default());
        // such a key is its JSON text, as before
        for (t, key) in [
            ("a: {[x, 1]: 2}\n", "[\"x\",1]"),
            ("a: {{b: 1}: 2}\n", "{\"b\":1}"),
        ] {
            let v = p(t).unwrap();
            assert!(v.at("a").unwrap().get(key).is_some(), "{t}");
        }
        assert!(p(&format!("a: {}b{}\n", "{".repeat(12), "}".repeat(12))).is_ok());

        // every key inside a key doubles the quoting: 40 levels would take 2^40
        // bytes; and so do aliases, by keys inside keys and by copies
        let nested = format!("a: {}b{}\n", "{".repeat(40), "}".repeat(40));
        let mut t = String::from("a0: &a0 {x: 1}\n");
        let mut u = String::from("a0: &a0 [x]\n");
        for k in 1..40 {
            let a = format!("*a{}", k - 1);
            t += &format!("a{k}: &a{k} {{{a} : 1}}\n");
            u += &format!("a{k}: &a{k} [{a}, {a}, {a}, {a}]\n");
        }
        u += "k: {*a39 : 1}\n";
        for t in [nested, t, u] {
            let e = p(&t).unwrap_err().to_string();
            assert!(e.contains("used as keys"), "{e}");
        }
    }

    #[test]
    fn long_merges() {
        // long enough to be indexed: repeated keys and merges, as in short ones
        let n = 100_000;
        let mut t = String::from("b: &b\n");
        for k in 0..n {
            t += &format!("  k{k}: {k}\n");
        }
        t += "  k7: seven\nd: &d\n  k9: no\n  extra: 0\n";
        t += "c:\n  <<: [*b, *d]\n  k5: five\n  new: 1\n  k40: forty\n  new: 2\n";
        let v = y(&t, false);
        let b = v.get("b").unwrap().as_object().unwrap();
        let c = v.get("c").unwrap().as_object().unwrap();
        assert_eq!((b.len(), c.len()), (n, n + 2));
        assert_eq!(b[7].1.as_str().unwrap(), "seven");
        assert_eq!(b[5].1.as_i64().unwrap(), 5);
        assert!(c[5].0 == "k5" && c[5].1.as_str().unwrap() == "five");
        assert!(c[40].0 == "k40" && c[40].1.as_str().unwrap() == "forty");
        assert_eq!(c[9].1.as_i64().unwrap(), 9); // the first merge wins
        assert!(c[n].0 == "extra" && c[n + 1].0 == "new");
        assert_eq!(c[n + 1].1.as_i64().unwrap(), 2);
    }

    #[test]
    fn anchors_merges_tags() {
        let v = y("base: &b\n  x: 1\n  y: 2\nuse: *b\nmerged:\n  <<: *b\n  y: 3\ns: !!str 123\nf: !!float 1\n", false);
        assert_eq!(v.get("use").unwrap().get("x").unwrap().as_i64().unwrap(), 1);
        assert_eq!(
            v.get("merged").unwrap().get("x").unwrap().as_i64().unwrap(),
            1
        );
        assert_eq!(
            v.get("merged").unwrap().get("y").unwrap().as_i64().unwrap(),
            3
        );
        assert_eq!(v.get("merged").unwrap().as_object().unwrap()[0].0, "x"); // merged keys first
        assert!(v.get("s").unwrap().is_string() && v.get("s").unwrap().as_str().unwrap() == "123");
        assert!(v.get("f").unwrap().is_float() && v.get("f").unwrap().as_double().unwrap() == 1.0);

        let w = y("b: &b {x: 1, y: 2, z: 3}\nm:\n  <<: *b\n  y: 9\n  w: 0\n!!str k: 1\n&a j: 2\nl:\n- !!str\n", false);
        let mm = w.get("m").unwrap().as_object().unwrap();
        assert_eq!(mm[1].0, "y");
        assert_eq!(mm[1].1.as_i64().unwrap(), 9);
        assert_eq!(mm[3].0, "w");
        assert_eq!(w.get("k").unwrap().as_i64().unwrap(), 1);
        assert_eq!(w.get("j").unwrap().as_i64().unwrap(), 2);
        assert!(
            w.get("l").unwrap().index(0).unwrap().is_string()
                && w.get("l")
                    .unwrap()
                    .index(0)
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .is_empty()
        );
    }

    #[test]
    fn documents() {
        let one = y("---\na: 1\n", false);
        assert!(one.is_object() && one.get("a").unwrap().as_i64().unwrap() == 1);
        let two = y("%YAML 1.2\n---\na: 1\n---\nb: 2\n...\n", false);
        assert!(two.is_array() && two.as_array().unwrap().len() == 2);
        assert_eq!(
            two.as_array().unwrap()[1]
                .get("b")
                .unwrap()
                .as_i64()
                .unwrap(),
            2
        );
        assert_eq!(y("just text\n", false).as_str().unwrap(), "just text");
        assert_eq!(
            y("a: 1\r\nb:\r\n  - x\r\n", false)
                .get("b")
                .unwrap()
                .index(0)
                .unwrap()
                .as_str()
                .unwrap(),
            "x"
        );
        assert!(y("", false).is_null());
    }

    #[test]
    fn numeric_arrays() {
        let v = y(
            "m:\n  - [1, 2, 3]\n  - [4, 5, 6]\nr: [1.5, 2]\nmixed: [1, a]\n",
            true,
        );
        let m = v.get("m").unwrap();
        assert!(m.is_ndarray());
        let md = m.as_ndarray().unwrap();
        assert_eq!(md.dims.len(), 2);
        assert_eq!(md.dims[0], 2);
        assert_eq!(md.dims[1], 3);
        assert!(v.get("r").unwrap().is_ndarray());
        assert_eq!(v.get("r").unwrap().as_ndarray().unwrap().dims[0], 2);
        assert!(v.get("mixed").unwrap().is_array());
    }

    #[test]
    fn explicit_keys_and_tabs() {
        let v = y("? a\n  b\n: 1\n? c\nd: [? e : f]\n", false);
        assert_eq!(v.get("a b").unwrap().as_i64().unwrap(), 1);
        assert!(v.get("c").unwrap().is_null());
        assert_eq!(
            v.get("d")
                .unwrap()
                .index(0)
                .unwrap()
                .get("e")
                .unwrap()
                .as_str()
                .unwrap(),
            "f"
        );

        let v = y("&k a: &v b\n*v : *k\n!!str 12: ! 34\n", false);
        assert_eq!(v.get("a").unwrap().as_str().unwrap(), "b");
        assert_eq!(v.get("b").unwrap().as_str().unwrap(), "a");
        assert_eq!(v.get("12").unwrap().as_str().unwrap(), "34");

        let v = y("foo: |-\n \tbar\nx: !<tag:yaml.org,2002:str> 5\n", false);
        assert_eq!(v.get("foo").unwrap().as_str().unwrap(), "\tbar");
        assert_eq!(v.get("x").unwrap().as_str().unwrap(), "5");

        let v = y("seq:\n &s\n- a\n- b\nre: *s\n", false);
        assert_eq!(v.get("seq").unwrap().as_array().unwrap().len(), 2);
        assert_eq!(
            v.get("re").unwrap().as_array().unwrap()[1]
                .as_str()
                .unwrap(),
            "b"
        );
    }

    #[test]
    fn errors() {
        assert!(throws("a: [1, 2\n")); // an unclosed flow sequence
        assert!(throws("a: \"open\n")); // an unterminated string
        assert!(throws("a: 1\n   b: 2\n")); // a deeper line that is no value
        assert!(throws("a: *missing\n")); // an unknown alias
        assert!(throws("? a: 1\n: v\n")); // a mapping as a key is not read
        assert!(throws("a: \"\\q\"\n")); // an unknown escape
    }

    #[test]
    #[allow(clippy::vec_init_then_push)]
    fn writer_layout() {
        let mut a = NdArray::make(DType::Int32, &[2, 3], Order::RowMajor, false).unwrap();
        {
            let b = a.bytes_mut();
            for k in 0..6 {
                b[k * 4..k * 4 + 4].copy_from_slice(&((k + 1) as i32).to_le_bytes());
            }
        }
        let mut m: Vec<(String, Value)> = Vec::new();
        m.push(("name".into(), Value::string("jdai test")));
        m.push(("n".into(), Value::integer(3, DType::Int64)));
        m.push((
            "list".into(),
            Value::list(vec![
                Value::integer(1, DType::Int64),
                Value::integer(2, DType::Int64),
                Value::integer(3, DType::Int64),
            ]),
        ));
        m.push((
            "cell".into(),
            Value::list(vec![
                Value::string("a"),
                Value::integer(1, DType::Int64),
                Value::list(vec![
                    Value::integer(2, DType::Int64),
                    Value::integer(3, DType::Int64),
                ]),
            ]),
        ));
        let r1 = Value::map(vec![("id", Value::integer(1, DType::Int64))]);
        let r2 = Value::map(vec![("id", Value::integer(2, DType::Int64))]);
        m.push(("recs".into(), Value::list(vec![r1, r2])));
        m.push(("empty".into(), Value::list(vec![])));
        m.push(("mat".into(), Value::nd(a)));

        let text = dump(&Value::map(m), &YamlWriteOptions::default()).unwrap();
        assert_eq!(
            text,
            "name: jdai test\nn: 3\nlist: [1, 2, 3]\ncell:\n  - a\n  - 1\n  - [2, 3]\nrecs:\n  - id: 1\n  - id: 2\n\
             empty: []\nmat:\n  - [1, 2, 3]\n  - [4, 5, 6]\n"
        );
    }

    #[test]
    fn writer_quoting() {
        let s = [
            "yes",
            "123",
            "a: b",
            "x #y",
            "- dash",
            " lead",
            "",
            "multi\nline",
            "q\"s",
            "null",
            "1e5",
            "colon:",
            "[x]",
            "~",
            ".inf",
            "0x10",
            "café",
            "plain text",
            "#hash",
            "&anchor",
            "*star",
        ];
        let mut m: Vec<(String, Value)> = Vec::new();
        for (k, str) in s.iter().enumerate() {
            m.push((format!("k{k}"), Value::string(*str)));
        }
        m.push(("key: colon".into(), Value::number(DType::Double, 1.0)));
        let v = Value::map(m);
        let text = dump(&v, &YamlWriteOptions::default()).unwrap();
        let back = parse(&text, &JsonReadOptions::default()).unwrap();
        assert_eq!(back, v);
        assert_eq!(
            dump(&Value::string("plain text"), &YamlWriteOptions::default()).unwrap(),
            "plain text\n"
        );
        assert_eq!(
            dump(&Value::string("yes"), &YamlWriteOptions::default()).unwrap(),
            "\"yes\"\n"
        );
    }

    #[test]
    fn non_ascii_text_in_quoted_and_folded_scalars() {
        // reading: each UTF-8 character whole, in every scalar style
        let v = y(
            "a: \"h\u{e9}\\t\"\nb: 'caf\u{e9} \u{2603}'\nc: line \u{e9}\n  two \u{1F600}\nd: \"x\n  \u{e9}y\"\n",
            false,
        );
        assert_eq!(s_of(&v, "a"), "h\u{e9}\t");
        assert_eq!(s_of(&v, "b"), "caf\u{e9} \u{2603}");
        assert_eq!(s_of(&v, "c"), "line \u{e9} two \u{1F600}");
        assert_eq!(s_of(&v, "d"), "x \u{e9}y");
        // writing: a quoted string keeps its characters as UTF-8, as C++ jdai
        let s = "h\u{e9}llo \u{2603} \u{1F600} \"q\" \\ \n\t\u{1}";
        let text = dump(&Value::string(s), &YamlWriteOptions::default()).unwrap();
        assert_eq!(
            text,
            "\"h\u{e9}llo \u{2603} \u{1F600} \\\"q\\\" \\\\ \\n\\t\\x01\"\n"
        );
        let back = parse(&text, &JsonReadOptions::default()).unwrap();
        assert_eq!(back, Value::string(s));
    }

    #[test]
    #[allow(clippy::vec_init_then_push, clippy::approx_constant)]
    fn writer_numbers() {
        let mut m: Vec<(String, Value)> = Vec::new();
        m.push(("nan".into(), Value::number(DType::Double, f64::NAN)));
        m.push(("inf".into(), Value::number(DType::Double, f64::INFINITY)));
        m.push((
            "ninf".into(),
            Value::number(DType::Double, f64::NEG_INFINITY),
        ));
        m.push(("pi".into(), Value::number(DType::Double, 3.141592653589793)));
        let text = dump(&Value::map(m), &YamlWriteOptions::default()).unwrap();
        assert_eq!(
            text,
            "nan: .nan\ninf: .inf\nninf: -.inf\npi: 3.141592653589793\n"
        );
        let back = parse(&text, &JsonReadOptions::default()).unwrap();
        assert!(back.get("nan").unwrap().as_double().unwrap().is_nan());
        assert_eq!(
            back.get("pi").unwrap().as_double().unwrap(),
            3.141592653589793
        );
    }
    #[test]
    fn a_bad_escape_is_an_error_not_a_panic() {
        // a non-hex digit after \\x or \\u (it underflowed the digit's value)
        assert!(throws("a: \"\\x4\"\n") && throws("a: \"\\u12g4\"\n"));
        // a high surrogate then "\\u" whose 4 bytes end inside a multi-byte character (the
        // text was sliced there: a panic, in release builds too)
        assert!(throws("a: \"\\uD800\\u12\u{20AC}\"\n"));
        // a well-formed pair still joins
        assert_eq!(s_of(&y("a: \"\\uD83D\\uDE00\"\n", false), "a"), "\u{1F600}");
    }

    #[test]
    fn reader_corners() {
        // every escape of a double-quoted scalar
        let v = y(
            "a: \"\\0\\a\\b\\t\\n\\v\\f\\r\\e\\ \\\"\\/\\\\\\N\\_\\L\\P\\x41\\u00e9\\U0001F600\"\n",
            false,
        );
        let e = s_of(&v, "a");
        assert!(
            e.starts_with("\0\u{7}\u{8}\t\n\u{b}\u{c}\r\u{1b} \"/\\"),
            "{e:?}"
        );
        assert!(
            e.ends_with("\u{85}\u{a0}\u{2028}\u{2029}A\u{e9}\u{1F600}"),
            "{e:?}"
        );
        assert!(throws("a: \"abc\\"));
        // a double-quoted scalar over lines: trailing blanks before a break are dropped
        assert_eq!(s_of(&y("a: \"one   \n  two\"\n", false), "a"), "one two");
        // document markers: "--- value", empty documents, "..." with directives after
        let v = y("--- 5\n--- 6\n", false);
        assert_eq!(v.size(), 2);
        let v = y("---\n---\na: 1\n", false);
        assert!(v.at_index(0).unwrap().is_null() && i64_of(v.at_index(1).unwrap(), "a") == 1);
        let v = y("a: 1\n...\n\n%YAML 1.2\n---\nb: 2\n", false);
        assert_eq!(i64_of(v.at_index(1).unwrap(), "b"), 2);
        assert!(throws("a: 1\n  b: 2\n---\nc: 3\n"));
        // tags on scalars and blocks; unknown tags ignored
        let v = y(
            "a: !!str 12\nb: !!str true\nc: !!str ~\nd: !custom 4\ne: !!int 7\nf: !!str 1.5\n",
            false,
        );
        assert!(s_of(&v, "a") == "12" && s_of(&v, "b") == "true" && s_of(&v, "c") == "~");
        assert!(i64_of(&v, "d") == 4 && i64_of(&v, "e") == 7 && s_of(&v, "f") == "1.5");
        let v = y("a: !!map\n  x: 1\nb: &q !!seq\n  - 1\nc: *q\n", false);
        assert_eq!(i64_of(v.get("a").unwrap(), "x"), 1);
        assert_eq!(v["c"][0].as_i64().unwrap(), 1);
        let v = y("- &an\n  k: 1\n- *an\n", false);
        assert_eq!(v[1]["k"].as_i64().unwrap(), 1);
        // "-" alone and nested lists; a list ending a mapping at the key's indentation
        let v = y("-\n  - 1\n  - 2\n-\n- 3\n", false);
        assert!(v[0][1].as_i64().unwrap() == 2 && v[1].is_null() && v[2].as_i64().unwrap() == 3);
        let v = y("a:\n- 1\n- 2\nb: 3\n", false);
        assert!(v["a"].size() == 2 && i64_of(&v, "b") == 3);
        let v = y("k:\n  -\n    x: 1\n", false);
        assert_eq!(v["k"][0]["x"].as_i64().unwrap(), 1);
        assert_eq!(y("- 1\n  - 2\n", false)[0].as_str().unwrap(), "1 - 2"); // a continued plain scalar
                                                                            // repeated keys: the last one wins, in the first one's place
        let v = y("a: 1\nb: 2\na: 3\n", false);
        assert!(v.size() == 2 && i64_of(&v, "a") == 3);
        // merge keys: a list of mappings, and the error for a scalar
        let v = y(
            "x: &x {a: 1}\ny: &y {b: 2}\nz:\n  <<: [*x, *y]\n  c: 3\n",
            false,
        );
        assert!(v["z"]["a"].as_i64().unwrap() == 1 && v["z"]["b"].as_i64().unwrap() == 2);
        assert!(throws("x: &x 5\nz:\n  <<: *x\n"));
        // keys: an alias as a key, an explicit "? " key, quoted keys
        assert_eq!(i64_of(&y("k: &k name\n*k : 1\n", false), "name"), 1);
        let v = y("? a\n: 1\n\"q k\": 2\n'r k': 3\n", false);
        assert!(i64_of(&v, "a") == 1 && i64_of(&v, "q k") == 2 && i64_of(&v, "r k") == 3);
        // block scalars: explicit indentation, keep and strip, leading blank lines, tabs
        let v = y(
            "a: |2\n    two extra\n  base\nb: |+\n  keep\n\nc: >-\n  folded\n  text\n\n  para\nd: |\n\n  after blank\n",
            false,
        );
        assert_eq!(s_of(&v, "a"), "  two extra\nbase\n");
        assert_eq!(s_of(&v, "b"), "keep\n\n");
        assert_eq!(s_of(&v, "c"), "folded text\npara");
        assert_eq!(s_of(&v, "d"), "\nafter blank\n");
        assert!(throws("a: |x\n  t\n"));
        assert_eq!(i64_of(&y("a: |\n\tt1\n\tt2\nb: 1\n", false), "b"), 1);
        // flow collections: nested, multi-line, properties inside, empty values, errors
        let v = y(
            "a: [1, [2, 3], {k: v, e: }, &f 4, *f, !!str 5]\nb: {x: [1,\n  2], y: {}}\nc: []\n",
            false,
        );
        assert!(v["a"][1][1].as_i64().unwrap() == 3 && v["a"][2]["e"].is_null());
        assert!(v["a"][4].as_i64().unwrap() == 4 && v["a"][5].as_str().unwrap() == "5");
        assert!(
            v["b"]["x"][1].as_i64().unwrap() == 2 && v["b"]["y"].size() == 0 && v["c"].size() == 0
        );
        assert_eq!(v.get("b").unwrap()["x"].size(), 2);
        assert_eq!(y("a: {! x: 1}\n", false)["a"]["x"].as_i64().unwrap(), 1);
        for bad in [
            "a: [1, 2] x\n",
            "a: \"s\" x\n",
            "a: {k: 1 x: 2}\n",
            "a: [1, {k: 2]\n",
            "a: {k: 1\n",
            "a: 1\nplain text\n",
            "a:\n  b: 1\n c: 2\n",
        ] {
            assert!(throws(bad), "{bad:?}");
        }
        // too deep: nested blocks and flow collections past max_depth
        let shallow = JsonReadOptions {
            max_depth: 4,
            ..Default::default()
        };
        assert!(parse("a:\n b:\n  c:\n   d:\n    e:\n     f: 1\n", &shallow).is_err());
        assert!(parse("a: [[[[[[1]]]]]]\n", &shallow).is_err());
        // numbers past int64 read as doubles; odd forms stay strings
        let v = y(
            "a: 99999999999999999999\nb: 0x\nc: 0o9\nd: +\ne: -9223372036854775808\n",
            false,
        );
        assert!(
            v["a"].is_float() && v["b"].is_string() && v["c"].is_string() && v["d"].is_string()
        );
        assert_eq!(v["e"].as_i64().unwrap(), i64::MIN);
        // bytes that are not UTF-8 read as replacement characters
        let v = parse_bytes(b"a: \xff\xfe\n", &JsonReadOptions::default()).unwrap();
        assert!(v["a"].as_str().unwrap().contains('\u{FFFD}'));
    }

    #[test]
    fn writer_corners() {
        let mut v = Value::object();
        v.set("s", "q\"b\\t\tr\rb\u{8}f\u{c}z\u{1}e\0");
        v.set("e", Value::object());
        v.set("l", Value::list(vec![]));
        v.set("n", Value::Null);
        v.set("b", false);
        v.set("typed", "2001-12-14");
        v.set("merge", "<<");
        let t = dump(&v, &YamlWriteOptions::default()).unwrap();
        let w = y(&t, false);
        assert_eq!(w["s"], v["s"], "{t}");
        assert!(
            w["e"].size() == 0
                && w["l"].size() == 0
                && w["n"].is_null()
                && w["b"].as_bool().is_ok()
        );
        assert!(s_of(&w, "typed") == "2001-12-14" && s_of(&w, "merge") == "<<");
        // lists of empty containers and of byte arrays inline; a 3-D array as blocks of rows
        let mut b = NdArray::make(DType::UInt8, &[3], Order::RowMajor, false).unwrap();
        b.bytes_mut().copy_from_slice(b"abc");
        let mut c = NdArray::make(DType::Int32, &[2, 2, 2], Order::RowMajor, false).unwrap();
        for (k, x) in c.bytes_mut().chunks_mut(4).enumerate() {
            x.copy_from_slice(&(k as i32).to_le_bytes());
        }
        let l = Value::list(vec![
            Value::object(),
            Value::list(vec![]),
            Value::nd(b),
            Value::nd(c),
            Value::integer(-3, DType::Int64),
        ]);
        let lt = dump(&l, &YamlWriteOptions::default()).unwrap();
        let lw = y(&lt, true);
        assert!(
            lw.size() == 5 && lw[0].size() == 0 && lw[4].as_i64().unwrap() == -3,
            "{lt}"
        );
        // files
        let path =
            std::env::temp_dir().join(format!("jdai_yaml_corners_{}.yaml", std::process::id()));
        let p = path.to_str().unwrap();
        save(p, &v, &YamlWriteOptions::default()).unwrap();
        assert!(load(p, &JsonReadOptions::default()).unwrap()["n"].is_null());
        std::fs::remove_file(&path).unwrap();
        assert!(load("/no/such/file.yaml", &JsonReadOptions::default()).is_err());
    }

    #[test]
    fn strings_that_look_typed_round_trip_as_strings() {
        // the writer quotes text that YAML 1.1 would read as another type; every one reads
        // back as the same string, alone and as a mapping value and a list item
        let texts = [
            "0b1010",
            "0b1_0",
            "0x1F",
            "0x_1F",
            "0o17",
            "017",
            "1_000",
            "+12",
            "-.5",
            ".5",
            "1.",
            "1e3",
            "1E+3",
            "-1e-3",
            ".inf",
            "-.INF",
            ".NaN",
            "1:30",
            "1:30:00",
            "190:20:30.15",
            "-1:30",
            "2001-12-14",
            "2001-12-14t21:59:43.10-05:00",
            "2001-12-14 21:59:43.10 +5",
            "~",
            "null",
            "Null",
            "Yes",
            "on",
            "OFF",
            "y",
            "<<",
            "=",
            "12e",
            "0x",
            "1:",
            ":1",
            "- a",
            "a: b",
            "#c",
            "x #y",
            "'q'",
            "\"d\"",
            "[1]",
            "{a}",
            "&a",
            "*a",
            "!t",
            "|",
            ">",
            "%d",
            "@x",
            "`b",
            " lead",
            "trail ",
            "",
            "multi\nline",
            "tab\there",
        ];
        for t in texts {
            let v = Value::string(t);
            let back = parse(
                &dump(&v, &YamlWriteOptions::default()).unwrap(),
                &JsonReadOptions::default(),
            )
            .unwrap();
            assert_eq!(back.as_str().unwrap(), t, "{t:?} alone");
            let mut o = Value::object();
            o.set("k", t);
            o.set("l", Value::list(vec![Value::string(t)]));
            let y = dump(&o, &YamlWriteOptions::default()).unwrap();
            let back = parse(&y, &JsonReadOptions::default()).unwrap();
            assert_eq!(back["k"].as_str().unwrap(), t, "{t:?} in {y}");
            assert_eq!(back["l"][0].as_str().unwrap(), t, "{t:?} in {y}");
        }
    }

    #[test]
    fn yaml11_typed_as_the_resolvers() {
        // (each checked against the resolvers' regular expression, as C++ jdai's)
        for s in [
            "0",
            "-0",
            "1_000",
            "0b101",
            "-0x1F",
            "0777",
            "0_",
            "190:20:30",
            "+1.5E+10",
            "1.",
            ".5e+3",
            "+.inf",
            ".nan",
            "12:30:45.5",
            "0:30.",
            "2001-12-14",
            "2001-1-1T1:02:03Z",
            "2001-12-14t21:59:43.10-05:00",
            "2001-12-14 21:59:43.10 -5",
            "2001-12-14  1:02:03 Z",
            "<<",
            "=",
        ] {
            assert!(yaml11_typed(s), "{s}");
        }
        for s in [
            "0B1",
            "0X1",
            "1:99",
            "0:30",
            "1e5",
            "1.5e5",
            "-.nan",
            "+.5",
            "2001-12-14 ",
            "2001-12-14 21:59:43.10 ",
            "201-12-14",
            "2001-123-14",
            "1-2",
            "abc",
            "",
            "<",
            "==",
        ] {
            assert!(!yaml11_typed(s), "{s}");
        }
    }
}
