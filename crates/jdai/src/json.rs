// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! JSON text: reading it into values and writing values back out.
//!
//! The reader follows the JSON grammar and jdai's own rules for numbers — a
//! whole number can stay an integer, and one beyond 2^53 can stay an exact
//! `u64` — and its strings decode `\u` escapes and surrogate pairs. The writer
//! prints doubles in the shortest form that reads back exactly.
//!
//! The JSON-Mmap locators of C++ jdai's reader and writer belong to the file
//! layer and come with it.

use crate::builder::Builder;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::mmap::{self, MmapEntry, MmapTable};
use crate::ryu;
use crate::value::{last_wins, Key, NdArray, Order, Value};
use std::borrow::Cow;

/// How JSON text is read.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonReadOptions {
    /// The deepest nesting allowed.
    pub max_depth: usize,
    /// Rectangular nested lists holding only numbers become one row-major
    /// N-D array of doubles, as jsonlab's fast array parser does.
    pub numeric_arrays: bool,
    /// Accept the `NaN`, `Infinity` and `-Infinity` literals, which are not
    /// JSON but many tools write them.
    pub allow_nan: bool,
    /// Also accept jq's spellings of not-a-number: `nan`, and `NaN`/`nan`
    /// after a `-`, each with an optional digit payload (`nan1234`), as jq
    /// 1.7 reads them. Needs `allow_nan`; off by default.
    pub nan_literals: bool,
    /// Whole numbers beyond 2^53 as int64/uint64 rather than doubles that lose
    /// precision.
    pub big_integers: bool,
    /// Whole-number literals as integers, and as a big number beyond 64 bits,
    /// as Python's json module reads them.
    pub integers: bool,
    /// With `big_integers`: a whole-number literal that not even a 64-bit
    /// integer holds is a big number (its text, exact), not a rounded double;
    /// every other number reads as before (doubles, and 64-bit integers
    /// beyond 2^53). jq 1.7 keeps such literals.
    pub big_literals: bool,
    /// Keep the spelling of a decimal literal that a double would print
    /// differently (`1.000`, `100e-2`, or more digits than a double holds),
    /// as a big number with jq 1.7's canonical text (see `decimal_spelling`).
    /// Only plain spellings are kept; exponent forms stay doubles.
    pub decimal_literals: bool,
    /// Of members with the same name keep one, with the last one's value at
    /// the first one's place, as jq, Python and JavaScript read them. Off by
    /// default: every member is kept, as it was written.
    pub last_duplicate: bool,
}

impl Default for JsonReadOptions {
    fn default() -> Self {
        JsonReadOptions {
            max_depth: 1024,
            numeric_arrays: false,
            allow_nan: true,
            nan_literals: false,
            big_integers: true,
            integers: false,
            big_literals: false,
            decimal_literals: false,
            last_duplicate: false,
        }
    }
}

/// What to write for a number that is not finite.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NonFinite {
    /// `null`, which is what JSON has
    Null,
    /// the JData strings `"_NaN_"`, `"_Inf_"`, `"-_Inf_"`
    JData,
    /// the bare literals `NaN`, `Infinity`, `-Infinity`, which are not JSON
    Literal,
    /// the JData strings, as `save()` of a JData value writes them
    Auto,
}

/// How JSON text is written.
#[derive(Clone, Debug)]
pub struct JsonWriteOptions {
    /// The indentation per level; empty writes everything on one line.
    pub indent: String,
    /// Digits of doubles: 0 writes the shortest text that reads back exactly,
    /// N writes `%.Ng` with N at most 17.
    pub float_digits: i32,
    /// What a number that is not finite becomes.
    pub nonfinite: NonFinite,
    /// Escape `/` as `\/`.
    pub escape_slash: bool,
    /// A newline at the end of the text.
    pub final_newline: bool,
    /// Floating-point numbers always read as such: whole ones get `.0`.
    pub float_point: bool,
}

impl Default for JsonWriteOptions {
    fn default() -> Self {
        JsonWriteOptions {
            indent: String::new(),
            float_digits: 0,
            nonfinite: NonFinite::Auto,
            escape_slash: false,
            final_newline: false,
            float_point: false,
        }
    }
}

impl JsonWriteOptions {
    /// Indented text, `spaces` spaces per level.
    pub fn pretty(spaces: usize) -> JsonWriteOptions {
        JsonWriteOptions {
            indent: " ".repeat(spaces),
            ..Default::default()
        }
    }
}

fn is_ws(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r')
}

fn is_digit(c: u8) -> bool {
    c.is_ascii_digit()
}

/// Powers of ten up to 10^22, which a double holds exactly.
const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// The reader: a byte slice, its position, and the options.
pub(crate) struct Reader<'a> {
    s: &'a [u8],
    o: &'a JsonReadOptions,
    depth: usize,
    /// The JSON-Mmap table a scan records locators into (C++
    /// `JsonReadOptions::mmap`); `None` reads without recording.
    table: Option<&'a mut MmapTable>,
    /// The path of the value being read, `$` at the root (recording only).
    path: String,
}

impl<'a> Reader<'a> {
    /// A reader of `s`, inside `depth` open containers.
    pub(crate) fn new(s: &'a [u8], o: &'a JsonReadOptions, depth: usize) -> Reader<'a> {
        Reader {
            s,
            o,
            depth,
            table: None,
            path: String::new(),
        }
    }

    fn bad(&self, p: usize, what: &str) -> Error {
        Error::malformed(format!("json: {what}"), p)
    }

    /// The position after the white space at `p`.
    fn skip(&self, mut p: usize) -> usize {
        while p < self.s.len() && is_ws(self.s[p]) {
            p += 1;
        }
        p
    }

    /// Four hexadecimal digits at `q`.
    fn hex4(&self, q: usize) -> Option<u32> {
        if q + 4 > self.s.len() {
            return None;
        }

        let mut v: u32 = 0;
        for &h in &self.s[q..q + 4] {
            let d = match h {
                b'0'..=b'9' => u32::from(h - b'0'),
                b'a'..=b'f' => u32::from(h - b'a') + 10,
                b'A'..=b'F' => u32::from(h - b'A') + 10,
                _ => return None,
            };
            v = v * 16 + d;
        }

        Some(v)
    }

    /// The text of the string whose opening quote is at `p`; `p` ends past the
    /// closing quote.
    /// The end of the run of plain string bytes from `p`: the first quote,
    /// backslash or control character (or the end of the text). Eight bytes
    /// are tested at a time while none of them is one.
    pub(crate) fn run_end(&self, mut q: usize) -> usize {
        const ONES: u64 = 0x0101_0101_0101_0101;
        const HIGH: u64 = 0x8080_8080_8080_8080;
        let s = self.s;

        while q + 8 <= s.len() {
            let w = u64::from_le_bytes(s[q..q + 8].try_into().expect("8 bytes"));
            // a byte below 0x20, or equal to '"' or '\\' (the zero-byte test
            // on w xor the byte repeated); exact enough to stop, the byte loop
            // below finds which
            let ctl = w.wrapping_sub(ONES * 0x20) & !w;
            let quote = (w ^ (ONES * b'"' as u64)).wrapping_sub(ONES) & !(w ^ (ONES * b'"' as u64));
            let bs = (w ^ (ONES * b'\\' as u64)).wrapping_sub(ONES) & !(w ^ (ONES * b'\\' as u64));
            if (ctl | quote | bs) & HIGH != 0 {
                break;
            }
            q += 8;
        }

        while q < s.len() && s[q] != b'"' && s[q] != b'\\' && s[q] >= 0x20 {
            q += 1;
        }

        q
    }

    pub(crate) fn text(&self, pos: &mut usize) -> Result<Cow<'a, [u8]>> {
        let s: &'a [u8] = self.s;
        let mut p = *pos + 1;

        // the common string, with no escape: its bytes as they lie in the
        // text, borrowed (an allocation sized to the run, not to the text,
        // when it has to be copied)
        let q = self.run_end(p);
        if q < s.len() && s[q] == b'"' {
            *pos = q + 1;
            return Ok(Cow::Borrowed(&s[p..q]));
        }

        let mut out = Vec::with_capacity(q - p + 16);

        loop {
            // the run up to the next quote or escape, copied at once: the bytes
            // are kept as they are, so a string that held bytes that are not
            // UTF-8 round-trips exactly (C++'s std::string)
            let q = self.run_end(p);
            if q < s.len() && s[q] < 0x20 {
                return Err(self.bad(q, "a control character inside a string"));
            }

            out.extend_from_slice(&self.s[p..q]);
            p = q;

            if p >= self.s.len() {
                return Err(self.bad(p, "the text ends inside a string"));
            }

            if self.s[p] == b'"' {
                *pos = p + 1;
                return Ok(Cow::Owned(out));
            }

            // an escape
            if p + 1 >= self.s.len() {
                return Err(self.bad(p, "the text ends right after an escape character"));
            }

            let e = self.s[p + 1];
            p += 2;

            match e {
                b'"' | b'\\' | b'/' => out.push(e),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0C),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'u' => {
                    let cp = self
                        .hex4(p)
                        .ok_or_else(|| self.bad(p, "a \\u escape needs four hexadecimal digits"))?;
                    p += 4;

                    // a high surrogate joins the low one after it
                    let cp = if (0xD800..0xDC00).contains(&cp)
                        && p + 6 <= self.s.len()
                        && self.s[p] == b'\\'
                        && self.s[p + 1] == b'u'
                    {
                        match self.hex4(p + 2) {
                            Some(lo) if (0xDC00..0xE000).contains(&lo) => {
                                p += 6;
                                0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                            }
                            _ => cp,
                        }
                    } else {
                        cp
                    };

                    push_utf8(&mut out, cp);
                }
                other => {
                    return Err(self.bad(p - 2, &format!("an unknown escape \\{}", other as char)));
                }
            }
        }
    }

    /// The number at `p`: a double, or an exact integer when the options ask.
    /// The end of a jq not-a-number literal at `p` (`nan`, `NaN`, with an
    /// optional digit payload), when `nan_literals` is on.
    fn nan_literal(&self, p: usize) -> Option<usize> {
        if !(self.o.allow_nan && self.o.nan_literals) {
            return None;
        }
        let rest = &self.s[p..];
        if !(rest.starts_with(b"nan") || rest.starts_with(b"NaN")) {
            return None;
        }
        let mut e = p + 3;
        while e < self.s.len() && is_digit(self.s[e]) {
            e += 1;
        }
        Some(e)
    }

    fn number(&self, pos: &mut usize) -> Result<Value> {
        let start = *pos;
        let v = self.number_(pos)?;

        if self.o.decimal_literals {
            if let Value::Number(n) = &v {
                if n.dtype() == DType::Double {
                    let text = &self.s[start..*pos];
                    match spelling_differs(text) {
                        Some(false) => return Ok(v),
                        Some(true) => return Ok(Value::bignum(text)),
                        None => {}
                    }
                    if let Some(t) = decimal_spelling(text) {
                        // below 1e-4, C's %g (and jq) write an exponent where
                        // Rust writes plain digits: keep those spellings too
                        let tiny = t.trim_start_matches('-').starts_with("0.0000");
                        if tiny || t != format!("{}", n.as_f64()) {
                            return Ok(Value::bignum(&t));
                        }
                    }
                }
            }
        }

        Ok(v)
    }

    fn number_(&self, pos: &mut usize) -> Result<Value> {
        let mut p = *pos;
        let start = p;
        let mut neg = false;

        if self.s[p] == b'-' {
            neg = true;
            p += 1;
        }

        if p >= self.s.len() || !is_digit(self.s[p]) {
            // -NaN, -nan (jq)
            if let Some(n) = self.nan_literal(p) {
                *pos = n;
                return Ok(Value::Number(crate::value::Number::float(
                    f64::NAN,
                    DType::Double,
                )));
            }
            // -Infinity, which is not JSON but tools write it
            if self.o.allow_nan && neg && self.s.len() - p >= 8 && &self.s[p..p + 8] == b"Infinity"
            {
                *pos = p + 8;
                return Ok(Value::Number(crate::value::Number::float(
                    f64::NEG_INFINITY,
                    DType::Double,
                )));
            }

            return Err(self.bad(start, "a number was expected"));
        }

        let mut mant: u64 = 0;
        let mut digits = 0usize; // significant digits kept, up to 19
        let mut dropped = 0usize; // integer digits beyond the 19
        let mut mant20: u64 = 0;
        let mut fits20 = false;
        let leading_zero = self.s[p] == b'0';

        while p < self.s.len() && is_digit(self.s[p]) {
            let d = u64::from(self.s[p] - b'0');
            if digits < 19 {
                if mant != 0 || d != 0 {
                    mant = mant * 10 + d;
                    digits += 1;
                }
            } else {
                // a 20-digit number that still fits 64 bits: kept apart, for
                // the integer results only
                fits20 = dropped == 0 && mant <= (u64::MAX - d) / 10;
                if fits20 {
                    mant20 = mant * 10 + d;
                }
                dropped += 1;
            }
            p += 1;
        }

        let whole20 = fits20 && dropped == 1;

        if leading_zero && p - start - usize::from(neg) > 1 {
            return Err(self.bad(start, "a number with a leading zero"));
        }

        let mut exp10 = dropped as i32;
        let mut integral = true;

        if p < self.s.len() && self.s[p] == b'.' {
            integral = false;
            p += 1;

            if p >= self.s.len() || !is_digit(self.s[p]) {
                return Err(self.bad(p, "a digit was expected after '.'"));
            }

            while p < self.s.len() && is_digit(self.s[p]) {
                if digits < 19 {
                    let d = u64::from(self.s[p] - b'0');
                    if mant != 0 || d != 0 {
                        mant = mant * 10 + d;
                        digits += 1;
                    }
                    exp10 -= 1;
                } else {
                    // beyond 19 digits the exact fast path no longer applies
                    dropped = 1000;
                }
                p += 1;
            }
        }

        if p < self.s.len() && (self.s[p] == b'e' || self.s[p] == b'E') {
            integral = false;
            p += 1;
            let mut eneg = false;

            if p < self.s.len() && (self.s[p] == b'+' || self.s[p] == b'-') {
                eneg = self.s[p] == b'-';
                p += 1;
            }

            if p >= self.s.len() || !is_digit(self.s[p]) {
                return Err(self.bad(p, "a digit was expected in the exponent"));
            }

            let mut e: i32 = 0;
            while p < self.s.len() && is_digit(self.s[p]) {
                if e < 100_000 {
                    e = e * 10 + i32::from(self.s[p] - b'0');
                }
                p += 1;
            }

            exp10 += if eneg { -e } else { e };
        }

        *pos = p;

        if integral && self.o.integers {
            if whole20 && !neg {
                // above 10^19: beyond int64 too
                return Ok(Value::uinteger(mant20, DType::UInt64));
            }

            if dropped == 0 {
                if !neg {
                    return Ok(if mant <= i64::MAX as u64 {
                        Value::integer(mant as i64, DType::Int64)
                    } else {
                        Value::uinteger(mant, DType::UInt64)
                    });
                }

                if mant <= 1u64 << 63 {
                    return Ok(Value::integer(0u64.wrapping_sub(mant) as i64, DType::Int64));
                }
            }

            return Ok(Value::bignum(
                std::str::from_utf8(&self.s[start..p]).unwrap_or_default(),
            ));
        }

        // whole numbers that a double cannot hold exactly
        if integral && self.o.big_integers && whole20 && !neg {
            return Ok(Value::uinteger(mant20, DType::UInt64));
        }

        if integral && self.o.big_integers && dropped == 0 && mant > 1u64 << 53 {
            if !neg {
                return Ok(Value::uinteger(mant, DType::UInt64));
            }

            if mant <= 1u64 << 63 {
                return Ok(Value::integer(0u64.wrapping_sub(mant) as i64, DType::Int64));
            }
        }

        // beyond 64 bits (the cases above return what fits): its text, exact
        if integral
            && self.o.big_integers
            && self.o.big_literals
            && (dropped > 0 || mant > 1u64 << 53)
        {
            return Ok(Value::bignum(
                std::str::from_utf8(&self.s[start..p]).unwrap_or_default(),
            ));
        }

        // exact: a mantissa below 2^53 and a power of ten a double holds
        if dropped < 1000 && mant <= 1u64 << 53 && (-22..=22).contains(&exp10) {
            let mut d = mant as f64;
            d = if exp10 < 0 {
                d / POW10[(-exp10) as usize]
            } else {
                d * POW10[exp10 as usize]
            };
            return Ok(Value::Number(crate::value::Number::float(
                if neg { -d } else { d },
                DType::Double,
            )));
        }

        if mant == 0 && dropped < 1000 {
            return Ok(Value::Number(crate::value::Number::float(
                if neg { -0.0 } else { 0.0 },
                DType::Double,
            )));
        }

        // the general path: Rust's parser is correctly rounded, so it needs no
        // library of its own
        let token = std::str::from_utf8(&self.s[start..p]).unwrap_or_default();
        match token.parse::<f64>() {
            Ok(d) => Ok(Value::Number(crate::value::Number::float(d, DType::Double))),
            Err(_) => Err(self.bad(start, "a number was expected")),
        }
    }

    /// The value at `p`, with `pos` left past its trailing white space.
    fn value(&mut self, pos: &mut usize) -> Result<Value> {
        let mut p = self.skip(*pos);
        let v = self.value_at(&mut p)?;
        *pos = self.skip(p);
        Ok(v)
    }

    /// The value at `p` (white space skipped first), with `pos` left at the
    /// value's last byte plus one — the C++ `value`, which does not skip after.
    pub(crate) fn value_at(&mut self, pos: &mut usize) -> Result<Value> {
        let mut p = self.skip(*pos);

        if p >= self.s.len() {
            return Err(self.bad(p, "a value was expected"));
        }

        self.depth += 1;
        if self.depth > self.o.max_depth {
            return Err(self.bad(p, "the data are nested too deeply"));
        }

        let v = match self.s[p] {
            b'"' => Value::string_bytes(self.text(&mut p)?),
            b'{' => crate::stack::guard_deep(self.depth, || self.object(&mut p))?,
            b'[' => crate::stack::guard_deep(self.depth, || self.array(&mut p))?,
            b'-' | b'0'..=b'9' => self.number(&mut p)?,
            _ => {
                let rest = &self.s[p..];
                if rest.starts_with(b"true") {
                    p += 4;
                    Value::Bool(true)
                } else if rest.starts_with(b"false") {
                    p += 5;
                    Value::Bool(false)
                } else if rest.starts_with(b"null") {
                    p += 4;
                    Value::Null
                } else if let Some(n) = self.nan_literal(p) {
                    p = n;
                    Value::Number(crate::value::Number::float(f64::NAN, DType::Double))
                } else if self.o.allow_nan && rest.starts_with(b"NaN") {
                    p += 3;
                    Value::Number(crate::value::Number::float(f64::NAN, DType::Double))
                } else if self.o.allow_nan && rest.starts_with(b"Infinity") {
                    p += 8;
                    Value::Number(crate::value::Number::float(f64::INFINITY, DType::Double))
                } else {
                    return Err(self.bad(p, "a value was expected"));
                }
            }
        };

        self.depth -= 1;
        *pos = p;
        Ok(v)
    }

    /// Record the opening of a locator: the value under path `sub` starts at
    /// 0-based `start`, with `before` insignificant bytes before it (the C++
    /// `located`'s opening). Returns the row, which the parse's own nested
    /// locators push down; [`Self::loc_close`] closes it.
    fn loc_open(&mut self, sub: &str, start: usize, before: u64) -> Option<usize> {
        self.table.as_deref_mut().map(|t| {
            t.entries.push(MmapEntry {
                path: Key::from(sub),
                start: (start + 1) as u64,
                length: 0,
                before,
                after: 0,
                fields: if before != 0 { 3 } else { 2 },
            });
            t.entries.len() - 1
        })
    }

    /// Close the locator row `row`: the value's last byte plus one is 0-based
    /// `end`, and `after` insignificant bytes follow it.
    fn loc_close(&mut self, row: Option<usize>, end: usize, after: u64) {
        if let (Some(t), Some(row)) = (self.table.as_deref_mut(), row) {
            if let Some(e) = t.entries.get_mut(row) {
                e.length = end as u64 + 1 - e.start;
                e.after = after;
            }
        }
    }

    /// The value at `*pos` (white space skipped), recorded as a locator under
    /// `sub` when a scan records (the C++ `located`); `before` is the
    /// insignificant bytes the caller counted before the value.
    fn located(&mut self, pos: &mut usize, sub: &str, before: u64) -> Result<Value> {
        if self.table.is_none() {
            return self.value(pos);
        }

        let start = self.skip(*pos);
        let row = self.loc_open(sub, start, before);
        let base = std::mem::replace(&mut self.path, sub.to_string());
        let mut q = start;
        let v = self.value_at(&mut q)?;
        self.path = base;
        self.loc_close(row, q, (self.skip(q) - q) as u64);
        *pos = self.skip(q);
        Ok(v)
    }

    /// The object at `p`, on its `{`.
    fn object(&mut self, pos: &mut usize) -> Result<Value> {
        let mut p = self.skip(*pos + 1);

        if p < self.s.len() && self.s[p] == b'}' {
            *pos = p + 1;
            return Ok(Value::object());
        }

        let mut members: Vec<(Key, Value)> = Vec::new();

        loop {
            p = self.skip(p);

            if p >= self.s.len() || self.s[p] != b'"' {
                return Err(self.bad(p, "a member name was expected"));
            }

            let key = Key::from(&*self.text(&mut p)?);
            p = self.skip(p);

            if p >= self.s.len() || self.s[p] != b':' {
                return Err(self.bad(p, "':' was expected"));
            }

            p += 1;
            let v = if self.table.is_some() {
                let colon = p;
                p = self.skip(p);
                let before = (p - colon) as u64;
                // the locator path is text: a member whose name is not UTF-8 is
                // read inline, with no locator row
                match std::str::from_utf8(key.as_bytes()) {
                    Ok(ks) => {
                        let sub = mmap::mmap_member(&self.path, ks);
                        self.located(&mut p, &sub, before)?
                    }
                    Err(_) => self.value(&mut p)?,
                }
            } else {
                self.value(&mut p)?
            };
            members.push((key, v));
            p = self.skip(p);

            if p < self.s.len() && self.s[p] == b',' {
                p += 1;
                continue;
            }

            if p < self.s.len() && self.s[p] == b'}' {
                *pos = p + 1;
                if self.o.last_duplicate {
                    members = last_wins(members);
                }
                return Ok(Value::map(members));
            }

            return Err(self.bad(p, "',' or '}' was expected"));
        }
    }

    /// The list at `p`, on its `[`.
    fn array(&mut self, pos: &mut usize) -> Result<Value> {
        let mut p = self.skip(*pos + 1);

        if p < self.s.len() && self.s[p] == b']' {
            *pos = p + 1;
            return Ok(Value::array());
        }

        let mut items: Vec<Value> = Vec::new();
        let opened = *pos + 1;

        loop {
            if self.table.is_some() {
                let after = if items.is_empty() { opened } else { p };
                p = self.skip(p);
                let sub = mmap::mmap_item(&self.path, items.len() as u64);
                let before = (p - after) as u64;
                let v = self.located(&mut p, &sub, before)?;
                items.push(v);
            } else {
                let v = self.value(&mut p)?;
                items.push(v);
            }
            p = self.skip(p);

            if p < self.s.len() && self.s[p] == b',' {
                p += 1;
                continue;
            }

            if p < self.s.len() && self.s[p] == b']' {
                *pos = p + 1;
                break;
            }

            return Err(self.bad(p, "',' or ']' was expected"));
        }

        if self.o.numeric_arrays {
            let mut dims = Vec::new();
            if rectangular(&items, &mut dims) {
                return numeric_array(&items, &dims);
            }
        }

        Ok(Value::list(items))
    }
}

/// The reader's values as events (C++ `JsonReader::emit`).
impl Reader<'_> {
    /// The value at `pos` (white space before it skipped), given to `b`; `pos`
    /// is left at the byte after it.
    fn emit<B: Builder + ?Sized>(&mut self, pos: &mut usize, b: &mut B) -> Result<()> {
        let p = self.skip(*pos);

        match self.s.get(p) {
            Some(b'"') => {
                *pos = p;
                let t = self.text(pos)?;
                b.string(&t)
            }
            Some(b'{' | b'[') => {
                self.depth += 1;

                if self.depth > self.o.max_depth {
                    return Err(self.bad(p, "the data are nested too deeply"));
                }

                *pos = p;
                let object = self.s[p] == b'{';
                crate::stack::guard_deep(self.depth, || {
                    if object {
                        self.emit_object(pos, b)
                    } else {
                        self.emit_array(pos, b)
                    }
                })?;
                self.depth -= 1;
                Ok(())
            }
            _ => {
                // the scalars, and the error for what is none
                *pos = p;
                crate::builder::emit(&self.value_at(pos)?, b)
            }
        }
    }

    fn emit_object<B: Builder + ?Sized>(&mut self, pos: &mut usize, b: &mut B) -> Result<()> {
        b.begin_object(0)?;
        let mut p = self.skip(*pos + 1);

        if self.s.get(p) == Some(&b'}') {
            *pos = p + 1;
            return b.end_object();
        }

        loop {
            p = self.skip(p);

            if self.s.get(p) != Some(&b'"') {
                return Err(self.bad(p, "a member name was expected"));
            }

            let key = self.text(&mut p)?;
            p = self.skip(p);

            if self.s.get(p) != Some(&b':') {
                return Err(self.bad(p, "':' was expected"));
            }

            p += 1;
            b.key(&key)?;
            self.emit(&mut p, b)?;
            p = self.skip(p);

            match self.s.get(p) {
                Some(b',') => p += 1,
                Some(b'}') => {
                    *pos = p + 1;
                    return b.end_object();
                }
                _ => return Err(self.bad(p, "',' or '}' was expected")),
            }
        }
    }

    fn emit_array<B: Builder + ?Sized>(&mut self, pos: &mut usize, b: &mut B) -> Result<()> {
        b.begin_array(0)?;
        let mut p = self.skip(*pos + 1);

        if self.s.get(p) == Some(&b']') {
            *pos = p + 1;
            return b.end_array();
        }

        loop {
            self.emit(&mut p, b)?;
            p = self.skip(p);

            match self.s.get(p) {
                Some(b',') => p += 1,
                Some(b']') => {
                    *pos = p + 1;
                    return b.end_array();
                }
                _ => return Err(self.bad(p, "',' or ']' was expected")),
            }
        }
    }
}

/// JSON text into a builder: each root, in turn, at the top level (C++
/// `parse_json(p, n, b, o)`; `numeric_arrays` and `last_duplicate` do not
/// apply).
///
/// # Errors
///
/// As [`parse_bytes`], and when the builder rejects an event.
pub fn parse_to<B: Builder + ?Sized>(s: &[u8], b: &mut B, o: &JsonReadOptions) -> Result<()> {
    let mut r = Reader::new(s, o, 0);
    // a UTF-8 byte order mark is skipped
    let mut at = r.skip(if s.starts_with(b"\xEF\xBB\xBF") { 3 } else { 0 });

    if at >= s.len() {
        return Err(Error::bad("json: no data"));
    }

    while at < s.len() {
        r.emit(&mut at, b)?;
        at = r.skip(at);
    }

    Ok(())
}

/// Appends `cp` as UTF-8.
fn push_utf8(out: &mut Vec<u8>, cp: u32) {
    match char::from_u32(cp) {
        Some(c) => {
            let mut buf = [0u8; 4];
            out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
        }
        // a surrogate that was never joined: the C++ writes it out as it is,
        // which UTF-8 cannot hold, so it becomes the replacement character
        None => out.extend_from_slice("\u{fffd}".as_bytes()),
    }
}

/// Whether a list of items is a rectangular nesting of numbers; its dimensions
/// if so.
fn rectangular(items: &[Value], dims: &mut Vec<u64>) -> bool {
    dims.clear();
    dims.push(items.len() as u64);

    if items.is_empty() {
        return false;
    }

    // inner lists already collapsed: all the same shape, doubles
    if let Value::Nd(a) = &items[0] {
        if a.dtype != DType::Double || a.order != Order::RowMajor {
            return false;
        }

        for it in &items[1..] {
            match it {
                Value::Nd(b) if b.dims == a.dims && b.dtype == DType::Double => {}
                _ => return false,
            }
        }

        dims.extend_from_slice(&a.dims);
        return true;
    }

    items
        .iter()
        .all(|it| matches!(it, Value::Number(n) if n.dtype() == DType::Double))
}

/// A rectangular list of numbers as one row-major N-D array of doubles.
fn numeric_array(items: &[Value], dims: &[u64]) -> Result<Value> {
    let mut a = NdArray::make(DType::Double, dims, Order::RowMajor, false)?;

    if let Value::Nd(inner) = &items[0] {
        let inner_bytes = inner.nbytes();
        let dst = a.bytes_mut();
        let mut at = 0usize;
        for it in items {
            if let Value::Nd(b) = it {
                dst[at..at + inner_bytes].copy_from_slice(b.bytes());
                at += inner_bytes;
            }
        }
    } else {
        for (k, it) in items.iter().enumerate() {
            let d = it.as_double()?;
            a.bytes_mut()[k * 8..k * 8 + 8].copy_from_slice(&d.to_le_bytes());
        }
    }

    Ok(Value::nd(a))
}

/// Whether a double prints otherwise than this literal, `-` and digits with a
/// fraction, when the count of its digits tells: up to 15 significant digits
/// come back from a double as they were, more than 17 never do, and a double
/// prints no `0` at the end of a fraction. None when it takes a closer look
/// (16 or 17 digits, an exponent, below 1e-4).
fn spelling_differs(text: &[u8]) -> Option<bool> {
    let t = text.strip_prefix(b"-").unwrap_or(text);
    let dot = t.iter().position(|c| !c.is_ascii_digit())?;
    let frac = t[dot..].strip_prefix(b".")?;
    let &last = frac.last()?;

    if t.starts_with(b"0.0000") || !frac.iter().all(u8::is_ascii_digit) {
        return None;
    }
    if last == b'0' {
        return Some(true);
    }
    let digits = if t[..dot] == *b"0" {
        frac.len() - frac.iter().take_while(|&&c| c == b'0').count()
    } else {
        dot + frac.len()
    };
    match digits {
        0..=15 => Some(false),
        16 | 17 => None,
        _ => Some(true),
    }
}

/// The canonical text of a decimal literal with a fraction or an exponent,
/// as decNumber (jq 1.7) writes it, when that text is plain: the digits with
/// leading zeros dropped and the point placed by the exponent, so `1.000`
/// stays `1.000`, `100e-2` is `1.00` and `0.0001e4` is `1`. None for a
/// whole literal, for text that is not a JSON number, and when decNumber
/// would use an exponent (a positive exponent, or below 1e-6).
pub fn decimal_spelling(text: &[u8]) -> Option<String> {
    let (neg, t) = match text.split_first() {
        Some((b'-', r)) => (true, r),
        _ => (false, text),
    };
    let (mant, exp) = match t.iter().position(|&c| c == b'e' || c == b'E') {
        Some(k) => (&t[..k], Some(&t[k + 1..])),
        None => (t, None),
    };
    let (int, frac) = match mant.iter().position(|&c| c == b'.') {
        Some(k) => (&mant[..k], &mant[k + 1..]),
        None => (mant, &[][..]),
    };

    if int.is_empty() || !int.iter().chain(frac).all(|c| c.is_ascii_digit()) {
        return None;
    }
    let dot = mant.contains(&b'.');
    if (dot && frac.is_empty()) || (!dot && exp.is_none()) {
        return None;
    }

    let mut e: i64 = match exp {
        Some(x) => {
            let (en, d) = match x.split_first() {
                Some((b'-', r)) => (true, r),
                Some((b'+', r)) => (false, r),
                _ => (false, x),
            };
            if d.is_empty() || d.len() > 9 || !d.iter().all(|c| c.is_ascii_digit()) {
                return None;
            }
            let v: i64 = std::str::from_utf8(d).ok()?.parse().ok()?;
            if en {
                -v
            } else {
                v
            }
        }
        None => 0,
    };
    e -= frac.len() as i64;

    let all: Vec<u8> = int.iter().chain(frac).copied().collect();
    let first = all.iter().position(|&c| c != b'0').unwrap_or(all.len() - 1);
    let digits = &all[first..];
    let adjusted = e + digits.len() as i64 - 1;

    if e > 0 || adjusted < -6 {
        return None;
    }

    let mut s = String::with_capacity(digits.len() + 9);
    if neg {
        s.push('-');
    }
    let point = digits.len() as i64 + e; // digits before the point
    if point > 0 {
        let k = point as usize;
        s.push_str(std::str::from_utf8(&digits[..k]).ok()?);
        if k < digits.len() {
            s.push('.');
            s.push_str(std::str::from_utf8(&digits[k..]).ok()?);
        }
    } else {
        s.push_str("0.");
        for _ in 0..-point {
            s.push('0');
        }
        s.push_str(std::str::from_utf8(digits).ok()?);
    }
    Some(s)
}

/// JSON text as a value: one value, or a list of them when the text holds
/// several.
///
/// # Errors
///
/// [`Error::Malformed`] with the byte offset when the text is not JSON.
pub fn parse(text: &str) -> Result<Value> {
    parse_bytes(text.as_bytes(), &JsonReadOptions::default())
}

/// JSON text as a value, with these options.
///
/// # Errors
///
/// [`Error::Malformed`] with the byte offset when the text is not JSON.
pub fn parse_bytes(s: &[u8], o: &JsonReadOptions) -> Result<Value> {
    let mut r = Reader {
        s,
        o,
        depth: 0,
        table: None,
        path: String::new(),
    };

    // a UTF-8 byte order mark is skipped
    let mut at = if s.len() >= 3 && &s[..3] == b"\xEF\xBB\xBF" {
        3
    } else {
        0
    };
    at = r.skip(at);

    let mut docs: Vec<Value> = Vec::new();

    while at < s.len() {
        docs.push(r.value(&mut at)?);
        at = r.skip(at);
    }

    if docs.is_empty() {
        return Err(Error::bad("json: no data"));
    }

    Ok(if docs.len() == 1 {
        docs.pop().unwrap()
    } else {
        Value::list(docs)
    })
}

/// Read a whole buffer as [`parse_bytes`], recording a locator for every root,
/// member and untyped-array item into `table` (the C++ `scan_mmap`'s JSON
/// path). The values themselves are the same the plain parse returns; the
/// caller that only wants the table drops them.
///
/// # Errors
///
/// [`Error::Malformed`] with the byte offset when the text is not JSON.
pub fn parse_bytes_scanned(s: &[u8], o: &JsonReadOptions, table: &mut MmapTable) -> Result<Value> {
    let mut r = Reader {
        s,
        o,
        depth: 0,
        table: Some(table),
        path: String::new(),
    };

    // a UTF-8 byte order mark is skipped
    let mut at = if s.len() >= 3 && &s[..3] == b"\xEF\xBB\xBF" {
        3
    } else {
        0
    };
    at = r.skip(at);

    let mut docs: Vec<Value> = Vec::new();
    // the first root's `before` counts from the start of the bytes (the white
    // space and mark before it are insignificant), as the C++ scan and jsonlab's
    // loadjson.m tables do
    let mut docstart = 0;

    while at < s.len() {
        // the roots are `$`, `$1`, ...; `before` is the white space between the
        // previous root's end and this one's start
        let root = if docs.is_empty() {
            "$".to_string()
        } else {
            format!("${}", docs.len())
        };
        let row = r.loc_open(&root, at, (at - docstart) as u64);
        let base = std::mem::replace(&mut r.path, root);
        let mut q = at;
        let v = r.value_at(&mut q)?;
        r.path = base;
        r.loc_close(row, q, (r.skip(q) - q) as u64);
        docs.push(v);
        docstart = q;
        at = r.skip(q);
    }

    if docs.is_empty() {
        return Err(Error::bad("json: no data"));
    }

    Ok(if docs.len() == 1 {
        docs.pop().unwrap()
    } else {
        Value::list(docs)
    })
}

/// A JSON string, with its quotes and no trailing white space: `"` `"` escaped,
/// a control as `\u00xx` (C++ `json_quote`, as the JSON-Mmap table writer uses
/// it).
pub fn quote(s: &str) -> String {
    // a UTF-8 string quotes to UTF-8: the bytes at or above 0x20 (which is
    // every byte of a multi-byte sequence) go out as they are
    String::from_utf8(quote_bytes(s.as_bytes())).expect("a UTF-8 string quotes to UTF-8")
}

/// [`quote`] over bytes: the bytes at or above 0x20 except `"` and `\` go out
/// as they are -- a byte that is not UTF-8 stays as it is, as C++'s
/// `std::string` output does -- and the rest are escaped (C++ `json_quote`).
pub fn quote_bytes(s: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() + 2);
    out.push(b'"');
    let mut run = 0usize;

    for (k, &c) in s.iter().enumerate() {
        let esc: Option<&str> = match c {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            0x08 => Some("\\b"),
            0x0c => Some("\\f"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            _ if c < 0x20 => Some(""),
            _ => None,
        };

        let Some(esc) = esc else { continue };

        out.extend_from_slice(&s[run..k]);
        run = k + 1;

        if esc.is_empty() {
            out.extend_from_slice(format!("\\u{c:04x}").as_bytes());
        } else {
            out.extend_from_slice(esc.as_bytes());
        }
    }

    out.extend_from_slice(&s[run..]);
    out.push(b'"');
    out
}

/// The value at `s[at]`, ending by `end` (the bytes are not read past it);
/// `at` is left past the value. C++ `parse_json(p, end, at, o)`.
///
/// # Errors
///
/// [`Error::Malformed`] with the byte offset when the text is not JSON.
pub fn parse_one_at(
    s: &[u8],
    end: usize,
    at: usize,
    o: &JsonReadOptions,
) -> Result<(Value, usize)> {
    let end = end.min(s.len());
    let mut r = Reader {
        s: &s[..end],
        o,
        depth: 0,
        table: None,
        path: String::new(),
    };
    let mut at = at.min(end);
    let v = r.value(&mut at)?;
    Ok((v, at))
}

/// The writer.
struct Writer<'a> {
    o: &'a JsonWriteOptions,
    /// The bytes written so far. A buffer, not a `String`: a string value that
    /// held bytes that are not UTF-8 writes them out as they are (as C++'s
    /// `std::string` output does), so a round trip is exact.
    out: Vec<u8>,
    /// Where the written value starts in `out`: the locators count from it
    /// (C++ `JsonWriter::origin`).
    origin: usize,
    /// The path of the top-level member or root-list container being written
    /// (C++ `JsonWriter::member`). The bytes: a member whose name is not UTF-8
    /// keeps its name bytes in the path, as C++'s `std::string` path does.
    member: Vec<u8>,
    /// Collect the JSON-Mmap locators of the written value (C++
    /// `JsonWriteOptions::locate`).
    loc: Option<&'a mut MmapTable>,
}

impl<'a> Writer<'a> {
    fn new(o: &'a JsonWriteOptions, loc: Option<&'a mut MmapTable>) -> Writer<'a> {
        let origin = 0;
        let member = if loc.is_some() {
            b"$".to_vec()
        } else {
            Vec::new()
        };
        Writer {
            o,
            out: Vec::new(),
            origin,
            member,
            loc,
        }
    }

    /// Append UTF-8 text.
    fn ws(&mut self, s: &str) {
        self.out.extend_from_slice(s.as_bytes());
    }

    /// Append one ASCII character.
    fn wc(&mut self, c: char) {
        debug_assert!(c.is_ascii());
        self.out.push(c as u8);
    }

    /// Append raw bytes, valid UTF-8 or not.
    fn wb(&mut self, b: &[u8]) {
        self.out.extend_from_slice(b);
    }

    /// A locator from `out[a]` to `out[b]` (the white space around it is
    /// measured once the write is done; C++ `JsonWriter::locate`). The path's
    /// bytes, so a member whose name is not UTF-8 keeps them.
    fn locate(&mut self, path: &[u8], a: usize, b: usize) {
        if let Some(loc) = self.loc.as_mut() {
            loc.entries.push(MmapEntry {
                path: Key::from(path),
                start: (a - self.origin) as u64 + 1,
                length: (b - a) as u64,
                before: 0,
                after: 0,
                fields: 4,
            });
        }
    }

    fn newline(&mut self, level: usize) {
        if self.o.indent.is_empty() {
            return;
        }

        self.wc('\n');
        for _ in 0..level {
            self.ws(&self.o.indent);
        }
    }

    /// An error when the tiles of a compressed array (`_ArrayZipData_`) hold NaN
    /// or an infinity as a tile's one value and these are written as null: null
    /// there is an empty tile, and reads as 0.
    fn check_tiles(&self, tiles: &Value) -> Result<()> {
        if matches!(self.o.nonfinite, NonFinite::JData | NonFinite::Literal) {
            return Ok(());
        }

        let lost = |x: &Value| x.is_number() && x.as_double().is_ok_and(|d| !d.is_finite());

        if tiles.items_ref().is_some_and(|t| t.iter().any(lost)) {
            return Err(Error::bad(
                "json: a tile of one value is NaN or an infinity: written as null it would read back as an empty \
                 tile (0); write NaN and infinities as JData strings (nonfinite 'jdata') or literals, or save \
                 without constant tiles",
            ));
        }

        Ok(())
    }

    fn nonfinite(&mut self, d: f64) {
        match self.o.nonfinite {
            NonFinite::Null | NonFinite::Auto => self.ws("null"),
            NonFinite::JData => {
                self.ws(if d.is_nan() {
                    "\"_NaN_\""
                } else if d > 0.0 {
                    "\"_Inf_\""
                } else {
                    "\"-_Inf_\""
                });
            }
            NonFinite::Literal => {
                self.ws(if d.is_nan() {
                    "NaN"
                } else if d > 0.0 {
                    "Infinity"
                } else {
                    "-Infinity"
                });
            }
        }
    }

    /// `.0` after a number that reads as an integer, when asked for.
    fn point(&mut self, start: usize) {
        if !self.o.float_point {
            return;
        }

        if !self.out[start..]
            .iter()
            .any(|&b| b == b'.' || b == b'e' || b == b'E')
        {
            self.ws(".0");
        }
    }

    /// A double: the digits of a whole number while it is whole and exact, else
    /// the shortest text that reads back as it.
    fn real(&mut self, d: f64, single: bool) {
        if !d.is_finite() {
            self.nonfinite(d);
            return;
        }

        let start = self.out.len();

        // a whole number a double holds exactly: its integer digits, whatever
        // the number of digits asks for
        if d == d.floor() && d.abs() < 9007199254740992.0 && !(d == 0.0 && d.is_sign_negative()) {
            ryu::write_i64(d as i64, &mut self.out);
            self.point(start);
            return;
        }

        // the digits go straight into the buffer: a document of many numbers
        // must not allocate a String per number (C++'s writer does the same)
        if self.o.float_digits <= 0 {
            if single {
                ryu::write_real_f32(d as f32, &mut self.out);
            } else {
                ryu::write_real_f64(d, &mut self.out);
            }
        } else {
            // a double has at most 17 significant digits: more would only print
            // noise
            let n = std::cmp::min(self.o.float_digits, 17) as usize;
            ryu::write_printf_g(d, n, &mut self.out);
        }

        self.point(start);
    }

    /// A number value.
    fn number(&mut self, v: &Value) {
        let t = v.dtype();

        if t.is_signed() {
            self.ws(&v.as_i64().unwrap_or_default().to_string());
        } else if t.is_integer() || t == DType::Byte {
            self.ws(&v.as_u64().unwrap_or_default().to_string());
        } else {
            let d = v.as_double().unwrap_or_default();
            self.real(d, t != DType::Double);
        }
    }

    /// A JSON string literal, with its quotes. The bytes go out as they are
    /// except for the ASCII escapes, so a string that held bytes that are not
    /// UTF-8 keeps them (a round trip is exact, as C++'s `std::string` does).
    fn string(&mut self, s: &[u8]) {
        self.wc('"');
        let mut run = 0usize;
        let mut k = 0usize;

        while k < s.len() {
            // skip 8 bytes at a time while none needs an escape (no quote,
            // backslash, control byte, or slash when slashes are escaped)
            if k + 8 <= s.len() && !needs_escape8(&s[k..k + 8], self.o.escape_slash) {
                k += 8;
                continue;
            }
            let at = k;
            let b = s[at];
            k += 1;
            let esc: Option<&str> = match b {
                b'"' => Some("\\\""),
                b'\\' => Some("\\\\"),
                0x08 => Some("\\b"),
                0x0C => Some("\\f"),
                b'\n' => Some("\\n"),
                b'\r' => Some("\\r"),
                b'\t' => Some("\\t"),
                b'/' if self.o.escape_slash => Some("\\/"),
                // only the ASCII controls are escaped: every other byte — a
                // UTF-8 continuation, a C1 control, a byte that is not UTF-8 at
                // all — goes out as it is
                0x00..=0x1F => Some(""),
                _ => None,
            };

            let Some(esc) = esc else { continue };

            self.wb(&s[run..at]);
            run = at + 1;

            if esc.is_empty() {
                self.ws(&format!("\\u{:04x}", b));
            } else {
                self.ws(esc);
            }
        }

        self.wb(&s[run..]);
        self.wc('"');
    }

    /// One element of an N-D array, in memory order.
    fn element(&mut self, a: &NdArray, k: usize) {
        let es = a.elem_size();
        let q = &a.bytes()[k * es..k * es + a.dtype.size()];

        match a.dtype {
            DType::Bool => self.ws(if q[0] != 0 { "true" } else { "false" }),
            DType::Int8 => self.ws(&i64::from(q[0] as i8).to_string()),
            DType::Int16 => self.ws(&i64::from(i16::from_le_bytes([q[0], q[1]])).to_string()),
            DType::Int32 => {
                self.ws(&i64::from(i32::from_le_bytes([q[0], q[1], q[2], q[3]])).to_string());
            }
            DType::Int64 => {
                self.ws(
                    &i64::from_le_bytes([q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]])
                        .to_string(),
                );
            }
            DType::UInt8 | DType::Byte => self.ws(&u64::from(q[0]).to_string()),
            DType::UInt16 => self.ws(&u64::from(u16::from_le_bytes([q[0], q[1]])).to_string()),
            DType::UInt32 => {
                self.ws(&u64::from(u32::from_le_bytes([q[0], q[1], q[2], q[3]])).to_string());
            }
            DType::UInt64 => {
                self.ws(
                    &u64::from_le_bytes([q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]])
                        .to_string(),
                );
            }
            DType::Char => self.string(q),
            _ => {
                let d = a.get(k);
                self.real(d, a.dtype != DType::Double);
            }
        }
    }

    /// A list nested `level` deep, indented from `indent`, walked in memory
    /// order.
    fn nested(&mut self, a: &NdArray, level: usize, indent: usize, k: &mut usize) {
        self.wc('[');
        let len = a.dims[level] as usize;
        let inner = level + 1 == a.dims.len();

        for i in 0..len {
            if i != 0 {
                self.wc(',');
            }

            if inner {
                self.element(a, *k);
                *k += 1;
            } else {
                self.newline(indent + 1);
                self.nested(a, level + 1, indent + 1, k);
            }
        }

        if !inner && len != 0 {
            self.newline(indent);
        }

        self.wc(']');
    }

    /// An N-D array as nested lists in row-major order.
    fn ndarray(&mut self, a0: &NdArray, level: usize) -> Result<()> {
        if a0.complex {
            return Err(Error::bad(
                "json: complex arrays have no JSON form; encode them as JData first",
            ));
        }

        // a 1-D char array is text
        if a0.dtype == DType::Char && a0.dims.len() == 1 {
            self.string(a0.bytes());
            return Ok(());
        }

        let a;
        let src = if a0.order == Order::RowMajor || a0.order_free() {
            a0
        } else {
            a = a0.to_order(Order::RowMajor);
            &a
        };

        NdArray::check_rows(&src.dims, "json")?;
        let mut k = 0usize;
        self.nested(src, 0, level, &mut k);
        Ok(())
    }

    /// Any value, deep ones on a new stack segment when the stack runs low.
    fn any(&mut self, v: &Value, level: usize) -> Result<()> {
        crate::stack::guard_deep(level, || self.any_here(v, level))
    }

    /// Any value.
    fn any_here(&mut self, v: &Value, level: usize) -> Result<()> {
        match v {
            Value::Null => self.ws("null"),
            Value::Bool(b) => self.ws(if *b { "true" } else { "false" }),
            Value::Number(_) => self.number(v),
            Value::String(s) => self.string(s),
            Value::BigNum(s) => self.ws(&String::from_utf8_lossy(s)),
            Value::Array(items) => {
                self.wc('[');

                for (k, it) in items.items.iter().enumerate() {
                    if k != 0 {
                        self.wc(',');
                    }

                    self.newline(level + 1);

                    if self.loc.is_some()
                        && level == 0
                        && (it.is_array() || it.is_object() || it.is_ndarray())
                    {
                        // the containers in a root list: each one located
                        // (records, rows; not single numbers)
                        let member = mmap::mmap_item("$", k as u64).into_bytes();
                        self.member = member.clone();
                        let a = self.out.len();
                        self.any(it, level + 1)?;
                        let b = self.out.len();
                        self.locate(&member, a, b);
                    } else {
                        self.any(it, level + 1)?;
                    }
                }

                if !items.items.is_empty() {
                    self.newline(level);
                }

                self.wc(']');
            }
            Value::Object(members) => {
                self.wc('{');

                for (k, (key, val)) in members.iter().enumerate() {
                    if k != 0 {
                        self.wc(',');
                    }

                    if key.as_bytes() == b"_ArrayZipData_" {
                        self.check_tiles(val)?;
                    }

                    self.newline(level + 1);
                    self.string(key.as_bytes());
                    self.wc(':');

                    if !self.o.indent.is_empty() {
                        self.wc(' ');
                    }

                    // The locator path holds the member's name bytes, so a
                    // member whose name is not UTF-8 gets a locator too, with
                    // its name bytes as they are -- as C++'s `std::string` path
                    // does, and byte-identically.
                    if self.loc.is_some()
                        && (level == 0 || (level == 1 && mmap::payload_key_bytes(key.as_bytes())))
                    {
                        let path = if level == 0 {
                            mmap::mmap_member_bytes(b"$", key.as_bytes())
                        } else {
                            mmap::mmap_member_bytes(&self.member, key.as_bytes())
                        };
                        let a = self.out.len();

                        if level == 0 {
                            self.member = path.clone();
                        }

                        self.any(val, level + 1)?;
                        let b = self.out.len();

                        // a payload member deeper down is located only when
                        // large enough to be worth reading alone
                        if level == 0 || (b - a) as u64 >= mmap::PAYLOAD_LOCATOR_MIN {
                            self.locate(&path, a, b);
                        }
                    } else {
                        self.any(val, level + 1)?;
                    }
                }

                if !members.is_empty() {
                    self.newline(level);
                }

                self.wc('}');
            }
            Value::Nd(a) => self.ndarray(a, level)?,
            Value::Ext(_) => {
                return Err(Error::bad(
                    "json: extension values have no JSON form; encode them as JData first",
                ));
            }
        }

        Ok(())
    }
}

/// JSON text for a value, with these options.
///
/// # Errors
///
/// [`Error::Malformed`] for an N-D array or an extension, which have no JSON
/// form of their own.
pub fn dump(v: &Value, o: &JsonWriteOptions) -> Result<String> {
    Ok(String::from_utf8_lossy(&dump_bytes(v, o)?).into_owned())
}

/// The JSON **bytes** of a value: a string value that held bytes that are not
/// UTF-8 keeps them, so a round trip is exact (as C++'s `std::string` output
/// does). [`dump`] is the same bytes read as text, lossily for the few bytes
/// that are not UTF-8.
///
/// # Errors
///
/// [`Error::Malformed`] for an N-D array or an extension, which have no JSON
/// form of their own.
pub fn dump_bytes(v: &Value, o: &JsonWriteOptions) -> Result<Vec<u8>> {
    let mut w = Writer::new(o, None);
    w.any(v, 0)?;

    if o.final_newline {
        w.out.push(b'\n');
    }

    Ok(w.out)
}

/// The JSON text of a value and its JSON-Mmap locators (C++ `dump_json` with
/// `JsonWriteOptions::locate`): the document itself, every member of the top
/// level, every container of a root list, and the payload members of those
/// containers when large enough to be worth reading alone.
///
/// # Errors
///
/// As [`dump`].
pub fn dump_located(v: &Value, o: &JsonWriteOptions) -> Result<(Vec<u8>, MmapTable)> {
    let mut loc = MmapTable::default();
    let mut out = {
        let mut w = Writer::new(o, Some(&mut loc));
        let a = w.out.len();
        w.any(v, 0)?;
        w.locate(b"$", a, w.out.len());
        w.out
    }; // the writer ends here, and with it the borrow of the table

    // the white space around each value: room an in-place update may use
    let bytes = out.as_slice();

    for e in &mut loc.entries {
        let s = e.start as usize;
        let t = s + e.length as usize;
        let mut b = 0usize;
        let mut f = 0usize;

        while s - b > 0 && is_ws(bytes[s - b - 1]) {
            b += 1;
        }

        while t + f < bytes.len() && is_ws(bytes[t + f]) {
            f += 1;
        }

        e.before = b as u64;
        e.after = f as u64;
    }

    if o.final_newline {
        out.push(b'\n');
    }

    // the bytes as the writer made them: a `String` here would validate and
    // copy the document, and replace any byte that is not UTF-8 -- the writer
    // keeps those bytes as they are (a `Vec<u8>`, not a `String`), so hand them
    // on as they are
    Ok((out, loc))
}

/// Whether any of 8 bytes needs an escape in a JSON string: a quote, a
/// backslash, a byte below 0x20, or a slash when slashes are escaped (the
/// zero-byte test on each pattern; no false negatives, so a clear word is
/// copied as it is).
fn needs_escape8(w: &[u8], slash: bool) -> bool {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const HIGH: u64 = 0x8080_8080_8080_8080;
    let w = u64::from_le_bytes(w.try_into().expect("8 bytes"));
    let zero = |x: u64| x.wrapping_sub(ONES) & !x & HIGH;
    let ctl = w.wrapping_sub(ONES * 0x20) & !w & HIGH;
    let mut hit = ctl | zero(w ^ (ONES * b'"' as u64)) | zero(w ^ (ONES * b'\\' as u64));
    if slash {
        hit |= zero(w ^ (ONES * b'/' as u64));
    }
    hit != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_literals() {
        for (t, want) in [
            ("1.000", Some("1.000")),
            ("100e-2", Some("1.00")),
            ("1e+0", Some("1")),
            ("0.0001e4", Some("1")),
            ("-0.0", Some("-0.0")),
            ("0.000", Some("0.000")),
            ("0.0000012", Some("0.0000012")),
            ("0.00000012", None),
            ("1.5e3", None),
            ("12", None),
            ("1.", None),
            ("1e", None),
        ] {
            assert_eq!(decimal_spelling(t.as_bytes()).as_deref(), want, "{t}");
        }

        // the count of the digits tells the same as the text a double prints
        let mut seed = 1u64;
        let mut told = 0;
        for i in 0..200_000 {
            let mut next = |n: u64| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (seed >> 33) % n
            };
            let neg = if next(4) == 0 { "-" } else { "" };
            let int = match next(3) {
                0 => "0".to_string(),
                1 => (1 + next(999)).to_string(),
                _ => (1 + next(1 << 31) * next(100_000)).to_string(),
            };
            let mut frac = "0".repeat(next(4) as usize * (i % 2));
            for _ in 0..=next(18) {
                frac.push(char::from(b'0' + next(10) as u8));
            }
            let t = format!("{neg}{int}.{frac}");
            let Some(differs) = spelling_differs(t.as_bytes()) else {
                continue;
            };
            told += 1;
            let canon = decimal_spelling(t.as_bytes()).unwrap();
            let shown = format!("{}", t.parse::<f64>().unwrap());
            assert_eq!(canon, t);
            assert_eq!(differs, canon != shown, "{t} {shown}");
        }
        assert!(told > 100_000, "{told}");

        let o = JsonReadOptions {
            decimal_literals: true,
            ..Default::default()
        };
        let v = parse_bytes(
            b"[1.000, 1.5, 0.1, 1e2, 3.141592653589793238, 12, 1e-5]",
            &o,
        )
        .unwrap();
        let Value::Array(a) = &v else { panic!() };
        let kinds: Vec<String> = a
            .items
            .iter()
            .map(|x| match x {
                Value::BigNum(b) => String::from_utf8_lossy(b).into_owned(),
                Value::Number(n) => format!("{:?}", n.dtype()),
                _ => "?".into(),
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "1.000",
                "Double",
                "Double",
                "Double",
                "3.141592653589793238",
                "Double",
                "0.00001",
            ]
        );
    }

    #[test]
    fn the_last_duplicate_can_win() {
        let o = JsonReadOptions {
            last_duplicate: true,
            ..Default::default()
        };
        let read = |t: &str, o: &JsonReadOptions| {
            let v = parse_bytes(t.as_bytes(), o).unwrap();
            dump(&v, &JsonWriteOptions::default()).unwrap()
        };
        let t = r#"{"a":1,"b":{"c":2,"c":3},"a":4}"#;
        assert_eq!(read(t, &o), r#"{"a":4,"b":{"c":3}}"#);
        assert_eq!(read(t, &JsonReadOptions::default()), t);
        // more members than are compared pairwise
        let many = |last: &str| {
            let m: Vec<String> = (0..40).map(|i| format!("\"k{i}\":{i}")).collect();
            format!("{{{}{last}}}", m.join(","))
        };
        assert_eq!(read(&many(""), &o), many(""));
        assert_eq!(
            read(&many(",\"k0\":99"), &o),
            many("").replace("\"k0\":0", "\"k0\":99")
        );
        // the binary formats
        let v = parse_bytes(t.as_bytes(), &JsonReadOptions::default()).unwrap();
        let ro = crate::bjdata::ReadOptions {
            last_duplicate: true,
            ..Default::default()
        };
        for (f, keep) in [
            (crate::api::Format::Bjdata, false),
            (crate::api::Format::MessagePack, false),
            (crate::api::Format::Bjdata, true),
        ] {
            let so = crate::api::SaveOptions {
                format: f,
                ..Default::default()
            };
            let b = crate::api::save_bytes(&v, &so).unwrap();
            let ro = if keep { Default::default() } else { ro.clone() };
            let (w, _) = if f == crate::api::Format::Bjdata {
                crate::bjdata::parse_at(&b, &ro).unwrap()
            } else {
                crate::msgpack::parse_at(&b, &ro).unwrap()
            };
            assert_eq!(w.as_object().unwrap().len(), if keep { 3 } else { 2 });
        }
    }

    #[test]
    fn jq_nan_literals() {
        let jq = JsonReadOptions {
            nan_literals: true,
            ..Default::default()
        };
        let v = parse_bytes(b"[nan,-nan,NaN,-NaN,nan1234,Infinity,-Infinity,null]", &jq).unwrap();
        let items = v.as_array().unwrap();
        for x in &items[..5] {
            assert!(x.as_double().unwrap().is_nan(), "{x:?}");
        }
        assert_eq!(items[6].as_double().unwrap(), f64::NEG_INFINITY);
        assert!(items[7].is_null());
        // off by default: only NaN/Infinity, as before
        let d = JsonReadOptions::default();
        assert!(parse_bytes(b"nan", &d).is_err());
        assert!(parse_bytes(b"-NaN", &d).is_err());
        assert!(parse_bytes(b"NaN", &d)
            .unwrap()
            .as_double()
            .unwrap()
            .is_nan());
        assert!(parse_bytes(b"nul", &jq).is_err());
    }

    #[test]
    fn strings_are_escaped_at_every_offset() {
        // the writer skips 8 plain bytes at a time: each escapable byte at
        // each offset must still be escaped, and the text read back as it was
        for slash in [false, true] {
            let o = JsonWriteOptions {
                escape_slash: slash,
                ..Default::default()
            };
            for n in 0..24usize {
                for special in [b'"', b'\\', b'\n', 0x01, 0x1F, b'/', 0xC3] {
                    let mut t: Vec<u8> = (0..n).map(|k| b'a' + (k % 26) as u8).collect();
                    t.push(special);
                    t.extend_from_slice(b"0123456789abcdef");
                    let out = dump_bytes(&Value::string_bytes(&t), &o).unwrap();
                    let back = parse_bytes(&out, &JsonReadOptions::default()).unwrap();
                    assert_eq!(back, Value::string_bytes(&t), "n={n} byte={special:#x}");
                    let raw = out[1..out.len() - 1]
                        .iter()
                        .filter(|&&b| b == special)
                        .count();
                    match special {
                        // an escaped quote keeps its quote byte; the round trip checks it
                        b'\n' | 0x01 | 0x1F => {
                            assert_eq!(raw, 0, "n={n} {special:#x} escaped")
                        }
                        b'/' => assert_eq!(
                            out.windows(2).any(|w| w == b"\\/"),
                            slash,
                            "n={n} slash escaped only when asked"
                        ),
                        _ => {}
                    }
                }
            }
        }
    }

    #[test]
    fn strings_end_at_the_right_byte_whatever_their_alignment() {
        // the run scan tests 8 bytes at a time: a quote, an escape or a
        // control character at every offset of a long string, with bytes
        // above 0x7F around it, must be found exactly
        let o = JsonReadOptions::default();
        for n in 0..40usize {
            let body: Vec<u8> = (0..n)
                .map(|k| {
                    if k % 3 == 0 {
                        0xC3
                    } else {
                        b'a' + (k % 26) as u8
                    }
                })
                .collect();
            let mut doc = b"[\"".to_vec();
            doc.extend_from_slice(&body);
            doc.extend_from_slice(b"\",1]");
            let v = parse_bytes(&doc, &o).unwrap();
            assert_eq!(
                v.as_array().unwrap()[0],
                Value::string_bytes(&body),
                "n={n}"
            );

            // an escaped quote at offset n
            let mut esc = b"\"".to_vec();
            esc.extend_from_slice(&body);
            esc.extend_from_slice(b"\\\"tail\"");
            let mut want = body.clone();
            want.extend_from_slice(b"\"tail");
            assert_eq!(
                parse_bytes(&esc, &o).unwrap(),
                Value::string_bytes(&want),
                "n={n}"
            );

            // a raw control character at offset n is an error
            let mut bad = b"\"".to_vec();
            bad.extend_from_slice(&body);
            bad.push(0x09);
            bad.extend_from_slice(b"x\"");
            assert!(parse_bytes(&bad, &o).is_err(), "n={n}");
        }
    }

    #[test]
    fn the_scalar_values_round_trip() {
        assert_eq!(parse("null").unwrap(), Value::Null);
        assert_eq!(parse("true").unwrap(), Value::Bool(true));
        assert_eq!(parse("false").unwrap(), Value::Bool(false));
        // without the integers option a whole number is a double
        assert_eq!(parse("123").unwrap().as_double().unwrap(), 123.0);
        assert!(!parse("123").unwrap().is_integer());
        assert_eq!(parse("\"text\"").unwrap(), Value::string("text"));
        assert_eq!(parse("\"a\\nb\"").unwrap(), Value::string("a\nb"));
        assert_eq!(parse("\"\\u0041\"").unwrap(), Value::string("A"));
        assert_eq!(
            parse("\"\\ud83d\\ude00\"").unwrap(),
            Value::string("\u{1F600}")
        );
    }

    #[test]
    fn containers_round_trip() {
        let v = parse("[1, 2, [3, 4], {\"a\": null}]").unwrap();
        assert!(v.is_array());
        assert_eq!(v.size(), 4);
        assert_eq!(v.index(3).unwrap().at("a").unwrap(), &Value::Null);

        assert_eq!(parse("[]").unwrap(), Value::array());
        assert_eq!(parse("{}").unwrap(), Value::object());
        assert_eq!(parse("[[]]").unwrap(), Value::list(vec![Value::array()]));

        // several documents become a list
        let v = parse("1 2 3").unwrap();
        assert_eq!(v.size(), 3);
        assert!(parse("").is_err());
        assert!(parse("  ").is_err());
    }

    #[test]
    fn a_byte_order_mark_is_skipped() {
        let v = parse_bytes(b"\xEF\xBB\xBF42", &JsonReadOptions::default()).unwrap();
        assert_eq!(v.as_i64().unwrap(), 42);
    }

    #[test]
    fn whole_numbers_stay_integers() {
        let o = JsonReadOptions {
            integers: true,
            ..Default::default()
        };
        let v = parse_bytes(b"42", &o).unwrap();
        assert!(v.is_integer());
        assert_eq!(v.dtype(), DType::Int64);
        assert_eq!(v.as_i64().unwrap(), 42);

        // beyond int64: a big number, as its raw bytes
        let v = parse_bytes(b"123456789012345678901234567890", &o).unwrap();
        assert!(v.is_bignum());
        assert_eq!(v.as_bytes().unwrap(), b"123456789012345678901234567890");

        // a fraction is still a double
        let v = parse_bytes(b"1.5", &o).unwrap();
        assert!(v.is_float());
        assert_eq!(v.as_double().unwrap(), 1.5);
    }

    #[test]
    fn a_whole_number_beyond_two_to_the_fifty_three_keeps_its_precision() {
        // with big_integers, a 20-digit number that fits u64 stays exact
        let v = parse("18446744073709551615").unwrap();
        assert!(v.is_unsigned());
        assert_eq!(v.as_u64().unwrap(), u64::MAX);

        // and one above it becomes a double
        let v = parse("99999999999999999999").unwrap();
        assert!(v.is_float());

        // a negative one stays an int64 while it fits
        let v = parse("-9223372036854775808").unwrap();
        assert_eq!(v.as_i64().unwrap(), i64::MIN);
    }

    #[test]
    fn the_number_grammar_is_enforced() {
        assert!(parse("01").is_err()); // a leading zero
        assert!(parse("1.").is_err()); // no digit after the point
        assert!(parse(".5").is_err()); // no digit before the point
        assert!(parse("1e").is_err()); // no digit in the exponent
        assert!(parse("1e+").is_err());
        assert!(parse("+1").is_err()); // no leading plus
        assert!(parse("0x10").is_err());
        assert!(parse("-").is_err());
        assert!(parse("tru").is_err());
        assert!(parse("[1,").is_err());
        assert!(parse("{\"a\" 1}").is_err());
        assert!(parse("{\"a\": 1,}").is_err());
        assert!(parse("\"unterminated").is_err());
        assert!(parse("\"\\q\"").is_err()); // an unknown escape
        assert!(parse("\"\\u12\"").is_err()); // too few digits
        assert!(parse("\"a\u{1}b\"").is_err()); // a control character
    }

    #[test]
    fn the_nestings_are_limited() {
        let o = JsonReadOptions {
            max_depth: 4,
            ..Default::default()
        };
        assert!(parse_bytes(b"[[[[[]]]]]", &o).is_err()); // five nestings
        assert!(parse_bytes(b"[[[[]]]]", &o).is_ok()); // four are allowed
        assert!(parse_bytes("[[[[]]]]".as_bytes(), &JsonReadOptions::default()).is_ok());
    }

    #[test]
    fn the_literals_outside_json_are_optional() {
        let v = parse("[NaN, Infinity, -Infinity]").unwrap();
        assert!(v.index(0).unwrap().as_double().unwrap().is_nan());
        assert_eq!(v.index(1).unwrap().as_double().unwrap(), f64::INFINITY);
        assert_eq!(v.index(2).unwrap().as_double().unwrap(), f64::NEG_INFINITY);

        let o = JsonReadOptions {
            allow_nan: false,
            ..Default::default()
        };
        assert!(parse_bytes(b"[NaN]", &o).is_err());
    }

    #[test]
    fn rectangular_lists_can_become_one_array() {
        let o = JsonReadOptions {
            numeric_arrays: true,
            ..Default::default()
        };
        let v = parse_bytes("[[1, 2, 3], [4, 5, 6]]".as_bytes(), &o).unwrap();
        let a = v.as_ndarray().unwrap();
        assert_eq!(a.dims, vec![2, 3]);
        assert_eq!(a.dtype, DType::Double);
        assert_eq!(a.get(0), 1.0);
        assert_eq!(a.get(5), 6.0);

        // a ragged list stays a list
        let v = parse_bytes("[[1, 2], [3]]".as_bytes(), &o).unwrap();
        assert!(v.is_array());

        // so does one holding anything but numbers
        let v = parse_bytes("[[1, \"a\"]]".as_bytes(), &o).unwrap();
        assert!(v.is_array());

        // and an empty list is not rectangular
        let v = parse_bytes("[]".as_bytes(), &o).unwrap();
        assert!(v.is_array() && v.is_empty());

        // nested arrays collapse twice
        let v = parse_bytes("[[1, 2], [3, 4]]".as_bytes(), &JsonReadOptions::default()).unwrap();
        let o2 = JsonReadOptions {
            numeric_arrays: true,
            ..Default::default()
        };
        let v2 = parse_bytes(
            dump(&v, &JsonWriteOptions::default()).unwrap().as_bytes(),
            &o2,
        )
        .unwrap();
        assert!(v2.as_ndarray().is_ok());
    }

    #[test]
    fn the_writer_writes_compact_json() {
        let v = parse("[1, 2, {\"a\": \"b\"}]").unwrap();
        assert_eq!(
            dump(&v, &JsonWriteOptions::default()).unwrap(),
            "[1,2,{\"a\":\"b\"}]"
        );
    }

    #[test]
    fn the_writer_indents() {
        let v = parse("{\"a\": [1, 2], \"b\": {}}").unwrap();
        let o = JsonWriteOptions::pretty(2);
        assert_eq!(
            dump(&v, &o).unwrap(),
            "{\n  \"a\": [\n    1,\n    2\n  ],\n  \"b\": {}\n}"
        );
    }

    #[test]
    fn the_writer_keeps_a_double_a_double() {
        let o = JsonWriteOptions {
            float_point: true,
            ..Default::default()
        };
        assert_eq!(
            dump(
                &Value::Number(crate::value::Number::float(1.0, DType::Double)),
                &o
            )
            .unwrap(),
            "1.0"
        );
        assert_eq!(
            dump(
                &Value::Number(crate::value::Number::float(-0.0, DType::Double)),
                &o
            )
            .unwrap(),
            "-0.0"
        );
        assert_eq!(
            dump(
                &Value::Number(crate::value::Number::float(1.5, DType::Double)),
                &o
            )
            .unwrap(),
            "1.5"
        );

        // without it, a whole double is written as an integer
        let o = JsonWriteOptions::default();
        assert_eq!(
            dump(
                &Value::Number(crate::value::Number::float(1.0, DType::Double)),
                &o
            )
            .unwrap(),
            "1"
        );
    }

    #[test]
    fn the_writer_escapes_what_must_be_escaped() {
        let v = Value::string("a\"b\\c\nd\te\rf\u{8}\u{c}/g\u{1}h");
        let t = dump(&v, &JsonWriteOptions::default()).unwrap();
        assert_eq!(t, "\"a\\\"b\\\\c\\nd\\te\\rf\\b\\f/g\\u0001h\"");
        assert_eq!(parse(&t).unwrap(), v);

        // and the slash only when asked
        let o = JsonWriteOptions {
            escape_slash: true,
            ..Default::default()
        };
        assert_eq!(dump(&Value::string("a/b"), &o).unwrap(), "\"a\\/b\"");
    }

    #[test]
    fn the_writer_handles_the_numbers_of_every_type() {
        let v = Value::list(vec![
            Value::integer(-5, DType::Int8),
            Value::uinteger(200, DType::UInt16),
            Value::integer(i64::MIN, DType::Int64),
            Value::uinteger(u64::MAX, DType::UInt64),
            Value::Number(crate::value::Number::float(1.5, DType::Half)),
        ]);
        let t = dump(&v, &JsonWriteOptions::default()).unwrap();
        assert_eq!(t, "[-5,200,-9223372036854775808,18446744073709551615,1.5]");
    }

    #[test]
    fn the_writer_writes_a_non_finite_as_the_options_say() {
        let d = f64::NAN;
        let v = Value::Number(crate::value::Number::float(d, DType::Double));

        for (o, want) in [
            (NonFinite::Null, "null"),
            (NonFinite::Auto, "null"),
            (NonFinite::JData, "\"_NaN_\""),
            (NonFinite::Literal, "NaN"),
        ] {
            let opts = JsonWriteOptions {
                nonfinite: o,
                ..Default::default()
            };
            assert_eq!(dump(&v, &opts).unwrap(), want);
        }

        let opts = JsonWriteOptions {
            nonfinite: NonFinite::JData,
            ..Default::default()
        };
        let inf = Value::Number(crate::value::Number::float(f64::INFINITY, DType::Double));
        let ninf = Value::Number(crate::value::Number::float(
            f64::NEG_INFINITY,
            DType::Double,
        ));
        assert_eq!(dump(&inf, &opts).unwrap(), "\"_Inf_\"");
        assert_eq!(dump(&ninf, &opts).unwrap(), "\"-_Inf_\"");
    }

    #[test]
    fn the_writer_writes_an_nd_array_as_nested_lists() {
        let mut a = NdArray::make(DType::Int32, &[2, 3], Order::RowMajor, false).unwrap();
        for i in 0..6 {
            a.bytes_mut()[i * 4..i * 4 + 4].copy_from_slice(&(i as i32).to_le_bytes());
        }

        assert_eq!(
            dump(&Value::nd(a.clone()), &JsonWriteOptions::default()).unwrap(),
            "[[0,1,2],[3,4,5]]"
        );
        // only the outer level is broken over lines: the inner lists stay short
        assert_eq!(
            dump(&Value::nd(a.clone()), &JsonWriteOptions::pretty(1)).unwrap(),
            "[\n [0,1,2],\n [3,4,5]\n]"
        );

        // a column-major array is written in row-major order, so its logical
        // content is the same however it is stored
        let c = a.to_order(Order::ColMajor);
        assert_eq!(
            dump(&Value::nd(c), &JsonWriteOptions::default()).unwrap(),
            "[[0,1,2],[3,4,5]]"
        );

        // a 1-D char array is text
        let mut t = NdArray::make(DType::Char, &[3], Order::RowMajor, false).unwrap();
        t.bytes_mut().copy_from_slice(b"abc");
        assert_eq!(
            dump(&Value::nd(t), &JsonWriteOptions::default()).unwrap(),
            "\"abc\""
        );

        // a complex array has no JSON form
        let cx = NdArray::make(DType::Double, &[2], Order::RowMajor, true).unwrap();
        assert!(dump(&Value::nd(cx), &JsonWriteOptions::default()).is_err());
    }

    #[test]
    fn an_extension_has_no_json_form() {
        assert!(dump(&Value::extension(1, vec![0]), &JsonWriteOptions::default()).is_err());
    }

    #[test]
    fn a_final_newline_can_be_asked_for() {
        let o = JsonWriteOptions {
            final_newline: true,
            ..Default::default()
        };
        assert_eq!(dump(&Value::integer(1, DType::Int64), &o).unwrap(), "1\n");
    }

    #[test]
    fn the_fixed_digits_option_works() {
        let v = Value::Number(crate::value::Number::float(1234.56789, DType::Double));
        let o = JsonWriteOptions {
            float_digits: 4,
            ..Default::default()
        };
        // %.4g of 1234.56789 rounds to four digits, and its exponent is below
        // the precision, so they stay in fixed notation
        let t = dump(&v, &o).unwrap();
        assert_eq!(t, "1235");
        assert_eq!(t.parse::<f64>().unwrap(), 1235.0);
    }

    #[test]
    fn the_fixed_digits_option_keeps_whole_numbers_whole() {
        let o = JsonWriteOptions {
            float_digits: 5,
            ..Default::default()
        };
        let v = parse_bytes(
            b"[6,8,1000000,9007199254740991,1.5,2.0,-0.0]",
            &JsonReadOptions::default(),
        )
        .unwrap();
        // a whole double keeps its integer digits, and an integer value its own
        assert_eq!(
            dump(&v, &o).unwrap(),
            "[6,8,1000000,9007199254740991,1.5,2,-0]"
        );
    }

    #[test]
    fn the_fixed_digits_option_strips_the_trailing_zeros() {
        let o = JsonWriteOptions {
            float_digits: 6,
            ..Default::default()
        };
        let v = parse_bytes(
            b"[1e-300,2.718281828459045,-0.47350891075246482]",
            &JsonReadOptions::default(),
        )
        .unwrap();
        assert_eq!(dump(&v, &o).unwrap(), "[1e-300,2.71828,-0.473509]");
    }

    #[test]
    fn a_broken_text_says_what_and_where() {
        let o = JsonReadOptions::default();
        let bad = [
            (
                "\"abc\\",
                "json: the text ends right after an escape character at byte 5",
            ),
            (
                "\"\\uZZ00\"",
                "json: a \\u escape needs four hexadecimal digits at byte 4",
            ),
            (
                "{\"a\":1 \"b\":2}",
                "json: ',' or '}' was expected at byte 8",
            ),
            ("{\"a\" 1}", "json: ':' was expected at byte 6"),
            ("{1:2}", "json: a member name was expected at byte 2"),
            ("[1 2]", "json: ',' or ']' was expected at byte 4"),
            ("[1,2,]", "json: a value was expected at byte 6"),
            (
                "[1e]",
                "json: a digit was expected in the exponent at byte 4",
            ),
            ("[01]", "json: a number with a leading zero at byte 2"),
            ("[1.]", "json: a digit was expected after '.' at byte 4"),
            ("[nul]", "json: a value was expected at byte 2"),
            ("", "json: no data"),
            ("   ", "json: no data"),
        ];

        for (text, want) in bad {
            let e = parse_bytes(text.as_bytes(), &o).unwrap_err();
            assert_eq!(e.to_string(), want, "for {text:?}");
        }
    }

    #[test]
    fn the_integer_options_keep_whole_numbers() {
        let o = JsonReadOptions {
            integers: true,
            ..Default::default()
        };

        // a whole number is an integer, and one past 2^63 a big number
        assert_eq!(
            parse_bytes(b"[1,-2,9223372036854775807]", &o)
                .unwrap()
                .index(0)
                .unwrap()
                .as_i64()
                .unwrap(),
            1
        );
        assert_eq!(
            parse_bytes(b"18446744073709551615", &o)
                .unwrap()
                .as_u64()
                .unwrap(),
            u64::MAX
        );
        assert_eq!(
            parse_bytes(b"123456789012345678901234567890", &o).unwrap(),
            Value::bignum("123456789012345678901234567890")
        );
        // and a fraction is still a double
        assert!(!parse_bytes(b"1.5", &o).unwrap().is_integer());
    }

    #[test]
    fn big_integers_keep_what_a_double_cannot_hold() {
        let o = JsonReadOptions::default();
        // past 2^53 a whole number stays exact
        let v = parse_bytes(b"9007199254740993", &o).unwrap();
        assert!(v.is_integer());
        assert_eq!(v.as_i64().unwrap(), 9007199254740993);
        // as does a negative one down to -2^63
        assert_eq!(
            parse_bytes(b"-9223372036854775808", &o)
                .unwrap()
                .as_i64()
                .unwrap(),
            i64::MIN
        );
        // and one past 10^19 that still fits 64 bits
        assert_eq!(
            parse_bytes(b"18446744073709551615", &o)
                .unwrap()
                .as_u64()
                .unwrap(),
            u64::MAX
        );

        // off: every whole number is a double
        let o = JsonReadOptions {
            big_integers: false,
            ..Default::default()
        };
        let v = parse_bytes(b"9007199254740993", &o).unwrap();
        assert!(!v.is_integer());
        assert_eq!(v.as_double().unwrap(), 9007199254740993.0);
    }

    #[test]
    fn a_number_beyond_a_double_is_not_a_number() {
        let o = JsonReadOptions::default();
        // an exponent too large for a double is an infinity, which writes as null
        assert_eq!(
            parse_bytes(b"1e99999", &o).unwrap().as_double().unwrap(),
            f64::INFINITY
        );
        assert_eq!(
            dump(
                &parse_bytes(b"1e99999", &o).unwrap(),
                &JsonWriteOptions::default()
            )
            .unwrap(),
            "null"
        );
        // a zero of any exponent is still a zero
        assert_eq!(parse_bytes(b"0e999", &o).unwrap().as_double().unwrap(), 0.0);
        // and a fraction past 19 digits takes the general path
        assert_eq!(
            parse_bytes(b"0.0000000000000000000000001", &o)
                .unwrap()
                .as_double()
                .unwrap(),
            1e-25
        );
    }

    #[test]
    fn a_lone_surrogate_becomes_a_replacement_character() {
        // C++ jdai keeps the surrogate as UTF-8 that is not quite UTF-8; a Rust
        // string cannot hold it, so it becomes U+FFFD
        assert_eq!(parse("\"\\uD800\"").unwrap(), Value::string("\u{FFFD}"));
        assert_eq!(parse("\"\\uDC00\"").unwrap(), Value::string("\u{FFFD}"));
        // a pair is one character
        assert_eq!(
            parse("\"\\ud83d\\ude00\"").unwrap(),
            Value::string("\u{1F600}")
        );
    }

    #[test]
    fn rectangular_numbers_can_become_one_array() {
        let o = JsonReadOptions {
            numeric_arrays: true,
            ..Default::default()
        };

        let v = parse_bytes(b"[[1,2],[3,4]]", &o).unwrap();
        let a = v.as_ndarray().unwrap();
        assert_eq!(a.dims, vec![2, 2]);
        assert_eq!(a.get(0), 1.0);
        assert_eq!(a.get(3), 4.0);

        // a flat list of doubles is a one-dimensional array
        assert!(parse_bytes(b"[1,2,3]", &o).unwrap().is_ndarray());
        // a ragged list and an empty one stay lists
        assert!(parse_bytes(b"[[1,2],[3]]", &o).unwrap().is_array());
        assert!(parse_bytes(b"[]", &o).unwrap().is_array());
        // and without the option even a rectangle stays a list
        assert!(parse("[[1,2],[3,4]]").unwrap().is_array());
    }

    #[test]
    fn an_array_writes_every_element_type() {
        let a = NdArray::from_bytes(
            DType::Int8,
            vec![4],
            Order::RowMajor,
            false,
            vec![1u8, 255, 0, 128],
        )
        .unwrap();
        assert_eq!(
            dump(&Value::nd(a), &JsonWriteOptions::default()).unwrap(),
            "[1,-1,0,-128]"
        );

        let a = NdArray::from_bytes(
            DType::UInt16,
            vec![2],
            Order::RowMajor,
            false,
            vec![1, 0, 2, 128],
        )
        .unwrap();
        assert_eq!(
            dump(&Value::nd(a), &JsonWriteOptions::default()).unwrap(),
            "[1,32770]"
        );

        let a =
            NdArray::from_bytes(DType::Bool, vec![2], Order::RowMajor, false, vec![0, 1]).unwrap();
        assert_eq!(
            dump(&Value::nd(a), &JsonWriteOptions::default()).unwrap(),
            "[false,true]"
        );

        let a = NdArray::from_bytes(
            DType::Char,
            vec![3],
            Order::RowMajor,
            false,
            b"abc".to_vec(),
        )
        .unwrap();
        assert_eq!(
            dump(&Value::nd(a), &JsonWriteOptions::default()).unwrap(),
            "\"abc\""
        );
    }

    #[test]
    fn a_big_number_writes_its_own_text() {
        let v = Value::bignum("123456789012345678901234567890");
        assert_eq!(
            dump(&v, &JsonWriteOptions::default()).unwrap(),
            "123456789012345678901234567890"
        );
    }

    #[test]
    fn big_literals_beyond_64_bits() {
        let o = JsonReadOptions {
            big_literals: true,
            ..Default::default()
        };
        let v = parse_bytes(
            b"[1, -0, 9007199254740993, -9223372036854775808, 18446744073709551615, 18446744073709551616, -9223372036854775809, 123456789012345678901234567890, 1.5, 1e30]",
            &o,
        )
        .unwrap();
        let Value::Array(a) = &v else { panic!() };
        let kinds: Vec<String> = a
            .items
            .iter()
            .map(|x| match x {
                Value::BigNum(b) => String::from_utf8_lossy(b).into_owned(),
                Value::Number(n) => format!("{:?}", n.dtype()),
                _ => "?".into(),
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "Double",
                "Double",
                "UInt64",
                "Int64",
                "UInt64",
                "18446744073709551616",
                "-9223372036854775809",
                "123456789012345678901234567890",
                "Double",
                "Double"
            ]
        );
    }
}
