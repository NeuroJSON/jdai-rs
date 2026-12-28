// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The MessagePack reader and writer (<https://msgpack.org>).
//!
//! A document becomes a [`Value`] tree: integers keep the element type their
//! encoding names (a positive fixint is a uint8, a negative one an int8, as
//! jsonlab's loadmsgpack gives them), `bin` becomes a Byte N-D array and an
//! extension an extension value whose type id is the signed marker byte stored
//! as a uint64; a map key that is not text becomes its text. The writer takes
//! the smallest encoding of each value, as msgpack's own packers do; a double
//! stays float64 unless asked otherwise.
//!
//! Also read — and, with `packed`, written — the typed N-D arrays and the
//! containers of unknown length proposed for MessagePack in
//! [msgpack PR 267](https://github.com/msgpack/msgpack/pull/267):
//!
//! - `0xc1 [type 0xca..0xd3] [D] [N1..ND, big-endian uint32] [values,
//!   big-endian, row-major]` — a typed N-D array,
//! - `0xc1 0xc3 ... 0xc1 0xc2` — an array of unknown length,
//! - `0xc1 0x01 ... 0xc1 0x00` — a map of unknown length.
//!
//! A `0xc1` before an array or map marker (a record with a template) is not
//! read.

use std::cell::Cell;
use std::sync::Arc;

use crate::bjdata::ReadOptions;
use crate::builder::Builder;
use crate::dtype::{half_to_f32, DType};
use crate::error::{Error, Result};
use crate::value::{last_wins, Key, Kind, NdArray, Order, Value};

/// The element types the typed N-D array forms name, by their marker
/// (0xca..0xd3).
pub(crate) const TYPED: [DType; 10] = [
    DType::Single, // 0xca
    DType::Double, // 0xcb
    DType::UInt8,  // 0xcc
    DType::UInt16, // 0xcd
    DType::UInt32, // 0xce
    DType::UInt64, // 0xcf
    DType::Int8,   // 0xd0
    DType::Int16,  // 0xd1
    DType::Int32,  // 0xd2
    DType::Int64,  // 0xd3
];

/// `es` little-endian bytes as a number.
fn le(q: &[u8]) -> u64 {
    let mut u = 0u64;

    for (i, b) in q.iter().enumerate() {
        u |= u64::from(*b) << (8 * i);
    }

    u
}

/// The reader: a byte slice, its position, the options and the depth.
pub(crate) struct MpReader<'a> {
    p: &'a [u8],
    pub(crate) at: usize,
    o: &'a ReadOptions,
    depth: usize,
    /// Set when an error is for want of bytes, which more input may mend.
    pub(crate) cut: Cell<bool>,
}

impl MpReader<'_> {
    /// A reader at the start of `p`, `depth` containers down.
    pub(crate) fn new<'a>(p: &'a [u8], o: &'a ReadOptions, depth: usize) -> MpReader<'a> {
        MpReader {
            p,
            at: 0,
            o,
            depth,
            cut: Cell::new(false),
        }
    }

    /// `k` more bytes must lie at the position.
    pub(crate) fn need(&self, k: u64) -> Result<()> {
        if k > self.p.len() as u64 - self.at as u64 {
            self.cut.set(true);
            return Err(Error::malformed(
                "msgpack: unexpected end of data",
                self.p.len(),
            ));
        }

        Ok(())
    }

    /// The byte at the position.
    pub(crate) fn peek(&self) -> Result<u8> {
        self.need(1)?;
        Ok(self.p[self.at])
    }

    /// `nb` big-endian bytes at the position, as a number.
    #[inline]
    pub(crate) fn be(&mut self, nb: usize) -> Result<u64> {
        self.need(nb as u64)?;
        let q = &self.p[self.at..self.at + nb];
        // one load of the word's width, not a shift per byte
        let v = match nb {
            1 => u64::from(q[0]),
            2 => u64::from(u16::from_be_bytes([q[0], q[1]])),
            4 => u64::from(u32::from_be_bytes([q[0], q[1], q[2], q[3]])),
            8 => u64::from_be_bytes([q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]]),
            _ => q.iter().fold(0u64, |v, &b| (v << 8) | u64::from(b)),
        };

        self.at += nb;
        Ok(v)
    }

    /// The bytes at the position, as they lie.
    fn take(&mut self, len: usize) -> Vec<u8> {
        let b = self.p[self.at..self.at + len].to_vec();
        self.at += len;
        b
    }

    /// An array of `len` values.
    fn list(&mut self, len: u64) -> Result<Value> {
        if len > self.p.len() as u64 - self.at as u64 {
            return Err(Error::malformed(
                "msgpack: an array longer than the data",
                self.at,
            ));
        }

        let mut items = Vec::with_capacity(len.min(1024) as usize);

        for _ in 0..len {
            items.push(self.value()?);
        }

        Ok(Value::list(items))
    }

    /// Whether `0xc1` and the given byte (the end of a container of unknown
    /// length) come at the position.
    pub(crate) fn end_marker(&self, b: u8) -> Result<bool> {
        self.need(2)?;
        Ok(self.p[self.at] == 0xC1 && self.p[self.at + 1] == b)
    }

    /// An array of unknown length (`0xc1 0xc3` read): its values up to
    /// `0xc1 0xc2`.
    fn open_list(&mut self) -> Result<Value> {
        let mut items = Vec::new();

        while !self.end_marker(0xC2)? {
            items.push(self.value()?);
        }

        self.at += 2;
        Ok(Value::list(items))
    }

    /// A map of unknown length (`0xc1 0x01` read): its keys and values up to
    /// `0xc1 0x00`.
    fn open_map(&mut self) -> Result<Value> {
        let mut m = Vec::new();

        while !self.end_marker(0x00)? {
            let key = self.map_key()?;
            let v = self.value()?;
            m.push((key, v));
        }

        self.at += 2;
        Ok(self.object_of(m))
    }

    /// The object of these members, repeated names as the options say.
    fn object_of(&self, m: Vec<(Key, Value)>) -> Value {
        Value::map(if self.o.last_duplicate {
            last_wins(m)
        } else {
            m
        })
    }

    /// The dimensions of a typed N-D array (`0xc1` and its type marker read) and
    /// the count of its values.
    pub(crate) fn typed_dims(&mut self, t: DType) -> Result<(Vec<u64>, u64)> {
        let es = t.size() as u64;
        let at = self.at;
        let nd = self.be(1)?;
        let mut dims = Vec::with_capacity(nd.min(1024) as usize);
        let mut count = 1u64;

        for _ in 0..nd {
            let d = self.be(4)?;

            if d != 0 && count > u64::MAX / es / d {
                return Err(Error::malformed("msgpack: a typed array too large", at));
            }

            dims.push(d);
            count *= d;
        }

        Ok((dims, count))
    }

    /// A typed N-D array (`0xc1` and its type marker read): D, the dimensions,
    /// the values.
    pub(crate) fn typed_array(&mut self, t: DType) -> Result<Value> {
        let es = t.size() as u64;
        let (dims, count) = self.typed_dims(t)?;
        self.need(count.saturating_mul(es))?;
        let q = &self.p[self.at..self.at + count as usize * es as usize];
        self.at += count as usize * es as usize;

        if dims.is_empty() {
            // no dimensions: one value, big-endian as it lies
            let mut u = 0u64;

            for b in q {
                u = (u << 8) | u64::from(*b);
            }

            return Ok(scalar(t, u));
        }

        let mut a = NdArray::make(t, &dims, Order::RowMajor, false)?;

        // the values are big-endian; the array keeps its bytes little-endian
        for k in 0..count as usize {
            for b in 0..es as usize {
                a.bytes_mut()[k * es as usize + b] = q[k * es as usize + es as usize - 1 - b];
            }
        }

        Ok(Value::nd(a))
    }

    /// After `0xc1`: a typed N-D array or a container of unknown length.
    fn extended(&mut self) -> Result<Value> {
        self.need(1)?;
        let at = self.at;
        let t = self.p[self.at];
        self.at += 1;

        if (0xCA..=0xD3).contains(&t) {
            return self.typed_array(TYPED[(t - 0xCA) as usize]);
        }

        if t == 0xC3 {
            return self.open_list();
        }

        if t == 0x01 {
            return self.open_map();
        }

        if t == 0xC2 || t == 0x00 {
            return Err(Error::malformed(
                "msgpack: the end of a container of unknown length (0xc1) where none is open",
                at,
            ));
        }

        if (0x80..=0x9F).contains(&t) || (0xDC..=0xDF).contains(&t) {
            return Err(Error::malformed(
                "msgpack: records with a template (0xc1 before an array or map) are not read",
                at,
            ));
        }

        Err(Error::malformed("msgpack: an unknown 0xc1 form", at))
    }

    /// A map key: text, or a number, boolean or nil as its text.
    pub(crate) fn map_key(&mut self) -> Result<Key> {
        let at = self.at;
        let kv = self.value()?;

        let key = if kv.is_string() {
            // the key keeps its bytes: a msgpack str that holds bytes which are
            // not UTF-8 round-trips exactly, as C++'s std::string does
            Key::from(kv.as_bytes().unwrap_or(&[]))
        } else if kv.is_number() {
            let t = kv.dtype();
            if t.is_integer() {
                if t.is_signed() {
                    Key::from(kv.as_i64()?.to_string())
                } else {
                    Key::from(kv.as_u64()?.to_string())
                }
            } else {
                Key::from(g17(kv.as_double()?))
            }
        } else if kv.is_bool() {
            Key::from(if kv.as_bool()? { "true" } else { "false" })
        } else if kv.is_null() {
            Key::from("null")
        } else {
            return Err(Error::malformed(
                "msgpack: a map key must be text, a number, a boolean or nil",
                at,
            ));
        };

        Ok(key)
    }

    /// A map of `len` members.
    fn map(&mut self, len: u64) -> Result<Value> {
        if len > self.p.len() as u64 - self.at as u64 {
            return Err(Error::malformed(
                "msgpack: a map longer than the data",
                self.at,
            ));
        }

        let mut m = Vec::with_capacity(len.min(1024) as usize);

        for _ in 0..len {
            let key = self.map_key()?;
            let v = self.value()?;
            m.push((key, v));
        }

        Ok(self.object_of(m))
    }

    /// `len` bytes of text. The bytes are kept as they are: a msgpack str that
    /// holds bytes which are not UTF-8 round-trips exactly, as C++'s std::string
    /// does (it does not reject them).
    fn text(&mut self, len: u64) -> Result<Value> {
        self.need(len)?;
        let s = self.p[self.at..self.at + len as usize].to_vec();
        self.at += len as usize;
        Ok(Value::string_bytes(s))
    }

    /// `len` bytes of binary: a Byte N-D array.
    fn bin(&mut self, len: u64) -> Result<Value> {
        self.need(len)?;
        let mut a = NdArray::make(DType::Byte, &[len], Order::RowMajor, false)?;

        if len != 0 {
            a.bytes_mut()[..len as usize].copy_from_slice(&self.p[self.at..self.at + len as usize]);
        }

        self.at += len as usize;
        Ok(Value::nd(a))
    }

    /// An extension of `len` bytes: the type marker, then the payload.
    fn ext(&mut self, len: u64) -> Result<Value> {
        self.need(1)?;
        let t = self.p[self.at] as i8;
        self.at += 1;
        self.need(len)?;
        let b = self.take(len as usize);
        Ok(Value::extension(t as u64, b))
    }

    /// One value, keeping the depth within the limit.
    pub(crate) fn value(&mut self) -> Result<Value> {
        self.need(1)?;
        self.depth += 1;

        if self.depth > self.o.max_depth {
            return Err(Error::malformed(
                "msgpack: the data are nested too deeply",
                self.at,
            ));
        }

        let v = crate::stack::guard_deep(self.depth, || self.value_inner());
        self.depth -= 1;
        v
    }

    /// One value, its first byte already known to lie at the position.
    pub(crate) fn value_inner(&mut self) -> Result<Value> {
        self.need(1)?;
        let c = self.p[self.at];
        self.at += 1;

        if c <= 0x7F {
            return Ok(Value::uinteger(u64::from(c), DType::UInt8));
        }

        if c >= 0xE0 {
            return Ok(Value::integer(c as i8 as i64, DType::Int8));
        }

        if (c & 0xF0) == 0x80 {
            return self.map(u64::from(c & 0x0F));
        }

        if (c & 0xF0) == 0x90 {
            return self.list(u64::from(c & 0x0F));
        }

        if (c & 0xE0) == 0xA0 {
            return self.text(u64::from(c & 0x1F));
        }

        match c {
            0xC0 => Ok(Value::Null),
            0xC1 => self.extended(),
            0xC2 => Ok(Value::Bool(false)),
            0xC3 => Ok(Value::Bool(true)),
            0xC4..=0xC6 => {
                let len = self.be(if c == 0xC4 {
                    1
                } else if c == 0xC5 {
                    2
                } else {
                    4
                })?;
                self.bin(len)
            }
            0xC7..=0xC9 => {
                let len = self.be(if c == 0xC7 {
                    1
                } else if c == 0xC8 {
                    2
                } else {
                    4
                })?;
                self.ext(len)
            }
            0xCA => {
                let u = self.be(4)?;
                Ok(Value::number(
                    DType::Single,
                    f64::from(f32::from_bits(u as u32)),
                ))
            }
            0xCB => {
                let u = self.be(8)?;
                Ok(Value::number(DType::Double, f64::from_bits(u)))
            }
            0xCC => Ok(Value::uinteger(self.be(1)?, DType::UInt8)),
            0xCD => Ok(Value::uinteger(self.be(2)?, DType::UInt16)),
            0xCE => Ok(Value::uinteger(self.be(4)?, DType::UInt32)),
            0xCF => Ok(Value::uinteger(self.be(8)?, DType::UInt64)),
            0xD0 => Ok(Value::integer(self.be(1)? as i8 as i64, DType::Int8)),
            0xD1 => Ok(Value::integer(self.be(2)? as i16 as i64, DType::Int16)),
            0xD2 => Ok(Value::integer(self.be(4)? as i32 as i64, DType::Int32)),
            0xD3 => Ok(Value::integer(self.be(8)? as i64, DType::Int64)),
            0xD4..=0xD8 => {
                let len = 1u64 << (c - 0xD4);
                self.ext(len)
            }
            0xD9..=0xDB => {
                let len = self.be(if c == 0xD9 {
                    1
                } else if c == 0xDA {
                    2
                } else {
                    4
                })?;
                self.text(len)
            }
            0xDC | 0xDD => {
                let len = self.be(if c == 0xDC { 2 } else { 4 })?;
                self.list(len)
            }
            0xDE | 0xDF => {
                let len = self.be(if c == 0xDE { 2 } else { 4 })?;
                self.map(len)
            }
            _ => Err(Error::malformed(
                "msgpack: an unknown type byte",
                self.at - 1,
            )),
        }
    }
}

/// The reader's values as events (C++ `MpReader::emit`).
impl MpReader<'_> {
    /// The value at the position, given to `b`.
    fn emit<B: Builder + ?Sized>(&mut self, b: &mut B) -> Result<()> {
        self.need(1)?;
        self.depth += 1;

        if self.depth > self.o.max_depth {
            return Err(Error::malformed(
                "msgpack: the data are nested too deeply",
                self.at,
            ));
        }

        crate::stack::guard_deep(self.depth, || self.emit_here(b))?;
        self.depth -= 1;
        Ok(())
    }

    /// Text of `len` bytes, where it lies.
    fn text_here(&mut self, len: u64) -> Result<&[u8]> {
        self.need(len)?;
        let at = self.at;
        self.at += len as usize;
        Ok(&self.p[at..self.at])
    }

    /// The length of the text whose marker `c` is at the position, which moves
    /// past the marker; `None` (nothing read) when `c` is not a text's.
    fn text_len(&mut self, c: u8) -> Result<Option<u64>> {
        let nb = match c {
            0xA0..=0xBF => {
                self.at += 1;
                return Ok(Some(u64::from(c & 0x1F)));
            }
            0xD9 => 1,
            0xDA => 2,
            0xDB => 4,
            _ => return Ok(None),
        };

        self.at += 1;
        Ok(Some(self.be(nb)?))
    }

    fn emit_list<B: Builder + ?Sized>(&mut self, len: u64, b: &mut B) -> Result<()> {
        if len > self.p.len() as u64 - self.at as u64 {
            return Err(Error::malformed(
                "msgpack: an array longer than the data",
                self.at,
            ));
        }

        b.begin_array(len as usize)?;

        for _ in 0..len {
            self.emit(b)?;
        }

        b.end_array()
    }

    fn emit_map<B: Builder + ?Sized>(&mut self, len: u64, b: &mut B) -> Result<()> {
        if len > self.p.len() as u64 - self.at as u64 {
            return Err(Error::malformed(
                "msgpack: a map longer than the data",
                self.at,
            ));
        }

        b.begin_object(len as usize)?;

        for _ in 0..len {
            let c = self.peek()?;

            match self.text_len(c)? {
                Some(n) => b.key(self.text_here(n)?)?,
                None => b.key(self.map_key()?.as_bytes())?,
            }

            self.emit(b)?;
        }

        b.end_object()
    }

    fn emit_here<B: Builder + ?Sized>(&mut self, b: &mut B) -> Result<()> {
        let c = self.p[self.at];

        if let Some(n) = self.text_len(c)? {
            return b.string(self.text_here(n)?);
        }

        self.at += 1;

        match c {
            0x00..=0x7F => b.uinteger(u64::from(c), DType::UInt8),
            0xE0..=0xFF => b.integer(i64::from(c as i8), DType::Int8),
            0x80..=0x8F => self.emit_map(u64::from(c & 0x0F), b),
            0x90..=0x9F => self.emit_list(u64::from(c & 0x0F), b),
            0xC0 => b.null(),
            0xC2 => b.boolean(false),
            0xC3 => b.boolean(true),
            0xCA => b.real(f64::from(f32::from_bits(self.be(4)? as u32)), DType::Single),
            0xCB => b.real(f64::from_bits(self.be(8)?), DType::Double),
            0xCC => b.uinteger(self.be(1)?, DType::UInt8),
            0xCD => b.uinteger(self.be(2)?, DType::UInt16),
            0xCE => b.uinteger(self.be(4)?, DType::UInt32),
            0xCF => b.uinteger(self.be(8)?, DType::UInt64),
            0xD0 => b.integer(i64::from(self.be(1)? as i8), DType::Int8),
            0xD1 => b.integer(i64::from(self.be(2)? as i16), DType::Int16),
            0xD2 => b.integer(i64::from(self.be(4)? as i32), DType::Int32),
            0xD3 => b.integer(self.be(8)? as i64, DType::Int64),
            0xDC | 0xDD => {
                let len = self.be(if c == 0xDC { 2 } else { 4 })?;
                self.emit_list(len, b)
            }
            0xDE | 0xDF => {
                let len = self.be(if c == 0xDE { 2 } else { 4 })?;
                self.emit_map(len, b)
            }
            _ => {
                // binary, typed arrays, extensions, the 0xc1 forms, and the
                // error for a byte that starts nothing
                self.at -= 1;

                match self.value_inner()? {
                    Value::Nd(a) => b.ndarray(Arc::unwrap_or_clone(a)),
                    v => b.value(v),
                }
            }
        }
    }
}

/// Read a whole buffer into a builder: each root, in turn, at the top level
/// (C++ `parse_msgpack(p, n, b, o)`; `last_duplicate` does not apply).
///
/// # Errors
///
/// As [`parse`], and when the builder rejects an event.
pub fn parse_to<B: Builder + ?Sized>(p: &[u8], b: &mut B, o: &ReadOptions) -> Result<()> {
    let mut r = MpReader::new(p, o, 0);

    if p.is_empty() {
        return Err(Error::bad("msgpack: no data"));
    }

    while r.at < p.len() {
        r.emit(b)?;
    }

    Ok(())
}

/// A number of type `t` from its little-endian bits.
fn scalar(t: DType, u: u64) -> Value {
    match t {
        DType::Single => Value::number(DType::Single, f64::from(f32::from_bits(u as u32))),
        DType::Double => Value::number(DType::Double, f64::from_bits(u)),
        DType::Int8 => Value::integer(u as i8 as i64, DType::Int8),
        DType::Int16 => Value::integer(u as i16 as i64, DType::Int16),
        DType::Int32 => Value::integer(u as i32 as i64, DType::Int32),
        DType::Int64 => Value::integer(u as i64, DType::Int64),
        _ => Value::uinteger(u, t),
    }
}

/// The C `printf` `%.17g` text of a double: seventeen significant digits, the
/// trailing zeros of the fractional part gone, the exponent form when the
/// decimal point falls outside `10^-4 .. 10^17`.
fn g17(d: f64) -> String {
    if d.is_nan() {
        return "nan".to_string();
    }

    if d.is_infinite() {
        return if d > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }

    if d == 0.0 {
        return if d.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }

    // seventeen significant digits: an e format with sixteen after the point
    let s = format!("{:.16e}", d);
    let (mant, exp_s) = s.split_once('e').expect("an e format has an exponent");
    let exp: i32 = exp_s.parse().expect("the exponent is a number");
    let mut digits: String = mant.chars().filter(|ch| ch.is_ascii_digit()).collect();

    // C's %g drops the trailing zeros of those seventeen digits
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }

    let mut out = String::new();

    if d.is_sign_negative() {
        out.push('-');
    }

    if (-4..17).contains(&exp) {
        // the fixed form: the point sits exp+1 digits from the right
        let point = exp + 1;

        if point <= 0 {
            out.push_str("0.");

            for _ in 0..-point {
                out.push('0');
            }

            out.push_str(&digits);
        } else if point as usize >= digits.len() {
            out.push_str(&digits);

            for _ in 0..point as usize - digits.len() {
                out.push('0');
            }
        } else {
            out.push_str(&digits[..point as usize]);
            out.push('.');
            out.push_str(&digits[point as usize..]);
        }
    } else {
        // the exponent form: one digit, the point, the rest, e±NN
        out.push_str(&digits[..1]);

        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }

        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let ae = exp.abs();

        if ae < 10 {
            out.push('0');
        }

        out.push_str(&ae.to_string());
    }

    out
}

/// The writer: appends the MessagePack encoding of a value to `out`.
struct MpWriter {
    out: Vec<u8>,
    /// integer-valued doubles (up to 2^53) as integers, as jsonlab's
    /// savemsgpack does
    doubles_as_int: bool,
    /// N-D arrays as typed N-D arrays (0xc1, msgpack PR 267)
    packed: bool,
}

impl MpWriter {
    fn new(doubles_as_int: bool, packed: bool) -> MpWriter {
        MpWriter {
            out: Vec::new(),
            doubles_as_int,
            packed,
        }
    }

    /// `v` as `nb` bytes, most significant first.
    fn be(&mut self, v: u64, nb: usize) {
        self.out.extend_from_slice(&v.to_be_bytes()[8 - nb..]);
    }

    /// A length head: the fix form when it fits, else `c8` when given and the
    /// length fits a byte, else the 16 or 32 bit form.
    fn head(&mut self, len: u64, fix: u8, fixmax: u64, c16: u8, c32: u8, c8: u8) {
        if len <= fixmax {
            self.out.push(fix | len as u8);
        } else if c8 != 0 && len <= 255 {
            self.out.push(c8);
            self.be(len, 1);
        } else if len <= 65535 {
            self.out.push(c16);
            self.be(len, 2);
        } else {
            self.out.push(c32);
            self.be(len, 4);
        }
    }

    /// Text: the fix str when it fits, else the 8, 16 or 32 bit form, over raw
    /// bytes (a msgpack str -- an object key or a string value -- keeps the
    /// bytes it was given, so one that is not UTF-8 round-trips exactly).
    fn str_bytes(&mut self, b: &[u8]) {
        self.head(b.len() as u64, 0xA0, 31, 0xDA, 0xDB, 0xD9);
        self.out.extend_from_slice(b);
    }

    /// An unsigned integer in its smallest form.
    fn uint(&mut self, u: u64) {
        if u <= 127 {
            self.out.push(u as u8);
        } else if u <= 0xFF {
            self.out.push(0xCC);
            self.be(u, 1);
        } else if u <= 0xFFFF {
            self.out.push(0xCD);
            self.be(u, 2);
        } else if u <= 0xFFFFFFFF {
            self.out.push(0xCE);
            self.be(u, 4);
        } else {
            self.out.push(0xCF);
            self.be(u, 8);
        }
    }

    /// A signed integer in its smallest form.
    fn sint(&mut self, i: i64) {
        if i >= 0 {
            self.uint(i as u64);
            return;
        }

        let bits = i as u64;

        if i >= -32 {
            self.out.push((bits & 0xFF) as u8);
        } else if i >= -128 {
            self.out.push(0xD0);
            self.be(bits, 1);
        } else if i >= -32768 {
            self.out.push(0xD1);
            self.be(bits, 2);
        } else if i >= -2147483648 {
            self.out.push(0xD2);
            self.be(bits, 4);
        } else {
            self.out.push(0xD3);
            self.be(bits, 8);
        }
    }

    /// A float64, or an integer when asked and it is a whole one of no more
    /// than 2^53.
    fn f64(&mut self, d: f64) {
        if self.doubles_as_int && d.is_finite() && d == d.trunc() && d.abs() <= 9007199254740992.0 {
            self.sint(d as i64);
            return;
        }

        self.out.push(0xCB);
        self.be(d.to_bits(), 8);
    }

    /// A float32.
    fn f32(&mut self, f: f32) {
        self.out.push(0xCA);
        self.be(u64::from(f.to_bits()), 4);
    }

    /// A number in its smallest form.
    fn number(&mut self, v: &Value) {
        let t = v.dtype();

        if t.is_signed() {
            self.sint(v.as_i64().unwrap_or(0));
        } else if t.is_integer() || t == DType::Byte {
            self.uint(v.as_u64().unwrap_or(0));
        } else if t == DType::Double {
            self.f64(v.as_double().unwrap_or(0.0));
        } else {
            // half and single
            self.f32(v.as_double().unwrap_or(0.0) as f32);
        }
    }

    /// One element of an array, as a msgpack value.
    fn element(&mut self, a: &NdArray, k: usize) {
        let es = a.dtype.size();
        let q = &a.bytes()[k * es..(k + 1) * es];

        match a.dtype {
            DType::Bool => self.out.push(if q[0] != 0 { 0xC3 } else { 0xC2 }),
            DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => {
                // sign-extend from the element width
                let u = le(q);
                let s = if es < 8 && (u >> (8 * es - 1)) != 0 {
                    u as i64 | (!0i64 << (8 * es))
                } else {
                    u as i64
                };

                self.sint(s);
            }
            DType::UInt8
            | DType::UInt16
            | DType::UInt32
            | DType::UInt64
            | DType::Byte
            | DType::Char => self.uint(le(q)),
            DType::Double => self.f64(f64::from_le_bytes([
                q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7],
            ])),
            DType::Single => self.f32(f32::from_le_bytes([q[0], q[1], q[2], q[3]])),
            DType::Half => self.f32(half_to_f32(u16::from_le_bytes([q[0], q[1]]))),
        }
    }

    /// A row-major array as nested lists.
    fn nested(&mut self, a: &NdArray, level: usize, k: &mut usize) {
        self.head(a.dims[level], 0x90, 15, 0xDC, 0xDD, 0);

        for _ in 0..a.dims[level] {
            if level + 1 < a.dims.len() {
                self.nested(a, level + 1, k);
            } else {
                self.element(a, *k);
                *k += 1;
            }
        }
    }

    /// An N-D array: `bin` as bytes, else packed or nested.
    fn ndarray(&mut self, a0: &NdArray) -> Result<()> {
        if a0.complex {
            return Err(Error::bad(
                "msgpack: complex arrays have no MessagePack form; encode them as JData first",
            ));
        }

        if a0.dtype == DType::Byte && a0.dims.len() == 1 {
            self.head(a0.numel() as u64, 0, 0, 0xC5, 0xC6, 0xC4);
            self.out.extend_from_slice(a0.bytes());
            return Ok(());
        }

        let converted;
        let a = if a0.order == Order::RowMajor || a0.order_free() {
            a0
        } else {
            converted = a0.to_order(Order::RowMajor);
            &converted
        };

        if self.packed {
            self.typed(a)?;
        } else {
            NdArray::check_rows(&a.dims, "msgpack")?;
            let mut k = 0usize;
            self.nested(a, 0, &mut k);
        }

        Ok(())
    }

    /// A row-major array as a typed N-D array: `0xc1`, its type marker, D, the
    /// dimensions (big-endian uint32), the values (big-endian); bool, char and
    /// byte as uint8, half as float32.
    fn typed(&mut self, a: &NdArray) -> Result<()> {
        if a.dims.len() > 255 {
            return Err(Error::bad(
                "msgpack: a typed array has at most 255 dimensions",
            ));
        }

        let (mk, t);

        match a.dtype {
            DType::Single => {
                mk = 0xCA;
                t = DType::Single;
            }
            DType::Double => {
                mk = 0xCB;
                t = DType::Double;
            }
            DType::UInt16 => {
                mk = 0xCD;
                t = DType::UInt16;
            }
            DType::UInt32 => {
                mk = 0xCE;
                t = DType::UInt32;
            }
            DType::UInt64 => {
                mk = 0xCF;
                t = DType::UInt64;
            }
            DType::Int8 => {
                mk = 0xD0;
                t = DType::Int8;
            }
            DType::Int16 => {
                mk = 0xD1;
                t = DType::Int16;
            }
            DType::Int32 => {
                mk = 0xD2;
                t = DType::Int32;
            }
            DType::Int64 => {
                mk = 0xD3;
                t = DType::Int64;
            }
            DType::Half => {
                mk = 0xCA;
                t = DType::Single;
            }
            _ => {
                // uint8, bool, char, byte: one byte each
                mk = 0xCC;
                t = DType::UInt8;
            }
        }

        self.out.push(0xC1);
        self.out.push(mk);
        self.out.push(a.dims.len() as u8);

        for &d in &a.dims {
            if d > 0xFFFFFFFF {
                return Err(Error::bad(
                    "msgpack: a typed array's dimension is above 2^32 - 1",
                ));
            }

            self.be(d, 4);
        }

        let n = a.numel();
        let es = t.size();

        for k in 0..n {
            let q = &a.bytes()[k * a.elem_size()..];
            let u = if t == a.dtype {
                le(&q[..es])
            } else if t == DType::Single {
                // half: through the float32 it becomes
                u64::from(half_to_f32(u16::from_le_bytes([q[0], q[1]])).to_bits())
            } else {
                // bool, char, byte: one byte each
                u64::from(q[0])
            };

            self.be(u, es);
        }

        Ok(())
    }

    /// Any value; a list or object on a new stack segment when the stack runs
    /// low.
    fn any(&mut self, v: &Value) -> Result<()> {
        if v.is_array() || v.is_object() {
            crate::stack::guard(|| self.any_here(v))
        } else {
            self.any_here(v)
        }
    }

    fn any_here(&mut self, v: &Value) -> Result<()> {
        match v.kind() {
            Kind::Null => self.out.push(0xC0),
            Kind::Bool => self.out.push(if v.as_bool()? { 0xC3 } else { 0xC2 }),
            Kind::Number => self.number(v),
            Kind::String | Kind::BigNum => self.str_bytes(v.as_bytes()?),
            Kind::Array => {
                let items = v.as_array()?;
                self.head(items.len() as u64, 0x90, 15, 0xDC, 0xDD, 0);

                for it in items {
                    self.any(it)?;
                }
            }
            Kind::Object => {
                let members = v.as_object()?;
                self.head(members.len() as u64, 0x80, 15, 0xDE, 0xDF, 0);

                for (k, val) in members {
                    self.str_bytes(k.as_bytes());
                    self.any(val)?;
                }
            }
            Kind::Nd => self.ndarray(v.as_ndarray()?)?,
            Kind::Ext => {
                let e = v.as_extension()?;
                let len = e.bytes.len();

                if matches!(len, 1 | 2 | 4 | 8 | 16) {
                    let lg = match len {
                        1 => 0,
                        2 => 1,
                        4 => 2,
                        8 => 3,
                        _ => 4,
                    };
                    self.out.push(0xD4 + lg);
                } else {
                    self.head(len as u64, 0, 0, 0xC8, 0xC9, 0xC7);
                }

                // the type id is the signed marker byte it was read as
                self.out.push(e.type_id as i8 as u8);
                self.out.extend_from_slice(&e.bytes);
            }
        }

        Ok(())
    }
}

/// Read one MessagePack document at the start of `p`, returning it and the
/// position after it.
///
/// # Errors
///
/// [`Error::Malformed`](crate::error::Error) with the byte offset when the
/// bytes are not a document.
pub fn parse_at(p: &[u8], o: &ReadOptions) -> Result<(Value, usize)> {
    let mut r = MpReader::new(p, o, 0);
    let v = r.value()?;
    Ok((v, r.at))
}

/// Read a whole buffer: one value, or a list of them when it holds several
/// documents (concatenated, as jsonlab writes multiple roots).
///
/// # Errors
///
/// [`Error::Malformed`](crate::error::Error) with the byte offset when the
/// bytes are not documents.
pub fn parse(p: &[u8], o: &ReadOptions) -> Result<Value> {
    let mut r = MpReader::new(p, o, 0);
    let mut docs = Vec::new();

    while r.at < r.p.len() {
        docs.push(r.value()?);
    }

    if docs.is_empty() {
        return Err(Error::bad("msgpack: no data"));
    }

    Ok(if docs.len() == 1 {
        docs.pop().expect("one document")
    } else {
        Value::list(docs)
    })
}

/// Write a value as MessagePack.
///
/// `doubles_as_int` writes integer-valued doubles (up to 2^53) as integers, as
/// jsonlab's savemsgpack does; `packed` writes N-D arrays as the typed N-D
/// arrays of msgpack PR 267.
///
/// # Errors
///
/// [`Error::BadData`](crate::error::Error) for a value with no MessagePack
/// form: a complex N-D array.
pub fn dump(v: &Value, doubles_as_int: bool, packed: bool) -> Result<Vec<u8>> {
    let mut w = MpWriter::new(doubles_as_int, packed);
    w.any(v)?;
    Ok(w.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mp(p: &[u8]) -> Value {
        parse(p, &ReadOptions::default()).expect("it parses")
    }

    fn opt() -> ReadOptions {
        ReadOptions::default()
    }

    /// bytes from a hex string
    fn hx(s: &str) -> Vec<u8> {
        (0..s.len() / 2)
            .map(|k| u8::from_str_radix(&s[2 * k..2 * k + 2], 16).expect("hex"))
            .collect()
    }

    fn err(p: &[u8], want: &str) {
        let e = parse(p, &opt()).expect_err("this must not parse");
        assert!(
            e.to_string().starts_with(want),
            "{e} does not start with {want:?}"
        );
    }

    /// `nb` big-endian bytes of `v`
    fn be(v: u64, nb: usize) -> Vec<u8> {
        (0..nb)
            .map(|k| ((v >> (8 * (nb - 1 - k))) & 0xFF) as u8)
            .collect()
    }

    #[test]
    fn the_fixints_and_the_small_markers_come_back() {
        // a positive fixint is a uint8, a negative one an int8
        assert_eq!(mp(&[0x00]), Value::uinteger(0, DType::UInt8));
        assert_eq!(mp(&[0x7F]), Value::uinteger(127, DType::UInt8));
        assert_eq!(mp(&[0xFF]), Value::integer(-1, DType::Int8));
        assert_eq!(mp(&[0xE0]), Value::integer(-32, DType::Int8));
        assert_eq!(mp(&[0xC0]), Value::Null);
        assert_eq!(mp(&[0xC2]), Value::Bool(false));
        assert_eq!(mp(&[0xC3]), Value::Bool(true));
    }

    #[test]
    fn the_integers_keep_their_encoding_types() {
        let mut p = vec![0xCC];
        p.extend(be(200, 1));
        assert_eq!(mp(&p), Value::uinteger(200, DType::UInt8));

        let mut p = vec![0xCD];
        p.extend(be(40000, 2));
        assert_eq!(mp(&p), Value::uinteger(40000, DType::UInt16));

        let mut p = vec![0xCE];
        p.extend(be(70000, 4));
        assert_eq!(mp(&p), Value::uinteger(70000, DType::UInt32));

        let mut p = vec![0xCF];
        p.extend(be(u64::MAX, 8));
        assert_eq!(mp(&p), Value::uinteger(u64::MAX, DType::UInt64));

        let mut p = vec![0xD0];
        p.extend(be(200, 1));
        assert_eq!(mp(&p), Value::integer(-56, DType::Int8));

        let mut p = vec![0xD2];
        p.extend(be(u32::MAX as u64, 4));
        assert_eq!(mp(&p), Value::integer(-1, DType::Int32));

        let mut p = vec![0xD3];
        p.extend(be(1u64 << 63, 8));
        assert_eq!(mp(&p), Value::integer(i64::MIN, DType::Int64));
    }

    #[test]
    fn the_floats_come_back_by_their_bits() {
        let mut p = vec![0xCA];
        p.extend(be(u64::from(1.5f32.to_bits()), 4));
        assert_eq!(mp(&p), Value::number(DType::Single, 1.5));

        let mut p = vec![0xCB];
        p.extend(be((-2.5f64).to_bits(), 8));
        assert_eq!(mp(&p), Value::number(DType::Double, -2.5));
    }

    #[test]
    fn the_texts_and_their_lengths_come_back() {
        // a fixstr, an empty one, an 8-bit, a 16-bit and a 32-bit
        assert_eq!(mp(b"\xa1a"), Value::string("a"));
        assert_eq!(mp(b"\xa0"), Value::string(""));

        let mut p = vec![0xD9, 2];
        p.extend(b"hi");
        assert_eq!(mp(&p), Value::string("hi"));

        let mut p = vec![0xDA, 0x01, 0x00];
        p.extend(std::iter::repeat_n(b'x', 256));
        assert_eq!(mp(&p).as_str().expect("text").len(), 256);

        let mut p = vec![0xDB, 0, 0, 1, 0];
        p.extend(std::iter::repeat_n(b'y', 256));
        assert_eq!(mp(&p).as_str().expect("text").len(), 256);
    }

    #[test]
    fn the_arrays_and_maps_keep_their_shapes() {
        // a fix array, a fix map, a 16-bit array and map
        let v = mp(&[0x92, 0x01, 0x02]);
        assert_eq!(v.size(), 2);
        assert_eq!(v.index(1).expect("item").as_i64().expect("number"), 2);

        let m = mp(&[0x81, 0xA1, b'a', 0x01]);
        assert!(m.is_object());
        assert_eq!(m.at("a").expect("member").as_i64().expect("number"), 1);

        let mut p = vec![0xDC, 0x01, 0x00];
        p.extend(std::iter::repeat_n(0x00, 256));
        assert_eq!(mp(&p).size(), 256);

        let mut p = vec![0xDE, 0x00, 0x01];
        p.push(0xA1);
        p.push(b'k');
        p.push(0x07);
        assert_eq!(mp(&p).size(), 1);
    }

    #[test]
    fn a_non_text_map_key_becomes_its_text() {
        // an integer key, a float key, a boolean key and a nil key
        let mut p = vec![0x84];
        p.push(0x01); // key 1
        p.push(0x00);
        p.push(0xCB); // key 0.5
        p.extend(be(0.5f64.to_bits(), 8));
        p.push(0xC3);
        p.push(0xC3); // key true
        p.push(0xC0);
        p.push(0xC0); // key nil
        p.push(0x00);
        let m = mp(&p);
        assert!(m.is_object() && m.size() == 4);
        assert!(m.get("1").is_some(), "keys: {m:?}");
        assert!(m.get("0.5").is_some(), "keys: {m:?}");
        assert!(m.get("true").is_some(), "keys: {m:?}");
        assert!(m.get("null").is_some(), "keys: {m:?}");
    }

    #[test]
    fn a_map_key_must_be_text_a_number_a_boolean_or_nil() {
        // an array as a key
        err(&[0x81, 0x91, 0x01, 0x00], "msgpack: a map key");
    }

    #[test]
    fn bin_becomes_a_byte_array_and_ext_an_extension() {
        // bin 8 with four bytes
        let p = vec![0xC4, 0x04, 0x00, 0x01, 0x02, 0xFF];
        let b = mp(&p);
        assert!(b.is_ndarray());
        assert_eq!(b.as_ndarray().expect("array").dtype, DType::Byte);
        assert_eq!(b.as_ndarray().expect("array").bytes()[3], 0xFF);

        // a 16-bit bin
        let p = vec![0xC5, 0x00, 0x02, 9, 9];
        assert_eq!(mp(&p).as_ndarray().expect("array").numel(), 2);

        // ext 16 (a fixed-size form): type -1, four bytes of 7
        let p = vec![0xD6, 0xFF, 7, 7, 7, 7];
        let e = mp(&p);
        assert!(e.is_extension());
        assert_eq!(e.as_extension().expect("ext").type_id, u64::MAX);
        assert_eq!(e.as_extension().expect("ext").bytes, vec![7; 4]);

        // ext 8 with a one-byte type and length
        let p = vec![0xC7, 0x02, 0x05, 9, 9];
        let e = mp(&p);
        assert_eq!(e.as_extension().expect("ext").type_id, 5);
        assert_eq!(e.as_extension().expect("ext").bytes.len(), 2);
    }

    #[test]
    fn the_typed_nd_array_forms_come_back() {
        // 0xc1 0xd1: an int16 [[1, 2], [-300, 4]]
        let a = mp(&hx("c1d102000000020000000200010002fed40004"));
        assert!(a.is_ndarray());
        assert_eq!(a.as_ndarray().expect("array").dtype, DType::Int16);
        assert_eq!(a.as_ndarray().expect("array").dims, vec![2, 2]);
        assert_eq!(a.as_ndarray().expect("array").get(2), -300.0);
        assert_eq!(a.as_ndarray().expect("array").get(3), 4.0);

        // 0xc1 0xcb: a double [3.5, -1.5]
        let f = mp(&hx("c1cb0100000002400c000000000000bff8000000000000"));
        assert!(f.is_ndarray());
        assert_eq!(f.as_ndarray().expect("array").dims, vec![2]);
        assert_eq!(f.as_ndarray().expect("array").get(0), 3.5);
        assert_eq!(f.as_ndarray().expect("array").get(1), -1.5);

        // 0xc1 0xcf with D = 0: one uint64
        let s = mp(&hx("c1cf000000010000000000"));
        assert!(s.is_number());
        assert_eq!(s.as_u64().expect("number"), 1u64 << 40);
    }

    #[test]
    fn the_containers_of_unknown_length_come_back() {
        // 0xc1 0xc3 ... 0xc1 0xc2: [1, "a"]
        let l = mp(&hx("c1c301a161c1c2"));
        assert!(l.is_array() && l.size() == 2);
        assert_eq!(l.index(1).expect("item").as_str().expect("text"), "a");

        // 0xc1 0x01 ... 0xc1 0x00: {"a": 1, "b": [1, 2]}
        let m = mp(&hx("c101a16101a162c1c30102c1c2c100"));
        assert!(m.is_object() && m.size() == 2);
        assert_eq!(m.get("b").expect("member").size(), 2);

        // an empty array of unknown length
        let e = mp(&hx("c1c3c1c2"));
        assert!(e.is_array());
        assert_eq!(e.size(), 0);
    }

    #[test]
    fn the_forms_that_are_not_read_are_errors() {
        // a record template: 0xc1 before an array
        err(&hx("c19201"), "msgpack: records with a template");
        // an end where none is open
        err(&hx("92c1c2"), "msgpack: the end of a container");
        // an unknown 0xc1 form
        err(&[0xC1, 0x50], "msgpack: an unknown 0xc1 form");
        // truncated data: a two-element array with one element left, and a
        // five-byte text with two
        err(&[0x92, 0x01], "msgpack: an array longer than the data");
        err(&hx("da0005ab"), "msgpack: unexpected end");
        // a map whose first value is an array: the key is not text
        err(&[0x81, 0x90, 0x01], "msgpack: a map key");
        // (text that is not UTF-8 is no longer an error: the bytes are kept, as
        // C++ does -- see the_bytes_of_a_string_are_kept)
    }

    #[test]
    fn the_bytes_of_a_string_are_kept() {
        // a str1 holding 0xFF: C++ reads it and keeps the byte, so jdai does too
        let v = mp(&[0xA1, 0xFF]);
        assert_eq!(v.as_bytes().unwrap(), &[0xFF][..]);
        // and a round trip writes the same byte back
        let back = dump(&v, false, false).unwrap();
        assert_eq!(back, vec![0xA1, 0xFF]);
    }

    #[test]
    fn the_depth_limit_holds() {
        // 1024 nested one-element arrays: deeper than a limit of 10
        let mut p = vec![0x91; 1024];
        p.push(0x00);
        let o = ReadOptions {
            max_depth: 10,
            ..Default::default()
        };
        assert!(parse(&p, &o).is_err());
    }

    #[test]
    fn the_writer_takes_the_smallest_encoding() {
        // the fixints and the small forms
        assert_eq!(
            dump(&Value::uinteger(0, DType::UInt8), false, false).expect("dump"),
            vec![0x00]
        );
        assert_eq!(
            dump(&Value::uinteger(127, DType::UInt8), false, false).expect("dump"),
            vec![0x7F]
        );
        assert_eq!(
            dump(&Value::integer(-1, DType::Int8), false, false).expect("dump"),
            vec![0xFF]
        );
        assert_eq!(
            dump(&Value::integer(-32, DType::Int8), false, false).expect("dump"),
            vec![0xE0]
        );
        assert_eq!(
            dump(&Value::uinteger(200, DType::UInt8), false, false).expect("dump"),
            vec![0xCC, 200]
        );
        assert_eq!(
            dump(&Value::integer(-33, DType::Int16), false, false).expect("dump"),
            vec![0xD0, 0xDF]
        );
        assert_eq!(dump(&Value::Null, false, false).expect("dump"), vec![0xC0]);
        assert_eq!(
            dump(&Value::Bool(true), false, false).expect("dump"),
            vec![0xC3]
        );

        // a double stays float64 unless asked otherwise
        let three = Value::number(DType::Double, 3.0);
        assert_eq!(dump(&three, false, false).expect("dump").len(), 9);
        assert_eq!(dump(&three, true, false).expect("dump"), vec![0x03]);

        // text in its fix, 8-bit and 16-bit forms
        assert_eq!(
            dump(&Value::string("a"), false, false).expect("dump"),
            vec![0xA1, b'a']
        );
        let long = "y".repeat(32);
        let b = dump(&Value::string(&long), false, false).expect("dump");
        assert_eq!(b[0], 0xD9); // str8: above the fix str's 31

        let long = "y".repeat(300);
        let b = dump(&Value::string(&long), false, false).expect("dump");
        assert_eq!(b[0], 0xDA); // str16: above str8's 255
    }

    #[test]
    fn an_array_of_arrays_writes_as_nested_lists() {
        let v = Value::list(vec![
            Value::list(vec![
                Value::uinteger(1, DType::UInt8),
                Value::uinteger(2, DType::UInt8),
            ]),
            Value::list(vec![
                Value::uinteger(3, DType::UInt8),
                Value::uinteger(4, DType::UInt8),
            ]),
        ]);
        assert_eq!(
            dump(&v, false, false).expect("dump"),
            vec![0x92, 0x92, 0x01, 0x02, 0x92, 0x03, 0x04]
        );
    }

    #[test]
    fn a_column_major_array_writes_in_row_order() {
        // [[1, -2], [3, 400]] stored column major
        let mut m = NdArray::make(DType::Int16, &[2, 2], Order::ColMajor, false).expect("make");
        let mv: Vec<u8> = [1i16, 3, -2, 400]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        m.bytes_mut()[..8].copy_from_slice(&mv);

        let b = dump(&Value::nd(m), false, false).expect("dump");
        let back = mp(&b);
        assert_eq!(back.size(), 2);
        assert_eq!(
            back.index(0)
                .expect("row")
                .index(1)
                .expect("item")
                .as_i64()
                .expect("number"),
            -2
        );
        assert_eq!(
            back.index(1)
                .expect("row")
                .index(1)
                .expect("item")
                .as_i64()
                .expect("number"),
            400
        );
    }

    #[test]
    fn bin_and_byte_arrays_write_as_bin() {
        let mut a = NdArray::make(DType::Byte, &[4], Order::RowMajor, false).expect("make");
        a.bytes_mut()[..4].copy_from_slice(&[0, 1, 2, 0xFF]);
        assert_eq!(
            dump(&Value::nd(a), false, false).expect("dump"),
            vec![0xC4, 0x04, 0x00, 0x01, 0x02, 0xFF]
        );
    }

    #[test]
    fn the_packed_form_writes_typed_nd_arrays() {
        // a float32 [2, 3] of -2.5 .. 2.5
        let mut x = NdArray::make(DType::Single, &[2, 3], Order::RowMajor, false).expect("make");
        for k in 0..6 {
            let v = (k as f32) - 2.5;
            x.bytes_mut()[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }

        let packed = dump(&Value::nd(x.clone()), false, true).expect("dump");
        assert_eq!(packed[0], 0xC1);
        assert_eq!(packed[1], 0xCA);
        assert_eq!(packed[2], 2);

        let back = mp(&packed);
        assert_eq!(back, Value::nd(x));
    }

    #[test]
    fn a_half_and_a_bool_array_write_in_their_forms() {
        // half elements write as float32 in the nested form
        let mut h = NdArray::make(DType::Half, &[1], Order::RowMajor, false).expect("make");
        h.bytes_mut()[..2].copy_from_slice(&crate::dtype::f32_to_half(1.5).to_le_bytes());
        let b = dump(&Value::nd(h), false, false).expect("dump");
        assert_eq!(b[0], 0x91); // a one-element array
        assert_eq!(b[1], 0xCA); // a float32

        // bool elements write as the true and false markers
        let mut bo = NdArray::make(DType::Bool, &[2], Order::RowMajor, false).expect("make");
        bo.bytes_mut()[..2].copy_from_slice(&[1, 0]);
        assert_eq!(
            dump(&Value::nd(bo), false, false).expect("dump"),
            vec![0x92, 0xC3, 0xC2]
        );
    }

    #[test]
    fn an_extension_writes_its_fixed_or_counted_form() {
        // four bytes: the fixed form (0xd6), the type as a signed byte
        let e = Value::extension(u64::MAX, vec![7; 4]);
        let b = dump(&e, false, false).expect("dump");
        assert_eq!(b[0], 0xD6);
        assert_eq!(b[1], 0xFF);

        // five bytes: the counted form with the one-byte length
        let e = Value::extension(5, vec![9; 5]);
        let b = dump(&e, false, false).expect("dump");
        assert_eq!(b[0], 0xC7);
        assert_eq!(b[1], 5);
        assert_eq!(b[2], 5);
    }

    #[test]
    fn a_complex_array_has_no_form() {
        let a = NdArray::make(DType::Double, &[2], Order::RowMajor, true).expect("make");
        let e = dump(&Value::nd(a), false, false).expect_err("this must not write");
        assert!(e.to_string().contains("complex"));
    }

    #[test]
    fn the_wide_length_forms_read() {
        // bin 32, ext 16 and ext 32, str 32
        let mut p = vec![0xC6];
        p.extend(be(2, 4));
        p.extend([1, 2]);
        assert_eq!(mp(&p).as_ndarray().expect("array").numel(), 2);

        let mut p = vec![0xC8];
        p.extend(be(1, 2));
        p.push(3);
        p.push(4);
        assert_eq!(mp(&p).as_extension().expect("ext").bytes.len(), 1);

        let mut p = vec![0xC9];
        p.extend(be(1, 4));
        p.push(3);
        p.push(4);
        assert_eq!(mp(&p).as_extension().expect("ext").bytes.len(), 1);

        let mut p = vec![0xDB];
        p.extend(be(2, 4));
        p.extend(b"hi");
        assert_eq!(mp(&p), Value::string("hi"));
    }

    #[test]
    fn a_negative_integer_map_key_becomes_its_text() {
        // -1 as a key (a negative fixint) and -200 (an int16)
        let mut p = vec![0x82];
        p.push(0xFF); // key -1
        p.push(0x01);
        p.push(0xD1); // key -200
        p.extend(be(0xFF38, 2));
        p.push(0x02);
        let m = mp(&p);
        assert!(m.get("-1").is_some(), "keys: {m:?}");
        assert!(m.get("-200").is_some(), "keys: {m:?}");
    }

    #[test]
    fn a_map_longer_than_the_data_is_an_error() {
        // a fix map of two with no members at all
        err(&[0x82], "msgpack: a map longer than the data");
    }

    #[test]
    fn a_typed_array_too_large_is_an_error() {
        // D = 2, two dimensions of 2^32 - 1 of uint64: the count overflows
        let mut p = vec![0xC1, 0xCF, 0x02];
        p.extend(be(0xFFFF_FFFF, 4));
        p.extend(be(0xFFFF_FFFF, 4));
        let e = parse(&p, &opt()).expect_err("this must not parse");
        assert!(e.to_string().contains("too large"));
    }

    #[test]
    fn the_scalar_typed_form_reads_for_every_type() {
        // D = 0: one value of each type, big-endian
        for (mk, t, bits) in [
            (0xCAu8, DType::Single, u64::from(2.5f32.to_bits())),
            (0xCB, DType::Double, 2.5f64.to_bits()),
            (0xCC, DType::UInt8, 7),
            (0xCD, DType::UInt16, 700),
            (0xCE, DType::UInt32, 70000),
            (0xCF, DType::UInt64, 1u64 << 40),
            (0xD0, DType::Int8, u64::from(200u8)),      // -56
            (0xD1, DType::Int16, u64::from(0xFF38u16)), // -200
            (0xD2, DType::Int32, u64::from(0xFFFF_FFFFu32)), // -1
            (0xD3, DType::Int64, u64::MAX),
        ] {
            let mut p = vec![0xC1, mk, 0x00];
            p.extend(be(bits, t.size()));
            let v = mp(&p);
            assert!(v.is_number(), "{mk:#04x} gives a number");
            assert_eq!(v.dtype(), t, "{mk:#04x} keeps its type");
        }
    }

    /// an N-D array around these bytes, without the size check of `make`
    fn bare(dtype: DType, dims: Vec<u64>) -> NdArray {
        NdArray {
            dtype,
            dims,
            order: Order::RowMajor,
            complex: false,
            buf: crate::value::Buffer::zeroed(0),
        }
    }

    #[test]
    fn the_packed_form_writes_every_element_type() {
        // each dtype packs as its own marker; the values stay zeroed. A one
        // dimensional Byte array is the bin form, so it reads as 0xc4 here.
        for (dt, mk) in [
            (DType::Single, 0xCAu8),
            (DType::Double, 0xCB),
            (DType::UInt8, 0xCC),
            (DType::UInt16, 0xCD),
            (DType::UInt32, 0xCE),
            (DType::UInt64, 0xCF),
            (DType::Int8, 0xD0),
            (DType::Int16, 0xD1),
            (DType::Int32, 0xD2),
            (DType::Int64, 0xD3),
            (DType::Half, 0xCA), // through the float32 it becomes
            (DType::Bool, 0xCC), // one byte each
            (DType::Char, 0xCC),
        ] {
            let a = NdArray::make(dt, &[2], Order::RowMajor, false).expect("make");
            let b = dump(&Value::nd(a), false, true).expect("dump");
            assert_eq!(b[0], 0xC1, "{} packs as 0xc1", dt.name());
            assert_eq!(b[1], mk, "{} packs as {mk:#04x}", dt.name());
            assert_eq!(b[2], 1, "one dimension");
        }

        // a Byte array is bin whether packed or not
        let a = NdArray::make(DType::Byte, &[2], Order::RowMajor, false).expect("make");
        let b = dump(&Value::nd(a), false, true).expect("dump");
        assert_eq!(b[0], 0xC4);
    }

    #[test]
    fn a_packed_half_array_writes_float32_values() {
        // a half [1.5] packs as a float32 typed array
        let mut h = NdArray::make(DType::Half, &[1], Order::RowMajor, false).expect("make");
        h.bytes_mut()[..2].copy_from_slice(&crate::dtype::f32_to_half(1.5).to_le_bytes());
        let b = dump(&Value::nd(h), false, true).expect("dump");
        assert_eq!(&b[0..3], &[0xC1, 0xCA, 0x01]);
        assert_eq!(&b[7..11], &1.5f32.to_be_bytes());
    }

    #[test]
    fn a_typed_array_with_too_many_dimensions_is_an_error() {
        let a = bare(DType::UInt8, vec![1; 256]);
        let e = dump(&Value::nd(a), false, true).expect_err("this must not write");
        assert!(e.to_string().contains("255 dimensions"));
    }

    #[test]
    fn a_typed_array_dimension_above_2_32_is_an_error() {
        let a = bare(DType::UInt8, vec![1u64 << 32]);
        let e = dump(&Value::nd(a), false, true).expect_err("this must not write");
        assert!(e.to_string().contains("2^32"));
    }

    #[test]
    fn a_big_object_writes_as_a_16_bit_map() {
        // sixteen members: above the fix map's fifteen
        let mut m = Vec::new();

        for k in 0..16 {
            m.push((format!("k{k}"), Value::uinteger(k, DType::UInt8)));
        }

        let b = dump(&Value::map(m), false, false).expect("dump");
        assert_eq!(b[0], 0xDE); // map 16
        assert_eq!(b[1], 0x00);
        assert_eq!(b[2], 0x10);

        let back = mp(&b);
        assert_eq!(back.size(), 16);
    }

    #[test]
    fn long_arrays_write_in_their_widest_needed_form() {
        // fifteen: the fix array; sixteen: array 16; 65536: array 32
        let v = Value::list(vec![Value::uinteger(1, DType::UInt8); 15]);
        let b = dump(&v, false, false).expect("dump");
        assert_eq!(b[0], 0x9F); // a fix array of fifteen

        let v = Value::list(vec![Value::uinteger(1, DType::UInt8); 16]);
        let b = dump(&v, false, false).expect("dump");
        assert_eq!(b[0], 0xDC); // array 16

        let v = Value::list(vec![Value::uinteger(1, DType::UInt8); 65536]);
        let b = dump(&v, false, false).expect("dump");
        assert_eq!(b[0], 0xDD); // array 32
    }

    #[test]
    fn every_extension_length_finds_its_form() {
        // 1, 2, 8 and 16 bytes: the fixed forms; 3 and 300: the counted ones
        for (len, mk) in [(1usize, 0xD4u8), (2, 0xD5), (8, 0xD7), (16, 0xD8)] {
            let e = Value::extension(1, vec![2; len]);
            let b = dump(&e, false, false).expect("dump");
            assert_eq!(b[0], mk, "{len} bytes pack as {mk:#04x}");
        }

        let e = Value::extension(1, vec![2; 3]);
        let b = dump(&e, false, false).expect("dump");
        assert_eq!(b[0], 0xC7); // ext 8

        let e = Value::extension(1, vec![2; 300]);
        let b = dump(&e, false, false).expect("dump");
        assert_eq!(b[0], 0xC8); // ext 16
    }

    #[test]
    fn several_documents_read_as_a_list() {
        let v = parse(&[0x01, 0x02], &opt()).expect("it parses");
        assert!(v.is_array() && v.size() == 2);
        assert!(parse(&[], &opt()).is_err());

        // parse_at stops after the first document
        let (v, at) = parse_at(&[0x01, 0x02], &opt()).expect("it parses");
        assert_eq!(at, 1);
        assert_eq!(v, Value::uinteger(1, DType::UInt8));
    }

    #[test]
    fn the_g17_text_matches_c_printf() {
        // the texts C's printf("%.17g") gives for these values
        assert_eq!(g17(0.5), "0.5");
        assert_eq!(g17(-1.25), "-1.25");
        assert_eq!(g17(0.0), "0");
        assert_eq!(g17(1e300), "1.0000000000000001e+300");
        assert_eq!(g17(1e17), "1e+17");
        assert_eq!(g17(1e16), "10000000000000000");
        assert_eq!(g17(1e-5), "1.0000000000000001e-05");
        assert_eq!(g17(1234.5678), "1234.5678");
        assert_eq!(g17(-0.0001), "-0.0001");
        assert_eq!(g17(1.0 / 3.0), "0.33333333333333331");
        assert_eq!(g17(f64::NAN), "nan");
        assert_eq!(g17(f64::INFINITY), "inf");
        assert_eq!(g17(f64::NEG_INFINITY), "-inf");
    }

    #[test]
    fn the_writer_and_reader_agree_on_every_scalar() {
        // every marker form the reader knows writes back as itself
        let vals = vec![
            Value::uinteger(0, DType::UInt8),
            Value::uinteger(127, DType::UInt8),
            Value::uinteger(200, DType::UInt8),
            Value::uinteger(40000, DType::UInt16),
            Value::uinteger(70000, DType::UInt32),
            Value::uinteger(u64::MAX, DType::UInt64),
            Value::integer(-1, DType::Int8),
            Value::integer(-32, DType::Int8),
            // the reader gives each marker its own type: -33 comes back int8
            Value::integer(-33, DType::Int8),
            Value::integer(-20000, DType::Int16),
            Value::integer(-2147483648, DType::Int32),
            Value::integer(i64::MIN, DType::Int64),
            Value::number(DType::Single, 1.5),
            Value::number(DType::Double, -2.5),
            Value::string(""),
            Value::string("a"),
            Value::string("x".repeat(300)),
            Value::Bool(true),
            Value::Bool(false),
            Value::Null,
        ];

        for v in vals {
            let b = dump(&v, false, false).expect("dump");
            let back = mp(&b);
            assert_eq!(back, v, "{:?} does not round-trip", v);
        }

        // a big number writes as its text and reads back as a string
        let bn = Value::bignum("123456789012345678901234567890");
        let back = mp(&dump(&bn, false, false).expect("dump"));
        assert_eq!(back, Value::string("123456789012345678901234567890"));
    }
}
