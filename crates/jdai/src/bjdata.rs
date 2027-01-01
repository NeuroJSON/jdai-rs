// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The BJData (Draft 4) and UBJSON (Draft 12) reader.
//!
//! A document becomes a [`Value`] tree: typed arrays are copied in one block
//! keeping their memory order, structure-of-arrays records are filled field by
//! field — as objects, or as columns on request — and dictionary strings are
//! shared between records. The JData annotations (`_ArrayType_`,
//! `_ArrayZipData_`, ...) are interpreted by the JData layer, not here.

use std::cell::Cell;
use std::sync::Arc;

use crate::builder::Builder;
use crate::dtype::{half_to_f32, DType};
use crate::error::{Error, Result};
use crate::mmap::{mmap_item, mmap_member, MmapEntry, MmapTable};
use crate::value::{last_wins, Buffer, Key, NdArray, Order, Owner, Value, MAX_EMPTY_ROWS};

/// The deepest nesting a document may have, as C++ `ReadOptions::max_depth`.
pub const MAX_DEPTH: usize = 1024;

/// How binary documents are read.
#[derive(Clone, Debug)]
pub struct ReadOptions {
    /// UBJSON Draft 12: big-endian numbers, and no `u`/`m`/`M`/`h`/`B`/`E`
    /// markers
    pub ubjson: bool,
    /// deeper nesting than this is an error
    pub max_depth: usize,
    /// structure-of-arrays records as an object of columns — an N-D array per
    /// numeric field, shaped by the record count — instead of an array of objects
    pub soa_columns: bool,
    /// with [`soa_columns`](Self::soa_columns): the object of columns starts with
    /// a member named `\x01SoA` holding the record dims and the layout, so a
    /// consumer can tell it from an ordinary object
    pub soa_marker: bool,
    /// typed arrays become views into the input instead of copies, when
    /// [`input_owner`](Self::input_owner) keeps the input alive and the bytes
    /// need no reversing (little-endian data only) — C++
    /// `ReadOptions::zero_copy`
    pub zero_copy: bool,
    /// what keeps the input alive while views point into it (C++
    /// `ReadOptions::input_owner`); with [`zero_copy`](Self::zero_copy) set,
    /// every typed array is a view of these bytes
    pub input_owner: Option<Arc<Owner>>,
    /// of members with the same name keep one, with the last one's value at the
    /// first one's place (as [`JsonReadOptions::last_duplicate`]); MessagePack
    /// maps too
    ///
    /// [`JsonReadOptions::last_duplicate`]: crate::json::JsonReadOptions::last_duplicate
    pub last_duplicate: bool,
}

impl Default for ReadOptions {
    fn default() -> ReadOptions {
        ReadOptions {
            ubjson: false,
            max_depth: MAX_DEPTH,
            soa_columns: false,
            soa_marker: false,
            zero_copy: false,
            input_owner: None,
            last_duplicate: false,
        }
    }
}

impl ReadOptions {
    /// The default options, as C++ `ReadOptions()` (BJData, no columnar SoA).
    pub fn new() -> ReadOptions {
        ReadOptions::default()
    }
}

/// The most elements an array may have (2^56): room left to multiply by an
/// element size.
const MAX_ELEMENTS: u64 = 1 << 56;

/// The product of the dimensions, or `None` when it would pass
/// [`MAX_ELEMENTS`] — C++ `bits::dims_product`.
fn dims_product(dims: &[u64]) -> Option<u64> {
    let mut total: u64 = 1;

    for &d in dims {
        if d != 0 && total > MAX_ELEMENTS / d {
            return None;
        }

        total = total.saturating_mul(d);
    }

    Some(total)
}

/// Bytes per element of a marker, or 0 when the marker is not a number.
pub(crate) fn fixed_size(m: u8) -> usize {
    match m {
        b'i' | b'U' | b'C' | b'B' => 1,
        b'I' | b'u' | b'h' => 2,
        b'l' | b'm' | b'd' => 4,
        b'L' | b'M' | b'D' => 8,
        _ => 0,
    }
}

/// The width of an integer marker and whether it is signed: 'i', 'I', 'l' and
/// 'L' are signed, the rest unsigned.
fn int_width(t: u8) -> Option<(usize, bool)> {
    let (nb, sign) = match t {
        b'i' => (1, true),
        b'U' => (1, false),
        b'I' => (2, true),
        b'u' => (2, false),
        b'l' => (4, true),
        b'm' => (4, false),
        b'L' => (8, true),
        b'M' => (8, false),
        _ => return None,
    };

    Some((nb, sign))
}

/// The width of a dictionary index: 1, 2, 4 or 8 bytes. The width follows the
/// index's bit count, so this is the same on a 32-bit target — where a `usize`
/// never exceeds 4 bytes and the 8-byte width is unreachable — and on a 64-bit
/// one.
fn dict_width(k: usize) -> usize {
    let bits = usize::BITS - k.leading_zeros();
    if bits <= 8 {
        1
    } else if bits <= 16 {
        2
    } else if bits <= 32 {
        4
    } else {
        8
    }
}

/// The result of [`Reader::uniform`]: the element type, whether its leaves are
/// booleans, the shape to append to the record dims, and the path from the
/// field to every leaf.
type Uniform = (DType, bool, Vec<u64>, Vec<Vec<usize>>);

/// One field of a structure-of-arrays schema, or one element of an array field.
#[derive(Clone)]
struct Field {
    name: Key,
    /// 'f' a fixed number, 'T'/'Z' a boolean or null, 'S'/'H' fixed text,
    /// 'd' a dictionary index, 'O' an offset-table index, '{' members, '[' elements
    kind: u8,
    /// for 'f'
    dt: DType,
    /// payload bytes per record
    width: usize,
    /// '{' members, '[' elements
    sub: Vec<Field>,
    /// 'd': the strings (or bignums)
    dict: Vec<Value>,
    /// 'O': the index into the offset tables that follow the payload
    oslot: usize,
    /// where record `e`'s bytes are: `col + e * stride`, as an absolute byte
    /// offset (set per payload; not for '{' or '[')
    col: usize,
    stride: usize,
}

impl Field {
    fn new(name: impl Into<Key>) -> Field {
        Field {
            name: name.into(),
            kind: 0,
            dt: DType::Double,
            width: 0,
            sub: Vec::new(),
            dict: Vec::new(),
            oslot: 0,
            col: 0,
            stride: 0,
        }
    }
}

/// The offset table and text buffer of one 'O' field, after the payload.
struct TextTable {
    off: Vec<u64>,
    /// where the text bytes are, as an absolute offset
    text: usize,
}

/// How a container opens.
pub(crate) enum Head {
    /// numbers of one marker: the dimensions and their order
    Fixed(u8, Vec<u64>, Order),
    /// structure-of-arrays records, at their schema
    Soa,
    /// values: how many (None: up to the closing bracket), and the marker they
    /// share, or 0 when each has its own
    Items(Option<u64>, u8),
}

/// Structure-of-arrays records.
pub(crate) struct Soa {
    fs: Vec<Field>,
    pub(crate) dims: Vec<u64>,
    pub(crate) order: Order,
    pub(crate) count: u64,
    /// bytes per record
    pub(crate) rec: usize,
    /// `{$` (columns) rather than `[$` (interleaved)
    pub(crate) columnar: bool,
    /// the paths of the 'O' fields, whose tables follow the payload
    pub(crate) slots: Vec<Vec<usize>>,
    tables: Vec<TextTable>,
}

impl Soa {
    /// Say where the fields are, the payload being at `base`.
    pub(crate) fn place(&mut self, base: usize) {
        Reader::place(
            &mut self.fs,
            base,
            self.rec,
            self.columnar,
            self.count,
            &mut 0,
            &mut 0,
        );
    }
}

/// The reader: a byte slice, its position, and the options.
pub(crate) struct Reader<'a> {
    p: &'a [u8],
    pub(crate) at: usize,
    o: &'a ReadOptions,
    /// numbers are big-endian (UBJSON)
    pub(crate) big: bool,
    /// multi-byte numbers need their bytes reversed
    swap: bool,
    pub(crate) depth: usize,
    /// Set when an error is for want of bytes, which more input may mend.
    pub(crate) cut: Cell<bool>,
    /// The JSON-Mmap table a scan records locators into (C++ `ReadOptions::mmap`);
    /// `None` reads without recording.
    table: Option<&'a mut MmapTable>,
    /// The path of the value being read, `$` at the root (recording only).
    path: String,
    /// Reading a member whose name says its arrays are a payload to decode:
    /// they are given as views of the input (C++ `zip`).
    zip: bool,
    /// [`parse_in_place`]'s mark, the owner of the payloads left in the input.
    mark: Option<&'a Arc<Owner>>,
}

/// Payloads from this size on are left in the input by [`parse_in_place`]: a
/// smaller one costs little to copy.
const IN_PLACE: usize = 64 << 10;

impl Reader<'_> {
    pub(crate) fn new<'a>(p: &'a [u8], at: usize, o: &'a ReadOptions) -> Reader<'a> {
        Reader {
            p,
            at,
            o,
            big: o.ubjson,
            swap: o.ubjson == cfg!(target_endian = "little"),
            depth: 0,
            cut: Cell::new(false),
            table: None,
            path: String::new(),
            zip: false,
            mark: None,
        }
    }

    /// A reader that records a locator for every root, member and untyped-array
    /// item into `table` (the C++ `scan_mmap`'s BJData path).
    fn new_scanned<'a>(
        p: &'a [u8],
        at: usize,
        o: &'a ReadOptions,
        table: &'a mut MmapTable,
    ) -> Reader<'a> {
        Reader {
            table: Some(table),
            ..Self::new(p, at, o)
        }
    }

    /// C++ `bad`: the message carries the "bjdata: " prefix and the position.
    pub(crate) fn bad(&self, what: &str) -> Error {
        Error::malformed(format!("bjdata: {what}"), self.at)
    }

    /// C++ `throw Error("bjdata: unexpected end of data", n)`: the position is
    /// the end of the input, not where the read stopped.
    fn truncated(&self) -> Error {
        self.cut.set(true);
        Error::malformed("bjdata: unexpected end of data", self.p.len())
    }

    /// As [`bad`](Self::bad), for a count that the bytes at hand cannot hold.
    fn short(&self, what: &str) -> Error {
        self.cut.set(true);
        self.bad(what)
    }

    /// True when `k` bytes are left at the position.
    pub(crate) fn need(&self, k: u64) -> Result<()> {
        if k > (self.p.len() - self.at) as u64 {
            return Err(self.truncated());
        }

        Ok(())
    }

    pub(crate) fn peek(&self) -> Result<u8> {
        self.p.get(self.at).copied().ok_or_else(|| self.truncated())
    }

    fn next(&mut self) -> Result<u8> {
        let c = self.peek()?;
        self.at += 1;
        Ok(c)
    }

    pub(crate) fn skip_noop(&mut self) {
        while self.at < self.p.len() && self.p[self.at] == b'N' {
            self.at += 1;
        }
    }

    /// A no-op may take the place of a key, never of the value after one (the
    /// spec's No-Op); checked only when the value has a marker, so an untyped
    /// object.
    pub(crate) fn value_after_key(&self) -> Result<()> {
        if self.at < self.p.len() && self.p[self.at] == b'N' {
            return Err(self.bad("a no-op between a key and its value"));
        }

        Ok(())
    }

    /// An object member's key, with the no-ops before it skipped; `typed` is the
    /// object's value type, or 0 when it has none.
    pub(crate) fn member_key(&mut self, typed: u8) -> Result<Key> {
        self.skip_noop();
        // the key keeps its bytes: a BJData/UBJSON object key that holds bytes
        // which are not UTF-8 round-trips exactly, as C++'s std::string does
        let key = Key::from(self.text_bytes()?);
        self.zip = self.mark.is_some() && key.as_bytes() == b"_ArrayZipData_";

        if typed == 0 {
            self.value_after_key()?;
        }

        Ok(key)
    }

    /// `nb` bytes at `q` as an unsigned integer in the file's byte order.
    fn word(&self, q: usize, nb: usize) -> u64 {
        let w = &self.p[q..q + nb];

        // one load of the word's width, not a shift per byte
        match (nb, self.big) {
            (1, _) => u64::from(w[0]),
            (2, false) => u64::from(u16::from_le_bytes([w[0], w[1]])),
            (2, true) => u64::from(u16::from_be_bytes([w[0], w[1]])),
            (4, false) => u64::from(u32::from_le_bytes([w[0], w[1], w[2], w[3]])),
            (4, true) => u64::from(u32::from_be_bytes([w[0], w[1], w[2], w[3]])),
            (8, false) => u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]),
            (8, true) => u64::from_be_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]),
            _ => {
                let mut v: u64 = 0;

                for b in 0..nb {
                    let byte = w[if self.big { nb - 1 - b } else { b }];
                    v |= u64::from(byte) << (8 * b);
                }

                v
            }
        }
    }

    /// An integer of marker `t`, as an i64; a uint64 above i64::MAX wraps and is
    /// rejected where it is a count.
    fn integer_of(&mut self, t: u8) -> Result<i64> {
        let (nb, sign) = int_width(t).ok_or_else(|| {
            self.bad(&format!(
                "expected an integer marker, found '{}'",
                t as char
            ))
        })?;
        self.need(nb as u64)?;
        let mut v = self.word(self.at, nb);
        self.at += nb;

        if sign && nb < 8 && (v >> (8 * nb - 1)) & 1 == 1 {
            v |= !0u64 << (8 * nb);
        }

        Ok(v as i64)
    }

    /// A count or a length: a marker and its integer.
    fn count(&mut self) -> Result<u64> {
        let m = self.next()?;
        let c = self.integer_of(m)?;

        if c < 0 {
            return Err(self.bad("a negative length or count"));
        }

        Ok(c as u64)
    }

    /// A length-prefixed run of bytes as they are: an object key, a SoA field
    /// name, a `H` bignum or a JData byte stream need not be UTF-8, and the
    /// bytes are kept exactly as the file holds them.
    fn text_bytes(&mut self) -> Result<Vec<u8>> {
        let len = self.count()?;
        self.need(len)?;
        let q = self.at;
        self.at += len as usize;
        Ok(self.p[q..q + len as usize].to_vec())
    }

    // ---- scalars ----

    /// A number of the fixed-size marker `m` at `q` (no bounds check).
    pub(crate) fn number_at(&self, m: u8, q: usize) -> Value {
        match m {
            b'i' => Value::integer(i64::from(self.p[q] as i8), DType::Int8),
            b'U' => Value::uinteger(u64::from(self.p[q]), DType::UInt8),
            b'B' => Value::uinteger(u64::from(self.p[q]), DType::Byte),
            b'C' => Value::string_bytes(string_at(self.p, q, 1)),
            b'I' => Value::integer(i64::from(self.word(q, 2) as u16 as i16), DType::Int16),
            b'u' => Value::uinteger(self.word(q, 2), DType::UInt16),
            b'l' => Value::integer(i64::from(self.word(q, 4) as u32 as i32), DType::Int32),
            b'm' => Value::uinteger(self.word(q, 4), DType::UInt32),
            b'L' => Value::integer(self.word(q, 8) as i64, DType::Int64),
            b'M' => Value::uinteger(self.word(q, 8), DType::UInt64),
            b'h' => {
                let h = self.word(q, 2) as u16;
                Value::number(DType::Half, f64::from(half_to_f32(h)))
            }
            b'd' => {
                let w = self.word(q, 4) as u32;
                Value::number(DType::Single, f64::from(f32::from_bits(w)))
            }
            b'D' => Value::number(DType::Double, f64::from_bits(self.word(q, 8))),
            _ => Value::Null,
        }
    }

    /// A value whose marker `m` was just read.
    pub(crate) fn value_of(&mut self, m: u8) -> Result<Value> {
        let fs = fixed_size(m);

        if fs != 0 {
            self.need(fs as u64)?;
            let v = self.number_at(m, self.at);
            self.at += fs;
            return Ok(v);
        }

        match m {
            b'Z' => Ok(Value::Null),
            b'T' => Ok(Value::Bool(true)),
            b'F' => Ok(Value::Bool(false)),
            b'S' => Ok(Value::string_bytes(self.text_bytes()?)),
            b'H' => Ok(Value::bignum(self.text_bytes()?)),
            b'[' => self.array(),
            b'{' => self.object(),
            b'E' => {
                let type_id = self.count()?;
                let len = self.count()?;
                self.need(len)?;
                let b = self.p[self.at..self.at + len as usize].to_vec();
                self.at += len as usize;
                Ok(Value::extension(type_id, b))
            }
            _ => {
                // (a marker the container's items share is not just before)
                self.at = self.at.saturating_sub(1);
                Err(self.bad(&format!("an unknown marker 0x{m:02X}")))
            }
        }
    }

    pub(crate) fn value(&mut self) -> Result<Value> {
        self.skip_noop();
        self.depth += 1;

        if self.depth > self.o.max_depth {
            return Err(self.bad("the data are nested too deeply"));
        }

        let m = self.next()?;
        let v = crate::stack::guard_deep(self.depth, || self.value_of(m));
        self.depth -= 1;
        v
    }

    /// Record the opening of a locator: the value under the current path starts
    /// at 0-based `start`, with `before` no-op bytes before it (the C++
    /// `open_loc`). Returns the row, which the parse's own nested locators push
    /// down; [`Self::loc_close`] closes it.
    fn loc_open(&mut self, start: usize, before: u64) -> Option<usize> {
        self.table.as_deref_mut().map(|t| {
            t.entries.push(MmapEntry {
                path: Key::from(self.path.as_str()),
                start: (start + 1) as u64,
                length: 0,
                before,
                after: 0,
                fields: if before != 0 { 3 } else { 2 },
            });
            t.entries.len() - 1
        })
    }

    /// Close the locator row `row`: the value ends at 0-based `end`
    /// (exclusive).
    fn loc_close(&mut self, row: Option<usize>, end: usize) {
        if let (Some(t), Some(row)) = (self.table.as_deref_mut(), row) {
            if let Some(e) = t.entries.get_mut(row) {
                e.length = end as u64 + 1 - e.start;
            }
        }
    }

    /// The value at `at`, recorded as a locator under `sub` when a scan records
    /// (the C++ `located`); `typed` is the object's or array's value type, or 0
    /// when it has none (an untyped value skips its no-op bytes first, and
    /// those are the locator's `before`).
    ///
    /// `sub` builds the path from the parent's; it runs only when a table is
    /// being recorded, so a plain parse makes no path strings.
    fn located(&mut self, sub: impl FnOnce(&str) -> String, typed: u8) -> Result<Value> {
        if self.table.is_none() {
            return if typed != 0 {
                self.value_of(typed)
            } else {
                self.value()
            };
        }

        let before = self.at;

        if typed == 0 {
            self.skip_noop();
        }

        let start = self.at;
        let sub = sub(&self.path);
        let base = std::mem::replace(&mut self.path, sub);
        let row = self.loc_open(start, (start - before) as u64);
        let v = if typed != 0 {
            self.value_of(typed)?
        } else {
            self.value()?
        };
        self.loc_close(row, self.at);
        self.path = base;
        Ok(v)
    }

    // ---- N-D dimensions ----

    /// A list of nonnegative integers in array syntax (at `[` already consumed);
    /// `nested` is set when its first element is itself an array — the
    /// column-major wrapper.
    fn dims_list(&mut self, allow_nested: bool) -> Result<(Vec<u64>, bool)> {
        let mut d = Vec::new();
        let mut t = 0u8;
        let mut k = 0u64;
        let mut counted = false;

        if self.peek()? == b'$' {
            self.at += 1;
            t = self.next()?;

            if self.next()? != b'#' {
                return Err(self.bad("a typed dimension list without a count"));
            }

            k = self.count()?;
            counted = true;
        } else if self.peek()? == b'#' {
            self.at += 1;
            k = self.count()?;
            counted = true;
        }

        if t == 0 && allow_nested && self.peek()? == b'[' {
            // [[dims]]: column-major, and the outer list holds exactly the inner
            // one
            self.at += 1;
            let (inner, _) = self.dims_list(false)?;
            d = inner;

            let ok = if counted {
                k == 1
            } else {
                self.next()? == b']'
            };

            if !ok {
                return Err(self.bad("a column-major dimension list must wrap exactly one list"));
            }

            return Ok((d, true));
        }

        if counted {
            if k > (self.p.len() - self.at) as u64 {
                return Err(self.short("a dimension list longer than the data"));
            }

            for _ in 0..k {
                let m = if t != 0 { t } else { self.next()? };
                let x = self.integer_of(m)?;

                if x < 0 {
                    return Err(self.bad("a negative dimension"));
                }

                d.push(x as u64);
            }

            return Ok((d, false));
        }

        while self.peek()? != b']' {
            let m = self.next()?;
            let x = self.integer_of(m)?;

            if x < 0 {
                return Err(self.bad("a negative dimension"));
            }

            d.push(x as u64);
        }

        self.at += 1;
        Ok((d, false))
    }

    /// What follows `#`: a count (1-D) or an N-D list, with its memory order.
    fn dims_after_hash(&mut self) -> Result<(Vec<u64>, Order)> {
        if self.peek()? != b'[' {
            let k = self.count()?;
            return Ok((vec![k], Order::RowMajor));
        }

        self.at += 1;
        let (d, nested) = self.dims_list(!self.big)?;
        let order = if nested {
            Order::ColMajor
        } else {
            Order::RowMajor
        };
        Ok((d, order))
    }

    pub(crate) fn product(&self, dims: &[u64]) -> Result<u64> {
        dims_product(dims).ok_or_else(|| self.bad("array dimensions are too large"))
    }

    // ---- containers ----

    /// A typed array of fixed-size elements: one N-D array (a 1-D char array
    /// becomes text).
    pub(crate) fn typed_array(&mut self, t: u8, dims: Vec<u64>, order: Order) -> Result<Value> {
        let dt = DType::from_marker(t as char)
            .filter(|d| *d != DType::Bool)
            .ok_or_else(|| self.bad(&format!("a typed array of '{}'", t as char)))?;

        let total = self.product(&dims)?;
        let es = dt.size();

        if total > (self.p.len() - self.at) as u64 / es as u64 {
            return Err(self.truncated());
        }

        let bytes = total as usize * es;

        if dt == DType::Char && dims.len() == 1 {
            let s = string_at(self.p, self.at, bytes);
            self.at += bytes;
            return Ok(Value::string_bytes(s));
        }

        // a compressed payload, for the caller to decode where it is
        if let Some(mark) = self
            .mark
            .filter(|_| self.zip && bytes >= IN_PLACE && matches!(dt, DType::UInt8 | DType::Byte))
        {
            let buf = Buffer::view(Arc::clone(mark), self.at, bytes);
            self.at += bytes;
            return Ok(Value::nd(NdArray {
                dtype: dt,
                dims,
                order,
                complex: false,
                buf,
            }));
        }

        // a zero-copy view into the input (C++ bjdata_read.cpp's typed_array:
        // only when the bytes need no reversing and the owner keeps them alive)
        if (self.o.zero_copy || self.zip) && !self.swap && self.o.input_owner.is_some() {
            let owner = self.o.input_owner.clone().expect("checked above");
            let buf = if bytes == 0 {
                Buffer::Owned(Vec::new())
            } else {
                let off = self.p.as_ptr() as usize - owner.bytes().as_ptr() as usize + self.at;
                Buffer::view(owner, off, bytes)
            };

            self.at += bytes;
            return Ok(Value::nd(NdArray {
                dtype: dt,
                // as C++: no dimensions at all is one element of one
                dims: if dims.is_empty() { vec![1] } else { dims },
                order,
                complex: false,
                buf,
            }));
        }

        // Copy the payload into a fresh buffer, filled straight from the
        // input: zero-filling it first and then copying over it
        // (NdArray::make) was a full extra pass over a large array. No
        // dimensions at all is one element of one, as the view branch above
        // takes it.
        // A large payload is copied on jdai's threads into huge pages (see
        // Buffer::copy_of).
        let mut buf = Buffer::copy_of(&self.p[self.at..self.at + bytes]);

        if self.swap && es > 1 {
            let b = buf.as_mut_slice();
            for k in 0..total as usize {
                let e = &mut b[k * es..k * es + es];
                e.reverse();
            }
        }

        self.at += bytes;
        let a = NdArray::from_buffer(
            dt,
            if dims.is_empty() { vec![1] } else { dims },
            order,
            false,
            buf,
        )?;
        Ok(Value::nd(a))
    }

    /// The opening of an array, after its `[`.
    pub(crate) fn array_head(&mut self) -> Result<Head> {
        if self.peek()? == b'$' {
            self.at += 1;
            let t = self.next()?;

            if t == b'{' && !self.big {
                self.at -= 1;
                return Ok(Head::Soa);
            }

            if self.next()? != b'#' {
                return Err(self.bad("a typed array without a count"));
            }

            let (dims, order) = self.dims_after_hash()?;

            if fixed_size(t) != 0 {
                return Ok(Head::Fixed(t, dims, order));
            }

            if !self.big {
                return Err(self.bad(&format!("'{}' is not allowed as an array type", t as char)));
            }

            // UBJSON: any type, each element without its marker
            let k = self.product(&dims)?;

            // (Z, T, F and N have no data to bound their count)
            if k > MAX_EMPTY_ROWS && k > (self.p.len() - self.at) as u64 {
                return Err(self.bad("a count of zero-length elements that is too large"));
            }

            return Ok(Head::Items(Some(k), t));
        }

        if self.peek()? == b'#' {
            self.at += 1;
            return Ok(Head::Items(Some(self.count()?), 0));
        }

        Ok(Head::Items(None, 0))
    }

    fn array(&mut self) -> Result<Value> {
        let mut items = Vec::new();

        let (count, t) = match self.array_head()? {
            Head::Soa => return self.soa(false),
            Head::Fixed(t, dims, order) => return self.typed_array(t, dims, order),
            Head::Items(count, t) => (count, t),
        };

        if let Some(k) = count {
            if !matches!(t, b'Z' | b'T' | b'F' | b'N') && k > (self.p.len() - self.at) as u64 {
                return Err(self.short("a count larger than the data"));
            }

            for i in 0..k {
                items.push(if t != 0 {
                    self.value_of(t)?
                } else {
                    self.located(|b| mmap_item(b, i), 0)?
                });
            }

            return Ok(Value::list(items));
        }

        loop {
            if self.table.is_some() {
                // C++: look ahead over the no-ops to see whether the array
                // ends, but do not consume them — the value that follows counts
                // them as its `before` (located skips them)
                let mut q = self.at;
                while q < self.p.len() && self.p[q] == b'N' {
                    q += 1;
                }
                if q < self.p.len() && self.p[q] == b']' {
                    self.at = q;
                }
            } else {
                self.skip_noop();
            }

            if self.peek()? == b']' {
                self.at += 1;
                break;
            }

            let i = items.len() as u64;
            items.push(self.located(|b| mmap_item(b, i), 0)?);
        }

        Ok(Value::list(items))
    }

    /// The opening of an object, after its `{`.
    pub(crate) fn object_head(&mut self) -> Result<Head> {
        let mut t = 0u8;

        if self.peek()? == b'$' {
            self.at += 1;
            t = self.next()?;

            if t == b'{' && !self.big {
                self.at -= 1;
                return Ok(Head::Soa);
            }

            if fixed_size(t) == 0 && !self.big {
                return Err(self.bad(&format!("'{}' is not allowed as an object type", t as char)));
            }

            if self.peek()? != b'#' {
                return Err(self.bad("a typed object without a count"));
            }
        }

        if self.peek()? == b'#' {
            self.at += 1;
            return Ok(Head::Items(Some(self.count()?), t));
        }

        Ok(Head::Items(None, 0))
    }

    fn object(&mut self) -> Result<Value> {
        let mut m = Vec::new();

        let (count, t) = match self.object_head()? {
            Head::Items(count, t) => (count, t),
            _ => return self.soa(true),
        };

        if let Some(k) = count {
            if k > (self.p.len() - self.at) as u64 {
                return Err(self.short("a count larger than the data"));
            }

            for _ in 0..k {
                let key = self.member_key(t)?;
                // the locator path is text: a member name that is not UTF-8 has
                // no text path, so it is read inline (a locator cannot match it)
                let v = match std::str::from_utf8(key.as_bytes()) {
                    Ok(ks) => self.located(|b| mmap_member(b, ks), t)?,
                    Err(_) => {
                        if t != 0 {
                            self.value_of(t)?
                        } else {
                            self.value()?
                        }
                    }
                };
                m.push((key, v));
            }

            return Ok(self.object_of(m));
        }

        loop {
            self.skip_noop();

            if self.peek()? == b'}' {
                self.at += 1;
                break;
            }

            let key = self.member_key(0)?;
            let v = match std::str::from_utf8(key.as_bytes()) {
                Ok(ks) => self.located(|b| mmap_member(b, ks), 0)?,
                Err(_) => self.value()?,
            };
            m.push((key, v));
        }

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

    // ---- structure-of-arrays ----

    /// One type-spec of a schema, after its name.
    fn type_spec(&mut self, f: &mut Field) -> Result<()> {
        let m = self.next()?;
        let fs = fixed_size(m);
        let dt = DType::from_marker(m as char);

        if fs != 0 && dt.is_some_and(|d| d != DType::Bool) {
            f.kind = b'f';
            f.dt = dt.expect("a marker that maps to an element type");
            f.width = fs;
        } else if m == b'T' {
            f.kind = b'T';
            f.width = 1;
        } else if m == b'Z' {
            f.kind = b'Z';
            f.width = 0;
        } else if m == b'S' || m == b'H' {
            f.kind = m;
            f.width = self.count()? as usize;
        } else if m == b'{' {
            self.at -= 1;
            f.kind = b'{';
            f.sub = self.schema()?;

            for s in &f.sub {
                f.width = f.width.saturating_add(s.width);
            }
        } else if m == b'[' {
            if self.peek()? == b'$' {
                self.at += 1;
                let t = self.next()?;

                if t == b'S' || t == b'H' {
                    if self.next()? != b'#' {
                        return Err(self.bad("a dictionary without a count"));
                    }

                    let k = self.count()?;

                    if k > (self.p.len() - self.at) as u64 {
                        return Err(self.short("a dictionary larger than the data"));
                    }

                    f.kind = b'd';

                    for _ in 0..k {
                        let s = self.text_bytes()?;
                        f.dict.push(if t == b'S' {
                            Value::string_bytes(s)
                        } else {
                            Value::bignum(s)
                        });
                    }

                    f.width = dict_width(f.dict.len());
                } else if int_width(t).is_some() && self.next()? == b']' {
                    f.kind = b'O';
                    // the slot is assigned once the schema is complete
                    f.width = fixed_size(t);
                } else {
                    return Err(self.bad("a malformed offset-table field"));
                }
            } else {
                f.kind = b'[';

                while self.peek()? != b']' {
                    let mut e = Field::new("");
                    self.type_spec(&mut e)?;
                    f.width = f.width.saturating_add(e.width);
                    f.sub.push(e);
                }

                self.at += 1;

                if f.sub.is_empty() {
                    return Err(self.bad("an empty array field"));
                }
            }
        } else {
            self.at -= 1;
            return Err(self.bad(&format!("'{}' is not allowed in a schema", m as char)));
        }

        Ok(())
    }

    /// A schema, nested schemas counting toward the depth limit as the values
    /// do (a schema nested without bound would otherwise exhaust the stack).
    fn schema(&mut self) -> Result<Vec<Field>> {
        self.depth += 1;

        if self.depth > self.o.max_depth {
            return Err(self.bad("the schema is nested too deeply"));
        }

        let r = crate::stack::guard_deep(self.depth, || self.schema_here());
        self.depth -= 1;
        r
    }

    fn schema_here(&mut self) -> Result<Vec<Field>> {
        if self.next()? != b'{' {
            return Err(self.bad("a structure-of-arrays without a schema"));
        }

        let mut fs = Vec::new();

        while self.peek()? != b'}' {
            let mut f = Field::new(self.text_bytes()?);
            self.type_spec(&mut f)?;
            fs.push(f);
        }

        self.at += 1;

        if fs.is_empty() {
            return Err(self.bad("an empty schema"));
        }

        Ok(fs)
    }

    /// The paths of the 'O' fields of a schema, depth first in field order; each
    /// path is a chain of indices from the schema root.
    fn collect_offsets(fs: &[Field], out: &mut Vec<Vec<usize>>, prefix: &[usize]) {
        for (k, f) in fs.iter().enumerate() {
            let mut here = prefix.to_vec();
            here.push(k);

            if f.kind == b'O' {
                out.push(here);
            } else if f.kind == b'{' || f.kind == b'[' {
                crate::stack::guard(|| Reader::collect_offsets(&f.sub, out, &here));
            }
        }
    }

    /// The value of field `f` for the record whose field bytes start at `q`.
    fn field_value(&self, f: &Field, q: usize, tables: &[TextTable], count: u64) -> Result<Value> {
        match f.kind {
            b'f' => Ok(self.number_at(f.dt.marker() as u8, q)),
            b'T' => Ok(Value::Bool(self.p[q] == b'T')),
            b'Z' => Ok(Value::Null),
            b'S' | b'H' => {
                // the text runs to its first NUL, or to the end of the field
                let end = self.p[q..q + f.width]
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(f.width);
                let s = string_at(self.p, q, end);
                Ok(if f.kind == b'S' {
                    Value::string_bytes(s)
                } else {
                    Value::bignum(s)
                })
            }
            b'd' => {
                let k = self.word(q, f.width);

                if k as usize >= f.dict.len() {
                    return Err(Error::bad("bjdata: a dictionary index out of range"));
                }

                // shares the text
                Ok(f.dict[k as usize].clone())
            }
            b'O' => {
                let k = self.word(q, f.width);
                let tt = &tables[f.oslot];

                if k >= count {
                    return Err(Error::bad("bjdata: a string index out of range"));
                }

                let a = tt.off[k as usize] as usize;
                let b = tt.off[k as usize + 1] as usize;
                Ok(Value::string_bytes(string_at(self.p, tt.text + a, b - a)))
            }
            _ => Ok(Value::Null),
        }
    }

    /// An array field of one element type throughout, in a rectangular shape:
    /// its leaf elements — as paths from `f` to the leaf, row-major — and its
    /// dims; `None` for a ragged or mixed-type one.
    fn uniform(f: &Field) -> Option<Uniform> {
        let mut shape = vec![f.sub.len() as u64];
        let mut leaves: Vec<Vec<usize>> = Vec::new();
        let mut dt = DType::Double;
        let mut bools = false;
        let mut inner: Vec<u64> = Vec::new();

        for (k, s) in f.sub.iter().enumerate() {
            let sh: Vec<u64>;

            if s.kind == b'[' {
                let (sd, sb, sdims, slv) = crate::stack::guard(|| Reader::uniform(s))?;

                if k == 0 {
                    dt = sd;
                    bools = sb;
                } else if sb != bools || (!sb && sd != dt) {
                    return None;
                }

                sh = sdims.clone();
                leaves.extend(slv.into_iter().map(|v| {
                    let mut p = vec![k];
                    p.extend(v);
                    p
                }));
            } else if (s.kind == b'f' && s.dt != DType::Char) || s.kind == b'T' {
                if k == 0 {
                    dt = s.dt;
                    bools = s.kind == b'T';
                } else if (s.kind == b'T') != bools || (!bools && s.dt != dt) {
                    return None;
                }

                // a scalar element adds no extent of its own
                sh = Vec::new();
                leaves.push(vec![k]);
            } else {
                return None;
            }

            if k == 0 {
                inner = sh.clone();
            } else if sh != inner {
                return None;
            }
        }

        if bools {
            dt = DType::Bool;
        }

        shape.extend(inner);
        Some((dt, bools, shape, leaves))
    }

    /// Field `f` of record `e`, at schema path `path`: a leaf from its column; a
    /// nested object or array from the columns of its members or elements (the
    /// spec: every leaf is a column of its own).
    fn record_value(
        &self,
        fs: &[Field],
        path: &[usize],
        e: u64,
        tables: &[TextTable],
        count: u64,
    ) -> Result<Value> {
        let f = field_at(fs, path);

        if f.kind == b'{' {
            let mut m = Vec::with_capacity(f.sub.len());

            for (k, s) in f.sub.iter().enumerate() {
                let mut sub = path.to_vec();
                sub.push(k);
                let v = crate::stack::guard(|| self.record_value(fs, &sub, e, tables, count))?;
                m.push((s.name.clone(), v));
            }

            return Ok(Value::map(m));
        }

        if f.kind != b'[' {
            return self.field_value(f, f.col + e as usize * f.stride, tables, count);
        }

        // one numeric type in a rectangular shape: a typed (N-D) array; otherwise
        // a list
        if let Some((dt, bools, shape, leaves)) = Reader::uniform(f) {
            let es = dt.size();
            let mut a = NdArray::make(dt, &shape, Order::RowMajor, false)?;

            for (j, lp) in leaves.iter().enumerate() {
                let mut leaf = path.to_vec();
                leaf.extend(lp.iter().copied());
                let lf = field_at(fs, &leaf);
                let q = lf.col + e as usize * lf.stride;

                if bools {
                    a.bytes_mut()[j] = u8::from(self.p[q] == b'T');
                } else {
                    let d = &mut a.bytes_mut()[j * es..j * es + es];
                    d.copy_from_slice(&self.p[q..q + es]);
                }
            }

            if self.swap && !bools && es > 1 {
                for k in 0..leaves.len() {
                    let e = &mut a.bytes_mut()[k * es..k * es + es];
                    e.reverse();
                }
            }

            return Ok(Value::nd(a));
        }

        let mut items = Vec::with_capacity(f.sub.len());

        for k in 0..f.sub.len() {
            let mut sub = path.to_vec();
            sub.push(k);
            items.push(crate::stack::guard(|| {
                self.record_value(fs, &sub, e, tables, count)
            })?);
        }

        Ok(Value::list(items))
    }

    /// Where each field's bytes lie: interleaved records (`rec` bytes apart) or
    /// columns, one per leaf — a member of a nested object, an element of an array
    /// field — in schema order. `inrec` and `colstart` run across the calls, as
    /// C++ passes them by reference.
    fn place(
        fs: &mut [Field],
        base: usize,
        rec: usize,
        columnar: bool,
        count: u64,
        inrec: &mut usize,
        colstart: &mut usize,
    ) {
        for f in fs.iter_mut() {
            if f.kind == b'{' || f.kind == b'[' {
                crate::stack::guard(|| {
                    Reader::place(&mut f.sub, base, rec, columnar, count, inrec, colstart)
                });
            } else if columnar {
                f.col = base + *colstart;
                f.stride = f.width;
                *colstart += count as usize * f.width;
            } else {
                f.col = base + *inrec;
                f.stride = rec;
                *inrec += f.width;
            }
        }
    }

    /// A column (`soa_columns`): the field's values for all records.
    fn field_column(
        &self,
        fs: &[Field],
        path: &[usize],
        count: u64,
        dims: &[u64],
        order: Order,
        tables: &[TextTable],
    ) -> Result<Value> {
        let f = field_at(fs, path);

        if f.kind == b'{' {
            let mut m = Vec::with_capacity(f.sub.len());

            for (k, s) in f.sub.iter().enumerate() {
                let mut sub = path.to_vec();
                sub.push(k);
                let v = crate::stack::guard(|| {
                    self.field_column(fs, &sub, count, dims, order, tables)
                })?;
                m.push((s.name.clone(), v));
            }

            return Ok(Value::map(m));
        }

        // a number or bool leaf: one value per record; a uniform array field:
        // dims + its shape, one leaf column per element
        let scalar = (f.kind == b'f' && f.dt != DType::Char) || f.kind == b'T';
        let uniform = if scalar {
            let dt = if f.kind == b'T' { DType::Bool } else { f.dt };
            Some((dt, f.kind == b'T', Vec::new(), vec![Vec::new()]))
        } else if f.kind == b'[' {
            // only an array field can be uniform; a text, dictionary or offset
            // field falls through to one value per record
            Reader::uniform(f)
        } else {
            None
        };

        if let Some((dt, bools, shape, leaves)) = uniform {
            let mut cd = dims.to_vec();
            cd.extend(shape.iter().copied());
            let mut a = NdArray::make(dt, &cd, order, false)?;
            let es = dt.size();
            let l = leaves.len();

            for (j, leaf) in leaves.iter().enumerate() {
                // where element j (row-major within the field) of record e goes
                let mut first = j as u64;
                let mut step = l as u64;

                if order == Order::ColMajor {
                    // column-major dims + shape: record e varies fastest
                    let mut c = 0u64;
                    let mut s = 1u64;
                    let mut rest = j as u64;
                    let mut idx = vec![0u64; shape.len()];

                    for k in (0..shape.len()).rev() {
                        idx[k] = rest % shape[k];
                        rest /= shape[k];
                    }

                    for k in 0..shape.len() {
                        c += idx[k] * s;
                        s *= shape[k];
                    }

                    first = c * count;
                    step = 1;
                }

                let mut lp = path.to_vec();
                lp.extend(leaf.iter().copied());
                let lf = field_at(fs, &lp);

                if lf.stride == es && step == 1 && !bools {
                    let d = first as usize * es;
                    let n = count as usize * es;
                    a.bytes_mut()[d..d + n].copy_from_slice(&self.p[lf.col..lf.col + n]);
                    continue;
                }

                for e in 0..count {
                    let q = lf.col + e as usize * lf.stride;
                    let d = (first + e * step) as usize * es;

                    if bools {
                        a.bytes_mut()[d] = u8::from(self.p[q] == b'T');
                    } else {
                        let t = &mut a.bytes_mut()[d..d + es];
                        t.copy_from_slice(&self.p[q..q + es]);
                    }
                }
            }

            if self.swap && !bools && es > 1 {
                for k in 0..a.numel() {
                    let e = &mut a.bytes_mut()[k * es..k * es + es];
                    e.reverse();
                }
            }

            return Ok(Value::nd(a));
        }

        let mut items = Vec::with_capacity(count as usize);

        for e in 0..count {
            items.push(self.record_value(fs, path, e, tables, count)?);
        }

        Ok(Value::list(items))
    }

    /// Records as nested arrays for N-D counts: row-major nesting of the flat
    /// list (a column-major count reorders it first).
    fn nest(flat: Vec<Value>, dims: &[u64], order: Order) -> Value {
        if dims.len() <= 1 {
            return Value::list(flat);
        }

        let mut rm = flat;

        if order == Order::ColMajor {
            // the element with multi-index (i0..ik) is at the column-major
            // offset; build the row-major list
            let n = rm.len();
            let nd = dims.len();
            let mut idx = vec![0u64; nd];
            let mut out = vec![Value::Null; n];

            for slot in out.iter_mut() {
                let mut c = 0u64;
                let mut s = 1u64;

                for k in 0..nd {
                    c += idx[k] * s;
                    s *= dims[k];
                }

                *slot = rm[c as usize].clone();

                for k in (0..nd).rev() {
                    idx[k] += 1;

                    if idx[k] < dims[k] {
                        break;
                    }

                    idx[k] = 0;
                }
            }

            rm = out;
        }

        // group the innermost dimension first
        let mut level = rm;

        for k in (1..dims.len()).rev() {
            let g = dims[k] as usize;
            let mut up = Vec::new();

            if g != 0 {
                let mut s = 0;

                while s + g <= level.len() {
                    up.push(Value::list(level[s..s + g].to_vec()));
                    s += g;
                }
            } else {
                // a zero extent: the outer dimensions hold empty lists
                let mut outer = 1u64;

                for &d in dims.iter().take(k) {
                    outer *= d;
                }

                up = vec![Value::list(Vec::new()); outer as usize];
            }

            level = up;
        }

        Value::list(level)
    }

    /// The schema and count of structure-of-arrays records: `columnar` is `{$`
    /// (columns) rather than `[$` (interleaved).
    pub(crate) fn soa_head(&mut self, columnar: bool) -> Result<Soa> {
        let fs = self.schema()?;

        if self.next()? != b'#' {
            return Err(self.bad("a structure-of-arrays without a count"));
        }

        let (dims, order) = self.dims_after_hash()?;
        let count = self.product(&dims)?;
        let rec = fs.iter().fold(0usize, |n, f| n.saturating_add(f.width));

        // a record of no bytes leaves the count unbounded by the data (the spec's
        // schema rule 8)
        if rec == 0 {
            return Err(self.bad("a structure-of-arrays schema whose records take no bytes"));
        }

        if rec as u64 > MAX_ELEMENTS {
            return Err(self.bad("a structure-of-arrays record that is too large"));
        }

        let mut slots = Vec::new();
        Reader::collect_offsets(&fs, &mut slots, &[]);
        Ok(Soa {
            fs,
            dims,
            order,
            count,
            rec,
            columnar,
            slots,
            tables: Vec::new(),
        })
    }

    /// Move past the records' payload.
    fn soa_payload(&mut self, s: &Soa) -> Result<()> {
        if s.count > (self.p.len() - self.at) as u64 / s.rec as u64 {
            return Err(self.truncated());
        }

        self.at += s.count as usize * s.rec;
        Ok(())
    }

    /// Move past one offset table of `count + 1` words of `w` bytes; the length
    /// of the text after it.
    fn soa_table(&mut self, count: u64, w: usize) -> Result<u64> {
        if count + 1 > (self.p.len() - self.at) as u64 / w as u64 {
            return Err(self.truncated());
        }

        self.at += (count as usize + 1) * w;
        Ok(self.word(self.at - w, w))
    }

    /// Move past the records and the tables after them, reading none of it.
    pub(crate) fn soa_skip(&mut self, s: &Soa) -> Result<()> {
        self.soa_payload(s)?;

        for slot in &s.slots {
            let total = self.soa_table(s.count, field_at(&s.fs, slot).width)?;
            self.need(total)?;
            self.at += total as usize;
        }

        Ok(())
    }

    /// Read what follows the schema and count: the records can then be had with
    /// [`soa_record`](Self::soa_record).
    pub(crate) fn soa_body(&mut self, s: &mut Soa) -> Result<()> {
        let base = self.at;
        self.soa_payload(s)?;
        let count = s.count;

        // offset tables and text buffers follow the payload, in field order
        for (k, slot) in s.slots.iter().enumerate() {
            let f = field_at_mut(&mut s.fs, slot);
            let w = f.width;
            f.oslot = k;
            let at = self.at;
            let total = self.soa_table(count, w)?;
            let mut off = vec![0u64; count as usize + 1];

            for (k, slot) in off.iter_mut().enumerate() {
                *slot = self.word(at + k * w, w);
            }

            if off.windows(2).any(|o| o[0] > o[1]) {
                return Err(self.bad("a decreasing string offset"));
            }

            self.need(total)?;
            let text = self.at;
            self.at += total as usize;
            s.tables.push(TextTable { off, text });
        }

        s.place(base);
        Ok(())
    }

    /// Record `e`, as an object.
    pub(crate) fn soa_record(&self, s: &Soa, e: u64) -> Result<Value> {
        let mut m = Vec::with_capacity(s.fs.len());

        for (k, f) in s.fs.iter().enumerate() {
            let v = self.record_value(&s.fs, &[k], e, &s.tables, s.count)?;
            m.push((f.name.clone(), v));
        }

        Ok(Value::map(m))
    }

    /// Structure-of-arrays records, read from their schema on.
    fn soa_read(&mut self, columnar: bool) -> Result<Soa> {
        let mut s = self.soa_head(columnar)?;

        // no bytes stand for the rows of `[N, 0]` records, so the data do not
        // bound N, and a few bytes could ask for any amount of memory
        if s.count == 0 {
            let rows = s.dims.iter().take_while(|&&d| d != 0).product::<u64>();
            if rows > MAX_EMPTY_ROWS {
                return Err(self.bad("too many empty rows of records"));
            }
        }

        self.soa_body(&mut s)?;
        Ok(s)
    }

    /// Structure-of-arrays records, from their schema on.
    fn soa(&mut self, columnar: bool) -> Result<Value> {
        let s = self.soa_read(columnar)?;
        self.soa_value(&s)
    }

    /// Records that were read, as a value.
    fn soa_value(&self, s: &Soa) -> Result<Value> {
        let columnar = s.columnar;

        if self.o.soa_columns {
            let (fs, dims, order, count) = (&s.fs, &s.dims, s.order, s.count);
            let mut m = Vec::new();

            if self.o.soa_marker {
                let mut d =
                    NdArray::make(DType::UInt64, &[dims.len() as u64], Order::RowMajor, false)?;

                for (k, &dim) in dims.iter().enumerate() {
                    d.bytes_mut()[k * 8..k * 8 + 8].copy_from_slice(&dim.to_ne_bytes());
                }

                let mut tag = Value::object();
                tag.set("dims", Value::nd(d));
                tag.set("order", Value::Bool(order == Order::ColMajor));
                tag.set("soa_row", Value::Bool(!columnar));
                m.push((Key::from("\x01SoA"), tag));
            }

            for (k, f) in fs.iter().enumerate() {
                let v = self.field_column(fs, &[k], count, dims, order, &s.tables)?;
                m.push((f.name.clone(), v));
            }

            return Ok(Value::map(m));
        }

        let mut records = Vec::with_capacity(s.count as usize);

        for e in 0..s.count {
            records.push(self.soa_record(s, e)?);
        }

        Ok(Reader::nest(records, &s.dims, s.order))
    }
}

/// The reader's values as events (C++ `BjReader::emit`).
impl Reader<'_> {
    /// The value at the position, given to `b`.
    fn emit<B: Builder + ?Sized>(&mut self, b: &mut B) -> Result<()> {
        self.skip_noop();
        self.depth += 1;

        if self.depth > self.o.max_depth {
            return Err(self.bad("the data are nested too deeply"));
        }

        let m = self.next()?;
        crate::stack::guard_deep(self.depth, || self.emit_of(m, b))?;
        self.depth -= 1;
        Ok(())
    }

    /// A number of the fixed-size marker `m` at `q` (no bounds check).
    #[inline]
    fn number_to<B: Builder + ?Sized>(&self, m: u8, q: usize, b: &mut B) -> Result<()> {
        match m {
            b'i' => b.integer(i64::from(self.p[q] as i8), DType::Int8),
            b'U' => b.uinteger(u64::from(self.p[q]), DType::UInt8),
            b'B' => b.uinteger(u64::from(self.p[q]), DType::Byte),
            b'C' => b.string(&self.p[q..q + 1]),
            b'I' => b.integer(i64::from(self.word(q, 2) as u16 as i16), DType::Int16),
            b'u' => b.uinteger(self.word(q, 2), DType::UInt16),
            b'l' => b.integer(i64::from(self.word(q, 4) as u32 as i32), DType::Int32),
            b'm' => b.uinteger(self.word(q, 4), DType::UInt32),
            b'L' => b.integer(self.word(q, 8) as i64, DType::Int64),
            b'M' => b.uinteger(self.word(q, 8), DType::UInt64),
            b'h' => b.real(f64::from(half_to_f32(self.word(q, 2) as u16)), DType::Half),
            b'd' => b.real(
                f64::from(f32::from_bits(self.word(q, 4) as u32)),
                DType::Single,
            ),
            b'D' => b.real(f64::from_bits(self.word(q, 8)), DType::Double),
            _ => b.null(),
        }
    }

    /// A value whose marker `m` was just read, given to `b`.
    fn emit_of<B: Builder + ?Sized>(&mut self, m: u8, b: &mut B) -> Result<()> {
        let fs = fixed_size(m);

        if fs != 0 {
            self.need(fs as u64)?;
            let q = self.at;
            self.at += fs;
            return self.number_to(m, q, b);
        }

        match m {
            b'Z' => b.null(),
            b'T' => b.boolean(true),
            b'F' => b.boolean(false),
            b'S' | b'H' => {
                let (q, end) = self.text_range()?;

                if m == b'S' {
                    b.string(&self.p[q..end])
                } else {
                    b.bignum(&self.p[q..end])
                }
            }
            b'[' => self.emit_array(b),
            b'{' => self.emit_object(b),
            // extensions (and the error for an unknown marker)
            _ => {
                let v = self.value_of(m)?;
                b.value(v)
            }
        }
    }

    /// Where a length-prefixed run of bytes lies; the position moves past it.
    fn text_range(&mut self) -> Result<(usize, usize)> {
        let len = self.count()?;
        self.need(len)?;
        let q = self.at;
        self.at += len as usize;
        Ok((q, self.at))
    }

    fn emit_array<B: Builder + ?Sized>(&mut self, b: &mut B) -> Result<()> {
        let (count, t) = match self.array_head()? {
            Head::Soa => return self.emit_soa(false, b),
            Head::Fixed(t, dims, order) => {
                return match self.typed_array(t, dims, order)? {
                    Value::Nd(a) => b.ndarray(Arc::unwrap_or_clone(a)),
                    v => b.value(v),
                };
            }
            Head::Items(count, t) => (count, t),
        };

        let Some(k) = count else {
            b.begin_array(0)?;

            loop {
                self.skip_noop();

                if self.peek()? == b']' {
                    self.at += 1;
                    return b.end_array();
                }

                self.emit(b)?;
            }
        };

        if !matches!(t, b'Z' | b'T' | b'F' | b'N') && k > (self.p.len() - self.at) as u64 {
            return Err(self.short("a count larger than the data"));
        }

        b.begin_array(k as usize)?;

        for _ in 0..k {
            if t != 0 {
                self.emit_of(t, b)?;
            } else {
                self.emit(b)?;
            }
        }

        b.end_array()
    }

    /// A member's name, given to `b`; `typed` as for `member_key`.
    fn key_to<B: Builder + ?Sized>(&mut self, typed: u8, b: &mut B) -> Result<()> {
        self.skip_noop();
        let (q, end) = self.text_range()?;
        let name = &self.p[q..end];
        self.zip = self.o.input_owner.is_some()
            && name.last() == Some(&b'_')
            && crate::mmap::payload_key_bytes(name);
        b.key(name)?;

        if typed == 0 {
            self.value_after_key()?;
        }

        Ok(())
    }

    fn emit_object<B: Builder + ?Sized>(&mut self, b: &mut B) -> Result<()> {
        let (count, t) = match self.object_head()? {
            Head::Items(count, t) => (count, t),
            _ => return self.emit_soa(true, b),
        };

        let Some(k) = count else {
            b.begin_object(0)?;

            loop {
                self.skip_noop();

                if self.peek()? == b'}' {
                    self.at += 1;
                    return b.end_object();
                }

                self.key_to(0, b)?;
                self.emit(b)?;
            }
        };

        if k > (self.p.len() - self.at) as u64 {
            return Err(self.short("a count larger than the data"));
        }

        b.begin_object(k as usize)?;

        for _ in 0..k {
            self.key_to(t, b)?;

            if t != 0 {
                self.emit_of(t, b)?;
            } else {
                self.emit(b)?;
            }
        }

        b.end_object()
    }

    /// Structure-of-arrays records: a list's events with no value in between,
    /// or the whole as a value (columns, N-D records, and records whose names
    /// may make them JData annotations).
    fn emit_soa<B: Builder + ?Sized>(&mut self, columnar: bool, b: &mut B) -> Result<()> {
        let s = self.soa_read(columnar)?;

        if self.o.soa_columns || s.dims.len() != 1 || annotated(&s.fs) {
            return b.value(self.soa_value(&s)?);
        }

        b.begin_array(s.count as usize)?;

        for e in 0..s.count {
            b.begin_object(s.fs.len())?;

            for (k, f) in s.fs.iter().enumerate() {
                b.key(f.name.as_bytes())?;
                self.field_to(&s, f, k, e, b)?;
            }

            b.end_object()?;
        }

        b.end_array()
    }

    /// Field `k`, `f`, of record `e`.
    #[inline]
    fn field_to<B: Builder + ?Sized>(
        &self,
        s: &Soa,
        f: &Field,
        k: usize,
        e: u64,
        b: &mut B,
    ) -> Result<()> {
        let q = f.col + e as usize * f.stride;

        match f.kind {
            b'f' => self.number_to(f.dt.marker() as u8, q, b),
            b'T' => b.boolean(self.p[q] == b'T'),
            b'O' => {
                let i = self.word(q, f.width);

                if i >= s.count {
                    return Err(Error::bad("bjdata: a string index out of range"));
                }

                let t = &s.tables[f.oslot];
                let (from, to) = (t.off[i as usize], t.off[i as usize + 1]);
                b.string(&self.p[t.text + from as usize..t.text + to as usize])
            }
            b'd' => match f.dict.get(self.word(q, f.width) as usize) {
                Some(Value::String(t)) => b.shared_string(t),
                Some(v) => crate::builder::emit(v, b),
                None => Err(Error::bad("bjdata: a dictionary index out of range")),
            },
            _ => {
                let v = self.record_value(&s.fs, &[k], e, &s.tables, s.count)?;
                crate::builder::emit(&v, b)
            }
        }
    }
}

/// Whether a record of these fields, or one inside it, has a member name that
/// makes a JData annotation.
fn annotated(fs: &[Field]) -> bool {
    fs.iter().any(|f| {
        crate::builder::jdata_keyword(f.name.as_bytes())
            || f.name.as_bytes().ends_with(b"_DataInfo_")
            || (!f.sub.is_empty() && crate::stack::guard(|| annotated(&f.sub)))
    })
}

/// Read a whole buffer into a builder: each root, in turn, at the top level
/// (C++ `parse_bjdata(p, n, b, o)`; `last_duplicate` does not apply).
///
/// With [`input_owner`](ReadOptions::input_owner) the arrays of JData payloads
/// (`_ArrayZipData_` and its like) are views of the input, for
/// [`DecodingBuilder`](crate::builder::DecodingBuilder) to decode in place;
/// with [`zero_copy`](ReadOptions::zero_copy) all typed arrays are.
///
/// # Errors
///
/// As [`parse`], and when the builder rejects an event.
pub fn parse_to<B: Builder + ?Sized>(p: &[u8], b: &mut B, o: &ReadOptions) -> Result<()> {
    let mut r = Reader::new(p, 0, o);
    r.skip_noop();

    if r.at >= p.len() {
        return Err(Error::bad("bjdata: no data"));
    }

    while r.at < p.len() {
        r.emit(b)?;
        r.skip_noop();
    }

    Ok(())
}

/// The field at a path of schema indices.
fn field_at<'a>(fs: &'a [Field], path: &[usize]) -> &'a Field {
    let mut f = &fs[path[0]];

    for &k in &path[1..] {
        f = &f.sub[k];
    }

    f
}

/// The field at a path of schema indices, mutably.
fn field_at_mut<'a>(fs: &'a mut [Field], path: &[usize]) -> &'a mut Field {
    let mut f = &mut fs[path[0]];

    for &k in &path[1..] {
        f = &mut f.sub[k];
    }

    f
}

/// `len` bytes at `q`, as they are: a BJData/UBJSON string holds raw bytes,
/// which need not be UTF-8 (as C++'s std::string keeps them), so the round trip
/// is exact.
fn string_at(p: &[u8], q: usize, len: usize) -> Vec<u8> {
    p[q..q + len].to_vec()
}

/// Read one value at the start of `p`, returning it and the position after it.
///
/// # Errors
///
/// [`Error::Malformed`] with the byte offset when the bytes are not a document.
pub fn parse_at(p: &[u8], o: &ReadOptions) -> Result<(Value, usize)> {
    let mut r = Reader::new(p, 0, o);
    let v = r.value()?;
    Ok((v, r.at))
}

/// Read a whole buffer: one value, or a list of them when it holds several
/// documents (concatenated, as jsonlab writes multiple roots); trailing no-op
/// bytes are ignored.
///
/// # Errors
///
/// [`Error::Malformed`] with the byte offset when the bytes are not documents.
pub fn parse(p: &[u8], o: &ReadOptions) -> Result<Value> {
    Ok(parse_roots(Reader::new(p, 0, o))?.0)
}

/// [`parse`] without copying the large compressed payloads (`_ArrayZipData_`):
/// each is a view of `mark`, which holds no bytes, at the payload's offset in
/// `p`. Only [`InPlace`](crate::jdata::InPlace) can read them, so the caller
/// decodes or copies every one before the value goes anywhere else. Also tells
/// whether there is more than one root.
pub(crate) fn parse_in_place(
    p: &[u8],
    o: &ReadOptions,
    mark: &Arc<Owner>,
) -> Result<(Value, bool)> {
    parse_roots(Reader {
        mark: Some(mark),
        ..Reader::new(p, 0, o)
    })
}

/// Every root the reader has, a list of them when there are several (the flag).
fn parse_roots(mut r: Reader<'_>) -> Result<(Value, bool)> {
    let mut docs = Vec::new();

    loop {
        r.skip_noop();

        if r.at >= r.p.len() {
            break;
        }

        docs.push(r.value()?);
    }

    if docs.is_empty() {
        return Err(Error::bad("bjdata: no data"));
    }

    Ok(if docs.len() == 1 {
        (docs.pop().expect("one document"), false)
    } else {
        (Value::list(docs), true)
    })
}

/// Read a whole buffer as [`parse`], recording a locator for every root,
/// member and untyped-array item into `table` (the C++ `scan_mmap`'s BJData
/// path). The values themselves are the same the plain parse returns; the
/// caller that only wants the table drops them.
///
/// # Errors
///
/// [`Error::Malformed`] with the byte position when the bytes are not documents.
pub fn parse_scanned(p: &[u8], o: &ReadOptions, table: &mut MmapTable) -> Result<Value> {
    let mut r = Reader::new_scanned(p, 0, o, table);
    let mut docs = Vec::new();
    let mut docstart = 0usize;

    loop {
        r.skip_noop();

        if r.at >= r.p.len() {
            break;
        }

        // the roots are `$`, `$1`, ...; `before` is the no-op bytes between the
        // previous root's end and this one's start
        r.path = if docs.is_empty() {
            "$".to_string()
        } else {
            format!("${}", docs.len())
        };
        let row = r.loc_open(r.at, (r.at - docstart) as u64);
        docs.push(r.value()?);
        r.loc_close(row, r.at);
        docstart = r.at;
    }

    if docs.is_empty() {
        return Err(Error::bad("bjdata: no data"));
    }

    Ok(if docs.len() == 1 {
        docs.pop().expect("one document")
    } else {
        Value::list(docs)
    })
}

/// Skip one value at the start of `p`, returning the position after it.
///
/// # Errors
///
/// [`Error::Malformed`] with the byte offset when the bytes are not a document.
pub fn skip(p: &[u8], o: &ReadOptions) -> Result<usize> {
    let (_, at) = parse_at(p, o)?;
    Ok(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_schema_nested_without_bound_is_an_error_not_a_stack_overflow() {
        // [${ U1a { U1a { ... }}} #U1, nested far past the depth limit: the
        // schema readers recursed with no limit at all
        let n = 200_000;
        let mut d = b"[$".to_vec();
        for _ in 0..n {
            d.extend_from_slice(b"{U\x01a");
        }
        d.push(b'U');
        d.extend(std::iter::repeat_n(b'}', n));
        d.extend_from_slice(b"#U\x01\x01");
        let e = parse(&d, &ReadOptions::default()).unwrap_err();
        assert!(e.to_string().contains("nested too deeply"), "{e}");
    }

    #[test]
    fn zero_length_elements_are_bounded() {
        // 9 bytes that ask for 67 million values (2 GB)
        let o = ReadOptions {
            ubjson: true,
            ..ReadOptions::default()
        };
        for b in [b"[$F#l\x04\x00\x00\x00", b"[$Z#l\x00\x10\x00\x01"] {
            let e = parse(b, &o).unwrap_err();
            assert!(e.to_string().contains("too large"), "{e}");
        }
        assert_eq!(parse(b"[$T#l\x00\x00\x00\x03", &o).unwrap().size(), 3);
    }

    #[test]
    fn structure_of_arrays_with_nested_fields() {
        let o = ReadOptions::default();
        let rd = |b: &[u8]| parse(b, &o);
        // a field of two uniform uint8 pairs: each record's field is a 2 x 2 array
        let mut b = b"[${U\x01a[[UU][UU]]}#U\x02".to_vec();
        b.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let v = rd(&b).unwrap();
        assert_eq!(v.size(), 2);
        let f = v.at_index(1).unwrap().get("a").unwrap();
        let a = f.as_ndarray().unwrap();
        assert_eq!(
            (a.dims.clone(), a.bytes().to_vec()),
            (vec![2, 2], vec![5, 6, 7, 8])
        );
        // a field of a uint8 and a pair (not uniform): a list per record
        let mut b = b"[${U\x01a[U[UU]]}#U\x02".to_vec();
        b.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        let v = rd(&b).unwrap();
        assert_eq!(v.at_index(0).unwrap().get("a").unwrap().size(), 2);
        // the same tables column-major (an object of columns)
        let mut b = b"{${U\x01a[UU]U\x01bT}#U\x02".to_vec();
        b.extend_from_slice(&[1, 2, 3, 4, b'T', b'F']);
        assert!(rd(&b).is_ok());
        let mut b = b"{${U\x01a[[UU][UU]]}#U\x02".to_vec();
        b.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(rd(&b).is_ok());
        // an N-D count of records
        let mut b = b"[${U\x01aU}#[$U#U\x02\x02\x02".to_vec();
        b.extend_from_slice(&[1, 2, 3, 4]);
        assert!(rd(&b).is_ok());
        // errors: a schema with no fields, no schema, a negative dimension, a typed array of
        // an unknown type, a count larger than the data
        for bad in [
            &b"[${}#U\x01"[..],
            b"[$#U\x01",
            b"[$U#[$i#U\x01\xff",
            b"[$q#U\x02\x01\x02",
            b"[$U#l\x00\x00\x10\x00\x01",
        ] {
            assert!(rd(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn structure_of_arrays_layouts() {
        let o = ReadOptions::default();
        let col = ReadOptions {
            soa_columns: true,
            soa_marker: true,
            ..ReadOptions::default()
        };
        let ub = ReadOptions {
            ubjson: true,
            ..ReadOptions::default()
        };
        // a column-major 2 x 3 count: record (i, j) is stored at i + 2 j
        let mut b = b"[${U\x01aU}#[[U\x02U\x03]]".to_vec();
        b.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        let v = parse(&b, &o).unwrap();
        let row: Vec<f64> = (0..3)
            .map(|j| {
                let r = v.at_index(0).unwrap().at_index(j).unwrap();
                r.get("a").unwrap().as_double().unwrap()
            })
            .collect();
        assert_eq!(row, vec![1.0, 3.0, 5.0]);
        // the same as columns, with a pair per record: a 2 x 3 x 2 column-major array
        let mut b = b"[${U\x01a[UU]}#[[U\x02U\x03]]".to_vec();
        b.extend_from_slice(&(1..=12).collect::<Vec<u8>>());
        let v = parse(&b, &col).unwrap();
        let a = v.get("a").unwrap().as_ndarray().unwrap();
        assert_eq!(a.dims, vec![2, 3, 2]);
        assert_eq!(a.order, Order::ColMajor);
        assert_eq!(a.numel(), 12);
        // a zero extent: the outer dimension holds empty lists
        let v = parse(b"[${U\x01aU}#[U\x02U\x00]", &o).unwrap();
        assert_eq!(v.size(), 2);
        assert_eq!(v.at_index(1).unwrap().size(), 0);
        // more of them than there can be
        assert!(parse(b"[${U\x01aU}#[L\x00\x00\x00\x00\x00\x01\x00\x00U\x00]", &o).is_err());
        // UBJSON has no structure-of-arrays
        assert!(parse(b"[${U\x01aI}#U\x01\x01\x02", &ub).is_err());
        // a schema whose records take no bytes
        assert!(parse(b"[${U\x01aZ}#U\x02", &o).is_err());
    }
}
