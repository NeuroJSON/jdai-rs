// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The BJData (Draft 4) and UBJSON (Draft 12) writer.
//!
//! The output is built as bytes: counts and lengths take the smallest integer
//! type (as jsonlab's `savebj` picks them), one-character ASCII strings are
//! written as `C`, and N-D arrays carry an optimized dimension list (`[[...]]`
//! when column-major). Structure-of-arrays records, typed arrays and the chunk
//! index of a chunked array are written exactly as the C++ jdai writes them, so
//! a document round-trips byte for byte.

use std::collections::HashMap;

use crate::dtype::{f32_to_half, DType};
use crate::error::{Error, Result};
use crate::mmap::{self, MmapEntry, MmapTable};
use crate::ndops;
use crate::value::{Key, Kind, NdArray, Order, Value};

/// How binary documents are written, as C++ `jdai::WriteOptions`.
#[derive(Clone, Debug)]
pub struct WriteOptions {
    /// No-op slack after each chunk of a chunked array with an
    /// `_ArrayChunkIndex_`, 1/`chunk_slack` of its size (at least 64 bytes), so
    /// an updated chunk can grow in place; 0 for none.
    pub chunk_slack: usize,
    /// No-op bytes before an uncompressed typed array so its elements start at
    /// a multiple of this many bytes, for zero-copy views of a mapped file. 0 or
    /// 1 for none; 64 is a cache line. Not with [`compact`](Self::compact).
    pub align: usize,
    /// UBJSON Draft 12: big-endian numbers, and no `u`/`m`/`M`/`h`/`B`/`E`
    /// markers.
    pub ubjson: bool,
    /// N-D arrays: write a column-major array as `#[[...]]` (true), or convert
    /// it to row-major (false, the most portable).
    pub keep_order: bool,
    /// A list of at least this many numbers of one element type is written as a
    /// typed array `[$t#n`; 0 never collapses a list.
    pub typed_list_min: usize,
    /// An object whose member values are all one fixed-size type is written as
    /// `{$t#n`.
    pub typed_objects: bool,
    /// Integer-valued numbers and arrays in the smallest integer type (and
    /// boolean arrays as uint8), as jsonlab's `savebj` does without KeepType:
    /// smaller files, but the element type is not kept.
    pub compact: bool,
    /// The structure-of-arrays layout: columnar (`{$`, jsonlab's default),
    /// interleaved (`[$`), or off.
    pub soa: SoA,
    /// Only lists marked as records are tried as structure-of-arrays. (The value
    /// tree does not carry the record mark yet, so this only disables SoA.)
    pub soa_records_only: bool,
    /// A text field becomes a dictionary when distinct/total is at most this;
    /// else fixed-length up to 255 bytes, else an offset table. 0 always uses an
    /// offset table.
    pub soa_threshold: f64,
}

impl Default for WriteOptions {
    fn default() -> Self {
        WriteOptions {
            chunk_slack: 0,
            align: 0,
            ubjson: false,
            keep_order: true,
            typed_list_min: 2,
            typed_objects: false,
            compact: false,
            soa: SoA::Column,
            soa_records_only: false,
            soa_threshold: 0.5,
        }
    }
}

/// The structure-of-arrays layout, as C++ `jdai::WriteOptions::SoA`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SoA {
    /// Never write structure-of-arrays.
    Off,
    /// One column per field, an object of columns (`{$`).
    Column,
    /// The records interleaved, an array (`[$`).
    Row,
}

/// The bytes a count marker writes after itself.
fn marker_bytes(m: u8) -> usize {
    match m {
        b'U' | b'i' => 1,
        b'u' | b'I' => 2,
        b'm' | b'l' => 4,
        _ => 8,
    }
}

/// The smallest unsigned count marker holding `c` (BJData `U u m M`; UBJSON
/// `U I l L`).
fn count_marker(c: u64, big: bool) -> u8 {
    if c <= 255 {
        return b'U';
    }

    if big {
        if c <= 32767 {
            b'I'
        } else if c <= 2147483647 {
            b'l'
        } else {
            b'L'
        }
    } else if c <= 65535 {
        b'u'
    } else if c <= 4294967295 {
        b'm'
    } else {
        b'M'
    }
}

/// The smallest unsigned marker whose value can reach `maxval`.
fn min_uint(maxval: u64) -> u8 {
    if maxval <= 255 {
        b'U'
    } else if maxval <= 65535 {
        b'u'
    } else if maxval <= 4294967295 {
        b'm'
    } else {
        b'M'
    }
}

/// The smallest integer marker holding the range `[lo, hi]` (jsonlab's order:
/// BJData `U i u I m l M L`, UBJSON `U i I l L`); `None` when none does.
fn smallest(lo_neg: bool, lo_mag: u64, hi_neg: bool, hi_mag: u64, big: bool) -> Option<u8> {
    const KB: &[u8; 8] = b"UiuImlML";
    const KU: &[u8; 5] = b"UiIlL";
    let table: &[u8] = if big { KU } else { KB };

    for &m in table {
        let bits = marker_bytes(m) * 8;
        let sign = matches!(m, b'i' | b'I' | b'l' | b'L');
        let mut ok = true;

        for e in 0..2 {
            let (neg, mag) = if e == 0 {
                (lo_neg, lo_mag)
            } else {
                (hi_neg, hi_mag)
            };

            if !sign {
                ok = (!neg || mag == 0) && (bits == 64 || mag < (1u64 << bits));
            } else {
                let lim = 1u64 << (bits - 1);
                ok = if neg { mag <= lim } else { mag < lim };
            }

            if !ok {
                break;
            }
        }

        if ok {
            return Some(m);
        }
    }

    None
}

/// The sign and magnitude of an integral number, or `None` when it is not one.
fn integral(v: &Value) -> Option<(bool, u64)> {
    let n = match v {
        Value::Number(n) => *n,
        _ => return None,
    };
    let t = n.dtype();

    if t.is_signed() {
        let i = n.as_i64();
        let neg = i < 0;
        Some((
            neg,
            if neg {
                (i as u64).wrapping_neg()
            } else {
                i as u64
            },
        ))
    } else if t.is_integer() {
        Some((false, n.as_u64()))
    } else if matches!(t, DType::Single | DType::Double) {
        let d = n.as_f64();
        if !is_whole(d) {
            return None;
        }

        let neg = d < 0.0;
        let a = d.abs();
        // a magnitude at or past 2^64 saturates, as C++ casts it to u64::MAX
        let mag = if a >= 18446744073709551616.0 {
            u64::MAX
        } else {
            a as u64
        };
        Some((neg, mag))
    } else {
        None
    }
}

/// Whether a double is a finite whole number (`d == floor(d)` and not infinite).
fn is_whole(d: f64) -> bool {
    d.is_finite() && d == d.trunc()
}

/// The element type a marker names, or `None`.
fn dtype_from_marker(m: u8) -> Option<DType> {
    DType::from_marker(m as char)
}

/// One field of a structure-of-arrays schema.
#[derive(Clone, Debug)]
struct SoaField {
    name: Key,
    kind: SoaKind,
    /// The element type of a number or fixed array.
    dt: DType,
    /// A fixed array of booleans (one byte each).
    bools: bool,
    arrsize: u64,
    fixedlen: u64,
    dict: Vec<Vec<u8>>,
    /// The place in `dict` of each row's text.
    codes: Vec<u32>,
    idxtype: u8,
    sub: Vec<SoaField>,
}

/// What a structure-of-arrays field holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SoaKind {
    Num,
    Logical,
    FixedArray,
    FixedString,
    DictString,
    OffsetString,
    Sub,
}

impl SoaField {
    fn new(name: Key) -> SoaField {
        SoaField {
            name,
            kind: SoaKind::Num,
            dt: DType::Double,
            bools: false,
            arrsize: 0,
            fixedlen: 0,
            dict: Vec::new(),
            codes: Vec::new(),
            idxtype: b'U',
            sub: Vec::new(),
        }
    }
}

/// The bytes one record of a field takes.
fn field_bytes(f: &SoaField) -> usize {
    match f.kind {
        SoaKind::Logical => 1,
        SoaKind::Num => f.dt.size(),
        SoaKind::FixedArray => f.arrsize as usize * if f.bools { 1 } else { f.dt.size() },
        SoaKind::FixedString => f.fixedlen as usize,
        SoaKind::DictString | SoaKind::OffsetString => marker_bytes(f.idxtype),
        SoaKind::Sub => f.sub.iter().map(field_bytes).sum(),
    }
}

/// The writer: appends the BJData or UBJSON encoding of a value to `cur`.
/// A piece of output in pieces mode: bytes the writer made, or a large array
/// payload borrowed from the value being written (C++ `Chunk`: `own` or
/// `ext`).
pub(crate) enum Piece<'v> {
    /// Bytes of the writer's own.
    Own(Vec<u8>),
    /// A payload, written straight from the array's memory.
    Ext(&'v [u8]),
}

impl Piece<'_> {
    /// The bytes.
    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            Piece::Own(b) => b,
            Piece::Ext(b) => b,
        }
    }
}

/// Payloads at least this large are referenced in pieces mode, not copied
/// (C++ `kExternalMin`).
const EXTERNAL_MIN: usize = 64 << 10;

struct BjWriter<'a, 'v> {
    o: &'a WriteOptions,
    cur: Vec<u8>,
    /// Pieces mode (C++ `chunks`): the output so far before `cur`, with
    /// large payloads borrowed rather than copied; `None` writes everything
    /// into `cur`.
    pieces: Option<Vec<Piece<'v>>>,
    /// The bytes held in `pieces` (C++ `flushed`): output positions are
    /// `flushed + cur.len()`.
    flushed: usize,
    big: bool,
    /// Where the written value starts in `cur`: the locators count from it
    /// (C++ `BjWriter::origin`).
    origin: usize,
    /// Container nesting (C++ `BjWriter::level`; the locators are recorded at
    /// the levels the document is read at).
    level: usize,
    /// The path of the top-level member or root-list container being written
    /// (C++ `BjWriter::member`). The bytes: a member whose name is not UTF-8
    /// keeps its name bytes in the path, as C++'s `std::string` path does.
    member: Vec<u8>,
    /// Collect the JSON-Mmap locators of the written value (C++
    /// `WriteOptions::locate`).
    loc: Option<&'a mut MmapTable>,
    /// Where the pending `_ArrayChunkIndex_` entries are written (C++
    /// `BjWriter::index_at`).
    index_at: usize,
    /// The bytes of each of them: 4 when every offset fits, else 8 (C++
    /// `BjWriter::index_width`).
    index_width: usize,
    /// Leave a top-level array's payload out of `cur` (see
    /// [`build_deferred`]): the caller writes it straight from the array's
    /// memory, so a large array is copied to the file once, not twice.
    defer_payload: bool,
}

impl<'a, 'v> BjWriter<'a, 'v> {
    fn new(o: &'a WriteOptions, cur: Vec<u8>, loc: Option<&'a mut MmapTable>) -> BjWriter<'a, 'v> {
        // UBJSON is big-endian on every target jdai-rs runs on; the C++ writer
        // asks the host, which is little-endian here, so swap is the same test
        let big = o.ubjson;
        let origin = cur.len();
        let member = Vec::new();
        BjWriter {
            o,
            cur,
            pieces: None,
            flushed: 0,
            big,
            origin,
            level: 0,
            member,
            loc,
            index_at: 0,
            index_width: 8,
            defer_payload: false,
        }
    }

    /// A locator from `cur[a]` to `cur[b]` (C++ `BjWriter::locate`).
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

    /// The output position (C++ `pos()`): what is in the pieces, then `cur`.
    fn at(&self) -> usize {
        self.flushed + self.cur.len()
    }

    /// Overwrite bytes already written at output position `at` (C++
    /// `patch`): in `cur`, or in an earlier piece of the writer's own.
    fn patch(&mut self, at: usize, w: &[u8]) {
        if at >= self.flushed {
            let q = at - self.flushed;
            if q + w.len() <= self.cur.len() {
                self.cur[q..q + w.len()].copy_from_slice(w);
            }
            return;
        }

        let mut base = 0;
        for piece in self.pieces.iter_mut().flatten() {
            let n = piece.bytes().len();
            if at >= base && at < base + n {
                // the chunk index is the writer's own bytes, written whole
                // before any payload it indexes
                if let Piece::Own(b) = piece {
                    if at + w.len() <= base + n {
                        b[at - base..at - base + w.len()].copy_from_slice(w);
                    }
                }
                return;
            }
            base += n;
        }
    }

    /// A large payload in pieces mode: `cur` becomes a piece, and the payload
    /// another, borrowed (C++ `payload`'s `chunks` branch). Else as
    /// [`payload`](Self::payload).
    fn payload_ref(&mut self, p: &'v [u8], es: usize) {
        if !(self.defer_payload || (self.big && es > 1)) && p.len() >= EXTERNAL_MIN {
            if let Some(pieces) = self.pieces.as_mut() {
                let own = std::mem::take(&mut self.cur);
                self.flushed += own.len() + p.len();
                pieces.push(Piece::Own(own));
                pieces.push(Piece::Ext(p));
                return;
            }
        }

        self.payload(p, es);
    }

    fn put(&mut self, c: u8) {
        self.cur.push(c);
    }

    fn put_slice(&mut self, p: &[u8]) {
        self.cur.extend_from_slice(p);
    }

    /// `nb` bytes of `bits` in the output byte order.
    fn word(&mut self, bits: u64, nb: usize) {
        let mut b = [0u8; 8];

        for k in 0..nb {
            b[self.byte_at(nb, k)] = ((bits >> (8 * k)) & 0xFF) as u8;
        }

        self.put_slice(&b[..nb]);
    }

    /// Where byte `k` (least significant first) of an `nb`-byte word goes.
    fn byte_at(&self, nb: usize, k: usize) -> usize {
        if self.big {
            nb - 1 - k
        } else {
            k
        }
    }

    /// Array memory of `es`-byte elements: byte-swapped per element when the
    /// output is big-endian and an element is more than one byte (UBJSON), else
    /// copied as it lies.
    fn payload(&mut self, p: &[u8], es: usize) {
        if self.defer_payload {
            // build_deferred: the caller writes this payload straight from the
            // array's memory (a large array reaches the file once, not twice),
            // so it is left out of `cur` here.
            return;
        }

        if self.big && es > 1 {
            let start = self.cur.len();
            self.put_slice(p);
            for chunk in self.cur[start..].chunks_mut(es) {
                chunk.reverse();
            }
        } else {
            self.put_slice(p);
        }
    }

    /// A nonnegative count in the smallest integer type.
    fn count(&mut self, c: u64) {
        let m = count_marker(c, self.big);
        self.put(m);
        self.word(c, marker_bytes(m));
    }

    /// The bytes `count` writes for `c`.
    fn count_bytes(&self, c: u64) -> usize {
        1 + marker_bytes(count_marker(c, self.big))
    }

    /// No-op bytes so that a payload `ahead` bytes from here starts at a
    /// multiple of `o.align`.
    fn pad(&mut self, ahead: usize) {
        if self.o.align < 2 || ahead == 0 {
            return;
        }

        let pos = self.at();
        let r = (pos + ahead) % self.o.align;
        if r != 0 {
            self.cur.extend(std::iter::repeat_n(b'N', self.o.align - r));
        }
    }

    /// An object key or a counted string's bytes: the count, then the bytes.
    fn key(&mut self, s: &[u8]) {
        self.count(s.len() as u64);
        self.put_slice(s);
    }

    /// A string value: a one-character ASCII string is a `C`, else an `S`. The
    /// bytes are the string's own, which need not be UTF-8 (as C++'s writes them).
    fn string(&mut self, s: &[u8]) {
        if s.len() == 1 && s[0] < 128 {
            self.put(b'C');
            self.put(s[0]);
            return;
        }

        self.put(b'S');
        self.key(s);
    }

    /// The marker a number of type `t` is written with (UBJSON lacks `u`, `m`,
    /// `M`, `h` and `B`).
    fn marker_of(&self, t: DType) -> u8 {
        if !self.big {
            return t.marker() as u8;
        }

        match t {
            DType::UInt16 => b'l',
            DType::UInt32 | DType::UInt64 => b'L',
            DType::Half => b'd',
            DType::Byte | DType::Bool => b'U',
            _ => t.marker() as u8,
        }
    }

    /// The payload of one number of type `v`, written as marker `m`.
    fn number_bits(&mut self, v: &Value, m: u8) {
        let n = match v {
            Value::Number(n) => *n,
            _ => return,
        };

        match m {
            b'i' | b'U' | b'B' | b'C' => self.word(n.as_u64(), 1),
            b'I' | b'u' => self.word(n.as_u64(), 2),
            b'l' | b'm' => self.word(n.as_u64(), 4),
            b'L' | b'M' => self.word(n.as_u64(), 8),
            b'h' => self.word(f32_to_half(n.as_f64() as f32) as u64, 2),
            b'd' => self.word((n.as_f64() as f32).to_bits() as u64, 4),
            _ => self.word(n.as_f64().to_bits(), 8),
        }
    }

    /// A number: compact when asked and integral, else its element type.
    fn number(&mut self, v: &Value) {
        if self.o.compact {
            if let Some((neg, mag)) = integral(v) {
                self.compact_number(v, neg, mag);
                return;
            }
        }

        // UBJSON: an unsigned value beyond int64 has no type, so its decimal text
        if self.big {
            if let Value::Number(n) = v {
                if n.dtype() == DType::UInt64 && n.as_u64() > i64::MAX as u64 {
                    let t = n.as_u64().to_string();
                    self.put(b'H');
                    self.key(t.as_bytes());
                    return;
                }
            }
        }

        let t = v.dtype();
        let m = self.marker_of(t);
        self.put(m);
        self.number_bits(v, m);
    }

    /// An integral number in the smallest integer type, or its decimal text when
    /// it is too large for any.
    fn compact_number(&mut self, v: &Value, neg: bool, mag: u64) {
        match smallest(neg, mag, neg, mag, self.big) {
            Some(m) => {
                // a float whose magnitude saturates u64 is not really an integer
                let saturating = matches!(v, Value::Number(n)
                    if !n.dtype().is_integer() && n.as_f64().abs() >= 18446744073709551616.0);
                if saturating {
                    self.put(b'H');
                    let text = format!("{:.0}", v.as_double().unwrap_or(0.0));
                    self.key(text.as_bytes());
                } else {
                    self.put(m);
                    self.word(if neg { mag.wrapping_neg() } else { mag }, marker_bytes(m));
                }
            }
            None => {
                // too large for any integer type: a high-precision number
                self.put(b'H');
                let text = format!("{:.0}", v.as_double().unwrap_or(0.0));
                self.key(text.as_bytes());
            }
        }
    }

    // ---- N-D arrays ----

    /// A typed dimension list: `[$t#count dims...`.
    fn dims_list(&mut self, dims: &[u64]) {
        let mx = dims.iter().copied().max().unwrap_or(0);
        let m = count_marker(mx, self.big);
        self.put(b'[');
        self.put(b'$');
        self.put(m);
        self.put(b'#');
        self.count(dims.len() as u64);

        for &d in dims {
            self.word(d, marker_bytes(m));
        }
    }

    /// Booleans (no typed form) and UBJSON N-D arrays: nested lists in row-major
    /// order.
    fn nested(&mut self, a0: &NdArray) -> Result<()> {
        NdArray::check_rows(&a0.dims, "bjdata")?;
        let a = if a0.order == Order::RowMajor || a0.order_free() {
            a0.clone()
        } else {
            a0.to_order(Order::RowMajor)
        };
        let dims = a.dims.clone();
        let mut k = 0u64;
        self.nested_level(&a, &dims, 0, &mut k);
        Ok(())
    }

    fn nested_level(&mut self, a: &NdArray, dims: &[u64], level: usize, k: &mut u64) {
        let len = dims[level];

        if level + 1 == dims.len() && a.dtype != DType::Bool && len > 1 {
            // the innermost rows typed
            self.typed_payload(a, *k, len);
            *k += len;
            return;
        }

        self.put(b'[');

        for _ in 0..len {
            if level + 1 < dims.len() {
                self.nested_level(a, dims, level + 1, k);
            } else if a.dtype == DType::Bool {
                self.put(if a.bytes()[*k as usize] != 0 {
                    b'T'
                } else {
                    b'F'
                });
                *k += 1;
            } else {
                self.scalar_element(a, *k);
                *k += 1;
            }
        }

        self.put(b']');
    }

    /// Element `k` of an array as a number value.
    fn element(&self, a: &NdArray, k: u64) -> Value {
        let es = a.elem_size();
        let q = &a.bytes()[k as usize * es..k as usize * es + a.dtype.size()];
        let mut u = 0u64;
        for (i, b) in q.iter().enumerate() {
            u |= u64::from(*b) << (8 * i);
        }

        if a.dtype.is_signed() {
            let bits = (a.dtype.size() * 8) as u32;
            let s = if bits < 64 && ((u >> (bits - 1)) & 1) != 0 {
                (u | (!0u64 << bits)) as i64
            } else {
                u as i64
            };
            Value::integer(s, a.dtype)
        } else if a.dtype.is_integer() || a.dtype == DType::Byte {
            Value::uinteger(u, a.dtype)
        } else {
            Value::number(a.dtype, a.get(k as usize))
        }
    }

    fn scalar_element(&mut self, a: &NdArray, k: u64) {
        if a.dtype == DType::Char {
            self.put(b'C');
            self.put(a.bytes()[k as usize]);
            return;
        }

        let e = self.element(a, k);
        self.number(&e);
    }

    /// `[$t#len` and `len` elements from element `k`, converted when the marker's
    /// width differs.
    fn typed_payload(&mut self, a: &NdArray, k: u64, len: u64) {
        let m = self.marker_of(a.dtype);
        self.put(b'[');
        self.put(b'$');
        self.put(m);
        self.put(b'#');
        self.count(len);

        if a.dtype.marker() as u8 == m {
            let es = a.dtype.size();
            let start = k as usize * es;
            self.payload(&a.bytes()[start..start + len as usize * es], es);
            return;
        }

        for i in 0..len {
            let e = self.element(a, k + i);
            self.number_bits(&e, m);
        }
    }

    /// The array converted to the smallest integer type holding its values
    /// (compact); `None` when they are not all whole numbers.
    fn compacted(&self, a: &NdArray) -> Option<NdArray> {
        if a.complex
            || a.numel() == 0
            || !(a.dtype.is_integer()
                || matches!(a.dtype, DType::Single | DType::Double | DType::Bool))
        {
            return None;
        }

        if a.dtype == DType::Bool {
            let mut out = a.clone();
            out.dtype = DType::UInt8;
            return Some(out);
        }

        let mut lo_neg = false;
        let mut hi_neg = false;
        let mut lo_mag = 0u64;
        let mut hi_mag = 0u64;
        let mut first = true;
        let n = a.numel();

        for k in 0..n as u64 {
            let e = self.element(a, k);
            let (neg, mag) = integral(&e)?;
            if !e.dtype().is_integer()
                && e.as_double().unwrap_or(0.0).abs() >= 9.223_372_036_854_776e18
            {
                return None;
            }

            // track the extremes as signed magnitudes (the shape mirrors the
            // C++ comparison; clippy's flattened form hides the sign cases)
            #[allow(clippy::nonminimal_bool)]
            let below =
                first || (neg && (!lo_neg || mag > lo_mag)) || (!neg && !lo_neg && mag < lo_mag);
            let above =
                first || (!neg && (hi_neg || mag > hi_mag)) || (neg && hi_neg && mag < hi_mag);

            if below {
                lo_neg = neg;
                lo_mag = mag;
            }

            if above {
                hi_neg = neg;
                hi_mag = mag;
            }

            first = false;
        }

        let m = smallest(lo_neg, lo_mag, hi_neg, hi_mag, self.big)?;
        let t = dtype_from_marker(m)?;

        if t == a.dtype {
            return Some(a.clone());
        }

        let mut out = NdArray::make(t, &a.dims, a.order, false).ok()?;
        // value conversion (C++ uses nd::convert), not raw bit truncation: a
        // double 1.0 must become a uint8 1, not the low byte of its bits
        ndops::convert(a.bytes(), a.dtype, out.bytes_mut(), t, n);
        Some(out)
    }

    fn ndarray(&mut self, a0: &'v NdArray) -> Result<()> {
        let owned;
        let a = if self.o.compact {
            match self.compacted(a0) {
                Some(c) => {
                    owned = c;
                    &owned
                }
                None => a0,
            }
        } else {
            a0
        };

        if self.o.compact && a.numel() == 1 && a.dims.len() == 1 {
            // jsonlab writes a one-element vector as a scalar
            self.scalar_element(a, 0);
            return Ok(());
        }

        if a.complex {
            return Err(Error::bad(
                "bjdata: complex arrays have no plain BJData form; encode them as JData first",
            ));
        }

        if a.dtype == DType::Bool {
            if a.dims.len() == 1 {
                self.put(b'[');
                for k in 0..a.numel() {
                    self.put(if a.bytes()[k] != 0 { b'T' } else { b'F' });
                }
                self.put(b']');
                return Ok(());
            }

            return self.nested(a);
        }

        if self.big {
            if a.dims.len() == 1 {
                self.typed_payload(a, 0, a.numel() as u64);
            } else {
                self.nested(a)?;
            }

            return Ok(());
        }

        let colmajor = a.order == Order::ColMajor && !a.order_free();
        let w;
        let reordered = colmajor && !self.o.keep_order;
        let w = if reordered {
            w = a.to_order(Order::RowMajor);
            &w
        } else {
            a
        };
        // the value's own memory when nothing was converted: in pieces mode it
        // is referenced, not copied
        let direct = !reordered && std::ptr::eq(a, a0);
        let write_cm = colmajor && self.o.keep_order;
        self.put(b'[');
        self.put(b'$');
        self.put(w.dtype.marker() as u8);
        self.put(b'#');

        if w.dims.len() == 1 {
            self.count(w.dims[0]);
        } else if write_cm {
            self.put(b'[');
            self.dims_list(&w.dims);
            self.put(b']');
        } else {
            self.dims_list(&w.dims);
        }

        if direct {
            self.payload_ref(a0.bytes(), a0.dtype.size());
        } else {
            self.payload(w.bytes(), w.dtype.size());
        }
        Ok(())
    }

    // ---- structure-of-arrays ----

    fn soa(&mut self, v: &Value) -> bool {
        let (recs, dims) = match records_of(v) {
            Some(r) => r,
            None => return false,
        };

        let names = match keys_of(recs[0]) {
            Some(n) => n,
            None => return false,
        };

        let mut cols: Vec<Vec<&Value>> = vec![Vec::new(); names.len()];

        for r in &recs {
            if !same_keys(r, &names) {
                return false;
            }

            let members = match r {
                Value::Object(m) => m,
                _ => return false,
            };

            for (f, (_, val)) in members.iter().enumerate() {
                cols[f].push(val);
            }
        }

        let fields = match self.soa_fields(&cols, &names) {
            Some(f) => f,
            None => return false,
        };

        let rec: usize = fields.iter().map(field_bytes).sum();
        if rec == 0 {
            return false; // records of no bytes are not allowed
        }

        let row = self.o.soa == SoA::Row;
        let (parts, deferred) = Self::columns(&fields, &cols, row);
        self.put(if row { b'[' } else { b'{' });
        self.put(b'$');
        self.schema(&fields);
        self.put(b'#');

        if dims.len() > 1 {
            self.put(b'[');
            for &d in &dims {
                self.count(d);
            }
            self.put(b']');
        } else {
            self.count(recs.len() as u64);
        }

        if row {
            let mut recb = 0usize;
            for f in &fields {
                recb += field_bytes(f);
            }

            let at = self.cur.len();
            self.cur.resize(at + recb * recs.len(), 0);

            let mut off = 0usize;
            for (fi, f) in fields.iter().enumerate() {
                let fb = field_bytes(f);
                for r in 0..recs.len() {
                    if fb != 0 {
                        let src = &parts[fi][r * fb..r * fb + fb];
                        let dst = &mut self.cur[at + r * recb + off..at + r * recb + off + fb];
                        dst.copy_from_slice(src);
                    }
                }
                off += fb;
            }
        } else {
            for p in &parts {
                self.put_slice(p);
            }
        }

        for d in &deferred {
            self.put_slice(d);
        }

        true
    }

    /// The schema text of the fields, appended to `self.cur`.
    fn schema(&mut self, fs: &[SoaField]) {
        self.put(b'{');

        for f in fs {
            self.key(f.name.as_bytes());

            match f.kind {
                SoaKind::Num => self.put(f.dt.marker() as u8),
                SoaKind::Logical => self.put(b'T'),
                SoaKind::FixedArray => {
                    self.put(b'[');
                    let m = if f.bools { b'T' } else { f.dt.marker() as u8 };
                    self.cur.extend(std::iter::repeat_n(m, f.arrsize as usize));
                    self.put(b']');
                }
                SoaKind::FixedString => {
                    self.put(b'S');
                    self.count(f.fixedlen);
                }
                SoaKind::DictString => {
                    self.put_slice(b"[$S#");
                    self.count(f.dict.len() as u64);
                    for d in &f.dict {
                        self.key(d);
                    }
                }
                SoaKind::OffsetString => {
                    self.put_slice(b"[$");
                    self.put(f.idxtype);
                    self.put(b']');
                }
                SoaKind::Sub => crate::stack::guard(|| self.schema(&f.sub)),
            }
        }

        self.put(b'}');
    }

    /// The per-field column bytes; the offset tables go to `deferred` in field
    /// order.
    fn columns(fs: &[SoaField], cs: &[Vec<&Value>], row: bool) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
        let mut parts = Vec::with_capacity(fs.len());
        let mut deferred = Vec::new();

        for (fi, fd) in fs.iter().enumerate() {
            let col = &cs[fi];
            let mut b: Vec<u8> = Vec::new();

            match fd.kind {
                SoaKind::Logical => {
                    for x in col {
                        let t = match x {
                            Value::Bool(t) => *t,
                            Value::Number(n) => n.as_f64() != 0.0,
                            Value::Nd(a) => a.bytes()[0] != 0,
                            _ => false,
                        };
                        b.push(if t { b'T' } else { b'F' });
                    }
                }
                SoaKind::Num => {
                    for x in col {
                        num_bytes(&mut b, x, fd.dt);
                    }
                }
                SoaKind::FixedArray => {
                    for x in col {
                        if x.is_null() {
                            b.extend(std::iter::repeat_n(
                                if fd.bools { b'F' } else { 0 },
                                field_bytes(fd),
                            ));
                        } else if fd.bools {
                            let ab = nd_bytes(x);
                            for &byte in &ab[..fd.arrsize as usize] {
                                b.push(if byte != 0 { b'T' } else { b'F' });
                            }
                        } else {
                            let ab = nd_bytes(x);
                            b.extend_from_slice(&ab[..field_bytes(fd)]);
                        }
                    }

                    if !row && fd.arrsize > 1 {
                        // columnar: each element is a column of its own
                        let es = if fd.bools { 1 } else { fd.dt.size() };
                        let n = col.len();
                        let k = fd.arrsize as usize;
                        let mut t = vec![0u8; b.len()];

                        for r in 0..n {
                            for j in 0..k {
                                let src = (r * k + j) * es;
                                let dst = (j * n + r) * es;
                                t[dst..dst + es].copy_from_slice(&b[src..src + es]);
                            }
                        }

                        b = t;
                    }
                }
                SoaKind::FixedString => {
                    for x in col {
                        let mut t = if x.is_null() {
                            Vec::new()
                        } else {
                            str_bytes(x).to_vec()
                        };
                        t.resize(fd.fixedlen as usize, 0);
                        b.extend_from_slice(&t);
                    }
                }
                SoaKind::DictString => {
                    // (soa_fields found each row's place in the dictionary)
                    for &code in &fd.codes {
                        le(&mut b, u64::from(code), marker_bytes(fd.idxtype));
                    }
                }
                SoaKind::OffsetString => {
                    let w = marker_bytes(fd.idxtype);
                    let mut offsets = Vec::new();
                    let mut buf = Vec::new();
                    le(&mut offsets, 0, w);

                    for (r, x) in col.iter().enumerate() {
                        le(&mut b, r as u64, w);
                        if !x.is_null() {
                            buf.extend_from_slice(str_bytes(x));
                        }
                        le(&mut offsets, buf.len() as u64, w);
                    }

                    let mut part = offsets;
                    part.extend_from_slice(&buf);
                    deferred.push(part);
                }
                SoaKind::Sub => {
                    let mut subcols: Vec<Vec<&Value>> = vec![Vec::new(); fd.sub.len()];
                    for x in col {
                        let members = match x {
                            Value::Object(m) => m,
                            _ => continue,
                        };
                        for (s, (_, val)) in members.iter().enumerate() {
                            subcols[s].push(val);
                        }
                    }

                    let (subparts, mut subdeferred) =
                        crate::stack::guard(|| Self::columns(&fd.sub, &subcols, row));
                    deferred.append(&mut subdeferred);

                    if row {
                        // the members interleaved per record
                        let recb = field_bytes(fd);
                        b = vec![0u8; recb * col.len()];
                        let mut off = 0usize;

                        for (s, sub) in fd.sub.iter().enumerate() {
                            let fb = field_bytes(sub);
                            for r in 0..col.len() {
                                if fb != 0 {
                                    let src = &subparts[s][r * fb..r * fb + fb];
                                    let dst = &mut b[r * recb + off..r * recb + off + fb];
                                    dst.copy_from_slice(src);
                                }
                            }
                            off += fb;
                        }
                    } else {
                        // one column per member
                        for s in &subparts {
                            b.extend_from_slice(s);
                        }
                    }
                }
            }

            parts.push(b);
        }

        (parts, deferred)
    }

    /// The field kinds for the columns of values (one column per key); `None` if
    /// they do not qualify.
    fn soa_fields(&self, cols: &[Vec<&Value>], names: &[Key]) -> Option<Vec<SoaField>> {
        let mut out = Vec::with_capacity(names.len());

        for (fi, name) in names.iter().enumerate() {
            let col = &cols[fi];
            let mut fd = SoaField::new(name.clone());
            let first = col.iter().find(|x| !x.is_null()).copied();

            let first = first?;

            if first.is_string() {
                // text: a text field has no form for null, so a column holding
                // one keeps the records as objects
                let mut uniq: Vec<&[u8]> = Vec::new();
                let mut seen: HashMap<&[u8], u32> = HashMap::new();
                let mut codes: Vec<u32> = Vec::new();
                // past this many distinct values a dictionary is ruled out
                // (the ratio, or the 16-bit index), so counting can stop
                let dict_max = ((self.o.soa_threshold * col.len() as f64) as usize).min(65535);
                let mut maxlen = 0u64;
                let mut total = 0u64;

                for x in col {
                    if !x.is_string() {
                        return None;
                    }

                    // the bytes the string holds, which need not be UTF-8
                    let s = str_bytes(x);
                    maxlen = maxlen.max(s.len() as u64);
                    total += s.len() as u64;

                    if uniq.len() <= dict_max {
                        let next = uniq.len() as u32;
                        let code = *seen.entry(s).or_insert(next);

                        if code == next {
                            uniq.push(s);
                        }

                        codes.push(code);
                    }
                }

                let force_offset = self.o.soa_threshold == 0.0;

                if !force_offset
                    && uniq.len() as f64 / col.len() as f64 <= self.o.soa_threshold
                    && uniq.len() <= 65535
                {
                    fd.kind = SoaKind::DictString;
                    fd.idxtype = min_uint(uniq.len() as u64);
                    fd.dict = uniq.iter().map(|s| s.to_vec()).collect();
                    fd.codes = codes;
                } else if !force_offset && maxlen <= 255 {
                    fd.kind = SoaKind::FixedString;
                    fd.fixedlen = maxlen.max(1);
                } else {
                    fd.kind = SoaKind::OffsetString;
                    fd.idxtype = min_uint(total.max(col.len() as u64));
                }

                out.push(fd);
                continue;
            }

            if first.is_object() {
                let subnames = keys_of(first)?;

                let mut subcols: Vec<Vec<&Value>> = vec![Vec::new(); subnames.len()];

                for x in col {
                    if !same_keys(x, &subnames) {
                        return None;
                    }

                    let members = match x {
                        Value::Object(m) => m,
                        _ => return None,
                    };

                    for (s, (_, val)) in members.iter().enumerate() {
                        subcols[s].push(val);
                    }
                }

                fd.kind = SoaKind::Sub;
                fd.sub = crate::stack::guard(|| self.soa_fields(&subcols, &subnames))?;
                out.push(fd);
                continue;
            }

            if first.is_bool() {
                for x in col {
                    if !x.is_null() && !x.is_bool() {
                        return None;
                    }
                }

                fd.kind = SoaKind::Logical;
                out.push(fd);
                continue;
            }

            // numbers, or fixed-length vectors of them
            let first_nd = first
                .is_ndarray()
                .then(|| first.as_ndarray().unwrap().clone());
            let vec = first_nd.as_ref().map(|a| a.numel() > 1).unwrap_or(false);
            let mut dt = if first.is_number() {
                first.dtype()
            } else if let Some(a) = &first_nd {
                a.dtype
            } else {
                DType::Double
            };

            if !(first.is_number() || first.is_ndarray()) || dt == DType::Char {
                return None;
            }

            if first.is_number() && dt.is_integer() && !int_column(col, &mut dt) {
                return None;
            }

            if let Some(a) = &first_nd {
                if a.complex || !a.order_free() || a.numel() == 0 {
                    return None;
                }
            }

            for x in col {
                if x.is_null() {
                    continue;
                }

                if vec {
                    let xa = match x.as_ndarray() {
                        Ok(a) => a,
                        Err(_) => return None,
                    };
                    let fa = first_nd.as_ref().unwrap();
                    if xa.dtype != dt || xa.complex || xa.numel() != fa.numel() || !xa.order_free()
                    {
                        return None;
                    }
                } else if x.is_number() {
                    if x.dtype() != dt && !(dt.is_integer() && x.dtype().is_integer()) {
                        return None;
                    }
                } else {
                    let xa = match x.as_ndarray() {
                        Ok(a) => a,
                        Err(_) => return None,
                    };
                    if !(xa.numel() == 1 && xa.dtype == dt && !xa.complex) {
                        return None;
                    }
                }
            }

            fd.dt = dt;

            if vec {
                fd.kind = SoaKind::FixedArray;
                fd.arrsize = first_nd.as_ref().unwrap().numel() as u64;
                fd.bools = dt == DType::Bool;
            } else if dt == DType::Bool {
                fd.kind = SoaKind::Logical;
            } else {
                fd.kind = SoaKind::Num;
            }

            out.push(fd);
        }

        Some(out)
    }

    // ---- containers ----

    fn array(&mut self, v: &'v Value) -> Result<()> {
        let items = v.as_array()?;
        let mut t = DType::Double;

        if self.o.soa != SoA::Off
            && !self.big
            && items.len() > 1
            && (!self.o.soa_records_only || v_records(v))
            && self.soa(v)
        {
            return Ok(());
        }

        if self.o.typed_list_min != 0
            && items.len() >= self.o.typed_list_min
            && uniform(items, &mut t)
            && !(self.big && t == DType::UInt64)
        {
            let m = self.marker_of(t);
            self.put(b'[');
            self.put(b'$');
            self.put(m);
            self.put(b'#');
            self.count(items.len() as u64);

            for it in items {
                self.number_bits(it, m);
            }

            return Ok(());
        }

        self.put(b'[');
        self.level += 1;

        for (k, it) in items.iter().enumerate() {
            self.pad(self.payload_header(it));

            if self.loc.is_some()
                && self.level == 1
                && (it.is_array() || it.is_object() || it.is_ndarray())
            {
                // the containers in a root list: each one located (records,
                // rows; not single numbers)
                let member = mmap::mmap_item("$", k as u64).into_bytes();
                self.member = member.clone();
                let a = self.at();
                self.any(it)?;
                let b = self.at();
                self.locate(&member, a, b);
            } else {
                self.any(it)?;
            }
        }

        self.level -= 1;
        self.put(b']');
        Ok(())
    }

    fn object(&mut self, v: &'v Value) -> Result<()> {
        let members = v.as_object()?;

        if self.o.typed_objects && !members.is_empty() {
            let vals: Vec<Value> = members.iter().map(|(_, val)| val.clone()).collect();
            let mut t = DType::Double;

            if uniform(&vals, &mut t) && !(self.big && t == DType::UInt64) {
                let mk = self.marker_of(t);
                self.put(b'{');
                self.put(b'$');
                self.put(mk);
                self.put(b'#');
                self.count(members.len() as u64);

                for (k, val) in members {
                    self.key(k.as_bytes());
                    self.number_bits(val, mk);
                }

                return Ok(());
            }
        }

        self.put(b'{');
        self.level += 1;
        let indexed = self.indexed_chunks(members);

        for (at_member, (k, val)) in members.iter().enumerate() {
            if self.o.align > 1 && aligned_member(k.as_bytes()) {
                let h = self.payload_header(val);
                if h != 0 {
                    self.pad(self.count_bytes(k.as_bytes().len() as u64) + k.as_bytes().len() + h);
                }
            }

            self.key(k.as_bytes());

            // The locator path holds the member's name bytes, so a member
            // whose name is not UTF-8 gets a locator too, with its name bytes
            // as they are -- as C++'s `std::string` path does, and
            // byte-identically.
            if self.loc.is_some()
                && (self.level == 1 || (self.level == 2 && mmap::payload_key_bytes(k.as_bytes())))
            {
                let path = if self.level == 1 {
                    mmap::mmap_member_bytes(b"$", k.as_bytes())
                } else {
                    mmap::mmap_member_bytes(&self.member, k.as_bytes())
                };
                let a = self.at();

                if self.level == 1 {
                    self.member = path.clone();
                }

                self.member_value(members, at_member, indexed)?;
                let b = self.at();

                // a payload member deeper down is located only when large
                // enough to be worth reading alone
                if self.level == 1 || b as u64 - a as u64 >= mmap::PAYLOAD_LOCATOR_MIN {
                    self.locate(&path, a, b);
                }
            } else {
                self.member_value(members, at_member, indexed)?;
            }
        }

        self.level -= 1;
        self.put(b'}');
        Ok(())
    }

    /// Whether an annotation is a chunked array with an index to fill in:
    /// `_ArrayChunkIndex_` (uint32 or uint64, one more entry than chunks) before an
    /// `_ArrayZipData_` list (C++ `BjWriter::indexed_chunks`).
    fn indexed_chunks(&self, members: &[(Key, Value)]) -> bool {
        if self.big {
            return false;
        }

        let mut ix: Option<&Value> = None;

        for (name, val) in members {
            if name == "_ArrayChunkIndex_" {
                ix = Some(val);
            } else if name == "_ArrayZipData_" {
                let Some(ix) = ix else {
                    return false;
                };
                let Ok(a) = ix.as_ndarray() else {
                    return false;
                };
                let Ok(items) = val.as_array() else {
                    return false;
                };
                return matches!(a.dtype, DType::UInt32 | DType::UInt64)
                    && a.dims.len() == 1
                    && a.numel() == items.len() + 1;
            }
        }

        false
    }

    /// One member of an annotation: the index and the chunk list of a chunked
    /// array written by their special forms, anything else as it lies
    /// (C++ `BjWriter::member_value`).
    fn member_value(&mut self, members: &'v [(Key, Value)], k: usize, indexed: bool) -> Result<()> {
        let (name, v) = &members[k];

        if indexed && name == "_ArrayChunkIndex_" {
            // (indexed_chunks found the list after the index)
            let list = members[k + 1..].iter().find(|(n, _)| n == "_ArrayZipData_");
            self.chunk_index(v, list.map(|(_, l)| l));
        } else if indexed && name == "_ArrayZipData_" {
            self.chunk_list(v)?;
        } else {
            self.any(v)?;
        }

        Ok(())
    }

    /// The no-op bytes after a chunk of `len` bytes (C++ `BjWriter::slack_of`).
    fn slack_of(&self, len: usize) -> usize {
        len.checked_div(self.o.chunk_slack)
            .map_or(0, |slack| slack.max(64))
    }

    /// Whether the offsets of `chunk_list`'s chunks all fit 32 bits: from the
    /// most bytes each can take; false when a chunk is of a kind whose size is
    /// not known before it is written (C++ `BjWriter::short_offsets`).
    fn short_offsets(&self, list: &Value) -> bool {
        let Ok(items) = list.as_array() else {
            return false;
        };
        let most = u64::from(u32::MAX);
        let mut n = 2u64;

        for it in items {
            let mut len = 0u64;
            let mut head = 16u64; // a number, null, or [$U#L and its count

            match it.kind() {
                Kind::Nd => {
                    let Ok(a) = it.as_ndarray() else {
                        return false;
                    };
                    len = a.nbytes() as u64;
                    head += 16 * (a.dims.len() as u64 + 1);
                }
                Kind::Null | Kind::Bool | Kind::Number => {}
                _ => return false,
            }

            if len > most {
                return false;
            }

            n += len + head + self.slack_of(len as usize) as u64;

            if n > most {
                return false;
            }
        }

        true
    }

    /// The index's place: a typed array (uint32 when every offset fits, else
    /// uint64) of the offsets of the chunks in `list`, filled in by
    /// `chunk_list` (C++ `BjWriter::chunk_index`).
    fn chunk_index(&mut self, v: &Value, list: Option<&Value>) {
        let n = v.as_ndarray().map(|a| a.numel()).unwrap_or(0);
        self.index_width = if list.is_some_and(|l| self.short_offsets(l)) {
            4
        } else {
            8
        };
        self.put(b'[');
        self.put(b'$');
        self.put(if self.index_width == 4 { b'm' } else { b'M' });
        self.put(b'#');
        self.count(n as u64);
        self.index_at = self.at();

        for _ in 0..n {
            self.word(0, self.index_width);
        }
    }

    /// The chunks: byte streams with fixed-width counts (`[$U#L`) so a chunk
    /// can change size in place, each followed by `o.chunk_slack` no-op slack
    /// (1/chunk_slack of its size, at least 64 bytes; none when 0); then their
    /// offsets into the index (C++ `BjWriter::chunk_list`).
    fn chunk_list(&mut self, v: &'v Value) -> Result<()> {
        let items = v.as_array()?;
        let mut off = vec![0u64; items.len() + 1];
        self.put(b'[');
        let start = self.at() - 1;

        for (k, it) in items.iter().enumerate() {
            off[k] = (self.at() - start) as u64;
            let mut len = 0usize;

            if it.is_ndarray()
                && it
                    .as_ndarray()
                    .is_ok_and(|a| a.dtype == DType::UInt8 && a.dims.len() == 1 && !a.complex)
            {
                let a = it.as_ndarray().unwrap();
                len = a.numel();
                self.put(b'[');
                self.put(b'$');
                self.put(b'U');
                self.put(b'#');
                self.put(b'L');
                self.word(len as u64, 8);
                self.payload_ref(a.bytes(), 1);
            } else {
                self.any(it)?;
            }

            let slack = self.slack_of(len);
            self.cur.extend(std::iter::repeat_n(b'N', slack));
        }

        off[items.len()] = (self.at() - start) as u64;
        self.put(b']');

        let w = self.index_width;

        if w == 4 && off[items.len()] > u64::from(u32::MAX) {
            return Err(Error::bad(
                "bjdata: a chunk offset does not fit the chunk index",
            ));
        }

        // the offsets into the index, over the zeros chunk_index left
        for (k, o) in off.iter().enumerate() {
            let at = self.index_at + k * w;

            if at + w <= self.at() {
                self.patch(at, &o.to_le_bytes()[..w]);
            }
        }

        Ok(())
    }

    /// The bytes `ndarray` writes before an uncompressed payload of `v`'s
    /// elements; 0 when it writes none.
    fn payload_header(&self, v: &Value) -> usize {
        if self.o.align < 2 || !v.is_ndarray() || self.o.compact || self.big {
            return 0;
        }

        let a = match v.as_ndarray() {
            Ok(a) => a,
            Err(_) => return 0,
        };

        if a.complex || a.dtype == DType::Bool || a.numel() == 0 {
            return 0;
        }

        if a.dims.len() == 1 {
            return 4 + self.count_bytes(a.dims[0]); // [$t#count
        }

        let write_cm = a.order == Order::ColMajor && !a.order_free() && self.o.keep_order;
        let mx = a.dims.iter().copied().max().unwrap_or(0);
        // [$t#([)[$m#count dims...])
        4 + if write_cm { 2 } else { 0 }
            + 4
            + self.count_bytes(a.dims.len() as u64)
            + a.dims.len() * marker_bytes(count_marker(mx, self.big))
    }

    /// Any value; a list or object on a new stack segment when the stack runs
    /// low.
    fn any(&mut self, v: &'v Value) -> Result<()> {
        if v.is_array() || v.is_object() {
            crate::stack::guard_deep(self.level, || self.any_here(v))
        } else {
            self.any_here(v)
        }
    }

    fn any_here(&mut self, v: &'v Value) -> Result<()> {
        match v.kind() {
            Kind::Null => self.put(b'Z'),
            Kind::Bool => self.put(if v.as_bool().unwrap_or(false) {
                b'T'
            } else {
                b'F'
            }),
            Kind::Number => self.number(v),
            Kind::String => self.string(v.as_bytes().unwrap_or(&[])),
            Kind::BigNum => {
                // H carries the raw bytes, which need not be UTF-8
                self.put(b'H');
                let b = v.as_bytes().unwrap_or(&[]);
                self.count(b.len() as u64);
                self.put_slice(b);
            }
            Kind::Array => self.array(v)?,
            Kind::Object => self.object(v)?,
            Kind::Nd => self.ndarray(v.as_ndarray()?)?,
            Kind::Ext => {
                if self.big {
                    return Err(Error::bad("ubjson: extension values have no UBJSON form"));
                }

                let e = v.as_extension()?;
                self.put(b'E');
                self.count(e.type_id);
                self.count(e.bytes.len() as u64);
                self.put_slice(&e.bytes);
            }
        }

        Ok(())
    }
}

/// Whether a member's array is aligned: not those of JData annotations (sizes,
/// compressed bytes, indices), except the plain data of `_ArrayData_`.
fn aligned_member(key: &[u8]) -> bool {
    !(key.len() >= 3 && key.starts_with(b"_") && key.ends_with(b"_") && key != b"_ArrayData_")
}

/// Whether the value carries the record mark (a struct array's items, C++
/// jdai's `Value::records`): under `soa_records_only`, only marked lists are
/// tried as structure-of-arrays.
fn v_records(v: &Value) -> bool {
    v.is_records()
}

/// The element type shared by all items when they are numbers of one type.
fn uniform(items: &[Value], t: &mut DType) -> bool {
    if items.is_empty() || !items[0].is_number() {
        return false;
    }

    *t = items[0].dtype();

    for it in &items[1..] {
        if !it.is_number() || it.dtype() != *t {
            return false;
        }
    }

    true
}

/// The members' keys when `v` is an object of at least one member.
fn keys_of(v: &Value) -> Option<Vec<Key>> {
    let m = v.members_ref()?;
    if m.is_empty() {
        return None;
    }

    Some(m.iter().map(|(k, _)| k.clone()).collect())
}

/// Whether `v` is an object with exactly these keys, in this order.
fn same_keys(v: &Value, keys: &[Key]) -> bool {
    let m = match v.as_object() {
        Ok(m) => m,
        Err(_) => return false,
    };

    if m.len() != keys.len() {
        return false;
    }

    m.iter().zip(keys.iter()).all(|((k, _), want)| k == want)
}

/// An integer column whose values have different integer types gets the smallest
/// type that holds them all; false when they do not fit one type or a value is
/// not an integer. `dt` is updated in place.
fn int_column(col: &[&Value], dt: &mut DType) -> bool {
    let mut mixed = false;
    let mut neg = false;
    let mut lo = 0i64;
    let mut hi = 0u64;

    for x in col {
        if x.is_null() {
            continue;
        }

        if !x.is_number() || !x.dtype().is_integer() {
            return x.is_ndarray(); // a one-element array: left to the checks below
        }

        mixed |= x.dtype() != *dt;

        if x.dtype().is_signed() && x.as_i64().unwrap_or(0) < 0 {
            neg = true;
            lo = lo.min(x.as_i64().unwrap_or(0));
        } else {
            let v = if x.dtype().is_signed() {
                x.as_i64().unwrap_or(0) as u64
            } else {
                x.as_u64().unwrap_or(0)
            };
            hi = hi.max(v);
        }
    }

    if !mixed {
        return true;
    }

    let i64max = i64::MAX as u64;

    if neg {
        if hi > i64max {
            return false;
        }

        let h = hi as i64;
        *dt = if lo >= -128 && h <= 127 {
            DType::Int8
        } else if lo >= -32768 && h <= 32767 {
            DType::Int16
        } else if lo >= i32::MIN as i64 && h <= i32::MAX as i64 {
            DType::Int32
        } else {
            DType::Int64
        };
    } else {
        *dt = if hi < 256 {
            DType::UInt8
        } else if hi < 32768 {
            DType::Int16
        } else if hi < 65536 {
            DType::UInt16
        } else if hi <= 2147483647 {
            DType::Int32
        } else if hi <= 4294967295 {
            DType::UInt32
        } else if hi <= i64max {
            DType::Int64
        } else {
            DType::UInt64
        };
    }

    true
}

/// `nb` bytes of `bits`, little-endian (the SoA payload byte order).
fn le(b: &mut Vec<u8>, bits: u64, nb: usize) {
    for k in 0..nb {
        b.push(((bits >> (8 * k)) & 0xFF) as u8);
    }
}

/// One number's bytes as element type `dt`, little-endian.
/// The bytes of a value that is an N-D array, or empty when it is not: the
/// writer checks the kind of every value of a column, and `as_ndarray` would
/// build a typed error — a formatted message — for the ones that are not.
fn nd_bytes(v: &Value) -> &[u8] {
    match v {
        Value::Nd(a) => a.bytes(),
        _ => &[],
    }
}

/// The bytes a string value holds, or empty when it is not a string: the same
/// reason as [`nd_bytes`].
fn str_bytes(v: &Value) -> &[u8] {
    match v {
        Value::String(s) | Value::BigNum(s) => s,
        _ => &[],
    }
}

fn num_bytes(b: &mut Vec<u8>, x: &Value, dt: DType) {
    if x.is_null() {
        b.extend(std::iter::repeat_n(0, dt.size()));
        return;
    }

    if let Value::Nd(a) = x {
        b.extend_from_slice(&a.bytes()[..dt.size()]);
        return;
    }

    let n = match x {
        Value::Number(n) => *n,
        _ => {
            b.extend(std::iter::repeat_n(0, dt.size()));
            return;
        }
    };

    match dt {
        DType::Half => le(b, f32_to_half(n.as_f64() as f32) as u64, 2),
        DType::Single => le(b, (n.as_f64() as f32).to_bits() as u64, 4),
        DType::Double => le(b, n.as_f64().to_bits(), 8),
        _ => {
            // an integer column may hold integers of other types; a negative one
            // is written in two's complement
            let v = if n.dtype().is_signed() {
                n.as_i64() as u64
            } else {
                n.as_u64()
            };
            le(b, v, dt.size());
        }
    }
}

/// Records of a list: flat objects (dims `{n}`) or a rectangular nesting of
/// lists of objects with every extent above 1 (row-major); `None` when it is
/// neither.
fn records_of(v: &Value) -> Option<(Vec<&Value>, Vec<u64>)> {
    let mut dims = Vec::new();
    let mut cur = v;

    // the extents along the first item of each level
    while cur.is_array() {
        let items = cur.items_ref()?;
        if items.len() < 2 {
            return None;
        }

        dims.push(items.len() as u64);
        cur = &items[0];
    }

    if !cur.is_object() {
        return None;
    }

    let mut recs = Vec::new();
    collect(v, &dims, 0, &mut recs)?;
    Some((recs, dims))
}

fn collect<'a>(v: &'a Value, dims: &[u64], level: usize, recs: &mut Vec<&'a Value>) -> Option<()> {
    if level == dims.len() {
        if !v.is_object() {
            return None;
        }

        recs.push(v);
        return Some(());
    }

    if !v.is_array() || v.size() != dims[level] as usize {
        return None;
    }

    let items = v.items_ref()?;
    for it in items {
        collect(it, dims, level + 1, recs)?;
    }

    Some(())
}

/// Whether the writer would store this list as a structure-of-arrays with these
/// options, as C++ `bjdata_soa_eligible`.
pub fn soa_eligible(v: &Value, o: &WriteOptions) -> bool {
    if !v.is_array() || v.size() < 2 || o.ubjson || o.soa == SoA::Off {
        return false;
    }

    let mut w = BjWriter::new(o, Vec::new(), None);
    w.soa(v)
}

/// Write a value as BJData or UBJSON and return the bytes.
///
/// # Errors
///
/// [`Error::Malformed`] for a value with no plain binary form: a complex N-D
/// array, or an extension written as UBJSON.
pub fn dump(v: &Value, o: &WriteOptions) -> Result<Vec<u8>> {
    // the writer's own buffer, returned as it is: a second copy into a fresh
    // Vec would double the work for a large payload
    Ok(build(v, o)?.cur)
}

/// Append a value's BJData or UBJSON encoding to `out`.
///
/// # Errors
///
/// As [`dump`]; `out` is left unchanged when the write fails.
pub fn dump_to(v: &Value, out: &mut Vec<u8>, o: &WriteOptions) -> Result<()> {
    out.extend_from_slice(&build(v, o)?.cur);
    Ok(())
}

/// Encode `v` into a fresh writer buffer, the padding and the value both in
/// place (C++ `dump_bjdata`'s body).
fn build<'a, 'v>(v: &'v Value, o: &'a WriteOptions) -> Result<BjWriter<'a, 'v>> {
    let mut w = BjWriter::new(o, Vec::new(), None);
    w.pad(w.payload_header(v));
    w.any(v)?;
    Ok(w)
}

/// Builds the document as [`build`] does, but leaves the top-level array's
/// payload out of the buffer (the writer's `defer_payload`): what comes back
/// holds the padding and the header only, and the caller writes the payload
/// straight from the array's memory to the output (C++ `save_bjdata_prefixed`
/// does the same, so a large array reaches the file once, not twice). The
/// caller must have checked the value is a plain top-level array whose payload
/// [`BjWriter::ndarray`] writes exactly once — any other shape would miss the
/// deferred payload from the buffer.
fn build_deferred<'a, 'v>(v: &'v Value, o: &'a WriteOptions) -> Result<BjWriter<'a, 'v>> {
    let mut w = BjWriter::new(o, Vec::new(), None);
    w.defer_payload = true;
    w.pad(w.payload_header(v));
    w.any(v)?;
    Ok(w)
}

/// The document's bytes minus a top-level array's payload — the alignment
/// padding and the header — for a caller that writes the payload straight from
/// the array's memory to the file (C++ `save_bjdata_prefixed`), so a large
/// array is copied once, not twice. The value must be a plain top-level array
/// in the order it is written; see `build_deferred`.
///
/// # Errors
///
/// As [`dump`].
pub fn dump_header_only(v: &Value, o: &WriteOptions) -> Result<Vec<u8>> {
    Ok(build_deferred(v, o)?.cur)
}

/// The bytes and the JSON-Mmap locators of a value (C++ `dump_bjdata` with
/// `WriteOptions::locate`): the document itself, every member of the top
/// level, every container of a root list, and the payload members of those
/// containers when large enough to be worth reading alone.
///
/// # Errors
///
/// As [`dump`].
pub fn dump_located(v: &Value, o: &WriteOptions) -> Result<(Vec<u8>, MmapTable)> {
    let mut loc = MmapTable::default();
    let cur = {
        let mut w = BjWriter::new(o, Vec::new(), Some(&mut loc));
        w.pad(w.payload_header(v));
        let a = w.at();
        w.any(v)?;
        let b = w.at();
        w.locate(b"$", a, b);
        w.cur
    }; // the writer ends here, and with it the borrow of the table

    Ok((cur, loc))
}

/// The document in pieces (C++ `save_bjdata_prefixed`'s writer): the
/// writer's own bytes, and large array payloads borrowed from `v` rather than
/// copied, so a caller writing a file sends each payload from the array's
/// memory once. Returns the pieces and the document's size; with `loc`, the
/// JSON-Mmap locators as [`dump_located`] records them.
///
/// # Errors
///
/// As [`dump`].
pub(crate) fn dump_pieces<'v>(
    v: &'v Value,
    o: &WriteOptions,
    loc: Option<&mut MmapTable>,
) -> Result<(Vec<Piece<'v>>, usize)> {
    let locate = loc.is_some();
    let mut w = BjWriter::new(o, Vec::new(), loc);
    w.pieces = Some(Vec::new());
    w.pad(w.payload_header(v));
    let a = w.at();
    w.any(v)?;
    let b = w.at();

    if locate {
        w.locate(b"$", a, b);
    }

    let mut pieces = w.pieces.take().unwrap_or_default();
    pieces.push(Piece::Own(std::mem::take(&mut w.cur)));
    Ok((pieces, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bjdata::{self, ReadOptions};
    use crate::value::Number;

    fn rd(p: &[u8]) -> Value {
        bjdata::parse(p, &ReadOptions::default()).expect("it parses")
    }

    fn rdu(p: &[u8]) -> Value {
        bjdata::parse(
            p,
            &ReadOptions {
                ubjson: true,
                ..Default::default()
            },
        )
        .expect("it parses")
    }

    fn d(v: &Value) -> Vec<u8> {
        dump(v, &WriteOptions::default()).expect("it writes")
    }

    fn dopt(v: &Value, o: &WriteOptions) -> Vec<u8> {
        dump(v, o).expect("it writes")
    }

    fn hex(b: &[u8]) -> String {
        b.iter()
            .map(|x| format!("{x:02x}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    // ---- the specification's N-D arrays ----

    fn spec_rm() -> Vec<u8> {
        let mut v = vec![
            b'[', b'$', b'U', b'#', b'[', b'$', b'U', b'#', b'U', 3, 2, 3, 4,
        ];
        v.extend([
            1, 9, 6, 0, 2, 9, 3, 1, 8, 0, 9, 6, 6, 4, 2, 7, 8, 5, 1, 2, 3, 3, 2, 6,
        ]);
        v
    }

    fn spec_cm() -> Vec<u8> {
        let mut v = vec![
            b'[', b'$', b'U', b'#', b'[', b'[', b'$', b'U', b'#', b'U', 3, 2, 3, 4, b']',
        ];
        v.extend([
            1, 6, 2, 8, 8, 3, 9, 4, 9, 5, 0, 3, 6, 2, 3, 1, 9, 2, 0, 7, 1, 2, 6, 6,
        ]);
        v
    }

    #[test]
    fn a_row_and_column_major_array_write_back_their_own_bytes() {
        let rm = spec_rm();
        let cm = spec_cm();
        let r = rd(&rm);
        let c = rd(&cm);

        assert!(r.is_ndarray() && r.as_ndarray().unwrap().order == Order::RowMajor);
        assert!(c.is_ndarray() && c.as_ndarray().unwrap().order == Order::ColMajor);
        assert_eq!(r.as_ndarray().unwrap().dims, vec![2, 3, 4]);
        assert_eq!(r, c); // the same array

        // written back: row-major as it was, column-major kept or converted
        assert_eq!(d(&r), rm, "row-major: {}", hex(&d(&r)));
        assert_eq!(d(&c), cm, "column-major: {}", hex(&d(&c)));

        let w = WriteOptions {
            keep_order: false,
            ..Default::default()
        };
        assert_eq!(dopt(&c, &w), rm, "keep_order=false converts to row-major");
    }

    #[test]
    fn a_typed_object_writes_as_it_was_read() {
        // {a:7, b:9} as uint8, the optimized {$U#U\x02 form
        let obj = vec![
            b'{', b'$', b'U', b'#', b'U', 2, b'U', 1, b'a', 7, b'U', 1, b'b', 9,
        ];
        let o = rd(&obj);
        assert!(o.is_object() && o.size() == 2);
        assert_eq!(o.at("b").unwrap().as_i64().unwrap(), 9);
        assert_eq!(o.at("b").unwrap().dtype(), DType::UInt8);

        let w = WriteOptions {
            typed_objects: true,
            ..Default::default()
        };
        assert_eq!(dopt(&o, &w), obj);
    }

    // ---- scalars, strings, and the small markers ----

    #[test]
    fn a_single_character_ascii_string_is_a_char() {
        assert_eq!(d(&Value::string("x")), vec![b'C', b'x']);
        assert_eq!(d(&Value::string("ab")), vec![b'S', b'U', 2, b'a', b'b']);
        // a multi-byte or non-ASCII character is an S even when one character
        assert_eq!(d(&Value::string("é")), vec![b'S', b'U', 2, 0xC3, 0xA9]);
    }

    #[test]
    fn the_scalars_write_their_markers() {
        assert_eq!(d(&Value::Null), vec![b'Z']);
        assert_eq!(d(&Value::Bool(true)), vec![b'T']);
        assert_eq!(d(&Value::Bool(false)), vec![b'F']);
        assert_eq!(d(&Value::integer(-2, DType::Int8)), vec![b'i', 0xFE]);
        assert_eq!(d(&Value::uinteger(255, DType::UInt8)), vec![b'U', 0xFF]);
        assert_eq!(d(&Value::uinteger(7, DType::Byte)), vec![b'B', 7]);
        assert_eq!(
            d(&Value::integer(-1, DType::Int32)),
            vec![b'l', 0xFF, 0xFF, 0xFF, 0xFF]
        );
        let mut u64max = vec![b'M'];
        u64max.extend([0xFF; 8]);
        assert_eq!(d(&Value::uinteger(u64::MAX, DType::UInt64)), u64max);
        assert_eq!(
            d(&Value::bignum("1.5")),
            vec![b'H', b'U', 3, b'1', b'.', b'5']
        );
        // an extension: E, the type id as a count, the length as a count, the bytes
        assert_eq!(
            d(&Value::extension(300, vec![1, 1])),
            vec![b'E', b'u', 0x2C, 0x01, b'U', 2, 1, 1]
        );
    }

    #[test]
    fn a_number_keeps_its_element_type_unless_compact() {
        // a double 1.5 writes as D and its bits
        let v = Value::Number(Number::float(1.5, DType::Double));
        assert_eq!(d(&v)[0], b'D');

        // compact: an integer-valued number takes the smallest type (3 fits U)
        let w = WriteOptions {
            compact: true,
            ..Default::default()
        };
        let c = Value::Number(Number::float(3.0, DType::Double));
        assert_eq!(dopt(&c, &w), vec![b'U', 3]);
        // a negative one takes the signed type, and 70000 needs 32 bits
        let neg = Value::Number(Number::float(-3.0, DType::Double));
        assert_eq!(dopt(&neg, &w), vec![b'i', 0xFD]);
        let big = Value::uinteger(70000, DType::UInt64);
        assert_eq!(dopt(&big, &w), vec![b'm', 0x70, 0x11, 0x01, 0x00]); // 70000 = 0x11170
                                                                        // a value past 2^64 has no integer type: its decimal text
        let huge = Value::Number(Number::float(1e30, DType::Double));
        let t = dopt(&huge, &w);
        assert_eq!(t[0], b'H');
    }

    // ---- structure-of-arrays ----

    #[test]
    fn a_vector_field_writes_as_element_columns_and_back() {
        // {id:U, v:[UUU]} records, read from the interleaved form
        let s3 = "{U\x02idUU\x01v[UUU]}";
        let mut interaved = format!("[${s3}#U\x02").into_bytes();
        interaved.extend([0x01, 0x0B, 0x0C, 0x0D, 0x02, 0x15, 0x16, 0x17]);
        let rec = rd(&interaved);

        // the expected columnar bytes: {$ + schema + #U\x02 + the columns, where
        // the id column is (01 02) and each element of v is a column of its own
        let mut col = vec![b'{', b'$'];
        col.extend(s3.bytes());
        col.extend([b'#', b'U', 2]);
        col.extend([0x01, 0x02, 0x0B, 0x15, 0x0C, 0x16, 0x0D, 0x17]);

        let w = WriteOptions {
            soa: SoA::Column,
            ..Default::default()
        };
        let out = dopt(&rec, &w);
        assert_eq!(out, col, "columnar: {}", hex(&out));
        assert_eq!(rd(&out), rec);

        let w = WriteOptions {
            soa: SoA::Row,
            ..Default::default()
        };
        assert_eq!(dopt(&rec, &w), interaved, "row keeps the interleaving");
    }

    #[test]
    fn a_text_field_with_a_null_stays_a_list_of_objects() {
        let somenull = Value::list(vec![
            Value::map(vec![("s", Value::string("a"))]),
            Value::map(vec![("s", Value::Null)]),
        ]);
        let allnull = Value::list(vec![
            Value::map(vec![("z", Value::Null)]),
            Value::map(vec![("z", Value::Null)]),
        ]);

        for v in [&somenull, &allnull] {
            assert!(!soa_eligible(v, &WriteOptions::default()));
            let b = d(v);
            let back = rd(&b);
            // it came back as a list of objects, not structure-of-arrays
            assert!(back.is_array() && back.size() == 2);
            assert!(back.index(1).unwrap().is_object());
        }
    }

    #[test]
    fn an_integer_column_takes_the_smallest_type_holding_them_all() {
        let types = [DType::UInt8, DType::Int16, DType::UInt16, DType::Int32];
        let vals = [7i64, -300, 60000, -2000000000];
        let mut recs = Vec::new();

        for k in 0..4 {
            recs.push(Value::map(vec![
                ("n", Value::integer(vals[k], types[k])),
                (
                    "x",
                    Value::Number(Number::float(0.5 * k as f64, DType::Double)),
                ),
            ]));
        }

        let list = Value::list(recs);
        assert!(soa_eligible(&list, &WriteOptions::default()));

        for soa in [SoA::Column, SoA::Row] {
            let o = WriteOptions {
                soa,
                ..Default::default()
            };
            let b = dopt(&list, &o);
            assert!(b.len() > 2 && (b[0] == b'[' || b[0] == b'{'));
            let back = rd(&b);
            assert_eq!(back.size(), 4);

            for (k, v) in vals.iter().enumerate() {
                let n = back.index(k).unwrap().at("n").unwrap();
                assert_eq!(n.as_i64().unwrap(), *v);
                assert_eq!(n.dtype(), DType::Int32, "record {k} took the common type");
            }
        }

        // a negative value beside one above INT64_MAX: no common type
        let wide = Value::list(vec![
            Value::map(vec![("n", Value::integer(-1, DType::Int8))]),
            Value::map(vec![("n", Value::uinteger(1u64 << 63, DType::UInt64))]),
        ]);
        assert!(!soa_eligible(&wide, &WriteOptions::default()));
    }

    #[test]
    fn the_integer_column_ladder_picks_the_smallest_type() {
        // the non-negative ladder: 300 beside a uint8 takes int16, 70000 uint16,
        // 3 billion int32, 5 billion uint32, past int64 uint64
        let cases: Vec<(Vec<u64>, DType)> = vec![
            (vec![7, 300], DType::Int16),
            (vec![7, 40000], DType::UInt16),
            (vec![7, 70000], DType::Int32),
            (vec![7, 2_000_000_000], DType::Int32),
            (vec![7, 3_000_000_000], DType::UInt32),
            (vec![7, 1u64 << 40], DType::Int64),
            (vec![7, u64::MAX], DType::UInt64),
        ];

        for (vals, want) in cases {
            let recs: Vec<Value> = vals
                .iter()
                .map(|v| {
                    Value::map(vec![(
                        "n",
                        Value::uinteger(
                            *v,
                            if *v <= 255 {
                                DType::UInt8
                            } else {
                                DType::UInt64
                            },
                        ),
                    )])
                })
                .collect();
            let list = Value::list(recs);
            assert!(soa_eligible(&list, &WriteOptions::default()));

            let b = d(&list);
            let back = rd(&b);
            for (i, v) in vals.iter().enumerate() {
                let n = back.index(i).unwrap().at("n").unwrap();
                assert_eq!(n.dtype(), want, "{vals:?} took {:?}", want.name());
                assert_eq!(n.as_u64().unwrap(), *v);
            }
        }

        // the signed ladder: -300 beside a uint8 takes int16, -3 billion int32
        let mixed = Value::list(vec![
            Value::map(vec![("n", Value::integer(-300, DType::Int16))]),
            Value::map(vec![("n", Value::integer(7, DType::UInt8))]),
        ]);
        let back = rd(&d(&mixed));
        assert_eq!(
            back.index(0).unwrap().at("n").unwrap().dtype(),
            DType::Int16
        );

        // a float beside integers: no common type, the records stay objects
        let flt = Value::list(vec![
            Value::map(vec![("n", Value::integer(1, DType::UInt8))]),
            Value::map(vec![(
                "n",
                Value::Number(Number::float(0.5, DType::Double)),
            )]),
        ]);
        assert!(!soa_eligible(&flt, &WriteOptions::default()));
    }

    #[test]
    fn a_logical_field_writes_as_letters_and_back() {
        let recs = Value::list(vec![
            Value::map(vec![("b", Value::Bool(true))]),
            Value::map(vec![("b", Value::Bool(false))]),
            Value::map(vec![("b", Value::Null)]),
        ]);
        assert!(soa_eligible(&recs, &WriteOptions::default()));

        let out = d(&recs);
        // {$ + the schema {T for the logical field + #U\x03 + the column T F F
        assert_eq!(out[0], b'{');
        assert_eq!(out[1], b'$');
        let back = rd(&out);
        assert_eq!(back.size(), 3);
        assert!(back.index(0).unwrap().at("b").unwrap().as_bool().unwrap());
        assert!(!back.index(1).unwrap().at("b").unwrap().as_bool().unwrap());
        // the null came back as a false letter, the only form a logical has
        assert!(!back.index(2).unwrap().at("b").unwrap().as_bool().unwrap());

        // row keeps the records interleaved
        let w = WriteOptions {
            soa: SoA::Row,
            ..Default::default()
        };
        assert_eq!(dopt(&recs, &w)[0], b'[');
    }

    #[test]
    fn a_boolean_vector_field_writes_as_letters_and_back() {
        let mk = |vals: [u8; 2]| {
            let mut a = NdArray::make(DType::Bool, &[2], Order::RowMajor, false).unwrap();
            a.bytes_mut()[..2].copy_from_slice(&vals);
            Value::nd(a)
        };
        let recs = Value::list(vec![
            Value::map(vec![("b", mk([1, 0]))]),
            Value::map(vec![("b", mk([0, 1]))]),
            Value::map(vec![("b", Value::Null)]),
        ]);
        assert!(soa_eligible(&recs, &WriteOptions::default()));

        let out = d(&recs);
        let back = rd(&out);
        assert_eq!(back.size(), 3);
        // the null vector wrote two false letters
        let b2 = back.index(2).unwrap().at("b").unwrap();
        assert!(b2.is_ndarray());
        assert_eq!(b2.as_ndarray().unwrap().bytes()[0], 0);
        assert_eq!(b2.as_ndarray().unwrap().bytes()[1], 0);
    }

    #[test]
    fn a_number_field_takes_zero_bytes_for_a_null() {
        let recs = Value::list(vec![
            Value::map(vec![("n", Value::integer(7, DType::UInt8))]),
            Value::map(vec![("n", Value::Null)]),
        ]);
        assert!(soa_eligible(&recs, &WriteOptions::default()));

        let out = d(&recs);
        let back = rd(&out);
        assert_eq!(back.index(0).unwrap().at("n").unwrap().as_i64().unwrap(), 7);
        // the null slot reads back as a zero of the column type
        let n = back.index(1).unwrap().at("n").unwrap();
        assert!(n.is_null() || n.as_i64().unwrap() == 0);
    }

    #[test]
    fn a_text_field_becomes_a_dictionary_fixed_or_offset_column() {
        let rec = |s: &str| Value::map(vec![("s", Value::string(s))]);

        // two values among four records: a dictionary of two, one index byte each
        let dict = Value::list(vec![rec("alpha"), rec("beta"), rec("alpha"), rec("beta")]);
        let out = d(&dict);
        assert!(soa_eligible(&dict, &WriteOptions::default()));
        let back = rd(&out);
        for (i, want) in ["alpha", "beta", "alpha", "beta"].iter().enumerate() {
            assert_eq!(
                back.index(i).unwrap().at("s").unwrap().as_str().unwrap(),
                *want
            );
        }

        // four different values: a fixed column of the longest, null-padded
        let fixed = Value::list(vec![rec("a"), rec("bb"), rec("ccc"), rec("dddd")]);
        let out = d(&fixed);
        let back = rd(&out);
        for (i, want) in ["a", "bb", "ccc", "dddd"].iter().enumerate() {
            assert_eq!(
                back.index(i).unwrap().at("s").unwrap().as_str().unwrap(),
                *want
            );
        }

        // soa_threshold 0 forces the offset form: indices plus one table
        let w = WriteOptions {
            soa_threshold: 0.0,
            ..Default::default()
        };
        let out = dopt(&fixed, &w);
        let back = rd(&out);
        for (i, want) in ["a", "bb", "ccc", "dddd"].iter().enumerate() {
            assert_eq!(
                back.index(i).unwrap().at("s").unwrap().as_str().unwrap(),
                *want
            );
        }

        // a value past 255 bytes also forces the offset form
        let long = "x".repeat(300);
        let wide = Value::list(vec![rec(&long), rec("short")]);
        let out = d(&wide);
        let back = rd(&out);
        assert_eq!(
            back.index(0).unwrap().at("s").unwrap().as_str().unwrap(),
            long,
            "hex: {}",
            hex(&out)
        );
    }

    #[test]
    fn an_object_field_becomes_a_nested_schema() {
        let rec = |x: i64| {
            Value::map(vec![(
                "p",
                Value::map(vec![("x", Value::integer(x, DType::UInt8))]),
            )])
        };
        let recs = Value::list(vec![rec(1), rec(2)]);
        assert!(soa_eligible(&recs, &WriteOptions::default()));

        let out = d(&recs);
        let back = rd(&out);
        assert_eq!(
            back.index(0)
                .unwrap()
                .at("p")
                .unwrap()
                .at("x")
                .unwrap()
                .as_i64()
                .unwrap(),
            1
        );
        assert_eq!(
            back.index(1)
                .unwrap()
                .at("p")
                .unwrap()
                .at("x")
                .unwrap()
                .as_i64()
                .unwrap(),
            2
        );

        // row interleaves the members per record
        let w = WriteOptions {
            soa: SoA::Row,
            ..Default::default()
        };
        let out = dopt(&recs, &w);
        let back = rd(&out);
        assert_eq!(
            back.index(0)
                .unwrap()
                .at("p")
                .unwrap()
                .at("x")
                .unwrap()
                .as_i64()
                .unwrap(),
            1
        );

        // members with different keys: no nested schema, the records stay objects
        let bad = Value::list(vec![
            Value::map(vec![(
                "p",
                Value::map(vec![("x", Value::integer(1, DType::UInt8))]),
            )]),
            Value::map(vec![(
                "p",
                Value::map(vec![("y", Value::integer(2, DType::UInt8))]),
            )]),
        ]);
        assert!(!soa_eligible(&bad, &WriteOptions::default()));
    }

    #[test]
    fn nested_records_write_their_dimensions() {
        // a rectangular nesting of records: the dims go between # and the columns
        let rec = |x: i64| Value::map(vec![("x", Value::integer(x, DType::UInt8))]);
        let nested = Value::list(vec![
            Value::list(vec![rec(1), rec(2)]),
            Value::list(vec![rec(3), rec(4)]),
        ]);
        assert!(soa_eligible(&nested, &WriteOptions::default()));

        let out = d(&nested);
        // the dimension list [$U#U\x02 U\x02 U\x02 after the #
        assert_eq!(out[0], b'{');
        let back = rd(&out);
        assert_eq!(back.size(), 2);
        assert_eq!(
            back.index(1)
                .unwrap()
                .index(0)
                .unwrap()
                .at("x")
                .unwrap()
                .as_i64()
                .unwrap(),
            3
        );

        // a ragged nesting is not records: the lists stay as they are
        let ragged = Value::list(vec![
            Value::list(vec![rec(1), rec(2)]),
            Value::list(vec![rec(3)]),
        ]);
        assert!(!soa_eligible(&ragged, &WriteOptions::default()));
    }

    #[test]
    fn records_that_do_not_qualify_stay_lists_of_objects() {
        // different keys between the records
        let diff = Value::list(vec![
            Value::map(vec![("a", Value::integer(1, DType::UInt8))]),
            Value::map(vec![("b", Value::integer(2, DType::UInt8))]),
        ]);
        assert!(!soa_eligible(&diff, &WriteOptions::default()));

        // an empty object: no keys to build a schema from
        let empty = Value::list(vec![Value::object(), Value::object()]);
        assert!(!soa_eligible(&empty, &WriteOptions::default()));

        // a list whose items are not objects: not records either
        let nums = Value::list(vec![
            Value::integer(1, DType::UInt8),
            Value::integer(2, DType::UInt8),
        ]);
        assert!(!soa_eligible(&nums, &WriteOptions::default()));
    }

    #[test]
    fn only_marked_records_become_soa_under_records_only() {
        // two objects of one key set: records by shape, as a struct array's are
        let rec = |x: i64| Value::map(vec![("x", Value::integer(x, DType::UInt8))]);
        let objs = vec![rec(1), rec(2), rec(3)];

        // under soa_records_only the mark decides: a marked list is written as a
        // structure-of-arrays (a column list opens with `{`), an unmarked one of
        // the very same objects stays a plain list (`[`) — this is the difference
        // between a struct array's records and a cell's list of objects
        let o = WriteOptions {
            soa_records_only: true,
            ..Default::default()
        };

        let marked = Value::records(objs.clone());
        assert!(marked.is_records());
        assert_eq!(dopt(&marked, &o)[0], b'{', "a marked records list is SoA");

        let plain = Value::list(objs);
        assert!(!plain.is_records());
        assert_eq!(dopt(&plain, &o)[0], b'[', "an unmarked list stays a list");

        // without soa_records_only the shape decides: both become SoA
        let any = WriteOptions::default();
        assert_eq!(dopt(&Value::records(vec![rec(1), rec(2)]), &any)[0], b'{');
        assert_eq!(dopt(&Value::list(vec![rec(1), rec(2)]), &any)[0], b'{');

        // the mark survives a read-back round trip's value, and set_records toggles
        let mut v = Value::list(vec![rec(1), rec(2)]);
        assert!(!v.is_records());
        v.set_records(true);
        assert!(v.is_records());
        v.set_records(false);
        assert!(!v.is_records());
        // a non-list is left alone by set_records
        let mut n = Value::integer(7, DType::UInt8);
        n.set_records(true);
        assert!(!n.is_records());
    }

    // ---- UBJSON ----

    #[test]
    fn ubjson_writes_big_endian_and_lacks_the_bjdata_only_markers() {
        let w = WriteOptions {
            ubjson: true,
            ..Default::default()
        };
        let mut arr = Value::array();
        arr.push(Value::uinteger(40000, DType::UInt16));
        arr.push(Value::Number(Number::float(0.5, DType::Half)));
        arr.push(Value::uinteger(1u64 << 63, DType::UInt64));

        let out = dopt(&arr, &w);
        // a uint16 writes as a 2-byte signed 'l', a half as a single 'd', and a
        // uint64 beyond int64 as its decimal text; never the BJData-only u or h
        let back = rdu(&out);
        assert_eq!(back.index(0).unwrap().as_i64().unwrap(), 40000);
        assert_eq!(back.index(1).unwrap().as_double().unwrap(), 0.5);
        assert!(back.index(2).unwrap().is_bignum());
        assert_eq!(
            back.index(2).unwrap().as_bytes().unwrap(),
            b"9223372036854775808"
        );

        // the markers present are only the UBJSON ones
        for m in *b"uhMB" {
            assert!(
                !out.contains(&m),
                "UBJSON must not write the marker {}",
                m as char
            );
        }
        // and it begins with the list opener
        assert_eq!(out[0], b'[');
    }

    #[test]
    fn a_ubjson_nd_array_writes_as_nested_typed_rows() {
        let mut a = NdArray::make(DType::Int32, &[2, 2], Order::RowMajor, false).unwrap();
        let mv: Vec<u8> = [1i32, 2, 3, 4]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        a.bytes_mut()[..16].copy_from_slice(&mv);

        let w = WriteOptions {
            ubjson: true,
            ..Default::default()
        };
        let out = dopt(&Value::nd(a), &w);
        let nested = rdu(&out);
        assert!(nested.is_array() && nested.size() == 2);
        // each row is a typed array; the second holds [3, 4]
        let row1 = nested.index(1).unwrap().as_ndarray().unwrap();
        assert_eq!(row1.dtype, DType::Int32);
        assert_eq!(row1.get(0), 3.0);
        assert_eq!(row1.get(1), 4.0);
    }

    #[test]
    fn a_ubjson_vector_array_converts_to_the_markers_it_has() {
        // UBJSON has no uint16, so the rows of a uint16 array write as int32
        let mut a = NdArray::make(DType::UInt16, &[2, 2], Order::RowMajor, false).unwrap();
        for (i, v) in [1u16, 2, 3, 4].iter().enumerate() {
            a.bytes_mut()[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }

        let w = WriteOptions {
            ubjson: true,
            ..Default::default()
        };
        let out = dopt(&Value::nd(a), &w);
        let back = rdu(&out);
        assert!(back.is_array() && back.size() == 2);
        let row0 = back.index(0).unwrap().as_ndarray().unwrap();
        assert_eq!(row0.get(0), 1.0);
        assert_eq!(row0.get(1), 2.0);
        let row1 = back.index(1).unwrap().as_ndarray().unwrap();
        assert_eq!(row1.get(0), 3.0);
        assert_eq!(row1.get(1), 4.0);
    }

    #[test]
    fn a_ubjson_one_dimensional_array_writes_as_one_typed_row() {
        let mut a = NdArray::make(DType::Int32, &[3], Order::RowMajor, false).unwrap();
        for (i, v) in [7i32, -8, 9].iter().enumerate() {
            a.bytes_mut()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }

        let w = WriteOptions {
            ubjson: true,
            ..Default::default()
        };
        let out = dopt(&Value::nd(a), &w);
        // [$l#U\x03 then the 12 bytes, no nesting
        assert_eq!(&out[0..4], b"[$l#");
        let back = rdu(&out);
        assert!(back.is_ndarray());
        assert_eq!(back.as_ndarray().unwrap().dims, vec![3]);
        assert_eq!(back.as_ndarray().unwrap().get(1), -8.0);
    }

    // ---- compact arrays, one-element vectors, booleans, alignment ----

    #[test]
    fn a_compact_array_takes_the_smallest_type_holding_its_values() {
        let w = WriteOptions {
            compact: true,
            ..Default::default()
        };

        // int32 {1, -2, 300, -30000} fits int16
        let mut a = NdArray::make(DType::Int32, &[2, 2], Order::RowMajor, false).unwrap();
        for (i, v) in [1i32, -2, 300, -30000].iter().enumerate() {
            a.bytes_mut()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let out = dopt(&Value::nd(a), &w);
        // jdai's markers: i is int8, I is int16, l is int32, L is int64
        assert_eq!(&out[0..3], b"[$I");
        let back = rd(&out);
        let got = back.as_ndarray().unwrap();
        assert_eq!(got.dtype, DType::Int16);
        for (i, v) in [1i32, -2, 300, -30000].iter().enumerate() {
            assert_eq!(got.get(i), *v as f64);
        }

        // a double of whole numbers takes the smallest type too: {1, -2, 3}
        // fits int8, the signed one-byte marker
        let mut f = NdArray::make(DType::Double, &[3], Order::RowMajor, false).unwrap();
        for (i, v) in [1.0f64, -2.0, 3.0].iter().enumerate() {
            f.bytes_mut()[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        let out = dopt(&Value::nd(f), &w);
        assert_eq!(out[2], b'i');
        assert_eq!(rd(&out).as_ndarray().unwrap().dtype, DType::Int8);

        // a double that is not whole keeps its own type
        let mut g = NdArray::make(DType::Double, &[2], Order::RowMajor, false).unwrap();
        for (i, v) in [1.5f64, 2.5].iter().enumerate() {
            g.bytes_mut()[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        let out = dopt(&Value::nd(g), &w);
        assert_eq!(out[2], b'D');

        // a one-element vector writes as a scalar: 1e19 is whole and fits a
        // uint64, so it takes the M marker and its u64 bits
        let mut h = NdArray::make(DType::Double, &[1], Order::RowMajor, false).unwrap();
        h.bytes_mut()[..8].copy_from_slice(&1e19f64.to_le_bytes());
        let out = dopt(&Value::nd(h), &w);
        assert_eq!(out[0], b'M');
        assert_eq!(&out[1..9], &(1e19f64 as u64).to_le_bytes(), "1e19 as u64");

        // a double past 2^64 saturates to its decimal text instead
        let mut huge = NdArray::make(DType::Double, &[1], Order::RowMajor, false).unwrap();
        huge.bytes_mut()[..8].copy_from_slice(&1e30f64.to_le_bytes());
        let out = dopt(&Value::nd(huge), &w);
        assert_eq!(out[0], b'H');

        // a boolean array compacts to bytes
        let mut bo = NdArray::make(DType::Bool, &[2], Order::RowMajor, false).unwrap();
        bo.bytes_mut()[..2].copy_from_slice(&[1, 0]);
        let out = dopt(&Value::nd(bo), &w);
        assert_eq!(out[2], b'U');
    }

    #[test]
    fn a_one_element_compact_array_writes_as_a_scalar() {
        // jsonlab writes a one-element vector as a scalar when compact
        let w = WriteOptions {
            compact: true,
            ..Default::default()
        };
        let mut a = NdArray::make(DType::Int32, &[1], Order::RowMajor, false).unwrap();
        a.bytes_mut()[..4].copy_from_slice(&5i32.to_le_bytes());
        // the one element writes as a compact scalar: U 5
        assert_eq!(dopt(&Value::nd(a.clone()), &w), vec![b'U', 5]);

        // without compact it is a one-element typed array
        let out = d(&Value::nd(a));
        assert_eq!(&out[0..4], b"[$l#");
    }

    #[test]
    fn a_one_dimensional_array_writes_its_length_alone() {
        let a = NdArray::make(DType::Int32, &[4], Order::RowMajor, false).unwrap();
        let out = d(&Value::nd(a));
        // [$l#U\x04 then the 16 bytes
        assert_eq!(&out[0..4], b"[$l#");
        assert_eq!(out[4], b'U');
        assert_eq!(out[5], 4);
        let back = rd(&out);
        assert_eq!(back.as_ndarray().unwrap().dims, vec![4]);
    }

    #[test]
    fn a_one_dimensional_boolean_array_writes_letters() {
        let mut a = NdArray::make(DType::Bool, &[3], Order::RowMajor, false).unwrap();
        a.bytes_mut()[..3].copy_from_slice(&[1, 0, 1]);
        assert_eq!(d(&Value::nd(a)), vec![b'[', b'T', b'F', b'T', b']']);
    }

    #[test]
    fn an_aligned_array_member_is_padded_before_its_header() {
        // an array under an aligned member is padded so its payload starts
        // on an 8-byte boundary
        let w = WriteOptions {
            align: 8,
            ..Default::default()
        };
        let mut doc = Value::object();
        doc.set(
            "k",
            Value::nd(NdArray::make(DType::UInt8, &[3], Order::RowMajor, false).unwrap()),
        );
        let out = dopt(&doc, &w);
        // { + 6 bytes of N padding + the key + [$U#U\x03 + the 3 bytes: the
        // payload of an aligned member starts on an 8-byte boundary (byte 16)
        assert_eq!(out[0], b'{');
        assert!(
            out[1..7].iter().all(|&x| x == b'N'),
            "padding: {}",
            hex(&out)
        );
        assert_eq!(out[7], b'U');
        assert_eq!(out[8], 1);
        assert_eq!(out[9], b'k');
        assert_eq!(&out[10..14], b"[$U#");
        assert_eq!(out.len(), 20); // { + 6N + U 1 k + [$U#U\x03 + 3 bytes + }

        // an annotation member is never aligned
        let mut doc = Value::object();
        doc.set("_ArrayType_", Value::string("uint8"));
        let out = dopt(&doc, &w);
        // { + the key count + the key, no padding
        assert_eq!(out[0], b'{');
        assert_eq!(out[1], b'U');
        assert_eq!(out[3], b'_');
    }

    // ---- a whole document round-trips ----

    #[test]
    fn a_document_of_every_kind_round_trips() {
        let mut doc = Value::object();
        doc.set("null", Value::Null);
        doc.set("t", Value::Bool(true));
        doc.set("i8", Value::integer(-100, DType::Int8));
        doc.set("u64", Value::uinteger(u64::MAX, DType::UInt64));
        doc.set("half", Value::Number(Number::float(1.5, DType::Half)));
        doc.set("single", Value::Number(Number::float(-0.25, DType::Single)));
        doc.set(
            "double",
            Value::Number(Number::float(1e-300, DType::Double)),
        );
        doc.set("text", Value::string("héllo"));
        doc.set("c", Value::string("x"));
        doc.set("empty", Value::string(""));
        doc.set("big", Value::bignum("123456789012345678901234567890"));
        doc.set("ext", Value::extension(300, vec![1; 5]));
        doc.set("list", Value::array());
        doc.set("obj", Value::object());

        // an N-D array of every element type that has a typed form (Char is text,
        // Bool has none, and a Half must not hold a NaN, which compares unequal)
        for t in DType::all() {
            if matches!(t, DType::Char | DType::Bool | DType::Half) {
                continue;
            }

            let mut a = NdArray::make(t, &[3, 2], Order::RowMajor, false).unwrap();
            for (i, b) in a.bytes_mut().iter_mut().enumerate() {
                *b = (i % 251) as u8;
            }
            doc.set(&format!("nd_{}", t.name()), Value::nd(a));
        }

        // a boolean array comes back as nested lists (no typed form)
        let mut bo = NdArray::make(DType::Bool, &[2, 3], Order::RowMajor, false).unwrap();
        for k in 0..6 {
            bo.bytes_mut()[k] = (k % 2) as u8;
        }
        doc.set("bools", Value::nd(bo));

        let bytes = d(&doc);
        let back = rd(&bytes);

        for (k, want) in doc.as_object().unwrap() {
            let got = back
                .get_key(k)
                .unwrap_or_else(|| panic!("member {k} is missing"));
            if k == "bools" {
                // booleans read back as lists of booleans
                assert!(got.is_array());
                continue;
            }
            assert_eq!(got, want, "member {k} differs");
        }
    }

    // ---- the option surface ----

    #[test]
    fn the_options_change_the_encoding() {
        // a list of numbers collapses to a typed array at typed_list_min
        let nums = Value::list(vec![
            Value::integer(1, DType::Int32),
            Value::integer(2, DType::Int32),
            Value::integer(3, DType::Int32),
        ]);

        let off = WriteOptions {
            typed_list_min: 0,
            ..Default::default()
        };
        assert_eq!(
            dopt(&nums, &off),
            vec![b'[', b'l', 1, 0, 0, 0, b'l', 2, 0, 0, 0, b'l', 3, 0, 0, 0, b']']
        );

        // default typed_list_min = 2: a typed array [$l#n, no closing bracket
        assert_eq!(
            d(&nums),
            vec![b'[', b'$', b'l', b'#', b'U', 3, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]
        );

        // SoA off keeps the objects as a list of objects
        let recs = Value::list(vec![
            Value::map(vec![("a", Value::integer(1, DType::UInt8))]),
            Value::map(vec![("a", Value::integer(2, DType::UInt8))]),
        ]);
        let soaoff = WriteOptions {
            soa: SoA::Off,
            ..Default::default()
        };
        let out = dopt(&recs, &soaoff);
        assert_eq!(out[0], b'[');
        assert!(!soa_eligible(&recs, &soaoff));

        // with SoA on (the default) the same list becomes structure-of-arrays
        let soa = d(&recs);
        assert_eq!(soa[0], b'{');
        assert_eq!(soa[1], b'$');
    }

    #[test]
    fn a_complex_array_has_no_plain_form() {
        let a = NdArray::make(DType::Double, &[2], Order::RowMajor, true).unwrap();
        let e = dump(&Value::nd(a), &WriteOptions::default()).unwrap_err();
        assert!(e.to_string().contains("complex"));
    }

    #[test]
    fn an_extension_has_no_ubjson_form() {
        let w = WriteOptions {
            ubjson: true,
            ..Default::default()
        };
        let e = dump(&Value::extension(1, vec![0]), &w).unwrap_err();
        assert!(e.to_string().contains("UBJSON"));
    }

    #[test]
    fn dump_to_leaves_its_output_unchanged_when_the_write_fails() {
        let a = NdArray::make(DType::Double, &[2], Order::RowMajor, true).unwrap();
        let mut out = vec![b'X'];
        let e = dump_to(&Value::nd(a), &mut out, &WriteOptions::default()).unwrap_err();
        assert!(e.to_string().contains("complex"));
        assert_eq!(out, vec![b'X']);
    }

    #[test]
    fn the_hex_helper_shows_bytes() {
        assert_eq!(hex(&[0x0A, 0xFF]), "0a ff");
        assert_eq!(hex(&[]), "");
    }

    #[test]
    fn the_marker_tables_agree_with_cpp() {
        assert_eq!(marker_bytes(b'U'), 1);
        assert_eq!(marker_bytes(b'i'), 1);
        assert_eq!(marker_bytes(b'u'), 2);
        assert_eq!(marker_bytes(b'I'), 2);
        assert_eq!(marker_bytes(b'm'), 4);
        assert_eq!(marker_bytes(b'l'), 4);
        assert_eq!(marker_bytes(b'M'), 8);
        assert_eq!(marker_bytes(b'L'), 8);

        assert_eq!(count_marker(255, false), b'U');
        assert_eq!(count_marker(256, false), b'u');
        assert_eq!(count_marker(65536, false), b'm');
        assert_eq!(count_marker(1 << 32, false), b'M');
        assert_eq!(count_marker(256, true), b'I');
        assert_eq!(count_marker(32768, true), b'l');
        assert_eq!(count_marker(1 << 31, true), b'L');

        assert_eq!(min_uint(255), b'U');
        assert_eq!(min_uint(256), b'u');
        assert_eq!(min_uint(65536), b'm');
        assert_eq!(min_uint(1 << 32), b'M');
    }

    #[test]
    fn the_smallest_integer_type_covers_the_range() {
        // a small nonnegative fits the unsigned 8-bit type in either table
        assert_eq!(smallest(false, 5, false, 5, false), Some(b'U'));
        assert_eq!(smallest(false, 5, false, 5, true), Some(b'U'));
        // a negative one needs the signed type
        assert_eq!(smallest(true, 5, true, 5, false), Some(b'i'));
        assert_eq!(smallest(true, 5, true, 5, true), Some(b'i'));
        // 300 fits a u16; 70000 does not, so it needs 32 bits
        assert_eq!(smallest(false, 300, false, 300, false), Some(b'u'));
        assert_eq!(smallest(false, 300, false, 300, true), Some(b'I'));
        assert_eq!(smallest(false, 70000, false, 70000, false), Some(b'm'));
        assert_eq!(smallest(false, 1 << 20, false, 1 << 20, false), Some(b'm'));
        assert_eq!(
            smallest(false, 1u64 << 40, false, 1u64 << 40, false),
            Some(b'M')
        );
        // a negative beside one above INT64_MAX has no common integer type
        assert_eq!(smallest(true, 1, false, 1u64 << 63, false), None);
        // but a negative beside one that fits int64 does, as the 64-bit signed type
        assert_eq!(smallest(true, 1, false, i64::MAX as u64, false), Some(b'L'));
    }

    #[test]
    fn aligned_members_skip_the_jdata_annotations() {
        assert!(aligned_member(b"a"));
        assert!(aligned_member(b"_ArrayData_"));
        assert!(!aligned_member(b"_ArrayType_"));
        assert!(!aligned_member(b"_ArraySize_"));
        assert!(aligned_member(b"__")); // too short to be an annotation
    }
}
