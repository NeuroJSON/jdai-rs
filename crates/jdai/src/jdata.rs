// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! JData annotations: decoding ([`decode`]) and encoding ([`encode`]), the port
//! of `jdata.cpp`.
//!
//! Compressed payloads are inflated straight into the result's memory
//! (unshuffled on the way); arrays keep the memory order they were stored in
//! (row-major unless `_ArrayOrder_` says otherwise), so a row-major payload
//! needs no transpose unless the caller asks for one.

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use jdai_codecs::parallel::{on_threads, threads};
use jdai_codecs::zmat;
use jdai_codecs::{base64, shuffle};

use crate::chunks::{Grid, Strips};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ndops;
use crate::value::{try_zeroed_vec, Buffer, Key, NdArray, Order, Owner, Value};

/// One node's slot in a parallel decode: the decoded array, or `None` for a
/// byte stream, once its worker is done (an `Err` carries the failure).
type DecSlot = Arc<Mutex<Option<Result<Option<Value>>>>>;
/// One array's slot in a parallel encode: its annotation once its worker is
/// done (an `Err` carries the failure).
type EncSlot = Arc<Mutex<Option<Result<Value>>>>;

/// The memory order decoded arrays take: as stored ([`OrderMode::Keep`]), or
/// converted to row- or column-major.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum OrderMode {
    /// As stored (the default).
    #[default]
    Keep,
    /// Row-major (C order).
    RowMajor,
    /// Column-major (Fortran order).
    ColMajor,
}

impl OrderMode {
    fn order(self) -> Option<Order> {
        match self {
            OrderMode::Keep => None,
            OrderMode::RowMajor => Some(Order::RowMajor),
            OrderMode::ColMajor => Some(Order::ColMajor),
        }
    }
}

/// How annotations are decoded (C++ `jdai::DecodeOptions`).
#[derive(Clone, Copy, Debug)]
pub struct DecodeOptions {
    /// The memory order of decoded arrays: as stored, or converted.
    pub order: OrderMode,
    /// `"_NaN_"`, `"_Inf_"` and `"-_Inf_"` strings become numbers.
    pub special_strings: bool,
    /// Enumerations (`_EnumKey_`/`_EnumValue_`) become the lists they encode.
    pub enums: bool,
}

impl Default for DecodeOptions {
    fn default() -> DecodeOptions {
        DecodeOptions {
            order: OrderMode::Keep,
            special_strings: true,
            enums: true,
        }
    }
}

/// How NDArrays are annotated (C++ `jdai::EncodeOptions`).
#[derive(Clone, Debug)]
pub struct EncodeOptions {
    /// Compression method for array payloads: `""` (none) or a zmat method
    /// name; several, separated by commas (`"base64,zlib"`), are applied from
    /// the last to the first and stored as an `_ArrayZipType_` list.
    pub compression: String,
    /// Compression level (0: the method's default).
    pub level: i32,
    /// Compress arrays of more elements than this.
    pub compress_min: u64,
    /// Annotate every numeric array (jsonlab's ArrayToStruct).
    pub annotate: bool,
    /// Annotate arrays of more than 2 dimensions (as jsonlab does).
    pub annotate_nd: bool,
    /// Annotate boolean arrays (BJData has no typed boolean arrays).
    pub annotate_bool: bool,
    /// Compressed payloads as base64 text (for JSON).
    pub base64: bool,
    /// Byte-shuffle payloads before compressing: 0 never, -1 by the element
    /// size, N > 0 N bytes (`_ArrayShuffle_`).
    pub shuffle: i64,
    /// Column-major arrays keep their memory and record `_ArrayOrder_` "c"
    /// instead of being transposed to the default row-major order.
    pub keep_order: bool,
    /// Chunk shape of compressed payloads (`_ArrayChunks_`; empty: blocks, see
    /// [`EncodeOptions::block_bytes`], or one payload).
    pub chunks: Vec<u64>,
    /// A tile shape for each compressed array chosen by [`auto_chunks`]
    /// (chunks is then not used).
    pub chunk_auto: bool,
    /// Chunks whose elements are all one value are stored as that number (a
    /// JData special chunk).
    pub chunk_constants: bool,
    /// An `_ArrayChunkIndex_` in chunked arrays (written by the BJData
    /// writer; BJData only).
    pub chunk_index: bool,
    /// Compression threads (0: all cores, at most 8).
    pub threads: i32,
    /// Shuffled payloads without a chunk shape are stored in blocks of about
    /// this many bytes (of the real and of the imaginary parts each, for
    /// complex arrays: a block is twice as large), as [`block_chunks`] cuts
    /// them, each shuffled and compressed within the CPU's cache: faster than
    /// one payload, a few percent larger. For arrays of at least 4 blocks, the
    /// zstd (up to level 9), lz4, lz4hc, zlib and gzip methods, and binary
    /// formats; every reader of `_ArrayShuffle_` reads chunks. 0: one payload.
    pub block_bytes: usize,
    /// Lists of strings (nulls allowed) with few distinct values become
    /// enumerations (JData `_EnumKey_`/`_EnumValue_`).
    pub enums: bool,
    /// At most this many times as many distinct strings as items, for an
    /// enumeration.
    pub enum_ratio: f64,
    /// Lists of at least this many items may be enumerations.
    pub enum_min: u64,
}

impl Default for EncodeOptions {
    fn default() -> EncodeOptions {
        EncodeOptions {
            compression: String::new(),
            level: 0,
            compress_min: 300,
            annotate: false,
            annotate_nd: true,
            annotate_bool: true,
            base64: false,
            shuffle: 0,
            keep_order: false,
            chunks: Vec::new(),
            chunk_auto: false,
            chunk_constants: false,
            chunk_index: false,
            threads: 0,
            block_bytes: 256 << 10,
            enums: true,
            enum_ratio: 0.5,
            enum_min: 16,
        }
    }
}

/// The keyword's value in an object, with or without jsonlab's name prefixes
/// (`x0x5F` for MATLAB, `x` for Octave).
pub fn jdata_field<'a>(v: &'a Value, keyword: &str) -> Option<&'a Value> {
    let o = v.members_ref()?;
    let kw = keyword.as_bytes();

    // the name itself first, then jsonlab's encodevarname forms of a leading
    // '_' ("x0x5F" + name, then "x" + name), each the first member so named;
    // one pass and no formatted names (this runs for every member of every
    // object a decode visits)
    let mut hex = None;
    let mut short = None;

    for (k, x) in o {
        let b = k.as_bytes();

        if b == kw {
            return Some(x);
        }

        if hex.is_none() && b.len() == kw.len() + 5 && b.starts_with(b"x0x5F") && &b[5..] == kw {
            hex = Some(x);
        } else if short.is_none() && b.len() == kw.len() + 1 && b[0] == b'x' && &b[1..] == kw {
            short = Some(x);
        }
    }

    hex.or(short)
}

/// The error of a JData failure, prefixed as the C++ throws it.
fn bad(what: impl AsRef<str>) -> Error {
    Error::bad(format!("jdata: {}", what.as_ref()))
}

/// Whether a value acts as true: a bool or number by its truth, an array of
/// one element by that element (jsonlab's SingletArray writes a flag), an
/// N-D array by its first element.
fn truthy(v: Option<&Value>) -> bool {
    let Some(v) = v else {
        return false;
    };

    if v.is_bool() || v.is_number() {
        return v.as_bool().unwrap_or(false);
    }

    if let Some(a) = v.ndarray_ref() {
        return a.numel() > 0 && a.get(0) != 0.0;
    }

    if let Some(items) = v.items_ref() {
        if items.len() == 1 {
            return truthy(Some(&items[0]));
        }
    }

    false
}

/// The text of a string value, or `""`.
fn text_of(v: Option<&Value>) -> String {
    v.and_then(|x| x.as_str().ok()).unwrap_or("").to_string()
}

/// `_ArrayZipType_` as one name, or several codecs (a list) joined by commas,
/// first to last; `""` when missing or not text.
fn method_of(v: Option<&Value>) -> String {
    let Some(v) = v else {
        return String::new();
    };

    if let Some(items) = v.items_ref() {
        let mut m = String::new();

        for (k, x) in items.iter().enumerate() {
            let s = x.as_str().unwrap_or("");

            if s.is_empty() {
                return String::new();
            }

            if k > 0 {
                m.push(',');
            }

            m.push_str(s);
        }

        return m;
    }

    text_of(Some(v))
}

/// The codecs of a `method_of` name, first (the last applied) to last.
fn methods_of(m: &str) -> Vec<String> {
    m.split(',').map(|s| s.to_string()).collect()
}

/// The numbers of a list, an NDArray or a scalar, in memory (row-major)
/// order.
fn numbers(v: &Value, out: &mut Vec<f64>) -> Result<()> {
    if v.is_number() || v.is_bool() {
        out.push(v.as_double()?);
    } else if let Some(a) = v.ndarray_ref() {
        let row = if a.order == Order::RowMajor || a.order_free() {
            Cow::Borrowed(a)
        } else {
            Cow::Owned(a.to_order(Order::RowMajor))
        };

        let n = row.numel() * if row.complex { 2 } else { 1 };

        for k in 0..n {
            out.push(row.get(k));
        }
    } else if let Some(items) = v.items_ref() {
        for x in items {
            numbers(x, out)?;
        }
    } else if let Ok(s) = v.as_str() {
        out.push(match s {
            "_NaN_" => f64::NAN,
            "_Inf_" | "+_Inf_" => f64::INFINITY,
            "-_Inf_" => f64::NEG_INFINITY,
            _ => return Err(bad("a non-numeric string in array data")),
        });
    } else if !v.is_null() {
        return Err(bad("array data must be numbers"));
    }

    Ok(())
}

/// How many numbers [`numbers`] would take from `_ArrayData_`, counted without
/// building them.
fn number_count(v: &Value) -> u64 {
    match v {
        Value::Nd(a) => (a.numel() as u64).saturating_mul(if a.complex { 2 } else { 1 }),
        Value::Array(a) => crate::stack::guard(|| {
            a.items
                .iter()
                .fold(0u64, |n, x| n.saturating_add(number_count(x)))
        }),
        Value::Null | Value::Object(_) => 0,
        _ => 1,
    }
}

/// An upper bound on the bytes of a `_ArrayZipData_` payload: a string's text
/// (Base64 text is longer than its bytes), an NdArray's bytes, 8 per number,
/// and for a chunked payload (a list) the sum of its chunks.
fn payload_bound(z: &Value) -> u64 {
    match z {
        Value::Nd(a) => a.nbytes() as u64,
        Value::String(t) | Value::BigNum(t) => t.len() as u64,
        // the chunks of a chunked payload, together
        Value::Array(a) => crate::stack::guard(|| {
            a.items
                .iter()
                .fold(0u64, |n, x| n.saturating_add(payload_bound(x)))
        }),
        Value::Null | Value::Object(_) => 0,
        _ => 8,
    }
}

/// The one value that `v` gives a whole tile (a constant chunk, or
/// `_ArrayFillValue_`): a number, a boolean, or the string that JSON has for NaN
/// or an infinity (no Base64 text holds a `_`). `None`: `v` is none of them.
fn constant_value(v: &Value) -> Option<f64> {
    if v.is_number() {
        return v.as_double().ok();
    }

    if v.is_bool() {
        return v.as_bool().ok().map(|b| b as u8 as f64);
    }

    match v.as_str().ok()? {
        "_NaN_" => Some(f64::NAN),
        "_Inf_" | "+_Inf_" => Some(f64::INFINITY),
        "-_Inf_" => Some(f64::NEG_INFINITY),
        _ => None,
    }
}

/// The bytes that the constant tiles of a chunked payload fill: one value (see
/// [`constant_value`]) or null in the list stands for a whole tile of
/// `_ArrayChunks_` elements, whatever its own size. At least their bytes (tiles at the array's
/// end may be smaller).
fn constant_bytes(zd: &Value, chunks: Option<&Value>, size: &[u64], elem: usize) -> Result<u64> {
    let (Value::Array(a), Some(ch)) = (zd, chunks) else {
        return Ok(0);
    };

    let n = a
        .items
        .iter()
        .filter(|x| x.is_null() || constant_value(x).is_some())
        .count() as u64;

    if n == 0 {
        return Ok(0);
    }

    // N-D tiles may leave out the last dimensions, which they span; one number
    // is a count of elements
    let cs = uint_list(Some(ch), "_ArrayChunks_")?;
    let spanned = if cs.len() < 2 {
        &[]
    } else {
        size.get(cs.len()..).unwrap_or(&[])
    };
    Ok(cs
        .iter()
        .chain(spanned)
        .fold(n.saturating_mul(elem as u64), |t, &d| t.saturating_mul(d)))
}

/// Checks a declared array against what its data can hold, before the array is
/// allocated: else a few bytes declaring a huge `_ArraySize_` make the decoder
/// allocate (and fault in) that much memory before it finds the data short.
/// Uncompressed data must hold the element count (as [`Decoder::raw_data`]
/// requires anyway); a compressed payload is bounded by its codec's largest
/// expansion — deflate 1032:1, lz4 255:1, a zstd block at most 128 KiB per
/// 4 bytes, LZMA far beyond any encoder (2^20:1) — with 1 MiB to spare, and
/// `constant` bytes of tiles of one value (see [`constant_bytes`]). Codecs
/// without such a bound (labelac, chains of codecs) are not checked.
fn plausible_size(
    total: usize,
    count: usize,
    dt: DType,
    data: Option<&Value>,
    zd: Option<&Value>,
    method: &str,
    constant: u64,
) -> Result<()> {
    if let Some(z) = zd {
        let ratio: u64 = match method {
            "zlib" | "gzip" | "deflate" => 1032,
            "lz4" | "lz4hc" => 255,
            "zstd" => 65536,
            "lzma" | "xz" | "lzip" => 1 << 20,
            "base64" => 1,
            _ => return Ok(()),
        };
        let n = payload_bound(z);
        let most = n.saturating_mul(ratio).saturating_add(constant);

        if total as u64 > most.saturating_add(1 << 20) {
            return Err(bad(format!(
                "a compressed array declares {total} bytes, more than its {n}-byte {method} payload can hold"
            )));
        }
    } else if let Some(d) = data {
        // char data may be text, one string for many code units
        if dt != DType::Char && number_count(d) < count as u64 {
            return Err(bad("array data have the wrong number of elements"));
        }
    }
    Ok(())
}

/// Whether a compressed payload declares more than deflate's ratio could give
/// it: possible for zstd, LZMA and the codecs without a bound, but then the
/// result's memory is faulted in only as the payload fills it, so a hostile
/// declaration costs nothing until data back it.
fn loose_size(total: usize, zd: Option<&Value>, method: &str) -> bool {
    zd.is_some_and(|z| {
        !matches!(
            method,
            "zlib" | "gzip" | "deflate" | "lz4" | "lz4hc" | "base64"
        ) && total as u64 > payload_bound(z).saturating_mul(1032)
    })
}

/// The bits of 64-bit integers in a list (exact for integer-typed numbers;
/// saturating casts of others).
fn exact_ints(v: &Value, sign: bool, out: &mut Vec<u64>) -> Result<()> {
    if v.is_number() && v.dtype().is_integer() {
        let src_signed = v.dtype().is_signed();

        if sign {
            let i: i64 = if src_signed {
                v.as_i64()?
            } else {
                v.as_u64()?.min(i64::MAX as u64) as i64
            };
            out.push(i as u64);
        } else if src_signed && v.as_i64()? < 0 {
            out.push(0);
        } else {
            out.push(v.as_u64()?);
        }

        return Ok(());
    }

    if let Some(items) = v.items_ref() {
        for x in items {
            exact_ints(x, sign, out)?;
        }

        return Ok(());
    }

    if let Some(a) = v.ndarray_ref() {
        let row = if a.order == Order::RowMajor || a.order_free() {
            Cow::Borrowed(a)
        } else {
            Cow::Owned(a.to_order(Order::RowMajor))
        };

        let c = ndops::cast(&row, if sign { DType::Int64 } else { DType::UInt64 })?;
        let n = c.numel() * if c.complex { 2 } else { 1 };

        for k in 0..n {
            out.push(u64::from_le_bytes(
                c.bytes()[k * 8..k * 8 + 8].try_into().unwrap_or([0; 8]),
            ));
        }

        return Ok(());
    }

    let mut d = Vec::new();
    numbers(v, &mut d)?;

    for x in &d {
        let mut tmp = [0u8; 8];
        ndops::convert(
            &x.to_le_bytes(),
            DType::Double,
            &mut tmp,
            if sign { DType::Int64 } else { DType::UInt64 },
            1,
        );
        out.push(u64::from_le_bytes(tmp));
    }

    Ok(())
}

/// The nonnegative integers of a value (a list of numbers, an array or a
/// scalar).
fn uint_list(v: Option<&Value>, what: &str) -> Result<Vec<u64>> {
    let mut d = Vec::new();

    if let Some(v) = v {
        numbers(v, &mut d)?;
    }

    let mut r = Vec::with_capacity(d.len());

    for x in &d {
        if *x < 0.0 || *x != x.floor() || *x > 9_007_199_254_740_992.0 {
            return Err(bad(format!("{what} must hold nonnegative integers")));
        }

        r.push(*x as u64);
    }

    Ok(r)
}

/// The product of dimensions, or an error when it is too large (C++
/// `bits::dims_product`: at most 2^56 elements, room left to multiply by an
/// element size).
fn product(dims: &[u64]) -> Result<u64> {
    const MAX: u64 = 1 << 56;
    let mut n = 1u64;

    for &d in dims {
        if d != 0 && n > MAX / d {
            return Err(bad("array dimensions are too large"));
        }

        n *= d;
    }

    Ok(n)
}

/// A payload's bytes: a byte array in place, base64 text decoded, or a list of
/// numbers (C++ `Payload`).
///
/// The bytes are borrowed from the source value when it already holds them in
/// a byte array (the common case for a compressed BJData payload), so decoding
/// a large array does not first copy its whole compressed payload; the C++
/// `Payload` holds a pointer into the source for the same reason. Only a
/// Base64 string or a list of numbers owns its decoded bytes.
struct Payload<'a> {
    p: Cow<'a, [u8]>,
    /// Whether `p` is JSON's Base64 text, decoded here.
    text: bool,
}

impl Payload<'_> {
    fn n(&self) -> usize {
        self.p.len()
    }
}

/// The input that a document's large compressed payloads were left in (see
/// [`parse_in_place`](crate::bjdata::parse_in_place)).
#[derive(Clone, Copy)]
pub(crate) struct InPlace<'a> {
    /// The owner that marks such a payload.
    pub(crate) mark: &'a Arc<Owner>,
    /// The bytes that were parsed.
    pub(crate) p: &'a [u8],
}

impl<'a> InPlace<'a> {
    /// The bytes of a payload left in the input; `None` for any other array.
    fn bytes(&self, a: &NdArray) -> Option<&'a [u8]> {
        match &a.buf {
            Buffer::View { owner, off, len } if Arc::ptr_eq(owner, self.mark) => {
                Some(&self.p[*off..*off + *len])
            }
            _ => None,
        }
    }

    /// Whether a payload in `v` was left in the input; `strays`: only those
    /// that no annotated array holds, which decoding will not read.
    fn any(&self, v: &Value, strays: bool) -> bool {
        crate::stack::guard(|| match v {
            Value::Nd(a) => self.bytes(a).is_some(),
            Value::Array(l) => l.items.iter().any(|x| self.any(x, strays)),
            Value::Object(m) => {
                !(strays && Decoder::job_node(v)) && m.iter().any(|(_, x)| self.any(x, strays))
            }
            _ => false,
        })
    }

    /// `v` with the payloads left in the input copied from it (`strays` as for
    /// [`any`](Self::any)).
    pub(crate) fn copied(&self, v: Value, strays: bool) -> Value {
        if self.any(&v, strays) {
            self.copy(v, strays)
        } else {
            v
        }
    }

    fn copy(&self, v: Value, strays: bool) -> Value {
        if strays && Decoder::job_node(&v) {
            return v;
        }

        crate::stack::guard(|| match v {
            Value::Nd(a) => {
                let mut a = Arc::unwrap_or_clone(a);
                if let Some(b) = self.bytes(&a) {
                    a.buf = Buffer::copy_of(b);
                }
                Value::Nd(Arc::new(a))
            }
            Value::Array(l) => {
                let mut l = Arc::unwrap_or_clone(l);
                for x in &mut l.items {
                    *x = self.copy(std::mem::take(x), strays);
                }
                Value::Array(Arc::new(l))
            }
            Value::Object(m) => {
                let mut m = Arc::unwrap_or_clone(m);
                for (_, x) in m.iter_mut() {
                    *x = self.copy(std::mem::take(x), strays);
                }
                Value::Object(Arc::new(m))
            }
            other => other,
        })
    }
}

fn payload_of<'v>(z: &'v Value, input: Option<InPlace<'v>>) -> Result<Payload<'v>> {
    if let Some(a) = z.ndarray_ref() {
        if a.dtype.size() == 1 && !a.complex {
            // borrow the array's bytes: no copy of the payload
            return Ok(Payload {
                p: Cow::Borrowed(input.and_then(|i| i.bytes(a)).unwrap_or_else(|| a.bytes())),
                text: false,
            });
        }
    }

    if z.is_bignum() {
        // a byte stream written as H by earlier JData drafts (now [$B): its
        // bytes as they are, not Base64 (C++ checks kind() == BigNum before
        // is_string()); borrow them, they are already in the value
        return Ok(Payload {
            p: Cow::Borrowed(z.as_bytes().unwrap_or(&[])),
            text: false,
        });
    }

    if z.is_string() {
        return Ok(Payload {
            // (its bytes: a JSON string need not be UTF-8)
            p: Cow::Owned(base64::decode(z.as_bytes()?)?),
            text: true,
        });
    }

    if !z.is_null() {
        let mut d = Vec::new();
        match input {
            // (a list may hold payloads left in the input)
            Some(i) if i.any(z, false) => numbers(&i.copied(z.clone(), false), &mut d)?,
            _ => numbers(z, &mut d)?,
        }
        return Ok(Payload {
            p: Cow::Owned(d.iter().map(|&x| (x as i64 & 0xFF) as u8).collect()),
            text: false,
        });
    }

    Ok(Payload {
        p: Cow::Borrowed(&[]),
        text: false,
    })
}

/// The elements of an unsigned integer array, read by one loop for the type;
/// false (nothing read) for another type.
fn int_codes(a: &NdArray, out: &mut Vec<u64>) -> bool {
    if a.complex {
        return false;
    }

    let b = &a.bytes()[..a.numel() * a.dtype.size()];

    match a.dtype {
        DType::UInt8 => out.extend(b.iter().map(|&x| u64::from(x))),
        DType::UInt16 => out.extend(
            b.chunks_exact(2)
                .map(|x| u64::from(u16::from_le_bytes([x[0], x[1]]))),
        ),
        DType::UInt32 => out.extend(
            b.chunks_exact(4)
                .map(|x| u64::from(u32::from_le_bytes([x[0], x[1], x[2], x[3]]))),
        ),
        _ => return false,
    }

    true
}

thread_local! {
    /// The scratch a thread's blocks are decoded in before they are unshuffled:
    /// one block's after another, so its memory is mapped once.
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    /// The same for the tiles themselves, which are then copied to their
    /// places, or were gathered from them.
    static TILE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The most a thread keeps of [`SCRATCH`] from one block to the next.
const SCRATCH_KEPT: usize = 4 << 20;

/// `f` with `n` bytes of a thread's scratch, which hold anything.
fn with_scratch<R>(
    which: &'static std::thread::LocalKey<std::cell::RefCell<Vec<u8>>>,
    n: usize,
    f: impl FnOnce(&mut [u8]) -> Result<R>,
) -> Result<R> {
    let mut b = which.with(|s| std::mem::take(&mut *s.borrow_mut()));

    if b.len() < n {
        b = try_zeroed_vec(n)?;
    }

    let r = f(&mut b[..n]);

    if b.len() <= SCRATCH_KEPT {
        which.with(|s| *s.borrow_mut() = b);
    }

    r
}

/// Decompress one payload into `dst` (exactly `size` bytes), unshuffling
/// elements of `shuffle` bytes.
fn inflate_into(
    method: &str,
    z: &Payload<'_>,
    dst: &mut [u8],
    size: usize,
    shuffle_bytes: usize,
    expected_total: usize,
) -> Result<()> {
    let sh = shuffle_bytes > 1 && size.is_multiple_of(shuffle_bytes);

    if method.contains(',') {
        // several codecs: decoded from the first (left-most, the last applied)
        // to the last. In JSON, a list starting with base64 stores that codec's
        // text as the string, so the one Base64 decode of the string was that
        // codec's own
        let mut ms = methods_of(method);

        if z.text && ms.len() > 1 && ms[0] == "base64" {
            ms.remove(0);
        }

        let mut u = z.p.to_vec();

        for (k, m) in ms.iter().enumerate() {
            let o = zmat::Options {
                expected: if k + 1 == ms.len() { expected_total } else { 0 },
                ..Default::default()
            };

            u = zmat::decompress(m, &u, &o)?;
        }

        if u.len() != size {
            return Err(bad("a compressed array has the wrong size"));
        }

        if size != 0 {
            if sh {
                shuffle::unshuffle_bytes(&u, dst, size / shuffle_bytes, shuffle_bytes);
            } else {
                dst.copy_from_slice(&u);
            }
        }

        return Ok(());
    }

    if method == "zlib" && size != 0 {
        let ok = jdai_codecs::streams::zlib_decompress_into(
            &z.p,
            dst,
            if sh { shuffle_bytes } else { 0 },
        )?;

        return if ok {
            Ok(())
        } else {
            Err(bad("a compressed array has the wrong size"))
        };
    }

    if method == "zstd" && size != 0 {
        let ok =
            jdai_codecs::zstd::zstd_decompress_into(&z.p, dst, if sh { shuffle_bytes } else { 0 });

        return if ok {
            Ok(())
        } else {
            Err(bad("a compressed array has the wrong size"))
        };
    }

    if matches!(method, "lz4" | "lz4hc") && size != 0 {
        // straight into dst (or into scratch to unshuffle from): no
        // zero-filled copy of the whole payload first
        if !sh {
            return if jdai_codecs::lz4::lz4_decompress_into(&z.p, dst, size) {
                Ok(())
            } else {
                Err(bad("a compressed array has the wrong size or is damaged"))
            };
        }

        return with_scratch(&SCRATCH, size, |tmp| {
            if !jdai_codecs::lz4::lz4_decompress_into(&z.p, tmp, size) {
                return Err(bad("a compressed array has the wrong size or is damaged"));
            }

            shuffle::unshuffle_bytes(tmp, dst, size / shuffle_bytes, shuffle_bytes);
            Ok(())
        });
    }

    let o = zmat::Options {
        expected: expected_total,
        ..Default::default()
    };

    let mut u;

    if method == "base64" {
        // the codec's Base64 text: in JSON, the string itself (whose Base64
        // decode has given the array's bytes already); BJData, or a JSON
        // payload encoded twice (by earlier jdai), gives the text, decoded here
        u = zmat::decompress(method, &z.p, &o).unwrap_or_default();

        if u.len() != size && z.n() == size {
            u = z.p.to_vec();
        }
    } else {
        u = zmat::decompress(method, &z.p, &o)?;
    }

    if u.len() != size {
        return Err(bad("a compressed array has the wrong size"));
    }

    if size == 0 {
        return Ok(());
    }

    if sh {
        shuffle::unshuffle_bytes(&u, dst, size / shuffle_bytes, shuffle_bytes);
    } else {
        dst.copy_from_slice(&u);
    }

    Ok(())
}

/// `n` bytes of elements of type `dt`, each equal to `v`.
fn constant_fill(dst: &mut [u8], n: usize, es: usize, dt: DType, v: f64) {
    let mut one = [0u8; 16];
    ndops::convert(&v.to_le_bytes(), DType::Double, &mut one, dt, 1);

    if one[..es].iter().all(|&b| b == 0) {
        dst[..n].iter_mut().for_each(|b| *b = 0);
        return;
    }

    let mut k = 0;

    while k + es <= n {
        dst[k..k + es].copy_from_slice(&one[..es]);
        k += es;
    }
}

/// One chunk element of a chunked array into its tile buffer: a compressed byte
/// stream (or base64 text), or a special chunk: one value (see
/// [`constant_value`]: every element is it; imaginary parts 0), null (every element `_ArrayFillValue_`, else 0),
/// or a typed array of another type than uint8 (the tile's elements,
/// uncompressed).
#[allow(clippy::too_many_arguments)]
fn tile_into(
    el: &Value,
    method: &str,
    shuffle_bytes: usize,
    dst: &mut [u8],
    es: usize,
    dt: DType,
    planes: usize,
    fill: Option<&Value>,
    input: Option<InPlace<'_>>,
) -> Result<()> {
    let bytes = dst.len();
    let pb = bytes / planes;

    let constant = if el.is_null() {
        Some(fill.and_then(constant_value).unwrap_or(0.0))
    } else {
        constant_value(el)
    };

    if let Some(v) = constant {
        constant_fill(dst, pb, es, dt, v);

        if planes > 1 {
            dst[pb..].iter_mut().for_each(|b| *b = 0);
        }

        return Ok(());
    }

    // a byte string (uint8, or BJData's byte type B as pybj writes bytes) is a
    // compressed chunk; a typed array of any other type is the tile's elements,
    // uncompressed (special chunk)
    if let Some(r) = el.ndarray_ref() {
        if r.dtype != DType::UInt8 && r.dtype != DType::Byte && !r.complex {
            if r.numel() * es != bytes {
                return Err(bad(
                    "an uncompressed chunk has the wrong number of elements",
                ));
            }

            let rr = if r.order == Order::RowMajor || r.order_free() {
                Cow::Borrowed(r)
            } else {
                Cow::Owned(r.to_order(Order::RowMajor))
            };

            ndops::convert(rr.bytes(), rr.dtype, dst, dt, rr.numel());
            return Ok(());
        }
    }

    let z = payload_of(el, input)?;
    inflate_into(method, &z, dst, bytes, shuffle_bytes, bytes)
}

/// Complex pairs into `dst` from the two planes that `f` writes.
fn joined(dst: &mut [u8], es: usize, f: impl FnOnce(&mut [u8]) -> Result<()>) -> Result<()> {
    let mut two = Buffer::try_to_fill(dst.len(), true)?;
    let two = two.as_mut_slice();
    f(two)?;
    let (re, im) = two.split_at(two.len() / 2);
    ndops::join_complex(re, im, dst, re.len() / es, es);
    Ok(())
}

/// The tile grid of a chunked payload of `total` bytes (C++ `chunk_grid`).
fn chunk_grid(
    cs: &[u64],
    total: usize,
    es: usize,
    zipsize: &[u64],
    dense: Option<&[u64]>,
    colmajor: bool,
    planes: usize,
) -> Result<Grid> {
    if cs.len() == 1 {
        return Grid::new(&[total as u64 / es as u64], cs, es, 1);
    }

    if let Some(d) = dense {
        let mut full = d.to_vec();

        if cs.len() > full.len() {
            return Err(Error::bad(
                "_ArrayChunks_ has more dimensions than _ArraySize_",
            ));
        }

        let mut cs = cs.to_vec();

        for &f in &full[cs.len()..] {
            cs.push(f);
        }

        if colmajor {
            full.reverse();
            cs.reverse();
        }

        return Grid::new(&full, &cs, es, planes);
    }

    let full: Vec<u64> = if zipsize.is_empty() {
        vec![total as u64 / es as u64]
    } else {
        zipsize.to_vec()
    };

    let n = product(&full)?;

    if cs.len() != full.len() || n as usize * es != total {
        return Err(Error::bad("_ArrayChunks_ does not match _ArrayZipSize_"));
    }

    Grid::new(&full, cs, es, 1)
}

/// Reverse each of `count` elements of `es` bytes in place.
fn swap_elements(p: &mut [u8], count: usize, es: usize) {
    if es <= 1 {
        return;
    }

    for k in 0..count {
        p[k * es..k * es + es].reverse();
    }
}

/// Whether the code points are valid UTF-8 bytes (RFC 3629: no overlong
/// forms, no surrogates, no code points past U+10FFFF) (C++ `valid_utf8`).
fn valid_utf8(b: &[u32]) -> bool {
    let n = b.len();
    let mut k = 0;

    while k < n {
        let c = b[k];

        if c < 0x80 {
            k += 1;
            continue;
        }

        let (m, lo, hi);

        if (0xC2..=0xDF).contains(&c) {
            m = 1;
            lo = 0x80;
            hi = 0xBF;
        } else if (0xE0..=0xEF).contains(&c) {
            m = 2;
            lo = if c == 0xE0 { 0xA0 } else { 0x80 };
            hi = if c == 0xED { 0x9F } else { 0xBF };
        } else if (0xF0..=0xF4).contains(&c) {
            m = 3;
            lo = if c == 0xF0 { 0x90 } else { 0x80 };
            hi = if c == 0xF4 { 0x8F } else { 0xBF };
        } else {
            return false;
        }

        if k + m >= n || b[k + 1] < lo || b[k + 1] > hi {
            return false;
        }

        for &x in &b[(k + 2)..(k + m + 1)] {
            if !(0x80..=0xBF).contains(&x) {
                return false;
            }
        }

        k += m + 1;
    }

    true
}

/// The text of char data: `n` elements of `u` from `from`, `step` apart. The
/// JData spec's char holds the UTF-8 bytes of the text, so elements that are
/// bytes forming valid UTF-8 are that text. Any other data (earlier jsonlab
/// in MATLAB wrote one byte, or one number, per UTF-16 code unit) is read as
/// one code point per element: Latin-1 bytes and UTF-16 units, surrogate
/// pairs joined; an unpaired surrogate or a value that is no code point
/// becomes U+FFFD (C++ `text_of_chars`).
fn text_of_chars(u: &[f64], from: usize, n: usize, step: usize) -> String {
    let mut v = vec![0u32; n];
    let mut bytes = true;

    for (k, x) in v.iter_mut().enumerate() {
        let d = u[from + k * step];
        let whole = (0.0..=1114111.0).contains(&d) && d.fract() == 0.0;
        *x = if whole { d as u32 } else { 0xFFFD };
        bytes &= whole && d <= 255.0;
    }

    if bytes && valid_utf8(&v) {
        // the check above proved these are UTF-8 bytes
        return String::from_utf8(v.iter().map(|&x| x as u8).collect()).unwrap_or_default();
    }

    let mut out = String::with_capacity(n);
    let mut k = 0;

    while k < n {
        let mut cp = v[k];

        if (0xD800..0xDC00).contains(&cp) && k + 1 < n && (0xDC00..0xE000).contains(&v[k + 1]) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (v[k + 1] - 0xDC00);
            k += 1;
        }

        out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
        k += 1;
    }

    out
}

/// The decoder: turns annotated nodes back into native values.
struct Decoder<'a, 'b> {
    o: &'a DecodeOptions,
    /// Where payloads were left, when they were not copied.
    input: Option<InPlace<'a>>,
    /// Arrays decoded ahead, in parallel, in the order `any` meets them (C++
    /// `Decoder::pre`, mutable there as here): the next result for each job
    /// node, taken as the walk reaches it. `None`: decode inline.
    pre: Cell<Option<&'b [DecSlot]>>,
    /// The job nodes `any` has met so far (C++ `Decoder::next_pre`).
    next_pre: Cell<usize>,
}

impl<'a, 'b> Decoder<'a, 'b> {
    /// Whether some member could be a JData keyword (at least `"_ArrayData_"`
    /// long, starting with `'_'` or jsonlab's `'x'` prefixes): a cheap test
    /// that rules out most objects.
    fn keyword_member(v: &Value) -> bool {
        v.as_object().is_ok_and(|m| {
            m.iter().any(|(n, _)| {
                let b = n.as_bytes();
                b.len() >= 11 && (b.starts_with(b"_") || b.starts_with(b"x"))
            })
        })
    }

    /// Whether `v` is a node `array()` or `bytestream()` would decode.
    fn job_node(v: &Value) -> bool {
        if !v.is_object() || !Decoder::keyword_member(v) {
            return false;
        }

        if v.size() == 1 && jdata_field(v, "_ByteStream_").is_some() {
            return true;
        }

        (jdata_field(v, "_ArrayType_").is_some() || jdata_field(v, "_ArraySize_").is_some())
            && (jdata_field(v, "_ArrayData_").is_some()
                || jdata_field(v, "_ArrayZipData_").is_some())
    }

    /// The annotated nodes of a tree, in the order [`Decoder::any`] visits
    /// them.
    fn collect<'v>(v: &'v Value, jobs: &mut Vec<&'v Value>) {
        crate::stack::guard(|| Decoder::collect_here(v, jobs))
    }

    fn collect_here<'v>(v: &'v Value, jobs: &mut Vec<&'v Value>) {
        if Decoder::job_node(v) {
            jobs.push(v);
        } else if let Some(m) = v.members_ref() {
            for (_, x) in m {
                Decoder::collect(x, jobs);
            }
        } else if let Some(items) = v.items_ref() {
            for x in items {
                Decoder::collect(x, jobs);
            }
        }
    }

    /// The final array in the requested order, from one in its stored order.
    fn finish(&self, mut a: NdArray) -> Value {
        if self.o.order == OrderMode::Keep
            || a.order_free()
            || (self.o.order == OrderMode::RowMajor) == (a.order == Order::RowMajor)
        {
            if self.o.order != OrderMode::Keep {
                a.order = self.o.order.order().unwrap_or(Order::RowMajor);
            }

            return Value::nd(a);
        }

        Value::nd(a.to_order(self.o.order.order().unwrap_or(Order::RowMajor)))
    }

    /// Whether the stored order is the final one (so the payload can go
    /// straight into the result).
    fn direct(&self, stored: Order, size: &[u64]) -> bool {
        let longer = size.iter().filter(|&&d| d > 1).count();

        self.o.order == OrderMode::Keep
            || longer <= 1
            || (self.o.order == OrderMode::RowMajor) == (stored == Order::RowMajor)
    }

    /// The `_ArrayShuffle_` element size, or an error for a bit-wise shuffle.
    fn shuffle_of(&self, a: &Value) -> Result<usize> {
        let Some(shv) = jdata_field(a, "_ArrayShuffle_") else {
            return Ok(0);
        };

        let mut s = Vec::new();
        numbers(shv, &mut s)?;
        let shuffle = if s.is_empty() { 0 } else { s[0] as i64 };

        if shuffle < 0 {
            return Err(bad(
                "bit-wise shuffled payloads (_ArrayShuffle_ < 0) are not supported",
            ));
        }

        Ok(shuffle as usize)
    }

    /// The array's bytes in its stored order, from `_ArrayZipData_` (one
    /// payload or chunks): `total` bytes, of complex pairs when `planes` is 2
    /// (the payloads hold the real parts, then the imaginary parts).
    #[allow(clippy::too_many_arguments)]
    fn inflated(
        &self,
        a: &Value,
        zd: &Value,
        method: &str,
        dst: &mut [u8],
        total: usize,
        es: usize,
        zipsize: &[u64],
        dense: Option<&[u64]>,
        colmajor: bool,
        planes: usize,
        dt: DType,
    ) -> Result<()> {
        let shuffle = self.shuffle_of(a)?;

        let dst = &mut dst[..total];
        let ch = jdata_field(a, "_ArrayChunks_").filter(|_| zd.is_array());

        let Some(ch) = ch else {
            let z = payload_of(zd, self.input)?;
            return if planes == 2 {
                joined(dst, es, |two| {
                    inflate_into(method, &z, two, total, shuffle, total)
                })
            } else {
                inflate_into(method, &z, dst, total, shuffle, total)
            };
        };

        let cs = uint_list(Some(ch), "_ArrayChunks_")?;
        let g = chunk_grid(&cs, total, es, zipsize, dense, colmajor, planes)?;
        let items = zd.as_array()?;

        if items.len() != g.ntiles {
            return Err(bad("the number of chunks does not match _ArrayChunks_"));
        }

        let fill = jdata_field(a, "_ArrayFillValue_");

        if planes == 2 && g.planes == 1 {
            // flat chunks: ranges of both planes, one after the other
            return joined(dst, es, |two| {
                self.tiles(&g, items, method, shuffle, two, dt, fill)
            });
        }

        self.tiles(&g, items, method, shuffle, dst, dt, fill)
    }

    /// The tiles `items` of a grid, each decoded on its own thread, into the
    /// whole array `dst` (complex pairs when the grid has two planes).
    #[allow(clippy::too_many_arguments)]
    fn tiles(
        &self,
        g: &Grid,
        items: &[Value],
        method: &str,
        shuffle: usize,
        dst: &mut [u8],
        dt: DType,
        fill: Option<&Value>,
    ) -> Result<()> {
        let (es, ntiles, total) = (g.es, g.ntiles, dst.len());
        let input = self.input;
        let tile_bytes = |c: usize| g.tile_numel(c as u64) as usize * es * g.planes;
        let failed = AtomicBool::new(false);
        let check = |r: Result<()>| {
            if r.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        };

        if ntiles > 0 && g.contiguous(0) {
            // the tiles are ranges of the array that follow one another: each
            // is decoded in place, or joined from its two planes
            let mut parts: Vec<Mutex<&mut [u8]>> = Vec::with_capacity(ntiles);
            let mut rest = dst;

            for c in 0..ntiles {
                let (one, more) = rest.split_at_mut(tile_bytes(c));
                parts.push(Mutex::new(one));
                rest = more;
            }

            on_threads(ntiles, total, |c| {
                if failed.load(Ordering::Relaxed) {
                    return;
                }

                let mut part = parts[c].lock().unwrap();
                let el = &items[c];
                check(if g.planes == 1 {
                    tile_into(el, method, shuffle, &mut part, es, dt, 1, fill, input)
                } else {
                    with_scratch(&TILE, part.len(), |tile| {
                        tile_into(el, method, shuffle, tile, es, dt, 2, fill, input)?;
                        let (re, im) = tile.split_at(tile.len() / 2);
                        ndops::join_pairs(re, im, &mut part, es);
                        Ok(())
                    })
                });
            });
        } else {
            // any other tile's rows interleave with those of its neighbours
            let out = Strips::new(dst, &g.full);
            let lo = vec![0u64; g.full.len()];

            on_threads(ntiles, total, |c| {
                if failed.load(Ordering::Relaxed) {
                    return;
                }

                check(with_scratch(&TILE, tile_bytes(c), |tile| {
                    tile_into(
                        &items[c], method, shuffle, tile, es, dt, g.planes, fill, input,
                    )?;
                    g.put(c as u64, tile, &lo, &g.full, &out);
                    Ok(())
                }));
            });
        }

        if failed.load(Ordering::Relaxed) {
            return Err(bad("a chunk could not be decoded"));
        }

        Ok(())
    }

    /// The pre-processed elements of `_ArrayData_` as bytes of type `dt`
    /// (row-major); `count` elements.
    fn raw_data(&self, data: &Value, dt: DType, count: usize, dst: &mut [u8]) -> Result<()> {
        if let Some(d) = data.ndarray_ref() {
            if !d.complex {
                if d.numel() != count {
                    return Err(bad("array data have the wrong number of elements"));
                }

                let r = if d.order == Order::RowMajor || d.order_free() {
                    Cow::Borrowed(d)
                } else {
                    Cow::Owned(d.to_order(Order::RowMajor))
                };

                ndops::convert(r.bytes(), r.dtype, dst, dt, count);
                return Ok(());
            }
        }

        if dt == DType::Int64 || dt == DType::UInt64 {
            // 64-bit integers exactly (a double holds 53 bits)
            let mut w = Vec::new();
            exact_ints(data, dt == DType::Int64, &mut w)?;

            if w.len() != count {
                return Err(bad("array data have the wrong number of elements"));
            }

            for (k, x) in w.iter().enumerate() {
                dst[k * 8..k * 8 + 8].copy_from_slice(&x.to_le_bytes());
            }

            return Ok(());
        }

        let mut v = Vec::new();
        numbers(data, &mut v)?;

        if v.len() != count {
            return Err(bad("array data have the wrong number of elements"));
        }

        // the doubles converted in batches (a convert call per element cost
        // more than the conversion), straight into place when the type is
        // double; the same element conversion either way
        let es = dt.size();

        if dt == DType::Double {
            for (d, x) in dst[..count * 8].chunks_exact_mut(8).zip(&v) {
                d.copy_from_slice(&x.to_le_bytes());
            }
        } else {
            const BATCH: usize = 512;
            let mut buf = [0u8; 8 * BATCH];

            for (ci, chunk) in v.chunks(BATCH).enumerate() {
                for (b, x) in buf.chunks_exact_mut(8).zip(chunk) {
                    b.copy_from_slice(&x.to_le_bytes());
                }

                let at = ci * BATCH * es;
                ndops::convert(
                    &buf[..chunk.len() * 8],
                    DType::Double,
                    &mut dst[at..at + chunk.len() * es],
                    dt,
                    chunk.len(),
                );
            }
        }

        Ok(())
    }

    /// The region `[lo, hi)` (in `_ArraySize_` coordinates) of a dense array
    /// stored in N-D tiles, decoding only the tiles it meets; `None` when `a`
    /// is not one (flat chunks, sparse, shaped, char).
    fn region(
        &self,
        a: &Value,
        lo0: &[u64],
        hi0: &[u64],
        fetch: Option<&dyn Fn(u64) -> Result<Value>>,
    ) -> Result<Option<Value>> {
        let Some(ch) = jdata_field(a, "_ArrayChunks_") else {
            return Ok(None);
        };

        let zd = jdata_field(a, "_ArrayZipData_");

        if fetch.is_none() && !zd.is_some_and(|z| z.is_array()) {
            return Ok(None);
        }

        if jdata_field(a, "_ArrayIsSparse_").is_some() || jdata_field(a, "_ArrayShape_").is_some() {
            return Ok(None);
        }

        let dt = match DType::from_name(&text_of(jdata_field(a, "_ArrayType_"))) {
            Some(t) if t != DType::Char => t,
            _ => return Ok(None),
        };

        let cs = uint_list(Some(ch), "_ArrayChunks_")?;
        let size = uint_list(jdata_field(a, "_ArraySize_"), "_ArraySize_")?;

        if cs.len() < 2 || size.is_empty() || lo0.len() != size.len() || hi0.len() != size.len() {
            return Ok(None);
        }

        let cpx = truthy(jdata_field(a, "_ArrayIsComplex_"));
        let ord = text_of(jdata_field(a, "_ArrayOrder_"));
        let colmajor = !ord.is_empty() && matches!(ord.as_bytes()[0], b'c' | b'C' | b'f' | b'F');
        let method = method_of(jdata_field(a, "_ArrayZipType_"));
        let big = text_of(jdata_field(a, "_ArrayZipEndian_")) == "big";
        let es = dt.size();
        let planes = if cpx { 2 } else { 1 };
        let shuffle = self.shuffle_of(a)?;

        let total = product(&size)? as usize * es * planes;
        let g = chunk_grid(&cs, total, es, &[], Some(&size), colmajor, planes)?;

        if fetch.is_none() {
            let items = zd.unwrap().as_array()?;

            if items.len() != g.ntiles {
                return Err(bad("the number of chunks does not match _ArrayChunks_"));
            }
        }

        let mut lo = lo0.to_vec();
        let mut hi = hi0.to_vec();
        let mut rdims = vec![0u64; size.len()];

        for k in 0..size.len() {
            if hi[k] > size[k] || lo[k] > hi[k] {
                return Err(bad("the region is outside the array"));
            }

            rdims[k] = hi[k] - lo[k];
        }

        if colmajor {
            lo.reverse();
            hi.reverse();
        }

        let rn = product(&rdims)?;
        let order = if colmajor {
            Order::ColMajor
        } else {
            Order::RowMajor
        };
        let mut r = NdArray::make(dt, &rdims, order, cpx)?;
        let need = g.meeting(&lo, &hi);
        let fill = jdata_field(a, "_ArrayFillValue_");

        {
            let mut dims = rdims.clone();

            if colmajor {
                dims.reverse();
            }

            let tile_bytes = |c: u64| g.tile_numel(c) as usize * es * planes;
            let out = Strips::new(r.bytes_mut(), &dims);
            let problem = Mutex::new(None);
            let input = self.input;

            // the chunks are fetched here, some at a time, and decoded on threads
            for some in need.chunks(8 * threads().max(1)) {
                let els: Vec<Cow<Value>> = match fetch {
                    Some(f) => some
                        .iter()
                        .map(|&c| f(c).map(Cow::Owned))
                        .collect::<Result<_>>()?,
                    None => {
                        let items = zd.unwrap().as_array()?;
                        some.iter()
                            .map(|&c| Cow::Borrowed(&items[c as usize]))
                            .collect()
                    }
                };
                let bytes = some.iter().map(|&c| tile_bytes(c)).sum();

                on_threads(some.len(), bytes, |k| {
                    let c = some[k];
                    let r = with_scratch(&TILE, tile_bytes(c), |tile| {
                        tile_into(&els[k], &method, shuffle, tile, es, dt, planes, fill, input)?;
                        g.put(c, tile, &lo, &hi, &out);
                        Ok(())
                    });

                    if let Err(e) = r {
                        problem.lock().unwrap().get_or_insert(e);
                    }
                });

                if let Some(e) = problem.lock().unwrap().take() {
                    return Err(e);
                }
            }
        }

        if big {
            swap_elements(r.bytes_mut(), rn as usize * planes, es);
        }

        if dt == DType::Bool && !cpx {
            for b in r.bytes_mut() {
                *b = u8::from(*b != 0);
            }
        }

        Ok(Some(self.finish(r)))
    }

    /// One annotated array node, or `None` when `a` is not one.
    fn array(&self, a: &Value) -> Result<Option<Value>> {
        let ty = jdata_field(a, "_ArrayType_");
        let sz = jdata_field(a, "_ArraySize_");
        let data = jdata_field(a, "_ArrayData_");
        let zd = jdata_field(a, "_ArrayZipData_");

        if (ty.is_none() && sz.is_none()) || (data.is_none() && zd.is_none()) {
            return Ok(None);
        }

        let mut dt = DType::Double;
        let tname = text_of(ty);

        if ty.is_some() {
            match DType::from_name(&tname) {
                Some(t) => dt = t,
                None => return Err(bad(format!("an unknown _ArrayType_ '{tname}'"))),
            }
        }

        let cpx = truthy(jdata_field(a, "_ArrayIsComplex_"));
        let sparse = truthy(jdata_field(a, "_ArrayIsSparse_"));
        let ord = text_of(jdata_field(a, "_ArrayOrder_"));
        let order = if !ord.is_empty() && matches!(ord.as_bytes()[0], b'c' | b'C' | b'f' | b'F') {
            Order::ColMajor
        } else {
            Order::RowMajor
        };

        let mut size = uint_list(sz, "_ArraySize_")?;

        if let Some(shape) = jdata_field(a, "_ArrayShape_") {
            return self.shaped(shape, dt, &size, data);
        }

        if size.is_empty() {
            // no size: the data's own shape
            if let Some(d) = data.and_then(|d| d.ndarray_ref()) {
                size = d.dims.clone();
            } else if let Some(d) = data {
                let mut v = Vec::new();
                numbers(d, &mut v)?;
                size = vec![v.len() as u64];
            }
        }

        let numel = product(&size)?;
        let zipsize = uint_list(jdata_field(a, "_ArrayZipSize_"), "_ArrayZipSize_")?;
        let method = method_of(jdata_field(a, "_ArrayZipType_"));
        let big = text_of(jdata_field(a, "_ArrayZipEndian_")) == "big";

        if zd.is_some() && method.is_empty() {
            return Err(bad("_ArrayZipData_ without _ArrayZipType_"));
        }

        if sparse {
            return self.sparse_array(dt, &size, cpx, data, zd, &method, &zipsize, big);
        }

        // the stored element type: logical and char payloads are bytes and code
        // units
        let st = dt;
        let es = st.size();
        let count = numel as usize * if cpx { 2 } else { 1 };
        let total = count * es;
        let constant = match zd {
            Some(z) => {
                let elem = if cpx { 2 * es } else { es };
                constant_bytes(z, jdata_field(a, "_ArrayChunks_"), &size, elem)?
            }
            None => 0,
        };
        plausible_size(total, count, dt, data, zd, &method, constant)?;

        if dt == DType::Char {
            return self.chars(a, &size, order, data, zd, &method, &zipsize, big);
        }

        if zd.is_some() || (!cpx && self.direct(order, &size)) {
            // straight into the result's memory; faulted in as it is written
            // when the payload might not fill it (see `loose_size`)
            let mut r = if zd.is_some() {
                // (`inflated` writes every byte, or fails)
                NdArray::make_to_fill(dt, &size, order, cpx, loose_size(total, zd, &method))?
            } else {
                NdArray::make(dt, &size, order, false)?
            };

            if let Some(zd) = zd {
                self.inflated(
                    a,
                    zd,
                    &method,
                    r.bytes_mut(),
                    total,
                    es,
                    &zipsize,
                    Some(&size),
                    order == Order::ColMajor,
                    if cpx { 2 } else { 1 },
                    st,
                )?;

                if big {
                    swap_elements(r.bytes_mut(), count, es);
                }
            } else if let Some(d) = data.and_then(|d| d.ndarray_ref()) {
                let shares = d.dtype == dt
                    && d.numel() == numel as usize
                    && (if d.dims == size {
                        d.order == order || d.order_free()
                    } else {
                        d.order == Order::RowMajor || d.order_free()
                    });

                if shares {
                    // the data are the array already: share them
                    r.buf = d.buf.clone();

                    if d.dims == size {
                        r.order = if d.order_free() { order } else { d.order };
                    }
                } else if d.dims == size
                    && d.numel() == numel as usize
                    && !d.order_free()
                    && d.order != order
                {
                    // an N-D container in the other order: its logical layout
                    // counts
                    let c = ndops::cast(d, dt)?;
                    r.order = c.order;
                    r.bytes_mut()[..total].copy_from_slice(&c.bytes()[..total]);
                } else {
                    self.raw_data(data.unwrap(), dt, numel as usize, r.bytes_mut())?;
                }
            } else if let Some(d) = data {
                self.raw_data(d, dt, numel as usize, r.bytes_mut())?;
            }

            if dt == DType::Bool && !cpx {
                for b in r.bytes_mut() {
                    *b = u8::from(*b != 0);
                }
            }

            return Ok(Some(self.finish(r)));
        }

        // through a buffer: complex planes, or a transpose to come
        let mut pre = try_zeroed_vec(total)?;

        if let Some(d) = data {
            self.raw_data(d, st, count, &mut pre)?;
        }

        let mut r = NdArray::make(dt, &size, order, cpx)?;

        if cpx {
            // row-major [2, N]: all real parts, then all imaginary parts
            let half = total / 2;
            ndops::join_complex(&pre, &pre[half..], r.bytes_mut(), numel as usize, es);
        } else {
            r.bytes_mut().copy_from_slice(&pre);

            if dt == DType::Bool {
                for b in r.bytes_mut() {
                    *b = u8::from(*b != 0);
                }
            }
        }

        Ok(Some(self.finish(r)))
    }

    /// Char arrays (UTF-16 code units): a row becomes text, a matrix a list of
    /// row texts.
    #[allow(clippy::too_many_arguments)]
    fn chars(
        &self,
        a: &Value,
        size: &[u64],
        order: Order,
        data: Option<&Value>,
        zd: Option<&Value>,
        method: &str,
        zipsize: &[u64],
        _big: bool,
    ) -> Result<Option<Value>> {
        let numel = product(size)?;
        let mut u = Vec::new();

        if let Some(zd) = zd {
            // compressed char data: one byte per element (8-bit, as the spec
            // has it); bytes have no byte order, so `big` does not apply
            let n1 = numel as usize;
            let mut pre = try_zeroed_vec(n1)?;
            self.inflated(
                a,
                zd,
                method,
                &mut pre,
                n1,
                1,
                zipsize,
                None,
                false,
                1,
                DType::UInt8,
            )?;

            for &b in &pre {
                u.push(b as f64);
            }
        } else if let Some(d) = data {
            numbers(d, &mut u)?;
        }

        if u.len() != numel as usize {
            return Err(bad("char data have the wrong number of elements"));
        }

        let longer = size.iter().filter(|&&d| d > 1).count();

        if longer <= 1 && (size.len() <= 1 || size[0] <= 1) {
            return Ok(Some(Value::string(text_of_chars(&u, 0, u.len(), 1))));
        }

        if size.len() != 2 {
            return Err(bad(
                "char arrays of more than two dimensions are not supported",
            ));
        }

        // rows of a 2-D char matrix
        let m = size[0] as usize;
        let n = size[1] as usize;
        let mut rows = Vec::with_capacity(m);

        for i in 0..m {
            rows.push(Value::string(if order == Order::RowMajor {
                text_of_chars(&u, i * n, n, 1)
            } else {
                text_of_chars(&u, i, n, m)
            }));
        }

        Ok(Some(Value::list(rows)))
    }

    /// A sparse array in its normal form: `_ArrayData_` an R x nnz row-major
    /// double NDArray.
    #[allow(clippy::too_many_arguments)]
    fn sparse_array(
        &self,
        dt: DType,
        size: &[u64],
        cpx: bool,
        data: Option<&Value>,
        zd: Option<&Value>,
        method: &str,
        zipsize: &[u64],
        big: bool,
    ) -> Result<Option<Value>> {
        if size.len() != 2 {
            return Err(bad("a sparse array must be 2-D"));
        }

        let colvec = size[1] == 1;
        let rowvec = size[0] == 1 && size[1] != 1;
        let r = (if colvec || rowvec { 1 } else { 2 }) + if cpx { 2 } else { 1 };
        let mut v = Vec::new();

        if let Some(zd) = zd {
            if zipsize.len() != 2 {
                return Err(bad(
                    "a compressed sparse array needs a 2-element _ArrayZipSize_",
                ));
            }

            let total = product(zipsize)? as usize * 8;
            v.resize(total / 8, 0.0);

            let mut buf = try_zeroed_vec(total)?;
            let z = payload_of(zd, self.input)?;
            inflate_into(method, &z, &mut buf, total, 0, total)?;

            if big {
                swap_elements(&mut buf, v.len(), 8);
            }

            for k in 0..v.len() {
                v[k] = f64::from_le_bytes(buf[k * 8..k * 8 + 8].try_into().unwrap());
            }
        } else if let Some(d) = data {
            numbers(d, &mut v)?;
        }

        if v.len() % r != 0 {
            return Err(bad(format!("sparse array data do not have {r} rows")));
        }

        let nnz = v.len() / r;
        // an R x nnz matrix stored column by column (MATLAB's [i; j; v] with
        // nnz columns written without _ArrayZipSize_ by old encoders) reads as
        // nnz x R row-major: detect by the shape
        let mut transposed = false;

        if let Some(d) = data.and_then(|d| d.ndarray_ref()) {
            if d.dims.len() == 2
                && d.dims[0] == nnz as u64
                && d.dims[1] == r as u64
                && r as u64 != nnz as u64
            {
                transposed = true;
            }
        } else if let Some(items) = data.and_then(|d| d.items_ref()) {
            if items.len() == nnz && nnz as u64 != r as u64 && nnz > 0 {
                if let Some(inner) = items[0].items_ref() {
                    if inner.len() == r {
                        transposed = true;
                    }
                }
            }
        }

        // the index rows must hold valid 1-based subscripts; some writers
        // (jsonlab's savebj with compression) stored the R x nnz block
        // interleaved, one nonzero after another: when the row-major reading is
        // not valid but that one is, take it
        let nidx = if colvec || rowvec { 1 } else { 2 };

        let valid = |inter: bool| -> bool {
            for row in 0..nidx {
                let lim = if nidx == 2 {
                    size[row] as f64
                } else {
                    size[0].max(size[1]) as f64
                };

                for k in 0..nnz {
                    let x = if inter {
                        v[k * r + row]
                    } else {
                        v[row * nnz + k]
                    };

                    if !(x >= 1.0 && x <= lim) || x != x.floor() {
                        return false;
                    }
                }
            }

            true
        };

        if !transposed && nnz > 1 && !valid(false) && valid(true) {
            transposed = true;
        }

        let mut d = NdArray::make(
            DType::Double,
            &[r as u64, nnz as u64],
            Order::RowMajor,
            false,
        )?;

        for row in 0..r {
            for k in 0..nnz {
                let x = if transposed {
                    v[k * r + row]
                } else {
                    v[row * nnz + k]
                };
                let at = (row * nnz + k) * 8;
                d.bytes_mut()[at..at + 8].copy_from_slice(&x.to_le_bytes());
            }
        }

        // vectors carry one index row: make both explicit
        if r == 1 + if cpx { 2 } else { 1 } && nnz > 0 {
            let mut f = NdArray::make(
                DType::Double,
                &[r as u64 + 1, nnz as u64],
                Order::RowMajor,
                false,
            )?;

            for k in 0..nnz {
                let x = f64::from_le_bytes(d.bytes()[k * 8..k * 8 + 8].try_into().unwrap());
                f.bytes_mut()[k * 8..k * 8 + 8]
                    .copy_from_slice(&if colvec { x } else { 1.0 }.to_le_bytes());
                f.bytes_mut()[(nnz + k) * 8..(nnz + k) * 8 + 8]
                    .copy_from_slice(&if colvec { 1.0 } else { x }.to_le_bytes());
            }

            f.bytes_mut()[2 * nnz * 8..2 * nnz * 8 + (r - 1) * nnz * 8]
                .copy_from_slice(&d.bytes()[nnz * 8..nnz * 8 + (r - 1) * nnz * 8]);
            d = f;
        }

        let mut m = vec![
            ("_ArrayType_".to_string(), Value::string(dt.name())),
            (
                "_ArraySize_".to_string(),
                Value::nd(NdArray::from_bytes(
                    DType::UInt64,
                    vec![2],
                    Order::RowMajor,
                    false,
                    size.iter().flat_map(|&x| x.to_le_bytes()).collect(),
                )?),
            ),
        ];

        if cpx {
            m.push(("_ArrayIsComplex_".to_string(), Value::Bool(true)));
        }

        m.push(("_ArrayIsSparse_".to_string(), Value::Bool(true)));
        m.push(("_ArrayData_".to_string(), Value::nd(d)));

        Ok(Some(Value::map(m)))
    }

    /// `_ArrayShape_`: "range" is decoded; the other shapes stay annotated.
    fn shaped(
        &self,
        shape: &Value,
        dt: DType,
        size: &[u64],
        data: Option<&Value>,
    ) -> Result<Option<Value>> {
        let kind = shape.as_str().unwrap_or("");

        if kind != "range" {
            return Ok(None);
        }

        let Some(data) = data else {
            return Ok(None);
        };

        let mut ends = Vec::new();
        numbers(data, &mut ends)?;

        if ends.len() != 2 {
            return Err(bad("a range needs a start and an end"));
        }

        let n = product(size)?;
        let mut x = vec![0f64; n as usize];

        for (k, slot) in x.iter_mut().enumerate() {
            *slot = if n == 1 {
                ends[0]
            } else {
                ends[0] + (ends[1] - ends[0]) * k as f64 / (n - 1) as f64
            };
        }

        if n > 0 {
            x[n as usize - 1] = if n == 1 { ends[0] } else { ends[1] };
        }

        let mut r = NdArray::make(dt, size, Order::RowMajor, false)?;

        for (k, xv) in x.iter().enumerate() {
            ndops::convert(
                &xv.to_le_bytes(),
                DType::Double,
                &mut r.bytes_mut()[k * dt.size()..],
                dt,
                1,
            );
        }

        Ok(Some(Value::nd(r)))
    }

    /// A `_ByteStream_` node as a Byte NDArray, or `None` when `v` is not one.
    fn bytestream(&self, v: &Value) -> Result<Option<Value>> {
        let Some(b) = jdata_field(v, "_ByteStream_") else {
            return Ok(None);
        };

        if v.size() != 1 {
            return Ok(None);
        }

        // the payload as an annotated array (as jdai 0.2.0 wrote it in JSON,
        // YAML, UBJSON and MessagePack): decoded first, so its numbers become
        // the byte array payload_of reads (C++ does the same)
        let mut inner = false;
        let dec = if b.is_object() {
            self.any(b, &mut inner)?
        } else {
            Value::Null
        };
        let z = payload_of(if inner { &dec } else { b }, self.input)?;
        let mut r = NdArray::make(DType::Byte, &[z.n() as u64], Order::RowMajor, false)?;

        if z.n() != 0 {
            r.bytes_mut()[..z.n()].copy_from_slice(&z.p);
        }

        Ok(Some(Value::nd(r)))
    }

    /// Decode `v`; `changed` tells whether the result differs from `v`. A list
    /// or object is decoded on a new stack segment when the stack runs low.
    fn any(&self, v: &Value, changed: &mut bool) -> Result<Value> {
        if v.is_array() || v.is_object() {
            crate::stack::guard(|| self.any_here(v, changed))
        } else {
            self.any_here(v, changed)
        }
    }

    fn any_here(&self, v: &Value, changed: &mut bool) -> Result<Value> {
        *changed = false;

        if v.is_string() {
            if self.o.special_strings {
                // the special strings are ASCII; a string holding bytes that are
                // not UTF-8 cannot be one of them, so it is kept as it is (C++
                // compares the std::string and keeps the bytes)
                if let Some(s) = v.as_bytes().ok().and_then(|b| std::str::from_utf8(b).ok()) {
                    if (s.len() == 5 || s.len() == 6)
                        && matches!(s, "_NaN_" | "_Inf_" | "-_Inf_" | "+_Inf_")
                    {
                        *changed = true;
                        return Ok(Value::number(
                            DType::Double,
                            match s {
                                "_NaN_" => f64::NAN,
                                "-_Inf_" => f64::NEG_INFINITY,
                                _ => f64::INFINITY,
                            },
                        ));
                    }
                }
            }

            return Ok(v.clone());
        }

        if let Some(items) = v.items_ref() {
            let mut out: Option<Vec<Value>> = None;

            for (k, x) in items.iter().enumerate() {
                let mut c = false;
                let d = self.any(x, &mut c)?;

                if c && out.is_none() {
                    *changed = true;
                    out = Some(items[..k].to_vec());
                }

                if let Some(out) = &mut out {
                    out.push(d);
                }
            }

            return match out {
                Some(out) => Ok(Value::list(out)),
                None => Ok(v.clone()),
            };
        }

        if v.is_object() {
            // an array decoded ahead in parallel: its result, or its members
            // decoded here when it was not an array after all (C++ Decoder::any
            // with pre)
            if let Some(pre) = self.pre.get() {
                if Decoder::job_node(v) {
                    let k = self.next_pre.get();
                    self.next_pre.set(k + 1);

                    let slot = pre
                        .get(k)
                        .ok_or_else(|| bad("a decoded array was missing"))?;
                    let r = slot
                        .lock()
                        .unwrap()
                        .take()
                        .unwrap_or_else(|| Err(bad("an array was not decoded")));

                    match r? {
                        Some(x) => {
                            *changed = true;
                            return Ok(x);
                        }
                        None => {
                            let saved = self.pre.get();
                            self.pre.set(None);
                            let d = self.any_members(v, changed)?;
                            self.pre.set(saved);
                            return Ok(d);
                        }
                    }
                }
            }

            if Decoder::job_node(v) {
                if let Some(r) = self.array(v)? {
                    *changed = true;
                    return Ok(r);
                }

                if let Some(r) = self.bytestream(v)? {
                    *changed = true;
                    return Ok(r);
                }
            }

            if Decoder::keyword_member(v) && self.o.enums {
                if let Some(r) = self.enumeration(v)? {
                    *changed = true;
                    return Ok(r);
                }
            }

            if Decoder::keyword_member(v) {
                if let Some(r) = self.array(v)? {
                    *changed = true;
                    return Ok(r);
                }

                if let Some(r) = self.bytestream(v)? {
                    *changed = true;
                    return Ok(r);
                }
            }

            return self.any_members(v, changed);
        }

        if let Some(a) = v.ndarray_ref() {
            if self.o.order != OrderMode::Keep {
                let r = self.finish(a.clone());
                *changed = true;
                return Ok(r);
            }
        }

        Ok(v.clone())
    }

    /// An enumeration (`_EnumKey_`, `_EnumValue_`) as the list it encodes;
    /// `None` when `v` is not one.
    fn enumeration(&self, v: &Value) -> Result<Option<Value>> {
        let (Some(k0), Some(c0)) = (jdata_field(v, "_EnumKey_"), jdata_field(v, "_EnumValue_"))
        else {
            return Ok(None);
        };

        // the members decoded first: the codes may be an annotated (compressed)
        // array
        let mut ch = false;
        let dv = self.any_members(v, &mut ch)?;
        let keys = jdata_field(&dv, "_EnumKey_").unwrap_or(k0).clone();
        let codes = jdata_field(&dv, "_EnumValue_").unwrap_or(c0).clone();
        let mut kv: Vec<Value> = Vec::new();

        if let Some(items) = keys.items_ref() {
            kv = items.to_vec();
        } else if let Some(a) = keys.ndarray_ref() {
            for k in 0..a.numel() {
                if a.dtype == DType::Char || a.dtype == DType::Byte {
                    kv.push(Value::string(String::from(a.bytes()[k] as char)));
                } else {
                    kv.push(Value::number(a.dtype, a.get(k)));
                }
            }
        } else {
            kv.push(keys); // a single key
        }

        // the codes in row-major order, and the shape to nest them in
        let mut c: Vec<u64> = Vec::new();
        let dims;

        if let Some(a) = codes.ndarray_ref() {
            let row = if a.order_free() {
                Cow::Borrowed(a)
            } else {
                Cow::Owned(a.to_order(Order::RowMajor))
            };

            dims = row.dims.clone();

            if !int_codes(&row, &mut c) {
                for k in 0..row.numel() {
                    let d = row.get(k);

                    if d < 0.0 || d.is_nan() || d != d.floor() {
                        return Err(bad("_EnumValue_ holds a value that is not a code"));
                    }

                    c.push(d as u64);
                }
            }
        } else if let Some(items) = codes.items_ref() {
            for x in items {
                if !x.is_number() {
                    return Err(bad("_EnumValue_ holds a value that is not a code"));
                }

                let d = x.as_double()?;

                if d.is_nan() || d < 0.0 {
                    return Err(bad("_EnumValue_ holds a value that is not a code"));
                }

                c.push(d as u64);
            }

            dims = vec![c.len() as u64];
        } else if codes.is_number() {
            c.push(codes.as_double()? as u64);
            dims = vec![1];
        } else {
            return Ok(None);
        }

        let mut flat = Vec::with_capacity(c.len());

        for &code in &c {
            if code as usize > kv.len() {
                return Err(bad("an _EnumValue_ code beyond _EnumKey_"));
            }

            flat.push(if code != 0 {
                kv[code as usize - 1].clone()
            } else {
                Value::Null
            });
        }

        // nested as the codes are (a vector: one list)
        let big = dims.iter().filter(|&&d| d > 1).count();

        if dims.len() <= 1 || big <= 1 {
            return Ok(Some(Value::list(flat)));
        }

        let mut at = 0usize;
        Ok(Some(Decoder::nest(&flat, &dims, 0, &mut at)?))
    }

    fn nest(flat: &[Value], dims: &[u64], d: usize, at: &mut usize) -> Result<Value> {
        crate::stack::guard_deep(d, || Decoder::nest_here(flat, dims, d, at))
    }

    fn nest_here(flat: &[Value], dims: &[u64], d: usize, at: &mut usize) -> Result<Value> {
        let mut items = Vec::new();

        for _ in 0..dims[d] {
            items.push(if d + 1 == dims.len() {
                let x = flat[*at].clone();
                *at += 1;
                x
            } else {
                Decoder::nest(flat, dims, d + 1, at)?
            });
        }

        Ok(Value::list(items))
    }

    /// An object's members decoded (the object itself when none changes).
    fn any_members(&self, v: &Value, changed: &mut bool) -> Result<Value> {
        *changed = false;
        let m = v.as_object()?;
        let mut out: Option<Vec<(Key, Value)>> = None;

        for (k, (name, x)) in m.iter().enumerate() {
            let mut c = false;
            let d = self.any(x, &mut c)?;

            if c && out.is_none() {
                *changed = true;
                out = Some(m[..k].to_vec());
            }

            if let Some(out) = &mut out {
                out.push((name.clone(), d));
            }
        }

        match out {
            Some(out) => Ok(Value::map(out)),
            None => Ok(v.clone()),
        }
    }
}

/// Sizes as the smallest unsigned type holding them (what jsonlab writes).
fn uint_row(d: &[u64]) -> Value {
    let mx = d.iter().copied().max().unwrap_or(0);
    let t = if mx <= 255 {
        DType::UInt8
    } else if mx <= 65535 {
        DType::UInt16
    } else if mx <= 4_294_967_295 {
        DType::UInt32
    } else {
        DType::UInt64
    };

    let mut a = NdArray::make(t, &[d.len() as u64], Order::RowMajor, false).expect("a small array");
    let es = t.size();

    for (k, &x) in d.iter().enumerate() {
        a.bytes_mut()[k * es..k * es + es].copy_from_slice(&x.to_le_bytes()[..es]);
    }

    Value::nd(a)
}

/// The encoder: writes NDArrays as annotations where they need one.
struct Encoder<'a> {
    o: &'a EncodeOptions,
    /// The annotations made already, in visit order, and how many are used.
    pre: Option<(&'a [EncSlot], AtomicUsize)>,
}

impl Encoder<'_> {
    /// Whether an array needs an annotation.
    fn needs(&self, a: &NdArray) -> bool {
        if a.dtype == DType::Char {
            return a.complex;
        }

        if a.numel() == 0 {
            // nothing to compress; annotated when asked, so the type and shape
            // survive
            return a.complex
                || self.o.annotate
                || (self.o.annotate_nd && a.dims.len() > 2)
                || (self.o.annotate_bool && a.dtype == DType::Bool);
        }

        a.complex
            || self.o.annotate
            || (self.o.annotate_nd && a.dims.len() > 2)
            || (self.o.annotate_bool && a.dtype == DType::Bool)
            || (!self.o.compression.is_empty() && a.numel() as u64 > self.o.compress_min)
    }

    /// The codec applied first: the last of several (comma-separated, as
    /// `_ArrayZipType_` lists them), else the only one.
    fn first_applied(&self) -> String {
        match self.o.compression.rfind(',') {
            Some(c) => self.o.compression[c + 1..].to_string(),
            None => self.o.compression.clone(),
        }
    }

    /// Whether the codec codes labels with their neighbours (labelac): it takes
    /// the shape, and no byte shuffle.
    fn label_codec(&self) -> bool {
        matches!(self.first_applied().as_str(), "labelac" | "slabelac")
    }

    /// `_ArrayZipType_`: the codec's name, or the list of several.
    fn zip_type(&self) -> Value {
        if !self.o.compression.contains(',') {
            return Value::string(self.o.compression.clone());
        }

        Value::list(
            methods_of(&self.o.compression)
                .into_iter()
                .map(Value::string)
                .collect(),
        )
    }

    /// Compressed bytes of `n` bytes of `es`-byte elements; `nx`, `ny` the two
    /// fastest dimensions (for labelac; 0: one row).
    fn payload(&self, p: &[u8], n: usize, es: usize, nx: u64, ny: u64) -> Result<Value> {
        let shuffle = if self.label_codec() {
            0
        } else if self.o.shuffle < 0 {
            es
        } else {
            self.o.shuffle as usize
        };

        if shuffle > 1 && n.is_multiple_of(shuffle) {
            return with_scratch(&SCRATCH, n, |s| {
                shuffle::shuffle_bytes(p, s, n / shuffle, shuffle);
                self.coded(s, es, nx, ny)
            });
        }

        self.coded(p, es, nx, ny)
    }

    /// [`Encoder::payload`] of bytes shuffled already.
    fn coded(&self, data: &[u8], es: usize, nx: u64, ny: u64) -> Result<Value> {
        let n = data.len();
        let o = zmat::Options {
            nthread: self.o.threads,
            ..Default::default()
        };

        // several codecs: applied from the last in the list to the first (a
        // label codec, which takes the shape, only as the first applied)
        let ms = methods_of(&self.o.compression);
        let m0 = ms.last().cloned().unwrap_or_default();

        for m in &ms[..ms.len().saturating_sub(1)] {
            if m == "labelac" || m == "slabelac" {
                return Err(bad(
                    "labelac and slabelac can only be the first codec applied (the last in the list)",
                ));
            }
        }

        // labelac and slabelac code a label array with its neighbours' contexts,
        // so they take the array's shape — the two fastest dimensions — and are
        // called directly rather than through the method table, which codes the
        // bytes as one row (C++ jdata.cpp's payload does the same). With the real
        // element size the codec also sees the array's own values, so it rejects
        // more than 65536 distinct ones (not a label array) as C++ does; the
        // one-row table path, reading bytes, could not. `nx` 0 means one row, as
        // the caller's; C++ turns that into the element count here.
        let mut z = if m0 == "slabelac" || m0 == "labelac" {
            let nx_eff = if nx != 0 { nx } else { (n / es.max(1)) as u64 };

            if m0 == "slabelac" {
                jdai_codecs::labelac::slabelac_compress(data, es, nx_eff, ny)?
            } else {
                jdai_codecs::labelac::labelac_compress(data, es, nx_eff, ny)?
            }
        } else {
            zmat::compress(&m0, data, self.o.level, &o)?
        };

        for m in ms.iter().take(ms.len() - 1).rev() {
            z = zmat::compress(m, &z, self.o.level, &o)?;
        }

        if self.o.base64 {
            // JSON: the payload's Base64 text, unless the codec's output is text
            // already (the base64 codec's, applied last: stored as the string)
            if ms.first().is_some_and(|s| s == "base64") {
                return Ok(Value::string(String::from_utf8_lossy(&z)));
            }

            // Base64 text is ASCII: stored as it is, without a UTF-8 pass
            return Ok(Value::string_bytes(base64::encode(&z, 1)));
        }

        // the codec's own buffer, unless much of it is spare
        if z.capacity() > z.len() + z.len() / 8 {
            z.shrink_to_fit();
        }

        let n = z.len() as u64;
        Ok(Value::nd(NdArray::from_bytes(
            DType::UInt8,
            vec![n],
            Order::RowMajor,
            false,
            z,
        )?))
    }

    /// Whether an array of n bytes (one plane of a complex one) without a chunk
    /// shape is stored in blocks (C++ `in_blocks`).
    fn in_blocks(&self, n: usize) -> bool {
        if self.o.block_bytes == 0
            || self.o.shuffle == 0
            || self.o.base64
            || n / 4 < self.o.block_bytes
        {
            return false;
        }

        match self.o.compression.as_str() {
            "zstd" => self.o.level <= 9,
            "lz4" | "lz4hc" | "zlib" | "gzip" => true,
            _ => false,
        }
    }

    /// The annotation `m` of array `a`, finished with its chunks (C++
    /// `chunked`). `pre`: the array's own bytes, complex pairs too, except for
    /// flat chunks (ranges of the real parts, then of the imaginary parts).
    #[allow(clippy::too_many_arguments)]
    fn chunked(
        &self,
        a: &NdArray,
        pre: &[u8],
        dt: DType,
        colmajor: bool,
        es: usize,
        zs: &[u64],
        mut m: Vec<(String, Value)>,
        cs_in: Vec<u64>,
    ) -> Result<Value> {
        let flat = cs_in.len() == 1;
        let mut cs = cs_in;

        if !flat {
            if cs.len() > a.dims.len() {
                return Err(bad("chunks have more dimensions than the array"));
            }

            for &d in &a.dims[cs.len()..] {
                cs.push(d);
            }

            for (k, c) in cs.iter_mut().enumerate() {
                if *c == 0 {
                    return Err(bad("chunks hold a zero"));
                }

                let hi = a.dims[k].max(1);
                *c = (*c).max(1).min(hi).max(1);
            }
        } else if cs[0] == 0 {
            return Err(bad("chunks hold a zero"));
        }

        let g = chunk_grid(
            &cs,
            pre.len(),
            es,
            zs,
            if flat { None } else { Some(&a.dims) },
            colmajor,
            if a.complex { 2 } else { 1 },
        )?;

        let ntiles = g.ntiles;
        let parts: Vec<Mutex<Option<Value>>> = (0..ntiles).map(|_| Mutex::new(None)).collect();
        let failed = AtomicBool::new(false);

        // one tile's bytes: compressed, or stored as a constant
        let code = |c: u64, src: &[u8]| -> Result<Value> {
            let tb = src.len();

            if self.o.chunk_constants {
                if let Some(v) = Encoder::constant_tile(src, tb, es, g.planes, dt) {
                    return Ok(v);
                }
            }

            let (mut nx, mut ny) = (0u64, 1u64);

            if !flat && g.planes == 1 && self.label_codec() {
                // the tile's own two fastest extents
                let (_, ext) = g.tile(c);

                if !ext.is_empty() {
                    nx = if colmajor {
                        ext[0]
                    } else {
                        *ext.last().unwrap()
                    };
                    ny = if ext.len() > 1 {
                        if colmajor {
                            ext[1]
                        } else {
                            ext[ext.len() - 2]
                        }
                    } else {
                        1
                    };
                }
            }

            self.payload(src, tb, es, nx, ny)
        };

        // each tile on its own thread, gathered into that thread's buffer

        on_threads(ntiles, pre.len(), |c| {
            if failed.load(Ordering::Relaxed) {
                return;
            }

            let c = c as u64;
            let tb = g.tile_numel(c) as usize * es * g.planes;

            let r = if g.planes == 1 && g.contiguous(c) {
                let off = g.first(c) as usize * es;
                code(c, &pre[off..off + tb])
            } else {
                with_scratch(&TILE, tb, |tile| {
                    if g.planes == 2 {
                        g.gather_pairs(c, pre, tile);
                    } else {
                        g.gather(c, pre, tile);
                    }

                    code(c, tile)
                })
            };

            match r {
                Ok(v) => *parts[c as usize].lock().unwrap() = Some(v),
                Err(_) => failed.store(true, Ordering::Relaxed),
            }
        });

        if failed.load(Ordering::Relaxed) {
            return Err(bad("a chunk could not be encoded"));
        }

        m.push(("_ArrayChunks_".to_string(), uint_row(&cs)));

        if self.o.chunk_index && !self.o.base64 {
            // the byte offsets of the chunks are filled in by the BJData writer
            let ix = NdArray::make(DType::UInt64, &[ntiles as u64 + 1], Order::RowMajor, false)?;
            m.push(("_ArrayChunkIndex_".to_string(), Value::nd(ix)));
        }

        let list: Vec<Value> = parts
            .iter()
            .map(|p| p.lock().unwrap().take().unwrap_or(Value::Null))
            .collect();

        m.push(("_ArrayZipData_".to_string(), Value::list(list)));
        Ok(Value::map(m))
    }

    /// Whether a tile's elements are all one value (imaginary parts 0) that a
    /// number keeps exactly; `Some`: that number.
    fn constant_tile(p: &[u8], n: usize, es: usize, planes: usize, dt: DType) -> Option<Value> {
        let pb = n / planes;

        if pb < es {
            return None;
        }

        for k in (es..pb).step_by(es) {
            if p[k..k + es] != p[0..es] {
                return None;
            }
        }

        if p[pb..].iter().any(|&b| b != 0) {
            return None;
        }

        let mut db = [0u8; 8];
        ndops::convert(&p[0..es], dt, &mut db, DType::Double, 1);
        let d = f64::from_le_bytes(db);
        let mut back = [0u8; 16];
        ndops::convert(&d.to_le_bytes(), DType::Double, &mut back, dt, 1);

        if back[..es] != p[0..es] && !d.is_nan() {
            return None; // a 64-bit integer a double cannot hold
        }

        // (-0.0 stays a double: the integer 0 has no sign)
        let negzero = d == 0.0 && d.is_sign_negative();

        Some(if d == d.floor() && d.abs() < 2147483647.0 && !negzero {
            Value::integer(d as i64, DType::Int32)
        } else {
            Value::number(DType::Double, d)
        })
    }

    /// The annotation of one array (C++ `annotate`).
    fn annotate(&self, a0: &NdArray) -> Result<Value> {
        let keep = self.o.keep_order && a0.order == Order::ColMajor && !a0.order_free();
        let a;
        let owned;

        if keep || a0.order == Order::RowMajor || a0.order_free() {
            a = Cow::Borrowed(a0);
        } else {
            owned = a0.to_order(Order::RowMajor);
            a = Cow::Owned(owned);
        }

        let numel = a.numel();
        let es = a.dtype.size();
        let mut m = vec![
            (
                // a byte array's name is "byte", not uint8: it reads back as
                // bytes, where a uint8 array reads back as a uint8 array (as
                // the C++ annotates it)
                "_ArrayType_".to_string(),
                Value::string(if a.dtype == DType::Byte {
                    "byte"
                } else {
                    a.dtype.name()
                }),
            ),
            ("_ArraySize_".to_string(), uint_row(&a.dims)),
        ];

        if keep {
            m.push(("_ArrayOrder_".to_string(), Value::string("c")));
        }

        if a.complex {
            m.push(("_ArrayIsComplex_".to_string(), Value::Bool(true)));
        }

        // the pre-processed array: the flat data, or [real parts; imaginary parts]
        let dt = if matches!(a.dtype, DType::Bool | DType::Byte) {
            DType::UInt8
        } else {
            a.dtype
        };

        // a complex array's planes are made only where both are stored whole
        // (N-D tiles take theirs from the pairs); any other array's bytes are
        // its own, read in place (C++ shares the buffer): copying a large
        // array to relabel its shape cost a pass over it on every save
        let split = || -> Result<Option<NdArray>> {
            if !a.complex {
                return Ok(None);
            }

            let mut p = NdArray::make(dt, &[2, numel as u64], Order::RowMajor, false)?;
            let (re, im) = p.bytes_mut().split_at_mut(numel * es);
            ndops::split_complex(a.bytes(), re, im, numel, es);
            Ok(Some(p))
        };

        let zip = !self.o.compression.is_empty() && numel as u64 > self.o.compress_min;

        if !zip {
            let pre = match split()? {
                Some(p) => p,
                None => {
                    let mut p = (*a).clone();
                    p.dtype = dt;
                    p.dims = vec![numel as u64];
                    p.order = Order::RowMajor;
                    p
                }
            };
            m.push(("_ArrayData_".to_string(), Value::nd(pre)));
            return Ok(Value::map(m));
        }

        if self.o.shuffle != 0 && !self.label_codec() {
            m.push((
                "_ArrayShuffle_".to_string(),
                Value::integer(
                    if self.o.shuffle < 0 {
                        es as i64
                    } else {
                        self.o.shuffle
                    },
                    DType::Int32,
                ),
            ));
        }

        let zs = [if a.complex { 2 } else { 1 }, numel as u64];
        m.push(("_ArrayZipSize_".to_string(), uint_row(&zs)));
        m.push(("_ArrayZipType_".to_string(), self.zip_type()));

        let cs = if self.o.chunk_auto {
            auto_chunks(&a.dims, es * if a.complex { 2 } else { 1 })
        } else if self.o.chunks.is_empty() && self.in_blocks(numel * es) {
            block_chunks(&a.dims, es, self.o.block_bytes, keep)
        } else {
            self.o.chunks.clone()
        };

        let planes = if cs.len() > 1 { None } else { split()? };
        let pre: &[u8] = match &planes {
            Some(p) => p.bytes(),
            None => a.bytes(),
        };

        if !cs.is_empty() {
            return self.chunked(&a, pre, dt, keep, es, &zs, m, cs);
        }

        // (labelac: the array's two fastest dimensions, the last ones, or the
        // first ones when it is kept column-major; a complex array's planes as
        // rows)
        let (mut nx, mut ny) = (0u64, 1u64);

        if !a.complex && !a.dims.is_empty() {
            nx = if keep {
                a.dims[0]
            } else {
                *a.dims.last().unwrap()
            };
            ny = if a.dims.len() > 1 {
                if keep {
                    a.dims[1]
                } else {
                    a.dims[a.dims.len() - 2]
                }
            } else {
                1
            };
        }

        m.push((
            "_ArrayZipData_".to_string(),
            self.payload(pre, pre.len(), es, nx, ny)?,
        ));
        Ok(Value::map(m))
    }

    /// The arrays of a tree that need an annotation, in the order
    /// [`Encoder::any`] visits them.
    fn collect<'v>(&self, v: &'v Value, jobs: &mut Vec<&'v NdArray>) {
        if v.is_array() || v.is_object() {
            crate::stack::guard(|| self.collect_here(v, jobs));
        } else {
            self.collect_here(v, jobs);
        }
    }

    fn collect_here<'v>(&self, v: &'v Value, jobs: &mut Vec<&'v NdArray>) {
        if let Some(a) = v.ndarray_ref() {
            if self.needs(a) {
                jobs.push(a);
            }
        } else if let Some(items) = v.items_ref() {
            for x in items {
                self.collect(x, jobs);
            }
        } else if let Some(m) = v.members_ref() {
            for (name, x) in m {
                // a _ByteStream_ member's payload is written as it is, never
                // annotated: it is not a job (C++ collect skips it too)
                if !byte_stream_member(name, x) {
                    self.collect(x, jobs);
                }
            }
        }
    }

    /// A list of strings (and nulls) with few distinct ones as an enumeration;
    /// `None` if not one.
    fn enumerate(&self, v: &Value) -> Result<Option<Value>> {
        let items = v.as_array()?;
        let n = items.len();

        if !self.o.enums || (n as u64) < self.o.enum_min || n == 0 {
            return Ok(None);
        }

        let limit = (n as f64 * self.o.enum_ratio) as usize;
        // the enum table is keyed by the strings' raw bytes, so a string that
        // is not UTF-8 is enumerated like any other (C++'s std::string keys)
        let mut index: HashMap<Box<[u8]>, u32> = HashMap::new();
        let mut keys: Vec<usize> = Vec::new();
        let mut codes = vec![0u32; n];

        for (k, x) in items.iter().enumerate() {
            if x.is_null() {
                codes[k] = 0;
                continue;
            }

            let Some(s) = x.as_bytes().ok() else {
                return Ok(None);
            };

            if let Some(&code) = index.get(s) {
                codes[k] = code;
                continue;
            }

            if keys.len() >= limit {
                return Ok(None); // too many distinct strings
            }

            keys.push(k);
            // 1-based: code 0 means null (C++ stores keys.size() after the push)
            index.insert(s.to_vec().into_boxed_slice(), keys.len() as u32);
            codes[k] = keys.len() as u32;
        }

        if keys.is_empty() {
            return Ok(None);
        }

        let t = if keys.len() < 256 {
            DType::UInt8
        } else if keys.len() < 65536 {
            DType::UInt16
        } else {
            DType::UInt32
        };

        let mut c = NdArray::make(t, &[n as u64], Order::RowMajor, false)?;
        let es = t.size();

        for (k, &code) in codes.iter().enumerate() {
            c.bytes_mut()[k * es..k * es + es].copy_from_slice(&(code as u64).to_le_bytes()[..es]);
        }

        let kv: Vec<Value> = keys.iter().map(|&k| items[k].clone()).collect();
        let mut m = vec![("_EnumKey_".to_string(), Value::list(kv))];

        // the codes are not among the collected jobs: annotated here when they
        // are compressed; else a plain integer list (their type does not
        // matter, and readers such as jsonlab's take that best)
        let zip = !self.o.compression.is_empty() && c.numel() as u64 > self.o.compress_min;
        m.push((
            "_EnumValue_".to_string(),
            if zip {
                self.annotate(&c)?
            } else {
                Value::nd(c)
            },
        ));

        Ok(Some(Value::map(m)))
    }

    /// Whether encoding leaves `v` as it is: no array to annotate, no list of
    /// strings long enough to be an enumeration (a walk without copies).
    fn plain(&self, v: &Value) -> bool {
        if v.is_array() || v.is_object() {
            crate::stack::guard(|| self.plain_here(v))
        } else {
            self.plain_here(v)
        }
    }

    fn plain_here(&self, v: &Value) -> bool {
        if let Some(a) = v.ndarray_ref() {
            return !self.needs(a);
        }

        if let Some(arr) = v.items_ref() {
            if self.o.enums && (arr.len() as u64) >= self.o.enum_min {
                for x in arr {
                    if x.is_string() {
                        return false; // may be an enumeration: the full pass decides
                    }

                    if !x.is_null() {
                        break;
                    }
                }
            }

            return arr.iter().all(|x| plain_scalar(x) || self.plain(x));
        }

        if let Some(m) = v.members_ref() {
            return m.iter().all(|(_, x)| plain_scalar(x) || self.plain(x));
        }

        true
    }

    /// Encode one value (C++ `Encoder::any`).
    /// A `_ByteStream_` member's payload: its bytes as Base64 text when the
    /// format is text (JSON, YAML), else the byte array as it is — never
    /// annotated as an array (C++ `byte_payload`).
    fn byte_payload(&self, x: &Value) -> Result<Value> {
        if !self.o.base64 {
            return Ok(x.clone());
        }

        let a = x.as_ndarray()?;
        Ok(Value::string(String::from_utf8_lossy(&base64::encode(
            a.bytes(),
            1,
        ))))
    }

    /// Encode `v`; a list or object on a new stack segment when the stack runs
    /// low.
    fn any(&self, v: &Value) -> Result<Value> {
        if v.is_array() || v.is_object() {
            crate::stack::guard(|| self.any_here(v))
        } else {
            self.any_here(v)
        }
    }

    fn any_here(&self, v: &Value) -> Result<Value> {
        if let Some(a) = v.ndarray_ref() {
            if !self.needs(a) {
                return Ok(v.clone());
            }

            if let Some((done, next)) = &self.pre {
                let k = next.fetch_add(1, Ordering::Relaxed);
                return done[k]
                    .lock()
                    .unwrap()
                    .take()
                    .unwrap_or_else(|| Err(bad("an array was not encoded")));
            }

            return self.annotate(a);
        }

        if v.is_array() {
            if let Some(en) = self.enumerate(v)? {
                return Ok(en);
            }
        }

        // a list or object is built again only from its first changed item:
        // else it is shared as it is
        if let Some(arr) = v.items_ref() {
            let mut items: Option<Vec<Value>> = None;

            for (k, x) in arr.iter().enumerate() {
                let nx = self.any(x)?;

                if items.is_none() && !kept(&nx, x) {
                    items = Some(arr[..k].to_vec());
                }

                if let Some(items) = &mut items {
                    items.push(nx);
                }
            }

            return match items {
                // (a struct array's mark is kept)
                Some(items) if v.is_records() => Ok(Value::records(items)),
                Some(items) => Ok(Value::list(items)),
                None => Ok(v.clone()),
            };
        }

        if let Some(obj) = v.members_ref() {
            let mut m: Option<Vec<(Key, Value)>> = None;

            for (k, (name, x)) in obj.iter().enumerate() {
                // a _ByteStream_ member's payload goes out as it is (Base64
                // text in JSON and YAML), never annotated (C++ byte_payload)
                let nx = if byte_stream_member(name, x) {
                    self.byte_payload(x)?
                } else {
                    self.any(x)?
                };

                if m.is_none() && !kept(&nx, x) {
                    m = Some(obj[..k].to_vec());
                }

                if let Some(m) = &mut m {
                    m.push((name.clone(), nx));
                }
            }

            return match m {
                Some(m) => Ok(Value::map(m)),
                None => Ok(v.clone()),
            };
        }

        Ok(v.clone())
    }
}

/// Whether object member `name` is a `_ByteStream_` of bytes: the key (in
/// either of the two escapes some writers use for the underscore) and a
/// non-complex one-byte-per-element, non-Char array. Its payload is written
/// as it is, never annotated (C++ `byte_stream`).
fn byte_stream_member(name: &Key, x: &Value) -> bool {
    (name.as_bytes() == b"_ByteStream_"
        || name.as_bytes() == b"x0x5F_ByteStream_"
        || name.as_bytes() == b"x_ByteStream_")
        && x.as_ndarray()
            .is_ok_and(|a| !a.complex && a.dtype.size() == 1 && a.dtype != DType::Char)
}

/// Whether a value has nothing inside it to encode.
fn plain_scalar(v: &Value) -> bool {
    matches!(
        v,
        Value::Number(_) | Value::String(_) | Value::Null | Value::Bool(_)
    )
}

/// Whether an encoded value is the input itself (shared, not rebuilt): the
/// payload pointer equal, as C++ `Value::same`.
fn kept(x: &Value, y: &Value) -> bool {
    match (x, y) {
        (Value::String(a), Value::String(b)) => a.same(b),
        (Value::Array(a), Value::Array(b)) => Arc::ptr_eq(a, b),
        (Value::Object(a), Value::Object(b)) => Arc::ptr_eq(a, b),
        (Value::Nd(a), Value::Nd(b)) => Arc::ptr_eq(a, b),
        (Value::Ext(a), Value::Ext(b)) => Arc::ptr_eq(a, b),
        (Value::BigNum(a), Value::BigNum(b)) => a.same(b),
        // (nothing here changes one of these into another)
        (Value::Null, Value::Null)
        | (Value::Bool(_), Value::Bool(_))
        | (Value::Number(_), Value::Number(_)) => true,
        _ => false,
    }
}

/// Decode the annotations in a value tree (other values pass through
/// unchanged); C++ `jdata_decode`.
///
/// # Errors
///
/// When an annotated node is damaged.
pub fn decode(v: &Value, o: &DecodeOptions) -> Result<Value> {
    decode_from(v, o, None)
}

/// [`decode`] for a value whose large payloads were left in the input; the
/// result holds none of them.
pub(crate) fn decode_in_place(v: Value, o: &DecodeOptions, input: InPlace<'_>) -> Result<Value> {
    let v = input.copied(v, true);
    Ok(input.copied(decode_from(&v, o, Some(input))?, false))
}

fn decode_from(v: &Value, o: &DecodeOptions, input: Option<InPlace<'_>>) -> Result<Value> {
    let d = Decoder {
        o,
        input,
        pre: Cell::new(None),
        next_pre: Cell::new(0),
    };
    let mut jobs = Vec::new();
    Decoder::collect(v, &mut jobs);

    if jobs.len() < 2 || threads() < 2 {
        let mut changed = false;
        return d.any(v, &mut changed);
    }

    // several arrays: decoded side by side, each with its share of the threads
    let done: Vec<DecSlot> = (0..jobs.len())
        .map(|_| Arc::new(Mutex::new(None)))
        .collect();
    let fail = AtomicBool::new(false);

    on_threads(jobs.len(), 0, |k| {
        if fail.load(Ordering::Relaxed) {
            return;
        }

        let dk = Decoder {
            o,
            input,
            pre: Cell::new(None),
            next_pre: Cell::new(0),
        };
        let r = match dk.array(jobs[k]) {
            Ok(Some(x)) => Ok(Some(x)),
            Ok(None) => dk.bytestream(jobs[k]),
            Err(e) => Err(e),
        };

        if r.is_err() {
            fail.store(true, Ordering::Relaxed);
        }

        *done[k].lock().unwrap() = Some(r);
    });

    if fail.load(Ordering::Relaxed) {
        return Err(bad("an array could not be decoded"));
    }

    // the walk takes the decoded arrays as it meets them, in visit order (C++
    // `d.pre = &done; return d.any(v, changed)`)
    d.pre.set(Some(&done));
    let mut changed = false;
    d.any(v, &mut changed)
}

/// Whether an object with a member of this name may be one [`decode`] turns
/// into another value: an array (`_ArrayType_`, `_ArraySize_`, ...), a byte
/// stream or an enumeration, in any of the spellings `jdata_field` takes.
pub fn annotation_key(name: &[u8]) -> bool {
    let n = name
        .strip_prefix(b"x0x5F")
        .or_else(|| name.strip_prefix(b"x"))
        .unwrap_or(name);
    n.starts_with(b"_Array") || matches!(n, b"_ByteStream_" | b"_EnumKey_" | b"_EnumValue_")
}

/// Whether `v` is a node [`decode_array`] would try (an object with
/// `_ArrayType_` or `_ArraySize_` and `_ArrayData_` or `_ArrayZipData_`, or a
/// lone `_ByteStream_`).
pub fn is_annotated(v: &Value) -> bool {
    Decoder::job_node(v)
}

/// Decode several annotated nodes side by side; `out[k]` is the decoded value
/// of `nodes[k]` when `ok[k]`, else [`Value::Null`]. C++ `jdata_decode_many`.
///
/// # Errors
///
/// When a node is damaged.
pub fn decode_many(nodes: &[&Value], o: &DecodeOptions) -> Result<(Vec<Value>, Vec<bool>)> {
    let n = nodes.len();
    let mut out: Vec<Value> = (0..n).map(|_| Value::Null).collect();
    let mut ok = vec![false; n];

    if n == 0 {
        return Ok((out, ok));
    }

    let done: Vec<DecSlot> = (0..n).map(|_| Arc::new(Mutex::new(None))).collect();
    let fail = AtomicBool::new(false);

    on_threads(n, 0, |k| {
        if fail.load(Ordering::Relaxed) {
            return;
        }

        let d = Decoder {
            o,
            input: None,
            pre: Cell::new(None),
            next_pre: Cell::new(0),
        };
        let r = match d.array(nodes[k]) {
            Ok(Some(x)) => Ok(Some(x)),
            Ok(None) => d.bytestream(nodes[k]),
            Err(e) => Err(e),
        };

        if r.is_err() {
            fail.store(true, Ordering::Relaxed);
        }

        *done[k].lock().unwrap() = Some(r);
    });

    if fail.load(Ordering::Relaxed) {
        return Err(bad("an array could not be decoded"));
    }

    for (k, slot) in done.iter().enumerate() {
        if let Some(Ok(Some(x))) = slot.lock().unwrap().take() {
            out[k] = x;
            ok[k] = true;
        }
    }

    Ok((out, ok))
}

/// Decode one annotated array node; `None` when `v` is not one. C++
/// `jdata_decode_array`.
///
/// # Errors
///
/// When the node is damaged.
pub fn decode_array(v: &Value, o: &DecodeOptions) -> Result<Option<Value>> {
    if !v.is_object() {
        return Ok(None);
    }

    Decoder {
        o,
        input: None,
        pre: Cell::new(None),
        next_pre: Cell::new(0),
    }
    .array(v)
}

/// The region `[lo, hi)` (0-based, in `_ArraySize_` coordinates) of an
/// annotated array stored in N-D tiles, decoding only the tiles the region
/// meets; `None` when `v` is not such an array (decode it whole instead).
/// `fetch`: chunk element `c` of `_ArrayZipData_`, for an annotation read
/// without its chunks. C++ `jdata_decode_region`.
///
/// # Errors
///
/// When the region is outside the array, or a chunk is damaged.
pub fn decode_region(
    v: &Value,
    lo: &[u64],
    hi: &[u64],
    o: &DecodeOptions,
    fetch: Option<&dyn Fn(u64) -> Result<Value>>,
) -> Result<Option<Value>> {
    if !v.is_object() {
        return Ok(None);
    }

    Decoder {
        o,
        input: None,
        pre: Cell::new(None),
        next_pre: Cell::new(0),
    }
    .region(v, lo, hi, fetch)
}

/// Tiles of at most `block_bytes` that are each one run of the array's memory:
/// the fastest dimensions whole (the last ones; the first ones when
/// `colmajor`), the next one cut in even pieces, the others 1. `elem_bytes`:
/// one plane's, for a complex array to have `block_bytes` of each. C++
/// `block_chunks`.
pub fn block_chunks(
    dims: &[u64],
    elem_bytes: usize,
    block_bytes: usize,
    colmajor: bool,
) -> Vec<u64> {
    let nd = dims.len();
    let mut cs = vec![1u64; nd];
    let mut room = (block_bytes / elem_bytes.max(1)).max(1) as u64; // elements

    for j in 0..nd {
        let k = if colmajor { j } else { nd - 1 - j };
        let d = dims[k];

        if d > room {
            cs[k] = d.div_ceil(d.div_ceil(room));
            break;
        }

        cs[k] = d.max(1);
        room /= cs[k];
    }

    cs
}

/// The N-D tile shape `chunk_auto` gives an array of these dimensions (in
/// `_ArraySize_` order) and element size (both planes of a complex array):
/// empty, one payload, for arrays of fewer than 2 dimensions or under 2 MiB;
/// else tiles of about 256 KiB (arrays up to 64 MiB) or 1 MiB (larger ones).
/// Dimensions shorter than an even share are taken whole and the rest shared
/// out among the others, each edge a power of two. C++ `auto_chunks`.
pub fn auto_chunks(dims: &[u64], elem_bytes: usize) -> Vec<u64> {
    let nd = dims.len();
    let es = elem_bytes.max(1) as f64;
    let mut bytes = es;

    for &d in dims {
        bytes *= d as f64;
    }

    if nd < 2 || bytes < 2.0 * 1_048_576.0 {
        return Vec::new(); // one payload (zstd and zlib still split large ones)
    }

    // the elements of a tile, then the dimensions shorter than an even share
    // of them taken whole
    let mut left = if bytes <= 64.0 * 1_048_576.0 {
        262_144.0
    } else {
        1_048_576.0
    } / es;

    let mut cs = vec![0u64; nd];
    let mut open = nd;
    let mut edge = 1f64;

    let mut again = true;

    while again && open > 0 {
        again = false;
        edge = left.max(1.0).powf(1.0 / open as f64);

        for k in 0..nd {
            if cs[k] == 0 && (dims[k] as f64) <= edge {
                cs[k] = dims[k].max(1);
                left /= cs[k] as f64;
                open -= 1;
                again = true;
            }
        }
    }

    // the others share the rest evenly, as powers of two (rounded to the
    // nearest: C++ `floor(log2(edge) + 0.5)`)
    let e = 1u64 << (edge.log2() + 0.5).floor().clamp(0.0, 62.0) as u32;

    for k in 0..nd {
        if cs[k] == 0 {
            cs[k] = e.min(dims[k]);
        }
    }

    cs
}

/// Annotate the NDArrays in a value tree (and encode NaN/Inf as nothing: the
/// writers do); C++ `jdata_encode`.
///
/// # Errors
///
/// When an array cannot be compressed by the chosen method.
pub fn encode(v: &Value, o: &EncodeOptions) -> Result<Value> {
    let mut e = Encoder { o, pre: None };

    if e.plain(v) {
        return Ok(v.clone()); // nothing to encode (a document of plain values)
    }

    let mut jobs = Vec::new();
    e.collect(v, &mut jobs);

    if jobs.len() < 2 || threads() < 2 {
        return e.any(v);
    }

    // several arrays: annotated (and compressed) side by side, each with its
    // share of the threads
    let done: Vec<EncSlot> = (0..jobs.len())
        .map(|_| Arc::new(Mutex::new(None)))
        .collect();
    let fail = AtomicBool::new(false);
    let one = |k: usize| Encoder { o, pre: None }.annotate(jobs[k]);

    on_threads(jobs.len(), 0, |k| {
        if fail.load(Ordering::Relaxed) {
            return;
        }

        let r = one(k);

        if r.is_err() {
            fail.store(true, Ordering::Relaxed);
        }

        *done[k].lock().unwrap() = Some(r);
    });

    if fail.load(Ordering::Relaxed) {
        return Err(bad("an array could not be encoded"));
    }

    e.pre = Some((&done, AtomicUsize::new(0)));
    e.any(v)
}

/// A decoded sparse array: its size and nonzeros (0-based indices).
#[derive(Clone, Debug)]
pub struct SparseView {
    /// The number of rows.
    pub rows: u64,
    /// The number of columns.
    pub cols: u64,
    /// `_ArrayType_` (logical, double, ...).
    pub dtype: DType,
    /// Whether the values are complex.
    pub complex: bool,
    /// The 0-based row of each nonzero.
    pub i: Vec<u64>,
    /// The 0-based column of each nonzero.
    pub j: Vec<u64>,
    /// The real parts.
    pub re: Vec<f64>,
    /// The imaginary parts (empty when not complex).
    pub im: Vec<f64>,
}

impl Default for SparseView {
    fn default() -> SparseView {
        SparseView {
            rows: 0,
            cols: 0,
            dtype: DType::Double,
            complex: false,
            i: Vec::new(),
            j: Vec::new(),
            re: Vec::new(),
            im: Vec::new(),
        }
    }
}

/// Read a sparse array in its normal form (as [`decode`] leaves it); `None`
/// otherwise. C++ `sparse_view`.
///
/// # Errors
///
/// When a sparse index is out of range.
pub fn sparse_view(v: &Value) -> Result<Option<SparseView>> {
    if !truthy(jdata_field(v, "_ArrayIsSparse_")) {
        return Ok(None);
    }

    let Some(d) = jdata_field(v, "_ArrayData_") else {
        return Ok(None);
    };

    let Ok(a) = d.as_ndarray() else {
        return Ok(None);
    };

    let size = uint_list(jdata_field(v, "_ArraySize_"), "_ArraySize_")?;

    if a.dtype != DType::Double || a.dims.len() != 2 || size.len() != 2 {
        return Ok(None);
    }

    let row = a.to_order(Order::RowMajor);
    let r = row.dims[0];
    let nnz = row.dims[1] as usize;
    let complex = truthy(jdata_field(v, "_ArrayIsComplex_"));

    if r != if complex { 4 } else { 3 } {
        return Ok(None);
    }

    let mut s = SparseView {
        rows: size[0],
        cols: size[1],
        dtype: DType::from_name(&text_of(jdata_field(v, "_ArrayType_"))).unwrap_or(DType::Double),
        complex,
        i: Vec::new(),
        j: Vec::new(),
        re: Vec::new(),
        im: Vec::new(),
    };
    let p = row.bytes();

    for k in 0..nnz {
        let at = |off: usize| f64::from_le_bytes(p[off..off + 8].try_into().unwrap());
        let i = at(k * 8);
        let j = at((nnz + k) * 8);

        if i < 1.0 || j < 1.0 || i > s.rows as f64 || j > s.cols as f64 {
            return Err(bad("a sparse index out of range"));
        }

        s.i.push(i as u64 - 1);
        s.j.push(j as u64 - 1);
        s.re.push(at((2 * nnz + k) * 8));

        if s.complex {
            s.im.push(at((3 * nnz + k) * 8));
        }
    }

    Ok(Some(s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bjdata::{self, ReadOptions};
    use crate::bjwrite::{self, WriteOptions};
    use crate::json::{self, JsonReadOptions, JsonWriteOptions};
    use jdai_codecs::zmat;
    use std::fs;

    fn pjson(s: &str) -> Value {
        json::parse(s).unwrap_or_else(|e| panic!("JSON {s}: {e}"))
    }

    fn pjson_int(s: &str) -> Value {
        let o = JsonReadOptions {
            integers: true,
            ..Default::default()
        };

        json::parse_bytes(s.as_bytes(), &o).unwrap()
    }

    fn djson(v: &Value) -> String {
        json::dump(v, &JsonWriteOptions::default()).unwrap()
    }

    fn dbjd(v: &Value) -> Vec<u8> {
        bjwrite::dump(v, &WriteOptions::default()).unwrap()
    }

    fn pbjd(b: &[u8]) -> Value {
        bjdata::parse(b, &ReadOptions::default()).unwrap()
    }

    fn bj_round(v: &Value) -> Value {
        pbjd(&dbjd(v))
    }

    fn corpus(name: &str) -> Vec<u8> {
        fs::read(format!(
            "{}/tests/reference/bjdata/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap_or_else(|e| panic!("reading the {name} fixture: {e}"))
    }

    /// The C++ led-bjdata corpus, copied from a jdai build into
    /// tests/reference/bjdata; the cross-validation tests skip when it is not
    /// there (as labelac_golden does for its fixtures).
    fn have_corpus() -> bool {
        std::path::Path::new(&format!(
            "{}/tests/reference/bjdata",
            env!("CARGO_MANIFEST_DIR")
        ))
        .is_dir()
    }

    /// A MATLAB value as savebj writes it (jdata_encode, then the compact writer)
    fn savebj(v: &Value, zip: &str) -> Vec<u8> {
        let e = EncodeOptions {
            compression: zip.to_string(),
            annotate_bool: false,
            ..Default::default()
        };
        let w = WriteOptions {
            compact: true,
            typed_list_min: 0,
            keep_order: false,
            ..Default::default()
        };
        bjwrite::dump(&encode(v, &e).unwrap(), &w).unwrap()
    }

    fn nd_of(v: &Value) -> &NdArray {
        v.as_ndarray().expect("an NDArray")
    }

    /// The numbers of an NDArray or a list, as u64 (the encoder writes chunk
    /// shapes and sizes as typed NDArrays, jsonlab's readers as lists)
    fn uints(v: &Value) -> Vec<u64> {
        if let Some(a) = v.ndarray_ref() {
            return (0..a.numel()).map(|k| a.get(k) as u64).collect();
        }

        if let Some(items) = v.items_ref() {
            return items.iter().map(|x| x.as_u64().unwrap()).collect();
        }

        panic!("not a list of numbers");
    }

    /// A deterministic fill of `n` bytes (no NaN bit patterns among them)
    fn fill(seed: &mut u64, n: usize) -> Vec<u8> {
        let mut b = Vec::with_capacity(n);

        for _ in 0..n {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            b.push((*seed >> 33) as u8 % 50);
        }

        b
    }

    /// A label array of `dtype`: the elements are labels that fit the type
    /// (non-negative for the signed types, and for the floats whole numbers
    /// exactly representable in it), drawn from a small coherent set so the
    /// label codecs' neighbour contexts pay and the distinct count stays far
    /// under the 65536 the codecs take. The round trip is then checked against
    /// these original values, not only against the C++ bytes.
    fn labels(t: DType, seed: &mut u64, dims: &[u64]) -> NdArray {
        let a = NdArray::make(t, dims, Order::RowMajor, false).unwrap();
        let n = a.numel();
        let mut out = vec![0u8; n * t.size()];
        // a small coherent set of labels: a few regions, so neighbours share
        // values and the distinct count stays low (slabelac wants sparse)
        let regions = [0u64, 1, 2, 5, 9, 100, 65535];

        for k in 0..n {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = regions[((*seed >> 33) as usize) % regions.len()];
            let es = t.size();
            let mut b = [0u8; 8];

            match t {
                DType::Int8 => b[0] = r as u8, // 0,1,2,5 fit; 9,100,65535 wrap, but
                // the label is the byte the codec reads, and the round trip is
                // against the array's own bytes
                DType::Bool => b[0] = (r % 2) as u8, // logical: 0 or 1
                DType::UInt8 | DType::Char | DType::Byte => b[0] = (r % 256) as u8,
                DType::Int16 | DType::UInt16 => b[..2].copy_from_slice(&(r as u16).to_le_bytes()),
                DType::Int32 | DType::UInt32 => b[..4].copy_from_slice(&(r as u32).to_le_bytes()),
                DType::Int64 | DType::UInt64 => b[..8].copy_from_slice(&r.to_le_bytes()),
                DType::Half => {
                    // whole numbers exactly representable in half precision
                    let h = crate::dtype::f32_to_half(
                        [0.0f32, 1.0, 2.0, 5.0, 9.0][(*seed >> 33) as usize % 5],
                    );
                    b[..2].copy_from_slice(&h.to_le_bytes());
                }
                DType::Single => {
                    let f =
                        [0.0f32, 1.0, 2.0, 5.0, 9.0, 100.0, 65535.0][(*seed >> 33) as usize % 7];
                    b[..4].copy_from_slice(&f.to_le_bytes());
                }
                DType::Double => {
                    let d =
                        [0.0f64, 1.0, 2.0, 5.0, 9.0, 100.0, 65535.0][(*seed >> 33) as usize % 7];
                    b[..8].copy_from_slice(&d.to_le_bytes());
                }
            }

            out[k * es..k * es + es].copy_from_slice(&b[..es]);
        }

        let mut a = a;
        a.bytes_mut().copy_from_slice(&out);
        a
    }

    fn f64le(v: &[f64]) -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 8);

        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }

        b
    }

    fn f32le(v: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);

        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }

        b
    }

    fn i16le(v: &[i16]) -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 2);

        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }

        b
    }

    #[test]
    fn savebj_bytes() {
        if !have_corpus() {
            eprintln!(
                "tests/reference/bjdata missing; skipping the C++ savebj \
                     cross-validation (copy tests/reference/led-bjdata from a jdai build)"
            );
            return;
        }

        let cases: Vec<(&str, Value, &str)> = vec![
            ("int", Value::integer(-5, DType::Int8), ""),
            ("uint64", Value::uinteger(u64::MAX, DType::UInt64), ""),
            (
                "row",
                Value::nd(
                    NdArray::from_bytes(
                        DType::Double,
                        vec![3],
                        Order::RowMajor,
                        false,
                        f64le(&[1.0, 2.0, 3.0]),
                    )
                    .unwrap(),
                ),
                "",
            ),
            (
                "col",
                Value::nd(
                    NdArray::from_bytes(
                        DType::Double,
                        vec![3, 1],
                        Order::ColMajor,
                        false,
                        f64le(&[1.0, 2.0, 3.0]),
                    )
                    .unwrap(),
                ),
                "",
            ),
            (
                "matrix",
                Value::nd(
                    NdArray::from_bytes(
                        DType::Double,
                        vec![3, 2],
                        Order::ColMajor,
                        false,
                        f64le(&[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]),
                    )
                    .unwrap(),
                ),
                "",
            ),
            (
                "nd",
                Value::nd(
                    NdArray::from_bytes(
                        DType::Int16,
                        vec![2, 3, 4],
                        Order::ColMajor,
                        false,
                        i16le(&(1..=24).map(|k| k as i16).collect::<Vec<i16>>()),
                    )
                    .unwrap(),
                ),
                "",
            ),
            (
                "floats",
                Value::nd(
                    NdArray::from_bytes(
                        DType::Double,
                        vec![4],
                        Order::RowMajor,
                        false,
                        f64le(&[0.5, -1.25, 1e300, std::f64::consts::PI]),
                    )
                    .unwrap(),
                ),
                "",
            ),
            (
                "single",
                Value::nd(
                    NdArray::from_bytes(
                        DType::Single,
                        vec![2, 2],
                        Order::ColMajor,
                        false,
                        f32le(&[1.5, 3.5, 2.5, 4.5]),
                    )
                    .unwrap(),
                ),
                "",
            ),
            (
                "special",
                Value::nd(
                    NdArray::from_bytes(
                        DType::Double,
                        vec![4],
                        Order::RowMajor,
                        false,
                        f64le(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0]),
                    )
                    .unwrap(),
                ),
                "",
            ),
            (
                "logical",
                Value::nd(
                    NdArray::from_bytes(
                        DType::Bool,
                        vec![3],
                        Order::RowMajor,
                        false,
                        vec![1, 0, 1],
                    )
                    .unwrap(),
                ),
                "",
            ),
            (
                "complex",
                Value::nd(
                    NdArray::from_bytes(
                        DType::Double,
                        vec![1, 2],
                        Order::ColMajor,
                        true,
                        f64le(&[1.0, 2.0, 3.0, -4.0]),
                    )
                    .unwrap(),
                ),
                "",
            ),
            (
                "compressed",
                Value::nd(
                    NdArray::from_bytes(
                        DType::UInt8,
                        vec![10, 100],
                        Order::ColMajor,
                        false,
                        (0..1000u32).map(|k| (k % 7) as u8).collect(),
                    )
                    .unwrap(),
                ),
                "zlib",
            ),
        ];

        for (name, v, zip) in cases {
            let want = corpus(&format!("{name}.bjd"));
            let got = savebj(&v, zip);

            if !zip.is_empty() {
                // the corpus came from an older version of the same deflater:
                // the annotation must match byte for byte, the payload by what
                // it holds
                let at = want
                    .windows(b"_ArrayZipData_".len())
                    .position(|w| w == b"_ArrayZipData_")
                    .expect("the fixture's _ArrayZipData_");
                assert!(
                    got.len() > at && got[..at] == want[..at],
                    "{name}: the annotation differs from savebj's"
                );
                assert_eq!(
                    decode(&pbjd(&got), &DecodeOptions::default()).unwrap(),
                    decode(&pbjd(&want), &DecodeOptions::default()).unwrap()
                );
                continue;
            }

            assert_eq!(
                got,
                want,
                "{}: {} bytes vs savebj's {}",
                name,
                got.len(),
                want.len()
            );
        }
    }

    #[test]
    fn spec_codecs_and_bytestreams() {
        // "identity" and "base64": the payload's Base64 text in JSON (a
        // "base64" payload encoded a second time, as earlier jdai wrote it,
        // also reads); "+_Inf_"
        let forms = [
            ("identity", "AAAAAAAA8D8AAAAAAAAAQA=="),
            ("base64", "QUFBQUFBQUE4RDhBQUFBQUFBQUFRQT09"),
            ("base64", "AAAAAAAA8D8AAAAAAAAAQA=="),
        ];

        for (m, data) in forms {
            let s = format!(
                "{{\"_ArrayType_\":\"double\",\"_ArraySize_\":[2],\"_ArrayZipType_\":\"{m}\",\"_ArrayZipSize_\":[1,2],\"_ArrayZipData_\":\"{data}\"}}"
            );
            let v = decode(&pjson(&s), &DecodeOptions::default()).unwrap();
            let a = nd_of(&v);
            assert_eq!(a.numel(), 2);
            assert_eq!(a.get(0), 1.0);
            assert_eq!(a.get(1), 2.0);
        }

        let inf = decode(&pjson("{\"a\":\"+_Inf_\"}"), &DecodeOptions::default()).unwrap();
        assert!(inf.get("a").unwrap().as_double().unwrap() > 0.0);
        assert!(inf.get("a").unwrap().as_double().unwrap().is_infinite());

        // a _ByteStream_ as [$B and as H (an earlier JData draft's form)
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(b"{U\x0c_ByteStream_[$B#U\x03");
        b.extend_from_slice(&[0x00, 0x01, 0xFF, b'}']);
        let mut h: Vec<u8> = Vec::new();
        h.extend_from_slice(b"{U\x0c_ByteStream_HU\x03");
        h.extend_from_slice(&[0x00, 0x01, 0xFF, b'}']);

        for raw in [b, h] {
            let v = decode(&pbjd(&raw), &DecodeOptions::default()).unwrap();
            let a = nd_of(&v);
            assert_eq!(a.numel(), 3);
            assert_eq!(a.bytes()[0], 0);
            assert_eq!(a.bytes()[2], 255);
        }

        assert_eq!(
            zmat::decompress("identity", b"ab", &zmat::Options::default())
                .unwrap()
                .len(),
            2
        );

        // writing: the base64 codec's text is the JSON string, once
        let mut a = NdArray::make(DType::Double, &[2], Order::RowMajor, false).unwrap();
        a.bytes_mut()[..8].copy_from_slice(&1f64.to_le_bytes());
        a.bytes_mut()[8..16].copy_from_slice(&2f64.to_le_bytes());

        let mut e = EncodeOptions {
            compression: "base64".to_string(),
            compress_min: 0,
            base64: true,
            ..Default::default()
        };
        let enc = encode(&Value::nd(a.clone()), &e).unwrap();
        assert_eq!(
            enc.get("_ArrayZipData_").unwrap().as_str().unwrap(),
            "AAAAAAAA8D8AAAAAAAAAQA=="
        );

        // several codecs: applied from the last in the list to the first,
        // decoded the other way; in JSON, a last-applied base64 codec's text is
        // the string (Base64 once).
        for l in [
            "base64,zlib",
            "zlib,base64",
            "zstd,zstd",
            "zlib,zlib",
            "lzip,zlib",
        ] {
            e.compression = l.to_string();
            let m = encode(&Value::nd(a.clone()), &e).unwrap();
            let zt = m.get("_ArrayZipType_").unwrap();
            assert_eq!(zt.as_array().unwrap().len(), 2);
            let d = decode(&pjson(&djson(&m)), &DecodeOptions::default()).unwrap();
            let da = nd_of(&d);
            assert_eq!(da.numel(), 2);
            assert_eq!(da.get(0), 1.0);
            assert_eq!(da.get(1), 2.0);
        }

        e.compression = "base64,zlib".to_string();
        let m = encode(&Value::nd(a), &e).unwrap();
        assert!(m
            .get("_ArrayZipData_")
            .unwrap()
            .as_str()
            .unwrap()
            .starts_with("eJ")); // zlib's header, in Base64
    }

    #[test]
    fn decode_corpus() {
        if !have_corpus() {
            eprintln!(
                "tests/reference/bjdata missing; skipping the C++ led-bjdata \
                     corpus cross-validation (copy tests/reference/led-bjdata from a jdai build)"
            );
            return;
        }

        // nd.bjd: int16 2x3x4 annotated, its data stored as uint8
        let nd = decode(&pbjd(&corpus("nd.bjd")), &DecodeOptions::default()).unwrap();
        let a = nd_of(&nd);
        assert_eq!(a.dtype, DType::Int16);
        assert_eq!(a.dims, vec![2, 3, 4]);
        // element (1,2,3) 0-based: reshape(1:24,2,3,4)(2,3,4) in MATLAB = 24
        let c = a.to_order(Order::ColMajor);
        assert_eq!(
            i16::from_le_bytes(c.bytes()[46..48].try_into().unwrap()),
            24
        );
        assert_eq!(i16::from_le_bytes(c.bytes()[2..4].try_into().unwrap()), 2);

        let z = decode(&pbjd(&corpus("compressed.bjd")), &DecodeOptions::default()).unwrap();
        let a = nd_of(&z);
        assert_eq!(a.dtype, DType::UInt8);
        assert_eq!(a.dims, vec![10, 100]);
        let zc = a.to_order(Order::ColMajor);

        for k in 0..1000 {
            assert_eq!(zc.bytes()[k], (k % 7) as u8);
        }

        let cx = decode(&pbjd(&corpus("complex.bjd")), &DecodeOptions::default()).unwrap();
        let a = nd_of(&cx);
        assert!(a.complex);
        assert_eq!(a.numel(), 2);
        let cp: Vec<f64> = a
            .bytes()
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(cp, vec![1.0, 2.0, 3.0, -4.0]);

        // the same decoding into column-major memory
        let cm = DecodeOptions {
            order: OrderMode::ColMajor,
            ..Default::default()
        };
        let ndc = decode(&pbjd(&corpus("nd.bjd")), &cm).unwrap();
        let a = nd_of(&ndc);
        assert_eq!(a.order, Order::ColMajor);
        assert_eq!(
            i16::from_le_bytes(a.bytes()[46..48].try_into().unwrap()),
            24
        );
        assert_eq!(ndc, nd);
    }

    #[test]
    fn labelac_takes_the_shape_and_rejects_many_labels() {
        // A coherent 3-D label array (a segmentation, in shape): 8x8x8 blocks of
        // one label, so neighbours share values and labelac's neighbour contexts
        // pay. Coded with its shape this is far smaller than as one row; the
        // review found the port coding it as one row (30x worse than C++).
        let dims = [24u64, 24, 24];
        let mut a = NdArray::make(DType::UInt32, &dims, Order::RowMajor, false).unwrap();
        let mut at = 0;

        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let label = (x / 8 + 3 * (y / 8) + 9 * (z / 8)) as u32;
                    a.bytes_mut()[at..at + 4].copy_from_slice(&label.to_le_bytes());
                    at += 4;
                }
            }
        }

        let v = Value::nd(a.clone());
        let raw = a.nbytes(); // 24^3 * 4 = 55296 bytes

        for codec in ["labelac", "slabelac"] {
            let e = EncodeOptions {
                compression: codec.to_string(),
                compress_min: 0,
                ..Default::default()
            };
            let enc = encode(&v, &e).expect("a label array encodes");

            // the round trip is exact
            let back = decode(&pbjd(&dbjd(&enc)), &DecodeOptions::default()).expect("decodes");
            assert_eq!(back, v, "{codec} round trip");

            // shape-aware: the stored payload is a small share of the raw bytes
            let stored = dbjd(&enc).len();
            assert!(
                stored * 8 < raw,
                "{codec}: {stored} stored against {raw} raw is not much smaller"
            );
        }

        // more than 65536 distinct values is not a label array: rejected, as C++
        // rejects it (the one-row table path read bytes, so it never could)
        let mut many = NdArray::make(DType::UInt32, &[70_000], Order::RowMajor, false).unwrap();

        for (k, c) in many.bytes_mut().chunks_exact_mut(4).enumerate() {
            c.copy_from_slice(&(k as u32).to_le_bytes()); // 70000 distinct values
        }

        let e = EncodeOptions {
            compression: "labelac".to_string(),
            compress_min: 0,
            ..Default::default()
        };
        assert!(
            encode(&Value::nd(many), &e).is_err(),
            "70000 distinct labels must be rejected"
        );
    }

    #[test]
    fn round_trips() {
        let mut seed = 7u64;
        let methods = [
            "", "zlib", "gzip", "lz4", "lz4hc", "lzma", "lzip", "xz", "zstd", "labelac", "slabelac",
        ];
        let types = [
            DType::Int8,
            DType::UInt16,
            DType::Int32,
            DType::UInt64,
            DType::Half,
            DType::Single,
            DType::Double,
            DType::Bool,
        ];
        let mut checked = 0;

        for m in methods {
            for &t in &types {
                for variant in 0..4 {
                    let cpx = variant == 1 && t.is_float();
                    let ord = if variant >= 2 {
                        Order::ColMajor
                    } else {
                        Order::RowMajor
                    };
                    let dims = vec![7, 1 + (seed % 9), 3];
                    let a = {
                        let mut a = NdArray::make(t, &dims, ord, cpx).unwrap();
                        let mut b = fill(&mut seed, a.nbytes());

                        if t == DType::Bool {
                            for x in b.iter_mut() {
                                *x &= 1;
                            }
                        }

                        a.bytes_mut().copy_from_slice(&b);
                        a
                    };

                    // the label codecs take a label array — values that fit the
                    // dtype and stay well under the 65536 distinct the codecs
                    // take — so their round trip is checked against the original
                    // data and not only against the C++ bytes: both sides can be
                    // wrong the same way (C++'s slabelac decodes a stream of
                    // 65536 labels to zeros; this build refuses to write one)
                    if *m == *"labelac" || *m == *"slabelac" {
                        let a = labels(t, &mut seed, &dims);
                        let e = EncodeOptions {
                            compression: m.to_string(),
                            compress_min: 0,
                            keep_order: variant == 2,
                            ..Default::default()
                        };
                        let enc = encode(&Value::nd(a.clone()), &e).unwrap();
                        let back = decode(&pbjd(&dbjd(&enc)), &DecodeOptions::default()).unwrap();
                        assert_eq!(back, Value::nd(a.clone()), "{m} on {}", t.name());
                        checked += 1;
                        continue;
                    }

                    let mut e = EncodeOptions {
                        compression: m.to_string(),
                        compress_min: 10,
                        shuffle: if variant == 3 { -1 } else { 0 },
                        keep_order: variant == 2,
                        ..Default::default()
                    };
                    let enc = encode(&Value::nd(a.clone()), &e).unwrap();
                    assert!(enc.is_object());

                    // through BJData
                    let b =
                        decode(&pbjd(&dbjd(&enc)), &DecodeOptions::default()).unwrap_or_else(|e| {
                            panic!(
                                "bjd round trip: method '{m}' type {} variant {variant}: {e}",
                                t.name()
                            )
                        });
                    assert_eq!(b, Value::nd(a.clone()));

                    // through JSON, payloads as base64
                    e.base64 = true;
                    let j = encode(&Value::nd(a.clone()), &e).unwrap();
                    let d = decode(&pjson(&djson(&j)), &DecodeOptions::default());

                    match d {
                        Ok(d) => assert_eq!(d, Value::nd(a.clone())),
                        Err(err) => panic!(
                            "json round trip failed: method '{m}' type {} variant {variant}: {err}",
                            t.name()
                        ),
                    }

                    checked += 1;
                }
            }
        }

        assert_eq!(checked, methods.len() * types.len() * 4);

        // 1-D chunks
        let big = {
            let mut a = NdArray::make(DType::Double, &[1000], Order::RowMajor, false).unwrap();

            for (k, c) in a.bytes_mut().chunks_exact_mut(8).enumerate() {
                c.copy_from_slice(&(k as f64 * 0.5).to_le_bytes());
            }

            a
        };

        let ch = EncodeOptions {
            compression: "zstd".to_string(),
            chunks: vec![128],
            ..Default::default()
        };
        let enc = encode(&Value::nd(big.clone()), &ch).unwrap();
        assert_eq!(
            jdata_field(&enc, "_ArrayZipData_")
                .unwrap()
                .as_array()
                .unwrap()
                .len(),
            8
        );
        assert_eq!(
            decode(&pbjd(&dbjd(&enc)), &DecodeOptions::default()).unwrap(),
            Value::nd(big)
        );
    }

    #[test]
    fn chunked_tiles() {
        // the specification's example: a 100x100 single array in 32x32 zlib tiles
        let a = {
            let mut a = NdArray::make(DType::Single, &[100, 100], Order::RowMajor, false).unwrap();

            for (k, c) in a.bytes_mut().chunks_exact_mut(4).enumerate() {
                c.copy_from_slice(&(k as f32).to_le_bytes());
            }

            a
        };

        let mut tiles = Value::array();

        for ti in 0..4 {
            for tj in 0..4 {
                let mut t: Vec<f32> = Vec::new();

                for i in ti * 32..(100i64).min(ti as i64 * 32 + 32) as usize {
                    for j in tj * 32..(100i64).min(tj as i64 * 32 + 32) as usize {
                        t.push(a.get(i * 100 + j) as f32);
                    }
                }

                let z = zmat::compress("zlib", &f32le(&t), 0, &zmat::Options::default()).unwrap();
                tiles.push(Value::string(String::from_utf8_lossy(&base64::encode(
                    &z, 1,
                ))));
            }
        }

        let mut doc = Value::object();
        doc.set("_ArrayType_", Value::string("single"));
        doc.set("_ArraySize_", pjson("[100, 100]"));
        doc.set("_ArrayChunks_", pjson("[32, 32]"));
        doc.set("_ArrayZipType_", Value::string("zlib"));
        doc.set("_ArrayZipSize_", pjson("[100, 100]"));
        doc.set("_ArrayZipData_", tiles);
        assert_eq!(
            decode(&pjson(&djson(&doc)), &DecodeOptions::default()).unwrap(),
            Value::nd(a)
        );
    }

    #[test]
    fn shuffled_blocks() {
        let k256 = 256usize << 10;
        assert_eq!(block_chunks(&[2048, 2048], 8, k256, false), [16, 2048]);
        assert_eq!(block_chunks(&[2048, 2048], 8, k256, true), [2048, 16]);
        assert_eq!(block_chunks(&[1 << 20], 8, k256, false), [32768]);
        // even pieces, no small rest
        assert_eq!(block_chunks(&[3, 100000], 4, k256, false), [1, 50000]);
        assert_eq!(
            block_chunks(&[1000000, 3, 2], 4, k256, false),
            [10870, 3, 2]
        );
        assert_eq!(block_chunks(&[50, 200000], 1, k256, false), [1, 200000]);
        assert_eq!(block_chunks(&[4, 4], 8, 1, false), [1, 1]);

        // the documents C++ writes (their size and FNV-1a hash), which read back;
        // JSON, no shuffling and block_bytes = 0: one payload
        let golden: [(&str, usize, usize, u64); 15] = [
            ("zstd", 0, 586855, 0x0716_c8c8_8026_ebc1),
            ("zstd", 1, 586877, 0xb805_dcfb_e2da_ce95),
            ("zstd", 2, 582352, 0x33d8_844d_e641_77b7),
            ("lz4", 0, 704337, 0x1ba9_29c8_a53e_ee73),
            ("lz4", 1, 704359, 0x6592_8d18_c753_dad3),
            ("lz4", 2, 689883, 0xaf08_3579_8291_6ebf),
            ("lz4hc", 0, 629810, 0x633f_4598_7044_04d8),
            ("lz4hc", 1, 629832, 0x53a7_32c2_f6bf_3bd4),
            ("lz4hc", 2, 635131, 0x8b16_9f94_3cea_5190),
            ("zlib", 0, 576921, 0x1f84_375a_d1e0_3ce5),
            ("zlib", 1, 576943, 0x60a5_fc55_2e4f_458d),
            ("zlib", 2, 566398, 0xdee8_dbbe_bd23_dc50),
            ("gzip", 0, 577041, 0xf787_accc_2b8f_67d0),
            ("gzip", 1, 577063, 0x0c23_aa8a_be98_1188),
            ("gzip", 2, 566458, 0x48ff_2574_9a74_5bd6),
        ];
        let shapes: [(&[u64], Order, bool); 3] = [
            (&[300000], Order::RowMajor, false),
            (&[3, 100000], Order::ColMajor, false),
            (&[512, 300], Order::RowMajor, true),
        ];

        for (codec, shape, size, hash) in golden {
            let (dims, order, complex) = shapes[shape];
            let mut a = NdArray::make(DType::Double, dims, order, complex).unwrap();
            let mut q = 7u32;

            for (k, c) in a.bytes_mut().chunks_exact_mut(8).enumerate() {
                q = q.wrapping_mul(1103515245).wrapping_add(12345);
                let x = k as f64 * 0.5 + ((q >> 16) & 1023) as f64 / 1024.0;
                c.copy_from_slice(&x.to_le_bytes());
            }

            let v = Value::nd(a);
            let o = EncodeOptions {
                compression: codec.to_string(),
                shuffle: -1,
                keep_order: true,
                ..Default::default()
            };
            let enc = encode(&v, &o).unwrap();
            assert!(jdata_field(&enc, "_ArrayChunks_").is_some());
            let bytes = dbjd(&enc);
            let fnv = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
            });
            assert_eq!((bytes.len(), fnv), (size, hash), "{codec} {shape}");
            assert_eq!(decode(&enc, &DecodeOptions::default()).unwrap(), v);
            assert_eq!(decode(&pbjd(&bytes), &DecodeOptions::default()).unwrap(), v);

            if codec != "lz4" {
                continue; // (which arrays are cut does not depend on the codec)
            }

            for one in [
                EncodeOptions {
                    block_bytes: 0,
                    ..o.clone()
                },
                EncodeOptions {
                    base64: true,
                    ..o.clone()
                },
                EncodeOptions {
                    shuffle: 0,
                    ..o.clone()
                },
            ] {
                let e = encode(&v, &one).unwrap();
                assert!(jdata_field(&e, "_ArrayChunks_").is_none());
                assert_eq!(decode(&e, &DecodeOptions::default()).unwrap(), v);
            }
        }

        let chunked = |n: usize, codec: &str, level: i32| {
            let a = NdArray::make(DType::UInt8, &[n as u64], Order::RowMajor, false).unwrap();
            let o = EncodeOptions {
                compression: codec.to_string(),
                level,
                shuffle: -1,
                ..Default::default()
            };
            jdata_field(&encode(&Value::nd(a), &o).unwrap(), "_ArrayChunks_").is_some()
        };
        assert!(!chunked(k256 * 4 - 1, "zstd", 0));
        assert!(chunked(k256 * 4, "zstd", 0));
        assert!(!chunked(k256 * 4, "zstd", 19));
        assert!(!chunked(k256 * 4, "lzma", 0));
    }

    #[test]
    fn auto_chunks_exact() {
        // one payload: 1-D, or under 2 MiB
        assert!(auto_chunks(&[1 << 24], 4).is_empty());
        assert!(auto_chunks(&[64, 64, 64], 4).is_empty());
        assert!(auto_chunks(&[256, 2047], 4).is_empty());
        // 256 KiB tiles up to 64 MiB, 1 MiB above; edges powers of two, nearest
        // by their logarithm
        assert_eq!(auto_chunks(&[256, 2048], 4), vec![256, 256]);
        assert_eq!(auto_chunks(&[4096, 4096], 4), vec![256, 256]);
        assert_eq!(auto_chunks(&[128, 128, 128], 4), vec![32, 32, 32]);
        assert_eq!(auto_chunks(&[181, 217, 181], 4), vec![32, 32, 32]);
        assert_eq!(auto_chunks(&[181, 217, 181], 8), vec![32, 32, 32]);
        assert_eq!(auto_chunks(&[362, 434, 181], 4), vec![64, 64, 64]);
        assert_eq!(auto_chunks(&[8192, 8192], 4), vec![512, 512]);
        // short dimensions whole, the rest shared among the others
        assert_eq!(auto_chunks(&[39277, 181], 4), vec![512, 181]);
        assert_eq!(auto_chunks(&[1, 1 << 20], 4), vec![1, 65536]);
        assert_eq!(auto_chunks(&[3, 1000, 1000], 4), vec![3, 128, 128]);
        assert_eq!(auto_chunks(&[1000, 1000, 3], 4), vec![128, 128, 3]);
        assert_eq!(auto_chunks(&[2, 2, 2, 1 << 20], 1), vec![2, 2, 2, 32768]);
    }

    #[test]
    fn auto_chunks_encoded() {
        // encoded: tiles for the large array, one payload for the small one;
        // both read back
        let big = {
            let mut a =
                NdArray::make(DType::Single, &[128, 128, 64], Order::RowMajor, false).unwrap();

            for (k, c) in a.bytes_mut().chunks_exact_mut(4).enumerate() {
                c.copy_from_slice(&((k % 977) as f32).to_le_bytes());
            }

            a
        };
        let small = {
            let mut a = NdArray::make(DType::Single, &[64, 64], Order::RowMajor, false).unwrap();

            for (k, c) in a.bytes_mut().chunks_exact_mut(4).enumerate() {
                c.copy_from_slice(&((k % 31) as f32).to_le_bytes());
            }

            a
        };

        let mut doc = Value::object();
        doc.set("big", Value::nd(big));
        doc.set("small", Value::nd(small.clone()));

        let o = EncodeOptions {
            compression: "zstd".to_string(),
            shuffle: -1,
            chunk_auto: true,
            chunks: vec![7], // not used with chunk_auto
            ..Default::default()
        };
        let enc = encode(&doc, &o).unwrap();

        let big_node = enc.get("big").unwrap().clone();
        let chunks = jdata_field(&big_node, "_ArrayChunks_").unwrap();
        assert_eq!(uints(chunks), vec![32, 32, 32]);
        assert_eq!(
            jdata_field(&big_node, "_ArrayZipData_")
                .unwrap()
                .as_array()
                .unwrap()
                .len(),
            32
        );
        assert!(jdata_field(enc.get("small").unwrap(), "_ArrayChunks_").is_none());
        assert_eq!(
            decode(&pbjd(&dbjd(&enc)), &DecodeOptions::default()).unwrap(),
            doc
        );

        // chunks as BJData byte strings of type B (pybj writes Python bytes so)
        // are compressed chunks
        let zd = jdata_field(&big_node, "_ArrayZipData_").unwrap().clone();
        let mut bytes = Value::array();

        for item in zd.as_array().unwrap() {
            let a = item.as_ndarray().unwrap();
            let b = NdArray::from_bytes(
                DType::Byte,
                a.dims.clone(),
                a.order,
                false,
                a.bytes().to_vec(),
            )
            .unwrap();
            bytes.push(Value::nd(b));
        }

        let mut asb = enc.clone();
        let mut big2 = asb.get("big").unwrap().clone();
        big2.set("_ArrayZipData_", bytes);
        asb.set("big", big2);
        assert_ne!(dbjd(&asb), dbjd(&enc));
        assert_eq!(
            decode(&pbjd(&dbjd(&asb)), &DecodeOptions::default()).unwrap(),
            doc
        );
    }

    #[test]
    fn sparse() {
        // MATLAB sparse([1 3 2], [1 1 3], [5 6 7], 3, 3): rows of indices and values
        let s = pjson(
            "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\
             \"_ArrayZipSize_\":[3,3],\"_ArrayData_\":[1,3,2,1,1,3,5,6,7]}",
        );
        let d = decode(&s, &DecodeOptions::default()).unwrap();
        let v = sparse_view(&d).unwrap().expect("a sparse view");
        assert_eq!(v.rows, 3);
        assert_eq!(v.cols, 3);
        assert_eq!(v.i.len(), 3);
        assert_eq!(v.i[1], 2);
        assert_eq!(v.j[2], 2);
        assert_eq!(v.re[2], 7.0);
        assert!(!v.complex);

        // compressed, as savebj writes it
        let rows = f64le(&[1.0, 3.0, 2.0, 1.0, 1.0, 3.0, 5.0, 6.0, 7.0]);
        let z = zmat::compress("zlib", &rows, 0, &zmat::Options::default()).unwrap();
        let mut cz = Value::object();
        cz.set("_ArrayType_", Value::string("double"));
        cz.set("_ArraySize_", pjson("[3,3]"));
        cz.set("_ArrayIsSparse_", Value::Bool(true));
        cz.set("_ArrayZipSize_", pjson("[3,3]"));
        cz.set("_ArrayZipType_", Value::string("zlib"));
        cz.set(
            "_ArrayZipData_",
            Value::nd(
                NdArray::from_bytes(
                    DType::UInt8,
                    vec![z.len() as u64],
                    Order::RowMajor,
                    false,
                    z,
                )
                .unwrap(),
            ),
        );
        let w = sparse_view(&decode(&cz, &DecodeOptions::default()).unwrap())
            .unwrap()
            .expect("a sparse view");
        assert_eq!(w.re, v.re);
        assert_eq!(w.i, v.i);
        assert_eq!(w.j, v.j);

        // a column vector: one index row; complex values
        let cv = pjson(
            "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[5,1],\"_ArrayIsSparse_\":true,\
             \"_ArrayIsComplex_\":true,\"_ArrayData_\":[[2,4],[1.5,2.5],[-1,-2]]}",
        );
        let c = sparse_view(&decode(&cv, &DecodeOptions::default()).unwrap())
            .unwrap()
            .expect("a sparse view");
        assert!(c.complex);
        assert_eq!(c.i[1], 3);
        assert_eq!(c.j[1], 0);
        assert_eq!(c.im[1], -2.0);

        // a sparse index outside the array is an error
        let bad = pjson(
            "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\
             \"_ArrayData_\":[9,4,1,1,1,1,5.0,6.0,7.0]}",
        );
        let d = decode(&bad, &DecodeOptions::default());
        let threw = match d {
            Ok(d) => sparse_view(&d).is_err(),
            Err(_) => true,
        };
        assert!(threw);
    }

    #[test]
    fn other_keywords() {
        // prefixed keywords, special strings, byte streams, ranges, char arrays, nested trees
        let p = decode(
            &pjson(
                "{\"x0x5F_ArrayType_\":\"uint8\",\"x0x5F_ArraySize_\":[2],\"x0x5F_ArrayData_\":[7,9]}",
            ),
            &DecodeOptions::default(),
        )
        .unwrap();
        let a = nd_of(&p);
        assert_eq!(a.dtype, DType::UInt8);
        assert_eq!(a.bytes()[1], 9);

        let q = decode(
            &pjson("{\"x_ArrayType_\":\"int8\",\"x_ArraySize_\":[1],\"x_ArrayData_\":[-3]}"),
            &DecodeOptions::default(),
        )
        .unwrap();
        assert_eq!(nd_of(&q).get(0), -3.0);

        let sp = decode(
            &pjson("[\"_NaN_\", \"_Inf_\", \"-_Inf_\", \"x\"]"),
            &DecodeOptions::default(),
        )
        .unwrap();
        let items = sp.as_array().unwrap();
        assert!(items[0].as_double().unwrap().is_nan());
        assert!(items[1].as_double().unwrap().is_infinite());
        assert!(items[2].as_double().unwrap() < 0.0);
        assert_eq!(items[3].as_str().unwrap(), "x");

        let bs = decode(
            &pjson("{\"_ByteStream_\":\"AAEC/w==\"}"),
            &DecodeOptions::default(),
        )
        .unwrap();
        let a = nd_of(&bs);
        assert_eq!(a.dtype, DType::Byte);
        assert_eq!(a.numel(), 4);
        assert_eq!(a.bytes()[3], 0xFF);

        let r = decode(
            &pjson(
                "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[1,5],\"_ArrayShape_\":\"range\",\"_ArrayData_\":[0,1]}",
            ),
            &DecodeOptions::default(),
        )
        .unwrap();
        let a = nd_of(&r);
        assert_eq!(a.numel(), 5);
        assert_eq!(a.get(1), 0.25);
        assert_eq!(a.get(4), 1.0);

        let ch = decode(
            &pjson(
                "{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,3],\"_ArrayData_\":[104,233,121]}",
            ),
            &DecodeOptions::default(),
        )
        .unwrap();
        assert_eq!(ch.as_str().unwrap(), "h\u{e9}y");

        let cm = decode(
            &pjson(
                "{\"_ArrayType_\":\"char\",\"_ArraySize_\":[2,2],\"_ArrayData_\":[97,98,99,100]}",
            ),
            &DecodeOptions::default(),
        )
        .unwrap();
        assert_eq!(cm.as_array().unwrap()[1].as_str().unwrap(), "cd");

        // inside a tree, and nothing else changes
        let tree = pjson(
            "{\"a\":{\"b\":[1,{\"_ArrayType_\":\"logical\",\"_ArraySize_\":[2],\"_ArrayData_\":[1,0]}]},\"c\":\"_NaN_x\"}",
        );
        let dt = decode(&tree, &DecodeOptions::default()).unwrap();
        let lg = dt.get("a").unwrap().get("b").unwrap().as_array().unwrap()[1].clone();
        let a = nd_of(&lg);
        assert_eq!(a.dtype, DType::Bool);
        assert_eq!(a.bytes()[0], 1);
        assert_eq!(a.bytes()[1], 0);
        assert_eq!(dt.get("c").unwrap().as_str().unwrap(), "_NaN_x");

        let untouched = pjson("{\"a\":[1,2],\"b\":\"t\"}");
        assert_eq!(
            decode(&untouched, &DecodeOptions::default()).unwrap(),
            untouched
        );

        // malformed annotations
        assert!(decode(
            &pjson("{\"_ArrayType_\":\"float128\",\"_ArraySize_\":[1],\"_ArrayData_\":[1]}"),
            &DecodeOptions::default()
        )
        .is_err());
        assert!(decode(
            &pjson("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3],\"_ArrayData_\":[1,2]}"),
            &DecodeOptions::default()
        )
        .is_err());
        assert!(decode(
            &pjson(
                "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipData_\":\"AAAA\"}"
            ),
            &DecodeOptions::default()
        )
        .is_err());
        assert!(decode(
            &pjson("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[-1],\"_ArrayData_\":[]}"),
            &DecodeOptions::default()
        )
        .is_err());
    }

    #[test]
    fn enumerations() {
        // a list of strings with few distinct ones: _EnumKey_ (first-seen
        // order), 1-based uint8 codes
        let mut list = Value::array();
        let words = ["red", "green", "blue"];

        for k in 0..100 {
            list.push(if k == 7 {
                Value::null()
            } else {
                Value::string(words[(k * 7) % 3])
            });
        }

        let e = encode(&list, &EncodeOptions::default()).unwrap();
        assert!(e.is_object());
        assert!(e.get("_EnumKey_").is_some() && e.get("_EnumValue_").is_some());

        let keys = e.get("_EnumKey_").unwrap();
        assert_eq!(keys.as_array().unwrap().len(), 3);
        assert_eq!(keys.as_array().unwrap()[0].as_str().unwrap(), "red");

        let codes = nd_of(e.get("_EnumValue_").unwrap());
        assert_eq!(codes.dtype, DType::UInt8);
        assert_eq!(codes.numel(), 100);
        assert_eq!(codes.bytes()[0], 1);
        assert_eq!(codes.bytes()[7], 0);
        assert_eq!(decode(&e, &DecodeOptions::default()).unwrap(), list); // nulls come back from code 0

        // through BJData and JSON (and compressed codes)
        assert_eq!(
            decode(&bj_round(&e), &DecodeOptions::default()).unwrap(),
            list
        );

        let z = EncodeOptions {
            compression: "zstd".to_string(),
            compress_min: 0,
            ..Default::default()
        };
        let ez = encode(&list, &z).unwrap();
        let ev = ez.get("_EnumValue_").unwrap();
        assert!(ev.is_object() && ev.get("_ArrayZipData_").is_some());
        assert_eq!(
            decode(&bj_round(&ez), &DecodeOptions::default()).unwrap(),
            list
        );
        assert_eq!(
            decode(&pjson_int(&djson(&e)), &DecodeOptions::default()).unwrap(),
            list
        );

        // what stays a list: too many distinct strings, too short, not all
        // strings, or turned off
        let mut distinct = Value::array();

        for k in 0..100 {
            distinct.push(Value::string(format!("s{}", k % 60)));
        }

        assert!(encode(&distinct, &EncodeOptions::default())
            .unwrap()
            .is_array());

        let mut few = Value::array();

        for _ in 0..10 {
            few.push(Value::string("a"));
        }

        assert!(encode(&few, &EncodeOptions::default()).unwrap().is_array());

        let mut mixed = list.clone();
        mixed.set_index(3, Value::number(DType::Double, 1.0));
        assert!(encode(&mixed, &EncodeOptions::default())
            .unwrap()
            .is_array());

        let off = EncodeOptions {
            enums: false,
            ..Default::default()
        };
        assert!(encode(&list, &off).unwrap().is_array());

        // many distinct strings: wider codes
        let mut wide = Value::array();

        for k in 0..1200 {
            wide.push(Value::string(format!("w{}", k % 300)));
        }

        let ew = encode(&wide, &EncodeOptions::default()).unwrap();
        assert_eq!(nd_of(ew.get("_EnumValue_").unwrap()).dtype, DType::UInt16);
        assert_eq!(decode(&ew, &DecodeOptions::default()).unwrap(), wide);

        // the specification's example (with jsonlab's name prefixes), ordered
        let spec = pjson(
            "{\"g\": {\"x0x5F_EnumKey_\": [\"M\",\"F\"], \"x0x5F_EnumOrdered_\": true, \
             \"x0x5F_EnumValue_\": [1,1,2,0,2]}}",
        );
        let g = decode(&spec, &DecodeOptions::default())
            .unwrap()
            .get("g")
            .unwrap()
            .clone();
        assert!(g.is_array());
        assert_eq!(g.as_array().unwrap().len(), 5);
        assert_eq!(g.as_array().unwrap()[2].as_str().unwrap(), "F");
        assert!(g.as_array().unwrap()[3].is_null());

        // N-D codes
        let c2 = {
            let mut c = NdArray::make(DType::UInt8, &[2, 3], Order::RowMajor, false).unwrap();

            for (k, x) in c.bytes_mut().iter_mut().enumerate() {
                *x = (k % 2 + 1) as u8;
            }

            c
        };

        let mut nd = Value::object();
        nd.set("_EnumKey_", pjson("[\"a\",\"b\"]"));
        nd.set("_EnumValue_", Value::nd(c2));
        let d2 = decode(&nd, &DecodeOptions::default()).unwrap();
        assert!(d2.is_array());
        assert_eq!(d2.as_array().unwrap().len(), 2);
        assert_eq!(d2.as_array().unwrap()[1].as_array().unwrap().len(), 3);
        assert_eq!(
            d2.as_array().unwrap()[1].as_array().unwrap()[0]
                .as_str()
                .unwrap(),
            "b"
        );

        // numbers as keys, a bad code
        let nums = decode(
            &pjson("{\"_EnumKey_\": [10, 20], \"_EnumValue_\": [2, 1]}"),
            &DecodeOptions::default(),
        )
        .unwrap();
        assert_eq!(nums.as_array().unwrap()[0].as_double().unwrap(), 20.0);
        assert!(decode(
            &pjson("{\"_EnumKey_\": [\"a\"], \"_EnumValue_\": [2]}"),
            &DecodeOptions::default()
        )
        .is_err());

        let keep = DecodeOptions {
            enums: false,
            ..Default::default()
        };
        assert!(decode(&e, &keep).unwrap().is_object());
    }

    #[test]
    fn decode_region_of_tiles() {
        // a 4x4 double array in 2x2 zlib tiles: the region [1,1)-[3,3) decodes
        // from the tiles alone, with and without a fetch callback
        let a = {
            let mut a = NdArray::make(DType::Double, &[4, 4], Order::RowMajor, false).unwrap();

            for (k, c) in a.bytes_mut().chunks_exact_mut(8).enumerate() {
                c.copy_from_slice(&(k as f64).to_le_bytes());
            }

            a
        };

        let mut doc = Value::object();
        doc.set("_ArrayType_", Value::string("double"));
        doc.set("_ArraySize_", pjson("[4, 4]"));
        doc.set("_ArrayChunks_", pjson("[2, 2]"));
        doc.set("_ArrayZipType_", Value::string("zlib"));
        doc.set("_ArrayZipSize_", pjson("[4, 4]"));

        let mut tiles = Value::array();

        for ti in 0..2 {
            for tj in 0..2 {
                let mut t: Vec<f64> = Vec::new();

                for i in ti * 2..ti * 2 + 2 {
                    for j in tj * 2..tj * 2 + 2 {
                        t.push(a.get(i * 4 + j));
                    }
                }

                let z = zmat::compress("zlib", &f64le(&t), 0, &zmat::Options::default()).unwrap();
                tiles.push(Value::nd(
                    NdArray::from_bytes(
                        DType::UInt8,
                        vec![z.len() as u64],
                        Order::RowMajor,
                        false,
                        z,
                    )
                    .unwrap(),
                ));
            }
        }

        doc.set("_ArrayZipData_", tiles.clone());

        let o = DecodeOptions::default();
        let whole = decode(&doc, &o).unwrap();

        let part = decode_region(&doc, &[1, 1], &[3, 3], &o, None)
            .unwrap()
            .expect("a region");
        let pa = nd_of(&part);
        assert_eq!(pa.dims, vec![2, 2]);

        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(
                    pa.get(i * 2 + j),
                    whole.as_ndarray().unwrap().get((i + 1) * 4 + j + 1)
                );
            }
        }

        // the same region with the payloads fetched by chunk index
        let mut without = doc.clone();
        without.remove("_ArrayZipData_");
        let zd = tiles.clone();
        let fetch = |c: u64| -> Result<Value> { Ok(zd.as_array().unwrap()[c as usize].clone()) };

        let part2 = decode_region(&without, &[1, 1], &[3, 3], &o, Some(&fetch))
            .unwrap()
            .expect("a region");
        assert_eq!(part2, part);

        // a region outside the array is an error
        assert!(decode_region(&doc, &[3, 3], &[5, 5], &o, None).is_err());

        // not a tiled annotation: None, for the caller to decode whole
        assert!(
            decode_region(&Value::integer(1, DType::Int64), &[0], &[1], &o, None)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn decode_many_and_is_annotated() {
        let a = Value::nd(
            NdArray::from_bytes(
                DType::Double,
                vec![2],
                Order::RowMajor,
                false,
                f64le(&[1.0, 2.0]),
            )
            .unwrap(),
        );
        let e = EncodeOptions {
            compress_min: 0,
            compression: "zlib".to_string(),
            ..Default::default()
        };
        let enc = encode(&a, &e).unwrap();
        assert!(is_annotated(&enc));
        assert!(!is_annotated(&a));

        let plain = Value::integer(3, DType::Int32);
        let nodes = [&enc, &plain];
        let (out, done) = decode_many(&nodes, &DecodeOptions::default()).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(done, vec![true, false]);
        assert_eq!(out[0], a);

        // decode_array: Some for an annotation, None otherwise
        assert!(decode_array(&enc, &DecodeOptions::default())
            .unwrap()
            .is_some());
        assert!(decode_array(&plain, &DecodeOptions::default())
            .unwrap()
            .is_none());
    }

    #[test]
    fn jdata_field_prefixes() {
        let v = pjson("{\"x0x5F_ArraySize_\":[2],\"x_ArraySize_\":[3]}");
        assert!(jdata_field(&v, "_ArraySize_").is_some());

        let w = pjson("{\"_ArraySize_\":[4]}");
        assert_eq!(
            jdata_field(&w, "_ArraySize_").unwrap().as_array().unwrap()[0]
                .as_u64()
                .unwrap(),
            4
        );
        assert!(jdata_field(&w, "_Nope_").is_none());
    }

    #[test]
    fn a_huge_declared_size_is_an_error_not_an_abort() {
        // A document whose _ArraySize_ claims an array far beyond memory (here
        // ~800 GB of doubles) must surface as a catchable error — the C++ side
        // throws std::bad_alloc there — not end the process the way a failed
        // `vec![0; n]` allocation does. The result's memory is reserved before
        // the (tiny) payload is read, so the declared size is what fails.
        let doc = pjson(
            "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[100000000000],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipData_\":\"eJ4=\"}",
        );
        let e =
            decode(&doc, &DecodeOptions::default()).expect_err("an 800 GB array must not allocate");
        // refused before the allocation: 3 payload bytes cannot hold 800 GB
        assert!(e.to_string().contains("more than"), "{e}");
    }

    #[test]
    fn a_declared_size_the_data_cannot_fill_is_refused_before_allocating() {
        // 4 numbers for 191 million: refused before 1.5 GB is allocated
        let doc = pjson(
            "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[95516161,2],\"_ArrayData_\":[1,2,3,4]}",
        );
        let e = decode(&doc, &DecodeOptions::default()).unwrap_err();
        assert!(e.to_string().contains("wrong number of elements"), "{e}");

        // a 12-byte zlib stream cannot inflate to 4 GB (deflate's ratio is at
        // most 1032:1)
        let doc = pjson(
            "{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[4000000000],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4000000000],\"_ArrayZipData_\":\"eJwDAAAAAAE=\"}",
        );
        let e = decode(&doc, &DecodeOptions::default()).unwrap_err();
        assert!(e.to_string().contains("more than its"), "{e}");

        // highly compressible data within the bound still decode: 4 MB of
        // zeros, zlib-compressed to about 4 KB
        let z = crate::api::save_bytes(
            &crate::value::Value::nd(
                NdArray::make(DType::UInt8, &[4 << 20], Order::RowMajor, false).unwrap(),
            ),
            &crate::api::SaveOptions {
                format: crate::api::Format::Json,
                jdata: EncodeOptions {
                    compression: "zlib".into(),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let v = crate::api::load_bytes(&z, &Default::default()).unwrap();
        assert_eq!(v.as_ndarray().unwrap().numel(), 4 << 20);
    }

    /// Base64 text of method's stream of bytes (for documents made in the tests).
    fn zb64(method: &str, bytes: &[u8]) -> String {
        let z = zmat::compress(method, bytes, 0, &zmat::Options::default()).unwrap();
        String::from_utf8(jdai_codecs::base64::encode(&z, 0)).unwrap()
    }

    fn le_i16(v: &[i16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn be_i16(v: &[i16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_be_bytes()).collect()
    }

    /// A JSON document decoded as load does it: numeric lists as N-D arrays, integers kept.
    fn dec(doc: &str) -> Result<Value> {
        let o = JsonReadOptions {
            integers: true,
            numeric_arrays: true,
            ..Default::default()
        };
        decode(
            &json::parse_bytes(doc.as_bytes(), &o)?,
            &DecodeOptions::default(),
        )
    }

    #[test]
    fn decoding_corners() {
        // a big-endian payload, real and complex (the elements are swapped)
        let doc = format!(
            "{{\"_ArrayType_\":\"int16\",\"_ArraySize_\":[3],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipEndian_\":\"big\",\"_ArrayZipSize_\":[1,3],\"_ArrayZipData_\":\"{}\"}}",
            zb64("zlib", &be_i16(&[1, -2, 300]))
        );
        let v = dec(&doc).unwrap();
        assert_eq!(djson(&v), "[1,-2,300]");
        let doc = format!(
            "{{\"_ArrayType_\":\"int16\",\"_ArraySize_\":[2],\"_ArrayIsComplex_\":true,\"_ArrayZipType_\":\"zlib\",\"_ArrayZipEndian_\":\"big\",\"_ArrayZipSize_\":[2,2],\"_ArrayZipData_\":\"{}\"}}",
            zb64("zlib", &be_i16(&[1, 2, 3, 4]))
        );
        let c = dec(&doc).unwrap();
        let a = c.as_ndarray().unwrap();
        // real parts 1, 2 and imaginary parts 3, 4: element 0 is 1 + 3i
        assert!(a.complex && a.get(0) == 1.0 && a.get(1) == 2.0);
        assert_eq!(a.bytes()[2..4], 3i16.to_le_bytes());
        // a big-endian payload in a column-major 2x2 (through the transposing buffer)
        let doc = format!(
            "{{\"_ArrayType_\":\"int16\",\"_ArraySize_\":[2,2],\"_ArrayOrder_\":\"c\",\"_ArrayZipType_\":\"zlib\",\"_ArrayZipEndian_\":\"big\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":\"{}\"}}",
            zb64("zlib", &be_i16(&[1, 2, 3, 4]))
        );
        let v = dec(&doc).unwrap();
        assert_eq!(v.as_ndarray().unwrap().get(1), 2.0);
        // a compressed logical array: any nonzero byte is true
        let doc = format!(
            "{{\"_ArrayType_\":\"logical\",\"_ArraySize_\":[4],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":\"{}\"}}",
            zb64("zlib", &[0, 7, 1, 255])
        );
        let v = dec(&doc).unwrap();
        assert_eq!(v.as_ndarray().unwrap().bytes(), &[0, 1, 1, 1]);
        let doc = "{\"_ArrayType_\":\"logical\",\"_ArraySize_\":[2,2],\"_ArrayOrder_\":\"c\",\"_ArrayData_\":[0,3,1,0]}";
        assert_eq!(
            dec(doc)
                .unwrap()
                .as_ndarray()
                .unwrap()
                .bytes()
                .iter()
                .filter(|&&b| b == 1)
                .count(),
            2
        );
        // chunks: one stored as a typed array (an uncompressed chunk, as BJData can hold one:
        // any type but uint8, which is a byte stream), one compressed; the error for a typed
        // chunk of the wrong size
        let chunked = |first: &[i16]| {
            let mut t =
                NdArray::make(DType::Int16, &[first.len() as u64], Order::RowMajor, false).unwrap();
            t.bytes_mut().copy_from_slice(&le_i16(first));
            let mut a = Value::object();
            a.set("_ArrayType_", "int16");
            a.set("_ArraySize_", Value::list(vec![Value::from(4)]));
            a.set("_ArrayChunks_", Value::list(vec![Value::from(2)]));
            a.set("_ArrayZipType_", "zlib");
            a.set(
                "_ArrayZipSize_",
                Value::list(vec![Value::from(1), Value::from(4)]),
            );
            a.set(
                "_ArrayZipData_",
                Value::list(vec![
                    Value::nd(t),
                    Value::string(zb64("zlib", &le_i16(&[7, 8]))),
                ]),
            );
            decode(&a, &DecodeOptions::default())
        };
        assert_eq!(djson(&chunked(&[500, 600]).unwrap()), "[500,600,7,8]");
        assert!(chunked(&[500, 600, 900]).is_err());
        // a constant chunk (a number for a whole tile), of a number type and of logical
        let doc = format!(
            "{{\"_ArrayType_\":\"int16\",\"_ArraySize_\":[4],\"_ArrayChunks_\":[2],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":[9,\"{}\"]}}",
            zb64("zlib", &le_i16(&[7, 8]))
        );
        let v = dec(&doc).unwrap();
        assert_eq!(djson(&v), "[9,9,7,8]");
        let doc = format!(
            "{{\"_ArrayType_\":\"logical\",\"_ArraySize_\":[4],\"_ArrayChunks_\":[2],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":[true,\"{}\"]}}",
            zb64("zlib", &[0, 1])
        );
        assert_eq!(
            dec(&doc).unwrap().as_ndarray().unwrap().bytes(),
            &[1, 1, 0, 1]
        );
        // a fill value for tiles that are null
        let doc = format!(
            "{{\"_ArrayType_\":\"int16\",\"_ArraySize_\":[4],\"_ArrayChunks_\":[2],\"_ArrayFillValue_\":-1,\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":[null,\"{}\"]}}",
            zb64("zlib", &le_i16(&[7, 8]))
        );
        assert_eq!(djson(&dec(&doc).unwrap()), "[-1,-1,7,8]");
        // NaN and infinities are strings in JSON, as a constant tile and as the fill value;
        // -0.0 keeps its sign
        let v = dec(
            "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[10],\"_ArrayChunks_\":[2],\"_ArrayFillValue_\":\"-_Inf_\",\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,10],\"_ArrayZipData_\":[\"_NaN_\",\"_Inf_\",\"+_Inf_\",null,-0.0]}",
        )
        .unwrap();
        let a = v.as_ndarray().unwrap();
        assert!(a.get(0).is_nan() && a.get(1).is_nan());
        assert!((2..6).all(|k| a.get(k) == f64::INFINITY));
        assert!((6..8).all(|k| a.get(k) == f64::NEG_INFINITY));
        assert!((8..10).all(|k| a.get(k) == 0.0 && a.get(k).is_sign_negative()));
        // errors: more chunk dimensions than the size, a chunk count that does not match, a
        // negative (bit) shuffle, too few numbers, a payload that is not the size declared, a
        // zlib payload given as lz4
        let z = zb64("zlib", &le_i16(&[7, 8]));
        for bad in [
            format!("{{\"_ArrayType_\":\"int16\",\"_ArraySize_\":[4],\"_ArrayChunks_\":[2,1,1],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":[\"{z}\",\"{z}\"]}}"),
            format!("{{\"_ArrayType_\":\"int16\",\"_ArraySize_\":[4],\"_ArrayChunks_\":[2],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":[\"{z}\"]}}"),
            format!("{{\"_ArrayType_\":\"int16\",\"_ArraySize_\":[4],\"_ArrayShuffle_\":-1,\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":\"{z}\"}}"),
            "{\"_ArrayType_\":\"int64\",\"_ArraySize_\":[3],\"_ArrayData_\":[1,2]}".to_string(),
            "{\"_ArrayType_\":\"uint64\",\"_ArraySize_\":[2,2],\"_ArrayOrder_\":\"c\",\"_ArrayData_\":[1,2,3]}".to_string(),
            format!("{{\"_ArrayType_\":\"int16\",\"_ArraySize_\":[3],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,3],\"_ArrayZipData_\":\"{z}\"}}"),
            format!("{{\"_ArrayType_\":\"int16\",\"_ArraySize_\":[3],\"_ArrayZipType_\":\"lz4\",\"_ArrayZipSize_\":[1,3],\"_ArrayZipData_\":\"{z}\"}}"),
        ] {
            assert!(dec(&bad).is_err(), "{bad}");
        }
        // a shuffled payload (_ArrayShuffle_: the element size, 2 bytes) and 64-bit integers exactly
        let mut sh = vec![0u8; 6];
        let raw = le_i16(&[1, 2, 3]);
        for k in 0..3 {
            sh[k] = raw[2 * k];
            sh[3 + k] = raw[2 * k + 1];
        }
        let doc = format!(
            "{{\"_ArrayType_\":\"int16\",\"_ArraySize_\":[3],\"_ArrayShuffle_\":2,\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,3],\"_ArrayZipData_\":\"{}\"}}",
            zb64("zlib", &sh)
        );
        assert_eq!(djson(&dec(&doc).unwrap()), "[1,2,3]");
        let doc = "{\"_ArrayType_\":\"uint64\",\"_ArraySize_\":[2,2],\"_ArrayOrder_\":\"c\",\"_ArrayData_\":[18446744073709551615,1,2,3]}";
        let v = dec(doc).unwrap();
        assert_eq!(v.as_ndarray().unwrap().bytes()[..8], u64::MAX.to_le_bytes());
        let doc = "{\"_ArrayType_\":\"int64\",\"_ArraySize_\":[2],\"_ArrayIsComplex_\":true,\"_ArrayData_\":[[-9223372036854775808,1],[2,3]]}";
        assert!(dec(doc).unwrap().as_ndarray().unwrap().complex);
        // a payload that is not Base64 text: a list of the bytes, and null for no elements
        let doc = "{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[2],\"_ArrayZipType_\":\"base64\",\"_ArrayZipSize_\":[1,2],\"_ArrayZipData_\":[1,2]}";
        assert_eq!(djson(&dec(doc).unwrap()), "[1,2]"); // the bytes as listed
        let doc = "{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[0],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,0],\"_ArrayZipData_\":null}";
        assert_eq!(djson(&dec(doc).unwrap()), "[]"); // nothing for nothing
    }

    #[test]
    fn decoding_corners_char_and_sparse() {
        // a compressed char array: a row is text, a matrix a list of its rows
        let doc = format!(
            "{{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,5],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,5],\"_ArrayZipData_\":\"{}\"}}",
            zb64("zlib", b"hello")
        );
        assert_eq!(dec(&doc).unwrap().as_str().unwrap(), "hello");
        let doc = format!(
            "{{\"_ArrayType_\":\"char\",\"_ArraySize_\":[2,2],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":\"{}\"}}",
            zb64("zlib", b"abcd")
        );
        assert_eq!(dec(&doc).unwrap().size(), 2);
        // char errors: the wrong number of elements, more than two dimensions
        assert!(
            dec("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,5],\"_ArrayData_\":[104,105]}")
                .is_err()
        );
        assert!(dec(
            "{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,2,2],\"_ArrayData_\":[97,98,99,100]}"
        )
        .is_err());
        let doc = format!(
            "{{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,6],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,6],\"_ArrayZipData_\":\"{}\"}}",
            zb64("zlib", b"hello")
        );
        assert!(dec(&doc).is_err());
        // sparse arrays: compressed (rows, columns and values as one double payload), the
        // same big-endian, transposed data (N x 3) and the errors
        let mut pay = Vec::new();
        for x in [1.0f64, 2.0, 1.0, 3.0, 5.0, 6.0] {
            pay.extend_from_slice(&x.to_le_bytes());
        }
        let sp = |zs: &str, z: &str, endian: &str| {
            format!(
                "{{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\"_ArrayZipType_\":\"zlib\",{endian}\"_ArrayZipSize_\":{zs},\"_ArrayZipData_\":\"{z}\"}}"
            )
        };
        let ok = dec(&sp("[3,2]", &zb64("zlib", &pay), ""));
        let be: Vec<u8> = pay
            .chunks(8)
            .flat_map(|c| c.iter().rev().copied())
            .collect();
        let okbe = dec(&sp(
            "[3,2]",
            &zb64("zlib", &be),
            "\"_ArrayZipEndian_\":\"big\",",
        ));
        // (sparse arrays stay their annotated objects; big-endian reads the same values)
        assert_eq!(ok.unwrap(), okbe.unwrap());
        assert!(dec(&sp("[6]", &zb64("zlib", &pay), "")).is_err());
        let t = dec("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\"_ArrayData_\":[[1,1,5],[2,3,6]]}");
        let n = dec("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\"_ArrayData_\":[[1,2],[1,3],[5,6]]}");
        // N x 3 data is read as the 3 x N it transposes
        assert_eq!(t.unwrap(), n.unwrap());
        assert!(dec("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\"_ArrayData_\":[[1,2],[1,3]]}").is_err());
        // exact 64-bit integers from N-D data, in either order
        let nd = "{\"_ArrayType_\":\"int64\",\"_ArraySize_\":[2,2],\"_ArrayOrder_\":\"c\",\"_ArrayData_\":[[9007199254740993,2],[3,4]]}";
        let v = dec(nd).unwrap();
        assert!(v.is_ndarray());
    }

    #[test]
    fn a_payload_string_that_is_not_utf8_is_an_error_not_a_panic() {
        // a raw 0xFF byte in the JSON string: its bytes are not UTF-8; the payload is Base64
        // text, read from the bytes (as_str().unwrap() panicked)
        let doc = json::parse_bytes(
            b"{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[4],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":\"eJx\xff\"}",
            &JsonReadOptions::default(),
        )
        .unwrap();
        assert!(decode(&doc, &DecodeOptions::default()).is_err());
    }

    #[test]
    fn a_chunked_payload_is_bounded_by_the_sum_of_its_chunks() {
        // 32 MiB of zeros in four zlib chunks of a few KB each: the bound is the
        // chunks' bytes together, not 8 per chunk
        let z = crate::api::save_bytes(
            &crate::value::Value::nd(
                NdArray::make(DType::UInt8, &[32 << 20], Order::RowMajor, false).unwrap(),
            ),
            &crate::api::SaveOptions {
                format: crate::api::Format::Json,
                jdata: EncodeOptions {
                    compression: "zlib".into(),
                    chunks: vec![8 << 20],
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        assert!(String::from_utf8_lossy(&z).contains("_ArrayChunks_"));
        let v = crate::api::load_bytes(&z, &Default::default()).unwrap();
        assert_eq!(v.as_ndarray().unwrap().numel(), 32 << 20);
    }
}
