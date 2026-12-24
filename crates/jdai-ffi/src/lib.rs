// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! jdai's C interface — the Rust port of `jdi/src/capi.cpp`, so that C, Fortran,
//! MATLAB and the other language bindings can share one library. No panic crosses
//! the boundary: a failing call returns `NULL` (or a negative `int`) and leaves the
//! message in [`jdai_last_error`], on the calling thread.
//!
//! Ownership mirrors the C++: [`jdai_load_file`], [`jdai_new_null`] and friends
//! return a `jdai_value*` the caller owns and releases with [`jdai_free`]; the
//! accessors ([`jdai_array_get`], [`jdai_object_value`], [`jdai_object_find`],
//! [`jdai_get`]) hand back borrowed, read-only pointers that stay valid until their
//! owner is freed or changed; [`jdai_array_append`] and [`jdai_object_set`] take
//! ownership of the item they are given.
//!
//! # Safety
//!
//! This crate is the FFI boundary, so it is the one place `unsafe` lives: the
//! pointers crossing it are raw, and the ownership rules above are what keep them
//! sound. The `jdai` library itself stays `#![forbid(unsafe_code)]`.

// The C ABI boundary: raw pointers and manual ownership are the point here.
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::missing_safety_doc)]

mod dlpack;

use jdai::api::{self, Format, LoadOptions, SaveOptions};
use jdai::dtype::DType;
use jdai::error::Error;
use jdai::json::{self, JsonReadOptions, JsonWriteOptions};
use jdai::value::{Kind, NdArray, Order, Value};
use jdai_codecs::zmat;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::ptr;
use std::slice;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// An jdai value. Opaque to C: a `jdai_value*` is a heap-allocated [`Value`], which
/// C never looks inside, only passes back.
#[repr(C)]
pub struct jdai_value {
    _opaque: [u8; 0],
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

/// The NUL-terminated copies [`jdai_get_string`] and [`jdai_object_key`] hand out,
/// one per string allocation (a value's `Arc<[u8]>`), keyed by its address.
///
/// The C++ hands back a pointer into the value's `std::string`, valid as long as
/// the value; a Rust string is not NUL-terminated, so the copy lives here instead,
/// with a `Weak` to its string. The `Weak` keeps the allocation's address from being
/// reused while the entry exists, so a pointer stays valid, and the same, for as
/// long as the string lives, and two strings never share an entry. Entries whose
/// string is gone are swept when the table has doubled since the last sweep, so
/// the table holds at most about twice the strings C still reaches.
struct CStrings {
    map: HashMap<usize, CStringEntry>,
    sweep_at: usize,
}

/// A string's `Weak` and its NUL-terminated copy.
type CStringEntry = (Weak<[u8]>, Box<[u8]>);

static C_STRINGS: OnceLock<Mutex<CStrings>> = OnceLock::new();

/// A NUL-terminated copy of `s`, valid as long as `s`'s allocation lives.
fn c_string_of(s: &Arc<[u8]>) -> *const c_char {
    let table = C_STRINGS.get_or_init(|| {
        Mutex::new(CStrings {
            map: HashMap::new(),
            sweep_at: 64,
        })
    });
    let mut t = table.lock().unwrap_or_else(|e| e.into_inner());
    let addr = s.as_ptr() as usize;
    if let Some((_, copy)) = t.map.get(&addr) {
        // the Weak keeps the address unique to this allocation, and its bytes
        // never change (an Arc<[u8]> is immutable)
        return copy.as_ptr() as *const c_char;
    }
    if t.map.len() >= t.sweep_at {
        t.map.retain(|_, (w, _)| w.strong_count() > 0);
        t.sweep_at = (2 * t.map.len()).max(64);
    }
    let mut copy = Vec::with_capacity(s.len() + 1);
    copy.extend_from_slice(s);
    copy.push(0);
    let copy = copy.into_boxed_slice();
    let p = copy.as_ptr() as *const c_char;
    t.map.insert(addr, (Arc::downgrade(s), copy));
    p
}

pub(crate) fn set_error(msg: &str) {
    let s = CString::new(msg)
        .unwrap_or_else(|_| CString::new("jdai: a string containing a NUL byte").unwrap());
    LAST_ERROR.with(|e| *e.borrow_mut() = s);
}

fn clear_error() {
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new("").unwrap());
}

/// Run `f`, turning an `Err` into the thread's error and `failed` as the result — the
/// C++ `guard`, where no exception may cross the boundary. A panic (a bug, or a
/// stray index on input no test has met) is caught here too and reported the
/// same way: unwinding out of an `extern "C"` function aborts the process, which
/// would let one bad file end the program that called jdai.
pub(crate) fn guard<T, F>(failed: T, f: F) -> T
where
    F: FnOnce() -> Result<T, Error>,
{
    clear_error();
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            set_error(&e.to_string());
            failed
        }
        Err(p) => {
            let what = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            set_error(&format!("jdai: internal error: {what}"));
            failed
        }
    }
}

// A `jdai_value*` is a `*mut Value`; C holds it as an opaque pointer and never
// dereferences it, so the two are ABI-compatible.
type ValPtr = *mut Value;

pub(crate) fn own(v: Value) -> *mut jdai_value {
    Box::into_raw(Box::new(v)) as *mut jdai_value
}

/// The `Value` behind a pointer the caller owns, or `None` when it is null.
fn take(p: *mut jdai_value) -> Option<Box<Value>> {
    if p.is_null() {
        None
    } else {
        Some(unsafe { Box::from_raw(p as ValPtr) })
    }
}

/// A borrowed `&Value` from a pointer C holds, or `None` when it is null.
pub(crate) fn borrow<'a>(p: *const jdai_value) -> Option<&'a Value> {
    if p.is_null() {
        None
    } else {
        Some(unsafe { &*(p as *const Value) })
    }
}

fn borrow_mut<'a>(p: *mut jdai_value) -> Option<&'a mut Value> {
    if p.is_null() {
        None
    } else {
        Some(unsafe { &mut *(p as ValPtr) })
    }
}

// ----------------------------------------------------------------------
// Enum mappings
// ----------------------------------------------------------------------

fn fmt(f: c_int) -> Format {
    match f {
        1 => Format::Json,
        2 => Format::Bjdata,
        3 => Format::Ubjson,
        4 => Format::MessagePack,
        5 => Format::Yaml,
        _ => Format::Auto,
    }
}

fn kind_of_v(v: &Value) -> c_int {
    match v.kind() {
        Kind::Null => 0,
        Kind::Bool => 1,
        Kind::Number => 2,
        Kind::String => 3,
        Kind::Array => 4,
        Kind::Object => 5,
        Kind::Nd => 6,
        Kind::Ext => 7,
        Kind::BigNum => 8,
    }
}

/// The C `jdai_dtype` values, in the order `jdai.h` declares them.
fn dtype_to_c(t: DType) -> c_int {
    match t {
        DType::Int8 => 0,
        DType::UInt8 => 1,
        DType::Int16 => 2,
        DType::UInt16 => 3,
        DType::Int32 => 4,
        DType::UInt32 => 5,
        DType::Int64 => 6,
        DType::UInt64 => 7,
        DType::Half => 8,
        DType::Single => 9,
        DType::Double => 10,
        DType::Bool => 11,
        DType::Char => 12,
        DType::Byte => 13,
    }
}

fn dtype_from_c(t: c_int) -> DType {
    match t {
        0 => DType::Int8,
        1 => DType::UInt8,
        2 => DType::Int16,
        3 => DType::UInt16,
        4 => DType::Int32,
        5 => DType::UInt32,
        6 => DType::Int64,
        7 => DType::UInt64,
        8 => DType::Half,
        9 => DType::Single,
        10 => DType::Double,
        11 => DType::Bool,
        12 => DType::Char,
        13 => DType::Byte,
        _ => DType::Double,
    }
}

fn order_to_c(o: Order) -> c_int {
    match o {
        Order::RowMajor => 0,
        Order::ColMajor => 1,
    }
}

fn order_from_c(o: c_int) -> Order {
    if o == 1 {
        Order::ColMajor
    } else {
        Order::RowMajor
    }
}

/// A NUL-terminated C string as an owned Rust `String`, or `""` when it is null.
unsafe fn c_str(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

#[allow(clippy::field_reassign_with_default)]
/// The C `jdai_load_flags` as a [`LoadOptions`].
fn load_options(format: c_int, flags: c_int) -> LoadOptions {
    let mut o = LoadOptions::default();
    o.format = fmt(format);
    o.decode = flags & 1 == 0; // JDAI_NO_DECODE
    o.jdata.order = if flags & 4 != 0 {
        jdai::jdata::OrderMode::ColMajor
    } else if flags & 2 != 0 {
        jdai::jdata::OrderMode::RowMajor
    } else {
        jdai::jdata::OrderMode::Keep
    };
    o.json.numeric_arrays = flags & 8 != 0;
    o.binary.soa_columns = flags & 16 != 0;
    o.binary.zero_copy = flags & 32 != 0;
    o
}

// ----------------------------------------------------------------------
// The library
// ----------------------------------------------------------------------

/// The library version, `"major.minor.patch"`. The pointer is static.
#[no_mangle]
pub extern "C" fn jdai_version() -> *const c_char {
    // api::version() is a &'static str (the package version), so the pointer is stable
    api::version().as_ptr() as *const c_char
}

/// The last error on this thread (`""` when there is none). The pointer stays valid
/// until the next call on this thread.
#[no_mangle]
pub extern "C" fn jdai_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

// ----------------------------------------------------------------------
// Loading and saving
// ----------------------------------------------------------------------

/// Read a file. `format` is a [`jdai_format`] (0: from the name, else the bytes) and
/// `flags` a mask of the `JDAI_LOAD_*` values. `NULL` (with [`jdai_last_error`]) on
/// failure.
#[no_mangle]
pub unsafe extern "C" fn jdai_load_file(
    path: *const c_char,
    format: c_int,
    flags: c_int,
) -> *mut jdai_value {
    let path = c_str(path);
    let o = load_options(format, flags);
    guard(ptr::null_mut(), || api::load(&path, &o).map(own))
}

/// Read a buffer. `format` 0 sniffs the bytes.
#[no_mangle]
pub unsafe extern "C" fn jdai_load_buffer(
    data: *const u8,
    n: usize,
    format: c_int,
    flags: c_int,
) -> *mut jdai_value {
    if data.is_null() && n != 0 {
        set_error("jdai_load_buffer: a null buffer");
        return ptr::null_mut();
    }
    let bytes: &[u8] = if n == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, n)
    };
    let o = load_options(format, flags);
    guard(ptr::null_mut(), || api::load_bytes(bytes, &o).map(own))
}

#[allow(clippy::field_reassign_with_default)]
/// The C `jdai_save_options` as a [`SaveOptions`]. The C struct's `reserved` tail is
/// ignored, so an older caller's struct still works.
fn save_options(p: *const jdai_save_options) -> SaveOptions {
    let mut o = SaveOptions::default();
    // as the JData class saves: lists stay lists (a list of numbers would
    // otherwise collapse to a typed array and read back as an N-D array)
    o.binary.typed_list_min = 0;
    if p.is_null() {
        return o;
    }
    // SAFETY: the caller passes a pointer to a fully initialised jdai_save_options.
    let c = unsafe { &*p };
    o.format = fmt(c.format);
    o.encode = c.encode != 0;
    o.jdata.compression = if c.compression.is_null() {
        String::new()
    } else {
        // SAFETY: a NUL-terminated C string.
        unsafe { CStr::from_ptr(c.compression) }
            .to_string_lossy()
            .into_owned()
    };
    o.jdata.level = c.level;
    o.jdata.compress_min = c.compress_min;
    o.jdata.shuffle = c.shuffle as i64;
    o.jdata.keep_order = c.keep_order != 0;
    o.binary.compact = c.compact != 0;
    o.binary.keep_order = c.keep_order != 0;
    o.binary.soa = if c.soa == 0 {
        jdai::bjwrite::SoA::Off
    } else if c.soa == 2 {
        jdai::bjwrite::SoA::Row
    } else {
        jdai::bjwrite::SoA::Column
    };
    o.json.indent = if c.indent < 0 {
        "\t".to_string()
    } else {
        " ".repeat(c.indent as usize)
    };
    o.json.float_digits = c.float_digits;
    o.binary.align = if c.align > 0 { c.align as usize } else { 0 };
    // as the JData class saves: lists stay lists (a typed array is already an NDArray)
    o.binary.typed_list_min = 0;
    o
}

/// Write a file; 0 on success, -1 on failure (with [`jdai_last_error`]).
#[no_mangle]
pub unsafe extern "C" fn jdai_save_file(
    path: *const c_char,
    v: *const jdai_value,
    o: *const jdai_save_options,
) -> c_int {
    let path = c_str(path);
    let so = save_options(o);
    guard(-1, || match borrow(v) {
        Some(v) => api::save(&path, v, &so).map(|()| 0),
        None => Err(Error::bad("no value")),
    })
}

/// Serialize to a new buffer (release it with [`jdai_free_buffer`]); `NULL` on
/// failure, the size in `*n`.
#[no_mangle]
pub unsafe extern "C" fn jdai_save_buffer(
    v: *const jdai_value,
    o: *const jdai_save_options,
    n: *mut usize,
) -> *mut u8 {
    let so = save_options(o);
    // NULL on failure, as documented (an empty Vec was copied out as a 1-byte buffer)
    let r = guard(None, || match borrow(v) {
        Some(v) => api::save_bytes(v, &so).map(Some),
        None => Err(Error::bad("no value")),
    });
    match r {
        Some(b) => copy_out(&b, n),
        None => ptr::null_mut(),
    }
}

/// A copied buffer as C owns it (malloc'd, as the C++ `copy_out` does, so
/// [`jdai_free_buffer`]'s `free` pairs with it); the size in `*outn` when not null.
unsafe fn copy_out(src: &[u8], outn: *mut usize) -> *mut u8 {
    let b = libc::malloc(src.len().max(1)) as *mut u8;
    if b.is_null() {
        set_error("jdai: out of memory");
        return ptr::null_mut();
    }
    if !src.is_empty() {
        ptr::copy_nonoverlapping(src.as_ptr(), b, src.len());
    }
    if !outn.is_null() {
        *outn = src.len();
    }
    b
}

/// Release a buffer from [`jdai_save_buffer`], [`jdai_dumps`] or [`jdai_to_bjdata`].
#[no_mangle]
pub unsafe extern "C" fn jdai_free_buffer(p: *mut u8) {
    if !p.is_null() {
        libc::free(p as *mut libc::c_void);
    }
}

/// Release a value.
#[no_mangle]
pub extern "C" fn jdai_free(v: *mut jdai_value) {
    drop(take(v));
}

/// A deep copy of a value.
#[no_mangle]
pub extern "C" fn jdai_copy(v: *const jdai_value) -> *mut jdai_value {
    guard(ptr::null_mut(), || match borrow(v) {
        Some(v) => Ok(own(v.clone())),
        None => Err(Error::bad("no value")),
    })
}

// ----------------------------------------------------------------------
// The save options struct (jdai.h's jdai_save_options, repr(C) so the layout
// matches a C caller's)
// ----------------------------------------------------------------------

/// Save settings; [`jdai_save_options_init`] fills in the defaults. `repr(C)` so the
/// layout matches the C struct field for field.
#[repr(C)]
pub struct jdai_save_options {
    /// 0: from the file name, else BJData
    pub format: c_int,
    /// annotate arrays that need it (default 1)
    pub encode: c_int,
    /// null or "" (none), "zlib", "gzip", "lz4", "lz4hc", "zstd", ...
    pub compression: *const c_char,
    /// compression level (0: the method's default)
    pub level: c_int,
    /// compress arrays of more elements than this (300)
    pub compress_min: u64,
    /// byte-shuffle compressed payloads: 0, -1 (element size), N
    pub shuffle: c_int,
    /// BJData/MessagePack: whole numbers in the smallest integer type
    pub compact: c_int,
    /// keep column-major arrays as they are (default 1)
    pub keep_order: c_int,
    /// BJData records: 0 none, 1 columnar (default), 2 interleaved
    pub soa: c_int,
    /// JSON: spaces per level (0: compact), -1 for a tab
    pub indent: c_int,
    /// JSON: 0 for the shortest round trip, else %.Ng
    pub float_digits: c_int,
    /// BJData: uncompressed arrays start at multiples of this many bytes
    pub align: c_int,
    reserved: [c_int; 7],
}

/// Fill `o` with the default save settings.
#[no_mangle]
pub extern "C" fn jdai_save_options_init(o: *mut jdai_save_options) {
    if o.is_null() {
        return;
    }
    // SAFETY: the caller passes a pointer to a jdai_save_options to initialise.
    unsafe {
        let p = &mut *o;
        ptr::write(
            p,
            jdai_save_options {
                format: 0,
                encode: 1,
                compression: ptr::null(),
                level: 0,
                compress_min: 300,
                shuffle: 0,
                compact: 0,
                keep_order: 1,
                soa: 1,
                indent: 0,
                float_digits: 0,
                align: 0,
                reserved: [0; 7],
            },
        );
    }
}

/// The default save options, by value (as [`jdai_save_options_init`] fills).
#[no_mangle]
pub extern "C" fn jdai_save_options_default() -> jdai_save_options {
    jdai_save_options {
        format: 0,
        encode: 1,
        compression: ptr::null(),
        level: 0,
        compress_min: 300,
        shuffle: 0,
        compact: 0,
        keep_order: 1,
        soa: 1,
        indent: 0,
        float_digits: 0,
        align: 0,
        reserved: [0; 7],
    }
}

// ----------------------------------------------------------------------
// Inspecting
// ----------------------------------------------------------------------

/// The value's kind (a [`jdai_kind`]).
#[no_mangle]
pub extern "C" fn jdai_kind_of(v: *const jdai_value) -> c_int {
    guard(-1, || match borrow(v) {
        Some(v) => Ok(kind_of_v(v)),
        None => Err(Error::bad("no value")),
    })
}

/// Items (array), members (object) or elements (N-D array); 1 for a scalar, 0 for
/// null.
#[no_mangle]
pub extern "C" fn jdai_size(v: *const jdai_value) -> usize {
    guard(0, || match borrow(v) {
        Some(v) => Ok(match v {
            Value::Array(a) => a.items.len(),
            Value::Object(o) => o.len(),
            Value::Nd(a) => a.numel(),
            Value::Null => 0,
            _ => 1,
        }),
        None => Err(Error::bad("no value")),
    })
}

/// Whether two values are equal (deep equality).
#[no_mangle]
pub extern "C" fn jdai_equal(a: *const jdai_value, b: *const jdai_value) -> c_int {
    match (borrow(a), borrow(b)) {
        (Some(x), Some(y)) => c_int::from(x == y),
        _ => {
            set_error("no value");
            0
        }
    }
}

fn number_or_err(v: &Value, what: &str) -> Result<f64, Error> {
    v.as_double().map_err(|_| Error::bad(what))
}

/// A value as a boolean.
#[no_mangle]
pub extern "C" fn jdai_get_bool(v: *const jdai_value) -> c_int {
    guard(0, || match borrow(v) {
        Some(v) => Ok(c_int::from(v.as_bool()?)),
        None => Err(Error::bad("no value")),
    })
}

/// A value as a double.
#[no_mangle]
pub extern "C" fn jdai_get_double(v: *const jdai_value) -> f64 {
    guard(0.0, || match borrow(v) {
        Some(v) => number_or_err(v, "jdai_get_double: not a number"),
        None => Err(Error::bad("no value")),
    })
}

/// A value as a signed 64-bit integer.
#[no_mangle]
pub extern "C" fn jdai_get_int64(v: *const jdai_value) -> i64 {
    guard(0, || match borrow(v) {
        Some(v) => v
            .as_i64()
            .map_err(|_| Error::bad("jdai_get_int64: not an integer")),
        None => Err(Error::bad("no value")),
    })
}

/// A value as an unsigned 64-bit integer.
#[no_mangle]
pub extern "C" fn jdai_get_uint64(v: *const jdai_value) -> u64 {
    guard(0, || match borrow(v) {
        Some(v) => v
            .as_u64()
            .map_err(|_| Error::bad("jdai_get_uint64: not an integer")),
        None => Err(Error::bad("no value")),
    })
}

/// A number's (or an N-D array's) element type.
#[no_mangle]
pub extern "C" fn jdai_number_dtype(v: *const jdai_value) -> c_int {
    guard(-1, || match borrow(v) {
        Some(v) => Ok(match v {
            Value::Number(n) => dtype_to_c(n.dtype()),
            Value::Nd(a) => dtype_to_c(a.dtype),
            _ => -1,
        }),
        None => Err(Error::bad("no value")),
    })
}

/// A string's (or a big number's) UTF-8 bytes, NUL-terminated; its length in `*len`
/// when not null. The pointer is valid as long as the string's value (as the C++
/// one, a pointer into the value); the caller must not free it.
#[no_mangle]
pub unsafe extern "C" fn jdai_get_string(v: *const jdai_value, len: *mut usize) -> *const c_char {
    guard(ptr::null(), || match borrow(v) {
        Some(v) => {
            let s = match v {
                Value::String(s) | Value::BigNum(s) => s,
                _ => return Err(Error::bad("jdai_get_string: not a string")),
            };
            if !len.is_null() {
                *len = s.len();
            }
            // nothing in this interface appends to a string
            s.exact()
                .map(c_string_of)
                .ok_or_else(|| Error::bad("jdai_get_string: a string with room for more"))
        }
        None => Err(Error::bad("no value")),
    })
}

// ----------------------------------------------------------------------
// Reading: array items, object members
// ----------------------------------------------------------------------

/// The i-th item of an array (borrowed); `NULL` when out of range.
#[no_mangle]
pub extern "C" fn jdai_array_get(v: *const jdai_value, i: usize) -> *const jdai_value {
    guard(ptr::null(), || match borrow(v) {
        Some(v) => match v {
            Value::Array(a) if i < a.items.len() => {
                Ok(&a.items[i] as *const Value as *const jdai_value)
            }
            Value::Array(_) => Err(Error::bad("array index out of range")),
            _ => Err(Error::bad("jdai_array_get: not an array")),
        },
        None => Err(Error::bad("no value")),
    })
}

/// The i-th member's key (borrowed, NUL-terminated, valid as long as the key);
/// `NULL` when out of range. The length in `*len` when not null.
#[no_mangle]
pub unsafe extern "C" fn jdai_object_key(
    v: *const jdai_value,
    i: usize,
    len: *mut usize,
) -> *const c_char {
    guard(ptr::null(), || match borrow(v) {
        Some(v) => match v {
            Value::Object(o) if i < o.len() => {
                let key = o[i].0.shared();
                if !len.is_null() {
                    *len = key.len();
                }
                Ok(c_string_of(key))
            }
            Value::Object(_) => Err(Error::bad("object index out of range")),
            _ => Err(Error::bad("jdai_object_key: not an object")),
        },
        None => Err(Error::bad("no value")),
    })
}

/// The i-th member's value (borrowed); `NULL` when out of range.
#[no_mangle]
pub extern "C" fn jdai_object_value(v: *const jdai_value, i: usize) -> *const jdai_value {
    guard(ptr::null(), || match borrow(v) {
        Some(v) => match v {
            Value::Object(o) if i < o.len() => Ok(&o[i].1 as *const Value as *const jdai_value),
            Value::Object(_) => Err(Error::bad("object index out of range")),
            _ => Err(Error::bad("jdai_object_value: not an object")),
        },
        None => Err(Error::bad("no value")),
    })
}

/// A member by key, a JSON-Mmap path (`$.a.b[2]`) or a JSON Pointer (`/a/b/2`);
/// borrowed; `NULL` (with [`jdai_last_error`]) when there is none.
#[no_mangle]
pub extern "C" fn jdai_get(v: *const jdai_value, key_or_path: *const c_char) -> *const jdai_value {
    let key = unsafe { c_str(key_or_path) };
    guard(ptr::null(), || match borrow(v) {
        Some(v) => {
            // a JSON-Mmap path (`$...`) or a JSON Pointer (`/...`) walks the tree;
            // a bare name is a member of this value. C++ `Value::at_path` takes a
            // bare name as the member path `$.name`, so route it there (a name
            // with `.`, `[`, `'` or `\` is quoted into `['name']` by `mmap_member`).
            let found = if key.starts_with('$') || key.starts_with('/') {
                v.at_path(&key).ok()
            } else {
                v.at_path(&jdai::mmap::mmap_member("$", &key)).ok()
            };
            match found {
                Some(x) => Ok(x as *const Value as *const jdai_value),
                None => Err(Error::bad("jdai_get: no such member or path")),
            }
        }
        None => Err(Error::bad("no value")),
    })
}

// ----------------------------------------------------------------------
// N-D arrays
// ----------------------------------------------------------------------

/// An N-D array's element type.
#[no_mangle]
pub extern "C" fn jdai_nd_dtype(v: *const jdai_value) -> c_int {
    guard(-1, || match borrow(v).and_then(|v| v.as_ndarray().ok()) {
        Some(a) => Ok(dtype_to_c(a.dtype)),
        None => Err(Error::bad("jdai_nd_dtype: not an N-D array")),
    })
}

/// The number of dimensions.
#[no_mangle]
pub extern "C" fn jdai_nd_ndim(v: *const jdai_value) -> usize {
    guard(0, || match borrow(v).and_then(|v| v.as_ndarray().ok()) {
        Some(a) => Ok(a.dims.len()),
        None => Err(Error::bad("jdai_nd_ndim: not an N-D array")),
    })
}

/// Copy the dims (logical order) into `dims[0..ndim)`.
#[no_mangle]
pub unsafe extern "C" fn jdai_nd_dims(v: *const jdai_value, dims: *mut u64) {
    if dims.is_null() {
        set_error("jdai_nd_dims: a null dims array");
        return;
    }
    guard((), || match borrow(v).and_then(|v| v.as_ndarray().ok()) {
        Some(a) => {
            let n = a.dims.len();
            let d = slice::from_raw_parts_mut(dims, n);
            for (slot, &x) in d.iter_mut().zip(a.dims.iter()) {
                *slot = x;
            }
            Ok(())
        }
        None => Err(Error::bad("jdai_nd_dims: not an N-D array")),
    });
}

/// The array's memory order.
#[no_mangle]
pub extern "C" fn jdai_nd_order(v: *const jdai_value) -> c_int {
    guard(-1, || match borrow(v).and_then(|v| v.as_ndarray().ok()) {
        Some(a) => Ok(order_to_c(a.order)),
        None => Err(Error::bad("jdai_nd_order: not an N-D array")),
    })
}

/// Whether the array is complex.
#[no_mangle]
pub extern "C" fn jdai_nd_is_complex(v: *const jdai_value) -> c_int {
    guard(0, || match borrow(v).and_then(|v| v.as_ndarray().ok()) {
        Some(a) => Ok(c_int::from(a.complex)),
        None => Err(Error::bad("jdai_nd_is_complex: not an N-D array")),
    })
}

/// The elements' memory (complex: interleaved pairs); the size in `*nbytes` when not
/// null. Borrowed: valid until the value is freed or changed.
#[no_mangle]
pub extern "C" fn jdai_nd_data(v: *const jdai_value, nbytes: *mut usize) -> *const u8 {
    guard(ptr::null(), || {
        match borrow(v).and_then(|v| v.as_ndarray().ok()) {
            Some(a) => {
                let b = a.bytes();
                if !nbytes.is_null() {
                    unsafe { *nbytes = b.len() };
                }
                Ok(b.as_ptr())
            }
            None => Err(Error::bad("jdai_nd_data: not an N-D array")),
        }
    })
}

/// Writable memory of an N-D array this caller owns (the size is the array's
/// own: `jdai_nd_data`'s `nbytes`, or the dims and element type). As C++
/// `jdai_nd_mutable_data`, which takes no size out-param.
#[no_mangle]
pub unsafe extern "C" fn jdai_nd_mutable_data(v: *mut jdai_value) -> *mut u8 {
    guard(ptr::null_mut(), || match borrow_mut(v) {
        Some(Value::Nd(a)) => {
            // copy-on-write: a shared array is cloned before it is written, as the
            // Rust Value does everywhere else
            let arr = std::sync::Arc::make_mut(a);
            Ok(arr.bytes_mut().as_mut_ptr())
        }
        _ => Err(Error::bad("jdai_nd_mutable_data: not an N-D array")),
    })
}

// ----------------------------------------------------------------------
// Building
// ----------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn jdai_new_null() -> *mut jdai_value {
    own(Value::Null)
}

#[no_mangle]
pub extern "C" fn jdai_new_bool(b: c_int) -> *mut jdai_value {
    own(Value::Bool(b != 0))
}

#[no_mangle]
pub extern "C" fn jdai_new_double(d: f64) -> *mut jdai_value {
    own(Value::number(DType::Double, d))
}

#[no_mangle]
pub extern "C" fn jdai_new_int64(i: i64) -> *mut jdai_value {
    own(Value::integer(i, DType::Int64))
}

#[no_mangle]
pub extern "C" fn jdai_new_uint64(u: u64) -> *mut jdai_value {
    own(Value::uinteger(u, DType::UInt64))
}

/// A number of a given element type.
#[no_mangle]
pub extern "C" fn jdai_new_number(t: c_int, d: f64) -> *mut jdai_value {
    own(Value::number(dtype_from_c(t), d))
}

/// A string from its bytes and length (a NUL byte ends it early, as C would).
#[no_mangle]
pub unsafe extern "C" fn jdai_new_string(s: *const c_char, len: usize) -> *mut jdai_value {
    let text = if s.is_null() {
        String::new()
    } else if len == 0 {
        // a null pointer with no length is an empty string; a non-null one is CStr
        CStr::from_ptr(s).to_string_lossy().into_owned()
    } else {
        String::from_utf8_lossy(slice::from_raw_parts(s as *const u8, len)).into_owned()
    };
    own(Value::string(text))
}

/// A string from NUL-terminated UTF-8 text.
#[no_mangle]
pub unsafe extern "C" fn jdai_new_text(s: *const c_char) -> *mut jdai_value {
    jdai_new_string(s, 0)
}

#[no_mangle]
pub extern "C" fn jdai_new_array() -> *mut jdai_value {
    own(Value::list(Vec::new()))
}

#[no_mangle]
pub extern "C" fn jdai_new_object() -> *mut jdai_value {
    own(Value::object())
}

/// An N-D array; `data` (numel elements, interleaved pairs when complex) is copied,
/// or the array is zero-filled when `data` is null.
#[no_mangle]
pub unsafe extern "C" fn jdai_new_ndarray(
    t: c_int,
    ndim: usize,
    dims: *const u64,
    order: c_int,
    complex: c_int,
    data: *const u8,
) -> *mut jdai_value {
    guard(ptr::null_mut(), || {
        let dt = dtype_from_c(t);
        let dims_slice = if ndim == 0 {
            &[]
        } else if dims.is_null() {
            return Err(Error::bad("jdai_new_ndarray: a null dims array"));
        } else {
            slice::from_raw_parts(dims, ndim)
        };
        let mut a = NdArray::make(dt, dims_slice, order_from_c(order), complex != 0)?;
        let n = a.nbytes(); // both halves of a complex array
        if !data.is_null() && n > 0 {
            a.bytes_mut()[..n].copy_from_slice(slice::from_raw_parts(data, n));
        }
        Ok(own(Value::nd(a)))
    })
}

/// A typed 1-D array of `n` elements (copied; zeros when `data` is null).
#[no_mangle]
pub unsafe extern "C" fn jdai_new_vector(t: c_int, n: usize, data: *const u8) -> *mut jdai_value {
    let dims = [n as u64];
    jdai_new_ndarray(t, 1, dims.as_ptr(), 0, 0, data)
}

/// A typed rows x cols matrix from row-major data (copied; zeros when `data` is null).
#[no_mangle]
pub unsafe extern "C" fn jdai_new_matrix(
    t: c_int,
    rows: usize,
    cols: usize,
    data: *const u8,
) -> *mut jdai_value {
    let dims = [rows as u64, cols as u64];
    jdai_new_ndarray(t, 2, dims.as_ptr(), 0, 0, data)
}

/// Append to an array (takes ownership of `item`); 0 on success.
#[no_mangle]
pub unsafe extern "C" fn jdai_array_append(arr: *mut jdai_value, item: *mut jdai_value) -> c_int {
    // the item is taken whether or not the append succeeds
    let owned = take(item);
    guard(-1, || match borrow_mut(arr) {
        Some(val) => {
            if let Some(it) = owned {
                val.push(*it);
            }
            if val.is_array() {
                Ok(0)
            } else {
                Err(Error::bad("jdai_array_append: not an array"))
            }
        }
        None => Err(Error::bad("no value")),
    })
}

/// Set a member, replacing one of the same key (takes ownership of `item`); 0 on
/// success.
#[no_mangle]
pub unsafe extern "C" fn jdai_object_set(
    obj: *mut jdai_value,
    key: *const c_char,
    item: *mut jdai_value,
) -> c_int {
    let k = c_str(key);
    let owned = take(item);
    guard(-1, || match borrow_mut(obj) {
        Some(val) => {
            if let Some(it) = owned {
                val.set(&k, *it);
            }
            if val.is_object() {
                Ok(0)
            } else {
                Err(Error::bad("jdai_object_set: not an object"))
            }
        }
        None => Err(Error::bad("no value")),
    })
}

// ----------------------------------------------------------------------
// Shorter forms
// ----------------------------------------------------------------------

/// Read a file (format from the name, else the bytes), JData decoded.
#[no_mangle]
pub unsafe extern "C" fn jdai_load(path: *const c_char) -> *mut jdai_value {
    let path = c_str(path);
    let o = LoadOptions::default();
    guard(ptr::null_mut(), || api::load(&path, &o).map(own))
}

/// Write a file with the default options (format from the name); 0 on success.
#[no_mangle]
pub unsafe extern "C" fn jdai_save(path: *const c_char, v: *const jdai_value) -> c_int {
    jdai_save_with(path, v, ptr::null())
}

/// Write a file with these options; 0 on success.
#[no_mangle]
pub unsafe extern "C" fn jdai_save_with(
    path: *const c_char,
    v: *const jdai_value,
    o: *const jdai_save_options,
) -> c_int {
    jdai_save_file(path, v, o)
}

/// Parse JSON text (NUL-terminated); whole numbers without a decimal point are
/// integers.
#[no_mangle]
pub unsafe extern "C" fn jdai_parse(text: *const c_char) -> *mut jdai_value {
    let t = c_str(text);
    let o = JsonReadOptions {
        integers: true,
        ..Default::default()
    };
    guard(ptr::null_mut(), || {
        json::parse_bytes(t.as_bytes(), &o).map(own)
    })
}

/// JSON text (a new NUL-terminated buffer: [`jdai_free_buffer`]); `indent` < 0
/// compact, else spaces per level.
#[no_mangle]
pub unsafe extern "C" fn jdai_dumps(v: *const jdai_value, indent: c_int) -> *mut c_char {
    let r = guard(None, || match borrow(v) {
        Some(v) => {
            let o = JsonWriteOptions {
                indent: if indent < 0 {
                    String::new()
                } else {
                    " ".repeat(indent as usize)
                },
                float_point: true, // 1.0, not 1: a double reads back as a double
                ..Default::default()
            };
            json::dump(v, &o).map(Some)
        }
        None => Err(Error::bad("no value")),
    });
    let Some(r) = r else {
        return ptr::null_mut();
    };
    let mut bytes = r.into_bytes();
    bytes.push(0);
    copy_out(&bytes, ptr::null_mut()) as *mut c_char
}

/// BJData bytes (a new buffer: [`jdai_free_buffer`]; its size in `*n`); lists stay
/// lists.
#[no_mangle]
pub unsafe extern "C" fn jdai_to_bjdata(v: *const jdai_value, n: *mut usize) -> *mut u8 {
    let r = guard(None, || match borrow(v) {
        Some(v) => {
            let so = SaveOptions {
                format: Format::Bjdata,
                ..Default::default()
            };
            // lists stay lists, as the JData class's to_bjdata does
            let mut so = so;
            so.binary.typed_list_min = 0;
            api::save_bytes(v, &so).map(Some)
        }
        None => Err(Error::bad("no value")),
    });
    match r {
        Some(b) => copy_out(&b, n),
        None => ptr::null_mut(),
    }
}

/// Read BJData bytes; lists stay lists.
#[no_mangle]
pub unsafe extern "C" fn jdai_from_bjdata(data: *const u8, n: usize) -> *mut jdai_value {
    if data.is_null() && n != 0 {
        set_error("jdai_from_bjdata: a null buffer");
        return ptr::null_mut();
    }
    let bytes: &[u8] = if n == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, n)
    };
    let o = LoadOptions {
        format: Format::Bjdata,
        ..Default::default()
    };
    guard(ptr::null_mut(), || api::load_bytes(bytes, &o).map(own))
}

// ----------------------------------------------------------------------
// Codecs
// ----------------------------------------------------------------------

/// Compress with a zmat method; the result is a new buffer ([`jdai_free_buffer`]);
/// 0 on success.
#[no_mangle]
pub unsafe extern "C" fn jdai_compress(
    method: *const c_char,
    data: *const u8,
    n: usize,
    level: c_int,
    out: *mut *mut u8,
    outn: *mut usize,
) -> c_int {
    let m = c_str(method);
    let bytes: &[u8] = if data.is_null() || n == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, n)
    };
    let o = zmat::Options::default();
    guard(-1, || {
        let b = zmat::compress(&m, bytes, level, &o)?;
        let p = copy_out(&b, outn);
        if !out.is_null() {
            *out = p;
        }
        if p.is_null() {
            Err(Error::bad("jdai: out of memory"))
        } else {
            Ok(0)
        }
    })
}

/// Decompress with a zmat method; the result is a new buffer ([`jdai_free_buffer`]);
/// 0 on success.
#[no_mangle]
pub unsafe extern "C" fn jdai_decompress(
    method: *const c_char,
    data: *const u8,
    n: usize,
    out: *mut *mut u8,
    outn: *mut usize,
) -> c_int {
    let m = c_str(method);
    let bytes: &[u8] = if data.is_null() || n == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, n)
    };
    let o = zmat::Options::default();
    guard(-1, || {
        let b = zmat::decompress(&m, bytes, &o)?;
        let p = copy_out(&b, outn);
        if !out.is_null() {
            *out = p;
        }
        if p.is_null() {
            Err(Error::bad("jdai: out of memory"))
        } else {
            Ok(0)
        }
    })
}

// ----------------------------------------------------------------------
// Sparse arrays
// ----------------------------------------------------------------------

/// A sparse array (as decoded): its size, nonzero count and complexity; 0 when `v` is
/// not one (and with [`jdai_last_error`] when the call fails).
#[no_mangle]
pub unsafe extern "C" fn jdai_sparse_info(
    v: *const jdai_value,
    rows: *mut u64,
    cols: *mut u64,
    nnz: *mut u64,
    complex: *mut c_int,
) -> c_int {
    guard(0, || match borrow(v) {
        Some(v) => match jdai::jdata::sparse_view(v)? {
            Some(s) => {
                if !rows.is_null() {
                    *rows = s.rows;
                }
                if !cols.is_null() {
                    *cols = s.cols;
                }
                if !nnz.is_null() {
                    *nnz = s.i.len() as u64;
                }
                if !complex.is_null() {
                    *complex = c_int::from(s.complex);
                }
                Ok(1)
            }
            None => Ok(0), // not a sparse array
        },
        None => Err(Error::bad("no value")),
    })
}

/// A sparse array's nonzeros: 0-based indices and values (`im` may be null for a real
/// array); 0 on success.
#[no_mangle]
pub unsafe extern "C" fn jdai_sparse_get(
    v: *const jdai_value,
    i: *mut u64,
    j: *mut u64,
    re: *mut f64,
    im: *mut f64,
) -> c_int {
    guard(-1, || match borrow(v) {
        Some(v) => match jdai::jdata::sparse_view(v)? {
            Some(s) => {
                let n = s.i.len();
                if n > 0 {
                    if !i.is_null() {
                        ptr::copy_nonoverlapping(s.i.as_ptr(), i, n);
                    }
                    if !j.is_null() {
                        ptr::copy_nonoverlapping(s.j.as_ptr(), j, n);
                    }
                    if !re.is_null() {
                        ptr::copy_nonoverlapping(s.re.as_ptr(), re, n);
                    }
                    if !im.is_null() && !s.im.is_empty() {
                        ptr::copy_nonoverlapping(s.im.as_ptr(), im, n);
                    }
                }
                Ok(0)
            }
            None => Err(Error::bad("not a sparse array")),
        },
        None => Err(Error::bad("no value")),
    })
}

// ----------------------------------------------------------------------
// Extensions
// ----------------------------------------------------------------------

/// A BJData extension's type id; 0 when `v` is not an extension (with
/// [`jdai_last_error`] when the call fails).
#[no_mangle]
pub extern "C" fn jdai_ext_type(v: *const jdai_value) -> u64 {
    guard(0, || match borrow(v).and_then(|v| v.as_extension().ok()) {
        Some(e) => Ok(e.type_id),
        None => Err(Error::bad("jdai_ext_type: not an extension")),
    })
}

/// A BJData extension's payload bytes (borrowed: valid until the value is freed
/// or changed); the size in `*n` when not null.
#[no_mangle]
pub extern "C" fn jdai_ext_data(v: *const jdai_value, n: *mut usize) -> *const u8 {
    guard(ptr::null(), || {
        match borrow(v).and_then(|v| v.as_extension().ok()) {
            Some(e) => {
                if !n.is_null() {
                    unsafe { *n = e.bytes.len() };
                }
                Ok(e.bytes.as_ptr())
            }
            None => Err(Error::bad("jdai_ext_data: not an extension")),
        }
    })
}

/// A member by key; borrowed; `NULL` (with [`jdai_last_error`]) when there is none.
#[no_mangle]
pub extern "C" fn jdai_object_find(v: *const jdai_value, key: *const c_char) -> *const jdai_value {
    let k = unsafe { c_str(key) };
    guard(ptr::null(), || match borrow(v) {
        Some(v) => match v.get(&k) {
            Some(x) => Ok(x as *const Value as *const jdai_value),
            None => Err(Error::bad("no such member")),
        },
        None => Err(Error::bad("no value")),
    })
}

// ----------------------------------------------------------------------
// JData: the C interface as one struct (jdai.h's jdai_api), so calls read like
// the other languages' (JData.load(path), JData.get(v, "$.a.b"), ...). The field
// order and signatures match the header exactly; `repr(C)` keeps the layout.
// ----------------------------------------------------------------------

/// A dtype that is an N-D array's element type, or a number's.
extern "C" fn value_dtype(v: *const jdai_value) -> c_int {
    if jdai_kind_of(v) == 6 {
        jdai_nd_dtype(v)
    } else {
        jdai_number_dtype(v)
    }
}

/// The C interface as one constant struct. Members are only ever added at the end, so
/// a program built with an older `jdai.h` keeps working.
#[repr(C)]
pub struct jdai_api {
    pub version: Option<unsafe extern "C" fn() -> *const c_char>,
    pub error: Option<unsafe extern "C" fn() -> *const c_char>,
    pub load: Option<unsafe extern "C" fn(*const c_char) -> *mut jdai_value>,
    pub save: Option<unsafe extern "C" fn(*const c_char, *const jdai_value) -> c_int>,
    pub save_with: Option<
        unsafe extern "C" fn(*const c_char, *const jdai_value, *const jdai_save_options) -> c_int,
    >,
    pub options: Option<unsafe extern "C" fn() -> jdai_save_options>,
    pub load_with: Option<unsafe extern "C" fn(*const c_char, c_int, c_int) -> *mut jdai_value>,
    pub parse: Option<unsafe extern "C" fn(*const c_char) -> *mut jdai_value>,
    pub dumps: Option<unsafe extern "C" fn(*const jdai_value, c_int) -> *mut c_char>,
    pub to_bjdata: Option<unsafe extern "C" fn(*const jdai_value, *mut usize) -> *mut u8>,
    pub from_bjdata: Option<unsafe extern "C" fn(*const u8, usize) -> *mut jdai_value>,
    pub load_buffer:
        Option<unsafe extern "C" fn(*const u8, usize, c_int, c_int) -> *mut jdai_value>,
    pub save_buffer: Option<
        unsafe extern "C" fn(*const jdai_value, *const jdai_save_options, *mut usize) -> *mut u8,
    >,
    pub release_buffer: Option<unsafe extern "C" fn(*mut u8)>,
    pub release: Option<unsafe extern "C" fn(*mut jdai_value)>,
    pub copy: Option<unsafe extern "C" fn(*const jdai_value) -> *mut jdai_value>,
    pub equal: Option<unsafe extern "C" fn(*const jdai_value, *const jdai_value) -> c_int>,
    pub kind: Option<unsafe extern "C" fn(*const jdai_value) -> c_int>,
    pub size: Option<unsafe extern "C" fn(*const jdai_value) -> usize>,
    pub get: Option<unsafe extern "C" fn(*const jdai_value, *const c_char) -> *const jdai_value>,
    pub item: Option<unsafe extern "C" fn(*const jdai_value, usize) -> *const jdai_value>,
    pub key: Option<unsafe extern "C" fn(*const jdai_value, usize, *mut usize) -> *const c_char>,
    pub value: Option<unsafe extern "C" fn(*const jdai_value, usize) -> *const jdai_value>,
    pub as_number: Option<unsafe extern "C" fn(*const jdai_value) -> f64>,
    pub as_int64: Option<unsafe extern "C" fn(*const jdai_value) -> i64>,
    pub as_uint64: Option<unsafe extern "C" fn(*const jdai_value) -> u64>,
    pub as_bool: Option<unsafe extern "C" fn(*const jdai_value) -> c_int>,
    pub as_string: Option<unsafe extern "C" fn(*const jdai_value, *mut usize) -> *const c_char>,
    pub dtype: Option<unsafe extern "C" fn(*const jdai_value) -> c_int>,
    pub ndim: Option<unsafe extern "C" fn(*const jdai_value) -> usize>,
    pub dims: Option<unsafe extern "C" fn(*const jdai_value, *mut u64)>,
    pub order: Option<unsafe extern "C" fn(*const jdai_value) -> c_int>,
    pub data: Option<unsafe extern "C" fn(*const jdai_value, *mut usize) -> *const u8>,
    pub null: Option<unsafe extern "C" fn() -> *mut jdai_value>,
    pub boolean: Option<unsafe extern "C" fn(c_int) -> *mut jdai_value>,
    pub number: Option<unsafe extern "C" fn(f64) -> *mut jdai_value>,
    pub integer: Option<unsafe extern "C" fn(i64) -> *mut jdai_value>,
    pub unsigned_integer: Option<unsafe extern "C" fn(u64) -> *mut jdai_value>,
    pub typed_number: Option<unsafe extern "C" fn(c_int, f64) -> *mut jdai_value>,
    pub string: Option<unsafe extern "C" fn(*const c_char) -> *mut jdai_value>,
    pub object: Option<unsafe extern "C" fn() -> *mut jdai_value>,
    pub array: Option<unsafe extern "C" fn() -> *mut jdai_value>,
    pub vector: Option<unsafe extern "C" fn(c_int, usize, *const u8) -> *mut jdai_value>,
    pub matrix: Option<unsafe extern "C" fn(c_int, usize, usize, *const u8) -> *mut jdai_value>,
    pub ndarray: Option<
        unsafe extern "C" fn(c_int, usize, *const u64, c_int, c_int, *const u8) -> *mut jdai_value,
    >,
    pub set: Option<unsafe extern "C" fn(*mut jdai_value, *const c_char, *mut jdai_value) -> c_int>,
    pub append: Option<unsafe extern "C" fn(*mut jdai_value, *mut jdai_value) -> c_int>,
    pub mutable_data: Option<unsafe extern "C" fn(*mut jdai_value) -> *mut u8>,
    pub compress: Option<
        unsafe extern "C" fn(
            *const c_char,
            *const u8,
            usize,
            c_int,
            *mut *mut u8,
            *mut usize,
        ) -> c_int,
    >,
    pub decompress: Option<
        unsafe extern "C" fn(*const c_char, *const u8, usize, *mut *mut u8, *mut usize) -> c_int,
    >,
}

/// `JData.load(path)`, `JData.get(v, "key")`, ... (C only; in C++ `jdai` is a
/// namespace). A constant, so it lives for the life of the process.
#[no_mangle]
pub static JData: jdai_api = jdai_api {
    version: Some(jdai_version),
    error: Some(jdai_last_error),
    load: Some(jdai_load),
    save: Some(jdai_save),
    save_with: Some(jdai_save_with),
    options: Some(jdai_save_options_default),
    load_with: Some(jdai_load_file),
    parse: Some(jdai_parse),
    dumps: Some(jdai_dumps),
    to_bjdata: Some(jdai_to_bjdata),
    from_bjdata: Some(jdai_from_bjdata),
    load_buffer: Some(jdai_load_buffer),
    save_buffer: Some(jdai_save_buffer),
    release_buffer: Some(jdai_free_buffer),
    release: Some(jdai_free),
    copy: Some(jdai_copy),
    equal: Some(jdai_equal),
    kind: Some(jdai_kind_of),
    size: Some(jdai_size),
    get: Some(jdai_get),
    item: Some(jdai_array_get),
    key: Some(jdai_object_key),
    value: Some(jdai_object_value),
    as_number: Some(jdai_get_double),
    as_int64: Some(jdai_get_int64),
    as_uint64: Some(jdai_get_uint64),
    as_bool: Some(jdai_get_bool),
    as_string: Some(jdai_get_string),
    dtype: Some(value_dtype),
    ndim: Some(jdai_nd_ndim),
    dims: Some(jdai_nd_dims),
    order: Some(jdai_nd_order),
    data: Some(jdai_nd_data),
    null: Some(jdai_new_null),
    boolean: Some(jdai_new_bool),
    number: Some(jdai_new_double),
    integer: Some(jdai_new_int64),
    unsigned_integer: Some(jdai_new_uint64),
    typed_number: Some(jdai_new_number),
    string: Some(jdai_new_text),
    object: Some(jdai_new_object),
    array: Some(jdai_new_array),
    vector: Some(jdai_new_vector),
    matrix: Some(jdai_new_matrix),
    ndarray: Some(jdai_new_ndarray),
    set: Some(jdai_object_set),
    append: Some(jdai_array_append),
    mutable_data: Some(jdai_nd_mutable_data),
    compress: Some(jdai_compress),
    decompress: Some(jdai_decompress),
};

#[cfg(test)]
mod tests {
    use super::*;

    fn last() -> String {
        unsafe { CStr::from_ptr(jdai_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    /// A path in the temporary folder, unique to this process and test.
    fn temp_path(name: &str) -> std::ffi::CString {
        let p = std::env::temp_dir().join(format!("jdai_ffi_{}_{name}", std::process::id()));
        std::ffi::CString::new(p.to_string_lossy().into_owned()).unwrap()
    }

    /// The text of a value, as `jdai_dumps` writes it compactly.
    unsafe fn text(v: *const jdai_value) -> String {
        let t = jdai_dumps(v, -1);
        assert!(!t.is_null(), "{}", last());
        let s = CStr::from_ptr(t).to_string_lossy().into_owned();
        jdai_free_buffer(t as *mut u8);
        s
    }

    /// Files and buffers through every save option the C struct carries, the
    /// one-call wrappers (`jdai_load`, `jdai_save`, `jdai_save_with`) and the
    /// lookups, each read back to the value it saved.
    #[test]
    fn files_and_buffers_round_trip_through_the_save_options() {
        unsafe {
            let doc = c"{\"name\":\"jdai\",\"rows\":[{\"a\":1,\"b\":2.5},{\"a\":2,\"b\":3.5}],\"big\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39]}";
            let v = jdai_parse(doc.as_ptr());
            assert!(!v.is_null(), "{}", last());
            let want = text(v);
            assert_eq!(jdai_size(v), 3);

            // members by key
            let name = jdai_object_find(v, c"name".as_ptr());
            assert!(!name.is_null());
            assert!(jdai_object_find(v, c"nothere".as_ptr()).is_null());
            assert!(last().contains("no such member"));
            assert!(jdai_object_find(ptr::null(), c"name".as_ptr()).is_null());

            // the defaults, both ways, agree
            let mut o: jdai_save_options = std::mem::zeroed();
            jdai_save_options_init(&mut o);
            jdai_save_options_init(ptr::null_mut());
            let d = jdai_save_options_default();
            assert_eq!(
                (o.encode, o.compress_min, o.soa),
                (d.encode, d.compress_min, d.soa)
            );

            // every option, to a file per format, and back
            let methods = [c"zlib", c"zstd", c"lz4", c"xz"];
            for (i, file) in ["a.jdb", "b.json", "c.bjd", "d.msgpack"].iter().enumerate() {
                let mut o = jdai_save_options_default();
                o.compression = methods[i].as_ptr();
                o.compress_min = 4;
                o.level = i as c_int;
                o.shuffle = if i % 2 == 0 { -1 } else { 0 };
                o.compact = (i % 2) as c_int;
                o.soa = i as c_int % 3;
                o.indent = i as c_int - 2;
                o.align = if i == 2 { 8 } else { 0 };
                o.float_digits = if i == 1 { 10 } else { 0 };
                let path = temp_path(file);
                assert_eq!(
                    jdai_save_file(path.as_ptr(), v, &o),
                    0,
                    "{file}: {}",
                    last()
                );
                let back = jdai_load_file(path.as_ptr(), 0, 0);
                assert!(!back.is_null(), "{file}: {}", last());
                // a JSON file reads whole numbers as doubles (1.0), jdai_parse as integers
                assert_eq!(text(back).replace(".0", ""), want, "{file}");
                jdai_free(back);

                let mut n = 0usize;
                let buf = jdai_save_buffer(v, &o, &mut n);
                assert!(!buf.is_null() && n > 0, "{file}: {}", last());
                jdai_free_buffer(buf);
                let _ = std::fs::remove_file(path.to_str().unwrap());
            }

            // the one-call wrappers
            let path = temp_path("e.jdb");
            assert_eq!(jdai_save(path.as_ptr(), v), 0, "{}", last());
            let back = jdai_load(path.as_ptr());
            assert_eq!(text(back), want);
            jdai_free(back);
            assert_eq!(
                jdai_save_with(path.as_ptr(), v, ptr::null()),
                0,
                "{}",
                last()
            );
            let back = jdai_load(path.as_ptr());
            assert_eq!(text(back), want);
            jdai_free(back);
            let _ = std::fs::remove_file(path.to_str().unwrap());

            // failures: no value, a folder that is not there, a file that is not there
            assert_eq!(jdai_save_file(path.as_ptr(), ptr::null(), ptr::null()), -1);
            assert!(last().contains("no value"));
            let nowhere = c"/nonexistent-folder-for-jdai/x.jdb";
            assert_eq!(jdai_save(nowhere.as_ptr(), v), -1);
            assert!(jdai_load(nowhere.as_ptr()).is_null());
            assert!(jdai_load_file(nowhere.as_ptr(), 0, 0).is_null());
            assert!(!last().is_empty());
            assert!(jdai_dumps(ptr::null(), 0).is_null());

            // pretty JSON, and BJData bytes both ways
            let pretty = jdai_dumps(v, 2);
            assert!(CStr::from_ptr(pretty).to_bytes().contains(&b'\n'));
            jdai_free_buffer(pretty as *mut u8);
            let mut n = 0usize;
            let bj = jdai_to_bjdata(v, &mut n);
            assert!(!bj.is_null() && n > 0);
            let back = jdai_from_bjdata(bj, n);
            assert_eq!(text(back), want);
            jdai_free(back);
            jdai_free_buffer(bj);
            assert!(jdai_from_bjdata(c"not bjdata".as_ptr() as *const u8, 3).is_null());

            jdai_free(v);
        }
    }

    /// The zmat codecs through `jdai_compress`/`jdai_decompress`, and their errors.
    #[test]
    fn the_codecs_round_trip_and_report_errors() {
        let data = b"jdai jdai jdai jdai jdai jdai jdai jdai jdai jdai".repeat(20);
        unsafe {
            for m in [
                c"zlib", c"gzip", c"lz4", c"zstd", c"lzma", c"lzip", c"xz", c"base64",
            ] {
                let (mut z, mut zn) = (ptr::null_mut(), 0usize);
                let r = jdai_compress(m.as_ptr(), data.as_ptr(), data.len(), 0, &mut z, &mut zn);
                assert_eq!(r, 0, "{m:?}: {}", last());
                let (mut d, mut dn) = (ptr::null_mut(), 0usize);
                assert_eq!(
                    jdai_decompress(m.as_ptr(), z, zn, &mut d, &mut dn),
                    0,
                    "{m:?}"
                );
                assert_eq!(slice::from_raw_parts(d, dn), &data[..], "{m:?}");
                jdai_free_buffer(z);
                jdai_free_buffer(d);
            }
            let (mut z, mut zn) = (ptr::null_mut(), 0usize);
            assert_eq!(
                jdai_compress(c"nosuch".as_ptr(), data.as_ptr(), 4, 0, &mut z, &mut zn),
                -1
            );
            assert_eq!(
                jdai_decompress(c"zlib".as_ptr(), data.as_ptr(), 8, &mut z, &mut zn),
                -1
            );
            assert!(!last().is_empty());
        }
    }

    /// Null values, values of the wrong kind and out-of-range indices are error
    /// returns with a message, from every accessor.
    #[test]
    fn null_and_wrong_kind_arguments_are_errors() {
        let null: *const jdai_value = ptr::null();
        let mut n = 0usize;
        unsafe {
            assert_eq!(jdai_kind_of(null), -1);
            assert_eq!(jdai_size(null), 0);
            assert_eq!(jdai_get_bool(null), 0);
            assert_eq!(jdai_get_double(null), 0.0);
            assert_eq!(jdai_get_int64(null), 0);
            assert_eq!(jdai_get_uint64(null), 0);
            assert_eq!(jdai_number_dtype(null), -1);
            assert!(jdai_get_string(null, &mut n).is_null());
            assert!(jdai_array_get(null, 0).is_null());
            assert!(jdai_object_key(null, 0, &mut n).is_null());
            assert!(jdai_object_value(null, 0).is_null());
            assert!(jdai_copy(null).is_null());
            assert_eq!(jdai_equal(null, null), 0);
            assert_eq!(jdai_nd_dtype(null), -1);
            assert_eq!(jdai_nd_ndim(null), 0);
            assert_eq!(jdai_nd_order(null), -1);
            assert_eq!(jdai_nd_is_complex(null), 0);
            assert!(jdai_nd_data(null, &mut n).is_null());
            assert!(jdai_nd_mutable_data(ptr::null_mut()).is_null());
            assert_eq!(jdai_ext_type(null), 0);
            assert!(jdai_ext_data(null, &mut n).is_null());
            assert!(jdai_load_buffer(ptr::null(), 5, 0, 0).is_null());
            assert!(last().contains("null buffer"));
            assert!(jdai_from_bjdata(ptr::null(), 3).is_null());
            assert!(jdai_save_buffer(null, ptr::null(), &mut n).is_null());
            assert!(jdai_to_bjdata(null, &mut n).is_null());

            // a string where a number, an array, an object or an N-D array is asked for
            let s = jdai_new_text(c"text".as_ptr());
            assert_eq!(jdai_get_double(s), 0.0);
            assert!(last().contains("not a number"));
            assert_eq!(jdai_get_int64(s), 0);
            assert_eq!(jdai_get_uint64(s), 0);
            assert_eq!(jdai_number_dtype(s), -1);
            assert!(jdai_array_get(s, 0).is_null());
            assert!(jdai_object_key(s, 0, &mut n).is_null());
            assert!(jdai_object_value(s, 0).is_null());
            assert_eq!(jdai_nd_dtype(s), -1);
            let mut dims = [0u64; 4];
            jdai_nd_dims(s, dims.as_mut_ptr());
            jdai_nd_dims(s, ptr::null_mut());
            assert!(last().contains("null dims"));
            assert!(jdai_nd_mutable_data(s).is_null());
            assert_eq!(jdai_ext_type(s), 0);
            assert_eq!(jdai_array_append(s, jdai_new_null()), -1);
            assert_eq!(jdai_object_set(s, c"k".as_ptr(), jdai_new_null()), -1);
            assert_eq!(jdai_kind_of(s), 3); // JDAI_STRING

            // indices past the end; a numeric N-D array's dtype from jdai_number_dtype
            let a = jdai_new_array();
            assert!(jdai_array_get(a, 3).is_null());
            assert!(last().contains("out of range"));
            let o = jdai_new_object();
            assert!(jdai_object_key(o, 3, &mut n).is_null());
            assert!(jdai_object_value(o, 3).is_null());
            let v8: [u8; 3] = [1, 2, 3];
            let nd = jdai_new_vector(0, 3, v8.as_ptr());
            assert_eq!(jdai_number_dtype(nd), 0);
            assert_eq!(jdai_kind_of(jdai_array_get(a, 0)), -1);
            assert!(jdai_new_ndarray(10, 2, ptr::null(), 0, 0, ptr::null()).is_null());
            assert!(last().contains("null dims"));

            // every dtype code and kind code round trips
            for t in 0..14 {
                let one = jdai_new_number(t, 1.0);
                let back = jdai_number_dtype(one);
                assert!(back >= 0, "dtype {t}");
                jdai_free(one);
                let m = jdai_new_matrix(t, 1, 1, [0u8; 16].as_ptr());
                if !m.is_null() {
                    assert_eq!(jdai_nd_dtype(m), t, "matrix dtype {t}");
                    jdai_free(m);
                }
            }
            assert_eq!(jdai_kind_of(jdai_new_null()), 0);
            for p in [s, a, o, nd] {
                jdai_free(p);
            }
        }
    }

    /// A failed save_buffer, dumps or to_bjdata returns NULL, as documented (an
    /// empty result was copied out as a 1-byte buffer).
    #[test]
    fn a_failed_buffer_call_returns_null() {
        let mut n = 7usize;
        unsafe {
            assert!(jdai_save_buffer(ptr::null(), ptr::null(), &mut n).is_null());
            assert!(jdai_to_bjdata(ptr::null(), &mut n).is_null());
            assert!(jdai_dumps(ptr::null(), 0).is_null());
            let v = jdai_new_int64(5);
            let b = jdai_save_buffer(v, ptr::null(), &mut n);
            assert!(!b.is_null() && n > 0);
            jdai_free_buffer(b);
            jdai_free(v);
        }
    }

    /// Sparse arrays through jdai_sparse_info/jdai_sparse_get (real and complex),
    /// and an extension value's type and bytes.
    #[test]
    fn sparse_and_extension_values() {
        unsafe {
            for (text, cpx) in [
                (c"{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\"_ArrayData_\":[[1,2],[1,3],[5,6]]}", 0),
                (c"{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\"_ArrayIsComplex_\":true,\"_ArrayData_\":[[1,2],[1,3],[5,6],[7,8]]}", 1),
            ] {
                let b = text.to_bytes();
                let v = jdai_load_buffer(b.as_ptr(), b.len(), 1, 0);
                assert!(!v.is_null(), "{}", last());
                let (mut r, mut c, mut nnz, mut complex) = (0u64, 0u64, 0u64, -1);
                assert_eq!(jdai_sparse_info(v, &mut r, &mut c, &mut nnz, &mut complex), 1);
                assert!(r == 3 && c == 3 && nnz == 2 && complex == cpx);
                let (mut i, mut j) = ([0u64; 2], [0u64; 2]);
                let (mut re, mut im) = ([0f64; 2], [0f64; 2]);
                assert_eq!(
                    jdai_sparse_get(v, i.as_mut_ptr(), j.as_mut_ptr(), re.as_mut_ptr(), im.as_mut_ptr()),
                    0
                );
                assert!(re[0] == 5.0 && re[1] == 6.0 && (cpx == 0 || im[1] == 8.0));
                jdai_free(v);
            }
            // a value that is not sparse
            let n = jdai_new_int64(1);
            let (mut r, mut c, mut nnz) = (0u64, 0u64, 0u64);
            assert_eq!(
                jdai_sparse_info(n, &mut r, &mut c, &mut nnz, ptr::null_mut()),
                0
            );
            assert_eq!(
                jdai_sparse_get(
                    n,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut()
                ),
                -1
            );
            jdai_free(n);
            // an extension (MessagePack fixext1 of type 5)
            let mp: [u8; 3] = [0xd4, 5, 0x2a];
            let e = jdai_load_buffer(mp.as_ptr(), mp.len(), 4, 0);
            assert!(!e.is_null(), "{}", last());
            assert_eq!(jdai_kind_of(e), 7);
            assert_eq!(jdai_ext_type(e), 5);
            let mut len = 0usize;
            let d = jdai_ext_data(e, &mut len);
            assert!(len == 1 && *d == 0x2a);
            jdai_free(e);
        }
    }

    /// A panic inside a call is an error return with a message, not an abort of
    /// the calling program.
    #[test]
    fn a_panic_is_an_error_not_an_abort() {
        let r = guard(-1, || -> Result<i32, Error> { panic!("a bug") });
        assert_eq!(r, -1);
        let msg = unsafe { CStr::from_ptr(jdai_last_error()) }
            .to_str()
            .unwrap();
        assert!(msg.contains("internal error: a bug"), "{msg}");
        assert_eq!(guard(-1, || Ok(7)), 7);
    }

    /// A string pointer stays valid after later calls, as the C++ one (a pointer
    /// into the value) does: printf("%s %s", as_string(a), as_string(b)) prints
    /// both. Keys too.
    #[test]
    fn string_pointers_outlive_later_calls() {
        let doc = unsafe { jdai_parse(c"{\"name\": \"scan\", \"id\": \"s01\"}".as_ptr()) };
        assert!(!doc.is_null());
        unsafe {
            let a = jdai_get_string(jdai_get(doc, c"name".as_ptr()), ptr::null_mut());
            let b = jdai_get_string(jdai_get(doc, c"id".as_ptr()), ptr::null_mut());
            let k0 = jdai_object_key(doc, 0, ptr::null_mut());
            let k1 = jdai_object_key(doc, 1, ptr::null_mut());
            assert_eq!(CStr::from_ptr(a).to_bytes(), b"scan");
            assert_eq!(CStr::from_ptr(b).to_bytes(), b"s01");
            assert_eq!(CStr::from_ptr(k0).to_bytes(), b"name");
            assert_eq!(CStr::from_ptr(k1).to_bytes(), b"id");
            // asking again gives the same pointer
            let again = jdai_get_string(jdai_get(doc, c"name".as_ptr()), ptr::null_mut());
            assert_eq!(again, a);
        }
        jdai_free(doc);
    }

    /// Strings of released values leave the table: freeing many documents does
    /// not grow it without bound.
    #[test]
    fn released_strings_are_swept() {
        for i in 0..2000 {
            let text = CString::new(format!("{{\"s\": \"value {i}\"}}")).unwrap();
            let doc = unsafe { jdai_parse(text.as_ptr()) };
            unsafe {
                let p = jdai_get_string(jdai_get(doc, c"s".as_ptr()), ptr::null_mut());
                assert_eq!(
                    CStr::from_ptr(p).to_bytes(),
                    format!("value {i}").as_bytes()
                );
            }
            jdai_free(doc);
        }
        let t = C_STRINGS.get().unwrap().lock().unwrap();
        assert!(t.map.len() < 1000, "{} entries left", t.map.len());
    }

    /// A complex array made through the C ABI keeps every element: the bytes
    /// copied are numel x 2 x the element size, not half of them.
    #[test]
    fn a_complex_ndarray_copies_both_halves() {
        let z: Vec<f64> = (0..24).map(|i| i as f64 + 1.0).collect();
        let dims = [3u64, 4];
        let t = (0..32).find(|&t| dtype_from_c(t) == DType::Double).unwrap();
        unsafe {
            let v = jdai_new_ndarray(t, 2, dims.as_ptr(), 1, 1, z.as_ptr() as *const u8);
            assert!(!v.is_null());
            let mut n = 0usize;
            let p = jdai_nd_data(v, &mut n);
            assert_eq!(n, 24 * 8);
            let back = slice::from_raw_parts(p as *const f64, 24);
            assert_eq!(back, &z[..]);
            jdai_free(v);
        }
    }
}
