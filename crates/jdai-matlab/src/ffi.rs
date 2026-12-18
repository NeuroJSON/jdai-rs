// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The C ABI the MATLAB/Octave shim (`shim/jdai_mex.c`) calls — the crate's only
//! `unsafe` module.
//!
//! Every entry point returns `0` on success and a non-zero status on failure, and
//! on failure writes the error id and message into the caller's buffers (NUL
//! terminated, truncated to fit); the shim raises those with `mexErrMsgIdAndTxt`
//! after the call returns. Rust never calls into the MEX API itself. Each body runs
//! inside [`catch_unwind`], so a panic becomes an error here rather than unwinding
//! into C (which is undefined); the message names the panic.
//!
//! The result of a call (a version string, a thread count, later a decoded value)
//! comes back through its own out parameter; the error buffers are only written on
//! failure.

use std::ffi::{c_char, c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Write `s` into a caller buffer as a NUL-terminated C string, truncated to
/// `len - 1` bytes when it does not fit. `len` is the buffer's capacity in bytes
/// (always expected to leave room for the NUL). Returns the bytes written without
/// the NUL.
fn write_cstr(s: &str, out: *mut c_char, len: c_int) -> usize {
    if out.is_null() || len <= 0 {
        return 0;
    }
    let cap = len as usize;
    let bytes = s.as_bytes();
    let n = bytes.len().min(cap - 1);
    // SAFETY: `out` points to `cap` writable bytes for the caller (the shim passes
    // a buffer of that size); writing `n < cap` bytes plus a NUL stays in bounds.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr() as *const c_char, out, n);
        *out.add(n) = 0;
    }
    n
}

/// An error the Rust side returns to the shim instead of panicking: the id jsonlab's
/// caller sees (`jdai:unsupported` so the `.m` code takes the input over, `jdai:error`
/// for a genuine failure) and the message. The expected fallbacks are all of these --
/// a panic is reserved for a real bug, which [`guarded`] still turns into `jdai:panic`
/// rather than letting it unwind into C.
pub(crate) struct JdError {
    id: &'static str,
    msg: String,
}

impl JdError {
    /// A value or option the gateway leaves to jsonlab's `.m` code, with the
    /// gateway's message: "jdai: {what} are handled by the .m implementation".
    pub fn unsupported(msg: impl Into<String>) -> JdError {
        JdError {
            id: "jdai:unsupported",
            msg: format!("jdai: {} are handled by the .m implementation", msg.into()),
        }
    }

    /// A failure with no `.m` fallback (malformed input, a bad allocation), with
    /// the gateway's message: "jdai: {what}".
    pub fn error(msg: impl Into<String>) -> JdError {
        JdError {
            id: "jdai:error",
            msg: format!("jdai: {}", msg.into()),
        }
    }
}

/// Run `f`, writing the error id and message it returns (`Err`) into the caller's
/// buffers. `f` returns `0` on success; the buffers then hold what the shim raises.
/// [`catch_unwind`] stays as the last resort so a panic never unwinds into C (which
/// is undefined) -- it raises `jdai:panic`, and the default panic hook has already
/// named the bug on the console, which is exactly what should happen for one.
fn guarded<F>(
    f: F,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int
where
    F: FnOnce() -> std::result::Result<c_int, JdError>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(status)) => status,
        Ok(Err(e)) => {
            write_cstr(e.id, err_id, err_idlen);
            write_cstr(&e.msg, err_msg, err_msglen);
            -1
        }
        Err(p) => {
            let msg = if let Some(s) = p.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = p.downcast_ref::<String>() {
                s.clone()
            } else {
                "a panic inside jdai".to_string()
            };
            write_cstr("jdai:panic", err_id, err_idlen);
            write_cstr(&msg, err_msg, err_msglen);
            -1
        }
    }
}

/// Whether the MEX runs in Octave (chars are bytes there; MATLAB's are UTF-16 code
/// units, so text is decoded from UTF-8 for it), set by the shim on every call.
static HOST_OCTAVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The shim's `is_octave()`, at the start of every call of the MEX.
#[no_mangle]
pub extern "C" fn jdai_mex_set_host(octave: c_int) {
    HOST_OCTAVE.store(octave != 0, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the MEX runs in Octave (see [`jdai_mex_set_host`]).
pub(crate) fn host_octave() -> bool {
    HOST_OCTAVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Free memory one of the save/zip entry points allocated and handed back through
/// `out`. The shim calls this instead of `free()`, so the allocator that produced
/// the block (Rust's global allocator, not necessarily the C library's) is the one
/// that reclaims it. `len` is the length the entry point wrote to `out_len`; it
/// rebuilds the allocation's layout (`len` bytes, align 1, and never zero-sized).
///
/// # Safety
/// `p` is null, or a block exactly as [`jdai_mex_save`], [`jdai_mex_save_json`] or
/// [`jdai_mex_zip`] allocated it with the matching `len`, freed at most once.
#[no_mangle]
pub unsafe extern "C" fn jdai_mex_free(p: *mut u8, len: i64) {
    if p.is_null() {
        return;
    }
    let layout = match std::alloc::Layout::from_size_align(len.max(1) as usize, 1) {
        Ok(l) => l,
        Err(_) => return,
    };
    // SAFETY: `p` is a block one of those entry points allocated with this layout.
    unsafe { std::alloc::dealloc(p, layout) };
}

/// jdai's version string, into `out` (`outlen` bytes). `0` on success.
///
/// # Safety
/// `out`, `err_id` and `err_msg` are each either null or a pointer to a writable
/// buffer of `outlen` / `err_idlen` / `err_msglen` bytes; the strings written fit
/// those buffers (NUL terminated, truncated).
#[no_mangle]
pub unsafe extern "C" fn jdai_mex_version(
    out: *mut c_char,
    outlen: c_int,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int {
    guarded(
        || {
            write_cstr(jdai::api::version(), out, outlen);
            Ok(0)
        },
        err_id,
        err_idlen,
        err_msg,
        err_msglen,
    )
}

/// The number of threads jdai's parallel work uses, into `out`. `0` on success.
///
/// # Safety
/// As [`jdai_mex_version`].
#[no_mangle]
pub unsafe extern "C" fn jdai_mex_threads(
    out: *mut c_int,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int {
    guarded(
        || {
            let n = jdai_codecs::parallel::threads();
            if !out.is_null() {
                // SAFETY: `out` is a writable `int` per the contract above.
                unsafe { *out = n as c_int };
            }
            Ok(0)
        },
        err_id,
        err_idlen,
        err_msg,
        err_msglen,
    )
}

/// Set the number of threads jdai's parallel work uses (`0`: the default, at most
/// 8). `0` on success.
///
/// # Safety
/// `err_id` and `err_msg` are each either null or a writable buffer of
/// `err_idlen` / `err_msglen` bytes.
#[no_mangle]
pub unsafe extern "C" fn jdai_mex_set_threads(
    n: c_int,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int {
    guarded(
        || {
            jdai_codecs::parallel::set_threads(n);
            Ok(0)
        },
        err_id,
        err_idlen,
        err_msg,
        err_msglen,
    )
}

// ----------------------------------------------------------------------
// loadbj / loadubjson
// ----------------------------------------------------------------------

use std::cell::RefCell;

/// The node tree a `jdai_mex_load` produced and the `needdecode` flag, kept on this
/// thread so the tree outlives the call: the shim materialises it into mxArrays before
/// it makes another jdai call, and the next load replaces it.
struct LoadOut {
    arena: crate::node::Arena,
    needdecode: bool,
    /// the JSON-Mmap table's root node index, or -1 when no table was asked for
    mmap: i64,
}

thread_local! {
    static OUT: RefCell<Option<Box<LoadOut>>> = const { RefCell::new(None) };
}

/// The node tree for the shim to materialise — mirrors `jd_result` in `jdai_node.h`.
/// The pointers are into this thread's [`OUT`] and stay valid until the next load;
/// `root` is the index of the tree's root node (the conversion pushes children before
/// their parents, so it is not 0).
#[repr(C)]
pub struct JdResult {
    pub nodes: *const crate::node::Node,
    pub n_nodes: i64,
    pub root: i64,
    pub bytes: *const u8,
    pub n_bytes: i64,
    pub needdecode: i32,
    /// the JSON-Mmap table's root node index, or -1 when no table was asked for
    /// (MmapOnly or a third output)
    pub mmap: i64,
}

/// Decode BJData (`ubjson` 0) or UBJSON (`ubjson` 1) from `input` into the node tree
/// the shim materialises, mirroring the gateway's `load_binary`. `jdata_decode` decodes
/// the annotated arrays natively (the gateway's JDataDecode option, on by default);
/// `simplify` is the SimplifyCell option (on by default). `0` on success; on failure
/// the error id and message go into the caller's buffers.
///
/// # Safety
/// `input` is readable for `input_len` bytes (or null when `input_len` is 0); `res` is
/// a writable [`JdResult`]; `err_id` and `err_msg` are each either null or a writable
/// buffer of `err_idlen` / `err_msglen` bytes.
#[no_mangle]
pub unsafe extern "C" fn jdai_mex_load(
    input: *const u8,
    input_len: i64,
    ubjson: c_int,
    jdata_decode: c_int,
    simplify: c_int,
    wantmap: c_int,
    mmaponly: c_int,
    octave: c_int,
    res: *mut JdResult,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int {
    // SAFETY: the caller guarantees `input` is readable for `input_len` bytes.
    let bytes: &[u8] = if input.is_null() || input_len <= 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(input, input_len as usize) }
    };

    guarded(
        || {
            let ro = jdai::bjdata::ReadOptions {
                ubjson: ubjson != 0,
                soa_columns: true,
                soa_marker: true,
                ..Default::default()
            };
            let wantmap = wantmap != 0;
            let mmaponly = mmaponly != 0;
            let mut table = jdai::mmap::MmapTable::default();
            let v = if wantmap {
                jdai::bjdata::parse_scanned(bytes, &ro, &mut table)
                    .map_err(|e| JdError::error(e.to_string()))?
            } else {
                jdai::bjdata::parse(bytes, &ro).map_err(|e| JdError::error(e.to_string()))?
            };

            let mut arena = crate::node::Arena::new();
            let m = crate::jsonconv::Mode::new(simplify != 0, simplify != 0, 1, octave != 0);
            let mut mmap = -1i64;

            if wantmap {
                // loadbj lists the roots that are containers, with their subtrees
                let es = crate::mmap::bj_entries(&table, bytes);
                mmap = crate::mmap::table_node(&es, &mut arena, &m) as i64;
            }

            let mut needdecode = false;
            let root;

            if mmaponly {
                // MmapOnly: the table alone — the gateway returns before converting
                root = mmap.max(0) as i32;
            } else {
                // the annotated arrays decoded natively before the tree is built, as
                // the gateway decodes them (column-major); a refused annotation keeps
                // its place and sets needdecode
                let (v, nd, decoded) = crate::jdata::decode_tree(&v, jdata_decode != 0)
                    .map_err(JdError::unsupported)?;
                needdecode = nd;
                let mut ctx = crate::convert::Ctx::new(simplify != 0);
                let mut pos = crate::convert::Pos::new(Vec::new(), &decoded);
                root = crate::convert::convert(&v, &mut arena, &mut ctx, &mut pos);
                if let Some(msg) = ctx.unsupported {
                    return Err(JdError::unsupported(msg));
                }
                needdecode |= ctx.needdecode;
            }

            OUT.with(|o| {
                *o.borrow_mut() = Some(Box::new(LoadOut {
                    arena,
                    needdecode,
                    mmap,
                }));
            });

            if res.is_null() {
                return Ok(0);
            }
            // SAFETY: `res` is a writable JdResult per the contract; the pointers come
            // from this thread's OUT, which keeps the arena alive until the next load.
            let r = unsafe { &mut *res };
            OUT.with(|o| {
                let b = o.borrow();
                let out = b.as_ref().unwrap();
                r.nodes = out.arena.nodes.as_ptr();
                r.n_nodes = out.arena.nodes.len() as i64;
                r.root = root as i64;
                r.bytes = out.arena.bytes.as_ptr();
                r.n_bytes = out.arena.bytes.len() as i64;
                r.needdecode = out.needdecode as i32;
                r.mmap = out.mmap;
            });
            Ok(0)
        },
        err_id,
        err_idlen,
        err_msg,
        err_msglen,
    )
}

// ----------------------------------------------------------------------
// loadjson
// ----------------------------------------------------------------------

/// Decode JSON text from `input` into the node tree the shim materialises, mirroring
/// the gateway's `load_json`: the outer level is one or more objects or arrays (a scalar
/// root is refused, as the gateway refuses it), each document's JData arrays decoded
/// natively, and the documents converted in json mode. `0` on success; on failure the
/// error id and message go into the caller's buffers.
///
/// # Safety
/// As [`jdai_mex_load`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn jdai_mex_load_json(
    input: *const u8,
    input_len: i64,
    jdata_decode: c_int,
    simplify: c_int,
    simplify_array: c_int,
    fastarray: c_int,
    octave: c_int,
    data_replace: c_int,
    wantmap: c_int,
    mmaponly: c_int,
    res: *mut JdResult,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int {
    // SAFETY: the caller guarantees `input` is readable for `input_len` bytes.
    let bytes: &[u8] = if input.is_null() || input_len <= 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(input, input_len as usize) }
    };

    guarded(
        || {
            let jo = jdai::json::JsonReadOptions {
                big_integers: true, // loadjson keeps integers above 2^53 as uint64/int64
                allow_nan: false,
                ..Default::default()
            };
            let wantmap = wantmap != 0;
            let mmaponly = mmaponly != 0;
            let mut table = jdai::mmap::MmapTable::default();

            // the documents: RFC 8259 lets any JSON value stand at the root, and
            // loadjson.m reads a scalar root as the value it is, so a number, string,
            // true/false or null root is read as it is (the gateway refused these;
            // loadjson.m does not). With a table wanted the scan records the locators
            // as it parses
            let mut docs: Vec<jdai::value::Value> = Vec::new();

            if wantmap {
                let v = jdai::json::parse_bytes_scanned(bytes, &jo, &mut table)
                    .map_err(|e| JdError::error(e.to_string()))?;

                // the roots the scan recorded, counted to tell one document from several.
                // A root: a path with no member/item step (the gateway's find_first_of)
                let mut nroots = 0usize;

                for e in &table.entries {
                    if e.path.as_bytes().iter().any(|&c| c == b'.' || c == b'[') {
                        continue;
                    }
                    nroots += 1;
                }

                // several documents come back as one list; one document is itself
                docs = if nroots > 1 {
                    match v {
                        jdai::value::Value::Array(items) => items.items.clone(),
                        other => vec![other],
                    }
                } else {
                    vec![v]
                };
            } else {
                let mut at = 0usize;
                while at < bytes.len() && matches!(bytes[at], b' ' | b'\t' | b'\n' | b'\r') {
                    at += 1;
                }
                while at < bytes.len() {
                    let (v, next) = jdai::json::parse_one_at(bytes, bytes.len(), at, &jo)
                        .map_err(|e| JdError::error(e.to_string()))?;
                    docs.push(v);
                    at = next;
                    while at < bytes.len() && matches!(bytes[at], b' ' | b'\t' | b'\n' | b'\r') {
                        at += 1;
                    }
                }
            }

            // values and chunks moved by in-place updates (JData _DataReplace_ stubs)
            // put back, as the gateway does for three or more documents
            if docs.len() >= 3 && data_replace != 0 {
                let mut rv = jdai::value::Value::list(docs.clone());
                if jdai::replace::jdata_replace(&mut rv).unwrap_or(false) {
                    if let jdai::value::Value::Array(items) = rv {
                        docs = items.items.clone();
                    }
                }
            }

            let m = crate::jsonconv::Mode::new(
                simplify != 0,
                simplify_array != 0,
                fastarray,
                octave != 0,
            );

            let mut arena = crate::node::Arena::new();
            let mut mmap = -1i64;

            if wantmap {
                // what loadjson lists: the roots, then the entries of the subtrees
                // it does not read as one block (the gateway's mmap_keep)
                let es = crate::mmap::json_keep(&docs, &table, &m);
                mmap = crate::mmap::table_node(&es, &mut arena, &m) as i64;
            }

            let mut needdecode = false;
            let root;

            if mmaponly {
                // MmapOnly: the table alone — the gateway returns before converting
                root = mmap.max(0) as i32;
            } else if docs.is_empty() {
                root = arena.null();
            } else if docs.len() == 1 {
                // the tree stays as it parsed: the gateway decodes into a side map and
                // checks it while converting, so loadjson's list scan still sees the
                // annotation objects
                let (v, d) = crate::jdata::decode_tree_keep(&docs[0], jdata_decode != 0)
                    .map_err(JdError::unsupported)?;
                needdecode = d.needdecode;
                let mut ctx = crate::convert::Ctx::new(simplify != 0);
                let mut pos = crate::convert::Pos {
                    path: Vec::new(),
                    decoded: &d.paths,
                    dmap: &d.map,
                };
                root = crate::jsonconv::convert_json(&v, &mut arena, &mut ctx, &mut pos, &m, 0);
                if let Some(msg) = ctx.unsupported {
                    return Err(JdError::unsupported(msg));
                }
                needdecode |= ctx.needdecode;
            } else {
                // several documents: a cell of the converted ones
                let mut roots: Vec<i32> = Vec::with_capacity(docs.len());
                for d in &docs {
                    let (v, dec) = crate::jdata::decode_tree_keep(d, jdata_decode != 0)
                        .map_err(JdError::unsupported)?;
                    needdecode |= dec.needdecode;
                    let mut ctx = crate::convert::Ctx::new(simplify != 0);
                    let mut pos = crate::convert::Pos {
                        path: Vec::new(),
                        decoded: &dec.paths,
                        dmap: &dec.map,
                    };
                    let idx =
                        crate::jsonconv::convert_json(&v, &mut arena, &mut ctx, &mut pos, &m, 0);
                    if let Some(msg) = ctx.unsupported {
                        return Err(JdError::unsupported(msg));
                    }
                    needdecode |= ctx.needdecode;
                    roots.push(idx);
                }
                let first = arena.add_i32s(&roots);
                root = arena.push(crate::node::Node {
                    kind: crate::node::JD_CELL,
                    first,
                    count: roots.len() as i32,
                    ..Default::default()
                });
            }

            OUT.with(|o| {
                *o.borrow_mut() = Some(Box::new(LoadOut {
                    arena,
                    needdecode,
                    mmap,
                }));
            });

            if res.is_null() {
                return Ok(0);
            }
            // SAFETY: `res` is a writable JdResult per the contract; the pointers come
            // from this thread's OUT, which keeps the arena alive until the next load.
            let r = unsafe { &mut *res };
            OUT.with(|o| {
                let b = o.borrow();
                let out = b.as_ref().unwrap();
                r.nodes = out.arena.nodes.as_ptr();
                r.n_nodes = out.arena.nodes.len() as i64;
                r.root = root as i64;
                r.bytes = out.arena.bytes.as_ptr();
                r.n_bytes = out.arena.bytes.len() as i64;
                r.needdecode = out.needdecode as i32;
                r.mmap = out.mmap;
            });
            Ok(0)
        },
        err_id,
        err_idlen,
        err_msg,
        err_msglen,
    )
}

/// Decode MessagePack from `input` into the node tree the shim materialises,
/// mirroring the gateway's `load_msgpack`: one or more documents (several become
/// a cell), the JData arrays decoded natively (the JDataDecode option, on by
/// default), and the msgpack conversion rules — an extension a
/// `struct('type', int8, 'data', uint8 row)`, an empty object `struct()`.
/// `simplify` is the SimplifyCell option (on by default). `0` on success; on
/// failure the error id and message go into the caller's buffers.
///
/// # Safety
/// `input` is readable for `input_len` bytes (or null when `input_len` is 0);
/// `res` is a writable [`JdResult`]; `err_id` and `err_msg` are each either null
/// or a writable buffer of `err_idlen` / `err_msglen` bytes.
#[no_mangle]
pub unsafe extern "C" fn jdai_mex_load_msgpack(
    input: *const u8,
    input_len: i64,
    jdata_decode: c_int,
    simplify: c_int,
    res: *mut JdResult,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int {
    // SAFETY: the caller guarantees `input` is readable for `input_len` bytes.
    let bytes: &[u8] = if input.is_null() || input_len <= 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(input, input_len as usize) }
    };

    guarded(
        || {
            let ro = jdai::bjdata::ReadOptions::default();

            // the documents: concatenated MessagePack values, as jsonlab writes them
            let mut docs: Vec<jdai::value::Value> = Vec::new();
            let mut at = 0usize;
            while at < bytes.len() {
                let (v, next) = jdai::msgpack::parse_at(&bytes[at..], &ro)
                    .map_err(|e| JdError::error(e.to_string()))?;
                docs.push(v);
                at += next;
            }

            let mut arena = crate::node::Arena::new();
            let mut needdecode = false;
            let root;

            if docs.is_empty() {
                root = arena.null();
            } else if docs.len() == 1 {
                let (v, nd, decoded) = crate::jdata::decode_tree(&docs[0], jdata_decode != 0)
                    .map_err(JdError::unsupported)?;
                needdecode = nd;
                let mut ctx = crate::convert::Ctx::new(simplify != 0);
                ctx.msgpack = true;
                let mut pos = crate::convert::Pos::new(Vec::new(), &decoded);
                root = crate::convert::convert(&v, &mut arena, &mut ctx, &mut pos);
                if let Some(msg) = ctx.unsupported {
                    return Err(JdError::unsupported(msg));
                }
                needdecode |= ctx.needdecode;
            } else {
                // several documents: a cell of the converted ones
                let mut roots: Vec<i32> = Vec::with_capacity(docs.len());
                for d in &docs {
                    let (v, nd, decoded) = crate::jdata::decode_tree(d, jdata_decode != 0)
                        .map_err(JdError::unsupported)?;
                    needdecode |= nd;
                    let mut ctx = crate::convert::Ctx::new(simplify != 0);
                    ctx.msgpack = true;
                    let mut pos = crate::convert::Pos::new(Vec::new(), &decoded);
                    let idx = crate::convert::convert(&v, &mut arena, &mut ctx, &mut pos);
                    if let Some(msg) = ctx.unsupported {
                        return Err(JdError::unsupported(msg));
                    }
                    needdecode |= ctx.needdecode;
                    roots.push(idx);
                }
                let first = arena.add_i32s(&roots);
                root = arena.push(crate::node::Node {
                    kind: crate::node::JD_CELL,
                    first,
                    count: roots.len() as i32,
                    ..Default::default()
                });
            }

            OUT.with(|o| {
                *o.borrow_mut() = Some(Box::new(LoadOut {
                    arena,
                    needdecode,
                    mmap: -1,
                }));
            });

            if res.is_null() {
                return Ok(0);
            }
            // SAFETY: `res` is a writable JdResult per the contract; the pointers come
            // from this thread's OUT, which keeps the arena alive until the next load.
            let r = unsafe { &mut *res };
            OUT.with(|o| {
                let b = o.borrow();
                let out = b.as_ref().unwrap();
                r.nodes = out.arena.nodes.as_ptr();
                r.n_nodes = out.arena.nodes.len() as i64;
                r.root = root as i64;
                r.bytes = out.arena.bytes.as_ptr();
                r.n_bytes = out.arena.bytes.len() as i64;
                r.needdecode = out.needdecode as i32;
                r.mmap = out.mmap;
            });
            Ok(0)
        },
        err_id,
        err_idlen,
        err_msg,
        err_msglen,
    )
}

/// Decode the YAML documents of `input` into the node tree the shim materialises,
/// mirroring the gateway's `load_yaml`: the documents of a YAML file or text as
/// loadyaml.m gives them (several become a 1xN cell), the JData arrays decoded
/// natively (the JDataDecode option, on by default), and the yaml conversion rules —
/// a list a cell simplified as yaml_simplify_cell does, an empty object `struct()`.
/// Every number is a double (big_integers off, as loadyaml.m reads them).
/// `simplify` is the SimplifyCell option (on by default). `0` on success; on failure
/// the error id and message go into the caller's buffers.
///
/// # Safety
/// `input` is readable for `input_len` bytes (or null when `input_len` is 0);
/// `res` is a writable [`JdResult`]; `err_id` and `err_msg` are each either null
/// or a writable buffer of `err_idlen` / `err_msglen` bytes.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn jdai_mex_load_yaml(
    input: *const u8,
    input_len: i64,
    jdata_decode: c_int,
    simplify: c_int,
    res: *mut JdResult,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int {
    // SAFETY: the caller guarantees `input` is readable for `input_len` bytes.
    let bytes: &[u8] = if input.is_null() || input_len <= 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(input, input_len as usize) }
    };

    guarded(
        || {
            let jo = jdai::json::JsonReadOptions {
                big_integers: false, // every number a double, as loadyaml.m reads them
                ..Default::default()
            };
            let docs = jdai::yaml::parse_documents(bytes, &jo)
                .map_err(|e| JdError::error(e.to_string()))?;

            let mut arena = crate::node::Arena::new();
            let mut needdecode = false;
            let root;

            if docs.is_empty() {
                root = arena.null();
            } else if docs.len() == 1 {
                let (v, nd, decoded) = crate::jdata::decode_tree(&docs[0], jdata_decode != 0)
                    .map_err(JdError::unsupported)?;
                needdecode = nd;
                let mut ctx = crate::convert::Ctx::new(simplify != 0);
                ctx.yaml = true;
                let mut pos = crate::convert::Pos::new(Vec::new(), &decoded);
                root = crate::convert::convert(&v, &mut arena, &mut ctx, &mut pos);
                if let Some(msg) = ctx.unsupported {
                    return Err(JdError::unsupported(msg));
                }
                needdecode |= ctx.needdecode;
            } else {
                // several documents: a cell of the converted ones
                let mut roots: Vec<i32> = Vec::with_capacity(docs.len());
                for d in &docs {
                    let (v, nd, decoded) = crate::jdata::decode_tree(d, jdata_decode != 0)
                        .map_err(JdError::unsupported)?;
                    needdecode |= nd;
                    let mut ctx = crate::convert::Ctx::new(simplify != 0);
                    ctx.yaml = true;
                    let mut pos = crate::convert::Pos::new(Vec::new(), &decoded);
                    let idx = crate::convert::convert(&v, &mut arena, &mut ctx, &mut pos);
                    if let Some(msg) = ctx.unsupported {
                        return Err(JdError::unsupported(msg));
                    }
                    needdecode |= ctx.needdecode;
                    roots.push(idx);
                }
                let first = arena.add_i32s(&roots);
                root = arena.push(crate::node::Node {
                    kind: crate::node::JD_CELL,
                    first,
                    count: roots.len() as i32,
                    ..Default::default()
                });
            }

            OUT.with(|o| {
                *o.borrow_mut() = Some(Box::new(LoadOut {
                    arena,
                    needdecode,
                    mmap: -1,
                }));
            });

            if res.is_null() {
                return Ok(0);
            }
            // SAFETY: `res` is a writable JdResult per the contract; the pointers come
            // from this thread's OUT, which keeps the arena alive until the next load.
            let r = unsafe { &mut *res };
            OUT.with(|o| {
                let b = o.borrow();
                let out = b.as_ref().unwrap();
                r.nodes = out.arena.nodes.as_ptr();
                r.n_nodes = out.arena.nodes.len() as i64;
                r.root = root as i64;
                r.bytes = out.arena.bytes.as_ptr();
                r.n_bytes = out.arena.bytes.len() as i64;
                r.needdecode = out.needdecode as i32;
                r.mmap = out.mmap;
            });
            Ok(0)
        },
        err_id,
        err_idlen,
        err_msg,
        err_msglen,
    )
}

/// savebj: the BJData bytes of the value `obj` (the tree the shim described)
/// under the root `root` (null or empty for none), with the options `opt` and
/// `forceroot` (ForceRootName). The bytes come back malloc'd in `*out` with
/// their length in `*out_len` — the system allocator, as the staticlib uses it;
/// the shim copies them into the mxArray and frees `*out` with free(). `0` on
/// success; a refused option or value raises `jdai:unsupported`.
///
/// # Safety
/// `obj`, `root` and `opt` are valid for the duration of the call (the shim
/// keeps them alive); `out` and `out_len` are writable; `err_id` and `err_msg`
/// are each either null or a writable buffer of `err_idlen` / `err_msglen`
/// bytes.
#[no_mangle]
pub unsafe extern "C" fn jdai_mex_save(
    obj: *const crate::save::Sval,
    root: *const c_char,
    opt: *const crate::save::Sopt,
    forceroot: c_int,
    _octave: c_int,
    out: *mut *mut u8,
    out_len: *mut i64,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int {
    guarded(
        || {
            let bytes = (|| {
                if obj.is_null() || opt.is_null() || out.is_null() || out_len.is_null() {
                    return Err(crate::save::Unsupported("a missing save input".into()));
                }
                let obj = &*obj;
                let opt = &*opt;
                let root = if root.is_null() {
                    None
                } else {
                    // SAFETY: `root` is a NUL-terminated C string per the contract
                    Some(
                        std::ffi::CStr::from_ptr(root)
                            .to_string_lossy()
                            .into_owned(),
                    )
                };
                crate::save::save(obj, root.as_deref(), forceroot != 0, opt)
            })();

            match bytes {
                Ok(bytes) => {
                    let n = bytes.len();
                    let layout = match std::alloc::Layout::from_size_align(n.max(1), 1) {
                        Ok(l) => l,
                        Err(_) => return Err(JdError::error("a too large save")),
                    };
                    // SAFETY: the layout is non-zero sized and aligned; the
                    // allocation is handed to the shim, which frees it with jdai_mex_free()
                    let p = std::alloc::alloc(layout);
                    if p.is_null() {
                        return Err(JdError::error("out of memory"));
                    }
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, n);
                    // SAFETY: `out` and `out_len` are writable per the contract
                    unsafe {
                        *out = p;
                        *out_len = n as i64;
                    }
                    Ok(0)
                }
                Err(crate::save::Unsupported(m)) => Err(JdError::unsupported(m)),
            }
        },
        err_id,
        err_idlen,
        err_msg,
        err_msglen,
    )
}

/// savejson: the JSON text of the value `obj` (the tree the shim described)
/// under the root `root` (null or empty for none), with the options `opt` and
/// `forceroot` (ForceRootName). The UTF-8 text comes back malloc'd in `*out`
/// with its length in `*out_len` (the system allocator, as the staticlib uses
/// it); the shim copies it into the mxArray and frees `*out` with free(). `0` on
/// success; a refused option or value raises `jdai:unsupported`.
///
/// # Safety
/// `obj`, `root` and `opt` are valid for the duration of the call (the shim
/// keeps them alive); `out` and `out_len` are writable; `err_id` and `err_msg`
/// are each either null or a writable buffer of `err_idlen` / `err_msglen`
/// bytes.
#[no_mangle]
pub unsafe extern "C" fn jdai_mex_save_json(
    obj: *const crate::save::Sval,
    root: *const c_char,
    opt: *const crate::jsonsave::JSo,
    forceroot: c_int,
    _octave: c_int,
    out: *mut *mut u8,
    out_len: *mut i64,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int {
    guarded(
        || {
            let text = (|| {
                if obj.is_null() || opt.is_null() || out.is_null() || out_len.is_null() {
                    return Err(crate::save::Unsupported("a missing save input".into()));
                }
                let obj = &*obj;
                let opt = &*opt;
                let root = if root.is_null() {
                    None
                } else {
                    // SAFETY: `root` is a NUL-terminated C string per the contract
                    Some(
                        std::ffi::CStr::from_ptr(root)
                            .to_string_lossy()
                            .into_owned(),
                    )
                };
                crate::jsonsave::save_json(obj, root.as_deref(), forceroot != 0, opt)
            })();

            match text {
                Ok(text) => {
                    let bytes = text.as_bytes();
                    let n = bytes.len();
                    let layout = match std::alloc::Layout::from_size_align(n.max(1), 1) {
                        Ok(l) => l,
                        Err(_) => return Err(JdError::error("a too large save")),
                    };
                    // SAFETY: the layout is non-zero sized and aligned; the
                    // allocation is handed to the shim, which frees it with jdai_mex_free()
                    let p = std::alloc::alloc(layout);
                    if p.is_null() {
                        return Err(JdError::error("out of memory"));
                    }
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, n);
                    // SAFETY: `out` and `out_len` are writable per the contract
                    unsafe {
                        *out = p;
                        *out_len = n as i64;
                    }
                    Ok(0)
                }
                Err(crate::save::Unsupported(m)) => Err(JdError::unsupported(m)),
            }
        },
        err_id,
        err_idlen,
        err_msg,
        err_msglen,
    )
}

/// saveyaml: the YAML text of the value `obj` (the tree the shim described)
/// under the root `root` (null or empty for none), with the options `opt`. The
/// UTF-8 text comes back malloc'd in `*out` with its length in `*out_len` (the
/// system allocator, as the staticlib uses it); the shim copies it into the
/// mxArray and frees `*out` with jdai_mex_free(). `0` on success; a refused
/// option or value raises `jdai:unsupported`.
///
/// # Safety
/// `obj`, `root` and `opt` are valid for the duration of the call (the shim
/// keeps them alive); `out` and `out_len` are writable; `err_id` and `err_msg`
/// are each either null or a writable buffer of `err_idlen` / `err_msglen`
/// bytes.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn jdai_mex_save_yaml(
    obj: *const crate::save::Sval,
    root: *const c_char,
    opt: *const crate::yamlsave::YSo,
    out: *mut *mut u8,
    out_len: *mut i64,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int {
    guarded(
        || {
            let text = (|| {
                if obj.is_null() || opt.is_null() || out.is_null() || out_len.is_null() {
                    return Err(crate::save::Unsupported("a missing save input".into()));
                }
                // SAFETY: `obj`, `opt` and `root` are valid per the contract
                let obj = unsafe { &*obj };
                let opt = unsafe { &*opt };
                let root = if root.is_null() {
                    None
                } else {
                    // SAFETY: `root` is a NUL-terminated C string per the contract
                    Some(
                        std::ffi::CStr::from_ptr(root)
                            .to_string_lossy()
                            .into_owned(),
                    )
                };
                crate::yamlsave::save_yaml(obj, root.as_deref(), opt)
            })();

            match text {
                Ok(text) => {
                    let bytes = text.as_bytes();
                    let n = bytes.len();
                    let layout = match std::alloc::Layout::from_size_align(n.max(1), 1) {
                        Ok(l) => l,
                        Err(_) => return Err(JdError::error("a too large save")),
                    };
                    // SAFETY: the layout is non-zero sized and aligned; the
                    // allocation is handed to the shim, which frees it with jdai_mex_free()
                    let p = std::alloc::alloc(layout);
                    if p.is_null() {
                        return Err(JdError::error("out of memory"));
                    }
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, n);
                    // SAFETY: `out` and `out_len` are writable per the contract
                    unsafe {
                        *out = p;
                        *out_len = n as i64;
                    }
                    Ok(0)
                }
                Err(crate::save::Unsupported(m)) => Err(JdError::unsupported(m)),
            }
        },
        err_id,
        err_idlen,
        err_msg,
        err_msglen,
    )
}

/// savemsgpack: the MessagePack bytes of the value `obj` (the tree the shim
/// described) under the root `root` (null or empty for none), with the options
/// `opt`. `encode`/`encode_ctx` and `compress`/`compress_ctx` are the shim's
/// callbacks: jdataencode of a value MessagePack has no form for (it writes the
/// encoded tree's pointer, which the shim owns and frees), and the compressor of
/// an array's raw row-major bytes (jsonlab's encoder, or jdai's codecs). The bytes
/// come back malloc'd in `*out` with their length in `*out_len` (the system
/// allocator, as the staticlib uses it); the shim copies them into the mxArray and
/// frees `*out` with jdai_mex_free(). `0` on success; a refused option or value
/// raises `jdai:unsupported`.
///
/// # Safety
/// `obj`, `root` and `opt` are valid for the duration of the call (the shim keeps
/// them alive); the callbacks are the shim's functions per the contract in
/// `msgpacksave`; `out` and `out_len` are writable; `err_id` and `err_msg` are
/// each either null or a writable buffer of `err_idlen` / `err_msglen` bytes.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn jdai_mex_save_msgpack(
    obj: *const crate::save::Sval,
    root: *const c_char,
    opt: *const crate::msgpacksave::MSo,
    encode: crate::msgpacksave::MsEncode,
    encode_ctx: *mut c_void,
    compress: crate::msgpacksave::MsCompress,
    compress_ctx: *mut c_void,
    out: *mut *mut u8,
    out_len: *mut i64,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int {
    guarded(
        || {
            let bytes = (|| {
                if obj.is_null() || opt.is_null() || out.is_null() || out_len.is_null() {
                    return Err(crate::save::Unsupported("a missing save input".into()));
                }
                // SAFETY: `obj`, `opt` and `root` are valid per the contract
                let obj = unsafe { &*obj };
                let opt = unsafe { &*opt };
                let root = if root.is_null() {
                    None
                } else {
                    // SAFETY: `root` is a NUL-terminated C string per the contract
                    Some(
                        std::ffi::CStr::from_ptr(root)
                            .to_string_lossy()
                            .into_owned(),
                    )
                };
                let host = crate::msgpacksave::Host {
                    encode_fn: encode,
                    encode_ctx,
                    compress_fn: compress,
                    compress_ctx,
                };
                crate::msgpacksave::save_msgpack(obj, root.as_deref(), opt, &host)
            })();

            match bytes {
                Ok(bytes) => {
                    let n = bytes.len();
                    let layout = match std::alloc::Layout::from_size_align(n.max(1), 1) {
                        Ok(l) => l,
                        Err(_) => return Err(JdError::error("a too large save")),
                    };
                    // SAFETY: the layout is non-zero sized and aligned; the
                    // allocation is handed to the shim, which frees it with jdai_mex_free()
                    let p = std::alloc::alloc(layout);
                    if p.is_null() {
                        return Err(JdError::error("out of memory"));
                    }
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, n);
                    // SAFETY: `out` and `out_len` are writable per the contract
                    unsafe {
                        *out = p;
                        *out_len = n as i64;
                    }
                    Ok(0)
                }
                Err(crate::save::Unsupported(m)) => Err(JdError::unsupported(m)),
            }
        },
        err_id,
        err_idlen,
        err_msg,
        err_msglen,
    )
}

/// zip / unzip: the bytes of `input` compressed or decompressed with the zmat
/// `method` ('zlib', 'gzip', 'zstd', ...), as the gateway's zip/unzip do --
/// jsonlab's zlibencode/zlibdecode and gzipencode/gzipdecode reach them before
/// ZMat. `level` is the compression level (0: the method's default) and `unzip`
/// picks the direction. The bytes come back malloc'd in `*out` with their length
/// in `*out_len` (the system allocator, as the staticlib uses it); the shim
/// copies them into the mxArray and frees `*out` with free(). `0` on success; a
/// refused method or value raises `jdai:unsupported`, any other failure
/// `jdai:error`.
///
/// # Safety
/// `input` is readable for `input_len` bytes (or null when `input_len` is 0),
/// `method` is a NUL-terminated C string, and `out`/`out_len` are writable;
/// `err_id` and `err_msg` are each either null or a writable buffer of
/// `err_idlen` / `err_msglen` bytes.
#[no_mangle]
pub unsafe extern "C" fn jdai_mex_zip(
    input: *const u8,
    input_len: i64,
    method: *const c_char,
    level: c_int,
    unzip: c_int,
    out: *mut *mut u8,
    out_len: *mut i64,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int {
    guarded(
        || {
            if method.is_null() || out.is_null() || out_len.is_null() {
                return Err(JdError::error("a missing zip input"));
            }
            // SAFETY: `method` is a NUL-terminated C string per the contract
            let method = unsafe { std::ffi::CStr::from_ptr(method) }
                .to_string_lossy()
                .into_owned();
            let data: &[u8] = if input.is_null() || input_len <= 0 {
                &[]
            } else {
                // SAFETY: `input` is readable for `input_len` bytes per the contract
                unsafe { std::slice::from_raw_parts(input, input_len as usize) }
            };

            let o = jdai_codecs::zmat::Options::default();
            let z = if unzip != 0 {
                jdai_codecs::zmat::decompress(&method, data, &o)
                    .map_err(|e| JdError::error(e.to_string()))?
            } else {
                jdai_codecs::zmat::compress(&method, data, level, &o)
                    .map_err(|e| JdError::error(e.to_string()))?
            };

            let n = z.len();
            let layout = match std::alloc::Layout::from_size_align(n.max(1), 1) {
                Ok(l) => l,
                Err(_) => return Err(JdError::error("a too large zip")),
            };
            // SAFETY: the layout is non-zero sized; the allocation is handed to the
            // shim, which frees it with jdai_mex_free()
            let p = std::alloc::alloc(layout);
            if p.is_null() {
                return Err(JdError::error("out of memory"));
            }
            std::ptr::copy_nonoverlapping(z.as_ptr(), p, n);
            // SAFETY: `out` and `out_len` are writable per the contract
            unsafe {
                *out = p;
                *out_len = n as i64;
            }
            Ok(0)
        },
        err_id,
        err_idlen,
        err_msg,
        err_msglen,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The string the C ABI NUL-terminated into `buf`.
    fn cstr(buf: &[u8]) -> &str {
        let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        std::str::from_utf8(&buf[..n]).unwrap()
    }

    #[test]
    fn version_fills_the_buffer() {
        let mut out = [0u8; 64];
        let mut id = [0u8; 64];
        let mut msg = [0u8; 1024];
        let st = unsafe {
            jdai_mex_version(
                out.as_mut_ptr() as *mut c_char,
                out.len() as c_int,
                id.as_mut_ptr() as *mut c_char,
                id.len() as c_int,
                msg.as_mut_ptr() as *mut c_char,
                msg.len() as c_int,
            )
        };
        assert_eq!(st, 0);
        assert_eq!(cstr(&out), jdai::api::version());
    }

    #[test]
    fn threads_reports_a_positive_count() {
        let mut id = [0u8; 64];
        let mut msg = [0u8; 1024];
        let mut n: c_int = 0;
        let st = unsafe {
            jdai_mex_threads(
                &mut n,
                id.as_mut_ptr() as *mut c_char,
                id.len() as c_int,
                msg.as_mut_ptr() as *mut c_char,
                msg.len() as c_int,
            )
        };
        assert_eq!(st, 0);
        assert!(n > 0, "the thread count is positive");
    }
}
