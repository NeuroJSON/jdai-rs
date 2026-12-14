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

use std::ffi::{c_char, c_int};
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

/// Run `f`, turning a panic into an error id and message in the caller's buffers.
/// `f` returns `0` on success or a non-zero status; on a non-zero status or a panic
/// the buffers hold what the shim raises.
fn guarded<F>(
    f: F,
    err_id: *mut c_char,
    err_idlen: c_int,
    err_msg: *mut c_char,
    err_msglen: c_int,
) -> c_int
where
    F: FnOnce() -> std::result::Result<c_int, String>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(status)) => status,
        Ok(Err(msg)) => {
            write_cstr("jdai:error", err_id, err_idlen);
            write_cstr(&msg, err_msg, err_msglen);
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
            // a panic whose message is "id|msg" raises that id (the gateway's
            // Unsupported: jsonlab's .m code takes the input over); any other panic
            // raises jdai:panic
            let (id, msg) = match msg.split_once('|') {
                Some((id, msg)) if id.starts_with("jdai:") => (id.to_string(), msg.to_string()),
                _ => ("jdai:panic".to_string(), msg),
            };
            write_cstr(&id, err_id, err_idlen);
            write_cstr(&msg, err_msg, err_msglen);
            -1
        }
    }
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
            let v = jdai::bjdata::parse(bytes, &ro).map_err(|e| e.to_string())?;

            // the annotated arrays decoded natively before the tree is built, as the
            // gateway decodes them (column-major); a refused annotation keeps its
            // place and sets needdecode
            let (v, mut needdecode, decoded) = crate::jdata::decode_tree(&v, jdata_decode != 0)?;

            let mut ctx = crate::convert::Ctx::new(simplify != 0);
            let mut arena = crate::node::Arena::new();
            let mut pos = crate::convert::Pos {
                path: Vec::new(),
                decoded: &decoded,
            };
            let root = crate::convert::convert(&v, &mut arena, &mut ctx, &mut pos);
            needdecode |= ctx.needdecode;

            OUT.with(|o| {
                *o.borrow_mut() = Some(Box::new(LoadOut { arena, needdecode }));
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
            });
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
