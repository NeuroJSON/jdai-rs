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
    F: FnOnce() -> c_int,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(status) => status,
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
            0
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
            0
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
            0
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
