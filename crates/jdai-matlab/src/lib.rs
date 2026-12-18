// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! jdai's MATLAB and GNU Octave binding — the Rust port of jdi's
//! `bindings/matlab/jdai_mex.cpp`, the compiled backend of jsonlab.
//!
//! The binding is a Rust **static library** behind a small **C shim**
//! (`shim/jdai_mex.c`). The shim is compiled by `mex` (MATLAB) or `mkoctfile`
//! (Octave) against the host's own `mex.h`, so the MEX API's versioned symbol
//! names, the interleaved-complex layout and the exact ABI come from the host
//! rather than being copied here; it holds `mexFunction`, the op dispatch and the
//! thin `mx*` wrappers, and links this library.
//!
//! This crate never includes `mex.h` and never calls the MEX API. It exposes a
//! small C ABI ([`ffi`]) that the shim calls: each entry point returns `0` on
//! success and, on failure, writes an error id and message the shim raises with
//! `mexErrMsgIdAndTxt` after the call returns. Rust never calls
//! `mexErrMsgIdAndTxt` itself, and every entry point catches panics so nothing
//! unwinds into C.
//!
//! # Unsafe code
//!
//! [`ffi`] is the C ABI boundary: the raw pointers crossing it are checked against
//! the buffers the shim passes. The save direction is the other place `unsafe`
//! lives: the `save` and `jsonsave` modules read the `jd_sval` / `jd_jsopt` /
//! `jd_sfield` trees the shim built for them — raw pointers into the shim's memory,
//! valid for the duration of the call, which the shim keeps alive and frees after
//! Rust returns. Those reads are confined to the accessors at the bottom of each of
//! those two modules (`data`, `dims`, `child`, `field`, …); the decisions built on
//! them are safe. Conversion, option parsing and the node arena are safe
//! throughout, and the `jdai` library stays `#![forbid(unsafe_code)]`.

// The C ABI boundary takes raw pointers and writes through them; the safety
// contracts are documented on each entry point in `ffi`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::missing_safety_doc)]

mod convert;
pub mod ffi;
mod jdata;
mod jsonconv;
mod jsonsave;
mod mmap;
mod msgpacksave;
mod node;
mod printf;
mod save;
mod yamlsave;
