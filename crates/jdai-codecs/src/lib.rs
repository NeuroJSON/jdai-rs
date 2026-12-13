// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! # jdai-codecs
//!
//! The compression codecs of jdai-rs, a port of the codecs of
//! [jdai](https://github.com/NeuroJSON/jdai): DEFLATE/zlib/gzip with jdai's
//! block-parallel "zlibmt" layout, LZ4/LZ4HC, Zstandard, LZMA (`.lzma`), lzip
//! (`.lzip`), XZ (`.xz`), labelac/slabelac for label arrays, base64, the byte
//! shuffle filters and the checksums (CRC-32, Adler-32) that go with them.
//!
//! Everything here is written in Rust except the `.xz` container's LZMA2 and xz
//! framing, which go through `xz2` (liblzma's xz format); the `unsafe` and the C
//! live in `xz2`/`lzma-sys`, not in this crate, which calls their safe API. The
//! `.lzma` and `.lzip` streams are the pure-Rust `lzma-sdk-rs` (vendored with the
//! encoder's end-marker mode, which `.lzip` needs).
//!
//! Every stream format is the standard one (RFC 1950, 1951, 1952, LZ4 block
//! format, RFC 8878, the LZMA Alone and xz containers), so files go both ways
//! with any other implementation; jdai's own encoder choices (block splitting,
//! table fitting) are kept where they decide the bytes or the speed.
//!
//! The crate is `no_std`-friendly in its algorithms but uses the standard
//! library for allocation and threads, as jdai does.

#![deny(missing_docs)]
// The codecs are pure Rust: the one C dependency (`.xz`'s liblzma, via `xz2`)
// is behind this crate's safe API, so no `unsafe` lives here and none may be
// added. (The weaker `unsafe_op_in_unsafe_fn` is subsumed by this.)
#![forbid(unsafe_code)]

pub mod base64;
pub mod checksums;
pub mod labelac;
pub mod lz4;
pub mod lzip;
pub mod lzma;
pub mod parallel;
pub mod shuffle;
pub mod streams;
#[cfg(feature = "xz")]
pub mod xz;
pub mod zmat;
pub mod zstd;

mod deflate;
pub use deflate::{deflate_raw, inflate_raw, inflate_raw_consumed};
pub use lz4::{lz4_compress, lz4_decompress, lz4_decompress_into};
pub use lzip::{lzip_compress, lzip_decompress};
pub use lzma::{lzma_compress, lzma_decompress};
#[cfg(feature = "xz")]
pub use xz::{xz_compress, xz_decompress};
pub use zstd::{zstd_compress, zstd_decompress, zstd_decompress_into};

/// The bytes a codec works on, as jdai's `codec::Bytes`.
pub type Bytes = Vec<u8>;

/// A malformed, truncated or damaged compressed stream, as jdai's
/// `codec::BadData`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BadData(pub String);

impl std::fmt::Display for BadData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for BadData {}

/// The result of a codec operation: the bytes, or [`BadData`].
pub type Result<T> = std::result::Result<T, BadData>;
