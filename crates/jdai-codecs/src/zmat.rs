// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The zmat method table: one entry point per direction, by method name.
//!
//! The method names, defaults and the empty-input rule follow the holder's
//! zmat toolbox, so that compressed JData payloads (`_ArrayZipType_`) written
//! by jsonlab, pyjdata and jdai agree. lzip is a known name this build does not
//! carry yet; asking for it says so.

use crate::base64;
use crate::labelac::{
    labelac_compress, labelac_decompress, slabelac_compress, slabelac_decompress,
};
use crate::lz4::{lz4_compress, lz4_decompress};
use crate::lzma::{lzma_compress, lzma_decompress};
use crate::streams::{
    gzip_compress, gzip_decompress, zlib_compress, zlib_decompress, ParallelOptions,
};
#[cfg(feature = "xz")]
use crate::xz::{xz_compress, xz_decompress};
use crate::zstd::{zstd_compress, zstd_decompress};
use crate::{BadData, Result};

/// The options of the method table, as C++ jdai's `codec::CodecOptions`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    /// zlib/gzip threads (0: the machine's cores, at most 8).
    pub nthread: i32,
    /// zlibmt block size (0: payload/16, from 1 MiB to 4 MiB).
    pub blocksize: usize,
    /// The decompressed size when known (needed for lz4 speed).
    pub expected: usize,
}

/// The method names zmat knows.
const KNOWN: [&str; 12] = [
    "zlib", "gzip", "base64", "identity", "lz4", "lz4hc", "lzma", "lzip", "xz", "zstd", "labelac",
    "slabelac",
];

/// Whether a known method's code is in this build: lzip arrives with the later
/// codec phase (it needs LZMA's end-marker mode, which the LZMA encoder here does
/// not write), and xz is left out where liblzma's C cannot build (WebAssembly),
/// as the C++ build's JDAI_NO_LZMA does.
fn built_in(m: &str) -> bool {
    match m {
        "lzip" => false,
        #[cfg(not(feature = "xz"))]
        "xz" => false,
        _ => true,
    }
}

/// Whether `m` is one of the method names zmat knows.
fn known(m: &str) -> bool {
    KNOWN.contains(&m)
}

/// Whether this build of jdai has the method.
///
/// # Errors
///
/// Never.
pub fn has_method(method: &str) -> bool {
    known(method) && built_in(method)
}

/// The error for a method this build does not carry, or does not know.
fn check(m: &str) -> Result<()> {
    if has_method(m) {
        return Ok(());
    }

    if known(m) {
        return Err(BadData(format!(
            "the {m} codec is not in this build of jdai"
        )));
    }

    if m.starts_with("blosc2") {
        return Err(BadData(format!("the {m} codec is not supported")));
    }

    Err(BadData(format!("unknown compression method '{m}'")))
}

/// The level to use: the asked one capped at `maxlevel`, else the default.
fn pick(level: i32, def: i32, maxlevel: i32) -> i32 {
    if level > 0 {
        level.min(maxlevel)
    } else {
        def
    }
}

/// Compress `p` with the named method, at `level` (0: the method's default),
/// with the table options.
///
/// Empty data stays empty, as the zmat toolbox does.
///
/// # Errors
///
/// [`BadData`] for a method this build does not carry or does not know, and
/// whatever the codec itself reports.
pub fn compress(method: &str, p: &[u8], level: i32, o: &Options) -> Result<Vec<u8>> {
    check(method)?;

    if p.is_empty() {
        return Ok(Vec::new());
    }

    match method {
        "zlib" | "gzip" => {
            let po = ParallelOptions {
                level: pick(level, 6, 9),
                nthread: o.nthread,
                blocksize: o.blocksize,
                ..Default::default()
            };

            Ok(if method == "zlib" {
                zlib_compress(p, &po)
            } else {
                gzip_compress(p, &po)
            })
        }
        "base64" => Ok(base64::encode(p, if level > 0 { level } else { 1 })),
        // the bytes as they are (JData: no compression)
        "identity" => Ok(p.to_vec()),
        "lz4" | "lz4hc" => lz4_compress(
            p,
            if method == "lz4" {
                0
            } else if level > 0 {
                level
            } else {
                8
            },
        ),
        "zstd" => Ok(zstd_compress(p, pick(level, 3, 19))),
        "lzma" => lzma_compress(p, if level > 0 { level } else { 6 }),
        #[cfg(feature = "xz")]
        "xz" => xz_compress(p, if level > 0 { level } else { 6 }),
        // no shape here: the bytes as one row (JData passes the shape)
        "labelac" => Ok(labelac_compress(p, 1, p.len() as u64, 1)?),
        "slabelac" => Ok(slabelac_compress(p, 1, p.len() as u64, 1)?),
        // check() has rejected every other name
        _ => Err(BadData(format!("unknown compression method '{method}'"))),
    }
}

/// Decompress `p` with the named method; `o.expected` is the decompressed
/// size when known (lz4 reads it from the stream all the same).
///
/// Empty data stays empty, as the zmat toolbox does.
///
/// # Errors
///
/// [`BadData`] for a method this build does not carry or does not know, and
/// whatever the codec itself reports.
pub fn decompress(method: &str, p: &[u8], o: &Options) -> Result<Vec<u8>> {
    check(method)?;

    if p.is_empty() {
        return Ok(Vec::new());
    }

    match method {
        "zlib" => zlib_decompress(p, 0),
        "gzip" => gzip_decompress(p, 0),
        "base64" => base64::decode(p),
        "identity" => Ok(p.to_vec()),
        "lz4" | "lz4hc" => lz4_decompress(p, o.expected, 0),
        "zstd" => zstd_decompress(p, 0),
        "lzma" => lzma_decompress(p, o.expected),
        #[cfg(feature = "xz")]
        "xz" => xz_decompress(p, o.expected),
        // labelac_decompress also reads slabelac's version-2 streams
        "labelac" => labelac_decompress(p, 0),
        "slabelac" => slabelac_decompress(p, 0),
        // check() has rejected every other name
        _ => Err(BadData(format!("unknown compression method '{method}'"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_known_methods_are_told_apart() {
        assert!(has_method("zlib"));
        assert!(has_method("gzip"));
        assert!(has_method("base64"));
        assert!(has_method("identity"));
        assert!(has_method("lz4"));
        assert!(has_method("lz4hc"));
        assert!(has_method("lzma"));
        #[cfg(feature = "xz")]
        assert!(has_method("xz"));
        #[cfg(not(feature = "xz"))]
        assert!(!has_method("xz"));
        assert!(has_method("zstd"));
        assert!(has_method("labelac"));
        assert!(has_method("slabelac"));
        // known names this build does not carry yet
        assert!(!has_method("lzip"));
        // and names it has never heard of
        assert!(!has_method("blosc2:lz4"));
        assert!(!has_method("deflate"));
    }

    #[test]
    fn every_built_method_round_trips() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 17 % 251) as u8).collect();
        let o = Options::default();

        for m in [
            "zlib", "gzip", "base64", "identity", "lz4", "lz4hc", "lzma", "xz", "zstd", "labelac",
            "slabelac",
        ] {
            #[cfg(not(feature = "xz"))]
            if m == "xz" {
                continue;
            }

            let c = compress(m, &data, 0, &o).expect("it compresses");
            let back = decompress(m, &c, &o).unwrap_or_else(|e| panic!("{m}: {e}"));
            assert_eq!(back, data, "{m} does not round-trip");
        }
    }

    #[test]
    fn empty_data_stays_empty() {
        let o = Options::default();

        for m in [
            "zlib", "gzip", "base64", "identity", "lz4", "lz4hc", "lzma", "xz", "zstd", "labelac",
            "slabelac",
        ] {
            #[cfg(not(feature = "xz"))]
            if m == "xz" {
                continue;
            }

            assert!(compress(m, &[], 0, &o).expect("it compresses").is_empty());
            assert!(decompress(m, &[], &o).expect("it decompresses").is_empty());
        }
    }

    #[test]
    fn the_levels_land_where_they_should() {
        let data = vec![7u8; 5000];
        let o = Options::default();
        // a high level compresses at least as well as the default on this data
        let d = compress("zlib", &data, 0, &o).unwrap();
        let h = compress("zlib", &data, 9, &o).unwrap();
        assert!(h.len() <= d.len());
        // and a level above the maximum is capped, not rejected
        assert!(compress("zlib", &data, 50, &o).is_ok());
        assert!(compress("zstd", &data, 50, &o).is_ok());
        // lz4hc takes its level too
        assert!(compress("lz4hc", &data, 0, &o).is_ok());
        assert!(compress("lz4hc", &data, 9, &o).is_ok());
    }

    #[test]
    fn the_missing_methods_say_so() {
        let o = Options::default();
        let e = compress("lzip", b"x", 0, &o).expect_err("not in this build");
        assert_eq!(e.to_string(), "the lzip codec is not in this build of jdai");
        let e = decompress("lzip", b"x", &o).expect_err("not in this build");
        assert_eq!(e.to_string(), "the lzip codec is not in this build of jdai");
        let e = compress("blosc2:lz4", b"x", 0, &o).expect_err("not supported");
        assert_eq!(e.to_string(), "the blosc2:lz4 codec is not supported");
        let e = compress("deflate", b"x", 0, &o).expect_err("unknown");
        assert_eq!(e.to_string(), "unknown compression method 'deflate'");
    }

    #[test]
    fn the_methods_agree_with_the_codecs_themselves() {
        // the same bytes out as the codec called directly
        let data: Vec<u8> = (0..500u32).map(|i| (i % 7) as u8).collect();
        let o = Options::default();

        assert_eq!(compress("identity", &data, 0, &o).unwrap(), data);
        assert_eq!(decompress("identity", &data, &o).unwrap(), data);

        let po = ParallelOptions::default();
        assert_eq!(
            compress("zlib", &data, 6, &o).unwrap(),
            zlib_compress(&data, &po)
        );

        let b = base64::encode(&data, 1);
        assert_eq!(compress("base64", &data, 0, &o).unwrap(), b);
        assert_eq!(decompress("base64", &b, &o).unwrap(), data);

        assert_eq!(
            compress("lz4", &data, 0, &o).unwrap(),
            lz4_compress(&data, 0).unwrap()
        );
        assert_eq!(
            compress("zstd", &data, 0, &o).unwrap(),
            zstd_compress(&data, 3)
        );
    }

    #[test]
    fn a_damaged_stream_is_a_bad_data_error() {
        let o = Options::default();
        assert!(decompress("zlib", &[0x78, 0x9C, 0x00, 0x00], &o).is_err());
        assert!(decompress("base64", b"Zm9", &o).is_err());
    }
}
