// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The `.lzma` container: five LZMA properties bytes, the eight-byte
//! little-endian uncompressed size, and the raw LZMA stream (no end marker, the
//! size being in the header). This is jdai's `.lzma`, the one the holder's zmat
//! and xz-utils' `--format=lzma` write.
//!
//! The stream is the LZMA SDK's, through the `lzma-sdk-rs` crate — a pure-Rust,
//! dependency-free, unsafe-free port of the 7-Zip LZMA SDK — so this crate stays
//! unsafe-free. jdai's own encoder is a newer SDK, so the bytes it writes are not
//! identical to this crate's, but the stream is the standard LZMA one and reads
//! back in any implementation (the C++ `test_codec.cpp` checks decompression, not
//! byte-identical compression, for this family).
//!
//! The `.xz` container (LZMA2 + the xz framing) is not here — `lzma-sdk-rs` is
//! LZMA1 only — it lives in [`crate::xz`], over liblzma. `.lzip` is not carried
//! yet: it needs LZMA's end-marker mode on the write side, which `lzma-sdk-rs`
//! does not emit.

use lzma_sdk_rs::{decode_raw, decoder_props, encode, LzmaProps};

use crate::{BadData, Result};

/// The largest output a decompression will allocate without being told a size
/// first, as jdai's default `1 << 30` cap: a corrupt size in the header cannot
/// ask for more than this.
const MAX_AUTO: usize = 1 << 30;

/// The level capped into the SDK's 0..9, as jdai's `clamp_level`.
fn clamp_level(level: i32) -> u32 {
    if level < 0 {
        0
    } else if level > 9 {
        9
    } else {
        level as u32
    }
}

/// Compress `p` into jdai's `.lzma` container: the five properties bytes, the
/// eight-byte little-endian size, and the raw LZMA stream.
///
/// # Errors
///
/// Never for a level in range; the encoder reports its own failure otherwise.
pub fn lzma_compress(p: &[u8], level: i32) -> Result<Vec<u8>> {
    let props = LzmaProps::for_level(clamp_level(level), p.len().min(u32::MAX as usize) as u32);
    let stream = encode(p, &props);
    let mut out = Vec::with_capacity(13 + stream.len());
    out.extend_from_slice(&decoder_props(&props));
    out.extend_from_slice(&(p.len() as u64).to_le_bytes());
    out.extend_from_slice(&stream);
    Ok(out)
}

/// Decompress jdai's `.lzma` container: the properties and the size from the
/// header, then the raw LZMA stream. `expected` is the decompressed size the
/// caller knows, when it knows it; the header's size is used otherwise.
///
/// # Errors
///
/// [`BadData`] when the stream is shorter than its header, when the header's size
/// is beyond [`MAX_AUTO`] without a known `expected`, or when the LZMA data is
/// corrupt or truncated.
pub fn lzma_decompress(p: &[u8], expected: usize) -> Result<Vec<u8>> {
    if p.len() < 13 {
        return Err(BadData("not an .lzma stream".into()));
    }

    let mut props = [0u8; 5];
    props.copy_from_slice(&p[..5]);
    let size = u64::from_le_bytes(p[5..13].try_into().expect("twelve bytes"));
    let body = &p[13..];

    // xz-utils writes an unknown size (all ones) when it does not store one; the
    // LZMA stream then ends with the end marker, and decode_raw stops there, so an
    // upper bound generous enough to reach the marker decodes it exactly. The
    // bound is the body times a wide margin (LZMA rarely beats a few hundred to
    // one on real data) plus a floor for a tiny body.
    if size == u64::MAX {
        let bound = body.len().saturating_mul(4096).clamp(1 << 16, MAX_AUTO);
        return Ok(decode_raw(body, &props, bound));
    }

    // a known size: the header's, or the caller's when the header holds none
    let out_len = if size > 0 {
        size as usize
    } else if expected > 0 {
        expected
    } else {
        0
    };

    // decode_raw allocates out_len up front, so a header size beyond the cap is
    // not trusted (jdai caps the same way, at its default limit)
    if out_len > MAX_AUTO {
        return Err(BadData("the .lzma size is beyond the limit".into()));
    }

    Ok(decode_raw(body, &props, out_len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_round_trip_through_the_container() {
        for level in [0, 1, 6, 9] {
            let data = b"the quick brown fox jumps over the lazy dog. ".repeat(40);
            let c = lzma_compress(&data, level).expect("it compresses");
            assert!(c.len() >= 13);
            let back = lzma_decompress(&c, 0).expect("it decompresses");
            assert_eq!(back, data, "level {level} round trip");
        }
    }

    #[test]
    fn compressing_is_smaller_and_the_size_is_in_the_header() {
        let data = vec![0u8; 100_000];
        let c = lzma_compress(&data, 6).expect("it compresses");
        assert!(c.len() < data.len() / 10, "{} is not much smaller", c.len());
        let size = u64::from_le_bytes(c[5..13].try_into().unwrap()) as usize;
        assert_eq!(size, data.len());
    }

    #[test]
    fn a_short_or_corrupt_stream_is_an_error() {
        assert!(lzma_decompress(&[0; 12], 0).is_err());
        // a header that claims far more than the stream holds
        let mut bad = vec![0x5Du8; 5];
        bad.extend_from_slice(&(1u64 << 40).to_le_bytes()); // a size beyond the cap
        bad.extend_from_slice(&[0u8; 8]);
        assert!(lzma_decompress(&bad, 0).is_err());
    }

    #[test]
    fn empty_stays_empty() {
        // zmat's rule: the method table never sees empty data, but the container
        // itself still round-trips an empty payload
        let c = lzma_compress(b"", 6).expect("it compresses");
        assert_eq!(u64::from_le_bytes(c[5..13].try_into().unwrap()), 0);
        let back = lzma_decompress(&c, 0).expect("it decompresses");
        assert!(back.is_empty());
    }
}
