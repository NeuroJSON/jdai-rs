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
//! LZMA1 only — it lives in [`crate::xz`], over liblzma. The `.lzip` container,
//! which ends its LZMA stream with the end marker, lives in [`crate::lzip`].

use lzma_sdk_rs::{decode_raw, decoder_props, encode, LzmaProps};

use crate::{BadData, Result};

/// The largest output a decompression will allocate without being told a size
/// first, as jdai's default `1 << 30` cap: a corrupt size in the header cannot
/// ask for more than this.
const MAX_AUTO: usize = 1 << 30;

/// Whether the five LZMA properties bytes name a configuration the SDK's
/// decoder runs without panicking. Byte 0 packs `(pb*5 + lp)*9 + lc`; the
/// decoder's position-state tables hold `1 << 4` entries, so `pb` must be 0..4
/// — a larger `pb` both overflows the `(1 << pb) - 1` mask (a shift overflow on
/// a debug build) and indexes past those tables. `lc` and `lp` only size the
/// literal table (`0x300 << (lc + lp)`, at most a few MB here) and stay in
/// range on their own, so they are not bounded further. A stream whose header
/// fails this is corrupt; rejecting it here turns what would otherwise be a
/// decoder panic into a [`BadData`] on every build — including the
/// `panic = "abort"` ones (wasm), where [`catch_unwind`] cannot catch.
fn props_ok(props: &[u8; 5]) -> bool {
    // byte 0 packs (pb*5 + lp)*9 + lc: dividing out the 9 drops lc, the 5
    // drops lp (lp < 5), leaving pb
    let pb = (u32::from(props[0]) / 9) / 5;
    pb <= 4
}

/// Decode a raw LZMA stream, turning any panic the SDK's decoder raises on
/// corrupt data into a [`BadData`], as every other codec here does. The decoder
/// now reports a corrupt or truncated stream as a [`lzma_sdk_rs::DecodeError`]
/// rather than panicking, so this is the path that matters — on every build,
/// wasm32's abort-on-panic included. The `catch_unwind` is kept only as a
/// backstop, for a panic the decoder did not expect; the header's properties are
/// validated by [`props_ok`] before the call.
fn decode_raw_checked(body: &[u8], props: &[u8; 5], out_len: usize) -> Result<Vec<u8>> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decode_raw(body, props, out_len)
    })) {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(_)) | Err(_) => Err(BadData("corrupt .lzma data".into())),
    }
}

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

    // a header whose properties the decoder cannot run without panicking is
    // corrupt; reject it here, as a clean error on every build
    if !props_ok(&props) {
        return Err(BadData("the .lzma properties are not valid".into()));
    }

    let size = u64::from_le_bytes(p[5..13].try_into().expect("twelve bytes"));
    let body = &p[13..];

    // the dictionary size the props bytes ask for: a corrupt header can claim an
    // absurd one, and the decoder would allocate it up front (an abort, not a
    // catchable error), so it is capped as the output is
    let dict = u32::from_le_bytes([props[1], props[2], props[3], props[4]]) as usize;

    if dict > MAX_AUTO {
        return Err(BadData("the .lzma dictionary is beyond the limit".into()));
    }

    // xz-utils writes an unknown size (all ones) when it does not store one; the
    // LZMA stream then ends with the end marker, and decode_raw stops there, so an
    // upper bound generous enough to reach the marker decodes it exactly. The
    // bound is the body times a wide margin (LZMA rarely beats a few hundred to
    // one on real data) plus a floor for a tiny body.
    if size == u64::MAX {
        let bound = body.len().saturating_mul(4096).clamp(1 << 16, MAX_AUTO);
        return decode_raw_checked(body, &props, bound);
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

    decode_raw_checked(body, &props, out_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_truncated_stream_is_an_error_not_made_up_output() {
        // (found by cargo fuzz) a header claiming 843 MB over a 2-byte body: the
        // range decoder used to read zeros past the end and decode on, for
        // minutes, into output that was never in the stream
        let p = [
            1, 0x16, 0x28, 0x08, 0x17, 0x2b, 0x03, 0x43, 0x32, 0, 0, 0, 0, 0, 0,
        ];
        let t = std::time::Instant::now();
        assert!(lzma_decompress(&p, 0).is_err());
        assert!(t.elapsed().as_secs() < 5);
    }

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
    fn corrupt_data_is_an_error_not_a_panic() {
        // The SDK's decoder panics on data it cannot make sense of; the container
        // turns that into a BadData, so a corrupt file cannot take the process
        // down (as every other codec here does not).
        let mut bad = vec![0x5Du8; 5];
        bad.extend_from_slice(&1000u64.to_le_bytes());
        bad.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x42]); // not an LZMA body
        let _ = lzma_decompress(&bad, 0); // must not panic

        // props claiming an absurd dictionary: rejected by the cap, never allocated
        let mut huge_dict = vec![0x5Du8]; // props[0]: lc=3, lp=0, pb=2
        huge_dict.extend_from_slice(&u32::MAX.to_le_bytes()); // props[1..5]: a 4 GiB dictionary
        huge_dict.extend_from_slice(&0u64.to_le_bytes());
        assert!(lzma_decompress(&huge_dict, 0).is_err());

        // a corrupt body of a real stream: no panic, whatever it decodes to
        let mut real = lzma_compress(&b"the quick brown fox".repeat(20), 6).expect("compress");
        let n = real.len();
        real[n - 1] ^= 0xFF;
        real[n / 2] ^= 0xFF;
        let _ = lzma_decompress(&real, 0); // must not panic
    }

    #[test]
    fn invalid_properties_are_rejected_before_the_decoder() {
        // pb > 4 is what the decoder's position-state tables cannot hold (the
        // mask overflows and the index runs past them); a header claiming it is
        // a clean BadData without ever reaching the decoder — so it stays an
        // error even on a panic = "abort" build, where catch_unwind cannot catch
        // props[0]: pb=5, lp=0, lc=3 -> (5*5 + 0)*9 + 3 = 228
        let mut bad = vec![228u8];
        bad.extend_from_slice(&16u64.to_le_bytes());
        bad.extend_from_slice(&[0u8; 8]);
        let e = lzma_decompress(&bad, 0).expect_err("pb=5 is not valid");
        assert!(e.to_string().contains("properties"), "{e}");

        // props_ok itself: byte 0 packs (pb*5 + lp)*9 + lc, so the standard
        // (lc=3, lp=0, pb=2) = 0x5D and pb=4 = 183 pass, while pb=5 = 228 fails
        assert!(props_ok(&[0x5D, 0, 0, 0, 0]));
        assert!(props_ok(&[183, 0, 0, 0, 0]));
        assert!(!props_ok(&[228, 0, 0, 0, 0]));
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
