// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Corrupt `.lzma` and `.lzip` streams must be errors, never panics.
//!
//! The LZMA decoder is the one codec here that reads a stream whose length and
//! structure it does not fully control, so a single flipped byte can name a
//! distance or a repeat past the end of the output. On `wasm32-unknown-unknown`
//! a panic is an abort that takes the whole instance down — every later call then
//! fails with "memory access out of bounds" — so the decoder bounds-checks every
//! distance and repeat against the output and returns an error instead. These
//! tests flip bytes through a real compressed stream at many offsets and require
//! each to come back as a clean error (or, for a byte that does not change the
//! decode, a successful one) — never a panic, and never leaving the next call
//! broken. The same streams through the wasm module are checked by jdai-wasm's
//! `corrupt_lzma_and_lzip_streams_are_errors`.

use jdai_codecs::{lzip_compress, lzip_decompress, lzma_compress, lzma_decompress, Result};

/// A payload with enough structure to compress, and long enough that flipping a
/// byte in the middle lands in the coded data rather than the header.
fn payload() -> Vec<u8> {
    let mut v = Vec::with_capacity(80_000);
    for i in 0..20_000u32 {
        v.extend_from_slice(&i.wrapping_mul(2654435761).rem_euclid(251).to_le_bytes());
    }
    v
}

/// One compressed stream, corrupted at `n` offsets, each a clean result.
fn corrupt_is_never_a_panic(
    good: &[u8],
    decompress: impl Fn(&[u8]) -> Result<Vec<u8>>,
    label: &str,
) {
    let n = 64;
    let mut errors = 0;
    for k in 0..n {
        // skip the 6-byte lzip / 13-byte lzma headers; hit the coded body
        let head = if label == "lzip" { 6 } else { 13 };
        let span = good.len().saturating_sub(head + 1);
        if span == 0 {
            continue;
        }
        let pos = head + (k as usize * 7919) % span;
        let mut bad = good.to_vec();
        bad[pos] ^= 0x5Au8.wrapping_add(k as u8);
        // each flip must come back as a clean result; a panic here would abort a
        // wasm32 instance, so reaching the next iteration at all is the point,
        // and the good stream is checked once more below to be sure nothing was
        // left broken
        match decompress(&bad) {
            Ok(_) => {}
            Err(_) => errors += 1,
        }
    }
    // the untouched stream still decodes, so nothing above left the codec broken
    assert!(
        decompress(good).is_ok(),
        "{label}: the good stream stopped decoding"
    );
    // most flips corrupt the stream; at least one must be an error (a decoder
    // that accepted everything would be no decoder at all)
    assert!(errors > 0, "{label}: no corruption was caught");
}

#[test]
fn corrupt_lzma_streams_are_errors_not_panics() {
    let data = payload();
    for level in [1, 6, 9] {
        let good = lzma_compress(&data, level).expect("it compresses");
        corrupt_is_never_a_panic(&good, |b| lzma_decompress(b, data.len()), "lzma");
    }
}

#[test]
fn corrupt_lzip_streams_are_errors_not_panics() {
    let data = payload();
    for level in [5, 6, 9] {
        let good = lzip_compress(&data, level).expect("it compresses");
        corrupt_is_never_a_panic(&good, |b| lzip_decompress(b, 0), "lzip");
    }
}

#[test]
fn a_truncated_stream_does_not_panic() {
    // Cutting the stream short must not panic. An lzip member is found by its
    // trailer, so a cut one — its trailer gone — is an error. An lzma stream keeps
    // its size in the header, so a cut body decodes to whatever the truncated data
    // yields (it does not error); the property checked here is that neither path
    // panics or leaves the codec broken for the next call.
    let data = payload();
    let good = lzma_compress(&data, 6).expect("it compresses");
    for cut in [14, good.len() / 2, good.len() - 1] {
        let _ = lzma_decompress(&good[..cut], 0); // must not panic
    }
    assert!(
        lzma_decompress(&good, 0).is_ok(),
        "lzma broken after a truncated stream"
    );

    let good = lzip_compress(&data, 6).expect("it compresses");
    for cut in [7, good.len() / 2, good.len() - 1] {
        assert!(
            lzip_decompress(&good[..cut], 0).is_err(),
            "lzip cut to {cut} bytes decoded"
        );
    }
    assert!(
        lzip_decompress(&good, 0).is_ok(),
        "lzip broken after a truncated stream"
    );
}
