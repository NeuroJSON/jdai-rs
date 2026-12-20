//! # lzma-sdk-rs
//!
//! A pure-Rust port of the **7-zip LZMA SDK 23.01** single-threaded LZMA encoder
//! whose output is **byte-identical** to the C `LzmaEnc_MemEncode(...)` for the
//! same input and properties.
//!
//! The emitted stream is a **raw LZMA stream**: no 13-byte `.lzma` file header
//! and no end-of-stream marker, exactly matching `LzmaEnc_MemEncode` called with
//! `writeEndMark = 0`. The 5 decoder property bytes are produced separately by
//! [`decoder_props`] (the equivalent of `LzmaEnc_WriteProperties`).
//!
//! This crate is consumed by `chd-rs` and others that need to *recreate* the exact
//! bytes 7-zip / MAME's CHD codec would produce. See `CLAUDE.md` for the porting
//! map, the bit-exactness hazards, and the differential-test rig.
//!
//! ## Status
//!
//! [`encode`] is **byte-exact** with the C `LzmaEnc_MemEncode` across a broad
//! corpus, verified out-of-tree against the C oracle (see
//! `docs/comparing-against-the-c-oracle.md`). The match finder, optimal parser,
//! decoder, and symbol layer are all complete. See `ROADMAP.md`.
//!
//! jdai-lzma adds LZMA2 ([`encode_lzma2`], and `decode_lzma2` with the `decode`
//! feature), the chunked LZMA the xz format carries, over the same encoder and
//! decoder.

mod price;
mod props;
mod rangecoder;
mod state;

mod matchfinder;
mod optimum;

mod encoder;
mod lzma2;

#[cfg(any(test, feature = "decode"))]
mod decoder;

#[cfg(test)]
mod roundtrip_tests;

pub use props::LzmaProps;

/// Encode `input` into a raw LZMA stream that is byte-identical to
/// `LzmaEnc_MemEncode(..., writeEndMark = 0, ...)` for the same `props`.
///
/// The returned bytes carry **no** `.lzma` header and **no** end marker. Obtain
/// the 5 decoder property bytes with [`decoder_props`].
pub fn encode(input: &[u8], props: &LzmaProps) -> Vec<u8> {
    encoder::encode(input, props)
}

/// Encode `input` into a raw LZMA stream **with** the end-of-stream marker.
pub fn encode_with_end_marker(input: &[u8], props: &LzmaProps) -> Vec<u8> {
    encoder::encode_with_end_marker(input, props)
}

/// The 5 decoder property bytes for `props`, identical to
/// `LzmaEnc_WriteProperties`.
///
/// Byte 0 packs `(pb*5 + lp)*9 + lc`; bytes 1..5 are the little-endian *aligned*
/// dictionary size (see [`LzmaProps::decoder_props`] — the encoder rounds the
/// dictionary up before writing it, it does not emit the raw `dict_size`).
pub fn decoder_props(props: &LzmaProps) -> [u8; 5] {
    props.decoder_props()
}

/// Decode a raw LZMA stream (no header, no end marker) of known output length.
///
/// A port of `LzmaDec` provided for round-trip self-tests. Available to external
/// consumers only with the `decode` feature enabled.
///
/// # Errors
///
/// [`DecodeError`] when the stream is corrupt or truncated — never a panic, on
/// any input (which matters on `wasm32`, where a panic aborts the instance).
#[cfg(any(test, feature = "decode"))]
pub fn decode_raw(input: &[u8], props: &[u8; 5], out_len: usize) -> Result<Vec<u8>, DecodeError> {
    decoder::decode_raw(input, props, out_len)
}

/// Decode a raw LZMA stream and report the input bytes it consumed; see
/// [`decode_raw`]. Available with the `decode` feature.
///
/// # Errors
///
/// [`DecodeError`] when the stream is corrupt or truncated — never a panic, on
/// any input.
#[cfg(any(test, feature = "decode"))]
pub fn decode_raw_consumed(
    input: &[u8],
    props: &[u8; 5],
    out_len: usize,
) -> Result<(Vec<u8>, usize), DecodeError> {
    decoder::decode_raw_consumed(input, props, out_len)
}

#[cfg(any(test, feature = "decode"))]
pub use decoder::DecodeError;

/// Encode `input` into a raw LZMA2 stream: chunks of at most 2 MiB of input and
/// 64 KiB of output, each LZMA-coded or, where that does not pay, stored, ending
/// with the `0x00` end byte. The stream starts with a dictionary reset and the
/// properties `props` gives (`lc + lp` must be at most 4, as LZMA2 requires;
/// the level presets have 3 and 0). Its dictionary-size byte, for an xz block
/// header, is [`lzma2_dict_byte`].
pub fn encode_lzma2(input: &[u8], props: &LzmaProps) -> Vec<u8> {
    lzma2::encode(input, props)
}

/// The LZMA2 dictionary-size byte (0..=40) for a dictionary of `dict_size`
/// bytes: the smallest `2^n` or `3 * 2^(n-1)` (from 4 KiB) that holds it.
pub fn lzma2_dict_byte(dict_size: u32) -> u8 {
    lzma2::dict_byte(dict_size)
}

/// Decode a raw LZMA2 stream from the start of `input`, appending its output to
/// `out`, and return the input bytes it took (through the `0x00` end byte).
/// The output may not grow past `limit` bytes in all.
///
/// # Errors
///
/// [`DecodeError`] when the stream is corrupt or truncated, or would grow `out`
/// past `limit`: never a panic, on any input.
#[cfg(any(test, feature = "decode"))]
pub fn decode_lzma2(input: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<usize, DecodeError> {
    lzma2::decode(input, out, limit)
}
