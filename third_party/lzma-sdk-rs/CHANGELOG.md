# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The version number encodes the targeted upstream release: `0.2301.0` is bit-exact
with the 7-zip LZMA SDK **23.01**, and the patch component counts this crate's own
fixes against that target.

## [Unreleased]

## [0.2301.2] (jdai-lzma)

Published by jdai-rs as `jdai-lzma`; encoder output of `encode` is unchanged.

- `encode_with_end_marker`: the LZMA end-of-stream marker (`writeEndMark = 1`).
- LZMA2: `encode_lzma2`, `decode_lzma2` (with the `decode` feature) and
  `lzma2_dict_byte`, the chunked LZMA of the xz format. Its streams read back
  with xz-utils, and it reads xz-utils' streams.
- `decode_raw` and the new `decode_raw_consumed` return `Result<_, DecodeError>` and
  bounds-check every copy, so corrupt or truncated input is an error, not a panic.
- A stream that runs out before its size is an error: the decoder used to read
  zeros past the end and make up output up to the claimed size (found by
  `cargo fuzz`: a 15-byte stream claiming 843 MB decoded for minutes).

## [0.2301.1]

Repository hygiene only — **no change to encoder or decoder output**; the bytes
produced are identical to 0.2301.0. The crate is now pure Rust with **zero
dependencies, runtime *and* build**.

### Changed

- Removed the in-tree C differential oracle: the vendored 7-zip SDK C, the FFI
  shim, `build.rs`, the optional `cc` build-dependency, and the `cref` feature.
- Byte-exactness against `LzmaEnc_MemEncode` is now verified out-of-tree; the
  reproducible procedure (a live FFI rig and an offline gold-vector path) is
  documented in `docs/comparing-against-the-c-oracle.md`.

### Added

- `src/roundtrip_tests.rs`: a pure-Rust round-trip corpus (`decode_raw(encode(x))
  == x`) run by a plain `cargo test`, covering the encoder's hazards and the CHD
  hunk sizes.

## [0.2301.0]

First release. A pure-Rust, zero-runtime-dependency port of the single-threaded
7-zip LZMA SDK 23.01 encoder whose output is **byte-identical to
`LzmaEnc_MemEncode`**, with an in-tree differential rig (the `cref` feature)
compiling the vendored public-domain C and asserting parity on every path.

### Encoder (byte-identical to `LzmaEnc_MemEncode`)

- Raw LZMA stream output: no 13-byte `.lzma` header, no end marker (the form CHD
  uses, `writeEndMark = 0`).
- `LzmaProps` normalization (`LzmaEncProps_Init` / `_Normalize`) and the
  aligned-dictionary decoder properties (`LzmaEnc_WriteProperties`), including the
  level-8 / `chd_for_hunk` configuration MAME's CHD codec uses.
- Range coder (bit / direct / bit-tree / reverse-tree, 5-shift flush).
- BT4 binary-tree match finder with the 2/3/4-byte CRC hash, verified to produce
  match lists identical to C's `Bt4_MatchFinder_GetMatches`.
- The `GetOptimum` optimal parser — price tables with the exact rebuild cadence,
  the full DP (literal / short-rep / lit:rep0 / rep / rep:lit:rep0 / match /
  match:lit:rep0), `Backward` backtrace, and strict `<` tie-breaks.

### Decoder

- A clean `LzmaDec` port (behind the `decode` feature) used for round-trip
  self-tests, verified against real C-encoded streams.

### Testing

- `cref` differential feature: `build.rs` compiles the vendored public-domain LZMA
  SDK C and the suite asserts byte-for-byte parity across a broad synthetic corpus
  and real files chunked at CHD hunk sizes (4096 / 19584 / 65536).
