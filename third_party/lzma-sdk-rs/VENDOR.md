# lzma-sdk-rs (vendored, patched)

This is a vendored copy of [`lzma-sdk-rs`](https://crates.io/crates/lzma-sdk-rs)
0.2301.1 — a pure-Rust, BSD-3-Clause port of the 7-Zip LZMA SDK 23.01 encoder —
with one addition jdai-rs needs and the crate does not carry:

- `encode_with_end_marker`: the LZMA **end-of-stream marker**, ported from
  `WriteEndMarker` in the C SDK (`LzmaEnc.c`). The upstream `encode` matches
  `LzmaEnc_MemEncode(..., writeEndMark = 0, ...)`; jdai's `.lzip` container needs
  the `writeEndMark = 1` form, whose marker the decoder reads as a match of
  length 0 and distance all-ones.

The patch touches `src/encoder.rs` (the `write_end_marker` method, the
`write_end` flag, `encode_with_end_marker`) and `src/optimum_dp.rs` (the two
call sites in `run`). Everything else is upstream. The output is byte-identical
to jdai's C++ `lzip_compress` (LZMA SDK 26.00) — verified on the reference
streams and the empty / one-byte edges.

Upstream is BSD-3-Clause (c) Dani Sarfati; see `LICENSE`.
