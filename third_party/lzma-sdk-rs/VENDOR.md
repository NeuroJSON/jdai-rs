# lzma-sdk-rs (vendored, patched), published as jdai-lzma

This is a vendored copy of [`lzma-sdk-rs`](https://crates.io/crates/lzma-sdk-rs)
0.2301.1 — a pure-Rust, BSD-3-Clause port of the 7-Zip LZMA SDK 23.01 encoder —
patched in two places jdai-rs needs and the crate does not carry:

- `encode_with_end_marker`: the LZMA **end-of-stream marker**, ported from
  `WriteEndMarker` in the C SDK (`LzmaEnc.c`). The upstream `encode` matches
  `LzmaEnc_MemEncode(..., writeEndMark = 0, ...)`; jdai's `.lzip` container needs
  the `writeEndMark = 1` form, whose marker the decoder reads as a match of
  length 0 and distance all-ones.
- A **non-panicking decoder**: `decode_raw` / `decode_raw_consumed` return
  `Result<_, DecodeError>` and every distance/repeat copy is bounds-checked
  against the output, so corrupt or truncated input is an `Err`, never a panic.
  On `wasm32-unknown-unknown` a panic aborts the instance and breaks every later
  call, so jdai-rs needs the decoder to report bad streams instead of trapping;
  the native build keeps a `catch_unwind` backstop on top.

The patch touches five upstream files:

- `src/encoder.rs` — the `write_end_marker` method, the `write_end` flag,
  `encode_with_end_marker`.
- `src/optimum_dp.rs` — the two call sites in `run` that emit the marker when
  `write_end` is set.
- `src/decoder.rs` — `decode_raw` and `decode_raw_consumed` return
  `Result<_, DecodeError>`; the range decoder bounds-checks each
  distance/repeat against the output instead of reading before the buffer,
  and a stream that needs bytes past its end is truncated (an error, as the C
  decoder's `LZMA_STATUS_NEEDS_MORE_INPUT`), not decoded on from zeros; the
  output is no longer reserved at the full claimed size up front.
- `src/lib.rs` — re-exports `encode_with_end_marker`, and adds the two new
  decode exports `decode_raw_consumed` and `DecodeError` (the `decode_raw`
  signature now returns `Result`).
- `src/roundtrip_tests.rs` — the crate's own round-trip tests call
  `decode_raw(...).expect(...)` now that it returns `Result` (test-only).

Publishing it as `jdai-lzma` also changed `Cargo.toml` (name, version,
description, links, the jdai-rs workspace lints, no `[profile.dev]`), `README.md`
(a note at the top), `CHANGELOG.md` (the 0.2301.2 entry) and
`tests/differential.rs` (`decode_raw(...).expect(...)`).

Everything else is upstream. The encoder output is byte-identical to jdai's C++
`lzip_compress` (LZMA SDK 26.00) — verified on the reference streams and the
empty / one-byte edges.

Upstream is BSD-3-Clause (c) Dani Sarfati; see `LICENSE`.

jdai-rs publishes this copy on crates.io as **`jdai-lzma`** (its library is still
named `lzma_sdk_rs`), because a `[patch]` does not travel with published crates:
`jdai-codecs` depends on it as `lzma-sdk-rs = { package = "jdai-lzma", ... }`.
Its version, `0.2301.2`, follows upstream's scheme (the patch component counts
fixes against the SDK 23.01 target). The changes would be better upstream; until
then this crate carries them.
