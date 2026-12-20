# lzma-sdk-rs (jdai-lzma)

> **jdai-lzma** is lzma-sdk-rs 0.2301.1 with three additions jdai-rs needs: the LZMA
> end-of-stream marker (`encode_with_end_marker`), LZMA2 as the xz format carries it
> (`encode_lzma2`, `decode_lzma2`, `lzma2_dict_byte`), and a decoder that returns an error on
> corrupt input instead of panicking (`decode_raw` returns `Result`). Its library is still
> named `lzma_sdk_rs`. See
> [VENDOR.md](https://github.com/NeuroJSON/jdai-rs/blob/main/third_party/lzma-sdk-rs/VENDOR.md)
> for the changes; the rest of this page is upstream's.

A pure-Rust port of the **7-zip LZMA SDK 23.01** LZMA encoder whose output is
**byte-identical** to the C `LzmaEnc_MemEncode(...)` for the same input and
properties. A matching raw decoder is included for round-trip self-tests.

This exists so tools like [`chd-rs`] can *recreate* the exact bytes that 7-zip /
MAME's CHD codec produce, rather than merely producing a valid LZMA stream. The
existing Rust crates (`lzma-rs`, `xz2`, `lzma-sys`) wrap liblzma/xz — a different
encoder that emits different bytes.

## Output format

`encode` returns a **raw LZMA stream**: no 13-byte `.lzma` header and no
end-of-stream marker — exactly `LzmaEnc_MemEncode(..., writeEndMark = 0, ...)`.
The 5 decoder property bytes are obtained separately via `decoder_props`.

## API

```rust
use lzma_sdk_rs::{encode, decoder_props, LzmaProps};

// CHD uses level 8 with the dictionary reduced to the hunk size.
let props = LzmaProps::chd_for_hunk(65536);
let stream = encode(input, &props);     // raw LZMA, no header, no end marker
let dprops = decoder_props(&props);     // [u8; 5] for a decoder
```

With the `decode` feature, `decode_raw(stream, &dprops, out_len)` reverses it.

## Status

**`encode` is byte-identical to the C `LzmaEnc_MemEncode`.** The full pipeline is
implemented and verified against the compiled reference: properties, range coder,
BT4 match finder, the `GetOptimum` optimal parser, the symbol layer, and a
matching decoder. See [`CLAUDE.md`](CLAUDE.md) for the porting map and the
bit-exactness hazards, and [`ROADMAP.md`](ROADMAP.md) for milestone history.

## Testing

```sh
cargo test                  # round-trips, props, unit tests
cargo test --features decode # + the public decoder API surface
```

The in-tree tests are pure Rust: a broad corpus is driven through
`decode_raw(encode(x)) == x` ([`src/roundtrip_tests.rs`](src/roundtrip_tests.rs)),
proving the encoder emits valid LZMA the decoder reads back exactly.

**Byte-exactness vs the C `LzmaEnc_MemEncode`** — the crate's whole reason to
exist — is verified **out-of-tree** so the published crate stays pure Rust with
zero dependencies. The reproducible procedure (build the 7-zip SDK with a small
FFI shim and diff the two encoders) is documented step-by-step in
[`docs/comparing-against-the-c-oracle.md`](docs/comparing-against-the-c-oracle.md).

## License

BSD-3-Clause. The upstream LZMA SDK is public domain (Igor Pavlov); credited as a
courtesy. See [`LICENSE`](LICENSE).

[`chd-rs`]: https://crates.io/crates/chd
