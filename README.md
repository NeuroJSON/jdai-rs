# jdai-rs

A safe, fast Rust reimplementation of [jdai](https://github.com/NeuroJSON/jdai):
JSON / BJData / UBJSON / MessagePack with JData annotations, typed N-D arrays,
block-parallel compression, and JSON-Mmap files with partial reads and
in-place updates.

**Status: early development.** The C++ original in [`../jdi`](https://github.com/NeuroJSON/jdi)
is the reference for stream formats and semantics; this crate aims for
byte-identical output and matching-or-better benchmark numbers.

## Workspace

| crate | contents |
|---|---|
| `crates/jdai` | the library: value model, JSON/BJData/UBJSON/MessagePack, JData, JSON-Mmap |
| `crates/jdai-codecs` | the codecs: deflate/zlib, zstd, lz4, lzma, xz, labelac, base64, shuffle |
| `crates/jdai-mmap` | read-only file mapping — the workspace's one home for `mmap`'s unsafe, behind a safe `MappedFile` |
| `crates/jdaiconv` | command-line converter (port of `tools/jdaiconv.cpp`) |

`jdai` is `#![forbid(unsafe_code)]`, and `jdai-codecs` writes no `unsafe` of its
own. The codecs are pure Rust except `.xz`, whose LZMA2 and xz framing come from
`xz2` (liblzma) — the `unsafe` and the C live in those crates, behind a safe API;
`.lzma` is the pure-Rust `lzma-sdk-rs`. The only `unsafe` the workspace itself
writes is the single `mmap` call `jdai-mmap` wraps.

## Build and test

```sh
cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test --workspace
```

## License

Dual-licensed under BSD-3-Clause or GPL-3.0-or-later, like jdai:
see `LICENSE_BSD.txt` and `LICENSE_GPLv3.txt`.
