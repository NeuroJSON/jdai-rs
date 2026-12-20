# jdai-codecs

The compression codecs of [jdai-rs](https://github.com/NeuroJSON/jdai-rs), a Rust port of the
C++ library [jdai](https://github.com/NeuroJSON/jdai). All of them are pure Rust, with no
`unsafe` (`#![forbid(unsafe_code)]`) and no C library:

- **zlib, gzip and raw DEFLATE**, with jdai's block-parallel "zlibmt" layout, which stays a
  standard stream;
- **LZ4** and **LZ4HC**, and **Zstandard**;
- **LZMA** (`.lzma`), **lzip** (`.lz`) and **xz** (`.xz`), over
  [jdai-lzma](https://crates.io/crates/jdai-lzma) (LZMA and LZMA2);
- **labelac** and **slabelac**, experimental codecs for label volumes;
- **base64**, the byte-shuffle filters, and the checksums (CRC-32, CRC-64, Adler-32, SHA-256).

Every stream is the standard format, so files go both ways with zlib, gzip, lz4, zstd,
xz-utils and lzip. The `zmat` module is the method table jsonlab, pyjdata and jdai share:

```rust
use jdai_codecs::zmat;

let data = b"hello hello hello hello".repeat(100);
let o = zmat::Options::default();
let z = zmat::compress("zstd", &data, 0, &o).unwrap();
assert_eq!(zmat::decompress("zstd", &z, &o).unwrap(), data);
```

Most programs use these through [jdai](https://crates.io/crates/jdai), which compresses JData
arrays with them. License: BSD-3-Clause or GPL-3.0-or-later.
