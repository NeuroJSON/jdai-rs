# jdai-rs

A safe, fast Rust reimplementation of [jdai](https://github.com/NeuroJSON/jdai):
JSON / BJData / UBJSON / MessagePack with JData annotations, typed N-D arrays,
block-parallel compression, and JSON-Mmap files with partial reads and
in-place updates.

**Status: early development.** The C++ original in [`../jdi`](https://github.com/NeuroJSON/jdai)
is the reference for stream formats and semantics; this crate aims for
byte-identical output, verified in both directions against the C++ library. The
benchmark harness, a port of C++'s, puts the Rust port slightly ahead overall
(total save 1.02 s against 1.24 s, total load 0.63 s against 0.67 s, one
machine, best of 5), but not on every path: zlib loads, lz4 saves and the
`int_big` zstd save are still behind. [`bench/README.md`](bench/README.md) has
the per-format breakdown.

## Workspace

| crate | contents |
|---|---|
| `crates/jdai` | the library: value model, JSON/BJData/UBJSON/MessagePack, JData, JSON-Mmap |
| `crates/jdai-codecs` | the codecs: deflate/zlib, zstd, lz4, lzma, xz, labelac, base64, shuffle |
| `crates/jdai-mmap` | file mapping — the workspace's one home for `mmap`'s unsafe, behind a safe `MappedFile`; the mapping is private and writable (copy-on-write), as C++ jdai's |
| `crates/jdaiconv` | command-line converter (port of `tools/jdaiconv.cpp`) |
| `crates/jdai-ffi` | the C ABI (port of `include/jdai/jdai.h`), for C, Fortran and MATLAB callers |
| `crates/jdai-python` | the PyO3 module (port of `bindings/python`), with numpy arrays for the N-D arrays |
| `crates/jdai-wasm` | the wasm-bindgen module (port of `bindings/wasm`), for browsers and Node.js |
| `crates/jdai-matlab` | the MATLAB/Octave MEX binding (port of `bindings/matlab`): jsonlab's compiled backend, built with `make matlab` |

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

## Bindings

The four bindings mirror `jdi`'s `bindings/` directory and carry the same
option names and semantics, so a caller written against the C++ library meets
the same API:

- **C ABI** (`crates/jdai-ffi`) — a `cdylib`/`staticlib` over `jdai.h`'s
  interface, built with `cargo build -p jdai-ffi`. The static library
  (`target/<profile>/libjdai.a`) does not bundle liblzma, so a program that
  links it also needs `-llzma` — with `-lpthread -ldl -lm`, as
  `crates/jdai-ffi/tests/run_c_tests.sh` does for its C and Fortran tests.
- **Python** (`crates/jdai-python`) — a PyO3 extension module, built with
  `maturin build -p jdai-python` (or `cargo build` and the `.so` renamed), with
  numpy arrays for the typed N-D arrays. Strings and object keys keep bytes
  that are not UTF-8: they cross as `surrogateescape`-decoded `str` and encode
  back to the same bytes, so a document with such a key or value round-trips
  exactly, as C++'s `std::string` does.
- **WebAssembly** (`crates/jdai-wasm`) — a wasm-bindgen module:

  ```sh
  rustup target add wasm32-unknown-unknown
  cargo build -p jdai-wasm --target wasm32-unknown-unknown --release
  wasm-bindgen target/wasm32-unknown-unknown/release/jdai_wasm.wasm \
      --out-dir pkg --target nodejs        # or --target web for a browser
  ```

  `load`, `loads`, `save`, `dumps`, `convert`, `encode`, `decode`,
  `compress`, `decompress`, `mmap_table`, `chunk_decode`, `version`,
  `threads` and `set_threads` are the entry points; values cross as
  JavaScript values, an N-D array being `{ data, shape, dtype, order,
  complex }`. The generated module needs a current runtime — Node.js 18 or
  later, or a current browser, as the C++ build's does. The `.xz` container
  is left out where liblzma's C cannot build, as the C++ build's
  `JDAI_NO_LZMA` leaves it out. A JavaScript string is UTF-16 and has no
  `surrogateescape`, so a string or object key holding bytes that are not UTF-8
  is converted lossily (to U+FFFD) crossing into JS — the one binding that does
  not keep those bytes exactly; the Python (`surrogateescape`) and C ABI
  (raw bytes) ones do.

  `js/jdai-api.js` is the JavaScript layer over the module, the counterpart
  of the C++ `bindings/wasm/jdai-api.js`: it adds `open()` for partial reads
  through a JSON-Mmap table — `f.get(path)` reads one member's bytes through a
  `File.slice` or an HTTP Range, and `f.chunked(path).region(lo, hi)` reads a
  chunked array tile by tile with `chunk_decode` — so a gigabyte-sized file is
  never read whole:

  ```js
  import init, * as wasm from './pkg/jdai_wasm.js';
  import { api } from './pkg/jdai-api.js';
  await init();
  const jd = api(wasm);
  const f = await jd.open(file);          // a File, Blob, URL or reader
  const vol = await f.get('vol');         // only that member's bytes
  ```

- **MATLAB / Octave** (`crates/jdai-matlab`) — the `jdai_mex` MEX behind
  jsonlab's `loadbj` / `savebj` and the rest, built with `make matlab` (MATLAB's
  `mex` when MATLAB is on the path, else Octave's `mkoctfile`) and tested with
  `make matlab-test` against a jsonlab checkout: a Rust static library behind a
  C shim compiled against the host's own `mex.h`, no MEX API in Rust. jsonlab's
  `Backend` option dispatches to the MEX when it is on the path; what the
  gateway leaves to jsonlab's `.m` code raises `jdai:unsupported` and the `.m`
  code takes over, as with the C++ gateway. Verified under Octave; MATLAB
  itself is not yet tested — see
  [`crates/jdai-matlab/README.md`](crates/jdai-matlab/README.md).

## License

Dual-licensed under BSD-3-Clause or GPL-3.0-or-later, like jdai:
see `LICENSE_BSD.txt` and `LICENSE_GPLv3.txt`.
