# jdai-rs examples

The same tasks from Rust, Python, C and Fortran: documents, numeric arrays, and records.
`sh examples/run_examples.sh` (or `make examples`) builds and runs them all; the CI runs them on
every commit.

The Python, C and Fortran examples are those of the C++ [jdai](https://github.com/NeuroJSON/jdai),
unchanged: jdai-rs's Python module and C library have the same interface, so code written for one
runs with the other.

## Rust: the `jdai` crate

Run one with `cargo run --release -p jdai --example <name>`.

| example | shows |
|---|---|
| [`rust/hello_jdata.rs`](rust/hello_jdata.rs) | a document written with `jdata!`, or parsed from JSON text; members read and changed with `j["key"]`, `push`, `get_as` and `items`; JSON text, BJData bytes and the round trip; JSON-Mmap paths and JSON Pointers; errors |
| [`rust/arrays.rs`](rust/arrays.rs) | typed N-D arrays: a matrix from its values, a volume filled element by element; saved with zstd, byte shuffling and N-D tiles into a `.pmat` file; read back whole, members read alone (`keys`), one updated in place (`api::update`), and one slice read through `ChunkedArray` without decoding the rest |
| [`rust/records.rs`](rust/records.rs) | a Rust struct made convertible with `jdai_define_type!`; a `Vec` of them stored as records, written in BJData as a structure of arrays (one typed column per member), and read back into the structs |

## Python: the `jdai` module

Build the module (`cargo build --release -p jdai-python`), copy
`target/release/libjdai_python.so` as `jdai.so` into a folder on `PYTHONPATH`, then
`python hello_jdai.py`. numpy is needed.

| example | shows |
|---|---|
| [`python/hello_jdai.py`](python/hello_jdai.py) | a document as plain Python objects; JSON text and BJData bytes; a `.pmat` file whose members are read alone (`keys=`, JSON-Mmap paths) and updated in place; errors |
| [`python/arrays.py`](python/arrays.py) | numpy arrays of any type and order; zstd, byte shuffling and N-D tiles; a slice, a line and a block read without the rest (`load_region`), a block written back in place (`update_region`); zero-copy views of an uncompressed file |
| [`python/tables.py`](python/tables.py) | a list of dicts as a structure of arrays, read back as records or columns; repeated strings as an enumeration; bytes, complex arrays, `Decimal` and BJData extensions |

## C: `JData`

| example | shows |
|---|---|
| [`c/hello_jdata.c`](c/hello_jdata.c) | the C interface as one struct: a document built with `JData.object()`, `JData.set`, `JData.matrix` and `JData.ndarray`; values read by member name, JSON-Mmap path or JSON Pointer; JSON text; a compressed `.pmat` file and back; errors. Builds as C99 and as C11 (where `JDAI_VAL(x)` makes a value of `x`'s type) |

Build it against the static library (`cargo build --release -p jdai-ffi`), which needs liblzma:

```sh
cc -std=c99 -I crates/jdai-ffi/include examples/c/hello_jdata.c target/release/libjdai.a \
    -llzma -lpthread -ldl -lm -o hello_jdata
```

## Fortran: `use jdai`

| example | shows |
|---|---|
| [`fortran/hello_jdata.f90`](fortran/hello_jdata.f90) | settings and arrays parsed from JSON text and read by JSON-Mmap path, with defaults; a document of real and complex arrays (column-major) built, saved as indented JSON and as zlib-compressed BJData, and read back |

The Fortran module is the C++ jdai's `bindings/fortran/jdai.f90`, over the same C interface; see
[its README](https://github.com/NeuroJSON/jdai/blob/main/bindings/fortran/README.md). With a
jdai checkout in `../jdi`:

```sh
gfortran ../jdi/bindings/fortran/jdai.f90 examples/fortran/hello_jdata.f90 \
    target/release/libjdai.a -llzma -lpthread -ldl -lm -o hello_jdata_f
```
