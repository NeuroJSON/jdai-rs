# jdai-rs for C and Fortran

The C interface of jdai-rs: the same header, `jdai.h`, and the same functions as the C++
[jdai](https://github.com/NeuroJSON/jdai)'s C interface, so a C or Fortran program written for
one builds and runs with the other.

## Build

```sh
cargo build --release -p jdai-ffi
```

gives, in `target/release/`, the static library `libjdai.a` (`jdai.lib` with MSVC) and the shared
library `libjdai.so` (`libjdai.dylib`, `jdai.dll`). The header is `include/jdai/jdai.h` in this
folder. The static library does not bundle liblzma (the `xz` codec), so link it with `-llzma`, and
with the system libraries Rust needs:

```sh
cc -std=c99 -I crates/jdai-ffi/include hello.c target/release/libjdai.a -llzma -lpthread -ldl -lm -o hello
```

## Use

Every function is a plain `jdai_*` function, and in C also a member of one constant struct,
`JData`, so that calls read as they do in the other languages:

```c
jdai_value* doc = JData.load("scan.pmat");
printf("%s\n", JData.as_string(JData.get(doc, "$.subject.id"), NULL));
JData.release(doc);
```

[examples/c/hello_jdata.c](../../examples/c/hello_jdata.c) shows the interface at work; the
header documents each function. Strings and keys returned by `as_string` and `object_key` stay
valid as long as their value, and must not be freed. N-D arrays are exchanged with other
libraries as [DLPack](https://dmlc.github.io/dlpack) tensors (`jdai_to_dlpack`,
`jdai_from_dlpack`; the DLPack header is in `third_party/dlpack`).

## Fortran

jdai-rs has no Fortran module of its own: the C++ jdai's Fortran 2008 module,
[`bindings/fortran/jdai.f90`](https://github.com/NeuroJSON/jdai/tree/main/bindings/fortran), is
written over this same C interface and builds against this library unchanged:

```sh
gfortran /path/to/jdai/bindings/fortran/jdai.f90 examples/fortran/hello_jdata.f90 \
    target/release/libjdai.a -llzma -lpthread -ldl -lm -o hello_jdata_f
```

Its [README](https://github.com/NeuroJSON/jdai/blob/main/bindings/fortran/README.md) describes
the module; [examples/fortran/hello_jdata.f90](../../examples/fortran/hello_jdata.f90) is an
example.

## Tests

```sh
sh crates/jdai-ffi/tests/run_c_tests.sh
```

compiles `tests/test_dlpack.c` against the static library and runs it, then builds and runs the
C++ jdai's Fortran test suite (97 checks) against the release library, when a jdai checkout
(`JDI`, `../jdi` by default) and gfortran are there. The CI runs both, and the examples, on every
commit.
