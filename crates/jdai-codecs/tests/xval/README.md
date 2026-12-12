# The cross-validation probe

`xval_probe.cpp` writes the golden files in `../reference/xval/` that
`crossval.rs` checks the Rust codecs against, byte for byte, in both
directions: the case inputs, the raw deflate streams at levels 0..9, the
zlib/gzip streams with the default options, the zstd frames at levels
1..19, the lz4 blocks at the levels the test checks, the base64 streams in
the three line modes and the byte-shuffle results — all from a C++ jdai
build.

Regenerate them after a change to the C++ codecs (or to pick up a new jdi):

    g++ -O2 -std=c++11 -I<jdi>/include -o xval_probe xval_probe.cpp \
        <jdi>/build-xval/libjdai.a -pthread
    ./xval_probe ../reference/xval

The goldens are committed, so `cargo test` runs the cross-validation
without a C++ build; setting `JDAI_XVAL_DIR` points the test at another
directory and writes the Rust streams back out (`*.rs`) for the C++ side to
check.