#!/bin/sh
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# Build and run every example in this folder, failing when one fails:
#   rust/     cargo examples of the jdai crate
#   c/        compiled as C99 and as C11 against target/release/libjdai.a
#   python/   with the jdai module built from crates/jdai-python (needs numpy;
#             skipped when python3 or numpy is missing)
#   fortran/  with the C++ jdai repository's Fortran module, bindings/fortran/
#             jdai.f90 (skipped when the checkout, JDI, default ../jdi, or
#             gfortran is missing)
# Each runs in a temporary folder, as the examples write files to their cwd.
#
# Usage: sh examples/run_examples.sh     (or: make examples)
set -e

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)

# the toolchain, as the Makefile resolves it
if ! cargo fmt --version >/dev/null 2>&1; then
    # TOOLCHAIN_HOME from the environment, else from the untracked local.mk
    TOOLCHAIN_HOME=${TOOLCHAIN_HOME:-$(sed -n 's/^TOOLCHAIN_HOME *[?:]*= *//p' "$root/local.mk" 2>/dev/null)}
    if [ -n "$TOOLCHAIN_HOME" ] && [ -f "$TOOLCHAIN_HOME/cargo-home/bin/cargo" ]; then
        RUSTUP_HOME="$TOOLCHAIN_HOME/rustup"
        CARGO_HOME="$TOOLCHAIN_HOME/cargo-home"
        PATH="$CARGO_HOME/bin:$PATH"
        export RUSTUP_HOME CARGO_HOME PATH
    fi
fi

CC=${CC:-cc}
PY=${PY:-python3}
JDI=${JDI:-$root/../jdi}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

run() {
    name=$1
    shift
    echo "== $name =="
    if ! (cd "$work" && "$@") >"$work/out.log" 2>&1; then
        cat "$work/out.log"
        echo "the example $name failed" >&2
        exit 1
    fi
    tail -n 3 "$work/out.log"
}

echo "== building the library, the examples and the C library (release) =="
(cd "$root" && cargo build --release -p jdai --examples -p jdai-ffi)

for e in hello_jdata arrays records; do
    run "rust/$e.rs" "$root/target/release/examples/$e"
done

for std in c99 c11; do
    $CC -std=$std -O1 -o "$work/hello_jdata_$std" "$here/c/hello_jdata.c" \
        -I "$root/crates/jdai-ffi/include" "$root/target/release/libjdai.a" \
        -llzma -lpthread -ldl -lm
    run "c/hello_jdata.c ($std)" "$work/hello_jdata_$std"
done

if command -v "$PY" >/dev/null 2>&1 && "$PY" -c "import numpy" 2>/dev/null; then
    (cd "$root" && cargo build --release -p jdai-python)
    mkdir -p "$work/py"
    for so in libjdai_python.so libjdai_python.dylib; do
        if [ -f "$root/target/release/$so" ]; then
            cp "$root/target/release/$so" "$work/py/jdai.so"
        fi
    done
    for e in hello_jdai arrays tables; do
        run "python/$e.py" env PYTHONPATH="$work/py" "$PY" "$here/python/$e.py"
    done
else
    echo "== no $PY with numpy: skipping the Python examples =="
fi

if [ ! -f "$JDI/bindings/fortran/jdai.f90" ]; then
    echo "== no C++ Fortran module at $JDI/bindings/fortran: skipping the Fortran example =="
elif ! command -v gfortran >/dev/null 2>&1; then
    echo "== no gfortran on PATH: skipping the Fortran example =="
else
    (cd "$work" && gfortran -O1 -o hello_jdata_f "$JDI/bindings/fortran/jdai.f90" \
        "$here/fortran/hello_jdata.f90" "$root/target/release/libjdai.a" \
        -llzma -lpthread -ldl -lm)
    run "fortran/hello_jdata.f90" "$work/hello_jdata_f"
fi

echo "== all examples ran =="
