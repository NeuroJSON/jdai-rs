#!/bin/sh
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# Build jdai-rs's C library and run its C interface tests against it. These
# tests exercise the C ABI through a real C compiler — the one check that the
# `repr(C)` structs and the exported symbols match what a C caller (numpy,
# PyTorch, the jdi test suite, ...) sees; the Rust unit tests in src/ use
# Rust's own view of the structs.
#
# Then the C++ jdai repository's Fortran binding test (bindings/fortran) is
# built against the release static library and run: it round trips complex
# matrices through jdai_save_with, which is how the complex-array copy bug in
# jdai_new_ndarray was caught. It is skipped when the sibling C++ checkout
# (JDI, default ../jdi) or gfortran is missing; when it runs, all 97 of its
# checks must pass.
#
# Prerequisites: a C compiler (cc), cargo on PATH (or TOOLCHAIN_HOME set, as
# the Makefile does), and liblzma (the xz2 crate's C dependency, which the
# static library does not bundle): `-llzma`. The Fortran test additionally
# needs gfortran and the jdi checkout.
#
# Usage: sh crates/jdai-ffi/tests/run_c_tests.sh
set -e

here=$(cd "$(dirname "$0")" && pwd)
crate=$(cd "$here/.." && pwd)
root=$(cd "$crate/../.." && pwd)

# the toolchain, as the Makefile resolves it: the system cargo when it can fmt,
# else the workspace toolchain under TOOLCHAIN_HOME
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
bin="$root/target/debug/test_dlpack_c"

echo "== building the jdai static library =="
(cd "$root" && cargo build -p jdai-ffi)

echo "== compiling $here/test_dlpack.c =="
# shellcheck disable=SC2086
$CC -O1 -o "$bin" "$here/test_dlpack.c" \
    -I "$crate/third_party/dlpack/include" \
    -I "$crate/include" \
    "$root/target/debug/libjdai.a" \
    -llzma -lpthread -ldl -lm

echo "== running =="
"$bin"

# ---- the C++ repository's C interface tests (test_capi.c; test_capi_jdata.c as
# C99 and C11), against the debug library: the same header and the same checks
# as the C++ library passes, so a difference in behavior shows here
JDI=${JDI:-$root/../jdi}

if [ ! -f "$JDI/tests/test_capi.c" ] || [ ! -f "$JDI/include/jdai/jdai.h" ]; then
    echo "== no C++ C interface tests at $JDI/tests: skipping =="
else
    cdir=$(mktemp -d)
    for t in test_capi:99 test_capi_jdata:99 test_capi_jdata:11; do
        src=${t%%:*}
        std=${t##*:}
        echo "== building C++'s $src.c (C$std) against target/debug/libjdai.a =="
        # shellcheck disable=SC2086
        $CC -std=c$std -O1 -I"$JDI/include" -o "$cdir/$src" "$JDI/tests/$src.c" \
            "$root/target/debug/libjdai.a" -llzma -lpthread -ldl -lm
        out=$(cd "$cdir" && "./$src") || {
            echo "$out"
            echo "$src (C$std) failed" >&2
            exit 1
        }
        echo "$out"
        case "$out" in
            *" 0 failed checks"*) ;;
            *)
                echo "$src (C$std) did not report 0 failed checks" >&2
                exit 1
                ;;
        esac
    done
    rm -rf "${cdir:?}"
fi

# ---- the C++ repository's Fortran binding test, against the release library.
# It round trips complex matrices through jdai_save_with (whose keep_order
# default keeps the column-major memory), which is how jdai_new_ndarray's
# complex copy bug was caught: 94 of 97 before the fix, 97 of 97 after.
echo "== building the release static library (for the Fortran test) =="
(cd "$root" && cargo build --release -p jdai-ffi)

if [ ! -f "$JDI/bindings/fortran/jdai.f90" ] || [ ! -f "$JDI/bindings/fortran/test_jdai_fortran.f90" ]; then
    echo "== no C++ Fortran binding at $JDI/bindings/fortran: skipping =="
elif ! command -v gfortran >/dev/null 2>&1; then
    echo "== no gfortran on PATH: skipping the Fortran binding test =="
else
    echo "== building C++'s Fortran test against target/release/libjdai.a =="
    # the test writes jdai_fortran_test.json/.jdb/_z.json to its cwd: run it
    # in a temp directory, and the module file lands there too
    fdir=$(mktemp -d)
    # shellcheck disable=SC2086
    (cd "$fdir" && gfortran -O1 -o test_jdai_fortran \
        "$JDI/bindings/fortran/jdai.f90" \
        "$JDI/bindings/fortran/test_jdai_fortran.f90" \
        "$root/target/release/libjdai.a" \
        -llzma -lpthread -ldl -lm)
    echo "== running the Fortran test =="
    out=$(cd "$fdir" && ./test_jdai_fortran) || {
        echo "$out"
        echo "the Fortran test failed" >&2
        exit 1
    }
    echo "$out"
    case "$out" in
        *"97 of 97"*)
            echo "fortran: 97 of 97 checks passed"
            ;;
        *)
            echo "the Fortran test did not report '97 of 97 checks passed':" >&2
            echo "$out" >&2
            exit 1
            ;;
    esac
    rm -rf "$fdir"
fi