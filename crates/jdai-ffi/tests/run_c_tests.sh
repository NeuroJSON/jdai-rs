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
# Prerequisites: a C compiler (cc), cargo on PATH (or TOOLCHAIN_HOME set, as
# the Makefile does), and liblzma (the xz2 crate's C dependency, which the
# static library does not bundle): `-llzma`.
#
# Usage: sh crates/jdai-ffi/tests/run_c_tests.sh
set -e

here=$(cd "$(dirname "$0")" && pwd)
crate=$(cd "$here/.." && pwd)
root=$(cd "$crate/../.." && pwd)

# the toolchain, as the Makefile resolves it: the system cargo when it can fmt,
# else the workspace toolchain under TOOLCHAIN_HOME
if ! cargo fmt --version >/dev/null 2>&1; then
    TOOLCHAIN_HOME=${TOOLCHAIN_HOME:-/drives/bixi1/users/fangq/scratchpad/claude-6000/jdai-rs-scratch}
    if [ -f "$TOOLCHAIN_HOME/cargo-home/bin/cargo" ]; then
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