#!/bin/sh
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# Build the jdai Python module (crates/jdai-python) and run its test suite —
# the same tests/python/test_jdai.py jdi's bindings are checked with — against
# it. The suite covers round trips through every format, numpy element types
# and memory orders, zero-copy loading, files and file objects, errors, and the
# jsonlab-written corpus in tests/reference/led-bjdata.
#
# Prerequisites: cargo on PATH (or TOOLCHAIN_HOME set, as the Makefile does),
# python3 with numpy and pytest, and a Python that pyo3 0.29 supports (3.8-3.15;
# the module is built for the python3 that runs this script's pytest).
#
# Usage: sh tests/python/run_py_tests.sh [pytest args...]

set -e

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)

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

PY=${PY:-python3}
build="$root/target/pybind"
mkdir -p "$build"

echo "== building the jdai Python module =="
(cd "$root" && cargo build --release -p jdai-python)

# the cdylib is named jdai_python so its artifact does not collide with
# jdai-ffi's libjdai; Python imports the module as jdai
cp "$root/target/release/libjdai_python.so" "$build/jdai.so"

echo "== running the suite =="
PYTHONPATH="$build${PYTHONPATH:+:$PYTHONPATH}" exec "$PY" -m pytest "$here/test_jdai.py" "$@"