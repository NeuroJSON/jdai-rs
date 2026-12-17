#!/bin/sh
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# Build jdai-wasm for wasm32, generate its nodejs glue with wasm-bindgen, write
# the chunked fixtures with a native jdaiconv, and run the end-to-end pool test
# (pool-e2e.mjs) against the real module:
#
#   sh crates/jdai-wasm/js/test/run_wasm_e2e.sh
#
# This is the wasm counterpart of `make wasm-test` (which runs the pool's
# mechanics against a stand-in on any Node.js). The real module's generated glue
# needs Node 14 or later, so the test is skipped — not failed — when the Node on
# PATH (or $NODE) is older, when the wasm32 target, the wasm-bindgen CLI or
# python3 is missing, or when there is no C toolchain to build with. Set NODE to
# a newer Node to run it here, e.g. NODE=/path/to/node20/bin/node.
#
# Prerequisites: cargo on PATH (or TOOLCHAIN_HOME set, as the Makefile does), the
# wasm32-unknown-unknown target, the wasm-bindgen CLI matching the crate's
# wasm-bindgen version, python3, and Node >= 14.
set -e

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)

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

NODE=${NODE:-node}
skip() { echo "== $1: skipping the end-to-end pool test =="; exit 0; }

command -v "$NODE" >/dev/null 2>&1 || skip "no Node at '$NODE'"
# the generated glue uses optional chaining and a multi-value wasm return: 14+
node_major=$("$NODE" -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)
[ "$node_major" -ge 14 ] 2>/dev/null || skip "'$NODE' is Node $node_major, the module needs >= 14"

rustup target list --installed 2>/dev/null | grep -q wasm32-unknown-unknown ||
    skip "the wasm32-unknown-unknown target is not installed"
command -v wasm-bindgen >/dev/null 2>&1 || skip "the wasm-bindgen CLI is not on PATH"
command -v python3 >/dev/null 2>&1 || skip "python3 is not on PATH"

echo "== building jdai-wasm for wasm32 (release) =="
(cd "$root" && cargo build -p jdai-wasm --target wasm32-unknown-unknown --release)

echo "== generating the nodejs glue with wasm-bindgen =="
rm -rf "$root/crates/jdai-wasm/dist"
mkdir -p "$root/crates/jdai-wasm/dist"
wasm-bindgen --target nodejs \
    "$root/target/wasm32-unknown-unknown/release/jdai_wasm.wasm" \
    --out-dir "$root/crates/jdai-wasm/dist"

echo "== building jdaiconv (release) =="
(cd "$root" && cargo build --release -p jdaiconv)

echo "== writing the chunked fixtures =="
sh "$here/make_fixtures.sh" "$root/target/release/jdaiconv" "$root/target/wasm-e2e"

echo "== running the end-to-end pool test =="
"$NODE" "$here/pool-e2e.mjs" "$root/target/wasm-e2e"