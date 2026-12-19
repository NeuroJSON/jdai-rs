# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

# jdai-rs is built with Cargo (see README.md); this Makefile formats and checks
# the sources, as the jdi Makefile does for the C++ side, and builds and tests
# the MATLAB/Octave binding:
#   make pretty    cargo fmt --all, in place — run it before every commit
#   make check     the quality gate: fmt --check, clippy -D warnings, tests
#   make coverage  line coverage of the Rust crates (cargo-llvm-cov), and lcov.info
#   make fuzz      cargo fuzz (nightly) on each target of fuzz/ for FUZZ_TIME seconds
#   make matlab    build the jdai_mex MEX (crates/jdai-matlab)
#   make matlab-test  test_jdai.m's nine modes and the UBJSON cross-check
#                     against a jsonlab checkout
#   make examples  build and run examples/ (Rust, C, Python, Fortran)
# The CI's format job runs `make pretty` and fails when it changes anything.
#
# The toolchain: cargo needs the rustfmt and clippy components. The system
# cargo here was built without them, and the home directory is read-only, so
# rustup cannot add them; the workspace toolchain under TOOLCHAIN_HOME has
# them and is used when the plain cargo has no fmt. Point TOOLCHAIN_HOME at
# another toolchain root (a directory with rustup/ and cargo-home/), or set
# RUSTUP_HOME and CARGO_HOME in the environment and put its bin on PATH.

SYSTEM_HAS_FMT := $(shell cargo fmt --version >/dev/null 2>&1 && echo yes)
# A machine's own setting (TOOLCHAIN_HOME = /path) goes in local.mk, which git
# ignores, so the repository carries no machine's paths.
-include local.mk
TOOLCHAIN_HOME ?=
export TOOLCHAIN_HOME
# the Node the wasm-e2e target runs its test with (the module's glue needs >= 14)
NODE ?= node
export NODE

ifneq ($(SYSTEM_HAS_FMT),yes)
  ifneq ($(and $(TOOLCHAIN_HOME),$(wildcard $(TOOLCHAIN_HOME)/cargo-home/bin/cargo)),)
    export RUSTUP_HOME := $(TOOLCHAIN_HOME)/rustup
    export CARGO_HOME := $(TOOLCHAIN_HOME)/cargo-home
    export PATH := $(TOOLCHAIN_HOME)/cargo-home/bin:$(PATH)
  endif
endif

.PHONY: fuzz pretty check fmt clippy test coverage wasm-test wasm-e2e matlab matlab-test examples

pretty:
	cargo fmt --all

fmt:
	cargo fmt --all -- --check

clippy:
	cargo clippy --all-targets -- -D warnings

test:
	cargo test --workspace

# line coverage of the Rust crates (cargo-llvm-cov and the llvm-tools component):
# a summary, and lcov.info for Codecov; the bindings tested from Python, Node.js
# and Octave, and the vendored LZMA SDK, are left out
coverage:
	cargo llvm-cov --workspace --exclude jdai-bench --exclude jdai-python --exclude jdai-wasm \
		--exclude jdai-matlab --ignore-filename-regex 'third_party' --lcov --output-path lcov.info
	@awk -F: '/^LH:/{h+=$$2} /^LF:/{f+=$$2} END{printf "line coverage: %d of %d lines, %.2f%%\n", h, f, 100*h/f}' lcov.info

# the worker pool's tests (crates/jdai-wasm/js/test/pool.mjs): the pool's job
# dispatch, buffer transfer, error and close paths, against a stand-in module so
# they run on any Node.js. The wasm-bindgen module itself needs Node 14+, so its
# decode is covered by the Rust side's tests, not here.
wasm-test:
	node crates/jdai-wasm/js/test/pool.mjs

# the end-to-end pool test against the real WebAssembly module (crates/jdai-wasm/
# js/test/run_wasm_e2e.sh): build jdai-wasm for wasm32, generate its nodejs glue
# with wasm-bindgen, write the chunked fixtures with a native jdaiconv, and read
# the tiles of chunked arrays through the worker pool. The real module's glue
# needs Node 14+, so the target skips — not fails — on an older Node; set NODE to
# a newer one to run it, e.g. make wasm-e2e NODE=/path/to/node20/bin/node.
wasm-e2e:
	sh crates/jdai-wasm/js/test/run_wasm_e2e.sh

check: fmt clippy test

# the examples in examples/: Rust, C (C99 and C11), Python (when numpy is there)
# and Fortran (when gfortran and a jdi checkout, JDI=, are there)
examples:
	sh examples/run_examples.sh

# the MATLAB/Octave binding (crates/jdai-matlab): the MEX behind jsonlab's
# loadbj/savebj and the rest, built from the Rust crate with the host's own mex.h
#   make matlab       build jdai_mex — with MATLAB's mex when MATLAB is found,
#                     else with Octave's mkoctfile (MATLAB=/OCTAVE= to point
#                     elsewhere; a MATLAB that cannot run falls back to Octave)
#   make matlab-test  run jdi's test_jdai.m in Octave for all nine modes against
#                     a jsonlab checkout, plus the UBJSON cross-check, failing
#                     when any mode reports a difference (JSONLAB=/JDAI_CPP= to
#                     point at the checkouts; JDAI_CPP_MEX= a C++ jdai_mex for
#                     the cross-check to compare the Rust MEX against)
JSONLAB ?= ../jsonlab
JDAI_CPP ?= ../jdi
JDAI_CPP_MEX ?=
OCTAVE ?= octave
MATLAB ?= matlab

matlab:
	sh crates/jdai-matlab/matlab/build_mex.sh

matlab-test: matlab
	JSONLAB=$(JSONLAB) JDAI_CPP=$(JDAI_CPP) JDAI_CPP_MEX=$(JDAI_CPP_MEX) OCTAVE=$(OCTAVE) \
		sh crates/jdai-matlab/matlab/run_mex_tests.sh

# cargo fuzz (nightly and cargo-fuzz): each target for FUZZ_TIME seconds; a
# crash, a leak or a hang is written to fuzz/artifacts/<target>/ and fails
FUZZ_TIME ?= 60
fuzz:
	cd fuzz && for t in $$(cargo +nightly fuzz list); do \
		cargo +nightly fuzz run --target $$(rustc +nightly -vV | sed -n "s/^host: //p") $$t -- -max_total_time=$(FUZZ_TIME) -rss_limit_mb=2048 -timeout=10 || exit 1; \
	done
