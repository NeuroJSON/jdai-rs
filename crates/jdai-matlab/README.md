# jdai-matlab

The MATLAB/Octave binding: the `jdai_mex` MEX file behind jsonlab's
`loadbj` / `loadubjson` / `loadjson` / `loadyaml` / `loadmsgpack` / `savebj` /
`savejson` / `saveyaml` / `savemsgpack` — a port of jdi's
`bindings/matlab/jdai_mex.cpp` over the Rust library.

The MEX is a Rust static library (`libjdai_matlab.a`) behind a small C shim
(`shim/jdai_mex.c`) compiled by `mex` (MATLAB) or `mkoctfile` (Octave) against
the host's own `mex.h`. No MEX API is used from Rust: the symbol versioning and
the complex-array layout come from the host's header. The `unsafe` code is in
`src/ffi.rs` (the C-ABI boundary) and where the writers read the shim's structs
(`src/save.rs`, `jsonsave.rs`, `msgpacksave.rs`, `yamlsave.rs`) — `jdai` itself
stays `#![forbid(unsafe_code)]`. Panics at the boundary are caught and raised as
`jdai:panic`; a value or option the gateway leaves to jsonlab's own code raises
`jdai:unsupported` (see below).

## Build

```sh
make matlab          # from the repository root
```

builds `jdai_mex` with MATLAB's `mex` when MATLAB is on the path, and with
Octave's `mkoctfile` otherwise (`MATLAB=` / `OCTAVE=` point elsewhere; a MATLAB
that cannot run — no licence, a broken install — falls back to Octave when
Octave is there). Or, from this folder:

```sh
octave --eval "make_jdai"        # or: matlab -batch "addpath(pwd); make_jdai"
```

`make_jdai` builds the Rust static library (`cargo build --release -p
jdai-matlab`) and links the shim against it; the result (`jdai_mex.mex` in
Octave, `jdai_mex.mexa64` / `.mexw64` / `.mexmaci64` in MATLAB) goes next to
`make_jdai.m` and `jdai.m`, in this folder. Set `TOOLCHAIN_HOME` to a
toolchain root (a directory with `rustup/` and `cargo-home/`) when the cargo on
`PATH` cannot build.

## Test

```sh
make matlab-test JSONLAB=/path/to/jsonlab JDAI_CPP=/path/to/jdi
```

runs jdi's `test_jdai.m` in Octave for all nine modes (`loadbj`, `loadjson`,
`mmap`, `loadmsgpack`, `loadyaml`, `savebj`, `savejson`, `savemsgpack`,
`saveyaml`), each in its own Octave process, and fails when any mode reports a
difference. (`test_jdai.m` has no `loadubjson` mode — an unknown mode falls
through to its `loadbj` cases.) UBJSON reading is checked instead by
`ubjson_check.sh`, which it runs at the end: the reference JSON files are read
with jsonlab's `.m` code, written as UBJSON (plain and zlib-compressed), and
read back with `jdai_mex('loadubjson')` and with `loadubjson.m` — the two must
agree, except for the known differences recorded in the script (jsonlab's own:
for big-endian input its element-by-element parser returns flat typed arrays
as columns where the writer stored rows). With `JDAI_CPP_MEX=/path/to/jdai_mex`
(the C++ gateway's MEX), that check also runs the C++ MEX over the same files
and requires it to agree with the Rust MEX. The MEX under test is the one
`make matlab` built; the `.m` reference is the jsonlab checkout; `test_jdai.m`
and the reference data come from the jdai checkout, whose folder layout is
copied into a temporary directory (the checkouts stay read-only).

## How jsonlab picks it up

jsonlab's readers and writers carry a `Backend` option (`'auto'` by default):
when a `jdai_mex` is on the path, `loadbj.m` dispatches to `jdai.loadbj` — the
`jdai` classdef in this folder — and the MEX does the work; `Backend='mex'`
requires the MEX, `Backend='m'` never uses it. Put this folder (with jsonlab)
on the path and every format uses the compiled backend:

```matlab
addpath('/path/to/jsonlab');
addpath('/path/to/jdai-rs/crates/jdai-matlab/matlab');
data = loadbj('file.bjd');
```

## The `jdai:unsupported` fallback

An option or a value the C++ gateway leaves to jsonlab's own `.m` code — a
compression list, a `containers.Map`, a format the gateway refuses — makes the
MEX raise `jdai:unsupported`, and jsonlab's `.m` code takes the input over and
gives the same result. The fallback is part of the interface the C++ gateway
shares: jdi's `jdai.m` and `test_jdai.m` run against this MEX unchanged.

## Status

Verified under GNU Octave: the nine `test_jdai.m` modes match the C++ gateway's
results input by input (the documented "known differences" are jsonlab's own,
shared with the C++ gateway), and the UBJSON cross-check has the Rust MEX
agreeing with the C++ MEX on all 92 generated files (the 12 files where jsonlab's
`.m` reader differs are recorded in `ubjson_check.sh`). **MATLAB itself is not
yet tested** — the build and `test_jdai.m` still need a run under a licensed
MATLAB.

## License

Dual-licensed under BSD-3-Clause or GPL-3.0-or-later, like jdai: see
`LICENSE_BSD.txt` and `LICENSE_GPLv3.txt` at the repository root.