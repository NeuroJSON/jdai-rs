# jdai-rs

A safe, fast Rust port of the C++11 [jdai](https://github.com/NeuroJSON/jdai)
library (in `../jdi`, readable): JSON / BJData / UBJSON / MessagePack with JData
annotations, typed N-D arrays, block-parallel compression, and JSON-Mmap files
with partial reads and in-place updates.

## Working rules

- **Incremental commits are mandatory — never skip them.** It is never
  acceptable software engineering practice to accumulate uncommitted work.
  As soon as a unit of work compiles and its tests pass, run the formatter
  and commit it. Do not batch multiple modules/phases into one commit; do
  not leave the working tree dirty "for later". The user explicitly
  requested formatter + incremental commits (2026-12), after a server reboot
  destroyed hours of uncommitted work in `/tmp`. Never repeat that.
- **Durable storage only.** This repo lives on NFS under
  `/drives/bixi1/users/fangq/git/Project/github/jdai-rs` and must never be
  recreated or mirrored as its only copy in ephemeral locations (`/tmp`,
  `$TMPDIR`). If scratch space is needed for building, the repo must already
  be committed on this durable path.
- **Before ending any response or starting long-running/parallel work**
  (subagents, workflows), verify `git status` is clean or the work is
  committed; subagent output must be committed as it lands, not held until
  "the phase is done".
- **The C++ sources in `../jdi` are the reference.** Port each piece
  faithfully: same stream formats (byte-identical where the C++ is), same
  option semantics, same error behaviour. Read the matching `src/*.cpp` /
  `include/jdai/*.hpp` before writing the Rust.
- **Safety:** `jdai` and `jdai-codecs` are `#![forbid(unsafe_code)]`. Keep
  them that way; no `unsafe` in either crate. File I/O uses `std::fs`, and
  read-only file mapping goes through the `jdai-mmap` crate — the workspace's
  one home for `mmap`'s unsafe (`memmap2::MmapOptions::map`), which exposes
  only a safe `MappedFile`. Do not add `unsafe` to `jdai` or `jdai-codecs`.
- **Tests:** write necessary unit tests per phase (correctness first; a
  coverage floor is NOT enforced). Tests verify the behaviour being ported
  (round trips against the C++ fixtures, corner cases from
  `../jdi/tests/test_*.cpp`), as inline `#[cfg(test)] mod tests` blocks.
- **Quality gates before every commit:** `cargo fmt --all`, then
  `cargo clippy --all-targets -- -D warnings` clean, then `cargo test
  --workspace` green. A commit that is not formatter-clean is not a valid
  commit. Run them from the repo root.
- **Toolchain:** system rustc/cargo 1.91.1 is available; set
  `export CARGO_HOME="$TMPDIR/cargo-home"` before any cargo command (the
  registry cache needs a writable dir). `cd` into the repo root first (the
  shell cwd resets between commands). Cargo network access needs
  `allowed_domains: ["crates.io", "static.crates.io", "index.crates.io"]`.
- **Commit style:** `[jdai] <lowercase description>`, and end every commit
  message with `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## Layout

```
crates/jdai/          the library (value model, formats, JData, mmap)
crates/jdai-codecs/   all codecs, pure Rust, no FFI
crates/jdaiconv/      the CLI (port of tools/jdaiconv.cpp)
crates/jdai/tests/reference/   cross-language fixtures (bjdata, python-msgpack, ...)
```

The file layer (`api.rs`: load/save/update/repack/ChunkedArray, `builder.rs`)
and the remaining codecs (lzma/lzip/xz, labelac, YAML) are the remaining
phases; see the plan at
`~/.claude/plans/make-a-plan-kind-graham.md`.