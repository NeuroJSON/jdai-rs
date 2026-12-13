# ROADMAP

Build-out progress for the byte-exact LZMA SDK 23.01 encoder port. See
[`CLAUDE.md`](CLAUDE.md) for architecture and bit-exactness hazards.

Legend: `[ ]` todo · `[~]` in progress · `[x]` done & verified

## Verification (against the C oracle)

Byte-exactness was proven with a live FFI differential rig — the C SDK compiled
via `cc` + a shim, asserting `encode == LzmaEnc_MemEncode` across the corpus,
`decoder_props == LzmaEnc_WriteProperties`, and match lists ==
`Bt4_MatchFinder_GetMatches`. That rig has since been **removed from the repo** to
keep it pure Rust / zero-dependency; the full reproducible procedure is in
[`docs/comparing-against-the-c-oracle.md`](docs/comparing-against-the-c-oracle.md).
In-tree, [`src/roundtrip_tests.rs`](src/roundtrip_tests.rs) runs the corpus through
`decode_raw(encode(x)) == x` on every `cargo test`.

## L0 — Range coder ✅

- [x] `RangeEncoder`: encode_bit / direct / tree / reverse-tree, 5× flush.
- [x] Empty-stream flush anchor (`[0,0,0,0,0]`).
- [x] Confirmed byte-exact end-to-end (via L3's differential test).

## L1 — Decoder + encoder symbol coding

- [x] Port `LzmaDec` (`decoder.rs`) — **verified** decoding real C streams across
      the corpus (`rust_decode_matches_c_reference`). Validates the shared model:
      range decode, literal/matched-literal, length, distance (SpecPos/align), rep
      handling, state machine.
- [x] Encoder probability model state (all prob arrays) + init to `PROB_INIT_VALUE`.
- [x] Encoder symbol layer: literal, matched-literal, length, distance (pos-slot /
      SpecPos / direct / align), new match, rep0-3 — each the inverse of a verified
      decode path.
- [x] Round-trip: `decode_raw(encode(x)) == x` (pure Rust) **and** C decodes the
      Rust output. Driven by a greedy parser (valid, **not** byte-exact yet).

## L2 — BT4 match finder ✅

- [x] In-memory buffer (full input; CHD data fits one cyclic buffer, no streaming
      window / normalization needed). `pos` starts at 1.
- [x] 2/3/4-byte CRC rolling hash (`hash.rs` + CRC table).
- [x] BT4 `GetMatches` (`GetMatchesSpec1` tree walk, cutValue=48) + `Skip`.
- [x] **Verified byte-exact vs C**: match lists identical to
      `Bt4_MatchFinder_GetMatches` across the corpus (via a vtable shim over the C
      match finder — see `docs/comparing-against-the-c-oracle.md`).

## L3 — Optimal parser ✅

- [x] Price models: literal, length, distance, align; periodic rebuilds on the
      exact C cadence (`matchPriceCount >= 64`, `repLenEncCounter <= 0`).
- [x] `GetOptimum` DP + `Backward` backtrace + `ReadMatchDistances` (strict `<`
      tie-breaks; LIT:REP0 / REP:LIT:REP0 / MATCH:LIT:REP0 lookaheads).
- [x] **Byte-exact vs `LzmaEnc_MemEncode`** (`rust_encode_matches_c_reference`).

## L4 — Full corpus byte-exact ✅

- [x] Byte-exact across the corpus: empty/1/2-byte, zeros, 0xFF runs, text,
      abc-period, counter, random, mixed, noisy — including inputs >64 KiB that
      trigger the price-rebuild cadence and the `kNumOpts` overflow path.
- [x] CHD hunk sizes covered (4096, 19584, 65536).
- [x] Decoder round-trips the whole corpus (pure-Rust + C cross-check).
- [x] Real-data differential: the vendored C sources chunked at CHD hunk sizes,
      diffed live vs C (`rust_encode_matches_c_on_real_data`).

## L5 — Polish & publish

- [x] Removed `#![allow(dead_code)]`; pruned dead items; `cargo clippy` clean.
- [x] `cargo doc --no-deps` clean; `cargo fmt` applied.
- [x] Version `0.2301.0` (scheme `0.<sdk-digits>.<patch>`); `repository` set.
- [x] CI + crates.io publish pipeline wired; dry-run publish green on 3 OSes.
- [x] Name `lzma-sdk-rs` confirmed free on crates.io.
- [ ] `cargo publish` for real (needs the `CARGO_REGISTRY_TOKEN` secret, then
      dispatch the publish workflow with `dry_run: false`).

---

## Session log

- 2026-06-15: Scaffold complete (props/state/price/rangecoder done & tested,
  edition 2024, zero deps). Starting the verification rig.
- 2026-06-15: Differential rig live — vendored C builds via `cc`/MSVC, C
  round-trips pass, `decoder_props` confirmed byte-exact vs C.
- 2026-06-15: Decoder (`decoder.rs`) ported and verified decoding real C streams
  across the corpus. Shared probability model proven correct.
- 2026-06-15: Encoder symbol layer done (`encoder.rs`), driven by a greedy parser.
  Verified by round-trip through both the Rust and C decoders.
- 2026-06-15: BT4 match finder done (`matchfinder/`), verified byte-exact vs C's
  Bt4_MatchFinder_GetMatches across the corpus.
- 2026-06-15: **L3 + L4 done — the encoder is byte-exact with LzmaEnc_MemEncode**
  across a broad corpus (`optimum.rs` + `optimum_dp.rs`). Price tables, GetOptimum
  DP, Backward, and the CodeOneBlock loop ported faithfully. Bug found & fixed:
  the DP's `reps` must persist across iterations (len==1 steps leave them
  unchanged).
- 2026-06-15: **L5 done — publish-ready.** Real-data differential added; dead code
  removed; clippy/doc/fmt clean; version 0.1.0. Only crates.io name check + repo
  URL remain (need human input). The port is complete.
- 2026-06-16: Wired the CI + crates.io publish pipeline (mirrors
  libzstd-bitexact-rs); pushed to GitHub; dry-run publish green on all 3 OSes.
  Made `cc` an optional build-dep, then **removed the C oracle from the repo
  entirely** — vendored C, FFI shim, `build.rs`, the `cc` dep, and the `cref`
  feature. Byte-exactness is now verified out-of-tree per
  `docs/comparing-against-the-c-oracle.md`; in-tree coverage is the pure-Rust
  round-trip corpus (`src/roundtrip_tests.rs`). Crate is zero-dependency (runtime
  *and* build): `cargo tree -e all` shows only the crate.
