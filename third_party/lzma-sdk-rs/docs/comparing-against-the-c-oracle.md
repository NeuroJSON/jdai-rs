# Comparing against the C oracle

This crate's reason to exist is that [`encode`] is **byte-identical** to the
7-zip LZMA SDK's C `LzmaEnc_MemEncode`. That guarantee is verified against the
real C encoder — but the C is **not** vendored into this repository. This keeps
the crate pure Rust with **zero dependencies** (runtime *and* build): a consumer
compiles no C and pulls in no `cc`/toolchain crates.

This document is the reproducible procedure for re-establishing the differential
rig whenever you need to confirm (or re-confirm) bit-exactness — after touching
the encoder, the match finder, the price tables, or when retargeting a new SDK
release. It is self-contained: the `build.rs`, the FFI shim, and the test harness
below are everything the rig needs.

> The rig used to live in-tree (feature `cref` + `cref/`). If you'd rather copy it
> back wholesale than retype it, check it out from history:
> `git log --all --oneline -- cref/ build.rs tests/cref.rs`.

## Success criterion

For every input, with the same properties:

```
lzma_sdk_rs::encode(input, props)  ==  LzmaEnc_MemEncode(..., writeEndMark = 0, ...)
```

byte-for-byte. The output is a **raw** LZMA stream — no 13-byte `.lzma` header and
no end-of-stream marker. The 5 decoder property bytes are produced separately and
must equal `LzmaEnc_WriteProperties`:

```
lzma_sdk_rs::decoder_props(props)  ==  LzmaEnc_WriteProperties(...)
```

## Step 1 — get the oracle (7-zip LZMA SDK 23.01)

The version matters: a different SDK release is a different encoder and will not be
byte-identical. This crate targets **23.01** (2023-06-20, public domain, Igor
Pavlov).

Sources:

- The official SDK: <https://7-zip.org/sdk.html> (download 23.01).
- Or any checkout that bundles it, e.g. MAME's `3rdparty/lzma/C/`.

You need only the single-threaded encode + decode subset:

```
LzmaEnc.c  LzFind.c  LzFindOpt.c  LzmaDec.c  CpuArch.c  Alloc.c
+ their headers (Precomp.h, 7zTypes.h, Compiler.h, CpuArch.h, LzFind.h,
  LzmaEnc.h, LzmaDec.h, LzHash.h, 7zWindows.h, 7zVersion.h)
```

Point an environment variable at that directory:

```sh
export LZMA_SDK_C_DIR=/path/to/lzma/C        # contains LzmaEnc.c
```

## Step 2 — settings the comparison must use

CHD calls `LzmaEncProps_Init`, sets `level = 8` and `reduceSize = hunkbytes`, then
`LzmaEncProps_Normalize`. After normalization (level 8):

| Field | Value |
| --- | --- |
| `dictSize` | `min(1<<26, reduceSize)`, floored at 4096 |
| `lc` / `lp` / `pb` | `3` / `0` / `2` |
| `fb` (fast bytes) | `64` |
| `mc` (match cycles) | `48` |
| algo / btMode / numHashBytes | optimal / binary-tree / `4` → **BT4** |

`LzmaProps::for_level(8, reduce)` and `LzmaProps::chd_for_hunk(hunk)` reproduce
exactly this; the oracle shim below takes `level` + `reduceSize` and runs the same
`Init`/`Normalize`, so both sides stay in lock-step.

## Method A — in-tree FFI rig (recommended)

Compile the C with `cc` behind an off-by-default feature and call it over FFI, so
`cargo test --features cref` diffs the two encoders live. Needs a C compiler
(`cc` finds gcc/clang/MSVC).

### `Cargo.toml`

```toml
[features]
cref = ["dep:cc"]          # off by default → no C, no cc, for normal builds

[build-dependencies]
cc = { version = "1", optional = true }
```

### `build.rs`

```rust
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "cref")]
    cref::build();
}

#[cfg(feature = "cref")]
mod cref {
    use std::path::PathBuf;
    pub fn build() {
        println!("cargo:rerun-if-changed=cref/shim.c");
        println!("cargo:rerun-if-env-changed=LZMA_SDK_C_DIR");
        let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
        // Set LZMA_SDK_C_DIR to the directory containing LzmaEnc.c.
        let c_dir = PathBuf::from(
            std::env::var("LZMA_SDK_C_DIR")
                .expect("set LZMA_SDK_C_DIR to the 7-zip LZMA SDK C directory"),
        );
        // Re-export it so the test harness can read real-data fixtures from there.
        println!("cargo:rustc-env=LZMA_SDK_C_DIR={}", c_dir.display());
        cc::Build::new()
            .include(&c_dir)
            .define("Z7_ST", None) // single-threaded: drop the LzFindMt.* paths
            .warnings(false)
            .file(manifest.join("cref").join("shim.c"))
            .file(c_dir.join("LzmaEnc.c"))
            .file(c_dir.join("LzFind.c"))
            .file(c_dir.join("LzFindOpt.c"))
            .file(c_dir.join("LzmaDec.c"))
            .file(c_dir.join("CpuArch.c"))
            .file(c_dir.join("Alloc.c"))
            .compile("lzma_sdk_cref");
    }
}
```

### `cref/shim.c`

A thin wrapper exposing encode / props / decode with a plain `malloc` allocator.
Declarations come first (C89-clean, so MSVC is happy).

```c
/* cref/shim.c — minimal FFI over the 7-zip LZMA SDK for differential testing. */
#include <stdlib.h>
#include "LzmaEnc.h"
#include "LzmaDec.h"

static void *shim_alloc(ISzAllocPtr p, size_t size) { (void)p; return malloc(size); }
static void  shim_free (ISzAllocPtr p, void *addr)  { (void)p; free(addr); }
static const ISzAlloc g_alloc = { shim_alloc, shim_free };

static void shim_set_props(CLzmaEncProps *props, int level, unsigned reduce_size) {
    LzmaEncProps_Init(props);
    props->level = level;
    props->reduceSize = reduce_size;          /* CHD: hunk size */
    LzmaEncProps_Normalize(props);
}

/* Raw LZMA stream (no header, no end marker) — the LzmaEnc_MemEncode contract. */
int lzma_sdk_rs_cref_encode(const unsigned char *src, size_t src_len,
                            unsigned char *dst, size_t *dst_len,
                            int level, unsigned reduce_size) {
    CLzmaEncProps props;
    CLzmaEncHandle enc;
    SRes res;
    SizeT out_len;
    shim_set_props(&props, level, reduce_size);
    enc = LzmaEnc_Create(&g_alloc);
    if (!enc) return SZ_ERROR_MEM;
    res = LzmaEnc_SetProps(enc, &props);
    if (res == SZ_OK) {
        out_len = *dst_len;
        res = LzmaEnc_MemEncode(enc, dst, &out_len, src, src_len,
                                /*writeEndMark=*/0, NULL, &g_alloc, &g_alloc);
        *dst_len = out_len;
    }
    LzmaEnc_Destroy(enc, &g_alloc, &g_alloc);
    return res;
}

/* The 5 decoder property bytes (LzmaEnc_WriteProperties). */
int lzma_sdk_rs_cref_props(unsigned char props5[5], int level, unsigned reduce_size) {
    CLzmaEncProps props;
    CLzmaEncHandle enc;
    SRes res;
    SizeT size = 5;
    shim_set_props(&props, level, reduce_size);
    enc = LzmaEnc_Create(&g_alloc);
    if (!enc) return SZ_ERROR_MEM;
    res = LzmaEnc_SetProps(enc, &props);
    if (res == SZ_OK) res = LzmaEnc_WriteProperties(enc, props5, &size);
    LzmaEnc_Destroy(enc, &g_alloc, &g_alloc);
    return res;
}

/* Decode a raw stream of known output length, for round-trip cross-checks. */
int lzma_sdk_rs_cref_decode(const unsigned char *src, size_t src_len,
                            unsigned char *dst, size_t out_len,
                            const unsigned char props5[5]) {
    SizeT dest_len = out_len;
    SizeT in_len = src_len;
    ELzmaStatus status;
    return LzmaDecode(dst, &dest_len, src, &in_len, props5, LZMA_PROPS_SIZE,
                      LZMA_FINISH_END, &status, &g_alloc);
}
```

### `tests/cref.rs`

Declare the externs and assert parity. Sketch (gate the whole file on the
feature):

```rust
#![cfg(feature = "cref")]
use lzma_sdk_rs::{LzmaProps, decoder_props, encode};

unsafe extern "C" {
    fn lzma_sdk_rs_cref_encode(src: *const u8, n: usize, dst: *mut u8,
                               dn: *mut usize, level: i32, reduce: u32) -> i32;
    fn lzma_sdk_rs_cref_props(props5: *mut u8, level: i32, reduce: u32) -> i32;
    fn lzma_sdk_rs_cref_decode(src: *const u8, n: usize, dst: *mut u8,
                               out: usize, props5: *const u8) -> i32;
}

fn c_encode(input: &[u8], level: i32, reduce: u32) -> Vec<u8> {
    let mut dst = vec![0u8; input.len() + input.len() / 2 + 4096];
    let mut n = dst.len();
    let r = unsafe {
        lzma_sdk_rs_cref_encode(input.as_ptr(), input.len(), dst.as_mut_ptr(),
                                &mut n, level, reduce)
    };
    assert_eq!(r, 0);
    dst.truncate(n);
    dst
}

#[test]
fn rust_encode_matches_c() {
    for input in corpus() {                 // zeros, text, random, CHD hunks, …
        let reduce = (input.len() as u32).max(1);
        let props = LzmaProps::for_level(8, reduce);
        assert_eq!(encode(&input, &props), c_encode(&input, 8, reduce));
    }
}
```

The committed pure-Rust round-trip corpus lives in
[`src/roundtrip_tests.rs`](../src/roundtrip_tests.rs) — reuse its `corpus()` for
the differential too. Assert all of:

- **encode** — `encode(x, props) == c_encode(x, 8, reduce)` (the headline).
- **decoder_props** — `decoder_props(props) == c_props(8, reduce)` (covers the
  aligned-dictionary subtlety: a 19584-byte hunk encodes a dict of 24576).
- **round-trips** — C decodes the Rust stream, and the Rust decoder decodes the C
  stream (`--features "cref decode"`).
- **real data** — chunk real files at the CHD hunk sizes (4096 / 19584 / 65536)
  and diff each chunk, not just synthetic inputs.

### Run it

```sh
export LZMA_SDK_C_DIR=/path/to/lzma/C
cargo test --features "cref decode"
```

Wire the same command into CI on a runner that has a C compiler to keep the
guarantee live (gcc on Linux, clang on macOS, MSVC on Windows — `cc` finds them).

## Method B — offline gold vectors (no C toolchain in CI)

When you can't run a C compiler where the tests run, generate the expected bytes
once and commit them. [`tests/differential.rs`](../tests/differential.rs) already
loads `tests/gold/<name>.in` + `<name>.lzma` against `tests/gold/manifest.tsv`
(`name<TAB>level<TAB>reduce_size`) and asserts `encode == gold`.

Generate the vectors with a tiny C program linked against the SDK:

```c
/* gen_gold.c — emit dst[0..len] for each input as <name>.lzma */
CLzmaEncProps props; LzmaEncProps_Init(&props);
props.level = 8; props.reduceSize = src_len; LzmaEncProps_Normalize(&props);
CLzmaEncHandle e = LzmaEnc_Create(&g_alloc);
LzmaEnc_SetProps(e, &props);
SizeT dlen = cap;
LzmaEnc_MemEncode(e, dst, &dlen, src, src_len, /*writeEndMark=*/0,
                  NULL, &g_alloc, &g_alloc);
fwrite(dst, 1, dlen, out);          /* commit as tests/gold/<name>.lzma */
```

Then `cargo test --test differential -- --ignored`. Keep vectors small (commit a
few KiB; document how to regenerate large ones).

## Verifying intermediate stages

Byte-exact output is the end-to-end proof, but when a divergence appears it helps
to compare earlier:

- **Match finder** — add `lzma_sdk_rs_cref_matchfinder` to the shim that drives
  `Bt4_MatchFinder_GetMatches` over the input and dumps each position's `(len,
  dist)` pairs; compare against the Rust match finder. (This too was in-tree once
  — see git history for `src/matchfinder/mod.rs`'s `cref_tests`.)
- **Decode to ops** — decode both the Rust and C streams and diff the token
  streams (literal / match / rep): the first differing token localizes the parse
  divergence faster than the first differing byte.

## When retargeting a new SDK release

Bump the vendored/oracle SDK, re-run Method A, and expect *some* divergence:
upstream tweaks to the optimal parser or price tables change the bytes. Re-confirm
byte-exactness, then bump the crate version's minor (the `0.<sdk-digits>.<patch>`
scheme — see `Cargo.toml`).
