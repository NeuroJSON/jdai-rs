# jdai-rs benchmarks

Save and load timings of the Rust port, from a harness that is a port of the C++
[`bench_jdai.cpp`](../../../jdi/bench/bench_jdai.cpp): the same cases, built from
the same random numbers, the same formats, the same "best of a few warm runs"
timing and the same CSV (`case,format,save_s,load_s,bytes`). Run over one folder,
the two harnesses can be compared line for line.

## Run it

    sh bench/parity.sh [repeats]        # jdai-rs, and the C++ bench when ../jdi is there

The script builds `jdai-bench` (release) and — when the C++ checkout and its
built `libjdai.a` are present — `bench_jdai`, runs both over one folder, checks
that the **file sizes match line for line** (the payloads and the writers are
byte-identical), and prints the timings side by side. Settings: `REPEATS`
(default 3), `JDI` the C++ checkout (default `../jdi`), `OUT` the scratch folder
(a RAM disk such as `/dev/shm` keeps the numbers the codecs', not the disk's).

On its own, without the C++ side:

    cargo run --release -p jdai-bench -- [folder] [repeats] [document.json ...]

## The cases

`rand_big` (2048 x 2048 normal doubles, 32 MiB, incompressible), `smooth_big` (a
smooth signal), `zero_big` (zeros), `int_big` (int32 below 10^6, 16 MiB), `small`
(1000 members of 1 x 100 doubles), `nested` (lists and objects), the JSON-Mmap
member reads of a `.pmat` and a `.jmat`, and each JSON document given on the
command line (saved and loaded as a tree). The array cases are written in six
formats: BJData raw, zlib, zstd, lz4, JSON with zstd, and MessagePack.

The random numbers are `std::mt19937_64` and the three distributions the C++
harness uses, ported to Rust in `crates/jdai-bench/src/rng.rs` (the Marsaglia
polar method, `generate_canonical`, the downscaling rejection) and checked
against a dump of the C++ side, so the cases hold the very same bytes.

## What the runs show

The file sizes match the C++ harness on all 40 case/format rows — the payloads
and the writers are byte-identical. The timings are a mixed picture: on a
best-of-5 run of one machine, both Release builds, the Rust port is **still
slower overall** (total save ≈ 2.0 s against C++'s ≈ 1.4 s, total load ≈ 0.9 s
against ≈ 0.7 s), but the gap is no longer spread thin — it is concentrated in
the codecs below, and several paths are now ahead. Case by case:

**Ahead of C++**

- **the member reads** — `load` maps the file and reads only the located
  member, so the `.pmat` and `.jmat` table reads are both ~0 ms, and the full
  `.jmat` load (152 ms) beats C++'s (207 ms). The zero-copy typed-array view
  does the work;
- **zlib saves** — the block-parallel zlibmt is faster in Rust (the six array
  cases total 116 ms against C++'s 140 ms; `rand_big` 44 vs 54, `int_big` 15
  vs 23 ms);
- **MessagePack saves** — 138 ms against 206 ms across the array cases
  (`rand_big` 37 vs 56 ms);
- **the integer raw load** — `int_big` raw BJData loads in 0.9 ms against
  C++'s 1.0 ms, the zero-copy typed-array view doing the work.

**Behind C++** — the gaps that keep the totals behind:

- **zstd and lz4, in both directions** — zstd totals 202 ms save against
  153 ms and 38 ms load against 21 ms; lz4 72 against 28 save and 30 against
  13 load. Both are pure-Rust ports of jdai's own coders (the bytes are
  identical, checked both ways), but they do not yet carry the block-parallel
  threading the C++ side runs on these paths, and the lz4 match copy is not
  yet at the C library's width. This is the largest part of the total gap and
  the next work;
- **JSON + zstd loads** — about 1.5× slower (125 ms against 81 ms across the
  array cases), down from about 3×: a whole JSON read used to parse the
  document twice (once to look for an Mmap table, once for real), and now it
  parses once;
- **the MessagePack load** — 370 ms against 281 ms; the save is ahead but the
  load is not;
- **the raw BJData load of the float arrays** — `rand_big` 5.5 ms against
  C++'s 3.2, `zero_big` 5.5 against 1.3: the bytes are copied into the
  array's own buffer on a load from memory (the mapped-file view path is the
  one that avoids the copy), and the output buffer's page faults show;
- **the member files' full-document saves** — writing a whole `.pmat`/`.jmat`
  is 148 ms against 50 and 276 against 229 ms; the read side above is ahead,
  the write of the entire document is not. A `.jmat` save was about twice the
  C++ one until recently: it formatted every double into a temporary `String`
  and re-parsed it, two allocations and a parse per number. Numbers now go
  straight into the document buffer (stack scratch only), which brought it to
  276 ms. What is left is the document being serialised into a buffer that then
  grows again to hold it beside the table, so the payload is copied two or
  three times over — the `.pmat` gap (a binary document, where formatting was
  never the cost) and part of the `.jmat` one;

Paths that were once further behind are now closed or nearly so. A `.pmat`
member read used to read the whole file with `std::fs` and now maps it
(`jdai-mmap`) and touches only its member (45 ms → ~0 ms). The raw BJData
*save* was about 3× slower — the serialise path built the document once more
before writing — and a top-level native array's payload is now written
straight from the array's memory (C++ `save_bjdata_prefixed`), leaving it
within ~1.3× (6.1 ms against 4.7 on `rand_big`). The zstd *load* gave up much
of its copy by decoding straight from the value's own bytes rather than a
transient one, though the codec itself is still behind (above). lz4 over
`zero_big` went from 48 ms to ~4 ms by widening the match copy; what is left
there is the output buffer's page faults, not the copy.