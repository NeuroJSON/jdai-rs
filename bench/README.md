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
and the writers are byte-identical. The timings do not, and the honest picture
is mixed: on a best-of-5 run of one machine, both Release builds, the Rust port
is **slower overall** (total save ≈ 1.9 s against C++'s ≈ 1.2 s, total load
≈ 1.0 s against ≈ 0.7 s), because the zstd and lz4 paths are behind. Case by
case:

**Ahead of C++**

- **zlib saves** — the block-parallel zlibmt is faster in Rust (`rand_big` zlib
  40 vs 48 ms, `smooth_big` 35 vs 47 ms, `int_big` 12 vs 19 ms);
- **MessagePack saves** (35 vs 53 ms);
- **the table and full member reads** — `load` maps the file and reads only the
  located member, so a `.pmat` member read is 0.01 ms against C++'s 0.02 ms,
  and the full `.jmat` load (144 ms) beats C++ (196 ms);
- **the integer load** — `int_big` raw BJData loads in 0.9 ms against C++'s
  1.0 ms, the zero-copy typed-array view doing the work.

**Behind C++** — the gaps that keep the totals behind:

- **zstd and lz4, in both directions** — about 2–4× slower. Both are pure-Rust
  ports of jdai's own coders (the bytes are identical, checked both ways), but
  they do not yet carry the block-parallel threading the C++ side runs on these
  paths, and the lz4 match copy is not yet at the C library's width. This is
  the largest part of the total gap and the next work;
- **JSON + zstd loads** — about 3.5× slower, the zstd decoder above plus the
  JSON text parse;
- **raw BJData saves** — about 3× slower (10 vs 4 ms on `int_big`): the
  serialise path builds the document once more before writing, and the write
  goes through `std::fs`, where the C++ side writes a buffer it already holds.

Two paths that were once behind are now closed: a `.pmat` member read used to
read the whole file with `std::fs` and now maps it (`jdai-mmap`) and touches
only its member (45 ms → 0.01 ms); raw BJData *load* was a few times slower and
the typed-array reader now returns a view into the mapped input when the bytes
need no reversing. lz4 over `zero_big` went from 48 ms to ~4 ms by widening the
match copy; what is left there is the output buffer's page faults, not the copy.