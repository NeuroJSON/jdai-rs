# jdai-rs benchmarks

Save and load timings of the Rust port, from a harness that is a port of the C++
[`bench_jdai.cpp`](https://github.com/NeuroJSON/jdai/blob/main/bench/bench_jdai.cpp): the same cases, built from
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
and the writers are byte-identical. On a best-of-5 run of
0.2.3 of both on one machine (16 cores, files in `/dev/shm`, both Release builds, 2026-12-26), the Rust
port saves faster, 0.94 s in total against C++'s 1.19 s, and loads as fast, 0.72 s each. The
array cases by format, summed over the six cases (save | load, C++ / Rust, ms):

| format      | save C++ | save Rust | load C++ | load Rust |
|-------------|---------:|----------:|---------:|----------:|
| BJData raw  |     10.0 |      10.2 |      7.0 |       4.4 |
| zlib        |    119.0 |      67.6 |     41.8 |      37.9 |
| zstd        |     81.4 |      65.7 |     18.9 |      17.5 |
| lz4         |     23.7 |      25.4 |     13.8 |       7.9 |
| JSON + zstd |    213.3 |     146.4 |     82.0 |      68.0 |
| MessagePack |    214.1 |      97.4 |    315.1 |     363.6 |

The member files: a `.pmat` of eight 32 MiB arrays saves in 40.2 ms (C++
42.1) and loads whole in 22.9 ms (28.3); the `.jmat` saves in 224 ms (223) and
loads whole in 193 ms (212); a one-member read through the table is ~0 ms in
both.

**Still behind C++**

- **MessagePack loads** (364 against 315 ms), about 15%;
- **arrays of zeros**: `zero_big` loads in 1.9 against 1.0 ms with zlib, and 1.8
  against 0.6 ms with zstd;
- **lz4 saves**, by a few percent (25.4 against 23.7 ms).

**What closed the gap** (2026-12-13; each change is its own commit, with the
before and after numbers in its message)

- large arrays (4 MiB and up) in huge pages when the kernel has them, their
  pages faulted in and copied on jdai's threads, and the mapping a dropped
  array leaves reused for the next (C++ `allocate_bytes`, and what glibc's
  malloc does for C++);
- the thread count asked once, not on every call (`available_parallelism`
  reads the cgroup files each time); no thread started for a single zstd
  frame or a single zlib piece;
- BJData saves written in pieces, the payloads straight from the arrays'
  memory (C++ `save_bjdata_prefixed`), and no copy of an array before it is
  compressed;
- a plain BJData load reuses the parse that looks for a JSON-Mmap table;
  locator paths are built only when a table is recorded;
- JSON strings borrowed from the text when they hold no escape and scanned 8
  bytes at a time, in both directions; Base64 kept as bytes;
- per-element work batched: MessagePack's big-endian reads, the conversion of
  a list of numbers, the shortest-digit read-back of every JSON double;
- codec inner loops: no heap allocation per inflate match step, a fixed-size
  Huffman table, the bit reader in locals, one hash per zstd position.

The Rust harness used to time the removal of the old file inside each save;
the C++ harness removes it before its timer starts, and so does the Rust one
now.
