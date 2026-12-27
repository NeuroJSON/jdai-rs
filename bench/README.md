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
and the writers are byte-identical. On the best of 15 runs of
0.3.0 of both on one machine (16 cores, files in `/dev/shm`, both Release builds, 2026-12-27), the Rust
port saves faster, 0.67 s in total against C++'s 0.90 s, and loads as fast, 0.70 s each. The
array cases by format, summed over the six cases (save | load, C++ / Rust, ms):

| format      | save C++ | save Rust | load C++ | load Rust |
|-------------|---------:|----------:|---------:|----------:|
| BJData raw  |      9.7 |       9.7 |      6.2 |       4.9 |
| zlib        |    119.2 |      68.7 |     33.2 |      36.5 |
| zstd        |     76.1 |      64.2 |     12.2 |      13.7 |
| lz4         |     19.3 |      23.6 |      6.5 |       6.4 |
| JSON + zstd |    197.7 |     146.9 |     79.4 |      65.3 |
| MessagePack |    217.5 |      97.9 |    333.6 |     365.9 |

The member files: a `.pmat` of eight 32 MiB arrays saves in 34.4 ms (C++
35.7) and loads whole in 14.5 ms (15.8); the `.jmat` saves in 225 ms (226) and
loads whole in 192 ms (208); a one-member read through the table is ~0 ms in
both.

**Still behind C++**

- **MessagePack loads** (366 against 334 ms), and zlib and zstd loads (37 against
  33, and 14 against 12 ms), about 10%;
- **arrays of zeros**: `zero_big` loads in 1.5 against 1.0 ms with zlib, and 0.8
  against 0.6 ms with zstd;
- **lz4 saves**, by about 20% (23.6 against 19.3 ms).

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
