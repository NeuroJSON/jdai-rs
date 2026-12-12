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

## What the first runs show

The file sizes match the C++ harness on all 40 case/format rows — the payloads
and the writers are byte-identical. The timings (best of 3, one machine, a
noisy neighbour possible) put the port:

- **level on or ahead of C++ on the compressed cases** — the block-parallel
  zlibmt saves are faster in Rust (`rand_big` zlib 44 vs 47 ms, `smooth_big`
  zlib 32 vs 45 ms, `int_big` zlib 14 vs 20 ms), and MessagePack saves are
  faster (35 vs 56 ms);
- **behind on three paths, to pick up next**:
  - **raw BJData** save and load are a few times slower (the serialise /
    parse paths, no codec involved);
  - **a member read through the `.pmat` table** is far slower, because `load`
    reads the whole file with `std::fs` where C++ maps it and reads only the
    located member — the mapping is here (`load_zero_copy`, `jdai-mmap`) but
    the plain `load` does not use it yet;
  - **lz4 over `zero_big`** loads much slower than the C++ lz4 decoder does.

Closing those is the optimisation step this harness measures against.