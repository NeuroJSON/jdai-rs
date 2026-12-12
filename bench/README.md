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
and the writers are byte-identical. The timings (best of 3, one machine, a
noisy neighbour possible) put the port:

- **level on or ahead of C++ on the compressed cases** — the block-parallel
  zlibmt saves are faster in Rust (`rand_big` zlib 40 vs 48 ms, `smooth_big`
  zlib 35 vs 47 ms, `int_big` zlib 12 vs 19 ms), and MessagePack saves are
  faster (35 vs 53 ms);
- **ahead on the table and full member reads** — `load` maps the file and reads
  only the located member, so a `.pmat` member read is 0.01 ms against the C++
  0.02 ms, and the full `.jmat` load (144 ms) beats C++ (196 ms);
- **ahead on the integer load** — `int_big` raw BJData loads in 0.9 ms against
  C++'s 1.0 ms, the zero-copy typed-array view doing the work.

Three paths were behind and are now closed or nearly so:

- **a member read through the `.pmat` table** used to read the whole file with
  `std::fs`; `load` now maps it (`jdai-mmap`) and hands the table the mapping,
  so a keyed read touches only its member (45 ms → 0.01 ms);
- **raw BJData load** was a few times slower; the typed-array reader now returns
  a view into the mapped input when the bytes need no reversing, and the table
  sniff of a tableless document no longer copies its payload;
- **lz4 over `zero_big`** loaded in 48 ms against the C++ decoder's ~1 ms; the
  match copy now runs eight-to-sixteen bytes at a time (`LZ4_memcpy_using_offset`
  in Rust), bringing it to ~4 ms. What is left is the output buffer's page
  faults, not the copy.

Raw BJData **save** is still a few times slower (10 vs 4 ms): the serialise path
builds the document once more before writing, and the write itself goes through
`std::fs`, where the C++ side writes a buffer it already holds. That copy is the
remaining gap, and it is inherent to handing the bytes to the file system.