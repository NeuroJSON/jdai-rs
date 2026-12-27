# Save goldens

The exact bytes the C++ jdai (v0.2.1; the `tiles_*` ones after v0.2.3, with chunk
indexes of 4-byte offsets) writes, checked by
`crates/jdai/tests/save_xval.rs`. Regenerate them with the probe in
`crates/jdai/tests/xval/save_probe.cpp` against a built reference library:

```sh
cmake -S ../jdi -B ../jdi/build-xval -DJDAI_BUILD_TESTS=OFF -DJDAI_BUILD_TOOLS=OFF \
      -DJDAI_BUILD_SHARED=OFF -DJDAI_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release
make -C ../jdi/build-xval -j jdai_static
g++ -O2 -std=c++11 -I../jdi/include -o save_probe \
    crates/jdai/tests/xval/save_probe.cpp ../jdi/build-xval/libjdai.a -pthread
./save_probe crates/jdai/tests/reference/save
```

The document the probe saves (`sample()`) must stay in step with `sample()`
in `save_xval.rs`: a plain member, one with a dot in its name, a number, and
a 1000-element double array. The goldens are:

- `json_on`, `bjdata_on` — `save_bytes` with `SaveOptions::MmapOn`: the
  table and the document together (`[table]\n{doc}\n` for JSON, the BJData
  table before the document)
- `json_plain`, `bjdata_plain` — `save_bytes` without a table
- `file_pmat`, `file_jmat`, `file_plain` — `save` to a file: the default
  (`MmapMode::Auto`) writes the table for the `.pmat` (BJData) and `.jmat`
  (JSON) names and not for a plain `.json`

The number battery the probe saves (`numbers()`) must stay in step with
`numbers()` in `save_xval.rs`: 25 doubles (including `-0`, `±1`, `±0.1`,
`1e-5`, `1e-7`, `1e16`, `1e30`, `±(2^53±1)`, `1.23456789012345e18`,
`0.30000000000000004`, the denormal `5e-324`, `DBL_MAX`, `-4.67441e-123`,
`1/3`, `2/3`, `NaN`, `±Inf`), 11 floats (including the denormal
`1.4012985e-45` and `FLT_MAX`) and the eight integer scalars i8/i16/i32/i64
and u8/u16/u32/u64. The goldens are:

- `numbers_json` — plain JSON, default non-finite mode (`NaN`/`±Inf` write
  as `null`)
- `numbers_bj` — plain BJData: the exact bits of every double and float
- `numbers_json_literal` — plain JSON with `NonFinite::Literal`, so the
  goldens show `NaN`, `Infinity` and `-Infinity` as written

The update sequence the probe runs over the saved sample (C++
`test_mmap.cpp`'s `update_in_place`) must stay in step with
`the_updates_match_the_bytes_the_cpp_writes` in `save_xval.rs`: a value
that fits is written where it was, one that does not moves after the
document behind a `_DataReplace_` stub, a member the table does not list
(or a place too small for the stub) rewrites the file. The goldens are
the file bytes after each step, `_bj` for the `.pmat` (BJData) run and
`_json` for the `.jmat` (JSON) run:

- `upd_fits` — `name` ← `"ok"`: written in place, the file the same size
- `upd_moved` — `name` ← 300 `x`: appended as a replacement record, the
  old place holds the stub
- `upd_moved_again` — `name` ← `"short"`: fits where it moved to
- `upd_added` — `added` ← 5: not listed, the file written again with it
- `upd_too_small` — `count` ← 100 `y`: no room even for the stub, written
  again

The tile sequence the probe runs (C++ `test_more.cpp`'s `chunked_arrays`,
minus its repack and moved_fraction parts) must stay in step with
`the_tiles_match_the_bytes_the_cpp_writes` in `save_xval.rs`: a 32x32x16
single volume in 16x16x8 zlib tiles with an index and slack. The goldens are
the file bytes after each step:

- `tiles_bj` — the saved file: the volume, its chunks' places in the
  `_ArrayChunkIndex_`, the chunks with their no-op slack
- `tiles_const_bj` — one tile ← 2.5 (a constant chunk): written in its
  slot, the file the same size
- `tiles_noise_bj` — another tile ← noise: does not fit its slot, moves
  after the document as a replacement record, its slot holding a stub
- `tiles_record_bj` — the moved tile rewritten with its first value 1.0:
  in its record, which has room to grow

The repack goldens come from the probe's `moved_values` flow (C++
`test_more.cpp`): members that outgrow their places move after the
document, and the repack (`slack` 16) compacts them back — checked by
`the_repack_matches_the_bytes_the_cpp_writes` in `save_xval.rs`:

- `repacked_bj`, `repacked_json` — the file after the repack: the moved
  values in their places, no records after the document, a fresh table