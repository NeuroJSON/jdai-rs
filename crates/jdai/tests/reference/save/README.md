# Save goldens

The exact bytes the C++ jdai (v0.2.1) writes, checked by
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