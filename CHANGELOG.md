# Changes in jdai-rs

The newest release comes first; the [README](README.md) introduces jdai-rs.

## Unreleased

The speed-ups made in the C++ jdai after its 0.3.1.

- **Compressed arrays save and load faster**: zstd compresses 2.5 to 4 times faster at levels 1 to 3
  and decompresses 1.2 to 1.8 times faster, lz4 decompresses 1.2 to 6 times faster, and the byte
  shuffle takes a third to a sixth of its time.
- **BJData loads from memory** (`load_bytes`) decode large compressed arrays where they are in the
  input, without copying them first, and a loaded array's memory is ready for the next one: with the
  faster copies of the decoders, 16 MB arrays load 1.8 to 2.7 times faster (8 threads) and tiled
  volumes 1.2 to 1.4 times. Up to 64 MiB of freed array memory is not offered back to the system
  until another large array is freed (`set_buffer_cache(0)` keeps none).
- **Complex arrays** are split and joined chunk by chunk: they save 2 to 4 times and load 4 to 5
  times faster.
- **Arrays in N-D tiles** load 1.7 to 2.3 times faster: threads place the tiles as they decode them,
  for a region of an array too.
- **A save that fails or is interrupted leaves the old file as it was**: the bytes go to a new file
  beside it, which then takes its name, permissions and owner. A file with several names, an access
  control list or user attributes, or in a folder that takes no new files, is still written in place.
  On Windows, files are written in place as before.
- **Large files are written on threads** on ext4 and XFS, from 16 MiB: 256 MiB to an SSD in 30 ms
  instead of 52, and with lz4 in 34 ms instead of 87.
- zstd streams of levels 1 to 3 differ from those of 0.3.1, as the C++ library's do (very regular data
  can take a little more room); a few of the higher levels do where 0.3.1 broke a tie the other way
  than C++. Any zstd decoder reads them all.

## jdai-rs 0.3.1 (Count Dooku)

A bug fix, for programs that read files they do not trust.

- **Fixed**: a file of a few bytes can declare an array without elements but with a billion empty rows
  (`1000000000 x 0`). To write it as plain lists, in JSON, MessagePack or UBJSON without JData
  annotations (`--raw`), asked for gigabytes of memory; it is now an error above 2^20 lists, and so it
  is for the event parsers of BJData, UBJSON and MessagePack. With annotations, and in BJData, such
  arrays are read and written as before.

## jdai-rs 0.3.0 (Count Dooku)

The changes of the C++ jdai 0.3.0, whose version number this release takes, and fixes.

- **Documents load 3 to 5 times faster in Python**: the JSON, BJData, UBJSON and MessagePack readers
  build Python's objects as they read, with no `Value` tree in between. In Rust, `api::load_to` and
  `api::load_bytes_to` drive any `builder::Builder`, as do the readers' `parse_to`. An annotation is
  decoded there when its keywords come first in its object, as in the C++ jdai.
- **Documents save 2 to 5 times faster in Python**: values are converted, and searched for arrays to
  encode, without the allocations each used to cost.
- **Memory of large arrays is kept for the next ones**, 256 MiB of it, and arrays are decompressed
  into it without clearing it first; `set_buffer_cache(bytes)` sets the limit, 0 keeps none.
- **Chunk indexes of 4-byte offsets** (`_ArrayChunkIndex_`) when all of them fit, half the size;
  readers take both widths, and do not use an index that is not the one of its chunks.
- **Fixed**: a volume of mostly constant tiles, saved with lz4 or base64, was refused on loading ("a
  compressed array declares ... bytes, more than its payload can hold").
- **Fixed**: JSON saved with constant tiles could not be loaded when all of a tile was NaN or an
  infinity (the files are right, and load now), and a tile of -0.0 came back as 0 in every format.
- **Fixed**: `nonfinite="null"` with constant tiles stored a tile of NaN or of an infinity as null, an
  empty tile, and it came back as 0. Saving one is now an error (JSON only).
- **Fixed**: text columns were not stored as enumerations in a document with two or more arrays to
  encode; the files are now those of the C++ jdai.
- Paths may be `bytes` in Python.

## jdai-rs 0.2.3 (Darth Maul)

The changes of the C++ jdai 0.2.3, whose version number this release takes (there is no 0.2.1 or
0.2.2 of jdai-rs), and readers that do not hold the document.

- **Documents as events**: `json_events::EventParser`, `binary_events::BinaryParser` (BJData, UBJSON
  and MessagePack) and `yaml_events::YamlParser` give the leaves of a document with their paths, as
  jq's `--stream` does, from a buffer the caller refills. Typed arrays are given item by item, and
  structure-of-arrays records one at a time.
- **Large shuffled arrays are stored in blocks**: arrays of 1 MiB or more saved with `shuffle` and
  zstd (up to level 9), lz4, lz4hc, zlib or gzip in a binary format are cut into blocks of 256 KiB
  (512 KiB for complex arrays), unless `chunks` says otherwise. 256 MB of zstd doubles load in 76 ms
  instead of 100, in a file about 4% larger. `chunks=False` in Python, or
  `EncodeOptions::block_bytes = 0`, keeps one payload, for the smallest file. Files written before
  load as they did, and jdai-rs 0.2.0 reads the new ones. The bytes are those of the C++ jdai 0.2.3.
- **Chunks and tiles** that are contiguous in the array are decoded in place, not through buffers.
- **zstd levels 2 and 3** search less where matches hardly pay, as in the C++ jdai 0.2.3.
- **Strings are a `Str`**: `Value::String` and `Value::BigNum` hold a `Str` where they held an
  `Arc<[u8]>`. It reads as a `&[u8]` and is made from one, a `Vec<u8>` or an `Arc<[u8]>`;
  `Str::append` adds to it in place, so that building a string piece by piece takes linear time. Code
  that names the `Arc<[u8]>` of a matched string needs `Str::shared()`.
- **`last_duplicate`**, in `JsonReadOptions` and `ReadOptions`: the last of the members with one name
  wins. Off by default.
- **YAML speed**: reading time grows with the length of a document, no longer with its square, for
  mappings of many keys, merge keys (`<<`), and flow collections and quoted strings over many lines
  (40,000 merged keys: 1.66 to 0.02 s).
- **`decimal_literals`** is faster: most numbers no longer need to be written out to be compared.
- **Malformed input**: structure-of-arrays without records, and counted UBJSON arrays of `null`,
  `true` or `false`, may ask for at most 2^20 empty elements (a few bytes could take 2 GB or more).
  Lists and mappings used as keys inside a YAML flow collection may take at most 2^20 bytes of text, or
  16 per byte of the input (a 60-byte line of nested ones could take gigabytes). A length near 2^64
  in a text JSON-Mmap table is an error, not a panic.

## jdai-rs 0.2.0 (Darth Maul)

The first release of jdai-rs, a reimplementation in Rust of the C++ library
[jdai](https://github.com/NeuroJSON/jdai) 0.2 (Master Qui-Gon Jinn). The version number follows the
C++ library's, whose features and file formats it shares.

- **The whole of jdai, in safe Rust**: JSON, BJData (Draft 4), UBJSON, MessagePack and YAML
  (experimental), with every [JData](https://neurojson.org/jdata/draft3) annotation decoded and
  encoded: N-D arrays of any element type and memory order, complex, sparse, compressed and
  chunked arrays, structure-of-arrays records, enumerations, byte streams and big integers.
- **Byte-identical to the C++ library**: what jdai-rs writes, the C++ jdai writes byte for byte,
  in every format and with every codec (see [Compatibility](README.md#compatibility-with-the-c-jdai) for
  the one exception), and each library reads what the other writes. Both directions are checked
  against the C++ library's reference outputs on every commit.
- **All the codecs, without C**: zlib and gzip (block-parallel, still standard streams), zstd,
  lz4 and lz4hc, lzma and lzip, base64, byte shuffling, and the experimental `labelac`/`slabelac`
  codecs for label volumes, are pure Rust, xz and its LZMA2 included.
- **JSON-Mmap and N-D tiles**: one member of a `.pmat`/`.jmat` file, or one region of a chunked
  array, is read or updated in place without parsing or decompressing the rest.
- **Four bindings, with the C++ library's interfaces**: a C API (`jdai.h`, the same header and
  functions, also usable from Fortran), a Python module with numpy arrays, a WebAssembly module
  for browsers and Node.js, and the `jdai_mex` MEX file behind
  [jsonlab](https://github.com/NeuroJSON/jsonlab) in MATLAB and Octave. Code written against
  the C++ jdai works unchanged with jdai-rs's builds.
- **The C++ library's nlohmann/json-style syntax, in Rust**: `j["meta"]["subject"] = "s01".into()`,
  `jdata!({...})` literals, `get_as::<T>()`, `items()`, typed arrays from `Vec`s, `matrix` and
  `zeros`, typed views of N-D arrays, and `jdai_define_type!` for your own structs (see
  [The jdata syntax](README.md#the-jdata-syntax)).
- **`jdaiconv`**, the command line converter, with the same options as the C++ one.
- **Examples and guides**: [examples/](examples/README.md) in Rust, Python, C and Fortran, run on
  every commit, and a guide for each binding.
- **As fast as C++**: on the C++ library's own benchmark, jdai-rs saves and loads slightly
  faster overall (see [Performance](README.md#performance)).
- **Hardened against bad input**: a corrupt, truncated or malicious file gives an error, not a
  crash or an out-of-memory abort, on Linux, macOS and Windows.
