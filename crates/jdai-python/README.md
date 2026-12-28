![jdai](https://neurojson.org/wiki/upload/neurojson_banner_long.png)

# jdai-rs for Python

Fast reading and writing of JSON, BJData, UBJSON, MessagePack and YAML files, with numpy arrays in
and out

- **Copyright:** (C) 2026 Qianqian Fang \<q.fang at neu.edu\>
- **License:** BSD 3-Clause License or GNU General Public License version 3 or later, at your choice
- **Version:** 0.3.1 (Count Dooku)
- **URL:** https://neurojson.org/Page/jdai
- **Github:** https://github.com/NeuroJSON/jdai-rs
- **Acknowledgement:** This project is part of the [NeuroJSON project](https://neurojson.org)
  supported by US National Institute of Health (NIH)
  grant [U24-NS124027](https://reporter.nih.gov/project-details/10308329)

[![CI](https://github.com/NeuroJSON/jdai-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/NeuroJSON/jdai-rs/actions/workflows/ci.yml)

`jdai` is the Python module of [jdai-rs](https://github.com/NeuroJSON/jdai-rs), the Rust port of
the [jdai](https://github.com/NeuroJSON/jdai) C++ library. It is the same module as the C++
library's (`pip install jdai`): the same functions, options, values and files, so a program
written for one runs with the other. It reads and writes the JSON-based data formats of the
NeuroJSON project, and turns [JData](https://neurojson.org/jdata/draft3) annotations into numpy
arrays and back on the way:

- **Formats:** JSON, [BJData](https://neurojson.org/bjdata/draft4) (Binary JData, Draft 4), UBJSON,
  MessagePack and YAML (experimental). The format is taken from the file name or the content.
- **Arrays:** numpy arrays of any element type, shape and memory order (C or Fortran), including
  complex, boolean and empty arrays, are stored as typed N-D arrays and come back as numpy arrays.
- **Compression:** zlib, gzip, zstd, lz4, lz4hc, lzma, lzip and xz, with optional byte shuffling.
  The experimental labelac and slabelac codecs are made for label volumes (segmentations, atlases,
  masks). Large arrays can be stored in N-D tiles.
- **Partial access:** files with a [JSON-Mmap](https://neurojson.org/jsonmmap/draft1) table
  (`.pmat`, `.jmat`) give one member, or one region of a tiled array, without parsing or
  decompressing the rest, and can be updated in place.
- **Zero copy:** uncompressed arrays can be read as views of the memory-mapped file, aligned for
  SIMD code and for [DLPack](https://dmlc.github.io/dlpack) consumers such as PyTorch and JAX.
- **Speed:** the work is done in Rust, on up to 8 threads. Compression, decompression, the tiles
  of an array and the arrays of a document are processed in parallel.
- **Safety:** the library is memory-safe Rust; a corrupt or malicious file raises
  `jdai.JdaiError` rather than crashing the interpreter.

The files it writes follow the specifications, and can be read by
[jsonlab](https://github.com/NeuroJSON/jsonlab) in MATLAB and GNU Octave, by jdai-rs and jdai in
Rust, C++, C, Fortran and JavaScript (WebAssembly), and by other JData readers.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Formats and file names](#formats-and-file-names)
- [Python values and how they are stored](#python-values-and-how-they-are-stored)
- [Reading: `load` and `loads`](#reading-load-and-loads)
- [Writing: `save` and `dumps`](#writing-save-and-dumps)
- [Compression](#compression)
- [N-D tiles (chunks)](#n-d-tiles-chunks)
- [Label volumes: labelac and slabelac](#label-volumes-labelac-and-slabelac)
- [JSON-Mmap: reading and updating one member](#json-mmap-reading-and-updating-one-member)
- [Regions of tiled arrays](#regions-of-tiled-arrays)
- [Zero-copy views, alignment and DLPack](#zero-copy-views-alignment-and-dlpack)
- [Tables: records, columns and enumerations](#tables-records-columns-and-enumerations)
- [JData annotations: `encode` and `decode`](#jdata-annotations-encode-and-decode)
- [Threads and errors](#threads-and-errors)
- [Choosing the options](#choosing-the-options)
- [Reading jdai files elsewhere](#reading-jdai-files-elsewhere)
- [Differences from the C++ module](#differences-from-the-c-module)
- [API summary](#api-summary)

## Installation

The module is built from source with Cargo (a current stable Rust, from
[rustup](https://rustup.rs)); it needs numpy at run time:

```sh
git clone https://github.com/NeuroJSON/jdai-rs.git
cd jdai-rs
cargo build --release -p jdai-python
```

The build makes `target/release/libjdai_python.so` (`libjdai_python.dylib` on macOS,
`jdai_python.dll` on Windows). Copy it, under the module's name, into a folder on Python's path:

```sh
mkdir -p ~/pylib
cp target/release/libjdai_python.so ~/pylib/jdai.so     # Windows: jdai_python.dll as jdai.pyd
export PYTHONPATH=~/pylib
```

```python
>>> import jdai
>>> jdai.__version__
'0.3.1'
```

The module needs a Python that PyO3 0.29 supports (3.8 to 3.15; the CI uses 3.12). Prebuilt
wheels of the C++ module, with the same interface, are on [PyPI](https://pypi.org/project/jdai/).

## Quick start

```python
import numpy as np
import jdai

obj = {"name": "scan", "image": np.zeros((256, 256, 64), np.uint16), "tags": ["a", "b"]}

jdai.save(obj, "scan.bjd", compression="zstd")   # the format from the file name
back = jdai.load("scan.bjd")                     # numpy arrays come back with their dtype and shape

b = jdai.dumps(obj)                              # BJData bytes
t = jdai.dumps(obj, format="json", indent=2)     # JSON text (arrays as JData annotations)
y = jdai.dumps({"a": [1, 2]}, format="yaml")     # YAML text: 'a: [1, 2]\n'
obj = jdai.loads(b)                              # bytes; a str is read as JSON or YAML

ann = jdai.encode(obj, compression="zlib")       # the JData-annotated form (plain dicts)
obj = jdai.decode(ann)
```

`load` and `save` take a path (`str`, `bytes` or `os.PathLike`) or a file object (binary or text). The
recommended way to store numeric arrays is one call:

```python
jdai.save(doc, "data.pmat", compression="zstd", shuffle=True, chunks="auto")
```

which gives compressed, byte-shuffled arrays in N-D tiles, in a BJData file with a JSON-Mmap
table: small, fast to load on several threads, and readable member by member and region by
region. More examples are in
[examples/python](../../examples/python): `hello_jdai.py`
(documents, text, bytes and members of a file), `arrays.py` (numpy arrays, compression, tiles,
regions read and written, zero-copy views) and `tables.py` (records, enumerations and other Python
values).

## Formats and file names

With `format="auto"` (the default), `load` and `save` choose the format from the file name, and
`load` and `loads` from the bytes when the name does not say:

| format | `format=` | file names |
|---|---|---|
| JSON | `"json"` (also `"jdt"`, `"jdata"`) | `.json` `.jdt` `.jdat` `.jsn` `.jnii` `.jmsh` `.jbids` `.jsnirf` `.jmat` `.jmmap` |
| BJData | `"bjdata"` (also `"bjd"`, `"jdb"`) | `.bjd` `.jdb` `.bjdata` `.bnii` `.bmsh` `.bsnirf` `.pmat` `.jbat` `.jamm` `.bmmap` |
| UBJSON (Draft 12) | `"ubjson"` (also `"ubj"`) | `.ubj` `.ubjson` |
| MessagePack | `"msgpack"` (also `"mpk"`, `"mp"`) | `.msgpack` `.mpk` `.mp` |
| YAML (experimental) | `"yaml"` (also `"yml"`) | `.yaml` `.yml` |

`save` writes BJData when the name gives no format, and `dumps` writes BJData by default. JSON and
YAML come back from `dumps` as `str`, the binary formats as `bytes`. `.pmat`, `.jmat`, `.bmmap`
and `.jmmap` files get a [JSON-Mmap table](#json-mmap-reading-and-updating-one-member) by default.

- **JSON** follows RFC 8259. Numbers are converted exactly and independently of the locale: a
  double is written as the shortest text that reads back as the same double. Binary data and
  arrays are stored as JData annotations, with base64 payloads when compressed.
- **BJData** stores N-D arrays natively, in typed binary form and in either memory order, so most
  arrays need no annotation. Records can be stored as structures of arrays, and extension values
  (`E`) are kept.
- **UBJSON** is BJData's big-endian ancestor, without its unsigned, half-precision, byte and
  extension types.
- **MessagePack** has no N-D arrays of its own: jdai stores them as JData annotations. It also
  reads the typed N-D arrays (extension type `0xc1`) that jsonlab's `savemsgpack` writes with its
  `PackedArray` option.
- **YAML** (experimental) reads and writes what jsonlab's `loadyaml` and `saveyaml` do: block and
  flow collections, quoted, plain and block (`|`, `>`) scalars, comments, anchors, aliases, merge
  keys and several documents (complex `? ` keys are not read). Arrays use the same JData
  annotations as in JSON.

## Python values and how they are stored

| Python | stored as | read back as |
|---|---|---|
| `None`, `bool`, `str` | null, true/false, UTF-8 string | the same |
| `int` | the smallest integer type that holds it; beyond 64 bits a high-precision number | `int` |
| `float` | double (in JSON always with a decimal point or exponent) | `float` |
| `list`, `tuple` | array | `list` |
| `dict` | object (keys: `str`; `int`, `float`, `bool` and `None` keys written as `json` writes them) | `dict` |
| `numpy.ndarray` | typed N-D array (BJData), or a JData annotation (JSON, YAML, UBJSON, MessagePack) | `numpy.ndarray` |
| numpy scalars | a number of that type | `int`, `float` or `bool` |
| complex numpy arrays and scalars | a JData complex array | complex `numpy.ndarray` (a scalar as a 1-element array) |
| `bytes`, `bytearray` | a BJData byte array (`B`); elsewhere an array of `_ArrayType_` `"byte"` | `bytes` |
| `decimal.Decimal` | a high-precision number (`H`) | `decimal.Decimal` |
| `jdai.Extension(type, data)` | a BJData extension value (`E`) | `jdai.Extension` |
| an object with `__dlpack__` (PyTorch, JAX, CuPy tensors in host memory) | as a numpy array, through a view of its memory (no copy) | `numpy.ndarray` |
| a list of dicts with the same keys | in BJData, a structure of arrays (see [Tables](#tables-records-columns-and-enumerations)) | a list of dicts, or a dict of columns |
| a list of 16 or more strings with few distinct values | a JData enumeration | `list` of `str` |

Details:

- **NaN and infinities** in JSON are written as the JData strings `"_NaN_"`, `"_Inf_"` and
  `"-_Inf_"` by default, which read back as numbers (`nonfinite=` changes this). In BJData they
  are ordinary IEEE numbers.
- **Memory order:** a Fortran-ordered array keeps its layout (BJData records it, JSON annotations
  carry `_ArrayOrder_`) and is read back with Fortran strides. `order="C"` or `order="F"` on load
  asks for one layout.
- **Text** that is not valid UTF-8 is kept with surrogate escapes and written back unchanged. An
  unpaired `\uD800`-`\uDFFF` escape in JSON or YAML has no character and reads as U+FFFD.
- Arrays read from a file are numpy arrays over jdai's buffer: no copy is made for them.
- A tensor that refuses DLPack export to the CPU (on a GPU) is stored through its `__array__`.
- A plain Python `complex` raises `TypeError`: store it as `numpy.complex128(z)` or in an array.

## Reading: `load` and `loads`

```python
jdai.load(path, format="auto", decode=True, order="keep", soa="records", keys=None, mmap=True, view=False)
jdai.loads(data, format="auto", decode=True, order="keep", soa="records", keys=None, mmap=True)
```

| option | values | meaning |
|---|---|---|
| `path` | `str`, `bytes`, `os.PathLike` or a file object | the file. A path is memory-mapped, not read into a buffer |
| `data` | `bytes`, `bytearray`, `memoryview`, or `str` (JSON or YAML text) | the document for `loads` |
| `format` | see [Formats](#formats-and-file-names) | `"auto"`: from the name or the bytes |
| `decode` | `True` / `False` | turn JData annotations into numpy arrays and numbers (`False`: return the annotations as dicts). An annotation's keywords must come first in its object, as every JData writer puts them; an object where they follow another member stays a dict, which `jdai.decode` decodes |
| `order` | `"keep"`, `"C"`, `"F"` | the memory order of N-D arrays: as stored, row-major or column-major |
| `soa` | `"records"`, `"columns"` | a structure of arrays as a list of dicts, or as a dict of columns |
| `keys` | a name, a JSON-Mmap path (`"$.a.b[2]"`), or a list of them | read only these members. One name gives its value, a list gives a dict. Absent ones raise `KeyError` |
| `mmap` | `True` / `False` | use a JSON-Mmap table that leads the file (the result is the document after it) |
| `view` | `True` / `False` | uncompressed arrays of a BJData file as zero-copy views of the mapped file (see [Zero-copy views](#zero-copy-views-alignment-and-dlpack)) |

```python
doc = jdai.load("scan.bjd")
part = jdai.load("scan.pmat", keys=["meta", "n"])      # {"meta": ..., "n": ...}
cols = jdai.load("table.bjd", soa="columns")           # {"id": array([...]), "name": [...], ...}
raw = jdai.load("scan.json", decode=False)             # the JData annotations themselves
```

## Writing: `save` and `dumps`

```python
jdai.save(obj, path, format="auto", encode=True, compression=None, level=0, compress_min=300,
          annotate=False, shuffle=0, chunks=None, indent=None, float_digits=0, nonfinite="jdata",
          soa="col", soa_threshold=0.5, compact=False, mmap=None, enum=True, align=0)
jdai.dumps(obj, format="bjdata", ...)                  # the same options; returns bytes or str
```

| option | values | meaning |
|---|---|---|
| `format` | see [Formats](#formats-and-file-names) | `"auto"`: from the file name, BJData otherwise |
| `encode` | `True` / `False` | store numpy arrays, complex numbers and other values as JData annotations where the format needs them (always for JSON) |
| `compression` | `None`, a codec name, or a list of codecs | compress arrays (see [Compression](#compression)) |
| `level` | `int` | the codec's level (0: its default) |
| `compress_min` | `int` (default 300) | compress only arrays of more elements than this (0: all) |
| `shuffle` | `True` or `-1`, `N`, `False` or `0` | byte-shuffle before compressing: by the element size, by `N` bytes, or not |
| `chunks` | `None`, `"auto"`, `False`, an `int`, a shape, or a dict | compress in chunks (see [N-D tiles](#n-d-tiles-chunks)) |
| `annotate` | `True` / `False` | write every array as a JData annotation, also in BJData |
| `indent` | `None`, an `int` or a `str` | JSON: compact on one line, or indented (`indent=0`: new lines without indentation, as `json.dumps`) |
| `float_digits` | `int` | JSON: 0 writes the shortest text that reads back exactly; `N` uses `%.Ng` |
| `nonfinite` | `"jdata"`, `"null"`, `"literal"` | JSON: NaN and infinities as `"_NaN_"`/`"_Inf_"`/`"-_Inf_"` (read back as numbers), as `null`, or as `NaN`/`Infinity` (not valid JSON); `"null"` is an error for a constant tile of them (`chunks`), where null is an empty tile |
| `soa` | `"col"`, `"row"`, `None` | BJData: store lists of dicts with the same keys as a columnar or interleaved structure of arrays, or as lists |
| `soa_threshold` | `float` (default 0.5) | BJData: a text column of a structure of arrays is stored as a dictionary when distinct/total values are at most this |
| `compact` | `True` / `False` | BJData: store whole-valued numbers and arrays (floating-point ones too) in the smallest integer type, as jsonlab's `savebj` does. Smaller, but the element type is not kept |
| `mmap` | `None`, `True`, `False` | write a JSON-Mmap table before the document (`None`: for `.pmat`, `.jmat`, `.bmmap` and `.jmmap` files) |
| `enum` | `True` / `False` | store lists of 16 or more strings, with at most half as many distinct ones, as JData enumerations |
| `align` | `int` (0, or e.g. 64) | BJData: uncompressed arrays start at a multiple of this many bytes in the file (see [Zero-copy views](#zero-copy-views-alignment-and-dlpack)) |

```python
jdai.save(doc, "doc.json", indent=2)                                # readable JSON
jdai.save(doc, "doc.jdt", compression="zlib")                       # JSON with zlib + base64 payloads
jdai.save(doc, "doc.bjd", compression="lz4", shuffle=True)          # fast binary
jdai.save(doc, "doc.yaml")                                          # YAML (experimental)
text = jdai.dumps({"x": float("nan")}, format="json", nonfinite="null")   # '{"x":null}'
```

## Compression

`compression=` applies to arrays of more than `compress_min` elements (300 by default; set it to 0
to compress every array). A compressed array is stored as a JData annotation (`_ArrayZipType_`,
`_ArrayZipSize_`, `_ArrayZipData_`) in every format; in JSON and YAML its payload is base64 text.
Reading needs no option: the codec is named in the file.

| codec | what it is | level (0 is the default) |
|---|---|---|
| `"zlib"`, `"gzip"` | DEFLATE. jdai's zlibmt compresses and decompresses in parallel blocks, but writes one standard stream that every zlib reader opens | 1-9 (6) |
| `"zstd"` | Zstandard (jdai's own coder), smaller files than zlib and fast to decode | 1-19 (3) |
| `"lz4"`, `"lz4hc"` | LZ4 block format: the fastest to compress and decompress, larger files | lz4hc: 1-12 (8) |
| `"lzma"`, `"lzip"`, `"xz"` | LZMA: the smallest files of general data, slow | 0-9 (5) |
| `"labelac"`, `"slabelac"` | experimental lossless coders for label arrays (see [Label volumes](#label-volumes-labelac-and-slabelac)) | |
| `"base64"` | base64 text of the bytes | line mode |
| `"identity"` | the bytes as they are (an annotated, uncompressed payload) | |
| a list, e.g. `["base64", "zstd"]` | several codecs, applied from the last to the first, stored as an `_ArrayZipType_` list | |

Byte shuffling (`shuffle=True`, the same as `-1`) groups the first bytes of all elements, then
the second bytes, and so on, before compressing. This makes numeric arrays compress much better
(256 MiB of noisy doubles: 194 MB with zstd and shuffling, against 254 MB without) at little
cost. It is stored as `_ArrayShuffle_` and undone on reading. labelac and slabelac do not
shuffle.

## N-D tiles (chunks)

An array compressed as one payload is decoded whole, even to read one value. With `chunks=`, it
is compressed in pieces (`_ArrayChunks_`) that are decoded on several threads, and that
[`load_region`](#regions-of-tiled-arrays) and `update_region` read and write one at a time:

| `chunks=` | tiles |
|---|---|
| `None` (default) | with `shuffle`, arrays of 1 MiB or more in blocks of 256 KiB (512 KiB for complex arrays), for zstd (up to level 9), lz4, lz4hc, zlib and gzip in binary formats: faster to save and load, a few percent larger; other arrays in one payload |
| `False` | one payload per array, for the smallest files |
| `"auto"` | for arrays of 2 or more dimensions and at least 2 MiB, N-D tiles of about 256 KiB (arrays up to 64 MiB) or 1 MiB (larger ones); one payload for the rest |
| an `int`, e.g. `65536` | 1-D chunks of this many elements |
| a shape, e.g. `[32, 32, 32]` | N-D tiles of this shape (smaller at the edges) |
| `{"shape": "auto" or [...], "index": True, "slack": 16, "constants": True}` | tiles as above, plus a chunk index (`_ArrayChunkIndex_`: each tile is found without reading the others), spare bytes after each tile (1/`slack` of its size, so that an updated tile fits in place), and tiles of one value stored as that number |

`chunks` applies only to compressed arrays; without `compression` it is ignored. `"auto"` costs a
few percent in size against one payload, and makes loading faster on several threads.

## Label volumes: labelac and slabelac

Segmentations, atlases, parcellations and masks hold a few distinct integer labels in large
connected regions. The experimental `labelac` codec codes each element from its 3-D neighbours
(adaptive context modelling with rANS), and is lossless and bit-exact. `slabelac` first codes the
4 x 4 x 4 blocks of one label as a coarse array, then only the elements of the other blocks: about
as small, and faster to decode where most blocks hold one label.

```python
labels = jdai.load("atlas.bnii")["NIFTIData"]                 # e.g. a uint8 or uint16 volume
jdai.save({"labels": labels}, "atlas_lac.bjd", compression="slabelac", chunks="auto")
```

The elements can be of any 1, 2, 4 or 8-byte type, with at most 65536 distinct values. On the
NextBrain atlas (460 x 1145 x 910 uint16 labels, in 3-D tiles), slabelac gives 3.4 MB against
11.4 MB for zlib with shuffling. Each payload is one sequential stream: use `chunks="auto"` (or a
tile shape) so that large volumes are decoded on several threads. Files with labelac or slabelac
need a reader that has the codec: jdai, or jsonlab 3.0.0 or later.

## JSON-Mmap: reading and updating one member

A file can carry a [JSON-Mmap](https://neurojson.org/jsonmmap/draft1) table before the document:
the byte locations of its values. jdai writes one by default for `.pmat`, `.jmat`, `.bmmap` and
`.jmmap` files (`mmap=True` for any JSON or BJData file, `mmap=False` for none), and reads the
tables written by jsonlab (inline or in a separate file) and mimagen.

```python
jdai.save({"meta": {"subject": "s01"}, "image": big_array, "n": 7}, "scan.pmat")
jdai.load("scan.pmat", keys="n")               # 7: only those bytes are parsed
jdai.load("scan.pmat", keys=["meta", "n"])     # a dict of the members asked for
jdai.load("scan.pmat", keys="$.meta.subject")  # a JSON-Mmap path
jdai.update("scan.pmat", "n", 8)               # in place
jdai.mmap("scan.pmat")                         # the table: [[name, value], ..., [path, [start, length, ...]]]
jdai.mmap("data.json", scan=True)              # a table made from any file's content
```

- `jdai.update(path, key, obj, ..., repack=0.0)` replaces one top-level member, taking the same
  options as `save`. The new value is written where the old one was when it fits there, or
  appended to the file (the old place then holds a `_DataReplace_` stub that names its new place).
  `update` writes with the options it is given, not those the file was saved with (tiled arrays
  keep their tiles), so pass the same `compression`, `shuffle` and `chunks` again.
- `jdai.moved_fraction(path)` gives the share of the file's bytes that updates moved or left
  behind (0: nothing moved). `jdai.repack(path, out=None, slack=16)` rewrites the file compactly,
  as `h5repack` does, without decoding or recompressing anything, and returns the sizes before and
  after. `update(..., repack=0.25)` repacks by itself when the moved share passes 0.25.
- A table that no longer matches its file (its `ReferenceFileBytes` or the position of a value)
  is not trusted: the file is then parsed as a whole. `jdai.load` of a file with a table returns
  the document after the table, with the values that updates moved put back in their places.

On a 25 MB document of many small values, reading one member this way takes a millisecond,
against 100-150 ms to parse the document with orjson or msgspec.

## Regions of tiled arrays

For an array member stored in N-D tiles, `load_region` reads a numpy-style region and decodes only
the tiles it meets; `update_region` writes one, re-encoding only those tiles:

```python
vol = np.random.default_rng(0).random((181, 217, 181)).astype(np.float32)
jdai.save({"img": vol, "note": "colin27"}, "vol.pmat", compression="zstd", shuffle=True,
          chunks={"shape": [32, 32, 32], "index": True, "slack": 16})

sl = jdai.load_region("vol.pmat", "img", (slice(None), 90))          # one slice, (181, 181)
v = jdai.load_region("vol.pmat", "img", (10, 20, 30))                # one voxel
blk = jdai.load_region("vol.pmat", "img", np.s_[0:32, 0:32, 0:32])  # one block

jdai.update_region("vol.pmat", "img", np.s_[0:32, 0:32, 0:32], np.zeros((32, 32, 32), np.float32))
```

- A region is an index (negative ones count from the end), a `slice` (with any step) or a tuple
  of them, as in numpy; missing trailing dimensions are whole, and an index drops its dimension. Arrays not stored in tiles are decoded whole and then indexed.
- `update_region(path, key, region, values, constants=False, repack=0.0)` returns `True` when
  every changed tile was written back in its place (its old bytes and the slack after it). When
  a tile no longer fits, the member is rewritten whole with the same layout. `constants=True`
  stores a tile of one value as that number.
- `order=` (`"keep"`, `"C"`, `"F"`) sets the memory order of the result of `load_region`.

On a 181 x 217 x 181 float32 volume in 32^3 zstd tiles, a slice is read in 0.7 ms, a 32^3 block in
0.4 ms and a voxel in 0.1 ms, against about 7 ms for any read of the same volume in one payload.

## Zero-copy views, alignment and DLPack

```python
jdai.save({"x": x, "y": y}, "raw.pmat", align=64)    # uncompressed, each array at a multiple of 64 bytes
d = jdai.load("raw.pmat", view=True)                  # d["x"]: a view of the mapped file, no copy
t = torch.from_dlpack(d["x"])                         # a tensor over the same memory
```

With `view=True`, the uncompressed numeric arrays of a BJData file (little-endian, in the file's
memory order) are numpy views of the memory-mapped file: they cost no time or memory until they
are used, and pages are read when touched. Compressed, complex and boolean arrays are decoded and
copied as usual. The mapping is private: writing to a view changes the process's copy only, never
the file. Later in-place updates of the file may or may not show in a view still held.

`align=N` (BJData) inserts no-op bytes before each uncompressed array so that its elements start
at a multiple of `N` bytes in the file (64 is a cache line). The views are then aligned, as SIMD
code and DLPack consumers want them; without it an array starts wherever its header ends, and
numpy marks the view unaligned. Saving works the other way too: any object with `__dlpack__` is
stored through a numpy view of it, without a copy.

## Tables: records, columns and enumerations

A list of dicts with the same keys and fixed-size values (numbers, booleans, strings, fixed-length
numeric vectors, nested dicts of these) is stored in BJData as a structure of arrays: one typed
column per field, with integer columns in the smallest type that holds their values. It is read
back as the same list, or as a dict of columns:

```python
rows = [{"id": i, "x": i * 0.5, "tag": "abc"[i % 3]} for i in range(100000)]
jdai.save(rows, "table.bjd", compression="zstd", shuffle=True)
jdai.load("table.bjd")                     # a list of 100000 dicts
jdai.load("table.bjd", soa="columns")      # {"id": array([...]), "x": array([...]), "tag": [...]}
```

`soa="row"` writes the interleaved layout, and `soa=None` writes a plain list of objects. Text
columns with few distinct values are stored as a dictionary (`soa_threshold`). In any format, a
list of 16 or more strings with at most half as many distinct ones is stored as a JData
enumeration (`_EnumKey_`: each distinct string once; `_EnumValue_`: 1-based integer codes, 0 for
`None`). It is smaller and faster to read, and loads back as the same list (`enum=False` turns
this off). A table of 1 million rows with seven columns takes 5.7 MB this way with zstd, against
10.0 MB in Parquet.

## JData annotations: `encode` and `decode`

`encode` gives the JData-annotated form of a value, as `save` would write it, made of plain dicts,
lists, numbers and numpy arrays; `decode` turns annotations back into numpy arrays:

```python
ann = jdai.encode({"m": np.arange(400.0)}, compression="zlib", base64=True)
# {'m': {'_ArrayType_': 'double', '_ArraySize_': [400], '_ArrayZipSize_': [1, 400],
#        '_ArrayZipType_': 'zlib', '_ArrayZipData_': 'eJx...'}}
arr = jdai.decode(ann)["m"]

import json
arr = jdai.decode(json.load(open("scan.json")))["m"]   # annotations read by another JSON library
```

`encode(obj, compression=None, level=0, compress_min=300, annotate=False, shuffle=0, chunks=None,
base64=False, enum=True)` takes the array options of `save` (`base64=True`: compressed payloads as
base64 text, as JSON stores them); `decode(obj, order="keep")` takes annotations from any source.

## Threads and errors

`jdai.threads()` gives, and `jdai.set_threads(n)` sets, the number of threads jdai uses (by
default the number of cores, at most 8; `set_threads(0)` restores the default). The file's bytes
do not depend on the thread count.

Errors in the input (malformed documents, damaged compressed data, files that cannot be opened)
raise `jdai.JdaiError`, a subclass of `ValueError`. Bad arguments (an unknown codec or format)
raise `ValueError`, values that cannot be stored `TypeError`, and absent members `KeyError`.

## Choosing the options

| the data, the need | options |
|---|---|
| **The default we recommend:** numeric arrays, where a small file and fast reads both matter | `.pmat`, `compression="zstd"`, `shuffle=True`, `chunks="auto"` |
| Files that jsonlab without the ZMat toolbox, or Python's standard library, must read | `compression="zlib"` (with `shuffle` and `chunks` as above) |
| The fastest saves and loads, size second | `compression="lz4"`, `shuffle=True` |
| Whole arrays, never read in part | `compression="zstd"`, `shuffle=True`: arrays of 1 MiB or more are stored in blocks of 256 KiB, saved and loaded on all threads |
| The smallest files (archives) | `compression="zstd"`, `shuffle=True`, `chunks=False`: one payload per array, a few percent smaller |
| The fastest reads of large arrays from a local disk or RAM | no compression, `.pmat`, `align=64`, `load(..., view=True)` |
| Slices, lines or blocks of big arrays, updated in place | `chunks={"shape": "auto", "index": True, "slack": 16}`, then `load_region` / `update_region` |
| Label volumes (segmentations, atlases, masks) | `compression="slabelac"`, `chunks="auto"` |
| Tables: a list of records | a list of dicts with the same keys, `compression="zstd"` or `"lz4"`, `shuffle=True` |
| Many small arrays (a few hundred elements each) | no compression: the default `compress_min=300` leaves them alone |
| Documents of many small values, read or changed a member at a time | `.pmat`, `load(..., keys=...)`, `update` |
| Text that people read or edit | `.json` with `indent=2`; compressed payloads are base64 text, a third larger than binary |

## Reading jdai files elsewhere

- **MATLAB and GNU Octave:** [jsonlab](https://github.com/NeuroJSON/jsonlab)'s `loadjson`,
  `loadbj`, `loadyaml` and `loadmsgpack` read them, and jdai-rs's MEX backend speeds them up.
  jsonlab reads zlib and gzip on its own; zstd, lz4 and lzma need the
  [ZMat](https://github.com/NeuroJSON/zmat) toolbox or the jdai MEX file. Byte shuffling,
  `_ArrayChunks_`, labelac and slabelac need jsonlab 3.0.0 or later.
- **Rust, C, Fortran:** jdai-rs itself (the `jdai` crate, the `JData` C interface, and the
  C++ jdai's Fortran module over it); in C++, the [jdai](https://github.com/NeuroJSON/jdai)
  library.
- **JavaScript:** jdai-rs's WebAssembly module (and jdai's) reads them in browsers and Node.js,
  including one member of a file or one region of a tiled array over HTTP Range requests.
- **Other readers:** JSON files are plain JSON, and BJData files plain BJData Draft 4. For the
  most portable files, use `compression="zlib"` (or none) without `shuffle` or `chunks`.

## Differences from the C++ module

The two modules take the same calls and write the same bytes. What differs:

- **The GIL:** the C++ module releases it while it works, so other Python threads run meanwhile.
  This one releases it only while `load` and `loads` decode arrays; other Python threads wait while a
  document's objects are built, and while it saves. jdai's own threads compress and decode in
  parallel in any case.
- **Codecs left out:** the C++ module's CMake options leave codecs out of smaller builds; here
  every codec is built in. A build with the `jdai` crate's `xz` feature off has no `xz`, which
  then raises `ValueError`.
- **`lzip` and `lzma` at levels 1 to 4** may write different, equally valid streams from the C++
  module's; every file reads back the same with either.
- **Performance:** the libraries underneath are on
  par (see the [main README](../../README.md#performance)), and the C++ module's
  [benchmarks](https://github.com/NeuroJSON/jdai/tree/main/bindings/python#performance) compare
  jdai with HDF5, Arrow, Parquet and others.

The module is tested with the C++ module's own test suite, `tests/python/test_jdai.py`
(`sh tests/python/run_py_tests.sh`, which builds the module first).

## API summary

| function | does |
|---|---|
| `load(path, ...)`, `loads(data, ...)` | read a document from a file or from bytes / text |
| `save(obj, path, ...)`, `dumps(obj, ...)` | write a document to a file, or to bytes / text |
| `encode(obj, ...)`, `decode(obj, ...)` | JData-annotate numpy arrays, and back |
| `load_region(path, key, region, order="keep")` | a region of an array member, decoding only the tiles it meets |
| `update_region(path, key, region, values, constants=False, repack=0.0)` | write a region of a tiled array member in place |
| `update(path, key, obj, ..., repack=0.0)` | replace a top-level member of a file with a JSON-Mmap table, in place |
| `mmap(path, scan=False)` | a file's JSON-Mmap table (or one made from its content) |
| `repack(path, out=None, slack=16)` | rewrite a file compactly after updates |
| `moved_fraction(path)` | the share of a file that updates moved or left behind |
| `threads()`, `set_threads(n)` | the number of threads |
| `set_buffer_cache(bytes)` | the most memory that freed large arrays keep for the next ones (256 MiB by default; 0: none) |
| `Extension(type, data)` | a BJData extension value |
| `JdaiError` | the exception for bad input (a `ValueError`) |
| `__version__` | the version, e.g. `'0.3.1'` |

Each function's docstring (`help(jdai.save)`) lists its options.

## License

jdai-rs is dual-licensed under the BSD 3-Clause License or the GNU General Public License version
3 or later, at your choice. The module is built with PyO3 (MIT or Apache 2.0) and rust-numpy (BSD 2-Clause); see
the [main README](../../README.md#acknowledgement) for the libraries jdai-rs uses.
