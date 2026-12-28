![jdai](https://neurojson.org/wiki/upload/neurojson_banner_long.png)

# jdai-rs: a safe and fast Rust library, with Python, MATLAB/Octave, C and WebAssembly bindings, for JSON, BJData, UBJSON, MessagePack and YAML with JData annotations

- **Copyright:** (C) 2026 Qianqian Fang \<q.fang at neu.edu\>
- **License:** BSD 3-Clause License or GNU General Public License version 3 or later, at your
  choice; see LICENSE_BSD.txt and LICENSE_GPLv3.txt
- **Version:** 0.3.1 (Count Dooku)
- **URL:** https://neurojson.org/Page/jdai
- **Github:** https://github.com/NeuroJSON/jdai-rs
- **Acknowledgement:** This project is part of the [NeuroJSON project](https://neurojson.org)
  supported by US National Institute of Health (NIH)
  grant [U24-NS124027](https://reporter.nih.gov/project-details/10308329)

[![CI](https://github.com/NeuroJSON/jdai-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/NeuroJSON/jdai-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/jdai.svg)](https://crates.io/crates/jdai)
[![docs.rs](https://docs.rs/jdai/badge.svg)](https://docs.rs/jdai)
[![MSRV](https://img.shields.io/crates/msrv/jdai.svg)](https://github.com/NeuroJSON/jdai-rs/blob/main/Cargo.toml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause%20OR%20GPL--3.0--or--later-blue.svg)](https://github.com/NeuroJSON/jdai-rs/blob/main/LICENSE_BSD.txt)

[![codecov](https://codecov.io/gh/NeuroJSON/jdai-rs/graph/badge.svg)](https://codecov.io/gh/NeuroJSON/jdai-rs)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/NeuroJSON/jdai-rs/badge)](https://scorecard.dev/viewer/?uri=github.com/NeuroJSON/jdai-rs)
[![unsafe forbidden in jdai and jdai-codecs](https://img.shields.io/badge/unsafe-forbidden%20in%20jdai%20and%20jdai--codecs-success.svg)](https://github.com/NeuroJSON/jdai-rs/blob/main/crates/jdai/src/lib.rs)

## Table of Contents

- [What's New](#whats-new)
- [Introduction](#introduction)
- [Why a Rust port?](#why-a-rust-port)
- [Installation](#installation)
- [Using jdai-rs in Rust](#using-jdai-rs-in-rust)
  - [Reading a document as events](#reading-a-document-as-events)
  - [The jdata syntax](#the-jdata-syntax)
- [Using jdai-rs in Python](#using-jdai-rs-in-python)
- [Using jdai-rs in MATLAB and GNU Octave](#using-jdai-rs-in-matlab-and-gnu-octave)
- [Using jdai-rs in C and Fortran](#using-jdai-rs-in-c-and-fortran)
- [Using jdai-rs in JavaScript (WebAssembly)](#using-jdai-rs-in-javascript-webassembly)
- [The jdaiconv command line tool](#the-jdaiconv-command-line-tool)
- [Choosing the options](#choosing-the-options)
- [Compatibility with the C++ jdai](#compatibility-with-the-c-jdai)
- [Performance](#performance)
- [Project layout](#project-layout)
- [Contribution and Feedback](#contribution-and-feedback)
- [Acknowledgement](#acknowledgement)

## What's New

jdai-rs 0.3.1 (Count Dooku) is 0.3.0 with one fix: an array without elements but with a billion empty
rows, which a file of a few bytes can declare, is an error where it would be written as plain lists,
and no longer takes gigabytes of memory.

Version 0.3.0 has the changes of the C++ jdai 0.3.0; upgrading is recommended for all users. Compared
to 0.2.3:

- **Faster documents in Python**: JSON, BJData, UBJSON and MessagePack documents load 3 to 5 times
  faster, and save 2 to 5 times faster.
- **Faster large arrays**: compressed arrays are decompressed into the memory of earlier, freed ones, of
  which up to 256 MiB is kept (`set_buffer_cache` changes the limit).
- **Smaller chunk indexes**: half the size when every offset fits in 4 bytes. Existing files load as before.
- **Fixed**: chunked volumes of mostly constant tiles, saved with lz4 or base64, are no longer refused, and
  tiles that are all NaN or infinity load from JSON.

Version 0.2.3 was not published on crates.io. Coming from 0.2.0, there is also: reading a document as
events, faster loads of large shuffled arrays, faster YAML, and limits on the memory that malformed
files can ask for.

[CHANGELOG.md](https://github.com/NeuroJSON/jdai-rs/blob/main/CHANGELOG.md) has the details, and the
changes of earlier releases.

## Introduction

jdai-rs ("JData Interface", in Rust) reads and writes the JSON-based data formats of the
NeuroJSON project. A JSON or binary JSON document is read into a value tree (or straight into
Python dicts and numpy arrays, MATLAB structs and arrays, JavaScript objects), with the JData
annotations it holds decoded on the way. An object such as

```json
{"_ArrayType_": "single", "_ArraySize_": [181, 217, 181], "_ArrayZipType_": "zstd",
 "_ArrayZipSize_": [1, 7109137], "_ArrayZipData_": "KLUv/WBQ..."}
```

becomes a 181 x 217 x 181 array of floats. Writing does the reverse, choosing the annotations a
value needs. The format is chosen from the file name or from the content:

| extension | format |
|---|---|
| `.json` `.jdt` `.jnii` `.jmsh` `.jbids` `.jmat` | JSON |
| `.bjd` `.jdb` `.bnii` `.bmsh` `.pmat` `.jbat` | BJData (binary JSON) |
| `.ubj` | UBJSON |
| `.msgpack` `.mpk` | MessagePack |
| `.yaml` `.yml` | YAML (experimental) |

It implements, and is tested against:

- [JSON](https://www.rfc-editor.org/rfc/rfc8259) (RFC 8259), with exact, locale-independent
  number conversion and the shortest text that reads back the same double;
- [BJData Draft 4](https://neurojson.org/bjdata/draft4) and UBJSON, including typed N-D arrays
  and structure-of-arrays containers, and MessagePack;
- [JData](https://neurojson.org/jdata/draft3) annotations, including compressed and chunked
  arrays, byte shuffling and enumerations;
- [JSON-Mmap](https://neurojson.org/jsonmmap/draft1) tables, for direct access to members of a
  file.

Large payloads, the chunks of an array and the arrays of a document are compressed and
decompressed on up to 8 threads.

## Why a Rust port?

The C++ jdai is fast and well tested, and remains the reference. jdai-rs gives the same
features and the same files with guarantees that matter when the data come from elsewhere:

- **Memory safety.** The library crate is `#![forbid(unsafe_code)]`, and the codecs crate has
  no `unsafe` of its own. The workspace's own `unsafe` is confined to the memory crate, `jdai-mmap`
  (mapping a file, showing memory that another library owns, asking for the memory size, and giving
  freed pages back), and to the C, MATLAB and Python boundaries. A file
  cannot make the parser read or write outside its buffers.
- **Errors, not crashes.** Corrupt input, a size field claiming terabytes, a decompression bomb
  or a truncated stream is reported as an error (an exception in Python, MATLAB and JavaScript).
  This is checked with the hostile cases in the test suite and with fuzzed files.
- **One toolchain, every platform.** `cargo build` makes the library, the tool and the bindings
  on Linux, macOS and Windows, and the same source builds for WebAssembly with no Emscripten.

## Installation

jdai-rs builds with a current stable Rust toolchain ([rustup](https://rustup.rs)):

```shell
git clone https://github.com/NeuroJSON/jdai-rs.git
cd jdai-rs
cargo build --release          # the library, jdaiconv, the C library, the Python module
cargo test --workspace         # more than 600 tests
```

This gives, under `target/release/`:

| file | what it is |
|---|---|
| `jdaiconv` (`jdaiconv.exe`) | the command line converter |
| `libjdai.a`, `libjdai.so` (`.dylib`, `jdai.dll`) | the C library, for `crates/jdai-ffi/include/jdai/jdai.h` |
| `libjdai_python.so` | the Python module (copy it as `jdai.so`, see below) |

To use the library in your own Rust project, add it as a dependency:

```toml
[dependencies]
jdai = "0.3"
```

The library, its codecs (`jdai-codecs`), JSON-Mmap (`jdai-mmap`) and `jdaiconv` are on
[crates.io](https://crates.io/crates/jdai) and need Rust 1.88 or newer; `cargo install jdaiconv`
installs the converter.

Every codec, `xz` included, is pure Rust, so a build needs no C library.

## Using jdai-rs in Rust

```rust
use jdai::api::{self, LoadOptions, SaveOptions};
use jdai::syntax::zeros;
use jdai::{jdata, Value};

fn main() -> jdai::Result<()> {
    let mut doc = jdata!({"name": "scan", "n": 7});
    doc["image"] = zeros::<f32>(&[128, 128, 64])?;   // a 128 x 128 x 64 volume of float32

    let mut o = SaveOptions::default();
    o.jdata.compression = "zstd".into();
    o.jdata.shuffle = -1;                  // byte-shuffle by the element size
    o.jdata.chunk_auto = true;             // N-D tiles for large arrays
    api::save("scan.pmat", &doc, &o)?;     // the format from the file name

    let back = api::load("scan.pmat", &LoadOptions::default())?;
    let name: String = back["name"].get_as()?;
    println!("{name}");

    let json = api::save_bytes(&back, &SaveOptions { format: api::Format::Json, ..Default::default() })?;
    let again = api::load_bytes(&json, &LoadOptions::default())?;
    Ok(())
}
```

### Reading a document as events

A document too large for memory can be read value by value, each with its path, from a buffer that
your program refills; this takes no more memory than the longest string and the nesting depth:

```rust
use jdai::json::JsonReadOptions;
use jdai::json_events::{Event, EventParser, Step};
use std::io::Read;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut file = std::fs::File::open("huge.json")?;
    let mut parser = EventParser::new(JsonReadOptions::default());
    let (mut buf, mut at, mut eof) = (Vec::new(), 0, false);
    loop {
        match parser.next(&buf, &mut at, eof)? {
            Step::Event(Event::Leaf(path, value)) => println!("{path:?}: {value:?}"),
            Step::Event(_) => {}                    // the end of a list or an object
            Step::More => {                         // drop what was read, and read on
                buf.drain(..at);
                at = 0;
                eof = file.by_ref().take(1 << 16).read_to_end(&mut buf)? == 0;
            }
            Step::End => break,
        }
    }
    Ok(())
}
```

`binary_events::BinaryParser` does the same for BJData, UBJSON and MessagePack, giving typed arrays item
by item, and `yaml_events::YamlParser` for YAML. The few parts that have to be read whole first, such
as column-major arrays and YAML flow collections, are listed in the
[documentation](https://docs.rs/jdai) of each module.

To build your own data structures from a document that fits in memory, implement `builder::Builder` and
pass it to `api::load_to` or `api::load_bytes_to`: it is called for each value, with JData annotations
already decoded, and no `Value` tree is made.

### The jdata syntax

The C++ library's `neurojson::jdata` is written like
[nlohmann/json](https://github.com/nlohmann/json). The same forms work on jdai-rs's `Value`,
in the manner of Rust's serde_json:

```rust
use jdai::syntax::{matrix, zeros};
use jdai::{jdai_define_type, jdata, Value};

let mut j = jdata!({
    "name": "scan",
    "tags": ["a", "b"],                                  // a list
    "affine": (matrix(&[[1., 0.], [0., 1.]])),           // a typed 2x2 double array
    "spectrum": (vec![0.0f64; 1024])                     // a typed 1-D array
});
j["img"] = zeros::<f32>(&[181, 217, 181])?;              // a typed N-D array of zeros
j["meta"]["subject"] = "s01".into();                     // members are created on assignment
j["tags"].push("c");
let name: String = j["name"].get_as()?;
let s: Vec<f64> = j["spectrum"].get_as()?;               // from a typed array or a list
let mut img = j["img"].view_mut::<f32>()?;               // a typed view: get, set, shape
img.set(&[90, 108, 90], 1.0);
for (key, value) in j.items() { /* ... */ }

#[derive(Debug, PartialEq)]
struct Point { x: f64, y: f64, label: String }
jdai_define_type!(Point, x, y, label);

let pts = vec![Point { x: 1., y: 2., label: "a".into() }];
let p = Value::from(&pts[..]);                           // records: a structure of arrays in BJData
let again: Vec<Point> = p.get_as()?;
```

| C++ (`neurojson::jdata`) | Rust (`jdai::Value`) |
|---|---|
| `jdata j = {{"name", "scan"}, {"tags", {"a", "b"}}};` | `let j = jdata!({"name": "scan", "tags": ["a", "b"]});` |
| `j["meta"]["subject"] = "s01";` | `j["meta"]["subject"] = "s01".into();` |
| `j["tags"].push_back("c");` | `j["tags"].push("c");` |
| `std::string s = j["name"];`, `j["name"].get<std::string>()` | `let s: String = j["name"].get_as()?;` |
| `j.at("name")` (throws when missing) | `j.at("name")?` |
| `for (auto& el : j.items())` | `for (key, value) in j.items()` |
| `std::vector<double>(1024)` as a value | `Value::from(vec![0.0f64; 1024])`, a typed 1-D array |
| `matrix({{1., 0.}, {0., 1.}})`, `zeros<float>({181, 217, 181})`, `ndarray(dims, data)` | `matrix(&[[1., 0.], [0., 1.]])`, `zeros::<f32>(&[181, 217, 181])?`, `ndarray(&dims, &data)?` |
| `auto img = j["img"].nd<float>(); img(90, 108, 90) = 1.0f;` | `let mut img = j["img"].view_mut::<f32>()?; img.set(&[90, 108, 90], 1.0);` |
| `JDAI_DEFINE_TYPE(Point, x, y, label)` | `jdai_define_type!(Point, x, y, label);` |
| `jdata::parse(text)`, `j.dump(2)` | `jdai::json::parse(text)?`, `jdai::json::dump(&j, &options)?` |

Where it differs from C++, it follows Rust's conventions:

- Reading a member or item that is not there (`j["nope"]`) gives null, as in serde_json; the
  C++ const `operator[]` throws. Use `j.at("nope")?` to get an error.
- Indexing a value that is not an object with a key, or one that is not a list with an index,
  panics, as Rust's containers do. `get_mut`, `at_mut` and `index_mut_opt` return `None` or an
  error instead.
- A typed view reads and writes elements with `get(&[i, j, k])` and `set(&[i, j, k], x)`, not a
  reference: the library crate forbids `unsafe` code.
- A list of numbers written in `jdata!` is a list, as C++'s braces make one; a `Vec` of numbers is
  a typed array. In a `jdata!` literal, an expression containing commas or braces goes in
  parentheses.
- `jdai_define_type!` lists every field of the struct, and reading fails when a member is
  missing.

Reading and changing parts of a file:

```rust
use jdai::chunks::ChunkedArray;

let mut lo = LoadOptions::default();
lo.keys = vec!["n".into()];                         // only this member is parsed
let part = api::load("scan.pmat", &lo)?;

api::update("scan.pmat", "n", &Value::from(8), &o)?;   // in place

let mut img = ChunkedArray::default();
if img.open("scan.pmat", "image", &LoadOptions::default())? {
    let slice = img.read(&[0, 0, 10], &[128, 128, 11])?;   // decodes only the tiles it meets
}
```

The modules of the `jdai` crate: `api` (load, save, update, repack), `value` (the value tree and
N-D arrays), `json`, `bjdata`/`bjwrite`, `msgpack` and `yaml` (the parsers and writers with all
their options), `jdata` (the annotations), `mmap` (JSON-Mmap tables), `chunks` (tiled arrays) and
`builder` (parsing into your own data structures), and `syntax` (the jdata syntax above). The codecs are in the `jdai-codecs` crate.
`cargo doc --open` documents them all, and [examples/rust](https://github.com/NeuroJSON/jdai-rs/tree/main/examples/rust) has complete programs
(`cargo run --release -p jdai --example arrays`).

## Using jdai-rs in Python

Build the module and put it on the Python path (it needs numpy):

```shell
cargo build --release -p jdai-python
cp target/release/libjdai_python.so /some/dir/jdai.so      # macOS: libjdai_python.dylib; Windows: jdai_python.dll as jdai.pyd
export PYTHONPATH=/some/dir
```

It is the same module, with the same functions and options, as the C++ jdai's
(`pip install jdai`), so the two are interchangeable:

```python
import numpy as np
import jdai

obj = {"name": "scan", "image": np.zeros((256, 256, 64), np.uint16), "tags": ["a", "b"]}

jdai.save(obj, "scan.bjd", compression="zstd")   # the format from the file name
back = jdai.load("scan.bjd")                     # numpy arrays come back with their dtype and shape

b = jdai.dumps(obj)                              # BJData bytes
t = jdai.dumps(obj, format="json", indent=2)     # JSON text (arrays as JData annotations)
obj = jdai.loads(b)

ann = jdai.encode(obj, compression="zlib")       # the JData-annotated form (dicts)
obj = jdai.decode(ann)
```

Reading and changing part of a file:

```python
jdai.save({"meta": {"subject": "s01"}, "image": vol, "n": 7}, "scan.pmat",
          compression="zstd", shuffle=True, chunks="auto")  # N-D tiles, with a JSON-Mmap table

jdai.load("scan.pmat", keys="n")                  # 7: only those bytes are parsed
jdai.load("scan.pmat", keys="$.meta.subject")     # a JSON-Mmap path
jdai.load_region("scan.pmat", "image", (90,))     # one slice: only the tiles it meets are decoded
jdai.update("scan.pmat", "n", 8)                  # in place
jdai.update_region("scan.pmat", "image", (slice(0, 32), slice(0, 32), slice(0, 32)), block)

jdai.save({"x": x}, "raw.bjd", align=64)          # uncompressed arrays aligned in the file
v = jdai.load("raw.bjd", view=True)               # ... and read as zero-copy views of it
```

`jdai.set_threads(n)` sets the number of threads. Strings and keys that are not valid UTF-8 are
kept: they arrive as `surrogateescape`-decoded `str` and are written back as the same bytes.
[crates/jdai-python/README.md](https://github.com/NeuroJSON/jdai-rs/blob/main/crates/jdai-python/README.md) describes every function and option,
how Python values are stored, and what differs from the C++ module.

## Using jdai-rs in MATLAB and GNU Octave

jdai-rs gives [jsonlab](https://github.com/NeuroJSON/jsonlab) a compiled backend: the `jdai`
class and the MEX file behind it, `jdai_mex`. With both on the path, jsonlab's `loadjson`,
`loadbj`, `loadubjson`, `loadyaml`, `loadmsgpack`, `savejson`, `savebj`, `saveyaml` and
`savemsgpack` use it by themselves, with the same results as jsonlab's own `.m` code and many
times faster. Anything the MEX does not handle (a `containers.Map`, a list of codecs, ...) falls
back to the `.m` code.

To build it (with MATLAB's `mex` when MATLAB is found, otherwise Octave's `mkoctfile`):

```shell
make matlab
```

or, from MATLAB or Octave:

```matlab
cd crates/jdai-matlab/matlab
make_jdai
```

Then:

```matlab
addpath('/path/to/jsonlab');
addpath('/path/to/jdai-rs/crates/jdai-matlab/matlab');

data = loadbj('scan.bjd');                 % jdai-rs does the work
savejson('', data, 'FileName', 'scan.json', 'Compression', 'zlib');

[data, needdecode] = jdai.loadbj('scan.bjd');      % or call it directly
bytes = jdai.savebj('', data, 'Compression', 'zstd');
z = jdai.zip(uint8(bytes), 'zstd');                % raw bytes; jdai.unzip(z, 'zstd') reverses it
jdai.threads(4);
jdai.version()
```

jsonlab's `Backend` option chooses: `'auto'` (the default) uses the MEX when it is there, `'mex'`
requires it, `'m'` never uses it. `make matlab-test JSONLAB=... JDAI_CPP=...` checks the MEX
against jsonlab's `.m` code with the C++ jdai's test suite. The MEX is tested in GNU Octave on
every commit; see [crates/jdai-matlab/README.md](https://github.com/NeuroJSON/jdai-rs/blob/main/crates/jdai-matlab/README.md) for the details.

## Using jdai-rs in C and Fortran

The C library has the same interface as the C++ jdai's: the header `jdai.h` (in
`crates/jdai-ffi/include/jdai`) with its `jdai_*` functions and the `JData` table, which reads
as the other languages do:

```c
#include <stdio.h>
#include "jdai/jdai.h"

int main(void) {
    double affine[4][4] = {{1, 0, 0, -90}, {0, 1, 0, -126}, {0, 0, 1, -72}, {0, 0, 0, 1}};

    jdai_value* doc = JData.object();
    JData.set(doc, "name", JData.string("scan"));            /* set and append take ownership */
    JData.set(doc, "age", JData.integer(31));
    JData.set(doc, "affine", JData.matrix(JDAI_DOUBLE, 4, 4, affine));   /* a typed 4x4 */
    JData.set(doc, "subject", JData.parse("{\"id\": \"s01\"}"));

    jdai_save_options o = JData.options();
    o.compression = "zstd";
    JData.save_with("scan.pmat", doc, &o);                   /* or JData.save(path, doc) */

    jdai_value* back = JData.load("scan.pmat");
    printf("%s\n", JData.as_string(JData.get(back, "name"), NULL));
    printf("%s\n", JData.as_string(JData.get(back, "$.subject.id"), NULL));  /* or "/subject/id" */
    char* text = JData.dumps(back, 2);                       /* JSON text */
    puts(text);
    JData.release_buffer(text);
    JData.release(back);
    JData.release(doc);
    return 0;
}
```

```shell
cc -Icrates/jdai-ffi/include hello.c target/release/libjdai.a -lpthread -ldl -lm -o hello
```

Functions return NULL, or a negative number, on failure, and `JData.error()` says why. Strings
returned by `as_string` stay valid as long as their value. N-D arrays
are exchanged with other libraries as [DLPack](https://dmlc.github.io/dlpack) tensors
(`jdai_to_dlpack`, `jdai_from_dlpack`). The C++ jdai's Fortran 2008 module (`bindings/fortran/jdai.f90`
in the jdai repository) builds against this library unchanged; `crates/jdai-ffi/tests/run_c_tests.sh`
runs its test suite, with the C tests, on every commit. See
[crates/jdai-ffi/README.md](https://github.com/NeuroJSON/jdai-rs/blob/main/crates/jdai-ffi/README.md).

## Using jdai-rs in JavaScript (WebAssembly)

The WebAssembly module is built with Cargo and `wasm-bindgen`, for browsers and Node.js 18 or
later:

```shell
rustup target add wasm32-unknown-unknown
cargo build -p jdai-wasm --target wasm32-unknown-unknown --release
wasm-bindgen target/wasm32-unknown-unknown/release/jdai_wasm.wasm \
    --out-dir pkg --target web                 # or --target nodejs
cp crates/jdai-wasm/js/jdai-api.js pkg/
```

`jdai-api.js` reads one member of a JSON-Mmap file, or a region of a chunked array, through
`File.slice` or HTTP Range requests, so a gigabyte-sized file is never downloaded whole:

```js
import init, * as wasm from './pkg/jdai_wasm.js';
import { api } from './pkg/jdai-api.js';
await init();
const jd = api(wasm);

const v = wasm.load(bytes, {});                  // a document, N-D arrays as { data, shape, dtype, ... }
const b = wasm.save(v, { compression: 'zstd' });

const f = await jd.open('https://example.org/atlas.pmat');   // a URL, a File or a Blob
const meta = await f.get('$.meta');              // only that member's bytes are fetched
```

The module has `load`, `loads`, `save`, `dumps`, `convert`, `encode`, `decode`, `compress`,
`decompress`, `mmap_table`, `chunk_decode`, `version`, `threads` and `set_threads`. `xz` is left
out of the WebAssembly build. [crates/jdai-wasm/README.md](https://github.com/NeuroJSON/jdai-rs/blob/main/crates/jdai-wasm/README.md) describes
the options, the partial reads, the worker pool and the differences from the C++ build.

## The jdaiconv command line tool

`jdaiconv` converts between the formats, compressing arrays on the way:

```shell
jdaiconv data.json data.bjd                      # JSON to BJData
jdaiconv -z zstd -s data.bjd data.jdt            # to JSON with zstd-compressed, shuffled arrays
jdaiconv -z zlib --chunks auto vol.bnii vol.pmat # N-D tiles, with a JSON-Mmap table
jdaiconv -z slabelac --chunks auto seg.bnii seg.pmat   # a label volume
jdaiconv --align 64 vol.bnii vol_aligned.bjd     # uncompressed arrays at multiples of 64 bytes
jdaiconv -p data.bjd                             # a summary of the structure
jdaiconv -v data.bjd                             # only check that it parses
```

`jdaiconv -h` lists the options.

## Choosing the options

How an array is stored decides what reading it costs. A compressed array is always decoded; one
compressed as a single payload is decoded whole, even to read one slice; one stored in N-D tiles
is decoded only where a read meets it. The options are named as in Python; in Rust they are
fields of `SaveOptions::jdata` (`compression`, `level`, `shuffle`, `chunks`/`chunk_auto`,
`block_bytes`, `compress_min`).

| the data, the need | options |
|---|---|
| **The recommended default:** numeric arrays, small files and fast reads | `.pmat`, `compression="zstd"`, `shuffle=True`, `chunks="auto"` |
| Files every reader can open (jsonlab without toolboxes, Python's standard library) | `compression="zlib"`, with `shuffle` and `chunks` as above |
| The fastest saves and loads, size second | `compression="lz4"`, `shuffle=True` |
| Whole arrays, never read in part | `compression="zstd"`, `shuffle=True`: arrays of 1 MiB or more are stored in blocks of 256 KiB, saved and loaded on all threads |
| The smallest files (archives) | `compression="zstd"`, `shuffle=True`, `chunks=False`: one payload per array, a few percent smaller |
| The fastest reads of large arrays from a local disk | no compression, `.pmat`, `load(..., view=True)` |
| Slices or blocks of big arrays, updated in place | `chunks={"shape": "auto", "index": True, "slack": 16}`, then `load_region` / `update_region` |
| Label volumes (segmentations, atlases, masks) | `compression="slabelac"`, `chunks="auto"` (about a third of zlib's size) |
| Many small arrays | no compression (arrays of up to 300 elements are left alone by default) |
| Documents of many small values | `.pmat`, then `load(..., keys=...)` and `update` for single members |
| Text that people read or edit | `.json`/`.jmat` with the same options |

The C++ jdai's [README](https://github.com/NeuroJSON/jdai#performance) explains these choices
and compares the formats with HDF5, Arrow, Parquet and Blosc2; jdai-rs writes the same
files. It loads large shuffled arrays about as fast; saving large arrays of doubles still takes longer.

## Compatibility with the C++ jdai

jdai-rs is a port, not a new format: the C++ jdai is the reference for every stream, option and
behaviour, and the two are checked against each other.

- **Files:** for every format, codec, shuffle and tile setting, jdai-rs writes the same bytes
  as the C++ jdai (0.3.0; earlier versions wrote chunk indexes of 8-byte offsets), and reads
  every file the C++ library writes. The test suite compares against reference outputs of the C++ library in both directions. (One exception: `lzip`, and possibly
  `lzma`, at levels 1 to 4, where the two encoders' fast parsers differ; the files still read
  back the same in both libraries.)
- **Interfaces:** the Python module, the C header, the MATLAB/Octave MEX and `jdaiconv` take the
  same function names, options and values. In MATLAB and Octave, the C++ jdai's test suite gives
  the same results with either MEX file.
- **Differences:** a JavaScript string cannot hold bytes that are not UTF-8, so the WebAssembly
  module replaces them (with U+FFFD); the C and Python interfaces keep them exactly, as C++ does.
  `xz` is not in the WebAssembly build. YAML is experimental in both libraries.

## Performance

On the C++ jdai's own benchmark (ported to Rust in `crates/jdai-bench`; 2048 x 2048 arrays of
random, smooth, zero and integer data, nested documents and JSON-Mmap files, in six formats),
jdai-rs 0.3.0 saves faster than the C++ jdai 0.3.0 overall, 0.67 s against 0.90 s, and loads as fast,
0.70 s each (16 cores, files in `/dev/shm`, best of 15 runs). The file sizes match on every row. Summed over the six array cases, in milliseconds:

| format | save, C++ | save, Rust | load, C++ | load, Rust |
|---|---:|---:|---:|---:|
| BJData, uncompressed |  9.7 |  9.7 | 6.2 | 4.9 |
| zlib | 119.2 | 68.7 | 33.2 | 36.5 |
| zstd | 76.1 | 64.2 | 12.2 | 13.7 |
| lz4 | 19.3 | 23.6 |  6.5 | 6.4 |
| JSON + zstd | 197.7 | 146.9 | 79.4 | 65.3 |
| MessagePack | 217.5 | 97.9 | 333.6 | 365.9 |

Loads of zlib, zstd and MessagePack are about 10% slower than C++, and lz4 saves about 20% slower. In MATLAB and Octave, the jdai-rs MEX
runs within about 15% of the C++ MEX. `sh bench/parity.sh` runs both libraries' benchmarks side by
side on your machine; [bench/README.md](https://github.com/NeuroJSON/jdai-rs/blob/main/bench/README.md) has the details.

## Project layout

jdai-rs is a Cargo workspace:

| crate | contents |
|---|---|
| `crates/jdai` | the library: the value tree, JSON, BJData, UBJSON, MessagePack, YAML, JData, JSON-Mmap, tiled arrays |
| `crates/jdai-codecs` | the codecs: zlib/gzip (block-parallel), zstd, lz4/lz4hc, lzma, lzip, xz, labelac/slabelac, base64, shuffle |
| `crates/jdai-mmap` | memory-mapped files and large allocations, the one home of the library's `unsafe` |
| `crates/jdaiconv` | the command line converter |
| `crates/jdai-ffi` | the C library and `jdai.h` |
| `crates/jdai-python` | the Python module |
| `crates/jdai-wasm` | the WebAssembly module and `jdai-api.js` |
| `crates/jdai-matlab` | the MATLAB/Octave MEX file and the `jdai` class |
| `crates/jdai-bench` | the benchmark harness |

Beside them: [examples/](https://github.com/NeuroJSON/jdai-rs/blob/main/examples/README.md) (Rust, Python, C and Fortran programs),
[bench/](https://github.com/NeuroJSON/jdai-rs/blob/main/bench/README.md) (the benchmark against the C++ jdai), `tests/` (the Python suite and the
C++ library's reference outputs) and [licensing.json](https://github.com/NeuroJSON/jdai-rs/blob/main/licensing.json).

The CI builds and tests every crate on Linux, macOS and Windows, builds the WebAssembly module,
runs the C, Python and Octave tests, and checks the formatting.

## Contribution and Feedback

jdai-rs is an open-source project. You can use it and modify it as you wish, and contribute your
changes back so that everyone else can enjoy the improvement. Get the source code with

```shell
git clone https://github.com/NeuroJSON/jdai-rs.git
```

or browse it at https://github.com/NeuroJSON/jdai-rs, and submit your changes as a "pull
request" on GitHub. The project maintainer, Dr. Qianqian Fang, will review the changes and
choose to accept them.

Before committing, run

```shell
make pretty        # cargo fmt
make check         # formatting, clippy with warnings as errors, and the tests
```

A change to a stream format or a codec should keep the output byte-identical to the C++ jdai's;
the tests under `tests/reference` check it.

Please use the NeuroJSON forum for questions and feedback:
[NeuroJSON forum](https://github.com/orgs/NeuroJSON/discussions)

## Acknowledgement

jdai-rs's parsers, writers, and its DEFLATE, Zstandard and labelac codecs are its own (ported from
the C++ jdai). [licensing.json](https://github.com/NeuroJSON/jdai-rs/blob/main/licensing.json) lists the third-party code in the tree and the
crates it is built with:

1. **LZ4**: https://github.com/lz4/lz4 (version 1.10.0)
   - Copyright (c) 2011-2020, Yann Collet
   - License: BSD 2-Clause License (`crates/jdai-codecs/src/lz4/LICENSE-LZ4`)
   - Used for: the lz4 and lz4hc codecs, ported to Rust so that their blocks match the C library's
2. **lzma-sdk-rs**: https://github.com/danifunker/lzma-sdk-rs (version 0.2301.1, vendored in
   `third_party/lzma-sdk-rs` with an end-of-stream marker and a non-panicking decoder added, and
   published as the crate `jdai-lzma` 0.2301.2)
   - Copyright (c) 2026, Dani Sarfati; a port of the LZMA SDK by Igor Pavlov (public domain)
   - License: BSD 3-Clause License (`third_party/lzma-sdk-rs/LICENSE`)
   - Used for: the lzma and lzip codecs
3. **DLPack**: https://github.com/dmlc/dlpack (version 1.1)
   - License: Apache License 2.0 (`crates/jdai-ffi/third_party/dlpack/LICENSE`)
   - Used for: the tensor structs of the C interface (header only)
4. **Crates** fetched by Cargo: `ryu` (Apache 2.0 or Boost; the shortest digits of doubles),
   `memmap2`, `libc`, `pyo3`, `wasm-bindgen` and `js-sys` (MIT or Apache 2.0), `memchr` (MIT or
   Unlicense), and `numpy` (rust-numpy, BSD 2-Clause)
