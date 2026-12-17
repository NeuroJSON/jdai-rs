# jdai-rs in WebAssembly

jdai-rs compiled to WebAssembly with Cargo and [wasm-bindgen](https://rustwasm.github.io/wasm-bindgen/),
for browsers and Node.js. It loads, saves and converts JSON, BJData, UBJSON, MessagePack and YAML
with JData annotations, and its output is byte for byte what native jdai-rs (and the C++ jdai)
writes. It brings to JavaScript:

- **The codecs:** zlib, gzip, lz4, lz4hc, zstd, lzma and lzip, and the experimental labelac and
  slabelac for label arrays (`xz` is left out: its liblzma is C).
- **Partial reads:** open a File, a Blob or a URL that carries a JSON-Mmap table (`.pmat`,
  `.jmat`, `.bmmap`, `.jmmap`), and read one value, or one region of a chunked array, through
  `File.slice` or HTTP Range requests. A gigabyte-sized file is never read whole.
- **Parallel decoding:** `pool()` decodes the tiles of a chunked array in Web Workers (or Node.js
  worker threads), on any page.

It is a port of the C++ jdai's Emscripten build (`bindings/wasm`), with the same option names;
see [the differences](#differences-from-the-c-build) below.

## Build

You need the `wasm32-unknown-unknown` target and the `wasm-bindgen` command line tool, of the same
version as the `wasm-bindgen` crate in `Cargo.lock` (0.2.130 at this writing):

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130

cargo build -p jdai-wasm --target wasm32-unknown-unknown --release
wasm-bindgen target/wasm32-unknown-unknown/release/jdai_wasm.wasm \
    --out-dir pkg --target web               # for browsers; --target nodejs for Node.js
cp crates/jdai-wasm/js/jdai-api.js pkg/
```

`pkg/` then holds:

| file | what it is |
|---|---|
| `jdai_wasm.js`, `jdai_wasm_bg.wasm` | the module and its glue. The `.wasm` is about 1.0 MB, 0.4 MB gzipped |
| `jdai_wasm.d.ts` | TypeScript declarations of the module's functions |
| `jdai-api.js` | the JavaScript layer over the module: `open()` for partial reads, `pool()`, `NDArray` |

## Use

In a browser (an ES module; build with `--target web`):

```html
<script type="module">
import init, * as wasm from './pkg/jdai_wasm.js';
import { api } from './pkg/jdai-api.js';

await init();                                   // fetches and compiles jdai_wasm_bg.wasm
const jd = api(wasm);

const v = jd.load(bytes);                       // any format, JData decoded
v.vol;                                          // an N-D array: { data, shape, dtype, order, complex }
const b = jd.save(v, { compression: 'zstd', shuffle: true });       // BJData bytes
const j = jd.convert(b, { format: 'json', compression: 'lzma' });  // no JavaScript values made

const f = await jd.open(fileFromInput);         // or a Blob, or a URL
f.keys();                                       // the members its JSON-Mmap table locates
const meta = await f.get('meta');               // reads only that member's bytes

const c = await f.chunked('vol');               // a chunked array, read tile by tile
const block = await c.region([0, 0, 0], [64, 64, 1]);   // fetches and decodes only its tiles
</script>
```

In Node.js 18 or later (build with `--target nodejs`):

```js
import { createRequire } from 'module';
import { api } from './pkg/jdai-api.js';
const jd = api(createRequire(import.meta.url)('./pkg/jdai_wasm.js'));
```

### Values

| JavaScript | stored as | read back as |
|---|---|---|
| `null`, booleans, strings | null, true/false, UTF-8 strings | the same |
| numbers | an integer type when whole, else double | numbers (a 64-bit integer beyond 2^53 as a `BigInt`) |
| `BigInt` | int64 / uint64 | `BigInt` |
| arrays, objects | arrays, objects | the same |
| typed arrays (`Float64Array`, `Int16Array`, ...) | a typed 1-D array | an N-D array object |
| `{ data, shape, dtype, order, complex }` (an `NDArray`) | a typed N-D array; `order` `'C'` or `'F'`; complex data interleaved | the same |

Strings are UTF-16 in JavaScript: a string or key holding bytes that are not UTF-8 is converted
with U+FFFD in their place when it crosses into JavaScript.

### Functions

The module (`wasm`) and `jd = api(wasm)` have the same functions; `jd`'s options are optional.

| call | what it does |
|---|---|
| `load(bytes, {format, decode, order, soa, numericArrays, keys, mmap})` | parses and JData-decodes bytes (a `Uint8Array`, an `ArrayBuffer`, or a string of JSON or YAML text) into JavaScript values |
| `loads(text, {...})` | parses JSON or YAML text |
| `save(value, {format, compression, level, compressMin, shuffle, compact, keepOrder, soa, indent, floatDigits, encode, mmap})` | serializes a value into bytes; BJData by default |
| `dumps(value, {...})` | a value as JSON text |
| `convert(bytes, {from, ...save options})` | re-encodes from one format or codec to another inside WebAssembly, without making JavaScript values |
| `encode(value, {...})`, `decode(value, {order})` | JData-annotates a value's N-D arrays, and back |
| `compress(method, bytes, level)`, `decompress(method, bytes, size)` | the raw codecs (`size`: the decompressed size, needed by lz4; 0 otherwise) |
| `mmap_table(bytes, json)`, `chunk_decode(...)` | the pieces `open()` and `chunked()` are built on |
| `version()`, `threads()`, `set_threads(n)` (`jd.threads(n)`) | the version and the thread count |

`jdai-api.js` adds:

| call | what it does |
|---|---|
| `jd.open(src)` → `{size, table, meta, keys(), paths(), locate(path), get(path), chunked(path, opts)}` | partial reads through a JSON-Mmap table. `src` is a File, a Blob, a URL, or `{size(), read(offset, length)}`. A file without a table is read whole on the first `get` |
| `f.chunked(path, {cacheBytes, pool})` → `{shape, dtype, chunks, region(lo, hi), prefetch(lo, hi), isCached(lo, hi), stats}` | a chunked array (`_ArrayChunks_` with an `_ArrayChunkIndex_`, as `jdaiconv --chunks auto --chunk-index` writes it) read tile by tile: a region fetches and decodes only the tiles it meets, and keeps them (256 MiB by default) |
| `jd.pool({script, workers})` → `{size, decode(...), close()}` | workers that each load their own copy of the module and decode tiles in parallel; pass it as `chunked(path, { pool })`. `script`: the module's `.js` (a URL in a browser; in Node.js, the nodejs-target `jdai_wasm.js` next to `jdai-api.js` by default). Up to 8 workers by default |
| `jd.NDArray` | the N-D array class: `new jd.NDArray(data, shape, dtype, order, complex)` |

## Tests

```sh
make wasm-test        # the worker pool's logic, against a stand-in module (any Node.js)
make wasm-e2e         # the real module: builds it, writes chunked fixtures with jdaiconv, and
                      # reads their tiles through the pool (needs Node.js 14 or later)
```

The CI builds the module for `wasm32-unknown-unknown` on every commit. The conversions it does
are the native library's, which the workspace's tests check against the C++ jdai byte for byte.

## Differences from the C++ build

| | C++ jdai (Emscripten) | jdai-rs (wasm-bindgen) |
|---|---|---|
| toolchain | Emscripten (`em++`, or Docker) | Cargo and wasm-bindgen; no C compiler |
| threads | a pthreads build for cross-origin isolated pages | one thread; `pool()` gives Web Workers on any page |
| `xz` | in | left out (`lzma` and `lzip` are in) |
| smaller builds | `CODECS=min`, `FORMATS=min`, `WRITERS=off`, `-Oz` (down to 219 kB) | not yet: one full build |
| loading | a `<script>` and `jdai.init()` | ES modules: `init()` and `api(wasm)` |
| `chunked()` | `region`, `slice`, `prefetch` | `region`, `prefetch` (a slice is a region one element thick) |

## Notes and limits

- **Memory:** wasm32 heaps stop at 4 GB, and bytes are copied into and out of the heap, so a
  single array (or one decompressed payload) must fit. Chunked arrays and JSON-Mmap partial
  reads keep each piece small.
- **Threads:** the module runs on the thread that calls it; a long call on a page's main thread
  blocks the page, so prefer a Worker, and `pool()` for chunked arrays.
- **Files:** WebAssembly has no file system here: pass bytes, or use `open()` for partial reads.
- **Chunked writing:** `save` has no `chunks` option yet; write chunked files with `jdaiconv`
  (`--chunks auto --chunk-index`) or the native libraries.
