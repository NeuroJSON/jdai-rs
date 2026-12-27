// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// jdai-api.js: the JavaScript layer over the jdai-wasm WebAssembly module, the
// counterpart of jdi/bindings/wasm/jdai-api.js. The wasm-bindgen module already
// gives load, loads, save, dumps, convert, encode, decode, compress,
// decompress, mmap_table and chunk_decode; this adds the piece those are built
// for — opening a File, Blob or URL that carries a JSON-Mmap table and reading
// one value, or one tile of a chunked array, through a File.slice or an HTTP
// Range, so a gigabyte-sized file is never read whole:
//
//     import init, * as wasm from './jdai_wasm.js';   // wasm-bindgen --target web
//     import { api } from './jdai-api.js';
//     await init();
//     const jd = api(wasm);
//
//     const v = jd.load(bytes);                    // any format, JData decoded
//     const b = jd.save(v, { compression: 'zstd' });
//     const f = await jd.open(file);               // a File, Blob, URL or reader
//     f.keys();                                    // the members its table locates
//     const vol = await f.get('vol');              // reads only that member's bytes
//     const c = await f.chunked('vol');            // a chunked array, tile by tile
//     await c.region([0, 0, 0], [48, 40, 24]);     // one region of it
//
// In Node.js, load the module the nodejs target generated and pass it in:
// `api(require('./jdai_wasm.js'))`.

// The element types in the C++ binding's order, and the typed-array constructor
// and byte width of each, so a decoded tile becomes the array the caller expects.
const DTYPES = [
    'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64',
    'half', 'single', 'double', 'logical', 'char', 'byte',
];
const CTORS = [
    Int8Array, Uint8Array, Int16Array, Uint16Array, Int32Array, Uint32Array,
    typeof BigInt64Array !== 'undefined' ? BigInt64Array : null,
    typeof BigUint64Array !== 'undefined' ? BigUint64Array : null,
    Uint16Array, Float32Array, Float64Array, Uint8Array, Uint8Array, Uint8Array,
];
const SIZEOF = [1, 1, 2, 2, 4, 4, 8, 8, 2, 4, 8, 1, 1, 1];

/** An N-D array: dtype (a jdai type name), shape, order ('C' row-major or 'F'
 *  column-major), complex (data then holds interleaved real/imaginary pairs)
 *  and data (a typed array) — the shape the WebAssembly module gives back. */
class NDArray {
    constructor(data, shape, dtype, order, complex) {
        this.data = data;
        this.shape = shape || [data.length];
        this.dtype = dtype || dtypeOfArray(data);
        this.order = order || 'C';
        this.complex = !!complex;
    }
}

function dtypeOfArray(a) {
    if (a instanceof Float64Array) return 'double';
    if (a instanceof Float32Array) return 'single';
    if (a instanceof Int8Array) return 'int8';
    if (a instanceof Uint8Array || a instanceof Uint8ClampedArray) return 'uint8';
    if (a instanceof Int16Array) return 'int16';
    if (a instanceof Uint16Array) return 'uint16';
    if (a instanceof Int32Array) return 'int32';
    if (a instanceof Uint32Array) return 'uint32';
    if (typeof BigInt64Array !== 'undefined' && a instanceof BigInt64Array) return 'int64';
    if (typeof BigUint64Array !== 'undefined' && a instanceof BigUint64Array) return 'uint64';
    throw new Error('jdai: no element type for ' + Object.prototype.toString.call(a));
}

/** The typed-array constructor and element width of a jdai element type. */
function dtypeInfo(dtype) {
    const k = DTYPES.indexOf(dtype);
    if (k < 0) throw new Error('jdai: unknown element type ' + dtype);
    return { ctor: CTORS[k], es: SIZEOF[k] };
}

/** The numbers of an N-D array's shape or chunk list, be it a number, an array
 *  or an N-D array. */
const numbers = (v) =>
    v === null || v === undefined
        ? []
        : typeof v === 'number'
          ? [v]
          : Array.from(v.data !== undefined ? v.data : v, Number);

// ---------------------------------------------------------------------------
// reading parts of a File, Blob or URL through its JSON-Mmap table
// ---------------------------------------------------------------------------

/** A reader of a source's bytes: a File or Blob (sliced), a URL (HTTP Range),
 *  or a custom { size(), read(offset, length) }. o: batch, parallel (the URL's
 *  multi-range requests). */
function reader(src, o) {
    o = o || {};

    if (typeof Blob !== 'undefined' && src instanceof Blob) {
        const read = async (off, len) =>
            new Uint8Array(await src.slice(off, off + len).arrayBuffer());
        return {
            size: async () => src.size,
            read,
            readMany: (ranges) => Promise.all(ranges.map(([off, len]) => read(off, len))),
        };
    }

    if (typeof src === 'string' || (typeof URL !== 'undefined' && src instanceof URL)) {
        let size;
        return {
            size: async () => {
                if (size === undefined) {
                    const r = await fetch(src, { method: 'HEAD' });
                    size = Number(r.headers.get('content-length'));
                }
                return size;
            },
            read: async (off, len) => {
                const r = await fetch(src, {
                    headers: { Range: 'bytes=' + off + '-' + (off + len - 1) },
                });
                if (!r.ok) throw new Error('jdai: ' + src + ': HTTP ' + r.status);
                const b = new Uint8Array(await r.arrayBuffer());
                // a server that ignores the range sends the whole file
                return r.status !== 206 && off + len < b.length ? b.subarray(off, off + len) : b;
            },
            readMany: (ranges) => fetchRanges(src, ranges, o),
        };
    }

    if (src && typeof src.read === 'function' && typeof src.size === 'function') {
        if (!src.readMany) {
            src.readMany = (ranges) => Promise.all(ranges.map(([off, len]) => src.read(off, len)));
        }
        return src;
    }

    throw new Error('jdai: open() takes a File, a Blob, a URL or a { size, read } reader');
}

/** Several byte ranges of a URL as few multi-range requests as the server
 *  allows: `batch` ranges per request, `parallel` requests at a time. */
async function fetchRanges(src, ranges, o) {
    const batch = o.batch || 180;
    const parallel = o.parallel || 4;
    const out = new Array(ranges.length);

    for (let i = 0; i < ranges.length; i += batch) {
        const group = ranges.slice(i, Math.min(ranges.length, i + batch));
        const spec = group.map(([off, len]) => off + '-' + (off + len - 1)).join(',');
        const r = await fetch(src, { headers: { Range: 'bytes=' + spec } });
        if (!r.ok) throw new Error('jdai: ' + src + ': HTTP ' + r.status);

        const body = new Uint8Array(await r.arrayBuffer());
        const parts = []; // [start, bytes] of what the server sent
        const ct = r.headers.get('content-type') || '';
        const m = /multipart\/byteranges;\s*boundary=("?)([^";]+)\1/i.exec(ct);

        if (r.status === 200) {
            parts.push([0, body]); // the whole file (a server that ignores ranges)
        } else if (!m) {
            const cr = /bytes\s+(\d+)-(\d+)/i.exec(r.headers.get('content-range') || '');
            parts.push([cr ? Number(cr[1]) : group[0][0], body]);
        } else {
            // --boundary, headers with Content-Range, a blank line, then the bytes
            const td = new TextDecoder('latin1');
            let at = 0;
            for (;;) {
                const hdrEnd = indexOfSeq(body, [13, 10, 13, 10], at);
                if (hdrEnd < 0) break;
                const hdr = td.decode(body.subarray(at, hdrEnd));
                const cr = /content-range:\s*bytes\s+(\d+)-(\d+)/i.exec(hdr);
                if (!cr) break;
                const a = Number(cr[1]);
                const n = Number(cr[2]) - a + 1;
                parts.push([a, body.subarray(hdrEnd + 4, hdrEnd + 4 + n)]);
                at = hdrEnd + 4 + n;
            }
        }

        for (let g = 0; g < group.length; g++) {
            const [off, len] = group[g];
            const p = parts.find(([a, b]) => a <= off && off + len <= a + b.length);
            if (!p) {
                throw new Error(
                    'jdai: ' + src + ': the server did not send bytes ' + off + '-' + (off + len - 1),
                );
            }
            out[i + g] = p[1].subarray(off - p[0], off - p[0] + len);
        }
    }

    return out;
}

function indexOfSeq(b, seq, from) {
    for (let i = from; i + seq.length <= b.length; i++) {
        let k = 0;
        while (k < seq.length && b[i + k] === seq[k]) k++;
        if (k === seq.length) return i;
    }
    return -1;
}

/** The JSON-Mmap table of a File, Blob or URL, read from its first bytes;
 *  get(path) reads one value by its locator. A file without a table is read
 *  whole on the first get(). */
async function openMmap(wasm, src, o) {
    const r = reader(src, o);
    const size = await r.size();
    let n = Math.min(size, o.head || 16384); // a table is usually a few hundred bytes
    let table = null;
    let base = 0;
    let json = false;

    for (;;) {
        const head = await r.read(0, n);
        const q = head.indexOf(0x22);
        const s = head.indexOf(0x53); // '"' (JSON) before 'S' (BJData)?
        json = o.format ? o.format === 'json' : q >= 0 && (s < 0 || q < s);
        const t = wasm.mmap_table(head, json);
        if (t !== null && t !== undefined) {
            table = t.table;
            base = t.docbase;
            break;
        }
        if (n >= size || n >= (o.maxHead || (64 << 20))) break; // no table
        n = Math.min(size, n * 4);
    }

    const locators = new Map();
    const meta = {};
    for (const rec of table || []) {
        if (typeof rec[0] === 'string' && rec[0][0] === '$' && Array.isArray(rec[1])) {
            locators.set(rec[0], rec[1]);
        } else {
            meta[rec[0]] = rec[1];
        }
    }

    let whole = null;
    const fmt = json ? 'json' : 'bjdata';

    return {
        size,
        table,
        meta,
        /** The paths the table locates. */
        paths: () => Array.from(locators.keys()),
        /** The top-level member names the table locates. */
        keys: () =>
            Array.from(locators.keys())
                .map((k) => {
                    const m =
                        /^\$\.([^.[\]']+)$/.exec(k) || /^\$\['((?:[^']|\\')*)'\]$/.exec(k);
                    return m ? m[1] : null;
                })
                .filter((k) => k !== null),
        /** The byte range [offset, length] of a path in the file, or null. */
        locate: (path) => {
            const e = locators.get(path);
            return e ? [base + e[0] - 1, e[1]] : null;
        },
        /** A chunked array member, read tile by tile: see chunkedArray. */
        chunked: (path, co) => chunkedArray(wasm, r, locators, base, memberPath(path), co || {}),
        /** The value at a path ("$.name", or a plain member name), read and
         *  decoded alone. */
        get: async (path, lo) => {
            path = memberPath(path);
            const e = locators.get(path);
            if (e) {
                return wasm.load(await r.read(base + e[0] - 1, e[1]), Object.assign({ format: fmt }, lo));
            }
            if (!whole) whole = wasm.load(await r.read(0, size), lo);
            return lookup(whole, path);
        },
    };
}

function memberPath(path) {
    if (path[0] === '$') return path;
    return /^[A-Za-z_][A-Za-z0-9_]*$/.test(path)
        ? '$.' + path
        : "$['" + path.replace(/'/g, "\\'") + "']";
}

/** The value at a path of an already-loaded document. */
function lookup(v, path) {
    const re = /\.([^.[\]']+)|\['((?:[^']|\\')*)'\]|\[(\d+)\]/g;
    let m;
    re.lastIndex = 1;
    while (v !== undefined && v !== null && (m = re.exec(path))) {
        v = m[3] !== undefined ? v[Number(m[3])] : v[m[1] !== undefined ? m[1] : m[2].replace(/\\'/g, "'")];
    }
    return v;
}

/**
 * A chunked N-D array in a file, read tile by tile: its annotation comes from
 * the bytes of the member without its payload, the places of its chunks from
 * its _ArrayChunkIndex_, and each region or slice asked for fetches and decodes
 * only the chunks it meets (chunk_decode). Decoded tiles are kept up to
 * co.cacheBytes (256 MiB by default), so reading the same tiles again needs no
 * fetch.
 */
async function chunkedArray(wasm, r, locators, base, path, co) {
    const a = locators.get(path);
    const z = locators.get(path + '._ArrayZipData_');
    if (!a || !z) {
        throw new Error('jdai: ' + path + " is not located by the file's JSON-Mmap table, or has no payload");
    }

    const a0 = base + a[0] - 1;
    const a1 = a0 + a[1];
    const z0 = base + z[0] - 1;
    const z1 = z0 + z[1];
    const [head, tail] = await r.readMany([
        [a0, z0 - a0],
        [z1, a1 - z1],
    ]);
    // the member's annotation with its payload cut out ('Z' stands for it), so
    // the shape, chunks and index load without the coded bytes
    const bytes = new Uint8Array(head.length + 1 + tail.length);
    bytes.set(head, 0);
    bytes[head.length] = 0x5a; // 'Z'
    bytes.set(tail, head.length + 1);

    const ann = wasm.load(bytes, { format: 'bjdata', decode: false });
    const shape = numbers(ann._ArraySize_);
    const dtype = String(ann._ArrayType_);
    const order = String(ann._ArrayOrder_ || 'r')[0].toLowerCase();
    const index = numbers(ann._ArrayChunkIndex_);
    const method = String(ann._ArrayZipType_ || '');
    const shuffle = Number(ann._ArrayShuffle_ || 0);
    let cs = numbers(ann._ArrayChunks_);

    if (!ann._ArrayChunks_ || index.length < 2) {
        throw new Error('jdai: ' + path + ' has no _ArrayChunks_ with an _ArrayChunkIndex_');
    }
    if (order === 'c' || order === 'f' || ann._ArrayIsComplex_ || ann._ArrayIsSparse_) {
        throw new Error('jdai: chunked reading takes real, dense, row-major arrays');
    }

    const nd = shape.length;
    const { ctor: Ctor, es } = dtypeInfo(dtype);
    cs = shape.map((d, k) => Math.max(1, Math.min(k < cs.length ? cs[k] : d, d)));
    const count = shape.map((d, k) => Math.ceil(d / cs[k]));
    const ntiles = count.reduce((x, y) => x * y, 1);
    if (index.length !== ntiles + 1) {
        throw new Error(
            'jdai: ' + path + ': ' + (index.length - 1) + ' chunks indexed, ' + ntiles + ' expected',
        );
    }
    // the last entry is the end of the list
    if (index[ntiles] !== z[1] - 1) {
        throw new Error('jdai: ' + path + ': the _ArrayChunkIndex_ is not the one of its chunks');
    }

    const cache = new Map(); // tile -> { data } or { value } (a constant tile)
    const limit = co.cacheBytes || (256 << 20);
    const stats = { ranges: 0, fetched: 0, tiles: 0, constants: 0 };
    let cached = 0;

    // a tile's origin and extent in the array
    const origin = (c) => {
        const o = new Array(nd);
        const e = new Array(nd);
        for (let k = nd - 1; k >= 0; k--) {
            const t = c % count[k];
            c = Math.floor(c / count[k]);
            o[k] = t * cs[k];
            e[k] = Math.min(cs[k], shape[k] - o[k]);
        }
        return [o, e];
    };

    // the tiles a region [lo, hi) meets
    const meeting = (lo, hi) => {
        const t0 = lo.map((x, k) => Math.floor(x / cs[k]));
        const t1 = hi.map((x, k) => Math.ceil(x / cs[k]));
        const list = [];
        const walk = (k, c) => {
            if (k === nd) {
                list.push(c);
                return;
            }
            for (let t = t0[k]; t < t1[k]; t++) walk(k + 1, c * count[k] + t);
        };
        walk(0, 0);
        return list;
    };

    const remember = (c, entry) => {
        cache.set(c, entry);
        cached += entry.data ? entry.data.byteLength : 0;
        for (const [k, v] of cache) {
            if (cached <= limit) break; // least recently used first
            if (k !== c) {
                cache.delete(k);
                cached -= v.data ? v.data.byteLength : 0;
            }
        }
    };

    const decode = (c, b) => {
        const [, ext] = origin(c);
        const numel = ext.reduce((x, y) => x * y, 1);
        stats.tiles++;
        if (b[0] !== 0x5b) {
            // not '[': a constant chunk (a number)
            stats.constants++;
            return { value: Number(wasm.load(b, { format: 'bjdata', decode: false })) };
        }
        const out = wasm.chunk_decode(b, method, dtype, shuffle, numel);
        return { data: new Ctor(out.buffer, out.byteOffset, numel) };
    };

    // fetch and decode the tiles not yet cached; adjacent chunks share a range
    const loadTiles = async (list) => {
        const want = list.filter((c) => !cache.has(c)).sort((x, y) => x - y);
        if (!want.length) return;

        const ranges = [];
        const members = [];
        for (const c of want) {
            const off = z0 + index[c];
            const len = index[c + 1] - index[c];
            const last = ranges[ranges.length - 1];
            if (last && last[0] + last[1] + (co.mergeGap || 0) >= off) {
                last[1] = off + len - last[0];
                members[members.length - 1].push(c);
            } else {
                ranges.push([off, len]);
                members.push([c]);
            }
        }

        const got = await r.readMany(ranges);
        stats.ranges += ranges.length;

        // the tiles this fetch brings, each with its coded bytes
        const tiles = [];
        got.forEach((buf, g) => {
            stats.fetched += buf.length;
            for (const c of members[g]) {
                const at = z0 + index[c] - ranges[g][0];
                tiles.push({ c: c, b: buf.subarray(at, at + index[c + 1] - index[c]) });
            }
        });

        if (co.pool) {
            // decode the coded tiles in the worker pool, a constant here (its value
            // is a number, read from the member's own bytes); the pool takes each
            // tile's buffer, so the tiles must not share one after this
            const pool = co.pool;
            await Promise.all(
                tiles.map(async (t) => {
                    const [, ext] = origin(t.c);
                    const numel = ext.reduce((x, y) => x * y, 1);
                    stats.tiles++;
                    if (t.b[0] !== 0x5b) {
                        stats.constants++;
                        remember(t.c, { value: Number(wasm.load(t.b, { format: 'bjdata', decode: false })) });
                        return;
                    }
                    const out = await pool.decode(t.b, method, dtype, shuffle, numel);
                    remember(t.c, { data: new Ctor(out.data, 0, numel) });
                }),
            );
            return;
        }

        tiles.forEach((t) => remember(t.c, decode(t.c, t.b)));
    };

    // [lo, hi) as an N-D array (row-major, extent hi - lo)
    const region = async (lo, hi) => {
        lo = lo.map((x, k) => Math.max(0, Math.min(shape[k], x)));
        hi = hi.map((x, k) => Math.max(lo[k], Math.min(shape[k], x)));
        const ext = hi.map((x, k) => x - lo[k]);
        const out = new Ctor(ext.reduce((x, y) => x * y, 1));
        await loadTiles(meeting(lo, hi));

        for (const c of meeting(lo, hi)) {
            const e = cache.get(c);
            if (!e) throw new Error('jdai: ' + path + ': chunk ' + c + ' was not loaded');
            cache.delete(c); // most recently used
            cache.set(c, e);
            const [o, te] = origin(c);
            const s0 = o.map((x, k) => Math.max(x, lo[k]));
            const s1 = o.map((x, k) => Math.min(x + te[k], hi[k]));
            const run = s1[nd - 1] - s0[nd - 1];
            const idx = s0.slice();

            // every run along the last dimension of the tile's part in the region
            for (;;) {
                let src = 0;
                let dst = 0;
                for (let k = 0; k < nd; k++) {
                    src = src * te[k] + (idx[k] - o[k]);
                    dst = dst * ext[k] + (idx[k] - lo[k]);
                }
                if (e.data) {
                    if (run === 1) out[dst] = e.data[src];
                    else out.set(e.data.subarray(src, src + run), dst);
                } else {
                    out.fill(e.value, dst, dst + run);
                }
                let k = nd - 2;
                while (k >= 0 && ++idx[k] >= s1[k]) {
                    idx[k] = s0[k];
                    k--;
                }
                if (k < 0) break;
            }
        }

        return new NDArray(out, ext, dtype, 'C');
    };

    return {
        path,
        shape,
        dtype,
        chunks: cs,
        grid: count,
        method,
        shuffle,
        annotation: ann,
        stats,
        tilesOf: meeting,
        isCached: (lo, hi) => meeting(lo, hi).every((c) => cache.has(c)),
        prefetch: (lo, hi) => loadTiles(meeting(lo, hi)),
        region,
        /** The 2-D slice at index i of dimension axis, as an N-D array of the
         *  other two dimensions in order. */
        slice: async (axis, i) => {
            const lo = shape.map(() => 0);
            const hi = shape.slice();
            lo[axis] = i;
            hi[axis] = i + 1;
            const v = await region(lo, hi);
            v.shape = v.shape.filter((d, k) => k !== axis);
            return v;
        },
        cachedBytes: () => cached,
        clearCache: () => {
            cache.clear();
            cached = 0;
        },
    };
}

// ---- a pool of workers that decode chunks in parallel ----

/** The code each worker runs (as a string: a Blob in browsers, eval in Node.js
 *  worker_threads). It loads its own copy of the wasm-bindgen module and decodes
 *  the chunks it is sent with chunk_decode, posting each result back. The module
 *  is whatever `script` resolves to: the nodejs-target glue in Node.js (needed
 *  synchronously on require), or a script that leaves the module on self in a
 *  browser. */
function poolWorker(node, script) {
    let post, factory;

    if (node) {
        const wt = require('worker_threads');
        post = (m, t) => wt.parentPort.postMessage(m, t);
        wt.parentPort.on('message', (m) => handle(m));
        factory = require(script);
    } else {
        post = (m, t) => self.postMessage(m, t);
        self.onmessage = (e) => handle(e.data);
        importScripts(script);
        factory = self.jdai_wasm || self.module || self;
    }

    // the nodejs target is usable as soon as it is required; a web-target module
    // whose default export is an init() that loads the .wasm is awaited first
    const ready =
        factory && typeof factory.default === 'function'
            ? factory.default().then(() => factory)
            : Promise.resolve(factory);
    ready.then(
        () => post({ ready: true }),
        (e) => post({ ready: false, error: String((e && e.message) || e) }),
    );

    const now = typeof performance !== 'undefined' ? () => performance.now() : () => Date.now();

    async function handle(m) {
        const M = await ready;
        try {
            const t = now();
            const out = M.chunk_decode(new Uint8Array(m.bytes), m.method, m.dtype, m.shuffle, m.numel);
            // a clean, transferable copy of the result (chunk_decode hands back a
            // view over the module's linear memory)
            const buf = out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
            post({ id: m.id, data: buf, ms: now() - t }, [buf]);
        } catch (e) {
            post({ id: m.id, error: String((e && e.message) || e) });
        }
    }
}

/**
 * A pool of workers that decode the chunks of chunked arrays in parallel, each
 * with its own copy of the WebAssembly module: pass it to chunked(path,
 * { pool }). opts:
 *   script     the module's .js (a URL in browsers, a path in Node.js); default:
 *              the nodejs-target jdai_wasm.js next to this file in Node.js
 *   workers    how many (default: the cores, at most 8)
 * close() ends the workers.
 */
async function pool(opts) {
    opts = opts || {};
    const node =
        typeof window === 'undefined' &&
        typeof process === 'object' &&
        !!(process.versions && process.versions.node) &&
        typeof importScripts === 'undefined';

    // this file is an ES module, so there is no require() here; the node-only
    // pieces (the core count, the module's directory, the Worker) are imported
    // when — and only when — running under Node.js, leaving a browser bundle
    // without them. (The worker's own code is a string evaluated in a CommonJS
    // context, where require is available to it.)
    let Worker = null,
        cores;
    if (node) {
        const [os, wt] = await Promise.all([import('os'), import('worker_threads')]);
        cores = os.cpus().length;
        Worker = wt.Worker;
    } else {
        cores = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4;
    }
    const n = Math.max(1, opts.workers || Math.min(8, cores));
    let script = opts.script;

    if (node) {
        const path = await import('path');
        if (script) {
            script = path.resolve(script);
        } else {
            const url = await import('url');
            const dir = path.dirname(url.fileURLToPath(import.meta.url));
            script = path.join(dir, 'jdai_wasm.js');
        }
    } else if (!script) {
        throw new Error("jdai.pool: give the URL of the module's .js (opts.script)");
    }

    const src =
        '(' + poolWorker.toString() + ')(' + JSON.stringify(node) + ',' + JSON.stringify(script) + ');';
    const workers = [],
        busy = [],
        jobs = new Map(); // jobs: id -> { resolve, reject, worker }
    const dead = [];
    let next = 1,
        url = null,
        closed = false;

    if (!node) {
        url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' }));
    }

    const started = [];

    // a worker that stops: its jobs fail, and the others take the next ones
    const lost = (k, why) => {
        dead[k] = true;
        for (const [id, job] of jobs) {
            if (job.worker === k) {
                jobs.delete(id);
                job.reject(new Error('jdai.pool: a worker stopped (' + why + ')'));
            }
        }
    };

    for (let k = 0; k < n; k++) {
        const w = node ? new Worker(src, { eval: true }) : new Worker(url);
        dead.push(false);
        const on = (m) => {
            if (m.ready !== undefined) return;
            const job = jobs.get(m.id);
            busy[k]--;
            if (!job) return;
            jobs.delete(m.id);
            if (m.error) job.reject(new Error(m.error));
            else job.resolve(m);
        };
        started.push(
            new Promise((resolve, reject) => {
                const first = (m) => {
                    if (m.ready === undefined) return;
                    m.ready ? resolve() : reject(new Error('jdai.pool: ' + m.error));
                };
                if (node) {
                    w.on('message', first);
                    w.on('message', on);
                    w.on('error', (e) => {
                        reject(e);
                        lost(k, e.message);
                    });
                    w.on('exit', (code) => lost(k, 'exit ' + code));
                } else {
                    w.addEventListener('message', (e) => {
                        first(e.data);
                        on(e.data);
                    });
                    w.addEventListener('error', (e) => {
                        const msg = e.message || 'a worker failed';
                        reject(new Error('jdai.pool: ' + msg));
                        lost(k, msg);
                    });
                }
            }),
        );
        workers.push(w);
        busy.push(0);
    }

    try {
        await Promise.all(started);
    } catch (e) {
        workers.forEach((w) => w.terminate());
        throw e;
    } finally {
        if (url) URL.revokeObjectURL(url);
    }

    return {
        size: n,
        /** Decode one coded chunk (its BJData bytes, which are taken: their buffer
         *  is transferred to the worker and back). */
        decode: (bytes, method, dtype, shuffle, numel) =>
            new Promise((resolve, reject) => {
                let k = -1;
                for (let j = 0; j < n; j++) {
                    if (!dead[j] && (k < 0 || busy[j] < busy[k])) k = j;
                }
                if (closed || k < 0) {
                    reject(new Error(closed ? 'jdai.pool: closed' : 'jdai.pool: no worker left'));
                    return;
                }
                const id = next++;
                jobs.set(id, { resolve: resolve, reject: reject, worker: k });
                busy[k]++;
                const buf =
                    bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
                        ? bytes.buffer
                        : bytes.slice().buffer;
                workers[k].postMessage(
                    { id: id, bytes: buf, method: method, dtype: dtype, shuffle: shuffle, numel: numel },
                    [buf],
                );
            }),
        close: () => {
            closed = true;
            workers.forEach((w) => w.terminate());
            for (const job of jobs.values()) job.reject(new Error('jdai.pool: closed'));
            jobs.clear();
        },
    };
}

/** The jdai JavaScript API over a loaded wasm-bindgen module: its functions,
 *  plus open() for partial reads through a JSON-Mmap table. */
export function api(wasm) {
    return {
        NDArray,
        pool,
        version: () => wasm.version(),
        /** The thread count; a number sets it. */
        threads: (n) => (n === undefined ? wasm.threads() : (wasm.set_threads(n), wasm.threads())),
        /** Parse and JData-decode JSON, BJData, UBJSON or MessagePack bytes. */
        load: (bytes, o) => wasm.load(bytes, o || {}),
        /** Parse JSON or YAML text. */
        loads: (text, o) => wasm.loads(text, o || {}),
        /** Serialize a value into bytes. */
        save: (value, o) => wasm.save(value, o || {}),
        /** A value as JSON text. */
        dumps: (value, o) => wasm.dumps(value, o || {}),
        /** Re-encode bytes from one format or compression to another. */
        convert: (bytes, o) => wasm.convert(bytes, o || {}),
        /** JData-annotate a value's N-D arrays. */
        encode: (value, o) => wasm.encode(value, o || {}),
        /** Turn a value's JData annotations back into N-D arrays. */
        decode: (value, o) => wasm.decode(value, o || {}),
        /** Compress bytes with a method. */
        compress: (method, bytes, level) => wasm.compress(method, bytes, level || 0),
        /** Decompress bytes with a method. */
        decompress: (method, bytes, size) => wasm.decompress(method, bytes, size || 0),
        /** The JSON-Mmap table of a File, Blob, URL or reader, for partial reads. */
        open: (src, o) => openMmap(wasm, src, o || {}),
    };
}

export { NDArray, pool };
export default api;