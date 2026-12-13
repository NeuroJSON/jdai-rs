// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// The end-to-end pool test against the real WebAssembly module: node
// test/pool-e2e.mjs [FIXTURES]
//
// Where test/pool.mjs drives the pool's mechanics against a stand-in, this runs
// the real wasm-bindgen module (the nodejs target in ../dist) end to end: it
// opens the chunked files make_fixtures.sh wrote — the 32x32x10 volume with
// zstd, zlib and lz4, the label volume with labelac, each chunked 16,16,5 with
// a chunk index and a JSON-Mmap table — reads regions of them through
// chunked(path, { pool }) and compares every tile against the whole array, so a
// tile that the workers decode wrong, lose, or hand back over a shared buffer
// fails here. The direct (no-pool) path is checked the same way, and a pool
// decode of a corrupt chunk must come back an error the pool survives.
//
// The module's glue is CommonJS and this file is an ES module, so the module is
// loaded with createRequire; the fixtures directory is the first argument, or
// $JDAI_E2E_FIXTURES, or <repo>/target/wasm-e2e. The module itself needs Node 14
// or later (its generated glue uses optional chaining and a multi-value wasm
// return), which is why run_wasm_e2e.sh — not `make test` — runs this.
'use strict';

import { createRequire } from 'module';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import assert from 'assert';

const require = createRequire(import.meta.url);
const here = fileURLToPath(new URL('.', import.meta.url));
const repo = path.resolve(here, '..', '..', '..', '..');
const modulePath = path.resolve(here, '..', '..', 'dist', 'jdai_wasm.js');
const fixtures =
    process.argv[2] || process.env.JDAI_E2E_FIXTURES || path.join(repo, 'target', 'wasm-e2e');

let passed = 0,
    failed = 0;
async function test(name, f) {
    try {
        await f();
        passed++;
        console.log('ok   ' + name);
    } catch (e) {
        failed++;
        console.log('FAIL ' + name + ': ' + ((e && e.stack) ? e.stack.split('\n').slice(0, 4).join('\n     ') : e));
    }
}

const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
// a typed array's bytes as a Uint8Array view, so two arrays of different element
// types compare byte for byte (the way the C++ test compares them)
const bytes = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

// [lo, hi) of a row-major 3-D typed array, as the C++ test's `sub` does
const sub = (a, shape, lo, hi) => {
    const out = new a.constructor((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]));
    let k = 0;
    for (let x = lo[0]; x < hi[0]; x++)
        for (let y = lo[1]; y < hi[1]; y++)
            for (let z = lo[2]; z < hi[2]; z++) out[k++] = a[(x * shape[1] + y) * shape[2] + z];
    return out;
};

// a { size, read } reader over a Node file, what open() takes in place of a
// File or Blob: only the bytes a locator names are read, as over HTTP
const nodeReader = (file) => {
    const fd = fs.openSync(file, 'r');
    const size = fs.fstatSync(fd).size;
    return {
        size: async () => size,
        read: async (off, len) => {
            const b = Buffer.alloc(len);
            fs.readSync(fd, b, 0, len, off);
            return new Uint8Array(b.buffer, b.byteOffset, len);
        },
    };
};

// the regions a chunked read is checked over: whole, two boxes that cut across
// tile edges, a first-tile-only box and a last-z-slab box
const boxes = [
    [[0, 0, 0], [32, 32, 10]],
    [[10, 5, 3], [25, 20, 8]],
    [[0, 0, 0], [16, 16, 5]],
    [[0, 0, 5], [32, 32, 10]],
];

(async () => {
    const wasm = require(modulePath);
    const { api, pool } = await import(path.resolve(here, '..', 'jdai-api.js'));
    const jd = api(wasm);

    const have = (f) => fs.existsSync(path.join(fixtures, f));
    const missing = ['syn.bjd', 'labels.bjd', 'vol.zstd.bjd', 'vol.zlib.bjd', 'vol.lz4.bjd', 'labels.labelac.bjd'].filter(
        (f) => !have(f),
    );
    if (missing.length) {
        console.log('skipping: no fixtures in ' + fixtures + ' (missing ' + missing.join(', ') + ')');
        console.log('run them with: sh test/make_fixtures.sh <jdaiconv> ' + fixtures);
        process.exit(0);
    }

    // the whole arrays every tile is compared against
    const plainVol = jd.load(fs.readFileSync(path.join(fixtures, 'syn.bjd'))).vol;
    const plainLab = jd.load(fs.readFileSync(path.join(fixtures, 'labels.bjd'))).labels;
    assert.deepStrictEqual(plainVol.shape, [32, 32, 10]);
    assert.deepStrictEqual(plainLab.shape, [32, 32, 10]);

    // one pool for the whole run; each worker holds its own copy of the module
    let p = null;
    await test('jdai.pool() starts its workers on the real module', async () => {
        p = await pool({ workers: 2, script: modulePath });
        assert.strictEqual(p.size, 2);
    });

    const checkChunked = async (c, whole, name) => {
        assert.deepStrictEqual(c.shape, [32, 32, 10], name + ' shape');
        for (const [lo, hi] of boxes) {
            const r = await c.region(lo, hi);
            assert.deepStrictEqual(r.shape, hi.map((x, k) => x - lo[k]), name + ' region ' + lo + '-' + hi + ' shape');
            assert.ok(same(bytes(r.data), bytes(sub(whole.data, whole.shape, lo, hi))), name + ' region ' + lo + '-' + hi);
        }
        const s = await c.slice(1, 20);
        assert.deepStrictEqual(s.shape, [32, 10]);
        assert.ok(same(bytes(s.data), bytes(sub(whole.data, whole.shape, [0, 20, 0], [32, 21, 10]))));
        assert.ok(c.stats.tiles > 0, name + ' decoded no tiles');
    };

    for (const [file, member, method, whole, dtype] of [
        ['vol.zstd.bjd', 'vol', 'zstd', plainVol, 'double'],
        ['vol.zlib.bjd', 'vol', 'zlib', plainVol, 'double'],
        ['vol.lz4.bjd', 'vol', 'lz4', plainVol, 'double'],
        ['labels.labelac.bjd', 'labels', 'labelac', plainLab, 'uint8'],
    ]) {
        for (const usePool of [false, true]) {
            await test('chunked() ' + file + (usePool ? ' through the pool' : ''), async () => {
                const f = await jd.open(nodeReader(path.join(fixtures, file)));
                const c = await f.chunked(member, usePool && p ? { pool: p } : {});
                assert.strictEqual(c.method, method, file + ' method');
                assert.strictEqual(c.dtype, dtype, file + ' dtype');
                assert.deepStrictEqual(c.chunks, [16, 16, 5], file + ' chunks');
                await checkChunked(c, whole, file);
                if (usePool) assert.ok(c.stats.tiles > 0, file + ' pool decoded no tiles');
            });
        }
    }

    await test('a pool reports a corrupt chunk as an error and goes on', async () => {
        if (!p) throw new Error('no pool');
        // chunk_decode parses the chunk as BJData: bytes that are not a valid
        // marker are a corrupt chunk, and the worker must answer an error, not trap
        await assert.rejects(p.decode(Uint8Array.from([0xff, 0xff]), 'labelac', 'uint8', 0, 4), /jdai/);
        // a constant chunk (the BJData of a number) is the valid job that follows:
        // the pool must still decode it, so one bad chunk does not stop the others
        const ok = await p.decode(new Uint8Array(jd.save(7, { format: 'bjdata' })), 'zlib', 'uint8', 0, 3);
        assert.ok(ok.data instanceof ArrayBuffer, 'a second job still answers');
        assert.deepStrictEqual(Array.from(new Uint8Array(ok.data)), [7, 7, 7]);
    });

    if (p) p.close();
    await test('close() ends the pool', async () => {
        if (!p) return;
        await assert.rejects(p.decode(Uint8Array.from([1]), 'zlib', 'uint8', 0, 1), /closed/);
    });

    console.log(`\n${passed} passed, ${failed} failed`);
    process.exit(failed ? 1 : 0);
})();