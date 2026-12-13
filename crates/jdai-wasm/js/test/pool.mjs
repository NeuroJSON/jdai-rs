// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// The worker pool's tests: node test/pool.mjs
//
// jdai.pool() starts a set of worker_threads, each with its own copy of the
// wasm-bindgen module, and decodes the coded chunks of a chunked array in
// parallel — chunked(path, { pool }). These tests drive that pool the way
// chunkedArray does, against a stand-in module rather than the real wasm: the
// stand-in exports the same chunk_decode(bytes, method, dtype, shuffle, numel)
// and echoes its input back, so a result that comes home intact proves the job
// dispatch, the buffer transfer both ways, and the error and close paths. The
// real module is what a browser or a Node 14+ run swaps in via { script }.
//
// (The wasm-bindgen module itself needs Node 14 or later — its generated glue
// uses optional chaining and a multi-value wasm return — so this suite runs the
// pool's mechanics against the stand-in and leaves the wasm decode to the
// build's own tests.)
'use strict';

import { mkdtempSync, writeFileSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { fileURLToPath } from 'url';
import assert from 'assert';
import { pool } from '../jdai-api.js';

const here = fileURLToPath(new URL('.', import.meta.url));

let passed = 0,
    failed = 0;
async function test(name, f) {
    try {
        await f();
        passed++;
        console.log('ok   ' + name);
    } catch (e) {
        failed++;
        console.log('FAIL ' + name + ': ' + ((e && e.stack) ? e.stack.split('\n').slice(0, 3).join('\n') : e));
    }
}

// A stand-in for the wasm-bindgen module: chunk_decode echoes its input, and a
// chunk whose first byte is 0xEE is "corrupt" and throws, as a bad stream would.
const stub = join(mkdtempSync(join(tmpdir(), 'jdai-pool-')), 'stub.cjs');
writeFileSync(
    stub,
    `'use strict';
module.exports = {
    chunk_decode(bytes, method, dtype, shuffle, numel) {
        if (bytes.length && bytes[0] === 0xEE) throw new Error('jdai: ' + method + ': corrupt chunk');
        return Uint8Array.from(bytes); // echo: the pool must carry it both ways
    },
};`,
);

const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

(async () => {
    let p = null;

    await test('jdai.pool() starts its workers', async () => {
        p = await pool({ workers: 3, script: stub });
        assert.strictEqual(p.size, 3);
    });

    await test('a decoded chunk comes home intact', async () => {
        const input = Uint8Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
        const copy = Uint8Array.from(input);
        const out = await p.decode(input, 'zlib', 'uint8', 0, 8);
        assert.ok(out.data instanceof ArrayBuffer, 'the result is a transferred buffer');
        assert.ok(same(new Uint8Array(out.data), copy), 'the echoed chunk matches');
        assert.strictEqual(typeof out.ms, 'number');
    });

    await test('many chunks decode across the pool', async () => {
        const jobs = [];
        for (let k = 0; k < 24; k++) {
            const input = Uint8Array.from([k & 0xFF, (k + 1) & 0xFF, (k + 2) & 0xFF]);
            jobs.push(p.decode(input, 'zstd', 'double', 0, 3).then((out) => new Uint8Array(out.data)));
        }
        const outs = await Promise.all(jobs);
        assert.strictEqual(outs.length, 24);
        outs.forEach((o, k) => assert.ok(same(o, Uint8Array.from([k & 0xFF, (k + 1) & 0xFF, (k + 2) & 0xFF]))));
    });

    await test('a bad chunk is reported as an error, and the pool goes on', async () => {
        await assert.rejects(p.decode(Uint8Array.from([0xEE, 1, 2, 3]), 'labelac', 'uint8', 0, 4), /corrupt/);
        const out = await p.decode(Uint8Array.from([9, 9]), 'zlib', 'uint8', 0, 2);
        assert.ok(same(new Uint8Array(out.data), Uint8Array.from([9, 9])), 'a second job still answers');
    });

    await test('close() ends the pool', async () => {
        p.close();
        await assert.rejects(p.decode(Uint8Array.from([1]), 'zlib', 'uint8', 0, 1), /closed/);
    });

    // the stand-in lives in a temp directory; the system reclaims it

    console.log(`\n${passed} passed, ${failed} failed`);
    process.exit(failed ? 1 : 0);
})();