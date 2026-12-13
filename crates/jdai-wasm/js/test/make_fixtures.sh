#!/bin/sh
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# The files the end-to-end pool test (pool-e2e.mjs) reads, written by a native
# jdaiconv:
#   sh make_fixtures.sh JDAICONV OUTDIR
#
# OUTDIR/syn.json and OUTDIR/labels.json: a synthetic 32x32x10 volume (double)
# and a 32x32x10 label volume (uint8), the sources below are converted from.
# OUTDIR/syn.bjd and OUTDIR/labels.bjd: the same two volumes whole and
# uncompressed — the reference pool-e2e.mjs compares each decoded tile against.
# OUTDIR/vol.<m>.bjd and OUTDIR/labels.labelac.bjd: the volume and the labels
# chunked (16,16,5) with a chunk index and a JSON-Mmap table, compressed with
# zstd, zlib, lz4 and labelac — the files chunked(path, { pool }) opens.
#
# The label volume carries an LCG on top of the smooth base so its compressed
# payload stays above the 4096-byte PAYLOAD_LOCATOR_MIN: a table gives a payload
# its own locator only at or above that size, and without one chunked() cannot
# find the tiles to decode.
#
# Prerequisites: a jdaiconv (the first argument) and python3.
set -e

conv=$1
out=$2
[ -n "$conv" ] && [ -n "$out" ] || { echo "usage: sh make_fixtures.sh JDAICONV OUTDIR" >&2; exit 2; }
mkdir -p "$out"

python3 - "$out/syn.json" "$out/labels.json" <<'PY'
import json, math, sys
syn, labels = sys.argv[1], sys.argv[2]
SX, SY, SZ = 32, 32, 10
def nd(t, shape, flat):
    return {"_ArrayType_": t, "_ArraySize_": list(shape), "_ArrayData_": flat}
vol, lab = [], []
state = 12345
for x in range(SX):
    for y in range(SY):
        for z in range(SZ):
            v = math.exp(-4 * (((x - 16) / 16.0) ** 2 + ((y - 16) / 16.0) ** 2 + ((z - 5) / 5.0) ** 2))
            vol.append(v)
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            lab.append((int(v * 7) + (state >> 16)) & 0xFF)
json.dump({"vol": nd("double", [SX, SY, SZ], vol), "labels": nd("uint8", [SX, SY, SZ], lab)}, open(syn, "w"))
json.dump({"labels": nd("uint8", [SX, SY, SZ], lab)}, open(labels, "w"))
PY

# the whole, uncompressed references
"$conv" "$out/syn.json"    -t bjdata "$out/syn.bjd"
"$conv" "$out/labels.json" -t bjdata "$out/labels.bjd"

# the volume chunked and compressed with each of the three byte codecs
for m in zstd zlib lz4; do
    "$conv" "$out/syn.json" -z "$m" -m 0 --chunks 16,16,5 --chunk-index --mmap -t bjdata "$out/vol.$m.bjd"
done
# the labels chunked and compressed with labelac
"$conv" "$out/labels.json" -z labelac -m 0 --chunks 16,16,5 --chunk-index --mmap -t bjdata "$out/labels.labelac.bjd"