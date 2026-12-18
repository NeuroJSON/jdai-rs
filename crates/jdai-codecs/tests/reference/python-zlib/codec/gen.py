#!/usr/bin/env python3
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Proprietary and confidential; see LICENSE in the repository root.
"""Reference streams for the DEFLATE codec, made with CPython's zlib and gzip modules.

Software: CPython (PSF-2.0, OSI approved) linked to zlib (Zlib license, OSI approved).
Each case writes NAME.in (the data) and NAME.zlib-LEVEL / NAME.gz (streams the engine
must inflate to NAME.in). Run: gen.py OUTDIR; the versions go to versions.txt.
"""
import gzip
import os
import random
import sys
import zlib

out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
random.seed(20261115)
cases = {
    "empty": b"",
    "one": b"x",
    "text": (b"the quick brown fox jumps over the lazy dog. " * 200),
    "random": bytes(random.getrandbits(8) for _ in range(5000)),
    "runs": b"".join(bytes([random.randrange(4)]) * random.randrange(1, 300) for _ in range(400)),
    "mixed": b"".join((b"abc" * random.randrange(1, 50)) if random.random() < 0.5 else
                      bytes(random.getrandbits(8) for _ in range(random.randrange(1, 40))) for _ in range(500)),
}
for name, data in cases.items():
    open(os.path.join(out, name + ".in"), "wb").write(data)
    for level in (0, 1, 6, 9):
        open(os.path.join(out, "%s.zlib-%d" % (name, level)), "wb").write(zlib.compress(data, level))
    open(os.path.join(out, name + ".gz"), "wb").write(gzip.compress(data, mtime=0))
# two gzip members back to back
open(os.path.join(out, "members.in"), "wb").write(b"first part|second part")
open(os.path.join(out, "members.gz"), "wb").write(gzip.compress(b"first part|", mtime=0) +
                                                  gzip.compress(b"second part", mtime=0))
# flush points in one stream (the parallel inflater's candidate segments): sync flushes keep
# the window, so later parts refer back across them (a segment cannot be inflated alone);
# full flushes reset it (each segment stands alone)
rng = random.Random(20261218)
parts = [bytes(rng.getrandbits(7) + 32 for _ in range(3000)) for _ in range(3)]
for name, mode in (("syncflush", zlib.Z_SYNC_FLUSH), ("fullflush", zlib.Z_FULL_FLUSH)):
    c = zlib.compressobj(6)
    z = b""
    data = b""
    for k in range(12):
        piece = parts[k % 3] + bytes([65 + k]) * 50
        data += piece
        z += c.compress(piece) + c.flush(mode)
    z += c.flush()
    open(os.path.join(out, name + ".in"), "wb").write(data)
    open(os.path.join(out, name + ".zlib-6"), "wb").write(z)
with open(os.path.join(out, "versions.txt"), "w") as fh:
    fh.write("python %s\nzlib %s\nlicenses: CPython PSF-2.0, zlib Zlib\n" % (sys.version.split()[0], zlib.ZLIB_VERSION))
