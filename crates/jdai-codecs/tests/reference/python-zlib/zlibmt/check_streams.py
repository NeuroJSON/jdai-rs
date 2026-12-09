# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Proprietary and confidential; see LICENSE in the repository root.
"""Decode mima's zlibmt streams with Python's zlib module (a black-box reference, zlib
license) and compare with the inputs. Usage: pyref -I check_streams.py <folder>"""
import glob
import hashlib
import os
import sys
import zlib

d = sys.argv[1]
print("python", sys.version.split()[0], "zlib", zlib.ZLIB_RUNTIME_VERSION)
for z in sorted(glob.glob(os.path.join(d, "*.z"))):
    raw = open(z[:-2] + ".raw", "rb").read()
    data = open(z, "rb").read()
    out = zlib.decompress(data)
    blocks = data.count(b"\x00\x00\xff\xff")
    print("%-12s %8d -> %8d bytes, full-flush marks %3d, sha256 %s, %s" % (
        os.path.basename(z), len(data), len(out), blocks, hashlib.sha256(out).hexdigest()[:16],
        "equal" if out == raw else "DIFFERENT"))
