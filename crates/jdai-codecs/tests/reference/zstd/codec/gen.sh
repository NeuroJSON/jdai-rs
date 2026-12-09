#!/bin/bash
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Proprietary and confidential; see LICENSE in the repository root.
#
# Reference streams from the zstd command-line tool (Zstandard, BSD-3-Clause / GPL-2.0
# dual license; used under BSD-3-Clause, run as a black box). Inputs are the *.in files of
# ../../python-zlib/codec. Levels 1, 3, 19 and --ultra -22; one stream without the
# checksum and one with long-distance matching; one skippable-frame + two-frame file.
here=$(cd "$(dirname "$0")" && pwd)
src=$here/../../python-zlib/codec
for f in "$src"/*.in; do
    name=$(basename "$f" .in)
    for lv in 1 3 19; do
        zstd -q -f -$lv "$f" -o "$here/$name.l$lv.zst"
    done
    zstd -q -f --ultra -22 "$f" -o "$here/$name.l22.zst"
    zstd -q -f -3 --no-check "$f" -o "$here/$name.nocheck.zst"
    zstd -q -f -9 --long=27 "$f" -o "$here/$name.long.zst"
done
# two frames with a skippable frame (magic 0x184D2A5E, 3 bytes) between them
f=$src/mixed.in
{ zstd -q -c -1 "$f"; printf '\x5e\x2a\x4d\x18\x03\x00\x00\x00abc'; zstd -q -c -19 "$f"; } > "$here/multi.zst"
echo "$(zstd --version) (Ubuntu 22.04 package; BSD-3-Clause)" > "$here/versions.txt"
