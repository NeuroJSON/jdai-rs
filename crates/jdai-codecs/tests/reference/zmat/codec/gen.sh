#!/bin/bash
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Proprietary and confidential; see LICENSE in the repository root.
#
# Reference streams from the holder's zmat (mycode/zmat, libzmat built under /scratch and
# run as a black box through a small driver calling zmat_run). Inputs are the *.in files
# of ../../python-zlib/codec. Usage: gen.sh ZMATREF_BINARY
ref=$1
here=$(cd "$(dirname "$0")" && pwd)
rm -f "$here/refused.txt"
src=$here/../../python-zlib/codec
for f in "$src"/*.in; do
    name=$(basename "$f" .in)
    for m in zlib gzip lzma lzip xz lz4 lz4hc zstd; do
        "$ref" c $m 1 "$f" "$here/$name.$m" 2>/dev/null || { rm -f "$here/$name.$m"; echo "$name.$m refused" >> "$here/refused.txt"; }
    done
    for lv in 1 2 3; do
        "$ref" c base64 $lv "$f" "$here/$name.base64-$lv" 2>/dev/null || { rm -f "$here/$name.base64-$lv"; echo "$name.base64-$lv refused" >> "$here/refused.txt"; }
    done
done
echo "zmat $(git -C /work/mycode/zmat log -1 --format='%h %ad' --date=short) (the holder's own; libzmat with miniz, lz4, easylzma/LZMA SDK, zstd from blosc2)" > "$here/versions.txt"
