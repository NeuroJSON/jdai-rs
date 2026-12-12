#!/bin/bash
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Proprietary and confidential; see LICENSE in the repository root.
#
# Reference .xz, .lzma and .lz streams made by the system's xz (XZ Utils, liblzma: public
# domain / 0BSD) and lzip (plzip, GPL-2.0-or-later; run as a black box only) from the inputs
# in ../../python-zlib/codec. The engine must decode each back to its input.
set -e
here=$(cd "$(dirname "$0")" && pwd)
src=$here/../../python-zlib/codec
for f in "$src"/*.in; do
    name=$(basename "$f" .in)
    [ -s "$f" ] || continue
    xz -c -6 --check=crc64 "$f" > "$here/$name.xz"
    xz -c --format=lzma -6 "$f" > "$here/$name.lzma"
    lzip -c -6 "$f" > "$here/$name.lz"
done
{ xz --version | head -1; lzip --version | head -1; } > "$here/versions.txt"
