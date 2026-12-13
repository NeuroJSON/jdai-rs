#!/bin/bash
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Proprietary and confidential; see LICENSE in the repository root.
#
# Cross-check fixtures: mima writes each value of cases.m as BJData (NAME.bjd); bjd2json,
# built from the holder's led/packages/ledcore/vendor/bjdata.pas (Apache-2.0, run as a
# black box), reads it (NAME.json) and writes it back with its own writer (NAME.led.bjd).
# Usage: gen.sh MIMA_CLI BJD2JSON
set -e
cli=$1; tool=$2
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
"$cli" cases.m
for f in *.bjd; do
    case $f in *.led.bjd) continue ;; esac
    n=${f%.bjd}
    "$tool" "$f" "$n.led.bjd" > "$n.json"
done
echo "bjd2json from mycode/led packages/ledcore/vendor/bjdata.pas $(git -C /work/mycode/led log -1 --format='%h %ad' --date=short -- packages/ledcore/vendor/bjdata.pas), sha256 $(sha256sum /work/mycode/led/packages/ledcore/vendor/bjdata.pas | cut -c1-16); Apache-2.0 (the holder's)" > versions.txt
