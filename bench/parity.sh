# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# Runs the jdai-rs benchmark (crates/jdai-bench) and, when the C++ jdai
# checkout is there, its bench/bench_jdai over one folder, then checks the two
# CSVs against each other. The file sizes (the `bytes` column) must match line
# for line - the same cases from the same random numbers, written by the same
# formats - and the timings are printed side by side.
#
#   sh bench/parity.sh [repeats]
#
# Settings (environment): REPEATS warm runs per timing (default 3), JDI the C++
# jdai checkout (default ../jdi), OUT the scratch folder for the bench files
# (default a directory under the system temp dir; a RAM disk such as /dev/shm
# keeps the numbers the codecs', not the disk's).

set -e

ROOT=$(cd "$(dirname "$0")/.." && pwd)
REPEATS=${REPEATS:-${1:-3}}
JDI=${JDI:-$ROOT/../jdi}
OUT=${OUT:-${TMPDIR:-/tmp}/jdai-rs-parity}

rm -rf "$OUT"
mkdir -p "$OUT/rs" "$OUT/cxx"

echo "== building jdai-bench (release) =="
cargo build --release --manifest-path "$ROOT/Cargo.toml" -p jdai-bench
RS_BIN="$ROOT/target/release/jdai-bench"

echo "== running jdai-rs (best of $REPEATS, files in $OUT/rs) =="
"$RS_BIN" "$OUT/rs" "$REPEATS" > "$OUT/rs.csv" 2> "$OUT/rs.err"
cat "$OUT/rs.csv"

# The C++ side, when the reference checkout and its built library are there.
CXX_BIN=""
if [ -f "$JDI/bench/bench_jdai.cpp" ] && [ -f "$JDI/build-xval/libjdai.a" ]; then
    CXX_BIN="$OUT/bench_jdai"
    echo "== building the C++ bench_jdai =="
    g++ -O2 -std=c++11 -I "$JDI/include" -o "$CXX_BIN" \
        "$JDI/bench/bench_jdai.cpp" "$JDI/build-xval/libjdai.a" -pthread
elif command -v bench_jdai > /dev/null 2>&1; then
    CXX_BIN=$(command -v bench_jdai)
    echo "== using bench_jdai from PATH =="
else
    echo "== no C++ bench_jdai ($JDI/bench/bench_jdai.cpp or build-xval/libjdai.a"
    echo "   missing); comparing nothing - the jdai-rs CSV above stands alone =="
fi

if [ -n "$CXX_BIN" ]; then
    echo "== running the C++ bench_jdai (best of $REPEATS, files in $OUT/cxx) =="
    "$CXX_BIN" "$OUT/cxx" "$REPEATS" > "$OUT/cxx.csv" 2> "$OUT/cxx.err"

    echo "== file sizes (the bytes column must match line for line) =="
    awk -F, 'NR > 2 { print $1 "," $2 "," $5 }' "$OUT/cxx.csv" > "$OUT/cxx.key"
    awk -F, 'NR > 2 { print $1 "," $2 "," $5 }' "$OUT/rs.csv"  > "$OUT/rs.key"

    if diff -q "$OUT/cxx.key" "$OUT/rs.key" > /dev/null 2>&1; then
        echo "all $(( $(wc -l < "$OUT/cxx.key") )) case/format rows: the bytes match"
    else
        echo "MISMATCH - the payloads or the writers differ:"
        diff "$OUT/cxx.key" "$OUT/rs.key" || true
        exit 1
    fi

    echo "== timings (milliseconds, best of $REPEATS) =="
    awk -F, 'NR > 2 { printf "%s,%s,%.2f,%.2f\n", $1, $2, $3 * 1000, $4 * 1000 }' "$OUT/cxx.csv" > "$OUT/cxx.t"
    awk -F, 'NR > 2 { printf "%.2f,%.2f\n", $3 * 1000, $4 * 1000 }' "$OUT/rs.csv" > "$OUT/rs.t"
    printf '%-14s %-12s %10s %10s %10s %10s\n' case format cxx_save cxx_load rs_save rs_load
    paste -d, "$OUT/cxx.t" "$OUT/rs.t" \
        | awk -F, '{ printf "%-14s %-12s %10s %10s %10s %10s\n", $1, $2, $3, $4, $5, $6 }'
fi

echo
echo "raw CSV: $OUT/rs.csv (and $OUT/cxx.csv when the C++ side ran)"