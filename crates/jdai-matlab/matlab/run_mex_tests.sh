#!/bin/sh
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# make matlab-test — run jdi's test_jdai.m in Octave for all nine modes against
# a jsonlab checkout, plus the UBJSON cross-check (test_jdai.m has no
# loadubjson mode: an unknown mode falls through to its loadbj cases), and fail
# if any mode reports a difference.
#
#   make matlab-test JSONLAB=/path/to/jsonlab JDAI_CPP=/path/to/jdi [OCTAVE=octave]
#
# With MATLAB=/path/to/matlab the modes and test_mex_extra.m run in MATLAB
# instead (matlab -batch; the .mexa64 make matlab builds), where chars are
# UTF-16 and text takes other paths than in Octave; the UBJSON cross-check is
# Octave's and is skipped then.
#
# With JDAI_CPP_MEX=/path/to/jdai_mex (the C++ gateway's MEX), the UBJSON
# cross-check also runs the C++ MEX over the same files and requires it to
# agree with the Rust MEX on every one.
#
# The MEX under test is the one `make matlab` built (this folder); the .m
# reference is the JSONLAB checkout, and test_jdai.m and the reference data it
# reads come from the JDAI_CPP checkout, which stays read-only: test_jdai.m
# adds its own folder to the path and reads reference data from ../.., so that
# folder layout is copied into a temporary directory. Each mode runs in its own
# Octave process — Octave keeps the first jdai_mex it loads, even after a cd —
# and the target fails when any mode's summary reports a difference (the modes'
# documented "known differences" are expected and do not fail it).

set -u

jsonlab=${JSONLAB:-../jsonlab}
jdi_cpp=${JDAI_CPP:-../jdi}
octave=${OCTAVE:-octave}
matlab=${MATLAB:-}
here=$(cd "$(dirname "$0")" && pwd)

# the MEX under test: the one make matlab built in this folder
if ! ls "$here"/jdai_mex.* >/dev/null 2>&1; then
    echo "make matlab-test: no jdai_mex in $here; run make matlab first" >&2
    exit 1
fi

# the two checkouts, checked before anything runs and made absolute (the runner
# hands the paths to Octave, whose cwd is the temporary directory)
if [ ! -f "$jsonlab/loadbj.m" ]; then
    echo "make matlab-test: no loadbj.m in $jsonlab; set JSONLAB=/path/to/jsonlab" >&2
    exit 1
fi
if [ ! -f "$jdi_cpp/bindings/matlab/test_jdai.m" ]; then
    echo "make matlab-test: no test_jdai.m in $jdi_cpp; set JDAI_CPP=/path/to/jdi" >&2
    exit 1
fi
jsonlab=$(cd "$jsonlab" && pwd)
jdi_cpp=$(cd "$jdi_cpp" && pwd)

# the folder layout test_jdai.m needs: its own folder plus ../.. (the reference
# data), copied into a temporary directory
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM
mkdir -p "$tmp/bindings/matlab" "$tmp/tests"
cp "$jdi_cpp/bindings/matlab/test_jdai.m" "$tmp/bindings/matlab/" || exit 1
cp "$jdi_cpp/bindings/matlab/jdai.m" "$tmp/bindings/matlab/" || exit 1
cp -r "$jdi_cpp/tests/reference" "$tmp/tests/reference" || exit 1

# one expression in a fresh Octave, or MATLAB, process
run_m() {
    if [ -n "$matlab" ]; then
        "$matlab" -batch "$1"
    else
        "$octave" -q --eval "$1"
    fi
}

modes="loadbj loadjson mmap loadmsgpack loadyaml savebj savejson savemsgpack saveyaml"
failed=""
for mode in $modes; do
    echo "== matlab-test: $mode =="
    # the path order the test needs, back to front: the reference .m code, the
    # MEX under test (jdai.m and jdai_mex), then test_jdai.m's own folder
    # (Octave puts the last addpath first, and the test adds its own folder on
    # top of that)
    cat >"$tmp/run_$mode.m" <<EOF
addpath('$jsonlab');
addpath('$here');
addpath('$tmp/bindings/matlab');
cd('$tmp/bindings/matlab');
test_jdai('$mode');
EOF
    out=$(run_m "run('$tmp/run_$mode.m')" 2>&1)
    echo "$out" | grep -E "^jdai |^FAIL" || true
    # a mode fails when its summary reports a difference, a case failed, or
    # the run never reached its summary at all
    n=$(echo "$out" | grep -oE '[0-9]+ differ' | grep -oE '^[0-9]+' | awk '{s+=$1} END {print s+0}')
    if [ "$n" != "0" ] || echo "$out" | grep -q '^FAIL' || ! echo "$out" | grep -qE '^jdai '; then
        failed="$failed $mode"
    fi
done

if [ -n "$failed" ]; then
    echo "make matlab-test: modes with differences:$failed" >&2
    exit 1
fi
echo "make matlab-test: all nine modes report no difference"

# the UBJSON cross-check, in its own script (one Octave process per MEX)
if [ -z "$matlab" ]; then
    JDAI_CPP_MEX=${JDAI_CPP_MEX:-} sh "$here/ubjson_check.sh" || exit 1
fi
# the MEX against jsonlab's own .m code over the options test_jdai.m does not
# reach (test_mex_extra.m): a report of the differences, each printed; it fails
# when the run does not reach its summary (a crash in the MEX) or one of its
# strict cases (bugs fixed) is wrong
echo "== matlab-test: options against jsonlab's .m code =="
out=$(run_m "addpath('$here'); test_mex_extra('$jsonlab');" 2>&1)
echo "$out" | grep -E "^test_mex_extra" || true
if ! echo "$out" | grep -qE "^test_mex_extra: same [0-9]+"; then
    echo "make matlab-test: test_mex_extra did not finish; the end of its output:" >&2
    echo "$out" | grep -vE "^test_mex_extra" | tail -20 >&2
    exit 1
fi
if ! echo "$out" | grep -qE "strict failures 0$"; then
    echo "make matlab-test: test_mex_extra's strict cases failed" >&2
    exit 1
fi
