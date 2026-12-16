#!/bin/sh
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# make matlab-test's UBJSON cross-check. test_jdai.m has no loadubjson mode --
# an unknown mode falls through to its loadbj cases -- so UBJSON reading is
# checked here: the reference JSON files of the jdi checkout are read with
# jsonlab's .m code and written as UBJSON (plain, and zlib-compressed), then
# each file is read back with jdai_mex('loadubjson') and with jsonlab's
# loadubjson.m, and the two must agree -- except for the known differences
# recorded below, which are jsonlab's own.
#
#   sh ubjson_check.sh JSONLAB=/path/to/jsonlab JDAI_CPP=/path/to/jdi [OCTAVE=octave]
#
# With JDAI_CPP_MEX=/path/to/jdai_mex (the C++ gateway's MEX), the C++ MEX is
# run over the same files in its own Octave process and must agree with the
# Rust MEX on every file. Each MEX runs in its own process: Octave keeps the
# first jdai_mex it loads.

set -u

jsonlab=${JSONLAB:-../jsonlab}
jdi_cpp=${JDAI_CPP:-../jdi}
octave=${OCTAVE:-octave}
cpp_mex=${JDAI_CPP_MEX:-}
here=$(cd "$(dirname "$0")" && pwd)

# the MEX under test: the one make matlab built in this folder
if ! ls "$here"/jdai_mex.* >/dev/null 2>&1; then
    echo "ubjson_check: no jdai_mex in $here; run make matlab first" >&2
    exit 1
fi
if [ ! -f "$jsonlab/loadubjson.m" ]; then
    echo "ubjson_check: no loadubjson.m in $jsonlab; set JSONLAB=/path/to/jsonlab" >&2
    exit 1
fi
if [ ! -d "$jdi_cpp/tests/reference/led-bjdata/bjdata" ] ||
    [ ! -d "$jdi_cpp/tests/reference/python-msgpack/msgpack" ]; then
    echo "ubjson_check: no reference JSON in $jdi_cpp; set JDAI_CPP=/path/to/jdi" >&2
    exit 1
fi
if [ -n "$cpp_mex" ] && [ ! -f "$cpp_mex" ]; then
    echo "ubjson_check: no MEX at $cpp_mex (JDAI_CPP_MEX)" >&2
    exit 1
fi
jsonlab=$(cd "$jsonlab" && pwd)
jdi_cpp=$(cd "$jdi_cpp" && pwd)

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM
mkdir -p "$tmp/ubj"

# --- phase 1: the UBJSON files (one Octave process) ---
# the reference JSON files, read with jsonlab's .m code and written as UBJSON,
# plain and zlib-compressed. floats and map exist in both directories, so the
# file name carries its directory; the known list below names them so
cat >"$tmp/gen.m" <<EOF
addpath('$jsonlab');
d1 = dir('$jdi_cpp/tests/reference/led-bjdata/bjdata/*.json');
d2 = dir('$jdi_cpp/tests/reference/python-msgpack/msgpack/*.json');
d = [d1; d2];
nfail = 0;
for i = 1:numel(d)
    f = fullfile(d(i).folder, d(i).name);
    [~, name, ~] = fileparts(d(i).name);
    [~, dirn, ~] = fileparts(d(i).folder);
    name = sprintf('%s_%s', dirn, name);
    try
        data = loadjson(f, 'Backend', 'm');
        saveubjson('', data, 'FileName', fullfile('$tmp/ubj', [name '_plain.ubj']), 'Backend', 'm');
        saveubjson('', data, 'FileName', fullfile('$tmp/ubj', [name '_zlib.ubj']), 'Backend', 'm', 'Compression', 'zlib');
    catch err
        fprintf('ubjgen FAIL %s: %s\n', name, err.message);
        nfail = nfail + 1;
    end
end
fprintf('ubjgen %d files, %d failures\n', 2 * (numel(d) - nfail), nfail);
EOF

# --- phase 2: the comparison (one Octave process per MEX) ---
# jdai_mex('loadubjson') (jdatadecode when needdecode) against
# loadubjson(file, 'Backend', 'm'), file by file, isequaln. The known list is
# jsonlab's own: for big-endian input -- every UBJSON file -- loadbj.m falls
# off its fast parser onto the element-by-element one, which returns a flat
# typed array as a column where the writer stored (and the fast parser, the C++
# gateway and this MEX return) a row; the values and the classes are the same.
cat >"$tmp/ubj_cmp.m" <<'EOF'
function ubj_cmp(mexdir, outdir, jsonlab)
addpath(jsonlab);
addpath(mexdir);
known = {'bjdata_floats', 'loadbj.m element-by-element parser: big-endian flat typed arrays come back as columns'; ...
         'bjdata_special', 'loadbj.m element-by-element parser: big-endian flat typed arrays come back as columns'; ...
         'msgpack_floats', 'loadbj.m element-by-element parser: big-endian flat typed arrays come back as columns'; ...
         'msgpack_ints', 'loadbj.m element-by-element parser: big-endian flat typed arrays come back as columns'; ...
         'msgpack_long.mima', 'loadbj.m element-by-element parser: big-endian flat typed arrays come back as columns'; ...
         'msgpack_special.mima', 'loadbj.m element-by-element parser: big-endian flat typed arrays come back as columns'};
d = dir(fullfile(outdir, '*.ubj'));
nsame = 0; ndiff = 0; nerr = 0; nknown = 0;
for i = 1:numel(d)
    f = fullfile(d(i).folder, d(i).name);
    [~, name, ~] = fileparts(d(i).name);
    try
        [got, needdecode] = jdai_mex('loadubjson', f, struct());
        if needdecode
            got = jdatadecode(got, 'Recursive', 1);
        end
    catch err
        fprintf('ubjcmp ERR %s: %s\n', name, err.message);
        nerr = nerr + 1;
        continue
    end
    try
        ref = loadubjson(f, 'Backend', 'm');
    catch err
        fprintf('ubjcmp REFERR %s: %s\n', name, err.message);
        nerr = nerr + 1;
        continue
    end
    if isequaln(got, ref)
        nsame = nsame + 1;
        continue
    end
    % a known difference: the same values, one orientation apart
    hit = 0;
    for k = 1:size(known, 1)
        if strncmp(name, known{k, 1}, length(known{k, 1})) && orientation_only(got, ref)
            hit = 1;
            break
        end
    end
    if hit
        nknown = nknown + 1;
        fprintf('ubjcmp known %s\n', name);
    else
        fprintf('ubjcmp FAIL %s: differs\n', name);
        ndiff = ndiff + 1;
    end
end
fprintf('ubjcmp same %d, differ %d, known %d, error %d (of %d)\n', nsame, ndiff, nknown, nerr, numel(d));
if ndiff > 0 || nerr > 0
    exit(1);
end
end

function tf = orientation_only(a, b)
% the same values and classes, one reshape or transpose apart (structs field
% by field, cells element by element)
if isstruct(a) || isstruct(b)
    if ~(isstruct(a) && isstruct(b))
        tf = false;
        return
    end
    fa = fieldnames(a);
    fb = fieldnames(b);
    if ~isequal(fa, fb)
        tf = false;
        return
    end
    tf = true;
    for k = 1:numel(fa)
        if ~orientation_only(a.(fa{k}), b.(fb{k}))
            tf = false;
            return
        end
    end
    return
end
if iscell(a) || iscell(b)
    if ~(iscell(a) && iscell(b)) || ~isequal(numel(a), numel(b))
        tf = false;
        return
    end
    tf = true;
    for k = 1:numel(a)
        if ~orientation_only(a{k}, b{k})
            tf = false;
            return
        end
    end
    return
end
if ~isequal(class(a), class(b))
    tf = false;
    return
end
fa = reshape(a, 1, []);
fb = reshape(b, 1, []);
if ~isequal(class(fa), class(fb)) || ~isequal(size(fa), size(fb))
    tf = false;
    return
end
tf = isequaln(fa, fb);
end
EOF

"$octave" -q --eval "run('$tmp/gen.m')" 2>&1 | grep -E "^ubjgen" || true
nfiles=$(ls "$tmp/ubj"/*.ubj 2>/dev/null | wc -l)
if [ "$nfiles" -lt 90 ]; then
    echo "ubjson_check: only $nfiles UBJSON files generated; the reference JSON or jsonlab is wrong" >&2
    exit 1
fi

echo "== ubjson-check: rust MEX vs loadubjson.m =="
rust_out=$("$octave" -q --eval "addpath('$tmp'); ubj_cmp('$here', '$tmp/ubj', '$jsonlab')" 2>&1)
echo "$rust_out" | grep -E "^ubjcmp" || true
if ! echo "$rust_out" | grep -qE "^ubjcmp same .*differ 0.*error 0"; then
    echo "ubjson_check: the Rust MEX differs from loadubjson.m beyond the known differences" >&2
    exit 1
fi

if [ -n "$cpp_mex" ]; then
    echo "== ubjson-check: C++ MEX vs loadubjson.m =="
    mkdir -p "$tmp/cppmex"
    cp "$cpp_mex" "$tmp/cppmex/" || exit 1
    cpp_out=$("$octave" -q --eval "addpath('$tmp'); ubj_cmp('$tmp/cppmex', '$tmp/ubj', '$jsonlab')" 2>&1)
    echo "$cpp_out" | grep -E "^ubjcmp" || true
    if ! echo "$cpp_out" | grep -qE "^ubjcmp same .*differ 0.*error 0"; then
        echo "ubjson_check: the C++ MEX differs from loadubjson.m beyond the known differences" >&2
        exit 1
    fi
fi

echo "ubjson_check: $nfiles UBJSON files agree"