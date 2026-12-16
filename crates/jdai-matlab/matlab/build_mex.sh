#!/bin/sh
# Copyright (c) 2026 Qianqian Fang. All rights reserved.
# Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
#
# make matlab — build jdai_mex, the MEX file behind jsonlab's loadbj/savebj and
# the rest, from the jdai-matlab Rust crate. make_jdai.m (in this folder) does
# the build — cargo build --release -p jdai-matlab, then the C shim against the
# host's own mex.h — under whichever host runs it:
#
#   MATLAB on the path (MATLAB=... to point elsewhere): its `mex`, via -batch
#   otherwise Octave (OCTAVE=...): its mkoctfile
#
# The result (jdai_mex.mex / .mexa64 / .mexw64 / .mexmaci64) goes next to
# make_jdai.m and jdai.m, in this folder. A MATLAB that cannot run (no licence,
# a broken install) falls back to Octave when Octave is there; the message says
# which host built the file. TOOLCHAIN_HOME points make_jdai's cargo at a
# toolchain root when the cargo on PATH cannot build (as the top Makefile does).
#
#   make matlab [OCTAVE=octave] [MATLAB=matlab]

set -e

here=$(cd "$(dirname "$0")" && pwd)
octave=${OCTAVE:-octave}
matlab=${MATLAB:-matlab}

have() { command -v "$1" >/dev/null 2>&1; }

if have "$matlab"; then
    echo "make matlab: building with MATLAB's mex"
    if "$matlab" -batch "addpath('$here'); make_jdai"; then
        exit 0
    fi
    echo "make matlab: MATLAB failed (licence or install?); falling back" >&2
fi

if have "$octave"; then
    echo "make matlab: building with mkoctfile (Octave)"
    exec "$octave" -q --eval "addpath('$here'); make_jdai"
fi

echo "make matlab: neither MATLAB nor Octave found; set MATLAB= or OCTAVE=" >&2
exit 1