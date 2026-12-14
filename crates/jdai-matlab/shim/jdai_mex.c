/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
 *
 * jdai_mex.c — the MATLAB / GNU Octave MEX shim over the jdai-matlab Rust static
 * library, the counterpart of jdi's bindings/matlab/jdai_mex.cpp.
 *
 * Compiled by `mex` (MATLAB) or `mkoctfile` (Octave) against the host's own mex.h
 * and linked with libjdai_matlab.a, so the MEX API's versioned symbol names, the
 * interleaved-complex layout and the exact ABI come from the host. This shim holds
 * mexFunction, the op dispatch and the thin mx* wrappers; the jdai logic and the
 * Value conversion live in the Rust library (src/), which never sees an mxArray.
 *
 * Called through the jdai class (jdai.m) as jdai_mex(op, ...), exactly as the C++
 * gateway is:
 *
 *   ver = jdai_mex('version')
 *   n   = jdai_mex('threads' [, n])
 *   ... (loadbj / savebj / loadjson / ... in later stages)
 *
 * The Rust entry points return 0 on success and, on failure, write an error id and
 * message into buffers; this shim raises those with mexErrMsgIdAndTxt after the
 * call returns. Rust never calls mexErrMsgIdAndTxt itself, and it catches its own
 * panics at that boundary, so nothing unwinds into C.
 */

#include <mex.h>
#include <stdio.h>
#include <string.h>

/* The Rust static library's C ABI (crates/jdai-matlab/src/ffi.rs). Each returns 0
 * on success; on failure it NUL-terminates the error id and message into the
 * buffers given (truncated to fit), which raise_error below turns into a MEX error. */
extern int jdai_mex_version(char *out, int outlen,
                            char *err_id, int err_idlen, char *err_msg, int err_msglen);
extern int jdai_mex_threads(int *out,
                            char *err_id, int err_idlen, char *err_msg, int err_msglen);
extern int jdai_mex_set_threads(int n,
                                char *err_id, int err_idlen, char *err_msg, int err_msglen);

#define JDAI_ERR_ID_LEN 64
#define JDAI_ERR_MSG_LEN 1024
#define JDAI_VER_LEN 64

/* Raise the error a Rust call left in id/msg. mexErrMsgIdAndTxt does not return. */
static void raise_error(const char *id, const char *msg)
{
    mexErrMsgIdAndTxt((id && id[0]) ? id : "jdai:error", "%s",
                      (msg && msg[0]) ? msg : "jdai failed");
}

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    char err_id[JDAI_ERR_ID_LEN], err_msg[JDAI_ERR_MSG_LEN];
    char *cmd;
    int st;

    err_id[0] = err_msg[0] = '\0';

    if (nrhs < 1 || !mxIsChar(prhs[0])) {
        mexErrMsgIdAndTxt("jdai:usage",
                          "usage: jdai_mex('version'|'threads'[, n]|'loadbj'|'savebj'|...); "
                          "the jdai class calls it (help jdai)");
    }

    cmd = mxArrayToString(prhs[0]);
    if (cmd == NULL) {
        mexErrMsgIdAndTxt("jdai:usage", "jdai_mex: the command must be a string");
    }

    if (strcmp(cmd, "version") == 0) {
        char ver[JDAI_VER_LEN];
        ver[0] = '\0';
        st = jdai_mex_version(ver, (int)sizeof(ver),
                              err_id, (int)sizeof(err_id), err_msg, (int)sizeof(err_msg));
        mxFree(cmd);
        if (st != 0) {
            raise_error(err_id, err_msg);
        }
        if (nlhs > 0) {
            plhs[0] = mxCreateString(ver);
        }
        return;
    }

    if (strcmp(cmd, "threads") == 0) {
        int n = 0;
        mxFree(cmd);
        if (nrhs > 1) {
            if (mxIsComplex(prhs[1]) || mxIsSparse(prhs[1]) || !mxIsNumeric(prhs[1])) {
                mexErrMsgIdAndTxt("jdai:usage", "jdai_mex('threads', n): n must be a real, full numeric scalar");
            }
            st = jdai_mex_set_threads((int)mxGetScalar(prhs[1]),
                                      err_id, (int)sizeof(err_id), err_msg, (int)sizeof(err_msg));
            if (st != 0) {
                raise_error(err_id, err_msg);
            }
        }
        st = jdai_mex_threads(&n, err_id, (int)sizeof(err_id), err_msg, (int)sizeof(err_msg));
        if (st != 0) {
            raise_error(err_id, err_msg);
        }
        if (nlhs > 0) {
            plhs[0] = mxCreateDoubleScalar((double)n);
        }
        return;
    }

    {
        /* copy the command out before freeing, so the message below is not a
         * use-after-free; mexErrMsgIdAndTxt does not return */
        char name[256];
        snprintf(name, sizeof(name), "%s", cmd);
        mxFree(cmd);
        mexErrMsgIdAndTxt("jdai:usage", "jdai: unknown command '%s'", name);
    }
}