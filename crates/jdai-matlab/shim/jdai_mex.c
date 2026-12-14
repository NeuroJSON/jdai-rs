/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
 *
 * jdai_mex.c — the MATLAB / GNU Octave MEX shim over the jdai-matlab Rust static
 * library, the counterpart of jdi's bindings/matlab/jdai_mex.cpp.
 *
 * Compiled by `mex` (MATLAB) or `mkoctfile` (Octave) against the host's own mex.h
 * and linked with libjdai_matlab.a, so the MEX API's versioned symbol names, the
 * interleaved-complex layout and the exact ABI come from the host. This shim holds
 * mexFunction, the op dispatch, the mx* wrappers and the materialiser that turns the
 * Rust library's node tree (jdai_node.h) into mxArrays; the jdai logic and the Value
 * conversion live in the Rust library (src/), which never sees an mxArray.
 *
 * Called through the jdai class (jdai.m) as jdai_mex(op, ...), exactly as the C++
 * gateway is:
 *
 *   ver = jdai_mex('version')
 *   n   = jdai_mex('threads' [, n])
 *   [data, needdecode] = jdai_mex('loadbj'|'loadubjson', input[, opt])
 *   ... (savebj / loadjson / ... in later stages)
 *
 * The Rust entry points return 0 on success and, on failure, write an error id and
 * message into buffers; this shim raises those with mexErrMsgIdAndTxt after the
 * call returns. Rust never calls mexErrMsgIdAndTxt itself, and it catches its own
 * panics at that boundary, so nothing unwinds into C.
 */

#include <mex.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jdai_node.h"

/* The Rust static library's C ABI (crates/jdai-matlab/src/ffi.rs). Each returns 0
 * on success; on failure it NUL-terminates the error id and message into the
 * buffers given (truncated to fit), which raise_error below turns into a MEX error. */
extern int jdai_mex_version(char *out, int outlen,
                            char *err_id, int err_idlen, char *err_msg, int err_msglen);
extern int jdai_mex_threads(int *out,
                            char *err_id, int err_idlen, char *err_msg, int err_msglen);
extern int jdai_mex_set_threads(int n,
                                char *err_id, int err_idlen, char *err_msg, int err_msglen);
extern int jdai_mex_load(const uint8_t *input, int64_t input_len, int ubjson,
                         int jdata_decode, int simplify,
                         int wantmap, int mmaponly, int octave,
                         jd_result *res,
                         char *err_id, int err_idlen, char *err_msg, int err_msglen);
extern int jdai_mex_load_json(const uint8_t *input, int64_t input_len,
                              int jdata_decode, int simplify, int simplify_array,
                              int fastarray, int octave, int data_replace,
                              int wantmap, int mmaponly,
                              jd_result *res,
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

/* Whether this runs in GNU Octave (whose chars are bytes and whose cell2mat keeps empty
 * cells); asked once, as the gateway's octave() does. */
static int is_octave(void)
{
    static int is = -1;
    if (is < 0) {
        mxArray *in[2];
        mxArray *out = NULL;
        in[0] = mxCreateString("OCTAVE_VERSION");
        in[1] = mxCreateString("builtin");
        mexCallMATLAB(1, &out, 2, in, "exist");
        is = (out && mxGetScalar(out) != 0) ? 1 : 0;
        mxDestroyArray(in[0]);
        mxDestroyArray(in[1]);
        mxDestroyArray(out);
    }
    return is;
}

/* a malloc'd copy of a C string (mxMalloc, so the caller frees with mxFree) */
static char *mxStringToMalloc(const char *s);

/* a case-insensitive strcmp (the opt struct's names are case-insensitive, as the
 * gateway's Opts reads them) */
static int mxStrcmpi(const char *a, const char *b)
{
    while (*a && *b) {
        char ca = *a, cb = *b;
        if (ca >= 'A' && ca <= 'Z') ca = (char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (char)(cb - 'A' + 'a');
        if (ca != cb) {
            return (int)(unsigned char)ca - (int)(unsigned char)cb;
        }
        ++a;
        ++b;
    }
    return (int)(unsigned char)*a - (int)(unsigned char)*b;
}

/* ----------------------------------------------------------------------
 * the materialiser: the Rust node tree -> mxArrays
 * ---------------------------------------------------------------------- */

typedef struct {
    const jd_node *nodes;
    int64_t n_nodes;
    const uint8_t *bytes;
} mat;

static mxArray *mat_node(const mat *c, int idx);

/* the mxClassID of a JD_CL_* value */
static mxClassID class_id(int jdcls)
{
    switch (jdcls) {
        case JD_CL_DOUBLE:
            return mxDOUBLE_CLASS;
        case JD_CL_SINGLE:
            return mxSINGLE_CLASS;
        case JD_CL_INT8:
            return mxINT8_CLASS;
        case JD_CL_UINT8:
            return mxUINT8_CLASS;
        case JD_CL_INT16:
            return mxINT16_CLASS;
        case JD_CL_UINT16:
            return mxUINT16_CLASS;
        case JD_CL_INT32:
            return mxINT32_CLASS;
        case JD_CL_UINT32:
            return mxUINT32_CLASS;
        case JD_CL_INT64:
            return mxINT64_CLASS;
        case JD_CL_UINT64:
            return mxUINT64_CLASS;
        case JD_CL_LOGICAL:
            return mxLOGICAL_CLASS;
        default:
            return mxCHAR_CLASS;
    }
}

/* a 1x1 scalar of the node's class; complex scalars take their imaginary part from
 * the byte arena at imag_off */
static mxArray *mat_scalar(const jd_node *nd, const uint8_t *bytes)
{
    mxArray *r;
    int es;
    mxClassID cls;

    if (nd->complex) {
        double re = nd->d;
        double im = 0.0;
        memcpy(&im, bytes + nd->imag_off, sizeof(im));

        if (nd->cls == JD_CL_SINGLE) {
            r = mxCreateNumericMatrix(1, 1, mxSINGLE_CLASS, mxCOMPLEX);
            if (r) {
                float f = (float)re, g = (float)im;
                memcpy(mxGetData(r), &f, 4);
                memcpy(mxGetImagData(r), &g, 4);
            }
            return r;
        }
        r = mxCreateDoubleMatrix(1, 1, mxCOMPLEX);
        if (r) {
            *mxGetPr(r) = re;
            *mxGetPi(r) = im;
        }
        return r;
    }

    switch (nd->cls) {
        case JD_CL_DOUBLE:
            return mxCreateDoubleScalar(nd->d);
        case JD_CL_SINGLE:
            r = mxCreateNumericMatrix(1, 1, mxSINGLE_CLASS, mxREAL);
            if (r) {
                float f = (float)nd->d;
                memcpy(mxGetData(r), &f, 4);
            }
            return r;
        case JD_CL_LOGICAL:
            return mxCreateLogicalScalar(nd->i != 0);
        case JD_CL_INT8:
            cls = mxINT8_CLASS;
            es = 1;
            break;
        case JD_CL_UINT8:
            cls = mxUINT8_CLASS;
            es = 1;
            break;
        case JD_CL_INT16:
            cls = mxINT16_CLASS;
            es = 2;
            break;
        case JD_CL_UINT16:
            cls = mxUINT16_CLASS;
            es = 2;
            break;
        case JD_CL_INT32:
            cls = mxINT32_CLASS;
            es = 4;
            break;
        case JD_CL_UINT32:
            cls = mxUINT32_CLASS;
            es = 4;
            break;
        case JD_CL_INT64:
            cls = mxINT64_CLASS;
            es = 8;
            break;
        default: /* JD_CL_UINT64 */
            cls = mxUINT64_CLASS;
            es = 8;
            break;
    }
    r = mxCreateNumericMatrix(1, 1, cls, mxREAL);
    if (r) {
        uint64_t u = (uint64_t)nd->i;
        memcpy(mxGetData(r), &u, (size_t)es);
    }
    return r;
}

/* a 1xN char array whose codes are the node's bytes (Octave keeps the bytes; the
 * MATLAB UTF-8 decode is a later parity step). A JD_CHARS node with count 1 and no
 * bytes is a 0x0 char array, as loadbj's '' reads in a SoA column. */
static mxArray *mat_chars(const jd_node *nd, const uint8_t *bytes)
{
    const mwSize dims[2] = {(nd->len == 0 && nd->count == 1) ? 0 : 1, (mwSize)nd->len};
    mxArray *r = mxCreateCharArray(2, dims);
    mxChar *c;
    int64_t k;

    if (r) {
        c = mxGetChars(r);
        for (k = 0; k < nd->len; ++k) {
            c[k] = (mxChar)bytes[nd->off + k];
        }
    }
    return r;
}

/* an N-D array: the class and dims the Rust side decided, the data column-major in
 * the byte arena; logical and char classes lay their elements down element by
 * element, a complex array's imaginary plane follows at imag_off */
static mxArray *mat_ndarray(const jd_node *nd, const uint8_t *bytes)
{
    mwSize dims[JDAI_MAX_NDIM];
    const uint32_t *rd;
    mxArray *r;
    int64_t n = 1, k;
    mxClassID cls;

    if (nd->ndims > JDAI_MAX_NDIM) {
        return mxCreateDoubleMatrix(0, 0, mxREAL);
    }
    rd = (const uint32_t *)(bytes + nd->dims_off);
    for (k = 0; k < nd->ndims; ++k) {
        dims[k] = (mwSize)rd[k];
        n *= (int64_t)rd[k];
    }

    cls = class_id(nd->cls);
    r = mxCreateNumericArray((mwSize)nd->ndims, dims,
                             cls == mxCHAR_CLASS ? mxCHAR_CLASS : cls,
                             nd->complex ? mxCOMPLEX : mxREAL);
    if (!r) {
        return r;
    }

    if (cls == mxCHAR_CLASS) {
        mxChar *c = mxGetChars(r);
        for (k = 0; k < n; ++k) {
            c[k] = (mxChar)bytes[nd->off + k];
        }
    } else if (cls == mxLOGICAL_CLASS) {
        mxLogical *l = mxGetLogicals(r);
        for (k = 0; k < n; ++k) {
            l[k] = bytes[nd->off + k] != 0;
        }
    } else if (nd->complex) {
        /* the two planes: the real one at off/len, the imaginary one at imag_off,
         * each n elements of the class's size */
        size_t es = mxGetElementSize(r);
        if (n > 0) {
            memcpy(mxGetData(r), bytes + nd->off, (size_t)n * es);
            memcpy(mxGetImagData(r), bytes + nd->imag_off, (size_t)n * es);
        }
    } else {
        size_t es = mxGetElementSize(r);
        if (n > 0) {
            memcpy(mxGetData(r), bytes + nd->off, (size_t)n * es);
        }
    }
    return r;
}

/* the k-th child index of a container: a subtree is not a contiguous run, so cells,
 * structs and SoA records carry their children's node indices as a little-endian
 * i32 list in the byte arena at `first` */
static int mat_child(const mat *c, const jd_node *nd, int k)
{
    int32_t idx;
    memcpy(&idx, c->bytes + nd->first + 4 * (size_t)k, sizeof(idx));
    return idx;
}

/* a cell array of the node's children; an empty list is a 0x1 cell (the gateway's
 * `list`, mxCreateCellMatrix(0, 1)), and `ndims` 1 makes an empty cell 0x0 (loadjson's
 * eval'd empty list, cell2mat's empty) or, with children, an n x 1 column (the
 * gateway's object_join annotations cell) */
static mxArray *mat_cell(const mat *c, const jd_node *nd)
{
    mxArray *r;
    int64_t k;

    if (nd->count > 0) {
        /* ndims 1 marks a column (the gateway's object_join annotations cell,
         * mxCreateCellMatrix(n, 1)); any other non-empty cell is a 1 x n row */
        r = nd->ndims == 1
            ? mxCreateCellMatrix((mwSize)nd->count, 1)
            : mxCreateCellMatrix(1, (mwSize)nd->count);
    } else if (nd->ndims == 1) {
        r = mxCreateCellMatrix(0, 0);
    } else {
        r = mxCreateCellMatrix(0, 1);
    }

    if (r) {
        for (k = 0; k < nd->count; ++k) {
            mxArray *v = mat_node(c, mat_child(c, nd, (int)k));
            mxSetCell(r, (mwIndex)k, v);
        }
    }
    return r;
}

/* Whether a field name is a plain MATLAB identifier (the gateway's `field_name`):
 * a letter, then letters, digits or underscores. Anything else goes through
 * jsonlab's encodevarname, as the gateway does. */
static int plain_name(const char *s, int len)
{
    int k;

    if (len <= 0) {
        return 0;
    }
    if (!((s[0] >= 'a' && s[0] <= 'z') || (s[0] >= 'A' && s[0] <= 'Z'))) {
        return 0;
    }
    for (k = 1; k < len; ++k) {
        char c = s[k];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '_')) {
            return 0;
        }
    }
    return 1;
}

/* read one length-prefixed field name out of the byte arena and encode it as
 * loadbj sets it: the name, or encodevarname of it (jsonlab's rule, asked of the
 * host). Names over 63 characters are refused, as the gateway refuses them. */
static char *mat_field_name(const uint8_t *bytes, int32_t off, int32_t *len)
{
    uint32_t n;
    char *s;
    memcpy(&n, bytes + off, sizeof(n));

    if (n > 63) {
        mexErrMsgIdAndTxt("jdai:unsupported",
                          "member names longer than 63 characters");
    }

    s = (char *)mxMalloc((size_t)n + 1);
    memcpy(s, bytes + off + 4, n);
    s[n] = '\0';
    *len = (int32_t)n;

    if (n == 0) {
        mxFree(s);
        return mxStringToMalloc("x0x0_");
    }
    if (plain_name(s, (int)n)) {
        return s;
    }

    {
        mxArray *in = mxCreateString(s);
        mxArray *out = NULL;
        char *enc;
        mxFree(s);
        mexCallMATLAB(1, &out, 1, &in, "encodevarname");
        mxDestroyArray(in);
        enc = mxArrayToString(out);
        mxDestroyArray(out);
        if (!enc) {
            return mxStringToMalloc("x");
        }
        s = mxStringToMalloc(enc);
        mxFree(enc);
        if (strlen(s) > 63) {
            mexErrMsgIdAndTxt("jdai:unsupported",
                              "member names longer than 63 characters");
        }
        return s;
    }
}

/* a malloc'd copy of a C string (mxMalloc, so the caller frees with mxFree) */
static char *mxStringToMalloc(const char *s)
{
    char *r = (char *)mxMalloc(strlen(s) + 1);
    strcpy(r, s);
    return r;
}

/* a struct (1x1): the field names (encoded as loadbj sets them) and the child
 * values the node describes */
static mxArray *mat_struct(const mat *c, const jd_node *nd)
{
    const uint8_t *bytes = c->bytes;
    char **names;
    mxArray *r;
    int32_t off = nd->fields_off;
    int f;

    if (nd->nfields <= 0) {
        return mxCreateStructMatrix(1, 1, 0, NULL);
    }
    names = (char **)mxMalloc(sizeof(char *) * (size_t)nd->nfields);
    for (f = 0; f < nd->nfields; ++f) {
        int32_t len;
        names[f] = mat_field_name(bytes, off, &len);
        off += 4 + len;
    }

    r = mxCreateStructMatrix(1, 1, nd->nfields, (const char **)names);
    if (r) {
        for (f = 0; f < nd->nfields; ++f) {
            mxArray *v = mat_node(c, mat_child(c, nd, f));
            mxSetFieldByNumber(r, 0, f, v);
        }
    }
    for (f = 0; f < nd->nfields; ++f) {
        mxFree(names[f]);
    }
    mxFree(names);
    return r;
}

/* a sparse array: the compressed columns the Rust side built (row indices, column
 * pointers, real and imaginary planes in the byte arena), copied into the host's
 * compressed sparse column form */
static mxArray *mat_sparse(const jd_node *nd, const uint8_t *bytes)
{
    const uint64_t *ir = (const uint64_t *)(bytes + nd->first);
    const uint64_t *jc = (const uint64_t *)(bytes + nd->dims_off);
    const double *re = (const double *)(bytes + nd->off);
    const double *im = nd->complex ? (const double *)(bytes + nd->imag_off) : NULL;
    mxArray *r;
    mwSize rows = (mwSize)nd->i;
    mwSize cols = (mwSize)nd->nfields;
    mwSize nnz = (mwSize)nd->count;
    mwSize c, k;

    if (nd->cls == JD_CL_LOGICAL && nd->complex) {
        mexErrMsgIdAndTxt("jdai:unsupported", "complex logical sparse arrays");
    }

    r = nd->cls == JD_CL_LOGICAL
            ? mxCreateSparseLogicalMatrix(rows, cols, nnz > 0 ? nnz : 1)
            : mxCreateSparse(rows, cols, nnz > 0 ? nnz : 1,
                             nd->complex ? mxCOMPLEX : mxREAL);
    if (!r) {
        return r;
    }

    {
        mwIndex *oir = mxGetIr(r);
        mwIndex *ojc = mxGetJc(r);

        for (k = 0; k < nnz; ++k) {
            oir[k] = (mwIndex)ir[k];
        }
        for (c = 0; c <= cols; ++c) {
            ojc[c] = (mwIndex)jc[c];
        }

        if (nd->cls == JD_CL_LOGICAL) {
            mxLogical *l = mxGetLogicals(r);
            for (k = 0; k < nnz; ++k) {
                l[k] = re[k] != 0.0;
            }
        } else {
            double *pr = mxGetPr(r);
            for (k = 0; k < nnz; ++k) {
                pr[k] = re[k];
            }
            if (nd->complex) {
                double *pi = mxGetPi(r);
                for (k = 0; k < nnz; ++k) {
                    pi[k] = im[k];
                }
            }
        }
    }
    return r;
}

/* set s(e).path = value, making the nested structs on the way (the gateway's
 * `set_path`): the path's names are the record schema's field names */
static void soa_set_path(mxArray *s, mwIndex e, const char **path, int n, mxArray *value)
{
    int f = mxGetFieldNumber(s, path[0]);
    mxArray *sub;

    if (f < 0) {
        f = mxAddField(s, path[0]);
    }

    if (n == 1) {
        mxArray *old = mxGetFieldByNumber(s, e, f);
        if (old) {
            mxDestroyArray(old);
        }
        mxSetFieldByNumber(s, e, f, value);
        return;
    }

    sub = mxGetFieldByNumber(s, e, f);
    if (!sub || !mxIsStruct(sub)) {
        if (sub) {
            mxDestroyArray(sub);
        }
        /* the nested record's names: the schema's fields at this level, in order */
        sub = mxCreateStructMatrix(1, 1, 0, NULL);
        mxSetFieldByNumber(s, e, f, sub);
    }
    /* the nested struct's fields are added on the way down (mxAddField above) */
    soa_set_path(sub, 0, path + 1, n - 1, value);
}

/* a structure-of-arrays record: the count x 1 struct array the JD_SOA_CELL nodes
 * fill, permuted to MATLAB's column-major positions when the record count is N-D */
static mxArray *mat_soa(const mat *c, const jd_node *nd)
{
    const uint8_t *bytes = c->bytes;
    int32_t recs = nd->imag_off;
    int32_t nf = nd->nfields;
    int32_t ndims = nd->ndims;
    char **names;
    mxArray *s, *r;
    mwSize mdims[JDAI_MAX_NDIM];
    int32_t f;
    int64_t k;

    if (nf <= 0) {
        return mxCreateStructMatrix(1, 1, 0, NULL);
    }

    names = (char **)mxMalloc(sizeof(char *) * (size_t)nf);
    {
        int32_t off = nd->fields_off;
        for (f = 0; f < nf; ++f) {
            int32_t len;
            names[f] = mat_field_name(bytes, off, &len);
            off += 4 + len;
        }
    }

    if (ndims > 1) {
        const uint64_t *rd = (const uint64_t *)(bytes + nd->dims_off);
        for (k = 0; k < ndims; ++k) {
            mdims[k] = (mwSize)rd[k];
        }
    }

    s = mxCreateStructMatrix((mwSize)recs, 1, nf, (const char **)names);
    if (!s) {
        return NULL;
    }

    for (k = 0; k < nd->count; ++k) {
        const jd_node *sc = &c->nodes[mat_child(c, nd, (int)k)];
        const char **path;
        mxArray *value;
        int32_t off = sc->off;
        int32_t j;

        path = (const char **)mxMalloc(sizeof(char *) * (size_t)sc->nfields);
        for (j = 0; j < sc->nfields; ++j) {
            int32_t len;
            path[j] = mat_field_name(bytes, off, &len);
            off += 4 + len;
        }
        value = mat_node(c, sc->first);
        soa_set_path(s, (mwIndex)sc->count, path, sc->nfields, value);
        for (j = 0; j < sc->nfields; ++j) {
            mxFree((char *)path[j]);
        }
        mxFree((void *)path);
    }

    if (nd->complex && ndims > 1) {
        /* record r (row-major over dims) goes to MATLAB's column-major position:
         * the Rust side precomputed the permutation */
        const uint64_t *perm = (const uint64_t *)(bytes + nd->off);
        mxArray *t = mxCreateStructArray((mwSize)ndims, mdims, nf, (const char **)names);
        int64_t rr;

        if (!t) {
            mxDestroyArray(s);
            return NULL;
        }
        for (rr = 0; rr < recs; ++rr) {
            mwIndex pos = (mwIndex)perm[rr];
            for (f = 0; f < nf; ++f) {
                mxArray *v = mxGetFieldByNumber(s, (mwIndex)rr, f);
                mxSetFieldByNumber(t, pos, f, v ? mxDuplicateArray(v) : mxCreateDoubleMatrix(0, 0, mxREAL));
            }
        }
        mxDestroyArray(s);
        r = t;
    } else {
        r = s;
    }

    for (f = 0; f < nf; ++f) {
        mxFree(names[f]);
    }
    mxFree(names);
    return r;
}

/* a char array whose codes are the node's u32 code points (loadjson's eval'd text:
 * MATLAB's chars are code points above a byte); count 1 with no codes is a 0x0 char */
static mxArray *mat_text(const jd_node *nd, const uint8_t *bytes)
{
    const uint32_t *codes = (const uint32_t *)(bytes + nd->off);
    const mwSize dims[2] = {(nd->len == 0 && nd->count == 1) ? 0 : 1, (mwSize)nd->len};
    mxArray *r = mxCreateCharArray(2, dims);
    mxChar *ch;
    int64_t k;

    if (r) {
        ch = mxGetChars(r);
        for (k = 0; k < nd->len; ++k) {
            ch[k] = (mxChar)codes[k];
        }
    }
    return r;
}

/* an N-D struct array (loadjson's struct join): the names, the dims and the elements'
 * field-value node indices (i32 each, nfields per element, column-major) */
static mxArray *mat_structarray(const mat *c, const jd_node *nd)
{
    const uint8_t *bytes = c->bytes;
    char **names;
    mxArray *r;
    mwSize mdims[JDAI_MAX_NDIM];
    const uint32_t *rd;
    int32_t off = nd->fields_off;
    int f;
    int64_t e, n = 1;

    if (nd->nfields <= 0 || nd->ndims <= 0 || nd->ndims > JDAI_MAX_NDIM) {
        return mxCreateStructMatrix(1, 1, 0, NULL);
    }

    names = (char **)mxMalloc(sizeof(char *) * (size_t)nd->nfields);
    for (f = 0; f < nd->nfields; ++f) {
        int32_t len;
        names[f] = mat_field_name(bytes, off, &len);
        off += 4 + len;
    }

    rd = (const uint32_t *)(bytes + nd->dims_off);
    for (f = 0; f < nd->ndims; ++f) {
        mdims[f] = (mwSize)rd[f];
        n *= (int64_t)mdims[f];
    }

    r = mxCreateStructArray((mwSize)nd->ndims, mdims, nd->nfields, (const char **)names);
    if (r) {
        for (e = 0; e < n; ++e) {
            for (f = 0; f < nd->nfields; ++f) {
                int32_t io = nd->first + 4 * (int64_t)(e * nd->nfields + f);
                int32_t child;
                mxArray *v;
                memcpy(&child, bytes + io, sizeof(child));
                v = mat_node(c, child);
                mxSetFieldByNumber(r, (mwIndex)e, f, v);
            }
        }
    }
    for (f = 0; f < nd->nfields; ++f) {
        mxFree(names[f]);
    }
    mxFree(names);
    return r;
}

static mxArray *mat_node(const mat *c, int idx)
{
    const jd_node *nd = &c->nodes[idx];

    switch (nd->kind) {
        case JD_NULL:
            return mxCreateDoubleMatrix(0, 0, mxREAL);
        case JD_SCALAR:
            return mat_scalar(nd, c->bytes);
        case JD_CHARS:
            return mat_chars(nd, c->bytes);
        case JD_TEXT:
            return mat_text(nd, c->bytes);
        case JD_NDARRAY:
            return mat_ndarray(nd, c->bytes);
        case JD_CELL:
            return mat_cell(c, nd);
        case JD_STRUCT:
            return mat_struct(c, nd);
        case JD_STRUCTARRAY:
            return mat_structarray(c, nd);
        case JD_SPARS:
            return mat_sparse(nd, c->bytes);
        case JD_SOA:
            return mat_soa(c, nd);
        case JD_SOA_CELL:
            /* a bare record field value: the shim never asks for one alone */
            return mat_node(c, nd->first);
    }
    return mxCreateDoubleMatrix(0, 0, mxREAL);
}

/* ----------------------------------------------------------------------
 * the input: a file's bytes, or the char / uint8 array's own (loadbj's rule)
 * ---------------------------------------------------------------------- */

/* The input's bytes. Returns a buffer the caller frees with mxFree when `owned` is 1,
 * or the mxArray's own data when `owned` is 0. A uint8/int8 array is its own bytes; a
 * short char array naming an existing file reads that file; otherwise the chars are
 * the data (Octave keeps the bytes — MATLAB's UTF-16 chars are a later parity step). */
static const uint8_t *input_bytes(const mxArray *in, int64_t *len, int *owned)
{
    mwSize n;
    const mxChar *c;
    mwSize k;
    int allbytes = 1;
    uint8_t *buf;

    *owned = 1;
    *len = 0;

    if (mxIsUint8(in) || mxIsInt8(in)) {
        *len = (int64_t)mxGetNumberOfElements(in);
        *owned = 0;
        return (const uint8_t *)mxGetData(in);
    }

    if (!mxIsChar(in)) {
        mexErrMsgIdAndTxt("jdai:input",
                          "the input must be a file name, or the data as char or uint8");
    }

    n = mxGetNumberOfElements(in);
    c = mxGetChars(in);
    for (k = 0; k < n && allbytes; ++k) {
        allbytes = c[k] < 256;
    }

    /* a short all-byte char array naming an existing file: read the file */
    if (n < 4096 && allbytes) {
        char *s = (char *)mxMalloc((size_t)n + 1);
        FILE *f;
        long sz;

        for (k = 0; k < n; ++k) {
            s[k] = (char)(unsigned char)c[k];
        }
        s[n] = '\0';
        f = fopen(s, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (sz < 0) {
                sz = 0;
            }
            buf = (uint8_t *)mxMalloc((size_t)sz + 1);
            *len = (int64_t)fread(buf, 1, (size_t)sz, f);
            fclose(f);
            mxFree(s);
            return buf;
        }
        mxFree(s);
    }

    /* otherwise the chars are the data, as bytes */
    buf = (uint8_t *)mxMalloc((size_t)n + 1);
    for (k = 0; k < n; ++k) {
        buf[k] = (uint8_t)(unsigned char)c[k];
    }
    *len = (int64_t)n;
    return buf;
}

/* The json input's bytes (the gateway's json_input): a non-char is its own bytes; a char
 * array of all bytes (ASCII, or below 256 in Octave) is a file name or the text itself
 * (input_bytes); otherwise the chars are UTF-16 code units, encoded as UTF-8 (surrogate
 * pairs joined). Returns a buffer the caller frees with mxFree when `owned` is 1. */
static const uint8_t *json_input(const mxArray *in, int64_t *len, int *owned)
{
    if (!mxIsChar(in)) {
        return input_bytes(in, len, owned);
    }

    {
        mwSize n = mxGetNumberOfElements(in);
        const mxChar *ch = mxGetChars(in);
        mwSize k;
        int allbytes = 1;

        for (k = 0; k < n && allbytes; ++k) {
            allbytes = ch[k] < 128 || (is_octave() && ch[k] < 256);
        }

        if (allbytes) {
            return input_bytes(in, len, owned); /* a file name, or the text itself */
        }

        /* UTF-16 code units as UTF-8 */
        {
            uint8_t *buf = (uint8_t *)mxMalloc(n * 4 + 1);
            int64_t o = 0;
            static const uint8_t lead[4] = {0x00, 0xC0, 0xE0, 0xF0};

            for (k = 0; k < n; ++k) {
                uint32_t cp = (uint32_t)ch[k];
                int extra;

                if (cp >= 0xD800 && cp < 0xDC00 && k + 1 < n &&
                        ch[k + 1] >= 0xDC00 && ch[k + 1] < 0xE000) {
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (ch[k + 1] - 0xDC00);
                    ++k;
                }

                extra = cp < 0x80 ? 0 : cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
                buf[o++] = (uint8_t)(lead[extra] | (cp >> (6 * extra)));
                {
                    int b;
                    for (b = extra - 1; b >= 0; --b) {
                        buf[o++] = (uint8_t)(0x80 | ((cp >> (6 * b)) & 0x3F));
                    }
                }
            }
            buf[o] = '\0';
            *len = (int64_t)o;
            *owned = 1;
            return buf;
        }
    }
}

/* ----------------------------------------------------------------------
 * the options: the gateway's Opts, read from the opt struct
 * ---------------------------------------------------------------------- */

/* The opt struct's field value for `name`, case-insensitively, or NULL. */
static const mxArray *opt_get(const mxArray *opt, const char *name)
{
    int nf, k;

    if (!opt || !mxIsStruct(opt)) {
        return NULL;
    }
    nf = mxGetNumberOfFields(opt);
    for (k = 0; k < nf; ++k) {
        const char *fn = mxGetFieldNameByNumber(opt, k);
        if (fn && mxStrcmpi(fn, name) == 0) {
            return mxGetFieldByNumber(opt, 0, k);
        }
    }
    return NULL;
}

/* The opt struct's number for `name` (a char is read as its number, as the gateway's
 * Opts::num does), or `dflt` when the option is absent. */
static double opt_num(const mxArray *opt, const char *name, double dflt)
{
    const mxArray *v = opt_get(opt, name);

    if (!v) {
        return dflt;
    }
    if (mxIsChar(v)) {
        return mxGetScalar(v);
    }
    if (mxIsNumeric(v) && mxGetNumberOfElements(v) == 1) {
        return mxGetScalar(v);
    }
    return dflt;
}

/* The MMapExclude/MMapInclude filters of a JSON-Mmap table (the gateway's mmap_cell):
 * jsonlab's filterjsonmmap does them, exclude first then include; without it the
 * gateway leaves the input to loadbj.m/loadjson.m */
static mxArray *filter_json_mmap(mxArray *c, const mxArray *opt)
{
    static const char *const filters[] = {"MMapExclude", "MMapInclude"};
    int f;

    for (f = 0; f < 2; ++f) {
        const mxArray *pat = opt_get(opt, filters[f]);

        if (pat && !mxIsEmpty(pat)) {
            mxArray *in[3];
            mxArray *out = NULL;
            mxArray *q[2];

            q[0] = mxCreateString("filterjsonmmap");
            q[1] = mxCreateString("builtin");
            mexCallMATLAB(1, &out, 2, q, "exist");
            int has = (out && mxGetScalar(out) != 0);
            mxDestroyArray(q[0]);
            mxDestroyArray(q[1]);
            mxDestroyArray(out);
            out = NULL;

            if (!has) {
                mexErrMsgIdAndTxt("jdai:unsupported",
                                  "MMapInclude/MMapExclude without jsonlab's filterjsonmmap");
            }

            in[0] = c;
            in[1] = mxDuplicateArray(pat);
            in[2] = mxCreateDoubleScalar((double)f);
            mexCallMATLAB(1, &out, 3, in, "filterjsonmmap");
            mxDestroyArray(in[1]);
            mxDestroyArray(in[2]);
            mxDestroyArray(c);

            if (!out) {
                mexErrMsgIdAndTxt("jdai:unsupported",
                                  "MMapInclude/MMapExclude without jsonlab's filterjsonmmap");
            }
            c = out;
        }
    }

    return c;
}

/* ----------------------------------------------------------------------
 * loadbj / loadubjson
 * ---------------------------------------------------------------------- */

static void do_load(int nlhs, mxArray *plhs[], const mxArray *input, const mxArray *opt, int ubjson)
{
    char err_id[JDAI_ERR_ID_LEN], err_msg[JDAI_ERR_MSG_LEN];
    jd_result res;
    mat c;
    int64_t len = 0;
    int owned;
    const uint8_t *bytes;
    int st;
    int jdata_decode, simplify, mmaponly, wantmap;

    err_id[0] = err_msg[0] = '\0';
    memset(&res, 0, sizeof(res));

    /* the gateway's load_binary: the options it refuses leave it to loadbj.m */
    if (opt_num(opt, "UseMap", 0) != 0 || opt_num(opt, "NameIsString", 0) != 0 ||
            opt_get(opt, "ObjectID") || opt_get(opt, "MaxBuffer") ||
            opt_num(opt, "SimplifyCellArray", 0) != 0 || opt_num(opt, "FormatVersion", 2) < 2 ||
            nlhs > 3) {
        mexErrMsgIdAndTxt("jdai:unsupported", "these options");
    }

    jdata_decode = (int)opt_num(opt, "JDataDecode", 1);
    simplify = (int)opt_num(opt, "SimplifyCell", 1);
    mmaponly = (int)opt_num(opt, "MmapOnly", 0) != 0;
    wantmap = mmaponly || nlhs > 2;

    bytes = input_bytes(input, &len, &owned);
    st = jdai_mex_load(bytes, len, ubjson, jdata_decode, simplify,
                       wantmap, mmaponly, is_octave(), &res,
                       err_id, (int)sizeof(err_id), err_msg, (int)sizeof(err_msg));
    if (owned) {
        mxFree((void *)bytes);
    }
    if (st != 0) {
        raise_error(err_id, err_msg);
    }

    c.nodes = res.nodes;
    c.n_nodes = res.n_nodes;
    c.bytes = res.bytes;

    if (mmaponly) {
        /* the table alone: it, needdecode false, it (the gateway's mmap_only) */
        mxArray *mm = res.mmap >= 0 ? mat_node(&c, (int)res.mmap) : mxCreateCellMatrix(1, 0);
        mm = filter_json_mmap(mm, opt);

        if (nlhs > 0) {
            plhs[0] = mm;
        }
        if (nlhs > 1) {
            plhs[1] = mxCreateLogicalScalar(0);
        }
        if (nlhs > 2) {
            plhs[2] = mxDuplicateArray(mm);
        }
        return;
    }

    if (nlhs > 0) {
        plhs[0] = res.n_nodes > 0 ? mat_node(&c, (int)res.root) : mxCreateDoubleMatrix(0, 0, mxREAL);
    }
    if (nlhs > 1) {
        plhs[1] = mxCreateLogicalScalar(res.needdecode != 0);
    }
    if (nlhs > 2) {
        mxArray *mm = res.mmap >= 0 ? mat_node(&c, (int)res.mmap) : mxCreateCellMatrix(1, 0);
        plhs[2] = filter_json_mmap(mm, opt);
    }
}

/* ----------------------------------------------------------------------
 * loadjson
 * ---------------------------------------------------------------------- */

static void do_load_json(int nlhs, mxArray *plhs[], const mxArray *input, const mxArray *opt)
{
    char err_id[JDAI_ERR_ID_LEN], err_msg[JDAI_ERR_MSG_LEN];
    jd_result res;
    mat c;
    int64_t len = 0;
    int owned;
    const uint8_t *bytes;
    int st;
    int jdata_decode, simplify, simplify_array, fastarray, data_replace, mmaponly, wantmap;

    err_id[0] = err_msg[0] = '\0';
    memset(&res, 0, sizeof(res));

    /* the gateway's load_json: the options it refuses leave it to loadjson.m */
    if (opt_num(opt, "UseMap", 0) != 0 || opt_get(opt, "ObjectID") ||
            opt_num(opt, "ParseStringArray", 0) != 0 || opt_num(opt, "BuiltinJSON", 0) != 0 ||
            opt_num(opt, "Raw", 0) != 0 || opt_num(opt, "Header", 0) != 0 ||
            opt_get(opt, "Encoding") || opt_get(opt, "WebOptions") ||
            opt_num(opt, "ShowProgress", 0) != 0 || opt_num(opt, "FormatVersion", 3) < 2 ||
            nlhs > 3) {
        mexErrMsgIdAndTxt("jdai:unsupported", "these options");
    }

    jdata_decode = (int)opt_num(opt, "JDataDecode", 1);
    simplify = (int)opt_num(opt, "SimplifyCell", 1);
    /* SimplifyCellArray defaults to SimplifyCell in json mode (the gateway's Converter) */
    simplify_array = (int)opt_num(opt, "SimplifyCellArray", simplify ? 1 : 0);
    fastarray = (int)opt_num(opt, "FastArrayParser", 1);
    data_replace = (int)opt_num(opt, "DataReplace", 1);
    mmaponly = (int)opt_num(opt, "MmapOnly", 0) != 0;
    wantmap = mmaponly || nlhs > 2;

    bytes = json_input(input, &len, &owned);
    st = jdai_mex_load_json(bytes, len, jdata_decode, simplify, simplify_array,
                            fastarray, is_octave(), data_replace,
                            wantmap, mmaponly, &res,
                            err_id, (int)sizeof(err_id), err_msg, (int)sizeof(err_msg));
    if (owned) {
        mxFree((void *)bytes);
    }
    if (st != 0) {
        raise_error(err_id, err_msg);
    }

    c.nodes = res.nodes;
    c.n_nodes = res.n_nodes;
    c.bytes = res.bytes;

    if (mmaponly) {
        /* the table alone: it, needdecode false, it (the gateway's mmap_only) */
        mxArray *mm = res.mmap >= 0 ? mat_node(&c, (int)res.mmap) : mxCreateCellMatrix(1, 0);
        mm = filter_json_mmap(mm, opt);

        if (nlhs > 0) {
            plhs[0] = mm;
        }
        if (nlhs > 1) {
            plhs[1] = mxCreateLogicalScalar(0);
        }
        if (nlhs > 2) {
            plhs[2] = mxDuplicateArray(mm);
        }
        return;
    }

    if (nlhs > 0) {
        plhs[0] = res.n_nodes > 0 ? mat_node(&c, (int)res.root) : mxCreateDoubleMatrix(0, 0, mxREAL);
    }
    if (nlhs > 1) {
        plhs[1] = mxCreateLogicalScalar(res.needdecode != 0);
    }
    if (nlhs > 2) {
        mxArray *mm = res.mmap >= 0 ? mat_node(&c, (int)res.mmap) : mxCreateCellMatrix(1, 0);
        plhs[2] = filter_json_mmap(mm, opt);
    }
}

/* ---------------------------------------------------------------------- */

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    char err_id[JDAI_ERR_ID_LEN], err_msg[JDAI_ERR_MSG_LEN];
    char *cmd;
    int st;

    err_id[0] = err_msg[0] = '\0';

    if (nrhs < 1 || !mxIsChar(prhs[0])) {
        mexErrMsgIdAndTxt("jdai:usage",
                          "usage: jdai_mex('version'|'threads'[, n]|'loadbj'|'loadubjson'|'savebj'|...); "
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

    if (strcmp(cmd, "loadbj") == 0 || strcmp(cmd, "loadubjson") == 0) {
        int ubjson = strcmp(cmd, "loadubjson") == 0;
        const mxArray *opt = nrhs > 2 ? prhs[2] : NULL;
        mxFree(cmd);
        if (nrhs < 2) {
            mexErrMsgIdAndTxt("jdai:usage", "jdai.loadbj(input): no input");
        }
        do_load(nlhs, plhs, prhs[1], opt, ubjson);
        return;
    }

    if (strcmp(cmd, "loadjson") == 0) {
        const mxArray *opt = nrhs > 2 ? prhs[2] : NULL;
        mxFree(cmd);
        if (nrhs < 2) {
            mexErrMsgIdAndTxt("jdai:usage", "jdai.loadjson(input): no input");
        }
        do_load_json(nlhs, plhs, prhs[1], opt);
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