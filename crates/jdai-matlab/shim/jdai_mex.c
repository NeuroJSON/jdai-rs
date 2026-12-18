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
#include <ctype.h>
#include <stdarg.h>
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
extern int jdai_mex_load_msgpack(const uint8_t *input, int64_t input_len,
                                 int jdata_decode, int simplify,
                                 jd_result *res,
                                 char *err_id, int err_idlen, char *err_msg, int err_msglen);
extern int jdai_mex_load_yaml(const uint8_t *input, int64_t input_len,
                              int jdata_decode, int simplify,
                              jd_result *res,
                              char *err_id, int err_idlen, char *err_msg, int err_msglen);
extern int jdai_mex_save(const jd_sval *obj, const char *root, const jd_sopt *opt,
                         int forceroot, int octave,
                         uint8_t **out, int64_t *out_len,
                         char *err_id, int err_idlen, char *err_msg, int err_msglen);
extern int jdai_mex_save_yaml(const jd_sval *obj, const char *root, const jd_ysopt *opt,
                              uint8_t **out, int64_t *out_len,
                              char *err_id, int err_idlen, char *err_msg, int err_msglen);
extern int jdai_mex_zip(const uint8_t *input, int64_t input_len, const char *method,
                        int level, int unzip,
                        uint8_t **out, int64_t *out_len,
                        char *err_id, int err_idlen, char *err_msg, int err_msglen);
/* Free a block one of the save/zip entry points allocated (Rust's allocator, not
 * the C library's), so the shim never frees Rust memory with free(). */
extern void jdai_mex_free(uint8_t *p, int64_t len);
/* whether the MEX runs in Octave (chars are bytes there, UTF-16 in MATLAB) */
extern void jdai_mex_set_host(int octave);

#define JDAI_ERR_ID_LEN 64
#define JDAI_ERR_MSG_LEN 1024
#define JDAI_VER_LEN 64

/* Raise the error a Rust call left in id/msg. mexErrMsgIdAndTxt does not return. */
static void raise_error(const char *id, const char *msg)
{
    mexErrMsgIdAndTxt((id && id[0]) ? id : "jdai:error", "%s",
                      (msg && msg[0]) ? msg : "jdai failed");
}

/* A value or option the gateway leaves to jsonlab's .m code, raised the way the
 * gateway raises its Unsupported: the message "jdai: {what} are handled by the .m
 * implementation". mexErrMsgIdAndTxt does not return. */
static void raise_unsupported(const char *fmt, ...)
{
    char what[JDAI_ERR_MSG_LEN];
    char msg[JDAI_ERR_MSG_LEN + 64];
    va_list ap;

    va_start(ap, fmt);
    vsnprintf(what, sizeof(what), fmt, ap);
    va_end(ap);
    snprintf(msg, sizeof(msg), "jdai: %s are handled by the .m implementation", what);
    mexErrMsgIdAndTxt("jdai:unsupported", "%s", msg);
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

/* A saver's text as a char row: Octave's chars are bytes, so the UTF-8 as it is;
 * MATLAB's are UTF-16, so valid UTF-8 is decoded to its code units (a byte that is
 * not UTF-8 stays the char it is), as savejson.m and saveyaml.m return their text */
static mxArray *text_mx(const uint8_t *p, int64_t n)
{
    mwSize dims[2] = {1, (mwSize)n};
    mxArray *a;
    mxChar *c;
    int64_t k = 0, m = 0;

    if (is_octave()) {
        a = mxCreateCharArray(2, dims);
        c = mxGetChars(a);
        for (k = 0; k < n; ++k) {
            c[k] = (mxChar)p[k];
        }
        return a;
    }

    /* at most one code unit per byte */
    c = (mxChar *)mxMalloc((size_t)(n > 0 ? n : 1) * sizeof(mxChar));
    while (k < n) {
        const unsigned char b = p[k];
        int extra = b < 0x80 ? 0 : (b >> 5) == 6 ? 1 : (b >> 4) == 14 ? 2 : (b >> 3) == 30 ? 3 : -1;
        uint32_t cp = b;
        int i, bad = extra < 0 || k + extra >= n + (extra ? 0 : 1);

        for (i = 1; !bad && i <= extra; ++i) {
            bad = (p[k + i] & 0xC0) != 0x80;
        }
        if (bad) {
            extra = 0;
        } else if (extra) {
            cp = b & (0x3F >> extra);
            for (i = 1; i <= extra; ++i) {
                cp = (cp << 6) | (p[k + i] & 0x3F);
            }
        }
        if (cp >= 0x10000) {
            cp -= 0x10000;
            c[m++] = (mxChar)(0xD800 + (cp >> 10));
            c[m++] = (mxChar)(0xDC00 + (cp & 0x3FF));
        } else {
            c[m++] = (mxChar)cp;
        }
        k += 1 + extra;
    }
    dims[1] = (mwSize)m;
    a = mxCreateCharArray(2, dims);
    if (m > 0) {
        memcpy(mxGetChars(a), c, (size_t)m * sizeof(mxChar));
    }
    mxFree(c);
    return a;
}

/* a malloc'd copy of a C string (mxMalloc, so the caller frees with mxFree) */
static char *mxStringToMalloc(const char *s);
/* mat_field_name into a caller's buffer (64 bytes or more), for the per-record
 * paths that must not allocate a string per element */
static void mat_field_name_buf(const uint8_t *bytes, int32_t off, char *buf, int32_t *len);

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

/* the JD_CL_* value of an mxArray's class (the node tree's numbering, so the
 * Rust side does not depend on the host's mxClassID order — Octave's enum runs
 * cell/struct/logical/char first, MATLAB's double first) */
static int jd_class_of(const mxArray *v)
{
    switch (mxGetClassID(v)) {
        case mxDOUBLE_CLASS:
            return JD_CL_DOUBLE;
        case mxSINGLE_CLASS:
            return JD_CL_SINGLE;
        case mxINT8_CLASS:
            return JD_CL_INT8;
        case mxUINT8_CLASS:
            return JD_CL_UINT8;
        case mxINT16_CLASS:
            return JD_CL_INT16;
        case mxUINT16_CLASS:
            return JD_CL_UINT16;
        case mxINT32_CLASS:
            return JD_CL_INT32;
        case mxUINT32_CLASS:
            return JD_CL_UINT32;
        case mxINT64_CLASS:
            return JD_CL_INT64;
        case mxUINT64_CLASS:
            return JD_CL_UINT64;
        case mxLOGICAL_CLASS:
            return JD_CL_LOGICAL;
        default:
            return JD_CL_CHAR;
    }
}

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
        raise_unsupported(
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
            raise_unsupported(
                              "member names longer than 63 characters");
        }
        return s;
    }
}

/* mat_field_name into the caller's buffer instead of an mxMalloc'd string: the
 * per-record paths (a struct array's cells) run this once per record per field,
 * and a malloc per name is a malloc Octave tracks in its rb-tree. The buffer
 * holds 64 bytes; a name (or its encodevarname) over 63 characters is refused,
 * as the gateway refuses them, so it always fits. */
static void mat_field_name_buf(const uint8_t *bytes, int32_t off, char *buf, int32_t *len)
{
    uint32_t n;
    memcpy(&n, bytes + off, sizeof(n));

    if (n > 63) {
        raise_unsupported(
                          "member names longer than 63 characters");
    }

    memcpy(buf, bytes + off + 4, n);
    buf[n] = '\0';
    *len = (int32_t)n;

    if (n == 0) {
        strcpy(buf, "x0x0_");
        return;
    }
    if (plain_name(buf, (int)n)) {
        return;
    }

    {
        mxArray *in = mxCreateString(buf);
        mxArray *out = NULL;
        char *enc;
        mexCallMATLAB(1, &out, 1, &in, "encodevarname");
        mxDestroyArray(in);
        enc = mxArrayToString(out);
        mxDestroyArray(out);
        if (!enc) {
            strcpy(buf, "x");
            return;
        }
        if (strlen(enc) > 63) {
            mxFree(enc);
            raise_unsupported(
                              "member names longer than 63 characters");
        }
        strcpy(buf, enc);
        mxFree(enc);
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
 * values the node describes. A 1x1 struct is often materialised once per record
 * (a list of structs), so the names — at most 63 characters each — live on the
 * stack when there are at most SOA_PATH_MAX of them: an mxMalloc per struct is
 * an mxMalloc Octave tracks in its rb-tree. */
static mxArray *mat_struct(const mat *c, const jd_node *nd)
{
    const uint8_t *bytes = c->bytes;
    char namebuf[SOA_PATH_MAX][64];
    const char *names_stack[SOA_PATH_MAX];
    const char **names;
    char **heap = NULL;
    mxArray *r;
    int32_t off = nd->fields_off;
    int f;
    int on_stack;

    if (nd->nfields <= 0) {
        return mxCreateStructMatrix(1, 1, 0, NULL);
    }

    on_stack = nd->nfields <= SOA_PATH_MAX;
    names = on_stack ? (const char **)names_stack
                     : (const char **)mxMalloc(sizeof(char *) * (size_t)nd->nfields);
    if (!on_stack) {
        heap = (char **)mxMalloc(sizeof(char *) * (size_t)nd->nfields);
    }
    for (f = 0; f < nd->nfields; ++f) {
        int32_t len;
        char *dst;
        if (on_stack) {
            dst = namebuf[f];
        } else {
            dst = (char *)mxMalloc(64);
            heap[f] = dst;
        }
        mat_field_name_buf(bytes, off, dst, &len);
        names[f] = dst;
        off += 4 + len;
    }

    r = mxCreateStructMatrix(1, 1, nd->nfields, names);
    if (r) {
        for (f = 0; f < nd->nfields; ++f) {
            mxArray *v = mat_node(c, mat_child(c, nd, f));
            mxSetFieldByNumber(r, 0, f, v);
        }
    }
    if (!on_stack) {
        for (f = 0; f < nd->nfields; ++f) {
            mxFree(heap[f]);
        }
        mxFree(heap);
        mxFree((void *)names);
    }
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
        raise_unsupported( "complex logical sparse arrays");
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
        /* the record's field path: the names run at most 63 characters, so they
         * live on the stack — a malloc per record per field is a malloc Octave
         * tracks in its rb-tree, and the records share the schema's names.
         * Deeper nesting than SOA_PATH_MAX falls back to the allocated form. */
        char namebuf[SOA_PATH_MAX][64];
        const char *path_stack[SOA_PATH_MAX];
        const char **path;
        char *heap_names = NULL;
        mxArray *value;
        int32_t off = sc->off;
        int32_t j;

        if (sc->nfields <= SOA_PATH_MAX) {
            path = path_stack;
        } else {
            path = (const char **)mxMalloc(sizeof(char *) * (size_t)sc->nfields);
            heap_names = (char *)mxMalloc(64 * (size_t)sc->nfields);
        }
        for (j = 0; j < sc->nfields; ++j) {
            int32_t len;
            char *dst = heap_names ? heap_names + 64 * (size_t)j : namebuf[j];
            mat_field_name_buf(bytes, off, dst, &len);
            path[j] = dst;
            off += 4 + len;
        }
        value = mat_node(c, sc->first);
        soa_set_path(s, (mwIndex)sc->count, path, sc->nfields, value);
        if (heap_names) {
            mxFree((char *)path);
            mxFree(heap_names);
        }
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

/* MATLAB's horzcat of the children (loadyaml's yaml_simplify_cell joins): the gateway
 * calls the MATLAB function and lets its rules do the work; a refusal is the gateway's
 * unsupported("a list horzcat refuses"). */
static mxArray *mat_horzcat(const mat *c, const jd_node *nd)
{
    mxArray *r = NULL;
    mxArray **in;
    int64_t k;
    int n = (int)nd->count;

    if (n <= 0) {
        return mxCreateDoubleMatrix(0, 0, mxREAL);
    }

    in = (mxArray **)mxMalloc((size_t)n * sizeof(mxArray *));
    for (k = 0; k < n; ++k) {
        in[k] = mat_node(c, mat_child(c, nd, (int)k));
    }
    if (mexCallMATLAB(1, &r, n, in, "horzcat") != 0) {
        raise_unsupported("a list horzcat refuses");
    }
    mxFree(in);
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
        case JD_HORZCAT:
            return mat_horzcat(c, nd);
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
                raise_unsupported(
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
                raise_unsupported(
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
        raise_unsupported( "these options");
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
 * loadmsgpack
 * ---------------------------------------------------------------------- */

static void do_load_msgpack(int nlhs, mxArray *plhs[], const mxArray *input, const mxArray *opt)
{
    char err_id[JDAI_ERR_ID_LEN], err_msg[JDAI_ERR_MSG_LEN];
    jd_result res;
    mat c;
    int64_t len = 0;
    int owned;
    const uint8_t *bytes;
    int st;
    int jdata_decode, simplify;

    err_id[0] = err_msg[0] = '\0';
    memset(&res, 0, sizeof(res));

    /* the gateway's load_msgpack: the options it refuses leave it to loadmsgpack.m */
    if (opt_num(opt, "UseMap", 0) != 0 || nlhs > 2) {
        raise_unsupported( "these options");
    }

    jdata_decode = (int)opt_num(opt, "JDataDecode", 1);
    simplify = (int)opt_num(opt, "SimplifyCell", 1);

    bytes = input_bytes(input, &len, &owned);
    st = jdai_mex_load_msgpack(bytes, len, jdata_decode, simplify, &res,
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

    if (nlhs > 0) {
        plhs[0] = res.n_nodes > 0 ? mat_node(&c, (int)res.root) : mxCreateDoubleMatrix(0, 0, mxREAL);
    }
    if (nlhs > 1) {
        plhs[1] = mxCreateLogicalScalar(res.needdecode != 0);
    }
}

/* ----------------------------------------------------------------------
 * loadyaml
 * ---------------------------------------------------------------------- */

static void do_load_yaml(int nlhs, mxArray *plhs[], const mxArray *input, const mxArray *opt)
{
    char err_id[JDAI_ERR_ID_LEN], err_msg[JDAI_ERR_MSG_LEN];
    jd_result res;
    mat c;
    int64_t len = 0;
    int owned;
    const uint8_t *bytes;
    int st;
    int jdata_decode, simplify;

    err_id[0] = err_msg[0] = '\0';
    memset(&res, 0, sizeof(res));

    /* the gateway's load_yaml: the options it refuses leave it to loadyaml.m */
    if (opt_num(opt, "UseMap", 0) != 0 || opt_get(opt, "ObjectID") ||
            opt_num(opt, "Raw", 0) != 0 || opt_get(opt, "Encoding") ||
            opt_get(opt, "WebOptions") || opt_num(opt, "FastArrayParser", 1) == 0 ||
            nlhs > 2) {
        raise_unsupported("these options");
    }

    jdata_decode = (int)opt_num(opt, "JDataDecode", 1);
    simplify = (int)opt_num(opt, "SimplifyCell", 1);

    /* text as loadjson takes it: MATLAB's UTF-16 chars as UTF-8 (input_bytes kept the
     * low byte of each, so non-ASCII text read as junk) */
    bytes = json_input(input, &len, &owned);
    st = jdai_mex_load_yaml(bytes, len, jdata_decode, simplify, &res,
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

    if (nlhs > 0) {
        plhs[0] = res.n_nodes > 0 ? mat_node(&c, (int)res.root) : mxCreateDoubleMatrix(0, 0, mxREAL);
    }
    if (nlhs > 1) {
        plhs[1] = mxCreateLogicalScalar(res.needdecode != 0);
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
        raise_unsupported( "these options");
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

/* ----------------------------------------------------------------------
 * savebj: the mxArray tree described for the Rust library (jd_sval), and
 * do_save — the gateway's save_binary minus the file writing the shim does
 * ---------------------------------------------------------------------- */

/* Encode n chars starting at c[base], every step-th one, as UTF-8 (the gateway's
 * utf8_of): Octave keeps the low byte of each code unit, MATLAB encodes code
 * points (joining surrogate pairs). Returns the byte count; *out is malloc'd. */
static int64_t utf8_of_chars(const mxChar *c, int64_t base, int64_t n, int64_t step,
                             uint8_t **out)
{
    uint8_t *buf = (uint8_t *)malloc((size_t)n * 4 + 1);
    int64_t o = 0, k;
    static const uint8_t lead[4] = {0x00, 0xC0, 0xE0, 0xF0};

    for (k = 0; k < n; ++k) {
        uint32_t cp = (uint32_t)c[base + k * step];
        int extra;

        if (is_octave()) {
            buf[o++] = (uint8_t)(cp & 0xFF);
            continue;
        }

        if (cp >= 0xD800 && cp < 0xDC00 && k + 1 < n &&
                (uint32_t)c[base + (k + 1) * step] >= 0xDC00 &&
                (uint32_t)c[base + (k + 1) * step] < 0xE000) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + ((uint32_t)c[base + (k + 1) * step] - 0xDC00);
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

    *out = buf;
    return o;
}

/* a malloc'd copy of a C string (the jd_sval tree is malloc'd throughout, so
 * its strings are too — not mxStringToMalloc, whose mxMalloc memory the tree's
 * free() would corrupt) */
static char *dup_cstr(const char *s)
{
    char *r = (char *)malloc(strlen(s) + 1);

    if (r) {
        strcpy(r, s);
    }
    return r;
}

/* decodevarname of a field name holding "0x" (the gateway's key): NULL when the
 * name does not hold it or there is nothing to decode. The caller frees. */
static char *decode_var_name(const char *name)
{
    mxArray *in, *out = NULL;
    char *r = NULL;

    if (strstr(name, "0x") == NULL) {
        return NULL;
    }

    in = mxCreateString(name);
    if (!in) {
        return NULL;
    }
    mexCallMATLAB(1, &out, 1, &in, "decodevarname");
    mxDestroyArray(in);

    if (out && mxIsChar(out)) {
        /* the decoding, even when it is empty (x0x0_ decodes to "") */
        char *s = mxArrayToString(out); /* mxFree memory */
        r = dup_cstr(s ? s : "");
        mxFree(s);
    }
    if (out) {
        mxDestroyArray(out);
    }
    return r;
}

/* One field of a struct, decoded for the tree (the gateway's key): the name as
 * MATLAB holds it, and decodevarname of it when it holds "0x". */
static void fill_sfield(jd_sfield *f, const mxArray *v, int fn)
{
    const char *name = mxGetFieldNameByNumber(v, fn);

    f->name = dup_cstr(name ? name : "");
    f->dname = decode_var_name(f->name);
}

/* The mxArray's dimensions, malloc'd (the gateway's dims_of). */
static int64_t *mx_dims(const mxArray *v, int64_t *nd)
{
    const mwSize md = mxGetNumberOfDimensions(v);
    const mwSize *d = mxGetDimensions(v);
    int64_t *r;
    mwSize k;

    *nd = (int64_t)md;
    r = (int64_t *)malloc(sizeof(int64_t) * (size_t)(md > 0 ? md : 1));
    for (k = 0; k < md; ++k) {
        r[k] = (int64_t)d[k];
    }
    return r;
}

/* The mxArray described as a jd_sval (the tree the Rust Saver reads). A value of
 * a class savebj refuses raises jdai:unsupported, as the gateway's any() does.
 * The caller frees the tree with save_sval_free. */
static jd_sval *save_sval(const mxArray *v, int unpackhex)
{
    jd_sval *s = (jd_sval *)calloc(1, sizeof(jd_sval));
    mwSize n;

    if (!s) {
        mexErrMsgIdAndTxt("jdai:error", "jdai: out of memory");
    }

    if (mxIsChar(v)) {
        const mwSize rows = mxGetM(v);
        const mwSize md = mxGetNumberOfDimensions(v);
        const mxChar *c = mxGetChars(v);
        int64_t nn;

        n = mxGetNumberOfElements(v);
        s->kind = JDV_CHAR;
        s->cls = JD_CL_CHAR;
        s->ndims = (int64_t)md;
        s->dims = mx_dims(v, &nn);
        s->numel = (int64_t)n;

        if (md >= 2 && rows > 1 && n > 0) {
            /* a char matrix: one string per row (the gateway's text) */
            const int64_t cols = (int64_t)n / (int64_t)rows;
            jd_sval **items = (jd_sval **)calloc((size_t)rows, sizeof(jd_sval *));
            int64_t r;

            s->count = (int64_t)rows;
            s->items = items;
            for (r = 0; r < (int64_t)rows; ++r) {
                jd_sval *row = (jd_sval *)calloc(1, sizeof(jd_sval));
                uint8_t *b;
                int64_t *rd, len;

                row->kind = JDV_CHAR;
                row->cls = JD_CL_CHAR;
                row->ndims = 1;
                rd = (int64_t *)malloc(sizeof(int64_t));
                rd[0] = cols;
                row->dims = rd;
                row->numel = cols;
                len = utf8_of_chars(c, r, cols, (int64_t)rows, &b);
                row->data = b;
                row->nbytes = len;
                items[r] = row;
            }
        } else {
            uint8_t *b;
            int64_t len = utf8_of_chars(c, 0, (int64_t)n, 1, &b);
            s->data = b;
            s->nbytes = len;
        }
        return s;
    }

    if (mxIsCell(v)) {
        jd_sval **items;
        int64_t nd;
        mwSize k;

        n = mxGetNumberOfElements(v);
        s->kind = JDV_CELL;
        s->ndims = (int64_t)mxGetNumberOfDimensions(v);
        s->dims = mx_dims(v, &nd);
        s->numel = (int64_t)n;
        s->count = (int64_t)n;
        items = (jd_sval **)calloc((size_t)n, sizeof(jd_sval *));
        s->items = items;
        for (k = 0; k < n; ++k) {
            items[k] = save_sval(mxGetCell(v, (mwIndex)k), unpackhex);
        }
        return s;
    }

    if (mxIsStruct(v)) {
        const int nf = mxGetNumberOfFields(v);
        jd_sval **elems;
        int64_t nd;
        int f, e;

        n = mxGetNumberOfElements(v);
        s->kind = JDV_STRUCT;
        s->ndims = (int64_t)mxGetNumberOfDimensions(v);
        s->dims = mx_dims(v, &nd);
        s->numel = (int64_t)n;
        s->count = (int64_t)n;
        s->nfields = (int64_t)nf;
        {
            jd_sfield *fields = (jd_sfield *)calloc((size_t)(nf > 0 ? nf : 1), sizeof(jd_sfield));
            for (f = 0; f < nf; ++f) {
                fill_sfield(&fields[f], v, f);
            }
            s->fields = fields;
        }
        elems = (jd_sval **)calloc((size_t)((mwSize)nf * n + 1), sizeof(jd_sval *));
        s->elems = elems;
        for (f = 0; f < nf; ++f) {
            for (e = 0; e < (int)n; ++e) {
                const mxArray *x = mxGetFieldByNumber(v, (mwIndex)e, f);
                /* element e (column-major) field f is elems[f * count + e] */
                elems[(size_t)f * (size_t)n + (size_t)e] =
                    x ? save_sval(x, unpackhex) : NULL;
            }
        }
        return s;
    }

    if (mxIsSparse(v)) {
        const mwSize m = mxGetM(v), nc = mxGetN(v);
        const mwIndex *ir = mxGetIr(v);
        const mwIndex *jc = mxGetJc(v);
        const mwIndex nnz = nc > 0 ? jc[nc] : 0;
        int64_t *ir64, *jc64;
        mwSize k;

        s->kind = JDV_SPARSE;
        s->cls = jd_class_of(v);
        s->complex = mxIsComplex(v) ? 1 : 0;
        s->ndims = 2;
        {
            int64_t *sd = (int64_t *)malloc(2 * sizeof(int64_t));
            sd[0] = (int64_t)m;
            sd[1] = (int64_t)nc;
            s->dims = sd;
        }
        s->numel = (int64_t)(m * nc);
        ir64 = (int64_t *)malloc(sizeof(int64_t) * (size_t)(nnz + 1));
        jc64 = (int64_t *)malloc(sizeof(int64_t) * (size_t)(nc + 1));
        for (k = 0; k <= (mwSize)nnz; ++k) {
            ir64[k] = (int64_t)ir[k];
        }
        for (k = 0; k <= nc; ++k) {
            jc64[k] = (int64_t)jc[k];
        }
        s->ir = ir64;
        s->jc = jc64;

        if (mxIsLogical(v)) {
            const mxLogical *l = mxGetLogicals(v);
            uint8_t *b = (uint8_t *)malloc((size_t)nnz + 1);
            for (k = 0; k < (mwSize)nnz; ++k) {
                b[k] = l[k] ? 1 : 0;
            }
            s->data = b;
            s->nbytes = (int64_t)nnz;
        } else if (s->complex) {
            /* Octave keeps a complex sparse array's data interleaved until
             * mxGetPi is called; reading the imaginary plane first leaves
             * mxGetPr pointing at the converted real plane (MATLAB has the
             * separate planes either way, so the order is free there) */
            const double *pi = mxGetPi(v);
            double *b = (double *)malloc(sizeof(double) * ((size_t)nnz + 1));
            for (k = 0; k < (mwSize)nnz; ++k) {
                b[k] = pi ? pi[k] : 0.0;
            }
            s->imag = (const uint8_t *)b;

            const double *pr = mxGetPr(v);
            b = (double *)malloc(sizeof(double) * ((size_t)nnz + 1));
            for (k = 0; k < (mwSize)nnz; ++k) {
                b[k] = pr[k];
            }
            s->data = (const uint8_t *)b;
            s->nbytes = (int64_t)nnz * (int64_t)sizeof(double);
        } else {
            const double *pr = mxGetPr(v);
            double *b = (double *)malloc(sizeof(double) * ((size_t)nnz + 1));
            for (k = 0; k < (mwSize)nnz; ++k) {
                b[k] = pr[k];
            }
            s->data = (const uint8_t *)b;
            s->nbytes = (int64_t)nnz * (int64_t)sizeof(double);
        }
        return s;
    }

    if (mxIsNumeric(v) || mxIsLogical(v)) {
        const mwSize es = mxGetElementSize(v);

        s->kind = JDV_NUMERIC;
        s->cls = jd_class_of(v);
        s->complex = mxIsComplex(v) ? 1 : 0;
        s->ndims = (int64_t)mxGetNumberOfDimensions(v);
        s->dims = mx_dims(v, &n);
        s->numel = (int64_t)mxGetNumberOfElements(v);
        s->data = (const uint8_t *)mxGetData(v);
        s->nbytes = s->numel * (int64_t)es;
        if (s->complex) {
            s->imag = (const uint8_t *)mxGetImagData(v);
        }
        return s;
    }

    {
        /* a class savebj refuses: the gateway's any() raises it */
        char name[64];
        snprintf(name, sizeof(name), "%s", mxGetClassName(v));
        free((void *)s->dims);
        free(s);
        raise_unsupported( "values of class %s", name);
    }

    return s; /* not reached */
}

/* Free a jd_sval tree (and the buffers inside it). */
static void save_sval_free(jd_sval *s)
{
    int64_t k;

    if (!s) {
        return;
    }

    if (s->kind == JDV_CELL) {
        for (k = 0; k < s->count; ++k) {
            save_sval_free((jd_sval *)s->items[k]);
        }
        free((void *)s->items);
    } else if (s->kind == JDV_CHAR && s->count > 0) {
        for (k = 0; k < s->count; ++k) {
            save_sval_free((jd_sval *)s->items[k]);
        }
        free((void *)s->items);
    } else if (s->kind == JDV_STRUCT) {
        int64_t f;
        for (f = 0; f < s->nfields; ++f) {
            free((void *)s->fields[f].name);
            free((void *)s->fields[f].dname);
        }
        free((void *)s->fields);
        for (k = 0; k < s->count * s->nfields; ++k) {
            save_sval_free((jd_sval *)s->elems[k]);
        }
        free((void *)s->elems);
    }

    free((void *)s->dims);
    /* the data/imag/ir/jc buffers: the numeric ones point into the mxArray (not
     * ours); the char, sparse and re-encoded ones were malloc'd */
    if (s->kind == JDV_CHAR) {
        free((void *)s->data);
    } else if (s->kind == JDV_SPARSE) {
        free((void *)s->ir);
        free((void *)s->jc);
        free((void *)s->data);
        free((void *)s->imag);
    }
    free(s);
}

/* The opt struct's string for `name` when the option is present and char (an
 * empty string is a value of its own — Compression '' means no compression),
 * malloc'd with mxArrayToString; NULL when absent or not char. */
static char *opt_str(const mxArray *opt, const char *name)
{
    const mxArray *v = opt_get(opt, name);

    if (v && mxIsChar(v)) {
        return mxArrayToString(v);
    }
    return NULL;
}

/* Fill the save options from the opt struct (the gateway's Saver constructor
 * reads them; the refusals are raised by the Rust side). */
static void fill_sopt(jd_sopt *o, const mxArray *opt)
{
    const mxArray *c;

    memset(o, 0, sizeof(*o));
    c = opt_get(opt, "Compression");
    o->compression_list = (c && !mxIsChar(c)) ? 1 : 0;
    o->compression = opt_str(opt, "Compression");
    o->compress_array_size = opt_num(opt, "CompressArraySize", 300);
    o->compress_string_size = opt_num(opt, "CompressStringSize", mxGetInf());
    o->singlet_cell = (int)opt_num(opt, "SingletCell", 1) != 0;
    o->singlet_array = (int)opt_num(opt, "SingletArray", 0) != 0;
    o->array_to_struct = (int)opt_num(opt, "ArrayToStruct", 0) != 0;
    o->keep_type = (int)opt_num(opt, "KeepType", 0) != 0;
    o->unpack_hex = (int)opt_num(opt, "UnpackHex", 1) != 0;
    o->format_version = opt_num(opt, "FormatVersion", 4);
    o->soa_format = opt_str(opt, "SoAFormat");
    o->soa_threshold = opt_num(opt, "SoAThreshold",
                               opt_num(opt, "SoAStringThreshold", 0.5));
    o->nest_array = (int)opt_num(opt, "NestArray", 0) != 0;
    o->debug = (int)opt_num(opt, "Debug", 0) != 0;
    o->message_pack = (int)opt_num(opt, "MessagePack", 0) != 0;
    o->ubjson = (int)opt_num(opt, "UBJSON", 0) != 0;
    o->jsonp = opt_str(opt, "JSONP");
    o->append = (int)opt_num(opt, "Append", 0) != 0;
    o->endian = opt_str(opt, "Endian");
    o->has_file_endian = opt_get(opt, "FileEndian") ? 1 : 0;
    o->has_encoding = opt_get(opt, "Encoding") ? 1 : 0;
}

/* jdai.savebj(rootname, obj, opt): the gateway's save_binary. The bytes come
 * back as a char array of the BJData (byte_chars), or the file the FileName
 * option names is written and the bytes are still returned when asked for. */
static void do_save(int nlhs, mxArray *plhs[], const mxArray *rootin,
                    const mxArray *obj, const mxArray *opt)
{
    char *rn = (mxIsChar(rootin) && rootin) ? mxArrayToString(rootin) : NULL;
    jd_sopt sopt;
    jd_sval *tree;
    uint8_t *out = NULL;
    int64_t out_len = 0;
    char err_id[JDAI_ERR_ID_LEN], err_msg[JDAI_ERR_MSG_LEN];
    int st;

    err_id[0] = err_msg[0] = '\0';
    fill_sopt(&sopt, opt);
    tree = save_sval(obj, sopt.unpack_hex);

    st = jdai_mex_save(tree, rn, &sopt,
                       (int)opt_num(opt, "ForceRootName", 0) != 0, is_octave(),
                       &out, &out_len,
                       err_id, (int)sizeof(err_id), err_msg, (int)sizeof(err_msg));

    save_sval_free(tree);
    /* the option strings came from mxArrayToString (mxFree memory) */
    if (sopt.compression) {
        mxFree((void *)sopt.compression);
    }
    if (sopt.soa_format) {
        mxFree((void *)sopt.soa_format);
    }
    if (sopt.jsonp) {
        mxFree((void *)sopt.jsonp);
    }
    if (sopt.endian) {
        mxFree((void *)sopt.endian);
    }
    if (rn) {
        mxFree(rn);
    }

    if (st != 0) {
        raise_error(err_id, err_msg);
    }

    {
        const mxArray *fn = opt_get(opt, "FileName");
        int wrote = 0;

        if (fn && mxIsChar(fn) && mxGetNumberOfElements(fn) > 0) {
            char *path = mxArrayToString(fn);
            FILE *f = fopen(path, "wb");
            if (f) {
                if (out_len > 0) {
                    fwrite(out, 1, (size_t)out_len, f);
                }
                fclose(f);
                wrote = 1;
            }
            mxFree(path);
        }

        if (nlhs > 0 || !wrote) {
            /* byte_chars: one byte per char element */
            const mwSize dims[2] = {1, (mwSize)out_len};
            mxArray *a = mxCreateCharArray(2, dims);
            mxChar *c = mxGetChars(a);
            int64_t k;

            for (k = 0; k < out_len; ++k) {
                c[k] = (mxChar)(unsigned char)out[k];
            }
            plhs[0] = a;
        }
    }

    jdai_mex_free(out, out_len);
}

/* Fill the savejson options from the opt struct (the gateway's JsonSaver
 * constructor reads them; the refusals are raised by the Rust side). */
static void fill_jsopt(jd_jsopt *o, const mxArray *opt)
{
    const mxArray *c = opt_get(opt, "Compression");
    const mxArray *e = opt_get(opt, "Encoding");

    memset(o, 0, sizeof(*o));
    o->compression_list = (c && !mxIsChar(c)) ? 1 : 0;
    o->compression = opt_str(opt, "Compression");
    o->compress_array_size = opt_num(opt, "CompressArraySize", 300);
    o->compress_string_size = opt_num(opt, "CompressStringSize", mxGetInf());
    o->compact = (int)opt_num(opt, "Compact", 0) == 1;
    o->singlet_cell = (int)opt_num(opt, "SingletCell", 1) != 0;
    o->singlet_array = (int)opt_num(opt, "SingletArray", 0) == 1;
    o->format_version = opt_num(opt, "FormatVersion", 3);
    o->int_format = opt_str(opt, "IntFormat");
    o->float_format = opt_str(opt, "FloatFormat");
    o->unpack_hex = (int)opt_num(opt, "UnpackHex", 1) != 0;
    o->array_to_struct = (int)opt_num(opt, "ArrayToStruct", 0) != 0;
    o->parselogical = (int)opt_num(opt, "ParseLogical", 0) == 1;
    o->arrayindent = (int)opt_num(opt, "ArrayIndent", 1) == 1;
    o->emptynull = (int)opt_num(opt, "EmptyArrayAsNull", 0) != 0;
    o->inf = opt_str(opt, "Inf");
    o->nan = opt_str(opt, "NaN");
    o->jsonp = opt_str(opt, "JSONP");
    o->nest_array = (int)opt_num(opt, "NestArray", 0) != 0;
    o->builtin_json = (int)opt_num(opt, "BuiltinJSON", 0) != 0;
    o->preencode = (int)opt_num(opt, "PreEncode", 1) != 0;
    o->usearrayshape = (int)opt_num(opt, "UseArrayShape", 0) != 0;
    o->annotatearray = (int)opt_num(opt, "AnnotateArray", 0) != 0;
    o->usearrayzipsize = (int)opt_num(opt, "UseArrayZipSize", 0) != 0;
    o->base64 = opt_get(opt, "Base64") ? 1 : 0;
    o->has_prefix = opt_get(opt, "Prefix") ? 1 : 0;
    o->arraychunks = opt_get(opt, "ArrayChunks") ? 1 : 0;
    o->has_whitespaces = opt_get(opt, "whitespaces_") ? 1 : 0;
    o->utf8 = (int)opt_num(opt, "UTF8", 1) != 0;
    o->has_encoding = (e && mxIsChar(e) && mxGetNumberOfElements(e) > 0) ? 1 : 0;
}

/* jdai.savejson(rootname, obj, opt): the gateway's save_json. The text comes
 * back as a char array, or the file the FileName option names is written and the
 * text is still returned when asked for. */
static void do_save_json(int nlhs, mxArray *plhs[], const mxArray *rootin,
                         const mxArray *obj, const mxArray *opt)
{
    char *rn = (mxIsChar(rootin) && rootin) ? mxArrayToString(rootin) : NULL;
    jd_jsopt jsopt;
    jd_sval *tree;
    uint8_t *out = NULL;
    int64_t out_len = 0;
    char err_id[JDAI_ERR_ID_LEN], err_msg[JDAI_ERR_MSG_LEN];
    int st;

    err_id[0] = err_msg[0] = '\0';
    fill_jsopt(&jsopt, opt);
    tree = save_sval(obj, jsopt.unpack_hex);

    st = jdai_mex_save_json(tree, rn, &jsopt,
                            (int)opt_num(opt, "ForceRootName", 0) != 0, is_octave(),
                            &out, &out_len,
                            err_id, (int)sizeof(err_id), err_msg, (int)sizeof(err_msg));

    save_sval_free(tree);

    /* the option strings came from mxArrayToString (mxFree memory) */
    if (jsopt.compression) {
        mxFree((void *)jsopt.compression);
    }
    if (jsopt.int_format) {
        mxFree((void *)jsopt.int_format);
    }
    if (jsopt.float_format) {
        mxFree((void *)jsopt.float_format);
    }
    if (jsopt.inf) {
        mxFree((void *)jsopt.inf);
    }
    if (jsopt.nan) {
        mxFree((void *)jsopt.nan);
    }
    if (jsopt.jsonp) {
        mxFree((void *)jsopt.jsonp);
    }
    if (rn) {
        mxFree(rn);
    }

    if (st != 0) {
        raise_error(err_id, err_msg);
    }

    {
        const mxArray *fn = opt_get(opt, "FileName");
        int wrote = 0;

        if (fn && mxIsChar(fn) && mxGetNumberOfElements(fn) > 0) {
            char *path = mxArrayToString(fn);
            FILE *f = fopen(path, "wb");
            if (f) {
                if (out_len > 0) {
                    fwrite(out, 1, (size_t)out_len, f);
                }
                fclose(f);
                wrote = 1;
            }
            mxFree(path);
        }

        if (nlhs > 0 || !wrote) {
            plhs[0] = text_mx(out, out_len);
        }
    }

    jdai_mex_free(out, out_len);
}

/* ----------------------------------------------------------------------
 * saveyaml
 * ---------------------------------------------------------------------- */

/* Fill the saveyaml options from the opt struct (the gateway's YamlSaver
 * constructor reads them; the refusals are raised by the Rust side). */
static void fill_ysopt(jd_ysopt *o, const mxArray *opt)
{
    memset(o, 0, sizeof(*o));
    o->indent = (int)opt_num(opt, "Indent", 2);
    o->float_format = opt_str(opt, "FloatFormat");
    o->int_format = opt_str(opt, "IntFormat");
    o->parselogical = (int)opt_num(opt, "ParseLogical", 1) != 0;
    o->unpackhex = (int)opt_num(opt, "UnpackHex", 1) != 0;
    o->emptyasnull = (int)opt_num(opt, "EmptyArrayAsNull", 0) != 0;
    o->multidocument = (int)opt_num(opt, "MultiDocument", 0) != 0;
}

/* Whether jdataencode would change v (the gateway's needs_encode): a cell or a
 * struct when any of its values would; a char never; a number or a logical when
 * complex, sparse or N-D; anything else (objects, maps, handles) always. */
static int needs_encode_mx(const mxArray *v)
{
    int k;

    if (mxIsCell(v)) {
        for (k = 0; k < (int)mxGetNumberOfElements(v); ++k) {
            const mxArray *e = mxGetCell(v, (mwIndex)k);
            if (e && needs_encode_mx(e)) {
                return 1;
            }
        }
        return 0;
    }

    if (mxIsStruct(v)) {
        const int nf = mxGetNumberOfFields(v);
        for (k = 0; k < (int)mxGetNumberOfElements(v); ++k) {
            int f;
            for (f = 0; f < nf; ++f) {
                const mxArray *e = mxGetFieldByNumber(v, (mwIndex)k, f);
                if (e && needs_encode_mx(e)) {
                    return 1;
                }
            }
        }
        return 0;
    }

    if (mxIsChar(v)) {
        return 0;
    }

    if (mxIsNumeric(v) || mxIsLogical(v)) {
        return mxIsComplex(v) || mxIsSparse(v) ||
               (mxGetNumberOfDimensions(v) > 2 && !mxIsEmpty(v));
    }

    return 1;
}

/* jdai.saveyaml(rootname, obj, opt): the gateway's save_yaml — jdataencode when
 * the options ask for encoding or a value needs it, then saveyaml.m's writer. */
static void do_save_yaml(int nlhs, mxArray *plhs[], const mxArray *rootin,
                         const mxArray *obj, const mxArray *opt)
{
    char *rn = (mxIsChar(rootin) && rootin) ? mxArrayToString(rootin) : NULL;
    jd_ysopt ysopt;
    jd_sval *tree;
    uint8_t *out = NULL;
    int64_t out_len = 0;
    char err_id[JDAI_ERR_ID_LEN], err_msg[JDAI_ERR_MSG_LEN];
    mxArray *enc = NULL;
    int st;
    int optenc;
    char *cs;

    err_id[0] = err_msg[0] = '\0';

    /* the gateway's save_yaml: the options it refuses leave it to saveyaml.m */
    if (opt_get(opt, "Encoding")) {
        raise_unsupported("these options");
    }

    if ((!rn || rn[0] == '\0') && opt_num(opt, "ForceRootName", 0) != 0) {
        raise_unsupported("ForceRootName without a root name");
    }

    /* jdataencode returns the value as it is unless options ask for encoding or
     * a value needs it (the gateway's optenc) */
    cs = opt_str(opt, "Compression");
    optenc = (cs && cs[0] != '\0') || opt_num(opt, "NestArray", 0) != 0 ||
             opt_num(opt, "AnnotateArray", 0) != 0 || opt_num(opt, "UseArrayShape", 0) != 0 ||
             opt_num(opt, "FormatVersion", 2) >= 4 || opt_get(opt, "ArrayChunks") != NULL;
    if (cs) {
        mxFree(cs);
    }

    if (opt_num(opt, "PreEncode", 1) != 0 && (optenc || needs_encode_mx(obj))) {
        mxArray *args[6];
        int nargs = 0;
        int err;

        args[nargs++] = (mxArray *)obj;
        args[nargs++] = mxCreateString("Base64");
        args[nargs++] = mxCreateDoubleScalar(1);
        args[nargs++] = mxCreateString("UseArrayZipSize");
        args[nargs++] = mxCreateDoubleScalar(0);
        if (opt) {
            args[nargs++] = (mxArray *)opt;
        }

        err = mexCallMATLAB(1, &enc, nargs, args, "jdataencode");
        mxDestroyArray(args[1]);
        mxDestroyArray(args[2]);
        mxDestroyArray(args[3]);
        mxDestroyArray(args[4]);

        if (err != 0 || !enc) {
            raise_unsupported("values jdataencode refuses");
        }
    }

    fill_ysopt(&ysopt, opt);
    tree = save_sval(enc ? enc : obj, ysopt.unpackhex);

    st = jdai_mex_save_yaml(tree, rn, &ysopt, &out, &out_len,
                            err_id, (int)sizeof(err_id), err_msg, (int)sizeof(err_msg));

    save_sval_free(tree);
    if (enc) {
        mxDestroyArray(enc);
    }
    /* the option strings came from mxArrayToString (mxFree memory) */
    if (ysopt.float_format) {
        mxFree((void *)ysopt.float_format);
    }
    if (ysopt.int_format) {
        mxFree((void *)ysopt.int_format);
    }
    if (rn) {
        mxFree(rn);
    }

    if (st != 0) {
        raise_error(err_id, err_msg);
    }

    {
        const mxArray *fn = opt_get(opt, "FileName");
        int wrote = 0;

        if (fn && mxIsChar(fn) && mxGetNumberOfElements(fn) > 0) {
            char *path = mxArrayToString(fn);
            FILE *f;
            int64_t k;

#ifdef _WIN32
            /* fopen(..., 'wt'): text mode, CR LF line ends (the gateway's) */
            uint8_t *t = (uint8_t *)mxMalloc((size_t)(out_len + out_len / 16 + 1));
            int64_t m = 0;
            for (k = 0; k < out_len; ++k) {
                if (out[k] == '\n') {
                    t[m++] = '\r';
                }
                t[m++] = out[k];
            }
            f = fopen(path, "wb");
            if (f) {
                fwrite(t, 1, (size_t)m, f);
                fclose(f);
                wrote = 1;
            }
            mxFree(t);
#else
            f = fopen(path, "wb");
            if (f) {
                if (out_len > 0) {
                    fwrite(out, 1, (size_t)out_len, f);
                }
                fclose(f);
                wrote = 1;
            }
#endif
            mxFree(path);
        }

        if (nlhs > 0 || !wrote) {
            if (out_len == 0) {
                /* no text: 0 x 0, as saveyaml.m's strjoin of no lines gives it */
                const mwSize dims[2] = {0, 0};
                plhs[0] = mxCreateCharArray(2, dims);
            } else {
                plhs[0] = text_mx(out, out_len);
            }
        }
    }

    jdai_mex_free(out, out_len);
}

/* ----------------------------------------------------------------------
 * savemsgpack
 * ---------------------------------------------------------------------- */

/* Fill the savemsgpack options from the opt struct (the gateway's MsgpackSaver
 * constructor reads them; the refusals are raised by the Rust side). */
static void fill_msopt(jd_msopt *o, const mxArray *opt)
{
    const mxArray *c;

    memset(o, 0, sizeof(*o));
    o->packed = (int)opt_num(opt, "PackedArray", 0) == 1;
    o->keeptype = (int)opt_num(opt, "KeepType", 0) == 1;
    o->unpackhex = (int)opt_num(opt, "UnpackHex", 1) != 0;
    o->preencode = (int)opt_num(opt, "PreEncode", 1) == 1;
    c = opt_get(opt, "Compression");
    o->compression_list = (c && !mxIsChar(c)) ? 1 : 0;
    o->compression = opt_str(opt, "Compression");
    o->compress_array_size = opt_num(opt, "CompressArraySize", 300);
}

/* The gateway's save_msgpack refusals off the whole option struct (UseArrayShape
 * and friends leave it to the .m code). */
static int ms_refused_opts(const mxArray *opt, const char *zip)
{
    return opt_num(opt, "UseArrayShape", 0) != 0 || opt_num(opt, "ArrayToStruct", 0) != 0 ||
           opt_num(opt, "AnnotateArray", 0) != 0 || opt_num(opt, "NestArray", 0) != 0 ||
           opt_get(opt, "ArrayChunks") != NULL || opt_num(opt, "FormatVersion", 4) < 4 ||
           (zip && strncmp(zip, "blosc2", 6) == 0);
}

static double f64_at_sval(const uint8_t *p, int64_t at);

/* The tree a jd_sval holds back as an mxArray (the savemsgpack callbacks give the
 * value to jdataencode and the encoder as MATLAB values, as the gateway passes
 * them). Only the numeric, logical and sparse forms the writer reaches out for
 * come through; the char, cell and struct forms are written in Rust. */
static mxArray *mxarray_of_sval(const jd_sval *s)
{
    mxArray *r = NULL;
    int64_t k, n;
    int64_t dims[64];
    int md, i;

    if (!s) {
        return NULL;
    }

    n = s->numel;
    md = (int)s->ndims;
    if (md > 64) {
        md = 64;
    }
    for (i = 0; i < md; ++i) {
        dims[i] = s->dims[i];
    }

    if (s->kind == JDV_SPARSE) {
        int64_t rows = s->dims ? s->dims[0] : 0;
        int64_t cols = s->dims && s->ndims > 1 ? s->dims[1] : 0;
        int64_t nnz = (s->jc && cols >= 0) ? s->jc[cols] : 0;

        r = s->cls == JD_CL_LOGICAL
                ? mxCreateSparseLogicalMatrix((mwSize)rows, (mwSize)cols, (mwSize)(nnz > 0 ? nnz : 1))
                : mxCreateSparse((mwSize)rows, (mwSize)cols, (mwSize)(nnz > 0 ? nnz : 1),
                                 s->complex ? mxCOMPLEX : mxREAL);
        if (r) {
            mwIndex *oir = mxGetIr(r);
            mwIndex *ojc = mxGetJc(r);

            for (k = 0; k < nnz; ++k) {
                oir[k] = (mwIndex)s->ir[k];
            }
            for (k = 0; k <= cols; ++k) {
                ojc[k] = (mwIndex)s->jc[k];
            }
            if (s->cls == JD_CL_LOGICAL) {
                mxLogical *l = mxGetLogicals(r);
                for (k = 0; k < nnz; ++k) {
                    l[k] = ((const uint8_t *)s->data)[k] ? 1 : 0;
                }
            } else {
                double *pr = mxGetPr(r);
                for (k = 0; k < nnz; ++k) {
                    pr[k] = f64_at_sval(s->data, k * 8);
                }
                if (s->complex) {
                    double *pi = mxGetPi(r);
                    for (k = 0; k < nnz; ++k) {
                        pi[k] = f64_at_sval(s->imag, k * 8);
                    }
                }
            }
        }
        return r;
    }

    /* JDV_NUMERIC: real, complex or logical */
    if (s->cls == JD_CL_LOGICAL) {
        r = mxCreateLogicalArray(md, (mwSize *)dims);
        if (r) {
            mxLogical *l = mxGetLogicals(r);
            for (k = 0; k < n; ++k) {
                l[k] = ((const uint8_t *)s->data)[k] ? 1 : 0;
            }
        }
        return r;
    }

    r = mxCreateNumericArray(md, (mwSize *)dims, class_id(s->cls),
                             s->complex ? mxCOMPLEX : mxREAL);
    if (r) {
        const int64_t es = s->nbytes / (n > 0 ? n : 1);
        int64_t want = n * es;

        if (s->complex) {
            /* the two planes, as mat_ndarray fills them */
            if (want > 0) {
                memcpy(mxGetData(r), s->data, (size_t)want);
                memcpy(mxGetImagData(r), s->imag, (size_t)want);
            }
        } else if (want > 0) {
            memcpy(mxGetData(r), s->data, (size_t)want);
        }
    }
    return r;
}

static double f64_at_sval(const uint8_t *p, int64_t at)
{
    double d;
    memcpy(&d, p + at, sizeof(d));
    return d;
}

/* What the savemsgpack callbacks reach: the option struct (for jdataencode's), the
 * compression in effect, and the option struct with the compression in it (built
 * on the first encoded value, as the gateway's jdopt_ is). */
struct ms_ctx {
    const mxArray *opt;
    const char *zip;
    double zipsize;
    mxArray *jdopt;
    mxArray **kept; /* the encoded values: their trees point at their data, so
                     * they stay alive until the Rust call is done with them */
    int nkept;
    int kept_cap;
};

/* mexCallMATLAB for the callbacks the Rust code makes: an error in the called
 * function comes back as a nonzero return instead of being raised. Raised, it
 * would unwind through the Rust frames below the callback (a C++ exception in
 * Octave 7 and later and in MATLAB), and Rust aborts the process on a foreign
 * exception; a missing zstdencode (no ZMat) took Octave down that way. */
static int call_trapped(int nout, mxArray **out, int nin, mxArray **in, const char *fn)
{
    mxArray *ex = mexCallMATLABWithTrap(nout, out, nin, in, fn);

    if (ex) {
        mxDestroyArray(ex);
        *out = NULL;
        return 1;
    }
    return 0;
}

/* jdataencode of a value MessagePack has no form for (the gateway's encoded): the
 * options with the compression in effect, Base64 0 and UseArrayZipSize 0. */
static int do_jdataencode_cb(void *ctx, const jd_sval *v, jd_sval **out)
{
    struct ms_ctx *mc = (struct ms_ctx *)ctx;
    mxArray *args[6];
    int nargs = 0;
    mxArray *y = NULL;
    int err;
    jd_sval *tree;

    if (!mc->jdopt) {
        mxArray *o = mc->opt ? mxDuplicateArray(mc->opt) : mxCreateStructMatrix(1, 1, 0, NULL);
        int f = mxGetNumberOfFields(o);

        while (--f >= 0) {
            const char *fn = mxGetFieldNameByNumber(o, f);
            char *low = dup_cstr(fn ? fn : "");
            for (char *q = low; *q; ++q) {
                *q = (char)tolower((unsigned char)*q);
            }
            if (strcmp(low, "compression") == 0 || strcmp(low, "compressarraysize") == 0) {
                mxRemoveField(o, f);
            }
            free(low); /* dup_cstr's malloc: MATLAB's mxFree of it aborts in free() */
        }

        mxSetFieldByNumber(o, 0, mxAddField(o, "Compression"), mxCreateString(mc->zip));
        mxSetFieldByNumber(o, 0, mxAddField(o, "CompressArraySize"),
                           mxCreateDoubleScalar(mc->zipsize));
        mc->jdopt = o;
    }

    args[nargs++] = mxarray_of_sval(v);
    args[nargs++] = mxCreateString("Base64");
    args[nargs++] = mxCreateDoubleScalar(0);
    args[nargs++] = mxCreateString("UseArrayZipSize");
    args[nargs++] = mxCreateDoubleScalar(0);
    args[nargs++] = mc->jdopt;

    err = call_trapped(1, &y, nargs, args, "jdataencode");
    mxDestroyArray(args[0]);
    mxDestroyArray(args[1]);
    mxDestroyArray(args[2]);
    mxDestroyArray(args[3]);
    mxDestroyArray(args[4]);

    if (err != 0 || !y) {
        return 1; /* the gateway's unsupported("values jdataencode refuses") */
    }

    tree = save_sval(y, 1);
    /* the tree's numeric data points at the mxArray's: keep the mxArray alive
     * until the Rust call is done with the tree (do_save_msgpack frees them) */
    if (mc->nkept == mc->kept_cap) {
        mc->kept_cap = mc->kept_cap ? mc->kept_cap * 2 : 8;
        mc->kept = (mxArray **)mxRealloc(mc->kept, (size_t)mc->kept_cap * sizeof(mxArray *));
    }
    mc->kept[mc->nkept++] = y;
    *out = tree;
    return 0;
}

/* The compressor: the array's raw row-major bytes through jsonlab's encoder (the
 * method names it, 'zlib' for zlibencode); labelac and slabelac are compressed by
 * jdai's codecs on the Rust side and never come here. The bytes' length is the
 * value's numel times the element size. */
static int do_compress_cb(void *ctx, const char *method, const jd_sval *v,
                          const uint8_t *raw, int es, const int64_t *dims, int ndims,
                          uint8_t **out, int *out_len)
{
    mxArray *z = NULL;
    mxArray *raw_mx;
    char *fname;
    int64_t len, zn, k;
    int err;

    (void)ctx;
    (void)dims;
    (void)ndims;

    len = (v ? v->numel : 0) * (int64_t)es;

    /* the raw bytes as a uint8 row, as the gateway's zipped() builds it */
    raw_mx = mxCreateNumericMatrix(1, (mwSize)len, mxUINT8_CLASS, mxREAL);
    if (!raw_mx) {
        return 1;
    }
    if (len > 0) {
        memcpy(mxGetData(raw_mx), raw, (size_t)len);
    }

    fname = (char *)mxCalloc((size_t)strlen(method) + 8, 1);
    sprintf(fname, "%sencode", method);

    err = call_trapped(1, &z, 1, &raw_mx, fname);
    mxFree(fname);
    mxDestroyArray(raw_mx);

    if (err != 0 || !z) {
        return 1;
    }

    zn = (int64_t)mxGetNumberOfElements(z);
    *out_len = (int)zn;
    *out = (uint8_t *)mxMalloc((size_t)(zn > 0 ? zn : 1));

    if (mxIsUint8(z) || mxIsInt8(z)) {
        memcpy(*out, mxGetData(z), (size_t)zn);
    } else {
        const double *pr = mxGetPr(z);
        for (k = 0; k < zn; ++k) {
            (*out)[k] = (uint8_t)(int64_t)pr[k];
        }
    }

    mxDestroyArray(z);
    return 0;
}

/* jdai.savemsgpack(rootname, obj, opt): the gateway's
 * save_msgpack — the MsgpackSaver over the tree, jdataencode and the compressor
 * through the callbacks above. */
static void do_save_msgpack(int nlhs, mxArray *plhs[], const mxArray *rootin,
                            const mxArray *obj, const mxArray *opt)
{
    char *rn = (mxIsChar(rootin) && rootin) ? mxArrayToString(rootin) : NULL;
    jd_msopt msopt;
    jd_sval *tree;
    uint8_t *out = NULL;
    int64_t out_len = 0;
    char err_id[JDAI_ERR_ID_LEN], err_msg[JDAI_ERR_MSG_LEN];
    struct ms_ctx mc;
    const char *rootp = rn;
    int st;

    err_id[0] = err_msg[0] = '\0';
    fill_msopt(&msopt, opt);

    if (msopt.compression_list) {
        raise_unsupported("several codecs (a Compression list)");
    }

    if (ms_refused_opts(opt, msopt.compression)) {
        raise_unsupported("these options");
    }

    /* the gateway's save_msgpack: ForceRootName names a struct or cell "root" */
    if ((!rn || rn[0] == '\0') && opt_num(opt, "ForceRootName", 0) != 0 &&
            (mxIsStruct(obj) || mxIsCell(obj))) {
        rootp = "root";
    }

    mc.opt = opt;
    mc.zip = msopt.compression ? msopt.compression : "zlib";
    mc.zipsize = msopt.compress_array_size;
    mc.jdopt = NULL;
    mc.kept = NULL;
    mc.nkept = 0;
    mc.kept_cap = 0;

    tree = save_sval(obj, msopt.unpackhex);

    st = jdai_mex_save_msgpack(tree, rootp, &msopt,
                               do_jdataencode_cb, &mc,
                               do_compress_cb, NULL,
                               &out, &out_len,
                               err_id, (int)sizeof(err_id), err_msg, (int)sizeof(err_msg));

    save_sval_free(tree);
    for (int k = 0; k < mc.nkept; ++k) {
        mxDestroyArray(mc.kept[k]);
    }
    mxFree(mc.kept);
    if (mc.jdopt) {
        mxDestroyArray(mc.jdopt);
    }
    if (msopt.compression) {
        mxFree((void *)msopt.compression);
    }
    if (rn) {
        mxFree(rn);
    }

    if (st != 0) {
        raise_error(err_id, err_msg);
    }

    {
        const mxArray *fn = opt_get(opt, "FileName");
        int wrote = 0;

        if (fn && mxIsChar(fn) && mxGetNumberOfElements(fn) > 0) {
            char *path = mxArrayToString(fn);
            FILE *f = fopen(path, "wb");
            if (f) {
                if (out_len > 0) {
                    fwrite(out, 1, (size_t)out_len, f);
                }
                fclose(f);
                wrote = 1;
            }
            mxFree(path);
        }

        if (nlhs > 0 || !wrote) {
            /* byte_chars: one byte per char element */
            const mwSize dims[2] = {1, (mwSize)out_len};
            mxArray *a = mxCreateCharArray(2, dims);
            mxChar *c = mxGetChars(a);
            int64_t k;

            for (k = 0; k < out_len; ++k) {
                c[k] = (mxChar)(unsigned char)out[k];
            }
            plhs[0] = a;
        }
    }

    jdai_mex_free(out, out_len);
}

/* ----------------------------------------------------------------------
 * zip / unzip
 * ---------------------------------------------------------------------- */

/* the bytes of a real, full numeric, logical or char array, compressed or
 * decompressed with a zmat method (the gateway's zip/unzip, which jsonlab's
 * zlibencode/zlibdecode and gzipencode/gzipdecode reach before ZMat) */
static void do_zip(int nlhs, mxArray *plhs[], const mxArray *in,
                   const mxArray *method_in, const mxArray *level_in, int unzip)
{
    char err_id[JDAI_ERR_ID_LEN], err_msg[JDAI_ERR_MSG_LEN];
    uint8_t *out = NULL;
    int64_t out_len = 0;
    char *method;
    int64_t n;
    const uint8_t *p;
    int level = 0;
    int st;

    err_id[0] = err_msg[0] = '\0';

    if (mxIsComplex(in) || mxIsSparse(in) ||
            !(mxIsNumeric(in) || mxIsLogical(in) || mxIsChar(in))) {
        mexErrMsgIdAndTxt("jdai:usage",
                          "jdai.%s: input must be a real, full numeric, logical or char array",
                          unzip ? "unzip" : "zip");
    }

    method = mxArrayToString(method_in);
    n = (int64_t)mxGetNumberOfElements(in) * (int64_t)mxGetElementSize(in);
    p = (const uint8_t *)mxGetData(in);

    if (level_in) {
        level = (int)mxGetScalar(level_in);
    }

    st = jdai_mex_zip(p, n, method, level, unzip, &out, &out_len,
                      err_id, (int)sizeof(err_id), err_msg, (int)sizeof(err_msg));
    mxFree(method);

    if (st != 0) {
        raise_error(err_id, err_msg);
    }

    if (nlhs > 0) {
        mxArray *a = mxCreateNumericMatrix(1, (mwSize)out_len, mxUINT8_CLASS, mxREAL);

        if (a && out_len > 0) {
            memcpy(mxGetData(a), out, (size_t)out_len);
        }
        plhs[0] = a;
    }

    jdai_mex_free(out, out_len);
}

/* ---------------------------------------------------------------------- */

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    char err_id[JDAI_ERR_ID_LEN], err_msg[JDAI_ERR_MSG_LEN];
    char *cmd;
    int st;

    err_id[0] = err_msg[0] = '\0';
    jdai_mex_set_host(is_octave());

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

    if (strcmp(cmd, "loadmsgpack") == 0) {
        const mxArray *opt = nrhs > 2 ? prhs[2] : NULL;
        mxFree(cmd);
        if (nrhs < 2) {
            mexErrMsgIdAndTxt("jdai:usage", "jdai.loadmsgpack(input): no input");
        }
        do_load_msgpack(nlhs, plhs, prhs[1], opt);
        return;
    }

    if (strcmp(cmd, "loadyaml") == 0) {
        const mxArray *opt = nrhs > 2 ? prhs[2] : NULL;
        mxFree(cmd);
        if (nrhs < 2) {
            mexErrMsgIdAndTxt("jdai:usage", "jdai.loadyaml(input): no input");
        }
        do_load_yaml(nlhs, plhs, prhs[1], opt);
        return;
    }

    if (strcmp(cmd, "savebj") == 0) {
        /* jdai.savebj(rootname, obj, opt): the options are the fourth argument */
        const mxArray *opt = nrhs > 3 ? prhs[3] : NULL;
        mxFree(cmd);
        if (nrhs < 3) {
            mexErrMsgIdAndTxt("jdai:usage", "jdai.savebj(rootname, obj, opt)");
        }
        do_save(nlhs, plhs, prhs[1], prhs[2], opt);
        return;
    }

    if (strcmp(cmd, "savejson") == 0) {
        /* jdai.savejson(rootname, obj, opt): the options are the fourth argument */
        const mxArray *opt = nrhs > 3 ? prhs[3] : NULL;
        mxFree(cmd);
        if (nrhs < 3) {
            mexErrMsgIdAndTxt("jdai:usage", "jdai.savejson(rootname, obj, opt)");
        }
        do_save_json(nlhs, plhs, prhs[1], prhs[2], opt);
        return;
    }

    if (strcmp(cmd, "saveyaml") == 0) {
        /* jdai.saveyaml(rootname, obj, opt): the options are the fourth argument */
        const mxArray *opt = nrhs > 3 ? prhs[3] : NULL;
        mxFree(cmd);
        if (nrhs < 3) {
            mexErrMsgIdAndTxt("jdai:usage", "jdai.saveyaml(rootname, obj, opt)");
        }
        do_save_yaml(nlhs, plhs, prhs[1], prhs[2], opt);
        return;
    }

    if (strcmp(cmd, "savemsgpack") == 0) {
        /* jdai.savemsgpack(rootname, obj, opt): the options are the fourth argument */
        const mxArray *opt = nrhs > 3 ? prhs[3] : NULL;
        mxFree(cmd);
        if (nrhs < 3) {
            mexErrMsgIdAndTxt("jdai:usage", "jdai.savemsgpack(rootname, obj, opt)");
        }
        do_save_msgpack(nlhs, plhs, prhs[1], prhs[2], opt);
        return;
    }

    if (strcmp(cmd, "zip") == 0 || strcmp(cmd, "unzip") == 0) {
        const int unzip = strcmp(cmd, "unzip") == 0;
        const mxArray *method_in = nrhs > 2 ? prhs[2] : NULL;
        const mxArray *level_in = nrhs > 3 ? prhs[3] : NULL;
        mxFree(cmd);
        if (nrhs < 3 || !mxIsChar(method_in)) {
            mexErrMsgIdAndTxt("jdai:usage", "jdai_mex('%s', bytes, method[, level])",
                              unzip ? "unzip" : "zip");
        }
        do_zip(nlhs, plhs, prhs[1], method_in, level_in, unzip);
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