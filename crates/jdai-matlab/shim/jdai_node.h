/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
 *
 * jdai_node.h — the flat node tree the jdai-matlab Rust static library builds and
 * the C shim (jdai_mex.c) materialises into mxArrays.
 *
 * The boundary is kept free of the MEX API on purpose: Rust decides what a value
 * is (its class, its children, its bytes) and writes that decision into a flat
 * arena of `jd_node` plus a byte arena; the shim walks the arena and builds the
 * mxArrays with the host's own mex.h, so the versioned symbol names and the
 * complex-array layout stay in C. Nothing here includes mex.h.
 *
 * A tree is `nodes[0 .. n)`. A container's children are the contiguous run
 * [first, first + count). Leaf bytes (a string, an array's data, a struct's field
 * names) are a [off, off + len) range of the byte arena handed back with the tree.
 */

#ifndef JDAI_NODE_H
#define JDAI_NODE_H

#include <stdint.h>

/* The most dimensions an N-D array node may carry (the shim's stack buffer); more is
 * refused rather than overflowed. */
#define JDAI_MAX_NDIM 64

/* The deepest field path a structure-of-arrays record carries on the shim's stack;
 * a deeper record falls back to allocated names (the schema nests that deep is rare). */
#define SOA_PATH_MAX 16

/* What a node is. */
enum {
    JD_NULL = 0,    /* [] — an empty double */
    JD_SCALAR,      /* a 1x1 scalar of `cls`; the value is `i` (int/logical) or `d` (float) */
    JD_CHARS,       /* a 1xN char array whose codes are the bytes [off, off + len) */
    JD_NDARRAY,     /* an N-D array of `cls`: `dims`/`ndims` describe it, the data is
                     * [data_off, data_off + data_len) column-major; for a complex array
                     * the imaginary plane is [imag_off, imag_off + data_len) */
    JD_CELL,        /* a cell array: `count` children, their node indices a
                     * little-endian i32 list in the byte arena at `first`. An empty
                     * cell is 0x1 (loadbj's []); `ndims` 1 makes it 0x0 (loadjson's
                     * eval'd empty list, cell2mat's empty) */
    JD_STRUCT,      /* a struct (array): `nfields` field names at `fields_off` in the byte
                     * arena (length-prefixed, in order), and `count` field values, their
                     * node indices the i32 list at `first` */
    JD_SPARS,       /* a sparse array: `off`/`len` the real plane (f64), `imag_off` the
                     * imaginary one, `first`/`count` the row indices (uint64) and
                     * `dims_off`/`ndims` the column pointers (uint64, ndims of them);
                     * `cls` the value class, `complex` the imaginary plane follows */
    JD_SOA_CELL,    /* one record's field value of a structure-of-arrays record: `first`
                     * the value node, `count` the record it belongs to, `nfields` the
                     * length of its field path (1 for a top-level field) */
    JD_SOA,         /* a structure-of-arrays record: `count` JD_SOA_CELL nodes, their
                     * indices the i32 list at `first`, `fields_off`/`nfields` the
                     * template's names, `imag_off` the record count, `dims_off`/`ndims`
                     * the record dims (uint64 each); `complex` non-zero when an N-D
                     * permutation follows at `off`/`len` (uint64 column-major positions,
                     * one per record) */
    JD_TEXT,        /* a char array whose codes are the u32 at `off + 4*k` (loadjson's
                     * eval'd text: code points above a byte); `len` is the number of
                     * codes. `count` 1 with no codes is a 0x0 char array (the '' the
                     * eval'd literal gives) */
    JD_STRUCTARRAY, /* an N-D struct array (loadjson's struct join): `fields_off`/
                     * `nfields` the names, `dims_off`/`ndims` the dimensions (uint32
                     * each), `first`/`count` a byte-arena range of the elements'
                     * field-value node indices (i32 each, `nfields` per element, in
                     * column-major element order) */
    JD_HORZCAT      /* MATLAB's horzcat of the children [first, first + count): the
                     * shim materialises them and calls horzcat (loadyaml's
                     * yaml_simplify_cell joins); a refusal is jdai:unsupported */
};

/* The MATLAB class a JD_SCALAR / JD_NDARRAY node holds — the mx*_CLASS values, which
 * the shim maps to its own mxClassID. Half arrives as single (loadbj has no half). */
enum {
    JD_CL_DOUBLE = 0,
    JD_CL_SINGLE,
    JD_CL_INT8,
    JD_CL_UINT8,
    JD_CL_INT16,
    JD_CL_UINT16,
    JD_CL_INT32,
    JD_CL_UINT32,
    JD_CL_INT64,
    JD_CL_UINT64,
    JD_CL_LOGICAL,
    JD_CL_CHAR      /* a char N-D array (a DType::Char payload): the bytes as chars */
};

typedef struct jd_node {
    int kind;   /* a JD_* value */
    int cls;    /* a JD_CL_* value (JD_SCALAR, JD_NDARRAY) */

    /* JD_SCALAR: the value. Integers and logicals use `i`; doubles and singles use `d`. */
    int64_t i;
    double d;

    /* JD_CHARS / JD_NDARRAY: a byte-arena range. */
    int32_t off;
    int32_t len;

    /* JD_CELL / JD_STRUCT: the children [first, first + count). */
    int32_t first;
    int32_t count;

    /* JD_NDARRAY: the dimensions (each a uint32, column-major outermost last as MATLAB
     * wants them) live in `dims` as a byte-arena range of `ndims` uint32s; `complex`
     * is 1 when the imaginary plane at `imag_off` follows. */
    int32_t dims_off;
    int32_t ndims;
    int32_t imag_off;
    int32_t complex;

    /* JD_STRUCT: `nfields` field names at `fields_off` in the byte arena, each a
     * uint32 length followed by that many bytes. */
    int32_t fields_off;
    int32_t nfields;
} jd_node;

/* The node tree one call produced, for the shim to materialise. The pointers are into
 * the library's thread-local result and stay valid until the next call on this thread;
 * the shim materialises before making another. */
typedef struct jd_result {
    const jd_node *nodes;
    int64_t n_nodes;
    int64_t root;     /* the index of the tree's root node (children precede parents) */
    const uint8_t *bytes;
    int64_t n_bytes;
    int needdecode; /* non-zero when JData annotations remain for jsonlab's jdatadecode */
    int64_t mmap;    /* the index of the JSON-Mmap table's root node, or -1 when no
                      * table was asked for (MmapOnly or a third output) */
} jd_result;

/* The C ABI the shim calls (defined in the Rust crate's src/ffi.rs). Each returns 0 on
 * success and, on failure, writes the error id and message into the caller's buffers
 * (NUL terminated, truncated to fit); the shim raises those with mexErrMsgIdAndTxt. */
#define JDAI_ERR_ID_LEN 64
#define JDAI_ERR_MSG_LEN 1024

/* loadbj / loadubjson: `input` is the file's or the data's bytes, `ubjson` picks the
 * format (loadubjson), `jdata_decode` decodes the annotated arrays natively (the
 * gateway's JDataDecode option), `simplify` is SimplifyCell, `wantmap` scans the
 * JSON-Mmap table (a third output), `mmaponly` returns the table alone, and `octave`
 * picks the text encoding of the table's paths. The decoded tree comes back in
 * `res`; `res->needdecode` says whether annotations remain. */
int jdai_mex_load(const uint8_t *input, int64_t input_len, int ubjson,
                  int jdata_decode, int simplify,
                  int wantmap, int mmaponly, int octave,
                  jd_result *res,
                  char *err_id, int err_idlen, char *err_msg, int err_msglen);

/* ----------------------------------------------------------------------
 * the save direction: the shim describes the mxArray to save; the library
 * turns it into the BJData bytes. Every pointer below is read during the
 * call only (the library copies what it keeps).
 * ---------------------------------------------------------------------- */

/* What a saved value is. */
enum {
    JDV_EMPTY = 0, /* [] — an empty value (savebj's Z) */
    JDV_NUMERIC,   /* a numeric or logical array: `cls` the mx class, the elements
                    * column-major at `data` (`nbytes` of them), the imaginary
                    * plane at `imag` when `complex` */
    JDV_CHAR,      /* a char array: its UTF-8 bytes at `data` (`nbytes`), `dims`
                    * its shape */
    JDV_CELL,      /* a cell: `count` children at `items` */
    JDV_STRUCT,    /* a struct array: `nfields` names at `fields`, `count`
                    * elements at `elems` — element e (column-major) field f is
                    * elems[f * count + e] */
    JDV_SPARSE     /* a sparse array: `cls`, `dims` [m n], the nonzeros in
                    * compressed column form: `ir`/`jc` the indices (jc has
                    * n + 1), `data` the values (reals), `imag` the imaginary
                    * ones when `complex` */
};

/* One field name of a struct: the name as MATLAB holds it, and decodevarname of
 * it when it holds "0x" (the gateway's key()), or null when it does not. */
typedef struct jd_sfield {
    const char *name;
    const char *dname;
} jd_sfield;

/* One value of the tree the shim describes. */
typedef struct jd_sval {
    int kind; /* a JDV_* value */
    int cls;  /* the mx class id (JDV_NUMERIC, JDV_CHAR, JDV_SPARSE) */
    int complex;

    int64_t ndims;
    const int64_t *dims; /* ndims of them, the mxArray's own dimensions */
    int64_t numel;

    const void *data; /* the elements (JDV_NUMERIC), the UTF-8 bytes (JDV_CHAR),
                       * the sparse values (JDV_SPARSE) */
    int64_t nbytes;   /* the bytes at `data` */
    const void *imag; /* the sparse imaginary plane (JDV_SPARSE) */

    struct jd_sval *const *items; /* JDV_CELL: `count` children */
    int64_t count;

    const jd_sfield *fields; /* JDV_STRUCT: `nfields` names */
    int64_t nfields;
    struct jd_sval *const *elems; /* JDV_STRUCT: count * nfields field values */

    const int64_t *ir;  /* JDV_SPARSE: the row indices */
    const int64_t *jc;  /* JDV_SPARSE: the column pointers (ndims... n + 1) */
} jd_sval;

/* The options of a save (the gateway's Saver reads them off the opt struct). */
typedef struct jd_sopt {
    const char *compression;      /* Compression, null for the default "zlib" */
    int compression_list;         /* Compression held several codecs */
    double compress_array_size;   /* CompressArraySize */
    double compress_string_size;  /* CompressStringSize */
    int singlet_cell;             /* SingletCell */
    int singlet_array;            /* SingletArray */
    int array_to_struct;          /* ArrayToStruct */
    int keep_type;                /* KeepType */
    int unpack_hex;               /* UnpackHex */
    double format_version;        /* FormatVersion */
    const char *soa_format;       /* SoAFormat */
    double soa_threshold;         /* SoAThreshold / SoAStringThreshold */
    int nest_array;               /* NestArray */
    int debug;                    /* Debug */
    int message_pack;             /* MessagePack */
    int ubjson;                   /* UBJSON */
    const char *jsonp;            /* JSONP */
    int append;                   /* Append */
    const char *endian;           /* Endian */
    int has_file_endian;          /* FileEndian set */
    int has_encoding;             /* Encoding set */
} jd_sopt;

/* savebj: the value `obj` saved under the root `root` (null or empty for none),
 * the options `opt`, `forceroot` (ForceRootName: an unnamed struct or cell is
 * saved under "root"), and `octave` (the host). The BJData bytes come back
 * malloc'd in `*out` with their length in `*out_len` — the system allocator,
 * as the staticlib uses it; the shim copies them into the mxArray and frees
 * `*out` with free(). `0` on success. */
int jdai_mex_save(const jd_sval *obj, const char *root, const jd_sopt *opt,
                  int forceroot, int octave,
                  uint8_t **out, int64_t *out_len,
                  char *err_id, int err_idlen, char *err_msg, int err_msglen);

/* The options of a savejson (the gateway's JsonSaver reads them off the opt
 * struct). The strings are null when the option is absent; the ints carry the
 * option's value or its default, so the refusals can be raised. */
typedef struct jd_jsopt {
    const char *compression;         /* Compression, null for the default "zlib" */
    int compression_list;            /* Compression held several codecs */
    double compress_array_size;      /* CompressArraySize (default 300) */
    double compress_string_size;     /* CompressStringSize (default inf) */
    int compact;                     /* Compact == 1 */
    int singlet_cell;                /* SingletCell (default 1) */
    int singlet_array;               /* SingletArray == 1 */
    double format_version;           /* FormatVersion (default 3) */
    const char *int_format;          /* IntFormat (default "%.0f") */
    const char *float_format;        /* FloatFormat (default "%.16g") */
    int unpack_hex;                  /* UnpackHex (default 1) */
    int array_to_struct;             /* ArrayToStruct */
    int parselogical;                /* ParseLogical == 1 */
    int arrayindent;                 /* ArrayIndent == 1 (default 1) */
    int emptynull;                   /* EmptyArrayAsNull */
    const char *inf;                 /* Inf (default "\"$1_Inf_\"") */
    const char *nan;                 /* NaN (default "\"_NaN_\"") */
    const char *jsonp;               /* JSONP */
    int nest_array;                  /* NestArray (refused) */
    int builtin_json;                /* BuiltinJSON (refused) */
    int preencode;                   /* PreEncode (default 1; 0 refused) */
    int usearrayshape;               /* UseArrayShape (refused) */
    int annotatearray;               /* AnnotateArray (refused) */
    int usearrayzipsize;             /* UseArrayZipSize (refused) */
    int base64;                      /* Base64 (refused) */
    int has_prefix;                  /* Prefix set (refused) */
    int arraychunks;                 /* ArrayChunks set (refused) */
    int has_whitespaces;             /* whitespaces_ set (refused) */
    int utf8;                        /* UTF8 (default 1; 0 refused on MATLAB) */
    int has_encoding;                /* Encoding set non-empty (refused) */
} jd_jsopt;

/* savejson: the value `obj` saved under the root `root` (null or empty for
 * none) as JSON text, the options `opt`, `forceroot` (ForceRootName) and
 * `octave` (the host). The UTF-8 text comes back malloc'd in `*out` with its
 * length in `*out_len` (the system allocator, as the staticlib uses it); the
 * shim copies it into the mxArray and frees `*out` with free(). `0` on success. */
int jdai_mex_save_json(const jd_sval *obj, const char *root, const jd_jsopt *opt,
                       int forceroot, int octave,
                       uint8_t **out, int64_t *out_len,
                       char *err_id, int err_idlen, char *err_msg, int err_msglen);

/* The options of a saveyaml (the gateway's YamlSaver reads them off the opt
 * struct). The strings are null when the option is absent; the ints carry the
 * option's value or its default, so the refusals can be raised. */
typedef struct jd_ysopt {
    int indent;                    /* Indent (default 2) */
    const char *float_format;      /* FloatFormat (default "%.10g") */
    const char *int_format;        /* IntFormat (default "%.0f") */
    int parselogical;              /* ParseLogical (default 1) */
    int unpackhex;                 /* UnpackHex (default 1) */
    int emptyasnull;               /* EmptyArrayAsNull (default 0) */
    int multidocument;             /* MultiDocument (default 0) */
} jd_ysopt;

/* saveyaml: the value `obj` saved under the root `root` (null or empty for
 * none) as YAML text, the options `opt`. The UTF-8 text comes back malloc'd in
 * `*out` with its length in `*out_len` (the system allocator, as the staticlib
 * uses it); the shim copies it into the mxArray and frees `*out` with
 * jdai_mex_free(). `0` on success. */
int jdai_mex_save_yaml(const jd_sval *obj, const char *root, const jd_ysopt *opt,
                       uint8_t **out, int64_t *out_len,
                       char *err_id, int err_idlen, char *err_msg, int err_msglen);

/* The options of a savemsgpack (the gateway's MsgpackSaver reads them off the
 * opt struct). The string is null when the option is absent. */
typedef struct jd_msopt {
    int packed;                   /* PackedArray == 1 */
    int keeptype;                 /* KeepType == 1 */
    int unpackhex;                /* UnpackHex (default 1) */
    int preencode;                /* PreEncode (default 1; the gateway reads == 1 */
    const char *compression;      /* Compression (default "zlib") */
    int compression_list;         /* Compression held several codecs */
    double compress_array_size;   /* CompressArraySize (default 300) */
} jd_msopt;

/* The shim's callbacks a savemsgpack reaches through: jdataencode of a value
 * MessagePack has no form for (it writes the encoded tree's pointer into `*out`;
 * the shim owns it and frees it after the call), and the compressor of an array's
 * raw row-major bytes (it writes the compressed bytes into `*out` with their
 * length in `*out_len`; the shim owns them and frees them after the call). A
 * non-zero return is the gateway's refusal of the value. */
typedef int (*jd_ms_encode)(void *ctx, const jd_sval *v, jd_sval **out);
typedef int (*jd_ms_compress)(void *ctx, const char *method, const jd_sval *v,
                              const uint8_t *raw, int es, const int64_t *dims,
                              int ndims, uint8_t **out, int *out_len);

/* savemsgpack: the value `obj` saved under the root `root` (null or empty for
 * none) as MessagePack bytes, the options `opt`, and the two callbacks. The bytes
 * come back malloc'd in `*out` with their length in `*out_len` (the system
 * allocator, as the staticlib uses it); the shim copies them into the mxArray and
 * frees `*out` with jdai_mex_free(). `0` on success. */
int jdai_mex_save_msgpack(const jd_sval *obj, const char *root, const jd_msopt *opt,
                          jd_ms_encode encode, void *encode_ctx,
                          jd_ms_compress compress, void *compress_ctx,
                          uint8_t **out, int64_t *out_len,
                          char *err_id, int err_idlen, char *err_msg, int err_msglen);

#endif /* JDAI_NODE_H */