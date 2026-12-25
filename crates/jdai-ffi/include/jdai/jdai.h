/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt. */

/**
 * \file    jdai.h
 * @brief   jdai's C interface: load, inspect, build and save JSON / BJData / UBJSON / MessagePack
 *          data, with JData annotations decoded and encoded
 *
 * Ownership: functions named jdai_load_*, jdai_new_* return values the caller owns and releases
 * with jdai_free. Accessors (jdai_array_get, jdai_object_value, jdai_object_find) return borrowed,
 * read-only values that stay valid until their owner is freed or changed. jdai_array_append and
 * jdai_object_set take ownership of the item they are given (also when they fail).
 *
 * Errors: functions return NULL, or a negative int, and jdai_last_error() describes the last
 * failure on the calling thread.
 *
 * In C, the functions are also members of one constant struct, JData, so that calls read like
 * the other languages' (JData.load(path), JData.get(v, "$.a.b"), JData.save(path, v)):
 *
 *     jdai_value* doc = JData.object();
 *     JData.set(doc, "name", JData.string("scan"));
 *     JData.set(doc, "affine", JData.matrix(JDAI_DOUBLE, 4, 4, affine));
 *     JData.save("scan.pmat", doc);
 *     jdai_value* back = JData.load("scan.pmat");
 *     printf("%s\n", JData.as_string(JData.get(back, "name")));
 *     JData.release(back);
 *     JData.release(doc);
 *
 * With C11, JDAI_VAL(x) makes a value of x's C type: JDAI_VAL(31), JDAI_VAL(2.5), JDAI_VAL("text").
 */

#ifndef JDAI_H
#define JDAI_H

#include <stddef.h>
#include <stdint.h>

/* the visibility of the C functions; define JDAI_API (empty) beforehand to keep them inside a
   library that embeds jdai (with -fvisibility=hidden) */
#ifndef JDAI_API
    #if defined(_WIN32) && defined(JDAI_SHARED_BUILD)
        #define JDAI_API __declspec(dllexport)
    #elif defined(_WIN32) && defined(JDAI_SHARED)
        #define JDAI_API __declspec(dllimport)
    #elif defined(__GNUC__)
        #define JDAI_API __attribute__((visibility("default")))
    #else
        #define JDAI_API
    #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct jdai_value jdai_value;

/** @brief Value kinds */
typedef enum {
    JDAI_NULL = 0, JDAI_BOOL, JDAI_NUMBER, JDAI_STRING, JDAI_ARRAY, JDAI_OBJECT, JDAI_NDARRAY, JDAI_EXT, JDAI_BIGNUM
} jdai_kind;

/** @brief Element types (the order of jdai::DType) */
typedef enum {
    JDAI_INT8 = 0, JDAI_UINT8, JDAI_INT16, JDAI_UINT16, JDAI_INT32, JDAI_UINT32, JDAI_INT64, JDAI_UINT64,
    JDAI_HALF, JDAI_SINGLE, JDAI_DOUBLE, JDAI_LOGICAL, JDAI_CHAR, JDAI_BYTE
} jdai_dtype;

/** @brief File formats */
typedef enum { JDAI_AUTO = 0, JDAI_JSON, JDAI_BJDATA, JDAI_UBJSON, JDAI_MSGPACK } jdai_format;

/** @brief Memory orders of N-D arrays */
typedef enum { JDAI_ROWMAJOR = 0, JDAI_COLMAJOR = 1 } jdai_order;

/** @brief Load flags */
enum {
    JDAI_NO_DECODE = 1,                      /**< keep JData annotations as they are */
    JDAI_LOAD_ROWMAJOR = 2,                  /**< decoded arrays in row-major memory */
    JDAI_LOAD_COLMAJOR = 4,                  /**< decoded arrays in column-major memory */
    JDAI_NUMERIC_ARRAYS = 8,                 /**< JSON: rectangular lists of numbers as N-D arrays */
    JDAI_SOA_COLUMNS = 16,                   /**< structure-of-arrays records as columns */
    JDAI_ZERO_COPY = 32                      /**< jdai_load_file, BJData: uncompressed arrays are views
                                                  of the mapped file (no copy; see the align option) */
};

/** @brief Save settings; jdai_save_options_init fills in the defaults */
typedef struct {
    jdai_format format;                      /**< JDAI_AUTO: from the file name, else BJData */
    int encode;                             /**< annotate arrays that need it (default 1) */
    const char* compression;                /**< NULL or "" (none), "zlib", "gzip", "lz4", "lz4hc", "lzma", "lzip", "xz", "zstd" */
    int level;                              /**< compression level (0: the method's default) */
    uint64_t compress_min;                  /**< compress arrays of more elements than this (300) */
    int shuffle;                            /**< byte-shuffle compressed payloads: 0, -1 (element size), N;
                                             *   arrays of 1 MiB or more are then stored in blocks */
    int compact;                            /**< BJData/MessagePack: whole numbers in the smallest integer type */
    int keep_order;                         /**< keep column-major arrays as they are (default 1) */
    int soa;                                /**< BJData records: 0 none, 1 columnar (default), 2 interleaved */
    int indent;                             /**< JSON: spaces per level (0: compact), -1 for a tab */
    int float_digits;                       /**< JSON: 0 for the shortest round trip, else %.Ng */
    int align;                              /**< BJData: uncompressed arrays start at multiples of this
                                                 many bytes in the file (0: no padding; 64 a cache line) */
    int reserved[7];
} jdai_save_options;

/** @brief The library version ("major.minor.patch") */
JDAI_API const char* jdai_version(void);

/** @brief The last error on this thread ("" when none) */
JDAI_API const char* jdai_last_error(void);

JDAI_API void jdai_save_options_init(jdai_save_options* o);

/* ---- loading and saving ---- */

JDAI_API jdai_value* jdai_load_file(const char* path, jdai_format format, int flags);
JDAI_API jdai_value* jdai_load_buffer(const void* data, size_t n, jdai_format format, int flags);

/** @brief Save to a file; 0 on success */
JDAI_API int jdai_save_file(const char* path, const jdai_value* v, const jdai_save_options* o);

/** @brief Serialize to a new buffer (release it with jdai_free_buffer); NULL on failure */
JDAI_API void* jdai_save_buffer(const jdai_value* v, const jdai_save_options* o, size_t* n);
JDAI_API void jdai_free_buffer(void* p);

JDAI_API void jdai_free(jdai_value* v);
JDAI_API jdai_value* jdai_copy(const jdai_value* v);

/* ---- inspecting ---- */

JDAI_API jdai_kind jdai_kind_of(const jdai_value* v);
/** @brief Items (array), members (object), elements (N-D array); 1 for scalars, 0 for null */
JDAI_API size_t jdai_size(const jdai_value* v);
JDAI_API int jdai_equal(const jdai_value* a, const jdai_value* b);

JDAI_API int jdai_get_bool(const jdai_value* v);
JDAI_API double jdai_get_double(const jdai_value* v);
JDAI_API int64_t jdai_get_int64(const jdai_value* v);
JDAI_API uint64_t jdai_get_uint64(const jdai_value* v);
/** @brief A number's element type */
JDAI_API jdai_dtype jdai_number_dtype(const jdai_value* v);
/** @brief A string's (or bignum's) UTF-8 bytes, NUL-terminated; its length in *len if not NULL */
JDAI_API const char* jdai_get_string(const jdai_value* v, size_t* len);

JDAI_API const jdai_value* jdai_array_get(const jdai_value* v, size_t i);
JDAI_API const char* jdai_object_key(const jdai_value* v, size_t i, size_t* len);
JDAI_API const jdai_value* jdai_object_value(const jdai_value* v, size_t i);
JDAI_API const jdai_value* jdai_object_find(const jdai_value* v, const char* key);

JDAI_API jdai_dtype jdai_nd_dtype(const jdai_value* v);
JDAI_API size_t jdai_nd_ndim(const jdai_value* v);
/** @brief Copy the dims (logical order) into dims[0..ndim) */
JDAI_API void jdai_nd_dims(const jdai_value* v, uint64_t* dims);
JDAI_API jdai_order jdai_nd_order(const jdai_value* v);
JDAI_API int jdai_nd_is_complex(const jdai_value* v);
/** @brief The elements' memory (complex: interleaved pairs); its size in *nbytes if not NULL */
JDAI_API const void* jdai_nd_data(const jdai_value* v, size_t* nbytes);

JDAI_API uint64_t jdai_ext_type(const jdai_value* v);
JDAI_API const void* jdai_ext_data(const jdai_value* v, size_t* n);

/** @brief A sparse array (as decoded): size, nonzero count and complexity; 0 when v is not one */
JDAI_API int jdai_sparse_info(const jdai_value* v, uint64_t* rows, uint64_t* cols, uint64_t* nnz, int* complex);
/** @brief Its nonzeros: 0-based indices and values (im may be NULL for real arrays); 0 on success */
JDAI_API int jdai_sparse_get(const jdai_value* v, uint64_t* i, uint64_t* j, double* re, double* im);

/* ---- building ---- */

JDAI_API jdai_value* jdai_new_null(void);
JDAI_API jdai_value* jdai_new_bool(int b);
JDAI_API jdai_value* jdai_new_double(double d);
JDAI_API jdai_value* jdai_new_int64(int64_t i);
JDAI_API jdai_value* jdai_new_uint64(uint64_t u);
/** @brief A number of a given element type */
JDAI_API jdai_value* jdai_new_number(jdai_dtype t, double d);
JDAI_API jdai_value* jdai_new_string(const char* s, size_t len);
JDAI_API jdai_value* jdai_new_array(void);
JDAI_API jdai_value* jdai_new_object(void);
/** @brief An N-D array; data (numel elements, interleaved pairs when complex) is copied, or the
 *  array is zero-filled when data is NULL */
JDAI_API jdai_value* jdai_new_ndarray(jdai_dtype t, size_t ndim, const uint64_t* dims, jdai_order order, int complex, const void* data);

/** @brief Append to an array (takes item); 0 on success */
JDAI_API int jdai_array_append(jdai_value* arr, jdai_value* item);
/** @brief Set a member, replacing one of the same key (takes item); 0 on success */
JDAI_API int jdai_object_set(jdai_value* obj, const char* key, jdai_value* item);
/** @brief Writable memory of an N-D array this caller owns */
JDAI_API void* jdai_nd_mutable_data(jdai_value* v);

/* ---- DLPack: N-D arrays shared with numpy, PyTorch, JAX, ... (include <dlpack/dlpack.h>) ---- */

struct DLManagedTensorVersioned;
struct DLManagedTensor;

/** @brief An N-D array as a DLPack 1.x tensor sharing its memory (copied only when not aligned to
 *  its elements); the tensor keeps the memory alive after jdai_free(v). The caller owns it: call its
 *  deleter, or hand it to a consumer that will. NULL (with jdai_last_error) when v is not one */
JDAI_API struct DLManagedTensorVersioned* jdai_to_dlpack(const jdai_value* v);
/** @brief An N-D array over a DLPack 1.x tensor's memory (strided tensors are copied); it takes t,
 *  and calls t's deleter when the value is freed. NULL on failure, and then t is not taken */
JDAI_API jdai_value* jdai_from_dlpack(struct DLManagedTensorVersioned* t);
/** @brief The same with DLPack 0.x tensors (DLManagedTensor) */
JDAI_API struct DLManagedTensor* jdai_to_dlpack_unversioned(const jdai_value* v);
JDAI_API jdai_value* jdai_from_dlpack_unversioned(struct DLManagedTensor* t);

/* ---- shorter forms (also the members of JData) ---- */

/** @brief Read a file (format from the name, else the bytes), JData decoded */
JDAI_API jdai_value* jdai_load(const char* path);
/** @brief Write a file with the default options (format from the name); lists stay lists; 0 on success */
JDAI_API int jdai_save(const char* path, const jdai_value* v);
/** @brief Write a file with these options; lists stay lists; 0 on success */
JDAI_API int jdai_save_with(const char* path, const jdai_value* v, const jdai_save_options* o);
/** @brief The default save options, as a value (jdai_save_options_init's) */
JDAI_API jdai_save_options jdai_save_options_default(void);
/** @brief Parse JSON text (NUL-terminated); whole numbers without a decimal point are integers */
JDAI_API jdai_value* jdai_parse(const char* json);
/** @brief JSON text (a new NUL-terminated buffer: jdai_free_buffer); indent < 0 compact, else spaces
 *  per level; small real arrays as plain lists, doubles with a decimal point */
JDAI_API char* jdai_dumps(const jdai_value* v, int indent);
/** @brief BJData bytes (a new buffer: jdai_free_buffer; its size in *n); lists stay lists */
JDAI_API void* jdai_to_bjdata(const jdai_value* v, size_t* n);
JDAI_API jdai_value* jdai_from_bjdata(const void* data, size_t n);
/** @brief A member ("key"), a JSON-Mmap path ("$.a.b[2]") or a JSON Pointer ("/a/b/2"); borrowed;
 *  NULL (with jdai_last_error) when there is none */
JDAI_API const jdai_value* jdai_get(const jdai_value* v, const char* key_or_path);
/** @brief A string from NUL-terminated UTF-8 text */
JDAI_API jdai_value* jdai_new_text(const char* s);
/** @brief A typed 1-D array of n elements (copied; zeros when data is NULL) */
JDAI_API jdai_value* jdai_new_vector(jdai_dtype t, size_t n, const void* data);
/** @brief A typed rows x cols matrix from row-major data (copied; zeros when data is NULL) */
JDAI_API jdai_value* jdai_new_matrix(jdai_dtype t, size_t rows, size_t cols, const void* data);

/**
 * @brief The C interface as one constant struct, so that calls read JData.load(path),
 *        JData.get(v, "key"), JData.set(obj, "key", item) ... Members are only ever added at the
 *        end, so programs built with an older jdai.h keep working. In C++ use neurojson::jdata
 *        (jdai.hpp); the object JData is declared for C only, since jdai is a C++ namespace there
 */
typedef struct jdai_api {
    /* the library */
    const char* (*version)(void);
    const char* (*error)(void);             /**< the last error on this thread ("" when none) */

    /* files, text and bytes */
    jdai_value* (*load)(const char* path);
    int (*save)(const char* path, const jdai_value* v);
    int (*save_with)(const char* path, const jdai_value* v, const jdai_save_options* o);
    jdai_save_options (*options)(void);      /**< the defaults, to change and pass to save_with */
    jdai_value* (*load_with)(const char* path, jdai_format format, int flags);
    jdai_value* (*parse)(const char* json);
    char* (*dumps)(const jdai_value* v, int indent);
    void* (*to_bjdata)(const jdai_value* v, size_t* n);
    jdai_value* (*from_bjdata)(const void* data, size_t n);
    jdai_value* (*load_buffer)(const void* data, size_t n, jdai_format format, int flags);
    void* (*save_buffer)(const jdai_value* v, const jdai_save_options* o, size_t* n);
    void (*release_buffer)(void* p);        /**< for dumps, to_bjdata and save_buffer results */

    /* values */
    void (*release)(jdai_value* v);          /**< (not "free": debug runtimes define a free() macro) */
    jdai_value* (*copy)(const jdai_value* v);
    int (*equal)(const jdai_value* a, const jdai_value* b);
    jdai_kind (*kind)(const jdai_value* v);
    size_t (*size)(const jdai_value* v);

    /* reading */
    const jdai_value* (*get)(const jdai_value* v, const char* key_or_path);
    const jdai_value* (*item)(const jdai_value* v, size_t i);
    const char* (*key)(const jdai_value* v, size_t i, size_t* len);
    const jdai_value* (*value)(const jdai_value* v, size_t i);
    double (*as_number)(const jdai_value* v);
    int64_t (*as_int64)(const jdai_value* v);
    uint64_t (*as_uint64)(const jdai_value* v);
    int (*as_bool)(const jdai_value* v);
    const char* (*as_string)(const jdai_value* v, size_t* len);
    jdai_dtype (*dtype)(const jdai_value* v);  /**< a number's, or an N-D array's, element type */
    size_t (*ndim)(const jdai_value* v);
    void (*dims)(const jdai_value* v, uint64_t* dims);
    jdai_order (*order)(const jdai_value* v);
    const void* (*data)(const jdai_value* v, size_t* nbytes);

    /* building */
    jdai_value* (*null)(void);
    jdai_value* (*boolean)(int b);
    jdai_value* (*number)(double d);
    jdai_value* (*integer)(int64_t i);
    jdai_value* (*unsigned_integer)(uint64_t u);
    jdai_value* (*typed_number)(jdai_dtype t, double d);
    jdai_value* (*string)(const char* s);
    jdai_value* (*object)(void);
    jdai_value* (*array)(void);
    jdai_value* (*vector)(jdai_dtype t, size_t n, const void* data);
    jdai_value* (*matrix)(jdai_dtype t, size_t rows, size_t cols, const void* data);
    jdai_value* (*ndarray)(jdai_dtype t, size_t ndim, const uint64_t* dims, jdai_order order, int complex, const void* data);
    int (*set)(jdai_value* obj, const char* key, jdai_value* item);    /**< takes item */
    int (*append)(jdai_value* arr, jdai_value* item);                  /**< takes item */
    void* (*mutable_data)(jdai_value* v);

    /* codecs */
    int (*compress)(const char* method, const void* data, size_t n, int level, void** out, size_t* outn);
    int (*decompress)(const char* method, const void* data, size_t n, void** out, size_t* outn);
} jdai_api;

#ifndef __cplusplus
/** @brief JData.load(path), JData.get(v, "key"), ... (C only) */
JDAI_API extern const jdai_api JData;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && \
    (!defined(__GNUC__) || defined(__clang__) || __GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 9))
/* JDAI_VAL(x): a value of x's C type (C11 with _Generic: GCC 4.9 on, Clang, MSVC /std:c11):
 * numbers keep their type, text becomes a string */
static inline jdai_value* jdai_val_i8_(signed char x) {
    return jdai_new_number(JDAI_INT8, x);
}
static inline jdai_value* jdai_val_i16_(short x) {
    return jdai_new_number(JDAI_INT16, x);
}
static inline jdai_value* jdai_val_i32_(int x) {
    return jdai_new_number(JDAI_INT32, x);
}
static inline jdai_value* jdai_val_long_(long x) {
    return sizeof(long) == 8 ? jdai_new_int64(x) : jdai_new_number(JDAI_INT32, (double)x);
}
static inline jdai_value* jdai_val_u8_(unsigned char x) {
    return jdai_new_number(JDAI_UINT8, x);
}
static inline jdai_value* jdai_val_u16_(unsigned short x) {
    return jdai_new_number(JDAI_UINT16, x);
}
static inline jdai_value* jdai_val_u32_(unsigned x) {
    return jdai_new_number(JDAI_UINT32, x);
}
static inline jdai_value* jdai_val_ulong_(unsigned long x) {
    return sizeof(long) == 8 ? jdai_new_uint64(x) : jdai_new_number(JDAI_UINT32, (double)x);
}
static inline jdai_value* jdai_val_f32_(float x) {
    return jdai_new_number(JDAI_SINGLE, x);
}
static inline jdai_value* jdai_val_bool_(_Bool x) {
    return jdai_new_bool(x);
}
#define JDAI_VAL(x) _Generic((x), \
                             _Bool: jdai_val_bool_, \
                             char: jdai_val_i8_, \
                             signed char: jdai_val_i8_, \
                             short: jdai_val_i16_, \
                             int: jdai_val_i32_, \
                             long: jdai_val_long_, \
                             long long: jdai_new_int64, \
                             unsigned char: jdai_val_u8_, \
                             unsigned short: jdai_val_u16_, \
                             unsigned: jdai_val_u32_, \
                             unsigned long: jdai_val_ulong_, \
                             unsigned long long: jdai_new_uint64, \
                             float: jdai_val_f32_, \
                             double: jdai_new_double, \
                             long double: jdai_new_double, \
                             char*: jdai_new_text, \
                             const char*: jdai_new_text)(x)
#endif
#endif

/* ---- codecs ---- */

/** @brief Compress or decompress with a zmat method (see jdai_save_options.compression, plus
 *  "base64"); the result is a new buffer (jdai_free_buffer); 0 on success */
JDAI_API int jdai_compress(const char* method, const void* data, size_t n, int level, void** out, size_t* outn);
JDAI_API int jdai_decompress(const char* method, const void* data, size_t n, void** out, size_t* outn);

#ifdef __cplusplus
}
#endif

#endif /* JDAI_H */
