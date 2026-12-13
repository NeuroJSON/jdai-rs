/* C ABI test for jdai's DLPack entry points, compiled against jdai-rs's
 * staticlib and the standard dlpack.h. If Rust's repr(C) layout disagreed with
 * the C compiler's, the field reads below would come back garbage. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <dlpack/dlpack.h>
#include "jdai/jdai.h"

static int failures = 0;
#define CHECK(cond) check_fail((cond), #cond, __LINE__)
static void check_fail(int ok, const char* expr, int line) {
    if (!ok) {
        printf("FAIL line %d: %s\n", line, expr);
        failures++;
    }
}

static int g_deleted = 0;
static void count_deleter_v(struct DLManagedTensorVersioned* self) {
    (void)self;
    g_deleted++;
}
static void count_deleter_0(DLManagedTensor* self) {
    (void)self;
    g_deleted++;
}

int main(void) {
    /* ---- the struct layout the C compiler computes (sanity) ---- */
    CHECK(sizeof(DLDataType) == 4);
    CHECK(sizeof(DLDevice) == 8);
    CHECK(DLPACK_MAJOR_VERSION == 1);

    /* ---- export: a row-major 2x3x4 double array ---- */
    {
        double d[24];
        for (int k = 0; k < 24; k++) d[k] = (double)k;
        uint64_t dims[3] = {2, 3, 4};
        jdai_value* v = jdai_new_ndarray(JDAI_DOUBLE, 3, dims, JDAI_ROWMAJOR, 0, d);
        CHECK(v != NULL);

        const double* mem = (const double*)jdai_nd_data(v, NULL);
        struct DLManagedTensorVersioned* t = jdai_to_dlpack(v);
        CHECK(t != NULL);
        CHECK(t->version.major == DLPACK_MAJOR_VERSION);
        CHECK(t->dl_tensor.data == (void*)mem); /* no copy */
        CHECK(t->dl_tensor.device.device_type == kDLCPU);
        CHECK(t->dl_tensor.ndim == 3);
        CHECK(t->dl_tensor.dtype.code == kDLFloat);
        CHECK(t->dl_tensor.dtype.bits == 64);
        CHECK(t->dl_tensor.dtype.lanes == 1);
        CHECK(t->dl_tensor.shape[0] == 2);
        CHECK(t->dl_tensor.shape[1] == 3);
        CHECK(t->dl_tensor.shape[2] == 4);
        CHECK(t->dl_tensor.strides[0] == 12);
        CHECK(t->dl_tensor.strides[1] == 4);
        CHECK(t->dl_tensor.strides[2] == 1);
        CHECK(((const double*)t->dl_tensor.data)[23] == 23.0);
        t->deleter(t);
        jdai_free(v);
    }

    /* ---- export: column-major keeps its layout (unversioned) ---- */
    {
        float f[6];
        for (int k = 0; k < 6; k++) f[k] = 1.0f;
        uint64_t dims[2] = {2, 3};
        jdai_value* v = jdai_new_ndarray(JDAI_SINGLE, 2, dims, JDAI_COLMAJOR, 0, f);
        DLManagedTensor* u = jdai_to_dlpack_unversioned(v);
        CHECK(u != NULL);
        CHECK(u->dl_tensor.strides[0] == 1);
        CHECK(u->dl_tensor.strides[1] == 2);
        CHECK(u->dl_tensor.dtype.code == kDLFloat);
        CHECK(u->dl_tensor.dtype.bits == 32);
        u->deleter(u);
        jdai_free(v);
    }

    /* ---- export refuses a non-array ---- */
    {
        jdai_value* v = jdai_new_number(JDAI_DOUBLE, 1.5);
        CHECK(jdai_to_dlpack(v) == NULL);
        CHECK(strlen(jdai_last_error()) > 0);
        jdai_free(v);
    }

    /* ---- import: row-major, no strides, in place; deleter on release ---- */
    {
        int32_t d[12];
        for (int k = 0; k < 12; k++) d[k] = k;
        int64_t shape[2] = {3, 4};
        g_deleted = 0;

        struct DLManagedTensorVersioned m;
        memset(&m, 0, sizeof m);
        m.version.major = DLPACK_MAJOR_VERSION;
        m.version.minor = DLPACK_MINOR_VERSION;
        m.deleter = count_deleter_v;
        m.dl_tensor.data = d;
        m.dl_tensor.device.device_type = kDLCPU;
        m.dl_tensor.ndim = 2;
        m.dl_tensor.dtype.code = kDLInt;
        m.dl_tensor.dtype.bits = 32;
        m.dl_tensor.dtype.lanes = 1;
        m.dl_tensor.shape = shape;
        m.dl_tensor.strides = NULL;

        jdai_value* v = jdai_from_dlpack(&m);
        CHECK(v != NULL);
        CHECK(jdai_nd_dtype(v) == JDAI_INT32);
        CHECK(jdai_size(v) == 12);
        CHECK(jdai_nd_order(v) == JDAI_ROWMAJOR);
        CHECK(jdai_nd_data(v, NULL) == (const void*)d); /* in place */

        jdai_value* copy = jdai_copy(v);
        CHECK(g_deleted == 0);
        jdai_free(v);
        CHECK(g_deleted == 0); /* the copy still holds it */
        jdai_free(copy);
        CHECK(g_deleted == 1); /* now the deleter runs */
    }

    /* ---- import: column-major strides, in place ---- */
    {
        int32_t d[12];
        for (int k = 0; k < 12; k++) d[k] = k;
        int64_t shape[2] = {3, 4};
        int64_t fs[2] = {1, 3};
        g_deleted = 0;

        struct DLManagedTensorVersioned m;
        memset(&m, 0, sizeof m);
        m.version.major = DLPACK_MAJOR_VERSION;
        m.version.minor = DLPACK_MINOR_VERSION;
        m.deleter = count_deleter_v;
        m.dl_tensor.data = d;
        m.dl_tensor.device.device_type = kDLCPU;
        m.dl_tensor.ndim = 2;
        m.dl_tensor.dtype.code = kDLInt;
        m.dl_tensor.dtype.bits = 32;
        m.dl_tensor.dtype.lanes = 1;
        m.dl_tensor.shape = shape;
        m.dl_tensor.strides = fs;

        jdai_value* v = jdai_from_dlpack(&m);
        CHECK(v != NULL);
        CHECK(jdai_nd_order(v) == JDAI_COLMAJOR);
        CHECK(((const int32_t*)jdai_nd_data(v, NULL))[1] == 1);
        jdai_free(v);
        CHECK(g_deleted == 1);
    }

    /* ---- import: strided is copied, deleter run at once ---- */
    {
        int32_t wide[24];
        for (int k = 0; k < 24; k++) wide[k] = k;
        int64_t shape[2] = {3, 4};
        int64_t ss[2] = {8, 2};
        g_deleted = 0;

        struct DLManagedTensorVersioned m;
        memset(&m, 0, sizeof m);
        m.version.major = DLPACK_MAJOR_VERSION;
        m.version.minor = DLPACK_MINOR_VERSION;
        m.deleter = count_deleter_v;
        m.dl_tensor.data = wide;
        m.dl_tensor.device.device_type = kDLCPU;
        m.dl_tensor.ndim = 2;
        m.dl_tensor.dtype.code = kDLInt;
        m.dl_tensor.dtype.bits = 32;
        m.dl_tensor.dtype.lanes = 1;
        m.dl_tensor.shape = shape;
        m.dl_tensor.strides = ss;

        jdai_value* v = jdai_from_dlpack(&m);
        CHECK(v != NULL);
        CHECK(g_deleted == 1); /* copied, so the deleter ran at once */
        const int32_t* p = (const int32_t*)jdai_nd_data(v, NULL);
        CHECK(p[0] == 0 && p[1] == 2 && p[3] == 6 && p[4] == 8 && p[11] == 22);
        jdai_free(v);
    }

    /* ---- import: a newer major version is refused, not taken ---- */
    {
        int32_t d[4];
        int64_t shape[2] = {2, 2};
        g_deleted = 0;
        struct DLManagedTensorVersioned m;
        memset(&m, 0, sizeof m);
        m.version.major = DLPACK_MAJOR_VERSION + 1;
        m.version.minor = 0;
        m.deleter = count_deleter_v;
        m.dl_tensor.data = d;
        m.dl_tensor.device.device_type = kDLCPU;
        m.dl_tensor.ndim = 2;
        m.dl_tensor.dtype.code = kDLInt;
        m.dl_tensor.dtype.bits = 32;
        m.dl_tensor.dtype.lanes = 1;
        m.dl_tensor.shape = shape;
        CHECK(jdai_from_dlpack(&m) == NULL);
        CHECK(g_deleted == 0);
    }

    /* ---- import: a null tensor is refused ---- */
    CHECK(jdai_from_dlpack(NULL) == NULL);
    CHECK(jdai_from_dlpack_unversioned(NULL) == NULL);

    /* ---- import: a DLPack 0.x tensor ---- */
    {
        uint32_t d[12];
        for (int k = 0; k < 12; k++) d[k] = k;
        int64_t shape[2] = {3, 4};
        g_deleted = 0;

        DLManagedTensor m0;
        memset(&m0, 0, sizeof m0);
        m0.deleter = count_deleter_0;
        m0.dl_tensor.data = d;
        m0.dl_tensor.device.device_type = kDLCPU;
        m0.dl_tensor.ndim = 2;
        m0.dl_tensor.dtype.code = kDLUInt;
        m0.dl_tensor.dtype.bits = 32;
        m0.dl_tensor.dtype.lanes = 1;
        m0.dl_tensor.shape = shape;

        jdai_value* v = jdai_from_dlpack_unversioned(&m0);
        CHECK(v != NULL);
        CHECK(jdai_nd_dtype(v) == JDAI_UINT32);
        CHECK(jdai_size(v) == 12);
        jdai_free(v);
        CHECK(g_deleted == 1);
    }

    /* ---- a complex column-major array round trips through BJData: every
     * element's real and imaginary halves, the shape and the order. The byte
     * count jdai_new_ndarray copies was once numel x the element size -- half
     * of a complex array -- which left the imaginary halves past the middle
     * zero; this catches that through a real C compiler and a whole
     * serialisation, not only the copy. The save options come from
     * jdai_save_options_init, whose keep_order default (1) keeps the
     * column-major memory as it is -- the same path the Fortran binding and
     * its test use -- so the values come back in the same order they went
     * in. (jdai_to_bjdata's bare defaults normalise the order, as in C++.) ---- */
    {
        enum { R = 3, C = 2 };
        double z[R * C * 2];
        for (int k = 0; k < R * C; k++) {
            z[2 * k] = (double)k + 0.25;        /* the real half */
            z[2 * k + 1] = -2.0 * (double)k - 0.5; /* the imaginary half */
        }
        uint64_t dims[2] = {R, C};
        jdai_value* v = jdai_new_ndarray(JDAI_DOUBLE, 2, dims, JDAI_COLMAJOR, 1, z);
        CHECK(v != NULL);
        CHECK(jdai_nd_is_complex(v) == 1);
        CHECK(jdai_nd_order(v) == JDAI_COLMAJOR);

        jdai_save_options o;
        jdai_save_options_init(&o);
        o.format = JDAI_BJDATA;
        size_t n = 0;
        void* b = jdai_save_buffer(v, &o, &n);
        CHECK(b != NULL && n > 0);

        jdai_value* back = b != NULL ? jdai_load_buffer(b, n, JDAI_BJDATA, 0) : NULL;
        jdai_free_buffer(b);
        CHECK(back != NULL);

        CHECK(jdai_nd_is_complex(back) == 1);
        CHECK(jdai_nd_dtype(back) == JDAI_DOUBLE);
        CHECK(jdai_nd_order(back) == JDAI_COLMAJOR);
        uint64_t bdims[2] = {0, 0};
        jdai_nd_dims(back, bdims);
        CHECK(bdims[0] == R && bdims[1] == C);

        size_t bytes = 0;
        const double* p = (const double*)jdai_nd_data(back, &bytes);
        CHECK(p != NULL);
        CHECK(bytes == sizeof z);
        for (int k = 0; k < R * C * 2; k++) {
            CHECK(p[k] == z[k]);
        }
        jdai_free(v);
        jdai_free(back);
    }

    if (failures == 0) {
        printf("test_dlpack_c: all checks passed\n");
        return 0;
    }
    printf("test_dlpack_c: %d failure(s)\n", failures);
    return 1;
}