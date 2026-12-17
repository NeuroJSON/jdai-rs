/* Copyright (c) 2026 Qianqian Fang. All rights reserved.
 * Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt. */

/* jdai from C through JData, the C interface as one struct: build a document, write it as JSON
 * text, BJData bytes and a compressed .pmat file, read it back, and find values by member name,
 * JSON-Mmap path or JSON Pointer. Builds as C99; with C11, JDAI_VAL(x) makes a value of x's type. */

#include <stdio.h>
#include <string.h>

#include "jdai/jdai.h"

int main(void) {
    double affine[4][4] = {{1, 0, 0, -90}, {0, 1, 0, -126}, {0, 0, 1, -72}, {0, 0, 0, 1}};
    float volume[32][32][16];
    uint64_t vdims[3] = {32, 32, 16};
    jdai_value* doc;
    jdai_value* subject;
    jdai_value* tags;
    jdai_value* back;
    const jdai_value* a;
    jdai_save_options o;
    char* text;
    int i, j, k, same;

    for (i = 0; i < 32; ++i) {
        for (j = 0; j < 32; ++j) {
            for (k = 0; k < 16; ++k) {
                volume[i][j][k] = (float)(0.01 * i + 0.1 * j + k);
            }
        }
    }

    /* build: objects and arrays take ownership of what is set or appended into them */
    doc = JData.object();
    subject = JData.object();
    tags = JData.array();
    JData.set(doc, "name", JData.string("scan"));
    JData.set(subject, "id", JData.string("s01"));
    JData.set(subject, "age", JData.integer(31));
    JData.set(doc, "subject", subject);
    JData.append(tags, JData.string("T1"));
    JData.append(tags, JData.string("MNI"));
    JData.set(doc, "tags", tags);
    JData.set(doc, "affine", JData.matrix(JDAI_DOUBLE, 4, 4, affine));              /* a typed 4x4 */
    JData.set(doc, "volume", JData.ndarray(JDAI_SINGLE, 3, vdims, JDAI_ROWMAJOR, 0, volume));
#if defined(JDAI_VAL)
    JData.set(doc, "runs", JDAI_VAL(3));                                             /* C11: an int32 */
    JData.set(doc, "tr", JDAI_VAL(2.5));
#else
    JData.set(doc, "runs", JData.typed_number(JDAI_INT32, 3));
    JData.set(doc, "tr", JData.number(2.5));
#endif

    /* read: by member name, JSON-Mmap path or JSON Pointer */
    printf("%s, subject %s aged %lld\n", JData.as_string(JData.get(doc, "name"), NULL),
           JData.as_string(JData.get(doc, "$.subject.id"), NULL), (long long)JData.as_int64(JData.get(doc, "/subject/age")));
    a = JData.get(doc, "affine");
    printf("affine: %d-D, element (0, 3) = %g\n", (int)JData.ndim(a), ((const double*)JData.data(a, NULL))[3]);

    /* JSON text */
    text = JData.dumps(JData.get(doc, "subject"), 2);
    printf("%s\n", text);
    JData.release_buffer(text);

    /* a compressed .pmat file (BJData with a JSON-Mmap table), and back */
    o = JData.options();
    o.compression = "zstd";
    o.shuffle = -1;                                                                 /* by the element size */

    if (JData.save_with("hello.pmat", doc, &o) != 0) {
        fprintf(stderr, "save: %s\n", JData.error());
        return 1;
    }

    back = JData.load("hello.pmat");

    if (!back) {
        fprintf(stderr, "load: %s\n", JData.error());
        return 1;
    }

    same = JData.equal(back, doc);
    printf("read back the same: %s; %u members\n", same ? "yes" : "no", (unsigned)JData.size(back));

    /* errors: NULL or a negative result, and JData.error() says why */
    if (!JData.get(back, "missing")) {
        printf("error: %s\n", JData.error());
    }

    JData.release(back);
    JData.release(doc);
    return same ? 0 : 1;
}
