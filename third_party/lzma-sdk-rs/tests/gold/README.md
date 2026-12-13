# Gold vectors for differential testing

Each gold case proves `lzma_sdk_rs::encode(input, props)` is **byte-identical** to
the C `LzmaEnc_MemEncode` reference. The harness lives in
[`tests/differential.rs`](../differential.rs). This is "Method B" of
[`docs/comparing-against-the-c-oracle.md`](../../docs/comparing-against-the-c-oracle.md)
— the offline path for environments without a C compiler.

## Layout

- `manifest.tsv` — one case per line, tab-separated: `name<TAB>level<TAB>reduce_size`.
  Lines starting with `#` are ignored. CHD uses `level = 8` and
  `reduce_size = hunk_bytes`.
- `<name>.in` — the raw input bytes.
- `<name>.lzma` — the expected raw LZMA stream (no 13-byte header, no end marker),
  i.e. the exact output of `LzmaEnc_MemEncode(..., writeEndMark = 0, ...)`.

Example `manifest.tsv`:

```
# name        level   reduce_size
zeros_4k      8       4096
text_64k      8       65536
chd_hunk_19584 8      19584
```

## Generating vectors with the C reference

Get the 7-zip LZMA SDK 23.01 (it is **not** vendored in this repo — see the doc
linked above; e.g. an external `../mame/3rdparty/lzma/C/` checkout). Compile a
small generator against it — single-threaded build, so define `Z7_ST`:

```c
/* gen_gold.c — emit dst[0..dlen] for a given src + (level, reduceSize) */
#include "LzmaEnc.h"
/* link: LzmaEnc.c LzFind.c LzmaDec.c CpuArch.c Alloc.c LzFindOpt.c */

CLzmaEncProps props;
LzmaEncProps_Init(&props);
props.level = 8;
props.reduceSize = srclen;          /* == hunk size for CHD */
LzmaEncProps_Normalize(&props);

CLzmaEncHandle e = LzmaEnc_Create(&g_Alloc);
LzmaEnc_SetProps(e, &props);
SizeT dlen = cap;
LzmaEnc_MemEncode(e, dst, &dlen, src, srclen,
                  /*writeEndMark=*/0, NULL, &g_Alloc, &g_Alloc);
/* write dst[0..dlen] to <name>.lzma */
```

Build with `Z7_ST` defined so the `LzFindMt.*` multithread paths are excluded
(those are not part of this port).

## Suggested corpus

- all-zeros (max run-length / rep behavior)
- repetitive text (matches everywhere)
- a real executable (mixed literals/matches)
- random / incompressible data (literal-dominated)
- dumped real CHD hunks at the sizes CHD uses: 4096, 19584, 65536, …

Commit small vectors; for large ones, document how to regenerate them rather than
storing them.
