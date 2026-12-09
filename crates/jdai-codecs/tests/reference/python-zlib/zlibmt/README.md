# zlibmt streams decoded by Python's zlib

Copyright (c) 2026 Qianqian Fang. All rights reserved.
Proprietary and confidential; see LICENSE in the repository root.

Evidence for docs/spec/pmat.md section 4.2 (2026-11-22): mima's zlibmt streams (blocks of
`zlibmt_block_bytes`, each ending with a full flush, joined into one zlib stream with one
Adler-32) are ordinary zlib streams. `make_streams.cpp` writes streams of three 3 MB inputs at
levels 0, 1, 6 and 9; `check_streams.py` decodes them with Python's `zlib` module (Python
3.10.12, zlib 1.2.11; zlib license, OSI-approved) run as a black box (`pyref -I`), and
compares with the inputs. `results.txt`: all 12 equal. The binary streams are not kept (they
are rebuilt by the script); `tests/unit/test_codec.cpp` (`zlibmt_step1`) checks the same
properties without Python.
