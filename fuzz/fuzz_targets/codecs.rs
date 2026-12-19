// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Any bytes through each decoder (the first byte picks it), with a 1 MiB
//! output limit: corrupt or hostile streams must be an error, never a panic or
//! an allocation past the limit.

#![no_main]

use jdai_codecs as c;
use libfuzzer_sys::fuzz_target;

const LIMIT: usize = 1 << 20;

fuzz_target!(|data: &[u8]| {
    let Some((&sel, p)) = data.split_first() else {
        return;
    };
    let _ = match sel % 7 {
        0 => c::inflate_raw(p, LIMIT),
        1 => c::lz4_decompress(p, 0, LIMIT),
        2 => c::zstd_decompress(p, LIMIT),
        3 => c::lzma_decompress(p, LIMIT),
        4 => c::lzip_decompress(p, LIMIT),
        5 => c::base64::decode(p),
        _ => c::xz_decompress(p, LIMIT),
    };
});
