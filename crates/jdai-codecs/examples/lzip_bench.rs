// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! lzip compression benchmark: `lzip_bench [level] [iters]`.
//!
//! Compresses a 1M-int32 mix and 2M zeros with `lzip_compress` and times it, the
//! two shapes jdai's C++ `lzip_compress` was measured against (the Rust encoder
//! runs the optimal parser at every level, so it is the slower of the two). Used
//! to profile where the time goes before any change; not a correctness test.

use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let level: i32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(6);
    let iters: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);

    // 1M int32: a smooth run every third value, an LCG elsewhere, so the match
    // finder has both repeats and noise to work on
    let mut data1: Vec<u8> = Vec::with_capacity(1_000_000 * 4);
    let mut state = 12345u32;
    for i in 0..1_000_000u32 {
        state = state.wrapping_mul(1103515245).wrapping_add(12345);
        let v = if i % 3 == 0 {
            (i % 251) as i32
        } else {
            (state >> 8) as i32
        };
        data1.extend_from_slice(&v.to_le_bytes());
    }
    // 2M zeros: the most compressible shape, where the match finder's cost shows
    let data2 = vec![0u8; 2_000_000 * 4];

    for (name, data) in [("1M int32", &data1), ("2M zeros", &data2)] {
        let t = Instant::now();
        let mut n = 0;
        for _ in 0..iters {
            let c = jdai_codecs::lzip_compress(data, level).expect("lzip_compress failed");
            n = c.len();
        }
        let el = t.elapsed().as_secs_f64();
        println!(
            "{name} level {level}: {el:.3} s -> {n} bytes over {iters} iter(s) ({:.1} MB/s)",
            data.len() as f64 / (1024.0 * 1024.0) * iters as f64 / el
        );
    }
}
