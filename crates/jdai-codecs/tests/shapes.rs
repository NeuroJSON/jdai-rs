// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Round trips of data shaped to reach the encoders' less common paths: a literal
//! run of one byte (RLE literals), incompressible bytes (raw literals), more than
//! 128 distinct symbols with a skewed distribution (Huffman weights written raw),
//! more than 32512 sequences in a block (the long sequence count), short and long
//! literal sections, at levels of every strategy of zstd, lz4hc and zlib.

use jdai_codecs::zmat::{compress, decompress, Options};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn shapes() -> Vec<(&'static str, Vec<u8>)> {
    let mut r = Rng(0x1234_5678_9abc_def1);
    let random: Vec<u8> = (0..70_000).map(|_| r.next() as u8).collect();
    // one byte repeated, broken by a few others: literal sections of a single value
    let mut rle = vec![b'a'; 5000];
    for k in (0..5000).step_by(97) {
        rle[k] = b'b' + (k % 3) as u8;
    }
    // 200 distinct symbols, skewed: Huffman weights for more than 128 symbols
    let skewed: Vec<u8> = (0..60_000)
        .map(|_| {
            let x = r.next() % 1000;
            if x < 700 {
                (x % 8) as u8
            } else {
                (8 + x % 192) as u8
            }
        })
        .collect();
    // short repeats with small changes: very many sequences in one block
    let mut seqs = Vec::with_capacity(400_000);
    while seqs.len() < 400_000 {
        let v = (r.next() % 7) as u8;
        seqs.extend_from_slice(&[v, v + 1, v + 2, v, v + 1, v + 2, b'x' + v]);
    }
    // a long literal run between matches, and text
    let mut lits = random[..6000].to_vec();
    lits.extend_from_slice(&random[..6000]);
    let text: Vec<u8> = (0..20_000)
        .flat_map(|k| format!("line {} of {} ", k % 37, k).into_bytes())
        .collect();
    vec![
        ("empty", Vec::new()),
        ("one", vec![7]),
        ("random", random),
        ("rle", rle),
        ("zeros", vec![0u8; 100_000]),
        ("skewed", skewed),
        ("seqs", seqs),
        ("lits", lits),
        ("text", text),
    ]
}

#[test]
fn shaped_data_round_trips_at_each_strategy() {
    let o = Options::default();
    for (name, data) in shapes() {
        for (method, levels) in [
            // (representative levels: each strategy and the ends; 12 s for all in debug)
            ("zstd", vec![-1, 1, 3, 5, 8, 12, 16, 19]),
            ("lz4hc", vec![1, 4, 9, 12]),
            ("lz4", vec![0]),
            ("zlib", vec![0, 1, 6, 9]),
            ("gzip", vec![1, 9]),
        ] {
            for level in levels {
                let z = compress(method, &data, level, &o)
                    .unwrap_or_else(|e| panic!("{method} {level} {name}: {e}"));
                let d = Options {
                    expected: data.len(),
                    ..Default::default()
                };
                let back = decompress(method, &z, &d)
                    .unwrap_or_else(|e| panic!("{method} {level} {name}: {e}"));
                assert!(back == data, "{method} level {level}: {name} differs");
            }
        }
    }
}
