// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Test harness: `lz4enc <input> <hc_level> <output.lz>` writes one raw LZ4
//! block so the C decoder can check it.

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: lz4enc <input> <hc_level> <output.lz>");
        std::process::exit(2);
    }
    let inp = std::fs::read(&args[1]).unwrap_or_else(|e| panic!("{}: {}", args[1], e));
    let level: i32 = args[2].parse().expect("hc_level must be an integer");
    let block = jdai_codecs::lz4_compress(&inp, level).expect("lz4_compress failed");
    std::fs::write(&args[3], &block).unwrap_or_else(|e| panic!("{}: {}", args[3], e));
    eprintln!(
        "level {} -> {} bytes from {}",
        level,
        block.len(),
        inp.len()
    );
}
