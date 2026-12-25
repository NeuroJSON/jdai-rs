// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Cross-validation against the C++ jdai: the golden files the probe in
//! `xval/xval_probe.cpp` writes from a libjdai build live in
//! `tests/reference/xval`, or in the directory named by `JDAI_XVAL_DIR` when
//! that is set. The test inflates every C++ stream with the Rust inflater,
//! checks the Rust streams are byte-identical to the C++ ones, and — only
//! when `JDAI_XVAL_DIR` names the directory — writes the Rust streams back
//! out for the C++ side to check.

use jdai_codecs::{base64, deflate_raw, inflate_raw, shuffle, streams};
use std::fs;
use std::path::Path;

fn xval_dir() -> Option<std::path::PathBuf> {
    if let Ok(d) = std::env::var("JDAI_XVAL_DIR") {
        return Some(std::path::PathBuf::from(d));
    }

    // the goldens committed with the crate: the cross-validation runs without
    // a C++ build
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/reference/xval");
    dir.exists().then_some(dir)
}

/// Whether the Rust streams are written back out for the C++ side: only when
/// `JDAI_XVAL_DIR` names the directory, so the committed goldens stay as they
/// are.
fn xval_export() -> bool {
    std::env::var("JDAI_XVAL_DIR").is_ok()
}

fn read_file(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|e| panic!("reading {}: {}", path.display(), e))
}

fn write_file(path: &Path, data: &[u8]) {
    fs::write(path, data).unwrap_or_else(|e| panic!("writing {}: {}", path.display(), e));
}

#[test]
fn cpp_streams_inflate_and_rust_streams_are_written() {
    let dir = match xval_dir() {
        Some(d) => d,
        None => {
            eprintln!("no cross-validation goldens; skipping the C++ cross-validation");
            return;
        }
    };
    let cases = [
        "empty", "aaa", "ramp", "text", "rand", "zeros", "mod251", "huge",
    ];
    let mut checked = 0;

    for name in cases {
        let input = read_file(&dir.join(format!("{}.in", name)));
        for level in 0..=9i32 {
            // the C++ stream must inflate to the input with the Rust inflater
            let cpp = read_file(&dir.join(format!("{}.L{}.cpp", name, level)));
            let back = inflate_raw(&cpp, 0)
                .unwrap_or_else(|e| panic!("inflating {} L{} from C++: {}", name, level, e));
            assert_eq!(
                back, input,
                "{} L{}: C++ stream inflates differently",
                name, level
            );

            // the Rust stream goes out for the C++ side to check, and its
            // own round trip must hold here too
            let mut mine = Vec::new();
            deflate_raw(&input, level, true, &mut mine, 3);
            if xval_export() {
                write_file(&dir.join(format!("{}.L{}.rs", name, level)), &mine);
            }
            let back2 = inflate_raw(&mine, 0)
                .unwrap_or_else(|e| panic!("rust round trip {} L{}: {}", name, level, e));
            assert_eq!(back2, input, "{} L{}: rust round trip", name, level);
            checked += 1;
        }
    }
    assert!(checked >= cases.len() * 10);
}
#[test]
fn base64_matches_cpp_goldens() {
    let dir = match xval_dir() {
        Some(d) => d,
        None => return,
    };
    for name in ["empty", "one", "two", "three", "text", "rand"] {
        let data = read_file(&dir.join(format!("{}.bin", name)));
        for mode in 1..=3 {
            let cpp = read_file(&dir.join(format!("b64.{}.m{}.cpp", name, mode)));
            let mine = base64::encode(&data, mode);
            assert_eq!(mine, cpp, "base64 {} mode {}", name, mode);
            if !data.is_empty() {
                // the C++ stream must decode with the Rust decoder too
                assert_eq!(
                    base64::decode(&cpp).unwrap(),
                    data,
                    "decode {} mode {}",
                    name,
                    mode
                );
            }
        }
    }
}

#[test]
fn zlib_gzip_match_cpp_goldens() {
    let dir = match xval_dir() {
        Some(d) => d,
        None => return,
    };
    let cases = [
        "empty", "aaa", "ramp", "text", "rand", "zeros", "mod251", "huge",
    ];
    let o = streams::ParallelOptions::default();
    for name in cases {
        let input = read_file(&dir.join(format!("{}.in", name)));

        // zlib: the C++ stream decodes with the Rust decoder, and the Rust
        // stream is byte-identical to the C++ one (the block split depends on
        // the size alone)
        let cpp = read_file(&dir.join(format!("{}.zlib.cpp", name)));
        assert_eq!(
            streams::zlib_decompress(&cpp, 0)
                .unwrap_or_else(|e| panic!("zlib {} from C++: {}", name, e)),
            input,
            "{}: C++ zlib stream decodes differently",
            name
        );
        let mine = streams::zlib_compress(&input, &o);
        assert_eq!(mine, cpp, "{}: Rust zlib stream differs from C++", name);
        if xval_export() {
            write_file(&dir.join(format!("{}.zlib.rs", name)), &mine);
        }
        assert_eq!(
            streams::zlib_decompress(&mine, 0).unwrap(),
            input,
            "{}: rust zlib round trip",
            name
        );

        // gzip: the same, with the CRC-32 and size trailer
        let cpp = read_file(&dir.join(format!("{}.gzip.cpp", name)));
        assert_eq!(
            streams::gzip_decompress(&cpp, 0)
                .unwrap_or_else(|e| panic!("gzip {} from C++: {}", name, e)),
            input,
            "{}: C++ gzip stream decodes differently",
            name
        );
        let mine = streams::gzip_compress(&input, &o);
        assert_eq!(mine, cpp, "{}: Rust gzip stream differs from C++", name);
        if xval_export() {
            write_file(&dir.join(format!("{}.gzip.rs", name)), &mine);
        }
        assert_eq!(
            streams::gzip_decompress(&mine, 0).unwrap(),
            input,
            "{}: rust gzip round trip",
            name
        );
    }
}

/// Blocks whose short matches hardly pay (searched less after the first one, at
/// levels 2 and 3) between blocks that compress well: the sizes and FNV-1a
/// hashes of the C++ streams.
#[test]
fn zstd_poor_blocks_match_cpp() {
    let mut s = 12345u32;
    let x: Vec<u8> = (0..3usize << 20)
        .map(|k| {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            match (k >> 18) % 3 {
                0 => ((s >> 16) & 63) as u8,
                1 => (k >> 6) as u8,
                _ if k % 7 < 5 => ((k >> 9) * 37 + k % 7) as u8,
                _ => (s >> 16) as u8,
            }
        })
        .collect();

    for (level, size, hash) in [
        (1, 1836365, 0xc4c0_5cb4_fc13_aa0f),
        (2, 1188741, 0xcf9e_188a_ab88_a411),
        (3, 1241984, 0xc70a_f1ea_b118_dedc),
        (4, 1276053, 0xa1da_5259_805c_2da1),
        (5, 1277197, 0x262c_5159_89d8_3e78),
    ] {
        let z = jdai_codecs::zstd_compress(&x, level);
        let fnv = z.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
        });
        assert_eq!((z.len(), fnv), (size, hash), "level {level}");
        assert!(jdai_codecs::zstd_decompress(&z, 0).unwrap() == x);
    }
}

#[test]
fn zstd_matches_cpp_goldens() {
    let dir = match xval_dir() {
        Some(d) => d,
        None => return,
    };
    let cases = [
        "empty", "aaa", "ramp", "text", "rand", "zeros", "mod251", "huge",
    ];
    let mut checked = 0;

    for name in cases {
        let input = read_file(&dir.join(format!("{}.in", name)));
        for level in 1..=19i32 {
            // the C++ stream must decode to the input with the Rust decoder
            let cpp = read_file(&dir.join(format!("{}.zL{}.cpp", name, level)));
            let back = jdai_codecs::zstd_decompress(&cpp, 0)
                .unwrap_or_else(|e| panic!("zstd-decoding {} L{} from C++: {}", name, level, e));
            assert_eq!(
                back, input,
                "{} L{}: C++ stream decodes differently",
                name, level
            );

            // the Rust stream goes out for the C++ side to check, must decode
            // with the Rust decoder too, and is byte-identical to the C++ one
            // (the split and the encoder are deterministic in the size and
            // level alone)
            let mine = jdai_codecs::zstd_compress(&input, level);
            if xval_export() {
                write_file(&dir.join(format!("{}.zL{}.rs", name, level)), &mine);
            }
            let back2 = jdai_codecs::zstd_decompress(&mine, 0)
                .unwrap_or_else(|e| panic!("rust zstd round trip {} L{}: {}", name, level, e));
            assert_eq!(back2, input, "{} L{}: rust round trip", name, level);
            assert_eq!(
                mine, cpp,
                "{} L{}: Rust stream differs from C++",
                name, level
            );
            checked += 1;
        }
    }
    assert!(checked >= cases.len() * 19);
}

#[test]
fn shuffle_matches_cpp_goldens() {
    let dir = match xval_dir() {
        Some(d) => d,
        None => return,
    };
    for es in [1usize, 2, 4, 8] {
        for count in [0usize, 1, 999, 70000] {
            let tag = format!("shuf_e{}_c{}", es, count);
            let data = read_file(&dir.join(format!("{}.in", tag)));
            let cpp = read_file(&dir.join(format!("{}.shuf.cpp", tag)));
            let mut mine = vec![0u8; data.len()];
            shuffle::shuffle_bytes(&data, &mut mine, count, es);
            assert_eq!(mine, cpp, "shuffle {}", tag);
            let mut back = vec![0u8; data.len()];
            shuffle::unshuffle_bytes(&cpp, &mut back, count, es);
            assert_eq!(back, data, "unshuffle {} (C++ stream)", tag);
        }
    }
}

#[test]
fn lz4_matches_cpp_goldens() {
    let dir = match xval_dir() {
        Some(d) => d,
        None => return,
    };
    let cases = [
        "empty", "ramp", "text", "rand", "zeros", "aaa", "mod251", "huge",
    ];
    let levels = [0i32, 8, 9, 10, 11, 12];
    let mut checked = 0;

    for name in cases {
        let input = read_file(&dir.join(format!("{}.in", name)));
        for level in levels {
            // the C++ side has no golden for the empty input at the HC levels:
            // the bundled LZ4HC segfaults there (the zmat toolbox refuses the
            // empty input for every method as well); the Rust coder handles it
            if input.is_empty() && level > 0 {
                continue;
            }

            let tag = format!("{}.lzL{}", name, level);

            // the C++ block must decode to the input with the Rust decoder
            let cpp = read_file(&dir.join(format!("{}.cpp", tag)));
            let back = jdai_codecs::lz4_decompress(&cpp, input.len(), 0)
                .unwrap_or_else(|e| panic!("lz4-decoding {} from C++: {}", tag, e));
            assert_eq!(back, input, "{}: C++ block decodes differently", tag);

            // the Rust block must round trip, decode into place at the exact
            // size, and be byte-identical to the C++ one: both encoders are
            // deterministic in the input and the level alone
            let mine = jdai_codecs::lz4_compress(&input, level)
                .unwrap_or_else(|e| panic!("{}: {}", tag, e));
            if xval_export() {
                write_file(&dir.join(format!("{}.rs", tag)), &mine);
            }
            let back2 = jdai_codecs::lz4_decompress(&mine, input.len(), 0)
                .unwrap_or_else(|e| panic!("rust lz4 round trip {}: {}", tag, e));
            assert_eq!(back2, input, "{}: rust round trip", tag);
            let mut into = vec![0u8; input.len()];
            assert!(
                jdai_codecs::lz4_decompress_into(&mine, &mut into, input.len()),
                "{}: decompress_into failed",
                tag
            );
            assert_eq!(into, input, "{}: decompress_into content", tag);
            assert_eq!(mine, cpp, "{}: Rust block differs from C++", tag);
            checked += 1;
        }
    }
    // the empty input has no HC goldens: 8 cases * 6 levels - 5
    assert!(checked >= cases.len() * levels.len() - 5);
}

/// The `.lzip` streams match the C++ goldens byte for byte, at the levels from 5
/// up where both jdai's use the optimal parser (below that the C++ fast match
/// finder differs, though any jdai reads the stream back). The goldens are the
/// `lzip_compress` of the case inputs the xval probe writes; the empty input has
/// none, as the zmat toolbox refuses it there too.
#[test]
fn lzip_matches_cpp_goldens() {
    let dir = match xval_dir() {
        Some(d) => d,
        None => return,
    };
    let cases = ["ramp", "text", "rand", "zeros", "aaa", "mod251", "huge"];
    let levels = [5i32, 6, 7, 8, 9];
    let mut checked = 0;

    for name in cases {
        let input = read_file(&dir.join(format!("{}.in", name)));
        for level in levels {
            let tag = format!("{}.lpL{}", name, level);

            // the C++ stream must inflate to the input with the Rust decoder
            let cpp = read_file(&dir.join(format!("{}.cpp", tag)));
            let back = jdai_codecs::lzip_decompress(&cpp, input.len())
                .unwrap_or_else(|e| panic!("lzip-decoding {} from C++: {}", tag, e));
            assert_eq!(back, input, "{}: C++ stream inflates differently", tag);

            // the Rust stream must round trip and be byte-identical to the C++
            // one: at these levels both encoders are deterministic in the input
            // and the level alone
            let mine = jdai_codecs::lzip_compress(&input, level)
                .unwrap_or_else(|e| panic!("{}: {}", tag, e));
            if xval_export() {
                write_file(&dir.join(format!("{}.rs", tag)), &mine);
            }
            let back2 = jdai_codecs::lzip_decompress(&mine, input.len())
                .unwrap_or_else(|e| panic!("rust lzip round trip {}: {}", tag, e));
            assert_eq!(back2, input, "{}: rust round trip", tag);
            assert_eq!(mine, cpp, "{}: Rust stream differs from C++", tag);
            checked += 1;
        }
    }
    assert_eq!(checked, cases.len() * levels.len());
}
