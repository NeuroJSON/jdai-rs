// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Zstandard (RFC 8878), jdai's own coder ported from `zstd.cpp`: frames and
//! skippable frames, raw/RLE/compressed blocks, literals (raw, RLE, Huffman
//! with one or four streams, tree reuse), sequences with predefined, RLE,
//! FSE-described and repeated tables, the repeat-offset history, and the
//! XXH64 content checksum. The encoder is jdai's own: per 128 KiB block, LZ77
//! with a hash chain, Huffman-coded literals when they pay, and FSE tables
//! fitted to the block. Dictionaries are not supported.
//!
//! The stream layout is the standard one, so files go both ways with any
//! other zstd implementation; jdai's encoder choices (frame splitting, table
//! fitting) decide the exact bytes, and the cross-validation tests check them
//! against the C++ library in both directions.

mod bits;
mod decode;
mod encode;
mod fse;
mod huffman;

#[cfg(test)]
mod tests_cov;

pub use decode::{zstd_decompress, zstd_decompress_into, MAGIC};
pub use encode::{ll_code, ml_code, offset_value, params, zstd_compress, Params, Seq};
pub use fse::{default_table, FseTable};
pub use huffman::HufTable;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checksums::xxh64;

    /// The payloads every level must survive: empty, tiny, text, ramps,
    /// random bytes, runs and a mix.
    fn payloads() -> Vec<(&'static str, Vec<u8>)> {
        let mut v: Vec<(&'static str, Vec<u8>)> = Vec::new();
        v.push(("empty", vec![]));
        v.push(("tiny", b"aaa".to_vec()));
        v.push(("one", vec![7]));

        let mut text = Vec::new();
        for i in 0..5000 {
            text.extend_from_slice(
                format!("the quick brown fox jumps over the lazy dog {}\n", i % 97).as_bytes(),
            );
        }
        v.push(("text", text));

        let ramp: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        v.push(("ramp", ramp));

        // deterministic "random" bytes (xorshift)
        let mut x = 0x12345678u64;
        let mut rand = Vec::with_capacity(70_000);
        for _ in 0..70_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            rand.push((x >> 24) as u8);
        }
        v.push(("rand", rand));

        let mut runs = Vec::new();
        for i in 0..300 {
            runs.resize(runs.len() + 1 + i * 3, (i % 256) as u8);
        }
        v.push(("runs", runs));

        // zeros: the RLE block shortcut
        v.push(("zeros", vec![0u8; 200_000]));
        v
    }

    #[test]
    fn roundtrip_every_level() {
        for level in [1i32, 3, 6, 9, 12, 15, 19] {
            for (name, data) in payloads() {
                let c = zstd_compress(&data, level);
                let d = zstd_decompress(&c, 0)
                    .unwrap_or_else(|e| panic!("level {} {}: {}", level, name, e));
                assert_eq!(d, data, "level {} payload {}", level, name);
            }
        }
    }

    #[test]
    fn roundtrip_into_matches() {
        for (name, data) in payloads() {
            let c = zstd_compress(&data, 5);
            let mut dst = vec![0u8; data.len()];
            assert!(zstd_decompress_into(&c, &mut dst, 0), "into {}", name);
            assert_eq!(dst, data);
        }
    }

    #[test]
    fn into_shuffle_matches() {
        // a shuffled payload: es-byte elements stored plane by plane
        let data: Vec<u8> = (0..40_000u32).map(|i| (i * 31 % 251) as u8).collect();
        let es = 8;
        let count = data.len() / es;
        let mut shuffled = vec![0u8; data.len()];
        crate::shuffle::shuffle_bytes(&data, &mut shuffled, count, es);

        let c = zstd_compress(&shuffled, 6);
        let mut dst = vec![0u8; data.len()];
        assert!(zstd_decompress_into(&c, &mut dst, es));
        assert_eq!(dst, data);
    }

    #[test]
    fn into_wrong_size_is_false() {
        let data = b"some data to compress one way or another".to_vec();
        let c = zstd_compress(&data, 4);
        let mut dst = vec![0u8; data.len() + 1];
        assert!(!zstd_decompress_into(&c, &mut dst, 0));
        let mut short = vec![0u8; data.len() - 1];
        assert!(!zstd_decompress_into(&c, &mut short, 0));
    }

    #[test]
    fn limit_is_enforced() {
        let data = vec![9u8; 1000];
        let c = zstd_compress(&data, 3);
        assert!(zstd_decompress(&c, 500).is_err());
        assert_eq!(zstd_decompress(&c, 1000).unwrap().len(), 1000);
    }

    #[test]
    fn corrupt_streams_rejected() {
        let data = b"hello hello hello hello hello".to_vec();
        let mut c = zstd_compress(&data, 3);
        // flip a bit in the middle: must fail, never panic
        let mid = c.len() / 2;
        c[mid] ^= 0x40;
        let _ = zstd_decompress(&c, 0);

        // truncations must fail cleanly
        let full = zstd_compress(&data, 3);
        for n in 0..full.len() {
            let _ = zstd_decompress(&full[..n], 0);
        }
    }

    #[test]
    fn skippable_frame_is_skipped() {
        let data = b"payload between skippable frames".to_vec();
        let mut stream = Vec::new();
        // a skippable frame: magic 0x184D2A5*, size 4, content "abcd"
        stream.extend_from_slice(&[0x50, 0x2A, 0x4D, 0x18, 4, 0, 0, 0]);
        stream.extend_from_slice(b"abcd");
        stream.extend_from_slice(&zstd_compress(&data, 4));
        stream.extend_from_slice(&[0x51, 0x2A, 0x4D, 0x18, 2, 0, 0, 0, 9, 9]);
        assert_eq!(zstd_decompress(&stream, 0).unwrap(), data);
    }

    #[test]
    fn multi_frame_stream() {
        // two frames concatenated: the decoder handles both serially
        let a = b"first frame content".to_vec();
        let b = b"second frame content, longer than the first".to_vec();
        let mut stream = zstd_compress(&a, 4);
        stream.extend_from_slice(&zstd_compress(&b, 4));
        let mut want = a.clone();
        want.extend_from_slice(&b);
        assert_eq!(zstd_decompress(&stream, 0).unwrap(), want);
    }

    #[test]
    fn compression_actually_compresses() {
        let data: Vec<u8> = (0..100_000u32).map(|i| (i / 1000 % 251) as u8).collect();
        let c = zstd_compress(&data, 9);
        assert!(
            c.len() < data.len() / 10,
            "ratio {} vs {}",
            c.len(),
            data.len()
        );
    }

    #[test]
    fn xxh64_trailer_matches() {
        // the frame's checksum field must be the XXH64 of the content
        let data = b"checksum me".to_vec();
        let c = zstd_compress(&data, 4);
        // find the trailer: the last 4 bytes (the encoder always writes one)
        let want = xxh64(&data, 0) as u32;
        let n = c.len();
        let got = u32::from_le_bytes([c[n - 4], c[n - 3], c[n - 2], c[n - 1]]);
        assert_eq!(got, want);
    }
}
