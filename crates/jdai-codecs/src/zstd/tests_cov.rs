// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Coverage tests: Huffman-literal streams (the payloads of the other tests
//! compress to almost pure matches, so their literal sections stay raw or RLE)
//! and hand-built frames that reach each rejection path of the decoder.

use super::bits::{put_le, BackWriter};
use super::{zstd_compress, zstd_decompress, zstd_decompress_into};

/// Skewed-alphabet noise: 24 symbols with geometric frequencies, chosen by
/// xorshift. Matches stay rare and the literals are numerous and compressible,
/// so the encoder codes them with Huffman — one stream under 1024 literals,
/// four streams at or above.
fn skewed_noise(len: usize, seed: u64) -> Vec<u8> {
    let weights: Vec<u32> = (0..24u32).map(|i| 1u32 << (10 - i.min(10))).collect();
    let total: u32 = weights.iter().sum();
    let mut x = seed;
    let mut v = Vec::with_capacity(len);
    while v.len() < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let mut r = (x % total as u64) as u32;
        for (i, &w) in weights.iter().enumerate() {
            if r < w {
                v.push(i as u8);
                break;
            }
            r -= w;
        }
    }
    v
}

/// A 3-byte block header: last, type (0 raw, 1 RLE, 2 compressed), size.
fn blockhdr(last: bool, type_: u32, size: usize) -> Vec<u8> {
    let bh = (last as u32) | (type_ << 1) | ((size as u32) << 3);
    vec![bh as u8, (bh >> 8) as u8, (bh >> 16) as u8]
}

/// One frame around `body`: the magic, a header claiming `fcs` (the encoder's
/// own small-frame shape: fcs_flag 0, single, checksum), then the body.
fn frame_around(fcs: u8, body: &[u8]) -> Vec<u8> {
    let mut f = vec![0x28, 0xB5, 0x2F, 0xFD, 0x20, fcs];
    f.extend_from_slice(body);
    f
}

/// As [`frame_around`], but the header claims a content checksum (bit 2).
fn frame_checked(fcs: u8, body: &[u8]) -> Vec<u8> {
    let mut f = vec![0x28, 0xB5, 0x2F, 0xFD, 0x24, fcs];
    f.extend_from_slice(body);
    f
}

/// The literals-section type and size-format of the first compressed block of
/// a stream (the sequence streams are not walked — the first block's header is
/// enough to tell whether the encoder coded literals with Huffman).
fn first_literals_kind(c: &[u8]) -> Option<(u8, u8)> {
    let mut at = blocks_start(c)?;
    if at + 3 > c.len() {
        return None;
    }
    let bh = (c[at] as u32) | (c[at + 1] as u32) << 8 | (c[at + 2] as u32) << 16;
    at += 3;
    let type_ = (bh >> 1) & 3;
    if type_ != 2 {
        return Some((type_ as u8, 0));
    }
    if at >= c.len() {
        return None;
    }
    Some((2, (c[at] >> 2) & 3))
}

/// Where the first frame's blocks start: past the magic, the frame header
/// descriptor, the optional window descriptor and the content size.
fn blocks_start(c: &[u8]) -> Option<usize> {
    if c.len() < 5 {
        return None;
    }
    let fhd = c[4];
    let mut at = 5usize;
    if (fhd >> 5) & 1 == 0 {
        at += 1; // the window descriptor
    }
    at += [0usize, 1, 2, 4][(fhd & 3) as usize]; // the dictionary id
    at += match fhd >> 6 {
        0 => {
            if (fhd >> 5) & 1 == 1 {
                1
            } else {
                0
            }
        }
        1 => 2,
        2 => 4,
        _ => 8,
    };
    Some(at)
}

#[test]
fn huf_four_stream_literals_roundtrip() {
    // 300 KiB of skewed noise: each 128 KiB block carries far more than 1024
    // literals, so the encoder splits them over four Huffman streams
    let data = skewed_noise(300_000, 0xDEADBEEF);
    for level in [1i32, 5, 9, 19] {
        let c = zstd_compress(&data, level);
        let d = zstd_decompress(&c, 0).unwrap_or_else(|e| panic!("level {}: {}", level, e));
        assert_eq!(d, data, "level {}", level);
        let (t, sf) = first_literals_kind(&c).expect("a compressed block");
        assert_eq!(t, 2, "level {}: expected Huffman-coded literals", level);
        assert!(
            sf >= 2,
            "level {}: expected four-stream Huffman literals, sf {}",
            level,
            sf
        );
    }
}

#[test]
fn huf_one_stream_literals_roundtrip() {
    // a few hundred literals: above the 64-byte raw threshold, below the
    // 1024-byte four-stream one, so one Huffman stream with a 3-byte header
    let data = skewed_noise(600, 0x1234ABCD);
    for level in [1i32, 5, 12] {
        let c = zstd_compress(&data, level);
        let d = zstd_decompress(&c, 0).unwrap_or_else(|e| panic!("level {}: {}", level, e));
        assert_eq!(d, data, "level {}", level);
        let (t, sf) = first_literals_kind(&c).expect("a compressed block");
        assert_eq!(
            (t, sf),
            (2, 0),
            "level {}: expected one-stream Huffman literals",
            level
        );
    }
}

#[test]
fn huf_into_matches() {
    let data = skewed_noise(200_000, 0x77777777);
    let c = zstd_compress(&data, 6);
    let mut dst = vec![0u8; data.len()];
    assert!(zstd_decompress_into(&c, &mut dst, 0));
    assert_eq!(dst, data);
}

#[test]
fn hand_built_frames_decode() {
    // a raw block and an RLE block in one frame
    let mut body = blockhdr(false, 0, 5);
    body.extend_from_slice(b"hello");
    body.extend_from_slice(&blockhdr(true, 1, 4));
    body.push(b'x');
    assert_eq!(
        zstd_decompress(&frame_around(9, &body), 0).unwrap(),
        b"helloxxxx"
    );

    // a literals-only compressed block: RLE literals (type 1, sf 0, size 5),
    // no sequences
    let mut b = vec![1u8 | 5 << 3]; // type 1, sf 0, size 5
    b.push(b'q');
    b.push(0); // nseq = 0
    let mut body = blockhdr(true, 2, b.len());
    body.extend_from_slice(&b);
    assert_eq!(
        zstd_decompress(&frame_around(5, &body), 0).unwrap(),
        b"qqqqq"
    );

    // a Huffman-literals-only block: weights [1, 1] build a two-bit table
    // (symbols 0 and 1 at 2 bits, the implied symbol 2 at 1 bit); the stream
    // is eight 2-bit symbol-0 codes; the end mark makes it three bytes
    let mut bw = BackWriter::new();
    for _ in 0..8 {
        bw.put(0b00, 2);
    }
    bw.finish();
    let stream = bw.out.clone();
    assert_eq!(stream.len(), 3);
    // regen 8, comp 5 (two tree bytes + three stream bytes): the 24-bit
    // header value is 2 | (8 | 5 << 10) << 4
    let hdr: u64 = 2 | (8 | 5 << 10) << 4;
    let mut b = vec![hdr as u8, (hdr >> 8) as u8, (hdr >> 16) as u8];
    b.push(127 + 2); // direct tree description: two symbols follow
    b.push(0b0001_0001); // weights 1 and 1
    b.extend_from_slice(&stream);
    b.push(0); // nseq = 0
    let mut body = blockhdr(true, 2, b.len());
    body.extend_from_slice(&b);
    let out = zstd_decompress(&frame_around(8, &body), 0).unwrap();
    assert_eq!(out, vec![0u8; 8]);

    // a second block reusing the tree of the first (literals type 3)
    let mut b1 = vec![hdr as u8, (hdr >> 8) as u8, (hdr >> 16) as u8];
    b1.push(127 + 2);
    b1.push(0b0001_0001);
    b1.extend_from_slice(&stream);
    b1.push(0);
    let mut body = blockhdr(false, 2, b1.len());
    body.extend_from_slice(&b1);
    // the reuse header: type 3, sf 0, regen 8, comp 3 (the stream alone)
    let hdr2: u64 = 3 | (8 | 3 << 10) << 4;
    let mut b2 = vec![hdr2 as u8, (hdr2 >> 8) as u8, (hdr2 >> 16) as u8];
    b2.extend_from_slice(&stream);
    b2.push(0);
    body.extend_from_slice(&blockhdr(true, 2, b2.len()));
    body.extend_from_slice(&b2);
    let out = zstd_decompress(&frame_around(16, &body), 0).unwrap();
    assert_eq!(out, vec![0u8; 16]);
}

#[test]
fn rejects_malformed_frames() {
    let good = zstd_compress(b"a payload worth compressing somewhere", 3);

    // not a zstd frame at all
    let mut bad = good.clone();
    bad[0] ^= 0xFF;
    assert!(zstd_decompress(&bad, 0).is_err());

    // fewer than four bytes: a truncated frame
    assert!(zstd_decompress(&good[..3], 0).is_err());

    // a reserved frame header bit
    let mut bad = good.clone();
    bad[4] |= 8;
    assert!(zstd_decompress(&bad, 0).is_err());

    // a dictionary id: frames that need one are not supported
    let mut bad = vec![0x50, 0x2A, 0x4D, 0x18, 0x21, 7]; // did_flag 1
    bad.extend_from_slice(&good[6..]);
    assert!(zstd_decompress(&bad, 0).is_err());

    // a truncated frame header: the FCS runs past the end
    let bad = vec![0x50, 0x2A, 0x4D, 0x18, 0xC0, 0, 0, 0]; // fcs_flag 3 (8 bytes)
    assert!(zstd_decompress(&bad, 0).is_err());

    // a truncated skippable frame
    assert!(zstd_decompress(&[0x50, 0x2A, 0x4D, 0x18, 4], 0).is_err());
    let mut bad = vec![0x50, 0x2A, 0x4D, 0x18, 9, 0, 0, 0];
    bad.extend_from_slice(b"ab"); // the content is shorter than declared
    assert!(zstd_decompress(&bad, 0).is_err());

    // a reserved block type
    let f = frame_around(0, &blockhdr(true, 3, 0));
    assert!(zstd_decompress(&f, 0).is_err());

    // a block larger than 128 KiB
    let mut f = frame_around(4, &blockhdr(true, 1, 1 << 21));
    f.push(0);
    assert!(zstd_decompress(&f, 0).is_err());

    // a truncated RLE block
    let f = frame_around(4, &blockhdr(true, 1, 4));
    assert!(zstd_decompress(&f, 0).is_err());

    // a compressed block whose body runs past the stream
    let mut f = frame_around(4, &blockhdr(true, 2, 100));
    f.extend_from_slice(&[0; 3]);
    assert!(zstd_decompress(&f, 0).is_err());

    // the frame's content size does not match what the blocks decode to
    let mut body = blockhdr(true, 1, 4);
    body.push(b'z');
    let f = frame_around(99, &body);
    assert!(zstd_decompress(&f, 0).is_err());

    // a truncated content checksum (the header claims one)
    let mut body = blockhdr(true, 1, 4);
    body.push(b'w');
    let mut f = frame_checked(4, &body);
    put_le(&mut f, crate::checksums::xxh64(b"wwww", 0), 4);
    f.truncate(f.len() - 2);
    assert!(zstd_decompress(&f, 0).is_err());

    // a wrong content checksum
    let mut body = blockhdr(true, 1, 4);
    body.push(b'w');
    let mut f = frame_checked(4, &body);
    put_le(&mut f, crate::checksums::xxh64(b"wwww", 0), 4);
    *f.last_mut().unwrap() ^= 0xFF;
    assert!(zstd_decompress(&f, 0).is_err());

    // and the right one decodes
    let mut body = blockhdr(true, 1, 4);
    body.push(b'w');
    let mut f = frame_checked(4, &body);
    put_le(&mut f, crate::checksums::xxh64(b"wwww", 0), 4);
    assert_eq!(zstd_decompress(&f, 0).unwrap(), b"wwww");
}

#[test]
fn rejects_malformed_blocks() {
    // each case: one frame around one hand-built compressed block body
    let one = |body: &[u8]| {
        frame_around(0, &{
            let mut b = blockhdr(true, 2, body.len());
            b.extend_from_slice(body);
            b
        })
    };

    // an empty body: a missing literals section
    assert!(zstd_decompress(&one(&[]), 0).is_err());

    // a truncated literals header (sf 1 needs two bytes, sf 3 needs three)
    assert!(zstd_decompress(&one(&[0x04]), 0).is_err());
    assert!(zstd_decompress(&one(&[0x0C, 0]), 0).is_err());

    // literals larger than a block: sf 3 carries an 18-bit size
    let hdr: u64 = 3 << 2 | (0x3FFFF << 10) << 4; // raw, sf 3, regen 0x3FFFF
    let b = vec![hdr as u8, (hdr >> 8) as u8, (hdr >> 16) as u8];
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // truncated raw literals: the header promises more than the body holds
    let b = vec![5 << 4 | 1 << 2, 0]; // sf 1, type 0: size = (b0 >> 4) | b1 << 4 = 5
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // truncated RLE literals
    let b = vec![1 | 5 << 4]; // sf 1, type 1, size 5, no repeat byte follows
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // a truncated compressed-literals header
    assert!(zstd_decompress(&one(&[2]), 0).is_err());

    // compressed literals whose regen size exceeds a block (sf 3: 18 bits)
    let hdr: u64 = 2 | 3 << 2 | (0x3FFFF << 10) << 4;
    let b = vec![hdr as u8, (hdr >> 8) as u8, (hdr >> 16) as u8];
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // Huffman tree reuse without a tree
    let hdr: u64 = 3 | 8 << 4; // type 3, sf 0
    let b = vec![hdr as u8, (hdr >> 8) as u8, (hdr >> 16) as u8];
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // a truncated jump table: four streams whose compressed part is under
    // the six jump-table bytes (sf 1: a two-byte header, regen 12, comp 2)
    let hdr: u64 = 2 | 1 << 2 | (12 | 2 << 10) << 4;
    let b = vec![hdr as u8, (hdr >> 8) as u8];
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // a jump table past its data (sf 1: regen 16, comp 8, s1 = 0xFFFF)
    let hdr: u64 = 2 | 1 << 2 | (16 | 8 << 10) << 4;
    let mut b = vec![hdr as u8, (hdr >> 8) as u8];
    b.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0, 0]);
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // too few literals for four streams: regen 16 needs 3 * ceil(16/4) = 12...
    // it has them, so use regen 13 (seg 4, 3 * seg = 12 <= 13 passes) — no:
    // the check is regen < 3 * seg, and seg = ceil(16/4) = 4, so regen 11 with
    // seg 3 would fail; the encoder never writes that, the decoder must reject
    let hdr: u64 = 2 | 1 << 2 | (11 | 8 << 10) << 4; // regen 11, comp 8
    let mut b = vec![hdr as u8, (hdr >> 8) as u8];
    b.extend_from_slice(&[1, 0, 1, 0, 1, 0]); // s1=1 s2=1 s3=1, 6 + 3 <= 8
    b.extend_from_slice(&[0; 4]);
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // a missing sequences section: the literals end the block body
    let mut b = vec![3 << 4 | 1 << 2]; // sf 1, type 0, size 3
    b.push(0);
    b.extend_from_slice(b"abc");
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // a truncated sequence count (the 128..254 and 255+ forms)
    let mut b = vec![3 << 4 | 1 << 2, 0];
    b.extend_from_slice(b"abc");
    b.push(200);
    assert!(zstd_decompress(&one(&b), 0).is_err());
    let mut b = vec![3 << 4 | 1 << 2, 0];
    b.extend_from_slice(b"abc");
    b.push(255);
    b.push(1);
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // missing sequence modes and reserved mode bits
    let mut b = vec![3 << 4 | 1 << 2, 0];
    b.extend_from_slice(b"abc");
    b.push(1);
    assert!(zstd_decompress(&one(&b), 0).is_err());
    let mut b = vec![3 << 4 | 1 << 2, 0];
    b.extend_from_slice(b"abc");
    b.push(1);
    b.push(1);
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // a bad RLE sequence symbol and a repeated table that does not exist
    let mut b = vec![3 << 4 | 1 << 2, 0];
    b.extend_from_slice(b"abc");
    b.push(1);
    b.push(0b00_01_01_01); // modes: all three RLE
    b.push(200); // the literal-length symbol is above its maximum
    assert!(zstd_decompress(&one(&b), 0).is_err());
    let mut b = vec![3 << 4 | 1 << 2, 0];
    b.extend_from_slice(b"abc");
    b.push(1);
    b.push(0b00_11_11_11); // modes: all three "repeat"
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // bytes after a block without sequences
    let mut b = vec![3 << 4 | 1 << 2, 0];
    b.extend_from_slice(b"abc");
    b.push(0);
    b.push(9);
    assert!(zstd_decompress(&one(&b), 0).is_err());

    // a sequence stream with bits left over: predefined tables, one sequence
    // whose fields do not fill the byte, then a stray bit
    let mut b = vec![3 << 4 | 1 << 2, 0];
    b.extend_from_slice(b"abc");
    b.push(1);
    b.push(0);
    b.push(0xFF);
    assert!(zstd_decompress(&one(&b), 0).is_err());
}

#[test]
fn limit_rejects_oversized_output() {
    // a raw block over the limit
    let mut body = blockhdr(true, 0, 10);
    body.extend_from_slice(b"0123456789");
    let f = frame_around(10, &body);
    assert!(zstd_decompress(&f, 5).is_err());

    // an RLE block over the limit
    let mut body = blockhdr(true, 1, 10);
    body.push(b'r');
    let f = frame_around(10, &body);
    assert!(zstd_decompress(&f, 5).is_err());

    // a compressed block over the limit (RLE literals of 10, limit 5)
    let mut b = vec![1 | 1 << 2 | (10 << 4)];
    b.push(b'r');
    b.push(0);
    let mut body = blockhdr(true, 2, b.len());
    body.extend_from_slice(&b);
    let f = frame_around(10, &body);
    assert!(zstd_decompress(&f, 5).is_err());
}

#[test]
fn multi_frame_parallel_shape() {
    // two frames of at least a megabyte each: the parallel decoder takes them
    let a = skewed_noise(1_200_000, 0xAAAA);
    let b = skewed_noise(1_200_000, 0xBBBB);
    let mut stream = zstd_compress(&a, 3);
    stream.extend_from_slice(&zstd_compress(&b, 3));
    let mut want = a.clone();
    want.extend_from_slice(&b);
    assert_eq!(zstd_decompress(&stream, 0).unwrap(), want);

    // ... and into a buffer of the right size
    let mut dst = vec![0u8; want.len()];
    assert!(zstd_decompress_into(&stream, &mut dst, 0));
    assert_eq!(dst, want);

    // a wrong dst size sends it to the serial decoder, which still works
    let mut short = vec![0u8; want.len() - 1];
    assert!(!zstd_decompress_into(&stream, &mut short, 0));

    // and the parallel decoder really took the stream: the serial fallback
    // writes the same bytes, so only the counter tells the two apart
    let before = super::decode::PARALLEL_DECODES.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(zstd_decompress(&stream, 0).unwrap(), want);
    let after = super::decode::PARALLEL_DECODES.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        after - before,
        1,
        "the parallel decoder must take a multi-frame stream"
    );
}

/// `zstd_decompress_into` with a shuffle over a multi-frame stream: the
/// unshuffle runs on several threads and its element ranges span frames.
#[test]
fn decompress_into_unshuffles_in_parallel() {
    let es = 8usize;
    let count = 300_000usize;
    let data: Vec<u8> = (0..(count * es) as u32)
        .map(|i| (i * 37 % 251) as u8)
        .collect();
    let mut shuffled = vec![0u8; data.len()];
    crate::shuffle::shuffle_bytes(&data, &mut shuffled, count, es);

    // two frames, each past the 1 MiB the parallel decoder asks for
    let half = shuffled.len() / 2;
    let mut stream = zstd_compress(&shuffled[..half], 3);
    stream.extend_from_slice(&zstd_compress(&shuffled[half..], 3));

    let mut dst = vec![0u8; data.len()];
    let before = super::decode::PARALLEL_DECODES.load(std::sync::atomic::Ordering::Relaxed);
    assert!(zstd_decompress_into(&stream, &mut dst, es));
    let after = super::decode::PARALLEL_DECODES.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        after - before,
        1,
        "the shuffled path must decode in parallel"
    );
    assert_eq!(dst, data);

    // a destination that is not a whole number of elements cannot have been
    // shuffled: it goes to the serial decoder and comes back as it is
    let mut raw = vec![0u8; data.len() + 1];
    assert!(!zstd_decompress_into(&stream, &mut raw, es));

    // and one of the right size but too small for the stream is refused
    let mut small = vec![0u8; data.len() - 1];
    assert!(!zstd_decompress_into(&stream, &mut small, es));
}

/// The offset of the first compressed block's sequence modes byte: walk the
/// frame header, the first block header, its literals section and the sequence
/// count. Returns `None` when the first block is not compressed or has no
/// sequences.
fn first_modes_offset(c: &[u8]) -> Option<usize> {
    let mut at = blocks_start(c)?;
    if at + 3 > c.len() {
        return None;
    }
    let bh = (c[at] as u32) | (c[at + 1] as u32) << 8 | (c[at + 2] as u32) << 16;
    at += 3;
    if (bh >> 1) & 3 != 2 {
        return None;
    }
    let size = (bh >> 3) as usize;
    let end = (at + size).min(c.len());
    // the literals section
    if at >= end {
        return None;
    }
    let p0 = c[at];
    let lt = p0 & 3;
    let sf = (p0 >> 2) & 3;
    let hdr = if lt < 2 {
        if sf & 1 == 0 {
            1
        } else if sf == 1 {
            2
        } else {
            3
        }
    } else if sf < 2 {
        3
    } else if sf == 2 {
        4
    } else {
        5
    };
    at += hdr;
    if lt < 2 {
        let sz = if sf & 1 == 0 {
            (p0 >> 3) as usize
        } else if sf == 1 {
            (p0 >> 4) as usize + ((c[at] as usize) << 4)
        } else {
            (p0 >> 4) as usize + ((c[at] as usize) << 4) + ((c[at + 1] as usize) << 12)
        };
        at += sz;
    } else {
        let mut bits = 0u64;
        for k in 0..hdr {
            bits |= (c[at - hdr + k] as u64) << (8 * k);
        }
        bits >>= 4;
        let w = if sf < 2 {
            10
        } else if sf == 2 {
            14
        } else {
            18
        };
        at += (bits >> w) as usize;
    }
    // the sequence count
    if at >= end {
        return None;
    }
    let nseq = c[at] as usize;
    at += 1;
    if nseq >= 255 {
        at += 2;
    } else if nseq >= 128 {
        at += 1;
    }
    if nseq == 0 || at >= end {
        return None;
    }
    Some(at)
}

#[test]
fn table_modes_corrupt_are_rejected() {
    // a two-block stream of skewed noise: the second block's tables would
    // repeat the first's if the encoder said so, but it fits its own — decode
    // it whole first to be sure the baseline is good
    let data = skewed_noise(200_000, 0x5555);
    let c = zstd_compress(&data, 5);
    assert_eq!(zstd_decompress(&c, 0).unwrap(), data);

    // a small repetitive stream whose first block has sequences to patch
    let good = zstd_compress(b"the same words again and again and again again", 3);
    let off = first_modes_offset(&good).expect("a compressed block with sequences");

    // all three tables "repeat" ones that do not exist yet
    let mut bad = good.clone();
    bad[off] = 0b00_11_11_11;
    assert!(zstd_decompress(&bad, 0).is_err());

    // the literal-length table "FSE-described": the bytes that follow are a
    // fitted table, not an FSE description, so read_fse rejects them (the
    // stream keeps its length — a truncated one would be caught earlier as a
    // truncated block)
    let mut bad = good.clone();
    bad[off] = (bad[off] & !0b00_00_00_11) | 0b00_00_00_10;
    let stop = (off + 1 + 24).min(bad.len());
    bad[off + 1..stop].fill(0xFF);
    assert!(zstd_decompress(&bad, 0).is_err());
}
