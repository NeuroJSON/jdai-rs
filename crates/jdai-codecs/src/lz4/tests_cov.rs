// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Coverage tests for the decoder's corners: hand-built blocks that reach the
//! safe loop, the extended lengths, the overlapping copies and the rejection
//! paths, none of which the round trips of well-formed blocks reach.

use super::{lz4_compress_hc, lz4_decompress, lz4_decompress_safe, MINMATCH};

/// The format's variable-length count: as many 255 bytes as it takes, then the
/// remainder.
fn varlen(v: &mut Vec<u8>, n: usize) {
    let mut left = n;
    while left >= 255 {
        v.push(255);
        left -= 255;
    }
    v.push(left as u8);
}

/// One sequence of a hand-built block: its literals, the offset of the match
/// that follows (zero: no match, the literals end the block) and the number of
/// bytes the match copies.
type Seq<'a> = (&'a [u8], usize, usize);

/// The block those sequences make: a token per sequence, the literals, the
/// two-byte little-endian offset and the match length (`mlen - MINMATCH`, with
/// the format's extension bytes when it does not fit the nibble).
fn block(seqs: &[Seq<'_>]) -> Vec<u8> {
    let mut v = Vec::new();
    for (lit, offset, mlen) in seqs {
        let ml = mlen.saturating_sub(MINMATCH);
        v.push(((lit.len().min(15)) as u8) << 4 | (ml.min(15) as u8));
        if lit.len() >= 15 {
            varlen(&mut v, lit.len() - 15);
        }
        v.extend_from_slice(lit);
        if *offset != 0 {
            v.extend_from_slice(&(*offset as u16).to_le_bytes());
            if ml >= 15 {
                varlen(&mut v, ml - 15);
            }
        }
    }
    v
}

/// What that block decodes to: the literals, then each match copied byte at a
/// time from where it starts, so an overlapping match stays correct the way
/// the decoder's own copy does.
fn expected(seqs: &[Seq<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    for (lit, offset, mlen) in seqs {
        out.extend_from_slice(lit);
        for _ in 0..*mlen {
            let s = out.len() - offset;
            out.push(out[s]);
        }
    }
    out
}

/// A run of `n` bytes with no repeat of its own, so a match cannot be built
/// from it by accident.
fn noise(n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    let mut x = 0x2545_F491u32;
    while v.len() < n {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        v.push(x as u8);
    }
    v
}

/// Hand-built blocks: the ones a real encoder never writes, which is where the
/// decoder's less-travelled branches live. Each keeps the format's parsing
/// restrictions (the last run of literals ends the block, and a run of fifteen
/// or more is followed by a match), so only the decoder's own branches vary.
#[test]
fn hand_built_blocks_decode() {
    let head = noise(40);
    let lit = noise(20);

    // a block that is nothing but literals
    let s = [(&lit[..], 0, 0)];
    let b = block(&s);
    assert_eq!(
        lz4_decompress_safe(&b, lit.len()).as_deref(),
        Some(lit.as_slice())
    );

    // a match of eight or more at an offset of eight or more: the fast path's
    // three-stripe copy. The block is long enough that its input end is past
    // the fast loop's thirty-two byte margin, as a real block's is.
    let s = [(&lit[..], 8, 8), (&head[..], 0, 0)];
    let b = block(&s);
    assert_eq!(
        lz4_decompress_safe(&b, expected(&s).len()).as_deref(),
        Some(expected(&s).as_slice())
    );

    // a match longer than the token's nibble holds: the length is extended
    let s = [(&lit[..], 4, 4 + 15 + 200), (&head[..], 0, 0)];
    let b = block(&s);
    assert_eq!(
        lz4_decompress_safe(&b, expected(&s).len()).as_deref(),
        Some(expected(&s).as_slice())
    );

    // an overlapping match (offset one): the copy runs byte at a time
    let s = [(&lit[..], 1, 60), (&head[..], 0, 0)];
    let b = block(&s);
    assert_eq!(
        lz4_decompress_safe(&b, expected(&s).len()).as_deref(),
        Some(expected(&s).as_slice())
    );

    // a literal run of fifteen or more in the middle of a block, then a match
    let long = noise(300);
    let s = [(&long[..], 8, 7), (&lit[..], 0, 0)];
    let b = block(&s);
    assert_eq!(
        lz4_decompress_safe(&b, expected(&s).len()).as_deref(),
        Some(expected(&s).as_slice())
    );

    // a block whose literals fill the output exactly: the last run of literals
    // ends the block wherever it lands
    let tail = noise(70);
    let s = [(&tail[..], 0, 0)];
    let b = block(&s);
    assert_eq!(
        lz4_decompress_safe(&b, tail.len()).as_deref(),
        Some(tail.as_slice())
    );
}

/// The safe loop: it runs only when the fast loop filled the output and input
/// is left, so the block is built to do exactly that.
#[test]
fn safe_loop_decodes_what_is_left() {
    let head = noise(64);
    let lit = noise(20);
    // the first match ends the output well inside the last sixty-four bytes,
    // and two sequences follow: the fast loop hands the rest over
    let s = [(&lit[..], 8, 8), (&head[..], 4, 6), (&lit[..], 0, 0)];
    let b = block(&s);
    let want = expected(&s);
    assert_eq!(
        lz4_decompress_safe(&b, want.len()).as_deref(),
        Some(want.as_slice())
    );

    // and the same block through the wrapper, which grows its buffer until the
    // decoder accepts it
    assert_eq!(lz4_decompress(&b, 0, 0).unwrap(), want);
}

/// A block whose literals end within twelve bytes of the output end and within
/// eight bytes of the input end: the last-run path of the safe loop's literal
/// copy, reached from the fast loop.
#[test]
fn last_literals_near_both_ends() {
    let lit = noise(96);
    let b = block(&[(&lit, 0, 0)]);
    assert_eq!(
        lz4_decompress_safe(&b, lit.len()).as_deref(),
        Some(lit.as_slice())
    );
}

/// The rejection paths: every one of them is a malformed block, and the
/// decoder must say so rather than read or write out of bounds.
#[test]
fn rejects_malformed_blocks() {
    let head = noise(64);
    let lit = noise(20);

    // an empty block, and an output buffer with no room for anything but the
    // empty block
    assert!(lz4_decompress_safe(&[], 16).is_none());
    assert_eq!(lz4_decompress_safe(&[0], 0), Some(Vec::new()));

    // an offset that reaches before the block: the builder writes no offset at
    // all for a zero one, so the block is patched after the fact
    let s = [(&lit[..], 8, 8), (&head[..], 0, 0)];
    let mut b = block(&s);
    let at = 2 + lit.len();
    b[at..at + 2].copy_from_slice(&((head.len() + 8) as u16).to_le_bytes());
    assert!(lz4_decompress_safe(&b, expected(&s).len()).is_none());
    let s = [(&lit[..], 8, 8), (&head[..], 0, 0)];
    let mut b = block(&s);
    let at = 2 + lit.len(); // the offset of the first match
    b[at..at + 2].copy_from_slice(&0u16.to_le_bytes());
    assert!(lz4_decompress_safe(&b, expected(&s).len()).is_none());

    // the literals run past the end of the input
    let mut b = vec![0xF0, 200];
    b.extend_from_slice(&lit);
    assert!(lz4_decompress_safe(&b, 256).is_none());

    // a match that would write past the end of the output
    let s = [(&lit[..], 8, 8), (&head[..], 0, 0)];
    assert!(lz4_decompress_safe(&block(&s), 24).is_none());

    // a truncated block: the literals are there but the offset is not
    let mut b = block(&[(&lit, 0, 0)]);
    b.pop();
    assert!(lz4_decompress_safe(&b, 64).is_none());

    // and through the wrapper, which reports the same thing once it has grown
    // its buffer as far as the block can go
    let s = [(&lit[..], 8, 8), (&head[..], 0, 0)];
    let mut b = block(&s);
    let at = 2 + lit.len();
    b[at..at + 2].copy_from_slice(&((head.len() + 8) as u16).to_le_bytes());
    assert!(lz4_decompress(&b, expected(&s).len(), 0).is_err());
}

/// The high-compression coder's level clamp: below one is the default (9),
/// above twelve is the maximum, and both write a block that decodes.
#[test]
fn hc_levels_are_clamped() {
    let mut data = Vec::new();
    for i in 0..4000u32 {
        data.extend(std::iter::repeat_n((i % 11) as u8, 1 + (i % 200) as usize));
    }
    for level in [i32::MIN, -1, 0, 13, 100, i32::MAX] {
        let c = lz4_compress_hc(&data, level);
        let d = lz4_decompress(&c, data.len(), 0).unwrap();
        assert_eq!(d, data, "hc level {level}");
    }
}
