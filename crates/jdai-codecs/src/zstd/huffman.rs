// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Huffman coding of literals (port of `zstd.cpp` "Huffman"): the decoding
//! table from weights, the tree description reader (direct or FSE-coded),
//! single-stream and four-stream decoding.

use super::bits::{highbit32, rd64, BackReader};
use super::fse::read_fse;
use crate::Result;

/// The most entries a table has: codes are at most 11 bits long.
const ENTRIES: usize = 1 << 11;

/// The decoding table: `entry[v]` is `nbits | symbol << 8`, indexed by the
/// next `maxbits` bits of the stream.
#[derive(Clone, Default)]
pub struct HufTable {
    /// The longest code's length.
    pub maxbits: i32,
    /// `entry[v]` is `nbits | symbol << 8`, indexed by the next `maxbits`
    /// bits; always 2048 long, so that a masked index needs no check.
    pub entry: Vec<u16>,
}

/// The decoding table from weights (the last symbol's weight is implied by
/// the incomplete tree).
pub fn build_huf(w_in: &[i32]) -> Result<HufTable> {
    let mut w: Vec<i32> = w_in.to_vec();
    let mut total = 0u32;

    for &x in &w {
        if x > 11 {
            return Err(crate::BadData("zstd: a Huffman weight above 11".into()));
        }
        total += if x != 0 { 1u32 << (x - 1) } else { 0 };
    }

    if total == 0 {
        return Err(crate::BadData(
            "zstd: a Huffman tree without symbols".into(),
        ));
    }

    let maxbits = highbit32(total) + 1;
    let rest = (1u32 << maxbits) - total;

    if rest & (rest - 1) != 0 {
        return Err(crate::BadData(
            "zstd: Huffman weights that do not complete a tree".into(),
        ));
    }

    w.push(highbit32(rest) + 1);

    if maxbits > 11 {
        return Err(crate::BadData(
            "zstd: Huffman codes longer than 11 bits".into(),
        ));
    }

    let mut h = HufTable {
        maxbits,
        entry: vec![0u16; ENTRIES],
    };
    let mut pos = 0u32;

    for weight in 1..=maxbits {
        for (s, &wt) in w.iter().enumerate() {
            if wt != weight {
                continue;
            }
            let span = 1u32 << (weight - 1);
            let e = (maxbits + 1 - weight) as u16 | (s as u16) << 8;
            h.entry[pos as usize..(pos + span) as usize].fill(e);
            pos += span;
        }
    }

    Ok(h)
}

/// The tree description (direct or FSE-coded weights); returns the bytes it
/// used and the table.
pub fn read_huf(p: &[u8]) -> Result<(HufTable, usize)> {
    if p.is_empty() {
        return Err(crate::BadData("zstd: a missing Huffman tree".into()));
    }

    let head = p[0] as i32;
    let mut w: Vec<i32> = Vec::new();

    if head >= 128 {
        let count = head - 127;
        let bytes = (count as usize).div_ceil(2);
        if 1 + bytes > p.len() {
            return Err(crate::BadData("zstd: a truncated Huffman tree".into()));
        }
        for k in 0..count as usize {
            let b = p[1 + k / 2];
            w.push(if k % 2 == 1 {
                (b & 15) as i32
            } else {
                (b >> 4) as i32
            });
        }
        return Ok((build_huf(&w)?, 1 + bytes));
    }

    if (1 + head) as usize > p.len() || head == 0 {
        return Err(crate::BadData("zstd: a truncated Huffman tree".into()));
    }

    // FSE-coded weights: one table, two interleaved states
    let head_us = head as usize;
    let (t, used) = read_fse(&p[1..1 + head_us], 6, 255)?;

    if used >= head_us {
        return Err(crate::BadData("zstd: Huffman weights without data".into()));
    }

    let mut br = BackReader::with_end(&p[1 + used..], head_us - used)?;
    let mut s1 = br.read(t.log as u32) as i32;
    let mut s2 = br.read(t.log as u32) as i32;

    loop {
        let a = t.e[s1 as usize];
        w.push(a.symbol as i32);
        s1 = a.base as i32 + br.read(a.nbits as u32) as i32;

        if br.overrun() {
            w.push(t.e[s2 as usize].symbol as i32);
            break;
        }

        let b = t.e[s2 as usize];
        w.push(b.symbol as i32);
        s2 = b.base as i32 + br.read(b.nbits as u32) as i32;

        if br.overrun() {
            w.push(t.e[s1 as usize].symbol as i32);
            break;
        }

        if w.len() > 255 {
            return Err(crate::BadData("zstd: too many Huffman weights".into()));
        }
    }

    Ok((build_huf(&w)?, 1 + head_us))
}

/// One symbol from a Huffman stream (the fast path the C++ inlines: the box
/// holds the next bits whenever fewer than 64 - 11 are used).
#[inline]
pub fn huf_symbol(h: &HufTable, br: &mut BackReader) -> Result<u8> {
    let mb = h.maxbits as u32;
    let (b, used) = br.box_and_used();
    let v = if used + mb <= 64 {
        (b << used) >> (64 - mb)
    } else {
        br.peek(mb)
    };
    let e = h.entry[v as usize];
    br.set_used(used + (e & 255) as u32);
    Ok((e >> 8) as u8)
}

fn huf_check(br: &BackReader) -> Result<()> {
    if !br.done() {
        return Err(crate::BadData(
            "zstd: a Huffman stream with bits left over or missing".into(),
        ));
    }
    Ok(())
}

/// Decode `out.len()` symbols from one Huffman stream.
pub fn huf_stream(h: &HufTable, p: &[u8], out: &mut [u8]) -> Result<()> {
    let mut br = BackReader::new(p)?;

    for slot in out.iter_mut() {
        if br.box_and_used().1 > 64 - 11 {
            br.reload_pub();
        }
        *slot = huf_symbol(h, &mut br)?;
    }

    huf_check(&br)
}

/// Decode four Huffman streams in lock step into `out` (they are independent:
/// segment `k` of each stream fills `out[k*seg..k*seg + seg)`, the last may
/// be shorter — `total` is the whole output's size).
pub fn huf_four(
    h: &HufTable,
    p: [&[u8]; 4],
    out: &mut [u8],
    seg: usize,
    total: usize,
) -> Result<()> {
    let mut r = [
        BackReader::new(p[0])?,
        BackReader::new(p[1])?,
        BackReader::new(p[2])?,
        BackReader::new(p[3])?,
    ];
    let last = total - 3 * seg;
    let both = std::cmp::min(seg, last);
    let sh = 64 - h.maxbits as u32;
    let mut k = 0usize;

    // Fast path: each stream is at least 8 bytes past its start, so a reload
    // leaves fewer than 8 bits used and five symbols of at most 11 bits fit
    // in the box. The boxes are shifted as their bits are used; a 1 put in
    // the lowest bit (never one of the 62 bits looked at) moves along and
    // tells at the next reload how many were used.
    if let Some(te) = h.entry.first_chunk::<ENTRIES>() {
        let (s0, s1, s2, s3) = (r[0].bytes(), r[1].bytes(), r[2].bytes(), r[3].bytes());
        let ((mut q0, mut u0), (mut q1, mut u1)) = (r[0].place(), r[1].place());
        let ((mut q2, mut u2), (mut q3, mut u3)) = (r[2].place(), r[3].place());
        let (o0, rest) = out.split_at_mut(seg);
        let (o1, rest) = rest.split_at_mut(seg);
        let (o2, o3) = rest.split_at_mut(seg);
        let open = |s: &[u8], q: &mut usize, u: u32| -> u64 {
            *q -= (u >> 3) as usize;
            (rd64(s, *q) | 1) << (u & 7)
        };
        let symbol = |b: &mut u64| -> u8 {
            let e = te[(*b >> (sh & 63)) as usize & (ENTRIES - 1)];
            *b <<= e & 63;
            (e >> 8) as u8
        };
        let runs = o0[..both]
            .as_chunks_mut::<5>()
            .0
            .iter_mut()
            .zip(o1[..both].as_chunks_mut::<5>().0)
            .zip(o2[..both].as_chunks_mut::<5>().0)
            .zip(o3[..both].as_chunks_mut::<5>().0);

        for (((c0, c1), c2), c3) in runs {
            if q0 < 8 || q1 < 8 || q2 < 8 || q3 < 8 {
                break;
            }
            let mut b0 = open(s0, &mut q0, u0);
            let mut b1 = open(s1, &mut q1, u1);
            let mut b2 = open(s2, &mut q2, u2);
            let mut b3 = open(s3, &mut q3, u3);
            for j in 0..5 {
                c0[j] = symbol(&mut b0);
                c1[j] = symbol(&mut b1);
                c2[j] = symbol(&mut b2);
                c3[j] = symbol(&mut b3);
            }
            u0 = b0.trailing_zeros();
            u1 = b1.trailing_zeros();
            u2 = b2.trailing_zeros();
            u3 = b3.trailing_zeros();
            k += 5;
        }

        if k > 0 {
            r[0].jump(q0, u0);
            r[1].jump(q1, u1);
            r[2].jump(q2, u2);
            r[3].jump(q3, u3);
        }
    }

    while k < both {
        for x in r.iter_mut() {
            x.reload_pub();
        }
        for (i, br) in r.iter_mut().enumerate() {
            out[i * seg + k] = huf_symbol(h, br)?;
        }
        k += 1;
    }

    for j in k..seg {
        for i in 0..3 {
            r[i].reload_pub();
            out[i * seg + j] = huf_symbol(h, &mut r[i])?;
        }
    }

    for j in k..last {
        r[3].reload_pub();
        out[3 * seg + j] = huf_symbol(h, &mut r[3])?;
    }

    for x in r.iter() {
        huf_check(x)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::bits::BackWriter;
    use super::*;

    #[test]
    fn build_and_decode() {
        // weights 1,1: total = 2, the table completes to 2 bits; the implied
        // third symbol takes weight 2 (a 1-bit code). The canonical codes, by
        // weight then symbol: sym0 = 0 (2 bits), sym1 = 1 (2 bits), the
        // implied sym2 = 1 (1 bit). The encoder writes the symbols back to
        // front (the C++ stream lambda does the same), so decoding [0, 1, 0]
        // writes sym0, sym1, sym0 in that order.
        let h = build_huf(&[1, 1]).unwrap();
        assert_eq!(h.maxbits, 2);
        let mut w = BackWriter::new();
        w.put(0b00, 2); // symbol 0
        w.put(0b01, 2); // symbol 1
        w.put(0b00, 2); // symbol 0
        w.finish();
        let mut out = [0u8; 3];
        huf_stream(&h, &w.out, &mut out).unwrap();
        assert_eq!(out, [0, 1, 0]);
    }

    #[test]
    fn implied_last_weight() {
        // weights 2,1: total = 1<<1 + 1 = 3, the table completes to 4 bits;
        // the implied symbol 2 takes weight 1. The canonical codes: sym1 = 0
        // (2 bits), sym2 = 1 (2 bits), sym0 = 1 (1 bit, weight 2 spans entry
        // [2] and [3]). Decoding [1, 0, 2] writes sym2, sym0, sym1.
        let h = build_huf(&[2, 1]).unwrap();
        assert_eq!(h.maxbits, 2);
        let mut w = BackWriter::new();
        w.put(0b01, 2); // symbol 2 (entry[1])
        w.put(0b1, 1); // symbol 0 (entry[2])
        w.put(0b00, 2); // symbol 1 (entry[0])
        w.finish();
        let mut out = [0u8; 3];
        huf_stream(&h, &w.out, &mut out).unwrap();
        assert_eq!(out, [1, 0, 2]);
    }

    #[test]
    fn bad_weights_rejected() {
        assert!(build_huf(&[0, 0]).is_err()); // no symbols
        assert!(build_huf(&[12]).is_err()); // weight above 11
                                            // [1, 2, 2]: total = 1 + 2 + 2 = 5, the table completes to 8 bits and
                                            // the rest is 3, which is not a power of two
        assert!(build_huf(&[1, 2, 2]).is_err());
        // [1, 1, 1] does complete: total 3, rest 1, the implied weight 1
        assert!(build_huf(&[1, 1, 1]).is_ok());
    }

    #[test]
    fn stream_must_consume_all_bits() {
        let h = build_huf(&[1, 1]).unwrap();
        let mut w = BackWriter::new();
        w.put(0, 1);
        w.finish(); // one symbol, but the stream asks for two below
        let mut out = [0u8; 2];
        assert!(huf_stream(&h, &w.out, &mut out).is_err());
    }

    #[test]
    fn direct_tree_description() {
        // head = 127 + 2 symbols, weights 1,1 packed two per byte; total 2
        // completes the tree at 2 bits
        let p = [127u8 + 2, 0b0001_0001];
        let (h, used) = read_huf(&p).unwrap();
        assert_eq!(used, 2);
        assert_eq!(h.maxbits, 2);
    }

    #[test]
    fn truncated_tree_rejected() {
        assert!(read_huf(&[200]).is_err()); // says 73 symbols, no bytes follow
        assert!(read_huf(&[]).is_err());
    }
}
