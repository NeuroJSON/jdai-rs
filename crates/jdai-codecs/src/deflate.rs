// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! DEFLATE (RFC 1951), zlib (RFC 1950) and gzip (RFC 1952) streams, ported
//! from jdai's `deflate.cpp`: a table-driven inflater and an LZ77 + Huffman
//! deflater with zlib-style levels, plus the block-parallel "zlibmt" layout
//! (independent blocks, each ended by a full flush, concatenated into one
//! standard stream).

use crate::{BadData, Result};

// ----------------------------------------------------------------------
// Tables of RFC 1951 section 3.2.5
// ----------------------------------------------------------------------

/// Length symbol bases (symbol 257 + k covers `LEN_BASE[k]..LEN_BASE[k]+7`).
const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
/// Extra bits of each length symbol.
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
/// Distance symbol bases.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
/// Extra bits of each distance symbol.
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
/// The order code-length code lengths are sent in.
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn len_code(len: usize) -> usize {
    let mut k = 0;
    while k < 28 && (LEN_BASE[k + 1] as usize) <= len {
        k += 1;
    }
    k
}

fn dist_code(dist: usize) -> usize {
    let mut k = 0;
    while k < 29 && (DIST_BASE[k + 1] as usize) <= dist {
        k += 1;
    }
    k
}

// ----------------------------------------------------------------------
// Bit reader
// ----------------------------------------------------------------------

/// The bit reader of jdai's `BitReader`: bits come out least-significant
/// first, a 64-bit buffer holds at most 63, and bytes past the end of the
/// input read as zeros (counted in `over`, and refused by [`BitReader::check`]
/// when they were really used).
#[derive(Clone)]
struct BitReader<'a> {
    data: &'a [u8],
    p: usize,
    buf: u64,
    cnt: usize,
    over: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            p: 0,
            buf: 0,
            cnt: 0,
            over: 0,
        }
    }

    /// Fill the buffer to more than 56 bits, one byte at a time; zeros past
    /// the end are counted.
    fn refill(&mut self) -> Result<()> {
        while self.cnt <= 56 {
            let mut b = 0u64;
            if self.p < self.data.len() {
                b = self.data[self.p] as u64;
                self.p += 1;
            } else {
                self.over += 1;
                if self.over > 8 {
                    return Err(BadData("the compressed data ends too early".into()));
                }
            }
            self.buf |= b << self.cnt;
            self.cnt += 8;
        }
        Ok(())
    }

    /// At least 8 input bytes left: top the buffer up to 56 or more bits with
    /// one load (as jdai's `refill_fast`).
    #[inline(always)]
    fn refill_fast(&mut self) {
        let remaining = self.data.len() - self.p;
        if remaining >= 8 {
            let w = u64::from_le_bytes(self.data[self.p..self.p + 8].try_into().unwrap());
            self.buf |= w << self.cnt;
            self.p += (63 - self.cnt) >> 3;
            self.cnt |= 56;
        } else {
            // not enough for the fast path: fall back to the checked one
            let _ = self.refill();
        }
    }

    /// `n` bits that are already in the buffer.
    #[inline(always)]
    fn take(&mut self, n: usize) -> u32 {
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.cnt -= n;
        v
    }

    /// The next `n` bits, refilling if needed.
    fn bits(&mut self, n: usize) -> Result<u32> {
        if self.cnt < n {
            self.refill()?;
        }
        Ok(self.take(n))
    }

    /// Bytes really consumed (whole bytes still in the buffer are given
    /// back). Used by the parallel inflate and the stream wrappers below.
    pub(crate) fn consumed(&self) -> usize {
        let taken = self.p + self.over;
        taken - self.cnt / 8
    }

    /// Fail when bits past the end of the input (read as zeros) were used.
    fn check(&self) -> Result<()> {
        if self.over > self.cnt / 8 {
            return Err(BadData("the compressed data ends too early".into()));
        }
        Ok(())
    }
}

// ----------------------------------------------------------------------
// Bit writer
// ----------------------------------------------------------------------

/// The bit writer of jdai's `BitWriter`: bits go in least-significant first,
/// four whole bytes out at a time.
struct BitWriter<'a> {
    out: &'a mut Vec<u8>,
    buf: u64,
    cnt: usize,
}

impl<'a> BitWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        BitWriter {
            out,
            buf: 0,
            cnt: 0,
        }
    }

    fn put(&mut self, v: u32, n: usize) {
        self.buf |= (v as u64) << self.cnt;
        self.cnt += n;
        if self.cnt >= 32 {
            let w = self.buf as u32;
            self.out.extend_from_slice(&w.to_le_bytes());
            self.buf >>= 32;
            self.cnt -= 32;
        }
    }

    /// Whole bytes out of the buffer.
    fn drain(&mut self) {
        while self.cnt >= 8 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.cnt -= 8;
        }
    }

    /// Byte-align (used before a stored block's length fields).
    fn align(&mut self) {
        self.drain();
        if self.cnt > 0 {
            self.put(0, 8 - self.cnt);
            self.drain();
        }
    }
}

// ----------------------------------------------------------------------
// Huffman
// ----------------------------------------------------------------------

/// A canonical Huffman code: a 10-bit fast table of `(length << 9) | symbol`
/// (0 when the code is longer than the table), the code counts, and the
/// symbols in code order.
struct Huffman {
    // a fixed-size table: the masked index is provably in bounds, so the hot
    // lookup carries no bounds check (C++: a member array)
    fast: [u16; 1 << KFAST],
    count: [u16; 16],
    symbol: Vec<u16>,
}

const KFAST: usize = 10;

impl Huffman {
    /// Build from code lengths; false when the lengths over-subscribe (the
    /// Kraft sum exceeds one) or a code is longer than 15 bits.
    fn build(len: &[u8], n: usize) -> Option<Huffman> {
        let mut count = [0u16; 16];
        for &l in &len[..n] {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut left: i32 = 1;
        for &c in count.iter().skip(1).take(15) {
            left = (left << 1) - c as i32;
            if left < 0 {
                return None;
            }
        }
        // incomplete codes are allowed (left > 0): one empty code stands in
        // for the rest, as RFC 1951 permits; jdai's decoder never emits it
        let mut offs = [0u16; 16];
        for l in 1..15 {
            offs[l + 1] = offs[l] + count[l];
        }
        let mut symbol = vec![0u16; n];
        for s in 0..n {
            if len[s] != 0 {
                symbol[offs[len[s] as usize] as usize] = s as u16;
                offs[len[s] as usize] += 1;
            }
        }
        let mut fast = [0u16; 1 << KFAST];
        let mut code: u32 = 0;
        let mut k = 0usize;
        for (l, &cnt) in count.iter().enumerate().skip(1).take(KFAST) {
            for _ in 0..cnt {
                let mut rev = 0u32;
                for b in 0..l {
                    rev |= ((code >> b) & 1) << (l - 1 - b);
                }
                let e = ((l as u32) << 9) | symbol[k] as u32;
                let mut f = rev;
                while (f as usize) < (1 << KFAST) {
                    fast[f as usize] = e as u16;
                    f += 1 << l;
                }
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        Some(Huffman {
            fast,
            count,
            symbol,
        })
    }

    /// Decode one symbol, refilling first if needed.
    fn decode(&self, br: &mut BitReader) -> Result<u16> {
        if br.cnt < 15 {
            br.refill()?;
        }
        self.decode_ready(br)
    }

    /// Decode with at least 15 bits already in the buffer.
    #[inline(always)]
    fn decode_ready(&self, br: &mut BitReader) -> Result<u16> {
        let e = self.fast[(br.buf & ((1u64 << KFAST) - 1)) as usize];
        if e != 0 {
            let l = (e >> 9) as usize;
            br.buf >>= l;
            br.cnt -= l;
            return Ok(e & 0x1FF);
        }
        self.decode_long(br)
    }

    /// A code longer than the table: the canonical decode, one bit at a time
    /// (rare, kept out of the inlined fast path).
    #[cold]
    #[inline(never)]
    fn decode_long(&self, br: &mut BitReader) -> Result<u16> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index = 0usize;
        for l in 1..16 {
            code |= (br.buf & 1) as i32;
            br.buf >>= 1;
            br.cnt -= 1;
            let c = self.count[l] as i32;
            if code - c < first {
                return Ok(self.symbol[index + (code - first) as usize]);
            }
            index += c as usize;
            first += c;
            first <<= 1;
            code <<= 1;
        }
        Err(BadData("an invalid Huffman code".into()))
    }
}

fn fixed_lit() -> Huffman {
    let mut len = [0u8; 288];
    for (s, slot) in len.iter_mut().enumerate() {
        *slot = if s < 144 {
            8
        } else if s < 256 {
            9
        } else if s < 280 {
            7
        } else {
            8
        };
    }
    Huffman::build(&len, 288).unwrap()
}

fn fixed_dist() -> Huffman {
    Huffman::build(&[5u8; 30], 30).unwrap()
}

// ----------------------------------------------------------------------
// Inflater
// ----------------------------------------------------------------------

/// The inflater of jdai's `Inflater`: grows its output as it goes, copies
/// matches with the overlapping-copy tricks of the C++ (a run for distance
/// 1, a repeated pattern for distances 2..8, whole words beyond), and stops
/// at a proven full-flush boundary when asked (the parallel inflate).
pub(crate) struct Inflater<'a> {
    br: BitReader<'a>,
    pub(crate) out: Vec<u8>,
    pub(crate) pos: usize,
    pub(crate) limit: usize,
    /// the stream offset where this inflater's input data begins (0 for a
    /// whole-stream inflater); speculative segments chain in stream
    /// coordinates
    pub(crate) base: usize,
    /// speculative segments stop at the first full-flush boundary whose input
    /// offset (in stream coordinates) is at least this; `None`: never stop
    pub(crate) stop: Option<usize>,
    pub(crate) stopped_at: Option<usize>,
}

/// `copy_match` for the fast loop: the same copy, but whole 16- or 8-byte
/// steps that may write up to 15 bytes past `len` (later output overwrites
/// them; the loop's 320-byte room check keeps them in bounds).
#[inline]
fn copy_match_wide(out: &mut [u8], at: usize, dst: usize, len: usize) {
    let from = at - dst;
    let mut k = 0;
    // whole steps through a register-sized buffer: a step reads only
    // bytes already written (the distance is at least the step), and its
    // writes past len stay inside the loop's room
    if dst >= 16 {
        while k < len {
            let mut w = [0u8; 16];
            w.copy_from_slice(&out[from + k..from + k + 16]);
            out[at + k..at + k + 16].copy_from_slice(&w);
            k += 16;
        }
    } else if dst >= 8 {
        while k < len {
            let mut w = [0u8; 8];
            w.copy_from_slice(&out[from + k..from + k + 8]);
            out[at + k..at + k + 8].copy_from_slice(&w);
            k += 8;
        }
    } else {
        // a period of 1..7 bytes: the pattern repeated over 16 bytes,
        // stored a whole number of periods apart
        let mut pat = [0u8; 16];
        if dst == 1 {
            let b = out[from];
            for p in pat.iter_mut() {
                *p = b;
            }
        } else {
            for i in 0..16 {
                pat[i] = if i < dst { out[from + i] } else { pat[i - dst] };
            }
        }
        let step = if dst == 1 { 16 } else { (16 / dst) * dst };
        while k < len {
            out[at + k..at + k + 16].copy_from_slice(&pat);
            k += step;
        }
    }
}

impl<'a> Inflater<'a> {
    pub(crate) fn new(data: &'a [u8], out: Vec<u8>, pos: usize, limit: usize) -> Self {
        Inflater {
            br: BitReader::new(data),
            out,
            pos,
            limit,
            base: 0,
            stop: None,
            stopped_at: None,
        }
    }

    /// Bytes consumed counting from the stream start (the reader's own data
    /// begins at [`Inflater::base`]).
    pub(crate) fn consumed_stream(&self) -> usize {
        self.base + self.br.consumed()
    }

    fn room(&mut self, extra: usize) -> Result<()> {
        if self.pos + extra > self.out.len() {
            let mut want = std::cmp::max(self.out.len() * 2, self.pos + extra + 4096);
            if self.limit != 0 && want > self.limit + 258 {
                want = self.limit + 258;
                if self.pos + extra > want {
                    return Err(BadData(
                        "the decompressed data exceed the size limit".into(),
                    ));
                }
            }
            self.out.resize(want, 0);
        }
        Ok(())
    }

    /// A stored block: drop to a byte boundary, then give back whole buffered
    /// bytes and the rest straight from the input.
    fn stored(&mut self) -> Result<()> {
        self.br.buf >>= self.br.cnt % 8;
        self.br.cnt -= self.br.cnt % 8;
        let len = self.br.bits(16)? as usize;
        let nlen = self.br.bits(16)? as usize;
        if (len ^ 0xFFFF) != nlen {
            return Err(BadData("a stored block's length check failed".into()));
        }
        self.room(len)?;
        // bytes still in the bit buffer first, then straight from the input
        let mut left = len;
        while left > 0 && self.br.cnt >= 8 {
            self.out[self.pos] = self.br.take(8) as u8;
            self.pos += 1;
            left -= 1;
        }
        self.br.check()?;
        if left > self.data_len() - self.br.p {
            return Err(BadData("the compressed data ends too early".into()));
        }
        if left > 0 {
            // the buffer is empty here, but a fast refill may have left the
            // following input bytes above its count; those are copied directly
            // below, so they must go
            self.br.buf = 0;
        }
        self.out[self.pos..self.pos + left]
            .copy_from_slice(&self.br.data[self.br.p..self.br.p + left]);
        self.br.p += left;
        self.pos += left;
        Ok(())
    }

    fn data_len(&self) -> usize {
        self.br.data.len()
    }

    /// Copy `len` bytes from `dst` bytes back. The regions overlap when
    /// `dst < len`, and the copy is byte by byte forward there (a distance of
    /// 1 is a run), as the C++'s careful loops do.
    fn copy_match(&mut self, dst: usize, len: usize) {
        let at = self.pos;
        let from = at - dst;
        if dst >= 8 {
            // whole 8-byte steps: the source never overlaps what is written
            let mut k = 0;
            while k + 8 <= len {
                let w = u64::from_le_bytes(self.out[from + k..from + k + 8].try_into().unwrap());
                self.out[at + k..at + k + 8].copy_from_slice(&w.to_le_bytes());
                k += 8;
            }
            while k < len {
                let b = self.out[from + k];
                self.out[at + k] = b;
                k += 1;
            }
        } else if dst == 1 {
            let b = self.out[from];
            for slot in &mut self.out[at..at + len] {
                *slot = b;
            }
        } else {
            // a period of 2..7 bytes: repeat the pattern, then the rest
            let mut pat = [0u8; 8];
            for (i, slot) in pat.iter_mut().enumerate() {
                *slot = self.out[from + (i % dst)];
            }
            let step = (8 / dst) * dst;
            let mut k = 0;
            while k + 8 <= len {
                self.out[at + k..at + k + 8].copy_from_slice(&pat);
                k += step;
            }
            while k < len {
                let b = self.out[from + k];
                self.out[at + k] = b;
                k += 1;
            }
        }
        self.pos = at + len;
    }

    /// The fast loop: while 8 input bytes and 258 output bytes remain, one
    /// refill gives the 48 bits a length/distance pair can need. False at the
    /// end of the block, true when the slow loop must take over.
    fn codes_fast(&mut self, lit: &Huffman, dist: &Huffman) -> Result<bool> {
        // the bit state and the output in locals (C++ does the same): stores
        // to the output could otherwise keep the reader's fields in memory.
        // Every exit writes them back.
        let mut b = self.br.clone();
        let o: &mut [u8] = &mut self.out[..];
        let osize = o.len();
        let mut ps = self.pos;
        let mut run = || -> Result<bool> {
            while b.data.len() - b.p >= 8 && ps + 320 <= osize {
                b.refill_fast();
                let mut s = lit.decode_ready(&mut b)?;
                while (s as usize) < 256 {
                    o[ps] = s as u8;
                    ps += 1;
                    if b.cnt < 15 {
                        break;
                    }
                    s = lit.decode_ready(&mut b)?;
                }
                if (s as usize) < 256 {
                    continue;
                }
                if s == 256 {
                    return Ok(false);
                }
                if s > 285 {
                    return Err(BadData("an invalid length symbol".into()));
                }
                if b.cnt < 48 {
                    if b.data.len() - b.p >= 8 {
                        b.refill_fast();
                    } else {
                        b.refill()?;
                    }
                }
                let li = (s - 257) as usize;
                let len = LEN_BASE[li] as usize + b.take(LEN_EXTRA[li] as usize) as usize;
                let d = dist.decode_ready(&mut b)?;
                if d > 29 {
                    return Err(BadData("an invalid distance symbol".into()));
                }
                let dst = DIST_BASE[d as usize] as usize
                    + b.take(DIST_EXTRA[d as usize] as usize) as usize;
                if dst > ps {
                    return Err(BadData("a distance before the start of the data".into()));
                }
                // the wide copy writes at most 15 bytes past len (later output
                // overwrites them); the 320-byte room keeps them in bounds
                copy_match_wide(o, ps, dst, len);
                ps += len;
            }
            Ok(true)
        };
        let r = run();
        self.br = b;
        self.pos = ps;
        r
    }

    /// The slow loop: one symbol at a time, with room checks.
    fn codes(&mut self, lit: &Huffman, dist: &Huffman) -> Result<()> {
        loop {
            if !self.codes_fast(lit, dist)? {
                return Ok(());
            }
            let s = lit.decode(&mut self.br)?;
            if (s as usize) < 256 {
                self.room(1)?;
                self.out[self.pos] = s as u8;
                self.pos += 1;
                continue;
            }
            if s == 256 {
                return Ok(());
            }
            if s > 285 {
                return Err(BadData("an invalid length symbol".into()));
            }
            let li = (s - 257) as usize;
            let len = LEN_BASE[li] as usize + self.br.bits(LEN_EXTRA[li] as usize)? as usize;
            let d = dist.decode(&mut self.br)?;
            if d > 29 {
                return Err(BadData("an invalid distance symbol".into()));
            }
            let dst = DIST_BASE[d as usize] as usize
                + self.br.bits(DIST_EXTRA[d as usize] as usize)? as usize;
            if dst > self.pos {
                return Err(BadData("a distance before the start of the data".into()));
            }
            self.room(len)?;
            self.copy_match(dst, len);
        }
    }

    fn dynamic(&mut self) -> Result<()> {
        let nlit = self.br.bits(5)? as usize + 257;
        let ndist = self.br.bits(5)? as usize + 1;
        let ncl = self.br.bits(4)? as usize + 4;
        if nlit > 286 || ndist > 30 {
            return Err(BadData("too many Huffman codes".into()));
        }
        let mut cl = [0u8; 19];
        for k in 0..ncl {
            cl[CL_ORDER[k]] = self.br.bits(3)? as u8;
        }
        let clh =
            Huffman::build(&cl, 19).ok_or_else(|| BadData("an invalid code-length code".into()))?;
        let mut len = [0u8; 320];
        let mut k = 0usize;
        while k < nlit + ndist {
            let s = clh.decode(&mut self.br)?;
            if (s as usize) < 16 {
                len[k] = s as u8;
                k += 1;
                continue;
            }
            let (rep, v);
            if s == 16 {
                if k == 0 {
                    return Err(BadData("a repeat with nothing before it".into()));
                }
                v = len[k - 1];
                rep = 3 + self.br.bits(2)? as usize;
            } else if s == 17 {
                v = 0;
                rep = 3 + self.br.bits(3)? as usize;
            } else {
                v = 0;
                rep = 11 + self.br.bits(7)? as usize;
            }
            if k + rep > nlit + ndist {
                return Err(BadData("code lengths run past their count".into()));
            }
            for _ in 0..rep {
                len[k] = v;
                k += 1;
            }
        }
        if len[256] == 0 {
            return Err(BadData("a block without an end code".into()));
        }
        let lit = Huffman::build(&len[..nlit], nlit)
            .ok_or_else(|| BadData("invalid Huffman code lengths".into()))?;
        let dist = Huffman::build(&len[nlit..nlit + ndist], ndist)
            .ok_or_else(|| BadData("invalid Huffman code lengths".into()))?;
        self.codes(&lit, &dist)
    }

    /// Decode blocks until the end (or a proven full-flush boundary).
    pub(crate) fn run(&mut self) -> Result<()> {
        let mut last = false;
        while !last {
            last = self.br.bits(1)? != 0;
            let type_ = self.br.bits(2)?;
            if type_ == 0 {
                let before = self.pos;
                self.stored()?;
                if !last && self.pos == before {
                    if let Some(stop) = self.stop {
                        let at = self.consumed_stream();
                        if at >= stop {
                            self.br.check()?;
                            self.stopped_at = Some(at);
                            break;
                        }
                    }
                }
            } else if type_ == 1 {
                let (fl, fd) = (&fixed_lit(), &fixed_dist());
                self.codes(fl, fd)?;
            } else if type_ == 2 {
                self.dynamic()?;
            } else {
                return Err(BadData("an invalid block type".into()));
            }
            self.br.check()?;
        }
        self.out.truncate(self.pos);
        Ok(())
    }
}

// ----------------------------------------------------------------------
// Deflater
// ----------------------------------------------------------------------

/// The level parameters of jdai's `kLevels`: chain, lazy, nice, good, skip.
struct LevelParams {
    chain: usize,
    lazy: usize,
    nice: usize,
    good: usize,
    skip: usize,
}

const LEVELS: [LevelParams; 10] = [
    LevelParams {
        chain: 0,
        lazy: 0,
        nice: 0,
        good: 0,
        skip: 0,
    },
    LevelParams {
        chain: 4,
        lazy: 0,
        nice: 8,
        good: 4,
        skip: 5,
    },
    LevelParams {
        chain: 8,
        lazy: 0,
        nice: 16,
        good: 4,
        skip: 5,
    },
    LevelParams {
        chain: 16,
        lazy: 0,
        nice: 32,
        good: 4,
        skip: 6,
    },
    LevelParams {
        chain: 16,
        lazy: 4,
        nice: 16,
        good: 4,
        skip: 6,
    },
    LevelParams {
        chain: 32,
        lazy: 16,
        nice: 32,
        good: 8,
        skip: 7,
    },
    LevelParams {
        chain: 128,
        lazy: 16,
        nice: 128,
        good: 8,
        skip: 7,
    },
    LevelParams {
        chain: 256,
        lazy: 32,
        nice: 128,
        good: 8,
        skip: 8,
    },
    LevelParams {
        chain: 1024,
        lazy: 128,
        nice: 258,
        good: 32,
        skip: 0,
    },
    LevelParams {
        chain: 4096,
        lazy: 258,
        nice: 258,
        good: 32,
        skip: 0,
    },
];

/// One output symbol: a literal (`len == 0`, the byte in `dist_or_lit`) or a
/// match (the length in `len`, the distance in `dist_or_lit`).
#[derive(Clone, Copy)]
struct Symbol {
    len: u16,
    dist_or_lit: u16,
}

const HASH_BITS: usize = 16;
const WINDOW: usize = 32768;

struct Deflater<'a> {
    input: &'a [u8],
    n: usize,
    lp: &'static LevelParams,
    min_match: usize,
    bw: BitWriter<'a>,
    head: Vec<i32>,
    prev: Vec<i32>,
    syms: Vec<Symbol>,
    block_start: usize,
}

impl<'a> Deflater<'a> {
    fn new(inp: &'a [u8], level: usize, out: &'a mut Vec<u8>) -> Self {
        let level = level.clamp(1, 9);
        Deflater {
            input: inp,
            n: inp.len(),
            lp: &LEVELS[level],
            min_match: 3,
            bw: BitWriter::new(out),
            head: vec![-1; 1 << HASH_BITS],
            prev: vec![-1; WINDOW],
            syms: Vec::with_capacity(16384),
            block_start: 0,
        }
    }

    /// Four bytes hashed (three-byte matches are not looked for).
    fn hash(&self, i: usize) -> usize {
        let mut v = [0u8; 4];
        v.copy_from_slice(&self.input[i..i + 4]);
        let x = u32::from_le_bytes(v);
        ((x.wrapping_mul(2654435761)) >> (32 - HASH_BITS)) as usize
    }

    fn insert(&mut self, i: usize) {
        if i + 3 < self.n {
            let h = self.hash(i);
            self.prev[i & (WINDOW - 1)] = self.head[h];
            self.head[h] = i as i32;
        }
    }

    /// The longest match for position `i` (length 0 when below `min_len`).
    fn longest(&self, i: usize, min_len: usize, chain_limit: usize) -> (usize, usize) {
        if i + 3 >= self.n {
            return (0, 0);
        }
        let maxlen = std::cmp::min(258, self.n - i);
        if min_len >= maxlen {
            return (0, 0);
        }
        let mut best = min_len;
        let mut dist = 0usize;
        let mut chain = if chain_limit > 0 {
            chain_limit
        } else {
            self.lp.chain
        };
        let mut c = self.head[self.hash(i)];
        while c >= 0 && chain > 0 && i - (c as usize) <= WINDOW {
            chain -= 1;
            let ci = c as usize;
            // quick check: byte at best, and the first two
            if self.input[ci + best] == self.input[i + best]
                && self.input[ci] == self.input[i]
                && self.input[ci + 1] == self.input[i + 1]
            {
                let mut l = 2;
                'outer: while l + 8 <= maxlen {
                    let x = u64::from_le_bytes(self.input[ci + l..ci + l + 8].try_into().unwrap());
                    let y = u64::from_le_bytes(self.input[i + l..i + l + 8].try_into().unwrap());
                    if x != y {
                        l += (x ^ y).trailing_zeros() as usize / 8;
                        break 'outer;
                    }
                    l += 8;
                }
                while l < maxlen && self.input[ci + l] == self.input[i + l] {
                    l += 1;
                }
                let l = std::cmp::min(l, maxlen);
                if l > best {
                    best = l;
                    dist = i - ci;
                    if l >= self.lp.nice || l >= maxlen {
                        break;
                    }
                }
            }
            let nx = self.prev[ci & (WINDOW - 1)];
            if nx >= c {
                break; // the slot was reused by a newer position
            }
            c = nx;
        }
        if best > min_len {
            (best, dist)
        } else {
            (0, 0)
        }
    }

    /// Huffman code lengths (at most `limit` bits) for the frequencies, as
    /// jdai's `code_lengths`: package-write with the two queues, then cap and
    /// lengthen until the Kraft sum fits, spending slack on the most frequent.
    fn code_lengths(freq: &[u32], limit: usize, len: &mut [u8]) {
        for l in len.iter_mut() {
            *l = 0;
        }
        let used: Vec<usize> = (0..freq.len()).filter(|&s| freq[s] != 0).collect();
        if used.is_empty() {
            return;
        }
        if used.len() == 1 {
            len[used[0]] = 1;
            return;
        }
        // sort leaves by frequency (ties by symbol)
        let mut used = used;
        used.sort_by(|&a, &b| freq[a].cmp(&freq[b]).then(a.cmp(&b)));
        let m = used.len();
        let mut weight = vec![0u64; 2 * m];
        let mut parent = vec![-1i64; 2 * m];
        for i in 0..m {
            weight[i] = freq[used[i]] as u64;
        }
        let mut leaf = 0usize;
        let mut node = m;
        let mut next = m;
        macro_rules! take {
            () => {{
                if leaf < m && (node >= next || weight[leaf] <= weight[node]) {
                    leaf += 1;
                    leaf - 1
                } else {
                    node += 1;
                    node - 1
                }
            }};
        }
        while next < 2 * m - 1 {
            let a = take!();
            let b = take!();
            weight[next] = weight[a] + weight[b];
            parent[a] = next as i64;
            parent[b] = next as i64;
            next += 1;
        }
        let mut depth = vec![0i64; 2 * m - 1];
        for i in (0..2 * m - 1).rev() {
            if parent[i] >= 0 {
                depth[i] = depth[parent[i] as usize] + 1;
            }
        }
        // cap the lengths, then lengthen the least frequent until Kraft fits
        let mut kraft: i64 = 0;
        for i in 0..m {
            let d = std::cmp::min(depth[i] as usize, limit);
            len[used[i]] = d as u8;
            kraft += 1i64 << (limit - d);
        }
        let cap = 1i64 << limit;
        while kraft > cap {
            for i in 0..m {
                if len[used[i]] < limit as u8 {
                    kraft -= 1i64 << (limit - len[used[i]] as usize - 1);
                    len[used[i]] += 1;
                    break;
                }
            }
        }
        // spend any slack on the most frequent codes
        for i in (0..m).rev() {
            while len[used[i]] > 1 && kraft + (1i64 << (limit - len[used[i]] as usize)) <= cap {
                kraft += 1i64 << (limit - len[used[i]] as usize);
                len[used[i]] -= 1;
            }
        }
    }

    /// Canonical codes, bit-reversed for writing least significant bit first.
    fn canonical(len: &[u8], n: usize, code: &mut [u16]) {
        let mut count = [0u16; 16];
        let mut nextc = [0u16; 16];
        for s in 0..n {
            count[len[s] as usize] += 1;
        }
        count[0] = 0;
        let mut c: u16 = 0;
        for l in 1..16 {
            c = (c + count[l - 1]) << 1;
            nextc[l] = c;
        }
        for s in 0..n {
            let l = len[s] as usize;
            if l == 0 {
                code[s] = 0;
                continue;
            }
            let v = nextc[l];
            nextc[l] += 1;
            let mut rev = 0u16;
            for b in 0..l {
                rev |= ((v >> b) & 1) << (l - 1 - b);
            }
            code[s] = rev;
        }
    }

    fn write_symbols(&mut self, ll: &[u8], dl: &[u8], nlit: usize) {
        let mut lc = vec![0u16; 288];
        let mut dc = vec![0u16; 30];
        Self::canonical(ll, nlit, &mut lc);
        Self::canonical(dl, 30, &mut dc);
        for &s in &self.syms {
            if s.len == 0 {
                let sym = s.dist_or_lit as usize;
                self.bw.put(lc[sym] as u32, ll[sym] as usize);
                continue;
            }
            let li = len_code(s.len as usize);
            self.bw.put(lc[257 + li] as u32, ll[257 + li] as usize);
            self.bw.put(
                (s.len as usize - LEN_BASE[li] as usize) as u32,
                LEN_EXTRA[li] as usize,
            );
            let di = dist_code(s.dist_or_lit as usize);
            self.bw.put(dc[di] as u32, dl[di] as usize);
            self.bw.put(
                (s.dist_or_lit as usize - DIST_BASE[di] as usize) as u32,
                DIST_EXTRA[di] as usize,
            );
        }
        self.bw.put(lc[256] as u32, ll[256] as usize);
    }

    fn write_stored(&mut self, p: &[u8], last: bool) {
        let mut len = p.len();
        let mut at = 0;
        loop {
            let k = std::cmp::min(len, 65535);
            let fin = last && k == len;
            self.bw.put(if fin { 1 } else { 0 }, 1);
            self.bw.put(0, 2);
            self.bw.align();
            self.bw.put(k as u32, 16);
            self.bw.put((k ^ 0xFFFF) as u32, 16);
            self.bw.drain();
            self.bw.out.extend_from_slice(&p[at..at + k]);
            at += k;
            len -= k;
            if len == 0 {
                break;
            }
        }
    }

    /// Emit one block of the symbols gathered since the last one.
    fn flush_block(&mut self, end: usize, last: bool) {
        let mut lf = [0u32; 286];
        let mut df = [0u32; 30];
        for &s in &self.syms {
            if s.len == 0 {
                lf[s.dist_or_lit as usize] += 1;
            } else {
                lf[257 + len_code(s.len as usize)] += 1;
                df[dist_code(s.dist_or_lit as usize)] += 1;
            }
        }
        lf[256] = 1;
        let mut ll = [0u8; 286];
        let mut dl = [0u8; 30];
        Self::code_lengths(&lf, 15, &mut ll);
        Self::code_lengths(&df, 15, &mut dl);
        let mut nlit = 286;
        let mut ndist = 30;
        while nlit > 257 && ll[nlit - 1] == 0 {
            nlit -= 1;
        }
        while ndist > 1 && dl[ndist - 1] == 0 {
            ndist -= 1;
        }
        // the code-length sequence, run-length coded
        let mut seq: Vec<u8> = ll[..nlit].to_vec();
        seq.extend_from_slice(&dl[..ndist]);
        let mut rl: Vec<(u8, u8)> = Vec::new(); // symbol, extra value
        let mut i = 0;
        while i < seq.len() {
            let mut r = 1;
            while i + r < seq.len() && seq[i + r] == seq[i] {
                r += 1;
            }
            if seq[i] == 0 && r >= 3 {
                let t = std::cmp::min(r, 138);
                rl.push((
                    if t >= 11 { 18 } else { 17 },
                    if t >= 11 {
                        (t - 11) as u8
                    } else {
                        (t - 3) as u8
                    },
                ));
                i += t;
            } else if seq[i] != 0 && r >= 4 {
                rl.push((seq[i], 0));
                let t = std::cmp::min(r - 1, 6);
                rl.push((16, (t - 3) as u8));
                i += 1 + t;
            } else {
                rl.push((seq[i], 0));
                i += 1;
            }
        }
        let mut cf = [0u32; 19];
        for &(sym, _) in &rl {
            cf[sym as usize] += 1;
        }
        let mut cl = [0u8; 19];
        Self::code_lengths(&cf, 7, &mut cl);
        let mut ncl = 19;
        while ncl > 4 && cl[CL_ORDER[ncl - 1]] == 0 {
            ncl -= 1;
        }
        // costs in bits of the three ways to send the block
        let mut dyn_cost: u64 = 3 + 14 + 3 * ncl as u64;
        let mut fix_cost: u64 = 3;
        for &(sym, _) in &rl {
            dyn_cost += cl[sym as usize] as u64;
            dyn_cost += match sym {
                16 => 2,
                17 => 3,
                18 => 7,
                _ => 0,
            };
        }
        for s in 0..286 {
            let extra = if s > 256 {
                LEN_EXTRA[s - 257] as u64
            } else {
                0
            };
            dyn_cost += lf[s] as u64 * (ll[s] as u64 + extra);
            fix_cost += lf[s] as u64
                * ((if s < 144 {
                    8
                } else if s < 256 {
                    9
                } else if s < 280 {
                    7
                } else {
                    8
                }) as u64
                    + extra);
        }
        for d in 0..30 {
            dyn_cost += df[d] as u64 * (dl[d] as u64 + DIST_EXTRA[d] as u64);
            fix_cost += df[d] as u64 * (5 + DIST_EXTRA[d] as u64);
        }
        let raw = end - self.block_start;
        let stored = 3 + 7 + 32 + 8 * raw as u64 + 40 * (raw / 65535) as u64;
        if stored <= std::cmp::min(dyn_cost, fix_cost) {
            self.write_stored(&self.input[self.block_start..end], last);
        } else if fix_cost <= dyn_cost {
            let mut fl = [0u8; 288];
            let fd = [5u8; 30];
            for (s, slot) in fl.iter_mut().enumerate() {
                *slot = if s < 144 {
                    8
                } else if s < 256 {
                    9
                } else if s < 280 {
                    7
                } else {
                    8
                };
            }
            self.bw.put(if last { 1 } else { 0 }, 1);
            self.bw.put(1, 2);
            self.write_symbols(&fl, &fd, 288);
        } else {
            self.bw.put(if last { 1 } else { 0 }, 1);
            self.bw.put(2, 2);
            self.bw.put((nlit - 257) as u32, 5);
            self.bw.put((ndist - 1) as u32, 5);
            self.bw.put((ncl - 4) as u32, 4);
            for k in 0..ncl {
                self.bw.put(cl[CL_ORDER[k]] as u32, 3);
            }
            let mut cc = [0u16; 19];
            Self::canonical(&cl, 19, &mut cc);
            for &(sym, extra) in &rl {
                self.bw
                    .put(cc[sym as usize] as u32, cl[sym as usize] as usize);
                match sym {
                    16 => self.bw.put(extra as u32, 2),
                    17 => self.bw.put(extra as u32, 3),
                    18 => self.bw.put(extra as u32, 7),
                    _ => {}
                }
            }
            self.write_symbols(&ll, &dl, 286);
        }
        self.syms.clear();
        self.block_start = end;
    }

    /// Compress the whole input into blocks; `final` ends with a final block.
    fn run(&mut self, final_: bool) {
        let mut i = 0usize;
        let mut anchor = 0usize;
        let mut closed = false;
        while i < self.n {
            if self.lp.skip != 0 && i - anchor >= (1 << self.lp.skip) {
                // a long stretch without matches: these bytes go out as
                // literals unsearched
                let step = std::cmp::min((i - anchor) >> self.lp.skip, 64);
                for _ in 1..step {
                    if i + 1 >= self.n {
                        break;
                    }
                    self.syms.push(Symbol {
                        len: 0,
                        dist_or_lit: self.input[i] as u16,
                    });
                    i += 1;
                }
            }
            let (mut len, mut dist) = self.longest(i, 2, 0);
            if len < self.min_match {
                len = 0;
            }
            // lazy matching: a longer match one byte later wins
            if len >= 3 && len < self.lp.lazy && i + 1 < self.n {
                self.insert(i);
                let chain_limit = if len >= self.lp.good {
                    std::cmp::max(1, self.lp.chain / 4)
                } else {
                    0
                };
                let (l2, d2) = self.longest(i + 1, len, chain_limit);
                let l2 = if l2 < self.min_match { 0 } else { l2 };
                if l2 > len {
                    self.syms.push(Symbol {
                        len: 0,
                        dist_or_lit: self.input[i] as u16,
                    });
                    i += 1;
                    len = l2;
                    dist = d2;
                } else {
                    self.syms.push(Symbol {
                        len: len as u16,
                        dist_or_lit: dist as u16,
                    });
                    for k in 1..len {
                        self.insert(i + k);
                    }
                    i += len;
                    anchor = i;
                    if self.syms.len() >= 16000 {
                        closed = final_ && i >= self.n;
                        self.flush_block(i, closed);
                    }
                    continue;
                }
            }
            if len >= 3 {
                self.syms.push(Symbol {
                    len: len as u16,
                    dist_or_lit: dist as u16,
                });
                for k in 0..len {
                    self.insert(i + k);
                }
                i += len;
                anchor = i;
            } else {
                self.syms.push(Symbol {
                    len: 0,
                    dist_or_lit: self.input[i] as u16,
                });
                self.insert(i);
                i += 1;
            }
            if self.syms.len() >= 16000 {
                closed = final_ && i >= self.n;
                self.flush_block(i, closed);
            }
        }
        // the last block (unless a full buffer at the very end already was it)
        if !closed {
            if !self.syms.is_empty() || self.block_start < self.n || self.n == 0 {
                self.flush_block(self.n, final_);
            } else if final_ {
                self.write_stored(&[], true);
            }
        }
        if !final_ {
            self.write_stored(&[], false); // a full flush: an empty stored block
        }
        self.bw.align();
    }
}

// ----------------------------------------------------------------------
// Public entry points
// ----------------------------------------------------------------------

/// Raw DEFLATE at level 0 (stored) to 9; `final` ends the stream, else a full
/// flush ends it. `min_match` raises the shortest match (3 as usual).
pub fn deflate_raw(p: &[u8], level: i32, final_: bool, out: &mut Vec<u8>, min_match: usize) {
    if level <= 0 {
        // stored blocks only
        let mut d = Deflater::new(p, 1, out);
        d.write_stored(p, final_);
        if !final_ {
            d.write_stored(&[], false);
        }
        return;
    }
    let mut d = Deflater::new(p, level as usize, out);
    d.min_match = std::cmp::max(3, min_match);
    d.run(final_);
}

/// Raw DEFLATE data, decoded; `limit` caps the output size (0: no cap).
/// Large inputs are inflated in parallel where full-flush block boundaries
/// can be proven (the jdai/zlibmt design); the result does not depend on the
/// split.
pub fn inflate_raw(p: &[u8], limit: usize) -> Result<Vec<u8>> {
    let r = crate::streams::inflate_pieces(p, limit, 0)?;
    let mut all = Vec::with_capacity(r.total());
    for part in r.into_parts() {
        all.extend_from_slice(&part);
    }
    Ok(all)
}

/// Inflate raw DEFLATE data, reporting how many input bytes the stream took.
pub fn inflate_raw_consumed(p: &[u8], limit: usize) -> Result<(Vec<u8>, usize)> {
    let r = crate::streams::inflate_pieces(p, limit, 0)?;
    let consumed = r.consumed();
    let mut all = Vec::with_capacity(r.total());
    for part in r.into_parts() {
        all.extend_from_slice(&part);
    }
    Ok((all, consumed))
}

/// Serial inflate from input offset `at`, after the output already in
/// `history` (jdai's `inflate_from`; the serial half of the parallel inflate).
/// Returns the output (history first) and the stream offset the stream ended
/// at.
pub(crate) fn inflate_from(
    p: &[u8],
    at: usize,
    history: Vec<u8>,
    limit: usize,
) -> Result<(Vec<u8>, usize)> {
    let mut f = Inflater::new(&p[at..], history, 0, limit);
    f.base = at;
    let hlen = f.out.len();
    f.pos = hlen;
    let want = std::cmp::min(
        if limit != 0 { limit } else { usize::MAX },
        hlen + std::cmp::max((p.len() - at) * 4, 4096),
    );
    if f.out.is_empty() {
        // zeroed by the allocator (fresh pages for a large buffer), not by a
        // pass of writes
        f.out = vec![0u8; want];
    } else if want > f.out.len() {
        f.out.resize(want, 0);
    }
    f.run()?;
    let consumed = at + f.br.consumed();
    Ok((f.out, consumed))
}

// ----------------------------------------------------------------------
// Tests
// ----------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Compress then inflate, checking the round trip.
    fn roundtrip(data: &[u8], level: i32) {
        let mut comp = Vec::new();
        deflate_raw(data, level, true, &mut comp, 3);
        let back = inflate_raw(&comp, 0).unwrap();
        assert_eq!(back, data, "round trip failed at level {}", level);
    }

    fn pseudo_random(len: usize, seed: u32) -> Vec<u8> {
        let mut x = seed;
        (0..len)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 16) as u8
            })
            .collect()
    }

    #[test]
    fn stored_level0() {
        let data = b"hello world".to_vec();
        let mut comp = Vec::new();
        deflate_raw(&data, 0, true, &mut comp, 3);
        assert_eq!(inflate_raw(&comp, 0).unwrap(), data);
    }

    #[test]
    fn roundtrips_all_levels() {
        let cases: Vec<Vec<u8>> = vec![
            vec![],
            b"a".to_vec(),
            b"aaaaaaaaaa".to_vec(),
            b"the quick brown fox jumps over the lazy dog".to_vec(),
            (0..=255u32).map(|i| i as u8).collect(),
            pseudo_random(1000, 42),
            pseudo_random(100_000, 7),
            vec![0u8; 200_000],
            // text-like: repetitive with variety
            b"hello ".iter().copied().cycle().take(60_000).collect(),
        ];
        for (ci, data) in cases.iter().enumerate() {
            for level in 0..=9 {
                roundtrip(data, level);
            }
            let _ = ci;
        }
    }

    #[test]
    fn empty_and_tiny() {
        let mut comp = Vec::new();
        deflate_raw(&[], 6, true, &mut comp, 3);
        assert_eq!(inflate_raw(&comp, 0).unwrap(), Vec::<u8>::new());
        // a full flush on an empty stream: the mark alone carries no end
        // block, so a raw inflate runs past it and fails, as jdai's does;
        // the zlib and gzip wrappers know the stream length and stop at it
        let mut comp = Vec::new();
        deflate_raw(&[], 6, false, &mut comp, 3);
        assert!(inflate_raw(&comp, 0).is_err());
    }

    #[test]
    fn limit_is_enforced() {
        let data = vec![7u8; 100_000];
        let mut comp = Vec::new();
        deflate_raw(&data, 6, true, &mut comp, 3);
        assert!(inflate_raw(&comp, 1000).is_err());
        assert_eq!(inflate_raw(&comp, 100_000).unwrap().len(), 100_000);
    }

    #[test]
    fn truncated_input_fails() {
        let data = pseudo_random(5000, 3);
        let mut comp = Vec::new();
        deflate_raw(&data, 6, true, &mut comp, 3);
        for cut in [1, comp.len() / 2, comp.len() - 1] {
            assert!(inflate_raw(&comp[..cut], 0).is_err(), "cut at {}", cut);
        }
    }

    #[test]
    fn corrupt_bit_fails_or_roundtrips() {
        let data = pseudo_random(2000, 11);
        let mut comp = Vec::new();
        deflate_raw(&data, 6, true, &mut comp, 3);
        // flipping a bit either fails or gives different data; it must not panic
        for i in (0..comp.len()).step_by(97) {
            let mut bad = comp.clone();
            bad[i] ^= 1;
            let _ = inflate_raw(&bad, 0);
        }
    }

    #[test]
    fn block_splitting_at_16k() {
        // more than 16000 symbols forces a block split mid-stream
        let data: Vec<u8> = (0..60_000u32).map(|i| (i % 251) as u8).collect();
        roundtrip(&data, 6);
        roundtrip(&data, 9);
    }

    #[test]
    fn matches_at_max_length() {
        // a run long enough for 258-byte matches repeated
        let data: Vec<u8> = b"abcdefgh".iter().copied().cycle().take(3200).collect();
        roundtrip(&data, 9);
        let data: Vec<u8> = (0..300u32).flat_map(|i| vec![i as u8; 258]).collect();
        roundtrip(&data, 9);
    }

    #[test]
    fn canonical_codes_match_rfc() {
        // lengths 1..5 are the classic textbook example: canonical codes
        // 0, 2, 6, 14, 30, written least-significant-bit first, so the
        // stored values are their bit reversals 0, 1, 3, 7, 15
        let len = [1u8, 2, 3, 4, 5];
        let mut code = [0u16; 5];
        Deflater::canonical(&len, 5, &mut code);
        assert_eq!(code, [0u16, 1, 3, 7, 15]);
    }
}
