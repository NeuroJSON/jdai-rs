// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The bit streams of jdai's zstd coder (port of `zstd.cpp` "Bit streams"):
//! a backward reader that consumes a stream from its last byte down, the
//! forward writer its inverse, and the little-endian forward reader used for
//! FSE table descriptions.

use crate::Result;

/// The index of the highest set bit (31 - leading zeros); `v` must be non-zero.
#[inline]
pub fn highbit32(v: u32) -> i32 {
    31 - v.leading_zeros() as i32
}

/// Append the `n` low bytes of `v`, least significant first.
pub fn put_le(out: &mut Vec<u8>, v: u64, n: usize) {
    for k in 0..n {
        out.push((v >> (8 * k)) as u8);
    }
}

/// Read a little-endian u32 from `p` (bounds-checked; callers validate first).
#[inline]
pub fn rd32(p: &[u8], at: usize) -> u32 {
    // one range check and one 4-byte load, not four checked byte loads: this
    // sits on the bit-stream reload path (the C++ reads it with a memcpy)
    let mut b = [0u8; 4];
    b.copy_from_slice(&p[at..at + 4]);
    u32::from_le_bytes(b)
}

/// Read a little-endian u64 from `p` (bounds-checked; callers validate first).
#[inline]
pub fn rd64(p: &[u8], at: usize) -> u64 {
    // one range check and one 8-byte load, not eight checked byte loads: this
    // sits on the bit-stream reload path (the C++ reads it with a memcpy)
    let mut b = [0u8; 8];
    b.copy_from_slice(&p[at..at + 8]);
    u64::from_le_bytes(b)
}

/// A backward bit stream: written forward, read from its last byte down.
///
/// The reader keeps the 8 bytes at `ptr` in a 64-bit box and counts the bits
/// used from its top. Reading past the start of the stream gives zero bits and
/// marks the stream as overrun (the C++ keeps raw pointers; this port indexes
/// a slice, which is the same bytes with a bounds check).
pub struct BackReader<'a> {
    start: &'a [u8],
    ptr: usize,
    box_: u64,
    used: u32,
}

impl<'a> BackReader<'a> {
    /// The stream `p[0..n]`; the last byte must carry the end mark (a 1 bit
    /// above the data's bits), as every writer here leaves it.
    pub fn new(p: &'a [u8]) -> Result<BackReader<'a>> {
        Self::with_end(p, p.len())
    }

    /// The stream `p[0..end]` of the buffer `p` (the C++ takes a length).
    pub fn with_end(p: &'a [u8], end: usize) -> Result<BackReader<'a>> {
        if end > p.len() {
            return Err(crate::BadData("zstd: a stream past its buffer".into()));
        }
        let q = &p[..end];
        if q.is_empty() || q[end - 1] == 0 {
            return Err(crate::BadData(
                "zstd: a bit stream without its end mark".into(),
            ));
        }
        let mark = 8 - highbit32(q[end - 1] as u32) as u32; // the padding and the mark
        let (ptr, box_, used) = if end >= 8 {
            (end - 8, rd64(q, end - 8), mark)
        } else {
            let mut b = [0u8; 8];
            b[..end].copy_from_slice(q);
            (0, u64::from_le_bytes(b), 8 * (8 - end) as u32 + mark)
        };
        Ok(BackReader {
            start: q,
            ptr,
            box_,
            used,
        })
    }

    fn reload(&mut self) {
        if self.used >= 8 && self.ptr > 0 {
            let step = std::cmp::min((self.used >> 3) as usize, self.ptr);
            self.ptr -= step;
            self.used -= 8 * step as u32;
            self.box_ = rd64(self.start, self.ptr);
        }
    }

    /// The next `n` bits (`n <= 32`).
    pub fn peek(&mut self, n: u32) -> u64 {
        if self.used + n > 64 {
            self.reload();
        }
        if n == 0 {
            return 0;
        }
        if self.used + n <= 64 {
            return (self.box_ << self.used) >> (64 - n);
        }
        if self.used >= 64 {
            return 0;
        }
        let have = 64 - self.used; // the rest of the stream; the missing low bits are zero
        ((self.box_ << self.used) >> (64 - have)) << (n - have)
    }

    /// Consume and return the next `n` bits.
    pub fn read(&mut self, n: u32) -> u64 {
        let v = self.peek(n);
        self.used += n;
        v
    }

    /// Read past the start of the stream (zero bits from there on).
    pub fn overrun(&self) -> bool {
        self.ptr == 0 && self.used > 64
    }

    /// Every bit of the stream consumed, down to its last byte.
    pub fn done(&self) -> bool {
        self.ptr == 0 && self.used == 64
    }

    /// Bytes left between the window and the start (the fast paths use it).
    #[inline]
    pub fn far(&self, k: usize) -> bool {
        self.ptr >= k
    }

    /// The 8-byte window and its used-bit count (the unchecked fast path).
    #[inline]
    pub fn box_and_used(&self) -> (u64, u32) {
        (self.box_, self.used)
    }

    /// Where the window starts and how many of its bits are used.
    #[inline]
    pub fn place(&self) -> (usize, u32) {
        (self.ptr, self.used)
    }

    /// Put the window at `ptr` with `used` of its bits used (after a fast
    /// loop that kept its own windows).
    pub fn jump(&mut self, ptr: usize, used: u32) {
        self.ptr = ptr;
        self.used = used;
        self.box_ = rd64(self.start, ptr);
    }

    /// The stream's bytes.
    #[inline]
    pub fn bytes(&self) -> &'a [u8] {
        self.start
    }

    /// Move the window back by whole bytes and reload it (the unchecked fast
    /// path's reload; the caller keeps `ptr >= 8` bytes from the start).
    #[inline]
    pub fn reload_fast(&mut self) {
        self.ptr -= (self.used >> 3) as usize;
        self.used &= 7;
        self.box_ = rd64(self.start, self.ptr);
    }

    /// Set the used-bit count (the Huffman symbol path adds the code length).
    #[inline]
    pub fn set_used(&mut self, used: u32) {
        self.used = used;
    }

    /// The public reload (keeps fewer than 8 bits used when it can).
    #[inline]
    pub fn reload_pub(&mut self) {
        self.reload();
    }
}

/// A forward bit stream that a [`BackReader`] reads in reverse.
pub struct BackWriter {
    pub out: Vec<u8>,
    buf: u64,
    cnt: i32,
}

impl BackWriter {
    pub fn new() -> BackWriter {
        BackWriter {
            out: Vec::new(),
            buf: 0,
            cnt: 0,
        }
    }

    #[inline]
    pub fn put(&mut self, v: u64, n: i32) {
        if n == 0 {
            return;
        }
        self.buf |= (v & ((1u64 << n) - 1)) << self.cnt; // n <= 32 and cnt < 32: fits
        self.cnt += n;
        if self.cnt >= 32 {
            let lo = self.buf as u32;
            self.out.extend_from_slice(&lo.to_le_bytes());
            self.buf >>= 32;
            self.cnt -= 32;
        }
    }

    /// The end mark, then the bits held.
    #[cfg(test)]
    pub fn finish(&mut self) {
        self.put(1, 1);
        self.flush();
    }

    /// Write out the bits held, padding the last byte with zeros.
    pub fn flush(&mut self) {
        while self.cnt > 0 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.cnt -= 8;
        }
        self.buf = 0;
        self.cnt = 0;
    }
}

/// Bits written first to last into memory the caller has sized: 8 bytes more
/// than the bits need (the C++ `BitOut`). At most 56 bits between two calls of
/// [`BitOut::flush`]. A [`BackReader`] reads them in reverse.
pub struct BitOut<'a> {
    out: &'a mut [u8],
    at: usize,
    buf: u64,
    cnt: u32,
}

impl<'a> BitOut<'a> {
    pub fn new(out: &'a mut [u8]) -> BitOut<'a> {
        BitOut {
            out,
            at: 0,
            buf: 0,
            cnt: 0,
        }
    }

    /// Add `n` bits; `v` has no others set.
    #[inline(always)]
    pub fn add(&mut self, v: u64, n: u32) {
        self.buf |= v << (self.cnt & 63);
        self.cnt += n;
    }

    #[inline(always)]
    pub fn flush(&mut self) {
        self.out[self.at..self.at + 8].copy_from_slice(&self.buf.to_le_bytes());
        self.at += (self.cnt >> 3) as usize;
        self.buf >>= self.cnt & 56;
        self.cnt &= 7;
    }

    /// The end mark and the last byte; returns the stream's size.
    pub fn finish(mut self) -> usize {
        self.add(1, 1);
        self.flush();
        self.at + usize::from(self.cnt > 0)
    }
}

/// A forward little-endian bit reader (FSE table descriptions).
pub struct FwdReader<'a> {
    p: &'a [u8],
    n: usize,
    bit: usize,
}

impl<'a> FwdReader<'a> {
    pub fn new(p: &'a [u8]) -> FwdReader<'a> {
        FwdReader {
            p,
            n: p.len(),
            bit: 0,
        }
    }

    pub fn peek(&self, k: u32) -> u32 {
        let mut w = 0u64;
        let byte = self.bit >> 3;
        for i in 0..8 {
            if byte + i < self.n {
                w |= (self.p[byte + i] as u64) << (8 * i);
            }
        }
        ((w >> (self.bit & 7)) & ((1u64 << k) - 1)) as u32
    }

    pub fn skip(&mut self, k: u32) -> Result<()> {
        self.bit += k as usize;
        if self.bit > self.n * 8 {
            return Err(crate::BadData(
                "zstd: a table description runs past its data".into(),
            ));
        }
        Ok(())
    }

    pub fn bit(&self) -> usize {
        self.bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn put_le_bytes() {
        let mut v = Vec::new();
        put_le(&mut v, 0xFD2FB528, 4);
        assert_eq!(v, vec![0x28, 0xB5, 0x2F, 0xFD]);
    }

    #[test]
    fn roundtrip_bits() {
        // write a few fields forward, read them back backward
        let mut w = BackWriter::new();
        w.put(0b1011, 4);
        w.put(0x3F, 6);
        w.put(1, 1);
        w.finish();
        let mut r = BackReader::new(&w.out).unwrap();
        assert_eq!(r.read(1), 1);
        assert_eq!(r.read(6), 0x3F);
        assert_eq!(r.read(4), 0b1011);
        assert!(r.done());
    }

    #[test]
    fn end_mark_required() {
        assert!(BackReader::new(&[0x00]).is_err());
        assert!(BackReader::new(&[]).is_err());
    }

    #[test]
    fn short_stream() {
        // a 1-byte stream: 3 data bits plus the mark, packed from bit 0 up.
        // The reader takes bits from the top of the zero-extended box down,
        // so the first bit read is the highest data bit (the 3rd one written)
        let mut w = BackWriter::new();
        w.put(0b101, 3);
        w.finish();
        assert_eq!(w.out, [0b0000_1101]);
        let mut r = BackReader::new(&w.out).unwrap();
        assert_eq!(r.read(1), 1); // box bit 2 (the last data bit)
        assert_eq!(r.read(3), 2); // box bits 1..0 zero-extended: 0b010
    }

    #[test]
    fn peek_past_start_is_zero() {
        let mut w = BackWriter::new();
        w.put(1, 1);
        w.finish();
        let mut r = BackReader::new(&w.out).unwrap();
        assert_eq!(r.read(1), 1);
        // the one data bit is consumed: the stream is done, not overrun
        // (overrun needs a read past the last byte)
        assert!(r.done());
        assert!(!r.overrun());
        assert_eq!(r.peek(8), 0);
        r.read(1);
        assert!(r.overrun());
    }

    #[test]
    fn fwd_reader_bits() {
        let p = [0b0011_0101u8, 0b1100_1010];
        let mut r = FwdReader::new(&p);
        assert_eq!(r.peek(4), 0b0101);
        r.skip(4).unwrap();
        assert_eq!(r.peek(4), 0b0011);
        r.skip(4).unwrap();
        // bit 8 starts the second byte; the eight bits past the buffer read
        // as zero, so the word holds just that byte
        assert_eq!(r.peek(8), 0b1100_1010);
        assert!(r.skip(20).is_err());
    }

    #[test]
    fn highbit_and_ctz() {
        assert_eq!(highbit32(1), 0);
        assert_eq!(highbit32(255), 7);
        assert_eq!(highbit32(1 << 31), 31);
    }
}
