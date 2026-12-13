// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Decoding zstd frames (port of `zstd.cpp` "Decoding a frame"): literals,
//! sequence tables, the block decoder, frame headers, the serial and the
//! parallel decoders, and the `zstd_decompress*` entry points.

use super::bits::{rd32, BackReader};
use super::fse::{default_table, read_fse, FseEntry, FseTable, LL_BASE, LL_BITS, ML_BASE, ML_BITS};
use super::huffman::{huf_four, huf_stream, read_huf, HufTable};
use crate::checksums::xxh64;
use crate::shuffle::{unshuffle_bytes, unshuffle_planes};
use crate::{parallel, BadData, Result};

/// Slack after a block's output (the wide copies may write into it).
pub const SLACK: usize = 32;
/// The most a block decodes to.
pub const BLOCK_MAX: usize = 128 << 10;
/// The zstd frame magic, little-endian.
pub const MAGIC: u32 = 0xFD2FB528;

fn corrupt(what: &str) -> BadData {
    BadData(format!("zstd: {}", what))
}

/// How many streams the parallel frame decoder took as a whole. The serial
/// fallback writes the same bytes, so only a counter tells the two paths
/// apart; tests read it to prove the fast path really runs.
#[cfg(test)]
pub static PARALLEL_DECODES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// A decoding state for sequences: the code's value base and extra bits, and
/// the next state.
#[derive(Clone, Copy)]
pub struct SeqEntry {
    pub value: u32,
    pub next: u16,
    pub nbits: u8,
    pub extra: u8,
}

/// Everything a frame carries between its blocks.
pub struct FrameState {
    huf: HufTable,
    have_huf: bool,
    ll: FseTable,
    of: FseTable,
    ml: FseTable,
    have: [bool; 3],
    rep: [u32; 3],
    seq: [Vec<SeqEntry>; 3],
    lit: Vec<u8>,
    nlit: usize,
}

impl FrameState {
    fn new() -> FrameState {
        FrameState {
            huf: HufTable::default(),
            have_huf: false,
            ll: FseTable::default(),
            of: FseTable::default(),
            ml: FseTable::default(),
            have: [false; 3],
            rep: [1, 4, 8],
            seq: [Vec::new(), Vec::new(), Vec::new()],
            lit: Vec::new(),
            nlit: 0,
        }
    }

    fn table(&self, which: usize) -> &FseTable {
        if which == 0 {
            &self.ll
        } else if which == 1 {
            &self.of
        } else {
            &self.ml
        }
    }

    fn set_table(&mut self, which: usize, t: FseTable) {
        if which == 0 {
            self.ll = t;
        } else if which == 1 {
            self.of = t;
        } else {
            self.ml = t;
        }
    }
}

/// Decode the literals section at `p` into `fs.lit`; returns the bytes it
/// used.
fn literals(fs: &mut FrameState, p: &[u8]) -> Result<usize> {
    if p.is_empty() {
        return Err(corrupt("a missing literals section"));
    }

    let type_ = p[0] & 3;
    let sf = (p[0] >> 2) & 3;
    let size;
    let hdr;

    if type_ < 2 {
        if sf & 1 == 0 {
            size = (p[0] >> 3) as usize;
            hdr = 1;
        } else if sf == 1 {
            if p.len() < 2 {
                return Err(corrupt("a truncated literals header"));
            }
            size = (p[0] >> 4) as usize + ((p[1] as usize) << 4);
            hdr = 2;
        } else {
            if p.len() < 3 {
                return Err(corrupt("a truncated literals header"));
            }
            size = (p[0] >> 4) as usize + ((p[1] as usize) << 4) + ((p[2] as usize) << 12);
            hdr = 3;
        }

        if size > BLOCK_MAX {
            return Err(corrupt("literals larger than a block"));
        }

        if type_ == 0 {
            if hdr + size > p.len() {
                return Err(corrupt("truncated raw literals"));
            }
            fs.lit.clear();
            fs.lit.extend_from_slice(&p[hdr..hdr + size]);
            fs.lit.resize(size + SLACK, 0);
            fs.nlit = size;
            return Ok(hdr + size);
        }

        if hdr + 1 > p.len() {
            return Err(corrupt("truncated RLE literals"));
        }
        fs.lit.clear();
        fs.lit.resize(size + SLACK, p[hdr]);
        fs.nlit = size;
        return Ok(hdr + 1);
    }

    hdr = if sf < 2 {
        3
    } else if sf == 2 {
        4
    } else {
        5
    };
    if p.len() < hdr {
        return Err(corrupt("a truncated literals header"));
    }

    let mut bits = 0u64;
    for (k, &b) in p[..hdr].iter().enumerate() {
        bits |= (b as u64) << (8 * k);
    }
    bits >>= 4;
    let w: u32 = if sf < 2 {
        10
    } else if sf == 2 {
        14
    } else {
        18
    };
    let regen = (bits & ((1u64 << w) - 1)) as usize;
    let comp = ((bits >> w) & ((1u64 << w) - 1)) as usize;
    let four = sf != 0;

    if regen > BLOCK_MAX || hdr + comp > p.len() {
        return Err(corrupt("literals larger than a block"));
    }

    let mut q = &p[hdr..];
    let mut left = comp;

    if type_ == 2 {
        // the tree description stays inside the literals section: C++ passes
        // the section's remaining length, so a corrupt one is rejected there
        // rather than reading the sequences that follow
        let (h, used) = read_huf(&q[..left])?;
        fs.huf = h;
        fs.have_huf = true;
        q = &q[used..];
        left -= used;
    } else if !fs.have_huf {
        return Err(corrupt("literals reuse a Huffman tree that does not exist"));
    }

    fs.lit.clear();
    fs.lit.resize(regen + SLACK, 0);
    fs.nlit = regen;

    if !four {
        huf_stream(&fs.huf, &q[..left], &mut fs.lit[..regen])?;
    } else {
        if left < 6 {
            return Err(corrupt("a truncated jump table"));
        }
        let s1 = u16::from_le_bytes([q[0], q[1]]) as usize;
        let s2 = u16::from_le_bytes([q[2], q[3]]) as usize;
        let s3 = u16::from_le_bytes([q[4], q[5]]) as usize;
        if 6 + s1 + s2 + s3 > left {
            return Err(corrupt("a jump table past its data"));
        }
        let seg = regen.div_ceil(4);
        if regen < 3 * seg {
            return Err(corrupt("too few literals for four streams"));
        }
        // the four streams live inside the literals section only: `q` runs to
        // the end of the block, so the last stream is bounded by `left` (the
        // section's remaining bytes) rather than by the slice's end — C++
        // passes an explicit size for each stream for the same reason
        let s4 = left - 6 - s1 - s2 - s3;
        let d = &q[6..];
        let parts: [&[u8]; 4] = [
            &d[..s1],
            &d[s1..s1 + s2],
            &d[s1 + s2..s1 + s2 + s3],
            &d[s1 + s2 + s3..s1 + s2 + s3 + s4],
        ];
        huf_four(&fs.huf, parts, &mut fs.lit[..regen], seg, regen)?;
    }

    Ok(hdr + comp)
}

/// Read or reuse one sequence table; returns the bytes the description used.
fn table_read(fs: &mut FrameState, which: usize, mode: i32, p: &[u8]) -> Result<usize> {
    let max_symbol = if which == 0 {
        35
    } else if which == 1 {
        31
    } else {
        52
    };
    let max_log = if which == 1 { 8 } else { 9 };

    match mode {
        0 => {
            let t = default_table(which as i32);
            fs.set_table(which, t);
            fs.have[which] = true;
            Ok(0)
        }
        1 => {
            if p.is_empty() || p[0] > max_symbol as u8 {
                return Err(corrupt("a bad RLE sequence symbol"));
            }
            let t = FseTable {
                log: 0,
                e: vec![FseEntry {
                    symbol: p[0] as u16,
                    nbits: 0,
                    base: 0,
                }],
            };
            fs.set_table(which, t);
            fs.have[which] = true;
            Ok(1)
        }
        2 => {
            let (t, used) = read_fse(p, max_log, max_symbol)?;
            fs.set_table(which, t);
            fs.have[which] = true;
            Ok(used)
        }
        _ => {
            if !fs.have[which] {
                return Err(corrupt("a sequence table repeats one that does not exist"));
            }
            Ok(0)
        }
    }
}

/// Read or reuse a table, then refresh its sequence entries.
fn table_for(fs: &mut FrameState, which: usize, mode: i32, p: &[u8]) -> Result<usize> {
    let used = table_read(fs, which, mode, p)?;

    if mode != 3 {
        let t = fs.table(which).clone();
        let q = &mut fs.seq[which];
        q.clear();
        q.reserve(t.e.len());

        for e in t.e.iter() {
            let sym = e.symbol as usize;
            let (value, extra) = if which == 0 {
                (LL_BASE[sym], LL_BITS[sym])
            } else if which == 1 {
                (1u32 << sym, sym as u8)
            } else {
                (ML_BASE[sym], ML_BITS[sym])
            };
            q.push(SeqEntry {
                value,
                next: e.base,
                nbits: e.nbits,
                extra,
            });
        }
    }

    Ok(used)
}

/// Copy `n` bytes from `src` to `dst`, 16 at a time where the slice allows
/// (the C++ `wide_copy` writes up to 15 bytes past `dst + n` into the
/// buffer's slack; here the slices are exact, which the block decoder's
/// size checks make equivalent).
#[inline]
fn wide_copy(dst: &mut [u8], src: &[u8], n: usize) {
    let mut k = 0;
    while k + 16 <= n {
        dst[k..k + 16].copy_from_slice(&src[k..k + 16]);
        k += 16;
    }
    if k < n {
        dst[k..n].copy_from_slice(&src[k..n]);
    }
}

/// The match copy of a block: `out[d..]` receives `ml` bytes from `out[s..]`
/// (the two ranges may overlap; the C++ copies forward 8 or 16 bytes at a
/// time, which is what makes an overlapping copy well defined).
fn match_copy(out: &mut [u8], s: usize, d: usize, ml: usize, off: usize) {
    if off >= 16 {
        // the source is at least 16 bytes behind: forward 16-byte chunks never
        // read a byte they write in the same chunk
        let mut i = 0;
        while i + 16 <= ml {
            let (left, right) = out.split_at_mut(d + i);
            let src = &left[s + i..s + i + 16];
            right[..16].copy_from_slice(src);
            i += 16;
        }
        if i < ml {
            let n = ml - i;
            let (left, right) = out.split_at_mut(d + i);
            let src = &left[s + i..s + i + n];
            right[..n].copy_from_slice(src);
        }
    } else if off >= 8 {
        let mut i = 0;
        while i + 8 <= ml {
            let (left, right) = out.split_at_mut(d + i);
            let src = &left[s + i..s + i + 8];
            right[..8].copy_from_slice(src);
            i += 8;
        }
        if i < ml {
            let n = ml - i;
            let (left, right) = out.split_at_mut(d + i);
            let src = &left[s + i..s + i + n];
            right[..n].copy_from_slice(src);
        }
    } else if off == 1 {
        let v = out[s];
        out[d..d + ml].fill(v); // a run of one byte (common in shuffled planes)
    } else {
        // a short period: the first 8 bytes one by one, then 8 at a time from
        // step back (the smallest multiple of the period at least 8, so a copy
        // never reads bytes it writes); step < 8 + off keeps the source at or
        // after s
        let head = std::cmp::min(ml, 8);
        for i in 0..head {
            out[d + i] = out[s + i];
        }
        let step = 8usize.div_ceil(off) * off;
        let mut i = 8;
        while i + 8 <= ml {
            let (left, right) = out.split_at_mut(d + i);
            let src = &left[d + i - step..d + i - step + 8];
            right[..8].copy_from_slice(src);
            i += 8;
        }
        if i < ml {
            let n = ml - i;
            let (left, right) = out.split_at_mut(d + i);
            let src = &left[d + i - step..d + i - step + n];
            right[..n].copy_from_slice(src);
        }
    }
}

/// The fast-path read: the next `nb` bits from the window, advancing the used
/// count (the caller keeps the stream at least 24 bytes from its start, so
/// the reloads stay inside and each group fits the 64-bit box).
#[inline]
fn get_fast(br: &mut BackReader, nb: u32) -> u32 {
    let (b, used) = br.box_and_used();
    // the two-step shift avoids a shift by 64 when nb is 0
    let v = ((b << used) >> 1) >> (63 - nb);
    br.set_used(used + nb);
    v as u32
}

/// Decode a compressed block into `out[pos..]`; returns the new end (an index
/// into `out`). `base` is where the frame's data started in `out`.
fn block(fs: &mut FrameState, p: &[u8], out: &mut [u8], base: usize, pos: usize) -> Result<usize> {
    let mut at = literals(fs, p)?;

    if at >= p.len() {
        return Err(corrupt("a missing sequences section"));
    }

    let mut nseq = p[at] as usize;

    if nseq >= 128 {
        if nseq >= 255 {
            if at + 3 > p.len() {
                return Err(corrupt("a truncated sequence count"));
            }
            nseq = p[at + 1] as usize + ((p[at + 2] as usize) << 8) + 0x7F00;
            at += 3;
        } else {
            if at + 2 > p.len() {
                return Err(corrupt("a truncated sequence count"));
            }
            nseq = ((nseq - 128) << 8) + p[at + 1] as usize;
            at += 2;
        }
    } else {
        at += 1;
    }

    let d_end = pos + BLOCK_MAX;
    let mut lit_at = 0usize; // index into fs.lit
    let mut d = pos;
    let mut r0 = fs.rep[0];
    let mut r1 = fs.rep[1];
    let mut r2 = fs.rep[2];

    if nseq > 0 {
        if at >= p.len() {
            return Err(corrupt("missing sequence modes"));
        }
        let modes = p[at];
        at += 1;

        if modes & 3 != 0 {
            return Err(corrupt("reserved sequence mode bits are set"));
        }

        at += table_for(fs, 0, (modes >> 6) as i32, &p[at..])?;
        at += table_for(fs, 1, ((modes >> 4) & 3) as i32, &p[at..])?;
        at += table_for(fs, 2, ((modes >> 2) & 3) as i32, &p[at..])?;

        if at > p.len() {
            return Err(corrupt("sequence tables run past the block"));
        }

        let mut br = BackReader::with_end(&p[at..], p.len() - at)?;
        // the tables are read-only here; clone them so the frame state stays
        // borrow-free across the sequence loop
        let tl: Vec<SeqEntry> = fs.seq[0].clone();
        let to: Vec<SeqEntry> = fs.seq[1].clone();
        let tm: Vec<SeqEntry> = fs.seq[2].clone();
        let mut sl = br.read(fs.ll.log as u32) as usize;
        let mut so = br.read(fs.of.log as u32) as usize;
        let mut sm = br.read(fs.ml.log as u32) as usize;

        for k in 0..nseq {
            let el = tl[sl];
            let eo = to[so];
            let em = tm[sm];
            let (ofv, ml, ll);

            if br.far(24) {
                // far from the start: unchecked reads inside the stream
                br.reload_fast();
                ofv = eo.value + get_fast(&mut br, eo.extra as u32);

                if eo.extra > 24 {
                    br.reload_fast();
                }

                ml = em.value + get_fast(&mut br, em.extra as u32);
                ll = el.value + get_fast(&mut br, el.extra as u32);

                if k + 1 < nseq {
                    br.reload_fast();
                    sl = el.next as usize + get_fast(&mut br, el.nbits as u32) as usize;
                    sm = em.next as usize + get_fast(&mut br, em.nbits as u32) as usize;
                    so = eo.next as usize + get_fast(&mut br, eo.nbits as u32) as usize;
                }
            } else {
                ofv = eo.value + br.read(eo.extra as u32) as u32;
                ml = em.value + br.read(em.extra as u32) as u32;
                ll = el.value + br.read(el.extra as u32) as u32;

                if k + 1 < nseq {
                    sl = el.next as usize + br.read(el.nbits as u32) as usize;
                    sm = em.next as usize + br.read(em.nbits as u32) as usize;
                    so = eo.next as usize + br.read(eo.nbits as u32) as usize;
                }
            }

            // offsets: real ones are 3 past their value; 1..3 name the repeat history
            let off;
            if ofv > 3 {
                off = ofv - 3;
                r2 = r1;
                r1 = r0;
                r0 = off;
            } else {
                let idx = ofv - (if ll == 0 { 0 } else { 1 });
                if idx == 0 {
                    off = r0;
                } else {
                    off = if idx == 1 {
                        r1
                    } else if idx == 2 {
                        r2
                    } else {
                        r0 - 1
                    };
                    if off == 0 {
                        return Err(corrupt("a repeat offset of zero"));
                    }
                    if idx != 1 {
                        r2 = r1;
                    }
                    r1 = r0;
                    r0 = off;
                }
            }

            if ll as usize > fs.nlit - lit_at {
                return Err(corrupt("sequences use more literals than the block has"));
            }
            if ll as usize + ml as usize > d_end - d {
                return Err(corrupt("a block that decodes to more than 128 KiB"));
            }

            wide_copy(&mut out[d..], &fs.lit[lit_at..], ll as usize);
            lit_at += ll as usize;
            d += ll as usize;

            if off as usize > d - base {
                return Err(corrupt("a match before the start of the frame"));
            }

            let s = d - off as usize;
            match_copy(out, s, d, ml as usize, off as usize);
            d += ml as usize;
        }

        fs.rep = [r0, r1, r2];

        if !br.done() {
            return Err(corrupt("a sequence stream with bits left over or missing"));
        }
    } else if at != p.len() {
        return Err(corrupt("bytes after a block without sequences"));
    }

    let rest = fs.nlit - lit_at;
    if rest > d_end - d {
        return Err(corrupt("a block that decodes to more than 128 KiB"));
    }
    out[d..d + rest].copy_from_slice(&fs.lit[lit_at..lit_at + rest]);
    Ok(d + rest)
}

/// A frame's header at `at` (after the magic number).
pub struct FrameHeader {
    pub at: usize,
    pub fcs: u64,
    pub checksum: bool,
}

fn frame_header(p: &[u8], at_in: usize) -> Result<FrameHeader> {
    let mut at = at_in;
    let mut h = FrameHeader {
        at: 0,
        fcs: !0u64,
        checksum: false,
    };

    if at >= p.len() {
        return Err(corrupt("a truncated frame header"));
    }
    let fhd = p[at];
    at += 1;
    let fcs_flag = (fhd >> 6) as i32;
    let single = (fhd >> 5) & 1;
    h.checksum = (fhd >> 2) & 1 != 0;
    let did_flag = (fhd & 3) as i32;

    if fhd & 8 != 0 {
        return Err(corrupt("a reserved frame header bit is set"));
    }
    if single == 0 {
        at += 1; // the window descriptor (blocks are checked against data instead)
    }

    let did_bytes = match did_flag {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 4,
    };
    let fcs_bytes = match fcs_flag {
        0 => {
            if single == 1 {
                1
            } else {
                0
            }
        }
        1 => 2,
        2 => 4,
        _ => 8,
    };

    if at + did_bytes + fcs_bytes > p.len() {
        return Err(corrupt("a truncated frame header"));
    }

    let mut did = 0u64;
    for k in 0..did_bytes {
        did |= (p[at + k] as u64) << (8 * k);
    }
    at += did_bytes;

    if did != 0 {
        return Err(corrupt("frames that need a dictionary are not supported"));
    }

    if fcs_bytes > 0 {
        let mut fcs = 0u64;
        for k in 0..fcs_bytes {
            fcs |= (p[at + k] as u64) << (8 * k);
        }
        if fcs_bytes == 2 {
            fcs += 256;
        }
        h.fcs = fcs;
        at += fcs_bytes;
    }

    h.at = at;
    Ok(h)
}

/// One frame (`at` is after its magic number), appended to `out`; returns
/// where the frame ends.
fn decode_frame(p: &[u8], at_in: usize, limit: usize, out: &mut Vec<u8>) -> Result<usize> {
    let h = frame_header(p, at_in)?;
    let fcs = h.fcs;
    let checksum = h.checksum;
    let mut at = h.at;
    let start = out.len();

    if fcs != !0u64 && fcs < (1u64 << 32) && (limit == 0 || start + fcs as usize <= limit) {
        // at least doubled: frames decoded one after another into `out` would
        // otherwise each reallocate it and copy all the output before them
        let need = start + fcs as usize;
        if need > out.capacity() {
            let mut cap = std::cmp::max(need, 2 * out.capacity());
            if limit != 0 {
                cap = std::cmp::min(cap, std::cmp::max(need, limit));
            }
            out.reserve(cap);
        }
    }

    let mut fs = FrameState::new();

    loop {
        if at + 3 > p.len() {
            return Err(corrupt("a truncated block header"));
        }
        let bh = (p[at] as u32) | (p[at + 1] as u32) << 8 | (p[at + 2] as u32) << 16;
        at += 3;
        let last = bh & 1 != 0;
        let type_ = ((bh >> 1) & 3) as usize;
        let size = (bh >> 3) as usize;

        if type_ == 3 {
            return Err(corrupt("a reserved block type"));
        }
        if size > BLOCK_MAX {
            return Err(corrupt("a block larger than 128 KiB"));
        }

        if type_ == 1 {
            if at + 1 > p.len() {
                return Err(corrupt("a truncated RLE block"));
            }
            if limit != 0 && out.len() + size > limit {
                return Err(BadData(
                    "the decompressed data exceed the size limit".into(),
                ));
            }
            out.resize(out.len() + size, p[at]);
            at += 1;
            if last {
                break;
            }
            continue;
        }

        if at + size > p.len() {
            return Err(corrupt("a truncated block"));
        }

        if type_ == 0 {
            if limit != 0 && out.len() + size > limit {
                return Err(BadData(
                    "the decompressed data exceed the size limit".into(),
                ));
            }
            out.extend_from_slice(&p[at..at + size]);
        } else {
            // matches may reach back into earlier blocks of the frame only:
            // block() indexes the frame output from its start (the C++ passes
            // out.data() for the same reason), so it borrows the whole buffer
            let pos = out.len();
            out.resize(pos + BLOCK_MAX + SLACK, 0);
            let end = block(&mut fs, &p[at..at + size], &mut out[..], start, pos)?;
            out.truncate(end);
            if limit != 0 && end > limit {
                return Err(BadData(
                    "the decompressed data exceed the size limit".into(),
                ));
            }
        }

        at += size;
        if last {
            break;
        }
    }

    if fcs != !0u64 && out.len() - start != fcs as usize {
        return Err(corrupt("the frame's content size does not match"));
    }

    if checksum {
        if at + 4 > p.len() {
            return Err(corrupt("a truncated content checksum"));
        }
        if xxh64(&out[start..], 0) as u32 != rd32(p, at) {
            return Err(corrupt("the content checksum does not match"));
        }
        at += 4;
    }

    Ok(at)
}

/// Where a frame (`at` after its magic number) ends, from its block headers
/// alone.
fn frame_end(p: &[u8], at_in: usize) -> Result<(usize, FrameHeader)> {
    let h = frame_header(p, at_in)?;
    let mut at = h.at;

    loop {
        if at + 3 > p.len() {
            return Err(corrupt("a truncated block header"));
        }
        let bh = (p[at] as u32) | (p[at + 1] as u32) << 8 | (p[at + 2] as u32) << 16;
        at += 3;
        let last = bh & 1 != 0;
        let type_ = ((bh >> 1) & 3) as usize;
        let size = if type_ == 1 { 1 } else { (bh >> 3) as usize };

        if at + size > p.len() {
            return Err(corrupt("a truncated block"));
        }
        at += size;
        if last {
            break;
        }
    }

    if h.checksum {
        if at + 4 > p.len() {
            return Err(corrupt("a truncated content checksum"));
        }
        at += 4;
    }

    Ok((at, h))
}

/// The most bytes the frame-buffer pool holds (the C++ `kPoolBytes`).
const POOL_MAX: usize = 128 << 20;
/// The smallest capacity worth pooling (the C++ gives back at 256 KiB).
const POOL_MIN: usize = 256 << 10;

struct FramePool {
    bufs: Vec<Vec<u8>>,
    held: usize,
}

/// The global pool of frame buffers (the C++ `g_pool`, with its `take_frame`
/// and `give_frame`). Decoding a large stream writes many multi-megabyte
/// buffers, and freshly mapped pages fault in on the first write; reusing
/// buffers that have already faulted keeps a repeated decode — the common
/// case, many arrays in one file — from paying that again.
static FRAME_POOL: std::sync::OnceLock<std::sync::Mutex<FramePool>> = std::sync::OnceLock::new();

fn pool() -> &'static std::sync::Mutex<FramePool> {
    FRAME_POOL.get_or_init(|| {
        std::sync::Mutex::new(FramePool {
            bufs: Vec::new(),
            held: 0,
        })
    })
}

/// An empty frame buffer with room for at least `cap` bytes: one from the pool
/// when it has one (its pages already faulted in), else a fresh allocation.
fn take_frame(cap: usize) -> Vec<u8> {
    let mut b = {
        let mut g = pool().lock().unwrap_or_else(|e| e.into_inner());
        let at = g.bufs.iter().rposition(|buf| buf.capacity() >= cap);
        match at {
            Some(i) => {
                let buf = std::mem::take(&mut g.bufs[i]);
                g.held -= buf.capacity();
                g.bufs.swap_remove(i);
                buf
            }
            None => Vec::new(),
        }
    };
    b.clear();
    if b.capacity() < cap {
        b.reserve(cap);
    }
    b
}

/// A frame buffer back to the pool, dropped when it is too small or the pool
/// is full (the C++ `give_frame`).
fn give_frame(b: Vec<u8>) {
    let cap = b.capacity();
    if cap < POOL_MIN {
        return;
    }
    let mut g = pool().lock().unwrap_or_else(|e| e.into_inner());
    if g.held + cap <= POOL_MAX {
        g.held += cap;
        let mut b = b;
        b.clear();
        g.bufs.push(b);
    }
}

/// Several large frames with declared sizes: decoded on threads (the output
/// is the same). Returns false when the stream is not of that shape or a
/// frame fails (the serial decoder reports the problem in its own words).
fn decode_parallel(
    p: &[u8],
    limit: usize,
    out: &mut Vec<u8>,
    dst: Option<&mut [u8]>,
    dst_size: usize,
    keep: Option<&mut Vec<Vec<u8>>>,
    keep_offset: Option<&mut Vec<usize>>,
) -> bool {
    struct Frame {
        at: usize,
        size: usize,
    }

    let mut frames: Vec<Frame> = Vec::new();
    let mut total = 0u64;
    let mut at = 0usize;

    while at < p.len() {
        if p.len() - at < 8 {
            return false;
        }
        let magic = rd32(p, at);
        if (magic & 0xFFFFFFF0) == 0x184D2A50 {
            // a skippable frame
            let len = rd32(p, at + 4) as usize;
            if len > p.len() - at - 8 {
                return false;
            }
            at += 8 + len;
            continue;
        }
        if magic != MAGIC {
            return false;
        }
        let (end, h) = match frame_end(p, at + 4) {
            Ok(v) => v,
            Err(_) => return false,
        };
        if h.fcs == !0u64 || h.fcs > (1u64 << 40) {
            return false;
        }
        frames.push(Frame {
            at: at + 4,
            size: h.fcs as usize,
        });
        total += h.fcs;
        at = end;
    }

    let ncpu = parallel::threads();
    let into = dst.is_some() || keep.is_some();

    if frames.len() < 2
        || (ncpu < 2 && !into)
        || total < (1u64 << 20)
        || (limit != 0 && total > limit as u64)
        || total > (1u64 << 40)
    {
        return false;
    }

    if dst.is_some() && total as usize != dst_size {
        return false;
    }

    let mut offset = vec![0usize; frames.len()];
    for i in 1..frames.len() {
        offset[i] = offset[i - 1] + frames[i - 1].size;
    }

    // each frame decodes into a buffer from the global pool (its pages already
    // faulted in from an earlier decode, as the C++ pool does); a failure
    // leaves the slot empty and the size check below hands the stream to the
    // serial decoder. The slots are filled by move (no copy through a lock),
    // and the buffers go back to the pool once the output holds their bytes.
    let slots: Vec<std::sync::Mutex<Option<Vec<u8>>>> = (0..frames.len())
        .map(|_| std::sync::Mutex::new(None))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let next = &next;
    let slots = &slots;
    let frames = &frames;
    std::thread::scope(|s| {
        let nthreads = std::cmp::min(frames.len(), ncpu);
        for _ in 0..nthreads {
            s.spawn(move || loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= frames.len() {
                    break;
                }
                // `decode_frame` appends to what it is given, so the buffer
                // starts empty and only carries the frame's content size
                let mut part = take_frame(frames[i].size);
                let r = decode_frame(p, frames[i].at, frames[i].size, &mut part);
                if r.is_ok() && part.len() == frames[i].size {
                    // the slot starts empty, so this move cannot fail
                    let mut g = slots[i].lock().unwrap();
                    *g = Some(part);
                } else {
                    give_frame(part);
                }
            });
        }
    });

    let mut parts: Vec<Vec<u8>> = slots
        .iter()
        .map(|c| {
            let mut g = c.lock().unwrap();
            std::mem::take(&mut *g).unwrap_or_default()
        })
        .collect();

    let ok = parts
        .iter()
        .enumerate()
        .all(|(i, part)| part.len() == frames[i].size);

    #[cfg(test)]
    PARALLEL_DECODES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    if let (Some(k), Some(ko)) = (keep, keep_offset) {
        if ok {
            // the caller takes the buffers as they are, decoded and in order
            k.extend(std::mem::take(&mut parts));
            ko.extend_from_slice(&offset);
            return true;
        }
    } else if ok {
        if let Some(d) = dst {
            for (i, part) in parts.iter().enumerate() {
                d[offset[i]..offset[i] + part.len()].copy_from_slice(part);
            }
        } else {
            // the frames are already in order, so appending them reserves once
            // and copies each across, with no zero-fill of the whole output
            out.reserve(total as usize);
            for part in parts.iter() {
                out.extend_from_slice(part);
            }
        }

        // the output holds their bytes now: every buffer goes back to the pool
        for part in parts {
            give_frame(part);
        }
        return true;
    }

    // a frame failed (or the keep path did not fit): drop the buffers, and the
    // serial decoder reports the problem in its own words
    false
}

/// The element ranges the shuffle path splits the payload on.
const SHUFFLE_RANGE: usize = 1 << 16;

/// Decompress into `dst` (returning false when the size does not match, as
/// jdai does); `shuffle > 1` unshuffles on the way in.
pub fn zstd_decompress_into(p: &[u8], dst: &mut [u8], shuffle: usize) -> bool {
    let mut shuffle = shuffle;
    if shuffle > 1 && !dst.len().is_multiple_of(shuffle) {
        shuffle = 0; // not whole elements: no shuffle was applied
    }

    let mut parts: Vec<Vec<u8>> = Vec::new();
    let mut offset: Vec<usize> = Vec::new();

    if shuffle > 1
        && decode_parallel(
            p,
            0,
            &mut Vec::new(),
            None,
            0,
            Some(&mut parts),
            Some(&mut offset),
        )
    {
        let total: usize = parts.iter().map(|x| x.len()).sum();
        if total != dst.len() {
            return false;
        }

        let es = shuffle;
        let count = dst.len() / es;
        let ranges = count.div_ceil(SHUFFLE_RANGE);
        let nt = std::cmp::min(ranges, parallel::threads());
        let parts = &parts;
        let offset = &offset;
        // each worker owns a contiguous span of element ranges, so its piece
        // of dst is disjoint from the others' (the C++ writes the ranges in
        // parallel; the pieces keep that borrow-safe)
        let mut pieces: Vec<&mut [u8]> = Vec::with_capacity(nt);
        {
            // the spans are contiguous and cover dst, so each piece is the
            // next slice of what is left
            let mut rest: &mut [u8] = dst;
            for t in 0..nt {
                let r0 = t * ranges / nt;
                let r1 = (t + 1) * ranges / nt;
                let len = if r1 == ranges {
                    rest.len()
                } else {
                    (r1 - r0) * SHUFFLE_RANGE * es
                };
                let (piece, tail) = rest.split_at_mut(len);
                pieces.push(piece);
                rest = tail;
            }
        }
        std::thread::scope(|s| {
            for (t, piece) in pieces.into_iter().enumerate() {
                let r0 = t * ranges / nt;
                let r1 = (t + 1) * ranges / nt;
                s.spawn(move || {
                    for r in r0..r1 {
                        let mut u = r * SHUFFLE_RANGE;
                        let u1 = std::cmp::min(count, u + SHUFFLE_RANGE);
                        while u < u1 {
                            // the longest run from u whose every plane lies
                            // inside one frame's output
                            let mut run = u1 - u;
                            let mut planes: Vec<&[u8]> = Vec::with_capacity(es);
                            for b in 0..es {
                                let pos = b * count + u;
                                let k = offset.partition_point(|&x| x <= pos) - 1;
                                planes.push(&parts[k][pos - offset[k]..]);
                                run = std::cmp::min(run, offset[k] + parts[k].len() - pos);
                            }
                            // the piece starts at element r0 * SHUFFLE_RANGE
                            let at = (u - r0 * SHUFFLE_RANGE) * es;
                            unshuffle_planes(&planes, &mut piece[at..at + run * es], run, es);
                            u += run;
                        }
                    }
                });
            }
        });
        return true;
    }

    if shuffle <= 1 {
        let mut none = Vec::new();
        let size = dst.len();
        if decode_parallel(p, 0, &mut none, Some(dst), size, None, None) {
            return true;
        }
    }

    let all = match zstd_decompress(p, dst.len()) {
        Ok(v) => v,
        Err(_) => return false,
    };

    if all.len() != dst.len() {
        return false;
    }
    if dst.is_empty() {
        return true;
    }
    if shuffle > 1 {
        unshuffle_bytes(&all, dst, dst.len() / shuffle, shuffle);
    } else {
        dst.copy_from_slice(&all);
    }
    true
}

/// Decompress a zstd stream (any number of frames, skippable frames allowed).
pub fn zstd_decompress(p: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();

    if decode_parallel(p, limit, &mut out, None, 0, None, None) {
        return Ok(out);
    }

    let mut at = 0usize;
    while at < p.len() {
        if p.len() - at < 4 {
            return Err(corrupt("a truncated frame"));
        }
        let magic = rd32(p, at);
        if (magic & 0xFFFFFFF0) == 0x184D2A50 {
            // a skippable frame: skip its content
            if p.len() - at < 8 {
                return Err(corrupt("a truncated skippable frame"));
            }
            let len = rd32(p, at + 4) as usize;
            if len > p.len() - at - 8 {
                return Err(corrupt("a truncated skippable frame"));
            }
            at += 8 + len;
            continue;
        }
        if magic != MAGIC {
            return Err(corrupt("not a zstd frame"));
        }
        at = decode_frame(p, at + 4, limit, &mut out)?;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_frame() {
        assert!(zstd_decompress(b"not a zstd frame at all", 0).is_err());
        // empty input is an empty frame list: the C++ serial loop never runs
        // and returns an empty result, not an error
        assert!(zstd_decompress(&[], 0).unwrap().is_empty());
        assert!(zstd_decompress(&[0x28, 0xB5, 0x2F], 0).is_err()); // truncated magic
    }

    #[test]
    fn dictionary_frames_rejected() {
        // a frame whose dictionary id is set: jdai does not support dictionaries
        let p = [
            0x28, 0xB5, 0x2F, 0xFD, 0x10, // fhd: fcs_flag 0, single 0, checksum 1? -> set did
            0x01, 0x00, 0x00, 0x00,
        ];
        assert!(zstd_decompress(&p, 0).is_err());
    }
}
