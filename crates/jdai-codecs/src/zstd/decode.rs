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
/// The most states a sequence table has.
const STATES: usize = 1 << 9;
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
#[derive(Clone, Copy, Default)]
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
    /// 512 entries each (tables have at most 9 bits), so that a masked state
    /// needs no check.
    seq: [[SeqEntry; STATES]; 3],
    /// A block's literals: always `BLOCK_MAX + SLACK` long, `nlit` of them set.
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
            seq: [[SeqEntry::default(); STATES]; 3],
            lit: vec![0; BLOCK_MAX + SLACK],
            nlit: 0,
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
            fs.lit[..size].copy_from_slice(&p[hdr..hdr + size]);
            fs.nlit = size;
            return Ok(hdr + size);
        }

        if hdr + 1 > p.len() {
            return Err(corrupt("truncated RLE literals"));
        }
        fs.lit[..size].fill(p[hdr]);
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
        let t = match which {
            0 => &fs.ll,
            1 => &fs.of,
            _ => &fs.ml,
        };

        for (e, x) in t.e.iter().zip(fs.seq[which].iter_mut()) {
            let sym = e.symbol as usize;
            let (value, extra) = if which == 0 {
                (LL_BASE[sym], LL_BITS[sym])
            } else if which == 1 {
                (1u32 << sym, sym as u8)
            } else {
                (ML_BASE[sym], ML_BITS[sym])
            };
            *x = SeqEntry {
                value,
                next: e.base,
                nbits: e.nbits,
                extra,
            };
        }
    }

    Ok(used)
}

/// Copy `n` bytes of literals, 16 at a time: up to 15 bytes past `dst[n]`
/// are written when the slices have them (what follows is not decoded yet).
#[inline(always)]
fn wide_copy(dst: &mut [u8], src: &[u8], n: usize) {
    // most runs are this short: one branch, rarely taken
    if let (Some(d), Some(s)) = (dst.first_chunk_mut::<16>(), src.first_chunk::<16>()) {
        *d = *s;
        if n > 16 {
            dst[16..n].copy_from_slice(&src[16..n]);
        }
    } else {
        dst[..n].copy_from_slice(&src[..n]);
    }
}

/// The match copy of a block: `out[d..]` receives `ml` bytes from
/// `out[d - off..]` (the two ranges may overlap, and then repeat the `off`
/// bytes before `d`). Like [`wide_copy`], it may write up to 15 bytes more.
#[inline(always)]
fn match_copy(out: &mut [u8], d: usize, ml: usize, off: usize) {
    let s = d - off;
    if off >= 16 && d + 16 <= out.len() {
        out.copy_within(s..s + 16, d);
        if ml > 16 {
            match_rest(out, d, 16, ml, off);
        }
    } else {
        match_rest(out, d, 0, ml, off);
    }
}

/// [`match_copy`] from the `i`-th byte on (`i` is 0 or at most `off`).
fn match_rest(out: &mut [u8], d: usize, mut i: usize, ml: usize, off: usize) {
    let s = d - off;
    if off == 1 {
        let v = out[s];
        out[d..d + ml].fill(v); // a run of one byte (common in shuffled planes)
        return;
    }
    if off >= ml {
        out.copy_within(s + i..s + ml, d + i);
        return;
    }
    if off < 16 {
        // a short period: byte by byte until a multiple of it is 16 or more
        let step = 16usize.div_ceil(off) * off;
        let head = std::cmp::min(ml, step);
        for k in i..head {
            out[d + k] = out[s + k];
        }
        i = head;
    }
    // `back` bytes before d + i repeat the match: copy as many at a time,
    // and then there are twice as many
    let mut back = if off < 16 {
        16usize.div_ceil(off) * off
    } else {
        off
    };
    while i < ml {
        let n = std::cmp::min(back, ml - i);
        out.copy_within(d + i - back..d + i - back + n, d + i);
        i += n;
        if back < 4096 && d + i >= s + 2 * back {
            back *= 2;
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
/// into `out`). `base` is where the frame's data started in `out`. The copies
/// are wide where `out` goes on for 16 bytes more, exact at its end.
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

    let d_end = std::cmp::min(pos + BLOCK_MAX, out.len());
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
        let (tl, to, tm) = (&fs.seq[0], &fs.seq[1], &fs.seq[2]);
        let lit = &fs.lit[..];
        let mut sl = br.read(fs.ll.log as u32) as usize;
        let mut so = br.read(fs.of.log as u32) as usize;
        let mut sm = br.read(fs.ml.log as u32) as usize;

        for k in 0..nseq {
            let el = tl[sl & (STATES - 1)];
            let eo = to[so & (STATES - 1)];
            let em = tm[sm & (STATES - 1)];
            let (ofv, ml, ll);

            if br.far(24) {
                // far from the start: unchecked reads inside the stream
                br.reload_fast();
                ofv = eo.value + get_fast(&mut br, eo.extra as u32);

                let extra = em.extra as u32 + el.extra as u32;
                if eo.extra as u32 + extra > 56 {
                    br.reload_fast();
                }

                ml = em.value + get_fast(&mut br, em.extra as u32);
                ll = el.value + get_fast(&mut br, el.extra as u32);

                if k + 1 < nseq {
                    if eo.extra as u32 + extra > 30 {
                        br.reload_fast(); // else 7 + 30 + 26 bits of states fit in the box
                    }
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

            wide_copy(&mut out[d..], &lit[lit_at..], ll as usize);
            lit_at += ll as usize;
            d += ll as usize;

            if off as usize > d - base {
                return Err(corrupt("a match before the start of the frame"));
            }

            match_copy(out, d, ml as usize, off as usize);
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

/// The blocks and the checksum of a frame.
struct Blocks<'a> {
    p: &'a [u8],
    at: usize,
    fcs: u64,
    checksum: bool,
    fs: FrameState,
}

impl<'a> Blocks<'a> {
    /// The frame whose header is at `at` (after its magic number).
    fn new(p: &'a [u8], at: usize) -> Result<Blocks<'a>> {
        let h = frame_header(p, at)?;
        Ok(Blocks {
            p,
            at: h.at,
            fcs: h.fcs,
            checksum: h.checksum,
            fs: FrameState::new(),
        })
    }

    /// Decode the next block into `out[pos..]`; returns the new end and
    /// whether it was the last. Matches may reach back to `start` only, where
    /// the frame's data begin.
    fn next(&mut self, out: &mut [u8], start: usize, pos: usize) -> Result<(usize, bool)> {
        let p = self.p;
        let at = self.at;
        if at + 3 > p.len() {
            return Err(corrupt("a truncated block header"));
        }
        let bh = (p[at] as u32) | (p[at + 1] as u32) << 8 | (p[at + 2] as u32) << 16;
        let at = at + 3;
        let type_ = (bh >> 1) & 3;
        let size = (bh >> 3) as usize;

        if type_ == 3 {
            return Err(corrupt("a reserved block type"));
        }
        if size > BLOCK_MAX {
            return Err(corrupt("a block larger than 128 KiB"));
        }
        let held = if type_ == 1 { 1 } else { size };
        if at + held > p.len() {
            return Err(corrupt("a truncated block"));
        }
        if type_ != 2 && size > out.len() - pos {
            return Err(corrupt("a block past the end of its frame"));
        }

        let end = match type_ {
            0 => {
                out[pos..pos + size].copy_from_slice(&p[at..at + size]);
                pos + size
            }
            1 => {
                out[pos..pos + size].fill(p[at]);
                pos + size
            }
            _ => block(&mut self.fs, &p[at..at + size], out, start, pos)?,
        };
        self.at = at + held;
        Ok((end, bh & 1 != 0))
    }

    /// Check the whole frame's data against its header and checksum; returns
    /// where the frame ends.
    fn finish(&self, data: &[u8]) -> Result<usize> {
        if self.fcs != !0u64 && data.len() as u64 != self.fcs {
            return Err(corrupt("the frame's content size does not match"));
        }
        if !self.checksum {
            return Ok(self.at);
        }
        if self.at + 4 > self.p.len() {
            return Err(corrupt("a truncated content checksum"));
        }
        if xxh64(data, 0) as u32 != rd32(self.p, self.at) {
            return Err(corrupt("the content checksum does not match"));
        }
        Ok(self.at + 4)
    }
}

/// One frame (`at` is after its magic number) written over `out[pos..]`,
/// which grows as needed; returns where the frame and its data end.
fn decode_frame(
    p: &[u8],
    at: usize,
    limit: usize,
    out: &mut Vec<u8>,
    start: usize,
) -> Result<(usize, usize)> {
    let mut b = Blocks::new(p, at)?;
    let mut pos = start;

    loop {
        let need = pos + BLOCK_MAX + SLACK;
        if out.len() < need {
            // at least doubled: the blocks would otherwise each reallocate it
            out.resize(std::cmp::max(need, 2 * out.len()), 0);
        }
        let (end, last) = b.next(out, start, pos)?;
        if limit != 0 && end > limit {
            return Err(BadData(
                "the decompressed data exceed the size limit".into(),
            ));
        }
        pos = end;
        if last {
            break;
        }
    }

    Ok((b.finish(&out[start..pos])?, pos))
}

/// A frame (`at` is after its magic number) whose data fill `out` exactly.
fn decode_frame_into(p: &[u8], at: usize, out: &mut [u8]) -> Result<()> {
    let mut b = Blocks::new(p, at)?;
    let mut pos = 0;
    loop {
        let (end, last) = b.next(out, 0, pos)?;
        pos = end;
        if last {
            break;
        }
    }
    b.finish(&out[..pos])?;
    if pos != out.len() {
        return Err(corrupt("the frame's content size does not match"));
    }
    Ok(())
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

/// A frame buffer of `size` bytes to write over: one from the pool when it has
/// one (its pages already faulted in, its old bytes still there), else zeros.
fn take_frame(size: usize) -> Vec<u8> {
    let held = {
        let mut g = pool().lock().unwrap_or_else(|e| e.into_inner());
        let at = g.bufs.iter().rposition(|buf| buf.capacity() >= size);
        at.map(|i| {
            let buf = g.bufs.swap_remove(i);
            g.held -= buf.capacity();
            buf
        })
    };
    match held {
        Some(mut b) => {
            b.resize(size, 0);
            b
        }
        None => vec![0; size],
    }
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
        g.bufs.push(b);
    }
}

/// A frame with a declared size: where it starts (after its magic number) and
/// how much it decodes to.
struct Frame {
    at: usize,
    size: usize,
}

/// The stream's frames and their total size, when every one declares its size
/// and the total is no more than its blocks can hold (so a small file cannot
/// ask for much memory); `None` leaves the stream to the serial decoder, which
/// reports a problem in its own words.
fn frames_of(p: &[u8]) -> Option<(Vec<Frame>, usize)> {
    let mut frames: Vec<Frame> = Vec::new();
    let mut total = 0u64;
    let mut at = 0usize;

    while at < p.len() {
        if p.len() - at < 8 {
            return None;
        }
        let magic = rd32(p, at);
        if (magic & 0xFFFFFFF0) == 0x184D2A50 {
            // a skippable frame
            let len = rd32(p, at + 4) as usize;
            if len > p.len() - at - 8 {
                return None;
            }
            at += 8 + len;
            continue;
        }
        if magic != MAGIC {
            return None;
        }
        let (end, h) = frame_end(p, at + 4).ok()?;
        // a block takes at least 4 bytes
        if h.fcs > ((end - at) as u64 / 4 + 1) * BLOCK_MAX as u64 {
            return None;
        }
        frames.push(Frame {
            at: at + 4,
            size: h.fcs as usize,
        });
        total += h.fcs;
        at = end;
    }

    Some((frames, usize::try_from(total).ok()?))
}

/// Decode each frame into its own slice, on threads when there are several
/// and much to do. False when one fails.
fn decode_frames(p: &[u8], tasks: Vec<(usize, &mut [u8])>, total: usize) -> bool {
    let nt = if total < (1 << 20) {
        1
    } else {
        std::cmp::min(tasks.len(), parallel::threads())
    };
    if nt < 2 {
        return tasks
            .into_iter()
            .all(|(at, out)| decode_frame_into(p, at, out).is_ok());
    }

    #[cfg(test)]
    PARALLEL_DECODES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    let ok = std::sync::atomic::AtomicBool::new(true);
    let tasks = std::sync::Mutex::new(tasks.into_iter());
    let work = || loop {
        let task = tasks.lock().unwrap_or_else(|e| e.into_inner()).next();
        let Some((at, out)) = task else { break };
        if decode_frame_into(p, at, out).is_err() {
            ok.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    };
    std::thread::scope(|s| {
        for _ in 1..nt {
            s.spawn(work);
        }
        work();
    });
    ok.load(std::sync::atomic::Ordering::Relaxed)
}

/// Decode the frames one after another into `dst`, whose size is their total.
fn decode_in_order(p: &[u8], frames: &[Frame], dst: &mut [u8]) -> bool {
    let total = dst.len();
    let mut rest = dst;
    let mut tasks = Vec::with_capacity(frames.len());
    for f in frames {
        let (piece, tail) = rest.split_at_mut(f.size);
        tasks.push((f.at, piece));
        rest = tail;
    }
    decode_frames(p, tasks, total)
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

    let known = frames_of(p);

    if let (true, Some((frames, total))) = (shuffle > 1, &known) {
        if *total != dst.len() {
            return false;
        }

        // each frame into a buffer from the pool; dst is then made from the
        // byte planes in them
        let mut parts: Vec<Vec<u8>> = frames.iter().map(|f| take_frame(f.size)).collect();
        let tasks = frames
            .iter()
            .zip(parts.iter_mut())
            .map(|(f, b)| (f.at, &mut b[..]))
            .collect();
        if !decode_frames(p, tasks, *total) {
            return false;
        }
        let mut offset = Vec::with_capacity(parts.len());
        let mut sum = 0;
        for b in &parts {
            offset.push(sum);
            sum += b.len();
        }

        let es = shuffle;
        let count = dst.len() / es;
        let pieces: Vec<(usize, &mut [u8])> =
            dst.chunks_mut(SHUFFLE_RANGE * es).enumerate().collect();
        parallel::each_task(pieces, *total, |(r, piece)| {
            let first = r * SHUFFLE_RANGE;
            let u1 = first + piece.len() / es;
            let mut u = first;
            let mut planes: Vec<&[u8]> = Vec::with_capacity(es);
            while u < u1 {
                // the longest run from u whose every plane lies inside one
                // frame's output
                let mut run = u1 - u;
                planes.clear();
                for b in 0..es {
                    let pos = b * count + u;
                    let k = offset.partition_point(|&x| x <= pos) - 1;
                    planes.push(&parts[k][pos - offset[k]..]);
                    run = std::cmp::min(run, offset[k] + parts[k].len() - pos);
                }
                let at = (u - first) * es;
                unshuffle_planes(&planes, &mut piece[at..at + run * es], run, es);
                u += run;
            }
        });

        for b in parts {
            give_frame(b);
        }
        return true;
    }

    if let Some((frames, total)) = &known {
        return *total == dst.len() && decode_in_order(p, frames, dst);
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
    if let Some((frames, total)) = frames_of(p) {
        if limit == 0 || total <= limit {
            let mut out = vec![0; total];
            if decode_in_order(p, &frames, &mut out) {
                return Ok(out);
            }
        }
    }

    // a size that is not declared, or a problem, which this loop reports
    decode_serial(p, limit)
}

/// The frames one after another into a buffer that grows.
fn decode_serial(p: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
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
        (at, pos) = decode_frame(p, at + 4, limit, &mut out, pos)?;
    }

    out.truncate(pos);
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

    /// Damaged streams: no panic, and the decoder that fills an exact slice
    /// agrees with the one that has room to spare.
    #[test]
    fn damaged_streams_agree() {
        let mut x = 88172645463325252u64;
        let mut rand = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut data: Vec<u8> = Vec::new();
        while data.len() < 9000 {
            let period = 1 + (rand() % 40) as usize;
            let from = data.len().saturating_sub(period);
            for k in 0..(rand() % 300) as usize {
                let b = data.get(from + k).copied().unwrap_or(rand() as u8);
                data.push(if rand() % 50 == 0 { rand() as u8 } else { b });
            }
        }
        for level in [1, 3, 5, 9] {
            let z = crate::zstd::zstd_compress(&data, level);
            assert_eq!(zstd_decompress(&z, 0).unwrap(), data);
            assert_eq!(decode_serial(&z, 0).unwrap(), data);
            let (mut good, mut bad) = (0, 0);
            for _ in 0..3000 {
                let mut m = z.clone();
                for _ in 0..1 + rand() % 2 {
                    let at = 4 + (rand() as usize) % (m.len() - 4);
                    m[at] ^= 1 << (rand() % 8);
                }
                let Some((frames, total)) = frames_of(&m) else {
                    continue;
                };
                if total > 1 << 20 {
                    continue;
                }
                let mut out = vec![0; total];
                let ok = decode_in_order(&m, &frames, &mut out);
                match decode_serial(&m, 0) {
                    Ok(v) => {
                        assert!(ok && v == out);
                        good += 1;
                    }
                    Err(_) => {
                        assert!(!ok);
                        bad += 1;
                    }
                }
            }
            assert!(good + bad > 1000);
        }
    }
}
