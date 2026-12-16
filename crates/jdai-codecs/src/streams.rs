// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The zlib/gzip stream wrappers and the parallel inflate (port of the
//! wrapper half of jdai's `deflate.cpp`): the RFC 1950 zlib stream over jdai's
//! block-parallel body, the RFC 1952 gzip stream (multi-member), and
//! [`inflate_pieces`], which decodes streams made of independent full-flush
//! blocks on every core and falls back to a serial inflate with history
//! wherever a block boundary cannot be proven.
//!
//! The block-parallel layout is jdai's "zlibmt" design: the payload is split
//! into blocks (payload/16, 1..4 MiB, at least 64 KiB), each deflated as an
//! independent stream ended by a full flush — the empty stored block
//! `00 00 FF FF` — so a decoder can start at any block. The split depends on
//! the size alone, so a stream does not depend on the number of threads that
//! wrote it.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::checksums::{adler32, adler32_combine, adler32_parallel, crc32};
use crate::deflate::{deflate_raw, inflate_from, Inflater};
use crate::parallel::{each_task, on_threads, threads};
use crate::shuffle::unshuffle_planes;
use crate::{BadData, Result};

/// Options for the compressing wrappers, as jdai's `codec::ParallelOptions`.
#[derive(Debug, Clone)]
pub struct ParallelOptions {
    /// Compression level 0..=9 (6 by default).
    pub level: i32,
    /// Filtered data (PNG scanlines, deltas): matches shorter than 6 bytes are
    /// coded as literals, which suits small differences better (the zlib
    /// manual's Z_FILTERED strategy).
    pub filtered: bool,
    /// 0: the machine's cores (at most 8).
    pub nthread: i32,
    /// 0: payload/16, from 1 MiB to 4 MiB.
    pub blocksize: usize,
}

impl Default for ParallelOptions {
    fn default() -> Self {
        ParallelOptions {
            level: 6,
            filtered: false,
            nthread: 0,
            blocksize: 0,
        }
    }
}

/// Compressed inputs at least this large are inflated in parallel where
/// full-flush block boundaries can be proven (default 4 MiB; smaller values
/// are for tests).
static PARALLEL_MIN: AtomicUsize = AtomicUsize::new(4 << 20);

/// Set the parallel-inflate threshold, returning the previous value (jdai's
/// `set_parallel_inflate_min`).
pub fn set_parallel_inflate_min(bytes: usize) -> usize {
    PARALLEL_MIN.swap(bytes, Ordering::Relaxed)
}

/// jdai's block-parallel deflate body: blocks of payload/16 (1..4 MiB, at
/// least 64 KiB), each an independent DEFLATE stream; every block but the last
/// ends with a full flush (an empty stored block), the last is final. One
/// block: a single final stream, as jdai writes it.
fn parallel_body(p: &[u8], o: &ParallelOptions, out: &mut Vec<u8>) {
    // the split depends on the size alone, so the stream does not depend on
    // the number of threads
    let n = p.len();
    let bs = std::cmp::max(
        if o.blocksize != 0 {
            o.blocksize
        } else {
            (n / 16).clamp(1usize << 20, 4usize << 20)
        },
        65536,
    );
    let nblocks = if n != 0 { n.div_ceil(bs) } else { 1 };
    let min_match = if o.filtered { 6 } else { 3 };
    let nthread = std::cmp::min(
        if o.nthread > 0 {
            o.nthread as usize
        } else {
            threads()
        },
        nblocks,
    );

    if nblocks == 1 {
        deflate_raw(p, o.level, true, out, min_match);
        return;
    }

    // one task per block, on up to nthread threads; the parts are returned in
    // block order through the scoped handles
    let next = AtomicUsize::new(0);
    let next = &next;
    let parts: Vec<Vec<u8>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..nthread)
            .map(|_| {
                s.spawn(move || {
                    let mut done = Vec::new();
                    loop {
                        let b = next.fetch_add(1, Ordering::Relaxed);
                        if b >= nblocks {
                            break;
                        }
                        let start = b * bs;
                        let len = std::cmp::min(bs, n - start);
                        let mut part = Vec::new();
                        deflate_raw(
                            &p[start..start + len],
                            o.level,
                            b + 1 == nblocks,
                            &mut part,
                            min_match,
                        );
                        done.push((b, part));
                    }
                    done
                })
            })
            .collect();
        let mut all: Vec<Option<Vec<u8>>> = (0..nblocks).map(|_| None).collect();
        for h in handles {
            for (b, part) in h.join().unwrap() {
                all[b] = Some(part);
            }
        }
        all.into_iter().flatten().collect()
    });

    for part in parts {
        out.extend_from_slice(&part);
    }
}

/// The zlib stream of `p` at jdai's level and options (jdai's
/// `zlib_compress`): the RFC 1950 header with the level in its FLG byte, the
/// block-parallel body, and the Adler-32 trailer.
pub fn zlib_compress(p: &[u8], o: &ParallelOptions) -> Vec<u8> {
    let mut out = Vec::with_capacity(p.len() / 2 + 64);
    out.push(0x78);
    let flevel = if o.level <= 1 {
        0
    } else if o.level <= 5 {
        1
    } else if o.level == 6 {
        2
    } else {
        3
    };
    let mut flg = (flevel << 6) as u8;
    // FCHECK makes the two header bytes a multiple of 31
    flg = flg.wrapping_add((31 - ((((0x78usize) << 8) | flg as usize) % 31)) as u8 % 31);
    out.push(flg);
    parallel_body(p, o, &mut out);
    let sum = adler32_parallel(p, if o.nthread > 0 { o.nthread as usize } else { 0 });
    out.extend_from_slice(&sum.to_be_bytes());
    out
}

/// The gzip stream of `p` at jdai's level and options (jdai's
/// `gzip_compress`): the RFC 1952 header (no name, no comment, mtime 0, the
/// level in XFL, OS 3), the block-parallel body, the CRC-32 and the size, both
/// little-endian.
pub fn gzip_compress(p: &[u8], o: &ParallelOptions) -> Vec<u8> {
    let xfl = if o.level >= 9 {
        2
    } else if o.level <= 1 {
        4
    } else {
        0
    };
    let mut out: Vec<u8> = vec![0x1F, 0x8B, 8, 0, 0, 0, 0, 0, xfl, 3];
    out.reserve(p.len() / 2 + 64);
    parallel_body(p, o, &mut out);
    out.extend_from_slice(&crc32(p, 0).to_le_bytes());
    out.extend_from_slice(&(p.len() as u32).to_le_bytes());
    out
}

/// The output of a stream inflated in proven parallel segments, then serially
/// (jdai's `Pieces`).
pub struct Pieces {
    parts: Vec<Vec<u8>>,
    sums: Vec<u32>,
    consumed: usize,
    total: usize,
}

impl Pieces {
    /// The decoded pieces, in order; their concatenation is the output.
    pub fn parts(&self) -> &[Vec<u8>] {
        &self.parts
    }

    /// Each part's Adler-32 (from 1), when the parallel path filled them.
    pub fn sums(&self) -> &[u32] {
        &self.sums
    }

    /// The input bytes the deflate stream took.
    pub fn consumed(&self) -> usize {
        self.consumed
    }

    /// The total decoded size.
    pub fn total(&self) -> usize {
        self.total
    }

    /// The pieces, giving up the structure.
    pub fn into_parts(self) -> Vec<Vec<u8>> {
        self.parts
    }
}

/// A speculative segment's result (jdai's `inflate_pieces::Seg`).
struct Seg {
    out: Vec<u8>,
    /// input offset where it stopped (or the stream ended)
    end: usize,
    /// adler32 of out, taken while it is in cache
    sum: u32,
    ok: bool,
    final_: bool,
}

/// Inflate a raw DEFLATE stream, in parallel where full-flush block boundaries
/// can be proven (jdai's `inflate_pieces`): each share of the input is decoded
/// speculatively from just after the first `00 00 FF FF` mark in it, with no
/// history, up to the first boundary at or past the next start. A start counts
/// only when the proven inflate before it ends exactly there — the speculative
/// inflate refuses any back-reference before its own start, so its output is
/// what a serial inflate would give. Anything not proven is inflated serially
/// from the last proven point, with its history, so every stream decodes
/// correctly. `expected` is the known output size when there is one (0:
/// unknown); `limit` caps the output (0: no cap).
pub fn inflate_pieces(p: &[u8], limit: usize, expected: usize) -> Result<Pieces> {
    let n = p.len();
    let mut r = Pieces {
        parts: Vec::new(),
        sums: Vec::new(),
        consumed: 0,
        total: 0,
    };
    let threads = threads();
    let pmin = PARALLEL_MIN.load(Ordering::Relaxed);
    let share = std::cmp::max(pmin / 4, 256);
    // split when the input is large, or when the output is known to be
    let big = n >= pmin || (expected >= (2 << 20) && n >= 4 * 256);

    if threads <= 1 || !big || n < 4 * std::cmp::min(share, std::cmp::max(n / 64, 256)) {
        let (out, consumed) = inflate_from(p, 0, Vec::new(), limit)?;
        r.total = out.len();
        r.consumed = consumed;
        r.parts.push(out);
        return Ok(r);
    }

    // candidate starts: just after the first 00 00 FF FF in each share
    let ns = std::cmp::max(
        2,
        std::cmp::min(
            n / std::cmp::min(share, std::cmp::max(n / 64, 256)),
            threads * 4,
        ),
    );
    // each share's first mark, found on threads, then kept in order
    let found = mark_shares(p, ns);
    let mut starts = vec![0usize];
    for &f in found.iter().skip(1) {
        if f < n && f > *starts.last().unwrap() {
            starts.push(f);
        }
    }

    let mut segs = run_segments(p, &starts, limit, expected);

    // chain the proven segments in order; where the chain breaks (a chance
    // mark, a segment that failed), inflate serially from there, with history,
    // only up to the first block boundary at or past the next segment that
    // decoded, and go on chaining from there
    let mut at = 0usize;
    loop {
        // a proven segment that starts where the output so far ends
        let j = starts.partition_point(|&s| s < at);
        if j < starts.len() && starts[j] == at && segs[j].ok {
            // the segment's buffer moves into the result (C++ moves g.out):
            // cloning it here cost one extra full copy of the output, a whole
            // output's worth of memmove over a large stream
            let g = &mut segs[j];
            let out = std::mem::take(&mut g.out);
            let (end, sum, final_) = (g.end, g.sum, g.final_);
            at = end;
            add(&mut r, out, sum, limit)?;
            if final_ {
                r.consumed = at;
                return Ok(r);
            }
            continue;
        }

        // serially to the first boundary at or past the next segment that decoded
        let mut next = if j < starts.len() && starts[j] == at {
            j + 1
        } else {
            j
        };
        while next < starts.len() && !segs[next].ok {
            next += 1;
        }
        let target = if next < starts.len() {
            starts[next]
        } else {
            usize::MAX
        };

        // the history: the last 32 KiB of the output so far
        let mut history = Vec::new();
        for b in r.parts.iter().rev() {
            if history.len() >= 32768 {
                break;
            }
            let take = std::cmp::min(b.len(), 32768 - history.len());
            let mut chunk = b[b.len() - take..].to_vec();
            chunk.append(&mut history);
            history = chunk;
        }
        let hlen = history.len();

        let f_limit = if limit != 0 {
            limit - std::cmp::min(limit, r.total) + hlen
        } else {
            0
        };
        let span = if target == usize::MAX { n } else { target } - at;
        let mut f = Inflater::new(&p[at..], history, hlen, f_limit);
        f.base = at;
        f.stop = if target == usize::MAX {
            None
        } else {
            Some(target)
        };
        let want = std::cmp::min(
            if limit != 0 { limit + hlen } else { usize::MAX },
            hlen + std::cmp::max(span * 4, 4096),
        );
        if want > f.out.len() {
            f.out.resize(want, 0);
        }
        f.run()?;
        let final_ = f.stopped_at.is_none();
        let end = if final_ {
            f.consumed_stream()
        } else {
            f.stopped_at.unwrap()
        };
        let mut tail = f.out;
        tail.drain(..hlen);
        // the checksum of a large serial span on threads: one stream's whole
        // output can be tens of megabytes, and a one-thread sum of it is a
        // noticeable part of the decode (the C++ sums its spans with one AVX2
        // pass; pieces up to PARALLEL_PIECE stay serial)
        let sum = adler32_parallel(&tail, 0);
        add(&mut r, tail, sum, limit)?;
        at = end;
        if final_ {
            r.consumed = at;
            return Ok(r);
        }
    }
}

/// Append a proven piece, enforcing the output limit.
fn add(r: &mut Pieces, out: Vec<u8>, sum: u32, limit: usize) -> Result<()> {
    r.total += out.len();
    if limit != 0 && r.total > limit {
        return Err(BadData(
            "the decompressed data exceed the size limit".into(),
        ));
    }
    r.parts.push(out);
    r.sums.push(sum);
    Ok(())
}

/// Find each share's first full-flush mark (`00 00 FF FF`), on threads (jdai's
/// memchr scan). Share j covers `[j * (n / ns), (j + 1) * (n / ns))`, clipped
/// to the input; the result for share j is the offset just past its first mark,
/// or `usize::MAX` when it has none.
fn mark_shares(p: &[u8], ns: usize) -> Vec<usize> {
    let n = p.len();
    let unit = n / ns;
    let out = Mutex::new(vec![usize::MAX; ns]);
    on_threads(ns - 1, 0, |j1| {
        let j = j1 + 1;
        let from = j * unit;
        let to = std::cmp::min(n, (j + 1) * unit);
        let mut q = from;
        // the scan only reaches where a whole mark still fits (jdai's
        // memchr(q, 0, end - q - 3)), so the check below stays in bounds.
        // memchr's vectorised search is what jdai's scan does; the element-wise
        // one it replaces cost ~6x more on a large stream
        while to >= q + 4 {
            match memchr::memchr(0, &p[q..to - 3]) {
                Some(k) => {
                    q += k;
                    if p[q + 1] == 0 && p[q + 2] == 0xFF && p[q + 3] == 0xFF {
                        out.lock().unwrap()[j] = q + 4;
                        break;
                    }
                    q += 1;
                }
                None => break,
            }
        }
    });
    out.into_inner().unwrap()
}

/// Decode the speculative segments (jdai's `inflate_pieces` work loop): each
/// starts just after its share's first mark, with no history, and stops at the
/// next start (or the end). A segment that fails — a chance mark, or a
/// back-reference into earlier data — is marked not ok.
fn run_segments(p: &[u8], starts: &[usize], limit: usize, expected: usize) -> Vec<Seg> {
    let nseg = starts.len();
    let n = p.len();
    let guess = if expected != 0 {
        expected / nseg + 65536
    } else {
        (n / nseg) * 4
    };
    let results: Vec<Mutex<Option<Seg>>> = (0..nseg).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let next = &next;
    let nthread = std::cmp::min(threads(), nseg);
    std::thread::scope(|s| {
        for _ in 0..nthread {
            let results = &results;
            s.spawn(move || loop {
                let j = next.fetch_add(1, Ordering::Relaxed);
                if j >= nseg {
                    break;
                }
                *results[j].lock().unwrap() = Some(decode_segment(p, starts, j, guess, limit));
            });
        }
    });
    let mut out = Vec::with_capacity(nseg);
    for slot in results {
        out.push(slot.into_inner().unwrap().unwrap());
    }
    out
}

/// One speculative segment: inflate from `starts[j]` with no history, stopping
/// at the next start (or running to the end).
fn decode_segment(p: &[u8], starts: &[usize], j: usize, guess: usize, limit: usize) -> Seg {
    let start = starts[j];
    let stop = if j + 1 < starts.len() {
        starts[j + 1]
    } else {
        usize::MAX
    };
    let cap = std::cmp::max(
        std::cmp::min(if limit != 0 { limit } else { usize::MAX }, guess),
        4096,
    );
    // zeroed by the allocator (fresh pages for a large buffer), not by a
    // pass of writes as resizing an empty vector would do
    let mut f = Inflater::new(&p[start..], vec![0u8; cap], 0, limit);
    f.base = start;
    f.stop = Some(stop);
    match f.run() {
        Ok(()) => {
            let (final_, end) = match f.stopped_at {
                None => (true, f.consumed_stream()),
                Some(at) => (false, at),
            };
            Seg {
                final_,
                end,
                // the sum of a large segment on threads: with one proven start
                // covering the stream, this is the whole output, and a one-thread
                // sum of it is a noticeable part of the decode (pieces up to
                // PARALLEL_PIECE stay serial, so a piecewise stream's segments do)
                sum: adler32_parallel(&f.out, 0),
                out: std::mem::take(&mut f.out),
                ok: true,
            }
        }
        Err(_) => Seg {
            // a chance mark, or a back-reference into earlier data
            out: Vec::new(),
            end: 0,
            sum: 1,
            ok: false,
            final_: false,
        },
    }
}

/// The zlib stream `p`, decoded (jdai's `zlib_decompress`); `limit` caps the
/// output (0: no cap).
pub fn zlib_decompress(p: &[u8], limit: usize) -> Result<Vec<u8>> {
    check_zlib_header(p)?;
    let n = p.len();
    let r = inflate_pieces(&p[2..], limit, 0)?;
    if 2 + r.consumed + 4 > n {
        return Err(BadData("the zlib stream has no checksum".into()));
    }
    let t = &p[2 + r.consumed..];
    let want = u32::from_be_bytes([t[0], t[1], t[2], t[3]]);
    let mut all = Vec::with_capacity(r.total());
    for part in &r.parts {
        all.extend_from_slice(part);
    }
    if adler32_parallel(&all, 0) != want {
        return Err(BadData("the zlib checksum does not match".into()));
    }
    Ok(all)
}

/// The RFC 1950 header checks jdai's zlib decoders share.
fn check_zlib_header(p: &[u8]) -> Result<()> {
    let n = p.len();
    if n < 6
        || (p[0] & 0x0F) != 8
        || (p[0] >> 4) > 7
        || !((p[0] as usize) << 8 | p[1] as usize).is_multiple_of(31)
    {
        return Err(BadData("not a zlib stream".into()));
    }
    if p[1] & 0x20 != 0 {
        return Err(BadData(
            "zlib streams with a preset dictionary are not supported".into(),
        ));
    }
    Ok(())
}

/// Decode the zlib stream `p` straight into `dst`, unshuffling on the way when
/// `shuffle` (> 1) gives the element size (jdai's `zlib_decompress_into`).
/// Returns false when the stream decodes to a size other than `dst.len()`.
pub fn zlib_decompress_into(p: &[u8], dst: &mut [u8], shuffle: usize) -> Result<bool> {
    check_zlib_header(p)?;
    let n = p.len();
    let size = dst.len();
    let r = inflate_pieces(&p[2..], size, size)?;
    if r.total != size {
        return Ok(false);
    }
    if 2 + r.consumed + 4 > n {
        return Err(BadData("the zlib stream has no checksum".into()));
    }

    // each piece's offset in the output and its length
    let nparts = r.parts.len();
    let mut offset = vec![0usize; nparts];
    let mut len = vec![0usize; nparts];
    for k in 0..nparts {
        len[k] = r.parts[k].len();
        offset[k] = if k > 0 { offset[k - 1] + len[k - 1] } else { 0 };
    }

    let have_sums = r.sums.len() == nparts;
    // the per-piece sums, computed on the pieces while they are in cache
    // (jdai does the copy and the sums together on one pass; here the copy
    // happens first, so the sums fall back to recomputing when the serial path
    // left none)
    let sums: Vec<u32> = {
        let parts = &r.parts;
        let src = &r.sums;
        let cell = Mutex::new(vec![0u32; nparts]);
        on_threads(nparts, if have_sums { 1 } else { size }, |k| {
            let v = if have_sums {
                src[k]
            } else {
                adler32(&parts[k], 1)
            };
            cell.lock().unwrap()[k] = v;
        });
        cell.into_inner().unwrap()
    };

    // copy the pieces into place (or unshuffle them there), each range on its
    // own thread while it is in cache; dst is split into the disjoint task
    // ranges up front, so each task owns its slice (the C++ writes through
    // raw pointers to ranges it knows are disjoint)
    if shuffle > 1 {
        // the unshuffle by element ranges: each task gathers its elements'
        // bytes from every plane (wherever the pieces hold them) and writes
        // the range once
        let count = size / shuffle;
        let range = 1usize << 16;
        let ntask = count.div_ceil(range);
        let parts = &r.parts;
        let mut tasks: Vec<(usize, &mut [u8])> = Vec::with_capacity(ntask);
        let mut rest: &mut [u8] = dst;
        for t in 0..ntask {
            let i0 = t * range;
            let i1 = std::cmp::min(count, i0 + range);
            let n = (i1 - i0) * shuffle;
            let (head, tail) = rest.split_at_mut(n);
            tasks.push((i0, head));
            rest = tail;
        }
        let offset = &offset;
        let len = &len;
        each_task(tasks, size, |(i0, slice)| {
            unshuffle_range(parts, offset, len, slice, shuffle, i0)
        });
    } else {
        let parts = &r.parts;
        let mut tasks: Vec<(&[u8], &mut [u8])> = Vec::with_capacity(nparts);
        let mut rest: &mut [u8] = dst;
        for k in 0..nparts {
            let (head, tail) = rest.split_at_mut(len[k]);
            tasks.push((&parts[k], head));
            rest = tail;
        }
        // at most threads() workers, and none for one piece or a small output
        // (C++: fork_join over min(pieces, threads)); a thread per piece cost
        // more than the copy for a small array
        each_task(tasks, size, |(part, slice)| slice.copy_from_slice(part));
    }

    let t = &p[2 + r.consumed..];
    let want = u32::from_be_bytes([t[0], t[1], t[2], t[3]]);
    let mut a = if sums.is_empty() { 1 } else { sums[0] };
    for k in 1..sums.len() {
        a = adler32_combine(a, sums[k], len[k]);
    }
    if a != want {
        return Err(BadData("the zlib checksum does not match".into()));
    }
    Ok(true)
}

/// Unshuffle the elements of `slice` (elements `[i0, i0 + slice.len() /
/// shuffle)`) from the byte planes the pieces hold: byte `b` of element `u`
/// comes from plane `b`, which may span pieces.
fn unshuffle_range(
    parts: &[Vec<u8>],
    offset: &[usize],
    len: &[usize],
    slice: &mut [u8],
    shuffle: usize,
    i0: usize,
) {
    let total = (offset.last().unwrap() + len.last().unwrap()) / shuffle; // elements
    let i1 = i0 + slice.len() / shuffle;
    // where each plane's bytes for elements [i, i + run) lie: piece k[b] from
    // q[b]
    let mut q = vec![0usize; shuffle];
    let mut k = vec![0usize; shuffle];
    for b in 0..shuffle {
        q[b] = b * total + i0;
        k[b] = offset.partition_point(|&o| o <= q[b]) - 1;
    }
    let mut i = i0;
    let mut at = 0usize;
    while i < i1 {
        let mut run = i1 - i;
        let mut planes: Vec<&[u8]> = Vec::with_capacity(shuffle);
        for b in 0..shuffle {
            while q[b] - offset[k[b]] >= len[k[b]] {
                k[b] += 1; // past this piece (or an empty one)
            }
            run = std::cmp::min(run, len[k[b]] - (q[b] - offset[k[b]]));
            planes.push(&parts[k[b]][q[b] - offset[k[b]]..]);
        }
        unshuffle_planes(&planes, &mut slice[at..at + run * shuffle], run, shuffle);
        at += run * shuffle;
        i += run;
        for item in q.iter_mut() {
            *item += run;
        }
    }
}

/// The gzip stream `p`, decoded (jdai's `gzip_decompress`): one or more
/// members, each checked against its CRC-32 and size. `limit` caps the total
/// output (0: no cap).
pub fn gzip_decompress(p: &[u8], limit: usize) -> Result<Vec<u8>> {
    let n = p.len();
    let mut all = Vec::new();
    let mut at = 0usize;
    loop {
        if n - at < 18 || p[at] != 0x1F || p[at + 1] != 0x8B || p[at + 2] != 8 {
            return Err(BadData("not a gzip stream".into()));
        }
        let flg = p[at + 3];
        let mut q = at + 10;
        // the optional header fields, by the FLG bits
        if flg & 4 != 0 {
            need(n, q, 2)?;
            let xlen = u16::from_le_bytes([p[q], p[q + 1]]) as usize;
            q += 2 + xlen;
            if q > n {
                return Err(BadData("the gzip header is truncated".into()));
            }
        }
        for f in [8u8, 16] {
            if flg & f != 0 {
                loop {
                    need(n, q, 1)?;
                    let b = p[q];
                    q += 1;
                    if b == 0 {
                        break;
                    }
                }
            }
        }
        if flg & 2 != 0 {
            q += 2;
            if q > n {
                return Err(BadData("the gzip header is truncated".into()));
            }
        }
        let member_limit = if limit != 0 {
            limit - std::cmp::min(limit, all.len())
        } else {
            0
        };
        let rr = inflate_pieces(&p[q..], member_limit, 0)?;
        let mut part = Vec::with_capacity(rr.total());
        for piece in &rr.parts {
            part.extend_from_slice(piece);
        }
        q += rr.consumed;
        need(n, q, 8)?;
        let crc = u32::from_le_bytes([p[q], p[q + 1], p[q + 2], p[q + 3]]);
        let sz = u32::from_le_bytes([p[q + 4], p[q + 5], p[q + 6], p[q + 7]]);
        if crc32(&part, 0) != crc || part.len() as u32 != sz {
            return Err(BadData("the gzip checksum or size does not match".into()));
        }
        all.extend_from_slice(&part);
        at = q + 8;
        if at >= n {
            break;
        }
    }
    Ok(all)
}

/// Whether `k` bytes fit at input offset `q` (jdai's `need`).
fn need(n: usize, q: usize, k: usize) -> Result<()> {
    if q + k > n {
        return Err(BadData("the gzip header is truncated".into()));
    }
    Ok(())
}
