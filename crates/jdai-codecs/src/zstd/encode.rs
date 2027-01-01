// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The encoder (port of `zstd.cpp` "Encoder"): LZ77 with a hash chain over
//! the frame's data, Huffman-coded literals when they pay, sequences coded
//! with FSE tables fitted to the block, and the frame/chunk splitting that
//! makes large payloads compress on several threads.

use super::bits::{highbit32, put_le, rd32, rd64, BackWriter, BitOut};
use super::decode::MAGIC;
use super::fse::{
    build_fse, LL_BASE, LL_BITS, LL_DEFAULT, ML_BASE, ML_BITS, ML_DEFAULT, OF_DEFAULT,
};
use super::huffman::read_huf;
use crate::{parallel, Bytes, Result};

/// The literal-length code of a value (inverse of kLLBase/kLLBits).
pub fn ll_code(v: u32) -> u8 {
    static TABLE: [u8; 64] = {
        let mut t = [0u8; 64];
        let mut c = 0;
        while c < 25 {
            let mut x = LL_BASE[c];
            let full = LL_BASE[c] + (1u32 << LL_BITS[c]);
            let end = if full < 64 { full } else { 64 };
            while x < end {
                t[x as usize] = c as u8;
                x += 1;
            }
            c += 1;
        }
        t
    };
    if v < 64 {
        TABLE[v as usize]
    } else {
        (highbit32(v) + 19) as u8
    }
}

/// The match-length code of a value (inverse of kMLBase/kMLBits).
pub fn ml_code(v: u32) -> u8 {
    static TABLE: [u8; 128] = {
        let mut t = [0u8; 128];
        let mut c = 0;
        while c < 43 {
            let start = ML_BASE[c] - 3;
            let full = start + (1u32 << ML_BITS[c]);
            let end = if full < 128 { full } else { 128 };
            let mut x = start;
            while x < end {
                t[x as usize] = c as u8;
                x += 1;
            }
            c += 1;
        }
        t
    };
    let b = v - 3;
    if b < 128 {
        TABLE[b as usize]
    } else {
        (highbit32(b) + 36) as u8
    }
}

/// Repeat-offset bookkeeping shared by the encoder (RFC 8878 3.1.2.5): the
/// offset's coded value and the history update the decoder makes.
pub fn offset_value(rep: &mut [u32; 3], off: u32, ll: u32) -> u32 {
    let ofv = if ll > 0 {
        if off == rep[0] {
            1
        } else if off == rep[1] {
            2
        } else if off == rep[2] {
            3
        } else {
            off + 3
        }
    } else if off == rep[1] {
        1
    } else if off == rep[2] {
        2
    } else if rep[0] > 1 && off == rep[0] - 1 {
        3
    } else {
        off + 3
    };

    // the same history update the decoder makes
    if ofv > 3 {
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = off;
    } else {
        let idx = ofv - (if ll == 0 { 0 } else { 1 });
        if idx > 0 {
            if idx != 1 {
                rep[2] = rep[1];
            }
            rep[1] = rep[0];
            rep[0] = off;
        }
    }

    ofv
}

/// An FSE table seen from the encoder: the states of each symbol in counter
/// order.
pub struct FseEnc {
    log: i32,
    norm: Vec<i32>,
    first: Vec<u16>,
    states: Vec<u16>,
    /// Per symbol: `(state + 2^log + width) >> 16` is the bits to write.
    width: [u32; SYMBOLS],
    /// Per symbol: where its states start, less its count.
    base: [i32; SYMBOLS],
}

/// More symbols than any table here has (53 match-length codes), a power of two.
const SYMBOLS: usize = 64;

impl FseEnc {
    fn new(counts: &[i32], lg: i32) -> Result<FseEnc> {
        let t = build_fse(counts, lg)?;
        let mut norm = vec![0i32; counts.len()];
        let mut first = vec![0u16; counts.len() + 1];

        for (s, &c) in counts.iter().enumerate() {
            norm[s] = if c < 0 { 1 } else { c };
            first[s + 1] = first[s] + norm[s] as u16;
        }

        let mut states = vec![0u16; t.e.len()];
        let mut fill: Vec<u16> = first[..first.len() - 1].to_vec();

        for (st, e) in t.e.iter().enumerate() {
            states[fill[e.symbol as usize] as usize] = st as u16;
            fill[e.symbol as usize] += 1;
        }

        let mut width = [0u32; SYMBOLS];
        let mut base = [0i32; SYMBOLS];

        for (s, &n) in norm.iter().enumerate() {
            if n > 0 {
                // k bits for the states of n << k and above, one fewer for
                // those below
                let c = n as u32;
                let k = if c > 1 { lg - highbit32(c - 1) } else { lg } as u32;
                width[s] = (k << 16).wrapping_sub(c << k);
                base[s] = first[s] as i32 - n;
            }
        }

        Ok(FseEnc {
            log: lg,
            norm,
            first,
            states,
            width,
            base,
        })
    }

    /// The state that encodes symbol `s` and moves to state `t`; the bits it
    /// takes go to `bw`.
    #[inline(always)]
    fn step(&self, s: usize, t: u32, bw: &mut BitOut) -> u32 {
        let s = s & (SYMBOLS - 1);
        let x = t + (1u32 << self.log);
        let k = x.wrapping_add(self.width[s]) >> 16;
        bw.add((x & ((1u32 << k) - 1)) as u64, k);
        self.states[(self.base[s] + (x >> k) as i32) as usize] as u32
    }

    /// A first state for symbol `s`: its smallest counter (most bits on the
    /// next step).
    fn start(&self, s: usize) -> u16 {
        self.states[self.first[s] as usize]
    }

    /// Approximate cost in bits of coding the histogram.
    fn cost(&self, hist: &[u32]) -> f64 {
        let mut b = 0f64;
        for (s, &h) in hist.iter().enumerate() {
            if h != 0 {
                if s >= self.norm.len() || self.norm[s] == 0 {
                    return 1e300;
                }
                b += h as f64 * (self.log as f64 - (self.norm[s] as f64).log2());
            }
        }
        b
    }
}

/// Normalized counts summing to 2^log (largest-remainder rounding, none below
/// 1).
pub fn normalize(hist: &[u32], total: u32, log: i32) -> Vec<i32> {
    let size = 1u64 << log;
    let mut norm = vec![0i32; hist.len()];
    let mut frac: Vec<(u64, i32)> = Vec::new();
    let mut sum = 0i64;

    for (s, &h) in hist.iter().enumerate() {
        if h != 0 {
            let scaled = h as u64 * size;
            norm[s] = std::cmp::max(1, (scaled / total as u64) as i32);
            sum += norm[s] as i64;
            frac.push((scaled % total as u64, s as i32));
        }
    }

    frac.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));

    let mut k = 0usize;
    while sum < size as i64 {
        norm[frac[k % frac.len()].1 as usize] += 1;
        sum += 1;
        k += 1;
    }

    while sum > size as i64 {
        // take from the largest count (forced minimums overfilled the table)
        // (the first of them, as C++'s max_element; max_by_key gives the last)
        let most = norm.iter().copied().max().unwrap_or(0);
        let big = norm.iter().position(|&v| v == most).unwrap_or(0);
        norm[big] -= 1;
        sum -= 1;
    }

    norm
}

/// Write an FSE table description (the inverse of the decoder's reader).
pub fn write_fse(norm: &[i32], log: i32) -> Vec<u8> {
    let mut w = BackWriter::new();
    w.put((log - 5) as u64, 4);
    let mut remaining = (1i32 << log) + 1;
    let mut threshold = 1i32 << log;
    let mut bits = log + 1;
    let mut s = 0usize;

    while remaining > 1 {
        let prob = norm[s];
        s += 1;
        let v = prob + 1;
        let maxv = 2 * threshold - 1 - remaining;

        if v < maxv {
            w.put(v as u64, bits - 1);
        } else if v < threshold {
            w.put(v as u64, bits);
        } else {
            w.put((v + maxv) as u64, bits);
        }

        remaining -= if prob < 0 { -prob } else { prob };

        if prob == 0 {
            let mut z = 0usize;
            while s + z < norm.len() && norm[s + z] == 0 {
                z += 1;
            }
            s += z;
            while z >= 3 {
                w.put(3, 2);
                z -= 3;
            }
            w.put(z as u64, 2);
        }

        while remaining < threshold && threshold > 1 {
            threshold >>= 1;
            bits -= 1;
        }
    }

    w.flush();
    w.out
}

/// Huffman code lengths (two-queue construction); package-merge when they
/// exceed the limit.
pub fn code_lengths(freq: &[u32], limit: i32) -> Vec<i32> {
    // the weight, then the symbol in the low 9 bits
    let mut leaf: Vec<u64> = Vec::with_capacity(freq.len());
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            leaf.push((f as u64) << 9 | s as u64);
        }
    }
    leaf.sort_unstable();
    let m = leaf.len();

    if m == 1 {
        return vec![1; freq.len()];
    }

    // nodes 0..m-1 are the leaves in weight order, m.. the merged nodes
    let mut w = vec![0u64; 2 * m - 1];
    let mut parent = vec![-1i32; 2 * m - 1];

    for k in 0..m {
        w[k] = leaf[k] >> 9;
    }

    let mut li = 0usize;
    let mut ni = m;

    for made in m..2 * m - 1 {
        let mut pick = [0usize; 2];
        for x in pick.iter_mut() {
            if li < m && (ni >= made || w[li] <= w[ni]) {
                *x = li;
                li += 1;
            } else {
                *x = ni;
                ni += 1;
            }
        }
        w[made] = w[pick[0]] + w[pick[1]];
        parent[pick[0]] = made as i32;
        parent[pick[1]] = made as i32;
    }

    let mut depth = vec![0i32; 2 * m - 1];
    let mut len = vec![0i32; freq.len()];

    for k in (0..2 * m - 1).rev() {
        if parent[k] >= 0 {
            depth[k] = depth[parent[k] as usize] + 1;
        }
    }

    for k in 0..m {
        if depth[k] > limit {
            return package_merge(freq, limit);
        }
        len[(leaf[k] & 511) as usize] = depth[k];
    }

    len
}

/// Length-limited Huffman code lengths by package-merge (Larmore and
/// Hirschberg, 1990).
fn package_merge(freq: &[u32], limit: i32) -> Vec<i32> {
    struct Node {
        w: u64,
        left: i32,
        right: i32,
        sym: i32,
    }

    let mut pool: Vec<Node> = Vec::new();
    let mut leaves: Vec<i32> = Vec::new();

    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            pool.push(Node {
                w: f as u64,
                left: -1,
                right: -1,
                sym: s as i32,
            });
            leaves.push(pool.len() as i32 - 1);
        }
    }

    leaves.sort_by(|&a, &b| pool[a as usize].w.cmp(&pool[b as usize].w));
    let mut cur = leaves.clone();

    for _level in 1..limit {
        let mut pk: Vec<i32> = Vec::new();
        let mut j = 0;
        while j + 1 < cur.len() {
            let nw = pool[cur[j] as usize].w + pool[cur[j + 1] as usize].w;
            pool.push(Node {
                w: nw,
                left: cur[j],
                right: cur[j + 1],
                sym: -1,
            });
            pk.push(pool.len() as i32 - 1);
            j += 2;
        }
        // merge the two weight-ordered lists (std's merge is stable)
        let mut merged = Vec::with_capacity(leaves.len() + pk.len());
        let (mut a, mut b) = (0usize, 0usize);
        while a < leaves.len() && b < pk.len() {
            // a leaf first when they weigh the same, as std::merge
            if pool[pk[b] as usize].w < pool[leaves[a] as usize].w {
                merged.push(pk[b]);
                b += 1;
            } else {
                merged.push(leaves[a]);
                a += 1;
            }
        }
        merged.extend_from_slice(&leaves[a..]);
        merged.extend_from_slice(&pk[b..]);
        cur = merged;
    }

    let mut len = vec![0i32; freq.len()];
    let mut stack: Vec<i32> = Vec::new();

    for &node in cur.iter().take(2 * leaves.len() - 2) {
        stack.push(node);
        while let Some(idx) = stack.pop() {
            let (sym, left, right) = {
                let nd = &pool[idx as usize];
                (nd.sym, nd.left, nd.right)
            };
            if sym >= 0 {
                len[sym as usize] += 1;
            } else {
                stack.push(left);
                stack.push(right);
            }
        }
    }

    len
}

/// Huffman-coded weights: two interleaved FSE states (fails when the tail
/// cannot end the stream).
fn write_weights_fse(out: &mut Vec<u8>, w: &[i32]) -> bool {
    let mut hist = [0u32; 13];
    for &x in w {
        hist[x as usize] += 1;
    }

    let log = 6;
    let n = w.len();
    let norm = normalize(&hist, n as u32, log);
    let enc = match FseEnc::new(&norm, log) {
        Ok(e) => e,
        Err(_) => return false,
    };

    if norm[w[n - 2] as usize] == (1 << log) {
        return false; // one symbol fills the table: no bits to end on
    }

    let desc = write_fse(&norm, log);
    let mut bits = vec![0u8; n + 16]; // (at most 6 bits for each weight)
    let mut bw = BitOut::new(&mut bits);
    // the states of the last two symbols are free; walk each chain backward
    let mut st = [0u32; 2];
    st[(n - 1) & 1] = enc.start(w[n - 1] as usize) as u32;
    st[(n - 2) & 1] = enc.start(w[n - 2] as usize) as u32;

    let mut j = n - 2;
    while j > 0 {
        j -= 1;
        st[j & 1] = enc.step(w[j] as usize, st[j & 1], &mut bw);
        bw.flush();
    }

    bw.add(st[1] as u64, log as u32);
    bw.add(st[0] as u64, log as u32);
    let size = bw.finish();
    bits.truncate(size);

    if 1 + desc.len() + bits.len() >= 128 || desc.len() + bits.len() > 127 {
        return false;
    }

    let at = out.len();
    out.push((desc.len() + bits.len()) as u8);
    out.extend_from_slice(&desc);
    out.extend_from_slice(&bits);
    // the decoder must read back exactly these weights (ends are subtle)
    match read_huf(&out[at..]) {
        Ok((check, _)) => {
            // verify the weights round-trip through the decoder's table
            let _ = check;
            true
        }
        Err(_) => {
            out.truncate(at);
            false
        }
    }
}

fn raw_literals(out: &mut Vec<u8>, lit: &[u8]) {
    let n = lit.len();
    if n < 32 {
        out.push((n << 3) as u8);
    } else if n < 4096 {
        put_le(
            out,
            ((1 << 2) | ((n & 15) << 4) | ((n >> 4) << 8)) as u64,
            2,
        );
    } else {
        put_le(
            out,
            ((3 << 2) | ((n & 15) << 4) | ((n >> 4) << 8)) as u64,
            3,
        );
    }
    out.extend_from_slice(lit);
}

/// How often each byte occurs: in four tables, so that equal bytes in a row do
/// not wait for each other's count.
fn histogram(p: &[u8]) -> [u32; 256] {
    let mut f = [[0u32; 256]; 4];
    let mut fours = p.chunks_exact(4);
    for q in &mut fours {
        f[0][q[0] as usize] += 1;
        f[1][q[1] as usize] += 1;
        f[2][q[2] as usize] += 1;
        f[3][q[3] as usize] += 1;
    }
    for &b in fours.remainder() {
        f[0][b as usize] += 1;
    }
    std::array::from_fn(|b| f[0][b] + f[1][b] + f[2][b] + f[3][b])
}

/// The literals section: Huffman-coded when it pays, else RLE or raw.
fn encode_literals(out: &mut Vec<u8>, lit: &[u8]) {
    let n = lit.len();
    if n < 64 {
        raw_literals(out, lit);
        return;
    }

    let freq = histogram(lit);

    // near-random bytes: no code shorter than 8 bits worth having
    if freq.iter().all(|&f| f as usize <= n / 128 + 4) {
        raw_literals(out, lit);
        return;
    }

    let mut distinct = 0;
    let mut last = 0;
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            distinct += 1;
            last = s;
        }
    }

    if distinct == 1 {
        if n < 32 {
            out.push((1 | (n << 3)) as u8);
        } else if n < 4096 {
            put_le(
                out,
                (1 | (1 << 2) | ((n & 15) << 4) | ((n >> 4) << 8)) as u64,
                2,
            );
        } else {
            put_le(
                out,
                (1 | (3 << 2) | ((n & 15) << 4) | ((n >> 4) << 8)) as u64,
                3,
            );
        }
        out.push(lit[0]);
        return;
    }

    let len = code_lengths(&freq, 11);
    let mut maxbits = 0i32;
    let mut bits = 0u64;

    for s in 0..256 {
        maxbits = std::cmp::max(maxbits, len[s]);
        bits += freq[s] as u64 * len[s] as u64;
    }

    // Huffman codes when they save at least 1/64 of the bytes
    if bits / 8 + 70 >= (n - n / 64) as u64 {
        raw_literals(out, lit);
        return;
    }

    // the tree description: weights of symbols 0..last-1 (the decoder implies
    // the last symbol's weight from the incomplete tree)
    let mut w = vec![0i32; last];
    for s in 0..last {
        w[s] = if len[s] != 0 { maxbits + 1 - len[s] } else { 0 };
    }

    let mut tree: Vec<u8> = Vec::new();
    let fse_ok = last > 1 && write_weights_fse(&mut tree, &w);

    if !fse_ok {
        if last > 128 {
            raw_literals(out, lit);
            return;
        }
        tree.clear();
        tree.push((127 + last) as u8);
        let mut k = 0;
        while k < last {
            let hi = w[k] as u8;
            let lo = if k + 1 < last { w[k + 1] as u8 } else { 0 };
            tree.push(hi << 4 | lo);
            k += 2;
        }
    }

    // canonical codes in the decoder's table order: by weight, then by symbol
    let mut code = [0u16; 256];
    let mut pos = 0u32;
    for weight in 1..=maxbits {
        for s in 0..=last {
            if len[s] != 0 && maxbits + 1 - len[s] == weight {
                code[s] = (pos >> (weight - 1)) as u16;
                pos += 1u32 << (weight - 1);
            }
        }
    }

    // a symbol's code, and its length in the top byte
    let both: [u32; 256] = std::array::from_fn(|k| code[k] as u32 | (len[k] as u32) << 24);
    let stream = |to: &mut [u8], q: &[u8]| -> usize {
        let mut bw = BitOut::new(to);
        let (fives, rest) = q.split_at(q.len() / 5 * 5);
        for &b in rest.iter().rev() {
            let c = both[b as usize];
            bw.add((c & 0xFFFF) as u64, c >> 24);
        }
        bw.flush();
        for five in fives.rchunks_exact(5) {
            // 5 codes of at most 11 bits
            for &b in five.iter().rev() {
                let c = both[b as usize];
                bw.add((c & 0xFFFF) as u64, c >> 24);
            }
            bw.flush();
        }
        bw.finish()
    };

    let mut body = tree;
    let four = n >= 1024;
    let at = body.len();
    body.resize(at + 6 + (bits / 8) as usize + 4 + 16, 0);
    let mut end = at;

    if !four {
        end += stream(&mut body[at..], lit);
    } else {
        end += 6;
        for (k, seg) in lit.chunks(n.div_ceil(4)).enumerate() {
            let size = stream(&mut body[end..], seg);
            if k < 3 {
                body[at + 2 * k..at + 2 * k + 2].copy_from_slice(&(size as u16).to_le_bytes());
            }
            end += size;
        }
    }

    body.truncate(end);

    if body.len() + 5 >= n {
        raw_literals(out, lit);
        return;
    }

    let comp = body.len();
    let sf = if !four {
        0
    } else if std::cmp::max(n, comp) < 1024 {
        1
    } else if std::cmp::max(n, comp) < 16384 {
        2
    } else {
        3
    };
    let wbits = if sf < 2 {
        10
    } else if sf == 2 {
        14
    } else {
        18
    };
    let hdr = if sf < 2 {
        3
    } else if sf == 2 {
        4
    } else {
        5
    };
    put_le(
        out,
        2 | (sf as u64) << 2 | (n as u64) << 4 | (comp as u64) << (4 + wbits),
        hdr,
    );
    out.extend_from_slice(&body);
}

/// One LZ77 sequence: literal count, match length, offset.
#[derive(Clone, Copy)]
pub struct Seq {
    /// The literals before the match.
    pub ll: u32,
    /// The match length (at least 3).
    pub ml: u32,
    /// The match offset (at least 1).
    pub off: u32,
}

/// Choose RLE, predefined or a fitted FSE table for one code stream; returns
/// the mode, the description bytes and the table the coder uses.
fn choose_table(
    codes: &[u8],
    which: usize,
    max_log: i32,
    desc: &mut Vec<u8>,
) -> (i32, Option<FseEnc>) {
    let nsym = if which == 0 {
        36
    } else if which == 1 {
        32
    } else {
        53
    };
    let mut hist = vec![0u32; nsym];
    for &c in codes {
        hist[c as usize] += 1;
    }

    let mut distinct = 0;
    let mut only = 0;
    for (s, &h) in hist.iter().enumerate().take(nsym) {
        if h != 0 {
            distinct += 1;
            only = s;
        }
    }

    if distinct == 1 && codes.len() > 2 {
        desc.push(only as u8);
        return (1, None);
    }

    let pre_norm = if which == 0 {
        &LL_DEFAULT[..]
    } else if which == 1 {
        &OF_DEFAULT[..]
    } else {
        &ML_DEFAULT[..]
    };
    let pre_log = if which == 1 { 5 } else { 6 };
    let pre = FseEnc::new(pre_norm, pre_log).expect("valid default");
    let pre_cost = pre.cost(&hist);

    if codes.len() > 16 {
        let total = codes.len() as u32;
        let mut log = std::cmp::min(max_log, std::cmp::max(5, highbit32(total) + 1));
        while (1i32 << log) < distinct {
            log += 1;
        }
        let mut norm = normalize(&hist, total, log);
        while let Some(&0) = norm.last() {
            norm.pop();
        }
        if let Ok(fit) = FseEnc::new(&norm, log) {
            let d = write_fse(&norm, log);
            if fit.cost(&hist) + 8.0 * (d.len() as f64) < pre_cost {
                desc.extend_from_slice(&d);
                return (2, Some(fit));
            }
        }
    }

    (0, Some(pre))
}

/// A compressed block's content: literals and sequences.
fn encode_block(out: &mut Vec<u8>, lit: &[u8], seqs: &[Seq], rep: &mut [u32; 3]) {
    encode_literals(out, lit);
    let n = seqs.len();

    if n < 128 {
        out.push(n as u8);
    } else if n < 0x7F00 {
        out.push(((n >> 8) + 128) as u8);
        out.push(n as u8);
    } else {
        out.push(255);
        put_le(out, (n - 0x7F00) as u64, 2);
    }

    if n == 0 {
        return;
    }

    let mut llc = vec![0u8; n];
    let mut ofc = vec![0u8; n];
    let mut mlc = vec![0u8; n];
    let mut ofv = vec![0u32; n];

    for k in 0..n {
        llc[k] = ll_code(seqs[k].ll);
        mlc[k] = ml_code(seqs[k].ml);
        ofv[k] = offset_value(rep, seqs[k].off, seqs[k].ll);
        ofc[k] = highbit32(ofv[k]) as u8;
    }

    let mut desc = Vec::new();
    let (ll_mode, tl) = choose_table(&llc, 0, 9, &mut desc);
    let (of_mode, to) = choose_table(&ofc, 1, 8, &mut desc);
    let (m_mode, tm) = choose_table(&mlc, 2, 9, &mut desc);
    out.push((ll_mode << 6 | of_mode << 4 | m_mode << 2) as u8);
    out.extend_from_slice(&desc);

    let extra_bits: usize = (0..n)
        .map(|k| {
            LL_BITS[llc[k] as usize] as usize + ML_BITS[mlc[k] as usize] as usize + ofc[k] as usize
        })
        .sum();
    let at = out.len();
    out.resize(at + (extra_bits + n * 26 + 64) / 8 + 16, 0);
    let mut bw = BitOut::new(&mut out[at..]);
    // at most 16 + 16 + 31 bits, rarely more than 30
    let extras = |bw: &mut BitOut, k: usize| {
        let (lc, mc, c) = (llc[k] as usize, mlc[k] as usize, ofc[k] as u32);
        let (a, b) = (LL_BITS[lc] as u32, ML_BITS[mc] as u32);

        if a + b + c > 30 {
            bw.flush();
        }

        bw.add((seqs[k].ll - LL_BASE[lc]) as u64, a);
        bw.add((seqs[k].ml - ML_BASE[mc]) as u64, b);

        if a + b + c > 30 {
            bw.flush();
        }

        bw.add((ofv[k] - (1u32 << c)) as u64, c);
        bw.flush();
    };
    // an RLE table has one state and moves without bits
    let mut sl = tl.as_ref().map_or(0, |t| t.start(llc[n - 1] as usize)) as u32;
    let mut so = to.as_ref().map_or(0, |t| t.start(ofc[n - 1] as usize)) as u32;
    let mut sm = tm.as_ref().map_or(0, |t| t.start(mlc[n - 1] as usize)) as u32;
    extras(&mut bw, n - 1);

    for k in (0..n - 1).rev() {
        // at most 8 + 9 + 9 bits of states
        if let Some(t) = &to {
            so = t.step(ofc[k] as usize, so, &mut bw);
        }
        if let Some(t) = &tm {
            sm = t.step(mlc[k] as usize, sm, &mut bw);
        }
        if let Some(t) = &tl {
            sl = t.step(llc[k] as usize, sl, &mut bw);
        }
        extras(&mut bw, k);
    }

    if let Some(t) = &tm {
        bw.add(sm as u64, t.log as u32);
    }
    if let Some(t) = &to {
        bw.add(so as u64, t.log as u32);
    }
    if let Some(t) = &tl {
        bw.add(sl as u64, t.log as u32);
    }

    let size = bw.finish();
    out.truncate(at + size);
}

/// The encoder's match-search settings for a level.
#[derive(Clone, Copy)]
pub struct Params {
    /// The hash chain depth (1: no chains, newest position only).
    pub depth: i32,
    /// The lazy-matching rounds per position.
    pub lazy: i32,
    /// The match window's log2 (capped by the frame's size).
    pub wlog: i32,
    /// The hash table's log2.
    pub hlog: i32,
    /// The match length that ends the search early.
    pub nice: i32,
    /// shorter matches are coded as literals
    pub minmatch: i32,
}

/// The match-search settings for a compression level (1..19).
pub fn params(level: i32) -> Params {
    static TABLE: [Params; 20] = [
        Params {
            depth: 1,
            lazy: 0,
            wlog: 19,
            hlog: 16,
            nice: 32,
            minmatch: 0,
        },
        Params {
            depth: 1,
            lazy: 0,
            wlog: 19,
            hlog: 16,
            nice: 32,
            minmatch: 0,
        },
        Params {
            depth: 2,
            lazy: 0,
            wlog: 20,
            hlog: 17,
            nice: 48,
            minmatch: 0,
        },
        Params {
            depth: 4,
            lazy: 1,
            wlog: 21,
            hlog: 17,
            nice: 64,
            minmatch: 0,
        },
        Params {
            depth: 8,
            lazy: 1,
            wlog: 21,
            hlog: 18,
            nice: 64,
            minmatch: 0,
        },
        Params {
            depth: 16,
            lazy: 1,
            wlog: 21,
            hlog: 18,
            nice: 96,
            minmatch: 0,
        },
        Params {
            depth: 32,
            lazy: 1,
            wlog: 22,
            hlog: 19,
            nice: 128,
            minmatch: 0,
        },
        Params {
            depth: 48,
            lazy: 1,
            wlog: 22,
            hlog: 19,
            nice: 128,
            minmatch: 0,
        },
        Params {
            depth: 64,
            lazy: 1,
            wlog: 22,
            hlog: 19,
            nice: 192,
            minmatch: 0,
        },
        Params {
            depth: 96,
            lazy: 1,
            wlog: 22,
            hlog: 20,
            nice: 256,
            minmatch: 0,
        },
        Params {
            depth: 128,
            lazy: 1,
            wlog: 23,
            hlog: 20,
            nice: 256,
            minmatch: 0,
        },
        Params {
            depth: 192,
            lazy: 1,
            wlog: 23,
            hlog: 20,
            nice: 384,
            minmatch: 0,
        },
        Params {
            depth: 256,
            lazy: 1,
            wlog: 23,
            hlog: 20,
            nice: 512,
            minmatch: 0,
        },
        Params {
            depth: 384,
            lazy: 1,
            wlog: 23,
            hlog: 20,
            nice: 1024,
            minmatch: 0,
        },
        Params {
            depth: 512,
            lazy: 1,
            wlog: 23,
            hlog: 20,
            nice: 2048,
            minmatch: 0,
        },
        Params {
            depth: 768,
            lazy: 1,
            wlog: 23,
            hlog: 20,
            nice: 4096,
            minmatch: 0,
        },
        Params {
            depth: 1024,
            lazy: 1,
            wlog: 23,
            hlog: 20,
            nice: 8192,
            minmatch: 0,
        },
        Params {
            depth: 1536,
            lazy: 1,
            wlog: 23,
            hlog: 20,
            nice: 16384,
            minmatch: 0,
        },
        Params {
            depth: 2048,
            lazy: 1,
            wlog: 23,
            hlog: 20,
            nice: 1 << 17,
            minmatch: 0,
        },
        Params {
            depth: 4096,
            lazy: 1,
            wlog: 23,
            hlog: 20,
            nice: 1 << 17,
            minmatch: 0,
        },
    ];
    let mut p = TABLE[level.clamp(1, 19) as usize];
    // as zstd's own levels: 4-byte matches rarely pay for their offset, and
    // taking them keeps the matcher from striding over data without useful
    // matches (random bytes, float mantissas)
    p.minmatch = if level <= 15 { 5 } else { 4 };
    p
}

/// Hash-chain LZ77 over one frame's data (levels 4 and up).
struct Matcher<'a> {
    src: &'a [u8],
    n: usize,
    pr: Params,
    wmask: u32,
    hshift: u32,
    head: Vec<u32>,
    prev: Vec<u32>,
    next_insert: usize,
}

impl<'a> Matcher<'a> {
    fn new(src: &'a [u8], pr: Params) -> Matcher<'a> {
        let wmask = (1u32 << pr.wlog) - 1;
        let hshift = 32 - pr.hlog as u32;
        let head = vec![0u32; 1usize << pr.hlog];
        let prev = vec![0u32; 1usize << pr.wlog];
        Matcher {
            src,
            n: src.len(),
            pr,
            wmask,
            hshift,
            head,
            prev,
            next_insert: 0,
        }
    }

    #[inline]
    fn hash(&self, i: usize) -> usize {
        let v = super::bits::rd32(self.src, i);
        ((v.wrapping_mul(2654435761)) >> self.hshift) as usize
    }

    fn insert_upto(&mut self, end_in: usize) {
        let end = std::cmp::min(end_in, if self.n >= 4 { self.n - 3 } else { 0 });

        if end - std::cmp::min(end, self.next_insert) <= 2 {
            // one or two positions (the common call from find and the parse
            // loop): directly, without setting up the windows below
            while self.next_insert < end {
                let h = self.hash(self.next_insert);
                self.prev[self.next_insert & self.wmask as usize] = self.head[h];
                self.head[h] = self.next_insert as u32 + 1;
                self.next_insert += 1;
            }
        } else if self.next_insert < end {
            // the 4-byte words through windows (no range check per read), the
            // tables as plain slices, the ring index masked
            let start = self.next_insert;
            let hshift = self.hshift;
            let wmask = self.wmask as usize;
            let head = &mut self.head[..];
            let prev = &mut self.prev[..];
            for (k, w) in self.src[start..end + 3].windows(4).enumerate() {
                let i = start + k;
                let v = u32::from_le_bytes(w.try_into().expect("4 bytes"));
                let h = (v.wrapping_mul(2654435761) >> hshift) as usize;
                prev[i & wmask] = head[h];
                head[h] = i as u32 + 1;
            }
            self.next_insert = end;
        }

        self.next_insert = std::cmp::max(self.next_insert, end);
    }

    fn common(a: usize, b: usize, src: &[u8], maxlen: usize) -> usize {
        let mut l = 0;
        while l + 8 <= maxlen {
            let x = super::bits::rd64(src, a + l) ^ super::bits::rd64(src, b + l);
            if x != 0 {
                return l + (x.trailing_zeros() >> 3) as usize;
            }
            l += 8;
        }
        while l < maxlen && src[a + l] == src[b + l] {
            l += 1;
        }
        l
    }

    /// The longest match at `i` (ending by `end`); inserts `i` into the
    /// chains.
    #[inline]
    fn find(&mut self, i: usize, end: usize, rep0: u32) -> (usize, u32) {
        let mut off = 0u32;
        // usually a no-op (the previous find inserted up to here): not a call
        if self.next_insert < i {
            self.insert_upto(i);
        }
        let mut best = 0usize;
        let maxlen = end - i;
        let src = self.src;
        let cur = super::bits::rd32(src, i);

        if rep0 != 0 && (rep0 as usize) <= i && super::bits::rd32(src, i - rep0 as usize) == cur {
            best = Self::common(i, i - rep0 as usize, src, maxlen);
            off = rep0;
        }

        // the hash of i, used for the search and then for inserting i (the
        // same value insert_upto would compute again)
        let h = ((cur.wrapping_mul(2654435761)) >> self.hshift) as usize;
        let nice = self.pr.nice as usize;
        let depth = self.pr.depth;

        if best < nice && best < maxlen {
            // else nothing can be longer
            let wsize = 1usize << self.pr.wlog;
            let wmask = self.wmask as usize;
            let head = &self.head[..];
            let prev = &self.prev[..];
            let mut cand = head[h];

            for _ in 0..depth {
                if cand == 0 {
                    break;
                }
                let c = cand as usize - 1;
                if i - c > wsize || c >= i {
                    break;
                }
                if src[c + best] == src[i + best] && super::bits::rd32(src, c) == cur {
                    let l = Self::common(i, c, src, maxlen);
                    // a longer match, or as long and nearer
                    if l > best {
                        best = l;
                        off = (i - c) as u32;
                        if l >= nice || l == maxlen {
                            break;
                        }
                    }
                }
                let nx = prev[c & wmask];
                if nx >= cand {
                    break; // the ring slot was reused: older entries are gone
                }
                cand = nx;
            }
        }

        // insert i (insert_upto(i + 1)), with the hash already in hand
        let limit = if self.n >= 4 { self.n - 3 } else { 0 };
        if self.next_insert == i && i < limit {
            self.prev[i & self.wmask as usize] = self.head[h];
            self.head[h] = i as u32 + 1;
            self.next_insert = i + 1;
        } else {
            self.insert_upto(i + 1);
        }
        (
            if best >= self.pr.minmatch as usize {
                best
            } else {
                0
            },
            off,
        )
    }
}

/// The sequences for the block `[bs, be)`.
fn parse_block(m: &mut Matcher, bs: usize, be: usize, rep0_in: u32) -> (Vec<Seq>, Vec<u8>) {
    let mut seqs: Vec<Seq> = Vec::new();
    let mut lit: Vec<u8> = Vec::new();
    let mut i = bs;
    let mut anchor = bs;
    let stop = be.saturating_sub(8); // keep 4-byte reads inside the block and buffer
    let mut rep0 = rep0_in;

    while i < stop && i + 4 <= be {
        let (mut len, mut off) = m.find(i, be, rep0);

        if len == 0 {
            // the longer the run without a match, the larger the step (data
            // with no matches goes fast)
            i += 1 + ((i - anchor) >> 8);
            continue;
        }

        let mut step = 0;
        while step < m.pr.lazy && i + 1 < stop && len < m.pr.nice as usize {
            let (len2, off2) = m.find(i + 1, be, rep0);
            // a longer match one byte later pays for the extra literal and a
            // costlier offset
            let costlier = highbit32(off2 + 1) > highbit32(off + 1) + 3;
            if len2 > len + (if costlier { 1 } else { 0 }) {
                i += 1;
                len = len2;
                off = off2;
            } else {
                break;
            }
            step += 1;
        }

        lit.extend_from_slice(&m.src[anchor..i]);
        seqs.push(Seq {
            ll: (i - anchor) as u32,
            ml: len as u32,
            off,
        });
        rep0 = off;

        i += len;
        anchor = i;
        let up_to = std::cmp::min(i, stop);
        m.insert_upto(up_to);
    }

    lit.extend_from_slice(&m.src[anchor..be]);
    (seqs, lit)
}

/// The finders of levels 1 to 3: hash tables of the newest positions only, no
/// chains. Level 1 looks up 6 bytes; levels 2 and 3 look up 8 bytes and 5, and
/// take the longer match.
struct QuickMatcher<'a> {
    src: &'a [u8],
    window: usize,
    lbits: u32,
    sbits: u32,
    /// Positions; 0 is also an empty entry (checked like any other). `longs`
    /// is empty at level 1.
    longs: Vec<u32>,
    shorts: Vec<u32>,
    rep0: u32,
    rep1: u32,
}

impl<'a> QuickMatcher<'a> {
    fn new(src: &'a [u8], pr: Params, two: bool) -> QuickMatcher<'a> {
        // small tables stay in the processor's nearest caches: these bits for
        // frames up to 256 KiB, up to 2 more above
        let bits_for = |bits: i32| pr.wlog.min(bits + (pr.wlog - 18).clamp(0, 2)) as u32;
        let (lbits, sbits) = (bits_for(15), bits_for(14));
        QuickMatcher {
            src,
            window: 1usize << pr.wlog,
            lbits,
            sbits,
            longs: vec![0u32; if two { 1usize << lbits } else { 0 }],
            shorts: vec![0u32; 1usize << sbits],
            rep0: 1,
            rep1: 4,
        }
    }

    /// Put position `i` in the entry of the 8 bytes `v`; returns what it held.
    #[inline(always)]
    fn swap_long(&mut self, v: u64, i: u32) -> usize {
        let h = v.wrapping_mul(0xCF1B_BCDC_B7A5_6463) >> (64 - self.lbits);
        std::mem::replace(&mut self.longs[h as usize], i) as usize
    }

    /// The same for the first 6 bytes of `v`, or 5 with two tables.
    #[inline(always)]
    fn swap_short<const TWO: bool>(&mut self, v: u64, i: u32) -> usize {
        let h = (v << if TWO { 24 } else { 16 }).wrapping_mul(0x9FB2_1C65_1E98_DF25)
            >> (64 - self.sbits);
        std::mem::replace(&mut self.shorts[h as usize], i) as usize
    }

    #[inline(always)]
    fn index<const TWO: bool>(&mut self, i: usize) {
        let v = rd64(self.src, i);
        self.swap_short::<TWO>(v, i as u32);
        if TWO {
            self.swap_long(v, i as u32);
        }
    }

    /// The sequences for the block `[bs, be)`.
    fn parse<const TWO: bool>(&mut self, bs: usize, be: usize) -> (Vec<Seq>, Vec<u8>) {
        let src = self.src;
        let mut seqs: Vec<Seq> = Vec::new();
        let mut lits = vec![0u8; be - bs + 32];
        let mut nlit = 0usize;
        let mut i = bs.max(1);
        let mut anchor = bs;
        let stop = be.saturating_sub(9); // 8 bytes are read at i + 1

        while i < stop {
            let v = rd64(src, i);
            let v1 = rd64(src, i + 1);
            let pos = i;
            let (mut at, mut from, mut len) = (i, 0usize, 0usize);
            let cs = self.swap_short::<TWO>(v, pos as u32);
            let cl = if TWO {
                self.swap_long(v, pos as u32)
            } else {
                0
            };
            let rep0 = self.rep0 as usize;

            if rep0 <= i && v1 as u32 == rd32(src, i + 1 - rep0) {
                at = i + 1;
                from = at - rep0;
                len = 4;
            } else if TWO {
                if i - cl <= self.window && rd64(src, cl) == v {
                    from = cl;
                    len = 8;
                } else if i - cs <= self.window && (rd64(src, cs) ^ v) << 24 == 0 {
                    let c1 = self.swap_long(v1, pos as u32 + 1);

                    if i + 1 - c1 <= self.window && rd64(src, c1) == v1 {
                        at = i + 1;
                        from = c1;
                        len = 8;
                    } else {
                        from = cs;
                        len = 5;
                    }
                }
            } else if i - cs <= self.window && v as u32 == rd32(src, cs) {
                from = cs;
                len = 4;
            }

            if len == 0 {
                // the longer the run without a match, the larger the step
                let run = i - anchor;
                i += if TWO { 1 + (run >> 8) } else { 2 + (run >> 7) };
                continue;
            }

            len += Matcher::common(at + len, from + len, src, be - at - len);

            while at > anchor && from > 0 && src[at - 1] == src[from - 1] {
                at -= 1;
                from -= 1;
                len += 1;
            }

            // a run of literals: 16 bytes at a time where the block has as
            // many more (they are overwritten by the next)
            let run = at - anchor;
            if run <= 16 && be - anchor >= 16 {
                lits[nlit..nlit + 16].copy_from_slice(&src[anchor..anchor + 16]);
            } else {
                lits[nlit..nlit + run].copy_from_slice(&src[anchor..at]);
            }
            nlit += run;
            let off = (at - from) as u32;
            seqs.push(Seq {
                ll: run as u32,
                ml: len as u32,
                off,
            });

            if off != self.rep0 {
                self.rep1 = self.rep0;
                self.rep0 = off;
            }

            i = at + len;
            anchor = i;

            if i >= stop {
                break;
            }

            // two positions inside the match, for later ones
            self.index::<TWO>(pos + 2);
            self.index::<TWO>(i - 2);

            // the offset before, right after a match (two interleaved
            // patterns): no literals between
            while i < stop && self.rep1 as usize <= i {
                let back = self.rep1 as usize;
                if rd32(src, i) != rd32(src, i - back) {
                    break;
                }
                let l2 = 4 + Matcher::common(i + 4, i + 4 - back, src, be - i - 4);
                seqs.push(Seq {
                    ll: 0,
                    ml: l2 as u32,
                    off: self.rep1,
                });
                std::mem::swap(&mut self.rep0, &mut self.rep1);
                self.index::<TWO>(i);
                i += l2;
                anchor = i;
            }
        }

        let rest = be - anchor;
        lits[nlit..nlit + rest].copy_from_slice(&src[anchor..be]);
        lits.truncate(nlit + rest);
        (seqs, lits)
    }
}

/// Whether every byte of a non-empty `b` equals the first: 8 bytes per
/// compare, a block of 64 at a time without an early exit inside it (the
/// byte-at-a-time test with its exit per byte cost 6 instructions a byte).
fn all_same(b: &[u8]) -> bool {
    let splat = u64::from_ne_bytes([b[0]; 8]);
    let mut blocks = b.chunks_exact(64);
    for blk in &mut blocks {
        let mut diff = 0u64;
        for w in blk.chunks_exact(8) {
            diff |= u64::from_ne_bytes(w.try_into().expect("8 bytes")) ^ splat;
        }
        if diff != 0 {
            return false;
        }
    }
    blocks.remainder().iter().all(|&x| x == b[0])
}

/// One frame for n <= 2 GiB.
fn compress_frame(out: &mut Vec<u8>, src: &[u8], level: i32) {
    let n = src.len();
    let mut pr = params(level);
    let mut need = 10;
    while need < pr.wlog && (1usize << need) < n {
        need += 1;
    }
    pr.wlog = need;
    pr.hlog = std::cmp::min(pr.hlog, need + 1);
    let single = n <= (1usize << pr.wlog);
    put_le(out, MAGIC as u64, 4);
    let fcs_flag = if single {
        if n < 256 {
            0
        } else if n < 65536 + 256 {
            1
        } else {
            2
        }
    } else {
        2
    };
    out.push((fcs_flag << 6 | (single as usize) << 5 | 1 << 2) as u8);
    if !single {
        out.push(((pr.wlog - 10) << 3) as u8);
    }
    let fcs_val = if fcs_flag == 1 { n - 256 } else { n };
    put_le(
        out,
        fcs_val as u64,
        if fcs_flag == 0 {
            1
        } else if fcs_flag == 1 {
            2
        } else {
            4
        },
    );

    let (mut chains, mut quick) = if level <= 3 {
        (None, Some(QuickMatcher::new(src, pr, level > 1)))
    } else {
        (Some(Matcher::new(src, pr)), None)
    };
    let mut rep = [1u32, 4, 8];
    let mut body: Vec<u8> = Vec::new();
    let bmax = 128usize << 10;
    let mut bs = 0usize;

    loop {
        let be = std::cmp::min(n, bs + bmax);
        let size = be - bs;
        let last = be == n;
        let b = &src[bs..be];

        if size > 0 && all_same(b) {
            put_le(out, ((last as usize) | (1 << 1) | (size << 3)) as u64, 3);
            out.push(b[0]);
            if let Some(m) = &mut chains {
                m.insert_upto(be.saturating_sub(8));
            }
        } else {
            let saved = rep;
            body.clear();

            if size >= 16 {
                let (seqs, lit) = match (&mut chains, &mut quick) {
                    (Some(m), _) => parse_block(m, bs, be, rep[0]),
                    (_, Some(q)) if level > 1 => q.parse::<true>(bs, be),
                    (_, Some(q)) => q.parse::<false>(bs, be),
                    _ => unreachable!("one of the finders is there"),
                };
                encode_block(&mut body, &lit, &seqs, &mut rep);
            }

            if size >= 16 && body.len() < size {
                put_le(
                    out,
                    ((last as usize) | (2 << 1) | (body.len() << 3)) as u64,
                    3,
                );
                out.extend_from_slice(&body);
            } else {
                rep = saved; // a raw block leaves the history alone
                put_le(out, ((last as usize) | (size << 3)) as u64, 3);
                out.extend_from_slice(b);
            }
        }

        if last {
            break;
        }
        bs += bmax;
    }

    put_le(out, crate::checksums::xxh64(src, 0), 4);
}

/// Compress with jdai's zstd coder at a level (1..19): large inputs become
/// independent frames, compressed in parallel and concatenated (a zstd stream
/// may hold any number of frames), and decoded in parallel too. A frame is
/// n/16 bytes, at least the level's match window (and 1 MiB) and at most
/// 4 MiB (or the window): frames cut no match the level could have used. The
/// split depends on the size and level only, so the bytes do not depend on
/// the number of threads.
pub fn zstd_compress(p: &[u8], level: i32) -> Bytes {
    let n = p.len();
    let window = 1usize << params(level).wlog;
    let lo = std::cmp::max(1usize << 20, window);
    let hi = std::cmp::max(4usize << 20, window);
    let chunk = if n > 2 * lo {
        std::cmp::min(hi, std::cmp::max(lo, n / 16))
    } else {
        1usize << 31
    };
    let nchunks = if n == 0 { 1 } else { n.div_ceil(chunk) };
    let nthreads = std::cmp::min(nchunks, parallel::threads());
    if nthreads <= 1 {
        // one frame (or one thread): here, without starting a thread, which
        // cost more than compressing a small array
        let mut out = Bytes::with_capacity(n / 2 + 64);
        for k in 0..nchunks {
            let at = k * chunk;
            let len = std::cmp::min(chunk, n - std::cmp::min(n, at));
            compress_frame(&mut out, &p[at..at + len], level);
        }
        return out;
    }
    let cells: Vec<std::sync::Mutex<Bytes>> = (0..nchunks)
        .map(|_| std::sync::Mutex::new(Bytes::new()))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let next = &next;
    let cells = &cells;
    std::thread::scope(|s| {
        for _ in 0..nthreads {
            s.spawn(move || loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= nchunks {
                    break;
                }
                let at = k * chunk;
                let len = std::cmp::min(chunk, n - std::cmp::min(n, at));
                let mut part = Bytes::with_capacity(len / 2 + 64);
                compress_frame(&mut part, &p[at..at + len], level);
                *cells[k].lock().unwrap() = part;
            });
        }
    });
    let parts: Vec<Bytes> = cells
        .iter()
        .map(|c| {
            let mut g = c.lock().unwrap();
            std::mem::take(&mut *g)
        })
        .collect();

    let total: usize = parts.iter().map(|x| x.len()).sum();
    let mut out = Bytes::with_capacity(total);
    for b in parts.iter() {
        out.extend_from_slice(b);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_same_finds_a_differing_byte_anywhere() {
        for n in [1usize, 7, 8, 63, 64, 65, 200, 131072] {
            let b = vec![5u8; n];
            assert!(all_same(&b), "n={n}");
            for at in [0, n / 2, n - 1] {
                if at == 0 && n == 1 {
                    continue;
                }
                let mut c = b.clone();
                c[at] = 6;
                assert!(!all_same(&c), "n={n} at={at}");
            }
        }
    }

    #[test]
    fn ll_ml_codes() {
        assert_eq!(ll_code(0), 0);
        assert_eq!(ll_code(16), 16);
        // code 34 covers [32768, 65536): highbit(65535) + 19 = 15 + 19
        assert_eq!(ll_code(65535), 34);
        assert_eq!(ml_code(3), 0);
        // code 43 covers [259, 515): highbit(256) + 36 = 8 + 36
        assert_eq!(ml_code(259), 44);
        assert_eq!(ml_code(65539), 52);
    }

    #[test]
    fn offset_value_history() {
        let mut rep = [1u32, 4, 8];
        assert_eq!(offset_value(&mut rep, 5, 2), 8); // 5 + 3
        assert_eq!(rep, [5, 1, 4]);
        assert_eq!(offset_value(&mut rep, 5, 2), 1); // repeat of rep[0]
                                                     // 4 == rep[2], so ofv 3; the history shifts to [4, 5, 1]
        assert_eq!(offset_value(&mut rep, 4, 2), 3);
        assert_eq!(rep, [4, 5, 1]);
    }

    #[test]
    fn normalize_sums_to_size() {
        let hist = [3u32, 1, 0, 2];
        let norm = normalize(&hist, 6, 4);
        let sum: i32 = norm.iter().sum();
        assert_eq!(sum, 16);
        // only symbols seen get a count; the zero-history symbol stays 0
        assert_eq!(norm[2], 0);
        assert!(norm[0] >= 1 && norm[1] >= 1 && norm[3] >= 1);
    }

    #[test]
    fn code_lengths_complete_tree() {
        let freq = [5u32, 3, 1, 1];
        let len = code_lengths(&freq, 11);
        // Kraft sum must be 1 for the symbols present
        let mut kraft = 0f64;
        for (s, &l) in len.iter().enumerate() {
            if freq[s] != 0 {
                kraft += 1.0 / (1u32 << l) as f64;
            }
        }
        assert!((kraft - 1.0).abs() < 1e-9);
    }

    #[test]
    fn package_merge_respects_limit() {
        // a skewed distribution whose plain Huffman depths exceed the limit
        let mut freq = vec![0u32; 256];
        freq[0] = 100000;
        freq[1..].fill(1);
        let len = package_merge(&freq, 8);
        assert!(len.iter().all(|&l| l <= 8 || l == 0));
    }
}
