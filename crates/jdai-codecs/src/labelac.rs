// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! labelac and slabelac: lossless codecs for label arrays (segmentations,
//! parcellations, masks), ported from jdai's `src/labelac.cpp`.
//!
//! Every element is predicted from its left, up and front neighbours; their
//! labels pick a context with adaptive counts, and an interleaved rANS coder
//! codes the element with them. The elements are coded in wavefront planes
//! (equal x + y + z), each plane with the counts from the planes before it,
//! so a whole plane decodes at once. Integer arithmetic throughout: the
//! streams are bit-exact, and this port reads and writes the very bytes the
//! C++ does.
//!
//! The stream, version 1 (integers are LEB128 varints unless noted):
//!   1                       version
//!   es                      element size in bytes: 1, 2, 4 or 8
//!   nx, ny                  the fastest and second-fastest dimensions (1 when absent)
//!   count                   the number of elements
//!   K, value[0..K-1]        the distinct values, ascending, es bytes each (little-endian)
//!   (when K > 1 and count > 0)
//!   N                       the number of rANS lanes
//!   state[0..N-1]           every lane's final state, uint32 little-endian
//!   word[...]               the rest: uint16 little-endian words
//!
//! slabelac is version 2: labelac for sparse labels. Its 4 x 4 x 4 blocks of
//! one label are coded first, as a coarse label array; then only the elements
//! of the other blocks, in version 1's order. The stream adds, after the
//! value table, `b` (the blocks' edge is 2^b) and one rANS stream of the two
//! passes in turn.

use std::collections::HashMap;

use crate::{BadData, Result};

const KM: u64 = 1 << 16; // the scale of every quantized table
const KLOW: u64 = 1 << 16; // rANS states live in [KLOW, 2^32)
const KINC: u64 = 128; // added to a coded symbol's count
const KVOTE: u64 = 128; // a new context's start for each neighbour's label
const KLIMIT: u64 = 65535; // a context is halved while its total is above this
const MAX_SYMBOLS: u64 = 65536; // the distinct values the codec takes
const LANES: usize = 256; // the encoder's most lanes (at least 1)
const LANE_BITS: u32 = 13; // labelac's encoder: a lane per 2^13 positions
const SPARSE_LANE_BITS: u32 = 11; // slabelac's: a lane per 2^11
const BLOCK_BITS: u32 = 2; // slabelac's blocks: 4 x 4 x 4
const DENSE_SYMBOLS: u32 = 256; // larger alphabets keep a context's counts sparse
/// slabelac's coarse pass codes K + 1 symbols (the labels and "mixed"), each
/// with a frequency of at least 1 out of KM: K = 65536 does not fit, and the
/// table the C++ makes from it (its unsigned arithmetic wrapping) decodes to
/// zeros. So slabelac takes at most 65535 labels; labelac takes 65536.
const SPARSE_MAX_SYMBOLS: u64 = MAX_SYMBOLS - 1;

/// Appends `v` as an LEB128 varint.
fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v | 0x80) as u8);
        v >>= 7;
    }

    out.push(v as u8);
}

/// Reads an LEB128 varint at `at`, advancing it; the C++ `get_varint`.
fn get_varint(p: &[u8], at: &mut usize) -> Result<u64> {
    let mut v: u64 = 0;

    for shift in (0..64).step_by(7) {
        if *at >= p.len() {
            return Err(BadData("labelac: the header ends early".into()));
        }

        let b = p[*at];
        *at += 1;
        v |= u64::from(b & 0x7F) << shift;

        if b & 0x80 == 0 {
            return Ok(v);
        }
    }

    Err(BadData("labelac: a malformed number in the header".into()))
}

/// Calls `f` for every element of plane `t` (the elements with x + y + z = t)
/// of an nx x ny x nz array, in increasing i, as the C++ `each_in_plane`.
/// The callback returns a `Result`; the walk stops at the first error.
fn each_in_plane<F>(t: i64, nx: i64, ny: i64, nz: i64, mut f: F) -> Result<()>
where
    F: FnMut(u64, i64, i64, i64) -> Result<()>,
{
    let z_lo = std::cmp::max(0, t - (nx - 1) - (ny - 1));
    let z_hi = std::cmp::min(nz - 1, t);

    for z in z_lo..=z_hi {
        let y_lo = std::cmp::max(0, t - z - (nx - 1));
        let y_hi = std::cmp::min(ny - 1, t - z);

        for y in y_lo..=y_hi {
            let x = t - z - y;
            f(((z * ny + y) * nx + x) as u64, x, y, z)?;
        }
    }

    Ok(())
}

/// A context's counts for a large alphabet, and its quantized table: the C++
/// `Row`. A count of 1 stays 1 when halved, and many distinct labels make
/// about as many contexts, each meeting only a few symbols: so only the counts
/// other than 1 are kept (k per context would grow as the square of the
/// labels: 16384 labels took 8 GB, 65536 would need 64 GB). Its table holds
/// those symbols (and the one given the rounding rest), with their
/// frequencies and their starts' excess over `d` per symbol before them;
/// every other symbol has frequency `d`. The same numbers as a full table, by
/// the same integer arithmetic, so the streams are unchanged.
#[derive(Default)]
struct Row {
    sym: Vec<u32>,  // the symbols counted, ascending
    cnt: Vec<u64>,  // their counts
    tsym: Vec<u32>, // the table's symbols
    tfr: Vec<u32>,  // and frequencies
    texc: Vec<u64>, // their starts minus d per symbol before them
    d: u32,         // every other symbol's frequency
}

impl Row {
    /// Symbol s's count, 1 when not counted yet, raised by inc.
    fn add(&mut self, s: u32, inc: u64) {
        match self.sym.binary_search(&s) {
            Ok(i) => self.cnt[i] += inc,
            Err(i) => {
                self.sym.insert(i, s);
                self.cnt.insert(i, 1 + inc);
            }
        }
    }

    /// The table of k symbols for total tot; returns the symbol given the
    /// rounding rest. The arithmetic wraps and truncates as the C++'s
    /// unsigned arithmetic does: slabelac's coarse pass of 65536 labels has
    /// k = 65537 > KM, so KM - k wraps there, and the stream is what the C++
    /// writes from it.
    fn table(&mut self, k: u32, tot: u64) -> u32 {
        let mut mx: u64 = 1;
        let mut b: u32 = 0;

        for (i, &c) in self.cnt.iter().enumerate() {
            // the first of the largest counts (0 when all are 1)
            if c > mx {
                mx = c;
                b = self.sym[i];
            }
        }

        let scale = KM.wrapping_sub(u64::from(k));
        let dd = 1 + scale / tot;
        let mut sum = (u64::from(k) - self.sym.len() as u64).wrapping_mul(dd);
        self.d = dd as u32;
        self.tsym.clear();
        self.tfr.clear();

        if mx == 1 && self.sym.first() != Some(&0) {
            // symbol 0, uncounted, takes the rest: an entry of its own
            self.tsym.push(0);
            self.tfr.push(self.d);
        }

        for (i, &s) in self.sym.iter().enumerate() {
            let fr = (1 + self.cnt[i].wrapping_mul(scale) / tot) as u32;
            self.tsym.push(s);
            self.tfr.push(fr);
            sum = sum.wrapping_add(u64::from(fr));
        }

        self.texc.resize(self.tsym.len(), 0);
        let mut exc: u64 = 0;

        for i in 0..self.tsym.len() {
            if self.tsym[i] == b {
                self.tfr[i] = self.tfr[i].wrapping_add(KM.wrapping_sub(sum) as u32);
            }

            self.texc[i] = exc;
            exc = exc.wrapping_add(u64::from(self.tfr[i].wrapping_sub(self.d)));
        }

        b
    }

    /// Symbol s's frequency and start.
    fn fs(&self, s: u32) -> (u32, u32) {
        let i = self.tsym.partition_point(|&t| t < s);
        let exc = if i < self.tsym.len() {
            self.texc[i]
        } else {
            match (self.texc.last(), self.tfr.last()) {
                (Some(&e), Some(&f)) => {
                    e.wrapping_add(u64::from(f)).wrapping_sub(u64::from(self.d))
                }
                _ => 0,
            }
        };
        let st = (u64::from(s) * u64::from(self.d)).wrapping_add(exc) as u32;
        let f = if i < self.tsym.len() && self.tsym[i] == s {
            self.tfr[i]
        } else {
            self.d
        };
        (f, st)
    }

    /// The symbol whose [start, start + f) holds slot (of k symbols).
    fn find(&self, k: u32, slot: u32) -> u32 {
        let d = u64::from(self.d);
        let slot = u64::from(slot);
        // the table entries starting at or before slot
        let mut lo_i = 0usize;
        let mut hi = self.tsym.len();

        while lo_i < hi {
            let mid = (lo_i + hi) / 2;

            if (u64::from(self.tsym[mid]) * d).wrapping_add(self.texc[mid]) <= slot {
                lo_i = mid + 1;
            } else {
                hi = mid;
            }
        }

        let mut b: u64 = 0;
        let mut base: u64 = 0;

        if lo_i > 0 {
            let j = lo_i - 1;
            let s0 = (u64::from(self.tsym[j]) * d).wrapping_add(self.texc[j]);
            let end = s0.wrapping_add(u64::from(self.tfr[j]));

            if slot < end {
                return self.tsym[j];
            }

            b = u64::from(self.tsym[j]) + 1;
            base = end;
        }

        if d == 0 {
            return k - 1; // (only a wrapped table; the C++ divides by zero here)
        }

        b = b.wrapping_add(slot.wrapping_sub(base) / d);
        if b < u64::from(k) {
            b as u32
        } else {
            k - 1
        }
    }
}

/// The adaptive counts of the contexts met so far, and their quantized
/// tables: the C++ `Model`.
struct Model {
    k: u32,
    large: bool,      // k > DENSE_SYMBOLS: sparse counts in rows
    rows: Vec<Row>,   // (large) each context's sparse counts, else counts/freq/start:
    counts: Vec<u64>, // k counts per context, in order of first use
    total: Vec<u64>,  // each context's total count
    freq: Vec<u32>,   // k quantized frequencies and starts per context
    start: Vec<u32>,
    big: Vec<u32>,             // each context's most frequent symbol (in its table)
    dirty: Vec<u8>,            // whether a context's counts changed since its table was made
    mark: Vec<u64>,            // the plane (+1) that last touched each context
    dense: Option<Vec<u32>>,   // context id -> its index + 1, 0 when not met yet
    sparse: HashMap<u64, u32>, // (large alphabets)
    touched: Vec<u32>,         // the contexts the current plane touched, once each
}

impl Model {
    fn new(symbols: u32) -> Self {
        let k = symbols;
        let ids = u64::from(k) * u64::from(k) * u64::from(k);
        Self {
            k,
            large: k > DENSE_SYMBOLS,
            rows: Vec::new(),
            counts: Vec::new(),
            total: Vec::new(),
            freq: Vec::new(),
            start: Vec::new(),
            big: Vec::new(),
            dirty: Vec::new(),
            mark: Vec::new(),
            dense: (ids <= 1 << 22).then(|| vec![0u32; ids as usize]),
            sparse: HashMap::new(),
            touched: Vec::new(),
        }
    }

    /// The context of the labels (l, u, f), met or new.
    fn context(&mut self, l: u32, u: u32, f: u32) -> u32 {
        let kk = u64::from(self.k);
        let id = (u64::from(l) * kk + u64::from(u)) * kk + u64::from(f);

        if let Some(dense) = self.dense.as_mut() {
            let slot = dense[id as usize];

            if slot != 0 {
                return slot - 1;
            }
        } else if let Some(&c) = self.sparse.get(&id) {
            return c;
        }

        let c = self.total.len() as u32;
        let k = self.k as usize;

        if self.large {
            let mut row = Row::default();
            row.add(l, KVOTE);
            row.add(u, KVOTE);
            row.add(f, KVOTE);
            self.rows.push(row);
        } else {
            // a new context starts at 1 for every symbol (the C++ resize fills 1)
            self.counts.resize(self.counts.len() + k, 1);
            let row = &mut self.counts[c as usize * k..][..k];
            row[l as usize] += KVOTE;
            row[u as usize] += KVOTE;
            row[f as usize] += KVOTE;
            self.freq.resize(self.freq.len() + k, 0);
            self.start.resize(self.start.len() + k, 0);
        }

        self.total.push(k as u64 + 3 * KVOTE);
        self.big.push(0);
        self.dirty.push(1);
        self.mark.push(0);

        if let Some(dense) = self.dense.as_mut() {
            dense[id as usize] = c + 1;
        } else {
            self.sparse.insert(id, c);
        }

        c
    }

    /// Context `c`'s quantized table, made again only when its counts changed.
    fn table(&mut self, c: u32) {
        if self.dirty[c as usize] == 0 {
            return;
        }

        self.dirty[c as usize] = 0;

        if self.large {
            self.big[c as usize] = self.rows[c as usize].table(self.k, self.total[c as usize]);
            return;
        }

        let k = self.k as usize;
        let row = &self.counts[c as usize * k..][..k];
        let tot = self.total[c as usize];
        let mut b = 0u32;

        for s in 1..self.k {
            if row[s as usize] > row[b as usize] {
                b = s;
            }
        }

        let mut sum: u64 = 0;

        for s in 0..self.k {
            let fr = 1 + row[s as usize].saturating_mul(KM - u64::from(self.k)) / tot;
            self.freq[c as usize * k + s as usize] = fr as u32;
            sum += fr;
        }

        self.freq[c as usize * k + b as usize] += (KM - sum) as u32;
        let mut acc: u32 = 0;

        for s in 0..self.k {
            self.start[c as usize * k + s as usize] = acc;
            acc += self.freq[c as usize * k + s as usize];
        }

        self.big[c as usize] = b; // (the largest count also has the largest frequency)
    }

    /// Symbol s's frequency and start in context c's table.
    fn fs(&self, c: u32, s: u32) -> (u32, u32) {
        if self.large {
            self.rows[c as usize].fs(s)
        } else {
            let i = c as usize * self.k as usize + s as usize;
            (self.freq[i], self.start[i])
        }
    }

    fn add(&mut self, c: u32, s: u32, plane: u64) {
        let k = self.k as usize;

        if self.large {
            self.rows[c as usize].add(s, KINC);
        } else {
            self.counts[c as usize * k + s as usize] += KINC;
        }

        self.total[c as usize] += KINC;

        if self.mark[c as usize] != plane {
            self.mark[c as usize] = plane;
            self.touched.push(c);
        }
    }

    /// After a plane: halve every touched context while its total is above
    /// KLIMIT, and until every count is 1 (with k = 65536 symbols the total
    /// never gets below the limit: the old loop never ended).
    fn settle(&mut self) {
        let k = self.k as usize;
        let kk = u64::from(self.k);

        for &c in &self.touched {
            self.dirty[c as usize] = 1;

            if self.large {
                let r = &mut self.rows[c as usize];

                while self.total[c as usize] > KLIMIT && self.total[c as usize] != kk {
                    let mut tot = kk - r.sym.len() as u64;

                    for v in r.cnt.iter_mut() {
                        *v = (*v + 1) >> 1;
                        tot += *v;
                    }

                    self.total[c as usize] = tot;
                }

                continue;
            }

            let row = &mut self.counts[c as usize * k..][..k];

            while self.total[c as usize] > KLIMIT && self.total[c as usize] != kk {
                let mut tot: u64 = 0;

                for v in row.iter_mut() {
                    *v = (*v + 1) >> 1;
                    tot += *v;
                }

                self.total[c as usize] = tot;
            }
        }

        self.touched.clear();
    }
}

/// The array's shape for the walk: nx, ny and nz = count / (nx ny), as signed
/// numbers; the C++ `Shape`.
#[derive(Clone, Copy)]
struct Shape {
    nx: i64,
    ny: i64,
    nz: i64,
    planes: i64,
    layer: u64, // nx ny: the step to the front neighbour
}

impl Shape {
    fn new(x: u64, y: u64, count: u64) -> Self {
        let nx = x as i64;
        let ny = y as i64;
        let nz = (count / (x * y)) as i64;
        Self {
            nx,
            ny,
            nz,
            planes: nx + ny + nz - 2,
            layer: x * y,
        }
    }
}

/// Reads an element's value at `p` (es bytes, little-endian, unsigned).
fn value_at(p: &[u8], es: usize) -> u64 {
    let mut v: u64 = 0;

    for (b, &x) in p.iter().enumerate().take(es) {
        v |= u64::from(x) << (8 * b);
    }

    v
}

/// Writes `v` as es little-endian bytes at the start of `o`.
fn put_value(o: &mut [u8], v: u64, es: usize) {
    for (b, x) in o.iter_mut().enumerate().take(es) {
        *x = (v >> (8 * b)) as u8;
    }
}

/// What `symbols` returns: the header bytes, the symbols' indices, the
/// number of values, and the shape fixed up as the stream records it.
type Symbols = (Vec<u8>, Vec<u32>, u32, u64, u64);

/// The header both versions share: version, es, nx, ny, count, K and the
/// values; the symbols of the `p` bytes (the values' indices), with the shape
/// fixed up as the stream records it. The C++ `symbols`.
fn symbols(p: &[u8], es: usize, nx_in: u64, ny_in: u64, version: u8) -> Result<Symbols> {
    let name = if version == 1 { "labelac" } else { "slabelac" };

    if es != 1 && es != 2 && es != 4 && es != 8 {
        return Err(BadData(format!(
            "{name}: elements must be 1, 2, 4 or 8 bytes"
        )));
    }

    if !p.len().is_multiple_of(es) {
        return Err(BadData(format!(
            "{name}: the data is not a whole number of elements"
        )));
    }

    let count = p.len() / es;
    let mut nx = std::cmp::max(nx_in, 1);
    let mut ny = std::cmp::max(ny_in, 1);

    if count != 0 && !(count as u64).is_multiple_of(nx * ny) {
        nx = count as u64; // (a shape that does not fit: coded as one row)
        ny = 1;
    }

    // the distinct values, ascending: the symbols
    let mut values: Vec<u64> = Vec::new();
    let mut sym = vec![0u32; count];

    if es <= 2 {
        let mut index = vec![0xFFFF_FFFFu32; if es == 1 { 256 } else { 65536 }];

        for k in 0..count {
            index[value_at(&p[k * es..], es) as usize] = 0;
        }

        for (v, slot) in index.iter_mut().enumerate() {
            if *slot == 0 {
                *slot = values.len() as u32;
                values.push(v as u64);
            }
        }

        for k in 0..count {
            sym[k] = index[value_at(&p[k * es..], es) as usize];
        }
    } else {
        for k in 0..count {
            values.push(value_at(&p[k * es..], es));
        }

        values.sort_unstable();
        values.dedup();

        if values.len() as u64 > MAX_SYMBOLS {
            return Err(BadData(format!(
                "{name}: more than 65536 distinct values (not a label array)"
            )));
        }

        let at: HashMap<u64, u32> = values
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as u32))
            .collect();

        for k in 0..count {
            let v = value_at(&p[k * es..], es);
            // every value came from the data, so it is in the table
            sym[k] = *at.get(&v).unwrap_or(&0);
        }
    }

    let mut out = Vec::new();
    out.push(version);
    put_varint(&mut out, es as u64);
    put_varint(&mut out, nx);
    put_varint(&mut out, ny);
    put_varint(&mut out, count as u64);
    put_varint(&mut out, values.len() as u64);

    for &v in &values {
        let mut b = [0u8; 8];
        put_value(&mut b, v, es);
        out.extend_from_slice(&b[..es]);
    }

    Ok((out, sym, values.len() as u32, nx, ny))
}

/// The model's pass over an nx x ny x nz array of K symbols: the frequency
/// and start of every element that `skip` keeps, plane by plane, appended to
/// `fq` and `st`. The C++ `model_pass`.
fn model_pass<F>(
    sym: &[u32],
    g: Shape,
    k: u32,
    skip: &F,
    fq: &mut Vec<u32>,
    st: &mut Vec<u32>,
) -> Result<()>
where
    F: Fn(u64, i64, i64, i64) -> bool,
{
    let mut m = Model::new(k);
    let layer = g.layer as usize;
    let nx = g.nx as usize;

    for t in 0..g.planes {
        // the plane's contexts and symbols, in coding order; the counts are
        // updated only after the whole plane (the C++ codes a plane with the
        // counts as they were before it)
        let mut got: Vec<(u32, u32)> = Vec::new();
        each_in_plane(t, g.nx, g.ny, g.nz, |i, x, y, z| {
            if skip(i, x, y, z) {
                return Ok(());
            }

            let e = i as usize;
            let c = m.context(
                if x != 0 { sym[e - 1] } else { 0 },
                if y != 0 { sym[e - nx] } else { 0 },
                if z != 0 { sym[e - layer] } else { 0 },
            );
            m.table(c);
            let s = sym[e];
            let (f, b) = m.fs(c, s);
            fq.push(f);
            st.push(b);
            got.push((c, s));
            Ok(())
        })?;

        let plane = t as u64 + 1;

        for &(c, s) in &got {
            m.add(c, s, plane);
        }

        m.settle();
    }

    Ok(())
}

/// Interleaved rANS of the positions' frequencies and starts, appended to
/// `out`: N, the lanes' states, the words. The C++ `rans_write`.
fn rans_write(fq: &[u32], st: &[u32], out: &mut Vec<u8>, lanebits: u32) {
    let count = fq.len();
    let n = (((count as u64) >> lanebits) as usize).clamp(1, LANES);
    let mut state = vec![KLOW; n];
    let mut words: Vec<u16> = Vec::with_capacity(count / 8);
    let mut lane = if count != 0 { (count - 1) % n } else { 0 };

    for q in (0..count).rev() {
        let f = u64::from(fq[q]);
        let x = &mut state[lane];
        lane = if lane != 0 { lane - 1 } else { n - 1 };

        if *x >= f << 16 {
            words.push((*x & 0xFFFF) as u16);
            *x >>= 16;
        }

        *x = (*x / f) * KM + *x % f + u64::from(st[q]);
    }

    put_varint(out, n as u64);

    for &s in &state {
        out.extend_from_slice(&(s as u32).to_le_bytes());
    }

    for &w in words.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

/// A parsed header: the shape, the values, and where the coded part starts.
struct Header {
    es: u64,
    nx: u64,
    ny: u64,
    count: u64,
    k: u64,
    values: Vec<u64>,
    at: usize,
}

/// Reads the shared header; the C++ `read_header`.
fn read_header(p: &[u8], limit: usize, version: u8) -> Result<Header> {
    let name = if version == 1 { "labelac" } else { "slabelac" };

    if p.is_empty() || p[0] != version {
        return Err(BadData(format!("{name}: not a version-{version} stream")));
    }

    let mut at = 1;
    let es = get_varint(p, &mut at)?;
    let nx = get_varint(p, &mut at)?;
    let ny = get_varint(p, &mut at)?;
    let count = get_varint(p, &mut at)?;
    let k = get_varint(p, &mut at)?;

    if (es != 1 && es != 2 && es != 4 && es != 8)
        || nx == 0
        || ny == 0
        || nx > 1 << 40
        || ny > 1 << 40
        || (count != 0 && !count.is_multiple_of(nx * ny))
        || k > MAX_SYMBOLS
        || (count != 0 && k == 0)
        || count > (1 << 56) / es
        || (limit != 0 && count * es > limit as u64)
    {
        return Err(BadData(format!("{name}: a malformed header")));
    }

    if p.len() - at < k as usize * es as usize {
        return Err(BadData(format!("{name}: the value table ends early")));
    }

    let es_us = es as usize;
    let mut values = Vec::with_capacity(k as usize);

    for _ in 0..k {
        let mut v: u64 = 0;

        for b in 0..es_us {
            v |= u64::from(p[at]) << (8 * b);
            at += 1;
        }

        values.push(v);
    }

    Ok(Header {
        es,
        nx,
        ny,
        count,
        k,
        values,
        at,
    })
}

/// The rANS lanes being read: N states and the position in the words. The C++
/// `Reader`.
struct Reader {
    p: Vec<u8>,
    n: usize,
    at: usize,
    state: Vec<u64>,
    lane: usize,
    name: &'static str,
}

impl Reader {
    fn new(data: &[u8], from: usize, most: u64, codec: &'static str) -> Result<Self> {
        let mut at = from;
        let n = get_varint(data, &mut at)?;

        if n == 0 || n > most || (data.len() - at) / 4 < n as usize {
            return Err(BadData(format!("{codec}: a malformed lane count")));
        }

        let mut state = Vec::with_capacity(n as usize);

        for _ in 0..n {
            let mut v: u64 = 0;

            for b in 0..4 {
                v |= u64::from(data[at]) << (8 * b);
                at += 1;
            }

            state.push(v);
        }

        Ok(Self {
            p: data.to_vec(),
            n: data.len(),
            at,
            state,
            lane: 0,
            name: codec,
        })
    }
}

/// The decoder's pass: the symbols of the elements that `skip` keeps, into
/// `sym`. The C++ `decode_pass`.
fn decode_pass<F>(sym: &mut [u32], g: Shape, k: u32, skip: &F, r: &mut Reader) -> Result<()>
where
    F: Fn(u64, i64, i64, i64) -> bool,
{
    let mut m = Model::new(k);
    let layer = g.layer as usize;
    let nx = g.nx as usize;
    let nlanes = r.state.len();
    let kk = k as usize;

    for t in 0..g.planes {
        let plane = t as u64 + 1;
        // the plane's contexts and elements, in coding order
        let mut got: Vec<(u32, usize)> = Vec::new();
        each_in_plane(t, g.nx, g.ny, g.nz, |i, x, y, z| {
            if skip(i, x, y, z) {
                return Ok(());
            }

            let e = i as usize;
            let c = m.context(
                if x != 0 { sym[e - 1] } else { 0 },
                if y != 0 { sym[e - nx] } else { 0 },
                if z != 0 { sym[e - layer] } else { 0 },
            );
            m.table(c);
            let xs = &mut r.state[r.lane];
            r.lane = if r.lane + 1 == nlanes { 0 } else { r.lane + 1 };
            let slot = (*xs & 0xFFFF) as u32;
            let mut s = m.big[c as usize]; // nearly always the one inside a region
            let (fs, ss);

            if m.large {
                let row = &m.rows[c as usize];
                let (mut f0, mut s0) = row.fs(s);

                if slot < s0 || slot - s0 >= f0 {
                    s = row.find(k, slot);
                    (f0, s0) = row.fs(s);
                }

                (fs, ss) = (f0, s0);
            } else {
                let sr = &m.start[c as usize * kk..][..kk];
                let fr = &m.freq[c as usize * kk..][..kk];

                if slot < sr[s as usize] || slot - sr[s as usize] >= fr[s as usize] {
                    s = 0;

                    while s + 1 < k && sr[(s + 1) as usize] <= slot {
                        s += 1;
                    }
                }

                (fs, ss) = (fr[s as usize], sr[s as usize]);
            }

            *xs = u64::from(fs) * (*xs >> 16) + u64::from(slot) - u64::from(ss);

            if *xs < KLOW {
                if r.at + 2 > r.n {
                    return Err(BadData(format!("{}: the data ends early", r.name)));
                }

                let w = u64::from(r.p[r.at]) | (u64::from(r.p[r.at + 1]) << 8);
                r.at += 2;
                *xs = (*xs << 16) | w;
            }

            sym[e] = s;
            got.push((c, e));
            Ok(())
        })?;

        for &(c, e) in &got {
            m.add(c, sym[e], plane);
        }

        m.settle();
    }

    Ok(())
}

/// The output bytes: each symbol's value (all of them values[0] when `sym` is
/// None). The C++ `values_of`.
fn values_of(sym: Option<&[u32]>, h: &Header) -> Result<Vec<u8>> {
    let es = h.es as usize;
    let count = h.count as usize;
    let mut out = vec![0u8; count * es];

    let sym = match sym {
        None => {
            put_value(&mut out, h.values[0], es);

            for w in (es..out.len()).step_by(es) {
                let take = std::cmp::min(w, out.len() - w);
                let (left, right) = out.split_at_mut(w);
                right[..take].copy_from_slice(&left[..take]);
            }

            return Ok(out);
        }
        Some(s) => s,
    };

    for (i, &s) in sym.iter().enumerate().take(count) {
        put_value(&mut out[i * es..(i + 1) * es], h.values[s as usize], es);
    }

    Ok(out)
}

/// slabelac's blocks: edge 2^b, and the grid of blocks over the array. The
/// C++ `Blocks`.
struct Blocks {
    b: u32,
    grid: Shape,
}

impl Blocks {
    fn new(bits: u32, g: Shape) -> Self {
        let nbx = ((g.nx - 1) >> bits) as u64 + 1;
        let nby = ((g.ny - 1) >> bits) as u64 + 1;
        let nbz = ((g.nz - 1) >> bits) as u64 + 1;
        Self {
            b: bits,
            // the grid is an array in its own right: Shape derives nz = nbz
            grid: Shape::new(nbx, nby, nbx * nby * nbz),
        }
    }
}

/// Calls `f` for every element of block (bx, by, bz). The C++ `each_in_block`.
fn each_in_block<F>(g: Shape, b: u32, bx: i64, by: i64, bz: i64, mut f: F)
where
    F: FnMut(u64),
{
    let x1 = std::cmp::min(g.nx, (bx + 1) << b);
    let y1 = std::cmp::min(g.ny, (by + 1) << b);
    let z1 = std::cmp::min(g.nz, (bz + 1) << b);

    for z in (bz << b)..z1 {
        for y in (by << b)..y1 {
            let row = ((z * g.ny + y) * g.nx) as u64;

            for x in (bx << b)..x1 {
                f(row + x as u64);
            }
        }
    }
}

/// Compresses a label array with labelac: `es` is the element size in bytes
/// (1, 2, 4 or 8), `nx` and `ny` the fastest and second-fastest dimensions
/// (1 for a row of bytes).
///
/// # Errors
///
/// [`BadData`] when the elements are not a whole number, the element size is
/// not one of 1, 2, 4 or 8, or there are more than 65536 distinct values.
pub fn labelac_compress(p: &[u8], es: usize, nx: u64, ny: u64) -> Result<Vec<u8>> {
    let (mut out, sym, k, nx, ny) = symbols(p, es, nx, ny, 1)?;

    if k <= 1 || sym.is_empty() {
        return Ok(out);
    }

    let mut fq = Vec::with_capacity(sym.len());
    let mut st = Vec::with_capacity(sym.len());
    model_pass(
        &sym,
        Shape::new(nx, ny, sym.len() as u64),
        k,
        &|_, _, _, _| false,
        &mut fq,
        &mut st,
    )?;
    rans_write(&fq, &st, &mut out, LANE_BITS);
    Ok(out)
}

/// Decompresses a labelac stream (version 1, and version 2 too: slabelac's
/// streams decode through here); `limit` caps the output size (0: no cap).
///
/// # Errors
///
/// [`BadData`] for a malformed, truncated or damaged stream.
pub fn labelac_decompress(p: &[u8], limit: usize) -> Result<Vec<u8>> {
    if !p.is_empty() && p[0] == 2 {
        return slabelac_decompress(p, limit);
    }

    let h = read_header(p, limit, 1)?;

    if h.count == 0 {
        return Ok(Vec::new());
    }

    if h.k == 1 {
        return values_of(None, &h);
    }

    let mut r = Reader::new(p, h.at, h.count, "labelac")?;
    let mut sym = vec![0u32; h.count as usize];
    decode_pass(
        &mut sym,
        Shape::new(h.nx, h.ny, h.count),
        h.k as u32,
        &|_, _, _, _| false,
        &mut r,
    )?;
    values_of(Some(&sym), &h)
}

/// Compresses a label array with slabelac (labelac for sparse labels); the
/// arguments are labelac's.
///
/// # Errors
///
/// As [`labelac_compress`].
pub fn slabelac_compress(p: &[u8], es: usize, nx: u64, ny: u64) -> Result<Vec<u8>> {
    let (mut out, sym, k, nx, ny) = symbols(p, es, nx, ny, 2)?;

    if k <= 1 || sym.is_empty() {
        return Ok(out);
    }

    if u64::from(k) > SPARSE_MAX_SYMBOLS {
        return Err(BadData(
            "slabelac: 65536 distinct values do not fit its coarse pass (at most 65535; labelac takes 65536)".into(),
        ));
    }

    let g = Shape::new(nx, ny, sym.len() as u64);
    let b = BLOCK_BITS;
    let bl = Blocks::new(b, g);
    // every block's symbol: its elements' one symbol, or K when they differ
    let blocks = (bl.grid.nx as usize) * (bl.grid.ny as usize) * (bl.grid.nz as usize);
    let mut block = vec![0u32; blocks];

    for bz in 0..bl.grid.nz {
        for by in 0..bl.grid.ny {
            for bx in 0..bl.grid.nx {
                let q = ((bz * bl.grid.ny + by) * bl.grid.nx + bx) as usize;
                let mut s: u32 = 0xFFFF_FFFF;
                each_in_block(g, b, bx, by, bz, |i| {
                    s = if s == 0xFFFF_FFFF {
                        sym[i as usize]
                    } else if s == sym[i as usize] {
                        s
                    } else {
                        k
                    }
                });
                block[q] = s;
            }
        }
    }

    let mut fq = Vec::new();
    let mut st = Vec::new();
    model_pass(
        &block,
        bl.grid,
        k + 1,
        &|_, _, _, _| false,
        &mut fq,
        &mut st,
    )?;
    model_pass(
        &sym,
        g,
        k,
        &|_, x, y, z| {
            block[(((z >> b) * bl.grid.ny + (y >> b)) * bl.grid.nx + (x >> b)) as usize] != k
        },
        &mut fq,
        &mut st,
    )?;
    put_varint(&mut out, u64::from(b));
    rans_write(&fq, &st, &mut out, SPARSE_LANE_BITS);
    Ok(out)
}

/// Decompresses an slabelac stream (version 2).
///
/// # Errors
///
/// [`BadData`] for a malformed, truncated or damaged stream.
pub fn slabelac_decompress(p: &[u8], limit: usize) -> Result<Vec<u8>> {
    let h = read_header(p, limit, 2)?;

    if h.count == 0 {
        return Ok(Vec::new());
    }

    if h.k == 1 {
        return values_of(None, &h);
    }

    if h.k > SPARSE_MAX_SYMBOLS {
        // what C++ jdai 0.2.1 writes for 65536 labels cannot be decoded: an
        // error, not an array of zeros
        return Err(BadData(
            "slabelac: a stream of 65536 distinct values (its coarse pass cannot be decoded)"
                .into(),
        ));
    }

    let mut at = h.at;
    let b = get_varint(p, &mut at)?;

    if b > 6 {
        return Err(BadData("slabelac: a malformed block size".into()));
    }

    let k = h.k as u32;
    let g = Shape::new(h.nx, h.ny, h.count);
    let bl = Blocks::new(b as u32, g);
    let blocks = (bl.grid.nx as u64) * (bl.grid.ny as u64) * (bl.grid.nz as u64);
    let mut r = Reader::new(p, at, h.count + blocks, "slabelac")?;
    let mut block = vec![0u32; blocks as usize];
    decode_pass(&mut block, bl.grid, k + 1, &|_, _, _, _| false, &mut r)?;
    let mut sym = vec![0u32; h.count as usize];

    for bz in 0..bl.grid.nz {
        for by in 0..bl.grid.ny {
            for bx in 0..bl.grid.nx {
                let s = block[((bz * bl.grid.ny + by) * bl.grid.nx + bx) as usize];

                if s != k {
                    each_in_block(g, bl.b, bx, by, bz, |i| {
                        sym[i as usize] = s;
                    });
                }
            }
        }
    }

    let bb = bl.b;
    let gny = bl.grid.ny;
    let gnx = bl.grid.nx;
    decode_pass(
        &mut sym,
        g,
        k,
        &|_, x, y, z| block[(((z >> bb) * gny + (y >> bb)) * gnx + (x >> bb)) as usize] != k,
        &mut r,
    )?;
    values_of(Some(&sym), &h)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small 3-D label array: two blocks of one label and a boundary.
    fn labels() -> (Vec<u8>, usize, u64, u64) {
        // nx = 8, ny = 4, nz = 4: the left half label 1, the right half 2
        let (nx, ny, nz) = (8u64, 4u64, 4u64);
        let mut p = Vec::new();

        for _z in 0..nz {
            for _y in 0..ny {
                for x in 0..nx {
                    let v = if x < nx / 2 { 1u32 } else { 2u32 };
                    p.extend_from_slice(&v.to_le_bytes());
                }
            }
        }

        (p, 4, nx, ny)
    }

    #[test]
    fn labelac_round_trips_a_label_array() {
        let (p, es, nx, ny) = labels();
        let c = labelac_compress(&p, es, nx, ny).expect("it compresses");
        assert_eq!(c[0], 1);
        let back = labelac_decompress(&c, 0).expect("it decompresses");
        assert_eq!(back, p);
    }

    #[test]
    fn slabelac_round_trips_a_label_array() {
        let (p, es, nx, ny) = labels();
        let c = slabelac_compress(&p, es, nx, ny).expect("it compresses");
        assert_eq!(c[0], 2);
        // labelac_decompress reads version 2 as well
        assert_eq!(labelac_decompress(&c, 0).expect("it decompresses"), p);
        assert_eq!(slabelac_decompress(&c, 0).expect("it decompresses"), p);
    }

    #[test]
    fn every_element_size_round_trips() {
        for es in [1usize, 2, 4, 8] {
            let mut p = Vec::new();

            for i in 0..64u64 {
                p.extend_from_slice(&(i % 5).to_le_bytes()[..es]);
            }

            let nx = 8;
            let ny = if es == 1 { 8 } else { 2 };
            let c = labelac_compress(&p, es, nx, ny).expect("it compresses");
            assert_eq!(
                labelac_decompress(&c, 0).expect("it decompresses"),
                p,
                "es {es}"
            );
            let cs = slabelac_compress(&p, es, nx, ny).expect("it compresses");
            assert_eq!(
                slabelac_decompress(&cs, 0).expect("it decompresses"),
                p,
                "es {es}"
            );
        }
    }

    #[test]
    fn a_row_of_bytes_round_trips() {
        // zmat's compress("labelac", ...) codes bytes as one row
        let p: Vec<u8> = (0..500u32).map(|i| (i % 7) as u8).collect();
        let c = labelac_compress(&p, 1, p.len() as u64, 1).expect("it compresses");
        assert_eq!(labelac_decompress(&c, 0).unwrap(), p);
        let cs = slabelac_compress(&p, 1, p.len() as u64, 1).expect("it compresses");
        assert_eq!(slabelac_decompress(&cs, 0).unwrap(), p);
    }

    #[test]
    fn one_symbol_and_empty_stay_a_header() {
        // all one label: no rANS part at all
        let p = [3u32; 40]
            .iter()
            .flat_map(|&v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let c = labelac_compress(&p, 4, 8, 5).expect("it compresses");
        assert_eq!(labelac_decompress(&c, 0).unwrap(), p);

        // empty: just the header
        let e = labelac_compress(&[], 1, 0, 0).expect("it compresses");
        assert!(labelac_decompress(&e, 0).unwrap().is_empty());
        let es = slabelac_compress(&[], 1, 0, 0).expect("it compresses");
        assert!(slabelac_decompress(&es, 0).unwrap().is_empty());
    }

    #[test]
    fn the_limit_caps_the_output() {
        let (p, es, nx, ny) = labels();
        let c = labelac_compress(&p, es, nx, ny).unwrap();
        assert!(labelac_decompress(&c, 10).is_err());
        assert!(labelac_decompress(&c, p.len()).is_ok());
    }

    #[test]
    fn malformed_streams_are_rejected() {
        assert!(labelac_decompress(&[], 0).is_err());
        assert!(labelac_decompress(&[1], 0).is_err()); // the header ends early
        assert!(labelac_decompress(&[3, 1, 1, 1, 0, 0], 0).is_err()); // unknown version
                                                                      // a version-1 stream whose coded part is missing
        let mut h = Vec::new();
        h.push(1u8);
        put_varint(&mut h, 4);
        put_varint(&mut h, 4);
        put_varint(&mut h, 1);
        put_varint(&mut h, 16);
        put_varint(&mut h, 2);
        h.extend_from_slice(&[0u8; 8]); // two values, no coded part
        assert!(labelac_decompress(&h, 0).is_err());
        // a bad element size on the way in
        assert!(labelac_compress(&[0u8; 4], 3, 2, 2).is_err());
        // not a whole number of elements
        assert!(labelac_compress(&[0u8, 1, 2], 2, 2, 1).is_err());
    }

    #[test]
    fn varints_round_trip() {
        let mut out = Vec::new();
        let want = [0u64, 1, 127, 128, 300, 65535, 1u64 << 32, u64::MAX];

        for &v in &want {
            put_varint(&mut out, v);
        }

        let mut at = 0;

        for &w in &want {
            assert_eq!(get_varint(&out, &mut at).unwrap(), w);
        }

        // a truncated varint is an error
        let mut at = 0;
        assert!(get_varint(&[0x80], &mut at).is_err());
    }

    /// A pseudo-random symbol sequence (xorshift), skewed toward small symbols
    /// so that counts grow, halve and fall back to 1.
    fn skewed(n: usize, k: u32, mut x: u64) -> Vec<u32> {
        (0..n)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let r = (x % u64::from(k)) as u32;
                if i % 3 == 0 {
                    r
                } else {
                    r % (1 + k / 16)
                }
            })
            .collect()
    }

    /// A large alphabet's sparse rows give every symbol the frequency and
    /// start a full table of k counts gives, and find() the symbol a dense
    /// search finds: the same stream, by the same integer arithmetic.
    #[test]
    fn sparse_rows_match_the_dense_tables() {
        for k in [257u32, 300, 1000, 5000] {
            let mut sparse = Model::new(k);
            let mut dense = Model::new(k);
            dense.large = false;
            assert!(sparse.large);
            let syms = skewed(20000, k, 0x9E37_79B9 + u64::from(k));

            for (t, w) in syms.chunks(97).enumerate() {
                let mut got = Vec::new();

                for (j, &s) in w.iter().enumerate() {
                    let (l, u, f) = (s % 3, (s + j as u32) % 2, 0);
                    let cs = sparse.context(l, u, f);
                    let cd = dense.context(l, u, f);
                    assert_eq!(cs, cd);
                    sparse.table(cs);
                    dense.table(cd);
                    assert_eq!(sparse.big[cs as usize], dense.big[cd as usize]);

                    for q in [0, s, k / 2, k - 1] {
                        assert_eq!(sparse.fs(cs, q), dense.fs(cd, q), "k {k} symbol {q}");
                    }

                    let row = &sparse.rows[cs as usize];
                    let st = &dense.start[cd as usize * k as usize..][..k as usize];

                    for slot in (0..KM as u32).step_by(997) {
                        let want = st.partition_point(|&b| b <= slot) as u32 - 1;
                        assert_eq!(row.find(k, slot), want, "k {k} slot {slot}");
                    }

                    got.push((cs, s));
                }

                for &(c, s) in &got {
                    sparse.add(c, s, t as u64 + 1);
                    dense.add(c, s, t as u64 + 1);
                }

                sparse.settle();
                dense.settle();
                assert_eq!(sparse.total, dense.total);
            }
        }
    }

    /// 65536 distinct labels: the counts settle once every one is 1 (the
    /// total never gets below the limit), and memory stays small; both used to
    /// fail (an endless loop; 16384 labels took 8 GB). slabelac refuses them.
    #[test]
    fn the_largest_alphabet_round_trips() {
        let k = 65536u32;
        let mut v: Vec<u32> = (0..2 * k).map(|i| i % k).collect();
        let mut x = 12345u64;

        for i in (1..v.len()).rev() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            v.swap(i, (x % (i as u64 + 1)) as usize);
        }

        let p: Vec<u8> = v.iter().flat_map(|e| e.to_le_bytes()).collect();

        let c = labelac_compress(&p, 4, 512, 16).expect("it compresses");
        assert_eq!(labelac_decompress(&c, 0).expect("it decompresses"), p);
        // slabelac's coarse pass would need 65537 symbols: refused, both ways
        assert!(slabelac_compress(&p, 4, 512, 16).is_err());
        let mut v2 = c.clone();
        v2[0] = 2;
        assert!(slabelac_decompress(&v2, 0).is_err());
        // 65535 labels still fit it
        let q: Vec<u8> = v
            .iter()
            .map(|&e| e.min(k - 2))
            .flat_map(|e| e.to_le_bytes())
            .collect();
        let c = slabelac_compress(&q, 4, 512, 16).expect("it compresses");
        assert_eq!(slabelac_decompress(&c, 0).expect("it decompresses"), q);
    }
}
