// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The tile grid of chunked arrays (JData `_ArrayChunks_`, port of
//! `chunks.cpp`): the tiles of an array, the copies between a tile's buffer,
//! the whole array and a region of it, and [`ChunkedArray`] — one array member
//! of a BJData file stored in tiles, opened for reading regions and for
//! rewriting them in place.
//!
//! Everything is in the array's storage order, taken as row-major (a
//! column-major array passes its dimensions reversed). A buffer holds `planes`
//! planes one after another (2 for complex arrays: the real parts, then the
//! imaginary parts), in the whole array and in each tile alike.

use crate::api::{Format, LoadOptions};
use crate::bjdata;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::jdata::{self, DecodeOptions, EncodeOptions};
use crate::mmap::{self, MmapTable};
use crate::ndops;
use crate::replace::{self, Roots};
use crate::value::{NdArray, Order, Value};
use jdai_codecs::{shuffle, zmat};
use std::sync::Mutex;

/// The tile grid of a chunked array.
#[derive(Clone, Debug)]
pub struct Grid {
    /// The array's dimensions.
    pub full: Vec<u64>,
    /// The tile shape (clamped to `full`).
    pub cs: Vec<u64>,
    /// Tiles along each dimension.
    pub count: Vec<u64>,
    /// The number of tiles.
    pub ntiles: usize,
    /// Bytes per element.
    pub es: usize,
    /// Planes per buffer (2 for a complex array).
    pub planes: usize,
}

/// One dimension of the box that [`Grid::put`] copies.
struct Axis {
    /// The box's extent.
    ext: usize,
    /// The tile's extent, and where the box starts in it.
    tile: usize,
    at: usize,
    /// The region's extent, and where the box starts in it.
    region: usize,
    rat: usize,
}

/// A row-major array's memory cut along its first dimensions, each strip with
/// its own lock: tiles interleave in it, and threads put theirs at once.
pub(crate) struct Strips<'a> {
    parts: Vec<Mutex<&'a mut [u8]>>,
    /// Bytes per strip.
    bytes: usize,
}

/// Copy a tile's row: in line when it is short, where calling `memmove` takes
/// as long as the copy.
#[inline]
fn copy_row(d: &mut [u8], s: &[u8]) {
    if s.len() > 512 {
        d.copy_from_slice(s);
        return;
    }

    let (d16, dr) = d.as_chunks_mut::<16>();
    let (s16, sr) = s.as_chunks::<16>();

    for (x, y) in d16.iter_mut().zip(s16) {
        *x = *y;
    }

    for (x, y) in dr.iter_mut().zip(sr) {
        *x = *y;
    }
}

impl<'a> Strips<'a> {
    /// The memory of an array of `dims`: 64 strips or more when its first
    /// dimensions allow, never cutting a row.
    pub(crate) fn new(mem: &'a mut [u8], dims: &[u64]) -> Strips<'a> {
        let mut n = 1usize;

        for &d in dims.iter().take(dims.len().saturating_sub(1)) {
            if n >= 64 {
                break;
            }

            n *= (d as usize).max(1);
        }

        let bytes = (mem.len() / n).max(1);
        Strips {
            parts: mem.chunks_mut(bytes).map(Mutex::new).collect(),
            bytes,
        }
    }
}

impl Grid {
    /// The grid of an array of `full` dimensions: tiles of `shape` (missing
    /// trailing entries: the full extent), elements of `es` bytes, `planes`
    /// planes per buffer.
    ///
    /// # Errors
    ///
    /// [`Error::bad`] when the shape has more dimensions than the array, or
    /// holds a zero.
    pub fn new(full: &[u64], shape: &[u64], es: usize, planes: usize) -> Result<Grid> {
        let nd = full.len();

        if shape.len() > nd {
            return Err(Error::bad(
                "_ArrayChunks_ has more dimensions than the array",
            ));
        }

        let mut cs = Vec::with_capacity(nd);
        let mut count = Vec::with_capacity(nd);
        let mut ntiles = 1usize;

        for k in 0..nd {
            let s = if k < shape.len() { shape[k] } else { full[k] };

            if s == 0 {
                return Err(Error::bad("_ArrayChunks_ holds a zero"));
            }

            let c = s.max(1).min(full[k]).max(1);
            cs.push(c);
            count.push(if full[k] != 0 { full[k].div_ceil(c) } else { 0 });
            ntiles *= count[k] as usize;
        }

        Ok(Grid {
            full: full.to_vec(),
            cs,
            count,
            ntiles,
            es,
            planes,
        })
    }

    /// Tile `c`'s first index and extent along each dimension.
    pub fn tile(&self, c: u64) -> (Vec<u64>, Vec<u64>) {
        let nd = self.full.len();
        let mut origin = vec![0u64; nd];
        let mut ext = vec![0u64; nd];
        let mut c = c;

        for k in (0..nd).rev() {
            let t = if self.count[k] != 0 {
                c % self.count[k]
            } else {
                0
            };
            c /= self.count[k].max(1);
            origin[k] = t * self.cs[k];
            ext[k] = self.cs[k].min(self.full[k] - origin[k]);
        }

        (origin, ext)
    }

    /// Elements in one plane of tile `c`.
    pub fn tile_numel(&self, c: u64) -> u64 {
        let (_, e) = self.tile(c);
        e.iter().product()
    }

    /// The number of elements in one plane of the whole array.
    pub fn numel(&self) -> u64 {
        self.full.iter().product()
    }

    /// Whether tile `c` is one contiguous range of each plane of the whole
    /// array: one dimension is cut, those after it are taken whole and those
    /// before it one index at a time. The tiles then follow one another in the
    /// array in the order of their numbers.
    pub fn contiguous(&self, _c: u64) -> bool {
        let nd = self.full.len();
        let cut = (0..nd)
            .find(|&k| self.cs[k] != 1 && self.full[k] != 1)
            .unwrap_or(nd);
        (cut + 1..nd).all(|k| self.cs[k] >= self.full[k])
    }

    /// The element offset of tile `c`'s first element in the whole array (one
    /// plane).
    pub fn first(&self, c: u64) -> u64 {
        let (o, _) = self.tile(c);
        let mut off = 0u64;

        for (&f, &oi) in self.full.iter().zip(o.iter()) {
            off = off * f + oi;
        }

        off
    }

    /// Tile `c`'s buffer into the whole array (`dst`), or the whole array
    /// (`src`) into it.
    ///
    /// # Panics
    ///
    /// When a buffer is shorter than the grid needs.
    pub fn scatter(&self, c: u64, tile_buf: &[u8], dst: &mut [u8]) {
        let (o, e) = self.tile(c);
        let tn = self.tile_numel(c) as usize;
        let n = self.numel() as usize;

        for p in 0..self.planes {
            let src = &tile_buf[p * tn * self.es..(p + 1) * tn * self.es];
            let d = &mut dst[p * n * self.es..(p + 1) * n * self.es];
            self.rows(&o, &e, |off, t, len| {
                let off = off as usize;
                let t = t as usize;
                d[off * self.es..off * self.es + len * self.es]
                    .copy_from_slice(&src[t * self.es..t * self.es + len * self.es]);
            });
        }
    }

    /// The whole array (`src`) into tile `c`'s buffer.
    ///
    /// # Panics
    ///
    /// When a buffer is shorter than the grid needs.
    pub fn gather(&self, c: u64, src: &[u8], tile_buf: &mut [u8]) {
        let (o, e) = self.tile(c);
        let tn = self.tile_numel(c) as usize;
        let n = self.numel() as usize;

        for p in 0..self.planes {
            let s = &src[p * n * self.es..(p + 1) * n * self.es];
            let d = &mut tile_buf[p * tn * self.es..(p + 1) * tn * self.es];
            self.rows(&o, &e, |off, t, len| {
                let off = off as usize;
                let t = t as usize;
                d[t * self.es..t * self.es + len * self.es]
                    .copy_from_slice(&s[off * self.es..off * self.es + len * self.es]);
            });
        }
    }

    /// The whole array of complex pairs (`src`) into tile `c`'s buffer: its
    /// real parts, then its imaginary parts.
    pub(crate) fn gather_pairs(&self, c: u64, src: &[u8], tile_buf: &mut [u8]) {
        let (o, e) = self.tile(c);
        let half = tile_buf.len() / 2;
        let (re, im) = tile_buf.split_at_mut(half);
        self.rows(&o, &e, |off, t, len| {
            let (off, t, n) = (off as usize * self.es, t as usize * self.es, len * self.es);
            ndops::split_pairs(
                &src[2 * off..2 * (off + n)],
                &mut re[t..t + n],
                &mut im[t..t + n],
                self.es,
            );
        });
    }

    /// Tile `c`'s buffer into the region `[lo, hi)`, whose memory `out` holds;
    /// tiles may be put there from several threads at once. Two planes become
    /// complex pairs.
    pub(crate) fn put(&self, c: u64, tile_buf: &[u8], lo: &[u64], hi: &[u64], out: &Strips) {
        let (o, e) = self.tile(c);
        // the box both have: where it starts in the tile and in the region
        let mut axes: Vec<Axis> = Vec::with_capacity(o.len().max(1));
        let mut tn = 1usize;

        for k in 0..o.len() {
            let a = lo[k].max(o[k]);
            let b = hi[k].min(o[k] + e[k]);

            if b <= a {
                return;
            }

            tn *= e[k] as usize;
            let x = Axis {
                ext: (b - a) as usize,
                tile: e[k] as usize,
                at: (a - o[k]) as usize,
                region: (hi[k] - lo[k]) as usize,
                rat: (a - lo[k]) as usize,
            };

            // dimensions taken whole are one with the dimension before them
            match axes.last_mut() {
                Some(l) if x.ext == x.tile && x.ext == x.region => {
                    l.ext *= x.ext;
                    l.tile *= x.ext;
                    l.at *= x.ext;
                    l.region *= x.ext;
                    l.rat *= x.ext;
                }
                _ => axes.push(x),
            }
        }

        let Some(row) = axes.pop() else {
            return;
        };

        // the offsets of the box's first row, and the steps along the other
        // dimensions (elements)
        let (mut so, mut ro) = (row.at, row.rat);
        let (mut ts, mut rs) = (row.tile, row.region);
        let mut step = vec![(0usize, 0usize); axes.len()];

        for (x, st) in axes.iter().zip(step.iter_mut()).rev() {
            *st = (ts, rs);
            so += x.at * ts;
            ro += x.rat * rs;
            ts *= x.tile;
            rs *= x.region;
        }

        let es = self.es;
        let n = row.ext * es;
        let pairs = self.planes == 2;
        let wide = if pairs { 2 } else { 1 };
        let mut idx = vec![0usize; axes.len()];
        let mut held = None;

        loop {
            // the row may go on from one strip to the next
            let mut done = 0;

            while done < n {
                let at = (ro * es + done) * wide;
                let k = at / out.bytes;

                if !matches!(&held, Some((h, _)) if *h == k) {
                    drop(held.take()); // never two locks at a time
                    held = Some((k, out.parts[k].lock().unwrap_or_else(|e| e.into_inner())));
                }

                let Some((_, strip)) = &mut held else {
                    return;
                };
                let d = &mut strip[at % out.bytes..];
                let m = (n - done).min(d.len() / wide);
                let s = so * es + done;

                if let (false, 0, true, Some(x), Some(st)) =
                    (pairs, done, m == n, axes.last(), step.last())
                {
                    // this row and those after it in the same strip
                    let (from, to) = (st.0 * es, st.1 * es);
                    let last = axes.len() - 1;
                    let rows = (x.ext - idx[last]).min((d.len() - n) / to + 1);

                    for (d, s) in d.chunks_mut(to).zip(tile_buf[s..].chunks(from)).take(rows) {
                        copy_row(&mut d[..n], &s[..n]);
                    }

                    idx[last] += rows - 1;
                    so += (rows - 1) * st.0;
                    ro += (rows - 1) * st.1;
                    break;
                }

                if pairs {
                    let im = tn * es + s;
                    ndops::join_pairs(
                        &tile_buf[s..s + m],
                        &tile_buf[im..im + m],
                        &mut d[..2 * m],
                        es,
                    );
                } else {
                    d[..m].copy_from_slice(&tile_buf[s..s + m]);
                }

                done += m;
            }

            // the next row
            let mut k = axes.len();

            loop {
                if k == 0 {
                    return;
                }

                k -= 1;
                idx[k] += 1;
                so += step[k].0;
                ro += step[k].1;

                if idx[k] < axes[k].ext {
                    break;
                }

                so -= idx[k] * step[k].0;
                ro -= idx[k] * step[k].1;
                idx[k] = 0;
            }
        }
    }

    /// The tiles a region `[lo, hi)` meets, in grid order.
    pub fn meeting(&self, lo: &[u64], hi: &[u64]) -> Vec<u64> {
        let nd = self.full.len();
        let mut out = Vec::new();

        if lo.len() != nd || hi.len() != nd {
            return out;
        }

        let mut a = vec![0u64; nd];
        let mut b = vec![0u64; nd];

        for k in 0..nd {
            if hi[k] <= lo[k] {
                return out;
            }

            a[k] = lo[k] / self.cs[k];
            b[k] = (hi[k] - 1) / self.cs[k] + 1;
        }

        let mut t = a.clone();

        loop {
            let mut c = 0u64;

            for (&cnt, &ti) in self.count.iter().zip(t.iter()) {
                c = c * cnt + ti;
            }

            out.push(c);

            let mut k = nd;

            loop {
                if k == 0 {
                    return out;
                }

                k -= 1;
                t[k] += 1;

                if t[k] < b[k] {
                    break;
                }

                t[k] = a[k];
            }
        }
    }

    /// The part of tile `c` inside region `[lo, hi)` into the region's buffer
    /// (row-major, extent `hi - lo`, `planes` planes).
    ///
    /// # Panics
    ///
    /// When a buffer is shorter than the grid needs.
    pub fn to_region(&self, c: u64, tile_buf: &[u8], lo: &[u64], hi: &[u64], out: &mut [u8]) {
        let nd = self.full.len();
        let (o, e) = self.tile(c);

        // the intersection, in tile coordinates and in region coordinates
        let mut at = vec![0u64; nd];
        let mut ext = vec![0u64; nd];
        let mut rext = vec![0u64; nd];
        let mut rat = vec![0u64; nd];
        let mut tn = 1u64;
        let mut rn = 1u64;

        for k in 0..nd {
            let a = lo[k].max(o[k]);
            let b = hi[k].min(o[k] + e[k]);

            if b <= a {
                return;
            }

            at[k] = a - o[k];
            rat[k] = a - lo[k];
            ext[k] = b - a;
            rext[k] = hi[k] - lo[k];
            tn *= e[k];
            rn *= rext[k];
        }

        // walk the intersection's rows: source in the tile (dimensions e),
        // destination in the region
        let mut ts = vec![1u64; nd];
        let mut rs = vec![1u64; nd];

        for k in (0..nd.saturating_sub(1)).rev() {
            ts[k] = ts[k + 1] * e[k + 1];
            rs[k] = rs[k + 1] * rext[k + 1];
        }

        let len = ext[nd - 1];
        let mut idx = vec![0u64; nd];

        loop {
            let mut so = 0u64;
            let mut ro = 0u64;

            for k in 0..nd {
                so += (at[k] + idx[k]) * ts[k];
                ro += (rat[k] + idx[k]) * rs[k];
            }

            for p in 0..self.planes {
                let p = p as u64;
                let s = &tile_buf[(p * tn + so) as usize * self.es
                    ..(p * tn + so) as usize * self.es + len as usize * self.es];
                let d = &mut out[(p * rn + ro) as usize * self.es
                    ..(p * rn + ro) as usize * self.es + len as usize * self.es];
                d.copy_from_slice(s);
            }

            // as in `rows`, the last dimension is the row length (`len`), so
            // the walk bumps only the dimensions before it
            let mut k = nd - 1;

            loop {
                if k == 0 {
                    return;
                }

                k -= 1;
                idx[k] += 1;

                if idx[k] < ext[k] {
                    break;
                }

                idx[k] = 0;
            }
        }
    }

    /// Calls `row(offset in the whole array, offset in the tile, elements)`
    /// for each row (a run along the last dimension) of the box
    /// `origin + [0, ext)` of an array of dimensions `full`; elements counted
    /// in one plane.
    fn rows<F>(&self, origin: &[u64], ext: &[u64], mut row: F)
    where
        F: FnMut(u64, u64, usize),
    {
        let nd = self.full.len();

        if nd == 0 {
            row(0, 0, 1);
            return;
        }

        if ext.contains(&0) {
            return;
        }

        let mut stride = vec![1u64; nd];

        for k in (0..nd.saturating_sub(1)).rev() {
            stride[k] = stride[k + 1] * self.full[k + 1];
        }

        let len = ext[nd - 1] as usize;
        let mut idx = vec![0u64; nd];
        let mut t = 0u64;

        loop {
            let mut off = 0u64;

            for k in 0..nd {
                off += (origin[k] + idx[k]) * stride[k];
            }

            row(off, t, len);
            t += len as u64;

            // the last dimension is the row length (counted in `len`), so the
            // walk increments only the dimensions before it: start at `nd - 1`
            // and step down before bumping, leaving `idx[nd - 1]` at zero
            let mut k = nd - 1;

            loop {
                if k == 0 {
                    return;
                }

                k -= 1;
                idx[k] += 1;

                if idx[k] < ext[k] {
                    break;
                }

                idx[k] = 0;
            }
        }
    }
}

/// The text of a JData field, or "" when it is not a string (C++ `api.cpp`'s
/// `text_of_value`).
fn text_of(v: Option<&Value>) -> String {
    match v {
        Some(v) if v.is_string() => v.as_str().unwrap_or("").to_string(),
        _ => String::new(),
    }
}

/// The bytes of a BJData integer of marker `m` (0: not an integer marker)
/// (C++ `api.cpp`'s `int_bytes`).
fn int_bytes(m: u8) -> usize {
    match m {
        b'i' | b'U' | b'C' => 1,
        b'I' | b'u' | b'h' => 2,
        b'l' | b'm' | b'd' => 4,
        b'L' | b'M' | b'D' => 8,
        _ => 0,
    }
}

/// A little-endian unsigned integer (C++ `api.cpp`'s `le_uint`).
fn le_uint(p: &[u8]) -> u64 {
    let mut v = 0u64;

    for &b in p.iter().rev() {
        v = (v << 8) | b as u64;
    }

    v
}

/// Past the no-op bytes at `p[at..end)` (the slack left in tile slots by
/// updates): eight at a time, as a slot may hold thousands of them (C++
/// `api.cpp`'s `skip_noops`).
fn skip_noops(p: &[u8], mut at: usize, end: usize) -> usize {
    while at + 8 <= end && &p[at..at + 8] == b"NNNNNNNN" {
        at += 8;
    }

    while at < end && p[at] == b'N' {
        at += 1;
    }

    at
}

/// Past one BJData value at `p[at..end)` (no-ops before it skipped): typed 1-D
/// arrays and scalars by their headers, anything else parsed; `false` at the
/// list's end (C++ `api.cpp`'s `skip_element`). `start`: where the value begins
/// (the chunk's own offset in the slot).
fn skip_element(p: &[u8], end: usize, at: &mut usize, start: &mut usize, o: &LoadOptions) -> bool {
    let a = skip_noops(p, *at, end);

    if a >= end || p[a] == b']' {
        *at = a;
        return false;
    }

    *start = a;
    let c = p[a];

    if c == b'Z' || c == b'T' || c == b'F' {
        *at = a + 1;
        return true;
    }

    if int_bytes(c) != 0 && c != b'C' {
        *at = a + 1 + int_bytes(c);
        return true;
    }

    // a typed 1-D array: [$ <marker> <count>]
    if c == b'['
        && a + 5 < end
        && p[a + 1] == b'$'
        && p[a + 3] == b'#'
        && int_bytes(p[a + 2]) != 0
        && int_bytes(p[a + 4]) != 0
        && p[a + 4] != b'd'
        && p[a + 4] != b'D'
        && p[a + 4] != b'h'
    {
        let cb = int_bytes(p[a + 4]);
        let n = le_uint(&p[a + 5..a + 5 + cb]);
        *at = a + 5 + cb + n as usize * int_bytes(p[a + 2]);
        return *at <= end;
    }

    match bjdata::parse_at(&p[a..end], &o.binary) {
        Ok((_, n)) => {
            *at = a + n;
            true
        }
        Err(_) => {
            *at = a;
            false
        }
    }
}

/// Whether a JData field holds a truth (C++ `attach`'s `truthy_of`).
fn truthy_of(v: Option<&Value>) -> bool {
    match v {
        Some(x) if x.is_bool() => x.as_bool().unwrap_or(false),
        Some(x) if x.is_number() => x.as_double().unwrap_or(0.0) != 0.0,
        _ => false,
    }
}

/// One array member of a BJData file stored in N-D tiles (JData
/// `_ArrayChunks_`), opened for reading regions: the member is found through
/// the file's JSON-Mmap table, its annotation read without its chunks, and
/// the chunks' places taken from its `_ArrayChunkIndex_` (or from their
/// headers); [`ChunkedArray::read`] parses and decompresses only the chunks a
/// region meets. C++ `jdai::ChunkedArray`.
///
/// The file is read into memory (a zero-copy view of a mapped file is a later
/// phase); the chunks of a column-major array are gathered through the
/// reversed grid, as C++ does.
#[derive(Default)]
pub struct ChunkedArray {
    d: Option<Box<Impl>>,
}

/// What `open` reads: the file's bytes, the annotation without its chunks, the
/// chunks' places and the stored layout (C++ `ChunkedArray::Impl`).
struct Impl {
    p: Vec<u8>,
    /// the options the chunk elements are read with
    lo: LoadOptions,
    /// the annotation, `_ArrayZipData_` null
    annot: Value,
    /// `_ArraySize_`
    size: Vec<u64>,
    /// `_ArrayZipData_`'s bytes: `[z0, z1)`
    z0: usize,
    z1: usize,
    /// chunk `c` starts at `z0 + off[c]`
    off: Vec<u64>,
    /// `z0 + end`: the list's closing `]` (the last slot's end)
    end: u64,
    /// whether the chunks' places came from `_ArrayChunkIndex_`
    indexed: bool,
    // the stored layout
    dt: DType,
    cpx: bool,
    colmajor: bool,
    big: bool,
    method: String,
    level: i32,
    shuffle: usize,
    /// the tile shape, in `_ArraySize_` coordinates (all dimensions)
    cs: Vec<u64>,
    path: String,
    /// the path of `_ArrayZipData_` (for its items' records)
    zpath: String,
    // the table and the roots after the document (records of chunks moved by updates)
    table: MmapTable,
    tstart: usize,
    tsize: usize,
    docend: usize,
    roots: Roots,
}

impl ChunkedArray {
    /// Open the array member `key` of the file `path`: `Ok(false)` when the
    /// key is not such an array or the file has no table that locates it;
    /// `Err` when the file cannot be read. Reopening replaces what was open
    /// (C++ `ChunkedArray::open`).
    ///
    /// # Errors
    ///
    /// [`Error::Io`](crate::error::Error) when the file cannot be read.
    pub fn open(&mut self, path: &str, key: &str, o: &LoadOptions) -> Result<bool> {
        let p = std::fs::read(path)?;
        let mut d = Box::new(Impl {
            p,
            lo: o.clone(),
            annot: Value::Null,
            size: Vec::new(),
            z0: 0,
            z1: 0,
            off: Vec::new(),
            end: 0,
            indexed: false,
            dt: DType::Double,
            cpx: false,
            colmajor: false,
            big: false,
            method: String::new(),
            level: 0,
            shuffle: 0,
            cs: Vec::new(),
            path: path.to_string(),
            zpath: String::new(),
            table: MmapTable::default(),
            tstart: 0,
            tsize: 0,
            docend: 0,
            roots: Roots::new(),
        });

        let n = d.p.len();
        let f = if o.format != Format::Auto {
            o.format
        } else {
            crate::api::format_of_path(path)
        };
        let f = if f == Format::Auto {
            crate::api::format_of_bytes(&d.p)
        } else {
            f
        };

        if f != Format::Bjdata {
            return Ok(false);
        }

        let mut at = 0;

        while at < n && d.p[at] == b'N' {
            at += 1;
        }

        d.tstart = at;

        if at >= n || d.p[at] != b'[' || !mmap::fast_table(&d.p, false, &mut at, &mut d.table, None)
        {
            return Ok(false);
        }

        d.tsize = at - d.tstart;
        self.attach(d, key)
    }

    /// `_ArraySize_` (C++ `ChunkedArray::size`).
    pub fn size(&self) -> &[u64] {
        match &self.d {
            Some(d) => &d.size,
            None => &[],
        }
    }

    /// Whether the chunks' places came from `_ArrayChunkIndex_` (C++
    /// `ChunkedArray::indexed`).
    pub fn indexed(&self) -> bool {
        self.d.as_ref().is_some_and(|d| d.indexed)
    }

    /// The smallest box of whole tiles holding `[lo, hi)`: `[blo, bhi)`
    /// (C++ `ChunkedArray::tile_box`).
    pub fn tile_box(&self, lo: &[u64], hi: &[u64]) -> (Vec<u64>, Vec<u64>) {
        let Some(d) = &self.d else {
            return (Vec::new(), Vec::new());
        };
        let nd = d.size.len();
        let mut blo = vec![0u64; nd];
        let mut bhi = vec![0u64; nd];

        for k in 0..nd {
            blo[k] = lo[k] / d.cs[k] * d.cs[k];
            bhi[k] = d.size[k].min(hi[k].max(lo[k] + 1).div_ceil(d.cs[k]) * d.cs[k]);
        }

        (blo, bhi)
    }

    /// The stored layout as encode options: compression, level, shuffle,
    /// chunks, chunk_index (C++ `ChunkedArray::layout`).
    pub fn layout(&self) -> EncodeOptions {
        let mut o = EncodeOptions::default();

        if let Some(d) = &self.d {
            o.compression = d.method.clone();
            o.level = d.level;
            o.shuffle = if d.shuffle > 1 && d.shuffle == d.dt.size() {
                -1
            } else {
                d.shuffle as i64
            };
            o.chunks = d.cs.clone();
            o.chunk_index = d.indexed;
        }

        o
    }
}

impl ChunkedArray {
    /// The body of `open`, with the file read and its table taken (C++
    /// `ChunkedArray::attach`): find the member and its `_ArrayZipData_`, read
    /// the annotation without the chunks, take the chunks' places from the
    /// index when it checks out, else from their headers, and read the stored
    /// layout.
    fn attach(&mut self, mut d: Box<Impl>, key: &str) -> Result<bool> {
        let p = std::mem::take(&mut d.p);
        let n = p.len();
        let mpath = crate::api::key_path(key);
        let zpath = format!("{mpath}._ArrayZipData_");
        d.zpath = zpath.clone();

        let ok = self.attach_inner(&mut d, &p, n, &mpath, &zpath);
        d.p = p;

        if ok {
            self.d = Some(d);
        }

        Ok(ok)
    }

    fn attach_inner(&self, d: &mut Impl, p: &[u8], n: usize, mpath: &str, zpath: &str) -> bool {
        let bytes = d.table.meta_value("ReferenceFileBytes");

        if bytes.is_some_and(|b| b.is_number() && b.as_double().unwrap_or(f64::NAN) != n as f64) {
            return false; // the file changed since the table was written
        }

        let docbase = d.tstart + d.tsize;
        let em = d.table.find(mpath);
        let ez = d.table.find(zpath);

        let Some(em) = em.filter(|e| e.start != 0) else {
            return false;
        };

        let a0 = docbase + (em.start - 1) as usize;
        let a1 = a0 + em.length as usize;

        if a1 > n || a0 >= a1 || p[a0] != b'{' {
            return false;
        }

        if let Some(docend) = replace::data_after(Format::Bjdata, p, docbase, &d.table) {
            d.docend = docend;
            d.roots.scan(Format::Bjdata, p, docend, &d.lo);
        }

        if let Some(ez) = ez.filter(|e| e.start != 0) {
            d.z0 = docbase + (ez.start - 1) as usize;
            d.z1 = d.z0 + ez.length as usize;
        } else {
            // not located (a member moved by an update): found by walking the
            // member's keys
            let mut q = a0 + 1;
            d.z0 = 0;
            d.z1 = 0;

            while q < a1 {
                while q < a1 && p[q] == b'N' {
                    q += 1;
                }

                let c = *p.get(q).unwrap_or(&b'}');

                if q >= a1
                    || c == b'}'
                    || int_bytes(c) == 0
                    || c == b'C'
                    || c == b'd'
                    || c == b'D'
                    || c == b'h'
                {
                    break;
                }

                let kb = int_bytes(c);

                if q + 1 + kb > a1 {
                    return false;
                }

                let kn = le_uint(&p[q + 1..q + 1 + kb]);
                let ks = q + 1 + kb;
                q = ks + kn as usize;

                while q < a1 && p[q] == b'N' {
                    q += 1;
                }

                if kn == 14
                    && q < a1
                    && &p[ks..(ks + 14).min(a1)] == b"_ArrayZipData_"
                    && p[q] == b'['
                {
                    d.z0 = q;
                    let mut r = q + 1;
                    let mut st = 0;

                    while skip_element(p, a1, &mut r, &mut st, &d.lo) {}

                    if r < a1 && p[r] == b']' {
                        d.z1 = r + 1;
                    }

                    break;
                }

                match bjdata::parse_at(&p[q..a1], &d.lo.binary) {
                    Ok((_, used)) => q += used,
                    Err(_) => return false,
                }
            }
        }

        if d.z0 < a0 || d.z1 > a1 || d.z0 >= d.z1 || p[d.z0] != b'[' {
            return false;
        }

        // the annotation without its chunks: the member's bytes with the
        // `_ArrayZipData_` list replaced by a null
        let mut s = p[a0..d.z0].to_vec();
        s.push(b'Z');
        s.extend_from_slice(&p[d.z1..a1]);
        // the annotation as it is stored: the options as given (C++'s `plain`
        // differs only in the zero-copy view, which Rust does not have yet)
        let annot = match bjdata::parse_at(&s, &d.lo.binary) {
            Ok((v, _)) => v,
            Err(_) => return false,
        };
        d.annot = annot;

        let ch = jdata::jdata_field(&d.annot, "_ArrayChunks_");
        let sz = jdata::jdata_field(&d.annot, "_ArraySize_");

        if !d.annot.is_object()
            || ch.is_none()
            || sz.is_none()
            || jdata::jdata_field(&d.annot, "_ArrayIsSparse_").is_some()
            || jdata::jdata_field(&d.annot, "_ArrayShape_").is_some()
        {
            return false;
        }

        let mut size = Vec::new();
        let mut cs = Vec::new();
        uints(sz.unwrap(), &mut size);
        uints(ch.unwrap(), &mut cs);

        if size.is_empty() || cs.len() < 2 {
            return false; // flat chunks: no tiles to pick
        }

        // the chunks' places: the index when it checks out, else their headers
        let ix = jdata::jdata_field(&d.annot, "_ArrayChunkIndex_");

        if let Some(ix) = ix.filter(|ix| ix.is_ndarray()) {
            let ix = ix.as_ndarray().unwrap();

            if matches!(ix.dtype, DType::UInt32 | DType::UInt64) && ix.numel() >= 2 {
                let q: Vec<u64> = ix
                    .bytes()
                    .chunks_exact(ix.dtype.size())
                    .map(le_uint)
                    .collect();
                let k = q.len();
                // the last one is the list's end: not so in a file rewritten by
                // a program that kept an old index
                let last_ok = q[k - 1] == (d.z1 - d.z0) as u64 - 1 && p[d.z1 - 1] == b']';
                let ordered = q.windows(2).all(|w| w[0] < w[1]);

                if last_ok && ordered {
                    d.off = q[..k - 1].to_vec();
                    d.end = q[k - 1];
                    d.indexed = true;
                }
            }
        }

        if !d.indexed {
            let mut q = d.z0 + 1;
            let mut st = 0;

            while skip_element(p, d.z1, &mut q, &mut st, &d.lo) {
                d.off.push(st as u64 - d.z0 as u64);
            }

            q = skip_noops(p, q, d.z1);

            if q >= d.z1 || p[q] != b']' {
                return false;
            }

            d.end = q as u64 - d.z0 as u64;
        }

        let dt = jdata::jdata_field(&d.annot, "_ArrayType_");
        let Some(dt) = dt.and_then(|t| DType::from_name(&text_of(Some(t)))) else {
            return false;
        };
        d.dt = dt;
        d.cpx = truthy_of(jdata::jdata_field(&d.annot, "_ArrayIsComplex_"));
        let ord = text_of(jdata::jdata_field(&d.annot, "_ArrayOrder_"));
        d.colmajor = !ord.is_empty() && matches!(ord.as_bytes()[0], b'c' | b'C' | b'f' | b'F');
        d.big = text_of(jdata::jdata_field(&d.annot, "_ArrayZipEndian_")) == "big";
        // (several codecs, a list: not updated in place; the array is rewritten)
        let zt = jdata::jdata_field(&d.annot, "_ArrayZipType_");
        d.method = if zt.is_some_and(|z| z.is_array()) {
            ",".to_string()
        } else {
            text_of(zt)
        };
        let lv = jdata::jdata_field(&d.annot, "_ArrayZipLevel_");
        d.level = lv
            .filter(|l| l.is_number())
            .and_then(|l| l.as_double().ok())
            .map(|l| l as i32)
            .unwrap_or(0);
        let sv = jdata::jdata_field(&d.annot, "_ArrayShuffle_");
        d.shuffle = sv
            .filter(|s| s.is_number())
            .and_then(|s| s.as_double().ok())
            .filter(|s| *s > 0.0)
            .map(|s| s as usize)
            .unwrap_or(0);
        d.cs = cs.clone();

        if let Some(rest) = size.get(cs.len()..) {
            d.cs.extend_from_slice(rest);
        }

        for (c, &sz) in d.cs.iter_mut().zip(size.iter()) {
            *c = (*c).max(1).min(sz);
        }

        if d.cs.len() != size.len() {
            return false;
        }

        d.size = size;
        true
    }
}

/// The unsigned integers of a `_ArraySize_` or `_ArrayChunks_` field: its
/// decoded value's items, or its one number (C++ `attach`'s `uints`).
fn uints(w: &Value, out: &mut Vec<u64>) {
    let dv = match jdata::decode(w, &DecodeOptions::default()) {
        Ok(dv) => dv,
        Err(_) => return,
    };

    if let Some(a) = dv.ndarray_ref() {
        let cnt = a.numel();
        let mut v = vec![0u8; cnt * 8];
        ndops::convert(a.bytes(), a.dtype, &mut v, DType::Double, cnt);

        for c in v.chunks_exact(8) {
            let x = f64::from_le_bytes(c.try_into().unwrap());
            out.push(x as u64);
        }
    } else if let Some(items) = dv.items_ref() {
        for x in items {
            if let Ok(d) = x.as_double() {
                out.push(d as u64);
            }
        }
    } else if dv.is_number() {
        if let Ok(d) = dv.as_double() {
            out.push(d as u64);
        }
    }
}

/// The BJData chunk element of one tile's bytes (planes after one another):
/// a constant tile as a number when `o.chunk_constants`, else the tiles'
/// compressed bytes as a typed 1-D array (C++ `api.cpp`'s `chunk_element`).
fn chunk_element(
    d: &Impl,
    tile: &[u8],
    es: usize,
    planes: usize,
    o: &EncodeOptions,
) -> Result<Vec<u8>> {
    let n = tile.len();
    let mut e = Vec::new();

    if o.chunk_constants && n >= es {
        let pb = n / planes;
        let mut same = true;

        let mut k = es;

        while same && k < pb {
            same = tile[k..k + es] == tile[..es];
            k += es;
        }

        let mut v = 0.0f64;

        if same {
            same = tile[pb..].iter().all(|&b| b == 0);
        }

        if same {
            let mut one = [0u8; 8];
            ndops::convert(&tile[..es], d.dt, &mut one, DType::Double, 1);
            v = f64::from_le_bytes(one);
            let mut back = [0u8; 16];
            ndops::convert(&one, DType::Double, &mut back, d.dt, 1);
            same = back[..es] == tile[..es] || v.is_nan();
        }

        if same {
            e.push(b'D');
            e.extend_from_slice(&v.to_le_bytes());
            return Ok(e);
        }
    }

    let mut src = tile;
    let sh;

    if d.shuffle > 1 && n.is_multiple_of(d.shuffle) {
        let mut s = vec![0u8; n];
        shuffle::shuffle_bytes(&tile[..n], &mut s, n / d.shuffle, d.shuffle);
        sh = s;
        src = &sh;
    }

    let z = zmat::compress(
        &d.method,
        src,
        if o.level > 0 { o.level } else { d.level },
        &zmat::Options::default(),
    )?;
    let len = z.len() as u64;
    e.extend_from_slice(b"[$U#L");

    for b in 0..8 {
        e.push(((len >> (8 * b)) & 0xFF) as u8);
    }

    e.extend_from_slice(&z);
    Ok(e)
}

/// The same element with the smallest count it can have (for a slot too small
/// for `#L`) (C++ `api.cpp`'s `compact_element`).
fn compact_element(e: &[u8]) -> Vec<u8> {
    if e.len() < 13 || &e[..5] != b"[$U#L" {
        return e.to_vec();
    }

    let len = (e.len() - 13) as u64;
    let mut h = b"[$U#".to_vec();

    if len <= 255 {
        h.push(b'U');
        h.push(len as u8);
    } else if len <= 65535 {
        h.push(b'u');
        h.push((len & 0xFF) as u8);
        h.push(((len >> 8) & 0xFF) as u8);
    } else if len <= 4294967295 {
        h.push(b'm');

        for b in 0..4 {
            h.push(((len >> (8 * b)) & 0xFF) as u8);
        }
    } else {
        return e.to_vec();
    }

    h.extend_from_slice(&e[13..]);
    h
}

/// Where a tile's new element goes (C++ `write_tiles`'s `Job::where`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Where {
    /// its slot in the chunk list
    Slot,
    /// the record a stub in its slot names
    Record,
    /// a new record after the document, a stub in the slot
    NewRecord,
}

/// One tile's job (C++ `write_tiles`'s `Job`).
struct Job {
    c: u64,
    e: Vec<u8>,
    /// the slot's start and size
    slot_at: usize,
    slot: usize,
    /// where `e` is written, and the bytes there
    at: usize,
    room: usize,
    where_: Where,
    same: bool,
}

impl ChunkedArray {
    /// Read the region `[lo, hi)` (0-based, in `_ArraySize_` coordinates): only
    /// the chunks the region meets are parsed and decompressed, the values an
    /// update moved after the document read through their records
    /// (C++ `ChunkedArray::read`).
    ///
    /// # Errors
    ///
    /// [`Error::bad`](crate::error::Error) when the array is not open, the
    /// region is outside it, or a chunk is damaged; as [`jdata::decode_region`]
    /// when a chunk does not decode.
    pub fn read(&self, lo: &[u64], hi: &[u64]) -> Result<Value> {
        let d = self
            .d
            .as_ref()
            .ok_or_else(|| Error::bad("jdai: the chunked array is not open"))?;

        let fetch = |c: u64| -> Result<Value> {
            if c as usize >= d.off.len() {
                return Err(Error::bad(
                    "jdata: the number of chunks does not match _ArrayChunks_",
                ));
            }

            let mut at = d.z0 + d.off[c as usize] as usize;

            while at < d.z1 && d.p[at] == b'N' {
                at += 1;
            }

            let (el, _) = bjdata::parse_at(&d.p[at..d.z1], &d.lo.binary)?;

            if let Some(k) = replace::stub_ref(&el)? {
                let here = mmap::mmap_item(&d.zpath, c);
                match replace::replacement(Format::Bjdata, &d.p, &d.roots, k, &here, &d.lo) {
                    Some(r) => Ok(r),
                    None => Err(Error::bad(format!(
                        "jdata: the _DataReplace_ at {here} names no record replacing it"
                    ))),
                }
            } else {
                Ok(el)
            }
        };

        jdata::decode_region(&d.annot, lo, hi, &d.lo.jdata, Some(&fetch))?
            .ok_or_else(|| Error::bad("jdai: not an array stored in N-D tiles"))
    }

    /// Rewrite the tiles of a box of whole tiles in place: `box` (in
    /// `_ArraySize_` coordinates, its dimensions the box's) holds the new
    /// values from `blo`. Each tile is compressed as stored and written into
    /// its slot (its old chunk and the slack after it), the rest of the slot
    /// filled with no-ops; tiles whose chunk is unchanged are not written. A
    /// new chunk that does not fit its slot is appended after the document as a
    /// replacement record (JData `_DataReplace_`), its slot holding a stub that
    /// names it; nothing is written, and `false` returned, when not even the
    /// stub fits a slot. The index does not change, and the table only its
    /// `ReferenceFileBytes`. The file is written; reopen before reading again.
    /// `written`: the number of chunks written (C++ `ChunkedArray::write_tiles`).
    ///
    /// # Errors
    ///
    /// [`Error::bad`](crate::error::Error) when the array is not open or the box
    /// is not made of whole tiles; [`Error::Io`](crate::error::Error) when the
    /// file cannot be written; as [`zmat::compress`] when a tile does not
    /// compress.
    pub fn write_tiles(
        &mut self,
        blo: &[u64],
        box0: &NdArray,
        o: &EncodeOptions,
    ) -> Result<(bool, usize)> {
        let Some(d) = self.d.as_ref() else {
            return Err(Error::bad("jdai: the chunked array is not open"));
        };

        let r = tiles_write(d, blo, box0, o)?;

        if r.0 {
            self.d = None; // the file no longer matches what was read
        }

        Ok(r)
    }
}

/// The body of [`ChunkedArray::write_tiles`] (C++ `ChunkedArray::write_tiles`):
/// the box's tiles become chunk elements, each written into its slot (or a
/// record, or a new record behind a stub), the records first, then the chunks
/// and stubs in their places, then the table.
fn tiles_write(d: &Impl, blo: &[u64], box0: &NdArray, o: &EncodeOptions) -> Result<(bool, usize)> {
    if d.big
        || d.method.is_empty()
        || d.method.contains(',')
        || box0.complex != d.cpx
        || box0.dtype != d.dt
        || blo.len() != d.size.len()
        || box0.dims.len() != d.size.len()
    {
        return Ok((false, 0));
    }

    let nd = d.size.len();

    for ((&sz, &bl), (&dim, &cs)) in d
        .size
        .iter()
        .zip(blo.iter())
        .zip(box0.dims.iter().zip(d.cs.iter()))
    {
        let e = sz.min(bl + dim);

        if !bl.is_multiple_of(cs) || bl + dim != e || (e != sz && !dim.is_multiple_of(cs)) {
            return Err(Error::bad("jdai: write_tiles needs a box of whole tiles"));
        }
    }

    // the box in the stored order
    let mut box1 = box0.clone();
    let want = if d.colmajor {
        Order::ColMajor
    } else {
        Order::RowMajor
    };

    if !box1.order_free() && box1.order != want {
        box1 = box1.to_order(want);
    }

    let es = d.dt.size();
    let planes = if d.cpx { 2 } else { 1 };
    let src: &[u8] = box1.bytes();

    let mut full = d.size.clone();
    let mut cs = d.cs.clone();
    let mut bdims = box1.dims.clone();
    let mut b0 = blo.to_vec();

    if d.colmajor {
        full.reverse();
        cs.reverse();
        bdims.reverse();
        b0.reverse();
    }

    let g = Grid::new(&full, &cs, es, planes)?;
    let gb = Grid::new(&bdims, &cs, es, planes)?;

    if d.off.len() != g.ntiles {
        return Ok((false, 0));
    }

    // each tile of the box: its new chunk element, and where it goes: its
    // slot; or, for a chunk moved by an earlier update, its record; or a new
    // record after the document, with a stub in the slot
    let mut jobs: Vec<Job> = Vec::with_capacity(gb.ntiles);

    for t in 0..gb.ntiles {
        let (o0, _ext) = gb.tile(t as u64);
        let mut c = 0u64;

        for k in 0..nd {
            c = c * g.count[k] + (o0[k] + b0[k]) / cs[k];
        }

        let mut tile = vec![0u8; gb.tile_numel(t as u64) as usize * es * planes];

        if d.cpx {
            gb.gather_pairs(t as u64, src, &mut tile);
        } else {
            gb.gather(t as u64, src, &mut tile);
        }

        let e = chunk_element(d, &tile, es, planes, o)?;
        let slot_at = d.z0 + d.off[c as usize] as usize;
        let slot = (if c + 1 < d.off.len() as u64 {
            d.off[(c + 1) as usize]
        } else {
            d.end
        }) as usize
            - d.off[c as usize] as usize;
        let mut at = slot_at;
        let mut room = slot;
        let mut where_ = Where::Slot;

        // the chunk there now: a stub names the record holding it
        let q = skip_noops(&d.p, slot_at, slot_at + slot);
        let mut k = 0u64;
        let mut stub = false;

        if q < slot_at + slot && *d.p.get(q).unwrap_or(&b'N') == b'{' {
            if let Ok((v, _)) = bjdata::parse_at(&d.p[q..slot_at + slot], &d.lo.binary) {
                k = replace::stub_ref(&v)?.unwrap_or(0);
                stub = true;
            }
        }

        if stub {
            let pre = replace::record_prefix(&mmap::mmap_item(&d.zpath, c), false);

            if k == 0 || k as usize > d.roots.span.len() {
                return Err(Error::bad(format!(
                    "jdata: a _DataReplace_ in {} names no record",
                    d.zpath
                )));
            }

            let (rs, re) = d.roots.span[k as usize - 1];

            if re - rs < pre.len() + 1
                || &d.p[rs..rs + pre.len()] != pre.as_slice()
                || d.p[re - 1] != b'}'
            {
                return Err(Error::bad(format!(
                    "jdata: the record a _DataReplace_ in {} names does not replace it",
                    d.zpath
                )));
            }

            at = rs + pre.len();
            room = re - 1 - at;
            where_ = Where::Record;
        }

        let mut e = e;

        if e.len() > room {
            e = compact_element(&e);
        }

        if e.len() > room {
            where_ = Where::NewRecord; // moved out: a new record, a stub in the slot
        }

        let same = where_ != Where::NewRecord
            && d.p.len() >= at + e.len()
            && &d.p[at..at + e.len()] == e.as_slice()
            && (e.len() == room || *d.p.get(at + e.len()).unwrap_or(&b'N') == b'N');

        jobs.push(Job {
            c,
            e,
            slot_at,
            slot,
            at,
            room,
            where_,
            same,
        });
    }

    // the new records, numbered after the roots there are; their stubs must
    // fit the slots
    let mut next = d.roots.span.len() as u64;
    let mut tail: Vec<u8> = Vec::new();
    let mut stubs: Vec<(usize, Vec<u8>)> = Vec::new();

    for (t, j) in jobs.iter().enumerate() {
        if j.where_ != Where::NewRecord {
            continue;
        }

        next += 1;
        let stub = replace::stub_bytes(next, false);

        if stub.len() > j.slot {
            return Ok((false, 0)); // no room even for a stub: nothing written
        }

        tail.extend_from_slice(&replace::record_prefix(
            &mmap::mmap_item(&d.zpath, j.c),
            false,
        ));
        tail.extend_from_slice(&j.e);
        tail.extend(std::iter::repeat_n(b'N', (64).max(j.e.len() / 16))); // room to grow in its record
        tail.push(b'}');
        stubs.push((t, stub));
    }

    // the table: the file's new size (its numbers are of fixed width, so it
    // keeps its size)
    let mut tb: Vec<u8> = Vec::new();

    if !tail.is_empty() {
        let mut nt = d.table.clone();

        for m in nt.meta.iter_mut() {
            if m.0 == "ReferenceFileBytes" {
                m.1 = Value::uinteger(d.p.len() as u64 + tail.len() as u64, DType::UInt64);
            }
        }

        tb = mmap::table_bytes(&nt, false)?;

        if tb.len() != d.tsize {
            return Ok((false, 0));
        }
    }

    // the file with the records, the chunks and stubs, and the table in place
    let mut out = d.p.clone();

    if !tail.is_empty() {
        out.extend_from_slice(&tail);
    }

    let mut w = 0;

    for j in jobs.iter() {
        if j.where_ == Where::NewRecord || j.same {
            continue;
        }

        let mut b = j.e.clone();
        b.extend(std::iter::repeat_n(b'N', j.room - j.e.len()));

        if out.len() < j.at + b.len() {
            out.resize(j.at + b.len(), b'N');
        }

        out[j.at..j.at + b.len()].copy_from_slice(&b);
        w += 1;
    }

    for (t, stub) in stubs.iter() {
        let j = &jobs[*t];
        let mut b = stub.clone();
        b.extend(std::iter::repeat_n(b'N', j.slot - b.len()));

        if out.len() < j.slot_at + b.len() {
            out.resize(j.slot_at + b.len(), b'N');
        }

        out[j.slot_at..j.slot_at + b.len()].copy_from_slice(&b);
        w += 1;
    }

    if !tb.is_empty() {
        if out.len() < d.tstart + tb.len() {
            out.resize(d.tstart + tb.len(), b'N');
        }

        out[d.tstart..d.tstart + tb.len()].copy_from_slice(&tb);
    }

    crate::api::write_pieces(&d.path, &[&out])?;
    Ok((true, w))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grid_counts_the_tiles() {
        let g = Grid::new(&[10, 6], &[4, 3], 8, 1).unwrap();
        assert_eq!(g.count, vec![3, 2]);
        assert_eq!(g.ntiles, 6);
        assert_eq!(g.numel(), 60);

        // a shape with fewer entries takes the full extent
        let g = Grid::new(&[10, 6], &[4], 8, 1).unwrap();
        assert_eq!(g.cs, vec![4, 6]);
        assert_eq!(g.count, vec![3, 1]);
        assert_eq!(g.ntiles, 3);
        assert!(g.contiguous(0));
    }

    #[test]
    fn a_shape_with_more_dimensions_or_a_zero_is_an_error() {
        let e = Grid::new(&[4], &[2, 2], 1, 1).expect_err("too many");
        assert_eq!(
            e.to_string(),
            "_ArrayChunks_ has more dimensions than the array"
        );
        let e = Grid::new(&[4], &[0], 1, 1).expect_err("a zero");
        assert_eq!(e.to_string(), "_ArrayChunks_ holds a zero");
    }

    #[test]
    fn tiles_have_their_origins_and_extents() {
        let g = Grid::new(&[5, 4], &[2, 2], 1, 1).unwrap();
        // grid order: the last dimension is fastest
        let (o, e) = g.tile(0);
        assert_eq!(o, vec![0, 0]);
        assert_eq!(e, vec![2, 2]);
        let (o, _) = g.tile(1);
        assert_eq!(o, vec![0, 2]);
        let (o, _) = g.tile(2);
        assert_eq!(o, vec![2, 0]);
        // the edge tiles are clamped to the array
        let (_, e) = g.tile(5);
        assert_eq!(e, vec![1, 2]);
        assert_eq!(g.tile_numel(5), 2);
        assert_eq!(g.first(2), 8); // row 2, column 0
    }

    #[test]
    fn scatter_and_gather_are_each_other() {
        // a 4x3 array of u16, tiles of 2x2: fill the whole, gather a tile,
        // scatter it back into a fresh buffer, and compare
        let g = Grid::new(&[4, 3], &[2, 2], 2, 1).unwrap();
        let whole: Vec<u8> = (0..12u16).flat_map(|v| v.to_le_bytes()).collect();

        let mut tile = vec![0u8; 4 * 2 * 2]; // room for 2x2 elements, 2 bytes each
        g.gather(1, &whole, &mut tile); // tile 1: origin (0, 2), extent (2, 1)
                                        // dims [4,3], row-major: element (r, c) = r*3 + c; the tile holds
                                        // (0,2)=2 and (1,2)=5, one element per row
        assert_eq!(u16::from_le_bytes(tile[0..2].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(tile[2..4].try_into().unwrap()), 5);

        let mut back = vec![0u8; 12 * 2];
        g.scatter(1, &tile, &mut back);
        assert_eq!(u16::from_le_bytes(back[4..6].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(back[10..12].try_into().unwrap()), 5);
    }

    #[test]
    fn contiguous_tiles_follow_one_another() {
        // every tile shape of small arrays: contiguous says what the offsets do
        for full in [
            vec![7u64],
            vec![4, 6],
            vec![1, 6],
            vec![3, 1, 5],
            vec![2, 3, 4],
        ] {
            let shapes: u64 = full.iter().product();

            for s in 0..shapes {
                let mut r = s;
                let cs: Vec<u64> = full
                    .iter()
                    .map(|&f| {
                        let c = r % f + 1;
                        r /= f;
                        c
                    })
                    .collect();
                let g = Grid::new(&full, &cs, 1, 1).unwrap();
                let whole: Vec<u8> = (0..g.numel() as u8).collect();
                let mut at = 0u64;
                let mut runs = true;

                for c in 0..g.ntiles as u64 {
                    let n = g.tile_numel(c);
                    let mut t = vec![0u8; n as usize];
                    g.gather(c, &whole, &mut t);
                    runs &= g.first(c) == at && t[..] == whole[at as usize..(at + n) as usize];
                    at += n;
                }

                assert!(!g.contiguous(0) || runs, "{full:?} {cs:?}");
            }
        }

        let g = |full: &[u64], cs: &[u64]| Grid::new(full, cs, 1, 1).unwrap().contiguous(0);
        assert!(g(&[10], &[3]) && g(&[10, 4], &[3, 4]) && g(&[3, 10], &[1, 4]));
        assert!(g(&[2, 10, 4], &[1, 3, 4]) && g(&[1, 10], &[1, 3]));
        assert!(!g(&[10, 4], &[3, 2]) && !g(&[4, 10], &[2, 5]));
    }

    #[test]
    fn scatter_moves_every_element_once() {
        // tiles of 1x1 over a 3x2 array: every element lands where it belongs
        let g = Grid::new(&[3, 2], &[1, 1], 4, 1).unwrap();
        assert_eq!(g.ntiles, 6);
        let mut whole = vec![0u8; 6 * 4];

        for c in 0..g.ntiles as u64 {
            let (o, _) = g.tile(c);
            let off = (o[0] * 2 + o[1]) as usize * 4;
            whole[off..off + 4].copy_from_slice(&(c as u32).to_le_bytes());
        }

        // gather tile 4 (origin (2, 0)) and check it is element 4
        let mut tile = vec![0u8; 4];
        g.gather(4, &whole, &mut tile);
        let mut arr = [0u8; 4];
        arr.copy_from_slice(&tile);
        assert_eq!(u32::from_le_bytes(arr), 4);

        // scattering every tile back restores the whole: each element moved
        // exactly once, to where it belongs
        let mut back = vec![0u8; 6 * 4];
        for c in 0..g.ntiles as u64 {
            let mut t = vec![0u8; 4];
            g.gather(c, &whole, &mut t);
            g.scatter(c, &t, &mut back);
        }

        assert_eq!(back, whole);
    }

    #[test]
    fn meeting_lists_the_tiles_a_region_touches() {
        let g = Grid::new(&[10, 10], &[4, 4], 1, 1).unwrap();
        // region rows 3..7, columns 0..10: tiles (0..2, 0..3)
        let m = g.meeting(&[3, 0], &[7, 10]);
        assert_eq!(m.len(), 6);
        assert!(m.contains(&0) && m.contains(&5));

        // an empty region meets nothing
        assert!(g.meeting(&[2, 2], &[2, 5]).is_empty());
        // the whole array meets every tile
        assert_eq!(g.meeting(&[0, 0], &[10, 10]).len(), g.ntiles);
    }

    #[test]
    fn to_region_copies_the_intersection() {
        // a 4x4 array, tiles of 2x2; region rows 1..4, columns 1..3 takes
        // parts of tiles 0, 1, 2, 3
        let g = Grid::new(&[4, 4], &[2, 2], 4, 1).unwrap();
        let whole: Vec<u8> = (0..16u32).flat_map(|v| v.to_le_bytes()).collect();

        let lo = [1u64, 1];
        let hi = [4u64, 3];
        let rn = 3 * 2;
        let mut out = vec![0u8; rn as usize * 4];

        for c in g.meeting(&lo, &hi) {
            let tn = g.tile_numel(c) as usize;
            let mut tile = vec![0u8; tn * 4];
            g.gather(c, &whole, &mut tile);
            g.to_region(c, &tile, &lo, &hi, &mut out);
        }

        // region (r, c) for r in 1..4, c in 1..3 is element r*4 + c
        for r in 1..4u32 {
            for c in 1..3u32 {
                let at = ((r - 1) * 2 + (c - 1)) as usize * 4;
                assert_eq!(
                    u32::from_le_bytes(out[at..at + 4].try_into().unwrap()),
                    r * 4 + c
                );
            }
        }
    }

    /// `put` and `gather_pairs` against element-by-element copies, over shapes,
    /// tiles and regions of one to four dimensions.
    #[test]
    fn put_places_tiles_in_regions_and_pairs() {
        let mut x = 88172645463325252u64;
        let mut rand = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };

        for _ in 0..400 {
            let nd = 1 + rand(4) as usize;
            let es = [1usize, 2, 4, 8, 16][rand(5) as usize];
            let full: Vec<u64> = (0..nd).map(|_| 1 + rand(9)).collect();
            let cs: Vec<u64> = (0..nd).map(|_| 1 + rand(9)).collect();
            let (mut lo, mut hi) = (vec![0; nd], full.clone());

            if rand(2) == 1 {
                for k in 0..nd {
                    lo[k] = rand(full[k]);
                    hi[k] = lo[k] + 1 + rand(full[k] - lo[k]);
                }
            }

            let planes = 1 + rand(2) as usize;
            let eb = es * planes;
            let g = Grid::new(&full, &cs, es, planes).unwrap();
            let n = g.numel() as usize;
            let whole: Vec<u8> = (0..n * eb).map(|_| rand(256) as u8).collect();
            let rdims: Vec<u64> = lo.iter().zip(&hi).map(|(a, b)| b - a).collect();
            let rn = rdims.iter().product::<u64>() as usize;
            let mut got = vec![0u8; rn * eb];

            {
                let out = Strips::new(&mut got, &rdims);

                for c in g.meeting(&lo, &hi) {
                    let mut tile = vec![0u8; g.tile_numel(c) as usize * eb];

                    if planes == 2 {
                        g.gather_pairs(c, &whole, &mut tile);
                    } else {
                        g.gather(c, &whole, &mut tile);
                    }

                    g.put(c, &tile, &lo, &hi, &out);
                }
            }

            let mut want = Vec::with_capacity(got.len());

            for k in 0..rn {
                let (mut r, mut at, mut stride) = (k as u64, 0, 1);

                for d in (0..nd).rev() {
                    at += (lo[d] + r % rdims[d]) * stride;
                    r /= rdims[d];
                    stride *= full[d];
                }

                want.extend_from_slice(&whole[at as usize * eb..(at as usize + 1) * eb]);
            }

            assert!(got == want, "{full:?} {cs:?} {lo:?} {hi:?} {es} {planes}");
        }
    }

    #[test]
    fn a_complex_grid_copies_both_planes() {
        // 2x2 complex f64: tiles of 1x2, two planes
        let g = Grid::new(&[2, 2], &[1, 2], 8, 2).unwrap();
        assert_eq!(g.ntiles, 2);

        // whole: plane 0 = [1, 2, 3, 4], plane 1 = [5, 6, 7, 8]
        let mut whole = vec![0u8; 8 * 4 * 2];
        for k in 0..4 {
            whole[k * 8..k * 8 + 8].copy_from_slice(&((k + 1) as f64).to_le_bytes());
            whole[(4 + k) * 8..(4 + k) * 8 + 8].copy_from_slice(&((k + 5) as f64).to_le_bytes());
        }

        // tile 0 is row 0 (elements 0, 1): gather, check
        let mut tile = vec![0u8; 2 * 8 * 2];
        g.gather(0, &whole, &mut tile);
        assert_eq!(f64::from_le_bytes(tile[0..8].try_into().unwrap()), 1.0);
        assert_eq!(f64::from_le_bytes(tile[16..24].try_into().unwrap()), 5.0);

        // scatter every tile back: the whole array returns unchanged
        let mut back = vec![0u8; 4 * 8 * 2];
        for c in 0..g.ntiles as u64 {
            let tn = g.tile_numel(c) as usize;
            let mut t = vec![0u8; tn * 8 * 2];
            g.gather(c, &whole, &mut t);
            g.scatter(c, &t, &mut back);
        }
        assert_eq!(back, whole);
    }
}
