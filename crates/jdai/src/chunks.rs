// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The tile grid of chunked arrays (JData `_ArrayChunks_`, port of
//! `chunks.cpp`): the tiles of an array, and the copies between a tile's
//! buffer, the whole array and a region of it.
//!
//! Everything is in the array's storage order, taken as row-major (a
//! column-major array passes its dimensions reversed). A buffer holds `planes`
//! planes one after another (2 for complex arrays: the real parts, then the
//! imaginary parts), in the whole array and in each tile alike.

use crate::error::{Error, Result};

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
    /// array: all dimensions after the first taken whole.
    pub fn contiguous(&self, _c: u64) -> bool {
        (1..self.full.len()).all(|k| self.cs[k] == self.full[k])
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
