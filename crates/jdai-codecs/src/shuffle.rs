// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The byte shuffle filters of jdai's `deflate.cpp`: a transpose that puts
//! the same byte of every element together (so a DEFLATE window sees runs of
//! like bytes), used by the zlib/gzip paths with `zlib_decompress_into`.
//!
//! `count` elements of `es` bytes: shuffling moves byte `b` of element `i`
//! from `src[i*es + b]` to `dst[b*count + i]`; unshuffling reverses it. The
//! C++ does the common sizes (2, 4 and 8) with SSE2 or NEON byte transposes;
//! here they go through log2(`es`) passes that take two streams of bytes in
//! turn into one, or one apart into two: loops LLVM turns into the same
//! instructions, without `unsafe`. Each pass works on a few KiB, which stay
//! in the nearest cache.

/// The elements worked on at a time.
const RUN: usize = 512;
/// Room for that many elements of 8 bytes.
const ROOM: usize = RUN * 8;

/// The bytes of `a` and `b` taken in turn into `out`.
#[inline]
fn zip(a: &[u8], b: &[u8], out: &mut [u8]) {
    for ((o, &x), &y) in out.chunks_exact_mut(2).zip(a).zip(b) {
        o.copy_from_slice(&[x, y]);
    }
}

/// The bytes of `x` in turn into `a` and `b`.
#[inline]
fn unzip(x: &[u8], a: &mut [u8], b: &mut [u8]) {
    // two loops: each is a narrowing of 16-bit words, which LLVM vectorizes
    for (p, o) in a.iter_mut().zip(x.chunks_exact(2)) {
        *p = u16::from_le_bytes([o[0], o[1]]) as u8;
    }
    for (p, o) in b.iter_mut().zip(x.chunks_exact(2)) {
        *p = (u16::from_le_bytes([o[0], o[1]]) >> 8) as u8;
    }
}

/// Zip stream `k` of the `2 * half` streams in `x` with stream `k + half`, for
/// every `k`: `half` streams, each twice as long.
#[inline]
fn zip_halves(x: &[u8], out: &mut [u8], half: usize) {
    let (a, b) = x.split_at(x.len() / 2);
    let n = a.len() / half;
    for ((a, b), o) in a
        .chunks_exact(n)
        .zip(b.chunks_exact(n))
        .zip(out.chunks_exact_mut(2 * n))
    {
        zip(a, b, o);
    }
}

/// The reverse of [`zip_halves`]: each of the `half` streams in `x` apart into
/// streams `k` and `k + half`.
#[inline]
fn unzip_halves(x: &[u8], out: &mut [u8], half: usize) {
    let (a, b) = out.split_at_mut(x.len() / 2);
    let n = a.len() / half;
    for ((a, b), x) in a
        .chunks_exact_mut(n)
        .zip(b.chunks_exact_mut(n))
        .zip(x.chunks_exact(2 * n))
    {
        unzip(x, a, b);
    }
}

/// Shuffle the whole runs of [`RUN`] elements; returns how many elements.
fn shuffle_runs(src: &[u8], dst: &mut [u8], count: usize, es: usize) -> usize {
    let n = RUN * es;
    let half = es / 2;
    let (mut x, mut y) = ([0u8; ROOM], [0u8; ROOM]);
    let (x, y) = (&mut x[..n], &mut y[..n]);
    // the planes of the low and of the high half of each element
    let (low, high) = dst.split_at_mut(half * count);
    for (r, block) in src.chunks_exact(n).enumerate() {
        // the passes of the unshuffle backwards: apart, half by half
        let last: &[u8] = match es {
            2 => block,
            4 => {
                unzip_halves(block, y, 1);
                y
            }
            _ => {
                unzip_halves(block, x, 1);
                unzip_halves(x, y, 2);
                y
            }
        };
        for (k, two) in last.chunks_exact(2 * RUN).enumerate() {
            let at = k * count + r * RUN;
            unzip(two, &mut low[at..at + RUN], &mut high[at..at + RUN]);
        }
    }
    count / RUN * RUN
}

/// Unshuffle the whole runs of [`RUN`] elements of `dst`; returns how many
/// elements.
fn unshuffle_runs<'a>(plane: &impl Fn(usize) -> &'a [u8], dst: &mut [u8], es: usize) -> usize {
    let n = RUN * es;
    let half = es / 2;
    let (mut x, mut y) = ([0u8; ROOM], [0u8; ROOM]);
    let (x, y) = (&mut x[..n], &mut y[..n]);
    for (r, block) in dst.chunks_exact_mut(n).enumerate() {
        let at = r * RUN..r * RUN + RUN;
        // plane k with plane k + half
        let first = |out: &mut [u8]| {
            for (k, o) in out.chunks_exact_mut(2 * RUN).enumerate() {
                zip(&plane(k)[at.clone()], &plane(k + half)[at.clone()], o);
            }
        };
        match es {
            2 => first(block),
            4 => {
                first(y);
                zip_halves(y, block, 1);
            }
            _ => {
                first(y);
                zip_halves(y, x, 2);
                zip_halves(x, block, 1);
            }
        }
    }
    dst.len() / n * RUN
}

/// Byte-shuffle `count` elements of `es` bytes: `src` and `dst` are both
/// `count * es` bytes (they must not overlap).
pub fn shuffle_bytes(src: &[u8], dst: &mut [u8], count: usize, es: usize) {
    assert_eq!(src.len(), count * es, "shuffle source size");
    assert_eq!(dst.len(), count * es, "shuffle destination size");
    assert!(es > 0, "element size");
    if es == 1 {
        dst.copy_from_slice(src);
        return;
    }
    let done = match es {
        2 | 4 | 8 => shuffle_runs(src, dst, count, es),
        _ => 0,
    };
    for b in 0..es {
        let plane = &mut dst[b * count..b * count + count];
        for (i, slot) in plane.iter_mut().enumerate().skip(done) {
            *slot = src[i * es + b];
        }
    }
}

/// Reverse [`shuffle_bytes`]: `src` and `dst` are both `count * es` bytes.
pub fn unshuffle_bytes(src: &[u8], dst: &mut [u8], count: usize, es: usize) {
    assert_eq!(src.len(), count * es, "unshuffle source size");
    assert_eq!(dst.len(), count * es, "unshuffle destination size");
    assert!(es > 0, "element size");
    unshuffle_from(|b| &src[b * count..b * count + count], dst, es);
}

/// Unshuffle `run` elements from their byte planes: byte `b` of element `u`
/// comes from `planes[b][u]` (the C++'s `unshuffle_run`, the building block
/// of the fused decode-into-place path).
pub fn unshuffle_planes(planes: &[&[u8]], dst: &mut [u8], run: usize, es: usize) {
    assert_eq!(planes.len(), es, "plane count");
    assert_eq!(dst.len(), run * es, "unshuffle destination size");
    for p in planes {
        assert!(p.len() >= run, "plane too short");
    }
    unshuffle_from(|b| planes[b], dst, es);
}

/// Unshuffle into all of `dst`; `plane(b)` holds byte `b` of every element.
fn unshuffle_from<'a>(plane: impl Fn(usize) -> &'a [u8], dst: &mut [u8], es: usize) {
    if es == 1 {
        let n = dst.len();
        dst.copy_from_slice(&plane(0)[..n]);
        return;
    }
    let done = match es {
        2 | 4 | 8 => unshuffle_runs(&plane, dst, es),
        _ => 0,
    };
    for b in 0..es {
        let p = plane(b);
        for (u, out) in dst.chunks_exact_mut(es).enumerate().skip(done) {
            out[b] = p[u];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_all_sizes() {
        for es in [1usize, 2, 4, 8, 3, 5, 16] {
            for count in [0usize, 1, 7, 256, 511, 512, 513, 1700] {
                let data: Vec<u8> = (0..count * es).map(|i| (i * 37 + 11) as u8).collect();
                let mut sh = vec![0u8; count * es];
                shuffle_bytes(&data, &mut sh, count, es);
                let mut back = vec![0u8; count * es];
                unshuffle_bytes(&sh, &mut back, count, es);
                assert_eq!(back, data, "es={} count={}", es, count);
            }
        }
    }

    #[test]
    fn shuffle_layout_is_plane_major() {
        // two f64s: plane b holds byte b of each element, in element order
        let a: f64 = 0.5;
        let b: f64 = 1.5;
        let data: Vec<u8> = a.to_le_bytes().into_iter().chain(b.to_le_bytes()).collect();
        let mut sh = vec![0u8; 16];
        shuffle_bytes(&data, &mut sh, 2, 8);
        // plane b holds byte b of element 0 then of element 1
        for b in 0..8 {
            assert_eq!(sh[b * 2], data[b]);
            assert_eq!(sh[b * 2 + 1], data[8 + b]);
        }
    }

    #[test]
    fn planes_match_unshuffle() {
        let es = 4;
        let count = 100;
        let data: Vec<u8> = (0..count * es).map(|i| (i % 251) as u8).collect();
        let mut sh = vec![0u8; count * es];
        shuffle_bytes(&data, &mut sh, count, es);
        let planes: Vec<&[u8]> = (0..es).map(|b| &sh[b * count..b * count + count]).collect();
        let mut back = vec![0u8; count * es];
        unshuffle_planes(&planes, &mut back, count, es);
        assert_eq!(back, data);
    }

    #[test]
    fn sizes_are_enforced() {
        let mut dst = vec![0u8; 8];
        let src = [0u8; 8];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            shuffle_bytes(&src, &mut dst, 3, 4)
        }));
        assert!(r.is_err());
    }
}
