// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The byte shuffle filters of jdai's `deflate.cpp`: a transpose that puts
//! the same byte of every element together (so a DEFLATE window sees runs of
//! like bytes), used by the zlib/gzip paths with `zlib_decompress_into`.
//!
//! `count` elements of `es` bytes: shuffling moves byte `b` of element `i`
//! from `src[i*es + b]` to `dst[b*count + i]`; unshuffling reverses it. The
//! C++ does the transpose with 8x16/4x16/2x16 SSE2 byte transposes on the
//! common sizes; this port is the scalar loop (LLVM vectorizes the gather
//! stores), with the same results.

/// Byte-shuffle `count` elements of `es` bytes: `src` and `dst` are both
/// `count * es` bytes (they must not overlap).
pub fn shuffle_bytes(src: &[u8], dst: &mut [u8], count: usize, es: usize) {
    assert_eq!(src.len(), count * es, "shuffle source size");
    assert_eq!(dst.len(), count * es, "shuffle destination size");
    assert!(es > 0, "element size");
    // one plane at a time: the gather reads stride `es`, the writes run; the
    // C++ splits element ranges across threads, which needs raw pointers —
    // the vectorization of the stores is where the speed is, not the split
    for b in 0..es {
        let plane = &mut dst[b * count..b * count + count];
        for (i, slot) in plane.iter_mut().enumerate() {
            *slot = src[i * es + b];
        }
    }
}

/// Reverse [`shuffle_bytes`]: `src` and `dst` are both `count * es` bytes.
pub fn unshuffle_bytes(src: &[u8], dst: &mut [u8], count: usize, es: usize) {
    assert_eq!(src.len(), count * es, "unshuffle source size");
    assert_eq!(dst.len(), count * es, "unshuffle destination size");
    assert!(es > 0, "element size");
    for (u, out) in dst.chunks_mut(es).enumerate() {
        for (b, slot) in out.iter_mut().enumerate() {
            *slot = src[b * count + u];
        }
    }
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
    for (u, out) in dst.chunks_mut(es).enumerate().take(run) {
        for (b, slot) in out.iter_mut().enumerate() {
            *slot = planes[b][u];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_all_sizes() {
        for es in [1usize, 2, 4, 8, 3, 5] {
            for count in [0usize, 1, 7, 256, 1000] {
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
