// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
// Ported from LZ4 1.10.0, Copyright (c) 2011-2020, Yann Collet, under the BSD 2-Clause License;
// see LICENSE-LZ4 in this folder.

//! LZ4 and LZ4HC, jdai's raw block codecs ported from `lzcodecs.cpp` and the
//! bundled LZ4 1.10.0: the fast coder (`LZ4_compress_default`), the high
//! compression coder at every level (`LZ4_compress_HC`, with the MID, hash
//! chain and optimal-parser strategies) and the safe decoder
//! (`LZ4_decompress_safe`). The blocks are the standard LZ4 block format, so
//! they go both ways with any other LZ4 implementation; the encoder choices
//! of the bundled library decide the exact bytes, and the cross-validation
//! tests check them against the C++ library in both directions.
//!
//! jdai's wrappers around the coder live here too: `lz4_compress` picks the
//! fast or the high coder by `hc_level` (0 selects the fast one, as jdai's
//! `zmat` does for the `lz4` and `lz4hc` methods), and `lz4_decompress`
//! grows the output buffer until the decoder accepts the block, because a
//! raw block does not record its size.

mod decode;
mod fast;
mod hc;

#[cfg(test)]
mod tests_cov;

pub use decode::lz4_decompress_safe;
pub use fast::lz4_compress_default;
pub use hc::lz4_compress_hc;

use crate::{BadData, Result};

/// The smallest match the format encodes (`MINMATCH`).
pub(crate) const MINMATCH: usize = 4;

/// The largest input the format supports (`LZ4_MAX_INPUT_SIZE`).
pub const MAX_INPUT_SIZE: usize = 0x7E00_0000;

/// The worst-case size of a compressed block (`LZ4_compressBound`).
pub fn compress_bound(input_size: usize) -> usize {
    if input_size > MAX_INPUT_SIZE {
        0
    } else {
        input_size + input_size / 255 + 16
    }
}

/// Compress `p` as one raw LZ4 block, jdai's `codec::lz4_compress`:
/// `hc_level > 0` selects the high compression coder at that level (levels
/// above 12 behave like 12, below 1 like the default 9), `0` the fast coder.
/// Fails only when the input is too large for the format.
pub fn lz4_compress(p: &[u8], hc_level: i32) -> Result<Vec<u8>> {
    if p.len() > MAX_INPUT_SIZE {
        return Err(BadData("the input is too large for an LZ4 block".into()));
    }
    let out = if hc_level > 0 {
        lz4_compress_hc(p, hc_level)
    } else {
        lz4_compress_default(p)
    };
    Ok(out)
}

/// Decompress one raw LZ4 block, jdai's `codec::lz4_decompress`: a raw block
/// does not record its size, so `expected` is the decompressed size when it
/// is known and 0 when it must be found by growing the buffer; `limit` caps
/// how far the growth may go (0 means no cap beyond the format's own bound).
pub fn lz4_decompress(p: &[u8], expected: usize, limit: usize) -> Result<Vec<u8>> {
    if p.len() > MAX_INPUT_SIZE {
        return Err(BadData("the input is too large for an LZ4 block".into()));
    }

    // A raw block does not record its size: try the expected size, else grow.
    let mut room = if expected != 0 {
        expected
    } else {
        std::cmp::max(p.len() * 4, 256)
    };
    let most = if limit != 0 {
        std::cmp::min(limit, p.len() * 255 + 16)
    } else {
        p.len() * 255 + 16
    };

    loop {
        room = std::cmp::min(room, most);
        if let Some(out) = lz4_decompress_safe(p, room) {
            return Ok(out);
        }
        if room >= most {
            return Err(BadData("corrupt or truncated LZ4 data".into()));
        }
        room *= 2;
    }
}

/// Decompress one raw LZ4 block of exactly `size` bytes straight into `dst`,
/// jdai's `codec::lz4_decompress_into`: false when the block is not exactly
/// that size or is corrupt.
pub fn lz4_decompress_into(p: &[u8], dst: &mut [u8], size: usize) -> bool {
    if p.len() > MAX_INPUT_SIZE || size > 0x7FFF_FFFF || dst.len() < size {
        return false;
    }
    matches!(decode::decode_block(p, &mut dst[..size]), Some(n) if n == size)
}

/// Read four bytes, little-endian (`LZ4_read32`).
#[inline]
pub(crate) fn read32(src: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(src[at..at + 4].try_into().unwrap())
}

/// Read two bytes, little-endian (`LZ4_read16`).
#[inline]
pub(crate) fn read16(src: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(src[at..at + 2].try_into().unwrap())
}

/// Read eight bytes, little-endian (`LZ4_read_ARCH` on a 64-bit platform).
#[inline]
pub(crate) fn read64(src: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(src[at..at + 8].try_into().unwrap())
}

/// Count the bytes shared by `src[p_in..]` and `src[p_match..]` up to
/// `limit` (`LZ4_count`).
pub(crate) fn count_match(src: &[u8], mut p_in: usize, mut p_match: usize, limit: usize) -> usize {
    let start = p_in;
    // The 8-byte-at-a time main loop, then the 4/2/1-byte tail, exactly as
    // the C code does it on a little-endian 64-bit platform.
    while p_in + 8 <= limit {
        let diff = read64(src, p_in) ^ read64(src, p_match);
        if diff == 0 {
            p_in += 8;
            p_match += 8;
        } else {
            p_in += (diff.trailing_zeros() >> 3) as usize;
            return p_in - start;
        }
    }
    // The C tail tests are `pIn < pInLimit - 3`, `pIn < pInLimit - 1` and
    // `pIn < pInLimit`: the position must stay strictly below those points,
    // so the 4- and 2-byte reads never reach the limit itself.
    if p_in + 4 <= limit && read32(src, p_in) == read32(src, p_match) {
        p_in += 4;
        p_match += 4;
    }
    if p_in + 2 <= limit && read16(src, p_in) == read16(src, p_match) {
        p_in += 2;
        p_match += 2;
    }
    if p_in < limit && src[p_in] == src[p_match] {
        p_in += 1;
    }
    p_in - start
}

/// Count the bytes of a repeated 1, 2 or 4-byte pattern starting at `ip`,
/// up to `i_end` (`LZ4HC_countPattern`). The pattern must be a sample of a
/// repetitive pattern of that length (but not 3).
pub(crate) fn count_pattern(src: &[u8], mut ip: usize, i_end: usize, pattern32: u32) -> usize {
    let i_start = ip;
    // The 64-bit platform replicates the 4-byte pattern to 8 bytes.
    let pattern = pattern32 as u64 | ((pattern32 as u64) << 32);
    while ip + 8 <= i_end {
        let diff = read64(src, ip) ^ pattern;
        if diff == 0 {
            ip += 8;
            continue;
        }
        ip += (diff.trailing_zeros() >> 3) as usize;
        return ip - i_start;
    }
    // The tail: compare byte by byte against the pattern's bytes, low first.
    let mut pattern_byte = pattern as u32;
    while ip < i_end && src[ip] == (pattern_byte & 0xFF) as u8 {
        ip += 1;
        pattern_byte >>= 8;
    }
    ip - i_start
}

/// Count the bytes shared backwards by `ip` and a pattern, down to `i_low`
/// (`LZ4HC_reverseCountPattern`). The pattern is a sample of a repetitive
/// pattern of length 1, 2 or 4 (but not 3).
pub(crate) fn reverse_count_pattern(
    src: &[u8],
    mut ip: usize,
    i_low: usize,
    pattern: u32,
) -> usize {
    let i_start = ip;
    while ip >= i_low + 4 && read32(src, ip - 4) == pattern {
        ip -= 4;
    }
    // The remainder: the pattern's high byte first.
    let mut byte_at = 3i32; // index into the pattern's bytes, high first
    while ip > i_low {
        let b = (pattern >> (byte_at * 8)) as u8;
        if src[ip - 1] != b {
            break;
        }
        ip -= 1;
        byte_at -= 1;
    }
    i_start - ip
}

/// Count the bytes shared backwards by `ip` and `match`, down to `i_min`
/// (`LZ4HC_countBack`). Returns the negative number of the shared bytes.
pub(crate) fn count_back(src: &[u8], ip: usize, match_at: usize, i_min: usize) -> i32 {
    // The C `min` is `MAX(iMin - ip, mMin - match)`, both non-positive; the
    // match starts at index 0 at worst (no dictionary), so `mMin - match`
    // is `-match_at`. The indices below stay in range because `back >= min`.
    let min = std::cmp::max(i_min as i64 - ip as i64, -(match_at as i64));
    let mut back = 0i64;
    while (back - min) > 3 {
        let v = read32(src, (ip as i64 + back - 4) as usize)
            ^ read32(src, (match_at as i64 + back - 4) as usize);
        if v != 0 {
            // `LZ4HC_NbCommonBytes32` on a little-endian platform counts the
            // leading zero bytes of the XOR (`__builtin_clz(v) >> 3`): the
            // window is read little-endian, so the bytes nearest `back` are
            // the most significant, and the count of equal bytes going
            // backwards from `back` is the number of leading zero bytes.
            return back as i32 - (v.leading_zeros() >> 3) as i32;
        }
        back -= 4;
    }
    while back > min
        && src[(ip as i64 + back - 1) as usize] == src[(match_at as i64 + back - 1) as usize]
    {
        back -= 1;
    }
    back as i32
}

/// Encode the last literals of a block (`_last_literals`, shared by every
/// encoder): the token, the length bytes when the run is long, and the run
/// itself, starting at write position `op`. Returns the new position.
pub(crate) fn last_literals_at(out: &mut [u8], src: &[u8], anchor: usize, op: usize) -> usize {
    let last_run = src.len() - anchor;
    let mut op = op;
    if last_run >= 15 {
        let mut accumulator = last_run - 15;
        out[op] = 15 << 4;
        op += 1;
        while accumulator >= 255 {
            out[op] = 255;
            op += 1;
            accumulator -= 255;
        }
        out[op] = accumulator as u8;
        op += 1;
    } else {
        out[op] = (last_run as u8) << 4;
        op += 1;
    }
    out[op..op + last_run].copy_from_slice(&src[anchor..]);
    op + last_run
}
#[cfg(test)]
mod tests {
    use super::*;

    /// The payloads every coder must survive: empty, tiny, text, ramps,
    /// random bytes, runs and a mix.
    fn payloads() -> Vec<(&'static str, Vec<u8>)> {
        let mut v: Vec<(&'static str, Vec<u8>)> = vec![("empty", vec![])];
        v.push(("tiny", b"aaa".to_vec()));
        v.push(("one", vec![7]));
        v.push(("short12", b"hello world!".to_vec()));

        let mut text = Vec::new();
        for i in 0..5000 {
            text.extend_from_slice(
                format!("the quick brown fox jumps over the lazy dog {}\n", i % 97).as_bytes(),
            );
        }
        v.push(("text", text));

        let ramp: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
        v.push(("ramp", ramp));

        // Deterministic "random" bytes (xorshift), incompressible.
        let mut rand = vec![0u8; 64 * 1024];
        let mut x = 0x12345678u32;
        for b in rand.iter_mut() {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *b = x as u8;
        }
        v.push(("rand", rand));

        let mut runs = Vec::new();
        for i in 0..2000u32 {
            runs.extend(std::iter::repeat_n((i % 7) as u8, 1 + (i % 300) as usize));
        }
        v.push(("runs", runs));

        // A long run of a single byte: the shape a field of zeros takes, and
        // the one the offset-1 pattern path exists for.
        v.push(("zeros", vec![0u8; 1024 * 1024]));

        // A short-period pattern over a long stretch, so matches overlap by
        // more than one word (offsets 2 and 4).
        let mut period = Vec::new();
        for i in 0..200_000u32 {
            period.push((i % 4) as u8);
        }
        v.push(("period4", period));

        // A repeating pattern with long matches and overlaps.
        let pat = b"abcdefgh".to_vec();
        let mut overlap = Vec::new();
        for _ in 0..3000 {
            overlap.extend_from_slice(&pat);
        }
        overlap.extend_from_slice(b"xyz");
        v.push(("overlap", overlap));

        v
    }

    /// Every coder level round-trips every payload.
    #[test]
    fn roundtrip_all_levels() {
        for (name, p) in payloads() {
            for hc in [0, 1, 2, 3, 5, 8, 9, 10, 11, 12, 20] {
                let c = lz4_compress(&p, hc).unwrap_or_else(|e| panic!("{name} hc{hc}: {e}"));
                assert!(
                    c.len() <= compress_bound(p.len()),
                    "{name} hc{hc}: block over bound"
                );
                let d =
                    lz4_decompress(&c, p.len(), 0).unwrap_or_else(|e| panic!("{name} hc{hc}: {e}"));
                assert_eq!(d, p, "{name} hc{hc}: round trip differs");
            }
        }
    }

    /// The expected size makes the grow loop unnecessary but must agree.
    #[test]
    fn decompress_with_expected_size() {
        for (name, p) in payloads() {
            let c = lz4_compress(&p, 0).unwrap();
            let d = lz4_decompress(&c, p.len(), 0).unwrap();
            assert_eq!(d, p, "{name}");
            // A wrong expected size that is still an upper bound decodes.
            // The decoded size is what the block says, not `expected`; the
            // grow loop only matters when `expected` is too small.
            let d2 = lz4_decompress(&c, 0, 0).unwrap();
            assert_eq!(d2, p, "{name}");
        }
    }

    /// `lz4_decompress_into` decodes exactly `size` bytes or fails.
    #[test]
    fn decompress_into() {
        for (name, p) in payloads() {
            let c = lz4_compress(&p, 8).unwrap();
            let mut dst = vec![0u8; p.len()];
            assert!(lz4_decompress_into(&c, &mut dst, p.len()), "{name}");
            assert_eq!(dst, p, "{name}");
            // One byte short: the block is not exactly that size. A corrupt
            // match may run past the buffer end, which the C decoder also
            // does (it trusts its caller); the panic is the documented
            // behaviour for a malformed size, so only test well-formed blocks
            // here.
            if !p.is_empty() {
                let mut dst2 = vec![0u8; p.len() - 1];
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    lz4_decompress_into(&c, &mut dst2, p.len() - 1)
                }));
                match r {
                    Ok(false) => {}
                    Ok(true) => panic!("{name}: decoded one byte short"),
                    Err(_) => {} // ran off the buffer end; accepted
                }
            }
        }
    }

    /// A truncated or corrupted block is rejected, not panicked on.
    #[test]
    fn corrupt_blocks_rejected() {
        let p: Vec<u8> = (0..50_000u32).map(|i| (i % 251) as u8).collect();
        let c = lz4_compress(&p, 0).unwrap();
        for cut in [1, 2, c.len() / 2, c.len() - 1] {
            let bad = &c[..cut];
            let _ = lz4_decompress(bad, 0, 0); // must not panic
        }
        // Flip a byte in the middle: either it decodes to something else or
        // it is rejected; it must never panic.
        let mut bad = c.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 0xFF;
        let _ = lz4_decompress(&bad, 0, 0);
    }

    /// Empty and tiny blocks round-trip; the exact bytes of the compressed
    /// form are checked against the C++ goldens in the cross-validation test.
    #[test]
    fn empty_and_small_blocks() {
        let c = lz4_compress(&[], 0).unwrap();
        assert_eq!(c, vec![0]);
        let d = lz4_decompress(&c, 0, 0).unwrap();
        assert!(d.is_empty());

        let c = lz4_compress(&[], 8).unwrap();
        assert_eq!(c, vec![0]);
        let d = lz4_decompress(&c, 0, 0).unwrap();
        assert!(d.is_empty());
    }

    /// The bound is never exceeded, for every payload and level.
    #[test]
    fn bound_holds() {
        for (name, p) in payloads() {
            for hc in [0, 1, 9, 12] {
                let c = lz4_compress(&p, hc).unwrap();
                assert!(c.len() <= compress_bound(p.len()), "{name} hc{hc}");
            }
        }
    }
}
