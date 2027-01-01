// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The literal and match copies of the LZ decoders (zstd and LZ4).

/// Copy `n` bytes of literals, 16 at a time: up to 15 bytes past `dst[n]`
/// are written when the slices have them (what follows is not decoded yet).
#[inline(always)]
pub(crate) fn wide_copy(dst: &mut [u8], src: &[u8], n: usize) {
    // most runs are this short: one branch, rarely taken
    if let (Some(d), Some(s)) = (dst.first_chunk_mut::<16>(), src.first_chunk::<16>()) {
        *d = *s;
        if n > 16 {
            wide_rest(dst, src, n);
        }
    } else {
        dst[..n].copy_from_slice(&src[..n]);
    }
}

/// Runs up to this size are copied 16 bytes at a time in line: calling
/// `memmove` costs more.
const SHORT: usize = 128;

/// [`wide_copy`] from the 16th byte on.
#[inline]
fn wide_rest(dst: &mut [u8], src: &[u8], n: usize) {
    let room = n.next_multiple_of(16);
    if n <= SHORT && room <= dst.len() && room <= src.len() {
        for (d, s) in dst[16..room]
            .chunks_exact_mut(16)
            .zip(src[16..room].chunks_exact(16))
        {
            d.copy_from_slice(s);
        }
    } else {
        dst[16..n].copy_from_slice(&src[16..n]);
    }
}

/// A match: `out[d..]` receives `ml` bytes from
/// `out[d - off..]` (the two ranges may overlap, and then repeat the `off`
/// bytes before `d`). Like [`wide_copy`], it may write up to 15 bytes more.
#[inline(always)]
pub(crate) fn match_copy(out: &mut [u8], d: usize, ml: usize, off: usize) {
    let s = d - off;
    if off >= 16 && d + 16 <= out.len() {
        out.copy_within(s..s + 16, d);
        if ml > 16 {
            let room = ml.next_multiple_of(16);
            if ml <= SHORT && d + room <= out.len() {
                // (each 16 bytes may repeat the 16 before them)
                let w = &mut out[s..d + room];
                for i in (16..room).step_by(16) {
                    w.copy_within(i..i + 16, off + i);
                }
            } else {
                match_rest(out, d, 16, ml, off);
            }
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
    if let (1..=15, Some(w)) = (off, out[s..].first_chunk::<16>()) {
        if d + ml + 16 <= out.len() {
            // a short period: 16 bytes of it, written at every multiple of it
            let mut p = u128::from_le_bytes(*w) & (u128::MAX >> (128 - 8 * off));
            let mut have = off;
            while have < 16 {
                p |= p << (8 * have);
                have *= 2;
            }
            let p = p.to_le_bytes();
            let step = 16 / off * off;
            let to = &mut out[d..d + ml + 16];
            let mut k = 0;
            while k < ml {
                to[k..k + 16].copy_from_slice(&p);
                k += step;
            }
            return;
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_repeat_what_is_before_them() {
        let seed: Vec<u8> = (0..200u32).map(|k| (k * 37 % 251) as u8).collect();
        for off in 1..=100 {
            for ml in (0..70).chain([127, 300, 5000, 20000]) {
                for spare in [0, 7, 40] {
                    let mut want = seed.clone();
                    for k in 0..ml {
                        want.push(want[200 + k - off]);
                    }
                    let mut out = seed.clone();
                    out.resize(200 + ml + spare, 0);
                    match_copy(&mut out, 200, ml, off);
                    assert!(out[..200 + ml] == want[..], "{off} {ml} {spare}");
                }
            }
        }
    }

    #[test]
    fn literals_are_copied_to_the_last_byte() {
        let src: Vec<u8> = (0..100).collect();
        for n in 0..=60 {
            for (a, b) in [(n, n), (n + 16, n), (n, n + 16), (100, 100)] {
                let mut out = vec![0u8; a];
                wide_copy(&mut out, &src[..b], n);
                assert_eq!(out[..n], src[..n]);
            }
        }
    }
}
