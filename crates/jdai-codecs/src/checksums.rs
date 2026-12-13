// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! CRC-32 (the zlib polynomial, slicing by 8) and Adler-32, with the combine
//! and parallel forms jdai's zlibmt layout uses.

/// The CRC-32 tables, slicing by 8 (as jdai's `CrcTables`): `t[0]` is the
/// byte table, `t[s][i]` folds `s + 1` bytes starting from state byte `i`.
fn crc_tables() -> &'static [[u32; 256]; 8] {
    static TABLES: std::sync::OnceLock<[[u32; 256]; 8]> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let mut t = [[0u32; 256]; 8];
        for (i, slot) in t[0].iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            *slot = c;
        }
        for i in 0..256usize {
            for s in 1..8 {
                let prev = t[s - 1][i];
                t[s][i] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            }
        }
        t
    })
}

/// The CRC-32 of `p` (the reflected IEEE polynomial, initial value and final
/// xor as zlib defines them); `crc` continues an earlier run. Eight bytes go
/// through the sliced tables at a time; the tail, one byte at a time.
pub fn crc32(p: &[u8], crc0: u32) -> u32 {
    let t = crc_tables();
    let mut crc = !crc0;
    let mut i = 0;
    while i + 8 <= p.len() {
        let a = crc ^ u32::from_le_bytes(p[i..i + 4].try_into().unwrap());
        let b = u32::from_le_bytes(p[i + 4..i + 8].try_into().unwrap());
        crc = t[7][(a & 0xFF) as usize]
            ^ t[6][((a >> 8) & 0xFF) as usize]
            ^ t[5][((a >> 16) & 0xFF) as usize]
            ^ t[4][(a >> 24) as usize]
            ^ t[3][(b & 0xFF) as usize]
            ^ t[2][((b >> 8) & 0xFF) as usize]
            ^ t[1][((b >> 16) & 0xFF) as usize]
            ^ t[0][(b >> 24) as usize];
        i += 8;
    }
    while i < p.len() {
        crc = t[0][(crc ^ p[i] as u32) as usize & 0xFF] ^ (crc >> 8);
        i += 1;
    }
    !crc
}

/// A small, obviously-correct CRC-32 used to check the fast path above.
/// The byte-at-a-time CRC-32, the test oracle for the sliced table version.
#[cfg(test)]
fn crc32_slow(p: &[u8], mut crc: u32) -> u32 {
    crc = !crc;
    for &b in p {
        crc = crc_tables()[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

/// The Adler-32 of `p` (initial value 1, as zlib defines them); `adler`
/// continues an earlier run. The two sums are reduced mod 65521 every 5552
/// bytes, the most that cannot overflow a `u32`.
pub fn adler32(p: &[u8], adler: u32) -> u32 {
    const BASE: u64 = 65521;
    // 32-byte blocks with per-lane sums (C++ adler32_blocks_avx2's scheme,
    // written so the compiler vectorizes it): after n blocks, lane i holds
    // va[i], the sum of its bytes, and vs[i], the sum of va[i] before each
    // block; then a gains sum(va), and b gains 32 n a + 32 sum(vs) +
    // sum((32 - i) va[i]). 173 blocks keep the lane sums far below 2^32.
    const BLOCKS: usize = 173;
    let mut a = (adler & 0xFFFF) as u64;
    let mut b = ((adler >> 16) & 0xFFFF) as u64;

    for chunk in p.chunks(BLOCKS * 32) {
        let blocks = chunk.chunks_exact(32);
        let tail = blocks.remainder();
        let n = blocks.len() as u64;

        if n > 0 {
            let mut va = [0u32; 32];
            let mut vs = [0u32; 32];

            for blk in blocks {
                let blk: &[u8; 32] = blk.try_into().expect("32-byte block");
                for i in 0..32 {
                    vs[i] += va[i];
                    va[i] += blk[i] as u32;
                }
            }

            let mut sa = 0u64;
            let mut ss = 0u64;
            let mut sw = 0u64;
            for i in 0..32 {
                sa += va[i] as u64;
                ss += vs[i] as u64;
                sw += (32 - i as u64) * va[i] as u64;
            }

            b = (b + 32 * n * a + 32 * ss + sw) % BASE;
            a = (a + sa) % BASE;
        }

        for &x in tail {
            a += x as u64;
            b += a;
        }

        a %= BASE;
        b %= BASE;
    }

    ((b as u32) << 16) | a as u32
}

/// The Adler-32 of X then Y from the sums of X and Y (`len2` is the length of
/// Y), as jdai's `adler32_combine` (and zlib's): with A, B the sums of X and
/// of Y, the combination is `A = A1 + A2 - 1` and
/// `B = B1 + B2 + len2 * (A1 - 1)`, modulo 65521. The `len2 * (A1 - 1)` term
/// is the running sum at the end of X that each byte of Y sees, less the one
/// each byte of Y counts for itself in B2.
pub fn adler32_combine(a1: u32, a2: u32, len2: usize) -> u32 {
    const BASE: u64 = 65521;
    let a1_ = (a1 & 0xFFFF) as u64;
    let b1 = ((a1 >> 16) & 0xFFFF) as u64;
    let a2_ = (a2 & 0xFFFF) as u64;
    let b2 = ((a2 >> 16) & 0xFFFF) as u64;
    let a = (a1_ + a2_ + BASE - 1) % BASE;
    let b = (b1 + b2 + (len2 as u64 % BASE) * ((a1_ + BASE - 1) % BASE)) % BASE;
    ((b as u32) << 16) | a as u32
}

/// The piece size [`adler32_parallel`] splits the input on (4 MiB, as jdai).
const PARALLEL_PIECE: usize = 4 * 1024 * 1024;

/// The Adler-32 of `p` over pieces of at least 4 MiB on `nthread` threads
/// (0: the machine's cores, at most 8, as jdai), the pieces combined with
/// [`adler32_combine`].
pub fn adler32_parallel(p: &[u8], nthread: usize) -> u32 {
    let nthread = if nthread == 0 {
        crate::parallel::threads()
    } else {
        nthread
    };
    if p.len() <= PARALLEL_PIECE || nthread <= 1 {
        return adler32(p, 1);
    }
    let npieces = p.len().div_ceil(PARALLEL_PIECE).min(nthread * 4);
    let piece = p.len().div_ceil(npieces);
    let pieces: Vec<&[u8]> = p.chunks(piece).collect();
    // the pieces' sums on at most nthread threads (pieces outnumber them)
    let mut sums = vec![0u32; pieces.len()];
    {
        let tasks: Vec<(&[u8], &mut u32)> = pieces.iter().copied().zip(sums.iter_mut()).collect();
        let per = tasks.len().div_ceil(nthread);
        let mut it = tasks.into_iter();
        std::thread::scope(|s| loop {
            let group: Vec<(&[u8], &mut u32)> = it.by_ref().take(per).collect();
            if group.is_empty() {
                break;
            }
            s.spawn(move || {
                for (part, sum) in group {
                    *sum = adler32(part, 1);
                }
            });
        });
    }
    let mut a = sums[0];
    for (k, &sum) in sums.iter().enumerate().skip(1) {
        a = adler32_combine(a, sum, pieces[k].len());
    }
    a
}

/// XXH64 (the published xxHash 64-bit algorithm), as jdai's zstd coder uses
/// it for frame content checksums.
pub fn xxh64(p: &[u8], seed: u64) -> u64 {
    const P1: u64 = 11400714785074694791;
    const P2: u64 = 14029467366897019727;
    const P3: u64 = 1609587929392839161;
    const P4: u64 = 9650029242287828579;
    const P5: u64 = 2870177450012600261;

    #[inline]
    fn rotl(x: u64, r: u32) -> u64 {
        (x << r) | (x >> (64 - r))
    }
    #[inline]
    fn round(acc: u64, input: u64) -> u64 {
        let acc = acc.wrapping_add(input.wrapping_mul(P2));
        rotl(acc, 31).wrapping_mul(P1)
    }
    #[inline]
    fn merge(mut acc: u64, v: u64) -> u64 {
        acc ^= round(0, v);
        acc.wrapping_mul(P1).wrapping_add(P4)
    }

    let mut i = 0usize;
    let left = p.len();
    let mut h;

    if left >= 32 {
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);

        while left - i >= 32 {
            v1 = round(v1, u64::from_le_bytes(p[i..i + 8].try_into().unwrap()));
            v2 = round(v2, u64::from_le_bytes(p[i + 8..i + 16].try_into().unwrap()));
            v3 = round(
                v3,
                u64::from_le_bytes(p[i + 16..i + 24].try_into().unwrap()),
            );
            v4 = round(
                v4,
                u64::from_le_bytes(p[i + 24..i + 32].try_into().unwrap()),
            );
            i += 32;
        }

        h = rotl(v1, 1)
            .wrapping_add(rotl(v2, 7))
            .wrapping_add(rotl(v3, 12))
            .wrapping_add(rotl(v4, 18));
        h = merge(h, v1);
        h = merge(h, v2);
        h = merge(h, v3);
        h = merge(h, v4);
    } else {
        h = seed.wrapping_add(P5);
    }

    h = h.wrapping_add(left as u64);

    while left - i >= 8 {
        h ^= round(0, u64::from_le_bytes(p[i..i + 8].try_into().unwrap()));
        h = rotl(h, 27).wrapping_mul(P1).wrapping_add(P4);
        i += 8;
    }

    if left - i >= 4 {
        h ^= u64::from(u32::from_le_bytes(p[i..i + 4].try_into().unwrap())).wrapping_mul(P1);
        h = rotl(h, 23).wrapping_mul(P2).wrapping_add(P3);
        i += 4;
    }

    while i < left {
        h ^= (p[i] as u64).wrapping_mul(P5);
        h = rotl(h, 11).wrapping_mul(P1);
        i += 1;
    }

    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^= h >> 32;
    h
}

/// The fast [`crc32`] must equal the byte-at-a-time one on every length.
#[cfg(test)]
fn crc32_check(p: &[u8], crc: u32) -> u32 {
    let fast = crc32(p, crc);
    let slow = crc32_slow(p, crc);
    assert_eq!(fast, slow, "crc32 fast path differs at len {}", p.len());
    fast
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxh64_known_vectors() {
        // the published xxHash test vectors (seed 0)
        assert_eq!(xxh64(b"", 0), 0xEF46DB3751D8E999);
        assert_eq!(xxh64(b"a", 0), 0xD24EC4F1A98C6E5B);
        assert_eq!(xxh64(b"abc", 0), 0x44BC2CF5AD770999);
    }

    #[test]
    fn xxh64_lengths_around_bounds() {
        // every length near the 4/8/32-byte boundaries must not panic
        for n in 0..70usize {
            let p: Vec<u8> = (0..n).map(|i| (i * 7 + 3) as u8).collect();
            let _ = xxh64(&p, 0);
        }
    }

    #[test]
    fn crc32_known_vectors() {
        // zlib's own test vectors
        assert_eq!(crc32(b"", 0), 0x0000_0000);
        assert_eq!(crc32(b"a", 0), 0xE8B7_BE43);
        assert_eq!(crc32(b"abc", 0), 0x3524_41C2);
        assert_eq!(crc32(b"123456789", 0), 0xCBF4_3926);
    }

    #[test]
    fn crc32_every_length_matches_slow() {
        let mut data = Vec::new();
        let mut x: u32 = 0x1234_5678;
        for _ in 0..64 {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            data.push((x >> 16) as u8);
        }
        for n in 0..=data.len() {
            crc32_check(&data[..n], 0);
            crc32_check(&data[..n], 0xDEAD_BEEF);
        }
    }

    #[test]
    fn crc32_long_matches_slow() {
        let data: Vec<u8> = (0..40_000u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 24) as u8)
            .collect();
        assert_eq!(crc32(&data, 0), crc32_slow(&data, 0));
        assert_eq!(crc32(&data, 0x1234), crc32_slow(&data, 0x1234));
    }

    #[test]
    fn crc32_continues() {
        let a = b"hello world";
        let full = crc32(a, 0);
        let part = crc32(&a[..5], 0);
        assert_eq!(crc32(&a[5..], part), full);
    }

    #[test]
    fn adler32_blocks_match_the_definition() {
        // the byte-at-a-time definition, reduced every byte
        fn naive(p: &[u8], adler: u32) -> u32 {
            let (mut a, mut b) = (adler & 0xFFFF, adler >> 16);
            for &x in p {
                a = (a + x as u32) % 65521;
                b = (b + a) % 65521;
            }
            (b << 16) | a
        }
        let mut x = 12345u32;
        let noise: Vec<u8> = (0..20000)
            .map(|_| {
                x = x.wrapping_mul(1103515245).wrapping_add(12345);
                (x >> 16) as u8
            })
            .collect();
        let ones = vec![0xFFu8; 20000]; // the largest sums
        for data in [&noise, &ones] {
            for n in [
                0, 1, 31, 32, 33, 64, 5535, 5536, 5537, 5552, 11072, 11073, 20000,
            ] {
                for start in [1u32, 0xFFF0_FFF0, 0x1234_5678] {
                    assert_eq!(
                        adler32(&data[..n], start),
                        naive(&data[..n], start),
                        "n={n}"
                    );
                }
            }
        }
    }

    #[test]
    fn adler32_known_vectors() {
        assert_eq!(adler32(b"", 1), 0x0000_0001);
        assert_eq!(adler32(b"W", 1), 0x0058_0058);
        assert_eq!(adler32(b"abc", 1), 0x024D_0127);
    }

    #[test]
    fn adler32_continues() {
        let a = b"The quick brown fox";
        let full = adler32(a, 1);
        let part = adler32(&a[..7], 1);
        assert_eq!(adler32(&a[7..], part), full);
    }

    #[test]
    fn adler32_combine_matches_whole() {
        let x = vec![7u8; 1000];
        let y = vec![9u8; 2500];
        let ax = adler32(&x, 1);
        let ay = adler32(&y, 1);
        assert_eq!(
            adler32_combine(ax, ay, y.len()),
            adler32(&[x.as_slice(), y.as_slice()].concat(), 1)
        );
    }

    #[test]
    fn adler32_parallel_matches_serial() {
        let data: Vec<u8> = (0..9_000_000u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 24) as u8)
            .collect();
        assert_eq!(adler32_parallel(&data, 1), adler32(&data, 1));
        assert_eq!(adler32_parallel(&data, 4), adler32(&data, 1));
    }
}
