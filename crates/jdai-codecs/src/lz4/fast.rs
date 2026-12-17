// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
// Ported from LZ4 1.10.0, Copyright (c) 2011-2020, Yann Collet, under the BSD 2-Clause License;
// see LICENSE-LZ4 in this folder.

//! The LZ4 fast compressor: `LZ4_compress_default` from the bundled
//! LZ4 1.10.0, ported instruction for instruction so the blocks come out
//! byte-identical. jdai calls it with acceleration 1 and a full
//! [`compress_bound`](super::compress_bound) output buffer, which is the
//! `notLimited` instantiation ported here; the dictionary, limited-output
//! and `byPtr` paths of the C original are not reachable from jdai's API
//! and are left out.

use super::{count_match, last_literals_at, read32, read64, MINMATCH};

/// The hash table of a fresh stream: 4096 slots for the 32-bit table.
const HASH_SIZE_U32: usize = 1 << 12;
/// The hash table of a small stream: 8192 slots for the 16-bit table.
const HASH_SIZE_U16: usize = 1 << 13;
/// Inputs below this many bytes use the 16-bit table (`LZ4_64Klimit`).
const K64_LIMIT: usize = 64 * 1024 + 11;
/// `LZ4_skipTrigger`: how fast the search skips over incompressible data.
const SKIP_TRIGGER: u32 = 6;
/// The largest offset the format can encode.
const DISTANCE_MAX: u32 = 65535;
/// `LZ4_minLength`: below this the block is pure literals.
const MIN_LENGTH: usize = 13;
/// The prime the 64-bit hash multiplies by (`prime5bytes`).
const PRIME5: u64 = 889523592379;
/// The prime the 32-bit hash multiplies by (the C original's literal).
const PRIME4: u32 = 2654435761;

/// The hash table of one compression: 16-bit indices for small inputs,
/// 32-bit indices otherwise, exactly as `LZ4_compress_fast_extState` picks.
enum Table {
    /// `byU16`: the index fits in 16 bits because the input is under 64 KiB.
    U16([u16; HASH_SIZE_U16]),
    /// `byU32`: the general case.
    U32([u32; HASH_SIZE_U32]),
}

impl Table {
    /// The index stored at hash slot `h` (`LZ4_getIndexOnHash`).
    #[inline]
    fn get(&self, h: u32) -> usize {
        match self {
            Table::U16(t) => t[h as usize] as usize,
            Table::U32(t) => t[h as usize] as usize,
        }
    }

    /// Store `idx` at hash slot `h` (`LZ4_putIndexOnHash`).
    #[inline]
    fn put(&mut self, idx: usize, h: u32) {
        match self {
            Table::U16(t) => t[h as usize] = idx as u16,
            Table::U32(t) => t[h as usize] = idx as u32,
        }
    }
}

/// The position hash of `src[at..]` (`LZ4_hashPosition`), as the C original
/// picks it by the table type: the 64-bit `LZ4_hash5` on the 64-bit read for
/// the 32-bit table (12 bits), the 32-bit `LZ4_hash4` on the 32-bit read for
/// the 16-bit table (13 bits). The two are not interchangeable: they scatter
/// the positions differently, and the stream depends on it.
#[inline]
fn hash_position(src: &[u8], at: usize, small: bool) -> u32 {
    if small {
        read32(src, at).wrapping_mul(PRIME4) >> (32 - 13)
    } else {
        ((read64(src, at) << 24).wrapping_mul(PRIME5) >> (64 - 12)) as u32
    }
}

/// Compress `src` with the fast coder (`LZ4_compress_default`), returning
/// the block.
pub fn lz4_compress_default(src: &[u8]) -> Vec<u8> {
    if src.is_empty() {
        // `LZ4_compress_generic` on an empty input writes one zero token.
        return vec![0u8; 1];
    }
    let mut out = vec![0u8; super::compress_bound(src.len())];
    let k = compress_fast(src, &mut out);
    // jdai's `lz4_compress` keeps exactly `k` bytes: the block, not the
    // padded buffer.
    out.truncate(k);
    out
}

/// The body of `LZ4_compress_generic_validated` for a fresh stream, no
/// dictionary, no output limit. Writes the whole block to `out`, which must
/// be [`compress_bound`](super::compress_bound) bytes or larger.
fn compress_fast(src: &[u8], out: &mut [u8]) -> usize {
    let n = src.len();
    if n == 0 {
        // `LZ4_compress_generic`: an empty input is one zero token.
        // (`lz4_compress_default` returns `[0]` for the empty input directly.)
        out[0] = 0;
        return 1;
    }
    if n < MIN_LENGTH {
        return last_literals_at(out, src, 0, 0);
    }

    let small = n < K64_LIMIT;
    let mut table = if small {
        Table::U16([0; HASH_SIZE_U16])
    } else {
        Table::U32([0; HASH_SIZE_U32])
    };

    // Indices are offsets into `src` (the C `base` is the source pointer and
    // `startIndex` is 0 for a fresh stream).
    let iend = n;
    let mflimit_plus_one = iend - 12 + 1; // iend - MFLIMIT + 1
    let matchlimit = iend - 5; // iend - LASTLITERALS

    // First byte: register position 0, then hash position 1.
    table.put(0, hash_position(src, 0, small));
    let mut ip = 1usize;
    let mut forward_h = hash_position(src, 1, small);

    let mut anchor = 0usize;
    let mut op = 0usize;

    // Main loop. `have_match` marks the `_next_match` entry: a match was
    // found at the position just tested, so only its tail runs.
    let mut have_match = false;
    let mut match_pos = 0usize;
    loop {
        let token_pos;
        if !have_match {
            // Find a match, skipping positions as the search accelerates.
            let mut forward_ip = ip;
            let mut step = 1i32;
            let mut search_match_nb = 1i32 << SKIP_TRIGGER; // acceleration 1
            let found;
            loop {
                let h = forward_h;
                let current = forward_ip;
                let idx = table.get(h);
                ip = forward_ip;
                forward_ip += step as usize;
                // the C's post-increment: the step comes from the counter
                // before it grows, one iteration later than a pre-increment
                step = search_match_nb >> SKIP_TRIGGER;
                search_match_nb += 1;

                if forward_ip > mflimit_plus_one {
                    // No match to the end: emit the rest as literals.
                    return last_literals_at(out, src, anchor, op);
                }

                forward_h = hash_position(src, forward_ip, small);
                table.put(current, h);

                // Too far back (the `byU16` distance test is always true).
                if !small && idx as u32 + DISTANCE_MAX < current as u32 {
                    continue;
                }
                if read32(src, idx) == read32(src, ip) {
                    found = idx;
                    break;
                }
            }
            match_pos = found;

            // Catch up: extend the match backwards while the bytes agree.
            if match_pos > 0 && src[ip - 1] == src[match_pos - 1] {
                while ip > anchor && match_pos > 0 && src[ip - 1] == src[match_pos - 1] {
                    ip -= 1;
                    match_pos -= 1;
                }
            }

            // Encode the literals before the match.
            let lit_length = ip - anchor;
            token_pos = op;
            op += 1;
            if lit_length >= 15 {
                out[token_pos] = 15 << 4;
                let mut len = lit_length - 15;
                while len >= 255 {
                    out[op] = 255;
                    op += 1;
                    len -= 255;
                }
                out[op] = len as u8;
                op += 1;
            } else {
                out[token_pos] = (lit_length as u8) << 4;
            }
            out[op..op + lit_length].copy_from_slice(&src[anchor..ip]);
            op += lit_length;
        } else {
            // `_next_match` with a zero-literal match: the token is 0.
            token_pos = op;
            op += 1;
            out[token_pos] = 0;
        }

        // Encode the offset.
        let offset = (ip - match_pos) as u16;
        out[op] = offset.to_le_bytes()[0];
        out[op + 1] = offset.to_le_bytes()[1];
        op += 2;

        // Count and encode the match length.
        let mut match_code = count_match(src, ip + MINMATCH, match_pos + MINMATCH, matchlimit);
        ip += match_code + MINMATCH;
        if match_code >= 15 {
            out[token_pos] += 15;
            match_code -= 15;
            // The C writes 0xFFFFFFFF quads and then skips `match_code / 255`
            // bytes; those skipped bytes are 0xFF in a valid block (the last
            // quad's write covers them only when the remainder is small, so
            // the C relies on the quads and the skip together). Write the
            // length bytes contiguously: one 0xFF per 255, then the
            // remainder. This is byte-identical to what the C block contains.
            while match_code >= 255 {
                out[op] = 0xFF;
                op += 1;
                match_code -= 255;
            }
            out[op] = match_code as u8;
            op += 1;
        } else {
            out[token_pos] += match_code as u8;
        }

        anchor = ip;
        if ip >= mflimit_plus_one {
            break;
        }

        // Fill the table at ip-2.
        table.put(ip - 2, hash_position(src, ip - 2, small));

        // Test the next position.
        let h = hash_position(src, ip, small);
        let current = ip;
        let idx = table.get(h);
        table.put(current, h);
        if idx as u32 + DISTANCE_MAX >= current as u32 && read32(src, idx) == read32(src, ip) {
            // A zero-literal match follows: encode it without a new search.
            have_match = true;
            match_pos = idx;
            continue;
        }

        // Prepare the next loop.
        have_match = false;
        ip += 1;
        forward_h = hash_position(src, ip, small);
    }

    last_literals_at(out, src, anchor, op)
}
