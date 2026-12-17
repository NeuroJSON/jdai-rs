// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
// Ported from LZ4 1.10.0, Copyright (c) 2011-2020, Yann Collet, under the BSD 2-Clause License;
// see LICENSE-LZ4 in this folder.

//! The LZ4 high-compression coder: `LZ4_compress_HC` from the bundled
//! LZ4 1.10.0, ported for the fresh-state, no-dictionary, full-bound-output
//! instantiation jdai uses (`LZ4_compress_HC` on a new state). The three
//! strategies of the level table are all here: the MID coder (levels 1-2),
//! the hash chain (levels 3-9, jdai's default is 8) and the optimal parser
//! (levels 10-12). The streaming, dictionary and `favorDecSpeed` paths of
//! the C original are not reachable from jdai's API and are left out.

use super::{
    count_back, count_match, count_pattern, last_literals_at, read16, read32, reverse_count_pattern,
};

/// The optimal-parser window (`LZ4_OPT_NUM`).
const OPT_NUM: usize = 1 << 12;
/// The hash table log of the HC coder (`LZ4HC_HASH_LOG`).
const HASH_LOG: u32 = 15;
/// The size of the HC hash table.
const HASHTABLESIZE: usize = 1 << HASH_LOG;
/// The MID hash log (`LZ4MID_HASHLOG`).
const MID_HASHLOG: u32 = HASH_LOG - 1;
/// The size of one MID table.
const MID_HASHTABLESIZE: usize = 1 << MID_HASHLOG;
/// The chain table size (`LZ4HC_MAXD`).
const MAXD: usize = 1 << 16;
/// The largest offset the format can encode.
const DISTANCE_MAX: u32 = 65535;
/// `OPTIMAL_ML`: the match length the hash chain caps matches at.
const OPTIMAL_ML: usize = 18;
/// `LZ4_minLength`: below this the block is pure literals.
const MIN_LENGTH: usize = 13;
/// The prime of the position hashes.
const PRIME: u32 = 2654435761;
/// The prime of the MID 8-byte hash.
const MID_PRIME8: u64 = 58295818150454627;
/// The trailing literals of the optimal parser.
const TRAILING_LITERALS: usize = 3;

/// One level's strategy parameters (`cParams_t`).
#[derive(Clone, Copy)]
struct CParams {
    /// The strategy: 0 = MID, 1 = hash chain, 2 = optimal parser.
    strat: u8,
    /// The number of chain searches per position.
    nb_searches: u32,
    /// The optimal parser's target match length.
    target_length: u32,
}

/// The level table (`k_clTable`); index by level, 1..=12.
const CL_TABLE: [CParams; 13] = [
    CParams {
        strat: 0,
        nb_searches: 2,
        target_length: 16,
    }, // 0, unused
    CParams {
        strat: 0,
        nb_searches: 2,
        target_length: 16,
    }, // 1
    CParams {
        strat: 0,
        nb_searches: 2,
        target_length: 16,
    }, // 2
    CParams {
        strat: 1,
        nb_searches: 4,
        target_length: 16,
    }, // 3
    CParams {
        strat: 1,
        nb_searches: 8,
        target_length: 16,
    }, // 4
    CParams {
        strat: 1,
        nb_searches: 16,
        target_length: 16,
    }, // 5
    CParams {
        strat: 1,
        nb_searches: 32,
        target_length: 16,
    }, // 6
    CParams {
        strat: 1,
        nb_searches: 64,
        target_length: 16,
    }, // 7
    CParams {
        strat: 1,
        nb_searches: 128,
        target_length: 16,
    }, // 8
    CParams {
        strat: 1,
        nb_searches: 256,
        target_length: 16,
    }, // 9
    CParams {
        strat: 2,
        nb_searches: 96,
        target_length: 64,
    }, // 10
    CParams {
        strat: 2,
        nb_searches: 512,
        target_length: 128,
    }, // 11
    CParams {
        strat: 2,
        nb_searches: 16384,
        target_length: OPT_NUM as u32,
    }, // 12
];

/// The parameters of a compression level (`LZ4HC_getCLevelParams`): levels
/// below 1 take the default (9), levels above 12 take 12.
fn level_params(level: i32) -> CParams {
    let mut level = level;
    if level < 1 {
        level = 9; // LZ4HC_CLEVEL_DEFAULT
    }
    if level > 12 {
        level = 12; // LZ4HC_CLEVEL_MAX
    }
    CL_TABLE[level as usize]
}

/// The HC context of one compression: the hash table, the chain table and
/// the position bookkeeping of `LZ4HC_CCtx_internal`, with the dictionary
/// fields of the streaming API folded away (a fresh block has no history,
/// so `prefixStart` is the block start and `dictLimit`/`lowLimit` are 0).
struct HcCtx {
    /// The position hash table: the newest position per hash.
    hash_table: Vec<u32>,
    /// The chain table: per position, the distance to the previous position
    /// with the same hash, capped at 65535.
    chain_table: Vec<u16>,
    /// The index up to which positions are registered (`nextToUpdate`).
    next_to_update: u32,
}

impl HcCtx {
    /// A fresh context (`LZ4HC_init_internal` on a block at index 0).
    fn new() -> HcCtx {
        HcCtx {
            hash_table: vec![0; HASHTABLESIZE],
            chain_table: vec![0xFFFF; MAXD],
            next_to_update: 64 * 1024,
        }
    }
}

/// The HC position hash of `src[at..]` (`LZ4HC_hashPtr`).
#[inline]
fn hc_hash(src: &[u8], at: usize) -> u32 {
    read32(src, at).wrapping_mul(PRIME) >> (32 - HASH_LOG)
}

/// The MID 4-byte hash of `src[at..]` (`LZ4MID_hash4Ptr`).
#[inline]
fn mid_hash4(src: &[u8], at: usize) -> u32 {
    read32(src, at).wrapping_mul(PRIME) >> (32 - MID_HASHLOG)
}

/// The MID 8-byte hash of `src[at..]` (`LZ4MID_hash8Ptr`): the low 56 bits
/// of the little-endian 8-byte read, times the prime.
#[inline]
fn mid_hash8(src: &[u8], at: usize) -> u32 {
    let v = u64::from_le_bytes(src[at..at + 8].try_into().unwrap());
    ((v << 8).wrapping_mul(MID_PRIME8) >> (64 - MID_HASHLOG)) as u32
}

/// A match found by the chain search (`LZ4HC_match_t`).
#[derive(Clone, Copy)]
struct Match {
    /// The match length (at least `MINMATCH` when found).
    len: i32,
    /// The offset back to the match.
    off: i32,
    /// The negative number of bytes the match extends backwards.
    back: i32,
}

const NOMATCH: Match = Match {
    len: 0,
    off: 0,
    back: 0,
};

/// Register all positions up to `ip` (excluded) in the hash and chain tables
/// (`LZ4HC_Insert`).
/// The hash-chain coder's index base: the C context registers positions from
/// `nextToUpdate = 64 KB` up, so a zeroed hash-table entry (0) is never a
/// valid candidate. Offsetting our indices the same way reproduces that.
const HC_INDEX_BASE: u32 = 64 * 1024;

fn hc_insert(ctx: &mut HcCtx, src: &[u8], ip: usize) {
    let target = HC_INDEX_BASE + ip as u32;
    let mut idx = ctx.next_to_update;
    while idx < target {
        let pos = (idx - HC_INDEX_BASE) as usize;
        let h = hc_hash(src, pos);
        let mut delta = idx.wrapping_sub(ctx.hash_table[h as usize]);
        if delta > DISTANCE_MAX {
            delta = DISTANCE_MAX;
        }
        // The C indexes the chain table as `table[(U16)(idx)]`, i.e. the
        // position modulo the table size; the base is a multiple of it, so
        // masking the offset gives the same slot.
        ctx.chain_table[pos & (MAXD - 1)] = delta as u16;
        ctx.hash_table[h as usize] = idx;
        idx += 1;
    }
    ctx.next_to_update = target;
}

/// The chain search (`LZ4HC_InsertAndGetWiderMatch`). `chain_swap` selects
/// the optimal parser's variant, which jumps to a chain whose next candidate
/// is farther away; `pattern_analysis` enables the repeated-pattern
/// shortcut. With no dictionary, `prefixIdx == dictIdx == lowLimit == 0`.
// The parameter list mirrors the C signature one-to-one; splitting it would
// make the port harder to audit against `lz4hc.c`.
#[allow(clippy::too_many_arguments)]
fn insert_and_find_wider(
    ctx: &mut HcCtx,
    src: &[u8],
    ip: usize,
    i_low_limit: usize,
    i_high_limit: usize,
    mut longest: i32,
    max_nb_attempts: u32,
    pattern_analysis: bool,
    chain_swap: bool,
) -> Match {
    let ip_index = HC_INDEX_BASE + ip as u32;
    // The C tests `lowLimit + (LZ4_DISTANCE_MAX + 1) > ipIndex`; a fresh
    // block has `lowLimit == dictLimit == HC_INDEX_BASE`.
    let within_start_distance = HC_INDEX_BASE + DISTANCE_MAX + 1 > ip_index;
    let lowest_match_index = if within_start_distance {
        HC_INDEX_BASE
    } else {
        ip_index - DISTANCE_MAX
    };
    let look_back_length = ip as i32 - i_low_limit as i32;
    let mut nb_attempts = max_nb_attempts;
    let mut match_chain_pos = 0u32;
    let pattern = read32(src, ip);
    let mut repeat = 0u8; // 0 = untested, 1 = not, 2 = confirmed
    let mut src_pattern_length = 0usize;
    let mut offset = 0i32;
    let mut s_back = 0i32;

    // First match.
    hc_insert(ctx, src, ip);
    let mut match_index = ctx.hash_table[hc_hash(src, ip) as usize];

    while match_index >= lowest_match_index && nb_attempts > 0 {
        let mut match_length = 0i32;
        nb_attempts -= 1;

        // A stale chain entry can point at or below the base; the C's
        // `matchIndex >= prefixIdx` test routes those to the (unreachable)
        // external-dictionary branch, so treat them as no candidate.
        if match_index < HC_INDEX_BASE {
            break;
        }
        {
            let match_ptr = (match_index - HC_INDEX_BASE) as usize;
            // The C compares `LZ4_read16(iLowLimit + longest - 1)` with
            // `LZ4_read16(matchPtr - lookBackLength + longest - 1)`. The
            // intermediate `matchPtr - lookBackLength` may point before the
            // block, but the final address stays in bounds: at every call
            // site `longest >= lookBackLength + 1` (the searches pass
            // `longest = m1.len` with `lookBackLength = m1.len - 2`, and so
            // on), so the sum is computed with wrapping arithmetic exactly as
            // the C pointer arithmetic does and the read address is always
            // inside the buffer.
            let check_at =
                (match_ptr as i64).wrapping_sub(look_back_length as i64) + longest as i64 - 1;
            debug_assert!(check_at >= 0 && (check_at + 2) as usize <= src.len());
            if read16(src, i_low_limit + longest as usize - 1) == read16(src, check_at as usize)
                && read32(src, match_ptr) == pattern
            {
                let back = if look_back_length > 0 {
                    count_back(src, ip, match_ptr, i_low_limit)
                } else {
                    0
                };
                match_length = 4 + count_match(src, ip + 4, match_ptr + 4, i_high_limit) as i32;
                match_length -= back;
                if match_length > longest {
                    longest = match_length;
                    offset = (ip_index - match_index) as i32;
                    s_back = back;
                }
            }
        }

        // The chain swap: a match as good as the best selects a chain whose
        // next candidate is farther away.
        if chain_swap && match_length == longest && match_index + longest as u32 <= ip_index {
            let k_trigger = 4u32;
            let mut distance_to_next_match = 1u32;
            let end = longest - 4 + 1;
            let mut step: usize; // assigned before its first read
            let mut accel = 1i32 << k_trigger;
            let mut pos = 0usize;
            while pos < end as usize {
                let candidate_dist = ctx.chain_table
                    [(match_index + pos as u32 - HC_INDEX_BASE) as usize & (MAXD - 1)];
                step = (accel >> k_trigger) as usize;
                accel += 1;
                if candidate_dist as u32 > distance_to_next_match {
                    distance_to_next_match = candidate_dist as u32;
                    match_chain_pos = pos as u32;
                    accel = 1 << k_trigger;
                }
                pos += step;
            }
            if distance_to_next_match > 1 {
                if distance_to_next_match > match_index {
                    break; // avoid overflow
                }
                match_index -= distance_to_next_match;
                continue;
            }
        }

        // The pattern-analysis optimization: a run of one repeated byte can
        // be matched far back without walking the whole chain. The chain
        // table is indexed by the raw position, so strip the base.
        {
            let dist_next_match =
                ctx.chain_table[(match_index - HC_INDEX_BASE) as usize & (MAXD - 1)];
            if pattern_analysis && dist_next_match == 1 && match_chain_pos == 0 {
                let match_candidate_idx = match_index - 1;
                // May be a repeated pattern.
                if repeat == 0 {
                    if (pattern & 0xFFFF) == (pattern >> 16) && (pattern & 0xFF) == (pattern >> 24)
                    {
                        repeat = 2; // confirmed
                        src_pattern_length = count_pattern(src, ip + 4, i_high_limit, pattern) + 4;
                    } else {
                        repeat = 1; // not
                    }
                }
                if repeat == 2
                    && match_candidate_idx >= lowest_match_index
                    && protect_dict_end(HC_INDEX_BASE, match_candidate_idx)
                {
                    let match_ptr = (match_candidate_idx - HC_INDEX_BASE) as usize;
                    if read32(src, match_ptr) == pattern {
                        // Good candidate.
                        let forward_pattern_length =
                            count_pattern(src, match_ptr + 4, i_high_limit, pattern) + 4;
                        let mut back_length =
                            reverse_count_pattern(src, match_ptr, 0, pattern) as u32;
                        // With no dictionary there is no extDict and no
                        // prefix wrap-around to rotate into.
                        // Limit backLength so it does not go further than
                        // lowestMatchIndex.
                        back_length = match_candidate_idx
                            - std::cmp::max(
                                match_candidate_idx.saturating_sub(back_length),
                                lowest_match_index,
                            );
                        let current_segment_length = back_length as usize + forward_pattern_length;
                        // Adjust to the end of the pattern if the source
                        // pattern fits, otherwise to its beginning.
                        if current_segment_length >= src_pattern_length
                            && forward_pattern_length <= src_pattern_length
                        {
                            // Best position: the full pattern.
                            let new_match_index = match_candidate_idx
                                + forward_pattern_length as u32
                                - src_pattern_length as u32;
                            if protect_dict_end(HC_INDEX_BASE, new_match_index) {
                                match_index = new_match_index;
                            } else {
                                match_index = lowest_match_index;
                            }
                        } else {
                            // Farthest position in the current segment.
                            let new_match_index = match_candidate_idx.saturating_sub(back_length);
                            if !protect_dict_end(HC_INDEX_BASE, new_match_index) {
                                match_index = lowest_match_index;
                            } else {
                                match_index = new_match_index;
                                // No back possible (lookBackLength == 0 in
                                // jdai's use).
                                let max_ml =
                                    std::cmp::min(current_segment_length, src_pattern_length);
                                if (longest as usize) < max_ml {
                                    if ip_index - match_index > DISTANCE_MAX {
                                        break;
                                    }
                                    longest = max_ml as i32;
                                    offset = (ip_index - match_index) as i32;
                                    s_back = 0;
                                }
                                let dist_to_next_pattern = ctx.chain_table
                                    [(match_index - HC_INDEX_BASE) as usize & (MAXD - 1)]
                                    as u32;
                                if dist_to_next_pattern > match_index {
                                    // The C original wraps here on a corrupt
                                    // chain; treat it as no further candidates.
                                    break;
                                }
                                match_index -= dist_to_next_pattern;
                            }
                        }
                        continue;
                    }
                }
            }
        }

        // Follow the current chain. A stale chain entry can point past the
        // current position (the C original wraps and bails out later); stop
        // the walk instead.
        let next = ctx.chain_table
            [(match_index + match_chain_pos - HC_INDEX_BASE) as usize & (MAXD - 1)]
            as u32;
        if next > match_index {
            break;
        }
        match_index -= next;
    }

    Match {
        len: longest,
        off: offset,
        back: s_back,
    }
}

/// `LZ4HC_protectDictEnd`: with no dictionary, `dictLimit` is 0 and every
/// index more than 3 below the wrap-around is fine.
fn protect_dict_end(dict_limit: u32, match_index: u32) -> bool {
    dict_limit.wrapping_sub(1).wrapping_sub(match_index) >= 3
}

/// `LZ4HC_InsertAndFindBestMatch`: the hash chain strategy's search, with
/// `iLowLimit == ip` so the match cannot start before `ip`.
fn insert_and_find_best(
    ctx: &mut HcCtx,
    src: &[u8],
    ip: usize,
    i_high_limit: usize,
    max_nb_attempts: u32,
    pattern_analysis: bool,
) -> Match {
    insert_and_find_wider(
        ctx,
        src,
        ip,
        ip,
        i_high_limit,
        3, // MINMATCH - 1
        max_nb_attempts,
        pattern_analysis,
        false,
    )
}

/// Encode one sequence (`LZ4HC_encodeSequence`, `notLimited`): the token,
/// the literals, the offset and the match length. Updates `ip`, `op` and
/// `anchor` in place.
fn encode_sequence(
    src: &[u8],
    out: &mut [u8],
    ip: &mut usize,
    op: &mut usize,
    anchor: &mut usize,
    match_length: i32,
    offset: i32,
) {
    let token_pos = *op;
    *op += 1;

    // Encode the literal length.
    let length = *ip - *anchor;
    if length >= 15 {
        let mut len = length - 15;
        out[token_pos] = 15 << 4;
        while len >= 255 {
            out[*op] = 255;
            *op += 1;
            len -= 255;
        }
        out[*op] = len as u8;
        *op += 1;
    } else {
        out[token_pos] = (length as u8) << 4;
    }

    // Copy the literals.
    out[*op..*op + length].copy_from_slice(&src[*anchor..*ip]);
    *op += length;

    // Encode the offset.
    let off = offset as u16;
    out[*op] = off.to_le_bytes()[0];
    out[*op + 1] = off.to_le_bytes()[1];
    *op += 2;

    // Encode the match length.
    let mut length = match_length as usize - 4;
    if length >= 15 {
        out[token_pos] += 15;
        length -= 15;
        while length >= 510 {
            out[*op] = 255;
            out[*op + 1] = 255;
            *op += 2;
            length -= 510;
        }
        if length >= 255 {
            length -= 255;
            out[*op] = 255;
            *op += 1;
        }
        out[*op] = length as u8;
        *op += 1;
    } else {
        out[token_pos] += length as u8;
    }

    // Prepare the next loop.
    *ip += match_length as usize;
    *anchor = *ip;
}

/// The hash-chain strategy (`LZ4HC_compress_hashChain`), levels 3-9. The
/// C code's `goto _Search2` / `goto _Search3` become the labeled loops.
fn compress_hash_chain(ctx: &mut HcCtx, src: &[u8], out: &mut [u8], max_nb_attempts: u32) -> usize {
    let input_size = src.len();
    let pattern_analysis = max_nb_attempts > 128; // levels 9+

    let mut ip = 0usize;
    let mut anchor = 0usize;
    let iend = input_size;

    if input_size < MIN_LENGTH {
        return last_literals_at(out, src, 0, 0);
    }
    let mflimit = iend - 12; // iend - MFLIMIT
    let matchlimit = iend - 5; // iend - LASTLITERALS

    let mut op = 0usize;

    // The saved first match, for the squeeze-back logic. Every path assigns
    // these before reading them, so they start uninitialized.
    let mut start0: usize;
    let mut m0: Match;
    let mut start2: usize;
    let mut m2: Match;
    let mut start3: usize;
    let mut m3: Match;
    let mut m1: Match;

    'outer: loop {
        if ip > mflimit {
            break;
        }
        m1 = insert_and_find_best(ctx, src, ip, matchlimit, max_nb_attempts, pattern_analysis);
        if m1.len < 4 {
            ip += 1;
            continue;
        }

        // Saved, in case we would skip too much.
        start0 = ip;
        m0 = m1;

        'search2: loop {
            // _Search2: look for a better match two bytes before the end of
            // the current one.
            if ip + m1.len as usize <= mflimit {
                start2 = ip + m1.len as usize - 2;
                m2 = insert_and_find_wider(
                    ctx,
                    src,
                    start2,
                    ip,
                    matchlimit,
                    m1.len,
                    max_nb_attempts,
                    pattern_analysis,
                    false,
                );
                // `back` is negative in the C (the match extends backwards);
                // adding it as a usize would wrap. The C's pointer
                // arithmetic wraps too, and the result is only read after
                // further bounds checks, so saturating is equivalent here.
                start2 = start2.wrapping_add(m2.back as usize);
            } else {
                m2 = NOMATCH; // do not search further
                start2 = ip + m1.len as usize - 2; // never read on this path
            }

            if m2.len <= m1.len {
                // No better match: encode ML1 immediately.
                encode_sequence(src, out, &mut ip, &mut op, &mut anchor, m1.len, m1.off);
                continue 'outer;
            }

            if start0 < ip {
                // The first match was skipped at least once.
                if start2 < ip + m0.len as usize {
                    // Squeezing ML1 between ML0 and ML2: restore ML0.
                    ip = start0;
                    m1 = m0;
                }
            }

            // Here, start0 == ip.
            if start2 - ip < 3 {
                // First match too small: removed.
                ip = start2;
                m1 = m2;
                continue 'search2;
            }

            'search3: loop {
                // _Search3: the match-length correction, then the search for
                // a third match.
                if start2 - ip < OPTIMAL_ML {
                    let mut new_ml = m1.len;
                    if new_ml > OPTIMAL_ML as i32 {
                        new_ml = OPTIMAL_ML as i32;
                    }
                    if ip + new_ml as usize > start2 + m2.len as usize - 4 {
                        new_ml = (start2 - ip) as i32 + m2.len - 4;
                    }
                    let correction = new_ml - (start2 - ip) as i32;
                    if correction > 0 {
                        start2 += correction as usize;
                        m2.len -= correction;
                    }
                }

                if start2 + m2.len as usize <= mflimit {
                    start3 = start2 + m2.len as usize - 3;
                    m3 = insert_and_find_wider(
                        ctx,
                        src,
                        start3,
                        start2,
                        matchlimit,
                        m2.len,
                        max_nb_attempts,
                        pattern_analysis,
                        false,
                    );
                    start3 = start3.wrapping_add(m3.back as usize);
                } else {
                    m3 = NOMATCH; // do not search further
                    start3 = start2 + m2.len as usize - 3; // never read on this path
                }

                if m3.len <= m2.len {
                    // No better match: encode ML1 and ML2.
                    if start2 < ip + m1.len as usize {
                        m1.len = (start2 - ip) as i32;
                    }
                    encode_sequence(src, out, &mut ip, &mut op, &mut anchor, m1.len, m1.off);
                    ip = start2;
                    encode_sequence(src, out, &mut ip, &mut op, &mut anchor, m2.len, m2.off);
                    continue 'outer;
                }

                if start3 < ip + m1.len as usize + 3 {
                    // Not enough space for match 2: remove it.
                    if start3 >= ip + m1.len as usize {
                        // Seq1 can be written immediately: Seq2 is removed,
                        // Seq3 becomes Seq1.
                        if start2 < ip + m1.len as usize {
                            let correction = (ip + m1.len as usize) - start2;
                            start2 += correction;
                            m2.len -= correction as i32;
                            if m2.len < 4 {
                                start2 = start3;
                                m2 = m3;
                            }
                        }

                        encode_sequence(src, out, &mut ip, &mut op, &mut anchor, m1.len, m1.off);
                        ip = start3;
                        m1 = m3;

                        start0 = start2;
                        m0 = m2;
                        continue 'search2;
                    }

                    start2 = start3;
                    m2 = m3;
                    continue 'search3;
                }

                // Three ascending matches: write ML1, then shift the window.
                if start2 < ip + m1.len as usize {
                    if start2 - ip < OPTIMAL_ML {
                        let mut new_ml = m1.len;
                        if new_ml > OPTIMAL_ML as i32 {
                            new_ml = OPTIMAL_ML as i32;
                        }
                        if ip + new_ml as usize > start2 + m2.len as usize - 4 {
                            new_ml = (start2 - ip) as i32 + m2.len - 4;
                        }
                        let correction = new_ml - (start2 - ip) as i32;
                        if correction > 0 {
                            start2 += correction as usize;
                            m2.len -= correction;
                        }
                    } else {
                        m1.len = (start2 - ip) as i32;
                    }
                }
                encode_sequence(src, out, &mut ip, &mut op, &mut anchor, m1.len, m1.off);

                // ML2 becomes ML1; ML3 becomes ML2.
                ip = start2;
                m1 = m2;
                start2 = start3;
                m2 = m3;
                continue 'search3;
            }
        }
    }

    last_literals_at(out, src, anchor, op)
}

/// The MID coder's index base: the C context starts its hash-table indices
/// at 64 KB (`LZ4HC_init_internal` sets `dictLimit`/`lowLimit` to
/// `bufferSize + 64 KB`), so a zeroed table entry (0) is never a valid
/// candidate -- it lies below `prefixIdx`. Offsetting our indices the same
/// way reproduces that behaviour.
const MID_INDEX_BASE: u32 = 64 * 1024;

/// The MID strategy (`LZ4MID_compress`), levels 1-2.
fn compress_mid(ctx: &mut HcCtx, src: &[u8], out: &mut [u8]) -> usize {
    let _ = ctx; // the MID coder keeps its own tables
    let mut hash4 = vec![0u32; MID_HASHTABLESIZE];
    let mut hash8 = vec![0u32; MID_HASHTABLESIZE];

    let input_size = src.len();
    let mut ip = 0usize;
    let mut anchor = 0usize;
    let iend = input_size;

    if input_size < MIN_LENGTH {
        return last_literals_at(out, src, 0, 0);
    }
    let mflimit = iend - 12; // iend - MFLIMIT
    let matchlimit = iend - 5; // iend - LASTLITERALS
    let ilimit = iend - 8; // iend - LZ4MID_HASHSIZE

    let mut op = 0usize;

    // Main loop. The indices carry `MID_INDEX_BASE` so that a zeroed table
    // entry (0) is never a candidate, exactly as in the C context whose
    // indices start at 64 KB.
    while ip <= mflimit {
        let ip_index = MID_INDEX_BASE + ip as u32;

        // Search the long (8-byte) match.
        {
            let h8 = mid_hash8(src, ip);
            let pos8 = hash8[h8 as usize];
            hash8[h8 as usize] = ip_index;
            if pos8 >= MID_INDEX_BASE && ip_index - pos8 <= DISTANCE_MAX {
                let match_ptr = (pos8 - MID_INDEX_BASE) as usize;
                let match_length = count_match(src, ip, match_ptr, matchlimit);
                if match_length >= 4 {
                    mid_encode(
                        src,
                        out,
                        &mut ip,
                        &mut op,
                        &mut anchor,
                        &mut hash4,
                        &mut hash8,
                        match_length,
                        (ip_index - pos8) as usize,
                        ilimit,
                    );
                    continue;
                }
            }
        }

        // Search the short (4-byte) match.
        {
            let h4 = mid_hash4(src, ip);
            let pos4 = hash4[h4 as usize];
            hash4[h4 as usize] = ip_index;
            if pos4 >= MID_INDEX_BASE && ip_index - pos4 <= DISTANCE_MAX {
                let match_ptr = (pos4 - MID_INDEX_BASE) as usize;
                let mut match_length = count_match(src, ip, match_ptr, matchlimit);
                if match_length >= 4 {
                    // Short match found: check ip+1 for a longer one.
                    let h8 = mid_hash8(src, ip + 1);
                    let pos8 = hash8[h8 as usize];
                    let m2_distance = (ip_index + 1) - pos8;
                    let mut match_distance = (ip_index - pos4) as usize;
                    if pos8 >= MID_INDEX_BASE && m2_distance <= DISTANCE_MAX && ip < mflimit {
                        let m2_ptr = (pos8 - MID_INDEX_BASE) as usize;
                        let ml2 = count_match(src, ip + 1, m2_ptr, matchlimit);
                        if ml2 > match_length {
                            hash8[h8 as usize] = ip_index + 1;
                            ip += 1;
                            match_length = ml2;
                            match_distance = m2_distance as usize;
                        }
                    }
                    mid_encode(
                        src,
                        out,
                        &mut ip,
                        &mut op,
                        &mut anchor,
                        &mut hash4,
                        &mut hash8,
                        match_length,
                        match_distance,
                        ilimit,
                    );
                    continue;
                }
            }
        }

        // No match found: skip faster over incompressible data.
        ip += 1 + ((ip - anchor) >> 9);
    }

    last_literals_at(out, src, anchor, op)
}

/// Encode one MID sequence and update the MID tables around it.
#[allow(clippy::too_many_arguments)]
fn mid_encode(
    src: &[u8],
    out: &mut [u8],
    ip: &mut usize,
    op: &mut usize,
    anchor: &mut usize,
    hash4: &mut [u32],
    hash8: &mut [u32],
    match_length: usize,
    match_distance: usize,
    ilimit: usize,
) {
    // The C captures `ipIndex` at the top of the loop, before the catch-back;
    // its indices carry the 64 KB base.
    let ip_index = MID_INDEX_BASE + *ip as u32;

    // Catch back: the C code guards `ipIndex > matchDistance` so the
    // backwards read cannot underflow the block, and grows the match length
    // for every byte it catches back.
    let mut match_length = match_length;
    while *ip > *anchor && *ip > match_distance && src[*ip - 1] == src[*ip - match_distance - 1] {
        *ip -= 1;
        match_length += 1;
    }

    // Fill the table with the beginning of the match: the C stores `ipIndex`,
    // the index captured BEFORE the catch-back, as the value.
    if *ip + 2 < src.len() {
        hash8[mid_hash8(src, *ip + 1) as usize] = ip_index + 1;
        hash8[mid_hash8(src, *ip + 2) as usize] = ip_index + 2;
        hash4[mid_hash4(src, *ip + 1) as usize] = ip_index + 1;
    }

    encode_sequence(
        src,
        out,
        ip,
        op,
        anchor,
        match_length as i32,
        match_distance as i32,
    );

    // Fill the table with the end of the match.
    let end_match_idx = MID_INDEX_BASE + *ip as u32;
    let pos_m2 = end_match_idx - 2;
    if (pos_m2 as usize) < MID_INDEX_BASE as usize + ilimit {
        if *ip > 5 {
            hash8[mid_hash8(src, *ip - 5) as usize] = end_match_idx - 5;
        }
        hash8[mid_hash8(src, *ip - 3) as usize] = end_match_idx - 3;
        hash8[mid_hash8(src, *ip - 2) as usize] = end_match_idx - 2;
        hash4[mid_hash4(src, *ip - 2) as usize] = end_match_idx - 2;
        hash4[mid_hash4(src, *ip - 1) as usize] = end_match_idx - 1;
    }
}

/// The price of `litlen` literal bytes (`LZ4HC_literalsPrice`).
fn literals_price(litlen: usize) -> i32 {
    let mut price = litlen as i32;
    if litlen >= 15 {
        price += 1 + ((litlen - 15) / 255) as i32;
    }
    price
}

/// The price of a sequence with `litlen` literals and `mlen >= 4` match
/// bytes (`LZ4HC_sequencePrice`).
fn sequence_price(litlen: usize, mlen: usize) -> i32 {
    let mut price = 3; // token + 16-bit offset
    price += literals_price(litlen);
    if mlen >= 19 {
        price += 1 + ((mlen - 19) / 255) as i32;
    }
    price
}

/// `LZ4HC_FindLongerMatch`: the chain search for the optimal parser, with
/// pattern analysis and chain swap on.
fn find_longer_match(
    ctx: &mut HcCtx,
    src: &[u8],
    ip: usize,
    i_high_limit: usize,
    min_len: i32,
    nb_searches: u32,
) -> Match {
    let md = insert_and_find_wider(
        ctx,
        src,
        ip,
        ip,
        i_high_limit,
        min_len,
        nb_searches,
        true, // patternAnalysis
        true, // chainSwap
    );
    if md.len <= min_len {
        return NOMATCH;
    }
    md
}

/// The optimal-parser strategy (`LZ4HC_compress_optimal`), levels 10-12.
fn compress_optimal(
    ctx: &mut HcCtx,
    src: &[u8],
    out: &mut [u8],
    nb_searches: u32,
    sufficient_len: usize,
    full_update: bool,
) -> usize {
    // The price table: one entry per position in the window.
    let mut opt_price = vec![0i32; OPT_NUM + TRAILING_LITERALS];
    let mut opt_off = vec![0i32; OPT_NUM + TRAILING_LITERALS];
    let mut opt_mlen = vec![0i32; OPT_NUM + TRAILING_LITERALS];
    let mut opt_litlen = vec![0i32; OPT_NUM + TRAILING_LITERALS];

    let input_size = src.len();
    let mut ip = 0usize;
    let mut anchor = 0usize;
    let iend = input_size;

    if input_size < MIN_LENGTH {
        return last_literals_at(out, src, 0, 0);
    }
    let mflimit = iend - 12; // iend - MFLIMIT
    let matchlimit = iend - 5; // iend - LASTLITERALS

    let mut op = 0usize;

    let mut sufficient_len = sufficient_len;
    if sufficient_len >= OPT_NUM {
        sufficient_len = OPT_NUM - 1;
    }

    // Main loop.
    while ip <= mflimit {
        let llen = ip - anchor;

        // The first match at ip.
        let first = find_longer_match(ctx, src, ip, matchlimit, 3, nb_searches);
        if first.len == 0 {
            ip += 1;
            continue;
        }

        if (first.len as usize) > sufficient_len {
            // Good enough: encode immediately.
            encode_sequence(
                src,
                out,
                &mut ip,
                &mut op,
                &mut anchor,
                first.len,
                first.off,
            );
            continue;
        }

        // Set the prices for the first positions (literals).
        for r_pos in 0..4 {
            let cost = literals_price(llen + r_pos);
            opt_mlen[r_pos] = 1;
            opt_off[r_pos] = 0;
            opt_litlen[r_pos] = (llen + r_pos) as i32;
            opt_price[r_pos] = cost;
        }

        // Set the prices using the initial match.
        let match_ml = first.len as usize;
        for mlen in 4..=match_ml {
            let cost = sequence_price(llen, mlen);
            opt_mlen[mlen] = mlen as i32;
            opt_off[mlen] = first.off;
            opt_litlen[mlen] = llen as i32;
            opt_price[mlen] = cost;
        }
        let mut last_match_pos = match_ml;

        // Complete the following positions with literals.
        for add_lit in 1..=TRAILING_LITERALS {
            let pos = last_match_pos + add_lit;
            opt_mlen[pos] = 1;
            opt_off[pos] = 0;
            opt_litlen[pos] = add_lit as i32;
            opt_price[pos] = opt_price[last_match_pos] + literals_price(add_lit);
        }

        // Check further positions.
        let mut cur = 1usize;
        let mut encoded = false;
        let mut best_mlen = 0i32;
        let mut best_off = 0i32;
        while cur < last_match_pos {
            let cur_ptr = ip + cur;
            if cur_ptr > mflimit {
                break;
            }
            if full_update {
                // Not useful to search here if the next position has the
                // same (or lower) cost, and a small match would not pay.
                if opt_price[cur + 1] <= opt_price[cur] && opt_price[cur + 4] < opt_price[cur] + 3 {
                    cur += 1;
                    continue;
                }
            } else if opt_price[cur + 1] <= opt_price[cur] {
                cur += 1;
                continue;
            }

            let new_match = if full_update {
                find_longer_match(ctx, src, cur_ptr, matchlimit, 3, nb_searches)
            } else {
                // Only test matches of the minimum length.
                find_longer_match(
                    ctx,
                    src,
                    cur_ptr,
                    matchlimit,
                    (last_match_pos - cur) as i32,
                    nb_searches,
                )
            };
            if new_match.len == 0 {
                cur += 1;
                continue;
            }

            if (new_match.len as usize) > sufficient_len || new_match.len as usize + cur >= OPT_NUM
            {
                // Immediate encoding.
                best_mlen = new_match.len;
                best_off = new_match.off;
                last_match_pos = cur + 1;
                encoded = true;
                break;
            }

            // Before the match: set the price with literals at the beginning.
            let base_litlen = opt_litlen[cur] as usize;
            for litlen in 1..4 {
                let price = opt_price[cur] - literals_price(base_litlen)
                    + literals_price(base_litlen + litlen);
                let pos = cur + litlen;
                if price < opt_price[pos] {
                    opt_mlen[pos] = 1;
                    opt_off[pos] = 0;
                    opt_litlen[pos] = (base_litlen + litlen) as i32;
                    opt_price[pos] = price;
                }
            }

            // Set the prices using the match at position cur.
            let match_ml = new_match.len as usize;
            for ml in 4..=match_ml {
                let pos = cur + ml;
                let offset = new_match.off;
                let (ll, price) = if opt_mlen[cur] == 1 {
                    let ll = opt_litlen[cur] as usize;
                    let base = if cur > ll { opt_price[cur - ll] } else { 0 };
                    (ll, base + sequence_price(ll, ml))
                } else {
                    (0, opt_price[cur] + sequence_price(0, ml))
                };

                if pos > last_match_pos + TRAILING_LITERALS || price <= opt_price[pos] {
                    if ml == match_ml && last_match_pos < pos {
                        last_match_pos = pos;
                    }
                    opt_mlen[pos] = ml as i32;
                    opt_off[pos] = offset;
                    opt_litlen[pos] = ll as i32;
                    opt_price[pos] = price;
                }
            }

            // Complete the following positions with literals.
            for add_lit in 1..=TRAILING_LITERALS {
                let pos = last_match_pos + add_lit;
                opt_mlen[pos] = 1;
                opt_off[pos] = 0;
                opt_litlen[pos] = add_lit as i32;
                opt_price[pos] = opt_price[last_match_pos] + literals_price(add_lit);
            }

            cur += 1;
        }

        if !encoded {
            best_mlen = opt_mlen[last_match_pos];
            best_off = opt_off[last_match_pos];
            cur = last_match_pos - best_mlen as usize;
        }

        // Reverse traversal: look for the shortest path.
        {
            let mut candidate_pos = cur;
            let mut selected_match_length = best_mlen;
            let mut selected_offset = best_off;
            loop {
                let next_match_length = opt_mlen[candidate_pos];
                let next_offset = opt_off[candidate_pos];
                opt_mlen[candidate_pos] = selected_match_length;
                opt_off[candidate_pos] = selected_offset;
                selected_match_length = next_match_length;
                selected_offset = next_offset;
                if next_match_length > candidate_pos as i32 {
                    break; // last match elected: the first one to encode
                }
                candidate_pos -= next_match_length as usize;
            }
        }

        // Encode all recorded sequences in order.
        let mut r_pos = 0usize;
        while r_pos < last_match_pos {
            let ml = opt_mlen[r_pos];
            let offset = opt_off[r_pos];
            if ml == 1 {
                ip += 1;
                r_pos += 1;
                continue; // literal
            }
            r_pos += ml as usize;
            encode_sequence(src, out, &mut ip, &mut op, &mut anchor, ml, offset);
        }
    }

    last_literals_at(out, src, anchor, op)
}

/// Compress `src` with the high-compression coder at `level`, returning the
/// block (`LZ4_compress_HC` on a fresh state).
pub fn lz4_compress_hc(src: &[u8], level: i32) -> Vec<u8> {
    if src.is_empty() {
        return vec![0u8; 1];
    }
    let mut out = vec![0u8; super::compress_bound(src.len())];
    let k = compress_hc(src, &mut out, level);
    // jdai's `lz4_compress` keeps exactly `k` bytes: the block, not the
    // padded buffer.
    out.truncate(k);
    out
}

/// The body of `LZ4HC_compress_generic` for a fresh state: the level picks
/// the strategy, the strategy fills `out`.
fn compress_hc(src: &[u8], out: &mut [u8], level: i32) -> usize {
    // The C coders of LZ4 1.10.0 do not special-case the empty input; they
    // fall through to the last-literals path, which writes one zero token.
    // `lz4_compress_hc` handles the empty input up front instead.
    let params = level_params(level);
    let mut ctx = HcCtx::new();

    match params.strat {
        0 => compress_mid(&mut ctx, src, out),
        1 => compress_hash_chain(&mut ctx, src, out, params.nb_searches),
        _ => compress_optimal(
            &mut ctx,
            src,
            out,
            params.nb_searches,
            params.target_length as usize,
            level >= 12, // ultra mode
        ),
    }
}
