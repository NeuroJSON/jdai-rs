// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
// Ported from LZ4 1.10.0, Copyright (c) 2011-2020, Yann Collet, under the BSD 2-Clause License;
// see LICENSE-LZ4 in this folder.

//! The LZ4 decoder: `LZ4_decompress_safe` from the bundled LZ4 1.10.0, ported
//! for the `decode_full_block`, `noDict` instantiation jdai uses. jdai grows
//! the output buffer until the decoder accepts the block (`lz4_decompress`),
//! so this port decodes into a `Vec<u8>` sized to the capacity the C code
//! would see.

use super::{read16, MINMATCH};

/// `read_variable_length`: the variable-length literal or match length.
/// Returns `None` on the `rvl_error` paths of the C original.
fn read_variable_length(
    src: &[u8],
    ip: &mut usize,
    ilimit: usize,
    initial_check: bool,
) -> Option<usize> {
    if initial_check && *ip >= ilimit {
        return None;
    }
    let mut length = 0usize;
    let s = src[*ip];
    *ip += 1;
    length += s as usize;
    if *ip > ilimit {
        return None;
    }
    if s != 255 {
        return Some(length);
    }
    loop {
        let s = src[*ip];
        *ip += 1;
        length += s as usize;
        if *ip > ilimit {
            return None;
        }
        if s != 255 {
            return Some(length);
        }
    }
}

/// Copy a match of `len` bytes to `out[op..]` from `out[match_at..]`, in
/// place. The C original (`LZ4_memcpy_using_offset`) copies eight bytes at a
/// time, overshooting the end by up to seven into the buffer's slack; here the
/// buffer may be exactly the decoded size (the reader decodes straight into
/// it), so the eight-byte copies stay in bounds and the odd tail goes a byte
/// at a time. An offset of one, two or four repeats a short pattern: the
/// pattern is built once into a local and copied eight bytes at a time, which
/// is what makes a long run of one byte (a field of zeros, say) decode fast
/// instead of a byte at a time.
#[inline]
fn copy_match_inplace(out: &mut [u8], op: usize, match_at: usize, len: usize, offset: usize) {
    let cpy = op + len;

    // A pattern of one, two or four bytes, repeated to sixteen. Sixteen (not
    // eight) so a long run of one byte — a field of zeros — copies in half the
    // iterations. The C original's `LZ4_memcpy_using_offset` switches on
    // exactly these three offsets (three falls through to the base copy below,
    // which does not need a period that divides the chunk).
    if offset == 1 || offset == 2 || offset == 4 {
        let mut v = [0u8; 16];

        for k in 0..16 {
            v[k] = out[match_at + (k % offset)];
        }

        let mut d = op;

        while d + 16 <= cpy {
            out[d..d + 16].copy_from_slice(&v);
            d += 16;
        }

        while d < cpy {
            out[d] = v[(d - op) % offset];
            d += 1;
        }

        return;
    }

    // An offset under eight that is not one of the pattern offsets above
    // (three, five, six, seven): the match overlaps itself within any word, so
    // copy a byte at a time — the source chases the destination by the offset
    // and each byte sees the one the match needs. Rare, and correctness first.
    if offset < 8 {
        let mut d = op;
        let mut s = match_at;
        while d < cpy {
            out[d] = out[s];
            d += 1;
            s += 1;
        }
        return;
    }

    // Eight bytes at a time, reading each chunk into a local first so the copy
    // stays well-defined; the offset is at least eight, so the source never
    // overlaps the chunk being written and the local is a formality.
    let mut d = op;
    let mut s = match_at;

    while d + 8 <= cpy {
        let mut chunk = [0u8; 8];
        chunk.copy_from_slice(&out[s..s + 8]);
        out[d..d + 8].copy_from_slice(&chunk);
        d += 8;
        s += 8;
    }

    while d < cpy {
        out[d] = out[s];
        d += 1;
        s += 1;
    }
}

/// Copy literals with `LZ4_wildCopy8` semantics: eight bytes at a time from
/// the input into the output. The two buffers never overlap here.
#[inline]
fn wild_copy8(out: &mut [u8], op: usize, src: &[u8], at: usize, len: usize) {
    let cpy = op + len;
    let mut d = op;
    let mut s = at;
    while d + 8 <= cpy {
        out[d..d + 8].copy_from_slice(&src[s..s + 8]);
        d += 8;
        s += 8;
    }
    while d < cpy {
        out[d] = src[s];
        d += 1;
        s += 1;
    }
}

/// Decode one LZ4 block: `src` is the compressed block, `capacity` the size
/// of the output buffer. Returns the decoded bytes, or `None` for a corrupt
/// or truncated block (the C original's negative return).
pub fn lz4_decompress_safe(src: &[u8], capacity: usize) -> Option<Vec<u8>> {
    let mut dst = vec![0u8; capacity];
    let n = decode_block(src, &mut dst)?;
    dst.truncate(n);
    Some(dst)
}

/// Decode one LZ4 block straight into `dst`. Returns the number of decoded
/// bytes, or `None` on error.
pub(crate) fn decode_block(src: &[u8], dst: &mut [u8]) -> Option<usize> {
    let src_size = src.len();
    if src_size == 0 {
        return None; // `if (unlikely(srcSize==0)) { return -1; }`
    }
    let oend = dst.len();
    if oend == 0 {
        // Empty output buffer: only the empty block (one zero byte) fits.
        return if src_size == 1 && src[0] == 0 {
            Some(0)
        } else {
            None
        };
    }

    let iend = src_size;
    // The "end" pointers for the two-stage shortcut. The C originals are
    // unsigned pointer subtractions that wrap on short blocks; the fast loop
    // then never runs (`oend < 64`) and the safe loop's `ip < shortiend` test
    // is false, so saturating shortiend at zero is equivalent.
    let shortiend = iend.saturating_sub(16); // iend - 14 (maxLL) - 2 (offset)
                                             // oend - 14 (maxLL) - 18 (maxML); below 32 bytes of output the C pointer lies before the
                                             // buffer and `op <= shortoend` is false, which a saturated 0 is not when op is 0
    let shortoend = oend.checked_sub(32);

    let mut ip = 0usize;
    let mut op = 0usize;

    // Fast loop: sequences while at least FASTLOOP_SAFE_DISTANCE (64) bytes
    // of output remain.
    if oend >= 64 {
        loop {
            // The loop's stripe copies need 64 bytes of room. The C original keeps that by
            // leaving for the safe loop (goto safe_match_copy / safe_literal_copy) when a
            // sequence comes near the end; here such a sequence finishes in its safe copy and
            // the safe loop takes over at the next one.
            if op + 64 > oend || ip >= iend {
                break;
            }
            let token = src[ip];
            ip += 1;
            let mut length = (token >> 4) as usize; // literal length

            // Decode the literal length.
            if length == 15 {
                let mut lip = ip;
                let addl = read_variable_length(src, &mut lip, iend.saturating_sub(15), true)?;
                ip = lip;
                length += addl;
                if op + length > oend.saturating_sub(32) || ip + length > iend.saturating_sub(32) {
                    // Close to an end: the safe literal copy decides.
                    let (nip, nop, last) = safe_literal_copy(src, dst, ip, op, length, iend, oend)?;
                    ip = nip;
                    op = nop;
                    if last {
                        break;
                    }
                } else {
                    dst[op..op + length].copy_from_slice(&src[ip..ip + length]);
                    ip += length;
                    op += length;
                }
            } else if iend >= 17 && ip <= iend - 17 {
                // Literals are at most 14 bytes; copy a 16-byte stripe. The
                // C original copies sixteen and lets the extra bytes be
                // overwritten; copying only what is needed is equivalent.
                let n = length.min(16);
                dst[op..op + n].copy_from_slice(&src[ip..ip + n]);
                ip += length;
                op += length;
            } else {
                let (nip, nop, last) = safe_literal_copy(src, dst, ip, op, length, iend, oend)?;
                ip = nip;
                op = nop;
                if last {
                    break;
                }
            }

            // Get the offset. As in the safe loop, a two-byte read that does
            // not fit means the block is malformed (the C decoder reads past
            // the end and its wrapped offset check rejects the result).
            let offset = if ip + 2 <= iend {
                read16(src, ip) as usize
            } else {
                0
            };
            ip += 2;
            if offset == 0 || offset > op {
                return None; // `match = op - offset` would underflow
            }
            let match_at = op - offset;

            // Get the match length.
            let mut length = (token & 15) as usize;
            if length == 15 {
                let mut lip = ip;
                let addl = read_variable_length(src, &mut lip, iend - 4, false)?;
                ip = lip;
                length += addl + MINMATCH;
                if op + length >= oend - 64 {
                    let (nip, nop) = safe_match_copy(
                        src, dst, ip, op, length, match_at, offset, iend, oend, true,
                    )?;
                    ip = nip;
                    op = nop;
                    if op >= oend {
                        break;
                    }
                    continue;
                }
            } else {
                length += MINMATCH;
                if op + length >= oend - 64 {
                    let (nip, nop) = safe_match_copy(
                        src, dst, ip, op, length, match_at, offset, iend, oend, true,
                    )?;
                    ip = nip;
                    op = nop;
                    if op >= oend {
                        break;
                    }
                    continue;
                }

                // Fastpath check: skip the wildcopy when the match is at
                // least eight bytes away and eighteen fit. The three 8-byte
                // copies happen one after another, so a later chunk sees an
                // earlier one's output when the match overlaps itself (the
                // C original's sequential `LZ4_memcpy` calls do the same).
                if offset >= 8 && match_at + 18 <= oend {
                    let c0: [u8; 8] = dst[match_at..match_at + 8].try_into().unwrap();
                    dst[op..op + 8].copy_from_slice(&c0);
                    let c1: [u8; 8] = dst[match_at + 8..match_at + 16].try_into().unwrap();
                    dst[op + 8..op + 16].copy_from_slice(&c1);
                    let c2: [u8; 2] = dst[match_at + 16..match_at + 18].try_into().unwrap();
                    dst[op + 16..op + 18].copy_from_slice(&c2);
                    op += length;
                    continue;
                }
            }

            // Copy the match within the block.
            let cpy = op + length;
            if cpy > oend {
                return None;
            }
            copy_match_inplace(dst, op, match_at, length, offset);
            op = cpy;
        }
    }

    // Safe decode loop: the remaining sequences. The C decoder asserts
    // `ip < iend` on entry; a block whose fast loop consumed the input
    // exactly ends here.
    if ip >= iend {
        return Some(op);
    }
    let mut done = false;
    loop {
        if done {
            break;
        }
        let token = src[ip];
        ip += 1;
        let mut length = (token >> 4) as usize; // literal length

        // Two-stage shortcut for the most common case.
        if length != 15 && ip < shortiend && shortoend.is_some_and(|e| op <= e) {
            let n = length.min(16);
            dst[op..op + n].copy_from_slice(&src[ip..ip + n]);
            op += length;
            ip += length;

            // Second stage: decode the full match info.
            length = (token & 15) as usize; // match length
            let offset = if ip + 2 <= iend {
                read16(src, ip) as usize
            } else {
                0
            };
            ip += 2;
            if offset == 0 || offset > op {
                return None;
            }
            let match_at = op - offset;

            if length != 15 && offset >= 8 && match_at + 18 <= oend {
                // As above: the chunks are copied one after another, so an
                // overlapping match sees the earlier chunks' output.
                let c0: [u8; 8] = dst[match_at..match_at + 8].try_into().unwrap();
                dst[op..op + 8].copy_from_slice(&c0);
                let c1: [u8; 8] = dst[match_at + 8..match_at + 16].try_into().unwrap();
                dst[op + 8..op + 16].copy_from_slice(&c1);
                let c2: [u8; 2] = dst[match_at + 16..match_at + 18].try_into().unwrap();
                dst[op + 16..op + 18].copy_from_slice(&c2);
                op += length + MINMATCH;
                continue;
            }

            // The second stage did not work out; the info is ready, so run
            // the match copy from here.
            let (nip, nop) = safe_match_copy(
                src, dst, ip, op, length, match_at, offset, iend, oend, false,
            )?;
            ip = nip;
            op = nop;
            continue;
        }

        // Decode the literal length.
        if length == 15 {
            let mut lip = ip;
            let addl = read_variable_length(src, &mut lip, iend.saturating_sub(15), true)?;
            ip = lip;
            length += addl;
        }

        // Copy the literals. The C condition is `cpy > oend - MFLIMIT ||
        // ip + length > iend - (2 + 1 + LASTLITERALS)`, i.e. the last run of
        // literals must end within 12 bytes of the output end and within
        // 8 bytes of the input end.
        let cpy = op + length;
        if cpy > oend.saturating_sub(12) || ip + length > iend.saturating_sub(8) {
            // Either parsing restriction hit: this must be the last run of
            // literals, consuming the input exactly.
            if ip + length != iend || cpy > oend {
                return None;
            }
            dst[op..cpy].copy_from_slice(&src[ip..ip + length]);
            ip += length;
            op = cpy;
            // The C decoder breaks here for a full decode: the block ends
            // with the last run of literals, whether or not the output is
            // full (`if (!partialDecoding || ...) break;`).
            done = true;
            continue;
        } else {
            wild_copy8(dst, op, src, ip, length);
            ip += length;
            op = cpy;
        }

        // Get the offset. A literal run that ended at the input end was the
        // last sequence: the C decoder breaks here (full decode), so no
        // offset follows. A short two-byte read mid-block means the block is
        // malformed (the C decoder reads past the end and its wrapped
        // `match = op - offset` check rejects the result).
        if ip >= iend {
            done = true;
            continue;
        }
        let offset = if ip + 2 <= iend {
            read16(src, ip) as usize
        } else {
            0
        };
        ip += 2;
        if offset == 0 || offset > op {
            return None;
        }
        let match_at = op - offset;

        // Get the match length.
        length = (token & 15) as usize;
        let (nip, nop) = safe_match_copy(
            src, dst, ip, op, length, match_at, offset, iend, oend, false,
        )?;
        ip = nip;
        op = nop;
    }

    Some(op)
}

/// The safe loop's literal copy and its end-of-block checks. Returns the new
/// `(ip, op)` and whether the block ended here (the C `break`).
fn safe_literal_copy(
    src: &[u8],
    dst: &mut [u8],
    ip: usize,
    op: usize,
    length: usize,
    iend: usize,
    oend: usize,
) -> Option<(usize, usize, bool)> {
    let cpy = op + length;
    if cpy > oend.saturating_sub(12) || ip + length > iend.saturating_sub(8) {
        // Must be the last run of literals. (The C original compares against
        // wrapped pointer arithmetic here; saturating at zero is equivalent
        // for the short blocks where the wrap could happen.)
        if ip + length != iend || cpy > oend {
            return None;
        }
        dst[op..cpy].copy_from_slice(&src[ip..ip + length]);
        Some((iend, cpy, true))
    } else {
        wild_copy8(dst, op, src, ip, length);
        Some((ip + length, cpy, false))
    }
}

/// The safe loop's match copy: the extended match length, then the copy.
/// Returns the new `(ip, op)`.
///
/// `length` is the raw token nibble when `decoded` is false (the variable-
/// length extension and `MINMATCH` are then added here, as the C original's
/// `_copy_match` does); the fast loop calls with `decoded` true because it
/// has already expanded the length and advanced `ip` past the extension.
// The parameter list mirrors the C decoder's copy state; bundling it into a
// struct would cost more than it saves on this hot path.
#[allow(clippy::too_many_arguments)]
fn safe_match_copy(
    src: &[u8],
    dst: &mut [u8],
    mut ip: usize,
    op: usize,
    mut length: usize,
    match_at: usize,
    offset: usize,
    iend: usize,
    oend: usize,
    decoded: bool,
) -> Option<(usize, usize)> {
    if !decoded {
        if length == 15 {
            let mut lip = ip;
            let addl = read_variable_length(src, &mut lip, iend.saturating_sub(4), false)?;
            ip = lip;
            length += addl;
        }
        length += MINMATCH;
    }

    let cpy = op + length;
    if cpy > oend {
        return None;
    }
    copy_match_inplace(dst, op, match_at, length, offset);
    Some((ip, cpy))
}

#[cfg(test)]
mod fast_loop_tests {
    use super::decode_block;

    #[test]
    fn a_sequence_ending_near_the_output_end_leaves_the_fast_loop() {
        // a 1-byte literal and a 89-byte match end 10 bytes before the end of a 100-byte
        // output (the match's safe copy); then 14 literals, whose 16-byte stripe copy in the
        // fast loop went past the output (a panic) instead of being refused
        let mut src = vec![0x1F, b'a', 0x01, 0x00, 70, 0xE0];
        src.extend_from_slice(&[b'b'; 14]);
        src.extend_from_slice(&[0x01, 0x00, 0x00, 0x00]);
        let mut dst = vec![0u8; 100];
        assert_eq!(decode_block(&src, &mut dst), None);
        // the same block with room for the literals decodes
        let mut src = vec![0x1F, b'a', 0x01, 0x00, 70, 0xA0];
        src.extend_from_slice(&[b'b'; 10]);
        let mut dst = vec![0u8; 100];
        assert_eq!(decode_block(&src, &mut dst), Some(100));
        assert!(dst[..90].iter().all(|&c| c == b'a') && dst[90..].iter().all(|&c| c == b'b'));
    }

    #[test]
    fn a_short_output_does_not_take_the_two_stage_shortcut() {
        // 4 literals for a 2-byte output, in a block long enough for the shortcut's input
        // test: its 16-byte stripe went past the output (a saturated `oend - 32` let op 0
        // through) instead of the literals being refused
        let mut src = vec![0x40, b'a', b'b', b'c', b'd', 0x01, 0x00];
        src.extend_from_slice(&[0u8; 14]);
        let mut dst = vec![0u8; 2];
        assert_eq!(decode_block(&src, &mut dst), None);
        // a valid 20-byte output from a 21-byte block: literals only
        let mut src = vec![0xF0, 5];
        src.extend_from_slice(b"twenty bytes of text");
        let mut dst = vec![0u8; 20];
        assert_eq!(decode_block(&src[..22], &mut dst), Some(20));
        assert_eq!(&dst, b"twenty bytes of text");
    }
}
