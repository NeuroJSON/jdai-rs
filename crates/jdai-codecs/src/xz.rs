// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The `.xz` container: the xz framing (stream header, blocks with an LZMA2
//! filter and a check, the index, and the stream footer) around LZMA2. This is
//! jdai's `.xz`, the one xz-utils and the C++ jdai write.
//!
//! Pure Rust, after the xz file format specification 1.2.1: LZMA2 comes from
//! jdai-lzma ([`lzma_sdk_rs::encode_lzma2`]/[`lzma_sdk_rs::decode_lzma2`]), the
//! framing is here. The encoder is not xz-utils', so the bytes written differ
//! from liblzma's, but the stream is the standard one and any xz reads it; the
//! C++ `test_codec.cpp` checks decompression, not byte-identical compression,
//! for this family.
//!
//! Writing: one stream, one block per GiB of input (none for empty input), each
//! LZMA2 with a CRC-32 check, as jdai's `xz_compress` sets (`XZ_CHECK_CRC32`).
//! Reading: concatenated streams and stream padding; blocks of LZMA2, with
//! the delta filter before it or not; the CRC-32, CRC-64 and SHA-256 checks
//! verified (others, which xz-utils never writes, are skipped, as the `xz` tool
//! skips them); and every size, header checksum and index record checked
//! against the blocks. BCJ filters are not read. The holder's zmat writes `.xz`
//! streams with a corrupt stream-header checksum (the `xz` tool rejects them
//! too); they are rejected here, exactly as in the C++ build.

use lzma_sdk_rs::{decode_lzma2, encode_lzma2, lzma2_dict_byte, LzmaProps};

use crate::checksums::{crc32, crc64, sha256};
use crate::{BadData, Result};

const MAGIC: [u8; 6] = [0xFD, b'7', b'z', b'X', b'Z', 0x00];
const FOOTER_MAGIC: [u8; 2] = *b"YZ";
/// The check this writes: CRC-32.
const CHECK_CRC32: u8 = 0x01;
const CHECK_CRC64: u8 = 0x04;
const CHECK_SHA256: u8 = 0x0A;
const FILTER_DELTA: u64 = 0x03;
const FILTER_LZMA2: u64 = 0x21;
/// The most input one written block holds; the LZMA encoder counts positions
/// in 32 bits.
const BLOCK_MAX: usize = 1 << 30;
/// The most output a stream may make when the caller does not know its size
/// (as `.lzip`'s `MAX_AUTO`).
pub const MAX_AUTO: usize = 1 << 30;

fn bad(what: &str) -> BadData {
    BadData(format!("xz decompression failed: {what}"))
}

/// The level capped into xz's preset range 0..9, as jdai's `clamp_level`.
fn clamp_level(level: i32) -> u32 {
    level.clamp(0, 9) as u32
}

/// Append `v` as an xz variable-length integer: 7 bits a byte, low first.
fn put_vli(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Read an xz variable-length integer at `*pos`: at most 9 bytes (63 bits), with
/// no needless trailing zero byte.
fn get_vli(p: &[u8], pos: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for i in 0..9 {
        let b = *p.get(*pos).ok_or_else(|| bad("truncated"))?;
        *pos += 1;
        v |= u64::from(b & 0x7F) << (7 * i);
        if b & 0x80 == 0 {
            if b == 0 && i > 0 {
                return Err(bad("a size is not minimally encoded"));
            }
            return Ok(v);
        }
    }
    Err(bad("a size is too large"))
}

fn le32(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([p[at], p[at + 1], p[at + 2], p[at + 3]])
}

/// The byte count of a check of type `check` (the table in the specification).
fn check_size(check: u8) -> usize {
    match check {
        0 => 0,
        1..=3 => 4,
        4..=6 => 8,
        7..=9 => 16,
        10..=12 => 32,
        _ => 64,
    }
}

/// Compress `p` into an `.xz` stream: the xz framing around LZMA2, with a
/// CRC-32 check, as jdai's `xz_compress` writes it.
///
/// # Errors
///
/// None in practice: the result is a `Result` as the other codecs' are.
pub fn xz_compress(p: &[u8], level: i32) -> Result<Vec<u8>> {
    // xz's preset 0 is still LZMA2; jdai's level 0 means "the default", so a
    // non-positive level becomes xz's own default preset, 6
    let preset = if level > 0 { clamp_level(level) } else { 6 };
    let flags = [0x00, CHECK_CRC32];

    let mut out = Vec::with_capacity(p.len() / 3 + 64);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&flags);
    out.extend_from_slice(&crc32(&flags, 0).to_le_bytes());

    let mut records = Vec::new();
    for piece in p.chunks(BLOCK_MAX) {
        let props = LzmaProps::for_level(preset, piece.len() as u32);
        // the block header: its size, no flags (one filter, sizes in the index
        // only), LZMA2 with its one dictionary byte, padding, its CRC-32
        let mut header = vec![0x02, 0x00, FILTER_LZMA2 as u8, 0x01];
        header.push(lzma2_dict_byte(props.dict_size));
        header.resize(8, 0);
        header.extend_from_slice(&crc32(&header, 0).to_le_bytes());

        let data = encode_lzma2(piece, &props);
        out.extend_from_slice(&header);
        out.extend_from_slice(&data);
        out.resize(out.len() + (4 - data.len() % 4) % 4, 0);
        out.extend_from_slice(&crc32(piece, 0).to_le_bytes());
        records.push(((header.len() + data.len() + 4) as u64, piece.len() as u64));
    }

    let index_start = out.len();
    out.push(0x00);
    put_vli(&mut out, records.len() as u64);
    for &(unpadded, size) in &records {
        put_vli(&mut out, unpadded);
        put_vli(&mut out, size);
    }
    out.resize(out.len() + (4 - (out.len() - index_start) % 4) % 4, 0);
    let index_crc = crc32(&out[index_start..], 0);
    out.extend_from_slice(&index_crc.to_le_bytes());
    let index_size = out.len() - index_start;

    let mut footer = Vec::with_capacity(6);
    footer.extend_from_slice(&((index_size / 4 - 1) as u32).to_le_bytes());
    footer.extend_from_slice(&flags);
    out.extend_from_slice(&crc32(&footer, 0).to_le_bytes());
    out.extend_from_slice(&footer);
    out.extend_from_slice(&FOOTER_MAGIC);
    Ok(out)
}

/// Decompress `.xz` data: one or more streams, with stream padding between and
/// after them. `expected` is the decompressed size the caller knows, when it
/// knows it, and the output may not grow past it; without it (0) the output is
/// capped at [`MAX_AUTO`], as `.lzip`'s is, since a few bytes of LZMA2 can claim
/// megabytes.
///
/// # Errors
///
/// [`BadData`] when the data is not a valid xz stream, a checksum or size does
/// not match, it is truncated, the output would pass the cap, or a block uses a
/// filter other than LZMA2 and delta. A zmat `.xz` (corrupt stream-header checksum) is rejected here, as the
/// `xz` tool and the C++ build reject it.
pub fn xz_decompress(p: &[u8], expected: usize) -> Result<Vec<u8>> {
    let cap = if expected > 0 { expected } else { MAX_AUTO };
    let mut out = Vec::new();
    let mut pos = 0;
    loop {
        pos = decode_stream(p, pos, &mut out, cap)?;
        // stream padding: zero bytes, a multiple of four, then another stream or
        // the end
        let start = pos;
        while p.get(pos) == Some(&0) {
            pos += 1;
        }
        if !(pos - start).is_multiple_of(4) {
            return Err(bad("stream padding is not a multiple of four bytes"));
        }
        if pos == p.len() {
            return Ok(out);
        }
    }
}

/// Decode the stream at `start` onto `out`; return where it ends.
fn decode_stream(p: &[u8], start: usize, out: &mut Vec<u8>, cap: usize) -> Result<usize> {
    let header = p.get(start..start + 12).ok_or_else(|| bad("truncated"))?;
    if header[..6] != MAGIC {
        return Err(bad("not an xz stream"));
    }
    let flags = [header[6], header[7]];
    if crc32(&flags, 0) != le32(header, 8) {
        return Err(bad("the stream header checksum does not match"));
    }
    if flags[0] != 0 || flags[1] > 0x0F {
        return Err(bad("unsupported stream flags"));
    }
    let check = flags[1];

    let mut pos = start + 12;
    let mut records: Vec<(u64, u64)> = Vec::new();
    // the blocks, up to the index indicator
    while *p.get(pos).ok_or_else(|| bad("truncated"))? != 0 {
        let rec = decode_block(p, &mut pos, check, out, cap)?;
        records.push(rec);
    }

    // the index: the indicator, the record count, the records, padding, CRC-32
    let index_start = pos;
    pos += 1;
    let count = get_vli(p, &mut pos)?;
    if count != records.len() as u64 {
        return Err(bad("the index does not match the blocks"));
    }
    for &(unpadded, size) in &records {
        if get_vli(p, &mut pos)? != unpadded || get_vli(p, &mut pos)? != size {
            return Err(bad("the index does not match the blocks"));
        }
    }
    while !(pos - index_start).is_multiple_of(4) {
        if *p.get(pos).ok_or_else(|| bad("truncated"))? != 0 {
            return Err(bad("nonzero index padding"));
        }
        pos += 1;
    }
    let crc = p.get(pos..pos + 4).ok_or_else(|| bad("truncated"))?;
    if crc32(&p[index_start..pos], 0) != le32(crc, 0) {
        return Err(bad("the index checksum does not match"));
    }
    pos += 4;
    let index_size = pos - index_start;

    // the footer: CRC-32, backward size, the flags again, "YZ"
    let footer = p.get(pos..pos + 12).ok_or_else(|| bad("truncated"))?;
    if footer[10..] != FOOTER_MAGIC {
        return Err(bad("no stream footer"));
    }
    if crc32(&footer[4..10], 0) != le32(footer, 0) {
        return Err(bad("the stream footer checksum does not match"));
    }
    if (le32(footer, 4) as usize + 1) * 4 != index_size {
        return Err(bad("the stream footer does not match the index"));
    }
    if footer[8..10] != flags {
        return Err(bad("the stream footer flags differ from the header's"));
    }
    Ok(pos + 12)
}

/// Decode the block at `*pos` onto `out`, verifying its check; return its index
/// record (unpadded size, uncompressed size). The output may not pass `cap`.
fn decode_block(
    p: &[u8],
    pos: &mut usize,
    check: u8,
    out: &mut Vec<u8>,
    cap: usize,
) -> Result<(u64, u64)> {
    let start = *pos;
    let header_size = (usize::from(p[start]) + 1) * 4;
    let header = p
        .get(start..start + header_size)
        .ok_or_else(|| bad("truncated"))?;
    let body = header_size - 4;
    if crc32(&header[..body], 0) != le32(header, body) {
        return Err(bad("a block header checksum does not match"));
    }
    let flags = header[1];
    if flags & 0x3C != 0 {
        return Err(bad("unsupported block flags"));
    }
    let mut hp = 2;
    let compressed_size = if flags & 0x40 != 0 {
        Some(get_vli(&header[..body], &mut hp)?)
    } else {
        None
    };
    let uncompressed_size = if flags & 0x80 != 0 {
        Some(get_vli(&header[..body], &mut hp)?)
    } else {
        None
    };

    // the filter chain: delta filters, then LZMA2 last
    let num_filters = usize::from(flags & 0x03) + 1;
    let mut deltas = Vec::new();
    for i in 0..num_filters {
        let id = get_vli(&header[..body], &mut hp)?;
        let size = get_vli(&header[..body], &mut hp)? as usize;
        let props = header
            .get(hp..hp + size)
            .filter(|_| hp + size <= body)
            .ok_or_else(|| bad("a block header is truncated"))?;
        hp += size;
        let last = i + 1 == num_filters;
        match (id, size, last) {
            (FILTER_LZMA2, 1, true) if props[0] <= 40 => {}
            (FILTER_DELTA, 1, false) => deltas.push(usize::from(props[0]) + 1),
            (FILTER_LZMA2 | FILTER_DELTA, _, _) => {
                return Err(bad("invalid filter properties"));
            }
            _ => return Err(bad(&format!("unsupported filter 0x{id:X}"))),
        }
    }
    if header[hp..body].iter().any(|&b| b != 0) {
        return Err(bad("nonzero block header padding"));
    }

    // the LZMA2 data, padding to four bytes, the check
    let data_start = start + header_size;
    let out_start = out.len();
    let limit = match uncompressed_size {
        Some(n) => out_start.saturating_add(usize::try_from(n).unwrap_or(usize::MAX)),
        None => usize::MAX,
    }
    .min(cap);
    let used = decode_lzma2(&p[data_start..], out, limit)
        .map_err(|_| bad("corrupt LZMA2 data, or past the size limit"))?;
    let decoded = (out.len() - out_start) as u64;
    if compressed_size.is_some_and(|n| n != used as u64)
        || uncompressed_size.is_some_and(|n| n != decoded)
    {
        return Err(bad("a block's size differs from its header's"));
    }
    let mut q = data_start + used;
    while !(q - data_start).is_multiple_of(4) {
        if *p.get(q).ok_or_else(|| bad("truncated"))? != 0 {
            return Err(bad("nonzero block padding"));
        }
        q += 1;
    }

    // undo the delta filters, the one nearest LZMA2 first
    for &dist in deltas.iter().rev() {
        let block = &mut out[out_start..];
        for i in dist..block.len() {
            block[i] = block[i].wrapping_add(block[i - dist]);
        }
    }

    let csize = check_size(check);
    let value = p.get(q..q + csize).ok_or_else(|| bad("truncated"))?;
    let data = &out[out_start..];
    let ok = match check {
        0x00 => true,
        CHECK_CRC32 => crc32(data, 0).to_le_bytes() == value,
        CHECK_CRC64 => crc64(data, 0).to_le_bytes() == value,
        CHECK_SHA256 => sha256(data) == value,
        // a check xz-utils does not know either: not verified, as `xz` does not
        _ => true,
    };
    if !ok {
        return Err(bad("the data does not match its check"));
    }
    *pos = q + csize;
    let unpadded = (header_size + used + csize) as u64;
    Ok((unpadded, decoded))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_round_trip_through_the_container() {
        for level in [0, 1, 6, 9] {
            let data = b"the quick brown fox jumps over the lazy dog. ".repeat(40);
            let c = xz_compress(&data, level).expect("it compresses");
            // the xz magic
            assert_eq!(&c[..6], b"\xfd7zXZ\x00");
            let back = xz_decompress(&c, 0).expect("it decompresses");
            assert_eq!(back, data, "level {level} round trip");
        }
    }

    #[test]
    fn compressing_is_smaller() {
        let data = vec![0u8; 100_000];
        let c = xz_compress(&data, 6).expect("it compresses");
        assert!(c.len() < data.len() / 10, "{} is not much smaller", c.len());
    }

    #[test]
    fn garbage_is_an_error() {
        assert!(xz_decompress(b"not an xz stream", 0).is_err());
        assert!(xz_decompress(&[], 0).is_err());
    }

    #[test]
    fn empty_stays_empty() {
        let c = xz_compress(b"", 6).expect("it compresses");
        let back = xz_decompress(&c, 0).expect("it decompresses");
        assert!(back.is_empty());
    }

    #[test]
    fn the_output_is_capped() {
        let data = vec![7u8; 100_000];
        let c = xz_compress(&data, 6).expect("it compresses");
        assert_eq!(xz_decompress(&c, data.len()).expect("it fits"), data);
        assert!(xz_decompress(&c, data.len() - 1).is_err());
    }
}
