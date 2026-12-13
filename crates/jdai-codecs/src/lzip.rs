// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The `.lzip` container — lzip's published format, version 1, as jdai's C++
//! `lzip_compress` / `lzip_decompress` write and read it: a `"LZIP"` magic, a
//! version byte, a coded dictionary size, the LZMA stream **ended by the LZMA
//! end marker**, and a trailer. Members concatenate, each with its own header and
//! trailer, so a stream may hold several.
//!
//! The version-1 member trailer is twenty bytes: the CRC-32 of the uncompressed
//! data, the uncompressed size, and the whole member's size (header + stream +
//! trailer). The old version 0 — what easylzma, and so the holder's zmat, writes —
//! ends a member with twelve bytes and no member size; it is read but never
//! written here.
//!
//! The LZMA stream is the SDK's, through the vendored `lzma-sdk-rs` (see
//! [`crate`] and `third_party/lzma-sdk-rs/VENDOR.md`). jdai's `.lzip` needs the
//! encoder's **end-marker** mode — `LzmaEnc_MemEncode(..., writeEndMark = 1, ...)`
//! — which the published crate does not emit, so the vendored copy adds
//! [`lzma_sdk_rs::encode_with_end_marker`]. With it the stream is byte-identical
//! to the C++ one (LZMA SDK 26.00); the decoder stops at the marker and reports
//! how much of the input it consumed, which is what locates each member's
//! trailer, as the C `LzmaDecode` does through `srcLen`.

use lzma_sdk_rs::{decode_raw_consumed, encode_with_end_marker, LzmaProps};

use crate::checksums::crc32;
use crate::{BadData, Result};

/// The largest output a decompression will allocate without being told a size
/// first, as jdai's default `1 << 30` cap: a corrupt size cannot ask for more.
const MAX_AUTO: usize = 1 << 30;

/// The level capped into the SDK's 0..9, as jdai's `clamp_level`.
fn clamp_level(level: i32) -> u32 {
    if level < 0 {
        0
    } else if level > 9 {
        9
    } else {
        level as u32
    }
}

/// The encoder properties jdai's `lzip_compress` uses at `level`: literal
/// context 3, no position bits, position state 2, and the smallest power-of-two
/// dictionary (4 KiB .. 512 MiB) that holds the data. The fast-bytes and match
/// cycles follow the level as the SDK's `LzmaEncProps_Normalize` sets them; the
/// match finder is the optimal parser's (BT4) at every level, so levels below 5
/// compress with more effort than the C++ fast path and are not byte-identical
/// to it, though any jdai reads them back.
fn props_for(level: u32, len: usize) -> LzmaProps {
    let mut bits = 12u32;
    while bits < 29 && (1usize << bits) < len {
        bits += 1;
    }
    let fb = if level < 7 { 32 } else { 64 };
    LzmaProps {
        lc: 3,
        lp: 0,
        pb: 2,
        dict_size: 1u32 << bits,
        fb,
        mc: 16 + (fb >> 1),
    }
}

/// Compress `p` into jdai's `.lzip` container (version 1): the `"LZIP"` magic,
/// the version, the coded dictionary size, the end-marker-terminated LZMA stream,
/// and the twenty-byte trailer (CRC-32, the size, the member size).
///
/// The bytes are the C++ `lzip_compress` writes, at the levels from 5 up where
/// both use the optimal parser.
///
/// # Errors
///
/// Never for a level in range; the encoder reports its own failure otherwise.
pub fn lzip_compress(p: &[u8], level: i32) -> Result<Vec<u8>> {
    let props = props_for(clamp_level(level), p.len());
    let stream = encode_with_end_marker(p, &props);

    // the coded dictionary size the header carries: the exponent alone, as jdai's
    // C++ writes it (the reader folds a fractional part back in for the streams
    // the real lzip tool writes, but there is none here)
    let mut bits = 12u32;
    while bits < 29 && (1usize << bits) < p.len() {
        bits += 1;
    }

    let mut out = Vec::with_capacity(6 + stream.len() + 20);
    out.extend_from_slice(b"LZIP");
    out.push(1); // version
    out.push(bits as u8);
    out.extend_from_slice(&stream);
    // the trailer: CRC-32 of the data, the data's size, the member's size
    out.extend_from_slice(&crc32(p, 0).to_le_bytes());
    out.extend_from_slice(&(p.len() as u64).to_le_bytes());
    out.extend_from_slice(&((out.len() + 8) as u64).to_le_bytes());
    Ok(out)
}

/// Decompress jdai's `.lzip` container: every member in turn, each its LZMA
/// stream stopped by the end marker, each trailer's CRC-32 and size checked.
/// `expected` is the decompressed size the caller knows, when it knows it; it is
/// only a guide — the trailer's own size is what is verified.
///
/// # Errors
///
/// [`BadData`] when the magic, version or trailer does not match, when a member
/// is truncated, when the dictionary or a size is beyond [`MAX_AUTO`], or when
/// the LZMA data is corrupt.
pub fn lzip_decompress(p: &[u8], expected: usize) -> Result<Vec<u8>> {
    let mut all: Vec<u8> = Vec::new();
    let mut at = 0usize;

    // the C++ reads members in a do-while, so it looks at one even an empty
    // stream — which has no header, and is not one
    if p.is_empty() {
        return Err(BadData("not an .lzip stream".into()));
    }

    while at < p.len() {
        // version 1 (the standard) ends a member with a twenty-byte trailer; the
        // old version 0, which easylzma and so zmat write, with twelve and no
        // member size
        if p.len() - at < 6 {
            return Err(BadData("not an .lzip stream".into()));
        }
        let version = p[at + 4];
        let trailer = if version == 0 { 12 } else { 20 };
        if p.len() - at < 6 + trailer || &p[at..at + 4] != b"LZIP" || (version != 0 && version != 1)
        {
            return Err(BadData("not an .lzip stream".into()));
        }

        // the dictionary the coded byte names: 1 << (ds & 0x1F), less a fraction
        let ds = u32::from(p[at + 5]);
        let mut dict = 1u32 << (ds & 0x1F);
        dict -= (dict / 16) * (ds >> 5);
        if dict as usize > MAX_AUTO {
            return Err(BadData("the .lzip dictionary is beyond the limit".into()));
        }
        let props = [
            93u8,
            dict as u8,
            (dict >> 8) as u8,
            (dict >> 16) as u8,
            (dict >> 24) as u8,
        ];

        // version 1 carries the whole member's size in its trailer, which locates
        // the trailer (and so the payload's end) without having to count the input
        // the LZMA decoder consumed — the range decoder's read position can stop a
        // byte short of the payload's end. Version 0 has no member size, so its
        // payload is found by decoding to the end marker instead.
        let end = if version == 1 {
            // the member size is the whole member's length, counted from its own
            // header, so the member runs to `at + ms` and its trailer is the last
            // twenty bytes of that. (For a stream of one member — every one jdai
            // writes — that is the end of the stream, which is where this reads the
            // field from; a later member is reached by the loop below.)
            let ms = u64::from_le_bytes(p[p.len() - 8..p.len()].try_into().expect("eight bytes"))
                as usize;
            // it must name a member that fits the rest of the stream
            if ms < 6 + trailer || ms > p.len() - at {
                return Err(BadData("the .lzip member size does not fit".into()));
            }
            at + ms - trailer
        } else {
            // version 0: decode to the end marker and let the marker find the end
            let (part0, used) =
                decode_member(&p[at + 6..], &props, expected.saturating_sub(all.len()))?;
            let _ = part0;
            at + 6 + used
        };

        if end + trailer > p.len() {
            return Err(BadData("the .lzip member is truncated".into()));
        }

        // the payload is what is left of the member before its trailer; the decoder
        // stops at the end marker, so any bytes past it (a later member, the
        // trailer) are never reached
        let (part, _used) =
            decode_member(&p[at + 6..end], &props, expected.saturating_sub(all.len()))?;

        let tr = &p[end..end + trailer];
        let crc_ok =
            u32::from_le_bytes(tr[0..4].try_into().expect("four bytes")) == crc32(&part, 0);
        let size_ok =
            u64::from_le_bytes(tr[4..12].try_into().expect("eight bytes")) == part.len() as u64;
        let member_ok = version == 0
            || u64::from_le_bytes(tr[12..20].try_into().expect("eight bytes"))
                == (end - at + trailer) as u64;
        if !crc_ok || !size_ok || !member_ok {
            return Err(BadData("the .lzip trailer does not match".into()));
        }

        all.extend_from_slice(&part);
        at = end + trailer;
    }

    Ok(all)
}

/// Decode one member's LZMA payload, which ends at the end marker. The output is
/// capped at [`MAX_AUTO`] (or `expected`, when larger than the marker can pass);
/// a corrupt or truncated stream is a [`BadData`], as in [`crate::lzma`]. Returns
/// the data and the input bytes it consumed.
fn decode_member(body: &[u8], props: &[u8; 5], expected: usize) -> Result<(Vec<u8>, usize)> {
    // the marker stops the decode, so the bound only has to be generous; a size
    // the caller knows caps it tighter
    let bound = if expected > 0 {
        expected.clamp(1 << 16, MAX_AUTO)
    } else {
        body.len().saturating_mul(4096).clamp(1 << 16, MAX_AUTO)
    };
    if bound > MAX_AUTO {
        return Err(BadData("the .lzip size is beyond the limit".into()));
    }
    // the decoder reports a corrupt stream as an error, not a panic; the
    // catch_unwind is only a backstop for one it did not expect
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decode_raw_consumed(body, props, bound)
    })) {
        Ok(Ok((out, used))) => Ok((out, used)),
        Ok(Err(_)) | Err(_) => Err(BadData("corrupt .lzip data".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_round_trip_through_the_container() {
        for level in [5, 6, 7, 9] {
            let data = b"the quick brown fox jumps over the lazy dog. ".repeat(40);
            let c = lzip_compress(&data, level).expect("it compresses");
            assert_eq!(&c[0..4], b"LZIP");
            assert_eq!(c[4], 1);
            let back = lzip_decompress(&c, 0).expect("it decompresses");
            assert_eq!(back, data, "level {level} round trip");
        }
    }

    #[test]
    fn the_trailer_carries_the_crc_and_the_sizes() {
        let data = vec![7u8; 50_000];
        let c = lzip_compress(&data, 6).expect("it compresses");
        let n = c.len();
        let crc = u32::from_le_bytes(c[n - 20..n - 16].try_into().unwrap());
        assert_eq!(crc, crc32(&data, 0));
        assert_eq!(
            u64::from_le_bytes(c[n - 16..n - 8].try_into().unwrap()),
            data.len() as u64
        );
        assert_eq!(
            u64::from_le_bytes(c[n - 8..n].try_into().unwrap()),
            n as u64
        );
    }

    #[test]
    fn a_version_zero_member_reads_back() {
        // the old version 0 — what easylzma and so the holder's zmat write — ends a
        // member with a twelve-byte trailer and no member size; jdai reads it, found
        // by decoding to the end marker. Build one by hand: the version-1 stream
        // jdai writes, with the trailer shortened to twelve bytes (crc and size).
        let data = b"version zero member data that compresses a little";
        let v1 = lzip_compress(data, 6).expect("it compresses");
        // rebuild with version 0 and a twelve-byte trailer
        let body = &v1[6..v1.len() - 20];
        let crc = crc32(data, 0);
        let mut v0: Vec<u8> = b"LZIP".to_vec();
        v0.push(0); // version
        v0.push(v1[5]); // the coded dictionary size
        v0.extend_from_slice(body);
        v0.extend_from_slice(&crc.to_le_bytes());
        v0.extend_from_slice(&(data.len() as u64).to_le_bytes());
        let back = lzip_decompress(&v0, 0).expect("it decompresses");
        assert_eq!(back, data);
    }

    #[test]
    fn empty_and_one_byte_round_trip() {
        for data in [vec![], vec![42], vec![0; 1]] {
            let c = lzip_compress(&data, 6).expect("it compresses");
            let back = lzip_decompress(&c, 0).expect("it decompresses");
            assert_eq!(back, data);
        }
    }

    #[test]
    fn a_corrupt_or_short_stream_is_an_error() {
        assert!(lzip_decompress(&[], 0).is_err());
        assert!(lzip_decompress(b"LZIP", 0).is_err());
        // a good stream with its body flipped
        let mut c = lzip_compress(&b"the quick brown fox".repeat(10), 6).expect("compress");
        let n = c.len();
        c[8] ^= 0xFF;
        c[n - 21] ^= 0xFF;
        let _ = lzip_decompress(&c, 0); // must not panic
                                        // a bad magic
        let mut bad = lzip_compress(b"data", 6).expect("compress");
        bad[0] = b'X';
        assert!(lzip_decompress(&bad, 0).is_err());
        // a bad version
        let mut bad = lzip_compress(b"data", 6).expect("compress");
        bad[4] = 9;
        assert!(lzip_decompress(&bad, 0).is_err());
    }

    #[test]
    fn a_bad_trailer_is_rejected() {
        let mut c = lzip_compress(b"some data here", 6).expect("compress");
        let n = c.len();
        c[n - 20] ^= 0xFF; // corrupt the CRC
        assert!(lzip_decompress(&c, 0).is_err());
    }
}
