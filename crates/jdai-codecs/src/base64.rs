// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Base64 (RFC 4648) with the line modes and the tolerant decoding of
//! jdai's `zmat.cpp`: mode 1 is one line, mode 2 a newline after every 72
//! characters, mode 3 and a final newline; decoding skips everything outside
//! the alphabet (line breaks, spaces) the way zmat does, and the rest must
//! come in fours.

use crate::{BadData, Result};

/// The RFC 4648 alphabet.
const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Each byte's 6-bit value, -1 outside the alphabet ('=' included).
fn b64val() -> [i8; 256] {
    let mut v = [-1i8; 256];
    for (k, &c) in B64.iter().enumerate() {
        v[c as usize] = k as i8;
    }
    v
}

/// The most characters [`encode_into`] writes for `n` bytes in a mode.
pub fn encode_bound(n: usize, mode: i32) -> usize {
    let nchar = n.div_ceil(3) * 4;
    nchar + if mode > 1 { nchar / 72 + 1 } else { 0 }
}

/// Encode whole triples into `dst` (which must hold `encode_bound` bytes of
/// room from its current end); returns the count written.
pub fn encode_into(p: &[u8], dst: &mut Vec<u8>, mode: i32) -> usize {
    let n = p.len();
    let start = dst.len();
    dst.reserve(encode_bound(n, mode));
    let ntri = n / 3;
    let tail = n % 3;
    let nchar = n.div_ceil(3) * 4;

    // mode 2 and 3: a newline after every 72 characters (18 triples);
    // mode 3 also ends with one
    if mode > 1 {
        let mut t = 0;
        while t + 18 <= ntri {
            triples(&p[3 * t..3 * t + 54], dst);
            dst.push(b'\n');
            t += 18;
        }
        triples(&p[3 * t..3 * ntri], dst);
    } else {
        triples(&p[..3 * ntri], dst);
    }

    if tail > 0 {
        let v = (p[3 * ntri] as u32) << 16
            | if tail > 1 {
                (p[3 * ntri + 1] as u32) << 8
            } else {
                0
            };
        dst.push(B64[(v >> 18) as usize & 63]);
        dst.push(B64[(v >> 12) as usize & 63]);
        dst.push(if tail > 1 {
            B64[(v >> 6) as usize & 63]
        } else {
            b'='
        });
        dst.push(b'=');
        // zmat ends a line the tail completes with a newline only in mode 3
        if mode > 2 && nchar.is_multiple_of(72) {
            dst.push(b'\n');
        }
    }

    if mode > 2 && !nchar.is_multiple_of(72) {
        dst.push(b'\n');
    }

    dst.len() - start
}

/// Encode as base64 in a mode (1: one line, 2: newlines every 72 characters,
/// 3: and a final newline).
pub fn encode(p: &[u8], mode: i32) -> Vec<u8> {
    let mut out = Vec::with_capacity(encode_bound(p.len(), mode));
    encode_into(p, &mut out, mode);
    out
}

/// Encode whole triples (4*ntri characters out of 3*ntri bytes).
fn triples(p: &[u8], dst: &mut Vec<u8>) {
    // 16 triples at a time through a stack block, appended at once (a push
    // per character checked the capacity 4 times a triple)
    let mut blocks = p.chunks_exact(48);
    for blk in &mut blocks {
        let mut o = [0u8; 64];
        for (t, c) in blk.chunks_exact(3).zip(o.chunks_exact_mut(4)) {
            let v = (t[0] as u32) << 16 | (t[1] as u32) << 8 | t[2] as u32;
            c[0] = B64[(v >> 18) as usize & 63];
            c[1] = B64[(v >> 12) as usize & 63];
            c[2] = B64[(v >> 6) as usize & 63];
            c[3] = B64[v as usize & 63];
        }
        dst.extend_from_slice(&o);
    }
    for t in blocks.remainder().chunks_exact(3) {
        let v = (t[0] as u32) << 16 | (t[1] as u32) << 8 | t[2] as u32;
        dst.push(B64[(v >> 18) as usize & 63]);
        dst.push(B64[(v >> 12) as usize & 63]);
        dst.push(B64[(v >> 6) as usize & 63]);
        dst.push(B64[v as usize & 63]);
    }
}

/// What [`decode_clean`] found: all right, a byte outside the alphabet,
/// padding before the end, or a length that is not a multiple of four.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    Ok,
    Other,
    Padding,
    Length,
}

/// Decode base64 of the alphabet and '=' only (length a multiple of four)
/// into `out`, which is resized to the decoded length; the C++'s one-pass
/// loop, `Other` at the first byte outside the alphabet.
fn decode_clean(s: &[u8], out: &mut Vec<u8>) -> Status {
    let n = s.len();
    if n == 0 || !n.is_multiple_of(4) {
        return Status::Length;
    }
    let table = b64val();
    let pad = if s[n - 1] == b'=' {
        if s[n - 2] == b'=' {
            2
        } else {
            1
        }
    } else {
        0
    };
    let len = n / 4 * 3 - pad;
    if out.is_empty() {
        // zeroed by the allocator (fresh pages for a large payload), not by
        // a pass of writes the decode then overwrites
        *out = vec![0u8; len];
    } else {
        out.resize(len, 0);
    }
    let body = n - 4;

    // four characters to three bytes through fixed-size chunks (no index
    // checks inside); one test of the four table values' sign bits
    for (c, o) in s[..body]
        .chunks_exact(4)
        .zip(out[..body / 4 * 3].chunks_exact_mut(3))
    {
        let q = [
            table[c[0] as usize],
            table[c[1] as usize],
            table[c[2] as usize],
            table[c[3] as usize],
        ];
        if (q[0] | q[1] | q[2] | q[3]) < 0 {
            return if c.contains(&b'=') {
                Status::Padding
            } else {
                Status::Other
            };
        }
        let v = (q[0] as u32) << 18 | (q[1] as u32) << 12 | (q[2] as u32) << 6 | q[3] as u32;
        o[0] = (v >> 16) as u8;
        o[1] = (v >> 8) as u8;
        o[2] = v as u8;
    }
    let d = body / 4 * 3;

    let mut q = [0i32; 4];
    for k in 0..4 {
        let c = s[body + k];
        q[k] = if c == b'=' && k + pad >= 4 {
            0
        } else {
            table[c as usize] as i32
        };
        if q[k] < 0 {
            return if c == b'=' {
                Status::Padding
            } else {
                Status::Other
            };
        }
    }

    let v = (q[0] as u32) << 18 | (q[1] as u32) << 12 | (q[2] as u32) << 6 | q[3] as u32;
    let bytes = [(v >> 16) as u8, (v >> 8) as u8, v as u8];
    out[d..d + 3 - pad].copy_from_slice(&bytes[..3 - pad]);

    Status::Ok
}

fn decode_error(st: Status) -> BadData {
    BadData(match st {
        Status::Padding => "base64: padding before the end".into(),
        _ => "base64: the encoded length is not a multiple of 4".into(),
    })
}

/// Decode base64 into `out` (resized to the decoded length): characters
/// outside the alphabet are skipped, as zmat does.
pub fn decode_into(p: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let mut st = decode_clean(p, out);
    if st == Status::Ok {
        return Ok(());
    }
    if st == Status::Padding {
        return Err(decode_error(st));
    }
    // characters outside the alphabet (line breaks, spaces, ...) are skipped
    let table = b64val();
    let q: Vec<u8> = p
        .iter()
        .copied()
        .filter(|&c| table[c as usize] >= 0 || c == b'=')
        .collect();
    st = decode_clean(&q, out);
    if st != Status::Ok {
        return Err(decode_error(if st == Status::Other {
            Status::Padding
        } else {
            st
        }));
    }
    Ok(())
}

/// Decode base64; characters outside the alphabet are skipped.
pub fn decode(p: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    decode_into(p, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc_vectors() {
        assert_eq!(encode(b"", 1), b"");
        assert_eq!(encode(b"f", 1), b"Zg==");
        assert_eq!(encode(b"fo", 1), b"Zm8=");
        assert_eq!(encode(b"foo", 1), b"Zm9v");
        assert_eq!(encode(b"foob", 1), b"Zm9vYg==");
        assert_eq!(encode(b"fooba", 1), b"Zm9vYmE=");
        assert_eq!(encode(b"foobar", 1), b"Zm9vYmFy");
        for s in [&b""[..], b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar"] {
            let enc = encode(s, 1);
            if s.is_empty() {
                // jdai rejects an empty encoding: its length is not a multiple of 4
                assert!(enc.is_empty());
                assert!(decode(&enc).is_err());
                continue;
            }
            assert_eq!(decode(&enc).unwrap(), s);
        }
    }

    #[test]
    fn line_modes() {
        let data: Vec<u8> = (0..300).map(|i| i as u8).collect();
        let m2 = encode(&data, 2);
        // newlines after every 72 characters
        let lines: Vec<&[u8]> = m2.split(|&c| c == b'\n').collect();
        assert!(lines.iter().all(|l| l.len() <= 72));
        assert_eq!(decode(&m2).unwrap(), data);
        let m3 = encode(&data, 3);
        assert!(m3.ends_with(b"\n"));
        assert_eq!(decode(&m3).unwrap(), data);
        // 300 bytes = 100 triples = 400 characters: 5 full lines of 72, then 64
        assert_eq!(encode_bound(300, 3), 400 + 400 / 72 + 1);
    }

    #[test]
    fn decode_skips_foreign_characters() {
        let enc = encode(&(0..100u32).map(|i| i as u8).collect::<Vec<u8>>(), 1);
        let mut mixed = Vec::new();
        for (i, &c) in enc.iter().enumerate() {
            if i % 17 == 0 {
                mixed.push(b'\n');
                mixed.push(b' ');
            }
            mixed.push(c);
        }
        assert_eq!(
            decode(&mixed).unwrap(),
            (0..100u32).map(|i| i as u8).collect::<Vec<u8>>()
        );
    }

    #[test]
    fn decode_rejects_bad_input() {
        assert!(decode(b"Zm9").is_err()); // length not a multiple of 4
        assert!(decode(b"Z=9v").is_err()); // padding before the end
        assert!(decode(b"Zm9v====").is_err()); // a second padded group
        assert!(decode(b"").is_err()); // empty: not a multiple of 4
                                       // "Zm9=" is a valid encoding of "fo" (one pad character)
        assert_eq!(decode(b"Zm9=").unwrap(), b"fo");
    }

    #[test]
    fn bound_is_enough() {
        for n in [0usize, 1, 2, 3, 4, 71, 72, 73, 1000] {
            for mode in [1, 2, 3] {
                let data: Vec<u8> = (0..n).map(|i| (i * 13) as u8).collect();
                let enc = encode(&data, mode);
                assert!(enc.len() <= encode_bound(n, mode), "n={} mode={}", n, mode);
                if n == 0 {
                    assert!(enc.is_empty());
                    continue;
                }
                assert_eq!(decode(&enc).unwrap(), data);
            }
        }
    }

    #[test]
    fn every_byte_value_round_trips() {
        let data: Vec<u8> = (0..=255u32).map(|i| i as u8).collect();
        assert_eq!(decode(&encode(&data, 1)).unwrap(), data);
    }

    /// The tail of a mode-3 encoding that lands exactly on a line boundary:
    /// the newline goes after the padding, not before it.
    #[test]
    fn a_tail_that_completes_a_line() {
        let data: Vec<u8> = (0..52).map(|i| i as u8).collect();
        let m = encode(&data, 3);
        // 52 bytes are seventeen triples plus one byte: eighteen groups of
        // four characters, so the line ends exactly with the tail
        assert_eq!(m.len(), 73); // 72 characters and the newline
        assert_eq!(m, {
            let mut v = encode(&data, 1);
            v.push(b'\n');
            v
        });
        assert_eq!(decode(&m).unwrap(), data);
    }

    /// What `decode_clean` reports for a padding or an alphabet byte in the
    /// wrong place: the C++'s one-pass loop stops at the first one.
    #[test]
    fn decode_clean_reports_where_it_stopped() {
        let mut out = Vec::new();
        assert_eq!(decode_clean(b"Zm9v", &mut out), Status::Ok);
        assert_eq!(decode_clean(b"", &mut out), Status::Length);
        assert_eq!(decode_clean(b"Zm9", &mut out), Status::Length);
        // a padding byte inside the body
        assert_eq!(decode_clean(b"Zm9=Zm9v", &mut out), Status::Padding);
        // a byte outside the alphabet in the last group
        assert_eq!(decode_clean(b"Zm9vZm9!", &mut out), Status::Other);
        // and a byte outside the alphabet in the body
        assert_eq!(decode_clean(b"Zm9!Zm9v", &mut out), Status::Other);
        // the legal paddings
        assert_eq!(decode_clean(b"Zg==", &mut out), Status::Ok);
        assert_eq!(out, b"f");
        assert_eq!(decode_clean(b"Zm8=", &mut out), Status::Ok);
        assert_eq!(out, b"fo");
    }
}
