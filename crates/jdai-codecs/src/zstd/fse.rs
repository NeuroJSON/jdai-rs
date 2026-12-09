// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! FSE tables (tANS): the decoding table from normalized counts (RFC 8878
//! 4.1.1), the table-description reader, and the default distributions and
//! literal/match-length code tables (port of `zstd.cpp` "FSE tables").

use super::bits::{highbit32, FwdReader};
use crate::Result;

/// One state of a decoding table.
#[derive(Clone, Copy, Default)]
pub struct FseEntry {
    pub symbol: u16,
    pub nbits: u8,
    pub base: u16,
}

/// A decoding table: `log` and its `2^log` states.
#[derive(Clone, Default)]
pub struct FseTable {
    /// The table's accuracy log2.
    pub log: i32,
    /// The `2^log` decoding states.
    pub e: Vec<FseEntry>,
}

/// The decoding table for normalized counts (RFC 8878 4.1.1); -1 is "less
/// than one" (a symbol that gets no state of its own but may still start a
/// chain).
pub fn build_fse(norm: &[i32], log: i32) -> Result<FseTable> {
    let size = 1usize << log;
    let mut t = FseTable {
        log,
        e: vec![FseEntry::default(); size],
    };
    let mut high = size as i32 - 1;
    let mut next = vec![0i32; norm.len()];

    for (s, &c) in norm.iter().enumerate() {
        if c == -1 {
            t.e[high as usize].symbol = s as u16;
            high -= 1;
            next[s] = 1;
        } else {
            next[s] = c;
        }
    }

    let step = (size >> 1) + (size >> 3) + 3;
    let mask = size - 1;
    let mut pos = 0usize;

    for (s, &c) in norm.iter().enumerate() {
        for _ in 0..c.max(0) {
            t.e[pos].symbol = s as u16;
            loop {
                pos = (pos + step) & mask;
                if pos <= high as usize {
                    break;
                }
            }
        }
    }

    if pos != 0 {
        return Err(crate::BadData(
            "zstd: an FSE distribution that does not fill its table".into(),
        ));
    }

    for x in t.e.iter_mut() {
        let c = next[x.symbol as usize];
        next[x.symbol as usize] = c + 1;
        x.nbits = (log - highbit32(c as u32)) as u8;
        x.base = ((c as u16) << x.nbits).wrapping_sub(size as u16);
    }

    Ok(t)
}

/// Read an FSE table description; returns the bytes it used.
pub fn read_fse(p: &[u8], max_log: i32, max_symbol: i32) -> Result<(FseTable, usize)> {
    let mut r = FwdReader::new(p);
    let log = r.peek(4) as i32 + 5;
    r.skip(4)?;

    if log > max_log {
        return Err(crate::BadData(
            "zstd: an FSE accuracy above the limit".into(),
        ));
    }

    let mut remaining = (1i32 << log) + 1;
    let mut threshold = 1i32 << log;
    let mut bits = log + 1;
    let mut norm: Vec<i32> = Vec::new();

    while remaining > 1 && (norm.len() as i32) <= max_symbol {
        let maxv = 2 * threshold - 1 - remaining;
        let mut v;
        if r.peek((bits - 1) as u32) < maxv as u32 {
            v = r.peek((bits - 1) as u32) as i32;
            r.skip((bits - 1) as u32)?;
        } else {
            v = r.peek(bits as u32) as i32;
            r.skip(bits as u32)?;
            if v >= threshold {
                v -= maxv;
            }
        }
        let prob = v - 1;
        remaining -= if prob < 0 { -prob } else { prob };
        norm.push(prob);

        if prob == 0 {
            // a run of zero-probability symbols follows in 2-bit counts
            loop {
                let rep = r.peek(2) as i32;
                r.skip(2)?;
                norm.extend(std::iter::repeat_n(0, rep as usize));
                if rep != 3 {
                    break;
                }
            }
        }

        while remaining < threshold && threshold > 1 {
            threshold >>= 1;
            bits -= 1;
        }
    }

    if remaining != 1 || norm.len() as i32 > max_symbol + 1 {
        return Err(crate::BadData(
            "zstd: an invalid FSE table description".into(),
        ));
    }

    let t = build_fse(&norm, log)?;
    Ok((t, r.bit().div_ceil(8)))
}

// Default distributions (RFC 8878 3.1.1.3.2.2).

pub const LL_DEFAULT: [i32; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];
pub const ML_DEFAULT: [i32; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];
pub const OF_DEFAULT: [i32; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];

// Literal and match length codes (RFC 8878 3.1.1.3.2.1).

pub const LL_BASE: [u32; 36] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64,
    128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];
pub const LL_BITS: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16,
];
pub const ML_BASE: [u32; 53] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027,
    2051, 4099, 8195, 16387, 32771, 65539,
];
pub const ML_BITS: [u8; 53] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
];

/// The predefined decoding tables: 0 literal lengths, 1 offsets, 2 match
/// lengths (jdai's `default_table` order).
pub fn default_table(which: i32) -> FseTable {
    match which {
        0 => build_fse(&LL_DEFAULT, 6).expect("valid default"),
        1 => build_fse(&OF_DEFAULT, 5).expect("valid default"),
        _ => build_fse(&ML_DEFAULT, 6).expect("valid default"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_tables_build() {
        let ll = default_table(0);
        assert_eq!(ll.log, 6);
        assert_eq!(ll.e.len(), 64);
        let of = default_table(1);
        assert_eq!(of.log, 5);
        let ml = default_table(2);
        assert_eq!(ml.e.len(), 64);
    }

    #[test]
    fn fse_roundtrip() {
        // build a table whose counts fill it (log 4: step 13, the placements
        // visit all 16 states) and check its states invert: for every state,
        // the counter it stands for is base + the bits read, so base + 2^nbits
        // must stay inside the table
        let norm = [8i32, 4, 2, 2];
        let t = build_fse(&norm, 4).unwrap();
        assert_eq!(t.log, 4);
        let size = 1u32 << t.log;
        for e in &t.e {
            let last = e.base as u32 + (1u32 << e.nbits) - 1;
            assert!(last < size, "state {} overflows the table", e.symbol);
        }
        // the symbols with counts get exactly that many states
        let mut counts = [0u32; 4];
        for e in &t.e {
            counts[e.symbol as usize] += 1;
        }
        assert_eq!(counts, [8, 4, 2, 2]);
    }

    #[test]
    fn invalid_distribution_rejected() {
        // log 3: step is 8, a multiple of the table size, so every placement
        // lands back at 0 and even [1, 1] fills the table (the C++ accepts it
        // too). log 4 has step 13: the second placement leaves pos at 10.
        assert!(build_fse(&[1, 1], 3).is_ok());
        assert!(build_fse(&[1, 1], 4).is_err());
    }

    #[test]
    fn read_fse_rejects_overflow() {
        let mut p = vec![0u8; 64];
        // log = 5 + 15 = 20 > max_log 9
        p[0] = 15;
        assert!(read_fse(&p, 9, 35).is_err());
    }
}
