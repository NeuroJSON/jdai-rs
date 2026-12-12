// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The `.xz` container: the xz framing (stream header, blocks with an LZMA2
//! filter and a check, an optional index, and the stream footer) around LZMA2.
//! This is jdai's `.xz`, the one xz-utils and the C++ jdai write.
//!
//! LZMA2 and the xz framing are not in the pure-Rust `lzma-sdk-rs` (it carries
//! LZMA1 only), so this goes through `xz2`, liblzma's xz format. The `unsafe`
//! and the C live in `xz2`/`lzma-sys`, not in this crate, which calls their safe
//! API. liblzma is a newer xz than the one jdai bundles, so the bytes written are
//! not byte-identical to jdai's, but the stream is the standard xz one and reads
//! back in any implementation; the C++ `test_codec.cpp` checks decompression, not
//! byte-identical compression, for this family.
//!
//! The check is CRC-32, as jdai's `xz_compress` sets (`XZ_CHECK_CRC32`). The
//! holder's zmat writes `.xz` streams with a corrupt stream-header checksum (the
//! `xz` tool rejects them too); liblzma rejects those as well, so a zmat `.xz`
//! does not decompress here, exactly as it does in the C++ build.

use std::io::{Read, Write};

use xz2::stream::{Check, Stream};
use xz2::{read, write};

use crate::{BadData, Result};

/// The level capped into xz's preset range 0..9, as jdai's `clamp_level`.
fn clamp_level(level: i32) -> u32 {
    if level < 0 {
        0
    } else if level > 9 {
        9
    } else {
        level as u32
    }
}

/// Compress `p` into an `.xz` stream: the xz framing around LZMA2, with a
/// CRC-32 check, as jdai's `xz_compress` writes it.
///
/// # Errors
///
/// [`BadData`] when liblzma refuses the data (it does not for a valid level).
pub fn xz_compress(p: &[u8], level: i32) -> Result<Vec<u8>> {
    // xz's preset 0 stores; jdai's level 0 means "the default", so a non-positive
    // level becomes xz's own default preset rather than store
    let preset = if level > 0 { clamp_level(level) } else { 6 };
    let stream = Stream::new_easy_encoder(preset, Check::Crc32)
        .map_err(|e| BadData(format!("xz compression failed: {e}")))?;
    let mut enc = write::XzEncoder::new_stream(Vec::new(), stream);

    enc.write_all(p)
        .map_err(|e| BadData(format!("xz compression failed: {e}")))?;
    enc.finish()
        .map_err(|e| BadData(format!("xz compression failed: {e}")))
}

/// Decompress an `.xz` stream: the xz framing and its LZMA2 chunks. `expected`
/// is the decompressed size the caller knows, when it knows it; the stream's own
/// block sizes are used otherwise.
///
/// # Errors
///
/// [`BadData`] when the stream is not a valid xz stream, its checksums do not
/// match, or it is truncated. A zmat `.xz` (corrupt stream-header checksum) is
/// rejected here, as the `xz` tool and the C++ build reject it.
pub fn xz_decompress(p: &[u8], _expected: usize) -> Result<Vec<u8>> {
    let mut dec = read::XzDecoder::new(p);
    let mut out = Vec::new();

    dec.read_to_end(&mut out)
        .map_err(|e| BadData(format!("xz decompression failed: {e}")))?;

    Ok(out)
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
}
