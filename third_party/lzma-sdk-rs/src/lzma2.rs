//! LZMA2: LZMA in chunks, as the xz format carries it (`Lzma2Enc.c`/`Lzma2Dec.c`
//! in the SDK, and the LZMA2 section of the xz file format specification).
//!
//! A chunk starts with a control byte:
//!
//! - `0x00`: the end of the stream;
//! - `0x01`/`0x02`: stored bytes, with (`0x01`) or without a dictionary reset,
//!   followed by the size less one (16 bits, big-endian) and the bytes;
//! - `0x80..=0xFF`: LZMA-coded bytes. Bits 0..5 are bits 16..21 of the unpacked
//!   size less one; bits 5..7 say what is reset first: nothing (0), the state
//!   (1), the state with new properties (2), or that and the dictionary (3).
//!   Then the unpacked size less one (its low 16 bits) and the packed size less
//!   one (16 bits, big-endian), the properties byte when bits 5..7 are 2 or 3,
//!   and a range-coded stream of exactly the packed size.
//!
//! An LZMA chunk without a state reset goes on with the last chunk's
//! probabilities, state and repeat distances; a stored chunk leaves them as
//! they are. Matches reach back through every chunk since the last dictionary
//! reset, stored ones included.

use crate::encoder::Encoder;
use crate::optimum::NUM_OPTS;
use crate::props::LzmaProps;

/// The most unpacked bytes one chunk holds (21 bits of size less one).
const UNPACK_MAX: usize = 1 << 21;
/// The most packed bytes one LZMA chunk holds (16 bits of size less one).
const PACK_MAX: usize = 1 << 16;
/// The most bytes one stored chunk holds.
const STORED_MAX: usize = 1 << 16;

/// See [`crate::lzma2_dict_byte`].
pub(crate) fn dict_byte(dict_size: u32) -> u8 {
    (0u8..40)
        .find(|&b| dict_of_byte(b) >= dict_size)
        .unwrap_or(40)
}

/// The dictionary size a dictionary-size byte names (40 is `u32::MAX`).
fn dict_of_byte(b: u8) -> u32 {
    if b >= 40 {
        u32::MAX
    } else {
        (2 | u32::from(b & 1)) << (b / 2 + 11)
    }
}

/// See [`crate::encode_lzma2`]. Like the SDK's `Lzma2Enc`, one LZMA encoder runs
/// over the whole input and is stopped at the points where it may be
/// (`LzmaEnc_CodeOneMemBlock`'s limits: `kNumOpts + 300` unpacked and
/// `kNumOpts * 8` packed bytes short of a chunk's maximum), so one chunk's
/// symbols can never spill past its limits. A chunk that does not pay is stored
/// instead, and the encoder then resets its state, which the next LZMA chunk
/// says.
pub(crate) fn encode(input: &[u8], props: &LzmaProps) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() / 2 + 16);
    if input.is_empty() {
        out.push(0x00);
        return out;
    }

    let props_byte = props.decoder_props()[0];
    let mut enc = Encoder::new(input, props);
    enc.init_prices();

    let mut need_dict_reset = true;
    let mut need_props = true;
    let mut need_state_reset = false;
    let mut pos = 0u32;

    while (pos as usize) < input.len() {
        let start = pos;
        if start == 0 {
            pos = enc.encode_first_byte();
        }
        let stop = start + (UNPACK_MAX - NUM_OPTS - 300) as u32;
        pos = enc.encode_ops(pos, stop, PACK_MAX - NUM_OPTS * 8);
        let packed = enc.take_chunk();
        let unpacked = &input[start as usize..pos as usize];

        // an LZMA chunk costs 5 or 6 header bytes; the stored ones 3 per 64 KiB
        let lzma_cost = packed.len() + 5 + usize::from(need_props);
        let stored_cost = unpacked.len() + 3 * unpacked.len().div_ceil(STORED_MAX);
        if packed.len() > PACK_MAX || lzma_cost >= stored_cost {
            for piece in unpacked.chunks(STORED_MAX) {
                out.push(if need_dict_reset { 0x01 } else { 0x02 });
                need_dict_reset = false;
                let n = piece.len() - 1;
                out.extend_from_slice(&[(n >> 8) as u8, n as u8]);
                out.extend_from_slice(piece);
            }
            // the encoder went through these bytes coding symbols the decoder
            // will not see: start the next LZMA chunk from a reset state
            enc.reset_state();
            need_state_reset = true;
        } else {
            let reset = if need_dict_reset {
                3
            } else if need_props {
                2
            } else if need_state_reset {
                1
            } else {
                0
            };
            let u = unpacked.len() - 1;
            let p = packed.len() - 1;
            out.push(0x80 | (reset << 5) | (u >> 16) as u8);
            out.extend_from_slice(&[(u >> 8) as u8, u as u8, (p >> 8) as u8, p as u8]);
            if reset >= 2 {
                out.push(props_byte);
            }
            out.extend_from_slice(&packed);
            need_dict_reset = false;
            need_props = false;
            need_state_reset = false;
        }
    }

    out.push(0x00);
    out
}

/// See [`crate::decode_lzma2`].
#[cfg(any(test, feature = "decode"))]
pub(crate) fn decode(
    input: &[u8],
    out: &mut Vec<u8>,
    limit: usize,
) -> Result<usize, crate::DecodeError> {
    use crate::DecodeError;
    use crate::decoder::LzmaDecoder;

    let mut pos = 0usize;
    let mut lzma: Option<LzmaDecoder> = None;
    // no dictionary yet: the first chunk must reset it
    let mut dict_start: Option<usize> = None;
    // the dictionary was reset, and an LZMA chunk must set properties first
    let mut need_props = true;

    loop {
        let control = *input.get(pos).ok_or(DecodeError)?;
        pos += 1;
        match control {
            0x00 => return Ok(pos),
            0x01 | 0x02 => {
                if control == 0x01 {
                    dict_start = Some(out.len());
                    need_props = true;
                }
                dict_start.ok_or(DecodeError)?;
                let head = input.get(pos..pos + 2).ok_or(DecodeError)?;
                let n = ((usize::from(head[0]) << 8) | usize::from(head[1])) + 1;
                pos += 2;
                let data = input.get(pos..pos + n).ok_or(DecodeError)?;
                if out.len() + n > limit {
                    return Err(DecodeError);
                }
                out.extend_from_slice(data);
                pos += n;
            }
            0x80..=0xFF => {
                let reset = (control >> 5) & 3;
                let head = input.get(pos..pos + 4).ok_or(DecodeError)?;
                let unpacked = ((usize::from(control & 0x1F) << 16)
                    | (usize::from(head[0]) << 8)
                    | usize::from(head[1]))
                    + 1;
                let packed = ((usize::from(head[2]) << 8) | usize::from(head[3])) + 1;
                pos += 4;

                if reset == 3 {
                    dict_start = Some(out.len());
                    need_props = true;
                }
                let start = dict_start.ok_or(DecodeError)?;
                if reset >= 2 {
                    let props = *input.get(pos).ok_or(DecodeError)?;
                    pos += 1;
                    // LZMA2 allows lc + lp of at most 4
                    let d = u32::from(props);
                    if props >= 225 || d % 9 + (d / 9) % 5 > 4 {
                        return Err(DecodeError);
                    }
                    match lzma.as_mut() {
                        Some(dec) => dec.set_props(props).ok_or(DecodeError)?,
                        None => lzma = Some(LzmaDecoder::new(props).ok_or(DecodeError)?),
                    }
                    need_props = false;
                } else if need_props {
                    return Err(DecodeError);
                }
                let dec = lzma.as_mut().ok_or(DecodeError)?;
                if reset == 1 {
                    dec.reset_state();
                }

                let end = out.len() + unpacked;
                if end > limit {
                    return Err(DecodeError);
                }
                let chunk = input.get(pos..pos + packed).ok_or(DecodeError)?;
                out.reserve(unpacked);
                let used = dec.decode(chunk, out, start, end, true)?;
                if used != packed || out.len() != end {
                    return Err(DecodeError);
                }
                pos += packed;
            }
            _ => return Err(DecodeError),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(data: &[u8], level: u32) -> Vec<u8> {
        let props = LzmaProps::for_level(level, data.len().max(1) as u32);
        let enc = encode(data, &props);
        let mut back = Vec::new();
        let used = decode(&enc, &mut back, usize::MAX).expect("it decodes");
        assert_eq!(used, enc.len(), "the whole stream is taken");
        assert_eq!(back, data, "round trip at level {level}");
        enc
    }

    /// A deterministic pseudo-random byte source (xorshift).
    fn noise(n: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect()
    }

    #[test]
    fn dictionary_bytes() {
        assert_eq!(dict_of_byte(0), 4096);
        assert_eq!(dict_of_byte(1), 6144);
        assert_eq!(dict_of_byte(18), 2 << 20);
        assert_eq!(dict_byte(0), 0);
        assert_eq!(dict_byte(4096), 0);
        assert_eq!(dict_byte(4097), 1);
        assert_eq!(dict_byte(8 << 20), 22);
        assert_eq!(dict_byte(u32::MAX), 40);
    }

    #[test]
    fn small_and_empty_inputs() {
        assert_eq!(encode(b"", &LzmaProps::for_level(6, 1)), [0x00]);
        for n in 0..40 {
            round_trip(&b"abcabcabd".repeat(5)[..n], 6);
        }
    }

    #[test]
    fn compressible_input_spans_many_chunks() {
        // well past one chunk's 2 MiB of input
        let mut data = Vec::new();
        for i in 0..400_000u32 {
            data.extend_from_slice(format!("{i} ").as_bytes());
        }
        let enc = round_trip(&data, 6);
        assert!(enc.len() < data.len() / 3);
    }

    #[test]
    fn incompressible_input_is_stored_then_lzma_resumes() {
        // noise is stored; the text after it is LZMA with a state reset, and its
        // matches reach back into the stored bytes
        let mut data = noise(200_000, 7);
        let tail = data[1000..60_000].to_vec();
        data.extend_from_slice(&tail);
        data.extend_from_slice(&b"after the noise ".repeat(5000));
        let enc = round_trip(&data, 6);
        assert!(enc.contains(&0x01), "a stored chunk starts the stream");
        assert!(enc.len() < data.len() - 50_000, "the repeat was found");
    }

    #[test]
    fn corrupt_streams_are_errors_not_panics() {
        let data = b"the quick brown fox jumps over the lazy dog ".repeat(200);
        let enc = round_trip(&data, 6);
        for cut in 0..enc.len() {
            let mut out = Vec::new();
            assert!(
                decode(&enc[..cut], &mut out, usize::MAX).is_err(),
                "cut at {cut}"
            );
        }
        for i in 0..enc.len() {
            let mut bad = enc.clone();
            bad[i] ^= 0x55;
            let mut out = Vec::new();
            let _ = decode(&bad, &mut out, usize::MAX);
        }
        // no dictionary reset first
        assert!(decode(&[0x02, 0x00, 0x00, b'a', 0x00], &mut Vec::new(), 9).is_err());
        // lc + lp over 4
        assert!(
            decode(
                &[0xE0, 0, 0, 0, 4, 0x5E, 0, 0, 0, 0, 0, 0],
                &mut Vec::new(),
                9
            )
            .is_err()
        );
        // past the limit
        let mut out = Vec::new();
        assert!(decode(&enc, &mut out, data.len() - 1).is_err());
    }
}
