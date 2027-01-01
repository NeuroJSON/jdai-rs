// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The array operations the JData readers and writers need (port of `ndops.cpp`):
//! typed element conversion, and complex split/join.

use crate::dtype::{f32_to_half, half_to_f32, DType};
use crate::value::NdArray;
use crate::Result;
use jdai_codecs::parallel::each_task;

/// One element of `t` as a double.
fn load(p: &[u8], t: DType) -> f64 {
    match t {
        DType::Int8 => i8::from_le_bytes(p[0..1].try_into().unwrap()) as f64,
        DType::UInt8 | DType::Bool | DType::Char | DType::Byte => p[0] as f64,
        DType::Int16 => i16::from_le_bytes(p[0..2].try_into().unwrap()) as f64,
        DType::UInt16 => u16::from_le_bytes(p[0..2].try_into().unwrap()) as f64,
        DType::Int32 => i32::from_le_bytes(p[0..4].try_into().unwrap()) as f64,
        DType::UInt32 => u32::from_le_bytes(p[0..4].try_into().unwrap()) as f64,
        DType::Int64 => i64::from_le_bytes(p[0..8].try_into().unwrap()) as f64,
        DType::UInt64 => u64::from_le_bytes(p[0..8].try_into().unwrap()) as f64,
        DType::Half => half_to_f32(u16::from_le_bytes(p[0..2].try_into().unwrap())) as f64,
        DType::Single => f32::from_le_bytes(p[0..4].try_into().unwrap()) as f64,
        DType::Double => f64::from_le_bytes(p[0..8].try_into().unwrap()),
    }
}

/// Store a double as one element of `t`: integers saturate (C's casts, NaN to
/// 0 as jdai stores), floats cast.
fn store(p: &mut [u8], t: DType, x: f64) {
    /// A double as an integer type: saturating, NaN to 0.
    macro_rules! sat {
        ($x:expr, $T:ty) => {{
            let v: $T = if $x != $x {
                0
            } else if $x <= <$T>::MIN as f64 {
                <$T>::MIN
            } else if $x >= <$T>::MAX as f64 {
                <$T>::MAX
            } else {
                $x as $T
            };
            v.to_le_bytes()
        }};
    }

    match t {
        DType::Int8 => p[0..1].copy_from_slice(&sat!(x, i8)[..1]),
        DType::UInt8 | DType::Char | DType::Byte => p[0..1].copy_from_slice(&sat!(x, u8)[..1]),
        DType::Bool => p[0] = u8::from(x != 0.0),
        DType::Int16 => p[0..2].copy_from_slice(&sat!(x, i16)),
        DType::UInt16 => p[0..2].copy_from_slice(&sat!(x, u16)),
        DType::Int32 => p[0..4].copy_from_slice(&sat!(x, i32)),
        DType::UInt32 => p[0..4].copy_from_slice(&sat!(x, u32)),
        DType::Int64 => p[0..8].copy_from_slice(&sat!(x, i64)),
        DType::UInt64 => p[0..8].copy_from_slice(&sat!(x, u64)),
        DType::Half => p[0..2].copy_from_slice(&f32_to_half(x as f32).to_le_bytes()),
        DType::Single => p[0..4].copy_from_slice(&(x as f32).to_le_bytes()),
        DType::Double => p[0..8].copy_from_slice(&x.to_le_bytes()),
    }
}

/// Convert `n` elements of type `from` to type `to` (C casts; integers saturate
/// when narrowing from floats, NaN becomes 0).
///
/// # Panics
///
/// When the slices are shorter than `n` elements of either type.
pub fn convert(src: &[u8], from: DType, dst: &mut [u8], to: DType, n: usize) {
    let a = from.size();
    let b = to.size();

    assert!(
        src.len() >= n * a && dst.len() >= n * b,
        "ndops: short buffer"
    );

    if from == to
        || (a == b && a == 1 && to != DType::Bool && from != DType::Int8 && to != DType::Int8)
    {
        dst[0..n * a].copy_from_slice(&src[0..n * a]);
        return;
    }

    // 64-bit integers between themselves exactly (a double would lose bits)
    if matches!(from, DType::Int64 | DType::UInt64) && matches!(to, DType::Int64 | DType::UInt64) {
        for k in 0..n {
            let mut v = u64::from_le_bytes(src[k * 8..k * 8 + 8].try_into().unwrap());

            if from == DType::Int64 && to == DType::UInt64 && (v as i64) < 0 {
                v = 0;
            } else if from == DType::UInt64 && to == DType::Int64 && v > i64::MAX as u64 {
                v = i64::MAX as u64;
            }

            dst[k * 8..k * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }

        return;
    }

    for k in 0..n {
        let x = load(&src[k * a..k * a + a], from);
        store(&mut dst[k * b..k * b + b], to, x);
    }
}

/// An [`NdArray`] of another element type: the same array when it already is
/// so, else a copy with every element converted (complex pairs count as two).
///
/// # Errors
///
/// When the new array's size overflows.
pub fn cast(a: &NdArray, to: DType) -> Result<NdArray> {
    if a.dtype == to {
        return Ok(a.clone());
    }

    let mut r = NdArray::make(to, &a.dims, a.order, a.complex)?;
    let n = a.numel() * if a.complex { 2 } else { 1 };
    convert(a.bytes(), a.dtype, r.bytes_mut(), to, n);
    Ok(r)
}

/// Bytes of pairs each thread takes at a time in [`join_complex`] and
/// [`split_complex`].
const PAIR_RUN: usize = 1 << 19;

/// Interleave separate real and imaginary planes (`n` elements of `es` bytes
/// each) into one complex array, on threads when it is large.
///
/// # Panics
///
/// When a slice is shorter than the planes need.
pub fn join_complex(re: &[u8], im: &[u8], dst: &mut [u8], n: usize, es: usize) {
    assert!(
        re.len() >= n * es && im.len() >= n * es && dst.len() >= 2 * n * es,
        "ndops: short buffer"
    );

    let run = (PAIR_RUN / es.max(1)).max(1) * es;
    let (re, im) = (&re[..n * es], &im[..n * es]);

    if n * es <= run {
        return join_pairs(re, im, &mut dst[..2 * n * es], es);
    }

    let tasks: Vec<_> = dst[..2 * n * es]
        .chunks_mut(2 * run)
        .zip(re.chunks(run).zip(im.chunks(run)))
        .collect();
    each_task(tasks, 2 * n * es, |(d, (r, i))| join_pairs(r, i, d, es));
}

/// Split interleaved complex pairs into separate real and imaginary planes, on
/// threads when there are many.
///
/// # Panics
///
/// When a slice is shorter than the planes need.
pub fn split_complex(src: &[u8], re: &mut [u8], im: &mut [u8], n: usize, es: usize) {
    assert!(
        src.len() >= 2 * n * es && re.len() >= n * es && im.len() >= n * es,
        "ndops: short buffer"
    );

    let run = (PAIR_RUN / es.max(1)).max(1) * es;
    let (re, im) = (&mut re[..n * es], &mut im[..n * es]);

    if n * es <= run {
        return split_pairs(&src[..2 * n * es], re, im, es);
    }

    let tasks: Vec<_> = src[..2 * n * es]
        .chunks(2 * run)
        .zip(re.chunks_mut(run).zip(im.chunks_mut(run)))
        .collect();
    each_task(tasks, 2 * n * es, |(s, (r, i))| split_pairs(s, r, i, es));
}

/// [`join_complex`] of whole slices on this thread (`dst` as long as both
/// planes together).
pub(crate) fn join_pairs(re: &[u8], im: &[u8], dst: &mut [u8], es: usize) {
    match es {
        8 => join_of::<8>(re, im, dst),
        4 => join_of::<4>(re, im, dst),
        _ => {
            for ((d, r), i) in dst
                .chunks_exact_mut(2 * es)
                .zip(re.chunks_exact(es))
                .zip(im.chunks_exact(es))
            {
                d[..es].copy_from_slice(r);
                d[es..].copy_from_slice(i);
            }
        }
    }
}

fn join_of<const E: usize>(re: &[u8], im: &[u8], dst: &mut [u8]) {
    let (re, im) = (re.as_chunks::<E>().0, im.as_chunks::<E>().0);
    let pairs = dst.as_chunks_mut::<E>().0.as_chunks_mut::<2>().0;
    for ((d, r), i) in pairs.iter_mut().zip(re).zip(im) {
        *d = [*r, *i];
    }
}

/// [`split_complex`] of whole slices on this thread (`src` as long as both
/// planes together).
pub(crate) fn split_pairs(src: &[u8], re: &mut [u8], im: &mut [u8], es: usize) {
    match es {
        8 => split_of::<8>(src, re, im),
        4 => split_of::<4>(src, re, im),
        _ => {
            for ((s, r), i) in src
                .chunks_exact(2 * es)
                .zip(re.chunks_exact_mut(es))
                .zip(im.chunks_exact_mut(es))
            {
                r.copy_from_slice(&s[..es]);
                i.copy_from_slice(&s[es..]);
            }
        }
    }
}

fn split_of<const E: usize>(src: &[u8], re: &mut [u8], im: &mut [u8]) {
    // short runs, one plane at a time: each loop then becomes vector code, and
    // the pairs are read from the cache the second time
    const RUN: usize = 128;
    let (re, im) = (re.as_chunks_mut::<E>().0, im.as_chunks_mut::<E>().0);
    let pairs = src.as_chunks::<E>().0.as_chunks::<2>().0;
    for ((s, r), i) in pairs
        .chunks(RUN)
        .zip(re.chunks_mut(RUN))
        .zip(im.chunks_mut(RUN))
    {
        for (r, p) in r.iter_mut().zip(s) {
            *r = p[0];
        }
        for (i, p) in i.iter_mut().zip(s) {
            *i = p[1];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::{Buffer, Order};

    #[test]
    fn same_type_and_one_byte_types_copy() {
        let src = [1u8, 2, 3, 4];
        let mut dst = [0u8; 4];
        convert(&src, DType::UInt8, &mut dst, DType::UInt8, 4);
        assert_eq!(dst, src);

        // Char and Byte are one byte like UInt8: copied, not reinterpreted
        let mut dst = [0u8; 4];
        convert(&src, DType::Char, &mut dst, DType::Byte, 4);
        assert_eq!(dst, src);

        // Int8 goes through the values (signed)
        let src = [0xFFu8, 0x7F];
        let mut dst = [0u8; 2];
        convert(&src, DType::Int8, &mut dst, DType::Int8, 2);
        assert_eq!(dst, src);
    }

    #[test]
    fn integers_convert_by_value() {
        let src = (-2i16).to_le_bytes();
        let mut dst = [0u8; 4];
        convert(&src, DType::Int16, &mut dst, DType::Int32, 1);
        assert_eq!(i32::from_le_bytes(dst), -2);

        // unsigned to signed keeps the value
        let src = [255u8, 0, 0, 0];
        let mut dst = [0u8; 4];
        convert(&src, DType::UInt8, &mut dst, DType::Int32, 1);
        assert_eq!(i32::from_le_bytes(dst), 255);
    }

    #[test]
    fn narrowing_saturates_and_nan_becomes_zero() {
        // float to unsigned: saturating at both ends, NaN to 0
        let d: Vec<u8> = [300.0f64, -300.0, f64::NAN]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let mut dst = [0u8; 3];
        convert(&d, DType::Double, &mut dst, DType::UInt8, 3);
        assert_eq!(dst, [255, 0, 0]);

        // int to int: saturating
        let src = i32::to_le_bytes(i32::MAX);
        let mut dst = [0u8; 1];
        convert(&src, DType::Int32, &mut dst, DType::Int8, 1);
        assert_eq!(dst[0], i8::MAX as u8);

        // negative to unsigned: zero
        let src = i32::to_le_bytes(-5);
        let mut dst = [0u8; 1];
        convert(&src, DType::Int32, &mut dst, DType::UInt8, 1);
        assert_eq!(dst[0], 0);

        // bool: nonzero is 1
        let src = [5u8, 0, 1];
        let mut dst = [0u8; 3];
        convert(&src, DType::UInt8, &mut dst, DType::Bool, 3);
        assert_eq!(dst, [1, 0, 1]);
    }

    #[test]
    fn sixty_four_bit_integers_stay_exact() {
        let v: u64 = 1u64 << 62 | 1;
        let src = v.to_le_bytes();
        let mut dst = [0u8; 8];
        convert(&src, DType::UInt64, &mut dst, DType::Int64, 1);
        assert_eq!(i64::from_le_bytes(dst), v as i64);

        // negative to unsigned: zero
        let src = (-1i64).to_le_bytes();
        let mut dst = [0u8; 8];
        convert(&src, DType::Int64, &mut dst, DType::UInt64, 1);
        assert_eq!(u64::from_le_bytes(dst), 0);

        // too large for i64: clamped
        let src = u64::MAX.to_le_bytes();
        let mut dst = [0u8; 8];
        convert(&src, DType::UInt64, &mut dst, DType::Int64, 1);
        assert_eq!(i64::from_le_bytes(dst), i64::MAX);
    }

    #[test]
    fn half_goes_through_float() {
        let src = f32_to_half(1.5).to_le_bytes();
        let mut dst = [0u8; 4];
        convert(&src, DType::Half, &mut dst, DType::Single, 1);
        assert_eq!(f32::from_le_bytes(dst), 1.5);

        let src = 2.5f32.to_le_bytes();
        let mut dst = [0u8; 2];
        convert(&src, DType::Single, &mut dst, DType::Half, 1);
        assert_eq!(half_to_f32(u16::from_le_bytes(dst)), 2.5);
    }

    #[test]
    fn complex_planes_join_and_split() {
        let re = [1u8, 2, 3, 4];
        let im = [5u8, 6, 7, 8];
        let mut both = [0u8; 8];
        join_complex(&re, &im, &mut both, 4, 1);
        assert_eq!(both, [1, 5, 2, 6, 3, 7, 4, 8]);

        let mut r2 = [0u8; 4];
        let mut i2 = [0u8; 4];
        split_complex(&both, &mut r2, &mut i2, 4, 1);
        assert_eq!(r2, re);
        assert_eq!(i2, im);

        // two-byte elements
        let re = 300f64.to_le_bytes();
        let im = 700f64.to_le_bytes();
        let mut both = [0u8; 16];
        join_complex(&re, &im, &mut both, 1, 8);
        assert_eq!(f64::from_le_bytes(both[8..16].try_into().unwrap()), 700.0);
    }

    #[test]
    fn cast_keeps_the_shape() {
        let a = NdArray {
            dtype: DType::Double,
            dims: vec![2, 3],
            order: Order::RowMajor,
            complex: false,
            buf: Buffer::zeroed(48),
        };
        let c = cast(&a, DType::Int32).unwrap();
        assert_eq!(c.dtype, DType::Int32);
        assert_eq!(c.dims, vec![2, 3]);
        assert_eq!(c.nbytes(), 24);

        // the same type comes back as it is
        let same = cast(&a, DType::Double).unwrap();
        assert_eq!(same.dtype, DType::Double);
    }
}
