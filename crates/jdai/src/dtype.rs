// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Element types: the BJData numeric markers, plus logical, char and byte,
//! and the IEEE half-precision conversions.

use crate::error::{Error, Result};

/// An array element type, as C++ `jdai::DType`.
///
/// The order matters where C++ relies on it (`is_integer` is "up to UInt64"),
/// so the variants keep the C++ order and the `#[repr(u8)]` layout.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum DType {
    /// 1-byte signed integer, BJData `i`
    Int8,
    /// 1-byte unsigned integer, BJData `U`
    UInt8,
    /// 2-byte signed integer, BJData `I`
    Int16,
    /// 2-byte unsigned integer, BJData `u`
    UInt16,
    /// 4-byte signed integer, BJData `l`
    Int32,
    /// 4-byte unsigned integer, BJData `m`
    UInt32,
    /// 8-byte signed integer, BJData `L`
    Int64,
    /// 8-byte unsigned integer, BJData `M`
    UInt64,
    /// IEEE half precision, BJData `h`
    Half,
    /// IEEE single precision, BJData `d`
    Single,
    /// IEEE double precision, BJData `D`
    Double,
    /// One byte per element, 0 or 1: JData `logical`
    Bool,
    /// One byte per element: BJData `C` (text bytes)
    Char,
    /// One byte per element: BJData `B` (binary)
    Byte,
}

/// Every element type, in declaration order: the index into this is the
/// discriminant, so the tables below stay in step with the enum.
const ALL: [DType; 14] = [
    DType::Int8,
    DType::UInt8,
    DType::Int16,
    DType::UInt16,
    DType::Int32,
    DType::UInt32,
    DType::Int64,
    DType::UInt64,
    DType::Half,
    DType::Single,
    DType::Double,
    DType::Bool,
    DType::Char,
    DType::Byte,
];

/// (size in bytes, JData name, BJData marker), in [`DType`] order
const TYPES: &[(usize, &str, char)] = &[
    (1, "int8", 'i'),
    (1, "uint8", 'U'),
    (2, "int16", 'I'),
    (2, "uint16", 'u'),
    (4, "int32", 'l'),
    (4, "uint32", 'm'),
    (8, "int64", 'L'),
    (8, "uint64", 'M'),
    (2, "half", 'h'),
    (4, "single", 'd'),
    (8, "double", 'D'),
    (1, "logical", 'T'),
    (1, "char", 'C'),
    (1, "uint8", 'B'),
];

impl DType {
    /// Bytes per element (a complex element is twice this).
    pub fn size(self) -> usize {
        TYPES[self as usize].0
    }

    /// The JData name: `int8` .. `uint64`, `half`, `single`, `double`,
    /// `logical`, `char`, and `uint8` for [`DType::Byte`].
    pub fn name(self) -> &'static str {
        TYPES[self as usize].1
    }

    /// The BJData marker: `i` `U` `I` `u` `l` `m` `L` `M` `h` `d` `D` `T` `C`
    /// `B`.
    pub fn marker(self) -> char {
        TYPES[self as usize].2
    }

    /// The type of a JData name (`float32`, `float64`, `float16`, `bool` and
    /// `byte` are accepted as well), or `None` when the name is not an element
    /// type.
    ///
    /// `uint8` is [`DType::UInt8`]'s name, so it never yields [`DType::Byte`];
    /// a byte array is annotated `byte`, as in C++.
    pub fn from_name(name: &str) -> Option<DType> {
        // "uint8" is UInt8's name, so Byte is skipped here
        if let Some(i) = TYPES
            .iter()
            .position(|&(t, n, _)| t != DType::Byte as usize && n == name)
        {
            return Some(ALL[i]);
        }

        match name {
            "float64" => Some(DType::Double),
            "float32" => Some(DType::Single),
            "float16" => Some(DType::Half),
            "bool" => Some(DType::Bool),
            "byte" => Some(DType::Byte), // the spec's alias for 8-bit byte arrays
            _ => None,
        }
    }

    /// The type of a BJData marker, or `None` for a marker that is not an
    /// element (a container, or a byte that is not one).
    pub fn from_marker(m: char) -> Option<DType> {
        TYPES.iter().position(|&(_, _, c)| c == m).map(|i| ALL[i])
    }

    /// Whether this is one of the integer types (up to `UInt64`).
    pub fn is_integer(self) -> bool {
        (self as u8) <= DType::UInt64 as u8
    }

    /// Whether this is a signed integer type.
    pub fn is_signed(self) -> bool {
        matches!(
            self,
            DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64
        )
    }

    /// Whether this is a floating-point type.
    pub fn is_float(self) -> bool {
        matches!(self, DType::Half | DType::Single | DType::Double)
    }

    /// Every element type in declaration order.
    pub fn all() -> std::array::IntoIter<DType, 14> {
        ALL.into_iter()
    }

    /// The element type of a Rust integer or float, as C++ `dtype_of`.
    pub fn of<T>() -> Option<DType>
    where
        T: Sealed,
    {
        <T as Sealed>::DTYPE
    }

    /// The type a JData name must name, or an error.
    pub fn parse_name(name: &str) -> Result<DType> {
        DType::from_name(name)
            .ok_or_else(|| Error::Type(format!("'{}' is not an element type", name)))
    }
}

/// The Rust types that map to an element type: everything `dtype_of` covers.
pub trait Sealed {
    /// The element type of this Rust type.
    const DTYPE: Option<DType>;
}

macro_rules! impl_dtype_of {
    ($($t:ty => $d:expr,)*) => {
        $(impl Sealed for $t { const DTYPE: Option<DType> = $d; })*
    };
}

// bool is left out on purpose: it is not a number in jdai
impl_dtype_of! {
    i8 => Some(DType::Int8),
    u8 => Some(DType::UInt8),
    i16 => Some(DType::Int16),
    u16 => Some(DType::UInt16),
    i32 => Some(DType::Int32),
    u32 => Some(DType::UInt32),
    i64 => Some(DType::Int64),
    u64 => Some(DType::UInt64),
    f32 => Some(DType::Single),
    f64 => Some(DType::Double),
}

/// 2^-24: the scale of a subnormal half, exact as an `f32`
const SUBNORMAL_SCALE: f32 = 5.960_464_5e-8;

/// IEEE half precision to `f32`, rounding to nearest even.
pub fn half_to_f32(h: u16) -> f32 {
    let sgn = (h >> 15) & 1;
    let ex = (h >> 10) & 31;
    let fr = h & 1023;

    let f = if ex == 0 {
        // subnormal or zero: fr * 2^-24, exactly representable as an f32
        (fr as f32) * SUBNORMAL_SCALE
    } else if ex == 31 {
        if fr != 0 {
            f32::NAN
        } else {
            f32::INFINITY
        }
    } else {
        // 1.fr * 2^(ex - 15): the exponent and the fraction go straight into
        // the f32's own fields
        f32::from_bits(((ex as u32 + 112) << 23) | ((fr as u32) << 13))
    };

    if sgn != 0 {
        -f
    } else {
        f
    }
}

/// `f32` to IEEE half precision, rounding to nearest even; values that do not
/// fit become an infinity, as C++ `float_to_half`.
pub fn f32_to_half(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let ax = x & 0x7FFF_FFFF;

    if ax >= 0x7F80_0000 {
        // inf or nan: a NaN payload bit says it is not an infinity
        return sign | 0x7C00 | (u16::from(ax > 0x7F80_0000) * 0x0200);
    }

    if ax >= 0x477F_F000 {
        // rounds to at least 65520: overflow
        return sign | 0x7C00;
    }

    if ax < 0x3880_0000 {
        // below the smallest normal half: subnormal or zero
        if ax < 0x3300_0000 {
            return sign;
        }

        let e = (ax >> 23) as i32;
        let m = (ax & 0x7F_FFFF) | 0x80_0000;
        let shift = 126 - e; // 14 .. 24 bits off
        let r = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);

        let r = if rem > half || (rem == half && (r & 1) != 0) {
            r + 1
        } else {
            r
        };

        return sign | (r as u16);
    }

    let r = (ax >> 13) - (112u32 << 10);
    let rem = ax & 0x1FFF;

    // a carry into the exponent is still right
    let r = if rem > 0x1000 || (rem == 0x1000 && (r & 1) != 0) {
        r + 1
    } else {
        r
    };

    sign | (r as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tables_match_the_cpp_one() {
        assert_eq!(DType::all().count(), 14);
        assert_eq!(DType::Int8.size(), 1);
        assert_eq!(DType::Half.size(), 2);
        assert_eq!(DType::Double.size(), 8);
        assert_eq!(DType::Bool.name(), "logical");
        assert_eq!(DType::Byte.name(), "uint8");
        assert_eq!(DType::Byte.marker(), 'B');
        assert_eq!(DType::Bool.marker(), 'T');
    }

    #[test]
    fn names_and_markers_go_both_ways() {
        for t in DType::all() {
            // Byte shares UInt8's name, so it is not found by name
            if t != DType::Byte {
                assert_eq!(DType::from_name(t.name()), Some(t), "{}", t.name());
            }
            assert_eq!(DType::from_marker(t.marker()), Some(t));
        }

        assert_eq!(DType::from_name("float64"), Some(DType::Double));
        assert_eq!(DType::from_name("float32"), Some(DType::Single));
        assert_eq!(DType::from_name("float16"), Some(DType::Half));
        assert_eq!(DType::from_name("bool"), Some(DType::Bool));
        assert_eq!(DType::from_name("byte"), Some(DType::Byte));
        assert_eq!(DType::from_name("nonesuch"), None);
        assert_eq!(DType::from_marker('Z'), None);
        assert!(DType::parse_name("int32").is_ok());
        assert!(DType::parse_name("nonesuch").is_err());
    }

    #[test]
    fn the_kind_tests_agree_with_cpp() {
        for t in DType::all() {
            assert_eq!(t.is_integer(), (t as u8) <= DType::UInt64 as u8);
            assert_eq!(
                t.is_signed(),
                matches!(t, DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64)
            );
            assert_eq!(
                t.is_float(),
                matches!(t, DType::Half | DType::Single | DType::Double)
            );
        }

        assert!(!DType::Bool.is_integer() && !DType::Bool.is_float());
    }

    #[test]
    fn rust_types_map_to_element_types() {
        assert_eq!(DType::of::<i8>(), Some(DType::Int8));
        assert_eq!(DType::of::<u64>(), Some(DType::UInt64));
        assert_eq!(DType::of::<f32>(), Some(DType::Single));
        assert_eq!(DType::of::<f64>(), Some(DType::Double));
    }

    #[test]
    fn halves_round_trip() {
        // the values a half holds exactly
        // 0xFFFF is a negative NaN, and a NaN does not keep its sign as an f32
        for h in [0u16, 1, 0x03FF, 0x0400, 0x7BFF, 0x8000] {
            let f = half_to_f32(h);
            assert_eq!(f32_to_half(f), h, "{h:#06x}");
        }

        assert_eq!(half_to_f32(0x3C00), 1.0);
        assert_eq!(half_to_f32(0xBC00), -1.0);
        assert_eq!(half_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(half_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(half_to_f32(0x7E00).is_nan());
        assert_eq!(half_to_f32(0x0001), 5.9604645e-8); // the smallest subnormal
        assert_eq!(half_to_f32(0x0400), 6.1035156e-5); // the smallest normal

        for f in [
            0.0f32,
            1.0,
            -1.0,
            0.5,
            3.140625,
            -65504.0,
            6.1035156e-5,
            5.9604645e-8,
        ] {
            let h = f32_to_half(f);
            assert_eq!(half_to_f32(h), f, "{f}");
        }
    }

    #[test]
    fn halves_overflow_and_round_to_nearest_even() {
        assert_eq!(f32_to_half(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_half(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(f32_to_half(f32::NAN), 0x7E00);
        assert_eq!(f32_to_half(-f32::NAN) & 0x7FFF, 0x7E00);
        assert_eq!(f32_to_half(70000.0), 0x7C00); // overflow to infinity
        assert_eq!(f32_to_half(1e-40), 0x0000); // below the smallest subnormal

        // an ulp above 1.0 is 2^-10: a fraction of it rounds to the nearest,
        // and exactly half an ulp goes to the even neighbour
        assert_eq!(f32_to_half(1.0 + 1.25 * 2.0f32.powi(-10)), 0x3C01);
        assert_eq!(f32_to_half(1.0 + 2.0f32.powi(-11)), 0x3C00); // half an ulp: down to 0
        assert_eq!(f32_to_half(1.0 + 1.5 * 2.0f32.powi(-10)), 0x3C02); // one and a half: up to 2
    }
}
