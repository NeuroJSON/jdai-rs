// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The nlohmann/json-style syntax of C++ jdai's `neurojson::jdata`, for [`Value`].

use std::borrow::Cow;

use crate::value::{FromValue, NdArray, Order, ToValue, Value};
use crate::{DType, Result};

impl Value {
    /// The value as a Rust type: C++'s `get<T>()`.
    /// `let s: String = j["name"].get_as()?;`
    ///
    /// # Errors
    ///
    /// As [`FromValue::from_value`]: [`Error::Type`] when the value is not of
    /// that kind, [`Error::OutOfRange`] when a number does not fit.
    pub fn get_as<T: FromValue>(&self) -> Result<T> {
        T::from_value(self)
    }

    /// The members of an object, or the items of a list with their indices as
    /// the keys (as C++'s and nlohmann/json's `items()`); nothing for other
    /// values. A member's name that is not UTF-8 shows its bytes as U+FFFD
    /// ([`Value::as_object`] has the raw [`Key`](crate::value::Key)s).
    pub fn items(&self) -> Box<dyn Iterator<Item = (Cow<'_, str>, &Value)> + '_> {
        match self {
            Value::Object(o) => Box::new(o.iter().map(|(k, v)| (k.to_str_lossy(), v))),
            Value::Array(a) => Box::new(
                a.items
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (Cow::Owned(i.to_string()), v)),
            ),
            _ => Box::new(std::iter::empty()),
        }
    }
}

// ---------------------------------------------------------------------------
// Conversions: j["x"] = 1.into(), j.set("x", 1)
// ---------------------------------------------------------------------------

macro_rules! from_scalar {
    ($($t:ty),*) => {
        $(impl From<$t> for Value {
            fn from(x: $t) -> Value {
                x.to_value()
            }
        })*
    };
}

from_scalar!(bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64, String);

impl From<&str> for Value {
    fn from(s: &str) -> Value {
        Value::string(s)
    }
}

impl From<&String> for Value {
    fn from(s: &String) -> Value {
        Value::string(s)
    }
}

impl From<isize> for Value {
    fn from(x: isize) -> Value {
        Value::integer(x as i64, DType::Int64)
    }
}

impl From<usize> for Value {
    fn from(x: usize) -> Value {
        Value::uinteger(x as u64, DType::UInt64)
    }
}

impl From<NdArray> for Value {
    fn from(a: NdArray) -> Value {
        Value::nd(a)
    }
}

impl<T: Into<Value>> From<Option<T>> for Value {
    /// The value, or null for `None`.
    fn from(x: Option<T>) -> Value {
        x.map_or(Value::Null, Into::into)
    }
}

impl From<Vec<Value>> for Value {
    /// A list of these values.
    fn from(items: Vec<Value>) -> Value {
        Value::list(items)
    }
}

impl From<Vec<&str>> for Value {
    /// A list of strings.
    fn from(items: Vec<&str>) -> Value {
        Value::list(items.into_iter().map(Value::from).collect())
    }
}

impl From<Vec<String>> for Value {
    /// A list of strings.
    fn from(items: Vec<String>) -> Value {
        Value::list(items.into_iter().map(Value::from).collect())
    }
}

impl From<Vec<bool>> for Value {
    /// A list of booleans.
    fn from(items: Vec<bool>) -> Value {
        Value::list(items.into_iter().map(Value::from).collect())
    }
}

macro_rules! from_numbers {
    ($($t:ty),*) => {
        $(
        impl From<&[$t]> for Value {
            /// A typed 1-D array, as BJData stores it (C++'s conversion of a
            /// container of numbers); [`Value::list`] makes a list.
            fn from(xs: &[$t]) -> Value {
                vector(xs)
            }
        }

        impl From<Vec<$t>> for Value {
            /// A typed 1-D array, as BJData stores it (C++'s conversion of a
            /// container of numbers); [`Value::list`] makes a list.
            fn from(xs: Vec<$t>) -> Value {
                vector(&xs)
            }
        }

        impl<const N: usize> From<[$t; N]> for Value {
            /// A typed 1-D array, as BJData stores it.
            fn from(xs: [$t; N]) -> Value {
                vector(&xs)
            }
        }
        )*
    };
}

from_numbers!(i8, i16, i32, i64, u8, u16, u32, u64, f32, f64);

// ---------------------------------------------------------------------------
// Typed N-D arrays
// ---------------------------------------------------------------------------

/// A Rust number type an N-D array can hold: its element type and its
/// little-endian bytes (the layout of jdai's arrays).
pub trait Element: Copy + Default + 'static {
    /// The element type.
    const DTYPE: DType;
    /// Writes the number into `out`, `DTYPE.size()` bytes.
    fn put(self, out: &mut [u8]);
    /// Reads a number from `b`, `DTYPE.size()` bytes.
    fn take(b: &[u8]) -> Self;
}

macro_rules! element {
    ($($t:ty => $d:ident),*) => {
        $(impl Element for $t {
            const DTYPE: DType = DType::$d;

            fn put(self, out: &mut [u8]) {
                out.copy_from_slice(&self.to_le_bytes());
            }

            fn take(b: &[u8]) -> $t {
                let mut a = [0u8; std::mem::size_of::<$t>()];
                a.copy_from_slice(b);
                <$t>::from_le_bytes(a)
            }
        })*
    };
}

element!(i8 => Int8, i16 => Int16, i32 => Int32, i64 => Int64, u8 => UInt8, u16 => UInt16,
         u32 => UInt32, u64 => UInt64, f32 => Single, f64 => Double);

fn pack<T: Element>(xs: &[T]) -> Vec<u8> {
    let es = T::DTYPE.size();
    let mut bytes = vec![0u8; xs.len() * es];
    for (x, out) in xs.iter().zip(bytes.chunks_exact_mut(es)) {
        x.put(out);
    }
    bytes
}

/// A typed 1-D array of these numbers.
fn vector<T: Element>(xs: &[T]) -> Value {
    let a = NdArray::from_bytes(
        T::DTYPE,
        vec![xs.len() as u64],
        Order::RowMajor,
        false,
        pack(xs),
    )
    .expect("the bytes are the elements");
    Value::nd(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions_keep_their_element_types() {
        assert_eq!(Value::from(1i32).dtype(), DType::Int32);
        assert_eq!(Value::from(1u8).dtype(), DType::UInt8);
        assert_eq!(Value::from(1.5f32).dtype(), DType::Single);
        assert_eq!(Value::from(usize::MAX).as_u64().unwrap(), u64::MAX);
        assert!(Value::from(None::<i32>).is_null());
        assert_eq!(Value::from(Some("x")).as_str().unwrap(), "x");
        let v = Value::from(vec!["a", "b"]);
        assert_eq!(v.as_array().unwrap().len(), 2);
    }

    #[test]
    fn a_vector_of_numbers_is_a_typed_array_and_reads_back() {
        for v in [
            Value::from(vec![1.5f64, 2.5, 3.5]),
            Value::from(&[1.5f64, 2.5, 3.5][..]),
            Value::from([1.5f64, 2.5, 3.5]),
        ] {
            let a = v.as_ndarray().unwrap();
            assert_eq!((a.dtype, a.dims.clone()), (DType::Double, vec![3]));
            assert_eq!(v.get_as::<Vec<f64>>().unwrap(), vec![1.5, 2.5, 3.5]);
        }

        let i = Value::from(vec![-1i16, 7]);
        assert_eq!(i.get_as::<Vec<i32>>().unwrap(), vec![-1, 7]);
        assert_eq!(i.get_as::<Vec<i16>>().unwrap(), vec![-1, 7]);
        let big = Value::from(vec![u64::MAX]);
        assert_eq!(big.get_as::<Vec<u64>>().unwrap(), vec![u64::MAX]);
    }

    #[test]
    fn items_lists_members_and_indexed_items() {
        let j = crate::json::parse(r#"{"a": 1, "b": [true, false]}"#).unwrap();
        let keys: Vec<String> = j.items().map(|(k, _)| k.into_owned()).collect();
        assert_eq!(keys, ["a", "b"]);
        let idx: Vec<String> = j
            .at("b")
            .unwrap()
            .items()
            .map(|(k, _)| k.into_owned())
            .collect();
        assert_eq!(idx, ["0", "1"]);
        assert_eq!(Value::Bool(true).items().count(), 0);
    }
}
