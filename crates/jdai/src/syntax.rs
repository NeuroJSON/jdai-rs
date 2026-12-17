// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The nlohmann/json-style syntax of C++ jdai's `neurojson::jdata`, for [`Value`].
//!
//! Reading a member that is not there (`j["nope"]`) gives null, as serde_json
//! does (C++'s const `operator[]` throws; [`Value::at`] is that form here).
//! Assigning to one creates it, a null value becoming an object or a list as in
//! C++. Indexing a value of another kind with a key or an index panics, as
//! Rust's own containers do; [`Value::get_mut`] and [`Value::at`] are the
//! forms that do not.

use std::borrow::Cow;
use std::ops::{Index, IndexMut};
use std::sync::Arc;

use crate::value::{FromValue, NdArray, Order, ToValue, Value};
use crate::{DType, Error, Result};

/// What `j["nope"]` reads as.
static NULL: Value = Value::Null;

// ---------------------------------------------------------------------------
// j["key"], j[i]
// ---------------------------------------------------------------------------

impl Index<&str> for Value {
    type Output = Value;

    /// A member, or null when there is none (or the value is not an object).
    fn index(&self, key: &str) -> &Value {
        self.get(key).unwrap_or(&NULL)
    }
}

impl Index<&String> for Value {
    type Output = Value;

    fn index(&self, key: &String) -> &Value {
        &self[key.as_str()]
    }
}

impl Index<usize> for Value {
    type Output = Value;

    /// An item, or null when the index is past the end (or the value is not a
    /// list).
    fn index(&self, i: usize) -> &Value {
        match self {
            Value::Array(a) => a.items.get(i).unwrap_or(&NULL),
            _ => &NULL,
        }
    }
}

impl IndexMut<&str> for Value {
    /// A member to assign to, added (as null) when the key is not there; a null
    /// value becomes an object first, as C++'s `operator[]`.
    ///
    /// # Panics
    ///
    /// When the value is neither null nor an object.
    fn index_mut(&mut self, key: &str) -> &mut Value {
        if self.is_null() {
            *self = Value::object();
        }

        let kind = self.type_name();

        match self {
            Value::Object(o) => {
                let o = Arc::make_mut(o);
                let i = match o.iter().position(|(k, _)| k == key) {
                    Some(i) => i,
                    None => {
                        o.push((key.into(), Value::Null));
                        o.len() - 1
                    }
                };
                &mut o[i].1
            }
            _ => panic!("cannot index {kind} with the key \"{key}\": only an object has members"),
        }
    }
}

impl IndexMut<&String> for Value {
    fn index_mut(&mut self, key: &String) -> &mut Value {
        &mut self[key.as_str()]
    }
}

impl IndexMut<usize> for Value {
    /// An item to assign to, the list growing with nulls when the index is past
    /// the end; a null value becomes a list first, as C++'s `operator[]`.
    ///
    /// # Panics
    ///
    /// When the value is neither null nor a list (an N-D array's elements are
    /// reached through a typed view, `view_mut::<T>()`).
    fn index_mut(&mut self, i: usize) -> &mut Value {
        if self.is_null() {
            *self = Value::array();
        }

        let kind = self.type_name();

        match self {
            Value::Array(a) => {
                let a = Arc::make_mut(a);
                if i >= a.items.len() {
                    a.items.resize(i + 1, Value::Null);
                }
                &mut a.items[i]
            }
            Value::Nd(_) => {
                panic!("an N-D array has no items to index: use view_mut::<T>() for its elements")
            }
            _ => panic!("cannot index {kind} with [{i}]: only a list has items"),
        }
    }
}

impl Value {
    /// A member to change in place, or `None` when there is no such member (or
    /// the value is not an object).
    pub fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        match self {
            Value::Object(o) => {
                let o = Arc::make_mut(o);
                o.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v)
            }
            _ => None,
        }
    }

    /// An item to change in place, or `None` when the index is past the end (or
    /// the value is not a list).
    pub fn index_mut_opt(&mut self, i: usize) -> Option<&mut Value> {
        match self {
            Value::Array(a) => Arc::make_mut(a).items.get_mut(i),
            _ => None,
        }
    }

    /// A member to change in place, or an error when it is not there: the
    /// mutable [`Value::at`].
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] when there is no such member.
    pub fn at_mut(&mut self, key: &str) -> Result<&mut Value> {
        self.get_mut(key)
            .ok_or_else(|| Error::OutOfRange(format!("no member '{key}'")))
    }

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

// ---------------------------------------------------------------------------
// jdata!({...})
// ---------------------------------------------------------------------------

/// A value written as JSON, as C++'s initializer lists and serde_json's
/// `json!`:
///
/// ```
/// use jdai::jdata;
///
/// let subject = "s01";
/// let j = jdata!({
///     "name": "scan",
///     "tags": ["a", "b", null],
///     "dims": [181, 217, 181],
///     "meta": {"subject": subject, "age": 30 + 1, "ok": true},
///     "spectrum": (vec![0.0f32; 16])
/// });
/// assert_eq!(j["meta"]["subject"].as_str().unwrap(), "s01");
/// ```
///
/// A member's name is a string literal, a variable, or an expression in
/// parentheses. A value is `null`, a list `[..]`, an object `{..}`, or any Rust
/// expression that converts into a [`Value`](crate::value::Value) (numbers,
/// strings, booleans, `Vec`s, typed arrays, values); an expression that holds
/// a comma or braces goes in parentheses. A list of numbers here is a list, as
/// C++'s braces make one; a `Vec` of numbers is a typed 1-D array. A large
/// literal may need a higher `#![recursion_limit]`, as with `json!`.
#[macro_export]
macro_rules! jdata {
    // a list's items, gathered one at a time
    (@list [$($done:expr,)*] []) => { vec![$($done,)*] };
    (@list [$($done:expr,)*] [$($cur:tt)+]) => { vec![$($done,)* $crate::jdata!($($cur)+)] };
    (@list [$($done:expr,)*] [$($cur:tt)+] , $($rest:tt)*) => {
        $crate::jdata!(@list [$($done,)* $crate::jdata!($($cur)+),] [] $($rest)*)
    };
    (@list [$($done:expr,)*] [$($cur:tt)*] $t:tt $($rest:tt)*) => {
        $crate::jdata!(@list [$($done,)*] [$($cur)* $t] $($rest)*)
    };

    // an object's members, gathered one at a time
    (@obj [$($done:expr,)*] []) => { vec![$($done,)*] };
    (@obj [$($done:expr,)*] [$k:tt : $($cur:tt)+]) => {
        vec![$($done,)* ($crate::jdata!(@key $k), $crate::jdata!($($cur)+))]
    };
    (@obj [$($done:expr,)*] [$k:tt : $($cur:tt)+] , $($rest:tt)*) => {
        $crate::jdata!(@obj [$($done,)* ($crate::jdata!(@key $k), $crate::jdata!($($cur)+)),] [] $($rest)*)
    };
    (@obj [$($done:expr,)*] [$($cur:tt)*] $t:tt $($rest:tt)*) => {
        $crate::jdata!(@obj [$($done,)*] [$($cur)* $t] $($rest)*)
    };

    (@key $k:literal) => { $crate::value::Key::from($k) };
    (@key ($k:expr)) => { $crate::value::Key::from($k) };
    (@key $k:ident) => { $crate::value::Key::from($k) };

    (null) => { $crate::value::Value::Null };
    ([]) => { $crate::value::Value::array() };
    ([ $($t:tt)+ ]) => { $crate::value::Value::list($crate::jdata!(@list [] [] $($t)+)) };
    ({}) => { $crate::value::Value::object() };
    ({ $($t:tt)+ }) => {
        $crate::value::Value::map::<$crate::value::Key>($crate::jdata!(@obj [] [] $($t)+))
    };
    ($e:expr) => { $crate::value::Value::from($e) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_reads_members_and_items_and_null_when_missing() {
        let j = crate::json::parse(r#"{"a": {"b": [10, 20]}, "s": "x"}"#).unwrap();
        assert_eq!(j["a"]["b"][1].as_i64().unwrap(), 20);
        assert_eq!(j["s"].as_str().unwrap(), "x");
        assert!(j["nope"].is_null());
        assert!(j["nope"]["deeper"][3].is_null());
        assert!(j["s"]["not an object"].is_null());
        let key = String::from("s");
        assert_eq!(j[&key].as_str().unwrap(), "x");
    }

    #[test]
    fn assignment_creates_members_and_grows_lists() {
        let mut j = Value::Null;
        j["meta"]["subject"] = "s01".into();
        j["meta"]["age"] = 31.into();
        j["list"][2] = true.into();
        j["meta"]["subject"] = "s02".into(); // replaces, keeps the order
        assert_eq!(
            crate::json::dump(&j, &Default::default()).unwrap(),
            r#"{"meta":{"subject":"s02","age":31},"list":[null,null,true]}"#
        );
    }

    #[test]
    fn assignment_copies_a_shared_value_first() {
        let mut a = Value::Null;
        a["x"] = 1.into();
        let b = a.clone();
        a["x"] = 2.into();
        assert_eq!(a["x"].as_i64().unwrap(), 2);
        assert_eq!(b["x"].as_i64().unwrap(), 1);
    }

    #[test]
    #[should_panic(expected = "only an object has members")]
    fn a_key_on_a_number_panics() {
        let mut j = Value::from(1);
        j["a"] = 2.into();
    }

    #[test]
    #[should_panic(expected = "view_mut")]
    fn an_index_on_an_nd_array_panics() {
        let mut j = Value::from(vec![1.0, 2.0]);
        j[0] = 2.into();
    }

    #[test]
    fn push_and_set_on_members() {
        let mut j = crate::json::parse(r#"{"tags": ["a"]}"#).unwrap();
        j["tags"].push("b");
        j["tags"].push(3);
        j.set("n", 1.5);
        j["new"].push("first"); // null becomes a list
        assert_eq!(
            crate::json::dump(&j, &Default::default()).unwrap(),
            r#"{"tags":["a","b",3],"n":1.5,"new":["first"]}"#
        );
    }

    #[test]
    fn get_mut_and_at_mut() {
        let mut j = crate::json::parse(r#"{"a": 1}"#).unwrap();
        *j.get_mut("a").unwrap() = 5.into();
        assert!(j.get_mut("b").is_none());
        assert!(j.at_mut("b").is_err());
        *j.at_mut("a").unwrap() = 6.into();
        assert_eq!(j["a"].get_as::<i32>().unwrap(), 6);
        let mut l = crate::json::parse("[1, 2]").unwrap();
        *l.index_mut_opt(1).unwrap() = 9.into();
        assert!(l.index_mut_opt(2).is_none());
        assert_eq!(l[1].get_as::<i64>().unwrap(), 9);
    }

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

    #[test]
    fn the_jdata_macro_builds_nested_values() {
        let who = "s01";
        let key = String::from("dyn");
        let j = jdata!({
            "name": "scan",
            "empty": {},
            "none": [],
            "tags": ["a", "b", null,],
            "n": -2,
            "x": 1.5 * 2.0,
            "meta": {"subject": who, "ok": true},
            (key): [[1, 2], [3]],
            "vec": (vec![1.0f32, 2.0]),
        });
        assert_eq!(
            crate::json::dump(&j, &Default::default()).unwrap(),
            r#"{"name":"scan","empty":{},"none":[],"tags":["a","b",null],"n":-2,"x":3,"meta":{"subject":"s01","ok":true},"dyn":[[1,2],[3]],"vec":[1,2]}"#
        );
        assert!(j["vec"].as_ndarray().is_ok());
        assert!(j["tags"].as_array().is_ok());
        assert!(jdata!(null).is_null());
        assert_eq!(jdata!("s").as_str().unwrap(), "s");
    }
}
