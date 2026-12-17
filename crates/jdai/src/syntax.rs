// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The nlohmann/json-style syntax of C++ jdai's `neurojson::jdata`, for [`Value`].

use std::borrow::Cow;

use crate::value::{FromValue, Value};
use crate::Result;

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

#[cfg(test)]
mod tests {
    use super::*;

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
