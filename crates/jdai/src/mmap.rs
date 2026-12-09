// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! JSON-Mmap tables (https://neurojson.org/jsonmmap/draft1, version 0.5): byte
//! locators of the values in a JSON or BJData document, for reading and
//! updating one value in place. Port of `mmap.cpp`.
//!
//! A table is an array of `[name, value]` records: metadata
//! (`["MmapVersion","0.5"]`, `["ReferenceFileBytes",N]`, ...) and locators
//! `[path, [start, length, before, after]]`:
//!
//! - `path`: `$` the document, `$k` the root `k` after it, `.key` or `['key']`
//!   a member, `[i]` an item
//! - `start`: the 1-based position of the value's first significant byte,
//!   counted from the byte after the table (an inline table) or from the start
//!   of the data (a standalone table)
//! - `length`: bytes from the first to the last significant byte
//! - `before`, `after`: the insignificant bytes around it (white space in JSON,
//!   the no-op `N` in BJData), room an in-place update may use
//!
//! This module is the table itself and the path syntax over a document; reading
//! a table from a file and writing one with fixed-width numbers live with the
//! file layer that uses them.

use crate::dtype::DType;
use crate::value::Value;

/// One locator of a [`MmapTable`]: the bytes of one value of a document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MmapEntry {
    /// The path of the value (`$`, `$k`, `.key`, `['key']`, `[i]`).
    pub path: String,
    /// The 1-based position of the value's first significant byte.
    pub start: u64,
    /// The bytes from the first to the last significant byte.
    pub length: u64,
    /// The insignificant bytes before it.
    pub before: u64,
    /// The insignificant bytes after it.
    pub after: u64,
    /// How many locator numbers the table holds (2 to 4).
    pub fields: usize,
}

impl Default for MmapEntry {
    fn default() -> MmapEntry {
        MmapEntry {
            path: String::new(),
            start: 0,
            length: 0,
            before: 0,
            after: 0,
            fields: 2,
        }
    }
}

/// A JSON-Mmap table: the metadata records and the locators of a document.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MmapTable {
    /// The records whose name is not a path (metadata).
    pub meta: Vec<(String, Value)>,
    /// The locators, in the order the table holds them.
    pub entries: Vec<MmapEntry>,
}

impl MmapTable {
    /// The locator of a path, or `None` when the table has none.
    pub fn find(&self, path: &str) -> Option<&MmapEntry> {
        self.entries.iter().find(|e| e.path == path)
    }

    /// The locator of a path, mutably.
    pub fn find_mut(&mut self, path: &str) -> Option<&mut MmapEntry> {
        self.entries.iter_mut().find(|e| e.path == path)
    }

    /// A metadata value, or `None` when the table has none.
    pub fn meta_value(&self, name: &str) -> Option<&Value> {
        self.meta.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }

    /// The table as a value: `[[name, value], ..., [path, [start, length, ...]], ...]`.
    pub fn to_value(&self) -> Value {
        let mut t = Vec::with_capacity(self.meta.len() + self.entries.len());

        for (name, v) in &self.meta {
            t.push(Value::list(vec![Value::string(name.clone()), v.clone()]));
        }

        for e in &self.entries {
            let f = [e.start, e.length, e.before, e.after];
            let mut loc = Vec::with_capacity(e.fields.min(4));

            for &x in f.iter().take(e.fields.min(4)) {
                loc.push(Value::uinteger(x, DType::UInt64));
            }

            t.push(Value::list(vec![
                Value::string(e.path.clone()),
                Value::list(loc),
            ]));
        }

        Value::list(t)
    }

    /// Read a table from a value; `None` when `v` is not one (an array of
    /// `[string, value]` records with at least one path or an `MmapVersion`).
    pub fn from_value(v: &Value) -> Option<MmapTable> {
        let items = v.as_array().ok()?;

        if items.is_empty() {
            return None;
        }

        let mut t = MmapTable::default();
        let mut table = false;

        for rec in items {
            let r = rec.as_array().ok()?;

            if r.len() < 2 || !r[0].is_string() {
                return None;
            }

            let name = r[0].as_str().ok()?;

            if name.starts_with('$') {
                let mut f = Vec::new();
                locator_numbers(&r[1], &mut f)?;

                let mut e = MmapEntry {
                    path: name.to_string(),
                    fields: f.len().min(4),
                    ..Default::default()
                };
                e.start = f.first().copied().unwrap_or(0);
                e.length = f.get(1).copied().unwrap_or(0);
                e.before = f.get(2).copied().unwrap_or(0);
                e.after = f.get(3).copied().unwrap_or(0);
                t.entries.push(e);
                table = true;
            } else {
                table |= name == "MmapVersion";
                t.meta.push((name.to_string(), r[1].clone()));
            }
        }

        if table {
            Some(t)
        } else {
            None
        }
    }
}

/// The numbers of a locator: a list of numbers, or a numeric N-D array.
fn locator_numbers(v: &Value, out: &mut Vec<u64>) -> Option<()> {
    out.clear();

    if let Ok(a) = v.as_ndarray() {
        if a.complex || !(a.dtype.is_integer() || a.dtype.is_float()) {
            return None;
        }

        for k in 0..a.numel() {
            let d = a.get(k);

            if d.is_nan() || d < 0.0 {
                return None;
            }

            out.push(d as u64);
        }

        return Some(());
    }

    let items = v.as_array().ok()?;

    for x in items {
        if !x.is_number() {
            return None;
        }

        let d = x.as_double().ok()?;

        if d.is_nan() || d < 0.0 {
            return None;
        }

        out.push(if x.dtype().is_integer() {
            x.as_u64().ok()?
        } else {
            d as u64
        });
    }

    Some(())
}

/// The path of a member: `base.key`, or `base['key']` when the key holds
/// `.`, `[`, `]`, `'` or `\`, or is empty (a `'` or `\` in it escaped by a
/// backslash).
pub fn mmap_member(base: &str, key: &str) -> String {
    if !key.is_empty() && !key.contains(['.', '[', ']', '\'', '\\']) {
        return format!("{base}.{key}");
    }

    let mut s = String::with_capacity(base.len() + key.len() + 4);
    s.push_str(base);
    s.push_str("['");

    for c in key.chars() {
        if c == '\'' || c == '\\' {
            s.push('\\');
        }

        s.push(c);
    }

    s.push_str("']");
    s
}

/// The path of an array item: `base[i]`.
pub fn mmap_item(base: &str, i: u64) -> String {
    format!("{base}[{i}]")
}

/// One step of a path: a member name, or an item index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MmapStep {
    /// Whether the step is an item index rather than a member name.
    pub index: bool,
    /// The member name (when [`MmapStep::index`] is false).
    pub name: String,
    /// The item index (when [`MmapStep::index`] is true).
    pub i: u64,
}

/// The steps of a path (`$`, `$0` or `$k` first; then `.name`, `['name']`,
/// `[i]`), with the root number (`0` for `$` and `$0`); `None` when it is not a
/// path.
pub fn mmap_steps(path: &str) -> Option<(u64, Vec<MmapStep>)> {
    let b = path.as_bytes();

    if b.is_empty() || b[0] != b'$' {
        return None;
    }

    let mut k = 1;
    let mut r: u64 = 0;

    while k < b.len() && b[k].is_ascii_digit() {
        r = r * 10 + (b[k] - b'0') as u64;
        k += 1;
    }

    let mut steps = Vec::new();

    while k < b.len() {
        let mut s = MmapStep {
            index: false,
            name: String::new(),
            i: 0,
        };

        if b[k] == b'.' {
            // up to the next '.' or '['
            let mut e = k + 1;

            while e < b.len() && b[e] != b'.' && b[e] != b'[' {
                e += 1;
            }

            s.name = path[k + 1..e].to_string();
            k = e;
        } else if b[k] == b'[' && k + 1 < b.len() && b[k + 1] == b'\'' {
            k += 2;

            while k < b.len() && b[k] != b'\'' {
                if b[k] == b'\\' && k + 1 < b.len() {
                    k += 1;
                }

                // the byte is part of a (possibly multi-byte) UTF-8 character
                let c = path[k..].chars().next()?;
                s.name.push(c);
                k += c.len_utf8();
            }

            if k + 1 >= b.len() || b[k + 1] != b']' {
                return None;
            }

            k += 2;
        } else if b[k] == b'[' {
            let e = path[k..].find(']')? + k;

            if e == k + 1 {
                return None;
            }

            s.index = true;

            for &c in &b[k + 1..e] {
                if !c.is_ascii_digit() {
                    return None;
                }

                s.i = s.i * 10 + (c - b'0') as u64;
            }

            k = e + 1;
        } else {
            return None;
        }

        steps.push(s);
    }

    Some((r, steps))
}

/// The value at a path in a document (root `0` only), or `None` when there is
/// none.
pub fn mmap_lookup<'a>(doc: &'a Value, path: &str) -> Option<&'a Value> {
    let (root, steps) = mmap_steps(path)?;

    if root != 0 {
        return None;
    }

    let mut v = doc;

    for s in &steps {
        v = if s.index {
            let items = v.as_array().ok()?;
            items.get(s.i as usize)?
        } else {
            v.get(&s.name)?
        };
    }

    Some(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::{NdArray, Order};

    fn u64_arr(v: &[u64]) -> Value {
        let mut b = Vec::with_capacity(v.len() * 8);

        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }

        Value::nd(
            NdArray::from_bytes(
                DType::UInt64,
                vec![v.len() as u64],
                Order::RowMajor,
                false,
                b,
            )
            .unwrap(),
        )
    }

    fn f64_arr(v: &[f64]) -> Value {
        let mut b = Vec::with_capacity(v.len() * 8);

        for &x in v {
            b.extend_from_slice(&x.to_le_bytes());
        }

        Value::nd(
            NdArray::from_bytes(
                DType::Double,
                vec![v.len() as u64],
                Order::RowMajor,
                false,
                b,
            )
            .unwrap(),
        )
    }

    #[test]
    fn member_paths_quote_when_needed() {
        assert_eq!(mmap_member("$", "foo"), "$.foo");
        assert_eq!(mmap_member("$.a", "b"), "$.a.b");
        assert_eq!(mmap_member("$", "a.b"), "$['a.b']");
        assert_eq!(mmap_member("$", "a[0]"), "$['a[0]']");
        assert_eq!(mmap_member("$", "a]b"), "$['a]b']");
        assert_eq!(mmap_member("$", ""), "$['']");
        // a quote or a backslash in the key is escaped
        assert_eq!(mmap_member("$", "a'b"), "$['a\\'b']");
        assert_eq!(mmap_member("$", "a\\b"), "$['a\\\\b']");
    }

    #[test]
    fn item_paths_are_brackets() {
        assert_eq!(mmap_item("$", 0), "$[0]");
        assert_eq!(mmap_item("$.a", 12), "$.a[12]");
    }

    #[test]
    fn steps_parse_the_whole_syntax() {
        // the document and the roots after it
        assert_eq!(mmap_steps("$"), Some((0, vec![])));
        assert_eq!(mmap_steps("$0"), Some((0, vec![])));
        assert_eq!(mmap_steps("$2"), Some((2, vec![])));
        assert_eq!(mmap_steps("$10"), Some((10, vec![])));

        // a member by name, quoted or bare
        assert_eq!(
            mmap_steps("$.foo"),
            Some((
                0,
                vec![MmapStep {
                    index: false,
                    name: "foo".into(),
                    i: 0
                }]
            ))
        );
        assert_eq!(
            mmap_steps("$['foo']"),
            Some((
                0,
                vec![MmapStep {
                    index: false,
                    name: "foo".into(),
                    i: 0
                }]
            ))
        );
        // an item by index
        assert_eq!(
            mmap_steps("$[3]"),
            Some((
                0,
                vec![MmapStep {
                    index: true,
                    name: String::new(),
                    i: 3
                }]
            ))
        );
        // several steps
        let (_, s) = mmap_steps("$.a[2].b").unwrap();
        assert_eq!(s.len(), 3);
        assert_eq!(s[0].name, "a");
        assert!(s[1].index && s[1].i == 2);
        assert_eq!(s[2].name, "b");

        // a quoted name holds the characters that would otherwise end it
        let (_, s) = mmap_steps("$['a.b']").unwrap();
        assert_eq!(s[0].name, "a.b");
        let (_, s) = mmap_steps("$['a\\'b']").unwrap();
        assert_eq!(s[0].name, "a'b");
        let (_, s) = mmap_steps("$['a\\\\b']").unwrap();
        assert_eq!(s[0].name, "a\\b");
        // a multi-byte character survives the byte-wise scan
        let (_, s) = mmap_steps("$['\u{1F600}']").unwrap();
        assert_eq!(s[0].name, "\u{1F600}");
    }

    #[test]
    fn steps_reject_malformed_paths() {
        assert_eq!(mmap_steps(""), None);
        assert_eq!(mmap_steps("foo"), None);
        assert_eq!(mmap_steps(".foo"), None);
        assert_eq!(mmap_steps("$["), None);
        assert_eq!(mmap_steps("$[x]"), None);
        assert_eq!(mmap_steps("$[]"), None);
        assert_eq!(mmap_steps("$['a'"), None); // no closing bracket
        assert_eq!(mmap_steps("$['a'b]"), None); // not closed by ']
        assert_eq!(mmap_steps("$.a["), None);
        assert_eq!(mmap_steps("$a"), None); // neither a root digit nor a step
        assert_eq!(mmap_steps("$2x"), None); // a root, then a non-step
    }

    #[test]
    fn lookup_walks_the_document() {
        let doc = Value::map(vec![
            (
                "a".to_string(),
                Value::map(vec![("b".to_string(), Value::integer(5, DType::Int64))]),
            ),
            (
                "c".to_string(),
                Value::list(vec![
                    Value::integer(10, DType::Int64),
                    Value::integer(20, DType::Int64),
                ]),
            ),
        ]);

        assert_eq!(mmap_lookup(&doc, "$").unwrap(), &doc);
        assert_eq!(mmap_lookup(&doc, "$.a.b").unwrap().as_i64().unwrap(), 5);
        assert_eq!(
            mmap_lookup(&doc, "$.a")
                .unwrap()
                .get("b")
                .unwrap()
                .as_i64()
                .unwrap(),
            5
        );
        assert_eq!(mmap_lookup(&doc, "$.c[1]").unwrap().as_i64().unwrap(), 20);
        assert_eq!(
            mmap_lookup(&doc, "$['c'][0]").unwrap().as_i64().unwrap(),
            10
        );

        // absent, out of range, and a root other than the document
        assert!(mmap_lookup(&doc, "$.z").is_none());
        assert!(mmap_lookup(&doc, "$.a.z").is_none());
        assert!(mmap_lookup(&doc, "$.c[5]").is_none());
        assert!(mmap_lookup(&doc, "$.c.z").is_none()); // a name into an array
        assert!(mmap_lookup(&doc, "$1.a").is_none());
        assert!(mmap_lookup(&doc, "nope").is_none());
    }

    #[test]
    fn a_table_round_trips_through_a_value() {
        let t = MmapTable {
            meta: vec![
                ("MmapVersion".to_string(), Value::string("0.5")),
                (
                    "ReferenceFileBytes".to_string(),
                    Value::uinteger(100, DType::UInt64),
                ),
            ],
            entries: vec![
                MmapEntry {
                    path: "$".into(),
                    start: 1,
                    length: 100,
                    before: 0,
                    after: 0,
                    fields: 2,
                },
                MmapEntry {
                    path: "$.a".into(),
                    start: 5,
                    length: 10,
                    before: 2,
                    after: 1,
                    fields: 4,
                },
            ],
        };

        let v = t.to_value();
        let back = MmapTable::from_value(&v).expect("a table");
        assert_eq!(back.meta.len(), 2);
        assert_eq!(back.meta[0].0, "MmapVersion");
        assert_eq!(back.meta[0].1.as_str().unwrap(), "0.5");
        assert_eq!(back.entries.len(), 2);
        assert_eq!(back.entries[0].path, "$");
        assert_eq!(back.entries[0].fields, 2);
        assert_eq!(back.entries[0].start, 1);
        assert_eq!(back.entries[0].length, 100);
        assert_eq!(back.entries[1].fields, 4);
        assert_eq!(back.entries[1].after, 1);
        // the whole table is unchanged
        assert_eq!(back, t);
    }

    #[test]
    fn locator_numbers_come_from_lists_and_arrays() {
        let mut f = Vec::new();

        // a list of integers and of floats
        assert!(locator_numbers(
            &Value::list(vec![
                Value::uinteger(1, DType::UInt64),
                Value::uinteger(2, DType::UInt64),
            ]),
            &mut f
        )
        .is_some());
        assert_eq!(f, vec![1, 2]);

        assert!(locator_numbers(
            &Value::list(vec![
                Value::number(DType::Double, 1.0),
                Value::number(DType::Double, 2.0),
            ]),
            &mut f
        )
        .is_some());
        assert_eq!(f, vec![1, 2]);

        // an N-D array of integers, and of floats
        assert!(locator_numbers(&u64_arr(&[3, 4, 5]), &mut f).is_some());
        assert_eq!(f, vec![3, 4, 5]);
        assert!(locator_numbers(&f64_arr(&[1.0, 2.0]), &mut f).is_some());
        assert_eq!(f, vec![1, 2]);

        // a negative, a non-number, a string and a map are not locators
        assert!(
            locator_numbers(&Value::list(vec![Value::integer(-1, DType::Int64)]), &mut f).is_none()
        );
        assert!(locator_numbers(&Value::string("x"), &mut f).is_none());
        assert!(locator_numbers(
            &Value::map(vec![("a".to_string(), Value::uinteger(1, DType::UInt64))]),
            &mut f
        )
        .is_none());
        assert!(locator_numbers(&Value::Null, &mut f).is_none());

        // a list holding a non-number, an N-D array with a negative element,
        // and a complex N-D array are not locators
        assert!(locator_numbers(
            &Value::list(vec![Value::uinteger(1, DType::UInt64), Value::string("x"),]),
            &mut f
        )
        .is_none());
        assert!(locator_numbers(&f64_arr(&[-1.0, 2.0]), &mut f).is_none());

        let mut cb = Vec::new();
        cb.extend_from_slice(&1.0f64.to_le_bytes());
        cb.extend_from_slice(&0.0f64.to_le_bytes());
        let cpx = NdArray::from_bytes(DType::Double, vec![1], Order::RowMajor, true, cb).unwrap();
        assert!(locator_numbers(&Value::nd(cpx), &mut f).is_none());
    }

    #[test]
    fn from_value_rejects_what_is_not_a_table() {
        // not an array, or empty
        assert!(MmapTable::from_value(&Value::integer(1, DType::Int64)).is_none());
        assert!(MmapTable::from_value(&Value::list(vec![])).is_none());

        // a record that is not [string, value]
        assert!(MmapTable::from_value(&Value::list(vec![Value::list(vec![
            Value::integer(1, DType::Int64),
            Value::Null,
        ])]))
        .is_none());
        assert!(
            MmapTable::from_value(&Value::list(vec![Value::list(vec![Value::string(
                "MmapVersion"
            ),])]))
            .is_none()
        );

        // a path whose locator is not numbers
        assert!(MmapTable::from_value(&Value::list(vec![Value::list(vec![
            Value::string("$"),
            Value::string("x"),
        ])]))
        .is_none());

        // records with no path and no MmapVersion are not a table
        assert!(MmapTable::from_value(&Value::list(vec![Value::list(vec![
            Value::string("Author"),
            Value::string("me"),
        ])]))
        .is_none());

        // an MmapVersion alone makes it a table
        let v = Value::list(vec![Value::list(vec![
            Value::string("MmapVersion"),
            Value::string("0.5"),
        ])]);
        assert!(MmapTable::from_value(&v).is_some());
    }

    #[test]
    fn find_and_meta_read_the_table() {
        let t = MmapTable {
            meta: vec![("MmapVersion".to_string(), Value::string("0.5"))],
            entries: vec![MmapEntry {
                path: "$.a".into(),
                start: 7,
                length: 3,
                fields: 2,
                ..Default::default()
            }],
        };

        assert!(t.find("$.a").is_some());
        assert_eq!(t.find("$.a").unwrap().start, 7);
        assert!(t.find("$.b").is_none());
        assert_eq!(
            t.meta_value("MmapVersion").unwrap().as_str().unwrap(),
            "0.5"
        );
        assert!(t.meta_value("Nope").is_none());

        let mut t = t;
        assert!(t.find_mut("$.a").is_some());
        t.find_mut("$.a").unwrap().start = 9;
        assert_eq!(t.find("$.a").unwrap().start, 9);
        assert!(t.find_mut("$.z").is_none());
    }
}
