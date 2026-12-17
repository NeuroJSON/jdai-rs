// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! JData replacement records: the `_DataReplace_` mechanism of in-place updates.
//!
//! A value an update moves out of its place is appended after the document as
//! a new root,
//!
//! ```text
//! {"_DataInfo_": {"_DataReplaces_": "<the path of its place>"}, "_DataRecord_": <the value>}
//! ```
//!
//! and its place holds a stub, `{"_DataReplace_": "$k"}`: `k` counts the roots
//! after the document from 1. A stub is not data: it is the value of the record
//! it names, which must name the stub's path back.
//!
//! Reads put the moved values back ([`resolve_moved`], called from
//! [`crate::api::load_bytes`]); [`jdata_replace`] does the same for a list of
//! roots a binding parsed itself.

use crate::api::{Format, LoadOptions};
use crate::error::{Error, Result};
use crate::mmap::{self, MmapTable};
use crate::value::{Key, Value};

/// The bytes of a replacement record up to its value (C++ `api.cpp`'s
/// `record_prefix`): the JSON text of the record's header, or its BJData bytes
/// with the replaced path as an 8-byte little-endian length-prefixed string.
pub fn record_prefix(path: &str, json: bool) -> Vec<u8> {
    if json {
        let mut q = String::with_capacity(path.len() + 2);

        for c in path.chars() {
            if c == '"' || c == '\\' {
                q.push('\\');
            }

            q.push(c);
        }

        let mut b = format!("{{\"_DataInfo_\":{{\"_DataReplaces_\":\"{q}\"}},\"_DataRecord_\":")
            .into_bytes();
        let _ = &mut b;
        return b;
    }

    fn key(b: &mut Vec<u8>, k: &str) {
        b.push(b'U');
        b.push(k.len() as u8);
        b.extend_from_slice(k.as_bytes());
    }

    let mut b = b"{".to_vec();
    key(&mut b, "_DataInfo_");
    b.push(b'{');
    key(&mut b, "_DataReplaces_");
    b.push(b'S');
    b.push(b'L');

    for k in 0..8 {
        b.push(((path.len() as u64 >> (8 * k)) & 0xFF) as u8);
    }

    b.extend_from_slice(path.as_bytes());
    b.push(b'}');
    key(&mut b, "_DataRecord_");
    b
}

/// The stub of a value moved to root `k` after the document (C++ `api.cpp`'s
/// `stub_bytes`).
pub fn stub_bytes(k: u64, json: bool) -> Vec<u8> {
    let r = format!("${k}");

    if json {
        return format!("{{\"_DataReplace_\":\"{r}\"}}").into_bytes();
    }

    let mut b = b"{U".to_vec();
    b.push(b"_DataReplace_".len() as u8);
    b.extend_from_slice(b"_DataReplace_");
    b.push(b'S');
    b.push(b'U');
    b.push(r.len() as u8);
    b.extend_from_slice(r.as_bytes());
    b.push(b'}');
    b
}

/// Whether `v` is a stub (`{"_DataReplace_": "$k"}`); `Ok(None)` when it is not
/// one at all, and the root `k` it names when it is (C++ `api.cpp`'s
/// `stub_ref`, which throws for a stub of the wrong form).
pub fn stub_ref(v: &Value) -> Result<Option<u64>> {
    if !v.is_object() || v.size() != 1 {
        return Ok(None);
    }

    let Some((name, r)) = v.as_object().ok().and_then(|m| m.first()) else {
        return Ok(None);
    };

    if name != "_DataReplace_" {
        return Ok(None);
    }

    let s = r.as_str()?;

    if s.len() < 2 || !s.starts_with('$') || s[1..].chars().any(|c| !c.is_ascii_digit()) {
        return Err(Error::bad(
            "jdata: _DataReplace_ must hold \"$k\" (the k-th root after the document)",
        ));
    }

    Ok(Some(s[1..].parse().unwrap_or(0)))
}

/// Whether `v` is a replacement record; `Some` with the path it replaces.
pub fn replacement_record(v: &Value) -> Option<&str> {
    let info = if v.is_object() && v.size() == 2 {
        v.get("_DataInfo_")
    } else {
        None
    };
    let r = info.and_then(|i| i.get("_DataReplaces_"));
    let of = r.filter(|r| r.is_string()).and_then(|r| r.as_str().ok())?;
    v.get("_DataRecord_")?;
    Some(of)
}

/// Whether `v` is a JSON-Mmap table as a value: a list of records whose first
/// is `["MmapVersion", ...]` (C++ `api.cpp`'s `mmap_table_value`).
pub fn mmap_table_value(v: &Value) -> bool {
    let Some(items) = v.as_array().ok() else {
        return false;
    };

    let Some(first) = items.first().and_then(|f| f.as_array().ok()) else {
        return false;
    };

    first.len() == 2 && first[0].is_string() && first[0].as_str().ok() == Some("MmapVersion")
}

/// The roots after the document: the `[start, end)` of root `k` at
/// `span[k - 1]` (C++ `api.cpp`'s `internal::Roots`).
pub struct Roots {
    /// The spans of the roots, in order.
    pub span: Vec<(usize, usize)>,
    scanned: bool,
}

impl Roots {
    /// An empty, unscanned set of roots.
    pub fn new() -> Roots {
        Roots {
            span: Vec::new(),
            scanned: false,
        }
    }

    /// Scan the roots after the document, parsing each once (C++ `Roots::scan`).
    pub fn scan(&mut self, f: Format, p: &[u8], docend: usize, o: &LoadOptions) {
        if self.scanned {
            return;
        }

        self.scanned = true;
        let json = matches!(f, Format::Json | Format::Yaml);
        let mut at = docend;

        loop {
            while at < p.len()
                && (if json {
                    matches!(p[at], b' ' | b'\n' | b'\r' | b'\t')
                } else {
                    p[at] == b'N'
                })
            {
                at += 1;
            }

            if at >= p.len() {
                return;
            }

            let a = at;

            match parse_one(f, p, at, o) {
                Some((v, end)) => {
                    let _ = v;
                    self.span.push((a, end));
                    at = end;
                }
                None => return,
            }
        }
    }
}

impl Default for Roots {
    fn default() -> Roots {
        Roots::new()
    }
}

/// One root parsed at `at` and its end offset, as C++ `parse_one` does for the
/// JSON and BJData formats the records live in.
fn parse_one(f: Format, p: &[u8], at: usize, o: &LoadOptions) -> Option<(Value, usize)> {
    if matches!(f, Format::Json | Format::Yaml) {
        let mut jo = o.json.clone();
        jo.numeric_arrays = false;
        crate::json::parse_one_at(p, p.len(), at, &jo).ok()
    } else {
        crate::bjdata::parse_at(&p[at..], &o.binary)
            .ok()
            .map(|(v, n)| (v, at + n))
    }
}

/// The value of record `k` when it replaces `path`; `None` when there is none
/// (C++ `api.cpp`'s `replacement`).
pub(crate) fn replacement(
    f: Format,
    p: &[u8],
    roots: &Roots,
    k: u64,
    path: &str,
    o: &LoadOptions,
) -> Option<Value> {
    if k == 0 || k as usize > roots.span.len() {
        return None;
    }

    let at = roots.span[k as usize - 1].0;
    let (rec, _) = parse_one(f, p, at, o)?;
    let info = if rec.is_object() {
        rec.get("_DataInfo_")
    } else {
        None
    };
    let of = info.and_then(|i| i.get("_DataReplaces_"));
    let val = if rec.is_object() {
        rec.get("_DataRecord_")
    } else {
        None
    };
    let of_ok = of.is_some_and(|r| r.is_string() && r.as_str().ok() == Some(path));

    if !of_ok || val.is_none() {
        return None; // not this place's record
    }

    let val = val.unwrap();

    if stub_ref(val).is_ok_and(|s| s.is_some()) {
        return None; // a chain
    }

    Some(val.clone())
}

/// The `j`-th member of an object value, mutably borrowed out of it.
fn object_member(v: &mut Value, j: usize) -> &mut Value {
    let Value::Object(o) = v else {
        unreachable!("walked an object")
    };
    let o: &mut Vec<(Key, Value)> = std::sync::Arc::make_mut(o);
    &mut o[j].1
}

/// The `j`-th item of an array value, mutably borrowed out of it.
fn array_item(v: &mut Value, j: usize) -> &mut Value {
    let Value::Array(a) = v else {
        unreachable!("walked an array")
    };
    let a = std::sync::Arc::make_mut(a);
    &mut a.items[j]
}

/// Calls `lookup(k, path, out)` for each stub inside `v` (whose path is `base`)
/// and puts `out` in its place; `lookup` returns `Ok(false)` when root `k` is
/// no record replacing `path`, which is an error (C++ `api.cpp`'s `walk_stubs`).
fn walk_stubs(
    v: &mut Value,
    base: &str,
    lookup: &mut dyn FnMut(u64, &str, &mut Value) -> Result<bool>,
) -> Result<()> {
    struct Walk<'a> {
        lookup: &'a mut dyn FnMut(u64, &str, &mut Value) -> Result<bool>,
        steps: Vec<(Option<Key>, u64)>,
        base: String,
    }

    impl Walk<'_> {
        fn here(&self) -> String {
            let mut s = self.base.clone();

            for st in &self.steps {
                s = match &st.0 {
                    Some(name) => match std::str::from_utf8(name.as_bytes()) {
                        Ok(ks) => mmap::mmap_member(&s, ks),
                        // a member name that is not UTF-8 has no text path; the
                        // empty path matches no locator, so the stub is not found
                        Err(_) => String::new(),
                    },
                    None => mmap::mmap_item(&s, st.1),
                };
            }

            s
        }

        fn go(&mut self, v: &mut Value) -> Result<()> {
            crate::stack::guard(|| self.go_here(v))
        }

        fn go_here(&mut self, v: &mut Value) -> Result<()> {
            if let Some(k) = stub_ref(v)? {
                let at = self.here();
                let mut r = Value::Null;

                if !(self.lookup)(k, &at, &mut r)? {
                    return Err(Error::bad(format!(
                        "jdata: the _DataReplace_ at {at} names no record replacing it"
                    )));
                }

                *v = r;
                return Ok(());
            }

            // the children to go into, collected first so no borrow of `v` is
            // held while the recursion replaces a stub inside it
            let kids: Vec<(Option<Key>, u64)> = if v.is_object() {
                v.as_object()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, x))| x.is_object() || x.is_array())
                    .map(|(j, (k, _))| (Some(k.clone()), j as u64))
                    .collect()
            } else if v.is_array() {
                v.as_array()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| x.is_object() || x.is_array())
                    .map(|(j, _)| (None, j as u64))
                    .collect()
            } else {
                Vec::new()
            };

            for (name, j) in kids {
                self.steps.push((name.clone(), j));
                let child = match &name {
                    Some(_) => object_member(v, j as usize),
                    None => array_item(v, j as usize),
                };
                self.go(child)?;
                self.steps.pop();
            }

            Ok(())
        }
    }

    let mut w = Walk {
        lookup,
        steps: Vec::new(),
        base: base.to_string(),
    };
    w.go(v)
}

/// The stubs inside `v` (whose path is `path`) replaced by their records'
/// values, read from the file (C++ `api.cpp`'s `resolve_stubs`).
pub fn resolve_stubs(
    f: Format,
    p: &[u8],
    docend: usize,
    roots: &mut Roots,
    o: &LoadOptions,
    v: &mut Value,
    path: &str,
) -> Result<()> {
    walk_stubs(v, path, &mut |k, at, out| {
        roots.scan(f, p, docend, o);
        match replacement(f, p, roots, k, at, o) {
            Some(r) => {
                *out = r;
                Ok(true)
            }
            None => Ok(false),
        }
    })
}

/// The document's end and whether anything (moved values, records) follows it
/// (C++ `api.cpp`'s `data_after`); `None` when nothing does.
pub fn data_after(f: Format, p: &[u8], docbase: usize, t: &MmapTable) -> Option<usize> {
    let json = matches!(f, Format::Json | Format::Yaml);
    let doc = t.find("$")?;

    if doc.start == 0 {
        return None;
    }

    let docend = docbase + (doc.start - 1 + doc.length) as usize;
    let mut at = docend;

    while at < p.len()
        && (if json {
            matches!(p[at], b' ' | b'\n' | b'\r' | b'\t')
        } else {
            p[at] == b'N'
        })
    {
        at += 1;
    }

    if at < p.len() {
        Some(docend)
    } else {
        None
    }
}

/// Members moved by in-place updates put back: stubs (`{"_DataReplace_": "$k"}`)
/// by the record the table locates (its prefix checked) or else the `k`-th root
/// after the document; the bare `"$k"` strings of older files by the value the
/// table locates. Then the stubs deeper in the document (chunks moved by
/// updates) (C++ `api.cpp`'s `resolve_moved`).
pub fn resolve_moved(
    f: Format,
    p: &[u8],
    docbase: usize,
    t: &MmapTable,
    o: &LoadOptions,
    doc: &mut Value,
) -> Result<()> {
    if !doc.is_object() {
        return Ok(());
    }

    let docend = data_after(f, p, docbase, t);
    let json = matches!(f, Format::Json | Format::Yaml);
    let mut roots = Roots::new();
    let names: Vec<Key> = doc.as_object()?.iter().map(|(k, _)| k.clone()).collect();

    for (k, name) in names.iter().enumerate() {
        let v = object_member(doc, k).clone();
        // the locator path is text: a member name that is not UTF-8 has no text
        // path (no locator was written for it), so the empty path matches none
        let path = match std::str::from_utf8(name.as_bytes()) {
            Ok(ks) => mmap::mmap_member("$", ks),
            Err(_) => String::new(),
        };

        if let Some(ref_) = stub_ref(&v)? {
            // the record the table locates, when its bytes are the record's own
            let e = t.find(&path).filter(|e| e.start > 0);
            let mut replaced = false;

            if let Some(e) = e {
                let pre = record_prefix(&path, json);
                let at = docbase + (e.start - 1) as usize;

                if at >= pre.len() && &p[at - pre.len()..at] == pre.as_slice() {
                    if let Some(moved) = crate::api::read_located(p, docbase, e, o) {
                        *object_member(doc, k) = moved;
                        replaced = true;
                    }
                }
            }

            if replaced {
                continue;
            }

            // else the k-th root after the document
            if let Some(de) = docend {
                roots.scan(f, p, de, o);
            }

            match replacement(f, p, &roots, ref_, &path, o) {
                Some(moved) => *object_member(doc, k) = moved,
                None => {
                    return Err(Error::bad(format!(
                        "jdata: the _DataReplace_ at {path} names no record replacing it"
                    )))
                }
            }

            continue;
        }

        // the bare "$k" strings of older files
        let s = v.as_str().unwrap_or("");

        if s.len() < 2 || !s.starts_with('$') || s[1..].chars().any(|c| !c.is_ascii_digit()) {
            continue;
        }

        if let Some(e) = t.find(&path) {
            if let Some(moved) = crate::api::read_located(p, docbase, e, o) {
                *object_member(doc, k) = moved;
            }
        }
    }

    if let Some(de) = docend {
        resolve_stubs(f, p, de, &mut roots, o, doc, "$")?;
    }

    Ok(())
}

/// The roots of a file as the parsers return several (a list): when the first
/// is a JSON-Mmap table and JData replacement records follow the document, the
/// `_DataReplace_` stubs in the document are replaced by the values of the
/// records they name (each checked to name the stub's path back; an error
/// otherwise) and the records dropped. For bindings that parse whole files
/// themselves; `jdai::load` does this on its own (C++ `jdai::jdata_replace`).
///
/// # Errors
///
/// [`Error::Malformed`](crate::error::Error) when a stub names no record
/// replacing it, or a record's value is a stub of its own (a chain).
pub fn jdata_replace(roots: &mut Value) -> Result<bool> {
    let Some(items) = roots.as_array().ok() else {
        return Ok(false);
    };

    if items.len() < 3 || !mmap_table_value(&items[0]) {
        return Ok(false);
    }

    let any = (2..items.len()).any(|k| replacement_record(&items[k]).is_some());

    if !any {
        return Ok(false);
    }

    // the document is the root after the table; "$k" is root 1 + k
    let recs: Vec<Value> = items.to_vec();
    let doc = array_item(roots, 1);
    walk_stubs(doc, "$", &mut |k, at, out| {
        if k == 0 || 1 + k as usize >= recs.len() {
            return Ok(false);
        }

        let rec = &recs[1 + k as usize];

        if replacement_record(rec) != Some(at) {
            return Ok(false);
        }

        let val = rec.get("_DataRecord_").cloned().unwrap_or(Value::Null);

        if stub_ref(&val).is_ok_and(|s| s.is_some()) {
            return Ok(false); // a chain
        }

        *out = val;
        Ok(true)
    })?;

    // the records are not documents
    let items = roots.as_array().unwrap();
    let kept: Vec<Value> = items
        .iter()
        .enumerate()
        .filter(|(k, r)| *k < 2 || replacement_record(r).is_none())
        .map(|(_, r)| r.clone())
        .collect();
    *roots = Value::list(kept);

    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;

    fn table_root() -> Value {
        Value::list(vec![Value::list(vec![
            Value::string("MmapVersion"),
            Value::string("0.5"),
        ])])
    }

    fn rec(of: &str, val: Value) -> Value {
        Value::map(vec![
            (
                "_DataInfo_".to_string(),
                Value::map(vec![("_DataReplaces_".to_string(), Value::string(of))]),
            ),
            ("_DataRecord_".to_string(), val),
        ])
    }

    fn stub(k: &str) -> Value {
        Value::map(vec![("_DataReplace_".to_string(), Value::string(k))])
    }

    fn doc_with(stubs: Vec<(&str, Value)>) -> Value {
        Value::map(stubs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    #[test]
    fn the_record_and_stub_bytes() {
        // the JSON forms, as C++ writes them
        assert_eq!(
            record_prefix("$.a", true),
            br#"{"_DataInfo_":{"_DataReplaces_":"$.a"},"_DataRecord_":"#
        );
        assert_eq!(
            record_prefix("$['q\"uote']", true),
            br#"{"_DataInfo_":{"_DataReplaces_":"$['q\"uote']"},"_DataRecord_":"#
        );
        assert_eq!(stub_bytes(1, true), br#"{"_DataReplace_":"$1"}"#);
        assert_eq!(stub_bytes(12, true), br#"{"_DataReplace_":"$12"}"#);

        // the BJData forms: the header ends at the record's value
        let pre = record_prefix("$.a", false);
        assert_eq!(&pre[..1], b"{");
        assert!(pre.ends_with(b"_DataRecord_"));
        assert!(pre.windows(14).any(|w| w == b"_DataReplaces_"));
        // the path as an SL string: marker, 8 little-endian length bytes, the path
        let at = pre.windows(2).position(|w| w == b"SL").unwrap();
        assert_eq!(pre[at + 2..at + 10], [3u8, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&pre[at + 10..at + 13], b"$.a");

        let st = stub_bytes(3, false);
        assert_eq!(st, b"{U\x0d_DataReplace_SU\x02$3}");
    }

    #[test]
    fn a_stub_is_a_single_member_object() {
        assert_eq!(stub_ref(&stub("$7")).unwrap(), Some(7));
        assert_eq!(stub_ref(&stub("$0")).unwrap(), Some(0));
        assert_eq!(stub_ref(&Value::integer(1, DType::Int64)).unwrap(), None);
        // one member only counts: a second member makes it no stub at all
        let two = Value::map(vec![
            ("_DataReplace_".to_string(), Value::string("$1")),
            ("x".to_string(), Value::integer(2, DType::Int64)),
        ]);
        assert_eq!(stub_ref(&two).unwrap(), None);
        assert!(stub_ref(&stub("1")).is_err());
        assert!(stub_ref(&stub("$x")).is_err());
        assert!(stub_ref(&stub("$")).is_err());
    }

    #[test]
    fn a_record_names_the_place_it_replaces() {
        let r = rec("$.a", Value::integer(5, DType::Int64));
        assert_eq!(replacement_record(&r), Some("$.a"));
        assert_eq!(replacement_record(&Value::integer(1, DType::Int64)), None);
        // two members only: _DataInfo_ and _DataRecord_
        let three = Value::map(vec![
            ("_DataInfo_".to_string(), Value::object()),
            ("_DataRecord_".to_string(), Value::Null),
            ("x".to_string(), Value::Null),
        ]);
        assert_eq!(replacement_record(&three), None);
    }

    #[test]
    fn jdata_replace_puts_the_records_back() {
        // [table, document, record, record]: the stubs replaced by the records,
        // the records dropped (C++ test_more.cpp's replacement_roots)
        let doc = doc_with(vec![
            ("a", stub("$1")),
            (
                "b",
                Value::list(vec![Value::integer(1, DType::Int64), stub("$2")]),
            ),
        ]);
        let rec1 = rec("$.a", Value::integer(5, DType::Int64));
        let rec2 = rec("$.b[1]", Value::string("two"));
        let mut roots = Value::list(vec![table_root(), doc.clone(), rec1.clone(), rec2.clone()]);

        assert!(jdata_replace(&mut roots).unwrap());
        let items = roots.as_array().unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[1].get("a").unwrap().as_i64().unwrap(), 5);
        assert_eq!(
            items[1].get("b").unwrap().as_array().unwrap()[1]
                .as_str()
                .unwrap(),
            "two"
        );

        // nothing to do: no table, too few roots, no records
        let mut plain = Value::list(vec![
            Value::integer(1, DType::Int64),
            Value::integer(2, DType::Int64),
        ]);
        assert!(!jdata_replace(&mut plain).unwrap());
        let mut two = Value::list(vec![table_root(), doc.clone()]);
        assert!(!jdata_replace(&mut two).unwrap());
        let mut norec = Value::list(vec![
            table_root(),
            doc.clone(),
            Value::map(vec![("x".to_string(), Value::integer(1, DType::Int64))]),
        ]);
        assert!(!jdata_replace(&mut norec).unwrap());
        let mut notarray = Value::integer(1, DType::Int64);
        assert!(!jdata_replace(&mut notarray).unwrap());
    }

    #[test]
    fn jdata_replace_rejects_what_is_not_a_record() {
        let doc = || doc_with(vec![("a", stub("$1"))]);
        let rec1 = rec("$.a", Value::integer(5, DType::Int64));
        let rec2 = rec("$.b[1]", Value::string("two"));

        // a record naming another place
        let mut wrong = Value::list(vec![
            table_root(),
            doc(),
            rec("$.z", Value::integer(1, DType::Int64)),
            rec2.clone(),
        ]);
        assert!(jdata_replace(&mut wrong).is_err());

        // a chain: a record whose value is a stub
        let mut chain = Value::list(vec![
            table_root(),
            doc(),
            rec("$.a", stub("$2")),
            rec2.clone(),
        ]);
        assert!(jdata_replace(&mut chain).is_err());

        // a stub of another form
        let mut badroots = Value::list(vec![
            table_root(),
            doc_with(vec![("a", stub("1"))]),
            rec1.clone(),
            rec2.clone(),
        ]);
        assert!(jdata_replace(&mut badroots).is_err());

        // a stub past the records
        let mut pastroots = Value::list(vec![
            table_root(),
            doc_with(vec![("a", stub("$9"))]),
            rec1,
            rec2,
        ]);
        assert!(jdata_replace(&mut pastroots).is_err());
    }
}
