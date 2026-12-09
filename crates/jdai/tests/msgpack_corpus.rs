// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The MessagePack corpus test: every `NAME.msgpack` fixture in
//! `tests/reference/python-msgpack/msgpack` was packed by Python's msgpack
//! 1.0.3, so reading it and writing it back must give the same bytes, and the
//! paired `NAME.json` (holding `{"v": the value}`) must hold the same value.
//! This is the port of the C++ `msgpack_reference` and `msgpack_pairs` tests.

use jdai::bjdata::ReadOptions;
use jdai::json::{self, JsonReadOptions, JsonWriteOptions};
use jdai::msgpack;
use jdai::value::Value;
use std::fs;
use std::path::{Path, PathBuf};

fn jread() -> JsonReadOptions {
    JsonReadOptions::default()
}

fn jwrite() -> JsonWriteOptions {
    JsonWriteOptions::default()
}

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/python-msgpack/msgpack")
}

fn read_file(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|e| panic!("reading {}: {}", path.display(), e))
}

fn hex(b: &[u8]) -> String {
    b.iter()
        .map(|x| format!("{x:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Equality of meaning, as the C++ test's `loose`: numbers and booleans by
/// value whatever their type (NaN equals NaN), a typed array as the list of
/// its elements, objects member by member in order.
fn loose(a: &Value, b: &Value) -> bool {
    if (a.is_number() || a.is_bool()) && (b.is_number() || b.is_bool()) {
        if a.is_bool() != b.is_bool() {
            return false;
        }

        let x = a.as_double().unwrap_or(f64::NAN);
        let y = b.as_double().unwrap_or(f64::NAN);
        return x == y || (x.is_nan() && y.is_nan());
    }

    if a.is_ndarray() || b.is_ndarray() {
        let (nd, other) = if a.is_ndarray() { (a, b) } else { (b, a) };

        if other.is_ndarray() {
            return a == b;
        }

        let nd = nd.as_ndarray().unwrap();

        if !other.is_array() || nd.dims.len() != 1 || other.size() != nd.numel() {
            return false;
        }

        for k in 0..nd.numel() {
            let item = other.index(k).unwrap();

            if !item.is_number() || item.as_double().unwrap() != nd.get(k) {
                return false;
            }
        }

        return true;
    }

    if a.kind() != b.kind() {
        return false;
    }

    if a.is_array() {
        if a.size() != b.size() {
            return false;
        }

        for k in 0..a.size() {
            if !loose(a.index(k).unwrap(), b.index(k).unwrap()) {
                return false;
            }
        }

        return true;
    }

    if a.is_object() {
        if a.size() != b.size() {
            return false;
        }

        let am = a.as_object().unwrap();
        let bm = b.as_object().unwrap();

        for k in 0..am.len() {
            if am[k].0 != bm[k].0 || !loose(&am[k].1, &bm[k].1) {
                return false;
            }
        }

        return true;
    }

    a == b
}

const NAMES: [&str; 11] = [
    "ints", "floats", "float32", "strings", "bools", "map", "nested", "mixed", "bigarray",
    "bigmap", "bin",
];

#[test]
fn the_corpus_rewrites_byte_for_byte() {
    // msgpack's own packing of each value comes back byte for byte
    let dir = corpus_dir();

    for name in NAMES {
        let bytes = read_file(&dir.join(format!("{name}.msgpack")));
        let v = msgpack::parse(&bytes, &ReadOptions::default())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let again = msgpack::dump(&v, false, false).unwrap_or_else(|e| panic!("{name}: {e}"));

        if again != bytes {
            panic!(
                "{name}.msgpack rewrites to different bytes ({} vs {})\n  want {}\n  got  {}",
                bytes.len(),
                again.len(),
                hex(&bytes),
                hex(&again)
            );
        }
    }
}

#[test]
fn the_corpus_values_are_what_they_say() {
    // spot checks of what a few files hold
    let dir = corpus_dir();

    let ints = msgpack::parse(
        &read_file(&dir.join("ints.msgpack")),
        &ReadOptions::default(),
    )
    .expect("ints.msgpack");
    assert_eq!(ints.size(), 19);
    assert_eq!(ints.index(9).unwrap().as_u64().unwrap(), 4294967296);
    assert_eq!(ints.index(18).unwrap().as_i64().unwrap(), -2147483649);
    assert!(ints.index(0).unwrap().is_unsigned());
    assert!(ints.index(11).unwrap().is_integer() && ints.index(11).unwrap().dtype().is_signed());

    let bin = msgpack::parse(
        &read_file(&dir.join("bin.msgpack")),
        &ReadOptions::default(),
    )
    .expect("bin.msgpack");
    assert!(bin.is_ndarray());
    assert_eq!(bin.as_ndarray().unwrap().dtype, jdai::DType::Byte);
    assert_eq!(bin.as_ndarray().unwrap().numel(), 4);
    assert_eq!(bin.as_ndarray().unwrap().bytes()[3], 0xFF);
}

#[test]
fn the_json_pairs_hold_the_same_values() {
    // the reference pairs: NAME.json holds {"v": the value of NAME.msgpack}
    let dir = corpus_dir();

    for name in NAMES {
        let mp = read_file(&dir.join(format!("{name}.msgpack")));
        let want =
            msgpack::parse(&mp, &ReadOptions::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let js = json::parse_bytes(&read_file(&dir.join(format!("{name}.json"))), &jread())
            .unwrap_or_else(|e| panic!("{name}.json: {e}"));
        let v = js
            .get("v")
            .unwrap_or_else(|| panic!("{name}.json has no v"));

        assert!(
            loose(v, &want),
            "{name}: the JSON and MessagePack values differ"
        );

        // and through our writers
        let back = json::parse_bytes(
            &json::dump(&want, &jwrite())
                .expect("dump_json")
                .into_bytes(),
            &jread(),
        )
        .expect("the JSON rewrite parses");
        assert!(loose(&back, &want), "{name}: the JSON rewrite differs");
    }
}

#[test]
fn every_mima_file_parses() {
    // the mima corpus: whatever their contents, they read as MessagePack
    let dir = corpus_dir();
    let mut total = 0;

    for path in fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()) {
        let p = path.path();

        if p.extension().map(|x| x != "msgpack").unwrap_or(true) {
            continue;
        }

        let bytes = read_file(&p);
        let v = msgpack::parse(&bytes, &ReadOptions::default())
            .unwrap_or_else(|e| panic!("{}: {e}", p.display()));

        // and the value reads back to the same bytes
        let again = msgpack::dump(&v, false, false).unwrap();
        let back = msgpack::parse(&again, &ReadOptions::default()).unwrap();
        assert!(loose(&back, &v), "{} does not round-trip", p.display());

        total += 1;
    }

    assert!(total >= 21, "only {total} corpus files found");
}
