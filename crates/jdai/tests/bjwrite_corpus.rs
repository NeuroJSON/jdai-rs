// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The corpus rewrite test: the `led-bjdata` fixtures in `tests/reference/bjdata`
//! were written by MATLAB's `savebj` (`.bjd`) and by led's BJData.Pascal
//! (`bjd2json`, `.led.bjd`). Reading each and writing it back with the options
//! `cases.m` made it with must give the same bytes for the `savebj` files, and
//! the same value for every file. This is the port of the C++
//! `corpus_parses_and_rewrites` and `corpus_values` tests (tests/test_bjdata.cpp).

use jdai::bjdata::{self, ReadOptions};
use jdai::bjwrite::{self, SoA, WriteOptions};
use std::fs;
use std::path::{Path, PathBuf};

/// The corpus names the C++ test walks (tests/test_bjdata.cpp `kCorpus`).
const KCORPUS: [&str; 25] = [
    "int",
    "uint64",
    "row",
    "col",
    "matrix",
    "nd",
    "floats",
    "single",
    "special",
    "logical",
    "complex",
    "text",
    "charmat",
    "cell",
    "struct",
    "soa_col",
    "soa_row",
    "soa_dict",
    "soa_fixed",
    "soa_offset",
    "soa_nested",
    "soa_nd",
    "map",
    "compressed",
    "empty",
];

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/bjdata")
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

/// The write options `cases.m` made a corpus value with: lists are not
/// collapsed, and the two SoA-layout cases get their layout.
fn write_options(name: &str) -> WriteOptions {
    let mut w = WriteOptions {
        typed_list_min: 0,
        ..Default::default()
    };

    if name == "soa_row" {
        w.soa = SoA::Row;
    } else if name == "soa_offset" {
        w.soa_threshold = 0.0;
    }

    w
}

#[test]
fn the_corpus_rewrites_byte_for_byte() {
    let dir = corpus_dir();

    if !dir.is_dir() {
        eprintln!(
            "{} missing; skipping the C++ led-bjdata corpus cross-validation \
             (copy tests/reference/led-bjdata from a jdai build)",
            dir.display()
        );
        return;
    }

    let mut exact = 0;
    let mut total = 0;

    for name in KCORPUS {
        for kind in [".bjd", ".led.bjd"] {
            let path = dir.join(format!("{name}{kind}"));

            if !path.is_file() {
                continue;
            }

            let bytes = read_file(&path);
            let v = bjdata::parse(&bytes, &ReadOptions::default())
                .unwrap_or_else(|e| panic!("{name}{kind}: {e}"));

            total += 1;
            let again = bjwrite::dump(&v, &write_options(name))
                .unwrap_or_else(|e| panic!("{name}{kind}: {e}"));

            if again == bytes {
                exact += 1;
            } else if kind == ".bjd" {
                // a file savebj wrote must come back byte for byte; a .led.bjd
                // is led's own encoding and need not match ours
                panic!(
                    "{name}{kind} rewrites to different bytes ({} vs {})\n  want {}\n  got  {}",
                    bytes.len(),
                    again.len(),
                    hex(&bytes),
                    hex(&again)
                );
            }

            // and the same value back in any case
            let back = bjdata::parse(&again, &ReadOptions::default()).expect("the rewrite parses");
            assert_eq!(back, v, "{name}{kind} does not read back to the same value");
        }
    }

    assert!(total >= 25, "only {total} corpus files found");
    eprintln!("{exact} of {total} corpus files rewrite byte for byte");
}

#[test]
fn the_corpus_values_are_what_they_say() {
    // spot checks of what a few files hold (each file is the bare value)
    let dir = corpus_dir();

    if !dir.is_dir() {
        eprintln!(
            "{} missing; skipping the C++ led-bjdata corpus cross-validation \
             (copy tests/reference/led-bjdata from a jdai build)",
            dir.display()
        );
        return;
    }

    let nd = bjdata::parse(&read_file(&dir.join("nd.bjd")), &ReadOptions::default()).unwrap();
    assert!(nd.is_object());
    assert_eq!(
        nd.get("_ArrayType_").unwrap().as_str().unwrap(),
        "int16",
        "nd.bjd is an int16 array"
    );

    let row = bjdata::parse(&read_file(&dir.join("row.bjd")), &ReadOptions::default()).unwrap();
    assert!(row.is_ndarray());
    assert_eq!(row.as_ndarray().unwrap().dims, vec![3]);

    let u64 = bjdata::parse(&read_file(&dir.join("uint64.bjd")), &ReadOptions::default()).unwrap();
    assert!(u64.is_number());
    assert_eq!(u64.as_u64().unwrap(), u64::MAX);

    // a value and its rewrite hold the same value for every fixture
    for path in fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()) {
        let p = path.path();
        if p.extension().map(|x| x != "bjd").unwrap_or(true) {
            continue;
        }

        let bytes = read_file(&p);
        let v = bjdata::parse(&bytes, &ReadOptions::default())
            .unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        let again = bjwrite::dump(
            &v,
            &WriteOptions {
                typed_list_min: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let back = bjdata::parse(&again, &ReadOptions::default()).unwrap();
        assert_eq!(back, v, "{} does not round-trip", p.display());
    }
}
