// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The corpus rewrite test: every `.bjd` fixture in `tests/reference/bjdata`
//! was written by a BJData writer, so reading it and writing it back with the
//! options it was made with must give the same bytes, and the same value. This
//! is the port of the C++ `corpus_parses_and_rewrites` test.

use jdai::bjdata::{self, ReadOptions};
use jdai::bjwrite::{self, SoA, WriteOptions};
use std::fs;
use std::path::PathBuf;

fn corpus_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/bjdata")
}

fn read_file(path: &std::path::Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|e| panic!("reading {}: {}", path.display(), e))
}

fn hex(b: &[u8]) -> String {
    b.iter()
        .map(|x| format!("{x:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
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

    let mut files: Vec<_> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("reading {}: {}", dir.display(), e))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x == "bjd").unwrap_or(false))
        .collect();
    files.sort();

    let mut total = 0;
    let mut exact = 0;

    for path in &files {
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let bytes = read_file(path);

        let v = match bjdata::parse(&bytes, &ReadOptions::default()) {
            Ok(v) => v,
            Err(e) => panic!("{name}: {e}"),
        };

        total += 1;

        // the same bytes back when lists are not collapsed, with the options
        // cases.m wrote these with
        let (soa, threshold) = if name == "soa_row" {
            (SoA::Row, 0.5)
        } else if name == "soa_offset" {
            (SoA::Column, 0.0)
        } else {
            (SoA::Column, 0.5)
        };
        let w = WriteOptions {
            typed_list_min: 0,
            soa,
            soa_threshold: threshold,
            ..Default::default()
        };

        let again = bjwrite::dump(&v, &w).unwrap_or_else(|e| panic!("{name}: {e}"));

        if again == bytes {
            exact += 1;
        } else {
            panic!(
                "{name}.bjd rewrites to different bytes ({} vs {})\n  want {}\n  got  {}",
                bytes.len(),
                again.len(),
                hex(&bytes),
                hex(&again)
            );
        }

        // and the same value back in any case
        let back = bjdata::parse(&again, &ReadOptions::default()).expect("the rewrite parses");
        assert_eq!(back, v, "{name}.bjd does not read back to the same value");
    }

    assert!(total >= 25, "only {total} corpus files found");
    assert_eq!(
        exact, total,
        "{exact} of {total} corpus files rewrite byte for byte"
    );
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
        let w = WriteOptions {
            typed_list_min: 0,
            ..Default::default()
        };
        let again = bjwrite::dump(&v, &w).unwrap();
        let back = bjdata::parse(&again, &ReadOptions::default()).unwrap();
        assert_eq!(back, v, "{} does not round-trip", p.display());
    }
}
