// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The save cross-validation: the bytes jdai-rs saves must be the bytes the
//! C++ jdai writes. The goldens in `tests/reference/save` are written by
//! `tests/xval/save_probe.cpp` against the reference library; the document is
//! the probe's `sample()` — a plain member, one with a dot in its name (the
//! one member "a.b"), a number, and a 1000-element array whose JSON form is
//! an annotated object with a payload worth a locator of its own.

use jdai::api::{save, save_bytes, Format, LoadOptions, MmapMode, SaveOptions};
use jdai::dtype::DType;
use jdai::json::{JsonWriteOptions, NonFinite};
use jdai::value::{Key, NdArray, Order, Value};
use std::path::Path;

/// The golden bytes the probe wrote.
fn golden(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("reference")
        .join("save")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("the golden {}: {e}", path.display()))
}

/// The probe's `sample()`: the same document, member for member.
fn sample() -> Value {
    let mut a = NdArray::make(DType::Double, &[1000], Order::RowMajor, false).unwrap();

    for (k, chunk) in a.bytes_mut().chunks_mut(8).enumerate() {
        chunk.copy_from_slice(&((k % 251) as f64).to_le_bytes());
    }

    Value::map(vec![
        ("name".to_string(), Value::string("scan")),
        ("a.b".to_string(), Value::string("dotted")),
        ("count".to_string(), Value::integer(7, DType::Int64)),
        ("img".to_string(), Value::nd(a)),
    ])
}

#[test]
fn the_saves_are_the_bytes_the_cpp_writes() {
    let v = sample();

    // save_bytes with a table on request: JSON and BJData
    let got = save_bytes(
        &v,
        &SaveOptions {
            format: Format::Json,
            mmap: MmapMode::On,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("json_on"));

    let got = save_bytes(
        &v,
        &SaveOptions {
            format: Format::Bjdata,
            mmap: MmapMode::On,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("bjdata_on"));

    // save_bytes without a table
    let got = save_bytes(
        &v,
        &SaveOptions {
            format: Format::Json,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("json_plain"));

    let got = save_bytes(
        &v,
        &SaveOptions {
            format: Format::Bjdata,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("bjdata_plain"));

    // save to a file: the default writes the table for the mmap extensions
    // (.pmat BJData, .jmat JSON) and not for a plain name
    let dir = std::env::temp_dir().join(format!("jdai-save-xval-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    for (name, gold) in [
        ("x.pmat", "file_pmat"),
        ("x.jmat", "file_jmat"),
        ("x.json", "file_plain"),
    ] {
        let p = dir.join(name);
        save(p.to_str().unwrap(), &v, &SaveOptions::default()).unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), golden(gold), "{name}");
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

/// The probe's `numbers()`: the same battery — the awkward doubles and
/// floats in arrays of their element type, and the integer scalars.
fn numbers() -> Value {
    let ds: [f64; 25] = [
        0.0,
        -0.0,
        1.0,
        -1.5,
        7.0,
        0.1,
        1e-4,
        1e-5,
        1.23456789012345e-7,
        1e15,
        1e16,
        1e30,
        -1e30,
        9007199254740991.0,
        9007199254740992.0,
        1234567890123456789.0,
        0.30000000000000004,
        5e-324,
        1.7976931348623157e308,
        -4.67441e-123,
        1.0 / 3.0,
        2.0 / 3.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];

    // The f32 entries keep the exact digits of the C++ battery, including the
    // shortest round-trip spellings of FLT_MAX and the smallest denormal.
    #[allow(clippy::excessive_precision)]
    let fs: [f32; 11] = [
        1.5,
        0.1,
        1e-5,
        1e-7,
        3.4028235e38,
        1.1754944e-38,
        1.4012985e-45,
        -0.0,
        16777216.0,
        0.3,
        1.0 / 3.0,
    ];

    let mut d = NdArray::make(DType::Double, &[ds.len() as u64], Order::RowMajor, false).unwrap();

    for (k, chunk) in d.bytes_mut().chunks_mut(8).enumerate() {
        chunk.copy_from_slice(&ds[k].to_le_bytes());
    }

    let mut s = NdArray::make(DType::Single, &[fs.len() as u64], Order::RowMajor, false).unwrap();

    for (k, chunk) in s.bytes_mut().chunks_mut(4).enumerate() {
        chunk.copy_from_slice(&fs[k].to_le_bytes());
    }

    Value::map(vec![
        ("i8".to_string(), Value::integer(-128, DType::Int8)),
        ("i16".to_string(), Value::integer(-32768, DType::Int16)),
        ("i32".to_string(), Value::integer(-2147483648, DType::Int32)),
        ("i64".to_string(), Value::integer(i64::MIN, DType::Int64)),
        ("u8".to_string(), Value::uinteger(255, DType::UInt8)),
        ("u16".to_string(), Value::uinteger(65535, DType::UInt16)),
        (
            "u32".to_string(),
            Value::uinteger(4294967295, DType::UInt32),
        ),
        ("u64".to_string(), Value::uinteger(u64::MAX, DType::UInt64)),
        ("d".to_string(), Value::nd(d)),
        ("s".to_string(), Value::nd(s)),
    ])
}

#[test]
fn the_number_formats_match_the_cpp() {
    let n = numbers();

    // JSON text: the %.Pg layout of the shortest round trip, NaN and Inf as
    // the nonfinite mode says (the default keeps them out)
    let got = save_bytes(
        &n,
        &SaveOptions {
            format: Format::Json,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("numbers_json"));

    // BJData: the numbers' bits
    let got = save_bytes(
        &n,
        &SaveOptions {
            format: Format::Bjdata,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("numbers_bj"));

    // JSON with the literal non-finite forms
    let got = save_bytes(
        &n,
        &SaveOptions {
            format: Format::Json,
            json: JsonWriteOptions {
                nonfinite: NonFinite::Literal,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("numbers_json_literal"));
}

#[test]
fn the_cpp_files_read_back() {
    // the file goldens are written by the C++ save: they load whole, and a
    // keyed read lands on the members through their tables
    for (name, format) in [("file_pmat", Format::Bjdata), ("file_jmat", Format::Json)] {
        let bytes = golden(name);

        let lo = LoadOptions {
            format,
            ..Default::default()
        };
        let back = jdai::api::load_bytes(&bytes, &lo).unwrap();
        assert_eq!(back.get("name").unwrap().as_str().unwrap(), "scan");
        assert_eq!(back.get("a.b").unwrap().as_str().unwrap(), "dotted");
        assert_eq!(back.get("count").unwrap().as_i64().unwrap(), 7);
        assert!(back.get("img").unwrap().is_ndarray());

        let lo = LoadOptions {
            format,
            keys: vec![
                "count".to_string(),
                "a.b".to_string(),
                "missing".to_string(),
            ],
            ..Default::default()
        };
        let got = jdai::api::load_bytes(&bytes, &lo).unwrap();
        assert_eq!(got.as_object().unwrap().len(), 2);
        assert_eq!(got.get("count").unwrap().as_i64().unwrap(), 7);
        assert_eq!(got.get("a.b").unwrap().as_str().unwrap(), "dotted");

        // the array through the table: its bytes alone, decoded
        let lo = LoadOptions {
            format,
            keys: vec!["$.img".to_string()],
            ..Default::default()
        };
        let got = jdai::api::load_bytes(&bytes, &lo).unwrap();
        let img = got.get("$.img").unwrap();
        assert!(img.is_ndarray(), "the array is located");
        assert_eq!(img.as_ndarray().unwrap().numel(), 1000);
    }
}

#[test]
fn the_updates_match_the_bytes_the_cpp_writes() {
    // the update sequence of C++ test_mmap.cpp's update_in_place, run by the
    // probe over the same starting file: every step's bytes must be the bytes
    // the C++ update writes — a value that fits stays where it was, one that
    // does not moves after the document behind a _DataReplace_ stub, and a
    // member the table does not list (or a place too small for the stub)
    // rewrites the file
    for (start, suffix) in [("file_pmat", "_bj"), ("file_jmat", "_json")] {
        let mut bytes = golden(start);

        // fits: written where the old value was
        bytes = jdai::api::update_bytes(
            &bytes,
            "name",
            &Value::string("ok"),
            &SaveOptions::default(),
        )
        .unwrap();
        assert_eq!(bytes, golden(&format!("upd_fits{suffix}")), "{suffix} fits");

        // too long: appended as a replacement record, the place holds a stub
        bytes = jdai::api::update_bytes(
            &bytes,
            "name",
            &Value::string("x".repeat(300)),
            &SaveOptions::default(),
        )
        .unwrap();
        assert_eq!(
            bytes,
            golden(&format!("upd_moved{suffix}")),
            "{suffix} moved"
        );

        // moved again: it fits where it went
        bytes = jdai::api::update_bytes(
            &bytes,
            "name",
            &Value::string("short"),
            &SaveOptions::default(),
        )
        .unwrap();
        assert_eq!(
            bytes,
            golden(&format!("upd_moved_again{suffix}")),
            "{suffix} moved again"
        );

        // a member the table does not list: the file is written again, with it
        bytes = jdai::api::update_bytes(
            &bytes,
            "added",
            &Value::integer(5, DType::Int64),
            &SaveOptions::default(),
        )
        .unwrap();
        assert_eq!(
            bytes,
            golden(&format!("upd_added{suffix}")),
            "{suffix} added"
        );

        // too small for a reference: written again too
        bytes = jdai::api::update_bytes(
            &bytes,
            "count",
            &Value::string("y".repeat(100)),
            &SaveOptions::default(),
        )
        .unwrap();
        assert_eq!(
            bytes,
            golden(&format!("upd_too_small{suffix}")),
            "{suffix} too small"
        );

        // and what the C++ wrote reads back, moved values and all
        let format = if suffix == "_bj" {
            Format::Bjdata
        } else {
            Format::Json
        };
        let lo = LoadOptions {
            format,
            ..Default::default()
        };
        let back = jdai::api::load_bytes(&bytes, &lo).unwrap();
        assert_eq!(back.get("name").unwrap().as_str().unwrap(), "short");
        assert_eq!(back.get("a.b").unwrap().as_str().unwrap(), "dotted");
        assert_eq!(
            back.get("count").unwrap().as_str().unwrap(),
            "y".repeat(100)
        );
        assert_eq!(back.get("added").unwrap().as_i64().unwrap(), 5);
        assert!(back.get("img").unwrap().is_ndarray());
    }
}

#[test]
fn the_tiles_match_the_bytes_the_cpp_writes() {
    // the chunked_arrays flow of C++ test_more.cpp (minus its repack and
    // moved_fraction parts): the file the probe saved, the region read, and
    // the tile writes — a constant tile that fits its slot, a noise tile that
    // does not and moves after the document behind a _DataReplace_ stub, and
    // the rewrite in that record. Every step must be the bytes the C++ wrote.
    let dir = std::env::temp_dir().join(format!("jdai-tiles-xval-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("t.pmat");
    let p = p.to_str().unwrap();

    std::fs::write(p, golden("tiles_bj")).unwrap();

    let mut ca = jdai::chunks::ChunkedArray::default();
    assert!(ca.open(p, "vol", &LoadOptions::default()).unwrap());
    assert_eq!(ca.size(), &[32, 32, 16]);
    assert!(ca.indexed());
    let eo = ca.layout();
    assert_eq!(eo.compression, "zlib");
    assert_eq!(eo.chunks, vec![16, 16, 8]);
    assert!(eo.chunk_index);

    let (blo, bhi) = ca.tile_box(&[3, 20, 9], &[5, 21, 10]);
    assert_eq!(blo, vec![0, 16, 8]);
    assert_eq!(bhi, vec![16, 32, 16]);

    // the region read is the whole read's tile
    let boxv = ca.read(&blo, &bhi).unwrap();
    assert!(boxv.is_ndarray());
    let boxv = boxv.as_ndarray().unwrap();
    assert_eq!(boxv.dims, vec![16, 16, 8]);
    let whole = jdai::api::load_bytes(&golden("tiles_bj"), &LoadOptions::default()).unwrap();
    let vol = whole.get("vol").unwrap().as_ndarray().unwrap();

    for i in 0..16u64 {
        for j in 0..16u64 {
            for k in 0..8u64 {
                let at = (((i * 32 + j + 16) * 16 + k + 8) * 4) as usize;
                let bt = (((i * 16 + j) * 8 + k) * 4) as usize;
                assert_eq!(
                    &boxv.bytes()[bt..bt + 4],
                    &vol.bytes()[at..at + 4],
                    "the region matches the whole"
                );
            }
        }
    }

    // a tile of one value: it fits its slot, the file the same size
    let mut nb = boxv.to_order(Order::RowMajor);

    for chunk in nb.bytes_mut().chunks_exact_mut(4) {
        chunk.copy_from_slice(&2.5f32.to_le_bytes());
    }

    let mut ec = eo.clone();
    ec.chunk_constants = true;
    let (ok, written) = ca.write_tiles(&blo, &nb, &ec).unwrap();
    assert!(ok && written == 1);
    assert_eq!(std::fs::read(p).unwrap(), golden("tiles_const_bj"));

    let mut again = jdai::chunks::ChunkedArray::default();
    assert!(again.open(p, "vol", &LoadOptions::default()).unwrap());
    let back = again.read(&blo, &bhi).unwrap();
    assert_eq!(
        back.as_ndarray().unwrap().bytes()[400..404],
        2.5f32.to_le_bytes()
    );
    let all = jdai::api::load(p, &LoadOptions::default()).unwrap();
    let at = 264 * 4; // the volume's element (0, 16, 8)
    assert_eq!(
        all.get("vol").unwrap().as_ndarray().unwrap().bytes()[at..at + 4],
        2.5f32.to_le_bytes()
    );

    // the same values again: nothing to write
    let (ok, written) = again.write_tiles(&blo, &nb, &ec).unwrap();
    assert!(ok && written == 0);

    // noise does not fit the slot of a tile of zeros: the chunk moves after
    // the document as a replacement record, its slot holding a stub
    let mut noise = NdArray::make(DType::Single, &[16, 16, 8], Order::RowMajor, false).unwrap();
    let mut s = 12345u32;

    for chunk in noise.bytes_mut().chunks_exact_mut(4) {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        chunk.copy_from_slice(&((s as f32) * 1e-9f32).to_le_bytes());
    }

    let mut third = jdai::chunks::ChunkedArray::default();
    assert!(third.open(p, "vol", &LoadOptions::default()).unwrap());
    let b2lo = [16, 0, 0];
    let (ok, written) = third.write_tiles(&b2lo, &noise, &eo).unwrap();
    assert!(ok && written == 1);
    assert_eq!(std::fs::read(p).unwrap(), golden("tiles_noise_bj"));

    let all = jdai::api::load(p, &LoadOptions::default()).unwrap();
    let at2 = 8192 * 4; // the volume's element (16, 0, 0)
    assert_eq!(
        all.get("vol").unwrap().as_ndarray().unwrap().bytes()[at2..at2 + 4],
        noise.bytes()[..4]
    );

    // read through the moved chunk
    let mut moved = jdai::chunks::ChunkedArray::default();
    assert!(moved.open(p, "vol", &LoadOptions::default()).unwrap());
    let back = moved.read(&b2lo, &[32, 16, 8]).unwrap();
    assert_eq!(
        back.as_ndarray().unwrap().bytes()[20..24],
        noise.bytes()[20..24]
    );

    // rewritten: in its record, which has room to grow
    let mut noise1 = noise.clone();
    noise1.bytes_mut()[..4].copy_from_slice(&1.0f32.to_le_bytes());
    let (ok, written) = moved.write_tiles(&b2lo, &noise1, &eo).unwrap();
    assert!(ok && written == 1);
    assert_eq!(std::fs::read(p).unwrap(), golden("tiles_record_bj"));
    let all = jdai::api::load(p, &LoadOptions::default()).unwrap();
    assert_eq!(
        all.get("vol").unwrap().as_ndarray().unwrap().bytes()[at2..at2 + 4],
        1.0f32.to_le_bytes()
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_repack_matches_the_bytes_the_cpp_writes() {
    // C++ test_more.cpp's moved_values flow: members that outgrow their places
    // move after the document, and the repack compacts them back — the result
    // must be the bytes the C++ repack wrote
    let dir = std::env::temp_dir().join(format!("jdai-repack-xval-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    for (name, format, suffix) in [
        ("m.pmat", Format::Bjdata, "_bj"),
        ("m.jmat", Format::Json, "_json"),
    ] {
        let p = dir.join(name);
        let p = p.to_str().unwrap();
        let doc = Value::map(vec![
            ("a".to_string(), Value::string("a".repeat(40))),
            ("q\"uote".to_string(), Value::string("b".repeat(40))),
            (
                "b".to_string(),
                Value::list(vec![Value::string("c".repeat(40)), Value::string("x")]),
            ),
            // the probe's `doc["n"] = 3`: a C++ int is an Int32
            ("n".to_string(), Value::integer(3, DType::Int32)),
        ]);
        save(
            p,
            &doc,
            &SaveOptions {
                format,
                ..Default::default()
            },
        )
        .unwrap();

        let big = Value::map(vec![
            ("x".to_string(), Value::string("x".repeat(500))),
            (
                "list".to_string(),
                Value::list(vec![
                    Value::string("l0"),
                    Value::string("l1"),
                    Value::string("l2"),
                ]),
            ),
        ]);
        jdai::api::update(p, "a", &big, &SaveOptions::default()).unwrap();
        jdai::api::update(
            p,
            "q\"uote",
            &Value::string("q".repeat(300)),
            &SaveOptions::default(),
        )
        .unwrap();
        jdai::api::update(
            p,
            "b",
            &Value::list(vec![
                Value::map(vec![("deep".to_string(), Value::string("d".repeat(200)))]),
                Value::string("seven"),
            ]),
            &SaveOptions::default(),
        )
        .unwrap();
        jdai::api::update(
            p,
            "n",
            &Value::integer(4, DType::Int32),
            &SaveOptions::default(),
        )
        .unwrap();
        jdai::api::repack(p, "", 16).unwrap();
        assert_eq!(
            std::fs::read(p).unwrap(),
            golden(&format!("repacked{suffix}")),
            "the repack of {name}"
        );
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn streaming_save_matches_bytes_path_for_top_level_arrays() {
    // save() — whichever path it takes, the streaming one for a plain top-level
    // array or the bytes one — must write the same bytes as save_bytes()
    use jdai::api::{save, save_bytes, SaveOptions};
    use jdai::dtype::DType;
    use jdai::value::{NdArray, Order, Value};

    let mut a = NdArray::make(DType::Int32, &[40, 50], Order::RowMajor, false).unwrap();

    for (k, c) in a.bytes_mut().chunks_exact_mut(4).enumerate() {
        c.copy_from_slice(&((k * 7919) as i32).to_le_bytes());
    }

    let v = Value::nd(a);
    let dir = std::env::temp_dir().join(format!("jdai-stream-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("t.bjd");

    let mut cases: Vec<(String, SaveOptions)> = Vec::new();
    cases.push(("plain".into(), SaveOptions::default()));

    let comp = SaveOptions {
        jdata: jdai::jdata::EncodeOptions {
            compression: "zstd".to_string(),
            compress_min: 0,
            ..jdai::jdata::EncodeOptions::default()
        },
        ..SaveOptions::default()
    };
    cases.push(("zstd".into(), comp));

    cases.push((
        "encode=false".into(),
        SaveOptions {
            encode: false,
            ..SaveOptions::default()
        },
    ));
    cases.push((
        "annotate".into(),
        SaveOptions {
            jdata: jdai::jdata::EncodeOptions {
                annotate: true,
                ..jdai::jdata::EncodeOptions::default()
            },
            ..SaveOptions::default()
        },
    ));

    for (name, o) in cases {
        save(p.to_str().unwrap(), &v, &o).unwrap();
        let streamed = std::fs::read(&p).unwrap();
        let plain = save_bytes(&v, &o).unwrap();
        assert_eq!(
            streamed, plain,
            "save() with {name} differs from save_bytes()"
        );
        std::fs::remove_file(&p).ok();
    }

    std::fs::remove_dir(&dir).ok();
}

#[test]
fn the_mmap_table_locates_a_member_whose_name_is_not_utf8() {
    // {"m\xff": [1,2,3], "a": 1} saved with a table: C++ writes a locator for
    // the member whose name is not UTF-8 -- the path holds the name bytes as
    // they are ("$.m\xff"), written raw as C++'s std::string output does -- and
    // the document keeps those bytes too. Rust used to leave the locator out
    // (the path was text), so its table was smaller than C++'s; now it writes
    // the same table, byte for byte.
    let v = Value::map(vec![
        (
            Key::from(&[b'm', 0xff][..]),
            Value::list(vec![
                Value::integer(1, DType::Int32),
                Value::integer(2, DType::Int32),
                Value::integer(3, DType::Int32),
            ]),
        ),
        (Key::from("a"), Value::integer(1, DType::Int32)),
    ]);

    let got = save_bytes(
        &v,
        &SaveOptions {
            format: Format::Json,
            mmap: MmapMode::On,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("mmap_nonutf8_json"));

    let got = save_bytes(
        &v,
        &SaveOptions {
            format: Format::Bjdata,
            mmap: MmapMode::On,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(got, golden("mmap_nonutf8_bjdata"));
}
