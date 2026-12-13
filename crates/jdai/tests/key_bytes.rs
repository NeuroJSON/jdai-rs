// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Object keys keep their bytes: a key that holds bytes which are not UTF-8
//! survives a save/load round trip exactly, in every format, and two keys that
//! differ only in the byte that is not UTF-8 stay distinct (a lossy comparison
//! would make `a\xff` and `a\xfe` equal and collapse them). This mirrors C++,
//! whose `std::string` keys hold the bytes; the bytes jdai-rs writes are the
//! bytes C++ `jdaiconv` writes (checked by hand against `../jdi` for JSON,
//! BJData, UBJSON and MessagePack, in both directions).

use jdai::api::{load_bytes, save_bytes, Format, LoadOptions, SaveOptions};
use jdai::dtype::DType;
use jdai::value::{Key, Value};

/// The document: a non-UTF-8 key at the top level beside one that differs only
/// in that byte and a valid one, and a nested pair of the same.
fn sample() -> Value {
    let nested = Value::map(vec![
        (
            Key::from(&[b'x', 0xfe, b'y'][..]),
            Value::integer(4, DType::Int64),
        ),
        (Key::from("xy"), Value::integer(5, DType::Int64)),
    ]);

    Value::map(vec![
        (
            Key::from(&[b'a', 0xff][..]),
            Value::integer(1, DType::Int64),
        ),
        (
            Key::from(&[b'a', 0xfe][..]),
            Value::integer(2, DType::Int64),
        ),
        (Key::from("ab"), Value::integer(3, DType::Int64)),
        (Key::from("n"), nested),
    ])
}

/// The member names of an object as raw bytes, in order.
fn member_bytes(v: &Value) -> Vec<Vec<u8>> {
    v.as_object()
        .expect("an object")
        .iter()
        .map(|(k, _)| k.as_bytes().to_vec())
        .collect()
}

fn plain_save(v: &Value, format: Format) -> Vec<u8> {
    save_bytes(
        v,
        &SaveOptions {
            format,
            encode: false,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("{format:?} save: {e}"))
}

fn plain_load(bytes: &[u8], format: Format) -> Value {
    load_bytes(
        bytes,
        &LoadOptions {
            format,
            decode: false,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("{format:?} load: {e}"))
}

#[test]
fn non_utf8_keys_round_trip_in_every_format() {
    let v = sample();
    let want = vec![
        vec![b'a', 0xff],
        vec![b'a', 0xfe],
        b"ab".to_vec(),
        b"n".to_vec(),
    ];

    for format in [
        Format::Json,
        Format::Bjdata,
        Format::Ubjson,
        Format::MessagePack,
    ] {
        let bytes = plain_save(&v, format);

        // the raw bytes are in the file, not a U+FFFD replacement
        assert!(
            bytes.contains(&0xff) && bytes.contains(&0xfe),
            "{format:?}: the key bytes are not in the output"
        );

        let back = plain_load(&bytes, format);

        // the keys, in order, byte for byte
        assert_eq!(member_bytes(&back), want, "{format:?}: the keys changed");

        // the values, read by their (byte-exact) keys
        for (key, n) in [
            (&[b'a', 0xff][..], 1i64),
            (&[b'a', 0xfe][..], 2),
            (b"ab", 3),
        ] {
            assert_eq!(
                back.get_key(&Key::from(key)).and_then(|x| x.as_i64().ok()),
                Some(n),
                "{format:?}: the value of {key:?} is wrong"
            );
        }

        // the nested pair too
        let nested = back.get("n").expect("the nested object");
        assert_eq!(
            member_bytes(nested),
            vec![vec![b'x', 0xfe, b'y'], b"xy".to_vec()],
            "{format:?}: the nested keys changed"
        );
        assert_eq!(
            nested
                .get_key(&Key::from(&[b'x', 0xfe, b'y'][..]))
                .and_then(|x| x.as_i64().ok()),
            Some(4),
            "{format:?}: the nested value is wrong"
        );
    }
}

/// Two keys differing only in the byte that is not UTF-8 stay distinct: a lossy
/// key would collapse `a\xff` and `a\xfe` into one.
#[test]
fn keys_differing_only_in_a_bad_byte_stay_distinct() {
    let v = Value::map(vec![
        (
            Key::from(&[b'a', 0xff][..]),
            Value::integer(1, DType::Int64),
        ),
        (
            Key::from(&[b'a', 0xfe][..]),
            Value::integer(2, DType::Int64),
        ),
    ]);

    for format in [
        Format::Json,
        Format::Bjdata,
        Format::Ubjson,
        Format::MessagePack,
    ] {
        let bytes = plain_save(&v, format);
        let back = plain_load(&bytes, format);
        assert_eq!(
            back.size(),
            2,
            "{format:?}: the two keys collapsed into one"
        );
        assert_eq!(
            back.get_key(&Key::from(&[b'a', 0xff][..]))
                .and_then(|x| x.as_i64().ok()),
            Some(1),
            "{format:?}: the a\\xff member is wrong"
        );
        assert_eq!(
            back.get_key(&Key::from(&[b'a', 0xfe][..]))
                .and_then(|x| x.as_i64().ok()),
            Some(2),
            "{format:?}: the a\\xfe member is wrong"
        );
    }
}
