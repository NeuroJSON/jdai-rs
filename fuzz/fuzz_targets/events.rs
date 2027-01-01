// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Any bytes read as events (the first byte picks the format, the second how
//! many bytes arrive at a time): never a panic, no request for more once all
//! has been given, and an error exactly when the reader of whole documents has
//! one.

#![no_main]

use jdai::binary_events::BinaryParser;
use jdai::bjdata::{self, ReadOptions};
use jdai::json::JsonReadOptions;
use jdai::json_events::{EventParser, Step};
use jdai::yaml_events::YamlParser;
use jdai::{jdata, msgpack, yaml, Result};
use libfuzzer_sys::fuzz_target;

/// Whether all of `data` is read, or None when it has too many events to tell,
/// or an array without elements but with more rows than events are made for: an
/// error here only, as the reader of whole documents keeps it as an array.
fn drain(
    data: &[u8],
    by: usize,
    mut next: impl FnMut(&[u8], &mut usize, bool) -> Result<Step>,
) -> Option<bool> {
    let (mut fed, mut at) = (0, 0);
    for _ in 0..1 << 16 {
        match next(&data[..fed], &mut at, fed == data.len()) {
            Ok(Step::Event(_)) => {}
            Ok(Step::More) => {
                assert!(fed < data.len());
                fed = (fed + by).min(data.len());
            }
            Ok(Step::End) => return Some(true),
            Err(e)
                if e.to_string()
                    .contains("without elements has too many empty rows") =>
            {
                return None
            }
            Err(_) => return Some(false),
        }
    }
    None
}

fuzz_target!(|data: &[u8]| {
    let [sel, by, data @ ..] = data else {
        return;
    };
    let by = usize::from(*by) + 1;
    let whole = (sel & 4 != 0).then_some(jdata::annotation_key as fn(&[u8]) -> bool);
    if sel & 8 != 0 {
        let o = JsonReadOptions::default();
        let mut p = YamlParser::new(o.clone());
        p.whole = whole;
        if let Some(good) = drain(data, by, |b, at, eof| p.next(b, at, eof)) {
            assert_eq!(good, yaml::parse_documents(data, &o).is_ok());
        }
        return;
    }
    if sel & 3 == 3 {
        let mut p = EventParser::new(JsonReadOptions::default());
        p.whole = whole;
        drain(data, by, |b, at, eof| p.next(b, at, eof));
        return;
    }
    let msgpack = sel & 3 == 2;
    let o = ReadOptions {
        ubjson: sel & 3 == 1,
        ..ReadOptions::new()
    };
    let mut p = if msgpack {
        BinaryParser::msgpack(o.clone())
    } else {
        BinaryParser::bjdata(o.clone())
    };
    p.whole = whole;
    if let Some(good) = drain(data, by, |b, at, eof| p.next(b, at, eof)) {
        let mut rest = data;
        let read = loop {
            if rest.iter().all(|&c| !msgpack && c == b'N') {
                break true;
            }
            let r = if msgpack {
                msgpack::parse_at(rest, &o)
            } else {
                bjdata::parse_at(rest, &o)
            };
            match r {
                Ok((_, n)) => rest = &rest[n..],
                Err(_) => break false,
            }
        };
        assert_eq!(good, read);
    }
});
