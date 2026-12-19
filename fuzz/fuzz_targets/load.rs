// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Any bytes read as each format (the first byte picks it), with JData
//! decoding on; what loads is written back in the same format and read again.
//! Every step must return a value or an error, never panic.

#![no_main]

use jdai::api::{load_bytes, save_bytes, Format, LoadOptions, SaveOptions};
use libfuzzer_sys::fuzz_target;

const FORMATS: [Format; 6] = [
    Format::Auto,
    Format::Json,
    Format::Bjdata,
    Format::Ubjson,
    Format::MessagePack,
    Format::Yaml,
];

fuzz_target!(|data: &[u8]| {
    let Some((&sel, rest)) = data.split_first() else {
        return;
    };
    let format = FORMATS[sel as usize % FORMATS.len()];
    let lo = LoadOptions {
        format,
        ..LoadOptions::default()
    };
    if let Ok(v) = load_bytes(rest, &lo) {
        let out = if format == Format::Auto {
            Format::Json
        } else {
            format
        };
        let so = SaveOptions {
            format: out,
            ..SaveOptions::default()
        };
        if let Ok(b) = save_bytes(&v, &so) {
            let _ = load_bytes(
                &b,
                &LoadOptions {
                    format: out,
                    ..LoadOptions::default()
                },
            );
        }
    }
});
