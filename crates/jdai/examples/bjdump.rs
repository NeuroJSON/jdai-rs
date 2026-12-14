// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Prints a BJData/UBJSON document in the canonical form the C++ cross-check
//! dumps, so the two readers can be diffed byte for byte:
//!
//! ```text
//! cargo run -p jdai --example bjdump -- FILE [ubjson]
//! ```

use std::io::{Read, Write};

use jdai::bjdata::{self, ReadOptions};
use jdai::value::Value;

fn hex(b: &[u8]) -> String {
    const D: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);

    for &x in b {
        s.push(D[(x >> 4) as usize] as char);
        s.push(D[(x & 15) as usize] as char);
    }

    s
}

fn dump(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null\n"),
        Value::Bool(b) => out.push_str(if *b { "true\n" } else { "false\n" }),
        Value::Number(n) => {
            out.push_str("number ");
            out.push_str(n.dtype().name());
            out.push(' ');

            if n.dtype().is_signed() {
                out.push_str(&n.as_i64().to_string());
            } else if n.dtype().is_integer() {
                out.push_str(&n.as_u64().to_string());
            } else {
                out.push_str(&hex(&n.as_f64().to_bits().to_ne_bytes()));
            }

            out.push('\n');
        }
        Value::String(s) => {
            out.push_str("string ");
            out.push_str(&s.len().to_string());
            out.push(' ');
            out.push_str(&hex(&s[..]));
            out.push('\n');
        }
        Value::BigNum(s) => {
            out.push_str("bignum ");
            out.push_str(hex(s.as_ref()).as_str());
            out.push('\n');
        }
        Value::Ext(e) => {
            out.push_str("ext ");
            out.push_str(&e.type_id.to_string());
            out.push(' ');
            out.push_str(&hex(&e.bytes));
            out.push('\n');
        }
        Value::Nd(a) => {
            out.push_str("nd ");
            out.push_str(a.dtype.name());
            out.push_str(" [");

            for (i, d) in a.dims.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }

                out.push_str(&d.to_string());
            }

            out.push(']');
            out.push_str(if a.order == jdai::value::Order::RowMajor {
                " row "
            } else {
                " col "
            });
            out.push_str(if a.complex { "cplx " } else { "real " });
            out.push_str(&hex(a.bytes()));
            out.push('\n');
        }
        Value::Array(items) => {
            out.push_str("array\n");

            for x in items.items.iter() {
                dump(x, out);
            }
        }
        Value::Object(members) => {
            out.push_str("object\n");

            for (k, x) in members.iter() {
                out.push_str("key ");
                out.push_str(&k.as_bytes().len().to_string());
                out.push(' ');
                out.push_str(&hex(k.as_bytes()));
                out.push('\n');
                dump(x, out);
            }
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .expect("usage: bjdump FILE [ubjson] [columns] [marker] [trunc]");
    let flags: Vec<String> = args.collect();
    let has = |f: &str| flags.iter().any(|a| a == f);

    let mut bytes = Vec::new();
    std::fs::File::open(&path)
        .and_then(|mut f| f.read_to_end(&mut bytes))
        .unwrap_or_else(|e| panic!("{}: {e}", path));

    let o = ReadOptions {
        ubjson: has("ubjson"),
        soa_columns: has("columns"),
        soa_marker: has("marker"),
        ..Default::default()
    };

    let mut out = String::new();

    if has("trunc") {
        // every prefix, to compare the error paths and the end offset
        for n in 0..=bytes.len() {
            out.push_str(&n.to_string());
            out.push(' ');

            match bjdata::parse_at(&bytes[..n], &o) {
                Ok((v, at)) => {
                    dump(&v, &mut out);
                    out.push_str("END ");
                    out.push_str(&at.to_string());
                    out.push('\n');
                }
                Err(e) => {
                    out.push_str("ERROR ");
                    out.push_str(&e.to_string());
                    out.push('\n');
                }
            }
        }
    } else {
        match bjdata::parse(&bytes, &o) {
            Ok(v) => dump(&v, &mut out),
            Err(e) => {
                out.push_str("ERROR ");
                out.push_str(&e.to_string());
                out.push('\n');
            }
        }
    }

    std::io::stdout().write_all(out.as_bytes()).expect("stdout");
}
