// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! jdaiconv: convert, validate and summarize JSON, BJData, UBJSON, MessagePack
//! and YAML files — the command-line port of `jdi/tools/jdaiconv.cpp`.
//!
//! The options, their error messages, the exit statuses (0 ok, 1 a load or save
//! failed, 2 a usage error) and the `--print` summary match the C++ tool, so
//! the C++ test scripts (`tests/jdaiconv_cli.cmake`) drive either build.

use std::io::{Read, Write};

use jdai::api::{
    format_from_name, format_of_path, load, load_bytes, save, save_bytes, Format, LoadOptions,
    MmapMode, SaveOptions,
};
use jdai::bjwrite::SoA;
use jdai::dtype::DType;
use jdai::value::{Kind, Value};

/// The help text, with the library's version (C++ `usage`).
fn usage(w: &mut dyn Write) {
    let _ = write!(
        w,
        "jdaiconv {} - convert JSON, BJData, UBJSON, MessagePack and YAML (JData annotations decoded and encoded)\n\n\
         usage: jdaiconv [options] INPUT [OUTPUT]\n\n\
         \x20 INPUT, OUTPUT          file names; '-' for standard input/output\n\
         \x20 -f, --from FMT         input format: json, bjdata, ubjson, msgpack, yaml (default: from the\n\
         \x20                         file name, else the content)\n\
         \x20 -t, --to FMT           output format (default: from the file name, else bjdata)\n\
         \x20 -z, --compress METHOD  compress arrays: zlib, gzip, lz4, lz4hc, lzma, lzip, xz, zstd; label\n\
         \x20                         arrays: labelac, slabelac (faster to decode; experimental)\n\
         \x20 -l, --level N          compression level (default: the method's)\n\
         \x20 -m, --min N            compress arrays of more than N elements (default 300)\n\
         \x20 -s, --shuffle          byte-shuffle compressed payloads (smaller files for numbers);\n\
         \x20                        arrays of 1 MiB or more are then stored in blocks of 256 KiB\n\
         \x20     --chunks SHAPE     compress arrays in chunks: N-D tiles (64,64,64), 1-D chunks (N), or\n\
         \x20                         auto (tiles of about 256 KiB-1 MiB for arrays of 2 MiB or more)\n\
         \x20     --chunk-index      BJData: give chunked arrays an _ArrayChunkIndex_ (the byte offsets\n\
         \x20                         of their chunks), for reading single chunks directly\n\
         \x20     --chunk-constants  store chunks whose elements are all one value as that number\n\
         \x20     --mmap             write a JSON-Mmap table first (the default for .pmat, .jmat, .bmmap\n\
         \x20                         and .jmmap files), for reading single members; --no-mmap: never\n\
         \x20     --align N          BJData: uncompressed arrays start at multiples of N bytes in the\n\
         \x20                         file (no-op padding), for zero-copy views of a mapped file (64)\n\
         \x20 -c, --compact          BJData/MessagePack: whole numbers in the smallest integer type (as savebj)\n\
         \x20 -i, --indent N         JSON indentation: 0 compact (default), N spaces, -1 a tab\n\
         \x20     --soa MODE         BJData lists of records: col (default), row, off\n\
         \x20     --row-major        store column-major arrays in row-major order\n\
         \x20     --raw              do not decode or encode JData annotations\n\
         \x20 -n, --numeric-arrays   JSON input: rectangular lists of numbers as N-D arrays (so\n\
         \x20                         they can be compressed and stored typed)\n\
         \x20 -v, --validate         only check that INPUT parses (exit status 0 when it does)\n\
         \x20 -p, --print            print a summary of INPUT's structure\n\
         \x20 -V, --version          print the version\n\
         \x20 -h, --help             print this help\n",
        jdai::api::version()
    );
}

/// The C `printf` `%.17g` text of a double: seventeen significant digits, the
/// trailing zeros of the fractional part gone, the exponent form when the
/// decimal point falls outside `10^-4 .. 10^17` (the same text jdai's MessagePack
/// writer uses for a double).
fn g17(d: f64) -> String {
    if d.is_nan() {
        return "nan".to_string();
    }

    if d.is_infinite() {
        return if d > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }

    if d == 0.0 {
        return if d.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }

    // seventeen significant digits: an e format with sixteen after the point
    let s = format!("{:.16e}", d);
    let (mant, exp_s) = s.split_once('e').expect("an e format has an exponent");
    let exp: i32 = exp_s.parse().expect("the exponent is a number");
    let mut digits: String = mant.chars().filter(|ch| ch.is_ascii_digit()).collect();

    // C's %g drops the trailing zeros of those seventeen digits
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }

    let mut out = String::new();

    if d.is_sign_negative() {
        out.push('-');
    }

    if (-4..17).contains(&exp) {
        // the fixed form: the point sits exp+1 digits from the right
        let point = exp + 1;

        if point <= 0 {
            out.push_str("0.");

            for _ in 0..-point {
                out.push('0');
            }

            out.push_str(&digits);
        } else if point as usize >= digits.len() {
            out.push_str(&digits);

            for _ in 0..point as usize - digits.len() {
                out.push('0');
            }
        } else {
            out.push_str(&digits[..point as usize]);
            out.push('.');
            out.push_str(&digits[point as usize..]);
        }
    } else {
        // the exponent form: one digit, the point, the rest, e±NN
        out.push_str(&digits[..1]);

        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }

        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let ae = exp.abs();

        if ae < 10 {
            out.push('0');
        }

        out.push_str(&ae.to_string());
    }

    out
}

/// One line describing a value's kind (C++ `kind_text`).
fn kind_text(v: &Value) -> String {
    match v.kind() {
        Kind::Null => "null".to_string(),
        Kind::Bool => {
            if v.as_bool().unwrap_or(false) {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        Kind::Number => {
            let dt = v.dtype();

            if dt.is_signed() {
                format!("{} {}", dt.name(), v.as_i64().unwrap_or_default())
            } else if dt.is_integer() || dt == DType::Byte {
                format!("{} {}", dt.name(), v.as_u64().unwrap_or_default())
            } else {
                format!("{} {}", dt.name(), g17(v.as_double().unwrap_or_default()))
            }
        }
        Kind::String => {
            let s = v.as_str().unwrap_or_default();
            let shown = if s.len() > 40 {
                format!("{}...", &s[..37])
            } else {
                s.to_string()
            };

            format!("string \"{shown}\"")
        }
        Kind::BigNum => {
            format!(
                "bignum {}",
                String::from_utf8_lossy(v.as_bytes().unwrap_or_default())
            )
        }
        Kind::Array => format!("array [{}]", v.size()),
        Kind::Object => format!("object {{{}}}", v.size()),
        Kind::Nd => {
            let a = v.as_ndarray().ok();
            let a = match a {
                Some(a) => a,
                None => return "?".to_string(),
            };
            let d: Vec<String> = a.dims.iter().map(|d| d.to_string()).collect();
            let order = if a.order == jdai::value::Order::ColMajor && !a.order_free() {
                " (column-major)"
            } else {
                ""
            };

            format!(
                "{}{} array {}{}",
                if a.complex { "complex " } else { "" },
                a.dtype.name(),
                d.join("x"),
                order
            )
        }
        Kind::Ext => {
            let e = v.as_extension().ok();

            match e {
                Some(e) => format!("extension type {}, {} bytes", e.type_id, e.bytes.len()),
                None => "?".to_string(),
            }
        }
    }
}

/// The structure summary (C++ `print_tree`): `name: kind`, then the members or
/// items down to `maxlevel`, at most 20 of them.
fn print_tree(v: &Value, name: &str, level: usize, maxlevel: usize) {
    let label = if name.is_empty() {
        String::new()
    } else {
        format!("{name}: ")
    };
    println!("{}{}{}", " ".repeat(2 * level), label, kind_text(v));

    if level >= maxlevel {
        return;
    }

    const LIMIT: usize = 20;

    if v.is_object() {
        let members = v.as_object().unwrap_or_default();

        for (k, val) in members.iter().take(LIMIT) {
            // a tree print is a display: a key that is not UTF-8 is shown lossily
            print_tree(val, &k.to_str_lossy(), level + 1, maxlevel);
        }

        if members.len() > LIMIT {
            println!(
                "{}... {} more",
                " ".repeat(2 * (level + 1)),
                members.len() - LIMIT
            );
        }
    } else if v.is_array() {
        let items = v.as_array().unwrap_or_default();

        for (k, val) in items.iter().take(LIMIT).enumerate() {
            print_tree(val, &format!("[{k}]"), level + 1, maxlevel);
        }

        if items.len() > LIMIT {
            println!(
                "{}... {} more",
                " ".repeat(2 * (level + 1)),
                items.len() - LIMIT
            );
        }
    }
}

/// C++ `std::atoi`: the leading integer, 0 when there is none.
fn atoi(s: &str) -> i64 {
    let mut i = 0;
    let mut sign = 1i64;
    let b = s.as_bytes();

    while i < b.len() && (b[i] == b' ' || (b[i] >= 0x09 && b[i] <= 0x0d)) {
        i += 1;
    }

    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        if b[i] == b'-' {
            sign = -1;
        }

        i += 1;
    }

    let mut n = 0i64;

    while i < b.len() && b[i].is_ascii_digit() {
        n = n.saturating_mul(10).saturating_add((b[i] - b'0') as i64);
        i += 1;
    }

    sign * n
}

/// C++ `std::atol`: the leading long, 0 when there is none.
fn atol(s: &str) -> i64 {
    atoi(s)
}

/// C++ `std::strtoull`: the leading unsigned integer, 0 when there is none.
fn strtoull(s: &str) -> u64 {
    let mut i = 0;
    let b = s.as_bytes();

    while i < b.len() && (b[i] == b' ' || (b[i] >= 0x09 && b[i] <= 0x0d)) {
        i += 1;
    }

    let mut n = 0u64;

    while i < b.len() && b[i].is_ascii_digit() {
        n = n.saturating_mul(10).saturating_add((b[i] - b'0') as u64);
        i += 1;
    }

    n
}

fn main() {
    let mut lo = LoadOptions::default();
    let mut so = SaveOptions::default();
    so.binary.keep_order = true;
    let mut validate = false;
    let mut print = false;
    let mut raw = false;
    let mut in_path = String::new();
    let mut out_path = String::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut k = 0;

    while k < args.len() {
        let a = args[k].clone();
        // the next argument, when this option takes one
        let mut value = || -> Option<String> {
            k += 1;
            args.get(k).cloned()
        };

        if a == "-h" || a == "--help" {
            usage(&mut std::io::stdout());
            return;
        } else if a == "-V" || a == "--version" {
            println!("jdaiconv {}", jdai::api::version());
            return;
        } else if a == "-f" || a == "--from" || a == "-t" || a == "--to" {
            let Some(v) = value() else {
                eprintln!("jdaiconv: {a} needs a value");
                std::process::exit(2);
            };

            match format_from_name(&v) {
                Some(f) => {
                    if a == "-f" || a == "--from" {
                        lo.format = f;
                    } else {
                        so.format = f;
                    }
                }
                None => {
                    eprintln!("jdaiconv: unknown format '{v}'");
                    std::process::exit(2);
                }
            }
        } else if a == "-z" || a == "--compress" {
            let Some(v) = value() else {
                eprintln!("jdaiconv: {a} needs a value");
                std::process::exit(2);
            };

            so.jdata.compression = v.clone();

            if !jdai_codecs::zmat::has_method(&v) || v == "base64" {
                // the methods a build may leave out say so; the rest are unknown
                let left_out = matches!(
                    v.as_str(),
                    "lz4" | "lz4hc" | "lzma" | "lzip" | "xz" | "labelac" | "slabelac"
                );

                eprintln!(
                    "jdaiconv: {}",
                    if left_out {
                        format!("the {v} codec is not in this build of jdai")
                    } else {
                        format!("unknown compression method '{v}'")
                    }
                );
                std::process::exit(2);
            }
        } else if a == "-l" || a == "--level" {
            let Some(v) = value() else {
                eprintln!("jdaiconv: {a} needs a value");
                std::process::exit(2);
            };

            so.jdata.level = atoi(&v) as i32;
        } else if a == "-m" || a == "--min" {
            let Some(v) = value() else {
                eprintln!("jdaiconv: {a} needs a value");
                std::process::exit(2);
            };

            so.jdata.compress_min = strtoull(&v);
        } else if a == "--chunks" {
            let Some(c) = value() else {
                eprintln!("jdaiconv: {a} needs a value");
                std::process::exit(2);
            };

            so.jdata.chunks.clear();
            so.jdata.chunk_auto = c == "auto";
            let mut at = 0;

            while !so.jdata.chunk_auto && at <= c.len() {
                let end = c[at..].find([',', 'x']).map_or(c.len(), |p| at + p);
                let part = &c[at..end];

                // C++ strtoull: skip leading white space, read the digits, and
                // the part is good only when it is not empty, leaves nothing
                // over, and is not zero
                let b = part.as_bytes();
                let mut i = 0;

                while i < b.len() && b[i].is_ascii_whitespace() {
                    i += 1;
                }

                let start = i;

                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }

                let n = if i > start {
                    strtoull(&part[start..i])
                } else {
                    0
                };

                if part.is_empty() || i != b.len() || n == 0 {
                    eprintln!("jdaiconv: --chunks takes 'auto' or a shape such as 64,64,64");
                    std::process::exit(2);
                }

                so.jdata.chunks.push(n);
                at = end + 1;
            }
        } else if a == "--chunk-index" {
            so.jdata.chunk_index = true;
        } else if a == "--chunk-constants" {
            so.jdata.chunk_constants = true;
        } else if a == "--mmap" {
            so.mmap = MmapMode::On;
        } else if a == "--no-mmap" {
            so.mmap = MmapMode::Off;
        } else if a == "-s" || a == "--shuffle" {
            so.jdata.shuffle = -1;
        } else if a == "--align" {
            let Some(v) = value() else {
                eprintln!("jdaiconv: {a} needs a value");
                std::process::exit(2);
            };

            let n = atol(&v);

            if !(0..=65536).contains(&n) {
                eprintln!("jdaiconv: --align takes 0 to 65536 bytes");
                std::process::exit(2);
            }

            so.binary.align = n as usize;
        } else if a == "-c" || a == "--compact" {
            so.binary.compact = true;
        } else if a == "-i" || a == "--indent" {
            let Some(v) = value() else {
                eprintln!("jdaiconv: {a} needs a value");
                std::process::exit(2);
            };

            let n = atoi(&v);
            so.json.indent = if n < 0 {
                "\t".to_string()
            } else {
                " ".repeat(n as usize)
            };
        } else if a == "--soa" {
            let Some(v) = value() else {
                eprintln!("jdaiconv: {a} needs a value");
                std::process::exit(2);
            };

            so.binary.soa = match v.as_str() {
                "row" => SoA::Row,
                "off" => SoA::Off,
                _ => SoA::Column,
            };
        } else if a == "--row-major" {
            so.binary.keep_order = false;
            so.jdata.keep_order = false;
        } else if a == "-n" || a == "--numeric-arrays" {
            lo.json.numeric_arrays = true;
        } else if a == "--raw" {
            raw = true;
        } else if a == "-v" || a == "--validate" {
            validate = true;
        } else if a == "-p" || a == "--print" {
            print = true;
        } else if a.len() > 1 && a.starts_with('-') && a != "-" {
            eprintln!("jdaiconv: unknown option '{a}' (see --help)");
            std::process::exit(2);
        } else if in_path.is_empty() {
            in_path = a;
        } else if out_path.is_empty() {
            out_path = a;
        } else {
            eprintln!("jdaiconv: too many file names");
            std::process::exit(2);
        }

        k += 1;
    }

    if in_path.is_empty() || (out_path.is_empty() && !validate && !print) {
        usage(&mut std::io::stderr());
        std::process::exit(2);
    }

    lo.decode = !raw;
    so.encode = !raw;
    so.jdata.keep_order = so.binary.keep_order;

    if let Err(e) = run(&lo, &so, &in_path, &out_path, validate, print) {
        eprintln!("jdaiconv: {e}");
        std::process::exit(1);
    }
}

/// Load, then validate, print or save (C++ `main`'s try block).
fn run(
    lo: &LoadOptions,
    so: &SaveOptions,
    in_path: &str,
    out_path: &str,
    validate: bool,
    print: bool,
) -> Result<(), jdai::Error> {
    let v = if in_path == "-" {
        let mut bytes = Vec::new();
        std::io::stdin().read_to_end(&mut bytes)?;
        load_bytes(&bytes, lo)?
    } else {
        load(in_path, lo)?
    };

    if validate {
        println!("{in_path}: ok");
    }

    if print {
        print_tree(&v, "", 0, 4);
    }

    if !out_path.is_empty() {
        let mut so = so.clone();

        if out_path == "-" {
            if so.format == Format::Auto {
                so.format = Format::Json; // text on the terminal
            }

            if so.format == Format::Json {
                so.json.final_newline = true;
            }

            let b = save_bytes(&v, &so)?;
            std::io::stdout().write_all(&b)?;
        } else {
            if so.format == Format::Json
                || (so.format == Format::Auto && format_of_path(out_path) == Format::Json)
            {
                so.json.final_newline = true;
            }

            save(out_path, &v, &so)?;
        }
    }

    Ok(())
}
