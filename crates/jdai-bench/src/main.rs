// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The jdai-rs save/load benchmark, a port of the C++ `bench/bench_jdai.cpp`:
//! the same cases (built from the same random numbers, `rng.rs`), the same
//! formats, the same "best of `repeats` warm runs" timing and the same CSV
//! (`case,format,save_s,load_s,bytes`), so the two harnesses can be run over
//! one folder and compared line for line.
//!
//!     jdai-bench [folder] [repeats] [document.json ...]
//!
//! Files go to `folder` (a RAM disk such as /dev/shm keeps the numbers the
//! codecs', not the disk's). The cases: rand_big (2048 x 2048 normal doubles,
//! 32 MiB, incompressible), smooth_big (a smooth signal), zero_big (zeros),
//! int_big (int32 below 10^6), small (1000 members of 1 x 100 doubles), nested
//! (lists and objects), the JSON-Mmap member reads of a .pmat and a .jmat, and
//! each JSON document given (saved and loaded as a tree).

mod rng;

use std::time::Instant;

use jdai::api::{load, save, LoadOptions, SaveOptions};
use jdai::dtype::DType;
use jdai::value::{NdArray, Order, Value};

use rng::{Mt19937_64, Normal, UniformInt, UniformReal};

/// A 2-D array of doubles, row major (the C++ `NDArray::make` default).
fn doubles(r: u64, c: u64) -> NdArray {
    NdArray::make(DType::Double, &[r, c], Order::RowMajor, false).expect("a valid shape")
}

/// Fill a 2-D double array from an iterator of the values, in memory order.
fn fill_doubles(a: &mut NdArray, vals: impl Iterator<Item = f64>) {
    let bytes = a.bytes_mut();
    let mut at = 0;

    for v in vals {
        bytes[at..at + 8].copy_from_slice(&v.to_le_bytes());
        at += 8;
    }
}

/// The benchmark cases, from the same random numbers as the C++ harness:
/// `std::mt19937_64(1)` feeds the normals (rand_big), then the int32s
/// (int_big), then the uniform reals (small, nested), in that order.
fn cases() -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let n = 2048u64;
    let numel = (n * n) as usize;

    // rand_big: 2048 x 2048 standard normals
    let mut normal = Normal::new(Mt19937_64::new(1));
    let mut a = doubles(n, n);
    fill_doubles(&mut a, (0..numel).map(|_| normal.next()));
    out.push(("rand_big".to_string(), Value::nd(a)));

    // smooth_big: a smooth signal, no random numbers
    let mut s = doubles(n, n);
    {
        let bytes = s.bytes_mut();
        let mut at = 0;

        for k in 0..numel {
            let v = (k as f64 * 1e-4).sin() * 100.0 + (k as f64 * 3.7e-3).cos();
            bytes[at..at + 8].copy_from_slice(&v.to_le_bytes());
            at += 8;
        }
    }

    out.push(("smooth_big".to_string(), Value::nd(s)));

    // zero_big: zeros (NdArray::make is already zeroed)
    let z = doubles(n, n);
    out.push(("zero_big".to_string(), Value::nd(z)));

    // int_big: int32 below 10^6, the same engine after the normals
    let mut uniform = UniformInt::new(normal.into_rng(), 0, 999999);
    let mut i =
        NdArray::make(DType::Int32, &[n, n], Order::RowMajor, false).expect("a valid shape");
    {
        let bytes = i.bytes_mut();
        let mut at = 0;

        for _ in 0..numel {
            let v = uniform.next();
            bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
            at += 4;
        }
    }

    out.push(("int_big".to_string(), Value::nd(i)));

    // small: 1000 members of 1 x 100 uniform reals, the engine after the ints
    let mut real = UniformReal::new(uniform.into_rng());
    let mut small = Value::object();

    for k in 1..=1000 {
        let mut v = NdArray::make(DType::Double, &[1, 100], Order::RowMajor, false).expect("shape");
        fill_doubles(&mut v, (0..100).map(|_| real.next()));
        small.set(&format!("v{k:04}"), Value::nd(v));
    }

    out.push(("small".to_string(), small));

    // nested: a list and an object, the engine after small
    let mut nested = Value::object();
    let mut list = Value::array();
    list.push(Value::integer(1, DType::Int32));
    list.push(Value::string("text"));

    let mut i16 = NdArray::make(DType::Int16, &[100], Order::RowMajor, false).expect("shape");
    {
        let bytes = i16.bytes_mut();

        for k in 0..100 {
            bytes[2 * k..2 * k + 2].copy_from_slice(&((k + 1) as i16).to_le_bytes());
        }
    }

    list.push(Value::nd(i16));
    nested.set("a", list);

    let mut inner = Value::object();
    let mut x = doubles(100, 100);
    fill_doubles(&mut x, (0..10_000).map(|_| real.next()));
    inner.set("x", Value::nd(x));
    inner.set("y", Value::string("abc"));
    nested.set("s", inner);
    out.push(("nested".to_string(), nested));

    out
}

/// One output format: the CSV name, the file extension and the compression.
struct Fmt {
    name: &'static str,
    ext: &'static str,
    zip: &'static str,
}

/// The size of a file in bytes, 0 when it is not there.
fn file_size(p: &str) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

/// The smallest of `repeats` timings of `f`, each warm (the file already
/// written for a load; removed before a save).
fn best_of(repeats: usize, f: impl FnMut()) -> f64 {
    best_of_after(repeats, || {}, f)
}

/// [`best_of`] with `before` run ahead of each timing, outside it (C++
/// `run` removes the old file before its timer starts, not inside it).
fn best_of_after(repeats: usize, mut before: impl FnMut(), mut f: impl FnMut()) -> f64 {
    let mut best = f64::MAX;

    for _ in 0..repeats {
        before();
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }

    best
}

/// Save and load `v` in each format, printing the CSV line for each (C++
/// `run`). The tree cases (a JSON document) use the document formats; the
/// array cases use the six big formats.
fn run(name: &str, v: &Value, dir: &str, repeats: usize, tree: bool) {
    let big = [
        Fmt {
            name: "bjd",
            ext: "bjd",
            zip: "",
        },
        Fmt {
            name: "bjd_zlib",
            ext: "bjd",
            zip: "zlib",
        },
        Fmt {
            name: "bjd_zstd",
            ext: "bjd",
            zip: "zstd",
        },
        Fmt {
            name: "bjd_lz4",
            ext: "bjd",
            zip: "lz4",
        },
        Fmt {
            name: "json_zstd",
            ext: "json",
            zip: "zstd",
        },
        Fmt {
            name: "msgpack",
            ext: "msgpack",
            zip: "",
        },
    ];
    let docs = [
        Fmt {
            name: "json",
            ext: "json",
            zip: "",
        },
        Fmt {
            name: "bjd",
            ext: "bjd",
            zip: "",
        },
        Fmt {
            name: "ubjson",
            ext: "ubj",
            zip: "",
        },
        Fmt {
            name: "msgpack",
            ext: "msgpack",
            zip: "",
        },
    ];
    let fmts: &[Fmt] = if tree { &docs } else { &big };

    for f in fmts {
        let path = format!("{dir}/bench_{name}_{}.{}", f.name, f.ext);
        let mut so = SaveOptions::default();
        so.jdata.compression = f.zip.to_string();
        so.jdata.compress_min = 0;

        let ts = best_of_after(
            repeats,
            || {
                std::fs::remove_file(&path).ok();
            },
            || save(&path, v, &so).expect("save"),
        );

        let lo = LoadOptions::default();
        let tl = best_of(repeats, || {
            let back = load(&path, &lo).expect("load");
            std::hint::black_box(&back);
        });

        println!(
            "{},{},{:.4},{:.4},{}",
            name,
            f.name,
            ts,
            tl,
            file_size(&path)
        );
        std::fs::remove_file(&path).ok();
    }
}

/// The JSON-Mmap member case: a 256 MiB .pmat of eight 2048 x 2048 doubles and
/// a short string, and a .jmat of one such array and the string; the string is
/// read through the table, against a full load (C++ `main`'s member block).
fn member_case(dir: &str, repeats: usize) {
    let mut big = Value::object();
    let mut rng = Mt19937_64::new(2);

    for k in 0..8 {
        let mut a = doubles(2048, 2048);
        fill_doubles(
            &mut a,
            (0..2048 * 2048).map(|_| (rng.next_u64() >> 11) as f64 / 9007199254740992.0),
        );
        big.set(&format!("a{k}"), Value::nd(a));
    }

    big.set("note", Value::string("the small member"));

    for ext in ["pmat", "jmat"] {
        let path = format!("{dir}/bench_member.{ext}");
        let json = ext == "jmat";
        // JSON: 1/8 of the data (text is slow to write and read)
        let v = if json {
            let mut one = Value::object();
            one.set("a0", big.get("a0").expect("a0").clone());
            one.set("note", Value::string("the small member"));
            one
        } else {
            big.clone()
        };

        let so = SaveOptions::default();
        let ts = best_of_after(
            repeats,
            || {
                std::fs::remove_file(&path).ok();
            },
            || save(&path, &v, &so).expect("save"),
        );

        let one = LoadOptions {
            keys: vec!["note".to_string()],
            ..Default::default()
        };
        let tm = best_of(repeats, || {
            let m = load(&path, &one).expect("member load");
            assert!(m.get("note").is_some(), "member read failed");
            std::hint::black_box(&m);
        });

        let full = LoadOptions::default();
        let tf = best_of(repeats, || {
            let all = load(&path, &full).expect("full load");
            std::hint::black_box(&all);
        });

        let bytes = file_size(&path);
        println!("member_{ext},{ext}_table,{ts:.4},{tm:.6},{bytes}");
        println!("member_{ext},{ext}_full_load,{ts:.4},{tf:.6},{bytes}");
        std::fs::remove_file(&path).ok();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args.first().cloned().unwrap_or_else(|| ".".to_string());
    let repeats = args
        .get(1)
        .and_then(|s| s.parse::<usize>().ok())
        .map(|r| r.max(1))
        .unwrap_or(3);

    println!(
        "# jdai-rs {}, best of {repeats}, files in {dir}",
        jdai::api::version()
    );
    println!("case,format,save_s,load_s,bytes");

    for (name, v) in cases() {
        run(&name, &v, &dir, repeats, false);
    }

    member_case(&dir, repeats);

    // each JSON document given: read once, then saved and loaded as a tree
    for p in args.iter().skip(2) {
        let base = p
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(p)
            .split('.')
            .next()
            .unwrap_or(p)
            .to_string();
        let mut lo = LoadOptions::default();
        lo.json.integers = true;
        let v = load(p, &lo).expect("load document");
        run(&base, &v, &dir, repeats, true);
    }
}
