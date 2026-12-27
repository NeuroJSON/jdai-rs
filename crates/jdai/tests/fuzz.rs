//! A mutation fuzzer over every reader, the JData decoder, the writers and the
//! codecs: seeds from the reference corpus and from documents made here (every
//! format, compressed and chunked arrays, sparse and complex arrays, tables, YAML
//! and JSON text with escapes), mutated, read, and written back in every format.
//! Any panic fails the test with the input that caused it.
//!
//! 20000 runs by default (about 5 s in a debug build); more with JDAI_FUZZ_RUNS=N, and a
//! different sequence with JDAI_FUZZ_SEED=S, e.g.
//!   JDAI_FUZZ_RUNS=2000000 cargo test --release -p jdai --test fuzz -- --nocapture

use jdai::api::{load_bytes, load_bytes_to, save_bytes, Format, LoadOptions, SaveOptions};
use jdai::builder::ValueBuilder;
use jdai::value::{NdArray, Order, Owner};
use jdai::{DType, Value};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

/// The first panic's place and message, from whichever thread it happened on (a panic in
/// one of the decoder's worker threads reaches the test as "a scoped thread panicked").
static FIRST: Mutex<String> = Mutex::new(String::new());

fn record_panics() {
    std::panic::set_hook(Box::new(|info| {
        let mut f = FIRST.lock().unwrap_or_else(|e| e.into_inner());
        if f.is_empty() {
            let msg = info
                .payload()
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| info.payload().downcast_ref::<String>().cloned())
                .unwrap_or_default();
            *f = format!(
                "{} at {}",
                msg,
                info.location().map(|l| l.to_string()).unwrap_or_default()
            );
        }
    }));
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
}

const FORMATS: [Format; 5] = [
    Format::Json,
    Format::Bjdata,
    Format::Ubjson,
    Format::MessagePack,
    Format::Yaml,
];

/// Bytes that mean something to one of the readers.
const TOKENS: [&[u8]; 44] = [
    b"[",
    b"]",
    b"{",
    b"}",
    b"[$",
    b"#",
    b"$U#U\x03",
    b"[$d#[$U#U\x02\x02\x03",
    b"[${",
    b"U\x01a",
    b"L\xff\xff\xff\xff\xff\xff\xff\x7f",
    b"m\xff\xff\xff\xff",
    b"\xc1",
    b"\xdc\xff\xff",
    b"\xdf\xff\xff\xff\xff",
    b"\xc7\x05\x01",
    b"\x92",
    b"\"",
    b"\\u",
    b"\\uD800\\u",
    b"\\x",
    b"\\U0010FFFF",
    "\u{20AC}".as_bytes(),
    "\u{1F600}".as_bytes(),
    b"\xff\xfe",
    b"\n",
    b"\n  ",
    b"\t",
    b"- ",
    b": ",
    b"? ",
    b"&a ",
    b"*a",
    b"<<: ",
    b"!!str ",
    b"|",
    b">-",
    b"---\n",
    b"...\n",
    b"_ArraySize_",
    b"_ArrayZipData_",
    b"_ArrayType_",
    b"1e999",
    b"-9223372036854775809",
];

/// JData keys and values worth splicing into a JSON document.
const JDATA: [&[u8]; 14] = [
    b"\"_ArraySize_\":[3,0,2],",
    b"\"_ArraySize_\":[4294967296,4294967296],",
    b"\"_ArrayType_\":\"uint64\",",
    b"\"_ArrayType_\":\"half\",",
    b"\"_ArrayZipType_\":\"lz4\",",
    b"\"_ArrayZipType_\":\"zstd\",",
    b"\"_ArrayShuffle_\":3,",
    b"\"_ArrayChunks_\":[1,1],",
    b"\"_ArrayIsComplex_\":true,",
    b"\"_ArrayIsSparse_\":true,",
    b"\"_ArrayZipSize_\":[1,99999999999],",
    b"\"_EnumKey_\":[1],",
    b"\"_ArrayOrder_\":\"c\",",
    b"\"_DataReplace_\":\"$.a\",",
];

fn mutate(r: &mut Rng, s: &[u8]) -> Vec<u8> {
    let mut d = s.to_vec();
    for _ in 0..1 + r.below(4) {
        let n = d.len();
        match r.below(10) {
            0 if n > 0 => {
                let i = r.below(n);
                d[i] ^= 1 << r.below(8);
            }
            1 if n > 0 => {
                let i = r.below(n);
                d[i] = [0u8, 0xff, 0x7f, 0x80, b'0', b'9', b'-', b'Z', b'N', b'H'][r.below(10)];
            }
            2 if n > 0 => d.truncate(r.below(n)),
            3 if n > 1 => {
                let a = r.below(n);
                let b = (a + 1 + r.below(16)).min(n);
                let chunk = d[a..b].to_vec();
                let at = r.below(d.len());
                d.splice(at..at, chunk);
            }
            4 if n > 1 => {
                let a = r.below(n);
                let b = (a + 1 + r.below(16)).min(n);
                d.drain(a..b);
            }
            5 if n > 8 => {
                let i = r.below(n - 8);
                let v = [
                    u64::MAX,
                    0x7fff_ffff_ffff_ffff,
                    1 << 40,
                    0xffff_ffff,
                    0x8000_0000,
                    0,
                    1,
                    65535,
                ][r.below(8)]
                .to_le_bytes();
                let w = [1, 2, 4, 8][r.below(4)];
                d[i..i + w].copy_from_slice(&v[..w]);
            }
            6 | 7 => {
                let at = r.below(n + 1);
                let t = TOKENS[r.below(TOKENS.len())];
                d.splice(at..at, t.iter().copied());
            }
            8 => {
                let at = r.below(n + 1);
                let t = JDATA[r.below(JDATA.len())];
                d.splice(at..at, t.iter().copied());
            }
            _ => {}
        }
    }
    d
}

fn nd(t: DType, dims: &[u64], f: impl Fn(usize) -> f64) -> Value {
    let mut a = NdArray::make(t, dims, Order::RowMajor, false).unwrap();
    let n = a.numel();
    let es = a.bytes().len() / n.max(1);
    for k in 0..n {
        let x = f(k);
        let b: Vec<u8> = match t {
            DType::Double => x.to_le_bytes().to_vec(),
            DType::Single => (x as f32).to_le_bytes().to_vec(),
            DType::Int32 => (x as i32).to_le_bytes().to_vec(),
            DType::UInt16 => (x as u16).to_le_bytes().to_vec(),
            DType::Int64 => (x as i64).to_le_bytes().to_vec(),
            _ => vec![x as u8],
        };
        a.bytes_mut()[k * es..(k + 1) * es].copy_from_slice(&b[..es]);
    }
    Value::nd(a)
}

/// A document with a bit of everything the readers and the decoder handle.
fn rich() -> Value {
    let mut v = Value::object();
    v.set("name", "fuzz \u{20AC} \"q\" \\ \t");
    v.set("int", Value::integer(-123456789012, DType::Int64));
    v.set("big", Value::uinteger(u64::MAX, DType::UInt64));
    v.set("pi", 3.25);
    v.set("t", true);
    v.set("nothing", Value::Null);
    v.set("vec", nd(DType::Double, &[6], |k| k as f64 * 0.5));
    v.set("mat", nd(DType::Int32, &[3, 4], |k| k as f64 - 5.0));
    v.set("cube", nd(DType::UInt16, &[2, 2, 3], |k| (k * 7) as f64));
    v.set("bytes", nd(DType::UInt8, &[16], |k| k as f64));
    let mut recs = Vec::new();
    for k in 0..4 {
        let mut r = Value::object();
        r.set("id", Value::integer(k, DType::Int64));
        r.set("x", k as f64 / 3.0);
        r.set("tag", ["a", "b", "a", "c"][k as usize]);
        recs.push(r);
    }
    v.set("table", Value::list(recs));
    v.set(
        "mixed",
        Value::list(vec![
            Value::from(1),
            Value::string("s"),
            Value::list(vec![Value::Null, Value::from(false)]),
        ]),
    );
    v
}

fn seeds() -> Vec<Vec<u8>> {
    let mut s: Vec<Vec<u8>> = Vec::new();
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference/bjdata");
    if let Ok(rd) = std::fs::read_dir(dir) {
        let mut paths: Vec<_> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        paths.sort();
        for p in paths {
            if let Ok(b) = std::fs::read(&p) {
                if b.len() < 64 << 10 {
                    s.push(b);
                }
            }
        }
    }
    let v = rich();
    for f in FORMATS {
        for (zip, chunks) in [
            ("", vec![]),
            ("zlib", vec![]),
            ("lz4", vec![2]),
            ("zstd", vec![]),
            ("lzma", vec![]),
        ] {
            let mut so = SaveOptions {
                format: f,
                ..Default::default()
            };
            so.jdata.compression = zip.into();
            so.jdata.compress_min = 0;
            so.jdata.chunks = chunks;
            if let Ok(b) = save_bytes(&v, &so) {
                s.push(b);
            }
        }
    }
    for t in [
        "a: \"\\u00e9\\x41\\U0001F600\\uD83D\\uDE00\\t\"\nb: 'it''s'\nc: |+\n  keep\n\nd: >-\n  fold\n  ed\n",
        "x: &x {a: 1, b: [1, 2]}\ny:\n  <<: *x\n  c: !!str 3\nz: [*x, *x]\n--- 2\n...\n",
        "- - 1\n  - 2\n-\n  k: v\n- ? q\n  : r\n",
        "{\"a\":[1,2.5e10,-0,\"\\ud83d\\ude00\",null,true],\"b\":{\"c\":\"_NaN_\"}}",
        "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[2,2],\"_ArrayData_\":[1,2,3,4]}",
        "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\"_ArrayData_\":[[1,2],[1,3],[5,6]]}",
        "{\"_ArrayType_\":\"single\",\"_ArraySize_\":[2],\"_ArrayIsComplex_\":true,\"_ArrayData_\":[[1,2],[3,4]]}",
        "{\"_TableCols_\":[\"a\",\"b\"],\"_TableRows_\":[],\"_TableRecords_\":[[1,2],[3,4]]}",
        "{\"_ByteStream_\":\"aGVsbG8=\"}",
        "{\"_MapData_\":[[\"k\",1],[2,3]]}",
    ] {
        s.push(t.as_bytes().to_vec());
    }
    s
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn hex(d: &[u8]) -> String {
    d.iter().take(256).map(|b| format!("{b:02x}")).collect()
}

/// Read d as format f, then write it in every format and read each back.
fn round(d: &[u8], f: Format, decode: bool) {
    let o = LoadOptions {
        format: f,
        decode,
        ..Default::default()
    };
    if let Ok(v) = load_bytes(d, &o) {
        for g in FORMATS {
            let so = SaveOptions {
                format: g,
                ..Default::default()
            };
            if let Ok(b) = save_bytes(&v, &so) {
                let _ = load_bytes(
                    &b,
                    &LoadOptions {
                        format: g,
                        ..Default::default()
                    },
                );
            }
        }
        let mut so = SaveOptions {
            format: Format::Bjdata,
            ..Default::default()
        };
        so.jdata.compression = "zlib".into();
        so.jdata.compress_min = 0;
        let _ = save_bytes(&v, &so);
    }
}

#[test]
fn readers_and_writers_never_panic() {
    let seeds = seeds();
    assert!(seeds.len() > 40, "{} seeds", seeds.len());
    let runs = env_u64("JDAI_FUZZ_RUNS", 20000);
    let mut r = Rng(env_u64("JDAI_FUZZ_SEED", 0x9E37_79B9_7F4A_7C15) | 1);
    let quiet = std::panic::take_hook();
    record_panics();
    let mut failed: Option<(String, Vec<u8>)> = None;

    for run in 0..runs {
        // unmutated seeds first, then mutations
        let d = if (run as usize) < seeds.len() {
            seeds[run as usize].clone()
        } else {
            let i = r.below(seeds.len());
            mutate(&mut r, &seeds[i])
        };
        let f = [
            Format::Auto,
            Format::Json,
            Format::Bjdata,
            Format::Ubjson,
            Format::MessagePack,
            Format::Yaml,
        ][r.below(6)];
        let decode = r.below(4) != 0;
        if catch_unwind(AssertUnwindSafe(|| round(&d, f, decode))).is_err() {
            let msg = FIRST.lock().unwrap_or_else(|e| e.into_inner()).clone();
            failed = Some((format!("{f:?} decode={decode}: {msg}"), d));
            break;
        }
    }
    std::panic::set_hook(quiet);

    if let Some((what, d)) = failed {
        // (printed as well: the two tests share the panic hook, and one may hide the other's)
        let report = format!(
            "a panic reading {what}\ninput ({} bytes): {}",
            d.len(),
            hex(&d)
        );
        eprintln!("{report}");
        panic!("{report}");
    }
}

/// The document as `load_bytes` gives it, through a builder: every root, or a list of them.
fn through_events(d: &[u8], o: &LoadOptions, owned: bool) -> jdai::Result<Value> {
    let mut b = ValueBuilder::default();
    if owned {
        // payloads decoded where they are in the input
        let owner = std::sync::Arc::new(Owner::owned(d.to_vec()));
        let mut o = o.clone();
        o.binary.input_owner = Some(owner.clone());
        load_bytes_to(owner.bytes(), &mut b, &o)?;
    } else {
        load_bytes_to(d, &mut b, o)?;
    }
    assert!(b.complete());
    let mut roots = std::mem::take(b.roots_mut());
    Ok(if roots.len() == 1 {
        roots.remove(0)
    } else {
        Value::list(roots)
    })
}

#[test]
fn events_and_trees_read_the_same() {
    // every document, whole or damaged: the same value (NaNs by their text), or an error both
    // ways. Decoded, only the whole ones: an annotation whose keywords come after an ordinary
    // member is one in a tree only
    let seeds = seeds();
    let runs = env_u64("JDAI_FUZZ_RUNS", 20000);
    let mut r = Rng(env_u64("JDAI_FUZZ_SEED", 0x9E37_79B9_7F4A_7C15) | 1);
    let mut read = 0;
    for run in 0..runs as usize {
        let whole = run < seeds.len();
        let d = if whole {
            seeds[run].clone()
        } else {
            let i = r.below(seeds.len());
            mutate(&mut r, &seeds[i])
        };
        for f in [
            Format::Auto,
            [
                Format::Json,
                Format::Bjdata,
                Format::Ubjson,
                Format::MessagePack,
            ][r.below(4)],
        ] {
            for decode in [false, true] {
                if decode && !whole {
                    continue;
                }
                let o = LoadOptions {
                    format: f,
                    decode,
                    ..Default::default()
                };
                let tree = load_bytes(&d, &o);
                for owned in [false, true] {
                    let same = match (&tree, &through_events(&d, &o, owned)) {
                        (Ok(a), Ok(b)) => a == b || format!("{a:?}") == format!("{b:?}"),
                        (Err(_), Err(_)) => true,
                        _ => false,
                    };
                    assert!(same, "{f:?} decode={decode} owned={owned}: {}", hex(&d));
                }
                read += usize::from(tree.is_ok());
            }
        }
    }
    assert!(read > runs as usize / 10, "{read} documents read");
}

#[test]
fn decompressors_never_panic() {
    use jdai_codecs::zmat::{compress, decompress, Options};
    let runs = env_u64("JDAI_FUZZ_RUNS", 20000) / 2;
    let mut r = Rng(env_u64("JDAI_FUZZ_SEED", 0x2545_F491_4F6C_DD1D) | 1);
    let text: Vec<u8> = (0..3000u32)
        .flat_map(|k| format!("{} {} ", k % 97, k * k).into_bytes())
        .collect();
    let methods = [
        "zlib", "gzip", "base64", "lz4", "lz4hc", "lzma", "lzip", "zstd",
    ];
    let streams: Vec<(&str, Vec<u8>)> = methods
        .iter()
        .filter_map(|m| {
            compress(m, &text, 0, &Options::default())
                .ok()
                .map(|z| (*m, z))
        })
        .collect();
    assert!(streams.len() >= 6, "{} codecs", streams.len());
    let quiet = std::panic::take_hook();
    record_panics();
    let mut failed: Option<(String, Vec<u8>)> = None;

    for _ in 0..runs {
        let (m, z) = &streams[r.below(streams.len())];
        let d = mutate(&mut r, z);
        let o = Options {
            expected: if r.below(2) == 0 { text.len() } else { 0 },
            ..Default::default()
        };
        if catch_unwind(AssertUnwindSafe(|| decompress(m, &d, &o))).is_err() {
            let msg = FIRST.lock().unwrap_or_else(|e| e.into_inner()).clone();
            failed = Some((format!("{m}: {msg}"), d));
            break;
        }
    }
    std::panic::set_hook(quiet);

    if let Some((m, d)) = failed {
        panic!(
            "a panic decompressing {m}\ninput ({} bytes): {}",
            d.len(),
            hex(&d)
        );
    }
}

#[test]
fn lz4_blocks_never_panic() {
    // raw blocks, valid ones mutated and random ones, into outputs of every size from 0 up
    // (the decoder's fast and safe loops and its shortcut switch on the output's room)
    use jdai_codecs::{lz4_compress, lz4_decompress, lz4_decompress_into};
    let runs = env_u64("JDAI_FUZZ_RUNS", 20000);
    let mut r = Rng(env_u64("JDAI_FUZZ_SEED", 0x5DEE_CE66_D1CE_4E5B) | 1);
    let blocks: Vec<Vec<u8>> = [7usize, 40, 100, 300, 5000]
        .iter()
        .map(|&n| {
            let text: Vec<u8> = (0..n).map(|k| b"abcab cabbage "[k % 14]).collect();
            lz4_compress(&text, 0).unwrap()
        })
        .collect();
    record_panics();
    let mut failed: Option<(String, Vec<u8>)> = None;

    for _ in 0..runs {
        let d = if r.below(4) == 0 {
            (0..r.below(80)).map(|_| r.next() as u8).collect()
        } else {
            let i = r.below(blocks.len());
            mutate(&mut r, &blocks[i])
        };
        let size = [r.below(40), r.below(400), r.below(8000)][r.below(3)];
        let res = catch_unwind(AssertUnwindSafe(|| {
            let _ = lz4_decompress(&d, size, 0);
            let mut dst = vec![0u8; size];
            let _ = lz4_decompress_into(&d, &mut dst, size);
        }));
        if res.is_err() {
            let msg = FIRST.lock().unwrap_or_else(|e| e.into_inner()).clone();
            failed = Some((format!("size {size}: {msg}"), d));
            break;
        }
    }

    if let Some((what, d)) = failed {
        let report = format!(
            "a panic decoding an lz4 block, {what}\ninput ({} bytes): {}",
            d.len(),
            hex(&d)
        );
        eprintln!("{report}");
        panic!("{report}");
    }
}
