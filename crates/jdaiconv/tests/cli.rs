// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The jdaiconv command line: the options, their exit statuses and messages,
//! the `--print` summary, standard input and output, and conversions that are
//! read back. The exhaustive suite is the C++ `tests/jdaiconv_cli.cmake`, which
//! this binary also passes; these checks make `cargo test` self-validating.

use std::io::Write;
use std::process::{Command, Stdio};

/// The binary under test, as Cargo builds it for this crate's integration tests.
const BIN: &str = env!("CARGO_BIN_EXE_jdaiconv");

/// Run jdaiconv with these arguments and this standard input, returning its
/// exit status and its standard output and error combined (as the C++ test's
/// `jd` does).
fn jd(args: &[&str], stdin: &[u8]) -> (i32, String) {
    let mut child = Command::new(BIN)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn jdaiconv");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(stdin)
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait");
    let mut all = String::from_utf8_lossy(&out.stdout).into_owned();
    all.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.code().unwrap_or(-1), all)
}

/// A scratch directory for the test's files.
fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("jdaiconv-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The document the C++ CLI test prints: one of every kind of value.
const KINDS: &str = r#"{"nul":null,"yes":true,"no":false,"neg":-5,"big":18446744073709551615,"pi":1.5,
 "long":"abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJ",
 "list":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25],
 "deep":{"a":{"b":{"c":{"d":{"e":1}}}}},
 "fort":{"_ArrayType_":"double","_ArraySize_":[2,3],"_ArrayOrder_":"c","_ArrayData_":[1,2,3,4,5,6]},
 "cplx":{"_ArrayType_":"single","_ArraySize_":[2],"_ArrayIsComplex_":true,"_ArrayData_":[[1,2],[3,4]]}}"#;

#[test]
fn help_version_and_usage() {
    let (code, out) = jd(&["--version"], b"");
    assert_eq!(code, 0);
    assert!(out.starts_with("jdaiconv "), "{out}");

    for flag in ["-h", "--help"] {
        let (code, out) = jd(&[flag], b"");
        assert_eq!(code, 0, "{flag}");
        assert!(out.contains("usage: jdaiconv"), "{flag}: {out}");
    }

    // no arguments: the usage on standard error, exit 2
    let (code, out) = jd(&[], b"");
    assert_eq!(code, 2);
    assert!(out.contains("usage: jdaiconv"), "{out}");

    // an input but no output, -v or -p: the usage, exit 2
    let dir = scratch("usage");
    let path = dir.join("x.json");
    std::fs::write(&path, "{}").unwrap();
    let (code, out) = jd(&[path.to_str().unwrap()], b"");
    assert_eq!(code, 2);
    assert!(out.contains("usage: jdaiconv"), "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn option_errors_exit_two() {
    // an unknown option
    let (code, out) = jd(&["--bogus", "x.json"], b"");
    assert_eq!(code, 2);
    assert!(out.contains("unknown option '--bogus'"), "{out}");

    // too many file names
    let (code, out) = jd(&["a.json", "b.json", "c.json"], b"");
    assert_eq!(code, 2);
    assert!(out.contains("too many file names"), "{out}");

    // every option that takes a value, given none
    for opt in [
        "-f",
        "--from",
        "-t",
        "--to",
        "-z",
        "--compress",
        "-l",
        "--level",
        "-m",
        "--min",
        "--chunks",
        "--align",
        "-i",
        "--indent",
        "--soa",
    ] {
        let (code, out) = jd(&["x.json", opt], b"");
        assert_eq!(code, 2, "{opt}");
        assert!(
            out.contains(&format!("{opt} needs a value")),
            "{opt}: {out}"
        );
    }

    // an unknown format and an unknown compression method
    let (code, out) = jd(&["-t", "nope", "a.json", "b.json"], b"");
    assert_eq!(code, 2);
    assert!(out.contains("unknown format 'nope'"), "{out}");

    let (code, out) = jd(&["-z", "nosuch", "a.json", "b.json"], b"");
    assert_eq!(code, 2);
    assert!(out.contains("unknown compression method 'nosuch'"), "{out}");

    // base64 is a method zmat knows but jdaiconv will not take
    let (code, out) = jd(&["-z", "base64", "a.json", "b.json"], b"");
    assert_eq!(code, 2);
    assert!(out.contains("unknown compression method 'base64'"), "{out}");

    // a shape that is not 'auto' or a list of positive numbers
    for bad in ["0", "4,,4", "4xq", ",4", "4,"] {
        let (code, out) = jd(&["--chunks", bad, "a.json", "b.json"], b"");
        assert_eq!(code, 2, "--chunks {bad}");
        assert!(
            out.contains("--chunks takes 'auto'"),
            "--chunks {bad}: {out}"
        );
    }

    // --align outside 0..65536
    for bad in ["70000", "-1"] {
        let (code, out) = jd(&["--align", bad, "a.json", "b.json"], b"");
        assert_eq!(code, 2, "--align {bad}");
        assert!(
            out.contains("--align takes 0 to 65536"),
            "--align {bad}: {out}"
        );
    }
}

#[test]
fn a_file_that_cannot_be_read_exits_one() {
    let dir = scratch("unreadable");
    let (code, out) = jd(
        &["-v", dir.join("no_such_file.json").to_str().unwrap()],
        b"",
    );
    assert_eq!(code, 1);
    assert!(out.starts_with("jdaiconv: "), "{out}");

    // a file that is not a jdai document at all
    let path = dir.join("not_jdai.txt");
    std::fs::write(&path, "this is not a jdai document").unwrap();
    let (code, out) = jd(&["-v", path.to_str().unwrap()], b"");
    assert_eq!(code, 1);
    assert!(out.starts_with("jdaiconv: "), "{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn print_summarises_every_kind() {
    let dir = scratch("print");
    let path = dir.join("kinds.json");
    std::fs::write(&path, KINDS).unwrap();
    let (code, out) = jd(&["-p", path.to_str().unwrap()], b"");
    assert_eq!(code, 0);

    for re in [
        "object {11}",
        "nul: null",
        "yes: true",
        "no: false",
        "neg: double -5\n",
        "big: uint64 18446744073709551615",
        "pi: double 1.5\n",
        "long: string \"abcdefghijklmnopqrstuvwxyz0123456789A...\"",
        "list: array [25]",
        "... 5 more",
        "c: object {1}",
        "fort: double array 2x3 (column-major)",
        "cplx: complex single array 2",
    ] {
        assert!(out.contains(re), "--print has no '{re}':\n{out}");
    }

    // the summary stops at four levels: the innermost "d" is not shown
    assert!(!out.contains("d: object"), "went below 4 levels:\n{out}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn print_a_wide_object_and_an_extension_and_a_bignum() {
    let dir = scratch("print2");

    // a 30-member object: the "more" line of objects
    let mut members = String::new();
    for k in 1..=30 {
        members.push_str(&format!("\"m{k}\":{k},"));
    }

    members.pop(); // the trailing comma
    let wide = dir.join("wide.json");
    std::fs::write(&wide, format!("{{{members}}}")).unwrap();
    let (code, out) = jd(&["-p", wide.to_str().unwrap()], b"");
    assert_eq!(code, 0);
    assert!(out.contains("... 10 more"), "{out}");

    // a MessagePack fixext 1 (0xd4): type 5, one byte
    let ext = dir.join("ext.msgpack");
    std::fs::write(&ext, [0xd4u8, 5, 65]).unwrap();
    let (code, out) = jd(&["-p", ext.to_str().unwrap()], b"");
    assert_eq!(code, 0);
    assert!(out.contains("extension type 5, 1 bytes"), "{out}");

    // a BJData H (bignum): its length 30 as a uint8, then the digits
    let big = dir.join("bignum.bjd");
    let mut doc = vec![b'H', b'U', 30];
    doc.extend_from_slice(b"123456789012345678901234567890");
    std::fs::write(&big, &doc).unwrap();
    let (code, out) = jd(&["-p", big.to_str().unwrap()], b"");
    assert_eq!(code, 0);
    assert!(
        out.contains("bignum 123456789012345678901234567890"),
        "{out}"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn standard_input_and_output() {
    // JSON in, to the terminal by default
    let (code, out) = jd(&["-", "-"], KINDS.as_bytes());
    assert_eq!(code, 0);
    assert!(out.contains("_ArrayType_"), "{out}");

    // validate from standard input
    let (code, out) = jd(&["-v", "-"], b"{}");
    assert_eq!(code, 0);
    assert!(out.contains("ok"), "{out}");

    // JSON to a BJData file, then validate that file
    let dir = scratch("stdio");
    let (code, _) = jd(
        &["-t", "bjdata", "-", dir.join("stdin.bjd").to_str().unwrap()],
        KINDS.as_bytes(),
    );
    assert_eq!(code, 0);
    let (code, out) = jd(&["-v", dir.join("stdin.bjd").to_str().unwrap()], b"");
    assert_eq!(code, 0);
    assert!(out.contains("ok"), "{out}");

    // a row to standard output as JSON, with a final newline
    let row = dir.join("row3.json");
    std::fs::write(&row, "[1,2,3]").unwrap();
    let (code, out) = jd(&["-t", "json", row.to_str().unwrap(), "-"], b"");
    assert_eq!(code, 0);
    assert!(out.starts_with("[1,2,3]\n"), "{out:?}");

    // -n turns a rectangular list of numbers into an N-D array
    let (code, out) = jd(&["-n", row.to_str().unwrap(), "-"], b"");
    assert_eq!(code, 0);
    assert!(
        out.starts_with("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3]"),
        "{out:?}"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn every_format_goes_and_comes() {
    let dir = scratch("formats");
    let kinds = dir.join("kinds.json");
    std::fs::write(&kinds, KINDS).unwrap();

    for fmt in ["json", "bjdata", "ubjson", "msgpack", "yaml"] {
        let out_path = dir.join(format!("kinds.{fmt}.out"));
        let (code, _) = jd(
            &[
                "-t",
                fmt,
                kinds.to_str().unwrap(),
                out_path.to_str().unwrap(),
            ],
            b"",
        );
        assert_eq!(code, 0, "-t {fmt}");

        // read it back in its own format: the annotated array is still there
        let (code, out) = jd(&["-f", fmt, "-p", out_path.to_str().unwrap()], b"");
        assert_eq!(code, 0, "-f {fmt} -p");
        assert!(out.contains("fort: double array 2x3"), "-f {fmt}: {out}");
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn numeric_arrays_and_indentation() {
    let dir = scratch("numeric");
    let mat = dir.join("mat.json");
    std::fs::write(&mat, "[[1,2,3],[4,5,6]]").unwrap();

    // -n: the list is a 2x3 array
    let (code, out) = jd(&["-n", "-p", mat.to_str().unwrap()], b"");
    assert_eq!(code, 0);
    assert!(out.contains("double array 2x3"), "{out}");

    // without -n it is an array of two arrays
    let (code, out) = jd(&["-p", mat.to_str().unwrap()], b"");
    assert_eq!(code, 0);
    assert!(out.contains("array [2]"), "{out}");

    // -i 2 indents with two spaces; --indent -1 with a tab
    let kinds = dir.join("kinds.json");
    std::fs::write(&kinds, KINDS).unwrap();
    let indent2 = dir.join("indent2.json");
    let (code, _) = jd(
        &[
            "-i",
            "2",
            kinds.to_str().unwrap(),
            indent2.to_str().unwrap(),
        ],
        b"",
    );
    assert_eq!(code, 0);
    let text = std::fs::read_to_string(&indent2).unwrap();
    assert!(text.contains("\n  \"nul\": null"), "-i 2 gave\n{text}");

    let tab = dir.join("tab.json");
    let (code, _) = jd(
        &[
            "--indent",
            "-1",
            kinds.to_str().unwrap(),
            tab.to_str().unwrap(),
        ],
        b"",
    );
    assert_eq!(code, 0);
    let text = std::fs::read_to_string(&tab).unwrap();
    assert!(
        text.contains("\n\t\"nul\": null"),
        "--indent -1 gave\n{text}"
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn compression_chunks_and_the_mmap_table() {
    let dir = scratch("compress");

    // a 40x30 grid of numbers, with a block of constant rows
    let mut rows = String::new();
    for r in 1..=40 {
        let mut row = String::new();
        for c in 1..=30 {
            let x = if r > 30 { 0 } else { (r * 7 + c * 3) % 11 };
            row.push_str(&x.to_string());
            row.push(',');
        }

        row.pop();
        rows.push_str(&format!("[{row}],"));
    }

    rows.pop();
    let grid = dir.join("grid.json");
    std::fs::write(&grid, format!("{{\"grid\":[{rows}],\"name\":\"g\"}}")).unwrap();

    // zlib, shuffled, level 6, every array compressed, tiled, indexed, with a
    // table: the table's first record is "[["
    let grid_bjd = dir.join("grid.bjd");
    let (code, _) = jd(
        &[
            "-n",
            "-z",
            "zlib",
            "-s",
            "-l",
            "6",
            "-m",
            "0",
            "--chunks",
            "8,8",
            "--chunk-index",
            "--chunk-constants",
            "--mmap",
            grid.to_str().unwrap(),
            grid_bjd.to_str().unwrap(),
        ],
        b"",
    );
    assert_eq!(code, 0);
    let head = std::fs::read(&grid_bjd).unwrap();
    assert_eq!(&head[..2], b"[[", "--mmap gave no table first");

    // the chunk index is in the file (raw: the annotation as stored)
    let (code, out) = jd(&["--raw", "-p", grid_bjd.to_str().unwrap()], b"");
    assert_eq!(code, 0);
    assert!(out.contains("_ArrayChunkIndex_"), "{out}");

    // a 1-D chunk list and an auto shape read back as the same array
    for (shape, name) in [("6x5", "grid_x"), ("100", "grid_1d"), ("auto", "grid_auto")] {
        let p = dir.join(format!("{name}.bjd"));
        let (code, _) = jd(
            &[
                "-n",
                "-z",
                "zlib",
                "-m",
                "0",
                "--chunks",
                shape,
                grid.to_str().unwrap(),
                p.to_str().unwrap(),
            ],
            b"",
        );
        assert_eq!(code, 0, "--chunks {shape}");
        let (code, out) = jd(&["-p", p.to_str().unwrap()], b"");
        assert_eq!(code, 0);
        assert!(
            out.contains("grid: double array 40x30"),
            "--chunks {shape}: {out}"
        );
    }

    // a .pmat gets a table by default; --no-mmap does not
    let pmat = dir.join("grid.pmat");
    let (code, _) = jd(
        &[
            "-n",
            "-z",
            "lz4",
            "-m",
            "0",
            grid.to_str().unwrap(),
            pmat.to_str().unwrap(),
        ],
        b"",
    );
    assert_eq!(code, 0);
    let head = std::fs::read(&pmat).unwrap();
    assert_eq!(&head[..2], b"[[", ".pmat has no table");

    let nommap = dir.join("grid_nommap.pmat");
    let (code, _) = jd(
        &[
            "-n",
            "--no-mmap",
            grid.to_str().unwrap(),
            nommap.to_str().unwrap(),
        ],
        b"",
    );
    assert_eq!(code, 0);
    let head = std::fs::read(&nommap).unwrap();
    assert_eq!(head[0], b'{', "--no-mmap still wrote a table");

    // -c: the whole numbers in the smallest integer type
    let compact = dir.join("grid_c.bjd");
    let (code, _) = jd(
        &[
            "-c",
            "--align",
            "16",
            "-n",
            grid.to_str().unwrap(),
            compact.to_str().unwrap(),
        ],
        b"",
    );
    assert_eq!(code, 0);
    let (code, out) = jd(&["-p", compact.to_str().unwrap()], b"");
    assert_eq!(code, 0);
    assert!(out.contains("grid: uint8 array 40x30"), "-c: {out}");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn soa_memory_order_and_raw() {
    let dir = scratch("soa");

    // a list of records, in each SoA layout, read back
    let records = r#"[{"n":7,"s":"a"},{"n":8,"s":"b"},{"n":9,"s":"c"}]"#;
    let recs = dir.join("recs.json");
    std::fs::write(&recs, records).unwrap();

    for mode in ["col", "row", "off"] {
        let out_path = dir.join(format!("soa_{mode}.bjd"));
        let (code, _) = jd(
            &[
                "--soa",
                mode,
                recs.to_str().unwrap(),
                out_path.to_str().unwrap(),
            ],
            b"",
        );
        assert_eq!(code, 0, "--soa {mode}");
        let (code, out) = jd(&["-p", out_path.to_str().unwrap()], b"");
        assert_eq!(code, 0);
        assert!(out.contains("n: double 7"), "--soa {mode}: {out}");
    }

    // --row-major drops the "(column-major)" of a column-major array
    let kinds = dir.join("kinds.json");
    std::fs::write(&kinds, KINDS).unwrap();
    let rm = dir.join("rowmajor.bjd");
    let (code, _) = jd(
        &["--row-major", kinds.to_str().unwrap(), rm.to_str().unwrap()],
        b"",
    );
    assert_eq!(code, 0);
    let (code, out) = jd(&["-p", rm.to_str().unwrap()], b"");
    assert_eq!(code, 0);
    assert!(out.contains("fort: double array 2x3\n"), "{out}");
    assert!(!out.contains("(column-major)"), "{out}");

    // --raw keeps the annotations as an object
    let raw = dir.join("raw.json");
    let (code, _) = jd(
        &["--raw", kinds.to_str().unwrap(), raw.to_str().unwrap()],
        b"",
    );
    assert_eq!(code, 0);
    let (code, out) = jd(&["--raw", "-p", raw.to_str().unwrap()], b"");
    assert_eq!(code, 0);
    assert!(out.contains("fort: object {4}"), "--raw: {out}");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn print_shows_doubles_as_printf_g17_does() {
    // NaN and the infinities (JData's special strings), a negative zero, and values whose
    // decimal point falls outside 10^-4 .. 10^17 (the exponent form)
    let dir = scratch("g17");
    let path = dir.join("nums.json");
    std::fs::write(
        &path,
        r#"{"n":"_NaN_","p":"_Inf_","m":"-_Inf_","z":-0.0,"t":0.00001234,"h":1e20,"q":0.0001,"w":123.5}"#,
    )
    .unwrap();
    let (code, out) = jd(&["-p", path.to_str().unwrap()], b"");
    assert_eq!(code, 0, "{out}");
    for re in [
        "n: double nan",
        "p: double inf",
        "m: double -inf",
        "z: double -0",
        "t: double 1.234e-05",
        "h: double 1e+20",
        "q: double 0.0001",
        "w: double 123.5",
    ] {
        assert!(out.contains(re), "--print has no '{re}':\n{out}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
