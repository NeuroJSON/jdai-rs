// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The pure-Rust `.xz` against xz-utils, both ways: every stream this writes
//! must decompress with the `xz` tool, and every stream the tool writes (each
//! check, presets 0 to 9 and extreme, several blocks, sizes in the block
//! headers, the delta filter, concatenated streams with padding) must
//! decompress here. Skipped where `xz` is not installed.

use std::io::Write;
use std::process::{Command, Stdio};

use jdai_codecs::{xz_compress, xz_decompress};

/// Run `xz` with `args` on `input`; `None` when the tool is not there.
fn xz(args: &[&str], input: &[u8]) -> Option<Vec<u8>> {
    let mut child = Command::new("xz")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdin = child.stdin.take().expect("a pipe");
    let data = input.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&data);
    });
    let out = child.wait_with_output().expect("xz runs");
    writer.join().expect("the writer finishes");
    assert!(out.status.success(), "xz {args:?} failed");
    Some(out.stdout)
}

fn have_xz() -> bool {
    let found = Command::new("xz")
        .arg("--version")
        .stdout(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !found {
        eprintln!("xz is not installed: skipped");
    }
    found
}

/// A deterministic pseudo-random byte source (xorshift).
fn noise(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

/// Inputs of every kind: empty, tiny, text past one 2 MiB LZMA2 chunk, noise
/// (stored chunks), and a mix whose matches reach across stored chunks.
fn samples() -> Vec<(&'static str, Vec<u8>)> {
    let mut text = Vec::new();
    for i in 0..300_000u32 {
        text.extend_from_slice(format!("{} {} ", i, i % 97).as_bytes());
    }
    let mut mixed = noise(150_000, 3);
    let again = mixed[10_000..90_000].to_vec();
    mixed.extend_from_slice(&again);
    mixed.extend_from_slice(&b"0123456789abcdef".repeat(20_000));
    let floats: Vec<u8> = (0..200_000u32)
        .flat_map(|i| (i as f32 * 0.25).to_le_bytes())
        .collect();
    vec![
        ("empty", Vec::new()),
        ("one", vec![b'x']),
        ("short", b"hello, hello, hello xz".to_vec()),
        ("text", text),
        ("noise", noise(300_000, 9)),
        ("mixed", mixed),
        ("floats", floats),
    ]
}

#[test]
fn what_this_writes_the_xz_tool_reads() {
    if !have_xz() {
        return;
    }
    for (name, data) in samples() {
        for level in [1, 6, 9] {
            let c = xz_compress(&data, level).expect("it compresses");
            let back = xz(&["-dc"], &c).expect("xz is here");
            assert_eq!(back, data, "{name} at level {level}");
            // and the tool's own integrity test
            xz(&["-t"], &c);
        }
    }
}

#[test]
fn what_the_xz_tool_writes_this_reads() {
    if !have_xz() {
        return;
    }
    let options: &[&[&str]] = &[
        &["-zc", "-0"],
        &["-zc", "-6"],
        &["-zc", "-9e"],
        &["-zc", "--check=none"],
        &["-zc", "--check=crc32"],
        &["-zc", "--check=crc64"],
        &["-zc", "--check=sha256"],
        // several blocks, then several with their sizes in the block headers
        &["-zc", "--block-size=100000"],
        &["-zc", "-T2", "--block-size=300000"],
        // the delta filter before LZMA2
        &["-zc", "--delta=dist=4", "--lzma2=preset=6"],
        &["-zc", "--lzma2=preset=6,lc=0,lp=2,pb=0"],
    ];
    for (name, data) in samples() {
        for args in options {
            let c = xz(args, &data).expect("xz is here");
            let back = xz_decompress(&c, 0).unwrap_or_else(|e| panic!("{name} {args:?}: {e}"));
            assert_eq!(back, data, "{name} {args:?}");
        }
    }
}

#[test]
fn concatenated_streams_and_padding() {
    if !have_xz() {
        return;
    }
    let a = b"first stream ".repeat(100);
    let b = b"second stream ".repeat(100);
    let mut joined = xz(&["-zc"], &a).expect("xz is here");
    joined.extend_from_slice(&[0; 8]);
    joined.extend_from_slice(&xz_compress(&b, 6).expect("it compresses"));
    joined.extend_from_slice(&[0; 4]);
    let back = xz_decompress(&joined, 0).expect("it decompresses");
    assert_eq!(back, [a.clone(), b].concat());
    // the tool reads the same file
    xz(&["-t"], &joined);

    // padding that is not a multiple of four is an error, as in xz
    let mut odd = xz(&["-zc"], &a).expect("xz is here");
    odd.extend_from_slice(&[0; 3]);
    assert!(xz_decompress(&odd, 0).is_err());
}

#[test]
fn bcj_filters_are_refused_not_misread() {
    if !have_xz() {
        return;
    }
    let data = noise(10_000, 5);
    let c = xz(&["-zc", "--x86", "--lzma2"], &data).expect("xz is here");
    let e = xz_decompress(&c, 0).expect_err("x86 BCJ is not read");
    assert!(e.to_string().contains("unsupported filter"), "{e}");
}

#[test]
fn damage_anywhere_is_an_error() {
    let data = b"the quick brown fox jumps over the lazy dog ".repeat(300);
    let c = xz_compress(&data, 6).expect("it compresses");
    for i in 0..c.len() {
        let mut bad = c.clone();
        bad[i] ^= 0x01;
        assert!(
            xz_decompress(&bad, 0).is_err(),
            "a flipped bit at {i} went unseen"
        );
    }
    for cut in 0..c.len() {
        assert!(xz_decompress(&c[..cut], 0).is_err(), "cut at {cut}");
    }
}
