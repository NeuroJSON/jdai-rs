// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The codec fixtures of `tests/reference/`, the same streams the C++
//! `test_codec.cpp` checks: streams from CPython's zlib/gzip, the zstd command
//! line tool, xz-utils/lzip and the holder's zmat toolbox. Every stream must
//! decompress to its input, and the base64 streams must come out byte for
//! byte. The xz-utils part runs now that lzma and xz are in the build; its
//! `.lz` (lzip) stream is checked only when lzip is, which this build has not
//! carried yet.

use jdai_codecs::{base64, streams, zmat, zstd_decompress};
use std::fs;
use std::path::{Path, PathBuf};

/// The six payload cases, as in the C++ test; every fixture directory holds
/// one stream set per case (plus `members`, the two-gzip-member file).
const KCASES: [&str; 6] = ["empty", "one", "text", "random", "runs", "mixed"];

fn refdir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/reference")
}

fn read_file(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|e| panic!("reading {}: {}", path.display(), e))
}

fn py(name: &str) -> PathBuf {
    refdir().join("python-zlib/codec").join(name)
}

fn zm(name: &str) -> PathBuf {
    refdir().join("zmat/codec").join(name)
}

fn input(name: &str) -> Vec<u8> {
    read_file(&py(&format!("{}.in", name)))
}

/// The zlib streams at levels 0..9 and the gzip streams inflate to the input,
/// and a gzip file of several members inflates to the concatenation.
#[test]
fn the_zlib_and_gzip_reference_streams_inflate() {
    let mut checked = 0;

    for name in KCASES {
        let data = input(name);

        for level in [0, 1, 6, 9] {
            let z = read_file(&py(&format!("{}.zlib-{}", name, level)));
            let back = streams::zlib_decompress(&z, 0)
                .unwrap_or_else(|e| panic!("inflating {} zlib-{}: {}", name, level, e));
            assert_eq!(back, data, "{} zlib-{} inflates differently", name, level);
            checked += 1;
        }

        let g = read_file(&py(&format!("{}.gz", name)));
        let back = streams::gzip_decompress(&g, 0)
            .unwrap_or_else(|e| panic!("inflating {}.gz: {}", name, e));
        assert_eq!(back, data, "{}.gz inflates differently", name);
        checked += 1;
    }

    // a gzip file of several members
    let m = read_file(&py("members.gz"));
    let back = streams::gzip_decompress(&m, 0).unwrap_or_else(|e| panic!("members.gz: {}", e));
    assert_eq!(back, input("members"), "members.gz inflates differently");
    assert_eq!(checked, 30, "the C++ test checks exactly 30 streams here");
}

/// The zmat method table: every stream the holder's zmat wrote inflates to the
/// input through `zmat::decompress`, and every base64 stream comes out byte
/// for byte from `base64::encode` and decodes back.
#[test]
fn the_zmat_method_table_matches_the_reference_streams() {
    const METHODS: [&str; 8] = ["zlib", "gzip", "lz4", "lz4hc", "lzma", "lzip", "xz", "zstd"];
    let mut checked = 0;
    let mut all = true;

    for name in KCASES {
        let data = input(name);

        for m in METHODS {
            if !zmat::has_method(m) {
                all = false; // a codec this build leaves out (lzip)
                continue;
            }

            let p = zm(&format!("{}.{}", name, m));
            if !p.exists() {
                continue; // zmat refuses some inputs (refused.txt)
            }

            let s = read_file(&p);
            let o = zmat::Options {
                expected: data.len(),
                ..Default::default()
            };

            if m == "xz" {
                // the holder's zmat writes .xz with a corrupt stream-header
                // checksum; the xz tool, liblzma and the C++ build all reject
                // them (test_codec.cpp expects the throw), so a zmat .xz must
                // fail to decompress here too
                assert!(
                    zmat::decompress(m, &s, &o).is_err(),
                    "{}.xz should be rejected (corrupt stream-header checksum)",
                    name
                );
                continue;
            }

            let back = zmat::decompress(m, &s, &o)
                .unwrap_or_else(|e| panic!("decompressing {} with {}: {}", name, m, e));
            assert_eq!(back, data, "{}.{} decompresses differently", name, m);
            checked += 1;
        }

        for mode in 1..=3 {
            let p = zm(&format!("{}.base64-{}", name, mode));
            if !p.exists() {
                continue;
            }

            let want = read_file(&p);
            assert_eq!(
                base64::encode(&data, mode),
                want,
                "{}.base64-{} is not what the holder's zmat wrote",
                name,
                mode
            );
            let back = base64::decode(&want)
                .unwrap_or_else(|e| panic!("decoding {}.base64-{}: {}", name, mode, e));
            assert_eq!(back, data, "{}.base64-{} decodes differently", name, mode);
            checked += 1;
        }
    }

    // the C++ bar: 50 streams when every method is in the build, 20 otherwise
    let bar = if all { 50 } else { 20 };
    assert!(
        checked >= bar,
        "only {} of the {} zmat reference streams checked",
        checked,
        bar
    );
    eprintln!("{} zmat reference streams checked", checked);
}

/// The zstd command-line streams at levels 1, 3, 19 and 22, without a
/// checksum and with long-distance matching, inflate to the input; the two
/// frames around a skippable frame inflate to the doubled input.
#[test]
fn the_zstd_reference_streams_inflate() {
    const KINDS: [&str; 6] = ["l1", "l3", "l19", "l22", "nocheck", "long"];
    let mut checked = 0;

    for name in KCASES {
        let data = input(name);

        for k in KINDS {
            let p = refdir()
                .join("zstd/codec")
                .join(format!("{}.{}.zst", name, k));
            let z = read_file(&p);
            let back = zstd_decompress(&z, 0)
                .unwrap_or_else(|e| panic!("inflating {} {}: {}", name, k, e));
            assert_eq!(back, data, "{}.{}.zst inflates differently", name, k);
            checked += 1;
        }
    }

    // two frames around a skippable frame
    let mixed = input("mixed");
    let mut both = mixed.clone();
    both.extend_from_slice(&mixed);
    let multi = read_file(&refdir().join("zstd/codec/multi.zst"));
    let back = zstd_decompress(&multi, 0).unwrap_or_else(|e| panic!("multi.zst: {}", e));
    assert_eq!(back, both, "multi.zst inflates differently");
    assert_eq!(checked, 36, "the C++ test checks exactly 36 streams here");
}

/// The xz-utils streams (.xz, .lzma, .lz) inflate to the input; skipped until
/// the xz codec lands in the build, as in the C++ test. The `.lz` (lzip) stream
/// is checked only when lzip is in the build — this build carries xz and lzma
/// but not lzip yet, so it checks the two it has.
#[test]
fn the_xz_utils_reference_streams_inflate() {
    if !zmat::has_method("xz") {
        eprintln!("  (skipped: xz is not in this build)");
        return;
    }

    let lzip = zmat::has_method("lzip");
    let mut checked = 0;

    for name in KCASES {
        let data = input(name);
        if data.is_empty() {
            continue;
        }

        let base = refdir().join("xz-utils/codec").join(name);
        let x = read_file(&base.with_extension("xz"));
        let back = zmat::decompress("xz", &x, &zmat::Options::default())
            .unwrap_or_else(|e| panic!("{}.xz: {}", name, e));
        assert_eq!(back, data, "{}.xz inflates differently", name);
        checked += 1;

        let a = read_file(&base.with_extension("lzma"));
        let back = zmat::decompress("lzma", &a, &zmat::Options::default())
            .unwrap_or_else(|e| panic!("{}.lzma: {}", name, e));
        assert_eq!(back, data, "{}.lzma inflates differently", name);
        checked += 1;

        if lzip {
            let l = read_file(&base.with_extension("lz"));
            let back = zmat::decompress("lzip", &l, &zmat::Options::default())
                .unwrap_or_else(|e| panic!("{}.lz: {}", name, e));
            assert_eq!(back, data, "{}.lz inflates differently", name);
            checked += 1;
        }
    }

    // the C++ test checks 15 streams here (xz, lzma and lzip for each of the five
    // non-empty cases); without lzip in the build, the ten it can check
    let want = if lzip { 15 } else { 10 };
    assert_eq!(checked, want, "the xz-utils reference streams checked");
}

/// Streams with flush points inflate the same in parallel as one after another: with sync
/// flushes the later parts refer back across them, so a candidate segment cannot be inflated
/// alone and the inflater goes on from the previous part with its history; with full flushes
/// each segment stands alone. Both also with a size limit, and into a buffer.
#[test]
fn streams_with_flush_points_inflate_in_parallel() {
    // (this binary's other tests are not affected beyond their speed)
    let old = streams::set_parallel_inflate_min(1);

    for name in ["syncflush", "fullflush"] {
        let data = input(name);
        let z = read_file(&py(&format!("{}.zlib-6", name)));
        let back = streams::zlib_decompress(&z, 0).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(back, data, "{name} inflates differently in parallel");
        let pieces = streams::inflate_pieces(&z[2..], 0, 0).unwrap();
        assert_eq!(pieces.total(), data.len(), "{name}");
        assert_eq!(pieces.parts().concat(), data, "{name}");
        assert_eq!(pieces.sums().len(), pieces.parts().len());
        assert!(pieces.consumed() > 0 && pieces.consumed() <= z.len() - 2);
        assert!(
            streams::zlib_decompress(&z, data.len() - 1).is_err(),
            "{name}"
        );
        let mut dst = vec![0u8; data.len()];
        assert!(
            streams::zlib_decompress_into(&z, &mut dst, 0).unwrap(),
            "{name}"
        );
        assert_eq!(dst, data);
        // a damaged trailer is caught
        let mut bad = z.clone();
        let n = bad.len();
        bad[n - 1] ^= 1;
        assert!(streams::zlib_decompress(&bad, 0).is_err(), "{name}");
    }

    streams::set_parallel_inflate_min(old);
}
