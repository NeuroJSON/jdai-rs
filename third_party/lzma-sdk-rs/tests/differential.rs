//! Offline gold-vector differential ("Method B" in
//! `docs/comparing-against-the-c-oracle.md`): assert `encode == <bytes the C
//! `LzmaEnc_MemEncode` produced>` without needing a C toolchain on the test
//! machine.
//!
//! [`differential_against_gold`] is `#[ignore]` because the gold vectors are not
//! committed by default. Generate them with the C reference (see the doc and
//! `tests/gold/README.md`), drop the `.in`/`.lzma` pairs into `tests/gold/`, then:
//!
//! ```text
//! cargo test --test differential -- --ignored
//! ```
//!
//! The always-on test guards the public `decoder_props` derivation across the API
//! boundary.

use std::fs;
use std::path::{Path, PathBuf};

use lzma_sdk_rs::LzmaProps;

fn gold_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("gold")
}

/// One gold case: input file, expected raw stream, and the props used to produce
/// it. Parsed from `tests/gold/manifest.tsv` (`name<TAB>level<TAB>reduce_size`).
struct GoldCase {
    name: String,
    props: LzmaProps,
}

fn load_manifest() -> Vec<GoldCase> {
    let manifest = gold_dir().join("manifest.tsv");
    let Ok(text) = fs::read_to_string(&manifest) else {
        return Vec::new();
    };
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|line| {
            let mut cols = line.split('\t');
            let name = cols.next()?.to_string();
            let level: u32 = cols.next()?.parse().ok()?;
            let reduce: u32 = cols.next()?.parse().ok()?;
            Some(GoldCase {
                name,
                props: LzmaProps::for_level(level, reduce),
            })
        })
        .collect()
}

#[test]
#[ignore = "requires committed gold vectors; see docs/comparing-against-the-c-oracle.md"]
fn differential_against_gold() {
    let cases = load_manifest();
    if cases.is_empty() {
        eprintln!(
            "no gold vectors found in {} — see tests/gold/README.md to generate them",
            gold_dir().display()
        );
        return;
    }

    for case in cases {
        let input = fs::read(gold_dir().join(format!("{}.in", case.name)))
            .unwrap_or_else(|e| panic!("read {}.in: {e}", case.name));
        let expected = fs::read(gold_dir().join(format!("{}.lzma", case.name)))
            .unwrap_or_else(|e| panic!("read {}.lzma: {e}", case.name));

        let got = lzma_sdk_rs::encode(&input, &case.props);
        assert_eq!(
            got,
            expected,
            "encode mismatch for gold case '{}' ({} bytes in)",
            case.name,
            input.len()
        );

        // Round-trip the encoder's own output through the ported decoder. The
        // decoder is only exported across the crate boundary with the `decode`
        // feature (`cfg(test)` does not reach an integration-test crate), so run
        // this with `--features decode` to exercise it.
        #[cfg(feature = "decode")]
        {
            let decoded = lzma_sdk_rs::decode_raw(&got, &case.props.decoder_props(), input.len())
                .expect("the encoder's own output decodes");
            assert_eq!(
                decoded, input,
                "round-trip mismatch for gold case '{}'",
                case.name
            );
        }
    }
}

#[test]
fn public_decoder_props_matches_sdk() {
    // The 5 decoder-props bytes are already byte-exact; this guards the public
    // re-exports and the aligned-dictionary derivation across the API boundary.
    let props = LzmaProps::chd_for_hunk(19584);
    assert_eq!(
        lzma_sdk_rs::decoder_props(&props),
        [0x5D, 0x00, 0x60, 0x00, 0x00],
        "19584-byte hunk must encode an aligned dict of 24576"
    );
}
