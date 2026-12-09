// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The labelac goldens: streams the C++ jdai's `labelac_compress` and
//! `slabelac_compress` wrote (`tests/reference/labelac`, from a build of
//! `src/labelac.cpp`), with their inputs. This port must write the very same
//! bytes and read them back to the input.

use jdai_codecs::labelac::{
    labelac_compress, labelac_decompress, slabelac_compress, slabelac_decompress,
};
use std::fs;
use std::path::PathBuf;

fn refdir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/labelac")
}

fn file(name: &str) -> Vec<u8> {
    fs::read(refdir().join(name)).unwrap_or_else(|e| panic!("reading {name}: {e}"))
}

/// (name, element size, nx, ny), as the goldens were made
const CASES: [(&str, usize, u64, u64); 5] = [
    ("three_d_u32", 4, 8, 4),
    ("row_bytes", 1, 500, 1),
    ("u16_labels", 2, 8, 2),
    ("sparse_u64", 8, 8, 8),
    ("two_regions_u8", 1, 16, 8),
];

#[test]
fn the_streams_are_byte_identical_with_the_cpp() {
    if !refdir().is_dir() {
        eprintln!(
            "{} missing; skipping the C++ labelac cross-validation \
             (copy tests/reference/labelac from a jdai build)",
            refdir().display()
        );
        return;
    }
    for &(name, es, nx, ny) in &CASES {
        let input = file(&format!("{name}.in"));

        let c = labelac_compress(&input, es, nx, ny).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(c, file(&format!("{name}.lab")), "{name}: labelac differs");
        assert_eq!(
            labelac_decompress(&c, 0).unwrap_or_else(|e| panic!("{name}: {e}")),
            input,
            "{name}: labelac does not read back"
        );

        let c = slabelac_compress(&input, es, nx, ny).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(c, file(&format!("{name}.slab")), "{name}: slabelac differs");
        assert_eq!(
            slabelac_decompress(&c, 0).unwrap_or_else(|e| panic!("{name}: {e}")),
            input,
            "{name}: slabelac does not read back"
        );

        // and each reads the other's streams (labelac takes version 2 as well)
        assert_eq!(
            labelac_decompress(&file(&format!("{name}.slab")), 0).unwrap(),
            input
        );
    }
}
