// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The JData annotations of a parsed tree: which nodes the gateway decodes natively
//! (`plain_annotation` + `annotated`), the decode itself (`decode_tree`, JData decoding
//! column-major as the gateway asks), and the `needdecode` rules around them — a node
//! the native decoder refuses keeps its annotation and sets the flag, as does any
//! `_..._` member the conversion meets (the gateway's `jdata_keyword`).
//!
//! The decoded nodes are replaced in the tree, and their paths come back too: the
//! gateway's `list` classifies an item by the value it parsed (`is_object`), not by
//! what the decode left, so the conversion needs to know which nodes were annotations.

use jdai::value::Value;
use std::collections::HashMap;

/// The keys `plain_annotation` accepts (the gateway's `plain_annotation`).
const ANNOTATION_KEYS: [&str; 15] = [
    "_ArrayType_",
    "_ArraySize_",
    "_ArrayData_",
    "_ArrayZipType_",
    "_ArrayZipSize_",
    "_ArrayZipData_",
    "_ArrayIsComplex_",
    "_ArrayIsSparse_",
    "_ArrayOrder_",
    "_ArrayShuffle_",
    "_ArrayZipEndian_",
    "_ArrayZipLevel_",
    "_ArrayZipOptions_",
    "_ArrayChunks_",
    "_ByteStream_",
];

/// Whether every member of an object is a JData array annotation, with the `x0x5F`
/// and `x_` prefixes jsonlab's struct names sometimes carry stripped (the gateway's
/// `plain_annotation`).
pub fn plain_annotation(v: &Value) -> bool {
    let Ok(pairs) = v.as_object() else {
        return false;
    };

    for (k, _) in pairs {
        let mut n: &[u8] = k.as_bytes();

        if n.starts_with(b"x0x5F") {
            n = &n[5..];
        } else if n.len() > 1 && n[0] == b'x' && n[1] == b'_' {
            n = &n[1..];
        }

        let name = String::from_utf8_lossy(n);

        if !ANNOTATION_KEYS.contains(&name.as_ref()) {
            return false;
        }
    }

    true
}

/// Collect the annotated nodes of a tree with their paths (the gateway's `annotated`):
/// the nodes jdai would decode and `plain_annotation` accepts, without descending into
/// them; other objects and lists are walked in order. A path is the sequence of member
/// (object) or element (list) indices from the root.
pub fn collect_annotated<'a>(
    v: &'a Value,
    path: &mut Vec<u32>,
    out: &mut Vec<(Vec<u32>, &'a Value)>,
) {
    if jdai::jdata::is_annotated(v) && plain_annotation(v) {
        out.push((path.clone(), v));
    } else if let Ok(pairs) = v.as_object() {
        for (i, (_, x)) in pairs.iter().enumerate() {
            path.push(i as u32);
            collect_annotated(x, path, out);
            path.pop();
        }
    } else if let Ok(items) = v.as_array() {
        for (i, x) in items.iter().enumerate() {
            path.push(i as u32);
            collect_annotated(x, path, out);
            path.pop();
        }
    }
}

/// The tree with its annotated arrays decoded natively (column-major, as the gateway
/// decodes them before converting), whether any annotation the decoder refuses remains
/// (`needdecode`), and the paths of the nodes the decoder decoded. A refused node keeps
/// its annotation; the caller runs jsonlab's `jdatadecode` on it then.
///
/// # Errors
///
/// When the native decoder refuses an annotation outright — the gateway raises
/// `jdai:unsupported` there, and jsonlab's `.m` code takes the input over.
pub fn decode_tree(v: &Value, jdata_decode: bool) -> Result<(Value, bool, Vec<Vec<u32>>), String> {
    let mut collected: Vec<(Vec<u32>, &Value)> = Vec::new();

    if jdata_decode {
        collect_annotated(v, &mut Vec::new(), &mut collected);
    }

    if collected.is_empty() {
        return Ok((v.clone(), false, Vec::new()));
    }

    let nodes: Vec<&Value> = collected.iter().map(|(_, n)| *n).collect();
    let (outs, oks) = jdai::jdata::decode_many(
        &nodes,
        &jdai::jdata::DecodeOptions {
            order: jdai::jdata::OrderMode::ColMajor,
            ..Default::default()
        },
    )
    .map_err(|e| format!("an annotation the native decoder refuses: {e}"))?;

    let mut repl: HashMap<Vec<u32>, Value> = HashMap::new();
    let mut decoded: Vec<Vec<u32>> = Vec::new();
    let mut needdecode = false;

    for (k, (path, _)) in collected.iter().enumerate() {
        if oks[k] {
            repl.insert(path.clone(), outs[k].clone());
            decoded.push(path.clone());
        } else {
            needdecode = true;
        }
    }

    Ok((rewrite(v, &mut Vec::new(), &repl), needdecode, decoded))
}

/// The tree with the nodes at the paths in `repl` replaced by their decoded values;
/// the walk stops at a replaced node, as the collection did.
fn rewrite(v: &Value, path: &mut Vec<u32>, repl: &HashMap<Vec<u32>, Value>) -> Value {
    if let Some(x) = repl.get(path) {
        return x.clone();
    }

    match v {
        Value::Array(items) => Value::list(
            items
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    path.push(i as u32);
                    let r = rewrite(x, path, repl);
                    path.pop();
                    r
                })
                .collect(),
        ),
        Value::Object(pairs) => Value::map(
            pairs
                .iter()
                .enumerate()
                .map(|(i, (k, x))| {
                    path.push(i as u32);
                    let r = rewrite(x, path, repl);
                    path.pop();
                    (k.clone(), r)
                })
                .collect(),
        ),
        _ => v.clone(),
    }
}

/// Whether a member name is a JData keyword (`_..._`, or `x0x5F_..._`): the gateway
/// sets `needdecode` when an object carries one that is not a decoded annotation.
pub fn jdata_keyword(k: &[u8]) -> bool {
    (k.len() > 2 && k[0] == b'_' && k[k.len() - 1] == b'_') || k.starts_with(b"x0x5F_")
}
