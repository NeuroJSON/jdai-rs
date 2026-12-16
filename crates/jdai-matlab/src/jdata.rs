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

/// The values the JData decoder left, by the path of the annotation node they
/// decoded (the gateway's `decoded` map).
pub type DecodedMap = HashMap<Vec<u32>, Value>;

/// What [`decode_tree_keep`] decoded: whether an annotation the decoder refuses
/// remains (`needdecode`), the paths of the decoded nodes, and their values.
pub struct Decoded {
    pub needdecode: bool,
    pub paths: Vec<Vec<u32>>,
    pub map: DecodedMap,
}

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
    let (v, d) = decode_tree_keep(v, jdata_decode)?;
    Ok((rewrite(&v, &mut Vec::new(), &d.map), d.needdecode, d.paths))
}

/// The tree with its annotated arrays decoded, the tree itself **kept as it was**:
/// the gateway decodes into a side map and `object` checks it while converting, so
/// the fast paths (loadjson's list scan) still see the annotation objects. Returns
/// the tree, whether any annotation the decoder refuses remains (`needdecode`), the
/// paths of the decoded nodes, and the decoded values by path.
///
/// # Errors
///
/// When the native decoder refuses an annotation outright — the gateway raises
/// `jdai:unsupported` there, and jsonlab's `.m` code takes the input over.
pub fn decode_tree_keep(v: &Value, jdata_decode: bool) -> Result<(Value, Decoded), String> {
    let mut collected: Vec<(Vec<u32>, &Value)> = Vec::new();

    if jdata_decode {
        collect_annotated(v, &mut Vec::new(), &mut collected);
    }

    if collected.is_empty() {
        return Ok((
            v.clone(),
            Decoded {
                needdecode: false,
                paths: Vec::new(),
                map: HashMap::new(),
            },
        ));
    }

    let nodes: Vec<&Value> = collected.iter().map(|(_, n)| *n).collect();
    // The decoder leaves the arrays in their stored order: a compressed array
    // then inflates straight into its result (the decoder's `direct` path, no
    // intermediate buffer), and the conversion transposes each array into the
    // arena once, as it writes it — where a ColMajor request here would have
    // the decoder transpose every array into a buffer of its own first.
    let (outs, oks) = jdai::jdata::decode_many(
        &nodes,
        &jdai::jdata::DecodeOptions {
            order: jdai::jdata::OrderMode::Keep,
            ..Default::default()
        },
    )
    .map_err(|_| "an annotation the native decoder refuses".to_string())?;

    let mut repl: DecodedMap = HashMap::new();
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

    Ok((
        v.clone(),
        Decoded {
            needdecode,
            paths: decoded,
            map: repl,
        },
    ))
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
                .items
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

#[cfg(test)]
mod dbg_sparse {
    use jdai::value::Value;

    #[test]
    fn dbg_sparsecol() {
        let s = r#"{"_ArrayType_":"double","_ArraySize_":[4,1],"_ArrayIsSparse_":true,"_ArrayData_":[[2,4],[2,3]]}"#;
        let v: Value = jdai::json::parse_bytes(s.as_bytes(), &Default::default()).unwrap();
        let (out, ok) = jdai::jdata::decode_many(
            &[&v],
            &jdai::jdata::DecodeOptions {
                order: jdai::jdata::OrderMode::ColMajor,
                ..Default::default()
            },
        )
        .unwrap();
        println!("ok={:?} out={:?}", ok, out);
        println!("sparse_view={:?}", jdai::jdata::sparse_view(&v));
    }
}
