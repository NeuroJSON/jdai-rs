// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The JSON-Mmap table of a load: the locators the parsers scan (jdai's
//! [`MmapTable`](jdai::mmap::MmapTable)), the entries loadbj/loadjson list (the
//! gateway's `load_binary`/`load_json` root handling and `mmap_keep`), and the node
//! tree the shim materialises into the table cell (the gateway's `mmap_cell`).

use crate::node::{Arena, Node, JD_CELL, JD_CL_DOUBLE, JD_NDARRAY};
use jdai::mmap::{MmapEntry, MmapTable};
use jdai::value::Value;

/// The entries loadbj lists (the gateway's `load_binary`): the roots that are
/// containers, with their subtrees; a scalar root (its first byte neither `{` nor
/// `[`) drops its whole subtree, and a root carries `fields` 2. The `skip` flag
/// carries across entries, as the gateway's loop does.
pub fn bj_entries(table: &MmapTable, bytes: &[u8]) -> Vec<MmapEntry> {
    let mut es = Vec::new();
    let mut skip = false;

    for e in &table.entries {
        let mut e = e.clone();
        // a root: a path with no member/item step (the gateway's find_first_of(".["))
        let root = !e.path.as_bytes().iter().any(|&c| c == b'.' || c == b'[');

        if root {
            let c = bytes.get((e.start - 1) as usize).copied().unwrap_or(b'{');
            skip = c != b'{' && c != b'[';
            e.fields = 2;
        }

        if !skip {
            es.push(e);
        }
    }

    es
}

/// The entries of a full table (in document order, from `in[k]`) that loadjson
/// gives (the gateway's `mmap_keep`): the members and items of the subtrees it
/// reads item by item; a list it reads as one block (`block_list`) drops its whole
/// subtree of entries.
pub fn mmap_keep(
    v: &Value,
    depth: i32,
    m: &crate::jsonconv::Mode,
    inp: &[MmapEntry],
    k: &mut usize,
    out: &mut Vec<MmapEntry>,
) {
    if let Ok(pairs) = v.as_object() {
        for (_, x) in pairs {
            if *k < inp.len() {
                out.push(inp[*k].clone());
                *k += 1;
            }
            mmap_keep(x, depth, m, inp, k, out);
        }
    } else if let Ok(items) = v.as_array() {
        if crate::jsonconv::block_list(v, depth + 1, m) {
            *k += mmap_count(v);
            return;
        }

        for x in items {
            if *k < inp.len() {
                out.push(inp[*k].clone());
                *k += 1;
            }
            mmap_keep(x, depth + 1, m, inp, k, out);
        }
    }
}

/// The entries (members and items) a subtree has in a full JSON-Mmap table (the
/// gateway's `mmap_count`).
pub fn mmap_count(v: &Value) -> usize {
    let mut n = 0;

    if let Ok(pairs) = v.as_object() {
        for (_, x) in pairs {
            n += 1 + mmap_count(x);
        }
    } else if let Ok(items) = v.as_array() {
        for x in items {
            n += 1 + mmap_count(x);
        }
    }

    n
}

/// The entries loadjson lists (the gateway's `load_json`): each root's own entry,
/// then the entries of the subtrees loadjson reads item by item. The roots carry
/// `fields` 3 (loadjson.m reports the white space before a root); the scan's own
/// root entries are already in the table, in document order.
pub fn json_keep(docs: &[Value], table: &MmapTable, m: &crate::jsonconv::Mode) -> Vec<MmapEntry> {
    let mut es = Vec::new();
    let mut k = 0usize;

    for d in docs {
        if k >= table.entries.len() {
            break;
        }
        es.push(table.entries[k].clone());
        k += 1;
        mmap_keep(d, 0, m, &table.entries, &mut k, &mut es);
    }

    // the gateway sets the roots' fields to 3 (loadjson.m measures the white space
    // before a root); the scan leaves it 2 when there is none
    for e in &mut es {
        let root = !e.path.as_bytes().iter().any(|&c| c == b'.' || c == b'[');
        if root {
            e.fields = 3;
        }
    }

    es
}

/// The table as the node tree the shim materialises (the gateway's `mmap_cell`,
/// `three` false): a 1 x n cell of the entries, each a 1 x 2 cell { the path as
/// text, [start, length(, before)] }.
pub fn table_node(es: &[MmapEntry], a: &mut Arena, m: &crate::jsonconv::Mode) -> i32 {
    let mut pairs: Vec<i32> = Vec::with_capacity(es.len());

    for e in es {
        let nf = if e.fields >= 3 && e.before != 0 { 3 } else { 2 };
        let path = crate::jsonconv::text_node(e.path.as_bytes(), a, m);

        let mut data: Vec<u8> = Vec::with_capacity(nf * 8);
        data.extend_from_slice(&(e.start as f64).to_le_bytes());
        data.extend_from_slice(&(e.length as f64).to_le_bytes());
        if nf > 2 {
            data.extend_from_slice(&(e.before as f64).to_le_bytes());
        }

        let (off, len) = a.add_bytes(&data);
        let dims_off = a.add_u32s(&[1, nf as u32]);
        let loc = a.push(Node {
            kind: JD_NDARRAY,
            cls: JD_CL_DOUBLE,
            off,
            len,
            dims_off,
            ndims: 2,
            ..Default::default()
        });

        let cfirst = a.add_i32s(&[path, loc]);
        pairs.push(a.push(Node {
            kind: JD_CELL,
            first: cfirst,
            count: 2,
            ..Default::default()
        }));
    }

    let first = a.add_i32s(&pairs);
    a.push(Node {
        kind: JD_CELL,
        first,
        count: pairs.len() as i32,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bj_root_scalar_drops_subtree() {
        let mut table = MmapTable::default();
        table.entries.push(MmapEntry {
            path: jdai::value::Key::from("$"),
            start: 1,
            length: 3,
            ..Default::default()
        });
        table.entries.push(MmapEntry {
            path: jdai::value::Key::from("$.a"),
            start: 2,
            length: 1,
            ..Default::default()
        });

        // a scalar root (a digit): the whole table drops
        assert!(bj_entries(&table, b"123").is_empty());
        // a container root: both entries stay, the root with fields 2
        let es = bj_entries(&table, b"{...}");
        assert_eq!(es.len(), 2);
        assert_eq!(es[0].fields, 2);
    }

    #[test]
    fn table_node_shapes() {
        let mut table = MmapTable::default();
        table.entries.push(MmapEntry {
            path: jdai::value::Key::from("$.a"),
            start: 5,
            length: 7,
            before: 2,
            fields: 3,
            ..Default::default()
        });
        let mut arena = Arena::new();
        let m = crate::jsonconv::Mode::new(true, true, 1, true);
        let idx = table_node(&table.entries, &mut arena, &m);
        let root = &arena.nodes[idx as usize];
        assert_eq!(root.kind, JD_CELL);
        assert_eq!(root.count, 1);
    }
}
