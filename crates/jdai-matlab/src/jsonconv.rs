// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The json-mode conversion: the Rust port of the json half of jdi's
//! `bindings/matlab/jdai_mex.cpp` `Converter` — `json_list` and the machinery behind it
//! (the fast-array scan, the eval'd cell literal and its cell2mat, loadjson's join and
//! the struct-array join, the big-integer unification) — for loadjson.
//!
//! It mirrors the gateway decision for decision: a flat list of numbers is sscanf's row,
//! a uniform N-D block is reshape's array, a list loadjson would eval becomes the eval'd
//! cell (then cell2mat'd item by item), and the rest goes item by item and joins when
//! loadjson's join takes it. The node tree is the intermediate: every mxArray the gateway
//! builds is a node here, and the shim materialises them.

use crate::convert::{
    class_elem_size, extension_node, ndarray_node, node_size, number_node, scalar_elem, scaled,
    Ctx, Pos,
};
use crate::node::{
    Arena, Node, JD_CELL, JD_CHARS, JD_CL_CHAR, JD_CL_DOUBLE, JD_CL_INT64, JD_CL_LOGICAL,
    JD_CL_SINGLE, JD_CL_UINT64, JD_NDARRAY, JD_SCALAR, JD_SPARS, JD_STRUCT, JD_STRUCTARRAY,
    JD_TEXT,
};
use jdai::dtype::DType;
use jdai::value::{Key, Value};

/// The conversion's options (the gateway's Converter members): SimplifyCell,
/// SimplifyCellArray, FastArrayParser, and whether the host is Octave (whose chars are
/// bytes and whose cell2mat keeps empty cells).
pub struct Mode {
    pub simplify: bool,
    pub simplify_array: bool,
    pub fastarray: i32,
    pub octave: bool,
}

impl Mode {
    pub fn new(simplify: bool, simplify_array: bool, fastarray: i32, octave: bool) -> Mode {
        Mode {
            simplify,
            simplify_array,
            fastarray,
            octave,
        }
    }
}

/// The json-mode convert (the gateway's `Converter::convert` with `json_` set): a
/// string is `json_string`, a list `json_list`, the rest as loadbj reads it. `depth` is
/// the list nesting the gateway's `depth_` would hold here (objects do not add to it).
pub fn convert_json(
    v: &Value,
    a: &mut Arena,
    ctx: &mut Ctx,
    pos: &mut Pos,
    m: &Mode,
    depth: i32,
) -> i32 {
    // an annotation the JData decoder decoded: convert what the decode left, as the
    // gateway's `object` checks its `decoded` map before anything else. Only objects
    // are annotations (and only objects are in the map), and the sentinel path keeps
    // the check from firing again on the decoded value itself.
    if matches!(v, Value::Object(_)) {
        if let Some(dv) = pos.decoded_value() {
            pos.path.push(u32::MAX);
            let r = convert_json(dv, a, ctx, pos, m, depth);
            pos.path.pop();
            return r;
        }
    }

    match v {
        // a null is [] — a 0 x 0 double, as the gateway's convert makes it, so a
        // list of nulls joins as numbers
        Value::Null => zeros(a, JD_CL_DOUBLE, 0, 0),
        Value::Bool(b) => a.scalar(JD_CL_LOGICAL, *b as i64, 0.0),
        Value::Number(n) => number_node(n, a),
        Value::String(s) => json_string(s, a, m),
        Value::BigNum(b) => json_string(b, a, m),
        Value::Nd(nd) => ndarray_node(nd, a),
        Value::Array(_) => json_list(v, a, ctx, pos, m, depth + 1),
        Value::Object(pairs) => {
            // a sparse array in its normal form — what the decoder leaves an
            // annotation as: MATLAB's sparse, as the gateway's convert_decoded does
            if let Ok(Some(s)) = jdai::jdata::sparse_view(v) {
                return crate::convert::sparse_node(&s, a);
            }
            object_json(pairs, a, ctx, pos, m, depth)
        }
        Value::Ext(e) => extension_node(e, a, ctx),
    }
}

/// Whether a string is one of JData's special numbers (the gateway's `special`).
fn special(s: &[u8]) -> bool {
    s == b"_NaN_" || s == b"_Inf_" || s == b"-_Inf_" || s == b"+_Inf_"
}

/// The number a special string stands for (the gateway's `special_value`).
fn special_value(s: &[u8]) -> f64 {
    if s == b"_NaN_" {
        f64::NAN
    } else if s == b"-_Inf_" {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    }
}

/// A json string: a special string a number, otherwise text (the gateway's
/// `json_string`).
fn json_string(s: &[u8], a: &mut Arena, m: &Mode) -> i32 {
    if special(s) {
        return a.scalar(JD_CL_DOUBLE, 0, special_value(s));
    }
    text_json(s, a, m)
}

/// Text as loadjson leaves it (the gateway's `text` with `json_` set): Octave keeps the
/// bytes; MATLAB decodes the UTF-8 to code points, a byte that is not UTF-8 becoming
/// the code point it is.
/// A string as loadjson's text leaves it (the gateway's `text`): the bytes for
/// loadbj's table paths and Octave, code points for MATLAB.
pub(crate) fn text_node(s: &[u8], a: &mut Arena, m: &Mode) -> i32 {
    text_json(s, a, m)
}

fn text_json(s: &[u8], a: &mut Arena, m: &Mode) -> i32 {
    // Octave keeps the bytes; '' is 0 x 0 in MATLAB as well (no code points made 1 x 0)
    if m.octave || s.is_empty() {
        return a.chars(s);
    }

    let mut cps: Vec<u32> = Vec::with_capacity(s.len());
    let mut k = 0usize;

    while k < s.len() {
        let c = s[k];
        let extra: i32 = if c < 0x80 {
            0
        } else if c >> 5 == 0b110 {
            1
        } else if c >> 4 == 0b1110 {
            2
        } else if c >> 3 == 0b11110 {
            3
        } else {
            -1
        };

        // the gateway: bad when the lead byte is not a lead, the sequence is cut short,
        // or a continuation byte is missing
        let mut bad = extra < 0 || k + extra as usize >= s.len() + usize::from(extra == 0);
        let mut b = 1i32;
        while !bad && b <= extra {
            bad = (s[k + b as usize] & 0xC0) != 0x80;
            b += 1;
        }

        let mut cp = c as u32;
        if !bad && extra > 0 {
            cp = (c as u32) & (0x3F >> extra);
            for b in 1..=extra {
                cp = (cp << 6) | ((s[k + b as usize] & 0x3F) as u32);
            }
        }
        // (bad: the byte as it is — cp stays the raw byte)

        if cp >= 0x10000 {
            let cp = cp - 0x10000;
            cps.push(0xD800 + (cp >> 10));
            cps.push(0xDC00 + (cp & 0x3FF));
        } else {
            cps.push(cp);
        }

        k += 1 + std::cmp::max(extra, 0) as usize;
    }

    a.text_codes(&cps)
}

// ----------------------------------------------------------------------
// the list machinery: what loadjson's fast paths see in a list
// ----------------------------------------------------------------------

/// What loadjson's fast paths see in a list's text (the gateway's `Scan`).
#[derive(Default)]
struct Scan {
    quote: bool,   // a quote (a string other than _NaN_/_Inf_, or a name)
    colon: bool,   // ':' or '(' (an object, or such a character in a string)
    evalbad: bool, // null, or a string eval cannot take
    depth: i32,    // list nesting (1: flat)
}

fn scan(v: &Value, s: &mut Scan, level: i32) {
    match v {
        Value::Array(items) => {
            s.depth = s.depth.max(level);
            for x in items.items.iter() {
                scan(x, s, level + 1);
            }
        }
        Value::Object(_) => {
            s.quote = true;
            s.colon = true;
        }
        Value::Null => s.evalbad = true,
        Value::String(t) | Value::BigNum(t) if !special(t) => {
            s.quote = true;
            if t.iter().any(|&c| c == b':' || c == b'(') {
                s.colon = true;
            }
            // a quote ends the eval'd literal early; with escapes, sprintf would
            // also read a '%' as a format
            let escaped = t.iter().any(|&c| c == b'\\' || c < 0x20);
            if t.iter().any(|&c| c == b'\'' || c == b'"') || (escaped && t.contains(&b'%')) {
                s.evalbad = true;
            }
        }
        _ => {}
    }
}

/// The extents of a rectangular nesting of numbers (the gateway's `rectangular`).
fn rectangular(v: &Value, level: usize, dims: &mut Vec<usize>) -> bool {
    if !v.is_array() {
        if level != dims.len() {
            return false;
        }
        return v.is_number() || (v.is_string() && special(str_of(v).unwrap_or(b"")));
    }

    if level == dims.len() {
        dims.push(v.size());
    } else if level > dims.len() || dims[level] != v.size() {
        return false;
    }

    if let Ok(items) = v.as_array() {
        for x in items {
            if !rectangular(x, level + 1, dims) {
                return false;
            }
        }
    }

    true
}

/// The number a value stands for (the gateway's `number_of`): a special string its
/// number, otherwise the value's double.
fn number_of(v: &Value) -> f64 {
    if let Value::String(s) = v {
        if special(s) {
            return special_value(s);
        }
    }
    v.as_double().unwrap_or(0.0)
}

/// The list's numbers, flattened row-major (the gateway's `flatten`).
fn flatten(v: &Value, out: &mut Vec<f64>) {
    if let Ok(items) = v.as_array() {
        for x in items {
            flatten(x, out);
        }
    } else {
        out.push(number_of(v));
    }
}

/// Whether a JSON value holds an integer above 2^53 (the gateway's `has_big`).
fn has_big(v: &Value) -> bool {
    if v.is_number() {
        let t = v.dtype();
        return t == DType::Int64 || t == DType::UInt64;
    }
    if let Ok(items) = v.as_array() {
        return items.iter().any(has_big);
    }
    if let Ok(pairs) = v.as_object() {
        return pairs.iter().any(|(_, x)| has_big(x));
    }
    false
}

/// The number of leaves (the gateway's `leaf_count`).
fn leaf_count(v: &Value) -> usize {
    if !v.is_array() {
        return 1;
    }
    let Ok(items) = v.as_array() else {
        return 1;
    };
    items.iter().map(leaf_count).sum()
}

/// The bracket depth after each '[', ',' and ']' of a list (the gateway's `skeleton`,
/// nestbracket2dim's count).
fn skeleton(v: &Value, cnt: &mut Vec<i32>, level: &mut i32) {
    *level += 1;
    cnt.push(*level);

    if let Ok(items) = v.as_array() {
        for (k, x) in items.iter().enumerate() {
            if k > 0 {
                cnt.push(*level);
            }
            if x.is_array() {
                skeleton(x, cnt, level);
            }
        }
    }

    *level -= 1;
    cnt.push(*level);
}

/// The element count of nestbracket2dim's dims (the gateway's `histc_numel`).
fn histc_numel(cnt: &[i32], maxlevel: i32) -> f64 {
    let maxlevel = maxlevel as usize;
    let mut h = vec![0.0f64; maxlevel];
    for &c in cnt {
        if c >= 1 && (c as usize) <= maxlevel {
            h[c as usize - 1] += 1.0;
        }
    }
    for l in 0..h.len().saturating_sub(1) {
        h[l] *= 0.5;
    }
    if h.is_empty() {
        return 0.0;
    }
    let mut numel = h[0];
    for l in 1..h.len() {
        numel *= h[l] / h[l - 1];
    }
    numel
}

/// nestbracket2dim's testuniform (the gateway's `testuniform`).
fn testuniform(c: &[i32], maxval: i32, hasval: bool) -> bool {
    let len = c.len();
    if hasval && len > 1 {
        // a flat list such as [1,2,3]: uniform, however many commas (the max of the
        // counts but the last)
        let mx = c[0..len.saturating_sub(1)]
            .iter()
            .copied()
            .max()
            .unwrap_or(c[0]);
        if mx == c[0] {
            return true;
        }
    }

    if len <= 2 {
        return false;
    }

    // find(count(2:end) == count(1), 1), 1-based
    let mut idx = 0usize;
    for i in 1..len {
        if c[i] == c[0] {
            idx = i;
            break;
        }
    }
    if idx == 0 {
        return false;
    }

    if idx == len - 2 && c[0] < maxval {
        // nestbracket2dim recurses with maxval unchanged (the gateway too); only the
        // "the first must also be uniform" check below decrements it
        return testuniform(&c[1..len - 1], maxval, hasval);
    }

    let rows = idx + 1;
    if !(len - 1).is_multiple_of(rows) {
        return false;
    }
    let ncols = (len - 1) / rows;

    if ncols == 1 {
        // count2d' is a row: diff runs along it
        for r in 0..rows - 1 {
            if c[r] != c[r + 1] {
                return false;
            }
        }
    } else {
        for col in 0..ncols - 1 {
            for r in 0..rows {
                if c[r + col * rows] != c[r + (col + 1) * rows] {
                    return false;
                }
            }
        }
    }

    // every element has the same bracket pattern; the first must also be uniform
    if !hasval || c[1] == c[0] || idx < 3 {
        return true;
    }

    let first: Vec<i32> = c[1..idx + 1].iter().map(|&x| x - 1).collect();
    testuniform(&first, maxval - 1, hasval)
}

/// Whether loadjson reads this list as one block (the gateway's `block_list`): the
/// same decisions as `json_list`'s fast paths — its items then get no JSON-Mmap
/// entries. At the list nesting depth it would see.
pub(crate) fn block_list(v: &Value, depth: i32, m: &Mode) -> bool {
    let Ok(items) = v.as_array() else {
        return false;
    };

    if items.is_empty() || !(m.fastarray >= 1 && depth >= m.fastarray) || has_big(v) {
        return items.is_empty();
    }

    let mut sc = Scan::default();
    scan(v, &mut sc, 1);
    let mut noeval = false;

    if !sc.quote {
        if sc.depth == 1 {
            let numbers = items
                .iter()
                .all(|x| x.is_number() || (x.is_string() && special(str_of(x).unwrap_or(b""))));

            if numbers {
                return true;
            }
        }

        if sc.depth >= 2 && items[0].is_array() {
            let (uniform, ragged, want) = bracket_verdict(v, sc.depth);

            if ragged {
                noeval = true;
            } else if uniform {
                let mut dims: Vec<usize> = Vec::new();
                if !rectangular(v, 0, &mut dims) || leaf_count(v) as f64 != want {
                    noeval = true;
                } else {
                    return true;
                }
            }
        }
    }

    !sc.colon && !sc.evalbad && !noeval
}

/// nestbracket2dim's verdict on a list (the gateway's `bracket_verdict`).
fn bracket_verdict(v: &Value, depth: i32) -> (bool, bool, f64) {
    let mut cnt = Vec::new();
    let mut lev = 0;
    skeleton(v, &mut cnt, &mut lev);
    let hasval = leaf_count(v) > 0;
    let uniform = testuniform(&cnt, depth, hasval);
    let ragged = !uniform && hasval && testuniform(&cnt, depth, false);
    let want = histc_numel(&cnt, depth);
    (uniform, ragged, want)
}

/// The names of an object as a set (the gateway's `keyset`).
fn keyset(v: &Value) -> Vec<Vec<u8>> {
    let mut k: Vec<Vec<u8>> = Vec::new();
    if let Ok(pairs) = v.as_object() {
        for (key, _) in pairs {
            k.push(key.as_bytes().to_vec());
        }
    }
    k.sort();
    k.dedup();
    k
}

/// The value's string bytes, when it is one.
fn str_of(v: &Value) -> Option<&[u8]> {
    match v {
        Value::String(s) => Some(s),
        Value::BigNum(s) => Some(s),
        _ => None,
    }
}

// ----------------------------------------------------------------------
// node-tree operations the list machinery needs
// ----------------------------------------------------------------------

/// The node's MATLAB class (a JD_CL_* value), or -1 for a kind without one.
fn node_class(nd: &Node) -> i32 {
    match nd.kind {
        JD_SCALAR | JD_NDARRAY => nd.cls,
        JD_CHARS | JD_TEXT => JD_CL_CHAR,
        _ => -1,
    }
}

/// mxIsNumeric: a full, real, non-logical, non-char number.
fn node_is_num(nd: &Node) -> bool {
    (nd.kind == JD_SCALAR || nd.kind == JD_NDARRAY)
        && nd.cls != JD_CL_LOGICAL
        && nd.cls != JD_CL_CHAR
        && nd.complex == 0
}

fn node_is_char(nd: &Node) -> bool {
    nd.kind == JD_CHARS || nd.kind == JD_TEXT || (nd.kind == JD_NDARRAY && nd.cls == JD_CL_CHAR)
}

fn node_is_logical(nd: &Node) -> bool {
    (nd.kind == JD_SCALAR || nd.kind == JD_NDARRAY) && nd.cls == JD_CL_LOGICAL
}

fn node_is_struct(nd: &Node) -> bool {
    nd.kind == JD_STRUCT || nd.kind == JD_STRUCTARRAY
}

fn node_is_cell(nd: &Node) -> bool {
    nd.kind == JD_CELL
}

fn node_is_sparse(nd: &Node) -> bool {
    nd.kind == JD_SPARS
}

/// The node's element count (the gateway's mxGetNumberOfElements).
fn node_numel(a: &Arena, nd: &Node) -> usize {
    if nd.kind == JD_CELL {
        let (m, n) = cell_dims(nd);
        return m * n;
    }
    node_size(a, nd).iter().map(|&d| d as usize).product()
}

/// A cell's dimensions as the shim materialises it (mxGetM x mxGetN): count > 0 with
/// `ndims` 1 is a column (n x 1), any other non-empty cell a 1 x n row, and an empty
/// one 0 x 0 (`ndims` 1) or 0 x 1
fn cell_dims(nd: &Node) -> (usize, usize) {
    if nd.count > 0 {
        if nd.ndims == 1 {
            (nd.count as usize, 1)
        } else {
            (1, nd.count as usize)
        }
    } else if nd.ndims == 1 {
        (0, 0)
    } else {
        (0, 1)
    }
}

/// The node's number of dimensions (mxGetNumberOfDimensions): a scalar or char is 2
/// (1x1, 1xN), an N-D array its `ndims`, an empty cell 2, a struct 2.
fn node_ndims(nd: &Node) -> i32 {
    match nd.kind {
        JD_SCALAR | JD_CHARS | JD_TEXT | JD_STRUCT | JD_SPARS => 2,
        JD_NDARRAY => nd.ndims,
        JD_CELL => 2,
        _ => 2,
    }
}

/// The node's rows (mxGetM).
fn node_m(a: &Arena, nd: &Node) -> usize {
    match nd.kind {
        JD_SCALAR => 1,
        JD_CELL => cell_dims(nd).0,
        JD_NDARRAY => {
            if nd.ndims == 0 {
                1
            } else {
                read_u32(a, nd.dims_off, 0) as usize
            }
        }
        JD_CHARS | JD_TEXT => 1,
        _ => 1,
    }
}

/// The node's columns (mxGetN).
fn node_n(a: &Arena, nd: &Node) -> usize {
    match nd.kind {
        JD_SCALAR => 1,
        JD_CELL => cell_dims(nd).1,
        JD_NDARRAY => {
            if nd.ndims < 2 {
                1
            } else {
                read_u32(a, nd.dims_off, 1) as usize
            }
        }
        JD_CHARS | JD_TEXT => nd.len.max(0) as usize,
        _ => 1,
    }
}

/// One uint32 of a node's dims.
fn read_u32(a: &Arena, off: i32, k: i32) -> u32 {
    let o = (off + 4 * k) as usize;
    u32::from_le_bytes(a.bytes[o..o + 4].try_into().unwrap())
}

/// Read a container's child indices (the i32 list at `off`).
fn child_indices(a: &Arena, off: i32, count: i32) -> Vec<i32> {
    (0..count)
        .map(|k| {
            let o = (off + 4 * k) as usize;
            i32::from_le_bytes(a.bytes[o..o + 4].try_into().unwrap())
        })
        .collect()
}

/// The node's element data as bytes (a scalar's synthesised from `i`/`d`, an array's
/// from the byte arena, a char's its codes as one byte each).
fn node_data(a: &Arena, nd: &Node) -> Vec<u8> {
    match nd.kind {
        JD_SCALAR => scalar_elem(nd, nd.cls, class_elem_size(nd.cls)),
        JD_CHARS => a.bytes[nd.off as usize..nd.off as usize + nd.len as usize].to_vec(),
        JD_TEXT => {
            let n = nd.len.max(0) as usize;
            let mut out = Vec::with_capacity(n);
            for k in 0..n {
                let cp = read_u32(a, nd.off, k as i32);
                out.push(cp as u8);
            }
            out
        }
        _ => a.bytes[nd.off as usize..nd.off as usize + nd.len as usize].to_vec(),
    }
}

/// A 0-filled 2-D node of a class (cell2mat's empty result).
fn zeros(a: &mut Arena, cls: i32, m: usize, n: usize) -> i32 {
    let es = class_elem_size(cls);
    let data = vec![0u8; m * n * es];
    let (off, len) = a.add_bytes(&data);
    let dims_off = a.add_u32s(&[m as u32, n as u32]);
    a.push(Node {
        kind: JD_NDARRAY,
        cls,
        off,
        len,
        dims_off,
        ndims: 2,
        ..Default::default()
    })
}

/// The node's numbers as a double node (the gateway's `to_double`).
fn node_to_double(a: &mut Arena, idx: i32) -> i32 {
    let nd = a.nodes[idx as usize];
    let from = node_class(&nd);

    if nd.kind == JD_SCALAR {
        let d = match from {
            JD_CL_SINGLE | JD_CL_DOUBLE => nd.d,
            JD_CL_LOGICAL => f64::from(nd.i != 0),
            JD_CL_INT64 => nd.i as f64,
            JD_CL_UINT64 => nd.i as u64 as f64,
            JD_CL_CHAR => f64::from(nd.i as u8),
            _ => nd.i as f64,
        };
        return a.scalar(JD_CL_DOUBLE, 0, d);
    }

    let n = node_numel(a, &nd);
    let src = node_data(a, &nd);
    let mut out: Vec<u8> = Vec::with_capacity(n * 8);
    if from == JD_CL_CHAR {
        for &c in &src {
            out.extend_from_slice(&f64::from(c).to_le_bytes());
        }
    } else if from == JD_CL_INT64 || from == JD_CL_UINT64 {
        let w = class_elem_size(from);
        for k in 0..n {
            let u = u64::from_le_bytes(src[k * w..k * w + w].try_into().unwrap());
            let d = if from == JD_CL_INT64 {
                u as i64 as f64
            } else {
                u as f64
            };
            out.extend_from_slice(&d.to_le_bytes());
        }
    } else {
        out = scaled(&src, from, JD_CL_DOUBLE, 8);
    }

    let (off, len) = a.add_bytes(&out);
    let dims = node_size(a, &nd);
    let dims_off = a.add_u32s(&dims);
    a.push(Node {
        kind: JD_NDARRAY,
        cls: JD_CL_DOUBLE,
        off,
        len,
        dims_off,
        ndims: dims.len() as i32,
        ..Default::default()
    })
}

/// The node's numbers cast to `to` (the gateway's `cast`): numbers rescale, chars and
/// logicals become their codes as doubles.
fn node_cast(a: &mut Arena, idx: i32, to: i32) -> i32 {
    let nd = a.nodes[idx as usize];
    let from = node_class(&nd);
    if from == to {
        return idx;
    }
    if node_is_char(&nd) || node_is_logical(&nd) || to == JD_CL_DOUBLE {
        return node_to_double(a, idx);
    }
    let n = node_numel(a, &nd);
    let src = node_data(a, &nd);
    let data = cast_elems(&src, from, to, n);
    let (off, len) = a.add_bytes(&data);
    let dims = node_size(a, &nd);
    let dims_off = a.add_u32s(&dims);
    a.push(Node {
        kind: JD_NDARRAY,
        cls: to,
        off,
        len,
        dims_off,
        ndims: dims.len() as i32,
        ..Default::default()
    })
}

/// `n` numbers of class `from` as class `to` (int64 or uint64), as MATLAB's cast:
/// fractions round half away from zero, out-of-range values saturate.
fn cast_elems(src: &[u8], from: i32, to: i32, n: usize) -> Vec<u8> {
    let es = class_elem_size(from);
    let mut out = Vec::with_capacity(n * 8);
    for k in 0..n {
        let w = &src[k * es..k * es + es];
        let signed = to == crate::node::JD_CL_INT64;
        let bits: u64 = match from {
            JD_CL_DOUBLE | JD_CL_SINGLE => {
                let d = if from == JD_CL_DOUBLE {
                    f64::from_le_bytes(w.try_into().unwrap())
                } else {
                    f64::from(f32::from_le_bytes(w.try_into().unwrap()))
                };
                // `as` saturates and maps NaN to 0, as cast does
                if signed {
                    d.round() as i64 as u64
                } else {
                    d.round() as u64
                }
            }
            crate::node::JD_CL_UINT64 => {
                let u = u64::from_le_bytes(w.try_into().unwrap());
                if signed {
                    u.min(i64::MAX as u64)
                } else {
                    u
                }
            }
            _ => {
                // int64, the only other class loadjson's numbers take
                let mut b = [0u8; 8];
                b[..es].copy_from_slice(w);
                let q = i64::from_le_bytes(b);
                if signed {
                    q as u64
                } else {
                    q.max(0) as u64
                }
            }
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

/// Row-major to column-major over `dims` (the gateway's `nd::rowmajor_to_colmajor`),
/// `es`-byte elements.
fn rowmajor_to_colmajor(src: &[u8], dims: &[usize], es: usize) -> Vec<u8> {
    let n = dims.len();
    let total: usize = dims.iter().product();
    let mut out = vec![0u8; total * es];
    if n == 0 || total == 0 {
        return src.to_vec();
    }
    let mut cms = vec![0usize; n];
    let mut s = 1usize;
    for k in 0..n {
        cms[k] = s;
        s *= dims[k];
    }
    let mut idx = vec![0usize; n];
    for rm in 0..total {
        let mut cm = 0usize;
        for k in 0..n {
            cm += idx[k] * cms[k];
        }
        out[cm * es..cm * es + es].copy_from_slice(&src[rm * es..rm * es + es]);
        for k in (0..n).rev() {
            idx[k] += 1;
            if idx[k] < dims[k] {
                break;
            }
            idx[k] = 0;
        }
    }
    out
}

/// Column-major to row-major over `dims` (the gateway's `nd::colmajor_to_rowmajor`),
/// `es`-byte elements.
fn colmajor_to_rowmajor(src: &[u8], dims: &[usize], es: usize) -> Vec<u8> {
    let n = dims.len();
    let total: usize = dims.iter().product();
    let mut out = vec![0u8; total * es];
    if n == 0 || total == 0 {
        return src.to_vec();
    }
    let mut rms = vec![0usize; n];
    let mut s = 1usize;
    for k in (0..n).rev() {
        rms[k] = s;
        s *= dims[k];
    }
    let mut idx = vec![0usize; n];
    for cm in 0..total {
        let mut rm = 0usize;
        for k in 0..n {
            rm += idx[k] * rms[k];
        }
        out[rm * es..rm * es + es].copy_from_slice(&src[cm * es..cm * es + es]);
        for k in 0..n {
            idx[k] += 1;
            if idx[k] < dims[k] {
                break;
            }
            idx[k] = 0;
        }
    }
    out
}

/// The eval'd cell of a list (the gateway's `eval_cell`): lists as 1 x n cells ({} for
/// an empty one), no joining.
fn eval_cell(v: &Value, a: &mut Arena, m: &Mode) -> i32 {
    if let Ok(items) = v.as_array() {
        if items.is_empty() {
            return a.cell0x0();
        }
        let mut roots = Vec::with_capacity(items.len());
        for x in items {
            roots.push(eval_cell(x, a, m));
        }
        let first = a.add_i32s(&roots);
        return a.push(Node {
            kind: JD_CELL,
            first,
            count: roots.len() as i32,
            ..Default::default()
        });
    }
    if v.is_bool() {
        return a.scalar(JD_CL_LOGICAL, v.as_bool().unwrap_or(false) as i64, 0.0);
    }
    if let Some(s) = str_of(v) {
        if !special(s) {
            if s.is_empty() {
                return a.char0x0();
            }
            return text_json(s, a, m);
        }
    }
    a.scalar(JD_CL_DOUBLE, 0, number_of(v))
}

/// cell2mat as the running engine does it (the gateway's `cell2mat`): a row (1 x n) or
/// column (n x 1) cell's elements concatenated along it; the elements of one class
/// (numbers, char or logical; in Octave also cells). An empty cell gives [] in MATLAB
/// and a 0 x 1 double in Octave. `None` where cell2mat errs. `is_row` says which way
/// the cell runs (eval_cell's are rows, unescape_item's column a column).
fn cell2mat(a: &mut Arena, cell_idx: i32, is_row: bool, m: &Mode) -> Option<i32> {
    let cell = a.nodes[cell_idx as usize];
    if cell.kind != JD_CELL {
        return None;
    }
    let children = child_indices(a, cell.first, cell.count);
    let n = children.len();

    if n == 0 {
        // zeros(size(c)) in Octave, [] in MATLAB: the cell's own shape (the shim
        // makes a count-0 cell 0 x 0 when ndims says so, 0 x 1 otherwise)
        return Some(if m.octave {
            if cell.ndims == 1 {
                zeros(a, JD_CL_DOUBLE, 0, 0)
            } else {
                zeros(a, JD_CL_DOUBLE, 0, 1)
            }
        } else {
            zeros(a, JD_CL_DOUBLE, 0, 0)
        });
    }

    let e0 = a.nodes[children[0] as usize];
    if node_is_struct(&e0) || node_is_sparse(&e0) || e0.complex != 0 || node_ndims(&e0) > 2 {
        return None;
    }
    let cells = node_is_cell(&e0);
    if cells && !m.octave {
        return None;
    }

    let cls = node_class(&e0);
    let mut fixed = if is_row {
        node_m(a, &e0)
    } else {
        node_n(a, &e0)
    };
    let mut total = 0usize;
    let mut parts: Vec<(i32, usize, usize)> = Vec::new();

    for &c in &children {
        let e = a.nodes[c as usize];
        if node_class(&e) != cls || e.complex != 0 || node_is_sparse(&e) || node_ndims(&e) > 2 {
            return None;
        }
        let em = node_numel(a, &e);
        if em == 0 && (!cells || (node_m(a, &e) == 0 && node_n(a, &e) == 0)) {
            continue;
        }
        let f = if is_row { node_m(a, &e) } else { node_n(a, &e) };
        if parts.is_empty() {
            fixed = f;
        } else if f != fixed {
            return None;
        }
        total += if is_row { node_n(a, &e) } else { node_m(a, &e) };
        parts.push((c, node_m(a, &e), node_n(a, &e)));
    }

    if parts.is_empty() {
        return Some(if cells {
            a.cell0x0()
        } else if cls == JD_CL_CHAR || cls == JD_CL_LOGICAL {
            zeros(a, JD_CL_DOUBLE, 0, 0)
        } else {
            zeros(a, cls, 0, 0)
        });
    }

    let (mm, nn) = if is_row {
        (fixed, total)
    } else {
        (total, fixed)
    };

    if cells {
        // Octave concatenates cells as cells: each part's cells go into the result
        // at the concatenation's position (column-major, mm rows), as the gateway's
        // cell2mat does with mxGetCell/mxSetCell
        let mut flat: Vec<i32> = vec![0; mm * nn];
        let null = a.null();
        let mut at = 0usize;
        for &(c, em, en) in &parts {
            let e = a.nodes[c as usize];
            let kids = child_indices(a, e.first, e.count);
            for j in 0..en {
                for i in 0..em {
                    let (ri, rj) = if is_row { (i, at + j) } else { (at + i, j) };
                    let dst = ri + rj * mm;
                    let s = i + j * em;
                    flat[dst] = *kids.get(s).unwrap_or(&null);
                }
            }
            at += if is_row { en } else { em };
        }
        let first = a.add_i32s(&flat);
        // the shim reads ndims 1 as a column: an nn-1 result is m x 1, any other
        // a 1 x n row (the eval path's parts are 1 x k cells, so mm is 1 here)
        let ndims = if nn == 1 && mm > 1 { 1 } else { 0 };
        return Some(a.push(Node {
            kind: JD_CELL,
            first,
            count: (mm * nn) as i32,
            ndims,
            ..Default::default()
        }));
    }

    // (the eval path carries no strings, so char elements concatenate a code per byte)
    let es = class_elem_size(cls);
    let mut data: Vec<u8> = vec![0; mm * nn * es];
    let mut at = 0usize;
    for &(c, em, en) in &parts {
        let e = a.nodes[c as usize];
        let src = node_data(a, &e);
        for j in 0..en {
            for i in 0..em {
                let (ri, rj) = if is_row { (i, at + j) } else { (at + i, j) };
                let dst = (ri + rj * mm) * es;
                let s = (i + j * em) * es;
                data[dst..dst + es].copy_from_slice(&src[s..s + es]);
            }
        }
        at += if is_row { en } else { em };
    }

    let (off, len) = a.add_bytes(&data);
    let dims_off = a.add_u32s(&[mm as u32, nn as u32]);
    Some(a.push(Node {
        kind: JD_NDARRAY,
        cls,
        off,
        len,
        dims_off,
        ndims: 2,
        ..Default::default()
    }))
}

/// loadjson runs unescapejsonstring on each item of the eval'd cell; for a cell item
/// that is cell2mat(cellfun(@(x) cell2mat(x), item(:), 'un', 0)) when that works (kept
/// otherwise) — the gateway's `unescape_item`.
fn unescape_item(a: &mut Arena, idx: i32, m: &Mode) -> i32 {
    let e = a.nodes[idx as usize];
    if e.kind != JD_CELL {
        return idx;
    }
    let children = child_indices(a, e.first, e.count);
    let mut col: Vec<i32> = Vec::with_capacity(children.len());
    for &x in &children {
        let xe = a.nodes[x as usize];
        // cell2mat returns an empty input as an empty double before it checks for a
        // cell; a child that is neither a cell nor empty leaves the item as it is.
        // cell2mat reads the row-ness off the cell itself (mxGetM == 1): the cells
        // eval_cell made are 1 x n rows, the empty ones 0 x 0 (a column, but it
        // returns before the row matters)
        let r = if xe.kind == JD_CELL || node_numel(a, &xe) == 0 {
            let is_row = xe.kind == JD_CELL && xe.count > 0;
            cell2mat(a, x, is_row, m)
        } else {
            None
        };
        match r {
            Some(rr) => col.push(rr),
            None => return idx,
        }
    }
    // the column cell of the items, then cell2mat along it. The gateway makes it
    // m x 1 (mxCreateCellMatrix(m, 1)), so an empty one is 0 x 1: cell2mat reads the
    // row-ness off it (is_row false here), and the count-0 shape the shim gives a
    // default-ndims cell is 0 x 1
    let cfirst = a.add_i32s(&col);
    let col_idx = a.push(Node {
        kind: JD_CELL,
        first: cfirst,
        count: col.len() as i32,
        ..Default::default()
    });
    match cell2mat(a, col_idx, false, m) {
        Some(out) => out,
        None => idx,
    }
}

/// loadjson's join (the gateway's `json_join`, no last transpose, unlike loadbj's): all
/// doubles or all structs of one size; several items cat along the next dimension, then
/// all dimensions reversed; one item transposed. `None` to keep the cell.
fn json_join(a: &mut Arena, roots: &[i32], m: &Mode) -> Option<i32> {
    let n = roots.len();
    let first = a.nodes[roots[0] as usize];
    let cls = node_class(&first);
    let dbl = (cls == JD_CL_DOUBLE
        || cls == crate::node::JD_CL_INT64
        || cls == crate::node::JD_CL_UINT64)
        && !node_is_sparse(&first);
    let st = node_is_struct(&first);
    let d0: Vec<usize> = node_size(a, &first).iter().map(|&d| d as usize).collect();

    if !dbl && !st {
        return None;
    }

    for &r in roots {
        let nd = &a.nodes[r as usize];
        let same = if dbl {
            node_class(nd) == cls && !node_is_sparse(nd)
        } else {
            node_is_struct(nd)
        };
        if !same {
            return None;
        }
        let sd: Vec<usize> = node_size(a, nd).iter().map(|&d| d as usize).collect();
        if sd != d0 {
            return None;
        }
    }

    if st {
        let nf0 = a.nodes[roots[0] as usize].nfields;
        for &r in roots {
            if a.nodes[r as usize].nfields != nf0 {
                return None;
            }
        }
        return struct_join(a, roots, &d0, m);
    }

    let numel: usize = d0.iter().product();
    if roots.iter().any(|&r| a.nodes[r as usize].complex != 0) {
        return None;
    }

    if numel == 0 {
        if d0.len() == 2 && d0[0] == 0 && d0[1] == 0 {
            if n == 1 {
                return Some(zeros(a, JD_CL_DOUBLE, 0, 0));
            }
            let data = vec![0u8; n * 8];
            let (off, len) = a.add_bytes(&data);
            let dims_off = a.add_u32s(&[n as u32, 0, 0]);
            return Some(a.push(Node {
                kind: JD_NDARRAY,
                cls: JD_CL_DOUBLE,
                off,
                len,
                dims_off,
                ndims: 3,
                ..Default::default()
            }));
        }
        if n == 1 {
            return if d0.len() == 2 {
                Some(zeros(a, JD_CL_DOUBLE, d0[1], d0[0]))
            } else {
                None
            };
        }
        let mut de = d0.clone();
        if de.len() == 2 && de[1] == 1 {
            de[1] = n;
        } else {
            de.push(n);
        }
        while de.len() > 2 && *de.last().unwrap() == 1 {
            de.pop();
        }
        let mut me: Vec<usize> = de.iter().rev().copied().collect();
        while me.len() > 2 && *me.last().unwrap() == 1 {
            me.pop();
        }
        let data = vec![0u8; me.iter().product::<usize>() * 8];
        let (off, len) = a.add_bytes(&data);
        let dims: Vec<u32> = me.iter().map(|&d| d as u32).collect();
        let dims_off = a.add_u32s(&dims);
        return Some(a.push(Node {
            kind: JD_NDARRAY,
            cls: JD_CL_DOUBLE,
            off,
            len,
            dims_off,
            ndims: dims.len() as i32,
            ..Default::default()
        }));
    }

    let mut dc = d0.clone();
    let es = 8usize;

    if n == 1 {
        if d0.len() != 2 {
            return None;
        }
        let src = node_data(a, &first);
        let perm = colmajor_to_rowmajor(&src, &dc, es);
        let (off, len) = a.add_bytes(&perm);
        let dims_off = a.add_u32s(&[d0[1] as u32, d0[0] as u32]);
        return Some(a.push(Node {
            kind: JD_NDARRAY,
            cls,
            off,
            len,
            dims_off,
            ndims: 2,
            ..Default::default()
        }));
    }

    if dc.len() == 2 && dc[1] == 1 {
        dc[1] = n;
    } else {
        dc.push(n);
    }

    // the items' data back to back, then colmajor_to_rowmajor over the joined dims
    let mut cat: Vec<u8> = Vec::with_capacity(numel * n * es);
    for &r in roots {
        cat.extend_from_slice(&node_data(a, &a.nodes[r as usize]));
    }
    while dc.len() > 2 && *dc.last().unwrap() == 1 {
        dc.pop();
    }
    let perm = colmajor_to_rowmajor(&cat, &dc, es);
    let mut md: Vec<usize> = dc.iter().rev().copied().collect();
    while md.len() > 2 && *md.last().unwrap() == 1 {
        md.pop();
    }
    let (off, len) = a.add_bytes(&perm);
    let dims: Vec<u32> = md.iter().map(|&d| d as u32).collect();
    let dims_off = a.add_u32s(&dims);
    Some(a.push(Node {
        kind: JD_NDARRAY,
        cls,
        off,
        len,
        dims_off,
        ndims: dims.len() as i32,
        ..Default::default()
    }))
}

/// colmajor_to_rowmajor over u64 indices (struct_join's element permutation).
fn colmajor_to_rowmajor_u64(src: &[u64], dims: &[usize]) -> Vec<u64> {
    let bytes: Vec<u8> = src.iter().flat_map(|x| x.to_le_bytes()).collect();
    let out = colmajor_to_rowmajor(&bytes, dims, 8);
    out.chunks_exact(8)
        .map(|w| u64::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

/// A struct node's field names (the gateway's `mxGetFieldNameByNumber`).
fn struct_field_names(a: &Arena, idx: i32) -> Vec<Vec<u8>> {
    let nd = &a.nodes[idx as usize];
    if nd.kind != JD_STRUCT && nd.kind != JD_STRUCTARRAY {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut off = nd.fields_off as usize;
    for _ in 0..nd.nfields {
        let l = u32::from_le_bytes(a.bytes[off..off + 4].try_into().unwrap()) as usize;
        out.push(a.bytes[off + 4..off + 4 + l].to_vec());
        off += 4 + l;
    }
    out
}

/// Structs of one size and the same names joined (the gateway's `struct_join`): n
/// scalars give an n x 1 array, the elements in the joined array's column-major order.
/// `None` to keep the cell.
fn struct_join(a: &mut Arena, roots: &[i32], d0: &[usize], m: &Mode) -> Option<i32> {
    let n = roots.len();
    let nf = a.nodes[roots[0] as usize].nfields;
    let names0 = struct_field_names(a, roots[0]);

    for &r in roots {
        let nd = &a.nodes[r as usize];
        if nd.nfields != nf {
            return None;
        }
        // every name of the first struct must be present (the gateway's field-number check)
        let names = struct_field_names(a, r);
        for n0 in &names0 {
            if !names.iter().any(|x| x == n0) {
                return None;
            }
        }
    }

    let numel: usize = d0.iter().product();

    if n == 1 {
        if d0.len() != 2 {
            return None;
        }
        if numel == 1 {
            return Some(roots[0]); // s' is s
        }
    }

    if !m.simplify_array || numel == 0 {
        return None;
    }

    // the element order of the joined array: as for numbers (cat, then dims reversed),
    // on the concatenation's indices
    let mut dc = d0.to_vec();
    let src: Vec<u64> = (0..(numel * n) as u64).collect();
    let perm;
    let mut md;

    if n == 1 {
        perm = colmajor_to_rowmajor_u64(&src, &dc);
        md = vec![d0[1], d0[0]];
    } else {
        if dc.len() == 2 && dc[1] == 1 {
            dc[1] = n;
        } else {
            dc.push(n);
        }
        while dc.len() > 2 && *dc.last().unwrap() == 1 {
            dc.pop();
        }
        perm = colmajor_to_rowmajor_u64(&src, &dc);
        md = dc.iter().rev().copied().collect();
        while md.len() > 2 && *md.last().unwrap() == 1 {
            md.pop();
        }
    }

    // the joined array's elements: output e takes the concatenation's element perm[e]
    // (item perm[e] / numel, its element perm[e] % numel)
    let total: usize = md.iter().product();
    let mut flat: Vec<i32> = Vec::with_capacity(total * nf as usize);

    for &pe in perm.iter().take(total) {
        let g = pe as usize;
        let item = roots[g / numel];
        let within = g % numel;
        let nd = &a.nodes[item as usize];
        if nd.kind == JD_STRUCT {
            let kids = child_indices(a, nd.first, nd.count);
            // the element `within` of the item's struct: its field values
            for f in 0..nf as usize {
                let kid = kids
                    .get(f)
                    .copied()
                    .unwrap_or_else(|| zeros(a, JD_CL_DOUBLE, 0, 0));
                flat.push(subelement(a, kid, within, numel));
            }
        } else if nd.kind == JD_STRUCTARRAY {
            // the element `within` of the item's struct array (column-major over its
            // dims): its field values, as mxGetField(from, within, name) reads them
            let kids = child_indices(a, nd.first, nd.count);
            let base = within * nf as usize;
            for f in 0..nf as usize {
                let kid = kids
                    .get(base + f)
                    .copied()
                    .unwrap_or_else(|| zeros(a, JD_CL_DOUBLE, 0, 0));
                flat.push(kid);
            }
        } else {
            for _ in 0..nf {
                flat.push(zeros(a, JD_CL_DOUBLE, 0, 0));
            }
        }
    }

    let first_idx = a.add_i32s(&flat);
    let fields_off = {
        let off = a.bytes.len() as i32;
        for n0 in &names0 {
            a.bytes.extend_from_slice(&(n0.len() as u32).to_le_bytes());
            a.bytes.extend_from_slice(n0);
        }
        off
    };
    let dims: Vec<u32> = md.iter().map(|&d| d as u32).collect();
    let dims_off = a.add_u32s(&dims);

    Some(a.push(Node {
        kind: JD_STRUCTARRAY,
        first: first_idx,
        count: (total * nf as usize) as i32,
        fields_off,
        nfields: nf,
        dims_off,
        ndims: dims.len() as i32,
        ..Default::default()
    }))
}

/// The element `within` (0-based, column-major over `numel`) of a field-value node that
/// is itself an array: the scalar node holding it. With one element per item (the case
/// every JSON object join gives) the field value is the element.
fn subelement(a: &mut Arena, kid: i32, within: usize, numel: usize) -> i32 {
    let nd = a.nodes[kid as usize];
    if numel == 1 || nd.kind == JD_SCALAR {
        return kid;
    }
    // a multi-element field value: take its `within`-th element (column-major)
    let cls = node_class(&nd);
    let es = class_elem_size(cls);
    let src = node_data(a, &nd);
    let o = within * es;
    if o + es > src.len() {
        return kid;
    }
    if cls == JD_CL_DOUBLE {
        let d = f64::from_le_bytes(src[o..o + 8].try_into().unwrap());
        return a.scalar(JD_CL_DOUBLE, 0, d);
    }
    if cls == JD_CL_SINGLE {
        let f = f32::from_le_bytes(src[o..o + 4].try_into().unwrap());
        return a.scalar(JD_CL_SINGLE, 0, f64::from(f));
    }
    let mut w = [0u8; 8];
    w[..es].copy_from_slice(&src[o..o + es]);
    a.scalar(cls, u64::from_le_bytes(w) as i64, 0.0)
}

/// Lists of objects (the gateway's `object_join`): one is the item itself; several with
/// the same names are an n x 1 struct array, which jdatadecode turns into an n x 1 cell
/// when they are annotations. `None` to keep the 1 x n cell.
fn object_join(
    a: &mut Arena,
    items: &[Value],
    roots: &[i32],
    annotations: bool,
    m: &Mode,
) -> Option<i32> {
    let n = items.len();
    if n == 1 {
        return Some(roots[0]);
    }

    let k0 = keyset(&items[0]);
    for it in &items[1..] {
        if keyset(it) != k0 {
            return None;
        }
    }

    if !m.simplify_array {
        return None;
    }

    if annotations {
        // the structs are annotations jdatadecode turns into an n x 1 cell
        // (mxCreateCellMatrix(n, 1): the ndims-1 column convention the shim reads)
        let first = a.add_i32s(roots);
        return Some(a.push(Node {
            kind: JD_CELL,
            first,
            count: n as i32,
            ndims: 1,
            ..Default::default()
        }));
    }

    for &r in roots.iter() {
        if !node_is_struct(&a.nodes[r as usize]) {
            return None; // a mixture: left as a cell
        }
    }

    let d0: Vec<usize> = node_size(a, &a.nodes[roots[0] as usize])
        .iter()
        .map(|&d| d as usize)
        .collect();
    struct_join(a, roots, &d0, m)
}

/// loadjson's unifyints_ (the gateway's `unify_ints`): a list holding uint64/int64 items
/// and other integer-valued numbers takes one integer class (int64 when there are
/// negative values and the uint64 ones fit it), all numbers: doubles again when a value
/// has a fraction or no class holds them all. `None` when there is no big integer or the
/// items are not all scalars.
fn unify_ints(a: &mut Arena, roots: &mut [i32]) -> Option<i32> {
    let mut anybig = false;
    let mut allnum = true;
    let mut hasu = false;
    let mut hasneg = false;
    let mut ufits = true;
    let mut whole = true;

    for &r in roots.iter() {
        let nd = &a.nodes[r as usize];
        // an int64/uint64 item of any shape (a nested list's row counts too)
        let big = (nd.kind == JD_SCALAR || nd.kind == JD_NDARRAY)
            && (nd.cls == crate::node::JD_CL_INT64 || nd.cls == crate::node::JD_CL_UINT64);
        anybig |= big;
        let num = node_is_num(nd) && node_numel(a, nd) > 0;
        allnum &= num;
        if !num {
            continue;
        }
        let n = node_numel(a, nd);
        let src = node_data(a, nd);
        match nd.cls {
            crate::node::JD_CL_UINT64 => {
                hasu = true;
                for k in 0..n {
                    let u = u64::from_le_bytes(src[k * 8..k * 8 + 8].try_into().unwrap());
                    ufits &= u <= i64::MAX as u64;
                }
            }
            crate::node::JD_CL_INT64 => {
                for k in 0..n {
                    let q = i64::from_le_bytes(src[k * 8..k * 8 + 8].try_into().unwrap());
                    hasneg |= q < 0;
                }
            }
            JD_CL_DOUBLE => {
                for k in 0..n {
                    let d = f64::from_le_bytes(src[k * 8..k * 8 + 8].try_into().unwrap());
                    hasneg |= d < 0.0;
                    whole &= d.is_finite() && d == d.trunc();
                }
            }
            _ => whole = false,
        }
    }

    if !anybig {
        return None;
    }
    if hasu && hasneg && ufits {
        hasu = false;
    }

    let scalars = roots
        .iter()
        .all(|&r| node_numel(a, &a.nodes[r as usize]) == 1);
    let mut cls = if hasu {
        crate::node::JD_CL_UINT64
    } else {
        crate::node::JD_CL_INT64
    };

    if !allnum || (hasu && hasneg) || !whole {
        if !allnum {
            return None;
        }
        cls = JD_CL_DOUBLE;
    }

    // cast every item to `cls` in place (the join after this sees the cast items), then
    // a row when they all are scalars
    for r in roots.iter_mut() {
        *r = node_cast(a, *r, cls);
    }

    if !scalars {
        return None;
    }

    // a 1 x n row of the scalars
    let es = class_elem_size(cls);
    let mut data: Vec<u8> = Vec::with_capacity(roots.len() * es);
    for &c in roots.iter() {
        let d = node_data(a, &a.nodes[c as usize]);
        data.extend_from_slice(&d[..es]);
    }
    let (off, len) = a.add_bytes(&data);
    let dims_off = a.add_u32s(&[1, roots.len() as u32]);
    Some(a.push(Node {
        kind: JD_NDARRAY,
        cls,
        off,
        len,
        dims_off,
        ndims: 2,
        ..Default::default()
    }))
}

/// loadjson's list (the gateway's `json_list`): the fast paths (sscanf of a flat number
/// list, reshape of a uniform N-D block, the eval'd cell literal), else item by item and
/// joined when loadjson's join takes it. `depth` is the list nesting (the gateway's
/// `depth_`), which the FastArrayParser option thresholds on.
fn json_list(v: &Value, a: &mut Arena, ctx: &mut Ctx, pos: &mut Pos, m: &Mode, depth: i32) -> i32 {
    let items: &[Value] = match v.as_array() {
        Ok(x) => x,
        Err(_) => return a.null(),
    };

    if items.is_empty() {
        // mxCreateCellMatrix(0, 1)
        let first = a.add_i32s(&[]);
        return a.push(Node {
            kind: JD_CELL,
            first,
            count: 0,
            ..Default::default()
        });
    }

    // (an integer above 2^53 inside: loadjson reads the list item by item, to keep it)
    let big = has_big(v);
    let mut noeval = false;

    if !big && m.fastarray >= 1 && depth >= m.fastarray {
        let mut sc = Scan::default();
        scan(v, &mut sc, 1);

        if !sc.quote {
            if sc.depth == 1 {
                let numbers = items
                    .iter()
                    .all(|x| x.is_number() || (x.is_string() && special(str_of(x).unwrap_or(b""))));
                if numbers {
                    // sscanf of the flat list: a 1 x n row of doubles
                    let mut data: Vec<u8> = Vec::with_capacity(items.len() * 8);
                    for x in items {
                        data.extend_from_slice(&number_of(x).to_le_bytes());
                    }
                    let (off, len) = a.add_bytes(&data);
                    let dims_off = a.add_u32s(&[1, items.len() as u32]);
                    return a.push(Node {
                        kind: JD_NDARRAY,
                        cls: JD_CL_DOUBLE,
                        off,
                        len,
                        dims_off,
                        ndims: 2,
                        ..Default::default()
                    });
                }
            }

            let mut dims: Vec<usize> = Vec::new();
            let mut uniform = false;
            let mut ragged = false;
            let mut want = 0.0f64;

            if sc.depth >= 2 && items[0].is_array() {
                let (u, r, w) = bracket_verdict(v, sc.depth);
                uniform = u;
                ragged = r;
                want = w;
            }

            // parsendarray's reshape(obj, dims) needs as many numbers as the dims hold
            if ragged
                || (uniform && (!rectangular(v, 0, &mut dims) || leaf_count(v) as f64 != want))
            {
                noeval = true;
            } else if uniform {
                // an N-D array: element (i, j, ...) is list[i][j]..., row-major flattened
                let mut flat = Vec::new();
                flatten(v, &mut flat);
                let mut rev: Vec<usize> = dims.iter().rev().copied().collect();
                while rev.len() > 2 && *rev.last().unwrap() == 1 {
                    rev.pop();
                }
                dims = rev.iter().rev().copied().collect();
                let data: Vec<u8> = flat.iter().flat_map(|x| x.to_le_bytes()).collect();
                let cm = rowmajor_to_colmajor(&data, &dims, 8);
                let (off, len) = a.add_bytes(&cm);
                let md: Vec<u32> = dims.iter().map(|&d| d as u32).collect();
                let dims_off = a.add_u32s(&md);
                return a.push(Node {
                    kind: JD_NDARRAY,
                    cls: JD_CL_DOUBLE,
                    off,
                    len,
                    dims_off,
                    ndims: md.len() as i32,
                    ..Default::default()
                });
            }
        }

        if !sc.colon && !sc.evalbad && !noeval {
            // loadjson evaluates the list as a cell literal, then unescapes each item
            let c = eval_cell(v, a, m);
            let cell = a.nodes[c as usize];
            let kids = child_indices(a, cell.first, cell.count);
            let mut un: Vec<i32> = Vec::with_capacity(kids.len());
            for &k in &kids {
                un.push(unescape_item(a, k, m));
            }
            let cfirst = a.add_i32s(&un);
            let c2 = a.push(Node {
                kind: JD_CELL,
                first: cfirst,
                count: un.len() as i32,
                ..Default::default()
            });

            // then SimplifyCell's join, as for any list
            let ne = un.len();
            if m.simplify && ne > 0 {
                if let Some(joined) = json_join(a, &un, m) {
                    return joined;
                }
            }
            let _ = c;
            return c2;
        }
    }

    // item by item, then joined when all are doubles, or all structs, of one size
    let mut roots: Vec<i32> = Vec::with_capacity(items.len());
    let mut objects = true;
    let mut annotations = true;

    for (k, x) in items.iter().enumerate() {
        pos.path.push(k as u32);
        // whether this item was a decoded annotation (the gateway's decoded.count):
        // checked while the path is the item's, before the conversion descends
        let decoded = pos.decoded_here();
        let obj = x.is_object() && x.size() > 0;
        let idx = convert_json(x, a, ctx, pos, m, depth);
        pos.path.pop();
        objects &= obj;
        annotations &= obj && decoded;
        roots.push(idx);
    }

    // objects are structs to loadjson's join, also those jdatadecode turns into arrays
    if m.simplify && objects {
        if let Some(r) = object_join(a, items, &roots, annotations, m) {
            return r;
        }
    }

    let anyobj = items.iter().any(|x| x.is_object());

    if m.simplify && big {
        if let Some(row) = unify_ints(a, &mut roots) {
            return row;
        }
    }

    if m.simplify && !anyobj {
        if let Some(joined) = json_join(a, &roots, m) {
            return joined;
        }
    }

    let first = a.add_i32s(&roots);
    a.push(Node {
        kind: JD_CELL,
        first,
        count: roots.len() as i32,
        ..Default::default()
    })
}

/// An object as loadjson reads it (the gateway's `object` with `json_` set): the fields
/// in first-seen order, the last value of a repeated name winning. An empty object is
/// `[]` (loadjson, as loadbj). A `_..._` member sets `needdecode`.
fn object_json(
    pairs: &[(Key, Value)],
    a: &mut Arena,
    ctx: &mut Ctx,
    pos: &mut Pos,
    _m: &Mode,
    depth: i32,
) -> i32 {
    if pairs.is_empty() {
        // {} leaves loadjson's object as [] (mxCreateDoubleMatrix(0, 0))
        return zeros(a, JD_CL_DOUBLE, 0, 0);
    }

    for (k, _) in pairs {
        if crate::jdata::jdata_keyword(k.as_bytes()) {
            ctx.needdecode = true;
        }
    }

    let mut names: Vec<&[u8]> = Vec::new();
    let mut vals: Vec<&Value> = Vec::new();
    for (k, v) in pairs {
        let name = k.as_bytes();
        match names.iter().position(|n| *n == name) {
            Some(p) => vals[p] = v,
            None => {
                names.push(name);
                vals.push(v);
            }
        }
    }

    let fields_off = {
        let off = a.bytes.len() as i32;
        for n in &names {
            a.bytes.extend_from_slice(&(n.len() as u32).to_le_bytes());
            a.bytes.extend_from_slice(n);
        }
        off
    };

    let mut roots: Vec<i32> = Vec::with_capacity(vals.len());
    for (k, v) in vals.iter().enumerate() {
        pos.path.push(k as u32);
        let idx = convert_json(v, a, ctx, pos, _m, depth);
        pos.path.pop();
        roots.push(idx);
    }

    let first = a.add_i32s(&roots);
    a.push(Node {
        kind: JD_STRUCT,
        first,
        count: roots.len() as i32,
        fields_off,
        nfields: names.len() as i32,
        ..Default::default()
    })
}

#[cfg(test)]
mod dbg_sa2 {
    use super::*;

    fn dump(a: &Arena, idx: i32, pre: &str) {
        let nd = &a.nodes[idx as usize];
        println!(
            "{pre}kind={} cls={} count={} ndims={} len={}",
            nd.kind, nd.cls, nd.count, nd.ndims, nd.len
        );
        if nd.kind == JD_CELL || nd.kind == JD_STRUCT {
            let kids = child_indices(a, nd.first, nd.count);
            for (i, k) in kids.iter().enumerate() {
                dump(a, *k, &format!("{pre}  [{i}]: "));
            }
        }
    }

    #[test]
    fn dbg_doc() {
        let s = "[ [ [ [1] ] ], [ [ [2], [3] ] ] ]";
        let v: jdai::value::Value =
            jdai::json::parse_bytes(s.as_bytes(), &Default::default()).unwrap();
        let mut arena = Arena::new();
        let mut ctx = Ctx::new(true);
        let mut pos = Pos::new(Vec::new(), &[]);
        let m = Mode::new(true, true, 1, true);
        let idx = convert_json(&v, &mut arena, &mut ctx, &mut pos, &m, 0);
        dump(&arena, idx, "root: ");
    }
}
