// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The Value → node-tree conversion: the Rust port of the load direction of jdi's
//! `bindings/matlab/jdai_mex.cpp` `Converter`, for loadbj.
//!
//! It decides what each `Value` becomes — a MATLAB class, a cell, a struct, an N-D
//! array, a sparse array — and writes that into an [`Arena`](crate::node::Arena); the
//! shim materialises the arena into mxArrays with the host's `mex.h`. The rules follow
//! the gateway: a null is `[]`, a bool a logical, a number the scalar of its type (half
//! as a single, as loadbj has no half class), a string the bytes as a char row, a JData
//! array its typed N-D values (column-major, 1-D as a row, complex split into planes),
//! a list joined by loadbj's rule when its items are numbers of one size and a cell
//! otherwise, an object a struct (fields in first-seen order, the last value of a
//! repeated name winning, `_..._` members setting `needdecode`), a `_ByteStream_`
//! object a uint8 row, a structure-of-arrays record an N×1 struct array, and a decoded
//! sparse array a MATLAB sparse.

use crate::node::{
    Arena, Node, JD_CL_CHAR, JD_CL_DOUBLE, JD_CL_LOGICAL, JD_CL_SINGLE, JD_NDARRAY, JD_NULL,
    JD_SCALAR, JD_SOA, JD_SOA_CELL, JD_SPARS, JD_STRUCT,
};
use jdai::dtype::DType;
use jdai::value::{Key, NdArray, Order, Value};
use std::borrow::Cow;

/// What the conversion carries besides the arena: the gateway's `needdecode` (a `_..._`
/// member that is not a decoded annotation sets it) and the SimplifyCell option (on by
/// default; the gateway's `simplifycell_`).
pub struct Ctx {
    pub needdecode: bool,
    pub simplify: bool,
    /// loadmsgpack's rules: an extension a `struct('type', int8, 'data', uint8 row)`,
    /// an empty object `struct()` (the gateway's `msgpack_`).
    pub msgpack: bool,
    /// loadyaml's rules: a list a cell simplified as yaml_simplify_cell does, an empty
    /// object `struct()`, a binary `_ByteStream_` read as text (the gateway's `yaml_`).
    pub yaml: bool,
    /// Set when a value has no mxArray form and the gateway would raise
    /// `jdai:unsupported` (an extension that is not a complex number, a
    /// column-major SoA count). The conversion fills it in and carries on; the
    /// entry point checks it after converting and returns the error, so the
    /// fallback never panics (and never prints to the console).
    pub unsupported: Option<String>,
    /// MATLAB (not Octave): a string that is valid UTF-8 becomes its UTF-16 code units,
    /// as loadbj.m, loadmsgpack.m and loadyaml.m leave text there (the gateway's `utf8_`);
    /// other strings, and every string in Octave, stay their bytes.
    pub utf8: bool,
}

impl Ctx {
    pub fn new(simplify: bool) -> Ctx {
        Ctx {
            needdecode: false,
            simplify,
            msgpack: false,
            yaml: false,
            unsupported: None,
            utf8: !crate::ffi::host_octave(),
        }
    }
}

/// A string's char node: its UTF-16 code units in MATLAB when it is valid UTF-8 (a
/// non-ASCII one was handed over as its bytes, each a char), else the bytes (the
/// gateway's `text` for loadbj: "each string that is valid UTF-8, else its bytes").
fn text_node(s: &[u8], a: &mut Arena, ctx: &Ctx) -> i32 {
    if ctx.utf8 && !s.is_ascii() {
        if let Ok(t) = std::str::from_utf8(s) {
            let units: Vec<u32> = t.encode_utf16().map(u32::from).collect();
            return a.text_codes(&units);
        }
    }
    a.chars(s)
}

/// The tree position the conversion is at, and the paths the JData decoder decoded:
/// the gateway's `list` classifies an item by the value it parsed (`is_object`), not by
/// what the decode left, so a decoded annotation still counts as a struct there.
/// `dmap` holds the decoded values by path (the gateway's `decoded` map): loadjson's
/// conversion checks it before converting a node, as the gateway's `object` does.
pub struct Pos<'a> {
    pub path: Vec<u32>,
    pub decoded: &'a [Vec<u32>],
    pub dmap: &'a std::collections::HashMap<Vec<u32>, jdai::value::Value>,
}

static EMPTY_DECODED: std::sync::OnceLock<std::collections::HashMap<Vec<u32>, jdai::value::Value>> =
    std::sync::OnceLock::new();

fn empty_decoded() -> &'static std::collections::HashMap<Vec<u32>, jdai::value::Value> {
    EMPTY_DECODED.get_or_init(std::collections::HashMap::new)
}

impl<'a> Pos<'a> {
    /// A position with no decoded-value map (loadbj: the tree comes rewritten).
    pub(crate) fn new(path: Vec<u32>, decoded: &'a [Vec<u32>]) -> Pos<'a> {
        Pos {
            path,
            decoded,
            dmap: empty_decoded(),
        }
    }

    /// Whether the node at the current path was a decoded annotation.
    pub(crate) fn decoded_here(&self) -> bool {
        self.decoded.contains(&self.path)
    }

    /// The value the decoder left at the current path, when it decoded an annotation there.
    /// The result outlives the borrow of `self`: it comes from the map, not the position.
    pub(crate) fn decoded_value(&self) -> Option<&'a jdai::value::Value> {
        let dmap: &'a std::collections::HashMap<Vec<u32>, jdai::value::Value> = self.dmap;
        dmap.get(&self.path)
    }
}

/// The MATLAB class of a `DType` as loadbj reads it (the gateway's `class_of`): half is
/// a single (loadbj has no half class), bool a logical, char and byte uint8.
pub(crate) fn class_of(t: DType) -> i32 {
    match t {
        DType::Int8 => crate::node::JD_CL_INT8,
        DType::UInt8 => crate::node::JD_CL_UINT8,
        DType::Int16 => crate::node::JD_CL_INT16,
        DType::UInt16 => crate::node::JD_CL_UINT16,
        DType::Int32 => crate::node::JD_CL_INT32,
        DType::UInt32 => crate::node::JD_CL_UINT32,
        DType::Int64 => crate::node::JD_CL_INT64,
        DType::UInt64 => crate::node::JD_CL_UINT64,
        DType::Single | DType::Half => JD_CL_SINGLE,
        DType::Double => JD_CL_DOUBLE,
        DType::Bool => JD_CL_LOGICAL,
        _ => crate::node::JD_CL_UINT8,
    }
}

/// Convert a `Value` into the arena, returning its node index (the gateway's
/// `Converter::convert`). The tree arrives with its annotated arrays already decoded
/// ([`crate::jdata::decode_tree`]); `pos` carries the tree position and the decoded
/// paths, so a list still classifies a decoded annotation as the struct it parsed as.
pub fn convert(v: &Value, a: &mut Arena, ctx: &mut Ctx, pos: &mut Pos) -> i32 {
    match v {
        Value::Null => a.null(),
        Value::Bool(b) => a.scalar(JD_CL_LOGICAL, *b as i64, 0.0),
        Value::Number(n) => number_node(n, a),
        Value::String(bytes) => text_node(bytes, a, ctx),
        // a BigNum is a JData byte stream: loadbj reads it as the bytes (a char row
        // here; the _ByteStream_ field case is handled by the object conversion)
        Value::BigNum(bytes) => a.chars(bytes),
        Value::Nd(nd) => ndarray_node(nd, a),
        Value::Array(items) => {
            if ctx.yaml {
                yaml_list(items.as_slice(), a, ctx, pos)
            } else {
                list_node(items.as_slice(), a, ctx, pos)
            }
        }
        Value::Object(pairs) => object_node(pairs, a, ctx, pos),
        Value::Ext(e) => {
            if ctx.msgpack {
                ext_msgpack_node(e, a)
            } else {
                extension_node(e, a, ctx)
            }
        }
    }
}

/// A number as the 1x1 scalar of its type (the gateway's `scalar_of`).
pub(crate) fn number_node(n: &jdai::value::Number, a: &mut Arena) -> i32 {
    let t = n.dtype();
    match t {
        DType::Double => a.scalar(JD_CL_DOUBLE, 0, n.as_f64()),
        DType::Single | DType::Half => a.scalar(JD_CL_SINGLE, 0, n.as_f64()),
        DType::Bool => a.scalar(JD_CL_LOGICAL, n.as_u64() as i64, 0.0),
        _ => a.scalar(class_of(t), n.as_i64(), 0.0),
    }
}

/// An N-D array as a typed N-D node, its data column-major as MATLAB lays it out (the
/// gateway's `array_of`): a char dtype a char array, a 1-D array a row, complex values
/// split into real and imaginary planes. A row-major-stored array is transposed as it
/// is written into the arena — one pass straight into the final buffer the shim copies
/// from, with no intermediate array and no per-element accessor calls.
pub(crate) fn ndarray_node(nd: &NdArray, a: &mut Arena) -> i32 {
    // half is read as single (class_of): widened first, as the node's data must be
    // 4-byte floats (its 2-byte elements were copied as they were, read back as junk)
    if nd.dtype == DType::Half {
        if let Ok(w) = jdai::ndops::cast(nd, DType::Single) {
            return ndarray_node(&w, a);
        }
    }

    // a 1-D typed array reads as a row (loadbj's typecast)
    let dims: Vec<u32> = if nd.dims.len() == 1 {
        vec![1, nd.dims[0] as u32]
    } else {
        nd.dims.iter().map(|&d| d as u32).collect()
    };

    let es = nd.dtype.size();
    // MATLAB wants column-major; a row-major-stored (and not order-free) array
    // is transposed into the arena as it is written
    let reorder = nd.order == Order::RowMajor && !nd.order_free();
    let src = nd.bytes();

    // a char dtype is a char array (a byte, B, is a uint8 as the spec has it)
    if nd.dtype == DType::Char {
        let (off, len, _) = if reorder {
            reorder_into(a, src, &nd.dims, es, false)
        } else {
            let (o, l) = a.add_bytes(src);
            (o, l, -1)
        };
        let dims_off = a.add_u32s(&dims);
        return a.push(Node {
            kind: JD_NDARRAY,
            cls: JD_CL_CHAR,
            off,
            len,
            dims_off,
            ndims: dims.len() as i32,
            ..Default::default()
        });
    }

    let dims_off = a.add_u32s(&dims);

    // a complex array's two planes, split out of the interleaved pairs; the
    // real plane is `off`/`len`, the imaginary one at `imag_off` with the same
    // length. A row-major array splits and transposes in the same pass.
    let (off, len, imag_off) = if nd.complex {
        if reorder {
            let (ro, rl, io) = reorder_into(a, src, &nd.dims, es, true);
            (ro, rl, io)
        } else {
            // the interleaved pairs split into the two planes as they copy
            let count: usize = nd.dims.iter().map(|&d| d as usize).product();
            let (ro, rl) = a.reserve(count * es);
            let (io, _) = a.reserve(count * es);
            // the two planes, borrowed as one mutable split at the second's start
            let (left, right) = a.bytes.split_at_mut(io as usize);
            let re_p = &mut left[ro as usize..];
            let im_p = &mut right[..rl as usize];
            for k in 0..count {
                let s = &src[k * 2 * es..k * 2 * es + 2 * es];
                let (r, i) = s.split_at(es);
                re_p[k * es..k * es + es].copy_from_slice(r);
                im_p[k * es..k * es + es].copy_from_slice(i);
            }
            (ro, rl, io)
        }
    } else if reorder {
        let (ro, rl, _) = reorder_into(a, src, &nd.dims, es, false);
        (ro, rl, -1)
    } else {
        let (o, l) = a.add_bytes(src);
        (o, l, -1)
    };

    a.push(Node {
        kind: JD_NDARRAY,
        cls: class_of(nd.dtype),
        off,
        len,
        dims_off,
        ndims: dims.len() as i32,
        imag_off,
        complex: i32::from(nd.complex),
        ..Default::default()
    })
}

/// Transpose `src` (n elements of `es` bytes, stored row-major) into a reserved
/// arena range laid out column-major: the source is walked in its own memory
/// order — the last axis fastest — and every element is written straight into
/// its final position, so the reorder costs one pass and no intermediate
/// buffer. With `split`, each source element is an interleaved real/imaginary
/// pair of `es` bytes and the two planes are filled by the same walk (the real
/// plane first, then the imaginary one).
fn reorder_into(
    a: &mut Arena,
    src: &[u8],
    dims: &[u64],
    es: usize,
    split: bool,
) -> (i32, i32, i32) {
    let n = dims.len();
    let count: usize = dims.iter().map(|&d| d as usize).product();

    // the destination strides, column-major
    let mut dst = vec![0usize; n];
    let mut acc = 1usize;
    for k in 0..n {
        dst[k] = acc;
        acc *= dims[k] as usize;
    }

    let (off, len) = a.reserve(if split { 2 * count * es } else { count * es });
    // borrow the reserved range as one mutable slice, split into the two planes
    let (re_p, mut im_p) = {
        let base = &mut a.bytes[off as usize..off as usize + len as usize];
        if split {
            let (r, i) = base.split_at_mut(count * es);
            (r, Some(i))
        } else {
            (base, None)
        }
    };

    let esrc = if split { 2 * es } else { es };

    // the source strides, row-major: the position of the element at the
    // coordinates the destination walk carries
    let mut srcs = vec![0usize; n];
    let mut acc = 1usize;
    for k in (0..n).rev() {
        srcs[k] = acc;
        acc *= dims[k] as usize;
    }

    // One thread per megabyte of payload, up to the codec worker count: each
    // owns a slab of the destination (its own slice, the writes disjoint),
    // walks the slab in column-major order and reads the element it needs out
    // of the source by its row-major position. A small array stays on one
    // thread — starting them costs more than the copy.
    let total = count * es * if split { 2 } else { 1 };
    let nt = std::cmp::min(
        jdai_codecs::parallel::threads(),
        std::cmp::max(1, total >> 20),
    );

    if nt <= 1 || count == 0 {
        reorder_walk(&mut [re_p], &mut im_p, src, dims, &dst, es, esrc, split);
    } else {
        // the slab boundaries in destination elements
        let bounds: Vec<usize> = (0..=nt).map(|k| count * k / nt).collect();

        std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(nt);
            // cut the destination into one slab per thread, each its own slice
            // (the writes are then disjoint without any unsafe): the real plane
            // and, when split, the imaginary one, at the slab boundaries
            let mut r_re = re_p;
            let mut r_im = im_p;
            for k in 0..nt {
                let numel = bounds[k + 1] - bounds[k];
                if numel == 0 {
                    continue;
                }
                let (my_re, rest_re) = r_re.split_at_mut(numel * es);
                r_re = rest_re;
                // the imaginary plane, cut the same way (an owned Option in and
                // out, so no borrow outlives the cut)
                let (my_im, r_im2) = match r_im {
                    Some(r) => {
                        let (m, rest) = r.split_at_mut(numel * es);
                        (Some(m), Some(rest))
                    }
                    None => (None, None),
                };
                r_im = r_im2;
                let (d0, d1) = (bounds[k], bounds[k + 1]);
                // the strides travel with the thread (they are small, and the
                // closure cannot borrow them across the spawns)
                let srcs_c = srcs.clone();
                let dims_c = dims.to_vec();
                hs.push(s.spawn(move || {
                    reorder_slab(my_re, my_im, src, &dims_c, &srcs_c, d0, d1, es, esrc, split);
                }));
            }
            for h in hs {
                let _ = h.join();
            }
        });
    }

    // the node's length is one plane's; the imaginary plane starts where the
    // real one ends
    (
        off,
        if split { len / 2 } else { len },
        if split { off + len / 2 } else { -1 },
    )
}

/// Fill the destination from the source with one walk: the source in its own
/// memory order (the last axis fastest), every element written straight into
/// its column-major position. `re`/`im` are the destination's real plane and,
/// for a complex array, its imaginary one.
#[allow(clippy::too_many_arguments)]
fn reorder_walk(
    re: &mut [&mut [u8]],
    im: &mut Option<&mut [u8]>,
    src: &[u8],
    dims: &[u64],
    dst: &[usize],
    es: usize,
    esrc: usize,
    split: bool,
) {
    let n = dims.len();
    let count: usize = dims.iter().map(|&d| d as usize).product();
    let mut idx = vec![0usize; n];

    for p in 0..count {
        let mut d = 0usize;
        for k in 0..n {
            d += idx[k] * dst[k];
        }

        let q = &src[p * esrc..p * esrc + esrc];
        let o = d * es;
        if split {
            let (r, i) = q.split_at(es);
            re[0][o..o + es].copy_from_slice(r);
            if let Some(ip) = im.as_mut() {
                ip[o..o + es].copy_from_slice(i);
            }
        } else {
            re[0][o..o + es].copy_from_slice(q);
        }

        // carry into the next axis of the row-major memory order, starting
        // from the fastest one, and stop once it wraps around past the slowest
        let mut m = n - 1;
        loop {
            idx[m] += 1;
            if idx[m] < dims[m] as usize {
                break;
            }
            idx[m] = 0;
            if m == 0 {
                break;
            }
            m -= 1;
        }
    }
}

/// Fill one destination slab (elements `d0..d1`, column-major, the first axis
/// fastest) from the source, reading each element by its row-major position.
/// The slab is the thread's own slice, so the writes are disjoint.
#[allow(clippy::too_many_arguments)]
fn reorder_slab(
    re: &mut [u8],
    mut im: Option<&mut [u8]>,
    src: &[u8],
    dims: &[u64],
    srcs: &[usize],
    d0: usize,
    d1: usize,
    es: usize,
    esrc: usize,
    split: bool,
) {
    let n = dims.len();
    let mut idx = vec![0usize; n];
    // the slab's first element's coordinates: d0 is a column-major position,
    // so the first axis runs fastest and each modulus is that axis's extent
    let mut p = d0;
    for j in 0..n {
        idx[j] = p % dims[j] as usize;
        p /= dims[j] as usize;
    }

    for d in d0..d1 {
        let mut sp = 0usize;
        for j in 0..n {
            sp += idx[j] * srcs[j];
        }
        let q = &src[sp * esrc..sp * esrc + esrc];
        let o = (d - d0) * es;
        if split {
            let (r, i) = q.split_at(es);
            re[o..o + es].copy_from_slice(r);
            if let Some(ip) = im.as_mut() {
                ip[o..o + es].copy_from_slice(i);
            }
        } else {
            re[o..o + es].copy_from_slice(q);
        }

        // carry into the next axis of the column-major order
        let mut m = 0;
        loop {
            idx[m] += 1;
            if idx[m] < dims[m] as usize {
                break;
            }
            idx[m] = 0;
            if m + 1 == n {
                break;
            }
            m += 1;
        }
    }
}

/// A BJData extension value (the gateway's `extension`): complex64 (type 8) a single
/// complex, complex128 (type 9) a double complex. Anything else the gateway refuses —
/// it raises `jdai:unsupported`, and jsonlab's `.m` code takes the input over — so
/// this records that in `ctx` (the entry point returns the error) and leaves a null
/// in its place; it does not panic.
pub(crate) fn extension_node(e: &jdai::value::Extension, a: &mut Arena, ctx: &mut Ctx) -> i32 {
    match e.type_id {
        8 if e.bytes.len() == 8 => {
            let re = f32::from_le_bytes(e.bytes[0..4].try_into().unwrap());
            let im = f32::from_le_bytes(e.bytes[4..8].try_into().unwrap());
            a.complex_scalar(JD_CL_SINGLE, re as f64, im as f64)
        }
        9 if e.bytes.len() == 16 => {
            let re = f64::from_le_bytes(e.bytes[0..8].try_into().unwrap());
            let im = f64::from_le_bytes(e.bytes[8..16].try_into().unwrap());
            a.complex_scalar(JD_CL_DOUBLE, re, im)
        }
        _ => {
            ctx.unsupported = Some("extension values other than complex numbers".to_string());
            a.null()
        }
    }
}

/// A MessagePack extension as loadmsgpack.m builds it (the gateway's `msgpack_` Ext
/// case): `struct('type', int8, 'data', uint8 row)` — the type the signed marker byte,
/// the data the payload bytes (a `1x0` uint8 when there are none).
fn ext_msgpack_node(e: &jdai::value::Extension, a: &mut Arena) -> i32 {
    // the type: the marker byte reinterpreted as a signed int8
    let t = e.type_id as i64 as i8 as i64;
    let type_node = a.scalar(crate::node::JD_CL_INT8, t, 0.0);

    // the data: the payload as a uint8 row (1x0 when empty)
    let (off, len) = a.add_bytes(&e.bytes);
    let dims_off = a.add_u32s(&[1, e.bytes.len() as u32]);
    let data_node = a.push(Node {
        kind: JD_NDARRAY,
        cls: crate::node::JD_CL_UINT8,
        off,
        len,
        dims_off,
        ndims: 2,
        ..Default::default()
    });

    // the two field names, then the struct over the two children
    let fields_off = {
        let off = a.bytes.len() as i32;
        for n in [&b"type"[..], &b"data"[..]] {
            a.bytes.extend_from_slice(&(n.len() as u32).to_le_bytes());
            a.bytes.extend_from_slice(n);
        }
        off
    };
    let first = a.add_i32s(&[type_node, data_node]);

    a.push(Node {
        kind: JD_STRUCT,
        first,
        count: 2,
        fields_off,
        nfields: 2,
        ..Default::default()
    })
}

/// A list (the gateway's `list`): items converted, then joined by loadbj's rule when
/// they are numbers of one size, a cell otherwise.
fn list_node(items: &[Value], a: &mut Arena, ctx: &mut Ctx, pos: &mut Pos) -> i32 {
    if items.is_empty() {
        let first = a.nodes.len() as i32;
        return a.cell(first, 0);
    }

    // each item converted, and classified for the join rule: 1 a number ([] included,
    // as the gateway's numeric_origin marks it), 2 a char or logical, 0 anything else
    // (a struct, sparse, cell or empty list keeps the cell). An item that parsed as an
    // object stays a struct even when the decode replaced it (the gateway's
    // `is_object` looks at the parsed value). The item roots are the nodes the
    // conversions returned — a subtree is not a contiguous run, so the cell carries
    // the roots as an index list.
    let mut roots: Vec<i32> = Vec::with_capacity(items.len());
    let mut num: Vec<u8> = Vec::with_capacity(items.len());
    for (i, it) in items.iter().enumerate() {
        pos.path.push(i as u32);
        let from_struct = matches!(it, Value::Object(_)) || pos.decoded_here();
        let idx = convert(it, a, ctx, pos);
        pos.path.pop();
        let n = &a.nodes[idx as usize];
        num.push(if from_struct || n.kind == JD_SPARS {
            0
        } else if n.kind == JD_NULL {
            1
        } else if n.cls == JD_CL_LOGICAL || n.cls == JD_CL_CHAR || n.kind == crate::node::JD_CHARS {
            2
        } else if n.kind == JD_SCALAR || n.kind == JD_NDARRAY {
            1
        } else {
            0
        });
        roots.push(idx);
    }
    let count = roots.len() as i32;

    if ctx.simplify && num.iter().all(|&x| x == 1) && count > 0 {
        // the items are lists ('[' items or typed arrays) or numbers, as loadbj.m tells
        // them apart
        let itemarrays = matches!(items[0], Value::Array(_) | Value::Nd(_));

        if let Some(row) = try_join(a, &roots, itemarrays) {
            return row;
        }
    }

    let first = a.add_i32s(&roots);
    a.cell(first, count)
}

/// A list as loadyaml.m builds it (the gateway's `yaml_list`): the items converted,
/// then simplified as yaml_simplify_cell does — all numeric scalars a row (real
/// doubles built directly, other classes MATLAB's horzcat), numeric vectors of one
/// length the rows of a matrix, structs with the same fields a struct array (horzcat);
/// anything else a 1xN cell. An empty list is a 0x0 cell.
fn yaml_list(items: &[Value], a: &mut Arena, ctx: &mut Ctx, pos: &mut Pos) -> i32 {
    if items.is_empty() {
        // loadyaml's empty list is a 0x0 cell (loadbj's is 0x1): the gateway's
        // mxCreateCellMatrix(0, 0). An empty cell with ndims 1 is the 0x0 one (mat_cell).
        let first = a.nodes.len() as i32;
        return a.push(Node {
            kind: crate::node::JD_CELL,
            first,
            count: 0,
            ndims: 1,
            ..Default::default()
        });
    }

    // each item converted, with the same position bookkeeping list_node uses
    let mut roots: Vec<i32> = Vec::with_capacity(items.len());
    for (i, it) in items.iter().enumerate() {
        pos.path.push(i as u32);
        let idx = convert(it, a, ctx, pos);
        pos.path.pop();
        roots.push(idx);
    }

    if !ctx.simplify {
        let first = a.add_i32s(&roots);
        return a.cell(first, roots.len() as i32);
    }

    let n = roots.len();

    // the classification yaml_simplify_cell does: scalars (numeric, one element),
    // vectors (numeric, 1xd or dx1, all of one length), structs (any struct)
    let mut scalars = true;
    let mut vectors = true;
    let mut structs = true;
    let mut len: i64 = 0;
    for (k, &r) in roots.iter().enumerate() {
        let nd = &a.nodes[r as usize];
        let ne = yaml_numel(a, nd);
        scalars &= yaml_isnum(nd) && ne == 1;
        vectors &= yaml_isnum(nd) && yaml_isvec(a, nd) && (k == 0 || ne == len);
        structs &= nd.kind == JD_STRUCT || nd.kind == crate::node::JD_STRUCTARRAY;
        if k == 0 {
            len = ne;
        }
    }

    // the vector branch needs every item a real double (the gateway's check)
    if vectors && !scalars {
        vectors = roots
            .iter()
            .all(|&r| yaml_real_double(&a.nodes[r as usize]));
    }

    if scalars {
        if roots
            .iter()
            .all(|&r| yaml_real_double(&a.nodes[r as usize]))
        {
            // a 1xn row of the scalars, built directly (horzcat of them); an item is
            // its first element's value, whether a scalar node or a 1x1 array (the
            // gateway reads mxGetPr(mx[k])[0] of each)
            let mut data: Vec<u8> = Vec::with_capacity(n * 8);
            for &r in &roots {
                let v = yaml_f64s(&a.nodes[r as usize], a);
                data.extend_from_slice(&v[0].to_le_bytes());
            }
            let (off, dl) = a.add_bytes(&data);
            let dims_off = a.add_u32s(&[1, n as u32]);
            return a.push(Node {
                kind: JD_NDARRAY,
                cls: JD_CL_DOUBLE,
                off,
                len: dl,
                dims_off,
                ndims: 2,
                ..Default::default()
            });
        }
        // scalars of other classes: MATLAB's horzcat ([c{:}])
        return horzcat_node(a, &roots);
    }

    if vectors {
        // an n x len matrix, item k its row k (all real doubles, one length)
        let mut data: Vec<u8> = vec![0u8; n * len as usize * 8];
        for (k, &r) in roots.iter().enumerate() {
            // the classification gives every item exactly `len` values
            let src = yaml_f64s(&a.nodes[r as usize], a);
            for (j, &x) in src.iter().enumerate() {
                let at = (j * n + k) * 8;
                data[at..at + 8].copy_from_slice(&x.to_le_bytes());
            }
        }
        let (off, dl) = a.add_bytes(&data);
        let dims_off = a.add_u32s(&[n as u32, len as u32]);
        return a.push(Node {
            kind: JD_NDARRAY,
            cls: JD_CL_DOUBLE,
            off,
            len: dl,
            dims_off,
            ndims: 2,
            ..Default::default()
        });
    }

    if structs {
        // structs with the same fields (in any order): a struct array ([c{:}])
        let mut same = true;
        let f0: Vec<&[u8]> = yaml_fields(&a.nodes[roots[0] as usize], a);
        for &r in &roots[1..] {
            if yaml_fields(&a.nodes[r as usize], a) != f0 {
                same = false;
                break;
            }
        }
        if same {
            return horzcat_node(a, &roots);
        }
    }

    // anything else: a 1xN cell
    let first = a.add_i32s(&roots);
    a.cell(first, n as i32)
}

/// MATLAB's horzcat of the nodes `roots` as one node (the gateway's `horzcat`, which
/// calls the MATLAB function): the shim materialises the children and horzcat's them;
/// a refusal there is `jdai:unsupported`, as the gateway's is.
fn horzcat_node(a: &mut Arena, roots: &[i32]) -> i32 {
    let first = a.add_i32s(roots);
    a.push(Node {
        kind: crate::node::JD_HORZCAT,
        first,
        count: roots.len() as i32,
        ..Default::default()
    })
}

/// The field names of a struct node, in the gateway's `sorted_fields` order (mxGetFieldNameByNumber's,
/// sorted — the struct's fields are already in first-seen order, so this is a sort of them).
fn yaml_fields<'a>(nd: &'a Node, a: &'a Arena) -> Vec<&'a [u8]> {
    let mut names: Vec<&[u8]> = Vec::with_capacity(nd.nfields.max(0) as usize);
    let mut at = nd.fields_off as usize;
    for _ in 0..nd.nfields.max(0) {
        let ln = u32::from_le_bytes(a.bytes[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        names.push(&a.bytes[at..at + ln]);
        at += ln;
    }
    names.sort();
    names
}

/// Whether a node is a MATLAB numeric (mxIsNumeric: not a char, a logical, a struct, a
/// cell or a string; a sparse numeric is numeric, a sparse logical is not).
fn yaml_isnum(nd: &Node) -> bool {
    match nd.kind {
        JD_SCALAR | JD_NDARRAY | JD_SPARS => nd.cls != JD_CL_CHAR && nd.cls != JD_CL_LOGICAL,
        _ => false,
    }
}

/// Whether a node is a MATLAB vector (mxIsVector: 1xN or Nx1, at least one element).
fn yaml_isvec(a: &Arena, nd: &Node) -> bool {
    if nd.kind == JD_SPARS {
        // a sparse: rows `i`, cols `nfields` (the shim's mat_sparse)
        let (r, c) = (nd.i.max(0) as u64, nd.nfields.max(0) as u64);
        return (r == 1 || c == 1) && r * c > 0;
    }
    let d = node_size(a, nd);
    d.len() == 2 && (d[0] == 1 || d[1] == 1) && (d[0] as i64 * d[1] as i64) > 0
}

/// The number of elements of a node (mxGetNumberOfElements).
fn yaml_numel(a: &Arena, nd: &Node) -> i64 {
    match nd.kind {
        JD_SCALAR => 1,
        JD_NULL => 0,
        crate::node::JD_CHARS | crate::node::JD_TEXT => nd.len.max(0) as i64,
        JD_NDARRAY | crate::node::JD_STRUCTARRAY => {
            node_size(a, nd).iter().map(|&d| d as i64).product()
        }
        JD_SPARS => nd.i.max(0) * nd.nfields.max(0) as i64,
        _ => 0,
    }
}

/// Whether a node is a real double (the gateway's `real_double`: mxIsDouble, not
/// complex, not sparse). A 1x1 scalar node is a double too (its class is the node's).
fn yaml_real_double(nd: &Node) -> bool {
    (nd.kind == JD_NDARRAY || nd.kind == JD_SCALAR) && nd.cls == JD_CL_DOUBLE && nd.complex == 0
}

/// A real-double node's values as f64s (its bytes; a scalar node carries its value in
/// `d`). The vector branch only calls this on nodes `yaml_real_double` accepted.
fn yaml_f64s(nd: &Node, a: &Arena) -> Vec<f64> {
    if nd.kind == JD_SCALAR {
        return vec![nd.d];
    }
    let src = &a.bytes[nd.off as usize..nd.off as usize + nd.len as usize];
    src.chunks_exact(8)
        .map(|w| f64::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

/// MATLAB's size of a node's array, without trailing singleton dims beyond 2 (the
/// gateway's `size_of`). A [] is 0x0, so a list of nulls is never joined (its items'
/// numel is 0, as the gateway's join refuses empty items).
pub(crate) fn node_size(a: &Arena, nd: &Node) -> Vec<u32> {
    match nd.kind {
        JD_SCALAR => vec![1, 1],
        crate::node::JD_NULL => vec![0, 0],
        crate::node::JD_CHARS | crate::node::JD_TEXT => vec![1, nd.len.max(0) as u32],
        JD_NDARRAY | crate::node::JD_STRUCTARRAY => {
            let mut d: Vec<u32> = (0..nd.ndims)
                .map(|k| {
                    let off = (nd.dims_off + 4 * k) as usize;
                    u32::from_le_bytes(a.bytes[off..off + 4].try_into().unwrap())
                })
                .collect();
            while d.len() > 2 && *d.last().unwrap() == 1 {
                d.pop();
            }
            d
        }
        _ => Vec::new(),
    }
}

/// The bytes of one element of `cls`, as `to` (the join's class: mixed classes join as
/// doubles, everything else keeps its own).
pub(crate) fn scaled(src: &[u8], from: i32, to: i32, es: usize) -> Vec<u8> {
    if from == to {
        return src.to_vec();
    }

    let mut out = Vec::with_capacity(src.len());
    match (from, to) {
        (JD_CL_SINGLE, JD_CL_DOUBLE) => {
            for w in src.chunks_exact(4) {
                out.extend_from_slice(
                    &(f32::from_le_bytes(w.try_into().unwrap()) as f64).to_le_bytes(),
                );
            }
        }
        (JD_CL_DOUBLE, JD_CL_SINGLE) => {
            for w in src.chunks_exact(8) {
                let f = f64::from_le_bytes(w.try_into().unwrap()) as f32;
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        _ => {
            // integers and logicals: the value as the target's width, zero-extended
            let w = class_elem_size(from).min(8);
            for k in 0..src.len() / w {
                let u = u64::from_le_bytes(src[k * w..k * w + w].try_into().unwrap());
                out.extend_from_slice(&u.to_le_bytes()[..es]);
            }
        }
    }
    out
}

/// A scalar node's value as `es` bytes of the joined class `to`: floats from `d`,
/// integers and logicals from `i`.
pub(crate) fn scalar_elem(nd: &Node, to: i32, es: usize) -> Vec<u8> {
    let float = nd.cls == JD_CL_SINGLE || nd.cls == JD_CL_DOUBLE;
    let d = if float { nd.d } else { nd.i as f64 };

    match to {
        JD_CL_DOUBLE => d.to_le_bytes().to_vec(),
        JD_CL_SINGLE => (d as f32).to_le_bytes().to_vec(),
        _ => {
            let u = if float { d as i64 as u64 } else { nd.i as u64 };
            u.to_le_bytes()[..es].to_vec()
        }
    }
}

pub(crate) fn class_elem_size(cls: i32) -> usize {
    match cls {
        JD_CL_SINGLE => 4,
        JD_CL_DOUBLE => 8,
        crate::node::JD_CL_INT8 | crate::node::JD_CL_UINT8 | JD_CL_CHAR => 1,
        crate::node::JD_CL_INT16 | crate::node::JD_CL_UINT16 => 2,
        crate::node::JD_CL_INT32 | crate::node::JD_CL_UINT32 => 4,
        _ => 8,
    }
}

/// loadbj's join of same-sized numbers (the gateway's `join`): the items must have one
/// size and be complex alike; empty items and complex joins are left to the cell.
/// Numbers make a row, one-number lists a column, 1×d rows an n×d matrix, and anything
/// else an n×d1×…×dk array; mixed classes join as doubles. `None` when loadbj keeps
/// the cell. `roots` are the items' node indices.
fn try_join(a: &mut Arena, roots: &[i32], itemarrays: bool) -> Option<i32> {
    let n = roots.len();
    let root = &a.nodes[roots[0] as usize];
    let d0 = node_size(a, root);
    let numel: usize = d0.iter().map(|&d| d as usize).product();

    if numel == 0 {
        return None; // empty items are not joined (loadbj.m keeps them in a cell)
    }
    if root.complex != 0 {
        return None; // rare: left to loadbj.m's own result
    }

    let mut oneclass = true;
    for &r in &roots[1..] {
        let nd = &a.nodes[r as usize];
        if node_size(a, nd) != d0 || nd.complex != root.complex {
            return None;
        }
        oneclass &= nd.cls == root.cls;
    }

    // the class of the joined row: the first item's, or double when the classes mix
    let cls = if oneclass { root.cls } else { JD_CL_DOUBLE };
    let es = class_elem_size(cls);

    // each item's bytes as the joined class; a scalar node carries its value in the
    // node itself, so its element bytes are synthesised from `i`/`d`, and a [] the
    // gateway's null reads as one zero element
    let parts: Vec<Vec<u8>> = roots
        .iter()
        .map(|&r| {
            let nd = &a.nodes[r as usize];
            match nd.kind {
                JD_SCALAR => scalar_elem(nd, cls, es),
                crate::node::JD_NULL => {
                    let mut z = vec![0u8; es];
                    z[0] = 1; // NaN, as a []'s data reads in MATLAB
                    z
                }
                _ => {
                    let src = &a.bytes[nd.off as usize..nd.off as usize + nd.len as usize];
                    scaled(src, nd.cls, cls, es)
                }
            }
        })
        .collect();

    let mut data: Vec<u8> = Vec::with_capacity(n * numel * es);

    if !itemarrays || numel == 1 {
        // numbers and one-number lists: back to back
        for p in &parts {
            data.extend_from_slice(p);
        }
    } else {
        // item k's element e goes to (k, e): column-major, k runs fastest
        for e in 0..numel {
            for p in &parts {
                data.extend_from_slice(&p[e * es..(e + 1) * es]);
            }
        }
    }

    let mut dims: Vec<u32> = if !itemarrays {
        vec![1, (n * numel) as u32]
    } else if numel == 1 {
        vec![n as u32, 1]
    } else if d0.len() == 2 && d0[0] == 1 {
        vec![n as u32, d0[1]]
    } else {
        let mut d = vec![n as u32];
        d.extend_from_slice(&d0);
        d
    };

    // trailing singleton dims beyond 2 are dropped
    while dims.len() > 2 && *dims.last().unwrap() == 1 {
        dims.pop();
    }

    let (off, len) = a.add_bytes(&data);
    let dims_off = a.add_u32s(&dims);

    Some(a.push(Node {
        kind: JD_NDARRAY,
        cls,
        off,
        len,
        dims_off,
        ndims: dims.len() as i32,
        imag_off: -1,
        complex: 0,
        ..Default::default()
    }))
}

/// An object as a struct (the gateway's `object`): a structure-of-arrays record an
/// N×1 struct array, a decoded sparse array a MATLAB sparse, otherwise the fields in
/// first-seen order with the last value of a repeated name winning (a `_ByteStream_`
/// field of raw bytes a uint8 row). An empty object is `[]` (loadbj).
fn object_node(pairs: &[(Key, Value)], a: &mut Arena, ctx: &mut Ctx, pos: &mut Pos) -> i32 {
    // a structure-of-arrays record: the first member is the SoA tag
    if !pairs.is_empty() && pairs[0].0.as_bytes() == b"\x01SoA" {
        return soa_node(pairs, a, ctx, pos);
    }

    // a sparse array left in its normal form: MATLAB's sparse
    if let Ok(Some(s)) = jdai::jdata::sparse_view(&v_of(pairs)) {
        return sparse_node(&s, a);
    }

    if pairs.is_empty() {
        if ctx.msgpack || ctx.yaml {
            // loadmsgpack, loadyaml: an empty object is struct() (loadbj's is [])
            return a.push(Node {
                kind: JD_STRUCT,
                first: 0,
                count: 0,
                fields_off: 0,
                nfields: 0,
                ..Default::default()
            });
        }
        return a.null();
    }

    // a `_..._` member that is not a decoded annotation: jsonlab's jdatadecode has work
    for (k, _) in pairs {
        if crate::jdata::jdata_keyword(k.as_bytes()) {
            ctx.needdecode = true;
        }
    }

    let mut names: Vec<&[u8]> = Vec::new();
    let mut vals: Vec<&Value> = Vec::new();
    let mut orig: Vec<usize> = Vec::new(); // each value's position among the members
    for (i, (k, v)) in pairs.iter().enumerate() {
        let name = k.as_bytes();
        match names.iter().position(|n| *n == name) {
            Some(p) => {
                vals[p] = v;
                orig[p] = i;
            }
            None => {
                names.push(name);
                vals.push(v);
                orig.push(i);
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

    // the field values: the nodes the conversions returned (a subtree is not a
    // contiguous run, so the struct carries the roots as an index list)
    let bytestream = b"_ByteStream_";
    let mut roots: Vec<i32> = Vec::with_capacity(vals.len());
    for (k, v) in vals.iter().enumerate() {
        // a binary _ByteStream_ field is an H value of raw bytes (a uint8 row, as
        // loadbj.m); the name comparison is the gateway's field_name("_ByteStream_").
        // loadyaml reads it as text (the gateway's `!yaml_` guard), as loadmsgpack's
        // parser never yields one.
        if names[k] == bytestream && !ctx.yaml {
            if let Value::BigNum(b) = v {
                let (off, len) = a.add_bytes(b);
                let dims_off = a.add_u32s(&[1, b.len() as u32]);
                let idx = a.push(Node {
                    kind: JD_NDARRAY,
                    cls: crate::node::JD_CL_UINT8,
                    off,
                    len,
                    dims_off,
                    ndims: 2,
                    ..Default::default()
                });
                roots.push(idx);
                continue;
            }
        }
        pos.path.push(orig[k] as u32);
        let idx = convert(v, a, ctx, pos);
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

/// The object `pairs` came from, as a `Value` (for the sparse check).
fn v_of(pairs: &[(Key, Value)]) -> Value {
    Value::map(pairs.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
}

/// One leaf of a structure-of-arrays record: its field path and the column holding
/// its values (the gateway's `Leaf`).
struct Leaf<'a> {
    path: Vec<&'a [u8]>,
    column: &'a Value,
}

/// The leaves of a record: every member but the SoA tag, descending into nested
/// records, each leaf its field path from the record and its column (the gateway's
/// `leaves`).
fn leaves<'a>(obj: &'a Value, path: Vec<&'a [u8]>, out: &mut Vec<Leaf<'a>>) {
    let Ok(pairs) = obj.as_object() else {
        return;
    };

    for (k, v) in pairs {
        if k.as_bytes() == b"\x01SoA" {
            continue;
        }
        let mut p = path.clone();
        p.push(k.as_bytes());

        if v.is_object() {
            leaves(v, p, out);
        } else {
            out.push(Leaf { path: p, column: v });
        }
    }
}

/// A structure-of-arrays record as a count×1 struct array (the gateway's `soa`): the
/// tag's `dims` give the record count, each leaf column fills its field of every
/// record, and an N-D count is permuted from row-major record order to MATLAB's
/// column-major positions.
fn soa_node(pairs: &[(Key, Value)], a: &mut Arena, ctx: &mut Ctx, _pos: &mut Pos) -> i32 {
    let v = v_of(pairs);
    let tag = match v.as_object() {
        Ok(m) => &m[0].1,
        Err(_) => return a.null(),
    };

    // the tag's dims: a uint64 N-D array; a column-major count is refused
    let dims: Vec<u64> = match tag
        .as_object()
        .ok()
        .and_then(|m| m.iter().find(|(k, _)| k.as_bytes() == b"dims"))
    {
        Some((_, Value::Nd(d))) => {
            let dn: &NdArray = d;
            let rm = if dn.order == Order::RowMajor || dn.order_free() {
                Cow::Borrowed(dn)
            } else {
                Cow::Owned(dn.to_order(Order::RowMajor))
            };
            let es = rm.dtype.size();
            rm.bytes()
                .chunks(es)
                .filter(|w| w.len() == es)
                .map(|w| u64::from_le_bytes(w.try_into().unwrap()))
                .collect()
        }
        _ => return a.null(),
    };

    if matches!(
        tag.as_object()
            .ok()
            .and_then(|m| m.iter().find(|(k, _)| k.as_bytes() == b"order")),
        Some((_, Value::Bool(true)))
    ) {
        // the gateway raises jdai:unsupported here (a column-major SoA count has no
        // mxArray form); record it and the entry point returns the error
        ctx.unsupported = Some("column-major structure-of-arrays counts".to_string());
        return a.null();
    }

    let mut count: u64 = 1;
    for &d in &dims {
        count *= d;
    }
    let count = count as usize;

    let mut ls: Vec<Leaf<'_>> = Vec::new();
    leaves(&v, Vec::new(), &mut ls);

    // the record template: the schema's names, in first-seen order
    let mut top: Vec<&[u8]> = Vec::new();
    for l in &ls {
        if let Some(first) = l.path.first() {
            if !top.contains(first) {
                top.push(first);
            }
        }
    }

    let fields_off = {
        let off = a.bytes.len() as i32;
        for n in &top {
            a.bytes.extend_from_slice(&(n.len() as u32).to_le_bytes());
            a.bytes.extend_from_slice(n);
        }
        off
    };

    // count x 1 (repmat(template, count, 1)); each record's field value carries its
    // field path (length-prefixed names in the byte arena) for the shim to nest. The
    // JD_SOA_CELL nodes are scattered (each value's subtree precedes it), so the
    // record carries them as an index list.
    let mut cell_roots: Vec<i32> = Vec::new();
    for e in 0..count {
        for l in &ls {
            let value = cell_of(l.column, e, count, dims.len(), a, ctx);
            let (off, len) = {
                let off = a.bytes.len() as i32;
                for n in &l.path {
                    a.bytes.extend_from_slice(&(n.len() as u32).to_le_bytes());
                    a.bytes.extend_from_slice(n);
                }
                (off, a.bytes.len() as i32 - off)
            };
            let idx = a.push(Node {
                kind: JD_SOA_CELL,
                first: value,
                count: e as i32,
                nfields: l.path.len() as i32,
                off,
                len,
                ..Default::default()
            });
            cell_roots.push(idx);
        }
    }
    let n_nodes = cell_roots.len() as i32;

    // the N-D permutation: record r (row-major over dims) goes to MATLAB's
    // column-major position of dims
    let perm: Vec<u64> = if dims.len() > 1 {
        let mut idx = vec![0u64; dims.len()];
        let mut p = Vec::with_capacity(count);
        for _r in 0..count {
            // the column-major position of idx
            let mut c = 0u64;
            let mut stride = 1u64;
            for k in 0..dims.len() {
                c += idx[k] * stride;
                stride *= dims[k];
            }
            p.push(c);
            // idx increments row-major, the last dim fastest
            for k in (0..dims.len()).rev() {
                idx[k] += 1;
                if idx[k] < dims[k] {
                    break;
                }
                idx[k] = 0;
            }
        }
        p
    } else {
        Vec::new()
    };

    let (dims_off, _dims_len) = a.add_u64s(&dims);
    let (off, len) = if dims.len() > 1 {
        a.add_u64s(&perm)
    } else {
        (0, 0)
    };
    let first = a.add_i32s(&cell_roots);

    a.push(Node {
        kind: JD_SOA,
        first,
        count: n_nodes,
        fields_off,
        nfields: top.len() as i32,
        imag_off: count as i32, // the record count
        dims_off,
        ndims: dims.len() as i32,
        complex: i32::from(dims.len() > 1), // an N-D permutation follows at off/len
        off,
        len,
        ..Default::default()
    })
}

/// Record e of a column, as loadbj's decode_soa_column gives it (the gateway's
/// `cell_of`; `nrec` is the number of record dims leading the column's dims, the rest
/// an array field's shape).
fn cell_of(col: &Value, e: usize, count: usize, nrec: usize, a: &mut Arena, ctx: &mut Ctx) -> i32 {
    if let Ok(nd) = col.as_ndarray() {
        let k = nd.numel() / count.max(1); // elements per record
        let es = nd.dtype.size();

        if k == 1 {
            // a scalar: its bytes as the class's value
            return scalar_bytes(nd, e, a);
        }

        // records are rows of the column, row-major
        let rm = if nd.order == Order::RowMajor || nd.order_free() {
            Cow::Borrowed(nd)
        } else {
            Cow::Owned(nd.to_order(Order::RowMajor))
        };
        let src = &rm.bytes()[e * k * es..(e + 1) * k * es];

        if nd.dims.len() > nrec + 1 {
            // a nested array field ([[U U U][U U U]]): soa_array builds it
            let shape: Vec<usize> = nd.dims[nrec..].iter().map(|&d| d as usize).collect();
            let mut at = e * k;
            return soa_array(rm.as_ref(), &mut at, &shape, 0, a);
        }

        // a fixed 1-D array: a 1 x k row
        let (off, len) = a.add_bytes(src);
        let dims_off = a.add_u32s(&[1, k as u32]);
        return a.push(Node {
            kind: JD_NDARRAY,
            cls: class_of(nd.dtype),
            off,
            len,
            dims_off,
            ndims: 2,
            ..Default::default()
        });
    }

    if let Ok(items) = col.as_array() {
        let x = &items[e];

        if x.is_string() {
            // '' is 0 x 0 there
            if let Value::String(s) = x {
                if s.is_empty() {
                    return a.chars_of_size(0);
                }
                return text_node(s, a, ctx);
            }
        }

        if x.is_null() {
            return a.null();
        }

        if let Value::Array(sub) = x {
            // a SoA column's values: the gateway's list classifies them by the value
            // the decode left (an annotation there is no longer an object)
            let mut subpos = Pos::new(Vec::new(), &[]);
            return list_node(sub.as_slice(), a, ctx, &mut subpos);
        }

        let mut subpos = Pos::new(Vec::new(), &[]);
        return convert(x, a, ctx, &mut subpos);
    }

    a.null()
}

/// One scalar of a SoA column: its `es` bytes at element `e` as the class's value.
fn scalar_bytes(nd: &NdArray, e: usize, a: &mut Arena) -> i32 {
    let es = nd.dtype.size();
    let w = &nd.bytes()[e * es..(e + 1) * es];

    match nd.dtype {
        DType::Bool => a.scalar(JD_CL_LOGICAL, i64::from(w[0] != 0), 0.0),
        DType::Single | DType::Half if es == 4 => a.scalar(
            JD_CL_SINGLE,
            0,
            f32::from_le_bytes(w.try_into().unwrap()) as f64,
        ),
        DType::Single | DType::Half => {
            // a 2-byte half: the gateway copies its bytes into a single (a corner it
            // leaves half-filled); convert it instead
            let h = u16::from_le_bytes(w.try_into().unwrap());
            a.scalar(JD_CL_SINGLE, 0, f64::from(jdai::dtype::half_to_f32(h)))
        }
        DType::Double => a.scalar(JD_CL_DOUBLE, 0, f64::from_le_bytes(w.try_into().unwrap())),
        _ => {
            let mut u = [0u8; 8];
            u[..es].copy_from_slice(w);
            a.scalar(class_of(nd.dtype), u64::from_le_bytes(u) as i64, 0.0)
        }
    }
}

/// One record's nested array field from a row-major column (elements from `at`, which
/// moves past them), as loadbj.m's decode_array_value builds it (the gateway's
/// `soa_array`): scalars join into a row, rows of one size into the rows of a matrix,
/// anything else into a 1 x n cell.
fn soa_array(
    a0: &NdArray,
    at: &mut usize,
    shape: &[usize],
    level: usize,
    arena: &mut Arena,
) -> i32 {
    let n = shape[level];
    let es = a0.dtype.size();
    let b = a0.dtype == DType::Bool;

    if n == 0 {
        return arena.null();
    }

    if level + 1 == shape.len() {
        // the innermost level: a 1 x n row of the class
        let src = &a0.bytes()[*at * es..(*at + n) * es];
        *at += n;
        let (off, len) = arena.add_bytes(src);
        let dims_off = arena.add_u32s(&[1, n as u32]);
        return arena.push(Node {
            kind: JD_NDARRAY,
            cls: if b { JD_CL_LOGICAL } else { class_of(a0.dtype) },
            off,
            len,
            dims_off,
            ndims: 2,
            ..Default::default()
        });
    }

    let first = arena.nodes.len();
    let mut c: Vec<i32> = Vec::with_capacity(n);
    for _k in 0..n {
        c.push(soa_array(a0, at, shape, level + 1, arena));
    }

    // the children: scalars (one element) or rows (1 x m of one m) join; else a cell
    let mut scalars = true;
    let mut rows = true;
    let mut row_m = 0usize;

    for &idx in &c {
        let nd = &arena.nodes[idx as usize];
        let elems = if nd.kind == JD_SCALAR {
            1
        } else if nd.kind == JD_NDARRAY {
            (nd.len / es as i32) as usize
        } else {
            0
        };
        scalars &= elems == 1;
        let is_row = nd.kind == JD_NDARRAY && nd.ndims == 2 && elems > 0;
        rows &= is_row;
        if is_row {
            row_m = if row_m == 0 { elems } else { row_m };
            rows &= elems == row_m;
        }
    }

    if scalars || rows {
        // [elems{:}] for scalars, vertcat(elems{:}) for rows
        let m = if scalars { 1 } else { row_m };
        let rr = if scalars { 1 } else { n };
        let cc = if scalars { n } else { m };
        let mut data: Vec<u8> = vec![0; rr * cc * es];

        for (k, &idx) in c.iter().enumerate() {
            let nd = &arena.nodes[idx as usize];
            let src = &arena.bytes[nd.off as usize..nd.off as usize + nd.len as usize];
            for j in 0..m {
                let dst = if scalars { k } else { k + j * n };
                data[dst * es..(dst + 1) * es].copy_from_slice(&src[j * es..(j + 1) * es]);
            }
        }

        let (off, len) = arena.add_bytes(&data);
        let dims_off = arena.add_u32s(&[rr as u32, cc as u32]);
        arena.nodes.truncate(first);
        return arena.push(Node {
            kind: JD_NDARRAY,
            cls: if b { JD_CL_LOGICAL } else { class_of(a0.dtype) },
            off,
            len,
            dims_off,
            ndims: 2,
            ..Default::default()
        });
    }

    // anything else: a 1 x n cell of the level's values
    arena.cell(c[0], n as i32)
}

/// A decoded sparse array as a MATLAB sparse node (the gateway's `sparse`):
/// compressed sparse columns, repeated (row, column) pairs adding up.
pub(crate) fn sparse_node(s: &jdai::jdata::SparseView, a: &mut Arena) -> i32 {
    let nnz = s.i.len();
    let mut order: Vec<usize> = (0..nnz).collect();
    order.sort_by(|&x, &y| (s.j[x], s.i[x]).cmp(&(s.j[y], s.i[y])));

    // the compressed columns: jc has cols + 1 entries, ir the rows of the nonzeros
    let mut jc: Vec<u64> = vec![0; s.cols as usize + 1];
    let mut ir: Vec<u64> = Vec::with_capacity(nnz);
    let mut re: Vec<f64> = Vec::with_capacity(nnz);
    let mut im: Vec<f64> = Vec::with_capacity(nnz);
    let mut out = 0usize;
    let mut k = 0usize;
    for (c, slot) in jc.iter_mut().enumerate().take(s.cols as usize) {
        *slot = out as u64;
        while k < nnz && s.j[order[k]] as usize == c {
            let e = order[k];
            k += 1;
            // repeated (row, column) pairs add up, as MATLAB's sparse() does
            if out > *slot as usize && ir[out - 1] == s.i[e] {
                re[out - 1] += s.re[e];
                if s.complex {
                    im[out - 1] += s.im[e];
                }
                continue;
            }
            ir.push(s.i[e]);
            re.push(s.re[e]);
            im.push(if s.complex { s.im[e] } else { 0.0 });
            out += 1;
        }
    }
    jc[s.cols as usize] = out as u64;

    let mut data: Vec<u8> = Vec::with_capacity(out * 8);
    for &x in &re {
        data.extend_from_slice(&x.to_le_bytes());
    }
    let mut idata: Vec<u8> = Vec::with_capacity(out * 8);
    for &x in &im {
        idata.extend_from_slice(&x.to_le_bytes());
    }
    let (off, len) = a.add_bytes(&data);
    let (imag_off, _imag_len) = if s.complex {
        a.add_bytes(&idata)
    } else {
        (-1, 0)
    };
    let (ir_off, ir_len) = a.add_u64s(&ir);
    let (jc_off, jc_len) = a.add_u64s(&jc);

    a.push(Node {
        kind: JD_SPARS,
        cls: class_of(s.dtype),
        i: s.rows as i64, // the shim reads the row count from `i`
        off,
        len,
        imag_off,
        complex: i32::from(s.complex),
        first: ir_off,
        count: ir_len,
        dims_off: jc_off,
        ndims: jc_len,
        nfields: s.cols as i32, // and the column count from `nfields`
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jdata::decode_tree;
    use crate::node::JD_CELL;
    use jdai::bjdata::{self, ReadOptions};

    /// Parse `bytes`, decode the annotations, and convert; returns the arena, the root
    /// node index and the needdecode flag.
    fn conv(bytes: &[u8]) -> (Arena, i32, bool) {
        let v = bjdata::parse(
            bytes,
            &ReadOptions {
                soa_columns: true,
                soa_marker: true,
                ..Default::default()
            },
        )
        .expect("the bytes parse");
        let (v, mut needdecode, decoded) = decode_tree(&v, true).expect("the annotations decode");
        let mut ctx = Ctx::new(true);
        let mut arena = Arena::new();
        let mut pos = Pos::new(Vec::new(), &decoded);
        let root = convert(&v, &mut arena, &mut ctx, &mut pos);
        needdecode |= ctx.needdecode;
        (arena, root, needdecode)
    }

    /// The node's dimensions, read back from the byte arena.
    fn dims(a: &Arena, nd: &Node) -> Vec<u32> {
        (0..nd.ndims)
            .map(|k| {
                let off = (nd.dims_off + 4 * k) as usize;
                u32::from_le_bytes(a.bytes[off..off + 4].try_into().unwrap())
            })
            .collect()
    }

    /// A list of numbers joins into a row (loadbj's rule).
    #[test]
    fn a_list_of_numbers_joins_into_a_row() {
        // [U\x01U\x02U\x03]
        let (a, root, _) = conv(b"[\x55\x01\x55\x02\x55\x03]");
        let nd = &a.nodes[root as usize];
        assert_eq!(nd.kind, JD_NDARRAY);
        assert_eq!(nd.cls, crate::node::JD_CL_UINT8);
        assert_eq!(dims(&a, nd), vec![1, 3]);
        assert_eq!(
            &a.bytes[nd.off as usize..nd.off as usize + nd.len as usize],
            &[1, 2, 3]
        );
    }

    /// The f64s of one plane of a complex node.
    fn plane_f64s(a: &Arena, off: i32, len: i32) -> Vec<f64> {
        a.bytes[off as usize..off as usize + len as usize]
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// A row-major complex array is split and transposed into the arena in one
    /// pass: the planes come out column-major.
    #[test]
    fn a_row_major_complex_array_transposes_and_splits() {
        // a 2x3 complex f64 stored row-major: element (i, j) at i * 3 + j
        let mut bytes = Vec::new();
        for i in 0..2u64 {
            for j in 0..3u64 {
                let v = (i * 3 + j) as f64;
                bytes.extend_from_slice(&(v + 1.0).to_le_bytes());
                bytes.extend_from_slice(&(v + 100.0).to_le_bytes());
            }
        }
        let nd =
            NdArray::from_bytes(DType::Double, vec![2, 3], Order::RowMajor, true, bytes).unwrap();
        let mut a = Arena::new();
        ndarray_node(&nd, &mut a);
        let node = &a.nodes[0];
        assert_eq!(node.kind, JD_NDARRAY);
        assert_eq!(node.complex, 1);
        // column-major: (0,0) (1,0) (0,1) (1,1) (0,2) (1,2), values i*3+j+1
        assert_eq!(
            plane_f64s(&a, node.off, node.len),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
        assert_eq!(
            plane_f64s(&a, node.imag_off, node.len),
            vec![100.0, 103.0, 101.0, 104.0, 102.0, 105.0]
        );
    }

    /// A column-major complex array splits without being transposed — the
    /// reorder must not run on an array that is already in MATLAB's order.
    #[test]
    fn a_col_major_complex_array_splits_without_transposing() {
        // the same values stored column-major: element (i, j) at i + j * 2
        let mut bytes = Vec::new();
        for j in 0..3u64 {
            for i in 0..2u64 {
                let v = (i * 3 + j) as f64;
                bytes.extend_from_slice(&(v + 1.0).to_le_bytes());
                bytes.extend_from_slice(&(v + 100.0).to_le_bytes());
            }
        }
        let nd =
            NdArray::from_bytes(DType::Double, vec![2, 3], Order::ColMajor, true, bytes).unwrap();
        let mut a = Arena::new();
        ndarray_node(&nd, &mut a);
        let node = &a.nodes[0];
        // the planes keep the source (column-major) order: (0,0) (1,0) (0,1) …
        assert_eq!(
            plane_f64s(&a, node.off, node.len),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
        assert_eq!(
            plane_f64s(&a, node.imag_off, node.len),
            vec![100.0, 103.0, 101.0, 104.0, 102.0, 105.0]
        );
    }

    /// The parallel reorder (an array past the per-megabyte threshold, cut
    /// into slabs) lays the elements out exactly as the single walk does.
    #[test]
    fn the_parallel_reorder_lays_the_slabs_out_right() {
        jdai_codecs::parallel::set_threads(4);
        // a 1024x1024 f64 array, 8 MiB: element (i, j) holds i * 1024 + j
        let mut bytes = Vec::with_capacity(1024 * 1024 * 8);
        for i in 0..1024u64 {
            for j in 0..1024u64 {
                bytes.extend_from_slice(&((i * 1024 + j) as f64).to_le_bytes());
            }
        }
        let nd = NdArray::from_bytes(
            DType::Double,
            vec![1024, 1024],
            Order::RowMajor,
            false,
            bytes,
        )
        .unwrap();
        let mut a = Arena::new();
        ndarray_node(&nd, &mut a);
        let node = &a.nodes[0];
        // column-major position d holds the element at (d % 1024, d / 1024)
        for &d in &[
            0usize, 1, 1023, 1024, 1025, 262_143, 262_144, 524_287, 524_288, 1_048_575,
        ] {
            let o = (node.off + 8 * d as i32) as usize;
            let v = f64::from_le_bytes(a.bytes[o..o + 8].try_into().unwrap());
            assert_eq!(v, (d % 1024 * 1024 + d / 1024) as f64, "at d = {d}");
        }
        jdai_codecs::parallel::set_threads(0);
    }

    /// A char among the numbers keeps the cell.
    #[test]
    fn a_char_among_numbers_keeps_the_cell() {
        // [U\x01SU\x03two]
        let (a, root, _) = conv(b"[\x55\x01S\x55\x03two]");
        let nd = &a.nodes[root as usize];
        assert_eq!(nd.kind, JD_CELL);
        assert_eq!(nd.count, 2);
    }

    /// An empty list is an empty cell.
    #[test]
    fn an_empty_list_is_an_empty_cell() {
        let (a, root, _) = conv(b"[]");
        let nd = &a.nodes[root as usize];
        assert_eq!(nd.kind, JD_CELL);
        assert_eq!(nd.count, 0);
    }

    /// A list of nulls is never joined ([] is 0x0, so its items' numel is 0).
    #[test]
    fn a_list_of_nulls_stays_a_cell() {
        let (a, root, _) = conv(b"[ZZ]");
        let nd = &a.nodes[root as usize];
        assert_eq!(nd.kind, JD_CELL);
        assert_eq!(nd.count, 2);
    }

    /// An object is a struct, the last value of a repeated name winning.
    #[test]
    fn an_object_is_a_struct_with_the_last_value_winning() {
        // {U\x01a U\x01 U\x01a U\x02} — the name "a" twice, the last value winning
        // (a BJData object key is an integer marker, its length, then the bytes)
        let (a, root, _) = conv(b"\x7b\x55\x01a\x55\x01\x55\x01a\x55\x02\x7d");
        let nd = &a.nodes[root as usize];
        assert_eq!(nd.kind, JD_STRUCT);
        assert_eq!(nd.nfields, 1);
        // the field name
        let off = nd.fields_off as usize;
        let n = u32::from_le_bytes(a.bytes[off..off + 4].try_into().unwrap()) as usize;
        assert_eq!(&a.bytes[off + 4..off + 4 + n], b"a");
        // the single field value is the last one (2): the struct carries the field
        // values' node indices as an i32 list at `first`
        let io = nd.first as usize;
        let child = i32::from_le_bytes(a.bytes[io..io + 4].try_into().unwrap()) as usize;
        let v = a.nodes[child];
        assert_eq!(v.kind, JD_SCALAR);
        assert_eq!(v.i, 2);
    }

    /// An annotated array decodes natively and needdecode stays false.
    #[test]
    fn an_annotated_array_decodes() {
        // {"_ArrayType_": "double", "_ArraySize_": [1], "_ArrayData_": [7.0]} — a JData
        // double array, written by hand in BJData
        let bytes: &[u8] = b"\x7b\x55\x0b_ArrayType_\x53\x55\x06double\x55\x0b_ArraySize_\
            [\x24\x55\x23\x55\x01\x01\x55\x0b_ArrayData_\x5b\x24\x44\x23\x55\x01\
            \x00\x00\x00\x00\x00\x00\x1c\x40\x7d";
        let (a, root, needdecode) = conv(bytes);
        assert!(!needdecode, "the annotation decoded natively");
        let nd = &a.nodes[root as usize];
        assert_eq!(nd.kind, JD_NDARRAY);
        assert_eq!(nd.cls, JD_CL_DOUBLE);
        let re = f64::from_le_bytes(
            a.bytes[nd.off as usize..nd.off as usize + 8]
                .try_into()
                .unwrap(),
        );
        assert_eq!(re, 7.0);
    }

    /// A decoded annotation inside a list still counts as the struct it parsed as, so
    /// the list stays a cell (the gateway's `is_object` looks at the parsed value).
    #[test]
    fn a_decoded_annotation_in_a_list_keeps_the_cell() {
        // [ <annotated double 7> ] — a one-item list of a decoded array
        let bytes: &[u8] = b"\x5b\x7b\x55\x0b_ArrayType_\x53\x55\x06double\x55\x0b_ArraySize_\
            [\x24\x55\x23\x55\x01\x01\x55\x0b_ArrayData_\x5b\x24\x44\x23\x55\x01\
            \x00\x00\x00\x00\x00\x00\x1c\x40\x7d\x5d";
        let (a, root, _) = conv(bytes);
        let nd = &a.nodes[root as usize];
        assert_eq!(
            nd.kind, JD_CELL,
            "the decoded annotation keeps the list a cell"
        );
        assert_eq!(nd.count, 1);
    }

    /// A complex JData array splits into real and imaginary planes.
    #[test]
    fn a_complex_array_splits_into_planes() {
        // a complex double JData array [1+2i]
        let bytes: &[u8] = b"\x7b\x55\x0b_ArrayType_\x53\x55\x06double\x55\x0b_ArraySize_\
            [\x24\x55\x23\x55\x01\x01\x55\x10_ArrayIsComplex_\x54\x55\x0b_ArrayData_\
            \x5b\x24\x44\x23\x55\x02\
            \x00\x00\x00\x00\x00\x00\xf0\x3f\x00\x00\x00\x00\x00\x00\x00\x40\x7d";
        let (a, root, needdecode) = conv(bytes);
        assert!(!needdecode);
        let nd = &a.nodes[root as usize];
        assert_eq!(nd.kind, JD_NDARRAY);
        assert_eq!(nd.complex, 1);
        let re = f64::from_le_bytes(
            a.bytes[nd.off as usize..nd.off as usize + 8]
                .try_into()
                .unwrap(),
        );
        let im = f64::from_le_bytes(
            a.bytes[nd.imag_off as usize..nd.imag_off as usize + 8]
                .try_into()
                .unwrap(),
        );
        assert_eq!((re, im), (1.0, 2.0));
    }

    /// Parse `text` as YAML and convert it under loadyaml's rules; returns the arena
    /// and the root node index.
    fn conv_yaml(text: &str) -> (Arena, i32) {
        let jo = jdai::json::JsonReadOptions {
            big_integers: false,
            ..Default::default()
        };
        let docs = jdai::yaml::parse_documents(text.as_bytes(), &jo).expect("the text parses");
        assert_eq!(docs.len(), 1, "one document");
        let (v, _, decoded) = decode_tree(&docs[0], true).expect("the annotations decode");
        let mut ctx = Ctx::new(true);
        ctx.yaml = true;
        let mut arena = Arena::new();
        let mut pos = Pos::new(Vec::new(), &decoded);
        let root = convert(&v, &mut arena, &mut ctx, &mut pos);
        (arena, root)
    }

    /// A list of numbers is a 1xn row under loadyaml's rules, as under loadbj's.
    #[test]
    fn yaml_scalar_list_is_a_row() {
        let (a, root) = conv_yaml("- 1\n- 2\n- 3");
        let nd = &a.nodes[root as usize];
        assert_eq!(nd.kind, JD_NDARRAY);
        assert_eq!(nd.cls, JD_CL_DOUBLE);
        assert_eq!(dims(&a, nd), vec![1, 3]);
        let v: Vec<f64> = a.bytes[nd.off as usize..nd.off as usize + nd.len as usize]
            .chunks_exact(8)
            .map(|w| f64::from_le_bytes(w.try_into().unwrap()))
            .collect();
        assert_eq!(v, vec![1.0, 2.0, 3.0]);
    }

    /// A list of vectors of one length is the rows of a matrix (item k its row k).
    #[test]
    fn yaml_vector_list_is_a_matrix() {
        let (a, root) = conv_yaml("- [1, 2]\n- [3, 4]");
        let nd = &a.nodes[root as usize];
        assert_eq!(nd.kind, JD_NDARRAY);
        assert_eq!(dims(&a, nd), vec![2, 2]);
        let v: Vec<f64> = a.bytes[nd.off as usize..nd.off as usize + nd.len as usize]
            .chunks_exact(8)
            .map(|w| f64::from_le_bytes(w.try_into().unwrap()))
            .collect();
        // column-major: 1 3 / 2 4
        assert_eq!(v, vec![1.0, 3.0, 2.0, 4.0]);
    }

    /// A list of logicals stays a cell: mxIsNumeric(logical) is false, so neither the
    /// scalar nor the vector branch takes them (loadbj would join them into a row).
    #[test]
    fn yaml_logical_list_stays_a_cell() {
        let (a, root) = conv_yaml("- true\n- false");
        let nd = &a.nodes[root as usize];
        assert_eq!(nd.kind, JD_CELL);
        assert_eq!(nd.count, 2);
    }

    /// An empty list is a 0x0 cell under loadyaml (loadbj's is 0x1): the node the
    /// shim materialises as mxCreateCellMatrix(0, 0).
    #[test]
    fn yaml_empty_list_is_a_0x0_cell() {
        let (a, root) = conv_yaml("e: []");
        // the root is the struct; its only field value (the i32 list at `first`) is
        // the empty list
        let st = &a.nodes[root as usize];
        assert_eq!(st.kind, JD_STRUCT);
        let kid = i32::from_le_bytes(
            a.bytes[st.first as usize..st.first as usize + 4]
                .try_into()
                .unwrap(),
        );
        let nd = &a.nodes[kid as usize];
        assert_eq!(nd.kind, JD_CELL);
        assert_eq!(nd.count, 0);
        assert_eq!(nd.ndims, 1, "the 0x0 marker mat_cell reads");
    }
}
