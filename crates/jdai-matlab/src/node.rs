// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The flat node tree the conversion builds and the C shim materialises into
//! mxArrays — the Rust side of the boundary `shim/jdai_node.h` defines.
//!
//! Rust decides what a `Value` is and writes that decision into an [`Arena`]: a flat
//! vector of [`Node`] plus a byte arena for the strings, array data and field names.
//! The shim walks it and builds the mxArrays with the host's own `mex.h`, so no MEX
//! API and no `mxArray` ever appears in this crate. The kinds and the layout mirror
//! the header exactly; the two must stay in step.

/// What a node is (mirrors `jd_node.h`).
pub const JD_NULL: i32 = 0;
pub const JD_SCALAR: i32 = 1;
pub const JD_CHARS: i32 = 2;
pub const JD_NDARRAY: i32 = 3;
pub const JD_CELL: i32 = 4;
pub const JD_STRUCT: i32 = 5;
/// A sparse array: `off/len` the real plane, `imag_off` the imaginary one, `first`
/// the row indices and `dims_off` the column pointers (uint64 each), `count`/`ndims`
/// their lengths, `cls` the value class.
pub const JD_SPARS: i32 = 6;
/// One record's field value of a structure-of-arrays record: `first` the value node,
/// `count` the record it belongs to, `nfields` the length of the field path.
pub const JD_SOA_CELL: i32 = 7;
/// A structure-of-arrays record: `first` the JD_SOA_CELL nodes, `count` their number,
/// `fields_off`/`nfields` the template's names, `imag_off` the record count, `dims_off`
/// the record dims (uint64 each) and `ndims` their number; `complex` says whether an
/// N-D permutation follows at `off`/`len` (uint64 column-major positions).
pub const JD_SOA: i32 = 8;
/// A char array whose codes are the u32 at `off + 4*k` (loadjson's eval'd text: code
/// points above a byte, as MATLAB's chars are); `len` is the number of codes. A JD_TEXT
/// with `count` 1 and no codes is a 0x0 char array (the eval'd `''`).
pub const JD_TEXT: i32 = 9;
/// An N-D struct array (loadjson's struct join): `fields_off`/`nfields` the names,
/// `dims_off`/`ndims` the dimensions (uint32 each), `first`/`count` a byte-arena range
/// of the elements' field-value node indices (i32 each, `nfields` per element, in
/// column-major element order).
pub const JD_STRUCTARRAY: i32 = 10;
/// MATLAB's horzcat of the children `[first, first + count)` (loadyaml's
/// yaml_simplify_cell joins): the shim materialises them and calls horzcat, as the
/// gateway does; a refusal there is `jdai:unsupported`.
pub const JD_HORZCAT: i32 = 11;

/// The MATLAB class a scalar / N-D array node holds (mirrors `jd_node.h`).
pub const JD_CL_DOUBLE: i32 = 0;
pub const JD_CL_SINGLE: i32 = 1;
pub const JD_CL_INT8: i32 = 2;
pub const JD_CL_UINT8: i32 = 3;
pub const JD_CL_INT16: i32 = 4;
pub const JD_CL_UINT16: i32 = 5;
pub const JD_CL_INT32: i32 = 6;
pub const JD_CL_UINT32: i32 = 7;
pub const JD_CL_INT64: i32 = 8;
pub const JD_CL_UINT64: i32 = 9;
pub const JD_CL_LOGICAL: i32 = 10;
/// A char N-D array (a DType::Char payload): the shim lays the bytes down as chars.
pub const JD_CL_CHAR: i32 = 11;

/// One node of the tree, laid out exactly like the header's `jd_node` so the shim
/// can read it across the boundary. `#[repr(C)]` fixes the field order and size.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Node {
    pub kind: i32,
    pub cls: i32,
    /// JD_SCALAR: the value — `i` for integers and logicals, `d` for floats.
    pub i: i64,
    pub d: f64,
    /// JD_CHARS / JD_NDARRAY: a byte-arena range.
    pub off: i32,
    pub len: i32,
    /// JD_CELL / JD_STRUCT: the children `[first, first + count)`.
    pub first: i32,
    pub count: i32,
    /// JD_NDARRAY: the dimensions (uint32 each) live in the byte arena at
    /// `dims_off`, `ndims` of them; a complex array's imaginary plane is at
    /// `imag_off`.
    pub dims_off: i32,
    pub ndims: i32,
    pub imag_off: i32,
    pub complex: i32,
    /// JD_STRUCT: `nfields` field names at `fields_off`, each a uint32 length
    /// followed by that many bytes.
    pub fields_off: i32,
    pub nfields: i32,
}

/// The tree under construction: the nodes and the bytes they point into.
#[derive(Default)]
pub struct Arena {
    pub nodes: Vec<Node>,
    pub bytes: Vec<u8>,
}

impl Arena {
    pub fn new() -> Arena {
        Arena {
            nodes: Vec::new(),
            bytes: Vec::new(),
        }
    }

    /// Append a node and return its index.
    pub fn push(&mut self, n: Node) -> i32 {
        let idx = self.nodes.len() as i32;
        self.nodes.push(n);
        idx
    }

    /// Append bytes and return their `[off, len)` range in the byte arena.
    pub fn add_bytes(&mut self, b: &[u8]) -> (i32, i32) {
        let off = self.bytes.len() as i32;
        self.bytes.extend_from_slice(b);
        (off, b.len() as i32)
    }

    /// Reserve `n` bytes in the byte arena and return their `[off, len)` range,
    /// for a caller that fills them in place (an array's reorder writes straight
    /// into the arena, with no intermediate buffer and no second copy).
    pub fn reserve(&mut self, n: usize) -> (i32, i32) {
        let off = self.bytes.len() as i32;
        self.bytes.resize(off as usize + n, 0);
        (off, n as i32)
    }

    /// Append little-endian uint32s and return their byte-arena offset (the shim reads
    /// them back as `uint32` — an N-D array's dimensions).
    pub fn add_u32s(&mut self, v: &[u32]) -> i32 {
        let off = self.bytes.len() as i32;
        for x in v {
            self.bytes.extend_from_slice(&x.to_le_bytes());
        }
        off
    }

    /// A `[]` node.
    pub fn null(&mut self) -> i32 {
        self.push(Node {
            kind: JD_NULL,
            ..Default::default()
        })
    }

    /// A 1x1 scalar of a MATLAB class. Integers and logicals carry `i`; floats `d`.
    pub fn scalar(&mut self, cls: i32, i: i64, d: f64) -> i32 {
        self.push(Node {
            kind: JD_SCALAR,
            cls,
            i,
            d,
            ..Default::default()
        })
    }

    /// A 1xN char array whose codes are `text`'s bytes.
    pub fn chars(&mut self, text: &[u8]) -> i32 {
        let (off, len) = self.add_bytes(text);
        self.push(Node {
            kind: JD_CHARS,
            off,
            len,
            ..Default::default()
        })
    }

    /// A cell array of the children `first..first + count`.
    pub fn cell(&mut self, first: i32, count: i32) -> i32 {
        self.push(Node {
            kind: JD_CELL,
            first,
            count,
            ..Default::default()
        })
    }

    /// A 1x1 complex scalar of a float class: `re` and `im` as the node's `d` and the
    /// imaginary plane's bytes.
    pub fn complex_scalar(&mut self, cls: i32, re: f64, im: f64) -> i32 {
        let (imag_off, imag_len) = self.add_f64s(&[im]);
        self.push(Node {
            kind: JD_SCALAR,
            cls,
            d: re,
            imag_off,
            complex: 1,
            len: imag_len,
            ..Default::default()
        })
    }

    /// Append little-endian f64s and return their `[off, len)` byte-arena range.
    pub fn add_f64s(&mut self, v: &[f64]) -> (i32, i32) {
        let off = self.bytes.len() as i32;
        for x in v {
            self.bytes.extend_from_slice(&x.to_le_bytes());
        }
        (off, (v.len() * 8) as i32)
    }

    /// Append little-endian u64s and return their `[off, len)` byte-arena range.
    pub fn add_u64s(&mut self, v: &[u64]) -> (i32, i32) {
        let off = self.bytes.len() as i32;
        for x in v {
            self.bytes.extend_from_slice(&x.to_le_bytes());
        }
        (off, (v.len() * 8) as i32)
    }

    /// Append little-endian i32s (a container's child indices — a subtree is not a
    /// contiguous run, so cells, structs and SoA records carry their roots as a list)
    /// and return their byte-arena offset.
    pub fn add_i32s(&mut self, v: &[i32]) -> i32 {
        let off = self.bytes.len() as i32;
        for x in v {
            self.bytes.extend_from_slice(&x.to_le_bytes());
        }
        off
    }

    /// An empty char array (0 x 0), as loadbj's `''` reads in a SoA column: a JD_CHARS
    /// node with `count` 1 and `len` 0 is 0 x 0; any other JD_CHARS is 1 x N.
    pub fn chars_of_size(&mut self, _n: i32) -> i32 {
        self.push(Node {
            kind: JD_CHARS,
            off: 0,
            len: 0,
            count: 1,
            ..Default::default()
        })
    }

    /// A char array whose codes are `cps` (loadjson's eval'd text: code points, as
    /// MATLAB's chars are). An empty `cps` gives a 0 x 0 char array (the eval'd `''`).
    pub fn text_codes(&mut self, cps: &[u32]) -> i32 {
        let off = self.add_u32s(cps);
        self.push(Node {
            kind: JD_TEXT,
            off,
            len: cps.len() as i32,
            count: i32::from(cps.is_empty()),
            ..Default::default()
        })
    }

    /// A 0 x 0 cell array (loadjson's eval'd empty list, cell2mat's empty result): a
    /// JD_CELL with `count` 0 and `ndims` 1.
    pub fn cell0x0(&mut self) -> i32 {
        let first = self.add_i32s(&[]);
        self.push(Node {
            kind: JD_CELL,
            first,
            count: 0,
            ndims: 1,
            ..Default::default()
        })
    }

    /// A 0 x 0 char array (the eval'd `''`).
    pub fn char0x0(&mut self) -> i32 {
        self.push(Node {
            kind: JD_TEXT,
            off: 0,
            len: 0,
            count: 1,
            ..Default::default()
        })
    }
}
