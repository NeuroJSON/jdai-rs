// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The savemsgpack direction: the mxArray tree the shim described (the `jd_sval`
//! tree) as savemsgpack.m writes it — the port of jdi's `MsgpackSaver` (its value,
//! scalar, numeric, typed, zipped, structure, cells and chars methods, line by
//! line, with the MessagePack headers and the MATLAB cast rules). The tree is read
//! during the call only; the bytes go into the returned Vec.

use crate::save::{cstr, Sval, Unsupported, JDV_CELL, JDV_CHAR, JDV_NUMERIC, JDV_STRUCT};
use jdai::dtype::DType;

/// The options of a savemsgpack (the `jd_msopt` of jdai_node.h): the gateway's
/// MsgpackSaver reads them off the opt struct.
#[repr(C)]
pub struct MSo {
    pub packed: i32,              /* PackedArray == 1 */
    pub keeptype: i32,            /* KeepType == 1 */
    pub unpackhex: i32,           /* UnpackHex (default 1) */
    pub preencode: i32,           /* PreEncode (default 1; the gateway reads == 1 */
    pub compression: *const i8,   /* Compression (default "zlib") */
    pub compression_list: i32,    /* Compression held several codecs */
    pub compress_array_size: f64, /* CompressArraySize (default 300) */
}

/// The shim's jdataencode of a value MessagePack has no form for: it receives the
/// value's tree, calls jdataencode, and writes the encoded tree's pointer into
/// `*out` (the shim owns it and frees it after the call); a non-zero return is the
/// gateway's refusal of the value.
pub type MsEncode =
    unsafe extern "C" fn(*mut std::ffi::c_void, *const Sval, *mut *mut Sval) -> std::ffi::c_int;

/// The shim's compressor of an array's raw row-major bytes (jsonlab's encoder —
/// the `method` names it, 'zlib' for zlibencode): it writes the compressed bytes
/// into `*out` with their length in `*out_len` (the shim owns them and frees them
/// after the call); a non-zero return is its refusal.
pub type MsCompress = unsafe extern "C" fn(
    *mut std::ffi::c_void,
    *const std::ffi::c_char,
    *const Sval,
    *const u8,
    std::ffi::c_int,
    *const i64,
    std::ffi::c_int,
    *mut *mut u8,
    *mut std::ffi::c_int,
) -> std::ffi::c_int;

/// What the writer reaches out to the host for: the two C callbacks and their
/// contexts. The recursion (an encoded value's own conversion) goes through
/// [`Host::value`], so the callbacks live in the struct rather than in closures
/// that would need to capture themselves.
pub struct Host {
    pub encode_fn: MsEncode,
    pub encode_ctx: *mut std::ffi::c_void,
    pub compress_fn: MsCompress,
    pub compress_ctx: *mut std::ffi::c_void,
}

impl Host {
    /// jdataencode of `v`, then the conversion of what it gave (the gateway's
    /// `encoded`: the same-class result is a refusal, and what it gives needs no
    /// more encoding).
    pub fn encode(&self, ms: &mut MsgpackSaver, v: &Sval) -> Result<(), Unsupported> {
        if !ms.preencode {
            return Err(Unsupported(
                "PreEncode 0 with values that need encoding".into(),
            ));
        }

        let mut out: *mut Sval = std::ptr::null_mut();
        // SAFETY: the callback is the shim's, per the contract
        let r = unsafe { (self.encode_fn)(self.encode_ctx, v, &mut out) };
        if r != 0 || out.is_null() {
            return Err(Unsupported("values jdataencode refuses".into()));
        }
        // SAFETY: the shim wrote the encoded tree and owns it until the call ends
        let tree = unsafe { &*out };

        // the gateway checks whether jdataencode gave the value back as it was:
        // a real numeric of the same shape is written as numbers, anything else
        // of the same class is refused
        if tree.kind == v.kind
            && tree.complex == v.complex
            && tree.numel == v.numel
            && tree.ndims == v.ndims
            && dims_eq(v, tree)
            && tree.kind != JDV_STRUCT
        {
            if v.kind == JDV_NUMERIC && v.complex == 0 {
                return ms.numeric(v, self);
            }
            return Err(Unsupported("values of this class".into()));
        }

        ms.value(tree, self)
    }

    /// The compressor: the array's raw row-major bytes through jsonlab's encoder
    /// (the `method` names it).
    pub fn compress(
        &self,
        method: &str,
        v: &Sval,
        raw: &[u8],
        es: usize,
        dm: &[i64],
    ) -> Result<Vec<u8>, Unsupported> {
        let method = std::ffi::CString::new(method)
            .map_err(|_| Unsupported("values the compressor refuses".into()))?;
        let mut out: *mut u8 = std::ptr::null_mut();
        let mut out_len: std::ffi::c_int = 0;
        // SAFETY: the callback is the shim's, per the contract
        let r = unsafe {
            (self.compress_fn)(
                self.compress_ctx,
                method.as_ptr(),
                v,
                raw.as_ptr(),
                es as std::ffi::c_int,
                dm.as_ptr(),
                dm.len() as std::ffi::c_int,
                &mut out,
                &mut out_len,
            )
        };
        if r != 0 || (out.is_null() && out_len > 0) {
            return Err(Unsupported("values the compressor refuses".into()));
        }
        // SAFETY: the shim wrote the compressed bytes and owns them until the call ends
        let n = out_len.max(0) as usize;
        let z = unsafe { std::slice::from_raw_parts(out, n) }.to_vec();
        Ok(z)
    }
}

/// Whether two trees hold the same dimensions.
fn dims_eq(a: &Sval, b: &Sval) -> bool {
    if a.ndims != b.ndims {
        return false;
    }
    let nd = a.ndims as usize;
    if nd == 0 {
        return true;
    }
    // SAFETY: dims come from the tree the shim described
    let da = unsafe { std::slice::from_raw_parts(a.dims, nd) };
    // SAFETY: dims come from the tree the shim described
    let db = unsafe { std::slice::from_raw_parts(b.dims, nd) };
    da == db
}

/// The element size and signedness of a JD_CL_* class.
fn elem_es(cls: i32) -> Option<(usize, bool)> {
    match cls {
        0 => Some((8, false)),  // double
        1 => Some((4, false)),  // single
        2 => Some((1, true)),   // int8
        3 => Some((1, false)),  // uint8
        4 => Some((2, true)),   // int16
        5 => Some((2, false)),  // uint16
        6 => Some((4, true)),   // int32
        7 => Some((4, false)),  // uint32
        8 => Some((8, true)),   // int64
        9 => Some((8, false)),  // uint64
        10 => Some((1, false)), /* logical: the shim passes the bytes */
        _ => None,
    }
}

/// A value's class as MATLAB names it (the gateway's mxGetClassName).
fn class_name(cls: i32) -> &'static str {
    match cls {
        0 => "double",
        1 => "single",
        2 => "int8",
        3 => "uint8",
        4 => "int16",
        5 => "uint16",
        6 => "int32",
        7 => "uint32",
        8 => "int64",
        9 => "uint64",
        10 => "logical",
        11 => "char",
        _ => "unknown",
    }
}

/// The MessagePack type marker of a DType (the gateway's `marker`).
fn marker(t: DType) -> u8 {
    match t {
        DType::Single => 0xCA,
        DType::Double => 0xCB,
        DType::UInt8 => 0xCC,
        DType::UInt16 => 0xCD,
        DType::UInt32 => 0xCE,
        DType::UInt64 => 0xCF,
        DType::Int8 => 0xD0,
        DType::Int16 => 0xD1,
        DType::Int32 => 0xD2,
        _ => 0xD3,
    }
}

/// The DType of a MATLAB class (the gateway's `class_type`): logical a uint8, the
/// integer classes themselves, double and single and anything else a float.
fn class_type(cls: i32) -> DType {
    match cls {
        1 => DType::Single,
        2 => DType::Int8,
        3 | 10 => DType::UInt8,
        4 => DType::Int16,
        5 => DType::UInt16,
        6 => DType::Int32,
        7 => DType::UInt32,
        8 => DType::Int64,
        9 => DType::UInt64,
        _ => DType::Double,
    }
}

/// The writer: savemsgpack.m's writer over the tree the shim described.
pub struct MsgpackSaver {
    pub out: Vec<u8>,
    packed: bool,
    keeptype: bool,
    unpackhex: bool,
    preencode: bool,
    zip: String,
    zipsize: f64,
    names: Vec<(String, String)>,
}

impl MsgpackSaver {
    /// The gateway's MsgpackSaver constructor: the options it refuses raise
    /// jdai:unsupported, and jsonlab's .m code takes the input over.
    pub fn new(o: &MSo) -> Result<MsgpackSaver, Unsupported> {
        // Compression held several codecs: a list, left to the .m code
        if o.compression_list != 0 {
            return Err(Unsupported("several codecs (a Compression list)".into()));
        }

        Ok(MsgpackSaver {
            out: Vec::new(),
            packed: o.packed == 1,
            keeptype: o.keeptype == 1,
            unpackhex: o.unpackhex != 0,
            preencode: o.preencode == 1,
            zip: cstr(o.compression).unwrap_or_else(|| "zlib".to_string()),
            zipsize: o.compress_array_size,
            names: Vec::new(),
        })
    }

    // ---- the byte writers ----

    fn byte(&mut self, b: u8) {
        self.out.push(b);
    }

    fn be(&mut self, v: u64, nb: usize) {
        for k in (0..nb).rev() {
            self.byte(((v >> (8 * k)) & 0xFF) as u8);
        }
    }

    /// mp_header: n up to maxfix in the fix byte, else the 16- or 32-bit form (the
    /// gateway's `header`).
    fn header(&mut self, n: usize, fix: u8, base16: u8, maxfix: i64) {
        let n = n as i64;
        if n <= maxfix {
            self.byte(fix + n as u8);
        } else if n < 65536 {
            self.byte(base16);
            self.be(n as u64, 2);
        } else {
            self.byte(base16 + 1);
            self.be(n as u64, 4);
        }
    }

    /// A MessagePack string (the gateway's `str`).
    fn str(&mut self, s: &str) {
        let n = s.len();
        if n < 32 {
            self.byte(0xA0 + n as u8);
        } else if n < 256 {
            self.byte(0xD9);
            self.byte(n as u8);
        } else {
            self.header(n, 0, 0xDA, -1);
        }
        self.out.extend_from_slice(s.as_bytes());
    }

    /// A field name as written (the gateway's `name`: decodevarname when it holds
    /// an encoded character; the shim decoded it into the field's `dname`).
    fn name(&mut self, f: &str, dname: Option<&str>) -> String {
        if !self.unpackhex || !f.contains("0x") {
            return f.to_string();
        }

        for (k, v) in &self.names {
            if k == f {
                return v.clone();
            }
        }

        let r = dname.unwrap_or(f).to_string();
        self.names.push((f.to_string(), r.clone()));
        r
    }

    // ---- the numbers ----

    /// Element k of a real numeric or logical array as a double (the gateway's
    /// `get`).
    fn get(&self, x: &Sval, k: usize) -> Result<f64, Unsupported> {
        let (es, signed) =
            elem_es(x.cls).ok_or_else(|| Unsupported("values of this class".into()))?;
        let at = k * es;

        if x.cls == 10 {
            let b = byte_at(x.data, at);
            return Ok(if b != 0 { 1.0 } else { 0.0 });
        }
        if x.cls == 0 {
            return Ok(f64_at(x.data, at));
        }
        if x.cls == 1 {
            return Ok(f32_at(x.data, at) as f64);
        }
        if x.cls == 8 {
            return Ok(i64_at(x.data, at) as f64);
        }
        if x.cls == 9 {
            return Ok(u64_at(x.data, at) as f64);
        }

        let mut u = 0u64;
        for j in (0..es).rev() {
            u = (u << 8) | byte_at(x.data, at + j) as u64;
        }
        if signed {
            let bits = es as u32 * 8;
            let shift = 64 - bits;
            return Ok((((u as i64) << shift) >> shift) as f64);
        }
        Ok(u as f64)
    }

    /// The bits of element k cast to type t (the gateway's `bits`: MATLAB's cast —
    /// integers round and saturate, a NaN a 0).
    fn bits(&self, x: &Sval, k: usize, t: DType) -> Result<u64, Unsupported> {
        // a 64-bit integer kept as it is (no double in between)
        if (x.cls == 8 && t == DType::Int64) || (x.cls == 9 && t == DType::UInt64) {
            return Ok(u64_at(x.data, k * 8));
        }

        let d = self.get(x, k)?;
        Ok(cast_bits(d, t))
    }

    /// mp_type: the one type of an array's numbers (savebj's choice; the gateway's
    /// `type_of`).
    fn type_of(&self, x: &Sval) -> Result<DType, Unsupported> {
        let cls = x.cls;

        if cls == 10 {
            return Ok(DType::UInt8);
        }

        let isint = cls != 0 && cls != 1;

        if isint && self.keeptype {
            return Ok(class_type(cls));
        }

        let (mn, mx, whole) = self.range(x)?;

        if !isint && (self.keeptype || !whole) {
            return Ok(if cls == 1 {
                DType::Single
            } else {
                DType::Double
            });
        }

        Ok(range_type(mn, mx, cls))
    }

    /// An array's values' min, max and whether they are all whole.
    fn range(&self, x: &Sval) -> Result<(f64, f64, bool), Unsupported> {
        let n = x.numel.max(0) as usize;
        let mut mn = 0.0f64;
        let mut mx = 0.0f64;
        let mut whole = true;

        for k in 0..n {
            let d = self.get(x, k)?;
            whole &= d.is_finite() && d == d.trunc();
            if k == 0 || d < mn {
                mn = d;
            }
            if k == 0 || d > mx {
                mx = d;
            }
        }

        Ok((mn, mx, whole))
    }

    /// mp_scalar (the gateway's `scalar`).
    fn scalar(&mut self, x: &Sval) -> Result<(), Unsupported> {
        if x.cls == 10 {
            self.byte(if byte_at(x.data, 0) != 0 { 0xC3 } else { 0xC2 });
            return Ok(());
        }

        let d = self.get(x, 0)?;

        if d.is_finite() && d == d.trunc() && !self.keeptype && d.abs() < 9007199254740992.0 {
            if (0.0..128.0).contains(&d) {
                self.byte(d as u8); // a positive fixint
                return Ok(());
            }
            if (-32.0..0.0).contains(&d) {
                self.byte((256 + d as i64) as u8); // a negative fixint
                return Ok(());
            }
            if (0.0..256.0).contains(&d) {
                self.byte(0xCC);
                self.byte(d as u8);
                return Ok(());
            }
            if (0.0..65536.0).contains(&d) {
                self.byte(0xCD);
                self.be(d as u64, 2);
                return Ok(());
            }
            if (0.0..4294967296.0).contains(&d) {
                self.byte(0xCE);
                self.be(d as u64, 4);
                return Ok(());
            }
            if (-128.0..0.0).contains(&d) {
                self.byte(0xD0);
                self.byte((256 + d as i64) as u8);
                return Ok(());
            }
        }

        // the gateway falls through to type_of of the one-element array: an integer
        // class with KeepType keeps it, a float class a float, anything else the
        // type the single value's range takes
        let isint = x.cls != 0 && x.cls != 1;
        let t = if isint && self.keeptype {
            class_type(x.cls)
        } else if !isint && (self.keeptype || d != d.trunc() || !d.is_finite()) {
            if x.cls == 1 {
                DType::Single
            } else {
                DType::Double
            }
        } else {
            range_type(d, d, x.cls)
        };
        self.byte(marker(t));
        self.be(cast_bits(d, t), dtype_size(t));
        Ok(())
    }

    /// The row-major order of a MATLAB (column-major) array: element k's linear
    /// index (the gateway's `row_major`).
    fn row_major(&self, x: &Sval) -> Vec<usize> {
        let nd = x.ndims.max(0) as usize;
        let n = x.numel.max(0) as usize;
        let dm = self.dims(x);
        let mut idx: Vec<usize> = Vec::with_capacity(n);
        let mut sub = vec![0usize; nd];
        let mut stride = vec![1usize; nd];

        for k in 1..nd {
            stride[k] = stride[k - 1] * dm[k - 1].max(0) as usize;
        }

        for _ in 0..n {
            let mut c = 0usize;
            for q in 0..nd {
                c += sub[q] * stride[q];
            }
            idx.push(c);

            let mut q = nd;
            while q > 0 {
                q -= 1;
                sub[q] += 1;
                if sub[q] < dm[q].max(0) as usize {
                    break;
                }
                sub[q] = 0;
            }
        }

        idx
    }

    /// mp_numbers: the elements at idx written with type t (fixints for uint8 below
    /// 128; the gateway's `numbers`).
    fn numbers(
        &mut self,
        x: &Sval,
        idx: &[usize],
        t: DType,
        from: usize,
        count: usize,
        fix: bool,
    ) -> Result<(), Unsupported> {
        let mk = marker(t);
        let nb = dtype_size(t);

        for &i in &idx[from..from + count] {
            let u = self.bits(x, i, t)?;
            if fix {
                self.byte(u as u8);
            } else {
                self.byte(mk);
                self.be(u, nb);
            }
        }
        Ok(())
    }

    /// Whether all elements cast to uint8 are below 128 (written as fixints; the
    /// gateway's `fixints`).
    fn fixints(&self, x: &Sval, t: DType) -> Result<bool, Unsupported> {
        if t != DType::UInt8 {
            return Ok(false);
        }
        let n = x.numel.max(0) as usize;
        for k in 0..n {
            if self.bits(x, k, t)? >= 128 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// mp_numeric: an array of numbers (the gateway's `numeric`).
    pub fn numeric(&mut self, x: &Sval, host: &Host) -> Result<(), Unsupported> {
        let n = x.numel.max(0) as usize;
        let dm = self.dims(x);
        let nd = dm.len();
        let row = nd == 2 && dm[0] == 1;

        if x.cls == 3 && row && !self.packed {
            // a uint8 row: a bin
            if n < 256 {
                self.byte(0xC4);
                self.byte(n as u8);
            } else {
                self.header(n, 0, 0xC5, -1);
            }
            self.out.extend_from_slice(data_slice(x, n));
        } else if !self.zip.is_empty() && n as f64 > self.zipsize {
            self.zipped(x, host)?;
        } else {
            let mut t = self.type_of(x)?;

            if self.packed {
                if nd > 2 {
                    t = class_type(x.cls); // an N-D array keeps its class
                }

                let mut dims: Vec<u64> = Vec::new();
                if row {
                    dims.push(dm[1].max(0) as u64);
                } else {
                    for &d in &dm {
                        dims.push(d.max(0) as u64);
                    }
                }

                self.typed(x, &self.row_major(x), &dims, t)?;
            } else {
                let idx = self.row_major(x);
                let fix = self.fixints(x, t)?;

                if row {
                    self.header(n, 0x90, 0xDC, 15);
                    self.numbers(x, &idx, t, 0, n, fix)?;
                } else {
                    let mut at = 0usize;
                    self.nest(x, &idx, t, fix, &dm, 0, &mut at)?;
                }
            }
        }

        Ok(())
    }

    /// mp_nest: row-major numbers as nested arrays (the gateway's `nest`).
    #[allow(clippy::too_many_arguments)]
    fn nest(
        &mut self,
        x: &Sval,
        idx: &[usize],
        t: DType,
        fix: bool,
        dims: &[i64],
        level: usize,
        at: &mut usize,
    ) -> Result<(), Unsupported> {
        self.header(dims[level].max(0) as usize, 0x90, 0xDC, 15);

        if level + 1 == dims.len() {
            self.numbers(x, idx, t, *at, dims[level].max(0) as usize, fix)?;
            *at += dims[level].max(0) as usize;
            return Ok(());
        }

        for _ in 0..dims[level].max(0) {
            self.nest(x, idx, t, fix, dims, level + 1, at)?;
        }
        Ok(())
    }

    /// mp_packed: 0xc1, the type, D, the dimensions (big-endian uint32), the values
    /// (the gateway's `typed`).
    fn typed(
        &mut self,
        x: &Sval,
        idx: &[usize],
        dims: &[u64],
        t: DType,
    ) -> Result<(), Unsupported> {
        self.byte(0xC1);
        self.byte(marker(t));
        self.byte(dims.len() as u8);

        for &d in dims {
            self.be(d, 4);
        }

        let nb = dtype_size(t);
        for &k in idx {
            self.be(self.bits(x, k, t)?, nb);
        }
        Ok(())
    }

    /// mp_zipped: a compressed array as savebj writes it, the compressed bytes a
    /// bin (the gateway's `zipped`). jsonlab's own encoder (zlibencode, ...) gives
    /// the bytes savemsgpack.m writes; labelac (whose jsonlab encoder takes the
    /// shape too) and slabelac (no jsonlab encoder) go through jdai's codecs, the
    /// same bytes.
    fn zipped(&mut self, x: &Sval, host: &Host) -> Result<(), Unsupported> {
        let n = x.numel.max(0) as usize;
        let idx = self.row_major(x);
        let es = elem_es(x.cls).map(|(s, _)| s).unwrap_or(8);
        let dm = self.dims(x);

        // the elements in row-major order, one at a time (the gateway copies them
        // element by element into a uint8 row)
        let mut r = Vec::with_capacity(n * es);
        for &k in &idx {
            r.extend_from_slice(&byte_range(x.data, k * es, es));
        }

        let method = std::mem::take(&mut self.zip); // (its small arrays are not compressed again)
        let z = if method == "labelac" || method == "slabelac" {
            let nx = dm.last().copied().unwrap_or(1).max(0) as u64;
            let ny = if dm.len() > 1 {
                dm[dm.len() - 2].max(0) as u64
            } else {
                1
            };
            if method == "labelac" {
                jdai_codecs::labelac::labelac_compress(&r, es, nx, ny)
                    .map_err(|e| Unsupported(e.to_string()))?
            } else {
                jdai_codecs::labelac::slabelac_compress(&r, es, nx, ny)
                    .map_err(|e| Unsupported(e.to_string()))?
            }
        } else {
            host.compress(&method, x, &r, es, &dm)?
        };

        self.byte(0x85);
        self.str("_ArrayType_");
        self.str(class_name(x.cls));
        self.str("_ArraySize_");
        self.row_of(&dm.iter().map(|&d| d as f64).collect::<Vec<f64>>(), host)?;
        self.str("_ArrayZipSize_");
        self.row_of(&[1.0, n as f64], host)?;
        self.str("_ArrayZipType_");
        self.str(&method);
        self.str("_ArrayZipData_");

        let zn = z.len();
        if zn < 256 {
            self.byte(0xC4);
            self.byte(zn as u8);
        } else {
            self.header(zn, 0, 0xC5, -1);
        }
        self.out.extend_from_slice(&z);

        self.zip = method;
        Ok(())
    }

    /// A row of doubles, as mp_numeric writes it (the gateway's `row_of`: it builds
    /// the mxArray and calls value() on it, so the row takes the path a value of
    /// the same shape does -- packed when PackedArray is on; the zip data's row
    /// comes with it off, as the gateway's setfield(o, 'packed', false) gives).
    fn row_of(&mut self, v: &[f64], host: &Host) -> Result<(), Unsupported> {
        let mut buf: Vec<u8> = Vec::with_capacity(v.len() * 8);
        for &d in v {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        let mut dims = [1i64, v.len() as i64];
        // the synthetic tree points at the local buffer, valid for the call
        let s = Sval {
            kind: JDV_NUMERIC,
            cls: 0, // double
            complex: 0,
            ndims: 2,
            dims: dims.as_mut_ptr(),
            numel: v.len() as i64,
            data: buf.as_ptr(),
            nbytes: buf.len() as i64,
            imag: std::ptr::null(),
            items: std::ptr::null(),
            count: 0,
            fields: std::ptr::null(),
            nfields: 0,
            elems: std::ptr::null(),
            ir: std::ptr::null(),
            jc: std::ptr::null(),
        };
        self.value(&s, host)
    }

    // ---- the values ----

    /// The value x (the gateway's `value`).
    pub fn value(&mut self, x: &Sval, host: &Host) -> Result<(), Unsupported> {
        let n = x.numel.max(0) as usize;

        if n == 0 && x.kind != JDV_STRUCT {
            // '', {} (an empty array), [] (nil); the gateway also leaves a
            // containers.Map to its map(), which the shim's tree never holds
            self.byte(if x.kind == JDV_CHAR {
                0xA0
            } else if x.kind == JDV_CELL {
                0x90
            } else {
                0xC0
            });
        } else if x.kind == JDV_CHAR {
            self.chars(x)?;
        } else if x.kind == JDV_NUMERIC {
            let real = x.complex == 0;
            if n == 1 && real {
                self.scalar(x)?;
            } else if !real
                || (x.ndims > 2
                    && !self.packed
                    && (self.zip.is_empty() || n as f64 <= self.zipsize))
            {
                host.encode(self, x)?;
            } else {
                self.numeric(x, host)?;
            }
        } else if x.kind == JDV_STRUCT {
            self.structure(x, host)?;
        } else if x.kind == JDV_CELL {
            self.cells(x, host)?;
        } else {
            // a sparse array (and anything else the tree holds): jdataencode
            host.encode(self, x)?;
        }

        Ok(())
    }

    /// mp_char: a char row a string, a char matrix an array of its rows (the
    /// gateway's `chars`; the shim gave a row child per row of a matrix).
    fn chars(&mut self, x: &Sval) -> Result<(), Unsupported> {
        let nd = x.ndims;
        let rows = self.dim(x, 0);

        if rows <= 1 && nd == 2 {
            self.str(&text_of(x));
            return Ok(());
        }

        let rows = rows.max(0) as usize;
        self.header(rows, 0x90, 0xDC, 15);

        for i in 0..x.count.max(0) as usize {
            // SAFETY: the children come from the tree the shim described
            let row = unsafe { &*(*x.items.add(i)) };
            self.str(&text_of(row));
        }

        Ok(())
    }

    /// mp_struct (the gateway's `structure`).
    fn structure(&mut self, x: &Sval, host: &Host) -> Result<(), Unsupported> {
        let n = x.numel.max(0) as usize;

        if n == 1 {
            self.one_struct(x, 0, host)?;
            return Ok(());
        }

        if n == 0 {
            self.byte(0x90); // an empty struct array: an empty array
            return Ok(());
        }

        let d1 = self.dim(x, 0).max(1) as usize;
        let d2 = n / d1;
        self.header(d2, 0x90, 0xDC, 15);

        for j in 0..d2 {
            if d1 > 1 {
                self.header(d1, 0x90, 0xDC, 15);
            }
            for i in 0..d1 {
                self.one_struct(x, i + j * d1, host)?;
            }
        }

        Ok(())
    }

    /// One struct element (the gateway's `one_struct`).
    fn one_struct(&mut self, x: &Sval, e: usize, host: &Host) -> Result<(), Unsupported> {
        let nf = x.nfields.max(0) as usize;
        let mut raw: Vec<(String, Option<String>)> = Vec::with_capacity(nf);
        for k in 0..nf {
            // SAFETY: the fields come from the tree the shim described
            let f = unsafe { &*x.fields.add(k) };
            raw.push((cstr(f.name).unwrap_or_default(), cstr(f.dname)));
        }

        let annotation = raw
            .iter()
            .any(|(n, _)| n == "_ArrayType_" || n == "x0x5F_ArrayType_");

        if self.packed && nf == 3 && self.annotated(x, e, &raw)? {
            return Ok(());
        }

        let zip = self.zip.clone();
        if annotation {
            // a JData annotation: its arrays as they are (the gateway clears the
            // compression while the annotation's fields are written)
            self.zip.clear();
        }

        self.header(nf, 0x80, 0xDE, 15);

        for (k, (fname, dname)) in raw.iter().enumerate() {
            let written = self.name(fname, dname.as_deref());
            self.str(&written);
            // element e (column-major) field k is elems[k * count + e]
            // SAFETY: the elements come from the tree the shim described
            let vp = unsafe { *x.elems.add(k * x.count.max(0) as usize + e) };
            if !vp.is_null() {
                // SAFETY: the null check passed
                let v = unsafe { &*vp };
                self.value(v, host)?;
            } else {
                self.byte(0xC0);
            }
        }

        self.zip = zip;
        Ok(())
    }

    /// mp_annotated: a plain N-D array annotation as a typed N-D array (the
    /// gateway's `annotated`).
    fn annotated(
        &mut self,
        x: &Sval,
        e: usize,
        raw: &[(String, Option<String>)],
    ) -> Result<bool, Unsupported> {
        let mut tp: Option<&Sval> = None;
        let mut sz: Option<&Sval> = None;
        let mut data: Option<&Sval> = None;

        for (k, (fname, dname)) in raw.iter().enumerate() {
            let d = self.name(fname, dname.as_deref());
            // SAFETY: the elements come from the tree the shim described
            let vp = unsafe { *x.elems.add(k * x.count.max(0) as usize + e) };
            if vp.is_null() {
                continue;
            }
            // SAFETY: the null check passed
            let v = unsafe { &*vp };
            if d == "_ArrayType_" {
                tp = Some(v);
            } else if d == "_ArraySize_" {
                sz = Some(v);
            } else if d == "_ArrayData_" {
                data = Some(v);
            }
        }

        let tp = match tp {
            Some(t) if t.kind == JDV_CHAR => t,
            _ => return Ok(false),
        };
        let sz = match sz {
            Some(s) if s.kind == JDV_NUMERIC => s,
            _ => return Ok(false),
        };
        let data = match data {
            Some(d) if d.kind == JDV_NUMERIC && d.complex == 0 => d,
            _ => return Ok(false),
        };

        let cls = text_of(tp);
        let ok = [
            "double", "single", "uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64",
            "int64", "logical",
        ];
        let types = [
            DType::Double,
            DType::Single,
            DType::UInt8,
            DType::Int8,
            DType::UInt16,
            DType::Int16,
            DType::UInt32,
            DType::Int32,
            DType::UInt64,
            DType::Int64,
            DType::UInt8,
        ];
        let idx = match ok.iter().position(|&c| c == cls) {
            Some(i) => i,
            None => return Ok(false),
        };

        let mut dims: Vec<u64> = Vec::new();
        let mut count = 1.0f64;
        let sn = sz.numel.max(0) as usize;
        for k in 0..sn {
            let d = self.get(sz, k)?;
            dims.push(d as u64);
            count *= d;
        }

        if count != data.numel.max(0) as f64 {
            return Ok(false);
        }

        let t = types[idx];
        // _ArrayData_ is row-major already: its elements in their stored order
        let order: Vec<usize> = (0..data.numel.max(0) as usize).collect();
        self.typed(data, &order, &dims, t)?;
        Ok(true)
    }

    /// mp_cell: an array (a matrix: its rows, row-major, as savebj; the gateway's
    /// `cells`).
    fn cells(&mut self, x: &Sval, host: &Host) -> Result<(), Unsupported> {
        let nd = x.ndims.max(0) as usize;
        let dm = self.dims(x);
        let n = x.numel.max(0) as usize;
        let vec = nd == 2 && (dm[0] == 1 || dm[1] == 1);
        let order: Vec<usize>;
        let d1: usize;

        if vec {
            order = (0..n).collect();
            d1 = dm[0].max(0) as usize;
        } else {
            // permute(x, ndims:-1:1), then (column-major) element k of that: the
            // row-major order
            order = self.row_major(x);
            d1 = dm.last().copied().unwrap_or(1).max(0) as usize;
        }

        let d1 = d1.max(1);
        let d2 = n / d1;
        self.header(d2, 0x90, 0xDC, 15);

        for j in 0..d2 {
            if d1 > 1 {
                self.header(d1, 0x90, 0xDC, 15);
            }
            for i in 0..d1 {
                // SAFETY: the children come from the tree the shim described
                let vp = unsafe { *x.items.add(order[i + j * d1]) };
                if !vp.is_null() {
                    // SAFETY: the null check passed
                    let v = unsafe { &*vp };
                    self.value(v, host)?;
                } else {
                    self.byte(0xC0);
                }
            }
        }

        Ok(())
    }

    // ---- the tree readers ----

    fn dims(&self, v: &Sval) -> Vec<i64> {
        let nd = v.ndims.max(0) as usize;
        if v.dims.is_null() || nd == 0 {
            return vec![v.numel.max(0)];
        }
        // SAFETY: dims comes from the tree the shim described
        unsafe { std::slice::from_raw_parts(v.dims, nd) }.to_vec()
    }

    fn dim(&self, v: &Sval, k: usize) -> i64 {
        let nd = v.ndims.max(0) as usize;
        if k >= nd || v.dims.is_null() {
            return 0;
        }
        // SAFETY: dims comes from the tree the shim described
        unsafe { *v.dims.add(k) }
    }
}

/// savemsgpack: the MessagePack bytes of the value `obj` (the tree the shim
/// described) under the root `root` (null or empty for none), with the options `o`.
pub fn save_msgpack(
    obj: &Sval,
    root: Option<&str>,
    o: &MSo,
    host: &Host,
) -> Result<Vec<u8>, Unsupported> {
    let root = root.unwrap_or("");
    let mut ms = MsgpackSaver::new(o)?;

    if !root.is_empty() {
        ms.out.push(0x81); // {rootname: obj}
        ms.str(root);
    }

    ms.value(obj, host)?;
    Ok(ms.out)
}

// ---- the number helpers ----

/// The element size of a DType (the gateway's `dtype_size`).
fn dtype_size(t: DType) -> usize {
    t.size()
}

/// The bits of a double cast to t (the gateway's `bits`: MATLAB's cast — integers
/// round and saturate, a NaN a 0; a float keeps its bits).
fn cast_bits(d: f64, t: DType) -> u64 {
    match t {
        DType::Double => d.to_bits(),
        DType::Single => (d as f32).to_bits() as u64,
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => {
            let nb = dtype_size(t) * 8;
            let lo = -(1i64 << (nb - 1)) as f64;
            let hi = (1i64 << (nb - 1)) as f64 - 1.0;
            let r = if d.is_nan() {
                0.0
            } else if d < lo {
                lo
            } else if d > hi {
                hi
            } else {
                round_half_away(d)
            };
            let i = if r >= 9223372036854775807.0 {
                i64::MAX
            } else {
                r as i64
            };
            let mask = if nb == 64 { !0u64 } else { (1u64 << nb) - 1 };
            (i as u64) & mask
        }
        _ => {
            let nb = dtype_size(t) * 8;
            let hi = 2f64.powi(nb as i32) - 1.0;
            let r = if d.is_nan() || d < 0.0 {
                0.0
            } else if d > hi {
                hi
            } else {
                round_half_away(d)
            };
            if r >= 18446744073709551615.0 {
                u64::MAX
            } else {
                r as u64
            }
        }
    }
}

/// The integer or float type a range of whole values takes (savebj's choice; the
/// gateway's type_of tail): a double class a float beyond the integer ranges.
fn range_type(mn: f64, mx: f64, cls: i32) -> DType {
    if mn >= 0.0 {
        if mx <= 255.0 {
            return DType::UInt8;
        }
        if mx <= 65535.0 {
            return DType::UInt16;
        }
        if mx <= 4294967295.0 {
            return DType::UInt32;
        }
        if mx <= 18446744073709551615.0 {
            return DType::UInt64;
        }
    } else {
        if mn >= -128.0 && mx <= 127.0 {
            return DType::Int8;
        }
        if mn >= -32768.0 && mx <= 32767.0 {
            return DType::Int16;
        }
        if mn >= -2147483648.0 && mx <= 2147483647.0 {
            return DType::Int32;
        }
        if mn >= -9223372036854775808.0 && mx <= 9223372036854775807.0 {
            return DType::Int64;
        }
    }
    if cls == 1 {
        DType::Single
    } else {
        DType::Double
    }
}

/// C's round(): half away from zero.
fn round_half_away(d: f64) -> f64 {
    if d >= 0.0 {
        (d + 0.5).floor()
    } else {
        (d - 0.5).ceil()
    }
}

// ---- the tree readers ----

fn byte_at(p: *const u8, at: usize) -> u8 {
    if p.is_null() {
        return 0;
    }
    // SAFETY: the data comes from the tree the shim described
    unsafe { *p.add(at) }
}

fn byte_range(p: *const u8, at: usize, n: usize) -> Vec<u8> {
    if p.is_null() || n == 0 {
        return Vec::new();
    }
    // SAFETY: the data comes from the tree the shim described
    unsafe { std::slice::from_raw_parts(p.add(at), n) }.to_vec()
}

fn f64_at(p: *const u8, at: usize) -> f64 {
    if p.is_null() {
        return 0.0;
    }
    let mut b = [0u8; 8];
    // SAFETY: the data comes from the tree the shim described
    b.copy_from_slice(unsafe { std::slice::from_raw_parts(p.add(at), 8) });
    f64::from_le_bytes(b)
}

fn i64_at(p: *const u8, at: usize) -> i64 {
    if p.is_null() {
        return 0;
    }
    let mut b = [0u8; 8];
    // SAFETY: the data comes from the tree the shim described
    b.copy_from_slice(unsafe { std::slice::from_raw_parts(p.add(at), 8) });
    i64::from_le_bytes(b)
}

fn u64_at(p: *const u8, at: usize) -> u64 {
    if p.is_null() {
        return 0;
    }
    let mut b = [0u8; 8];
    // SAFETY: the data comes from the tree the shim described
    b.copy_from_slice(unsafe { std::slice::from_raw_parts(p.add(at), 8) });
    u64::from_le_bytes(b)
}

fn f32_at(p: *const u8, at: usize) -> f32 {
    if p.is_null() {
        return 0.0;
    }
    let mut b = [0u8; 4];
    // SAFETY: the data comes from the tree the shim described
    b.copy_from_slice(unsafe { std::slice::from_raw_parts(p.add(at), 4) });
    f32::from_le_bytes(b)
}

fn data_slice(v: &Sval, n: usize) -> &[u8] {
    if v.data.is_null() || n == 0 {
        return &[];
    }
    // SAFETY: the data comes from the tree the shim described
    unsafe { std::slice::from_raw_parts(v.data, n) }
}

/// A char value's text: the shim converted it to UTF-8 (the gateway's `text`,
/// utf8_of of the mxArray's chars).
fn text_of(v: &Sval) -> String {
    // nbytes, not numel: a MATLAB char of 1 element is up to 4 UTF-8 bytes
    let n = v.nbytes.max(0) as usize;
    if v.data.is_null() || n == 0 {
        return String::new();
    }
    // SAFETY: the shim converted the chars to n UTF-8 bytes at data
    String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(v.data, n) }).into_owned()
}
