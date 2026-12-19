// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The save direction: the mxArray the shim describes (the `jd_sval` tree) into
//! the Value the gateway's `Saver` builds, and the BJData bytes of it. The tree
//! is read during the call only; what the Saver keeps are Values of its own.

use jdai::bjwrite::{dump, soa_eligible, SoA, WriteOptions};
use jdai::dtype::DType;
use jdai::jdata::{encode, EncodeOptions};
use jdai::value::{Key, NdArray, Order, Value};
use std::collections::HashMap;

// The jd_sval kinds (shim/jdai_node.h).
pub const JDV_EMPTY: i32 = 0;
pub const JDV_NUMERIC: i32 = 1;
pub const JDV_CHAR: i32 = 2;
pub const JDV_CELL: i32 = 3;
pub const JDV_STRUCT: i32 = 4;
pub const JDV_SPARSE: i32 = 5;

// The class ids the shim passes: the JD_CL_* values of jdai_node.h (the node
// tree's own numbering — the host's mxClassID order differs between MATLAB and
// Octave, so the shim maps both to these).
const JD_CL_DOUBLE: i32 = 0;
const JD_CL_SINGLE: i32 = 1;
const JD_CL_INT8: i32 = 2;
const JD_CL_UINT8: i32 = 3;
const JD_CL_INT16: i32 = 4;
const JD_CL_UINT16: i32 = 5;
const JD_CL_INT32: i32 = 6;
const JD_CL_UINT32: i32 = 7;
const JD_CL_INT64: i32 = 8;
const JD_CL_UINT64: i32 = 9;
const JD_CL_LOGICAL: i32 = 10;

/// One value of the tree the shim described (the `jd_sval` of jdai_node.h).
#[repr(C)]
pub struct Sval {
    pub kind: i32,
    pub cls: i32,
    pub complex: i32,
    pub ndims: i64,
    pub dims: *const i64,
    pub numel: i64,
    pub data: *const u8,
    pub nbytes: i64,
    pub imag: *const u8,
    pub items: *const *const Sval,
    pub count: i64,
    pub fields: *const Sfield,
    pub nfields: i64,
    pub elems: *const *const Sval,
    pub ir: *const i64,
    pub jc: *const i64,
}

/// One field name of a struct: the name as MATLAB holds it, and decodevarname
/// of it when it holds "0x" (the gateway's `key`), or null.
#[repr(C)]
pub struct Sfield {
    pub name: *const i8,
    pub dname: *const i8,
}

/// The options of a save (the gateway's Saver reads them off the opt struct).
#[repr(C)]
pub struct Sopt {
    pub compression: *const i8,
    pub compression_list: i32,
    pub compress_array_size: f64,
    pub compress_string_size: f64,
    pub singlet_cell: i32,
    pub singlet_array: i32,
    pub array_to_struct: i32,
    pub keep_type: i32,
    pub unpack_hex: i32,
    pub format_version: f64,
    pub soa_format: *const i8,
    pub soa_threshold: f64,
    pub nest_array: i32,
    pub debug: i32,
    pub message_pack: i32,
    pub ubjson: i32,
    pub jsonp: *const i8,
    pub append: i32,
    pub endian: *const i8,
    pub has_file_endian: i32,
    pub has_encoding: i32,
}

/// A refused option or value: the shim raises it as jdai:unsupported, and
/// jsonlab's .m code takes the input over.
pub struct Unsupported(pub String);

/// The gateway's `Saver`: the options it reads off the opt struct, the Value it
/// builds, and the WriteOptions/EncodeOptions it writes with.
pub struct Saver {
    zip: String,
    zipsize: f64,
    strzip: f64,
    singlet_cell: bool,
    singlet_array: bool,
    array_to_struct: bool,
    keep_type: bool,
    unpack_hex: bool,
    fv: f64,
    soa_row: bool,
    soa_threshold: f64,
    wo: WriteOptions,
    eo: EncodeOptions,
    keys: HashMap<String, String>,
}

/// A C string as an owned String, or None for a null pointer.
pub fn cstr(p: *const i8) -> Option<String> {
    if p.is_null() {
        None
    } else {
        Some(
            unsafe { std::ffi::CStr::from_ptr(p) }
                .to_string_lossy()
                .into_owned(),
        )
    }
}

impl Saver {
    /// The gateway's Saver constructor: the options it refuses raise
    /// jdai:unsupported, and jsonlab's .m code takes the input over.
    pub fn new(opt: &Sopt) -> Result<Saver, Unsupported> {
        let compression = cstr(opt.compression);

        // Compression held several codecs: a list, left to the .m code
        if opt.compression_list != 0 {
            return Err(Unsupported("several codecs (a Compression list)".into()));
        }

        let zip = compression.unwrap_or_else(|| "zlib".to_string());
        let soa_format = cstr(opt.soa_format).unwrap_or_else(|| "col".to_string());
        let mut s = Saver {
            zip,
            zipsize: opt.compress_array_size,
            strzip: opt.compress_string_size,
            singlet_cell: opt.singlet_cell != 0,
            singlet_array: opt.singlet_array != 0,
            array_to_struct: opt.array_to_struct != 0,
            keep_type: opt.keep_type != 0,
            unpack_hex: opt.unpack_hex != 0,
            fv: opt.format_version,
            soa_row: soa_format == "row" || soa_format == "r",
            soa_threshold: opt.soa_threshold,
            wo: WriteOptions::default(),
            eo: EncodeOptions::default(),
            keys: HashMap::new(),
        };

        if opt.nest_array != 0
            || opt.debug != 0
            || opt.message_pack != 0
            || opt.ubjson != 0
            || cstr(opt.jsonp).unwrap_or_default() != ""
            || opt.append != 0
            || cstr(opt.endian).unwrap_or_else(|| "L".to_string()) != "L"
            || opt.has_file_endian != 0
            || opt.has_encoding != 0
            || s.zip.starts_with("blosc2")
        {
            return Err(Unsupported("these options".into()));
        }

        if !s.zip.is_empty() && !jdai_codecs::zmat::has_method(&s.zip) {
            return Err(Unsupported("this compression method".into()));
        }

        s.wo.compact = !s.keep_type;
        s.wo.keep_order = false;
        s.wo.typed_list_min = 0;
        s.wo.soa = if s.fv >= 4.0 {
            if s.soa_row {
                SoA::Row
            } else {
                SoA::Column
            }
        } else {
            SoA::Off
        };
        s.wo.soa_threshold = s.soa_threshold;
        // The gateway marks the records lists (the ones from struct arrays) and
        // lets only those become SoA; jdai-rs now carries that mark (Value::records),
        // so only the struct arrays' records lists are written as SoA — a cell's
        // list of annotated objects stays a plain list, as savebj.m writes it.
        s.wo.soa_records_only = true;
        s.eo.compression = s.zip.clone();
        s.eo.compress_min = if s.zipsize < 0.0 { 0 } else { s.zipsize as u64 };
        s.eo.annotate = s.array_to_struct;
        s.eo.annotate_nd = true;
        s.eo.annotate_bool = true; // BJData has no typed boolean array: savebj annotates
        s.eo.keep_order = false;

        Ok(s)
    }

    /// A field name as savebj writes it: decodevarname of it when it holds
    /// "0x" and UnpackHex is on (the gateway's `key`). The shim decoded it;
    /// without a decoding the name stays.
    fn key(&mut self, name: &str, dname: Option<&str>) -> String {
        if !self.unpack_hex || !name.contains("0x") {
            return name.to_string();
        }

        if let Some(hit) = self.keys.get(name) {
            return hit.clone();
        }

        let r = dname.unwrap_or(name).to_string();
        self.keys.insert(name.to_string(), r.clone());
        r
    }

    /// An annotation is a struct to savebj.m (jdataencode made it one):
    /// SingletArray wraps it in a list below the root.
    fn singlet(&self, v: Value, level: i32) -> Value {
        if !self.singlet_array || level <= 0 {
            return v;
        }

        Value::list(vec![v])
    }

    /// The gateway's `any`: the value of an mxArray at a nesting level.
    pub fn any(
        &mut self,
        v: &Sval,
        level: i32,
        nosub: bool,
        named: bool,
    ) -> Result<Value, Unsupported> {
        match v.kind {
            JDV_CELL => self.cell(v, level),
            JDV_STRUCT => self.strct(v, level),
            JDV_CHAR => self.text(v),
            JDV_SPARSE => Ok(self.singlet(self.sparse_v(v)?, level)),
            JDV_EMPTY => Ok(Value::Null),
            JDV_NUMERIC => {
                // jdataencode.m pre-encodes complex and N-D arrays into structs,
                // which SingletArray wraps; compression and ArrayToStruct are
                // annotations mat2ubjson writes in place
                let m = self.mat(v, nosub, named)?;
                let preencoded = v.complex != 0 || v.ndims > 2;
                Ok(if matches!(m, Value::Object(_)) && preencoded {
                    self.singlet(m, level)
                } else {
                    m
                })
            }
            _ => Err(Unsupported(format!(
                "values of class {}",
                class_name(v.cls)
            ))),
        }
    }

    /// The gateway's `mat`: a numeric or logical array's Value.
    fn mat(&mut self, v: &Sval, nosub: bool, named: bool) -> Result<Value, Unsupported> {
        let n = v.numel.max(0) as usize;
        let d = self.dims(v);
        let cpx = v.complex != 0;
        // a logical array is annotated: BJData has no typed array of booleans
        let annotate = !nosub
            && ((d.len() > 2 && n > 0)
                || cpx
                || self.array_to_struct
                || (v.cls == JD_CL_LOGICAL && n > 1)
                || (!self.zip.is_empty() && n as f64 > self.zipsize));

        if n == 0 {
            if !annotate || named {
                return Ok(Value::Null); // 'Z'
            }

            // mat2ubjson's header without a name: the type and size, then _ArrayData_ Z
            let mut mm = Vec::new();
            mm.push(("_ArrayType_".to_string(), Value::string(class_name(v.cls))));
            let sz = NdArray::from_bytes(
                DType::UInt64,
                vec![d.len() as u64],
                Order::RowMajor,
                false,
                dims_bytes(&d),
            )
            .map_err(|e| Unsupported(e.to_string()))?;
            mm.push(("_ArraySize_".to_string(), Value::nd(sz)));
            mm.push(("_ArrayData_".to_string(), Value::Null));
            return Ok(Value::map(mm));
        }

        let a = self.ndarray_of(v)?;

        if annotate {
            return encode(&Value::nd(a), &self.eo).map_err(|e| Unsupported(e.to_string()));
        }

        let mut a = a;

        if a.dtype == DType::Bool {
            if n == 1 {
                return Ok(Value::Bool(a.bytes()[0] != 0));
            }

            a.dtype = DType::UInt8; // nosub: savebj writes the bytes
        }

        if n == 1 {
            let x = Self::element(&a);

            // savebj.m wraps a single number only on its floating-point path: a
            // whole number (without KeepType) is written as an integer, unwrapped
            let xv = if a.dtype.is_float() { a.get(0) } else { 0.0 };
            let whole = xv.is_finite() && xv == xv.floor();

            if self.singlet_array && a.dtype.is_float() && (self.keep_type || !whole) {
                return Ok(Value::list(vec![x]));
            }

            return Ok(x);
        }

        if d.len() == 2 && d[0] == 1 {
            a.dims = vec![d[1]]; // a row: [$t#n
        }

        Ok(Value::nd(a))
    }

    /// The gateway's `element`: one element's Value.
    fn element(a: &NdArray) -> Value {
        if a.dtype.is_signed() {
            let es = a.dtype.size();
            let mut buf = [0u8; 8];
            buf[..es].copy_from_slice(&a.bytes()[..es.min(8)]);
            let mut i = i64::from_le_bytes(buf);
            let bits = es as i32 * 8;

            if bits < 64 && ((i >> (bits - 1)) & 1) != 0 {
                i |= !0i64 << bits;
            }

            return Value::integer(i, a.dtype);
        }

        if a.dtype.is_integer() {
            let es = a.dtype.size();
            let mut buf = [0u8; 8];
            buf[..es].copy_from_slice(&a.bytes()[..es.min(8)]);
            return Value::uinteger(u64::from_le_bytes(buf), a.dtype);
        }

        Value::number(a.dtype, a.get(0))
    }

    /// The gateway's `ndarray_of`: an array's elements as an NDArray
    /// (column-major; complex interleaved).
    fn ndarray_of(&self, v: &Sval) -> Result<NdArray, Unsupported> {
        let t =
            dtype_of(v.cls).ok_or_else(|| Unsupported(format!("class {}", class_name(v.cls))))?;
        let cpx = v.complex != 0;
        let d = self.dims(v);
        let n = v.numel.max(0) as usize;
        let es = t.size();
        let mut a =
            NdArray::make(t, &d, Order::ColMajor, cpx).map_err(|e| Unsupported(e.to_string()))?;

        if t == DType::Bool {
            // logicals: one byte per element (the shim passes mxGetLogicals as bytes)
            let src = self.data(v);
            for k in 0..n {
                a.bytes_mut()[k] = if src.get(k).copied().unwrap_or(0) != 0 {
                    1
                } else {
                    0
                };
            }
        } else if cpx {
            let re = self.data(v);
            let im = self.imag_slice(v);
            for k in 0..n {
                let r = re.get(k * es..(k + 1) * es).unwrap_or(&[0; 8]);
                let i = im.get(k * es..(k + 1) * es).unwrap_or(&[0; 8]);
                let at = k * 2 * es;
                a.bytes_mut()[at..at + es].copy_from_slice(r);
                a.bytes_mut()[at + es..at + 2 * es].copy_from_slice(i);
            }
        } else if n > 0 {
            let src = self.data(v);
            let want = n * es;
            a.bytes_mut()[..want].copy_from_slice(
                src.get(..want)
                    .ok_or_else(|| Unsupported("short data".into()))?,
            );
        }

        Ok(a)
    }

    /// The gateway's `text`: a char array's Value (UTF-8 bytes; a char matrix is
    /// a list of one string per row — the shim passes the rows as children).
    fn text(&self, v: &Sval) -> Result<Value, Unsupported> {
        let n = v.numel.max(0) as usize;

        if n as f64 >= self.strzip {
            return Err(Unsupported("compressed strings".into()));
        }

        let rows = self.items(v);

        if n == 0 || rows.is_empty() {
            return Ok(Value::string_bytes(self.data(v)));
        }

        // a char matrix: one string per row
        let mut out = Vec::with_capacity(rows.len());

        for &c in rows {
            // SAFETY: the child pointers come from the tree the shim described
            let row = unsafe { &*c };
            out.push(Value::string_bytes(self.data(row)));
        }

        Ok(Value::list(out))
    }

    /// The gateway's `sparse`: the pre-processed sparse array
    /// [i; j; values] (vectors one index row), 1-based.
    fn sparse_v(&self, v: &Sval) -> Result<Value, Unsupported> {
        let d = self.dims(v);
        let m = *d.first().unwrap_or(&0) as usize;
        let nc = *d.get(1).unwrap_or(&0) as usize;
        let ir = self.i64s(v.ir, v.numel.max(0) as usize);
        let jc = self.i64s(v.jc, nc + 1);
        let nnz = jc.last().copied().unwrap_or(0).max(0) as usize;
        let cpx = v.complex != 0;
        let logical = v.cls == JD_CL_LOGICAL;
        let colvec = nc == 1;
        let rowvec = m == 1 && nc != 1;
        let r = (if colvec || rowvec { 1 } else { 2 }) + if cpx { 2 } else { 1 };
        let mut rows = vec![0.0f64; r * nnz];
        let pr = self.f64s(v.data, nnz);
        let pi = self.f64s(v.imag, nnz);
        let lb = self.data(v);
        let mut k = 0usize;

        for j in 0..nc {
            let from = *jc.get(j).unwrap_or(&0).max(&0) as usize;
            let to = *jc.get(j + 1).unwrap_or(&0).max(&0) as usize;
            for p in from..to.min(nnz) {
                let mut rr = 0usize;

                if !rowvec {
                    rows[rr * nnz + k] = ir.get(p).copied().unwrap_or(0) as f64 + 1.0;
                    rr += 1;
                }

                if !colvec {
                    rows[rr * nnz + k] = j as f64 + 1.0;
                    rr += 1;
                }

                rows[rr * nnz + k] = if logical {
                    if lb.get(p).copied().unwrap_or(0) != 0 {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    pr.get(p).copied().unwrap_or(0.0)
                };

                if cpx {
                    rr += 1;
                    rows[rr * nnz + k] = pi.get(p).copied().unwrap_or(0.0);
                }

                k += 1;
            }
        }

        let mut mm = Vec::new();
        mm.push((
            "_ArrayType_".to_string(),
            Value::string(if logical { "logical" } else { "double" }),
        ));
        let sz = NdArray::from_bytes(
            DType::UInt64,
            vec![2],
            Order::RowMajor,
            false,
            dims_bytes(&[m as u64, nc as u64]),
        )
        .map_err(|e| Unsupported(e.to_string()))?;
        mm.push(("_ArraySize_".to_string(), Value::nd(sz)));

        if cpx {
            mm.push(("_ArrayIsComplex_".to_string(), Value::Bool(true)));
        }

        mm.push(("_ArrayIsSparse_".to_string(), Value::Bool(true)));

        if nnz == 0 {
            mm.push(("_ArrayData_".to_string(), Value::Null));
            return Ok(Value::map(mm));
        }

        let data = NdArray::from_bytes(
            DType::Double,
            vec![r as u64, nnz as u64],
            Order::RowMajor,
            false,
            f64_bytes(&rows),
        )
        .map_err(|e| Unsupported(e.to_string()))?;

        if !self.zip.is_empty() && (m as f64) * (nc as f64) > self.zipsize {
            let zs = NdArray::from_bytes(
                DType::UInt64,
                vec![2],
                Order::RowMajor,
                false,
                dims_bytes(&[r as u64, nnz as u64]),
            )
            .map_err(|e| Unsupported(e.to_string()))?;
            let z = jdai_codecs::zmat::compress(
                &self.zip,
                data.bytes(),
                0,
                &jdai_codecs::zmat::Options::default(),
            )
            .map_err(|e| Unsupported(e.to_string()))?;
            let zb = NdArray::from_bytes(
                DType::UInt8,
                vec![z.len() as u64],
                Order::RowMajor,
                false,
                z,
            )
            .map_err(|e| Unsupported(e.to_string()))?;
            mm.push(("_ArrayZipSize_".to_string(), Value::nd(zs)));
            mm.push((
                "_ArrayZipType_".to_string(),
                Value::string(self.zip.clone()),
            ));
            mm.push(("_ArrayZipData_".to_string(), Value::nd(zb)));
        } else {
            mm.push(("_ArrayData_".to_string(), Value::nd(data)));
        }

        Ok(Value::map(mm))
    }

    /// The gateway's `cell`: cell2ubjson — rows of a 2-D cell (more dims
    /// flattened into columns), columns wrapped.
    fn cell(&mut self, v: &Sval, level: i32) -> Result<Value, Unsupported> {
        let mut d = self.dims(v);
        let len = v.numel.max(0) as usize;

        if len == 0 {
            return Ok(Value::Null);
        }

        // the element order: non-vectors are permuted (dims reversed), then 2-D
        let vec = d.len() == 2 && (d[0] == 1 || d[1] == 1);
        let mut order: Vec<usize> = (0..len).collect();

        if !vec {
            let idx: Vec<u64> = order.iter().map(|&x| x as u64).collect();
            let perm = colmajor_to_rowmajor_u64(&idx, &d);
            order = perm.iter().map(|&x| x as usize).collect();
            d.reverse();
        }

        let rows = d[0] as usize;
        let cols = len / rows.max(1);

        if len == 1 && !self.singlet_cell {
            // SAFETY: the child pointers come from the tree the shim described
            let item = unsafe { &*(*v.items.add(0)) };
            return self.any(item, level, false, false);
        }

        let mut out = Vec::new();

        for j in 0..cols {
            let mut col = Vec::new();

            for i in 0..rows {
                // SAFETY: the child pointers come from the tree the shim described
                let c = unsafe { &*(*v.items.add(order[i + j * rows])) };
                col.push(self.any(c, level + 1, false, false)?);
            }

            if rows > 1 {
                out.push(Value::list(col));
            } else {
                out.append(&mut col);
            }
        }

        Ok(Value::list(out))
    }

    /// The gateway's `object`: one struct element's members.
    /// A struct array's field names as the record keys, computed once: every
    /// record of the array shares them, and building them per record is a String
    /// (and an Arc) allocation per field per record — a 20,000-record array
    /// spends most of its save in the allocator. A [`Key`] is an `Arc<[u8]>`, so
    /// a record's key is a reference-count bump, not a copy of the name.
    fn record_keys(&mut self, v: &Sval) -> Vec<Key> {
        let nf = v.nfields.max(0) as usize;
        let mut keys = Vec::with_capacity(nf);

        for f in 0..nf {
            // SAFETY: the field pointers come from the tree the shim described
            let fs = unsafe { &*v.fields.add(f) };
            let k = self.key(
                &cstr(fs.name).unwrap_or_default(),
                cstr(fs.dname).as_deref(),
            );
            keys.push(Key::from(k));
        }

        keys
    }

    fn object(
        &mut self,
        v: &Sval,
        e: usize,
        level: i32,
        keys: &[Key],
    ) -> Result<Value, Unsupported> {
        let nf = v.nfields.max(0) as usize;
        let ne = v.count.max(0) as usize;
        let mut m = Vec::with_capacity(nf);
        let mut nosub = false;

        for k in keys.iter() {
            nosub = nosub || k.as_bytes() == b"_ArrayType_";
        }

        for (f, k) in keys.iter().enumerate() {
            let x = unsafe { *v.elems.add(f * ne + e) };
            // a member: mat2ubjson writes its empty value as Z
            let val = if x.is_null() {
                Value::Null
            } else {
                // SAFETY: the element pointers come from the tree the shim described
                let x = unsafe { &*x };
                self.any(x, level + 1, nosub, true)?
            };
            m.push((k.clone(), val));
        }

        Ok(Value::map(m))
    }

    /// The gateway's `strct`: a struct array's Value (SoA records when they fit,
    /// else struct2ubjson: the elements by columns of a 2-D view).
    fn strct(&mut self, v: &Sval, level: i32) -> Result<Value, Unsupported> {
        let len = v.numel.max(0) as usize;
        let d = self.dims(v);

        if len == 0 {
            // an empty struct array: [], as savebj.m (and savejson) write it
            return Ok(Value::array());
        }

        if self.fv >= 4.0 && len > 1 {
            // records for a structure-of-arrays: row-major over the dims of a
            // 2-D (or more) array
            let mut isnd = d.len() >= 2;

            for &x in &d {
                isnd = isnd && x > 1;
            }

            // savebj.m decides on the raw values: before SingletArray wraps them,
            // and before compression or ArrayToStruct annotate them
            let saved = self.singlet_array;
            let savedats = self.array_to_struct;
            let savedzip = std::mem::take(&mut self.zip);
            self.singlet_array = false;
            self.array_to_struct = false;
            let recs = self.records(v, &d, isnd, level);
            self.singlet_array = saved;
            self.array_to_struct = savedats;
            self.zip = savedzip;
            let recs = recs?;

            if !annotated_fields(&recs) && soa_eligible(&recs, &self.wo) {
                return Ok(recs);
            }
        }

        // struct2ubjson: the elements by columns of a 2-D view, each column
        // wrapped when it has rows
        let rows = d[0] as usize;
        let cols = len / rows.max(1);
        let forcearray = len > 1 || (self.singlet_array && level > 0);
        let mut out = Vec::new();
        let keys = self.record_keys(v);

        for j in 0..cols {
            let mut col = Vec::new();

            for i in 0..rows {
                let lvl = level + if rows > 1 { 1 } else { 0 } + 1 + if forcearray { 1 } else { 0 };
                col.push(self.object(v, i + j * rows, lvl, &keys)?);
            }

            if rows > 1 {
                out.push(Value::list(col));
            } else {
                out.append(&mut col);
            }
        }

        if !forcearray {
            return Ok(out.remove(0));
        }

        Ok(Value::list(out))
    }

    /// The gateway's `records`: the struct array's elements as a records list.
    fn records(
        &mut self,
        v: &Sval,
        d: &[u64],
        isnd: bool,
        level: i32,
    ) -> Result<Value, Unsupported> {
        let len = v.numel.max(0) as usize;

        let keys = self.record_keys(v);

        if !isnd {
            let mut recs = Vec::with_capacity(len);

            for e in 0..len {
                recs.push(self.object(v, e, level + 1, &keys)?);
            }

            // the records mark: only a struct array's records list becomes SoA
            return Ok(Value::records(recs));
        }

        // nested row-major lists of the records
        let idx: Vec<u64> = (0..len as u64).collect();
        let perm = colmajor_to_rowmajor_u64(&idx, d);
        let mut at = 0usize;
        let mut r = self.nest(v, d, 0, &perm, &mut at, level, &keys)?;
        r.set_records(true);
        Ok(r)
    }

    /// The gateway's `nest`: nested row-major lists of the records.
    #[allow(clippy::too_many_arguments)]
    fn nest(
        &mut self,
        v: &Sval,
        d: &[u64],
        k: usize,
        perm: &[u64],
        at: &mut usize,
        level: i32,
        keys: &[Key],
    ) -> Result<Value, Unsupported> {
        let mut items = Vec::new();

        for _ in 0..d[k] {
            if k + 1 == d.len() {
                let e = perm[*at] as usize;
                *at += 1;
                items.push(self.object(v, e, level + 1, keys)?);
            } else {
                items.push(self.nest(v, d, k + 1, perm, at, level + 1, keys)?);
            }
        }

        Ok(Value::list(items))
    }

    fn items(&self, v: &Sval) -> &[*const Sval] {
        if v.items.is_null() || v.count <= 0 {
            return &[];
        }

        unsafe { std::slice::from_raw_parts(v.items, v.count as usize) }
    }

    fn dims(&self, v: &Sval) -> Vec<u64> {
        if v.dims.is_null() || v.ndims <= 0 {
            return vec![v.numel.max(0) as u64];
        }

        unsafe { std::slice::from_raw_parts(v.dims, v.ndims as usize) }
            .iter()
            .map(|&x| x as u64)
            .collect()
    }

    fn data(&self, v: &Sval) -> &[u8] {
        if v.data.is_null() || v.nbytes <= 0 {
            return &[];
        }

        unsafe { std::slice::from_raw_parts(v.data, v.nbytes as usize) }
    }

    fn imag_slice(&self, v: &Sval) -> &[u8] {
        if v.imag.is_null() || v.nbytes <= 0 {
            return &[];
        }

        unsafe { std::slice::from_raw_parts(v.imag, v.nbytes as usize) }
    }

    fn i64s(&self, p: *const i64, n: usize) -> Vec<i64> {
        if p.is_null() || n == 0 {
            return Vec::new();
        }

        unsafe { std::slice::from_raw_parts(p, n) }.to_vec()
    }

    fn f64s(&self, p: *const u8, n: usize) -> Vec<f64> {
        if p.is_null() || n == 0 {
            return Vec::new();
        }

        let bytes = unsafe { std::slice::from_raw_parts(p, n * 8) };
        bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

/// The gateway's `annotated_fields`: whether some record holds an annotation
/// (an object with _ArrayType_ or _ArrayIsSparse_).
/// Whether any record member carries an array annotation. The kinds are matched
/// directly: the `as_*` accessors build a typed error — a formatted message —
/// for the values that are not of the kind, and this runs over every member of
/// every record.
fn annotated_fields(v: &Value) -> bool {
    if let Value::Array(items) = v {
        return items.as_slice().iter().any(annotated_fields);
    }

    if let Value::Object(members) = v {
        for (_, x) in members.as_slice() {
            if let Value::Object(ms) = x {
                if ms.iter().any(|(k, _)| {
                    let b = k.as_bytes();
                    b == b"_ArrayType_" || b == b"_ArrayIsSparse_"
                }) {
                    return true;
                }
            }

            if annotated_fields(x) {
                return true;
            }
        }
    }

    false
}

/// The class name the gateway's annotations carry.
fn class_name(cls: i32) -> &'static str {
    match cls {
        JD_CL_DOUBLE => "double",
        JD_CL_SINGLE => "single",
        JD_CL_INT8 => "int8",
        JD_CL_UINT8 => "uint8",
        JD_CL_INT16 => "int16",
        JD_CL_UINT16 => "uint16",
        JD_CL_INT32 => "int32",
        JD_CL_UINT32 => "uint32",
        JD_CL_INT64 => "int64",
        JD_CL_UINT64 => "uint64",
        JD_CL_LOGICAL => "logical",
        _ => "char",
    }
}

/// The class as a DType.
fn dtype_of(cls: i32) -> Option<DType> {
    match cls {
        JD_CL_DOUBLE => Some(DType::Double),
        JD_CL_SINGLE => Some(DType::Single),
        JD_CL_INT8 => Some(DType::Int8),
        JD_CL_UINT8 => Some(DType::UInt8),
        JD_CL_INT16 => Some(DType::Int16),
        JD_CL_UINT16 => Some(DType::UInt16),
        JD_CL_INT32 => Some(DType::Int32),
        JD_CL_UINT32 => Some(DType::UInt32),
        JD_CL_INT64 => Some(DType::Int64),
        JD_CL_UINT64 => Some(DType::UInt64),
        JD_CL_LOGICAL => Some(DType::Bool),
        _ => None,
    }
}

/// u64 dimensions as little-endian bytes.
fn dims_bytes(d: &[u64]) -> Vec<u8> {
    let mut v = Vec::with_capacity(d.len() * 8);
    for &x in d {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v
}

/// f64 values as little-endian bytes.
fn f64_bytes(v: &[f64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 8);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// Column-major to row-major over u64 indices (the gateway's
/// nd::colmajor_to_rowmajor).
fn colmajor_to_rowmajor_u64(src: &[u64], dims: &[u64]) -> Vec<u64> {
    let n = dims.len();
    let total: usize = dims.iter().map(|&d| d as usize).product();
    let mut out = vec![0u64; total];

    if n == 0 || total == 0 {
        return src.to_vec();
    }

    // the column-major position of each row-major index
    let mut cms = vec![0usize; n];
    let mut s = 1usize;
    for k in 0..n {
        cms[k] = s;
        s *= dims[k] as usize;
    }

    let mut idx = vec![0usize; n];
    for slot in out.iter_mut() {
        let mut cm = 0usize;
        for k in 0..n {
            cm += idx[k] * cms[k];
        }
        *slot = src[cm.min(src.len() - 1)];
        for k in (0..n).rev() {
            idx[k] += 1;
            if idx[k] < dims[k] as usize {
                break;
            }
            idx[k] = 0;
        }
    }

    out
}

/// Save the value: the gateway's save_binary, minus the file writing (the shim
/// does FileName) — the BJData bytes of `obj` under the root `root`.
pub fn save(
    obj: &Sval,
    root: Option<&str>,
    forceroot: bool,
    opt: &Sopt,
) -> Result<Vec<u8>, Unsupported> {
    // save_binary's plain check: numeric, logical, char, struct, cell — and a
    // sparse value is numeric (or logical), so it is plain too; any() writes it
    // as the pre-processed [i; j; values] annotation
    let plain = matches!(
        obj.kind,
        JDV_NUMERIC | JDV_CHAR | JDV_CELL | JDV_STRUCT | JDV_SPARSE
    );

    if !plain {
        return Err(Unsupported(format!(
            "values of class {}",
            class_name(obj.cls)
        )));
    }

    let mut root = root.unwrap_or("").to_string();

    if root.is_empty() && forceroot {
        if matches!(obj.kind, JDV_STRUCT | JDV_CELL) {
            root = "root".to_string();
        } else {
            return Err(Unsupported("ForceRootName without a name".into()));
        }
    }

    let mut sv = Saver::new(opt)?;
    let level = if root.is_empty() { 0 } else { 1 };
    let mut v = sv.any(obj, level, false, false)?;

    if !root.is_empty() {
        let k = sv.key(&root, None);
        v = Value::map(vec![(k, v)]);
    }

    dump(&v, &sv.wo).map_err(|e| Unsupported(e.to_string()))
}
