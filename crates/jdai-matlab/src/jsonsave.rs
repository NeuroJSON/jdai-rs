// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! savejson: the mxArray tree the shim describes into JSON text, as savejson.m
//! writes it (after jdataencode.m pre-encodes complex, sparse and N-D arrays).
//! The port of the gateway's `JsonSaver`; the number formats follow C's printf
//! (`jdai::ryu::printf_g` for `%g`, Rust's rounding for `%f`/`%d`).

use crate::save::{cstr, Sval, Unsupported};
use jdai::ryu::printf_g;
use std::collections::HashMap;

// The jd_sval kinds (save.rs).
use crate::save::{JDV_CELL, JDV_CHAR, JDV_NUMERIC, JDV_SPARSE, JDV_STRUCT};

// The class ids (the JD_CL_* of jdai_node.h, as save.rs numbers them).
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

/// The options of a savejson (the `jd_jsopt` of jdai_node.h).
#[repr(C)]
pub struct JSo {
    pub compression: *const i8,
    pub compression_list: i32,
    pub compress_array_size: f64,
    pub compress_string_size: f64,
    pub compact: i32,
    pub singlet_cell: i32,
    pub singlet_array: i32,
    pub format_version: f64,
    pub int_format: *const i8,
    pub float_format: *const i8,
    pub unpack_hex: i32,
    pub array_to_struct: i32,
    pub parselogical: i32,
    pub arrayindent: i32,
    pub emptynull: i32,
    pub inf: *const i8,
    pub nan: *const i8,
    pub jsonp: *const i8,
    pub nest_array: i32,
    pub builtin_json: i32,
    pub preencode: i32,
    pub usearrayshape: i32,
    pub annotatearray: i32,
    pub usearrayzipsize: i32,
    pub base64: i32,
    pub has_prefix: i32,
    pub arraychunks: i32,
    pub has_whitespaces: i32,
    pub utf8: i32,
    pub has_encoding: i32,
}

/// A number format: the whole printf format, its conversion and precision, and
/// the text around it (the gateway's `NumFormat`).
pub struct NumFormat {
    fmt: String,
    pre: String,
    post: String,
    flags: String,
    conv: char,
    /// The explicit precision after a '.', or None when the format has none.
    prec: Option<usize>,
}

impl NumFormat {
    /// The gateway's NumFormat: parse the format, refusing the ones it cannot
    /// honour (no conversion, more than one, `%%` or escapes around it).
    fn new(f: &str) -> Result<NumFormat, Unsupported> {
        let b = f.as_bytes();
        let mut at = usize::MAX;
        let mut k = 0;

        while k < b.len() {
            if b[k] == b'%' {
                if k + 1 < b.len() && b[k + 1] == b'%' {
                    k += 2;
                    continue;
                }
                if at != usize::MAX {
                    return Err(Unsupported(
                        "number formats with more than one conversion".into(),
                    ));
                }
                at = k;
            }
            k += 1;
        }

        if at == usize::MAX {
            return Err(Unsupported("number formats without a conversion".into()));
        }

        let mut e = at + 1;
        while e < b.len() && b"-+ #0123456789.".contains(&b[e]) {
            e += 1;
        }

        if e >= b.len() || !b"fFeEgGdi".contains(&b[e]) {
            return Err(Unsupported("this number format".into()));
        }

        let conv = b[e] as char;

        // the precision: the digits after a '.' in the run before the conversion
        let mut prec = None;
        let mut j = at + 1;
        while j < e {
            if b[j] == b'.' {
                let mut p = 0usize;
                let mut any = false;
                let mut m = j + 1;
                while m < b.len() && b[m].is_ascii_digit() {
                    p = p * 10 + (b[m] - b'0') as usize;
                    any = true;
                    m += 1;
                }
                if any {
                    prec = Some(p);
                }
                break;
            }
            j += 1;
        }

        let pre = f[..at].to_string();
        let post = f[e + 1..].to_string();
        let mut flags = String::new();
        for &m in &b[at + 1..e] {
            if m == b'.' {
                break;
            }
            flags.push(m as char);
        }

        if pre.contains('%') || post.contains('%') || pre.contains('\\') || post.contains('\\') {
            return Err(Unsupported("number formats with %% or escapes".into()));
        }

        Ok(NumFormat {
            fmt: f.to_string(),
            pre,
            post,
            flags,
            conv,
            prec,
        })
    }

    /// Write `v` in this format (the gateway's `NumFormat::put`).
    fn put(&self, out: &mut String, v: f64) -> Result<(), Unsupported> {
        if !v.is_finite() {
            // sprintf prints NaN/Inf as words (the field width kept)
            if self.flags.contains('+') || self.flags.contains(' ') {
                return Err(Unsupported("signed number formats with Inf or NaN".into()));
            }

            let mut w = String::from("%");
            for c in self.flags.chars() {
                if c == '-' || c.is_ascii_digit() || (c == '0' && w.len() > 1) {
                    w.push(c);
                }
            }
            w.push('s');
            let word = if v.is_nan() {
                "NaN"
            } else if v > 0.0 {
                "Inf"
            } else {
                "-Inf"
            };
            out.push_str(&self.pre);
            out.push_str(&sprintf_s(&w, word));
            out.push_str(&self.post);
            return Ok(());
        }

        out.push_str(&self.pre);

        match self.conv {
            'd' | 'i' => {
                if v != v.floor() || v.abs() >= 9007199254740992.0 {
                    return Err(Unsupported("%d formats of fractions".into()));
                }
                out.push_str(&self.int_text(v as i64));
            }
            'f' | 'F' => {
                let p = self.prec.unwrap_or(6);
                out.push_str(&format!("{:.*}", p, v));
            }
            'e' | 'E' => {
                let p = self.prec.unwrap_or(6);
                out.push_str(&sci(v, p, self.conv == 'E'));
            }
            _ => {
                // %g / %G: jdai's printf_g, the precision C defaults to 6
                let p = self.prec.unwrap_or(6).max(1);
                out.push_str(&printf_g(v, p));
            }
        }

        out.push_str(&self.post);
        Ok(())
    }

    /// `%d`/`%i`: an integer with the format's field width and flags (C's
    /// snprintf("%[flags][width]d", i)).
    fn int_text(&self, i: i64) -> String {
        let b = self.fmt.as_bytes();
        let mut at = usize::MAX;
        for k in 0..b.len() {
            if b[k] == b'%' && (k + 1 >= b.len() || b[k + 1] != b'%') {
                at = k;
                break;
            }
        }

        // the run between '%' and the conversion: flags and a width
        let mid = if at != usize::MAX {
            let conv = b
                .iter()
                .position(|&c| b"fFeEgGdi".contains(&c))
                .unwrap_or(b.len().saturating_sub(1));
            &self.fmt[(at + 1).min(self.fmt.len())..conv.min(self.fmt.len())]
        } else {
            ""
        };

        let left = mid.contains('-');
        let zero = mid.contains('0');
        let plus = mid.contains('+');
        let space = mid.contains(' ');
        let width: usize = mid
            .chars()
            .filter(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse()
            .unwrap_or(0);

        let mut sign = "";
        let mut digits = format!("{i}");
        if i < 0 {
            sign = "-";
            digits = format!("{}", -i);
        } else if plus {
            sign = "+";
        } else if space {
            sign = " ";
        }

        let body = format!("{sign}{digits}");
        if body.len() >= width {
            return body;
        }

        let pad = width - body.len();
        if zero && !left {
            format!("{sign}{}{digits}", "0".repeat(pad))
        } else if left {
            format!("{body}{}", " ".repeat(pad))
        } else {
            format!("{}{}", " ".repeat(pad), body)
        }
    }
}

/// `%s` with a field width (the NaN/Inf word path): C's sprintf("%[flags]Ns", word).
fn sprintf_s(w: &str, word: &str) -> String {
    let width: usize = w
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect::<String>()
        .parse()
        .unwrap_or(0);
    let left = w.contains('-');

    if word.len() >= width {
        return word.to_string();
    }

    let pad = width - word.len();
    if left {
        format!("{word}{}", " ".repeat(pad))
    } else {
        format!("{}{}", " ".repeat(pad), word)
    }
}

/// C's `%e`: d.ddde+XX with at least two exponent digits.
fn sci(v: f64, prec: usize, upper: bool) -> String {
    let s = format!("{:.*e}", prec, v);
    match s.split_once(['e', 'E']) {
        Some((m, e)) => {
            let (sign, digits) = match e.split_once(['+', '-']) {
                Some((sg, d)) => (sg.to_string(), d.parse::<i32>().unwrap_or(0)),
                None => ("+".to_string(), e.parse::<i32>().unwrap_or(0)),
            };
            let a = digits.abs();
            let es = if a < 10 {
                format!("e{sign}0{a}")
            } else {
                format!("e{sign}{a}")
            };
            let es = if upper { es.to_uppercase() } else { es };
            format!("{m}{es}")
        }
        None => s,
    }
}

/// A 2-D numeric matrix to print: borrowed from the tree or owned (the gateway's
/// `Num`). The elements read column-major (rows vary fastest), as MATLAB holds them.
pub struct Num {
    pub rows: usize,
    pub cols: usize,
    pub isint: bool,
    pub islogical: bool,
    /// The class id (JD_CL_*) of the borrowed data, or -1 for owned doubles.
    pub cls: i32,
    /// The borrowed column-major bytes (one element per `cls`), or empty.
    pub data: Vec<u8>,
    /// The owned doubles (column-major).
    pub own: Vec<f64>,
    /// int64/uint64 bits for `exact` (column-major), with the signed flag.
    pub bits: Option<(Vec<u64>, bool)>,
}

impl Num {
    fn numel(&self) -> usize {
        self.rows * self.cols
    }

    /// An owned matrix of these doubles (column-major).
    fn owned(rows: usize, cols: usize, v: Vec<f64>, isint: bool) -> Num {
        Num {
            rows,
            cols,
            isint,
            islogical: false,
            cls: -1,
            data: Vec::new(),
            own: v,
            bits: None,
        }
    }

    /// The element k as a double.
    fn at(&self, k: usize) -> f64 {
        if self.cls >= 0 {
            return load_elem(&self.data, k, self.cls);
        }
        *self.own.get(k).unwrap_or(&0.0)
    }

    /// The exact text of an int64/uint64 element beyond the doubles' reach, or
    /// None when it is within 2^53 (printed as a double) or not a 64-bit integer.
    fn exact(&self, k: usize) -> Option<String> {
        let (bits, signed) = self.bits.as_ref()?;
        let x = *bits.get(k)?;
        if *signed {
            let i = x as i64;
            if (-9007199254740992..=9007199254740992).contains(&i) {
                return None;
            }
            Some(format!("{i}"))
        } else if x > 9007199254740992 {
            Some(format!("{x}"))
        } else {
            None
        }
    }
}

/// One element of the borrowed data as a double.
fn load_elem(d: &[u8], k: usize, cls: i32) -> f64 {
    let es = class_bytes(cls);
    let at = k * es;
    let take = |n: usize| -> u64 {
        let mut u = 0u64;
        for i in 0..n {
            u |= u64::from(d.get(at + i).copied().unwrap_or(0)) << (8 * i);
        }
        u
    };

    match cls {
        JD_CL_DOUBLE => f64::from_le_bytes(d[at..at + 8].try_into().unwrap_or([0; 8])),
        JD_CL_SINGLE => f32::from_le_bytes(d[at..at + 4].try_into().unwrap_or([0; 4])) as f64,
        JD_CL_LOGICAL => {
            if *d.get(k).unwrap_or(&0) != 0 {
                1.0
            } else {
                0.0
            }
        }
        JD_CL_INT8 => take(1) as i8 as f64,
        JD_CL_UINT8 => take(1) as f64,
        JD_CL_INT16 => take(2) as i16 as f64,
        JD_CL_UINT16 => take(2) as f64,
        JD_CL_INT32 => take(4) as i32 as f64,
        JD_CL_UINT32 => take(4) as f64,
        JD_CL_INT64 => take(8) as i64 as f64,
        JD_CL_UINT64 => take(8) as f64,
        _ => 0.0,
    }
}

/// The bytes per element of a class.
fn class_bytes(cls: i32) -> usize {
    match cls {
        JD_CL_DOUBLE | JD_CL_INT64 | JD_CL_UINT64 => 8,
        JD_CL_SINGLE | JD_CL_INT32 | JD_CL_UINT32 => 4,
        JD_CL_INT16 | JD_CL_UINT16 => 2,
        _ => 1,
    }
}

/// Whether the class is a whole-number one.
fn is_int_class(cls: i32) -> bool {
    matches!(
        cls,
        JD_CL_INT8
            | JD_CL_UINT8
            | JD_CL_INT16
            | JD_CL_UINT16
            | JD_CL_INT32
            | JD_CL_UINT32
            | JD_CL_INT64
            | JD_CL_UINT64
    )
}

/// The class name as savejson.m writes it.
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

/// A name to write before a value, or none (the gateway's `Name`).
#[derive(Clone)]
struct Name {
    has: bool,
    s: String,
}

impl Name {
    fn none() -> Name {
        Name {
            has: false,
            s: String::new(),
        }
    }

    fn named(s: &str) -> Name {
        Name {
            has: true,
            s: s.to_string(),
        }
    }
}

/// One field of a JData annotation (the gateway's `Field`).
struct Field {
    name: String,
    /// 0: text, 1: logical scalar, 2: numbers
    kind: i32,
    text: String,
    flag: bool,
    num: Num,
}

impl Field {
    fn text(name: &str, t: &str) -> Field {
        Field {
            name: name.to_string(),
            kind: 0,
            text: t.to_string(),
            flag: false,
            num: Num::owned(0, 0, Vec::new(), false),
        }
    }

    fn flag(name: &str, b: bool) -> Field {
        Field {
            name: name.to_string(),
            kind: 1,
            text: String::new(),
            flag: b,
            num: Num::owned(0, 0, Vec::new(), false),
        }
    }

    fn num(name: &str, m: Num) -> Field {
        Field {
            name: name.to_string(),
            kind: 2,
            text: String::new(),
            flag: false,
            num: m,
        }
    }
}

/// The gateway's `JsonSaver`: the options, and the writers (any / mat / matdata /
/// str / cell / strct / preencoded / annotation).
pub struct JsonSaver {
    zip: String,
    zipsize: f64,
    tab: String,
    nl: String,
    sep: String,
    inf: String,
    nan: String,
    singletcell: bool,
    singletarray: bool,
    unpackhex: bool,
    arraytostruct: bool,
    parselogical: bool,
    arrayindent: bool,
    emptynull: bool,
    intfmt: NumFormat,
    floatfmt: NumFormat,
    keys: HashMap<String, String>,
}

impl JsonSaver {
    /// The gateway's JsonSaver constructor: the options it refuses raise
    /// jdai:unsupported, and savejson.m takes the input over.
    fn new(opt: &JSo) -> Result<JsonSaver, Unsupported> {
        let compression = cstr(opt.compression);

        if opt.compression_list != 0 {
            return Err(Unsupported("several codecs (a Compression list)".into()));
        }

        let zip = compression.unwrap_or_else(|| "zlib".to_string());
        let compact = opt.compact == 1;
        let fv = opt.format_version;
        let strzip = opt.compress_string_size;
        let intfmt = NumFormat::new(&cstr(opt.int_format).unwrap_or_else(|| "%.0f".to_string()))?;
        let floatfmt =
            NumFormat::new(&cstr(opt.float_format).unwrap_or_else(|| "%.16g".to_string()))?;

        if opt.nest_array != 0
            || opt.builtin_json != 0
            || opt.preencode == 0
            || fv <= 1.9
            || (!zip.is_empty() && strzip.is_finite())
            || opt.has_whitespaces != 0
            || opt.base64 != 0
            || opt.usearrayzipsize != 0
            || opt.usearrayshape != 0
            || opt.annotatearray != 0
            || opt.has_prefix != 0
            || opt.arraychunks != 0
            || opt.has_encoding != 0
        {
            return Err(Unsupported("these options".into()));
        }

        // the compression method: one savejson.m knows, and in this build
        const METHODS: [&str; 9] = [
            "zlib", "gzip", "lzma", "lzip", "lz4", "lz4hc", "zstd", "labelac", "slabelac",
        ];
        let known = zip.is_empty() || METHODS.contains(&zip.as_str());
        if !known || (!zip.is_empty() && !jdai_codecs::zmat::has_method(&zip)) {
            return Err(Unsupported("this compression method".into()));
        }

        Ok(JsonSaver {
            tab: if compact {
                String::new()
            } else {
                "\t".to_string()
            },
            nl: if compact {
                String::new()
            } else {
                "\n".to_string()
            },
            sep: if compact {
                ",".to_string()
            } else {
                ",\n".to_string()
            },
            inf: cstr(opt.inf).unwrap_or_else(|| "\"$1_Inf_\"".to_string()),
            nan: cstr(opt.nan).unwrap_or_else(|| "\"_NaN_\"".to_string()),
            singletcell: opt.singlet_cell != 0,
            singletarray: opt.singlet_array == 1,
            unpackhex: opt.unpack_hex != 0,
            arraytostruct: opt.array_to_struct != 0,
            parselogical: opt.parselogical == 1,
            arrayindent: opt.arrayindent == 1,
            emptynull: opt.emptynull != 0,
            zipsize: opt.compress_array_size,
            intfmt,
            floatfmt,
            keys: HashMap::new(),
            zip,
        })
    }

    fn pad(&self, out: &mut String, level: i32) {
        for _ in 0..level.max(0) {
            out.push_str(&self.tab);
        }
    }

    fn named(&self, out: &mut String, name: &str) {
        out.push('"');
        out.push_str(name);
        out.push_str("\":");
    }

    /// A field name as savejson writes it: decodevarname of it when it holds
    /// "0x" and UnpackHex is on (the gateway's `key`).
    fn key(&mut self, name: &str, dname: Option<&str>) -> String {
        if !self.unpackhex || !name.contains("0x") {
            return name.to_string();
        }

        if let Some(hit) = self.keys.get(name) {
            return hit.clone();
        }

        let r = dname.unwrap_or(name).to_string();
        self.keys.insert(name.to_string(), r.clone());
        r
    }

    /// The gateway's `run`: the JSON text of `obj` under the root `root`.
    fn run(&mut self, root: &str, obj: &Sval, forceroot: bool) -> Result<String, Unsupported> {
        let mut name = root.to_string();
        let rootisarray = name.is_empty() && !forceroot;

        if !rootisarray && name.is_empty() {
            if matches!(obj.kind, JDV_STRUCT | JDV_CELL) {
                name = "root".to_string();
            } else {
                return Err(Unsupported("ForceRootName without a name".into()));
            }
        }

        let mut out = String::with_capacity(4096);

        if rootisarray {
            self.any(&mut out, &Name::none(), obj, 0, false)?;
            out.push_str(&self.nl);
        } else {
            out.push('{');
            out.push_str(&self.nl);
            let k = self.key(&name, None);
            self.any(&mut out, &Name::named(&k), obj, 1, false)?;
            out.push_str(&self.nl);
            out.push_str("}\n");
        }

        Ok(out)
    }

    /// The gateway's `any`: obj2json, with jdataencode's pre-encoding of complex,
    /// sparse and N-D arrays.
    fn any(
        &mut self,
        out: &mut String,
        name: &Name,
        v: &Sval,
        level: i32,
        nosub: bool,
    ) -> Result<(), Unsupported> {
        match v.kind {
            JDV_CELL => {
                let d = self.dims(v);
                if d.len() > 2 {
                    return Err(Unsupported("N-D cell arrays".into()));
                }
                let rows = *d.first().unwrap_or(&0);
                let n = v.numel.max(0) as usize;
                let cols = n.checked_div(rows).unwrap_or(n);
                self.cell(out, name, v, rows, cols, level, nosub)
            }
            JDV_STRUCT => self.strct(out, name, v, level, nosub),
            JDV_CHAR => self.str(out, name, v, level),
            JDV_SPARSE | JDV_NUMERIC => {
                let d = self.dims(v);
                let n = v.numel.max(0) as usize;

                if n > 0 && (v.kind == JDV_SPARSE || v.complex != 0 || d.len() > 2) {
                    return self.preencoded(out, name, v, level);
                }

                let rows = if d.is_empty() { 0 } else { d[0] };
                let cols = if rows > 0 { n / rows.max(1) } else { n };
                let mut m = Num {
                    rows,
                    cols,
                    isint: is_int_class(v.cls),
                    islogical: v.cls == JD_CL_LOGICAL,
                    cls: v.cls,
                    data: self.data(v).to_vec(),
                    own: Vec::new(),
                    bits: self.bits_of(v),
                };
                if d.len() > 2 {
                    m.rows = 0;
                    m.cols = 0;
                }
                self.mat(
                    out,
                    name,
                    &m,
                    &d,
                    level,
                    nosub,
                    class_name(v.cls),
                    v.complex != 0,
                )
            }
            _ => {
                // an empty or null value: mat of a 0x0 double (the gateway's any(nullptr))
                let m = Num::owned(0, 0, Vec::new(), false);
                self.mat(out, name, &m, &[0, 0], level, nosub, "double", false)
            }
        }
    }

    fn data(&self, v: &Sval) -> &[u8] {
        if v.data.is_null() || v.nbytes <= 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(v.data, v.nbytes as usize) }
    }

    /// The int64/uint64 bits of a numeric value, for `exact`.
    fn bits_of(&self, v: &Sval) -> Option<(Vec<u64>, bool)> {
        if v.cls != JD_CL_INT64 && v.cls != JD_CL_UINT64 {
            return None;
        }
        let d = self.data(v);
        let n = v.numel.max(0) as usize;
        let mut bits = Vec::with_capacity(n);
        for k in 0..n {
            let at = k * 8;
            let mut u = 0u64;
            for i in 0..8 {
                u |= u64::from(d.get(at + i).copied().unwrap_or(0)) << (8 * i);
            }
            bits.push(u);
        }
        Some((bits, v.cls == JD_CL_INT64))
    }

    fn dims(&self, v: &Sval) -> Vec<usize> {
        if v.dims.is_null() || v.ndims <= 0 {
            return vec![v.numel.max(0) as usize];
        }
        unsafe { std::slice::from_raw_parts(v.dims, v.ndims as usize) }
            .iter()
            .map(|&x| x as usize)
            .collect()
    }

    fn child<'a>(&self, v: &'a Sval, k: usize) -> &'a Sval {
        unsafe { &*(*v.items.add(k)) }
    }

    fn field<'a>(&self, v: &'a Sval, e: usize, f: usize) -> Option<&'a Sval> {
        let p = unsafe { *v.elems.add(f * v.count.max(0) as usize + e) };
        if p.is_null() {
            None
        } else {
            Some(unsafe { &*p })
        }
    }

    fn nfields(&self, v: &Sval) -> usize {
        v.nfields.max(0) as usize
    }

    fn field_name(&self, v: &Sval, f: usize) -> (String, Option<String>) {
        let fs = unsafe { &*v.fields.add(f) };
        (cstr(fs.name).unwrap_or_default(), cstr(fs.dname))
    }

    /// The dimensions as `[1,2,3]` (the gateway's `size_text`).
    fn size_text(d: &[usize]) -> String {
        let mut s = String::from("[");
        for (k, x) in d.iter().enumerate() {
            if k > 0 {
                s.push(',');
            }
            s.push_str(&x.to_string());
        }
        s.push(']');
        s
    }

    /// A row of numbers (the gateway's `row_of`).
    fn row_of(v: &[usize]) -> Num {
        let d: Vec<f64> = v.iter().map(|&x| x as f64).collect();
        Num::owned(1, d.len(), d, false)
    }

    /// The gateway's `escape`: escapejsonstring. A string of plain printable
    /// ASCII (no quote or backslash) goes as it is; otherwise the JSON escapes,
    /// then a spelled-out `\uXXXX` stays an escape, then the other control
    /// characters as `\u00XX` (the gateway's `ctrl_escapes`).
    fn escape(out: &mut String, s: &[u8]) {
        let plain = s
            .iter()
            .all(|c| (32..=126).contains(c) && *c != b'"' && *c != b'\\');

        if plain {
            // the bytes as they are (the gateway's std::string keeps them); a String
            // can only hold them when they are UTF-8, which lossy keeps for the rest
            out.push_str(&String::from_utf8_lossy(s));
            return;
        }

        // the bytes as the gateway's std::string holds them: the JSON escapes for the
        // ASCII specials, every other byte kept as it is
        let mut e = Vec::with_capacity(s.len() + 8);
        for &c in s {
            match c {
                b'\\' => e.extend_from_slice(b"\\\\"),
                b'"' => e.extend_from_slice(b"\\\""),
                8 => e.extend_from_slice(b"\\b"),
                12 => e.extend_from_slice(b"\\f"),
                b'\n' => e.extend_from_slice(b"\\n"),
                b'\r' => e.extend_from_slice(b"\\r"),
                b'\t' => e.extend_from_slice(b"\\t"),
                _ => e.push(c),
            }
        }

        if e.len() < 6 || !e.contains(&b'\\') {
            Self::ctrl_escapes(out, &e);
            return;
        }

        // a \uXXXX the text spelled out stays an escape: \\uXXXX back to \uXXXX
        let mut r = Vec::with_capacity(e.len());
        let mut k = 0;
        while k < e.len() {
            if e[k] == b'\\'
                && k + 6 < e.len()
                && e[k + 1] == b'\\'
                && e[k + 2] == b'u'
                && (k + 3..k + 7).all(|m| e.get(m).is_some_and(|c| c.is_ascii_hexdigit()))
            {
                r.push(b'\\');
                r.extend_from_slice(&e[k + 2..k + 7]);
                k += 7;
            } else {
                r.push(e[k]);
                k += 1;
            }
        }

        Self::ctrl_escapes(out, &r);
    }

    /// The other control characters as `\u00XX` (the gateway's `ctrl_escapes`). The
    /// bytes go as they are — a control byte (always ASCII, never a UTF-8 continuation)
    /// becomes `\u00XX`, the rest is kept; the gateway pushes its std::string bytes
    /// through, and a String can only hold UTF-8, which lossy keeps for the remainder.
    fn ctrl_escapes(out: &mut String, e: &[u8]) {
        let mut r = Vec::with_capacity(e.len());
        for &c in e {
            if c < 32 {
                r.extend_from_slice(format!("\\u{c:04x}").as_bytes());
            } else {
                r.push(c);
            }
        }
        out.push_str(&String::from_utf8_lossy(&r));
    }

    /// regexprep(txt, '([-+]*)Inf', opt.inf) and strrep(txt, 'NaN', opt.nan)
    /// (the gateway's `specials`).
    fn specials(&self, t: &str, hasinf: bool, hasnan: bool) -> String {
        let mut s = String::with_capacity(t.len() + 16);

        if hasinf {
            let b = t.as_bytes();
            let mut k = 0;
            while k < t.len() {
                let mut e = k;
                while e < t.len() && (b[e] == b'-' || b[e] == b'+') {
                    e += 1;
                }

                if e + 3 <= t.len() && &t[e..e + 3] == "Inf" {
                    let sign = &t[k..e];
                    // the inf_ template: $1 is the captured sign
                    let ib = self.inf.as_bytes();
                    let mut j = 0;
                    while j < ib.len() {
                        if ib[j] == b'$' && j + 1 < ib.len() && ib[j + 1] == b'1' {
                            s.push_str(sign);
                            j += 2;
                        } else {
                            s.push(ib[j] as char);
                            j += 1;
                        }
                    }
                    k = e + 3;
                } else if e > k {
                    s.push_str(&t[k..e]);
                    k = e;
                } else {
                    s.push(t[k..k + 1].chars().next().unwrap());
                    k += 1;
                }
            }
        } else {
            s.push_str(t);
        }

        if hasnan {
            let r = s.replace("NaN", &self.nan);
            s = r;
        }

        s
    }

    /// Compressed, base64: the bytes of `nbytes` of `es`-byte elements (the
    /// gateway's `zipped`).
    fn zipped(&self, p: &[u8], es: usize, nx: u64, ny: u64) -> Result<String, Unsupported> {
        // labelac and slabelac label whole elements of the array's shape (zmat::compress
        // labels bytes: a double array's 8 bytes each, which no other encoder reads back as
        // its elements; and it took arrays of more than 65536 distinct values)
        let z = if self.zip == "labelac" {
            jdai_codecs::labelac::labelac_compress(p, es, nx, ny)
                .map_err(|e| Unsupported(e.to_string()))?
        } else if self.zip == "slabelac" {
            jdai_codecs::labelac::slabelac_compress(p, es, nx, ny)
                .map_err(|e| Unsupported(e.to_string()))?
        } else {
            jdai_codecs::zmat::compress(&self.zip, p, 0, &jdai_codecs::zmat::Options::default())
                .map_err(|e| Unsupported(e.to_string()))?
        };

        if self.zip == "base64" {
            return Ok(String::from_utf8_lossy(&z).into_owned());
        }

        Ok(base64_encode(&z))
    }

    /// The gateway's `annotation`: jdataencode's fields as struct2json writes a
    /// scalar struct.
    fn annotation(
        &mut self,
        out: &mut String,
        name: &Name,
        fields: Vec<Field>,
        level: i32,
    ) -> Result<(), Unsupported> {
        let forcearray = self.singletarray && level > 0;
        let p1 = level + if forcearray { 1 } else { 0 };
        let inner = level + 1 + if forcearray { 1 } else { 0 };

        if forcearray {
            self.pad(out, level);
            if name.has {
                self.named(out, &name.s);
            }
            out.push('[');
            out.push_str(&self.nl);
        }

        self.pad(out, p1);
        if name.has && !forcearray {
            self.named(out, &name.s);
        }
        out.push('{');
        out.push_str(&self.nl);

        for (k, f) in fields.iter().enumerate() {
            if f.kind == 0 {
                self.pad(out, inner);
                self.named(out, &f.name);
                out.push('"');
                if f.name == "_ArrayZipData_" {
                    out.push_str(&f.text);
                } else {
                    Self::escape(out, f.text.as_bytes());
                }
                out.push('"');
            } else if f.kind == 1 {
                let mut b = Num::owned(1, 1, vec![if f.flag { 1.0 } else { 0.0 }], false);
                b.islogical = true;
                let d = [1usize, 1];
                let nm = Name::named(&f.name);
                self.mat(out, &nm, &b, &d, inner, true, "logical", false)?;
            } else {
                let d = [f.num.rows, f.num.cols];
                let nm = Name::named(&f.name);
                self.mat(out, &nm, &f.num, &d, inner, true, "double", false)?;
            }

            if k + 1 < fields.len() {
                out.push(',');
            }
            out.push_str(&self.nl);
        }

        self.pad(out, p1);
        out.push('}');

        if forcearray {
            out.push_str(&self.nl);
            self.pad(out, level);
            out.push(']');
        }

        Ok(())
    }

    /// The gateway's `preencoded`: jdataencode's mat2jd of complex, sparse and
    /// N-D arrays, written as an annotation.
    fn preencoded(
        &mut self,
        out: &mut String,
        name: &Name,
        v: &Sval,
        level: i32,
    ) -> Result<(), Unsupported> {
        let d = self.dims(v);
        let n = v.numel.max(0) as usize;
        let cls = v.cls;
        let cpx = v.complex != 0;
        let zip = !self.zip.is_empty() && n as f64 > self.zipsize;
        let mut f = Vec::new();
        f.push(Field::text("_ArrayType_", class_name(cls)));
        f.push(Field::num("_ArraySize_", Self::row_of(&d)));

        if cpx {
            if is_int_class(cls) {
                return Err(Unsupported("complex integers".into()));
            }
            f.push(Field::flag("_ArrayIsComplex_", true));
        }

        if v.kind == JDV_SPARSE {
            if cls != JD_CL_DOUBLE {
                return Err(Unsupported("sparse logical arrays".into()));
            }
            f.push(Field::flag("_ArrayIsSparse_", true));

            let m = *d.first().unwrap_or(&0);
            let nc = *d.get(1).unwrap_or(&0);
            let vec = m == 1 || nc == 1;
            let ir = self.i64s(v.ir, n);
            let jc = self.i64s(v.jc, nc + 1);
            let re_all = self.f64s(v.data, n);
            let im_all = if cpx {
                self.f64s(v.imag, n)
            } else {
                Vec::new()
            };
            let lb = self.data(v);

            let mut idx = Vec::new();
            let mut idy = Vec::new();
            let mut re = Vec::new();
            let mut im = Vec::new();

            for j in 0..nc {
                let from = *jc.get(j).unwrap_or(&0).max(&0) as usize;
                let to = *jc.get(j + 1).unwrap_or(&0).max(&0) as usize;
                for k in from..to.min(n) {
                    let x = if cls == JD_CL_LOGICAL {
                        if lb.get(k).copied().unwrap_or(0) != 0 {
                            1.0
                        } else {
                            0.0
                        }
                    } else {
                        re_all.get(k).copied().unwrap_or(0.0)
                    };
                    let y = im_all.get(k).copied().unwrap_or(0.0);
                    if x == 0.0 && y == 0.0 {
                        continue;
                    }
                    let row = ir.get(k).copied().unwrap_or(0);
                    idx.push(if vec {
                        (row + j as i64 * m as i64 + 1) as f64
                    } else {
                        (row + 1) as f64
                    });
                    idy.push((j + 1) as f64);
                    re.push(x);
                    im.push(y);
                }
            }

            let nnz = re.len();
            let mut rows: Vec<&Vec<f64>> = vec![&idx];
            if !vec {
                rows.push(&idy);
            }
            rows.push(&re);
            if cpx {
                rows.push(&im);
            }
            let r = rows.len();

            if zip {
                // the R x nnz pre-processed array, row-major: each row after the other
                let mut inter = vec![0.0f64; r * nnz];
                for rr in 0..r {
                    for k in 0..nnz {
                        inter[rr * nnz + k] = rows[rr][k];
                    }
                }
                let zs = [r, nnz];
                f.push(Field::text("_ArrayZipType_", &self.zip));
                f.push(Field::num("_ArrayZipSize_", Self::row_of(&zs)));
                let bytes = f64_bytes(&inter);
                f.push(Field::text(
                    "_ArrayZipData_",
                    &self.zipped(&bytes, 8, nnz as u64, r as u64)?,
                ));
            } else if nnz == 0 {
                f.push(Field::num(
                    "_ArrayData_",
                    Num::owned(0, 0, Vec::new(), false),
                ));
            } else {
                // column-major R x nnz
                let mut cm = vec![0.0f64; r * nnz];
                for k in 0..nnz {
                    for rr in 0..r {
                        cm[k * r + rr] = rows[rr][k];
                    }
                }
                f.push(Field::num("_ArrayData_", Num::owned(r, nnz, cm, false)));
            }

            return self.annotation(out, name, f, level);
        }

        // dense: row-major (permute(item, ndims:-1:1)), logical as uint8
        let es = class_bytes(cls);
        let src = self.data(v).to_vec();
        let re = colmajor_to_rowmajor_bytes(&src, &d, es);

        let mut im = Vec::new();
        if cpx {
            let isrc = if v.imag.is_null() {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(v.imag, v.nbytes.max(0) as usize) }.to_vec()
            };
            im = colmajor_to_rowmajor_bytes(&isrc, &d, es);
        }

        let dcls = if cls == JD_CL_LOGICAL {
            JD_CL_UINT8
        } else {
            cls
        };

        if zip {
            let zs = [if cpx { 2 } else { 1 }, n];
            let bytes = if cpx {
                let mut b = re.clone();
                b.extend_from_slice(&im);
                b
            } else {
                re.clone()
            };
            f.push(Field::text("_ArrayZipType_", &self.zip));
            f.push(Field::num("_ArrayZipSize_", Self::row_of(&zs)));
            let lnx = if cpx {
                0
            } else {
                *d.last().unwrap_or(&1) as u64
            };
            let lny = if cpx || d.len() < 2 {
                1
            } else {
                d[d.len() - 2] as u64
            };
            f.push(Field::text(
                "_ArrayZipData_",
                &self.zipped(&bytes, es, lnx, lny)?,
            ));
        } else {
            let mut vals = vec![0.0f64; if cpx { 2 * n } else { n }];
            let tmp = Num {
                rows: 1,
                cols: n,
                isint: is_int_class(dcls),
                islogical: false,
                cls: dcls,
                data: re.clone(),
                own: Vec::new(),
                bits: None,
            };
            for k in 0..n {
                vals[if cpx { 2 * k } else { k }] = tmp.at(k);
            }

            if cpx {
                let tmp2 = Num {
                    rows: 1,
                    cols: n,
                    isint: is_int_class(dcls),
                    islogical: false,
                    cls: dcls,
                    data: im.clone(),
                    own: Vec::new(),
                    bits: None,
                };
                for k in 0..n {
                    vals[2 * k + 1] = tmp2.at(k);
                }
            }

            let mut data = Num::owned(if cpx { 2 } else { 1 }, n, vals, is_int_class(dcls));

            if !cpx && (dcls == JD_CL_INT64 || dcls == JD_CL_UINT64) {
                // the row-major numbers themselves, printed exactly
                data.own.clear();
                data.cls = dcls;
                data.data = re.clone();
                data.bits = self.u64_bits(&re, n, dcls == JD_CL_INT64);
            }

            f.push(Field::num("_ArrayData_", data));
        }

        self.annotation(out, name, f, level)
    }

    /// u64 bits of a little-endian byte slice.
    fn u64_bits(&self, d: &[u8], n: usize, _signed: bool) -> Option<(Vec<u64>, bool)> {
        let mut bits = Vec::with_capacity(n);
        for k in 0..n {
            let at = k * 8;
            let mut u = 0u64;
            for i in 0..8 {
                u |= u64::from(d.get(at + i).copied().unwrap_or(0)) << (8 * i);
            }
            bits.push(u);
        }
        Some((bits, _signed))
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

    /// The gateway's `str`: str2json — a char row as one string, a char matrix as
    /// a list of one string per row.
    fn str(
        &mut self,
        out: &mut String,
        name: &Name,
        v: &Sval,
        level: i32,
    ) -> Result<(), Unsupported> {
        let d = self.dims(v);

        if d.len() > 2 || (d[0] == 0 && d.get(1).copied().unwrap_or(0) > 0) {
            return Err(Unsupported("N-D or 0 x N char arrays".into()));
        }

        let r = d[0].max(1);
        let c = if d[0] == 0 {
            0
        } else {
            *d.get(1).unwrap_or(&0)
        };
        let zipdata = name.has && name.s == "_ArrayZipData_";
        let bytes = self.char_bytes(v, r, c);

        if r == 1 {
            self.pad(out, level);
            if name.has {
                self.named(out, &name.s);
            }
            out.push('"');
            if zipdata {
                out.push_str(&String::from_utf8_lossy(&bytes));
            } else {
                Self::escape(out, &bytes);
            }
            out.push('"');
            return Ok(());
        }

        self.pad(out, level);
        if name.has {
            self.named(out, &name.s);
        }
        out.push('[');
        out.push_str(&self.nl);

        // the rows of the UTF-8 byte matrix: the shim passed them as children
        let rows = self.row_children(v);
        for (ri, row) in rows.iter().enumerate() {
            self.pad(out, level + 1);
            out.push('"');
            if zipdata {
                out.push_str(&String::from_utf8_lossy(row));
            } else {
                Self::escape(out, row);
            }
            out.push('"');
            if ri + 1 < rows.len() {
                out.push_str(&self.sep);
            }
        }

        out.push_str(&self.nl);
        self.pad(out, level);
        out.push(']');
        Ok(())
    }

    /// The char array's UTF-8 bytes (a single row's, when r == 1).
    fn char_bytes(&self, v: &Sval, _r: usize, _c: usize) -> Vec<u8> {
        self.data(v).to_vec()
    }

    /// A char matrix's rows as UTF-8 byte slices (the shim passed them as children).
    fn row_children(&self, v: &Sval) -> Vec<Vec<u8>> {
        if v.items.is_null() || v.count <= 0 {
            return Vec::new();
        }
        let items = unsafe { std::slice::from_raw_parts(v.items, v.count as usize) };
        let mut out = Vec::with_capacity(items.len());
        for &c in items {
            let row = unsafe { &*c };
            out.push(self.data(row).to_vec());
        }
        out
    }

    /// The gateway's `cell`: cell2json over the elements (column-major) of a
    /// rows x cols cell.
    #[allow(clippy::too_many_arguments)]
    fn cell(
        &mut self,
        out: &mut String,
        name: &Name,
        v: &Sval,
        rows: usize,
        cols: usize,
        level: i32,
        nosub: bool,
    ) -> Result<(), Unsupported> {
        let len = rows * cols;
        let bracketlevel = if self.singletcell { 0 } else { 1 };
        let brackets = len > bracketlevel;
        // the name: written by the brackets below (then cleared), or passed to the
        // elements for the leaf writer to place (the no-brackets path)
        let mut elem_name = name.clone();

        if brackets {
            self.pad(out, level);
            if name.has {
                self.named(out, &name.s);
                elem_name = Name::none();
            }
            out.push('[');
            out.push_str(&self.nl);
        } else if len == 0 {
            self.pad(out, level);
            if name.has {
                self.named(out, &name.s);
            }
            out.push_str("[]");
            return Ok(());
        }

        let next = level + if rows > 1 { 1 } else { 0 } + if brackets { 1 } else { 0 };

        if rows > 1 {
            // num2cell(item, 2)': each row is a 1 x cols cell, written by the
            // same routine with rows == 1 (its own brackets, no name)
            for r in 0..rows {
                let row: Vec<&Sval> = (0..cols).map(|j| self.child(v, r + j * rows)).collect();
                self.cell_slice(out, &row, cols, next, nosub)?;
                if r + 1 < rows {
                    out.push(',');
                    out.push_str(&self.nl);
                }
            }
        } else {
            // a single row: the elements directly (the brackets are this call's)
            for k in 0..len {
                let c = self.child(v, k);
                self.any(out, &elem_name, c, next, nosub)?;
                if k + 1 < len {
                    out.push(',');
                    out.push_str(&self.nl);
                }
            }
        }

        if brackets {
            out.push_str(&self.nl);
            self.pad(out, level);
            out.push(']');
        }

        Ok(())
    }

    /// One row of a 2-D cell as a 1 x cols cell (the gateway's `cell` recursion
    /// with rows == 1): its own brackets, the elements written directly.
    fn cell_slice(
        &mut self,
        out: &mut String,
        items: &[&Sval],
        cols: usize,
        level: i32,
        nosub: bool,
    ) -> Result<(), Unsupported> {
        let len = cols;
        let bracketlevel = if self.singletcell { 0 } else { 1 };
        let brackets = len > bracketlevel;
        let name = Name::none();
        // the elements' level: this row's own brackets add one (the gateway's cell
        // recursion with rows == 1 computes next for its elements)
        let next = level + if brackets { 1 } else { 0 };

        if brackets {
            self.pad(out, level);
            out.push('[');
            out.push_str(&self.nl);
        }

        for (k, item) in items.iter().enumerate().take(len) {
            self.any(out, &name, item, next, nosub)?;
            if k + 1 < len {
                out.push(',');
                out.push_str(&self.nl);
            }
        }

        if brackets {
            out.push_str(&self.nl);
            self.pad(out, level);
            out.push(']');
        }

        Ok(())
    }

    /// Whether a field name is `what`, or its encodevarname form (x0x5F...).
    fn annotation_name(f: &str, what: &str) -> bool {
        f == what || (f.starts_with("x0x5F") && &f[5..] == what)
    }

    /// The gateway's `strct`: struct2json.
    fn strct(
        &mut self,
        out: &mut String,
        name: &Name,
        v: &Sval,
        level: i32,
        mut nosub: bool,
    ) -> Result<(), Unsupported> {
        let mut d = self.dims(v);
        let len = v.numel.max(0) as usize;

        if d.len() > 2 {
            let nonsingle = d.iter().filter(|&&x| x != 1).count();
            if nonsingle <= 2 {
                return Err(Unsupported("N-D struct arrays that squeeze to 2-D".into()));
            }
            d.resize(2, 1);
            d[1] = len / d[0].max(1);
        }

        while d.len() < 2 {
            d.push(1);
        }

        let r = d[0];
        let c = d[1];
        let forcearray = len > 1 || (self.singletarray && level > 0);
        let p1 = level + if r > 1 { 1 } else { 0 } + if forcearray { 1 } else { 0 };
        let nf = self.nfields(v);

        for e in 0..nf {
            let (fname, _) = self.field_name(v, e);
            if Self::annotation_name(&fname, "_ArrayType_") {
                nosub = true;
            }
        }

        if len == 0 {
            self.pad(out, level);
            if name.has {
                self.named(out, &name.s);
            }
            out.push_str("[]");
            return Ok(());
        }

        let mut names = Vec::with_capacity(nf);
        let mut bytestream = Vec::with_capacity(nf);
        for e in 0..nf {
            let (fname, dname) = self.field_name(v, e);
            names.push(self.key(&fname, dname.as_deref()));
            bytestream.push(Self::annotation_name(&fname, "_ByteStream_"));
        }

        if forcearray {
            self.pad(out, level);
            if name.has {
                self.named(out, &name.s);
            }
            out.push('[');
            out.push_str(&self.nl);
        }

        let inner = level + if r > 1 { 1 } else { 0 } + 1 + if forcearray { 1 } else { 0 };

        for j in 0..c {
            if r > 1 {
                self.pad(out, level + 1);
                out.push('[');
                out.push_str(&self.nl);
            }

            for i in 0..r {
                self.pad(out, p1);
                if name.has && len == 1 && !forcearray {
                    self.named(out, &name.s);
                }
                out.push('{');
                out.push_str(&self.nl);

                for e in 0..nf {
                    let fv = self.field(v, i + j * r, e);
                    let fname = Name::named(&names[e]);

                    let is_char = fv.is_some_and(|x| x.kind == JDV_CHAR);
                    if (nosub && is_char) || bytestream[e] {
                        match fv {
                            Some(x) if x.kind == JDV_CHAR => {
                                self.str(out, &fname, x, inner)?;
                            }
                            _ => return Err(Unsupported("a _ByteStream_ that is not text".into())),
                        }
                    } else {
                        match fv {
                            Some(x) => self.any(out, &fname, x, inner, nosub)?,
                            None => {
                                let m = Num::owned(0, 0, Vec::new(), false);
                                self.mat(out, &fname, &m, &[0, 0], inner, nosub, "double", false)?;
                            }
                        }
                    }

                    if e + 1 < nf {
                        out.push(',');
                    }
                    out.push_str(&self.nl);
                }

                self.pad(out, p1);
                out.push('}');

                if i + 1 < r {
                    out.push(',');
                    out.push_str(&self.nl);
                }
            }

            if r > 1 {
                out.push_str(&self.nl);
                self.pad(out, level + 1);
                out.push(']');
            }

            if j + 1 < c {
                out.push(',');
                out.push_str(&self.nl);
            }
        }

        if forcearray {
            out.push_str(&self.nl);
            self.pad(out, level);
            out.push(']');
        }

        Ok(())
    }

    /// The gateway's `mat`: mat2json (complex, sparse and N-D values arrive
    /// pre-encoded, or empty).
    #[allow(clippy::too_many_arguments)]
    fn mat(
        &mut self,
        out: &mut String,
        name: &Name,
        m: &Num,
        d: &[usize],
        level: i32,
        nosub: bool,
        cls: &str,
        cpx: bool,
    ) -> Result<(), Unsupported> {
        let n = m.numel();
        let anyd = d.iter().any(|&x| x > 0);
        let annotate = !nosub
            && (d.len() > 2
                || cpx
                || (n == 0 && anyd)
                || self.arraytostruct
                || (!self.zip.is_empty() && n as f64 > self.zipsize));

        if !annotate {
            self.pad(out, level);
            if name.has {
                self.named(out, &name.s);
            }
            self.matdata(out, m, level + 1)?;
            return Ok(());
        }

        if cpx && n > 0 {
            return Err(Unsupported("complex values in mat2json".into()));
        }

        self.pad(out, level);
        if name.has {
            self.named(out, &name.s);
        }
        out.push('{');
        out.push_str(&self.nl);
        self.pad(out, level + 1);
        out.push_str("\"_ArrayType_\":\"");
        out.push_str(cls);
        out.push_str("\",");
        out.push_str(&self.nl);
        self.pad(out, level + 1);
        out.push_str("\"_ArraySize_\":");
        out.push_str(&Self::size_text(d));
        out.push(',');
        out.push_str(&self.nl);

        if cpx {
            self.pad(out, level + 1);
            out.push_str("\"_ArrayIsComplex_\":true");
            out.push_str(&self.sep);
        }

        if !self.zip.is_empty() && n as f64 > self.zipsize {
            // fulldata = item(:)' of the row-major (permuted) item; logical as uint8
            let es = class_bytes(m.cls);
            let bytes = if m.cls >= 0 {
                colmajor_to_rowmajor_bytes(&m.data, &[m.rows, m.cols], es)
            } else {
                let mut b = Vec::with_capacity(n * 8);
                for c in 0..m.cols {
                    for r in 0..m.rows {
                        let x = m.own[r + c * m.rows];
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                }
                b
            };
            let zs = [1usize, n];
            self.pad(out, level + 1);
            out.push_str("\"_ArrayZipSize_\":");
            out.push_str(&Self::size_text(&zs));
            out.push_str(&self.sep);
            self.pad(out, level + 1);
            out.push_str("\"_ArrayZipType_\":\"");
            out.push_str(&self.zip);
            out.push('"');
            out.push_str(&self.sep);
            self.pad(out, level + 1);
            out.push_str("\"_ArrayZipData_\":\"");
            out.push_str(&self.zipped(&bytes, es, m.cols as u64, m.rows as u64)?);
            out.push('"');
            out.push_str(&self.nl);
        } else {
            // _ArrayData_: the row-major values as one row
            let mut row_vals = Vec::with_capacity(n);
            for r in 0..m.rows {
                for c in 0..m.cols {
                    row_vals.push(m.at(r + c * m.rows));
                }
            }

            let mut row = Num::owned(if n > 0 { 1 } else { 0 }, n, row_vals, m.isint);
            row.islogical = m.islogical;
            let mut bits = None;

            if m.cls == JD_CL_INT64 || m.cls == JD_CL_UINT64 {
                // the 64-bit integers: the numbers themselves, printed exactly
                let mut rb = Vec::with_capacity(n);
                for r in 0..m.rows {
                    for c in 0..m.cols {
                        let at = (r + c * m.rows) * 8;
                        let mut u = 0u64;
                        for i in 0..8 {
                            u |= u64::from(m.data.get(at + i).copied().unwrap_or(0)) << (8 * i);
                        }
                        rb.push(u);
                    }
                }
                row.cls = m.cls;
                row.data = m.data.clone();
                // the row-major order: rebuild the data row-major
                let mut rdata = Vec::with_capacity(n * 8);
                for r in 0..m.rows {
                    for c in 0..m.cols {
                        let at = (r + c * m.rows) * 8;
                        rdata.extend_from_slice(&m.data[at..(at + 8).min(m.data.len())]);
                    }
                }
                row.data = rdata;
                bits = Some((rb, m.cls == JD_CL_INT64));
            }
            row.bits = bits;

            self.pad(out, level + 1);
            out.push_str("\"_ArrayData_\":");
            self.matdata(out, &row, level + 2)?;
            out.push_str(&self.nl);
        }

        self.pad(out, level);
        out.push('}');
        Ok(())
    }

    /// The gateway's `matdata`: matdata2json of a 2-D matrix.
    fn matdata(&mut self, out: &mut String, m: &Num, level: i32) -> Result<(), Unsupported> {
        let n = m.numel();
        let onerow = m.rows == 1;
        let level = if onerow { level - 1 } else { level };

        if n == 0 {
            out.push_str(if self.emptynull { "null" } else { "[]" });
            return Ok(());
        }

        let f = if m.isint {
            &self.intfmt
        } else {
            &self.floatfmt
        };
        let bare = n == 1 && !self.singletarray && level > 0;
        let mut t = String::with_capacity(n * 8 + m.rows * 8);
        let mut hasinf = false;
        let mut hasnan = false;

        for r in 0..m.rows {
            if m.rows > 1 && self.arrayindent {
                self.pad(&mut t, level);
            }

            if !bare {
                t.push('[');
            }

            for c in 0..m.cols {
                let x = m.at(r + c * m.rows);
                hasinf = hasinf || x.is_infinite();
                hasnan = hasnan || x.is_nan();

                if let Some(ex) = m.exact(r + c * m.rows) {
                    t.push_str(&ex);
                } else {
                    f.put(&mut t, x)?;
                }

                if c + 1 < m.cols {
                    t.push(',');
                }
            }

            if !bare {
                t.push(']');
            }

            if r + 1 < m.rows {
                t.push(',');
                t.push_str(&self.nl);
            }
        }

        if m.islogical && (n == 1 || self.parselogical) {
            let mut b = String::with_capacity(t.len() * 4);
            for c in t.chars() {
                if c == '1' {
                    b.push_str("true");
                } else if c == '0' {
                    b.push_str("false");
                } else {
                    b.push(c);
                }
            }
            t = b;
        }

        if !onerow {
            out.push('[');
            out.push_str(&self.nl);
        }

        if hasinf || hasnan {
            t = self.specials(&t, hasinf, hasnan);
        }

        out.push_str(&t);

        if !onerow {
            out.push_str(&self.nl);
            self.pad(out, level - 1);
            out.push(']');
        }

        Ok(())
    }
}

/// Column-major bytes to row-major over `dims` with `es`-byte elements (the
/// gateway's nd::colmajor_to_rowmajor).
fn colmajor_to_rowmajor_bytes(src: &[u8], dims: &[usize], es: usize) -> Vec<u8> {
    let n = dims.len();
    let total: usize = dims.iter().copied().product();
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
        let from = cm * es;
        let to = (from + es).min(src.len());
        out[rm * es..rm * es + es].copy_from_slice(&src[from..to]);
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

/// f64 values as little-endian bytes.
fn f64_bytes(v: &[f64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 8);
    for &x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// Base64 (the standard alphabet, with padding), as codec::base64_encode writes it.
fn base64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= data.len() {
        let n = (u32::from(data[i]) << 16) | (u32::from(data[i + 1]) << 8) | u32::from(data[i + 2]);
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(T[(n >> 6) as usize & 63] as char);
        out.push(T[n as usize & 63] as char);
        i += 3;
    }
    let rem = data.len() - i;
    if rem == 1 {
        let n = u32::from(data[i]) << 16;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push_str("==");
    } else if rem == 2 {
        let n = (u32::from(data[i]) << 16) | (u32::from(data[i + 1]) << 8);
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(T[(n >> 6) as usize & 63] as char);
        out.push('=');
    }
    out
}

/// The JSON text of `obj` under the root `root`: the gateway's save_json, minus
/// the file writing (the shim does FileName) and the JSONP wrapping (the caller).
pub fn save_json(
    obj: &Sval,
    root: Option<&str>,
    forceroot: bool,
    opt: &JSo,
) -> Result<String, Unsupported> {
    // the plain check (save_json's): a sparse value at the root is plain too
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

    let mut sv = JsonSaver::new(opt)?;
    let out = sv.run(root.unwrap_or(""), obj, forceroot)?;
    let jsonp = cstr(opt.jsonp);
    Ok(match jsonp {
        Some(j) if !j.is_empty() => format!("{j}({});{}", out, sv.nl),
        _ => out,
    })
}
