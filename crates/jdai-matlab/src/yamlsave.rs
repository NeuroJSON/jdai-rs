// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The saveyaml direction: the mxArray tree the shim described (the `jd_sval` tree)
//! as saveyaml.m's writer gives it — the port of jdi's `YamlSaver` (saveyaml.m's
//! obj2yaml, cell2yaml, struct2yaml, mat2yaml, str2yaml and their helpers, line by
//! line, with their layout and quoting). The tree is read during the call only.

use crate::save::{
    cstr, Sval, Unsupported, JDV_CELL, JDV_CHAR, JDV_NUMERIC, JDV_SPARSE, JDV_STRUCT,
};
use jdai::ryu::printf_g;

/// The options of a saveyaml (the `jd_ysopt` of jdai_node.h): the gateway's
/// YamlSaver reads them off the opt struct. The strings are null when the option
/// is absent.
#[repr(C)]
pub struct YSo {
    pub indent: i32,             /* Indent (default 2) */
    pub float_format: *const i8, /* FloatFormat (default "%.10g") */
    pub int_format: *const i8,   /* IntFormat (default "%.0f") */
    pub parselogical: i32,       /* ParseLogical (default 1) */
    pub unpackhex: i32,          /* UnpackHex (default 1) */
    pub emptyasnull: i32,        /* EmptyArrayAsNull (default 0) */
    pub multidocument: i32,      /* MultiDocument (default 0) */
}

/// A printf format of exactly one f/e/g conversion (and no other '%'), as the
/// gateway's `printf_number` reads it: `%%` skipped, a run of `-+ #0123456789.`
/// before the conversion.
fn printf_number(f: &str) -> bool {
    let b = f.as_bytes();
    let mut conv = 0;
    let mut k = 0;

    while k < b.len() {
        if b[k] != b'%' {
            k += 1;
            continue;
        }
        if k + 1 < b.len() && b[k + 1] == b'%' {
            k += 2;
            continue;
        }
        let mut j = k + 1;
        while j < b.len() && b"-+ #0123456789.".contains(&b[j]) {
            j += 1;
        }
        if j >= b.len() || !b"feEgG".contains(&b[j]) {
            return false;
        }
        conv += 1;
        k = j;
    }

    conv == 1
}

/// The writer: saveyaml.m's writer over the tree the shim described.
pub struct YamlSaver {
    indent: i32,
    floatfmt: String,
    intfmt: String,
    parselogical: bool,
    unpackhex: bool,
    emptyasnull: bool,
    #[allow(dead_code)]
    multidocument: bool,
}

impl YamlSaver {
    /// The gateway's YamlSaver constructor: the options it refuses raise
    /// jdai:unsupported, and jsonlab's .m code takes the input over.
    pub fn new(o: &YSo) -> Result<YamlSaver, Unsupported> {
        let indent = o.indent;
        let floatfmt = cstr(o.float_format).unwrap_or_else(|| "%.10g".to_string());
        let intfmt = cstr(o.int_format).unwrap_or_else(|| "%.0f".to_string());

        if !(0..=64).contains(&indent) || !printf_number(&floatfmt) || !printf_number(&intfmt) {
            return Err(Unsupported(
                "these Indent, FloatFormat or IntFormat values".into(),
            ));
        }

        Ok(YamlSaver {
            indent,
            floatfmt,
            intfmt,
            parselogical: o.parselogical != 0,
            unpackhex: o.unpackhex != 0,
            emptyasnull: o.emptyasnull != 0,
            multidocument: o.multidocument != 0,
        })
    }

    /// The value `v` as saveyaml.m writes it under the name `name` (the gateway's
    /// `obj2yaml`): a cell, a struct, a number, a logical or a char; anything else
    /// is left to the .m code. `dname` is the field's decodevarname when the name
    /// came from a struct field the shim decoded (None elsewhere).
    pub fn obj2yaml(
        &mut self,
        name: &str,
        dname: Option<&str>,
        v: &Sval,
        level: i32,
    ) -> Result<String, Unsupported> {
        match v.kind {
            JDV_CELL => self.cell2yaml(name, dname, v, level),
            JDV_STRUCT => self.struct2yaml(name, dname, v, level),
            JDV_NUMERIC => self.mat2yaml(name, dname, v, level),
            JDV_CHAR => self.str2yaml(name, dname, v, level),
            // a sparse array is numeric to MATLAB (mxIsNumeric), so the gateway's
            // obj2yaml sends it to mat2yaml, which refuses it there
            JDV_SPARSE => Err(Unsupported(
                "complex or sparse arrays left unencoded".into(),
            )),
            _ => Err(Unsupported("values of this class".into())),
        }
    }

    // ---- the helpers (the gateway's private methods) ----

    fn spaces(&self, n: i32) -> String {
        " ".repeat(n.max(0) as usize)
    }

    /// decodevarname of a field name when it holds "0x" and UnpackHex is on (the
    /// gateway's `decode`; the shim decoded it into the field's `dname`).
    fn decode(&self, name: &str, dname: Option<&str>) -> String {
        if !self.unpackhex || !name.contains("0x") {
            return name.to_string();
        }

        dname.unwrap_or(name).to_string()
    }

    fn join(lines: &[String]) -> String {
        lines.join("\n")
    }

    /// strtrim: leading and trailing white space (and nulls) removed.
    fn strtrim(s: &str) -> String {
        let t = s.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\0');
        t.to_string()
    }

    /// The element size of a class, or None for a class `element` does not read.
    fn elem_es(cls: i32) -> Option<(usize, bool)> {
        // (bytes per element, signed)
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
            10 => Some((1, false)), // logical (a byte: 0 or 1)
            _ => None,
        }
    }

    /// Whether a class is an integer class (the gateway's `is_integer_class`).
    fn is_integer_class(cls: i32) -> bool {
        (2..=9).contains(&cls)
    }

    /// element: one element's value as a double (the gateway's `element`).
    fn element(&self, v: &Sval, k: usize) -> Result<f64, Unsupported> {
        let (es, signed) =
            Self::elem_es(v.cls).ok_or_else(|| Unsupported("values of this class".into()))?;
        let at = k * es;

        if v.cls == 10 {
            // logical: the shim passes the bytes (0 or 1)
            let b = Self::byte_at(v.data, at);
            return Ok(if b != 0 { 1.0 } else { 0.0 });
        }
        if v.cls == 0 {
            return Ok(Self::f64_at(v.data, at));
        }
        if v.cls == 1 {
            return Ok(Self::f32_at(v.data, at) as f64);
        }
        if v.cls == 8 {
            return Ok(Self::i64_at(v.data, at) as f64);
        }
        if v.cls == 9 {
            return Ok(Self::u64_at(v.data, at) as f64);
        }

        // the integer widths below 64: a few bytes, little-endian, sign-extended
        // when the class is signed
        let mut u = 0u64;
        for j in (0..es).rev() {
            u = (u << 8) | Self::byte_at(v.data, at + j) as u64;
        }
        if signed {
            let bits = es as u32 * 8;
            let shift = 64 - bits;
            return Ok((((u as i64) << shift) >> shift) as f64);
        }
        Ok(u as f64)
    }

    /// sprintf(fmt, v) as MATLAB prints it (NaN, Inf and -Inf for the non-finite;
    /// the gateway's `number`).
    fn number(&self, fmt: &str, v: f64) -> String {
        if v.is_nan() {
            return "NaN".to_string();
        }
        if v.is_infinite() {
            return if v > 0.0 { "Inf" } else { "-Inf" }.to_string();
        }

        // the format's conversion and precision (printf_number saw exactly one)
        let b = fmt.as_bytes();
        let mut at = usize::MAX;
        for k in 0..b.len() {
            if b[k] == b'%' && (k + 1 >= b.len() || b[k + 1] != b'%') {
                at = k;
                break;
            }
        }
        let at = at.min(b.len().saturating_sub(1));
        let mut e = at + 1;
        while e < b.len() && b"-+ #0123456789.".contains(&b[e]) {
            e += 1;
        }
        let conv = b[e.min(b.len() - 1)] as char;
        let prec = {
            let mut p: Option<usize> = None;
            let mut j = at + 1;
            while j < e {
                if b[j] == b'.' {
                    let mut d = 0usize;
                    let mut any = false;
                    let mut m = j + 1;
                    while m < e && b[m].is_ascii_digit() {
                        d = d * 10 + (b[m] - b'0') as usize;
                        any = true;
                        m += 1;
                    }
                    if any {
                        p = Some(d);
                    }
                    break;
                }
                j += 1;
            }
            p
        };

        match conv {
            'f' | 'F' => format!("{:.*}", prec.unwrap_or(6), v),
            'e' | 'E' => sci(v, prec.unwrap_or(6), conv == 'E'),
            _ => {
                // %g / %G: C treats a precision of 0 as 1
                printf_g(v, prec.unwrap_or(6).max(1))
            }
        }
    }

    /// The scalar branch of mat2yaml (the gateway's `scalar`).
    fn scalar(&self, v: &Sval) -> Result<String, Unsupported> {
        let logical = v.cls == 10;
        if logical && self.parselogical {
            return Ok(if Self::byte_at(v.data, 0) != 0 {
                "true"
            } else {
                "false"
            }
            .to_string());
        }

        let val = self.element(v, 0)?;

        if val.is_infinite() {
            return Ok(if val > 0.0 { ".inf" } else { "-.inf" }.to_string());
        }
        if val.is_nan() {
            return Ok(".nan".to_string());
        }

        let fmt = if Self::is_integer_class(v.cls) {
            &self.intfmt
        } else {
            &self.floatfmt
        };
        Ok(self.number(fmt, val))
    }

    /// One row of a matrix as `[a, b, c]` (the gateway's `row_text`), the elements
    /// read column-major.
    fn row_text(
        &self,
        v: &Sval,
        i: usize,
        rows: usize,
        cols: usize,
    ) -> Result<String, Unsupported> {
        let fmt = if Self::is_integer_class(v.cls) {
            &self.intfmt
        } else {
            &self.floatfmt
        };
        let mut r = String::from("[");
        for j in 0..cols {
            if j > 0 {
                r += ", ";
            }
            r += &self.number(fmt, self.element(v, i + j * rows)?);
        }
        r += "]";
        Ok(r)
    }

    /// formatFlowArray: `[a, b, c]`, or `[[..], [..]]` for a matrix (the gateway's
    /// `flow_array`).
    fn flow_array(&self, v: &Sval) -> Result<String, Unsupported> {
        let d = self.dims2(v)?;
        let m = d[0] as usize;
        let n = d[1] as usize;

        if m == 1 || n == 1 {
            let fmt = if Self::is_integer_class(v.cls) {
                &self.intfmt
            } else {
                &self.floatfmt
            };
            let mut r = String::from("[");
            for k in 0..m * n {
                if k > 0 {
                    r += ", ";
                }
                r += &self.number(fmt, self.element(v, k)?);
            }
            r += "]";
            return Ok(r);
        }

        let mut r = String::from("[");
        for i in 0..m {
            if i > 0 {
                r += ", ";
            }
            r += &self.row_text(v, i, m, n)?;
        }
        r += "]";
        Ok(r)
    }

    /// A 2-D array's dimensions, refusing the N-D (the gateway's ndims2 checks).
    fn dims2(&self, v: &Sval) -> Result<[i64; 2], Unsupported> {
        let nd = v.ndims;
        if nd != 2 {
            return Err(Unsupported("N-D arrays".into()));
        }
        // SAFETY: dims comes from the tree the shim described, and nd is 2
        let d = unsafe { std::slice::from_raw_parts(v.dims, 2) };
        Ok([d[0], d[1]])
    }

    fn byte_at(p: *const u8, at: usize) -> u8 {
        if p.is_null() {
            return 0;
        }
        // SAFETY: the data comes from the tree the shim described
        unsafe { *p.add(at) }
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

    // ---- the classifiers (MATLAB's, over the tree) ----

    fn is_empty(&self, v: &Sval) -> bool {
        v.numel == 0
    }

    fn is_complex(&self, v: &Sval) -> bool {
        v.complex != 0
    }

    fn is_sparse(&self, v: &Sval) -> bool {
        v.kind == JDV_SPARSE
    }

    // ---- the writers ----

    /// formatString (a struct array's field): the gateway's `format_string`.
    fn format_string(&self, v: &Sval) -> Result<String, Unsupported> {
        let nd = v.ndims;
        let m = self.dim(v, 0);
        if m > 1 || nd != 2 {
            return Err(Unsupported("char matrices in struct arrays".into()));
        }

        let s = Self::strtrim(&self.chars(v));

        if s.is_empty() {
            return Ok("\"\"".to_string());
        }
        if s.contains('\n') || s.contains('\r') {
            return Ok(format!("\"{}\"", escape(&s)));
        }

        let b = s.as_bytes();
        let mut q = b"[{>|!&*'\"".contains(&b[0]);
        q |= s.len() == 1 && (b[0] == b'-' || b[0] == b'?'); // a lone indicator
        q |= b[0] == b'@' || b[0] == b'`' || b[0] == b'%'; // reserved indicators
        q |= s.contains([' ', ':', '#', '[', ']', '{', '}', ',', '"', '\'']);
        q |= word(&s) || lookslikenumber(&s);

        Ok(if q { format!("\"{}\"", escape(&s)) } else { s })
    }

    /// A char value's text: the shim passed it as UTF-8 (the gateway's `chars`,
    /// which is utf8_of of the mxArray's chars).
    fn chars(&self, v: &Sval) -> String {
        // nbytes, not numel: a MATLAB char of 1 element is up to 4 UTF-8 bytes
        let n = v.nbytes.max(0) as usize;
        let data = v.data;
        if data.is_null() || n == 0 {
            return String::new();
        }
        // SAFETY: the shim converted the chars to n UTF-8 bytes at data
        String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(data, n) }).into_owned()
    }

    /// The dimension `k` of a value (0 when it has none).
    fn dim(&self, v: &Sval, k: usize) -> i64 {
        let nd = v.ndims;
        if k >= nd as usize || v.dims.is_null() {
            return 0;
        }
        // SAFETY: dims comes from the tree the shim described, and k is within nd
        unsafe { *v.dims.add(k) }
    }

    /// formatFieldValue: the text and whether it goes on its own lines (the
    /// gateway's `field_value`).
    fn field_value(&mut self, v: &Sval, level: i32) -> Result<(String, bool), Unsupported> {
        if self.is_empty(v) {
            let k = v.kind;
            let s = if k == JDV_CELL {
                "[]"
            } else if k == JDV_STRUCT {
                "{}"
            } else if k == JDV_CHAR {
                "\"\""
            } else {
                "null"
            };
            return Ok((s.to_string(), false));
        }

        let k = v.kind;
        if k == JDV_STRUCT || k == JDV_CELL {
            let s = self.obj2yaml("", None, v, level)?;
            return Ok((s, true));
        }

        if k == JDV_NUMERIC {
            if self.is_complex(v) || self.is_sparse(v) {
                return Err(Unsupported(
                    "complex or sparse arrays left unencoded".into(),
                ));
            }
            let n = v.numel;
            let s = if n == 1 {
                self.scalar(v)?
            } else {
                self.flow_array(v)?
            };
            return Ok((s, false));
        }

        if k == JDV_CHAR {
            return Ok((self.format_string(v)?, false));
        }

        Ok(("null".to_string(), false))
    }

    /// The cell's text (the gateway's `cell2yaml`).
    fn cell2yaml(
        &mut self,
        name: &str,
        dname: Option<&str>,
        item: &Sval,
        level: i32,
    ) -> Result<String, Unsupported> {
        let len = item.count.max(0) as usize;
        let ind = self.spaces(level * self.indent);

        if len == 0 {
            return Ok(if name.is_empty() {
                format!("{}[]", ind)
            } else {
                format!("{}{}: []", ind, self.decode(name, dname))
            });
        }

        let listlevel = level + i32::from(!name.is_empty());
        let listindent = self.spaces(listlevel * self.indent);
        let mut lines: Vec<String> = Vec::new();

        if !name.is_empty() {
            lines.push(format!("{}{}:", ind, self.decode(name, dname)));
        }

        for i in 0..len {
            // SAFETY: the children come from the tree the shim described
            let child = unsafe { &*(*item.items.add(i)) };
            let lineitem = self.obj2yaml("", None, child, listlevel)?;
            // regexp(lineitem, '\r?\n', 'split')
            let itemlines = split_lines(&lineitem);

            let first = Self::strtrim(&itemlines[0]);
            lines.push(if first.is_empty() {
                format!("{}-", listindent)
            } else {
                format!("{}- {}", listindent, first)
            });

            for orig in itemlines.iter().skip(1) {
                if !orig.is_empty() {
                    let stripped = Self::strtrim(orig);
                    if !stripped.is_empty() {
                        lines.push(format!(
                            "{}{}",
                            " ".repeat(orig.len() - stripped.len() + 2),
                            stripped
                        ));
                    }
                }
            }
        }

        Ok(Self::join(&lines))
    }

    /// The struct's text (the gateway's `struct2yaml`).
    fn struct2yaml(
        &mut self,
        name: &str,
        dname: Option<&str>,
        item: &Sval,
        level: i32,
    ) -> Result<String, Unsupported> {
        let len = item.count.max(0) as usize;
        let ind = self.spaces(level * self.indent);

        if len == 0 {
            return Ok(if name.is_empty() {
                format!("{}{{}}", ind)
            } else {
                format!("{}{}: {{}}", ind, self.decode(name, dname))
            });
        }

        let nf = item.nfields.max(0) as usize;

        if len > 1 {
            let mut lines: Vec<String> = Vec::new();
            let mut listindent = level * self.indent;

            if !name.is_empty() {
                lines.push(format!("{}{}:", ind, self.decode(name, dname)));
                listindent = (level + 1) * self.indent;
            }

            let listpad = self.spaces(listindent);
            let fieldpad = self.spaces(listindent + 2); // under the first key, after "- "
            let base = if self.indent != 0 {
                listindent / self.indent
            } else {
                0
            };

            for i in 0..len {
                if nf == 0 {
                    lines.push(format!("{}- {{}}", listpad)); // a fieldless struct: {}
                    continue;
                }

                for e in 0..nf {
                    // SAFETY: the fields and elements come from the tree
                    let fname = cstr(unsafe { (*item.fields.add(e)).name });
                    let fname = fname.unwrap_or_default();
                    // element e (column-major) field f is elems[f * count + e];
                    // a struct array's fields are all set, so the pointer is one
                    // SAFETY: elems comes from the tree the shim described
                    let fv = unsafe { &*(*item.elems.add(e * len + i)) };
                    let (v, complex) = self.field_value(fv, base + if e == 0 { 1 } else { 2 })?;
                    // the gateway writes a struct array's field names as they are
                    // (no decodevarname; only the one-element path decodes)
                    let head = if e == 0 {
                        format!("{}- {}", listpad, fname)
                    } else {
                        format!("{}{}", fieldpad, fname)
                    };

                    if complex {
                        lines.push(format!("{}:", head));
                        lines.push(v);
                    } else {
                        lines.push(format!("{}: {}", head, v));
                    }
                }
            }

            return Ok(Self::join(&lines));
        }

        let mut lines: Vec<String> = Vec::new();

        if !name.is_empty() {
            lines.push(format!("{}{}:", ind, self.decode(name, dname)));
        }

        for e in 0..nf {
            // SAFETY: the fields and elements come from the tree
            let fname = cstr(unsafe { (*item.fields.add(e)).name });
            let dname = cstr(unsafe { (*item.fields.add(e)).dname });
            let fname = fname.unwrap_or_default();
            // SAFETY: elems comes from the tree the shim described
            let fvp = unsafe { *item.elems.add(e) };
            if fvp.is_null() {
                return Err(Unsupported("unset struct fields".into()));
            }
            // SAFETY: the null check above passed
            let fv = unsafe { &*fvp };
            lines.push(self.obj2yaml(
                &fname,
                dname.as_deref(),
                fv,
                level + i32::from(!name.is_empty()),
            )?);
        }

        Ok(Self::join(&lines))
    }

    /// The char array's text (the gateway's `str2yaml`).
    fn str2yaml(
        &mut self,
        name: &str,
        dname: Option<&str>,
        item: &Sval,
        level: i32,
    ) -> Result<String, Unsupported> {
        let nd = item.ndims;
        if nd != 2 {
            return Err(Unsupported("N-D char arrays".into()));
        }

        let ind = self.spaces(level * self.indent);
        let rows = self.dim(item, 0);

        if rows > 1 {
            // a char matrix: one line per row (the shim gave a row child per row)
            let ind2 = format!("{}{}", ind, self.spaces(self.indent));
            let mut lines: Vec<String> = Vec::new();
            lines.push(if name.is_empty() {
                format!("{}|", ind)
            } else {
                format!("{}{}: |", ind, self.decode(name, dname))
            });

            for i in 0..item.count.max(0) as usize {
                // SAFETY: the children come from the tree the shim described
                let row = unsafe { &*(*item.items.add(i)) };
                lines.push(format!("{}{}", ind2, Self::strtrim(&self.chars(row))));
            }

            return Ok(Self::join(&lines));
        }

        let mut s = Self::strtrim(&self.chars(item));

        if s.is_empty() {
            return Ok(if name.is_empty() {
                format!("{}\"\"", ind)
            } else {
                format!("{}{}: \"\"", ind, self.decode(name, dname))
            });
        }

        let b = s.as_bytes();
        let mut q = b"[{>|!&*".contains(&b[0]);
        q |= s.len() == 1 && (b[0] == b'-' || b[0] == b'?'); // a lone indicator
        q |= b[0] == b'`'; // reserved (@ and %: below)
        q |= s.contains(' ');
        q |= s.contains([
            ':', '#', '[', ']', '{', '}', ',', '&', '*', '!', '>', '\'', '"', '%', '@', '\n', '\r',
            '\t',
        ]);
        q |= word(&s) || lookslikenumber(&s);

        if q {
            s = format!("\"{}\"", escape(&s));
        }

        Ok(if name.is_empty() {
            format!("{}{}", ind, s)
        } else {
            format!("{}{}: {}", ind, self.decode(name, dname), s)
        })
    }

    /// The numeric or logical array's text (the gateway's `mat2yaml`).
    fn mat2yaml(
        &mut self,
        name: &str,
        dname: Option<&str>,
        item: &Sval,
        level: i32,
    ) -> Result<String, Unsupported> {
        if self.is_complex(item) || self.is_sparse(item) {
            return Err(Unsupported(
                "complex or sparse arrays left unencoded".into(),
            ));
        }

        let ind = self.spaces(level * self.indent);
        let label = if name.is_empty() {
            ind.clone()
        } else {
            format!("{}{}: ", ind, self.decode(name, dname))
        };

        if self.is_empty(item) {
            return Ok(format!(
                "{}{}",
                label,
                if self.emptyasnull { "null" } else { "[]" }
            ));
        }

        let n = item.numel;
        if n == 1 {
            return Ok(format!("{}{}", label, self.scalar(item)?));
        }

        let d = self.dims2(item)?;
        let m = d[0];
        let nn = d[1];

        if m == 1 {
            return Ok(format!(
                "{}{}",
                label,
                self.row_text(item, 0, 1, nn as usize)?
            ));
        }

        let head = format!("{}{}:", ind, self.decode(name, dname));
        let pad = self.spaces((level + i32::from(!name.is_empty())) * self.indent);
        let mut lines: Vec<String> = Vec::new();

        if !name.is_empty() {
            lines.push(head);
        }

        for i in 0..m as usize {
            lines.push(format!(
                "{}- {}",
                pad,
                self.row_text(item, i, m as usize, nn as usize)?
            ));
        }

        Ok(Self::join(&lines))
    }
}

/// regexp(lineitem, '\r?\n', 'split'): the lines, the \r\n taken as one break.
fn split_lines(s: &str) -> Vec<String> {
    let b = s.as_bytes();
    let mut out: Vec<String> = Vec::new();
    let mut a = 0usize;
    let mut k = 0usize;

    while k <= b.len() {
        if k == b.len() || b[k] == b'\n' {
            let mut e = k;
            if e > a && b[e - 1] == b'\r' && k < b.len() {
                e -= 1;
            }
            out.push(String::from_utf8_lossy(&b[a..e]).into_owned());
            a = k + 1;
        }
        k += 1;
    }

    out
}

/// The reserved words YAML reads as values (the gateway's `word`).
fn word(s: &str) -> bool {
    let l = s.to_ascii_lowercase();
    matches!(
        l.as_str(),
        "true" | "false" | "null" | "yes" | "no" | "on" | "off"
    )
}

/// Whether a string looks like a number (the gateway's `lookklikenumber`).
fn lookslikenumber(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }

    let b = s.as_bytes();
    let c = b[0] as char;
    if !(c.is_ascii_digit()
        || c == '+'
        || c == '-'
        || c == '.'
        || matches!(c, 'i' | 'I' | 'n' | 'N'))
    {
        return false;
    }

    let l = s.to_ascii_lowercase();
    if l.len() <= 4 && (l == ".inf" || l == ".nan" || l == "inf" || l == "nan") {
        return true;
    }
    if l.len() <= 5 && (l == "-.inf" || l == "+.inf" || l == "-inf" || l == "+inf") {
        return true;
    }

    // ^[+-]?((\d+\.?\d*|\d*\.\d+)([eE][+-]?\d+)?|0[xX][0-9a-fA-F]+)$
    let mut k = 0usize;
    if k < s.len() && (b[k] == b'+' || b[k] == b'-') {
        k += 1;
    }

    if s.len() > k + 2 && b[k] == b'0' && (b[k + 1] == b'x' || b[k + 1] == b'X') {
        let mut j = k + 2;
        while j < s.len() && (b[j] as char).is_ascii_hexdigit() {
            j += 1;
        }
        if j == s.len() {
            return true;
        }
    }

    let mut d1 = 0usize;
    let mut d2 = 0usize;

    while k < s.len() && b[k].is_ascii_digit() {
        k += 1;
        d1 += 1;
    }

    if k < s.len() && b[k] == b'.' {
        k += 1;
        while k < s.len() && b[k].is_ascii_digit() {
            k += 1;
            d2 += 1;
        }
    }

    if d1 + d2 == 0 {
        return false;
    }

    if k < s.len() && (b[k] == b'e' || b[k] == b'E') {
        k += 1;
        if k < s.len() && (b[k] == b'+' || b[k] == b'-') {
            k += 1;
        }
        let mut de = 0usize;
        while k < s.len() && b[k].is_ascii_digit() {
            k += 1;
            de += 1;
        }
        if de == 0 {
            return false;
        }
    }

    k == s.len()
}

/// The YAML escapes (the gateway's `escape`): a backslash, a quote or a control
/// character forces the quoting, and \\, \" and \n \r \t are the escapes.
fn escape(s: &str) -> String {
    let any = s.bytes().any(|c| c == b'\\' || c == b'"' || c < 32);

    if !any {
        return s.to_string();
    }

    let mut r = String::with_capacity(s.len());
    for &c in s.as_bytes() {
        match c {
            b'\\' => r += "\\\\",
            b'"' => r += "\\\"",
            b'\n' => r += "\\n",
            b'\r' => r += "\\r",
            b'\t' => r += "\\t",
            _ => r.push(c as char),
        }
    }
    r
}

/// C's `%e`: d.ddde+XX with at least two exponent digits (the gateway's number
/// goes through snprintf; jsonsave's sci does the same).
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

/// saveyaml: the YAML text of the value `obj` (the tree the shim described) under
/// the root `root` (null or empty for none), with the options `o`. The text comes
/// back as saveyaml.m's writer gives it; MultiDocument writes a cell's elements as
/// `---`-separated documents (the gateway's save_yaml).
pub fn save_yaml(obj: &Sval, root: Option<&str>, o: &YSo) -> Result<String, Unsupported> {
    let mut ys = YamlSaver::new(o)?;
    let root = root.unwrap_or("");

    let multi = o.multidocument != 0 && obj.kind == JDV_CELL;

    if multi {
        let n = obj.count.max(0) as usize;
        let mut yaml = String::from("---\n");

        for k in 0..n {
            if k > 0 {
                yaml += "\n---\n";
            }
            // SAFETY: the children come from the tree the shim described
            let child = unsafe { &*(*obj.items.add(k)) };
            yaml += &ys.obj2yaml("", None, child, 0)?;
        }

        return Ok(yaml);
    }

    ys.obj2yaml(root, None, obj, 0)
}
