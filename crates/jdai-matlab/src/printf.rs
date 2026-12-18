// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! One printf number conversion as C's `snprintf` writes it, for the savers'
//! FloatFormat (the C++ gateway hands the user's format to `snprintf`; the Rust
//! MEX cannot rely on a linkable `snprintf` everywhere, so it writes the same
//! text itself).

use jdai::ryu::printf_g;

/// `fmt` with its one `f`/`F`/`e`/`E`/`g`/`G` conversion filled with the finite
/// `v`: the flags `-+ #0`, a field width and a precision as C reads them; the
/// text around it copied, `%%` written as `%`. A conversion C would not accept is
/// copied as text (the callers check the format first).
pub(crate) fn sprintf1(fmt: &str, v: f64) -> String {
    let b = fmt.as_bytes();
    let mut out = String::with_capacity(fmt.len() + 24);
    let mut lit = 0;
    let mut k = 0;

    while k < b.len() {
        if b[k] != b'%' {
            k += 1;
            continue;
        }

        out.push_str(&fmt[lit..k]);

        if k + 1 < b.len() && b[k + 1] == b'%' {
            out.push('%');
            k += 2;
            lit = k;
            continue;
        }

        let mut s = Spec::default();
        let mut j = k + 1;

        while j < b.len() {
            match b[j] {
                b'-' => s.left = true,
                b'+' => s.plus = true,
                b' ' => s.space = true,
                b'#' => s.alt = true,
                b'0' => s.zero = true,
                _ => break,
            }
            j += 1;
        }

        while j < b.len() && b[j].is_ascii_digit() {
            s.width = s
                .width
                .saturating_mul(10)
                .saturating_add((b[j] - b'0') as usize);
            j += 1;
        }

        if j < b.len() && b[j] == b'.' {
            // a '.' without digits is a precision of 0
            let mut p = 0usize;
            j += 1;

            while j < b.len() && b[j].is_ascii_digit() {
                p = p.saturating_mul(10).saturating_add((b[j] - b'0') as usize);
                j += 1;
            }

            s.prec = Some(p);
        }

        if j >= b.len() || !b"fFeEgG".contains(&b[j]) {
            // not a conversion this writes: the rest as text
            out.push_str(&fmt[k..]);
            return out;
        }

        s.conv = b[j] as char;
        out.push_str(&s.put(v));
        k = j + 1;
        lit = k;
    }

    out.push_str(&fmt[lit..]);
    out
}

#[derive(Default)]
struct Spec {
    left: bool,
    plus: bool,
    space: bool,
    alt: bool,
    zero: bool,
    width: usize,
    prec: Option<usize>,
    conv: char,
}

impl Spec {
    fn put(&self, v: f64) -> String {
        let p = self.prec.unwrap_or(6);
        let upper = self.conv.is_ascii_uppercase();
        let a = v.abs();
        let body = match self.conv {
            'f' | 'F' => {
                let mut t = format!("{:.*}", p, a);
                if self.alt && p == 0 {
                    t.push('.');
                }
                t
            }
            'e' | 'E' => {
                let t = sci(a, p, upper);
                if self.alt && p == 0 {
                    // d.e+XX: the point after the one digit
                    format!("{}.{}", &t[..1], &t[1..])
                } else {
                    t
                }
            }
            _ => {
                let t = if self.alt {
                    g_alt(a, p.max(1))
                } else {
                    printf_g(a, p.max(1))
                };
                if upper {
                    t.to_uppercase()
                } else {
                    t
                }
            }
        };

        let sign = if v.is_sign_negative() {
            "-"
        } else if self.plus {
            "+"
        } else if self.space {
            " "
        } else {
            ""
        };

        let n = sign.len() + body.len();
        if n >= self.width {
            return format!("{sign}{body}");
        }

        let pad = self.width - n;
        if self.left {
            format!("{sign}{body}{}", " ".repeat(pad))
        } else if self.zero {
            format!("{sign}{}{body}", "0".repeat(pad))
        } else {
            format!("{}{sign}{body}", " ".repeat(pad))
        }
    }
}

/// `%#g` of a non-negative `a`: `%g`'s choice of form, its trailing zeros kept
/// and its point always written.
fn g_alt(a: f64, p: usize) -> String {
    let x: i32 = if a == 0.0 {
        0
    } else {
        let t = format!("{:.*e}", p - 1, a);
        t.split_once('e')
            .and_then(|(_, e)| e.parse().ok())
            .unwrap_or(0)
    };

    if x < -4 || x >= p as i32 {
        let t = sci(a, p - 1, false);
        if p == 1 {
            format!("{}.{}", &t[..1], &t[1..])
        } else {
            t
        }
    } else {
        let t = format!("{:.*}", (p as i32 - 1 - x) as usize, a);
        if t.contains('.') {
            t
        } else {
            t + "."
        }
    }
}

/// C's `%e`: d.ddde+XX with at least two exponent digits.
pub(crate) fn sci(v: f64, prec: usize, upper: bool) -> String {
    let s = format!("{:.*e}", prec, v);
    match s.split_once(['e', 'E']) {
        Some((m, e)) => {
            let (sign, digits) = match e.strip_prefix('-') {
                Some(d) => ("-", d.parse::<i32>().unwrap_or(0)),
                None => ("+", e.trim_start_matches('+').parse::<i32>().unwrap_or(0)),
            };
            let es = format!("e{sign}{digits:02}");
            let es = if upper { es.to_uppercase() } else { es };
            format!("{m}{es}")
        }
        None => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_c_writes_them() {
        let cases: &[(&str, f64, &str)] = &[
            ("%.3f", 1.5432, "1.543"),
            ("%+.4f", 1.0, "+1.0000"),
            ("% .3f", 2.5, " 2.500"),
            ("%-12.3f", 1.0, "1.000       "),
            ("%012.4f", -1.0, "-000001.0000"),
            ("%10.2e", 12345.0, "  1.23e+04"),
            ("%E", 0.000123, "1.230000E-04"),
            ("%g", 100000.0, "100000"),
            ("%g", 1e6, "1e+06"),
            ("%G", 1e-5, "1E-05"),
            ("%#g", 1.0, "1.00000"),
            ("%#.1g", 3.0, "3."),
            ("%#.0f", 3.0, "3."),
            ("%#.0e", 3.0, "3.e+00"),
            ("%.f", 2.6, "3"),
            ("x%gy", 1.5432, "x1.5432y"),
            ("%.3f%%", 1.5432, "1.543%"),
            ("%5.1f|", -0.0, " -0.0|"),
            ("%.2e", 1e-300, "1.00e-300"),
            ("%#g", 0.0, "0.00000"),
            ("%#.3g", 123456.0, "1.23e+05"),
            ("%#g", 0.0001, "0.000100000"),
            ("%q", 1.0, "%q"),
        ];
        for &(f, v, want) in cases {
            assert_eq!(sprintf1(f, v), want, "{f} {v}");
        }
    }
}
