// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The shortest text of a number that reads back as exactly the same number,
//! laid out the way jdai writes it.
//!
//! The digits come from the `ryu` crate, the same algorithm jdai's C++ uses
//! (`third_party/ryu`); what is here is jdai's own layout of them, which is
//! printf's `%.Pg` with P the larger of the digits needed and a minimum
//! precision: fixed notation while the decimal exponent stays from -4 to P - 1,
//! and `d.ddde+XX` outside that.

/// The shortest digits of a number, and the power of ten of the first one.
struct Shortest {
    neg: bool,
    /// The significant digits, without a point or a trailing zero.
    digits: Vec<u8>,
    /// The exponent of `digits[0]`: the value is `digits * 10^e10`.
    e10: i32,
}

/// Reads the text the `ryu` crate writes — `[-]D[.DDDD][(e|E)[+-]XX]` — into
/// its sign, its shortest digits and the decimal exponent of the first digit.
fn parse_ryu(s: &str) -> Shortest {
    let (mantissa, exp) = match s.find(['e', 'E']) {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => (s, ""),
    };

    let neg = mantissa.starts_with('-');
    let mantissa = if neg { &mantissa[1..] } else { mantissa };

    let (int, frac) = match mantissa.find('.') {
        Some(i) => (&mantissa[..i], &mantissa[i + 1..]),
        None => (mantissa, ""),
    };

    let mut digits: Vec<u8> = int
        .bytes()
        .chain(frac.bytes())
        .filter(|b| b.is_ascii_digit())
        .collect();

    // the first digit's place value: the exponent when one is written, else the
    // number of integer digits less one
    let mut e10 = if exp.is_empty() {
        int.len() as i32 - 1
    } else {
        let v: i32 = exp.trim_start_matches(['+', '-']).parse().unwrap_or(0);
        if exp.trim_start_matches('+').starts_with('-') {
            -v
        } else {
            v
        }
    };

    // the zeros of a leading "0." are not significant, and each one pushes the
    // first significant digit one place down
    let mut first = 0usize;
    while first < digits.len() && digits[first] == b'0' {
        first += 1;
        e10 -= 1;
    }

    // and the zeros the pretty printer wrote out to fill the integer part are
    // not significant either; they sit after the first digit, so dropping them
    // leaves its place value alone
    let mut end = digits.len();
    while end > first + 1 && digits[end - 1] == b'0' {
        end -= 1;
    }

    digits.drain(..first);
    digits.truncate(end);

    // zero has no significant digits left: it is written as one zero at the
    // units place, as Ryu's own output has it
    if digits.is_empty() {
        digits.push(b'0');
        e10 = 0;
    }

    Shortest { neg, digits, e10 }
}

/// Lays the shortest digits out as `%.Pg` would, P being at least `minprec`.
fn layout(s: Shortest, minprec: usize) -> String {
    let nd = s.digits.len();
    let p = if nd > minprec { nd } else { minprec };
    let e = s.e10;
    let mut out = String::with_capacity(nd + 8);

    if s.neg {
        out.push('-');
    }

    if e < -4 || e >= p as i32 {
        // scientific: one digit before the point
        out.push(s.digits[0] as char);

        if nd > 1 {
            out.push('.');
            for &d in &s.digits[1..] {
                out.push(d as char);
            }
        }

        out.push('e');
        out.push(if e < 0 { '-' } else { '+' });
        // at least two exponent digits, as C's sprintf("%02d") writes
        let a = if e < 0 { -e } else { e };
        if a < 10 {
            out.push('0');
        }
        out.push_str(&a.to_string());
    } else if e < 0 {
        // 0.000ddd
        out.push_str("0.");
        for _ in 0..(-e - 1) {
            out.push('0');
        }
        for &d in &s.digits {
            out.push(d as char);
        }
    } else {
        // ddd.ddd, with the zeros of a whole number written out
        for k in 0..=e {
            out.push(if (k as usize) < nd {
                s.digits[k as usize] as char
            } else {
                '0'
            });
        }

        if nd > e as usize + 1 {
            out.push('.');
            for &d in &s.digits[e as usize + 1..] {
                out.push(d as char);
            }
        }
    }

    out
}

/// The shortest digits of a double that read back as exactly the same number,
/// laid out as `%.15g` would be. This is jdai's `shortest`.
pub fn shortest_f64(d: f64) -> String {
    let mut buf = ryu::Buffer::new();
    layout(parse_ryu(buf.format(d)), 15)
}

/// The shortest digits of an `f32`, laid out as `%.6g` would be; this is jdai's
/// `shortest` for a single.
pub fn shortest_f32(f: f32) -> String {
    let mut buf = ryu::Buffer::new();
    layout(parse_ryu(buf.format(f)), 6)
}

/// A double as jdai writes a number: the digits of a whole number while it is
/// whole and exact and below 2^53, else the shortest round trip. The writer adds
/// the `.0` of `float_point` on top of this.
pub fn real_f64(d: f64) -> String {
    if d == d.floor() && d.abs() < 9007199254740992.0 && !(d == 0.0 && d.is_sign_negative()) {
        return (d as i64).to_string();
    }

    shortest_f64(d)
}

/// An `f32` as jdai writes a number, as [`real_f64`] is for a double.
pub fn real_f32(f: f32) -> String {
    let d = f64::from(f);
    if d == d.floor() && d.abs() < 9007199254740992.0 && !(d == 0.0 && d.is_sign_negative()) {
        return (d as i64).to_string();
    }

    shortest_f32(f)
}

/// C's `%.Ng`: N significant digits, fixed notation while the decimal exponent
/// of the first digit is from -4 to N - 1 and `d.ddde±XX` outside that, with the
/// trailing zeros of the mantissa stripped. jdai writes a double this way when
/// `float_digits` asks for a fixed number of digits.
pub fn printf_g(d: f64, precision: usize) -> String {
    let n = precision.max(1);

    if d == 0.0 {
        return if d.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }

    // Rust's exponential form is correctly rounded to N significant digits, and
    // its exponent is the one of the first digit
    let t = format!("{:.*e}", n - 1, d);
    let (mant, exp) = t.split_once('e').expect("Rust writes an exponent");
    let neg = mant.starts_with('-');
    let digits: Vec<u8> = mant.bytes().filter(|b| b.is_ascii_digit()).collect();
    let e10: i32 = exp.parse().expect("Rust writes an exponent");
    let nd = digits.len() as i32;

    let mut out = String::new();

    if neg {
        out.push('-');
    }

    if e10 < -4 || e10 >= n as i32 {
        out.push(char::from(digits[0]));

        let mut end = nd;

        while end > 1 && digits[(end - 1) as usize] == b'0' {
            end -= 1;
        }

        if end > 1 {
            out.push('.');

            for k in 1..end {
                out.push(char::from(digits[k as usize]));
            }
        }

        // C writes at least two exponent digits, and a sign
        let a = e10.unsigned_abs();
        out.push('e');
        out.push(if e10 < 0 { '-' } else { '+' });

        if a < 10 {
            out.push('0');
        }

        out.push_str(&a.to_string());
    } else if e10 < 0 {
        out.push_str("0.");

        for _ in 0..-e10 - 1 {
            out.push('0');
        }

        let mut end = nd;

        while end > 0 && digits[(end - 1) as usize] == b'0' {
            end -= 1;
        }

        for k in 0..end {
            out.push(char::from(digits[k as usize]));
        }
    } else {
        let e = e10 as usize;

        // nd == digits.len(), so a missing digit is exactly the zero padding
        for k in 0..=e {
            out.push(match digits.get(k) {
                Some(&d) => char::from(d),
                None => '0',
            });
        }

        if nd > e10 + 1 {
            let mut end = nd;

            while end > e10 + 1 && digits[(end - 1) as usize] == b'0' {
                end -= 1;
            }

            if end > e10 + 1 {
                out.push('.');

                for k in (e10 + 1)..end {
                    out.push(char::from(digits[k as usize]));
                }
            }
        }
    }

    out
}

// ---- buffer-based writers ------------------------------------------------
//
// The same digits as `shortest_f64`/`printf_g`, appended straight to the
// caller's buffer with only stack scratch, so writing a document of many
// numbers does not allocate a String (and re-parse it) per number. The C++
// writer does the same (`shortest` lays out into a `char*`).

/// A double's significant digits and the power of ten of its first one, in a
/// stack buffer: the same `Shortest` [`parse_ryu`] builds, without its `Vec`.
struct StackShortest {
    neg: bool,
    digits: [u8; 24],
    nd: usize,
    e10: i32,
}

/// The digits of a number's text (ryu's `[-]D[.DDDD][(e|E)[+-]XX]`, or Rust's
/// `[-]D[.DDDD]e[+-]XX`) into a stack buffer, with the place value of the first
/// significant digit. A double needs at most 17 of them.
fn parse_into(s: &str, digits: &mut [u8; 24]) -> StackShortest {
    // one pass over the bytes (str searches, trims and an integer parse per
    // number cost more than formatting it): the sign, the digits of the
    // mantissa, how many stand before the point, then the exponent
    let b = s.as_bytes();
    let neg = b.first() == Some(&b'-');
    let mut i = usize::from(neg);
    let mut nd = 0usize;
    let mut int_digits = 0i32;
    let mut point = false;

    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() {
            if nd < digits.len() {
                digits[nd] = c;
                nd += 1;
            }
            if !point {
                int_digits += 1;
            }
        } else if c == b'.' {
            point = true;
        } else if c == b'e' || c == b'E' {
            break;
        }
        i += 1;
    }

    let mut e10 = if i >= b.len() {
        int_digits - 1
    } else {
        // the exponent of the first digit, as written; for ryu's and Rust's
        // exponential form the mantissa has one digit before the point, so this
        // is that digit's place value (C++ `shortest`'s `atoi(q + 1)`)
        i += 1;
        let mut minus = false;
        while i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            minus = b[i] == b'-';
            i += 1;
        }
        let mut v = 0i32;
        while i < b.len() && b[i].is_ascii_digit() {
            v = v.saturating_mul(10).saturating_add((b[i] - b'0') as i32);
            i += 1;
        }
        if minus {
            -v
        } else {
            v
        }
    };

    // the zeros of a leading "0." are not significant, and each one pushes the
    // first significant digit one place down
    let mut first = 0usize;
    while first < nd && digits[first] == b'0' {
        first += 1;
        e10 -= 1;
    }

    // and the zeros the pretty printer wrote out to fill the integer part are
    // not significant either; they sit after the first digit
    let mut end = nd;
    while end > first + 1 && digits[end - 1] == b'0' {
        end -= 1;
    }

    let mut out = [0u8; 24];
    let n = end - first;
    out[..n].copy_from_slice(&digits[first..end]);
    let mut on = n;

    // zero has no significant digits left: one zero at the units place
    if on == 0 {
        out[0] = b'0';
        on = 1;
        e10 = 0;
    }

    StackShortest {
        neg,
        digits: out,
        nd: on,
        e10,
    }
}

/// Lays a [`StackShortest`] out as `%.Pg` would, P at least `minprec`, appended
/// to `out` — the same bytes [`layout`] returns as a `String`.
fn layout_into(s: &StackShortest, minprec: usize, out: &mut Vec<u8>) {
    let nd = s.nd;
    let p = if nd > minprec { nd } else { minprec };
    let e = s.e10;
    let digits = &s.digits[..nd];

    if s.neg {
        out.push(b'-');
    }

    if e < -4 || e >= p as i32 {
        // scientific: one digit before the point
        out.push(digits[0]);
        if nd > 1 {
            out.push(b'.');
            out.extend_from_slice(&digits[1..]);
        }
        out.push(b'e');
        out.push(if e < 0 { b'-' } else { b'+' });
        let a = if e < 0 { -e } else { e };
        if a < 10 {
            out.push(b'0');
        }
        let mut t = [0u8; 12];
        let mut n = a.unsigned_abs() as usize;
        let mut k = t.len();
        while n > 0 {
            k -= 1;
            t[k] = b'0' + (n % 10) as u8;
            n /= 10;
        }
        out.extend_from_slice(&t[k..]);
    } else if e < 0 {
        // 0.000ddd
        out.extend_from_slice(b"0.");
        for _ in 0..(-e - 1) {
            out.push(b'0');
        }
        out.extend_from_slice(digits);
    } else {
        // ddd.ddd, with the zeros of a whole number written out
        for k in 0..=e {
            out.push(if (k as usize) < nd {
                digits[k as usize]
            } else {
                b'0'
            });
        }
        if nd > e as usize + 1 {
            out.push(b'.');
            out.extend_from_slice(&digits[e as usize + 1..]);
        }
    }
}

/// Appends the digits of an integer (no allocation, no `to_string`).
pub fn write_i64(v: i64, out: &mut Vec<u8>) {
    let mut t = [0u8; 20];
    let mut k = t.len();
    let neg = v < 0;
    // unsigned magnitude: i64::MIN has no positive counterpart
    let mut m = v.unsigned_abs();
    if m == 0 {
        out.push(b'0');
        return;
    }
    while m > 0 {
        k -= 1;
        t[k] = b'0' + (m % 10) as u8;
        m /= 10;
    }
    if neg {
        out.push(b'-');
    }
    out.extend_from_slice(&t[k..]);
}

/// [`real_f64`] appended to `out`: a whole number's digits while it is whole and
/// exact and below 2^53, else the shortest round trip laid out as `%.15g`.
pub fn write_real_f64(d: f64, out: &mut Vec<u8>) {
    if d == d.floor() && d.abs() < 9007199254740992.0 && !(d == 0.0 && d.is_sign_negative()) {
        write_i64(d as i64, out);
        return;
    }

    let mut buf = ryu::Buffer::new();
    let s = buf.format(d);
    let mut digits = [0u8; 24];
    let sh = parse_into(s, &mut digits);
    layout_into(&sh, 15, out);
}

/// [`real_f32`] appended to `out`, as `%.6g`.
pub fn write_real_f32(f: f32, out: &mut Vec<u8>) {
    let d = f64::from(f);
    if d == d.floor() && d.abs() < 9007199254740992.0 && !(d == 0.0 && d.is_sign_negative()) {
        write_i64(d as i64, out);
        return;
    }

    let mut buf = ryu::Buffer::new();
    let s = buf.format(f);
    let mut digits = [0u8; 24];
    let sh = parse_into(s, &mut digits);
    layout_into(&sh, 6, out);
}

/// [`printf_g`] appended to `out`: N significant digits, fixed notation while
/// the decimal exponent of the first digit is from -4 to N - 1, else `d.ddde±XX`.
pub fn write_printf_g(d: f64, precision: usize, out: &mut Vec<u8>) {
    let n = precision.max(1);

    if d == 0.0 {
        out.extend_from_slice(if d.is_sign_negative() { b"-0" } else { b"0" });
        return;
    }

    // Rust's exponential form is correctly rounded to N significant digits, and
    // its exponent is the one of the first digit
    let t = format!("{:.*e}", n - 1, d);
    let mut digits = [0u8; 24];
    let sh = parse_into(&t, &mut digits);

    // printf_g strips trailing zeros in the fixed and scientific forms but
    // keeps the first digit; parse_into already dropped the insignificant ones
    // the same way, so the layout matches.
    layout_into(&sh, n, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_numbers_keep_their_zeros() {
        assert_eq!(real_f64(1.0), "1");
        assert_eq!(real_f64(100.0), "100");
        assert_eq!(real_f64(1e6), "1000000");
        assert_eq!(real_f64(1e14), "100000000000000");
        assert_eq!(real_f64(-1.0), "-1");
        assert_eq!(real_f32(1.0), "1");
        assert_eq!(real_f32(1e7f32), "10000000");
        // 1e15 is still below 2^53, so it is whole; 1e16 is not
        assert_eq!(real_f64(1e16), "1e+16");
    }

    #[test]
    fn fractions_are_written_in_fixed_notation() {
        assert_eq!(real_f64(1.5), "1.5");
        assert_eq!(real_f64(0.1), "0.1");
        assert_eq!(real_f64(0.3), "0.3");
        assert_eq!(real_f64(1234.5678), "1234.5678");
        assert_eq!(real_f64(1.0 / 3.0), "0.3333333333333333");
        assert_eq!(real_f32(1.5), "1.5");
        assert_eq!(real_f32(0.1), "0.1");
    }

    #[test]
    fn small_numbers_go_below_the_point() {
        // fixed down to an exponent of -4, scientific below that
        assert_eq!(shortest_f64(1.5e-4), "0.00015");
        assert_eq!(shortest_f64(1.5e-5), "1.5e-05");
        assert_eq!(shortest_f64(1e-7), "1e-07");
        assert_eq!(shortest_f64(5e-324), "5e-324");
        assert_eq!(shortest_f32(1.5e-5), "1.5e-05");
    }

    #[test]
    fn large_numbers_go_scientific() {
        assert_eq!(shortest_f64(1e15), "1e+15");
        assert_eq!(shortest_f64(1e16), "1e+16");
        assert_eq!(
            shortest_f64(1.7976931348623157e308),
            "1.7976931348623157e+308"
        );
        // an f32 keeps six digits, so 1e7 is already past them
        assert_eq!(shortest_f32(1e7f32), "1e+07");
        assert_eq!(shortest_f32(1e8f32), "1e+08");
        // but a whole f32 is written with its zeros by real_f32
        assert_eq!(real_f32(1e7f32), "10000000");
        assert_eq!(shortest_f32(3.4028235e38f32), "3.4028235e+38");
    }

    #[test]
    fn the_digits_read_back_as_the_same_number() {
        let mut state = 12345u64;
        for _ in 0..20000 {
            // xorshift, then a spread of magnitudes and precisions
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let d = f64::from_bits(state);

            if !d.is_finite() || d == 0.0 {
                continue;
            }

            let t = shortest_f64(d.abs());
            let back: f64 = t
                .parse()
                .unwrap_or_else(|e| panic!("{t:?} does not parse: {e}"));
            assert_eq!(back, d.abs(), "{d:e} wrote {t:?}");

            // and the text is the shortest one: dropping a digit must not round
            // back to the same number
            if t.len() > 2 && !t.contains('e') {
                let cut = t.find('.').unwrap_or(t.len() - 1);
                let shorter: String = t.chars().take(cut.max(2)).collect();
                assert_ne!(
                    shorter.parse::<f64>().ok(),
                    Some(d.abs()),
                    "{t:?} is not shortest"
                );
            }
        }
    }

    #[test]
    fn the_f32_digits_read_back_too() {
        let mut state = 987654321u64;
        for _ in 0..5000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let f = f32::from_bits(state as u32);

            if !f.is_finite() || f == 0.0 {
                continue;
            }

            let t = shortest_f32(f.abs());
            let back: f64 = t
                .parse()
                .unwrap_or_else(|e| panic!("{t:?} does not parse: {e}"));
            // six digits of an f32 need not pin it exactly — a subnormal is
            // allowed to be a rounding of it — so the text may be close rather
            // than equal
            let want = f64::from(f.abs());
            let ok = back == want || (back - want).abs() <= want * 1e-6 || want < 1.2e-38;
            assert!(ok, "{f:e} wrote {t:?}");
        }
    }

    #[test]
    fn the_parser_reads_what_ryu_writes() {
        let s = parse_ryu("-1.25e-7");
        assert!(s.neg);
        assert_eq!(s.digits, vec![b'1', b'2', b'5']);
        assert_eq!(s.e10, -7);

        // a whole number the pretty printer tails with ".0"
        let s = parse_ryu("1000000000000000.0");
        assert_eq!(s.digits, vec![b'1']);
        assert_eq!(s.e10, 15);

        // and a fraction that starts with "0."
        let s = parse_ryu("0.0015");
        assert_eq!(s.digits, vec![b'1', b'5']);
        assert_eq!(s.e10, -3);

        let s = parse_ryu("1e16");
        assert_eq!(s.digits, vec![b'1']);
        assert_eq!(s.e10, 16);

        let s = parse_ryu("100.0");
        assert_eq!(s.digits, vec![b'1']);
        assert_eq!(s.e10, 2);
    }

    #[test]
    fn fixed_digits_keep_the_zeros_of_a_whole_number() {
        // within the precision, a whole number keeps its zeros
        assert_eq!(printf_g(1000000.0, 7), "1000000");
        assert_eq!(printf_g(1234.0, 4), "1234");
        // one digit past it, the notation goes scientific
        assert_eq!(printf_g(1000000.0, 6), "1e+06");
    }

    #[allow(clippy::approx_constant, clippy::excessive_precision)]
    #[test]
    fn fixed_digits_strip_the_trailing_zeros() {
        assert_eq!(printf_g(1e-300, 6), "1e-300");
        assert_eq!(printf_g(1e16, 6), "1e+16");
        assert_eq!(printf_g(-0.47350891075246482, 6), "-0.473509");
        // the exponent is below the precision, so the digits stay where they are
        assert_eq!(printf_g(1234.56789, 4), "1235");
        assert_eq!(printf_g(2.718281828459045, 6), "2.71828");
        assert_eq!(printf_g(-2.40379e269, 6), "-2.40379e+269");
    }

    #[test]
    fn fixed_digits_choose_the_notation_as_c_does() {
        // fixed while the exponent is from -4 to P - 1
        assert_eq!(printf_g(0.00123, 4), "0.00123");
        assert_eq!(printf_g(0.000123, 4), "0.000123");
        assert_eq!(printf_g(0.0000123, 4), "1.23e-05");
        assert_eq!(printf_g(1234.0, 4), "1234");
        assert_eq!(printf_g(1200.0, 3), "1.2e+03");
        assert_eq!(printf_g(12000.0, 3), "1.2e+04");
        // at least two exponent digits, and a sign
        assert_eq!(printf_g(1e5, 1), "1e+05");
        assert_eq!(printf_g(1e-5, 1), "1e-05");
        assert_eq!(printf_g(1e100, 1), "1e+100");
    }

    #[test]
    fn fixed_digits_round_and_sign_zero() {
        assert_eq!(printf_g(0.0, 4), "0");
        assert_eq!(printf_g(-0.0, 4), "-0");
        assert_eq!(printf_g(1.5, 1), "2");
        assert_eq!(printf_g(0.12345, 3), "0.123");
        // a precision below one is C's one significant digit
        assert_eq!(printf_g(1.5, 0), "2");
    }

    /// The buffer-based writers append exactly the bytes the String-returning
    /// ones return, over a wide spread of doubles (and the float_digits path),
    /// so the faster path is byte-identical.
    #[test]
    fn buffer_writers_match_the_string_writers() {
        let mut vals: Vec<f64> = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            100.0,
            1e6,
            1e14,
            1e16,
            1e300,
            -1e300,
            0.1,
            0.00012345,
            1.5e-7,
            -2.5e-7,
            123.456,
            1234.5,
            1.0 / 3.0,
            2.0 / 3.0,
            f64::MAX,
            f64::MIN_POSITIVE,
            5e-324,
            9007199254740991.0,
            9007199254740992.0,
            1e-300,
            1e308,
        ];
        // a deterministic spread of bit patterns and magnitudes
        let mut x: u64 = 0x12345678;
        for _ in 0..20000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let d = f64::from_bits(x);
            if d.is_finite() {
                vals.push(d);
            }
            // and small magnitudes across the fixed/scientific boundary
            let m = (x % 10000) as f64;
            vals.push(m * f64::powf(10.0, ((x >> 20) % 40) as f64 - 20.0));
        }

        for &d in &vals {
            let mut got = Vec::new();
            write_real_f64(d, &mut got);
            let want = real_f64(d);
            assert_eq!(
                std::str::from_utf8(&got).unwrap(),
                want,
                "write_real_f64({d:?}) differs"
            );

            for &n in &[1usize, 3, 4, 6, 10, 15, 17] {
                let mut got = Vec::new();
                write_printf_g(d, n, &mut got);
                let want = printf_g(d, n);
                assert_eq!(
                    std::str::from_utf8(&got).unwrap(),
                    want,
                    "write_printf_g({d:?}, {n}) differs"
                );
            }
        }
    }

    #[test]
    fn buffer_writer_matches_for_f32() {
        let mut x: u32 = 1;
        for _ in 0..20000 {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            let f = f32::from_bits(x);
            if !f.is_finite() {
                continue;
            }
            let mut got = Vec::new();
            write_real_f32(f, &mut got);
            let want = real_f32(f);
            assert_eq!(
                std::str::from_utf8(&got).unwrap(),
                want,
                "write_real_f32({f:?}) differs"
            );
        }
    }

    #[test]
    fn write_i64_matches_to_string() {
        for v in [
            0i64,
            1,
            -1,
            100,
            -100,
            1_000_000,
            i64::MAX,
            i64::MIN,
            i64::MIN + 1,
            -9007199254740991,
        ] {
            let mut got = Vec::new();
            write_i64(v, &mut got);
            assert_eq!(std::str::from_utf8(&got).unwrap(), v.to_string(), "i64 {v}");
        }
    }
}
