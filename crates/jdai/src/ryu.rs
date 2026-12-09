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
}
