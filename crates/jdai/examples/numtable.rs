//! Prints the number table, to diff against the C++ jdai.
use jdai::ryu::{real_f32, real_f64};

fn main() {
    let mut s: u64 = 12345;
    for _ in 0..200_000 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let d = f64::from_bits(s);
        if !d.is_finite() || d == 0.0 {
            continue;
        }
        // Value::dump writes a whole double with its ".0", as nlohmann/json does
        let t = real_f64(d);
        if t.contains('.') || t.contains('e') || t.contains('E') {
            println!("{t}");
        } else {
            println!("{t}.0");
        }
    }

    let mut t: u64 = 1;
    while t < 987654321987 {
        let b = t as u32;
        let f = f32::from_bits(b);
        if !f.is_finite() || f == 0.0 {
            t = t.wrapping_mul(31337);
            continue;
        }
        let text = real_f32(f);
        if text.contains('.') || text.contains('e') || text.contains('E') {
            println!("{text}");
        } else {
            println!("{text}.0");
        }
        t = t.wrapping_mul(31337);
    }
}
