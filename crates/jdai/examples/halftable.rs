//! Prints the half-precision conversion table, to diff against the C++ jdai.
use jdai::dtype::{f32_to_half, half_to_f32};

fn main() {
    let mut out = String::new();
    for h in 0u32..65536 {
        let f = half_to_f32(h as u16);
        out.push_str(&format!("{:08x} {:04x}\n", f.to_bits(), f32_to_half(f)));
    }
    let xs: [f64; 22] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        65504.0,
        65520.0,
        65519.0,
        6.103515625e-5,
        6.0975552e-5,
        5.960464477539063e-8,
        5.920892e-8,
        1e-40,
        1e30,
        -1e30,
        1.0009765625,
        1.00048828125,
        std::f64::consts::PI,
        1e-3,
        1234.5678,
        0.1,
        1e8,
        1e-8,
    ];
    for d in xs {
        let f = d as f32;
        out.push_str(&format!("{:08x} {:04x}\n", f.to_bits(), f32_to_half(f)));
    }
    print!("{out}");
}
