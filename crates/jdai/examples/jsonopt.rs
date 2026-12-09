//! Dumps the named files with a fixed option set, to diff against the C++ jdai.
use jdai::json::{dump, parse_bytes, JsonReadOptions, JsonWriteOptions, NonFinite};

fn read_opts(mode: i32) -> JsonReadOptions {
    let mut o = JsonReadOptions::default();
    match mode {
        20 => o.numeric_arrays = true,
        21 => o.integers = true,
        22 => o.allow_nan = false,
        23 => o.max_depth = 2,
        24 => {
            o.integers = true;
            o.numeric_arrays = true;
        }
        25 => o.big_integers = false,
        _ => {}
    }
    o
}

fn write_opts(mode: i32) -> JsonWriteOptions {
    let mut o = JsonWriteOptions::default();
    match mode {
        1 => o.indent = "  ".into(),
        2 => o.indent = "    ".into(),
        3 => o.indent = "\t".into(),
        4 => o.float_point = true,
        5 => o.float_digits = 6,
        6 => o.float_digits = 17,
        7 => o.escape_slash = true,
        8 => o.final_newline = true,
        9 => o.nonfinite = NonFinite::Null,
        10 => o.nonfinite = NonFinite::JData,
        11 => o.nonfinite = NonFinite::Literal,
        12 => {
            o.indent = "  ".into();
            o.float_point = true;
            o.final_newline = true;
        }
        13 => {
            o.float_digits = 3;
            o.indent = "  ".into();
        }
        14 => {
            o.float_digits = 10;
            o.float_point = true;
        }
        15 => {
            o.indent = "  ".into();
            o.escape_slash = true;
            o.final_newline = true;
        }
        _ => {}
    }
    o
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode: i32 = args.next().expect("a mode").parse().unwrap();
    let ro = read_opts(mode);
    let wo = write_opts(mode);

    for path in args {
        let text = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                println!("ERROR: {e}");
                continue;
            }
        };

        match parse_bytes(&text, &ro).and_then(|v| dump(&v, &wo)) {
            Ok(t) => println!("{t}"),
            Err(e) => println!("ERROR: {e}"),
        }
    }
}
