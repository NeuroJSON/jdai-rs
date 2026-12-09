//! Parses and dumps the files named on the command line, to diff against the C++ jdai.
use jdai::json::{dump, parse_bytes, JsonWriteOptions};

fn main() {
    for path in std::env::args().skip(1) {
        let text = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                println!("ERROR: {e}");
                continue;
            }
        };

        match parse_bytes(&text, &jdai::json::JsonReadOptions::default())
            .and_then(|v| dump(&v, &JsonWriteOptions::default()))
        {
            Ok(t) => println!("{t}"),
            Err(e) => println!("ERROR: {e}"),
        }
    }
}
