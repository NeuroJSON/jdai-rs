//! Prints `%.Ng` of every double in a file of `%.*e` texts, as the C++ probe does.
use jdai::ryu::printf_g;

fn main() {
    let path = std::env::args().nth(1).expect("a file");
    let text = std::fs::read_to_string(&path).expect("the file");

    for line in text.lines() {
        let line = line.trim();

        if line.is_empty() {
            continue;
        }

        let d: f64 = line.parse().unwrap_or_else(|e| panic!("{line}: {e}"));

        for n in 1..=17 {
            println!("{}", printf_g(d, n));
        }
    }
}
