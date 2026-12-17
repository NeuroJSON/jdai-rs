// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Deep documents and the thread's stack.
//!
//! The readers, the writers and the JData decoder recurse once per level of
//! nesting. At the default depth limit (1024 levels, as C++) that takes about
//! 1 MiB of stack in a release build and several MiB in a debug one: more than
//! a Windows main thread (1 MiB) or a macOS secondary thread (512 KiB) has, so
//! a hostile file nested within the limit could still overflow the stack and
//! abort the process. Each level that enters a container goes through
//! [`guard`] (or [`guard_deep`]), which moves the rest of the recursion onto a
//! new stack segment when the current one runs low; a deep document is then an
//! error at the depth limit, never a stack overflow, on any thread.
//!
//! Where the stack cannot be measured (WebAssembly), the guard calls the
//! closure as it is, and the engine's own stack limit applies.

/// Grow when less than this is left: more than one level of any recursion
/// here needs, debug builds included.
const RED_ZONE: usize = 128 * 1024;

/// The size of each new segment.
const SEGMENT: usize = 2 * 1024 * 1024;

/// The depth below which [`guard_deep`] does not even look at the stack: the
/// first levels fit in the red zone, so shallow documents pay nothing.
const SHALLOW: usize = 32;

/// Runs `f`, on a new stack segment when the current one is nearly used up.
#[inline]
pub fn guard<R>(f: impl FnOnce() -> R) -> R {
    stacker::maybe_grow(RED_ZONE, SEGMENT, f)
}

/// [`guard`], for a recursion that knows its depth: below a few levels it runs
/// `f` straight away.
#[inline]
pub fn guard_deep<R>(depth: usize, f: impl FnOnce() -> R) -> R {
    if depth < SHALLOW {
        f()
    } else {
        guard(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deep(n: usize) -> usize {
        guard_deep(n, || if n == 0 { 0 } else { 1 + deep(n - 1) })
    }

    #[test]
    fn a_deep_recursion_runs_on_a_small_stack() {
        // 100000 levels, far past a 256 KiB thread's own stack
        let r = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| deep(100_000))
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(r, 100_000);
    }

    /// A document nested within the depth limit is read, decoded, written in
    /// every format and read back on a 1 MiB thread (a Windows main thread's
    /// size); unguarded, a debug build needs several MiB for this.
    #[test]
    fn a_document_at_the_depth_limit_fits_a_small_thread() {
        use crate::api::{load_bytes, save_bytes, Format, LoadOptions, SaveOptions};

        let n = 1000;
        let text = [b"{\"a\":".repeat(n), b"[1]".to_vec(), vec![b'}'; n]].concat();
        std::thread::Builder::new()
            .stack_size(1 << 20)
            .spawn(move || {
                let o = LoadOptions {
                    format: Format::Json,
                    ..Default::default()
                };
                let v = load_bytes(&text, &o).unwrap();
                let _ = format!("{v:?}");
                for f in [
                    Format::Json,
                    Format::Bjdata,
                    Format::MessagePack,
                    Format::Yaml,
                ] {
                    let b = save_bytes(
                        &v,
                        &SaveOptions {
                            format: f,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    let back = load_bytes(
                        &b,
                        &LoadOptions {
                            format: f,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    assert!(back == v, "{f:?}");
                }
                let e = crate::jdata::encode(&v, &Default::default()).unwrap();
                assert!(crate::jdata::decode(&e, &Default::default()).unwrap() == v);
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
