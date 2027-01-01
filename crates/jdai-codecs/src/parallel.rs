// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The thread count and the small fork/join helper jdai's codecs share
//! (port of `threads.cpp`): at most 8 workers by default, fewer on smaller
//! machines, overridable with [`set_threads`].

use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

static THREADS: AtomicI32 = AtomicI32::new(0);

/// The worker count the codecs use: the override when set (n > 0), else the
/// machine's cores capped at 8 — simultaneous-multithreading siblings add
/// little to these codecs, as jdai's comment says.
pub fn threads() -> usize {
    let t = THREADS.load(Ordering::Relaxed);
    if t > 0 {
        return t as usize;
    }
    // asked once, as C++ keeps it in a static: available_parallelism reads
    // the cgroup files on every call, which cost more than decoding a small
    // array (a third of loading 1000 small zstd arrays)
    static HW: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *HW.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8)
    })
}

/// Set the worker count (0: back to the machine default).
pub fn set_threads(n: i32) {
    THREADS.store(if n > 0 { n } else { 0 }, Ordering::Relaxed);
}

/// Run `body(k)` for k in 0..items across threads: at most `threads()` of
/// them, and at most one per `bytes >> 20` bytes of work (starting a thread
/// costs more than a small copy).
pub fn on_threads(items: usize, bytes: usize, body: impl Fn(usize) + Sync) {
    on_threads_n(items, bytes, threads(), body);
}

/// [`on_threads`] with an explicit worker count (the parallel inflate passes
/// a count of its own).
pub fn on_threads_n(items: usize, bytes: usize, nthreads: usize, body: impl Fn(usize) + Sync) {
    if items == 0 {
        return;
    }
    let by_size = if bytes > 0 {
        std::cmp::max(1, bytes >> 20)
    } else {
        items
    };
    let nt = std::cmp::min(items, std::cmp::min(by_size, std::cmp::max(1, nthreads)));
    if nt <= 1 {
        for k in 0..items {
            body(k);
        }
        return;
    }
    let body = &body;
    let next = AtomicUsize::new(0);
    let next = &next;
    std::thread::scope(|s| {
        let work = move || loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= items {
                break;
            }
            body(k);
        };
        // this thread is one of them: one less to start
        for _ in 1..nt {
            s.spawn(work);
        }
        work();
    });
}

/// Run `body` on each of `tasks` (which may hold disjoint `&mut` slices of an
/// output): the tasks in contiguous groups on at most [`threads`] threads, and
/// at most one thread per `bytes >> 20` bytes of work (`bytes` 0: no size
/// limit); in order on this thread when that is one. A thread per task cost
/// more than the work for small arrays.
pub fn each_task<T: Send>(tasks: Vec<T>, bytes: usize, body: impl Fn(T) + Sync) {
    let n = tasks.len();
    let by_size = if bytes > 0 {
        std::cmp::max(1, bytes >> 20)
    } else {
        n
    };
    let nt = std::cmp::min(n, std::cmp::min(by_size, threads()));
    if nt <= 1 {
        for t in tasks {
            body(t);
        }
        return;
    }
    let per = n.div_ceil(nt);
    let body = &body;
    std::thread::scope(|s| {
        let mut it = tasks.into_iter();
        let first: Vec<T> = it.by_ref().take(per).collect();
        loop {
            let group: Vec<T> = it.by_ref().take(per).collect();
            if group.is_empty() {
                break;
            }
            s.spawn(move || {
                for t in group {
                    body(t);
                }
            });
        }
        // this thread is one of them
        for t in first {
            body(t);
        }
    });
}

#[cfg(test)]
mod each_task_tests {
    use super::*;

    #[test]
    fn every_task_runs_once_on_its_own_slice() {
        for (n, bytes) in [(0usize, 0usize), (1, 0), (5, 1), (37, 64 << 20), (37, 0)] {
            let mut out = vec![0u32; n * 3];
            let tasks: Vec<(usize, &mut [u32])> = out.chunks_mut(3).enumerate().collect();
            each_task(tasks, bytes, |(k, slice)| {
                for x in slice.iter_mut() {
                    *x += k as u32 + 1;
                }
            });
            for (i, x) in out.iter().enumerate() {
                assert_eq!(*x, (i / 3) as u32 + 1);
            }
        }
    }
}
