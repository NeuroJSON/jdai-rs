// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Read-only file mapping and foreign memory, the one home of the workspace's
//! "bytes jdai does not own" unsafe.
//!
//! Two kinds of memory jdai shows but does not own live here:
//!
//! * a **file mapping** — `memmap2::MmapOptions::map` is an `unsafe fn` (a
//!   mapping is only sound while the file it maps is not truncated), so it is
//!   confined to [`MappedFile`];
//! * **foreign bytes** — a block allocated and freed by another library (a
//!   DLPack tensor, say), reached through a raw pointer with a callback to run
//!   when the last view lets go; that lives in [`ForeignOwner`].
//!
//! Both are confined here so `jdai` and `jdai-codecs` stay
//! `#![forbid(unsafe_code)]` and reach such memory only through this safe API.
//! jdai never writes to a file it maps (updates write through a temporary file
//! and rename), so the mapping's soundness condition holds for its whole
//! lifetime; foreign bytes carry their own contract (see [`ForeignOwner`]).
//!
//! The mapping is read-only, like C++ jdai's `MAP_PRIVATE` mapping of a file
//! opened `O_RDONLY`: a caller that needs to change mapped bytes copies them
//! out first (jdai's [`Buffer`](https://docs.rs/jdai) views materialize on
//! mutation, the same observable behaviour as C++'s private pages).

use std::fs::File;
use std::io;
use std::path::Path;

/// A file mapped read-only into memory.
///
/// The mapping lives as long as the `MappedFile` does; jdai shares one behind
/// an `Arc` (its [`Owner`](https://docs.rs/jdai) `Owner::Mmap`), as C++ jdai's
/// `MappedFile::owner` (`shared_ptr`) does, so views into it outlive the file
/// handle.
#[derive(Debug)]
pub struct MappedFile {
    inner: memmap2::Mmap,
}

impl MappedFile {
    /// Maps `path` read-only.
    ///
    /// # Errors
    ///
    /// Propagates the I/O errors of opening and mapping the file. An empty
    /// file cannot be mapped and is an error; jdai's own files are never
    /// empty, and a caller that maps one for reading gets the error rather
    /// than a fallback copy.
    pub fn map(path: impl AsRef<Path>) -> io::Result<MappedFile> {
        let file = File::open(path)?;
        // SAFETY: the file is opened read-only and jdai never truncates or
        // writes a file it maps: updates write through a temporary file and
        // rename over the target, which leaves this mapping on the old
        // (still valid) inode. The mapping lives as long as the last handle.
        let inner = unsafe { memmap2::MmapOptions::new().map(&file) }?;
        Ok(MappedFile { inner })
    }

    /// The mapped bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.inner
    }

    /// The number of bytes.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the mapping holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

/// A block of bytes jdai does not own: memory another library allocated and
/// will free, reached through its address, with a callback to run when the
/// last view lets go.
///
/// This is what lets a [`Buffer`](https://docs.rs/jdai) show a DLPack tensor's
/// memory without copying it, the Rust counterpart of C++ jdai's
/// `Buffer::owner` (`shared_ptr<void>` with a custom deleter). The bytes are
/// borrowed: they stay valid only until [`ForeignOwner`] is dropped, at which
/// point `deleter` runs (once, when the last [`Arc`] to the owner goes away).
///
/// The address is kept as a `usize` rather than a `*const u8` so the type stays
/// [`Send`] and [`Sync`] (jdai shares an owner across the threads of its
/// parallel decode); the one `unsafe` — turning the address back into a slice —
/// is confined to [`ForeignOwner::as_bytes`], so the rest of the workspace can
/// stay `#![forbid(unsafe_code)]`.
pub struct ForeignOwner {
    /// The address of the bytes, as an integer (see the type's docs).
    addr: usize,
    len: usize,
    /// Run when the last handle drops; `None` for memory jdai need not free.
    deleter: Option<Box<dyn Fn() + Send + Sync>>,
}

impl ForeignOwner {
    /// An owner of `len` bytes at `ptr`, freed by `deleter` when dropped.
    ///
    /// # Safety
    ///
    /// * `ptr` must point to `len` readable bytes, or be null when `len` is 0.
    /// * Those bytes must stay valid and unmodified until the returned owner
    ///   (and every clone of its [`Arc`]) is dropped.
    /// * `deleter`, when given, is run exactly once at that point and must not
    ///   itself panic.
    pub unsafe fn new(
        ptr: *const u8,
        len: usize,
        deleter: Option<Box<dyn Fn() + Send + Sync>>,
    ) -> ForeignOwner {
        ForeignOwner {
            addr: ptr as usize,
            len,
            deleter,
        }
    }

    /// The bytes.
    ///
    /// # Safety contract
    ///
    /// The bytes are only valid while this owner lives (see [`ForeignOwner::new`]).
    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }

        // SAFETY: `new`'s contract says the address holds len readable bytes
        // that outlive this borrow (the owner is borrowed here, so it cannot be
        // dropped underneath us), and that they are not modified meanwhile.
        unsafe { std::slice::from_raw_parts(self.addr as *const u8, self.len) }
    }

    /// The number of bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the owner holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for ForeignOwner {
    fn drop(&mut self) {
        // run the callback exactly once: take it out, then call it. A null
        // deleter (None) leaves the memory to whoever allocated it.
        if let Some(deleter) = self.deleter.take() {
            deleter();
        }
    }
}

impl std::fmt::Debug for ForeignOwner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Foreign").field(&self.len).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mapped_file_reads_its_bytes() {
        let dir = std::env::temp_dir().join(format!("jdai-mmap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("f.bin");
        std::fs::write(&path, b"hello mmap").unwrap();

        let m = MappedFile::map(&path).unwrap();
        assert_eq!(m.as_bytes(), b"hello mmap");
        assert_eq!(m.len(), 10);
        assert!(!m.is_empty());

        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn a_missing_file_is_an_error() {
        let err = MappedFile::map("/nonexistent/jdai-mmap/no-such-file").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
    }

    #[test]
    fn a_foreign_owner_shows_bytes_and_frees_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let data = [9u8, 8, 7, 6, 5];
        let ptr = data.as_ptr();
        let freed = Arc::new(AtomicUsize::new(0));
        let f = Arc::clone(&freed);
        // SAFETY: `data` outlives the owner (dropped at the end of the test),
        // and the callback only bumps a counter.
        let owner = unsafe {
            ForeignOwner::new(
                ptr,
                data.len(),
                Some(Box::new(move || {
                    f.fetch_add(1, Ordering::SeqCst);
                })),
            )
        };

        let a = Arc::new(owner);
        let b = Arc::clone(&a);
        assert_eq!(a.as_bytes(), &[9, 8, 7, 6, 5]);
        assert_eq!(b.len(), 5);
        assert!(!b.is_empty());

        drop(a);
        assert_eq!(freed.load(Ordering::SeqCst), 0, "b still holds it");
        drop(b);
        assert_eq!(freed.load(Ordering::SeqCst), 1, "freed once, at the end");
    }

    #[test]
    fn a_foreign_owner_without_a_deleter_is_fine() {
        let data = [1u8, 2, 3];
        // SAFETY: `data` outlives the owner; there is no callback to run.
        let owner = unsafe { ForeignOwner::new(data.as_ptr(), data.len(), None) };
        assert_eq!(owner.as_bytes(), &[1, 2, 3]);

        let empty = unsafe { ForeignOwner::new(std::ptr::null(), 0, None) };
        assert!(empty.is_empty());
        assert_eq!(empty.as_bytes(), &[]);
    }
}
