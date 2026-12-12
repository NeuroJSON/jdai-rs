// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Read-only file mapping, the one home of `mmap`'s unsafe in the workspace.
//!
//! `memmap2::MmapOptions::map` is an `unsafe fn` — a mapping is only sound
//! while the file it maps is not truncated — so it is confined here: `jdai`
//! and `jdai-codecs` stay `#![forbid(unsafe_code)]` and reach the mapping
//! only through this safe API. jdai never writes to a file it maps (updates
//! write through a temporary file and rename), so the soundness condition
//! holds for the whole lifetime of a mapping.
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
}
