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
//!
//! A mapping is only sound while the file it maps is not truncated, so jdai's
//! in-place writes keep their hands off mapped files: `save` replaces a file
//! through a temporary file and a rename ([`write_file`]; the mapping keeps the
//! old, still-valid inode), `update` truncates and rewrites and so **refuses a path
//! that has a live mapping in this process** — [`is_mapped`] is what it
//! checks. A mapping that replaces its file through a temporary file and rename
//! (`repack`) leaves the mapped inode intact, so it stays sound and is not
//! refused. Foreign bytes carry their own contract (see [`ForeignOwner`]).
//!
//! The mapping is private and writable, like C++ jdai's: `PROT_READ |
//! PROT_WRITE` of a file opened `O_RDONLY` with `MAP_PRIVATE`, so writing
//! through a view copies that page instead of changing the file (and C++'s
//! comment says as much: "private: writes into referenced arrays copy their
//! pages instead of failing"). jdai's own mutation path keeps the same
//! observable behaviour: [`Buffer`](https://docs.rs/jdai) views materialize
//! on mutation rather than writing through the mapping.

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

mod save;
pub use save::write_file;

/// The live mappings of this process, by canonical file path: how many
/// [`MappedFile`]s map it right now. An entry lives from the first mapping's
/// [`MappedFile::map`] until its last one drops, so a path is in here exactly
/// while some handle (or a jdai `Buffer` view keeping one alive) shows its
/// bytes. jdai's in-place writes check [`is_mapped`]: `update` refuses such a
/// path (truncating a mapped file would fault the mapping's pages past the new
/// end, and rewriting it in place would silently change what the mapping
/// shows), while `save` replaces it through a temporary file and a rename.
fn live() -> &'static Mutex<HashMap<PathBuf, usize>> {
    static LIVE: OnceLock<Mutex<HashMap<PathBuf, usize>>> = OnceLock::new();
    LIVE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The registry key for a path: its canonical form when it resolves (so a
/// symlink and its target, or two spellings of one file, are one entry), the
/// path as given when it does not.
fn registry_key(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

/// Whether `path` has a live mapping in this process: some [`MappedFile`]
/// maps it, or a jdai value still holds a view into one. jdai's `update`
/// refuses it, because it rewrites in place (truncate and rewrite) and a
/// mapping's soundness needs the file not to be truncated underneath it;
/// `save` instead replaces a mapped path through a temporary file and a
/// rename, which leaves the mapping on the old inode.
///
/// A path that cannot be canonicalized is matched as given; the mapping and
/// the check resolve the same way, so they agree.
pub fn is_mapped(path: &Path) -> bool {
    let key = registry_key(path);
    match live().lock() {
        Ok(m) => m.contains_key(&key),
        // a panic while the registry was held must not wedge the check
        Err(e) => e.into_inner().contains_key(&key),
    }
}

/// A file mapped into memory, private and writable (copy-on-write), as C++
/// jdai maps it.
///
/// The mapping lives as long as the `MappedFile` does; jdai shares one behind
/// an `Arc` (its [`Owner`](https://docs.rs/jdai) `Owner::Mmap`), as C++ jdai's
/// `MappedFile::owner` (`shared_ptr`) does, so views into it outlive the file
/// handle. While any handle lives, the path is in the live-mapping registry
/// ([`is_mapped`]); the entry goes when the last one drops.
#[derive(Debug)]
pub struct MappedFile {
    inner: memmap2::MmapMut,
    /// The registry entry this mapping added, removed when it drops.
    registered: Option<PathBuf>,
}

impl MappedFile {
    /// Maps `path` private and writable (copy-on-write), registering it in
    /// the live-mapping registry.
    ///
    /// # Errors
    ///
    /// Propagates the I/O errors of opening and mapping the file. An empty
    /// file cannot be mapped and is an error; jdai's own files are never
    /// empty, and a caller that maps one for reading gets the error rather
    /// than a fallback copy.
    pub fn map(path: impl AsRef<Path>) -> io::Result<MappedFile> {
        let path = path.as_ref();
        let file = File::open(path)?;
        // SAFETY: the file is opened read-only, and map_copy is private
        // (MAP_PRIVATE): a write through it copies the page instead of
        // touching the file, so the read-only open needs no more rights —
        // the same mapping C++ jdai makes (PROT_READ | PROT_WRITE,
        // MAP_PRIVATE). jdai's in-place writes refuse a path with a live
        // mapping (is_mapped), and the write that replaces a file through a
        // temporary file and rename leaves this mapping on the old,
        // still-valid inode, so the file under a mapping is never truncated.
        // The mapping lives as long as the last handle.
        let inner = unsafe { memmap2::MmapOptions::new().map_copy(&file) }?;
        let key = registry_key(path);

        if let Ok(mut m) = live().lock() {
            *m.entry(key.clone()).or_insert(0) += 1;
        }

        Ok(MappedFile {
            inner,
            registered: Some(key),
        })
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

impl Drop for MappedFile {
    fn drop(&mut self) {
        // the last handle to this mapping is gone: take it out of the registry
        // (the key was resolved at map time, so a file that has since moved
        // or been removed still frees its entry)
        let Some(key) = self.registered.take() else {
            return;
        };

        if let Ok(mut m) = live().lock() {
            if let Some(n) = m.get_mut(&key) {
                *n -= 1;

                if *n == 0 {
                    m.remove(&key);
                }
            }
        }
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
/// point `deleter` runs (once, when the last [`Arc`](std::sync::Arc) to the owner goes away).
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
    ///   (and every clone of its [`Arc`](std::sync::Arc)) is dropped.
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

/// The huge-page size the large-array path aligns to (x86-64 and AArch64 with
/// 4 KiB base pages).
const HUGE: usize = 2 << 20;

/// The smallest page there is.
#[cfg(target_os = "linux")]
const PAGE: usize = 4096;

/// Zeroed anonymous memory for a large array (C++ value.cpp's
/// `allocate_bytes` large path): a private anonymous mapping, its usable range
/// aligned to 2 MiB and advised `MADV_HUGEPAGE` while the kernel has free 2 MiB
/// blocks to spare, so filling the array takes one fault per 2 MiB instead of
/// one per 4 KiB. When memory is fragmented, asking for huge pages makes each
/// fault wait for compaction (C++ measured 3x slower than small pages), so
/// small pages are used then.
///
/// Mapping anonymous memory and advising it are safe calls in `memmap2`; this
/// type adds no `unsafe`. It lives here with the other mappings so `jdai`
/// needs no direct dependency on `memmap2`.
pub struct AnonBuf {
    // always Some; an Option only so that Drop can hand the mapping to the
    // cache
    map: Option<memmap2::MmapMut>,
    off: usize,
    len: usize,
}

/// The machine's physical memory in bytes, or `None` where it cannot be told
/// (Windows, WebAssembly).
///
/// An allocation larger than this can never be used: a decode that faults its
/// pages in would thrash, and macOS (which maps any size without reserving
/// it) kills the process once the pages are touched. Linux refuses such a
/// mapping itself, and Windows refuses a commit beyond its limit.
pub fn physical_memory() -> Option<u64> {
    static MEM: OnceLock<Option<u64>> = OnceLock::new();
    *MEM.get_or_init(|| {
        #[cfg(unix)]
        {
            // SAFETY: sysconf only reads system configuration values.
            let (pages, size) = unsafe {
                (
                    libc::sysconf(libc::_SC_PHYS_PAGES),
                    libc::sysconf(libc::_SC_PAGESIZE),
                )
            };
            if pages > 0 && size > 0 {
                return (pages as u64).checked_mul(size as u64);
            }
        }
        None
    })
}

/// An error when `len` bytes exceed the machine's physical memory (see
/// [`physical_memory`]); `Ok` when they fit or the size cannot be told.
///
/// # Errors
///
/// `ErrorKind::OutOfMemory` for a size beyond physical memory.
pub fn check_fits_memory(len: usize) -> io::Result<()> {
    match physical_memory() {
        Some(m) if len as u64 > m => Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("{len} bytes are beyond this machine's {m} bytes of memory"),
        )),
        _ => Ok(()),
    }
}

/// Freed mappings, kept for the next large buffers (as C++ value.cpp's
/// `BufferCache`): a load after a save, or one load after another, then reuses
/// memory that is already faulted in instead of having the system map and clear
/// new memory page by page.
struct Cache {
    /// The latest freed last.
    spare: Vec<Spare>,
    /// The bytes of `spare`.
    held: usize,
    /// The most `held` may be.
    max: usize,
}

/// A freed mapping.
struct Spare {
    map: memmap2::MmapMut,
    /// Whether the kernel was told that it may take the pages back (Linux):
    /// then each must be written before the mapping is used again.
    given: bool,
}

/// The latest freed mapping up to this size is not given to the kernel until
/// another is freed, so a program that loads one array after another finds its
/// memory ready.
const KEPT: usize = 64 << 20;

/// The most the cache holds unless [`set_buffer_cache`] says otherwise.
const CACHE_DEFAULT: usize = if cfg!(target_pointer_width = "64") {
    256 << 20
} else {
    0
};

static CACHE: Mutex<Cache> = Mutex::new(Cache {
    spare: Vec::new(),
    held: 0,
    max: CACHE_DEFAULT,
});

impl Cache {
    /// Take the oldest mappings out until at most `most` bytes are held; the
    /// caller unmaps them, outside the lock.
    fn shrink(&mut self, most: usize) -> Vec<Spare> {
        let mut k = 0;

        while self.held > most {
            self.held -= self.spare[k].map.len();
            k += 1;
        }

        self.spare.drain(..k).collect()
    }

    /// The smallest mapping of `span` to 1.25 `span` bytes, the latest freed
    /// among equals.
    fn take(&mut self, span: usize) -> Option<Spare> {
        let (k, _) = self
            .spare
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, m)| m.map.len() >= span && m.map.len() - span <= span / 4)
            .min_by_key(|(_, m)| m.map.len())?;
        let m = self.spare.remove(k);
        self.held -= m.map.len();
        Some(m)
    }

    /// Keep a mapping, and give the one freed before it to the kernel, or this
    /// one when it is large.
    fn keep(&mut self, map: memmap2::MmapMut) {
        if let Some(last) = self.spare.last_mut() {
            last.give();
        }

        let mut m = Spare { map, given: false };

        if m.map.len() > KEPT {
            m.give();
        }

        self.held += m.map.len();
        self.spare.push(m);
    }
}

impl Spare {
    /// Let the kernel take the pages back when memory runs short.
    fn give(&mut self) {
        #[cfg(target_os = "linux")]
        if !self.given {
            self.given = true;
            // SAFETY: the range is the whole of this private anonymous mapping,
            // which nothing borrows any more. Its contents are not relied on:
            // `reuse_or_zeroed` writes every page before it hands them out,
            // after which the kernel leaves them alone.
            let _ = unsafe { self.map.unchecked_advise(memmap2::UncheckedAdvice::Free) };
        }
    }
}

/// The most memory, in bytes, that freed large arrays keep for the next ones
/// (256 MiB unless set; none on 32-bit systems). Memory held beyond the new
/// limit is unmapped; 0 unmaps all and keeps none.
pub fn set_buffer_cache(bytes: usize) {
    if let Ok(mut c) = CACHE.lock() {
        c.max = bytes;
        let old = c.shrink(bytes);
        drop(c);
        drop(old);
    }
}

impl AnonBuf {
    /// `len` zeroed bytes. The pages are not touched: the caller faults them
    /// in, on as many threads as it likes.
    ///
    /// # Errors
    ///
    /// The mapping's error: out of address space or memory, or a platform
    /// without anonymous mappings (WebAssembly).
    pub fn zeroed(len: usize) -> io::Result<AnonBuf> {
        check_fits_memory(len)?;
        let span = len
            .checked_add(HUGE)
            .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "size overflows"))?;
        let map = memmap2::MmapMut::map_anon(span)?;
        let addr = map.as_ptr() as usize;
        let off = (HUGE - addr % HUGE) % HUGE;

        #[cfg(target_os = "linux")]
        if huge_pages_to_spare(len) {
            // advice only: a kernel without transparent huge pages refuses it,
            // and the memory is as good without
            let n = std::cmp::min(len.div_ceil(HUGE) * HUGE, span - off);
            let _ = map.advise_range(memmap2::Advice::HugePage, off, n);
        }

        Ok(AnonBuf {
            map: Some(map),
            off,
            len,
        })
    }

    /// `len` bytes, from a mapping a dropped buffer left when one is large
    /// enough (and not more than a quarter larger), else fresh and zeroed.
    /// The flag says which: reused bytes hold whatever was there, so a caller
    /// that needs zeros clears them (a caller that overwrites them all does
    /// not).
    ///
    /// # Errors
    ///
    /// As [`AnonBuf::zeroed`].
    pub fn reuse_or_zeroed(len: usize) -> io::Result<(AnonBuf, bool)> {
        check_fits_memory(len)?;
        let span = len
            .checked_add(HUGE)
            .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "size overflows"))?;

        let old = CACHE.lock().ok().and_then(|mut c| c.take(span));

        // (only Linux writes to it here)
        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        if let Some(Spare { mut map, given }) = old {
            // the kernel may take back a page given to it (see `give`) until
            // the page is written: one write each, and the contents stay
            #[cfg(target_os = "linux")]
            if given {
                for b in map.iter_mut().step_by(PAGE) {
                    *b = 0;
                }
            }
            #[cfg(not(target_os = "linux"))]
            let _ = given;

            let addr = map.as_ptr() as usize;
            let off = (HUGE - addr % HUGE) % HUGE;
            return Ok((
                AnonBuf {
                    map: Some(map),
                    off,
                    len,
                },
                false,
            ));
        }

        Ok((AnonBuf::zeroed(len)?, true))
    }

    /// The bytes.
    pub fn as_bytes(&self) -> &[u8] {
        match &self.map {
            Some(m) => &m[self.off..self.off + self.len],
            None => &[],
        }
    }

    /// The bytes, mutably.
    pub fn as_mut_bytes(&mut self) -> &mut [u8] {
        match &mut self.map {
            Some(m) => &mut m[self.off..self.off + self.len],
            None => &mut [],
        }
    }

    /// The number of bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for AnonBuf {
    /// The mapping goes to the cache, the oldest ones unmapped for it; one
    /// larger than the whole cache is unmapped.
    fn drop(&mut self) {
        let Some(m) = self.map.take() else {
            return;
        };

        if CACHE.lock().map_or(true, |c| m.len() > c.max) {
            return;
        }

        if let Ok(mut c) = CACHE.lock() {
            // (the limit may have changed since)
            if m.len() <= c.max {
                let room = c.max - m.len();
                let old = c.shrink(room);
                c.keep(m);
                drop(c);
                drop(old);
            }
        }
    }
}

impl std::fmt::Debug for AnonBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Anon").field(&self.len).finish()
    }
}

/// Whether the kernel has enough free 2 MiB blocks for `len` bytes of huge
/// pages with room to spare (C++ `free_huge_blocks`: the Normal and Movable
/// zones' orders 9 and up in /proc/buddyinfo, at least twice the blocks needed
/// plus 64). False when the file cannot be read.
#[cfg(target_os = "linux")]
fn huge_pages_to_spare(len: usize) -> bool {
    let Ok(info) = std::fs::read_to_string("/proc/buddyinfo") else {
        return false;
    };

    let mut total: u64 = 0;

    for line in info.lines() {
        let Some(z) = line.find("zone") else {
            continue;
        };
        let mut words = line[z + 4..].split_whitespace();

        match words.next() {
            Some("Normal") | Some("Movable") => {}
            _ => continue, // DMA zones: kept for devices
        }

        for (order, w) in words.enumerate() {
            let Ok(count) = w.parse::<u64>() else {
                break;
            };

            if (9..16).contains(&order) {
                total = total.saturating_add(count << (order - 9));
            }
        }
    }

    let need = len.div_ceil(HUGE) as u64;
    total >= 2 * need + 64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anonymous_memory_is_zeroed_aligned_and_writable() {
        let mut a = AnonBuf::zeroed(5 << 20).unwrap();
        assert_eq!(a.len(), 5 << 20);
        assert!(!a.is_empty());
        assert_eq!(a.as_bytes().as_ptr() as usize % HUGE, 0);
        assert!(a.as_bytes().iter().all(|&b| b == 0));
        a.as_mut_bytes()[(5 << 20) - 1] = 7;
        assert_eq!(a.as_bytes()[(5 << 20) - 1], 7);
        assert_eq!(format!("{a:?}"), format!("Anon({})", 5 << 20));
    }

    #[test]
    fn dropped_mappings_are_reused() {
        // (the cache is process-wide: no other test here frees or takes
        // mappings of these sizes)
        let at = |a: &AnonBuf| a.as_bytes().as_ptr() as usize;
        let mut a = AnonBuf::zeroed(40 << 20).unwrap();
        let mut b = AnonBuf::zeroed(48 << 20).unwrap();
        a.as_mut_bytes().fill(9);
        b.as_mut_bytes().fill(9);
        let (pa, pb) = (at(&a), at(&b));
        drop(a);
        drop(b);

        // only the latest is not given to the kernel
        let given = |p: usize| {
            let c = CACHE.lock().unwrap();
            let at = |m: &Spare| p.wrapping_sub(m.map.as_ptr() as usize) < HUGE;
            c.spare.iter().find(|m| at(m)).unwrap().given
        };
        assert!(!cfg!(target_os = "linux") || (given(pa) && !given(pb)));

        // both are kept, and the smallest that fits is taken
        let (a, fresh) = AnonBuf::reuse_or_zeroed(39 << 20).unwrap();
        assert!(!fresh);
        assert_eq!((at(&a), a.len()), (pa, 39 << 20));
        let (b, fresh) = AnonBuf::reuse_or_zeroed(39 << 20).unwrap();
        assert!(!fresh);
        assert_eq!(at(&b), pb);
        let (c, fresh) = AnonBuf::reuse_or_zeroed(39 << 20).unwrap();
        assert!(fresh && at(&c) != pa && at(&c) != pb);
        assert!(c.as_bytes().iter().all(|&x| x == 0), "fresh is zeroed");

        // a much smaller request does not take a large one
        drop(c);
        let (d, fresh) = AnonBuf::reuse_or_zeroed(20 << 20).unwrap();
        assert!(fresh);
        assert_eq!(at(&d) % HUGE, 0);

        // the oldest go when the cache is full, all of them at 0
        set_buffer_cache(100 << 20);
        drop(a);
        drop(b);
        drop(d);
        assert!(CACHE.lock().unwrap().held <= 100 << 20);
        assert_ne!(CACHE.lock().unwrap().spare.len(), 0);
        set_buffer_cache(0);
        assert_eq!(CACHE.lock().unwrap().held, 0);
        drop(AnonBuf::zeroed(5 << 20).unwrap());
        assert_eq!(CACHE.lock().unwrap().spare.len(), 0);
        set_buffer_cache(CACHE_DEFAULT);
    }

    #[test]
    fn an_impossible_size_is_an_error() {
        assert!(AnonBuf::zeroed(usize::MAX - 16).is_err());
    }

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
    fn a_live_mapping_is_registered_until_the_last_handle_drops() {
        let dir = std::env::temp_dir().join(format!("jdai-mmap-live-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("f.bin");
        std::fs::write(&path, b"mapped bytes").unwrap();

        assert!(!is_mapped(&path), "not mapped yet");

        let a = MappedFile::map(&path).unwrap();
        assert!(is_mapped(&path), "the mapping registers the path");

        let b = MappedFile::map(&path).unwrap();
        drop(a);
        assert!(is_mapped(&path), "the second mapping still holds it");
        drop(b);
        assert!(!is_mapped(&path), "the last handle gone: unregistered");

        // the same file through another spelling is the same entry (a symlink
        // needs no privilege on Unix; Windows needs developer mode for one)
        #[cfg(unix)]
        {
            let link = dir.join("link.bin");
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink(&path, &link).unwrap();
            let m = MappedFile::map(&link).unwrap();
            assert!(is_mapped(&path), "the symlink's target is the entry");
            assert!(is_mapped(&link));
            drop(m);
            assert!(!is_mapped(&path));
            std::fs::remove_file(&link).ok();
        }

        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn a_size_beyond_physical_memory_is_refused_before_mapping() {
        let m = physical_memory().expect("sysconf tells the memory on Unix");
        assert!(m >= 64 << 20, "{m} bytes of memory");
        assert!(check_fits_memory(1 << 20).is_ok());
        // macOS would map this much and then kill the process filling it
        let len = usize::try_from(m)
            .unwrap_or(usize::MAX / 2)
            .saturating_add(1);
        assert!(check_fits_memory(len).is_err());
        assert!(AnonBuf::zeroed(len).is_err());
        assert!(AnonBuf::reuse_or_zeroed(len).is_err());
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
