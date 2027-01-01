// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Writing files whole (port of `fileio.cpp`'s `write_pieces`): over an old
//! file through a new one beside it and a rename, so that a save that fails or
//! is interrupted leaves the old file, and large files on threads.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

/// Write `pieces`, one after another, as the file `path`, with at most
/// `threads` threads.
///
/// A file that is there already is replaced in one step: the bytes go to a new
/// file in its folder, which then takes its name, permissions and owner; a
/// symbolic link stays one. When writing fails, or the process ends half way,
/// the old file is unchanged, and mappings of it ([`MappedFile`]) keep showing
/// its bytes, so the pieces may be views of it. It is written in place
/// instead where a new file would lose something (a file with several names,
/// an access control list, user attributes) or cannot be made (a folder that
/// takes no new files), unless it is mapped in this process. Windows replaces
/// mapped files only.
///
/// [`MappedFile`]: crate::MappedFile
///
/// # Errors
///
/// The I/O errors of creating, writing and renaming the files; a file that may
/// not be written is not replaced either.
pub fn write_file(path: &Path, pieces: &[&[u8]], threads: usize) -> io::Result<()> {
    let old = std::fs::metadata(path)
        .ok()
        .filter(|m| m.is_file() && m.len() > 0);

    #[cfg(unix)]
    if let Some(old) = old {
        // (a file that may not be written stays an error, though it could be
        // replaced)
        drop(OpenOptions::new().write(true).open(path)?);
        let mapped = crate::is_mapped(path);

        if let Ok(target) = path.canonicalize() {
            if mapped || !keeps_more(&target, &old) {
                let r = replace(&target, Some(&old), pieces, threads, mapped)?;
                if r {
                    return Ok(());
                }
            }
        }

        // in place: opening empties the file, and the pieces may be views of
        // it under another of its names
        return put(File::create(path)?, &[&pieces.concat()]);
    } else if threads > 1 && std::fs::symlink_metadata(path).is_err() {
        // a new file: under another name while threads fill it, as no one may
        // shorten a mapped file
        let dir = match path.parent() {
            Some(d) if !d.as_os_str().is_empty() => d,
            _ => Path::new("."),
        };
        let fast = File::open(dir).is_ok_and(|d| fills_faster(&d, total(pieces), threads));

        if fast && replace(path, None, pieces, threads, false)? {
            return Ok(());
        }
    }

    #[cfg(not(unix))]
    if old.is_some() && crate::is_mapped(path) {
        replace(path, old.as_ref(), pieces, threads, true)?;
        return Ok(());
    }

    put(File::create(path)?, pieces)
}

fn total(pieces: &[&[u8]]) -> usize {
    pieces.iter().map(|p| p.len()).sum()
}

/// The pieces, written the usual way.
fn put(f: File, pieces: &[&[u8]]) -> io::Result<()> {
    let mut w = io::BufWriter::with_capacity(1 << 16, f);
    for p in pieces {
        w.write_all(p)?;
    }
    w.flush()
}

/// Write the pieces to a new file beside `target`, then rename it to `target`.
/// `old`: the file there now. `Ok(false)` when the file has to be written in
/// place instead (an error when it `must` not be).
fn replace(
    target: &Path,
    old: Option<&std::fs::Metadata>,
    pieces: &[&[u8]],
    threads: usize,
    must: bool,
) -> io::Result<bool> {
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let cannot = |e: io::Error| if must { Err(e) } else { Ok(false) };
    let mut tries = 0;

    let (tmp, f) = loop {
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut name = target.as_os_str().to_owned();
        name.push(format!(".tmp-{}-{n}", std::process::id()));
        let mut how = OpenOptions::new();
        how.read(true).write(true).create_new(true);
        #[cfg(unix)]
        if old.is_some() {
            // (not readable by others before it has the old permissions)
            std::os::unix::fs::OpenOptionsExt::mode(&mut how, 0o600);
        }
        match how.open(&name) {
            Ok(f) => break (std::path::PathBuf::from(name), f),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists && tries < 100 => tries += 1,
            Err(e) => return cannot(e),
        }
    };

    if let Some(old) = old {
        if let Err(e) = adopt(&f, old) {
            let _ = std::fs::remove_file(&tmp);
            return cannot(e);
        }
    }

    let written = if fills_faster(&f, total(pieces), threads) && fill(&f, pieces, threads) {
        Ok(())
    } else {
        put(f, pieces)
    };
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }

    if let Err(e) = std::fs::rename(&tmp, target) {
        let _ = std::fs::remove_file(&tmp); // (a mount point, a sticky folder)
        return cannot(e);
    }
    Ok(true)
}

/// Give the new file the owner, the group and then the permissions (a change
/// of owner clears some of them) of the old one.
#[cfg(unix)]
fn adopt(f: &File, old: &std::fs::Metadata) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let new = f.metadata()?;
    if new.uid() != old.uid() || new.gid() != old.gid() {
        let uid = (new.uid() != old.uid()).then_some(old.uid());
        std::os::unix::fs::fchown(f, uid, Some(old.gid()))?;
    }
    f.set_permissions(old.permissions())
}

#[cfg(not(unix))]
fn adopt(_f: &File, _old: &std::fs::Metadata) -> io::Result<()> {
    Ok(())
}

/// Whether the file has what a new file in its place would lose: another name,
/// an access control list, user attributes.
#[cfg(unix)]
fn keeps_more(path: &Path, old: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    old.nlink() > 1 || has_attributes(path)
}

#[cfg(target_os = "linux")]
fn has_attributes(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let Ok(name) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    let mut list = [0u8; 4096];
    // SAFETY: `name` is NUL-terminated, and the call writes at most
    // `list.len()` bytes to `list`; both outlive it.
    let n = unsafe { libc::listxattr(name.as_ptr(), list.as_mut_ptr().cast(), list.len()) };
    let Ok(n) = usize::try_from(n) else {
        return io::Error::last_os_error().raw_os_error() == Some(libc::ERANGE);
    };
    list[..n.min(list.len())]
        .split(|&b| b == 0)
        .any(|a| a.starts_with(b"user.") || a == b"system.posix_acl_access")
}

#[cfg(all(unix, not(target_os = "linux")))]
fn has_attributes(_path: &Path) -> bool {
    false
}

/// Whether `n` bytes are written faster by several threads to the file system
/// of `f`. Writes to one file take turns in the kernel, but threads can fill a
/// shared mapping together. That is safe only where `fallocate` sets aside the
/// space (a page with no room left ends the program), and on a RAM disk it is
/// slower.
#[cfg(target_os = "linux")]
fn fills_faster(f: &File, n: usize, threads: usize) -> bool {
    use std::os::fd::AsRawFd;
    if n < 16 << 20 || threads < 2 {
        return false;
    }
    let mut fs = std::mem::MaybeUninit::<libc::statfs>::zeroed();
    // SAFETY: the descriptor is open, and the call fills the struct it is
    // given, which is valid when zeroed (integers only).
    let kind = unsafe {
        if libc::fstatfs(f.as_raw_fd(), fs.as_mut_ptr()) != 0 {
            return false;
        }
        fs.assume_init().f_type
    };
    matches!(kind as u64 & 0xFFFF_FFFF, 0xEF53 | 0x5846_5342) // ext4, XFS
}

#[cfg(not(target_os = "linux"))]
fn fills_faster(_f: &File, _n: usize, _threads: usize) -> bool {
    false
}

/// Fill the new, empty file `f` (open for reading and writing) with the pieces
/// through a shared mapping, on threads; `false`, the file empty again, when it
/// has to be written the usual way.
#[cfg(target_os = "linux")]
fn fill(f: &File, pieces: &[&[u8]], threads: usize) -> bool {
    use std::os::fd::AsRawFd;
    const BLOCK: usize = 1 << 20;
    let n = total(pieces);
    let Ok(len) = libc::off_t::try_from(n) else {
        return false;
    };
    // SAFETY: a system call on an open descriptor; no memory is passed.
    let room = unsafe { libc::fallocate(f.as_raw_fd(), 0, 0, len) } == 0;
    // SAFETY: the file was just created under a name of its own that no other
    // program has reason to open, and is as long as the mapping, its space set
    // aside above: nothing shortens it, and no page lacks room, while the
    // mapping lives, which is until the end of this function.
    let map = room.then(|| unsafe { memmap2::MmapOptions::new().len(n).map_mut(f) });

    let Some(Ok(mut map)) = map else {
        // (should this fail, the file keeps its reserved size, and writing it
        // the usual way covers that)
        let _ = f.set_len(0);
        return false;
    };

    // where each piece starts
    let mut start = Vec::with_capacity(pieces.len());
    let mut at = 0;
    for p in pieces {
        start.push(at);
        at += p.len();
    }

    let blocks = std::sync::Mutex::new(map.chunks_mut(BLOCK).enumerate());
    let work = || loop {
        let next = blocks.lock().unwrap_or_else(|e| e.into_inner()).next();
        let Some((j, mut dst)) = next else { break };
        let mut at = j * BLOCK;
        let mut k = start.partition_point(|&s| s <= at) - 1;
        while !dst.is_empty() {
            let from = &pieces[k][at - start[k]..];
            let m = from.len().min(dst.len());
            let (d, rest) = dst.split_at_mut(m);
            d.copy_from_slice(&from[..m]);
            dst = rest;
            at += m;
            k += 1;
        }
    };
    std::thread::scope(|s| {
        for _ in 1..threads.min(n.div_ceil(BLOCK)) {
            // (no thread to be had: the others do its part)
            if std::thread::Builder::new().spawn_scoped(s, work).is_err() {
                break;
            }
        }
        work();
    });
    true
}

#[cfg(not(target_os = "linux"))]
fn fill(_f: &File, _pieces: &[&[u8]], _threads: usize) -> bool {
    false
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    fn folder(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("jdai-save-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir(&d).unwrap();
        d
    }

    fn files(d: &Path) -> usize {
        std::fs::read_dir(d).unwrap().count()
    }

    #[test]
    fn a_file_is_replaced_by_its_own_views() {
        let d = folder("views");
        let (p, link, hard) = (d.join("v"), d.join("l"), d.join("h"));
        let data: Vec<u8> = (0..300_000u32).map(|k| (k * 7 % 251) as u8).collect();
        for kind in 0..4 {
            // a file; through a symbolic link; a file with a second name; a
            // folder that takes no new files
            for f in [&p, &link, &hard] {
                let _ = std::fs::remove_file(f);
            }
            write_file(&p, &[&data], 4).unwrap();
            std::fs::set_permissions(&p, PermissionsExt::from_mode(0o640)).unwrap();
            match kind {
                1 => std::os::unix::fs::symlink("v", &link).unwrap(),
                2 => std::fs::hard_link(&p, &hard).unwrap(),
                _ => {}
            }
            if kind != 3 {
                let m = crate::MappedFile::map(&p).unwrap();
                let (a, b) = m.as_bytes().split_at(1000);
                let to = if kind == 1 { &link } else { &p };
                write_file(to, &[b, a], 4).unwrap();
                assert_eq!(m.as_bytes(), &data[..]); // the view still shows the old bytes
            } else {
                std::fs::set_permissions(&d, PermissionsExt::from_mode(0o500)).unwrap();
                let r = write_file(&p, &[&data[1000..], &data[..1000]], 4);
                std::fs::set_permissions(&d, PermissionsExt::from_mode(0o700)).unwrap();
                r.unwrap();
            }
            assert!(std::fs::read(&p).unwrap() == [&data[1000..], &data[..1000]].concat());
            let m = std::fs::symlink_metadata(&p).unwrap();
            assert_eq!(m.mode() & 0o777, 0o640);
            if kind == 1 {
                assert!(link.is_symlink());
            }
            assert_eq!(files(&d), if kind == 1 || kind == 2 { 2 } else { 1 });
        }

        // both names of a file that is not mapped go on naming one file
        let _ = std::fs::remove_file(&hard);
        std::fs::hard_link(&p, &hard).unwrap();
        write_file(&p, &[b"new"], 4).unwrap();
        assert_eq!(std::fs::read(&hard).unwrap(), b"new");

        // a file that may not be written is not replaced either
        std::fs::set_permissions(&p, PermissionsExt::from_mode(0o400)).unwrap();
        if OpenOptions::new().write(true).open(&p).is_err() {
            assert!(write_file(&p, &[b"other"], 4).is_err());
            assert_eq!(std::fs::read(&p).unwrap(), b"new");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn threads_write_the_same_file() {
        let d = folder("large");
        let p = d.join("v");
        let data: Vec<u8> = (0..20_000_000u32)
            .map(|k| (k.wrapping_mul(2654435761) >> 24) as u8)
            .collect();
        let pieces: Vec<&[u8]> = vec![
            &data[..9],
            &[],
            &data[9..5_000_000],
            &data[5_000_000..],
            &[],
        ];
        for threads in [1, 4, 4] {
            write_file(&p, &pieces, threads).unwrap();
            assert!(std::fs::read(&p).unwrap() == data);
            assert_eq!(files(&d), 1);
        }

        // the mapping itself, on whatever file system this is
        #[cfg(target_os = "linux")]
        {
            let q = d.join("q");
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&q)
                .unwrap();
            if fill(&f, &pieces, 4) {
                assert!(std::fs::read(&q).unwrap() == data);
            } else {
                assert_eq!(std::fs::metadata(&q).unwrap().len(), 0);
            }
        }
        std::fs::remove_dir_all(&d).unwrap();
    }
}
