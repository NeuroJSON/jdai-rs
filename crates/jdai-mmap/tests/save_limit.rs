// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! A save that fails half way leaves the old file, and nothing else. In a
//! process of its own: the limit on file sizes holds for all of it.
#![cfg(target_os = "linux")]

#[test]
fn a_save_that_fails_leaves_the_old_file() {
    let d = std::env::temp_dir().join(format!("jdai-save-limit-{}", std::process::id()));
    std::fs::create_dir(&d).unwrap();
    let p = d.join("v");
    jdai_mmap::write_file(&p, &[b"the old file"], 4).unwrap();
    let data = vec![1u8; 20 << 20];

    // SAFETY: plain system calls; the struct passed lives through them, and
    // this is the process's only test.
    let limit = |n: libc::rlim_t| unsafe {
        libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
        let mut r: libc::rlimit = std::mem::zeroed();
        libc::getrlimit(libc::RLIMIT_FSIZE, &mut r);
        r.rlim_cur = n.min(r.rlim_max);
        assert_eq!(libc::setrlimit(libc::RLIMIT_FSIZE, &r), 0);
    };

    for (size, most) in [(300_000, 1 << 16), (data.len(), 1 << 24)] {
        limit(most);
        let r = jdai_mmap::write_file(&p, &[&data[..size]], 4);
        limit(libc::RLIM_INFINITY);
        assert!(r.is_err());
        assert_eq!(std::fs::read(&p).unwrap(), b"the old file");
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1);
    }
    std::fs::remove_dir_all(&d).unwrap();
}
