# jdai-mmap

File mapping, foreign memory and large buffers for [jdai-rs](https://github.com/NeuroJSON/jdai-rs),
a Rust port of the C++ library [jdai](https://github.com/NeuroJSON/jdai).

This crate is the one home of the `unsafe` that jdai's memory needs: a mapped file (`MappedFile`),
memory another library allocated, such as a DLPack tensor (`ForeignOwner`), and the memory of large
arrays (`AnonBuf`), which is kept for the next ones when freed, up to 256 MiB
(`set_buffer_cache`). Keeping them here lets `jdai` and `jdai-codecs` forbid `unsafe` code and reach
such memory only through this crate's safe API. jdai's JSON-Mmap reads and zero-copy loads go
through it.

It is a building block of [jdai](https://crates.io/crates/jdai); use that crate rather than this
one directly. License: BSD-3-Clause or GPL-3.0-or-later.
