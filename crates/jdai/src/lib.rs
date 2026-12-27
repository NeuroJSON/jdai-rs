// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! # jdai-rs
//!
//! A fast, safe Rust port of [jdai](https://github.com/NeuroJSON/jdai): JSON,
//! BJData, UBJSON, MessagePack and YAML with JData annotations, typed N-D
//! arrays, and JSON-Mmap files with partial reads and in-place updates.
//!
//! The compression is in [`jdai_codecs`]; this crate is the value model and the
//! formats built on it.
//!
//! ```
//! use jdai::api::{self, Format, LoadOptions, SaveOptions};
//! use jdai::syntax::zeros;
//! use jdai::jdata;
//!
//! # fn main() -> jdai::Result<()> {
//! let mut doc = jdata!({"name": "scan", "n": 7});
//! doc["image"] = zeros::<f32>(&[64, 64, 8])?; // a typed 64 x 64 x 8 float32 array
//!
//! // BJData with the array compressed by zstd (api::save writes a file, the
//! // format from its name)
//! let mut o = SaveOptions::default();
//! o.format = Format::Bjdata;
//! o.jdata.compression = "zstd".into();
//! let bytes = api::save_bytes(&doc, &o)?;
//!
//! let back = api::load_bytes(&bytes, &LoadOptions::default())?;
//! let name: String = back["name"].get_as()?;
//! assert_eq!(name, "scan");
//! assert_eq!(back, doc);
//! # Ok(())
//! # }
//! ```
//!
//! The [README](https://github.com/NeuroJSON/jdai-rs#readme) covers the rest:
//! the `jdata!` syntax, JSON-Mmap, chunked arrays and the other languages'
//! bindings.

#![deny(missing_docs)]
#![forbid(unsafe_code)]

pub mod api;
pub mod binary_events;
pub mod bjdata;
pub mod bjwrite;
pub mod builder;
pub mod chunks;
pub mod dtype;
pub mod error;
pub mod jdata;
pub mod json;
pub mod json_events;
pub mod mmap;
pub mod msgpack;
pub mod ndops;
pub mod replace;
pub mod ryu;
pub mod stack;
pub mod syntax;
pub mod value;
pub mod yaml;
pub mod yaml_events;

pub use dtype::DType;
pub use error::{Error, Result};
pub use jdai_mmap::set_buffer_cache;
pub use value::{FromValue, Owner, Str, ToValue, Value};
