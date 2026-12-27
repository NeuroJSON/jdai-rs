// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The partial-access operations of the Python module — `jdai.mmap`,
//! `jdai.load_region` and `jdai.update_region` — ported from `jdi`'s
//! `jdai_python.cpp` (`py_mmap`, `py_load_region`, `py_update_region`,
//! `region_bounds`). They read and write one array member of a JSON-Mmap file
//! through its table, decoding only the N-D tiles a region meets.

use jdai::api::{Format, LoadOptions};
use jdai::chunks::ChunkedArray;
use jdai::mmap::{inline_table, MmapTable};
use jdai::value::Owner;
use pyo3::prelude::*;
use pyo3::types::{PySlice, PyTuple};
use pyo3::IntoPyObjectExt;
use std::sync::Arc;

use crate::convert::{jdai_err, py_to_value, value_to_py};
use crate::options::path_arg;

/// The region `idx` (numpy-style: ints and step-1 slices; an int drops its axis)
/// in the array's coordinates: the `[lo, hi)` bounds per axis, the axes the ints
/// drop, and whether the region is "plain" (every axis an int or a step-1 slice,
/// so it can be read tile by tile). C++ `region_bounds`.
#[allow(clippy::type_complexity)]
fn region_bounds(
    idx: &[Bound<'_, PyAny>],
    size: &[u64],
) -> PyResult<(Vec<u64>, Vec<u64>, Vec<usize>, bool)> {
    let mut lo = Vec::new();
    let mut hi = Vec::new();
    let mut drop = Vec::new();
    let mut plain = !size.is_empty() && idx.len() <= size.len();

    for k in 0..size.len() {
        if !plain {
            break;
        }

        let n = size[k] as i64;

        if k >= idx.len() {
            lo.push(0);
            hi.push(size[k]);
        } else if let Ok(sl) = idx[k].cast::<PySlice>() {
            let si = sl.indices(n as isize)?;

            if si.step != 1 {
                plain = false;
                break;
            }

            let a = si.start;
            let b = si.stop;
            lo.push(a.max(0) as u64);
            hi.push(a.max(b).max(0) as u64);
        } else {
            let i0 = idx[k].extract::<i64>()?;
            let i = if i0 < 0 { i0 + n } else { i0 };

            if i < 0 || i >= n {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "index out of range for axis {k}"
                )));
            }

            lo.push(i as u64);
            hi.push((i + 1) as u64);
            drop.push(k);
        }
    }

    if plain && idx.len() > size.len() {
        plain = false;
    }

    Ok((lo, hi, drop, plain))
}

/// The `region` argument as a list of per-axis indices: a tuple's items, or the
/// region itself as the one axis.
fn region_idx<'py>(region: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if let Ok(t) = region.cast::<PyTuple>() {
        return Ok(t.iter().collect());
    }

    Ok(vec![region.clone()])
}

/// Load options for a table/member read: no JData decode (the table and the raw
/// member are data, not annotations yet), the integers as JSON reads them.
fn member_load() -> LoadOptions {
    let mut o = LoadOptions::default();
    o.json.integers = true;
    o.mmap = true;
    o
}

/// The JSON-Mmap table of a file (inline or a `.jmmap`/`.bmmap` sidecar), or
/// `None` when it has none; `scan`: build one from the document's content when
/// it has no table of its own.
#[pyfunction]
#[pyo3(signature = (path, scan=false))]
pub fn mmap(path: &Bound<'_, PyAny>, scan: bool, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
    let p = path_arg(path)?;

    match read_table(&p, scan) {
        Some(t) => Ok(Some(value_to_py(&t.to_value(), py)?)),
        None => Ok(None),
    }
}

/// The table of a file: its inline table, else a sidecar, else (with `scan`) one
/// built from its content. C++ `py_mmap`'s `read_mmap` + `scan_mmap`.
fn read_table(p: &str, scan: bool) -> Option<MmapTable> {
    let bytes = std::fs::read(p).ok()?;
    let f = {
        let f = jdai::api::format_of_path(p);
        if f == Format::Auto {
            jdai::api::format_of_bytes(&bytes)
        } else {
            f
        }
    };
    let json = matches!(f, Format::Json | Format::Yaml);

    // the inline table at the start of the file
    {
        let owner = Arc::new(Owner::owned(bytes.clone()));
        let mut t = MmapTable::default();
        let mut docbase = 0;

        if inline_table(
            &bytes,
            json,
            &mut t,
            &mut docbase,
            None,
            Some(owner),
            &mut None,
        )
        .is_ok()
        {
            return Some(t);
        }
    }

    // a standalone table next to the data: data.json.jmmap, data.bjd.bmmap
    for (ext, sjson) in [(".jmmap", true), (".bmmap", false)] {
        let side = format!("{p}{ext}");
        let Ok(sb) = std::fs::read(&side) else {
            continue;
        };

        // a sidecar whose first byte is '[' but whose second is not is JSON text
        let sj = if !sb.is_empty() && sb[0] == b'[' && sb.len() > 1 && sb[1] != b'[' {
            true
        } else {
            sjson
        };

        let v = if sj {
            jdai::api::load_bytes(&sb, &member_load()).ok()
        } else {
            jdai::bjdata::parse_at(&sb, &jdai::bjdata::ReadOptions::default())
                .ok()
                .map(|(v, _)| v)
        };

        if let Some(v) = v {
            if let Some(t) = MmapTable::from_value(&v) {
                return Some(t);
            }
        }
    }

    if !scan {
        return None;
    }

    // scan: a table built from the document's content — a locator for every
    // root, member and untyped-array item (the C++ `scan_mmap`). A file that
    // is not a document of its format is a miss, as everywhere in this binding.
    if let Ok(t) = jdai::mmap::scan_mmap(&bytes, json, f == Format::Ubjson) {
        return Some(t);
    }

    None
}

/// A region of one array member, numpy-style (ints and step-1 slices; an int
/// drops its axis): through the file's JSON-Mmap table, decoding only the tiles
/// of a chunked array the region meets; other arrays are decoded whole and
/// indexed. C++ `py_load_region`.
#[pyfunction]
#[pyo3(signature = (path, key, region, order="keep"))]
pub fn load_region(
    path: &Bound<'_, PyAny>,
    key: &str,
    region: &Bound<'_, PyAny>,
    order: &str,
    py: Python<'_>,
) -> PyResult<Py<PyAny>> {
    let p = path_arg(path)?;
    let idx = region_idx(region)?;

    let mut o = member_load();
    o.format = Format::Auto;
    o.decode = false;
    o.jdata.order = crate::options::order_mode(order)?;
    o.binary.soa_columns = false;
    o.keys = vec![key.to_string()];

    // an array in N-D tiles, found through the table: only the chunks the
    // region meets are read
    let mut ca = ChunkedArray::default();
    let tiled = ca.open(&p, key, &o).map_err(jdai_err)?;

    let mut size: Vec<u64> = Vec::new();
    let mut m: Option<jdai::value::Value> = None;

    if tiled {
        size = ca.size().to_vec();
    } else {
        let v = jdai::api::load(&p, &o).map_err(jdai_err)?;

        if !v.is_object() || v.get(key).is_none() {
            return Err(pyo3::exceptions::PyKeyError::new_err(key.to_string()));
        }

        let member = v.get(key).cloned();
        let d = jdai::jdata::DecodeOptions::default();

        // the array's size from its _ArraySize_ annotation, when it has one
        if let Some(sz) = jdai::jdata::jdata_field(member.as_ref().unwrap(), "_ArraySize_") {
            if let Ok(s) = jdai::jdata::decode(sz, &d) {
                if let Some(items) = s.items_ref() {
                    for x in items {
                        if let Ok(n) = x.as_u64() {
                            size.push(n);
                        }
                    }
                }
            }
        }

        m = member;
    }

    let (lo, hi, drop, plain) = region_bounds(&idx, &size)?;
    let mut done = false;
    let mut r = jdai::value::Value::Null;

    if plain {
        if tiled {
            r = ca.read(&lo, &hi).map_err(jdai_err)?;
            done = true;
        } else if let Some(member) = m.as_ref() {
            let d = jdai::jdata::DecodeOptions::default();

            if let Some(part) =
                jdai::jdata::decode_region(member, &lo, &hi, &d, None).map_err(jdai_err)?
            {
                r = part;
                done = true;
            }
        }
    }

    if !done {
        // not stored in tiles (or a stepped region): the whole array, indexed
        // by numpy
        let mut member = m.clone();

        if member.is_none() {
            let v = jdai::api::load(&p, &o).map_err(jdai_err)?;
            member = v.get(key).cloned();

            if member.is_none() {
                return Err(jdai_err(jdai::error::Error::bad(
                    "jdai: the member disappeared",
                )));
            }
        }

        let d = jdai::jdata::DecodeOptions::default();
        let whole = jdai::jdata::decode(member.as_ref().unwrap(), &d).map_err(jdai_err)?;
        let a = value_to_py(&whole, py)?.into_bound(py);
        let keytuple = PyTuple::new(py, idx.iter().cloned())?;

        return a.get_item(keytuple)?.into_py_any(py);
    }

    let a = value_to_py(&r, py)?.into_bound(py);

    if !drop.is_empty() {
        let ax = PyTuple::new(py, drop.iter().map(|&k| k as isize))?;
        let sq = a.getattr("squeeze")?;

        return sq.call1((ax,))?.into_py_any(py);
    }

    a.into_py_any(py)
}

/// Write values into a region of an array member stored in N-D tiles: only the
/// tiles the region meets are decoded, changed and rewritten, each in its slot;
/// when one no longer fits, the member is rewritten whole with the same layout.
/// Returns whether the update was done in place. C++ `py_update_region`.
#[pyfunction]
#[pyo3(signature = (path, key, region, values, constants=false, repack=0.0))]
pub fn update_region(
    path: &Bound<'_, PyAny>,
    key: &str,
    region: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    constants: bool,
    repack: f64,
    py: Python<'_>,
) -> PyResult<Py<PyAny>> {
    let inplace = update_region_once(path, key, region, values, constants, py)?;
    let done = inplace.extract::<bool>(py)?;

    if !done && repack > 0.0 {
        let p = path_arg(path)?;

        if jdai::api::moved_fraction(&p).map_err(jdai_err)? > repack {
            jdai::api::repack(&p, "", 16).map_err(jdai_err)?;
        }
    }

    Ok(inplace)
}

/// The body of [`update_region`], as C++ `py_update_region_once`.
/// The region `[lo, hi)` as a numpy subscript into an array that starts at
/// `origin`: a slice per dimension, an int where the region dropped it (so
/// values broadcast as for `v[region] = values`).
fn subscript<'py>(
    lo: &[u64],
    hi: &[u64],
    drop: &[usize],
    origin: &[u64],
    py: Python<'py>,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut sub: Vec<Py<PyAny>> = Vec::with_capacity(lo.len());
    let mut di = 0;

    for k in 0..lo.len() {
        if di < drop.len() && drop[di] == k {
            sub.push(((lo[k] - origin[k]) as isize).into_py_any(py)?);
            di += 1;
        } else {
            sub.push(
                PySlice::new(
                    py,
                    (lo[k] - origin[k]) as isize,
                    (hi[k] - origin[k]) as isize,
                    1,
                )
                .into_any()
                .unbind(),
            );
        }
    }

    PyTuple::new(py, sub)
}

#[allow(clippy::field_reassign_with_default)]
fn update_region_once(
    path: &Bound<'_, PyAny>,
    key: &str,
    region: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    constants: bool,
    py: Python<'_>,
) -> PyResult<Py<PyAny>> {
    let p = path_arg(path)?;
    let idx = region_idx(region)?;

    let mut o = member_load();
    o.format = Format::Auto;
    o.decode = false;
    o.jdata.order = crate::options::order_mode("keep")?;
    o.binary.soa_columns = false;
    o.keys = vec![key.to_string()];

    let mut ca = ChunkedArray::default();
    let tiled = ca.open(&p, key, &o).map_err(jdai_err)?;

    if !tiled {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{key} is not an array stored in N-D tiles (save it with chunks=[...]); use jdai.update"
        )));
    }

    let (lo, hi, drop, plain) = region_bounds(&idx, ca.size())?;

    if !plain {
        return Err(pyo3::exceptions::PyIndexError::new_err(
            "update_region takes ints and step-1 slices",
        ));
    }

    for k in 0..lo.len() {
        if hi[k] <= lo[k] {
            return true.into_py_any(py); // an empty region: nothing to write
        }
    }

    let mut eo = ca.layout();
    eo.chunk_constants = constants;
    let (blo, bhi) = ca.tile_box(&lo, &hi);
    let boxv = ca.read(&blo, &bhi).map_err(jdai_err)?;
    let boxpy = value_to_py(&boxv, py)?.into_bound(py);

    boxpy.set_item(subscript(&lo, &hi, &drop, &blo, py)?, values.clone())?;

    let nb = py_to_value(&boxpy, py)?;
    let inplace = if let Some(nd) = nb.ndarray_ref() {
        let nd = nd.clone();
        ca.write_tiles(&blo, &nd, &eo).map_err(jdai_err)?.0
    } else {
        false
    };

    if inplace {
        return true.into_py_any(py);
    }

    // a chunk outgrew its slot: the whole array, rewritten with the same layout
    let mut again = ChunkedArray::default();

    if !again.open(&p, key, &o).map_err(jdai_err)? {
        return Err(jdai_err(jdai::error::Error::bad(
            "jdai: the member changed during the update",
        )));
    }

    let zero = vec![0u64; again.size().len()];
    let whole = again.read(&zero, again.size()).map_err(jdai_err)?;
    let a = value_to_py(&whole, py)?.into_bound(py);
    let zero = vec![0u64; lo.len()];
    a.set_item(subscript(&lo, &hi, &drop, &zero, py)?, values.clone())?;

    let chunk_index = eo.chunk_index;
    let mut so = jdai::api::SaveOptions::default();
    so.jdata = eo;
    so.jdata.compress_min = 0;
    so.jdata.annotate_nd = false;
    so.jdata.keep_order = true;
    so.binary.chunk_slack = if chunk_index { 16 } else { 0 };
    let nv = py_to_value(&a, py)?;
    jdai::api::update(&p, key, &nv, &so).map_err(jdai_err)?;

    false.into_py_any(py)
}
