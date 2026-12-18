// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The bridge between jdai's [`Value`] tree and Python objects: every value
//! goes out as the Python it reads as (null, bool, int, float, str, list, dict,
//! a numpy array for a typed N-D array, an [`Extension`](crate::Extension), or a
//! `decimal.Decimal` for a big number) and comes back the same way.
//!
//! This mirrors `jdi/bindings/python/jdai_python.cpp`'s `ToPython` /
//! `FromPython`. jdai keeps its array bytes little-endian, so a numpy dtype of
//! the matching element type reads them in place; a 1-D `byte`/`char` array is
//! the exception, becoming Python `bytes` / `str` as jdai intends.

use jdai::dtype::DType;
use jdai::value::{Key, Kind, NdArray, Order, Value};
use numpy::npyffi::{
    flags::{NPY_ARRAY_OWNDATA, NPY_ARRAY_WRITEABLE},
    types::npy_intp,
    NpyTypes, PyArrayObject, PY_ARRAY_API,
};
use numpy::{PyArrayDescrMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyCapsule, PyDict, PyString};
use std::os::raw::{c_int, c_void};
use std::ptr;

/// The deepest nesting [`value_to_py`] / [`py_to_value`] walk before giving up
/// (a cyclic Python container would otherwise loop forever), as the C++ `kMaxDepth`.
const MAX_DEPTH: usize = 1024;

// ----------------------------------------------------------------------
// element types
// ----------------------------------------------------------------------

/// numpy's dtype for a jdai element type: the format string, little-endian like
/// jdai's own bytes (`S1` for a char, which becomes Python `str`).
fn numpy_dtype(dtype: DType, complex: bool) -> &'static str {
    if complex {
        // numpy has no complex half; jdai widens it to complex64 (below)
        return match dtype {
            DType::Half | DType::Single => "<c8",
            _ => "<c16",
        };
    }

    match dtype {
        DType::Int8 => "<i1",
        DType::UInt8 | DType::Byte => "u1",
        DType::Int16 => "<i2",
        DType::UInt16 => "<u2",
        DType::Int32 => "<i4",
        DType::UInt32 => "<u4",
        DType::Int64 => "<i8",
        DType::UInt64 => "<u8",
        DType::Half => "<f2",
        DType::Single => "<f4",
        DType::Double => "<f8",
        DType::Bool => "?",
        DType::Char => "S1",
    }
}

/// jdai's element type for a numpy dtype's kind letter and item size, or `None`
/// when jdai has none (a string, an object, an odd width). A complex kind (`c`)
/// sets the second bool; the element type is the float underneath.
fn jdai_dtype(kind: u8, itemsize: usize) -> Option<(DType, bool)> {
    let d = match kind {
        b'b' => DType::Bool,
        b'i' => match itemsize {
            1 => DType::Int8,
            2 => DType::Int16,
            4 => DType::Int32,
            8 => DType::Int64,
            _ => return None,
        },
        b'u' => match itemsize {
            1 => DType::UInt8,
            2 => DType::UInt16,
            4 => DType::UInt32,
            8 => DType::UInt64,
            _ => return None,
        },
        b'f' => match itemsize {
            2 => DType::Half,
            4 => DType::Single,
            8 => DType::Double,
            _ => return None,
        },
        b'c' => match itemsize {
            8 => DType::Single,
            16 => DType::Double,
            _ => return None,
        },
        _ => return None,
    };

    Some((d, kind == b'c'))
}

// ----------------------------------------------------------------------
// jdai values to Python
// ----------------------------------------------------------------------

/// The string cache of one conversion: copies of a Value share their
/// string's storage, so a list made of the same few strings (an enumeration
/// read back) gets the same few str objects. The cache is keyed by the
/// string's address and holds the `Arc` with it, so an address cannot be
/// reused by another string while its entry stands (the C++ `ToPython`'s
/// `string` cache, which keeps its entries for the converter's life).
type StrCache = std::collections::HashMap<usize, (std::sync::Arc<[u8]>, PyObject)>;

/// A jdai value as the Python object it reads as.
pub fn value_to_py(v: &Value, py: Python<'_>) -> PyResult<PyObject> {
    convert(v, py, 0, &mut std::collections::HashMap::new())
}

/// [`convert_here`], deep values on a new stack segment when the thread's runs
/// low (a Python thread may have 512 KiB or less; see `jdai::stack`).
fn convert(v: &Value, py: Python<'_>, depth: usize, cache: &mut StrCache) -> PyResult<PyObject> {
    jdai::stack::guard_deep(depth, || convert_here(v, py, depth, cache))
}

fn convert_here(
    v: &Value,
    py: Python<'_>,
    depth: usize,
    cache: &mut StrCache,
) -> PyResult<PyObject> {
    if depth > MAX_DEPTH {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "jdai: nesting deeper than 1024 (a circular reference?)",
        ));
    }

    let out = match v.kind() {
        Kind::Null => py.None(),
        Kind::Bool => v.as_bool().map_err(jdai_err)?.into_py(py),
        Kind::Number => {
            if v.is_integer() {
                if v.is_unsigned() {
                    v.as_u64().map_err(jdai_err)?.into_py(py)
                } else {
                    v.as_i64().map_err(jdai_err)?.into_py(py)
                }
            } else {
                v.as_double().map_err(jdai_err)?.into_py(py)
            }
        }
        Kind::String => {
            if let Value::String(s) = v {
                interned_str(s, py, cache)?.into_any().unbind()
            } else {
                decode_surrogateescape(v.as_bytes().map_err(jdai_err)?, py)?
                    .into_any()
                    .unbind()
            }
        }
        Kind::BigNum => bignum_to_py(v, py)?,
        Kind::Array => {
            let list = pyo3::types::PyList::empty_bound(py);
            for item in v.as_array().map_err(jdai_err)? {
                list.append(convert(item, py, depth + 1, cache)?)?;
            }
            list.into_any().unbind()
        }
        Kind::Object => {
            let dict = PyDict::new_bound(py);
            for (k, val) in v.as_object().map_err(jdai_err)? {
                // the key's bytes decode with surrogateescape, the mirror of
                // the str -> bytes encoding on the way in
                let key = decode_surrogateescape(k.as_bytes(), py)?;
                dict.set_item(key, convert(val, py, depth + 1, cache)?)?;
            }
            dict.into_any().unbind()
        }
        Kind::Nd => {
            // the Arc, when the value holds one: a shared numpy view keeps
            // it in a capsule, so jdai's bytes outlive the value tree (the
            // C++ binding keeps the buffer's owner that way)
            let keep = match v {
                Value::Nd(a) => Some(std::sync::Arc::clone(a)),
                _ => None,
            };
            ndarray_to_py(v.as_ndarray().map_err(jdai_err)?, py, keep.as_ref())?.unbind()
        }
        Kind::Ext => {
            let e = v.as_extension().map_err(jdai_err)?;
            crate::Extension::from_jdai(e).into_py(py)
        }
    };

    Ok(out)
}

/// Raw bytes as a Python `str` with the `surrogateescape` error handler: bytes
/// that are not UTF-8 become the surrogate escapes U+DC80..U+DCFF, which
/// encode back to the same bytes, so a string jdai read out of a file round
/// trips exactly (as the C++ binding's does).
pub(crate) fn decode_surrogateescape<'py>(
    b: &[u8],
    py: Python<'py>,
) -> PyResult<Bound<'py, PyString>> {
    let errors = std::ffi::CString::new("surrogateescape")
        .map_err(|_| pyo3::exceptions::PyUnicodeError::new_err("jdai: a bad errors handler"))?;
    // SAFETY: `b` is live for the call and `PyUnicode_DecodeUTF8` reads only
    // its `length` bytes; it returns a new reference to a str, which
    // `from_owned_ptr` takes ownership of below.
    let obj = unsafe {
        pyo3::ffi::PyUnicode_DecodeUTF8(
            b.as_ptr() as *const std::ffi::c_char,
            b.len() as pyo3::ffi::Py_ssize_t,
            errors.as_ptr(),
        )
    };
    if obj.is_null() {
        return Err(pyo3::exceptions::PyUnicodeError::new_err(
            "jdai: the string could not be decoded",
        ));
    }
    // SAFETY: obj is a new reference to the str PyUnicode_DecodeUTF8 made.
    let bound: Bound<'py, PyAny> = unsafe { Bound::from_owned_ptr(py, obj) };
    bound
        .downcast_into::<PyString>()
        .map_err(|_| pyo3::exceptions::PyUnicodeError::new_err("jdai: not a string"))
}

/// A Python `str` as bytes with the `surrogateescape` error handler: a lone
/// surrogate escape (U+DC80..U+DCFF — a byte that was not UTF-8 when it was
/// read) goes back to that same byte, so the round trip is exact (as the C++
/// binding's does). Ordinary text encodes as its UTF-8.
pub(crate) fn encode_surrogateescape(s: &Bound<'_, PyString>) -> PyResult<Vec<u8>> {
    let py = s.py();
    let encoding = std::ffi::CString::new("utf-8")
        .map_err(|_| pyo3::exceptions::PyUnicodeError::new_err("jdai: a bad encoding"))?;
    let errors = std::ffi::CString::new("surrogateescape")
        .map_err(|_| pyo3::exceptions::PyUnicodeError::new_err("jdai: a bad errors handler"))?;
    // SAFETY: `s` is a live str; PyUnicode_AsEncodedString returns a new
    // reference to a bytes object, which `from_owned_ptr` takes ownership of.
    let obj = unsafe {
        pyo3::ffi::PyUnicode_AsEncodedString(s.as_ptr(), encoding.as_ptr(), errors.as_ptr())
    };
    if obj.is_null() {
        return Err(pyo3::exceptions::PyUnicodeError::new_err(
            "jdai: the string could not be encoded",
        ));
    }
    // SAFETY: obj is a new reference to the bytes object the call above made.
    let bound: Bound<'_, PyAny> = unsafe { Bound::from_owned_ptr(py, obj) };
    let bytes = bound
        .downcast_into::<PyBytes>()
        .map_err(|_| pyo3::exceptions::PyUnicodeError::new_err("jdai: not bytes"))?;
    Ok(bytes.as_bytes().to_vec())
}

/// A string as the Python `str` of its bytes: the same `Arc<[u8]>` gives the
/// same object within one conversion, so an enumeration read back holds its
/// keys once each (as the C++ binding's cache does). The bytes are decoded with
/// `surrogateescape`, so bytes that are not UTF-8 survive the round trip.
fn interned_str<'py>(
    s: &std::sync::Arc<[u8]>,
    py: Python<'py>,
    cache: &mut StrCache,
) -> PyResult<Bound<'py, PyString>> {
    let key = std::sync::Arc::as_ptr(s) as *const u8 as usize;

    if let Some((_, o)) = cache.get(&key) {
        let b: Bound<'_, PyAny> = o.bind(py).clone();
        return b.downcast_into::<PyString>().map_err(|_| {
            pyo3::exceptions::PyRuntimeError::new_err("jdai: the string cache lost its object")
        });
    }

    let ps = decode_surrogateescape(s, py)?;
    cache.insert(key, (s.clone(), ps.clone().into_any().unbind()));
    Ok(ps)
}

/// A big number (or a JData byte stream) as a Python `int` when it is a whole
/// number, else a `decimal.Decimal`, as the C++ `bignum` does.
fn bignum_to_py(v: &Value, py: Python<'_>) -> PyResult<PyObject> {
    let bytes = v.as_bytes().map_err(jdai_err)?;
    let s = std::str::from_utf8(bytes).unwrap_or("");
    let whole = !s.is_empty()
        && s.chars()
            .enumerate()
            .all(|(k, c)| c.is_ascii_digit() || (k == 0 && (c == '-' || c == '+')));

    if whole {
        // Python's int() parses a decimal string of any size
        let int_type = py.import_bound("builtins")?.getattr("int")?;
        Ok(int_type.call1((s,))?.into())
    } else {
        let decimal = py.import_bound("decimal")?.getattr("Decimal")?;
        Ok(decimal.call1((s,))?.into())
    }
}

/// A typed N-D array as a numpy array — or, for a 1-D `byte`/`char` array, the
/// Python `bytes` / `str` it holds.
/// The size at or below which a conversion copies into numpy's own memory
/// instead of sharing jdai's buffer with a capsule: the C++ binding's 64 KiB
/// rule, a capsule round trip costing more than the copy for a small array.
const SHARE_MIN: usize = 64 << 10;

fn ndarray_to_py<'py>(
    a: &NdArray,
    py: Python<'py>,
    keep: Option<&std::sync::Arc<NdArray>>,
) -> PyResult<Bound<'py, PyAny>> {
    // a 1-D byte or char array is text/binary, not a numeric array
    if (a.dtype == DType::Byte || a.dtype == DType::Char) && a.dims.len() == 1 && !a.complex {
        if a.dtype == DType::Byte {
            return Ok(pyo3::types::PyBytes::new_bound(py, a.bytes()).into_any());
        }

        return Ok(
            PyString::new_bound(py, std::str::from_utf8(a.bytes()).unwrap_or("\u{fffd}"))
                .into_any(),
        );
    }

    // a complex half has no numpy dtype: jdai's interleaved halves widen to
    // complex64 (two floats per element), as the C++ binding does
    if a.dtype == DType::Half && a.complex {
        return half_complex_to_numpy(a, py);
    }

    let nd = a.dims.len();
    let format = numpy_dtype(a.dtype, a.complex);
    let descr = numpy::PyArrayDescr::new_bound(py, format)?;
    let es = (a.dtype.size() * if a.complex { 2 } else { 1 }) as npy_intp;

    // the shape and the strides, in numpy's elements: jdai keeps the bytes in
    // the array's own order, row-major being C-contiguous and column-major F
    let mut dims: Vec<npy_intp> = a.dims.iter().map(|&d| d as npy_intp).collect();
    let mut strides: Vec<npy_intp> = vec![0; nd];
    let mut step = es;
    if a.order == Order::RowMajor {
        for k in (0..nd).rev() {
            strides[k] = step;
            step *= std::cmp::max(dims[k], 1);
        }
    } else {
        for k in 0..nd {
            strides[k] = step;
            step *= std::cmp::max(dims[k], 1);
        }
    }

    let n = a.nbytes();

    // A large array is a view of jdai's own bytes: the numpy array wraps the
    // buffer and a capsule holds a handle to whatever owns it, so the memory
    // outlives the value tree (the C++ binding's rule: share above 64 KiB; a
    // buffer that is a view of a file or foreign bytes is always shared, the
    // caller having asked for zero copy). A write through a view of the
    // private file mapping copies its page instead of touching the file; a
    // write through a view of jdai's own buffer changes the array the value
    // still holds, as the C++ view does.
    let (data, flags, owner): (*mut c_void, c_int, Option<Bound<'py, PyCapsule>>) = match &a.buf {
        jdai::value::Buffer::View { owner, off, len } if *len > 0 => (
            // the view's range is inside the owner's bytes by its
            // invariant; the slice index checks it anyway
            owner.bytes()[*off..*off + *len].as_ptr() as *mut c_void,
            NPY_ARRAY_WRITEABLE,
            Some(PyCapsule::new_bound(
                py,
                std::sync::Arc::clone(owner),
                Some(std::ffi::CString::new("jdai.owner").unwrap()),
            )?),
        ),
        jdai::value::Buffer::Owned(_) | jdai::value::Buffer::Large(_) if n > SHARE_MIN => {
            let k = keep.ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    "jdai: no handle to the array's bytes to keep them alive",
                )
            })?;
            (
                a.bytes().as_ptr() as *mut c_void,
                NPY_ARRAY_WRITEABLE,
                Some(PyCapsule::new_bound(
                    py,
                    std::sync::Arc::clone(k),
                    Some(std::ffi::CString::new("jdai.array").unwrap()),
                )?),
            )
        }
        // small or empty: numpy's own memory, copied into
        _ => (
            ptr::null_mut(),
            NPY_ARRAY_WRITEABLE | NPY_ARRAY_OWNDATA,
            None,
        ),
    };

    // SAFETY: the descr, dims and strides are live for the call; `data` is
    // either null (numpy allocates the storage, OWNDATA) or jdai's bytes,
    // held alive by the capsule set as the array's base just below.
    let obj = unsafe {
        let arr_type = PY_ARRAY_API.get_type_object(py, NpyTypes::PyArray_Type);
        PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            arr_type,
            descr.as_dtype_ptr(),
            nd as c_int,
            dims.as_mut_ptr(),
            strides.as_mut_ptr(),
            data,
            flags,
            ptr::null_mut(),
        )
    };
    if obj.is_null() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "jdai: could not create the numpy array",
        ));
    }

    if let Some(cap) = owner {
        // The capsule is the array's base: it keeps jdai's bytes alive for as
        // long as the array lives, and drops them after. PyArray_SetBaseObject
        // takes no reference of its own (numpy 2.x also ignores the base-object
        // parameter of PyArray_NewFromDescr), so hold one here — the same
        // inc_ref pybind11's array constructor does.
        unsafe {
            pyo3::ffi::Py_INCREF(cap.as_ptr());
            PY_ARRAY_API.PyArray_SetBaseObject(py, obj as *mut PyArrayObject, cap.as_ptr());
        }
    } else {
        // SAFETY: obj is a live PyArrayObject numpy just allocated with room
        // for numel * es bytes; copy jdai's bytes into it.
        unsafe {
            let arr = &*(obj as *mut PyArrayObject);
            if n > 0 {
                ptr::copy_nonoverlapping(a.bytes().as_ptr(), arr.data as *mut u8, n);
            }
        }
    }

    // PyArray_NewFromDescr does not keep the dtype alive past the call, and the
    // `descr` bound below is dropped at the end of this function; hold one more
    // reference so the dtype outlives it. (jdai's element types are numpy's
    // builtin singletons, which numpy keeps alive regardless, so this never
    // leaks anything that matters.)
    unsafe {
        pyo3::ffi::Py_INCREF(descr.as_dtype_ptr() as *mut pyo3::ffi::PyObject);
    }

    // SAFETY: obj is a live Python object owned by this scope.
    Ok(unsafe { Bound::from_owned_ptr(py, obj) })
}

/// A complex-half array: jdai's interleaved `(half, half)` pairs widen to
/// numpy `complex64` (`(float32, float32)`), as the C++ binding does.
fn half_complex_to_numpy<'py>(a: &NdArray, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    let nd = a.dims.len();
    let n = a.numel();
    let bytes = a.bytes();

    // widen each (half, half) pair to (f32, f32)
    let mut widened: Vec<f32> = Vec::with_capacity(n * 2);
    for k in 0..n {
        let re = u16::from_le_bytes([bytes[k * 4], bytes[k * 4 + 1]]);
        let im = u16::from_le_bytes([bytes[k * 4 + 2], bytes[k * 4 + 3]]);
        widened.push(jdai::dtype::half_to_f32(re));
        widened.push(jdai::dtype::half_to_f32(im));
    }

    let descr = numpy::PyArrayDescr::new_bound(py, "<c8")?;
    let mut dims: Vec<npy_intp> = a.dims.iter().map(|&d| d as npy_intp).collect();
    let mut strides: Vec<npy_intp> = vec![0; nd];
    let mut step: npy_intp = 8; // complex64: two f32
    if a.order == Order::RowMajor {
        for k in (0..nd).rev() {
            strides[k] = step;
            step *= std::cmp::max(dims[k], 1);
        }
    } else {
        for k in 0..nd {
            strides[k] = step;
            step *= std::cmp::max(dims[k], 1);
        }
    }

    // SAFETY: a null data pointer makes numpy allocate (and own) the array's
    // memory; the widened pairs are copied into it below. (Passing `widened`
    // itself wrapped a buffer freed on return: PyArray_NewFromDescr neither
    // copies for ENSURECOPY nor keeps OWNDATA for memory it is given.) The
    // descr, dims and strides are live.
    let obj = unsafe {
        let arr_type = PY_ARRAY_API.get_type_object(py, NpyTypes::PyArray_Type);
        PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            arr_type,
            descr.as_dtype_ptr(),
            nd as c_int,
            dims.as_mut_ptr(),
            strides.as_mut_ptr(),
            ptr::null_mut(),
            NPY_ARRAY_WRITEABLE,
            ptr::null_mut(),
        )
    };
    if obj.is_null() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "jdai: could not create the numpy array",
        ));
    }
    // SAFETY: the new array holds n complex64 values (2n f32) in the layout of
    // the strides given, the same layout `widened` has.
    unsafe {
        let data = (*(obj as *mut numpy::npyffi::PyArrayObject)).data as *mut f32;
        ptr::copy_nonoverlapping(widened.as_ptr(), data, n * 2);
    }

    // as in ndarray_to_py: hold the dtype past the `descr` bound's drop
    unsafe {
        pyo3::ffi::Py_INCREF(descr.as_dtype_ptr() as *mut pyo3::ffi::PyObject);
    }

    // SAFETY: obj is a live Python object owned by this scope.
    Ok(unsafe { Bound::from_owned_ptr(py, obj) })
}

// ----------------------------------------------------------------------
// Python to jdai values
// ----------------------------------------------------------------------

/// A Python object as a jdai value: None, bool, int, float, str, list/tuple,
/// dict, a numpy array (or anything with `__array__` / the buffer protocol) as
/// a typed N-D array, or an [`Extension`](crate::Extension).
pub fn py_to_value(ob: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Value> {
    from_py(ob, py, 0)
}

/// A dict key as jdai's member name, as JSON does and the C++ binding's
/// `key()`: a str keeps its bytes (surrogateescape, the mirror of the decode
/// on the way out), a bool becomes "true"/"false", None "null", and an int or
/// float Python's `str()` of it.
fn key_to_key(ob: &Bound<'_, PyAny>) -> PyResult<Key> {
    if let Ok(s) = ob.downcast::<PyString>() {
        return Ok(Key::from(encode_surrogateescape(s)?));
    }

    if let Ok(b) = ob.downcast::<pyo3::types::PyBool>() {
        return Ok(Key::from(if b.is_true() { "true" } else { "false" }));
    }

    if ob.is_none() {
        return Ok(Key::from("null"));
    }

    if ob.downcast::<pyo3::types::PyInt>().is_ok() || ob.extract::<f64>().is_ok() {
        return Ok(Key::from(ob.str()?.to_str()?));
    }

    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "dict keys must be str, int, float, bool or None, not {}",
        ob.get_type().name()?.to_str()?
    )))
}

/// [`from_py_here`], deep objects on a new stack segment when the thread's
/// runs low.
fn from_py(ob: &Bound<'_, PyAny>, py: Python<'_>, depth: usize) -> PyResult<Value> {
    jdai::stack::guard_deep(depth, || from_py_here(ob, py, depth))
}

fn from_py_here(ob: &Bound<'_, PyAny>, py: Python<'_>, depth: usize) -> PyResult<Value> {
    if depth > MAX_DEPTH {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "jdai: nesting deeper than 1024 (a circular reference?)",
        ));
    }

    if ob.is_none() {
        return Ok(Value::Null);
    }

    // bool (before int: a bool is an int in Python)
    if let Ok(b) = ob.downcast::<pyo3::types::PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }

    // str. jdai stores text as the bytes it was given: a Python str is encoded
    // with `surrogateescape`, so a lone surrogate (bytes that were not UTF-8,
    // which the C++ binding keeps the same way) goes back to those bytes and
    // the round trip is exact.
    if let Ok(s) = ob.downcast::<PyString>() {
        return Ok(Value::string_bytes(encode_surrogateescape(s)?));
    }

    // an Extension (our own class)
    if let Ok(e) = ob.extract::<crate::Extension>() {
        return Ok(Value::extension(e.type_id, e.data));
    }

    // a numpy array, before the int/float below: a numpy scalar (np.int16(-3),
    // np.uint64(...), np.bool_(...)) extracts as an f64, which would lose its
    // type, so the array path — which keeps the dtype — comes first. A numpy
    // scalar is no ndarray, so anything with __array__ (a numpy scalar, a
    // PyTorch/JAX/CuPy tensor on the host, ...) goes through asarray here too.
    if let Ok(arr) = ob.downcast::<numpy::PyUntypedArray>() {
        return ndarray_to_value(arr, py, depth);
    }

    // objects that offer __dlpack__ (PyTorch, JAX, CuPy ... tensors) go
    // through a numpy view of them — no copy; those that refuse it (on a
    // GPU) go through __array__ below, where numpy copies them to the host
    // (C++ jdai_python.cpp's py_to_value does the same)
    if ob.hasattr("__dlpack__")? {
        let np = py.import_bound("numpy")?;
        let from_dlpack = np.getattr("from_dlpack")?;

        match from_dlpack.call1((ob,)) {
            Ok(o) => {
                if let Ok(arr) = o.downcast::<numpy::PyUntypedArray>() {
                    return ndarray_to_value(arr, py, depth);
                }

                return from_py(o.as_any(), py, depth);
            }
            Err(e) => {
                // a device tensor refuses the capsule: try __array__ only
                // when the object offers one, else the error stands
                if !ob.hasattr("__array__")? {
                    return Err(e);
                }
            }
        }
    }

    if ob.hasattr("__array__")? {
        let np = py.import_bound("numpy")?;
        let asarray = np.getattr("asarray")?;
        let arr = asarray.call1((ob,))?;

        if let Ok(arr) = arr.downcast::<numpy::PyUntypedArray>() {
            return ndarray_to_value(arr, py, depth);
        }
    }

    // int / float (a bool was handled above; PyInt covers int and its subclasses).
    // The float is a PyFloat downcast, not an extract::<f64>: a Decimal converts
    // to an f64, and that would turn it into a float before the Decimal check
    // below could keep it as the bignum text it is.
    if let Ok(i) = ob.downcast::<pyo3::types::PyInt>() {
        return int_to_value(i);
    }
    if let Ok(f) = ob.downcast::<pyo3::types::PyFloat>() {
        return Ok(Value::number(DType::Double, f.extract::<f64>()?));
    }

    // list / tuple
    if let Ok(list) = ob.downcast::<pyo3::types::PyList>() {
        let mut items = Vec::with_capacity(list.len());
        for item in list.iter() {
            items.push(from_py(&item, py, depth + 1)?);
        }

        return Ok(Value::list(items));
    }
    if let Ok(tuple) = ob.downcast::<pyo3::types::PyTuple>() {
        let mut items = Vec::with_capacity(tuple.len());
        for item in tuple.iter() {
            items.push(from_py(&item, py, depth + 1)?);
        }

        return Ok(Value::list(items));
    }

    // dict
    if let Ok(dict) = ob.downcast::<PyDict>() {
        let mut members = Vec::with_capacity(dict.len());
        for (k, val) in dict.iter() {
            let key = key_to_key(&k)?;
            members.push((key, from_py(&val, py, depth + 1)?));
        }

        return Ok(Value::map(members));
    }

    // bytes / bytearray: a 1-D uint8 array, as jdai reads binary
    if let Ok(b) = ob.downcast::<pyo3::types::PyBytes>() {
        return bytes_to_value(b.as_bytes());
    }
    if let Ok(b) = ob.downcast::<pyo3::types::PyByteArray>() {
        // SAFETY: the bytearray is borrowed immutably here and not mutated
        // while `bytes_to_value` copies its bytes.
        let bytes = unsafe { b.as_bytes() };
        return bytes_to_value(bytes);
    }

    // a Decimal: kept as a bignum (its text), as the C++ does
    if let Ok(decimal) = py.import_bound("decimal") {
        let decimal = decimal.getattr("Decimal")?;
        if ob.is_instance(&decimal)? {
            let s = ob.str()?;
            return Ok(Value::bignum(s.to_str()?));
        }
    }

    // anything with tolist(): as the nested lists it holds
    if let Ok(tolist) = ob.getattr("tolist") {
        let l = tolist.call0()?;
        if let Ok(list) = l.downcast::<pyo3::types::PyList>() {
            return from_py(list.as_any(), py, depth + 1);
        }
    }

    Err(pyo3::exceptions::PyTypeError::new_err(format!(
        "jdai cannot store values of type {}",
        ob.get_type().name()?
    )))
}

/// A Python bytes-like object as a 1-D uint8 N-D array.
fn bytes_to_value(bytes: &[u8]) -> PyResult<Value> {
    let a = NdArray::from_bytes(
        DType::Byte,
        vec![bytes.len() as u64],
        Order::RowMajor,
        false,
        bytes.to_vec(),
    )
    .map_err(jdai_err)?;
    Ok(Value::nd(a))
}

/// A Python int as a jdai number: the smallest integer type that holds it
/// (signed first, as UBJSON has no unsigned types beyond uint8), a UInt64 when
/// it is above the signed range, or a bignum when it is above even that — as the
/// C++ `integer` does.
fn int_to_value(i: &Bound<'_, pyo3::types::PyInt>) -> PyResult<Value> {
    if let Ok(v) = i.extract::<i64>() {
        if v >= 0 {
            return Ok(Value::integer(
                v,
                if v < 256 {
                    DType::UInt8
                } else if v < 32768 {
                    DType::Int16
                } else if v < 65536 {
                    DType::UInt16
                } else if v <= i32::MAX as i64 {
                    DType::Int32
                } else if v <= u32::MAX as i64 {
                    DType::UInt32
                } else {
                    DType::Int64
                },
            ));
        }

        return Ok(Value::integer(
            v,
            if v >= -128 {
                DType::Int8
            } else if v >= -32768 {
                DType::Int16
            } else if v >= i32::MIN as i64 {
                DType::Int32
            } else {
                DType::Int64
            },
        ));
    }

    // above the signed range: a UInt64 when it fits, else a bignum
    if let Ok(v) = i.extract::<u64>() {
        return Ok(Value::uinteger(v, DType::UInt64));
    }

    let s = i.str()?;
    Ok(Value::bignum(s.to_str()?))
}

/// A numpy array as a jdai N-D array: its dtype maps to an element type, its
/// shape to the dims, and — when it is C- or F-contiguous — its bytes are used
/// in place; any other strides are copied into row-major order. A 0-d array
/// becomes the scalar it holds (or a one-element array when complex). An array
/// of text, objects or byte strings — no element type jdai has — becomes the
/// list of its elements, as the C++ binding does.
fn ndarray_to_value(
    arr: &Bound<'_, numpy::PyUntypedArray>,
    py: Python<'_>,
    depth: usize,
) -> PyResult<Value> {
    let shape = arr.shape();
    let strides = arr.strides();
    let descr = arr.dtype();
    let (kind, itemsize) = (descr.kind(), descr.itemsize());

    // not a numeric kind (unicode 'U', object 'O', byte string 'S', void 'V'):
    // the list it holds, element by element
    if !matches!(kind, b'b' | b'i' | b'u' | b'f' | b'c' | b'h') {
        if let Ok(tolist) = arr.getattr("tolist") {
            let l = tolist.call0()?;

            if let Ok(list) = l.downcast::<pyo3::types::PyList>() {
                return from_py(list.as_any(), py, depth + 1);
            }
        }
    }

    let (dtype, complex) = jdai_dtype(kind, itemsize).ok_or_else(|| {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "jdai cannot store a numpy array of kind '{}' ({itemsize} bytes)",
            kind as char
        ))
    })?;

    // a big-endian array on a little-endian host (jdai's own order): the bytes
    // are swapped into jdai's order
    let need_swap = {
        let bo = descr.byteorder();
        let little_host = 1u16.to_ne_bytes()[0] == 1;
        (bo == b'>' && little_host) || (bo == b'<' && !little_host)
    };

    let dims: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
    let es = (dtype.size() * if complex { 2 } else { 1 }) as isize;
    let n: usize = dims.iter().map(|&d| d as usize).product();

    // SAFETY: arr is a live numpy array; read its data pointer.
    let data = unsafe { (*arr.as_array_ptr()).data as *const u8 };

    // a 0-d array: the scalar it holds (jdai has no 0-d array; a complex one
    // becomes a one-element array, as the C++ does)
    if dims.is_empty() {
        if complex {
            return Ok(Value::nd(scalar_to_ndarray(data, dtype)));
        }

        return Ok(scalar_from_bytes(data, dtype, need_swap));
    }

    if n == 0 {
        return Ok(Value::nd(
            NdArray::from_bytes(dtype, dims, Order::RowMajor, complex, Vec::new())
                .map_err(jdai_err)?,
        ));
    }

    // the layout: C-contiguous (row-major), F-contiguous (column-major), or other
    let c_contig = nd_contig(&dims, &strides[..dims.len()], es, true);
    let f_contig = nd_contig(&dims, &strides[..dims.len()], es, false);

    let order = if c_contig || !f_contig {
        Order::RowMajor
    } else {
        Order::ColMajor
    };

    if c_contig || f_contig {
        // in place: the bytes are already in the array's order
        let mut bytes = unsafe { std::slice::from_raw_parts(data, n * es as usize) }.to_vec();
        if need_swap {
            swap_bytes_in_place(&mut bytes, es as usize);
        }

        return Ok(Value::nd(
            NdArray::from_bytes(dtype, dims, order, complex, bytes).map_err(jdai_err)?,
        ));
    }

    // strided: copied, element by element in row-major order
    let mut out = vec![0u8; n * es as usize];
    let mut idx = vec![0usize; dims.len()];
    for k in 0..n {
        let mut off: isize = 0;
        for d in 0..dims.len() {
            off += idx[d] as isize * strides[d];
        }

        let src = unsafe { std::slice::from_raw_parts(data.offset(off), es as usize) };
        out[k * es as usize..(k + 1) * es as usize].copy_from_slice(src);

        for d in (0..dims.len()).rev() {
            idx[d] += 1;
            if idx[d] < dims[d] as usize {
                break;
            }

            idx[d] = 0;
        }
    }

    if need_swap {
        swap_bytes_in_place(&mut out, es as usize);
    }

    Ok(Value::nd(
        NdArray::from_bytes(dtype, dims, Order::RowMajor, complex, out).map_err(jdai_err)?,
    ))
}

/// A 0-d array's one element as a one-element N-D array (the complex case).
fn scalar_to_ndarray(data: *const u8, dtype: DType) -> NdArray {
    let es = dtype.size() * 2; // complex: two elements of dtype.size()
    let bytes = unsafe { std::slice::from_raw_parts(data, es) }.to_vec();
    NdArray::from_bytes(dtype, vec![1], Order::RowMajor, true, bytes)
        .expect("a one-element array always fits")
}

/// A 0-d array's one element as a jdai scalar value.
fn scalar_from_bytes(data: *const u8, dtype: DType, swap: bool) -> Value {
    let size = dtype.size();
    let mut buf = unsafe { std::slice::from_raw_parts(data, size) }.to_vec();
    if swap {
        buf.reverse(); // a scalar's bytes: reversing is the byteswap
    }

    match dtype {
        DType::Bool => Value::Bool(buf[0] != 0),
        DType::Int8 => Value::integer(buf[0] as i8 as i64, dtype),
        DType::UInt8 => Value::uinteger(buf[0] as u64, dtype),
        DType::Int16 => Value::integer(i16::from_ne_bytes([buf[0], buf[1]]) as i64, dtype),
        DType::UInt16 => Value::uinteger(u16::from_ne_bytes([buf[0], buf[1]]) as u64, dtype),
        DType::Int32 => Value::integer(
            i32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]) as i64,
            dtype,
        ),
        DType::UInt32 => Value::uinteger(
            u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]) as u64,
            dtype,
        ),
        DType::Int64 => Value::integer(i64::from_ne_bytes(buf[..8].try_into().unwrap()), dtype),
        DType::UInt64 => Value::uinteger(u64::from_ne_bytes(buf[..8].try_into().unwrap()), dtype),
        DType::Half => Value::number(
            dtype,
            f64::from(jdai::dtype::half_to_f32(u16::from_ne_bytes([
                buf[0], buf[1],
            ]))),
        ),
        DType::Single => Value::number(
            dtype,
            f64::from(f32::from_ne_bytes(buf[..4].try_into().unwrap())),
        ),
        DType::Char => Value::string(format!("{}", buf[0] as char)),
        _ => Value::number(dtype, f64::from_ne_bytes(buf[..8].try_into().unwrap())),
    }
}

/// Whether the strides describe C-contiguous (row-major, `c` true) or
/// F-contiguous (column-major, `c` false) memory.
fn nd_contig(dims: &[u64], strides: &[isize], es: isize, c: bool) -> bool {
    let nd = dims.len();
    let mut step = es;
    if c {
        for k in (0..nd).rev() {
            if dims[k] != 1 && strides[k] != step {
                return false;
            }

            step *= std::cmp::max(dims[k] as isize, 1);
        }
    } else {
        for k in 0..nd {
            if dims[k] != 1 && strides[k] != step {
                return false;
            }

            step *= std::cmp::max(dims[k] as isize, 1);
        }
    }

    true
}

/// Byteswap each `es`-byte element of `bytes` in place (a big-endian numpy
/// array read into jdai's little-endian order).
fn swap_bytes_in_place(bytes: &mut [u8], es: usize) {
    if es <= 1 {
        return;
    }

    for chunk in bytes.chunks_mut(es) {
        chunk.reverse();
    }
}

/// A jdai error as a Python exception (the C++ `JdaiError`, a ValueError).
pub fn jdai_err(e: jdai::error::Error) -> PyErr {
    crate::JdaiError::new_err(e.to_string())
}
