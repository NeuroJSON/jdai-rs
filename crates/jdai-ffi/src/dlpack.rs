// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! DLPack: N-D arrays to and from DLPack tensors, sharing their memory — the
//! Rust port of `jdi/src/dlpack.cpp`, so numpy, PyTorch, JAX, CuPy, TensorFlow
//! and the others can hand an jdai array their memory and take it back.
//!
//! [`jdai_to_dlpack`] exports an N-D array as a tensor whose deleter keeps the
//! array's memory alive after the value is freed; [`jdai_from_dlpack`] takes a
//! tensor and makes an N-D array over its memory, running the tensor's deleter
//! when the value (and every copy of it) is released. Row-major and
//! column-major tensors are used in place; other strides are copied. The
//! `*_unversioned` forms use the DLPack 0.x `DLManagedTensor`.
//!
//! This is the FFI boundary, so the raw pointers and the `repr(C)` tensor
//! structs live here; the `jdai` library itself stays `#![forbid(unsafe_code)]`,
//! reaching foreign memory only through [`jdai_mmap::ForeignOwner`].

use crate::{borrow, guard, jdai_value, own, set_error};
use jdai::dtype::DType;
use jdai::error::{Error, Result};
use jdai::value::{Buffer, NdArray, Order, Owner, Value};
use jdai_mmap::ForeignOwner;
use std::os::raw::c_void;
use std::ptr;
use std::sync::Arc;

// ----------------------------------------------------------------------
// The DLPack ABI (dlpack.h), repr(C) so the layout matches a C caller's
// ----------------------------------------------------------------------

/// The DLPack API version this build speaks (major 1, minor 1).
pub const DLPACK_MAJOR_VERSION: u32 = 1;
/// The DLPack API version this build speaks.
pub const DLPACK_MINOR_VERSION: u32 = 1;

/// `kDLCPU`: ordinary host memory.
pub const KDL_CPU: i32 = 1;
/// `kDLCUDA`: a CUDA device (refused on import; named for the tests and any
/// consumer that builds a tensor to hand back).
#[allow(dead_code)]
pub const KDL_CUDA: i32 = 2;
/// `kDLCUDAHost`: pinned CUDA host memory.
pub const KDL_CUDA_HOST: i32 = 3;
/// `kDLROCMHost`: pinned ROCm host memory.
pub const KDL_ROCM_HOST: i32 = 11;
/// `kDLInt`: a signed integer.
pub const KDL_INT: u8 = 0;
/// `kDLUInt`: an unsigned integer.
pub const KDL_UINT: u8 = 1;
/// `kDLFloat`: a float.
pub const KDL_FLOAT: u8 = 2;
/// `kDLBfloat`: a bfloat (jdai has no such type; named for the tests).
#[allow(dead_code)]
pub const KDL_BFLOAT: u8 = 4;
/// `kDLComplex`: a complex pair.
pub const KDL_COMPLEX: u8 = 5;
/// `kDLBool`: a boolean.
pub const KDL_BOOL: u8 = 6;

/// `DLPackVersion`: the API and ABI version of a managed tensor.
#[repr(C)]
pub struct DLPackVersion {
    /// The major version; a disagreement means the layout changed.
    pub major: u32,
    /// The minor version; new enum values, same layout.
    pub minor: u32,
}

/// `DLDevice`: where the tensor's memory lives.
#[repr(C)]
pub struct DLDevice {
    /// A [`KDL_*`] device type.
    pub device_type: i32,
    /// The device index (0 for CPU and pinned host memory).
    pub device_id: i32,
}

/// `DLDataType`: an element type.
#[repr(C)]
pub struct DLDataType {
    /// A type code (`KDL_INT`, `KDL_FLOAT`, ...).
    pub code: u8,
    /// The width in bits (8, 16, 32, 64, ...).
    pub bits: u8,
    /// The number of lanes (1 for a scalar).
    pub lanes: u16,
}

/// `DLTensor`: a plain tensor, not managing its own memory.
#[repr(C)]
pub struct DLTensor {
    /// The data; for a zero-size tensor this may be null.
    pub data: *mut c_void,
    /// The device.
    pub device: DLDevice,
    /// The number of dimensions.
    pub ndim: i32,
    /// The element type.
    pub dtype: DLDataType,
    /// The shape, `ndim` entries; null when `ndim` is 0.
    pub shape: *mut i64,
    /// The strides in elements, or null for a compact tensor.
    pub strides: *mut i64,
    /// The offset in bytes to the start of the data.
    pub byte_offset: u64,
}

/// `DLManagedTensor`: the DLPack 0.x managed tensor.
#[repr(C)]
pub struct DLManagedTensor {
    /// The tensor whose memory is managed.
    pub dl_tensor: DLTensor,
    /// The producer's context, passed to [`DLManagedTensor::deleter`].
    pub manager_ctx: *mut c_void,
    /// Frees the tensor (and its context); null when there is none.
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// `DLManagedTensorVersioned`: the DLPack 1.x managed tensor.
#[repr(C)]
pub struct DLManagedTensorVersioned {
    /// The API and ABI version.
    pub version: DLPackVersion,
    /// The producer's context, passed to [`DLManagedTensorVersioned::deleter`].
    pub manager_ctx: *mut c_void,
    /// Frees the tensor (and its context); null when there is none.
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    /// Bitmask flags (read-only, copied, sub-byte padded); 0 by default.
    pub flags: u64,
    /// The tensor whose memory is managed.
    pub dl_tensor: DLTensor,
}

// ----------------------------------------------------------------------
// Element types
// ----------------------------------------------------------------------

/// jdai's element type as a DLPack type, or an error for one DLPack has no
/// form for (a complex integer).
fn dl_type(a: &NdArray) -> Result<DLDataType> {
    let mut t = DLDataType {
        code: 0,
        bits: (8 * a.dtype.size()) as u8,
        lanes: 1,
    };

    if a.complex {
        if !matches!(a.dtype, DType::Half | DType::Single | DType::Double) {
            return Err(Error::Type(format!(
                "dlpack: complex {} arrays have no DLPack type",
                a.dtype.name()
            )));
        }

        t.code = KDL_COMPLEX;
        t.bits = t.bits.saturating_mul(2);
        return Ok(t);
    }

    t.code = match a.dtype {
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => KDL_INT,
        DType::UInt8
        | DType::UInt16
        | DType::UInt32
        | DType::UInt64
        | DType::Char
        | DType::Byte => KDL_UINT,
        DType::Half | DType::Single | DType::Double => KDL_FLOAT,
        DType::Bool => KDL_BOOL,
    };

    Ok(t)
}

/// A DLPack type as jdai's element type, or `None` when jdai has none (lanes
/// above 1, an odd width, a type jdai lacks). The bool says whether the type is
/// complex (so the element size is doubled).
fn jdai_type(t: &DLDataType) -> Option<(DType, bool)> {
    if t.lanes != 1 {
        return None;
    }

    let bits = t.bits;
    let (d, ok) = match t.code {
        KDL_INT => (
            match bits {
                8 => DType::Int8,
                16 => DType::Int16,
                32 => DType::Int32,
                _ => DType::Int64,
            },
            matches!(bits, 8 | 16 | 32 | 64),
        ),
        KDL_UINT => (
            match bits {
                8 => DType::UInt8,
                16 => DType::UInt16,
                32 => DType::UInt32,
                _ => DType::UInt64,
            },
            matches!(bits, 8 | 16 | 32 | 64),
        ),
        KDL_FLOAT => (
            match bits {
                16 => DType::Half,
                32 => DType::Single,
                _ => DType::Double,
            },
            matches!(bits, 16 | 32 | 64),
        ),
        KDL_BOOL => (DType::Bool, bits == 8),
        KDL_COMPLEX => (
            match bits {
                32 => DType::Half,
                64 => DType::Single,
                _ => DType::Double,
            },
            matches!(bits, 32 | 64 | 128),
        ),
        _ => return None,
    };

    ok.then_some((d, t.code == KDL_COMPLEX))
}

// ----------------------------------------------------------------------
// Export
// ----------------------------------------------------------------------

/// The array to export: `v`'s, shared (not copied) so the tensor's memory is
/// the array's own — the Rust counterpart of C++ jdai's `Buffer::owner`
/// (`shared_ptr`), where exporting shares the memory and the tensor's deleter
/// keeps it alive. Errors for a value that is not an N-D array, or one whose
/// type DLPack has no form for (a complex integer).
fn exportable(v: &Value) -> Result<Arc<NdArray>> {
    let a = match v {
        Value::Nd(a) => Arc::clone(a),
        _ => {
            return Err(Error::Type(
                "dlpack: only N-D arrays can be exported as DLPack tensors".into(),
            ))
        }
    };

    dl_type(&a)?; // throws for a complex integer
    Ok(a)
}

/// The bytes the tensor's `data` field points at, and what keeps them alive:
/// the array's own memory when it is aligned to its elements and non-empty, an
/// aligned copy when it was not, or a stable address for an empty array.
fn export_data(a: &NdArray) -> (*mut c_void, Option<Vec<u8>>) {
    let es = a.elem_size();

    if a.nbytes() == 0 {
        (NONE.as_ptr() as *mut c_void, None)
    } else if a.bytes().as_ptr().align_offset(es) != 0 {
        // an unaligned view of a file: copied into an aligned buffer
        let mut copy = vec![0u8; a.nbytes()];
        copy.copy_from_slice(a.bytes());
        let p = copy.as_ptr() as *mut c_void;
        (p, Some(copy))
    } else {
        (a.bytes().as_ptr() as *mut c_void, None)
    }
}

/// The shape and strides (in DLPack's `i64`, elements not bytes) of an array.
fn shape_strides(a: &NdArray) -> (Vec<i64>, Vec<i64>) {
    let nd = a.dims.len();
    let mut shape = vec![0i64; nd];
    let mut strides = vec![0i64; nd];

    for (k, slot) in shape.iter_mut().enumerate() {
        *slot = a.dims[k] as i64;
    }

    let mut s: i64 = 1;
    if a.order == Order::ColMajor {
        for k in 0..nd {
            strides[k] = s;
            s = s.wrapping_mul(shape[k]);
        }
    } else {
        for k in (0..nd).rev() {
            strides[k] = s;
            s = s.wrapping_mul(shape[k]);
        }
    }

    (shape, strides)
}

/// What a versioned export holds: the tensor, the array (shared with the
/// caller's value, so its memory is the array's own and this keeps it alive),
/// the shape and strides, and the aligned copy of the bytes when the array's
/// own were not aligned. The last four fields are never read — they exist so
/// their `Drop` runs when the deleter frees this allocation, keeping the array
/// alive, the shape and strides pointers, and any copy alive for as long as the
/// tensor lives.
#[allow(dead_code)]
struct ExportedV {
    m: DLManagedTensorVersioned,
    a: Arc<NdArray>,
    shape: Vec<i64>,
    strides: Vec<i64>,
    copy: Option<Vec<u8>>,
}

/// What an unversioned export holds (as [`ExportedV`], for the 0.x tensor).
#[allow(dead_code)]
struct Exported0 {
    m: DLManagedTensor,
    a: Arc<NdArray>,
    shape: Vec<i64>,
    strides: Vec<i64>,
    copy: Option<Vec<u8>>,
}

/// A stable address for an empty tensor's `data` field (never read).
static NONE: [u8; 64] = [0; 64];

/// Build a versioned tensor for `v`, sharing its memory.
fn make_export_v(v: &Value) -> Result<*mut DLManagedTensorVersioned> {
    let a = exportable(v)?;
    let (shape, strides) = shape_strides(&a);
    let dtype = dl_type(&a)?;
    let (data, copy) = export_data(&a);

    // leak the allocation so the tensor (and the array, shape and strides it
    // points at) outlive this function; the deleter frees it when the consumer
    // is done. Box::leak gives a `&'static mut`, so the compiler still computes
    // the field offsets (the struct is not repr(C), so `m` is not necessarily
    // at offset 0).
    let e: &'static mut ExportedV = Box::leak(Box::new(ExportedV {
        m: DLManagedTensorVersioned {
            version: DLPackVersion {
                major: DLPACK_MAJOR_VERSION,
                minor: DLPACK_MINOR_VERSION,
            },
            manager_ctx: ptr::null_mut(),
            deleter: None,
            flags: 0,
            dl_tensor: DLTensor {
                data,
                device: DLDevice {
                    device_type: KDL_CPU,
                    device_id: 0,
                },
                ndim: a.dims.len() as i32,
                dtype,
                shape: shape.as_ptr() as *mut i64,
                strides: strides.as_ptr() as *mut i64,
                byte_offset: 0,
            },
        },
        a,
        shape,
        strides,
        copy,
    }));

    let ctx = e as *mut ExportedV as *mut c_void;
    e.m.manager_ctx = ctx;
    e.m.deleter = Some(release_v);

    Ok(&mut e.m as *mut DLManagedTensorVersioned)
}

/// Build an unversioned tensor for `v`, sharing its memory.
fn make_export_0(v: &Value) -> Result<*mut DLManagedTensor> {
    let a = exportable(v)?;
    let (shape, strides) = shape_strides(&a);
    let dtype = dl_type(&a)?;
    let (data, copy) = export_data(&a);

    // leak the allocation so the tensor outlives this function; the deleter
    // frees it when the consumer is done (as make_export_v does)
    let e: &'static mut Exported0 = Box::leak(Box::new(Exported0 {
        m: DLManagedTensor {
            dl_tensor: DLTensor {
                data,
                device: DLDevice {
                    device_type: KDL_CPU,
                    device_id: 0,
                },
                ndim: a.dims.len() as i32,
                dtype,
                shape: shape.as_ptr() as *mut i64,
                strides: strides.as_ptr() as *mut i64,
                byte_offset: 0,
            },
            manager_ctx: ptr::null_mut(),
            deleter: None,
        },
        a,
        shape,
        strides,
        copy,
    }));

    let ctx = e as *mut Exported0 as *mut c_void;
    e.m.manager_ctx = ctx;
    e.m.deleter = Some(release_0);

    Ok(&mut e.m as *mut DLManagedTensor)
}

/// The deleter for a versioned export: free the allocation the tensor lives in.
unsafe extern "C" fn release_v(self_: *mut DLManagedTensorVersioned) {
    if self_.is_null() {
        return;
    }

    // SAFETY: manager_ctx was set by make_export_v to point at the ExportedV
    // allocation this tensor lives in; dropping it frees the array, the shape
    // and strides, and any aligned copy.
    let ctx = (*self_).manager_ctx as *mut ExportedV;
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

/// The deleter for an unversioned export: free the allocation it lives in.
unsafe extern "C" fn release_0(self_: *mut DLManagedTensor) {
    if self_.is_null() {
        return;
    }

    // SAFETY: manager_ctx was set by make_export_0 to point at the Exported0
    // allocation this tensor lives in.
    let ctx = (*self_).manager_ctx as *mut Exported0;
    if !ctx.is_null() {
        drop(Box::from_raw(ctx));
    }
}

// ----------------------------------------------------------------------
// Import
// ----------------------------------------------------------------------

/// An N-D array over `t`'s memory (row-major or column-major strides, used in
/// place), or a row-major copy for any other strides. The bool says whether it
/// was copied (so the caller runs the deleter at once rather than keeping the
/// tensor alive).
fn import(t: &DLTensor) -> Result<(NdArray, bool)> {
    if t.device.device_type != KDL_CPU
        && t.device.device_type != KDL_CUDA_HOST
        && t.device.device_type != KDL_ROCM_HOST
    {
        return Err(Error::Type(format!(
            "dlpack: the tensor is not in host memory (device type {})",
            t.device.device_type
        )));
    }

    let (dtype, complex) = jdai_type(&t.dtype).ok_or_else(|| {
        Error::Type(format!(
            "dlpack: jdai has no element type for DLPack type code {}, {} bits, {} lanes",
            t.dtype.code, t.dtype.bits, t.dtype.lanes
        ))
    })?;

    if t.ndim < 0 || (t.ndim > 0 && t.shape.is_null()) {
        return Err(Error::Type("dlpack: the tensor has no shape".into()));
    }

    let nd = t.ndim as usize;
    let mut dims = Vec::with_capacity(nd);

    // SAFETY: shape has ndim entries when ndim > 0 (checked above); ndim <= 0
    // means the slice is empty and the loop does not run.
    let shape = unsafe { std::slice::from_raw_parts(t.shape, nd) };
    for &d in shape {
        if d < 0 {
            return Err(Error::Type(
                "dlpack: the tensor has a negative dimension".into(),
            ));
        }

        dims.push(d as u64);
    }

    if dims.is_empty() {
        dims.push(1); // a 0-D tensor: one element
    }

    let es = dtype.size() * if complex { 2 } else { 1 };
    let n: usize = dims.iter().map(|&d| d as usize).product();

    if n != 0 && t.data.is_null() {
        return Err(Error::Type("dlpack: the tensor has no data".into()));
    }

    let base = (t.data as usize).wrapping_add(t.byte_offset as usize);
    let strides_null = t.strides.is_null();
    let mut rowmajor = true;
    let mut colmajor = true;

    if !strides_null && n > 1 {
        // SAFETY: the producer sets strides alongside shape, so it has ndim
        // entries (ndim > 1 here, so ndim > 0).
        let st = unsafe { std::slice::from_raw_parts(t.strides, nd) };
        let mut s: i64 = 1;
        for k in (0..nd).rev() {
            if shape[k] != 1 && st[k] != s {
                rowmajor = false;
            }
            s = s.wrapping_mul(shape[k]);
        }

        s = 1;
        for k in 0..nd {
            if shape[k] != 1 && st[k] != s {
                colmajor = false;
            }
            s = s.wrapping_mul(shape[k]);
        }
    } else {
        colmajor = nd < 2;
    }

    let order = if rowmajor || !colmajor {
        Order::RowMajor
    } else {
        Order::ColMajor
    };

    if rowmajor || colmajor {
        // in place: the caller wraps these bytes in a foreign owner
        return Ok((
            NdArray {
                dtype,
                dims,
                order,
                complex,
                buf: Buffer::zeroed(0), // replaced by the caller's foreign view
            },
            false,
        ));
    }

    // strided: copied, element by element in row-major order
    let mut out = vec![0u8; n * es];
    let mut idx = vec![0u64; nd];
    // SAFETY: strides has ndim entries; data is non-null when n != 0 (checked
    // above), and n == 0 means the loop does not run.
    let st = unsafe { std::slice::from_raw_parts(t.strides, nd) };

    for k in 0..n {
        let mut off: i64 = 0;
        for d in 0..nd {
            off = off.wrapping_add((idx[d] as i64).wrapping_mul(st[d]));
        }

        let src = base.wrapping_add(off.wrapping_mul(es as i64) as usize);
        // SAFETY: src addresses element k's real position within the tensor's
        // memory (the strides point at real elements), so es readable bytes are
        // there; out has room for element k.
        unsafe {
            let src = std::slice::from_raw_parts(src as *const u8, es);
            out[k * es..k * es + es].copy_from_slice(src);
        }

        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < dims[d] {
                break;
            }

            idx[d] = 0;
        }
    }

    Ok((
        NdArray {
            dtype,
            dims,
            order: Order::RowMajor,
            complex,
            buf: Buffer::from_bytes(out),
        },
        true,
    ))
}

/// Run a versioned tensor's deleter, if it has one.
///
/// # Safety
///
/// `t` must be null or a live `DLManagedTensorVersioned`.
unsafe fn run_deleter_v(t: *mut DLManagedTensorVersioned) {
    if t.is_null() {
        return;
    }

    // SAFETY: the caller owns a live tensor; its deleter (if any) is called.
    unsafe {
        if let Some(d) = (*t).deleter {
            d(t);
        }
    }
}

/// Run an unversioned tensor's deleter, if it has one.
///
/// # Safety
///
/// `t` must be null or a live `DLManagedTensor`.
unsafe fn run_deleter_0(t: *mut DLManagedTensor) {
    if t.is_null() {
        return;
    }

    // SAFETY: as run_deleter_v, for the 0.x tensor.
    unsafe {
        if let Some(d) = (*t).deleter {
            d(t);
        }
    }
}

/// A foreign owner of a versioned tensor's memory: it shows the tensor's bytes
/// and, when the last view lets go, runs the tensor's deleter.
///
/// # Safety
///
/// `t` must be a live `DLManagedTensorVersioned` that outlives the returned
/// owner (the deleter runs against it); `len` bytes at `t.dl_tensor.data`
/// (plus `byte_offset`) must be readable.
unsafe fn foreign_v(t: *mut DLManagedTensorVersioned, len: usize) -> ForeignOwner {
    if t.is_null() {
        return ForeignOwner::new(ptr::null(), 0, None);
    }

    // SAFETY: the caller guarantees t is live; read its deleter and data.
    let deleter = unsafe { (*t).deleter };
    let data = unsafe { (*t).dl_tensor.data as *mut u8 };
    let off = unsafe { (*t).dl_tensor.byte_offset } as usize;
    // the tensor's address as an integer, so the closure is Send + Sync (a raw
    // pointer is neither); it is cast back to call the deleter
    let addr = t as usize;
    // an empty tensor's data may be null; the deleter still runs on drop, as
    // C++ jdai runs it for any tensor it takes (even a size-zero one)
    let base = if data.is_null() {
        ptr::null()
    } else {
        data.add(off)
    };

    ForeignOwner::new(
        base,
        len,
        Some(Box::new(move || {
            // SAFETY: t outlives this closure (the owner is dropped only while the
            // tensor is still valid, as the import contract requires); run its
            // deleter, which frees whatever backs the tensor.
            unsafe {
                if let Some(d) = deleter {
                    d(addr as *mut DLManagedTensorVersioned);
                }
            }
        })),
    )
}

/// A foreign owner of an unversioned tensor's memory (as [`foreign_v`]).
///
/// # Safety
///
/// `t` must be a live `DLManagedTensor` that outlives the returned owner.
unsafe fn foreign_0(t: *mut DLManagedTensor, len: usize) -> ForeignOwner {
    if t.is_null() {
        return ForeignOwner::new(ptr::null(), 0, None);
    }

    // SAFETY: the caller guarantees t is live; read its deleter and data.
    let deleter = unsafe { (*t).deleter };
    let data = unsafe { (*t).dl_tensor.data as *mut u8 };
    let off = unsafe { (*t).dl_tensor.byte_offset } as usize;
    let addr = t as usize;
    let base = if data.is_null() {
        ptr::null()
    } else {
        data.add(off)
    };

    ForeignOwner::new(
        base,
        len,
        Some(Box::new(move || {
            // SAFETY: t outlives this closure; run its deleter.
            unsafe {
                if let Some(d) = deleter {
                    d(addr as *mut DLManagedTensor);
                }
            }
        })),
    )
}

/// Take a versioned tensor into an N-D array (the caller has checked the
/// version and non-null).
///
/// # Safety
///
/// `t` must be a live `DLManagedTensorVersioned`; on success jdai takes
/// ownership of it (its deleter runs when the value is released).
unsafe fn take_v(t: *mut DLManagedTensorVersioned) -> Result<Value> {
    // SAFETY: the caller passes a live tensor.
    let (a, copied) = import(unsafe { &(*t).dl_tensor })?; // throws before taking

    if copied {
        // the memory was copied, so the tensor is no longer needed
        unsafe { run_deleter_v(t) };
    } else {
        let es = a.elem_size();
        let n = a.numel();
        // SAFETY: t is live and outlives the array; the foreign owner shows its
        // memory and runs its deleter when the last view lets go.
        let owner = Arc::new(Owner::foreign(unsafe { foreign_v(t, n * es) }));
        let a = NdArray {
            buf: Buffer::foreign(owner),
            ..a
        };
        return Ok(Value::nd(a));
    }

    Ok(Value::nd(a))
}

/// Take an unversioned tensor into an N-D array.
///
/// # Safety
///
/// `t` must be a live `DLManagedTensor`; on success jdai takes ownership of it.
unsafe fn take_0(t: *mut DLManagedTensor) -> Result<Value> {
    // SAFETY: the caller passes a live tensor.
    let (a, copied) = import(unsafe { &(*t).dl_tensor })?;

    if copied {
        unsafe { run_deleter_0(t) };
    } else {
        let es = a.elem_size();
        let n = a.numel();
        // SAFETY: t is live and outlives the array.
        let owner = Arc::new(Owner::foreign(unsafe { foreign_0(t, n * es) }));
        let a = NdArray {
            buf: Buffer::foreign(owner),
            ..a
        };
        return Ok(Value::nd(a));
    }

    Ok(Value::nd(a))
}

// ----------------------------------------------------------------------
// The C entry points
// ----------------------------------------------------------------------

/// An N-D array as a DLPack 1.x tensor sharing its memory; the caller owns the
/// result and must call its deleter (or hand it to a consumer that will).
///
/// # Safety
///
/// `v` must be null or a pointer a previous jdai call returned and that has not
/// been freed.
#[no_mangle]
pub unsafe extern "C" fn jdai_to_dlpack(v: *const jdai_value) -> *mut DLManagedTensorVersioned {
    guard(ptr::null_mut(), || match borrow(v) {
        Some(v) => make_export_v(v),
        None => Err(Error::bad("no value")),
    })
}

/// An N-D array over a DLPack 1.x tensor's memory; it takes `t` and calls its
/// deleter when the value is freed. Null on failure, and then `t` is not taken.
///
/// # Safety
///
/// `t` must be null or a pointer to a fully initialised `DLManagedTensorVersioned`
/// the caller owns; on success jdai takes ownership of it.
#[no_mangle]
pub unsafe extern "C" fn jdai_from_dlpack(t: *mut DLManagedTensorVersioned) -> *mut jdai_value {
    if t.is_null() {
        set_error("dlpack: no tensor");
        return ptr::null_mut();
    }

    // SAFETY: the caller passes a pointer to a live DLManagedTensorVersioned.
    let major = unsafe { (*t).version.major };
    let minor = unsafe { (*t).version.minor };
    if major != DLPACK_MAJOR_VERSION {
        set_error(&format!(
            "dlpack: the tensor's DLPack version {}.{} is not 1.x",
            major, minor
        ));
        return ptr::null_mut();
    }

    // SAFETY: the version check passed and t is live; take it into a value.
    guard(ptr::null_mut(), || unsafe { take_v(t) }.map(own))
}

/// The same as [`jdai_to_dlpack`], with a DLPack 0.x tensor.
///
/// # Safety
///
/// `v` must be null or a pointer a previous jdai call returned and that has not
/// been freed.
#[no_mangle]
pub unsafe extern "C" fn jdai_to_dlpack_unversioned(v: *const jdai_value) -> *mut DLManagedTensor {
    guard(ptr::null_mut(), || match borrow(v) {
        Some(v) => make_export_0(v),
        None => Err(Error::bad("no value")),
    })
}

/// The same as [`jdai_from_dlpack`], with a DLPack 0.x tensor.
///
/// # Safety
///
/// `t` must be null or a pointer to a fully initialised `DLManagedTensor` the
/// caller owns; on success jdai takes ownership of it.
#[no_mangle]
pub unsafe extern "C" fn jdai_from_dlpack_unversioned(t: *mut DLManagedTensor) -> *mut jdai_value {
    if t.is_null() {
        set_error("dlpack: no tensor");
        return ptr::null_mut();
    }

    // SAFETY: the caller passes a pointer to a live DLManagedTensor; take it.
    guard(ptr::null_mut(), || unsafe { take_0(t) }.map(own))
}

#[cfg(test)]
mod tests {
    // The tests mark the FFI boundary with `unsafe` blocks throughout, for
    // clarity about where raw pointers cross; a few of those blocks wrap calls
    // to functions that are not themselves `unsafe fn` (jdai_free, borrow), so
    // the lint that they are redundant is allowed here rather than unwound.
    #![allow(unused_unsafe)]

    use super::*;
    use jdai::dtype::DType;
    use jdai::value::Value;
    use std::cell::Cell;

    // How many test deleters have run on this thread (the import path runs them
    // on release, on the thread that drops the value). Thread-local, so tests
    // running in parallel do not see each other's counts.
    thread_local! {
        static DELETED: Cell<usize> = const { Cell::new(0) };
    }

    unsafe extern "C" fn count_deleter_v(_: *mut DLManagedTensorVersioned) {
        DELETED.with(|c| c.set(c.get() + 1));
    }

    unsafe extern "C" fn count_deleter_0(_: *mut DLManagedTensor) {
        DELETED.with(|c| c.set(c.get() + 1));
    }

    fn reset() {
        DELETED.with(|c| c.set(0));
    }

    fn deleted() -> usize {
        DELETED.with(|c| c.get())
    }

    /// An N-D array of `dtype` around these bytes (little-endian, as jdai keeps
    /// them), copied into an owned buffer.
    fn nd_of(dtype: DType, dims: &[u64], order: Order, complex: bool, bytes: &[u8]) -> NdArray {
        NdArray::from_bytes(dtype, dims.to_vec(), order, complex, bytes.to_vec()).unwrap()
    }

    /// A little-endian byte buffer of `n` doubles.
    fn f64_bytes(data: &[f64]) -> Vec<u8> {
        data.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// A jdai_value* owning an N-D array.
    fn val_nd(a: NdArray) -> *mut jdai_value {
        own(Value::nd(a))
    }

    /// A versioned tensor over `data`, with the counting deleter.
    fn tensor_v(
        data: *mut c_void,
        code: u8,
        bits: u8,
        shape: &mut [i64],
        strides: *mut i64,
    ) -> DLManagedTensorVersioned {
        DLManagedTensorVersioned {
            version: DLPackVersion {
                major: DLPACK_MAJOR_VERSION,
                minor: DLPACK_MINOR_VERSION,
            },
            manager_ctx: ptr::null_mut(),
            deleter: Some(count_deleter_v),
            flags: 0,
            dl_tensor: DLTensor {
                data,
                device: DLDevice {
                    device_type: KDL_CPU,
                    device_id: 0,
                },
                ndim: shape.len() as i32,
                dtype: DLDataType {
                    code,
                    bits,
                    lanes: 1,
                },
                shape: shape.as_mut_ptr(),
                strides,
                byte_offset: 0,
            },
        }
    }

    /// An unversioned tensor over `data`, with the counting deleter.
    fn tensor_0(
        data: *mut c_void,
        code: u8,
        bits: u8,
        shape: &mut [i64],
        strides: *mut i64,
    ) -> DLManagedTensor {
        DLManagedTensor {
            dl_tensor: DLTensor {
                data,
                device: DLDevice {
                    device_type: KDL_CPU,
                    device_id: 0,
                },
                ndim: shape.len() as i32,
                dtype: DLDataType {
                    code,
                    bits,
                    lanes: 1,
                },
                shape: shape.as_mut_ptr(),
                strides,
                byte_offset: 0,
            },
            manager_ctx: ptr::null_mut(),
            deleter: Some(count_deleter_0),
        }
    }

    // ---- export ----

    #[test]
    fn export_a_row_major_array_shares_its_memory() {
        let data: Vec<f64> = (0..24).map(|k| k as f64).collect();
        let bytes = f64_bytes(&data);
        let v = val_nd(nd_of(
            DType::Double,
            &[2, 3, 4],
            Order::RowMajor,
            false,
            &bytes,
        ));
        let mem = {
            let val = borrow(v).unwrap();
            val.as_ndarray().unwrap().bytes().as_ptr() as *mut c_void
        };

        // SAFETY: v is a live jdai_value.
        let t = unsafe { jdai_to_dlpack(v) };
        assert!(!t.is_null());
        // SAFETY: t is a live tensor.
        unsafe {
            assert_eq!((*t).version.major, DLPACK_MAJOR_VERSION);
            assert_eq!((*t).dl_tensor.data, mem, "no copy");
            assert_eq!((*t).dl_tensor.device.device_type, KDL_CPU);
            assert_eq!((*t).dl_tensor.ndim, 3);
            assert_eq!((*t).dl_tensor.dtype.code, KDL_FLOAT);
            assert_eq!((*t).dl_tensor.dtype.bits, 64);
            assert_eq!((*t).dl_tensor.dtype.lanes, 1);
            let shape = std::slice::from_raw_parts((*t).dl_tensor.shape, 3);
            let strides = std::slice::from_raw_parts((*t).dl_tensor.strides, 3);
            assert_eq!(shape, &[2, 3, 4]);
            assert_eq!(strides, &[12, 4, 1]);
            let d = (*t).dl_tensor.data as *const f64;
            assert_eq!(*d.add(23), 23.0);
            (*t).deleter.unwrap()(t);
        }

        // SAFETY: free the value.
        unsafe { crate::jdai_free(v) };
    }

    #[test]
    fn export_a_column_major_array_keeps_its_layout() {
        let bytes = f64_bytes(&[1.0f64; 6]);
        let v = val_nd(nd_of(
            DType::Double,
            &[2, 3],
            Order::ColMajor,
            false,
            &bytes,
        ));
        // SAFETY: v is live.
        let u = unsafe { jdai_to_dlpack_unversioned(v) };
        assert!(!u.is_null());
        // SAFETY: u is live.
        unsafe {
            let strides = std::slice::from_raw_parts((*u).dl_tensor.strides, 2);
            assert_eq!(strides, &[1, 2]);
            assert_eq!((*u).dl_tensor.dtype.code, KDL_FLOAT);
            assert_eq!((*u).dl_tensor.dtype.bits, 64);
            (*u).deleter.unwrap()(u);
        }

        // SAFETY: free the value.
        unsafe { crate::jdai_free(v) };
    }

    #[test]
    fn export_complex_bool_char_half() {
        // complex single: kDLComplex 64
        let bytes = vec![0u8; 4 * 4 * 2];
        let v = val_nd(nd_of(DType::Single, &[4], Order::RowMajor, true, &bytes));
        // SAFETY: v is live.
        let t = unsafe { jdai_to_dlpack(v) };
        assert!(!t.is_null());
        // SAFETY: t is live.
        unsafe {
            assert_eq!((*t).dl_tensor.dtype.code, KDL_COMPLEX);
            assert_eq!((*t).dl_tensor.dtype.bits, 64);
            (*t).deleter.unwrap()(t);
        }

        // SAFETY: free the value.
        unsafe { crate::jdai_free(v) };

        // bool: kDLBool 8
        let v = val_nd(nd_of(DType::Bool, &[3], Order::RowMajor, false, &[1, 0, 1]));
        // SAFETY: v is live.
        let t = unsafe { jdai_to_dlpack(v) };
        // SAFETY: t is live.
        unsafe {
            assert_eq!((*t).dl_tensor.dtype.code, KDL_BOOL);
            assert_eq!((*t).dl_tensor.dtype.bits, 8);
            (*t).deleter.unwrap()(t);
        }

        // SAFETY: free the value.
        unsafe { crate::jdai_free(v) };

        // char and byte: kDLUInt 8
        for dt in [DType::Char, DType::Byte] {
            let v = val_nd(nd_of(dt, &[4], Order::RowMajor, false, &[9, 9, 9, 9]));
            // SAFETY: v is live.
            let t = unsafe { jdai_to_dlpack(v) };
            // SAFETY: t is live.
            unsafe {
                assert_eq!((*t).dl_tensor.dtype.code, KDL_UINT);
                assert_eq!((*t).dl_tensor.dtype.bits, 8);
                (*t).deleter.unwrap()(t);
            }

            // SAFETY: free the value.
            unsafe { crate::jdai_free(v) };
        }
    }

    #[test]
    fn export_refuses_non_arrays_and_complex_integers() {
        // a number, not an array
        let v = own(Value::integer(5, DType::Int64));
        // SAFETY: v is live.
        let t = unsafe { jdai_to_dlpack(v) };
        assert!(t.is_null());
        assert!(!crate::jdai_last_error().is_null());
        // SAFETY: free the value.
        unsafe { crate::jdai_free(v) };

        // an object
        let v = own(Value::map(vec![]));
        // SAFETY: v is live.
        let t = unsafe { jdai_to_dlpack(v) };
        assert!(t.is_null());
        // SAFETY: free the value.
        unsafe { crate::jdai_free(v) };

        // a complex integer: no DLPack type
        let v = val_nd(nd_of(DType::Int32, &[2], Order::RowMajor, true, &[0; 16]));
        // SAFETY: v is live.
        let t = unsafe { jdai_to_dlpack(v) };
        assert!(t.is_null());
        // SAFETY: free the value.
        unsafe { crate::jdai_free(v) };
    }

    #[test]
    fn export_an_unaligned_array_is_copied() {
        // a buffer whose data is offset by 1 byte, so the doubles are unaligned.
        // The bytes are written with a byte copy (a misaligned `*mut f64` write
        // is UB, which Rust's debug build catches); the view below then points
        // at those bytes at an odd address.
        let mut raw = vec![0u8; 8 * 5 + 1];
        let data: Vec<f64> = (0..5).map(|k| k as f64).collect();
        let bytes = f64_bytes(&data);
        raw[1..1 + bytes.len()].copy_from_slice(&bytes);

        // wrap the odd-aligned memory in an NdArray (a view, not a copy)
        let a = NdArray {
            dtype: DType::Double,
            dims: vec![5],
            order: Order::RowMajor,
            complex: false,
            buf: Buffer::view(Arc::new(Owner::owned(raw.clone())), 1, 8 * 5),
        };
        let v = val_nd(a);
        // SAFETY: v is live.
        let t = unsafe { jdai_to_dlpack(v) };
        assert!(!t.is_null());
        // SAFETY: t is live.
        unsafe {
            // the data is a copy: the view's pointer was odd, so an 8-byte
            // aligned data pointer proves it was copied, and the values match
            let d = (*t).dl_tensor.data as *const f64;
            assert_eq!((d as usize) % 8, 0);
            assert_eq!(*d.add(4), 4.0);
            (*t).deleter.unwrap()(t);
        }

        // SAFETY: free the value.
        unsafe { crate::jdai_free(v) };
    }

    // ---- import ----

    #[test]
    fn import_row_major_no_strides_uses_memory_in_place() {
        reset();
        let mut data: Vec<i32> = (0..12).collect();
        let mut shape = [3i64, 4];
        // SAFETY: building a tensor over data; the value takes it.
        let mut m = tensor_v(
            data.as_mut_ptr() as *mut c_void,
            KDL_INT,
            32,
            &mut shape,
            ptr::null_mut(),
        );
        let v = {
            // SAFETY: m is live and jdai takes it.
            let p = unsafe { jdai_from_dlpack(&mut m) };
            assert!(!p.is_null());
            p
        };

        // SAFETY: v is live.
        unsafe {
            let a = borrow(v).unwrap().as_ndarray().unwrap();
            assert_eq!(a.dtype, DType::Int32);
            assert_eq!(a.dims, vec![3, 4]);
            assert_eq!(a.order, Order::RowMajor);
            assert_eq!(
                a.bytes(),
                data.iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<u8>>(),
                "in place"
            );
        }

        // a copy still holds it: the deleter has not run
        // SAFETY: clone the value.
        let copy = unsafe { crate::jdai_copy(v) };
        assert_eq!(deleted(), 0);
        // SAFETY: free the original.
        unsafe { crate::jdai_free(v) };
        assert_eq!(deleted(), 0, "the copy still holds it");
        // SAFETY: free the copy; now the deleter runs.
        unsafe { crate::jdai_free(copy) };
        assert_eq!(deleted(), 1);
    }

    #[test]
    fn import_column_major_strides_in_place() {
        reset();
        let mut data: Vec<i32> = (0..12).collect();
        let mut shape = [3i64, 4];
        let mut fs = [1i64, 3];
        // SAFETY: building a tensor over data with column-major strides.
        let mut m = tensor_v(
            data.as_mut_ptr() as *mut c_void,
            KDL_INT,
            32,
            &mut shape,
            fs.as_mut_ptr(),
        );
        // SAFETY: m is live; jdai takes it.
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(!p_is_null(v));
        // SAFETY: v is live.
        unsafe {
            let a = borrow(v).unwrap().as_ndarray().unwrap();
            assert_eq!(a.order, Order::ColMajor);
            // the memory is the source data in place: element 1 is data[1]
            let i1 = i32::from_le_bytes([a.bytes()[4], a.bytes()[5], a.bytes()[6], a.bytes()[7]]);
            assert_eq!(i1, 1);
        }
        // SAFETY: free the value; the deleter runs.
        unsafe { crate::jdai_free(v) };
        assert_eq!(deleted(), 1);
    }

    #[test]
    fn import_strided_is_copied() {
        reset();
        // every second column of a 3x8 array: shape {3,4}, strides {8,2}
        let mut wide: Vec<i32> = (0..24).collect();
        let mut shape = [3i64, 4];
        let mut ss = [8i64, 2];
        // SAFETY: building a strided tensor over wide.
        let mut m = tensor_v(
            wide.as_mut_ptr() as *mut c_void,
            KDL_INT,
            32,
            &mut shape,
            ss.as_mut_ptr(),
        );
        // SAFETY: m is live; jdai takes it (copied, so the deleter runs at once).
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(!p_is_null(v));
        assert_eq!(deleted(), 1, "the deleter ran at once");
        // SAFETY: v is live.
        unsafe {
            let a = borrow(v).unwrap().as_ndarray().unwrap();
            let p = a.bytes().as_ptr() as *const i32;
            // row-major copy of the strided view: p[k] = wide[k*2]
            assert_eq!(*p.add(0), 0);
            assert_eq!(*p.add(1), 2);
            assert_eq!(*p.add(3), 6);
            assert_eq!(*p.add(4), 8);
            assert_eq!(*p.add(11), 22);
        }
        // SAFETY: free the value.
        unsafe { crate::jdai_free(v) };
    }

    #[test]
    fn import_byte_offset_and_zero_dim() {
        reset();
        let mut data: Vec<i32> = (0..12).collect();
        let mut none: Vec<i64> = vec![];
        // SAFETY: a 0-D tensor with a byte offset.
        let mut m = tensor_v(
            data.as_mut_ptr() as *mut c_void,
            KDL_INT,
            32,
            &mut none,
            ptr::null_mut(),
        );
        // set the byte offset to 5 elements
        m.dl_tensor.byte_offset = 4 * 5;
        // SAFETY: m is live; jdai takes it.
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(!p_is_null(v));
        // SAFETY: v is live.
        unsafe {
            let a = borrow(v).unwrap().as_ndarray().unwrap();
            assert_eq!(a.numel(), 1);
            let x = i32::from_le_bytes([a.bytes()[0], a.bytes()[1], a.bytes()[2], a.bytes()[3]]);
            assert_eq!(x, 5);
        }
        // SAFETY: free the value.
        unsafe { crate::jdai_free(v) };
    }

    #[test]
    fn import_refusals_do_not_take_the_tensor() {
        reset();
        let mut data: Vec<i32> = vec![1; 4];
        let mut shape = [2i64, 2];

        // a CUDA device
        // SAFETY: building a tensor on a CUDA device.
        let mut m = tensor_v(
            data.as_mut_ptr() as *mut c_void,
            KDL_INT,
            32,
            &mut shape,
            ptr::null_mut(),
        );
        m.dl_tensor.device.device_type = KDL_CUDA;
        // SAFETY: refused; m is not taken.
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(v.is_null());

        // a bfloat
        // SAFETY: building a bfloat tensor.
        let mut m = tensor_v(
            data.as_mut_ptr() as *mut c_void,
            KDL_BFLOAT,
            16,
            &mut shape,
            ptr::null_mut(),
        );
        // SAFETY: refused.
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(v.is_null());

        // a newer major version
        // SAFETY: building a tensor with a newer major version.
        let mut m = tensor_v(
            data.as_mut_ptr() as *mut c_void,
            KDL_INT,
            32,
            &mut shape,
            ptr::null_mut(),
        );
        m.version.major = DLPACK_MAJOR_VERSION + 1;
        // SAFETY: refused.
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(v.is_null());

        // lanes above 1
        // SAFETY: building a tensor with 4 lanes.
        let mut m = tensor_v(
            data.as_mut_ptr() as *mut c_void,
            KDL_INT,
            32,
            &mut shape,
            ptr::null_mut(),
        );
        m.dl_tensor.dtype.lanes = 4;
        // SAFETY: refused.
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(v.is_null());

        // an odd width
        // SAFETY: building a 24-bit int tensor.
        let mut m = tensor_v(
            data.as_mut_ptr() as *mut c_void,
            KDL_INT,
            24,
            &mut shape,
            ptr::null_mut(),
        );
        // SAFETY: refused.
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(v.is_null());

        // a null shape
        // SAFETY: building a tensor with a null shape.
        let mut m = tensor_v(
            data.as_mut_ptr() as *mut c_void,
            KDL_INT,
            32,
            &mut shape,
            ptr::null_mut(),
        );
        m.dl_tensor.shape = ptr::null_mut();
        // SAFETY: refused.
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(v.is_null());

        // a negative extent
        let mut neg = [-1i64];
        // SAFETY: building a tensor with a negative dimension.
        let mut m = tensor_v(
            data.as_mut_ptr() as *mut c_void,
            KDL_INT,
            32,
            &mut neg,
            ptr::null_mut(),
        );
        // SAFETY: refused.
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(v.is_null());

        // no data
        // SAFETY: building a tensor with null data.
        let mut m = tensor_v(ptr::null_mut(), KDL_INT, 32, &mut shape, ptr::null_mut());
        // SAFETY: refused.
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(v.is_null());

        // a null tensor
        // SAFETY: a null tensor is refused.
        let v = unsafe { jdai_from_dlpack(ptr::null_mut()) };
        assert!(v.is_null());

        assert_eq!(deleted(), 0, "no tensor was taken");
    }

    #[test]
    fn import_an_empty_tensor_with_no_data_is_fine() {
        reset();
        let mut zero = [0i64];
        // SAFETY: an empty tensor (shape {0}) with null data.
        let mut m = tensor_v(ptr::null_mut(), KDL_FLOAT, 32, &mut zero, ptr::null_mut());
        // SAFETY: m is live; jdai takes it.
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(!p_is_null(v));
        // SAFETY: v is live.
        unsafe {
            let a = borrow(v).unwrap().as_ndarray().unwrap();
            assert_eq!(a.numel(), 0);
            assert_eq!(a.dtype, DType::Single);
        }
        // SAFETY: free the value; the deleter runs.
        unsafe { crate::jdai_free(v) };
        assert_eq!(deleted(), 1);
    }

    #[test]
    fn import_unversioned_tensors() {
        reset();
        let mut data: Vec<u32> = (0..12).collect();
        let mut shape = [3i64, 4];
        // SAFETY: building a 0.x tensor.
        let mut m = tensor_0(
            data.as_mut_ptr() as *mut c_void,
            KDL_UINT,
            32,
            &mut shape,
            ptr::null_mut(),
        );
        // SAFETY: m is live; jdai takes it.
        let v = unsafe { jdai_from_dlpack_unversioned(&mut m) };
        assert!(!p_is_null(v));
        // SAFETY: v is live.
        unsafe {
            let a = borrow(v).unwrap().as_ndarray().unwrap();
            assert_eq!(a.dtype, DType::UInt32);
            assert_eq!(a.numel(), 12);
        }
        // SAFETY: free the value; the deleter runs.
        unsafe { crate::jdai_free(v) };
        assert_eq!(deleted(), 1);
    }

    #[test]
    fn import_complex_double_in_place() {
        reset();
        // a complex double tensor: 4 elements, the last (1.5, -2.5)
        let mut z: Vec<u8> = vec![0; 4 * 16];
        // SAFETY: writing the last complex double.
        unsafe {
            let re = (z.as_mut_ptr().add(3 * 16)) as *mut f64;
            let im = (z.as_mut_ptr().add(3 * 16 + 8)) as *mut f64;
            *re = 1.5;
            *im = -2.5;
        }

        let mut shape = [4i64];
        // SAFETY: building a complex-double tensor.
        let mut m = tensor_v(
            z.as_mut_ptr() as *mut c_void,
            KDL_COMPLEX,
            128,
            &mut shape,
            ptr::null_mut(),
        );
        // SAFETY: m is live; jdai takes it.
        let v = unsafe { jdai_from_dlpack(&mut m) };
        assert!(!p_is_null(v));
        // SAFETY: v is live.
        unsafe {
            let a = borrow(v).unwrap().as_ndarray().unwrap();
            assert!(a.complex);
            assert_eq!(a.dtype, DType::Double);
            assert_eq!(a.numel(), 4);
            let im = f64::from_le_bytes([
                a.bytes()[3 * 16 + 8],
                a.bytes()[3 * 16 + 9],
                a.bytes()[3 * 16 + 10],
                a.bytes()[3 * 16 + 11],
                a.bytes()[3 * 16 + 12],
                a.bytes()[3 * 16 + 13],
                a.bytes()[3 * 16 + 14],
                a.bytes()[3 * 16 + 15],
            ]);
            assert_eq!(im, -2.5);
        }
        // SAFETY: free the value; the deleter runs.
        unsafe { crate::jdai_free(v) };
        assert_eq!(deleted(), 1);
    }

    #[test]
    fn export_then_import_round_trips() {
        // an array goes out as a tensor and comes back, byte for byte
        let data: Vec<f64> = (0..30).map(|k| (k as f64) * 0.5).collect();
        let bytes = f64_bytes(&data);
        let v = val_nd(nd_of(
            DType::Double,
            &[5, 6],
            Order::RowMajor,
            false,
            &bytes,
        ));

        // SAFETY: v is live; export it.
        let t = unsafe { jdai_to_dlpack(v) };
        assert!(!t.is_null());
        // SAFETY: t is live; import it back (jdai takes t).
        let back = unsafe { jdai_from_dlpack(t) };
        assert!(!p_is_null(back));

        // SAFETY: both values are live.
        unsafe {
            let a = borrow(v).unwrap().as_ndarray().unwrap();
            let b = borrow(back).unwrap().as_ndarray().unwrap();
            assert_eq!(a.bytes(), b.bytes(), "the same bytes");
            assert_eq!(a.dims, b.dims);
            assert_eq!(a.dtype, b.dtype);
        }

        // SAFETY: free both.
        unsafe {
            crate::jdai_free(v);
            crate::jdai_free(back);
        }
    }

    fn p_is_null(p: *mut jdai_value) -> bool {
        p.is_null()
    }
}
