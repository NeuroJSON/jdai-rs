// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The value tree: JSON-like values, typed N-D arrays and the extensions that
//! carry a BJData marker's payload.

use std::borrow::Cow;
use std::sync::Arc;

use crate::dtype::{f32_to_half, half_to_f32, DType};
use crate::error::{Error, Result};

/// Memory order of an N-D array, as C++ `jdai::Order`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Order {
    /// The last index varies fastest (C, numpy, the BJData default)
    RowMajor,
    /// The first index varies fastest (Fortran, MATLAB)
    ColMajor,
}

/// What keeps a [`Buffer`]'s bytes alive (C++ `Buffer::owner`): an owned
/// block, a file mapped read-only — the zero-copy load path, where a buffer is
/// a view into the mapping and the mapping outlives the file handle — or bytes
/// another library owns, as a DLPack tensor's memory does.
#[derive(Clone)]
pub enum Owner {
    /// Bytes this process owns.
    Bytes(Arc<Vec<u8>>),
    /// A file mapped read-only; the mapping lives as long as any handle.
    Mmap(Arc<jdai_mmap::MappedFile>),
    /// Bytes another library owns, shown through a foreign owner that runs its
    /// callback when the last handle drops (C++ `Buffer::owner`, a
    /// `shared_ptr<void>` with a custom deleter).
    Foreign(Arc<jdai_mmap::ForeignOwner>),
}

impl Owner {
    /// An owner of these bytes.
    pub fn owned(bytes: Vec<u8>) -> Owner {
        Owner::Bytes(Arc::new(bytes))
    }

    /// An owner of a mapped file.
    pub fn mapped(file: jdai_mmap::MappedFile) -> Owner {
        Owner::Mmap(Arc::new(file))
    }

    /// An owner of bytes another library owns.
    pub fn foreign(file: jdai_mmap::ForeignOwner) -> Owner {
        Owner::Foreign(Arc::new(file))
    }

    /// The bytes the owner keeps alive.
    pub fn bytes(&self) -> &[u8] {
        match self {
            Owner::Bytes(b) => b,
            Owner::Mmap(m) => m.as_bytes(),
            Owner::Foreign(f) => f.as_bytes(),
        }
    }
}

impl std::fmt::Debug for Owner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Owner::Bytes(b) => f.debug_tuple("Bytes").field(&b.len()).finish(),
            Owner::Mmap(m) => f.debug_tuple("Mmap").field(&m.len()).finish(),
            Owner::Foreign(fo) => f.debug_tuple("Foreign").field(&fo.len()).finish(),
        }
    }
}

/// A block of bytes an [`NdArray`] holds: owned, or a view into a file mapped
/// private and writable (the zero-copy load path, C++ `Buffer {data, size, owner}`).
///
/// jdai keeps its array memory 64-byte aligned so the SIMD paths can load from
/// it without a peephole; here the owned buffer is an ordinary `Vec<u8>`, and
/// the aligned allocation arrives with the zero-copy file views (a mapping is
/// page-aligned).
#[derive(Debug)]
pub enum Buffer {
    /// Bytes this buffer owns.
    Owned(Vec<u8>),
    /// A large block this buffer owns (4 MiB and up): anonymous memory in
    /// huge pages when the kernel has them to spare, its pages faulted in on
    /// jdai's threads (C++ `allocate_bytes`' large path).
    Large(jdai_mmap::AnonBuf),
    /// A view into an owner's bytes: the bytes are the owner's, the view is
    /// this buffer's. A mutable access materializes an owned copy first (as
    /// C++'s `MAP_PRIVATE` pages copy on write), so writing a view never
    /// touches the file or another view of it.
    View {
        /// What keeps the bytes alive.
        owner: Arc<Owner>,
        /// Where the bytes start in the owner.
        off: usize,
        /// How many bytes.
        len: usize,
    },
}

/// `n` zeroed bytes as a `Vec`, or an error rather than the process's abort
/// when the allocator cannot satisfy `n`: `vec![0u8; n]` ends the process on
/// a failed allocation, and a size a document declares must surface as a
/// catchable error instead — the C++ side throws `std::bad_alloc` there.
pub fn try_zeroed_vec(n: usize) -> Result<Vec<u8>> {
    // The reservation is the fallible step: it proves the allocator can give
    // `n` bytes, so a size a document declares surfaces as a catchable error
    // here instead of the process aborting at the allocation below (the C++
    // side throws `std::bad_alloc`). The reservation is then released and the
    // zeroed vector built in its place: `vec![0u8; n]` asks the allocator for
    // zeroed memory, which on Linux is lazily zeroed pages -- no pass of writes
    // over the whole buffer up front, so a buffer a decode is about to fill
    // costs one pass over it, not two (the reservation reuses the same block).
    // A size beyond physical memory is refused before any allocation: macOS
    // grants it (unreserved), then kills the process as its pages fill.
    jdai_mmap::check_fits_memory(n).map_err(|e| {
        Error::OutOfRange(format!(
            "an allocation of {n} bytes is beyond what this process can get ({e})"
        ))
    })?;
    {
        let mut v: Vec<u8> = Vec::new();
        v.try_reserve(n).map_err(|_| {
            Error::OutOfRange(format!(
                "an allocation of {n} bytes is beyond what this process can get"
            ))
        })?;
    }
    Ok(vec![0u8; n])
}

/// Arrays from this size on take the large-array path (C++ `kLarge`).
const LARGE: usize = 4 << 20;

/// Fault fresh memory in now, a write per 4 KiB page, on jdai's threads: the
/// kernel faults the pages of separate threads in parallel, where one thread
/// filling the array later would take every fault in turn (C++
/// `touch_pages`).
fn touch_pages(p: &mut [u8]) {
    let n = p.len();
    let nt = std::cmp::min(jdai_codecs::parallel::threads(), n >> 20);

    if nt <= 1 {
        p.iter_mut().step_by(4096).for_each(|b| *b = 0);
        return;
    }

    let chunk = n.div_ceil(nt).div_ceil(4096) * 4096;
    std::thread::scope(|s| {
        for c in p.chunks_mut(chunk) {
            s.spawn(move || c.iter_mut().step_by(4096).for_each(|b| *b = 0));
        }
    });
}

/// Zero reused memory on jdai's threads.
fn fill_zero(p: &mut [u8]) {
    let n = p.len();
    let nt = std::cmp::min(jdai_codecs::parallel::threads(), n >> 20);

    if nt <= 1 {
        p.fill(0);
        return;
    }

    let chunk = n.div_ceil(nt).div_ceil(4096) * 4096;
    std::thread::scope(|s| {
        for c in p.chunks_mut(chunk) {
            s.spawn(move || c.fill(0));
        }
    });
}

/// Copy `src` into `dst` (the same length) on jdai's threads when it is
/// large: one thread copying 32 MiB into fresh memory spends most of its time
/// in page faults that several threads take in parallel.
fn copy_parallel(dst: &mut [u8], src: &[u8]) {
    let n = dst.len();
    let nt = std::cmp::min(jdai_codecs::parallel::threads(), n >> 20);

    if nt <= 1 {
        dst.copy_from_slice(src);
        return;
    }

    let chunk = n.div_ceil(nt).div_ceil(4096) * 4096;
    std::thread::scope(|s| {
        for (d, c) in dst.chunks_mut(chunk).zip(src.chunks(chunk)) {
            s.spawn(move || d.copy_from_slice(c));
        }
    });
}

impl Buffer {
    /// `n` zeroed bytes in a large block, its pages faulted in; `None` below
    /// [`LARGE`] or when the mapping fails (then the caller falls back to an
    /// ordinary vector, and an impossible size surfaces as its error).
    fn large(n: usize, zeroed: bool) -> Option<Buffer> {
        if n < LARGE {
            return None;
        }

        // the spare mapping a dropped large buffer left, when it fits (its
        // pages are in already; cleared when zeros are asked for), else a
        // fresh one, its pages faulted in when zeros are asked for (a copy
        // into it faults them itself, in parallel)
        let (mut a, fresh) = jdai_mmap::AnonBuf::reuse_or_zeroed(n).ok()?;

        if zeroed {
            if fresh {
                touch_pages(a.as_mut_bytes());
            } else {
                fill_zero(a.as_mut_bytes());
            }
        }

        Some(Buffer::Large(a))
    }

    /// `n` zeroed bytes whose pages are faulted in only as they are written:
    /// for an array whose declared size its (compressed) data may not fill,
    /// so a short or hostile payload costs the memory it produces, not the
    /// memory it declares.
    ///
    /// # Errors
    ///
    /// As [`Buffer::try_zeroed`].
    pub fn try_lazy_zeroed(n: usize) -> Result<Buffer> {
        if n >= LARGE {
            if let Ok(a) = jdai_mmap::AnonBuf::zeroed(n) {
                return Ok(Buffer::Large(a));
            }
        }

        Ok(Buffer::Owned(try_zeroed_vec(n)?))
    }

    /// `n` bytes for a caller that writes all of them: what they hold until then
    /// is arbitrary (a reused buffer's old contents). `lazy`: the pages of new
    /// memory are faulted in only as they are written, as
    /// [`Buffer::try_lazy_zeroed`].
    pub(crate) fn try_to_fill(n: usize, lazy: bool) -> Result<Buffer> {
        if n >= LARGE {
            if let Ok((mut a, fresh)) = jdai_mmap::AnonBuf::reuse_or_zeroed(n) {
                if fresh && !lazy {
                    touch_pages(a.as_mut_bytes());
                }

                return Ok(Buffer::Large(a));
            }
        }

        Ok(Buffer::Owned(try_zeroed_vec(n)?))
    }

    /// `n` zeroed bytes.
    pub fn zeroed(n: usize) -> Buffer {
        Buffer::large(n, true).unwrap_or_else(|| Buffer::Owned(vec![0u8; n]))
    }

    /// A copy of these bytes, in a large block (copied on jdai's threads) when
    /// it is large.
    pub fn copy_of(src: &[u8]) -> Buffer {
        match Buffer::large(src.len(), false) {
            Some(mut b) => {
                if let Buffer::Large(a) = &mut b {
                    copy_parallel(a.as_mut_bytes(), src);
                }
                b
            }
            None => Buffer::Owned(src.to_vec()),
        }
    }

    /// `n` zeroed bytes, or an error rather than the process's abort when the
    /// allocator cannot satisfy `n`: `vec![0u8; n]` ends the process on a
    /// failed allocation, and a size a document declares must surface as a
    /// catchable error instead — the C++ side throws `std::bad_alloc` there.
    pub fn try_zeroed(n: usize) -> Result<Buffer> {
        if let Some(b) = Buffer::large(n, true) {
            return Ok(b);
        }

        Ok(Buffer::Owned(try_zeroed_vec(n)?))
    }

    /// Takes ownership of these bytes.
    pub fn from_bytes(bytes: Vec<u8>) -> Buffer {
        Buffer::Owned(bytes)
    }

    /// A view of `len` bytes at `off` in `owner`, which keeps them alive.
    pub fn view(owner: Arc<Owner>, off: usize, len: usize) -> Buffer {
        Buffer::View { owner, off, len }
    }

    /// A view of all of `owner`'s bytes — the zero-copy import path, where the
    /// owner is foreign memory (a DLPack tensor) that outlives the view.
    pub fn foreign(owner: Arc<Owner>) -> Buffer {
        let len = owner.bytes().len();
        Buffer::View { owner, off: 0, len }
    }

    /// The bytes.
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Buffer::Owned(b) => b,
            Buffer::Large(a) => a.as_bytes(),
            Buffer::View { owner, off, len } => &owner.bytes()[*off..*off + *len],
        }
    }

    /// The bytes, mutably: a view materializes an owned copy of itself first,
    /// so the owner and any other view of it are untouched.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if let Buffer::View { owner, off, len } = self {
            let bytes = Buffer::copy_of(&owner.bytes()[*off..*off + *len]);
            *self = bytes;
        }

        match self {
            Buffer::Owned(b) => b,
            Buffer::Large(a) => a.as_mut_bytes(),
            // the branch above turned every view into an owned buffer, so this
            // arm is never reached; the borrow checker cannot see that, and an
            // empty slice is returned rather than panicking
            Buffer::View { .. } => &mut [],
        }
    }

    /// The number of bytes.
    pub fn len(&self) -> usize {
        match self {
            Buffer::Owned(b) => b.len(),
            Buffer::Large(a) => a.len(),
            Buffer::View { len, .. } => *len,
        }
    }

    /// Whether the buffer holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drops the bytes.
    pub fn clear(&mut self) {
        match self {
            Buffer::Owned(b) => b.clear(),
            // a view drops itself; the owner keeps the bytes for the others
            Buffer::Large(_) | Buffer::View { .. } => {
                *self = Buffer::Owned(Vec::new());
            }
        }
    }
}

impl Clone for Buffer {
    /// A view clones as a view of the same owner; owned bytes are copied.
    fn clone(&self) -> Buffer {
        match self {
            Buffer::Owned(b) => Buffer::Owned(b.clone()),
            Buffer::Large(a) => Buffer::copy_of(a.as_bytes()),
            Buffer::View { owner, off, len } => Buffer::View {
                owner: Arc::clone(owner),
                off: *off,
                len: *len,
            },
        }
    }
}

impl Default for Buffer {
    fn default() -> Buffer {
        Buffer::Owned(Vec::new())
    }
}

impl PartialEq for Buffer {
    /// The same bytes (a view equals the bytes it shows, wherever they come
    /// from).
    fn eq(&self, o: &Self) -> bool {
        self.as_slice() == o.as_slice()
    }
}

impl Eq for Buffer {}

impl std::ops::Deref for Buffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for Buffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl From<Vec<u8>> for Buffer {
    fn from(bytes: Vec<u8>) -> Buffer {
        Buffer::from_bytes(bytes)
    }
}

/// The most empty rows a structure-of-arrays may have, or an array without
/// elements that is read or written as lists, and the most zero-length elements
/// a counted UBJSON array may have beyond the bytes left.
pub(crate) const MAX_EMPTY_ROWS: u64 = 1 << 20;

/// A typed N-D array, as C++ `jdai::NDArray`.
///
/// A complex array holds interleaved `(real, imaginary)` pairs of the element
/// type, so its bytes are twice [`DType::size`] per element.
#[derive(Clone, Debug, Eq)]
pub struct NdArray {
    /// The element type.
    pub dtype: DType,
    /// The logical dimensions, first index first; at least one.
    pub dims: Vec<u64>,
    /// The memory order.
    pub order: Order,
    /// Whether the elements are complex pairs.
    pub complex: bool,
    /// The elements, in memory order.
    pub buf: Buffer,
}

impl NdArray {
    /// An array of `dtype` and these logical dimensions, zeroed.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] when the element count overflows `usize`, or when
    /// the dimensions are empty.
    pub fn make(dtype: DType, dims: &[u64], order: Order, complex: bool) -> Result<NdArray> {
        if dims.is_empty() {
            return Err(Error::OutOfRange(
                "an N-D array needs at least one dimension".into(),
            ));
        }

        let numel = NdArray::count(dims)?;
        let elem = dtype.size() * if complex { 2 } else { 1 };
        let n = numel
            .checked_mul(elem)
            .ok_or_else(|| Error::OutOfRange("the array is too large".into()))?;

        Ok(NdArray {
            dtype,
            dims: dims.to_vec(),
            order,
            complex,
            buf: Buffer::try_zeroed(n)?,
        })
    }

    /// [`NdArray::make`], its memory faulted in only as it is written (see
    /// [`Buffer::try_lazy_zeroed`]).
    ///
    /// # Errors
    ///
    /// As [`NdArray::make`].
    pub fn make_lazy(dtype: DType, dims: &[u64], order: Order, complex: bool) -> Result<NdArray> {
        let mut a = NdArray::make(dtype, &[0], order, complex)?;
        let numel = NdArray::count(dims)?;
        let n = numel
            .checked_mul(dtype.size() * if complex { 2 } else { 1 })
            .ok_or_else(|| Error::OutOfRange("the array is too large".into()))?;
        a.dims = dims.to_vec();
        a.buf = Buffer::try_lazy_zeroed(n)?;
        Ok(a)
    }

    /// [`NdArray::make`] for a caller that writes every element: what they hold
    /// until then is arbitrary (see [`Buffer::try_to_fill`]).
    pub(crate) fn make_to_fill(
        dtype: DType,
        dims: &[u64],
        order: Order,
        complex: bool,
        lazy: bool,
    ) -> Result<NdArray> {
        let mut a = NdArray::make(dtype, &[0], order, complex)?;
        let n = NdArray::count(dims)?
            .checked_mul(dtype.size() * if complex { 2 } else { 1 })
            .ok_or_else(|| Error::OutOfRange("the array is too large".into()))?;
        a.dims = dims.to_vec();
        a.buf = Buffer::try_to_fill(n, lazy)?;
        Ok(a)
    }

    /// An array around these bytes, which it does not copy.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] when the bytes are not a whole number of elements
    /// for the dimensions.
    pub fn from_bytes(
        dtype: DType,
        dims: Vec<u64>,
        order: Order,
        complex: bool,
        bytes: Vec<u8>,
    ) -> Result<NdArray> {
        NdArray::from_buffer(dtype, dims, order, complex, Buffer::from_bytes(bytes))
    }

    /// An array over this buffer, its length checked as
    /// [`from_bytes`](NdArray::from_bytes) checks it.
    ///
    /// # Errors
    ///
    /// As [`from_bytes`](NdArray::from_bytes).
    pub fn from_buffer(
        dtype: DType,
        dims: Vec<u64>,
        order: Order,
        complex: bool,
        bytes: Buffer,
    ) -> Result<NdArray> {
        let numel = NdArray::count(&dims)?;
        let elem = dtype.size() * if complex { 2 } else { 1 };

        if bytes.len() != numel * elem {
            return Err(Error::OutOfRange(format!(
                "the array holds {} bytes, but {} dimensions of {} need {}",
                bytes.len(),
                dims.len(),
                dtype.name(),
                numel * elem
            )));
        }

        Ok(NdArray {
            dtype,
            dims,
            order,
            complex,
            buf: bytes,
        })
    }

    /// The product of the dimensions, or an error when it overflows `usize`.
    pub(crate) fn count(dims: &[u64]) -> Result<usize> {
        let mut n: usize = 1;
        for &d in dims {
            n = n
                .checked_mul(d as usize)
                .filter(|_| d <= usize::MAX as u64)
                .ok_or_else(|| Error::OutOfRange("the array is too large".into()))?;
        }
        Ok(n)
    }

    /// An error when an array of these dimensions has no elements and yet stands
    /// for more than [`MAX_EMPTY_ROWS`] lists (`[1000000000, 0]`), asked before
    /// `what` ("json") gives them one by one.
    pub(crate) fn check_rows(dims: &[u64], what: &str) -> Result<()> {
        if !dims.contains(&0) {
            return Ok(());
        }
        let (mut rows, mut lists) = (1u64, 0u64);
        for &d in dims.iter().take_while(|&&d| d != 0) {
            rows = rows.saturating_mul(d);
            lists = lists.saturating_add(rows);
        }
        if lists > MAX_EMPTY_ROWS {
            return Err(Error::bad(format!(
                "{what}: an array without elements has too many empty rows ({lists}) for lists"
            )));
        }
        Ok(())
    }

    /// The number of elements.
    pub fn numel(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }

    /// Bytes per element, twice [`DType::size`] for a complex array.
    pub fn elem_size(&self) -> usize {
        self.dtype.size() * if self.complex { 2 } else { 1 }
    }

    /// The number of bytes.
    pub fn nbytes(&self) -> usize {
        self.numel() * self.elem_size()
    }

    /// The elements.
    pub fn bytes(&self) -> &[u8] {
        &self.buf
    }

    /// The elements, mutably.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.buf
    }

    /// Whether the memory is the same in both orders: at most one extent above
    /// 1.
    pub fn order_free(&self) -> bool {
        self.dims.iter().filter(|&&d| d > 1).count() <= 1
    }

    /// Element `k` in memory order as a double; the real part when complex.
    pub fn get(&self, k: usize) -> f64 {
        let es = self.elem_size();
        let q = &self.buf[k * es..k * es + self.dtype.size()];
        element_as_f64(self.dtype, q)
    }

    /// This array in `order`: the same memory when it already is so (or is
    /// order-free), else a copy with the axes laid out the other way. The
    /// logical dimensions do not change.
    pub fn to_order(&self, order: Order) -> NdArray {
        if self.order == order || self.order_free() {
            let mut r = self.clone();
            r.order = order;
            return r;
        }

        let n = self.dims.len();
        let dst = strides(&self.dims, order);

        let mut out = NdArray {
            dtype: self.dtype,
            dims: self.dims.clone(),
            order,
            complex: self.complex,
            buf: Buffer::zeroed(self.nbytes()),
        };

        // walk the source in its own memory order, so the reads run straight
        // through it and only the writes jump
        let es = self.elem_size();
        let first = match self.order {
            Order::RowMajor => n - 1,
            Order::ColMajor => 0,
        };
        let mut idx = vec![0usize; n];

        for p in 0..self.numel() {
            let mut d = 0usize;
            for k in 0..n {
                d += idx[k] * dst[k];
            }
            out.buf.as_mut_slice()[d * es..d * es + es]
                .copy_from_slice(&self.buf[p * es..p * es + es]);

            // carry into the next axis of the memory order, starting from the
            // fastest one, and stop once it wraps around past the slowest
            let mut m = first;
            loop {
                idx[m] += 1;
                if idx[m] < self.dims[m] as usize {
                    break;
                }
                idx[m] = 0;
                let next = match self.order {
                    Order::RowMajor => m.checked_sub(1),
                    Order::ColMajor => (m + 1 < n).then_some(m + 1),
                };
                match next {
                    Some(nx) => m = nx,
                    None => break,
                }
            }
        }

        out
    }
}

impl PartialEq for NdArray {
    /// Deep equality as C++ `NDArray::operator==`: the same element type,
    /// complexity and dimensions, and the same elements — converting one to the
    /// other's memory order first when they differ and the layout is not
    /// order-free, so a row-major and a column-major view of one array are equal.
    fn eq(&self, o: &Self) -> bool {
        if self.dtype != o.dtype || self.complex != o.complex || self.dims != o.dims {
            return false;
        }

        if self.order == o.order || self.order_free() {
            return self.nbytes() == 0 || self.bytes() == o.bytes();
        }

        let c = o.to_order(self.order);
        self.nbytes() == 0 || self.bytes() == c.bytes()
    }
}

/// The stride of each axis: the product of the extents before it in the memory
/// order, so the last axis is fastest when row major and the first when column
/// major.
fn strides(dims: &[u64], order: Order) -> Vec<usize> {
    let n = dims.len();
    let mut st = vec![0usize; n];

    match order {
        Order::RowMajor => {
            let mut acc = 1usize;
            for k in (0..n).rev() {
                st[k] = acc;
                acc *= dims[k] as usize;
            }
        }
        Order::ColMajor => {
            let mut acc = 1usize;
            for k in 0..n {
                st[k] = acc;
                acc *= dims[k] as usize;
            }
        }
    }

    st
}

/// One element of `dtype` read as a double, the way C++ `NDArray::get` does.
fn element_as_f64(dtype: DType, q: &[u8]) -> f64 {
    let mut b = [0u8; 8];
    b[..q.len()].copy_from_slice(q);

    match dtype {
        DType::Int8 => i64::from(b[0] as i8) as f64,
        DType::UInt8 | DType::Bool | DType::Char | DType::Byte => f64::from(b[0]),
        DType::Int16 => i64::from(i16::from_le_bytes([b[0], b[1]])) as f64,
        DType::UInt16 => f64::from(u16::from_le_bytes([b[0], b[1]])),
        DType::Int32 => i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])) as f64,
        DType::UInt32 => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        DType::Int64 => i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64,
        DType::UInt64 => u64::from_le_bytes(b) as f64,
        DType::Half => f64::from(half_to_f32(u16::from_le_bytes([b[0], b[1]]))),
        DType::Single => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        DType::Double => f64::from_le_bytes(b),
    }
}

/// A BJData extension value (`E`): a type id and its payload.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Extension {
    /// The type id.
    pub type_id: u64,
    /// The payload bytes.
    pub bytes: Vec<u8>,
}

/// A number, with the element type it was read or written as.
///
/// The element type decides how the number prints and what it converts to, so
/// it travels with the value: an `int32` 1 is not a `double` 1.0.
#[derive(Clone, Copy)]
pub struct Number {
    kind: NumKind,
    dtype: DType,
}

#[derive(Clone, Copy)]
enum NumKind {
    Int(i64),
    Uint(u64),
    Float(f64),
}

impl Number {
    /// A signed integer of `dtype`.
    pub fn int(v: i64, dtype: DType) -> Number {
        Number {
            kind: NumKind::Int(v),
            dtype,
        }
    }

    /// An unsigned integer of `dtype`.
    pub fn uint(v: u64, dtype: DType) -> Number {
        Number {
            kind: NumKind::Uint(v),
            dtype,
        }
    }

    /// A floating-point number of `dtype` (half, single or double).
    pub fn float(v: f64, dtype: DType) -> Number {
        Number {
            kind: NumKind::Float(v),
            dtype,
        }
    }

    /// The element type.
    pub fn dtype(self) -> DType {
        self.dtype
    }

    /// Whether this is an integer of an integer element type.
    pub fn is_integer(self) -> bool {
        !matches!(self.kind, NumKind::Float(_))
    }

    /// Whether this is an unsigned integer.
    pub fn is_unsigned(self) -> bool {
        matches!(self.kind, NumKind::Uint(_))
    }

    /// The value as a double.
    pub fn as_f64(self) -> f64 {
        match self.kind {
            NumKind::Int(i) => i as f64,
            NumKind::Uint(u) => u as f64,
            NumKind::Float(d) => d,
        }
    }

    /// The value as an `i64`, truncating a floating-point number as
    /// nlohmann/json does.
    pub fn as_i64(self) -> i64 {
        match self.kind {
            NumKind::Int(i) => i,
            NumKind::Uint(u) => u as i64,
            NumKind::Float(d) => d as i64,
        }
    }

    /// The value as a `u64`, truncating as [`Number::as_i64`] does.
    pub fn as_u64(self) -> u64 {
        match self.kind {
            NumKind::Int(i) => i as u64,
            NumKind::Uint(u) => u,
            NumKind::Float(d) => d as u64,
        }
    }

    /// The value as an `f32`, through half precision for [`DType::Half`].
    pub fn as_f32(self) -> f32 {
        match self.dtype {
            DType::Half => half_to_f32(f32_to_half(self.as_f64() as f32)),
            DType::Single => self.as_f64() as f32,
            _ => self.as_f64() as f32,
        }
    }

    /// The shortest text that reads back as this number.
    pub fn text(self) -> String {
        match self.kind {
            NumKind::Int(i) => i.to_string(),
            NumKind::Uint(u) => u.to_string(),
            NumKind::Float(d) => crate::ryu::real_f64(d),
        }
    }
}

impl PartialEq for Number {
    fn eq(&self, o: &Self) -> bool {
        // the element type is part of the value: an int32 1 is not a double 1.0
        self.dtype == o.dtype
            && match (self.kind, o.kind) {
                (NumKind::Int(a), NumKind::Int(b)) => a == b,
                (NumKind::Uint(a), NumKind::Uint(b)) => a == b,
                (NumKind::Float(a), NumKind::Float(b)) => a == b || (a.is_nan() && b.is_nan()),
                _ => false,
            }
    }
}

impl std::fmt::Debug for Number {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Number({}, {})", self.text(), self.dtype.name())
    }
}

impl std::fmt::Display for Number {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text())
    }
}

/// An object's member name: the key's bytes as they are. This is the C++
/// `std::string` key's equal — it holds bytes that are not UTF-8, so a document
/// with such a key round-trips exactly and writes byte-identically.
///
/// Equality and hashing are on the **raw bytes**, never on a lossy conversion
/// (which would make `a\xff` and `a\xfe` compare equal). The only lossy view is
/// [`Key::to_str_lossy`], for display and the few places that genuinely need a
/// Rust `&str`; there is no `Deref` to `str`, so a key can never turn lossy by
/// accident.
#[derive(Clone, Default)]
pub struct Key(Arc<[u8]>);

impl Key {
    /// The key's bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// The key as text, bytes that are not UTF-8 becoming U+FFFD. The one lossy
    /// view of a key; prefer [`Key::as_bytes`], or compare keys directly.
    pub fn to_str_lossy(&self) -> std::borrow::Cow<'_, str> {
        String::from_utf8_lossy(&self.0)
    }

    /// The shared allocation holding the key's bytes (the C interface keeps
    /// a NUL-terminated copy per allocation, as long as the key lives).
    pub fn shared(&self) -> &Arc<[u8]> {
        &self.0
    }
}

impl From<&str> for Key {
    fn from(s: &str) -> Key {
        Key(Arc::from(s.as_bytes()))
    }
}

impl From<String> for Key {
    fn from(s: String) -> Key {
        Key(Arc::from(s.into_bytes()))
    }
}

impl From<&[u8]> for Key {
    fn from(s: &[u8]) -> Key {
        Key(Arc::from(s))
    }
}

impl From<Vec<u8>> for Key {
    fn from(s: Vec<u8>) -> Key {
        Key(s.into())
    }
}

impl From<Arc<[u8]>> for Key {
    fn from(s: Arc<[u8]>) -> Key {
        Key(s)
    }
}

/// Equality on the raw bytes.
impl PartialEq for Key {
    fn eq(&self, o: &Key) -> bool {
        self.0 == o.0
    }
}

impl Eq for Key {}

/// A key is looked up by its bytes (hashing agrees: both hash the bytes).
impl std::borrow::Borrow<[u8]> for Key {
    fn borrow(&self) -> &[u8] {
        &self.0
    }
}

/// Hashing on the raw bytes, consistent with [`PartialEq`].
impl std::hash::Hash for Key {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

/// Comparison with text compares the bytes, so `k == key` works for a
/// `key: &str` and a `k: &Key`.
impl PartialEq<str> for Key {
    fn eq(&self, o: &str) -> bool {
        self.0.as_ref() == o.as_bytes()
    }
}

impl PartialEq<&str> for Key {
    fn eq(&self, o: &&str) -> bool {
        self.0.as_ref() == o.as_bytes()
    }
}

impl PartialEq<String> for Key {
    fn eq(&self, o: &String) -> bool {
        self.0.as_ref() == o.as_bytes()
    }
}

impl PartialEq<&String> for Key {
    fn eq(&self, o: &&String) -> bool {
        self.0.as_ref() == o.as_bytes()
    }
}

impl PartialEq<Key> for str {
    fn eq(&self, o: &Key) -> bool {
        self.as_bytes() == o.0.as_ref()
    }
}

impl PartialEq<Key> for &str {
    fn eq(&self, o: &Key) -> bool {
        self.as_bytes() == o.0.as_ref()
    }
}

impl PartialEq<Key> for String {
    fn eq(&self, o: &Key) -> bool {
        self.as_bytes() == o.0.as_ref()
    }
}

/// Debug and Display are the lossy view — the bytes are the truth.
impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.to_str_lossy())
    }
}

impl std::fmt::Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_str_lossy())
    }
}

/// The members of a [`Value::Object`], in insertion order.
///
/// It reads as the `Vec` of `(key, value)` pairs it holds. A lookup by name
/// ([`Members::get`], [`Members::position`]) of an object of
/// [`Members::INDEX_FROM`] members or more builds a hash index of the names on
/// first use, so later lookups take constant time; [`Members::insert`] and
/// [`Members::push`] keep the index, and any other change through the `Vec`
/// drops it (to be rebuilt by the next lookup). With duplicate names, a lookup
/// finds the first, as a scan would.
#[derive(Default)]
pub struct Members {
    items: Vec<(Key, Value)>,
    index: std::sync::OnceLock<std::collections::HashMap<Key, usize>>,
}

impl Members {
    /// The size from which lookups use a hash index instead of a scan.
    pub const INDEX_FROM: usize = 16;

    /// No members.
    pub fn new() -> Members {
        Members::default()
    }

    /// No members, with room for `n`.
    pub fn with_capacity(n: usize) -> Members {
        Members {
            items: Vec::with_capacity(n),
            index: Default::default(),
        }
    }

    /// The pairs as a `Vec`, taking them out.
    pub fn into_vec(mut self) -> Vec<(Key, Value)> {
        std::mem::take(&mut self.items)
    }

    fn index(&self) -> &std::collections::HashMap<Key, usize> {
        self.index.get_or_init(|| {
            let mut m = std::collections::HashMap::with_capacity(self.items.len());
            for (i, (k, _)) in self.items.iter().enumerate() {
                m.entry(k.clone()).or_insert(i);
            }
            m
        })
    }

    /// The position of the first member named `key`.
    pub fn position(&self, key: &[u8]) -> Option<usize> {
        if self.items.len() < Self::INDEX_FROM {
            return self.items.iter().position(|(k, _)| k.as_bytes() == key);
        }
        self.index().get(key).copied()
    }

    /// The value of the first member named `key`.
    pub fn get(&self, key: &[u8]) -> Option<&Value> {
        self.position(key).map(|i| &self.items[i].1)
    }

    /// The value of the first member named `key`, to change.
    pub fn get_mut(&mut self, key: &[u8]) -> Option<&mut Value> {
        self.position(key).map(|i| &mut self.items[i].1)
    }

    /// The value of the `i`-th member, to change (the names, and so the
    /// index, stay as they are).
    pub fn value_at_mut(&mut self, i: usize) -> &mut Value {
        &mut self.items[i].1
    }

    /// The values, to change in place (the index stays).
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut Value> {
        self.items.iter_mut().map(|(_, v)| v)
    }

    /// Appends a member (even if one of that name exists), keeping the index.
    pub fn push(&mut self, kv: (Key, Value)) {
        let i = self.items.len();
        if let Some(m) = self.index.get_mut() {
            m.entry(kv.0.clone()).or_insert(i);
        }
        self.items.push(kv);
    }

    /// Sets the value of the member named `key`, appending it when absent;
    /// returns the value it replaced.
    pub fn insert(&mut self, key: Key, v: Value) -> Option<Value> {
        match self.position(key.as_bytes()) {
            Some(i) => Some(std::mem::replace(&mut self.items[i].1, v)),
            None => {
                self.push((key, v));
                None
            }
        }
    }
}

/// These members with one of each name: the first one's place, the last one's
/// value.
pub(crate) fn last_wins(m: Vec<(Key, Value)>) -> Vec<(Key, Value)> {
    let unique = if m.len() <= Members::INDEX_FROM {
        (1..m.len()).all(|i| m[..i].iter().all(|(k, _)| *k != m[i].0))
    } else {
        let mut seen = std::collections::HashSet::with_capacity(m.len());
        m.iter().all(|(k, _)| seen.insert(k.as_bytes()))
    };

    if unique {
        return m;
    }

    let mut out = Members::with_capacity(m.len());
    for (k, v) in m {
        out.insert(k, v);
    }
    out.into_vec()
}

impl Clone for Members {
    fn clone(&self) -> Members {
        Members {
            items: self.items.clone(),
            index: self.index.clone(),
        }
    }
}

impl std::ops::Deref for Members {
    type Target = Vec<(Key, Value)>;
    fn deref(&self) -> &Vec<(Key, Value)> {
        &self.items
    }
}

/// Changing the pairs through the `Vec` drops the index.
impl std::ops::DerefMut for Members {
    fn deref_mut(&mut self) -> &mut Vec<(Key, Value)> {
        self.index.take();
        &mut self.items
    }
}

impl From<Vec<(Key, Value)>> for Members {
    fn from(items: Vec<(Key, Value)>) -> Members {
        Members {
            items,
            index: Default::default(),
        }
    }
}

impl FromIterator<(Key, Value)> for Members {
    fn from_iter<I: IntoIterator<Item = (Key, Value)>>(it: I) -> Members {
        Members::from(it.into_iter().collect::<Vec<_>>())
    }
}

impl IntoIterator for Members {
    type Item = (Key, Value);
    type IntoIter = std::vec::IntoIter<(Key, Value)>;
    fn into_iter(mut self) -> Self::IntoIter {
        std::mem::take(&mut self.items).into_iter()
    }
}

impl<'a> IntoIterator for &'a Members {
    type Item = &'a (Key, Value);
    type IntoIter = std::slice::Iter<'a, (Key, Value)>;
    fn into_iter(self) -> Self::IntoIter {
        self.items.iter()
    }
}

impl PartialEq for Members {
    fn eq(&self, o: &Members) -> bool {
        self.items.len() == o.items.len()
            && self
                .items
                .iter()
                .zip(o.items.iter())
                .all(|((ka, va), (kb, vb))| ka == kb && va == vb)
    }
}

impl std::fmt::Debug for Members {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.items.fmt(f)
    }
}

/// The payload of a [`Value::Array`]: the items, and whether the list is marked
/// as **records** — a struct array's items, which writers may store as a
/// structure-of-arrays even under [`WriteOptions::soa_records_only`](crate::bjwrite::WriteOptions)
/// (C++ jdai's `Value::set_records`).
#[derive(Clone, Default)]
pub struct Recs {
    /// The list's items.
    pub items: Vec<Value>,
    /// Whether the list is a struct array's records.
    pub records: bool,
}

/// Free values without recursing into them: the children of a list or an
/// object this drop owns alone go on a work list instead of being dropped
/// inside their parent's drop, so a value nested a million deep (as a jq
/// `reduce` can build) does not overflow the stack when it is freed.
fn drop_flat(mut work: Vec<Value>) {
    while let Some(v) = work.pop() {
        match v {
            Value::Array(a) => {
                if let Ok(mut r) = Arc::try_unwrap(a) {
                    work.append(&mut r.items);
                }
            }
            Value::Object(m) => {
                if let Ok(mut m) = Arc::try_unwrap(m) {
                    work.extend(std::mem::take(&mut m.items).into_iter().map(|(_, x)| x));
                }
            }
            _ => {}
        }
    }
}

impl Drop for Recs {
    fn drop(&mut self) {
        // only containers need the work list; a list of scalars drops as usual
        if self
            .items
            .iter()
            .any(|x| matches!(x, Value::Array(_) | Value::Object(_)))
        {
            drop_flat(std::mem::take(&mut self.items));
        }
    }
}

impl Drop for Members {
    fn drop(&mut self) {
        if self
            .items
            .iter()
            .any(|(_, x)| matches!(x, Value::Array(_) | Value::Object(_)))
        {
            drop_flat(
                std::mem::take(&mut self.items)
                    .into_iter()
                    .map(|(_, x)| x)
                    .collect(),
            );
        }
    }
}

impl Recs {
    /// A plain (unmarked) list of these items.
    pub fn new(items: Vec<Value>) -> Recs {
        Recs {
            items,
            records: false,
        }
    }

    /// A list marked as records (a struct array's items).
    pub fn records(items: Vec<Value>) -> Recs {
        Recs {
            items,
            records: true,
        }
    }

    /// The items as a slice.
    pub fn as_slice(&self) -> &[Value] {
        &self.items
    }
}

/// The bytes of a string value, shared: a clone holds the same allocation.
///
/// It reads as a `&[u8]`. [`Str::append`] adds to one nothing else holds in
/// place, with room left for more, so building a string piece by piece takes
/// linear time.
#[derive(Clone)]
pub struct Str(StrBuf);

#[derive(Clone)]
enum StrBuf {
    /// Exactly the bytes, as every string starts.
    Exact(Arc<[u8]>),
    /// A string appended to, with room for more.
    Grown(Arc<Vec<u8>>),
}

impl Str {
    /// The string's bytes.
    pub fn as_bytes(&self) -> &[u8] {
        match &self.0 {
            StrBuf::Exact(b) => b,
            StrBuf::Grown(b) => b,
        }
    }

    /// The allocation the bytes are in; None for a string with room for more
    /// (see [`Str::append`]), which is in one of another type.
    pub fn exact(&self) -> Option<&Arc<[u8]>> {
        match &self.0 {
            StrBuf::Exact(b) => Some(b),
            StrBuf::Grown(_) => None,
        }
    }

    /// The bytes as an allocation of exactly them: the string's own, or a copy
    /// if it has room for more.
    pub fn shared(&self) -> Arc<[u8]> {
        match &self.0 {
            StrBuf::Exact(b) => b.clone(),
            StrBuf::Grown(b) => Arc::from(b.as_slice()),
        }
    }

    /// Whether two strings are one allocation.
    pub fn same(&self, o: &Str) -> bool {
        match (&self.0, &o.0) {
            (StrBuf::Exact(a), StrBuf::Exact(b)) => Arc::ptr_eq(a, b),
            (StrBuf::Grown(a), StrBuf::Grown(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Adds bytes at the end.
    pub fn append(&mut self, more: &[u8]) {
        /// A string shorter than this is copied, leaving no room.
        const SMALL: usize = 256;
        let len = self.len() + more.len();
        let unshared = match &mut self.0 {
            StrBuf::Grown(b) => match Arc::get_mut(b) {
                Some(v) => return v.extend_from_slice(more),
                None => false,
            },
            StrBuf::Exact(b) => Arc::get_mut(b).is_some(),
        };
        // one that is held elsewhere may be appended to only this once
        let grow = unshared && len >= SMALL;
        let mut buf = Vec::with_capacity(if grow { 2 * len } else { len });
        buf.extend_from_slice(self);
        buf.extend_from_slice(more);
        self.0 = if grow {
            StrBuf::Grown(Arc::new(buf))
        } else {
            StrBuf::Exact(buf.into())
        };
    }
}

impl Default for Str {
    fn default() -> Str {
        Str(StrBuf::Exact(Arc::default()))
    }
}

impl std::ops::Deref for Str {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl AsRef<[u8]> for Str {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl From<&[u8]> for Str {
    fn from(s: &[u8]) -> Str {
        Str::from(Arc::from(s))
    }
}

impl From<Vec<u8>> for Str {
    fn from(s: Vec<u8>) -> Str {
        Str::from(Arc::from(s))
    }
}

impl From<Arc<[u8]>> for Str {
    fn from(buf: Arc<[u8]>) -> Str {
        Str(StrBuf::Exact(buf))
    }
}

/// Equality on the bytes.
impl PartialEq for Str {
    fn eq(&self, o: &Str) -> bool {
        self.as_bytes() == o.as_bytes()
    }
}

impl Eq for Str {}

impl std::fmt::Debug for Str {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_bytes().fmt(f)
    }
}

/// A value of any of jdai's formats: null, boolean, number, string, list,
/// object, N-D array, extension or big number.
///
/// The lists, objects, N-D arrays, extensions and strings live behind an [`Arc`],
/// so cloning a value is cheap and changing one through `&mut` copies the
/// payload only when someone else holds it — the copy-on-write of C++ jdai.
#[derive(Clone, Default)]
pub enum Value {
    /// `null`
    #[default]
    Null,
    /// `true` / `false`
    Bool(bool),
    /// A number of an element type
    Number(Number),
    /// A string: the bytes as they were read. A JSON string that held bytes
    /// that are not UTF-8 keeps them (as C++'s `std::string` does), so a round
    /// trip is exact; [`Value::as_str`] reads it as text where it is UTF-8.
    String(Str),
    /// A list (its items, and whether it is a struct array's records)
    Array(Arc<Recs>),
    /// An object: members in insertion order. A member's name is a [`Key`], the
    /// key's bytes as they are (a non-UTF-8 key round-trips, as C++'s keeps it).
    Object(Arc<Members>),
    /// A typed N-D array
    Nd(Arc<NdArray>),
    /// A BJData extension (`E`)
    Ext(Arc<Extension>),
    /// A number too large for a double, or a JData byte stream (`H`): kept as
    /// its raw bytes, which need not be UTF-8 (C++ keeps them in a `std::string`)
    BigNum(Str),
}

impl Value {
    /// The null value.
    pub fn null() -> Value {
        Value::Null
    }

    /// An empty list.
    pub fn array() -> Value {
        Value::Array(Arc::new(Recs::default()))
    }

    /// A list of these items.
    pub fn list(items: Vec<Value>) -> Value {
        Value::Array(Arc::new(Recs::new(items)))
    }

    /// A list marked as records — a struct array's items, which writers may
    /// store as a structure-of-arrays even under `soa_records_only` (C++ jdai's
    /// `Value::set_records`).
    pub fn records(items: Vec<Value>) -> Value {
        Value::Array(Arc::new(Recs::records(items)))
    }

    /// An empty object.
    pub fn object() -> Value {
        Value::Object(Arc::new(Members::new()))
    }

    /// An object of these members, in this order. The key may be anything that
    /// turns into a [`Key`] without loss (`&str`, `String`, the bytes) -- the
    /// conversion is the bytes themselves, never a lossy one.
    pub fn map<K: Into<Key>>(members: Vec<(K, Value)>) -> Value {
        Value::Object(Arc::new(
            members.into_iter().map(|(k, v)| (k.into(), v)).collect(),
        ))
    }

    /// A string, from text.
    pub fn string(s: impl AsRef<str>) -> Value {
        Value::String(Str::from(s.as_ref().as_bytes()))
    }

    /// A string, from its bytes as they were read — a JSON string that held
    /// bytes that are not UTF-8 keeps them, so a round trip is exact (as C++'s
    /// `std::string` does).
    pub fn string_bytes(s: impl AsRef<[u8]>) -> Value {
        Value::String(Str::from(s.as_ref()))
    }

    /// A number of `dtype` with this double value.
    pub fn number(dtype: DType, d: f64) -> Value {
        if dtype.is_signed() {
            Value::Number(Number::int(d as i64, dtype))
        } else if dtype.is_integer() {
            Value::Number(Number::uint(d as u64, dtype))
        } else {
            Value::Number(Number::float(d, dtype))
        }
    }

    /// A signed integer of `dtype` (int64 by default).
    pub fn integer(i: i64, dtype: DType) -> Value {
        if dtype.is_signed() {
            Value::Number(Number::int(i, dtype))
        } else if dtype.is_integer() {
            Value::Number(Number::uint(i as u64, dtype))
        } else {
            Value::Number(Number::float(i as f64, dtype))
        }
    }

    /// An unsigned integer of `dtype` (uint64 by default).
    pub fn uinteger(u: u64, dtype: DType) -> Value {
        if dtype.is_signed() {
            Value::Number(Number::int(u as i64, dtype))
        } else if dtype.is_integer() {
            Value::Number(Number::uint(u, dtype))
        } else {
            Value::Number(Number::float(u as f64, dtype))
        }
    }

    /// An N-D array value.
    pub fn nd(a: NdArray) -> Value {
        Value::Nd(Arc::new(a))
    }

    /// A BJData extension value.
    pub fn extension(type_id: u64, bytes: Vec<u8>) -> Value {
        Value::Ext(Arc::new(Extension { type_id, bytes }))
    }

    /// A number too large for a double, or a JData byte stream, as its bytes.
    pub fn bignum(text: impl AsRef<[u8]>) -> Value {
        Value::BigNum(Str::from(text.as_ref()))
    }

    /// What the value is, as C++ `kind()`.
    pub fn kind(&self) -> Kind {
        match self {
            Value::Null => Kind::Null,
            Value::Bool(_) => Kind::Bool,
            Value::Number(_) => Kind::Number,
            Value::String(_) => Kind::String,
            Value::Array(_) => Kind::Array,
            Value::Object(_) => Kind::Object,
            Value::Nd(_) => Kind::Nd,
            Value::Ext(_) => Kind::Ext,
            Value::BigNum(_) => Kind::BigNum,
        }
    }

    /// The name of what the value is: `null`, `boolean`, `number`, `string`,
    /// `array`, `object`, `ndarray`, `extension`, `bignum`.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
            Value::Nd(_) => "ndarray",
            Value::Ext(_) => "extension",
            Value::BigNum(_) => "bignum",
        }
    }

    /// The element type of a number, or the type of a boolean, string or N-D
    /// array; double for the other kinds.
    pub fn dtype(&self) -> DType {
        match self {
            Value::Number(n) => n.dtype(),
            Value::Bool(_) => DType::Bool,
            Value::String(_) => DType::Char,
            Value::Nd(a) => a.dtype,
            _ => DType::Double,
        }
    }

    /// Whether the value is null.
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// Whether the value is a boolean.
    pub fn is_bool(&self) -> bool {
        matches!(self, Value::Bool(_))
    }

    /// Whether the value is a number.
    pub fn is_number(&self) -> bool {
        matches!(self, Value::Number(_))
    }

    /// Whether the value is a string.
    pub fn is_string(&self) -> bool {
        matches!(self, Value::String(_))
    }

    /// Whether the value is a list.
    pub fn is_array(&self) -> bool {
        matches!(self, Value::Array(_))
    }

    /// Whether the value is a list marked as records (a struct array's items;
    /// C++ jdai's `Value::records`).
    pub fn is_records(&self) -> bool {
        matches!(self, Value::Array(a) if a.records)
    }

    /// Marks a list as records (a struct array's items), so writers may store
    /// it as a structure-of-arrays even under `soa_records_only` (C++ jdai's
    /// `Value::set_records`). A value that is not a list is left alone.
    pub fn set_records(&mut self, r: bool) {
        if let Value::Array(a) = self {
            // copy-on-write: only rebuild the payload when someone else holds it
            let old = Arc::make_mut(a);
            old.records = r;
        }
    }

    /// Whether the value is an object.
    pub fn is_object(&self) -> bool {
        matches!(self, Value::Object(_))
    }

    /// Whether the value is an N-D array.
    pub fn is_ndarray(&self) -> bool {
        matches!(self, Value::Nd(_))
    }

    /// Whether the value is a BJData extension.
    pub fn is_extension(&self) -> bool {
        matches!(self, Value::Ext(_))
    }

    /// Whether the value is a big number.
    pub fn is_bignum(&self) -> bool {
        matches!(self, Value::BigNum(_))
    }

    /// Whether the value is a number of an integer element type.
    pub fn is_integer(&self) -> bool {
        matches!(self, Value::Number(n) if n.is_integer())
    }

    /// Whether the value is an unsigned integer.
    pub fn is_unsigned(&self) -> bool {
        matches!(self, Value::Number(n) if n.is_unsigned())
    }

    /// Whether the value is a number of a floating-point element type.
    pub fn is_float(&self) -> bool {
        matches!(self, Value::Number(n) if !n.is_integer())
    }

    /// Whether the value is null, a boolean, a number, a string or a big number.
    pub fn is_primitive(&self) -> bool {
        matches!(
            self,
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::BigNum(_)
        )
    }

    /// Whether the value is a list, an object or an N-D array.
    pub fn is_structured(&self) -> bool {
        matches!(self, Value::Array(_) | Value::Object(_) | Value::Nd(_))
    }

    /// The number of items, members or elements: 1 for a scalar, 0 for null.
    pub fn size(&self) -> usize {
        match self {
            Value::Null => 0,
            Value::Array(a) => a.items.len(),
            Value::Object(o) => o.len(),
            Value::Nd(a) => a.numel(),
            _ => 1,
        }
    }

    /// Whether the value holds no items, members or elements.
    pub fn is_empty(&self) -> bool {
        self.size() == 0
    }

    /// The value as a boolean; a number is true when it is not zero.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for any other kind.
    pub fn as_bool(&self) -> Result<bool> {
        match self {
            Value::Bool(b) => Ok(*b),
            Value::Number(n) => Ok(n.as_f64() != 0.0),
            _ => Err(self.wrong("a boolean")),
        }
    }

    /// The value as a double: a number or a boolean.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for any other kind.
    pub fn as_double(&self) -> Result<f64> {
        match self {
            Value::Number(n) => Ok(n.as_f64()),
            Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            _ => Err(self.wrong("a number")),
        }
    }

    /// The value as an `i64`.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a kind that is not a number, [`Error::OutOfRange`]
    /// when a floating-point number does not fit.
    pub fn as_i64(&self) -> Result<i64> {
        match self {
            Value::Number(n) => Ok(n.as_i64()),
            _ => Err(self.wrong("a number")),
        }
    }

    /// The value as a `u64`.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for a kind that is not a number, [`Error::OutOfRange`]
    /// for a negative or too large one.
    pub fn as_u64(&self) -> Result<u64> {
        match self {
            Value::Number(n) if n.is_unsigned() => Ok(n.as_u64()),
            Value::Number(n) => {
                let i = n.as_i64();
                if i < 0 {
                    Err(Error::OutOfRange(format!("the number {} does not fit", i)))
                } else {
                    Ok(i as u64)
                }
            }
            _ => Err(self.wrong("a number")),
        }
    }

    /// The text of a string or a big number.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for any other kind.
    pub fn as_str(&self) -> Result<&str> {
        match self {
            Value::String(s) => std::str::from_utf8(s).map_err(|_| self.wrong("a string")),
            _ => Err(self.wrong("a string")),
        }
    }

    /// The bytes of a string or a big number (a JData byte stream need not be
    /// UTF-8); C++ `str()`.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for any other kind.
    pub fn as_bytes(&self) -> Result<&[u8]> {
        match self {
            Value::String(s) => Ok(s),
            Value::BigNum(s) => Ok(s),
            _ => Err(self.wrong("a string")),
        }
    }

    /// The items of a list.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for any other kind.
    pub fn as_array(&self) -> Result<&[Value]> {
        match self {
            Value::Array(a) => Ok(a.as_slice()),
            _ => Err(self.wrong("an array")),
        }
    }

    /// The members of an object, in insertion order.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for any other kind.
    pub fn as_object(&self) -> Result<&[(Key, Value)]> {
        match self {
            Value::Object(o) => Ok(o),
            _ => Err(self.wrong("an object")),
        }
    }

    /// The N-D array.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for any other kind.
    pub fn as_ndarray(&self) -> Result<&NdArray> {
        match self {
            Value::Nd(a) => Ok(a),
            _ => Err(self.wrong("an N-D array")),
        }
    }

    /// The BJData extension.
    ///
    /// # Errors
    ///
    /// [`Error::Type`] for any other kind.
    pub fn as_extension(&self) -> Result<&Extension> {
        match self {
            Value::Ext(e) => Ok(e),
            _ => Err(self.wrong("an extension")),
        }
    }

    /// The array, or `None` for another value: a test that, unlike
    /// [`as_ndarray`](Value::as_ndarray), makes no error to throw away.
    #[inline]
    pub fn ndarray_ref(&self) -> Option<&NdArray> {
        match self {
            Value::Nd(a) => Some(a),
            _ => None,
        }
    }

    /// A list's items, or `None` for another value (see
    /// [`ndarray_ref`](Value::ndarray_ref)).
    #[inline]
    pub fn items_ref(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(&a.items),
            _ => None,
        }
    }

    /// An object's members, or `None` for another value (see
    /// [`ndarray_ref`](Value::ndarray_ref)).
    #[inline]
    pub fn members_ref(&self) -> Option<&Members> {
        match self {
            Value::Object(m) => Some(m),
            _ => None,
        }
    }

    /// The error for a value that is not what was asked for.
    fn wrong(&self, want: &str) -> Error {
        Error::Type(format!(
            "the value is not {} (it is {})",
            want,
            self.type_name()
        ))
    }

    /// A member's value, or `None` when there is no such member (or the value
    /// is not an object).
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(o) => o.get(key.as_bytes()),
            _ => None,
        }
    }

    /// A member's value by its name's raw bytes: the same lookup as
    /// [`Value::get`], for a name held as a [`Key`] (which need not be UTF-8).
    pub fn get_key(&self, key: &Key) -> Option<&Value> {
        match self {
            Value::Object(o) => o.get(key.as_bytes()),
            _ => None,
        }
    }

    /// Whether an object has this member.
    pub fn contains(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    /// An item of a list.
    pub fn index(&self, i: usize) -> Option<&Value> {
        match self {
            Value::Array(a) => a.items.get(i),
            _ => None,
        }
    }

    /// A member or an item, or an error when it is not there.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] when the key or index is not there,
    /// [`Error::Type`] for a kind that has neither.
    pub fn at(&self, key: &str) -> Result<&Value> {
        self.get(key)
            .ok_or_else(|| Error::OutOfRange(format!("no member '{}'", key)))
    }

    /// A member or an item, or an error when it is not there.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] when the index is past the end, [`Error::Type`]
    /// for a kind that has no items.
    pub fn at_index(&self, i: usize) -> Result<&Value> {
        self.index(i)
            .ok_or_else(|| Error::OutOfRange(format!("no item {i}")))
    }

    /// Adds an item to a list, which a null value becomes.
    pub fn push(&mut self, v: impl Into<Value>) {
        let v = v.into();
        if self.is_null() {
            *self = Value::array();
        }
        if let Value::Array(a) = self {
            let a = Arc::make_mut(a);
            a.items.push(v);
        }
    }

    /// Sets a member, adding it when the key is not there; a null value becomes
    /// an object.
    pub fn set(&mut self, key: &str, v: impl Into<Value>) {
        let v = v.into();
        if self.is_null() {
            *self = Value::object();
        }
        if let Value::Object(o) = self {
            Arc::make_mut(o).insert(key.into(), v);
        }
    }

    /// Removes a member, returning its value; `None` when there was none.
    pub fn remove(&mut self, key: &str) -> Option<Value> {
        if let Value::Object(o) = self {
            let o = Arc::make_mut(o);
            if let Some(i) = o.position(key.as_bytes()) {
                return Some(o.remove(i).1);
            }
        }
        None
    }

    /// Sets an item, growing the list with nulls when the index is past the end.
    pub fn set_index(&mut self, i: usize, v: Value) {
        if self.is_null() {
            *self = Value::array();
        }
        if let Value::Array(a) = self {
            let a = Arc::make_mut(a);
            if a.items.len() <= i {
                a.items.resize(i + 1, Value::Null);
            }
            a.items[i] = v;
        }
    }

    /// Removes an item.
    pub fn remove_index(&mut self, i: usize) -> Option<Value> {
        if let Value::Array(a) = self {
            let a = Arc::make_mut(a);
            if i < a.items.len() {
                return Some(a.items.remove(i));
            }
        }
        None
    }

    /// The value at a JSON Pointer (`/a/b/2`; `~1` for `/`, `~0` for `~`), as
    /// C++ `Value::at_pointer`.
    ///
    /// # Errors
    ///
    /// [`Error::Malformed`] when the pointer does not start with `/`, or a `~`
    /// is not `~0`/`~1`; [`Error::OutOfRange`] when a member or item is not
    /// there.
    pub fn at_pointer(&self, pointer: &str) -> Result<&Value> {
        let tokens = pointer_tokens(pointer)?;
        let mut cur = self;

        for t in &tokens {
            cur = if let Value::Array(a) = cur {
                let i = array_index(t).ok_or_else(|| {
                    Error::OutOfRange(format!(
                        "\"{t}\" is not an index of the array at \"{pointer}\""
                    ))
                })?;
                a.items.get(i).ok_or_else(|| {
                    Error::OutOfRange(format!(
                        "\"{t}\" is not an index of the array at \"{pointer}\""
                    ))
                })?
            } else {
                cur.get(t)
                    .ok_or_else(|| Error::OutOfRange(format!("no member '{t}'")))?
            };
        }

        Ok(cur)
    }

    /// The value at a path: a JSON Pointer when it is empty or starts with `/`,
    /// a JSON-Mmap path (`$.a.b[2]`, `['k']`) otherwise, as C++
    /// `Value::at_path`.
    ///
    /// # Errors
    ///
    /// [`Error::Malformed`] when the path is not a pointer or an Mmap path;
    /// [`Error::OutOfRange`] when a member or item is not there.
    pub fn at_path(&self, path: &str) -> Result<&Value> {
        if path.is_empty() || path.starts_with('/') {
            return self.at_pointer(path);
        }

        crate::mmap::mmap_lookup(self, path).ok_or_else(|| Error::Malformed {
            msg: format!("not a JSON-Mmap path: \"{path}\""),
            pos: None,
        })
    }

    /// An empty value of the same kind: 0, false, "", [], {} — null stays null.
    pub fn clear(&mut self) {
        match self {
            Value::Bool(b) => *b = false,
            Value::Number(n) => *n = Number::int(0, n.dtype()),
            Value::String(s) => *s = Str::default(),
            Value::BigNum(s) => *s = Str::default(),
            Value::Array(a) => Arc::make_mut(a).items.clear(),
            Value::Object(o) => Arc::make_mut(o).clear(),
            Value::Nd(a) => {
                let a = Arc::make_mut(a);
                a.buf.clear();
            }
            Value::Ext(e) => {
                let e = Arc::make_mut(e);
                e.bytes.clear();
            }
            Value::Null => {}
        }
    }
}

/// What a value is, as C++ `Value::Kind`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    /// null
    Null,
    /// a boolean
    Bool,
    /// a number
    Number,
    /// a string
    String,
    /// a list
    Array,
    /// an object
    Object,
    /// a typed N-D array
    Nd,
    /// a BJData extension
    Ext,
    /// a number too large for a double
    BigNum,
}

impl PartialEq for Value {
    /// Deep equality: kinds, element types, shapes, orders and contents.
    fn eq(&self, o: &Value) -> bool {
        match (self, o) {
            (Value::Null, Value::Null) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Number(a), Value::Number(b)) => a == b,
            (Value::String(a), Value::String(b)) => a == b,
            (Value::BigNum(a), Value::BigNum(b)) => a == b,
            (Value::Array(a), Value::Array(b)) => {
                a.items.len() == b.items.len()
                    && a.items.iter().zip(b.items.iter()).all(|(x, y)| x == y)
            }
            (Value::Object(a), Value::Object(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|((ka, va), (kb, vb))| ka == kb && va == vb)
            }
            (Value::Nd(a), Value::Nd(b)) => a == b,
            (Value::Ext(a), Value::Ext(b)) => a == b,
            _ => false,
        }
    }
}

impl std::fmt::Debug for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::Null => f.write_str("null"),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Number(n) => write!(f, "{n}"),
            Value::String(s) => write!(f, "{:?}", String::from_utf8_lossy(s)),
            Value::BigNum(s) => write!(f, "BigNum({:?})", String::from_utf8_lossy(s)),
            // a deep value is printed on a new stack segment when the stack
            // runs low, as the writers do (see crate::stack)
            Value::Array(a) => {
                crate::stack::guard(|| f.debug_list().entries(a.items.iter()).finish())
            }
            Value::Object(o) => crate::stack::guard(|| {
                let mut m = f.debug_map();
                for (k, v) in o.iter() {
                    m.entry(k, v);
                }
                m.finish()
            }),
            Value::Nd(a) => write!(f, "Nd({}, {:?})", a.dtype.name(), a.dims),
            Value::Ext(e) => write!(f, "Ext({}, {} bytes)", e.type_id, e.bytes.len()),
        }
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::String(s) => f.write_str(&String::from_utf8_lossy(s)),
            Value::BigNum(s) => f.write_str(&String::from_utf8_lossy(s)),
            Value::Number(n) => f.write_str(&n.text()),
            _ => write!(f, "{:?}", self),
        }
    }
}

/// The tokens of a JSON Pointer (`/a/0`; `~1` for `/`, `~0` for `~`), as C++
/// `pointer_tokens`.
///
/// # Errors
///
/// [`Error::Malformed`] when the pointer does not start with `/`, or a `~` is
/// not `~0` or `~1`.
fn pointer_tokens(p: &str) -> Result<Vec<String>> {
    if p.is_empty() {
        return Ok(Vec::new());
    }

    let b = p.as_bytes();

    if b[0] != b'/' {
        return Err(Error::bad(format!(
            "a JSON Pointer starts with '/': \"{p}\""
        )));
    }

    let mut t = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut k = 1;

    while k <= b.len() {
        if k == b.len() || b[k] == b'/' {
            t.push(
                String::from_utf8(cur.clone()).map_err(|_| {
                    Error::bad(format!("a JSON Pointer token must be UTF-8: \"{p}\""))
                })?,
            );
            cur.clear();
        } else if b[k] == b'~' && k + 1 < b.len() && (b[k + 1] == b'0' || b[k + 1] == b'1') {
            cur.push(if b[k + 1] == b'0' { b'~' } else { b'/' });
            k += 1;
        } else if b[k] == b'~' {
            return Err(Error::bad(format!(
                "a '~' in a JSON Pointer must be ~0 or ~1: \"{p}\""
            )));
        } else {
            cur.push(b[k]);
        }
        k += 1;
    }

    Ok(t)
}

/// Whether a pointer token is an array index (no leading zero unless it is the
/// only digit), as C++ `array_index`.
fn array_index(t: &str) -> Option<usize> {
    if t.is_empty() || (t.len() > 1 && t.starts_with('0')) {
        return None;
    }

    let mut i: usize = 0;

    for c in t.bytes() {
        if !c.is_ascii_digit() {
            return None;
        }
        i = i.checked_mul(10)?.checked_add((c - b'0') as usize)?;
    }

    Some(i)
}

/// Builds a [`Value`] from a Rust type.
pub trait ToValue {
    /// The value this becomes.
    fn to_value(&self) -> Value;
}

impl ToValue for Value {
    fn to_value(&self) -> Value {
        self.clone()
    }
}

impl ToValue for bool {
    fn to_value(&self) -> Value {
        Value::Bool(*self)
    }
}

macro_rules! to_value_int {
    ($($t:ty => $d:expr,)*) => {
        $(impl ToValue for $t {
            fn to_value(&self) -> Value {
                Value::integer(*self as i64, $d)
            }
        })*
    };
}

to_value_int! {
    i8 => DType::Int8,
    i16 => DType::Int16,
    i32 => DType::Int32,
    i64 => DType::Int64,
    u8 => DType::UInt8,
    u16 => DType::UInt16,
    u32 => DType::UInt32,
    u64 => DType::UInt64,
}

impl ToValue for f32 {
    fn to_value(&self) -> Value {
        Value::Number(Number::float(f64::from(*self), DType::Single))
    }
}

impl ToValue for f64 {
    fn to_value(&self) -> Value {
        Value::Number(Number::float(*self, DType::Double))
    }
}

impl ToValue for str {
    fn to_value(&self) -> Value {
        Value::string(self)
    }
}

impl ToValue for String {
    fn to_value(&self) -> Value {
        Value::string(self)
    }
}

impl<T: ToValue> ToValue for [T] {
    fn to_value(&self) -> Value {
        Value::list(self.iter().map(ToValue::to_value).collect())
    }
}

impl<T: ToValue> ToValue for Vec<T> {
    fn to_value(&self) -> Value {
        Value::list(self.iter().map(ToValue::to_value).collect())
    }
}

impl<T: ToValue> ToValue for Option<T> {
    fn to_value(&self) -> Value {
        match self {
            Some(v) => v.to_value(),
            None => Value::Null,
        }
    }
}

/// Reads a [`Value`] as a Rust type: jdai's `get<T>()`.
///
/// # Errors
///
/// [`Error::Type`] when the value is not of that kind, [`Error::OutOfRange`]
/// when a number does not fit.
pub trait FromValue: Sized {
    /// The value as this type.
    fn from_value(v: &Value) -> Result<Self>;
}

impl FromValue for Value {
    fn from_value(v: &Value) -> Result<Value> {
        Ok(v.clone())
    }
}

impl FromValue for bool {
    fn from_value(v: &Value) -> Result<bool> {
        v.as_bool()
    }
}

impl FromValue for f64 {
    fn from_value(v: &Value) -> Result<f64> {
        v.as_double()
    }
}

impl FromValue for f32 {
    fn from_value(v: &Value) -> Result<f32> {
        Ok(v.as_double()? as f32)
    }
}

/// A number as an `i64`, an error for an unsigned one above `i64::MAX` (which
/// [`Value::as_i64`] wraps).
fn signed_of(v: &Value) -> Result<i64> {
    match v {
        Value::Number(n) if n.is_unsigned() => i64::try_from(n.as_u64())
            .map_err(|_| Error::OutOfRange(format!("the number {} does not fit", n.as_u64()))),
        _ => v.as_i64(),
    }
}

/// A number as a `u64` ([`Value::as_u64`]).
fn unsigned_of(v: &Value) -> Result<u64> {
    v.as_u64()
}

macro_rules! from_value_int {
    ($($t:ty => $get:ident,)*) => {
        $(impl FromValue for $t {
            fn from_value(v: &Value) -> Result<$t> {
                let n = $get(v)?;
                let x = <$t>::try_from(n)
                    .map_err(|_| Error::OutOfRange(format!("the number {n} does not fit")))?;
                Ok(x)
            }
        })*
    };
}

from_value_int! {
    i8 => signed_of,
    i16 => signed_of,
    i32 => signed_of,
    i64 => signed_of,
    u8 => signed_of,
    u16 => signed_of,
    u32 => signed_of,
    u64 => unsigned_of,
}

impl FromValue for String {
    fn from_value(v: &Value) -> Result<String> {
        Ok(v.as_str()?.to_string())
    }
}

impl FromValue for Arc<str> {
    fn from_value(v: &Value) -> Result<Arc<str>> {
        match v {
            Value::String(s) => Ok(Arc::from(String::from_utf8_lossy(s).as_ref())),
            _ => Err(v.wrong("a string")),
        }
    }
}

/// A list's items, or an N-D array's elements (its rows, for more than one
/// dimension), as C++'s `get<std::vector<T>>()` takes either form.
impl<T: FromValue> FromValue for Vec<T> {
    fn from_value(v: &Value) -> Result<Vec<T>> {
        match v {
            Value::Nd(a) if !a.complex => nd_items(a).iter().map(T::from_value).collect(),
            _ => v.as_array()?.iter().map(T::from_value).collect(),
        }
    }
}

/// An N-D array's elements as number values when it has one dimension, its
/// rows (arrays of one dimension fewer) otherwise.
fn nd_items(a: &NdArray) -> Vec<Value> {
    if a.dims.len() <= 1 {
        return (0..a.numel()).map(|k| nd_element(a, k)).collect();
    }

    let a = if a.order == Order::RowMajor {
        Cow::Borrowed(a)
    } else {
        Cow::Owned(a.to_order(Order::RowMajor))
    };
    let rows = a.dims[0] as usize;
    let sub = a.dims[1..].to_vec();
    let len = a.nbytes().checked_div(rows).unwrap_or(0);

    (0..rows)
        .map(|r| {
            let bytes = a.bytes()[r * len..(r + 1) * len].to_vec();
            let row = NdArray::from_bytes(a.dtype, sub.clone(), Order::RowMajor, false, bytes)
                .expect("a row is a whole number of elements");
            Value::nd(row)
        })
        .collect()
}

/// Element `k` of a real array as a number value, exact for 64-bit integers.
fn nd_element(a: &NdArray, k: usize) -> Value {
    let es = a.elem_size();
    let q = &a.bytes()[k * es..k * es + a.dtype.size()];
    let mut u = 0u64;
    for (i, b) in q.iter().enumerate() {
        u |= u64::from(*b) << (8 * i);
    }

    if a.dtype.is_signed() {
        let bits = (a.dtype.size() * 8) as u32;
        let s = if bits < 64 && ((u >> (bits - 1)) & 1) != 0 {
            (u | (!0u64 << bits)) as i64
        } else {
            u as i64
        };
        Value::integer(s, a.dtype)
    } else if a.dtype.is_integer() || a.dtype == DType::Byte {
        Value::uinteger(u, a.dtype)
    } else if a.dtype == DType::Bool {
        Value::Bool(u != 0)
    } else {
        Value::number(a.dtype, a.get(k))
    }
}

impl<T: FromValue> FromValue for Option<T> {
    fn from_value(v: &Value) -> Result<Option<T>> {
        if v.is_null() {
            Ok(None)
        } else {
            T::from_value(v).map(Some)
        }
    }
}

impl FromValue for NdArray {
    fn from_value(v: &Value) -> Result<NdArray> {
        Ok(v.as_ndarray()?.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_u64_reads_numbers_above_i64_max() {
        let v = Value::uinteger(u64::MAX, DType::UInt64);
        assert_eq!(u64::from_value(&v).unwrap(), u64::MAX);
        assert!(u64::from_value(&Value::integer(-1, DType::Int64)).is_err());
        assert!(i64::from_value(&v).is_err());
        assert_eq!(
            i64::from_value(&Value::uinteger(7, DType::UInt64)).unwrap(),
            7
        );
        assert_eq!(
            i8::from_value(&Value::integer(-128, DType::Int64)).unwrap(),
            -128
        );
    }

    #[test]
    fn a_size_beyond_physical_memory_is_an_error_on_every_path() {
        // the large (mapped) path and the Vec path both refuse it up front
        let Some(m) = jdai_mmap::physical_memory() else {
            return; // a platform that cannot tell: nothing to check
        };
        let n = usize::try_from(m)
            .unwrap_or(usize::MAX / 2)
            .saturating_add(1);
        let e = try_zeroed_vec(n).expect_err("beyond memory");
        assert!(e.to_string().contains("beyond"), "{e}");
        assert!(Buffer::try_zeroed(n).is_err());
    }

    #[test]
    fn a_large_zeroed_buffer_is_zeros_even_after_a_dirty_one_was_dropped() {
        // large buffers reuse the mapping a dropped one left: zeroed() must
        // clear it, copy_of() must overwrite all of it
        for _ in 0..3 {
            let mut d = Buffer::zeroed(5 << 20);
            assert!(matches!(d, Buffer::Large(_)) || cfg!(target_arch = "wasm32"));
            assert!(d.iter().all(|&x| x == 0));
            d.as_mut_slice().fill(0xAB);
            drop(d);
        }
        let src: Vec<u8> = (0..(5usize << 20)).map(|k| (k % 251) as u8).collect();
        let mut d = Buffer::zeroed(5 << 20);
        d.as_mut_slice().fill(0xCD);
        drop(d);
        let c = Buffer::copy_of(&src);
        assert!(c.as_slice() == &src[..]);
        drop(c);
        assert!(Buffer::try_zeroed(5 << 20).unwrap().iter().all(|&x| x == 0));
    }

    #[test]
    fn the_kinds_and_their_names() {
        assert!(Value::Null.is_null());
        assert_eq!(Value::Null.type_name(), "null");
        assert_eq!(Value::Bool(true).type_name(), "boolean");
        assert_eq!(Value::integer(1, DType::Int32).type_name(), "number");
        assert_eq!(Value::string("s").type_name(), "string");
        assert_eq!(Value::array().type_name(), "array");
        assert_eq!(Value::object().type_name(), "object");
        assert_eq!(Value::Null.kind(), Kind::Null);
        assert_eq!(Value::Bool(false).kind(), Kind::Bool);
    }

    #[test]
    fn the_element_types_follow_the_kind() {
        assert_eq!(Value::integer(1, DType::Int32).dtype(), DType::Int32);
        assert_eq!(Value::Bool(true).dtype(), DType::Bool);
        assert_eq!(Value::string("s").dtype(), DType::Char);
        assert_eq!(Value::Null.dtype(), DType::Double);

        let a = NdArray::make(DType::Single, &[2, 3], Order::RowMajor, false).unwrap();
        assert_eq!(Value::nd(a).dtype(), DType::Single);
    }

    #[test]
    fn numbers_keep_their_element_type() {
        let i = Value::integer(-5, DType::Int16);
        assert!(i.is_integer() && !i.is_unsigned() && !i.is_float());
        assert_eq!(i.as_i64().unwrap(), -5);
        assert_eq!(i.as_double().unwrap(), -5.0);

        let u = Value::uinteger(7, DType::UInt8);
        assert!(u.is_integer() && u.is_unsigned());
        assert_eq!(u.as_u64().unwrap(), 7);

        let f = Value::Number(Number::float(1.5, DType::Double));
        assert!(f.is_float() && !f.is_integer());
        assert_eq!(f.as_double().unwrap(), 1.5);
        assert_eq!(f.to_string(), "1.5");

        // an int32 1 is not a double 1.0
        assert_ne!(
            Value::integer(1, DType::Int32),
            Value::Number(Number::float(1.0, DType::Double))
        );
        assert_eq!(
            Value::integer(1, DType::Int32),
            Value::integer(1, DType::Int32)
        );
    }

    #[test]
    fn a_number_out_of_range_is_an_error() {
        let v = Value::integer(-1, DType::Int64);
        assert!(v.as_u64().is_err());
        assert!(Value::integer(1, DType::Int64).as_u64().is_ok());

        let big = Value::integer(i64::MAX, DType::Int64);
        assert!(i8::from_value(&big).is_err());
        assert!(i64::from_value(&big).is_ok());
        assert!(u8::from_value(&Value::integer(-1, DType::Int64)).is_err());
    }

    #[test]
    fn the_wrong_kind_is_a_type_error() {
        let v = Value::string("no");
        assert!(v.as_bool().is_err());
        assert!(v.as_double().is_err());
        assert!(v.as_i64().is_err());
        assert!(v.as_array().is_err());
        assert!(v.as_object().is_err());
        assert!(v.as_ndarray().is_err());
        assert!(v.as_extension().is_err());

        let e = v.as_double().unwrap_err();
        assert!(e.is_type());
        assert_eq!(e.to_string(), "the value is not a number (it is string)");
        assert_eq!(
            Value::Null.as_str().unwrap_err().to_string(),
            "the value is not a string (it is null)"
        );
    }

    #[test]
    fn lists_grow_and_objects_keep_their_order() {
        let mut v = Value::Null;
        v.push(Value::integer(1, DType::Int64));
        v.push(Value::integer(2, DType::Int64));
        assert!(v.is_array());
        assert_eq!(v.size(), 2);
        assert_eq!(v.index(1).unwrap().as_i64().unwrap(), 2);
        assert!(v.index(9).is_none());
        assert!(v.at_index(9).is_err());

        let mut o = Value::Null;
        o.set("b", Value::integer(1, DType::Int64));
        o.set("a", Value::integer(2, DType::Int64));
        o.set("b", Value::integer(3, DType::Int64)); // replaces, keeps the place
        assert_eq!(o.as_object().unwrap()[0].0, "b");
        assert_eq!(o.at("b").unwrap().as_i64().unwrap(), 3);
        assert!(o.contains("a") && !o.contains("c"));
        assert_eq!(o.remove("a").unwrap().as_i64().unwrap(), 2);
        assert!(o.remove("a").is_none());
        assert_eq!(o.size(), 1);
    }

    #[test]
    fn an_item_past_the_end_grows_the_list() {
        let mut v = Value::Null;
        v.set_index(2, Value::integer(9, DType::Int64));
        assert_eq!(v.size(), 3);
        assert!(v.index(0).unwrap().is_null());
        assert_eq!(v.remove_index(0).unwrap().size(), 0);
        assert!(v.remove_index(99).is_none());
    }

    /// Constructors given a dtype of another kind, keys compared with every string
    /// type, the formatting impls, and JSON Pointer errors.
    #[test]
    #[allow(clippy::op_ref)] // (Key == &String is one of the impls checked)
    fn small_api_corners() {
        // integer() and uinteger() of a float or signed dtype
        assert!(Value::integer(3, DType::Double).is_float());
        assert_eq!(Value::uinteger(5, DType::Int32).as_i64().unwrap(), 5);
        assert!(Value::uinteger(5, DType::Single).is_float());
        assert!(Value::integer(-1, DType::UInt8).as_u64().is_ok());
        // a key equals str, &str, String and &String, both ways
        let mut o = Value::object();
        o.set("k", 1);
        let (k, _) = &o.as_object().unwrap()[0];
        let s = String::from("k");
        assert!(*k == *"k" && *k == "k" && *k == s && *k == &s);
        assert!(*"k" == *k && "k" == *k && s == *k);
        assert_eq!(format!("{k}"), "k");
        let mut set = std::collections::HashSet::new();
        set.insert(k.clone());
        assert!(set.contains(k));
        let from: Key = Key::from(std::sync::Arc::<[u8]>::from(&b"k"[..]));
        assert_eq!(from, *k);
        // Debug of a number and of a buffer's owner
        if let Value::Number(n) = Value::from(2.5) {
            assert_eq!(format!("{n:?}"), "Number(2.5, double)");
        }
        let b = Buffer::from(vec![1u8, 2, 3]);
        assert!(!format!("{b:?}").is_empty());
        // JSON Pointer errors: no leading '/', a bad '~'
        assert!(o.at_pointer("k").is_err());
        assert!(o.at_pointer("/~2").is_err());
        assert!(o.at_pointer("/~").is_err());
        assert_eq!(o.at_pointer("/k").unwrap().as_i64().unwrap(), 1);
        assert!(o.at_pointer("").is_ok());
        // a vector of values and an option through ToValue
        let v: Vec<Value> = vec![Value::from(1), Value::Null];
        assert_eq!(v.to_value().size(), 2);
        let none: Option<i32> = None;
        assert!(Option::<i32>::from_value(&none.to_value())
            .unwrap()
            .is_none());
        assert!(<String as FromValue>::from_value(&Value::from(1)).is_err());
    }

    #[test]
    fn paths_walk_members_items_and_pointers() {
        let sites = vec![
            Value::integer(10, DType::Int64),
            Value::integer(20, DType::Int64),
        ];
        let mut subject = Value::object();
        subject.set("id", Value::string("s01"));
        subject.set("sites", Value::list(sites));
        let mut doc = Value::object();
        doc.set("subject", subject);

        // a JSON Pointer: /subject/sites/0
        assert_eq!(
            doc.at_pointer("/subject/sites/0")
                .unwrap()
                .as_i64()
                .unwrap(),
            10
        );
        assert_eq!(
            doc.at_pointer("/subject/sites/1")
                .unwrap()
                .as_i64()
                .unwrap(),
            20
        );
        assert_eq!(
            doc.at_pointer("/subject/id").unwrap().as_str().unwrap(),
            "s01"
        );
        // ~1 for '/', ~0 for '~'
        let mut esc = Value::object();
        esc.set("a/b", Value::integer(1, DType::Int64));
        esc.set("c~d", Value::integer(2, DType::Int64));
        assert_eq!(esc.at_pointer("/a~1b").unwrap().as_i64().unwrap(), 1);
        assert_eq!(esc.at_pointer("/c~0d").unwrap().as_i64().unwrap(), 2);
        // a missing member or a bad index is an error
        assert!(doc.at_pointer("/subject/zz").is_err());
        assert!(doc.at_pointer("/subject/sites/9").is_err());
        assert!(doc.at_pointer("/subject/sites/01").is_err()); // a leading zero
        assert!(doc.at_pointer("subject").is_err()); // must start with '/'

        // a JSON-Mmap path
        assert_eq!(
            doc.at_path("$.subject.id").unwrap().as_str().unwrap(),
            "s01"
        );
        assert_eq!(
            doc.at_path("$.subject.sites[1]").unwrap().as_i64().unwrap(),
            20
        );
        assert!(doc.at_path("$.subject.zz").is_err());
        // an empty path is the root
        assert!(doc.at_path("").unwrap().is_object());
    }

    #[test]
    fn clearing_empties_a_value_of_its_kind() {
        let mut v = Value::integer(5, DType::Int32);
        v.clear();
        assert_eq!(v.as_i64().unwrap(), 0);
        assert_eq!(v.dtype(), DType::Int32);

        let mut v = Value::list(vec![Value::integer(1, DType::Int64)]);
        v.clear();
        assert!(v.is_empty() && v.is_array());

        let mut v = Value::string("text");
        v.clear();
        assert_eq!(v.as_str().unwrap(), "");

        let mut v = Value::Null;
        v.clear();
        assert!(v.is_null());
    }

    #[test]
    fn a_clone_shares_and_a_change_copies() {
        let a = Value::list(vec![Value::integer(1, DType::Int64); 4]);
        let mut b = a.clone();
        assert!(matches!(b, Value::Array(ref x) if Arc::strong_count(x) == 2));

        b.push(Value::integer(2, DType::Int64)); // copies: a still holds its own
        assert_eq!(a.size(), 4);
        assert_eq!(b.size(), 5);
    }

    #[test]
    fn equality_is_deep() {
        assert_eq!(Value::list(vec![]), Value::array());
        assert_ne!(
            Value::list(vec![Value::integer(1, DType::Int64)]),
            Value::array()
        );
        assert_ne!(Value::string("a"), Value::bignum("a"));

        let mut o = Value::object();
        o.set("k", Value::integer(1, DType::Int64));
        let mut p = Value::object();
        p.set("k", Value::integer(1, DType::Int64));
        assert_eq!(o, p);
        p.set("j", Value::Null);
        assert_ne!(o, p);
    }

    #[test]
    fn rust_types_build_values() {
        assert_eq!(true.to_value(), Value::Bool(true));
        assert_eq!(7i32.to_value(), Value::integer(7, DType::Int32));
        assert_eq!(7u8.to_value(), Value::uinteger(7, DType::UInt8));
        assert_eq!(
            1.5f64.to_value(),
            Value::Number(Number::float(1.5, DType::Double))
        );
        assert_eq!("s".to_value(), Value::string("s"));
        assert_eq!(
            vec![1i32, 2].to_value(),
            Value::list(vec![1i32.to_value(), 2i32.to_value()])
        );
        assert_eq!(None::<i32>.to_value(), Value::Null);
        assert_eq!(Some(1i32).to_value(), Value::integer(1, DType::Int32));
    }

    #[test]
    fn values_read_back_as_rust_types() {
        assert!(bool::from_value(&Value::Bool(true)).unwrap());
        assert_eq!(
            i32::from_value(&Value::integer(7, DType::Int64)).unwrap(),
            7
        );
        assert_eq!(
            f64::from_value(&Value::integer(7, DType::Int64)).unwrap(),
            7.0
        );
        assert_eq!(String::from_value(&Value::string("s")).unwrap(), "s");
        assert_eq!(
            Vec::<i32>::from_value(&vec![1i32, 2].to_value()).unwrap(),
            vec![1, 2]
        );
        assert_eq!(Option::<i32>::from_value(&Value::Null).unwrap(), None);
    }

    #[test]
    fn an_nd_array_holds_its_elements() {
        let mut a = NdArray::make(DType::Int32, &[2, 3], Order::RowMajor, false).unwrap();
        assert_eq!(a.numel(), 6);
        assert_eq!(a.elem_size(), 4);
        assert_eq!(a.nbytes(), 24);
        assert!(!a.order_free()); // two extents above 1

        // write 0..6 as int32 and read them back
        for i in 0..6 {
            a.bytes_mut()[i * 4..i * 4 + 4].copy_from_slice(&(i as i32).to_le_bytes());
        }
        for i in 0..6 {
            assert_eq!(a.get(i), i as f64);
        }

        assert_eq!(
            NdArray::from_bytes(
                DType::Int32,
                vec![2, 3],
                Order::RowMajor,
                false,
                a.bytes().to_vec()
            )
            .unwrap(),
            a
        );
        assert!(
            NdArray::from_bytes(DType::Int32, vec![2, 3], Order::RowMajor, false, vec![0; 4])
                .is_err()
        );
        assert!(NdArray::make(DType::Int32, &[], Order::RowMajor, false).is_err());

        // a complex array is twice the element size
        let c = NdArray::make(DType::Single, &[2], Order::RowMajor, true).unwrap();
        assert_eq!(c.elem_size(), 8);
        assert_eq!(c.nbytes(), 16);
    }

    #[test]
    fn every_element_type_reads_as_a_double() {
        let cases: &[(DType, Vec<u8>, f64)] = &[
            (DType::Int8, vec![0xFE], -2.0),
            (DType::UInt8, vec![0xFF], 255.0),
            (DType::Int16, vec![0x00, 0x80], -32768.0),
            (DType::UInt16, vec![0xFF, 0xFF], 65535.0),
            (DType::Int32, vec![0xFF, 0xFF, 0xFF, 0xFF], -1.0),
            (DType::UInt32, vec![0xFF, 0xFF, 0xFF, 0xFF], 4294967295.0),
            (DType::Int64, vec![0xFF; 8], -1.0),
            (DType::UInt64, vec![0xFF; 8], 18446744073709551615.0),
            (DType::Bool, vec![1], 1.0),
            (DType::Char, vec![b'A'], 65.0),
            (DType::Byte, vec![7], 7.0),
            (DType::Single, 1.5f32.to_le_bytes().to_vec(), 1.5),
            (DType::Double, 1.5f64.to_le_bytes().to_vec(), 1.5),
        ];

        for &(t, ref bytes, want) in cases {
            assert_eq!(element_as_f64(t, bytes), want, "{}", t.name());
        }

        // a half reads through the half conversion
        assert_eq!(
            element_as_f64(DType::Half, &f32_to_half(1.0).to_le_bytes()),
            1.0
        );
        assert_eq!(
            element_as_f64(DType::Half, &f32_to_half(-2.5).to_le_bytes()),
            -2.5
        );
    }

    #[test]
    fn an_array_can_change_its_order() {
        // a 2x3 row-major array of 0..6, read as column major
        let mut a = NdArray::make(DType::Int32, &[2, 3], Order::RowMajor, false).unwrap();
        for i in 0..6 {
            a.bytes_mut()[i * 4..i * 4 + 4].copy_from_slice(&(i as i32).to_le_bytes());
        }

        // the logical shape does not change: only the memory layout does
        let c = a.to_order(Order::ColMajor);
        assert_eq!(c.dims, vec![2, 3]);
        assert_eq!(c.order, Order::ColMajor);

        // element (i, j) sits at i*3 + j when row major and at i + j*2 when
        // column major, so the memory reads 0,3,1,4,2,5
        let want = [0, 3, 1, 4, 2, 5];
        for (k, &w) in want.iter().enumerate() {
            assert_eq!(c.get(k), w as f64, "element {k}");
        }

        // and back again
        let r = c.to_order(Order::RowMajor);
        assert_eq!(r.dims, vec![2, 3]);
        assert_eq!(r.order, Order::RowMajor);
        for k in 0..6 {
            assert_eq!(r.get(k), k as f64);
        }

        // an order-free array is shared, not copied
        let one = NdArray::make(DType::Int32, &[1, 4], Order::RowMajor, false).unwrap();
        assert!(one.order_free());
        assert_eq!(one.to_order(Order::ColMajor).bytes(), one.bytes());
    }

    #[test]
    fn a_debug_print_does_not_panic() {
        let v = Value::list(vec![
            Value::Null,
            Value::Bool(true),
            Value::integer(1, DType::Int64),
            Value::string("s"),
            Value::bignum("12345678901234567890123"),
            Value::object(),
            Value::extension(1, vec![0]),
            Value::nd(NdArray::make(DType::Double, &[2], Order::RowMajor, false).unwrap()),
        ]);
        let s = format!("{:?}", v);
        assert!(s.contains("null") && s.contains("true") && s.contains("BigNum"));
    }

    #[test]
    fn a_buffer_holds_its_bytes() {
        let mut b = Buffer::zeroed(4);
        assert_eq!(b.len(), 4);
        assert!(!b.is_empty());
        assert_eq!(b.as_slice(), &[0, 0, 0, 0]);

        b.as_mut_slice()[1..3].copy_from_slice(&[1, 2]);
        assert_eq!(b.as_slice(), &[0, 1, 2, 0]);

        b.clear();
        assert!(b.is_empty());
        assert_eq!(b.len(), 0);

        let b = Buffer::from_bytes(vec![7, 8]);
        assert_eq!(b.as_slice(), &[7, 8]);
        assert_eq!(Buffer::default().len(), 0);
    }

    #[test]
    fn a_view_shows_its_owner_and_copies_on_write() {
        // the owner keeps the bytes; two views show the same bytes
        let owner = Arc::new(Owner::owned(vec![1, 2, 3, 4, 5, 6]));
        let mut a = Buffer::view(Arc::clone(&owner), 1, 3);
        let b = Buffer::view(Arc::clone(&owner), 1, 3);
        assert_eq!(a.as_slice(), &[2, 3, 4]);
        assert_eq!(a.len(), 3);
        assert!(!a.is_empty());
        assert_eq!(a, b);

        // writing a view materializes its own copy: the owner and the other
        // view are untouched (C++'s MAP_PRIVATE pages)
        a.as_mut_slice()[0] = 9;
        assert_eq!(a.as_slice(), &[9, 3, 4]);
        assert_eq!(b.as_slice(), &[2, 3, 4]);
        assert_eq!(owner.bytes(), &[1, 2, 3, 4, 5, 6]);

        // clearing a view empties it without touching the owner
        let mut v = Buffer::view(Arc::clone(&owner), 0, 6);
        v.clear();
        assert!(v.is_empty());
        assert_eq!(owner.bytes(), &[1, 2, 3, 4, 5, 6]);

        // an owned buffer keeps working as it did
        let mut o = Buffer::zeroed(2);
        o.as_mut_slice().copy_from_slice(&[7, 8]);
        assert_eq!(o.as_slice(), &[7, 8]);
    }

    #[test]
    fn a_number_reads_as_every_rust_type() {
        let i = Number::int(-5, DType::Int32);
        assert_eq!(i.as_f64(), -5.0);
        assert_eq!(i.as_i64(), -5);
        assert_eq!(i.as_u64(), u64::MAX - 4);
        assert_eq!(i.as_f32(), -5.0);
        assert_eq!(i.text(), "-5");

        let u = Number::uint(7, DType::UInt8);
        assert_eq!(u.as_f64(), 7.0);
        assert_eq!(u.as_i64(), 7);
        assert_eq!(u.as_u64(), 7);
        assert_eq!(u.as_f32(), 7.0);
        assert_eq!(u.text(), "7");

        let f = Number::float(1.5, DType::Double);
        assert_eq!(f.as_f64(), 1.5);
        assert_eq!(f.as_i64(), 1);
        assert_eq!(f.as_u64(), 1);
        assert_eq!(f.as_f32(), 1.5);
        assert_eq!(f.text(), "1.5");

        // a single keeps its own precision, and a half is read back through it,
        // so a value it cannot hold comes back as the nearest one it can
        assert_eq!(Number::float(1.1, DType::Single).as_f32(), 1.1f32);
        assert_eq!(Number::float(2.0, DType::Half).as_f32(), 2.0);
        assert_eq!(Number::float(2.0 + 1e-4, DType::Half).as_f32(), 2.0);
        assert_eq!(Number::float(2.0, DType::Half).text(), "2");
    }

    #[test]
    fn numbers_of_different_kinds_are_not_equal() {
        assert_ne!(Number::int(1, DType::Int64), Number::uint(1, DType::UInt64));
        assert_ne!(
            Number::int(1, DType::Int64),
            Number::float(1.0, DType::Double)
        );
        assert_eq!(Number::int(1, DType::Int64), Number::int(1, DType::Int64));
        assert_eq!(
            Number::uint(1, DType::UInt64),
            Number::uint(1, DType::UInt64)
        );
        // and a NaN equals itself, as a value does
        assert_eq!(
            Number::float(f64::NAN, DType::Double),
            Number::float(f64::NAN, DType::Double)
        );

        let n = Number::float(1.5, DType::Double);
        assert!(format!("{n}").contains("1.5"));
    }

    #[test]
    fn every_kind_says_what_it_is() {
        let a = NdArray::make(DType::Double, &[2], Order::RowMajor, false).unwrap();
        let all = [
            (Value::null(), Kind::Null, "null"),
            (Value::Bool(true), Kind::Bool, "boolean"),
            (Value::integer(1, DType::Int64), Kind::Number, "number"),
            (Value::string("s"), Kind::String, "string"),
            (Value::array(), Kind::Array, "array"),
            (Value::object(), Kind::Object, "object"),
            (Value::nd(a), Kind::Nd, "ndarray"),
            (Value::extension(1, vec![0]), Kind::Ext, "extension"),
            (Value::bignum("1"), Kind::BigNum, "bignum"),
        ];

        for (v, kind, name) in all {
            assert_eq!(v.kind(), kind);
            assert_eq!(v.type_name(), name);
        }
    }

    #[test]
    fn the_kind_predicates_agree() {
        let a = NdArray::make(DType::Double, &[2], Order::RowMajor, false).unwrap();
        assert!(Value::Bool(true).is_bool());
        assert!(Value::integer(1, DType::Int64).is_number());
        assert!(Value::string("s").is_string());
        assert!(Value::object().is_object());
        assert!(Value::extension(1, vec![0]).is_extension());
        assert!(Value::nd(a).is_ndarray());
        assert!(Value::bignum("1").is_bignum());

        // a primitive is a scalar, a structured one holds others
        assert!(Value::integer(1, DType::Int64).is_primitive());
        assert!(Value::string("s").is_primitive());
        assert!(!Value::array().is_primitive());
        assert!(Value::array().is_structured());
        assert!(Value::object().is_structured());
        assert!(!Value::integer(1, DType::Int64).is_structured());
    }

    #[test]
    fn the_constructors_make_what_they_say() {
        assert!(Value::null().is_null());
        assert_eq!(Value::array().size(), 0);
        assert_eq!(Value::list(vec![Value::integer(1, DType::Int64)]).size(), 1);
        assert_eq!(Value::object().size(), 0);
        assert_eq!(Value::map(vec![("a", Value::Null)]).size(), 1);
        assert_eq!(Value::string("s").as_str().unwrap(), "s");

        // a number of an integer element type stays an integer, and of a floating
        // one becomes a double
        assert!(Value::number(DType::Int32, 1.0).is_integer());
        assert!(Value::number(DType::Double, 1.0).is_float());
        assert!(Value::integer(i64::MAX, DType::Int64).is_integer());
        // an unsigned element type stays unsigned, and a signed one does not
        assert!(Value::uinteger(u64::MAX, DType::UInt64).is_unsigned());
        assert!(!Value::integer(1, DType::Int64).is_unsigned());
        // a float element type takes the double as it is
        assert!(Value::number(DType::Double, 1.5).is_float());
    }

    #[test]
    fn a_size_counts_what_it_holds() {
        let a = NdArray::make(DType::Double, &[2, 3], Order::RowMajor, false).unwrap();
        assert_eq!(Value::nd(a).size(), 6);
        assert_eq!(Value::integer(1, DType::Int64).size(), 1);
        assert_eq!(Value::string("s").size(), 1);
        assert_eq!(Value::Null.size(), 0);
    }

    #[test]
    fn a_boolean_reads_from_any_scalar() {
        assert!(Value::integer(1, DType::Int64).as_bool().unwrap());
        assert!(!Value::integer(0, DType::Int64).as_bool().unwrap());
        assert!(Value::number(DType::Double, 2.5).as_bool().unwrap());
        assert_eq!(Value::Bool(false).as_double().unwrap(), 0.0);
        assert_eq!(Value::Bool(true).as_double().unwrap(), 1.0);
    }

    #[test]
    fn a_member_can_be_replaced_and_removed() {
        let mut v = Value::map(vec![("a", Value::integer(1, DType::Int64))]);
        v.set("a", Value::integer(2, DType::Int64));
        v.set("b", Value::Null);
        assert_eq!(v.at("a").unwrap().as_i64().unwrap(), 2);
        assert_eq!(v.size(), 2);

        assert_eq!(v.remove("a").unwrap().as_i64().unwrap(), 2);
        assert!(v.remove("a").is_none());
        assert!(v.remove("nope").is_none());
        assert_eq!(v.size(), 1);

        // an item can be replaced and removed too
        let mut l = Value::list(vec![Value::integer(1, DType::Int64)]);
        l.set_index(0, Value::integer(9, DType::Int64));
        l.set_index(2, Value::Null);
        assert_eq!(l.index(2).unwrap(), &Value::Null);
        assert_eq!(l.remove_index(0).unwrap().as_i64().unwrap(), 9);
        assert!(l.remove_index(9).is_none());
    }

    #[test]
    fn clearing_empties_every_kind() {
        let a = NdArray::make(DType::Double, &[2], Order::RowMajor, false).unwrap();
        let mut v = Value::Bool(true);
        v.clear();
        assert!(!v.as_bool().unwrap());

        let mut v = Value::integer(5, DType::Int64);
        v.clear();
        assert_eq!(v.as_i64().unwrap(), 0);

        let mut v = Value::string("s");
        v.clear();
        assert_eq!(v.as_str().unwrap(), "");

        let mut v = Value::bignum("12345");
        v.clear();
        assert_eq!(v.as_bytes().unwrap(), b"");

        let mut v = Value::list(vec![Value::integer(1, DType::Int64)]);
        v.clear();
        assert_eq!(v.size(), 0);

        let mut v = Value::map(vec![("a", Value::Null)]);
        v.clear();
        assert_eq!(v.size(), 0);

        let mut v = Value::nd(a);
        v.clear();
        assert_eq!(v.as_ndarray().unwrap().numel(), 2);
        assert!(v.as_ndarray().unwrap().bytes().iter().all(|b| *b == 0));

        let mut v = Value::extension(1, vec![0, 1]);
        v.clear();
        assert!(v.as_extension().unwrap().bytes.is_empty());

        // null stays null
        let mut v = Value::Null;
        v.clear();
        assert!(v.is_null());
    }

    #[test]
    fn two_arrays_compare_their_contents() {
        let a = NdArray::make(DType::Double, &[2], Order::RowMajor, false).unwrap();
        let b = NdArray::make(DType::Double, &[2], Order::RowMajor, false).unwrap();
        assert_eq!(Value::nd(a.clone()), Value::nd(b.clone()));

        let c = NdArray::make(DType::Single, &[2], Order::RowMajor, false).unwrap();
        assert_ne!(Value::nd(c), Value::nd(b));
    }

    #[test]
    fn a_value_displays_as_its_text() {
        assert_eq!(Value::string("s").to_string(), "s");
        assert_eq!(
            Value::bignum("12345678901234567890").to_string(),
            "12345678901234567890"
        );
        assert_eq!(Value::integer(3, DType::Int64).to_string(), "3");
    }

    #[test]
    fn rust_types_build_values_and_read_back() {
        assert_eq!(true.to_value(), Value::Bool(true));
        assert_eq!(1i8.to_value(), Value::integer(1, DType::Int8));
        assert_eq!(1u16.to_value(), Value::uinteger(1, DType::UInt16));
        assert_eq!(f32::from_value(&1.5f32.to_value()).unwrap(), 1.5);
        assert_eq!(1.5f64.to_value().as_double().unwrap(), 1.5);
        assert_eq!("s".to_value(), Value::string("s"));
        assert_eq!(String::from("s").to_value(), Value::string("s"));
        assert_eq!(vec![1i8, 2].to_value().size(), 2);
        assert_eq!(None::<i8>.to_value(), Value::Null);
        assert_eq!(
            Value::integer(1, DType::Int64).to_value(),
            Value::integer(1, DType::Int64)
        );

        assert_eq!(i8::from_value(&Value::integer(1, DType::Int64)).unwrap(), 1);
        assert_eq!(
            f32::from_value(&Value::number(DType::Double, 1.5)).unwrap(),
            1.5
        );
        assert_eq!(String::from_value(&Value::string("s")).unwrap(), "s");
        assert_eq!(&*<Arc<str>>::from_value(&Value::string("s")).unwrap(), "s");
        assert_eq!(
            Vec::<i8>::from_value(&Value::list(vec![Value::integer(1, DType::Int8)])).unwrap(),
            vec![1]
        );
        assert_eq!(Option::<i8>::from_value(&Value::Null).unwrap(), None);
        assert_eq!(
            Value::from_value(&Value::integer(1, DType::Int64))
                .unwrap()
                .as_i64()
                .unwrap(),
            1
        );
        // a number reads as a boolean, as a value does
        assert!(bool::from_value(&Value::integer(1, DType::Int64)).unwrap());
    }

    #[test]
    fn an_array_reads_back_as_an_array() {
        let a = NdArray::make(DType::Double, &[2], Order::RowMajor, false).unwrap();
        let v = Value::nd(a);
        let back = NdArray::from_value(&v).unwrap();
        assert_eq!(back.dims, vec![2]);
        assert!(NdArray::from_value(&Value::Null).is_err());
    }
}

#[cfg(test)]
mod members_tests {
    use super::Str;
    use super::{Key, Members, Value};

    #[test]
    fn index_follows_changes() {
        let n = Members::INDEX_FROM * 4;
        let mut m = Members::new();
        for i in 0..n {
            m.insert(Key::from(format!("k{i}")), Value::from(i as f64));
        }
        // the first lookup builds the index; inserts and pushes keep it
        assert_eq!(m.position(b"k7"), Some(7));
        m.insert(Key::from("new"), Value::Null);
        assert_eq!(m.position(b"new"), Some(n));
        assert_eq!(
            m.insert(Key::from("k3"), Value::Bool(true)),
            Some(Value::from(3.0))
        );
        assert_eq!(m.len(), n + 1);
        // a duplicate name: lookups find the first, as a scan does
        m.push((Key::from("k1"), Value::Null));
        assert_eq!(m.get(b"k1"), Some(&Value::from(1.0)));
        // a change through the Vec drops the index; the next lookup rebuilds it
        m.remove(0);
        assert_eq!(m.position(b"k0"), None);
        assert_eq!(m.position(b"k7"), Some(6));
        *m.value_at_mut(0) = Value::Null;
        assert_eq!(m.get(b"k1"), Some(&Value::Null));
        // a clone keeps the members and finds the same
        let c = m.clone();
        assert_eq!(c, m);
        assert_eq!(c.position(b"new"), m.position(b"new"));
        let mut v = Value::Object(std::sync::Arc::new(m));
        v.set("k9", 1.5);
        assert_eq!(v.get("k9"), Some(&Value::from(1.5)));
        assert_eq!(v.remove("k9"), Some(Value::from(1.5)));
        assert_eq!(v.get("k9"), None);
    }

    #[test]
    fn deep_values_drop_without_recursion() {
        let mut v = Value::Null;
        for i in 0..1_000_000 {
            v = if i % 2 == 0 {
                Value::list(vec![v])
            } else {
                Value::map(vec![("a", v)])
            };
        }
        let shared = v.clone();
        drop(v); // still shared: nothing freed
        drop(shared); // freed here, a million levels, without recursing
    }

    /// Appending to a string: in place while nothing else holds it, never seen
    /// by a clone, the room left for more never read as part of the string.
    #[test]
    fn str_append() {
        let mut s = Str::default();
        let mut want = Vec::new();
        let mut moved = 0;
        for i in 0..10_000u32 {
            let more = i.to_string();
            let at = s.as_ptr();
            s.append(more.as_bytes());
            want.extend_from_slice(more.as_bytes());
            moved += usize::from(at != s.as_ptr());
        }
        assert_eq!(s.as_bytes(), want);
        assert!(moved < 300, "{moved} copies");
        assert!(s.exact().is_none());
        assert_eq!(s.shared()[..], want[..]);
        assert_eq!(s, Str::from(want.clone()));

        let old = s.clone();
        s.append(b"x");
        assert_eq!(old.as_bytes(), want);
        assert_eq!(s.len(), want.len() + 1);
        assert_eq!(s.last(), Some(&b'x'));
        assert!(!s.same(&old) && old.same(&old.clone()));

        // a value of it is written, compared and read as any other
        let v = Value::String(old);
        assert_eq!(v, Value::string_bytes(&want));
        assert_eq!(v.as_bytes().unwrap(), want);
        assert_eq!(std::mem::size_of::<Value>(), 24);
    }

    /// A file of a few bytes can declare 1000000000 x 0: a billion empty rows
    /// as lists, which is an error; an annotation or a typed array is small.
    #[test]
    fn too_many_empty_rows_are_not_written_as_lists() {
        use crate::value::{NdArray, Order};
        use crate::{bjdata, bjwrite, jdata, json, msgpack, yaml, DType};
        let v = bjdata::parse(b"[$U#[l\x00\xCA\x9A\x3BU\x00]", &Default::default()).unwrap();
        assert_eq!(v.as_ndarray().unwrap().dims, [1_000_000_000, 0]);
        let text = |v: &Value| json::dump(v, &Default::default());
        let bj = |v: &Value, ubjson| {
            bjwrite::dump(
                v,
                &bjwrite::WriteOptions {
                    ubjson,
                    ..Default::default()
                },
            )
        };
        let errors = [
            text(&v).err(),
            msgpack::dump(&v, false, false).err(),
            bj(&v, true).err(),
        ];
        for e in errors {
            let e = e.expect("an error").to_string();
            assert!(e.contains("too many empty rows"), "{e}");
        }
        assert!(bj(&v, false).unwrap().len() < 40);
        assert!(yaml::dump(&v, &Default::default()).unwrap().len() < 100);
        let notes = jdata::EncodeOptions {
            annotate: true,
            ..Default::default()
        };
        let e = jdata::encode(&v, &notes).unwrap();
        assert!(text(&e).unwrap().len() < 100);

        let make = |t, d: &[u64]| Value::nd(NdArray::make(t, d, Order::RowMajor, false).unwrap());
        // booleans have no typed form in BJData
        assert!(bj(&make(DType::Bool, &[1_000_000_000, 0]), false).is_err());
        // the lists of every level count, those after a dimension of 0 do not
        let u8s = |d: &[u64]| text(&make(DType::UInt8, d));
        assert!(u8s(&[1024, 1024, 0]).is_err());
        assert!(u8s(&[u64::from(u32::MAX), u64::from(u32::MAX), 0]).is_err());
        assert_eq!(u8s(&[0, 1_000_000_000]).unwrap(), "[]");
        assert_eq!(u8s(&[3, 0, 1_000_000_000]).unwrap(), "[[],[],[]]");
        assert_eq!(u8s(&[1 << 20, 0]).unwrap().len(), (3 << 20) + 1);
        assert!(u8s(&[(1 << 20) + 1, 0]).is_err());
    }
}
