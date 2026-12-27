// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Python objects built straight from the parsers' events, with no `Value` tree
//! in between: the port of `jdai_python.cpp`'s `PyBuilder`.

use std::sync::Arc;

use jdai::builder::Builder;
use jdai::dtype::DType;
use jdai::error::{Error, Result};
use jdai::value::{NdArray, Str, Value};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyString};

use crate::convert::{decode_surrogateescape, jdai_err, ndarray_to_py, Made};

/// A container being built.
struct Frame<'py> {
    /// An object's dict; `None` for a list.
    dict: Option<Bound<'py, PyDict>>,
    /// The name of its next member.
    key: Option<Bound<'py, PyString>>,
    /// A list: where its items begin in `items`.
    first: usize,
    /// ... and its placeholders in `waiting`.
    waits: usize,
}

/// Where a placeholder stands.
enum Place<'py> {
    /// A dict's member.
    Member(Bound<'py, PyDict>, Bound<'py, PyString>),
    /// A list's item.
    Item(Bound<'py, PyAny>, usize),
    /// Not known: its list has not ended, or it is filled already.
    None,
}

/// A member's name: its bytes, and its str.
type Name<'py> = (Box<[u8]>, Bound<'py, PyString>);

/// Slots of the table of names (a power of two).
const NAMES: usize = 1024;

/// Builds Python objects from a parser's events.
pub(crate) struct PyBuilder<'py> {
    py: Python<'py>,
    stack: Vec<Frame<'py>>,
    /// The items so far of the open lists, outer ones first.
    items: Vec<Bound<'py, PyAny>>,
    /// Their placeholders: the place in `items`, and the id.
    waiting: Vec<(usize, usize)>,
    slots: Vec<Place<'py>>,
    roots: Vec<Bound<'py, PyAny>>,
    /// The names seen lately, by their length and end bytes.
    names: Vec<Option<Name<'py>>>,
    made: Made,
    /// The Python exception behind an error given to the parser.
    raised: Option<PyErr>,
}

impl<'py> PyBuilder<'py> {
    pub(crate) fn new(py: Python<'py>) -> PyBuilder<'py> {
        PyBuilder {
            py,
            stack: Vec::new(),
            items: Vec::new(),
            waiting: Vec::new(),
            slots: Vec::new(),
            roots: Vec::new(),
            names: Vec::new(),
            made: Made::new(),
            raised: None,
        }
    }

    /// The document, once it is read: its one root, or a list of its roots.
    pub(crate) fn finish(mut self, r: Result<()>) -> PyResult<Py<PyAny>> {
        if let Err(e) = r {
            return Err(self.raised.take().unwrap_or_else(|| jdai_err(e)));
        }

        if self.roots.len() == 1 {
            return Ok(self.roots.remove(0).unbind());
        }

        let roots = std::mem::take(&mut self.roots);
        Ok(list_of(self.py, roots.into_iter())?.unbind())
    }

    /// A Python exception as an error for the parser to stop with.
    fn raise(&mut self, e: PyErr) -> Error {
        self.raised = Some(e);
        Error::bad("a Python object could not be made")
    }

    /// An object into the open container, or as a root.
    #[inline]
    fn put(&mut self, o: Bound<'py, PyAny>) -> Result<()> {
        let Some(f) = self.stack.last() else {
            self.roots.push(o);
            return Ok(());
        };

        let Some(d) = &f.dict else {
            self.items.push(o);
            return Ok(());
        };

        let Some(k) = &f.key else {
            return Err(Error::bad("a member without a name"));
        };

        // SAFETY: a dict, a str and an object, all held here; PyDict_SetItem
        // takes references of its own.
        let bad = unsafe { pyo3::ffi::PyDict_SetItem(d.as_ptr(), k.as_ptr(), o.as_ptr()) } != 0;

        if bad {
            let e = PyErr::fetch(self.py);
            return Err(self.raise(e));
        }

        Ok(())
    }

    /// The result of making an object, into the open container.
    #[inline]
    fn put_made(&mut self, o: PyResult<Bound<'py, PyAny>>) -> Result<()> {
        match o {
            Ok(o) => self.put(o),
            Err(e) => Err(self.raise(e)),
        }
    }
}

/// A list of these objects.
fn list_of<'py>(
    py: Python<'py>,
    items: impl ExactSizeIterator<Item = Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    // SAFETY: PyList_New gives a new list of `len` empty places (or null, which
    // from_owned_ptr_or_err turns into the error it set), held only here until
    // each is set; PyList_SetItem takes the reference `into_ptr` gives up.
    unsafe {
        let n = items.len() as pyo3::ffi::Py_ssize_t;
        let l = Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyList_New(n))?;

        for (k, o) in items.enumerate() {
            if pyo3::ffi::PyList_SetItem(l.as_ptr(), k as pyo3::ffi::Py_ssize_t, o.into_ptr()) != 0
            {
                return Err(PyErr::fetch(py));
            }
        }

        Ok(l)
    }
}

/// Work that may run while other Python threads do.
struct NoPython<'a>(&'a mut dyn FnMut());

// SAFETY: `heavy` runs the work on this same thread, only without the
// interpreter lock; the parsers and `DecodingBuilder` give it decoding of jdai
// values, which touches no Python object (a document being read holds none).
unsafe impl Send for NoPython<'_> {}

impl NoPython<'_> {
    fn run(self) {
        (self.0)();
    }
}

impl Builder for PyBuilder<'_> {
    fn null(&mut self) -> Result<()> {
        self.put(self.py.None().into_bound(self.py))
    }

    fn boolean(&mut self, b: bool) -> Result<()> {
        self.put(PyBool::new(self.py, b).to_owned().into_any())
    }

    #[inline]
    fn integer(&mut self, v: i64, _: DType) -> Result<()> {
        let Ok(o) = v.into_pyobject(self.py);
        self.put(o.into_any())
    }

    #[inline]
    fn uinteger(&mut self, v: u64, _: DType) -> Result<()> {
        let Ok(o) = v.into_pyobject(self.py);
        self.put(o.into_any())
    }

    #[inline]
    fn real(&mut self, v: f64, _: DType) -> Result<()> {
        self.put(PyFloat::new(self.py, v).into_any())
    }

    #[inline]
    fn string(&mut self, s: &[u8]) -> Result<()> {
        let o = decode_surrogateescape(s, self.py).map(Bound::into_any);
        self.put_made(o)
    }

    fn shared_string(&mut self, s: &Str) -> Result<()> {
        let o = self.made.string(s, self.py).map(|o| o.into_bound(self.py));
        self.put_made(o)
    }

    fn bignum(&mut self, s: &[u8]) -> Result<()> {
        self.value(Value::bignum(s))
    }

    fn begin_array(&mut self, _: usize) -> Result<()> {
        self.stack.push(Frame {
            dict: None,
            key: None,
            first: self.items.len(),
            waits: self.waiting.len(),
        });
        Ok(())
    }

    fn end_array(&mut self) -> Result<()> {
        let f = self
            .stack
            .pop()
            .filter(|f| f.dict.is_none())
            .ok_or_else(|| Error::bad("end_array: no array is open"))?;
        let l = match list_of(self.py, self.items.drain(f.first..)) {
            Ok(l) => l,
            Err(e) => return Err(self.raise(e)),
        };

        for (at, id) in self.waiting.drain(f.waits..) {
            self.slots[id] = Place::Item(l.clone(), at - f.first);
        }

        self.put(l)
    }

    fn begin_object(&mut self, _: usize) -> Result<()> {
        self.stack.push(Frame {
            dict: Some(PyDict::new(self.py)),
            key: None,
            first: 0,
            waits: 0,
        });
        Ok(())
    }

    fn key(&mut self, k: &[u8]) -> Result<()> {
        // the names seen lately, by their length and end bytes: no string made,
        // nothing hashed
        const MIX: u64 = 0x9E37_79B9_7F4A_7C15;
        let n = k.len();
        let mut h = n as u64;

        if let (Some(a), Some(b)) = (k.first_chunk::<8>(), k.last_chunk::<8>()) {
            h ^= u64::from_le_bytes(*a) ^ u64::from_le_bytes(*b).wrapping_mul(MIX);
        } else {
            for &c in k {
                h = (h << 8) ^ u64::from(c);
            }
        }

        if self.names.is_empty() {
            self.names.resize_with(NAMES, || None);
        }

        let slot = (h.wrapping_mul(MIX) >> 54) as usize;

        let name = match &self.names[slot] {
            Some((t, o)) if **t == *k => o.clone(),
            _ => match decode_surrogateescape(k, self.py) {
                Ok(o) => {
                    self.names[slot] = Some((k.into(), o.clone()));
                    o
                }
                Err(e) => return Err(self.raise(e)),
            },
        };

        match self.stack.last_mut() {
            Some(f) if f.dict.is_some() => {
                f.key = Some(name);
                Ok(())
            }
            _ => Err(Error::bad("key: no object is open")),
        }
    }

    fn end_object(&mut self) -> Result<()> {
        let d = self
            .stack
            .pop()
            .and_then(|f| f.dict)
            .ok_or_else(|| Error::bad("end_object: no object is open"))?;
        self.put(d.into_any())
    }

    fn ndarray(&mut self, a: NdArray) -> Result<()> {
        let a = Arc::new(a);
        let o = ndarray_to_py(&a, self.py, Some(&a));
        self.put_made(o)
    }

    fn value(&mut self, v: Value) -> Result<()> {
        let o = self.made.value(&v, self.py).map(|o| o.into_bound(self.py));
        self.put_made(o)
    }

    fn heavy(&mut self, work: &mut dyn FnMut()) {
        let work = NoPython(work);
        self.py.detach(move || work.run());
    }

    fn fills(&self) -> bool {
        true
    }

    /// `None` for now: in a dict, under its name; in a list, at its index, once
    /// the list is made.
    fn placeholder(&mut self, id: usize) -> Result<()> {
        if self.slots.len() <= id {
            self.slots.resize_with(id + 1, || Place::None);
        }

        match self.stack.last() {
            Some(Frame {
                dict: Some(d),
                key: Some(k),
                ..
            }) => self.slots[id] = Place::Member(d.clone(), k.clone()),
            _ => self.waiting.push((self.items.len(), id)),
        }

        self.null()
    }

    fn fill(&mut self, id: usize, v: Value) -> Result<()> {
        let o = match self.made.value(&v, self.py) {
            Ok(o) => o.into_bound(self.py),
            Err(e) => return Err(self.raise(e)),
        };

        let r = match self
            .slots
            .get_mut(id)
            .map(|s| std::mem::replace(s, Place::None))
        {
            // (the same name: its place in the dict is kept)
            Some(Place::Member(d, k)) => d.set_item(k, o),
            Some(Place::Item(l, at)) => l.set_item(at, o),
            _ => return Err(Error::bad("a decoded value has no place")),
        };

        r.map_err(|e| self.raise(e))
    }
}
