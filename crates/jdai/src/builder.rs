// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! Parsing into objects of one's own: the port of `builder.hpp` /
//! `builder.cpp`.
//!
//! A binding builds its own objects directly (Python dicts, lists, strings,
//! numpy arrays) with no [`Value`] tree in between: the
//! parsers call a [`Builder`] for each value as they read it. Strings arrive
//! as bytes that are valid during the call only (BJData: the input's own
//! bytes; JSON: the input's bytes, or a scratch buffer for text with escapes).
//! Typed N-D arrays arrive whole; the rare constructs that are values of their
//! own (structure-of-arrays records, typed objects, extensions) arrive as a
//! [`Value`].
//!
//! The roots of a document arrive one after another at the top level (most
//! documents have one). [`ValueBuilder`] keeps every root as a [`Value`];
//! [`emit`] replays a value as builder events; [`DecodingBuilder`] puts JData
//! annotations back into values on the way to a target builder: an object
//! whose first member is a JData keyword (`_Array..._`, `_ByteStream_`,
//! `_Enum..._`, with or without jsonlab's prefixes; JData writers put the
//! keywords first), or whose first member is the `_DataInfo_` metadata node
//! the specification puts first and whose second is such a keyword, is
//! gathered as a [`Value`], decoded with [`jdata::decode`],
//! and given to the target as the value it stands for; everything else goes
//! straight through. This is the one difference from
//! [`jdata::decode`], which also takes keywords after an
//! ordinary first member (`{"name": .., "_ArrayType_": ..}`) as an annotation
//! (and drops the other members); a builder keeps such an object as it is.
//!
//! With a target that takes placeholders ([`Builder::fills`]), the annotations
//! of a root are decoded together once the root has ended, side by side on
//! jdai's threads (as `jdata_decode` does for a tree), instead of one by one
//! as they are read.
//!
//! The parsers that call a builder are [`bjdata::parse_to`](crate::bjdata::parse_to),
//! [`json::parse_to`](crate::json::parse_to) and
//! [`msgpack::parse_to`](crate::msgpack::parse_to);
//! [`api::load_bytes_to`](crate::api::load_bytes_to) and
//! [`api::load_to`](crate::api::load_to) choose among them, and put a
//! [`DecodingBuilder`] in between when annotations are to be decoded.
//!
//! `BjdataStream` (`include/jdai/stream.hpp`, the piece-by-piece *writer*) is
//! not ported.

use std::sync::{Arc, Mutex};

use jdai_codecs::parallel::on_threads;

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::jdata::{self, DecodeOptions, OrderMode};
use crate::value::{Buffer, Key, NdArray, Order, Str, Value};

/// What the parsers call for each value they read (C++ `jdai::Builder`).
///
/// The roots of a document arrive one after another at the top level: once
/// the container begun at the top level has ended, the next event begins a new
/// root.
///
/// Every event may fail — a mismatched end, a key where no object is open, a
/// decoding failure inside a [`DecodingBuilder`] — as the C++ methods throw;
/// a builder that cannot fail answers [`Ok`].
pub trait Builder {
    /// `null`.
    fn null(&mut self) -> Result<()>;
    /// `true` / `false`.
    fn boolean(&mut self, b: bool) -> Result<()>;
    /// A signed integer of element type `t` (Int8 ... Int64).
    fn integer(&mut self, v: i64, t: DType) -> Result<()>;
    /// An unsigned integer of element type `t` (UInt8 ... UInt64, Byte).
    fn uinteger(&mut self, v: u64, t: DType) -> Result<()>;
    /// A floating-point number of element type `t` (Half, Single, Double).
    fn real(&mut self, v: f64, t: DType) -> Result<()>;
    /// UTF-8 text; the bytes are valid during the call only.
    fn string(&mut self, s: &[u8]) -> Result<()>;
    /// Text that may come again as the same [`Str`] (an entry of a dictionary
    /// or an enumeration): a binding can give the same object for it.
    fn shared_string(&mut self, s: &Str) -> Result<()> {
        self.string(s)
    }
    /// A high-precision number (BJData `H`) as its text.
    fn bignum(&mut self, s: &[u8]) -> Result<()>;
    /// A list begins; `hint`: its item count when the format says it (else 0).
    fn begin_array(&mut self, hint: usize) -> Result<()>;
    /// A list ends; an error when no list is open.
    fn end_array(&mut self) -> Result<()>;
    /// An object begins; `hint`: its member count when the format says it
    /// (else 0).
    fn begin_object(&mut self, hint: usize) -> Result<()>;
    /// The name of the member whose value comes next; an error when the
    /// innermost open container is not an object.
    fn key(&mut self, k: &[u8]) -> Result<()>;
    /// An object ends; an error when no object is open.
    fn end_object(&mut self) -> Result<()>;
    /// A typed N-D array.
    fn ndarray(&mut self, a: NdArray) -> Result<()>;
    /// A value of its own (records, typed objects, extensions, decoded
    /// annotations).
    fn value(&mut self, v: Value) -> Result<()>;

    /// Runs long work that does not call the builder (decoding,
    /// decompression): a binding may release its interpreter lock around it.
    /// The work reports its own outcome through what it captures.
    fn heavy(&mut self, work: &mut dyn FnMut());

    /// Whether this builder takes placeholders: a [`DecodingBuilder`] then
    /// holds a root's annotations back, decodes them together (side by side,
    /// on the threads) once the root has ended, and gives each to
    /// [`fill`](Builder::fill). Without them, each is decoded where it stands.
    fn fills(&self) -> bool {
        false
    }

    /// A value given later by [`fill`](Builder::fill), in the place this call
    /// stands (ids count from 0 in each root).
    fn placeholder(&mut self, _id: usize) -> Result<()> {
        self.null()
    }

    /// The value of placeholder `id`; comes after its root has ended.
    fn fill(&mut self, _id: usize, _v: Value) -> Result<()> {
        Ok(())
    }
}

/// One open container of a [`ValueBuilder`]: the value being assembled and
/// the member name whose value comes next (C++ `ValueBuilder::Frame`).
struct Frame {
    v: Value,
    key: Key,
}

/// Builds [`Value`] trees from the events (each root kept, in order), as C++
/// `jdai::ValueBuilder`.
#[derive(Default)]
pub struct ValueBuilder {
    stack: Vec<Frame>,
    roots: Vec<Value>,
}

impl ValueBuilder {
    /// Adds a value to the container being assembled, or keeps it as a root
    /// when none is open (C++ `ValueBuilder::put`).
    fn put(&mut self, v: Value) {
        let frame = match self.stack.last_mut() {
            Some(f) => f,
            None => {
                self.roots.push(v);
                return;
            }
        };

        if frame.v.is_array() {
            frame.v.push(v);
        } else if let Value::Object(members) = &mut frame.v {
            // C++ `Value::append`: a member added without looking for an
            // existing one, so a repeated key is kept (for parsers)
            Arc::make_mut(members).push((std::mem::take(&mut frame.key), v));
        }
    }

    /// Reserves room for `hint` items or members, at most 2^20 of them (the
    /// cap C++ `begin_array` / `begin_object` put on the format's count).
    fn reserve(frame: &mut Frame, hint: usize) {
        if hint == 0 {
            return;
        }

        let n = hint.min(1 << 20);
        match &mut frame.v {
            Value::Array(a) => Arc::make_mut(a).items.reserve(n),
            Value::Object(m) => Arc::make_mut(m).reserve(n),
            _ => {}
        }
    }

    /// The roots read so far.
    pub fn roots(&self) -> &[Value] {
        &self.roots
    }

    /// The roots read so far, mutably (C++ `roots()`).
    pub fn roots_mut(&mut self) -> &mut Vec<Value> {
        &mut self.roots
    }

    /// Whether every container begun has ended (C++ `complete()`).
    pub fn complete(&self) -> bool {
        self.stack.is_empty()
    }
}

impl Builder for ValueBuilder {
    fn null(&mut self) -> Result<()> {
        self.put(Value::Null);
        Ok(())
    }

    fn boolean(&mut self, b: bool) -> Result<()> {
        self.put(Value::Bool(b));
        Ok(())
    }

    fn integer(&mut self, v: i64, t: DType) -> Result<()> {
        self.put(Value::integer(v, t));
        Ok(())
    }

    fn uinteger(&mut self, v: u64, t: DType) -> Result<()> {
        self.put(Value::uinteger(v, t));
        Ok(())
    }

    fn real(&mut self, v: f64, t: DType) -> Result<()> {
        self.put(Value::number(t, v));
        Ok(())
    }

    fn string(&mut self, s: &[u8]) -> Result<()> {
        // the bytes are kept as they came: a string that held bytes that are
        // not UTF-8 keeps them, so a round trip is exact (C++'s std::string)
        self.put(Value::string_bytes(s));
        Ok(())
    }

    fn bignum(&mut self, s: &[u8]) -> Result<()> {
        self.put(Value::bignum(s));
        Ok(())
    }

    fn begin_array(&mut self, hint: usize) -> Result<()> {
        let mut frame = Frame {
            v: Value::array(),
            key: Key::default(),
        };
        Self::reserve(&mut frame, hint);
        self.stack.push(frame);
        Ok(())
    }

    fn end_array(&mut self) -> Result<()> {
        let frame = self
            .stack
            .pop()
            .ok_or_else(|| Error::bad("end_array: no array is open"))?;
        self.put(frame.v);
        Ok(())
    }

    fn begin_object(&mut self, hint: usize) -> Result<()> {
        let mut frame = Frame {
            v: Value::object(),
            key: Key::default(),
        };
        Self::reserve(&mut frame, hint);
        self.stack.push(frame);
        Ok(())
    }

    fn key(&mut self, k: &[u8]) -> Result<()> {
        let frame = self
            .stack
            .last_mut()
            .ok_or_else(|| Error::bad("key: no object is open (a key outside a container)"))?;

        if !frame.v.is_object() {
            return Err(Error::bad(
                "key: the innermost open container is not an object",
            ));
        }

        frame.key = Key::from(k);
        Ok(())
    }

    fn end_object(&mut self) -> Result<()> {
        // C++ `end_object` is `end_array`: the same pop, and the frame's kind
        // decides where the value goes
        self.end_array()
    }

    fn ndarray(&mut self, a: NdArray) -> Result<()> {
        self.put(Value::Nd(Arc::new(a)));
        Ok(())
    }

    fn value(&mut self, v: Value) -> Result<()> {
        self.put(v);
        Ok(())
    }

    fn heavy(&mut self, work: &mut dyn FnMut()) {
        work();
    }
}

/// Replays a value as builder events: typed arrays as
/// [`ndarray`](Builder::ndarray), the rest by kind (C++ `jdai::emit`).
///
/// # Errors
///
/// When the target builder rejects an event.
pub fn emit<B: Builder + ?Sized>(v: &Value, b: &mut B) -> Result<()> {
    if v.is_array() || v.is_object() {
        crate::stack::guard(|| emit_here(v, b))
    } else {
        emit_here(v, b)
    }
}

fn emit_here<B: Builder + ?Sized>(v: &Value, b: &mut B) -> Result<()> {
    match v {
        Value::Null => b.null()?,
        Value::Bool(x) => b.boolean(*x)?,
        Value::Number(n) => {
            let t = n.dtype();
            if t.is_signed() {
                b.integer(n.as_i64(), t)?;
            } else if t.is_integer() || t == DType::Byte {
                b.uinteger(n.as_u64(), t)?;
            } else {
                b.real(n.as_f64(), t)?;
            }
        }
        Value::String(s) => b.shared_string(s)?,
        Value::BigNum(s) => b.bignum(s)?,
        Value::Array(items) => {
            b.begin_array(items.items.len())?;
            for item in items.items.iter() {
                emit(item, b)?;
            }
            b.end_array()?;
        }
        Value::Object(members) => {
            b.begin_object(members.len())?;
            for (k, val) in members.iter() {
                b.key(k.as_bytes())?;
                emit(val, b)?;
            }
            b.end_object()?;
        }
        // C++ shares the array's buffer here (`NDArray a = v.nd()`); the Rust
        // NdArray owns its bytes, so replaying copies them
        Value::Nd(a) => b.ndarray((**a).clone())?,
        Value::Ext(_) => b.value(v.clone())?,
    }

    Ok(())
}

/// Whether a member name is a JData keyword (with or without jsonlab's
/// prefixes), as C++ `jdai::jdata_keyword`.
pub fn jdata_keyword(k: &[u8]) -> bool {
    // _Name_, x0x5F_Name_ (MATLAB's encodevarname), x_Name_ (jdataencode's prefix)
    let (p, n) = if k.len() >= 6 && &k[..6] == b"x0x5F_" {
        (&k[5..], k.len() - 5)
    } else if k.len() >= 2 && k[0] == b'x' && k[1] == b'_' {
        (&k[1..], k.len() - 1)
    } else {
        (k, k.len())
    };

    if n < 3 || p[0] != b'_' || p[n - 1] != b'_' {
        return false;
    }

    const WORDS: [&[u8]; 3] = [b"_Array", b"_ByteStream_", b"_Enum"];

    WORDS.iter().any(|w| n >= w.len() && p[..w.len()] == w[..])
}

/// Whether a member name is `_DataInfo_` (with or without jsonlab's
/// prefixes), as the file-private `jdata_infokey` of `builder.cpp`.
fn jdata_infokey(k: &[u8]) -> bool {
    k == b"_DataInfo_" || k == b"x_DataInfo_" || k == b"x0x5F_DataInfo_"
}

/// The memory order a decode asks for, as C++ maps `DecodeOptions::order`
/// (anything but `Keep` is row- or column-major).
fn wanted_order(o: &DecodeOptions) -> Option<Order> {
    match o.order {
        OrderMode::Keep => None,
        OrderMode::RowMajor => Some(Order::RowMajor),
        OrderMode::ColMajor => Some(Order::ColMajor),
    }
}

/// Decodes JData annotations on the way to a target builder (C++
/// `jdai::DecodingBuilder`; see the [module docs](self) for what it gathers).
///
/// The events go to `target` unchanged, except that an annotation is gathered
/// as a [`Value`] (with a [`ValueBuilder`]), decoded with
/// [`jdata::decode`], and replayed to the target as the
/// value it stands for.
pub struct DecodingBuilder<'a, T: Builder + ?Sized = dyn Builder + 'a> {
    t: &'a mut T,
    o: DecodeOptions,
    cap: ValueBuilder,    // an annotation being gathered
    capdepth: usize,      // its open containers (0: not gathering)
    depth: usize,         // the target's open containers
    deferred: Vec<Value>, // annotations held back for decoding together
    pending_hint: usize,  // an object begun whose first member is not read yet
    open_pending: bool,
    inforoot: bool,  // reading the value of a first _DataInfo_ member
    infowait: bool,  // read: the next member tells what the object is
    infokey: String, // that member's name, as written
    infoval: Value,  // and its value
    payloads: bool,  // arrays may be views of the input: none is given to the target
}

impl<'a, T: Builder + ?Sized> DecodingBuilder<'a, T> {
    /// A builder decoding into `t` with these options (C++'s default
    /// `DecodeOptions()`).
    pub fn new(t: &'a mut T, o: &DecodeOptions) -> DecodingBuilder<'a, T> {
        DecodingBuilder {
            t,
            o: *o,
            cap: ValueBuilder::default(),
            capdepth: 0,
            depth: 0,
            deferred: Vec::new(),
            pending_hint: 0,
            open_pending: false,
            inforoot: false,
            infowait: false,
            infokey: String::new(),
            infoval: Value::Null,
            payloads: false,
        }
    }

    /// The parser gives payloads as views of its input (C++
    /// `DecodingBuilder::payloads`): what is left of them after decoding is
    /// copied before the target gets it.
    pub(crate) fn payloads(&mut self) {
        self.payloads = true;
    }

    /// `v` decoded, on its way to the target.
    fn decoded(v: &Value, o: &DecodeOptions, payloads: bool) -> Result<Value> {
        let d = jdata::decode(v, o)?;
        Ok(if payloads { crate::api::owned(d) } else { d })
    }

    /// The options this builder decodes with (as given at [`new`](Self::new)).
    pub fn options(&self) -> DecodeOptions {
        self.o
    }

    /// Whether an annotation is being gathered (C++ `gathering()`).
    fn gathering(&self) -> bool {
        self.capdepth > 0 || self.inforoot
    }

    /// The number that "_NaN_", "_Inf_", "-_Inf_" or "+_Inf_" stands for (as
    /// jdata_decode reads them).
    fn special(&self, s: &[u8]) -> Option<f64> {
        if !self.o.special_strings || !(s.len() == 5 || s.len() == 6) {
            return None;
        }

        match s {
            b"_NaN_" => Some(f64::NAN),
            b"_Inf_" | b"+_Inf_" => Some(f64::INFINITY),
            b"-_Inf_" => Some(f64::NEG_INFINITY),
            _ => None,
        }
    }

    /// An object begun but not yet given to the target (C++
    /// `flush_pending`).
    fn flush_pending(&mut self) -> Result<()> {
        if self.open_pending {
            self.open_pending = false;
            self.depth += 1;
            self.t.begin_object(self.pending_hint)?;
        }

        Ok(())
    }

    /// A container of the target has ended (C++ `closed`).
    fn closed(&mut self) -> Result<()> {
        self.depth = self.depth.saturating_sub(1);
        if self.depth == 0 {
            self.flush_deferred()?;
        }

        Ok(())
    }

    /// The held-back annotations, decoded together and given to the target by
    /// [`fill`](Builder::fill) (C++ `flush_deferred`).
    fn flush_deferred(&mut self) -> Result<()> {
        if self.deferred.is_empty() {
            return Ok(());
        }

        // one slot per annotation: the workers fill them, and every job runs
        // to the end before the first failure is reported (C++ parallel_jobs
        // rethrows the first exception after all jobs have stopped)
        let done: Vec<Arc<Mutex<Option<Result<Value>>>>> = (0..self.deferred.len())
            .map(|_| Arc::new(Mutex::new(None)))
            .collect();
        let deferred = std::mem::take(&mut self.deferred);
        let refs: Vec<&Value> = deferred.iter().collect();
        let (o, payloads) = (self.o, self.payloads);

        self.t.heavy(&mut || {
            on_threads(refs.len(), 0, |k| {
                let r = Self::decoded(refs[k], &o, payloads);
                if let Ok(mut slot) = done[k].lock() {
                    *slot = Some(r);
                }
            });
        });

        let mut first_err: Option<Error> = None;
        let mut filled: Vec<(usize, Value)> = Vec::new();

        for (k, slot) in done.iter().enumerate() {
            if let Ok(mut s) = slot.lock() {
                match s.take() {
                    Some(Ok(v)) => filled.push((k, v)),
                    Some(Err(e)) => {
                        first_err.get_or_insert(e);
                    }
                    None => {}
                }
            }
        }

        if let Some(e) = first_err {
            return Err(e);
        }

        for (k, v) in filled {
            self.t.fill(k, v)?;
        }

        Ok(())
    }

    /// The gathered annotation has ended: decoded and given to the target, or
    /// held back for the root's others (C++ `finish_capture`).
    fn finish_capture(&mut self) -> Result<()> {
        let v = self.cap.roots_mut().pop().unwrap_or_default();

        if self.depth > 0 && self.t.fills() {
            // inside a root: decoded with the root's others
            self.deferred.push(v);
            let id = self.deferred.len() - 1;
            return self.t.placeholder(id);
        }

        let (o, payloads) = (self.o, self.payloads);
        let mut r: Result<Value> = Err(Error::bad("the annotation was not decoded"));
        self.t.heavy(&mut || {
            r = Self::decoded(&v, &o, payloads);
        });
        let d = r?;
        emit(&d, &mut *self.t)
    }

    /// The `_DataInfo_` value is read (C++ `info_done`).
    fn info_done(&mut self) {
        self.inforoot = false;
        self.infowait = true;
        self.infoval = self.cap.roots_mut().pop().unwrap_or_default();
    }

    /// ... and given to the target, as an ordinary member (C++ `info_out`).
    fn info_out(&mut self) -> Result<()> {
        self.flush_pending()?;
        let key = std::mem::take(&mut self.infokey);
        self.t.key(key.as_bytes())?;

        let (o, payloads) = (self.o, self.payloads);
        let mut r: Result<Value> = Err(Error::bad("the metadata was not decoded"));
        self.t.heavy(&mut || {
            r = Self::decoded(&self.infoval, &o, payloads);
        });
        self.infoval = Value::Null;
        let d = r?;
        emit(&d, &mut *self.t)
    }
}

// The gather step every leaf event goes through first (C++ `JDAI_GATHER`):
// while an annotation is being gathered the event goes to the capture, and a
// finished `_DataInfo_` value is noted; otherwise an object begun whose first
// member has not been read yet is given to the target now.
macro_rules! gather {
    ($self:ident, $call:ident($($arg:expr),* $(,)?)) => {
        if $self.gathering() {
            $self.cap.$call($($arg),*)?;
            if $self.inforoot && $self.capdepth == 0 {
                $self.info_done();
            }
            return Ok(());
        }
        $self.flush_pending()?;
    };
}

impl<T: Builder + ?Sized> Builder for DecodingBuilder<'_, T> {
    fn null(&mut self) -> Result<()> {
        gather!(self, null());
        self.t.null()
    }

    fn boolean(&mut self, b: bool) -> Result<()> {
        gather!(self, boolean(b));
        self.t.boolean(b)
    }

    fn integer(&mut self, v: i64, t: DType) -> Result<()> {
        gather!(self, integer(v, t));
        self.t.integer(v, t)
    }

    fn uinteger(&mut self, v: u64, t: DType) -> Result<()> {
        gather!(self, uinteger(v, t));
        self.t.uinteger(v, t)
    }

    fn real(&mut self, v: f64, t: DType) -> Result<()> {
        gather!(self, real(v, t));
        self.t.real(v, t)
    }

    fn string(&mut self, s: &[u8]) -> Result<()> {
        gather!(self, string(s));

        if let Some(x) = self.special(s) {
            return self.t.real(x, DType::Double);
        }

        self.t.string(s)
    }

    fn shared_string(&mut self, s: &Str) -> Result<()> {
        gather!(self, value(Value::String(s.clone())));

        if let Some(x) = self.special(s) {
            return self.t.real(x, DType::Double);
        }

        self.t.shared_string(s)
    }

    fn bignum(&mut self, s: &[u8]) -> Result<()> {
        gather!(self, bignum(s));
        self.t.bignum(s)
    }

    fn begin_array(&mut self, hint: usize) -> Result<()> {
        if self.gathering() {
            self.capdepth += 1;
            return self.cap.begin_array(hint);
        }

        self.flush_pending()?;
        self.depth += 1;
        self.t.begin_array(hint)
    }

    fn end_array(&mut self) -> Result<()> {
        if self.gathering() {
            self.cap.end_array()?;
            self.capdepth = self.capdepth.saturating_sub(1);
            if self.capdepth == 0 {
                if self.inforoot {
                    self.info_done();
                } else {
                    self.finish_capture()?;
                }
            }
            return Ok(());
        }

        self.t.end_array()?;
        self.closed()
    }

    fn begin_object(&mut self, hint: usize) -> Result<()> {
        if self.gathering() {
            self.capdepth += 1;
            return self.cap.begin_object(hint);
        }

        // whether it is an annotation is known at its first member
        self.flush_pending()?;
        self.open_pending = true;
        self.pending_hint = hint;
        Ok(())
    }

    fn key(&mut self, k: &[u8]) -> Result<()> {
        if self.gathering() {
            return self.cap.key(k);
        }

        if self.infowait {
            self.infowait = false;

            if jdata_keyword(k) {
                // {"_DataInfo_": .., "_ArrayType_": ..}: an annotation with
                // its metadata
                self.open_pending = false;
                self.capdepth = 1;
                self.cap.begin_object(self.pending_hint)?;
                let key = std::mem::take(&mut self.infokey);
                self.cap.key(key.as_bytes())?;
                self.cap
                    .value(std::mem::replace(&mut self.infoval, Value::Null))?;
                return self.cap.key(k);
            }

            self.info_out()?;
            return self.t.key(k);
        }

        if self.open_pending && jdata_keyword(k) {
            self.open_pending = false;
            self.capdepth = 1;
            self.cap.begin_object(self.pending_hint)?;
            return self.cap.key(k);
        }

        if self.open_pending && jdata_infokey(k) {
            // its value is read aside; the next member tells whether this is
            // an annotation
            self.infokey = String::from_utf8_lossy(k).into_owned();
            self.inforoot = true;
            return Ok(());
        }

        self.flush_pending()?;
        self.t.key(k)
    }

    fn end_object(&mut self) -> Result<()> {
        if self.gathering() {
            self.cap.end_object()?;
            self.capdepth = self.capdepth.saturating_sub(1);
            if self.capdepth == 0 {
                if self.inforoot {
                    self.info_done();
                } else {
                    self.finish_capture()?;
                }
            }
            return Ok(());
        }

        if self.infowait {
            // {"_DataInfo_": ..} alone
            self.infowait = false;
            self.info_out()?;
        }

        self.flush_pending()?; // {}: begun and ended
        self.t.end_object()?;
        self.closed()
    }

    fn ndarray(&mut self, mut a: NdArray) -> Result<()> {
        gather!(self, ndarray(a));

        if self.payloads && matches!(a.buf, Buffer::View { .. }) {
            a.buf = Buffer::copy_of(&a.buf);
        }

        if let Some(want) = wanted_order(&self.o) {
            if a.order_free() {
                a.order = want;
            } else if a.order != want {
                let r = a.to_order(want);
                return self.t.ndarray(r);
            }
        }

        self.t.ndarray(a)
    }

    fn value(&mut self, v: Value) -> Result<()> {
        gather!(self, value(v));
        let (o, payloads) = (self.o, self.payloads);
        let mut r: Result<Value> = Err(Error::bad("the value was not decoded"));
        self.t.heavy(&mut || {
            r = Self::decoded(&v, &o, payloads);
        });
        let d = r?;
        emit(&d, &mut *self.t)
    }

    fn heavy(&mut self, work: &mut dyn FnMut()) {
        self.t.heavy(work);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A builder recording the events it is given as a [`ValueBuilder`], and
    /// taking placeholders: for the [`DecodingBuilder`] tests.
    #[derive(Default)]
    struct Recorder {
        vb: ValueBuilder,
        placeholder_ids: Vec<usize>,
        filled: Vec<(usize, Value)>,
    }

    impl Builder for Recorder {
        fn null(&mut self) -> Result<()> {
            self.vb.null()
        }
        fn boolean(&mut self, b: bool) -> Result<()> {
            self.vb.boolean(b)
        }
        fn integer(&mut self, v: i64, t: DType) -> Result<()> {
            self.vb.integer(v, t)
        }
        fn uinteger(&mut self, v: u64, t: DType) -> Result<()> {
            self.vb.uinteger(v, t)
        }
        fn real(&mut self, v: f64, t: DType) -> Result<()> {
            self.vb.real(v, t)
        }
        fn string(&mut self, s: &[u8]) -> Result<()> {
            self.vb.string(s)
        }
        fn bignum(&mut self, s: &[u8]) -> Result<()> {
            self.vb.bignum(s)
        }
        fn begin_array(&mut self, hint: usize) -> Result<()> {
            self.vb.begin_array(hint)
        }
        fn end_array(&mut self) -> Result<()> {
            self.vb.end_array()
        }
        fn begin_object(&mut self, hint: usize) -> Result<()> {
            self.vb.begin_object(hint)
        }
        fn key(&mut self, k: &[u8]) -> Result<()> {
            self.vb.key(k)
        }
        fn end_object(&mut self) -> Result<()> {
            self.vb.end_object()
        }
        fn ndarray(&mut self, a: NdArray) -> Result<()> {
            self.vb.ndarray(a)
        }
        fn value(&mut self, v: Value) -> Result<()> {
            self.vb.value(v)
        }
        fn heavy(&mut self, work: &mut dyn FnMut()) {
            work();
        }
        fn fills(&self) -> bool {
            true
        }
        fn placeholder(&mut self, id: usize) -> Result<()> {
            self.placeholder_ids.push(id);
            self.null() // as the default stands, the place holds a null for now
        }
        fn fill(&mut self, id: usize, v: Value) -> Result<()> {
            self.filled.push((id, v));
            Ok(())
        }
    }

    fn typed_bytes(dtype: DType, dims: Vec<u64>, order: Order, bytes: Vec<u8>) -> NdArray {
        NdArray::from_bytes(dtype, dims, order, false, bytes).expect("the array")
    }

    #[test]
    fn a_nested_value_is_built_event_by_event() {
        let mut b = ValueBuilder::default();
        b.begin_object(2).unwrap();
        b.key(b"name").unwrap();
        b.begin_array(3).unwrap();
        b.begin_array(0).unwrap();
        b.integer(1, DType::Int64).unwrap();
        b.real(2.5, DType::Double).unwrap();
        b.boolean(true).unwrap();
        b.end_array().unwrap();
        b.string(b"x").unwrap();
        b.bignum(b"99").unwrap();
        b.null().unwrap();
        b.end_array().unwrap();
        b.key(b"nd").unwrap();
        b.ndarray(typed_bytes(
            DType::Int16,
            vec![2, 2],
            Order::RowMajor,
            vec![1u8; 8],
        ))
        .unwrap();
        b.end_object().unwrap();

        assert!(b.complete());
        assert_eq!(b.roots().len(), 1);

        let want = Value::map(vec![
            (
                "name",
                Value::list(vec![
                    Value::list(vec![
                        Value::integer(1, DType::Int64),
                        Value::number(DType::Double, 2.5),
                        Value::Bool(true),
                    ]),
                    Value::string("x"),
                    Value::bignum(b"99"),
                    Value::Null,
                ]),
            ),
            (
                "nd",
                Value::nd(typed_bytes(
                    DType::Int16,
                    vec![2, 2],
                    Order::RowMajor,
                    vec![1u8; 8],
                )),
            ),
        ]);
        assert_eq!(b.roots()[0], want);
    }

    #[test]
    fn several_roots_are_kept_in_order() {
        let mut b = ValueBuilder::default();
        b.begin_array(2).unwrap();
        b.integer(1, DType::Int32).unwrap();
        b.string(b"two").unwrap();
        b.end_array().unwrap();
        b.boolean(false).unwrap();
        b.begin_object(0).unwrap();
        b.end_object().unwrap();

        assert!(b.complete());
        assert_eq!(
            b.roots(),
            &[
                Value::list(vec![Value::integer(1, DType::Int32), Value::string("two")]),
                Value::Bool(false),
                Value::object(),
            ][..]
        );
    }

    #[test]
    fn a_repeated_key_is_kept_as_written() {
        let mut b = ValueBuilder::default();
        b.begin_object(0).unwrap();
        b.key(b"k").unwrap();
        b.integer(1, DType::Int64).unwrap();
        b.key(b"k").unwrap();
        b.integer(2, DType::Int64).unwrap();
        b.end_object().unwrap();

        // C++ Value::append adds the member without looking for an existing one
        let want = Value::map(vec![
            ("k", Value::integer(1, DType::Int64)),
            ("k", Value::integer(2, DType::Int64)),
        ]);
        assert_eq!(b.roots()[0], want);
    }

    #[test]
    fn a_mismatched_end_or_key_is_an_error() {
        let mut b = ValueBuilder::default();
        assert!(b.end_array().is_err());
        assert!(b.end_object().is_err());
        assert!(b.key(b"k").is_err()); // no container open

        b.begin_array(0).unwrap();
        assert!(b.key(b"k").is_err()); // a key inside a list

        // C++ end_object is end_array: it closes whatever is open, so the
        // array just closed and the next end finds nothing
        b.end_object().unwrap();
        assert!(b.end_array().is_err());
    }

    #[test]
    fn emit_replays_a_value_as_events() {
        let v = Value::map(vec![
            ("a", Value::integer(7, DType::Int32)),
            (
                "b",
                Value::nd(typed_bytes(
                    DType::Double,
                    vec![2],
                    Order::RowMajor,
                    vec![0u8; 16],
                )),
            ),
            ("c", Value::extension(3, vec![9])),
            ("d", Value::bignum(b"123456789012345678901234567890")),
        ]);

        let mut b = ValueBuilder::default();
        emit(&v, &mut b).unwrap();
        assert!(b.complete());
        assert_eq!(b.roots(), &[v.clone()][..]);

        // through the trait object as well
        let mut b2 = ValueBuilder::default();
        emit(&v, &mut b2).unwrap();
        assert_eq!(b2.roots(), &[v][..]);
    }

    #[test]
    fn keywords_are_recognised_with_their_prefixes() {
        assert!(jdata_keyword(b"_ArraySize_"));
        assert!(jdata_keyword(b"_ByteStream_"));
        assert!(jdata_keyword(b"_EnumKey_"));
        assert!(jdata_keyword(b"x_ArrayType_"));
        assert!(jdata_keyword(b"x0x5F_ArrayData_"));
        assert!(!jdata_keyword(b"name"));
        assert!(!jdata_keyword(b"_Array")); // not closed by _
        assert!(!jdata_keyword(b"__"));
        assert!(jdata_infokey(b"_DataInfo_"));
        assert!(jdata_infokey(b"x_DataInfo_"));
        assert!(jdata_infokey(b"x0x5F_DataInfo_"));
        assert!(!jdata_infokey(b"_DataInfo"));
    }

    /// The events of an annotation object `{"_ArrayType_": .., "_ArraySize_":
    /// [n], "_ArrayData_": [..]}` for a 1-D array of `n` doubles.
    fn annotation_events<T: Builder>(
        d: &mut DecodingBuilder<'_, T>,
        dtype: &[u8],
        n: i64,
        vals: &[(f64, DType)],
    ) {
        d.begin_object(0).unwrap();
        d.key(b"_ArrayType_").unwrap();
        d.string(dtype).unwrap();
        d.key(b"_ArraySize_").unwrap();
        d.begin_array(0).unwrap();
        d.integer(n, DType::Int64).unwrap();
        d.end_array().unwrap();
        d.key(b"_ArrayData_").unwrap();
        d.begin_array(0).unwrap();
        for &(v, t) in vals {
            d.real(v, t).unwrap();
        }
        d.end_array().unwrap();
        d.end_object().unwrap();
    }

    #[test]
    fn an_annotation_becomes_the_array_it_stands_for() {
        let mut target = ValueBuilder::default();
        {
            let mut d = DecodingBuilder::new(&mut target, &DecodeOptions::default());
            d.begin_object(1).unwrap();
            d.key(b"a").unwrap();
            annotation_events(
                &mut d,
                b"single",
                2,
                &[(1.0, DType::Single), (2.0, DType::Single)],
            );
            d.end_object().unwrap();
        }

        let nd = target.roots()[0].get("a").expect("the member");
        assert!(nd.is_ndarray(), "the annotation was decoded: {:?}", nd);
        assert_eq!(nd.as_ndarray().unwrap().dims, vec![2]);
        assert_eq!(nd.as_ndarray().unwrap().dtype, DType::Single);
    }

    #[test]
    fn a_keyword_after_an_ordinary_member_stays_an_object() {
        // the one difference from jdata_decode: a builder keeps such an object
        let mut target = ValueBuilder::default();
        {
            let mut d = DecodingBuilder::new(&mut target, &DecodeOptions::default());
            d.begin_object(0).unwrap();
            d.key(b"name").unwrap();
            d.string(b"x").unwrap();
            d.key(b"_ArrayType_").unwrap();
            d.string(b"double").unwrap();
            d.end_object().unwrap();
        }

        let root = &target.roots()[0];
        assert!(root.is_object());
        assert_eq!(root.get("name"), Some(&Value::string("x")));
        assert_eq!(root.get("_ArrayType_"), Some(&Value::string("double")));
    }

    #[test]
    fn special_strings_become_numbers() {
        let mut target = ValueBuilder::default();
        {
            let mut d = DecodingBuilder::new(&mut target, &DecodeOptions::default());
            d.begin_array(0).unwrap();
            d.string(b"_NaN_").unwrap();
            d.string(b"-_Inf_").unwrap();
            d.string(b"+_Inf_").unwrap();
            d.string(b"_Ordinary_").unwrap();
            d.end_array().unwrap();
        }

        let items = target.roots()[0].as_array().unwrap().to_vec();
        assert_eq!(items.len(), 4);
        assert!(items[0].as_double().unwrap().is_nan());
        assert_eq!(items[1].as_double().unwrap(), f64::NEG_INFINITY);
        assert_eq!(items[2].as_double().unwrap(), f64::INFINITY);
        assert_eq!(items[3], Value::string("_Ordinary_"));
    }

    #[test]
    fn datainfo_with_a_keyword_is_decoded_with_its_metadata() {
        let mut target = ValueBuilder::default();
        {
            let mut d = DecodingBuilder::new(&mut target, &DecodeOptions::default());
            d.begin_object(0).unwrap();
            d.key(b"t").unwrap();
            d.begin_object(0).unwrap();
            d.key(b"_DataInfo_").unwrap();
            d.begin_object(0).unwrap();
            d.key(b"Class").unwrap();
            d.string(b"x").unwrap();
            d.end_object().unwrap();
            d.key(b"_ArrayType_").unwrap();
            d.string(b"single").unwrap();
            d.key(b"_ArraySize_").unwrap();
            d.begin_array(0).unwrap();
            d.integer(2, DType::Int64).unwrap();
            d.end_array().unwrap();
            d.key(b"_ArrayData_").unwrap();
            d.begin_array(0).unwrap();
            d.real(1.0, DType::Single).unwrap();
            d.real(2.0, DType::Single).unwrap();
            d.end_array().unwrap();
            d.end_object().unwrap();
            d.end_object().unwrap();
        }

        let nd = target.roots()[0].get("t").expect("the member");
        assert!(nd.is_ndarray(), "decoded: {:?}", nd);
        assert_eq!(nd.as_ndarray().unwrap().dtype, DType::Single);
    }

    #[test]
    fn a_lone_datainfo_goes_out_as_an_ordinary_member() {
        let mut target = ValueBuilder::default();
        {
            let mut d = DecodingBuilder::new(&mut target, &DecodeOptions::default());
            d.begin_object(0).unwrap();
            d.key(b"m").unwrap();
            d.begin_object(0).unwrap();
            d.key(b"_DataInfo_").unwrap();
            d.begin_object(0).unwrap();
            d.key(b"Author").unwrap();
            d.string(b"q").unwrap();
            d.end_object().unwrap();
            d.end_object().unwrap();
            d.end_object().unwrap();
        }

        // _DataInfo_ is not a keyword, so the object stays as it is
        let m = target.roots()[0].get("m").expect("the member");
        assert!(m.is_object());
        assert!(m.get("_DataInfo_").is_some());
    }

    #[test]
    fn fills_are_decoded_together_when_the_root_ends() {
        let mut rec = Recorder::default();
        {
            let mut d = DecodingBuilder::new(&mut rec, &DecodeOptions::default());
            // a root object with two annotations: gathered, placeholders given,
            // both decoded together when the root ends
            d.begin_object(0).unwrap();
            d.key(b"a").unwrap();
            annotation_events(&mut d, b"single", 1, &[(7.0, DType::Single)]);
            d.key(b"b").unwrap();
            d.begin_object(0).unwrap();
            d.key(b"_ArrayType_").unwrap();
            d.string(b"uint8").unwrap();
            d.key(b"_ArraySize_").unwrap();
            d.begin_array(0).unwrap();
            d.integer(2, DType::Int64).unwrap();
            d.end_array().unwrap();
            d.key(b"_ArrayData_").unwrap();
            d.begin_array(0).unwrap();
            d.uinteger(1, DType::UInt8).unwrap();
            d.uinteger(2, DType::UInt8).unwrap();
            d.end_array().unwrap();
            d.end_object().unwrap();
            d.key(b"plain").unwrap();
            d.integer(0, DType::Int64).unwrap();
            d.end_object().unwrap(); // the root ends: the fills come now
        }

        // the placeholders stood where the annotations were, in reading order;
        // the decoded arrays came to fill() when the root ended
        assert_eq!(rec.placeholder_ids, vec![0, 1]);
        assert_eq!(rec.filled.len(), 2, "both annotations were filled");
        assert_eq!(rec.filled[0].0, 0);
        assert_eq!(rec.filled[1].0, 1);
        assert!(rec.filled[0].1.is_ndarray(), "{:?}", rec.filled[0].1);
        assert!(rec.filled[1].1.is_ndarray(), "{:?}", rec.filled[1].1);
        assert_eq!(rec.filled[1].1.as_ndarray().unwrap().dtype, DType::UInt8);

        let root = &rec.vb.roots()[0];
        assert_eq!(root.get("a"), Some(&Value::Null)); // the placeholder's null
        assert_eq!(root.get("plain"), Some(&Value::integer(0, DType::Int64)));
    }

    #[test]
    fn an_array_order_asked_for_is_applied() {
        let a = typed_bytes(DType::Double, vec![2, 3], Order::RowMajor, vec![0u8; 48]);

        let o = DecodeOptions {
            order: OrderMode::ColMajor,
            ..DecodeOptions::default()
        };
        let mut target = ValueBuilder::default();
        {
            let mut d = DecodingBuilder::new(&mut target, &o);
            d.ndarray(a.clone()).unwrap();
        }

        let got = target.roots()[0].as_ndarray().unwrap().clone();
        assert_eq!(got.order, Order::ColMajor);
        // the same memory read the other way: equal to the original
        assert_eq!(got, a);
    }

    /// A document streamed through a DecodingBuilder (emit's events) reads as
    /// jdata::decode reads it, in each order mode: annotations holding nulls,
    /// booleans, unsigned and real numbers and big numbers among their members,
    /// annotations nested in lists and objects, a whole annotation given at once.
    #[test]
    fn streamed_documents_decode_as_decode_does() {
        let o = crate::json::JsonReadOptions {
            integers: true,
            ..Default::default()
        };
        let texts = [
            r#"{"a":{"_ArrayType_":"uint8","_ArraySize_":[2,2],"_ArrayData_":[1,2,3,4]},"b":[null,true,false,1.5,18446744073709551615]}"#,
            r#"[{"_ArrayType_":"double","_ArraySize_":[3],"_ArrayData_":[1,null,3]},{"x":{"_ArrayType_":"logical","_ArraySize_":[2],"_ArrayData_":[true,false]}}]"#,
            r#"{"m":{"_ArrayType_":"single","_ArraySize_":[2,3],"_ArrayOrder_":"c","_ArrayData_":[1,2,3,4,5,6]},"s":"t","n":null,"f":false}"#,
            r#"{"c":{"_ArrayType_":"double","_ArraySize_":[2],"_ArrayIsComplex_":true,"_ArrayData_":[[1,2],[3,4]]},"e":{"_ArrayType_":"int8","_ArraySize_":[0],"_ArrayData_":[]}}"#,
            r#"{"keep":{"_ArrayType_":"double","_ArraySize_":[2],"_ArrayData_":[1,2],"_ArrayLabel_":"extra"},"big":1e400,"neg":-1e400}"#,
            r#"{"_DataInfo_":{"author":"x","n":1},"v":{"_ArrayType_":"uint16","_ArraySize_":[2],"_ArrayData_":[7,8]}}"#,
        ];
        for t in texts {
            let doc = crate::json::parse_bytes(t.as_bytes(), &o).unwrap();
            for order in [OrderMode::Keep, OrderMode::RowMajor, OrderMode::ColMajor] {
                let d = DecodeOptions {
                    order,
                    ..DecodeOptions::default()
                };
                // (a document decode refuses must fail streamed as well)
                let want = jdata::decode(&doc, &d);
                let mut target = ValueBuilder::default();
                let got = {
                    let mut b = DecodingBuilder::new(&mut target, &d);
                    assert_eq!(b.options().order, order);
                    emit(&doc, &mut b)
                };
                match want {
                    Ok(w) => {
                        assert!(got.is_ok(), "{t} {order:?}: {got:?}");
                        assert_eq!(target.roots()[0], w, "{t} {order:?}");
                    }
                    Err(_) => assert!(got.is_err(), "{t} {order:?}"),
                }
            }
        }
        // a big number and a whole annotation, as a reader hands them over
        let mut target = ValueBuilder::default();
        {
            let mut b = DecodingBuilder::new(&mut target, &DecodeOptions::default());
            b.begin_array(3).unwrap();
            b.bignum(b"123456789012345678901234567890").unwrap();
            let ann = crate::json::parse_bytes(
                br#"{"_ArrayType_":"int32","_ArraySize_":[2],"_ArrayData_":[5,6]}"#,
                &o,
            )
            .unwrap();
            b.value(ann).unwrap();
            b.uinteger(7, DType::UInt8).unwrap();
            b.end_array().unwrap();
        }
        let root = &target.roots()[0];
        assert!(root.at_index(0).unwrap().is_bignum());
        assert!(root.at_index(1).unwrap().is_ndarray());
        assert_eq!(root.at_index(2).unwrap().as_u64().unwrap(), 7);
    }

    #[test]
    fn a_broken_annotation_is_reported() {
        // _ArrayType_ names no element type: the decode fails, and the error
        // reaches the caller through the event that ends the annotation
        let mut target = ValueBuilder::default();
        let mut d = DecodingBuilder::new(&mut target, &DecodeOptions::default());
        d.begin_object(0).unwrap();
        d.key(b"_ArrayType_").unwrap();
        d.string(b"not-a-type").unwrap();
        d.key(b"_ArraySize_").unwrap();
        d.begin_array(0).unwrap();
        d.integer(1, DType::Int64).unwrap();
        d.end_array().unwrap();
        d.key(b"_ArrayData_").unwrap();
        d.begin_array(0).unwrap();
        d.real(1.0, DType::Double).unwrap();
        d.end_array().unwrap();

        assert!(d.end_object().is_err());
    }
}
