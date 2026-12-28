// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! BJData, UBJSON and MessagePack read as events, without building the
//! document: what [`json_events`](crate::json_events) does for JSON text.
//!
//! The items of a typed array are read one at a time, and so are the records
//! of an interleaved structure-of-arrays, so a document is read in the memory
//! of its longest string and its nesting depth. Three kinds of block have to
//! be in the buffer whole, as the bytes lie in the file, because their items
//! are not stored in the order they are given: a column-major N-D array,
//! columnar structure-of-arrays records, and records with an offset table.
//! Their items are still made one at a time.
//!
//! ```
//! use jdai::bjdata::ReadOptions;
//! use jdai::binary_events::BinaryParser;
//! use jdai::json_events::{Event, Step};
//!
//! let mut p = BinaryParser::bjdata(ReadOptions::new());
//! let (bytes, mut at) = (b"{U\x01a[$U#U\x02\x07\x08}", 0);
//! let mut leaves = 0;
//! loop {
//!     match p.next(bytes, &mut at, true)? {
//!         Step::Event(Event::Leaf(_path, _value)) => leaves += 1,
//!         Step::Event(_) => {}
//!         Step::More | Step::End => break,
//!     }
//! }
//! assert_eq!(leaves, 2);
//! # Ok::<(), jdai::Error>(())
//! ```

use crate::bjdata::{fixed_size, Head, ReadOptions, Reader, Soa};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::json_events::{Event, Step};
use crate::msgpack::{MpReader, TYPED};
use crate::value::{NdArray, Order, Value};

/// Why there is no event.
enum Stop {
    /// Nothing is left, between two top-level values.
    End,
    /// The bytes at hand end too soon; the error if no more follow.
    Short(Error),
    Bad(Error),
}

/// `r`'s error, made at `at` of the buffer; `cut` when it is for want of bytes.
fn stop(e: Error, cut: bool, at: usize) -> Stop {
    let e = match e {
        Error::Malformed {
            msg,
            pos: Some(pos),
        } => Error::malformed(msg, pos + at),
        e => e,
    };
    if cut {
        Stop::Short(e)
    } else {
        Stop::Bad(e)
    }
}

/// What the items of a block are.
enum Item {
    /// an empty list: the first zero dimension comes right after the others
    Empty,
    /// numbers of a marker, `size` bytes each
    Number {
        m: u8,
        size: usize,
    },
    Record(Box<Soa>),
}

/// A typed array or structure-of-arrays records, being given item by item.
struct Block {
    item: Item,
    dims: Vec<u64>,
    order: Order,
    /// all of it has to be in the buffer before its first item
    hold: bool,
    ready: bool,
    /// when held: where it ends
    end: usize,
    /// the index of the item, and how many dimensions of it are open
    idx: Vec<u64>,
    level: usize,
    /// the item at `idx` has been given
    given: bool,
}

impl Block {
    fn new(item: Item, mut dims: Vec<u64>, order: Order, hold: bool) -> Block {
        if dims.is_empty() {
            dims.push(1); // no dimensions at all: one element
        }

        let mut b = Block {
            item,
            order,
            hold,
            ready: false,
            end: 0,
            idx: Vec::new(),
            level: 0,
            given: false,
            dims,
        };

        if let Some(z) = b.dims.iter().position(|&d| d == 0) {
            b.dims.truncate(z);
            b.item = Item::Empty;
            b.hold = false;
        }

        b.level = b.dims.len();
        b.idx = vec![0; b.level];
        b
    }

    /// Where the item is among those of a block held whole.
    fn offset(&self) -> u64 {
        let step = |c: u64, (&i, &d): (&u64, &u64)| c * d + i;
        let axes = self.idx.iter().zip(&self.dims);
        match self.order {
            Order::RowMajor => axes.fold(0, step),
            Order::ColMajor => axes.rev().fold(0, step),
        }
    }
}

enum Frame {
    /// An array or object of values: how many have begun, how many are left
    /// (None: up to its end marker), the marker they share or 0.
    Items {
        object: bool,
        begun: u64,
        left: Option<u64>,
        t: u8,
    },
    Block(Box<Block>),
}

/// What a value starts with.
enum Opened {
    Leaf(Value),
    Frame(Frame),
}

fn items(object: bool, left: Option<u64>, t: u8) -> Opened {
    Opened::Frame(Frame::Items {
        object,
        begun: 0,
        left,
        t,
    })
}

fn block(b: Block) -> Opened {
    if b.dims.is_empty() {
        return Opened::Leaf(Value::array());
    }
    Opened::Frame(Frame::Block(Box::new(b)))
}

/// A resumable reader of BJData, UBJSON or MessagePack; see the
/// [module](self). It is used as an
/// [`EventParser`](crate::json_events::EventParser) is, and gives the same
/// events; an [`Event::Whole`] is also given for each structure-of-arrays
/// record.
pub struct BinaryParser {
    o: ReadOptions,
    msgpack: bool,
    /// An object whose first member's name this accepts is read whole, as one
    /// [`Event::Whole`] (see [`annotation_key`](crate::jdata::annotation_key)).
    pub whole: Option<fn(&[u8]) -> bool>,
    frames: Vec<Frame>,
    path: Vec<Value>,
    /// the name of the next value has been read
    keyed: bool,
    /// the marker of the top-level value, or 0 when it has its own
    root: u8,
    /// finds where a value ends: blocks are passed over
    skim: bool,
    /// the search for the end of the object at `at`, and how far it got
    search: Option<Box<BinaryParser>>,
    seen: usize,
}

impl BinaryParser {
    /// A parser at the start of a BJData input, or of a UBJSON one when the
    /// options say so. The options about columns and views do not apply.
    pub fn bjdata(mut o: ReadOptions) -> BinaryParser {
        o.soa_columns = false;
        o.zero_copy = false;
        BinaryParser {
            o,
            msgpack: false,
            whole: None,
            frames: Vec::new(),
            path: Vec::new(),
            keyed: false,
            root: 0,
            skim: false,
            search: None,
            seen: 0,
        }
    }

    /// A parser at the start of a MessagePack input.
    pub fn msgpack(o: ReadOptions) -> BinaryParser {
        BinaryParser {
            msgpack: true,
            ..BinaryParser::bjdata(o)
        }
    }

    /// The path of the value being read (where an error is).
    pub fn path(&self) -> &[Value] {
        &self.path
    }

    /// Whether the parser is between two top-level values.
    pub fn at_top(&self) -> bool {
        self.frames.is_empty()
    }

    /// The next event of the bytes `buf[at..]`; `at` moves past what has been
    /// read, and the caller may drop those bytes. `eof`: no more bytes follow.
    ///
    /// # Errors
    ///
    /// [`Error::Malformed`] with the offset in `buf` when the bytes are not a
    /// document; nothing more can be read after that.
    pub fn next(&mut self, buf: &[u8], at: &mut usize, eof: bool) -> Result<Step> {
        match self.event(buf, at) {
            Ok(e) => Ok(Step::Event(e)),
            Err(Stop::Bad(e)) => Err(e),
            Err(_) if !eof => Ok(Step::More),
            Err(Stop::End) => Ok(Step::End),
            Err(Stop::Short(e)) => Err(e),
        }
    }

    /// Read at `at` with the BJData reader, moving past what it reads.
    fn bj<T>(
        &self,
        buf: &[u8],
        at: &mut usize,
        f: impl FnOnce(&mut Reader) -> Result<T>,
    ) -> std::result::Result<T, Stop> {
        let mut r = Reader::new(&buf[*at..], 0, &self.o);
        r.depth = self.frames.len();
        match f(&mut r) {
            Ok(v) => {
                *at += r.at;
                Ok(v)
            }
            Err(e) => Err(stop(e, r.cut.get(), *at)),
        }
    }

    /// Read at `at` with the MessagePack reader, moving past what it reads.
    fn mp<T>(
        &self,
        buf: &[u8],
        at: &mut usize,
        f: impl FnOnce(&mut MpReader) -> Result<T>,
    ) -> std::result::Result<T, Stop> {
        let mut r = MpReader::new(&buf[*at..], &self.o, self.frames.len());
        match f(&mut r) {
            Ok(v) => {
                *at += r.at;
                Ok(v)
            }
            Err(e) => Err(stop(e, r.cut.get(), *at)),
        }
    }

    fn event(&mut self, buf: &[u8], at: &mut usize) -> std::result::Result<Event, Stop> {
        loop {
            let (object, begun, left, t) = match self.frames.last() {
                None => {
                    if !self.msgpack && self.root == 0 {
                        while buf.get(*at) == Some(&b'N') {
                            *at += 1;
                        }
                    }
                    if *at >= buf.len() {
                        return Err(Stop::End);
                    }
                    if let Some(e) = self.value(buf, at, self.root)? {
                        return Ok(e);
                    }
                    continue;
                }
                Some(Frame::Block(_)) => return self.block(buf, at),
                Some(&Frame::Items {
                    object,
                    begun,
                    left,
                    t,
                }) => (object, begun, left, t),
            };

            if !self.keyed {
                let ended = match left {
                    Some(n) => n == 0,
                    None => self.end_marker(buf, at, object)?,
                };
                if ended {
                    self.frames.pop();
                    if begun == 0 {
                        self.path.pop();
                        let v = if object {
                            Value::object()
                        } else {
                            Value::array()
                        };
                        return Ok(Event::Leaf(self.path.clone(), v));
                    }
                    let path = self.path.clone();
                    self.path.pop();
                    return Ok(Event::Close(path));
                }
                let k = if object {
                    self.key(buf, at, t)?
                } else {
                    index(begun)
                };
                self.set_key(k);
                self.keyed = true;
            }

            if !self.msgpack && t == 0 {
                self.bj(buf, at, |r| {
                    if object {
                        r.value_after_key()?;
                    } else {
                        r.skip_noop();
                    }
                    Ok(())
                })?;
            }

            if let Some(e) = self.value(buf, at, t)? {
                return Ok(e);
            }
        }
    }

    fn set_key(&mut self, k: Value) {
        if let Some(last) = self.path.last_mut() {
            *last = k;
        }
    }

    /// Whether the container of unknown length ends here; moves past its end.
    fn end_marker(
        &self,
        buf: &[u8],
        at: &mut usize,
        object: bool,
    ) -> std::result::Result<bool, Stop> {
        if self.msgpack {
            return self.mp(buf, at, |r| {
                if r.peek()? != 0xC1 {
                    return Ok(false);
                }
                let ended = r.end_marker(if object { 0x00 } else { 0xC2 })?;
                if ended {
                    r.at += 2;
                }
                Ok(ended)
            });
        }
        self.bj(buf, at, |r| {
            r.skip_noop();
            let ended = r.peek()? == if object { b'}' } else { b']' };
            if ended {
                r.at += 1;
            }
            Ok(ended)
        })
    }

    /// A member's name; `t` is the marker its value shares, or 0.
    fn key(&self, buf: &[u8], at: &mut usize, t: u8) -> std::result::Result<Value, Stop> {
        let k = if self.msgpack {
            self.mp(buf, at, |r| r.map_key())?
        } else {
            self.bj(buf, at, |r| r.member_key(t))?
        };
        Ok(Value::string_bytes(k.as_bytes()))
    }

    /// The value at `at`, of marker `t` if that is not 0; None when a container
    /// was opened.
    fn value(
        &mut self,
        buf: &[u8],
        at: &mut usize,
        t: u8,
    ) -> std::result::Result<Option<Event>, Stop> {
        if self.search.is_some() {
            return self.read_whole(buf, at, t).map(Some);
        }

        if self.frames.len() >= self.o.max_depth {
            let f = if self.msgpack { "msgpack" } else { "bjdata" };
            let e = Error::malformed(format!("{f}: the data are nested too deeply"), *at);
            return Err(Stop::Bad(e));
        }

        let mut p = *at;
        let opened = if self.msgpack {
            self.mp(buf, &mut p, open_msgpack)?
        } else {
            self.bj(buf, &mut p, |r| open_bjdata(r, t))?
        };

        if let Opened::Frame(Frame::Items {
            object: true,
            left,
            t: shared,
            ..
        }) = opened
        {
            if self.annotated(buf, p, left, shared)? {
                let mut s = if self.msgpack {
                    BinaryParser::msgpack(self.o.clone())
                } else {
                    BinaryParser::bjdata(self.o.clone())
                };
                s.skim = true;
                s.root = t;
                s.o.max_depth = self.o.max_depth - self.frames.len();
                self.search = Some(Box::new(s));
                self.seen = 0;
                return self.read_whole(buf, at, t).map(Some);
            }
        }

        *at = p;
        self.begin();
        let f = match opened {
            Opened::Leaf(v) => return Ok(Some(Event::Leaf(self.path.clone(), v))),
            Opened::Frame(f) => f,
        };

        match &f {
            Frame::Items { .. } => self.path.push(Value::Null),
            Frame::Block(b) => self.path.extend(b.idx.iter().map(|&i| index(i))),
        }
        self.frames.push(f);
        Ok(None)
    }

    /// A value has been read, or opened: its container is one further.
    fn begin(&mut self) {
        self.keyed = false;
        if let Some(Frame::Items { begun, left, .. }) = self.frames.last_mut() {
            *begun += 1;
            if let Some(n) = left {
                *n -= 1;
            }
        }
    }

    /// Whether the object whose members start at `p` is one to read whole.
    fn annotated(
        &self,
        buf: &[u8],
        mut p: usize,
        left: Option<u64>,
        t: u8,
    ) -> std::result::Result<bool, Stop> {
        let Some(accept) = self.whole else {
            return Ok(false);
        };
        let ended = match left {
            Some(n) => n == 0,
            None => self.end_marker(buf, &mut p, true)?,
        };
        if ended {
            return Ok(false);
        }
        match self.key(buf, &mut p, t) {
            Ok(k) => Ok(k.as_bytes().is_ok_and(accept)),
            Err(Stop::Bad(_)) => Ok(false), // found again when it is read
            Err(s) => Err(s),
        }
    }

    /// The object at `at`, once all of it is in the buffer.
    fn read_whole(
        &mut self,
        buf: &[u8],
        at: &mut usize,
        t: u8,
    ) -> std::result::Result<Event, Stop> {
        if let Some(s) = self.search.as_mut() {
            loop {
                match s.event(&buf[*at..], &mut self.seen) {
                    Ok(_) if s.at_top() => break,
                    Ok(_) => {}
                    Err(Stop::Bad(e)) => return Err(stop(e, false, *at)),
                    Err(Stop::Short(e)) => return Err(stop(e, true, *at)),
                    Err(Stop::End) => {
                        let e = Error::malformed("unexpected end of data", buf.len());
                        return Err(Stop::Short(e));
                    }
                }
            }
        }
        self.search = None;

        let v = if self.msgpack {
            self.mp(buf, at, |r| r.value())?
        } else {
            self.bj(buf, at, |r| if t == 0 { r.value() } else { r.value_of(t) })?
        };
        self.begin();
        Ok(Event::Whole(self.path.clone(), v))
    }

    /// The next event of the block being read.
    fn block(&mut self, buf: &[u8], at: &mut usize) -> std::result::Result<Event, Stop> {
        // taken out while it is read, and put back unless it has ended
        let Some(Frame::Block(mut b)) = self.frames.pop() else {
            return Err(Stop::End);
        };
        let r = self.block_event(&mut b, buf, at);
        if b.level > 0 {
            self.frames.push(Frame::Block(b));
        }
        r
    }

    fn block_event(
        &mut self,
        b: &mut Block,
        buf: &[u8],
        at: &mut usize,
    ) -> std::result::Result<Event, Stop> {
        if !b.ready {
            if b.hold || self.skim {
                let mut end = *at;
                self.bj(buf, &mut end, |r| match &mut b.item {
                    Item::Empty => Ok(()),
                    Item::Number { size, .. } => {
                        let n = b.dims.iter().product::<u64>().saturating_mul(*size as u64);
                        r.need(n)?;
                        r.at += n as usize;
                        Ok(())
                    }
                    Item::Record(s) => {
                        // the tables are read once all of them are here
                        r.soa_skip(s)?;
                        if !self.skim {
                            r.at = 0;
                            r.soa_body(s)?;
                        }
                        Ok(())
                    }
                })?;
                if self.skim {
                    *at = end;
                    self.path.truncate(self.path.len() - b.level);
                    b.level = 0;
                    return Ok(Event::Leaf(self.path.clone(), Value::Null));
                }
                b.end = end - *at;
            } else if let Item::Record(s) = &mut b.item {
                s.place(0);
            }
            b.ready = true;
        }

        if b.given {
            let l = b.level - 1;
            if b.idx[l] + 1 == b.dims[l] {
                let path = self.path.clone();
                self.path.pop();
                b.level = l;
                if l == 0 {
                    *at += b.end;
                }
                return Ok(Event::Close(path));
            }
            b.idx[l] += 1;
            self.set_key(index(b.idx[l]));
            for i in &mut b.idx[b.level..] {
                *i = 0;
                self.path.push(index(0));
            }
            b.level = b.dims.len();
            b.given = false;
        }

        // an item of a held block lies somewhere in it, any other is next
        let k = if b.hold { b.offset() } else { 0 };
        let mut p = *at;
        let e = match &b.item {
            Item::Empty => Event::Leaf(self.path.clone(), Value::array()),
            Item::Number { m, size } => {
                let v = self.bj(buf, &mut p, |r| {
                    r.big |= self.msgpack;
                    let q = k as usize * size;
                    r.need((q + size) as u64)?;
                    r.at = q + size;
                    Ok(r.number_at(*m, q))
                })?;
                Event::Leaf(self.path.clone(), v)
            }
            Item::Record(s) => {
                let v = self.bj(buf, &mut p, |r| {
                    if !b.hold {
                        r.need(s.rec as u64)?;
                        r.at = s.rec;
                    }
                    r.soa_record(s, k)
                })?;
                Event::Whole(self.path.clone(), v)
            }
        };
        if !b.hold {
            *at = p;
        }
        b.given = true;
        Ok(e)
    }
}

pub(crate) fn index(k: u64) -> Value {
    Value::number(DType::Double, k as f64)
}

/// A BJData or UBJSON value, up to the first member of a container.
fn open_bjdata(r: &mut Reader, t: u8) -> Result<Opened> {
    let m = if t == 0 { r.peek()? } else { t };
    if t == 0 {
        r.at += 1;
    }

    let object = m == b'{';
    let head = match m {
        b'[' => r.array_head()?,
        b'{' => r.object_head()?,
        _ => return Ok(Opened::Leaf(r.value_of(m)?)),
    };

    match head {
        Head::Items(left, t) => Ok(items(object, left, t)),
        // a row of characters is a string
        Head::Fixed(b'C', dims, order) if dims.len() == 1 => {
            Ok(Opened::Leaf(r.typed_array(b'C', dims, order)?))
        }
        Head::Fixed(m, dims, order) => {
            r.product(&dims)?;
            NdArray::check_rows(&dims, "bjdata").map_err(|_| {
                r.bad("an array without elements has too many empty rows for lists")
            })?;
            let hold = order == Order::ColMajor && dims.len() > 1;
            let size = fixed_size(m);
            Ok(block(Block::new(
                Item::Number { m, size },
                dims,
                order,
                hold,
            )))
        }
        Head::Soa => {
            let s = r.soa_head(object)?;
            if s.count == 0 {
                r.soa_skip(&s)?; // it may still have offset tables
            }
            let (dims, order) = (s.dims.clone(), s.order);
            let hold =
                s.columnar || !s.slots.is_empty() || (order == Order::ColMajor && dims.len() > 1);
            Ok(block(Block::new(
                Item::Record(Box::new(s)),
                dims,
                order,
                hold,
            )))
        }
    }
}

/// A MessagePack value, up to the first member of a container.
fn open_msgpack(r: &mut MpReader) -> Result<Opened> {
    let c = r.peek()?;
    let start = r.at;
    r.at += 1;

    match c {
        0x80..=0x8F => Ok(items(true, Some(u64::from(c & 0x0F)), 0)),
        0x90..=0x9F => Ok(items(false, Some(u64::from(c & 0x0F)), 0)),
        0xDC => Ok(items(false, Some(r.be(2)?), 0)),
        0xDD => Ok(items(false, Some(r.be(4)?), 0)),
        0xDE => Ok(items(true, Some(r.be(2)?), 0)),
        0xDF => Ok(items(true, Some(r.be(4)?), 0)),
        0xC4..=0xC6 => {
            let len = r.be(1 << (c - 0xC4))?;
            let item = Item::Number { m: b'B', size: 1 };
            Ok(block(Block::new(item, vec![len], Order::RowMajor, false)))
        }
        0xC1 => match r.peek()? {
            0xC3 => {
                r.at += 1;
                Ok(items(false, None, 0))
            }
            0x01 => {
                r.at += 1;
                Ok(items(true, None, 0))
            }
            t @ 0xCA..=0xD3 => {
                r.at += 1;
                let dt = TYPED[usize::from(t - 0xCA)];
                let values = r.at;
                let (dims, _) = r.typed_dims(dt)?;
                NdArray::check_rows(&dims, "msgpack")?;
                if dims.is_empty() {
                    r.at = values;
                    return Ok(Opened::Leaf(r.typed_array(dt)?)); // one number
                }
                let item = Item::Number {
                    m: dt.marker() as u8,
                    size: dt.size(),
                };
                Ok(block(Block::new(item, dims, Order::RowMajor, false)))
            }
            _ => {
                r.at = start;
                Ok(Opened::Leaf(r.value_inner()?)) // an error
            }
        },
        _ => {
            r.at = start;
            Ok(Opened::Leaf(r.value_inner()?))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::{self, JsonWriteOptions};
    use crate::{bjdata, jdata, msgpack};

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Fmt {
        Bj,
        Ub,
        Mp,
    }

    fn options(f: Fmt) -> ReadOptions {
        ReadOptions {
            ubjson: f == Fmt::Ub,
            ..ReadOptions::new()
        }
    }

    fn text(v: &Value) -> String {
        json::dump(v, &JsonWriteOptions::default()).unwrap_or_else(|e| e.to_string())
    }

    fn line(path: &[Value], v: Option<&Value>) -> String {
        let p: Vec<String> = path.iter().map(text).collect();
        format!("{} {}", p.join("/"), v.map_or("end".into(), text))
    }

    /// The events of a value: what the parser has to give.
    fn walk(path: &mut Vec<Value>, v: &Value, out: &mut Vec<String>) {
        let kids: Vec<(Value, Value)> = match v {
            Value::Array(r) => (0..).map(index).zip(r.items.iter().cloned()).collect(),
            Value::Object(m) => m
                .as_slice()
                .iter()
                .map(|(k, v)| (Value::string_bytes(k.as_bytes()), v.clone()))
                .collect(),
            Value::Nd(a) => {
                let a = a.to_order(Order::RowMajor);
                let n = a.dims[0] as usize;
                let row = a.bytes().len().checked_div(n).unwrap_or(0);
                let o = ReadOptions::new();
                let item = |i: usize| {
                    let b = &a.bytes()[i * row..(i + 1) * row];
                    if a.dims.len() == 1 {
                        Reader::new(b, 0, &o).number_at(a.dtype.marker() as u8, 0)
                    } else {
                        let d = a.dims[1..].to_vec();
                        Value::nd(
                            crate::value::NdArray::from_bytes(
                                a.dtype,
                                d,
                                Order::RowMajor,
                                false,
                                b.to_vec(),
                            )
                            .unwrap(),
                        )
                    }
                };
                (0..n).map(|i| (index(i as u64), item(i))).collect()
            }
            _ => return out.push(line(path, Some(v))),
        };
        if kids.is_empty() {
            let v = if v.is_object() {
                Value::object()
            } else {
                Value::array()
            };
            return out.push(line(path, Some(&v)));
        }
        let n = kids.len();
        for (i, (k, v)) in kids.into_iter().enumerate() {
            path.push(k);
            walk(path, &v, out);
            if i + 1 == n {
                out.push(line(path, None));
            }
            path.pop();
        }
    }

    const MOST: usize = 20_000;

    /// The events of `b` fed `n` bytes at a time, what has been read being
    /// dropped; the error it ends in; and the most bytes held at once.
    fn events(b: &[u8], f: Fmt, n: usize, whole: bool) -> (Vec<String>, Option<String>, usize) {
        let mut p = if f == Fmt::Mp {
            BinaryParser::msgpack(options(f))
        } else {
            BinaryParser::bjdata(options(f))
        };
        p.whole = whole.then_some(jdata::annotation_key);
        let (mut buf, mut fed, mut at) = (Vec::new(), 0, 0);
        let (mut out, mut held, mut dropped) = (Vec::new(), 0, 0);
        while out.len() < MOST {
            match p.next(&buf, &mut at, fed == b.len()) {
                Ok(Step::Event(Event::Leaf(p, v))) => out.push(line(&p, Some(&v))),
                Ok(Step::Event(Event::Close(p))) => out.push(line(&p, None)),
                Ok(Step::Event(Event::Whole(mut p, v))) => walk(&mut p, &v, &mut out),
                Ok(Step::End) => return (out, None, held),
                Ok(Step::More) => {
                    assert!(fed < b.len(), "asks for more at the end");
                    buf.drain(..at);
                    dropped += at;
                    at = 0;
                    let m = (fed + n).min(b.len());
                    buf.extend_from_slice(&b[fed..m]);
                    fed = m;
                    held = held.max(buf.len());
                }
                Err(e) => return (out, Some(stop_text(e, dropped)), held),
            }
        }
        out.truncate(MOST);
        (out, None, held)
    }

    fn stop_text(e: Error, at: usize) -> String {
        match stop(e, false, at) {
            Stop::Bad(e) => e.to_string(),
            _ => unreachable!(),
        }
    }

    /// An error when an array in `v` is one of too many empty rows, which the
    /// reader of whole documents takes and the parser does not.
    fn rows(v: &Value) -> Result<()> {
        match v {
            Value::Array(r) => r.items.iter().try_for_each(rows),
            Value::Object(m) => m.iter().try_for_each(|(_, v)| rows(v)),
            Value::Nd(a) => NdArray::check_rows(&a.dims, "read"),
            _ => Ok(()),
        }
    }

    /// What the reader of whole documents makes of `b`, as events.
    fn read(b: &[u8], f: Fmt) -> Result<Vec<String>> {
        let (mut at, mut out, o) = (0, Vec::new(), options(f));
        while at < b.len() && (f == Fmt::Mp || b[at..].iter().any(|&c| c != b'N')) {
            let (v, n) = if f == Fmt::Mp {
                msgpack::parse_at(&b[at..], &o)?
            } else {
                bjdata::parse_at(&b[at..], &o)?
            };
            at += n;
            rows(&v)?;
            walk(&mut Vec::new(), &v, &mut out);
        }
        Ok(out)
    }

    fn check(b: &[u8], f: Fmt) -> usize {
        let want = read(b, f).unwrap();
        for whole in [false, true] {
            for n in [1, 2, 3, 7, 1 << 20] {
                let (got, err, _) = events(b, f, n, whole);
                assert_eq!(err, None, "{f:?} {b:?} by {n}");
                assert_eq!(got, want, "{f:?} {b:?} by {n}");
            }
        }
        want.len()
    }

    const BJ: [&[u8]; 27] = [
        b"",
        b"NNi\x05NZTNN",
        b"[]",
        b"{}",
        b"[[]{}[N]NN[[i\x01]]]",
        b"{U\x01aU\x01NU\x01b[]U\x01c{U\x00Z}N}",
        b"[#U\x03NTFSU\x02hi",
        b"{#U\x02U\x01aTU\x01b[#U\x00",
        b"{$U#U\x02U\x01a\x01U\x01b\x02",
        b"[[$I#U\x02\x01\x00\xff\xffHU\x0212CxEU\x01U\x02ab]".as_slice(),
        b"[$C#U\x03abc",
        b"[$B#U\x02\x01\x02",
        b"[$U#U\x00",
        b"[$U#[U\x02U\x03]\x01\x02\x03\x04\x05\x06",
        b"[$U#[[U\x02U\x03]]\x01\x02\x03\x04\x05\x06",
        b"[$C#[$U#U\x02\x02\x02abcd",
        b"[$U#[U\x02U\x00U\x03]",
        b"[$U#[]\x09",
        b"[[$h#U\x01\x00\x3c[$d#U\x01\x00\x00\x80\x3f[$M#U\x01\x01\x00\x00\x00\x00\x00\x00\x80]",
        b"[[${U\x01aUU\x01bT}#U\x02\x01T\x02FU\x07]",
        b"{U\x01s{${U\x01aUU\x01bI}#U\x02\x01\x02\x03\x00\x04\x00}",
        b"[${U\x01aU}#[U\x02U\x02]\x01\x02\x03\x04",
        b"[${U\x01aU}#[[U\x02U\x03]]\x01\x02\x03\x04\x05\x06",
        b"[[${U\x01aU}#[U\x02U\x00]Z]",
        b"[[${U\x01k[$S#U\x02U\x01xU\x02yyU\x01n[UU]}#U\x02\x01\x05\x06\x00\x07\x08Z]",
        b"[[${U\x01t[$U]U\x01aU}#U\x02\x00\x05\x01\x06\x00\x01\x03xyyT]",
        b"[[${U\x01t[$U]}#U\x00\x00T]",
    ];

    const UB: [&[u8]; 6] = [
        b"[$I#U\x02\x01\x00\xff\xff",
        b"[$T#U\x03",
        b"[[$[#U\x02]U\x01]Z]",
        b"[$S#U\x02U\x01aU\x02bb",
        b"{$Z#U\x02U\x01aU\x01b",
        b"{$[#U\x01U\x01a#U\x01[$D#U\x01\x3f\xf0\x00\x00\x00\x00\x00\x00",
    ];

    const MP: [&[u8]; 9] = [
        b"",
        b"\x01\xff\xc0\xa2hi",
        b"\x93\x01\x90\x80",
        b"\x82\xa1a\x92\xc2\xc3\x05\xcb\x3f\xf0\x00\x00\x00\x00\x00\x00",
        b"\xdc\x00\x02\x01\x02\xdd\x00\x00\x00\x01\xc0\xde\x00\x01\xa1k\xdf\x00\x00\x00\x00",
        b"\x94\xc4\x02\x01\x02\xc5\x00\x01\x09\xc4\x00\xd4\x05\x07",
        b"\xc1\xc3\x01\xc1\xc3\xc1\xc2\xc1\x01\xa1a\x02\xc1\x00\xc1\x01\xc1\x00\xc1\xc2",
        b"\x92\xc1\xcd\x02\x00\x00\x00\x02\x00\x00\x00\x02\x00\x01\x00\x02\x00\x03\x00\x04\x01",
        b"\x92\xc1\xca\x00\x3f\x80\x00\x00\xc1\xcc\x02\x00\x00\x00\x02\x00\x00\x00\x00",
    ];

    fn seeds() -> Vec<(Vec<u8>, Fmt)> {
        let mut v: Vec<(Vec<u8>, Fmt)> = Vec::new();
        v.extend(BJ.iter().map(|b| (b.to_vec(), Fmt::Bj)));
        v.extend(UB.iter().map(|b| (b.to_vec(), Fmt::Ub)));
        v.extend(MP.iter().map(|b| (b.to_vec(), Fmt::Mp)));
        v
    }

    #[test]
    fn the_events_are_those_of_the_document() {
        let n: Vec<usize> = seeds().iter().map(|(b, f)| check(b, *f)).collect();
        assert_eq!(n.iter().filter(|&&n| n == 0).count(), 2, "{n:?}");
        assert_eq!(
            events(BJ[14], Fmt::Bj, 2, false).0,
            ["0/0 1", "0/1 3", "0/2 5", "0/2 end", "1/0 2", "1/1 4", "1/2 6", "1/2 end", "1 end"]
        );
        // written by others
        let mut files = 0;
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/reference/");
        for (sub, ext, f) in [
            ("bjdata", "bjd", Fmt::Bj),
            ("python-msgpack", "msgpack", Fmt::Mp),
        ] {
            for e in std::fs::read_dir(format!("{dir}{sub}")).unwrap() {
                let p = e.unwrap().path();
                if p.extension().is_some_and(|x| x == ext) {
                    let b = std::fs::read(&p).unwrap();
                    let want = read(&b, f).unwrap();
                    assert_eq!(events(&b, f, 5, false).0, want, "{p:?}");
                    files += 1;
                }
            }
        }
        assert!(files > 10, "{files}");
    }

    #[test]
    fn damaged_documents() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n.max(1) as u64) as usize
        };
        let seeds = seeds();
        let (mut good, mut bad) = (0, 0);
        for _ in 0..30_000 {
            let (mut b, f) = seeds[below(seeds.len())].clone();
            for _ in 0..1 + below(2) {
                let i = below(b.len());
                match below(4) {
                    0 => b.truncate(i),
                    1 if !b.is_empty() => {
                        b[i] = b"[]{}$#NUZTC\x00\x01\x02\x03\xc1\xc3\x92\x81"[below(19)]
                    }
                    2 if !b.is_empty() => b[i] ^= 1 << below(8),
                    _ => {
                        let (s, _) = &seeds[below(seeds.len())];
                        b.splice(i..i, s.iter().copied());
                    }
                }
            }
            let (got, err, _) = events(&b, f, 1 + below(9), false);
            let (all, e, _) = events(&b, f, usize::MAX >> 1, false);
            assert_eq!((&got, err.is_some()), (&all, e.is_some()), "{f:?} {b:?}");
            events(&b, f, 3, true);
            if got.len() >= MOST {
                continue;
            }
            match read(&b, f) {
                Ok(want) => {
                    assert_eq!((got, err), (want, None), "{f:?} {b:?}");
                    good += 1;
                }
                Err(e) => {
                    assert!(err.is_some(), "{f:?} {b:?}: {e}");
                    bad += 1;
                }
            }
        }
        assert!(good > 1000 && bad > 1000, "{good} {bad}");
    }

    #[test]
    fn little_is_held() {
        let n = 200_000u32;
        let long = |head: &[u8], body: usize, tail: &[u8]| {
            let mut b = head.to_vec();
            b.extend_from_slice(&n.to_le_bytes());
            b.extend((0..body).map(|i| i as u8));
            b.extend_from_slice(tail);
            b
        };
        let n = n as usize;
        for (b, held) in [
            (long(b"[[$I#l", 2 * n, b"]"), 64),
            (long(b"[[${U\x01aUU\x01bI}#l", 3 * n, b"]"), 64),
            // columns are not in the order of the records
            (long(b"[{${U\x01aUU\x01bI}#l", 3 * n, b"]"), 3 * n + 64),
        ] {
            let (e, err, most) = events(&b, Fmt::Bj, 16, false);
            assert_eq!((e.len(), err), (MOST, None));
            assert!(most <= held, "{most} > {held}");
        }
        // binary data of an annotated array are passed over, not walked
        let b = long(
            b"{U\x0b_ArrayType_SU\x05uint8U\x0e_ArrayZipData_[$U#l",
            n,
            b"}",
        );
        let mut p = BinaryParser::bjdata(ReadOptions::new());
        p.whole = Some(jdata::annotation_key);
        let mut at = 0;
        assert_eq!(p.next(&b[..n], &mut at, false).unwrap(), Step::More);
        assert_eq!(at, 0);
        let Step::Event(Event::Whole(path, v)) = p.next(&b, &mut at, true).unwrap() else {
            panic!()
        };
        assert_eq!((path.len(), v.size(), at), (0, 2, b.len()));
        assert_eq!(p.next(&b, &mut at, true).unwrap(), Step::End);
    }

    #[test]
    fn annotated_objects_are_read_whole() {
        let node = b"{U\x0b_ArrayType_SU\x05uint8U\x0b_ArrayData_[$U#U\x02}}}";
        for (b, f) in [
            ([&b"[{U\x01xZ}"[..], node, b"{}]"].concat(), Fmt::Bj),
            (
                b"\x93\x81\xa1x\xc0\x82\xab_ArrayType_\xa5uint8\xab_ArrayData_\xc4\x02}}\x80"
                    .to_vec(),
                Fmt::Mp,
            ),
            // the marker of the objects is in the array's head
            (
                [&b"[$[#U\x01$[#U\x00"[..], b"[$S#U\x01U\x01a"].concat(),
                Fmt::Ub,
            ),
            (b"[${#U\x01#U\x01U\x0b_ArrayType_SU\x01a".to_vec(), Fmt::Ub),
        ] {
            check(&b, f);
            let mut p = if f == Fmt::Mp {
                BinaryParser::msgpack(options(f))
            } else {
                BinaryParser::bjdata(options(f))
            };
            p.whole = Some(jdata::annotation_key);
            let (mut at, mut whole) = (0, 0);
            loop {
                match p.next(&b, &mut at, true).unwrap() {
                    Step::Event(Event::Whole(..)) => whole += 1,
                    Step::Event(_) => {}
                    _ => break,
                }
            }
            assert_eq!(whole, usize::from(!b.starts_with(b"[$[")), "{b:?}");
        }
    }

    #[test]
    fn errors_say_where() {
        let (e, err, _) = events(b"[U\x01U\x02?]", Fmt::Bj, 1, false);
        assert_eq!(e, ["0 1", "1 2"]);
        assert!(err.unwrap().contains("an unknown marker 0x3F"));
        let mut p = BinaryParser::bjdata(ReadOptions::new());
        let b = b"[Z?]";
        let mut at = 0;
        assert!(p.at_top());
        assert!(matches!(p.next(b, &mut at, true), Ok(Step::Event(_))));
        assert_eq!(p.next(b, &mut at, true).unwrap_err().pos(), Some(2));
        assert_eq!(p.path(), [index(1)]);
        assert!(!p.at_top());
        for (b, f) in [(b'[', Fmt::Bj), (0x91, Fmt::Mp)] {
            let err = events(&vec![b; 3000], f, 100, false).1.unwrap();
            assert!(err.contains("nested too deeply"), "{err}");
        }
    }

    #[test]
    fn a_billion_empty_rows_are_an_error() {
        for (b, f) in [
            (&b"[$U#[l\x00\xCA\x9A\x3BU\x00]"[..], Fmt::Bj),
            (b"\xc1\xCC\x02\x3B\x9A\xCA\x00\x00\x00\x00\x00", Fmt::Mp),
        ] {
            let (e, err, _) = events(b, f, 100, false);
            assert!(e.is_empty(), "{e:?}");
            assert!(err.unwrap().contains("too many empty rows"));
        }
    }
}
