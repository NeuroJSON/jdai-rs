// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! YAML text read as events, without building the document: what
//! [`json_events`](crate::json_events) does for JSON text.
//!
//! Block mappings and sequences are given entry by entry. A scalar or a flow
//! collection (`[...]`, `{...}`) is read whole, and so are a node with an
//! anchor, which is kept for its aliases until the document ends, and a mapping
//! that starts with a merge key (`<<`). A node ends where the next line says
//! so: its events come once that line is there.
//!
//! Each document of the text is a value of its own, where
//! [`yaml::parse`](crate::yaml::parse) makes a list of several. The members of
//! a mapping are given as they are read: one with a repeated name is given each
//! time, and so is one that replaces a member merged before it.
//!
//! ```
//! use jdai::json::JsonReadOptions;
//! use jdai::json_events::{Event, Step};
//! use jdai::yaml_events::YamlParser;
//!
//! let mut p = YamlParser::new(JsonReadOptions::default());
//! let (text, mut at) = (b"a:\n  - 1\n  - 2\n", 0);
//! let mut leaves = 0;
//! loop {
//!     match p.next(text, &mut at, true)? {
//!         Step::Event(Event::Leaf(_path, _value)) => leaves += 1,
//!         Step::Event(_) => {}
//!         Step::More | Step::End => break,
//!     }
//! }
//! assert_eq!(leaves, 2);
//! # Ok::<(), jdai::Error>(())
//! ```

use crate::binary_events::index;
use crate::error::{Error, Result};
use crate::json::JsonReadOptions;
use crate::json_events::{Event, Step};
use crate::value::Value;
use crate::yaml::{node_count, within, Entry, Line, Parser, MAX_EXPANSION};
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};

/// Why there is no event.
enum Stop {
    End,
    More,
    Bad(Error),
}

impl From<Error> for Stop {
    fn from(e: Error) -> Stop {
        Stop::Bad(e)
    }
}

type Got<T> = std::result::Result<T, Stop>;

#[derive(Clone, Copy, PartialEq)]
enum State {
    /// before a document: directives may come first
    Start,
    /// at a document's first line
    Document,
    /// at the root of a document
    Root,
    /// after the root: the document's end
    Ended,
    /// at a node deeper than this
    Node(i64),
    /// at the value, on the lines after its key, of a mapping indented by this
    Below(i64),
    /// at the next item or entry of the innermost container
    Next,
}

enum Frame {
    /// a sequence: its indentation, the items so far
    List(i64, u64),
    /// a mapping: its indentation, and hashes of the names so far, which a
    /// merge key does not replace; None when there are too many
    Map(i64, Option<HashSet<u64>>),
}

/// The most names kept for a merge key.
const MOST_NAMES: usize = 1 << 16;

/// A node longer than this that was not all there is not tried again until
/// there is twice as much of it.
const LONG: usize = 1 << 16;

/// What a node is.
enum Kind {
    List,
    Map,
    /// a tag alone on its line, which changes nothing: the node follows
    Tag,
    /// one to read whole
    Whole,
}

/// A resumable reader of YAML text; see the [module](self). It is used as an
/// [`EventParser`](crate::json_events::EventParser) is, and gives the same
/// events; an [`Event::Whole`] is given for each collection that is read whole.
pub struct YamlParser {
    o: JsonReadOptions,
    /// A mapping whose first member's name this accepts is read whole, as one
    /// [`Event::Whole`] (see [`annotation_key`](crate::jdata::annotation_key)).
    pub whole: Option<fn(&[u8]) -> bool>,
    state: State,
    frames: Vec<Frame>,
    path: Vec<Value>,
    queue: VecDeque<Event>,

    /// the lines in the buffer, those before `i` having been read
    lines: Vec<Line>,
    i: usize,
    /// how many lines came before them
    before: usize,
    /// where in the buffer the first line not in `lines` starts, and how far
    /// its end has been looked for
    rest: usize,
    seen: usize,
    /// where `at` was left, and the bytes dropped before the buffer
    at: usize,
    dropped: usize,
    begun: bool,
    eof: bool,

    /// the lines that are known to be the document's, and whether they are all
    end: usize,
    closed: bool,
    /// the document starts with `---`
    marked: bool,
    documents: u64,
    anchors: BTreeMap<String, Value>,
    /// the nodes the aliases have given
    nodes: u64,
    /// how much of the node at `i` there was when it was last tried
    tried: usize,
}

fn hash(name: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    name.hash(&mut h);
    h.finish()
}

impl YamlParser {
    /// A parser at the start of an input.
    pub fn new(o: JsonReadOptions) -> YamlParser {
        YamlParser {
            o,
            whole: None,
            state: State::Start,
            frames: Vec::new(),
            path: Vec::new(),
            queue: VecDeque::new(),
            lines: Vec::new(),
            i: 0,
            before: 0,
            rest: 0,
            seen: 0,
            at: 0,
            dropped: 0,
            begun: false,
            eof: false,
            end: 0,
            closed: false,
            marked: false,
            documents: 0,
            anchors: BTreeMap::new(),
            nodes: 0,
            tried: 0,
        }
    }

    /// The path of the value being read (where an error is).
    pub fn path(&self) -> &[Value] {
        &self.path
    }

    /// Whether the parser is between two documents.
    pub fn at_top(&self) -> bool {
        self.queue.is_empty() && matches!(self.state, State::Start | State::Document | State::Ended)
    }

    /// The next event of the text `buf[at..]`; `at` moves past what has been
    /// read, and the caller may drop those bytes. `eof`: no more bytes follow.
    /// An input without a document is one null, as for
    /// [`yaml::parse`](crate::yaml::parse).
    ///
    /// # Errors
    ///
    /// [`Error::Malformed`] with the offset in `buf` when the text is not YAML;
    /// nothing more can be read after that.
    pub fn next(&mut self, buf: &[u8], at: &mut usize, eof: bool) -> Result<Step> {
        self.eof = eof;
        let r = self.lines_of(buf, *at).and_then(|()| self.event(buf));
        if self.begun {
            *at = self.lines.get(self.i).map_or(self.rest, |l| l.start);
            self.at = *at;
        }
        match r {
            Ok(e) => Ok(Step::Event(e)),
            Err(Stop::More) => Ok(Step::More),
            Err(Stop::End) => Ok(Step::End),
            Err(Stop::Bad(e)) => Err(e),
        }
    }

    /// Find the lines of the buffer, of which what was read may be gone.
    fn lines_of(&mut self, buf: &[u8], at: usize) -> Got<()> {
        if !self.begun {
            let bom = b"\xEF\xBB\xBF";
            if !self.eof && buf.len() - at < bom.len() {
                return Err(Stop::More);
            }
            self.begun = true;
            self.rest = at + if buf[at..].starts_with(bom) { 3 } else { 0 };
            self.seen = self.rest;
            self.at = at;
        }

        let gone = self.at - at;
        if gone > 0 {
            let n = self.lines.partition_point(|l| l.start < gone);
            self.lines.drain(..n);
            self.before += n;
            self.i -= n;
            self.end -= n.min(self.end);
            for l in &mut self.lines {
                l.start -= gone;
                l.b -= gone;
                l.e -= gone;
                l.ce -= gone;
            }
            self.rest -= gone;
            self.seen -= gone;
            self.dropped += gone;
        }

        while self.seen < buf.len() || (self.eof && self.rest < buf.len()) {
            let nl = buf[self.seen..].iter().position(|&c| c == b'\n');
            let (end, next) = match nl {
                Some(k) => (self.seen + k, self.seen + k + 1),
                None if self.eof => (buf.len(), buf.len()),
                None => {
                    self.seen = buf.len();
                    break;
                }
            };
            let l = Parser::new(buf, &self.o).line(self.rest, end);
            self.lines.push(l);
            self.rest = next;
            self.seen = next;
        }
        self.find_end(buf);
        Ok(())
    }

    /// Look for the end of the document in the lines not yet known to be its.
    fn find_end(&mut self, buf: &[u8]) {
        if self.closed || matches!(self.state, State::Start | State::Document) {
            return;
        }
        let end = self.end;
        (self.end, self.closed) = self.with(buf, |p| {
            let n = p.lines.len();
            let marker = |&k: &usize| p.is_marker(k, b"---") || p.is_marker(k, b"...");
            let k = (end..n).find(marker);
            (k.unwrap_or(n), k.is_some())
        });
        self.closed |= self.eof;
    }

    /// Use the reader of whole documents on the lines at hand.
    fn with<T>(&mut self, buf: &[u8], f: impl FnOnce(&mut Parser) -> T) -> T {
        let mut p = Parser::new(buf, &self.o);
        p.lines = std::mem::take(&mut self.lines);
        p.anchors = std::mem::take(&mut self.anchors);
        p.i = self.i;
        p.end = self.end;
        p.before = self.before;
        let v = f(&mut p);
        self.lines = p.lines;
        self.anchors = p.anchors;
        self.i = p.i;
        v
    }

    /// Read a node with `f`, if all of it is there: it is when a line of the
    /// document is left after it. Otherwise nothing has been read.
    fn node<T>(&mut self, buf: &[u8], f: impl FnOnce(&mut Parser) -> Result<T>) -> Got<T> {
        let i = self.i;
        let have = self.rest - self.lines[i].start;
        if !self.closed && self.tried > LONG && have < 2 * self.tried {
            return Err(Stop::More);
        }

        let (closed, rest) = (self.closed, self.rest);
        let r = self.with(buf, |p| {
            let first = p.lines[i].clone();
            p.undo = Some(Vec::new());
            let r = f(p);
            let read = p.i;
            p.skip_blank_lines();
            if closed || p.i < p.end {
                return Some(r);
            }

            restore_anchors(p);
            for k in i + 1..(read + 1).min(p.lines.len()) {
                // reading moves the start of a line's content
                let next = p.lines.get(k + 1).map_or(rest, |l| l.start);
                p.lines[k] = p.line(p.lines[k].start, next - 1);
            }
            p.lines[i] = first;
            p.i = i;
            None
        });
        match r {
            Some(r) => {
                self.tried = 0;
                Ok(r?)
            }
            None => {
                self.tried = have;
                Err(Stop::More)
            }
        }
    }

    /// Whether the document has another line that is not blank, moving to it.
    fn here(&mut self) -> Got<bool> {
        while self.i < self.end && self.lines[self.i].blank {
            self.i += 1;
        }
        if self.i < self.end {
            return Ok(true);
        }
        if self.closed {
            Ok(false)
        } else {
            Err(Stop::More)
        }
    }

    fn event(&mut self, buf: &[u8]) -> Got<Event> {
        loop {
            if let Some(e) = self.queue.pop_front() {
                return Ok(e);
            }
            let e = match self.state {
                State::Start => {
                    while let Some(l) = self.lines.get(self.i) {
                        if !l.blank && buf[l.b] != b'%' {
                            break;
                        }
                        self.i += 1;
                    }
                    if self.i == self.lines.len() && !self.eof {
                        return Err(Stop::More);
                    }
                    self.state = State::Document;
                    None
                }
                State::Document => self.document(buf)?,
                State::Root => {
                    if self.here()? {
                        self.documents += 1;
                        self.state = State::Node(-1);
                        None
                    } else {
                        self.state = State::Ended;
                        self.documents += u64::from(self.marked);
                        // an empty document
                        self.marked.then(|| Event::Leaf(Vec::new(), Value::Null))
                    }
                }
                State::Ended => {
                    if self.here()? {
                        let i = self.i;
                        let e = self.with(buf, |p| p.bad(i, "unexpected content (indentation?)"));
                        return Err(Stop::Bad(e));
                    }
                    let dots = |p: &mut Parser| p.i < p.lines.len() && p.is_marker(p.i, b"...");
                    self.state = if self.with(buf, dots) {
                        self.i += 1;
                        State::Start
                    } else {
                        State::Document
                    };
                    None
                }
                State::Node(parent) => self.open(buf, parent)?,
                State::Below(ind) => self.below(buf, ind)?,
                State::Next => self.advance(buf)?,
            };
            if let Some(e) = e {
                return Ok(e);
            }
        }
    }

    /// The start of a document, or the end of the input.
    fn document(&mut self, buf: &[u8]) -> Got<Option<Event>> {
        if self.i == self.lines.len() {
            if !self.eof {
                return Err(Stop::More);
            }
            if self.documents == 0 {
                self.documents = 1;
                return Ok(Some(Event::Leaf(Vec::new(), Value::Null)));
            }
            return Err(Stop::End);
        }

        self.anchors.clear();
        self.nodes = 0;
        self.closed = false;
        self.end = self.i;
        self.state = State::Root;
        self.marked = self.with(buf, |p| p.is_marker(p.i, b"---"));
        if self.marked {
            self.end += 1;
            let l = &mut self.lines[self.i];
            let text = &buf[l.b + 3..l.ce.max(l.b + 3)];
            match text.iter().position(|c| !matches!(c, b' ' | b'\t')) {
                Some(k) => {
                    l.b += 3 + k; // "--- value", read as if at column 0
                    l.indent = 0;
                }
                None => self.i += 1,
            }
        }
        self.find_end(buf);
        Ok(None)
    }

    /// A node has been read.
    fn give(&mut self, buf: &[u8], v: Value) -> Got<Event> {
        self.state = State::Next;
        event_of(self, buf, self.path.clone(), v)
    }

    fn push(&mut self, f: Frame) {
        self.frames.push(f);
        self.path.push(Value::Null);
        self.state = State::Next;
    }

    fn set_key(&mut self, k: Value) {
        if let Some(last) = self.path.last_mut() {
            *last = k;
        }
    }

    /// The node at the current line, if it is deeper than `parent`.
    fn open(&mut self, buf: &[u8], parent: i64) -> Got<Option<Event>> {
        let depth = self.frames.len();
        if !self.here()? || self.lines[self.i].indent <= parent {
            return self.give(buf, Value::Null).map(Some);
        }
        let i = self.i;
        if depth > self.o.max_depth {
            return Err(Stop::Bad(self.with(buf, |p| p.bad(i, "nested too deeply"))));
        }

        let ind = self.lines[i].indent;
        let whole = self.whole;
        match self.with(buf, |p| kind_of(p, whole)) {
            Kind::List => self.push(Frame::List(ind, 0)),
            Kind::Map => self.push(Frame::Map(ind, Some(HashSet::new()))),
            Kind::Tag => self.i += 1,
            Kind::Whole => {
                let v = self.node(buf, |p| p.block(parent, depth))?;
                return self.give(buf, v).map(Some);
            }
        }
        Ok(None)
    }

    /// The value of a mapping's entry, on the lines after its key.
    fn below(&mut self, buf: &[u8], ind: i64) -> Got<Option<Event>> {
        if self.here()? {
            let i = self.i;
            let l = &self.lines[i];
            if l.indent > ind {
                // properties alone may belong to a list as deep as the key
                let alone = self.with(buf, |p| {
                    let (mut a, ce) = (p.lines[i].b, p.lines[i].ce);
                    p.props(&mut a, ce);
                    a >= ce && a != p.lines[i].b
                });
                if alone {
                    let depth = self.frames.len();
                    let v = self.node(buf, |p| p.value_here(ind, depth))?;
                    return self.give(buf, v).map(Some);
                }
            } else if l.indent == ind && self.with(buf, |p| p.seq_entry(&p.lines[i])) {
                self.push(Frame::List(ind, 0));
                return Ok(None);
            }
        }
        self.state = State::Node(ind);
        Ok(None)
    }

    /// The next item or entry of the innermost container, or its end.
    fn advance(&mut self, buf: &[u8]) -> Got<Option<Event>> {
        if self.frames.is_empty() {
            self.state = State::Ended;
            return Ok(None);
        }
        self.here()?;

        match *self.frames.last_mut().expect("not empty") {
            Frame::List(ind, ref mut n) => {
                let k = *n;
                *n += 1;
                if self.with(buf, |p| p.at_item(ind))? {
                    self.set_key(index(k));
                    self.with(buf, |p| p.past_indicator());
                    self.state = State::Node(ind);
                    return Ok(None);
                }
            }
            Frame::Map(ind, _) => {
                if self.with(buf, |p| p.at_entry(ind))? {
                    return self.entry(buf, ind);
                }
            }
        }

        let path = self.path.clone();
        self.frames.pop();
        self.path.pop();
        Ok(Some(Event::Close(path)))
    }

    /// The entry at the current line of a mapping.
    fn entry(&mut self, buf: &[u8], ind: i64) -> Got<Option<Event>> {
        let depth = self.frames.len();
        let e = self.node(buf, |p| {
            Ok(match p.entry(ind, depth)? {
                Entry::Below(k) if k == "<<" => Entry::Value(k, p.value_below(ind, depth)?),
                Entry::Node(k) if k == "<<" => Entry::Value(k, p.block(ind, depth + 1)?),
                e => e,
            })
        })?;

        let (k, state, v) = match e {
            Entry::Value(k, v) if k == "<<" => return self.merge(buf, v),
            Entry::Value(k, v) => (k, State::Next, Some(v)),
            Entry::Below(k) => {
                self.i += 1;
                (k, State::Below(ind), None)
            }
            Entry::Node(k) => (k, State::Node(ind), None),
        };
        self.name(k.as_bytes());
        self.set_key(Value::string(k));
        self.state = state;
        v.map(|v| self.give(buf, v)).transpose()
    }

    /// Note a member's name; false when the mapping has it, None when there have
    /// been too many to know.
    fn name(&mut self, k: &[u8]) -> Option<bool> {
        let Some(Frame::Map(_, names)) = self.frames.last_mut() else {
            return None;
        };
        let new = names.as_mut()?.insert(hash(k));
        if names.as_ref()?.len() > MOST_NAMES {
            *names = None;
        }
        Some(new)
    }

    /// The members that `<<: v` adds to a mapping.
    fn merge(&mut self, buf: &[u8], v: Value) -> Got<Option<Event>> {
        for (k, v) in self.with(buf, |p| p.merged(&[v]))? {
            match self.name(k.as_bytes()) {
                Some(true) => {}
                Some(false) => continue,
                None => {
                    let i = self.i.saturating_sub(1);
                    let what = "\"<<\" after too many members to be read as events";
                    return Err(Stop::Bad(self.with(buf, |p| p.bad(i, what))));
                }
            }
            self.set_key(Value::string_bytes(k.as_bytes()));
            let e = event_of(self, buf, self.path.clone(), v)?;
            self.queue.push_back(e);
        }
        Ok(None)
    }
}

/// The event of a value read whole. Those of a document's aliases may not come
/// to more nodes than [`MAX_EXPANSION`], or 16 per byte of the text so far.
fn event_of(p: &mut YamlParser, buf: &[u8], path: Vec<Value>, v: Value) -> Got<Event> {
    if !matches!(v, Value::Array(_) | Value::Object(_) | Value::Nd(_)) {
        return Ok(Event::Leaf(path, v));
    }
    if !p.anchors.is_empty() {
        p.nodes = p.nodes.saturating_add(node_count(&v));
        let text = (p.dropped + buf.len()) as u64;
        within(p.nodes, MAX_EXPANSION.max(16 * text))?;
    }
    Ok(Event::Whole(path, v))
}

/// Undo what was done to the anchors since `undo` was set.
fn restore_anchors(p: &mut Parser) {
    for (k, old) in p.undo.take().into_iter().flatten().rev() {
        match old {
            Some(v) => p.anchors.insert(k, v),
            None => p.anchors.remove(&k),
        };
    }
}

/// What the node at the current line is; it reads as `Parser::block` does.
fn kind_of(p: &mut Parser, whole: Option<fn(&[u8]) -> bool>) -> Kind {
    let i = p.i;
    let (b, ce) = (p.lines[i].b, p.lines[i].ce);
    if p.seq_entry(&p.lines[i]) {
        return Kind::List;
    }

    let mut a = b;
    let props = p.props(&mut a, ce);
    let colon = p.key_colon(&p.lines[i]);
    if a != b {
        if a >= ce {
            let plain = props.anchor.is_empty() && !Parser::strtag(&props.tag);
            return if plain { Kind::Tag } else { Kind::Whole };
        }
        if colon.is_none() && !p.qkey(&p.lines[i], a) {
            return Kind::Whole;
        }
    }

    if p.qkey(&p.lines[i], b) {
        return Kind::Map;
    }
    let Some(colon) = colon else {
        return Kind::Whole;
    };
    p.undo = Some(Vec::new());
    let key = p.key_text(i, b, colon);
    restore_anchors(p);
    match key {
        Ok(k) if k == "<<" || whole.is_some_and(|f| f(k.as_bytes())) => Kind::Whole,
        _ => Kind::Map,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::{dump, JsonWriteOptions};
    use crate::{jdata, yaml};

    fn text(v: &Value) -> String {
        dump(v, &JsonWriteOptions::default()).unwrap_or_else(|e| e.to_string())
    }

    type Path = Vec<String>;

    /// The events of a value.
    fn walk(path: &mut Path, v: &Value, out: &mut Vec<(Path, Option<String>)>) {
        let kids: Vec<(String, &Value)> = match v {
            Value::Array(r) => (0..).map(|k: u64| k.to_string()).zip(&r.items).collect(),
            Value::Object(m) => m
                .iter()
                .map(|(k, v)| (text(&Value::string_bytes(k.as_bytes())), v))
                .collect(),
            _ => Vec::new(),
        };
        if kids.is_empty() {
            return out.push((path.clone(), Some(text(v))));
        }
        let n = kids.len();
        for (i, (k, v)) in kids.into_iter().enumerate() {
            path.push(k);
            walk(path, v, out);
            if i + 1 == n {
                out.push((path.clone(), None));
            }
            path.pop();
        }
    }

    type Events = Vec<(Path, Option<String>)>;

    /// The events of `b` fed `n` bytes at a time, what has been read being
    /// dropped; the error it ends in; and the most bytes held at once.
    fn events(b: &[u8], n: usize, whole: bool) -> (Events, Option<String>, usize) {
        let mut p = YamlParser::new(JsonReadOptions::default());
        p.whole = whole.then_some(jdata::annotation_key);
        let (mut buf, mut fed, mut at) = (Vec::new(), 0, 0);
        let (mut out, mut held) = (Vec::new(), 0);
        let path = |p: Vec<Value>| p.iter().map(text).collect::<Path>();
        loop {
            match p.next(&buf, &mut at, fed == b.len()) {
                Ok(Step::Event(Event::Leaf(p, v))) => out.push((path(p), Some(text(&v)))),
                Ok(Step::Event(Event::Close(p))) => out.push((path(p), None)),
                Ok(Step::Event(Event::Whole(p, v))) => walk(&mut path(p), &v, &mut out),
                Ok(Step::End) => return (out, None, held),
                Ok(Step::More) => {
                    assert!(fed < b.len(), "asks for more at the end");
                    buf.drain(..at);
                    at = 0;
                    let m = (fed + n).min(b.len());
                    buf.extend_from_slice(&b[fed..m]);
                    fed = m;
                    held = held.max(buf.len());
                }
                Err(Error::Malformed { msg, .. }) => return (out, Some(msg), held),
                Err(e) => panic!("{e}"),
            }
        }
    }

    /// The value whose events start at `e[*k]`, `level` names down: of members
    /// with one name the last counts, and their order does not.
    fn build(e: &Events, k: &mut usize, level: usize) -> String {
        let (p, v) = &e[*k];
        if p.len() == level {
            *k += 1;
            return v.clone().expect("a value");
        }
        let mut m = BTreeMap::new();
        loop {
            let key = e[*k].0[level].clone();
            let v = build(e, k, level + 1);
            m.insert(key, v);
            if e[*k].1.is_none() && e[*k].0.len() == level + 1 {
                *k += 1;
                return format!("{m:?}");
            }
        }
    }

    fn values(e: &Events) -> Vec<String> {
        let (mut k, mut out) = (0, Vec::new());
        while k < e.len() {
            out.push(build(e, &mut k, 0));
        }
        out
    }

    /// What the reader of whole documents makes of `b`, as events.
    fn read(b: &[u8]) -> Result<Events> {
        let mut docs = yaml::parse_documents(b, &JsonReadOptions::default())?;
        if docs.is_empty() {
            docs.push(Value::Null);
        }
        let mut out = Vec::new();
        for v in &docs {
            walk(&mut Vec::new(), v, &mut out);
        }
        Ok(out)
    }

    /// Documents whose events are those of their value, one for one.
    const SAME: [&str; 24] = [
        "",
        "# nothing\n\n",
        "a: 1\nb: [1, 2, {c: 3}]\nc: {}\n",
        "- 1\n- - 2\n  - 3\n-\n  - 4\n- a: 1\n  b:\n    c: 2\n-\n- end",
        "a:\n- 1\n- 2\nb:\n  - 3\n  -\n    x: y\nc:\n",
        "%YAML 1.2\n---\na: 1\n---\n- 2\n...\n%TAG ! !\n# c\n--- text\n---\n---\n{a: 1}\n...\n",
        "--- |\n  one\n\n  two\n--- >-\n  folded\n  text\n\n\n--- 'q'\n",
        "a: |+\n  x\n\n\nb: >2\n    y\n  z\nc: |-\n # not a comment\n #\nd: 1\n",
        "a: \"one\n  two\\\n  three\n\n four\" # c\nb: 'it''s\n\n  x'\n",
        "plain: several\n  words\n\n  - here\n  # comment\nnext: 1\n",
        "f: [1, 2,\n 3,\n# c\n\"a]\", {x: 1,\n y: }]\ng: {\na: [\n]\n}\n",
        "a: &x\n  b: 1\nc: *x\nd: &s text\ne: [*s, *x]\n&k key: *s\n*s : 5\n",
        "- &a\n  - 1\n- *a\n- &b [2]\n- !!str\n- !t\n  k: *b\n- !!float 3\n- !!str 3\n",
        "k: !!str\nl: !t\n  m: 1\nn: !t &n\n  - 1\no:\n  &o\n  - 1\np:\n  &p\n- 7\nq: *p\n",
        "? a\n: 1\n? b\n? >-\n  c\n: - 2\n  - 3\n? d\n:\n  e: 4\n? f\n:\n- 5\n",
        "\u{feff}a: 1\r\nb:\r\n  - x\r\n\r\n  - y z\r\n",
        "a:\n  b:\n    c:\n      - d\n    e: 1\n  f: 2\ng: 3\n\n\n# end\n",
        "\"q k\": 1\n'it''s': 2\n3: 4\n~: 5\n!!str 6: 7\n",
        "x: 1\n\n   \n# c\n  # c\ny: 2",
        "- \"a\": 1\n  'b' : 2\n- c : 3\n- http://x\n- a:b\n- 12:30\n",
        "- | \n  a\n- >\n\n  b\n   c\n  d\n- 'x'\n- |1\n  y\n",
        "\ta: 1\n\tb:\n\t\t- 1\n",
        "a: ~\nb: .inf\nc: 0x1F\nd: 1e3\ne: yes\n",
        "text\nover\nlines\n",
    ];

    /// Documents with repeated and merged members.
    const MERGED: [&str; 5] = [
        "a: 1\nb: {x: 1}\na: 2\nb:\n  y: 2\n",
        "d: &d {x: 1, y: 2}\ne:\n  <<: *d\n  y: 3\nf:\n  y: 5\n  <<: *d\n  x:\n    z: 1\n",
        "- &a {x: 1}\n- &b\n  x: 2\n  y: [3]\n- k: 0\n  <<: [*a, *b]\n  l: 1\n- k: 0\n  <<: {}\n",
        "a: 1\n<<:\n  a: 5\n  b: 6\n? <<\n: b: 7\n  c: 8\n",
        "<<: {a: 1}\nb: 2\n---\nb: 1\n<<: {a: 1}\n<<: {a: 2, c: 3}\n",
    ];

    const WRONG: [&str; 9] = [
        "a: 1\n   b: 2\n",
        "- 1\n   - 2\n- 3\n    x: 1\n",
        "a: *none\n",
        "a: &x 1\n---\nb: *x\n",
        "a: [1, 2\nb: 3\n",
        "a: 1\ntext\n",
        "a: \"x\n",
        "x: 1\n<<: 5\n",
        "a: 1\n- 2\n",
    ];

    #[test]
    fn the_events_are_those_of_the_documents() {
        for t in SAME {
            let want = read(t.as_bytes()).unwrap();
            for whole in [false, true] {
                for n in [1, 2, 3, 7, 1 << 20] {
                    let (got, err, _) = events(t.as_bytes(), n, whole);
                    assert_eq!((got, err), (want.clone(), None), "{t:?} by {n}");
                }
            }
        }
        for t in MERGED {
            let want = values(&read(t.as_bytes()).unwrap());
            for n in [1, 5, 1 << 20] {
                let (got, err, _) = events(t.as_bytes(), n, false);
                assert_eq!((values(&got), err), (want.clone(), None), "{t:?} by {n}");
            }
        }
        for t in WRONG {
            let want = read(t.as_bytes()).unwrap_err().to_string();
            for n in [1, 5, 1 << 20] {
                let err = events(t.as_bytes(), n, false).1.expect(t);
                assert!(want.starts_with(&err), "{t:?} by {n}: {err} / {want}");
            }
        }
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
        let seeds: Vec<&str> = [&SAME[..], &MERGED, &WRONG].concat();
        let bits = [
            " ", "  ", "\n", ":", ": ", "- ", "#", " #", "'", "\"", "[", "]", "{", "}", ",", "&x ",
            "*x", "!t ", "!!str ", "|\n", ">\n", "? ", "---\n", "...\n", "<<: ", "\t", "\\",
            "\r\n",
        ];
        let (mut good, mut bad) = (0, 0);
        for _ in 0..40_000 {
            let mut b = seeds[below(seeds.len())].as_bytes().to_vec();
            for _ in 0..1 + below(3) {
                let i = below(b.len() + 1);
                match below(5) {
                    0 => b.truncate(i),
                    1 | 2 => {
                        b.splice(i..i, bits[below(bits.len())].bytes());
                    }
                    3 if i < b.len() => {
                        b.remove(i);
                    }
                    _ => {
                        // some lines of another
                        let s = seeds[below(seeds.len())];
                        let k = below(4);
                        let t: String =
                            s.split_inclusive('\n').skip(k).take(1 + below(3)).collect();
                        let i = b[..i]
                            .iter()
                            .rposition(|&c| c == b'\n')
                            .map_or(0, |k| k + 1);
                        b.splice(i..i, t.bytes());
                    }
                }
            }
            let n = 1 + below(12);
            let (got, err, _) = events(&b, n, false);
            let (all, e, _) = events(&b, 1 << 20, false);
            let t = String::from_utf8_lossy(&b);
            assert_eq!((&got, &err), (&all, &e), "{t:?} by {n}");
            events(&b, 3, true);
            match read(&b) {
                Ok(want) => {
                    assert_eq!((values(&got), err), (values(&want), None), "{t:?}");
                    good += 1;
                }
                Err(e) => {
                    assert!(err.is_some(), "{t:?}: {e}");
                    bad += 1;
                }
            }
        }
        assert!(good > 5000 && bad > 5000, "{good} {bad}");
    }

    #[test]
    fn little_is_held() {
        let mut t = String::from("rows:\n");
        for k in 0..5000 {
            t += &format!("  - id: {k}\n    v: [1, 2]\n    s: |\n      text\n");
        }
        let (e, err, held) = events(t.as_bytes(), 16, false);
        assert_eq!((e.len(), err), (5000 * 6 + 2, None));
        assert!(held < 128, "{held}");
        // a long node is not read again for each piece of it
        for (open, close) in [("[", "]"), ("\"", "\"")] {
            let t = format!("a: {open}\n{}{close}\nb: 1\n", "  12345,\n".repeat(40_000));
            let (e, err, _) = events(t.as_bytes(), 100, false);
            assert_eq!((e.last().unwrap().1.is_none(), err), (true, None));
        }
    }

    #[test]
    fn annotated_mappings_are_read_whole() {
        let t = "a:\n  _ArrayType_: uint8\n  _ArraySize_: 2\n  _ArrayData_:\n  - 1\n  - 2\nb: 1\n";
        let mut p = YamlParser::new(JsonReadOptions::default());
        p.whole = Some(jdata::annotation_key);
        let mut at = 0;
        assert!(p.at_top());
        let Step::Event(Event::Whole(path, v)) = p.next(t.as_bytes(), &mut at, true).unwrap()
        else {
            panic!()
        };
        assert_eq!((path, v.size()), (vec![Value::string("a")], 3));
        assert!(!p.at_top());
    }

    #[test]
    fn errors_and_limits() {
        // the line is that of the text, whatever was dropped
        let t = format!("{}b: *none\n", "- 1\n".repeat(1000).replace('-', "a:"));
        let err = events(t.as_bytes(), 10, false).1.unwrap();
        assert_eq!(err, "yaml: line 1001: an alias to an unknown anchor: *none");
        let deep = "- ".repeat(3000);
        let err = events(deep.as_bytes(), 100, false).1.unwrap();
        assert!(err.contains("nested too deeply"), "{err}");
        let mut t = String::from("a0: &a0 [1, 1, 1, 1, 1, 1, 1, 1, 1]\n");
        for k in 0..12 {
            let a = format!("*a{k}");
            t += &format!("a{}: &a{} [{}]\n", k + 1, k + 1, vec![a; 9].join(", "));
        }
        let mut p = YamlParser::new(JsonReadOptions::default());
        let mut at = 0;
        let err = loop {
            match p.next(t.as_bytes(), &mut at, true) {
                Ok(Step::Event(_)) => {}
                Ok(_) => panic!("no error"),
                Err(e) => break e.to_string(),
            }
        };
        assert!(err.contains("aliases expand"), "{err}");
        let many: String = (0..70_000).map(|k| format!("k{k}: 1\n")).collect();
        let err = events(format!("{many}<<: {{a: 1}}\n").as_bytes(), 1 << 20, false).1;
        assert!(err.unwrap().contains("too many members"));
    }
}
