// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! JSON text read as events, without building the document.
//!
//! An [`EventParser`] turns text into the events of jq's `--stream`: each
//! scalar (and each empty container) with its path, and the end of each
//! container that has members. The caller owns the buffer and may drop what
//! has been read, so a document of any size is read in the memory of its
//! longest token and its nesting depth:
//!
//! ```
//! use jdai::json::JsonReadOptions;
//! use jdai::json_events::{Event, EventParser, Step};
//!
//! let mut p = EventParser::new(JsonReadOptions::default());
//! let (text, mut at) = (br#"{"a":[1,2]}"#, 0);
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

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::json::{JsonReadOptions, Reader};
use crate::value::Value;

/// One event. A path holds the member names (strings) and item numbers
/// (doubles) from the root to the value.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// A scalar, an empty list or an empty object, at its path.
    Leaf(Vec<Value>, Value),
    /// The end of a container that has members: the path of its last one.
    Close(Vec<Value>),
    /// An object read whole, at its path: because of its first member's name
    /// (see [`EventParser::whole`]), as a structure-of-arrays record (see
    /// [`binary_events`](crate::binary_events)), or as a YAML node (see
    /// [`yaml_events`](crate::yaml_events)), which may be a list too.
    Whole(Vec<Value>, Value),
}

/// What [`EventParser::next`] came to.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// An event.
    Event(Event),
    /// The buffer ends before the next event: call again with more bytes.
    More,
    /// The input has ended, after a whole number of values.
    End,
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    /// a value
    Value,
    /// a value, or the `]` of an empty list
    Item,
    /// a member name, or the `}` of an empty object
    FirstKey,
    /// a member name
    Key,
    /// the `:` after a name
    Colon,
    /// a `,` or the end of the container
    After,
}

enum Frame {
    List(u64),
    Object,
}

/// Where the search for the end of an object read whole has got to.
struct Skip {
    depth: usize,
    in_str: bool,
}

/// A resumable reader of JSON text; see the [module](self).
pub struct EventParser {
    o: JsonReadOptions,
    /// An object whose first member's name this accepts is read whole, as one
    /// [`Event::Whole`]; for objects whose members only mean something
    /// together (see [`annotation_key`](crate::jdata::annotation_key)).
    pub whole: Option<fn(&[u8]) -> bool>,
    state: State,
    frames: Vec<Frame>,
    path: Vec<Value>,
    /// bytes after `at` already searched for the end of the current token, so
    /// that waiting for more input never searches them again
    seen: usize,
    skip: Option<Skip>,
}

fn delimiter(c: u8) -> bool {
    matches!(
        c,
        b' ' | b'\t' | b'\n' | b'\r' | b'[' | b']' | b'{' | b'}' | b',' | b':' | b'"'
    )
}

fn blank(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r')
}

fn bad(p: usize, what: &str) -> Error {
    Error::malformed(format!("json: {what}"), p)
}

impl EventParser {
    /// A parser at the start of an input.
    pub fn new(o: JsonReadOptions) -> EventParser {
        EventParser {
            o,
            whole: None,
            state: State::Value,
            frames: Vec::new(),
            path: Vec::new(),
            seen: 0,
            skip: None,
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

    /// The next event of the text `buf[at..]`; `at` moves past what has been
    /// read, and the caller may drop those bytes. `eof`: no more bytes follow.
    ///
    /// # Errors
    ///
    /// [`Error::Malformed`] with the offset in `buf` when the text is not JSON;
    /// nothing more can be read after that.
    pub fn next(&mut self, buf: &[u8], at: &mut usize, eof: bool) -> Result<Step> {
        loop {
            while *at < buf.len() && blank(buf[*at]) {
                *at += 1;
            }

            let Some(&c) = buf.get(*at) else {
                if !eof {
                    return Ok(Step::More);
                }
                if self.frames.is_empty() {
                    return Ok(Step::End);
                }
                return Err(bad(*at, "the text ends inside a value"));
            };

            match self.state {
                State::Value | State::Item => {
                    if self.state == State::Item && c == b']' {
                        *at += 1;
                        return Ok(self.empty(Value::array()));
                    }
                    if let Some(s) = self.value(c, buf, at, eof)? {
                        return Ok(s);
                    }
                }
                State::FirstKey if c == b'}' => {
                    *at += 1;
                    return Ok(self.empty(Value::object()));
                }
                State::FirstKey | State::Key => {
                    if c != b'"' {
                        return Err(bad(*at, "a member name was expected"));
                    }
                    let Some(key) = self.string(buf, at, eof)? else {
                        return Ok(Step::More);
                    };
                    self.set_key(key);
                    self.state = State::Colon;
                }
                State::Colon => {
                    if c != b':' {
                        return Err(bad(*at, "':' was expected"));
                    }
                    *at += 1;
                    self.state = State::Value;
                }
                State::After => {
                    let list = matches!(self.frames.last(), Some(Frame::List(_)));
                    match c {
                        b',' => {
                            *at += 1;
                            if let Some(Frame::List(k)) = self.frames.last_mut() {
                                *k += 1;
                                let k = Value::number(DType::Double, *k as f64);
                                self.set_key(k);
                                self.state = State::Value;
                            } else {
                                self.state = State::Key;
                            }
                        }
                        b']' | b'}' if (c == b']') == list => {
                            *at += 1;
                            let path = self.path.clone();
                            self.pop();
                            return Ok(Step::Event(Event::Close(path)));
                        }
                        _ if list => return Err(bad(*at, "',' or ']' was expected")),
                        _ => return Err(bad(*at, "',' or '}' was expected")),
                    }
                }
            }
        }
    }

    fn set_key(&mut self, k: Value) {
        if let Some(last) = self.path.last_mut() {
            *last = k;
        }
    }

    /// A value has ended: what comes next.
    fn ended(&mut self) {
        self.state = if self.frames.is_empty() {
            State::Value
        } else {
            State::After
        };
    }

    fn pop(&mut self) {
        self.frames.pop();
        self.path.pop();
        self.ended();
    }

    /// The container just opened has no members: a leaf.
    fn empty(&mut self, v: Value) -> Step {
        self.pop();
        Step::Event(Event::Leaf(self.path.clone(), v))
    }

    /// The value starting with `c` at `at`; None when a container was opened.
    fn value(&mut self, c: u8, buf: &[u8], at: &mut usize, eof: bool) -> Result<Option<Step>> {
        if matches!(c, b'[' | b'{') {
            if self.frames.len() >= self.o.max_depth {
                return Err(bad(*at, "the data are nested too deeply"));
            }
            if c == b'[' {
                self.frames.push(Frame::List(0));
                self.path.push(Value::number(DType::Double, 0.0));
                self.state = State::Item;
            } else {
                match self.read_whole(buf, *at, eof)? {
                    None => return Ok(Some(Step::More)),
                    Some(true) => {
                        let v = Reader::new(buf, &self.o, self.frames.len()).value_at(at)?;
                        self.ended();
                        let path = self.path.clone();
                        return Ok(Some(Step::Event(Event::Whole(path, v))));
                    }
                    Some(false) => {}
                }
                self.frames.push(Frame::Object);
                self.path.push(Value::Null);
                self.state = State::FirstKey;
            }
            *at += 1;
            return Ok(None);
        }

        let v = if c == b'"' {
            match self.string(buf, at, eof)? {
                Some(v) => v,
                None => return Ok(Some(Step::More)),
            }
        } else {
            let from = *at + self.seen;
            let end = match buf[from..].iter().position(|&c| delimiter(c)) {
                Some(n) => from + n,
                None if eof => {
                    if !self.frames.is_empty() {
                        // it may have been cut short: `3` of `35`
                        return Err(bad(buf.len(), "the text ends inside a value"));
                    }
                    buf.len()
                }
                None => {
                    self.seen = buf.len() - *at;
                    return Ok(Some(Step::More));
                }
            };
            self.seen = 0;
            // a stray delimiter is an empty token: the reader says so
            let end = end.max(*at + 1);
            Reader::new(&buf[..end], &self.o, self.frames.len()).value_at(at)?
        };

        self.ended();
        Ok(Some(Step::Event(Event::Leaf(self.path.clone(), v))))
    }

    /// The end of the string whose opening quote is at `p`, searched from
    /// `from`: past its closing quote (or at what makes it malformed), or how
    /// far the search got.
    fn string_end(&self, buf: &[u8], from: usize) -> std::result::Result<usize, usize> {
        let r = Reader::new(buf, &self.o, 0);
        let mut q = from;
        loop {
            q = r.run_end(q);
            match buf.get(q) {
                Some(b'\\') if q + 1 < buf.len() => q += 2,
                Some(b'\\') | None => return Err(q.min(buf.len())),
                Some(_) => return Ok(q + 1),
            }
        }
    }

    /// The string at `at`; None when the buffer ends inside it.
    fn string(&mut self, buf: &[u8], at: &mut usize, eof: bool) -> Result<Option<Value>> {
        if let Err(q) = self.string_end(buf, *at + self.seen.max(1)) {
            if !eof {
                self.seen = q - *at;
                return Ok(None);
            }
        }
        self.seen = 0;
        let r = Reader::new(buf, &self.o, 0);
        Ok(Some(Value::string_bytes(&*r.text(at)?)))
    }

    /// Whether the object at `at` is one to read whole, once all of it is in
    /// the buffer; None to wait for more bytes.
    fn read_whole(&mut self, buf: &[u8], at: usize, eof: bool) -> Result<Option<bool>> {
        let Some(accept) = self.whole else {
            return Ok(Some(false));
        };

        if self.skip.is_none() {
            let mut p = at + 1;
            while p < buf.len() && blank(buf[p]) {
                p += 1;
            }
            match buf.get(p) {
                None if !eof => return Ok(None),
                Some(b'"') => {}
                _ => return Ok(Some(false)),
            }
            if let Err(q) = self.string_end(buf, (at + self.seen).max(p + 1)) {
                if eof {
                    return Ok(Some(false)); // an error, found when it is read
                }
                self.seen = q - at;
                return Ok(None);
            }
            self.seen = 0;
            if !accept(&Reader::new(buf, &self.o, 0).text(&mut p)?) {
                return Ok(Some(false));
            }
            self.skip = Some(Skip {
                depth: 0,
                in_str: false,
            });
        }

        let Some(sk) = self.skip.as_mut() else {
            return Ok(Some(false));
        };
        let mut p = at + self.seen;
        while p < buf.len() {
            let c = buf[p];
            if sk.in_str {
                if c == b'\\' {
                    if p + 1 == buf.len() {
                        break;
                    }
                    p += 1;
                } else if c == b'"' {
                    sk.in_str = false;
                }
            } else {
                match c {
                    b'"' => sk.in_str = true,
                    b'[' | b'{' => sk.depth += 1,
                    b']' | b'}' => sk.depth -= 1,
                    _ => {}
                }
            }
            p += 1;
            if sk.depth == 0 {
                break;
            }
        }

        if sk.depth > 0 && !eof {
            self.seen = p - at;
            return Ok(None);
        }
        self.seen = 0;
        self.skip = None;
        Ok(Some(true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

    fn show(e: &Event) -> String {
        let t = |v: &Value| json::dump(v, &json::JsonWriteOptions::default()).unwrap();
        match e {
            Event::Leaf(p, v) => format!("[{},{}]", t(&Value::list(p.clone())), t(v)),
            Event::Close(p) => format!("[{}]", t(&Value::list(p.clone()))),
            Event::Whole(p, v) => format!("whole[{},{}]", t(&Value::list(p.clone())), t(v)),
        }
    }

    /// The events of `text` fed `n` bytes at a time, what has been read being
    /// dropped each time, and the error it ends in.
    fn events(text: &[u8], n: usize, whole: bool) -> (Vec<String>, Option<String>) {
        let mut p = EventParser::new(JsonReadOptions::default());
        p.whole = whole.then_some(crate::jdata::annotation_key);
        let (mut buf, mut fed, mut at) = (Vec::new(), 0, 0);
        let mut out = Vec::new();
        loop {
            match p.next(&buf, &mut at, fed == text.len()) {
                Ok(Step::Event(e)) => out.push(show(&e)),
                Ok(Step::End) => return (out, None),
                Ok(Step::More) => {
                    assert!(fed < text.len(), "asks for more at the end");
                    buf.drain(..at);
                    at = 0;
                    let m = (fed + n).min(text.len());
                    buf.extend_from_slice(&text[fed..m]);
                    fed = m;
                }
                Err(e) => {
                    let Error::Malformed { msg, .. } = e else {
                        panic!("{e}")
                    };
                    return (out, Some(msg));
                }
            }
        }
    }

    fn all(text: &str, whole: bool) -> (Vec<String>, Option<String>) {
        let want = events(text.as_bytes(), text.len().max(1), whole);
        for n in [1, 2, 3, 7] {
            assert_eq!(events(text.as_bytes(), n, whole), want, "{text} by {n}");
        }
        want
    }

    #[test]
    fn events_as_jq_gives_them() {
        let (e, err) = all(
            r#" {"a":[1,{"b":2}],"c":[],"d":{ }} 3 [] "x\"\\y" [[true]] -1.5e3"#,
            false,
        );
        assert_eq!(err, None);
        assert_eq!(
            e,
            [
                r#"[["a",0],1]"#,
                r#"[["a",1,"b"],2]"#,
                r#"[["a",1,"b"]]"#,
                r#"[["a",1]]"#,
                r#"[["c"],[]]"#,
                r#"[["d"],{}]"#,
                r#"[["d"]]"#,
                "[[],3]",
                "[[],[]]",
                r#"[[],"x\"\\y"]"#,
                "[[0,0],true]",
                "[[0,0]]",
                "[[0]]",
                "[[],-1500]",
            ]
        );
        assert_eq!(all("  ", false), (vec![], None));
    }

    #[test]
    fn what_comes_before_an_error_is_read() {
        for (t, n, m) in [
            ("[1,[2,3", 2, "the text ends inside a value"),
            ("[1,[2,3 ", 3, "the text ends inside a value"),
            ("[1,2 x]", 2, "',' or ']' was expected"),
            ("[1,2}", 2, "',' or ']' was expected"),
            (r#"{"a":1]"#, 1, "',' or '}' was expected"),
            (r#"{"a" 1}"#, 0, "':' was expected"),
            (r#"{"a":1,}"#, 1, "a member name was expected"),
            ("{1:2}", 0, "a member name was expected"),
            ("[1,]", 1, "a value was expected"),
            ("[1,tru]", 1, "a value was expected"),
            (r#"[1,"ab"#, 1, "the text ends inside a string"),
            ("[1,\"a\nb\"]", 1, "a control character inside a string"),
            (r#"[1,"\q"]"#, 1, "an unknown escape \\q"),
        ] {
            let (e, err) = all(t, false);
            assert_eq!(e.len(), n, "{t}: {e:?}");
            assert_eq!(err.unwrap(), format!("json: {m}"), "{t}");
        }
        let deep = "[".repeat(2000);
        assert!(events(deep.as_bytes(), 100, false)
            .1
            .unwrap()
            .contains("nested too deeply"));
    }

    #[test]
    fn annotated_objects_are_read_whole() {
        let node = r#"{ "_ArrayType_":"uint8","_ArraySize_":[2],"n":"]}\"","_ArrayData_":[1,2]}"#;
        let (e, err) = all(&format!(r#"[1,{node},{{"b":2}}]"#), true);
        assert_eq!(err, None);
        assert_eq!(e.len(), 5);
        assert!(e[1].starts_with("whole[[1],{"), "{}", e[1]);
        assert_eq!(e[4], "[[2]]");
        let (e, err) = all(r#"[1,{"_ArrayType_":"uint8""#, true);
        assert_eq!((e.len(), err.is_some()), (1, true));
        let (e, err) = all(r#"[1,{"_ArrayTy"#, true);
        assert_eq!((e.len(), err.is_some()), (1, true));
        assert_eq!(all("{} [{}]", true).0, ["[[],{}]", "[[0],{}]", "[[0]]"]);
    }

    #[test]
    fn the_parser_tells_where_it_is() {
        let mut p = EventParser::new(JsonReadOptions::default());
        let mut at = 0;
        assert!(p.at_top());
        assert!(matches!(
            p.next(b"[1,?]", &mut at, true),
            Ok(Step::Event(_))
        ));
        let e = p.next(b"[1,?]", &mut at, true).unwrap_err();
        assert_eq!(e.pos(), Some(3));
        assert_eq!(p.path().len(), 1);
        assert_eq!(p.path()[0], Value::number(DType::Double, 1.0));
        assert!(!p.at_top());
    }
}
