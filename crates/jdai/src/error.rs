// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

//! The error type every jdai operation returns.

use std::fmt;

/// Why an operation failed: malformed input (with its byte offset when the
/// parser knows it), a value of the wrong kind, something that is not there,
/// an I/O failure, or a damaged compressed stream.
///
/// This is jdai's C++ `Error` (and its `type_error` / `out_of_range`
/// subclasses) as one Rust enum, so a caller matches on the kind instead of
/// catching.
#[derive(Debug)]
pub enum Error {
    /// Malformed input: a parse failure, at a byte offset when it is known.
    Malformed {
        /// What went wrong, without the position.
        msg: String,
        /// The 0-based byte offset of the problem, when it is tied to the input.
        pos: Option<usize>,
    },
    /// A value of the wrong kind or type for an operation (`get::<i32>()` of a
    /// string), as C++ `type_error`.
    Type(String),
    /// A member or item that is not there, or a number out of the range of its
    /// type, as C++ `out_of_range`.
    OutOfRange(String),
    /// A file or memory-mapping failure.
    Io(std::io::Error),
    /// A malformed, truncated or damaged compressed stream.
    BadData(jdai_codecs::BadData),
}

impl Error {
    /// Malformed input at a byte offset (the offset is 0-based, as C++ `pos()`).
    pub fn malformed(msg: impl Into<String>, pos: usize) -> Error {
        Error::Malformed {
            msg: msg.into(),
            pos: Some(pos),
        }
    }

    /// Malformed input with no position tied to it.
    pub fn bad(msg: impl Into<String>) -> Error {
        Error::Malformed {
            msg: msg.into(),
            pos: None,
        }
    }

    /// The 0-based byte offset of the problem, or `None` when the error is not
    /// tied to an input.
    pub fn pos(&self) -> Option<usize> {
        match self {
            Error::Malformed { pos, .. } => *pos,
            _ => None,
        }
    }

    /// Whether this is a [`Error::Type`] (C++ `type_error`).
    pub fn is_type(&self) -> bool {
        matches!(self, Error::Type(_))
    }

    /// Whether this is a [`Error::OutOfRange`], or a bad value from
    /// jdai-codecs.
    pub fn is_out_of_range(&self) -> bool {
        matches!(self, Error::OutOfRange(_))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // as C++ Error: the message, then " at byte " + (pos + 1)
            Error::Malformed {
                msg,
                pos: Some(pos),
            } => write!(f, "{msg} at byte {}", pos + 1),
            Error::Malformed { msg, .. } => f.write_str(msg),
            Error::Type(m) => f.write_str(m),
            Error::OutOfRange(m) => f.write_str(m),
            Error::Io(e) => write!(f, "{e}"),
            Error::BadData(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::BadData(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

impl From<jdai_codecs::BadData> for Error {
    fn from(e: jdai_codecs::BadData) -> Error {
        Error::BadData(e)
    }
}

/// The result of a jdai operation.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_position_is_shown_one_based() {
        let e = Error::malformed("unexpected token", 7);
        assert_eq!(e.to_string(), "unexpected token at byte 8");
        assert_eq!(e.pos(), Some(7));
        assert!(!e.is_type() && !e.is_out_of_range());
    }

    #[test]
    fn an_error_without_a_position_shows_only_its_message() {
        let e = Error::bad("the stream ends too early");
        assert_eq!(e.to_string(), "the stream ends too early");
        assert_eq!(e.pos(), None);
    }

    #[test]
    fn the_kinds_are_told_apart() {
        assert!(Error::Type("a string".into()).is_type());
        assert!(Error::OutOfRange("no such key".into()).is_out_of_range());
        assert_eq!(Error::Type("a string".into()).to_string(), "a string");
        assert_eq!(
            Error::OutOfRange("no such key".into()).to_string(),
            "no such key"
        );
    }

    #[test]
    fn the_underlying_errors_are_kept_as_sources() {
        let io: Error = std::io::Error::new(std::io::ErrorKind::NotFound, "no such file").into();
        assert!(io.to_string().contains("no such file"));
        assert!(std::error::Error::source(&io).is_some());

        let bad: Error = jdai_codecs::BadData("a truncated stream".into()).into();
        assert_eq!(bad.to_string(), "a truncated stream");
        assert!(std::error::Error::source(&bad).is_some());
        assert!(std::error::Error::source(&Error::bad("x")).is_none());
    }

    #[test]
    fn an_error_moves_through_a_result() {
        fn fails() -> Result<()> {
            Err(Error::bad("no"))
        }
        assert!(fails().is_err());
        assert_eq!(fails().unwrap_err().to_string(), "no");
    }
}
