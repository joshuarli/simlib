//! Deterministic canonical JSON text encoding without external crates.
//!
//! The writer emits compact UTF-8 JSON with no insignificant whitespace. The
//! caller supplies object keys in an explicit, fixed order; duplicate keys and
//! malformed nesting are rejected rather than emitted. Strings escape `"`,
//! `\`, and ASCII control characters (`\b`, `\f`, `\n`, `\r`, `\t`, and other
//! bytes below `0x20` as lowercase `\u00xx`) and pass all other UTF-8 through
//! unchanged. Numbers are exact base-10 integers or fixed-decimal [`f64`]
//! values rendered with an explicit number of fractional digits: no exponent
//! form, round-to-nearest by Rust's deterministic formatting, and negative
//! zero normalized to zero.
//!
//! Identity digests use FNV-1a 64 (`fnv1a64:<16 lowercase hex>`), the same
//! non-cryptographic checksum convention as SIM-00 canonical result digests.
//! It detects accidental drift and fixes identity width; it is not a
//! cryptographic hash.

use std::fmt::Write as _;

/// Fractional digits used for every canonical manifest and report float.
///
/// Fixed precision keeps serialized identities and reports byte-stable and
/// readable; it is a reporting/identity quantization, not a change to the
/// in-memory statistical values.
pub const CANONICAL_DECIMAL_PLACES: usize = 9;

/// Error returned by canonical JSON encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonError {
    /// A number passed to fixed-point formatting was NaN or infinite.
    NonFiniteNumber,
    /// The writer was used in a structurally invalid way.
    Structural(&'static str),
}

impl std::fmt::Display for JsonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFiniteNumber => f.write_str("canonical JSON requires a finite number"),
            Self::Structural(reason) => write!(f, "canonical JSON structure error: {reason}"),
        }
    }
}

impl std::error::Error for JsonError {}

/// Escapes `value` as a JSON string literal including the surrounding quotes.
///
/// Only `"`, `\`, and ASCII control characters are escaped; other UTF-8 is
/// emitted verbatim. Control characters use the short escapes `\b`, `\f`,
/// `\n`, `\r`, `\t` when available and lowercase `\u00xx` otherwise.
#[must_use]
pub fn escape_json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Formats a finite `f64` with exactly `places` fractional digits.
///
/// No exponent notation is used, and a result that rounds to negative zero is
/// normalized to `"0.000..."` so equal values always serialize identically.
///
/// # Errors
///
/// Returns [`JsonError::NonFiniteNumber`] for NaN or infinite input.
pub fn format_fixed(value: f64, places: usize) -> Result<String, JsonError> {
    if !value.is_finite() {
        return Err(JsonError::NonFiniteNumber);
    }
    let mut rendered = format!("{value:.places$}");
    if rendered.starts_with('-') {
        let rest = &rendered[1..];
        if rest.chars().all(|ch| ch == '0' || ch == '.') {
            rendered.remove(0);
        }
    }
    Ok(rendered)
}

/// Returns the FNV-1a 64-bit hash of `bytes`.
#[must_use]
pub fn fnv1a64_hash(bytes: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Returns the fixed-width FNV-1a 64 identity digest of `bytes`.
///
/// The encoding is `fnv1a64:` followed by exactly 16 lowercase hexadecimal
/// digits. This is a deterministic identity checksum, not a cryptographic
/// hash.
#[must_use]
pub fn fnv1a64_digest(bytes: &[u8]) -> String {
    format!("fnv1a64:{:016x}", fnv1a64_hash(bytes))
}

#[derive(Debug, Clone)]
enum Frame {
    Object {
        first: bool,
        pending_key: bool,
        keys: Vec<String>,
    },
    Array {
        first: bool,
    },
}

/// Single-document canonical JSON writer.
///
/// Values are written in call order, so callers fix field order explicitly.
/// Finish with [`JsonWriter::finish`] to validate structure and obtain the
/// compact JSON text.
#[derive(Debug, Clone, Default)]
pub struct JsonWriter {
    out: String,
    stack: Vec<Frame>,
    root_written: bool,
}

impl JsonWriter {
    /// Creates an empty writer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            out: String::new(),
            stack: Vec::new(),
            root_written: false,
        }
    }

    fn separate_value(&mut self) -> Result<(), JsonError> {
        match self.stack.last_mut() {
            Some(Frame::Object { pending_key, .. }) => {
                if !*pending_key {
                    return Err(JsonError::Structural("object value without key"));
                }
                *pending_key = false;
                Ok(())
            }
            Some(Frame::Array { first }) => {
                if !*first {
                    self.out.push(',');
                }
                *first = false;
                Ok(())
            }
            None => {
                if self.root_written {
                    return Err(JsonError::Structural("multiple root values"));
                }
                self.root_written = true;
                Ok(())
            }
        }
    }

    /// Writes an object key; the next call must write its value.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Structural`] when not inside an object, when the
    /// current key still awaits a value, or when `key` duplicates a key
    /// already written in the same object.
    pub fn key(&mut self, key: &str) -> Result<(), JsonError> {
        let Some(Frame::Object {
            first,
            pending_key,
            keys,
        }) = self.stack.last_mut()
        else {
            return Err(JsonError::Structural("object key outside object"));
        };
        if *pending_key {
            return Err(JsonError::Structural("object key while value pending"));
        }
        if keys.iter().any(|existing| existing == key) {
            return Err(JsonError::Structural("duplicate object key"));
        }
        if !*first {
            self.out.push(',');
        }
        *first = false;
        *pending_key = true;
        keys.push(key.to_owned());
        self.out.push_str(&escape_json_string(key));
        self.out.push(':');
        Ok(())
    }

    /// Opens a JSON object.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Structural`] when no value may be written here.
    pub fn begin_object(&mut self) -> Result<(), JsonError> {
        self.separate_value()?;
        self.stack.push(Frame::Object {
            first: true,
            pending_key: false,
            keys: Vec::new(),
        });
        self.out.push('{');
        Ok(())
    }

    /// Closes the current JSON object.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Structural`] when the current container is not an
    /// object or a key still awaits its value.
    pub fn end_object(&mut self) -> Result<(), JsonError> {
        match self.stack.last() {
            Some(Frame::Object { pending_key, .. }) if !*pending_key => {}
            Some(Frame::Object { .. }) => {
                return Err(JsonError::Structural("object key without value"));
            }
            _ => return Err(JsonError::Structural("object end outside object")),
        }
        self.stack.pop();
        self.out.push('}');
        Ok(())
    }

    /// Opens a JSON array.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Structural`] when no value may be written here.
    pub fn begin_array(&mut self) -> Result<(), JsonError> {
        self.separate_value()?;
        self.stack.push(Frame::Array { first: true });
        self.out.push('[');
        Ok(())
    }

    /// Closes the current JSON array.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Structural`] when the current container is not an
    /// array.
    pub fn end_array(&mut self) -> Result<(), JsonError> {
        match self.stack.last() {
            Some(Frame::Array { .. }) => {}
            _ => return Err(JsonError::Structural("array end outside array")),
        }
        self.stack.pop();
        self.out.push(']');
        Ok(())
    }

    /// Writes a JSON string value.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Structural`] when no value may be written here.
    pub fn string(&mut self, value: &str) -> Result<(), JsonError> {
        self.separate_value()?;
        self.out.push_str(&escape_json_string(value));
        Ok(())
    }

    /// Writes an unsigned integer value.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Structural`] when no value may be written here.
    pub fn u64(&mut self, value: u64) -> Result<(), JsonError> {
        self.separate_value()?;
        let _ = write!(self.out, "{value}");
        Ok(())
    }

    /// Writes a signed integer value.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Structural`] when no value may be written here.
    pub fn i64(&mut self, value: i64) -> Result<(), JsonError> {
        self.separate_value()?;
        let _ = write!(self.out, "{value}");
        Ok(())
    }

    /// Writes a JSON boolean value.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Structural`] when no value may be written here.
    pub fn bool(&mut self, value: bool) -> Result<(), JsonError> {
        self.separate_value()?;
        self.out.push_str(if value { "true" } else { "false" });
        Ok(())
    }

    /// Writes JSON `null`.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Structural`] when no value may be written here.
    pub fn null(&mut self) -> Result<(), JsonError> {
        self.separate_value()?;
        self.out.push_str("null");
        Ok(())
    }

    /// Writes a finite `f64` with exactly `places` fractional digits.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::NonFiniteNumber`] for NaN or infinite input, or
    /// [`JsonError::Structural`] when no value may be written here.
    pub fn fixed(&mut self, value: f64, places: usize) -> Result<(), JsonError> {
        let rendered = format_fixed(value, places)?;
        self.separate_value()?;
        self.out.push_str(&rendered);
        Ok(())
    }

    /// Finishes the document and returns its canonical JSON text.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Structural`] when a container is unclosed or when
    /// nothing has been written.
    pub fn finish(self) -> Result<String, JsonError> {
        if !self.stack.is_empty() {
            return Err(JsonError::Structural("unclosed container"));
        }
        if !self.root_written {
            return Err(JsonError::Structural("empty document"));
        }
        Ok(self.out)
    }
}
