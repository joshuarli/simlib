//! Synthetic dual-consumer vertical slice for simlib.
//!
//! Two independently authored toy consumers adopt the landed simlib crates:
//!
//! - [`seconds_economy`]: a seconds-domain economy using `sim-core::rng`'s
//!   [`LemireStreamRng`](sim_core::rng::LemireStreamRng) convention with
//!   consumer-owned version tag, domain tags and fork-derived streams, and
//!   `sim-core::queue::EventQueue` keyed by integer seconds.
//! - [`days_polity`]: a days-domain polity using `sim-core::rng`'s
//!   [`ModuloStreamRng`](sim_core::rng::ModuloStreamRng) convention with
//!   consumer-owned stream identifiers, and `sim-core::queue::EventQueue`
//!   keyed by `(day, phase, priority)`.
//!
//! Both consumers run through `sim-experiment` manifests, sealed splits,
//! serial and bounded-parallel executors and canonical reports, and capture
//! `sim-replay` checkpoints for uninterrupted-versus-resumed continuity.
//! Everything here is synthetic, deterministic, offline, safe Rust with no
//! external dependencies; no donor identifiers, source, fixtures or results
//! appear in this crate.

#![forbid(unsafe_code)]

pub mod continuity;
pub mod days_polity;
pub mod manifests;
pub mod proof;
pub mod seconds_economy;

use std::fmt;

use sim_experiment::manifest::ManifestError;
use sim_experiment::report::ExperimentError;
use sim_experiment::split::SplitError;

/// Failure of a consumer checkpoint payload decode or validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsumerError(&'static str);

impl ConsumerError {
    /// Creates a consumer error with a static diagnostic message.
    #[must_use]
    pub const fn new(message: &'static str) -> Self {
        Self(message)
    }

    /// Returns the static diagnostic message.
    #[must_use]
    pub const fn message(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for ConsumerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for ConsumerError {}

/// Fail-closed error of the dual-consumer proof pipeline.
#[derive(Debug, Clone, PartialEq)]
pub enum SuiteError {
    /// Sealed split catalog construction failed.
    Split(SplitError),
    /// Experiment manifest validation failed.
    Manifest(ManifestError),
    /// Split validation, execution or report assembly failed.
    Experiment(ExperimentError),
    /// Replay continuity comparison failed.
    Continuity(String),
    /// An explicit proof assertion failed.
    CheckFailed(String),
}

impl fmt::Display for SuiteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Split(error) => write!(f, "split catalog failed: {error}"),
            Self::Manifest(error) => write!(f, "manifest validation failed: {error}"),
            Self::Experiment(error) => write!(f, "experiment failed: {error}"),
            Self::Continuity(message) => write!(f, "continuity failed: {message}"),
            Self::CheckFailed(message) => write!(f, "check failed: {message}"),
        }
    }
}

impl std::error::Error for SuiteError {}

impl From<SplitError> for SuiteError {
    fn from(error: SplitError) -> Self {
        Self::Split(error)
    }
}

impl From<ManifestError> for SuiteError {
    fn from(error: ManifestError) -> Self {
        Self::Manifest(error)
    }
}

impl From<ExperimentError> for SuiteError {
    fn from(error: ExperimentError) -> Self {
        Self::Experiment(error)
    }
}

/// Crate-internal canonical little-endian byte helpers shared by both
/// consumer payload codecs.
pub(crate) mod bytes {
    use crate::ConsumerError;

    /// Bounds-checked cursor over an opaque consumer payload.
    pub(crate) struct Reader<'a> {
        bytes: &'a [u8],
        position: usize,
    }

    impl<'a> Reader<'a> {
        /// Creates a cursor at the start of `bytes`.
        pub(crate) const fn new(bytes: &'a [u8]) -> Self {
            Self { bytes, position: 0 }
        }

        /// Reads exactly `len` bytes or fails closed on truncation.
        pub(crate) fn take(&mut self, len: usize) -> Result<&'a [u8], ConsumerError> {
            let end = self
                .position
                .checked_add(len)
                .ok_or(ConsumerError::new("payload size overflow"))?;
            if end > self.bytes.len() {
                return Err(ConsumerError::new("truncated consumer payload"));
            }
            let slice = &self.bytes[self.position..end];
            self.position = end;
            Ok(slice)
        }

        /// Reads one byte.
        pub(crate) fn u8(&mut self) -> Result<u8, ConsumerError> {
            Ok(self.take(1)?[0])
        }

        /// Reads a little-endian `u32`.
        pub(crate) fn u32(&mut self) -> Result<u32, ConsumerError> {
            let bytes = self.take(4)?;
            Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }

        /// Reads a little-endian `u64`.
        pub(crate) fn u64(&mut self) -> Result<u64, ConsumerError> {
            let bytes = self.take(8)?;
            let mut array = [0u8; 8];
            array.copy_from_slice(bytes);
            Ok(u64::from_le_bytes(array))
        }

        /// Reads a little-endian `i64`.
        pub(crate) fn i64(&mut self) -> Result<i64, ConsumerError> {
            let bytes = self.take(8)?;
            let mut array = [0u8; 8];
            array.copy_from_slice(bytes);
            Ok(i64::from_le_bytes(array))
        }

        /// Remaining unread byte count.
        pub(crate) fn remaining(&self) -> usize {
            self.bytes.len() - self.position
        }
    }

    /// Appends one byte.
    pub(crate) fn write_u8(out: &mut Vec<u8>, value: u8) {
        out.push(value);
    }

    /// Appends a little-endian `u32`.
    pub(crate) fn write_u32(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    /// Appends a little-endian `u64`.
    pub(crate) fn write_u64(out: &mut Vec<u8>, value: u64) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    /// Appends a little-endian `i64`.
    pub(crate) fn write_i64(out: &mut Vec<u8>, value: i64) {
        out.extend_from_slice(&value.to_le_bytes());
    }
}
