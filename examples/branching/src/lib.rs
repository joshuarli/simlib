//! Synthetic branching storage study for simlib.
//!
//! This example crate is a synthetic consumer of `sim-core` (SplitMix64 RNG
//! streams and fork derivation) and `sim-replay` (checkpoint envelopes). It
//! owns a deterministic fixed-size simulation state with canonical bytes and
//! compares three branching mechanisms on the same branching workload:
//!
//! - [`storage::DeepCloneState`]: deep clone the flat state for every branch,
//!   snapshot and rollback.
//! - [`storage::CheckpointState`]: serialize the state through a `sim-replay`
//!   envelope and reload it for every branch, snapshot and rollback.
//! - [`storage::PageCowState`]: page-granular copy-on-write over plain fixed
//!   pages shared with `std::sync::Arc`; pages stay immutable until written.
//!
//! All three implement [`storage::BranchStore`], so [`workload`] drives
//! identical logical operations on each backend and [`proof`] asserts branch
//! isolation, rollback, repeated divergence, drop/reclaim, RNG coupling and
//! byte-identical canonical checkpoints. [`mod@bench`] measures release-mode
//! wall-clock and long-run resident memory as receipts and applies the
//! predeclared adoption gate.
//!
//! Everything here is synthetic, independent, deterministic, offline and safe
//! Rust (`forbid(unsafe_code)`) with no external dependencies.

#![forbid(unsafe_code)]

pub mod bench;
pub mod model;
pub mod proof;
pub mod storage;
pub mod workload;

use std::fmt;

use crate::model::ModelError;
use crate::storage::StorageError;

/// Failure of the branching proof, benchmark or host receipt collection.
///
/// All variants fail closed; no failure is silently ignored or converted into
/// a passing receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SuiteError {
    /// A storage backend or canonical model operation failed.
    Storage(StorageError),
    /// A semantic invariant or self-consistency assertion failed.
    Invariant(String),
    /// A host receipt command (for example `ps`) failed or returned
    /// unparseable output.
    Process(String),
}

impl fmt::Display for SuiteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(error) => write!(formatter, "storage failed: {error}"),
            Self::Invariant(message) => write!(formatter, "invariant failed: {message}"),
            Self::Process(message) => write!(formatter, "host receipt failed: {message}"),
        }
    }
}

impl std::error::Error for SuiteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Invariant(_) | Self::Process(_) => None,
        }
    }
}

impl From<StorageError> for SuiteError {
    fn from(error: StorageError) -> Self {
        Self::Storage(error)
    }
}

impl From<ModelError> for SuiteError {
    fn from(error: ModelError) -> Self {
        Self::Storage(StorageError::Model(error))
    }
}
