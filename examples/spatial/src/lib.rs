//! Synthetic spatial grid scenario for simlib.
//!
//! This example crate is an independently authored synthetic consumer of the
//! landed simulation library. It models a small deterministic fire-and-weather
//! grid whose tiles hold a canopy in a `sim-core` arena and whose weather and
//! fire events are scheduled in a `sim-core` queue, then drives that grid
//! through:
//!
//! - `sim-core`: generational identifiers with permanent retirement, a
//!   stable min-priority event queue with canonical snapshots, and a SplitMix64
//!   stream;
//! - `sim-replay`: canonical checkpoints, uninterrupted-versus-restored
//!   continuity, and first-divergence attribution with consumer subsystem
//!   labels;
//! - `sim-experiment`: deterministic measurement summaries, percentiles,
//!   intervals, paired differences, sign tests, multiplicity adjustment and
//!   canonical reports.
//!
//! Every seed, tile, event, metric and digest in this crate is synthetic and
//! invented for the example. Nothing here is game data, donor material or an
//! external parity claim.

#![forbid(unsafe_code)]

pub mod bench;
pub mod model;
pub mod replay;
pub mod study;

use std::fmt;

use sim_experiment::canonical::JsonError;
use sim_experiment::stats::StatsError;

use crate::model::ModelError;

/// Failure of the synthetic spatial study pipeline.
///
/// All variants fail closed; no failure is silently ignored or converted into
/// a passing receipt.
#[derive(Debug, Clone, PartialEq)]
pub enum SpatialError {
    /// A spatial model encode, decode, validation or step operation failed.
    Model(ModelError),
    /// Replay capture, restore or comparison failed.
    Replay(String),
    /// A measurement statistics helper rejected its inputs.
    Stats(StatsError),
    /// Canonical JSON encoding failed.
    Json(JsonError),
    /// An explicit proof assertion failed.
    CheckFailed(String),
}

impl fmt::Display for SpatialError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(error) => write!(formatter, "model failed: {error}"),
            Self::Replay(message) => write!(formatter, "replay failed: {message}"),
            Self::Stats(error) => write!(formatter, "statistics failed: {error}"),
            Self::Json(error) => write!(formatter, "canonical json failed: {error}"),
            Self::CheckFailed(message) => write!(formatter, "check failed: {message}"),
        }
    }
}

impl std::error::Error for SpatialError {}

impl From<ModelError> for SpatialError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}

impl From<StatsError> for SpatialError {
    fn from(error: StatsError) -> Self {
        Self::Stats(error)
    }
}

impl From<JsonError> for SpatialError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}
