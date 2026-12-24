//! Synthetic agent-economy fidelity study for simlib.
//!
//! This example crate is an independently authored synthetic research
//! workload that exercises the landed fidelity methodology end to end: sealed
//! split catalog, predeclared thresholds, paired reference-versus-candidate
//! evaluation, certificate issuance and invalidation, reference fallback,
//! holdout classification, false-negative audit sampling on independent seeds,
//! and checkpointed replay continuity on both the reference and cheap models.
//!
//! Two things are deliberately kept separate in every report:
//!
//! - declared integer work-unit budgets carried in [`sim_experiment::manifest::ResourceUsage`]
//!   (the study's declared per-evaluation unit counts), and
//! - measured elapsed CPU-bound time recorded with `std::time::Instant` in the
//!   study's measured budget section.
//!
//! Every economy, seed, metric, threshold and digest here is synthetic and
//! invented for the example. Nothing is donor data or a parity claim.

#![forbid(unsafe_code)]

pub mod checkpoint;
pub mod measure;
pub mod model;
pub mod study;

use std::fmt;

use sim_experiment::canonical::JsonError;
use sim_experiment::split::SplitError;
use sim_experiment::stats::StatsError;
use sim_fidelity::FidelityError;

use crate::model::EconomyError;

/// Failure of the synthetic fidelity study pipeline.
///
/// All variants fail closed; no failure is converted into a passing receipt.
#[derive(Debug, Clone, PartialEq)]
pub enum StudyError {
    /// The synthetic economy model failed.
    Model(EconomyError),
    /// The sealed split catalog rejected a declaration.
    Split(SplitError),
    /// A fidelity evaluation, promotion, certificate or audit failed.
    Fidelity(FidelityError),
    /// Canonical JSON encoding failed.
    Json(JsonError),
    /// A pure statistical interval failed on invalid inputs.
    Stats(StatsError),
    /// Checkpoint capture, restore, comparison or continuity failed.
    Replay(String),
    /// `sim-experiment` manifest validation, execution or report assembly
    /// failed.
    Experiment(String),
    /// `sim-evidence` qualification failed.
    Evidence(String),
    /// An explicit study assertion failed.
    CheckFailed(String),
}

impl fmt::Display for StudyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(error) => write!(formatter, "model failed: {error}"),
            Self::Split(error) => write!(formatter, "split catalog failed: {error}"),
            Self::Fidelity(error) => write!(formatter, "fidelity failed: {error}"),
            Self::Json(error) => write!(formatter, "canonical json failed: {error}"),
            Self::Stats(error) => write!(formatter, "statistics failed: {error}"),
            Self::Replay(message) => write!(formatter, "replay failed: {message}"),
            Self::Experiment(message) => write!(formatter, "experiment failed: {message}"),
            Self::Evidence(message) => write!(formatter, "evidence failed: {message}"),
            Self::CheckFailed(message) => write!(formatter, "check failed: {message}"),
        }
    }
}

impl std::error::Error for StudyError {}

impl From<EconomyError> for StudyError {
    fn from(error: EconomyError) -> Self {
        Self::Model(error)
    }
}

impl From<SplitError> for StudyError {
    fn from(error: SplitError) -> Self {
        Self::Split(error)
    }
}

impl From<FidelityError> for StudyError {
    fn from(error: FidelityError) -> Self {
        Self::Fidelity(error)
    }
}

impl From<JsonError> for StudyError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

impl From<StatsError> for StudyError {
    fn from(error: StatsError) -> Self {
        Self::Stats(error)
    }
}
