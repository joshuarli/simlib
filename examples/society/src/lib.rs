//! Synthetic society scenario for simlib.
//!
//! This example crate is an independently authored synthetic consumer of the
//! landed simulation library. It models a small population of households whose
//! grain stores, wellbeing and resilience evolve over seasons under two policy
//! arms, then drives that population through:
//!
//! - `sim-experiment`: a sealed split catalog, validated manifests, serial
//!   and bounded-parallel execution and canonical reports;
//! - `sim-fidelity`: paired reference-versus-cohort evaluation, predeclared
//!   promotion thresholds, certificate issuance, invalidation, reference
//!   fallback and audit sampling;
//! - `sim-replay`: canonical checkpoints and uninterrupted-versus-restored
//!   continuity;
//! - `sim-evidence`: qualification reports, coverage reports and evidence
//!   grade filtering.
//!
//! Every household, seed, metric, threshold and digest in this crate is
//! synthetic and invented for the example. Nothing here is game data, donor
//! material or an external parity claim.

#![forbid(unsafe_code)]

pub mod checkpoint;
pub mod manifests;
pub mod model;
pub mod study;

use std::fmt;

use sim_evidence::model::SchemaError;
use sim_experiment::canonical::JsonError;
use sim_experiment::manifest::ManifestError;
use sim_experiment::report::ExperimentError;
use sim_experiment::split::SplitError;
use sim_experiment::stats::StatsError;
use sim_fidelity::FidelityError;
use sim_replay::consumer::RestoreError;

use crate::model::ModelError;

/// Failure of the synthetic society study pipeline.
///
/// All variants fail closed; no failure is silently ignored or converted into
/// a passing receipt.
#[derive(Debug, Clone, PartialEq)]
pub enum SocietyError {
    /// A household model encode, decode or validation operation failed.
    Model(ModelError),
    /// The sealed split catalog rejected a declaration.
    Split(SplitError),
    /// A manifest or its declared seed population was rejected.
    Manifest(ManifestError),
    /// Experiment execution or report assembly failed.
    Experiment(ExperimentError),
    /// A paired statistics helper rejected its inputs.
    Stats(StatsError),
    /// A fidelity evaluation, promotion or certificate operation failed.
    Fidelity(FidelityError),
    /// An evidence schema, qualification or coverage operation failed.
    Evidence(SchemaError),
    /// Canonical JSON encoding failed.
    Json(JsonError),
    /// Replay capture, restore or comparison failed.
    Replay(String),
    /// An explicit proof assertion failed.
    CheckFailed(String),
}

impl fmt::Display for SocietyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Model(error) => write!(formatter, "model failed: {error}"),
            Self::Split(error) => write!(formatter, "split catalog failed: {error}"),
            Self::Manifest(error) => write!(formatter, "manifest validation failed: {error}"),
            Self::Experiment(error) => write!(formatter, "experiment failed: {error}"),
            Self::Stats(error) => write!(formatter, "statistics failed: {error}"),
            Self::Fidelity(error) => write!(formatter, "fidelity failed: {error}"),
            Self::Evidence(error) => write!(formatter, "evidence failed: {error}"),
            Self::Json(error) => write!(formatter, "canonical json failed: {error}"),
            Self::Replay(message) => write!(formatter, "replay failed: {message}"),
            Self::CheckFailed(message) => write!(formatter, "check failed: {message}"),
        }
    }
}

impl std::error::Error for SocietyError {}

impl From<ModelError> for SocietyError {
    fn from(error: ModelError) -> Self {
        Self::Model(error)
    }
}

impl From<SplitError> for SocietyError {
    fn from(error: SplitError) -> Self {
        Self::Split(error)
    }
}

impl From<ManifestError> for SocietyError {
    fn from(error: ManifestError) -> Self {
        Self::Manifest(error)
    }
}

impl From<ExperimentError> for SocietyError {
    fn from(error: ExperimentError) -> Self {
        Self::Experiment(error)
    }
}

impl From<StatsError> for SocietyError {
    fn from(error: StatsError) -> Self {
        Self::Stats(error)
    }
}

impl From<FidelityError> for SocietyError {
    fn from(error: FidelityError) -> Self {
        Self::Fidelity(error)
    }
}

impl From<SchemaError> for SocietyError {
    fn from(error: SchemaError) -> Self {
        Self::Evidence(error)
    }
}

impl From<JsonError> for SocietyError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

impl<E: fmt::Display> From<RestoreError<E>> for SocietyError {
    fn from(error: RestoreError<E>) -> Self {
        Self::Replay(error.to_string())
    }
}
