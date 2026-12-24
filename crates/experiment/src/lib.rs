//! Deterministic experiment design, statistics and reporting for simlib.
//!
//! `sim-experiment` owns the research protocol above `sim-core`:
//!
//! - [`manifest`]: an immutable, fail-closed validated experiment manifest
//!   recording schema/version, engine and ruleset identities, initial
//!   checkpoint and content digests, intervention and control arms, seed
//!   population and split identity, RNG namespace, fidelity, metrics and
//!   direction, matched CPU/action budgets, stopping rule, uncertainty method,
//!   decision threshold, environment, provenance and estimator version. A
//!   semantic encoding/digest identifies the experiment design; a full encoding
//!   adds declared environment and provenance for audit metadata.
//! - [`stats`]: pure deterministic paired statistics — summary and
//!   linear-interpolation percentile, paired mean difference with a seeded
//!   percentile bootstrap interval, exact two-sided sign test, Wilson score
//!   interval and predeclared multiple-comparison adjustment. The independent
//!   replication unit is the declared seed pair; correlated agents or episodes
//!   must be aggregated to one observation per seed pair before inference.
//! - [`legacy`]: explicitly versioned estimator adapters preserving legacy
//!   conventions (nearest-rank percentiles, modulo bootstrap resampling, ties
//!   folded into the sign test's non-positive side).
//! - [`split`]: sealed, versioned tuning/qualification/holdout split catalogs
//!   that reject foreign seeds, missing declared pairs and holdout tuning
//!   violations, and issue tuning authorizations bound to the catalog digest.
//! - [`executor`]: serial and bounded-parallel local execution over a
//!   deterministic world, active CPU/action budget enforcement, explicit
//!   failed runs and semantic run IDs independent of workers, timing and machine
//!   metadata.
//! - [`report`]: deterministic report assembly with stable ordering,
//!   fixed-width encodings, explicit missing/invalid results, an execution
//!   receipt section and a gated end-to-end [`report::run_experiment`]
//!   pipeline.
//! - [`canonical`]: zero-dependency canonical JSON text writer, escaping,
//!   fixed-precision number formatting and FNV-1a 64 identity digests.
//!
//! Everything here is safe Rust, deterministic, offline, free of global state
//! and free of wall-clock reads in authoritative state. Execution receipt
//! timing and machine metadata are supplied by the caller and kept out of
//! semantic run IDs and semantic report digests.
//!
//! See `docs/contracts.md` and `docs/roadmap.md` for the binding campaign
//! contract and acceptance criteria.

#![forbid(unsafe_code)]

/// Deterministic canonical JSON serialization and FNV-1a 64 digests.
pub mod canonical;
/// Serial and bounded-parallel experiment execution over local worlds.
pub mod executor;
/// Versioned legacy estimator adapters.
pub mod legacy;
/// Immutable experiment manifests and fail-closed validation.
pub mod manifest;
/// Deterministic report assembly and canonical serialization.
pub mod report;
/// Sealed tuning/qualification/holdout split validation.
pub mod split;
/// Pure deterministic paired statistics.
pub mod stats;
