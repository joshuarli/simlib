//! Replay artifacts, ordered checkpoint comparison and verified host persistence.
//!
//! `sim-replay` owns the mechanism, never the simulation state:
//!
//! - [`envelope`] wraps a consumer's canonical checkpoint payload in a
//!   versioned, self-describing artifact envelope. The envelope records the
//!   format version, codec id, digest algorithm id, engine/ruleset/schema/
//!   profile identities, clock, RNG and pending-work integrity digests and the
//!   payload digest. Payload bytes stay opaque consumer data.
//! - [`digest`] implements FNV-1a-64 and SHA-256 independently from their
//!   public specifications. The algorithm is identified in every envelope.
//! - [`identity`] validates and compares consumer-owned engine, ruleset,
//!   schema and profile identifiers.
//! - [`consumer`] defines the [`ReplayConsumer`] hooks through which a
//!   consumer encodes/decodes its state and supplies clock, RNG and pending-work
//!   integrity views. [`ReplayConfig`] captures and restores checkpoints and
//!   verifies the envelope digest before invoking the consumer decoder.
//! - [`compare`] compares ordered checkpoint sequences, reports the first
//!   divergence and labels differing consumer subsystems via
//!   [`SubsystemProbe`] hooks. [`ReplayEquivalence`] distinguishes native
//!   deterministic replay, model/reference equivalence and external oracle
//!   parity.
//! - [`mod@file`] offers atomic replacement (temporary file in the same directory
//!   plus rename) and digest-verified reads for host tools.
//!
//! The crate is deterministic, offline, zero-external-dependency and forbids
//! `unsafe`. Compression is deliberately not implemented: the only codec is
//! the uncompressed [`CodecId::Raw`] until measured evidence justifies more.
//! Unknown format versions, codecs and digest algorithms are rejected; no
//! migration path exists for format version 1 because it is the only version.

#![forbid(unsafe_code)]

pub mod compare;
pub mod consumer;
pub mod digest;
pub mod envelope;
pub mod file;
pub mod identity;

pub use compare::{
    CheckpointComparison, DivergenceDetail, FirstDivergence, ReplayEquivalence, SubsystemProbe,
    compare_checkpoints,
};
pub use consumer::{ReplayConfig, ReplayConsumer, RestoreError};
pub use digest::{Digest, DigestAlgorithm};
pub use envelope::{
    CodecId, Envelope, EnvelopeError, FORMAT_ID, FORMAT_MAGIC, FORMAT_VERSION, IntegrityField,
};
pub use file::{FileError, read_artifact, write_artifact_atomic, write_atomic, write_atomic_with};
pub use identity::{ArtifactIdentity, Identity, IdentityError, IdentityField, IdentityMismatch};
