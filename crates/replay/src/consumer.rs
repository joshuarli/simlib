//! Consumer hooks for capturing and restoring checkpoints.
//!
//! The replay crate never interprets consumer state. A consumer implements
//! [`ReplayConsumer`] to encode/decode its canonical payload and to expose the
//! clock, RNG and pending-work views used for integrity validation.
//! [`ReplayConfig`] ties those hooks to the expected artifact identity and
//! digest algorithm.

use std::error::Error;
use std::fmt;

use crate::digest::{Digest, DigestAlgorithm};
use crate::envelope::{Envelope, EnvelopeError, IntegrityField};
use crate::identity::{ArtifactIdentity, IdentityMismatch};

/// Consumer-owned checkpoint hooks around an opaque canonical payload.
///
/// The payload and integrity views must be deterministic canonical encodings:
/// equal states must produce identical bytes under the same schema. Seed
/// namespaces, clocks, pending-work representations and payload layouts remain
/// consumer-owned.
pub trait ReplayConsumer {
    /// Consumer state restored from one checkpoint payload.
    type State;
    /// Consumer encode, decode or validation error.
    type Error: Error + 'static;

    /// Encodes authoritative state into canonical consumer payload bytes.
    ///
    /// # Errors
    ///
    /// Returns a consumer error when the state cannot be encoded.
    fn encode_state(&self, state: &Self::State) -> Result<Vec<u8>, Self::Error>;

    /// Decodes consumer state from payload bytes produced by
    /// [`Self::encode_state`].
    ///
    /// This hook is called only after the envelope digest and consumer
    /// identity have been verified.
    ///
    /// # Errors
    ///
    /// Returns a consumer error when the payload is not valid for the schema.
    fn decode_state(&self, payload: &[u8]) -> Result<Self::State, Self::Error>;

    /// Returns the consumer clock value recorded with the checkpoint.
    fn clock(&self, state: &Self::State) -> u64;

    /// Returns canonical RNG state bytes covered by the RNG integrity digest.
    fn rng_state_bytes(&self, state: &Self::State) -> Vec<u8>;

    /// Returns canonical pending-work bytes covered by the pending-work
    /// integrity digest.
    fn pending_work_bytes(&self, state: &Self::State) -> Vec<u8>;

    /// Optional consumer validation hook run after decode and before restore
    /// returns (and before capture encodes).
    ///
    /// # Errors
    ///
    /// Returns a consumer error when the state violates an invariant.
    fn validate_state(&self, _state: &Self::State) -> Result<(), Self::Error> {
        Ok(())
    }
}

/// Expected identity and digest algorithm used to capture and restore
/// checkpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayConfig {
    /// Expected engine/ruleset/schema/profile identity.
    pub identity: ArtifactIdentity,
    /// Digest algorithm recorded in captured envelopes and used to verify
    /// restored integrity fields.
    pub digest_algorithm: DigestAlgorithm,
}

impl ReplayConfig {
    /// Creates a replay configuration.
    #[must_use]
    pub const fn new(identity: ArtifactIdentity, digest_algorithm: DigestAlgorithm) -> Self {
        Self {
            identity,
            digest_algorithm,
        }
    }

    /// Captures consumer state as a sealed envelope.
    ///
    /// # Errors
    ///
    /// Returns the consumer's error if state validation or encoding fails.
    pub fn capture<C: ReplayConsumer>(
        &self,
        consumer: &C,
        state: &C::State,
    ) -> Result<Envelope, C::Error> {
        consumer.validate_state(state)?;
        let payload = consumer.encode_state(state)?;
        let rng_bytes = consumer.rng_state_bytes(state);
        let pending_bytes = consumer.pending_work_bytes(state);
        let clock = consumer.clock(state);
        Ok(Envelope::seal(
            self.identity.clone(),
            self.digest_algorithm,
            clock,
            &rng_bytes,
            &pending_bytes,
            &payload,
        ))
    }

    /// Restores consumer state from an envelope.
    ///
    /// Verification order is deliberately fail-closed: envelope digest
    /// verification and identity checks happen before the consumer decoder
    /// runs; clock, RNG integrity and pending-work integrity are validated
    /// against the decoded state before it is returned.
    ///
    /// # Errors
    ///
    /// Returns [`RestoreError`] for digest, identity, decode, validation,
    /// clock or integrity mismatches.
    pub fn restore<C: ReplayConsumer>(
        &self,
        consumer: &C,
        envelope: &Envelope,
    ) -> Result<C::State, RestoreError<C::Error>> {
        envelope.verify().map_err(RestoreError::Envelope)?;
        envelope
            .check_identity(&self.identity)
            .map_err(RestoreError::Identity)?;
        let state = consumer
            .decode_state(envelope.payload())
            .map_err(RestoreError::Decode)?;
        consumer
            .validate_state(&state)
            .map_err(RestoreError::Validate)?;
        let state_clock = consumer.clock(&state);
        if state_clock != envelope.clock() {
            return Err(RestoreError::ClockMismatch {
                envelope: envelope.clock(),
                state: state_clock,
            });
        }
        let algorithm = envelope.digest_algorithm();
        let rng_digest = algorithm.hash(&consumer.rng_state_bytes(&state));
        if rng_digest != *envelope.rng_integrity() {
            return Err(RestoreError::Integrity {
                field: IntegrityField::Rng,
                expected: envelope.rng_integrity().clone(),
                actual: rng_digest,
            });
        }
        let pending_digest = algorithm.hash(&consumer.pending_work_bytes(&state));
        if pending_digest != *envelope.pending_work_integrity() {
            return Err(RestoreError::Integrity {
                field: IntegrityField::PendingWork,
                expected: envelope.pending_work_integrity().clone(),
                actual: pending_digest,
            });
        }
        Ok(state)
    }

    /// Decodes and verifies envelope bytes, then restores consumer state.
    ///
    /// Digest verification happens during envelope decoding, before the
    /// consumer decoder is invoked.
    ///
    /// # Errors
    ///
    /// Returns [`RestoreError`] when envelope verification or restoration
    /// fails.
    pub fn restore_bytes<C: ReplayConsumer>(
        &self,
        consumer: &C,
        bytes: &[u8],
    ) -> Result<C::State, RestoreError<C::Error>> {
        let envelope = Envelope::decode(bytes).map_err(RestoreError::Envelope)?;
        self.restore(consumer, &envelope)
    }
}

/// Reasons a checkpoint could not be restored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RestoreError<E> {
    /// Envelope decoding, digest verification or self-verification failed.
    Envelope(EnvelopeError),
    /// The artifact identity does not match the expected consumer identity.
    Identity(IdentityMismatch),
    /// The consumer rejected the payload bytes during decoding.
    Decode(E),
    /// The consumer rejected the decoded state in its validation hook.
    Validate(E),
    /// The consumer clock derived from state disagrees with the envelope.
    ClockMismatch {
        /// Clock recorded in the envelope.
        envelope: u64,
        /// Clock reported by the consumer for the decoded state.
        state: u64,
    },
    /// An RNG or pending-work integrity digest disagrees with the decoded state.
    Integrity {
        /// Which integrity digest mismatched.
        field: IntegrityField,
        /// Digest recorded in the envelope.
        expected: Digest,
        /// Digest recomputed from the decoded consumer state.
        actual: Digest,
    },
}

impl<E: fmt::Display> fmt::Display for RestoreError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Envelope(error) => write!(f, "envelope error: {error}"),
            Self::Identity(error) => write!(f, "{error}"),
            Self::Decode(error) => write!(f, "consumer decode failed: {error}"),
            Self::Validate(error) => write!(f, "consumer validation failed: {error}"),
            Self::ClockMismatch { envelope, state } => write!(
                f,
                "clock mismatch: envelope has {envelope}, restored state has {state}"
            ),
            Self::Integrity {
                field,
                expected,
                actual,
            } => write!(
                f,
                "{field} integrity mismatch: envelope {expected}, restored state {actual}"
            ),
        }
    }
}

impl<E: Error + 'static> Error for RestoreError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Envelope(error) => Some(error),
            Self::Identity(error) => Some(error),
            Self::Decode(error) | Self::Validate(error) => Some(error),
            Self::ClockMismatch { .. } | Self::Integrity { .. } => None,
        }
    }
}
