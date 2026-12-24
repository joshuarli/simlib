//! Replay checkpoint hooks over the game state.
//!
//! `sim-replay` owns envelope sealing, digest verification, identity checks
//! and ordered checkpoint comparison. This module is only the thin consumer
//! adapter: it encodes [`GameState`] canonically and exposes the clock, game
//! stream and remaining-work views the replay crate covers with integrity
//! digests. Policies stay stateless across restores because each decision
//! stream is derived from the public round, seat and match seed.

use sim_replay::consumer::{ReplayConfig, ReplayConsumer};
use sim_replay::digest::DigestAlgorithm;
use sim_replay::envelope::Envelope;
use sim_replay::identity::{ArtifactIdentity, Identity, IdentityError};

use crate::game::{GameState, StateCodecError};

/// Engine identity recorded in replay envelopes for this consumer.
pub const REPLAY_ENGINE: &str = "policy-eval";
/// Ruleset identity recorded in replay envelopes for this consumer.
pub const REPLAY_RULESET: &str = "synthetic-bid-game-v1";
/// Payload schema identity recorded in replay envelopes for this consumer.
pub const REPLAY_SCHEMA: &str = "policy-eval.game-state";
/// Fidelity profile identity recorded in replay envelopes for this consumer.
pub const REPLAY_PROFILE: &str = "reference";

/// Builds the artifact identity for game-state checkpoints.
///
/// # Errors
///
/// Returns [`IdentityError`] only if a built-in constant violates the replay
/// identity rules, which cannot happen for the fixed literals.
pub fn replay_identity() -> Result<ArtifactIdentity, IdentityError> {
    Ok(ArtifactIdentity::new(
        Identity::new(REPLAY_ENGINE)?,
        Identity::new(REPLAY_RULESET)?,
        Identity::new(REPLAY_SCHEMA)?,
        Identity::new(REPLAY_PROFILE)?,
    ))
}

/// Builds the replay configuration for game-state checkpoints.
///
/// # Errors
///
/// Returns [`IdentityError`] only if a built-in identity literal is invalid.
pub fn replay_config() -> Result<ReplayConfig, IdentityError> {
    Ok(ReplayConfig::new(
        replay_identity()?,
        DigestAlgorithm::Fnv1a64,
    ))
}

/// Stateless replay consumer for [`GameState`].
#[derive(Debug, Clone, Copy, Default)]
pub struct GameStateConsumer;

impl ReplayConsumer for GameStateConsumer {
    type State = GameState;
    type Error = StateCodecError;

    fn encode_state(&self, state: &Self::State) -> Result<Vec<u8>, Self::Error> {
        state.validate_state()?;
        Ok(state.encode_state_bytes().to_vec())
    }

    fn decode_state(&self, payload: &[u8]) -> Result<Self::State, Self::Error> {
        GameState::decode_state_bytes(payload)
    }

    fn clock(&self, state: &Self::State) -> u64 {
        u64::from(state.round())
    }

    fn rng_state_bytes(&self, state: &Self::State) -> Vec<u8> {
        state.rng_state_bytes().to_vec()
    }

    fn pending_work_bytes(&self, state: &Self::State) -> Vec<u8> {
        state.remaining_rounds().to_le_bytes().to_vec()
    }

    fn validate_state(&self, state: &Self::State) -> Result<(), Self::Error> {
        state.validate_state()
    }
}

/// Captures one canonical checkpoint envelope for `state`.
///
/// # Errors
///
/// Returns an identity error only for invalid built-in identities, or the
/// state codec error if the state violates an invariant.
pub fn capture_checkpoint(state: &GameState) -> Result<Envelope, CaptureError> {
    let config = replay_config().map_err(CaptureError::Identity)?;
    config
        .capture(&GameStateConsumer, state)
        .map_err(CaptureError::State)
}

/// Checkpoint capture failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureError {
    /// Built-in replay identity was invalid.
    Identity(IdentityError),
    /// The state could not be validated or encoded.
    State(StateCodecError),
}

impl std::fmt::Display for CaptureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Identity(error) => write!(f, "replay identity error: {error}"),
            Self::State(error) => write!(f, "game-state checkpoint error: {error}"),
        }
    }
}

impl std::error::Error for CaptureError {}
