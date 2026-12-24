//! Replay checkpoints and continuity checks for the synthetic society.
//!
//! The consumer encodes authoritative society state into canonical bytes,
//! exposes the season as the replay clock, and reports canonical RNG and
//! pending-event views for envelope integrity. Checkpoints are captured,
//! persisted through canonical envelope bytes, decoded and restored, then
//! compared against an uninterrupted run with
//! [`sim_replay::compare_checkpoints`].

use sim_replay::digest::DigestAlgorithm;
use sim_replay::identity::{ArtifactIdentity, Identity};
use sim_replay::{CheckpointComparison, Envelope, ReplayConfig, ReplayConsumer, ReplayEquivalence};

use crate::SocietyError;
use crate::model::{ModelError, Policy, SocietyState, advance_season, decode_state, encode_state};

/// Engine identity recorded in society replay artifacts.
pub const REPLAY_ENGINE: &str = "society-reference";
/// Ruleset identity recorded in society replay artifacts.
pub const REPLAY_RULESET: &str = "society-rules-v1";
/// Payload schema identity recorded in society replay artifacts.
pub const REPLAY_SCHEMA: &str = "society-state-v1";
/// Profile identity recorded in society replay artifacts.
pub const REPLAY_PROFILE: &str = "society-full-population";

/// Number of checkpoints captured in the continuity proof.
pub const CONTINUITY_CHECKPOINTS: usize = 6;

/// Seasons advanced between consecutive continuity checkpoints.
pub const CHECKPOINT_STRIDE: u32 = 2;

/// Seasons advanced after the last restored checkpoint to compare the tail.
pub const TAIL_SEASONS: u32 = 3;

/// Society replay consumer implementing [`ReplayConsumer`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SocietyConsumer;

impl ReplayConsumer for SocietyConsumer {
    type State = SocietyState;
    type Error = ModelError;

    fn encode_state(&self, state: &Self::State) -> Result<Vec<u8>, Self::Error> {
        Ok(encode_state(state))
    }

    fn decode_state(&self, payload: &[u8]) -> Result<Self::State, Self::Error> {
        decode_state(payload)
    }

    fn clock(&self, state: &Self::State) -> u64 {
        u64::from(state.season)
    }

    fn rng_state_bytes(&self, state: &Self::State) -> Vec<u8> {
        let mut out = Vec::with_capacity(16);
        out.extend_from_slice(&state.rng.raw_state().to_le_bytes());
        out.extend_from_slice(&state.rng.draws().to_le_bytes());
        out
    }

    fn pending_work_bytes(&self, state: &Self::State) -> Vec<u8> {
        let mut out = Vec::with_capacity(2 + state.pending.len() * 5);
        out.extend_from_slice(
            &u16::try_from(state.pending.len())
                .unwrap_or(0)
                .to_le_bytes(),
        );
        for event in &state.pending {
            out.extend_from_slice(&event.season.to_le_bytes());
            out.push(event.kind);
        }
        out
    }

    fn validate_state(&self, state: &Self::State) -> Result<(), Self::Error> {
        if state.households.len() != crate::model::HOUSEHOLD_COUNT {
            return Err(ModelError::new("society state has wrong household count"));
        }
        if state.season > crate::model::HORIZON_SEASONS {
            return Err(ModelError::new("society state season is out of range"));
        }
        if state
            .pending
            .windows(2)
            .any(|pair| (pair[0].season, pair[0].kind) > (pair[1].season, pair[1].kind))
        {
            return Err(ModelError::new("society pending events are not canonical"));
        }
        Ok(())
    }
}

/// Builds the replay identity for the society consumer.
///
/// # Errors
///
/// Returns [`SocietyError::Replay`] if an identity token is rejected.
pub fn replay_identity() -> Result<ArtifactIdentity, SocietyError> {
    let identity =
        |text: &str| Identity::new(text).map_err(|error| SocietyError::Replay(error.to_string()));
    Ok(ArtifactIdentity::new(
        identity(REPLAY_ENGINE)?,
        identity(REPLAY_RULESET)?,
        identity(REPLAY_SCHEMA)?,
        identity(REPLAY_PROFILE)?,
    ))
}

/// Builds the replay configuration used for society checkpoints.
///
/// # Errors
///
/// Returns [`SocietyError::Replay`] if the identity is invalid.
pub fn replay_config() -> Result<ReplayConfig, SocietyError> {
    Ok(ReplayConfig::new(
        replay_identity()?,
        DigestAlgorithm::Fnv1a64,
    ))
}

/// Captures `checkpoints` checkpoints along one uninterrupted run.
///
/// # Errors
///
/// Returns [`SocietyError`] when the consumer rejects state, capture fails or
/// advance overflows.
pub fn capture_checkpoints(
    seed: u64,
    policy: Policy,
    checkpoints: usize,
    stride: u32,
) -> Result<Vec<Envelope>, SocietyError> {
    let config = replay_config()?;
    let consumer = SocietyConsumer;
    let mut state = crate::model::initial_state(seed, policy);
    let mut envelopes = Vec::with_capacity(checkpoints);
    for _ in 0..checkpoints {
        for _ in 0..stride {
            advance_season(&mut state);
        }
        envelopes.push(config.capture(&consumer, &state)?);
    }
    Ok(envelopes)
}

/// Summary of the society replay continuity proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuitySummary {
    /// Checkpoints captured and compared.
    pub checkpoints: usize,
    /// Leading checkpoints that matched.
    pub matched: usize,
    /// Whether the post-restore tail agreed byte for byte.
    pub tail_matched: bool,
    /// Canonical envelope bytes digest of the last comparison checkpoint.
    pub final_envelope_digest: String,
}

/// Captures, persists, restores and compares an uninterrupted run against an
/// interrupted run restored from canonical envelope bytes at every checkpoint.
///
/// # Errors
///
/// Returns [`SocietyError::Replay`] when capture, encoding, restore,
/// comparison or tail continuation diverges.
pub fn verify_continuity(
    seed: u64,
    policy: Policy,
    checkpoints: usize,
    stride: u32,
) -> Result<ContinuitySummary, SocietyError> {
    if checkpoints == 0 {
        return Err(SocietyError::Replay(String::from(
            "continuity requires at least one checkpoint",
        )));
    }
    let config = replay_config()?;
    let consumer = SocietyConsumer;

    let mut uninterrupted = crate::model::initial_state(seed, policy);
    let mut expected_envelopes = Vec::with_capacity(checkpoints);
    let mut expected_states = Vec::with_capacity(checkpoints);
    for _ in 0..checkpoints {
        for _ in 0..stride {
            advance_season(&mut uninterrupted);
        }
        expected_states.push(encode_state(&uninterrupted));
        expected_envelopes.push(config.capture(&consumer, &uninterrupted)?);
    }

    let mut resumed = crate::model::initial_state(seed, policy);
    let mut resumed_envelopes = Vec::with_capacity(checkpoints);
    for (index, expected) in expected_envelopes.iter().enumerate() {
        for _ in 0..stride {
            advance_season(&mut resumed);
        }
        let captured = config.capture(&consumer, &resumed)?;
        let persisted = captured.encode();
        if persisted != expected.encode() {
            return Err(SocietyError::Replay(format!(
                "checkpoint {index}: persisted bytes differ from uninterrupted run"
            )));
        }
        let decoded = Envelope::decode(&persisted)
            .map_err(|error| SocietyError::Replay(format!("checkpoint {index}: {error}")))?;
        let restored = config.restore(&consumer, &decoded)?;
        if encode_state(&restored) != expected_states[index] {
            return Err(SocietyError::Replay(format!(
                "checkpoint {index}: restored state differs from uninterrupted state"
            )));
        }
        resumed = restored;
        resumed_envelopes.push(decoded);
    }

    let comparison: CheckpointComparison = sim_replay::compare_checkpoints(
        &expected_envelopes,
        &resumed_envelopes,
        ReplayEquivalence::NativeDeterministic,
        &ContinuityProbe,
    );
    if !comparison.is_equivalent() {
        return Err(SocietyError::Replay(format!(
            "continuity checkpoints diverged at {:?}",
            comparison.divergence
        )));
    }

    for _ in 0..TAIL_SEASONS {
        advance_season(&mut uninterrupted);
        advance_season(&mut resumed);
    }
    if encode_state(&uninterrupted) != encode_state(&resumed) {
        return Err(SocietyError::Replay(String::from(
            "post-restore tail continuation diverged",
        )));
    }

    let final_envelope = &resumed_envelopes[resumed_envelopes.len() - 1];
    let final_envelope_digest = DigestAlgorithm::Fnv1a64
        .hash(&final_envelope.encode())
        .to_hex();

    Ok(ContinuitySummary {
        checkpoints,
        matched: comparison.matched,
        tail_matched: true,
        final_envelope_digest: format!("fnv1a64:{final_envelope_digest}"),
    })
}

/// Subsystem probe labelling differing envelope views for society checkpoints.
#[derive(Debug, Clone, Copy, Default)]
pub struct ContinuityProbe;

impl sim_replay::SubsystemProbe for ContinuityProbe {
    fn probe(&self, left: &Envelope, right: &Envelope) -> Vec<&'static str> {
        let mut labels = Vec::new();
        if left.identity() != right.identity() {
            labels.push("identity");
        }
        if left.clock() != right.clock() {
            labels.push("season");
        }
        if left.rng_integrity() != right.rng_integrity() {
            labels.push("rng");
        }
        if left.pending_work_integrity() != right.pending_work_integrity() {
            labels.push("pending_work");
        }
        if left.payload_digest() != right.payload_digest() || left.payload() != right.payload() {
            labels.push("households");
        }
        labels
    }
}
