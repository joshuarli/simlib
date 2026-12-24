//! Replay checkpoints, continuity and first divergence for the spatial grid.
//!
//! The consumer encodes the authoritative grid state into canonical bytes,
//! exposes the tick as the replay clock, and reports canonical RNG and
//! pending-event views for envelope integrity. Checkpoints are captured,
//! persisted through canonical envelope bytes, decoded and restored, then
//! compared against an uninterrupted run with
//! [`sim_replay::compare_checkpoints`].

use sim_experiment::canonical::fnv1a64_digest;
use sim_replay::digest::DigestAlgorithm;
use sim_replay::identity::{ArtifactIdentity, Identity};
use sim_replay::{
    CheckpointComparison, DivergenceDetail, Envelope, ReplayConfig, ReplayConsumer,
    ReplayEquivalence, SubsystemProbe, compare_checkpoints,
};

use crate::SpatialError;
use crate::model::{
    Event, EventKey, GridState, ModelError, WeatherPolicy, decode_state, digest_state,
    encode_state, initial_state, perturb_state, step, validate_state,
};

/// Engine identity recorded in spatial replay artifacts.
pub const REPLAY_ENGINE: &str = "spatial-grid";
/// Ruleset identity recorded in spatial replay artifacts.
pub const REPLAY_RULESET: &str = "spatial-fire-v1";
/// Payload schema identity recorded in spatial replay artifacts.
pub const REPLAY_SCHEMA: &str = "spatial-state-v1";
/// Profile identity recorded in spatial replay artifacts.
pub const REPLAY_PROFILE: &str = "spatial-full-grid";

/// Seed of the replay continuity proof.
pub const CONTINUITY_SEED: u64 = 4_101;
/// Weather policy of the replay continuity proof.
pub const CONTINUITY_POLICY: WeatherPolicy = WeatherPolicy::Rain;
/// Number of checkpoints captured in the continuity proof.
pub const CONTINUITY_CHECKPOINTS: usize = 4;
/// Ticks advanced between consecutive continuity checkpoints.
pub const CHECKPOINT_STRIDE: u32 = 6;
/// Ticks advanced after the last continuity checkpoint.
pub const TAIL_TICKS: u32 = 6;

/// Seed of the first-divergence demonstration.
pub const DIVERGENCE_SEED: u64 = 4_107;
/// Weather policy of the first-divergence demonstration.
pub const DIVERGENCE_POLICY: WeatherPolicy = WeatherPolicy::Rain;
/// Number of checkpoints captured in the first-divergence demonstration.
pub const DIVERGENCE_CHECKPOINTS: usize = 4;
/// Ticks advanced between consecutive divergence checkpoints.
pub const DIVERGENCE_STRIDE: u32 = 6;
/// Checkpoint index after which the right-hand run is perturbed.
pub const DIVERGENCE_PERTURB_AFTER: usize = 1;

/// Spatial replay consumer implementing [`ReplayConsumer`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SpatialConsumer;

impl ReplayConsumer for SpatialConsumer {
    type State = GridState;
    type Error = ModelError;

    fn encode_state(&self, state: &Self::State) -> Result<Vec<u8>, Self::Error> {
        encode_state(state)
    }

    fn decode_state(&self, payload: &[u8]) -> Result<Self::State, Self::Error> {
        decode_state(payload)
    }

    fn clock(&self, state: &Self::State) -> u64 {
        u64::from(state.tick)
    }

    fn rng_state_bytes(&self, state: &Self::State) -> Vec<u8> {
        let mut out = Vec::with_capacity(16);
        out.extend_from_slice(&state.rng.raw_state().to_le_bytes());
        out.extend_from_slice(&state.rng.draws().to_le_bytes());
        out
    }

    fn pending_work_bytes(&self, state: &Self::State) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&state.queue.next_sequence().to_le_bytes());
        let entries: Vec<(EventKey, u64, Event)> = state
            .queue
            .iter_canonical()
            .map(|(key, sequence, event)| (*key, sequence.value(), *event))
            .collect();
        let count = u64::try_from(entries.len()).unwrap_or(0);
        out.extend_from_slice(&count.to_le_bytes());
        for (key, sequence, event) in entries {
            out.extend_from_slice(&key.tick.to_le_bytes());
            out.push(key.phase);
            out.extend_from_slice(&sequence.to_le_bytes());
            push_event(&mut out, event);
        }
        out
    }

    fn validate_state(&self, state: &Self::State) -> Result<(), Self::Error> {
        validate_state(state)
    }
}

fn push_event(out: &mut Vec<u8>, event: Event) {
    match event {
        Event::Rain { tile, water } => {
            out.push(0);
            out.extend_from_slice(&tile.to_le_bytes());
            out.extend_from_slice(&water.to_le_bytes());
        }
        Event::Ignite { tile } => {
            out.push(1);
            out.extend_from_slice(&tile.to_le_bytes());
        }
        Event::Spread { from, to } => {
            out.push(2);
            out.extend_from_slice(&from.to_le_bytes());
            out.extend_from_slice(&to.to_le_bytes());
        }
    }
}

/// Builds the replay identity for the spatial consumer.
///
/// # Errors
///
/// Returns [`SpatialError::Replay`] if an identity token is rejected.
pub fn replay_identity() -> Result<ArtifactIdentity, SpatialError> {
    let identity =
        |text: &str| Identity::new(text).map_err(|error| SpatialError::Replay(error.to_string()));
    Ok(ArtifactIdentity::new(
        identity(REPLAY_ENGINE)?,
        identity(REPLAY_RULESET)?,
        identity(REPLAY_SCHEMA)?,
        identity(REPLAY_PROFILE)?,
    ))
}

/// Builds the replay configuration used for spatial checkpoints.
///
/// # Errors
///
/// Returns [`SpatialError::Replay`] if an identity token is rejected.
pub fn replay_config() -> Result<ReplayConfig, SpatialError> {
    Ok(ReplayConfig::new(
        replay_identity()?,
        DigestAlgorithm::Fnv1a64,
    ))
}

/// Returns the FNV-1a 64 digest of an envelope's canonical bytes.
#[must_use]
pub fn envelope_digest(envelope: &Envelope) -> String {
    fnv1a64_digest(&envelope.encode())
}

/// Captures `checkpoints` checkpoints along one uninterrupted run.
///
/// # Errors
///
/// Returns [`SpatialError`] when initialization, stepping or capture fails.
pub fn capture_checkpoints(
    seed: u64,
    policy: WeatherPolicy,
    checkpoints: usize,
    stride: u32,
) -> Result<Vec<Envelope>, SpatialError> {
    let config = replay_config()?;
    let consumer = SpatialConsumer;
    let mut state = initial_state(seed, policy)?;
    let mut counters = crate::model::WorkCounters::default();
    let mut envelopes = Vec::with_capacity(checkpoints);
    for _ in 0..checkpoints {
        for _ in 0..stride {
            step(&mut state, &mut counters)?;
        }
        envelopes.push(config.capture(&consumer, &state)?);
    }
    Ok(envelopes)
}

/// Consumer probe that labels differing spatial subsystems in stable order.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpatialProbe;

impl SubsystemProbe for SpatialProbe {
    fn probe(&self, left: &Envelope, right: &Envelope) -> Vec<&'static str> {
        let mut labels = Vec::new();
        if left.identity() != right.identity() {
            labels.push("identity");
        }
        if left.clock() != right.clock() {
            labels.push("clock");
        }
        if left.digest_algorithm() == right.digest_algorithm() {
            if left.rng_integrity() != right.rng_integrity() {
                labels.push("randomness");
            }
            if left.pending_work_integrity() != right.pending_work_integrity() {
                labels.push("queue");
            }
        }
        if left.payload() != right.payload() {
            labels.push("tiles");
        }
        labels
    }
}

/// Stable identifier of one [`DivergenceDetail`] variant.
#[must_use]
pub fn detail_kind(detail: &DivergenceDetail) -> &'static str {
    match detail {
        DivergenceDetail::MissingCheckpoint { .. } => "missing_checkpoint",
        DivergenceDetail::Identity { .. } => "identity",
        DivergenceDetail::Clock { .. } => "clock",
        DivergenceDetail::Integrity { field, .. } => match field {
            sim_replay::IntegrityField::Rng => "rng_integrity",
            sim_replay::IntegrityField::PendingWork => "pending_work_integrity",
        },
        DivergenceDetail::Payload { .. } => "payload",
    }
}

fn detail_kinds(comparison: &CheckpointComparison) -> Vec<&'static str> {
    comparison
        .divergence
        .as_ref()
        .map(|divergence| divergence.details.iter().map(detail_kind).collect())
        .unwrap_or_default()
}

fn divergence_labels(comparison: &CheckpointComparison) -> Vec<&'static str> {
    comparison
        .divergence
        .as_ref()
        .map(|divergence| divergence.labels.clone())
        .unwrap_or_default()
}

/// Summary of the uninterrupted-versus-restored continuity proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuitySummary {
    /// Seed exercised by the proof.
    pub seed: u64,
    /// Weather policy exercised by the proof.
    pub policy: WeatherPolicy,
    /// Number of checkpoints captured along the uninterrupted run.
    pub checkpoints: usize,
    /// Ticks between consecutive checkpoints.
    pub stride: u32,
    /// Total ticks in the uninterrupted run.
    pub total_ticks: u32,
    /// FNV-1a 64 digests of the uninterrupted checkpoints in order.
    pub checkpoint_digests: Vec<String>,
    /// Number of checkpoints restored and advanced to a matching tail.
    pub restored_ok: usize,
    /// Whether every restored clock matched its envelope clock.
    pub clocks_match: bool,
    /// Whether every restored tail matched the uninterrupted state digest.
    pub tail_matched: bool,
    /// Total suffix checkpoints compared across all restores.
    pub compared_checkpoints: usize,
    /// Total suffix checkpoints that matched across all restores.
    pub matched_checkpoints: usize,
    /// Whether every suffix comparison reported equivalence.
    pub equivalent: bool,
    /// Digest of the uninterrupted final state.
    pub final_state_digest: String,
}

/// Summary of one ordered checkpoint comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DivergenceSummary {
    /// Seed exercised by the comparison.
    pub seed: u64,
    /// Weather policy exercised by the comparison.
    pub policy: WeatherPolicy,
    /// Number of checkpoints on each side.
    pub checkpoints: usize,
    /// Ticks between consecutive checkpoints.
    pub stride: u32,
    /// Equivalence claim evaluated by the comparison.
    pub equivalence: &'static str,
    /// Number of leading checkpoints that matched.
    pub matched: usize,
    /// Total checkpoints in the left sequence.
    pub left_len: usize,
    /// Total checkpoints in the right sequence.
    pub right_len: usize,
    /// Index of the first diverging checkpoint, if any.
    pub divergence_checkpoint: Option<usize>,
    /// Stable identifiers of the detected differences.
    pub detail_kinds: Vec<&'static str>,
    /// Consumer subsystem labels reported by the probe.
    pub labels: Vec<&'static str>,
    /// Whether the sequences matched under the selected equivalence.
    pub equivalent: bool,
    /// FNV-1a 64 digests of the left checkpoints in order.
    pub left_digests: Vec<String>,
    /// FNV-1a 64 digests of the right checkpoints in order.
    pub right_digests: Vec<String>,
}

/// Verifies that restoring any captured checkpoint and continuing reaches the
/// same checkpoints and final state as the uninterrupted run.
///
/// # Errors
///
/// Returns [`SpatialError`] when initialization, stepping, capture or restore
/// fails, or when a restored clock disagrees with its envelope.
pub fn verify_continuity() -> Result<ContinuitySummary, SpatialError> {
    let config = replay_config()?;
    let consumer = SpatialConsumer;
    let total_ticks = u32::try_from(CONTINUITY_CHECKPOINTS)
        .map_err(|_| SpatialError::CheckFailed(String::from("checkpoint count overflow")))?
        .checked_mul(CHECKPOINT_STRIDE)
        .and_then(|ticks| ticks.checked_add(TAIL_TICKS))
        .ok_or_else(|| SpatialError::CheckFailed(String::from("total tick overflow")))?;

    let mut state = initial_state(CONTINUITY_SEED, CONTINUITY_POLICY)?;
    let mut counters = crate::model::WorkCounters::default();
    let mut straight = Vec::with_capacity(CONTINUITY_CHECKPOINTS);
    for _ in 0..CONTINUITY_CHECKPOINTS {
        for _ in 0..CHECKPOINT_STRIDE {
            step(&mut state, &mut counters)?;
        }
        straight.push(config.capture(&consumer, &state)?);
    }
    while state.tick < total_ticks {
        step(&mut state, &mut counters)?;
    }
    let final_state_digest = digest_state(&state)?;

    let mut restored_ok = 0usize;
    let mut clocks_match = true;
    let mut tail_matched = true;
    let mut compared_checkpoints = 0usize;
    let mut matched_checkpoints = 0usize;
    let mut equivalent = true;

    for (index, envelope) in straight.iter().enumerate() {
        let expected_clock = u64::try_from(index + 1)
            .ok()
            .map(|count| count * u64::from(CHECKPOINT_STRIDE))
            .ok_or_else(|| SpatialError::CheckFailed(String::from("clock overflow")))?;
        if envelope.clock() != expected_clock {
            return Err(SpatialError::CheckFailed(format!(
                "uninterrupted checkpoint {index} clock {} != expected {expected_clock}",
                envelope.clock()
            )));
        }
        let mut restored = config
            .restore(&consumer, envelope)
            .map_err(|error| SpatialError::Replay(error.to_string()))?;
        if consumer.clock(&restored) != envelope.clock() {
            clocks_match = false;
        }
        let mut restored_counters = crate::model::WorkCounters::default();
        let mut replayed = Vec::new();
        while restored.tick < total_ticks {
            step(&mut restored, &mut restored_counters)?;
            let tick = restored.tick;
            if tick % CHECKPOINT_STRIDE == 0 {
                let ordinal = usize::try_from(tick / CHECKPOINT_STRIDE)
                    .map_err(|_| SpatialError::CheckFailed(String::from("tick overflow")))?;
                if ordinal > index + 1 && ordinal <= CONTINUITY_CHECKPOINTS {
                    replayed.push(config.capture(&consumer, &restored)?);
                }
            }
        }
        let expected = &straight[index + 1..];
        let comparison = compare_checkpoints(
            expected,
            &replayed,
            ReplayEquivalence::NativeDeterministic,
            &SpatialProbe,
        );
        compared_checkpoints += expected.len();
        matched_checkpoints += comparison.matched;
        equivalent = equivalent && comparison.is_equivalent();
        let tail_ok = digest_state(&restored)? == final_state_digest;
        if !tail_ok {
            tail_matched = false;
        }
        if comparison.is_equivalent() && tail_ok {
            restored_ok += 1;
        }
    }

    Ok(ContinuitySummary {
        seed: CONTINUITY_SEED,
        policy: CONTINUITY_POLICY,
        checkpoints: CONTINUITY_CHECKPOINTS,
        stride: CHECKPOINT_STRIDE,
        total_ticks,
        checkpoint_digests: straight.iter().map(envelope_digest).collect(),
        restored_ok,
        clocks_match,
        tail_matched,
        compared_checkpoints,
        matched_checkpoints,
        equivalent,
        final_state_digest,
    })
}

/// Captures left and right checkpoint sequences where the right run is
/// perturbed once at [`DIVERGENCE_PERTURB_AFTER`] and returns both sides.
fn divergence_sequences() -> Result<(Vec<Envelope>, Vec<Envelope>), SpatialError> {
    let config = replay_config()?;
    let consumer = SpatialConsumer;

    let mut left_state = initial_state(DIVERGENCE_SEED, DIVERGENCE_POLICY)?;
    let mut left_counters = crate::model::WorkCounters::default();
    let mut left = Vec::with_capacity(DIVERGENCE_CHECKPOINTS);
    for _ in 0..DIVERGENCE_CHECKPOINTS {
        for _ in 0..DIVERGENCE_STRIDE {
            step(&mut left_state, &mut left_counters)?;
        }
        left.push(config.capture(&consumer, &left_state)?);
    }

    let mut right_state = initial_state(DIVERGENCE_SEED, DIVERGENCE_POLICY)?;
    let mut right_counters = crate::model::WorkCounters::default();
    let mut right = Vec::with_capacity(DIVERGENCE_CHECKPOINTS);
    for index in 0..DIVERGENCE_CHECKPOINTS {
        for _ in 0..DIVERGENCE_STRIDE {
            step(&mut right_state, &mut right_counters)?;
        }
        right.push(config.capture(&consumer, &right_state)?);
        if index == DIVERGENCE_PERTURB_AFTER {
            perturb_state(&mut right_state)?;
        }
    }
    Ok((left, right))
}

fn summarize_comparison(
    left: &[Envelope],
    right: &[Envelope],
    seed: u64,
    policy: WeatherPolicy,
    stride: u32,
    comparison: &CheckpointComparison,
) -> DivergenceSummary {
    DivergenceSummary {
        seed,
        policy,
        checkpoints: left.len(),
        stride,
        equivalence: comparison.equivalence.id(),
        matched: comparison.matched,
        left_len: comparison.left_len,
        right_len: comparison.right_len,
        divergence_checkpoint: comparison
            .divergence
            .as_ref()
            .map(|divergence| divergence.checkpoint),
        detail_kinds: detail_kinds(comparison),
        labels: divergence_labels(comparison),
        equivalent: comparison.is_equivalent(),
        left_digests: left.iter().map(envelope_digest).collect(),
        right_digests: right.iter().map(envelope_digest).collect(),
    }
}

/// Runs the first-divergence demonstration for the spatial grid.
///
/// # Errors
///
/// Returns [`SpatialError`] when capture, perturbation or stepping fails.
pub fn first_divergence() -> Result<DivergenceSummary, SpatialError> {
    let (left, right) = divergence_sequences()?;
    let comparison = compare_checkpoints(
        &left,
        &right,
        ReplayEquivalence::NativeDeterministic,
        &SpatialProbe,
    );
    Ok(summarize_comparison(
        &left,
        &right,
        DIVERGENCE_SEED,
        DIVERGENCE_POLICY,
        DIVERGENCE_STRIDE,
        &comparison,
    ))
}

/// Compares a four-checkpoint run against its three-checkpoint prefix to
/// demonstrate missing-checkpoint attribution.
///
/// # Errors
///
/// Returns [`SpatialError`] when checkpoint capture fails.
pub fn prefix_divergence() -> Result<DivergenceSummary, SpatialError> {
    let left = capture_checkpoints(
        DIVERGENCE_SEED,
        DIVERGENCE_POLICY,
        DIVERGENCE_CHECKPOINTS,
        DIVERGENCE_STRIDE,
    )?;
    let right = left[..DIVERGENCE_CHECKPOINTS - 1].to_vec();
    let comparison = compare_checkpoints(
        &left,
        &right,
        ReplayEquivalence::NativeDeterministic,
        &SpatialProbe,
    );
    Ok(summarize_comparison(
        &left,
        &right,
        DIVERGENCE_SEED,
        DIVERGENCE_POLICY,
        DIVERGENCE_STRIDE,
        &comparison,
    ))
}
