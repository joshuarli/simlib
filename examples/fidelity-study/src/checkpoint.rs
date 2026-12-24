//! Replay checkpoint hooks and continuity proofs for both synthetic economy
//! models.
//!
//! The synthetic agent economy shares one checkpoint library across the exact
//! per-agent reference model and the two-cohort aggregate model. Each model
//! implements [`sim_replay::ReplayConsumer`]; checkpoints are sealed, encoded,
//! decoded, restored and compared against an uninterrupted run with
//! [`sim_replay::compare_checkpoints`].

use sim_replay::digest::DigestAlgorithm;
use sim_replay::identity::{ArtifactIdentity, Identity};
use sim_replay::{
    CheckpointComparison, DivergenceDetail, Envelope, ReplayConfig, ReplayConsumer,
    ReplayEquivalence, SubsystemProbe, compare_checkpoints,
};

use crate::StudyError;
use crate::model::{CohortConfig, CohortState, HORIZON_TICKS, ReferenceState, ScenarioClass};

/// Engine identity recorded for reference-model replay artifacts.
pub const REPLAY_ENGINE_REFERENCE: &str = "synthetic-economy-reference";
/// Engine identity recorded for cohort-model replay artifacts.
pub const REPLAY_ENGINE_COHORT: &str = "synthetic-economy-cohort";
/// Ruleset identity recorded in replay artifacts.
pub const REPLAY_RULESET: &str = "synthetic-economy-rules";
/// Payload schema identity recorded for reference-model replay artifacts.
pub const REPLAY_SCHEMA_REFERENCE: &str = "synthetic-economy-reference-state-v1";
/// Payload schema identity recorded for cohort-model replay artifacts.
pub const REPLAY_SCHEMA_COHORT: &str = "synthetic-economy-cohort-state-v1";
/// Profile identity recorded for reference-model replay artifacts.
pub const REPLAY_PROFILE_REFERENCE: &str = "full-population-8-agents";
/// Profile identity recorded for cohort-model replay artifacts.
pub const REPLAY_PROFILE_COHORT: &str = "two-cohort-aggregate";

/// Ticks advanced between consecutive continuity checkpoints.
pub const CHECKPOINT_STRIDE: usize = 2;

/// Number of checkpoints captured per continuity run.
pub const CONTINUITY_CHECKPOINTS: usize = HORIZON_TICKS / CHECKPOINT_STRIDE;

/// Ticks advanced after the last restored checkpoint to compare the tail.
pub const TAIL_TICKS: usize = 3;

/// Seed used by the deliberate reference-versus-cohort divergence demo.
pub const DIVERGENCE_SEED: u64 = 3801;

/// Number of checkpoints compared in the divergence demo.
pub const DIVERGENCE_CHECKPOINTS: usize = 3;

/// Replay consumer for the exact per-agent reference state.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReferenceReplay;

impl ReplayConsumer for ReferenceReplay {
    type State = ReferenceState;
    type Error = crate::model::EconomyError;

    fn encode_state(&self, state: &Self::State) -> Result<Vec<u8>, Self::Error> {
        Ok(state.encode())
    }

    fn decode_state(&self, payload: &[u8]) -> Result<Self::State, Self::Error> {
        ReferenceState::decode(payload)
    }

    fn clock(&self, state: &Self::State) -> u64 {
        state.tick
    }

    fn rng_state_bytes(&self, state: &Self::State) -> Vec<u8> {
        state.rng_state.to_le_bytes().to_vec()
    }

    fn pending_work_bytes(&self, _state: &Self::State) -> Vec<u8> {
        Vec::new()
    }

    fn validate_state(&self, state: &Self::State) -> Result<(), Self::Error> {
        state.validate()
    }
}

/// Replay consumer for the two-cohort aggregate state.
#[derive(Debug, Clone, Copy, Default)]
pub struct CohortReplay;

impl ReplayConsumer for CohortReplay {
    type State = CohortState;
    type Error = crate::model::EconomyError;

    fn encode_state(&self, state: &Self::State) -> Result<Vec<u8>, Self::Error> {
        Ok(state.encode())
    }

    fn decode_state(&self, payload: &[u8]) -> Result<Self::State, Self::Error> {
        CohortState::decode(payload)
    }

    fn clock(&self, state: &Self::State) -> u64 {
        state.tick
    }

    fn rng_state_bytes(&self, state: &Self::State) -> Vec<u8> {
        state.rng_state.to_le_bytes().to_vec()
    }

    fn pending_work_bytes(&self, _state: &Self::State) -> Vec<u8> {
        Vec::new()
    }

    fn validate_state(&self, state: &Self::State) -> Result<(), Self::Error> {
        state.validate()
    }
}

fn replay_identity(
    engine: &str,
    schema: &str,
    profile: &str,
) -> Result<ArtifactIdentity, StudyError> {
    let identity = |text: &str| {
        Identity::new(text).map_err(|error| StudyError::Replay(format!("identity failed: {error}")))
    };
    Ok(ArtifactIdentity::new(
        identity(engine)?,
        identity(REPLAY_RULESET)?,
        identity(schema)?,
        identity(profile)?,
    ))
}

/// Builds the replay configuration for reference-model checkpoints.
///
/// # Errors
///
/// Returns [`StudyError::Replay`] when an identity token is rejected.
pub fn reference_replay_config() -> Result<ReplayConfig, StudyError> {
    Ok(ReplayConfig::new(
        replay_identity(
            REPLAY_ENGINE_REFERENCE,
            REPLAY_SCHEMA_REFERENCE,
            REPLAY_PROFILE_REFERENCE,
        )?,
        DigestAlgorithm::Fnv1a64,
    ))
}

/// Builds the replay configuration for cohort-model checkpoints.
///
/// # Errors
///
/// Returns [`StudyError::Replay`] when an identity token is rejected.
pub fn cohort_replay_config() -> Result<ReplayConfig, StudyError> {
    Ok(ReplayConfig::new(
        replay_identity(
            REPLAY_ENGINE_COHORT,
            REPLAY_SCHEMA_COHORT,
            REPLAY_PROFILE_COHORT,
        )?,
        DigestAlgorithm::Fnv1a64,
    ))
}

/// Subsystem probe labelling differing envelope views for economy checkpoints.
#[derive(Debug, Clone, Copy, Default)]
pub struct ContinuityProbe;

impl SubsystemProbe for ContinuityProbe {
    fn probe(&self, left: &Envelope, right: &Envelope) -> Vec<&'static str> {
        let mut labels = Vec::new();
        if left.identity() != right.identity() {
            labels.push("identity");
        }
        if left.clock() != right.clock() {
            labels.push("tick");
        }
        if left.rng_integrity() != right.rng_integrity() {
            labels.push("rng");
        }
        if left.pending_work_integrity() != right.pending_work_integrity() {
            labels.push("pending_work");
        }
        if left.payload_digest() != right.payload_digest() || left.payload() != right.payload() {
            labels.push("state");
        }
        labels
    }
}

/// Summary of the shared checkpoint continuity proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuitySummary {
    /// Seed units exercised across both scenario classes and splits.
    pub seeds: usize,
    /// Model/arm runs replayed against uninterrupted runs.
    pub runs: usize,
    /// Checkpoints captured, persisted, restored and compared.
    pub checkpoints: usize,
    /// Leading checkpoints that matched.
    pub matched: usize,
    /// Whether every post-restore tail agreed byte for byte.
    pub tail_matched: bool,
    /// Canonical envelope digest of the last comparison checkpoint.
    pub final_envelope_digest: String,
}

fn advance_reference(state: &mut ReferenceState) {
    for _ in 0..CHECKPOINT_STRIDE {
        state.advance_tick();
    }
}

fn advance_cohort(state: &mut CohortState) {
    for _ in 0..CHECKPOINT_STRIDE {
        state.advance_tick();
    }
}

fn verify_reference_run(
    class: ScenarioClass,
    seed: u64,
    treat: bool,
) -> Result<(usize, usize, String), StudyError> {
    let config = reference_replay_config()?;
    let consumer = ReferenceReplay;
    let mut uninterrupted = ReferenceState::initial(class, seed, treat);
    let mut expected_envelopes = Vec::with_capacity(CONTINUITY_CHECKPOINTS);
    let mut expected_bytes = Vec::with_capacity(CONTINUITY_CHECKPOINTS);
    let mut expected_states = Vec::with_capacity(CONTINUITY_CHECKPOINTS);
    for _ in 0..CONTINUITY_CHECKPOINTS {
        advance_reference(&mut uninterrupted);
        expected_bytes.push(uninterrupted.encode());
        expected_states.push(uninterrupted.clone());
        expected_envelopes.push(
            config.capture(&consumer, &uninterrupted).map_err(|error| {
                StudyError::Replay(format!("reference capture failed: {error}"))
            })?,
        );
    }

    let mut resumed = ReferenceState::initial(class, seed, treat);
    let mut resumed_envelopes = Vec::with_capacity(CONTINUITY_CHECKPOINTS);
    for (index, expected) in expected_envelopes.iter().enumerate() {
        advance_reference(&mut resumed);
        let captured = config
            .capture(&consumer, &resumed)
            .map_err(|error| StudyError::Replay(format!("reference capture failed: {error}")))?;
        let persisted = captured.encode();
        if persisted != expected.encode() {
            return Err(StudyError::Replay(format!(
                "reference checkpoint {index} persisted bytes differ from uninterrupted run"
            )));
        }
        let decoded = Envelope::decode(&persisted).map_err(|error| {
            StudyError::Replay(format!(
                "reference checkpoint {index} decode failed: {error}"
            ))
        })?;
        let restored = config.restore(&consumer, &decoded).map_err(|error| {
            StudyError::Replay(format!(
                "reference checkpoint {index} restore failed: {error}"
            ))
        })?;
        if restored.encode() != expected_bytes[index] {
            return Err(StudyError::Replay(format!(
                "reference checkpoint {index} restored state differs from uninterrupted state"
            )));
        }
        resumed = restored;
        resumed_envelopes.push(decoded);
    }

    let comparison: CheckpointComparison = compare_checkpoints(
        &expected_envelopes,
        &resumed_envelopes,
        ReplayEquivalence::NativeDeterministic,
        &ContinuityProbe,
    );
    if !comparison.is_equivalent() || comparison.matched != CONTINUITY_CHECKPOINTS {
        return Err(StudyError::Replay(format!(
            "reference continuity checkpoints diverged at {:?}",
            comparison.divergence
        )));
    }

    let mut tail_expected = expected_states.last().cloned().ok_or_else(|| {
        StudyError::Replay(String::from("reference continuity had no checkpoints"))
    })?;
    let mut tail_resumed = resumed;
    for _ in 0..TAIL_TICKS {
        tail_expected.advance_tick();
        tail_resumed.advance_tick();
    }
    if tail_expected.encode() != tail_resumed.encode() {
        return Err(StudyError::Replay(String::from(
            "reference post-restore tail continuation diverged",
        )));
    }

    let final_envelope = resumed_envelopes
        .last()
        .ok_or_else(|| StudyError::Replay(String::from("reference continuity had no envelopes")))?;
    let digest = DigestAlgorithm::Fnv1a64
        .hash(&final_envelope.encode())
        .to_hex();
    Ok((
        comparison.matched,
        CONTINUITY_CHECKPOINTS,
        format!("fnv1a64:{digest}"),
    ))
}

fn verify_cohort_run(
    class: ScenarioClass,
    seed: u64,
    treat: bool,
) -> Result<(usize, usize, String), StudyError> {
    let config = cohort_replay_config()?;
    let consumer = CohortReplay;
    let mut uninterrupted = CohortState::initial(class, seed, treat, CohortConfig::default());
    let mut expected_envelopes = Vec::with_capacity(CONTINUITY_CHECKPOINTS);
    let mut expected_bytes = Vec::with_capacity(CONTINUITY_CHECKPOINTS);
    let mut expected_states = Vec::with_capacity(CONTINUITY_CHECKPOINTS);
    for _ in 0..CONTINUITY_CHECKPOINTS {
        advance_cohort(&mut uninterrupted);
        expected_bytes.push(uninterrupted.encode());
        expected_states.push(uninterrupted.clone());
        expected_envelopes.push(
            config
                .capture(&consumer, &uninterrupted)
                .map_err(|error| StudyError::Replay(format!("cohort capture failed: {error}")))?,
        );
    }

    let mut resumed = CohortState::initial(class, seed, treat, CohortConfig::default());
    let mut resumed_envelopes = Vec::with_capacity(CONTINUITY_CHECKPOINTS);
    for (index, expected) in expected_envelopes.iter().enumerate() {
        advance_cohort(&mut resumed);
        let captured = config
            .capture(&consumer, &resumed)
            .map_err(|error| StudyError::Replay(format!("cohort capture failed: {error}")))?;
        let persisted = captured.encode();
        if persisted != expected.encode() {
            return Err(StudyError::Replay(format!(
                "cohort checkpoint {index} persisted bytes differ from uninterrupted run"
            )));
        }
        let decoded = Envelope::decode(&persisted).map_err(|error| {
            StudyError::Replay(format!("cohort checkpoint {index} decode failed: {error}"))
        })?;
        let restored = config.restore(&consumer, &decoded).map_err(|error| {
            StudyError::Replay(format!("cohort checkpoint {index} restore failed: {error}"))
        })?;
        if restored.encode() != expected_bytes[index] {
            return Err(StudyError::Replay(format!(
                "cohort checkpoint {index} restored state differs from uninterrupted state"
            )));
        }
        resumed = restored;
        resumed_envelopes.push(decoded);
    }

    let comparison: CheckpointComparison = compare_checkpoints(
        &expected_envelopes,
        &resumed_envelopes,
        ReplayEquivalence::NativeDeterministic,
        &ContinuityProbe,
    );
    if !comparison.is_equivalent() || comparison.matched != CONTINUITY_CHECKPOINTS {
        return Err(StudyError::Replay(format!(
            "cohort continuity checkpoints diverged at {:?}",
            comparison.divergence
        )));
    }

    let mut tail_expected = expected_states
        .last()
        .cloned()
        .ok_or_else(|| StudyError::Replay(String::from("cohort continuity had no checkpoints")))?;
    let mut tail_resumed = resumed;
    for _ in 0..TAIL_TICKS {
        tail_expected.advance_tick();
        tail_resumed.advance_tick();
    }
    if tail_expected.encode() != tail_resumed.encode() {
        return Err(StudyError::Replay(String::from(
            "cohort post-restore tail continuation diverged",
        )));
    }

    let final_envelope = resumed_envelopes
        .last()
        .ok_or_else(|| StudyError::Replay(String::from("cohort continuity had no envelopes")))?;
    let digest = DigestAlgorithm::Fnv1a64
        .hash(&final_envelope.encode())
        .to_hex();
    Ok((
        comparison.matched,
        CONTINUITY_CHECKPOINTS,
        format!("fnv1a64:{digest}"),
    ))
}

/// Captures, persists, restores and compares uninterrupted runs against
/// interrupted runs restored from canonical envelope bytes at every
/// checkpoint for both models and both treatment arms over `seeds`.
///
/// # Errors
///
/// Returns [`StudyError::Replay`] when capture, encode, decode, restore,
/// comparison or tail continuation diverges.
pub fn verify_continuity(seeds: &[(ScenarioClass, u64)]) -> Result<ContinuitySummary, StudyError> {
    if seeds.is_empty() {
        return Err(StudyError::Replay(String::from(
            "continuity requires at least one seed",
        )));
    }
    let mut runs = 0_usize;
    let mut checkpoints = 0_usize;
    let mut matched = 0_usize;
    let mut final_digest = String::new();
    for &(class, seed) in seeds {
        for treat in [false, true] {
            let (run_matched, run_checkpoints, _digest) = verify_reference_run(class, seed, treat)?;
            matched += run_matched;
            checkpoints += run_checkpoints;
            runs += 1;

            let (run_matched, run_checkpoints, digest) = verify_cohort_run(class, seed, treat)?;
            matched += run_matched;
            checkpoints += run_checkpoints;
            final_digest = digest;
            runs += 1;
        }
    }
    if matched != checkpoints {
        return Err(StudyError::Replay(format!(
            "continuity matched {matched} of {checkpoints} checkpoints"
        )));
    }
    Ok(ContinuitySummary {
        seeds: seeds.len(),
        runs,
        checkpoints,
        matched,
        tail_matched: true,
        final_envelope_digest: final_digest,
    })
}

/// Summary of the deliberate reference-versus-cohort divergence demonstration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DivergenceSummary {
    /// Zero-based index of the first diverging checkpoint.
    pub checkpoint: usize,
    /// Subsystem labels reported by the probe.
    pub labels: Vec<&'static str>,
    /// Divergence detail kinds in stable order.
    pub detail_kinds: Vec<&'static str>,
}

fn detail_kind(detail: &DivergenceDetail) -> &'static str {
    match detail {
        DivergenceDetail::MissingCheckpoint { .. } => "missing_checkpoint",
        DivergenceDetail::Identity { .. } => "identity",
        DivergenceDetail::Clock { .. } => "clock",
        DivergenceDetail::Integrity { .. } => "integrity",
        DivergenceDetail::Payload { .. } => "payload",
    }
}

/// Compares reference-model and cohort-model checkpoints for one fixed
/// synthetic scenario and returns the first divergence and labels.
///
/// # Errors
///
/// Returns [`StudyError::Replay`] when capturing fails or the two models do
/// not diverge as expected.
pub fn first_divergence_demo() -> Result<DivergenceSummary, StudyError> {
    let reference_config = reference_replay_config()?;
    let cohort_config = cohort_replay_config()?;
    let mut reference = ReferenceState::initial(ScenarioClass::Scarce, DIVERGENCE_SEED, false);
    let mut cohort = CohortState::initial(
        ScenarioClass::Scarce,
        DIVERGENCE_SEED,
        false,
        CohortConfig::default(),
    );
    let mut reference_envelopes = Vec::with_capacity(DIVERGENCE_CHECKPOINTS);
    let mut cohort_envelopes = Vec::with_capacity(DIVERGENCE_CHECKPOINTS);
    for _ in 0..DIVERGENCE_CHECKPOINTS {
        for _ in 0..CHECKPOINT_STRIDE {
            reference.advance_tick();
            cohort.advance_tick();
        }
        reference_envelopes.push(
            reference_config
                .capture(&ReferenceReplay, &reference)
                .map_err(|error| StudyError::Replay(format!("capture failed: {error}")))?,
        );
        cohort_envelopes.push(
            cohort_config
                .capture(&CohortReplay, &cohort)
                .map_err(|error| StudyError::Replay(format!("capture failed: {error}")))?,
        );
    }
    let comparison = compare_checkpoints(
        &reference_envelopes,
        &cohort_envelopes,
        ReplayEquivalence::ModelReference,
        &ContinuityProbe,
    );
    let divergence = comparison.divergence.ok_or_else(|| {
        StudyError::Replay(String::from(
            "reference and cohort checkpoints unexpectedly matched",
        ))
    })?;
    let detail_kinds = divergence
        .details
        .iter()
        .map(detail_kind)
        .collect::<Vec<_>>();
    Ok(DivergenceSummary {
        checkpoint: divergence.checkpoint,
        labels: divergence.labels,
        detail_kinds,
    })
}
