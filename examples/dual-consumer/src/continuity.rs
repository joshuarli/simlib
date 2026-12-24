//! Uninterrupted-versus-resumed replay continuity proof shared by both
//! consumers.

use std::fmt::Display;

use sim_replay::{
    CheckpointComparison, Envelope, FirstDivergence, ReplayConfig, ReplayConsumer,
    ReplayEquivalence, SubsystemProbe, compare_checkpoints,
};

use crate::{ConsumerError, SuiteError};

/// Number of extra advances made after the final checkpoint to compare tail
/// continuation.
const TAIL_ADVANCES: usize = 3;

/// Consumer-agnostic subsystem probe labelling differing envelope views.
#[derive(Debug, Clone, Copy, Default)]
pub struct ContinuityProbe;

impl SubsystemProbe for ContinuityProbe {
    fn probe(&self, left: &Envelope, right: &Envelope) -> Vec<&'static str> {
        let mut labels = Vec::new();
        if left.identity() != right.identity() {
            labels.push("identity");
        }
        if left.clock() != right.clock() {
            labels.push("clock");
        }
        if left.rng_integrity() != right.rng_integrity() {
            labels.push("rng");
        }
        if left.pending_work_integrity() != right.pending_work_integrity() {
            labels.push("pending_work");
        }
        if left.payload_digest() != right.payload_digest() || left.payload() != right.payload() {
            labels.push("payload");
        }
        labels
    }
}

/// Summary of one continuity proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContinuitySummary {
    /// Number of checkpoints captured and compared.
    pub checkpoints: usize,
    /// Number of matched checkpoints.
    pub matched: usize,
    /// Whether both continuations agreed after the extra tail advances.
    pub tail_matched: bool,
}

fn continuity_error(message: impl Display) -> SuiteError {
    SuiteError::Continuity(message.to_string())
}

/// Captures `checkpoints` checkpoints along an uninterrupted run and along an
/// interrupted run that is captured, encoded, decoded and restored at every
/// checkpoint, then compares the two checkpoint sequences and their tails.
///
/// The two runs start from independent `make` states. The resumed run persists
/// every checkpoint to canonical envelope bytes and restores from the decoded
/// bytes, so state continuity is proven across a real serialization boundary.
///
/// # Errors
///
/// Returns [`SuiteError::Continuity`] when capture, encoding, restore,
/// checkpoint comparison or tail continuation diverges or fails.
pub fn verify_continuity<C, M, A>(
    consumer: &C,
    config: &ReplayConfig,
    mut make: M,
    mut advance: A,
    checkpoints: usize,
) -> Result<ContinuitySummary, SuiteError>
where
    C: ReplayConsumer<Error = ConsumerError>,
    M: FnMut() -> Result<C::State, ConsumerError>,
    A: FnMut(&mut C::State) -> Result<(), ConsumerError>,
{
    if checkpoints == 0 {
        return Err(continuity_error(
            "continuity requires at least one checkpoint",
        ));
    }

    // Uninterrupted run.
    let mut state = make().map_err(continuity_error)?;
    let mut expected_envelopes: Vec<Envelope> = Vec::with_capacity(checkpoints);
    let mut expected_states: Vec<Vec<u8>> = Vec::with_capacity(checkpoints);
    for index in 0..checkpoints {
        advance(&mut state).map_err(continuity_error)?;
        let envelope = config.capture(consumer, &state).map_err(continuity_error)?;
        let encoded = consumer
            .encode_state(&state)
            .map_err(|error| continuity_error(format!("checkpoint {index}: {error}")))?;
        expected_states.push(encoded);
        expected_envelopes.push(envelope);
    }

    // Interrupted run: capture, persist to bytes, decode, restore, continue.
    let mut resumed = make().map_err(continuity_error)?;
    let mut resumed_envelopes: Vec<Envelope> = Vec::with_capacity(checkpoints);
    for (index, expected) in expected_envelopes.iter().enumerate() {
        advance(&mut resumed).map_err(continuity_error)?;
        let captured = config
            .capture(consumer, &resumed)
            .map_err(|error| continuity_error(format!("checkpoint {index}: {error}")))?;
        let persisted = captured.encode();
        if persisted != expected.encode() {
            return Err(continuity_error(format!(
                "checkpoint {index}: persisted envelope bytes differ from uninterrupted run"
            )));
        }
        let decoded = Envelope::decode(&persisted)
            .map_err(|error| continuity_error(format!("checkpoint {index}: {error}")))?;
        let restored = config
            .restore(consumer, &decoded)
            .map_err(|error| continuity_error(format!("checkpoint {index}: {error}")))?;
        let restored_bytes = consumer
            .encode_state(&restored)
            .map_err(|error| continuity_error(format!("checkpoint {index}: {error}")))?;
        if restored_bytes != expected_states[index] {
            return Err(continuity_error(format!(
                "checkpoint {index}: restored state differs from uninterrupted state"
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
    if !comparison.is_equivalent() {
        let divergence: Option<FirstDivergence> = comparison.divergence.clone();
        return Err(continuity_error(format!(
            "checkpoints diverged at {:?}",
            divergence
        )));
    }

    // Tail continuation after the final restored checkpoint.
    for _ in 0..TAIL_ADVANCES {
        advance(&mut state).map_err(continuity_error)?;
        advance(&mut resumed).map_err(continuity_error)?;
    }
    let uninterrupted_tail = consumer.encode_state(&state).map_err(continuity_error)?;
    let resumed_tail = consumer.encode_state(&resumed).map_err(continuity_error)?;
    if uninterrupted_tail != resumed_tail {
        return Err(continuity_error("post-restore tail continuation diverged"));
    }

    Ok(ContinuitySummary {
        checkpoints,
        matched: comparison.matched,
        tail_matched: true,
    })
}
