//! Continuation-vs-uninterrupted equivalence at twelve checkpoints and
//! first-divergence attribution through consumer probes.

mod common;

use std::fs;

use common::{
    ConsumerError, SimState, SyntheticConsumer, TestDir, initial_state, make_identity,
    native_config, native_identity, probe_differences, run_ticks,
};
use sim_replay::{
    CheckpointComparison, DigestAlgorithm, DivergenceDetail, Envelope, IntegrityField,
    ReplayConfig, ReplayEquivalence, RestoreError, compare_checkpoints, read_artifact,
    write_artifact_atomic,
};

const CHECKPOINTS: usize = 12;
const TICKS_PER_CHECKPOINT: u64 = 2;

struct CheckpointRun {
    states: Vec<SimState>,
    envelopes: Vec<Envelope>,
}

fn run_uninterrupted(algorithm: DigestAlgorithm) -> CheckpointRun {
    let config = native_config(algorithm);
    let consumer = SyntheticConsumer::new();
    let mut state = initial_state();
    let mut states = Vec::new();
    let mut envelopes = Vec::new();
    for _ in 0..CHECKPOINTS {
        run_ticks(&mut state, TICKS_PER_CHECKPOINT);
        let envelope = config
            .capture(&consumer, &state)
            .expect("capture checkpoint");
        states.push(state.clone());
        envelopes.push(envelope);
    }
    CheckpointRun { states, envelopes }
}

#[test]
fn continuation_matches_uninterrupted_at_twelve_checkpoints() {
    for algorithm in [DigestAlgorithm::Fnv1a64, DigestAlgorithm::Sha256] {
        let config = native_config(algorithm);
        let uninterrupted = run_uninterrupted(algorithm);
        assert_eq!(uninterrupted.envelopes.len(), CHECKPOINTS);

        // Clock, RNG draw accounting and pending-work continuity across the
        // uninterrupted run.
        let mut previous_draws = 0;
        let mut previous_clock = 0;
        for (index, (state, envelope)) in uninterrupted
            .states
            .iter()
            .zip(uninterrupted.envelopes.iter())
            .enumerate()
        {
            assert_eq!(envelope.clock(), (index as u64 + 1) * TICKS_PER_CHECKPOINT);
            assert!(envelope.clock() > previous_clock);
            previous_clock = envelope.clock();
            assert!(
                state.rng_draws > previous_draws,
                "checkpoint {index} must advance RNG draws"
            );
            previous_draws = state.rng_draws;
            assert!(
                !state.pending.is_empty(),
                "checkpoint {index} must carry pending work"
            );
            assert_ne!(state.next_seq, 0);
            assert!(config.restore(&SyntheticConsumer::new(), envelope).is_ok());
        }

        // Interrupted run: advance, capture, persist atomically, read back,
        // restore from disk, then continue from the restored state.
        let dir = TestDir::new(&format!("continuation-{}", algorithm.id()));
        let consumer = SyntheticConsumer::new();
        let mut state = initial_state();
        let mut restored_envelopes = Vec::new();
        let mut restored_states = Vec::new();
        for (index, expected_envelope) in
            uninterrupted.envelopes.iter().take(CHECKPOINTS).enumerate()
        {
            run_ticks(&mut state, TICKS_PER_CHECKPOINT);
            let captured = config.capture(&consumer, &state).expect("capture");
            let path = dir.path().join(format!("checkpoint-{index:02}.replay"));
            write_artifact_atomic(&path, &captured).expect("persist checkpoint");
            let on_disk = read_artifact(&path).expect("verified read");
            assert_eq!(on_disk, captured, "read-back envelope matches capture");
            assert_eq!(
                fs::read(&path).unwrap(),
                expected_envelope.encode(),
                "checkpoint {index} bytes match uninterrupted run"
            );
            assert_eq!(&on_disk, expected_envelope);
            let restored = config
                .restore(&consumer, &on_disk)
                .expect("restore from persisted checkpoint");
            restored_states.push(restored.clone());
            restored_envelopes.push(on_disk);
            state = restored;
        }
        assert_eq!(restored_states, uninterrupted.states);

        let comparison = compare_checkpoints(
            &uninterrupted.envelopes,
            &restored_envelopes,
            ReplayEquivalence::NativeDeterministic,
            &|left: &Envelope, right: &Envelope| probe_differences(left, right),
        );
        assert!(
            comparison.is_equivalent(),
            "continuation diverged: {:?}",
            comparison.divergence
        );
        assert_eq!(comparison.matched, CHECKPOINTS);
        assert_eq!(comparison.left_len, CHECKPOINTS);
        assert_eq!(comparison.right_len, CHECKPOINTS);

        // Continue past the final checkpoint from restored state and compare
        // with the uninterrupted continuation.
        let mut uninterrupted_tail = uninterrupted.states[CHECKPOINTS - 1].clone();
        run_ticks(&mut uninterrupted_tail, 5);
        run_ticks(&mut state, 5);
        assert_eq!(
            state, uninterrupted_tail,
            "post-restore continuation diverges"
        );
        let tail_envelope = config.capture(&consumer, &state).unwrap();
        assert_eq!(tail_envelope.clock(), uninterrupted_tail.tick);
    }
}

#[test]
fn first_divergence_reports_index_and_subsystem_labels() {
    let algorithm = DigestAlgorithm::Sha256;
    let config = native_config(algorithm);
    let baseline = run_uninterrupted(algorithm);

    let mut mutated_envelopes = baseline.envelopes.clone();
    let mut mutated_state = baseline.states[3].clone();
    mutated_state.rng_state ^= 0x00ff_00ff;
    // Ensure pending work exists and then alter one event's payload.
    if mutated_state.pending.is_empty() {
        mutated_state.next_seq += 1;
    }
    if let Some(last) = mutated_state.pending.last_mut() {
        last.payload ^= 0x55aa;
    } else {
        mutated_state.pending.push(common::PendingEvent {
            due: mutated_state.tick + 4,
            seq: mutated_state.next_seq,
            kind: 2,
            payload: 0x1234,
        });
    }
    mutated_envelopes[3] = config
        .capture(&SyntheticConsumer::new(), &mutated_state)
        .unwrap();
    // Also alter a later checkpoint to prove only the first divergence is
    // reported.
    let mut later_state = baseline.states[7].clone();
    later_state.score ^= 0xdead_beef;
    mutated_envelopes[7] = config
        .capture(&SyntheticConsumer::new(), &later_state)
        .unwrap();

    let comparison: CheckpointComparison = compare_checkpoints(
        &baseline.envelopes,
        &mutated_envelopes,
        ReplayEquivalence::NativeDeterministic,
        &probe_differences,
    );
    assert!(!comparison.is_equivalent());
    assert_eq!(comparison.matched, 3);
    let divergence = comparison.divergence.expect("divergence exists");
    assert_eq!(divergence.checkpoint, 3);
    assert_eq!(divergence.labels, vec!["rng", "pending_work"]);
    assert!(divergence.details.iter().any(|detail| matches!(
        detail,
        DivergenceDetail::Integrity {
            field: IntegrityField::Rng,
            ..
        }
    )));
    assert!(divergence.details.iter().any(|detail| matches!(
        detail,
        DivergenceDetail::Integrity {
            field: IntegrityField::PendingWork,
            ..
        }
    )));
    assert!(
        divergence
            .details
            .iter()
            .any(|detail| matches!(detail, DivergenceDetail::Payload { .. }))
    );
    assert!(
        !divergence
            .details
            .iter()
            .any(|detail| matches!(detail, DivergenceDetail::Clock { .. }))
    );
}

#[test]
fn clock_divergence_is_labeled_by_probe() {
    let config = native_config(DigestAlgorithm::Fnv1a64);
    let state = initial_state();
    let left = config.capture(&SyntheticConsumer::new(), &state).unwrap();
    let mut shifted = state.clone();
    shifted.tick += 9;
    let right = config.capture(&SyntheticConsumer::new(), &shifted).unwrap();

    let comparison = compare_checkpoints(
        &[left],
        &[right],
        ReplayEquivalence::NativeDeterministic,
        &probe_differences,
    );
    let divergence = comparison.divergence.expect("clock differs");
    assert_eq!(divergence.checkpoint, 0);
    assert_eq!(divergence.labels, vec!["clock"]);
    assert!(
        divergence
            .details
            .iter()
            .any(|detail| matches!(detail, DivergenceDetail::Clock { .. }))
    );

    // Custom callback labels are passed through unchanged.
    let custom = compare_checkpoints(
        &[config.capture(&SyntheticConsumer::new(), &state).unwrap()],
        &[config.capture(&SyntheticConsumer::new(), &shifted).unwrap()],
        ReplayEquivalence::NativeDeterministic,
        &|_left: &Envelope, _right: &Envelope| vec!["custom.field", "custom.subsystem"],
    );
    assert_eq!(
        custom.divergence.unwrap().labels,
        vec!["custom.field", "custom.subsystem"]
    );
}

#[test]
fn missing_checkpoint_is_reported_at_first_absent_index() {
    let algorithm = DigestAlgorithm::Fnv1a64;
    let baseline = run_uninterrupted(algorithm);
    let truncated = &baseline.envelopes[..4];
    let comparison = compare_checkpoints(
        truncated,
        &baseline.envelopes,
        ReplayEquivalence::NativeDeterministic,
        &probe_differences,
    );
    assert!(!comparison.is_equivalent());
    assert_eq!(comparison.matched, 4);
    let divergence = comparison.divergence.unwrap();
    assert_eq!(divergence.checkpoint, 4);
    assert!(divergence.labels.is_empty());
    assert_eq!(
        divergence.details,
        vec![DivergenceDetail::MissingCheckpoint {
            left_len: 4,
            right_len: CHECKPOINTS,
        }]
    );
}

#[test]
fn equivalence_kinds_distinguish_identity_claims() {
    let algorithm = DigestAlgorithm::Fnv1a64;
    let reference = run_uninterrupted(algorithm);
    let model_identity = make_identity(
        common::ENGINE,
        common::RULESET,
        common::SCHEMA,
        "profile-model",
    );
    let model_config = ReplayConfig::new(model_identity, algorithm);
    let model_envelopes: Vec<Envelope> = reference
        .states
        .iter()
        .map(|state| {
            model_config
                .capture(&SyntheticConsumer::new(), state)
                .expect("capture model checkpoint")
        })
        .collect();

    let native = compare_checkpoints(
        &reference.envelopes,
        &model_envelopes,
        ReplayEquivalence::NativeDeterministic,
        &probe_differences,
    );
    assert!(!native.is_equivalent());
    let divergence = native
        .divergence
        .expect("native replay sees profile mismatch");
    assert_eq!(divergence.checkpoint, 0);
    assert!(divergence.details.iter().any(|detail| matches!(
        detail,
        DivergenceDetail::Identity {
            field: sim_replay::IdentityField::Profile,
            ..
        }
    )));

    let model_reference = compare_checkpoints(
        &reference.envelopes,
        &model_envelopes,
        ReplayEquivalence::ModelReference,
        &probe_differences,
    );
    assert!(
        model_reference.is_equivalent(),
        "model/reference comparison ignores expected profile differences"
    );
    assert_eq!(model_reference.matched, CHECKPOINTS);
    assert_eq!(
        model_reference.equivalence,
        ReplayEquivalence::ModelReference
    );

    let oracle = compare_checkpoints(
        &reference.envelopes,
        &reference.envelopes,
        ReplayEquivalence::ExternalOracleParity,
        &probe_differences,
    );
    assert!(oracle.is_equivalent());
    assert_eq!(oracle.equivalence, ReplayEquivalence::ExternalOracleParity);
    assert_ne!(
        ReplayEquivalence::NativeDeterministic.id(),
        ReplayEquivalence::ModelReference.id()
    );
    assert_ne!(
        ReplayEquivalence::ModelReference.id(),
        ReplayEquivalence::ExternalOracleParity.id()
    );
}

#[test]
fn restore_rejects_tampered_consumer_validation_error() {
    // Ensures the consumer validation hook error surfaces after decode.
    let config = ReplayConfig::new(native_identity(), DigestAlgorithm::Fnv1a64);
    let state = initial_state();
    let mut consumer = SyntheticConsumer::new();
    consumer.fail_validation = true;
    let error = config
        .capture(&consumer, &state)
        .expect_err("capture runs the validation hook");
    assert_eq!(error, ConsumerError("forced validation failure"));
    assert!(matches!(
        config.restore(
            &SyntheticConsumer::new(),
            &Envelope::seal(
                native_identity(),
                DigestAlgorithm::Fnv1a64,
                0,
                b"rng",
                b"pending",
                b"bad",
            )
        ),
        Err(RestoreError::Decode(_))
    ));
}
