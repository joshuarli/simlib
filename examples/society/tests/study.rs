//! End-to-end tests for the synthetic society example.
//!
//! Every expected value and digest below was produced by this crate's own
//! synthetic model and fixed seeds. Nothing here is donor data or an external
//! parity claim.

use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, fnv1a64_digest, format_fixed};
use sim_experiment::manifest::SplitRole;
use sim_replay::{ReplayEquivalence, compare_checkpoints};
use society::SocietyError;
use society::checkpoint::{
    CHECKPOINT_STRIDE, CONTINUITY_CHECKPOINTS, SocietyConsumer, capture_checkpoints, replay_config,
    verify_continuity,
};
use society::manifests::{manifest, split_catalog};
use society::model::{
    COHORT_COUNT, HOUSEHOLD_COUNT, Policy, advance_season, canonical_digest, decode_state,
    encode_state, initial_state, run_cohort, run_reference,
};
use society::study::{
    CANDIDATE_INTERVAL_HALF_WIDTH, DIVERGENCE_CHECKPOINTS, DIVERGENCE_INDEX, DIVERGENCE_SEED,
    run_study, study_json, thresholds, weights,
};

fn fixed(value: f64) -> String {
    format_fixed(value, CANONICAL_DECIMAL_PLACES).expect("finite synthetic value")
}

#[test]
fn study_produces_pinned_summary() {
    let study = run_study().expect("synthetic study succeeds");
    assert_eq!(study.catalog_digest, "fnv1a64:4647b13fe3c182ae");
    assert_eq!(study.splits.len(), 3);
    let roles: Vec<&str> = study
        .splits
        .iter()
        .map(|split| split.role.as_str())
        .collect();
    assert_eq!(roles, ["tuning", "qualification", "holdout"]);

    let tuning = &study.splits[0];
    assert_eq!(tuning.manifest_semantic_digest, "fnv1a64:0fb4e4ee9b24ec96");
    assert_eq!(tuning.manifest_full_digest, "fnv1a64:d46b5985bbadc183");
    assert_eq!(tuning.report_semantic_digest, "fnv1a64:9675a7fafd57da33");
    assert_eq!(tuning.report_full_digest, "fnv1a64:7a888a2bbb150bb3");
    assert_eq!(tuning.metrics.len(), 2);
    assert_eq!(tuning.metrics[0].name, "destitute_households");
    assert_eq!(tuning.metrics[1].name, "mean_wellbeing");
    assert_eq!(tuning.metrics[1].pairs_valid, 2);
    assert_eq!(tuning.metrics[1].pairs_total, 2);

    let qualification = &study.splits[1];
    assert_eq!(
        qualification.manifest_semantic_digest,
        "fnv1a64:c4aff1491c0be680"
    );
    assert_eq!(
        qualification.report_semantic_digest,
        "fnv1a64:c1d1e15896ae9702"
    );
    assert_eq!(qualification.metrics[1].pairs_valid, 6);
    assert_eq!(
        fixed(qualification.metrics[1].control_mean.expect("control mean")),
        "453.006944444"
    );
    assert_eq!(
        fixed(
            qualification.metrics[1]
                .intervention_mean
                .expect("intervention mean")
        ),
        "451.774305556"
    );

    let holdout = &study.splits[2];
    assert_eq!(holdout.manifest_semantic_digest, "fnv1a64:359fff106dbfd8a7");
    assert_eq!(holdout.report_semantic_digest, "fnv1a64:87d3b1010dc19a4c");
    assert_eq!(holdout.report_full_digest, "fnv1a64:3ffdfa73d868cf02");
    assert_eq!(holdout.metrics[1].pairs_valid, 3);

    // Serial and bounded-parallel execution share semantic digests while the
    // execution receipts differ.
    assert_eq!(
        study.determinism.serial_semantic_digest,
        "fnv1a64:c1d1e15896ae9702"
    );
    assert_eq!(
        study.determinism.bounded_semantic_digest,
        "fnv1a64:c1d1e15896ae9702"
    );
    assert!(study.determinism.semantic_equal);
    assert!(study.determinism.runs_equal);
    assert!(study.determinism.full_digests_differ);
    assert_eq!(study.determinism.bounded_configured_workers, 2);
    assert_eq!(study.determinism.bounded_executed_workers, 2);
}

#[test]
fn fidelity_promotes_cohort_and_rejects_flat_estimate() {
    let study = run_study().expect("synthetic study succeeds");
    let fidelity = &study.fidelity;

    assert_eq!(fixed(fidelity.reference_mean), "453.006944444");
    assert_eq!(fixed(fidelity.cohort_mean), "455.156250000");
    assert_eq!(fixed(fidelity.cohort_mean_difference), "2.149305556");
    assert_eq!(fixed(fidelity.cohort_effect_size_error), "0.167309421");
    assert_eq!(fixed(fidelity.cohort_sign_agreement), "1.000000000");
    assert_eq!(fidelity.cohort_interval_coverage, Some(1.0));
    assert_eq!(fidelity.cohort_decision_utility_ratio, Some(1.0));
    assert_eq!(
        fixed(fidelity.cohort_cpu_cost_ratio.expect("cost ratio")),
        "0.332275743"
    );
    assert_eq!(
        fixed(fidelity.cohort_action_cost_ratio.expect("cost ratio")),
        "0.332275743"
    );

    assert!(fidelity.cohort_promoted);
    assert!(fidelity.cohort_rejection_reasons.is_empty());
    assert_eq!(
        fidelity.certificate_digest.as_deref(),
        Some("fnv1a64:0e1e71791da8474c")
    );
    assert!(fidelity.certificate_verified);
    assert!(fidelity.registry_certified);
    assert!(fidelity.stale_thresholds_fallback);
    assert!(fidelity.unknown_metric_fallback);
    assert!(fidelity.certificate_evidence_qualified);
    assert_eq!(
        fidelity.certificate_evidence_report_digest,
        "fnv1a64:c3cd7b5d1b80e3de"
    );

    assert!(!fidelity.flat_promoted);
    assert_eq!(fidelity.flat_rejection_reasons.len(), 4);
    assert!(fidelity.flat_rejection_reasons[0].starts_with("effect-size-error-too-large"));
    assert_eq!(
        fidelity.flat_rejection_reasons[1],
        "false-rejection-rate-too-high observed=1 limit=0.2"
    );
    assert!(fidelity.flat_rejection_reasons[2].starts_with("interval-coverage-too-low"));
    assert!(fidelity.flat_rejection_reasons[3].starts_with("decision-utility-too-low"));

    // The predeclared thresholds and weights remain the declared constants.
    assert_eq!(weights().true_accept, 1.0);
    assert_eq!(thresholds().max_effect_size_error, 0.35);
}

#[test]
fn audit_and_evidence_are_deterministic() {
    let study = run_study().expect("synthetic study succeeds");
    let audit = &study.audit;
    assert_eq!(
        audit.selected_ids,
        ["society-flat-03", "society-flat-06", "society-flat-11"]
    );
    assert_eq!(audit.false_negatives, 1);
    assert_eq!(audit.confirmed_rejections, 2);
    assert_eq!(fixed(audit.false_negative_rate), "0.333333333");
    assert_eq!(fixed(audit.interval_lower), "0.061491945");
    assert_eq!(fixed(audit.interval_upper), "0.792340399");
    assert_eq!(audit.unaudited, 9);
    assert!(!audit.is_clean);
    assert_eq!(audit.record_digest, "fnv1a64:13bc24922a0795ea");

    let evidence = &study.evidence;
    assert!(evidence.certificate_qualified);
    assert_eq!(
        evidence.certificate_report_digest,
        "fnv1a64:c3cd7b5d1b80e3de"
    );
    assert!(evidence.claim_qualified);
    assert_eq!(evidence.claim_grade, "synthetic");
    assert_eq!(evidence.claim_report_digest, "fnv1a64:96b7f0395e95c7c5");
    assert!(!evidence.refused_claim_qualified);
    assert_eq!(
        evidence.refused_claim_reason,
        "insufficient-source-class: claimed=fixture-backed evidence=synthetic"
    );
    assert_eq!(evidence.refused_report_digest, "fnv1a64:a5d7037b1f83f2eb");
}

#[test]
fn replay_continuity_and_first_divergence() {
    let summary = verify_continuity(
        3301,
        Policy::MutualAid,
        CONTINUITY_CHECKPOINTS,
        CHECKPOINT_STRIDE,
    )
    .expect("continuity holds");
    assert_eq!(summary.checkpoints, 6);
    assert_eq!(summary.matched, 6);
    assert!(summary.tail_matched);
    assert_eq!(summary.final_envelope_digest, "fnv1a64:1b4d626d22a3935c");

    let study = run_study().expect("synthetic study succeeds");
    assert_eq!(study.divergence.checkpoint, 2);
    assert_eq!(study.divergence.checkpoint, DIVERGENCE_INDEX);
    assert_eq!(study.divergence.labels, ["rng", "households"]);
    assert_eq!(study.divergence.detail_kinds, ["integrity", "payload"]);

    // Rebuild the same perturbed pair directly to check the first-divergence
    // contract: identical leading checkpoints, divergence at the perturbed
    // index, and both integrity and payload details there.
    let config = replay_config().expect("replay config");
    let consumer = SocietyConsumer;
    let mut left_state = initial_state(DIVERGENCE_SEED, Policy::MutualAid);
    let mut right_state = initial_state(DIVERGENCE_SEED, Policy::MutualAid);
    let mut left = Vec::new();
    let mut right = Vec::new();
    for index in 0..DIVERGENCE_CHECKPOINTS {
        for _ in 0..CHECKPOINT_STRIDE {
            advance_season(&mut left_state);
            advance_season(&mut right_state);
        }
        if index == DIVERGENCE_INDEX {
            right_state.households[0].grain += 7;
            right_state.rng =
                sim_core::rng::Rng::from_raw_state(right_state.rng.raw_state().wrapping_add(1));
        }
        left.push(
            config
                .capture(&consumer, &left_state)
                .expect("capture left"),
        );
        right.push(
            config
                .capture(&consumer, &right_state)
                .expect("capture right"),
        );
    }
    let comparison = compare_checkpoints(
        &left,
        &right,
        ReplayEquivalence::NativeDeterministic,
        &society::checkpoint::ContinuityProbe,
    );
    assert_eq!(comparison.matched, DIVERGENCE_INDEX);
    assert_eq!(comparison.left_len, DIVERGENCE_CHECKPOINTS);
    assert_eq!(comparison.right_len, DIVERGENCE_CHECKPOINTS);
    let divergence = comparison.divergence.expect("perturbed run diverges");
    assert_eq!(divergence.checkpoint, DIVERGENCE_INDEX);
    assert_eq!(divergence.labels, ["rng", "households"]);
    assert_eq!(divergence.details.len(), 2);
}

#[test]
fn study_json_is_deterministic_and_pinned() {
    let first = run_study().expect("synthetic study succeeds");
    let second = run_study().expect("synthetic study succeeds");
    assert_eq!(first, second);
    let document = study_json(&first).expect("canonical study json");
    let again = study_json(&second).expect("canonical study json");
    assert_eq!(document, again);
    assert!(document.starts_with("{\"schema\":\"society.synthetic.study/1\""));
    assert!(document.contains("\"catalog_digest\":\"fnv1a64:4647b13fe3c182ae\""));
    assert!(document.contains("\"certificate_digest\":\"fnv1a64:0e1e71791da8474c\""));
    assert_eq!(
        fnv1a64_digest(document.as_bytes()),
        "fnv1a64:98d5f2ee0ed092d8"
    );
    assert!(document.ends_with('}'));
}

#[test]
fn model_and_replay_round_trip() {
    let reference = run_reference(3201, Policy::MutualAid, 12);
    let cohort = run_cohort(3201, Policy::MutualAid, 12);
    assert_eq!(reference.destitute, 0);
    assert_eq!(cohort.destitute, 0);
    assert!(reference.actions > cohort.actions);
    assert!(reference.digest.starts_with("fnv1a64:"));
    assert!(cohort.digest.starts_with("fnv1a64:"));

    let mut state = initial_state(3201, Policy::MutualAid);
    assert_eq!(state.households.len(), HOUSEHOLD_COUNT);
    let cohort_state = initial_state(3201, Policy::MutualAid);
    assert_eq!(cohort_state.households.len(), HOUSEHOLD_COUNT);
    assert_eq!(COHORT_COUNT * 3, HOUSEHOLD_COUNT);

    for _ in 0..12 {
        advance_season(&mut state);
    }
    let bytes = encode_state(&state);
    let decoded = decode_state(&bytes).expect("state round trip");
    assert_eq!(decoded, state);
    assert_eq!(canonical_digest(&decoded), reference.digest);
    assert_eq!(canonical_digest(&state), reference.digest);

    // Envelope bytes survive encode/decode and restore the exact state.
    let config = replay_config().expect("replay config");
    let consumer = SocietyConsumer;
    let envelope = config.capture(&consumer, &state).expect("capture state");
    let persisted = envelope.encode();
    let decoded_envelope = sim_replay::Envelope::decode(&persisted).expect("decode envelope");
    let restored = config
        .restore(&consumer, &decoded_envelope)
        .expect("restore state");
    assert_eq!(encode_state(&restored), bytes);

    // A perturbed restored checkpoint is reported at the perturbed index.
    let mut perturbed = state;
    perturbed.households[1].grain += 1;
    let perturbed_envelope = config
        .capture(&consumer, &perturbed)
        .expect("capture perturbed");
    let comparison = compare_checkpoints(
        std::slice::from_ref(&envelope),
        &[perturbed_envelope],
        ReplayEquivalence::NativeDeterministic,
        &society::checkpoint::ContinuityProbe,
    );
    let divergence = comparison.divergence.expect("perturbed state diverges");
    assert_eq!(divergence.checkpoint, 0);
    assert!(divergence.labels.contains(&"households"));
}

#[test]
fn split_catalog_and_manifests_are_sealed() {
    let catalog = split_catalog().expect("synthetic split catalog");
    assert_eq!(catalog.digest(), "fnv1a64:4647b13fe3c182ae");
    assert_eq!(catalog.pairs_for(SplitRole::Qualification).len(), 6);

    for role in [
        SplitRole::Tuning,
        SplitRole::Qualification,
        SplitRole::Holdout,
    ] {
        let validated = manifest(role).expect("manifest validates");
        assert_eq!(validated.split().role, role);
        assert_eq!(validated.rng_namespace().name, "society.synthetic.rng");
    }

    // A tuning manifest cannot carry qualification seeds.
    let mut spec = society::manifests::manifest_spec(SplitRole::Tuning);
    spec.seed_population = society::manifests::QUALIFICATION_SEEDS.to_vec();
    let foreign = sim_experiment::manifest::ExperimentManifest::validate(spec)
        .expect("manifest shape itself is valid");
    assert!(matches!(
        catalog.validate_experiment(&foreign),
        Err(sim_experiment::split::SplitError::SeedOutsideDeclaredSplit { .. })
    ));

    // Captured checkpoints are identical across repeats.
    let first = capture_checkpoints(3301, Policy::MutualAid, 3, 2).expect("capture checkpoints");
    let second = capture_checkpoints(3301, Policy::MutualAid, 3, 2).expect("capture checkpoints");
    assert_eq!(first, second);
    assert!(verify_continuity(3301, Policy::MutualAid, 0, 2).is_err());
    assert!(verify_continuity(3301, Policy::MutualAid, 2, 2).is_ok());
    const { assert!(CANDIDATE_INTERVAL_HALF_WIDTH > 0.0) };
    assert!(matches!(
        SocietyError::Replay(String::from("x")).to_string().as_str(),
        "replay failed: x"
    ));
}
