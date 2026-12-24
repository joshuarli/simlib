//! End-to-end tests for the synthetic fidelity transfer study.
//!
//! Every expected value and digest below was produced by this crate's own
//! synthetic economy and fixed seeds. Nothing here is donor data or an
//! external parity claim.

use fidelity_study::StudyError;
use fidelity_study::checkpoint::{
    CHECKPOINT_STRIDE, CONTINUITY_CHECKPOINTS, DIVERGENCE_SEED, TAIL_TICKS, first_divergence_demo,
    verify_continuity,
};
use fidelity_study::measure::{
    MEASURE_REPETITIONS, MEASURE_WARMUP, RECEIPT_MACHINE, RECEIPT_SCHEMA, measure_receipt,
    read_process_rss_kib, receipt_json,
};
use fidelity_study::model::{
    AGENT_COUNT, Classification, CohortConfig, CohortState, HORIZON_TICKS, MetricKind, ModelKind,
    ReferenceState, ScenarioClass, effect, make_params, run_cohort, run_reference, run_static,
};
use fidelity_study::study::{
    AUDIT_CONFIDENCE, AUDIT_RATE, AUDIT_SEED, MIN_HOLDOUT_AGREEMENT,
    MIN_USEFUL_DECISION_RATE_RATIO, PREDECLARATION_SCHEMA, STUDY_SCHEMA, audit_seeds,
    holdout_seeds, qualification_seeds, run_study, split_catalog, study_body_json, study_json,
    thresholds, tuning_seeds, weights,
};
use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, fnv1a64_digest, format_fixed};

fn fixed(value: f64) -> String {
    format_fixed(value, CANONICAL_DECIMAL_PLACES).expect("finite synthetic value")
}

#[test]
fn study_passes_all_gates_and_pins_summary() {
    let study = run_study().expect("synthetic study succeeds");

    assert_eq!(study.digest, "fnv1a64:953d1e8a5add2694");
    assert_eq!(study.catalogs.len(), 2);
    assert_eq!(study.catalogs[0].class, "scarce");
    assert_eq!(study.catalogs[0].digest, "fnv1a64:c618203cbb966c0b");
    assert_eq!(study.catalogs[1].class, "abundant");
    assert_eq!(study.catalogs[1].digest, "fnv1a64:60b81519696a7b9b");
    assert_eq!(
        split_catalog(ScenarioClass::Scarce)
            .expect("scarce catalog")
            .digest(),
        study.catalogs[0].digest
    );
    assert_eq!(
        split_catalog(ScenarioClass::Abundant)
            .expect("abundant catalog")
            .digest(),
        study.catalogs[1].digest
    );

    assert_eq!(study.splits.len(), 36);
    assert!(study.splits.iter().all(|split| split.runs_verified_exact));
    let mut total_runs = 0_usize;
    for split in &study.splits {
        total_runs += split.runs;
        match split.role.as_str() {
            "tuning" | "holdout" => {
                assert_eq!(split.pairs, 16);
                assert_eq!(split.runs, 32);
            }
            "qualification" => {
                assert_eq!(split.pairs, 12);
                assert_eq!(split.runs, 24);
            }
            other => panic!("unexpected split role {other}"),
        }
    }
    assert_eq!(total_runs, 1056);
    let first = &study.splits[0];
    assert_eq!(
        (
            first.class,
            first.model,
            first.role.as_str(),
            first.manifest_semantic_digest.as_str(),
            first.manifest_full_digest.as_str(),
            first.report_semantic_digest.as_str(),
            first.report_full_digest.as_str()
        ),
        (
            "scarce",
            "reference",
            "tuning",
            "fnv1a64:f27a2301fcc96e5d",
            "fnv1a64:799828ddac88e528",
            "fnv1a64:fe84ab6ace79ad80",
            "fnv1a64:68f5bd38b6453355"
        )
    );
    let cohort_tuning = &study.splits[3];
    assert_eq!(
        (
            cohort_tuning.class,
            cohort_tuning.model,
            cohort_tuning.role.as_str(),
            cohort_tuning.manifest_semantic_digest.as_str(),
            cohort_tuning.report_semantic_digest.as_str()
        ),
        (
            "scarce",
            "cohort",
            "tuning",
            "fnv1a64:31d1a0c65e11ac4b",
            "fnv1a64:699c0b9954d70e1f"
        )
    );

    let predeclaration = &study.predeclaration;
    assert_eq!(predeclaration.schema, PREDECLARATION_SCHEMA);
    assert_eq!(predeclaration.digest, "fnv1a64:3d87852e60ae97a2");
    assert_eq!(predeclaration.metrics.len(), 6);
    let first_metric = &predeclaration.metrics[0];
    assert_eq!(
        (
            first_metric.class,
            first_metric.metric,
            first_metric.fidelity_class,
            first_metric.direction,
            first_metric.threshold,
            first_metric.band
        ),
        (
            "scarce",
            "trade_gain",
            "decision-support",
            "higher-is-better",
            12,
            6
        )
    );
    assert_eq!(fixed(first_metric.interval_half_width), "2.000000000");
    assert_eq!(predeclaration.thresholds, thresholds());
    assert_eq!(predeclaration.weights, weights());
    assert_eq!(predeclaration.min_holdout_agreement, MIN_HOLDOUT_AGREEMENT);
    assert_eq!(fixed(predeclaration.min_holdout_agreement), "0.900000000");
    assert_eq!(
        predeclaration.min_useful_decision_rate_ratio,
        MIN_USEFUL_DECISION_RATE_RATIO
    );
    assert_eq!(
        fixed(predeclaration.min_useful_decision_rate_ratio),
        "2.000000000"
    );
    assert_eq!(predeclaration.audit_rate, AUDIT_RATE);
    assert_eq!(fixed(predeclaration.audit_rate), "0.250000000");
    assert_eq!(predeclaration.audit_seed, AUDIT_SEED);
    assert_eq!(predeclaration.audit_confidence, AUDIT_CONFIDENCE);
    assert_eq!(fixed(predeclaration.error_rate_confidence), "0.950000000");

    assert_eq!(study.screening.len(), 30);
    assert_eq!(
        study.screening.iter().filter(|row| row.promoted).count(),
        15
    );
    let screening_row = study
        .screening
        .iter()
        .find(|row| row.class == "scarce" && row.model == "cohort" && row.metric == "price_shift")
        .expect("scarce cohort price_shift screening row");
    assert!(!screening_row.promoted);
    assert!(
        screening_row
            .rejection_reasons
            .iter()
            .any(|reason| reason.starts_with("effect-size-error-too-large"))
    );

    assert_eq!(study.qualification.len(), 30);
    assert_eq!(
        study
            .qualification
            .iter()
            .filter(|row| row.promoted)
            .count(),
        18
    );
    let promoted = study
        .qualification
        .iter()
        .find(|row| row.class == "scarce" && row.model == "cohort" && row.metric == "trade_gain")
        .expect("scarce cohort trade_gain qualification row");
    assert!(promoted.promoted);
    assert_eq!(promoted.metric_class, "decision-support");
    assert_eq!(promoted.usable_pairs, 12);
    assert_eq!(fixed(promoted.mean_reference), "30.666666667");
    assert_eq!(fixed(promoted.mean_candidate), "30.750000000");
    assert_eq!(promoted.sign_agreement, 1.0);
    assert_eq!(promoted.false_accept, 0);
    assert_eq!(promoted.false_reject, 0);
    assert_eq!(
        fixed(promoted.interval_coverage.expect("coverage")),
        "1.000000000"
    );
    assert_eq!(fixed(promoted.useful_decision_rate_ratio), "4.000000000");
    assert_eq!(
        fixed(promoted.reference_declared_decisions_per_cpu_hour),
        "18750.000000000"
    );
    assert_eq!(
        fixed(promoted.candidate_useful_decisions_per_cpu_hour),
        "75000.000000000"
    );
    assert!(promoted.useful_decision_gate_passed);
    assert_eq!(
        promoted.certificate_digest.as_deref(),
        Some("fnv1a64:e84a06f987577fba")
    );
    assert!(promoted.certificate_verified);
    assert!(promoted.registry_certified);
    assert!(promoted.stale_thresholds_fallback);
    assert_eq!(promoted.evidence_qualified, Some(true));
    assert_eq!(
        promoted.evidence_report_digest.as_deref(),
        Some("fnv1a64:cfcdfb207374e22d")
    );
    assert_eq!(promoted.evidence_source_class, Some("synthetic"));

    let rejected = study
        .qualification
        .iter()
        .find(|row| {
            row.class == "scarce"
                && row.model == "cohort-avg-reserve"
                && row.metric == "reserve_margin"
        })
        .expect("scarce cohort-avg-reserve reserve_margin qualification row");
    assert!(!rejected.promoted);
    assert_eq!(rejected.metric_class, "critical-invariant");
    assert_eq!(rejected.false_accept, 5);
    assert_eq!(fixed(rejected.sign_agreement), "0.416666667");
    assert_eq!(fixed(rejected.effect_size_error), "1.046674952");
    assert_eq!(fixed(rejected.utility_ratio), "-1.500000000");
    assert!(rejected.certificate_digest.is_none());
    assert!(!rejected.certificate_verified);
    assert!(!rejected.registry_certified);
    assert_eq!(rejected.evidence_qualified, None);
    assert!(
        rejected
            .rejection_reasons
            .iter()
            .any(|reason| reason == "critical-invariant-false-acceptance count=5")
    );
    assert!(
        rejected
            .rejection_reasons
            .iter()
            .any(|reason| reason.starts_with("effect-size-error-too-large"))
    );
    assert_eq!(study.gates.rejected_candidate_metrics, 12);
    assert_eq!(study.gates.critical_invariant_false_accepts, 0);

    assert_eq!(study.registry_checks.len(), 2);
    for (index, check) in study.registry_checks.iter().enumerate() {
        assert_eq!(check.class, ScenarioClass::ALL[index].name());
        assert_eq!(check.promoted_rows, 9);
        assert_eq!(check.verified_rows, 9);
        assert_eq!(check.registry_certified_rows, 9);
        assert!(check.stale_thresholds_fallback);
        assert!(check.changed_ruleset_fallback);
        assert!(check.unknown_metric_fallback);
        assert!(check.rejected_candidate_fallback);
        assert_eq!(check.rejected_candidate_reason, "stale-certificate");
    }

    let audit = &study.audit;
    assert_eq!(audit.population, 12);
    assert_eq!(audit.rate, AUDIT_RATE);
    assert_eq!(audit.seed, AUDIT_SEED);
    assert_eq!(audit.confidence, AUDIT_CONFIDENCE);
    assert_eq!(
        audit.selected_ids,
        vec![
            "abundant-static-price_shift",
            "scarce-cohort-avg-reserve-reserve_margin",
            "scarce-static-trade_gain"
        ]
    );
    assert_eq!(audit.false_negatives, 0);
    assert_eq!(audit.confirmed_rejections, 3);
    assert_eq!(fixed(audit.false_negative_rate), "0.000000000");
    assert_eq!(fixed(audit.interval_lower), "0.000000000");
    assert_eq!(fixed(audit.interval_upper), "0.561497032");
    assert_eq!(audit.unaudited, 9);
    assert!(audit.is_clean);
    assert_eq!(audit.record_digest, "fnv1a64:bc34f526645481ef");

    assert_eq!(study.holdout.len(), 30);
    assert_eq!(study.holdout.iter().filter(|row| row.certified).count(), 18);
    let holdout = study
        .holdout
        .iter()
        .find(|row| row.class == "abundant" && row.model == "cohort" && row.metric == "price_shift")
        .expect("abundant cohort price_shift holdout row");
    assert!(holdout.certified);
    assert_eq!(holdout.deterministic_pairs, 16);
    assert_eq!(holdout.indeterminate_pairs, 0);
    assert_eq!(holdout.agree, 15);
    assert_eq!(holdout.false_accept, 0);
    assert_eq!(holdout.false_reject, 1);
    assert_eq!(holdout.agreement_rate, Some(0.9375));
    assert!(holdout.gate_passed);
    assert!(!holdout.critical_invariant_false_accept);
    for row in study.holdout.iter().filter(|row| row.certified) {
        assert!(row.gate_passed);
        assert_eq!(row.false_accept, 0);
        assert!(row.agreement_rate.expect("agreement") >= MIN_HOLDOUT_AGREEMENT);
        assert!(!row.critical_invariant_false_accept);
    }
    let uncertified = study
        .holdout
        .iter()
        .find(|row| {
            row.class == "scarce"
                && row.model == "cohort-avg-reserve"
                && row.metric == "reserve_margin"
        })
        .expect("uncertified scarce reserve_margin holdout row");
    assert!(!uncertified.certified);
    assert!(!uncertified.gate_passed);
    assert!(uncertified.critical_invariant_false_accept);

    let evidence = &study.evidence;
    assert_eq!(evidence.certificates_total, 18);
    assert_eq!(evidence.certificates_qualified, 18);
    assert!(evidence.certificates_all_synthetic);
    assert!(evidence.claim_qualified);
    assert_eq!(evidence.claim_grade, "synthetic");
    assert_eq!(evidence.claim_report_digest, "fnv1a64:0cdeba7e40332b1f");
    assert!(!evidence.refused_claim_qualified);
    assert_eq!(
        evidence.refused_claim_reason,
        "insufficient-source-class: claimed=fixture-backed evidence=synthetic"
    );
    assert_eq!(evidence.refused_report_digest, "fnv1a64:9db6fa0a6e1c18b1");

    let continuity = &study.continuity;
    assert_eq!(continuity.seeds, 56);
    assert_eq!(continuity.runs, 224);
    assert_eq!(continuity.checkpoints, 1344);
    assert_eq!(continuity.matched, 1344);
    assert!(continuity.tail_matched);
    assert_eq!(continuity.final_envelope_digest, "fnv1a64:22104bc1f76976f4");

    assert_eq!(study.divergence.checkpoint, 0);
    assert_eq!(study.divergence.labels, vec!["identity", "state"]);
    assert_eq!(study.divergence.detail_kinds, vec!["payload"]);

    let gates = &study.gates;
    assert!(gates.split_reports_verified);
    assert!(gates.reference_confirmation_passed);
    assert!(gates.critical_invariants_passed);
    assert!(gates.holdout_agreement_passed);
    assert!(gates.useful_decision_rate_passed);
    assert!(gates.audit_rate_passed);
    assert!(gates.continuity_passed);
    assert!(gates.evidence_passed);
    assert_eq!(gates.promotion_certificates, 18);
    assert_eq!(gates.rejected_candidate_metrics, 12);
    assert_eq!(gates.verified_split_runs, 1056);
    assert_eq!(gates.reference_confirmed_accepts, 132);
    assert_eq!(gates.reference_unconfirmed_accepts, 0);
    assert_eq!(gates.critical_invariant_false_accepts, 0);
    assert_eq!(fixed(gates.holdout_min_agreement_rate), "0.937500000");
    assert_eq!(fixed(gates.holdout_min_agreement_required), "0.900000000");
    assert_eq!(fixed(gates.useful_decision_rate_ratio_min), "4.000000000");
    assert_eq!(
        fixed(gates.useful_decision_rate_ratio_required),
        "2.000000000"
    );
    assert_eq!(gates.audit_selected, 3);
    assert_eq!(gates.audit_population, 12);
    assert_eq!(gates.audit_false_negatives, 0);
    assert_eq!(gates.continuity_checkpoints_matched, 1344);
    assert_eq!(gates.continuity_checkpoints_total, 1344);
    assert!(gates.all_passed);
}

#[test]
fn study_json_is_deterministic_and_digest_matches() {
    let first = run_study().expect("first study succeeds");
    let second = run_study().expect("second study succeeds");
    assert_eq!(first, second);

    let first_json = study_json(&first).expect("first study json");
    let second_json = study_json(&second).expect("second study json");
    assert_eq!(first_json, second_json);

    let body = study_body_json(&first).expect("study body json");
    assert_eq!(first.digest, fnv1a64_digest(body.as_bytes()));
    assert!(!body.contains("\"study_digest\""));
    assert!(first_json.starts_with("{\"schema\":\"fidelity-study.synthetic.study/1\","));
    assert!(first_json.contains("\"study_digest\":\"fnv1a64:953d1e8a5add2694\"}"));
    assert_eq!(
        body.len() + "\"study_digest\":\"fnv1a64:953d1e8a5add2694\"".len() + 1,
        first_json.len()
    );
    assert_eq!(STUDY_SCHEMA, "fidelity-study.synthetic.study/1");

    assert_eq!(
        tuning_seeds(ScenarioClass::Scarce),
        (11..=26).collect::<Vec<u64>>()
    );
    assert_eq!(
        qualification_seeds(ScenarioClass::Scarce),
        (101..=112).collect::<Vec<u64>>()
    );
    assert_eq!(
        holdout_seeds(ScenarioClass::Scarce),
        (1001..=1016).collect::<Vec<u64>>()
    );
    assert_eq!(
        audit_seeds(ScenarioClass::Scarce),
        (501..=508).collect::<Vec<u64>>()
    );
    assert_eq!(
        tuning_seeds(ScenarioClass::Abundant),
        (1111..=1126).collect::<Vec<u64>>()
    );
    assert_eq!(
        qualification_seeds(ScenarioClass::Abundant),
        (201..=212).collect::<Vec<u64>>()
    );
    assert_eq!(
        holdout_seeds(ScenarioClass::Abundant),
        (2001..=2016).collect::<Vec<u64>>()
    );
    assert_eq!(
        audit_seeds(ScenarioClass::Abundant),
        (601..=608).collect::<Vec<u64>>()
    );
}

#[test]
fn model_and_replay_round_trip() {
    assert_eq!(AGENT_COUNT, 8);
    assert_eq!(HORIZON_TICKS, 12);
    assert_eq!(ScenarioClass::parse("scarce"), Some(ScenarioClass::Scarce));
    assert_eq!(
        ScenarioClass::parse("abundant"),
        Some(ScenarioClass::Abundant)
    );
    assert_eq!(ScenarioClass::parse("bogus"), None);
    for model in ModelKind::ALL {
        assert_eq!(ModelKind::parse(model.name()), Some(model));
    }
    assert_eq!(ModelKind::parse("bogus"), None);
    assert_eq!(ModelKind::CANDIDATES.len(), 5);
    assert_eq!(ModelKind::Reference.declared_work_units(), 192);
    assert_eq!(ModelKind::Cohort.declared_work_units(), 48);
    assert_eq!(ModelKind::CohortPrice2.declared_work_units(), 48);
    assert_eq!(ModelKind::Static.declared_work_units(), 24);
    assert_eq!(ModelKind::Reference.declared_action_units(), 24);
    assert_eq!(ModelKind::Cohort.declared_action_units(), 6);

    for class in ScenarioClass::ALL {
        let params = make_params(class, 101);
        assert_eq!(params.class, class);
        assert_eq!(params.agents.len(), AGENT_COUNT);
        assert_eq!(params.initial_reserves.len(), AGENT_COUNT);
    }

    for class in ScenarioClass::ALL {
        for seed in [0_u64, 7, 101] {
            assert_eq!(
                ModelKind::Reference.run(class, seed, false),
                run_reference(class, seed, false)
            );
            assert_eq!(
                ModelKind::Cohort.run(class, seed, true),
                run_cohort(class, seed, true, CohortConfig::default())
            );
            assert_eq!(
                ModelKind::Static.run(class, seed, false),
                run_static(class, seed, false)
            );
            let control = ModelKind::Cohort.run(class, seed, false);
            let treatment = ModelKind::Cohort.run(class, seed, true);
            let effects = effect(class, seed, ModelKind::Cohort);
            assert_eq!(effects.trade_gain, treatment.trades - control.trades);
            assert_eq!(
                effects.price_shift,
                treatment.mean_price - control.mean_price
            );
            assert_eq!(
                effects.reserve_margin,
                control.min_reserve.min(treatment.min_reserve) - class.params().floor
            );
            assert_eq!(MetricKind::TradeGain.value(effects), effects.trade_gain);
            assert_eq!(MetricKind::PriceShift.value(effects), effects.price_shift);
            assert_eq!(
                MetricKind::ReserveMargin.value(effects),
                effects.reserve_margin
            );
        }
    }

    assert_eq!(
        MetricKind::ALL.map(MetricKind::name),
        ["trade_gain", "price_shift", "reserve_margin"]
    );
    assert_eq!(
        MetricKind::TradeGain.classify(ScenarioClass::Scarce, 12),
        Classification::Accept
    );
    assert_eq!(
        MetricKind::TradeGain.classify(ScenarioClass::Scarce, 6),
        Classification::Reject
    );
    assert_eq!(
        MetricKind::TradeGain.classify(ScenarioClass::Scarce, 5),
        Classification::Indeterminate
    );
    assert_eq!(
        MetricKind::TradeGain.classify(ScenarioClass::Scarce, -12),
        Classification::Reject
    );
    assert_eq!(
        MetricKind::PriceShift.classify(ScenarioClass::Scarce, 0),
        Classification::Indeterminate
    );
    assert_eq!(
        MetricKind::PriceShift.classify(ScenarioClass::Scarce, 20),
        Classification::Accept
    );
    assert_eq!(
        MetricKind::PriceShift.classify(ScenarioClass::Scarce, 301),
        Classification::Reject
    );
    assert_eq!(
        MetricKind::ReserveMargin.classify(ScenarioClass::Abundant, 0),
        Classification::Indeterminate
    );
    assert_eq!(
        MetricKind::ReserveMargin.classify(ScenarioClass::Abundant, 1),
        Classification::Accept
    );
    assert_eq!(
        MetricKind::ReserveMargin.classify(ScenarioClass::Abundant, -1),
        Classification::Reject
    );

    for class in ScenarioClass::ALL {
        for treat in [false, true] {
            let mut state = ReferenceState::initial(class, 101, treat);
            state.validate().expect("initial reference state valid");
            for _ in 0..(HORIZON_TICKS / 2) {
                state.advance_tick();
            }
            let mid_bytes = state.encode();
            let mut decoded = ReferenceState::decode(&mid_bytes).expect("reference state decodes");
            assert_eq!(decoded.encode(), mid_bytes);
            assert_eq!(decoded.goods, state.goods);
            assert_eq!(decoded.reserves, state.reserves);
            assert_eq!(decoded.min_reserve, state.min_reserve);
            assert_eq!(decoded.trades, state.trades);
            assert_eq!(decoded.price_sum, state.price_sum);
            assert_eq!(decoded.rng_state, state.rng_state);
            for (left, right) in decoded.agents.iter().zip(state.agents.iter()) {
                assert_eq!(
                    (left.prod, left.need, left.target),
                    (right.prod, right.need, right.target)
                );
            }
            for _ in 0..(HORIZON_TICKS - HORIZON_TICKS / 2) {
                state.advance_tick();
                decoded.advance_tick();
            }
            assert_eq!(state.tick, HORIZON_TICKS as u64);
            assert_eq!(decoded.encode(), state.encode());
            assert_eq!(state.outcome(), run_reference(class, 101, treat));
            assert_eq!(decoded.outcome(), state.outcome());
            let bytes = state.encode();
            let mut bad_tick = state.clone();
            bad_tick.tick = HORIZON_TICKS as u64 + 1;
            assert!(bad_tick.validate().is_err());
            let mut corrupted = bytes.clone();
            corrupted[0] ^= 0xff;
            assert!(ReferenceState::decode(&corrupted).is_err());
            let mut trailing = bytes.clone();
            trailing.push(0);
            assert!(ReferenceState::decode(&trailing).is_err());

            // Post-horizon tail continuation advances without panic, as the
            // replay continuity check requires.
            for _ in 0..TAIL_TICKS {
                state.advance_tick();
            }
            assert_eq!(state.tick, (HORIZON_TICKS + TAIL_TICKS) as u64);
            assert!(state.validate().is_err());
        }
    }

    for class in ScenarioClass::ALL {
        for (config, treat) in [
            (CohortConfig::default(), false),
            (CohortConfig::default(), true),
            (
                CohortConfig {
                    price_num: 2,
                    ..CohortConfig::default()
                },
                true,
            ),
            (
                CohortConfig {
                    mean_reserve: true,
                    ..CohortConfig::default()
                },
                false,
            ),
            (
                CohortConfig {
                    trade_bonus: 8,
                    ..CohortConfig::default()
                },
                true,
            ),
        ] {
            let mut state = CohortState::initial(class, 101, treat, config);
            state.validate().expect("initial cohort state valid");
            for _ in 0..HORIZON_TICKS {
                state.advance_tick();
            }
            assert_eq!(state.outcome(), run_cohort(class, 101, treat, config));
            let bytes = state.encode();
            let decoded = CohortState::decode(&bytes).expect("cohort state decodes");
            assert_eq!(decoded, state);
            let mut corrupted = bytes.clone();
            corrupted[0] ^= 0xff;
            assert!(CohortState::decode(&corrupted).is_err());
            assert!(CohortState::decode(&bytes[..bytes.len() - 1]).is_err());
        }
    }
}

#[test]
fn continuity_and_divergence_match_contract() {
    assert_eq!(CHECKPOINT_STRIDE, 2);
    assert_eq!(CONTINUITY_CHECKPOINTS, 6);
    assert_eq!(TAIL_TICKS, 3);
    assert_eq!(DIVERGENCE_SEED, 3801);

    assert!(matches!(verify_continuity(&[]), Err(StudyError::Replay(_))));

    let one = verify_continuity(&[(ScenarioClass::Scarce, 101)]).expect("single-seed continuity");
    assert_eq!(one.seeds, 1);
    assert_eq!(one.runs, 4);
    assert_eq!(one.checkpoints, 4 * CONTINUITY_CHECKPOINTS);
    assert_eq!(one.matched, one.checkpoints);
    assert!(one.tail_matched);
    assert!(one.final_envelope_digest.starts_with("fnv1a64:"));

    let two = verify_continuity(&[(ScenarioClass::Scarce, 101), (ScenarioClass::Abundant, 201)])
        .expect("two-seed continuity");
    assert_eq!(two.seeds, 2);
    assert_eq!(two.runs, 8);
    assert_eq!(two.checkpoints, 8 * CONTINUITY_CHECKPOINTS);
    assert_eq!(two.matched, two.checkpoints);
    assert!(two.tail_matched);
    assert_ne!(one.final_envelope_digest, two.final_envelope_digest);

    let divergence = first_divergence_demo().expect("first divergence demo");
    assert_eq!(divergence.checkpoint, 0);
    assert_eq!(divergence.labels, vec!["identity", "state"]);
    assert_eq!(divergence.detail_kinds, vec!["payload"]);
}

#[test]
fn measured_receipt_is_deterministic_shape() {
    assert_eq!(RECEIPT_SCHEMA, "fidelity-study.synthetic.receipt/1");
    assert_eq!(RECEIPT_MACHINE, "fidelity-study-offline-synthetic");
    assert_eq!(MEASURE_WARMUP, 16);
    assert_eq!(MEASURE_REPETITIONS, 512);

    let receipt = measure_receipt();
    assert_eq!(receipt.schema, RECEIPT_SCHEMA);
    assert_eq!(receipt.machine, RECEIPT_MACHINE);
    assert_eq!(receipt.os, std::env::consts::OS);
    assert_eq!(receipt.arch, std::env::consts::ARCH);
    assert_eq!(receipt.warmup, MEASURE_WARMUP);
    assert_eq!(receipt.repetitions, MEASURE_REPETITIONS);
    assert_eq!(receipt.models.len(), 4);
    let order: Vec<(&str, &str)> = receipt
        .models
        .iter()
        .map(|model| (model.class, model.model))
        .collect();
    assert_eq!(
        order,
        vec![
            ("scarce", "reference"),
            ("scarce", "cohort"),
            ("abundant", "reference"),
            ("abundant", "cohort")
        ]
    );
    let units: Vec<u64> = receipt
        .models
        .iter()
        .map(|model| model.declared_work_units)
        .collect();
    assert_eq!(units, vec![192, 48, 192, 48]);
    for model in &receipt.models {
        assert!(model.measured_ns_per_paired_evaluation > 0.0);
        assert!(model.measured_evaluations_per_cpu_hour > 0.0);
    }
    for kib in [receipt.rss_kib_before, receipt.rss_kib_after]
        .into_iter()
        .flatten()
    {
        assert!(kib > 0);
    }
    if let Some(kib) = read_process_rss_kib() {
        assert!(kib > 0);
    }

    let first = receipt_json(&receipt).expect("receipt json");
    let second = receipt_json(&receipt).expect("receipt json repeats");
    assert_eq!(first, second);
    assert!(first.starts_with(
        "{\"schema\":\"fidelity-study.synthetic.receipt/1\",\"machine\":\"fidelity-study-offline-synthetic\",\"os\":\""
    ));
    assert!(first.contains("\"warmup\":16,\"repetitions\":512"));
    assert!(first.ends_with('}'));
    assert!(!first.contains("\"hostname\""));
    assert!(!first.contains("\"host\""));
}
