//! Wide integration tests for the SIM-11 policy evaluation study.
//!
//! These tests exercise the public consumer surface end to end: the sealed
//! split catalog, the observation/action boundary, paired evaluation under
//! matched integer budgets, deterministic tie rules, separate per-metric
//! reports, calibration intervals and replay checkpoint restoration.

use std::collections::BTreeSet;

use policy_eval::checkpoint::{GameStateConsumer, capture_checkpoint, replay_config};
use policy_eval::eval::{
    ARM_ACTION_LIMIT, ARM_WORK_LIMIT, BudgetLimits, EvaluatedPolicy, MATCH_WORK_LIMIT,
    MatchFailure, MatchSide, PolicyWorld, evaluate_policy_pair,
};
use policy_eval::game::{
    Action, ActionError, GameState, MAX_BID, Observation, ROUNDS_PER_MATCH, Seat,
};
use policy_eval::manifests::{build_manifest, tuning_grid};
use policy_eval::policy::{
    DecisionBudget, Policy, PolicyError, Probability, SEARCH_WORK_UNITS_PER_DECISION,
    SearchParameters, SearchPolicy, UniformPolicy,
};
use policy_eval::seeds::{
    HOLDOUT_SEEDS, QUALIFICATION_SEEDS, TUNING_SEEDS, matched_pairs, split_catalog,
};
use policy_eval::study::{
    CalibrationRow, StudyResult, TUNING_TIE_RULE, TuningRow, run_study, select_tuning_row,
    study_json,
};
use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, fnv1a64_digest, format_fixed};
use sim_experiment::executor::{World, WorldTask};
use sim_experiment::manifest::{ArmRole, ResourceBudget, ResourceUsage, SeedPair, SplitRole};
use sim_experiment::report::MetricStatus;
use sim_experiment::split::{SplitCatalog, SplitError};
use sim_replay::consumer::{ReplayConsumer, RestoreError};
use sim_replay::digest::DigestAlgorithm;
use sim_replay::envelope::Envelope;
use sim_replay::identity::{ArtifactIdentity, Identity};

/// Golden canonical study digest for the fixed synthetic fixtures.
const GOLDEN_STUDY_JSON_DIGEST: &str = "fnv1a64:db1377024a2469be";
/// Golden sealed split catalog digest.
const GOLDEN_CATALOG_DIGEST: &str = "fnv1a64:1fe89b301df2f2e2";
/// Golden qualification report semantic digest.
const GOLDEN_QUALIFICATION_REPORT_DIGEST: &str = "fnv1a64:f1cf172701119b1c";
/// Golden held-out report semantic digest.
const GOLDEN_HOLDOUT_REPORT_DIGEST: &str = "fnv1a64:34bb5baa4bf7def2";

fn fixed(value: f64) -> String {
    format_fixed(value, CANONICAL_DECIMAL_PLACES).expect("canonical decimal")
}

fn seed_values(seeds: &[u64]) -> BTreeSet<u64> {
    seeds.iter().copied().collect()
}

fn calibration_row<'a>(
    study: &'a StudyResult,
    role: SplitRole,
    policy_id: &str,
) -> &'a CalibrationRow {
    let split = match role {
        SplitRole::Qualification => &study.qualification,
        SplitRole::Holdout => &study.holdout,
        SplitRole::Tuning => panic!("tuning split has no report calibration"),
    };
    split
        .calibration_for(policy_id)
        .expect("calibration row for policy")
}

#[test]
fn study_is_deterministic_with_golden_digests_and_separate_metrics() {
    let first = run_study().expect("first study run");
    let second = run_study().expect("second study run");
    let json = study_json(&first).expect("canonical json");
    let json_again = study_json(&second).expect("canonical json");
    assert_eq!(json, json_again, "study JSON must not depend on run timing");
    assert_eq!(fnv1a64_digest(json.as_bytes()), GOLDEN_STUDY_JSON_DIGEST);
    assert_eq!(first.catalog_digest, GOLDEN_CATALOG_DIGEST);

    // Tuning happens on the tuning split only and applies the documented
    // tie rule deterministically, independent of candidate row order.
    assert_eq!(
        first.tuning.authorization_catalog_digest,
        GOLDEN_CATALOG_DIGEST
    );
    assert_eq!(first.tuning.selected.shade, 0);
    let mut reversed_rows = first.tuning.rows.clone();
    reversed_rows.reverse();
    assert_eq!(
        select_tuning_row(&first.tuning.rows).expect("selected row"),
        select_tuning_row(&reversed_rows).expect("selected row")
    );
    assert_eq!(
        select_tuning_row(&first.tuning.rows)
            .expect("selected row")
            .search,
        first.tuning.selected
    );
    let tuning_shades: Vec<u16> = first
        .tuning
        .rows
        .iter()
        .map(|row| row.search.shade)
        .collect();
    assert_eq!(tuning_shades, tuning_grid().collect::<Vec<_>>());

    // Tuning used exactly the tuning seeds, both seat perspectives each.
    let expected_tuning_decisions = (TUNING_SEEDS.len() * 2 * usize::from(ROUNDS_PER_MATCH)) as u32;
    for row in &first.tuning.rows {
        assert_eq!(row.totals.decisions, expected_tuning_decisions);
        assert_eq!(
            row.totals.work_units_spent,
            expected_tuning_decisions * SEARCH_WORK_UNITS_PER_DECISION
        );
        assert_eq!(
            row.totals.wins + row.totals.ties + row.totals.losses,
            row.totals.decisions
        );
    }

    // Qualification and held-out reports come from separate manifests over
    // disjoint seed populations and keep every metric separate.
    assert_eq!(
        first.qualification.report.semantic_digest(),
        GOLDEN_QUALIFICATION_REPORT_DIGEST
    );
    assert_eq!(
        first.holdout.report.semantic_digest(),
        GOLDEN_HOLDOUT_REPORT_DIGEST
    );
    assert_ne!(
        first.qualification.manifest.semantic_digest(),
        first.holdout.manifest.semantic_digest()
    );
    assert_eq!(
        first.qualification.manifest.seed_population(),
        matched_pairs(&QUALIFICATION_SEEDS).as_slice()
    );
    assert_eq!(
        first.holdout.manifest.seed_population(),
        matched_pairs(&HOLDOUT_SEEDS).as_slice()
    );

    for (evaluation, role) in [
        (&first.qualification, SplitRole::Qualification),
        (&first.holdout, SplitRole::Holdout),
    ] {
        assert_eq!(evaluation.role, role);
        let metric_names: BTreeSet<&str> = evaluation
            .report
            .metrics()
            .iter()
            .map(|metric| metric.name.as_str())
            .collect();
        assert_eq!(
            metric_names,
            BTreeSet::from([
                "calibration_gap",
                "decision_work_units_per_decision",
                "payoff_per_decision",
                "win_rate",
            ]),
            "metrics are reported separately and never pooled"
        );
        for metric in evaluation.report.metrics() {
            assert_eq!(metric.status, MetricStatus::Evaluated);
            assert_eq!(metric.pairs_valid, 24);
            assert_eq!(metric.pairs_total, 24);
            assert!(metric.control_summary.is_some());
            assert!(metric.intervention_summary.is_some());
            assert!(metric.bootstrap_interval.is_some());
        }
        // Matched integer decision budgets: the uniform arm spends one work
        // unit per decision and the search arm spends exactly the declared
        // constant; both spent exactly one action per decision.
        let work = evaluation
            .report
            .metrics()
            .iter()
            .find(|metric| metric.name == "decision_work_units_per_decision")
            .expect("work metric");
        assert_eq!(
            fixed(work.control_summary.expect("control work").mean),
            "1.000000000"
        );
        assert_eq!(
            fixed(work.intervention_summary.expect("search work").mean),
            format!("{}.000000000", SEARCH_WORK_UNITS_PER_DECISION)
        );

        // Determinism across worker counts is enforced by the study and
        // matches the canonical report digest.
        let determinism = &evaluation.determinism;
        assert!(determinism.semantic_equal);
        assert_eq!(determinism.serial_workers, 1);
        assert_eq!(determinism.serial_executed_workers, 1);
        assert_eq!(determinism.bounded_workers, 4);
        assert_eq!(determinism.bounded_executed_workers, 4);
        assert_eq!(
            determinism.serial_semantic_digest,
            evaluation.report.semantic_digest()
        );
        assert_eq!(
            determinism.bounded_semantic_digest,
            evaluation.report.semantic_digest()
        );

        // Calibration is reported separately per policy, with the Wilson
        // interval from sim-experiment statistics and the two arms
        // complementary on the paired matches.
        assert_eq!(evaluation.calibration.len(), 2);
        let uniform = calibration_row(&first, role, "uniform-policy");
        let search = calibration_row(&first, role, "bounded-search-policy");
        for row in [uniform, search] {
            assert_eq!(row.decisions, 1152);
            assert_eq!(row.wins + row.ties + row.losses, row.decisions);
            assert!((row.observed_win_rate - row.wins as f64 / row.decisions as f64).abs() < 1e-12);
            assert!(row.wilson_interval.lower < row.observed_win_rate);
            assert!(row.wilson_interval.upper > row.observed_win_rate);
            let predicted_inside = row.mean_predicted_win_probability >= row.wilson_interval.lower
                && row.mean_predicted_win_probability <= row.wilson_interval.upper;
            assert_eq!(row.predicted_within_interval, predicted_inside);
            assert!(
                (row.calibration_gap
                    - (row.mean_predicted_win_probability - row.observed_win_rate).abs())
                .abs()
                    < 1e-12
            );
        }
        assert_eq!(uniform.wins, search.losses);
        assert_eq!(uniform.losses, search.wins);
        assert_eq!(uniform.ties, search.ties);
        assert_eq!(uniform.mean_predicted_win_probability, 0.5);
    }

    // Qualification calibration matches the observed behaviour of the frozen
    // search policy: its declared reference-model prediction lies inside the
    // Wilson interval, while the uniform policy's constant prediction does
    // not because the search policy overbids against hidden value.
    let qualification_search =
        calibration_row(&first, SplitRole::Qualification, "bounded-search-policy");
    let qualification_uniform = calibration_row(&first, SplitRole::Qualification, "uniform-policy");
    assert!(qualification_search.predicted_within_interval);
    assert!(!qualification_uniform.predicted_within_interval);
    assert_eq!(TUNING_TIE_RULE, "max_payoff_then_smallest_shade");

    // Replay restore reproduces the uninterrupted continuation.
    assert_eq!(first.replay.seed, QUALIFICATION_SEEDS[0]);
    assert_eq!(first.replay.restore_round, 8);
    assert_eq!(first.replay.matched_checkpoints, 16);
    assert!(first.replay.equivalent);
}

#[test]
fn split_catalog_seals_disjoint_fixtures_and_rejects_foreign_tuning() {
    let catalog = split_catalog().expect("sealed split catalog");
    assert_eq!(catalog.digest(), GOLDEN_CATALOG_DIGEST);

    let tuning = seed_values(&TUNING_SEEDS);
    let qualification = seed_values(&QUALIFICATION_SEEDS);
    let holdout = seed_values(&HOLDOUT_SEEDS);
    assert!(tuning.is_disjoint(&qualification));
    assert!(tuning.is_disjoint(&holdout));
    assert!(qualification.is_disjoint(&holdout));
    let mut all = tuning.clone();
    all.extend(qualification);
    all.extend(holdout);
    assert_eq!(
        all.len(),
        TUNING_SEEDS.len() + QUALIFICATION_SEEDS.len() + HOLDOUT_SEEDS.len()
    );

    assert_eq!(
        catalog.pairs_for(SplitRole::Tuning),
        matched_pairs(&TUNING_SEEDS).as_slice()
    );
    assert_eq!(
        catalog.pairs_for(SplitRole::Qualification),
        matched_pairs(&QUALIFICATION_SEEDS).as_slice()
    );
    assert_eq!(
        catalog.pairs_for(SplitRole::Holdout),
        matched_pairs(&HOLDOUT_SEEDS).as_slice()
    );

    // Only declared tuning pairs may authorize tuning.
    let authorization = catalog
        .authorize_tuning(catalog.pairs_for(SplitRole::Tuning))
        .expect("tuning authorization");
    assert_eq!(authorization.catalog_digest(), GOLDEN_CATALOG_DIGEST);
    catalog
        .verify_authorization(&authorization)
        .expect("authorization verifies");

    let qualification_pair = SeedPair::matched(QUALIFICATION_SEEDS[0]);
    let holdout_pair = SeedPair::matched(HOLDOUT_SEEDS[0]);
    assert!(matches!(
        catalog.authorize_tuning(&[qualification_pair]),
        Err(SplitError::SeedOutsideDeclaredSplit {
            declared_role: SplitRole::Tuning,
            found_role: SplitRole::Qualification,
            ..
        })
    ));
    assert!(matches!(
        catalog.authorize_tuning(&[holdout_pair]),
        Err(SplitError::HoldoutTuningViolation {
            requested_role: SplitRole::Tuning,
            ..
        })
    ));

    // Construction itself rejects a seed that appears in two roles.
    let overlapping = SplitCatalog::new(
        "overlap",
        1,
        vec![SeedPair::matched(TUNING_SEEDS[0])],
        vec![SeedPair::matched(TUNING_SEEDS[0])],
        matched_pairs(&HOLDOUT_SEEDS),
    );
    assert!(matches!(
        overlapping,
        Err(SplitError::DuplicateSeedValue { .. }) | Err(SplitError::SeedInMultipleSplits { .. })
    ));

    // Manifests declare matched budgets and the role's sealed seed population.
    let search = SearchParameters { shade: 0 };
    let qualification_manifest =
        build_manifest(&catalog, SplitRole::Qualification, search).expect("qualification manifest");
    let expected_budget = ResourceBudget {
        cpu_millis: ARM_WORK_LIMIT,
        actions: ARM_ACTION_LIMIT,
    };
    assert_eq!(
        qualification_manifest.arm_budget(ArmRole::Control),
        expected_budget
    );
    assert_eq!(
        qualification_manifest.arm_budget(ArmRole::Intervention),
        expected_budget
    );
    assert_eq!(
        qualification_manifest.split().role,
        SplitRole::Qualification
    );
    assert_eq!(
        qualification_manifest.seed_population(),
        matched_pairs(&QUALIFICATION_SEEDS).as_slice()
    );
    let holdout_manifest =
        build_manifest(&catalog, SplitRole::Holdout, search).expect("holdout manifest");
    assert_eq!(holdout_manifest.split().role, SplitRole::Holdout);
    assert_ne!(
        qualification_manifest.semantic_digest(),
        holdout_manifest.semantic_digest()
    );
}

#[test]
fn observation_exposes_only_public_fields_and_policies_ignore_private_state() {
    // Destructuring with every field listed is a compile-time proof that
    // Observation has no private fields reachable from a policy.
    let mut state = GameState::new(QUALIFICATION_SEEDS[1]).expect("game state");
    let obs0 = state.observation(Seat::Zero);
    let Observation {
        round,
        rounds_total,
        seat,
        public_signal,
    } = obs0;
    assert_eq!(round, state.round());
    assert_eq!(rounds_total, ROUNDS_PER_MATCH);
    assert_eq!(seat, Seat::Zero);
    assert_eq!(public_signal, state.public_signal());
    let obs1 = state.observation(Seat::One);
    assert_eq!(obs0.round, obs1.round);
    assert_eq!(obs0.rounds_total, obs1.rounds_total);
    assert_eq!(obs0.public_signal, obs1.public_signal);
    assert_ne!(obs0.seat, obs1.seat);

    // Two fresh uniform policy instances receiving the same public
    // observation produce the same decision from that observation alone.
    let uniform_a = UniformPolicy::for_match(QUALIFICATION_SEEDS[1]);
    let uniform_b = UniformPolicy::for_match(QUALIFICATION_SEEDS[1]);
    let mut budget_a = DecisionBudget::new(100, 20);
    let mut budget_b = DecisionBudget::new(100, 20);
    let decision_a = uniform_a.decide(&obs0, &mut budget_a).expect("decision");
    let decision_b = uniform_b.decide(&obs0, &mut budget_b).expect("decision");
    assert_eq!(decision_a, decision_b);
    assert!(decision_a.action.bid() <= MAX_BID);
    assert_eq!(decision_a.predicted_round_win, Probability::HALF);
    assert_eq!(budget_a.total_spent(), 1);

    // Resolving a round advances the observation round deterministically.
    state
        .resolve_round([Action::new(4).expect("bid"), Action::new(4).expect("bid")])
        .expect("resolve");
    let obs_next = state.observation(Seat::Zero);
    assert_eq!(obs_next.round, round + 1);
    assert_eq!(state.round(), round + 1);
}

#[test]
fn deterministic_tie_rules_and_budget_fail_closed() {
    // Equal bids award no contract and pay nothing to either seat.
    let mut state = GameState::new(QUALIFICATION_SEEDS[2]).expect("game state");
    let resolution = state
        .resolve_round([Action::new(5).expect("bid"), Action::new(5).expect("bid")])
        .expect("resolve");
    assert_eq!(resolution.winner, None);
    assert_eq!(resolution.payoffs, [0, 0]);
    assert_eq!(state.scores(), [0, 0]);

    // Search policy tie rule: equal expected scores keep the smallest bid.
    // For public signal 5 the exact posterior has mean value 5, so bids 2 and
    // 3 tie; the deterministic rule selects bid 2.
    let search = SearchPolicy::new(SearchParameters { shade: 0 });
    let observation = Observation {
        round: 0,
        rounds_total: ROUNDS_PER_MATCH,
        seat: Seat::Zero,
        public_signal: 5,
    };
    let mut budget = DecisionBudget::new(100, 20);
    let decision = search.decide(&observation, &mut budget).expect("decision");
    assert_eq!(decision.action.bid(), 2);
    assert_eq!(budget.current_spent(), SEARCH_WORK_UNITS_PER_DECISION);

    // Tuning tie rule: equal payoffs select the smallest shade regardless of
    // input order.
    let row = |shade: u16, payoff: i32| TuningRow {
        search: SearchParameters { shade },
        totals: policy_eval::eval::PerspectiveTotals {
            decisions: 1,
            wins: 1,
            ties: 0,
            losses: 0,
            predicted_basis_points_sum: 5_000,
            work_units_spent: 1,
            payoff,
        },
    };
    let rows = vec![row(2, 7), row(0, 5), row(1, 7), row(3, 5)];
    assert_eq!(
        select_tuning_row(&rows).expect("selected").search,
        SearchParameters { shade: 1 }
    );
    let mut reversed = rows.clone();
    reversed.reverse();
    assert_eq!(
        select_tuning_row(&reversed).expect("selected").search,
        SearchParameters { shade: 1 }
    );

    // Work-unit budgets fail closed without mutation.
    let mut budget = DecisionBudget::new(3, 2);
    budget.begin_decision();
    budget.spend(2).expect("within limits");
    let rejected = budget.spend(1).expect_err("per-decision limit exceeded");
    assert_eq!(rejected.dimension.as_str(), "per_decision");
    assert_eq!(rejected.used, 2);
    assert_eq!(rejected.limit, 2);
    assert_eq!(budget.total_spent(), 2);
    assert_eq!(budget.current_spent(), 2);
    budget.begin_decision();
    budget.spend(1).expect("total limit reached exactly");
    let rejected = budget.spend(1).expect_err("total limit exceeded");
    assert_eq!(rejected.dimension.as_str(), "total");
    assert_eq!(budget.total_spent(), 3);

    // Illegal actions and probabilities are rejected at construction.
    assert_eq!(
        Action::new(MAX_BID + 1),
        Err(ActionError::BidOutOfRange { bid: MAX_BID + 1 })
    );
    assert_eq!(
        Probability::from_basis_points(10_001),
        Err(PolicyError::InvalidProbability {
            basis_points: 10_001
        })
    );
    assert_eq!(
        Probability::from_ratio(3, 2),
        Err(PolicyError::InvalidProbabilityRatio {
            numerator: 3,
            denominator: 2
        })
    );

    // Paired matches fail closed when either side exceeds a matched budget.
    let tight_per_decision = BudgetLimits {
        total_work_units: MATCH_WORK_LIMIT,
        per_decision_work_units: 1,
    };
    let failure = evaluate_policy_pair(
        QUALIFICATION_SEEDS[3],
        EvaluatedPolicy::Search,
        SearchParameters { shade: 0 },
        tight_per_decision,
    )
    .expect_err("search exceeds the per-decision limit");
    assert!(matches!(
        failure,
        MatchFailure::Policy {
            side: MatchSide::Evaluated,
            error: PolicyError::Budget(_)
        }
    ));
    assert_eq!(failure.code(), "evaluated_policy_budget_exceeded");

    let failure = evaluate_policy_pair(
        QUALIFICATION_SEEDS[3],
        EvaluatedPolicy::Uniform,
        SearchParameters { shade: 0 },
        tight_per_decision,
    )
    .expect_err("search opponent exceeds the per-decision limit");
    assert!(matches!(
        failure,
        MatchFailure::Policy {
            side: MatchSide::Opponent,
            error: PolicyError::Budget(_)
        }
    ));
    assert_eq!(failure.code(), "opponent_policy_budget_exceeded");

    // One work unit short of the search requirement fails only on the final
    // decision of the match, in both seat-perspective arms.
    let short_total = BudgetLimits {
        total_work_units: MATCH_WORK_LIMIT - 1,
        per_decision_work_units: SEARCH_WORK_UNITS_PER_DECISION,
    };
    let failure = evaluate_policy_pair(
        QUALIFICATION_SEEDS[3],
        EvaluatedPolicy::Search,
        SearchParameters { shade: 0 },
        short_total,
    )
    .expect_err("search exceeds the total limit");
    assert_eq!(failure.code(), "evaluated_policy_budget_exceeded");
    let failure = evaluate_policy_pair(
        QUALIFICATION_SEEDS[3],
        EvaluatedPolicy::Uniform,
        SearchParameters { shade: 0 },
        short_total,
    )
    .expect_err("search opponent exceeds the total limit");
    assert_eq!(failure.code(), "opponent_policy_budget_exceeded");
}

#[test]
fn policy_world_consumes_matched_budgets_exactly_and_reports_failures() {
    let catalog = split_catalog().expect("catalog");
    let search = SearchParameters { shade: 0 };
    let manifest = build_manifest(&catalog, SplitRole::Qualification, search).expect("manifest");
    let pair = SeedPair::matched(QUALIFICATION_SEEDS[4]);
    let world = PolicyWorld {
        search,
        limits: BudgetLimits::MATCH,
    };

    let intervention = world.run(
        &manifest,
        &WorldTask {
            arm: ArmRole::Intervention,
            pair,
            pair_index: 0,
        },
    );
    assert!(intervention.failure.is_none());
    assert_eq!(
        intervention.usage,
        ResourceUsage {
            cpu_millis: ARM_WORK_LIMIT,
            actions: ARM_ACTION_LIMIT,
        }
    );
    let control = world.run(
        &manifest,
        &WorldTask {
            arm: ArmRole::Control,
            pair,
            pair_index: 0,
        },
    );
    assert!(control.failure.is_none());
    assert_eq!(
        control.usage,
        ResourceUsage {
            cpu_millis: ARM_ACTION_LIMIT,
            actions: ARM_ACTION_LIMIT,
        }
    );
    assert_eq!(control.metrics.len(), 4);

    // A world with a too-small budget reports a deterministic failure code
    // rather than partial metrics.
    let failing_world = PolicyWorld {
        search,
        limits: BudgetLimits {
            total_work_units: MATCH_WORK_LIMIT,
            per_decision_work_units: 1,
        },
    };
    let failed = failing_world.run(
        &manifest,
        &WorldTask {
            arm: ArmRole::Intervention,
            pair,
            pair_index: 0,
        },
    );
    assert!(failed.metrics.is_empty());
    assert_eq!(
        failed.failure.expect("failure").code,
        "evaluated_policy_budget_exceeded"
    );
}

#[test]
fn replay_checkpoints_round_trip_and_reject_tampering() {
    let mut state = GameState::new(QUALIFICATION_SEEDS[5]).expect("game state");
    for _ in 0..3 {
        state
            .resolve_round([Action::new(2).expect("bid"), Action::new(6).expect("bid")])
            .expect("resolve");
    }
    let config = replay_config().expect("replay config");
    let consumer = GameStateConsumer;
    let payload = consumer.encode_state(&state).expect("encode state");
    let rng_bytes = consumer.rng_state_bytes(&state);
    let pending_bytes = consumer.pending_work_bytes(&state);
    let identity = policy_eval::checkpoint::replay_identity().expect("identity");
    let clock = u64::from(state.round());

    let checkpoint = capture_checkpoint(&state).expect("checkpoint");
    let encoded = checkpoint.encode();
    let decoded = Envelope::decode(&encoded).expect("decode");
    let restored = config.restore(&consumer, &decoded).expect("restore");
    assert_eq!(restored, state);

    // Flipping a payload byte is rejected by the authenticated envelope digest.
    let mut tampered = encoded.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0xFF;
    assert!(matches!(
        Envelope::decode(&tampered),
        Err(sim_replay::envelope::EnvelopeError::DigestMismatch { .. })
    ));

    // A correctly sealed envelope whose payload violates the state codec is
    // rejected by the consumer decoder.
    let mut bad_payload = payload.clone();
    bad_payload[0] = 9;
    let forged = Envelope::seal(
        identity.clone(),
        DigestAlgorithm::Fnv1a64,
        clock,
        &rng_bytes,
        &pending_bytes,
        &bad_payload,
    );
    assert_eq!(
        config.restore(&consumer, &forged),
        Err(RestoreError::Decode(
            policy_eval::game::StateCodecError::UnsupportedVersion { found: 9 }
        ))
    );

    // A wrong clock is rejected even though the payload decodes.
    let wrong_clock = Envelope::seal(
        identity.clone(),
        DigestAlgorithm::Fnv1a64,
        clock + 1,
        &rng_bytes,
        &pending_bytes,
        &payload,
    );
    assert_eq!(
        config.restore(&consumer, &wrong_clock),
        Err(RestoreError::ClockMismatch {
            envelope: clock + 1,
            state: clock,
        })
    );

    // A sealed envelope whose RNG integrity was computed from other bytes is
    // rejected after decoding.
    let wrong_rng = Envelope::seal(
        identity.clone(),
        DigestAlgorithm::Fnv1a64,
        clock,
        &[0_u8; 16],
        &pending_bytes,
        &payload,
    );
    assert!(matches!(
        config.restore(&consumer, &wrong_rng),
        Err(RestoreError::Integrity { .. })
    ));

    // An envelope sealed under another identity is rejected.
    let other_identity = ArtifactIdentity::new(
        Identity::new("other-engine").expect("engine"),
        Identity::new("other-ruleset").expect("ruleset"),
        Identity::new("other-schema").expect("schema"),
        Identity::new("other-profile").expect("profile"),
    );
    let wrong_identity = Envelope::seal(
        other_identity,
        DigestAlgorithm::Fnv1a64,
        clock,
        &rng_bytes,
        &pending_bytes,
        &payload,
    );
    assert!(matches!(
        config.restore(&consumer, &wrong_identity),
        Err(RestoreError::Identity(_))
    ));
}
