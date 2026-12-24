//! Deterministic report assembly, serialization and pipeline tests.

mod common;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{base_spec, fixture_manifest};
use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, fnv1a64_digest};
use sim_experiment::executor::{
    ExecutionOptions, RunFailure, RunStatus, SemanticRunId, WorldOutcome, WorldTask, execute,
};
use sim_experiment::manifest::{
    ArmRole, BudgetExceeded, DecisionThreshold, EstimatorVersion, ExperimentManifest, MetricRange,
    ResourceKind, ResourceUsage, SeedPair, SplitRole,
};
use sim_experiment::report::{
    DecisionStatus, ExperimentError, MetricStatus, ReportError, assemble_report, run_experiment,
};
use sim_experiment::split::{SplitCatalog, SplitError};
use sim_experiment::stats::{derive_metric_bootstrap_seed, wilson_interval};

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn usage() -> ResourceUsage {
    ResourceUsage {
        cpu_millis: 10,
        actions: 20,
    }
}

fn matched_range(count: u64) -> Vec<SeedPair> {
    (1..=count).map(SeedPair::matched).collect()
}

fn catalog_for(seeds: &[SeedPair]) -> SplitCatalog {
    SplitCatalog::new(
        "fixture-split",
        1,
        seeds.to_vec(),
        vec![SeedPair::matched(9_001)],
        vec![SeedPair::matched(9_002)],
    )
    .unwrap()
}

fn metric_map(score: Option<f64>, latency: Option<f64>) -> BTreeMap<String, f64> {
    let mut map = BTreeMap::new();
    if let Some(value) = score {
        map.insert(String::from("score"), value);
    }
    if let Some(value) = latency {
        map.insert(String::from("latency"), value);
    }
    map
}

fn control_values(seed: u64) -> (f64, f64) {
    (50.0 + (seed % 3) as f64, 1_000.0 + (seed % 5) as f64)
}

/// Intervention improves score by 5 and cuts latency by 20 on every pair.
fn supporting_world(_manifest: &ExperimentManifest, task: &WorldTask) -> WorldOutcome {
    let (score, latency) = control_values(task.seed());
    let (score, latency) = match task.arm {
        ArmRole::Control => (score, latency),
        ArmRole::Intervention => (score + 5.0, latency - 20.0),
    };
    WorldOutcome::completed(metric_map(Some(score), Some(latency)), usage())
}

#[test]
fn supporting_effect_reports_hand_checked_statistics_and_supported_decisions() {
    let seeds = matched_range(10);
    let manifest = fixture_manifest(SplitRole::Tuning, seeds.clone());
    let catalog = catalog_for(&seeds);
    let report = run_experiment(
        &manifest,
        &catalog,
        &supporting_world,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap();

    // Canonical ordering: metrics by name, runs by pair then control before
    // intervention.
    assert_eq!(
        report
            .metrics()
            .iter()
            .map(|metric| metric.name.as_str())
            .collect::<Vec<_>>(),
        vec!["latency", "score"]
    );
    assert_eq!(report.runs().len(), 20);
    for (index, run) in report.runs().iter().enumerate() {
        let pair_index = index / 2;
        assert_eq!(run.pair, SeedPair::matched(pair_index as u64 + 1));
        assert_eq!(run.pair_index, pair_index);
        assert_eq!(
            run.arm,
            if index % 2 == 0 {
                ArmRole::Control
            } else {
                ArmRole::Intervention
            }
        );
        assert_eq!(run.status, RunStatus::Completed);
        assert_eq!(
            run.run_id,
            SemanticRunId::compute(&manifest, run.arm, run.pair)
        );
    }

    let score = report.metric("score").unwrap();
    assert_eq!(score.unit, "points");
    assert_eq!(
        score.direction,
        sim_experiment::manifest::MetricDirection::HigherIsBetter
    );
    assert_eq!(score.status, MetricStatus::Evaluated);
    assert_eq!(score.pairs_total, 10);
    assert_eq!(score.pairs_valid, 10);
    assert_eq!(score.pairs_excluded, 0);
    assert_eq!(score.control_missing, 0);
    assert_eq!(score.intervention_missing, 0);
    assert_eq!(score.both_missing, 0);
    assert_eq!(score.valid_pair_fraction, 1.0);

    // Hand-computed summaries over seeds 1..=10:
    // control score = 50 + seed % 3 -> [51,52,50,51,52,50,51,52,50,51];
    // intervention score adds 5; quartiles use linear interpolation.
    let control_summary = score.control_summary.unwrap();
    assert_eq!(control_summary.count, 10);
    assert_eq!(control_summary.mean, 51.0);
    assert_eq!(control_summary.min, 50.0);
    assert_eq!(control_summary.max, 52.0);
    assert_eq!(control_summary.p25, 50.25);
    assert_eq!(control_summary.median, 51.0);
    assert_eq!(control_summary.p75, 51.75);
    assert_close(
        control_summary.sample_stddev.unwrap(),
        (2.0_f64 / 3.0).sqrt(),
        1e-12,
    );
    let intervention_summary = score.intervention_summary.unwrap();
    assert_eq!(intervention_summary.count, 10);
    assert_eq!(intervention_summary.mean, 56.0);
    assert_eq!(intervention_summary.min, 55.0);
    assert_eq!(intervention_summary.max, 57.0);
    assert_eq!(intervention_summary.p25, 55.25);
    assert_eq!(intervention_summary.median, 56.0);
    assert_eq!(intervention_summary.p75, 56.75);

    // Constant +5 paired difference: exact degenerate bootstrap interval.
    assert_eq!(score.mean_difference, Some(5.0));
    assert_eq!(score.oriented_difference, Some(5.0));
    let raw_interval = score.bootstrap_interval.unwrap();
    assert_eq!((raw_interval.lower, raw_interval.upper), (5.0, 5.0));
    let oriented_interval = score.oriented_interval.unwrap();
    assert_eq!(
        (oriented_interval.lower, oriented_interval.upper),
        (5.0, 5.0)
    );
    assert_eq!(
        score.bootstrap_seed,
        derive_metric_bootstrap_seed(42, "score")
    );
    assert_eq!(score.bootstrap_resamples, 200);
    assert_eq!(score.confidence_level, 0.95);

    // Ten positive differences: two-sided sign p = 2 * C(10, 0) / 2^10.
    assert_eq!(score.sign_test.pairs_total, 10);
    assert_eq!(score.sign_test.pairs_valid, 10);
    assert_eq!(score.sign_test.positive, 10);
    assert_eq!(score.sign_test.negative, 0);
    assert_eq!(score.sign_test.ties, 0);
    assert_eq!(score.sign_test.tested, 10);
    assert_eq!(score.sign_test.p_value, Some(2.0 / 1024.0));
    assert_eq!(score.positive_sign_rate, Some(1.0));
    let score_wilson = score.wilson_interval.unwrap();
    assert_eq!(score_wilson, wilson_interval(10, 10, 0.95).unwrap());
    assert_close(score_wilson.lower, 0.722_467_200_137_110_8, 1e-8);
    assert_eq!(score_wilson.upper, 1.0);
    assert_eq!(score.raw_p_value, Some(2.0 / 1024.0));
    // Holm-Bonferroni over two metrics with equal p-values: p * 2.
    assert_eq!(score.adjusted_p_value, Some(4.0 / 1024.0));
    assert_eq!(score.decision.status, DecisionStatus::Supported);
    assert!(score.decision.checks.sufficient_valid_pairs);
    assert!(score.decision.checks.adjusted_significant);
    assert!(score.decision.checks.practical_effect_met);
    assert!(!score.decision.checks.practical_harm_met);
    assert!(score.decision.checks.bootstrap_excludes_zero_beneficial);
    assert!(!score.decision.checks.bootstrap_excludes_zero_harmful);

    // Lower-is-better latency: raw difference -20, oriented improvement +20.
    let latency = report.metric("latency").unwrap();
    assert_eq!(
        latency.direction,
        sim_experiment::manifest::MetricDirection::LowerIsBetter
    );
    assert_eq!(latency.status, MetricStatus::Evaluated);
    assert_eq!(latency.pairs_total, 10);
    assert_eq!(latency.pairs_valid, 10);
    assert_eq!(latency.control_summary.unwrap().mean, 1_002.0);
    assert_eq!(latency.intervention_summary.unwrap().mean, 982.0);
    // Sorted control latency: 1000,1000,1001,1001,1002,1002,1003,1003,1004,1004.
    assert_eq!(latency.control_summary.unwrap().p25, 1_001.0);
    assert_eq!(latency.control_summary.unwrap().median, 1_002.0);
    assert_eq!(latency.control_summary.unwrap().p75, 1_003.0);
    assert_eq!(latency.mean_difference, Some(-20.0));
    assert_eq!(latency.oriented_difference, Some(20.0));
    let raw_interval = latency.bootstrap_interval.unwrap();
    assert_eq!((raw_interval.lower, raw_interval.upper), (-20.0, -20.0));
    let oriented_interval = latency.oriented_interval.unwrap();
    assert_eq!(
        (oriented_interval.lower, oriented_interval.upper),
        (20.0, 20.0)
    );
    assert_eq!(latency.sign_test.positive, 0);
    assert_eq!(latency.sign_test.negative, 10);
    assert_eq!(latency.sign_test.tested, 10);
    assert_eq!(latency.sign_test.p_value, Some(2.0 / 1024.0));
    assert_eq!(latency.positive_sign_rate, Some(0.0));
    let latency_wilson = latency.wilson_interval.unwrap();
    assert_eq!(latency_wilson, wilson_interval(0, 10, 0.95).unwrap());
    assert_eq!(latency_wilson.lower, 0.0);
    assert_close(latency_wilson.upper, 0.277_532_799_862_889_2, 1e-8);
    assert_eq!(latency.adjusted_p_value, Some(4.0 / 1024.0));
    assert_eq!(latency.decision.status, DecisionStatus::Supported);
    assert!(latency.decision.checks.bootstrap_excludes_zero_beneficial);
    assert!(!latency.decision.checks.bootstrap_excludes_zero_harmful);

    // Canonical serialization: stable field order, fixed precision, explicit
    // records, and receipt excluded from the semantic encoding.
    let semantic = report.semantic_json();
    assert!(semantic.starts_with(
        "{\"schema\":\"simlib.experiment.report\",\"schema_version\":1,\"manifest_semantic_digest\":\"fnv1a64:"
    ));
    assert!(semantic.contains(
        "\"estimator\":\"standard_v1\",\"split\":{\"identity\":{\"name\":\"fixture-split\",\"version\":\"1\"},\"role\":\"tuning\"}"
    ));
    assert!(semantic.contains(
        "\"metrics\":[{\"name\":\"latency\",\"unit\":\"ms\",\"direction\":\"lower_is_better\",\"status\":\"evaluated\""
    ));
    assert!(semantic.contains(
        "\"bootstrap_interval\":{\"lower\":-20.000000000,\"upper\":-20.000000000},\"oriented_interval\":{\"lower\":20.000000000,\"upper\":20.000000000}"
    ));
    assert!(semantic.contains("\"raw_p_value\":0.001953125,\"adjusted_p_value\":0.003906250"));
    assert!(semantic.contains("\"valid_pair_fraction\":1.000000000"));
    assert!(semantic.contains("\"confidence_level\":0.950000000"));
    assert!(semantic.contains("\"runs\":[{\"run_id\":\"run:fnv1a64:"));
    assert!(semantic.contains(
        "\"pair\":{\"control_seed\":1,\"intervention_seed\":1,\"matching\":\"matched_exogenous\"}"
    ));
    assert!(semantic.contains("\"usage\":{\"cpu_millis\":10,\"actions\":20}"));
    assert!(!semantic.contains("\"receipt\""));
    assert!(!semantic.contains("synthetic-runner"));
    // Control arm precedes intervention arm within every pair.
    let control_positions: Vec<usize> = semantic
        .match_indices("\"arm\":\"control\"")
        .map(|(index, _)| index)
        .collect();
    let intervention_positions: Vec<usize> = semantic
        .match_indices("\"arm\":\"intervention\"")
        .map(|(index, _)| index)
        .collect();
    assert_eq!(control_positions.len(), 10);
    assert_eq!(intervention_positions.len(), 10);
    for (control, intervention) in control_positions.iter().zip(&intervention_positions) {
        assert!(control < intervention);
    }

    let full = report.full_json();
    // The full encoding is the semantic object with the receipt inserted as a
    // trailing member, so it shares the semantic prefix up to the closing brace.
    assert!(full.starts_with(semantic.strip_suffix('}').unwrap()));
    assert!(full.ends_with("}}"));
    assert!(full.contains("\"receipt\":{\"manifest_semantic_digest\":"));
    assert!(full.contains("\"machine\":\"synthetic-runner\""));
    assert!(full.contains("\"elapsed_millis\":null"));
    assert!(full.contains("\"configured_workers\":1,\"executed_workers\":1,\"run_count\":20"));
    assert_eq!(
        report.semantic_digest(),
        fnv1a64_digest(semantic.as_bytes())
    );
    assert_eq!(report.full_digest(), fnv1a64_digest(full.as_bytes()));
    assert_eq!(report.semantic_digest().len(), "fnv1a64:".len() + 16);
    assert_ne!(report.semantic_digest(), report.full_digest());
    assert_eq!(report.estimator(), EstimatorVersion::StandardV1);
    assert_eq!(report.split().role, SplitRole::Tuning);
}

#[test]
fn report_semantics_are_invariant_across_workers_machine_and_declaration_order() {
    let seeds = matched_range(10);
    let manifest = fixture_manifest(SplitRole::Tuning, seeds.clone());
    let mut reversed = seeds.clone();
    reversed.reverse();
    let reordered_manifest = fixture_manifest(SplitRole::Tuning, reversed);
    assert_eq!(
        manifest.semantic_digest(),
        reordered_manifest.semantic_digest()
    );

    let serial = execute(
        &manifest,
        &supporting_world,
        &ExecutionOptions {
            workers: sim_experiment::executor::WorkerCount::Serial,
            machine: String::from("runner-alpha-123"),
            elapsed_millis: Some(4),
        },
    )
    .unwrap();
    let parallel = execute(
        &reordered_manifest,
        &supporting_world,
        &ExecutionOptions {
            workers: sim_experiment::executor::WorkerCount::Bounded(3),
            machine: String::from("runner-beta-456"),
            elapsed_millis: Some(97),
        },
    )
    .unwrap();
    assert_eq!(serial.runs, parallel.runs);

    let serial_report = assemble_report(&manifest, &serial).unwrap();
    let parallel_report = assemble_report(&reordered_manifest, &parallel).unwrap();
    assert_eq!(
        serial_report.semantic_json(),
        parallel_report.semantic_json()
    );
    assert_eq!(
        serial_report.semantic_digest(),
        parallel_report.semantic_digest()
    );
    assert_eq!(serial_report.runs(), parallel_report.runs());
    assert_ne!(serial_report.full_json(), parallel_report.full_json());
    assert_ne!(serial_report.full_digest(), parallel_report.full_digest());
    assert!(!serial_report.semantic_json().contains("runner-alpha-123"));
    assert!(!serial_report.semantic_json().contains("runner-beta-456"));
    assert!(
        serial_report
            .full_json()
            .contains("\"machine\":\"runner-alpha-123\"")
    );
    assert!(serial_report.full_json().contains("\"elapsed_millis\":4"));
    assert!(
        parallel_report
            .full_json()
            .contains("\"machine\":\"runner-beta-456\"")
    );
    assert!(
        parallel_report
            .full_json()
            .contains("\"elapsed_millis\":97")
    );
    assert_eq!(parallel_report.receipt().configured_workers, 3);
    assert_eq!(parallel_report.receipt().executed_workers, 3);
    assert_eq!(serial_report.receipt().configured_workers, 1);

    // Environment/provenance alter only the receipt's full manifest digest.
    let mut other_spec = base_spec(SplitRole::Tuning, seeds);
    other_spec.environment.target = String::from("other-target");
    other_spec.provenance.license = String::from("MIT");
    let other_manifest = ExperimentManifest::validate(other_spec).unwrap();
    let other_batch = execute(
        &other_manifest,
        &supporting_world,
        &ExecutionOptions::serial("runner-gamma-789"),
    )
    .unwrap();
    let other_report = assemble_report(&other_manifest, &other_batch).unwrap();
    assert_eq!(
        serial_report.semantic_digest(),
        other_report.semantic_digest()
    );
    assert_eq!(serial_report.semantic_json(), other_report.semantic_json());
    assert_ne!(serial_report.full_digest(), other_report.full_digest());
    assert_ne!(
        serial_report.manifest_full_digest(),
        other_report.manifest_full_digest()
    );
}

#[test]
fn failed_and_missing_runs_are_explicit_and_excluded_listwise() {
    let seeds = matched_range(6);
    let manifest = fixture_manifest(SplitRole::Tuning, seeds.clone());
    let catalog = catalog_for(&seeds);
    let world = |_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
        let seed = task.seed();
        let (control_score, control_latency) = control_values(seed);
        let (score, latency) = match task.arm {
            ArmRole::Control => (Some(control_score), Some(control_latency)),
            ArmRole::Intervention => (Some(control_score + 5.0), Some(control_latency - 20.0)),
        };
        if seed == 2 && task.arm == ArmRole::Intervention {
            return WorldOutcome::failed("injected_failure", usage());
        }
        let score = if seed == 3 && task.arm == ArmRole::Control {
            None
        } else {
            score
        };
        let latency = if seed == 4 { None } else { latency };
        WorldOutcome::completed(metric_map(score, latency), usage())
    };
    let report = run_experiment(
        &manifest,
        &catalog,
        &world,
        &ExecutionOptions::bounded(2, "synthetic-runner"),
    )
    .unwrap();

    // Every declared run is present; no failed run is silently dropped.
    assert_eq!(report.runs().len(), 12);
    let failed = &report.runs()[3];
    assert_eq!(failed.pair, SeedPair::matched(2));
    assert_eq!(failed.arm, ArmRole::Intervention);
    assert_eq!(
        failed.status,
        RunStatus::Failed(RunFailure::WorldFailed {
            code: String::from("injected_failure"),
        })
    );
    assert!(failed.metrics.values().all(Option::is_none));
    assert_eq!(
        failed.run_id,
        SemanticRunId::compute(&manifest, ArmRole::Intervention, SeedPair::matched(2))
    );
    let missing_metric_run = &report.runs()[4];
    assert_eq!(missing_metric_run.pair, SeedPair::matched(3));
    assert_eq!(missing_metric_run.arm, ArmRole::Control);
    assert_eq!(missing_metric_run.status, RunStatus::Completed);
    assert_eq!(missing_metric_run.metrics.get("score"), Some(&None));
    assert!(missing_metric_run.metrics.get("latency").unwrap().is_some());

    // Score: seed 2 (failed intervention) and seed 3 (missing control score)
    // excluded listwise -> 4 valid of 6.
    let score = report.metric("score").unwrap();
    assert_eq!(score.status, MetricStatus::Evaluated);
    assert_eq!(score.pairs_total, 6);
    assert_eq!(score.pairs_valid, 4);
    assert_eq!(score.pairs_excluded, 2);
    assert_eq!(score.control_missing, 1);
    assert_eq!(score.intervention_missing, 1);
    assert_eq!(score.both_missing, 0);
    assert_close(score.valid_pair_fraction, 4.0 / 6.0, 1e-15);
    assert_eq!(score.mean_difference, Some(5.0));
    assert_eq!(score.sign_test.positive, 4);
    assert_eq!(score.sign_test.tested, 4);
    assert_eq!(score.sign_test.p_value, Some(2.0 / 16.0));
    // Holm over two metrics with equal p = 0.125 -> 0.25.
    assert_eq!(score.adjusted_p_value, Some(0.25));
    assert_eq!(score.decision.status, DecisionStatus::Indeterminate);
    assert!(score.decision.checks.sufficient_valid_pairs);
    assert!(!score.decision.checks.adjusted_significant);
    assert!(score.decision.checks.practical_effect_met);
    assert!(score.decision.checks.bootstrap_excludes_zero_beneficial);

    // Latency: seed 2 failed and seed 4 omitted latency on both arms -> 4 of 6.
    let latency = report.metric("latency").unwrap();
    assert_eq!(latency.pairs_total, 6);
    assert_eq!(latency.pairs_valid, 4);
    assert_eq!(latency.pairs_excluded, 2);
    assert_eq!(latency.control_missing, 0);
    assert_eq!(latency.intervention_missing, 1);
    assert_eq!(latency.both_missing, 1);
    assert_eq!(latency.sign_test.negative, 4);
    assert_eq!(latency.sign_test.tested, 4);
    assert_eq!(latency.sign_test.p_value, Some(2.0 / 16.0));
    assert_eq!(latency.adjusted_p_value, Some(0.25));
    assert_eq!(latency.decision.status, DecisionStatus::Indeterminate);

    // Serialized report keeps failures and explicit missing values.
    let semantic = report.semantic_json();
    assert!(
        semantic.contains("\"failure\":{\"kind\":\"world_failed\",\"code\":\"injected_failure\"}")
    );
    assert!(semantic.contains(
        "\"status\":\"failed\",\"failure\":{\"kind\":\"world_failed\",\"code\":\"injected_failure\"},\"metrics\":[{\"name\":\"latency\",\"value\":null},{\"name\":\"score\",\"value\":null}]"
    ));
    assert!(semantic.contains("\"name\":\"score\",\"value\":null"));
    assert!(semantic.contains("\"name\":\"latency\",\"value\":null"));
    assert_eq!(semantic.matches("\"run_id\":\"run:fnv1a64:").count(), 12);
}

#[test]
fn insufficient_and_no_valid_pairs_are_explicit_decisions() {
    // All runs fail: no valid pairs for any metric.
    let seeds = matched_range(4);
    let manifest = fixture_manifest(SplitRole::Tuning, seeds.clone());
    let catalog = catalog_for(&seeds);
    let down = |_manifest: &ExperimentManifest, _task: &WorldTask| -> WorldOutcome {
        WorldOutcome::failed("world_down", usage())
    };
    let report = run_experiment(
        &manifest,
        &catalog,
        &down,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap();
    assert_eq!(report.runs().len(), 8);
    for run in report.runs() {
        assert!(matches!(run.status, RunStatus::Failed(_)));
        assert!(run.metrics.values().all(Option::is_none));
    }
    for name in ["score", "latency"] {
        let metric = report.metric(name).unwrap();
        assert_eq!(metric.status, MetricStatus::NoValidPairs);
        assert_eq!(metric.pairs_total, 4);
        assert_eq!(metric.pairs_valid, 0);
        assert_eq!(metric.pairs_excluded, 4);
        assert_eq!(metric.control_missing, 0);
        assert_eq!(metric.intervention_missing, 0);
        assert_eq!(metric.both_missing, 4);
        assert_eq!(metric.valid_pair_fraction, 0.0);
        assert_eq!(metric.control_summary, None);
        assert_eq!(metric.intervention_summary, None);
        assert_eq!(metric.mean_difference, None);
        assert_eq!(metric.oriented_difference, None);
        assert_eq!(metric.bootstrap_interval, None);
        assert_eq!(metric.oriented_interval, None);
        assert_eq!(metric.sign_test.pairs_valid, 0);
        assert_eq!(metric.sign_test.tested, 0);
        assert_eq!(metric.sign_test.p_value, None);
        assert_eq!(metric.positive_sign_rate, None);
        assert_eq!(metric.wilson_interval, None);
        assert_eq!(metric.raw_p_value, None);
        assert_eq!(metric.adjusted_p_value, None);
        assert_eq!(metric.decision.status, DecisionStatus::InsufficientData);
        assert!(!metric.decision.checks.sufficient_valid_pairs);
        assert!(!metric.decision.checks.adjusted_significant);
        assert!(!metric.decision.checks.practical_effect_met);
        assert!(!metric.decision.checks.practical_harm_met);
    }
    let semantic = report.semantic_json();
    assert!(semantic.contains("\"status\":\"no_valid_pairs\""));
    assert!(semantic.contains(
        "\"control_summary\":null,\"intervention_summary\":null,\"mean_difference\":null,\"oriented_difference\":null,\"bootstrap_interval\":null,\"oriented_interval\":null"
    ));
    assert!(semantic.contains(
        "\"positive_sign_rate\":null,\"wilson_interval\":null,\"raw_p_value\":null,\"adjusted_p_value\":null"
    ));
    assert!(semantic.contains("\"p_value\":null"));
    assert_eq!(semantic.matches("\"run_id\":\"run:fnv1a64:").count(), 8);

    // One valid pair out of four is below the declared 0.5 minimum fraction.
    let partial_world = |_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
        let seed = task.seed();
        if seed == 4 {
            let (control_score, control_latency) = control_values(seed);
            let (score, latency) = match task.arm {
                ArmRole::Control => (control_score, control_latency),
                ArmRole::Intervention => (control_score + 5.0, control_latency - 20.0),
            };
            return WorldOutcome::completed(metric_map(Some(score), Some(latency)), usage());
        }
        WorldOutcome::failed("world_down", usage())
    };
    let partial = run_experiment(
        &manifest,
        &catalog,
        &partial_world,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap();
    for name in ["score", "latency"] {
        let metric = partial.metric(name).unwrap();
        assert_eq!(metric.status, MetricStatus::Evaluated);
        assert_eq!(metric.pairs_total, 4);
        assert_eq!(metric.pairs_valid, 1);
        assert_eq!(metric.pairs_excluded, 3);
        assert_eq!(metric.both_missing, 3);
        assert_eq!(metric.valid_pair_fraction, 0.25);
        assert_eq!(metric.sign_test.tested, 1);
        assert_eq!(metric.sign_test.p_value, Some(1.0));
        assert_eq!(metric.adjusted_p_value, Some(1.0));
        assert_eq!(metric.decision.status, DecisionStatus::InsufficientData);
        assert!(!metric.decision.checks.sufficient_valid_pairs);
        assert!(!metric.decision.checks.adjusted_significant);
        assert!(metric.decision.checks.practical_effect_met);
        assert!(metric.decision.checks.bootstrap_excludes_zero_beneficial);
    }
}

#[test]
fn metrics_without_valid_pairs_still_count_in_the_multiple_comparison_family() {
    let seeds = matched_range(10);
    let manifest = fixture_manifest(SplitRole::Tuning, seeds.clone());
    let catalog = catalog_for(&seeds);
    // Every run omits latency on both arms; score still improves by five.
    let world = |_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
        let (control_score, _) = control_values(task.seed());
        let score = match task.arm {
            ArmRole::Control => control_score,
            ArmRole::Intervention => control_score + 5.0,
        };
        WorldOutcome::completed(metric_map(Some(score), None), usage())
    };
    let report = run_experiment(
        &manifest,
        &catalog,
        &world,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap();
    let latency = report.metric("latency").unwrap();
    assert_eq!(latency.status, MetricStatus::NoValidPairs);
    assert_eq!(latency.pairs_valid, 0);
    assert_eq!(latency.raw_p_value, None);
    assert_eq!(latency.adjusted_p_value, None);
    assert_eq!(latency.decision.status, DecisionStatus::InsufficientData);

    let score = report.metric("score").unwrap();
    assert_eq!(score.status, MetricStatus::Evaluated);
    assert_eq!(score.pairs_valid, 10);
    assert_eq!(score.sign_test.p_value, Some(2.0 / 1024.0));
    // Family size is the number of declared metrics (two): the metric with no
    // p-value enters as a placeholder 1.0, so Holm doubles the score p-value.
    assert_eq!(score.adjusted_p_value, Some(4.0 / 1024.0));
    assert_ne!(score.adjusted_p_value, score.raw_p_value);
    assert_eq!(score.decision.status, DecisionStatus::Supported);
}

#[test]
fn all_ties_are_evaluated_without_a_sign_test_p_value() {
    let seeds = matched_range(10);
    let manifest = fixture_manifest(SplitRole::Tuning, seeds.clone());
    let catalog = catalog_for(&seeds);
    // Both arms behave identically: every paired difference is zero.
    let world = |_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
        let (score, latency) = control_values(task.seed());
        WorldOutcome::completed(metric_map(Some(score), Some(latency)), usage())
    };
    let report = run_experiment(
        &manifest,
        &catalog,
        &world,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap();
    for name in ["score", "latency"] {
        let metric = report.metric(name).unwrap();
        assert_eq!(metric.status, MetricStatus::Evaluated);
        assert_eq!(metric.pairs_valid, 10);
        assert_eq!(metric.sign_test.positive, 0);
        assert_eq!(metric.sign_test.negative, 0);
        assert_eq!(metric.sign_test.ties, 10);
        assert_eq!(metric.sign_test.tested, 0);
        assert_eq!(metric.sign_test.p_value, None);
        assert_eq!(metric.mean_difference, Some(0.0));
        assert_eq!(metric.oriented_difference, Some(0.0));
        let interval = metric.bootstrap_interval.unwrap();
        assert_eq!((interval.lower, interval.upper), (0.0, 0.0));
        let oriented = metric.oriented_interval.unwrap();
        assert_eq!((oriented.lower, oriented.upper), (0.0, 0.0));
        assert_eq!(metric.positive_sign_rate, None);
        assert_eq!(metric.wilson_interval, None);
        assert_eq!(metric.raw_p_value, None);
        assert_eq!(metric.adjusted_p_value, None);
        assert_eq!(metric.decision.status, DecisionStatus::Indeterminate);
        assert!(metric.decision.checks.sufficient_valid_pairs);
        assert!(!metric.decision.checks.adjusted_significant);
        assert!(!metric.decision.checks.practical_effect_met);
        assert!(!metric.decision.checks.practical_harm_met);
        assert!(!metric.decision.checks.bootstrap_excludes_zero_beneficial);
        assert!(!metric.decision.checks.bootstrap_excludes_zero_harmful);
    }
}

#[test]
fn harmful_effects_are_classified_harmful() {
    let seeds = matched_range(10);
    let manifest = fixture_manifest(SplitRole::Tuning, seeds.clone());
    let catalog = catalog_for(&seeds);
    let world = |_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
        let (control_score, control_latency) = control_values(task.seed());
        let (score, latency) = match task.arm {
            ArmRole::Control => (control_score, control_latency),
            // Intervention is worse on both metrics.
            ArmRole::Intervention => (control_score - 10.0, control_latency + 20.0),
        };
        WorldOutcome::completed(metric_map(Some(score), Some(latency)), usage())
    };
    let report = run_experiment(
        &manifest,
        &catalog,
        &world,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap();
    let score = report.metric("score").unwrap();
    assert_eq!(score.mean_difference, Some(-10.0));
    assert_eq!(score.oriented_difference, Some(-10.0));
    assert_eq!(score.sign_test.negative, 10);
    assert_eq!(score.sign_test.p_value, Some(2.0 / 1024.0));
    assert_eq!(score.adjusted_p_value, Some(4.0 / 1024.0));
    assert_eq!(score.decision.status, DecisionStatus::Harmful);
    assert!(score.decision.checks.adjusted_significant);
    assert!(!score.decision.checks.practical_effect_met);
    assert!(score.decision.checks.practical_harm_met);
    assert!(!score.decision.checks.bootstrap_excludes_zero_beneficial);
    assert!(score.decision.checks.bootstrap_excludes_zero_harmful);

    let latency = report.metric("latency").unwrap();
    assert_eq!(latency.mean_difference, Some(20.0));
    assert_eq!(latency.oriented_difference, Some(-20.0));
    let oriented = latency.oriented_interval.unwrap();
    assert_eq!((oriented.lower, oriented.upper), (-20.0, -20.0));
    assert_eq!(latency.decision.status, DecisionStatus::Harmful);
    assert!(latency.decision.checks.practical_harm_met);
    assert!(latency.decision.checks.bootstrap_excludes_zero_harmful);
}

#[test]
fn significant_but_small_effects_are_below_practical_effect() {
    let seeds = matched_range(10);
    let manifest = fixture_manifest(SplitRole::Tuning, seeds.clone());
    let catalog = catalog_for(&seeds);
    let world = |_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
        let (control_score, control_latency) = control_values(task.seed());
        let (score, latency) = match task.arm {
            ArmRole::Control => (control_score, control_latency),
            // Both metrics improve by only 0.25, below the 1.0 threshold.
            ArmRole::Intervention => (control_score + 0.25, control_latency - 0.25),
        };
        WorldOutcome::completed(metric_map(Some(score), Some(latency)), usage())
    };
    let report = run_experiment(
        &manifest,
        &catalog,
        &world,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap();
    for name in ["score", "latency"] {
        let metric = report.metric(name).unwrap();
        assert_eq!(metric.sign_test.p_value, Some(2.0 / 1024.0));
        assert_eq!(metric.adjusted_p_value, Some(4.0 / 1024.0));
        assert_close(metric.oriented_difference.unwrap(), 0.25, 1e-12);
        assert_eq!(metric.decision.status, DecisionStatus::BelowPracticalEffect);
        assert!(metric.decision.checks.sufficient_valid_pairs);
        assert!(metric.decision.checks.adjusted_significant);
        assert!(!metric.decision.checks.practical_effect_met);
        assert!(!metric.decision.checks.practical_harm_met);
        assert!(metric.decision.checks.bootstrap_excludes_zero_beneficial);
        assert!(!metric.decision.checks.bootstrap_excludes_zero_harmful);
    }
}

#[test]
fn significant_effect_with_interval_including_zero_is_indeterminate() {
    let seeds = matched_range(10);
    let manifest = fixture_manifest(SplitRole::Tuning, seeds.clone());
    let catalog = catalog_for(&seeds);
    // Nine pairs improve by ten, one pair regresses by fifty. The sign test is
    // significant (9 vs 1) and the point estimate is practically meaningful,
    // but the bootstrap interval spans zero.
    let world = |_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
        let seed = task.seed();
        let (score, latency) = match task.arm {
            ArmRole::Control => (50.0, 1_000.0),
            ArmRole::Intervention if seed == 10 => (0.0, 1_050.0),
            ArmRole::Intervention => (60.0, 990.0),
        };
        WorldOutcome::completed(metric_map(Some(score), Some(latency)), usage())
    };
    let report = run_experiment(
        &manifest,
        &catalog,
        &world,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap();
    for name in ["score", "latency"] {
        let metric = report.metric(name).unwrap();
        assert_eq!(metric.sign_test.p_value, Some(22.0 / 1024.0));
        assert_eq!(metric.adjusted_p_value, Some(44.0 / 1024.0));
        assert_eq!(metric.oriented_difference, Some(4.0));
        assert_eq!(metric.decision.status, DecisionStatus::Indeterminate);
        assert!(metric.decision.checks.sufficient_valid_pairs);
        assert!(metric.decision.checks.adjusted_significant);
        assert!(metric.decision.checks.practical_effect_met);
        assert!(!metric.decision.checks.practical_harm_met);
        assert!(!metric.decision.checks.bootstrap_excludes_zero_beneficial);
        assert!(!metric.decision.checks.bootstrap_excludes_zero_harmful);
    }
}

#[test]
fn non_significant_effects_are_never_reported_as_supported() {
    let seeds = matched_range(10);
    let manifest = fixture_manifest(SplitRole::Tuning, seeds.clone());
    let catalog = catalog_for(&seeds);
    // Score has six positive and four negative raw differences; latency, whose
    // intervention moves in the opposite raw direction, has four positive and
    // six negative. Both give the same two-sided sign p = 772/1024.
    let world = |_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
        let seed = task.seed();
        let (control_score, control_latency) = control_values(seed);
        let magnitude = if seed <= 6 { 10.0 } else { -10.0 };
        let (score, latency) = match task.arm {
            ArmRole::Control => (control_score, control_latency),
            ArmRole::Intervention => (control_score + magnitude, control_latency - magnitude),
        };
        WorldOutcome::completed(metric_map(Some(score), Some(latency)), usage())
    };
    let report = run_experiment(
        &manifest,
        &catalog,
        &world,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap();
    for (name, (positive, negative)) in [("score", (6, 4)), ("latency", (4, 6))] {
        let metric = report.metric(name).unwrap();
        assert_eq!(metric.sign_test.positive, positive);
        assert_eq!(metric.sign_test.negative, negative);
        assert_eq!(metric.sign_test.p_value, Some(772.0 / 1024.0));
        assert_eq!(metric.adjusted_p_value, Some(1.0));
        assert_eq!(metric.oriented_difference, Some(2.0));
        assert_eq!(metric.decision.status, DecisionStatus::Indeterminate);
        assert!(metric.decision.checks.sufficient_valid_pairs);
        assert!(!metric.decision.checks.adjusted_significant);
        assert!(metric.decision.checks.practical_effect_met);
    }
}

#[test]
fn legacy_estimator_conventions_are_preserved_in_reports() {
    let seeds = matched_range(10);
    let standard_manifest = fixture_manifest(SplitRole::Tuning, seeds.clone());
    let mut legacy_spec = base_spec(SplitRole::Tuning, seeds.clone());
    legacy_spec.estimator = EstimatorVersion::LegacyV1;
    let legacy_manifest = ExperimentManifest::validate(legacy_spec).unwrap();
    let catalog = catalog_for(&seeds);
    // Seed 10 has identical arms: a tie under both estimators.
    let world = |_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
        let seed = task.seed();
        let (control_score, control_latency) = control_values(seed);
        let (score, latency) = match task.arm {
            ArmRole::Control => (control_score, control_latency),
            ArmRole::Intervention if seed == 10 => (control_score, control_latency),
            ArmRole::Intervention => (control_score + 5.0, control_latency - 20.0),
        };
        WorldOutcome::completed(metric_map(Some(score), Some(latency)), usage())
    };
    let options = ExecutionOptions::serial("synthetic-runner");
    let standard_report = run_experiment(&standard_manifest, &catalog, &world, &options).unwrap();
    let legacy_report = run_experiment(&legacy_manifest, &catalog, &world, &options).unwrap();

    assert_eq!(standard_report.estimator(), EstimatorVersion::StandardV1);
    assert_eq!(legacy_report.estimator(), EstimatorVersion::LegacyV1);
    assert!(
        standard_report
            .semantic_json()
            .contains("\"estimator\":\"standard_v1\"")
    );
    assert!(
        legacy_report
            .semantic_json()
            .contains("\"estimator\":\"legacy_v1\"")
    );

    // Standard: ties excluded from the binomial test.
    let standard_score = standard_report.metric("score").unwrap();
    assert_eq!(standard_score.sign_test.positive, 9);
    assert_eq!(standard_score.sign_test.ties, 1);
    assert_eq!(standard_score.sign_test.tested, 9);
    assert_eq!(standard_score.sign_test.p_value, Some(2.0 / 512.0));
    assert_eq!(standard_score.adjusted_p_value, Some(4.0 / 512.0));
    let standard_latency = standard_report.metric("latency").unwrap();
    assert_eq!(standard_latency.sign_test.negative, 9);
    assert_eq!(standard_latency.sign_test.ties, 1);
    assert_eq!(standard_latency.sign_test.tested, 9);
    assert_eq!(standard_latency.sign_test.p_value, Some(2.0 / 512.0));
    assert_eq!(standard_latency.adjusted_p_value, Some(4.0 / 512.0));

    // Legacy: ties folded into the non-positive side, tested includes ties.
    let legacy_score = legacy_report.metric("score").unwrap();
    assert_eq!(legacy_score.sign_test.positive, 9);
    assert_eq!(legacy_score.sign_test.negative, 0);
    assert_eq!(legacy_score.sign_test.ties, 1);
    assert_eq!(legacy_score.sign_test.tested, 10);
    assert_eq!(legacy_score.sign_test.pairs_valid, 10);
    // 2 * (C(10,0) + C(10,1)) / 2^10 = 22/1024 for 9 vs 1 non-positive.
    assert_eq!(legacy_score.sign_test.p_value, Some(22.0 / 1024.0));
    // Holm family sorted: latency p = 2/1024 first (*2 = 4/1024), then score
    // p = 22/1024 (multiplier 1) -> adjusted 22/1024.
    let legacy_latency = legacy_report.metric("latency").unwrap();
    assert_eq!(legacy_latency.sign_test.positive, 0);
    assert_eq!(legacy_latency.sign_test.negative, 9);
    assert_eq!(legacy_latency.sign_test.ties, 1);
    assert_eq!(legacy_latency.sign_test.tested, 10);
    assert_eq!(legacy_latency.sign_test.p_value, Some(2.0 / 1024.0));
    assert_eq!(legacy_latency.adjusted_p_value, Some(4.0 / 1024.0));
    assert_eq!(legacy_score.adjusted_p_value, Some(22.0 / 1024.0));

    // Legacy nearest-rank quartiles vs standard linear interpolation on the
    // same control score values [50,50,50,51,51,51,51,52,52,52].
    let legacy_summary = legacy_score.control_summary.unwrap();
    assert_eq!(legacy_summary.p25, 50.0);
    assert_eq!(legacy_summary.median, 51.0);
    assert_eq!(legacy_summary.p75, 52.0);
    let standard_summary = standard_score.control_summary.unwrap();
    assert_eq!(standard_summary.p25, 50.25);
    assert_eq!(standard_summary.median, 51.0);
    assert_eq!(standard_summary.p75, 51.75);
    assert_eq!(legacy_summary.mean, standard_summary.mean);

    assert_eq!(legacy_score.decision.status, DecisionStatus::Supported);
    assert_eq!(legacy_latency.decision.status, DecisionStatus::Supported);
}

#[test]
fn run_experiment_rejects_holdout_tuning_before_any_world_run() {
    let catalog = SplitCatalog::new(
        "fixture-split",
        1,
        vec![SeedPair::matched(1), SeedPair::matched(2)],
        vec![SeedPair::matched(3)],
        vec![SeedPair::matched(4), SeedPair::matched(5)],
    )
    .unwrap();
    let counter = AtomicUsize::new(0);
    let counting_world = |_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
        counter.fetch_add(1, Ordering::SeqCst);
        supporting_world(_manifest, task)
    };

    // Holdout seed smuggled into a tuning manifest.
    let violating = fixture_manifest(
        SplitRole::Tuning,
        vec![
            SeedPair::matched(1),
            SeedPair::matched(2),
            SeedPair::matched(4),
        ],
    );
    let error = run_experiment(
        &violating,
        &catalog,
        &counting_world,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap_err();
    assert_eq!(
        error,
        ExperimentError::Split(SplitError::HoldoutTuningViolation {
            pair: SeedPair::matched(4),
            requested_role: SplitRole::Tuning,
        })
    );
    assert_eq!(counter.load(Ordering::SeqCst), 0);

    // Missing declared tuning pair.
    let missing = fixture_manifest(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    let error = run_experiment(
        &missing,
        &catalog,
        &counting_world,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap_err();
    assert_eq!(
        error,
        ExperimentError::Split(SplitError::MissingSeedPair {
            pair: SeedPair::matched(2),
            role: SplitRole::Tuning,
        })
    );
    assert_eq!(counter.load(Ordering::SeqCst), 0);

    // Correct split identity and population proceeds.
    let valid = fixture_manifest(
        SplitRole::Tuning,
        vec![SeedPair::matched(2), SeedPair::matched(1)],
    );
    let report = run_experiment(
        &valid,
        &catalog,
        &counting_world,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap();
    assert_eq!(report.runs().len(), 4);
    assert_eq!(counter.load(Ordering::SeqCst), 4);
}

#[test]
fn assemble_report_fails_closed_on_malformed_batches() {
    let seeds = matched_range(2);
    let manifest = fixture_manifest(SplitRole::Tuning, seeds);
    let batch = execute(
        &manifest,
        &supporting_world,
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap();
    let report = assemble_report(&manifest, &batch).unwrap();
    assert_eq!(report.runs().len(), 4);

    let mut missing = batch.clone();
    missing.runs.pop();
    assert_eq!(
        assemble_report(&manifest, &missing).unwrap_err(),
        ReportError::MissingRun {
            pair: SeedPair::matched(2),
            arm: ArmRole::Intervention,
        }
    );

    let mut duplicate = batch.clone();
    duplicate.runs.push(duplicate.runs[0].clone());
    assert_eq!(
        assemble_report(&manifest, &duplicate).unwrap_err(),
        ReportError::DuplicateRun {
            pair: SeedPair::matched(1),
            arm: ArmRole::Control,
        }
    );

    let mut unexpected = batch.clone();
    let mut extra = unexpected.runs[0].clone();
    extra.pair = SeedPair::matched(3);
    unexpected.runs.push(extra);
    assert_eq!(
        assemble_report(&manifest, &unexpected).unwrap_err(),
        ReportError::UnexpectedRun {
            pair: SeedPair::matched(3),
            arm: ArmRole::Control,
        }
    );

    let mut wrong_id = batch.clone();
    let expected_id = wrong_id.runs[0].run_id.clone();
    let found_id = SemanticRunId::compute(&manifest, ArmRole::Intervention, SeedPair::matched(1));
    wrong_id.runs[0].run_id = found_id.clone();
    assert_eq!(
        assemble_report(&manifest, &wrong_id).unwrap_err(),
        ReportError::RunIdMismatch {
            expected: expected_id,
            found: found_id,
        }
    );

    let mut wrong_index = batch.clone();
    wrong_index.runs[0].pair_index = 1;
    assert_eq!(
        assemble_report(&manifest, &wrong_index).unwrap_err(),
        ReportError::PairIndexMismatch {
            pair: SeedPair::matched(1),
            arm: ArmRole::Control,
            expected: 0,
            found: 1,
        }
    );

    let mut undeclared = batch.clone();
    undeclared.runs[0]
        .metrics
        .insert(String::from("extra"), Some(1.0));
    assert_eq!(
        assemble_report(&manifest, &undeclared).unwrap_err(),
        ReportError::UndeclaredMetric {
            metric: String::from("extra"),
            pair: SeedPair::matched(1),
            arm: ArmRole::Control,
        }
    );

    let mut missing_entry = batch.clone();
    missing_entry.runs[0].metrics.remove("score");
    assert_eq!(
        assemble_report(&manifest, &missing_entry).unwrap_err(),
        ReportError::MissingMetricEntry {
            metric: String::from("score"),
            pair: SeedPair::matched(1),
            arm: ArmRole::Control,
        }
    );

    let mut nonfinite = batch.clone();
    nonfinite.runs[0]
        .metrics
        .insert(String::from("score"), Some(f64::NAN));
    assert_eq!(
        assemble_report(&manifest, &nonfinite).unwrap_err(),
        ReportError::NonFiniteMetric {
            metric: String::from("score"),
            pair: SeedPair::matched(1),
            arm: ArmRole::Control,
        }
    );

    let mut out_of_range = batch.clone();
    out_of_range.runs[0]
        .metrics
        .insert(String::from("score"), Some(101.0));
    assert_eq!(
        assemble_report(&manifest, &out_of_range).unwrap_err(),
        ReportError::MetricOutOfRange {
            metric: String::from("score"),
            pair: SeedPair::matched(1),
            arm: ArmRole::Control,
            value: 101.0,
            range: MetricRange {
                min: 0.0,
                max: 100.0,
            },
        }
    );

    let mut failed_with_value = batch.clone();
    failed_with_value.runs[0].status = RunStatus::Failed(RunFailure::WorldFailed {
        code: String::from("forced"),
    });
    failed_with_value.runs[0]
        .metrics
        .insert(String::from("latency"), None);
    assert_eq!(
        assemble_report(&manifest, &failed_with_value).unwrap_err(),
        ReportError::FailedRunHasValue {
            metric: String::from("score"),
            pair: SeedPair::matched(1),
            arm: ArmRole::Control,
        }
    );

    let mut over_budget = batch.clone();
    over_budget.runs[0].usage = ResourceUsage {
        cpu_millis: 501,
        actions: 20,
    };
    assert_eq!(
        assemble_report(&manifest, &over_budget).unwrap_err(),
        ReportError::CompletedRunBudgetExceeded {
            pair: SeedPair::matched(1),
            arm: ArmRole::Control,
            exceeded: BudgetExceeded {
                resource: ResourceKind::CpuMillis,
                used: 501,
                limit: 500,
            },
        }
    );

    // A batch with a failed run and explicit missing metrics assembles fine
    // and keeps all declared runs.
    let failed_batch = execute(
        &manifest,
        &|_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
            if task.pair == SeedPair::matched(2) && task.arm == ArmRole::Intervention {
                WorldOutcome::failed("flaky", usage())
            } else {
                supporting_world(_manifest, task)
            }
        },
        &ExecutionOptions::serial("synthetic-runner"),
    )
    .unwrap();
    let failed_report = assemble_report(&manifest, &failed_batch).unwrap();
    assert_eq!(failed_report.runs().len(), 4);
    let score = failed_report.metric("score").unwrap();
    assert_eq!(score.pairs_total, 2);
    assert_eq!(score.pairs_valid, 1);
    assert_eq!(score.pairs_excluded, 1);
    assert_eq!(score.control_missing, 0);
    assert_eq!(score.intervention_missing, 1);
    assert_eq!(score.both_missing, 0);
    let latency = failed_report.metric("latency").unwrap();
    assert_eq!(latency.pairs_valid, 1);
    assert_eq!(latency.intervention_missing, 1);
    assert_eq!(latency.control_missing, 0);
    assert_eq!(latency.both_missing, 0);
    // One valid positive pair is below the 0.5 threshold? 1/2 = 0.5 is met,
    // but the sign p of one observation is 1.0, so the decision is
    // indeterminate rather than supported.
    assert_eq!(score.valid_pair_fraction, 0.5);
    assert_eq!(score.sign_test.p_value, Some(1.0));
    assert_eq!(score.decision.status, DecisionStatus::Indeterminate);
}

#[test]
fn custom_threshold_changes_decision_without_changing_estimates() {
    let seeds = matched_range(10);
    let mut spec = base_spec(SplitRole::Tuning, seeds.clone());
    spec.decision_threshold = DecisionThreshold {
        alpha: 0.01,
        practical_effect: 1.0,
        min_valid_pair_fraction: 0.5,
    };
    let strict_manifest = ExperimentManifest::validate(spec).unwrap();
    let default_manifest = fixture_manifest(SplitRole::Tuning, seeds.clone());
    let catalog = catalog_for(&seeds);
    let options = ExecutionOptions::serial("synthetic-runner");
    let default_report =
        run_experiment(&default_manifest, &catalog, &supporting_world, &options).unwrap();
    let strict_report =
        run_experiment(&strict_manifest, &catalog, &supporting_world, &options).unwrap();
    let default_score = default_report.metric("score").unwrap();
    let strict_score = strict_report.metric("score").unwrap();
    // Estimates and p-values are identical; only the decision gate changes.
    assert_eq!(default_score.sign_test, strict_score.sign_test);
    assert_eq!(default_score.adjusted_p_value, Some(4.0 / 1024.0));
    assert_eq!(
        default_score.adjusted_p_value,
        strict_score.adjusted_p_value
    );
    assert!(default_score.decision.checks.adjusted_significant);
    // 4/1024 = 0.00390625 is still below alpha 0.01, so this stays supported.
    assert!(strict_score.decision.checks.adjusted_significant);
    assert_eq!(default_score.decision.status, DecisionStatus::Supported);
    assert_eq!(strict_score.decision.status, DecisionStatus::Supported);

    let mut very_strict = base_spec(SplitRole::Tuning, seeds);
    very_strict.decision_threshold = DecisionThreshold {
        alpha: 0.001,
        practical_effect: 1.0,
        min_valid_pair_fraction: 0.5,
    };
    let very_strict_manifest = ExperimentManifest::validate(very_strict).unwrap();
    let very_strict_report =
        run_experiment(&very_strict_manifest, &catalog, &supporting_world, &options).unwrap();
    let very_strict_score = very_strict_report.metric("score").unwrap();
    assert_eq!(very_strict_score.adjusted_p_value, Some(4.0 / 1024.0));
    assert!(!very_strict_score.decision.checks.adjusted_significant);
    assert_eq!(
        very_strict_score.decision.status,
        DecisionStatus::Indeterminate
    );

    // Fixed decimal places constant is nine for all serialized floats.
    assert_eq!(CANONICAL_DECIMAL_PLACES, 9);
    assert!(
        default_report
            .semantic_json()
            .contains("\"mean_difference\":5.000000000")
    );
}
