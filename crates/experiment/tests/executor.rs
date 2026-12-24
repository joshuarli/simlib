//! Serial and bounded-parallel executor tests.

mod common;

use std::collections::BTreeMap;

use common::{base_spec, fixture_manifest};
use sim_experiment::executor::{
    ExecutionError, ExecutionOptions, RunFailure, RunStatus, SemanticRunId, WorkerCount, World,
    WorldFailure, WorldOutcome, WorldTask, execute,
};
use sim_experiment::manifest::{
    ArmRole, BudgetExceeded, ExperimentManifest, MetricRange, ResourceKind, ResourceUsage,
    SeedPair, SplitRole,
};

fn metrics(score: f64, latency: f64) -> BTreeMap<String, f64> {
    let mut map = BTreeMap::new();
    map.insert(String::from("latency"), latency);
    map.insert(String::from("score"), score);
    map
}

/// Deterministic synthetic world: intervention improves score by five points
/// and reduces latency by twenty milliseconds relative to control.
fn synthetic_world(_manifest: &ExperimentManifest, task: &WorldTask) -> WorldOutcome {
    let seed = task.seed();
    let (score_bonus, latency_bonus) = match task.arm {
        ArmRole::Control => (0.0, 30.0),
        ArmRole::Intervention => (5.0, 10.0),
    };
    let score = 40.0 + (seed % 17) as f64 + score_bonus;
    let latency = 1_000.0 + (seed % 23) as f64 * 2.0 + latency_bonus;
    let usage = ResourceUsage {
        cpu_millis: 10 + seed % 5,
        actions: 50 + seed % 7,
    };
    WorldOutcome::completed(metrics(score, latency), usage)
}

#[test]
fn serial_and_bounded_parallel_produce_identical_semantic_runs() {
    let manifest = fixture_manifest(
        SplitRole::Qualification,
        vec![
            SeedPair::matched(11),
            SeedPair::matched(30),
            SeedPair::matched(7),
            SeedPair::matched(4),
            SeedPair::matched(19),
            SeedPair::matched(2),
        ],
    );
    let serial = execute(
        &manifest,
        &synthetic_world,
        &ExecutionOptions::serial("synthetic-local"),
    )
    .unwrap();
    let bounded_four = execute(
        &manifest,
        &synthetic_world,
        &ExecutionOptions::bounded(4, "synthetic-local"),
    )
    .unwrap();
    // Non-divisible worker count: 12 tasks split across exactly 5 threads.
    let bounded_five = execute(
        &manifest,
        &synthetic_world,
        &ExecutionOptions::bounded(5, "synthetic-local"),
    )
    .unwrap();
    let bounded_one = execute(
        &manifest,
        &synthetic_world,
        &ExecutionOptions::bounded(1, "synthetic-local"),
    )
    .unwrap();
    let bounded_huge = execute(
        &manifest,
        &synthetic_world,
        &ExecutionOptions::bounded(100, "synthetic-local"),
    )
    .unwrap();

    // Canonical order: ascending seed pairs, control then intervention.
    let expected_pairs = [2, 4, 7, 11, 19, 30];
    assert_eq!(serial.runs.len(), expected_pairs.len() * 2);
    for (index, run) in serial.runs.iter().enumerate() {
        let pair_index = index / 2;
        assert_eq!(run.pair, SeedPair::matched(expected_pairs[pair_index]));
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
        assert!(run.metrics.values().all(Option::is_some));
        assert_eq!(
            run.run_id,
            SemanticRunId::compute(&manifest, run.arm, run.pair)
        );
    }

    assert_eq!(serial.runs, bounded_one.runs);
    assert_eq!(serial.runs, bounded_four.runs);
    assert_eq!(serial.runs, bounded_five.runs);
    assert_eq!(serial.runs, bounded_huge.runs);

    assert_eq!(serial.receipt.configured_workers, 1);
    assert_eq!(serial.receipt.executed_workers, 1);
    assert_eq!(bounded_one.receipt.configured_workers, 1);
    assert_eq!(bounded_one.receipt.executed_workers, 1);
    assert_eq!(bounded_four.receipt.configured_workers, 4);
    assert_eq!(bounded_four.receipt.executed_workers, 4);
    assert_eq!(bounded_five.receipt.configured_workers, 5);
    assert_eq!(bounded_five.receipt.executed_workers, 5);
    assert_eq!(bounded_huge.receipt.configured_workers, 100);
    assert_eq!(bounded_huge.receipt.executed_workers, 12);
    for batch in [
        &serial,
        &bounded_one,
        &bounded_four,
        &bounded_five,
        &bounded_huge,
    ] {
        assert_eq!(batch.receipt.run_count, 12);
        assert_eq!(
            batch.receipt.manifest_semantic_digest,
            manifest.semantic_digest()
        );
        assert_eq!(batch.receipt.manifest_full_digest, manifest.full_digest());
        assert_eq!(batch.receipt.machine, "synthetic-local");
        assert_eq!(batch.receipt.elapsed_millis, None);
    }
}

#[test]
fn execution_order_is_independent_of_declaration_order() {
    let forward_pairs = vec![
        SeedPair::matched(3),
        SeedPair::matched(12),
        SeedPair::matched(8),
    ];
    let mut reverse_pairs = forward_pairs.clone();
    reverse_pairs.reverse();
    let manifest_forward = fixture_manifest(SplitRole::Tuning, forward_pairs);
    let manifest_reverse = fixture_manifest(SplitRole::Tuning, reverse_pairs);
    assert_eq!(
        manifest_forward.semantic_digest(),
        manifest_reverse.semantic_digest()
    );
    let forward = execute(
        &manifest_forward,
        &synthetic_world,
        &ExecutionOptions::serial("synthetic-local"),
    )
    .unwrap();
    let reverse = execute(
        &manifest_reverse,
        &synthetic_world,
        &ExecutionOptions::bounded(3, "synthetic-local"),
    )
    .unwrap();
    assert_eq!(forward.runs, reverse.runs);
    assert_eq!(
        forward
            .runs
            .iter()
            .map(|run| run.pair_index)
            .collect::<Vec<_>>(),
        vec![0, 0, 1, 1, 2, 2]
    );
    let seeds: Vec<u64> = forward
        .runs
        .iter()
        .map(|run| run.pair.control_seed)
        .collect();
    assert_eq!(seeds, vec![3, 3, 8, 8, 12, 12]);
}

#[test]
fn receipt_metadata_never_changes_semantic_run_ids() {
    let mut spec = base_spec(SplitRole::Tuning, vec![SeedPair::matched(5)]);
    let baseline = ExperimentManifest::validate(spec.clone()).unwrap();
    let options_serial = ExecutionOptions {
        workers: WorkerCount::Serial,
        machine: String::from("machine-a"),
        elapsed_millis: Some(12),
    };
    let options_parallel = ExecutionOptions {
        workers: WorkerCount::Bounded(8),
        machine: String::from("machine-b"),
        elapsed_millis: Some(9_999),
    };
    let first = execute(&baseline, &synthetic_world, &options_serial).unwrap();
    let second = execute(&baseline, &synthetic_world, &options_parallel).unwrap();
    assert_eq!(first.runs, second.runs);
    assert_ne!(first.receipt, second.receipt);
    assert_eq!(first.receipt.machine, "machine-a");
    assert_eq!(first.receipt.elapsed_millis, Some(12));
    assert_eq!(second.receipt.machine, "machine-b");
    assert_eq!(second.receipt.elapsed_millis, Some(9_999));

    // Environment and provenance live in the full digest only, so changing
    // them leaves semantic run IDs identical while the receipt full digest
    // changes.
    spec.environment.target = String::from("other-target");
    spec.provenance.license = String::from("MIT");
    let other_environment = ExperimentManifest::validate(spec).unwrap();
    assert_ne!(baseline.full_digest(), other_environment.full_digest());
    let third = execute(
        &other_environment,
        &synthetic_world,
        &ExecutionOptions::serial("machine-c"),
    )
    .unwrap();
    assert_eq!(first.runs, third.runs);
    assert_eq!(first.receipt.manifest_full_digest, baseline.full_digest());
    assert_eq!(
        third.receipt.manifest_full_digest,
        other_environment.full_digest()
    );
}

#[test]
fn budget_is_enforced_actively_and_failed_runs_are_explicit() {
    let manifest = fixture_manifest(
        SplitRole::Tuning,
        vec![
            SeedPair::matched(1),
            SeedPair::matched(2),
            SeedPair::matched(3),
            SeedPair::matched(4),
        ],
    );
    let world = |_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
        let seed = task.seed();
        let usage = match seed {
            1 => ResourceUsage {
                cpu_millis: 501,
                actions: 10,
            },
            2 => ResourceUsage {
                cpu_millis: 10,
                actions: 1_001,
            },
            3 => ResourceUsage {
                cpu_millis: 500,
                actions: 1_000,
            },
            _ => ResourceUsage {
                cpu_millis: 9_999,
                actions: 10,
            },
        };
        if seed == 4 {
            // The world reports a failure but also overspends; active budget
            // validation rejects the run before the failure code is trusted.
            let mut outcome = WorldOutcome::failed("deterministic_fault", usage);
            outcome.metrics = metrics(50.0, 500.0);
            return outcome;
        }
        WorldOutcome::completed(metrics(50.0, 500.0), usage)
    };
    let batch = execute(
        &manifest,
        &world,
        &ExecutionOptions::serial("synthetic-local"),
    )
    .unwrap();
    assert_eq!(batch.runs.len(), 8);

    for run in &batch.runs {
        match run.pair.control_seed {
            1 => {
                assert_eq!(
                    run.status,
                    RunStatus::Failed(RunFailure::BudgetExceeded(BudgetExceeded {
                        resource: ResourceKind::CpuMillis,
                        used: 501,
                        limit: 500,
                    }))
                );
                assert!(
                    run.metrics.values().all(Option::is_none),
                    "failed runs keep all declared metrics explicitly missing"
                );
                assert_eq!(run.usage.cpu_millis, 501);
                assert!(
                    matches!(&run.status, RunStatus::Failed(failure) if failure.kind() == "budget_exceeded")
                );
            }
            2 => {
                assert_eq!(
                    run.status,
                    RunStatus::Failed(RunFailure::BudgetExceeded(BudgetExceeded {
                        resource: ResourceKind::Actions,
                        used: 1_001,
                        limit: 1_000,
                    }))
                );
                assert!(run.metrics.values().all(Option::is_none));
                let RunStatus::Failed(failure) = &run.status else {
                    unreachable!();
                };
                assert_eq!(
                    failure.budget_exceeded(),
                    Some(&BudgetExceeded {
                        resource: ResourceKind::Actions,
                        used: 1_001,
                        limit: 1_000,
                    })
                );
            }
            3 => {
                // Exact budget equality is accepted.
                assert_eq!(run.status, RunStatus::Completed);
                assert!(run.metrics.values().all(Option::is_some));
            }
            _ => {
                assert_eq!(
                    run.status,
                    RunStatus::Failed(RunFailure::BudgetExceeded(BudgetExceeded {
                        resource: ResourceKind::CpuMillis,
                        used: 9_999,
                        limit: 500,
                    }))
                );
                assert!(run.metrics.values().all(Option::is_none));
            }
        }
        // Failed runs keep stable semantic identity and canonical metadata.
        assert_eq!(
            run.run_id,
            SemanticRunId::compute(&manifest, run.arm, run.pair)
        );
    }
}

#[test]
fn world_failures_and_invalid_outputs_are_reported_explicitly() {
    let manifest = fixture_manifest(
        SplitRole::Tuning,
        vec![
            SeedPair::matched(1),
            SeedPair::matched(2),
            SeedPair::matched(3),
            SeedPair::matched(4),
            SeedPair::matched(5),
            SeedPair::matched(6),
        ],
    );
    let world = |_manifest: &ExperimentManifest, task: &WorldTask| -> WorldOutcome {
        let seed = task.seed();
        let usage = ResourceUsage {
            cpu_millis: 5,
            actions: 6,
        };
        match seed {
            1 => {
                let mut outcome = WorldOutcome::failed("deterministic_fault", usage);
                outcome.metrics = metrics(50.0, 500.0);
                outcome
            }
            2 => WorldOutcome {
                metrics: metrics(50.0, 500.0),
                usage,
                failure: Some(WorldFailure::new("bad code")),
            },
            3 => {
                let mut values = metrics(50.0, 500.0);
                values.insert(String::from("undeclared"), 1.0);
                WorldOutcome::completed(values, usage)
            }
            4 => WorldOutcome::completed(metrics(f64::NAN, 500.0), usage),
            5 => WorldOutcome::completed(metrics(50.0, 10_001.0), usage),
            _ => {
                // Declared metric intentionally omitted: explicit missing
                // value, not an implicit zero and not a failed run.
                let mut values = BTreeMap::new();
                values.insert(String::from("score"), 50.0);
                WorldOutcome::completed(values, usage)
            }
        }
    };
    let batch = execute(
        &manifest,
        &world,
        &ExecutionOptions::serial("synthetic-local"),
    )
    .unwrap();
    assert_eq!(batch.runs.len(), 12);
    for run in &batch.runs {
        match run.pair.control_seed {
            1 => {
                assert_eq!(
                    run.status,
                    RunStatus::Failed(RunFailure::WorldFailed {
                        code: String::from("deterministic_fault"),
                    })
                );
                assert!(run.metrics.values().all(Option::is_none));
            }
            2 => {
                assert_eq!(
                    run.status,
                    RunStatus::Failed(RunFailure::InvalidWorldFailureCode {
                        code: String::from("bad code"),
                    })
                );
                assert!(run.metrics.values().all(Option::is_none));
            }
            3 => {
                assert_eq!(
                    run.status,
                    RunStatus::Failed(RunFailure::UnknownMetric {
                        metric: String::from("undeclared"),
                    })
                );
                assert!(run.metrics.values().all(Option::is_none));
            }
            4 => {
                assert_eq!(
                    run.status,
                    RunStatus::Failed(RunFailure::NonFiniteMetric {
                        metric: String::from("score"),
                    })
                );
                assert!(run.metrics.values().all(Option::is_none));
            }
            5 => {
                assert_eq!(
                    run.status,
                    RunStatus::Failed(RunFailure::MetricOutOfRange {
                        metric: String::from("latency"),
                        value: 10_001.0,
                        range: MetricRange {
                            min: 0.0,
                            max: 10_000.0,
                        },
                    })
                );
                assert!(run.metrics.values().all(Option::is_none));
            }
            _ => {
                assert_eq!(run.status, RunStatus::Completed);
                assert_eq!(run.metrics.get("score"), Some(&Some(50.0)));
                assert_eq!(run.metrics.get("latency"), Some(&None));
            }
        }
        let RunStatus::Failed(failure) = &run.status else {
            continue;
        };
        assert!(matches!(
            failure.kind(),
            "world_failed"
                | "invalid_world_failure_code"
                | "unknown_metric"
                | "non_finite_metric"
                | "metric_out_of_range"
        ));
    }
}

#[test]
fn invalid_execution_options_fail_closed() {
    let manifest = fixture_manifest(SplitRole::Tuning, vec![SeedPair::matched(1)]);
    assert_eq!(
        execute(
            &manifest,
            &synthetic_world,
            &ExecutionOptions::bounded(0, "synthetic-local"),
        )
        .unwrap_err(),
        ExecutionError::ZeroWorkers
    );
    assert_eq!(
        execute(&manifest, &synthetic_world, &ExecutionOptions::serial(""),).unwrap_err(),
        ExecutionError::InvalidMetadata {
            field: "machine",
            reason: "must not be empty",
        }
    );
    assert_eq!(
        execute(
            &manifest,
            &synthetic_world,
            &ExecutionOptions::bounded(2, "line\nbreak"),
        )
        .unwrap_err(),
        ExecutionError::InvalidMetadata {
            field: "machine",
            reason: "must not contain control characters",
        }
    );
}

#[test]
fn semantic_run_id_depends_only_on_design_arm_and_pair() {
    let manifest = fixture_manifest(SplitRole::Tuning, vec![SeedPair::matched(5)]);
    let pair = SeedPair::matched(5);
    let control = SemanticRunId::compute(&manifest, ArmRole::Control, pair);
    let intervention = SemanticRunId::compute(&manifest, ArmRole::Intervention, pair);
    let other_pair = SemanticRunId::compute(&manifest, ArmRole::Control, SeedPair::matched(6));
    assert_eq!(control.as_str(), control.to_string());
    let hex = control
        .as_str()
        .strip_prefix("run:fnv1a64:")
        .expect("semantic run id prefix");
    assert_eq!(hex.len(), 16);
    assert!(
        hex.bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    );
    assert_ne!(control, intervention);
    assert_ne!(control, other_pair);
    assert_eq!(
        control,
        SemanticRunId::compute(&manifest, ArmRole::Control, pair)
    );

    let mut other_rules = base_spec(SplitRole::Tuning, vec![SeedPair::matched(5)]);
    other_rules.ruleset.version = String::from("2026-02");
    let other_rules = ExperimentManifest::validate(other_rules).unwrap();
    assert_ne!(manifest.semantic_digest(), other_rules.semantic_digest());
    assert_ne!(
        control,
        SemanticRunId::compute(&other_rules, ArmRole::Control, pair)
    );

    let mut other_environment = base_spec(SplitRole::Tuning, vec![SeedPair::matched(5)]);
    other_environment.environment.target = String::from("another-machine");
    let other_environment = ExperimentManifest::validate(other_environment).unwrap();
    assert_eq!(
        manifest.semantic_digest(),
        other_environment.semantic_digest()
    );
    assert_eq!(
        control,
        SemanticRunId::compute(&other_environment, ArmRole::Control, pair)
    );
}

#[test]
fn world_trait_object_is_usable_directly() {
    struct CountingWorld;
    impl World for CountingWorld {
        fn run(&self, _manifest: &ExperimentManifest, task: &WorldTask) -> WorldOutcome {
            let usage = ResourceUsage {
                cpu_millis: 1,
                actions: 1,
            };
            WorldOutcome::completed(metrics(10.0 + task.seed() as f64, 50.0), usage)
        }
    }
    let manifest = fixture_manifest(SplitRole::Tuning, vec![SeedPair::matched(3)]);
    let world = CountingWorld;
    let batch = execute(
        &manifest,
        &world,
        &ExecutionOptions::bounded(2, "synthetic-local"),
    )
    .unwrap();
    assert_eq!(batch.runs.len(), 2);
    for run in &batch.runs {
        assert_eq!(run.status, RunStatus::Completed);
        assert_eq!(run.metrics.get("score"), Some(&Some(13.0)));
        assert_eq!(run.metrics.get("latency"), Some(&Some(50.0)));
        assert_eq!(
            run.usage,
            ResourceUsage {
                cpu_millis: 1,
                actions: 1,
            }
        );
    }
}
