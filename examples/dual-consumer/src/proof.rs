//! End-to-end dual-consumer proof pipeline.
//!
//! Both synthetic consumers are driven through the full landed stack:
//! `sim-core` RNG adapters and event queues inside the consumers,
//! `sim-experiment` sealed split validation, manifest validation, serial and
//! bounded-parallel execution, report assembly and canonical digests, and
//! `sim-replay` capture/restore continuity and ordered checkpoint comparison.

use std::collections::BTreeMap;

use sim_experiment::executor::{
    ExecutionOptions, RunOutcome, RunStatus, World, WorldOutcome, WorldTask, execute,
};
use sim_experiment::manifest::{ArmRole, ExperimentManifest, ResourceUsage, SplitRole};
use sim_experiment::report::{
    DecisionStatus, ExperimentError, ExperimentReport, MetricStatus, run_experiment,
};
use sim_experiment::split::SplitError;
use sim_replay::{DigestAlgorithm, ReplayConsumer};

use crate::SuiteError;
use crate::continuity::{ContinuitySummary, verify_continuity};
use crate::days_polity::{
    self, CHECKPOINT_SLICE_DAYS, HORIZON_DAYS, PolityConsumer, PolityPolicy, PolityState,
};
use crate::manifests::{self, ConsumerKind, HOLDOUT_SEEDS, QUALIFICATION_SEEDS, TUNING_SEEDS};
use crate::seconds_economy::{
    self, CHECKPOINT_SLICE_SECONDS, EconomyConsumer, EconomyPolicy, EconomyState, HORIZON_SECONDS,
};

/// Synthetic machine label recorded in execution receipts.
pub const HOST_LABEL: &str = "synthetic-offline-host";

/// Bounded worker counts exercised for mixed-worker determinism.
pub const WORKER_COUNTS: [usize; 4] = [2, 3, 5, 8];

/// Number of replay checkpoints captured per consumer.
pub const CONTINUITY_CHECKPOINTS: usize = 6;

/// Synthetic seed used for the direct consumer trace digest and continuity.
pub const SEED: u64 = 1_201;

/// Fixed golden expectations for one consumer.
#[derive(Debug, Clone, Copy)]
pub struct Golden {
    /// Expected semantic report digest for the qualification manifest.
    pub semantic_digest: &'static str,
    /// Expected full report digest for the serial execution.
    pub serial_full_digest: &'static str,
    /// Expected decision status per metric in declared metric order.
    pub decisions: [&'static str; 2],
    /// Expected `(control mean, intervention mean)` per metric.
    pub means: [(f64, f64); 2],
    /// Expected first qualification pair control metric values.
    pub first_pair_control: [f64; 2],
    /// Expected first qualification pair intervention metric values.
    pub first_pair_intervention: [f64; 2],
    /// Expected SHA-256 digest of the canonical state payload after one
    /// direct run from [`SEED`] under the control policy.
    pub direct_trace_digest: &'static str,
}

/// Returns the pinned golden expectations for `kind`.
#[must_use]
pub const fn golden(kind: ConsumerKind) -> Golden {
    match kind {
        ConsumerKind::SecondsEconomy => Golden {
            semantic_digest: "fnv1a64:2f6c2846aec107a1",
            serial_full_digest: "fnv1a64:562f2c59b8f32aab",
            decisions: ["indeterminate", "indeterminate"],
            means: [
                (139.5, 138.333_333_333_333_34),
                (1.833_333_333_333_333_3, 1.5),
            ],
            first_pair_control: [129.0, 3.0],
            first_pair_intervention: [129.0, 2.0],
            direct_trace_digest: "d41e2f7f1cb3f79bad0bcdff03624003a1732773add433350f76feb522886257",
        },
        ConsumerKind::DaysPolity => Golden {
            semantic_digest: "fnv1a64:772c04b803b30691",
            serial_full_digest: "fnv1a64:c78c257be1d66c65",
            decisions: ["indeterminate", "indeterminate"],
            means: [(185.5, 183.5), (49.666_666_666_666_664, 46.0)],
            first_pair_control: [191.0, 55.0],
            first_pair_intervention: [191.0, 51.0],
            direct_trace_digest: "36bd7451e1f33e05641f6b438bfb0b431ef29a4fe9aac2824119d80ecfc642f8",
        },
    }
}

/// `sim-experiment` world adapter for one synthetic consumer.
#[derive(Debug, Clone, Copy)]
pub struct ConsumerWorld {
    /// Consumer driven by this world.
    pub kind: ConsumerKind,
}

impl World for ConsumerWorld {
    fn run(&self, manifest: &ExperimentManifest, task: &WorldTask) -> WorldOutcome {
        execute_task(self.kind, manifest, task)
    }
}

fn task_policy_valid(
    manifest: &ExperimentManifest,
    task: &WorldTask,
    control_id: &str,
    intervention_id: &str,
) -> bool {
    match task.arm {
        ArmRole::Control => task.arm_id(manifest) == control_id,
        ArmRole::Intervention => task.arm_id(manifest) == intervention_id,
    }
}

/// Executes one experiment task against the selected synthetic consumer.
#[must_use]
pub fn execute_task(
    kind: ConsumerKind,
    manifest: &ExperimentManifest,
    task: &WorldTask,
) -> WorldOutcome {
    let seed = task.seed();
    match kind {
        ConsumerKind::SecondsEconomy => {
            if !task_policy_valid(manifest, task, "baseline-policy", "expanded-policy") {
                return WorldOutcome::failed(
                    "unexpected_arm_id",
                    ResourceUsage {
                        cpu_millis: 0,
                        actions: 0,
                    },
                );
            }
            let policy = match task.arm {
                ArmRole::Control => EconomyPolicy::CONTROL,
                ArmRole::Intervention => EconomyPolicy::INTERVENTION,
            };
            match seconds_economy::run_economy(seed, policy, HORIZON_SECONDS) {
                Ok(state) => {
                    let mut metrics = BTreeMap::new();
                    metrics.insert(String::from("goods_output"), state.produced as f64);
                    metrics.insert(String::from("unmet_demand"), state.shortfall as f64);
                    WorldOutcome::completed(
                        metrics,
                        ResourceUsage {
                            cpu_millis: state.actions,
                            actions: state.actions,
                        },
                    )
                }
                Err(_) => WorldOutcome::failed(
                    "economy_run_error",
                    ResourceUsage {
                        cpu_millis: 0,
                        actions: 0,
                    },
                ),
            }
        }
        ConsumerKind::DaysPolity => {
            if !task_policy_valid(manifest, task, "baseline-policy", "expanded-policy") {
                return WorldOutcome::failed(
                    "unexpected_arm_id",
                    ResourceUsage {
                        cpu_millis: 0,
                        actions: 0,
                    },
                );
            }
            let policy = match task.arm {
                ArmRole::Control => PolityPolicy::CONTROL,
                ArmRole::Intervention => PolityPolicy::INTERVENTION,
            };
            match days_polity::run_polity(seed, policy, HORIZON_DAYS) {
                Ok(state) => {
                    let mut metrics = BTreeMap::new();
                    metrics.insert(String::from("cohesion"), state.cohesion as f64);
                    metrics.insert(String::from("unrest"), state.unrest as f64);
                    WorldOutcome::completed(
                        metrics,
                        ResourceUsage {
                            cpu_millis: state.actions,
                            actions: state.actions,
                        },
                    )
                }
                Err(_) => WorldOutcome::failed(
                    "polity_run_error",
                    ResourceUsage {
                        cpu_millis: 0,
                        actions: 0,
                    },
                ),
            }
        }
    }
}

/// Summary of one consumer's completed proof.
#[derive(Debug, Clone)]
pub struct ConsumerProof {
    /// Consumer proven.
    pub kind: ConsumerKind,
    /// Semantic report digest, identical across worker counts.
    pub semantic_digest: String,
    /// Serial full report digest including the execution receipt.
    pub serial_full_digest: String,
    /// Bounded-parallel full report digest including its execution receipt.
    pub parallel_full_digest: String,
    /// Semantic digests observed for every mixed worker count.
    pub worker_digests: Vec<(usize, String)>,
    /// Completed runs in the qualification report.
    pub run_count: usize,
    /// Replay continuity summary.
    pub continuity: ContinuitySummary,
    /// Direct consumer trace digest under the control policy.
    pub direct_trace_digest: String,
    /// Decision status observed for each metric.
    pub decisions: Vec<(String, String)>,
    /// Metric means `(control, intervention)` in declared order.
    pub means: Vec<(String, f64, f64)>,
}

fn ensure(condition: bool, message: impl Into<String>) -> Result<(), SuiteError> {
    if condition {
        Ok(())
    } else {
        Err(SuiteError::CheckFailed(message.into()))
    }
}

fn metric_names(kind: ConsumerKind) -> [String; 2] {
    let metrics = kind.metrics();
    [metrics[0].name.clone(), metrics[1].name.clone()]
}

fn find_run(
    report: &ExperimentReport,
    pair: sim_experiment::manifest::SeedPair,
    arm: ArmRole,
) -> Result<&RunOutcome, SuiteError> {
    report
        .runs()
        .iter()
        .find(|run| run.pair == pair && run.arm == arm)
        .ok_or_else(|| {
            SuiteError::CheckFailed(format!(
                "missing run for pair {:?} arm {}",
                pair,
                arm.as_str()
            ))
        })
}

fn run_values(
    kind: ConsumerKind,
    report: &ExperimentReport,
    pair: sim_experiment::manifest::SeedPair,
    arm: ArmRole,
) -> Result<[f64; 2], SuiteError> {
    let run = find_run(report, pair, arm)?;
    let names = metric_names(kind);
    let first = run
        .metrics
        .get(&names[0])
        .and_then(|value| *value)
        .ok_or_else(|| SuiteError::CheckFailed(format!("missing metric {}", names[0])))?;
    let second = run
        .metrics
        .get(&names[1])
        .and_then(|value| *value)
        .ok_or_else(|| SuiteError::CheckFailed(format!("missing metric {}", names[1])))?;
    Ok([first, second])
}

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() <= 1.0e-9
}

fn verify_report(
    kind: ConsumerKind,
    manifest: &ExperimentManifest,
    report: &ExperimentReport,
) -> Result<(), SuiteError> {
    let names = metric_names(kind);
    ensure(
        report.manifest_semantic_digest() == manifest.semantic_digest(),
        "report manifest semantic digest mismatch",
    )?;
    let expected_runs = QUALIFICATION_SEEDS.len() * 2;
    ensure(
        report.runs().len() == expected_runs,
        format!(
            "expected {expected_runs} runs, found {}",
            report.runs().len()
        ),
    )?;
    for run in report.runs() {
        ensure(
            run.status == RunStatus::Completed,
            format!(
                "run {} ({:?}, {}) did not complete: {:?}",
                run.run_id,
                run.pair,
                run.arm.as_str(),
                run.status
            ),
        )?;
        ensure(
            run.usage.actions > 0 && run.usage.cpu_millis > 0,
            format!("run {} reported zero usage", run.run_id),
        )?;
    }
    for name in &names {
        let metric = report
            .metric(name)
            .ok_or_else(|| SuiteError::CheckFailed(format!("missing metric report for {name}")))?;
        ensure(
            metric.status == MetricStatus::Evaluated,
            format!("metric {name} was not evaluated"),
        )?;
        ensure(
            metric.pairs_total == QUALIFICATION_SEEDS.len()
                && metric.pairs_valid == QUALIFICATION_SEEDS.len()
                && metric.pairs_excluded == 0
                && metric.control_missing == 0
                && metric.intervention_missing == 0
                && metric.both_missing == 0,
            format!("metric {name} pair accounting is not complete"),
        )?;
        ensure(
            metric
                .control_summary
                .is_some_and(|summary| summary.count == QUALIFICATION_SEEDS.len()),
            format!("metric {name} control summary has wrong count"),
        )?;
        ensure(
            metric
                .intervention_summary
                .is_some_and(|summary| summary.count == QUALIFICATION_SEEDS.len()),
            format!("metric {name} intervention summary has wrong count"),
        )?;
        ensure(
            metric.mean_difference.is_some()
                && metric.oriented_difference.is_some()
                && metric.bootstrap_interval.is_some()
                && metric.raw_p_value.is_some()
                && metric.adjusted_p_value.is_some(),
            format!("metric {name} is missing an estimator output"),
        )?;
    }
    Ok(())
}

fn verify_golden(kind: ConsumerKind, report: &ExperimentReport) -> Result<(), SuiteError> {
    let expected = golden(kind);
    ensure(
        report.semantic_digest() == expected.semantic_digest,
        format!(
            "{} semantic digest {} != expected {}",
            kind.name(),
            report.semantic_digest(),
            expected.semantic_digest
        ),
    )?;
    let names = metric_names(kind);
    for (index, name) in names.iter().enumerate() {
        let metric = report
            .metric(name)
            .ok_or_else(|| SuiteError::CheckFailed(format!("missing metric {name}")))?;
        let control = metric
            .control_summary
            .ok_or_else(|| SuiteError::CheckFailed(format!("missing control summary {name}")))?
            .mean;
        let intervention = metric
            .intervention_summary
            .ok_or_else(|| SuiteError::CheckFailed(format!("missing intervention summary {name}")))?
            .mean;
        let (want_control, want_intervention) = expected.means[index];
        ensure(
            close(control, want_control) && close(intervention, want_intervention),
            format!(
                "{} metric {name} means ({control}, {intervention}) != expected ({want_control}, {want_intervention})",
                kind.name()
            ),
        )?;
        ensure(
            metric.decision.status.as_str() == expected.decisions[index],
            format!(
                "{} metric {name} decision {} != expected {}",
                kind.name(),
                metric.decision.status.as_str(),
                expected.decisions[index]
            ),
        )?;
    }
    let pair = QUALIFICATION_SEEDS[0];
    let control = run_values(kind, report, pair, ArmRole::Control)?;
    let intervention = run_values(kind, report, pair, ArmRole::Intervention)?;
    for index in 0..2 {
        ensure(
            close(control[index], expected.first_pair_control[index]),
            format!(
                "{} first-pair control [{}] = {} != expected {}",
                kind.name(),
                names[index],
                control[index],
                expected.first_pair_control[index]
            ),
        )?;
        ensure(
            close(intervention[index], expected.first_pair_intervention[index]),
            format!(
                "{} first-pair intervention [{}] = {} != expected {}",
                kind.name(),
                names[index],
                intervention[index],
                expected.first_pair_intervention[index]
            ),
        )?;
    }
    Ok(())
}

fn direct_trace(kind: ConsumerKind) -> Result<String, SuiteError> {
    let payload = match kind {
        ConsumerKind::SecondsEconomy => {
            let mut state = EconomyState::try_new(SEED, EconomyPolicy::CONTROL)
                .map_err(|error| SuiteError::CheckFailed(error.to_string()))?;
            state
                .advance_to(HORIZON_SECONDS)
                .map_err(|error| SuiteError::CheckFailed(error.to_string()))?;
            EconomyConsumer
                .encode_state(&state)
                .map_err(|error| SuiteError::CheckFailed(error.to_string()))?
        }
        ConsumerKind::DaysPolity => {
            let mut state = PolityState::try_new(SEED, PolityPolicy::CONTROL)
                .map_err(|error| SuiteError::CheckFailed(error.to_string()))?;
            state
                .advance_days(HORIZON_DAYS)
                .map_err(|error| SuiteError::CheckFailed(error.to_string()))?;
            PolityConsumer
                .encode_state(&state)
                .map_err(|error| SuiteError::CheckFailed(error.to_string()))?
        }
    };
    Ok(DigestAlgorithm::Sha256.hash(&payload).to_hex())
}

fn verify_split_guards(
    kind: ConsumerKind,
    catalog: &sim_experiment::split::SplitCatalog,
    world: &ConsumerWorld,
) -> Result<String, SuiteError> {
    ensure(
        catalog.validate_tuning(&TUNING_SEEDS).is_ok(),
        "declared tuning seeds were rejected",
    )?;
    let tuning_rejected = catalog.validate_tuning(&QUALIFICATION_SEEDS);
    ensure(
        matches!(
            tuning_rejected,
            Err(SplitError::SeedOutsideDeclaredSplit { .. })
        ),
        format!("qualification seeds as tuning were not rejected: {tuning_rejected:?}"),
    )?;
    let holdout_tuning = catalog.validate_tuning(&HOLDOUT_SEEDS);
    ensure(
        matches!(
            holdout_tuning,
            Err(SplitError::HoldoutTuningViolation { .. })
        ),
        format!("holdout seeds as tuning were not rejected: {holdout_tuning:?}"),
    )?;

    // A qualification manifest that swaps in holdout seeds must fail before
    // any run starts.
    let mut spec = manifests::manifest_spec(kind, SplitRole::Qualification);
    spec.seed_population = HOLDOUT_SEEDS.to_vec();
    let tampered = ExperimentManifest::validate(spec)?;
    let result = run_experiment(
        &tampered,
        catalog,
        world,
        &ExecutionOptions::serial(HOST_LABEL),
    );
    match result {
        Ok(_) => Err(SuiteError::CheckFailed(String::from(
            "holdout-seeded qualification manifest unexpectedly executed",
        ))),
        Err(ExperimentError::Split(SplitError::HoldoutTuningViolation { .. })) => {
            Ok(String::from("holdout-seeds-rejected-before-execution"))
        }
        Err(other) => Err(SuiteError::CheckFailed(format!(
            "unexpected error for holdout-seeded manifest: {other}"
        ))),
    }
}

fn prove_continuity(kind: ConsumerKind) -> Result<ContinuitySummary, SuiteError> {
    let config = match kind {
        ConsumerKind::SecondsEconomy => EconomyConsumer::config(DigestAlgorithm::Sha256),
        ConsumerKind::DaysPolity => PolityConsumer::config(DigestAlgorithm::Sha256),
    }
    .map_err(|error| SuiteError::Continuity(error.to_string()))?;
    match kind {
        ConsumerKind::SecondsEconomy => {
            let consumer = EconomyConsumer;
            verify_continuity(
                &consumer,
                &config,
                || EconomyState::try_new(SEED, EconomyPolicy::CONTROL),
                |state| {
                    let target = state.now_seconds + CHECKPOINT_SLICE_SECONDS;
                    state.advance_to(target)
                },
                CONTINUITY_CHECKPOINTS,
            )
        }
        ConsumerKind::DaysPolity => {
            let consumer = PolityConsumer;
            verify_continuity(
                &consumer,
                &config,
                || PolityState::try_new(SEED, PolityPolicy::CONTROL),
                |state| state.advance_days(CHECKPOINT_SLICE_DAYS),
                CONTINUITY_CHECKPOINTS,
            )
        }
    }
}

/// Runs the full proof for one synthetic consumer.
///
/// # Errors
///
/// Returns [`SuiteError`] when any manifest, split, execution, report,
/// golden-value or replay-continuity check fails.
pub fn prove_consumer(kind: ConsumerKind) -> Result<ConsumerProof, SuiteError> {
    let catalog = manifests::split_catalog()?;
    let manifest = manifests::manifest(kind, SplitRole::Qualification)?;
    catalog.validate_experiment(&manifest)?;
    let world = ConsumerWorld { kind };

    let serial = run_experiment(
        &manifest,
        &catalog,
        &world,
        &ExecutionOptions::serial(HOST_LABEL),
    )?;
    verify_report(kind, &manifest, &serial)?;
    verify_golden(kind, &serial)?;
    let expected = golden(kind);

    ensure(
        serial.semantic_digest() == expected.semantic_digest,
        format!(
            "{} serial semantic digest {} != expected {}",
            kind.name(),
            serial.semantic_digest(),
            expected.semantic_digest
        ),
    )?;
    ensure(
        serial.full_digest() == expected.serial_full_digest,
        format!(
            "{} serial full digest {} != expected {}",
            kind.name(),
            serial.full_digest(),
            expected.serial_full_digest
        ),
    )?;
    let serial_receipt = serial.receipt();
    ensure(
        serial_receipt.configured_workers == 1
            && serial_receipt.executed_workers == 1
            && serial_receipt.run_count == QUALIFICATION_SEEDS.len() * 2
            && serial_receipt.machine == HOST_LABEL,
        "serial receipt does not match the requested execution",
    )?;

    // Every declaration order of the seed population resolves to the same
    // canonical task order, so a shuffled declaration produces identical
    // semantic results.
    let mut shuffled_spec = manifests::manifest_spec(kind, SplitRole::Qualification);
    shuffled_spec.seed_population.reverse();
    let shuffled = ExperimentManifest::validate(shuffled_spec)?;
    let shuffled_batch = execute(&shuffled, &world, &ExecutionOptions::bounded(3, HOST_LABEL))
        .map_err(|error| SuiteError::CheckFailed(error.to_string()))?;
    let serial_batch = execute(&manifest, &world, &ExecutionOptions::serial(HOST_LABEL))
        .map_err(|error| SuiteError::CheckFailed(error.to_string()))?;
    ensure(
        serial_batch.runs == shuffled_batch.runs,
        "shuffled manifest declaration changed semantic run outcomes",
    )?;
    // The full report is the semantic report with one trailing `receipt`
    // member appended; the semantic report must not carry receipt metadata.
    let semantic_json = serial.semantic_json();
    let full_json = serial.full_json();
    let semantic_prefix = semantic_json
        .strip_suffix('}')
        .ok_or_else(|| SuiteError::CheckFailed(String::from("semantic JSON is not an object")))?;
    let receipt_prefix = format!("{semantic_prefix},\"receipt\":");
    let receipt_json = full_json
        .strip_prefix(&receipt_prefix)
        .and_then(|rest| rest.strip_suffix('}'))
        .ok_or_else(|| {
            SuiteError::CheckFailed(String::from(
                "full report JSON is not the semantic report plus its receipt",
            ))
        })?;
    ensure(
        receipt_json.starts_with('{') && receipt_json.ends_with('}'),
        "receipt member of the full report JSON is not an object",
    )?;
    ensure(
        !semantic_json.contains("\"receipt\""),
        "semantic report JSON unexpectedly carries receipt metadata",
    )?;

    let mut parallel_full_digest = String::new();
    let mut worker_digests = Vec::with_capacity(WORKER_COUNTS.len());
    for workers in WORKER_COUNTS {
        let parallel = run_experiment(
            &manifest,
            &catalog,
            &world,
            &ExecutionOptions::bounded(workers, HOST_LABEL),
        )?;
        verify_report(kind, &manifest, &parallel)?;
        ensure(
            parallel.semantic_digest() == serial.semantic_digest()
                && parallel.semantic_json() == serial.semantic_json(),
            format!(
                "{} bounded({workers}) semantic results differ from serial",
                kind.name()
            ),
        )?;
        let receipt = parallel.receipt();
        ensure(
            receipt.configured_workers == workers
                && receipt.executed_workers == workers.min(QUALIFICATION_SEEDS.len() * 2)
                && receipt.run_count == QUALIFICATION_SEEDS.len() * 2
                && receipt.machine == HOST_LABEL
                && receipt.manifest_semantic_digest == manifest.semantic_digest()
                && receipt.manifest_full_digest == manifest.full_digest(),
            format!(
                "{} bounded({workers}) receipt does not match the requested execution",
                kind.name()
            ),
        )?;
        ensure(
            parallel.full_digest() != serial.full_digest(),
            format!(
                "{} bounded({workers}) full digest matches serial receipt digest",
                kind.name()
            ),
        )?;
        parallel_full_digest = parallel.full_digest().to_owned();
        worker_digests.push((workers, parallel.semantic_digest().to_owned()));
    }

    let holdout_guard = verify_split_guards(kind, &catalog, &world)?;
    let _ = holdout_guard;

    let trace_digest = direct_trace(kind)?;
    ensure(
        trace_digest == expected.direct_trace_digest,
        format!(
            "{} direct trace digest {} != expected {}",
            kind.name(),
            trace_digest,
            expected.direct_trace_digest
        ),
    )?;

    let continuity = prove_continuity(kind)?;
    ensure(
        continuity.checkpoints == CONTINUITY_CHECKPOINTS
            && continuity.matched == CONTINUITY_CHECKPOINTS
            && continuity.tail_matched,
        format!(
            "{} replay continuity did not match every checkpoint",
            kind.name()
        ),
    )?;

    let names = metric_names(kind);
    let mut decisions = Vec::with_capacity(2);
    let mut means = Vec::with_capacity(2);
    for name in &names {
        let metric = serial
            .metric(name)
            .ok_or_else(|| SuiteError::CheckFailed(format!("missing metric {name}")))?;
        let status: DecisionStatus = metric.decision.status;
        decisions.push((name.clone(), String::from(status.as_str())));
        let control = metric
            .control_summary
            .ok_or_else(|| SuiteError::CheckFailed(format!("missing control summary {name}")))?
            .mean;
        let intervention = metric
            .intervention_summary
            .ok_or_else(|| SuiteError::CheckFailed(format!("missing intervention summary {name}")))?
            .mean;
        means.push((name.clone(), control, intervention));
    }

    Ok(ConsumerProof {
        kind,
        semantic_digest: serial.semantic_digest().to_owned(),
        serial_full_digest: serial.full_digest().to_owned(),
        parallel_full_digest,
        worker_digests,
        run_count: serial.runs().len(),
        continuity,
        direct_trace_digest: trace_digest,
        decisions,
        means,
    })
}

/// Runs the complete dual-consumer proof for both consumers.
///
/// # Errors
///
/// Returns [`SuiteError`] when any consumer proof fails.
pub fn prove_all() -> Result<Vec<ConsumerProof>, SuiteError> {
    let mut proofs = Vec::with_capacity(ConsumerKind::ALL.len());
    for kind in ConsumerKind::ALL {
        proofs.push(prove_consumer(kind)?);
    }
    Ok(proofs)
}
