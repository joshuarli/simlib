//! Deterministic experiment report assembly and canonical serialization.
//!
//! [`crate::report::run_experiment`] validates the sealed split, executes the world and
//! assembles a report in one gated pipeline; [`crate::report::assemble_report`] builds a
//! report from an already executed batch. Assembly fails closed when the batch
//! is missing a canonical `(pair, arm)` run, contains duplicate or unexpected
//! runs, carries mismatched semantic run IDs or pair indices, contains
//! undeclared/nonfinite/out-of-range metric values, leaves values on failed
//! runs, or contains a completed run whose usage exceeds its declared arm
//! budget.
//!
//! # Ordering and encodings
//!
//! Metrics are ordered canonically by name. Runs are ordered by canonical
//! seed-pair ordering and then control before intervention, independent of
//! declaration order, worker count or thread completion order. Every report is
//! serialized with [`crate::canonical::JsonWriter`]: fixed field order, UTF-8
//! JSON escaping, fixed-width `fnv1a64:<16 hex>` digests, fixed-width
//! `run:fnv1a64:<16 hex>` semantic run IDs, and [`f64`] values rendered with
//! exactly [`crate::canonical::CANONICAL_DECIMAL_PLACES`] fractional digits.
//! Missing or invalid quantities are serialized as explicit `null` values,
//! failed runs keep their failure object and missing metrics, and no field is
//! omitted based on data.
//!
//! # Missing data and failed runs
//!
//! A pair is usable for a metric only when both arms completed and both
//! produced a finite valid value. Failed runs and missing metric entries are
//! represented as `None` and excluded listwise per metric, with explicit
//! total/valid/excluded/arm-missing counts in the report. A metric with no
//! valid pair has status `no_valid_pairs` and all estimates `null`. The
//! decision status is `insufficient_data` when the valid pair fraction is
//! below the manifest threshold or no pair is valid.
//!
//! # Multiple comparisons
//!
//! All planned metrics form one family, including metrics whose sign test has
//! no p-value: such metrics enter the adjustment with a placeholder p-value of
//! one, so the family size is always the number of declared metrics. Their
//! reported adjusted p-value stays `null`. The manifest's predeclared strategy
//! (`none`, `bonferroni` or `holm_bonferroni`) is applied to the family.
//!
//! # Practical effect vs statistical significance
//!
//! A metric is `supported` only when all of the following hold:
//!
//! 1. at least the manifest's minimum fraction of declared pairs is valid;
//! 2. the multiplicity-adjusted sign-test p-value is strictly below the
//!    declared alpha;
//! 3. the oriented point estimate (`intervention - control`, flipped for
//!    `lower_is_better`) is positive and at least the declared practical-effect
//!    threshold;
//! 4. the oriented bootstrap interval excludes zero in the beneficial
//!    direction (lower bound strictly above zero).
//!
//! `harmful` uses the reversed directional conditions, `below_practical_effect`
//! marks statistically significant results that do not meet the practical
//! threshold in either direction, and `indeterminate` covers non-significant or
//! internally inconsistent results. A non-significant result is never reported
//! as proof of equivalence. All individual checks are serialized with the
//! decision.
//!
//! # Semantic reports vs execution receipts
//!
//! [`crate::report::ExperimentReport::semantic_json`] and
//! [`crate::report::ExperimentReport::semantic_digest`] cover only the semantic report:
//! schema, manifest semantic digest, estimator version, split declaration,
//! metrics and canonical runs (whose IDs exclude timing and machine metadata).
//! [`crate::report::ExperimentReport::full_json`] and [`crate::report::ExperimentReport::full_digest`] append
//! the execution receipt section, which carries the full manifest digest,
//! runner machine label, optional elapsed milliseconds, configured/executed
//! worker counts and run count. Changing receipt metadata leaves the semantic
//! digest unchanged.

use std::fmt;

use crate::canonical::{CANONICAL_DECIMAL_PLACES, JsonError, JsonWriter, fnv1a64_digest};
use crate::executor::{
    ExecutionBatch, ExecutionError, ExecutionOptions, ExecutionReceipt, RunFailure, RunOutcome,
    RunStatus, SemanticRunId, World, execute,
};
use crate::legacy::Estimator;
use crate::manifest::{
    ArmRole, BudgetExceeded, DecisionThreshold, ExperimentManifest, MetricDirection, MetricRange,
    MetricSpec, SeedMatching, SeedPair, SplitDeclaration, canonical_metrics, canonical_seed_pairs,
    write_split_declaration,
};
use crate::split::{SplitCatalog, SplitError};
use crate::stats::{
    BootstrapConfig, Interval, SignTestResult, StatsError, Summary, derive_metric_bootstrap_seed,
};

/// Schema identifier for serialized experiment reports.
pub const REPORT_SCHEMA: &str = "simlib.experiment.report";
/// Supported report schema version.
pub const REPORT_SCHEMA_VERSION: u32 = 1;

/// Analysis status of one metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricStatus {
    /// At least one pair had both arms present; estimates were computed.
    Evaluated,
    /// No pair had both arms present; all estimates are absent.
    NoValidPairs,
}

impl MetricStatus {
    /// Returns the canonical lowercase status code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Evaluated => "evaluated",
            Self::NoValidPairs => "no_valid_pairs",
        }
    }
}

/// Final decision classification for one metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionStatus {
    /// Statistically significant, practically meaningful, and the interval
    /// excludes zero in the beneficial direction.
    Supported,
    /// Statistically significant, practically harmful, and the interval
    /// excludes zero in the harmful direction.
    Harmful,
    /// Statistically significant but below the practical-effect threshold.
    BelowPracticalEffect,
    /// No conclusion: non-significant, inconsistent, or all-tie evidence.
    Indeterminate,
    /// Too few valid pairs for the declared minimum valid-pair fraction.
    InsufficientData,
}

impl DecisionStatus {
    /// Returns the canonical lowercase decision code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::Harmful => "harmful",
            Self::BelowPracticalEffect => "below_practical_effect",
            Self::Indeterminate => "indeterminate",
            Self::InsufficientData => "insufficient_data",
        }
    }
}

/// Individual predeclared decision checks for one metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecisionChecks {
    /// Valid pair fraction met the declared minimum.
    pub sufficient_valid_pairs: bool,
    /// Adjusted sign-test p-value was strictly below alpha.
    pub adjusted_significant: bool,
    /// Oriented estimate is positive and at least the practical-effect
    /// threshold.
    pub practical_effect_met: bool,
    /// Oriented estimate is negative and at least the practical-effect
    /// threshold in magnitude.
    pub practical_harm_met: bool,
    /// Oriented bootstrap interval lies strictly above zero.
    pub bootstrap_excludes_zero_beneficial: bool,
    /// Oriented bootstrap interval lies strictly below zero.
    pub bootstrap_excludes_zero_harmful: bool,
}

/// Typed decision for one metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetricDecision {
    /// Final classification.
    pub status: DecisionStatus,
    /// Individual checks that produced the classification.
    pub checks: DecisionChecks,
}

/// Complete deterministic report for one metric.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricReport {
    /// Metric name token.
    pub name: String,
    /// Metric unit.
    pub unit: String,
    /// Improvement direction.
    pub direction: MetricDirection,
    /// Analysis status.
    pub status: MetricStatus,
    /// Total declared seed pairs.
    pub pairs_total: usize,
    /// Pairs with both arms present and valid.
    pub pairs_valid: usize,
    /// Pairs excluded because at least one arm is missing.
    pub pairs_excluded: usize,
    /// Pairs missing the control observation.
    pub control_missing: usize,
    /// Pairs missing the intervention observation.
    pub intervention_missing: usize,
    /// Pairs missing both observations.
    pub both_missing: usize,
    /// `pairs_valid / pairs_total`.
    pub valid_pair_fraction: f64,
    /// Summary of control values among valid pairs.
    pub control_summary: Option<Summary>,
    /// Summary of intervention values among valid pairs.
    pub intervention_summary: Option<Summary>,
    /// Raw paired mean difference `intervention - control`.
    pub mean_difference: Option<f64>,
    /// Direction-oriented difference (`positive` means improvement).
    pub oriented_difference: Option<f64>,
    /// Raw bootstrap interval for the mean difference.
    pub bootstrap_interval: Option<Interval>,
    /// Direction-oriented bootstrap interval.
    pub oriented_interval: Option<Interval>,
    /// Per-metric bootstrap stream seed.
    pub bootstrap_seed: u64,
    /// Bootstrap resample count.
    pub bootstrap_resamples: u32,
    /// Two-sided confidence level.
    pub confidence_level: f64,
    /// Sign test counts and unadjusted p-value under the declared estimator
    /// convention.
    pub sign_test: SignTestResult,
    /// Positive-sign rate `positive / sign_test.tested`.
    pub positive_sign_rate: Option<f64>,
    /// Wilson score interval for the positive-sign rate.
    pub wilson_interval: Option<Interval>,
    /// Unadjusted p-value when a sign test was possible.
    pub raw_p_value: Option<f64>,
    /// Multiplicity-adjusted p-value when a sign test was possible.
    pub adjusted_p_value: Option<f64>,
    /// Typed decision and its individual checks.
    pub decision: MetricDecision,
}

/// Deterministic experiment report with cached canonical encodings.
#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentReport {
    manifest_semantic_digest: String,
    manifest_full_digest: String,
    estimator: crate::manifest::EstimatorVersion,
    split: SplitDeclaration,
    metrics: Vec<MetricReport>,
    runs: Vec<RunOutcome>,
    receipt: ExecutionReceipt,
    semantic_json: String,
    semantic_digest: String,
    full_json: String,
    full_digest: String,
}

impl ExperimentReport {
    /// Returns the semantic manifest digest the report is bound to.
    #[must_use]
    pub fn manifest_semantic_digest(&self) -> &str {
        &self.manifest_semantic_digest
    }

    /// Returns the full manifest digest recorded in the receipt.
    #[must_use]
    pub fn manifest_full_digest(&self) -> &str {
        &self.manifest_full_digest
    }

    /// Returns the estimator version used for inference.
    #[must_use]
    pub fn estimator(&self) -> crate::manifest::EstimatorVersion {
        self.estimator
    }

    /// Returns the manifest split declaration.
    #[must_use]
    pub fn split(&self) -> &SplitDeclaration {
        &self.split
    }

    /// Returns metric reports in canonical name order.
    #[must_use]
    pub fn metrics(&self) -> &[MetricReport] {
        &self.metrics
    }

    /// Looks up a metric report by exact name.
    #[must_use]
    pub fn metric(&self, name: &str) -> Option<&MetricReport> {
        self.metrics.iter().find(|metric| metric.name == name)
    }

    /// Returns canonical run outcomes (pair order, control then intervention).
    #[must_use]
    pub fn runs(&self) -> &[RunOutcome] {
        &self.runs
    }

    /// Returns the execution receipt included only in the full encoding.
    #[must_use]
    pub fn receipt(&self) -> &ExecutionReceipt {
        &self.receipt
    }

    /// Returns the canonical semantic report JSON, excluding receipt metadata.
    #[must_use]
    pub fn semantic_json(&self) -> &str {
        &self.semantic_json
    }

    /// Returns the fixed-width digest of [`Self::semantic_json`].
    #[must_use]
    pub fn semantic_digest(&self) -> &str {
        &self.semantic_digest
    }

    /// Returns the canonical full report JSON including the receipt section.
    #[must_use]
    pub fn full_json(&self) -> &str {
        &self.full_json
    }

    /// Returns the fixed-width digest of [`Self::full_json`].
    #[must_use]
    pub fn full_digest(&self) -> &str {
        &self.full_digest
    }
}

/// Fail-closed report assembly error.
#[derive(Debug, Clone, PartialEq)]
pub enum ReportError {
    /// The batch has no run for a declared `(pair, arm)` task.
    MissingRun {
        /// Missing seed pair.
        pair: SeedPair,
        /// Missing arm.
        arm: ArmRole,
    },
    /// The batch has more than one run for a `(pair, arm)` task.
    DuplicateRun {
        /// Repeated seed pair.
        pair: SeedPair,
        /// Repeated arm.
        arm: ArmRole,
    },
    /// The batch contains a run whose pair is not in the manifest population.
    UnexpectedRun {
        /// Unexpected seed pair.
        pair: SeedPair,
        /// Arm of the unexpected run.
        arm: ArmRole,
    },
    /// A run's semantic identifier does not match its manifest design.
    RunIdMismatch {
        /// Expected semantic run ID.
        expected: SemanticRunId,
        /// Supplied semantic run ID.
        found: SemanticRunId,
    },
    /// A run's pair index does not match canonical pair ordering.
    PairIndexMismatch {
        /// Seed pair.
        pair: SeedPair,
        /// Arm.
        arm: ArmRole,
        /// Expected canonical index.
        expected: usize,
        /// Supplied index.
        found: usize,
    },
    /// A run carries a metric name not declared in the manifest.
    UndeclaredMetric {
        /// Undeclared metric name.
        metric: String,
        /// Seed pair.
        pair: SeedPair,
        /// Arm.
        arm: ArmRole,
    },
    /// A run's metric map omits a declared metric entry.
    MissingMetricEntry {
        /// Omitted declared metric name.
        metric: String,
        /// Seed pair.
        pair: SeedPair,
        /// Arm.
        arm: ArmRole,
    },
    /// A run carries a NaN or infinite metric value.
    NonFiniteMetric {
        /// Metric name.
        metric: String,
        /// Seed pair.
        pair: SeedPair,
        /// Arm.
        arm: ArmRole,
    },
    /// A completed run carries a metric value outside its declared range.
    MetricOutOfRange {
        /// Metric name.
        metric: String,
        /// Seed pair.
        pair: SeedPair,
        /// Arm.
        arm: ArmRole,
        /// Observed value.
        value: f64,
        /// Declared range.
        range: MetricRange,
    },
    /// A failed run carries a metric value instead of explicit missingness.
    FailedRunHasValue {
        /// Metric name.
        metric: String,
        /// Seed pair.
        pair: SeedPair,
        /// Arm.
        arm: ArmRole,
    },
    /// A completed run exceeded its declared arm budget.
    CompletedRunBudgetExceeded {
        /// Seed pair.
        pair: SeedPair,
        /// Arm.
        arm: ArmRole,
        /// Budget overrun.
        exceeded: BudgetExceeded,
    },
    /// Statistics failed on validated report inputs.
    Stats {
        /// Metric being analyzed.
        metric: String,
        /// Underlying statistics error.
        error: StatsError,
    },
    /// Canonical serialization failed.
    Serialization(JsonError),
}

impl fmt::Display for ReportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingRun { pair, arm } => write!(
                f,
                "missing run for arm {} pair ({}, {})",
                arm.as_str(),
                pair.control_seed,
                pair.intervention_seed
            ),
            Self::DuplicateRun { pair, arm } => write!(
                f,
                "duplicate run for arm {} pair ({}, {})",
                arm.as_str(),
                pair.control_seed,
                pair.intervention_seed
            ),
            Self::UnexpectedRun { pair, arm } => write!(
                f,
                "unexpected run for arm {} pair ({}, {}) outside manifest population",
                arm.as_str(),
                pair.control_seed,
                pair.intervention_seed
            ),
            Self::RunIdMismatch { expected, found } => {
                write!(
                    f,
                    "semantic run id mismatch: expected {expected}, found {found}"
                )
            }
            Self::PairIndexMismatch {
                pair,
                arm,
                expected,
                found,
            } => write!(
                f,
                "pair index mismatch for arm {} pair ({}, {}): expected {expected}, found {found}",
                arm.as_str(),
                pair.control_seed,
                pair.intervention_seed
            ),
            Self::UndeclaredMetric { metric, .. } => {
                write!(f, "run contains undeclared metric {metric}")
            }
            Self::MissingMetricEntry { metric, .. } => {
                write!(f, "run metric map omits declared metric {metric}")
            }
            Self::NonFiniteMetric { metric, .. } => {
                write!(f, "run contains nonfinite metric {metric}")
            }
            Self::MetricOutOfRange { metric, .. } => {
                write!(f, "run metric {metric} is outside its declared valid range")
            }
            Self::FailedRunHasValue { metric, .. } => {
                write!(f, "failed run carries a value for metric {metric}")
            }
            Self::CompletedRunBudgetExceeded {
                pair,
                arm,
                exceeded,
            } => write!(
                f,
                "completed run arm {} pair ({}, {}) exceeded {} budget: {} > {}",
                arm.as_str(),
                pair.control_seed,
                pair.intervention_seed,
                exceeded.resource.as_str(),
                exceeded.used,
                exceeded.limit
            ),
            Self::Stats { metric, error } => {
                write!(f, "statistics failed for metric {metric}: {error}")
            }
            Self::Serialization(error) => write!(f, "report encoding failed: {error}"),
        }
    }
}

impl std::error::Error for ReportError {}

/// Combined fail-closed error of the high-level experiment pipeline.
#[derive(Debug, Clone, PartialEq)]
pub enum ExperimentError {
    /// Sealed split validation failed.
    Split(SplitError),
    /// Execution failed.
    Execution(ExecutionError),
    /// Report assembly failed.
    Report(ReportError),
}

impl fmt::Display for ExperimentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Split(error) => write!(f, "split validation failed: {error}"),
            Self::Execution(error) => write!(f, "execution failed: {error}"),
            Self::Report(error) => write!(f, "report assembly failed: {error}"),
        }
    }
}

impl std::error::Error for ExperimentError {}

impl From<SplitError> for ExperimentError {
    fn from(error: SplitError) -> Self {
        Self::Split(error)
    }
}

impl From<ExecutionError> for ExperimentError {
    fn from(error: ExecutionError) -> Self {
        Self::Execution(error)
    }
}

impl From<ReportError> for ExperimentError {
    fn from(error: ReportError) -> Self {
        Self::Report(error)
    }
}

/// Validates the sealed split, executes `world` and assembles the report.
///
/// The split catalog is checked before any world runs, so an invalid or
/// holdout-violating manifest never executes.
///
/// # Errors
///
/// Returns [`ExperimentError`] when split validation, execution or report
/// assembly fails.
pub fn run_experiment(
    manifest: &ExperimentManifest,
    catalog: &SplitCatalog,
    world: &dyn World,
    options: &ExecutionOptions,
) -> Result<ExperimentReport, ExperimentError> {
    catalog.validate_experiment(manifest)?;
    let batch = execute(manifest, world, options)?;
    assemble_report(manifest, &batch).map_err(ExperimentError::Report)
}

/// Assembles a deterministic report from an executed batch.
///
/// This function does not receive the split catalog; callers that have not
/// already validated the sealed split should use [`run_experiment`] or call
/// [`SplitCatalog::validate_experiment`] first.
///
/// # Errors
///
/// Returns [`ReportError`] when the batch is incomplete, duplicated,
/// mismatched with the manifest, contains invalid metric values or budgets, or
/// statistics or serialization fail.
pub fn assemble_report(
    manifest: &ExperimentManifest,
    batch: &ExecutionBatch,
) -> Result<ExperimentReport, ReportError> {
    let pairs = canonical_seed_pairs(manifest.seed_population());
    let runs = validate_and_order_runs(manifest, &pairs, &batch.runs)?;
    let estimator = Estimator::from_version(manifest.estimator());
    let uncertainty = manifest.uncertainty();
    let threshold = manifest.decision_threshold();
    let metrics_spec = canonical_metrics(manifest.metrics());
    let mut metrics: Vec<MetricReport> = Vec::with_capacity(metrics_spec.len());
    for spec in &metrics_spec {
        let report = analyze_metric(
            spec,
            &pairs,
            &runs,
            estimator,
            uncertainty.bootstrap_resamples,
            uncertainty.confidence_level,
            uncertainty.bootstrap_seed,
        )?;
        metrics.push(report);
    }
    let family: Vec<f64> = metrics
        .iter()
        .map(|metric| metric.raw_p_value.unwrap_or(1.0))
        .collect();
    let adjusted = estimator
        .adjust_p_values(&family, uncertainty.multiple_comparison)
        .map_err(|error| ReportError::Stats {
            metric: String::from("<multiple_comparison>"),
            error,
        })?;
    for (index, metric) in metrics.iter_mut().enumerate() {
        if metric.raw_p_value.is_some() {
            metric.adjusted_p_value = Some(adjusted[index]);
        }
        metric.decision = decide_metric(metric, threshold);
    }
    let semantic_json =
        encode_report(manifest, &metrics, &runs, None).map_err(ReportError::Serialization)?;
    let semantic_digest = fnv1a64_digest(semantic_json.as_bytes());
    let receipt = batch.receipt.clone();
    let full_json = encode_report(manifest, &metrics, &runs, Some(&receipt))
        .map_err(ReportError::Serialization)?;
    let full_digest = fnv1a64_digest(full_json.as_bytes());
    Ok(ExperimentReport {
        manifest_semantic_digest: manifest.semantic_digest().to_owned(),
        manifest_full_digest: manifest.full_digest().to_owned(),
        estimator: manifest.estimator(),
        split: manifest.split().clone(),
        metrics,
        runs,
        receipt,
        semantic_json,
        semantic_digest,
        full_json,
        full_digest,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RunKey {
    control_seed: u64,
    intervention_seed: u64,
    matching: SeedMatching,
    arm: ArmRole,
}

fn validate_and_order_runs(
    manifest: &ExperimentManifest,
    pairs: &[SeedPair],
    runs: &[RunOutcome],
) -> Result<Vec<RunOutcome>, ReportError> {
    let mut seen: Vec<RunKey> = Vec::with_capacity(runs.len());
    for run in runs {
        let pair_index =
            pairs
                .iter()
                .position(|&pair| pair == run.pair)
                .ok_or(ReportError::UnexpectedRun {
                    pair: run.pair,
                    arm: run.arm,
                })?;
        let key = RunKey {
            control_seed: run.pair.control_seed,
            intervention_seed: run.pair.intervention_seed,
            matching: run.pair.matching,
            arm: run.arm,
        };
        if seen.contains(&key) {
            return Err(ReportError::DuplicateRun {
                pair: run.pair,
                arm: run.arm,
            });
        }
        seen.push(key);
        let expected_id = SemanticRunId::compute(manifest, run.arm, run.pair);
        if run.run_id != expected_id {
            return Err(ReportError::RunIdMismatch {
                expected: expected_id,
                found: run.run_id.clone(),
            });
        }
        if run.pair_index != pair_index {
            return Err(ReportError::PairIndexMismatch {
                pair: run.pair,
                arm: run.arm,
                expected: pair_index,
                found: run.pair_index,
            });
        }
        for spec in manifest.metrics() {
            if !run.metrics.contains_key(&spec.name) {
                return Err(ReportError::MissingMetricEntry {
                    metric: spec.name.clone(),
                    pair: run.pair,
                    arm: run.arm,
                });
            }
        }
        for name in run.metrics.keys() {
            if !manifest.metrics().iter().any(|spec| spec.name == *name) {
                return Err(ReportError::UndeclaredMetric {
                    metric: name.clone(),
                    pair: run.pair,
                    arm: run.arm,
                });
            }
        }
        for spec in manifest.metrics() {
            let Some(value) = run.metrics.get(&spec.name).copied().flatten() else {
                continue;
            };
            if !value.is_finite() {
                return Err(ReportError::NonFiniteMetric {
                    metric: spec.name.clone(),
                    pair: run.pair,
                    arm: run.arm,
                });
            }
            if let Some(range) = spec.valid_range
                && (value < range.min || value > range.max)
            {
                return Err(ReportError::MetricOutOfRange {
                    metric: spec.name.clone(),
                    pair: run.pair,
                    arm: run.arm,
                    value,
                    range,
                });
            }
        }
        match &run.status {
            RunStatus::Completed => {
                let budget = manifest.arm_budget(run.arm);
                if let Err(exceeded) = budget.validate_usage(run.usage) {
                    return Err(ReportError::CompletedRunBudgetExceeded {
                        pair: run.pair,
                        arm: run.arm,
                        exceeded,
                    });
                }
            }
            RunStatus::Failed(_) => {
                for (metric, value) in &run.metrics {
                    if value.is_some() {
                        return Err(ReportError::FailedRunHasValue {
                            metric: metric.clone(),
                            pair: run.pair,
                            arm: run.arm,
                        });
                    }
                }
            }
        }
    }
    let mut ordered = Vec::with_capacity(pairs.len() * 2);
    for pair in pairs {
        for arm in [ArmRole::Control, ArmRole::Intervention] {
            let found = runs
                .iter()
                .find(|run| run.pair == *pair && run.arm == arm)
                .ok_or(ReportError::MissingRun { pair: *pair, arm })?;
            ordered.push(found.clone());
        }
    }
    Ok(ordered)
}

#[allow(clippy::too_many_arguments)]
fn analyze_metric(
    spec: &MetricSpec,
    pairs: &[SeedPair],
    runs: &[RunOutcome],
    estimator: Estimator,
    bootstrap_resamples: u32,
    confidence_level: f64,
    base_bootstrap_seed: u64,
) -> Result<MetricReport, ReportError> {
    let mut control: Vec<Option<f64>> = Vec::with_capacity(pairs.len());
    let mut intervention: Vec<Option<f64>> = Vec::with_capacity(pairs.len());
    for (index, _) in pairs.iter().enumerate() {
        let control_run = &runs[index * 2];
        let intervention_run = &runs[index * 2 + 1];
        control.push(control_run.metrics.get(&spec.name).copied().flatten());
        intervention.push(intervention_run.metrics.get(&spec.name).copied().flatten());
    }
    let sign = estimator
        .sign_test(&control, &intervention)
        .map_err(|error| ReportError::Stats {
            metric: spec.name.clone(),
            error,
        })?;
    let bootstrap_seed = derive_metric_bootstrap_seed(base_bootstrap_seed, &spec.name);
    let config = BootstrapConfig::new(bootstrap_seed, bootstrap_resamples, confidence_level)
        .map_err(|error| ReportError::Stats {
            metric: spec.name.clone(),
            error,
        })?;
    let valid_pair_fraction = if pairs.is_empty() {
        0.0
    } else {
        sign.pairs_valid as f64 / pairs.len() as f64
    };
    let mut control_missing = 0_usize;
    let mut intervention_missing = 0_usize;
    let mut both_missing = 0_usize;
    for (control_value, intervention_value) in control.iter().zip(intervention.iter()) {
        match (control_value, intervention_value) {
            (None, Some(_)) => control_missing += 1,
            (Some(_), None) => intervention_missing += 1,
            (None, None) => both_missing += 1,
            (Some(_), Some(_)) => {}
        }
    }
    let control_values: Vec<f64> = control
        .iter()
        .zip(intervention.iter())
        .filter_map(|(control, intervention)| match (control, intervention) {
            (Some(c), Some(_)) => Some(*c),
            _ => None,
        })
        .collect();
    let intervention_values: Vec<f64> = control
        .iter()
        .zip(intervention.iter())
        .filter_map(|(control, intervention)| match (control, intervention) {
            (Some(_), Some(i)) => Some(*i),
            _ => None,
        })
        .collect();
    let control_summary = if control_values.is_empty() {
        None
    } else {
        Some(
            estimator
                .summarize(&control_values)
                .map_err(|error| ReportError::Stats {
                    metric: spec.name.clone(),
                    error,
                })?,
        )
    };
    let intervention_summary = if intervention_values.is_empty() {
        None
    } else {
        Some(
            estimator
                .summarize(&intervention_values)
                .map_err(|error| ReportError::Stats {
                    metric: spec.name.clone(),
                    error,
                })?,
        )
    };
    let (status, mean_difference, oriented_difference, bootstrap_interval, oriented_interval) =
        if sign.pairs_valid == 0 {
            (MetricStatus::NoValidPairs, None, None, None, None)
        } else {
            let paired = estimator
                .paired_mean_difference(&control, &intervention, &config)
                .map_err(|error| ReportError::Stats {
                    metric: spec.name.clone(),
                    error,
                })?;
            let oriented = spec.direction.orient(paired.mean_difference);
            let (lower, upper) = spec.direction.orient_interval(
                paired.bootstrap_interval.lower,
                paired.bootstrap_interval.upper,
            );
            (
                MetricStatus::Evaluated,
                Some(paired.mean_difference),
                Some(oriented),
                Some(paired.bootstrap_interval),
                Some(Interval { lower, upper }),
            )
        };
    let (positive_sign_rate, wilson_interval) = if sign.tested == 0 {
        (None, None)
    } else {
        let rate = sign.positive as f64 / sign.tested as f64;
        let interval = estimator
            .wilson_interval(sign.positive, sign.tested, confidence_level)
            .map_err(|error| ReportError::Stats {
                metric: spec.name.clone(),
                error,
            })?;
        (Some(rate), Some(interval))
    };
    let raw_p_value = sign.p_value;
    let decision = MetricDecision {
        status: DecisionStatus::Indeterminate,
        checks: DecisionChecks {
            sufficient_valid_pairs: false,
            adjusted_significant: false,
            practical_effect_met: false,
            practical_harm_met: false,
            bootstrap_excludes_zero_beneficial: false,
            bootstrap_excludes_zero_harmful: false,
        },
    };
    Ok(MetricReport {
        name: spec.name.clone(),
        unit: spec.unit.clone(),
        direction: spec.direction,
        status,
        pairs_total: sign.pairs_total,
        pairs_valid: sign.pairs_valid,
        pairs_excluded: sign.pairs_excluded,
        control_missing,
        intervention_missing,
        both_missing,
        valid_pair_fraction,
        control_summary,
        intervention_summary,
        mean_difference,
        oriented_difference,
        bootstrap_interval,
        oriented_interval,
        bootstrap_seed,
        bootstrap_resamples,
        confidence_level,
        sign_test: sign,
        positive_sign_rate,
        wilson_interval,
        raw_p_value,
        adjusted_p_value: None,
        decision,
    })
}

fn decide_metric(metric: &MetricReport, threshold: DecisionThreshold) -> MetricDecision {
    let sufficient_valid_pairs =
        metric.pairs_valid > 0 && metric.valid_pair_fraction >= threshold.min_valid_pair_fraction;
    let adjusted_significant = metric.adjusted_p_value.is_some_and(|p| p < threshold.alpha);
    let practical_effect_met = metric
        .oriented_difference
        .is_some_and(|value| value > 0.0 && value >= threshold.practical_effect);
    let practical_harm_met = metric
        .oriented_difference
        .is_some_and(|value| value < 0.0 && -value >= threshold.practical_effect);
    let bootstrap_excludes_zero_beneficial = metric
        .oriented_interval
        .is_some_and(|interval| interval.lower > 0.0);
    let bootstrap_excludes_zero_harmful = metric
        .oriented_interval
        .is_some_and(|interval| interval.upper < 0.0);
    let checks = DecisionChecks {
        sufficient_valid_pairs,
        adjusted_significant,
        practical_effect_met,
        practical_harm_met,
        bootstrap_excludes_zero_beneficial,
        bootstrap_excludes_zero_harmful,
    };
    let status = if !sufficient_valid_pairs {
        DecisionStatus::InsufficientData
    } else if adjusted_significant && practical_effect_met && bootstrap_excludes_zero_beneficial {
        DecisionStatus::Supported
    } else if adjusted_significant && practical_harm_met && bootstrap_excludes_zero_harmful {
        DecisionStatus::Harmful
    } else if adjusted_significant && (practical_effect_met || practical_harm_met) {
        DecisionStatus::Indeterminate
    } else if adjusted_significant {
        DecisionStatus::BelowPracticalEffect
    } else {
        DecisionStatus::Indeterminate
    };
    MetricDecision { status, checks }
}

fn write_optional_fixed(writer: &mut JsonWriter, value: Option<f64>) -> Result<(), JsonError> {
    match value {
        Some(value) => writer.fixed(value, CANONICAL_DECIMAL_PLACES),
        None => writer.null(),
    }
}

fn write_optional_u64(writer: &mut JsonWriter, value: Option<u64>) -> Result<(), JsonError> {
    match value {
        Some(value) => writer.u64(value),
        None => writer.null(),
    }
}

fn write_summary(writer: &mut JsonWriter, summary: &Summary) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("count")?;
    writer.u64(summary.count as u64)?;
    writer.key("mean")?;
    writer.fixed(summary.mean, CANONICAL_DECIMAL_PLACES)?;
    writer.key("min")?;
    writer.fixed(summary.min, CANONICAL_DECIMAL_PLACES)?;
    writer.key("max")?;
    writer.fixed(summary.max, CANONICAL_DECIMAL_PLACES)?;
    writer.key("p25")?;
    writer.fixed(summary.p25, CANONICAL_DECIMAL_PLACES)?;
    writer.key("median")?;
    writer.fixed(summary.median, CANONICAL_DECIMAL_PLACES)?;
    writer.key("p75")?;
    writer.fixed(summary.p75, CANONICAL_DECIMAL_PLACES)?;
    writer.key("sample_stddev")?;
    write_optional_fixed(writer, summary.sample_stddev)?;
    writer.end_object()
}

fn write_optional_summary(
    writer: &mut JsonWriter,
    summary: Option<&Summary>,
) -> Result<(), JsonError> {
    match summary {
        Some(summary) => write_summary(writer, summary),
        None => writer.null(),
    }
}

fn write_interval(writer: &mut JsonWriter, interval: Interval) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("lower")?;
    writer.fixed(interval.lower, CANONICAL_DECIMAL_PLACES)?;
    writer.key("upper")?;
    writer.fixed(interval.upper, CANONICAL_DECIMAL_PLACES)?;
    writer.end_object()
}

fn write_optional_interval(
    writer: &mut JsonWriter,
    interval: Option<Interval>,
) -> Result<(), JsonError> {
    match interval {
        Some(interval) => write_interval(writer, interval),
        None => writer.null(),
    }
}

fn write_sign_test(writer: &mut JsonWriter, sign: &SignTestResult) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("pairs_total")?;
    writer.u64(sign.pairs_total as u64)?;
    writer.key("pairs_valid")?;
    writer.u64(sign.pairs_valid as u64)?;
    writer.key("pairs_excluded")?;
    writer.u64(sign.pairs_excluded as u64)?;
    writer.key("positive")?;
    writer.u64(sign.positive)?;
    writer.key("negative")?;
    writer.u64(sign.negative)?;
    writer.key("ties")?;
    writer.u64(sign.ties)?;
    writer.key("tested")?;
    writer.u64(sign.tested)?;
    writer.key("p_value")?;
    write_optional_fixed(writer, sign.p_value)?;
    writer.end_object()
}

fn write_decision(writer: &mut JsonWriter, decision: &MetricDecision) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("status")?;
    writer.string(decision.status.as_str())?;
    writer.key("checks")?;
    writer.begin_object()?;
    writer.key("sufficient_valid_pairs")?;
    writer.bool(decision.checks.sufficient_valid_pairs)?;
    writer.key("adjusted_significant")?;
    writer.bool(decision.checks.adjusted_significant)?;
    writer.key("practical_effect_met")?;
    writer.bool(decision.checks.practical_effect_met)?;
    writer.key("practical_harm_met")?;
    writer.bool(decision.checks.practical_harm_met)?;
    writer.key("bootstrap_excludes_zero_beneficial")?;
    writer.bool(decision.checks.bootstrap_excludes_zero_beneficial)?;
    writer.key("bootstrap_excludes_zero_harmful")?;
    writer.bool(decision.checks.bootstrap_excludes_zero_harmful)?;
    writer.end_object()?;
    writer.end_object()
}

fn write_metric_report(writer: &mut JsonWriter, metric: &MetricReport) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("name")?;
    writer.string(&metric.name)?;
    writer.key("unit")?;
    writer.string(&metric.unit)?;
    writer.key("direction")?;
    writer.string(metric.direction.as_str())?;
    writer.key("status")?;
    writer.string(metric.status.as_str())?;
    writer.key("pairs_total")?;
    writer.u64(metric.pairs_total as u64)?;
    writer.key("pairs_valid")?;
    writer.u64(metric.pairs_valid as u64)?;
    writer.key("pairs_excluded")?;
    writer.u64(metric.pairs_excluded as u64)?;
    writer.key("control_missing")?;
    writer.u64(metric.control_missing as u64)?;
    writer.key("intervention_missing")?;
    writer.u64(metric.intervention_missing as u64)?;
    writer.key("both_missing")?;
    writer.u64(metric.both_missing as u64)?;
    writer.key("valid_pair_fraction")?;
    writer.fixed(metric.valid_pair_fraction, CANONICAL_DECIMAL_PLACES)?;
    writer.key("control_summary")?;
    write_optional_summary(writer, metric.control_summary.as_ref())?;
    writer.key("intervention_summary")?;
    write_optional_summary(writer, metric.intervention_summary.as_ref())?;
    writer.key("mean_difference")?;
    write_optional_fixed(writer, metric.mean_difference)?;
    writer.key("oriented_difference")?;
    write_optional_fixed(writer, metric.oriented_difference)?;
    writer.key("bootstrap_interval")?;
    write_optional_interval(writer, metric.bootstrap_interval)?;
    writer.key("oriented_interval")?;
    write_optional_interval(writer, metric.oriented_interval)?;
    writer.key("bootstrap_seed")?;
    writer.u64(metric.bootstrap_seed)?;
    writer.key("bootstrap_resamples")?;
    writer.u64(u64::from(metric.bootstrap_resamples))?;
    writer.key("confidence_level")?;
    writer.fixed(metric.confidence_level, CANONICAL_DECIMAL_PLACES)?;
    writer.key("sign_test")?;
    write_sign_test(writer, &metric.sign_test)?;
    writer.key("positive_sign_rate")?;
    write_optional_fixed(writer, metric.positive_sign_rate)?;
    writer.key("wilson_interval")?;
    write_optional_interval(writer, metric.wilson_interval)?;
    writer.key("raw_p_value")?;
    write_optional_fixed(writer, metric.raw_p_value)?;
    writer.key("adjusted_p_value")?;
    write_optional_fixed(writer, metric.adjusted_p_value)?;
    writer.key("decision")?;
    write_decision(writer, &metric.decision)?;
    writer.end_object()
}

fn write_failure(writer: &mut JsonWriter, failure: &RunFailure) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("kind")?;
    writer.string(failure.kind())?;
    match failure {
        RunFailure::WorldFailed { code } | RunFailure::InvalidWorldFailureCode { code } => {
            writer.key("code")?;
            writer.string(code)?;
        }
        RunFailure::BudgetExceeded(exceeded) => {
            writer.key("resource")?;
            writer.string(exceeded.resource.as_str())?;
            writer.key("used")?;
            writer.u64(exceeded.used)?;
            writer.key("limit")?;
            writer.u64(exceeded.limit)?;
        }
        RunFailure::UnknownMetric { metric } | RunFailure::NonFiniteMetric { metric } => {
            writer.key("metric")?;
            writer.string(metric)?;
        }
        RunFailure::MetricOutOfRange {
            metric,
            value,
            range,
        } => {
            writer.key("metric")?;
            writer.string(metric)?;
            writer.key("value")?;
            writer.fixed(*value, CANONICAL_DECIMAL_PLACES)?;
            writer.key("min")?;
            writer.fixed(range.min, CANONICAL_DECIMAL_PLACES)?;
            writer.key("max")?;
            writer.fixed(range.max, CANONICAL_DECIMAL_PLACES)?;
        }
    }
    writer.end_object()
}

fn write_run_outcome(
    writer: &mut JsonWriter,
    manifest: &ExperimentManifest,
    run: &RunOutcome,
) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("run_id")?;
    writer.string(run.run_id.as_str())?;
    writer.key("arm")?;
    writer.string(run.arm.as_str())?;
    writer.key("arm_id")?;
    let arm_id = match run.arm {
        ArmRole::Control => &manifest.control().id,
        ArmRole::Intervention => &manifest.intervention().id,
    };
    writer.string(arm_id)?;
    writer.key("pair")?;
    writer.begin_object()?;
    writer.key("control_seed")?;
    writer.u64(run.pair.control_seed)?;
    writer.key("intervention_seed")?;
    writer.u64(run.pair.intervention_seed)?;
    writer.key("matching")?;
    writer.string(run.pair.matching.as_str())?;
    writer.end_object()?;
    writer.key("pair_index")?;
    writer.u64(run.pair_index as u64)?;
    writer.key("status")?;
    match &run.status {
        RunStatus::Completed => writer.string("completed")?,
        RunStatus::Failed(_) => writer.string("failed")?,
    }
    writer.key("failure")?;
    match &run.status {
        RunStatus::Completed => writer.null()?,
        RunStatus::Failed(failure) => write_failure(writer, failure)?,
    }
    writer.key("metrics")?;
    writer.begin_array()?;
    for (name, value) in &run.metrics {
        writer.begin_object()?;
        writer.key("name")?;
        writer.string(name)?;
        writer.key("value")?;
        write_optional_fixed(writer, *value)?;
        writer.end_object()?;
    }
    writer.end_array()?;
    writer.key("usage")?;
    writer.begin_object()?;
    writer.key("cpu_millis")?;
    writer.u64(run.usage.cpu_millis)?;
    writer.key("actions")?;
    writer.u64(run.usage.actions)?;
    writer.end_object()?;
    writer.end_object()
}

fn write_receipt(writer: &mut JsonWriter, receipt: &ExecutionReceipt) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("manifest_semantic_digest")?;
    writer.string(&receipt.manifest_semantic_digest)?;
    writer.key("manifest_full_digest")?;
    writer.string(&receipt.manifest_full_digest)?;
    writer.key("machine")?;
    writer.string(&receipt.machine)?;
    writer.key("elapsed_millis")?;
    write_optional_u64(writer, receipt.elapsed_millis)?;
    writer.key("configured_workers")?;
    writer.u64(receipt.configured_workers as u64)?;
    writer.key("executed_workers")?;
    writer.u64(receipt.executed_workers as u64)?;
    writer.key("run_count")?;
    writer.u64(receipt.run_count as u64)?;
    writer.end_object()
}

fn encode_report(
    manifest: &ExperimentManifest,
    metrics: &[MetricReport],
    runs: &[RunOutcome],
    receipt: Option<&ExecutionReceipt>,
) -> Result<String, JsonError> {
    let mut writer = JsonWriter::new();
    writer.begin_object()?;
    writer.key("schema")?;
    writer.string(REPORT_SCHEMA)?;
    writer.key("schema_version")?;
    writer.u64(u64::from(REPORT_SCHEMA_VERSION))?;
    writer.key("manifest_semantic_digest")?;
    writer.string(manifest.semantic_digest())?;
    writer.key("estimator")?;
    writer.string(manifest.estimator().as_str())?;
    writer.key("split")?;
    write_split_declaration(&mut writer, manifest.split())?;
    writer.key("metrics")?;
    writer.begin_array()?;
    for metric in metrics {
        write_metric_report(&mut writer, metric)?;
    }
    writer.end_array()?;
    writer.key("runs")?;
    writer.begin_array()?;
    for run in runs {
        write_run_outcome(&mut writer, manifest, run)?;
    }
    writer.end_array()?;
    if let Some(receipt) = receipt {
        writer.key("receipt")?;
        write_receipt(&mut writer, receipt)?;
    }
    writer.end_object()?;
    writer.finish()
}
