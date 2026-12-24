//! Serial and bounded-parallel local experiment executor.
//!
//! An executor drives a user-supplied deterministic [`crate::executor::World`] once per
//! canonical `(seed pair, arm)` task. Tasks are ordered by the manifest's
//! canonical seed-pair ordering and then by arm (`control`, then
//! `intervention`), so results never depend on declaration order, worker
//! count, thread scheduling or completion order. [`crate::executor::World`] must be `Sync`;
//! parallel execution uses scoped standard-library threads bounded by the
//! configured worker count and reassembles outcomes in task order.
//!
//! # Budget validation and failed runs
//!
//! Every declared arm budget from the immutable manifest is enforced
//! actively: observed CPU milliseconds and action counts above the arm budget
//! turn that run into an explicit [`crate::executor::RunFailure::BudgetExceeded`] rather than a
//! valid result. A world-declared failure, an unknown metric, a nonfinite
//! metric value or a value outside the metric's declared valid range likewise
//! becomes an explicit failed run. Failed runs are never dropped: they keep
//! their semantic run ID, pair, arm, usage and failure reason, and every
//! declared metric is recorded as missing (`None`) so downstream statistics
//! count the excluded pair listwise.
//!
//! # Semantic identity vs execution receipts
//!
//! [`crate::executor::SemanticRunId`] hashes only the manifest's semantic digest, the arm role
//! and the seed pair, so it is fixed-width and independent of declaration
//! order, worker count, timing and machine metadata. [`crate::executor::ExecutionReceipt`]
//! records the batch's audit metadata instead: full manifest digest (declared
//! environment and provenance), runner machine, optional elapsed milliseconds,
//! configured and executed worker counts, and run count. Report serialization
//! keeps semantic results and receipts in separate sections so receipt
//! metadata cannot perturb semantic digests.

use std::collections::BTreeMap;
use std::fmt;

use crate::canonical::fnv1a64_hash;
use crate::manifest::{
    ArmRole, BudgetExceeded, ExperimentManifest, MetricRange, ResourceBudget, ResourceUsage,
    SeedPair, canonical_seed_pairs, text_reason, token_reason,
};

/// Domain tag for semantic run identifiers.
pub const RUN_ID_DOMAIN: &str = "simlib.experiment.run.v1";

/// One `(seed pair, arm)` task handed to a [`World`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorldTask {
    /// Arm being executed.
    pub arm: ArmRole,
    /// Seed pair this run belongs to.
    pub pair: SeedPair,
    /// Canonical index of the seed pair in the experiment population.
    pub pair_index: usize,
}

impl WorldTask {
    /// Returns the seed value for the task's arm: the control seed for
    /// [`ArmRole::Control`] and the intervention seed for
    /// [`ArmRole::Intervention`].
    #[must_use]
    pub const fn seed(&self) -> u64 {
        match self.arm {
            ArmRole::Control => self.pair.control_seed,
            ArmRole::Intervention => self.pair.intervention_seed,
        }
    }

    /// Returns the arm identifier declared by `manifest`.
    #[must_use]
    pub fn arm_id<'a>(&self, manifest: &'a ExperimentManifest) -> &'a str {
        match self.arm {
            ArmRole::Control => &manifest.control().id,
            ArmRole::Intervention => &manifest.intervention().id,
        }
    }
}

/// Deterministic world implementation driven by the executor.
///
/// Implementations must be pure with respect to task inputs and any captured
/// configuration: no ambient entropy, wall clock or network. Returning an
/// error code marks the run failed; usage and metric values are always
/// validated against the manifest by the executor.
pub trait World: Sync {
    /// Runs one task and returns its observed metrics, resource usage and
    /// optional failure code.
    fn run(&self, manifest: &ExperimentManifest, task: &WorldTask) -> WorldOutcome;
}

impl<F> World for F
where
    F: Fn(&ExperimentManifest, &WorldTask) -> WorldOutcome + Sync,
{
    fn run(&self, manifest: &ExperimentManifest, task: &WorldTask) -> WorldOutcome {
        self(manifest, task)
    }
}

/// Deterministic failure code reported by a [`World`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldFailure {
    /// Nonempty single-token failure code.
    pub code: String,
}

impl WorldFailure {
    /// Creates a failure code token.
    #[must_use]
    pub fn new(code: impl Into<String>) -> Self {
        Self { code: code.into() }
    }
}

/// Raw outcome returned by a [`World`] before executor validation.
#[derive(Debug, Clone, PartialEq)]
pub struct WorldOutcome {
    /// Observed metric values keyed by declared metric name. Declared metrics
    /// that are absent are reported as explicit missing values rather than
    /// imputed; unknown or invalid metric entries fail the run.
    pub metrics: BTreeMap<String, f64>,
    /// Observed CPU milliseconds and action count.
    pub usage: ResourceUsage,
    /// Optional world-declared failure.
    pub failure: Option<WorldFailure>,
}

impl WorldOutcome {
    /// Builds a completed outcome from metric observations and usage.
    #[must_use]
    pub fn completed(metrics: BTreeMap<String, f64>, usage: ResourceUsage) -> Self {
        Self {
            metrics,
            usage,
            failure: None,
        }
    }

    /// Builds a failed outcome with a deterministic failure code.
    #[must_use]
    pub fn failed(code: impl Into<String>, usage: ResourceUsage) -> Self {
        Self {
            metrics: BTreeMap::new(),
            usage,
            failure: Some(WorldFailure::new(code)),
        }
    }
}

/// Typed reason a single run is excluded from statistics.
#[derive(Debug, Clone, PartialEq)]
pub enum RunFailure {
    /// The world reported failure with this deterministic code.
    WorldFailed {
        /// Failure code supplied by the world.
        code: String,
    },
    /// The world returned a failure code that is not a valid token.
    InvalidWorldFailureCode {
        /// Invalid code as returned by the world.
        code: String,
    },
    /// Observed usage exceeded the arm's declared resource budget.
    BudgetExceeded(BudgetExceeded),
    /// The world returned a metric not declared in the manifest.
    UnknownMetric {
        /// Undeclared metric name.
        metric: String,
    },
    /// The world returned a NaN or infinite metric value.
    NonFiniteMetric {
        /// Metric with the invalid value.
        metric: String,
    },
    /// The world returned a value outside the metric's declared range.
    MetricOutOfRange {
        /// Metric with the invalid value.
        metric: String,
        /// Observed value.
        value: f64,
        /// Declared inclusive range.
        range: MetricRange,
    },
}

impl RunFailure {
    /// Returns the canonical lowercase failure kind code.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::WorldFailed { .. } => "world_failed",
            Self::InvalidWorldFailureCode { .. } => "invalid_world_failure_code",
            Self::BudgetExceeded(_) => "budget_exceeded",
            Self::UnknownMetric { .. } => "unknown_metric",
            Self::NonFiniteMetric { .. } => "non_finite_metric",
            Self::MetricOutOfRange { .. } => "metric_out_of_range",
        }
    }

    /// Returns the budget overrun when this failure is a budget rejection.
    #[must_use]
    pub const fn budget_exceeded(&self) -> Option<&BudgetExceeded> {
        match self {
            Self::BudgetExceeded(exceeded) => Some(exceeded),
            _ => None,
        }
    }
}

/// Completion status of one validated run.
#[derive(Debug, Clone, PartialEq)]
pub enum RunStatus {
    /// The run completed within budget with valid metric values.
    Completed,
    /// The run failed explicitly and is excluded listwise from statistics.
    Failed(RunFailure),
}

/// Stable semantic identifier for one `(manifest design, arm, seed pair)`
/// run.
///
/// The identifier is `run:fnv1a64:<16 lowercase hex>` and excludes timing,
/// worker count and machine metadata.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemanticRunId(String);

impl SemanticRunId {
    /// Computes the semantic run identifier for `arm` on `pair` under
    /// `manifest`.
    #[must_use]
    pub fn compute(manifest: &ExperimentManifest, arm: ArmRole, pair: SeedPair) -> Self {
        let mut payload = Vec::with_capacity(96);
        payload.extend_from_slice(RUN_ID_DOMAIN.as_bytes());
        payload.push(0);
        payload.extend_from_slice(manifest.semantic_digest().as_bytes());
        payload.push(0);
        payload.extend_from_slice(arm.as_str().as_bytes());
        payload.push(0);
        payload.extend_from_slice(&pair.control_seed.to_le_bytes());
        payload.extend_from_slice(&pair.intervention_seed.to_le_bytes());
        payload.extend_from_slice(pair.matching.as_str().as_bytes());
        let digest = fnv1a64_hash(&payload);
        Self(format!("run:fnv1a64:{digest:016x}"))
    }

    /// Returns the fixed-width identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SemanticRunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validated outcome of one run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunOutcome {
    /// Semantic run identifier excluding timing and machine metadata.
    pub run_id: SemanticRunId,
    /// Arm executed.
    pub arm: ArmRole,
    /// Seed pair executed.
    pub pair: SeedPair,
    /// Canonical index of the seed pair in the manifest population.
    pub pair_index: usize,
    /// Completion or explicit failure status.
    pub status: RunStatus,
    /// Metric observations keyed by declared metric name, canonical order.
    /// Values are `None` for missing metrics and for every metric of a failed
    /// run.
    pub metrics: BTreeMap<String, Option<f64>>,
    /// Observed resource usage.
    pub usage: ResourceUsage,
}

/// Worker policy for execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerCount {
    /// Run tasks sequentially on the calling thread.
    Serial,
    /// Run tasks on at most `workers` scoped standard threads.
    Bounded(usize),
}

/// Execution-wide options including audit receipt metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionOptions {
    /// Worker policy; [`WorkerCount::Bounded`] with zero workers is rejected.
    pub workers: WorkerCount,
    /// Machine or host label recorded in execution receipts only.
    pub machine: String,
    /// Optional elapsed wall time in milliseconds recorded in execution
    /// receipts only; the executor does not read the wall clock.
    pub elapsed_millis: Option<u64>,
}

impl ExecutionOptions {
    /// Creates serial options with the given receipt machine label.
    #[must_use]
    pub fn serial(machine: impl Into<String>) -> Self {
        Self {
            workers: WorkerCount::Serial,
            machine: machine.into(),
            elapsed_millis: None,
        }
    }

    /// Creates bounded-parallel options with the given worker count and
    /// receipt machine label. A zero worker count is rejected by
    /// [`execute`].
    #[must_use]
    pub fn bounded(workers: usize, machine: impl Into<String>) -> Self {
        Self {
            workers: WorkerCount::Bounded(workers),
            machine: machine.into(),
            elapsed_millis: None,
        }
    }
}

impl Default for ExecutionOptions {
    fn default() -> Self {
        Self::serial("unspecified")
    }
}

/// Audit metadata for one execution batch; excluded from semantic run IDs and
/// report semantic digests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionReceipt {
    /// Semantic manifest digest.
    pub manifest_semantic_digest: String,
    /// Full manifest digest including declared environment and provenance.
    pub manifest_full_digest: String,
    /// Runner machine label supplied by the caller.
    pub machine: String,
    /// Optional elapsed wall time supplied by the caller.
    pub elapsed_millis: Option<u64>,
    /// Configured worker count (`1` for serial).
    pub configured_workers: usize,
    /// Worker threads actually used (`min(configured, tasks)`).
    pub executed_workers: usize,
    /// Number of run outcomes in the batch.
    pub run_count: usize,
}

/// Canonically ordered execution results plus audit receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionBatch {
    /// Run outcomes in canonical `(pair, arm)` order.
    pub runs: Vec<RunOutcome>,
    /// Batch audit metadata.
    pub receipt: ExecutionReceipt,
}

/// Fail-closed executor error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionError {
    /// A bounded worker count of zero was requested.
    ZeroWorkers,
    /// Receipt metadata failed validation.
    InvalidMetadata {
        /// Field name.
        field: &'static str,
        /// Failure reason.
        reason: &'static str,
    },
    /// A worker thread panicked while executing tasks.
    WorkerPanicked,
    /// A task index was missing from the assembled parallel results.
    IncompleteRun {
        /// Missing canonical task index.
        index: usize,
    },
}

impl fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroWorkers => f.write_str("bounded worker count must be at least one"),
            Self::InvalidMetadata { field, reason } => {
                write!(f, "invalid execution metadata field {field}: {reason}")
            }
            Self::WorkerPanicked => f.write_str("a worker thread panicked"),
            Self::IncompleteRun { index } => {
                write!(f, "parallel execution lost task index {index}")
            }
        }
    }
}

impl std::error::Error for ExecutionError {}

fn resolve_workers(workers: WorkerCount) -> Result<usize, ExecutionError> {
    match workers {
        WorkerCount::Serial => Ok(1),
        WorkerCount::Bounded(0) => Err(ExecutionError::ZeroWorkers),
        WorkerCount::Bounded(count) => Ok(count),
    }
}

/// Executes every canonical `(pair, arm)` task against `world`.
///
/// Semantic outcomes are identical for [`WorkerCount::Serial`] and any
/// positive [`WorkerCount::Bounded`] count: tasks are deterministic, each
/// outcome is validated independently, and results are reassembled in
/// canonical task order regardless of thread completion order. Receipt
/// metadata differs with the configured worker count, machine and elapsed
/// time and is excluded from semantic identities.
///
/// # Errors
///
/// Returns [`ExecutionError::ZeroWorkers`] for a zero bounded worker count,
/// [`ExecutionError::InvalidMetadata`] for invalid receipt machine text, and
/// [`ExecutionError`] worker errors if a spawned worker fails.
pub fn execute(
    manifest: &ExperimentManifest,
    world: &dyn World,
    options: &ExecutionOptions,
) -> Result<ExecutionBatch, ExecutionError> {
    let configured_workers = resolve_workers(options.workers)?;
    text_reason(&options.machine).map_err(|reason| ExecutionError::InvalidMetadata {
        field: "machine",
        reason,
    })?;
    let pairs = canonical_seed_pairs(manifest.seed_population());
    let mut tasks = Vec::with_capacity(pairs.len() * 2);
    for (pair_index, &pair) in pairs.iter().enumerate() {
        for arm in [ArmRole::Control, ArmRole::Intervention] {
            tasks.push(WorldTask {
                arm,
                pair,
                pair_index,
            });
        }
    }
    let executed_workers = configured_workers.min(tasks.len().max(1));
    let runs = if configured_workers <= 1 || tasks.len() <= 1 {
        tasks
            .iter()
            .map(|task| evaluate_task(manifest, world, task))
            .collect::<Vec<_>>()
    } else {
        execute_parallel(manifest, world, &tasks, configured_workers)?
    };
    let receipt = ExecutionReceipt {
        manifest_semantic_digest: manifest.semantic_digest().to_owned(),
        manifest_full_digest: manifest.full_digest().to_owned(),
        machine: options.machine.clone(),
        elapsed_millis: options.elapsed_millis,
        configured_workers,
        executed_workers,
        run_count: runs.len(),
    };
    Ok(ExecutionBatch { runs, receipt })
}

fn execute_parallel(
    manifest: &ExperimentManifest,
    world: &dyn World,
    tasks: &[WorldTask],
    workers: usize,
) -> Result<Vec<RunOutcome>, ExecutionError> {
    let worker_count = workers.min(tasks.len());
    // Balanced contiguous partition: every worker gets `base` tasks plus one
    // for the first `remainder` workers, so exactly `worker_count` threads
    // spawn and the receipt's executed worker count is accurate.
    let base = tasks.len() / worker_count;
    let remainder = tasks.len() % worker_count;
    let collected: Vec<Result<Vec<(usize, RunOutcome)>, ExecutionError>> =
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(worker_count);
            let mut start = 0_usize;
            for worker in 0..worker_count {
                let len = base + usize::from(worker < remainder);
                let end = start + len;
                let chunk = &tasks[start..end];
                let base_index = start;
                start = end;
                let handle = scope.spawn(move || {
                    let mut local = Vec::with_capacity(chunk.len());
                    for (offset, task) in chunk.iter().enumerate() {
                        local.push((base_index + offset, evaluate_task(manifest, world, task)));
                    }
                    local
                });
                handles.push(handle);
            }
            handles
                .into_iter()
                .map(|handle| handle.join().map_err(|_| ExecutionError::WorkerPanicked))
                .collect()
        });
    let mut indexed: Vec<(usize, RunOutcome)> = Vec::with_capacity(tasks.len());
    for chunk in collected {
        indexed.extend(chunk?);
    }
    indexed.sort_by_key(|&(index, _)| index);
    if indexed.len() != tasks.len() {
        return Err(ExecutionError::IncompleteRun {
            index: indexed.len(),
        });
    }
    let mut runs = Vec::with_capacity(tasks.len());
    for (expected, (index, outcome)) in indexed.into_iter().enumerate() {
        if index != expected {
            return Err(ExecutionError::IncompleteRun { index: expected });
        }
        runs.push(outcome);
    }
    Ok(runs)
}

fn empty_metrics(manifest: &ExperimentManifest) -> BTreeMap<String, Option<f64>> {
    let mut metrics = BTreeMap::new();
    for metric in manifest.metrics() {
        metrics.insert(metric.name.clone(), None);
    }
    metrics
}

fn failed_outcome(
    manifest: &ExperimentManifest,
    task: &WorldTask,
    failure: RunFailure,
    usage: ResourceUsage,
) -> RunOutcome {
    RunOutcome {
        run_id: SemanticRunId::compute(manifest, task.arm, task.pair),
        arm: task.arm,
        pair: task.pair,
        pair_index: task.pair_index,
        status: RunStatus::Failed(failure),
        metrics: empty_metrics(manifest),
        usage,
    }
}

fn evaluate_task(manifest: &ExperimentManifest, world: &dyn World, task: &WorldTask) -> RunOutcome {
    let outcome = world.run(manifest, task);
    let budget: ResourceBudget = manifest.arm_budget(task.arm);
    if let Err(exceeded) = budget.validate_usage(outcome.usage) {
        return failed_outcome(
            manifest,
            task,
            RunFailure::BudgetExceeded(exceeded),
            outcome.usage,
        );
    }
    if let Some(failure) = &outcome.failure {
        let run_failure = match token_reason(&failure.code) {
            Ok(()) => RunFailure::WorldFailed {
                code: failure.code.clone(),
            },
            Err(_) => RunFailure::InvalidWorldFailureCode {
                code: failure.code.clone(),
            },
        };
        return failed_outcome(manifest, task, run_failure, outcome.usage);
    }
    for name in outcome.metrics.keys() {
        if !manifest.metrics().iter().any(|spec| spec.name == *name) {
            return failed_outcome(
                manifest,
                task,
                RunFailure::UnknownMetric {
                    metric: name.clone(),
                },
                outcome.usage,
            );
        }
    }
    for spec in manifest.metrics() {
        let Some(&value) = outcome.metrics.get(&spec.name) else {
            continue;
        };
        if !value.is_finite() {
            return failed_outcome(
                manifest,
                task,
                RunFailure::NonFiniteMetric {
                    metric: spec.name.clone(),
                },
                outcome.usage,
            );
        }
        if let Some(range) = spec.valid_range
            && (value < range.min || value > range.max)
        {
            return failed_outcome(
                manifest,
                task,
                RunFailure::MetricOutOfRange {
                    metric: spec.name.clone(),
                    value,
                    range,
                },
                outcome.usage,
            );
        }
    }
    let mut metrics = empty_metrics(manifest);
    for spec in manifest.metrics() {
        if let Some(&value) = outcome.metrics.get(&spec.name) {
            metrics.insert(spec.name.clone(), Some(value));
        }
    }
    RunOutcome {
        run_id: SemanticRunId::compute(manifest, task.arm, task.pair),
        arm: task.arm,
        pair: task.pair,
        pair_index: task.pair_index,
        status: RunStatus::Completed,
        metrics,
        usage: outcome.usage,
    }
}
