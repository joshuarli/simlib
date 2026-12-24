//! Release-mode branching benchmark and long-run resident-memory receipts.
//!
//! The timing comparison uses the median of [`TIMING_ROUNDS`] fixed-seed runs
//! after one warm-up round per backend. Wall-clock nanoseconds and resident-set
//! readings are receipts only; they never enter canonical state or the
//! deterministic workload outcomes. RSS is read safely from
//! `/proc/self/status` (`VmRSS`) where available and otherwise through
//! `std::process::Command` invoking `ps -o rss= -p <pid>` on the current
//! process in a fresh child probe for each backend and repetition; no `unsafe`
//! or custom allocator is used.
//!
//! The adoption gate is predeclared before measuring:
//!
//! - representative workload (`sparse`): page copy-on-write must improve
//!   branch time or live-pool RSS working set by at least 20% over the deep
//!   clone baseline;
//! - other supported workload (`dense`): page copy-on-write must not regress
//!   branch time or live-pool RSS working set by more than 5% over the deep
//!   clone baseline.
//!
//! If either condition fails, the baseline is retained. The serialized replay
//! checkpoint backend is measured and reported alongside, not substituted for
//! the stronger deep-clone baseline in the gate.

use std::collections::BTreeMap;
use std::process::Command;
use std::time::Instant;

use crate::SuiteError;
use crate::model::World;
use crate::storage::{BranchStore, CheckpointState, DeepCloneState, PageCowState};
use crate::workload::{
    BENCH_PAGE_COUNT, DENSE_NAME, SPARSE_NAME, WorkloadRun, WorkloadSpec, apply_mutations, execute,
};

/// Measured timing rounds per backend and workload (>= 7 predeclared).
pub const TIMING_ROUNDS: usize = 9;

/// Warm-up rounds per backend and workload before measured rounds.
pub const WARMUP_ROUNDS: usize = 1;

/// Fresh-process RSS probe repetitions per backend and workload.
pub const RSS_PROBE_REPEATS: usize = 3;

/// Live branch/snapshot pairs retained in the RSS pool probe.
pub const RSS_POOL_BRANCHES: usize = 24;

/// Create/mutate/snapshot/drop waves for long-run RSS drift.
pub const RSS_CYCLES: usize = 8;

/// Branch/snapshot pairs created and dropped in each long-run wave.
pub const RSS_BRANCHES_PER_CYCLE: usize = 4;

/// Predeclared minimum improvement on the representative workload.
pub const MIN_IMPROVEMENT_PERCENT: f64 = 20.0;

/// Predeclared maximum regression on the other supported workload.
pub const MAX_REGRESSION_PERCENT: f64 = 5.0;

const _: () = assert!(TIMING_ROUNDS >= 7);

/// Branching backend under comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    /// Deep clone of one flat state array.
    DeepClone,
    /// Serialized `sim-replay` checkpoint and reload.
    Checkpoint,
    /// Page-granular copy-on-write over `std::sync::Arc` pages.
    PageCow,
}

impl BackendKind {
    /// All backends in deterministic report order.
    pub const ALL: [Self; 3] = [Self::DeepClone, Self::Checkpoint, Self::PageCow];

    /// Stable backend name used in receipts and child-process arguments.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::DeepClone => "deep-clone",
            Self::Checkpoint => "checkpoint",
            Self::PageCow => "page-cow",
        }
    }

    /// Parses a backend name from a receipt command argument.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "deep-clone" => Some(Self::DeepClone),
            "checkpoint" => Some(Self::Checkpoint),
            "page-cow" => Some(Self::PageCow),
            _ => None,
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::DeepClone => 0,
            Self::Checkpoint => 1,
            Self::PageCow => 2,
        }
    }
}

/// Mutation-density workload under comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadKind {
    /// Sparse low-churn writes concentrated in a few pages.
    Sparse,
    /// Dense high-churn writes spread across every page.
    Dense,
}

impl WorkloadKind {
    /// All workloads in deterministic report order.
    pub const ALL: [Self; 2] = [Self::Sparse, Self::Dense];

    /// Stable workload name used in receipts and child-process arguments.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sparse => SPARSE_NAME,
            Self::Dense => DENSE_NAME,
        }
    }

    /// Parses a workload name from a receipt command argument.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            SPARSE_NAME => Some(Self::Sparse),
            DENSE_NAME => Some(Self::Dense),
            _ => None,
        }
    }

    /// Builds the workload specification at `page_count` pages.
    #[must_use]
    pub const fn spec(self, page_count: usize) -> WorkloadSpec {
        match self {
            Self::Sparse => WorkloadSpec::sparse(page_count),
            Self::Dense => WorkloadSpec::dense(page_count),
        }
    }
}

/// Host context printed as a receipt; never part of simulation state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineContext {
    /// Operating system reported by Rust's target constants.
    pub os: String,
    /// CPU architecture reported by Rust's target constants.
    pub arch: String,
    /// OS product version from `sw_vers` or kernel release fallback.
    pub os_version: String,
    /// CPU brand string from `sysctl`, or `unknown`.
    pub cpu_brand: String,
    /// Logical CPU count available to this process.
    pub logical_cpus: usize,
}

/// One RSS measurement from a fresh probe child, in `ps`-reported KiB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RssProbe {
    /// Resident set after root construction and one warm-up cycle.
    pub initial_kib: u64,
    /// Resident set with the live branch/snapshot pool retained.
    pub peak_kib: u64,
    /// Resident set after dropping the live pool.
    pub after_drop_kib: u64,
    /// Resident set after the first create/drop cycle.
    pub after_first_cycle_kib: u64,
    /// Resident set after all create/drop cycles.
    pub after_cycles_kib: u64,
}

impl RssProbe {
    /// Peak live-pool working-set delta over the post-warm-up baseline.
    #[must_use]
    pub fn peak_delta_kib(&self) -> i64 {
        i64::try_from(self.peak_kib).unwrap_or(i64::MAX)
            - i64::try_from(self.initial_kib).unwrap_or(0)
    }

    /// Long-run RSS drift across create/drop cycles after the first cycle.
    #[must_use]
    pub fn cycle_growth_kib(&self) -> i64 {
        i64::try_from(self.after_cycles_kib).unwrap_or(i64::MAX)
            - i64::try_from(self.after_first_cycle_kib).unwrap_or(0)
    }

    /// RSS retained above baseline immediately after dropping the live pool.
    #[must_use]
    pub fn after_drop_delta_kib(&self) -> i64 {
        i64::try_from(self.after_drop_kib).unwrap_or(i64::MAX)
            - i64::try_from(self.initial_kib).unwrap_or(0)
    }
}

/// Median RSS summary over fresh probe processes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RssSummary {
    /// Number of fresh-child repetitions.
    pub rounds: usize,
    /// Median initial RSS in KiB.
    pub initial_kib_median: u64,
    /// Median peak live-pool delta in KiB.
    pub peak_delta_kib_median: i64,
    /// Median RSS retained after dropping the live pool, in KiB.
    pub after_drop_delta_kib_median: i64,
    /// Median long-run cycle drift in KiB.
    pub cycle_growth_kib_median: i64,
    /// Raw probe samples in repetition order.
    pub samples: Vec<RssProbe>,
}

/// One timing sample from a workload run, in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimingSample {
    /// Fork, mutation, snapshot and rollback nanoseconds.
    pub branch_ns: u128,
    /// Canonical checkpoint encoding and digest nanoseconds.
    pub checkpoint_ns: u128,
    /// Whole workload run nanoseconds.
    pub total_ns: u128,
}

/// Median timing receipt for one backend and workload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimingSummary {
    /// Number of measured rounds.
    pub rounds: usize,
    /// Median branch operation time.
    pub branch_ns_median: u128,
    /// Fastest branch operation time.
    pub branch_ns_min: u128,
    /// Slowest branch operation time.
    pub branch_ns_max: u128,
    /// Median canonical checkpoint time.
    pub checkpoint_ns_median: u128,
    /// Median whole-workload time.
    pub total_ns_median: u128,
}

/// Bench receipt for one backend on one workload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendWorkloadReport {
    /// Backend kind.
    pub backend: BackendKind,
    /// Timing summary.
    pub timing: TimingSummary,
    /// Long-run RSS summary.
    pub rss: RssSummary,
}

/// Bench receipt for one workload across all backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkloadBenchReport {
    /// Workload kind.
    pub workload: WorkloadKind,
    /// Workload specification at the benchmark page count.
    pub spec: WorkloadSpec,
    /// Deterministic mutation action units per run.
    pub action_units: u64,
    /// Branches created per run.
    pub branches_created: u64,
    /// Snapshots captured per run.
    pub snapshots: u64,
    /// Rollbacks restored per run.
    pub rollbacks: u64,
    /// Checkpoints recorded per run.
    pub checkpoints_recorded: u64,
    /// Shared final canonical digest across every round and backend.
    pub final_digest: String,
    /// Final canonical byte length.
    pub final_canonical_bytes: usize,
    /// Backend receipts in [`BackendKind::ALL`] order.
    pub backends: Vec<BackendWorkloadReport>,
}

/// Predeclared gate thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateThresholds {
    /// Minimum improvement percentage on the representative workload.
    pub min_improvement_percent: f64,
    /// Maximum regression percentage on the other workload.
    pub max_regression_percent: f64,
}

/// Thresholds fixed before any measurement.
pub const PREDECLARED_THRESHOLDS: GateThresholds = GateThresholds {
    min_improvement_percent: MIN_IMPROVEMENT_PERCENT,
    max_regression_percent: MAX_REGRESSION_PERCENT,
};

/// Inputs to the pure adoption gate decision.
#[derive(Debug, Clone, PartialEq)]
pub struct GateInputs {
    /// Representative workload expected to benefit.
    pub representative: WorkloadKind,
    /// Other supported workload that must not regress.
    pub other: WorkloadKind,
    /// Retained baseline backend.
    pub baseline: BackendKind,
    /// Candidate backend.
    pub candidate: BackendKind,
    /// Representative baseline median branch nanoseconds.
    pub rep_baseline_branch_ns: u128,
    /// Representative candidate median branch nanoseconds.
    pub rep_candidate_branch_ns: u128,
    /// Representative baseline median live-pool RSS delta KiB.
    pub rep_baseline_peak_delta_kib: i64,
    /// Representative candidate median live-pool RSS delta KiB.
    pub rep_candidate_peak_delta_kib: i64,
    /// Other baseline median branch nanoseconds.
    pub other_baseline_branch_ns: u128,
    /// Other candidate median branch nanoseconds.
    pub other_candidate_branch_ns: u128,
    /// Other baseline median live-pool RSS delta KiB.
    pub other_baseline_peak_delta_kib: i64,
    /// Other candidate median live-pool RSS delta KiB.
    pub other_candidate_peak_delta_kib: i64,
}

/// Honest gate outcome computed from measured receipts.
#[derive(Debug, Clone, PartialEq)]
pub struct GateDecision {
    /// Representative workload.
    pub representative: WorkloadKind,
    /// Other supported workload.
    pub other: WorkloadKind,
    /// Baseline backend.
    pub baseline: BackendKind,
    /// Candidate backend.
    pub candidate: BackendKind,
    /// Predeclared minimum improvement percentage.
    pub min_improvement_percent: f64,
    /// Predeclared maximum regression percentage.
    pub max_regression_percent: f64,
    /// Representative branch-time improvement percentage (positive is better).
    pub rep_branch_improvement_percent: f64,
    /// Representative live-pool RSS improvement percentage (positive is better).
    pub rep_rss_improvement_percent: f64,
    /// Whether branch time alone cleared the representative threshold.
    pub rep_branch_pass: bool,
    /// Whether live-pool RSS alone cleared the representative threshold.
    pub rep_rss_pass: bool,
    /// Whether either representative improvement cleared the threshold.
    pub rep_improvement_pass: bool,
    /// Other workload branch-time regression percentage (positive is worse).
    pub other_branch_regression_percent: f64,
    /// Other workload live-pool RSS regression percentage (positive is worse).
    pub other_rss_regression_percent: f64,
    /// Whether branch time stayed within the regression allowance.
    pub other_branch_pass: bool,
    /// Whether live-pool RSS stayed within the regression allowance.
    pub other_rss_pass: bool,
    /// Whether the other workload stayed within both regression allowances.
    pub other_regression_pass: bool,
    /// True only when both gate conditions hold.
    pub adopt_candidate: bool,
    /// Human-readable verdict.
    pub verdict: &'static str,
}

/// Complete release study receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct StudyReport {
    /// Host receipt context.
    pub machine: MachineContext,
    /// Predeclared thresholds.
    pub thresholds: GateThresholds,
    /// Measured timing rounds.
    pub timing_rounds: usize,
    /// Warm-up rounds.
    pub warmup_rounds: usize,
    /// Fresh-process RSS repetitions.
    pub rss_probe_repeats: usize,
    /// Per-workload receipts.
    pub workloads: Vec<WorkloadBenchReport>,
    /// Gate decision.
    pub gate: GateDecision,
}

fn improvement_percent(baseline: f64, candidate: f64) -> f64 {
    if baseline > 0.0 {
        100.0 * (baseline - candidate) / baseline
    } else {
        0.0
    }
}

fn regression_percent(baseline: f64, candidate: f64) -> f64 {
    if baseline > 0.0 {
        100.0 * (candidate - baseline) / baseline
    } else if candidate > 0.0 {
        100.0
    } else {
        0.0
    }
}

/// Applies the predeclared adoption gate to measured receipts.
///
/// The gate is a pure function so it can be exercised with synthetic values.
/// No timing tolerance is applied beyond the declared thresholds, and a
/// failed condition instructs retaining the baseline.
#[must_use]
pub fn evaluate_gate(inputs: &GateInputs, thresholds: &GateThresholds) -> GateDecision {
    let rep_branch_improvement_percent = improvement_percent(
        inputs.rep_baseline_branch_ns as f64,
        inputs.rep_candidate_branch_ns as f64,
    );
    let rep_rss_improvement_percent = improvement_percent(
        inputs.rep_baseline_peak_delta_kib as f64,
        inputs.rep_candidate_peak_delta_kib as f64,
    );
    let rep_branch_pass = rep_branch_improvement_percent >= thresholds.min_improvement_percent;
    let rep_rss_pass = rep_rss_improvement_percent >= thresholds.min_improvement_percent;
    let rep_improvement_pass = rep_branch_pass || rep_rss_pass;

    let other_branch_regression_percent = regression_percent(
        inputs.other_baseline_branch_ns as f64,
        inputs.other_candidate_branch_ns as f64,
    );
    let other_rss_regression_percent = regression_percent(
        inputs.other_baseline_peak_delta_kib as f64,
        inputs.other_candidate_peak_delta_kib as f64,
    );
    let other_branch_pass = other_branch_regression_percent <= thresholds.max_regression_percent;
    let other_rss_pass = other_rss_regression_percent <= thresholds.max_regression_percent;
    let other_regression_pass = other_branch_pass && other_rss_pass;

    let adopt_candidate = rep_improvement_pass && other_regression_pass;
    let verdict = if adopt_candidate {
        "adopt-candidate"
    } else {
        "retain-baseline"
    };

    GateDecision {
        representative: inputs.representative,
        other: inputs.other,
        baseline: inputs.baseline,
        candidate: inputs.candidate,
        min_improvement_percent: thresholds.min_improvement_percent,
        max_regression_percent: thresholds.max_regression_percent,
        rep_branch_improvement_percent,
        rep_rss_improvement_percent,
        rep_branch_pass,
        rep_rss_pass,
        rep_improvement_pass,
        other_branch_regression_percent,
        other_rss_regression_percent,
        other_branch_pass,
        other_rss_pass,
        other_regression_pass,
        adopt_candidate,
        verdict,
    }
}

fn median_u128(values: &mut [u128]) -> u128 {
    values.sort_unstable();
    values.get(values.len() / 2).copied().unwrap_or_default()
}

fn median_u64(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values.get(values.len() / 2).copied().unwrap_or_default()
}

fn median_i64(values: &mut [i64]) -> i64 {
    values.sort_unstable();
    values.get(values.len() / 2).copied().unwrap_or_default()
}

fn summarize_timing(samples: &[TimingSample]) -> TimingSummary {
    let mut branch: Vec<u128> = samples.iter().map(|sample| sample.branch_ns).collect();
    let mut checkpoint: Vec<u128> = samples.iter().map(|sample| sample.checkpoint_ns).collect();
    let mut total: Vec<u128> = samples.iter().map(|sample| sample.total_ns).collect();
    let branch_min = branch.iter().copied().min().unwrap_or_default();
    let branch_max = branch.iter().copied().max().unwrap_or_default();
    TimingSummary {
        rounds: samples.len(),
        branch_ns_median: median_u128(&mut branch),
        branch_ns_min: branch_min,
        branch_ns_max: branch_max,
        checkpoint_ns_median: median_u128(&mut checkpoint),
        total_ns_median: median_u128(&mut total),
    }
}

fn command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn collect_machine_context() -> MachineContext {
    let os_version = command_stdout("sw_vers", &["-productVersion"])
        .or_else(|| command_stdout("uname", &["-r"]))
        .unwrap_or_else(|| "unknown".to_owned());
    let cpu_brand = command_stdout("sysctl", &["-n", "machdep.cpu.brand_string"])
        .or_else(|| command_stdout("uname", &["-p"]))
        .unwrap_or_else(|| "unknown".to_owned());
    MachineContext {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        os_version,
        cpu_brand,
        logical_cpus: std::thread::available_parallelism().map_or(0, usize::from),
    }
}

/// Reads the current process resident set size in KiB.
///
/// On Linux the value comes from `VmRSS` in `/proc/self/status`; elsewhere
/// (and if `/proc` is absent) it is read safely through
/// `ps -o rss= -p <pid>`.
///
/// # Errors
///
/// Returns [`SuiteError::Process`] when `/proc/self/status` exists but has no
/// usable `VmRSS` field, or when `ps` cannot be launched, exits unsuccessfully,
/// or prints a non-numeric RSS value.
pub fn read_rss_kib() -> Result<u64, SuiteError> {
    match std::fs::read_to_string("/proc/self/status") {
        Ok(status) => parse_proc_status_vm_rss(&status)
            .ok_or_else(|| SuiteError::Process("proc status has no VmRSS field".to_owned())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => read_rss_kib_via_ps(),
        Err(error) => Err(SuiteError::Process(format!(
            "read /proc/self/status for RSS: {error}"
        ))),
    }
}

fn read_rss_kib_via_ps() -> Result<u64, SuiteError> {
    let pid = std::process::id().to_string();
    let output = Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .map_err(|error| SuiteError::Process(format!("spawn ps for RSS: {error}")))?;
    if !output.status.success() {
        return Err(SuiteError::Process(format!(
            "ps exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    let text = String::from_utf8(output.stdout)
        .map_err(|error| SuiteError::Process(format!("ps RSS output is not UTF-8: {error}")))?;
    let trimmed = text.trim();
    trimmed.parse::<u64>().map_err(|error| {
        SuiteError::Process(format!(
            "ps RSS output {trimmed:?} is not an integer: {error}"
        ))
    })
}

fn parse_proc_status_vm_rss(status: &str) -> Option<u64> {
    status.lines().find_map(|line| {
        let rest = line.strip_prefix("VmRSS:")?;
        rest.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()
    })
}

fn rss_entry<S: BranchStore>(
    root: &S,
    spec: &WorkloadSpec,
    tag: u64,
) -> Result<(S, S::Snapshot), SuiteError> {
    let mut branch = root.fork_branch(tag)?;
    let _ = apply_mutations(&mut branch, spec, spec.mutations_before_snapshot)?;
    let snapshot = branch.snapshot()?;
    let _ = apply_mutations(&mut branch, spec, spec.mutations_after_snapshot)?;
    Ok((branch, snapshot))
}

fn rss_probe_for<S: BranchStore>(spec: &WorkloadSpec) -> Result<RssProbe, SuiteError> {
    let world = World::from_seed(spec.seed, spec.cell_count())?;
    let root = S::from_world(&world)?;

    for index in 0..2u64 {
        let entry = rss_entry(&root, spec, 0x7000 + index)?;
        drop(entry);
    }
    let initial_kib = read_rss_kib()?;

    let mut pool = Vec::with_capacity(RSS_POOL_BRANCHES);
    for index in 0..RSS_POOL_BRANCHES {
        pool.push(rss_entry(&root, spec, 0x1000 + index as u64)?);
    }
    let peak_kib = read_rss_kib()?;
    drop(pool);
    let after_drop_kib = read_rss_kib()?;

    let mut after_first_cycle_kib = None;
    for cycle in 0..RSS_CYCLES {
        let mut wave = Vec::with_capacity(RSS_BRANCHES_PER_CYCLE);
        for index in 0..RSS_BRANCHES_PER_CYCLE {
            let tag = ((cycle as u64) << 32) | (index as u64 + 1) | 0x8000_0000;
            wave.push(rss_entry(&root, spec, tag)?);
        }
        drop(wave);
        if cycle == 0 {
            after_first_cycle_kib = Some(read_rss_kib()?);
        }
    }
    let after_cycles_kib = read_rss_kib()?;
    Ok(RssProbe {
        initial_kib,
        peak_kib,
        after_drop_kib,
        after_first_cycle_kib: after_first_cycle_kib.unwrap_or(initial_kib),
        after_cycles_kib,
    })
}

fn rss_probe_for_kind(backend: BackendKind, spec: &WorkloadSpec) -> Result<RssProbe, SuiteError> {
    match backend {
        BackendKind::DeepClone => rss_probe_for::<DeepCloneState>(spec),
        BackendKind::Checkpoint => rss_probe_for::<CheckpointState>(spec),
        BackendKind::PageCow => rss_probe_for::<PageCowState>(spec),
    }
}

/// Runs one RSS probe child and prints its `rss-probe ...` receipt line.
///
/// This is the hidden child-process entrypoint used by the benchmark to
/// measure each backend in a fresh allocator state. It is normally invoked
/// through `branch-study --rss-probe <backend> <workload> <pages>`.
///
/// # Errors
///
/// Returns [`SuiteError`] when the workload or RSS measurement fails.
pub fn run_rss_probe_child_cli(
    backend: BackendKind,
    workload: WorkloadKind,
    page_count: usize,
) -> Result<(), SuiteError> {
    let spec = workload.spec(page_count);
    let probe = rss_probe_for_kind(backend, &spec)?;
    println!(
        "rss-probe backend={} workload={} pages={} initial_kib={} peak_kib={} after_drop_kib={} after_first_cycle_kib={} after_cycles_kib={}",
        backend.name(),
        workload.name(),
        page_count,
        probe.initial_kib,
        probe.peak_kib,
        probe.after_drop_kib,
        probe.after_first_cycle_kib,
        probe.after_cycles_kib
    );
    Ok(())
}

fn parse_rss_probe(stdout: &str) -> Result<RssProbe, SuiteError> {
    let line = stdout
        .lines()
        .find(|line| line.starts_with("rss-probe "))
        .ok_or_else(|| {
            SuiteError::Process(format!(
                "RSS probe produced no receipt line; stdout={stdout:?}"
            ))
        })?;
    let mut fields: BTreeMap<&str, &str> = BTreeMap::new();
    for token in line.split_whitespace().skip(1) {
        if let Some((key, value)) = token.split_once('=') {
            fields.insert(key, value);
        }
    }
    let parse_field = |name: &str| -> Result<u64, SuiteError> {
        fields
            .get(name)
            .ok_or_else(|| SuiteError::Process(format!("RSS probe missing field {name}")))?
            .parse::<u64>()
            .map_err(|error| {
                SuiteError::Process(format!("RSS probe field {name} is not an integer: {error}"))
            })
    };
    Ok(RssProbe {
        initial_kib: parse_field("initial_kib")?,
        peak_kib: parse_field("peak_kib")?,
        after_drop_kib: parse_field("after_drop_kib")?,
        after_first_cycle_kib: parse_field("after_first_cycle_kib")?,
        after_cycles_kib: parse_field("after_cycles_kib")?,
    })
}

fn run_rss_probe_process(
    backend: BackendKind,
    workload: WorkloadKind,
) -> Result<RssProbe, SuiteError> {
    let executable = std::env::current_exe()
        .map_err(|error| SuiteError::Process(format!("resolve current executable: {error}")))?;
    let output = Command::new(executable)
        .args([
            "--rss-probe",
            backend.name(),
            workload.name(),
            &BENCH_PAGE_COUNT.to_string(),
        ])
        .output()
        .map_err(|error| SuiteError::Process(format!("spawn RSS probe child: {error}")))?;
    if !output.status.success() {
        return Err(SuiteError::Process(format!(
            "RSS probe child exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    let stdout = String::from_utf8(output.stdout)
        .map_err(|error| SuiteError::Process(format!("RSS probe stdout is not UTF-8: {error}")))?;
    parse_rss_probe(&stdout)
}

fn measure_rss_summary(
    backend: BackendKind,
    workload: WorkloadKind,
) -> Result<RssSummary, SuiteError> {
    let mut samples = Vec::with_capacity(RSS_PROBE_REPEATS);
    for _ in 0..RSS_PROBE_REPEATS {
        samples.push(run_rss_probe_process(backend, workload)?);
    }
    let mut initial: Vec<u64> = samples.iter().map(|probe| probe.initial_kib).collect();
    let mut peak_delta: Vec<i64> = samples.iter().map(RssProbe::peak_delta_kib).collect();
    let mut after_drop: Vec<i64> = samples.iter().map(RssProbe::after_drop_delta_kib).collect();
    let mut cycle_growth: Vec<i64> = samples.iter().map(RssProbe::cycle_growth_kib).collect();
    Ok(RssSummary {
        rounds: samples.len(),
        initial_kib_median: median_u64(&mut initial),
        peak_delta_kib_median: median_i64(&mut peak_delta),
        after_drop_delta_kib_median: median_i64(&mut after_drop),
        cycle_growth_kib_median: median_i64(&mut cycle_growth),
        samples,
    })
}

fn execute_timed(backend: BackendKind, spec: &WorkloadSpec) -> Result<WorkloadRun, SuiteError> {
    match backend {
        BackendKind::DeepClone => execute::<DeepCloneState>(spec, false),
        BackendKind::Checkpoint => execute::<CheckpointState>(spec, false),
        BackendKind::PageCow => execute::<PageCowState>(spec, false),
    }
}

fn run_workload_study(workload: WorkloadKind) -> Result<WorkloadBenchReport, SuiteError> {
    let spec = workload.spec(BENCH_PAGE_COUNT);
    let mut reference = None;
    for backend in BackendKind::ALL {
        for _ in 0..WARMUP_ROUNDS {
            let run = execute_timed(backend, &spec)?;
            match &reference {
                Some(expected) => run.outcome.assert_deterministic_eq(expected)?,
                None => reference = Some(run.outcome),
            }
        }
    }
    let reference = reference.ok_or_else(|| {
        SuiteError::Invariant(format!(
            "workload {} produced no reference run",
            workload.name()
        ))
    })?;

    let mut samples: [Vec<TimingSample>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for round in 0..TIMING_ROUNDS {
        let order: [BackendKind; 3] = if round % 2 == 0 {
            BackendKind::ALL
        } else {
            [
                BackendKind::PageCow,
                BackendKind::Checkpoint,
                BackendKind::DeepClone,
            ]
        };
        for backend in order {
            let outer_start = Instant::now();
            let run = execute_timed(backend, &spec)?;
            let outer_ns = outer_start.elapsed().as_nanos();
            run.outcome.assert_deterministic_eq(&reference)?;
            // `total_ns` is measured inside the workload; keep the outer
            // wall-clock as an independent receipt check in debug builds only.
            debug_assert!(outer_ns >= run.timing.total_ns);
            samples[backend.index()].push(TimingSample {
                branch_ns: run.timing.branch_ns,
                checkpoint_ns: run.timing.checkpoint_ns,
                total_ns: outer_ns,
            });
        }
    }

    let mut backends = Vec::with_capacity(BackendKind::ALL.len());
    for backend in BackendKind::ALL {
        let timing = summarize_timing(&samples[backend.index()]);
        let rss = measure_rss_summary(backend, workload)?;
        backends.push(BackendWorkloadReport {
            backend,
            timing,
            rss,
        });
    }

    Ok(WorkloadBenchReport {
        workload,
        spec,
        action_units: reference.action_units,
        branches_created: reference.branches_created,
        snapshots: reference.snapshots,
        rollbacks: reference.rollbacks,
        checkpoints_recorded: reference.checkpoints_recorded,
        final_digest: reference.final_digest.clone(),
        final_canonical_bytes: reference.final_canonical.len(),
        backends,
    })
}

fn find_backend(
    report: &WorkloadBenchReport,
    backend: BackendKind,
) -> Result<&BackendWorkloadReport, SuiteError> {
    report
        .backends
        .iter()
        .find(|entry| entry.backend == backend)
        .ok_or_else(|| {
            SuiteError::Invariant(format!(
                "workload {} missing backend {}",
                report.workload.name(),
                backend.name()
            ))
        })
}

fn find_workload(
    workloads: &[WorkloadBenchReport],
    workload: WorkloadKind,
) -> Result<&WorkloadBenchReport, SuiteError> {
    workloads
        .iter()
        .find(|entry| entry.workload == workload)
        .ok_or_else(|| SuiteError::Invariant(format!("missing workload {}", workload.name())))
}

/// Runs the complete release timing and long-run RSS study.
///
/// # Errors
///
/// Returns [`SuiteError`] when any semantic determinism assertion, child RSS
/// probe, or host receipt command fails.
pub fn run_study() -> Result<StudyReport, SuiteError> {
    let machine = collect_machine_context();
    let thresholds = PREDECLARED_THRESHOLDS;
    let mut workloads = Vec::with_capacity(WorkloadKind::ALL.len());
    for workload in WorkloadKind::ALL {
        workloads.push(run_workload_study(workload)?);
    }

    let representative = WorkloadKind::Sparse;
    let other = WorkloadKind::Dense;
    let baseline = BackendKind::DeepClone;
    let candidate = BackendKind::PageCow;
    let rep_report = find_workload(&workloads, representative)?;
    let other_report = find_workload(&workloads, other)?;
    let rep_baseline = find_backend(rep_report, baseline)?;
    let rep_candidate = find_backend(rep_report, candidate)?;
    let other_baseline = find_backend(other_report, baseline)?;
    let other_candidate = find_backend(other_report, candidate)?;

    let inputs = GateInputs {
        representative,
        other,
        baseline,
        candidate,
        rep_baseline_branch_ns: rep_baseline.timing.branch_ns_median,
        rep_candidate_branch_ns: rep_candidate.timing.branch_ns_median,
        rep_baseline_peak_delta_kib: rep_baseline.rss.peak_delta_kib_median,
        rep_candidate_peak_delta_kib: rep_candidate.rss.peak_delta_kib_median,
        other_baseline_branch_ns: other_baseline.timing.branch_ns_median,
        other_candidate_branch_ns: other_candidate.timing.branch_ns_median,
        other_baseline_peak_delta_kib: other_baseline.rss.peak_delta_kib_median,
        other_candidate_peak_delta_kib: other_candidate.rss.peak_delta_kib_median,
    };
    let gate = evaluate_gate(&inputs, &thresholds);

    Ok(StudyReport {
        machine,
        thresholds,
        timing_rounds: TIMING_ROUNDS,
        warmup_rounds: WARMUP_ROUNDS,
        rss_probe_repeats: RSS_PROBE_REPEATS,
        workloads,
        gate,
    })
}

#[cfg(test)]
mod tests {
    use super::parse_proc_status_vm_rss;

    #[test]
    fn proc_status_vm_rss_parses_kilobytes() {
        let status = "Name:\tbranch-study\nVmPeak:\t 99999 kB\nVmRSS:\t  12345 kB\nThreads:\t1\n";
        assert_eq!(parse_proc_status_vm_rss(status), Some(12345));
    }

    #[test]
    fn proc_status_vm_rss_rejects_missing_or_malformed_fields() {
        assert_eq!(parse_proc_status_vm_rss("Name:\tx\n"), None);
        assert_eq!(parse_proc_status_vm_rss("VmRSS:\t 12 MB\n"), None);
        assert_eq!(parse_proc_status_vm_rss("VmRSS:\t not-a-number kB\n"), None);
    }
}
