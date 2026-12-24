//! Tuning, sealed split evaluation, calibration and canonical study report.
//!
//! Tuning selects the search shade on the tuning split only through a
//! catalog-issued [`sim_experiment::split::TuningAuthorization`]; the selected
//! parameters are then
//! frozen and reused unchanged for the qualification split and the held-out
//! confirmation split. Each split is evaluated separately: per-metric paired
//! results come from `sim-experiment`'s manifest, executor and report pipeline,
//! calibration intervals come from its Wilson estimator, and no results are
//! pooled across splits, policies or metrics.

use std::fmt;

use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, JsonError, JsonWriter};
use sim_experiment::executor::{ExecutionOptions, RunOutcome, RunStatus};
use sim_experiment::manifest::{
    ArmRole, ExperimentManifest, ManifestError, SplitRole, StoppingRule,
};
use sim_experiment::report::{ExperimentError, ExperimentReport, MetricReport};
use sim_experiment::split::{SplitCatalog, SplitError};
use sim_experiment::stats::{Interval, StatsError, Summary, wilson_interval};
use sim_replay::compare::{ReplayEquivalence, compare_checkpoints};
use sim_replay::consumer::{ReplayConfig, RestoreError};
use sim_replay::digest::Digest;
use sim_replay::envelope::{Envelope, EnvelopeError};
use sim_replay::identity::IdentityError;

use crate::checkpoint::{CaptureError, GameStateConsumer, capture_checkpoint, replay_config};
use crate::eval::{
    BudgetLimits, EvaluatedPolicy, MatchFailure, PerspectiveTotals, PolicyWorld,
    evaluate_policy_pair,
};
use crate::eval::{METRIC_WIN_RATE, METRIC_WORK_UNITS_PER_DECISION};
use crate::game::{GameState, Seat};
use crate::manifests::build_manifest;
use crate::policy::{
    DecisionBudget, MAX_TUNING_SHADE, Policy, SEARCH_POLICY_ID, SEARCH_WORK_UNITS_PER_DECISION,
    SearchParameters, SearchPolicy, UNIFORM_POLICY_ID, UniformPolicy,
};
use crate::seeds::{QUALIFICATION_SEEDS, split_catalog};

/// Schema identifier of the canonical study document.
pub const STUDY_SCHEMA: &str = "simlib.policy-eval.study";
/// Schema version of the canonical study document.
pub const STUDY_SCHEMA_VERSION: u32 = 1;
/// Receipt machine label supplied by this study.
pub const RECEIPT_MACHINE: &str = "policy-eval-local";
/// Worker count used for the bounded determinism comparison.
pub const DETERMINISM_WORKERS: usize = 4;
/// Round index at which the replay checkpoint is restored.
pub const REPLAY_RESTORE_ROUND: u16 = 8;
/// Deterministic tie rule used to pick the tuned shade.
pub const TUNING_TIE_RULE: &str = "max_payoff_then_smallest_shade";

/// Fail-closed study error.
#[derive(Debug)]
pub enum StudyError {
    /// Split catalog construction or authorization failed.
    Split(SplitError),
    /// Manifest validation failed.
    Manifest(ManifestError),
    /// Experiment split validation, execution or report assembly failed.
    Experiment(ExperimentError),
    /// Calibration statistics failed.
    Stats(StatsError),
    /// A match failed closed.
    Match(MatchFailure),
    /// A replay checkpoint could not be captured.
    Capture(CaptureError),
    /// Replay identity construction failed.
    Identity(IdentityError),
    /// A replay checkpoint could not be decoded.
    Envelope(EnvelopeError),
    /// Replay restore rejected a checkpoint.
    Restore(String),
    /// Canonical study document encoding failed.
    Json(JsonError),
    /// An internal cross-check between two deterministic views failed.
    Consistency(String),
}

impl fmt::Display for StudyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Split(error) => write!(f, "split error: {error}"),
            Self::Manifest(error) => write!(f, "manifest error: {error}"),
            Self::Experiment(error) => write!(f, "experiment error: {error}"),
            Self::Stats(error) => write!(f, "statistics error: {error}"),
            Self::Match(error) => write!(f, "match error: {error}"),
            Self::Capture(error) => write!(f, "checkpoint capture error: {error}"),
            Self::Identity(error) => write!(f, "replay identity error: {error}"),
            Self::Envelope(error) => write!(f, "replay envelope error: {error}"),
            Self::Restore(message) => write!(f, "replay restore failed: {message}"),
            Self::Json(error) => write!(f, "canonical study encoding failed: {error}"),
            Self::Consistency(message) => write!(f, "study consistency check failed: {message}"),
        }
    }
}

impl std::error::Error for StudyError {}

impl From<SplitError> for StudyError {
    fn from(error: SplitError) -> Self {
        Self::Split(error)
    }
}

impl From<ManifestError> for StudyError {
    fn from(error: ManifestError) -> Self {
        Self::Manifest(error)
    }
}

impl From<ExperimentError> for StudyError {
    fn from(error: ExperimentError) -> Self {
        Self::Experiment(error)
    }
}

impl From<StatsError> for StudyError {
    fn from(error: StatsError) -> Self {
        Self::Stats(error)
    }
}

impl From<MatchFailure> for StudyError {
    fn from(error: MatchFailure) -> Self {
        Self::Match(error)
    }
}

impl From<CaptureError> for StudyError {
    fn from(error: CaptureError) -> Self {
        Self::Capture(error)
    }
}

impl From<IdentityError> for StudyError {
    fn from(error: IdentityError) -> Self {
        Self::Identity(error)
    }
}

impl From<JsonError> for StudyError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

/// One tuning candidate row for the bounded-search shade grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TuningRow {
    /// Candidate search parameters.
    pub search: SearchParameters,
    /// Totals over the tuning split, both seat perspectives.
    pub totals: PerspectiveTotals,
}

/// Result of tuning on the sealed tuning split only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TuningOutcome {
    /// Frozen selected search parameters.
    pub selected: SearchParameters,
    /// Catalog digest the tuning authorization was bound to.
    pub authorization_catalog_digest: String,
    /// Candidate rows in ascending shade order.
    pub rows: Vec<TuningRow>,
}

/// Calibration summary for one policy on one split role.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalibrationRow {
    /// Policy identifier.
    pub policy_id: &'static str,
    /// Number of decisions observed.
    pub decisions: u64,
    /// Decisions in which the policy's bid strictly outbid the opponent.
    pub wins: u64,
    /// Decisions with equal bids (no contract).
    pub ties: u64,
    /// Decisions in which the opponent strictly outbid the policy.
    pub losses: u64,
    /// Mean predicted round-win probability over the decisions.
    pub mean_predicted_win_probability: f64,
    /// Observed round-win rate.
    pub observed_win_rate: f64,
    /// Wilson score interval for the observed win rate at the declared
    /// confidence level, from `sim-experiment` statistics.
    pub wilson_interval: Interval,
    /// Whether the mean predicted probability lies inside the Wilson interval.
    pub predicted_within_interval: bool,
    /// Absolute calibration gap between mean prediction and observed rate.
    pub calibration_gap: f64,
}

/// Evidence that semantic results do not depend on worker count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerDeterminism {
    /// Configured workers of the serial run.
    pub serial_workers: usize,
    /// Configured workers of the bounded run.
    pub bounded_workers: usize,
    /// Workers actually executed in the serial run.
    pub serial_executed_workers: usize,
    /// Workers actually executed in the bounded run.
    pub bounded_executed_workers: usize,
    /// Semantic report digest of the serial run.
    pub serial_semantic_digest: String,
    /// Semantic report digest of the bounded run.
    pub bounded_semantic_digest: String,
    /// Whether both semantic report encodings matched exactly.
    pub semantic_equal: bool,
}

/// Evaluated split: canonical report, calibration and determinism evidence.
#[derive(Debug, Clone)]
pub struct SplitEvaluation {
    /// Evaluated split role.
    pub role: SplitRole,
    /// Validated manifest.
    pub manifest: ExperimentManifest,
    /// Canonical experiment report.
    pub report: ExperimentReport,
    /// Calibration rows per policy, never pooled.
    pub calibration: Vec<CalibrationRow>,
    /// Determinism proof across worker counts.
    pub determinism: WorkerDeterminism,
}

impl SplitEvaluation {
    /// Looks up one calibration row by policy identifier.
    #[must_use]
    pub fn calibration_for(&self, policy_id: &str) -> Option<&CalibrationRow> {
        self.calibration
            .iter()
            .find(|row| row.policy_id == policy_id)
    }
}

/// Evidence that checkpoint restore reproduces an uninterrupted match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayProof {
    /// Matched seed used for the replay proof.
    pub seed: u64,
    /// Round index at which the checkpoint was restored.
    pub restore_round: u16,
    /// Number of matching checkpoints after restore.
    pub matched_checkpoints: usize,
    /// Whether the restored continuation matched the uninterrupted suffix.
    pub equivalent: bool,
    /// Content digest of the restored checkpoint envelope.
    pub restore_checkpoint_digest: String,
}

/// Complete deterministic study result.
#[derive(Debug, Clone)]
pub struct StudyResult {
    /// Sealed split catalog digest.
    pub catalog_digest: String,
    /// Tuning outcome on the tuning split only.
    pub tuning: TuningOutcome,
    /// Qualification split evaluation with the frozen parameters.
    pub qualification: SplitEvaluation,
    /// Held-out confirmation split evaluation with the frozen parameters.
    pub holdout: SplitEvaluation,
    /// Replay checkpoint restore equivalence proof.
    pub replay: ReplayProof,
}

/// Applies the deterministic tuning selection rule to candidate rows.
///
/// The selected row has the greatest aggregate evaluator payoff across the
/// tuning split; equal payoffs keep the smaller shade, independent of row
/// input order. This is the documented [`TUNING_TIE_RULE`].
///
/// # Errors
///
/// Returns [`StudyError::Consistency`] when `rows` is empty.
pub fn select_tuning_row(rows: &[TuningRow]) -> Result<TuningRow, StudyError> {
    let mut best: Option<TuningRow> = None;
    for row in rows {
        let better = match &best {
            Some(current) => {
                (row.totals.payoff, std::cmp::Reverse(row.search.shade))
                    > (
                        current.totals.payoff,
                        std::cmp::Reverse(current.search.shade),
                    )
            }
            None => true,
        };
        if better {
            best = Some(*row);
        }
    }
    best.ok_or_else(|| StudyError::Consistency(String::from("tuning grid produced no candidate")))
}

/// Tunes the search shade on the tuning split only.
///
/// The tuning pair list must be authorized by the sealed catalog, so
/// qualification or holdout seeds fail closed before any match runs. Each
/// candidate shade is scored by the bounded-search policy's aggregate game
/// payoff across both seat perspectives of every tuning seed; [`select_tuning_row`]
/// applies the deterministic tie rule [`TUNING_TIE_RULE`].
///
/// # Errors
///
/// Returns [`StudyError`] when tuning authorization, match evaluation or row
/// selection fails.
pub fn tune(catalog: &SplitCatalog, limits: BudgetLimits) -> Result<TuningOutcome, StudyError> {
    let authorization = catalog.authorize_tuning(catalog.pairs_for(SplitRole::Tuning))?;
    catalog.verify_authorization(&authorization)?;
    let mut rows = Vec::with_capacity(usize::from(MAX_TUNING_SHADE) + 1);
    for shade in 0..=MAX_TUNING_SHADE {
        let search = SearchParameters { shade };
        let mut totals = PerspectiveTotals::ZERO;
        for pair in authorization.pairs() {
            let partial =
                evaluate_policy_pair(pair.control_seed, EvaluatedPolicy::Search, search, limits)?;
            totals.merge(&partial);
        }
        if totals.decisions == 0 {
            return Err(StudyError::Consistency(String::from(
                "tuning candidate observed zero decisions",
            )));
        }
        rows.push(TuningRow { search, totals });
    }
    let selected = select_tuning_row(&rows)?.search;
    Ok(TuningOutcome {
        selected,
        authorization_catalog_digest: authorization.catalog_digest().to_owned(),
        rows,
    })
}

/// Computes decision-level calibration for one split role and one policy.
///
/// The observations are the same seeded matches evaluated by the executor,
/// but aggregated here as explicit win/trial counts so the Wilson interval
/// comes from `sim-experiment`'s pure statistics. Results are kept separate
/// per policy and per split role.
///
/// # Errors
///
/// Returns [`StudyError`] when a match or the interval calculation fails.
pub fn compute_calibration(
    catalog: &SplitCatalog,
    role: SplitRole,
    search: SearchParameters,
    limits: BudgetLimits,
    confidence: f64,
) -> Result<Vec<CalibrationRow>, StudyError> {
    let mut rows = Vec::with_capacity(2);
    for evaluated in [EvaluatedPolicy::Uniform, EvaluatedPolicy::Search] {
        let mut totals = PerspectiveTotals::ZERO;
        for pair in catalog.pairs_for(role) {
            let partial = evaluate_policy_pair(pair.control_seed, evaluated, search, limits)?;
            totals.merge(&partial);
        }
        let decisions = u64::from(totals.decisions);
        let wins = u64::from(totals.wins);
        let interval = wilson_interval(wins, decisions, confidence)?;
        let mean_predicted = totals.mean_predicted_win_probability();
        let observed = totals.win_rate();
        let predicted_within_interval =
            mean_predicted >= interval.lower && mean_predicted <= interval.upper;
        rows.push(CalibrationRow {
            policy_id: evaluated.policy_id(),
            decisions,
            wins,
            ties: u64::from(totals.ties),
            losses: u64::from(totals.losses),
            mean_predicted_win_probability: mean_predicted,
            observed_win_rate: observed,
            wilson_interval: interval,
            predicted_within_interval,
            calibration_gap: (mean_predicted - observed).abs(),
        });
    }
    Ok(rows)
}

struct SplitCore {
    manifest: ExperimentManifest,
    report: ExperimentReport,
    calibration: Vec<CalibrationRow>,
}

fn run_split_once(
    catalog: &SplitCatalog,
    role: SplitRole,
    search: SearchParameters,
    options: &ExecutionOptions,
) -> Result<SplitCore, StudyError> {
    let manifest = build_manifest(catalog, role, search)?;
    if manifest.stopping_rule() != StoppingRule::FixedPopulation {
        return Err(StudyError::Consistency(String::from(
            "policy study expects a fixed population stopping rule",
        )));
    }
    let world = PolicyWorld {
        search,
        limits: BudgetLimits::MATCH,
    };
    let report = sim_experiment::report::run_experiment(&manifest, catalog, &world, options)?;
    for run in report.runs() {
        if !matches!(run.status, RunStatus::Completed) {
            return Err(StudyError::Consistency(format!(
                "split {} arm {} pair ({}, {}) did not complete",
                role.as_str(),
                run.arm.as_str(),
                run.pair.control_seed,
                run.pair.intervention_seed
            )));
        }
    }
    let confidence = manifest.uncertainty().confidence_level;
    let calibration = compute_calibration(catalog, role, search, BudgetLimits::MATCH, confidence)?;
    verify_calibration_matches_report(&report, &calibration)?;
    Ok(SplitCore {
        manifest,
        report,
        calibration,
    })
}

fn sum_usage(runs: &[RunOutcome], arm: ArmRole) -> (u64, u64) {
    let mut actions = 0_u64;
    let mut work_units = 0_u64;
    for run in runs.iter().filter(|run| run.arm == arm) {
        actions += run.usage.actions;
        work_units += run.usage.cpu_millis;
    }
    (actions, work_units)
}

fn expected_work_units_per_decision(policy_id: &str) -> Option<u64> {
    match policy_id {
        UNIFORM_POLICY_ID => Some(1),
        SEARCH_POLICY_ID => Some(u64::from(SEARCH_WORK_UNITS_PER_DECISION)),
        _ => None,
    }
}

fn report_metric<'a>(
    report: &'a ExperimentReport,
    name: &str,
) -> Result<&'a MetricReport, StudyError> {
    report
        .metrics()
        .iter()
        .find(|metric| metric.name == name)
        .ok_or_else(|| StudyError::Consistency(format!("report is missing metric {name}")))
}

fn verify_calibration_matches_report(
    report: &ExperimentReport,
    calibration: &[CalibrationRow],
) -> Result<(), StudyError> {
    let win_rate_metric = report_metric(report, METRIC_WIN_RATE)?;
    let work_units_metric = report_metric(report, METRIC_WORK_UNITS_PER_DECISION)?;
    for (arm, policy_id) in [
        (ArmRole::Control, UNIFORM_POLICY_ID),
        (ArmRole::Intervention, SEARCH_POLICY_ID),
    ] {
        let row = calibration
            .iter()
            .find(|row| row.policy_id == policy_id)
            .ok_or_else(|| {
                StudyError::Consistency(format!("missing calibration row for {policy_id}"))
            })?;
        let (actions, work_units) = sum_usage(report.runs(), arm);
        if row.decisions != actions {
            return Err(StudyError::Consistency(format!(
                "calibration decisions {} disagree with report actions {} for {policy_id}",
                row.decisions, actions
            )));
        }
        if row.wins + row.ties + row.losses != row.decisions {
            return Err(StudyError::Consistency(format!(
                "calibration outcomes do not sum to decisions for {policy_id}"
            )));
        }
        let expected_per_decision = expected_work_units_per_decision(policy_id)
            .ok_or_else(|| StudyError::Consistency(format!("unknown policy {policy_id}")))?;
        let expected_work_units = actions * expected_per_decision;
        if work_units != expected_work_units {
            return Err(StudyError::Consistency(format!(
                "report work units {work_units} disagree with expected {expected_work_units} for {policy_id}"
            )));
        }
        let win_rate_summary = match arm {
            ArmRole::Control => win_rate_metric.control_summary,
            ArmRole::Intervention => win_rate_metric.intervention_summary,
        }
        .ok_or_else(|| {
            StudyError::Consistency(format!("missing win_rate summary for {policy_id}"))
        })?;
        if (win_rate_summary.mean - row.observed_win_rate).abs() > 1e-9 {
            return Err(StudyError::Consistency(format!(
                "calibration win rate {} disagrees with report mean {} for {policy_id}",
                row.observed_win_rate, win_rate_summary.mean
            )));
        }
        let work_summary = match arm {
            ArmRole::Control => work_units_metric.control_summary,
            ArmRole::Intervention => work_units_metric.intervention_summary,
        }
        .ok_or_else(|| {
            StudyError::Consistency(format!("missing work-unit summary for {policy_id}"))
        })?;
        if (work_summary.mean - expected_per_decision as f64).abs() > 1e-9 {
            return Err(StudyError::Consistency(format!(
                "report work units per decision {} disagree with expected {expected_per_decision} for {policy_id}",
                work_summary.mean
            )));
        }
    }
    Ok(())
}

/// Runs one split evaluation and proves determinism across worker counts.
///
/// The serial run and a bounded [`DETERMINISM_WORKERS`]-worker run must
/// produce identical canonical semantic report encodings; otherwise the
/// study fails closed.
///
/// # Errors
///
/// Returns [`StudyError`] if manifest validation, execution, report assembly,
/// calibration or the determinism cross-check fails.
pub fn run_split(
    catalog: &SplitCatalog,
    role: SplitRole,
    search: SearchParameters,
) -> Result<SplitEvaluation, StudyError> {
    let serial_options = ExecutionOptions::serial(RECEIPT_MACHINE);
    let bounded_options = ExecutionOptions::bounded(DETERMINISM_WORKERS, RECEIPT_MACHINE);
    let serial = run_split_once(catalog, role, search, &serial_options)?;
    let bounded = run_split_once(catalog, role, search, &bounded_options)?;
    let semantic_equal = serial.report.semantic_digest() == bounded.report.semantic_digest()
        && serial.report.semantic_json() == bounded.report.semantic_json();
    if !semantic_equal {
        return Err(StudyError::Consistency(format!(
            "split {} semantic report differs across worker counts",
            role.as_str()
        )));
    }
    let serial_executed_workers = serial.report.receipt().executed_workers;
    let bounded_executed_workers = bounded.report.receipt().executed_workers;
    if bounded_executed_workers <= 1 {
        return Err(StudyError::Consistency(format!(
            "bounded run for split {} executed {bounded_executed_workers} workers",
            role.as_str()
        )));
    }
    let serial_semantic_digest = serial.report.semantic_digest().to_owned();
    let bounded_semantic_digest = bounded.report.semantic_digest().to_owned();
    Ok(SplitEvaluation {
        role,
        manifest: serial.manifest,
        report: serial.report,
        calibration: serial.calibration,
        determinism: WorkerDeterminism {
            serial_workers: 1,
            bounded_workers: DETERMINISM_WORKERS,
            serial_executed_workers,
            bounded_executed_workers,
            serial_semantic_digest,
            bounded_semantic_digest,
            semantic_equal,
        },
    })
}

struct TraceDriver {
    uniform: UniformPolicy,
    search: SearchPolicy,
    evaluated_budget: DecisionBudget,
    opponent_budget: DecisionBudget,
}

impl TraceDriver {
    fn new(seed: u64, search: SearchParameters, limits: BudgetLimits) -> Self {
        Self {
            uniform: UniformPolicy::for_match(seed),
            search: SearchPolicy::new(search),
            evaluated_budget: DecisionBudget::new(
                limits.total_work_units,
                limits.per_decision_work_units,
            ),
            opponent_budget: DecisionBudget::new(
                limits.total_work_units,
                limits.per_decision_work_units,
            ),
        }
    }

    fn step(&mut self, state: &mut GameState) -> Result<(), StudyError> {
        let search_observation = state.observation(Seat::Zero);
        let uniform_observation = state.observation(Seat::One);
        self.evaluated_budget.begin_decision();
        self.opponent_budget.begin_decision();
        let search_decision = self
            .search
            .decide(&search_observation, &mut self.evaluated_budget)
            .map_err(|error| MatchFailure::Policy {
                side: crate::eval::MatchSide::Evaluated,
                error,
            })?;
        let uniform_decision = self
            .uniform
            .decide(&uniform_observation, &mut self.opponent_budget)
            .map_err(|error| MatchFailure::Policy {
                side: crate::eval::MatchSide::Opponent,
                error,
            })?;
        state
            .resolve_round([search_decision.action, uniform_decision.action])
            .map_err(MatchFailure::Game)?;
        Ok(())
    }
}

fn full_trace(
    seed: u64,
    search: SearchParameters,
    limits: BudgetLimits,
) -> Result<Vec<Envelope>, StudyError> {
    let mut state = GameState::new(seed).map_err(MatchFailure::Game)?;
    let mut driver = TraceDriver::new(seed, search, limits);
    let mut trace = Vec::new();
    while !state.is_terminal() {
        trace.push(capture_checkpoint(&state)?);
        driver.step(&mut state)?;
    }
    Ok(trace)
}

fn restored_trace(
    seed: u64,
    search: SearchParameters,
    limits: BudgetLimits,
    restore_round: u16,
) -> Result<(Vec<Envelope>, Envelope), StudyError> {
    let mut state = GameState::new(seed).map_err(MatchFailure::Game)?;
    let mut driver = TraceDriver::new(seed, search, limits);
    while state.round() < restore_round {
        driver.step(&mut state)?;
    }
    let checkpoint = capture_checkpoint(&state)?;
    let config: ReplayConfig = replay_config()?;
    let encoded = checkpoint.encode();
    let decoded = Envelope::decode(&encoded).map_err(StudyError::Envelope)?;
    let restored = config.restore(&GameStateConsumer, &decoded).map_err(
        |error: RestoreError<crate::game::StateCodecError>| StudyError::Restore(error.to_string()),
    )?;
    if restored != state {
        return Err(StudyError::Consistency(String::from(
            "restored game state differs from the captured state",
        )));
    }
    let mut continuation_state = restored;
    let mut continuation_driver = TraceDriver::new(seed, search, limits);
    let mut trace = Vec::new();
    while !continuation_state.is_terminal() {
        trace.push(capture_checkpoint(&continuation_state)?);
        continuation_driver.step(&mut continuation_state)?;
    }
    Ok((trace, checkpoint))
}

/// Proves that restoring a replay checkpoint mid-match reproduces the
/// uninterrupted continuation checkpoint sequence.
///
/// The full match trace is captured at every round boundary; a second match
/// is restored from the sealed checkpoint at [`REPLAY_RESTORE_ROUND`] and
/// continued with fresh policy adapters. The restored suffix and the
/// uninterrupted suffix are compared with `sim-replay`'s ordered checkpoint
/// comparator under [`ReplayEquivalence::NativeDeterministic`].
///
/// # Errors
///
/// Returns [`StudyError`] when checkpoint capture, restore, decode or the
/// comparison fails closed.
pub fn replay_proof(
    seed: u64,
    search: SearchParameters,
    limits: BudgetLimits,
) -> Result<ReplayProof, StudyError> {
    let full = full_trace(seed, search, limits)?;
    let restore_round = REPLAY_RESTORE_ROUND;
    let suffix_start = usize::from(restore_round);
    if suffix_start >= full.len() {
        return Err(StudyError::Consistency(String::from(
            "replay restore round outside the match trace",
        )));
    }
    let (restored, checkpoint) = restored_trace(seed, search, limits, restore_round)?;
    let probe = |_left: &Envelope, _right: &Envelope| Vec::<&'static str>::new();
    let comparison = compare_checkpoints(
        &restored,
        &full[suffix_start..],
        ReplayEquivalence::NativeDeterministic,
        &probe,
    );
    if !comparison.is_equivalent() || comparison.matched != restored.len() {
        return Err(StudyError::Consistency(format!(
            "restored continuation diverged from uninterrupted suffix: matched {} of {}",
            comparison.matched,
            restored.len()
        )));
    }
    if comparison.left_len != comparison.right_len {
        return Err(StudyError::Consistency(String::from(
            "replay trace lengths differ",
        )));
    }
    let payload_digest: &Digest = checkpoint.payload_digest();
    Ok(ReplayProof {
        seed,
        restore_round,
        matched_checkpoints: comparison.matched,
        equivalent: comparison.is_equivalent(),
        restore_checkpoint_digest: format!(
            "{}:{}",
            payload_digest.algorithm().id(),
            payload_digest.to_hex()
        ),
    })
}

/// Runs the complete policy study: tune on the tuning split, evaluate the
/// frozen policy separately on qualification and holdout splits, and prove
/// replay checkpoint equivalence.
///
/// # Errors
///
/// Returns [`StudyError`] on any fail-closed split, manifest, execution,
/// statistics, replay or consistency failure.
pub fn run_study() -> Result<StudyResult, StudyError> {
    let catalog = split_catalog()?;
    let tuning = tune(&catalog, BudgetLimits::MATCH)?;
    let search = tuning.selected;
    let qualification = run_split(&catalog, SplitRole::Qualification, search)?;
    let holdout = run_split(&catalog, SplitRole::Holdout, search)?;
    let replay = replay_proof(QUALIFICATION_SEEDS[0], search, BudgetLimits::MATCH)?;
    Ok(StudyResult {
        catalog_digest: catalog.digest().to_owned(),
        tuning,
        qualification,
        holdout,
        replay,
    })
}

fn write_fixed(writer: &mut JsonWriter, value: f64) -> Result<(), JsonError> {
    writer.fixed(value, CANONICAL_DECIMAL_PLACES)
}

fn write_opt_fixed(writer: &mut JsonWriter, value: Option<f64>) -> Result<(), JsonError> {
    match value {
        Some(value) => write_fixed(writer, value),
        None => writer.null(),
    }
}

fn write_opt_interval(
    writer: &mut JsonWriter,
    interval: Option<Interval>,
) -> Result<(), JsonError> {
    match interval {
        Some(interval) => write_interval(writer, interval),
        None => writer.null(),
    }
}

fn write_interval(writer: &mut JsonWriter, interval: Interval) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("lower")?;
    write_fixed(writer, interval.lower)?;
    writer.key("upper")?;
    write_fixed(writer, interval.upper)?;
    writer.end_object()
}

fn write_opt_summary(writer: &mut JsonWriter, summary: Option<Summary>) -> Result<(), JsonError> {
    match summary {
        Some(summary) => {
            writer.begin_object()?;
            writer.key("count")?;
            writer.u64(summary.count as u64)?;
            writer.key("mean")?;
            write_fixed(writer, summary.mean)?;
            writer.key("min")?;
            write_fixed(writer, summary.min)?;
            writer.key("max")?;
            write_fixed(writer, summary.max)?;
            writer.key("p25")?;
            write_fixed(writer, summary.p25)?;
            writer.key("median")?;
            write_fixed(writer, summary.median)?;
            writer.key("p75")?;
            write_fixed(writer, summary.p75)?;
            writer.key("sample_stddev")?;
            match summary.sample_stddev {
                Some(value) => write_fixed(writer, value)?,
                None => writer.null()?,
            }
            writer.end_object()
        }
        None => writer.null(),
    }
}

fn write_metric(writer: &mut JsonWriter, metric: &MetricReport) -> Result<(), JsonError> {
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
    writer.key("valid_pair_fraction")?;
    write_fixed(writer, metric.valid_pair_fraction)?;
    writer.key("control_summary")?;
    write_opt_summary(writer, metric.control_summary)?;
    writer.key("intervention_summary")?;
    write_opt_summary(writer, metric.intervention_summary)?;
    writer.key("mean_difference")?;
    write_opt_fixed(writer, metric.mean_difference)?;
    writer.key("oriented_difference")?;
    write_opt_fixed(writer, metric.oriented_difference)?;
    writer.key("bootstrap_interval")?;
    write_opt_interval(writer, metric.bootstrap_interval)?;
    writer.key("oriented_interval")?;
    write_opt_interval(writer, metric.oriented_interval)?;
    writer.key("bootstrap_seed")?;
    writer.u64(metric.bootstrap_seed)?;
    writer.key("bootstrap_resamples")?;
    writer.u64(u64::from(metric.bootstrap_resamples))?;
    writer.key("confidence_level")?;
    write_fixed(writer, metric.confidence_level)?;
    writer.key("sign_test")?;
    writer.begin_object()?;
    writer.key("positive")?;
    writer.u64(metric.sign_test.positive)?;
    writer.key("negative")?;
    writer.u64(metric.sign_test.negative)?;
    writer.key("ties")?;
    writer.u64(metric.sign_test.ties)?;
    writer.key("tested")?;
    writer.u64(metric.sign_test.tested)?;
    writer.key("p_value")?;
    write_opt_fixed(writer, metric.sign_test.p_value)?;
    writer.end_object()?;
    writer.key("positive_sign_rate")?;
    write_opt_fixed(writer, metric.positive_sign_rate)?;
    writer.key("wilson_interval")?;
    write_opt_interval(writer, metric.wilson_interval)?;
    writer.key("raw_p_value")?;
    write_opt_fixed(writer, metric.raw_p_value)?;
    writer.key("adjusted_p_value")?;
    write_opt_fixed(writer, metric.adjusted_p_value)?;
    writer.key("decision")?;
    writer.begin_object()?;
    writer.key("status")?;
    writer.string(metric.decision.status.as_str())?;
    writer.key("checks")?;
    writer.begin_object()?;
    writer.key("sufficient_valid_pairs")?;
    writer.bool(metric.decision.checks.sufficient_valid_pairs)?;
    writer.key("adjusted_significant")?;
    writer.bool(metric.decision.checks.adjusted_significant)?;
    writer.key("practical_effect_met")?;
    writer.bool(metric.decision.checks.practical_effect_met)?;
    writer.key("practical_harm_met")?;
    writer.bool(metric.decision.checks.practical_harm_met)?;
    writer.key("bootstrap_excludes_zero_beneficial")?;
    writer.bool(metric.decision.checks.bootstrap_excludes_zero_beneficial)?;
    writer.key("bootstrap_excludes_zero_harmful")?;
    writer.bool(metric.decision.checks.bootstrap_excludes_zero_harmful)?;
    writer.end_object()?;
    writer.end_object()?;
    writer.end_object()
}

fn write_calibration_row(writer: &mut JsonWriter, row: &CalibrationRow) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("policy_id")?;
    writer.string(row.policy_id)?;
    writer.key("decisions")?;
    writer.u64(row.decisions)?;
    writer.key("wins")?;
    writer.u64(row.wins)?;
    writer.key("ties")?;
    writer.u64(row.ties)?;
    writer.key("losses")?;
    writer.u64(row.losses)?;
    writer.key("mean_predicted_win_probability")?;
    write_fixed(writer, row.mean_predicted_win_probability)?;
    writer.key("observed_win_rate")?;
    write_fixed(writer, row.observed_win_rate)?;
    writer.key("wilson_interval")?;
    write_interval(writer, row.wilson_interval)?;
    writer.key("predicted_within_interval")?;
    writer.bool(row.predicted_within_interval)?;
    writer.key("calibration_gap")?;
    write_fixed(writer, row.calibration_gap)?;
    writer.end_object()
}

fn write_split(writer: &mut JsonWriter, evaluation: &SplitEvaluation) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("split_role")?;
    writer.string(evaluation.role.as_str())?;
    writer.key("manifest_semantic_digest")?;
    writer.string(evaluation.manifest.semantic_digest())?;
    writer.key("report_semantic_digest")?;
    writer.string(evaluation.report.semantic_digest())?;
    writer.key("metrics")?;
    writer.begin_array()?;
    for metric in evaluation.report.metrics() {
        write_metric(writer, metric)?;
    }
    writer.end_array()?;
    writer.key("calibration")?;
    writer.begin_array()?;
    for row in &evaluation.calibration {
        write_calibration_row(writer, row)?;
    }
    writer.end_array()?;
    writer.key("determinism")?;
    writer.begin_object()?;
    let determinism = &evaluation.determinism;
    writer.key("serial_workers")?;
    writer.u64(determinism.serial_workers as u64)?;
    writer.key("bounded_workers")?;
    writer.u64(determinism.bounded_workers as u64)?;
    writer.key("serial_executed_workers")?;
    writer.u64(determinism.serial_executed_workers as u64)?;
    writer.key("bounded_executed_workers")?;
    writer.u64(determinism.bounded_executed_workers as u64)?;
    writer.key("serial_semantic_digest")?;
    writer.string(&determinism.serial_semantic_digest)?;
    writer.key("bounded_semantic_digest")?;
    writer.string(&determinism.bounded_semantic_digest)?;
    writer.key("semantic_equal")?;
    writer.bool(determinism.semantic_equal)?;
    writer.end_object()?;
    writer.end_object()
}

/// Encodes a study result as canonical deterministic JSON.
///
/// No wall-clock, machine, worker identifier or unordered map enters the
/// encoding: only semantic digests, fixed-precision measurements, integer
/// counts and deterministic decisions.
///
/// # Errors
///
/// Returns [`JsonError`] if canonical number formatting or structure fails.
pub fn study_json(study: &StudyResult) -> Result<String, JsonError> {
    let mut writer = JsonWriter::new();
    writer.begin_object()?;
    writer.key("schema")?;
    writer.string(STUDY_SCHEMA)?;
    writer.key("schema_version")?;
    writer.u64(u64::from(STUDY_SCHEMA_VERSION))?;
    writer.key("split_catalog_digest")?;
    writer.string(&study.catalog_digest)?;
    writer.key("tuning")?;
    writer.begin_object()?;
    writer.key("authorization_catalog_digest")?;
    writer.string(&study.tuning.authorization_catalog_digest)?;
    writer.key("selection_rule")?;
    writer.string(TUNING_TIE_RULE)?;
    writer.key("selected_shade")?;
    writer.u64(u64::from(study.tuning.selected.shade))?;
    writer.key("candidates")?;
    writer.begin_array()?;
    for row in &study.tuning.rows {
        writer.begin_object()?;
        writer.key("shade")?;
        writer.u64(u64::from(row.search.shade))?;
        writer.key("decisions")?;
        writer.u64(u64::from(row.totals.decisions))?;
        writer.key("wins")?;
        writer.u64(u64::from(row.totals.wins))?;
        writer.key("ties")?;
        writer.u64(u64::from(row.totals.ties))?;
        writer.key("losses")?;
        writer.u64(u64::from(row.totals.losses))?;
        writer.key("win_rate")?;
        write_fixed(&mut writer, row.totals.win_rate())?;
        writer.key("work_units_spent")?;
        writer.u64(u64::from(row.totals.work_units_spent))?;
        writer.key("mean_predicted_win_probability")?;
        write_fixed(&mut writer, row.totals.mean_predicted_win_probability())?;
        writer.key("calibration_gap")?;
        write_fixed(&mut writer, row.totals.calibration_gap())?;
        writer.key("payoff_per_decision")?;
        write_fixed(&mut writer, row.totals.payoff_per_decision())?;
        writer.end_object()?;
    }
    writer.end_array()?;
    writer.end_object()?;
    writer.key("qualification")?;
    write_split(&mut writer, &study.qualification)?;
    writer.key("holdout")?;
    write_split(&mut writer, &study.holdout)?;
    writer.key("replay")?;
    writer.begin_object()?;
    writer.key("seed")?;
    writer.u64(study.replay.seed)?;
    writer.key("restore_round")?;
    writer.u64(u64::from(study.replay.restore_round))?;
    writer.key("matched_checkpoints")?;
    writer.u64(study.replay.matched_checkpoints as u64)?;
    writer.key("equivalent")?;
    writer.bool(study.replay.equivalent)?;
    writer.key("restore_checkpoint_digest")?;
    writer.string(&study.replay.restore_checkpoint_digest)?;
    writer.end_object()?;
    writer.end_object()?;
    writer.finish()
}
