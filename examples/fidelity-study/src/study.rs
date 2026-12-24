//! Synthetic agent-economy fidelity transfer study.
//!
//! The study drives one independently authored synthetic economy through every
//! landed simlib layer: sealed tuning/qualification/holdout splits and
//! deterministic experiment execution with `sim-experiment`, paired
//! reference-versus-candidate fidelity evaluation, promotion, certification,
//! invalidation and audit sampling with `sim-fidelity`, checkpointed replay
//! continuity and first divergence with `sim-replay`, and explicit evidence
//! qualification and refusal with `sim-evidence`.
//!
//! Two scenario classes (scarce hardware and abundant execution) are kept
//! separate in every row. Six models are declared per class: the exact L2
//! reference and five approximations (an L1 cohort aggregate, three biased
//! cohort variants and a constant L0 static estimate). Practical effect
//! thresholds, utility weights, promotion thresholds, holdout gates and audit
//! parameters are committed in a canonical predeclaration body before the
//! holdout split is opened; the predeclaration digest is part of the study
//! document.
//!
//! Nothing here is game data, donor material or an external parity claim.
//! Every identity, seed, digest and score is deterministic and synthetic.

use std::collections::{BTreeMap, BTreeSet};

use sim_evidence::model::{
    Claim, ClaimId, CoverageRecord, Digest as EvidenceDigest, EvidenceBundle, EvidenceRecord,
    FixtureIdentity, RuleId, SCHEMA_VERSION as EVIDENCE_SCHEMA_VERSION, SourceClass,
    ValidationStatus,
};
use sim_evidence::qualify::{QualificationPolicy, QualificationReport};
use sim_evidence::report::{GradeFilter, render_coverage_report};
use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, JsonWriter, fnv1a64_digest};
use sim_experiment::executor::{
    ExecutionOptions, RunOutcome, RunStatus, World, WorldOutcome, WorldTask,
};
use sim_experiment::manifest::{
    Arm, ArmBudgets, ArmRole, DecisionThreshold, Digest, EngineIdentity, EnvironmentSpec,
    EstimatorVersion, ExperimentManifest, Fidelity, MANIFEST_SCHEMA, MANIFEST_SCHEMA_VERSION,
    ManifestSpec, MetricDirection, MetricRange, MetricSpec, ProvenanceSpec, ResourceBudget,
    ResourceUsage, RngNamespace, RulesetIdentity, SeedPair, SplitDeclaration, SplitRole,
    StoppingRule, UncertaintyMethod,
};
use sim_experiment::report::run_experiment;
use sim_experiment::split::SplitCatalog;
use sim_experiment::stats::{Interval, MultipleComparison, wilson_interval};
use sim_fidelity::{
    ArmObservation, AuditFinding, AuditVerdict, CertificateKey, CertificateRegistry,
    EvaluationTarget, FidelityError, Horizon, InterventionClass, MetricIdentity, PairedRecord,
    Profile, PromotionPolicy, ReferenceFallbackReason, RejectionReason, ScenarioPopulation,
    ScreenedOutCandidate, SplitBinding, SplitIdentity, Thresholds, UtilityWeights, evaluate,
    finalize_audit, sample_audit,
};

use crate::StudyError;
use crate::checkpoint::{
    ContinuitySummary, DivergenceSummary, first_divergence_demo, verify_continuity,
};
use crate::measure::RECEIPT_MACHINE;
use crate::model::{AGENT_COUNT, Effects, HORIZON_TICKS, MetricKind, ModelKind, ScenarioClass};

/// Schema identifier of the canonical study JSON document.
pub const STUDY_SCHEMA: &str = "fidelity-study.synthetic.study/1";

/// Schema identifier of the canonical predeclaration JSON body.
pub const PREDECLARATION_SCHEMA: &str = "fidelity-study.synthetic.predeclaration/1";

/// Synthetic engine identity recorded in manifests and certificates.
pub const ENGINE_NAME: &str = "synthetic-economy";

/// Synthetic engine version.
pub const ENGINE_VERSION: &str = "1.0.0";

/// Synthetic ruleset identity recorded in manifests and certificates.
pub const RULESET_NAME: &str = "synthetic-economy-rules";

/// Synthetic ruleset version.
pub const RULESET_VERSION: &str = "2026-synthetic-01";

/// Control arm identifier.
pub const CONTROL_ARM_ID: &str = "control-stipend";

/// Intervention arm identifier and intervention class token.
pub const INTERVENTION_ARM_ID: &str = "stipend-treatment";

/// Synthetic split catalog version.
pub const SPLIT_VERSION: u32 = 1;

/// Outcome metric name: total trades per arm.
pub const OUTCOME_TRADES: &str = "trades";

/// Outcome metric name: truncated mean price per arm.
pub const OUTCOME_MEAN_PRICE: &str = "mean_price";

/// Outcome metric name: minimum reserve per arm.
pub const OUTCOME_MIN_RESERVE: &str = "min_reserve";

/// Number of tuning seed pairs per scenario class.
pub const TUNING_SEED_COUNT: usize = 16;

/// Number of qualification seed pairs per scenario class.
pub const QUALIFICATION_SEED_COUNT: usize = 12;

/// Number of independently held-out seed pairs per scenario class.
pub const HOLDOUT_SEED_COUNT: usize = 16;

/// Number of independent audit seeds per scenario class.
pub const AUDIT_SEED_COUNT: usize = 8;

/// Requested share of screened-out candidate metrics sampled for audit.
pub const AUDIT_RATE: f64 = 0.25;

/// Seed of the deterministic audit sampling draw.
pub const AUDIT_SEED: u64 = 9_001;

/// Confidence level of the audit false-negative interval.
pub const AUDIT_CONFIDENCE: f64 = 0.95;

/// Confidence level of the reported decision error-rate intervals.
pub const ERROR_RATE_CONFIDENCE: f64 = 0.95;

/// Minimum held-out decision agreement percent outside indeterminate rows.
pub const MIN_HOLDOUT_AGREEMENT_PERCENT: u64 = 90;

/// Minimum held-out decision agreement rate outside indeterminate rows.
pub const MIN_HOLDOUT_AGREEMENT: f64 = 0.90;

/// Minimum declared useful-decision rate ratio versus reference-only.
pub const MIN_USEFUL_DECISION_RATE_RATIO: f64 = 2.0;

/// Rule identifier declared by the synthetic replay evidence claim.
pub const REPLAY_RULE: &str = "fidelity-study.replay-continuity";

/// Claim identifier of the qualified synthetic replay claim.
pub const REPLAY_CLAIM_ID: &str = "fidelity-study-replay-continuity";

/// Claim identifier of the deliberately refused evidence claim.
pub const REFUSED_CLAIM_ID: &str = "fidelity-study-refused-evidence";

/// Metric name used to demonstrate unknown-metric reference fallback.
pub const UNKNOWN_METRIC_NAME: &str = "economy-unknown-metric";

const SCARCE_TUNING_START: u64 = 11;
const SCARCE_QUALIFICATION_START: u64 = 101;
const SCARCE_HOLDOUT_START: u64 = 1_001;
const SCARCE_AUDIT_START: u64 = 501;
const ABUNDANT_TUNING_START: u64 = 1_111;
const ABUNDANT_QUALIFICATION_START: u64 = 201;
const ABUNDANT_HOLDOUT_START: u64 = 2_001;
const ABUNDANT_AUDIT_START: u64 = 601;

/// Digest of one sealed split catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogDigest {
    /// Scenario class name.
    pub class: &'static str,
    /// Canonical catalog digest.
    pub digest: String,
}

/// Summary of one deterministic experiment report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitSummary {
    /// Scenario class name.
    pub class: &'static str,
    /// Model name.
    pub model: &'static str,
    /// Split role executed.
    pub role: SplitRole,
    /// Declared seed pairs in the split.
    pub pairs: usize,
    /// Canonical arm runs in the report.
    pub runs: usize,
    /// Whether every reported arm value equals the exact direct model run.
    pub runs_verified_exact: bool,
    /// Semantic manifest digest.
    pub manifest_semantic_digest: String,
    /// Full manifest digest including receipt metadata.
    pub manifest_full_digest: String,
    /// Semantic report digest.
    pub report_semantic_digest: String,
    /// Full report digest including receipt metadata.
    pub report_full_digest: String,
}

/// One development screening row evaluated on the tuning split.
#[derive(Debug, Clone, PartialEq)]
pub struct ScreeningRow {
    /// Scenario class name.
    pub class: &'static str,
    /// Candidate model name.
    pub model: &'static str,
    /// Metric name.
    pub metric: &'static str,
    /// Whether the development screening profile promoted the metric.
    pub promoted: bool,
    /// Deterministic rejection reason text.
    pub rejection_reasons: Vec<String>,
}

/// One qualification row with declared cost, promotion and certificate status.
#[derive(Debug, Clone, PartialEq)]
pub struct QualificationRow {
    /// Scenario class name.
    pub class: &'static str,
    /// Candidate model name.
    pub model: &'static str,
    /// Metric name.
    pub metric: &'static str,
    /// Metric fidelity class label.
    pub metric_class: &'static str,
    /// Whether the production policy promoted the candidate metric.
    pub promoted: bool,
    /// Deterministic rejection reason text.
    pub rejection_reasons: Vec<String>,
    /// Declared seed pairs.
    pub declared_pairs: usize,
    /// Usable pairs.
    pub usable_pairs: usize,
    /// Mean reference effect.
    pub mean_reference: f64,
    /// Mean candidate effect.
    pub mean_candidate: f64,
    /// Effect size error.
    pub effect_size_error: f64,
    /// Sign agreement rate.
    pub sign_agreement: f64,
    /// Reference-accepting pairs where the candidate accepted.
    pub true_accept: usize,
    /// Reference-rejecting pairs where the candidate rejected.
    pub true_reject: usize,
    /// Candidate accepted while the reference rejected.
    pub false_accept: usize,
    /// Candidate rejected while the reference accepted.
    pub false_reject: usize,
    /// Usable pairs where the reference accepted.
    pub reference_accepts: usize,
    /// Usable pairs where the reference rejected.
    pub reference_rejects: usize,
    /// Qualification false acceptance rate over reference rejects, if any.
    pub false_acceptance_rate: Option<f64>,
    /// Wilson interval of the qualification false acceptance rate.
    pub false_acceptance_interval: Option<Interval>,
    /// Qualification false rejection rate over reference accepts, if any.
    pub false_rejection_rate: Option<f64>,
    /// Wilson interval of the qualification false rejection rate.
    pub false_rejection_interval: Option<Interval>,
    /// Candidate interval coverage of the reference value, if declared.
    pub interval_coverage: Option<f64>,
    /// Decision utility ratio.
    pub utility_ratio: f64,
    /// Declared CPU cost ratio candidate over reference, if defined.
    pub declared_cpu_ratio: Option<f64>,
    /// Declared action cost ratio candidate over reference, if defined.
    pub declared_action_ratio: Option<f64>,
    /// Declared reference decisions per CPU-hour.
    pub reference_declared_decisions_per_cpu_hour: f64,
    /// Declared candidate decisions per CPU-hour.
    pub candidate_declared_decisions_per_cpu_hour: f64,
    /// Useful candidate decisions (agreement with reference) per CPU-hour.
    pub candidate_useful_decisions_per_cpu_hour: f64,
    /// Useful candidate rate over reference-only useful rate.
    pub useful_decision_rate_ratio: f64,
    /// Whether the declared useful-decision rate gate passed for this row.
    pub useful_decision_gate_passed: bool,
    /// Certificate digest when promoted.
    pub certificate_digest: Option<String>,
    /// Whether the issued certificate verified against the key and thresholds.
    pub certificate_verified: bool,
    /// Whether registry selection returned the certificate as certified.
    pub registry_certified: bool,
    /// Whether raised thresholds produced a stale-certificate fallback.
    pub stale_thresholds_fallback: bool,
    /// Whether the certificate evidence bundle qualified.
    pub evidence_qualified: Option<bool>,
    /// Digest of the rendered certificate evidence coverage report.
    pub evidence_report_digest: Option<String>,
    /// Certificate evidence source class label.
    pub evidence_source_class: Option<&'static str>,
}

/// Per-class certificate registry fallback checks.
#[derive(Debug, Clone, PartialEq)]
pub struct RegistryChecks {
    /// Scenario class name.
    pub class: &'static str,
    /// Promoted certificate rows in the class.
    pub promoted_rows: usize,
    /// Certificate verifications that passed.
    pub verified_rows: usize,
    /// Registry selections that returned a certified certificate.
    pub registry_certified_rows: usize,
    /// Raised thresholds fell back with a stale-certificate reason.
    pub stale_thresholds_fallback: bool,
    /// Changed ruleset identity fell back with a stale-certificate reason.
    pub changed_ruleset_fallback: bool,
    /// Unknown metric fell back with an uncertified-metric reason.
    pub unknown_metric_fallback: bool,
    /// Rejected candidate metric fell back to the reference path.
    pub rejected_candidate_fallback: bool,
    /// Fallback reason kind for the rejected candidate metric.
    pub rejected_candidate_reason: String,
}

/// Summary of the deterministic false-negative audit.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditSummary {
    /// Number of screened-out candidate metrics in the audit population.
    pub population: usize,
    /// Requested audit rate.
    pub rate: f64,
    /// Deterministic sampling seed.
    pub seed: u64,
    /// Confidence level of the false-negative interval.
    pub confidence: f64,
    /// Selected candidate identifiers in canonical order.
    pub selected_ids: Vec<String>,
    /// Audited candidates the screen wrongly rejected.
    pub false_negatives: usize,
    /// Audited candidates whose rejection was confirmed.
    pub confirmed_rejections: usize,
    /// Measured false-negative rate over audited candidates.
    pub false_negative_rate: f64,
    /// Lower bound of the Wilson interval for the false-negative rate.
    pub interval_lower: f64,
    /// Upper bound of the Wilson interval for the false-negative rate.
    pub interval_upper: f64,
    /// Screened-out candidates left unaudited.
    pub unaudited: usize,
    /// Whether the audit found no false negatives.
    pub is_clean: bool,
    /// Digest of the canonical audit record.
    pub record_digest: String,
}

/// Predeclared practical effect threshold and decision rule for one metric.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricDeclaration {
    /// Scenario class name.
    pub class: &'static str,
    /// Metric name.
    pub metric: &'static str,
    /// Metric fidelity class label.
    pub fidelity_class: &'static str,
    /// Improvement direction label.
    pub direction: &'static str,
    /// Predeclared practical effect threshold.
    pub threshold: i64,
    /// Near-zero indeterminate band half-width.
    pub band: i64,
    /// Candidate interval half-width in effect units.
    pub interval_half_width: f64,
}

/// Predeclaration committed before the holdout split is opened.
#[derive(Debug, Clone, PartialEq)]
pub struct PredeclarationSummary {
    /// Predeclaration schema identifier.
    pub schema: &'static str,
    /// Digest over the canonical predeclaration body (excluding this field).
    pub digest: String,
    /// Sealed catalog digests.
    pub catalogs: Vec<CatalogDigest>,
    /// Per-class metric thresholds and decision rules.
    pub metrics: Vec<MetricDeclaration>,
    /// Predeclared promotion thresholds.
    pub thresholds: Thresholds,
    /// Predeclared decision utility weights.
    pub weights: UtilityWeights,
    /// Minimum held-out decision agreement outside indeterminate rows.
    pub min_holdout_agreement: f64,
    /// Minimum useful-decision rate ratio versus reference-only.
    pub min_useful_decision_rate_ratio: f64,
    /// Requested audit rate of the screened-out population.
    pub audit_rate: f64,
    /// Deterministic audit sampling seed.
    pub audit_seed: u64,
    /// Confidence level of the audit false-negative interval.
    pub audit_confidence: f64,
    /// Confidence level of the reported decision error-rate intervals.
    pub error_rate_confidence: f64,
}

/// One holdout confirmation row outside the indeterminate region.
#[derive(Debug, Clone, PartialEq)]
pub struct HoldoutRow {
    /// Scenario class name.
    pub class: &'static str,
    /// Candidate model name.
    pub model: &'static str,
    /// Metric name.
    pub metric: &'static str,
    /// Metric fidelity class label.
    pub metric_class: &'static str,
    /// Whether the candidate metric holds a production certificate.
    pub certified: bool,
    /// Pairs where both classifications are outside the indeterminate region.
    pub deterministic_pairs: usize,
    /// Pairs excluded because at least one side was indeterminate.
    pub indeterminate_pairs: usize,
    /// Deterministic pairs whose classification agreed.
    pub agree: usize,
    /// Deterministic pairs where the candidate accepted and reference rejected.
    pub false_accept: usize,
    /// Deterministic pairs where the candidate rejected and reference accepted.
    pub false_reject: usize,
    /// Deterministic reference accepts.
    pub reference_accepts: usize,
    /// Deterministic reference rejects.
    pub reference_rejects: usize,
    /// Holdout false acceptance rate over deterministic reference rejects.
    pub false_acceptance_rate: Option<f64>,
    /// Wilson interval of the holdout false acceptance rate.
    pub false_acceptance_interval: Option<Interval>,
    /// Holdout false rejection rate over deterministic reference accepts.
    pub false_rejection_rate: Option<f64>,
    /// Wilson interval of the holdout false rejection rate.
    pub false_rejection_interval: Option<Interval>,
    /// Agreement rate over deterministic pairs, if any.
    pub agreement_rate: Option<f64>,
    /// Whether a certified row passed its holdout gate.
    pub gate_passed: bool,
    /// Whether a certified critical invariant had any false acceptance.
    pub critical_invariant_false_accept: bool,
}

/// Summary of evidence qualification and refusal.
#[derive(Debug, Clone, PartialEq)]
pub struct EvidenceSummary {
    /// Promoted certificates with evidence bundles.
    pub certificates_total: usize,
    /// Promoted certificates whose evidence report qualified.
    pub certificates_qualified: usize,
    /// Whether every certificate evidence claim is synthetic-class.
    pub certificates_all_synthetic: bool,
    /// Whether the synthetic replay claim qualified.
    pub claim_qualified: bool,
    /// Qualified grade label of the replay claim.
    pub claim_grade: String,
    /// Digest of the rendered replay claim coverage report.
    pub claim_report_digest: String,
    /// Whether the deliberately stronger refused claim qualified.
    pub refused_claim_qualified: bool,
    /// Refusal reason text of the deliberately stronger claim.
    pub refused_claim_reason: String,
    /// Digest of the rendered refused claim coverage report.
    pub refused_report_digest: String,
}

/// Fail-closed gate evaluation and headline measurements.
#[derive(Debug, Clone, PartialEq)]
pub struct GateSummary {
    /// Every experiment report arm value matched the exact direct model run.
    pub split_reports_verified: bool,
    /// Accepted candidates had no false acceptance at reference qualification.
    pub reference_confirmation_passed: bool,
    /// Certified critical invariants had zero false acceptances.
    pub critical_invariants_passed: bool,
    /// Every certified candidate metric passed the holdout agreement gate.
    pub holdout_agreement_passed: bool,
    /// Every certified candidate metric met the useful-decision rate ratio.
    pub useful_decision_rate_passed: bool,
    /// Audit selected at least the 20% floor of the screened-out population.
    pub audit_rate_passed: bool,
    /// Checkpoint continuity matched every checkpoint and post-restore tail.
    pub continuity_passed: bool,
    /// Certificate and replay evidence qualification passed.
    pub evidence_passed: bool,
    /// Promoted certificates issued across both classes.
    pub promotion_certificates: usize,
    /// Rejected candidate metrics across both classes.
    pub rejected_candidate_metrics: usize,
    /// Arm runs verified exactly against direct model execution.
    pub verified_split_runs: usize,
    /// Reference-confirmed accepts across promoted candidate metrics.
    pub reference_confirmed_accepts: usize,
    /// Unconfirmed accepts across promoted candidate metrics.
    pub reference_unconfirmed_accepts: usize,
    /// False acceptances on certified critical invariants.
    pub critical_invariant_false_accepts: usize,
    /// Minimum held-out agreement rate among certified rows.
    pub holdout_min_agreement_rate: f64,
    /// Required held-out agreement rate.
    pub holdout_min_agreement_required: f64,
    /// Minimum useful-decision rate ratio among certified rows.
    pub useful_decision_rate_ratio_min: f64,
    /// Required useful-decision rate ratio.
    pub useful_decision_rate_ratio_required: f64,
    /// Audited candidate count.
    pub audit_selected: usize,
    /// Screened-out candidate population size.
    pub audit_population: usize,
    /// Audited false negatives.
    pub audit_false_negatives: usize,
    /// Matched continuity checkpoints.
    pub continuity_checkpoints_matched: usize,
    /// Total continuity checkpoints.
    pub continuity_checkpoints_total: usize,
    /// Whether every gate passed.
    pub all_passed: bool,
}

/// Complete deterministic synthetic fidelity transfer study.
#[derive(Debug, Clone, PartialEq)]
pub struct StudyResult {
    /// Sealed split catalog digests.
    pub catalogs: Vec<CatalogDigest>,
    /// Experiment report summaries for all class/model/role combinations.
    pub splits: Vec<SplitSummary>,
    /// Predeclaration committed before holdout evaluation.
    pub predeclaration: PredeclarationSummary,
    /// Development screening rows on the tuning split.
    pub screening: Vec<ScreeningRow>,
    /// Qualification rows on the qualification split.
    pub qualification: Vec<QualificationRow>,
    /// Certificate registry fallback checks per class.
    pub registry_checks: Vec<RegistryChecks>,
    /// False-negative audit summary.
    pub audit: AuditSummary,
    /// Holdout confirmation rows.
    pub holdout: Vec<HoldoutRow>,
    /// Evidence qualification summary.
    pub evidence: EvidenceSummary,
    /// Shared checkpoint continuity summary.
    pub continuity: ContinuitySummary,
    /// First-divergence demonstration.
    pub divergence: DivergenceSummary,
    /// Gate summary and measurements.
    pub gates: GateSummary,
    /// Digest over the canonical study body (excluding this field).
    pub digest: String,
}

/// Returns the tuning seed values for `class`.
#[must_use]
pub fn tuning_seeds(class: ScenarioClass) -> Vec<u64> {
    let start = match class {
        ScenarioClass::Scarce => SCARCE_TUNING_START,
        ScenarioClass::Abundant => ABUNDANT_TUNING_START,
    };
    seed_range(start, TUNING_SEED_COUNT)
}

/// Returns the qualification seed values for `class`.
#[must_use]
pub fn qualification_seeds(class: ScenarioClass) -> Vec<u64> {
    let start = match class {
        ScenarioClass::Scarce => SCARCE_QUALIFICATION_START,
        ScenarioClass::Abundant => ABUNDANT_QUALIFICATION_START,
    };
    seed_range(start, QUALIFICATION_SEED_COUNT)
}

/// Returns the independently held-out seed values for `class`.
#[must_use]
pub fn holdout_seeds(class: ScenarioClass) -> Vec<u64> {
    let start = match class {
        ScenarioClass::Scarce => SCARCE_HOLDOUT_START,
        ScenarioClass::Abundant => ABUNDANT_HOLDOUT_START,
    };
    seed_range(start, HOLDOUT_SEED_COUNT)
}

/// Returns the independent audit seed values for `class`.
#[must_use]
pub fn audit_seeds(class: ScenarioClass) -> Vec<u64> {
    let start = match class {
        ScenarioClass::Scarce => SCARCE_AUDIT_START,
        ScenarioClass::Abundant => ABUNDANT_AUDIT_START,
    };
    seed_range(start, AUDIT_SEED_COUNT)
}

fn seed_range(start: u64, count: usize) -> Vec<u64> {
    (0..count as u64).map(|offset| start + offset).collect()
}

/// Builds the sealed split catalog for `class`.
///
/// # Errors
///
/// Returns [`StudyError::Split`] when the sealed split declaration is invalid.
pub fn split_catalog(class: ScenarioClass) -> Result<SplitCatalog, StudyError> {
    let name = match class {
        ScenarioClass::Scarce => "synthetic-economy-scarce-split",
        ScenarioClass::Abundant => "synthetic-economy-abundant-split",
    };
    Ok(SplitCatalog::new(
        name,
        SPLIT_VERSION,
        tuning_seeds(class)
            .into_iter()
            .map(SeedPair::matched)
            .collect(),
        qualification_seeds(class)
            .into_iter()
            .map(SeedPair::matched)
            .collect(),
        holdout_seeds(class)
            .into_iter()
            .map(SeedPair::matched)
            .collect(),
    )?)
}

/// Builds the utility weights predeclared for candidate decisions.
#[must_use]
pub fn weights() -> UtilityWeights {
    UtilityWeights {
        true_accept: 1.0,
        true_reject: 1.0,
        false_accept: -5.0,
        false_reject: -1.0,
    }
}

/// Builds the predeclared promotion thresholds.
#[must_use]
pub fn thresholds() -> Thresholds {
    Thresholds {
        max_effect_size_error: 0.30,
        min_sign_agreement: 0.8,
        max_false_acceptance_rate: 0.1,
        max_false_rejection_rate: 0.2,
        min_interval_coverage: 0.8,
        min_decision_utility_ratio: 0.8,
        max_cpu_cost_ratio: 0.5,
        max_action_cost_ratio: 0.5,
        max_missing_fraction: 0.0,
        utility: weights(),
    }
}

/// Returns the synthetic engine identity used by manifests and keys.
#[must_use]
pub fn engine_identity() -> EngineIdentity {
    EngineIdentity {
        name: String::from(ENGINE_NAME),
        version: String::from(ENGINE_VERSION),
    }
}

/// Returns the synthetic ruleset identity used by manifests and keys.
#[must_use]
pub fn ruleset_identity() -> RulesetIdentity {
    RulesetIdentity {
        name: String::from(RULESET_NAME),
        version: String::from(RULESET_VERSION),
    }
}

fn screening_profile(model: ModelKind) -> Result<Profile, FidelityError> {
    Profile::development_screening(&format!("economy-{}-screening", model.name()))
}

fn production_profile(model: ModelKind) -> Result<Profile, FidelityError> {
    Profile::production_adaptive(&format!("economy-{}", model.name()))
}

fn metric_direction(metric: MetricKind) -> MetricDirection {
    if metric.higher_is_better() {
        MetricDirection::HigherIsBetter
    } else {
        MetricDirection::LowerIsBetter
    }
}

fn metric_direction_label(metric: MetricKind) -> &'static str {
    if metric.higher_is_better() {
        "higher-is-better"
    } else {
        "lower-is-better"
    }
}

fn metric_identity(metric: MetricKind) -> Result<MetricIdentity, FidelityError> {
    MetricIdentity::new(
        metric.name(),
        metric.fidelity_class(),
        metric_direction(metric),
    )
}

fn horizon() -> Result<Horizon, FidelityError> {
    Horizon::new(HORIZON_TICKS as u64)
}

fn population(class: ScenarioClass) -> Result<ScenarioPopulation, FidelityError> {
    ScenarioPopulation::new(&format!(
        "synthetic-economy-{}-{}-agents",
        class.name(),
        AGENT_COUNT
    ))
}

fn intervention_class() -> Result<InterventionClass, FidelityError> {
    InterventionClass::new(INTERVENTION_ARM_ID)
}

fn certificate_key(
    catalog: &SplitCatalog,
    class: ScenarioClass,
    metric: MetricKind,
    profile: Profile,
) -> Result<CertificateKey, FidelityError> {
    CertificateKey::new(
        engine_identity(),
        ruleset_identity(),
        profile,
        population(class)?,
        horizon()?,
        metric_identity(metric)?,
        intervention_class()?,
        SplitIdentity::new(catalog.name(), catalog.version())?,
    )
}

fn evaluation_target(metric: MetricKind) -> Result<EvaluationTarget, FidelityError> {
    Ok(EvaluationTarget {
        metric: metric_identity(metric)?,
        horizon: horizon()?,
    })
}

/// Deterministic synthetic economy world driving one candidate model.
#[derive(Debug, Clone, Copy)]
pub struct EconomyWorld {
    /// Scenario class of the economy.
    pub class: ScenarioClass,
    /// Model that produces the arm outcome.
    pub model: ModelKind,
}

impl World for EconomyWorld {
    fn run(&self, _manifest: &ExperimentManifest, task: &WorldTask) -> WorldOutcome {
        let treat = task.arm == ArmRole::Intervention;
        let outcome = self.model.run(self.class, task.seed(), treat);
        let mut metrics = BTreeMap::new();
        metrics.insert(String::from(OUTCOME_TRADES), outcome.trades as f64);
        metrics.insert(String::from(OUTCOME_MEAN_PRICE), outcome.mean_price as f64);
        metrics.insert(
            String::from(OUTCOME_MIN_RESERVE),
            outcome.min_reserve as f64,
        );
        let usage = ResourceUsage {
            cpu_millis: self.model.declared_work_units() / 2,
            actions: self.model.declared_action_units() / 2,
        };
        WorldOutcome::completed(metrics, usage)
    }
}

fn outcome_metrics() -> Vec<MetricSpec> {
    vec![
        MetricSpec {
            name: String::from(OUTCOME_TRADES),
            unit: String::from("trades"),
            direction: MetricDirection::HigherIsBetter,
            valid_range: Some(MetricRange {
                min: 0.0,
                max: 1_000_000.0,
            }),
        },
        MetricSpec {
            name: String::from(OUTCOME_MEAN_PRICE),
            unit: String::from("price"),
            direction: MetricDirection::LowerIsBetter,
            valid_range: Some(MetricRange {
                min: -1_000_000.0,
                max: 1_000_000.0,
            }),
        },
        MetricSpec {
            name: String::from(OUTCOME_MIN_RESERVE),
            unit: String::from("reserve"),
            direction: MetricDirection::HigherIsBetter,
            valid_range: Some(MetricRange {
                min: -1_000_000.0,
                max: 1_000_000.0,
            }),
        },
    ]
}

fn manifest_spec(
    class: ScenarioClass,
    model: ModelKind,
    role: SplitRole,
    catalog: &SplitCatalog,
) -> ManifestSpec {
    let budget = ResourceBudget {
        cpu_millis: 512,
        actions: 512,
    };
    let fidelity = match model {
        ModelKind::Reference => Fidelity::Reference,
        candidate => Fidelity::Approximate {
            profile: format!("synthetic-economy-{}", candidate.name()),
        },
    };
    ManifestSpec {
        schema: String::from(MANIFEST_SCHEMA),
        schema_version: MANIFEST_SCHEMA_VERSION,
        engine: engine_identity(),
        ruleset: ruleset_identity(),
        initial_checkpoint_digest: Digest::fnv1a64(
            format!(
                "fidelity-study/synthetic-economy/{}/initial-state/v1",
                class.name()
            )
            .as_bytes(),
        ),
        initial_content_digest: Digest::fnv1a64(
            format!(
                "fidelity-study/synthetic-economy/{}/content/v1",
                class.name()
            )
            .as_bytes(),
        ),
        intervention: Arm {
            id: String::from(INTERVENTION_ARM_ID),
            description: String::from("Synthetic per-tick stipend treatment arm"),
        },
        control: Arm {
            id: String::from(CONTROL_ARM_ID),
            description: String::from("Synthetic per-tick stipend control arm"),
        },
        split: SplitDeclaration {
            name: catalog.name().to_owned(),
            version: catalog.version(),
            role,
        },
        seed_population: catalog.pairs_for(role).to_vec(),
        rng_namespace: RngNamespace {
            name: String::from("fidelity-study.synthetic.rng"),
            version: 1,
        },
        fidelity,
        metrics: outcome_metrics(),
        budgets: ArmBudgets {
            intervention: budget,
            control: budget,
        },
        stopping_rule: StoppingRule::FixedHorizon {
            steps: HORIZON_TICKS as u64,
        },
        uncertainty: UncertaintyMethod {
            bootstrap_resamples: 64,
            confidence_level: 0.95,
            bootstrap_seed: 7_301,
            multiple_comparison: MultipleComparison::HolmBonferroni,
        },
        decision_threshold: DecisionThreshold {
            alpha: 0.05,
            practical_effect: 1.0,
            min_valid_pair_fraction: 0.5,
        },
        estimator: EstimatorVersion::StandardV1,
        environment: EnvironmentSpec {
            target: String::from("synthetic-local-offline"),
            toolchain: String::from("rustc 1.100.1"),
            offline: true,
        },
        provenance: ProvenanceSpec {
            origin: String::from("independently authored synthetic agent-economy example"),
            license: String::from("CC0-1.0"),
        },
    }
}

/// Validates the synthetic manifest for `class`, `model` and `role`.
///
/// # Errors
///
/// Returns [`StudyError::Experiment`] when the manifest is rejected.
pub fn manifest(
    class: ScenarioClass,
    model: ModelKind,
    role: SplitRole,
    catalog: &SplitCatalog,
) -> Result<ExperimentManifest, StudyError> {
    ExperimentManifest::validate(manifest_spec(class, model, role, catalog))
        .map_err(|error| StudyError::Experiment(error.to_string()))
}

fn exact_i64(value: f64, label: &str) -> Result<i64, StudyError> {
    if !value.is_finite()
        || value.fract() != 0.0
        || value < i64::MIN as f64
        || value > i64::MAX as f64
    {
        return Err(StudyError::Experiment(format!(
            "{label} value {value} is not an exact integer"
        )));
    }
    Ok(value as i64)
}

fn run_metric(run: &RunOutcome, name: &str) -> Result<f64, StudyError> {
    match run.metrics.get(name) {
        Some(Some(value)) => Ok(*value),
        _ => Err(StudyError::Experiment(format!(
            "run {} is missing declared metric {name}",
            run.run_id
        ))),
    }
}

type ArmValues = (i64, i64, i64);

fn run_role(
    class: ScenarioClass,
    model: ModelKind,
    role: SplitRole,
    catalog: &SplitCatalog,
) -> Result<(SplitSummary, Vec<(SeedPair, Effects)>), StudyError> {
    let manifest = manifest(class, model, role, catalog)?;
    let world = EconomyWorld { class, model };
    let options = ExecutionOptions::serial(RECEIPT_MACHINE);
    let report = run_experiment(&manifest, catalog, &world, &options)
        .map_err(|error| StudyError::Experiment(error.to_string()))?;
    let pairs = catalog.pairs_for(role);
    let runs = report.runs();
    if runs.len() != pairs.len() * 2 {
        return Err(StudyError::Experiment(format!(
            "{} {} {} report has {} runs for {} pairs",
            class.name(),
            model.name(),
            role.as_str(),
            runs.len(),
            pairs.len()
        )));
    }
    let mut observations: Vec<[Option<ArmValues>; 2]> = vec![[None, None]; pairs.len()];
    let mut verified_runs = 0_usize;
    for run in runs {
        if let RunStatus::Failed(failure) = &run.status {
            return Err(StudyError::Experiment(format!(
                "run {} failed: {}",
                run.run_id,
                failure.kind()
            )));
        }
        let pair_index = run.pair_index;
        if pair_index >= pairs.len() {
            return Err(StudyError::Experiment(format!(
                "run {} has out-of-range pair index {pair_index}",
                run.run_id
            )));
        }
        if run.pair != pairs[pair_index] {
            return Err(StudyError::Experiment(format!(
                "run {} pair does not match the sealed split",
                run.run_id
            )));
        }
        let slot = match run.arm {
            ArmRole::Control => 0,
            ArmRole::Intervention => 1,
        };
        if observations[pair_index][slot].is_some() {
            return Err(StudyError::Experiment(format!(
                "duplicate run for pair {pair_index} arm {}",
                run.arm.as_str()
            )));
        }
        let trades = exact_i64(run_metric(run, OUTCOME_TRADES)?, OUTCOME_TRADES)?;
        let mean_price = exact_i64(run_metric(run, OUTCOME_MEAN_PRICE)?, OUTCOME_MEAN_PRICE)?;
        let min_reserve = exact_i64(run_metric(run, OUTCOME_MIN_RESERVE)?, OUTCOME_MIN_RESERVE)?;
        let arm_seed = match run.arm {
            ArmRole::Control => run.pair.control_seed,
            ArmRole::Intervention => run.pair.intervention_seed,
        };
        let expected = model.run(class, arm_seed, run.arm == ArmRole::Intervention);
        if (trades, mean_price, min_reserve)
            != (expected.trades, expected.mean_price, expected.min_reserve)
        {
            return Err(StudyError::Experiment(format!(
                "run {} report values do not equal the exact model run",
                run.run_id
            )));
        }
        verified_runs += 1;
        observations[pair_index][slot] = Some((trades, mean_price, min_reserve));
    }
    let floor = class.params().floor;
    let mut effects = Vec::with_capacity(pairs.len());
    for (index, pair) in pairs.iter().enumerate() {
        let control = observations[index][0].ok_or_else(|| {
            StudyError::Experiment(format!("missing control arm for pair {index}"))
        })?;
        let treatment = observations[index][1].ok_or_else(|| {
            StudyError::Experiment(format!("missing intervention arm for pair {index}"))
        })?;
        effects.push((
            *pair,
            Effects {
                trade_gain: treatment.0 - control.0,
                price_shift: treatment.1 - control.1,
                reserve_margin: control.2.min(treatment.2) - floor,
            },
        ));
    }
    let summary = SplitSummary {
        class: class.name(),
        model: model.name(),
        role,
        pairs: pairs.len(),
        runs: runs.len(),
        runs_verified_exact: verified_runs == runs.len(),
        manifest_semantic_digest: manifest.semantic_digest().to_owned(),
        manifest_full_digest: manifest.full_digest().to_owned(),
        report_semantic_digest: report.semantic_digest().to_owned(),
        report_full_digest: report.full_digest().to_owned(),
    };
    Ok((summary, effects))
}

fn paired_records(
    class: ScenarioClass,
    candidate: ModelKind,
    metric: MetricKind,
    reference: &[(SeedPair, Effects)],
    candidate_effects: &[(SeedPair, Effects)],
) -> Result<Vec<PairedRecord>, StudyError> {
    if reference.len() != candidate_effects.len() {
        return Err(StudyError::CheckFailed(String::from(
            "paired record lists have different lengths",
        )));
    }
    let half_width = metric.half_width();
    let mut records = Vec::with_capacity(reference.len());
    for ((reference_pair, reference_effect), (candidate_pair, candidate_effect)) in
        reference.iter().zip(candidate_effects.iter())
    {
        if reference_pair != candidate_pair {
            return Err(StudyError::CheckFailed(String::from(
                "paired record seed pairs do not match",
            )));
        }
        let reference_value = metric.value(*reference_effect) as f64;
        let candidate_value = metric.value(*candidate_effect) as f64;
        records.push(PairedRecord {
            pair: *reference_pair,
            reference: ArmObservation::measured(
                reference_value,
                metric.decision(class, metric.value(*reference_effect)),
                ModelKind::Reference.usage(),
            ),
            candidate: ArmObservation::measured_with_interval(
                candidate_value,
                metric.decision(class, metric.value(*candidate_effect)),
                Interval {
                    lower: candidate_value - half_width,
                    upper: candidate_value + half_width,
                },
                candidate.usage(),
            ),
        });
    }
    Ok(records)
}

fn audit_records(
    class: ScenarioClass,
    candidate: ModelKind,
    metric: MetricKind,
) -> Vec<PairedRecord> {
    let half_width = metric.half_width();
    audit_seeds(class)
        .into_iter()
        .map(|seed| {
            let pair = SeedPair::matched(seed);
            let reference_value = metric.value(ModelKind::Reference.effect(class, seed));
            let candidate_value = metric.value(candidate.effect(class, seed));
            PairedRecord {
                pair,
                reference: ArmObservation::measured(
                    reference_value as f64,
                    metric.decision(class, reference_value),
                    ModelKind::Reference.usage(),
                ),
                candidate: ArmObservation::measured_with_interval(
                    candidate_value as f64,
                    metric.decision(class, candidate_value),
                    Interval {
                        lower: candidate_value as f64 - half_width,
                        upper: candidate_value as f64 + half_width,
                    },
                    candidate.usage(),
                ),
            }
        })
        .collect()
}

fn reasons_text(reasons: &[RejectionReason]) -> Vec<String> {
    reasons.iter().map(ToString::to_string).collect()
}

fn metric_declarations() -> Vec<MetricDeclaration> {
    let mut declarations = Vec::with_capacity(ScenarioClass::ALL.len() * MetricKind::ALL.len());
    for class in ScenarioClass::ALL {
        for metric in MetricKind::ALL {
            declarations.push(MetricDeclaration {
                class: class.name(),
                metric: metric.name(),
                fidelity_class: metric.fidelity_class().label(),
                direction: metric_direction_label(metric),
                threshold: metric.threshold(class),
                band: metric.band(),
                interval_half_width: metric.half_width(),
            });
        }
    }
    declarations
}

fn fallback_reason_kind(reason: Option<&ReferenceFallbackReason>) -> &'static str {
    match reason {
        Some(ReferenceFallbackReason::UncertifiedMetric { .. }) => "uncertified-metric",
        Some(ReferenceFallbackReason::StaleCertificate { .. }) => "stale-certificate",
        None => "none",
    }
}

fn evidence_inputs(
    continuity_digest: &str,
    seeds: usize,
) -> Result<(Claim, EvidenceRecord, EvidenceBundle), StudyError> {
    let rule = RuleId::new(REPLAY_RULE).map_err(|error| StudyError::Evidence(error.to_string()))?;
    let digest_hex = continuity_digest
        .rsplit(':')
        .next()
        .unwrap_or(continuity_digest)
        .to_owned();
    let fixture = FixtureIdentity::new(
        "fidelity-study-replay-fixture",
        EvidenceDigest::new("fnv1a64", digest_hex.clone())
            .map_err(|error| StudyError::Evidence(error.to_string()))?,
    )
    .map_err(|error| StudyError::Evidence(error.to_string()))?;
    let coverage = vec![
        CoverageRecord::new("agents", u32::try_from(AGENT_COUNT).unwrap_or(1))
            .map_err(|error| StudyError::Evidence(error.to_string()))?,
        CoverageRecord::new("ticks", HORIZON_TICKS as u32)
            .map_err(|error| StudyError::Evidence(error.to_string()))?,
        CoverageRecord::new(
            "seeds",
            u32::try_from(seeds).map_err(|error| StudyError::Evidence(error.to_string()))?,
        )
        .map_err(|error| StudyError::Evidence(error.to_string()))?,
    ];
    let claim_id =
        ClaimId::new(REPLAY_CLAIM_ID).map_err(|error| StudyError::Evidence(error.to_string()))?;
    let claim = Claim {
        id: claim_id.clone(),
        statement: String::from(
            "synthetic agent-economy replay checkpoints restore and continue identically across qualification and holdout seeds",
        ),
        source_class: SourceClass::Synthetic,
        assumptions: Vec::new(),
        reference_fixture: Some(fixture.clone()),
        oracle_version: None,
        validation_status: ValidationStatus::Validated,
        coverage: coverage.clone(),
        gaps: Vec::new(),
        rules: vec![rule.clone()],
    };
    let record = EvidenceRecord {
        claim_id,
        source_class: SourceClass::Synthetic,
        validation_status: ValidationStatus::Validated,
        assumptions: Vec::new(),
        reference_fixture: Some(fixture),
        oracle_version: None,
        coverage,
        gaps: Vec::new(),
        rules: vec![rule],
        artifact_digest: EvidenceDigest::new("fnv1a64", digest_hex)
            .map_err(|error| StudyError::Evidence(error.to_string()))?,
    };
    let bundle = EvidenceBundle {
        schema_version: EVIDENCE_SCHEMA_VERSION,
        claims: vec![claim],
        evidence: vec![record],
    };
    bundle
        .validate()
        .map_err(|error| StudyError::Evidence(error.to_string()))?;
    Ok((bundle.claims[0].clone(), bundle.evidence[0].clone(), bundle))
}

fn evidence_summary(
    continuity: &ContinuitySummary,
    certificates_total: usize,
    certificates_qualified: usize,
    certificates_all_synthetic: bool,
) -> Result<EvidenceSummary, StudyError> {
    let (claim, record, bundle) =
        evidence_inputs(&continuity.final_envelope_digest, continuity.seeds)?;
    let rule = RuleId::new(REPLAY_RULE).map_err(|error| StudyError::Evidence(error.to_string()))?;
    let policy = QualificationPolicy::new([rule]);
    let report: QualificationReport = sim_evidence::qualify(&bundle, &policy);
    let claim_qualified = report.is_qualified();
    let claim_id =
        ClaimId::new(REPLAY_CLAIM_ID).map_err(|error| StudyError::Evidence(error.to_string()))?;
    let claim_grade = report
        .outcome(&claim_id)
        .and_then(sim_evidence::QualificationOutcome::grade)
        .map_or_else(|| String::from("-"), |grade| String::from(grade.label()));
    let rendered = render_coverage_report(
        &bundle,
        &report,
        GradeFilter::at_least(SourceClass::Synthetic),
    );
    let claim_report_digest = fnv1a64_digest(rendered.as_bytes());

    let refused_id =
        ClaimId::new(REFUSED_CLAIM_ID).map_err(|error| StudyError::Evidence(error.to_string()))?;
    let refused_bundle = EvidenceBundle {
        schema_version: EVIDENCE_SCHEMA_VERSION,
        claims: vec![Claim {
            id: refused_id.clone(),
            statement: String::from(
                "synthetic agent-economy claim declares fixture-backed support backed only by synthetic evidence",
            ),
            source_class: SourceClass::FixtureBacked,
            assumptions: Vec::new(),
            reference_fixture: claim.reference_fixture.clone(),
            oracle_version: None,
            validation_status: ValidationStatus::Validated,
            coverage: vec![
                CoverageRecord::new("agents", 1)
                    .map_err(|error| StudyError::Evidence(error.to_string()))?,
            ],
            gaps: Vec::new(),
            rules: vec![
                RuleId::new(REPLAY_RULE)
                    .map_err(|error| StudyError::Evidence(error.to_string()))?,
            ],
        }],
        evidence: vec![EvidenceRecord {
            claim_id: refused_id.clone(),
            source_class: SourceClass::Synthetic,
            validation_status: ValidationStatus::Validated,
            assumptions: Vec::new(),
            reference_fixture: record.reference_fixture.clone(),
            oracle_version: None,
            coverage: vec![
                CoverageRecord::new("agents", 1)
                    .map_err(|error| StudyError::Evidence(error.to_string()))?,
            ],
            gaps: Vec::new(),
            rules: vec![
                RuleId::new(REPLAY_RULE)
                    .map_err(|error| StudyError::Evidence(error.to_string()))?,
            ],
            artifact_digest: record.artifact_digest.clone(),
        }],
    };
    refused_bundle
        .validate()
        .map_err(|error| StudyError::Evidence(error.to_string()))?;
    let refused_report = sim_evidence::qualify(&refused_bundle, &policy);
    let refused_claim_qualified = refused_report
        .outcome(&refused_id)
        .is_some_and(sim_evidence::QualificationOutcome::is_qualified);
    let refused_claim_reason = refused_report
        .outcome(&refused_id)
        .and_then(sim_evidence::QualificationOutcome::refusal)
        .map_or_else(|| String::from("-"), ToString::to_string);
    let refused_rendered = render_coverage_report(
        &refused_bundle,
        &refused_report,
        GradeFilter::at_least(SourceClass::Synthetic),
    );
    let refused_report_digest = fnv1a64_digest(refused_rendered.as_bytes());

    Ok(EvidenceSummary {
        certificates_total,
        certificates_qualified,
        certificates_all_synthetic,
        claim_qualified,
        claim_grade,
        claim_report_digest,
        refused_claim_qualified,
        refused_claim_reason,
        refused_report_digest,
    })
}

/// Runs the complete deterministic synthetic fidelity transfer study.
///
/// The predeclaration digest is computed before the holdout split is
/// evaluated. Every gate fails closed: a failed gate returns
/// [`StudyError::CheckFailed`] naming the failed condition, so no passing
/// receipt can be produced and the reference path remains in effect.
///
/// # Errors
///
/// Returns [`StudyError`] when any layer fails closed or any gate fails.
pub fn run_study() -> Result<StudyResult, StudyError> {
    let policy = PromotionPolicy::new(thresholds())?;
    let mut catalogs = Vec::with_capacity(ScenarioClass::ALL.len());
    let mut splits = Vec::new();
    let mut screening = Vec::new();
    let mut qualification = Vec::new();
    let mut registry_checks = Vec::new();
    let mut audit_entries: BTreeMap<
        String,
        (ScenarioClass, ModelKind, MetricKind, Vec<RejectionReason>),
    > = BTreeMap::new();
    let mut certified: BTreeSet<(ScenarioClass, ModelKind, MetricKind)> = BTreeSet::new();
    let mut holdout_rows = Vec::new();
    let mut gate_failures: Vec<String> = Vec::new();
    let mut certificates_total = 0_usize;
    let mut certificates_qualified = 0_usize;
    let mut certificates_all_synthetic = true;
    let mut reference_confirmed_accepts = 0_usize;
    let mut reference_unconfirmed_accepts = 0_usize;
    let mut critical_invariant_false_accepts = 0_usize;
    let mut certified_ratios: Vec<f64> = Vec::new();
    let mut verified_split_runs = 0_usize;

    for class in ScenarioClass::ALL {
        let catalog = split_catalog(class)?;
        catalogs.push(CatalogDigest {
            class: class.name(),
            digest: catalog.digest().to_owned(),
        });
        let mut runs: BTreeMap<(ModelKind, SplitRole), Vec<(SeedPair, Effects)>> = BTreeMap::new();
        for model in ModelKind::ALL {
            for role in [
                SplitRole::Tuning,
                SplitRole::Qualification,
                SplitRole::Holdout,
            ] {
                let (summary, effects) = run_role(class, model, role, &catalog)?;
                verified_split_runs += summary.runs;
                splits.push(summary);
                runs.insert((model, role), effects);
            }
        }

        let mut registry = CertificateRegistry::new();
        let mut promoted_rows = 0_usize;
        let mut verified_rows = 0_usize;
        let mut registry_certified_rows = 0_usize;
        for candidate in ModelKind::CANDIDATES {
            for metric in MetricKind::ALL {
                let target = evaluation_target(metric)?;

                let tuning_records = paired_records(
                    class,
                    candidate,
                    metric,
                    &runs[&(ModelKind::Reference, SplitRole::Tuning)],
                    &runs[&(candidate, SplitRole::Tuning)],
                )?;
                let screening_evaluation = evaluate(&target, &tuning_records, &weights())?;
                let screening_key =
                    certificate_key(&catalog, class, metric, screening_profile(candidate)?)?;
                let screening_outcome = policy.assess(
                    &screening_key,
                    &SplitBinding::new(&catalog, SplitRole::Tuning),
                    &screening_evaluation,
                )?;
                screening.push(ScreeningRow {
                    class: class.name(),
                    model: candidate.name(),
                    metric: metric.name(),
                    promoted: screening_outcome.is_promoted(),
                    rejection_reasons: reasons_text(screening_outcome.reasons()),
                });

                let qualification_records = paired_records(
                    class,
                    candidate,
                    metric,
                    &runs[&(ModelKind::Reference, SplitRole::Qualification)],
                    &runs[&(candidate, SplitRole::Qualification)],
                )?;
                let qualification_evaluation =
                    evaluate(&target, &qualification_records, &weights())?;
                let key = certificate_key(&catalog, class, metric, production_profile(candidate)?)?;
                let outcome = policy.assess(
                    &key,
                    &SplitBinding::new(&catalog, SplitRole::Qualification),
                    &qualification_evaluation,
                )?;
                let promoted = outcome.is_promoted();
                let rejection_reasons = reasons_text(outcome.reasons());
                let reason_values = outcome.reasons().to_vec();
                let certificate = outcome.into_certificate();

                let decision = &qualification_evaluation.decision;
                let useful_pairs = decision.true_accept + decision.true_reject;
                let useful_fraction = if qualification_evaluation.usable_pairs > 0 {
                    useful_pairs as f64 / qualification_evaluation.usable_pairs as f64
                } else {
                    0.0
                };
                let reference_rate =
                    3_600_000.0 / ModelKind::Reference.declared_work_units() as f64;
                let candidate_rate = 3_600_000.0 / candidate.declared_work_units() as f64;
                let candidate_useful_rate = candidate_rate * useful_fraction;
                let useful_ratio = candidate_useful_rate / reference_rate;
                let useful_gate_passed = qualification_evaluation.usable_pairs > 0
                    && useful_ratio >= MIN_USEFUL_DECISION_RATE_RATIO;

                let (false_acceptance_rate, false_acceptance_interval) = rate_with_interval(
                    decision.false_accept,
                    decision.reference_rejects,
                    ERROR_RATE_CONFIDENCE,
                )?;
                let (false_rejection_rate, false_rejection_interval) = rate_with_interval(
                    decision.false_reject,
                    decision.reference_accepts,
                    ERROR_RATE_CONFIDENCE,
                )?;

                let mut row = QualificationRow {
                    class: class.name(),
                    model: candidate.name(),
                    metric: metric.name(),
                    metric_class: metric.fidelity_class().label(),
                    promoted,
                    rejection_reasons,
                    declared_pairs: qualification_evaluation.declared_pairs,
                    usable_pairs: qualification_evaluation.usable_pairs,
                    mean_reference: qualification_evaluation.mean_reference,
                    mean_candidate: qualification_evaluation.mean_candidate,
                    effect_size_error: qualification_evaluation.effect_size_error,
                    sign_agreement: qualification_evaluation.sign_agreement_rate,
                    true_accept: decision.true_accept,
                    true_reject: decision.true_reject,
                    false_accept: decision.false_accept,
                    false_reject: decision.false_reject,
                    reference_accepts: decision.reference_accepts,
                    reference_rejects: decision.reference_rejects,
                    false_acceptance_rate,
                    false_acceptance_interval,
                    false_rejection_rate,
                    false_rejection_interval,
                    interval_coverage: qualification_evaluation.interval.rate,
                    utility_ratio: qualification_evaluation.utility.ratio,
                    declared_cpu_ratio: qualification_evaluation.cost.cpu_ratio,
                    declared_action_ratio: qualification_evaluation.cost.action_ratio,
                    reference_declared_decisions_per_cpu_hour: reference_rate,
                    candidate_declared_decisions_per_cpu_hour: candidate_rate,
                    candidate_useful_decisions_per_cpu_hour: candidate_useful_rate,
                    useful_decision_rate_ratio: useful_ratio,
                    useful_decision_gate_passed: useful_gate_passed,
                    certificate_digest: None,
                    certificate_verified: false,
                    registry_certified: false,
                    stale_thresholds_fallback: false,
                    evidence_qualified: None,
                    evidence_report_digest: None,
                    evidence_source_class: None,
                };

                if let Some(certificate) = certificate {
                    promoted_rows += 1;
                    certificates_total += 1;
                    certified.insert((class, candidate, metric));
                    certified_ratios.push(useful_ratio);
                    reference_confirmed_accepts += decision.true_accept;
                    reference_unconfirmed_accepts += decision.false_accept;
                    if metric.fidelity_class() == sim_fidelity::MetricClass::CriticalInvariant {
                        critical_invariant_false_accepts += decision.false_accept;
                    }
                    if !promoted {
                        gate_failures.push(format!(
                            "{}/{} {} certificate without promoted outcome",
                            class.name(),
                            candidate.name(),
                            metric.name()
                        ));
                    }
                    if decision.false_accept != 0 {
                        gate_failures.push(format!(
                            "{}/{} {} promoted with {} unconfirmed accepts",
                            class.name(),
                            candidate.name(),
                            metric.name(),
                            decision.false_accept
                        ));
                    }
                    if !useful_gate_passed {
                        gate_failures.push(format!(
                            "{}/{} {} useful decision rate ratio {:.3} below {:.1}",
                            class.name(),
                            candidate.name(),
                            metric.name(),
                            useful_ratio,
                            MIN_USEFUL_DECISION_RATE_RATIO
                        ));
                    }
                    let verified = certificate.verify(&key, &thresholds()).is_ok();
                    if verified {
                        verified_rows += 1;
                    }
                    registry.insert(certificate.clone());
                    let selection = registry.select(&key, &thresholds());
                    let registry_certified = selection.is_certified();
                    if registry_certified {
                        registry_certified_rows += 1;
                    }
                    let mut changed = thresholds();
                    changed.max_effect_size_error += 0.01;
                    let stale = registry.select(&key, &changed);
                    let stale_thresholds_fallback = !stale.is_certified()
                        && matches!(
                            stale.reason(),
                            Some(ReferenceFallbackReason::StaleCertificate { .. })
                        );
                    if !stale_thresholds_fallback {
                        gate_failures.push(format!(
                            "{}/{} {} raised thresholds did not produce stale fallback",
                            class.name(),
                            candidate.name(),
                            metric.name()
                        ));
                    }
                    let bundle = certificate.evidence_bundle()?;
                    let report = certificate.evidence_report()?;
                    let rendered = render_coverage_report(
                        &bundle,
                        &report,
                        GradeFilter::at_least(SourceClass::Synthetic),
                    );
                    let evidence_qualified = report.is_qualified();
                    if evidence_qualified {
                        certificates_qualified += 1;
                    } else {
                        gate_failures.push(format!(
                            "{}/{} {} certificate evidence failed qualification",
                            class.name(),
                            candidate.name(),
                            metric.name()
                        ));
                    }
                    if certificate.source_class() != SourceClass::Synthetic {
                        certificates_all_synthetic = false;
                    }
                    row.certificate_digest = Some(certificate.digest().to_owned());
                    row.certificate_verified = verified;
                    row.registry_certified = registry_certified;
                    row.stale_thresholds_fallback = stale_thresholds_fallback;
                    row.evidence_qualified = Some(evidence_qualified);
                    row.evidence_report_digest = Some(fnv1a64_digest(rendered.as_bytes()));
                    row.evidence_source_class = Some(certificate.source_class().label());
                } else {
                    let id = format!("{}-{}-{}", class.name(), candidate.name(), metric.name());
                    if audit_entries
                        .insert(id, (class, candidate, metric, reason_values))
                        .is_some()
                    {
                        return Err(StudyError::CheckFailed(String::from(
                            "duplicate screened-out candidate id",
                        )));
                    }
                }
                qualification.push(row);
            }
        }

        let cohort_key = certificate_key(
            &catalog,
            class,
            MetricKind::TradeGain,
            production_profile(ModelKind::Cohort)?,
        )?;
        let certified_selection = registry.select(&cohort_key, &thresholds());
        let mut changed = thresholds();
        changed.max_effect_size_error += 0.01;
        let stale = registry.select(&cohort_key, &changed);
        let stale_thresholds_fallback = !stale.is_certified()
            && matches!(
                stale.reason(),
                Some(ReferenceFallbackReason::StaleCertificate { .. })
            );
        let changed_ruleset_key = {
            let changed_ruleset = RulesetIdentity {
                name: String::from(RULESET_NAME),
                version: String::from("2026-synthetic-02"),
            };
            CertificateKey::new(
                engine_identity(),
                changed_ruleset,
                production_profile(ModelKind::Cohort)?,
                population(class)?,
                horizon()?,
                metric_identity(MetricKind::TradeGain)?,
                intervention_class()?,
                SplitIdentity::new(catalog.name(), catalog.version())?,
            )?
        };
        let changed_ruleset = registry.select(&changed_ruleset_key, &thresholds());
        let changed_ruleset_fallback = !changed_ruleset.is_certified()
            && matches!(
                changed_ruleset.reason(),
                Some(ReferenceFallbackReason::StaleCertificate { .. })
            );
        let unknown_metric = sim_fidelity::MetricIdentity::new(
            UNKNOWN_METRIC_NAME,
            sim_fidelity::MetricClass::DecisionSupport,
            MetricDirection::HigherIsBetter,
        )?;
        let unknown_key = CertificateKey::new(
            engine_identity(),
            ruleset_identity(),
            production_profile(ModelKind::Cohort)?,
            population(class)?,
            horizon()?,
            unknown_metric,
            intervention_class()?,
            SplitIdentity::new(catalog.name(), catalog.version())?,
        )?;
        let unknown = registry.select(&unknown_key, &thresholds());
        let unknown_metric_fallback = !unknown.is_certified()
            && matches!(
                unknown.reason(),
                Some(ReferenceFallbackReason::UncertifiedMetric { .. })
            );
        let rejected_key = certificate_key(
            &catalog,
            class,
            MetricKind::TradeGain,
            production_profile(ModelKind::Static)?,
        )?;
        let rejected = registry.select(&rejected_key, &thresholds());
        let rejected_candidate_fallback = !rejected.is_certified();
        if !rejected_candidate_fallback {
            gate_failures.push(format!(
                "{} rejected candidate metric selected a certificate",
                class.name()
            ));
        }
        registry_checks.push(RegistryChecks {
            class: class.name(),
            promoted_rows,
            verified_rows,
            registry_certified_rows,
            stale_thresholds_fallback,
            changed_ruleset_fallback,
            unknown_metric_fallback,
            rejected_candidate_fallback,
            rejected_candidate_reason: String::from(fallback_reason_kind(rejected.reason())),
        });
        let _ = certified_selection;
    }

    // Predeclaration is committed before any holdout pair is evaluated.
    let mut predeclaration = PredeclarationSummary {
        schema: PREDECLARATION_SCHEMA,
        digest: String::new(),
        catalogs: catalogs.clone(),
        metrics: metric_declarations(),
        thresholds: thresholds(),
        weights: weights(),
        min_holdout_agreement: MIN_HOLDOUT_AGREEMENT,
        min_useful_decision_rate_ratio: MIN_USEFUL_DECISION_RATE_RATIO,
        audit_rate: AUDIT_RATE,
        audit_seed: AUDIT_SEED,
        audit_confidence: AUDIT_CONFIDENCE,
        error_rate_confidence: ERROR_RATE_CONFIDENCE,
    };
    let predeclaration_body = predeclaration_body_json(&predeclaration)?;
    predeclaration.digest = fnv1a64_digest(predeclaration_body.as_bytes());

    let mut holdout_min_agreement_rate = f64::INFINITY;
    for class in ScenarioClass::ALL {
        let catalog = split_catalog(class)?;
        let mut runs: BTreeMap<(ModelKind, SplitRole), Vec<(SeedPair, Effects)>> = BTreeMap::new();
        for model in ModelKind::ALL {
            for role in [
                SplitRole::Tuning,
                SplitRole::Qualification,
                SplitRole::Holdout,
            ] {
                let effects = if role == SplitRole::Holdout {
                    let (_, effects) = run_role(class, model, role, &catalog)?;
                    effects
                } else {
                    // Qualification and tuning rows are recomputed through the
                    // same deterministic path; only holdout is opened here.
                    let (_, effects) = run_role(class, model, role, &catalog)?;
                    effects
                };
                runs.insert((model, role), effects);
            }
        }
        for candidate in ModelKind::CANDIDATES {
            for metric in MetricKind::ALL {
                let is_certified = certified.contains(&(class, candidate, metric));
                let reference = &runs[&(ModelKind::Reference, SplitRole::Holdout)];
                let candidate_effects = &runs[&(candidate, SplitRole::Holdout)];
                if reference.len() != candidate_effects.len() {
                    gate_failures.push(format!(
                        "{}/{} {} holdout pair count mismatch",
                        class.name(),
                        candidate.name(),
                        metric.name()
                    ));
                    continue;
                }
                let mut deterministic_pairs = 0_usize;
                let mut indeterminate_pairs = 0_usize;
                let mut agree = 0_usize;
                let mut false_accept = 0_usize;
                let mut false_reject = 0_usize;
                let mut reference_accepts = 0_usize;
                let mut reference_rejects = 0_usize;
                for ((reference_pair, reference_effect), (candidate_pair, candidate_effect)) in
                    reference.iter().zip(candidate_effects.iter())
                {
                    if reference_pair != candidate_pair {
                        gate_failures.push(format!(
                            "{}/{} {} holdout pair mismatch",
                            class.name(),
                            candidate.name(),
                            metric.name()
                        ));
                        break;
                    }
                    let reference_class = metric.classify(class, metric.value(*reference_effect));
                    let candidate_class = metric.classify(class, metric.value(*candidate_effect));
                    if matches!(reference_class, crate::model::Classification::Indeterminate)
                        || matches!(candidate_class, crate::model::Classification::Indeterminate)
                    {
                        indeterminate_pairs += 1;
                        continue;
                    }
                    deterministic_pairs += 1;
                    if matches!(reference_class, crate::model::Classification::Accept) {
                        reference_accepts += 1;
                    } else {
                        reference_rejects += 1;
                    }
                    if reference_class == candidate_class {
                        agree += 1;
                    } else if matches!(reference_class, crate::model::Classification::Reject) {
                        false_accept += 1;
                    } else {
                        false_reject += 1;
                    }
                }
                let agreement_rate = if deterministic_pairs > 0 {
                    Some(agree as f64 / deterministic_pairs as f64)
                } else {
                    None
                };
                let critical_invariant =
                    metric.fidelity_class() == sim_fidelity::MetricClass::CriticalInvariant;
                let critical_invariant_false_accept = critical_invariant && false_accept > 0;
                let gate_passed = if is_certified {
                    let passed = deterministic_pairs > 0
                        && agree * 100
                            >= deterministic_pairs * MIN_HOLDOUT_AGREEMENT_PERCENT as usize
                        && false_accept == 0;
                    if !passed {
                        gate_failures.push(format!(
                            "{}/{} {} holdout gate failed: det={deterministic_pairs} agree={agree} false_accept={false_accept}",
                            class.name(),
                            candidate.name(),
                            metric.name()
                        ));
                    }
                    if critical_invariant && false_accept > 0 {
                        critical_invariant_false_accepts += false_accept;
                    }
                    if let Some(rate) = agreement_rate
                        && rate < holdout_min_agreement_rate
                    {
                        holdout_min_agreement_rate = rate;
                    }
                    passed
                } else {
                    false
                };
                let (false_acceptance_rate, false_acceptance_interval) =
                    rate_with_interval(false_accept, reference_rejects, ERROR_RATE_CONFIDENCE)?;
                let (false_rejection_rate, false_rejection_interval) =
                    rate_with_interval(false_reject, reference_accepts, ERROR_RATE_CONFIDENCE)?;
                holdout_rows.push(HoldoutRow {
                    class: class.name(),
                    model: candidate.name(),
                    metric: metric.name(),
                    metric_class: metric.fidelity_class().label(),
                    certified: is_certified,
                    deterministic_pairs,
                    indeterminate_pairs,
                    agree,
                    false_accept,
                    false_reject,
                    reference_accepts,
                    reference_rejects,
                    false_acceptance_rate,
                    false_acceptance_interval,
                    false_rejection_rate,
                    false_rejection_interval,
                    agreement_rate,
                    gate_passed,
                    critical_invariant_false_accept,
                });
            }
        }
    }
    if !holdout_min_agreement_rate.is_finite() {
        holdout_min_agreement_rate = 0.0;
    }

    // Audit the deterministic sample of the screened-out population on
    // independent seeds outside the sealed splits.
    let population_candidates: Vec<ScreenedOutCandidate> = audit_entries
        .iter()
        .map(|(id, (_, _, _, reasons))| ScreenedOutCandidate::new(id.clone(), reasons.clone()))
        .collect();
    let selection = sample_audit(&population_candidates, AUDIT_RATE, AUDIT_SEED)?;
    let mut findings = Vec::with_capacity(selection.selected_ids().len());
    for id in selection.selected_ids() {
        let (class, candidate, metric, _) = audit_entries
            .get(id)
            .ok_or_else(|| StudyError::CheckFailed(format!("unknown audit id {id}")))?;
        let records = audit_records(*class, *candidate, *metric);
        let evaluation = evaluate(&evaluation_target(*metric)?, &records, &weights())?;
        let reasons = policy.check(&evaluation);
        let verdict = if reasons.is_empty() {
            AuditVerdict::FalseNegative
        } else {
            AuditVerdict::ConfirmedRejection
        };
        findings.push(AuditFinding::new(id.clone(), verdict));
    }
    let audit_report = finalize_audit(&selection, &findings, AUDIT_CONFIDENCE)?;
    let audit_record = audit_report.encode_record()?;
    let audit_interval = audit_report.false_negative_rate_interval();
    let audit = AuditSummary {
        population: population_candidates.len(),
        rate: AUDIT_RATE,
        seed: AUDIT_SEED,
        confidence: audit_report.confidence(),
        selected_ids: selection.selected_ids().to_vec(),
        false_negatives: audit_report.false_negatives(),
        confirmed_rejections: audit_report.confirmed_rejections(),
        false_negative_rate: audit_report.false_negative_rate(),
        interval_lower: audit_interval.lower,
        interval_upper: audit_interval.upper,
        unaudited: audit_report.unaudited(),
        is_clean: audit_report.is_clean(),
        record_digest: fnv1a64_digest(audit_record.as_bytes()),
    };
    let audit_rate_passed = audit.population > 0
        && !audit.selected_ids.is_empty()
        && audit.selected_ids.len() * 5 >= audit.population
        && (audit.population >= 10 || audit.selected_ids.len() == audit.population);
    if !audit_rate_passed {
        gate_failures.push(format!(
            "audit selected {} of {} screened-out candidates below the 20% floor",
            audit.selected_ids.len(),
            audit.population
        ));
    }

    let expected_continuity_seeds =
        ScenarioClass::ALL.len() * (QUALIFICATION_SEED_COUNT + HOLDOUT_SEED_COUNT);
    let mut continuity_seeds = Vec::with_capacity(expected_continuity_seeds);
    for class in ScenarioClass::ALL {
        for seed in qualification_seeds(class) {
            continuity_seeds.push((class, seed));
        }
        for seed in holdout_seeds(class) {
            continuity_seeds.push((class, seed));
        }
    }
    let continuity = verify_continuity(&continuity_seeds)?;
    let continuity_passed = continuity.seeds == expected_continuity_seeds
        && continuity.runs == continuity.seeds * 4
        && continuity.checkpoints > 0
        && continuity.matched == continuity.checkpoints
        && continuity.tail_matched;
    if !continuity_passed {
        gate_failures.push(format!(
            "continuity matched {} of {} checkpoints over {} seeds",
            continuity.matched, continuity.checkpoints, continuity.seeds
        ));
    }
    let divergence = first_divergence_demo()?;

    let evidence = evidence_summary(
        &continuity,
        certificates_total,
        certificates_qualified,
        certificates_all_synthetic,
    )?;
    let evidence_passed = certificates_total > 0
        && certificates_qualified == certificates_total
        && certificates_all_synthetic
        && evidence.claim_qualified
        && !evidence.refused_claim_qualified;
    if !evidence_passed {
        gate_failures.push(String::from(
            "evidence qualification or refusal gate failed",
        ));
    }

    let promotion_certificates = certified.len();
    let rejected_candidate_metrics = qualification.len().saturating_sub(promotion_certificates);
    let split_reports_verified = splits.iter().all(|split| split.runs_verified_exact)
        && splits.iter().map(|split| split.runs).sum::<usize>() == verified_split_runs;
    if !split_reports_verified {
        gate_failures.push(String::from(
            "experiment report values did not match exact model runs",
        ));
    }
    let reference_confirmation_passed =
        reference_unconfirmed_accepts == 0 && reference_confirmed_accepts > 0;
    let critical_invariants_passed = critical_invariant_false_accepts == 0;
    if !critical_invariants_passed {
        gate_failures.push(format!(
            "certified critical invariants had {critical_invariant_false_accepts} false acceptances"
        ));
    }
    let holdout_agreement_passed = holdout_rows
        .iter()
        .filter(|row| row.certified)
        .all(|row| row.gate_passed);
    let useful_decision_rate_ratio_min = certified_ratios
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let useful_decision_rate_passed = !certified_ratios.is_empty()
        && certified_ratios
            .iter()
            .all(|ratio| *ratio >= MIN_USEFUL_DECISION_RATE_RATIO);
    let all_passed = split_reports_verified
        && reference_confirmation_passed
        && critical_invariants_passed
        && holdout_agreement_passed
        && useful_decision_rate_passed
        && audit_rate_passed
        && continuity_passed
        && evidence_passed
        && gate_failures.is_empty();
    let gates = GateSummary {
        split_reports_verified,
        reference_confirmation_passed,
        critical_invariants_passed,
        holdout_agreement_passed,
        useful_decision_rate_passed,
        audit_rate_passed,
        continuity_passed,
        evidence_passed,
        promotion_certificates,
        rejected_candidate_metrics,
        verified_split_runs,
        reference_confirmed_accepts,
        reference_unconfirmed_accepts,
        critical_invariant_false_accepts,
        holdout_min_agreement_rate,
        holdout_min_agreement_required: MIN_HOLDOUT_AGREEMENT,
        useful_decision_rate_ratio_min: if useful_decision_rate_ratio_min.is_finite() {
            useful_decision_rate_ratio_min
        } else {
            0.0
        },
        useful_decision_rate_ratio_required: MIN_USEFUL_DECISION_RATE_RATIO,
        audit_selected: audit.selected_ids.len(),
        audit_population: audit.population,
        audit_false_negatives: audit.false_negatives,
        continuity_checkpoints_matched: continuity.matched,
        continuity_checkpoints_total: continuity.checkpoints,
        all_passed,
    };
    if !all_passed {
        gate_failures.sort();
        gate_failures.dedup();
        return Err(StudyError::CheckFailed(format!(
            "synthetic study gates failed: {}",
            gate_failures.join("; ")
        )));
    }

    let mut study = StudyResult {
        catalogs,
        splits,
        predeclaration,
        screening,
        qualification,
        registry_checks,
        audit,
        holdout: holdout_rows,
        evidence,
        continuity,
        divergence,
        gates,
        digest: String::new(),
    };
    let body = study_body_json(&study)?;
    study.digest = fnv1a64_digest(body.as_bytes());
    Ok(study)
}

fn write_fixed(writer: &mut JsonWriter, value: f64) -> Result<(), StudyError> {
    writer.fixed(value, CANONICAL_DECIMAL_PLACES)?;
    Ok(())
}

fn write_fixed_opt(writer: &mut JsonWriter, value: Option<f64>) -> Result<(), StudyError> {
    match value {
        Some(value) => write_fixed(writer, value),
        None => {
            writer.null()?;
            Ok(())
        }
    }
}

fn rate_with_interval(
    successes: usize,
    trials: usize,
    confidence: f64,
) -> Result<(Option<f64>, Option<Interval>), StudyError> {
    if trials == 0 {
        return Ok((None, None));
    }
    let interval = wilson_interval(successes as u64, trials as u64, confidence)?;
    Ok((Some(successes as f64 / trials as f64), Some(interval)))
}

fn write_interval(writer: &mut JsonWriter, interval: Interval) -> Result<(), StudyError> {
    writer.begin_object()?;
    writer.key("lower")?;
    write_fixed(writer, interval.lower)?;
    writer.key("upper")?;
    write_fixed(writer, interval.upper)?;
    writer.end_object()?;
    Ok(())
}

fn write_opt_interval(
    writer: &mut JsonWriter,
    interval: Option<Interval>,
) -> Result<(), StudyError> {
    match interval {
        Some(interval) => write_interval(writer, interval),
        None => {
            writer.null()?;
            Ok(())
        }
    }
}

fn write_rate_with_interval(
    writer: &mut JsonWriter,
    rate_key: &str,
    interval_key: &str,
    rate: Option<f64>,
    interval: Option<Interval>,
) -> Result<(), StudyError> {
    writer.key(rate_key)?;
    write_fixed_opt(writer, rate)?;
    writer.key(interval_key)?;
    write_opt_interval(writer, interval)
}

fn write_string_array(writer: &mut JsonWriter, values: &[String]) -> Result<(), StudyError> {
    writer.begin_array()?;
    for value in values {
        writer.string(value)?;
    }
    writer.end_array()?;
    Ok(())
}

fn write_str_array(writer: &mut JsonWriter, values: &[&str]) -> Result<(), StudyError> {
    writer.begin_array()?;
    for value in values {
        writer.string(value)?;
    }
    writer.end_array()?;
    Ok(())
}

fn write_opt_string(writer: &mut JsonWriter, value: Option<&str>) -> Result<(), StudyError> {
    match value {
        Some(value) => writer.string(value)?,
        None => writer.null()?,
    }
    Ok(())
}

fn write_predeclaration_body(
    writer: &mut JsonWriter,
    predeclaration: &PredeclarationSummary,
) -> Result<(), StudyError> {
    writer.key("schema")?;
    writer.string(predeclaration.schema)?;
    writer.key("catalogs")?;
    writer.begin_array()?;
    for catalog in &predeclaration.catalogs {
        writer.begin_object()?;
        writer.key("class")?;
        writer.string(catalog.class)?;
        writer.key("digest")?;
        writer.string(&catalog.digest)?;
        writer.end_object()?;
    }
    writer.end_array()?;
    writer.key("metrics")?;
    writer.begin_array()?;
    for declaration in &predeclaration.metrics {
        writer.begin_object()?;
        writer.key("class")?;
        writer.string(declaration.class)?;
        writer.key("metric")?;
        writer.string(declaration.metric)?;
        writer.key("fidelity_class")?;
        writer.string(declaration.fidelity_class)?;
        writer.key("direction")?;
        writer.string(declaration.direction)?;
        writer.key("threshold")?;
        writer.i64(declaration.threshold)?;
        writer.key("band")?;
        writer.i64(declaration.band)?;
        writer.key("interval_half_width")?;
        write_fixed(writer, declaration.interval_half_width)?;
        writer.end_object()?;
    }
    writer.end_array()?;
    writer.key("thresholds")?;
    writer.begin_object()?;
    writer.key("max_effect_size_error")?;
    write_fixed(writer, predeclaration.thresholds.max_effect_size_error)?;
    writer.key("min_sign_agreement")?;
    write_fixed(writer, predeclaration.thresholds.min_sign_agreement)?;
    writer.key("max_false_acceptance_rate")?;
    write_fixed(writer, predeclaration.thresholds.max_false_acceptance_rate)?;
    writer.key("max_false_rejection_rate")?;
    write_fixed(writer, predeclaration.thresholds.max_false_rejection_rate)?;
    writer.key("min_interval_coverage")?;
    write_fixed(writer, predeclaration.thresholds.min_interval_coverage)?;
    writer.key("min_decision_utility_ratio")?;
    write_fixed(writer, predeclaration.thresholds.min_decision_utility_ratio)?;
    writer.key("max_cpu_cost_ratio")?;
    write_fixed(writer, predeclaration.thresholds.max_cpu_cost_ratio)?;
    writer.key("max_action_cost_ratio")?;
    write_fixed(writer, predeclaration.thresholds.max_action_cost_ratio)?;
    writer.key("max_missing_fraction")?;
    write_fixed(writer, predeclaration.thresholds.max_missing_fraction)?;
    writer.end_object()?;
    writer.key("utility_weights")?;
    writer.begin_object()?;
    writer.key("true_accept")?;
    write_fixed(writer, predeclaration.weights.true_accept)?;
    writer.key("true_reject")?;
    write_fixed(writer, predeclaration.weights.true_reject)?;
    writer.key("false_accept")?;
    write_fixed(writer, predeclaration.weights.false_accept)?;
    writer.key("false_reject")?;
    write_fixed(writer, predeclaration.weights.false_reject)?;
    writer.end_object()?;
    writer.key("min_holdout_agreement")?;
    write_fixed(writer, predeclaration.min_holdout_agreement)?;
    writer.key("min_useful_decision_rate_ratio")?;
    write_fixed(writer, predeclaration.min_useful_decision_rate_ratio)?;
    writer.key("audit_rate")?;
    write_fixed(writer, predeclaration.audit_rate)?;
    writer.key("audit_seed")?;
    writer.u64(predeclaration.audit_seed)?;
    writer.key("audit_confidence")?;
    write_fixed(writer, predeclaration.audit_confidence)?;
    writer.key("error_rate_confidence")?;
    write_fixed(writer, predeclaration.error_rate_confidence)?;
    Ok(())
}

/// Serializes the canonical predeclaration body (excluding the digest field).
///
/// # Errors
///
/// Returns [`StudyError::Json`] when canonical serialization fails.
pub fn predeclaration_body_json(
    predeclaration: &PredeclarationSummary,
) -> Result<String, StudyError> {
    let mut writer = JsonWriter::new();
    writer.begin_object()?;
    write_predeclaration_body(&mut writer, predeclaration)?;
    writer.end_object()?;
    writer.finish().map_err(StudyError::Json)
}

fn write_study_fields(writer: &mut JsonWriter, study: &StudyResult) -> Result<(), StudyError> {
    writer.key("schema")?;
    writer.string(STUDY_SCHEMA)?;

    writer.key("catalogs")?;
    writer.begin_array()?;
    for catalog in &study.catalogs {
        writer.begin_object()?;
        writer.key("class")?;
        writer.string(catalog.class)?;
        writer.key("digest")?;
        writer.string(&catalog.digest)?;
        writer.end_object()?;
    }
    writer.end_array()?;

    writer.key("splits")?;
    writer.begin_array()?;
    for split in &study.splits {
        writer.begin_object()?;
        writer.key("class")?;
        writer.string(split.class)?;
        writer.key("model")?;
        writer.string(split.model)?;
        writer.key("role")?;
        writer.string(split.role.as_str())?;
        writer.key("pairs")?;
        writer.u64(split.pairs as u64)?;
        writer.key("runs")?;
        writer.u64(split.runs as u64)?;
        writer.key("runs_verified_exact")?;
        writer.bool(split.runs_verified_exact)?;
        writer.key("manifest_semantic_digest")?;
        writer.string(&split.manifest_semantic_digest)?;
        writer.key("manifest_full_digest")?;
        writer.string(&split.manifest_full_digest)?;
        writer.key("report_semantic_digest")?;
        writer.string(&split.report_semantic_digest)?;
        writer.key("report_full_digest")?;
        writer.string(&split.report_full_digest)?;
        writer.end_object()?;
    }
    writer.end_array()?;

    writer.key("predeclaration")?;
    writer.begin_object()?;
    write_predeclaration_body(writer, &study.predeclaration)?;
    writer.key("digest")?;
    writer.string(&study.predeclaration.digest)?;
    writer.end_object()?;

    writer.key("screening")?;
    writer.begin_array()?;
    for row in &study.screening {
        writer.begin_object()?;
        writer.key("class")?;
        writer.string(row.class)?;
        writer.key("model")?;
        writer.string(row.model)?;
        writer.key("metric")?;
        writer.string(row.metric)?;
        writer.key("promoted")?;
        writer.bool(row.promoted)?;
        writer.key("rejection_reasons")?;
        write_string_array(writer, &row.rejection_reasons)?;
        writer.end_object()?;
    }
    writer.end_array()?;

    writer.key("qualification")?;
    writer.begin_array()?;
    for row in &study.qualification {
        writer.begin_object()?;
        writer.key("class")?;
        writer.string(row.class)?;
        writer.key("model")?;
        writer.string(row.model)?;
        writer.key("metric")?;
        writer.string(row.metric)?;
        writer.key("metric_class")?;
        writer.string(row.metric_class)?;
        writer.key("promoted")?;
        writer.bool(row.promoted)?;
        writer.key("rejection_reasons")?;
        write_string_array(writer, &row.rejection_reasons)?;
        writer.key("declared_pairs")?;
        writer.u64(row.declared_pairs as u64)?;
        writer.key("usable_pairs")?;
        writer.u64(row.usable_pairs as u64)?;
        writer.key("mean_reference")?;
        write_fixed(writer, row.mean_reference)?;
        writer.key("mean_candidate")?;
        write_fixed(writer, row.mean_candidate)?;
        writer.key("effect_size_error")?;
        write_fixed(writer, row.effect_size_error)?;
        writer.key("sign_agreement")?;
        write_fixed(writer, row.sign_agreement)?;
        writer.key("true_accept")?;
        writer.u64(row.true_accept as u64)?;
        writer.key("true_reject")?;
        writer.u64(row.true_reject as u64)?;
        writer.key("false_accept")?;
        writer.u64(row.false_accept as u64)?;
        writer.key("false_reject")?;
        writer.u64(row.false_reject as u64)?;
        writer.key("reference_accepts")?;
        writer.u64(row.reference_accepts as u64)?;
        writer.key("reference_rejects")?;
        writer.u64(row.reference_rejects as u64)?;
        write_rate_with_interval(
            writer,
            "false_acceptance_rate",
            "false_acceptance_interval",
            row.false_acceptance_rate,
            row.false_acceptance_interval,
        )?;
        write_rate_with_interval(
            writer,
            "false_rejection_rate",
            "false_rejection_interval",
            row.false_rejection_rate,
            row.false_rejection_interval,
        )?;
        writer.key("interval_coverage")?;
        write_fixed_opt(writer, row.interval_coverage)?;
        writer.key("utility_ratio")?;
        write_fixed(writer, row.utility_ratio)?;
        writer.key("declared_cpu_ratio")?;
        write_fixed_opt(writer, row.declared_cpu_ratio)?;
        writer.key("declared_action_ratio")?;
        write_fixed_opt(writer, row.declared_action_ratio)?;
        writer.key("reference_declared_decisions_per_cpu_hour")?;
        write_fixed(writer, row.reference_declared_decisions_per_cpu_hour)?;
        writer.key("candidate_declared_decisions_per_cpu_hour")?;
        write_fixed(writer, row.candidate_declared_decisions_per_cpu_hour)?;
        writer.key("candidate_useful_decisions_per_cpu_hour")?;
        write_fixed(writer, row.candidate_useful_decisions_per_cpu_hour)?;
        writer.key("useful_decision_rate_ratio")?;
        write_fixed(writer, row.useful_decision_rate_ratio)?;
        writer.key("useful_decision_gate_passed")?;
        writer.bool(row.useful_decision_gate_passed)?;
        writer.key("certificate_digest")?;
        write_opt_string(writer, row.certificate_digest.as_deref())?;
        writer.key("certificate_verified")?;
        writer.bool(row.certificate_verified)?;
        writer.key("registry_certified")?;
        writer.bool(row.registry_certified)?;
        writer.key("stale_thresholds_fallback")?;
        writer.bool(row.stale_thresholds_fallback)?;
        writer.key("evidence_qualified")?;
        match row.evidence_qualified {
            Some(value) => writer.bool(value)?,
            None => writer.null()?,
        }
        writer.key("evidence_report_digest")?;
        write_opt_string(writer, row.evidence_report_digest.as_deref())?;
        writer.key("evidence_source_class")?;
        write_opt_string(writer, row.evidence_source_class)?;
        writer.end_object()?;
    }
    writer.end_array()?;

    writer.key("registry_checks")?;
    writer.begin_array()?;
    for checks in &study.registry_checks {
        writer.begin_object()?;
        writer.key("class")?;
        writer.string(checks.class)?;
        writer.key("promoted_rows")?;
        writer.u64(checks.promoted_rows as u64)?;
        writer.key("verified_rows")?;
        writer.u64(checks.verified_rows as u64)?;
        writer.key("registry_certified_rows")?;
        writer.u64(checks.registry_certified_rows as u64)?;
        writer.key("stale_thresholds_fallback")?;
        writer.bool(checks.stale_thresholds_fallback)?;
        writer.key("changed_ruleset_fallback")?;
        writer.bool(checks.changed_ruleset_fallback)?;
        writer.key("unknown_metric_fallback")?;
        writer.bool(checks.unknown_metric_fallback)?;
        writer.key("rejected_candidate_fallback")?;
        writer.bool(checks.rejected_candidate_fallback)?;
        writer.key("rejected_candidate_reason")?;
        writer.string(&checks.rejected_candidate_reason)?;
        writer.end_object()?;
    }
    writer.end_array()?;

    writer.key("audit")?;
    writer.begin_object()?;
    writer.key("population")?;
    writer.u64(study.audit.population as u64)?;
    writer.key("rate")?;
    write_fixed(writer, study.audit.rate)?;
    writer.key("seed")?;
    writer.u64(study.audit.seed)?;
    writer.key("confidence")?;
    write_fixed(writer, study.audit.confidence)?;
    writer.key("selected_ids")?;
    write_string_array(writer, &study.audit.selected_ids)?;
    writer.key("false_negatives")?;
    writer.u64(study.audit.false_negatives as u64)?;
    writer.key("confirmed_rejections")?;
    writer.u64(study.audit.confirmed_rejections as u64)?;
    writer.key("false_negative_rate")?;
    write_fixed(writer, study.audit.false_negative_rate)?;
    writer.key("interval_lower")?;
    write_fixed(writer, study.audit.interval_lower)?;
    writer.key("interval_upper")?;
    write_fixed(writer, study.audit.interval_upper)?;
    writer.key("unaudited")?;
    writer.u64(study.audit.unaudited as u64)?;
    writer.key("is_clean")?;
    writer.bool(study.audit.is_clean)?;
    writer.key("record_digest")?;
    writer.string(&study.audit.record_digest)?;
    writer.end_object()?;

    writer.key("holdout")?;
    writer.begin_array()?;
    for row in &study.holdout {
        writer.begin_object()?;
        writer.key("class")?;
        writer.string(row.class)?;
        writer.key("model")?;
        writer.string(row.model)?;
        writer.key("metric")?;
        writer.string(row.metric)?;
        writer.key("metric_class")?;
        writer.string(row.metric_class)?;
        writer.key("certified")?;
        writer.bool(row.certified)?;
        writer.key("deterministic_pairs")?;
        writer.u64(row.deterministic_pairs as u64)?;
        writer.key("indeterminate_pairs")?;
        writer.u64(row.indeterminate_pairs as u64)?;
        writer.key("agree")?;
        writer.u64(row.agree as u64)?;
        writer.key("false_accept")?;
        writer.u64(row.false_accept as u64)?;
        writer.key("false_reject")?;
        writer.u64(row.false_reject as u64)?;
        writer.key("reference_accepts")?;
        writer.u64(row.reference_accepts as u64)?;
        writer.key("reference_rejects")?;
        writer.u64(row.reference_rejects as u64)?;
        write_rate_with_interval(
            writer,
            "false_acceptance_rate",
            "false_acceptance_interval",
            row.false_acceptance_rate,
            row.false_acceptance_interval,
        )?;
        write_rate_with_interval(
            writer,
            "false_rejection_rate",
            "false_rejection_interval",
            row.false_rejection_rate,
            row.false_rejection_interval,
        )?;
        writer.key("agreement_rate")?;
        write_fixed_opt(writer, row.agreement_rate)?;
        writer.key("gate_passed")?;
        writer.bool(row.gate_passed)?;
        writer.key("critical_invariant_false_accept")?;
        writer.bool(row.critical_invariant_false_accept)?;
        writer.end_object()?;
    }
    writer.end_array()?;

    writer.key("evidence")?;
    writer.begin_object()?;
    writer.key("certificates_total")?;
    writer.u64(study.evidence.certificates_total as u64)?;
    writer.key("certificates_qualified")?;
    writer.u64(study.evidence.certificates_qualified as u64)?;
    writer.key("certificates_all_synthetic")?;
    writer.bool(study.evidence.certificates_all_synthetic)?;
    writer.key("claim_qualified")?;
    writer.bool(study.evidence.claim_qualified)?;
    writer.key("claim_grade")?;
    writer.string(&study.evidence.claim_grade)?;
    writer.key("claim_report_digest")?;
    writer.string(&study.evidence.claim_report_digest)?;
    writer.key("refused_claim_qualified")?;
    writer.bool(study.evidence.refused_claim_qualified)?;
    writer.key("refused_claim_reason")?;
    writer.string(&study.evidence.refused_claim_reason)?;
    writer.key("refused_report_digest")?;
    writer.string(&study.evidence.refused_report_digest)?;
    writer.end_object()?;

    writer.key("continuity")?;
    writer.begin_object()?;
    writer.key("seeds")?;
    writer.u64(study.continuity.seeds as u64)?;
    writer.key("runs")?;
    writer.u64(study.continuity.runs as u64)?;
    writer.key("checkpoints")?;
    writer.u64(study.continuity.checkpoints as u64)?;
    writer.key("matched")?;
    writer.u64(study.continuity.matched as u64)?;
    writer.key("tail_matched")?;
    writer.bool(study.continuity.tail_matched)?;
    writer.key("final_envelope_digest")?;
    writer.string(&study.continuity.final_envelope_digest)?;
    writer.end_object()?;

    writer.key("divergence")?;
    writer.begin_object()?;
    writer.key("checkpoint")?;
    writer.u64(study.divergence.checkpoint as u64)?;
    writer.key("labels")?;
    write_str_array(writer, &study.divergence.labels)?;
    writer.key("detail_kinds")?;
    write_str_array(writer, &study.divergence.detail_kinds)?;
    writer.end_object()?;

    writer.key("gates")?;
    writer.begin_object()?;
    writer.key("split_reports_verified")?;
    writer.bool(study.gates.split_reports_verified)?;
    writer.key("reference_confirmation_passed")?;
    writer.bool(study.gates.reference_confirmation_passed)?;
    writer.key("critical_invariants_passed")?;
    writer.bool(study.gates.critical_invariants_passed)?;
    writer.key("holdout_agreement_passed")?;
    writer.bool(study.gates.holdout_agreement_passed)?;
    writer.key("useful_decision_rate_passed")?;
    writer.bool(study.gates.useful_decision_rate_passed)?;
    writer.key("audit_rate_passed")?;
    writer.bool(study.gates.audit_rate_passed)?;
    writer.key("continuity_passed")?;
    writer.bool(study.gates.continuity_passed)?;
    writer.key("evidence_passed")?;
    writer.bool(study.gates.evidence_passed)?;
    writer.key("promotion_certificates")?;
    writer.u64(study.gates.promotion_certificates as u64)?;
    writer.key("rejected_candidate_metrics")?;
    writer.u64(study.gates.rejected_candidate_metrics as u64)?;
    writer.key("verified_split_runs")?;
    writer.u64(study.gates.verified_split_runs as u64)?;
    writer.key("reference_confirmed_accepts")?;
    writer.u64(study.gates.reference_confirmed_accepts as u64)?;
    writer.key("reference_unconfirmed_accepts")?;
    writer.u64(study.gates.reference_unconfirmed_accepts as u64)?;
    writer.key("critical_invariant_false_accepts")?;
    writer.u64(study.gates.critical_invariant_false_accepts as u64)?;
    writer.key("holdout_min_agreement_rate")?;
    write_fixed(writer, study.gates.holdout_min_agreement_rate)?;
    writer.key("holdout_min_agreement_required")?;
    write_fixed(writer, study.gates.holdout_min_agreement_required)?;
    writer.key("useful_decision_rate_ratio_min")?;
    write_fixed(writer, study.gates.useful_decision_rate_ratio_min)?;
    writer.key("useful_decision_rate_ratio_required")?;
    write_fixed(writer, study.gates.useful_decision_rate_ratio_required)?;
    writer.key("audit_selected")?;
    writer.u64(study.gates.audit_selected as u64)?;
    writer.key("audit_population")?;
    writer.u64(study.gates.audit_population as u64)?;
    writer.key("audit_false_negatives")?;
    writer.u64(study.gates.audit_false_negatives as u64)?;
    writer.key("continuity_checkpoints_matched")?;
    writer.u64(study.gates.continuity_checkpoints_matched as u64)?;
    writer.key("continuity_checkpoints_total")?;
    writer.u64(study.gates.continuity_checkpoints_total as u64)?;
    writer.key("all_passed")?;
    writer.bool(study.gates.all_passed)?;
    writer.end_object()?;
    Ok(())
}

/// Serializes the canonical study body (excluding the study digest field).
///
/// # Errors
///
/// Returns [`StudyError::Json`] when canonical serialization fails.
pub fn study_body_json(study: &StudyResult) -> Result<String, StudyError> {
    let mut writer = JsonWriter::new();
    writer.begin_object()?;
    write_study_fields(&mut writer, study)?;
    writer.end_object()?;
    writer.finish().map_err(StudyError::Json)
}

/// Serializes the study to canonical deterministic JSON with its digest.
///
/// # Errors
///
/// Returns [`StudyError::Json`] when canonical serialization fails.
pub fn study_json(study: &StudyResult) -> Result<String, StudyError> {
    let mut writer = JsonWriter::new();
    writer.begin_object()?;
    write_study_fields(&mut writer, study)?;
    writer.key("study_digest")?;
    writer.string(&study.digest)?;
    writer.end_object()?;
    writer.finish().map_err(StudyError::Json)
}
