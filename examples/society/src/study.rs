//! End-to-end synthetic society study.
//!
//! The study drives the same invented society through every landed simlib
//! layer: sealed split validation and deterministic execution with
//! `sim-experiment`, paired reference-versus-candidate fidelity qualification
//! and audit sampling with `sim-fidelity`, replay continuity and first
//! divergence with `sim-replay`, and explicit evidence qualification and
//! coverage reporting with `sim-evidence`.
//!
//! Nothing here is game data, donor material or an external parity claim.
//! Every digest is a deterministic identity checksum.

use std::collections::BTreeMap;

use sim_evidence::model::{
    Claim, ClaimId, CoverageRecord, Digest as EvidenceDigest, EvidenceBundle, EvidenceRecord,
    FixtureIdentity, RuleId, SCHEMA_VERSION as EVIDENCE_SCHEMA_VERSION, SourceClass,
    ValidationStatus,
};
use sim_evidence::qualify::{QualificationPolicy, QualificationReport};
use sim_evidence::report::{GradeFilter, render_coverage_report};
use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, JsonWriter, fnv1a64_digest};
use sim_experiment::executor::{ExecutionOptions, World, WorldOutcome, WorldTask};
use sim_experiment::manifest::{
    ArmRole, EngineIdentity, ExperimentManifest, MetricDirection, ResourceUsage, RulesetIdentity,
    SeedPair, SplitRole,
};
use sim_experiment::report::{ExperimentReport, run_experiment};
use sim_experiment::split::SplitCatalog;
use sim_experiment::stats::Interval;
use sim_fidelity::{
    ArmObservation, AuditFinding, AuditVerdict, CertificateKey, CertificateRegistry, Decision,
    EvaluationTarget, FidelityError, Horizon, InterventionClass, MetricClass, MetricIdentity,
    PairedRecord, Profile, PromotionOutcome, PromotionPolicy, ReferenceFallbackReason,
    RejectionReason, ScenarioPopulation, ScreenedOutCandidate, SplitBinding, SplitIdentity,
    Thresholds, UtilityWeights, evaluate, finalize_audit, sample_audit,
};
use sim_replay::{CheckpointComparison, ReplayEquivalence, compare_checkpoints};

use crate::SocietyError;
use crate::checkpoint::{
    CHECKPOINT_STRIDE, CONTINUITY_CHECKPOINTS, ContinuityProbe, ContinuitySummary, SocietyConsumer,
    replay_config, verify_continuity,
};
use crate::manifests::{
    ENGINE_NAME, ENGINE_VERSION, INTERVENTION_ARM_ID, MEAN_WELLBEING_METRIC, RULESET_NAME,
    RULESET_VERSION, manifest, split_catalog,
};
use crate::model::{
    HORIZON_SEASONS, MEAN_WELLBEING_DECISION, Policy, advance_season, initial_state, run_cohort,
    run_flat_estimate, run_reference,
};

/// Schema identifier of the canonical study JSON document.
pub const STUDY_SCHEMA: &str = "society.synthetic.study/1";

/// Machine label recorded in synthetic execution receipts.
pub const RECEIPT_MACHINE: &str = "society-offline-synthetic";

/// Seed of the replay continuity proof.
pub const CONTINUITY_SEED: u64 = 3301;

/// Seed of the first-divergence demonstration.
pub const DIVERGENCE_SEED: u64 = 3401;

/// Number of checkpoints in the first-divergence demonstration.
pub const DIVERGENCE_CHECKPOINTS: usize = 4;

/// Checkpoint index deliberately perturbed in the divergence demonstration.
pub const DIVERGENCE_INDEX: usize = 2;

/// Half-width of the candidate interval in the society fidelity study.
pub const CANDIDATE_INTERVAL_HALF_WIDTH: f64 = 25.0;

/// Half-width of the deliberately misleading flat estimate's interval.
pub const FLAT_INTERVAL_HALF_WIDTH: f64 = 12.0;

/// Number of synthetic screened-out candidates in the audit pool.
pub const AUDIT_POPULATION: usize = 12;

/// Requested audit sampling rate.
pub const AUDIT_RATE: f64 = 0.25;

/// Seed of the deterministic audit sampling draw.
pub const AUDIT_SEED: u64 = 9_001;

/// Confidence level of the audit false-negative interval.
pub const AUDIT_CONFIDENCE: f64 = 0.95;

/// Rule identifier declared by the synthetic replay claim.
pub const REPLAY_RULE: &str = "society.replay-continuity";

/// Claim identifier of the qualified synthetic replay claim.
pub const REPLAY_CLAIM_ID: &str = "society-replay-continuity";

/// Claim identifier of the deliberately refused evidence claim.
pub const REFUSED_CLAIM_ID: &str = "society-refused-evidence";

/// Deterministic reference world driving the synthetic population.
#[derive(Debug, Clone, Copy, Default)]
pub struct SocietyWorld;

impl World for SocietyWorld {
    fn run(&self, _manifest: &ExperimentManifest, task: &WorldTask) -> WorldOutcome {
        let policy = match task.arm {
            ArmRole::Control => Policy::Baseline,
            ArmRole::Intervention => Policy::MutualAid,
        };
        let outcome = run_reference(task.seed(), policy, HORIZON_SEASONS);
        let mut metrics = BTreeMap::new();
        metrics.insert(String::from(MEAN_WELLBEING_METRIC), outcome.mean_wellbeing);
        metrics.insert(
            String::from(crate::manifests::DESTITUTE_METRIC),
            outcome.destitute as f64,
        );
        let usage = ResourceUsage {
            cpu_millis: outcome.actions,
            actions: outcome.actions,
        };
        WorldOutcome::completed(metrics, usage)
    }
}

/// Compact deterministic summary of one experiment metric.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricSummary {
    /// Metric name.
    pub name: String,
    /// Analysis status code.
    pub status: String,
    /// Decision status code.
    pub decision: String,
    /// Valid pairs included in the analysis.
    pub pairs_valid: usize,
    /// Total declared seed pairs.
    pub pairs_total: usize,
    /// Control mean among valid pairs.
    pub control_mean: Option<f64>,
    /// Intervention mean among valid pairs.
    pub intervention_mean: Option<f64>,
    /// Raw paired mean difference.
    pub mean_difference: Option<f64>,
    /// Direction-oriented difference.
    pub oriented_difference: Option<f64>,
    /// Direction-oriented bootstrap interval.
    pub oriented_interval: Option<Interval>,
}

/// Summary of one split evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitSummary {
    /// Evaluated split role.
    pub role: SplitRole,
    /// Manifest semantic digest (excludes environment and provenance).
    pub manifest_semantic_digest: String,
    /// Manifest full digest.
    pub manifest_full_digest: String,
    /// Report semantic digest (excludes execution receipts).
    pub report_semantic_digest: String,
    /// Report full digest (includes execution receipts).
    pub report_full_digest: String,
    /// Per-metric summaries in canonical name order.
    pub metrics: Vec<MetricSummary>,
}

/// Determinism evidence comparing serial and bounded-parallel execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerDeterminism {
    /// Semantic report digest under serial execution.
    pub serial_semantic_digest: String,
    /// Semantic report digest under a bounded two-worker execution.
    pub bounded_semantic_digest: String,
    /// Configured workers recorded in the bounded receipt.
    pub bounded_configured_workers: usize,
    /// Executed workers recorded in the bounded receipt.
    pub bounded_executed_workers: usize,
    /// Whether both semantic report digests agree.
    pub semantic_equal: bool,
    /// Whether both canonical run outcome sequences agree.
    pub runs_equal: bool,
    /// Whether the full report digests differ only through receipt metadata.
    pub full_digests_differ: bool,
}

/// Summary of the fidelity evaluation, certificate and fallback evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct FidelitySummary {
    /// Reference mean of the evaluated metric on the qualification split.
    pub reference_mean: f64,
    /// Cohort candidate mean of the evaluated metric.
    pub cohort_mean: f64,
    /// Cohort mean paired difference (`candidate - reference`).
    pub cohort_mean_difference: f64,
    /// Cohort standardized paired effect size error.
    pub cohort_effect_size_error: f64,
    /// Cohort sign agreement rate.
    pub cohort_sign_agreement: f64,
    /// Cohort interval coverage rate.
    pub cohort_interval_coverage: Option<f64>,
    /// Cohort decision utility ratio.
    pub cohort_decision_utility_ratio: Option<f64>,
    /// Cohort CPU cost ratio.
    pub cohort_cpu_cost_ratio: Option<f64>,
    /// Cohort action cost ratio.
    pub cohort_action_cost_ratio: Option<f64>,
    /// Whether the cohort candidate was promoted.
    pub cohort_promoted: bool,
    /// Rejection reasons for the cohort candidate, when rejected.
    pub cohort_rejection_reasons: Vec<String>,
    /// Digest of the issued certificate, when promoted.
    pub certificate_digest: Option<String>,
    /// Whether the issued certificate verified against its own key and
    /// thresholds.
    pub certificate_verified: bool,
    /// Whether the registry certified the current key.
    pub registry_certified: bool,
    /// Whether a changed threshold forced explicit reference fallback.
    pub stale_thresholds_fallback: bool,
    /// Whether an unknown metric forced explicit reference fallback.
    pub unknown_metric_fallback: bool,
    /// Whether the deliberately misleading flat estimate was promoted.
    pub flat_promoted: bool,
    /// Rejection reasons for the flat estimate.
    pub flat_rejection_reasons: Vec<String>,
    /// Whether the certificate's evidence report qualified.
    pub certificate_evidence_qualified: bool,
    /// Digest of the rendered certificate evidence coverage report.
    pub certificate_evidence_report_digest: String,
}

/// Summary of the deterministic audit sampling.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditSummary {
    /// Selected candidate identifiers in canonical order.
    pub selected_ids: Vec<String>,
    /// Number of audited false negatives.
    pub false_negatives: usize,
    /// Number of confirmed rejections.
    pub confirmed_rejections: usize,
    /// Observed false-negative rate.
    pub false_negative_rate: f64,
    /// Lower Wilson bound on the false-negative rate.
    pub interval_lower: f64,
    /// Upper Wilson bound on the false-negative rate.
    pub interval_upper: f64,
    /// Number of unselected candidates left unaudited.
    pub unaudited: usize,
    /// Whether the audit found no false negative.
    pub is_clean: bool,
    /// Digest of the canonical audit record JSON.
    pub record_digest: String,
}

/// Summary of the evidence qualification reports.
#[derive(Debug, Clone, PartialEq)]
pub struct EvidenceSummary {
    /// Whether the certificate evidence report qualified.
    pub certificate_qualified: bool,
    /// Digest of the rendered certificate coverage report.
    pub certificate_report_digest: String,
    /// Whether the synthetic replay claim qualified.
    pub claim_qualified: bool,
    /// Explicit grade of the qualified synthetic replay claim.
    pub claim_grade: String,
    /// Digest of the rendered replay claim coverage report.
    pub claim_report_digest: String,
    /// Whether the deliberately refused claim qualified.
    pub refused_claim_qualified: bool,
    /// Explicit refusal reason rendered for the refused claim.
    pub refused_claim_reason: String,
    /// Digest of the rendered refused coverage report.
    pub refused_report_digest: String,
}

/// Summary of the first-divergence demonstration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DivergenceSummary {
    /// Zero-based index of the first diverging checkpoint.
    pub checkpoint: usize,
    /// Subsystem labels reported by the probe.
    pub labels: Vec<&'static str>,
    /// Divergence detail kinds in stable order.
    pub detail_kinds: Vec<&'static str>,
}

/// Complete deterministic result of the synthetic society study.
#[derive(Debug, Clone, PartialEq)]
pub struct StudyResult {
    /// Digest of the sealed synthetic split catalog.
    pub catalog_digest: String,
    /// Experiment summaries for every split role.
    pub splits: Vec<SplitSummary>,
    /// Serial versus bounded-parallel determinism evidence.
    pub determinism: WorkerDeterminism,
    /// Fidelity evaluation and certificate evidence.
    pub fidelity: FidelitySummary,
    /// Audit sampling summary.
    pub audit: AuditSummary,
    /// Evidence qualification summary.
    pub evidence: EvidenceSummary,
    /// Replay continuity summary.
    pub continuity: ContinuitySummary,
    /// First-divergence demonstration.
    pub divergence: DivergenceSummary,
}

/// Builds the synthetic utility weights declared before evaluation.
#[must_use]
pub fn weights() -> UtilityWeights {
    UtilityWeights {
        true_accept: 1.0,
        true_reject: 1.0,
        false_accept: -5.0,
        false_reject: -1.0,
    }
}

/// Builds the predeclared fidelity thresholds for the society study.
#[must_use]
pub fn thresholds() -> Thresholds {
    Thresholds {
        max_effect_size_error: 0.35,
        min_sign_agreement: 0.8,
        max_false_acceptance_rate: 0.2,
        max_false_rejection_rate: 0.2,
        min_interval_coverage: 0.8,
        min_decision_utility_ratio: 0.9,
        max_cpu_cost_ratio: 0.6,
        max_action_cost_ratio: 0.6,
        max_missing_fraction: 0.0,
        utility: weights(),
    }
}

/// Returns the engine identity used by fidelity keys.
#[must_use]
pub fn engine_identity() -> EngineIdentity {
    EngineIdentity {
        name: String::from(ENGINE_NAME),
        version: String::from(ENGINE_VERSION),
    }
}

/// Returns the ruleset identity used by fidelity keys.
#[must_use]
pub fn ruleset_identity() -> RulesetIdentity {
    RulesetIdentity {
        name: String::from(RULESET_NAME),
        version: String::from(RULESET_VERSION),
    }
}

/// Returns the production adaptive profile of the cohort candidate.
///
/// # Errors
///
/// Returns an explicit fidelity error for an invalid profile token.
pub fn profile() -> Result<Profile, FidelityError> {
    Profile::production_adaptive("society-cohort-3")
}

/// Returns the mean-wellbeing metric identity.
///
/// # Errors
///
/// Returns an explicit fidelity error for an invalid metric token.
pub fn metric_identity() -> Result<MetricIdentity, FidelityError> {
    MetricIdentity::new(
        MEAN_WELLBEING_METRIC,
        MetricClass::DecisionSupport,
        MetricDirection::HigherIsBetter,
    )
}

/// Returns the study horizon in simulation steps.
///
/// # Errors
///
/// Returns an explicit fidelity error for a non-positive horizon.
pub fn horizon() -> Result<Horizon, FidelityError> {
    Horizon::new(u64::from(HORIZON_SEASONS))
}

/// Returns the frozen scenario population token.
///
/// # Errors
///
/// Returns an explicit fidelity error for an invalid token.
pub fn population() -> Result<ScenarioPopulation, FidelityError> {
    ScenarioPopulation::new("society-households-48")
}

/// Returns the intervention class token.
///
/// # Errors
///
/// Returns an explicit fidelity error for an invalid token.
pub fn intervention_class() -> Result<InterventionClass, FidelityError> {
    InterventionClass::new(INTERVENTION_ARM_ID)
}

/// Builds the certificate key for the synthetic qualification split.
///
/// # Errors
///
/// Returns an explicit fidelity error when an identity token is rejected.
pub fn certificate_key(catalog: &SplitCatalog) -> Result<CertificateKey, FidelityError> {
    CertificateKey::new(
        engine_identity(),
        ruleset_identity(),
        profile()?,
        population()?,
        horizon()?,
        metric_identity()?,
        intervention_class()?,
        SplitIdentity::new(catalog.name(), catalog.version())?,
    )
}

/// Builds the evaluation target for the society metric and horizon.
///
/// # Errors
///
/// Returns an explicit fidelity error for an invalid metric or horizon.
pub fn evaluation_target() -> Result<EvaluationTarget, FidelityError> {
    Ok(EvaluationTarget {
        metric: metric_identity()?,
        horizon: horizon()?,
    })
}

fn society_decision(mean_wellbeing: f64) -> Decision {
    if mean_wellbeing >= MEAN_WELLBEING_DECISION {
        Decision::Accept
    } else {
        Decision::Reject
    }
}

fn usage(actions: u64) -> ResourceUsage {
    ResourceUsage {
        cpu_millis: actions,
        actions,
    }
}

/// Builds paired reference-versus-cohort records for `pairs`.
///
/// Both arms apply the mutual-aid policy; the reference arm steps every
/// household and the cohort arm steps averaged cohorts. Every value is
/// computed from the synthetic model for the fixed seed pair.
#[must_use]
pub fn cohort_records(pairs: &[SeedPair]) -> Vec<PairedRecord> {
    pairs
        .iter()
        .map(|&pair| {
            let seed = pair.control_seed;
            let reference = run_reference(seed, Policy::MutualAid, HORIZON_SEASONS);
            let candidate = run_cohort(seed, Policy::MutualAid, HORIZON_SEASONS);
            PairedRecord {
                pair,
                reference: ArmObservation::measured(
                    reference.mean_wellbeing,
                    society_decision(reference.mean_wellbeing),
                    usage(reference.actions),
                ),
                candidate: ArmObservation::measured_with_interval(
                    candidate.mean_wellbeing,
                    society_decision(candidate.mean_wellbeing),
                    Interval {
                        lower: candidate.mean_wellbeing - CANDIDATE_INTERVAL_HALF_WIDTH,
                        upper: candidate.mean_wellbeing + CANDIDATE_INTERVAL_HALF_WIDTH,
                    },
                    usage(candidate.actions),
                ),
            }
        })
        .collect()
}

/// Builds paired reference-versus-flat-estimate records for `pairs`.
///
/// The candidate is the deliberately misleading constant estimate: it always
/// reports 410 mean wellbeing and accepts. It exists to exercise rejection
/// reasons and audit sampling.
#[must_use]
pub fn flat_records(pairs: &[SeedPair]) -> Vec<PairedRecord> {
    pairs
        .iter()
        .map(|&pair| {
            let seed = pair.control_seed;
            let reference = run_reference(seed, Policy::MutualAid, HORIZON_SEASONS);
            let candidate = run_flat_estimate(Policy::MutualAid, HORIZON_SEASONS);
            PairedRecord {
                pair,
                reference: ArmObservation::measured(
                    reference.mean_wellbeing,
                    society_decision(reference.mean_wellbeing),
                    usage(reference.actions),
                ),
                candidate: ArmObservation::measured_with_interval(
                    candidate.mean_wellbeing,
                    society_decision(candidate.mean_wellbeing),
                    Interval {
                        lower: candidate.mean_wellbeing - FLAT_INTERVAL_HALF_WIDTH,
                        upper: candidate.mean_wellbeing + FLAT_INTERVAL_HALF_WIDTH,
                    },
                    usage(candidate.actions),
                ),
            }
        })
        .collect()
}

/// Runs `role` once with the synthetic reference world and serial execution.
///
/// # Errors
///
/// Returns a society error when the manifest, split validation, execution or
/// report assembly fails.
pub fn run_split(role: SplitRole) -> Result<(ExperimentManifest, ExperimentReport), SocietyError> {
    let catalog = split_catalog()?;
    let manifest = manifest(role)?;
    let options = ExecutionOptions::serial(RECEIPT_MACHINE);
    let report = run_experiment(&manifest, &catalog, &SocietyWorld, &options)?;
    Ok((manifest, report))
}

fn summarize_report(
    role: SplitRole,
    manifest: &ExperimentManifest,
    report: &ExperimentReport,
) -> SplitSummary {
    let metrics = report
        .metrics()
        .iter()
        .map(|metric| MetricSummary {
            name: metric.name.clone(),
            status: metric.status.as_str().to_owned(),
            decision: metric.decision.status.as_str().to_owned(),
            pairs_valid: metric.pairs_valid,
            pairs_total: metric.pairs_total,
            control_mean: metric.control_summary.map(|summary| summary.mean),
            intervention_mean: metric.intervention_summary.map(|summary| summary.mean),
            mean_difference: metric.mean_difference,
            oriented_difference: metric.oriented_difference,
            oriented_interval: metric.oriented_interval,
        })
        .collect();
    SplitSummary {
        role,
        manifest_semantic_digest: manifest.semantic_digest().to_owned(),
        manifest_full_digest: manifest.full_digest().to_owned(),
        report_semantic_digest: report.semantic_digest().to_owned(),
        report_full_digest: report.full_digest().to_owned(),
        metrics,
    }
}

fn worker_determinism(
    manifest: &ExperimentManifest,
    catalog: &SplitCatalog,
) -> Result<WorkerDeterminism, SocietyError> {
    let serial = run_experiment(
        manifest,
        catalog,
        &SocietyWorld,
        &ExecutionOptions::serial(RECEIPT_MACHINE),
    )?;
    let bounded = run_experiment(
        manifest,
        catalog,
        &SocietyWorld,
        &ExecutionOptions::bounded(2, RECEIPT_MACHINE),
    )?;
    let serial_semantic_digest = serial.semantic_digest().to_owned();
    let bounded_semantic_digest = bounded.semantic_digest().to_owned();
    Ok(WorkerDeterminism {
        semantic_equal: serial_semantic_digest == bounded_semantic_digest,
        runs_equal: serial.runs() == bounded.runs(),
        full_digests_differ: serial.full_digest() != bounded.full_digest(),
        bounded_configured_workers: bounded.receipt().configured_workers,
        bounded_executed_workers: bounded.receipt().executed_workers,
        serial_semantic_digest,
        bounded_semantic_digest,
    })
}

fn reasons_text(outcome: &PromotionOutcome) -> Vec<String> {
    outcome.reasons().iter().map(ToString::to_string).collect()
}

fn fidelity_summary(
    catalog: &SplitCatalog,
    pairs: &[SeedPair],
) -> Result<(FidelitySummary, Vec<RejectionReason>), SocietyError> {
    let key = certificate_key(catalog)?;
    let target = evaluation_target()?;
    let policy = PromotionPolicy::new(thresholds())?;
    let evaluation = evaluate(&target, &cohort_records(pairs), &weights())?;
    let binding = SplitBinding::new(catalog, SplitRole::Qualification);
    let outcome = policy.assess(&key, &binding, &evaluation)?;
    let cohort_promoted = outcome.is_promoted();
    let cohort_rejection_reasons = reasons_text(&outcome);
    let certificate = outcome.into_certificate();

    let certificate_verified = certificate
        .as_ref()
        .is_some_and(|certificate| certificate.verify(&key, &thresholds()).is_ok());
    let mut registry = CertificateRegistry::new();
    if let Some(certificate) = &certificate {
        registry.insert(certificate.clone());
    }
    let selection = registry.select(&key, &thresholds());
    let registry_certified = selection.is_certified();
    let mut changed = thresholds();
    changed.max_effect_size_error += 0.01;
    let stale = registry.select(&key, &changed);
    let stale_thresholds_fallback = !stale.is_certified()
        && matches!(
            stale.reason(),
            Some(ReferenceFallbackReason::StaleCertificate { .. })
        );
    let unknown_metric = MetricIdentity::new(
        "society-unknown-metric",
        MetricClass::DecisionSupport,
        MetricDirection::HigherIsBetter,
    )?;
    let unknown_key = CertificateKey::new(
        engine_identity(),
        ruleset_identity(),
        profile()?,
        population()?,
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

    let flat_evaluation = evaluate(&target, &flat_records(pairs), &weights())?;
    let flat_outcome = policy.assess(&key, &binding, &flat_evaluation)?;
    let flat_promoted = flat_outcome.is_promoted();
    let flat_rejection_reasons = reasons_text(&flat_outcome);
    let flat_reason_values = flat_outcome.reasons().to_vec();

    let (certificate_evidence_qualified, certificate_evidence_report_digest) =
        match certificate.as_ref() {
            Some(certificate) => {
                let bundle = certificate.evidence_bundle()?;
                let report = certificate.evidence_report()?;
                let rendered = render_coverage_report(
                    &bundle,
                    &report,
                    GradeFilter::at_least(SourceClass::Synthetic),
                );
                (report.is_qualified(), fnv1a64_digest(rendered.as_bytes()))
            }
            None => (false, String::new()),
        };

    Ok((
        FidelitySummary {
            reference_mean: evaluation.mean_reference,
            cohort_mean: evaluation.mean_candidate,
            cohort_mean_difference: evaluation.mean_difference,
            cohort_effect_size_error: evaluation.effect_size_error,
            cohort_sign_agreement: evaluation.sign_agreement_rate,
            cohort_interval_coverage: evaluation.interval.rate,
            cohort_decision_utility_ratio: Some(evaluation.utility.ratio),
            cohort_cpu_cost_ratio: evaluation.cost.cpu_ratio,
            cohort_action_cost_ratio: evaluation.cost.action_ratio,
            cohort_promoted,
            cohort_rejection_reasons,
            certificate_digest: certificate.as_ref().map(|c| c.digest().to_owned()),
            certificate_verified,
            registry_certified,
            stale_thresholds_fallback,
            unknown_metric_fallback,
            flat_promoted,
            flat_rejection_reasons,
            certificate_evidence_qualified,
            certificate_evidence_report_digest,
        },
        flat_reason_values,
    ))
}

fn audit_summary(reasons: &[sim_fidelity::RejectionReason]) -> Result<AuditSummary, SocietyError> {
    let mut population = Vec::with_capacity(AUDIT_POPULATION);
    for index in 0..AUDIT_POPULATION {
        population.push(ScreenedOutCandidate::new(
            format!("society-flat-{index:02}"),
            reasons.to_vec(),
        ));
    }
    let selection = sample_audit(&population, AUDIT_RATE, AUDIT_SEED)?;
    let findings: Vec<AuditFinding> = selection
        .selected_ids()
        .iter()
        .enumerate()
        .map(|(index, id)| {
            let verdict = if index == 0 {
                AuditVerdict::FalseNegative
            } else {
                AuditVerdict::ConfirmedRejection
            };
            AuditFinding::new(id.clone(), verdict)
        })
        .collect();
    let report = finalize_audit(&selection, &findings, AUDIT_CONFIDENCE)?;
    let record = report.encode_record()?;
    Ok(AuditSummary {
        selected_ids: selection.selected_ids().to_vec(),
        false_negatives: report.false_negatives(),
        confirmed_rejections: report.confirmed_rejections(),
        false_negative_rate: report.false_negative_rate(),
        interval_lower: report.false_negative_rate_interval().lower,
        interval_upper: report.false_negative_rate_interval().upper,
        unaudited: report.unaudited(),
        is_clean: report.is_clean(),
        record_digest: fnv1a64_digest(record.as_bytes()),
    })
}

fn evidence_inputs(
    seed_digest: &str,
) -> Result<(Claim, EvidenceRecord, EvidenceBundle), SocietyError> {
    let rule = RuleId::new(REPLAY_RULE)?;
    let digest_hex = seed_digest
        .rsplit(':')
        .next()
        .unwrap_or(seed_digest)
        .to_owned();
    let fixture = FixtureIdentity::new(
        "society-replay-fixture",
        EvidenceDigest::new("fnv1a64", digest_hex.clone())?,
    )?;
    let coverage = vec![
        CoverageRecord::new(
            "households",
            u32::try_from(crate::model::HOUSEHOLD_COUNT).unwrap_or(1),
        )?,
        CoverageRecord::new("seasons", HORIZON_SEASONS)?,
    ];
    let claim = Claim {
        id: ClaimId::new(REPLAY_CLAIM_ID)?,
        statement: String::from(
            "synthetic society replay checkpoints restore and continue identically on the fixed synthetic population",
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
        claim_id: ClaimId::new(REPLAY_CLAIM_ID)?,
        source_class: SourceClass::Synthetic,
        validation_status: ValidationStatus::Validated,
        assumptions: Vec::new(),
        reference_fixture: Some(fixture),
        oracle_version: None,
        coverage,
        gaps: Vec::new(),
        rules: vec![rule],
        artifact_digest: EvidenceDigest::new("fnv1a64", digest_hex)?,
    };
    let bundle = EvidenceBundle {
        schema_version: EVIDENCE_SCHEMA_VERSION,
        claims: vec![claim],
        evidence: vec![record],
    };
    bundle.validate()?;
    Ok((bundle.claims[0].clone(), bundle.evidence[0].clone(), bundle))
}

fn evidence_summary(
    continuity: &ContinuitySummary,
    certificate_qualified: bool,
    certificate_report_digest: &str,
) -> Result<EvidenceSummary, SocietyError> {
    let (claim, record, bundle) = evidence_inputs(&continuity.final_envelope_digest)?;
    let policy = QualificationPolicy::new([RuleId::new(REPLAY_RULE)?]);
    let report: QualificationReport = sim_evidence::qualify(&bundle, &policy);
    let claim_qualified = report.is_qualified();
    let claim_grade = report
        .outcome(&claim.id)
        .and_then(sim_evidence::QualificationOutcome::grade)
        .map_or_else(|| String::from("-"), |grade| String::from(grade.label()));
    let rendered = render_coverage_report(
        &bundle,
        &report,
        GradeFilter::at_least(SourceClass::Synthetic),
    );
    let claim_report_digest = fnv1a64_digest(rendered.as_bytes());

    let refused_bundle = EvidenceBundle {
        schema_version: EVIDENCE_SCHEMA_VERSION,
        claims: vec![Claim {
            id: ClaimId::new(REFUSED_CLAIM_ID)?,
            statement: String::from(
                "synthetic society claim declares a fixture-backed grade supported only by synthetic evidence",
            ),
            source_class: SourceClass::FixtureBacked,
            assumptions: Vec::new(),
            reference_fixture: claim.reference_fixture.clone(),
            oracle_version: None,
            validation_status: ValidationStatus::Validated,
            coverage: vec![CoverageRecord::new("households", 1)?],
            gaps: Vec::new(),
            rules: vec![RuleId::new(REPLAY_RULE)?],
        }],
        evidence: vec![EvidenceRecord {
            claim_id: ClaimId::new(REFUSED_CLAIM_ID)?,
            source_class: SourceClass::Synthetic,
            validation_status: ValidationStatus::Validated,
            assumptions: Vec::new(),
            reference_fixture: record.reference_fixture.clone(),
            oracle_version: None,
            coverage: vec![CoverageRecord::new("households", 1)?],
            gaps: Vec::new(),
            rules: vec![RuleId::new(REPLAY_RULE)?],
            artifact_digest: record.artifact_digest.clone(),
        }],
    };
    refused_bundle.validate()?;
    let refused_report = sim_evidence::qualify(&refused_bundle, &policy);
    let refused_claim_qualified = refused_report
        .outcome(&ClaimId::new(REFUSED_CLAIM_ID)?)
        .is_some_and(sim_evidence::QualificationOutcome::is_qualified);
    let refused_claim_reason = refused_report
        .outcome(&ClaimId::new(REFUSED_CLAIM_ID)?)
        .and_then(sim_evidence::QualificationOutcome::refusal)
        .map_or_else(|| String::from("-"), ToString::to_string);
    let refused_rendered = render_coverage_report(
        &refused_bundle,
        &refused_report,
        GradeFilter::at_least(SourceClass::Synthetic),
    );
    let refused_report_digest = fnv1a64_digest(refused_rendered.as_bytes());

    Ok(EvidenceSummary {
        certificate_qualified,
        certificate_report_digest: certificate_report_digest.to_owned(),
        claim_qualified,
        claim_grade,
        claim_report_digest,
        refused_claim_qualified,
        refused_claim_reason,
        refused_report_digest,
    })
}

fn divergence_demo() -> Result<DivergenceSummary, SocietyError> {
    let config = replay_config()?;
    let consumer = SocietyConsumer;
    let mut left_state = initial_state(DIVERGENCE_SEED, Policy::MutualAid);
    let mut right_state = initial_state(DIVERGENCE_SEED, Policy::MutualAid);
    let mut left = Vec::with_capacity(DIVERGENCE_CHECKPOINTS);
    let mut right = Vec::with_capacity(DIVERGENCE_CHECKPOINTS);
    for index in 0..DIVERGENCE_CHECKPOINTS {
        for _ in 0..CHECKPOINT_STRIDE {
            advance_season(&mut left_state);
            advance_season(&mut right_state);
        }
        if index == DIVERGENCE_INDEX {
            if let Some(household) = right_state.households.first_mut() {
                household.grain += 7;
            }
            right_state.rng =
                sim_core::rng::Rng::from_raw_state(right_state.rng.raw_state().wrapping_add(1));
        }
        left.push(config.capture(&consumer, &left_state)?);
        right.push(config.capture(&consumer, &right_state)?);
    }
    let comparison: CheckpointComparison = compare_checkpoints(
        &left,
        &right,
        ReplayEquivalence::NativeDeterministic,
        &ContinuityProbe,
    );
    let divergence = comparison.divergence.ok_or_else(|| {
        SocietyError::CheckFailed(String::from("expected the perturbed sequence to diverge"))
    })?;
    let detail_kinds = divergence
        .details
        .iter()
        .map(|detail| match detail {
            sim_replay::DivergenceDetail::MissingCheckpoint { .. } => "missing_checkpoint",
            sim_replay::DivergenceDetail::Identity { .. } => "identity",
            sim_replay::DivergenceDetail::Clock { .. } => "clock",
            sim_replay::DivergenceDetail::Integrity { .. } => "integrity",
            sim_replay::DivergenceDetail::Payload { .. } => "payload",
        })
        .collect();
    Ok(DivergenceSummary {
        checkpoint: divergence.checkpoint,
        labels: divergence.labels,
        detail_kinds,
    })
}

/// Runs the complete deterministic society study.
///
/// # Errors
///
/// Returns an explicit society error when any layer fails closed.
pub fn run_study() -> Result<StudyResult, SocietyError> {
    let catalog = split_catalog()?;
    let mut splits = Vec::new();
    let mut qualification_manifest = None;
    for role in [
        SplitRole::Tuning,
        SplitRole::Qualification,
        SplitRole::Holdout,
    ] {
        let (manifest, report) = run_split(role)?;
        splits.push(summarize_report(role, &manifest, &report));
        if role == SplitRole::Qualification {
            qualification_manifest = Some(manifest);
        }
    }
    let qualification_manifest = qualification_manifest
        .ok_or_else(|| SocietyError::CheckFailed(String::from("qualification manifest missing")))?;
    let determinism = worker_determinism(&qualification_manifest, &catalog)?;
    let pairs = catalog.pairs_for(SplitRole::Qualification).to_vec();
    let (fidelity, flat_reasons) = fidelity_summary(&catalog, &pairs)?;
    let audit = audit_summary(&flat_reasons)?;
    let continuity = verify_continuity(
        CONTINUITY_SEED,
        Policy::MutualAid,
        CONTINUITY_CHECKPOINTS,
        CHECKPOINT_STRIDE,
    )?;
    let evidence = evidence_summary(
        &continuity,
        fidelity.certificate_evidence_qualified,
        &fidelity.certificate_evidence_report_digest,
    )?;
    let divergence = divergence_demo()?;
    Ok(StudyResult {
        catalog_digest: catalog.digest().to_owned(),
        splits,
        determinism,
        fidelity,
        audit,
        evidence,
        continuity,
        divergence,
    })
}

fn write_fixed(writer: &mut JsonWriter, value: f64) -> Result<(), SocietyError> {
    writer.fixed(value, CANONICAL_DECIMAL_PLACES)?;
    Ok(())
}

fn write_fixed_opt(writer: &mut JsonWriter, value: Option<f64>) -> Result<(), SocietyError> {
    match value {
        Some(value) => write_fixed(writer, value),
        None => {
            writer.null()?;
            Ok(())
        }
    }
}

fn write_interval_opt(
    writer: &mut JsonWriter,
    value: Option<Interval>,
) -> Result<(), SocietyError> {
    match value {
        Some(interval) => {
            writer.begin_array()?;
            write_fixed(writer, interval.lower)?;
            write_fixed(writer, interval.upper)?;
            writer.end_array()?;
            Ok(())
        }
        None => {
            writer.null()?;
            Ok(())
        }
    }
}

fn write_string_array(writer: &mut JsonWriter, values: &[String]) -> Result<(), SocietyError> {
    writer.begin_array()?;
    for value in values {
        writer.string(value)?;
    }
    writer.end_array()?;
    Ok(())
}

fn write_str_slice(writer: &mut JsonWriter, values: &[&str]) -> Result<(), SocietyError> {
    writer.begin_array()?;
    for value in values {
        writer.string(value)?;
    }
    writer.end_array()?;
    Ok(())
}

/// Serializes the study to canonical deterministic JSON.
///
/// # Errors
///
/// Returns an explicit society error when canonical serialization fails.
pub fn study_json(study: &StudyResult) -> Result<String, SocietyError> {
    let mut writer = JsonWriter::new();
    writer.begin_object()?;
    writer.key("schema")?;
    writer.string(STUDY_SCHEMA)?;
    writer.key("catalog_digest")?;
    writer.string(&study.catalog_digest)?;

    writer.key("splits")?;
    writer.begin_array()?;
    for split in &study.splits {
        writer.begin_object()?;
        writer.key("role")?;
        writer.string(split.role.as_str())?;
        writer.key("manifest_semantic_digest")?;
        writer.string(&split.manifest_semantic_digest)?;
        writer.key("manifest_full_digest")?;
        writer.string(&split.manifest_full_digest)?;
        writer.key("report_semantic_digest")?;
        writer.string(&split.report_semantic_digest)?;
        writer.key("report_full_digest")?;
        writer.string(&split.report_full_digest)?;
        writer.key("metrics")?;
        writer.begin_array()?;
        for metric in &split.metrics {
            writer.begin_object()?;
            writer.key("name")?;
            writer.string(&metric.name)?;
            writer.key("status")?;
            writer.string(&metric.status)?;
            writer.key("decision")?;
            writer.string(&metric.decision)?;
            writer.key("pairs_valid")?;
            writer.u64(metric.pairs_valid as u64)?;
            writer.key("pairs_total")?;
            writer.u64(metric.pairs_total as u64)?;
            writer.key("control_mean")?;
            write_fixed_opt(&mut writer, metric.control_mean)?;
            writer.key("intervention_mean")?;
            write_fixed_opt(&mut writer, metric.intervention_mean)?;
            writer.key("mean_difference")?;
            write_fixed_opt(&mut writer, metric.mean_difference)?;
            writer.key("oriented_difference")?;
            write_fixed_opt(&mut writer, metric.oriented_difference)?;
            writer.key("oriented_interval")?;
            write_interval_opt(&mut writer, metric.oriented_interval)?;
            writer.end_object()?;
        }
        writer.end_array()?;
        writer.end_object()?;
    }
    writer.end_array()?;

    writer.key("determinism")?;
    writer.begin_object()?;
    writer.key("serial_semantic_digest")?;
    writer.string(&study.determinism.serial_semantic_digest)?;
    writer.key("bounded_semantic_digest")?;
    writer.string(&study.determinism.bounded_semantic_digest)?;
    writer.key("bounded_configured_workers")?;
    writer.u64(study.determinism.bounded_configured_workers as u64)?;
    writer.key("bounded_executed_workers")?;
    writer.u64(study.determinism.bounded_executed_workers as u64)?;
    writer.key("semantic_equal")?;
    writer.bool(study.determinism.semantic_equal)?;
    writer.key("runs_equal")?;
    writer.bool(study.determinism.runs_equal)?;
    writer.key("full_digests_differ")?;
    writer.bool(study.determinism.full_digests_differ)?;
    writer.end_object()?;

    writer.key("fidelity")?;
    writer.begin_object()?;
    writer.key("reference_mean")?;
    write_fixed(&mut writer, study.fidelity.reference_mean)?;
    writer.key("cohort_mean")?;
    write_fixed(&mut writer, study.fidelity.cohort_mean)?;
    writer.key("cohort_mean_difference")?;
    write_fixed(&mut writer, study.fidelity.cohort_mean_difference)?;
    writer.key("cohort_effect_size_error")?;
    write_fixed(&mut writer, study.fidelity.cohort_effect_size_error)?;
    writer.key("cohort_sign_agreement")?;
    write_fixed(&mut writer, study.fidelity.cohort_sign_agreement)?;
    writer.key("cohort_interval_coverage")?;
    write_fixed_opt(&mut writer, study.fidelity.cohort_interval_coverage)?;
    writer.key("cohort_decision_utility_ratio")?;
    write_fixed_opt(&mut writer, study.fidelity.cohort_decision_utility_ratio)?;
    writer.key("cohort_cpu_cost_ratio")?;
    write_fixed_opt(&mut writer, study.fidelity.cohort_cpu_cost_ratio)?;
    writer.key("cohort_action_cost_ratio")?;
    write_fixed_opt(&mut writer, study.fidelity.cohort_action_cost_ratio)?;
    writer.key("cohort_promoted")?;
    writer.bool(study.fidelity.cohort_promoted)?;
    writer.key("cohort_rejection_reasons")?;
    write_string_array(&mut writer, &study.fidelity.cohort_rejection_reasons)?;
    writer.key("certificate_digest")?;
    match &study.fidelity.certificate_digest {
        Some(digest) => writer.string(digest)?,
        None => writer.null()?,
    }
    writer.key("certificate_verified")?;
    writer.bool(study.fidelity.certificate_verified)?;
    writer.key("registry_certified")?;
    writer.bool(study.fidelity.registry_certified)?;
    writer.key("stale_thresholds_fallback")?;
    writer.bool(study.fidelity.stale_thresholds_fallback)?;
    writer.key("unknown_metric_fallback")?;
    writer.bool(study.fidelity.unknown_metric_fallback)?;
    writer.key("flat_promoted")?;
    writer.bool(study.fidelity.flat_promoted)?;
    writer.key("flat_rejection_reasons")?;
    write_string_array(&mut writer, &study.fidelity.flat_rejection_reasons)?;
    writer.key("certificate_evidence_qualified")?;
    writer.bool(study.fidelity.certificate_evidence_qualified)?;
    writer.key("certificate_evidence_report_digest")?;
    writer.string(&study.fidelity.certificate_evidence_report_digest)?;
    writer.end_object()?;

    writer.key("audit")?;
    writer.begin_object()?;
    writer.key("selected_ids")?;
    write_string_array(&mut writer, &study.audit.selected_ids)?;
    writer.key("false_negatives")?;
    writer.u64(study.audit.false_negatives as u64)?;
    writer.key("confirmed_rejections")?;
    writer.u64(study.audit.confirmed_rejections as u64)?;
    writer.key("false_negative_rate")?;
    write_fixed(&mut writer, study.audit.false_negative_rate)?;
    writer.key("interval_lower")?;
    write_fixed(&mut writer, study.audit.interval_lower)?;
    writer.key("interval_upper")?;
    write_fixed(&mut writer, study.audit.interval_upper)?;
    writer.key("unaudited")?;
    writer.u64(study.audit.unaudited as u64)?;
    writer.key("is_clean")?;
    writer.bool(study.audit.is_clean)?;
    writer.key("record_digest")?;
    writer.string(&study.audit.record_digest)?;
    writer.end_object()?;

    writer.key("evidence")?;
    writer.begin_object()?;
    writer.key("certificate_qualified")?;
    writer.bool(study.evidence.certificate_qualified)?;
    writer.key("certificate_report_digest")?;
    writer.string(&study.evidence.certificate_report_digest)?;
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
    write_str_slice(&mut writer, &study.divergence.labels)?;
    writer.key("detail_kinds")?;
    write_str_slice(&mut writer, &study.divergence.detail_kinds)?;
    writer.end_object()?;

    writer.end_object()?;
    Ok(writer.finish()?)
}
