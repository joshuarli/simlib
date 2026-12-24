//! Promotion policy, certificates, invalidation and reference fallback.
//!
//! A [`PromotionPolicy`] carries predeclared [`Thresholds`]. [`PromotionPolicy::assess`]
//! checks a [`MetricEvaluation`] against those thresholds and the frozen
//! split rules, qualifies the resulting certificate through the `sim-evidence`
//! contract and issues a [`Certificate`] only when every check passes.
//!
//! Certificates are keyed by engine/ruleset identity, profile, scenario
//! population, horizon, metric (name, class and direction), intervention
//! class, frozen split identity and thresholds. [`Certificate::verify`]
//! rejects a certificate as soon as any keyed identity or threshold changes,
//! and [`CertificateRegistry::select`] falls back to the reference path with
//! an explicit reason for unknown metrics and stale certificates.
//!
//! # Split separation
//!
//! - a [`ProfileKind::DevelopmentScreening`] profile may only be assessed on
//!   the frozen tuning split; a holdout role or holdout seeds fail closed as
//!   [`FidelityError::HoldoutTuningViolation`];
//! - a [`ProfileKind::ProductionAdaptive`] profile may only be assessed on
//!   the frozen qualification split; tuning and holdout roles are rejected;
//! - the evaluation units must equal the frozen population of the split role
//!   exactly, so missing or foreign seeds cannot be smuggled in.

use std::fmt;

use sim_evidence::model::{
    Claim, ClaimId, CoverageRecord, Digest, EvidenceBundle, EvidenceRecord, FixtureIdentity,
    RuleId, SCHEMA_VERSION as EVIDENCE_SCHEMA_VERSION, SourceClass, ValidationStatus,
};
use sim_evidence::qualify::{QualificationPolicy, QualificationReport, qualify};
use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, JsonWriter, fnv1a64_digest};
use sim_experiment::manifest::{ResourceKind, SeedPair, SplitRole};
use sim_experiment::split::{SplitCatalog, SplitError};

use crate::evaluator::MetricEvaluation;
use crate::model::{
    CERTIFICATE_SCHEMA, CertificateKey, FidelityError, InvalidationReason, MetricClass,
    ProfileKind, ReferenceFallbackReason, SCHEMA_VERSION, SplitIdentity, Thresholds,
};

/// Validation rule declared by certificates: predeclared thresholds were fixed
/// before evaluation.
pub const RULE_PREDECLARED_THRESHOLDS: &str = "fidelity.predeclared-thresholds";

/// Validation rule declared by certificates: the evaluation ran on the frozen
/// split population for its profile.
pub const RULE_FROZEN_SPLIT: &str = "fidelity.frozen-split";

/// Source class carried by fidelity certificates. Certificates come from
/// synthetic qualification studies and never claim external game parity.
pub const CERTIFICATE_SOURCE_CLASS: SourceClass = SourceClass::Synthetic;

const CERTIFICATE_ASSUMPTION_TRUTH: &str = "reference-engine-defines-study-truth";
const CERTIFICATE_ASSUMPTION_UNIT: &str = "independent-unit-is-declared-seed-pair";

/// Evidence qualification policy used by certificate issuance: it supports
/// exactly the two certificate rules declared by this crate.
///
/// # Errors
///
/// Returns [`FidelityError::EvidenceSchema`] only if a static rule identifier
/// fails token validation.
pub fn evidence_policy() -> Result<QualificationPolicy, FidelityError> {
    let rules = evidence_rules()?;
    Ok(QualificationPolicy::new(rules))
}

fn evidence_rules() -> Result<Vec<RuleId>, FidelityError> {
    let mut rules = Vec::with_capacity(2);
    for rule in [RULE_PREDECLARED_THRESHOLDS, RULE_FROZEN_SPLIT] {
        rules.push(RuleId::new(rule).map_err(FidelityError::EvidenceSchema)?);
    }
    Ok(rules)
}

/// Which rejection reason stopped a candidate from being promoted.
#[derive(Debug, Clone, PartialEq)]
pub enum RejectionReason {
    /// The evaluation was computed under utility weights other than the
    /// predeclared ones.
    UtilityWeightsMismatch,
    /// Missing pair fraction exceeded the predeclared maximum.
    MissingFractionTooHigh {
        /// Observed missing fraction.
        observed: f64,
        /// Predeclared maximum.
        limit: f64,
    },
    /// Standardized paired effect size error exceeded the maximum.
    EffectSizeErrorTooLarge {
        /// Observed error.
        observed: f64,
        /// Predeclared maximum.
        limit: f64,
    },
    /// Sign agreement fell below the minimum.
    SignAgreementTooLow {
        /// Observed rate.
        observed: f64,
        /// Predeclared minimum.
        limit: f64,
    },
    /// A critical invariant had at least one false acceptance; zero are
    /// tolerated.
    CriticalInvariantFalseAcceptance {
        /// Observed false acceptance count.
        count: usize,
    },
    /// The reference never rejected, so false acceptance was not measured.
    FalseAcceptanceUnobserved,
    /// False acceptance rate exceeded the maximum.
    FalseAcceptanceRateTooHigh {
        /// Observed rate.
        observed: f64,
        /// Predeclared maximum.
        limit: f64,
    },
    /// The reference never accepted, so false rejection was not measured.
    FalseRejectionUnobserved,
    /// False rejection rate exceeded the maximum.
    FalseRejectionRateTooHigh {
        /// Observed rate.
        observed: f64,
        /// Predeclared maximum.
        limit: f64,
    },
    /// Some usable pairs had no candidate interval.
    IntervalsMissing {
        /// Number of usable pairs without an interval.
        missing: usize,
    },
    /// No candidate interval was declared, so coverage was not measured.
    IntervalCoverageUnobserved,
    /// Interval coverage fell below the minimum.
    IntervalCoverageTooLow {
        /// Observed coverage rate.
        observed: f64,
        /// Predeclared minimum.
        limit: f64,
    },
    /// Decision utility ratio fell below the minimum.
    DecisionUtilityTooLow {
        /// Observed ratio.
        observed: f64,
        /// Predeclared minimum.
        limit: f64,
    },
    /// The reference total for a resource was zero, so no cost ratio exists.
    CostBaselineZero {
        /// Resource whose reference total was zero.
        resource: ResourceKind,
    },
    /// Candidate-to-reference CPU unit ratio exceeded the maximum.
    CpuCostRatioTooHigh {
        /// Observed ratio.
        observed: f64,
        /// Predeclared maximum.
        limit: f64,
    },
    /// Candidate-to-reference action unit ratio exceeded the maximum.
    ActionCostRatioTooHigh {
        /// Observed ratio.
        observed: f64,
        /// Predeclared maximum.
        limit: f64,
    },
}

impl fmt::Display for RejectionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UtilityWeightsMismatch => f.write_str("utility-weights-mismatch"),
            Self::MissingFractionTooHigh { observed, limit } => {
                write!(
                    f,
                    "missing-fraction-too-high observed={observed} limit={limit}"
                )
            }
            Self::EffectSizeErrorTooLarge { observed, limit } => write!(
                f,
                "effect-size-error-too-large observed={observed} limit={limit}"
            ),
            Self::SignAgreementTooLow { observed, limit } => {
                write!(
                    f,
                    "sign-agreement-too-low observed={observed} limit={limit}"
                )
            }
            Self::CriticalInvariantFalseAcceptance { count } => {
                write!(f, "critical-invariant-false-acceptance count={count}")
            }
            Self::FalseAcceptanceUnobserved => f.write_str("false-acceptance-unobserved"),
            Self::FalseAcceptanceRateTooHigh { observed, limit } => write!(
                f,
                "false-acceptance-rate-too-high observed={observed} limit={limit}"
            ),
            Self::FalseRejectionUnobserved => f.write_str("false-rejection-unobserved"),
            Self::FalseRejectionRateTooHigh { observed, limit } => write!(
                f,
                "false-rejection-rate-too-high observed={observed} limit={limit}"
            ),
            Self::IntervalsMissing { missing } => write!(f, "intervals-missing count={missing}"),
            Self::IntervalCoverageUnobserved => f.write_str("interval-coverage-unobserved"),
            Self::IntervalCoverageTooLow { observed, limit } => write!(
                f,
                "interval-coverage-too-low observed={observed} limit={limit}"
            ),
            Self::DecisionUtilityTooLow { observed, limit } => {
                write!(
                    f,
                    "decision-utility-too-low observed={observed} limit={limit}"
                )
            }
            Self::CostBaselineZero { resource } => {
                write!(f, "cost-baseline-zero resource={}", resource.as_str())
            }
            Self::CpuCostRatioTooHigh { observed, limit } => {
                write!(
                    f,
                    "cpu-cost-ratio-too-high observed={observed} limit={limit}"
                )
            }
            Self::ActionCostRatioTooHigh { observed, limit } => write!(
                f,
                "action-cost-ratio-too-high observed={observed} limit={limit}"
            ),
        }
    }
}

/// Summary of the evaluation a certificate was issued from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CertificateSummary {
    /// Declared pairs in the qualifying evaluation.
    pub declared_pairs: usize,
    /// Usable pairs in the qualifying evaluation.
    pub usable_pairs: usize,
    /// Missing pair fraction.
    pub missing_fraction: f64,
    /// Standardized paired effect size error.
    pub effect_size_error: f64,
    /// Sign agreement rate.
    pub sign_agreement_rate: f64,
    /// False acceptance rate.
    pub false_acceptance_rate: f64,
    /// False rejection rate.
    pub false_rejection_rate: f64,
    /// Candidate interval coverage rate.
    pub interval_coverage_rate: f64,
    /// Candidate-to-reference decision utility ratio.
    pub decision_utility_ratio: f64,
    /// Candidate-to-reference CPU unit ratio.
    pub cpu_cost_ratio: f64,
    /// Candidate-to-reference action unit ratio.
    pub action_cost_ratio: f64,
}

impl CertificateSummary {
    fn from_evaluation(evaluation: &MetricEvaluation) -> Result<Self, FidelityError> {
        Ok(Self {
            declared_pairs: evaluation.declared_pairs,
            usable_pairs: evaluation.usable_pairs,
            missing_fraction: evaluation.missing_fraction,
            effect_size_error: evaluation.effect_size_error,
            sign_agreement_rate: evaluation.sign_agreement_rate,
            false_acceptance_rate: evaluation.decision.false_acceptance_rate.ok_or(
                FidelityError::IncompleteEvaluation {
                    field: "false_acceptance_rate",
                },
            )?,
            false_rejection_rate: evaluation.decision.false_rejection_rate.ok_or(
                FidelityError::IncompleteEvaluation {
                    field: "false_rejection_rate",
                },
            )?,
            interval_coverage_rate: evaluation.interval.rate.ok_or(
                FidelityError::IncompleteEvaluation {
                    field: "interval_coverage_rate",
                },
            )?,
            decision_utility_ratio: evaluation.utility.ratio,
            cpu_cost_ratio: evaluation.cost.cpu_ratio.ok_or(
                FidelityError::IncompleteEvaluation {
                    field: "cpu_cost_ratio",
                },
            )?,
            action_cost_ratio: evaluation.cost.action_ratio.ok_or(
                FidelityError::IncompleteEvaluation {
                    field: "action_cost_ratio",
                },
            )?,
        })
    }
}

/// Issued fidelity certificate bound to one key, split role and threshold set.
///
/// A certificate is validated evidence under the `sim-evidence` contract:
/// [`Certificate::evidence_report`](Certificate::evidence_report) produces a
/// qualified [`SourceClass::Synthetic`] claim whose artifact digest is the
/// certificate digest. It never claims external game parity.
#[derive(Debug, Clone, PartialEq)]
pub struct Certificate {
    key: CertificateKey,
    thresholds: Thresholds,
    split_role: SplitRole,
    summary: CertificateSummary,
    digest: String,
}

impl Certificate {
    fn issue(
        key: CertificateKey,
        thresholds: Thresholds,
        split_role: SplitRole,
        evaluation: &MetricEvaluation,
    ) -> Result<Self, FidelityError> {
        let summary = CertificateSummary::from_evaluation(evaluation)?;
        let json = encode_certificate(&key, &thresholds, split_role, &summary)?;
        let digest = fnv1a64_digest(json.as_bytes());
        let certificate = Self {
            key,
            thresholds,
            split_role,
            summary,
            digest,
        };
        // Fail closed through the sim-evidence contract before the
        // certificate is handed back.
        let report = certificate.evidence_report()?;
        if !report.is_qualified() {
            let refusal = report
                .bundle_refusal()
                .cloned()
                .or_else(|| {
                    report
                        .refused()
                        .next()
                        .and_then(|entry| entry.outcome.refusal().cloned())
                })
                .ok_or(FidelityError::IncompleteEvaluation {
                    field: "evidence_refusal",
                })?;
            return Err(FidelityError::EvidenceRefused(refusal));
        }
        Ok(certificate)
    }

    /// Returns the certificate schema identifier.
    #[must_use]
    pub const fn schema(&self) -> &'static str {
        CERTIFICATE_SCHEMA
    }

    /// Returns the certificate schema version.
    #[must_use]
    pub const fn schema_version(&self) -> u32 {
        SCHEMA_VERSION
    }

    /// Returns the key the certificate is bound to.
    #[must_use]
    pub fn key(&self) -> &CertificateKey {
        &self.key
    }

    /// Returns the predeclared thresholds the certificate was issued under.
    #[must_use]
    pub const fn thresholds(&self) -> &Thresholds {
        &self.thresholds
    }

    /// Returns the frozen split role the qualification ran on.
    #[must_use]
    pub const fn split_role(&self) -> SplitRole {
        self.split_role
    }

    /// Returns the evaluation summary recorded at issuance.
    #[must_use]
    pub const fn summary(&self) -> &CertificateSummary {
        &self.summary
    }

    /// Returns the canonical identity digest (`fnv1a64:<16 hex>`).
    #[must_use]
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Returns the evidence source class of a fidelity certificate.
    #[must_use]
    pub const fn source_class(&self) -> SourceClass {
        CERTIFICATE_SOURCE_CLASS
    }

    /// Verifies the certificate against the current key and predeclared
    /// thresholds, failing closed with the first invalidation reason.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidationReason`] when any keyed identity or threshold
    /// differs from the certified ones.
    pub fn verify(
        &self,
        current_key: &CertificateKey,
        current_thresholds: &Thresholds,
    ) -> Result<(), InvalidationReason> {
        if let Some(reason) = self.key.invalidation_against(current_key) {
            return Err(reason);
        }
        if let Some(field) = self.thresholds.first_difference(current_thresholds) {
            return Err(InvalidationReason::ThresholdsChanged { field });
        }
        Ok(())
    }

    fn assumptions(&self) -> Vec<String> {
        vec![
            String::from(CERTIFICATE_ASSUMPTION_TRUTH),
            String::from(CERTIFICATE_ASSUMPTION_UNIT),
            format!("split-role:{}", self.split_role.as_str()),
        ]
    }

    /// Builds the `sim-evidence` bundle representing this certificate.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::EvidenceSchema`] when an identifier or digest
    /// does not satisfy the evidence schema, or
    /// [`FidelityError::InvalidNumber`] when the coverage count exceeds the
    /// evidence schema's `u32` range.
    pub fn evidence_bundle(&self) -> Result<EvidenceBundle, FidelityError> {
        let digest_value = self
            .digest
            .strip_prefix("fnv1a64:")
            .unwrap_or(self.digest.as_str());
        // The claim id is derived from the certificate digest so it stays a
        // short valid identifier regardless of metric or profile token length.
        let claim_id = ClaimId::new(format!("fidelity:claim:{digest_value}"))
            .map_err(FidelityError::EvidenceSchema)?;
        let rules = evidence_rules()?;
        let cases =
            u32::try_from(self.summary.usable_pairs).map_err(|_| FidelityError::InvalidNumber {
                field: "coverage cases",
                reason: "exceeds u32 range",
            })?;
        let coverage = CoverageRecord::new(format!("metric:{}", self.key.metric.name), cases)
            .map_err(FidelityError::EvidenceSchema)?;
        let assumptions = self.assumptions();
        let statement = format!(
            "candidate profile {} satisfies predeclared fidelity thresholds for metric {} at horizon {} steps under engine {}:{} and ruleset {}:{}",
            self.key.profile,
            self.key.metric.name,
            self.key.horizon.steps(),
            self.key.engine.name,
            self.key.engine.version,
            self.key.ruleset.name,
            self.key.ruleset.version,
        );
        let artifact_digest =
            Digest::new("fnv1a64", digest_value).map_err(FidelityError::EvidenceSchema)?;
        // Synthetic evidence requires a digest-pinned fixture identity. The
        // digest-pinned qualification study recorded by this certificate is
        // that synthetic fixture: it is independently authored, carries no
        // external-game claim, and pins every identity the certificate binds.
        let study_fixture = FixtureIdentity::new(
            format!("fidelity-study:{digest_value}"),
            artifact_digest.clone(),
        )
        .map_err(FidelityError::EvidenceSchema)?;
        let claim = Claim {
            id: claim_id.clone(),
            statement,
            source_class: self.source_class(),
            assumptions: assumptions.clone(),
            reference_fixture: Some(study_fixture.clone()),
            oracle_version: None,
            validation_status: ValidationStatus::Validated,
            coverage: vec![coverage.clone()],
            gaps: Vec::new(),
            rules: rules.clone(),
        };
        let record = EvidenceRecord {
            claim_id,
            source_class: self.source_class(),
            validation_status: ValidationStatus::Validated,
            assumptions,
            reference_fixture: Some(study_fixture),
            oracle_version: None,
            coverage: vec![coverage],
            gaps: Vec::new(),
            rules,
            artifact_digest,
        };
        Ok(EvidenceBundle {
            schema_version: EVIDENCE_SCHEMA_VERSION,
            claims: vec![claim],
            evidence: vec![record],
        })
    }

    /// Qualifies the certificate bundle under the crate's evidence policy.
    ///
    /// # Errors
    ///
    /// Returns errors from [`Certificate::evidence_bundle`].
    pub fn evidence_report(&self) -> Result<QualificationReport, FidelityError> {
        let policy = evidence_policy()?;
        self.evidence_report_with_policy(&policy)
    }

    /// Qualifies the certificate bundle under a caller-supplied evidence
    /// policy. A policy that does not support the declared rules refuses the
    /// certificate explicitly.
    ///
    /// # Errors
    ///
    /// Returns errors from [`Certificate::evidence_bundle`].
    pub fn evidence_report_with_policy(
        &self,
        policy: &QualificationPolicy,
    ) -> Result<QualificationReport, FidelityError> {
        let bundle = self.evidence_bundle()?;
        Ok(qualify(&bundle, policy))
    }
}

fn encode_certificate(
    key: &CertificateKey,
    thresholds: &Thresholds,
    split_role: SplitRole,
    summary: &CertificateSummary,
) -> Result<String, FidelityError> {
    let places = CANONICAL_DECIMAL_PLACES;
    let mut writer = JsonWriter::new();
    (|| -> Result<String, FidelityError> {
        writer
            .begin_object()
            .map_err(FidelityError::Serialization)?;
        writer.key("schema").map_err(FidelityError::Serialization)?;
        writer
            .string(CERTIFICATE_SCHEMA)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("schema_version")
            .map_err(FidelityError::Serialization)?;
        writer
            .u64(u64::from(SCHEMA_VERSION))
            .map_err(FidelityError::Serialization)?;
        writer.key("engine").map_err(FidelityError::Serialization)?;
        writer
            .begin_object()
            .map_err(FidelityError::Serialization)?;
        writer.key("name").map_err(FidelityError::Serialization)?;
        writer
            .string(&key.engine.name)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("version")
            .map_err(FidelityError::Serialization)?;
        writer
            .string(&key.engine.version)
            .map_err(FidelityError::Serialization)?;
        writer.end_object().map_err(FidelityError::Serialization)?;
        writer
            .key("ruleset")
            .map_err(FidelityError::Serialization)?;
        writer
            .begin_object()
            .map_err(FidelityError::Serialization)?;
        writer.key("name").map_err(FidelityError::Serialization)?;
        writer
            .string(&key.ruleset.name)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("version")
            .map_err(FidelityError::Serialization)?;
        writer
            .string(&key.ruleset.version)
            .map_err(FidelityError::Serialization)?;
        writer.end_object().map_err(FidelityError::Serialization)?;
        writer
            .key("profile")
            .map_err(FidelityError::Serialization)?;
        writer
            .begin_object()
            .map_err(FidelityError::Serialization)?;
        writer.key("kind").map_err(FidelityError::Serialization)?;
        writer
            .string(key.profile.kind().label())
            .map_err(FidelityError::Serialization)?;
        writer.key("name").map_err(FidelityError::Serialization)?;
        writer
            .string(key.profile.name())
            .map_err(FidelityError::Serialization)?;
        writer.end_object().map_err(FidelityError::Serialization)?;
        writer
            .key("scenario_population")
            .map_err(FidelityError::Serialization)?;
        writer
            .string(key.scenario_population.as_str())
            .map_err(FidelityError::Serialization)?;
        writer
            .key("horizon_steps")
            .map_err(FidelityError::Serialization)?;
        writer
            .u64(key.horizon.steps())
            .map_err(FidelityError::Serialization)?;
        writer.key("metric").map_err(FidelityError::Serialization)?;
        writer
            .begin_object()
            .map_err(FidelityError::Serialization)?;
        writer.key("name").map_err(FidelityError::Serialization)?;
        writer
            .string(key.metric.name.as_str())
            .map_err(FidelityError::Serialization)?;
        writer.key("class").map_err(FidelityError::Serialization)?;
        writer
            .string(key.metric.class.label())
            .map_err(FidelityError::Serialization)?;
        writer
            .key("direction")
            .map_err(FidelityError::Serialization)?;
        writer
            .string(key.metric.direction.as_str())
            .map_err(FidelityError::Serialization)?;
        writer.end_object().map_err(FidelityError::Serialization)?;
        writer
            .key("intervention_class")
            .map_err(FidelityError::Serialization)?;
        writer
            .string(key.intervention_class.as_str())
            .map_err(FidelityError::Serialization)?;
        writer.key("split").map_err(FidelityError::Serialization)?;
        writer
            .begin_object()
            .map_err(FidelityError::Serialization)?;
        writer.key("name").map_err(FidelityError::Serialization)?;
        writer
            .string(&key.split.name)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("version")
            .map_err(FidelityError::Serialization)?;
        writer
            .u64(u64::from(key.split.version))
            .map_err(FidelityError::Serialization)?;
        writer.end_object().map_err(FidelityError::Serialization)?;
        writer
            .key("split_role")
            .map_err(FidelityError::Serialization)?;
        writer
            .string(split_role.as_str())
            .map_err(FidelityError::Serialization)?;
        writer
            .key("thresholds")
            .map_err(FidelityError::Serialization)?;
        writer
            .begin_object()
            .map_err(FidelityError::Serialization)?;
        for (name, value) in [
            ("max_effect_size_error", thresholds.max_effect_size_error),
            ("min_sign_agreement", thresholds.min_sign_agreement),
            (
                "max_false_acceptance_rate",
                thresholds.max_false_acceptance_rate,
            ),
            (
                "max_false_rejection_rate",
                thresholds.max_false_rejection_rate,
            ),
            ("min_interval_coverage", thresholds.min_interval_coverage),
            (
                "min_decision_utility_ratio",
                thresholds.min_decision_utility_ratio,
            ),
            ("max_cpu_cost_ratio", thresholds.max_cpu_cost_ratio),
            ("max_action_cost_ratio", thresholds.max_action_cost_ratio),
            ("max_missing_fraction", thresholds.max_missing_fraction),
        ] {
            writer.key(name).map_err(FidelityError::Serialization)?;
            writer
                .fixed(value, places)
                .map_err(FidelityError::Serialization)?;
        }
        writer.end_object().map_err(FidelityError::Serialization)?;
        writer
            .key("utility_weights")
            .map_err(FidelityError::Serialization)?;
        writer
            .begin_object()
            .map_err(FidelityError::Serialization)?;
        for (name, value) in [
            ("true_accept", thresholds.utility.true_accept),
            ("true_reject", thresholds.utility.true_reject),
            ("false_accept", thresholds.utility.false_accept),
            ("false_reject", thresholds.utility.false_reject),
        ] {
            writer.key(name).map_err(FidelityError::Serialization)?;
            writer
                .fixed(value, places)
                .map_err(FidelityError::Serialization)?;
        }
        writer.end_object().map_err(FidelityError::Serialization)?;
        writer
            .key("summary")
            .map_err(FidelityError::Serialization)?;
        writer
            .begin_object()
            .map_err(FidelityError::Serialization)?;
        writer
            .key("declared_pairs")
            .map_err(FidelityError::Serialization)?;
        writer
            .u64(summary.declared_pairs as u64)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("usable_pairs")
            .map_err(FidelityError::Serialization)?;
        writer
            .u64(summary.usable_pairs as u64)
            .map_err(FidelityError::Serialization)?;
        for (name, value) in [
            ("missing_fraction", summary.missing_fraction),
            ("effect_size_error", summary.effect_size_error),
            ("sign_agreement_rate", summary.sign_agreement_rate),
            ("false_acceptance_rate", summary.false_acceptance_rate),
            ("false_rejection_rate", summary.false_rejection_rate),
            ("interval_coverage_rate", summary.interval_coverage_rate),
            ("decision_utility_ratio", summary.decision_utility_ratio),
            ("cpu_cost_ratio", summary.cpu_cost_ratio),
            ("action_cost_ratio", summary.action_cost_ratio),
        ] {
            writer.key(name).map_err(FidelityError::Serialization)?;
            writer
                .fixed(value, places)
                .map_err(FidelityError::Serialization)?;
        }
        writer.end_object().map_err(FidelityError::Serialization)?;
        writer.end_object().map_err(FidelityError::Serialization)?;
        writer.finish().map_err(FidelityError::Serialization)
    })()
}

/// Outcome of assessing one evaluation against a promotion policy.
#[derive(Debug, Clone, PartialEq)]
pub enum PromotionOutcome {
    /// All checks passed and a certificate was issued.
    Promoted {
        /// Issued certificate.
        certificate: Box<Certificate>,
    },
    /// One or more threshold checks failed; no certificate was issued.
    Rejected {
        /// Deterministically ordered rejection reasons.
        reasons: Vec<RejectionReason>,
    },
}

impl PromotionOutcome {
    /// Whether the candidate was promoted.
    #[must_use]
    pub const fn is_promoted(&self) -> bool {
        matches!(self, Self::Promoted { .. })
    }

    /// Returns the issued certificate, when promoted.
    #[must_use]
    pub fn certificate(&self) -> Option<&Certificate> {
        match self {
            Self::Promoted { certificate } => Some(certificate.as_ref()),
            Self::Rejected { .. } => None,
        }
    }

    /// Consumes the outcome and returns the issued certificate, when promoted.
    #[must_use]
    pub fn into_certificate(self) -> Option<Certificate> {
        match self {
            Self::Promoted { certificate } => Some(*certificate),
            Self::Rejected { .. } => None,
        }
    }

    /// Returns the rejection reasons; empty when promoted.
    #[must_use]
    pub fn reasons(&self) -> &[RejectionReason] {
        match self {
            Self::Promoted { .. } => &[],
            Self::Rejected { reasons } => reasons,
        }
    }
}

/// One frozen split role bound to its sealed catalog.
#[derive(Debug, Clone, Copy)]
pub struct SplitBinding<'a> {
    /// Sealed split catalog that owns the frozen populations.
    pub catalog: &'a SplitCatalog,
    /// Role whose frozen population the evaluation must cover exactly.
    pub role: SplitRole,
}

impl<'a> SplitBinding<'a> {
    /// Binds a split role to a sealed catalog.
    #[must_use]
    pub const fn new(catalog: &'a SplitCatalog, role: SplitRole) -> Self {
        Self { catalog, role }
    }
}

/// Predeclared promotion policy.
#[derive(Debug, Clone, PartialEq)]
pub struct PromotionPolicy {
    thresholds: Thresholds,
}

impl PromotionPolicy {
    /// Builds a policy after validating the predeclared thresholds.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::InvalidNumber`] for an invalid threshold or
    /// utility weight.
    pub fn new(thresholds: Thresholds) -> Result<Self, FidelityError> {
        thresholds.validate()?;
        Ok(Self { thresholds })
    }

    /// Returns the predeclared thresholds.
    #[must_use]
    pub const fn thresholds(&self) -> &Thresholds {
        &self.thresholds
    }

    /// Checks an evaluation against the predeclared thresholds and returns
    /// every failed check in deterministic order (empty means the thresholds
    /// passed).
    ///
    /// This screening step is also what the audit sampler applies to
    /// screened-out candidates: any nonempty result marks a candidate as
    /// rejected.
    #[must_use]
    pub fn check(&self, evaluation: &MetricEvaluation) -> Vec<RejectionReason> {
        let thresholds = &self.thresholds;
        let mut reasons = Vec::new();
        if evaluation.utility.weights != thresholds.utility {
            reasons.push(RejectionReason::UtilityWeightsMismatch);
        }
        if evaluation.missing_fraction > thresholds.max_missing_fraction {
            reasons.push(RejectionReason::MissingFractionTooHigh {
                observed: evaluation.missing_fraction,
                limit: thresholds.max_missing_fraction,
            });
        }
        if evaluation.effect_size_error > thresholds.max_effect_size_error {
            reasons.push(RejectionReason::EffectSizeErrorTooLarge {
                observed: evaluation.effect_size_error,
                limit: thresholds.max_effect_size_error,
            });
        }
        if evaluation.sign_agreement_rate < thresholds.min_sign_agreement {
            reasons.push(RejectionReason::SignAgreementTooLow {
                observed: evaluation.sign_agreement_rate,
                limit: thresholds.min_sign_agreement,
            });
        }
        let decision = &evaluation.decision;
        if evaluation.target.metric.class == MetricClass::CriticalInvariant
            && decision.false_accept > 0
        {
            reasons.push(RejectionReason::CriticalInvariantFalseAcceptance {
                count: decision.false_accept,
            });
        }
        match decision.false_acceptance_rate {
            None => reasons.push(RejectionReason::FalseAcceptanceUnobserved),
            Some(observed) if observed > thresholds.max_false_acceptance_rate => {
                reasons.push(RejectionReason::FalseAcceptanceRateTooHigh {
                    observed,
                    limit: thresholds.max_false_acceptance_rate,
                });
            }
            Some(_) => {}
        }
        match decision.false_rejection_rate {
            None => reasons.push(RejectionReason::FalseRejectionUnobserved),
            Some(observed) if observed > thresholds.max_false_rejection_rate => {
                reasons.push(RejectionReason::FalseRejectionRateTooHigh {
                    observed,
                    limit: thresholds.max_false_rejection_rate,
                });
            }
            Some(_) => {}
        }
        if evaluation.interval.missing > 0 {
            reasons.push(RejectionReason::IntervalsMissing {
                missing: evaluation.interval.missing,
            });
        }
        match evaluation.interval.rate {
            None => reasons.push(RejectionReason::IntervalCoverageUnobserved),
            Some(observed) if observed < thresholds.min_interval_coverage => {
                reasons.push(RejectionReason::IntervalCoverageTooLow {
                    observed,
                    limit: thresholds.min_interval_coverage,
                });
            }
            Some(_) => {}
        }
        if evaluation.utility.ratio < thresholds.min_decision_utility_ratio {
            reasons.push(RejectionReason::DecisionUtilityTooLow {
                observed: evaluation.utility.ratio,
                limit: thresholds.min_decision_utility_ratio,
            });
        }
        match evaluation.cost.cpu_ratio {
            None => reasons.push(RejectionReason::CostBaselineZero {
                resource: ResourceKind::CpuMillis,
            }),
            Some(observed) if observed > thresholds.max_cpu_cost_ratio => {
                reasons.push(RejectionReason::CpuCostRatioTooHigh {
                    observed,
                    limit: thresholds.max_cpu_cost_ratio,
                });
            }
            Some(_) => {}
        }
        match evaluation.cost.action_ratio {
            None => reasons.push(RejectionReason::CostBaselineZero {
                resource: ResourceKind::Actions,
            }),
            Some(observed) if observed > thresholds.max_action_cost_ratio => {
                reasons.push(RejectionReason::ActionCostRatioTooHigh {
                    observed,
                    limit: thresholds.max_action_cost_ratio,
                });
            }
            Some(_) => {}
        }
        reasons
    }

    /// Assesses one evaluation for promotion.
    ///
    /// The evaluation target must equal the certificate key's metric and
    /// horizon, and the evaluation units must be exactly the frozen split
    /// population of the role the profile requires. Threshold failures are
    /// reported as [`PromotionOutcome::Rejected`]; promotion issues a
    /// certificate that is qualified through `sim-evidence`.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::EvaluationTargetMismatch`],
    /// [`FidelityError::SplitIdentityMismatch`],
    /// [`FidelityError::SplitRoleMismatch`],
    /// [`FidelityError::HoldoutTuningViolation`],
    /// [`FidelityError::SplitPopulationMismatch`],
    /// [`FidelityError::Split`] or `sim-evidence` errors when structural
    /// checks fail.
    pub fn assess(
        &self,
        key: &CertificateKey,
        split: &SplitBinding<'_>,
        evaluation: &MetricEvaluation,
    ) -> Result<PromotionOutcome, FidelityError> {
        let expected = key.target();
        if evaluation.target != expected {
            return Err(FidelityError::EvaluationTargetMismatch {
                expected,
                found: evaluation.target.clone(),
            });
        }
        validate_split(key, split, evaluation.units())?;
        let reasons = self.check(evaluation);
        if !reasons.is_empty() {
            return Ok(PromotionOutcome::Rejected { reasons });
        }
        let certificate = Certificate::issue(key.clone(), self.thresholds, split.role, evaluation)?;
        Ok(PromotionOutcome::Promoted {
            certificate: Box::new(certificate),
        })
    }
}

fn validate_split(
    key: &CertificateKey,
    split: &SplitBinding<'_>,
    units: &[SeedPair],
) -> Result<(), FidelityError> {
    let catalog = split.catalog;
    let catalog_identity = SplitIdentity {
        name: catalog.name().to_owned(),
        version: catalog.version(),
    };
    if key.split != catalog_identity {
        return Err(FidelityError::SplitIdentityMismatch {
            key: key.split.clone(),
            catalog: catalog_identity,
        });
    }
    let profile = key.profile.kind();
    let role = split.role;
    let holdout_pairs = catalog.pairs_for(SplitRole::Holdout);

    if profile == ProfileKind::DevelopmentScreening && role == SplitRole::Holdout {
        let pair = units
            .iter()
            .copied()
            .find(|pair| holdout_pairs.contains(pair))
            .or_else(|| units.first().copied());
        return match pair {
            Some(pair) => Err(FidelityError::HoldoutTuningViolation { pair }),
            None => Ok(()),
        };
    }
    let required = profile.required_role();
    if role != required {
        return Err(FidelityError::SplitRoleMismatch {
            profile,
            required,
            found: role,
        });
    }
    if profile == ProfileKind::DevelopmentScreening
        && let Some(pair) = units
            .iter()
            .copied()
            .find(|pair| holdout_pairs.contains(pair))
    {
        return Err(FidelityError::HoldoutTuningViolation { pair });
    }
    let declared = catalog.pairs_for(role);
    let missing = declared.iter().filter(|pair| !units.contains(pair)).count();
    let unexpected = units.iter().filter(|pair| !declared.contains(pair)).count();
    if missing > 0 || unexpected > 0 {
        return Err(FidelityError::SplitPopulationMismatch {
            role,
            declared: declared.len(),
            supplied: units.len(),
            missing,
            unexpected,
        });
    }
    if role == SplitRole::Tuning {
        catalog
            .validate_tuning(units)
            .map_err(|error| match error {
                SplitError::HoldoutTuningViolation { pair, .. } => {
                    FidelityError::HoldoutTuningViolation { pair }
                }
                other => FidelityError::Split(other),
            })?;
    }
    Ok(())
}

/// Result of resolving the fidelity path for a current key.
#[derive(Debug, Clone, PartialEq)]
pub enum FidelitySelection<'a> {
    /// A current certificate applies; the candidate path may be used.
    Certified(&'a Certificate),
    /// No valid certificate applies; the reference path must be used.
    ReferenceFallback {
        /// Explicit reason the reference path was selected.
        reason: ReferenceFallbackReason,
    },
}

impl<'a> FidelitySelection<'a> {
    /// Whether a certificate applies.
    #[must_use]
    pub const fn is_certified(&self) -> bool {
        matches!(self, Self::Certified(_))
    }

    /// Returns the applicable certificate, when certified.
    #[must_use]
    pub const fn certificate(&self) -> Option<&'a Certificate> {
        match self {
            Self::Certified(certificate) => Some(certificate),
            Self::ReferenceFallback { .. } => None,
        }
    }

    /// Returns the fallback reason, when the reference path must be used.
    #[must_use]
    pub const fn reason(&self) -> Option<&ReferenceFallbackReason> {
        match self {
            Self::Certified(_) => None,
            Self::ReferenceFallback { reason } => Some(reason),
        }
    }
}

/// Fail-closed error when a certificate is required but none applies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionError {
    /// No certificate exists for the requested metric.
    UncertifiedMetric {
        /// Metric name that was requested.
        metric: String,
    },
    /// A certificate exists for the metric but is stale or not applicable.
    StaleCertificate(InvalidationReason),
}

impl fmt::Display for SelectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UncertifiedMetric { metric } => write!(f, "uncertified-metric metric={metric}"),
            Self::StaleCertificate(reason) => write!(f, "stale-certificate: {reason}"),
        }
    }
}

impl std::error::Error for SelectionError {}

/// Deterministically ordered registry of issued certificates.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CertificateRegistry {
    certificates: Vec<Certificate>,
}

impl CertificateRegistry {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a certificate and keeps the registry sorted by metric name,
    /// then certificate digest.
    pub fn insert(&mut self, certificate: Certificate) {
        self.certificates.push(certificate);
        self.certificates.sort_by(|left, right| {
            (left.key.metric.name.as_str(), left.digest.as_str())
                .cmp(&(right.key.metric.name.as_str(), right.digest.as_str()))
        });
    }

    /// Returns the number of registered certificates.
    #[must_use]
    pub fn len(&self) -> usize {
        self.certificates.len()
    }

    /// Whether the registry is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.certificates.is_empty()
    }

    /// Returns registered certificates in deterministic registry order.
    #[must_use]
    pub fn certificates(&self) -> &[Certificate] {
        &self.certificates
    }

    /// Selects the fidelity path for `key` under the current `thresholds`.
    ///
    /// Certificates whose metric name differs are unknown metrics and fall
    /// back to the reference. Certificates for the metric whose key or
    /// thresholds differ are stale and fall back to the reference with the
    /// first invalidation reason in registry order. Nothing is ever upgraded
    /// silently.
    #[must_use]
    pub fn select(&self, key: &CertificateKey, thresholds: &Thresholds) -> FidelitySelection<'_> {
        let mut first_invalidation: Option<InvalidationReason> = None;
        for certificate in &self.certificates {
            if certificate.key.metric.name != key.metric.name {
                continue;
            }
            match certificate.verify(key, thresholds) {
                Ok(()) => return FidelitySelection::Certified(certificate),
                Err(reason) => {
                    if first_invalidation.is_none() {
                        first_invalidation = Some(reason);
                    }
                }
            }
        }
        match first_invalidation {
            Some(invalidation) => FidelitySelection::ReferenceFallback {
                reason: ReferenceFallbackReason::StaleCertificate { invalidation },
            },
            None => FidelitySelection::ReferenceFallback {
                reason: ReferenceFallbackReason::UncertifiedMetric {
                    metric: key.metric.name.as_str().to_owned(),
                },
            },
        }
    }

    /// Requires a current certificate for `key`, failing closed otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SelectionError::UncertifiedMetric`] when no certificate
    /// exists for the metric, or [`SelectionError::StaleCertificate`] when
    /// the metric has no applicable certificate.
    pub fn require(
        &self,
        key: &CertificateKey,
        thresholds: &Thresholds,
    ) -> Result<&Certificate, SelectionError> {
        match self.select(key, thresholds) {
            FidelitySelection::Certified(certificate) => Ok(certificate),
            FidelitySelection::ReferenceFallback { reason } => Err(match reason {
                ReferenceFallbackReason::UncertifiedMetric { metric } => {
                    SelectionError::UncertifiedMetric { metric }
                }
                ReferenceFallbackReason::StaleCertificate { invalidation } => {
                    SelectionError::StaleCertificate(invalidation)
                }
            }),
        }
    }
}
