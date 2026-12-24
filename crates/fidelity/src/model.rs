//! Shared fidelity vocabulary: targets, profiles, predeclared thresholds,
//! certificate keys, invalidation reasons and fail-closed errors.
//!
//! Nothing here reads a clock, touches the network or keeps global state.
//! Runtime cost is expressed only in caller-supplied integer CPU and action
//! units ([`sim_experiment::manifest::ResourceUsage`]).

use std::fmt;

use sim_core::rng::BoundError;
use sim_evidence::model::SchemaError;
use sim_evidence::qualify::QualificationRefusal;
use sim_experiment::canonical::JsonError;
use sim_experiment::manifest::{
    EngineIdentity, MetricDirection, RulesetIdentity, SeedPair, SplitRole,
};
use sim_experiment::split::SplitError;
use sim_experiment::stats::StatsError;

/// Schema version written into fidelity certificates and audit records.
pub const SCHEMA_VERSION: u32 = 1;

/// Schema identifier for fidelity certificates.
pub const CERTIFICATE_SCHEMA: &str = "simlib.fidelity.certificate";

/// Schema identifier for audit sample records.
pub const AUDIT_SCHEMA: &str = "simlib.fidelity.audit";

/// Version of the deterministic audit sampling algorithm.
pub const AUDIT_ALGORITHM_VERSION: u32 = 1;

/// Maximum length in bytes of a validated fidelity token.
const TOKEN_MAX_LEN: usize = 64;

pub(crate) fn validate_token(value: &str, kind: &'static str) -> Result<(), FidelityError> {
    let valid = !value.is_empty()
        && value.len() <= TOKEN_MAX_LEN
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b':'));
    if valid {
        Ok(())
    } else {
        Err(FidelityError::InvalidToken {
            kind,
            value: String::from(value),
        })
    }
}

/// Fail-closed fidelity error.
#[derive(Debug, Clone, PartialEq)]
pub enum FidelityError {
    /// A token is empty, too long or contains characters outside
    /// `A-Za-z0-9._:-`.
    InvalidToken {
        /// Kind of token that failed validation.
        kind: &'static str,
        /// Rejected text.
        value: String,
    },
    /// A number is nonfinite or outside its declared range.
    InvalidNumber {
        /// Field that failed validation.
        field: &'static str,
        /// Failure reason.
        reason: &'static str,
    },
    /// The same declared seed pair appears twice in one study.
    DuplicateUnit {
        /// Control seed of the repeated pair.
        control_seed: u64,
        /// Intervention seed of the repeated pair.
        intervention_seed: u64,
    },
    /// A declared seed pair is malformed (matched arms with unequal seeds).
    InvalidUnit {
        /// Control seed of the malformed pair.
        control_seed: u64,
        /// Intervention seed of the malformed pair.
        intervention_seed: u64,
        /// Failure reason.
        reason: &'static str,
    },
    /// An observation or interval bound is NaN or infinite.
    NonFiniteValue {
        /// Control seed of the unit carrying the value.
        control_seed: u64,
        /// Arm that supplied the value.
        arm: ArmKind,
    },
    /// A supplied uncertainty interval is malformed (nonfinite bound or
    /// `lower > upper`).
    InvalidInterval {
        /// Control seed of the unit carrying the interval.
        control_seed: u64,
        /// Arm that supplied the interval.
        arm: ArmKind,
    },
    /// A usable pair has a measurement but no decision on one arm.
    MissingDecision {
        /// Control seed of the unit.
        control_seed: u64,
        /// Arm missing the decision.
        arm: ArmKind,
    },
    /// The evaluation received no paired records.
    EmptyStudy,
    /// Fewer than two usable pairs remain, so the paired effect error is not
    /// defined.
    InsufficientUsablePairs {
        /// Usable pair count.
        usable: usize,
        /// Minimum required count.
        required: usize,
    },
    /// All reference measurements are identical, so the standardized effect
    /// size error is undefined.
    ZeroReferenceSpread,
    /// Summing caller-supplied cost units overflowed `u64`.
    CostOverflow,
    /// The evaluation target differs from the certificate key's metric or
    /// horizon.
    EvaluationTargetMismatch {
        /// Target declared by the certificate key.
        expected: EvaluationTarget,
        /// Target recorded by the evaluation.
        found: EvaluationTarget,
    },
    /// The certificate key's frozen split identity differs from the bound
    /// split catalog.
    SplitIdentityMismatch {
        /// Split identity recorded in the key.
        key: SplitIdentity,
        /// Identity of the bound catalog.
        catalog: SplitIdentity,
    },
    /// A profile was assessed against a split role it may not use.
    SplitRoleMismatch {
        /// Profile that was assessed.
        profile: ProfileKind,
        /// Split role the profile requires.
        required: SplitRole,
        /// Split role supplied by the caller.
        found: SplitRole,
    },
    /// A development/screening evaluation touched holdout seeds or used the
    /// holdout split directly.
    HoldoutTuningViolation {
        /// First canonically ordered holdout pair that was supplied.
        pair: SeedPair,
    },
    /// The supplied evaluation units are not exactly the frozen population of
    /// the bound split role.
    SplitPopulationMismatch {
        /// Role whose declared population was checked.
        role: SplitRole,
        /// Number of pairs declared for the role.
        declared: usize,
        /// Number of pairs supplied by the evaluation.
        supplied: usize,
        /// Declared pairs missing from the evaluation.
        missing: usize,
        /// Supplied pairs not declared for the role.
        unexpected: usize,
    },
    /// A split catalog operation failed.
    Split(SplitError),
    /// Canonical JSON encoding of a fidelity record failed.
    Serialization(JsonError),
    /// Building the certificate evidence bundle failed schema validation.
    EvidenceSchema(SchemaError),
    /// The certificate evidence bundle was refused by `sim-evidence`.
    EvidenceRefused(QualificationRefusal),
    /// A certificate summary required a value that the evaluation did not
    /// produce.
    IncompleteEvaluation {
        /// Missing summary field.
        field: &'static str,
    },
    /// The audit sampler received an empty screened-out population.
    EmptyAuditPopulation,
    /// The audit rate is below the 20% floor, above 100% or nonfinite.
    AuditRateOutOfRange {
        /// Rejected rate.
        rate: f64,
        /// Failure reason.
        reason: &'static str,
    },
    /// The screened-out population repeats a candidate id.
    DuplicateAuditCandidate {
        /// Repeated candidate id.
        id: String,
    },
    /// An audit population entry carries no rejection reasons, so it was not
    /// screened out by the promotion policy.
    UnscreenedAuditCandidate {
        /// Candidate id that was not screened out.
        id: String,
    },
    /// Audit findings do not cover exactly the selected candidates.
    AuditFindingMismatch {
        /// Failure reason.
        reason: &'static str,
    },
    /// Bounded sampling rejected a zero bound.
    Sampling(BoundError),
    /// A paired-statistics helper failed.
    Statistics(StatsError),
}

impl fmt::Display for FidelityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidToken { kind, value } => {
                write!(f, "invalid-token kind={kind} value={value}")
            }
            Self::InvalidNumber { field, reason } => {
                write!(f, "invalid-number field={field} reason={reason}")
            }
            Self::DuplicateUnit {
                control_seed,
                intervention_seed,
            } => write!(
                f,
                "duplicate-unit control={control_seed} intervention={intervention_seed}"
            ),
            Self::InvalidUnit {
                control_seed,
                intervention_seed,
                reason,
            } => write!(
                f,
                "invalid-unit control={control_seed} intervention={intervention_seed} reason={reason}"
            ),
            Self::NonFiniteValue { control_seed, arm } => {
                write!(
                    f,
                    "non-finite-value unit={control_seed} arm={}",
                    arm.label()
                )
            }
            Self::InvalidInterval { control_seed, arm } => {
                write!(
                    f,
                    "invalid-interval unit={control_seed} arm={}",
                    arm.label()
                )
            }
            Self::MissingDecision { control_seed, arm } => {
                write!(
                    f,
                    "missing-decision unit={control_seed} arm={}",
                    arm.label()
                )
            }
            Self::EmptyStudy => f.write_str("empty-study"),
            Self::InsufficientUsablePairs { usable, required } => write!(
                f,
                "insufficient-usable-pairs usable={usable} required={required}"
            ),
            Self::ZeroReferenceSpread => f.write_str("zero-reference-spread"),
            Self::CostOverflow => f.write_str("cost-overflow"),
            Self::EvaluationTargetMismatch { expected, found } => write!(
                f,
                "evaluation-target-mismatch expected={expected} found={found}"
            ),
            Self::SplitIdentityMismatch { key, catalog } => {
                write!(f, "split-identity-mismatch key={key} catalog={catalog}")
            }
            Self::SplitRoleMismatch {
                profile,
                required,
                found,
            } => write!(
                f,
                "split-role-mismatch profile={} required={} found={}",
                profile.label(),
                required.as_str(),
                found.as_str()
            ),
            Self::HoldoutTuningViolation { pair } => write!(
                f,
                "holdout-tuning-violation pair=({}, {}, {})",
                pair.control_seed,
                pair.intervention_seed,
                pair.matching.as_str()
            ),
            Self::SplitPopulationMismatch {
                role,
                declared,
                supplied,
                missing,
                unexpected,
            } => write!(
                f,
                "split-population-mismatch role={} declared={declared} supplied={supplied} missing={missing} unexpected={unexpected}",
                role.as_str()
            ),
            Self::Split(error) => write!(f, "split-error: {error}"),
            Self::Serialization(error) => write!(f, "serialization-error: {error}"),
            Self::EvidenceSchema(error) => write!(f, "evidence-schema: {error}"),
            Self::EvidenceRefused(refusal) => write!(f, "evidence-refused: {refusal}"),
            Self::IncompleteEvaluation { field } => {
                write!(f, "incomplete-evaluation field={field}")
            }
            Self::EmptyAuditPopulation => f.write_str("empty-audit-population"),
            Self::AuditRateOutOfRange { rate, reason } => {
                write!(f, "audit-rate-out-of-range rate={rate} reason={reason}")
            }
            Self::DuplicateAuditCandidate { id } => {
                write!(f, "duplicate-audit-candidate id={id}")
            }
            Self::UnscreenedAuditCandidate { id } => {
                write!(f, "unscreened-audit-candidate id={id}")
            }
            Self::AuditFindingMismatch { reason } => {
                write!(f, "audit-finding-mismatch reason={reason}")
            }
            Self::Sampling(error) => write!(f, "sampling-error: {error}"),
            Self::Statistics(error) => write!(f, "statistics-error: {error:?}"),
        }
    }
}

impl std::error::Error for FidelityError {}

/// Which arm of a paired unit supplied an observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArmKind {
    /// Full reference arm; the truth for a fidelity study.
    Reference,
    /// Approximate candidate arm being qualified.
    Candidate,
}

impl ArmKind {
    /// Returns the canonical lowercase label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Candidate => "candidate",
        }
    }
}

impl fmt::Display for ArmKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Kind of fidelity profile.
///
/// The two kinds are separated so that a development screening result can
/// never be presented as a production adaptive-resolution qualification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProfileKind {
    /// Development screening: runs on the frozen tuning split only and never
    /// authorizes production resolution.
    DevelopmentScreening,
    /// Production adaptive resolution: requires the frozen qualification
    /// split.
    ProductionAdaptive,
}

impl ProfileKind {
    /// Returns the canonical lowercase label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DevelopmentScreening => "development-screening",
            Self::ProductionAdaptive => "production-adaptive",
        }
    }

    /// Returns the split role a certificate under this profile kind must be
    /// evaluated on.
    #[must_use]
    pub const fn required_role(self) -> SplitRole {
        match self {
            Self::DevelopmentScreening => SplitRole::Tuning,
            Self::ProductionAdaptive => SplitRole::Qualification,
        }
    }
}

impl fmt::Display for ProfileKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Named fidelity profile.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Profile {
    name: String,
    kind: ProfileKind,
}

impl Profile {
    /// Builds a development screening profile.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::InvalidToken`] for an invalid name.
    pub fn development_screening(name: &str) -> Result<Self, FidelityError> {
        validate_token(name, "profile name")?;
        Ok(Self {
            name: name.to_owned(),
            kind: ProfileKind::DevelopmentScreening,
        })
    }

    /// Builds a production adaptive-resolution profile.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::InvalidToken`] for an invalid name.
    pub fn production_adaptive(name: &str) -> Result<Self, FidelityError> {
        validate_token(name, "profile name")?;
        Ok(Self {
            name: name.to_owned(),
            kind: ProfileKind::ProductionAdaptive,
        })
    }

    /// Returns the profile name token.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the profile kind.
    #[must_use]
    pub const fn kind(&self) -> ProfileKind {
        self.kind
    }
}

impl fmt::Display for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.kind.label(), self.name)
    }
}

/// Frozen scenario population token.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScenarioPopulation(String);

impl ScenarioPopulation {
    /// Builds a scenario population token.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::InvalidToken`] for an invalid name.
    pub fn new(name: &str) -> Result<Self, FidelityError> {
        validate_token(name, "scenario population")?;
        Ok(Self(name.to_owned()))
    }

    /// Returns the token text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ScenarioPopulation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Intervention class token (for example a policy-change family).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InterventionClass(String);

impl InterventionClass {
    /// Builds an intervention class token.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::InvalidToken`] for an invalid name.
    pub fn new(name: &str) -> Result<Self, FidelityError> {
        validate_token(name, "intervention class")?;
        Ok(Self(name.to_owned()))
    }

    /// Returns the token text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for InterventionClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Metric name token.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MetricName(String);

impl MetricName {
    /// Builds a metric name token.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::InvalidToken`] for an invalid name.
    pub fn new(name: &str) -> Result<Self, FidelityError> {
        validate_token(name, "metric name")?;
        Ok(Self(name.to_owned()))
    }

    /// Returns the token text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for MetricName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Class of a metric, used to key certificates and to select decision rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MetricClass {
    /// A critical invariant: zero false acceptances are tolerated regardless
    /// of the declared false-acceptance threshold.
    CriticalInvariant,
    /// A metric that informs accept/reject decisions.
    DecisionSupport,
    /// A diagnostic metric reported alongside decisions.
    Diagnostic,
}

impl MetricClass {
    /// Returns the canonical lowercase label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::CriticalInvariant => "critical-invariant",
            Self::DecisionSupport => "decision-support",
            Self::Diagnostic => "diagnostic",
        }
    }
}

impl fmt::Display for MetricClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Horizon, in positive integer simulation steps, at which a metric was
/// evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Horizon(u64);

impl Horizon {
    /// Builds a positive horizon in simulation steps.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::InvalidNumber`] when `steps` is zero.
    pub fn new(steps: u64) -> Result<Self, FidelityError> {
        if steps == 0 {
            return Err(FidelityError::InvalidNumber {
                field: "horizon",
                reason: "must be at least one step",
            });
        }
        Ok(Self(steps))
    }

    /// Returns the horizon length in steps.
    #[must_use]
    pub const fn steps(self) -> u64 {
        self.0
    }
}

impl fmt::Display for Horizon {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Identity of one measured metric: name, class and improvement direction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetricIdentity {
    /// Metric name token.
    pub name: MetricName,
    /// Metric class.
    pub class: MetricClass,
    /// Improvement direction (from the experiment contract).
    pub direction: MetricDirection,
}

impl MetricIdentity {
    /// Builds a validated metric identity.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::InvalidToken`] for an invalid name.
    pub fn new(
        name: &str,
        class: MetricClass,
        direction: MetricDirection,
    ) -> Result<Self, FidelityError> {
        Ok(Self {
            name: MetricName::new(name)?,
            class,
            direction,
        })
    }
}

impl fmt::Display for MetricIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}/{}:{}",
            self.name,
            self.class.label(),
            self.direction.as_str()
        )
    }
}

/// Metric identity plus the horizon it was evaluated at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvaluationTarget {
    /// Metric identity.
    pub metric: MetricIdentity,
    /// Horizon in simulation steps.
    pub horizon: Horizon,
}

impl fmt::Display for EvaluationTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@h{}", self.metric, self.horizon.steps())
    }
}

/// Identity of a frozen split catalog: name and version.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SplitIdentity {
    /// Split name token.
    pub name: String,
    /// Split version; must be at least one.
    pub version: u32,
}

impl SplitIdentity {
    /// Builds a split identity.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::InvalidNumber`] when `version` is zero, or
    /// [`FidelityError::InvalidToken`] for an invalid name.
    pub fn new(name: &str, version: u32) -> Result<Self, FidelityError> {
        validate_token(name, "split name")?;
        if version == 0 {
            return Err(FidelityError::InvalidNumber {
                field: "split version",
                reason: "must be at least one",
            });
        }
        Ok(Self {
            name: name.to_owned(),
            version,
        })
    }
}

impl fmt::Display for SplitIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@v{}", self.name, self.version)
    }
}

/// Utility weights for accept/reject decisions.
///
/// `true_accept` and `true_reject` must be positive so that the reference
/// decision utility is positive; the false-decision weights are typically
/// non-positive penalties.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UtilityWeights {
    /// Utility of accepting when the reference accepts.
    pub true_accept: f64,
    /// Utility of rejecting when the reference rejects.
    pub true_reject: f64,
    /// Utility of accepting when the reference rejects.
    pub false_accept: f64,
    /// Utility of rejecting when the reference accepts.
    pub false_reject: f64,
}

impl UtilityWeights {
    /// Validates the weights.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::InvalidNumber`] for a nonfinite weight or a
    /// nonpositive `true_accept`/`true_reject`.
    pub fn validate(&self) -> Result<(), FidelityError> {
        for (field, value) in [
            ("utility.true_accept", self.true_accept),
            ("utility.true_reject", self.true_reject),
            ("utility.false_accept", self.false_accept),
            ("utility.false_reject", self.false_reject),
        ] {
            if !value.is_finite() {
                return Err(FidelityError::InvalidNumber {
                    field,
                    reason: "must be finite",
                });
            }
        }
        if self.true_accept <= 0.0 {
            return Err(FidelityError::InvalidNumber {
                field: "utility.true_accept",
                reason: "must be positive",
            });
        }
        if self.true_reject <= 0.0 {
            return Err(FidelityError::InvalidNumber {
                field: "utility.true_reject",
                reason: "must be positive",
            });
        }
        Ok(())
    }
}

/// Predeclared promotion thresholds.
///
/// Every bound is inclusive: an observed value passes when it is equal to the
/// bound. Thresholds are part of the certificate identity, so changing any
/// field invalidates prior certificates until requalified.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thresholds {
    /// Maximum standardized paired effect size error.
    pub max_effect_size_error: f64,
    /// Minimum sign agreement rate in `[0, 1]`.
    pub min_sign_agreement: f64,
    /// Maximum false acceptance rate in `[0, 1]`.
    pub max_false_acceptance_rate: f64,
    /// Maximum false rejection rate in `[0, 1]`.
    pub max_false_rejection_rate: f64,
    /// Minimum interval coverage rate in `[0, 1]`.
    pub min_interval_coverage: f64,
    /// Minimum candidate-to-reference decision utility ratio.
    pub min_decision_utility_ratio: f64,
    /// Maximum candidate-to-reference CPU unit ratio.
    pub max_cpu_cost_ratio: f64,
    /// Maximum candidate-to-reference action unit ratio.
    pub max_action_cost_ratio: f64,
    /// Maximum missing pair fraction in `[0, 1]`.
    pub max_missing_fraction: f64,
    /// Utility weights used to compute decision utility.
    pub utility: UtilityWeights,
}

impl Thresholds {
    /// Validates every threshold and utility weight.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::InvalidNumber`] naming the first invalid
    /// field.
    pub fn validate(&self) -> Result<(), FidelityError> {
        let rates: [(&'static str, f64); 5] = [
            ("min_sign_agreement", self.min_sign_agreement),
            ("max_false_acceptance_rate", self.max_false_acceptance_rate),
            ("max_false_rejection_rate", self.max_false_rejection_rate),
            ("min_interval_coverage", self.min_interval_coverage),
            ("max_missing_fraction", self.max_missing_fraction),
        ];
        for (field, value) in rates {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(FidelityError::InvalidNumber {
                    field,
                    reason: "must be finite in [0, 1]",
                });
            }
        }
        if !self.max_effect_size_error.is_finite() || self.max_effect_size_error < 0.0 {
            return Err(FidelityError::InvalidNumber {
                field: "max_effect_size_error",
                reason: "must be finite and nonnegative",
            });
        }
        if !self.min_decision_utility_ratio.is_finite() || self.min_decision_utility_ratio < 0.0 {
            return Err(FidelityError::InvalidNumber {
                field: "min_decision_utility_ratio",
                reason: "must be finite and nonnegative",
            });
        }
        for (field, value) in [
            ("max_cpu_cost_ratio", self.max_cpu_cost_ratio),
            ("max_action_cost_ratio", self.max_action_cost_ratio),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(FidelityError::InvalidNumber {
                    field,
                    reason: "must be finite and nonnegative",
                });
            }
        }
        self.utility.validate()
    }

    /// Returns the name of the first threshold field (in documented order)
    /// that differs between two predeclared threshold sets.
    #[must_use]
    pub fn first_difference(&self, other: &Self) -> Option<&'static str> {
        if self.max_effect_size_error != other.max_effect_size_error {
            return Some("max_effect_size_error");
        }
        if self.min_sign_agreement != other.min_sign_agreement {
            return Some("min_sign_agreement");
        }
        if self.max_false_acceptance_rate != other.max_false_acceptance_rate {
            return Some("max_false_acceptance_rate");
        }
        if self.max_false_rejection_rate != other.max_false_rejection_rate {
            return Some("max_false_rejection_rate");
        }
        if self.min_interval_coverage != other.min_interval_coverage {
            return Some("min_interval_coverage");
        }
        if self.min_decision_utility_ratio != other.min_decision_utility_ratio {
            return Some("min_decision_utility_ratio");
        }
        if self.max_cpu_cost_ratio != other.max_cpu_cost_ratio {
            return Some("max_cpu_cost_ratio");
        }
        if self.max_action_cost_ratio != other.max_action_cost_ratio {
            return Some("max_action_cost_ratio");
        }
        if self.max_missing_fraction != other.max_missing_fraction {
            return Some("max_missing_fraction");
        }
        if self.utility.true_accept != other.utility.true_accept {
            return Some("utility.true_accept");
        }
        if self.utility.true_reject != other.utility.true_reject {
            return Some("utility.true_reject");
        }
        if self.utility.false_accept != other.utility.false_accept {
            return Some("utility.false_accept");
        }
        if self.utility.false_reject != other.utility.false_reject {
            return Some("utility.false_reject");
        }
        None
    }
}

/// Certificate key: the identities a certificate is bound to.
///
/// A certificate is valid only for exactly this key and the predeclared
/// thresholds it was issued with. Changing the engine, ruleset, profile,
/// scenario population, horizon, metric (name, class or direction),
/// intervention class, frozen split identity or thresholds invalidates it
/// until requalified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CertificateKey {
    /// Engine identity (candidate engine name and version).
    pub engine: EngineIdentity,
    /// Ruleset identity.
    pub ruleset: RulesetIdentity,
    /// Fidelity profile.
    pub profile: Profile,
    /// Frozen scenario population.
    pub scenario_population: ScenarioPopulation,
    /// Horizon in simulation steps.
    pub horizon: Horizon,
    /// Metric identity.
    pub metric: MetricIdentity,
    /// Intervention class.
    pub intervention_class: InterventionClass,
    /// Frozen split identity the qualification ran on.
    pub split: SplitIdentity,
}

impl CertificateKey {
    /// Builds a validated certificate key.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::InvalidToken`] when an engine or ruleset name
    /// or version is not a valid token.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        engine: EngineIdentity,
        ruleset: RulesetIdentity,
        profile: Profile,
        scenario_population: ScenarioPopulation,
        horizon: Horizon,
        metric: MetricIdentity,
        intervention_class: InterventionClass,
        split: SplitIdentity,
    ) -> Result<Self, FidelityError> {
        validate_token(&engine.name, "engine name")?;
        validate_token(&engine.version, "engine version")?;
        validate_token(&ruleset.name, "ruleset name")?;
        validate_token(&ruleset.version, "ruleset version")?;
        Ok(Self {
            engine,
            ruleset,
            profile,
            scenario_population,
            horizon,
            metric,
            intervention_class,
            split,
        })
    }

    /// Returns the evaluation target this key binds.
    #[must_use]
    pub fn target(&self) -> EvaluationTarget {
        EvaluationTarget {
            metric: self.metric.clone(),
            horizon: self.horizon,
        }
    }

    /// Returns the first identity difference between this key and `current`,
    /// in documented check order, or `None` when they are identical.
    ///
    /// The check order is engine, ruleset, profile, scenario population,
    /// horizon, metric name, metric class, metric direction, intervention
    /// class and split identity.
    #[must_use]
    pub fn invalidation_against(&self, current: &Self) -> Option<InvalidationReason> {
        if self.engine != current.engine {
            return Some(InvalidationReason::EngineChanged {
                certified: format_identity(&self.engine),
                current: format_identity(&current.engine),
            });
        }
        if self.ruleset != current.ruleset {
            return Some(InvalidationReason::RulesetChanged {
                certified: format_ruleset(&self.ruleset),
                current: format_ruleset(&current.ruleset),
            });
        }
        if self.profile != current.profile {
            return Some(InvalidationReason::ProfileChanged {
                certified: self.profile.to_string(),
                current: current.profile.to_string(),
            });
        }
        if self.scenario_population != current.scenario_population {
            return Some(InvalidationReason::ScenarioPopulationChanged {
                certified: self.scenario_population.to_string(),
                current: current.scenario_population.to_string(),
            });
        }
        if self.horizon != current.horizon {
            return Some(InvalidationReason::HorizonChanged {
                certified: self.horizon,
                current: current.horizon,
            });
        }
        if self.metric.name != current.metric.name {
            return Some(InvalidationReason::MetricChanged {
                certified: self.metric.name.to_string(),
                current: current.metric.name.to_string(),
            });
        }
        if self.metric.class != current.metric.class {
            return Some(InvalidationReason::MetricClassChanged {
                certified: self.metric.class,
                current: current.metric.class,
            });
        }
        if self.metric.direction != current.metric.direction {
            return Some(InvalidationReason::MetricDirectionChanged {
                certified: self.metric.direction,
                current: current.metric.direction,
            });
        }
        if self.intervention_class != current.intervention_class {
            return Some(InvalidationReason::InterventionClassChanged {
                certified: self.intervention_class.to_string(),
                current: current.intervention_class.to_string(),
            });
        }
        if self.split != current.split {
            return Some(InvalidationReason::SplitChanged {
                certified: self.split.to_string(),
                current: current.split.to_string(),
            });
        }
        None
    }
}

fn format_identity(identity: &EngineIdentity) -> String {
    format!("{}:{}", identity.name, identity.version)
}

fn format_ruleset(identity: &RulesetIdentity) -> String {
    format!("{}:{}", identity.name, identity.version)
}

/// Why a previously issued certificate no longer applies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidationReason {
    /// Engine identity changed.
    EngineChanged {
        /// Certified identity text.
        certified: String,
        /// Current identity text.
        current: String,
    },
    /// Ruleset identity changed.
    RulesetChanged {
        /// Certified identity text.
        certified: String,
        /// Current identity text.
        current: String,
    },
    /// Profile changed.
    ProfileChanged {
        /// Certified profile text.
        certified: String,
        /// Current profile text.
        current: String,
    },
    /// Scenario population changed.
    ScenarioPopulationChanged {
        /// Certified population.
        certified: String,
        /// Current population.
        current: String,
    },
    /// Horizon changed.
    HorizonChanged {
        /// Certified horizon.
        certified: Horizon,
        /// Current horizon.
        current: Horizon,
    },
    /// Metric name changed.
    MetricChanged {
        /// Certified metric name.
        certified: String,
        /// Current metric name.
        current: String,
    },
    /// Metric class changed.
    MetricClassChanged {
        /// Certified class.
        certified: MetricClass,
        /// Current class.
        current: MetricClass,
    },
    /// Metric improvement direction changed.
    MetricDirectionChanged {
        /// Certified direction.
        certified: MetricDirection,
        /// Current direction.
        current: MetricDirection,
    },
    /// Intervention class changed.
    InterventionClassChanged {
        /// Certified class.
        certified: String,
        /// Current class.
        current: String,
    },
    /// Frozen split identity changed.
    SplitChanged {
        /// Certified split identity.
        certified: String,
        /// Current split identity.
        current: String,
    },
    /// Predeclared thresholds changed in the named first differing field.
    ThresholdsChanged {
        /// First threshold field that differs.
        field: &'static str,
    },
}

impl fmt::Display for InvalidationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EngineChanged { certified, current } => {
                write!(f, "engine-changed certified={certified} current={current}")
            }
            Self::RulesetChanged { certified, current } => {
                write!(f, "ruleset-changed certified={certified} current={current}")
            }
            Self::ProfileChanged { certified, current } => {
                write!(f, "profile-changed certified={certified} current={current}")
            }
            Self::ScenarioPopulationChanged { certified, current } => write!(
                f,
                "scenario-population-changed certified={certified} current={current}"
            ),
            Self::HorizonChanged { certified, current } => write!(
                f,
                "horizon-changed certified={} current={}",
                certified.steps(),
                current.steps()
            ),
            Self::MetricChanged { certified, current } => {
                write!(f, "metric-changed certified={certified} current={current}")
            }
            Self::MetricClassChanged { certified, current } => write!(
                f,
                "metric-class-changed certified={certified} current={current}"
            ),
            Self::MetricDirectionChanged { certified, current } => write!(
                f,
                "metric-direction-changed certified={} current={}",
                certified.as_str(),
                current.as_str()
            ),
            Self::InterventionClassChanged { certified, current } => write!(
                f,
                "intervention-class-changed certified={certified} current={current}"
            ),
            Self::SplitChanged { certified, current } => {
                write!(f, "split-changed certified={certified} current={current}")
            }
            Self::ThresholdsChanged { field } => {
                write!(f, "thresholds-changed field={field}")
            }
        }
    }
}

/// Why a metric must fall back to the reference implementation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReferenceFallbackReason {
    /// No certificate exists for this metric: unknown or unqualified metrics
    /// always use the reference.
    UncertifiedMetric {
        /// Metric name that was requested.
        metric: String,
    },
    /// A certificate exists for the metric but is stale or not applicable.
    StaleCertificate {
        /// First invalidation reason found in deterministic registry order.
        invalidation: InvalidationReason,
    },
}

impl fmt::Display for ReferenceFallbackReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UncertifiedMetric { metric } => write!(f, "uncertified-metric metric={metric}"),
            Self::StaleCertificate { invalidation } => {
                write!(f, "stale-certificate: {invalidation}")
            }
        }
    }
}
