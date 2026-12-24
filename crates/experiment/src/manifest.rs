//! Typed, immutable experiment manifests and fail-closed validation.
//!
//! An [`crate::manifest::ExperimentManifest`] records every prescribed design field: schema and
//! version, engine and ruleset identities, initial checkpoint and content
//! digests, intervention and control arms, the seed population and split
//! identity, RNG namespace, fidelity, metrics and direction, matched
//! CPU/action budgets, stopping rule, uncertainty method, decision threshold,
//! environment and provenance. It is validated once at construction and
//! exposes no mutation. Validation fails closed on missing or duplicate seed
//! pairs, reused seed values, duplicate metrics, nonfinite parameters, invalid
//! ranges, unsupported schema/version values and mismatched arm budgets.
//!
//! # Semantic identity vs audit metadata
//!
//! Two canonical encodings are derived:
//!
//! - the *semantic* encoding covers the experiment design (schema, identities,
//!   digests, arms, split, seed population, namespace, fidelity, metrics,
//!   budgets, stopping rule, uncertainty, decision threshold and estimator
//!   version). Its digest feeds semantic run IDs, so changing a declared
//!   execution environment or provenance note does not rename runs;
//! - the *full* encoding appends the declared environment and provenance
//!   fields and its digest is carried in execution receipts as audit metadata.
//!
//! Seed pairs and metrics are canonically ordered inside both encodings
//! (seed pairs by `(control_seed, intervention_seed, matching)`, metrics by
//! name), so declaration order does not alter identity. Floats use fixed
//! [`crate::canonical::CANONICAL_DECIMAL_PLACES`] precision.

use std::fmt;

use crate::canonical::{CANONICAL_DECIMAL_PLACES, JsonError, JsonWriter, fnv1a64_digest};
use crate::stats::MultipleComparison;

/// Schema identifier for experiment manifests.
pub const MANIFEST_SCHEMA: &str = "simlib.experiment.manifest";
/// Supported experiment manifest schema version.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Role an arm or seed pair plays in an experiment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArmRole {
    /// Baseline arm.
    Control,
    /// Treated or accelerated arm compared against the control.
    Intervention,
}

impl ArmRole {
    /// Returns the canonical lowercase code for the arm.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Intervention => "intervention",
        }
    }
}

/// Sealed split role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SplitRole {
    /// Development tuning seeds; may be reused for iteration.
    Tuning,
    /// Qualification seeds used to establish behavior before holdout.
    Qualification,
    /// Sealed confirmation seeds; never valid for tuning.
    Holdout,
}

impl SplitRole {
    /// Returns the canonical lowercase code for the split role.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tuning => "tuning",
            Self::Qualification => "qualification",
            Self::Holdout => "holdout",
        }
    }
}

/// Declares how the two seed values of a pair relate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SeedMatching {
    /// Both arms are driven by the same declared exogenous seed by design.
    MatchedExogenous,
    /// Arms use independently declared seeds; equal numeric values do not
    /// implicitly claim matched random streams.
    IndependentSeeds,
}

impl SeedMatching {
    /// Returns the canonical lowercase code for the matching mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MatchedExogenous => "matched_exogenous",
            Self::IndependentSeeds => "independent_seeds",
        }
    }
}

/// One independent paired replication unit: matched control and intervention
/// seeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SeedPair {
    /// Seed used by the control arm.
    pub control_seed: u64,
    /// Seed used by the intervention arm.
    pub intervention_seed: u64,
    /// Explicit matching declaration.
    pub matching: SeedMatching,
}

impl SeedPair {
    /// Builds a pair whose arms share one seed by design.
    #[must_use]
    pub const fn matched(seed: u64) -> Self {
        Self {
            control_seed: seed,
            intervention_seed: seed,
            matching: SeedMatching::MatchedExogenous,
        }
    }

    /// Builds a pair with two independently declared seeds.
    #[must_use]
    pub const fn independent(control_seed: u64, intervention_seed: u64) -> Self {
        Self {
            control_seed,
            intervention_seed,
            matching: SeedMatching::IndependentSeeds,
        }
    }
}

/// Fixed-width content digest identity (`algorithm` plus lowercase hex value).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Digest {
    /// Digest algorithm identifier, for example `fnv1a64`.
    pub algorithm: String,
    /// Even-length lowercase hexadecimal digest value.
    pub value: String,
}

impl Digest {
    /// Builds a digest identifier for raw bytes using FNV-1a 64.
    #[must_use]
    pub fn fnv1a64(bytes: &[u8]) -> Self {
        Self {
            algorithm: String::from("fnv1a64"),
            value: format!("{:016x}", crate::canonical::fnv1a64_hash(bytes)),
        }
    }

    /// Returns the fixed-width `algorithm:value` label.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{}:{}", self.algorithm, self.value)
    }
}

/// Engine identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineIdentity {
    /// Engine name token.
    pub name: String,
    /// Engine version token.
    pub version: String,
}

/// Ruleset identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RulesetIdentity {
    /// Ruleset name token.
    pub name: String,
    /// Ruleset version token.
    pub version: String,
}

/// Experimental arm label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arm {
    /// Short token identifying the arm.
    pub id: String,
    /// Human-readable description.
    pub description: String,
}

/// Split identity and the role this manifest evaluates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitDeclaration {
    /// Split name token.
    pub name: String,
    /// Split version; must be at least one.
    pub version: u32,
    /// Role this manifest is declared for.
    pub role: SplitRole,
}

/// RNG namespace identity (domain and stream allocation stay consumer-owned).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RngNamespace {
    /// Namespace name token.
    pub name: String,
    /// Namespace version; must be at least one.
    pub version: u32,
}

/// Simulation fidelity declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fidelity {
    /// Exact reference simulation.
    Reference,
    /// Approximate profile identified by a nonempty token.
    Approximate {
        /// Profile token.
        profile: String,
    },
}

impl Fidelity {
    /// Returns the canonical kind code.
    #[must_use]
    pub const fn kind_str(&self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Approximate { .. } => "approximate",
        }
    }

    /// Returns the profile token for approximate fidelity.
    #[must_use]
    pub fn profile(&self) -> Option<&str> {
        match self {
            Self::Reference => None,
            Self::Approximate { profile } => Some(profile),
        }
    }
}

/// Direction of improvement for a metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetricDirection {
    /// Larger values are better.
    HigherIsBetter,
    /// Smaller values are better.
    LowerIsBetter,
}

impl MetricDirection {
    /// Returns the canonical lowercase code for the direction.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HigherIsBetter => "higher_is_better",
            Self::LowerIsBetter => "lower_is_better",
        }
    }

    /// Orients a raw `intervention - control` difference so positive means
    /// improvement under this direction.
    #[must_use]
    pub const fn orient(self, difference: f64) -> f64 {
        match self {
            Self::HigherIsBetter => difference,
            Self::LowerIsBetter => -difference,
        }
    }

    /// Orients an interval on the raw difference into beneficial orientation.
    #[must_use]
    pub const fn orient_interval(self, lower: f64, upper: f64) -> (f64, f64) {
        match self {
            Self::HigherIsBetter => (lower, upper),
            Self::LowerIsBetter => (-upper, -lower),
        }
    }
}

/// Inclusive finite valid range for metric observations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricRange {
    /// Minimum valid value.
    pub min: f64,
    /// Maximum valid value.
    pub max: f64,
}

/// Metric declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricSpec {
    /// Unique metric name token.
    pub name: String,
    /// Unit of the metric value.
    pub unit: String,
    /// Improvement direction.
    pub direction: MetricDirection,
    /// Optional inclusive validity range for observed values.
    pub valid_range: Option<MetricRange>,
}

/// Resource budget for one run (CPU milliseconds and action count).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceBudget {
    /// Maximum CPU time in integer milliseconds; must be positive.
    pub cpu_millis: u64,
    /// Maximum action count; must be positive.
    pub actions: u64,
}

/// Observed resource usage of one run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceUsage {
    /// CPU time used in integer milliseconds.
    pub cpu_millis: u64,
    /// Actions used.
    pub actions: u64,
}

/// Resource dimension named by a budget failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceKind {
    /// CPU milliseconds.
    CpuMillis,
    /// Action count.
    Actions,
}

impl ResourceKind {
    /// Returns the canonical lowercase code for the resource.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CpuMillis => "cpu_millis",
            Self::Actions => "actions",
        }
    }
}

/// Concrete budget overrun.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetExceeded {
    /// Exceeded resource.
    pub resource: ResourceKind,
    /// Observed usage.
    pub used: u64,
    /// Allowed budget limit.
    pub limit: u64,
}

impl ResourceBudget {
    /// Validates observed usage against this budget.
    ///
    /// CPU is checked before actions for deterministic failure reporting.
    ///
    /// # Errors
    ///
    /// Returns [`BudgetExceeded`] when either resource exceeds its limit.
    pub fn validate_usage(&self, usage: ResourceUsage) -> Result<(), BudgetExceeded> {
        if usage.cpu_millis > self.cpu_millis {
            return Err(BudgetExceeded {
                resource: ResourceKind::CpuMillis,
                used: usage.cpu_millis,
                limit: self.cpu_millis,
            });
        }
        if usage.actions > self.actions {
            return Err(BudgetExceeded {
                resource: ResourceKind::Actions,
                used: usage.actions,
                limit: self.actions,
            });
        }
        Ok(())
    }
}

/// Matched budgets for both arms; validation requires exact equality.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArmBudgets {
    /// Budget for the intervention arm.
    pub intervention: ResourceBudget,
    /// Budget for the control arm.
    pub control: ResourceBudget,
}

/// Predeclared stopping rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoppingRule {
    /// Analyze once after every declared seed pair completes.
    FixedPopulation,
    /// Run every world for a fixed positive number of logical steps.
    FixedHorizon {
        /// Positive number of logical steps per run.
        steps: u64,
    },
}

impl StoppingRule {
    /// Returns the canonical kind code.
    #[must_use]
    pub const fn kind_str(self) -> &'static str {
        match self {
            Self::FixedPopulation => "fixed_population",
            Self::FixedHorizon { .. } => "fixed_horizon",
        }
    }

    /// Returns the fixed horizon in steps, if any.
    #[must_use]
    pub const fn steps(self) -> Option<u64> {
        match self {
            Self::FixedPopulation => None,
            Self::FixedHorizon { steps } => Some(steps),
        }
    }
}

/// Declared uncertainty method.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UncertaintyMethod {
    /// Positive number of bootstrap resamples.
    pub bootstrap_resamples: u32,
    /// Two-sided confidence level in `(0, 1)`.
    pub confidence_level: f64,
    /// Base seed for deterministic per-metric bootstrap streams.
    pub bootstrap_seed: u64,
    /// Multiple-comparison policy across planned metrics.
    pub multiple_comparison: MultipleComparison,
}

/// Predeclared decision threshold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecisionThreshold {
    /// Family-wise significance level in `(0, 1)`.
    pub alpha: f64,
    /// Minimum practical effect in metric units; finite and nonnegative.
    pub practical_effect: f64,
    /// Minimum fraction of declared pairs that must be usable; in `(0, 1]`.
    pub min_valid_pair_fraction: f64,
}

/// Declared target environment (not the actual runner machine, which lives in
/// execution receipts).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvironmentSpec {
    /// Target environment token/description.
    pub target: String,
    /// Toolchain identifier.
    pub toolchain: String,
    /// Must be true: simulation experiments are offline and deterministic.
    pub offline: bool,
}

/// Provenance declaration for the experiment inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProvenanceSpec {
    /// Origin of the synthetic or public inputs.
    pub origin: String,
    /// License classification.
    pub license: String,
}

/// Estimator convention selected for this experiment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EstimatorVersion {
    /// Current canonical estimators: linear-interpolation percentiles, exact
    /// sign test excluding ties, deterministic rejection-sampled bootstrap.
    StandardV1,
    /// Versioned compatibility adapter for legacy conventions (nearest-rank
    /// percentile, ties folded into the non-positive sign-test side, modulo
    /// bootstrap index sampling). Selected explicitly, never implicit.
    LegacyV1,
}

impl EstimatorVersion {
    /// Returns the canonical lowercase code for the estimator version.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StandardV1 => "standard_v1",
            Self::LegacyV1 => "legacy_v1",
        }
    }
}

/// Unvalidated manifest data accepted by [`ExperimentManifest::validate`].
#[derive(Debug, Clone, PartialEq)]
pub struct ManifestSpec {
    /// Manifest schema identifier; must equal [`MANIFEST_SCHEMA`].
    pub schema: String,
    /// Manifest schema version; must equal [`MANIFEST_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Engine identity.
    pub engine: EngineIdentity,
    /// Ruleset identity.
    pub ruleset: RulesetIdentity,
    /// Initial checkpoint digest.
    pub initial_checkpoint_digest: Digest,
    /// Initial content digest.
    pub initial_content_digest: Digest,
    /// Intervention arm definition.
    pub intervention: Arm,
    /// Control arm definition.
    pub control: Arm,
    /// Split identity and evaluated role.
    pub split: SplitDeclaration,
    /// Declared seed population (canonically ordered by validation).
    pub seed_population: Vec<SeedPair>,
    /// RNG namespace.
    pub rng_namespace: RngNamespace,
    /// Fidelity declaration.
    pub fidelity: Fidelity,
    /// Metric declarations and directions.
    pub metrics: Vec<MetricSpec>,
    /// Matched intervention/control resource budgets.
    pub budgets: ArmBudgets,
    /// Stopping rule.
    pub stopping_rule: StoppingRule,
    /// Uncertainty method.
    pub uncertainty: UncertaintyMethod,
    /// Decision threshold.
    pub decision_threshold: DecisionThreshold,
    /// Estimator convention.
    pub estimator: EstimatorVersion,
    /// Declared environment.
    pub environment: EnvironmentSpec,
    /// Provenance declaration.
    pub provenance: ProvenanceSpec,
}

/// Fail-closed manifest validation error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManifestError {
    /// Schema identifier was not supported.
    UnsupportedSchema {
        /// Found schema value.
        found: String,
    },
    /// Schema version was not supported.
    UnsupportedVersion {
        /// Found schema version.
        found: u32,
    },
    /// A field failed validation.
    InvalidField {
        /// Field name.
        field: &'static str,
        /// Failure reason.
        reason: &'static str,
    },
    /// A digest field failed validation.
    InvalidDigest {
        /// Field name.
        field: &'static str,
        /// Failure reason.
        reason: &'static str,
    },
    /// A floating-point parameter was NaN or infinite.
    NonFiniteParameter {
        /// Field name.
        field: &'static str,
    },
    /// A numeric parameter was out of its valid domain.
    InvalidParameter {
        /// Field name.
        field: &'static str,
        /// Failure reason.
        reason: &'static str,
    },
    /// Intervention and control arm ids were identical.
    ArmsNotDistinct,
    /// A metric's valid range was inverted.
    InvalidMetricRange {
        /// Metric name.
        metric: String,
    },
    /// A metric name appeared more than once.
    DuplicateMetric {
        /// Duplicate metric name.
        metric: String,
    },
    /// No metrics were declared.
    EmptyMetrics,
    /// No seed pairs were declared.
    EmptySeedPopulation,
    /// A pair declared matched exogenous randomness with unequal seeds.
    InvalidSeedMatching {
        /// Offending pair.
        pair: SeedPair,
    },
    /// Two seed pairs had identical seed values.
    DuplicateSeedPair {
        /// Offending pair.
        pair: SeedPair,
    },
    /// A seed value was reused by a different replication unit.
    DuplicateSeedValue {
        /// Reused seed.
        seed: u64,
    },
    /// A budget limit was zero.
    InvalidBudget {
        /// Arm whose budget was invalid.
        arm: &'static str,
    },
    /// Intervention and control budgets differ.
    BudgetMismatch {
        /// Intervention budget.
        intervention: ResourceBudget,
        /// Control budget.
        control: ResourceBudget,
    },
    /// Canonical encoding failed after validation.
    Serialization(JsonError),
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchema { found } => {
                write!(f, "unsupported manifest schema `{found}`")
            }
            Self::UnsupportedVersion { found } => {
                write!(f, "unsupported manifest schema version {found}")
            }
            Self::InvalidField { field, reason } => write!(f, "invalid {field}: {reason}"),
            Self::InvalidDigest { field, reason } => write!(f, "invalid digest {field}: {reason}"),
            Self::NonFiniteParameter { field } => write!(f, "nonfinite parameter {field}"),
            Self::InvalidParameter { field, reason } => {
                write!(f, "invalid parameter {field}: {reason}")
            }
            Self::ArmsNotDistinct => f.write_str("intervention and control arm ids must differ"),
            Self::InvalidMetricRange { metric } => {
                write!(f, "invalid valid_range for metric `{metric}`")
            }
            Self::DuplicateMetric { metric } => write!(f, "duplicate metric `{metric}`"),
            Self::EmptyMetrics => f.write_str("at least one metric is required"),
            Self::EmptySeedPopulation => f.write_str("seed population must not be empty"),
            Self::InvalidSeedMatching { pair } => write!(
                f,
                "seed pair ({}, {}) claims matched_exogenous with unequal seeds",
                pair.control_seed, pair.intervention_seed
            ),
            Self::DuplicateSeedPair { pair } => write!(
                f,
                "duplicate seed pair ({}, {})",
                pair.control_seed, pair.intervention_seed
            ),
            Self::DuplicateSeedValue { seed } => {
                write!(f, "seed value {seed} is reused across replication units")
            }
            Self::InvalidBudget { arm } => write!(f, "budget for {arm} arm must be positive"),
            Self::BudgetMismatch {
                intervention,
                control,
            } => write!(
                f,
                "arm budgets differ: intervention cpu_millis={} actions={}, control cpu_millis={} actions={}",
                intervention.cpu_millis, intervention.actions, control.cpu_millis, control.actions
            ),
            Self::Serialization(error) => write!(f, "canonical manifest encoding failed: {error}"),
        }
    }
}

impl std::error::Error for ManifestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Serialization(error) => Some(error),
            _ => None,
        }
    }
}

/// Shared token validation reason text.
pub(crate) fn token_reason(value: &str) -> Result<(), &'static str> {
    if value.is_empty() {
        return Err("must not be empty");
    }
    if value
        .chars()
        .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return Err("must not contain whitespace or control characters");
    }
    Ok(())
}

/// Shared single-line text validation reason text.
pub(crate) fn text_reason(value: &str) -> Result<(), &'static str> {
    if value.is_empty() {
        return Err("must not be empty");
    }
    if value.chars().any(char::is_control) {
        return Err("must not contain control characters");
    }
    Ok(())
}

/// Shared digest validation reason text.
pub(crate) fn digest_reason(algorithm: &str, value: &str) -> Result<(), &'static str> {
    token_reason(algorithm)?;
    if value.is_empty() {
        return Err("digest value must not be empty");
    }
    if !value.len().is_multiple_of(2) {
        return Err("digest value must have even length");
    }
    if !value
        .bytes()
        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err("digest value must be lowercase hexadecimal");
    }
    Ok(())
}

fn require_token(field: &'static str, value: &str) -> Result<(), ManifestError> {
    token_reason(value).map_err(|reason| ManifestError::InvalidField { field, reason })
}

fn require_text(field: &'static str, value: &str) -> Result<(), ManifestError> {
    text_reason(value).map_err(|reason| ManifestError::InvalidField { field, reason })
}

fn require_digest(field: &'static str, digest: &Digest) -> Result<(), ManifestError> {
    digest_reason(&digest.algorithm, &digest.value)
        .map_err(|reason| ManifestError::InvalidDigest { field, reason })
}

fn require_finite(field: &'static str, value: f64) -> Result<(), ManifestError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(ManifestError::NonFiniteParameter { field })
    }
}

fn budget_for_arm(budgets: ArmBudgets, arm: ArmRole) -> ResourceBudget {
    match arm {
        ArmRole::Control => budgets.control,
        ArmRole::Intervention => budgets.intervention,
    }
}

/// Validated, immutable experiment manifest.
#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentManifest {
    spec: ManifestSpec,
    semantic_json: String,
    full_json: String,
    semantic_digest: String,
    full_digest: String,
}

impl ExperimentManifest {
    /// Validates `spec` and produces an immutable manifest.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError`] for any unsupported schema/version, empty or
    /// malformed field, nonfinite or out-of-range parameter, duplicate or
    /// invalid seed pair, duplicate metric, invalid range or budget mismatch.
    pub fn validate(spec: ManifestSpec) -> Result<Self, ManifestError> {
        if spec.schema != MANIFEST_SCHEMA {
            return Err(ManifestError::UnsupportedSchema {
                found: spec.schema.clone(),
            });
        }
        if spec.schema_version != MANIFEST_SCHEMA_VERSION {
            return Err(ManifestError::UnsupportedVersion {
                found: spec.schema_version,
            });
        }
        require_token("engine.name", &spec.engine.name)?;
        require_token("engine.version", &spec.engine.version)?;
        require_token("ruleset.name", &spec.ruleset.name)?;
        require_token("ruleset.version", &spec.ruleset.version)?;
        require_digest("initial_checkpoint_digest", &spec.initial_checkpoint_digest)?;
        require_digest("initial_content_digest", &spec.initial_content_digest)?;
        require_token("intervention.id", &spec.intervention.id)?;
        require_text("intervention.description", &spec.intervention.description)?;
        require_token("control.id", &spec.control.id)?;
        require_text("control.description", &spec.control.description)?;
        if spec.intervention.id == spec.control.id {
            return Err(ManifestError::ArmsNotDistinct);
        }
        require_token("split.name", &spec.split.name)?;
        if spec.split.version == 0 {
            return Err(ManifestError::InvalidField {
                field: "split.version",
                reason: "must be at least one",
            });
        }
        validate_seed_population(&spec.seed_population)?;
        require_token("rng_namespace.name", &spec.rng_namespace.name)?;
        if spec.rng_namespace.version == 0 {
            return Err(ManifestError::InvalidField {
                field: "rng_namespace.version",
                reason: "must be at least one",
            });
        }
        if let Fidelity::Approximate { profile } = &spec.fidelity {
            require_token("fidelity.profile", profile)?;
        }
        validate_metrics(&spec.metrics)?;
        validate_budgets(spec.budgets)?;
        if let StoppingRule::FixedHorizon { steps } = spec.stopping_rule
            && steps == 0
        {
            return Err(ManifestError::InvalidParameter {
                field: "stopping_rule.steps",
                reason: "must be positive",
            });
        }
        validate_uncertainty(&spec.uncertainty)?;
        validate_decision_threshold(&spec.decision_threshold)?;
        require_text("environment.target", &spec.environment.target)?;
        require_text("environment.toolchain", &spec.environment.toolchain)?;
        if !spec.environment.offline {
            return Err(ManifestError::InvalidField {
                field: "environment.offline",
                reason: "must be true for deterministic offline experiments",
            });
        }
        require_text("provenance.origin", &spec.provenance.origin)?;
        require_text("provenance.license", &spec.provenance.license)?;

        let semantic_json = encode_manifest(&spec, false).map_err(ManifestError::Serialization)?;
        let full_json = encode_manifest(&spec, true).map_err(ManifestError::Serialization)?;
        let semantic_digest = fnv1a64_digest(semantic_json.as_bytes());
        let full_digest = fnv1a64_digest(full_json.as_bytes());
        Ok(Self {
            spec,
            semantic_json,
            full_json,
            semantic_digest,
            full_digest,
        })
    }

    /// Returns the validated manifest specification.
    #[must_use]
    pub fn spec(&self) -> &ManifestSpec {
        &self.spec
    }

    /// Returns the manifest schema identifier.
    #[must_use]
    pub fn schema(&self) -> &str {
        &self.spec.schema
    }

    /// Returns the manifest schema version.
    #[must_use]
    pub fn schema_version(&self) -> u32 {
        self.spec.schema_version
    }

    /// Returns the engine identity.
    #[must_use]
    pub fn engine(&self) -> &EngineIdentity {
        &self.spec.engine
    }

    /// Returns the ruleset identity.
    #[must_use]
    pub fn ruleset(&self) -> &RulesetIdentity {
        &self.spec.ruleset
    }

    /// Returns the initial checkpoint digest.
    #[must_use]
    pub fn initial_checkpoint_digest(&self) -> &Digest {
        &self.spec.initial_checkpoint_digest
    }

    /// Returns the initial content digest.
    #[must_use]
    pub fn initial_content_digest(&self) -> &Digest {
        &self.spec.initial_content_digest
    }

    /// Returns the intervention arm definition.
    #[must_use]
    pub fn intervention(&self) -> &Arm {
        &self.spec.intervention
    }

    /// Returns the control arm definition.
    #[must_use]
    pub fn control(&self) -> &Arm {
        &self.spec.control
    }

    /// Returns the split declaration.
    #[must_use]
    pub fn split(&self) -> &SplitDeclaration {
        &self.spec.split
    }

    /// Returns the declared seed population in declaration order.
    #[must_use]
    pub fn seed_population(&self) -> &[SeedPair] {
        &self.spec.seed_population
    }

    /// Returns the RNG namespace.
    #[must_use]
    pub fn rng_namespace(&self) -> &RngNamespace {
        &self.spec.rng_namespace
    }

    /// Returns the fidelity declaration.
    #[must_use]
    pub fn fidelity(&self) -> &Fidelity {
        &self.spec.fidelity
    }

    /// Returns the declared metrics in declaration order.
    #[must_use]
    pub fn metrics(&self) -> &[MetricSpec] {
        &self.spec.metrics
    }

    /// Returns the matched arm budgets.
    #[must_use]
    pub fn budgets(&self) -> ArmBudgets {
        self.spec.budgets
    }

    /// Returns the budget for `arm`.
    #[must_use]
    pub fn arm_budget(&self, arm: ArmRole) -> ResourceBudget {
        budget_for_arm(self.spec.budgets, arm)
    }

    /// Returns the stopping rule.
    #[must_use]
    pub fn stopping_rule(&self) -> StoppingRule {
        self.spec.stopping_rule
    }

    /// Returns the uncertainty method.
    #[must_use]
    pub fn uncertainty(&self) -> UncertaintyMethod {
        self.spec.uncertainty
    }

    /// Returns the decision threshold.
    #[must_use]
    pub fn decision_threshold(&self) -> DecisionThreshold {
        self.spec.decision_threshold
    }

    /// Returns the estimator version.
    #[must_use]
    pub fn estimator(&self) -> EstimatorVersion {
        self.spec.estimator
    }

    /// Returns the declared environment.
    #[must_use]
    pub fn environment(&self) -> &EnvironmentSpec {
        &self.spec.environment
    }

    /// Returns the provenance declaration.
    #[must_use]
    pub fn provenance(&self) -> &ProvenanceSpec {
        &self.spec.provenance
    }

    /// Returns the canonical semantic manifest JSON.
    #[must_use]
    pub fn semantic_json(&self) -> &str {
        &self.semantic_json
    }

    /// Returns the canonical full manifest JSON including environment and
    /// provenance.
    #[must_use]
    pub fn full_json(&self) -> &str {
        &self.full_json
    }

    /// Returns the semantic manifest digest (`fnv1a64:<16 hex>`).
    #[must_use]
    pub fn semantic_digest(&self) -> &str {
        &self.semantic_digest
    }

    /// Returns the full manifest digest (`fnv1a64:<16 hex>`).
    #[must_use]
    pub fn full_digest(&self) -> &str {
        &self.full_digest
    }
}

fn validate_seed_population(pairs: &[SeedPair]) -> Result<(), ManifestError> {
    if pairs.is_empty() {
        return Err(ManifestError::EmptySeedPopulation);
    }
    let mut seen_pairs: Vec<(u64, u64)> = Vec::with_capacity(pairs.len());
    let mut seen_seeds: Vec<u64> = Vec::new();
    for &pair in pairs {
        if pair.matching == SeedMatching::MatchedExogenous
            && pair.control_seed != pair.intervention_seed
        {
            return Err(ManifestError::InvalidSeedMatching { pair });
        }
        let key = (pair.control_seed, pair.intervention_seed);
        if seen_pairs.contains(&key) {
            return Err(ManifestError::DuplicateSeedPair { pair });
        }
        seen_pairs.push(key);
        let seeds: &[u64] = if pair.control_seed == pair.intervention_seed {
            &[pair.control_seed]
        } else {
            &[pair.control_seed, pair.intervention_seed]
        };
        for &seed in seeds {
            if seen_seeds.contains(&seed) {
                return Err(ManifestError::DuplicateSeedValue { seed });
            }
            seen_seeds.push(seed);
        }
    }
    Ok(())
}

fn validate_metrics(metrics: &[MetricSpec]) -> Result<(), ManifestError> {
    if metrics.is_empty() {
        return Err(ManifestError::EmptyMetrics);
    }
    let mut names: Vec<&str> = Vec::with_capacity(metrics.len());
    for metric in metrics {
        require_token("metric.name", &metric.name)?;
        require_text("metric.unit", &metric.unit)?;
        if names.contains(&metric.name.as_str()) {
            return Err(ManifestError::DuplicateMetric {
                metric: metric.name.clone(),
            });
        }
        names.push(&metric.name);
        if let Some(range) = metric.valid_range {
            require_finite("metric.valid_range.min", range.min)?;
            require_finite("metric.valid_range.max", range.max)?;
            if range.min > range.max {
                return Err(ManifestError::InvalidMetricRange {
                    metric: metric.name.clone(),
                });
            }
        }
    }
    Ok(())
}

fn validate_budgets(budgets: ArmBudgets) -> Result<(), ManifestError> {
    for (arm, budget) in [
        ("intervention", budgets.intervention),
        ("control", budgets.control),
    ] {
        if budget.cpu_millis == 0 || budget.actions == 0 {
            return Err(ManifestError::InvalidBudget { arm });
        }
    }
    if budgets.intervention != budgets.control {
        return Err(ManifestError::BudgetMismatch {
            intervention: budgets.intervention,
            control: budgets.control,
        });
    }
    Ok(())
}

fn validate_uncertainty(uncertainty: &UncertaintyMethod) -> Result<(), ManifestError> {
    require_finite("uncertainty.confidence_level", uncertainty.confidence_level)?;
    if uncertainty.bootstrap_resamples == 0 {
        return Err(ManifestError::InvalidParameter {
            field: "uncertainty.bootstrap_resamples",
            reason: "must be at least one",
        });
    }
    if !(uncertainty.confidence_level > 0.0 && uncertainty.confidence_level < 1.0) {
        return Err(ManifestError::InvalidParameter {
            field: "uncertainty.confidence_level",
            reason: "must be inside (0, 1)",
        });
    }
    Ok(())
}

fn validate_decision_threshold(threshold: &DecisionThreshold) -> Result<(), ManifestError> {
    require_finite("decision_threshold.alpha", threshold.alpha)?;
    require_finite(
        "decision_threshold.practical_effect",
        threshold.practical_effect,
    )?;
    require_finite(
        "decision_threshold.min_valid_pair_fraction",
        threshold.min_valid_pair_fraction,
    )?;
    if !(threshold.alpha > 0.0 && threshold.alpha < 1.0) {
        return Err(ManifestError::InvalidParameter {
            field: "decision_threshold.alpha",
            reason: "must be inside (0, 1)",
        });
    }
    if threshold.practical_effect < 0.0 {
        return Err(ManifestError::InvalidParameter {
            field: "decision_threshold.practical_effect",
            reason: "must be nonnegative",
        });
    }
    if !(threshold.min_valid_pair_fraction > 0.0 && threshold.min_valid_pair_fraction <= 1.0) {
        return Err(ManifestError::InvalidParameter {
            field: "decision_threshold.min_valid_pair_fraction",
            reason: "must be inside (0, 1]",
        });
    }
    Ok(())
}

/// Seed pairs sorted in canonical order.
pub(crate) fn canonical_seed_pairs(pairs: &[SeedPair]) -> Vec<SeedPair> {
    let mut sorted = pairs.to_vec();
    sorted.sort_by_key(|pair| {
        (
            pair.control_seed,
            pair.intervention_seed,
            pair.matching.as_str(),
        )
    });
    sorted
}

/// Metrics sorted canonically by name.
pub(crate) fn canonical_metrics(metrics: &[MetricSpec]) -> Vec<&MetricSpec> {
    let mut sorted: Vec<&MetricSpec> = metrics.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    sorted
}

pub(crate) fn encode_manifest(spec: &ManifestSpec, full: bool) -> Result<String, JsonError> {
    let mut writer = JsonWriter::new();
    writer.begin_object()?;
    writer.key("schema")?;
    writer.string(&spec.schema)?;
    writer.key("schema_version")?;
    writer.u64(u64::from(spec.schema_version))?;
    writer.key("engine")?;
    write_identity(&mut writer, &spec.engine.name, &spec.engine.version)?;
    writer.key("ruleset")?;
    write_identity(&mut writer, &spec.ruleset.name, &spec.ruleset.version)?;
    writer.key("initial_checkpoint_digest")?;
    write_digest(&mut writer, &spec.initial_checkpoint_digest)?;
    writer.key("initial_content_digest")?;
    write_digest(&mut writer, &spec.initial_content_digest)?;
    writer.key("intervention")?;
    write_arm(&mut writer, &spec.intervention)?;
    writer.key("control")?;
    write_arm(&mut writer, &spec.control)?;
    writer.key("split")?;
    write_split_declaration(&mut writer, &spec.split)?;
    writer.key("seed_population")?;
    write_seed_pairs(&mut writer, &canonical_seed_pairs(&spec.seed_population))?;
    writer.key("rng_namespace")?;
    write_rng_namespace(&mut writer, &spec.rng_namespace)?;
    writer.key("fidelity")?;
    write_fidelity(&mut writer, &spec.fidelity)?;
    writer.key("metrics")?;
    write_metric_specs(&mut writer, &spec.metrics)?;
    writer.key("budgets")?;
    write_arm_budgets(&mut writer, spec.budgets)?;
    writer.key("stopping_rule")?;
    write_stopping_rule(&mut writer, spec.stopping_rule)?;
    writer.key("uncertainty")?;
    write_uncertainty(&mut writer, &spec.uncertainty)?;
    writer.key("decision_threshold")?;
    write_decision_threshold(&mut writer, &spec.decision_threshold)?;
    writer.key("estimator")?;
    writer.string(spec.estimator.as_str())?;
    if full {
        writer.key("environment")?;
        write_environment(&mut writer, &spec.environment)?;
        writer.key("provenance")?;
        write_provenance(&mut writer, &spec.provenance)?;
    }
    writer.end_object()?;
    writer.finish()
}

pub(crate) fn write_identity(
    writer: &mut JsonWriter,
    name: &str,
    version: &str,
) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("name")?;
    writer.string(name)?;
    writer.key("version")?;
    writer.string(version)?;
    writer.end_object()
}

pub(crate) fn write_digest(writer: &mut JsonWriter, digest: &Digest) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("algorithm")?;
    writer.string(&digest.algorithm)?;
    writer.key("value")?;
    writer.string(&digest.value)?;
    writer.end_object()
}

pub(crate) fn write_arm(writer: &mut JsonWriter, arm: &Arm) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("id")?;
    writer.string(&arm.id)?;
    writer.key("description")?;
    writer.string(&arm.description)?;
    writer.end_object()
}

pub(crate) fn write_split_declaration(
    writer: &mut JsonWriter,
    split: &SplitDeclaration,
) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("identity")?;
    write_identity(writer, &split.name, &split.version.to_string())?;
    writer.key("role")?;
    writer.string(split.role.as_str())?;
    writer.end_object()
}

pub(crate) fn write_seed_pair(writer: &mut JsonWriter, pair: SeedPair) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("control_seed")?;
    writer.u64(pair.control_seed)?;
    writer.key("intervention_seed")?;
    writer.u64(pair.intervention_seed)?;
    writer.key("matching")?;
    writer.string(pair.matching.as_str())?;
    writer.end_object()
}

pub(crate) fn write_seed_pairs(
    writer: &mut JsonWriter,
    pairs: &[SeedPair],
) -> Result<(), JsonError> {
    writer.begin_array()?;
    for &pair in pairs {
        write_seed_pair(writer, pair)?;
    }
    writer.end_array()
}

pub(crate) fn write_rng_namespace(
    writer: &mut JsonWriter,
    namespace: &RngNamespace,
) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("name")?;
    writer.string(&namespace.name)?;
    writer.key("version")?;
    writer.u64(u64::from(namespace.version))?;
    writer.end_object()
}

pub(crate) fn write_fidelity(
    writer: &mut JsonWriter,
    fidelity: &Fidelity,
) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("kind")?;
    writer.string(fidelity.kind_str())?;
    writer.key("profile")?;
    match fidelity.profile() {
        Some(profile) => writer.string(profile)?,
        None => writer.null()?,
    }
    writer.end_object()
}

pub(crate) fn write_metric_specs(
    writer: &mut JsonWriter,
    metrics: &[MetricSpec],
) -> Result<(), JsonError> {
    writer.begin_array()?;
    for metric in canonical_metrics(metrics) {
        writer.begin_object()?;
        writer.key("name")?;
        writer.string(&metric.name)?;
        writer.key("unit")?;
        writer.string(&metric.unit)?;
        writer.key("direction")?;
        writer.string(metric.direction.as_str())?;
        writer.key("valid_range")?;
        match metric.valid_range {
            Some(range) => {
                writer.begin_object()?;
                writer.key("min")?;
                writer.fixed(range.min, CANONICAL_DECIMAL_PLACES)?;
                writer.key("max")?;
                writer.fixed(range.max, CANONICAL_DECIMAL_PLACES)?;
                writer.end_object()?;
            }
            None => writer.null()?,
        }
        writer.end_object()?;
    }
    writer.end_array()
}

pub(crate) fn write_budget(
    writer: &mut JsonWriter,
    budget: ResourceBudget,
) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("cpu_millis")?;
    writer.u64(budget.cpu_millis)?;
    writer.key("actions")?;
    writer.u64(budget.actions)?;
    writer.end_object()
}

pub(crate) fn write_arm_budgets(
    writer: &mut JsonWriter,
    budgets: ArmBudgets,
) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("intervention")?;
    write_budget(writer, budgets.intervention)?;
    writer.key("control")?;
    write_budget(writer, budgets.control)?;
    writer.end_object()
}

pub(crate) fn write_stopping_rule(
    writer: &mut JsonWriter,
    rule: StoppingRule,
) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("kind")?;
    writer.string(rule.kind_str())?;
    writer.key("steps")?;
    match rule.steps() {
        Some(steps) => writer.u64(steps)?,
        None => writer.null()?,
    }
    writer.end_object()
}

pub(crate) fn write_uncertainty(
    writer: &mut JsonWriter,
    uncertainty: &UncertaintyMethod,
) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("bootstrap_resamples")?;
    writer.u64(u64::from(uncertainty.bootstrap_resamples))?;
    writer.key("confidence_level")?;
    writer.fixed(uncertainty.confidence_level, CANONICAL_DECIMAL_PLACES)?;
    writer.key("bootstrap_seed")?;
    writer.u64(uncertainty.bootstrap_seed)?;
    writer.key("multiple_comparison")?;
    writer.string(uncertainty.multiple_comparison.as_str())?;
    writer.end_object()
}

pub(crate) fn write_decision_threshold(
    writer: &mut JsonWriter,
    threshold: &DecisionThreshold,
) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("alpha")?;
    writer.fixed(threshold.alpha, CANONICAL_DECIMAL_PLACES)?;
    writer.key("practical_effect")?;
    writer.fixed(threshold.practical_effect, CANONICAL_DECIMAL_PLACES)?;
    writer.key("min_valid_pair_fraction")?;
    writer.fixed(threshold.min_valid_pair_fraction, CANONICAL_DECIMAL_PLACES)?;
    writer.end_object()
}

pub(crate) fn write_environment(
    writer: &mut JsonWriter,
    environment: &EnvironmentSpec,
) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("target")?;
    writer.string(&environment.target)?;
    writer.key("toolchain")?;
    writer.string(&environment.toolchain)?;
    writer.key("offline")?;
    writer.bool(environment.offline)?;
    writer.end_object()
}

pub(crate) fn write_provenance(
    writer: &mut JsonWriter,
    provenance: &ProvenanceSpec,
) -> Result<(), JsonError> {
    writer.begin_object()?;
    writer.key("origin")?;
    writer.string(&provenance.origin)?;
    writer.key("license")?;
    writer.string(&provenance.license)?;
    writer.end_object()
}
