//! Pure fidelity qualification, promotion certificates and audit sampling for
//! deterministic simulations.
//!
//! `sim-fidelity` owns the evaluation layer above a simulation reference and
//! an approximate candidate. It contains no domain-specific approximation and
//! makes no external game parity claim:
//!
//! - [`evaluator`]: paired reference/candidate evaluation for one metric at
//!   one horizon. It computes standardized paired effect size error, sign
//!   agreement, accept/reject decision agreement with false acceptance and
//!   false rejection counts and rates, interval coverage, runtime cost in
//!   caller-supplied integer CPU and action units (no wall clock is read) and
//!   decision utility. Missing observations are counted explicitly and never
//!   silently dropped; invalid input fails closed.
//! - [`model`]: shared vocabulary — profiles (`development-screening` versus
//!   `production-adaptive`), frozen scenario populations, horizons, metric
//!   identities and classes, intervention classes, predeclared
//!   [`Thresholds`], certificate keys and explicit invalidation and fallback
//!   reasons.
//! - [`policy`]: predeclared promotion thresholds, frozen tuning /
//!   qualification / holdout split separation, certificate issuance bound to
//!   engine/ruleset identity, profile, scenario population, horizon, metric,
//!   intervention class, split identity and thresholds, fail-closed
//!   certificate verification and explicit reference fallback for unknown or
//!   unqualified metrics. Certificates are validated evidence under the
//!   `sim-evidence` contract with
//!   [`SourceClass::Synthetic`](sim_evidence::model::SourceClass::Synthetic)
//!   provenance.
//! - [`audit`]: deterministic seeded audit sampling of screened-out
//!   candidates with a recorded inclusion probability, no cherry-picking, a
//!   false-negative measurement path with Wilson uncertainty and exact
//!   finding coverage.
//!
//! Every computation is deterministic and offline. The crate is safe Rust
//! (`unsafe` is forbidden), has no external dependencies, reads no clock and
//! touches no network.

#![forbid(unsafe_code)]

pub mod audit;
pub mod evaluator;
pub mod model;
pub mod policy;

pub use audit::{
    AUDIT_SAMPLING_ALGORITHM, AuditFinding, AuditReport, AuditSelection, AuditVerdict,
    FULL_AUDIT_BELOW, MIN_AUDIT_RATE, ScreenedOutCandidate, finalize_audit, sample_audit,
};
pub use evaluator::{
    ArmObservation, CostStats, Decision, DecisionStats, IntervalCoverage, MIN_USABLE_PAIRS,
    MetricEvaluation, PairedRecord, UtilityStats, evaluate,
};
pub use model::{
    ArmKind, CERTIFICATE_SCHEMA, CertificateKey, EvaluationTarget, FidelityError, Horizon,
    InterventionClass, InvalidationReason, MetricClass, MetricIdentity, MetricName, Profile,
    ProfileKind, ReferenceFallbackReason, SCHEMA_VERSION, ScenarioPopulation, SplitIdentity,
    Thresholds, UtilityWeights,
};
pub use policy::{
    CERTIFICATE_SOURCE_CLASS, Certificate, CertificateRegistry, CertificateSummary,
    FidelitySelection, PromotionOutcome, PromotionPolicy, RULE_FROZEN_SPLIT,
    RULE_PREDECLARED_THRESHOLDS, RejectionReason, SelectionError, SplitBinding, evidence_policy,
};
