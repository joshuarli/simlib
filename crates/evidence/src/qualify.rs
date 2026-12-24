//! Fail-closed claim qualification.
//!
//! Qualification compares each claim with the evidence records offered for
//! it. Incompatible combinations, missing claims or evidence, unvalidated
//! records, unsupported rules, uncovered assumptions, open gaps, fixture or
//! oracle mismatches and fixture digest changes all refuse the claim with an
//! explicit [`QualificationRefusal`]. A qualified claim keeps its declared
//! [`SourceClass`]: stronger evidence never upgrades it.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::model::{
    Claim, ClaimId, Digest, EvidenceBundle, EvidenceRecord, FixtureIdentity, OracleVersion, RuleId,
    SchemaError, SourceClass, ValidationStatus,
};

/// Rules that a qualification run is allowed to rely on.
///
/// A policy starts empty and therefore supports no rules; every rule named by
/// a claim or its evidence must be added explicitly.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QualificationPolicy {
    supported_rules: BTreeSet<RuleId>,
}

impl QualificationPolicy {
    /// Builds a policy supporting exactly the given rules.
    #[must_use]
    pub fn new(supported_rules: impl IntoIterator<Item = RuleId>) -> Self {
        Self {
            supported_rules: supported_rules.into_iter().collect(),
        }
    }

    /// Returns a copy of this policy with one additional supported rule.
    #[must_use]
    pub fn with_rule(mut self, rule: RuleId) -> Self {
        self.supported_rules.insert(rule);
        self
    }

    /// Whether the policy supports `rule`.
    #[must_use]
    pub fn supports(&self, rule: &RuleId) -> bool {
        self.supported_rules.contains(rule)
    }
}

/// Current digests of known fixtures, used to detect reference fixture
/// changes after evidence was recorded.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FixtureTable {
    digests: BTreeMap<String, Digest>,
}

impl FixtureTable {
    /// Creates an empty fixture table.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the current digest of a fixture, returning any previous digest.
    pub fn insert(&mut self, name: impl Into<String>, digest: Digest) -> Option<Digest> {
        self.digests.insert(name.into(), digest)
    }

    /// Returns the current digest for `name`, when known.
    #[must_use]
    pub fn digest(&self, name: &str) -> Option<&Digest> {
        self.digests.get(name)
    }

    /// Number of fixtures in the table.
    #[must_use]
    pub fn len(&self) -> usize {
        self.digests.len()
    }

    /// Whether the table contains no fixtures.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.digests.is_empty()
    }
}

/// Reason a claim or bundle did not qualify.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QualificationRefusal {
    /// The bundle failed structural schema validation.
    Schema(SchemaError),
    /// The bundle contains no claims to qualify.
    NoClaims,
    /// Evidence references a claim id that is absent from the bundle.
    UnknownClaim(ClaimId),
    /// The claim has no supporting evidence record.
    MissingEvidence(ClaimId),
    /// The claim's validation status is not [`ValidationStatus::Validated`].
    ClaimNotValidated(ValidationStatus),
    /// An evidence record's validation status is not
    /// [`ValidationStatus::Validated`].
    EvidenceNotValidated(ValidationStatus),
    /// A claim or evidence record declares [`SourceClass::Unknown`].
    UnknownSourceClass,
    /// The evidence source class is weaker than the claim's declared class.
    InsufficientSourceClass {
        /// Class the claim declares.
        claimed: SourceClass,
        /// Class the evidence explicitly validates.
        evidence: SourceClass,
    },
    /// A claim or evidence record relies on a rule the policy does not support.
    UnsupportedRule(RuleId),
    /// An evidence record does not declare a rule the claim relies on.
    RuleNotValidated(RuleId),
    /// Claim and evidence assumption sets differ.
    AssumptionMismatch {
        /// Assumptions present only on the claim, sorted.
        only_in_claim: Vec<String>,
        /// Assumptions present only on the evidence, sorted.
        only_in_evidence: Vec<String>,
    },
    /// A claim or evidence record lists an open gap.
    GapRecorded(String),
    /// A validated claim or evidence record has no coverage records.
    NoCoverage,
    /// A fixture-requiring record has no reference fixture, or a claim names a
    /// fixture its evidence did not validate.
    MissingFixture,
    /// Claim and evidence name different reference fixtures.
    FixtureMismatch {
        /// Fixture named by the claim.
        claimed: String,
        /// Fixture named by the evidence.
        evidence: String,
    },
    /// A recorded fixture digest differs from the claim's digest or from the
    /// current fixture digest.
    FixtureDigestChanged {
        /// Fixture whose digest differs.
        fixture: String,
        /// Digest the claim or evidence recorded.
        expected: Digest,
        /// Digest the evidence recorded or the current fixture has.
        actual: Digest,
    },
    /// The current fixture table has no digest for a referenced fixture.
    FixtureUnverified(String),
    /// External parity requires an explicit oracle identity and version.
    MissingOracle,
    /// Claim and evidence record different oracle versions.
    OracleMismatch {
        /// Oracle recorded by the claim.
        claimed: OracleVersion,
        /// Oracle recorded by the evidence.
        evidence: OracleVersion,
    },
}

impl fmt::Display for QualificationRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Schema(error) => write!(f, "schema-error: {error}"),
            Self::NoClaims => f.write_str("no-claims"),
            Self::UnknownClaim(id) => write!(f, "unknown-claim: {id}"),
            Self::MissingEvidence(id) => write!(f, "missing-evidence: {id}"),
            Self::ClaimNotValidated(status) => write!(f, "claim-not-validated: {status}"),
            Self::EvidenceNotValidated(status) => write!(f, "evidence-not-validated: {status}"),
            Self::UnknownSourceClass => f.write_str("unknown-source-class"),
            Self::InsufficientSourceClass { claimed, evidence } => {
                write!(
                    f,
                    "insufficient-source-class: claimed={claimed} evidence={evidence}"
                )
            }
            Self::UnsupportedRule(rule) => write!(f, "unsupported-rule: {rule}"),
            Self::RuleNotValidated(rule) => write!(f, "rule-not-validated: {rule}"),
            Self::AssumptionMismatch {
                only_in_claim,
                only_in_evidence,
            } => {
                f.write_str("assumption-mismatch: only-in-claim=[")?;
                for (index, value) in only_in_claim.iter().enumerate() {
                    if index > 0 {
                        f.write_str(",")?;
                    }
                    f.write_str(value)?;
                }
                f.write_str("] only-in-evidence=[")?;
                for (index, value) in only_in_evidence.iter().enumerate() {
                    if index > 0 {
                        f.write_str(",")?;
                    }
                    f.write_str(value)?;
                }
                f.write_str("]")
            }
            Self::GapRecorded(area) => write!(f, "gap-recorded: {area}"),
            Self::NoCoverage => f.write_str("no-coverage"),
            Self::MissingFixture => f.write_str("missing-fixture"),
            Self::FixtureMismatch { claimed, evidence } => {
                write!(f, "fixture-mismatch: claimed={claimed} evidence={evidence}")
            }
            Self::FixtureDigestChanged {
                fixture,
                expected,
                actual,
            } => write!(
                f,
                "fixture-digest-changed: fixture={fixture} expected={expected} actual={actual}"
            ),
            Self::FixtureUnverified(name) => write!(f, "fixture-unverified: {name}"),
            Self::MissingOracle => f.write_str("missing-oracle"),
            Self::OracleMismatch { claimed, evidence } => {
                write!(f, "oracle-mismatch: claimed={claimed} evidence={evidence}")
            }
        }
    }
}

/// Explicit result for one claim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QualificationOutcome {
    /// The claim is explicitly supported at its declared grade. The grade is
    /// never stronger than the claim declared.
    Qualified {
        /// Declared source class supported by the evidence.
        grade: SourceClass,
    },
    /// The claim is refused; no grade is inferred or defaulted.
    Refused {
        /// First failing check, in deterministic order.
        reason: QualificationRefusal,
    },
}

impl QualificationOutcome {
    /// Returns the explicit grade of a qualified claim, or `None` when refused.
    #[must_use]
    pub const fn grade(&self) -> Option<SourceClass> {
        match self {
            Self::Qualified { grade } => Some(*grade),
            Self::Refused { .. } => None,
        }
    }

    /// Returns the refusal reason, or `None` when qualified.
    #[must_use]
    pub const fn refusal(&self) -> Option<&QualificationRefusal> {
        match self {
            Self::Qualified { .. } => None,
            Self::Refused { reason } => Some(reason),
        }
    }

    /// Whether the claim qualified.
    #[must_use]
    pub const fn is_qualified(&self) -> bool {
        matches!(self, Self::Qualified { .. })
    }
}

/// Qualification result for one claim id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimQualification {
    /// Claim identifier, or the missing id referenced by stray evidence.
    pub claim_id: ClaimId,
    /// Explicit qualified or refused outcome.
    pub outcome: QualificationOutcome,
}

/// Fail-closed qualification report for a bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QualificationReport {
    schema_version: u32,
    outcomes: Vec<ClaimQualification>,
    bundle_refusal: Option<QualificationRefusal>,
}

impl QualificationReport {
    /// Schema version declared by the evaluated bundle.
    #[must_use]
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Per-claim outcomes, sorted by claim id.
    #[must_use]
    pub fn outcomes(&self) -> &[ClaimQualification] {
        &self.outcomes
    }

    /// Bundle-level refusal, when the bundle itself was rejected.
    #[must_use]
    pub const fn bundle_refusal(&self) -> Option<&QualificationRefusal> {
        self.bundle_refusal.as_ref()
    }

    /// Whether the bundle has no bundle-level refusal and every claim
    /// explicitly qualified. An empty bundle is never qualified.
    #[must_use]
    pub fn is_qualified(&self) -> bool {
        self.bundle_refusal.is_none()
            && !self.outcomes.is_empty()
            && self
                .outcomes
                .iter()
                .all(|entry| entry.outcome.is_qualified())
    }

    /// Looks up one claim's outcome.
    #[must_use]
    pub fn outcome(&self, id: &ClaimId) -> Option<&QualificationOutcome> {
        self.outcomes
            .iter()
            .find(|entry| &entry.claim_id == id)
            .map(|entry| &entry.outcome)
    }

    /// Iterates over qualified claims in claim-id order.
    pub fn qualified(&self) -> impl Iterator<Item = &ClaimQualification> {
        self.outcomes
            .iter()
            .filter(|entry| entry.outcome.is_qualified())
    }

    /// Iterates over refused claims in claim-id order.
    pub fn refused(&self) -> impl Iterator<Item = &ClaimQualification> {
        self.outcomes
            .iter()
            .filter(|entry| !entry.outcome.is_qualified())
    }
}

/// Qualifies a bundle against its claims and evidence.
///
/// Fixture digests recorded in the claim and evidence are compared with each
/// other. Use [`qualify_with_fixtures`] to additionally verify them against
/// the current fixture digests.
#[must_use]
pub fn qualify(bundle: &EvidenceBundle, policy: &QualificationPolicy) -> QualificationReport {
    qualify_inner(bundle, policy, None)
}

/// Qualifies a bundle and verifies every referenced fixture against the
/// current digests in `fixtures`.
///
/// A referenced fixture missing from `fixtures` refuses the claim as
/// [`QualificationRefusal::FixtureUnverified`]; a changed digest refuses it as
/// [`QualificationRefusal::FixtureDigestChanged`].
#[must_use]
pub fn qualify_with_fixtures(
    bundle: &EvidenceBundle,
    policy: &QualificationPolicy,
    fixtures: &FixtureTable,
) -> QualificationReport {
    qualify_inner(bundle, policy, Some(fixtures))
}

fn qualify_inner(
    bundle: &EvidenceBundle,
    policy: &QualificationPolicy,
    fixtures: Option<&FixtureTable>,
) -> QualificationReport {
    if let Err(error) = bundle.validate() {
        return QualificationReport {
            schema_version: bundle.schema_version,
            outcomes: Vec::new(),
            bundle_refusal: Some(QualificationRefusal::Schema(error)),
        };
    }

    let claim_by_id: BTreeMap<&str, &Claim> = bundle
        .claims
        .iter()
        .map(|claim| (claim.id.as_str(), claim))
        .collect();
    let mut evidence_by_claim: BTreeMap<&str, Vec<&EvidenceRecord>> = BTreeMap::new();
    for record in &bundle.evidence {
        evidence_by_claim
            .entry(record.claim_id.as_str())
            .or_default()
            .push(record);
    }

    let mut ids: BTreeSet<&str> = claim_by_id.keys().copied().collect();
    ids.extend(evidence_by_claim.keys().copied());

    let mut outcomes = Vec::with_capacity(ids.len());
    for id in ids {
        let (claim_id, outcome) = match (claim_by_id.get(id), evidence_by_claim.get(id)) {
            (Some(claim), evidence) => {
                let records = evidence.map(Vec::as_slice).unwrap_or(&[]);
                (
                    claim.id.clone(),
                    evaluate_claim(claim, records, policy, fixtures),
                )
            }
            (None, Some(records)) => {
                let claim_id = records[0].claim_id.clone();
                (
                    claim_id.clone(),
                    QualificationOutcome::Refused {
                        reason: QualificationRefusal::UnknownClaim(claim_id),
                    },
                )
            }
            (None, None) => continue,
        };
        outcomes.push(ClaimQualification { claim_id, outcome });
    }

    let bundle_refusal = if bundle.claims.is_empty() {
        Some(QualificationRefusal::NoClaims)
    } else {
        None
    };

    QualificationReport {
        schema_version: bundle.schema_version,
        outcomes,
        bundle_refusal,
    }
}

fn evaluate_claim(
    claim: &Claim,
    evidence: &[&EvidenceRecord],
    policy: &QualificationPolicy,
    fixtures: Option<&FixtureTable>,
) -> QualificationOutcome {
    match check_claim(claim, evidence, policy, fixtures) {
        Ok(grade) => QualificationOutcome::Qualified { grade },
        Err(reason) => QualificationOutcome::Refused { reason },
    }
}

fn check_claim(
    claim: &Claim,
    evidence: &[&EvidenceRecord],
    policy: &QualificationPolicy,
    fixtures: Option<&FixtureTable>,
) -> Result<SourceClass, QualificationRefusal> {
    if claim.validation_status != ValidationStatus::Validated {
        return Err(QualificationRefusal::ClaimNotValidated(
            claim.validation_status,
        ));
    }
    if claim.source_class == SourceClass::Unknown {
        return Err(QualificationRefusal::UnknownSourceClass);
    }
    for rule in &claim.rules {
        if !policy.supports(rule) {
            return Err(QualificationRefusal::UnsupportedRule(rule.clone()));
        }
    }
    if claim.coverage.is_empty() {
        return Err(QualificationRefusal::NoCoverage);
    }
    if let Some(gap) = claim.gaps.first() {
        return Err(QualificationRefusal::GapRecorded(gap.area.clone()));
    }
    if claim.source_class.requires_fixture() && claim.reference_fixture.is_none() {
        return Err(QualificationRefusal::MissingFixture);
    }
    if claim.source_class.requires_oracle() && claim.oracle_version.is_none() {
        return Err(QualificationRefusal::MissingOracle);
    }
    if let (Some(table), Some(fixture)) = (fixtures, claim.reference_fixture.as_ref()) {
        check_fixture_table(table, fixture)?;
    }
    if evidence.is_empty() {
        return Err(QualificationRefusal::MissingEvidence(claim.id.clone()));
    }
    for record in evidence {
        check_evidence(claim, record, policy, fixtures)?;
    }
    Ok(claim.source_class)
}

fn check_evidence(
    claim: &Claim,
    record: &EvidenceRecord,
    policy: &QualificationPolicy,
    fixtures: Option<&FixtureTable>,
) -> Result<(), QualificationRefusal> {
    if record.validation_status != ValidationStatus::Validated {
        return Err(QualificationRefusal::EvidenceNotValidated(
            record.validation_status,
        ));
    }
    if record.source_class == SourceClass::Unknown {
        return Err(QualificationRefusal::UnknownSourceClass);
    }
    if record.source_class < claim.source_class {
        return Err(QualificationRefusal::InsufficientSourceClass {
            claimed: claim.source_class,
            evidence: record.source_class,
        });
    }
    for rule in &record.rules {
        if !policy.supports(rule) {
            return Err(QualificationRefusal::UnsupportedRule(rule.clone()));
        }
    }
    for rule in &claim.rules {
        if !record.rules.contains(rule) {
            return Err(QualificationRefusal::RuleNotValidated(rule.clone()));
        }
    }

    let claimed_assumptions: BTreeSet<&str> =
        claim.assumptions.iter().map(String::as_str).collect();
    let evidence_assumptions: BTreeSet<&str> =
        record.assumptions.iter().map(String::as_str).collect();
    if claimed_assumptions != evidence_assumptions {
        let only_in_claim = claimed_assumptions
            .difference(&evidence_assumptions)
            .map(|value| String::from(*value))
            .collect();
        let only_in_evidence = evidence_assumptions
            .difference(&claimed_assumptions)
            .map(|value| String::from(*value))
            .collect();
        return Err(QualificationRefusal::AssumptionMismatch {
            only_in_claim,
            only_in_evidence,
        });
    }

    if let Some(gap) = record.gaps.first() {
        return Err(QualificationRefusal::GapRecorded(gap.area.clone()));
    }
    if record.coverage.is_empty() {
        return Err(QualificationRefusal::NoCoverage);
    }
    if (claim.source_class.requires_fixture() || record.source_class.requires_fixture())
        && record.reference_fixture.is_none()
    {
        return Err(QualificationRefusal::MissingFixture);
    }
    match (&claim.reference_fixture, &record.reference_fixture) {
        (Some(claimed), Some(validated)) => {
            if claimed.name() != validated.name() {
                return Err(QualificationRefusal::FixtureMismatch {
                    claimed: String::from(claimed.name()),
                    evidence: String::from(validated.name()),
                });
            }
            if claimed.digest() != validated.digest() {
                return Err(QualificationRefusal::FixtureDigestChanged {
                    fixture: String::from(claimed.name()),
                    expected: claimed.digest().clone(),
                    actual: validated.digest().clone(),
                });
            }
        }
        (Some(_), None) => return Err(QualificationRefusal::MissingFixture),
        (None, _) => {}
    }

    if (claim.source_class.requires_oracle() || record.source_class.requires_oracle())
        && record.oracle_version.is_none()
    {
        return Err(QualificationRefusal::MissingOracle);
    }
    match (&claim.oracle_version, &record.oracle_version) {
        (Some(claimed), Some(validated)) => {
            if claimed != validated {
                return Err(QualificationRefusal::OracleMismatch {
                    claimed: claimed.clone(),
                    evidence: validated.clone(),
                });
            }
        }
        (Some(_), None) => return Err(QualificationRefusal::MissingOracle),
        (None, _) => {}
    }

    if let (Some(table), Some(fixture)) = (fixtures, record.reference_fixture.as_ref()) {
        check_fixture_table(table, fixture)?;
    }
    Ok(())
}

fn check_fixture_table(
    table: &FixtureTable,
    fixture: &FixtureIdentity,
) -> Result<(), QualificationRefusal> {
    match table.digest(fixture.name()) {
        None => Err(QualificationRefusal::FixtureUnverified(String::from(
            fixture.name(),
        ))),
        Some(current) if current != fixture.digest() => {
            Err(QualificationRefusal::FixtureDigestChanged {
                fixture: String::from(fixture.name()),
                expected: fixture.digest().clone(),
                actual: current.clone(),
            })
        }
        Some(_) => Ok(()),
    }
}
