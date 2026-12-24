//! Synthetic claim and evidence schema.
//!
//! A [`Claim`] states what a consumer asserts and at which [`SourceClass`]. An
//! [`EvidenceRecord`] states what was explicitly validated for a claim,
//! against which digest-pinned reference fixture, under which assumptions and
//! rules, with which coverage and open gaps. [`EvidenceBundle`] groups both
//! under a schema version.
//!
//! Schema validation is structural: non-empty fields, well-formed identifiers
//! and digests, unique claim ids. Semantic support rules live in
//! [`crate::qualify()`].

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Schema version understood by this crate.
pub const SCHEMA_VERSION: u32 = 1;

/// Structural validation error for the evidence schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchemaError {
    /// The bundle declares a schema version this crate does not understand.
    UnsupportedSchemaVersion {
        /// Version found in the bundle.
        found: u32,
        /// Version supported by this crate.
        expected: u32,
    },
    /// A text field is empty, blank or contains control characters.
    InvalidField {
        /// Name of the offending field.
        field: &'static str,
    },
    /// An identifier is empty, too long or contains characters outside the
    /// ASCII token set `A-Za-z0-9._:-`.
    InvalidIdentifier {
        /// Kind of identifier (for example `claim id` or `rule id`).
        kind: &'static str,
        /// Rejected identifier text.
        value: String,
    },
    /// A digest algorithm is not lowercase `[a-z0-9-]+` of at most 32 bytes.
    InvalidDigestAlgorithm(String),
    /// A digest value is not non-empty even-length lowercase hex of at most
    /// 128 characters.
    InvalidDigestValue(String),
    /// A fixture name is not a non-empty ASCII graphic token of at most 256
    /// bytes.
    InvalidFixtureName(String),
    /// An oracle identity or version is not a non-empty ASCII graphic token of
    /// at most 128 bytes.
    InvalidOracleVersion(String),
    /// A coverage record claims zero covered cases.
    ZeroCoverageCases {
        /// Covered area identifier.
        area: String,
    },
    /// Two claims in the bundle share one id.
    DuplicateClaim(ClaimId),
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchemaVersion { found, expected } => {
                write!(
                    f,
                    "unsupported-schema-version found={found} expected={expected}"
                )
            }
            Self::InvalidField { field } => write!(f, "invalid-field field={field}"),
            Self::InvalidIdentifier { kind, value } => {
                write!(f, "invalid-identifier kind={kind} value={value}")
            }
            Self::InvalidDigestAlgorithm(value) => {
                write!(f, "invalid-digest-algorithm value={value}")
            }
            Self::InvalidDigestValue(value) => write!(f, "invalid-digest-value value={value}"),
            Self::InvalidFixtureName(value) => write!(f, "invalid-fixture-name value={value}"),
            Self::InvalidOracleVersion(value) => write!(f, "invalid-oracle-version value={value}"),
            Self::ZeroCoverageCases { area } => write!(f, "zero-coverage-cases area={area}"),
            Self::DuplicateClaim(id) => write!(f, "duplicate-claim id={id}"),
        }
    }
}

fn validate_token(value: &str, kind: &'static str) -> Result<(), SchemaError> {
    let valid = !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b':'));
    if valid {
        Ok(())
    } else {
        Err(SchemaError::InvalidIdentifier {
            kind,
            value: String::from(value),
        })
    }
}

fn validate_text(value: &str, field: &'static str) -> Result<(), SchemaError> {
    if value.trim().is_empty() || value.chars().any(char::is_control) {
        Err(SchemaError::InvalidField { field })
    } else {
        Ok(())
    }
}

fn validate_graphic(value: &str, max_len: usize) -> bool {
    !value.is_empty() && value.len() <= max_len && value.bytes().all(|byte| byte.is_ascii_graphic())
}

/// Identifier for one claim in a bundle.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClaimId(String);

impl ClaimId {
    /// Parses a claim id.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::InvalidIdentifier`] when `value` is empty, longer
    /// than 128 bytes or contains characters outside `A-Za-z0-9._:-`.
    pub fn new(value: impl AsRef<str>) -> Result<Self, SchemaError> {
        let value = value.as_ref();
        validate_token(value, "claim id")?;
        Ok(Self(String::from(value)))
    }

    /// Returns the identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ClaimId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Identifier for a validation rule.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RuleId(String);

impl RuleId {
    /// Parses a validation rule id.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::InvalidIdentifier`] when `value` is empty, longer
    /// than 128 bytes or contains characters outside `A-Za-z0-9._:-`.
    pub fn new(value: impl AsRef<str>) -> Result<Self, SchemaError> {
        let value = value.as_ref();
        validate_token(value, "rule id")?;
        Ok(Self(String::from(value)))
    }

    /// Returns the identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RuleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Algorithm-tagged digest.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Digest {
    algorithm: String,
    value: String,
}

impl Digest {
    /// Builds a digest from a lowercase algorithm name and lowercase hex value.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::InvalidDigestAlgorithm`] when `algorithm` is
    /// empty, longer than 32 bytes or not lowercase `[a-z0-9-]+`, and
    /// [`SchemaError::InvalidDigestValue`] when `value` is empty, longer than
    /// 128 characters, has odd length or contains non-lowercase hex digits.
    pub fn new(algorithm: impl AsRef<str>, value: impl AsRef<str>) -> Result<Self, SchemaError> {
        let algorithm = algorithm.as_ref();
        let algorithm_ok = !algorithm.is_empty()
            && algorithm.len() <= 32
            && algorithm
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-');
        if !algorithm_ok {
            return Err(SchemaError::InvalidDigestAlgorithm(String::from(algorithm)));
        }
        let value = value.as_ref();
        let value_ok = !value.is_empty()
            && value.len() <= 128
            && value.len() % 2 == 0
            && value
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'));
        if !value_ok {
            return Err(SchemaError::InvalidDigestValue(String::from(value)));
        }
        Ok(Self {
            algorithm: String::from(algorithm),
            value: String::from(value),
        })
    }

    /// Returns the digest algorithm name.
    #[must_use]
    pub fn algorithm(&self) -> &str {
        &self.algorithm
    }

    /// Returns the lowercase hex digest value.
    #[must_use]
    pub fn value(&self) -> &str {
        &self.value
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.algorithm, self.value)
    }
}

/// Named reference fixture pinned by a digest.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FixtureIdentity {
    name: String,
    digest: Digest,
}

impl FixtureIdentity {
    /// Builds a fixture identity from a fixture name and its digest.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::InvalidFixtureName`] when `name` is empty, longer
    /// than 256 bytes or contains non-graphic bytes.
    pub fn new(name: impl AsRef<str>, digest: Digest) -> Result<Self, SchemaError> {
        let name = name.as_ref();
        if !validate_graphic(name, 256) {
            return Err(SchemaError::InvalidFixtureName(String::from(name)));
        }
        Ok(Self {
            name: String::from(name),
            digest,
        })
    }

    /// Returns the fixture name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the pinned fixture digest.
    #[must_use]
    pub fn digest(&self) -> &Digest {
        &self.digest
    }
}

impl fmt::Display for FixtureIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.name, self.digest)
    }
}

/// Identity and version of the oracle an external parity claim was checked
/// against.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OracleVersion {
    oracle: String,
    version: String,
}

impl OracleVersion {
    /// Builds an oracle identity and version.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::InvalidOracleVersion`] when `oracle` or `version`
    /// is empty, longer than 128 bytes or contains non-graphic bytes.
    pub fn new(oracle: impl AsRef<str>, version: impl AsRef<str>) -> Result<Self, SchemaError> {
        let oracle = oracle.as_ref();
        let version = version.as_ref();
        if !validate_graphic(oracle, 128) {
            return Err(SchemaError::InvalidOracleVersion(String::from(oracle)));
        }
        if !validate_graphic(version, 128) {
            return Err(SchemaError::InvalidOracleVersion(String::from(version)));
        }
        Ok(Self {
            oracle: String::from(oracle),
            version: String::from(version),
        })
    }

    /// Returns the oracle identity.
    #[must_use]
    pub fn oracle(&self) -> &str {
        &self.oracle
    }

    /// Returns the oracle version.
    #[must_use]
    pub fn version(&self) -> &str {
        &self.version
    }
}

impl fmt::Display for OracleVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.oracle, self.version)
    }
}

/// Class of support a claim or evidence record explicitly carries.
///
/// Variants are declared in ascending filter order:
/// `unknown < inferred < synthetic < fixture-backed < proven-invariant <
/// external-parity`. The order exists only to select records for an
/// evidence-grade filter; it is never used to promote a claim or evidence
/// record. A record always keeps exactly the class it declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SourceClass {
    /// No validated support; never qualifies.
    Unknown,
    /// Reasoned support without direct execution; never presented as
    /// fixture-backed.
    Inferred,
    /// Executed support on independently authored synthetic fixtures only.
    Synthetic,
    /// Behavior validated against a named, digest-pinned reference fixture.
    FixtureBacked,
    /// Property proven for all inputs by the owning mechanism.
    ProvenInvariant,
    /// Explicitly validated agreement with an external oracle whose identity
    /// and version are recorded. Synthetic results never justify this class.
    ExternalParity,
}

impl SourceClass {
    /// Returns the explicit rank in the documented filter order: `unknown`
    /// (0), `inferred` (1), `synthetic` (2), `fixture-backed` (3),
    /// `proven-invariant` (4), `external-parity` (5).
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Unknown => 0,
            Self::Inferred => 1,
            Self::Synthetic => 2,
            Self::FixtureBacked => 3,
            Self::ProvenInvariant => 4,
            Self::ExternalParity => 5,
        }
    }

    /// Returns the canonical lowercase label used in reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Inferred => "inferred",
            Self::Synthetic => "synthetic",
            Self::FixtureBacked => "fixture-backed",
            Self::ProvenInvariant => "proven-invariant",
            Self::ExternalParity => "external-parity",
        }
    }

    /// Whether a record of this class must name a reference fixture.
    #[must_use]
    pub const fn requires_fixture(self) -> bool {
        matches!(
            self,
            Self::Synthetic | Self::FixtureBacked | Self::ExternalParity
        )
    }

    /// Whether a record of this class must name an external oracle version.
    #[must_use]
    pub const fn requires_oracle(self) -> bool {
        matches!(self, Self::ExternalParity)
    }
}

impl fmt::Display for SourceClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Lifecycle status of a claim or evidence validation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ValidationStatus {
    /// Not validated yet.
    Unvalidated,
    /// Validation completed successfully.
    Validated,
    /// Validation ran and failed.
    Failed,
}

impl ValidationStatus {
    /// Returns the canonical lowercase label used in reports.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Unvalidated => "unvalidated",
            Self::Validated => "validated",
            Self::Failed => "failed",
        }
    }
}

impl fmt::Display for ValidationStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// One covered area and its nonzero case count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoverageRecord {
    /// Covered area identifier (ASCII token).
    pub area: String,
    /// Nonzero number of covered cases.
    pub cases: u32,
}

impl CoverageRecord {
    /// Builds and validates a coverage record.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::InvalidIdentifier`] for an invalid area and
    /// [`SchemaError::ZeroCoverageCases`] when `cases` is zero.
    pub fn new(area: impl Into<String>, cases: u32) -> Result<Self, SchemaError> {
        let record = Self {
            area: area.into(),
            cases,
        };
        record.validate()?;
        Ok(record)
    }

    /// Validates the coverage record.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::InvalidIdentifier`] for an invalid area and
    /// [`SchemaError::ZeroCoverageCases`] when `cases` is zero.
    pub fn validate(&self) -> Result<(), SchemaError> {
        validate_token(&self.area, "coverage area")?;
        if self.cases == 0 {
            return Err(SchemaError::ZeroCoverageCases {
                area: self.area.clone(),
            });
        }
        Ok(())
    }
}

/// One explicitly recorded gap in coverage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GapRecord {
    /// Gap area identifier (ASCII token).
    pub area: String,
    /// Non-empty explanation of what the gap leaves uncovered.
    pub description: String,
}

impl GapRecord {
    /// Builds and validates a gap record.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::InvalidIdentifier`] for an invalid area and
    /// [`SchemaError::InvalidField`] for an empty or control-laden description.
    pub fn new(
        area: impl Into<String>,
        description: impl Into<String>,
    ) -> Result<Self, SchemaError> {
        let gap = Self {
            area: area.into(),
            description: description.into(),
        };
        gap.validate()?;
        Ok(gap)
    }

    /// Validates the gap record.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::InvalidIdentifier`] for an invalid area and
    /// [`SchemaError::InvalidField`] for an empty or control-laden description.
    pub fn validate(&self) -> Result<(), SchemaError> {
        validate_token(&self.area, "gap area")?;
        validate_text(&self.description, "gap description")
    }
}

/// A claim asserted by a consumer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Claim {
    /// Unique claim identifier within the bundle.
    pub id: ClaimId,
    /// Human-readable statement of what is asserted.
    pub statement: String,
    /// Source class the claim explicitly declares.
    pub source_class: SourceClass,
    /// Assumptions the claim depends on.
    pub assumptions: Vec<String>,
    /// Digest-pinned reference fixture the claim refers to, when any.
    pub reference_fixture: Option<FixtureIdentity>,
    /// External oracle identity and version, when any.
    pub oracle_version: Option<OracleVersion>,
    /// Validation status recorded for the claim.
    pub validation_status: ValidationStatus,
    /// Covered areas and their case counts.
    pub coverage: Vec<CoverageRecord>,
    /// Open gaps recorded for the claim.
    pub gaps: Vec<GapRecord>,
    /// Validation rules the claim relies on.
    pub rules: Vec<RuleId>,
}

impl Claim {
    /// Validates the claim's structural fields.
    ///
    /// # Errors
    ///
    /// Returns the first [`SchemaError`] found in the statement, assumptions,
    /// coverage records, gap records or rule list.
    pub fn validate(&self) -> Result<(), SchemaError> {
        validate_text(&self.statement, "statement")?;
        for assumption in &self.assumptions {
            validate_text(assumption, "assumption")?;
        }
        for coverage in &self.coverage {
            coverage.validate()?;
        }
        for gap in &self.gaps {
            gap.validate()?;
        }
        validate_token(self.id.as_str(), "claim id")?;
        for rule in &self.rules {
            validate_token(rule.as_str(), "rule id")?;
        }
        Ok(())
    }
}

/// Evidence offered to support one claim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvidenceRecord {
    /// Identifier of the claim this evidence is offered to support.
    pub claim_id: ClaimId,
    /// Source class this evidence explicitly validates.
    pub source_class: SourceClass,
    /// Validation status of the evidence run.
    pub validation_status: ValidationStatus,
    /// Assumptions the evidence was produced under.
    pub assumptions: Vec<String>,
    /// Digest-pinned reference fixture the evidence ran against, when any.
    pub reference_fixture: Option<FixtureIdentity>,
    /// External oracle identity and version, when any.
    pub oracle_version: Option<OracleVersion>,
    /// Covered areas and their case counts.
    pub coverage: Vec<CoverageRecord>,
    /// Open gaps recorded by the evidence run.
    pub gaps: Vec<GapRecord>,
    /// Validation rules the evidence relies on.
    pub rules: Vec<RuleId>,
    /// Digest identifying the evidence artifact itself.
    pub artifact_digest: Digest,
}

impl EvidenceRecord {
    /// Validates the evidence record's structural fields.
    ///
    /// # Errors
    ///
    /// Returns the first [`SchemaError`] found in the assumptions, coverage
    /// records, gap records or rule list.
    pub fn validate(&self) -> Result<(), SchemaError> {
        for assumption in &self.assumptions {
            validate_text(assumption, "assumption")?;
        }
        for coverage in &self.coverage {
            coverage.validate()?;
        }
        for gap in &self.gaps {
            gap.validate()?;
        }
        validate_token(self.claim_id.as_str(), "claim id")?;
        for rule in &self.rules {
            validate_token(rule.as_str(), "rule id")?;
        }
        Ok(())
    }
}

/// Claims and their evidence under one schema version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvidenceBundle {
    /// Schema version declared by the bundle.
    pub schema_version: u32,
    /// Claims asserted by the bundle.
    pub claims: Vec<Claim>,
    /// Evidence records offered to support the claims.
    pub evidence: Vec<EvidenceRecord>,
}

impl EvidenceBundle {
    /// Validates the whole bundle structurally.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::UnsupportedSchemaVersion`] for a different schema
    /// version, the first field-level [`SchemaError`] from any record, or
    /// [`SchemaError::DuplicateClaim`] when two claims share an id.
    pub fn validate(&self) -> Result<(), SchemaError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(SchemaError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: SCHEMA_VERSION,
            });
        }
        let mut seen = BTreeSet::new();
        for claim in &self.claims {
            claim.validate()?;
            if !seen.insert(claim.id.as_str()) {
                return Err(SchemaError::DuplicateClaim(claim.id.clone()));
            }
        }
        for record in &self.evidence {
            record.validate()?;
        }
        Ok(())
    }
}
