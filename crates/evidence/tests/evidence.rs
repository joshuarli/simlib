//! Focused tests for the synthetic claim/evidence schema, fail-closed
//! qualification and the deterministic coverage report.

use sim_evidence::{
    Claim, ClaimId, CoverageRecord, Digest, EvidenceBundle, EvidenceRecord, FixtureIdentity,
    FixtureTable, GapRecord, GradeFilter, OracleVersion, QualificationOutcome, QualificationPolicy,
    QualificationRefusal, RuleId, SCHEMA_VERSION, SchemaError, SourceClass, ValidationStatus,
    qualify, qualify_with_fixtures, render_coverage_report,
};

const DIGEST_A: &str = "0123456789abcdef";
const DIGEST_B: &str = "fedcba9876543210";
const RULE: &str = "exact-digest";

fn id(value: &str) -> ClaimId {
    ClaimId::new(value).expect("valid claim id")
}

fn rule(value: &str) -> RuleId {
    RuleId::new(value).expect("valid rule id")
}

fn digest(algorithm: &str, value: &str) -> Digest {
    Digest::new(algorithm, value).expect("valid digest")
}

fn fixture(name: &str, value: &str) -> FixtureIdentity {
    FixtureIdentity::new(name, digest("fnv1a64", value)).expect("valid fixture identity")
}

fn oracle(version: &str) -> OracleVersion {
    OracleVersion::new("synthetic-oracle", version).expect("valid oracle version")
}

fn coverage(area: &str, cases: u32) -> CoverageRecord {
    CoverageRecord::new(area, cases).expect("valid coverage record")
}

fn gap(area: &str) -> GapRecord {
    GapRecord::new(area, "not covered by this synthetic bundle").expect("valid gap record")
}

fn policy() -> QualificationPolicy {
    QualificationPolicy::new([rule(RULE)])
}

fn base_claim(id_value: &str, class: SourceClass) -> Claim {
    Claim {
        id: id(id_value),
        statement: String::from("synthetic claim statement"),
        source_class: class,
        assumptions: Vec::new(),
        reference_fixture: Some(fixture("fixture-a", DIGEST_A)),
        oracle_version: class.requires_oracle().then(|| oracle("v1")),
        validation_status: ValidationStatus::Validated,
        coverage: vec![coverage("core", 4)],
        gaps: Vec::new(),
        rules: vec![rule(RULE)],
    }
}

fn base_evidence(claim_id: &str, class: SourceClass) -> EvidenceRecord {
    EvidenceRecord {
        claim_id: id(claim_id),
        source_class: class,
        validation_status: ValidationStatus::Validated,
        assumptions: Vec::new(),
        reference_fixture: Some(fixture("fixture-a", DIGEST_A)),
        oracle_version: class.requires_oracle().then(|| oracle("v1")),
        coverage: vec![coverage("core", 4)],
        gaps: Vec::new(),
        rules: vec![rule(RULE)],
        artifact_digest: digest("fnv1a64", DIGEST_A),
    }
}

fn bundle(claims: Vec<Claim>, evidence: Vec<EvidenceRecord>) -> EvidenceBundle {
    EvidenceBundle {
        schema_version: SCHEMA_VERSION,
        claims,
        evidence,
    }
}

fn refusal_of(report: &sim_evidence::QualificationReport, claim_id: &str) -> QualificationRefusal {
    let outcome = report.outcome(&id(claim_id)).expect("claim outcome exists");
    outcome.refusal().expect("claim is refused").clone()
}

// ---------------------------------------------------------------------------
// Schema
// ---------------------------------------------------------------------------

#[test]
fn schema_accepts_well_formed_bundle() {
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    assert_eq!(b.validate(), Ok(()));
}

#[test]
fn schema_rejects_unsupported_version() {
    let mut b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    b.schema_version = SCHEMA_VERSION + 1;
    assert_eq!(
        b.validate(),
        Err(SchemaError::UnsupportedSchemaVersion {
            found: SCHEMA_VERSION + 1,
            expected: SCHEMA_VERSION,
        })
    );
}

#[test]
fn schema_rejects_empty_fields_and_bad_records() {
    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.statement = String::from("   ");
    assert_eq!(
        claim.validate(),
        Err(SchemaError::InvalidField { field: "statement" })
    );

    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.assumptions = vec![String::from("bad\nassumption")];
    assert_eq!(
        claim.validate(),
        Err(SchemaError::InvalidField {
            field: "assumption"
        })
    );

    let mut gap = gap("area");
    gap.description.clear();
    assert_eq!(
        gap.validate(),
        Err(SchemaError::InvalidField {
            field: "gap description"
        })
    );

    assert_eq!(
        CoverageRecord::new("core", 0),
        Err(SchemaError::ZeroCoverageCases {
            area: String::from("core")
        })
    );
}

#[test]
fn schema_rejects_malformed_identifiers_and_digests() {
    assert!(matches!(
        ClaimId::new(""),
        Err(SchemaError::InvalidIdentifier { .. })
    ));
    assert!(matches!(
        ClaimId::new("bad id"),
        Err(SchemaError::InvalidIdentifier { .. })
    ));
    assert!(matches!(
        RuleId::new("rule/name"),
        Err(SchemaError::InvalidIdentifier { .. })
    ));
    assert_eq!(
        Digest::new("SHA256", DIGEST_A),
        Err(SchemaError::InvalidDigestAlgorithm(String::from("SHA256")))
    );
    assert_eq!(
        Digest::new("fnv1a64", "abc"),
        Err(SchemaError::InvalidDigestValue(String::from("abc")))
    );
    assert_eq!(
        Digest::new("fnv1a64", "ABCDEF"),
        Err(SchemaError::InvalidDigestValue(String::from("ABCDEF")))
    );
    assert_eq!(
        FixtureIdentity::new("bad fixture", digest("fnv1a64", DIGEST_A)),
        Err(SchemaError::InvalidFixtureName(String::from("bad fixture")))
    );
    assert_eq!(
        OracleVersion::new("", "v1"),
        Err(SchemaError::InvalidOracleVersion(String::from("")))
    );
}

#[test]
fn schema_rejects_duplicate_claims() {
    let b = bundle(
        vec![
            base_claim("dup", SourceClass::FixtureBacked),
            base_claim("dup", SourceClass::Synthetic),
        ],
        Vec::new(),
    );
    assert_eq!(b.validate(), Err(SchemaError::DuplicateClaim(id("dup"))));
}

// ---------------------------------------------------------------------------
// Qualification: explicit results and no automatic upgrade
// ---------------------------------------------------------------------------

#[test]
fn qualifies_fixture_backed_claim_explicitly() {
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    let report = qualify(&b, &policy());
    assert!(report.is_qualified());
    assert_eq!(report.bundle_refusal(), None);
    assert_eq!(
        report.outcome(&id("a")),
        Some(&QualificationOutcome::Qualified {
            grade: SourceClass::FixtureBacked
        })
    );
}

#[test]
fn evidence_never_upgrades_a_claim() {
    let b = bundle(
        vec![base_claim("a", SourceClass::Synthetic)],
        vec![base_evidence("a", SourceClass::ExternalParity)],
    );
    let report = qualify(&b, &policy());
    assert!(report.is_qualified());
    assert_eq!(
        report.outcome(&id("a")),
        Some(&QualificationOutcome::Qualified {
            grade: SourceClass::Synthetic
        }),
        "stronger evidence must not upgrade the declared grade"
    );
}

#[test]
fn synthetic_evidence_refused_for_external_parity_claim() {
    let b = bundle(
        vec![base_claim("a", SourceClass::ExternalParity)],
        vec![base_evidence("a", SourceClass::Synthetic)],
    );
    let report = qualify(&b, &policy());
    assert!(!report.is_qualified());
    assert_eq!(
        refusal_of(&report, "a"),
        QualificationRefusal::InsufficientSourceClass {
            claimed: SourceClass::ExternalParity,
            evidence: SourceClass::Synthetic,
        }
    );
    assert_eq!(
        report
            .outcome(&id("a"))
            .and_then(QualificationOutcome::grade),
        None
    );
}

#[test]
fn weaker_evidence_refused_for_fixture_backed_claim() {
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![base_evidence("a", SourceClass::Synthetic)],
    );
    let report = qualify(&b, &policy());
    assert_eq!(
        refusal_of(&report, "a"),
        QualificationRefusal::InsufficientSourceClass {
            claimed: SourceClass::FixtureBacked,
            evidence: SourceClass::Synthetic,
        }
    );
}

#[test]
fn every_evidence_record_must_support_the_claim() {
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![
            base_evidence("a", SourceClass::FixtureBacked),
            base_evidence("a", SourceClass::Synthetic),
        ],
    );
    let report = qualify(&b, &policy());
    assert!(!report.is_qualified());
    assert_eq!(
        refusal_of(&report, "a"),
        QualificationRefusal::InsufficientSourceClass {
            claimed: SourceClass::FixtureBacked,
            evidence: SourceClass::Synthetic,
        }
    );
}

#[test]
fn unknown_source_class_refused() {
    let b = bundle(
        vec![base_claim("a", SourceClass::Unknown)],
        vec![base_evidence("a", SourceClass::Inferred)],
    );
    let report = qualify(&b, &policy());
    assert_eq!(
        refusal_of(&report, "a"),
        QualificationRefusal::UnknownSourceClass
    );

    let b = bundle(
        vec![base_claim("b", SourceClass::Inferred)],
        vec![base_evidence("b", SourceClass::Unknown)],
    );
    let report = qualify(&b, &policy());
    assert_eq!(
        refusal_of(&report, "b"),
        QualificationRefusal::UnknownSourceClass
    );
}

#[test]
fn external_parity_requires_matching_oracle_version() {
    let mut claim = base_claim("a", SourceClass::ExternalParity);
    claim.oracle_version = None;
    let b = bundle(
        vec![claim],
        vec![base_evidence("a", SourceClass::ExternalParity)],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::MissingOracle
    );

    let mut evidence = base_evidence("a", SourceClass::ExternalParity);
    evidence.oracle_version = None;
    let b = bundle(
        vec![base_claim("a", SourceClass::ExternalParity)],
        vec![evidence],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::MissingOracle
    );

    let mut evidence = base_evidence("a", SourceClass::ExternalParity);
    evidence.oracle_version = Some(oracle("v2"));
    let b = bundle(
        vec![base_claim("a", SourceClass::ExternalParity)],
        vec![evidence],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::OracleMismatch {
            claimed: oracle("v1"),
            evidence: oracle("v2"),
        }
    );

    let b = bundle(
        vec![base_claim("a", SourceClass::ExternalParity)],
        vec![base_evidence("a", SourceClass::ExternalParity)],
    );
    assert!(qualify(&b, &policy()).is_qualified());
}

// ---------------------------------------------------------------------------
// Qualification: fail closed on gaps, missing claims, status, rules
// ---------------------------------------------------------------------------

#[test]
fn gaps_fail_closed() {
    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.gaps.push(gap("unbounded-inputs"));
    let b = bundle(
        vec![claim],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::GapRecorded(String::from("unbounded-inputs"))
    );

    let mut evidence = base_evidence("a", SourceClass::FixtureBacked);
    evidence.gaps.push(gap("restart-mid-trace"));
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![evidence],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::GapRecorded(String::from("restart-mid-trace"))
    );
}

#[test]
fn missing_evidence_and_missing_claims_refused() {
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        Vec::new(),
    );
    let report = qualify(&b, &policy());
    assert!(!report.is_qualified());
    assert_eq!(
        refusal_of(&report, "a"),
        QualificationRefusal::MissingEvidence(id("a"))
    );

    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![
            base_evidence("a", SourceClass::FixtureBacked),
            base_evidence("ghost", SourceClass::FixtureBacked),
        ],
    );
    let report = qualify(&b, &policy());
    assert!(!report.is_qualified());
    assert_eq!(
        refusal_of(&report, "ghost"),
        QualificationRefusal::UnknownClaim(id("ghost"))
    );
    assert!(
        report
            .outcome(&id("a"))
            .is_some_and(QualificationOutcome::is_qualified)
    );
}

#[test]
fn non_validated_statuses_refused() {
    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.validation_status = ValidationStatus::Unvalidated;
    let b = bundle(
        vec![claim],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::ClaimNotValidated(ValidationStatus::Unvalidated)
    );

    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.validation_status = ValidationStatus::Failed;
    let b = bundle(
        vec![claim],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::ClaimNotValidated(ValidationStatus::Failed)
    );

    let mut evidence = base_evidence("a", SourceClass::FixtureBacked);
    evidence.validation_status = ValidationStatus::Failed;
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![evidence],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::EvidenceNotValidated(ValidationStatus::Failed)
    );
}

#[test]
fn default_policy_supports_no_rules() {
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    let strict = QualificationPolicy::default();
    assert!(!strict.supports(&rule(RULE)));
    assert_eq!(
        refusal_of(&qualify(&b, &strict), "a"),
        QualificationRefusal::UnsupportedRule(rule(RULE))
    );
}

#[test]
fn unsupported_and_unvalidated_rules_refused() {
    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.rules.push(rule("threshold-exit"));
    let b = bundle(
        vec![claim],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::UnsupportedRule(rule("threshold-exit"))
    );

    let mut evidence = base_evidence("a", SourceClass::FixtureBacked);
    evidence.rules.push(rule("threshold-exit"));
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![evidence],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::UnsupportedRule(rule("threshold-exit"))
    );

    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.rules.push(rule("fixture-match"));
    let wide_policy = policy().with_rule(rule("fixture-match"));
    let b = bundle(
        vec![claim],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &wide_policy), "a"),
        QualificationRefusal::RuleNotValidated(rule("fixture-match"))
    );
}

#[test]
fn assumption_sets_must_match() {
    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.assumptions = vec![String::from("deterministic")];
    let b = bundle(
        vec![claim],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::AssumptionMismatch {
            only_in_claim: vec![String::from("deterministic")],
            only_in_evidence: Vec::new(),
        }
    );

    let mut evidence = base_evidence("a", SourceClass::FixtureBacked);
    evidence.assumptions = vec![String::from("offline")];
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![evidence],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::AssumptionMismatch {
            only_in_claim: Vec::new(),
            only_in_evidence: vec![String::from("offline")],
        }
    );

    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.assumptions = vec![String::from("deterministic")];
    let mut evidence = base_evidence("a", SourceClass::FixtureBacked);
    evidence.assumptions = vec![String::from("deterministic")];
    let b = bundle(vec![claim], vec![evidence]);
    assert!(qualify(&b, &policy()).is_qualified());
}

#[test]
fn missing_and_empty_coverage_refused() {
    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.coverage.clear();
    let b = bundle(
        vec![claim],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::NoCoverage
    );

    let mut evidence = base_evidence("a", SourceClass::FixtureBacked);
    evidence.coverage.clear();
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![evidence],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::NoCoverage
    );
}

// ---------------------------------------------------------------------------
// Qualification: fixture identity, digest change and current fixtures
// ---------------------------------------------------------------------------

#[test]
fn missing_fixture_refused() {
    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.reference_fixture = None;
    let b = bundle(
        vec![claim],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::MissingFixture
    );

    let mut evidence = base_evidence("a", SourceClass::FixtureBacked);
    evidence.reference_fixture = None;
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![evidence],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::MissingFixture
    );

    // A claim that records a fixture must have evidence on the same fixture.
    let mut evidence = base_evidence("a", SourceClass::ProvenInvariant);
    evidence.reference_fixture = None;
    let b = bundle(
        vec![base_claim("a", SourceClass::ProvenInvariant)],
        vec![evidence],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::MissingFixture
    );
}

#[test]
fn fixture_name_and_digest_changes_refused() {
    let mut evidence = base_evidence("a", SourceClass::FixtureBacked);
    evidence.reference_fixture = Some(fixture("fixture-b", DIGEST_A));
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![evidence],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::FixtureMismatch {
            claimed: String::from("fixture-a"),
            evidence: String::from("fixture-b"),
        }
    );

    let mut evidence = base_evidence("a", SourceClass::FixtureBacked);
    evidence.reference_fixture = Some(fixture("fixture-a", DIGEST_B));
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![evidence],
    );
    assert_eq!(
        refusal_of(&qualify(&b, &policy()), "a"),
        QualificationRefusal::FixtureDigestChanged {
            fixture: String::from("fixture-a"),
            expected: digest("fnv1a64", DIGEST_A),
            actual: digest("fnv1a64", DIGEST_B),
        }
    );
}

#[test]
fn current_fixture_digest_change_and_missing_fixture_refused() {
    let b = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );

    let mut current = FixtureTable::new();
    current.insert("fixture-a", digest("fnv1a64", DIGEST_A));
    assert!(qualify_with_fixtures(&b, &policy(), &current).is_qualified());

    let mut changed = FixtureTable::new();
    changed.insert("fixture-a", digest("fnv1a64", DIGEST_B));
    assert_eq!(
        refusal_of(&qualify_with_fixtures(&b, &policy(), &changed), "a"),
        QualificationRefusal::FixtureDigestChanged {
            fixture: String::from("fixture-a"),
            expected: digest("fnv1a64", DIGEST_A),
            actual: digest("fnv1a64", DIGEST_B),
        }
    );

    let empty = FixtureTable::new();
    assert!(empty.is_empty());
    assert_eq!(
        refusal_of(&qualify_with_fixtures(&b, &policy(), &empty), "a"),
        QualificationRefusal::FixtureUnverified(String::from("fixture-a"))
    );
}

// ---------------------------------------------------------------------------
// Qualification: bundle-level fail-closed behavior
// ---------------------------------------------------------------------------

#[test]
fn invalid_bundle_and_empty_bundle_fail_closed() {
    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.statement = String::new();
    let b = bundle(
        vec![claim],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    let report = qualify(&b, &policy());
    assert!(!report.is_qualified());
    assert!(report.outcomes().is_empty());
    assert_eq!(
        report.bundle_refusal(),
        Some(&QualificationRefusal::Schema(SchemaError::InvalidField {
            field: "statement"
        }))
    );

    let empty = bundle(Vec::new(), Vec::new());
    let report = qualify(&empty, &policy());
    assert!(!report.is_qualified());
    assert_eq!(
        report.bundle_refusal(),
        Some(&QualificationRefusal::NoClaims)
    );

    let bad = EvidenceBundle {
        schema_version: SCHEMA_VERSION + 1,
        claims: Vec::new(),
        evidence: Vec::new(),
    };
    let report = qualify(&bad, &policy());
    assert!(!report.is_qualified());
    assert_eq!(
        report.bundle_refusal(),
        Some(&QualificationRefusal::Schema(
            SchemaError::UnsupportedSchemaVersion {
                found: SCHEMA_VERSION + 1,
                expected: SCHEMA_VERSION,
            }
        ))
    );
}

// ---------------------------------------------------------------------------
// Grade order and evidence-grade filter
// ---------------------------------------------------------------------------

#[test]
fn grade_order_and_filter_selection() {
    let ordered = [
        SourceClass::Unknown,
        SourceClass::Inferred,
        SourceClass::Synthetic,
        SourceClass::FixtureBacked,
        SourceClass::ProvenInvariant,
        SourceClass::ExternalParity,
    ];
    for pair in ordered.windows(2) {
        assert!(
            pair[0] < pair[1],
            "{:?} must sort before {:?}",
            pair[0],
            pair[1]
        );
        assert_eq!(pair[0].rank() + 1, pair[1].rank());
    }
    assert_eq!(ordered[0].rank(), 0);
    assert_eq!(
        ordered
            .iter()
            .map(|class| class.label())
            .collect::<Vec<_>>(),
        vec![
            "unknown",
            "inferred",
            "synthetic",
            "fixture-backed",
            "proven-invariant",
            "external-parity"
        ]
    );

    let all = GradeFilter::all();
    for class in ordered {
        assert!(all.accepts(class));
    }
    let backed = GradeFilter::at_least(SourceClass::FixtureBacked);
    assert_eq!(backed.min(), SourceClass::FixtureBacked);
    assert!(!backed.accepts(SourceClass::Unknown));
    assert!(!backed.accepts(SourceClass::Inferred));
    assert!(!backed.accepts(SourceClass::Synthetic));
    assert!(backed.accepts(SourceClass::FixtureBacked));
    assert!(backed.accepts(SourceClass::ProvenInvariant));
    assert!(backed.accepts(SourceClass::ExternalParity));

    let b = bundle(
        vec![
            base_claim("synthetic", SourceClass::Synthetic),
            base_claim("backed", SourceClass::FixtureBacked),
        ],
        vec![
            base_evidence("synthetic", SourceClass::Synthetic),
            base_evidence("backed", SourceClass::FixtureBacked),
        ],
    );
    let ids: Vec<&str> = backed
        .filter_claims(&b.claims)
        .iter()
        .map(|claim| claim.id.as_str())
        .collect();
    assert_eq!(ids, vec!["backed"]);
    let evidence_ids: Vec<&str> = backed
        .filter_evidence(&b.evidence)
        .iter()
        .map(|record| record.claim_id.as_str())
        .collect();
    assert_eq!(evidence_ids, vec!["backed"]);
}

// ---------------------------------------------------------------------------
// Coverage report and rendering
// ---------------------------------------------------------------------------

#[test]
fn coverage_report_golden_and_order_independent() {
    let mut backed_claim = base_claim("a.backed", SourceClass::FixtureBacked);
    backed_claim.coverage = vec![coverage("ties", 2), coverage("core", 2)];
    let mut backed_evidence = base_evidence("a.backed", SourceClass::FixtureBacked);
    backed_evidence.coverage = vec![coverage("ties", 8), coverage("bounds", 4)];
    let missing_claim = base_claim("b.missing", SourceClass::Synthetic);

    let b = bundle(
        vec![backed_claim.clone(), missing_claim.clone()],
        vec![backed_evidence.clone()],
    );
    let report = qualify(&b, &policy());
    let rendered = render_coverage_report(&b, &report, GradeFilter::all());
    assert_eq!(
        rendered,
        "evidence-report schema=1 filter=all total=2 shown=2 qualified=1 refused=1 bundle=ok\n\
         claim a.backed grade=fixture-backed status=qualified evidence=1 \
         coverage=bounds:4,core:2,ties:10 gaps=0\n\
         claim b.missing grade=synthetic status=refused evidence=0 \
         coverage=core:4 gaps=0 reason=missing-evidence: b.missing\n"
    );
    assert_eq!(
        render_coverage_report(&b, &report, GradeFilter::all()),
        rendered
    );

    // Reversing claim and evidence order yields the same deterministic report.
    let reversed = bundle(vec![missing_claim, backed_claim], vec![backed_evidence]);
    let reversed_report = qualify(&reversed, &policy());
    assert_eq!(
        render_coverage_report(&reversed, &reversed_report, GradeFilter::all()),
        rendered
    );
}

#[test]
fn report_filter_hides_lower_qualified_but_keeps_refusals() {
    let b = bundle(
        vec![
            base_claim("a.backed", SourceClass::FixtureBacked),
            base_claim("b.synthetic", SourceClass::Synthetic),
            base_claim("c.refused", SourceClass::Synthetic),
        ],
        vec![
            base_evidence("a.backed", SourceClass::FixtureBacked),
            base_evidence("b.synthetic", SourceClass::Synthetic),
        ],
    );
    let report = qualify(&b, &policy());
    let rendered = render_coverage_report(
        &b,
        &report,
        GradeFilter::at_least(SourceClass::FixtureBacked),
    );
    assert_eq!(
        rendered,
        "evidence-report schema=1 filter=fixture-backed total=3 shown=2 qualified=2 refused=1 bundle=ok\n\
         claim a.backed grade=fixture-backed status=qualified evidence=1 coverage=core:8 gaps=0\n\
         claim c.refused grade=synthetic status=refused evidence=0 coverage=core:4 gaps=0 \
         reason=missing-evidence: c.refused\n"
    );

    let external = render_coverage_report(
        &b,
        &report,
        GradeFilter::at_least(SourceClass::ExternalParity),
    );
    assert_eq!(
        external,
        "evidence-report schema=1 filter=external-parity total=3 shown=1 qualified=2 refused=1 bundle=ok\n\
         claim c.refused grade=synthetic status=refused evidence=0 coverage=core:4 gaps=0 \
         reason=missing-evidence: c.refused\n"
    );
}

#[test]
fn report_renders_bundle_refusal_explicitly() {
    let mut bad = bundle(
        vec![base_claim("a", SourceClass::FixtureBacked)],
        vec![base_evidence("a", SourceClass::FixtureBacked)],
    );
    bad.schema_version = SCHEMA_VERSION + 1;
    let report = qualify(&bad, &policy());
    assert_eq!(
        render_coverage_report(&bad, &report, GradeFilter::all()),
        "evidence-report schema=2 filter=all total=0 shown=0 qualified=0 refused=0 bundle=refused\n\
         bundle status=refused reason=schema-error: unsupported-schema-version found=2 expected=1\n"
    );

    let empty = bundle(Vec::new(), Vec::new());
    let report = qualify(&empty, &policy());
    assert_eq!(
        render_coverage_report(&empty, &report, GradeFilter::all()),
        "evidence-report schema=1 filter=all total=0 shown=0 qualified=0 refused=0 bundle=refused\n\
         bundle status=refused reason=no-claims\n"
    );
}

#[test]
fn report_shows_recorded_gaps_on_refused_claims() {
    let mut claim = base_claim("a.gapped", SourceClass::FixtureBacked);
    claim.gaps.push(gap("unbounded-inputs"));
    let b = bundle(
        vec![claim],
        vec![base_evidence("a.gapped", SourceClass::FixtureBacked)],
    );
    let report = qualify(&b, &policy());
    assert_eq!(
        render_coverage_report(&b, &report, GradeFilter::all()),
        "evidence-report schema=1 filter=all total=1 shown=1 qualified=0 refused=1 bundle=ok\n\
         claim a.gapped grade=fixture-backed status=refused evidence=1 coverage=core:8 gaps=1 \
         reason=gap-recorded: unbounded-inputs\n"
    );
}

#[test]
fn report_aggregates_multiple_evidence_records_and_unknown_claims() {
    let mut first = base_evidence("a", SourceClass::FixtureBacked);
    first.coverage = vec![coverage("part-one", 3)];
    let mut second = base_evidence("a", SourceClass::FixtureBacked);
    second.coverage = vec![coverage("part-one", 1), coverage("part-two", 2)];
    let mut claim = base_claim("a", SourceClass::FixtureBacked);
    claim.coverage = vec![coverage("part-one", 1)];
    let b = bundle(
        vec![claim],
        vec![
            first,
            second,
            base_evidence("ghost", SourceClass::FixtureBacked),
        ],
    );
    let report = qualify(&b, &policy());
    let rendered = render_coverage_report(&b, &report, GradeFilter::all());
    assert_eq!(
        rendered,
        "evidence-report schema=1 filter=all total=2 shown=2 qualified=1 refused=1 bundle=ok\n\
         claim a grade=fixture-backed status=qualified evidence=2 \
         coverage=part-one:5,part-two:2 gaps=0\n\
         claim ghost grade=- status=refused evidence=1 coverage=core:4 gaps=0 \
         reason=unknown-claim: ghost\n"
    );
}
