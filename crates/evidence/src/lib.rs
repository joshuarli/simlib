//! Claim and evidence qualification for deterministic simulations.
//!
//! `sim-evidence` owns a synthetic, offline schema for evidence claims and the
//! records that support them ([`model`]), fail-closed qualification of those
//! claims ([`mod@qualify`]), and a deterministic compact coverage report with an
//! evidence-grade filter ([`report`]).
//!
//! The crate is `no_std` + `alloc` compatible and has no external
//! dependencies. It accepts generic claims, rules and fixtures only: mapping
//! an external game or engine oracle into this schema belongs in consumers.
//! Every source class and every qualification refusal is explicit; nothing
//! defaults to a stronger grade.
//!
//! The filter order of [`SourceClass`] is a reporting aid, not a promotion
//! rule. Records keep exactly the class they declare.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod model;
pub mod qualify;
pub mod report;

pub use model::{
    Claim, ClaimId, CoverageRecord, Digest, EvidenceBundle, EvidenceRecord, FixtureIdentity,
    GapRecord, OracleVersion, RuleId, SCHEMA_VERSION, SchemaError, SourceClass, ValidationStatus,
};
pub use qualify::{
    ClaimQualification, FixtureTable, QualificationOutcome, QualificationPolicy,
    QualificationRefusal, QualificationReport, qualify, qualify_with_fixtures,
};
pub use report::{GradeFilter, render_coverage_report};
