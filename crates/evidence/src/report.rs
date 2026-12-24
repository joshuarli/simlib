//! Deterministic compact coverage report and evidence-grade filter.
//!
//! [`GradeFilter`] selects records at or above a minimum [`SourceClass`] for
//! reporting and ad-hoc filtering. The grade order is only a selection aid:
//! filtering never relabels a record, and [`render_coverage_report`] always
//! lists refusals so a filter cannot hide a failure.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::model::{Claim, EvidenceBundle, EvidenceRecord, SourceClass};
use crate::qualify::{QualificationOutcome, QualificationReport};

/// Minimum source class accepted by a filter.
///
/// The filter compares [`SourceClass`] in its documented reporting order
/// (`unknown < inferred < synthetic < fixture-backed < proven-invariant <
/// external-parity`) and never changes the class of a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GradeFilter {
    min: SourceClass,
}

impl GradeFilter {
    /// Accepts every source class.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            min: SourceClass::Unknown,
        }
    }

    /// Accepts source classes at or above `min`.
    #[must_use]
    pub const fn at_least(min: SourceClass) -> Self {
        Self { min }
    }

    /// Returns the minimum accepted class.
    #[must_use]
    pub const fn min(self) -> SourceClass {
        self.min
    }

    /// Whether `grade` passes the filter.
    #[must_use]
    pub const fn accepts(self, grade: SourceClass) -> bool {
        grade.rank() >= self.min.rank()
    }

    /// Returns the claims whose declared class passes the filter, in input
    /// order.
    #[must_use]
    pub fn filter_claims<'a>(&self, claims: &'a [Claim]) -> Vec<&'a Claim> {
        claims
            .iter()
            .filter(|claim| self.accepts(claim.source_class))
            .collect()
    }

    /// Returns the evidence records whose declared class passes the filter,
    /// in input order.
    #[must_use]
    pub fn filter_evidence<'a>(&self, evidence: &'a [EvidenceRecord]) -> Vec<&'a EvidenceRecord> {
        evidence
            .iter()
            .filter(|record| self.accepts(record.source_class))
            .collect()
    }
}

/// Renders a compact, deterministic coverage report for a bundle and its
/// qualification report.
///
/// The header carries the schema version, filter, total outcomes, rendered
/// claim lines, and total qualified/refused outcome counts. Qualified claims
/// below the filter threshold are omitted; refused claims and a bundle-level
/// refusal are always rendered. Coverage counts merge the claim's coverage
/// with the coverage of every evidence record for that claim, grouped by area
/// in sorted order.
#[must_use]
pub fn render_coverage_report(
    bundle: &EvidenceBundle,
    qualification: &QualificationReport,
    filter: GradeFilter,
) -> String {
    let claims: BTreeMap<&str, &Claim> = bundle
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

    let mut body = String::new();
    let mut shown = 0usize;
    let mut qualified = 0usize;
    let mut refused = 0usize;
    for entry in qualification.outcomes() {
        let claim = claims.get(entry.claim_id.as_str()).copied();
        let records = evidence_by_claim
            .get(entry.claim_id.as_str())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let coverage = coverage_summary(claim, records);
        let gaps = claim.map_or(0, |claim| claim.gaps.len())
            + records
                .iter()
                .map(|record| record.gaps.len())
                .sum::<usize>();
        match &entry.outcome {
            QualificationOutcome::Qualified { grade } => {
                qualified += 1;
                if !filter.accepts(*grade) {
                    continue;
                }
                shown += 1;
                let _ = writeln!(
                    body,
                    "claim {} grade={} status=qualified evidence={} coverage={} gaps={}",
                    entry.claim_id,
                    grade,
                    records.len(),
                    coverage,
                    gaps
                );
            }
            QualificationOutcome::Refused { reason } => {
                refused += 1;
                shown += 1;
                let grade = claim.map_or_else(
                    || String::from("-"),
                    |claim| String::from(claim.source_class.label()),
                );
                let _ = writeln!(
                    body,
                    "claim {} grade={} status=refused evidence={} coverage={} gaps={} reason={}",
                    entry.claim_id,
                    grade,
                    records.len(),
                    coverage,
                    gaps,
                    reason
                );
            }
        }
    }

    let mut out = String::new();
    let filter_label = if filter.min == SourceClass::Unknown {
        "all"
    } else {
        filter.min.label()
    };
    let bundle_state = if qualification.bundle_refusal().is_some() {
        "refused"
    } else {
        "ok"
    };
    let _ = writeln!(
        out,
        "evidence-report schema={} filter={} total={} shown={} qualified={} refused={} bundle={}",
        qualification.schema_version(),
        filter_label,
        qualification.outcomes().len(),
        shown,
        qualified,
        refused,
        bundle_state
    );
    if let Some(reason) = qualification.bundle_refusal() {
        let _ = writeln!(out, "bundle status=refused reason={reason}");
    }
    out.push_str(&body);
    out
}

fn coverage_summary(claim: Option<&Claim>, records: &[&EvidenceRecord]) -> String {
    let mut totals: BTreeMap<&str, u64> = BTreeMap::new();
    if let Some(claim) = claim {
        for coverage in &claim.coverage {
            *totals.entry(coverage.area.as_str()).or_insert(0) += u64::from(coverage.cases);
        }
    }
    for record in records {
        for coverage in &record.coverage {
            *totals.entry(coverage.area.as_str()).or_insert(0) += u64::from(coverage.cases);
        }
    }
    if totals.is_empty() {
        return String::from("-");
    }
    let mut rendered = String::new();
    for (index, (area, cases)) in totals.iter().enumerate() {
        if index > 0 {
            rendered.push(',');
        }
        let _ = write!(rendered, "{area}:{cases}");
    }
    rendered
}
