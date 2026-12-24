//! Deterministic audit sampling of screened-out candidates.
//!
//! Screening rejects candidates cheaply; an audit measures how often the
//! screen was wrong (a false negative). The sampler selects screened-out
//! candidates with a seeded, recorded selection probability:
//!
//! - the population is canonically ordered by candidate id before sampling,
//!   so input order cannot influence the draw (no cherry-picking);
//! - a request below the 20% floor fails closed
//!   ([`FidelityError::AuditRateOutOfRange`]) instead of silently auditing
//!   less;
//! - populations with fewer than ten screened-out candidates are audited in
//!   full (selection probability 1.0), as is any population at rate 1.0;
//! - otherwise a SplitMix64 partial Fisher-Yates draw selects
//!   `ceil(rate * n)` candidates, always at least `ceil(n / 5)`, and the
//!   exact inclusion probability `selected / population` is recorded;
//! - every selected candidate requires a finding. Missing, duplicate or
//!   unknown findings fail closed ([`FidelityError::AuditFindingMismatch`]),
//!   so no audited candidate is ever silently dropped;
//! - the false-negative rate is reported with a Wilson score interval at a
//!   caller-declared confidence, plus the estimated number of false negatives
//!   across the whole screened-out population with the same interval scaled
//!   to the population size.

use std::fmt;

use sim_core::rng::Rng;
use sim_experiment::canonical::{CANONICAL_DECIMAL_PLACES, JsonWriter, fnv1a64_digest};
use sim_experiment::stats::{Interval, wilson_interval};

use crate::model::{
    AUDIT_ALGORITHM_VERSION, AUDIT_SCHEMA, FidelityError, SCHEMA_VERSION, validate_token,
};
use crate::policy::RejectionReason;

/// Minimum share of the screened-out population that must be audited.
pub const MIN_AUDIT_RATE: f64 = 0.20;

/// Populations smaller than this are audited in full.
pub const FULL_AUDIT_BELOW: usize = 10;

/// Canonical label of the deterministic audit sampling algorithm.
pub const AUDIT_SAMPLING_ALGORITHM: &str = "splitmix64-partial-fisher-yates";

/// One candidate that the promotion policy screened out.
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenedOutCandidate {
    /// Unique candidate identifier (token `A-Za-z0-9._:-`, at most 64 bytes).
    pub id: String,
    /// Nonempty, deterministically ordered rejection reasons produced by
    /// [`PromotionPolicy::check`](crate::policy::PromotionPolicy::check).
    pub reasons: Vec<RejectionReason>,
}

impl ScreenedOutCandidate {
    /// Builds a screened-out candidate record.
    #[must_use]
    pub fn new(id: impl Into<String>, reasons: Vec<RejectionReason>) -> Self {
        Self {
            id: id.into(),
            reasons,
        }
    }
}

/// Recorded randomized selection of screened-out candidates for audit.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditSelection {
    requested_rate: f64,
    seed: u64,
    population: usize,
    selected_count: usize,
    selection_probability: f64,
    population_digest: String,
    selected: Vec<String>,
}

impl AuditSelection {
    /// Returns the sampling algorithm label.
    #[must_use]
    pub const fn algorithm(&self) -> &'static str {
        AUDIT_SAMPLING_ALGORITHM
    }

    /// Returns the audit algorithm version.
    #[must_use]
    pub const fn algorithm_version(&self) -> u32 {
        AUDIT_ALGORITHM_VERSION
    }

    /// Returns the SplitMix64 generator version used for the draw.
    #[must_use]
    pub const fn rng_version(&self) -> u32 {
        Rng::VERSION
    }

    /// Returns the caller-declared audit rate.
    #[must_use]
    pub const fn requested_rate(&self) -> f64 {
        self.requested_rate
    }

    /// Returns the seed that reproduces the draw.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns the size of the screened-out population.
    #[must_use]
    pub const fn population(&self) -> usize {
        self.population
    }

    /// Returns the number of selected candidates.
    #[must_use]
    pub const fn selected_count(&self) -> usize {
        self.selected_count
    }

    /// Returns the exact inclusion probability `selected_count / population`.
    #[must_use]
    pub const fn selection_probability(&self) -> f64 {
        self.selection_probability
    }

    /// Returns the canonical digest (`fnv1a64:<16 hex>`) of the sorted
    /// screened-out population ids.
    #[must_use]
    pub fn population_digest(&self) -> &str {
        &self.population_digest
    }

    /// Returns the selected candidate ids in canonical (sorted) order.
    #[must_use]
    pub fn selected_ids(&self) -> &[String] {
        &self.selected
    }

    /// Whether the selection covers the whole population (no unsampled
    /// candidates remain).
    #[must_use]
    pub const fn is_full_audit(&self) -> bool {
        self.selected_count == self.population
    }
}

/// Samples screened-out candidates for audit.
///
/// The population is canonicalized (sorted by id) before the draw; the same
/// seed and the same population always select the same candidates. The
/// selection probability is recorded exactly as `selected_count / population`.
///
/// # Errors
///
/// Returns [`FidelityError::EmptyAuditPopulation`] for an empty population,
/// [`FidelityError::AuditRateOutOfRange`] when `requested_rate` is nonfinite,
/// below [`MIN_AUDIT_RATE`] or above 1.0, [`FidelityError::InvalidToken`] for
/// a malformed candidate id, [`FidelityError::UnscreenedAuditCandidate`] when
/// a candidate carries no rejection reasons,
/// [`FidelityError::DuplicateAuditCandidate`] for a repeated id,
/// [`FidelityError::Serialization`] if the population digest encoding fails,
/// or [`FidelityError::Sampling`] if bounded sampling fails.
pub fn sample_audit(
    population: &[ScreenedOutCandidate],
    requested_rate: f64,
    seed: u64,
) -> Result<AuditSelection, FidelityError> {
    if population.is_empty() {
        return Err(FidelityError::EmptyAuditPopulation);
    }
    validate_audit_rate(requested_rate)?;

    for candidate in population {
        validate_token(&candidate.id, "audit candidate id")?;
        if candidate.reasons.is_empty() {
            return Err(FidelityError::UnscreenedAuditCandidate {
                id: candidate.id.clone(),
            });
        }
    }

    let mut ids: Vec<String> = population
        .iter()
        .map(|candidate| candidate.id.clone())
        .collect();
    ids.sort();
    for pair in ids.windows(2) {
        if pair[0] == pair[1] {
            return Err(FidelityError::DuplicateAuditCandidate {
                id: pair[0].clone(),
            });
        }
    }

    let population_digest = population_digest(&ids)?;
    let n = ids.len();
    let selected_count = if n < FULL_AUDIT_BELOW {
        n
    } else {
        audit_count(n, requested_rate)
    };

    let selected = if selected_count == n {
        ids
    } else {
        let mut order: Vec<usize> = (0..n).collect();
        let mut rng = Rng::from_raw_state(seed);
        for index in 0..selected_count {
            let span = (n - index) as u64;
            let offset = rng.bounded_u64(span).map_err(FidelityError::Sampling)? as usize;
            order.swap(index, index + offset);
        }
        let mut chosen: Vec<String> = order[..selected_count]
            .iter()
            .map(|&position| ids[position].clone())
            .collect();
        chosen.sort();
        chosen
    };

    let selection_probability = selected_count as f64 / n as f64;
    debug_assert!(selected_count == n || selection_probability >= MIN_AUDIT_RATE);

    Ok(AuditSelection {
        requested_rate,
        seed,
        population: n,
        selected_count,
        selection_probability,
        population_digest,
        selected,
    })
}

fn validate_audit_rate(rate: f64) -> Result<(), FidelityError> {
    if !rate.is_finite() {
        return Err(FidelityError::AuditRateOutOfRange {
            rate,
            reason: "must be finite",
        });
    }
    if rate < MIN_AUDIT_RATE {
        return Err(FidelityError::AuditRateOutOfRange {
            rate,
            reason: "below the 0.20 audit floor",
        });
    }
    if rate > 1.0 {
        return Err(FidelityError::AuditRateOutOfRange {
            rate,
            reason: "above 1.0",
        });
    }
    Ok(())
}

fn audit_count(n: usize, rate: f64) -> usize {
    let raw = n as f64 * rate;
    // Snap values that are within rounding noise of an integer so that, for
    // example, rate 0.2 over 100 candidates selects exactly 20, not 21.
    let snapped = if (raw - raw.round()).abs() <= 1e-9 {
        raw.round()
    } else {
        raw
    };
    let requested = snapped.ceil() as usize;
    // Integer floor: at least 20% of the population.
    requested.clamp(n.div_ceil(5), n)
}

fn population_digest(sorted_ids: &[String]) -> Result<String, FidelityError> {
    let mut writer = JsonWriter::new();
    writer.begin_array().map_err(FidelityError::Serialization)?;
    for id in sorted_ids {
        writer.string(id).map_err(FidelityError::Serialization)?;
    }
    writer.end_array().map_err(FidelityError::Serialization)?;
    let encoded = writer.finish().map_err(FidelityError::Serialization)?;
    Ok(fnv1a64_digest(encoded.as_bytes()))
}

/// Audit verdict for one selected candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AuditVerdict {
    /// The candidate was actually acceptable: the screen rejected a faithful
    /// candidate (a false negative).
    FalseNegative,
    /// The candidate was genuinely unacceptable: the screen was right.
    ConfirmedRejection,
}

impl AuditVerdict {
    /// Returns the canonical lowercase label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FalseNegative => "false-negative",
            Self::ConfirmedRejection => "confirmed-rejection",
        }
    }
}

impl fmt::Display for AuditVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// One auditor finding for a selected candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditFinding {
    /// Selected candidate this finding applies to.
    pub candidate_id: String,
    /// Auditor verdict.
    pub verdict: AuditVerdict,
}

impl AuditFinding {
    /// Builds a finding.
    #[must_use]
    pub fn new(candidate_id: impl Into<String>, verdict: AuditVerdict) -> Self {
        Self {
            candidate_id: candidate_id.into(),
            verdict,
        }
    }
}

/// Completed audit with the measured false-negative rate and its uncertainty.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditReport {
    selection: AuditSelection,
    confidence: f64,
    false_negatives: usize,
    confirmed_rejections: usize,
    false_negative_rate: f64,
    false_negative_rate_interval: Interval,
    estimated_false_negatives_total: f64,
    estimated_false_negatives_interval: Interval,
    findings: Vec<AuditFinding>,
}

impl AuditReport {
    /// Returns the selection the audit was drawn from.
    #[must_use]
    pub const fn selection(&self) -> &AuditSelection {
        &self.selection
    }

    /// Returns the number of audited candidates.
    #[must_use]
    pub const fn audited(&self) -> usize {
        self.selection.selected_count
    }

    /// Returns the number of audited candidates the screen wrongly rejected.
    #[must_use]
    pub const fn false_negatives(&self) -> usize {
        self.false_negatives
    }

    /// Returns the number of audited candidates whose rejection was confirmed.
    #[must_use]
    pub const fn confirmed_rejections(&self) -> usize {
        self.confirmed_rejections
    }

    /// Returns the measured false-negative rate over audited candidates.
    #[must_use]
    pub const fn false_negative_rate(&self) -> f64 {
        self.false_negative_rate
    }

    /// Returns the two-sided Wilson score interval for the false-negative
    /// rate at the recorded confidence.
    #[must_use]
    pub const fn false_negative_rate_interval(&self) -> Interval {
        self.false_negative_rate_interval
    }

    /// Returns the confidence level of the recorded interval.
    #[must_use]
    pub const fn confidence(&self) -> f64 {
        self.confidence
    }

    /// Returns the point estimate of false negatives across the whole
    /// screened-out population (`rate * population`).
    #[must_use]
    pub const fn estimated_false_negatives_total(&self) -> f64 {
        self.estimated_false_negatives_total
    }

    /// Returns the interval for the estimated false negatives across the whole
    /// screened-out population.
    #[must_use]
    pub const fn estimated_false_negatives_interval(&self) -> Interval {
        self.estimated_false_negatives_interval
    }

    /// Returns the number of screened-out candidates left unaudited.
    #[must_use]
    pub const fn unaudited(&self) -> usize {
        self.selection.population - self.selection.selected_count
    }

    /// Returns the auditor findings in candidate-id order.
    #[must_use]
    pub fn findings(&self) -> &[AuditFinding] {
        &self.findings
    }

    /// Returns false-negative candidate ids in candidate-id order.
    pub fn false_negative_ids(&self) -> impl Iterator<Item = &str> {
        self.findings
            .iter()
            .filter(|finding| finding.verdict == AuditVerdict::FalseNegative)
            .map(|finding| finding.candidate_id.as_str())
    }

    /// Whether the audit found no false negatives.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.false_negatives == 0
    }

    /// Encodes the audit record (selection, probability, findings and
    /// uncertainty) as canonical JSON.
    ///
    /// # Errors
    ///
    /// Returns [`FidelityError::Serialization`] if a value cannot be encoded.
    pub fn encode_record(&self) -> Result<String, FidelityError> {
        let places = CANONICAL_DECIMAL_PLACES;
        let mut writer = JsonWriter::new();
        writer
            .begin_object()
            .map_err(FidelityError::Serialization)?;
        writer.key("schema").map_err(FidelityError::Serialization)?;
        writer
            .string(AUDIT_SCHEMA)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("schema_version")
            .map_err(FidelityError::Serialization)?;
        writer
            .u64(u64::from(SCHEMA_VERSION))
            .map_err(FidelityError::Serialization)?;
        writer
            .key("algorithm")
            .map_err(FidelityError::Serialization)?;
        writer
            .string(self.selection.algorithm())
            .map_err(FidelityError::Serialization)?;
        writer
            .key("algorithm_version")
            .map_err(FidelityError::Serialization)?;
        writer
            .u64(u64::from(self.selection.algorithm_version()))
            .map_err(FidelityError::Serialization)?;
        writer.key("seed").map_err(FidelityError::Serialization)?;
        writer
            .u64(self.selection.seed())
            .map_err(FidelityError::Serialization)?;
        writer
            .key("requested_rate")
            .map_err(FidelityError::Serialization)?;
        writer
            .fixed(self.selection.requested_rate(), places)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("population")
            .map_err(FidelityError::Serialization)?;
        writer
            .u64(self.selection.population() as u64)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("audited")
            .map_err(FidelityError::Serialization)?;
        writer
            .u64(self.audited() as u64)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("selection_probability")
            .map_err(FidelityError::Serialization)?;
        writer
            .fixed(self.selection.selection_probability(), places)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("population_digest")
            .map_err(FidelityError::Serialization)?;
        writer
            .string(self.selection.population_digest())
            .map_err(FidelityError::Serialization)?;
        writer
            .key("confidence")
            .map_err(FidelityError::Serialization)?;
        writer
            .fixed(self.confidence, places)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("false_negatives")
            .map_err(FidelityError::Serialization)?;
        writer
            .u64(self.false_negatives as u64)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("confirmed_rejections")
            .map_err(FidelityError::Serialization)?;
        writer
            .u64(self.confirmed_rejections as u64)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("false_negative_rate")
            .map_err(FidelityError::Serialization)?;
        writer
            .fixed(self.false_negative_rate, places)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("false_negative_rate_interval")
            .map_err(FidelityError::Serialization)?;
        write_interval(&mut writer, self.false_negative_rate_interval, places)?;
        writer
            .key("estimated_false_negatives_total")
            .map_err(FidelityError::Serialization)?;
        writer
            .fixed(self.estimated_false_negatives_total, places)
            .map_err(FidelityError::Serialization)?;
        writer
            .key("estimated_false_negatives_interval")
            .map_err(FidelityError::Serialization)?;
        write_interval(&mut writer, self.estimated_false_negatives_interval, places)?;
        writer
            .key("findings")
            .map_err(FidelityError::Serialization)?;
        writer.begin_array().map_err(FidelityError::Serialization)?;
        for finding in &self.findings {
            writer
                .begin_object()
                .map_err(FidelityError::Serialization)?;
            writer
                .key("candidate_id")
                .map_err(FidelityError::Serialization)?;
            writer
                .string(&finding.candidate_id)
                .map_err(FidelityError::Serialization)?;
            writer
                .key("verdict")
                .map_err(FidelityError::Serialization)?;
            writer
                .string(finding.verdict.label())
                .map_err(FidelityError::Serialization)?;
            writer.end_object().map_err(FidelityError::Serialization)?;
        }
        writer.end_array().map_err(FidelityError::Serialization)?;
        writer.end_object().map_err(FidelityError::Serialization)?;
        writer.finish().map_err(FidelityError::Serialization)
    }
}

fn write_interval(
    writer: &mut JsonWriter,
    interval: Interval,
    places: usize,
) -> Result<(), FidelityError> {
    writer
        .begin_object()
        .map_err(FidelityError::Serialization)?;
    writer.key("lower").map_err(FidelityError::Serialization)?;
    writer
        .fixed(interval.lower, places)
        .map_err(FidelityError::Serialization)?;
    writer.key("upper").map_err(FidelityError::Serialization)?;
    writer
        .fixed(interval.upper, places)
        .map_err(FidelityError::Serialization)?;
    writer.end_object().map_err(FidelityError::Serialization)?;
    Ok(())
}

/// Completes an audit by attaching findings to a selection and measuring the
/// false-negative rate and its uncertainty.
///
/// Findings must cover exactly the selected candidates: one finding per
/// selected candidate, no duplicates and no findings for unselected
/// candidates. Nothing is silently dropped.
///
/// # Errors
///
/// Returns [`FidelityError::AuditFindingMismatch`] when findings do not cover
/// exactly the selected candidates, or [`FidelityError::Statistics`] when the
/// confidence is not finite in `(0, 1)` or the Wilson interval cannot be
/// computed.
pub fn finalize_audit(
    selection: &AuditSelection,
    findings: &[AuditFinding],
    confidence: f64,
) -> Result<AuditReport, FidelityError> {
    let mut matched: Vec<Option<AuditVerdict>> = vec![None; selection.selected.len()];
    for finding in findings {
        let position = selection
            .selected
            .iter()
            .position(|id| id == &finding.candidate_id)
            .ok_or(FidelityError::AuditFindingMismatch {
                reason: "finding for candidate that was not selected",
            })?;
        if matched[position].is_some() {
            return Err(FidelityError::AuditFindingMismatch {
                reason: "duplicate finding for selected candidate",
            });
        }
        matched[position] = Some(finding.verdict);
    }
    let mut ordered: Vec<AuditFinding> = Vec::with_capacity(selection.selected.len());
    for (id, slot) in selection.selected.iter().zip(matched) {
        let Some(verdict) = slot else {
            return Err(FidelityError::AuditFindingMismatch {
                reason: "missing finding for selected candidate",
            });
        };
        ordered.push(AuditFinding {
            candidate_id: id.clone(),
            verdict,
        });
    }

    let audited = ordered.len();
    let false_negatives = ordered
        .iter()
        .filter(|finding| finding.verdict == AuditVerdict::FalseNegative)
        .count();
    let confirmed_rejections = audited - false_negatives;
    let false_negative_rate = false_negatives as f64 / audited as f64;
    let interval = wilson_interval(false_negatives as u64, audited as u64, confidence)
        .map_err(FidelityError::Statistics)?;
    let population = selection.population as f64;
    let estimated_false_negatives_total = false_negative_rate * population;
    let estimated_false_negatives_interval = Interval {
        lower: interval.lower * population,
        upper: interval.upper * population,
    };

    Ok(AuditReport {
        selection: selection.clone(),
        confidence,
        false_negatives,
        confirmed_rejections,
        false_negative_rate,
        false_negative_rate_interval: interval,
        estimated_false_negatives_total,
        estimated_false_negatives_interval,
        findings: ordered,
    })
}
