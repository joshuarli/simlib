//! Pure paired qualification evaluator.
//!
//! For one metric and horizon, the evaluator compares paired reference and
//! candidate observations on the same declared seed pairs and computes:
//!
//! - paired effect size error: the absolute mean candidate-minus-reference
//!   difference standardized by the reference sample standard deviation;
//! - mean absolute error and the signed mean difference;
//! - sign agreement: fraction of usable pairs where candidate and reference
//!   measurements have the same sign (`< 0`, `== 0`, `> 0`);
//! - accept/reject decision agreement, false acceptance and false rejection
//!   counts and rates (denominators are the reference decision classes);
//! - interval coverage: fraction of usable pairs whose candidate-supplied
//!   interval contains the reference measurement;
//! - runtime cost in caller-supplied integer CPU and action units (no wall
//!   clock is read anywhere);
//! - decision utility under caller-supplied utility weights and the
//!   candidate-to-reference utility ratio.
//!
//! Missing observations (`None`) are never silently dropped: every declared
//! pair is counted in exactly one of usable, missing-reference,
//! missing-candidate or missing-both, and the missing fraction is reported.
//! Invalid input (nonfinite value or interval, malformed interval, missing
//! decision on a usable pair, duplicate or malformed unit, overflowed cost)
//! is an explicit [`FidelityError`].

use sim_experiment::manifest::{ResourceUsage, SeedMatching, SeedPair};
use sim_experiment::stats::Interval;

use crate::model::{ArmKind, EvaluationTarget, FidelityError, UtilityWeights};

/// Minimum number of usable pairs required to compute the paired effect size
/// error: the reference sample standard deviation uses `n - 1` degrees of
/// freedom.
pub const MIN_USABLE_PAIRS: usize = 2;

/// Accept/reject decision taken by an arm on one paired unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Decision {
    /// The arm accepts the intervention or hypothesis on this unit.
    Accept,
    /// The arm rejects the intervention or hypothesis on this unit.
    Reject,
}

impl Decision {
    /// Returns the canonical lowercase label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Accept => "accept",
            Self::Reject => "reject",
        }
    }
}

/// Observation produced by one arm on one paired unit.
///
/// `value` is `None` when the observation is missing; missing pairs are
/// counted explicitly and excluded from paired statistics, while their
/// declared cost still counts toward the runtime cost sums. For a usable
/// pair (`value` is `Some`) the decision must be present; the candidate may
/// additionally declare an uncertainty interval around its value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArmObservation {
    /// Measured metric value, or `None` when the observation is missing.
    pub value: Option<f64>,
    /// Accept/reject decision taken from the measurement.
    pub decision: Option<Decision>,
    /// Caller-supplied uncertainty interval around `value`.
    pub interval: Option<Interval>,
    /// Caller-supplied runtime cost in integer CPU and action units.
    pub cost: ResourceUsage,
}

impl ArmObservation {
    /// Builds a complete observation without an interval.
    #[must_use]
    pub const fn measured(value: f64, decision: Decision, cost: ResourceUsage) -> Self {
        Self {
            value: Some(value),
            decision: Some(decision),
            interval: None,
            cost,
        }
    }

    /// Builds a complete observation with a candidate-supplied interval.
    #[must_use]
    pub const fn measured_with_interval(
        value: f64,
        decision: Decision,
        interval: Interval,
        cost: ResourceUsage,
    ) -> Self {
        Self {
            value: Some(value),
            decision: Some(decision),
            interval: Some(interval),
            cost,
        }
    }

    /// Builds a missing observation: no value and no decision, but the cost
    /// that was consumed is still declared.
    #[must_use]
    pub const fn missing(cost: ResourceUsage) -> Self {
        Self {
            value: None,
            decision: None,
            interval: None,
            cost,
        }
    }
}

/// One paired reference/candidate unit identified by its declared seed pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairedRecord {
    /// Independent replication unit (the declared seed pair).
    pub pair: SeedPair,
    /// Reference arm observation; the reference is the truth for the study.
    pub reference: ArmObservation,
    /// Candidate arm observation being qualified.
    pub candidate: ArmObservation,
}

/// Accept/reject decision confusion counts and rates over usable pairs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecisionStats {
    /// Both arms accepted.
    pub true_accept: usize,
    /// Both arms rejected.
    pub true_reject: usize,
    /// Candidate accepted while the reference rejected.
    pub false_accept: usize,
    /// Candidate rejected while the reference accepted.
    pub false_reject: usize,
    /// Pairs where candidate and reference decisions agree.
    pub agreement: usize,
    /// `agreement / usable_pairs`.
    pub agreement_rate: f64,
    /// Usable pairs where the reference accepted.
    pub reference_accepts: usize,
    /// Usable pairs where the reference rejected.
    pub reference_rejects: usize,
    /// `false_accept / reference_rejects`, or `None` when the reference
    /// never rejected.
    pub false_acceptance_rate: Option<f64>,
    /// `false_reject / reference_accepts`, or `None` when the reference
    /// never accepted.
    pub false_rejection_rate: Option<f64>,
}

/// Candidate interval coverage of the reference measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntervalCoverage {
    /// Usable pairs whose candidate interval contains the reference value.
    pub covered: usize,
    /// Usable pairs that declared a candidate interval.
    pub declared: usize,
    /// Usable pairs without a candidate interval (`usable_pairs - declared`).
    pub missing: usize,
    /// `covered / declared`, or `None` when no interval was declared.
    pub rate: Option<f64>,
}

/// Runtime cost sums and candidate-to-reference ratios in caller-supplied
/// integer units. Ratios are `None` when the reference total for that
/// resource is zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostStats {
    /// Total reference cost over all declared pairs.
    pub reference: ResourceUsage,
    /// Total candidate cost over all declared pairs.
    pub candidate: ResourceUsage,
    /// `candidate.cpu_millis / reference.cpu_millis`.
    pub cpu_ratio: Option<f64>,
    /// `candidate.actions / reference.actions`.
    pub action_ratio: Option<f64>,
}

/// Decision utility under the supplied utility weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UtilityStats {
    /// Utility of the reference decisions (the truth).
    pub reference: f64,
    /// Utility of the candidate decisions.
    pub candidate: f64,
    /// `candidate / reference`; the denominator is positive for validated
    /// weights and at least one usable pair.
    pub ratio: f64,
    /// Weights the utility was computed with; the promotion policy requires
    /// these to equal its predeclared weights.
    pub weights: UtilityWeights,
}

/// Complete deterministic evaluation of one metric at one horizon.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricEvaluation {
    /// Metric and horizon the records were evaluated at.
    pub target: EvaluationTarget,
    /// Total declared pairs.
    pub declared_pairs: usize,
    /// Pairs with both measurements present.
    pub usable_pairs: usize,
    /// Pairs with only the candidate measurement present.
    pub missing_reference: usize,
    /// Pairs with only the reference measurement present.
    pub missing_candidate: usize,
    /// Pairs with neither measurement present.
    pub missing_both: usize,
    /// `(declared_pairs - usable_pairs) / declared_pairs`.
    pub missing_fraction: f64,
    /// Mean reference value over usable pairs.
    pub mean_reference: f64,
    /// Mean candidate value over usable pairs.
    pub mean_candidate: f64,
    /// Mean of `candidate - reference` over usable pairs.
    pub mean_difference: f64,
    /// Mean of `|candidate - reference|` over usable pairs.
    pub mean_absolute_error: f64,
    /// Sample standard deviation (`n - 1`) of reference values.
    pub reference_sd: f64,
    /// `|mean_difference| / reference_sd`.
    pub effect_size_error: f64,
    /// Usable pairs where candidate and reference signs agree.
    pub sign_agreements: usize,
    /// `sign_agreements / usable_pairs`.
    pub sign_agreement_rate: f64,
    /// Decision confusion counts and rates.
    pub decision: DecisionStats,
    /// Candidate interval coverage.
    pub interval: IntervalCoverage,
    /// Runtime cost sums and ratios.
    pub cost: CostStats,
    /// Decision utility and ratio.
    pub utility: UtilityStats,
    /// Declared seed pairs in canonical order.
    pub units: Vec<SeedPair>,
}

impl MetricEvaluation {
    /// Returns the number of declared pairs that were not usable.
    #[must_use]
    pub const fn missing_total(&self) -> usize {
        self.missing_reference + self.missing_candidate + self.missing_both
    }

    /// Returns the declared seed pairs in canonical order.
    #[must_use]
    pub fn units(&self) -> &[SeedPair] {
        &self.units
    }
}

/// Evaluates paired reference/candidate records for one metric and horizon.
///
/// # Errors
///
/// Returns an explicit [`FidelityError`] for an empty study, malformed or
/// duplicate units, nonfinite values, invalid intervals, a usable pair
/// missing a decision, cost overflow, fewer than [`MIN_USABLE_PAIRS`] usable
/// pairs, zero reference spread, or invalid utility weights.
pub fn evaluate(
    target: &EvaluationTarget,
    records: &[PairedRecord],
    weights: &UtilityWeights,
) -> Result<MetricEvaluation, FidelityError> {
    weights.validate()?;
    if records.is_empty() {
        return Err(FidelityError::EmptyStudy);
    }

    let mut seen_units: Vec<(u64, u64)> = Vec::with_capacity(records.len());
    let mut reference_cost = ResourceUsage {
        cpu_millis: 0,
        actions: 0,
    };
    let mut candidate_cost = ResourceUsage {
        cpu_millis: 0,
        actions: 0,
    };
    let mut missing_reference = 0usize;
    let mut missing_candidate = 0usize;
    let mut missing_both = 0usize;
    let mut usable: Vec<(f64, f64, Decision, Decision, Option<Interval>, SeedPair)> = Vec::new();

    for record in records {
        let pair = record.pair;
        if pair.matching == SeedMatching::MatchedExogenous
            && pair.control_seed != pair.intervention_seed
        {
            return Err(FidelityError::InvalidUnit {
                control_seed: pair.control_seed,
                intervention_seed: pair.intervention_seed,
                reason: "matched arm requires equal seeds",
            });
        }
        let key = (pair.control_seed, pair.intervention_seed);
        if seen_units.contains(&key) {
            return Err(FidelityError::DuplicateUnit {
                control_seed: pair.control_seed,
                intervention_seed: pair.intervention_seed,
            });
        }
        seen_units.push(key);

        validate_arm(pair.control_seed, ArmKind::Reference, &record.reference)?;
        validate_arm(pair.control_seed, ArmKind::Candidate, &record.candidate)?;

        reference_cost.cpu_millis = reference_cost
            .cpu_millis
            .checked_add(record.reference.cost.cpu_millis)
            .ok_or(FidelityError::CostOverflow)?;
        reference_cost.actions = reference_cost
            .actions
            .checked_add(record.reference.cost.actions)
            .ok_or(FidelityError::CostOverflow)?;
        candidate_cost.cpu_millis = candidate_cost
            .cpu_millis
            .checked_add(record.candidate.cost.cpu_millis)
            .ok_or(FidelityError::CostOverflow)?;
        candidate_cost.actions = candidate_cost
            .actions
            .checked_add(record.candidate.cost.actions)
            .ok_or(FidelityError::CostOverflow)?;

        match (record.reference.value, record.candidate.value) {
            (Some(reference_value), Some(candidate_value)) => {
                let reference_decision =
                    record
                        .reference
                        .decision
                        .ok_or(FidelityError::MissingDecision {
                            control_seed: pair.control_seed,
                            arm: ArmKind::Reference,
                        })?;
                let candidate_decision =
                    record
                        .candidate
                        .decision
                        .ok_or(FidelityError::MissingDecision {
                            control_seed: pair.control_seed,
                            arm: ArmKind::Candidate,
                        })?;
                usable.push((
                    reference_value,
                    candidate_value,
                    reference_decision,
                    candidate_decision,
                    record.candidate.interval,
                    pair,
                ));
            }
            (None, Some(_)) => missing_reference += 1,
            (Some(_), None) => missing_candidate += 1,
            (None, None) => missing_both += 1,
        }
    }

    if usable.len() < MIN_USABLE_PAIRS {
        return Err(FidelityError::InsufficientUsablePairs {
            usable: usable.len(),
            required: MIN_USABLE_PAIRS,
        });
    }

    let n = usable.len();
    let mut sum_reference = 0.0_f64;
    let mut sum_candidate = 0.0_f64;
    for &(reference_value, candidate_value, ..) in &usable {
        sum_reference += reference_value;
        sum_candidate += candidate_value;
    }
    let mean_reference = sum_reference / n as f64;
    let mean_candidate = sum_candidate / n as f64;

    let mut sum_difference = 0.0_f64;
    let mut sum_absolute_error = 0.0_f64;
    let mut sum_squares_reference = 0.0_f64;
    let mut sign_agreements = 0usize;
    let mut true_accept = 0usize;
    let mut true_reject = 0usize;
    let mut false_accept = 0usize;
    let mut false_reject = 0usize;
    let mut interval_covered = 0usize;
    let mut interval_declared = 0usize;

    for &(reference_value, candidate_value, reference_decision, candidate_decision, interval, _) in
        &usable
    {
        let difference = candidate_value - reference_value;
        sum_difference += difference;
        sum_absolute_error += difference.abs();
        let deviation = reference_value - mean_reference;
        sum_squares_reference += deviation * deviation;
        if sign(candidate_value) == sign(reference_value) {
            sign_agreements += 1;
        }
        match (reference_decision, candidate_decision) {
            (Decision::Accept, Decision::Accept) => true_accept += 1,
            (Decision::Reject, Decision::Reject) => true_reject += 1,
            (Decision::Reject, Decision::Accept) => false_accept += 1,
            (Decision::Accept, Decision::Reject) => false_reject += 1,
        }
        if let Some(interval) = interval {
            interval_declared += 1;
            if interval.lower <= reference_value && reference_value <= interval.upper {
                interval_covered += 1;
            }
        }
    }

    let mean_difference = sum_difference / n as f64;
    let mean_absolute_error = sum_absolute_error / n as f64;
    let variance_reference = sum_squares_reference / (n - 1) as f64;
    let reference_sd = variance_reference.sqrt();
    if reference_sd == 0.0 || !reference_sd.is_finite() {
        return Err(FidelityError::ZeroReferenceSpread);
    }
    let effect_size_error = mean_difference.abs() / reference_sd;

    let reference_accepts = true_accept + false_reject;
    let reference_rejects = true_reject + false_accept;
    let agreement = true_accept + true_reject;
    let decision = DecisionStats {
        true_accept,
        true_reject,
        false_accept,
        false_reject,
        agreement,
        agreement_rate: agreement as f64 / n as f64,
        reference_accepts,
        reference_rejects,
        false_acceptance_rate: if reference_rejects == 0 {
            None
        } else {
            Some(false_accept as f64 / reference_rejects as f64)
        },
        false_rejection_rate: if reference_accepts == 0 {
            None
        } else {
            Some(false_reject as f64 / reference_accepts as f64)
        },
    };

    let interval = IntervalCoverage {
        covered: interval_covered,
        declared: interval_declared,
        missing: n - interval_declared,
        rate: if interval_declared == 0 {
            None
        } else {
            Some(interval_covered as f64 / interval_declared as f64)
        },
    };

    let cost = CostStats {
        reference: reference_cost,
        candidate: candidate_cost,
        cpu_ratio: ratio(candidate_cost.cpu_millis, reference_cost.cpu_millis),
        action_ratio: ratio(candidate_cost.actions, reference_cost.actions),
    };

    let reference_utility = reference_accepts as f64 * weights.true_accept
        + reference_rejects as f64 * weights.true_reject;
    let candidate_utility = true_accept as f64 * weights.true_accept
        + true_reject as f64 * weights.true_reject
        + false_accept as f64 * weights.false_accept
        + false_reject as f64 * weights.false_reject;
    let utility = UtilityStats {
        reference: reference_utility,
        candidate: candidate_utility,
        ratio: candidate_utility / reference_utility,
        weights: *weights,
    };

    let mut units: Vec<SeedPair> = usable.iter().map(|entry| entry.5).collect();
    // Every declared pair is a unit, including missing ones: units identify
    // the frozen population the evaluation covered.
    for record in records {
        if !units.contains(&record.pair) {
            units.push(record.pair);
        }
    }
    units.sort_by(|left, right| {
        (
            left.control_seed,
            left.intervention_seed,
            left.matching.as_str(),
        )
            .cmp(&(
                right.control_seed,
                right.intervention_seed,
                right.matching.as_str(),
            ))
    });

    let declared_pairs = records.len();
    let usable_pairs = n;
    let missing_fraction = (declared_pairs - usable_pairs) as f64 / declared_pairs as f64;

    Ok(MetricEvaluation {
        target: target.clone(),
        declared_pairs,
        usable_pairs,
        missing_reference,
        missing_candidate,
        missing_both,
        missing_fraction,
        mean_reference,
        mean_candidate,
        mean_difference,
        mean_absolute_error,
        reference_sd,
        effect_size_error,
        sign_agreements,
        sign_agreement_rate: sign_agreements as f64 / n as f64,
        decision,
        interval,
        cost,
        utility,
        units,
    })
}

fn validate_arm(
    control_seed: u64,
    arm: ArmKind,
    observation: &ArmObservation,
) -> Result<(), FidelityError> {
    if let Some(value) = observation.value
        && !value.is_finite()
    {
        return Err(FidelityError::NonFiniteValue { control_seed, arm });
    }
    if let Some(interval) = observation.interval
        && (!interval.lower.is_finite()
            || !interval.upper.is_finite()
            || interval.lower > interval.upper)
    {
        return Err(FidelityError::InvalidInterval { control_seed, arm });
    }
    Ok(())
}

fn sign(value: f64) -> i8 {
    if value > 0.0 {
        1
    } else if value < 0.0 {
        -1
    } else {
        0
    }
}

fn ratio(numerator: u64, denominator: u64) -> Option<f64> {
    if denominator == 0 {
        None
    } else {
        Some(numerator as f64 / denominator as f64)
    }
}
