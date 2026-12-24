//! Pure deterministic statistics for paired experiments.
//!
//! # Units and independence
//!
//! The independent replication unit is the declared seed pair (a matched
//! control/intervention unit). Every paired statistic here consumes one
//! observation per seed pair per arm: consumers aggregate agents, episodes or
//! other correlated sub-units into a single seed-level metric before calling
//! this module. Bootstrap resampling draws whole seed pairs with replacement;
//! it never treats correlated agents or episodes as independent samples. When
//! a seed pair contains multiple episodes, compute the seed-level summary
//! first (or resample the whole seed-pair cluster by passing its paired
//! summary), never pool episode rows as if they were independent seeds.
//!
//! # Percentile convention
//!
//! [`crate::stats::percentile`] uses linear interpolation between order statistics (the
//! common R type 7 / NumPy default definition): for sorted values
//! `x[0..n]` and quantile `q` in `[0, 1]`, let `h = q * (n - 1)`, `lo =
//! floor(h)` and `hi = ceil(h)`; the result is `x[lo] + (h - lo) * (x[hi] -
//! x[lo])`. At `q = 0` and `q = 1` this returns the minimum and maximum.
//!
//! # Bootstrap assumptions
//!
//! [`crate::stats::paired_mean_difference`] computes the nonparametric percentile bootstrap
//! interval of the paired mean difference `intervention - control`:
//!
//! - valid seed-pair differences are exchangeable independent draws (one
//!   independent unit per seed pair);
//! - resampling is with replacement over the valid pair differences, with a
//!   fixed number of resamples and an unbiased rejection-sampled index stream
//!   from the versioned SplitMix64 generator;
//! - the stream seed is explicit in [`crate::stats::BootstrapConfig::seed`]; report assembly
//!   derives a per-metric seed with [`crate::stats::derive_metric_bootstrap_seed`] so the
//!   stream is reproducible and independent of data ordering within a metric;
//! - the interval is the percentile interval at the declared two-sided
//!   confidence using the same linear-interpolation percentile convention.
//!
//! The percentile bootstrap is approximate: it has weak coverage for very
//! small pair counts, discrete heavy ties or skewed distributions, and it is
//! not studentized or bias-corrected. A tiny or degenerate resample (for
//! example one valid pair) produces a degenerate interval rather than a
//! fabricated uncertainty claim; decision rules additionally enforce a
//! declared minimum valid-pair fraction.
//!
//! # Missing-data policy
//!
//! Paired inputs are `Option<f64>` per arm. `None` is an explicit missing
//! observation (for example a failed run) and `Some(NaN)` or a nonfinite
//! value is invalid input and fails closed. A pair is usable only when both
//! arms are present; otherwise the whole seed pair is excluded listwise, never
//! imputed and never treated as zero. Counts of total, valid and excluded
//! pairs and arm-specific missingness are returned alongside every estimate so
//! reports state exactly what was excluded. Sign-test ties (zero differences)
//! are excluded from the standard binomial test and reported separately.
//!
//! # Tests, multiplicity and practical effect
//!
//! [`crate::stats::sign_test`] is the exact two-sided binomial sign test on the nonzero
//! paired differences (null probability 0.5 per sign). [`crate::stats::wilson_interval`]
//! gives a score interval for a binomial proportion; the report uses it for
//! the positive-sign rate among tested pairs. [`crate::stats::adjust_p_values`] implements a
//! predeclared multiplicity policy across planned metrics: none, Bonferroni or
//! Holm-Bonferroni step-down (family-wise error control over all planned
//! metrics, including metrics whose test statistic is missing, which count
//! toward the family size).
//!
//! Statistical significance is not practical significance. A decision needs
//! both a multiplicity-adjusted sign-test p-value below the declared alpha and
//! a point estimate at least as large as the declared practical-effect
//! threshold in the beneficial direction (plus a bootstrap interval excluding
//! zero). A non-significant result is reported as indeterminate, never as
//! proof of equivalence.

use sim_core::rng::Rng;

use crate::canonical::fnv1a64_hash;

/// Confidence interval bounds on the real line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    /// Lower bound.
    pub lower: f64,
    /// Upper bound.
    pub upper: f64,
}

/// Numeric summary of a finite sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// Number of values summarized.
    pub count: usize,
    /// Arithmetic mean.
    pub mean: f64,
    /// Smallest value.
    pub min: f64,
    /// Largest value.
    pub max: f64,
    /// Lower quartile (`percentile(0.25)`).
    pub p25: f64,
    /// Median (`percentile(0.50)`).
    pub median: f64,
    /// Upper quartile (`percentile(0.75)`).
    pub p75: f64,
    /// Sample standard deviation with `n - 1` denominator; `None` for `n < 2`.
    pub sample_stddev: Option<f64>,
}

/// Deterministic bootstrap configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrapConfig {
    /// Explicit generator seed for the resampling stream.
    pub seed: u64,
    /// Number of bootstrap resamples; must be at least one.
    pub resamples: u32,
    /// Two-sided confidence level in `(0, 1)`.
    pub confidence: f64,
}

impl BootstrapConfig {
    /// Creates a validated bootstrap configuration.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidResamples`] when `resamples` is zero and
    /// [`StatsError::InvalidConfidence`] when `confidence` is not finite in
    /// `(0, 1)`.
    pub fn new(seed: u64, resamples: u32, confidence: f64) -> Result<Self, StatsError> {
        validate_confidence(confidence)?;
        if resamples == 0 {
            return Err(StatsError::InvalidResamples);
        }
        Ok(Self {
            seed,
            resamples,
            confidence,
        })
    }

    pub(crate) fn validate(&self) -> Result<(), StatsError> {
        validate_confidence(self.confidence)?;
        if self.resamples == 0 {
            return Err(StatsError::InvalidResamples);
        }
        Ok(())
    }
}

/// Paired mean difference (`intervention - control`) with a deterministic
/// percentile bootstrap interval and explicit missingness counts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairedDifference {
    /// Total declared pairs.
    pub pairs_total: usize,
    /// Pairs with both arms present.
    pub pairs_valid: usize,
    /// Pairs excluded because at least one arm is missing (`pairs_total -
    /// pairs_valid`).
    pub pairs_excluded: usize,
    /// Pairs with a missing control observation.
    pub control_missing: usize,
    /// Pairs with a missing intervention observation.
    pub intervention_missing: usize,
    /// Pairs with both arms missing.
    pub both_missing: usize,
    /// Mean of `intervention - control` over valid pairs.
    pub mean_difference: f64,
    /// Deterministic percentile bootstrap interval for `mean_difference`.
    pub bootstrap_interval: Interval,
    /// Confidence level used for the interval.
    pub confidence: f64,
    /// Number of bootstrap resamples.
    pub resamples: u32,
    /// Stream seed used for resampling.
    pub bootstrap_seed: u64,
}

/// Two-sided exact sign test result on paired differences.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignTestResult {
    /// Total declared pairs.
    pub pairs_total: usize,
    /// Pairs with both arms present.
    pub pairs_valid: usize,
    /// Pairs excluded because at least one arm is missing.
    pub pairs_excluded: usize,
    /// Pairs with a strictly positive difference.
    pub positive: u64,
    /// Pairs with a strictly negative difference.
    pub negative: u64,
    /// Pairs with a zero difference.
    pub ties: u64,
    /// Number of pairs entering the binomial test.
    pub tested: u64,
    /// Two-sided p-value; `None` when `tested == 0`.
    pub p_value: Option<f64>,
}

/// Predeclared multiple-comparison strategy across planned metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultipleComparison {
    /// Report raw p-values without adjustment.
    None,
    /// Bonferroni: multiply each p-value by the family size, clamped to one.
    Bonferroni,
    /// Holm-Bonferroni step-down: sorted p-values are multiplied by
    /// `family_size - rank + 1` and made monotone nondecreasing, clamped to
    /// one.
    HolmBonferroni,
}

impl MultipleComparison {
    /// Returns the canonical lowercase code for the strategy.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Bonferroni => "bonferroni",
            Self::HolmBonferroni => "holm_bonferroni",
        }
    }
}

/// Error produced by pure statistical functions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatsError {
    /// An input slice was empty.
    EmptyInput,
    /// Paired arms had different lengths.
    LengthMismatch {
        /// Length of the control slice.
        control: usize,
        /// Length of the intervention slice.
        intervention: usize,
    },
    /// An input value at this index was NaN or infinite.
    NonFiniteInput {
        /// Zero-based input index.
        index: usize,
    },
    /// A computation produced a nonfinite result.
    NonFiniteResult,
    /// A quantile was outside `[0, 1]` or nonfinite.
    InvalidQuantile,
    /// A probability was outside `(0, 1]` or nonfinite.
    InvalidProbability,
    /// A confidence level was not finite inside `(0, 1)`.
    InvalidConfidence,
    /// A resample count was zero.
    InvalidResamples,
    /// A p-value at this index was outside `[0, 1]` or nonfinite.
    InvalidPValue {
        /// Zero-based input index.
        index: usize,
    },
    /// No pair had both arms present.
    NoValidPairs,
    /// A Wilson interval was requested with zero trials.
    NoTrials,
    /// More successes than trials were supplied.
    SuccessesExceedTrials {
        /// Requested successes.
        successes: u64,
        /// Requested trials.
        trials: u64,
    },
    /// A fixed z value was negative or nonfinite.
    InvalidZ,
}

impl std::fmt::Display for StatsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyInput => f.write_str("statistics input is empty"),
            Self::LengthMismatch {
                control,
                intervention,
            } => write!(
                f,
                "paired inputs differ in length: control {control}, intervention {intervention}"
            ),
            Self::NonFiniteInput { index } => {
                write!(f, "nonfinite input value at index {index}")
            }
            Self::NonFiniteResult => f.write_str("statistical computation is nonfinite"),
            Self::InvalidQuantile => f.write_str("quantile must be finite in [0, 1]"),
            Self::InvalidProbability => f.write_str("probability must be finite in (0, 1)"),
            Self::InvalidConfidence => f.write_str("confidence must be finite in (0, 1)"),
            Self::InvalidResamples => f.write_str("bootstrap resamples must be at least one"),
            Self::InvalidPValue { index } => {
                write!(f, "p-value at index {index} must be finite in [0, 1]")
            }
            Self::NoValidPairs => f.write_str("no paired observation has both arms present"),
            Self::NoTrials => f.write_str("Wilson interval requires at least one trial"),
            Self::SuccessesExceedTrials { successes, trials } => {
                write!(f, "successes ({successes}) exceed trials ({trials})")
            }
            Self::InvalidZ => f.write_str("z must be finite and nonnegative"),
        }
    }
}

impl std::error::Error for StatsError {}

fn check_finite(value: f64, index: usize) -> Result<(), StatsError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(StatsError::NonFiniteInput { index })
    }
}

fn validate_confidence(confidence: f64) -> Result<(), StatsError> {
    if confidence.is_finite() && confidence > 0.0 && confidence < 1.0 {
        Ok(())
    } else {
        Err(StatsError::InvalidConfidence)
    }
}

/// Validates finite values and returns them sorted ascending.
pub(crate) fn sorted_validated(values: &[f64]) -> Result<Vec<f64>, StatsError> {
    for (index, &value) in values.iter().enumerate() {
        check_finite(value, index)?;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    Ok(sorted)
}

/// Arithmetic mean of a nonempty finite slice.
pub(crate) fn mean_of(values: &[f64]) -> Result<f64, StatsError> {
    if values.is_empty() {
        return Err(StatsError::EmptyInput);
    }
    let mut sum = 0.0_f64;
    for &value in values {
        sum += value;
    }
    let mean = sum / values.len() as f64;
    if mean.is_finite() {
        Ok(mean)
    } else {
        Err(StatsError::NonFiniteResult)
    }
}

/// Sample standard deviation (`n - 1` denominator) of a finite slice.
pub(crate) fn sample_stddev_of(values: &[f64], mean: f64) -> Result<Option<f64>, StatsError> {
    if values.len() < 2 {
        return Ok(None);
    }
    let mut sum_squares = 0.0_f64;
    for &value in values {
        let centered = value - mean;
        sum_squares += centered * centered;
    }
    let variance = sum_squares / (values.len() - 1) as f64;
    let stddev = variance.sqrt();
    if stddev.is_finite() {
        Ok(Some(stddev))
    } else {
        Err(StatsError::NonFiniteResult)
    }
}

/// Linear-interpolation percentile of sorted values; `quantile` is validated.
pub(crate) fn percentile_sorted(sorted: &[f64], quantile: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let h = quantile * (sorted.len() - 1) as f64;
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let fraction = h - lo as f64;
        sorted[lo] + fraction * (sorted[hi] - sorted[lo])
    }
}

/// Linear-interpolation percentile of `values`.
///
/// `quantile` must be finite in `[0, 1]`; values must be nonempty and finite.
/// See the module documentation for the exact interpolation convention.
///
/// # Errors
///
/// Returns [`StatsError::EmptyInput`], [`StatsError::InvalidQuantile`],
/// [`StatsError::NonFiniteInput`], or [`StatsError::NonFiniteResult`].
pub fn percentile(values: &[f64], quantile: f64) -> Result<f64, StatsError> {
    if values.is_empty() {
        return Err(StatsError::EmptyInput);
    }
    if !quantile.is_finite() || !(0.0..=1.0).contains(&quantile) {
        return Err(StatsError::InvalidQuantile);
    }
    let sorted = sorted_validated(values)?;
    let result = percentile_sorted(&sorted, quantile);
    if result.is_finite() {
        Ok(result)
    } else {
        Err(StatsError::NonFiniteResult)
    }
}

/// Computes a typed numeric summary of `values`.
///
/// # Errors
///
/// Fails closed on empty input, nonfinite values or nonfinite aggregates.
pub fn summarize(values: &[f64]) -> Result<Summary, StatsError> {
    if values.is_empty() {
        return Err(StatsError::EmptyInput);
    }
    let sorted = sorted_validated(values)?;
    let mean = mean_of(&sorted)?;
    let sample_stddev = sample_stddev_of(&sorted, mean)?;
    let summary = Summary {
        count: sorted.len(),
        mean,
        min: sorted[0],
        max: sorted[sorted.len() - 1],
        p25: percentile_sorted(&sorted, 0.25),
        median: percentile_sorted(&sorted, 0.50),
        p75: percentile_sorted(&sorted, 0.75),
        sample_stddev,
    };
    if summary.p25.is_finite()
        && summary.median.is_finite()
        && summary.p75.is_finite()
        && summary.min.is_finite()
        && summary.max.is_finite()
    {
        Ok(summary)
    } else {
        Err(StatsError::NonFiniteResult)
    }
}

/// Computes the linear-interpolation percentile interval of `values`.
///
/// The lower bound is `percentile(values, (1 - confidence) / 2)` and the
/// upper bound is `percentile(values, (1 + confidence) / 2)`.
///
/// # Errors
///
/// Fails closed on empty input, nonfinite values, invalid confidence or a
/// nonfinite result.
pub fn sample_interval(values: &[f64], confidence: f64) -> Result<Interval, StatsError> {
    validate_confidence(confidence)?;
    if values.is_empty() {
        return Err(StatsError::EmptyInput);
    }
    let sorted = sorted_validated(values)?;
    interval_from_sorted(&sorted, confidence)
}

/// Percentile interval over sorted, validated, nonempty values.
pub(crate) fn interval_from_sorted(
    sorted: &[f64],
    confidence: f64,
) -> Result<Interval, StatsError> {
    validate_confidence(confidence)?;
    if sorted.is_empty() {
        return Err(StatsError::EmptyInput);
    }
    for (index, &value) in sorted.iter().enumerate() {
        check_finite(value, index)?;
    }
    let tail = (1.0 - confidence) / 2.0;
    let interval = Interval {
        lower: percentile_sorted(sorted, tail),
        upper: percentile_sorted(sorted, 1.0 - tail),
    };
    if interval.lower.is_finite() && interval.upper.is_finite() {
        Ok(interval)
    } else {
        Err(StatsError::NonFiniteResult)
    }
}

/// Missingness counts and valid paired differences in declared pair order.
pub(crate) struct PairedData {
    pub(crate) pairs_total: usize,
    pub(crate) pairs_valid: usize,
    pub(crate) pairs_excluded: usize,
    pub(crate) control_missing: usize,
    pub(crate) intervention_missing: usize,
    pub(crate) both_missing: usize,
    pub(crate) differences: Vec<f64>,
}

/// Validates paired inputs and extracts listwise-complete differences.
pub(crate) fn paired_data(
    control: &[Option<f64>],
    intervention: &[Option<f64>],
) -> Result<PairedData, StatsError> {
    if control.len() != intervention.len() {
        return Err(StatsError::LengthMismatch {
            control: control.len(),
            intervention: intervention.len(),
        });
    }
    let mut data = PairedData {
        pairs_total: control.len(),
        pairs_valid: 0,
        pairs_excluded: 0,
        control_missing: 0,
        intervention_missing: 0,
        both_missing: 0,
        differences: Vec::new(),
    };
    for index in 0..control.len() {
        let control_value = control[index];
        let intervention_value = intervention[index];
        if let Some(value) = control_value {
            check_finite(value, index)?;
        }
        if let Some(value) = intervention_value {
            check_finite(value, index)?;
        }
        match (control_value, intervention_value) {
            (Some(c), Some(i)) => {
                let difference = i - c;
                if !difference.is_finite() {
                    return Err(StatsError::NonFiniteResult);
                }
                data.differences.push(difference);
                data.pairs_valid += 1;
            }
            (None, Some(_)) => {
                data.control_missing += 1;
                data.pairs_excluded += 1;
            }
            (Some(_), None) => {
                data.intervention_missing += 1;
                data.pairs_excluded += 1;
            }
            (None, None) => {
                data.both_missing += 1;
                data.pairs_excluded += 1;
            }
        }
    }
    Ok(data)
}

/// Unbiased index in `0..bound` by rejection sampling.
pub(crate) fn uniform_index(rng: &mut Rng, bound: usize) -> usize {
    debug_assert!(bound > 0);
    let bound = bound as u64;
    let limit = u64::MAX - (u64::MAX % bound);
    loop {
        let value = rng.next_u64();
        if value < limit {
            return (value % bound) as usize;
        }
    }
}

/// Derives a deterministic per-metric bootstrap stream seed.
///
/// The derivation hashes the domain tag `simlib.experiment.bootstrap.v1`, the
/// little-endian bytes of `base_seed` and the UTF-8 metric name with FNV-1a 64.
#[must_use]
pub fn derive_metric_bootstrap_seed(base_seed: u64, metric_name: &str) -> u64 {
    let mut payload = Vec::with_capacity(32 + metric_name.len());
    payload.extend_from_slice(b"simlib.experiment.bootstrap.v1\0");
    payload.extend_from_slice(&base_seed.to_le_bytes());
    payload.extend_from_slice(metric_name.as_bytes());
    fnv1a64_hash(&payload)
}

/// Paired mean difference `intervention - control` with deterministic
/// percentile bootstrap interval.
///
/// Missing pairs are excluded listwise and counted; see the module docs for
/// the bootstrap assumptions and missing-data policy.
///
/// # Errors
///
/// Returns [`StatsError::LengthMismatch`], [`StatsError::NonFiniteInput`],
/// [`StatsError::NonFiniteResult`], [`StatsError::InvalidResamples`],
/// [`StatsError::InvalidConfidence`] or [`StatsError::NoValidPairs`].
pub fn paired_mean_difference(
    control: &[Option<f64>],
    intervention: &[Option<f64>],
    config: &BootstrapConfig,
) -> Result<PairedDifference, StatsError> {
    config.validate()?;
    let data = paired_data(control, intervention)?;
    if data.differences.is_empty() {
        return Err(StatsError::NoValidPairs);
    }
    let mean_difference = mean_of(&data.differences)?;
    let count = data.differences.len();
    let mut rng = Rng::from_raw_state(config.seed);
    let mut means = Vec::with_capacity(config.resamples as usize);
    for _ in 0..config.resamples {
        let mut sum = 0.0_f64;
        for _ in 0..count {
            let index = uniform_index(&mut rng, count);
            sum += data.differences[index];
        }
        let mean = sum / count as f64;
        if !mean.is_finite() {
            return Err(StatsError::NonFiniteResult);
        }
        means.push(mean);
    }
    means.sort_by(f64::total_cmp);
    let bootstrap_interval = interval_from_sorted(&means, config.confidence)?;
    Ok(PairedDifference {
        pairs_total: data.pairs_total,
        pairs_valid: data.pairs_valid,
        pairs_excluded: data.pairs_excluded,
        control_missing: data.control_missing,
        intervention_missing: data.intervention_missing,
        both_missing: data.both_missing,
        mean_difference,
        bootstrap_interval,
        confidence: config.confidence,
        resamples: config.resamples,
        bootstrap_seed: config.seed,
    })
}

pub(crate) fn binomial_two_sided_sign_p_value(
    positive: u64,
    negative: u64,
) -> Result<f64, StatsError> {
    let total = positive
        .checked_add(negative)
        .ok_or(StatsError::NonFiniteResult)?;
    if total == 0 {
        return Err(StatsError::EmptyInput);
    }
    let k = positive.min(negative);
    let p = if total <= 120 {
        let mut binomial: u128 = 1;
        let mut tail: u128 = 1;
        for j in 1..=k {
            let numerator = binomial * u128::from(total - j + 1);
            binomial = numerator / u128::from(j);
            tail = tail.saturating_add(binomial);
        }
        let denominator = 2.0_f64.powi(total as i32);
        (2.0 * (tail as f64) / denominator).min(1.0)
    } else {
        let total_f = total as f64;
        let mut log_term = -total_f * std::f64::consts::LN_2;
        let mut log_sum = log_term;
        for j in 1..=k {
            let j_f = j as f64;
            let numerator_f = (total - j + 1) as f64;
            log_term += numerator_f.ln() - j_f.ln();
            log_sum = if log_sum > log_term {
                log_sum + (1.0 + (log_term - log_sum).exp()).ln()
            } else {
                log_term + (1.0 + (log_sum - log_term).exp()).ln()
            };
        }
        (std::f64::consts::LN_2 + log_sum).exp().min(1.0)
    };
    if p.is_finite() && (0.0..=1.0).contains(&p) {
        Ok(p)
    } else {
        Err(StatsError::NonFiniteResult)
    }
}

/// Exact two-sided sign test on paired differences `intervention - control`.
///
/// Zero differences (ties) are excluded from the binomial test and reported
/// in [`SignTestResult::ties`]. Missing pairs are excluded listwise. When no
/// nonzero difference remains, `p_value` is `None` and `tested` is zero.
///
/// For `tested <= 120` the binomial tail is summed with exact integer
/// arithmetic; larger tests use a log-space tail sum.
///
/// # Errors
///
/// Returns [`StatsError::LengthMismatch`], [`StatsError::NonFiniteInput`] or
/// [`StatsError::NonFiniteResult`].
pub fn sign_test(
    control: &[Option<f64>],
    intervention: &[Option<f64>],
) -> Result<SignTestResult, StatsError> {
    let data = paired_data(control, intervention)?;
    let mut positive = 0_u64;
    let mut negative = 0_u64;
    let mut ties = 0_u64;
    for &difference in &data.differences {
        if difference > 0.0 {
            positive += 1;
        } else if difference < 0.0 {
            negative += 1;
        } else {
            ties += 1;
        }
    }
    let tested = positive + negative;
    let p_value = if tested == 0 {
        None
    } else {
        Some(binomial_two_sided_sign_p_value(positive, negative)?)
    };
    Ok(SignTestResult {
        pairs_total: data.pairs_total,
        pairs_valid: data.pairs_valid,
        pairs_excluded: data.pairs_excluded,
        positive,
        negative,
        ties,
        tested,
        p_value,
    })
}

fn inverse_normal_cdf(probability: f64) -> f64 {
    // Acklam's rational approximation to the standard normal quantile
    // function (public mathematical approximation, relative error ~1e-9).
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.024_25;
    if probability < P_LOW {
        let q = (-2.0 * probability.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if probability <= 1.0 - P_LOW {
        let q = probability - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - probability).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Returns the two-sided standard-normal quantile `z` for `confidence`.
///
/// Uses Acklam's rational approximation (about `1e-9` relative accuracy).
///
/// # Errors
///
/// Returns [`StatsError::InvalidConfidence`] when `confidence` is not finite
/// in `(0, 1)`.
pub fn confidence_z(confidence: f64) -> Result<f64, StatsError> {
    validate_confidence(confidence)?;
    let probability = (1.0 + confidence) / 2.0;
    let z = inverse_normal_cdf(probability);
    if z.is_finite() && z >= 0.0 {
        Ok(z)
    } else {
        Err(StatsError::NonFiniteResult)
    }
}

/// Wilson score interval for a binomial proportion with a supplied `z` value.
///
/// This lower-level form preserves explicit fixed-z conventions; `z` must be
/// finite and nonnegative.
///
/// # Errors
///
/// Returns [`StatsError::NoTrials`], [`StatsError::SuccessesExceedTrials`],
/// [`StatsError::InvalidZ`] or [`StatsError::NonFiniteResult`].
pub fn wilson_interval_with_z(successes: u64, trials: u64, z: f64) -> Result<Interval, StatsError> {
    if trials == 0 {
        return Err(StatsError::NoTrials);
    }
    if successes > trials {
        return Err(StatsError::SuccessesExceedTrials { successes, trials });
    }
    if !z.is_finite() || z < 0.0 {
        return Err(StatsError::InvalidZ);
    }
    let n = trials as f64;
    let proportion = successes as f64 / n;
    let z_squared = z * z;
    let denominator = 1.0 + z_squared / n;
    let center = (proportion + z_squared / (2.0 * n)) / denominator;
    let margin =
        z * (proportion * (1.0 - proportion) / n + z_squared / (4.0 * n * n)).sqrt() / denominator;
    let interval = Interval {
        lower: (center - margin).max(0.0),
        upper: (center + margin).min(1.0),
    };
    if interval.lower.is_finite() && interval.upper.is_finite() {
        Ok(interval)
    } else {
        Err(StatsError::NonFiniteResult)
    }
}

/// Wilson score interval for a binomial proportion at two-sided `confidence`.
///
/// # Errors
///
/// Returns [`StatsError::InvalidConfidence`], [`StatsError::NoTrials`],
/// [`StatsError::SuccessesExceedTrials`] or [`StatsError::NonFiniteResult`].
pub fn wilson_interval(
    successes: u64,
    trials: u64,
    confidence: f64,
) -> Result<Interval, StatsError> {
    let z = confidence_z(confidence)?;
    wilson_interval_with_z(successes, trials, z)
}

/// Applies a multiplicity adjustment to raw p-values.
///
/// All values must be finite in `[0, 1]`. The returned vector has the input
/// order. Holm-Bonferroni ties are ordered by input index, then adjusted
/// values are made monotone nondecreasing.
///
/// # Errors
///
/// Returns [`StatsError::InvalidPValue`] for a nonfinite or out-of-range
/// p-value.
pub fn adjust_p_values(
    p_values: &[f64],
    method: MultipleComparison,
) -> Result<Vec<f64>, StatsError> {
    for (index, &p) in p_values.iter().enumerate() {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(StatsError::InvalidPValue { index });
        }
    }
    let family_size = p_values.len();
    if family_size == 0 {
        return Ok(Vec::new());
    }
    match method {
        MultipleComparison::None => Ok(p_values.to_vec()),
        MultipleComparison::Bonferroni => Ok(p_values
            .iter()
            .map(|&p| (p * family_size as f64).min(1.0))
            .collect()),
        MultipleComparison::HolmBonferroni => {
            let mut order: Vec<(f64, usize)> = p_values
                .iter()
                .copied()
                .enumerate()
                .map(|(index, p)| (p, index))
                .collect();
            order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut adjusted = vec![0.0_f64; family_size];
            let mut running_max = 0.0_f64;
            for (rank, &(p, index)) in order.iter().enumerate() {
                let multiplier = (family_size - rank) as f64;
                let value = (p * multiplier).min(1.0);
                running_max = running_max.max(value);
                adjusted[index] = running_max;
            }
            Ok(adjusted)
        }
    }
}
