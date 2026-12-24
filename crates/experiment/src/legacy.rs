//! Versioned estimator adapter preserving legacy statistical conventions.
//!
//! [`crate::legacy::Estimator::StandardV1`] delegates to the canonical estimators in
//! [`crate::stats`]. [`crate::legacy::Estimator::LegacyV1`] preserves the documented legacy
//! conventions where they differ:
//!
//! - **Percentile / summary quartiles:** nearest-rank order statistic. For
//!   sorted values `x[0..n]` and quantile `q` in `[0, 1]`, `rank = ceil(q * n)`
//!   clamped to `1..=n`, and the result is `x[rank - 1]`. This differs from the
//!   standard linear-interpolation convention (for example `p25` of
//!   `[1, 2, 3, 4]` is `1` instead of `1.75`).
//! - **Bootstrap interval:** resample indices are drawn with `next_u64() % n`
//!   from the versioned SplitMix64 stream (simple modulo reduction, which is
//!   slightly biased when `n` does not divide `2^64`) instead of unbiased
//!   rejection sampling, and the interval endpoints use the legacy nearest-rank
//!   percentile.
//! - **Sign test:** zero differences (ties) are folded into the non-positive
//!   side of the binomial test. `positive` and `negative` still report strict
//!   counts and `ties` reports zero differences, but `tested` includes ties and
//!   the p-value compares `positive` against `negative + ties`. In the standard
//!   estimator ties are excluded and `tested == positive + negative`; in the
//!   legacy estimator `tested == pairs_valid`.
//! - **Wilson interval and multiple-comparison adjustment:** identical to the
//!   standard estimator; no legacy divergence exists for those formulas.
//!
//! Selection is explicit through [`crate::manifest::EstimatorVersion`] (and
//! [`crate::legacy::Estimator::from_version`]); nothing silently changes conventions. The
//! adapter returns the same result types with the field conventions documented
//! above so reports always record which estimator produced them.

use sim_core::rng::Rng;

use crate::manifest::EstimatorVersion;
use crate::stats::{
    BootstrapConfig, Interval, MultipleComparison, PairedDifference, SignTestResult, StatsError,
    Summary, adjust_p_values, binomial_two_sided_sign_p_value, confidence_z, mean_of, paired_data,
    percentile, sample_stddev_of, sorted_validated, summarize, wilson_interval,
};

/// Estimator convention selector used by report assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Estimator {
    /// Canonical estimators from [`crate::stats`].
    StandardV1,
    /// Versioned legacy-convention adapter.
    LegacyV1,
}

impl Estimator {
    /// Builds the estimator named by a manifest's estimator version.
    #[must_use]
    pub const fn from_version(version: EstimatorVersion) -> Self {
        match version {
            EstimatorVersion::StandardV1 => Self::StandardV1,
            EstimatorVersion::LegacyV1 => Self::LegacyV1,
        }
    }

    /// Returns the manifest version corresponding to this estimator.
    #[must_use]
    pub const fn version(self) -> EstimatorVersion {
        match self {
            Self::StandardV1 => EstimatorVersion::StandardV1,
            Self::LegacyV1 => EstimatorVersion::LegacyV1,
        }
    }

    /// Computes a percentile using this estimator's convention.
    ///
    /// # Errors
    ///
    /// Fails closed on empty input, nonfinite values, or an invalid quantile.
    pub fn percentile(self, values: &[f64], quantile: f64) -> Result<f64, StatsError> {
        match self {
            Self::StandardV1 => percentile(values, quantile),
            Self::LegacyV1 => legacy_percentile(values, quantile),
        }
    }

    /// Computes a numeric summary using this estimator's percentile
    /// convention.
    ///
    /// # Errors
    ///
    /// Fails closed on empty input, nonfinite values or nonfinite aggregates.
    pub fn summarize(self, values: &[f64]) -> Result<Summary, StatsError> {
        match self {
            Self::StandardV1 => summarize(values),
            Self::LegacyV1 => legacy_summarize(values),
        }
    }

    /// Computes the percentile interval of `values` using this estimator's
    /// convention.
    ///
    /// # Errors
    ///
    /// Fails closed on empty input, nonfinite values or invalid confidence.
    pub fn sample_interval(self, values: &[f64], confidence: f64) -> Result<Interval, StatsError> {
        match self {
            Self::StandardV1 => crate::stats::sample_interval(values, confidence),
            Self::LegacyV1 => legacy_sample_interval(values, confidence),
        }
    }

    /// Computes the paired mean difference and bootstrap interval under this
    /// estimator's resampling and percentile conventions.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`crate::stats::paired_mean_difference`].
    pub fn paired_mean_difference(
        self,
        control: &[Option<f64>],
        intervention: &[Option<f64>],
        config: &BootstrapConfig,
    ) -> Result<PairedDifference, StatsError> {
        match self {
            Self::StandardV1 => crate::stats::paired_mean_difference(control, intervention, config),
            Self::LegacyV1 => legacy_paired_mean_difference(control, intervention, config),
        }
    }

    /// Computes the paired sign test under this estimator's tie convention.
    ///
    /// For [`Estimator::LegacyV1`], ties are folded into the non-positive side
    /// and `tested == pairs_valid`; see the module documentation.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::LengthMismatch`], [`StatsError::NonFiniteInput`]
    /// or [`StatsError::NonFiniteResult`].
    pub fn sign_test(
        self,
        control: &[Option<f64>],
        intervention: &[Option<f64>],
    ) -> Result<SignTestResult, StatsError> {
        match self {
            Self::StandardV1 => crate::stats::sign_test(control, intervention),
            Self::LegacyV1 => legacy_sign_test(control, intervention),
        }
    }

    /// Computes the Wilson score interval for a binomial proportion.
    ///
    /// Both estimator versions share the same Wilson formula.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidConfidence`], [`StatsError::NoTrials`],
    /// [`StatsError::SuccessesExceedTrials`] or [`StatsError::NonFiniteResult`].
    pub fn wilson_interval(
        self,
        successes: u64,
        trials: u64,
        confidence: f64,
    ) -> Result<Interval, StatsError> {
        let _ = self;
        wilson_interval(successes, trials, confidence)
    }

    /// Applies a multiple-comparison adjustment across planned metrics.
    ///
    /// Both estimator versions share the same adjustment formulas.
    ///
    /// # Errors
    ///
    /// Returns [`StatsError::InvalidPValue`] for nonfinite or out-of-range
    /// p-values.
    pub fn adjust_p_values(
        self,
        p_values: &[f64],
        method: MultipleComparison,
    ) -> Result<Vec<f64>, StatsError> {
        let _ = self;
        adjust_p_values(p_values, method)
    }
}

/// Nearest-rank percentile of sorted, validated, nonempty values.
fn legacy_percentile_sorted(sorted: &[f64], quantile: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    let n = sorted.len();
    let raw_rank = (quantile * n as f64).ceil();
    let rank = if !raw_rank.is_finite() || raw_rank < 1.0 {
        1
    } else if raw_rank > n as f64 {
        n
    } else {
        raw_rank as usize
    };
    sorted[rank - 1]
}

/// Computes the legacy nearest-rank percentile of `values`.
///
/// # Errors
///
/// Returns [`StatsError::EmptyInput`], [`StatsError::InvalidQuantile`],
/// [`StatsError::NonFiniteInput`] or [`StatsError::NonFiniteResult`].
pub fn legacy_percentile(values: &[f64], quantile: f64) -> Result<f64, StatsError> {
    if values.is_empty() {
        return Err(StatsError::EmptyInput);
    }
    if !quantile.is_finite() || !(0.0..=1.0).contains(&quantile) {
        return Err(StatsError::InvalidQuantile);
    }
    let sorted = sorted_validated(values)?;
    let result = legacy_percentile_sorted(&sorted, quantile);
    if result.is_finite() {
        Ok(result)
    } else {
        Err(StatsError::NonFiniteResult)
    }
}

/// Computes the legacy summary (nearest-rank quartiles, same mean and sample
/// standard deviation definitions).
///
/// # Errors
///
/// Fails closed on empty input, nonfinite values or nonfinite aggregates.
pub fn legacy_summarize(values: &[f64]) -> Result<Summary, StatsError> {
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
        p25: legacy_percentile_sorted(&sorted, 0.25),
        median: legacy_percentile_sorted(&sorted, 0.50),
        p75: legacy_percentile_sorted(&sorted, 0.75),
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

/// Computes the legacy percentile interval (nearest-rank endpoints) of
/// `values`.
///
/// # Errors
///
/// Returns [`StatsError::InvalidConfidence`], [`StatsError::EmptyInput`],
/// [`StatsError::NonFiniteInput`] or [`StatsError::NonFiniteResult`].
pub fn legacy_sample_interval(values: &[f64], confidence: f64) -> Result<Interval, StatsError> {
    let _ = confidence_z(confidence)?;
    if values.is_empty() {
        return Err(StatsError::EmptyInput);
    }
    let sorted = sorted_validated(values)?;
    let tail = (1.0 - confidence) / 2.0;
    let interval = Interval {
        lower: legacy_percentile_sorted(&sorted, tail),
        upper: legacy_percentile_sorted(&sorted, 1.0 - tail),
    };
    if interval.lower.is_finite() && interval.upper.is_finite() {
        Ok(interval)
    } else {
        Err(StatsError::NonFiniteResult)
    }
}

/// Legacy paired mean difference with modulo bootstrap resampling and
/// nearest-rank interval endpoints.
///
/// # Errors
///
/// Returns [`StatsError::LengthMismatch`], [`StatsError::NonFiniteInput`],
/// [`StatsError::NonFiniteResult`], [`StatsError::InvalidResamples`],
/// [`StatsError::InvalidConfidence`] or [`StatsError::NoValidPairs`].
pub fn legacy_paired_mean_difference(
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
    let bound = count as u64;
    let mut rng = Rng::from_raw_state(config.seed);
    let mut means = Vec::with_capacity(config.resamples as usize);
    for _ in 0..config.resamples {
        let mut sum = 0.0_f64;
        for _ in 0..count {
            let index = (rng.next_u64() % bound) as usize;
            sum += data.differences[index];
        }
        let mean = sum / count as f64;
        if !mean.is_finite() {
            return Err(StatsError::NonFiniteResult);
        }
        means.push(mean);
    }
    means.sort_by(f64::total_cmp);
    let tail = (1.0 - config.confidence) / 2.0;
    let bootstrap_interval = Interval {
        lower: legacy_percentile_sorted(&means, tail),
        upper: legacy_percentile_sorted(&means, 1.0 - tail),
    };
    if !bootstrap_interval.lower.is_finite() || !bootstrap_interval.upper.is_finite() {
        return Err(StatsError::NonFiniteResult);
    }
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

/// Legacy sign test folding ties into the non-positive side.
///
/// # Errors
///
/// Returns [`StatsError::LengthMismatch`], [`StatsError::NonFiniteInput`] or
/// [`StatsError::NonFiniteResult`].
pub fn legacy_sign_test(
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
    let non_positive = negative
        .checked_add(ties)
        .ok_or(StatsError::NonFiniteResult)?;
    let tested = positive
        .checked_add(non_positive)
        .ok_or(StatsError::NonFiniteResult)?;
    let p_value = if tested == 0 {
        None
    } else {
        Some(binomial_two_sided_sign_p_value(positive, non_positive)?)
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
