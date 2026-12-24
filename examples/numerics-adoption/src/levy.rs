//! Per-mille treasury levy: legacy integer expression and adopted checked ratio.

use sim_core::fixed::{NumericError, Rounding, mul_div_round_i64};

/// Denominator of the per-mille levy rate.
pub const PER_MILLE: i64 = 1000;

/// Computes the levy with the legacy integer expression.
///
/// This is the old exact representation: `revenue * levy_per_mille / 1000` in
/// unsigned integer arithmetic, truncating toward zero. It is defined for
/// inputs whose intermediate product fits in `u64`, which is the range the
/// old consumer's bounded revenue and policy rates stayed inside.
#[must_use]
pub fn legacy_levy(revenue: u64, levy_per_mille: u32) -> u64 {
    revenue * u64::from(levy_per_mille) / 1000
}

/// Computes the same levy through [`sim_core::fixed::mul_div_round_i64`].
///
/// The intermediate product is formed in `i128`, so a revenue whose product
/// with the rate exceeds `i64` still produces the exact result when the
/// rounded quotient fits. Results equal [`legacy_levy`] for every value inside
/// the legacy range.
///
/// # Errors
///
/// Returns [`NumericError::Overflow`] when `revenue` or the rounded levy does
/// not fit in an `i64`. The denominator is the constant 1000 and the rate is a
/// `u32`, so [`NumericError::DivisionByZero`] cannot occur.
pub fn adopted_levy(revenue: u64, levy_per_mille: u32) -> Result<i64, NumericError> {
    let revenue = i64::try_from(revenue).map_err(|_| NumericError::Overflow)?;
    let rate = i64::from(levy_per_mille);
    mul_div_round_i64(revenue, rate, PER_MILLE, Rounding::Truncate)
}
