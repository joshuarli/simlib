//! Checked fixed-point arithmetic and exact integer ratio rounding.
//!
//! All operations compute with exact integer arithmetic (`i128` intermediates
//! for `i64` inputs), never floating point. Division by zero and results that
//! do not fit the destination type fail closed with [`NumericError`]; nothing
//! wraps or saturates silently.
//!
//! [`div_round_i64`] and [`mul_div_round_i64`] apply an explicit [`Rounding`]
//! mode to an exact rational `numer / denom`. [`FixedI64`] is a signed
//! fixed-point value with a const-generic number of fractional binary bits;
//! every rescaling operation takes the same explicit rounding mode.
//!
//! ```
//! use sim_core::fixed::{NumericError, Rounding, div_round_i64, mul_div_round_i64};
//!
//! assert_eq!(div_round_i64(7, 2, Rounding::Truncate), Ok(3));
//! assert_eq!(div_round_i64(-7, 2, Rounding::HalfEven), Ok(-4));
//! assert_eq!(div_round_i64(5, 2, Rounding::HalfEven), Ok(2));
//! assert_eq!(div_round_i64(5, 2, Rounding::HalfAwayFromZero), Ok(3));
//! // The intermediate product is exact in i128 even when it exceeds i64.
//! assert_eq!(mul_div_round_i64(i64::MAX, 2, 2, Rounding::Truncate), Ok(i64::MAX));
//! assert_eq!(
//!     div_round_i64(1, 0, Rounding::Truncate),
//!     Err(NumericError::DivisionByZero)
//! );
//! ```

use core::fmt;

/// Rounding rule applied to an exact rational `numer / denom`.
///
/// Every mode is defined on the exact mathematical value, regardless of the
/// sign of `numer` or `denom`. Division by zero is rejected before rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rounding {
    /// Round toward zero, matching Rust integer `/` truncation.
    Truncate,
    /// Round toward negative infinity.
    Floor,
    /// Round toward positive infinity.
    Ceil,
    /// Round to the nearest integer; exact halves round to the even neighbor.
    HalfEven,
    /// Round to the nearest integer; exact halves round away from zero.
    HalfAwayFromZero,
}

/// Fail-closed arithmetic error for [`FixedI64`] and the ratio helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NumericError {
    /// The divisor was zero.
    DivisionByZero,
    /// The exact or rounded result does not fit the destination integer type.
    Overflow,
}

impl fmt::Display for NumericError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DivisionByZero => formatter.write_str("division by zero"),
            Self::Overflow => formatter.write_str("arithmetic overflow"),
        }
    }
}

impl core::error::Error for NumericError {}

/// Divides `numer` by nonzero `denom` and rounds with exact integer math.
fn div_round_i128(numer: i128, denom: i128, rounding: Rounding) -> Result<i128, NumericError> {
    if denom == 0 {
        return Err(NumericError::DivisionByZero);
    }
    let quotient = numer.checked_div(denom).ok_or(NumericError::Overflow)?;
    let remainder = numer.checked_rem(denom).ok_or(NumericError::Overflow)?;
    if remainder == 0 {
        return Ok(quotient);
    }
    // `remainder` has the sign of `numer`, so `remainder / denom` has the
    // sign of the exact value and points away from zero.
    let same_sign = (remainder > 0) == (denom > 0);
    let away = if same_sign { 1i128 } else { -1i128 };
    let adjust = match rounding {
        Rounding::Truncate => 0,
        Rounding::Floor => {
            if same_sign {
                0
            } else {
                -1
            }
        }
        Rounding::Ceil => {
            if same_sign {
                1
            } else {
                0
            }
        }
        Rounding::HalfEven | Rounding::HalfAwayFromZero => {
            let twice_remainder = remainder.unsigned_abs() * 2;
            let abs_denom = denom.unsigned_abs();
            if twice_remainder < abs_denom {
                0
            } else if twice_remainder > abs_denom {
                away
            } else {
                match rounding {
                    Rounding::HalfAwayFromZero => away,
                    Rounding::HalfEven => {
                        if quotient & 1 == 0 {
                            0
                        } else {
                            away
                        }
                    }
                    _ => 0,
                }
            }
        }
    };
    if adjust == 0 {
        Ok(quotient)
    } else {
        quotient.checked_add(adjust).ok_or(NumericError::Overflow)
    }
}

/// Divides two `i64` values with exact integer math and explicit rounding.
///
/// The exact rational `numer / denom` is rounded according to `rounding`, so
/// a negative denominator is handled by the same definition as a positive
/// one.
///
/// # Errors
///
/// Returns [`NumericError::DivisionByZero`] when `denom` is 0, taking
/// precedence over overflow, or [`NumericError::Overflow`] when the rounded
/// result does not fit in an `i64`.
///
/// ```
/// use sim_core::fixed::{Rounding, div_round_i64};
///
/// assert_eq!(div_round_i64(1, -3, Rounding::Floor), Ok(-1));
/// assert_eq!(div_round_i64(-1, -3, Rounding::Ceil), Ok(1));
/// ```
pub fn div_round_i64(numer: i64, denom: i64, rounding: Rounding) -> Result<i64, NumericError> {
    let value = div_round_i128(i128::from(numer), i128::from(denom), rounding)?;
    i64::try_from(value).map_err(|_| NumericError::Overflow)
}

/// Computes `value * numer / denom` exactly and rounds with `rounding`.
///
/// The product `value * numer` is formed in `i128`, so an intermediate result
/// may exceed the `i64` range without overflowing as long as the final rounded
/// result fits in an `i64`.
///
/// # Errors
///
/// Returns [`NumericError::DivisionByZero`] when `denom` is 0, or
/// [`NumericError::Overflow`] when the rounded result does not fit in an
/// `i64`.
///
/// ```
/// use sim_core::fixed::{Rounding, mul_div_round_i64};
///
/// // 5 * 3 / 4 = 3.75 -> 3 truncated; 5 * 3 / 2 = 7.5 -> 7 truncated.
/// assert_eq!(mul_div_round_i64(5, 3, 4, Rounding::Truncate), Ok(3));
/// assert_eq!(mul_div_round_i64(5, 3, 2, Rounding::Truncate), Ok(7));
/// ```
pub fn mul_div_round_i64(
    value: i64,
    numer: i64,
    denom: i64,
    rounding: Rounding,
) -> Result<i64, NumericError> {
    let product = i128::from(value) * i128::from(numer);
    let quotient = div_round_i128(product, i128::from(denom), rounding)?;
    i64::try_from(quotient).map_err(|_| NumericError::Overflow)
}

/// Signed fixed-point number with `FRAC_BITS` fractional binary bits.
///
/// The stored `raw` value represents `raw / 2^FRAC_BITS`. `FRAC_BITS` must be
/// at most 63; instantiating an operation with a larger scale fails at compile
/// time. Every fallible operation returns [`NumericError`] instead of wrapping
/// or saturating.
///
/// ```
/// use sim_core::fixed::{FixedI64, NumericError, Rounding};
///
/// type Q2 = FixedI64<2>;
/// let three = Q2::checked_from_int(3).unwrap();
/// assert_eq!(three.raw(), 12);
/// let half = Q2::checked_from_ratio(1, 2, Rounding::Truncate).unwrap();
/// assert_eq!(half.checked_to_int(Rounding::HalfEven), Ok(0));
/// assert_eq!(half.checked_to_int(Rounding::HalfAwayFromZero), Ok(1));
/// assert_eq!(three.checked_mul(half, Rounding::HalfEven).unwrap().raw(), 6);
/// assert_eq!(
///     Q2::checked_from_ratio(1, 0, Rounding::Truncate),
///     Err(NumericError::DivisionByZero)
/// );
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FixedI64<const FRAC_BITS: u32> {
    raw: i64,
}

impl<const FRAC_BITS: u32> FixedI64<FRAC_BITS> {
    const VALID_SCALE: () = assert!(FRAC_BITS <= 63, "FRAC_BITS must be at most 63");

    fn denominator() -> i128 {
        1i128 << FRAC_BITS
    }

    /// Wraps a raw scaled integer without conversion.
    #[must_use]
    pub const fn from_raw(raw: i64) -> Self {
        let () = Self::VALID_SCALE;
        Self { raw }
    }

    /// Returns the raw scaled integer.
    #[must_use]
    pub const fn raw(self) -> i64 {
        let () = Self::VALID_SCALE;
        self.raw
    }

    /// Converts an integer to fixed point.
    ///
    /// # Errors
    ///
    /// Returns [`NumericError::Overflow`] when `value * 2^FRAC_BITS` does not
    /// fit in an `i64`.
    pub fn checked_from_int(value: i64) -> Result<Self, NumericError> {
        let () = Self::VALID_SCALE;
        let raw = i128::from(value) << FRAC_BITS;
        let raw = i64::try_from(raw).map_err(|_| NumericError::Overflow)?;
        Ok(Self { raw })
    }

    /// Converts an exact integer ratio to fixed point.
    ///
    /// Computes `round(numer / denom * 2^FRAC_BITS)` with `i128` intermediate
    /// arithmetic and the given rounding mode.
    ///
    /// # Errors
    ///
    /// Returns [`NumericError::DivisionByZero`] when `denom` is 0, or
    /// [`NumericError::Overflow`] when the rounded raw value does not fit in
    /// an `i64`.
    pub fn checked_from_ratio(
        numer: i64,
        denom: i64,
        rounding: Rounding,
    ) -> Result<Self, NumericError> {
        let () = Self::VALID_SCALE;
        let scaled = i128::from(numer) << FRAC_BITS;
        let raw = div_round_i128(scaled, i128::from(denom), rounding)?;
        let raw = i64::try_from(raw).map_err(|_| NumericError::Overflow)?;
        Ok(Self { raw })
    }

    /// Converts to an integer with the given rounding mode.
    ///
    /// # Errors
    ///
    /// Returns [`NumericError::Overflow`] only if the rounded result does not
    /// fit in an `i64`; for every valid scale the result is in range.
    pub fn checked_to_int(self, rounding: Rounding) -> Result<i64, NumericError> {
        let () = Self::VALID_SCALE;
        let value = div_round_i128(i128::from(self.raw), Self::denominator(), rounding)?;
        i64::try_from(value).map_err(|_| NumericError::Overflow)
    }

    /// Adds two fixed-point values exactly.
    ///
    /// # Errors
    ///
    /// Returns [`NumericError::Overflow`] when the raw sum does not fit in an
    /// `i64`.
    pub fn checked_add(self, rhs: Self) -> Result<Self, NumericError> {
        let () = Self::VALID_SCALE;
        let raw = self
            .raw
            .checked_add(rhs.raw)
            .ok_or(NumericError::Overflow)?;
        Ok(Self { raw })
    }

    /// Subtracts two fixed-point values exactly.
    ///
    /// # Errors
    ///
    /// Returns [`NumericError::Overflow`] when the raw difference does not fit
    /// in an `i64`.
    pub fn checked_sub(self, rhs: Self) -> Result<Self, NumericError> {
        let () = Self::VALID_SCALE;
        let raw = self
            .raw
            .checked_sub(rhs.raw)
            .ok_or(NumericError::Overflow)?;
        Ok(Self { raw })
    }

    /// Negates a fixed-point value.
    ///
    /// # Errors
    ///
    /// Returns [`NumericError::Overflow`] for the minimum raw value, whose
    /// negation does not fit in an `i64`.
    pub fn checked_neg(self) -> Result<Self, NumericError> {
        let () = Self::VALID_SCALE;
        let raw = self.raw.checked_neg().ok_or(NumericError::Overflow)?;
        Ok(Self { raw })
    }

    /// Multiplies two fixed-point values and rescales by `2^FRAC_BITS`.
    ///
    /// The exact rational product `self * rhs` is rescaled with `i128`
    /// intermediates and rounded once by `rounding`.
    ///
    /// # Errors
    ///
    /// Returns [`NumericError::Overflow`] when the rounded raw result does not
    /// fit in an `i64`.
    pub fn checked_mul(self, rhs: Self, rounding: Rounding) -> Result<Self, NumericError> {
        let () = Self::VALID_SCALE;
        let product = i128::from(self.raw) * i128::from(rhs.raw);
        let raw = div_round_i128(product, Self::denominator(), rounding)?;
        let raw = i64::try_from(raw).map_err(|_| NumericError::Overflow)?;
        Ok(Self { raw })
    }

    /// Divides two fixed-point values exactly and rescales by `2^FRAC_BITS`.
    ///
    /// The exact rational quotient `self / rhs` is rescaled with `i128`
    /// intermediates and rounded once by `rounding`.
    ///
    /// # Errors
    ///
    /// Returns [`NumericError::DivisionByZero`] when `rhs` is zero, or
    /// [`NumericError::Overflow`] when the rounded raw result does not fit in
    /// an `i64`.
    pub fn checked_div(self, rhs: Self, rounding: Rounding) -> Result<Self, NumericError> {
        let () = Self::VALID_SCALE;
        let numerator = i128::from(self.raw) << FRAC_BITS;
        let raw = div_round_i128(numerator, i128::from(rhs.raw), rounding)?;
        let raw = i64::try_from(raw).map_err(|_| NumericError::Overflow)?;
        Ok(Self { raw })
    }

    /// Multiplies by an exact integer ratio `numer / denom` and rounds once.
    ///
    /// The raw value is scaled by `numer / denom` with `i128` intermediate
    /// arithmetic and a single rounding step, so composing a multiply with a
    /// ratio does not double-round.
    ///
    /// # Errors
    ///
    /// Returns [`NumericError::DivisionByZero`] when `denom` is 0, or
    /// [`NumericError::Overflow`] when the rounded raw result does not fit in
    /// an `i64`.
    pub fn checked_mul_ratio(
        self,
        numer: i64,
        denom: i64,
        rounding: Rounding,
    ) -> Result<Self, NumericError> {
        let () = Self::VALID_SCALE;
        let product = i128::from(self.raw) * i128::from(numer);
        let raw = div_round_i128(product, i128::from(denom), rounding)?;
        let raw = i64::try_from(raw).map_err(|_| NumericError::Overflow)?;
        Ok(Self { raw })
    }
}
