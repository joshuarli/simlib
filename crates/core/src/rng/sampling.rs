//! Rejection-sampling helpers shared by the primitives and adapters.

/// Error returned when a bounded-sampling bound is invalid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundError {
    /// A bound of zero describes the empty range `[0, 0)`.
    Zero,
}

impl core::fmt::Display for BoundError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Zero => formatter.write_str("bound must be nonzero"),
        }
    }
}

impl core::error::Error for BoundError {}

/// Lemire multiply-high rejection sampling over raw 64-bit draws.
///
/// The rejection threshold is `2^64 mod bound`. Each attempt consumes one raw
/// draw, computes the 128-bit product with `bound`, rejects when the low
/// 64-bit half is below the threshold, and otherwise returns the high half.
/// The accepted value is uniform on `[0, bound)`.
///
/// `bound` must be at least 1. A bound of 1 consumes one draw and returns 0,
/// which is what the legacy adapters do; the core [`super::Rng::bounded_u64`]
/// handles bound 0 and bound 1 before calling this helper.
pub(crate) fn lemire_bound_u64(bound: u64, mut next: impl FnMut() -> u64) -> u64 {
    debug_assert!(bound >= 1, "bound must be positive");
    let threshold = bound.wrapping_neg() % bound;
    loop {
        let value = next();
        let product = u128::from(value) * u128::from(bound);
        if product as u64 >= threshold {
            return (product >> 64) as u64;
        }
    }
}

/// Modulo rejection sampling over raw 64-bit draws.
///
/// Draws below `2^64 mod bound` are rejected; accepted draws return
/// `draw % bound`, which is uniform on `[0, bound)`. Each attempt consumes one
/// raw draw. `bound` must be positive; a bound of 1 consumes one draw and
/// returns 0, matching the frozen legacy convention.
pub(crate) fn modulo_bound_u64(bound: u64, mut next: impl FnMut() -> u64) -> u64 {
    debug_assert!(bound >= 1, "bound must be positive");
    let threshold = bound.wrapping_neg() % bound;
    loop {
        let value = next();
        if value >= threshold {
            return value % bound;
        }
    }
}

/// Lemire multiply-high rejection sampling over raw 32-bit draws.
///
/// The rejection threshold is `2^32 mod bound`; each attempt consumes one raw
/// draw. `bound` must be at least 2 (the caller handles the explicit edge
/// bounds 0 and 1).
pub(crate) fn lemire_bound_u32(bound: u32, mut next: impl FnMut() -> u32) -> u32 {
    debug_assert!(bound >= 2, "bound must be at least 2");
    let threshold = bound.wrapping_neg() % bound;
    loop {
        let value = next();
        let product = u64::from(value) * u64::from(bound);
        if product as u32 >= threshold {
            return (product >> 32) as u32;
        }
    }
}
