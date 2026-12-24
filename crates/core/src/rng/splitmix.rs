//! SplitMix64 primitive.

use super::sampling::{BoundError, lemire_bound_u64};

/// SplitMix64 increment (the 64-bit golden ratio constant).
pub(crate) const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_A: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX_B: u64 = 0x94D0_49BB_1331_11EB;

/// SplitMix64 output finalizer (Steele, Lea, and Flood 2014).
///
/// Consumers that derive their own domain tags and stream identifiers may use
/// this public finalizer; seed derivation conventions stay consumer-owned.
#[must_use]
pub const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(MIX_A);
    z = (z ^ (z >> 27)).wrapping_mul(MIX_B);
    z ^ (z >> 31)
}

/// SplitMix64 generator (Steele, Lea, and Flood 2014).
///
/// This is algorithm version 1. The value holds the full 64-bit state and the
/// draw counter; there is no global state or ambient entropy. Raw
/// `next_u64` outputs are unchanged from the SIM-00 vertical slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng {
    state: u64,
    draws: u64,
}

impl Rng {
    /// Algorithm version of this primitive.
    pub const VERSION: u32 = 1;

    /// Constructs a generator from an explicit 64-bit state with zero draws.
    #[must_use]
    pub const fn from_raw_state(state: u64) -> Self {
        Self { state, draws: 0 }
    }

    /// Restores a generator from a saved raw state and draw count.
    ///
    /// Pair with [`raw_state`](Self::raw_state) and [`draws`](Self::draws) to
    /// resume an interrupted stream without changing its outputs.
    #[must_use]
    pub const fn restore(state: u64, draws: u64) -> Self {
        Self { state, draws }
    }

    /// Returns the raw generator state, for snapshot and restore.
    #[must_use]
    pub const fn raw_state(&self) -> u64 {
        self.state
    }

    /// Number of 64-bit outputs drawn so far, including draws consumed by
    /// rejected bounded-sampling attempts.
    #[must_use]
    pub const fn draws(&self) -> u64 {
        self.draws
    }

    /// Draws the next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GAMMA);
        self.draws = self.draws.wrapping_add(1);
        mix64(self.state)
    }

    /// Draws a uniform integer in `[0, bound)`.
    ///
    /// Sampling is deterministic and unbiased: Lemire's multiply-high
    /// rejection method is applied to `next_u64` output. Rejected attempts
    /// consume a draw and increment [`draws`](Self::draws).
    ///
    /// Edge behavior is explicit:
    ///
    /// - `bound == 0` returns `Err(`[`BoundError::Zero`]`)` and consumes no
    ///   draw.
    /// - `bound == 1` returns `Ok(0)` and consumes no draw, because the range
    ///   contains only zero.
    /// - `bound == u64::MAX` is a valid max-width bound. Only a raw draw of
    ///   `0` is rejected (probability `2^-64`); accepted values lie in
    ///   `[0, u64::MAX)`.
    pub fn bounded_u64(&mut self, bound: u64) -> Result<u64, BoundError> {
        if bound == 0 {
            return Err(BoundError::Zero);
        }
        if bound == 1 {
            return Ok(0);
        }
        Ok(lemire_bound_u64(bound, || self.next_u64()))
    }
}
