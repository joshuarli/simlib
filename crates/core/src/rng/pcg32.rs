//! PCG-XSH-RR 64/32 primitive (pcg-random.org public specification).

use super::sampling::{BoundError, lemire_bound_u32};

/// PCG32 LCG multiplier (from the public pcg-random.org specification).
const MULTIPLIER: u64 = 6_364_136_223_846_793_005;

/// PCG-XSH-RR 64/32 generator (O'Neill, pcg-random.org).
///
/// This is algorithm version 1. The value holds the full 64-bit LCG state,
/// the 64-bit stream increment and the draw counter; there is no global state
/// or ambient entropy. Increments are used verbatim, so the caller is
/// responsible for supplying the explicit `(state, inc)` pair it wants to
/// reproduce; an odd increment gives the full `2^64` period.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pcg32 {
    state: u64,
    inc: u64,
    draws: u64,
}

impl Pcg32 {
    /// Algorithm version of this primitive.
    pub const VERSION: u32 = 1;

    /// Constructs a generator from an explicit raw 64-bit state and stream
    /// increment with zero draws.
    #[must_use]
    pub const fn from_raw_state(state: u64, inc: u64) -> Self {
        Self {
            state,
            inc,
            draws: 0,
        }
    }

    /// Constructs a generator with the public pcg32 `initstate`/`initseq`
    /// seeding function (`pcg32_srandom_r` from pcg-random.org), with zero
    /// draws.
    ///
    /// The increment is `(initseq << 1) | 1`, and the state is advanced twice
    /// as in the reference seeding procedure so that the first `next_u32`
    /// output matches the reference generator. The two seeding steps produce
    /// no user-visible outputs and do not increment [`draws`](Self::draws).
    #[must_use]
    pub const fn from_seed(initstate: u64, initseq: u64) -> Self {
        let inc = (initseq << 1) | 1;
        let state = inc
            .wrapping_add(initstate)
            .wrapping_mul(MULTIPLIER)
            .wrapping_add(inc);
        Self {
            state,
            inc,
            draws: 0,
        }
    }

    /// Restores a generator from a saved raw state, increment and draw count.
    ///
    /// Pair with [`raw_state`](Self::raw_state), [`inc`](Self::inc) and
    /// [`draws`](Self::draws) to resume an interrupted stream exactly.
    #[must_use]
    pub const fn restore(state: u64, inc: u64, draws: u64) -> Self {
        Self { state, inc, draws }
    }

    /// Returns the raw 64-bit LCG state, for snapshot and restore.
    #[must_use]
    pub const fn raw_state(&self) -> u64 {
        self.state
    }

    /// Returns the 64-bit stream increment.
    #[must_use]
    pub const fn inc(&self) -> u64 {
        self.inc
    }

    /// Number of 32-bit outputs drawn so far, including draws consumed by
    /// rejected bounded-sampling attempts.
    #[must_use]
    pub const fn draws(&self) -> u64 {
        self.draws
    }

    /// Draws the next 32-bit output with the XSH-RR output function.
    ///
    /// The output is computed from the pre-transition state while the stored
    /// state advances as `state * MULTIPLIER + inc`; outputs therefore match
    /// the public pcg32 reference generator.
    pub fn next_u32(&mut self) -> u32 {
        let oldstate = self.state;
        self.state = oldstate.wrapping_mul(MULTIPLIER).wrapping_add(self.inc);
        self.draws = self.draws.wrapping_add(1);
        let xorshifted = (((oldstate >> 18) ^ oldstate) >> 27) as u32;
        let rot = (oldstate >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Draws a uniform integer in `[0, bound)`.
    ///
    /// Sampling is deterministic and unbiased: Lemire's multiply-high
    /// rejection method is applied to `next_u32` output. Rejected attempts
    /// consume a draw and increment [`draws`](Self::draws).
    ///
    /// Edge behavior is explicit and mirrors [`super::Rng::bounded_u64`]:
    ///
    /// - `bound == 0` returns `Err(`[`BoundError::Zero`]`)` and consumes no
    ///   draw.
    /// - `bound == 1` returns `Ok(0)` and consumes no draw.
    /// - `bound == u32::MAX` is a valid max-width bound. Only a raw draw of
    ///   `0` is rejected (probability `2^-32`); accepted values lie in
    ///   `[0, u32::MAX)`.
    pub fn bounded_u32(&mut self, bound: u32) -> Result<u32, BoundError> {
        if bound == 0 {
            return Err(BoundError::Zero);
        }
        if bound == 1 {
            return Ok(0);
        }
        Ok(lemire_bound_u32(bound, || self.next_u32()))
    }
}
