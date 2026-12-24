//! Deterministic pseudorandom number generation.
//!
//! SIM-00 establishes the minimal SplitMix64 primitive used by the vertical
//! slice. SIM-01 owns the full versioned RNG contract: the PCG32 primitive,
//! bounded sampling, exact reference vectors and consumer adapters. Seed
//! derivation, domain tags and stream ID allocation stay consumer-owned.

/// SplitMix64 generator (Steele, Lea, Flood 2014).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rng {
    state: u64,
    draws: u64,
}

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_A: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX_B: u64 = 0x94D0_49BB_1331_11EB;

impl Rng {
    /// Constructs a generator from an explicit 64-bit state.
    #[must_use]
    pub fn from_raw_state(state: u64) -> Self {
        Self { state, draws: 0 }
    }

    /// Returns the raw generator state, for snapshot and restore.
    #[must_use]
    pub fn raw_state(&self) -> u64 {
        self.state
    }

    /// Number of outputs drawn so far.
    #[must_use]
    pub fn draws(&self) -> u64 {
        self.draws
    }

    /// Draws the next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GAMMA);
        self.draws = self.draws.wrapping_add(1);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(MIX_A);
        z = (z ^ (z >> 27)).wrapping_mul(MIX_B);
        z ^ (z >> 31)
    }
}
